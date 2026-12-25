// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/cns_physiology.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

std::string find_file(const char* rel) {
  namespace fs = std::filesystem;
  for (const auto& base : {fs::path("."), fs::path(".."), fs::path("../..")}) {
    const auto p = base / rel;
    if (fs::exists(p)) return p.string();
  }
  return rel;
}

bs::BodyGenome make_adult(bs::BiologicalSex sex, double age, double height_m) {
  bs::BodyGenome g{};
  g.sex = sex;
  g.age_years = age;
  g.height_m = height_m;
  return g;
}

}  // namespace

int main() {
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical Adult Neurophysiology (Monro-Kellie, Lassen Autoregulation, PaCO2, Senescence)
  const auto f23 = make_adult(bs::BiologicalSex::Female, 23.0, 1.74);
  const auto m25 = make_adult(bs::BiologicalSex::Male,   25.0, 1.78);
  const auto f85 = make_adult(bs::BiologicalSex::Female, 85.0, 1.66);

  const auto p_f23 = evaluate_cns_physiology(f23);
  const auto p_m25 = evaluate_cns_physiology(m25);
  const auto p_f85 = evaluate_cns_physiology(f85);

  std::printf("[cns_test] F23: vol=%.0fcm3 mass=%.0fg ICP=%.1f CPP=%.1f CBF=%.0fmL/m CSF=%.0fmL Evans=%.3f\n",
              p_f23.brain_volume_cm3, p_f23.brain_mass_g, p_f23.icp_mmhg, p_f23.cpp_mmhg,
              p_f23.total_cbf_ml_min, p_f23.csf_total_volume_ml, p_f23.evans_index);
  std::printf("[cns_test] M25: vol=%.0fcm3 | F85: vol=%.0fcm3 atrophy=%.1f%% CSF=%.0fmL Evans=%.3f\n",
              p_m25.brain_volume_cm3, p_f85.brain_volume_cm3, p_f85.age_atrophy_fraction * 100.0f,
              p_f85.csf_total_volume_ml, p_f85.evans_index);

  expect(p_f23.brain_volume_cm3 >= 1120.0f && p_f23.brain_volume_cm3 <= 1420.0f, "F23 adult brain volume realistic");
  expect(p_m25.brain_volume_cm3 > p_f23.brain_volume_cm3 + 70.0f, "Male brain volume > female brain volume");
  expect(p_f23.icp_mmhg >= 7.0f && p_f23.icp_mmhg <= 15.0f, "Normal supine adult ICP 7-15 mmHg");
  expect(p_f23.cpp_mmhg >= 65.0f && p_f23.cpp_mmhg <= 95.0f, "Normal adult CPP 65-95 mmHg");
  expect(p_f23.total_cbf_ml_min >= 540.0f && p_f23.total_cbf_ml_min <= 850.0f, "Adult total CBF realistic");
  expect(p_f23.brain_power_w >= 12.0f && p_f23.brain_power_w <= 28.0f, "Adult brain power ~15-24 W");
  expect(p_f85.brain_volume_cm3 < p_f23.brain_volume_cm3 * 0.92f, "85y senescence parenchymal atrophy");
  expect(p_f85.csf_total_volume_ml > p_f23.csf_total_volume_ml + 40.0f, "85y ex-vacuo CSF expansion");
  expect(p_f85.evans_index > p_f23.evans_index + 0.03f, "85y ventricular Evans index increases");

  // Lassen autoregulation plateau & PaCO2 reactivity & Monro-Kellie mass effect
  CnsPhysiologyInput in_lo{}, in_hi{}, in_hyp{}, in_co2{}, in_mass{};
  in_lo.map_mmhg = 72.0f;
  in_hi.map_mmhg = 135.0f;
  in_hyp.map_mmhg = 42.0f;
  in_co2.paco2_mmhg = 55.0f;
  in_mass.intracranial_mass_ml = 45.0f;
  const auto p_lo   = evaluate_cns_physiology(f23, in_lo);
  const auto p_hi   = evaluate_cns_physiology(f23, in_hi);
  const auto p_hyp  = evaluate_cns_physiology(f23, in_hyp);
  const auto p_co2  = evaluate_cns_physiology(f23, in_co2);
  const auto p_mass = evaluate_cns_physiology(f23, in_mass);
  expect(std::fabs(p_hi.cbf_ml_100g_min - p_lo.cbf_ml_100g_min) < 2.0f, "Lassen autoregulation plateau across MAP 72-135 mmHg");
  expect(p_hyp.cbf_ml_100g_min < p_lo.cbf_ml_100g_min * 0.72f, "Hypotension below Lassen lower limit drops CBF");
  expect(p_co2.cbf_ml_100g_min > p_f23.cbf_ml_100g_min * 1.25f, "Hypercapnia induces cerebral vasodilation");
  expect(p_mass.icp_mmhg > 25.0f && p_mass.cpp_mmhg < p_f23.cpp_mmhg - 15.0f, "Monro-Kellie mass effect elevates ICP and lowers CPP");

  // 2. Clinical MRI Atlas & Live OpenSkeleton Integration (`morph=1, rig=1` invariance!)
  OsteologySsmModel ssm;
  const std::string ssm_path = find_file("vault_staging/openskeleton/bs_osteology_ssm.bin");
  if (!ssm.load(ssm_path)) {
    std::printf("[cns_test] SSM not present at %s; skipping 3D atlas attachment checks.\n", ssm_path.c_str());
    return g_failures == 0 ? 0 : 1;
  }
  OrganAtlas::register_search_dir_from_file(ssm_path);
  const OrganAtlas* atlas = OrganAtlas::global();
  expect(atlas != nullptr && atlas->is_loaded(), "OrganAtlas BORG0001 loaded");
  if (!atlas || !atlas->is_loaded()) return 1;

  size_t w6_count = 0u;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::CentralNervous)) ++w6_count;
  }
  std::printf("[cns_test] Wave 6 MRI structures in atlas: %zu\n", w6_count);
  expect(w6_count >= 16u, "Wave 6 atlas contains >= 16 clinical CNS structures");

  auto build_full = [&](const bs::BodyGenome& g, CnsViewMode mode, size_t& out_v, size_t& out_t) -> ProceduralSkeleton {
    const auto dp = derive_dimorphism_profile(g);
    auto sk = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
    CnsOrganOptions opt{};
    opt.view_mode = mode;
    opt.include_spinal_cord = (mode == CnsViewMode::Intact);
    const auto r = attach_cns_organs_to_skeleton(sk, g, opt);
    out_v = r.total_vertices_added;
    out_t = r.total_triangles_added;
    expect(r.used_mri_atlas && r.organ_mesh_parts_added >= 2u, "CNS attached cleanly");
    return sk;
  };

  size_t vf = 0u, tf = 0u, vm = 0u, tm = 0u, va = 0u, ta = 0u;
  const auto sk_f23 = build_full(f23, CnsViewMode::Intact, vf, tf);
  const auto sk_m25 = build_full(m25, CnsViewMode::Intact, vm, tm);
  const auto sk_f85 = build_full(f85, CnsViewMode::Intact, va, ta);

  std::printf("[cns_test] Topology lock: F23=(%zu v, %zu t) M25=(%zu v, %zu t) F85=(%zu v, %zu t)\n",
              vf, tf, vm, tm, va, ta);
  expect(vf == vm && vf == va && tf == tm && tf == ta, "Strict morph=1, rig=1 CNS topology lock across F23/M25/F85");

  // Audit endocranial clearance & anatomical continuity across F23, M25, F85
  const auto anat_f23 = audit_cns_anatomy(sk_f23, f23);
  const auto anat_m25 = audit_cns_anatomy(sk_m25, m25);
  const auto anat_f85 = audit_cns_anatomy(sk_f85, f85);
  std::printf("[cns_test] F23 anat: cer=%.0f cbl=%.0f bstm=%.0f vent=%.0f cord=%.0fmm sym=%.1fmm bs-cord=%.1fmm skull_out=%zu\n",
              anat_f23.cerebrum_volume_cm3, anat_f23.cerebellum_volume_cm3, anat_f23.brainstem_volume_cm3,
              anat_f23.ventricles_volume_cm3, anat_f23.spinal_cord_length_mm, anat_f23.midline_symmetry_mm,
              anat_f23.brainstem_to_spinal_cord_gap_mm, anat_f23.outer_skull_protruding_verts);
  std::printf("[cns_test] M25 anat: cer=%.0f cbl=%.0f bstm=%.0f vent=%.0f valid=%d | F85 anat: cer=%.0f cbl=%.0f bstm=%.0f vent=%.0f valid=%d\n",
              anat_m25.cerebrum_volume_cm3, anat_m25.cerebellum_volume_cm3, anat_m25.brainstem_volume_cm3, anat_m25.ventricles_volume_cm3, int(anat_m25.valid),
              anat_f85.cerebrum_volume_cm3, anat_f85.cerebellum_volume_cm3, anat_f85.brainstem_volume_cm3, anat_f85.ventricles_volume_cm3, int(anat_f85.valid));

  expect(anat_f23.valid && anat_m25.valid && anat_f85.valid, "CNS anatomy report valid across F23/M25/F85");
  expect(anat_f23.outer_skull_protruding_verts == 0u, "F23 zero cortical protrusions outside outer skull");
  expect(anat_m25.outer_skull_protruding_verts == 0u, "M25 zero cortical protrusions outside outer skull");
  expect(anat_f85.outer_skull_protruding_verts == 0u, "F85 zero cortical protrusions outside outer skull");
  expect(anat_f23.midline_symmetry_mm < 6.0f, "Brain centered on sagittal midline (< 6 mm)");
  expect(anat_f23.brainstem_to_spinal_cord_gap_mm < 8.0f, "Medulla-to-Spinal Cord foramen magnum continuity (< 8 mm)");
  expect(anat_f23.spinal_cord_length_mm >= 360.0f && anat_f23.spinal_cord_length_mm <= 510.0f, "Spinal cord C1-L2 length realistic");
  expect(anat_f23.cerebrum_to_cerebellum_gap_mm < 10.0f, "Cerebrum-to-Cerebellum tentorial adjacency (< 10 mm)");
  expect(anat_f23.circle_of_willis_to_brainstem_gap_mm < 6.0f, "Circle of Willis hugs brainstem/skull base (< 6 mm)");

  // 3. Test specialized cutaway modes (MidSagittalCutaway w/ Arbor Vitae, VentriclesAndDeepNuclei, CerebralVascularCast)
  size_t vs = 0u, ts = 0u, vd = 0u, td = 0u, vv = 0u, tv = 0u;
  const auto sk_sag  = build_full(f23, CnsViewMode::MidSagittalCutaway, vs, ts);
  const auto sk_deep = build_full(f23, CnsViewMode::VentriclesAndDeepNuclei, vd, td);
  const auto sk_vasc = build_full(f23, CnsViewMode::CerebralVascularCast, vv, tv);
  expect(vs > 4000u && ts > 8000u, "MidSagittalCutaway + Arbor Vitae builds cleanly");
  expect(vd > 3000u && td > 6000u, "VentriclesAndDeepNuclei mode builds cleanly");
  expect(vv > 3000u && tv > 6000u, "CerebralVascularCast mode builds cleanly");
  (void)sk_sag; (void)sk_deep; (void)sk_vasc;

  if (g_failures > 0) {
    std::fprintf(stderr, "[cns_test] FAILED with %d errors\n", g_failures);
    return 1;
  }
  std::printf("[PASS] bs_cns_organ_test (17 Wave-6 MRI CNS structures, Arbor Vitae, C1-L2 Spinal Cord, Monro-Kellie & Lassen)\n");
  return 0;
}
