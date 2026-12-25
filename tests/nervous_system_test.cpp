// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/nervous_system.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/pns_electrophysiology.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

std::string find_ssm_path() {
  for (const char* p : {
           "vault_staging/openskeleton/bs_osteology_ssm.bin",
           "../vault_staging/openskeleton/bs_osteology_ssm.bin",
       }) {
    if (std::filesystem::exists(p)) return p;
  }
  return {};
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical Nerve Conduction Study (NCS) & Autonomic HRV Electrophysiology
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;

  BodyGenome f85{};
  f85.sex = BiologicalSex::Female;
  f85.age_years = 85.0;
  f85.height_m = 1.66;

  const auto p23 = evaluate_pns_electrophysiology(f23);
  const auto p85 = evaluate_pns_electrophysiology(f85);
  check(p23.median_motor_ncv_mps > 52.0f && p23.median_motor_ncv_mps < 65.0f, "F23 normal Median NCV");
  check(p23.tibial_motor_ncv_mps > 43.0f && p23.tibial_motor_ncv_mps < 56.0f, "F23 normal Tibial NCV");
  check(p85.median_motor_ncv_mps < p23.median_motor_ncv_mps - 4.0f, "Age declines NCV at 85y");
  check(p85.hrv_rmssd_ms < p23.hrv_rmssd_ms * 0.55f, "Age reduces vagal HRV RMSSD");
  check(p23.median_f_wave_latency_ms > 21.0f && p23.median_f_wave_latency_ms < 32.0f, "Physiologic F-wave latency");
  check(p23.tibial_h_reflex_latency_ms > 24.0f && p23.tibial_h_reflex_latency_ms < 36.0f, "Physiologic H-reflex latency");

  // Focal Carpal Tunnel entrapment vs Length-Dependent Axonal Polyneuropathy vs Demyelination vs Cold Q10
  PnsPhysiologyInput cts_in{};
  cts_in.carpal_tunnel_compression_01 = 0.85f;
  const auto p_cts = evaluate_pns_electrophysiology(f23, cts_in);
  check(p_cts.carpal_tunnel_positive && p_cts.median_distal_latency_ms > 6.5f, "CTS prolongs median distal latency");
  check(p_cts.median_sensory_snap_uv < p23.median_sensory_snap_uv * 0.45f, "CTS drops median SNAP");

  PnsPhysiologyInput poly_in{};
  poly_in.axonal_polyneuropathy_01 = 0.85f;
  const auto p_poly = evaluate_pns_electrophysiology(f23, poly_in);
  check(p_poly.length_dependent_neuropathy && p_poly.sural_sensory_snap_uv < 5.0f, "Polyneuropathy drops Sural SNAP");

  PnsPhysiologyInput demy_in{};
  demy_in.demyelination_01 = 0.90f;
  const auto p_demy = evaluate_pns_electrophysiology(f23, demy_in);
  check(p_demy.demyelinating_slowing && p_demy.median_motor_ncv_mps < 35.0f, "Demyelination markedly slows NCV");

  PnsPhysiologyInput cold_in{};
  cold_in.tissue_temp_c = 28.0f;
  const auto p_cold = evaluate_pns_electrophysiology(f23, cold_in);
  check(p_cold.median_motor_ncv_mps < p23.median_motor_ncv_mps - 8.0f, "Cold limb slows NCV via Q10");

  PnsPhysiologyInput stress_in{};
  stress_in.sympathetic_stress_01 = 0.95f;
  const auto p_stress = evaluate_pns_electrophysiology(f23, stress_in);
  check(p_stress.sympathetic_tone_01 > 0.80f && p_stress.hrv_rmssd_ms < p23.hrv_rmssd_ms * 0.50f,
        "Sympathetic stress elevates sympathetic tone and suppresses vagal HRV");

  const auto c6_dm = lookup_dermatome_myotome("C6");
  const auto s1_dm = lookup_dermatome_myotome("S1");
  check(c6_dm.root_label == "C6" && s1_dm.deep_tendon_reflex == "Achilles DTR (S1)", "Dermatome/Myotome lookup");

  std::printf("[nerv_test] Electrophysiology: F23 MedianNCV=%.1f->%.1fm/s(85y) CTS_DML=%.1fms HRV=%.1f->%.1fms(85y) F-wave=%.1fms H-reflex=%.1fms\n",
              p23.median_motor_ncv_mps, p85.median_motor_ncv_mps, p_cts.median_distal_latency_ms,
              p23.hrv_rmssd_ms, p85.hrv_rmssd_ms, p23.median_f_wave_latency_ms, p23.tibial_h_reflex_latency_ms);

  // 2. Full-Body 3D Cranial + Peripheral + Autonomic Nervous System & morph=1 / rig=1 Invariance
  OsteologySsmModel ssm;
  const std::string ssm_path = find_ssm_path();
  const bool has_ssm = !ssm_path.empty() && ssm.load(ssm_path);
  if (has_ssm) {
    OrganAtlas::register_search_dir_from_file(ssm_path);
  }
  auto build_skel = [&](const BodyGenome& g) {
    const auto d = derive_dimorphism_profile(g);
    ProceduralSkeleton sk = has_ssm ? ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, d, true, 0.0f)
                                    : build_isolated_bone(g, BoneIsolationTarget::FullSkeleton206, 6.0f);
    assign_skeleton_joint_ids(sk, extract_ct_skeleton_rig(sk));
    return sk;
  };

  auto sk_f23 = build_skel(f23);
  auto sk_m25 = build_skel(m25);
  auto sk_f85 = build_skel(f85);
  const size_t base_parts = sk_f23.parts.size();

  const auto rf23 = attach_nervous_system_to_skeleton(sk_f23, f23);
  const auto rm25 = attach_nervous_system_to_skeleton(sk_m25, m25);
  const auto rf85 = attach_nervous_system_to_skeleton(sk_f85, f85);

  check(sk_f23.parts.size() == base_parts + 5u, "5 distinct Nerves_* layers emitted");
  check(rf23.cranial_nerve_trunks >= 40u, "All 12 bilateral CN pairs + V1/V2/V3 + CN VII + Vagus/RLN built");
  check(rf23.spinal_plexus_trunks >= 70u, "Cervical, Brachial & Lumbosacral plexus trunks built");
  check(rf23.autonomic_trunks >= 30u, "Intercostals, Sympathetic Chains & Splanchnic trunks built");
  check(rf23.ganglia_nodes_built >= 95u, "Paravertebral, Prevertebral, Trigeminal & DRG ganglia built");
  check(rf23.total_vertices_added == rm25.total_vertices_added &&
            rf23.total_vertices_added == rf85.total_vertices_added &&
            rf23.total_triangles_added == rm25.total_triangles_added &&
            rf23.total_triangles_added == rf85.total_triangles_added,
        "Strict 1:1 morph=1 vertex/triangle invariance across F23 / M25 / F85");

  bool seen_ganglion_mat = false;
  for (size_t pi = base_parts; pi < sk_f23.parts.size(); ++pi) {
    const auto& pf = sk_f23.parts[pi];
    const auto& pm = sk_m25.parts[pi];
    const auto& pa = sk_f85.parts[pi];
    const size_t nv = pf.positions.size() / 3u;
    check(pf.name.rfind("Nerves_", 0) == 0, "Layer name prefixed Nerves_");
    check(pf.positions.size() == pm.positions.size() && pf.positions.size() == pa.positions.size() &&
              pf.indices.size() == pm.indices.size() && pf.indices.size() == pa.indices.size(),
          "Per-layer exact morph=1 topology match");
    check(pf.vertex_joint_id.size() == nv && pf.vertex_joint_id_b.size() == nv &&
              pf.vertex_joint_w_a.size() == nv && pf.vertex_ao.size() == nv && pf.vertex_material.size() == nv,
          "Complete 2-bone LBS skinning & material arrays on every Nerves_* layer");
    if (pf.material == BoneMaterialKind::AutonomicGanglion) seen_ganglion_mat = true;
    for (float v : pf.positions) check(std::isfinite(v), "Finite nerve vertex position");
    for (float n : pf.normals) check(std::isfinite(n), "Finite nerve vertex normal");
  }
  check(seen_ganglion_mat, "Distinct AutonomicGanglion material layer present");

  const auto cont_sa = audit_nervous_continuity(sk_f23);
  check(cont_sa.sciatic_span_mm > 600.0f, "Lumbosacral/Sciatic/Tibial axis spans > 600 mm");
  if (has_ssm) {
    check(cont_sa.median_hand_reach_gap_mm < 10.0f, "Median digital nerves reach fingertips (<10 mm)");
    check(cont_sa.tibial_foot_reach_gap_mm < 22.0f, "Tibial/Fibular nerves reach forefoot (<22 mm)");
  }
  std::printf("[nerv_test] Standalone F23: CN=%zu, Plexus=%zu, Auto=%zu, Ganglia=%zu, verts=%zu, tris=%zu, pushes=%zu, SciaticSpan=%.0fmm, HandGap=%.1fmm, FootGap=%.1fmm\n",
              rf23.cranial_nerve_trunks, rf23.spinal_plexus_trunks, rf23.autonomic_trunks,
              rf23.ganglia_nodes_built, rf23.total_vertices_added, rf23.total_triangles_added,
              rf23.bone_clearance_pushes, cont_sa.sciatic_span_mm,
              cont_sa.median_hand_reach_gap_mm, cont_sa.tibial_foot_reach_gap_mm);

  // 3. Live Phase 4 Organ + Phase 5A Vascular Co-Registration & Sub-Millimeter Innervation Bridging!
  if (has_ssm) {
    auto sk_live = build_skel(f23);
    CardiacOrganOptions copt{};
    (void)attach_cardiac_organs_to_skeleton(sk_live, f23, copt);
    RespiratoryOrganOptions ropt{};
    (void)attach_respiratory_organs_to_skeleton(sk_live, f23, ropt);
    RenalOrganOptions rnopt{};
    (void)attach_renal_organs_to_skeleton(sk_live, f23, rnopt);
    CnsOrganOptions cnsopt{};
    cnsopt.include_tentorium_dura = false;
    (void)attach_cns_organs_to_skeleton(sk_live, f23, cnsopt);
    VascularBuildOptions vopt{};
    vopt.include_core_aorta_cava_trunks = false;
    (void)attach_systemic_vascular_to_skeleton(sk_live, f23, vopt);

    const auto rlive = attach_nervous_system_to_skeleton(sk_live, f23);
    const auto cont = audit_nervous_continuity(sk_live);
    check(rlive.bridged_live_brainstem, "Bridged live Phase 4 Brainstem");
    check(rlive.bridged_live_diaphragm, "Bridged live Phase 4 Diaphragm domes via Phrenic C3-C5");
    check(rlive.bridged_live_heart_vagus, "Bridged live Phase 4 Heart via Vagus CN X");
    check(rlive.bridged_live_pelvic_viscera, "Bridged live Phase 4 Bladder/Pelvis via Hypogastric Plexus");
    check(cont.brainstem_cn_gap_mm < 3.0f, "Brainstem <-> CN gap < 3 mm");
    check(cont.phrenic_diaphragm_gap_mm < 3.0f, "Phrenic <-> Diaphragm gap < 3 mm");
    check(cont.vagus_heart_gap_mm < 3.0f, "Vagus <-> Heart gap < 3 mm");
    check(cont.pelvic_bladder_gap_mm < 3.0f, "Pelvic Plexus <-> Bladder gap < 3 mm");
    std::printf("[nerv_test] Live Organ Innervation Bridges: BrainstemGap=%.2fmm DiaphragmGap=%.2fmm HeartGap=%.2fmm BladderGap=%.2fmm\n",
                cont.brainstem_cn_gap_mm, cont.phrenic_diaphragm_gap_mm,
                cont.vagus_heart_gap_mm, cont.pelvic_bladder_gap_mm);
  }

  if (g_failures == 0) {
    std::printf("[PASS] bs_nervous_system_test (Phase 5B CN I-XII + Plexuses + Autonomic Chain/Ganglia + NCS/HRV + morph=1/rig=1)\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] bs_nervous_system_test (%d failures)\n", g_failures);
  return 1;
}
