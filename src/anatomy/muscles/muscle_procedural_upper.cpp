// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Closed-form procedural fallback synthesizers (`Muscles_HeadNeck`, `Muscles_TrunkCore`,
 * `Muscles_UpperLimb`) used when the `BMYO0001` clinical myology atlas payload is unavailable.
 * Each region synthesizes its watertight `morph=1` mesh directly onto the live CT bone anchors
 * through `MuscleBuildContext::add_muscle`, so topology and diagnostics match the atlas path.
 * Every numeric expression is preserved verbatim from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"

namespace bs::anatomy::muscle_detail {

void MuscleBuildContext::build_procedural_head_neck() {
  // =================================================================================================
  // 1. HEAD & NECK (`Muscles_HeadNeck`): Broad 3-slip Temporalis fan, Masseter, SCM, Splenius, Scalenus
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::HeadNeck)) {
    auto mesh = make_region_mesh("FMA:71287", "Muscles_HeadNeck");
    const BoneIndex* hd  = get_b("Head");
    const BoneIndex* jaw = get_b("Jaw");
    const BoneIndex* st  = get_b("Sternum");
    const BoneIndex* c4  = get_b("C4");
    const BoneIndex* c7  = get_b("C7");
    const BoneIndex* t2  = get_b("T2");

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* rib1 = get_b(std::string("Rib1") + suf);

      if (hd && jaw) {
        // 1a. Temporalis (3 flush skull-hugging slips filling the temporal fossa -> coronoid process; ZERO bunny-ear winging!)
        const AnchorPoint t_ins = resolve_bone_anchor(jaw, 0.5f + s * 0.40f, 0.78f, 0.44f, {s, 0.15f, 0.15f}, 0.8f);
        const std::array<std::tuple<const char*, float, float, float, float>, 3> temp_slips = {{
            {"TemporalisAnterior",  0.39f, 0.65f, 0.60f, 4.0f},
            {"TemporalisMiddle",    0.42f, 0.66f, 0.44f, 4.2f},
            {"TemporalisPosterior", 0.37f, 0.54f, 0.30f, 3.0f},
        }};
        for (const auto& [tnm, ux_off, uy, uz, pcsa] : temp_slips) {
          const AnchorPoint t_o = resolve_bone_anchor(hd, 0.5f + s * ux_off, uy, uz, {s, 0.14f, (uz - 0.44f)}, 0.0f);
          MuscleLoftSpec sp_t{};
          sp_t.width_origin_mm = 22.0f; sp_t.width_belly_mm = 26.0f; sp_t.width_insert_mm = 8.0f;
          sp_t.thick_belly_mm = 3.8f; sp_t.u_peak = 0.42f; sp_t.t_tendon_prox = 0.05f; sp_t.t_tendon_dist = 0.84f;
          sp_t.bow_out_mm = 0.2f; sp_t.flat_inner = 0.85f; sp_t.avoid = {hd, nullptr, nullptr, nullptr};
          sp_t.has_via1 = true;
          sp_t.via1 = bone_hug_via(hd, 0.5f + s * 0.44f, 0.48f, 0.5f * (uz + 0.44f), {s, 0.02f, (uz - 0.44f)}, 0.8f);
          sp_t.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string(tnm) + suf, "TA2:2107", "Musculus temporalis",
                     "Head", "Jaw", t_o, t_ins, side_out(s, {0.98f, 0.10f, (uz - 0.44f)}),
                     sp_t, MuscleRegionMask::HeadNeck, pcsa, 14.0f, 0.46f);
        }

        // 1b. Masseter (flush sculpted cheek mastication powerhouse: zygomatic arch -> mandibular angle!)
        const AnchorPoint m_o = resolve_bone_anchor(hd, 0.5f + s * 0.44f, 0.34f, 0.56f, {s, -0.05f, 0.35f}, 0.8f);
        const AnchorPoint m_i = resolve_bone_anchor(jaw, 0.5f + s * 0.45f, 0.18f, 0.28f, {s, -0.10f, 0.20f}, 0.8f);
        MuscleLoftSpec sp_m{};
        sp_m.width_origin_mm = 25.0f; sp_m.width_belly_mm = 30.0f; sp_m.width_insert_mm = 25.0f;
        sp_m.thick_belly_mm = 11.5f; sp_m.u_peak = 0.50f; sp_m.t_tendon_prox = 0.06f; sp_m.t_tendon_dist = 0.93f;
        sp_m.bow_out_mm = 1.8f; sp_m.flat_inner = 0.60f; sp_m.avoid = {jaw, nullptr, nullptr, nullptr};
        sp_m.belly_joint_override = static_cast<int>(RigJointId::Mandible);
        add_muscle(mesh, std::string("Masseter") + suf, "TA2:2105", "Musculus masseter",
                   "Head", "Jaw", m_o, m_i, side_out(s, {0.96f, 0.0f, 0.28f}),
                   sp_m, MuscleRegionMask::HeadNeck, 10.6f, 16.0f, 0.44f);

        // 1b2. Mimetic Facial Muscles (Frontalis brow sheet, Zygomaticus Major, Buccinator — paper-thin skull-hugging!)
        {
          const AnchorPoint fr_o = resolve_bone_anchor(hd, 0.5f + s * 0.15f, 0.82f, 0.84f, {s * 0.18f, 0.42f, 0.88f}, 0.0f);
          const AnchorPoint fr_i = resolve_bone_anchor(hd, 0.5f + s * 0.16f, 0.58f, 0.94f, {s * 0.16f, 0.10f, 0.98f}, 0.0f);
          MuscleLoftSpec sp_fr{};
          sp_fr.width_origin_mm = 20.0f; sp_fr.width_belly_mm = 26.0f; sp_fr.width_insert_mm = 22.0f;
          sp_fr.thick_belly_mm = 1.4f; sp_fr.u_peak = 0.50f; sp_fr.t_tendon_prox = 0.22f; sp_fr.t_tendon_dist = 0.94f;
          sp_fr.bow_out_mm = 0.0f; sp_fr.flat_inner = 0.92f; sp_fr.avoid = {hd, nullptr, nullptr, nullptr};
          sp_fr.has_via1 = true;
          sp_fr.via1 = bone_hug_via(hd, 0.5f + s * 0.16f, 0.70f, 0.92f, {s * 0.18f, 0.24f, 0.95f}, 0.3f);
          sp_fr.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string("Frontalis") + suf, "TA2:2058", "Musculus occipitofrontalis (venter frontalis)",
                     "Head", "Head", fr_o, fr_i, side_out(s, {0.18f, 0.24f, 0.95f}),
                     sp_fr, MuscleRegionMask::HeadNeck, 1.4f, 0.0f, 0.54f);

          const AnchorPoint zy_o = resolve_bone_anchor(hd, 0.5f + s * 0.38f, 0.36f, 0.72f, {s * 0.72f, 0.0f, 0.68f}, 0.5f);
          const AnchorPoint zy_i = resolve_bone_anchor(jaw, 0.5f + s * 0.22f, 0.50f, 0.88f, {s * 0.32f, 0.0f, 0.94f}, 0.5f);
          MuscleLoftSpec sp_zy{};
          sp_zy.width_origin_mm = 7.5f; sp_zy.width_belly_mm = 9.0f; sp_zy.width_insert_mm = 7.0f;
          sp_zy.thick_belly_mm = 3.2f; sp_zy.u_peak = 0.50f; sp_zy.t_tendon_prox = 0.06f; sp_zy.t_tendon_dist = 0.94f;
          sp_zy.bow_out_mm = 0.8f; sp_zy.flat_inner = 0.75f; sp_zy.avoid = {hd, jaw, nullptr, nullptr};
          sp_zy.belly_joint_override = static_cast<int>(RigJointId::Cranium);
          add_muscle(mesh, std::string("ZygomaticusMajor") + suf, "TA2:2084", "Musculus zygomaticus major",
                     "Head", "Jaw", zy_o, zy_i, side_out(s, {0.58f, 0.0f, 0.81f}),
                     sp_zy, MuscleRegionMask::HeadNeck, 0.9f, 0.0f, 0.42f);

          const AnchorPoint bu_o = resolve_bone_anchor(hd, 0.5f + s * 0.34f, 0.26f, 0.66f, {s * 0.82f, 0.0f, 0.56f}, 0.4f);
          const AnchorPoint bu_i = resolve_bone_anchor(jaw, 0.5f + s * 0.24f, 0.44f, 0.84f, {s * 0.45f, 0.0f, 0.88f}, 0.4f);
          MuscleLoftSpec sp_bu{};
          sp_bu.width_origin_mm = 14.0f; sp_bu.width_belly_mm = 18.0f; sp_bu.width_insert_mm = 12.0f;
          sp_bu.thick_belly_mm = 3.6f; sp_bu.u_peak = 0.50f; sp_bu.t_tendon_prox = 0.05f; sp_bu.t_tendon_dist = 0.95f;
          sp_bu.bow_out_mm = 1.0f; sp_bu.flat_inner = 0.80f; sp_bu.avoid = {jaw, nullptr, nullptr, nullptr};
          sp_bu.belly_joint_override = static_cast<int>(RigJointId::Mandible);
          add_muscle(mesh, std::string("Buccinator") + suf, "TA2:2089", "Musculus buccinator",
                     "Head", "Jaw", bu_o, bu_i, side_out(s, {0.72f, 0.0f, 0.68f}),
                     sp_bu, MuscleRegionMask::HeadNeck, 1.3f, 0.0f, 0.52f);
        }
      }

      // 1c. Sternocleidomastoid (Sternal + Clavicular sleek sculpted V-neck ribbons)
      if (hd && st) {
        const AnchorPoint scm_o = resolve_bone_anchor(st, 0.5f + s * 0.14f, 0.90f, 0.86f, {s * 0.2f, 0.2f, 1.0f}, 1.0f);
        const AnchorPoint scm_i = resolve_bone_anchor(hd, 0.5f + s * 0.36f, 0.23f, 0.30f, {s * 0.85f, -0.2f, -0.25f}, 1.0f);
        MuscleLoftSpec sp_scm{};
        sp_scm.width_origin_mm = 8.0f; sp_scm.width_belly_mm = 18.0f; sp_scm.width_insert_mm = 14.0f;
        sp_scm.thick_belly_mm = 10.0f; sp_scm.u_peak = 0.54f; sp_scm.t_tendon_prox = 0.12f; sp_scm.t_tendon_dist = 0.91f;
        sp_scm.bow_out_mm = 3.5f; sp_scm.flat_inner = 0.50f; sp_scm.avoid = {c4, c7, nullptr, nullptr};
        sp_scm.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SternocleidomastoidSternal") + suf, "TA2:2166", "Musculus sternocleidomastoideus (caput sternale)",
                   "Sternum", "Head", scm_o, scm_i, side_out(s, {0.72f, 0.05f, 0.68f}), sp_scm, MuscleRegionMask::HeadNeck, 4.4f, 5.0f, 0.42f);
      }
      if (hd && clav) {
        const AnchorPoint scmc_o = resolve_bone_anchor(clav, 0.24f, 0.76f, 0.65f, {0.1f, 0.6f, 0.7f}, 1.0f);
        const AnchorPoint scmc_i = resolve_bone_anchor(hd, 0.5f + s * 0.34f, 0.22f, 0.24f, {s * 0.80f, -0.2f, -0.35f}, 1.0f);
        MuscleLoftSpec sp_scmc{};
        sp_scmc.width_origin_mm = 12.0f; sp_scmc.width_belly_mm = 16.0f; sp_scmc.width_insert_mm = 12.0f;
        sp_scmc.thick_belly_mm = 8.5f; sp_scmc.u_peak = 0.52f; sp_scmc.t_tendon_prox = 0.10f; sp_scmc.t_tendon_dist = 0.91f;
        sp_scmc.bow_out_mm = 3.0f; sp_scmc.flat_inner = 0.50f; sp_scmc.avoid = {c4, nullptr, nullptr, nullptr};
        sp_scmc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SternocleidomastoidClavicular") + suf, "TA2:2166", "Musculus sternocleidomastoideus (caput claviculare)",
                   std::string("Clavicula") + suf, "Head", scmc_o, scmc_i, side_out(s, {0.82f, 0.05f, 0.55f}), sp_scmc, MuscleRegionMask::HeadNeck, 3.2f, 6.0f, 0.44f);
      }
      if (hd && (t2 || c7)) {
        const BoneIndex* sp_orig = t2 ? t2 : c7;
        const AnchorPoint spl_o = resolve_bone_anchor(sp_orig, 0.5f + s * 0.08f, 0.52f, 0.12f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        const AnchorPoint spl_i = resolve_bone_anchor(hd, 0.5f + s * 0.24f, 0.24f, 0.14f, {s * 0.45f, -0.2f, -0.88f}, 1.0f);
        MuscleLoftSpec sp_spl{};
        sp_spl.width_origin_mm = 14.0f; sp_spl.width_belly_mm = 22.0f; sp_spl.width_insert_mm = 18.0f;
        sp_spl.thick_belly_mm = 10.5f; sp_spl.u_peak = 0.54f; sp_spl.t_tendon_prox = 0.08f; sp_spl.t_tendon_dist = 0.91f;
        sp_spl.bow_out_mm = 4.0f; sp_spl.avoid = {c4, c7, nullptr, nullptr};
        sp_spl.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("SpleniusCapitis") + suf, "TA2:2261", "Musculus splenius capitis",
                   sp_orig->mesh->name, "Head", spl_o, spl_i, side_out(s, {0.35f, 0.0f, -0.92f}), sp_spl, MuscleRegionMask::HeadNeck, 4.6f, 6.0f, 0.64f);
      }
      if (c4 && rib1) {
        const AnchorPoint sc_o = resolve_bone_anchor(c4, 0.5f + s * 0.46f, 0.50f, 0.50f, {s, 0.0f, 0.25f}, 1.0f);
        const AnchorPoint sc_i = resolve_bone_anchor(rib1, 0.62f, 0.86f, 0.58f, {0.4f, 0.8f, 0.2f}, 1.0f);
        MuscleLoftSpec sp_sc{};
        sp_sc.width_origin_mm = 10.0f; sp_sc.width_belly_mm = 15.0f; sp_sc.width_insert_mm = 10.0f;
        sp_sc.thick_belly_mm = 8.5f; sp_sc.u_peak = 0.50f; sp_sc.t_tendon_prox = 0.08f; sp_sc.t_tendon_dist = 0.90f;
        sp_sc.bow_out_mm = 2.0f;
        sp_sc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
        add_muscle(mesh, std::string("Scalenus") + suf, "TA2:2174", "Musculus scalenus medius",
                   "C4", std::string("Rib1") + suf, sc_o, sc_i, side_out(s, {0.92f, 0.1f, 0.35f}), sp_sc, MuscleRegionMask::HeadNeck, 2.8f, 8.0f, 0.58f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }
}

void MuscleBuildContext::build_procedural_trunk_core() {
  // =================================================================================================
  // 2. TRUNK & CORE (`Muscles_TrunkCore`): Broad 5-band Pectoralis fan, continuous inscribed Rectus Abdominis
  //    + Linea Alba, 3-band External Oblique, 4-band kite Trapezius, 3-band rib-hugging Latissimus Dorsi,
  //    Erector Spinae, Thoracolumbar Fascia
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::TrunkCore)) {
    auto mesh = make_region_mesh("FMA:71290", "Muscles_TrunkCore");
    const BoneIndex* hd  = get_b("Head");
    const BoneIndex* c5  = get_b("C5");
    const BoneIndex* st  = get_b("Sternum");
    const BoneIndex* xip = get_b_fb("XiphoidProcess", "Sternum");
    const BoneIndex* t1  = get_b("T1");
    const BoneIndex* t4  = get_b("T4");
    const BoneIndex* t7  = get_b("T7");
    const BoneIndex* t10 = get_b("T10");
    const BoneIndex* t11 = get_b("T11");
    const BoneIndex* l3  = get_b("L3");
    const BoneIndex* sac = get_b("Sacrum");
    const BoneIndex* pel_l = get_b("Pelvis_L");
    const BoneIndex* pel_r = get_b("Pelvis_R");

    // 2a. Midline Linea Alba (narrow silvery aponeurosis strip connecting Xiphoid -> Pubic Symphysis)
    if (xip && pel_l && pel_r) {
      const AnchorPoint la_o = resolve_bone_anchor(xip, 0.50f, 0.12f, 0.85f, {0.0f, -0.1f, 1.0f}, 0.6f);
      const AnchorPoint pl_p = resolve_bone_anchor(pel_l, 0.04f, 0.24f, 0.94f, {0.0f, 0.1f, 1.0f}, 0.6f);
      const AnchorPoint pr_p = resolve_bone_anchor(pel_r, 0.04f, 0.24f, 0.94f, {0.0f, 0.1f, 1.0f}, 0.6f);
      AnchorPoint la_i = pl_p;
      la_i.pos = (pl_p.pos + pr_p.pos) * 0.5f;
      la_i.normal = {0.0f, 0.0f, 1.0f};
      MuscleLoftSpec sp_la{};
      sp_la.width_origin_mm = 11.0f; sp_la.width_belly_mm = 13.0f; sp_la.width_insert_mm = 7.5f;
      sp_la.thick_belly_mm = 4.0f; sp_la.u_peak = 0.45f; sp_la.bow_out_mm = 5.5f;
      sp_la.is_aponeurosis = true; sp_la.flat_inner = 0.85f;
      sp_la.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
      add_muscle(mesh, "LineaAlba", "TA2:2372", "Linea alba",
                 xip->mesh->name, "Pelvis_L", la_o, la_i, {0.0f, 0.0f, 1.0f}, sp_la, MuscleRegionMask::TrunkCore, 1.8f, 0.0f, 1.0f);
    }

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* scap = get_b(std::string("Scapula") + suf);
      const BoneIndex* hum  = get_b(std::string("Humerus") + suf);
      const BoneIndex* pel  = get_b(std::string("Pelvis") + suf);
      const BoneIndex* rib2 = get_b(std::string("Rib2") + suf);
      const BoneIndex* rib3 = get_b(std::string("Rib3") + suf);
      const BoneIndex* rib4 = get_b(std::string("Rib4") + suf);
      const BoneIndex* rib5 = get_b(std::string("Rib5") + suf);
      const BoneIndex* rib6 = get_b(std::string("Rib6") + suf);
      const BoneIndex* rib7 = get_b(std::string("Rib7") + suf);
      const BoneIndex* rib8 = get_b(std::string("Rib8") + suf);
      const BoneIndex* rib9 = get_b(std::string("Rib9") + suf);

      // 2b. Pectoralis Major (4 broad flat overlapping sculpted fan sheets -> ZERO gaps, ZERO hot-dog sausages!)
      if (hum && st) {
        const AnchorPoint pec_i1 = resolve_bone_anchor(hum, 0.46f, 0.78f, 0.74f, {0.15f, 0.0f, 0.98f}, 0.6f);
        const AnchorPoint pec_i2 = resolve_bone_anchor(hum, 0.46f, 0.80f, 0.72f, {0.15f, 0.0f, 0.98f}, 0.6f);
        const AnchorPoint pec_i3 = resolve_bone_anchor(hum, 0.45f, 0.82f, 0.70f, {0.15f, 0.0f, 0.98f}, 0.6f);

        if (clav) {
          const AnchorPoint pc_o = resolve_bone_anchor(clav, 0.28f, 0.36f, 0.88f, {0.0f, -0.15f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_pc{};
          sp_pc.width_origin_mm = 42.0f; sp_pc.width_belly_mm = 44.0f; sp_pc.width_insert_mm = 15.0f;
          sp_pc.thick_belly_mm = 8.8f; sp_pc.u_peak = 0.42f; sp_pc.t_tendon_prox = 0.04f; sp_pc.t_tendon_dist = 0.88f;
          sp_pc.bow_out_mm = 2.0f; sp_pc.flat_inner = 0.78f; sp_pc.avoid = {rib2, rib3, clav, nullptr};
          sp_pc.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorClavicular") + suf, "TA2:2324", "Musculus pectoralis major (pars clavicularis)",
                     std::string("Clavicula") + suf, std::string("Humerus") + suf, pc_o, pec_i1,
                     side_out(s, {0.25f, 0.10f, 0.96f}), sp_pc, MuscleRegionMask::TrunkCore, 7.2f, 14.0f, 0.42f);
        }

        // Upper Sternocostal band (manubrium/body junction -> humerus)
        {
          const AnchorPoint ps1_o = resolve_bone_anchor(st, 0.5f + s * 0.22f, 0.70f, 0.90f, {s * 0.08f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_ps{};
          sp_ps.width_origin_mm = 46.0f; sp_ps.width_belly_mm = 54.0f; sp_ps.width_insert_mm = 17.0f;
          sp_ps.thick_belly_mm = 10.2f; sp_ps.u_peak = 0.40f; sp_ps.t_tendon_prox = 0.04f; sp_ps.t_tendon_dist = 0.88f;
          sp_ps.bow_out_mm = 2.4f; sp_ps.flat_inner = 0.78f; sp_ps.avoid = {rib3, rib4, nullptr, nullptr};
          if (rib3) {
            sp_ps.has_via1 = true;
            sp_ps.via1 = bone_hug_via(rib3, 0.54f, 0.50f, 0.92f, {0.25f, 0.0f, 0.96f}, 5.5f);
          }
          sp_ps.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorUpperSternal") + suf, "TA2:2325", "Musculus pectoralis major (pars sternocostalis superior)",
                     "Sternum", std::string("Humerus") + suf, ps1_o, pec_i2,
                     side_out(s, {0.25f, 0.0f, 0.97f}), sp_ps, MuscleRegionMask::TrunkCore, 7.6f, 16.0f, 0.40f);
        }
        // Lower Sternocostal band (mid/lower sternum -> hugs Rib 4/5 -> twists smoothly into humerus)
        {
          const AnchorPoint ps2_o = resolve_bone_anchor(st, 0.5f + s * 0.24f, 0.38f, 0.90f, {s * 0.08f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_ps2{};
          sp_ps2.width_origin_mm = 48.0f; sp_ps2.width_belly_mm = 56.0f; sp_ps2.width_insert_mm = 17.0f;
          sp_ps2.thick_belly_mm = 10.2f; sp_ps2.u_peak = 0.38f; sp_ps2.t_tendon_prox = 0.04f; sp_ps2.t_tendon_dist = 0.88f;
          sp_ps2.bow_out_mm = 2.0f; sp_ps2.flat_inner = 0.78f; sp_ps2.avoid = {rib4, rib5, nullptr, nullptr};
          if (rib4) {
            sp_ps2.has_via1 = true;
            sp_ps2.via1 = bone_hug_via(rib4, 0.60f, 0.48f, 0.90f, {0.35f, 0.0f, 0.94f}, 5.8f);
          }
          sp_ps2.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorLowerSternal") + suf, "TA2:2325", "Musculus pectoralis major (pars sternocostalis inferior)",
                     "Sternum", std::string("Humerus") + suf, ps2_o, pec_i3,
                     side_out(s, {0.30f, -0.05f, 0.95f}), sp_ps2, MuscleRegionMask::TrunkCore, 7.4f, 16.0f, 0.40f);
        }
        // Abdominal/Costal head (Rib 6 margin -> wraps smoothly up into anterior axillary fold!)
        {
          const AnchorPoint pa_o = rib6
              ? resolve_bone_anchor(rib6, 0.16f, 0.45f, 0.96f, {0.10f, -0.1f, 0.99f}, 0.8f)
              : resolve_bone_anchor(st, 0.5f + s * 0.30f, 0.14f, 0.88f, {s * 0.15f, -0.1f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_pa{};
          sp_pa.width_origin_mm = 42.0f; sp_pa.width_belly_mm = 48.0f; sp_pa.width_insert_mm = 16.0f;
          sp_pa.thick_belly_mm = 8.8f; sp_pa.u_peak = 0.38f; sp_pa.t_tendon_prox = 0.05f; sp_pa.t_tendon_dist = 0.88f;
          sp_pa.bow_out_mm = 1.6f; sp_pa.flat_inner = 0.78f; sp_pa.avoid = {rib5, rib6, rib4, nullptr};
          if (rib5) {
            sp_pa.has_via1 = true;
            sp_pa.via1 = bone_hug_via(rib5, 0.70f, 0.50f, 0.86f, {0.46f, 0.0f, 0.88f}, 5.5f);
          }
          sp_pa.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("PectoralisMajorAbdominal") + suf, "TA2:2326", "Musculus pectoralis major (pars abdominalis)",
                     rib6 ? rib6->mesh->name : "Sternum", std::string("Humerus") + suf, pa_o, pec_i3,
                     side_out(s, {0.36f, -0.08f, 0.92f}), sp_pa, MuscleRegionMask::TrunkCore, 6.4f, 18.0f, 0.40f);
        }
      }

      // 2c. Serratus Anterior (2 tight rib-hugging lateral costal slips under scapula)
      if (scap && rib4 && rib7) {
        const AnchorPoint sa1_o = resolve_bone_anchor(rib4, 0.88f, 0.45f, 0.64f, {0.85f, 0.0f, 0.45f}, 1.0f);
        const AnchorPoint sa1_i = resolve_bone_anchor(scap, 0.14f, 0.42f, 0.48f, {-0.4f, 0.0f, 0.6f}, 1.0f);
        MuscleLoftSpec sp_sa{};
        sp_sa.width_origin_mm = 24.0f; sp_sa.width_belly_mm = 30.0f; sp_sa.width_insert_mm = 24.0f;
        sp_sa.thick_belly_mm = 8.0f; sp_sa.u_peak = 0.48f; sp_sa.t_tendon_prox = 0.05f; sp_sa.t_tendon_dist = 0.92f;
        sp_sa.bow_out_mm = 3.5f; sp_sa.flat_inner = 0.36f; sp_sa.avoid = {rib4, rib5, rib6, nullptr};
        sp_sa.belly_joint_override = static_cast<int>(RigJointId::Thorax);
        add_muscle(mesh, std::string("SerratusAnteriorUpper") + suf, "TA2:2331", "Musculus serratus anterior (pars media)",
                   std::string("Rib4") + suf, std::string("Scapula") + suf, sa1_o, sa1_i,
                   side_out(s, {0.96f, 0.0f, 0.15f}), sp_sa, MuscleRegionMask::TrunkCore, 5.4f, 6.0f, 0.56f);

        const AnchorPoint sa2_o = resolve_bone_anchor(rib7, 0.88f, 0.45f, 0.66f, {0.85f, 0.0f, 0.45f}, 1.0f);
        const AnchorPoint sa2_i = resolve_bone_anchor(scap, 0.28f, 0.12f, 0.45f, {0.1f, -0.3f, 0.6f}, 1.0f);
        sp_sa.avoid = {rib6, rib7, rib5, nullptr};
        add_muscle(mesh, std::string("SerratusAnteriorLower") + suf, "TA2:2331", "Musculus serratus anterior (pars inferior)",
                   std::string("Rib7") + suf, std::string("Scapula") + suf, sa2_o, sa2_i,
                   side_out(s, {0.95f, -0.1f, 0.18f}), sp_sa, MuscleRegionMask::TrunkCore, 6.2f, 6.0f, 0.58f);
      }

      // 2d. Rectus Abdominis (ONE continuous midline-flanking sculpted strap with anatomical tendinous inscriptions!)
      if (st && pel) {
        const AnchorPoint ra_o = resolve_bone_anchor(st, 0.5f + s * 0.48f, 0.10f, 0.90f, {s * 0.1f, 0.0f, 1.0f}, 0.8f);
        AnchorPoint ra_o_adj = ra_o;
        ra_o_adj.pos.x = st->center.x + s * 0.032f;  // Flanking Linea Alba seamlessly with zero spine gap!
        const AnchorPoint ra_i = resolve_bone_anchor(pel, 0.08f, 0.24f, 0.95f, {0.0f, 0.1f, 1.0f}, 0.8f);
        AnchorPoint ra_i_adj = ra_i;
        ra_i_adj.pos.x = st->center.x + s * 0.022f;

        MuscleLoftSpec sp_ra{};
        sp_ra.width_origin_mm = 50.0f; sp_ra.width_belly_mm = 52.0f; sp_ra.width_insert_mm = 26.0f;
        sp_ra.thick_belly_mm = 13.5f; sp_ra.u_peak = 0.42f; sp_ra.t_tendon_prox = 0.06f; sp_ra.t_tendon_dist = 0.90f;
        sp_ra.bow_out_mm = 7.0f; sp_ra.flat_inner = 0.45f; sp_ra.rectus_inscriptions = true;
        sp_ra.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("RectusAbdominis") + suf, "TA2:2366", "Musculus rectus abdominis",
                   "Sternum", std::string("Pelvis") + suf, ra_o_adj, ra_i_adj,
                   side_out(s, {0.10f, 0.0f, 0.99f}), sp_ra, MuscleRegionMask::TrunkCore, 12.0f, 2.0f, 0.48f);
      }

      // 2e. External Oblique (3 broad overlapping flat flank sheets closing the anterolateral waist!)
      if (pel && rib6 && rib8 && rib9) {
        const AnchorPoint eo1_o = resolve_bone_anchor(rib6, 0.72f, 0.35f, 0.84f, {0.52f, 0.0f, 0.85f}, 1.0f);
        const AnchorPoint eo1_i = resolve_bone_anchor(pel, 0.64f, 0.66f, 0.86f, {0.42f, 0.1f, 0.90f}, 1.0f);
        MuscleLoftSpec sp_eo{};
        sp_eo.width_origin_mm = 46.0f; sp_eo.width_belly_mm = 52.0f; sp_eo.width_insert_mm = 42.0f;
        sp_eo.thick_belly_mm = 10.0f; sp_eo.u_peak = 0.46f; sp_eo.t_tendon_prox = 0.05f; sp_eo.t_tendon_dist = 0.82f;
        sp_eo.bow_out_mm = 4.5f; sp_eo.flat_inner = 0.40f; sp_eo.avoid = {rib7, rib8, nullptr, nullptr};
        sp_eo.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ExternalObliqueAnterior") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars anterior)",
                   std::string("Rib6") + suf, std::string("Pelvis") + suf, eo1_o, eo1_i,
                   side_out(s, {0.55f, 0.0f, 0.83f}), sp_eo, MuscleRegionMask::TrunkCore, 5.2f, 8.0f, 0.54f);

        const AnchorPoint eo2_o = resolve_bone_anchor(rib8, 0.86f, 0.40f, 0.64f, {0.82f, 0.0f, 0.56f}, 1.0f);
        const AnchorPoint eo2_i = resolve_bone_anchor(pel, 0.82f, 0.80f, 0.72f, {0.75f, 0.2f, 0.62f}, 1.0f);
        sp_eo.width_belly_mm = 50.0f; sp_eo.avoid = {rib8, rib9, nullptr, nullptr};
        add_muscle(mesh, std::string("ExternalObliqueMid") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars intermedia)",
                   std::string("Rib8") + suf, std::string("Pelvis") + suf, eo2_o, eo2_i,
                   side_out(s, {0.84f, 0.0f, 0.54f}), sp_eo, MuscleRegionMask::TrunkCore, 5.0f, 8.0f, 0.54f);

        const AnchorPoint eo3_o = resolve_bone_anchor(rib9, 0.92f, 0.44f, 0.40f, {0.98f, 0.0f, 0.12f}, 1.0f);
        const AnchorPoint eo3_i = resolve_bone_anchor(pel, 0.92f, 0.88f, 0.46f, {0.96f, 0.2f, 0.12f}, 1.0f);
        sp_eo.width_belly_mm = 46.0f; sp_eo.bow_out_mm = 3.5f;
        add_muscle(mesh, std::string("ExternalObliqueLateral") + suf, "TA2:2368", "Musculus obliquus externus abdominis (pars lateralis)",
                   std::string("Rib9") + suf, std::string("Pelvis") + suf, eo3_o, eo3_i,
                   side_out(s, {0.98f, 0.0f, 0.10f}), sp_eo, MuscleRegionMask::TrunkCore, 4.4f, 8.0f, 0.54f);
      }

      // 2f. Trapezius (4 anatomically contoured sheets with concave cervical swoop -> ZERO Dracula bat-wings!)
      if (scap) {
        const BoneIndex* c7_tr = get_b("C7");
        if (hd && clav) {
          const AnchorPoint tu_o = resolve_bone_anchor(hd, 0.5f + s * 0.09f, 0.18f, 0.10f, {s * 0.14f, -0.1f, -0.98f}, 0.6f);
          const AnchorPoint tu_i = resolve_bone_anchor(clav, 0.76f, 0.70f, 0.22f, {0.18f, 0.68f, -0.68f}, 0.6f);
          MuscleLoftSpec sp_tu{};
          sp_tu.width_origin_mm = 15.0f; sp_tu.width_belly_mm = 25.0f; sp_tu.width_insert_mm = 22.0f;
          sp_tu.thick_belly_mm = 7.8f; sp_tu.u_peak = 0.62f; sp_tu.t_tendon_prox = 0.06f; sp_tu.t_tendon_dist = 0.92f;
          sp_tu.bow_out_mm = 1.2f; sp_tu.flat_inner = 0.68f;
          if (c7_tr || c5) {
            const BoneIndex* c_ref = c7_tr ? c7_tr : c5;
            sp_tu.has_via1 = true;
            // Tuck inward tightly along posterolateral neck base to form real concave human neck-shoulder curve!
            sp_tu.via1 = bone_hug_via(c_ref, 0.5f + s * 0.68f, 0.52f, 0.26f, {s * 0.52f, 0.18f, -0.82f}, 11.0f);
          }
          sp_tu.belly_joint_override = static_cast<int>(RigJointId::Cervical);
          add_muscle(mesh, std::string("TrapeziusUpper") + suf, "TA2:2253", "Musculus trapezius (pars descendens)",
                     "Head", std::string("Clavicula") + suf, tu_o, tu_i,
                     side_out(s, {0.28f, 0.35f, -0.89f}), sp_tu, MuscleRegionMask::TrunkCore, 5.4f, 6.0f, 0.58f);
        }
        if (c5 && scap) {
          const AnchorPoint tc_o = resolve_bone_anchor(c5, 0.5f + s * 0.07f, 0.50f, 0.10f, {s * 0.12f, 0.0f, -0.98f}, 0.6f);
          const AnchorPoint tc_i = resolve_bone_anchor(scap, 0.86f, 0.88f, 0.22f, {0.35f, 0.45f, -0.82f}, 0.6f);
          MuscleLoftSpec sp_tc{};
          sp_tc.width_origin_mm = 26.0f; sp_tc.width_belly_mm = 38.0f; sp_tc.width_insert_mm = 24.0f;
          sp_tc.thick_belly_mm = 8.2f; sp_tc.u_peak = 0.52f; sp_tc.t_tendon_prox = 0.06f; sp_tc.t_tendon_dist = 0.92f;
          sp_tc.bow_out_mm = 1.6f; sp_tc.flat_inner = 0.68f;
          if (c7_tr) {
            sp_tc.has_via1 = true;
            sp_tc.via1 = bone_hug_via(c7_tr, 0.5f + s * 0.55f, 0.42f, 0.16f, {s * 0.32f, 0.10f, -0.94f}, 12.0f);
          }
          sp_tc.belly_joint_override = static_cast<int>(RigJointId::Cervical);
          add_muscle(mesh, std::string("TrapeziusCervical") + suf, "TA2:2253", "Musculus trapezius (pars cervicalis)",
                     "C5", std::string("Scapula") + suf, tc_o, tc_i,
                     side_out(s, {0.20f, 0.22f, -0.95f}), sp_tc, MuscleRegionMask::TrunkCore, 4.4f, 5.0f, 0.58f);
        }
        if (t1 && t4) {
          const AnchorPoint tm_o = resolve_bone_anchor(t1, 0.5f + s * 0.08f, 0.50f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.8f);
          const AnchorPoint tm_i = resolve_bone_anchor(scap, 0.78f, 0.82f, 0.16f, {0.2f, 0.22f, -0.95f}, 0.8f);
          MuscleLoftSpec sp_tm{};
          sp_tm.width_origin_mm = 64.0f; sp_tm.width_belly_mm = 68.0f; sp_tm.width_insert_mm = 32.0f;
          sp_tm.thick_belly_mm = 9.0f; sp_tm.u_peak = 0.45f; sp_tm.t_tendon_prox = 0.06f; sp_tm.t_tendon_dist = 0.90f;
          sp_tm.bow_out_mm = 2.0f; sp_tm.flat_inner = 0.72f; sp_tm.avoid = {scap, nullptr, nullptr, nullptr};
          sp_tm.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("TrapeziusMiddle") + suf, "TA2:2254", "Musculus trapezius (pars transversa)",
                     "T1", std::string("Scapula") + suf, tm_o, tm_i,
                     side_out(s, {0.15f, 0.08f, -0.98f}), sp_tm, MuscleRegionMask::TrunkCore, 6.2f, 5.0f, 0.58f);
        }
        if (t10) {
          const AnchorPoint tl_o = resolve_bone_anchor(t10, 0.5f + s * 0.08f, 0.50f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.8f);
          const AnchorPoint tl_i = resolve_bone_anchor(scap, 0.24f, 0.66f, 0.14f, {0.0f, 0.1f, -1.0f}, 0.8f);
          MuscleLoftSpec sp_tl{};
          sp_tl.width_origin_mm = 36.0f; sp_tl.width_belly_mm = 60.0f; sp_tl.width_insert_mm = 28.0f;
          sp_tl.thick_belly_mm = 8.5f; sp_tl.u_peak = 0.54f; sp_tl.t_tendon_prox = 0.08f; sp_tl.t_tendon_dist = 0.89f;
          sp_tl.bow_out_mm = 2.0f; sp_tl.flat_inner = 0.72f; sp_tl.avoid = {scap, rib7, nullptr, nullptr};
          sp_tl.belly_joint_override = static_cast<int>(RigJointId::Thorax);
          add_muscle(mesh, std::string("TrapeziusLower") + suf, "TA2:2255", "Musculus trapezius (pars ascendens)",
                     "T10", std::string("Scapula") + suf, tl_o, tl_i,
                     side_out(s, {0.12f, -0.10f, -0.98f}), sp_tl, MuscleRegionMask::TrunkCore, 5.6f, 5.0f, 0.60f);
        }
      }

      // 2g. Latissimus Dorsi (3 broad overlapping flat rib-hugging V-back sheets -> proximal Humerus!)
      if (hum && t7 && t11 && pel) {
        const AnchorPoint ld_i = resolve_bone_anchor(hum, 0.42f, 0.79f, 0.44f, {-0.4f, 0.0f, -0.5f}, 0.8f);
        const AnchorPoint ld1_o = resolve_bone_anchor(t7, 0.5f + s * 0.12f, 0.45f, 0.10f, {s * 0.15f, 0.0f, -1.0f}, 0.8f);
        MuscleLoftSpec sp_ld{};
        sp_ld.width_origin_mm = 58.0f; sp_ld.width_belly_mm = 68.0f; sp_ld.width_insert_mm = 15.0f;
        sp_ld.thick_belly_mm = 8.5f; sp_ld.u_peak = 0.46f; sp_ld.t_tendon_prox = 0.10f; sp_ld.t_tendon_dist = 0.85f;
        sp_ld.prox_is_aponeurosis = true;
        sp_ld.bow_out_mm = 1.6f; sp_ld.flat_inner = 0.72f; sp_ld.avoid = {scap, rib6, rib7, nullptr};
        sp_ld.belly_joint_override = static_cast<int>(RigJointId::Thorax);
        if (scap) {
          sp_ld.has_via1 = true;
          sp_ld.via1 = bone_hug_via(scap, 0.38f, 0.12f, 0.16f, {0.25f, -0.15f, -0.95f}, 4.2f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiUpper") + suf, "TA2:2256", "Musculus latissimus dorsi (pars vertebralis)",
                   "T7", std::string("Humerus") + suf, ld1_o, ld_i,
                   side_out(s, {0.42f, 0.0f, -0.90f}), sp_ld, MuscleRegionMask::TrunkCore, 7.8f, 10.0f, 0.50f);

        const AnchorPoint ld2_o = resolve_bone_anchor(t11, 0.5f + s * 0.16f, 0.42f, 0.10f, {s * 0.2f, 0.0f, -1.0f}, 0.8f);
        MuscleLoftSpec sp_ld2 = sp_ld;
        sp_ld2.width_origin_mm = 60.0f; sp_ld2.width_belly_mm = 70.0f; sp_ld2.t_tendon_prox = 0.18f;
        sp_ld2.avoid = {rib7, rib8, scap, nullptr};
        if (rib7) {
          sp_ld2.has_via1 = true;
          sp_ld2.via1 = bone_hug_via(rib7, 0.90f, 0.45f, 0.32f, {0.72f, 0.0f, -0.68f}, 3.8f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiMid") + suf, "TA2:2256", "Musculus latissimus dorsi (pars costalis)",
                   "T11", std::string("Humerus") + suf, ld2_o, ld_i,
                   side_out(s, {0.62f, 0.0f, -0.78f}), sp_ld2, MuscleRegionMask::TrunkCore, 8.2f, 10.0f, 0.50f);

        const AnchorPoint ld3_o = resolve_bone_anchor(pel, 0.48f, 0.92f, 0.20f, {0.35f, 0.3f, -0.88f}, 0.8f);
        MuscleLoftSpec sp_ld3 = sp_ld2;
        sp_ld3.width_origin_mm = 48.0f; sp_ld3.width_belly_mm = 60.0f; sp_ld3.t_tendon_prox = 0.24f;
        sp_ld3.avoid = {rib8, rib9, scap, nullptr};
        if (rib9) {
          sp_ld3.has_via1 = true;
          sp_ld3.via1 = bone_hug_via(rib9, 0.92f, 0.50f, 0.34f, {0.84f, 0.0f, -0.54f}, 3.8f);
        }
        add_muscle(mesh, std::string("LatissimusDorsiIliac") + suf, "TA2:2256", "Musculus latissimus dorsi (pars iliaca)",
                   std::string("Pelvis") + suf, std::string("Humerus") + suf, ld3_o, ld_i,
                   side_out(s, {0.78f, 0.0f, -0.62f}), sp_ld3, MuscleRegionMask::TrunkCore, 6.4f, 12.0f, 0.52f);
      }

      // 2h. Erector Spinae & Thoracolumbar Fascia (tightly hugging the lumbar paravertebral gutters!)
      if (sac && t1) {
        const AnchorPoint es_o = resolve_bone_anchor(sac, 0.5f + s * 0.30f, 0.52f, 0.14f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        const AnchorPoint es_i = rib4
            ? resolve_bone_anchor(rib4, 0.24f, 0.50f, 0.10f, {0.2f, 0.0f, -1.0f}, 1.0f)
            : resolve_bone_anchor(t1, 0.5f + s * 0.44f, 0.50f, 0.12f, {s * 0.2f, 0.0f, -1.0f}, 1.0f);
        MuscleLoftSpec sp_es{};
        sp_es.width_origin_mm = 28.0f; sp_es.width_belly_mm = 36.0f; sp_es.width_insert_mm = 22.0f;
        sp_es.thick_belly_mm = 16.0f; sp_es.u_peak = 0.36f; sp_es.t_tendon_prox = 0.12f; sp_es.t_tendon_dist = 0.92f;
        sp_es.prox_is_aponeurosis = true;
        sp_es.bow_out_mm = 5.5f; sp_es.flat_inner = 0.45f; sp_es.avoid = {l3, t10, t7, nullptr};
        sp_es.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ErectorSpinae") + suf, "TA2:2268", "Musculus erector spinae",
                   "Sacrum", rib4 ? (std::string("Rib4") + suf) : "T1", es_o, es_i,
                   side_out(s, {0.22f, 0.0f, -0.97f}), sp_es, MuscleRegionMask::TrunkCore, 15.5f, 10.0f, 0.74f);
      }
      if (sac && t11 && pel) {
        const AnchorPoint tlf_o = resolve_bone_anchor(sac, 0.5f + s * 0.20f, 0.36f, 0.10f, {s * 0.15f, 0.0f, -1.0f}, 0.6f);
        const AnchorPoint tlf_i = resolve_bone_anchor(t11, 0.5f + s * 0.14f, 0.45f, 0.08f, {s * 0.1f, 0.0f, -1.0f}, 0.6f);
        MuscleLoftSpec sp_tlf{};
        sp_tlf.width_origin_mm = 32.0f; sp_tlf.width_belly_mm = 46.0f; sp_tlf.width_insert_mm = 24.0f;
        sp_tlf.thick_belly_mm = 3.8f; sp_tlf.u_peak = 0.46f; sp_tlf.bow_out_mm = 10.0f;
        sp_tlf.is_aponeurosis = true; sp_tlf.flat_inner = 0.85f; sp_tlf.avoid = {l3, nullptr, nullptr, nullptr};
        sp_tlf.belly_joint_override = static_cast<int>(RigJointId::Lumbar);
        add_muscle(mesh, std::string("ThoracolumbarFascia") + suf, "TA2:2322", "Fascia thoracolumbalis",
                   "Sacrum", "T11", tlf_o, tlf_i,
                   side_out(s, {0.25f, 0.0f, -0.97f}), sp_tlf, MuscleRegionMask::TrunkCore, 2.5f, 0.0f, 1.0f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }
}

void MuscleBuildContext::build_procedural_upper_limb() {
  // =================================================================================================
  // 3. UPPER LIMB (`Muscles_UpperLimb`): Tightly cupped 3-head Deltoid, Rotator Cuff, Teres Major,
  //    sculpted Biceps (Long+Short), Brachialis, Triceps (Long+Lat), Brachioradialis, Forearm Flex/Ext
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::UpperLimb)) {
    auto mesh = make_region_mesh("FMA:71294", "Muscles_UpperLimb");
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_arm  = static_cast<int>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const int j_fore = static_cast<int>((si == 0) ? RigJointId::ForearmL : RigJointId::ForearmR);
      const BoneIndex* clav = get_b(std::string("Clavicula") + suf);
      const BoneIndex* scap = get_b(std::string("Scapula") + suf);
      const BoneIndex* hum  = get_b(std::string("Humerus") + suf);
      const BoneIndex* rad  = get_b(std::string("Radius") + suf);
      const BoneIndex* uln  = get_b(std::string("Ulna") + suf);
      const BoneIndex* hm3  = get_b(std::string("HandMeta3") + suf);

      if (hum && scap) {
        const AnchorPoint delt_ins = resolve_bone_anchor(hum, 0.84f, 0.56f, 0.48f, {1.0f, 0.0f, 0.05f}, 1.0f);

        // 3a. Deltoid Anterior (Clavicular head hugging anterolateral humeral head!)
        if (clav) {
          const AnchorPoint da_o = resolve_bone_anchor(clav, 0.78f, 0.50f, 0.84f, {0.2f, 0.25f, 0.94f}, 1.0f);
          MuscleLoftSpec sp_da{};
          sp_da.width_origin_mm = 26.0f; sp_da.width_belly_mm = 32.0f; sp_da.width_insert_mm = 11.0f;
          sp_da.thick_belly_mm = 13.5f; sp_da.u_peak = 0.40f; sp_da.t_tendon_prox = 0.05f; sp_da.t_tendon_dist = 0.88f;
          sp_da.bow_out_mm = 2.5f; sp_da.flat_inner = 0.36f; sp_da.avoid = {hum, nullptr, nullptr, nullptr};
          sp_da.has_via1 = true;
          sp_da.via1 = bone_hug_via(hum, 0.76f, 0.84f, 0.84f, {0.55f, 0.1f, 0.82f}, 8.0f);
          sp_da.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidAnterior") + suf, "TA2:2433", "Musculus deltoideus (pars clavicularis)",
                     std::string("Clavicula") + suf, std::string("Humerus") + suf, da_o, delt_ins,
                     side_out(s, {0.62f, 0.10f, 0.78f}), sp_da, MuscleRegionMask::UpperLimb, 8.6f, 18.0f, 0.52f);
        }
        // 3b. Deltoid Lateral (Acromial cap tightly hugging greater tubercle -> ZERO epaulette air gap!)
        {
          const AnchorPoint dl_o = resolve_bone_anchor(scap, 0.96f, 0.92f, 0.36f, {0.85f, 0.50f, 0.10f}, 1.0f);
          MuscleLoftSpec sp_dl{};
          sp_dl.width_origin_mm = 28.0f; sp_dl.width_belly_mm = 40.0f; sp_dl.width_insert_mm = 13.0f;
          sp_dl.thick_belly_mm = 15.5f; sp_dl.u_peak = 0.38f; sp_dl.t_tendon_prox = 0.05f; sp_dl.t_tendon_dist = 0.86f;
          sp_dl.bow_out_mm = 2.5f; sp_dl.flat_inner = 0.36f; sp_dl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_dl.has_via1 = true;
          sp_dl.via1 = bone_hug_via(hum, 0.94f, 0.84f, 0.48f, {0.98f, 0.12f, 0.04f}, 9.0f);
          sp_dl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidLateral") + suf, "TA2:2434", "Musculus deltoideus (pars acromialis)",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, dl_o, delt_ins,
                     side_out(s, {0.98f, 0.12f, 0.04f}), sp_dl, MuscleRegionMask::UpperLimb, 12.2f, 22.0f, 0.54f);
        }
        // 3c. Deltoid Posterior (Scapular spine head hugging posterior humeral head!)
        {
          const AnchorPoint dp_o = resolve_bone_anchor(scap, 0.68f, 0.78f, 0.10f, {0.25f, 0.15f, -0.95f}, 1.0f);
          MuscleLoftSpec sp_dp{};
          sp_dp.width_origin_mm = 28.0f; sp_dp.width_belly_mm = 34.0f; sp_dp.width_insert_mm = 11.0f;
          sp_dp.thick_belly_mm = 13.5f; sp_dp.u_peak = 0.40f; sp_dp.t_tendon_prox = 0.06f; sp_dp.t_tendon_dist = 0.88f;
          sp_dp.bow_out_mm = 2.5f; sp_dp.flat_inner = 0.36f; sp_dp.avoid = {hum, nullptr, nullptr, nullptr};
          sp_dp.has_via1 = true;
          sp_dp.via1 = bone_hug_via(hum, 0.80f, 0.83f, 0.18f, {0.60f, 0.05f, -0.80f}, 8.0f);
          sp_dp.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("DeltoidPosterior") + suf, "TA2:2435", "Musculus deltoideus (pars spinalis)",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, dp_o, delt_ins,
                     side_out(s, {0.62f, 0.05f, -0.78f}), sp_dp, MuscleRegionMask::UpperLimb, 7.8f, 18.0f, 0.54f);
        }
        // 3d. Supraspinatus, Infraspinatus, Teres Major
        {
          const AnchorPoint sup_o = resolve_bone_anchor(scap, 0.35f, 0.88f, 0.32f, {0.0f, 0.85f, -0.45f}, 1.0f);
          const AnchorPoint sup_i = resolve_bone_anchor(hum, 0.72f, 0.96f, 0.52f, {0.5f, 0.85f, 0.0f}, 1.0f);
          MuscleLoftSpec sp_rot{};
          sp_rot.width_origin_mm = 18.0f; sp_rot.width_belly_mm = 24.0f; sp_rot.width_insert_mm = 10.0f;
          sp_rot.thick_belly_mm = 11.0f; sp_rot.u_peak = 0.42f; sp_rot.t_tendon_prox = 0.06f; sp_rot.t_tendon_dist = 0.80f;
          sp_rot.bow_out_mm = 2.5f; sp_rot.flat_inner = 0.42f;
          sp_rot.belly_joint_override = static_cast<int>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
          add_muscle(mesh, std::string("Supraspinatus") + suf, "TA2:2436", "Musculus supraspinatus",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, sup_o, sup_i,
                     side_out(s, {0.15f, 0.96f, -0.20f}), sp_rot, MuscleRegionMask::UpperLimb, 5.2f, 12.0f, 0.55f);

          const AnchorPoint inf_o = resolve_bone_anchor(scap, 0.28f, 0.48f, 0.14f, {0.0f, 0.0f, -1.0f}, 1.0f);
          const AnchorPoint inf_i = resolve_bone_anchor(hum, 0.76f, 0.92f, 0.26f, {0.5f, 0.1f, -0.85f}, 1.0f);
          sp_rot.width_origin_mm = 32.0f; sp_rot.width_belly_mm = 40.0f; sp_rot.width_insert_mm = 12.0f;
          sp_rot.thick_belly_mm = 12.0f; sp_rot.t_tendon_dist = 0.82f; sp_rot.bow_out_mm = 4.0f;
          add_muscle(mesh, std::string("Infraspinatus") + suf, "TA2:2437", "Musculus infraspinatus",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, inf_o, inf_i,
                     side_out(s, {0.15f, 0.0f, -0.98f}), sp_rot, MuscleRegionMask::UpperLimb, 8.8f, 18.0f, 0.52f);

          const AnchorPoint tm_o = resolve_bone_anchor(scap, 0.44f, 0.18f, 0.24f, {0.2f, -0.2f, -0.92f}, 1.0f);
          const AnchorPoint tm_i = resolve_bone_anchor(hum, 0.36f, 0.78f, 0.46f, {-0.5f, 0.0f, -0.6f}, 1.0f);
          sp_rot.width_origin_mm = 22.0f; sp_rot.width_belly_mm = 26.0f; sp_rot.width_insert_mm = 11.0f;
          sp_rot.thick_belly_mm = 13.0f; sp_rot.bow_out_mm = 3.5f;
          add_muscle(mesh, std::string("TeresMajor") + suf, "TA2:2439", "Musculus teres major",
                     std::string("Scapula") + suf, std::string("Humerus") + suf, tm_o, tm_i,
                     side_out(s, {0.35f, -0.15f, -0.92f}), sp_rot, MuscleRegionMask::UpperLimb, 6.6f, 15.0f, 0.46f);
        }

        // 3e. Biceps Brachii (Long + Short heads tightly hugging anterior Humerus -> Radial tuberosity!)
        if (rad) {
          const AnchorPoint bic_ins = resolve_bone_anchor(rad, 0.22f, 0.85f, 0.74f, {-0.2f, 0.1f, 0.95f}, 1.0f);
          const AnchorPoint bl_o = resolve_bone_anchor(scap, 0.88f, 0.72f, 0.66f, {0.3f, 0.5f, 0.80f}, 1.0f);
          const AnchorPoint bs_o = resolve_bone_anchor(scap, 0.80f, 0.80f, 0.92f, {0.1f, 0.1f, 0.98f}, 1.0f);

          MuscleLoftSpec sp_bl{};
          sp_bl.width_origin_mm = 7.0f; sp_bl.width_belly_mm = 24.0f; sp_bl.width_insert_mm = 8.0f;
          sp_bl.thick_belly_mm = 19.0f; sp_bl.u_peak = 0.52f; sp_bl.t_tendon_prox = 0.22f; sp_bl.t_tendon_dist = 0.84f;
          sp_bl.bow_out_mm = 2.5f; sp_bl.flat_inner = 0.52f; sp_bl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_bl.has_via1 = true;
          sp_bl.via1 = bone_hug_via(hum, 0.62f, 0.50f, 0.90f, {0.25f, 0.0f, 0.97f}, 11.0f);
          sp_bl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("BicepsBrachiiLong") + suf, "TA2:2455", "Musculus biceps brachii (caput longum)",
                     std::string("Scapula") + suf, std::string("Radius") + suf, bl_o, bic_ins,
                     side_out(s, {0.24f, 0.0f, 0.97f}), sp_bl, MuscleRegionMask::UpperLimb, 5.4f, 0.0f, 0.44f);

          MuscleLoftSpec sp_bs = sp_bl;
          sp_bs.width_origin_mm = 8.0f; sp_bs.width_belly_mm = 23.0f; sp_bs.thick_belly_mm = 18.0f;
          sp_bs.t_tendon_prox = 0.16f; sp_bs.u_peak = 0.50f;
          sp_bs.via1 = bone_hug_via(hum, 0.36f, 0.50f, 0.90f, {-0.22f, 0.0f, 0.97f}, 10.5f);
          add_muscle(mesh, std::string("BicepsBrachiiShort") + suf, "TA2:2456", "Musculus biceps brachii (caput breve)",
                     std::string("Scapula") + suf, std::string("Radius") + suf, bs_o, bic_ins,
                     side_out(s, {-0.22f, 0.0f, 0.97f}), sp_bs, MuscleRegionMask::UpperLimb, 4.6f, 0.0f, 0.44f);
        }

        // 3f. Brachialis & Triceps Brachii (Long + Lateral tightly hugging posterior Humerus!)
        if (uln) {
          const AnchorPoint br_o = resolve_bone_anchor(hum, 0.50f, 0.48f, 0.84f, {0.0f, 0.0f, 1.0f}, 1.0f);
          const AnchorPoint br_i = resolve_bone_anchor(uln, 0.45f, 0.86f, 0.84f, {0.0f, 0.1f, 0.98f}, 1.0f);
          MuscleLoftSpec sp_br{};
          sp_br.width_origin_mm = 22.0f; sp_br.width_belly_mm = 28.0f; sp_br.width_insert_mm = 11.0f;
          sp_br.thick_belly_mm = 14.0f; sp_br.u_peak = 0.48f; sp_br.t_tendon_prox = 0.06f; sp_br.t_tendon_dist = 0.86f;
          sp_br.bow_out_mm = 4.5f; sp_br.avoid = {hum, nullptr, nullptr, nullptr};
          sp_br.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("Brachialis") + suf, "TA2:2459", "Musculus brachialis",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, br_o, br_i,
                     side_out(s, {0.05f, 0.0f, 0.99f}), sp_br, MuscleRegionMask::UpperLimb, 7.6f, 8.0f, 0.48f);

          const AnchorPoint tri_ins = resolve_bone_anchor(uln, 0.50f, 0.96f, 0.12f, {0.0f, 0.3f, -0.95f}, 1.0f);
          const AnchorPoint tl_o = resolve_bone_anchor(scap, 0.82f, 0.56f, 0.40f, {0.2f, -0.3f, -0.92f}, 1.0f);
          MuscleLoftSpec sp_trl{};
          sp_trl.width_origin_mm = 12.0f; sp_trl.width_belly_mm = 28.0f; sp_trl.width_insert_mm = 14.0f;
          sp_trl.thick_belly_mm = 20.0f; sp_trl.u_peak = 0.42f; sp_trl.t_tendon_prox = 0.12f; sp_trl.t_tendon_dist = 0.72f;
          sp_trl.bow_out_mm = 2.5f; sp_trl.flat_inner = 0.50f; sp_trl.avoid = {hum, nullptr, nullptr, nullptr};
          sp_trl.has_via1 = true;
          sp_trl.via1 = bone_hug_via(hum, 0.34f, 0.56f, 0.12f, {-0.25f, 0.0f, -0.97f}, 11.0f);
          sp_trl.belly_joint_override = j_arm;
          add_muscle(mesh, std::string("TricepsLong") + suf, "TA2:2461", "Musculus triceps brachii (caput longum)",
                     std::string("Scapula") + suf, std::string("Ulna") + suf, tl_o, tri_ins,
                     side_out(s, {-0.24f, 0.0f, -0.97f}), sp_trl, MuscleRegionMask::UpperLimb, 10.2f, 12.0f, 0.36f);

          const AnchorPoint tlat_o = resolve_bone_anchor(hum, 0.78f, 0.76f, 0.18f, {0.65f, 0.0f, -0.75f}, 1.0f);
          MuscleLoftSpec sp_trlat = sp_trl;
          sp_trlat.width_origin_mm = 16.0f; sp_trlat.width_belly_mm = 27.0f; sp_trlat.thick_belly_mm = 18.0f;
          sp_trlat.u_peak = 0.36f; sp_trlat.t_tendon_dist = 0.70f;
          sp_trlat.via1 = bone_hug_via(hum, 0.72f, 0.54f, 0.14f, {0.55f, 0.0f, -0.84f}, 10.0f);
          add_muscle(mesh, std::string("TricepsLateral") + suf, "TA2:2462", "Musculus triceps brachii (caput laterale)",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, tlat_o, tri_ins,
                     side_out(s, {0.55f, 0.0f, -0.83f}), sp_trlat, MuscleRegionMask::UpperLimb, 9.4f, 14.0f, 0.34f);

          // Triceps Medial head (deep distal posterior elbow fill!)
          const AnchorPoint tmed_o = resolve_bone_anchor(hum, 0.46f, 0.52f, 0.22f, {-0.15f, 0.0f, -0.98f}, 0.8f);
          MuscleLoftSpec sp_trmed = sp_trl;
          sp_trmed.width_origin_mm = 18.0f; sp_trmed.width_belly_mm = 26.0f; sp_trmed.thick_belly_mm = 14.0f;
          sp_trmed.u_peak = 0.52f; sp_trmed.t_tendon_prox = 0.05f; sp_trmed.t_tendon_dist = 0.86f;
          sp_trmed.has_via1 = false; sp_trmed.bow_out_mm = 2.0f;
          add_muscle(mesh, std::string("TricepsMedial") + suf, "TA2:2463", "Musculus triceps brachii (caput mediale)",
                     std::string("Humerus") + suf, std::string("Ulna") + suf, tmed_o, tri_ins,
                     side_out(s, {0.0f, 0.0f, -1.0f}), sp_trmed, MuscleRegionMask::UpperLimb, 6.2f, 12.0f, 0.56f);
        }

        // 3g. Brachioradialis + Full Forearm Flexor/Extensor Sleeve + Hand Thenar/Hypothenar Pads!
        if (rad && uln) {
          const int j_hand = static_cast<int>((si == 0) ? RigJointId::HandL : RigJointId::HandR);
          const BoneIndex* hm1 = get_b(std::string("HandMeta1") + suf);
          const BoneIndex* hm5 = get_b(std::string("HandMeta5") + suf);

          const AnchorPoint brr_o = resolve_bone_anchor(hum, 0.86f, 0.22f, 0.56f, {0.90f, 0.0f, 0.40f}, 0.8f);
          const AnchorPoint brr_i = resolve_bone_anchor(rad, 0.86f, 0.08f, 0.62f, {0.90f, 0.0f, 0.40f}, 0.8f);
          MuscleLoftSpec sp_brr{};
          sp_brr.width_origin_mm = 13.0f; sp_brr.width_belly_mm = 24.0f; sp_brr.width_insert_mm = 7.0f;
          sp_brr.thick_belly_mm = 16.0f; sp_brr.u_peak = 0.30f; sp_brr.t_tendon_prox = 0.06f; sp_brr.t_tendon_dist = 0.66f;
          sp_brr.bow_out_mm = 4.0f; sp_brr.avoid = {rad, hum, nullptr, nullptr};
          sp_brr.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("Brachioradialis") + suf, "TA2:2488", "Musculus brachioradialis",
                     std::string("Humerus") + suf, std::string("Radius") + suf, brr_o, brr_i,
                     side_out(s, {0.82f, 0.0f, 0.56f}), sp_brr, MuscleRegionMask::UpperLimb, 3.6f, 2.0f, 0.42f);

          // Pronator Teres (oblique cubital crease contour from medial epicondyle -> mid lateral radius)
          const AnchorPoint pt_o = resolve_bone_anchor(hum, 0.14f, 0.14f, 0.64f, {-0.65f, 0.0f, 0.76f}, 0.8f);
          const AnchorPoint pt_i = resolve_bone_anchor(rad, 0.78f, 0.54f, 0.70f, {0.65f, 0.0f, 0.76f}, 0.8f);
          MuscleLoftSpec sp_pt{};
          sp_pt.width_origin_mm = 13.0f; sp_pt.width_belly_mm = 19.0f; sp_pt.width_insert_mm = 10.0f;
          sp_pt.thick_belly_mm = 12.0f; sp_pt.u_peak = 0.45f; sp_pt.t_tendon_prox = 0.06f; sp_pt.t_tendon_dist = 0.88f;
          sp_pt.bow_out_mm = 3.0f; sp_pt.avoid = {rad, uln, nullptr, nullptr};
          sp_pt.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("PronatorTeres") + suf, "TA2:2470", "Musculus pronator teres",
                     std::string("Humerus") + suf, std::string("Radius") + suf, pt_o, pt_i,
                     side_out(s, {0.0f, 0.0f, 1.0f}), sp_pt, MuscleRegionMask::UpperLimb, 3.4f, 9.0f, 0.46f);

          const AnchorPoint flx_o = resolve_bone_anchor(hum, 0.12f, 0.12f, 0.52f, {-0.80f, 0.0f, 0.58f}, 0.8f);
          const AnchorPoint flx_i = hm3
              ? resolve_bone_anchor(hm3, 0.50f, 0.86f, 0.84f, {0.0f, 0.0f, 1.0f}, 0.8f)
              : resolve_bone_anchor(rad, 0.38f, 0.05f, 0.84f, {0.0f, 0.0f, 1.0f}, 0.8f);
          MuscleLoftSpec sp_flx{};
          sp_flx.width_origin_mm = 15.0f; sp_flx.width_belly_mm = 33.0f; sp_flx.width_insert_mm = 9.5f;
          sp_flx.thick_belly_mm = 18.5f; sp_flx.u_peak = 0.28f; sp_flx.t_tendon_prox = 0.06f; sp_flx.t_tendon_dist = 0.65f;
          sp_flx.bow_out_mm = 4.5f; sp_flx.avoid = {uln, rad, nullptr, nullptr};
          sp_flx.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ForearmFlexors") + suf, "TA2:2469", "Musculi flexores antebrachii",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, flx_o, flx_i,
                     side_out(s, {-0.26f, 0.0f, 0.96f}), sp_flx, MuscleRegionMask::UpperLimb, 9.2f, 10.0f, 0.46f);

          // Flexor Carpi Ulnaris (fills ulnar medial forearm silhouette!)
          const AnchorPoint fcu_o = resolve_bone_anchor(uln, 0.22f, 0.90f, 0.34f, {-0.85f, 0.0f, -0.35f}, 0.8f);
          const AnchorPoint fcu_i = hm5
              ? resolve_bone_anchor(hm5, 0.35f, 0.90f, 0.72f, {-0.65f, 0.0f, 0.75f}, 0.8f)
              : resolve_bone_anchor(uln, 0.25f, 0.06f, 0.68f, {-0.75f, 0.0f, 0.65f}, 0.8f);
          MuscleLoftSpec sp_fcu{};
          sp_fcu.width_origin_mm = 12.0f; sp_fcu.width_belly_mm = 21.0f; sp_fcu.width_insert_mm = 7.0f;
          sp_fcu.thick_belly_mm = 14.0f; sp_fcu.u_peak = 0.34f; sp_fcu.t_tendon_prox = 0.06f; sp_fcu.t_tendon_dist = 0.72f;
          sp_fcu.bow_out_mm = 3.0f; sp_fcu.avoid = {uln, nullptr, nullptr, nullptr};
          sp_fcu.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("FlexorCarpiUlnaris") + suf, "TA2:2474", "Musculus flexor carpi ulnaris",
                     std::string("Ulna") + suf, hm5 ? hm5->mesh->name : uln->mesh->name, fcu_o, fcu_i,
                     side_out(s, {-0.92f, 0.0f, 0.36f}), sp_fcu, MuscleRegionMask::UpperLimb, 3.8f, 12.0f, 0.48f);

          const AnchorPoint ext_o = resolve_bone_anchor(hum, 0.88f, 0.12f, 0.34f, {0.82f, 0.0f, -0.56f}, 0.8f);
          const AnchorPoint ext_i = hm3
              ? resolve_bone_anchor(hm3, 0.50f, 0.82f, 0.16f, {0.0f, 0.0f, -1.0f}, 0.8f)
              : resolve_bone_anchor(rad, 0.55f, 0.05f, 0.16f, {0.0f, 0.0f, -1.0f}, 0.8f);
          MuscleLoftSpec sp_ext{};
          sp_ext.width_origin_mm = 14.0f; sp_ext.width_belly_mm = 30.0f; sp_ext.width_insert_mm = 9.0f;
          sp_ext.thick_belly_mm = 16.0f; sp_ext.u_peak = 0.28f; sp_ext.t_tendon_prox = 0.06f; sp_ext.t_tendon_dist = 0.66f;
          sp_ext.bow_out_mm = 4.0f; sp_ext.avoid = {rad, uln, nullptr, nullptr};
          sp_ext.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ForearmExtensors") + suf, "TA2:2491", "Musculi extensores antebrachii",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, ext_o, ext_i,
                     side_out(s, {0.28f, 0.0f, -0.96f}), sp_ext, MuscleRegionMask::UpperLimb, 6.8f, 9.0f, 0.46f);

          // Extensor Carpi Radialis (fills lateral dorsal forearm ridge!)
          const AnchorPoint ecr_o = resolve_bone_anchor(hum, 0.90f, 0.16f, 0.44f, {0.95f, 0.0f, -0.25f}, 0.8f);
          const AnchorPoint ecr_i = hm3
              ? resolve_bone_anchor(hm3, 0.72f, 0.86f, 0.24f, {0.55f, 0.0f, -0.82f}, 0.8f)
              : resolve_bone_anchor(rad, 0.78f, 0.06f, 0.28f, {0.70f, 0.0f, -0.70f}, 0.8f);
          MuscleLoftSpec sp_ecr{};
          sp_ecr.width_origin_mm = 12.0f; sp_ecr.width_belly_mm = 20.0f; sp_ecr.width_insert_mm = 6.5f;
          sp_ecr.thick_belly_mm = 13.0f; sp_ecr.u_peak = 0.28f; sp_ecr.t_tendon_prox = 0.06f; sp_ecr.t_tendon_dist = 0.64f;
          sp_ecr.bow_out_mm = 3.0f; sp_ecr.avoid = {rad, nullptr, nullptr, nullptr};
          sp_ecr.belly_joint_override = j_fore;
          add_muscle(mesh, std::string("ExtensorCarpiRadialis") + suf, "TA2:2489", "Musculus extensor carpi radialis longus",
                     std::string("Humerus") + suf, hm3 ? hm3->mesh->name : rad->mesh->name, ecr_o, ecr_i,
                     side_out(s, {0.90f, 0.0f, -0.42f}), sp_ecr, MuscleRegionMask::UpperLimb, 3.2f, 8.0f, 0.46f);

          // Intrinsic Hand Palm Pads: Thenar & Hypothenar Eminences!
          if (hm1) {
            const AnchorPoint th_o = resolve_bone_anchor(hm1, 0.35f, 0.88f, 0.80f, {-0.20f, 0.0f, 0.98f}, 0.5f);
            const AnchorPoint th_i = resolve_bone_anchor(hm1, 0.55f, 0.14f, 0.84f, {0.20f, 0.0f, 0.98f}, 0.5f);
            MuscleLoftSpec sp_th{};
            sp_th.width_origin_mm = 16.0f; sp_th.width_belly_mm = 22.0f; sp_th.width_insert_mm = 10.0f;
            sp_th.thick_belly_mm = 12.0f; sp_th.u_peak = 0.44f; sp_th.t_tendon_prox = 0.04f; sp_th.t_tendon_dist = 0.92f;
            sp_th.bow_out_mm = 3.2f; sp_th.flat_inner = 0.65f; sp_th.avoid = {hm1, nullptr, nullptr, nullptr};
            sp_th.belly_joint_override = j_hand;
            add_muscle(mesh, std::string("ThenarEminence") + suf, "TA2:2513", "Musculi thenaris",
                       hm1->mesh->name, hm1->mesh->name, th_o, th_i,
                       side_out(s, {0.25f, 0.0f, 0.96f}), sp_th, MuscleRegionMask::UpperLimb, 2.2f, 6.0f, 0.54f);
          }
          if (hm5) {
            const AnchorPoint hy_o = resolve_bone_anchor(hm5, 0.30f, 0.90f, 0.80f, {-0.45f, 0.0f, 0.88f}, 0.5f);
            const AnchorPoint hy_i = resolve_bone_anchor(hm5, 0.40f, 0.14f, 0.80f, {-0.45f, 0.0f, 0.88f}, 0.5f);
            MuscleLoftSpec sp_hy{};
            sp_hy.width_origin_mm = 11.0f; sp_hy.width_belly_mm = 15.0f; sp_hy.width_insert_mm = 8.0f;
            sp_hy.thick_belly_mm = 9.5f; sp_hy.u_peak = 0.46f; sp_hy.t_tendon_prox = 0.04f; sp_hy.t_tendon_dist = 0.92f;
            sp_hy.bow_out_mm = 2.4f; sp_hy.flat_inner = 0.65f; sp_hy.avoid = {hm5, nullptr, nullptr, nullptr};
            sp_hy.belly_joint_override = j_hand;
            add_muscle(mesh, std::string("HypothenarEminence") + suf, "TA2:2517", "Musculi hypothenaris",
                       hm5->mesh->name, hm5->mesh->name, hy_o, hy_i,
                       side_out(s, {-0.45f, 0.0f, 0.89f}), sp_hy, MuscleRegionMask::UpperLimb, 1.6f, 6.0f, 0.54f);
          }
        }
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }
}

}  // namespace bs::anatomy::muscle_detail
