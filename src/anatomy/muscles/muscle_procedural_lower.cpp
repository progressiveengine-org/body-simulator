// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Closed-form procedural fallback synthesizers (`Muscles_HipThigh`, `Muscles_LowerLeg`) used when
 * the `BMYO0001` clinical myology atlas payload is unavailable. Each region synthesizes its
 * watertight `morph=1` mesh directly onto the live CT bone anchors through
 * `MuscleBuildContext::add_muscle`, so topology and diagnostics match the atlas path.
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

void MuscleBuildContext::build_procedural_hip_thigh() {
  // =================================================================================================
  // 4. HIP & THIGH (`Muscles_HipThigh`): Cohesive bone-hugging Quadriceps, Glutes, IT Band,
  //    Sartorius, Adductors, Iliopsoas, Hamstrings (ZERO floating lateral bow-handles!)
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh)) {
    auto mesh = make_region_mesh("FMA:71297", "Muscles_HipThigh");
    const BoneIndex* sac = get_b("Sacrum");
    const BoneIndex* l3  = get_b("L3");

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_thigh = static_cast<int>((si == 0) ? RigJointId::ThighL : RigJointId::ThighR);
      const BoneIndex* pel = get_b(std::string("Pelvis") + suf);
      const BoneIndex* fem = get_b(std::string("Femur") + suf);
      const BoneIndex* pat = get_b(std::string("Patella") + suf);
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib = get_b(std::string("Fibula") + suf);

      if (pel && fem) {
        // 4a. Gluteus Maximus (3 wide overlapping sculpted posterior hip bundles -> cohesive gluteal hemisphere!)
        const AnchorPoint gm1_o = resolve_bone_anchor(pel, 0.46f, 0.86f, 0.14f, {0.20f, 0.25f, -0.94f}, 0.8f);
        const AnchorPoint gm1_i = resolve_bone_anchor(fem, 0.86f, 0.74f, 0.28f, {0.85f, 0.0f, -0.52f}, 0.8f);
        MuscleLoftSpec sp_gm{};
        sp_gm.width_origin_mm = 54.0f; sp_gm.width_belly_mm = 70.0f; sp_gm.width_insert_mm = 32.0f;
        sp_gm.thick_belly_mm = 24.0f; sp_gm.u_peak = 0.46f; sp_gm.t_tendon_prox = 0.05f; sp_gm.t_tendon_dist = 0.88f;
        sp_gm.bow_out_mm = 9.0f; sp_gm.flat_inner = 0.66f; sp_gm.avoid = {pel, fem, nullptr, nullptr};
        sp_gm.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
        add_muscle(mesh, std::string("GluteusMaximusUpper") + suf, "TA2:2602", "Musculus gluteus maximus (pars superior)",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, gm1_o, gm1_i,
                   side_out(s, {0.42f, 0.08f, -0.90f}), sp_gm, MuscleRegionMask::HipThigh, 13.5f, 16.0f, 0.52f);

        const AnchorPoint gm2_o = sac
            ? resolve_bone_anchor(sac, 0.5f + s * 0.36f, 0.56f, 0.12f, {s * 0.15f, 0.0f, -0.98f}, 0.8f)
            : resolve_bone_anchor(pel, 0.22f, 0.54f, 0.12f, {0.10f, 0.0f, -0.99f}, 0.8f);
        const AnchorPoint gm2_i = resolve_bone_anchor(fem, 0.78f, 0.70f, 0.20f, {0.65f, 0.0f, -0.76f}, 0.8f);
        sp_gm.width_origin_mm = 58.0f; sp_gm.width_belly_mm = 74.0f; sp_gm.width_insert_mm = 34.0f;
        sp_gm.thick_belly_mm = 27.0f; sp_gm.bow_out_mm = 12.0f;
        add_muscle(mesh, std::string("GluteusMaximusMid") + suf, "TA2:2602", "Musculus gluteus maximus (pars media)",
                   sac ? "Sacrum" : pel->mesh->name, std::string("Femur") + suf, gm2_o, gm2_i,
                   side_out(s, {0.32f, 0.0f, -0.95f}), sp_gm, MuscleRegionMask::HipThigh, 16.5f, 18.0f, 0.52f);

        const AnchorPoint gm3_o = sac
            ? resolve_bone_anchor(sac, 0.5f + s * 0.26f, 0.24f, 0.16f, {s * 0.10f, -0.15f, -0.98f}, 0.8f)
            : resolve_bone_anchor(pel, 0.26f, 0.22f, 0.18f, {0.10f, -0.15f, -0.98f}, 0.8f);
        const AnchorPoint gm3_i = resolve_bone_anchor(fem, 0.68f, 0.64f, 0.18f, {0.45f, 0.0f, -0.89f}, 0.8f);
        sp_gm.width_origin_mm = 52.0f; sp_gm.width_belly_mm = 66.0f; sp_gm.width_insert_mm = 30.0f;
        sp_gm.thick_belly_mm = 24.0f; sp_gm.bow_out_mm = 10.5f;
        add_muscle(mesh, std::string("GluteusMaximusLower") + suf, "TA2:2602", "Musculus gluteus maximus (pars inferior)",
                   sac ? "Sacrum" : pel->mesh->name, std::string("Femur") + suf, gm3_o, gm3_i,
                   side_out(s, {0.25f, -0.12f, -0.96f}), sp_gm, MuscleRegionMask::HipThigh, 12.2f, 18.0f, 0.52f);

        // 4b. Gluteus Medius + Gluteus Minimus + Pectineus (closes lateral hip & anterior inguinal triangle!)
        const AnchorPoint gmed_o = resolve_bone_anchor(pel, 0.80f, 0.82f, 0.44f, {0.92f, 0.25f, -0.25f}, 0.8f);
        const AnchorPoint gmed_i = resolve_bone_anchor(fem, 0.94f, 0.86f, 0.44f, {0.96f, 0.10f, -0.15f}, 0.8f);
        MuscleLoftSpec sp_gmed{};
        sp_gmed.width_origin_mm = 58.0f; sp_gmed.width_belly_mm = 62.0f; sp_gmed.width_insert_mm = 24.0f;
        sp_gmed.thick_belly_mm = 20.0f; sp_gmed.u_peak = 0.42f; sp_gmed.t_tendon_prox = 0.05f; sp_gmed.t_tendon_dist = 0.86f;
        sp_gmed.bow_out_mm = 4.5f; sp_gmed.flat_inner = 0.58f; sp_gmed.avoid = {pel, fem, nullptr, nullptr};
        sp_gmed.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
        add_muscle(mesh, std::string("GluteusMedius") + suf, "TA2:2603", "Musculus gluteus medius",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, gmed_o, gmed_i,
                   side_out(s, {0.95f, 0.10f, -0.24f}), sp_gmed, MuscleRegionMask::HipThigh, 18.5f, 19.0f, 0.58f);

        {
          const AnchorPoint pec_o = resolve_bone_anchor(pel, 0.30f, 0.32f, 0.88f, {-0.15f, 0.10f, 0.98f}, 0.8f);
          const AnchorPoint pec_i = resolve_bone_anchor(fem, 0.32f, 0.72f, 0.56f, {-0.45f, 0.0f, 0.88f}, 0.8f);
          MuscleLoftSpec sp_pec{};
          sp_pec.width_origin_mm = 24.0f; sp_pec.width_belly_mm = 28.0f; sp_pec.width_insert_mm = 16.0f;
          sp_pec.thick_belly_mm = 13.0f; sp_pec.u_peak = 0.46f; sp_pec.t_tendon_prox = 0.06f; sp_pec.t_tendon_dist = 0.90f;
          sp_pec.bow_out_mm = 2.5f; sp_pec.flat_inner = 0.65f; sp_pec.avoid = {pel, fem, nullptr, nullptr};
          sp_pec.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("Pectineus") + suf, "TA2:2622", "Musculus pectineus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, pec_o, pec_i,
                     side_out(s, {-0.30f, 0.0f, 0.95f}), sp_pec, MuscleRegionMask::HipThigh, 5.2f, 8.0f, 0.52f);
        }

        // 4c. Iliopsoas (tucked smoothly inside iliac fossa over anterior pelvic brim -> lesser trochanter!)
        if (l3) {
          const AnchorPoint il_o = resolve_bone_anchor(l3, 0.5f + s * 0.42f, 0.48f, 0.62f, {s * 0.6f, 0.0f, 0.78f}, 1.0f);
          const AnchorPoint il_i = resolve_bone_anchor(fem, 0.24f, 0.80f, 0.42f, {-0.5f, 0.0f, 0.75f}, 1.0f);
          MuscleLoftSpec sp_il{};
          sp_il.width_origin_mm = 20.0f; sp_il.width_belly_mm = 26.0f; sp_il.width_insert_mm = 11.0f;
          sp_il.thick_belly_mm = 15.0f; sp_il.u_peak = 0.44f; sp_il.t_tendon_prox = 0.06f; sp_il.t_tendon_dist = 0.84f;
          sp_il.bow_out_mm = 2.0f;
          sp_il.has_via1 = true;
          sp_il.via1 = bone_hug_via(pel, 0.42f, 0.44f, 0.78f, {0.0f, 0.2f, 0.96f}, 4.0f);
          sp_il.avoid = {pel, fem, nullptr, nullptr};
          sp_il.belly_joint_override = static_cast<int>(RigJointId::PelvisRoot);
          add_muscle(mesh, std::string("Iliopsoas") + suf, "TA2:2599", "Musculus iliopsoas",
                     "L3", std::string("Femur") + suf, il_o, il_i,
                     side_out(s, {0.20f, 0.0f, 0.98f}), sp_il, MuscleRegionMask::HipThigh, 14.2f, 10.0f, 0.50f);
        }

        // 4d. Tensor Fasciae Latae (TFL) + Iliotibial Band (hugging lateral Vastus Lateralis smoothly!)
        const AnchorPoint tfl_o = resolve_bone_anchor(pel, 0.88f, 0.74f, 0.82f, {0.72f, 0.15f, 0.68f}, 1.0f);
        const AnchorPoint tfl_i = resolve_bone_anchor(fem, 0.92f, 0.72f, 0.56f, {0.96f, 0.0f, 0.22f}, 1.0f);
        MuscleLoftSpec sp_tfl{};
        sp_tfl.width_origin_mm = 22.0f; sp_tfl.width_belly_mm = 28.0f; sp_tfl.width_insert_mm = 18.0f;
        sp_tfl.thick_belly_mm = 14.0f; sp_tfl.u_peak = 0.44f; sp_tfl.t_tendon_prox = 0.05f; sp_tfl.t_tendon_dist = 0.86f;
        sp_tfl.bow_out_mm = 5.0f; sp_tfl.avoid = {fem, pel, nullptr, nullptr};
        sp_tfl.belly_joint_override = j_thigh;
        add_muscle(mesh, std::string("TensorFasciaeLatae") + suf, "TA2:2605", "Musculus tensor fasciae latae",
                   std::string("Pelvis") + suf, std::string("Femur") + suf, tfl_o, tfl_i,
                   side_out(s, {0.86f, 0.0f, 0.50f}), sp_tfl, MuscleRegionMask::HipThigh, 4.4f, 3.0f, 0.48f);

        if (tib) {
          const AnchorPoint itb_o = resolve_bone_anchor(pel, 0.90f, 0.78f, 0.60f, {0.96f, 0.15f, 0.20f}, 0.6f);
          const AnchorPoint itb_i = resolve_bone_anchor(tib, 0.90f, 0.93f, 0.74f, {0.88f, 0.0f, 0.46f}, 0.6f);
          MuscleLoftSpec sp_itb{};
          sp_itb.width_origin_mm = 28.0f; sp_itb.width_belly_mm = 32.0f; sp_itb.width_insert_mm = 18.0f;
          sp_itb.thick_belly_mm = 3.4f; sp_itb.u_peak = 0.50f; sp_itb.bow_out_mm = 1.0f;
          sp_itb.is_aponeurosis = true; sp_itb.flat_inner = 0.88f; sp_itb.avoid = {fem, nullptr, nullptr, nullptr};
          sp_itb.has_via1 = true;
          // Flushly hugs Vastus Lateralis outer contour (`15.0 mm` + distal `9.5 mm`) -> ZERO floating bowstring!
          sp_itb.via1 = bone_hug_via(fem, 0.88f, 0.54f, 0.54f, {0.98f, 0.0f, 0.15f}, 15.0f);
          sp_itb.has_via2 = true;
          sp_itb.via2 = bone_hug_via(fem, 0.90f, 0.22f, 0.58f, {0.96f, 0.0f, 0.25f}, 9.5f);
          sp_itb.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("IliotibialBand") + suf, "TA2:2678", "Tractus iliotibialis",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, itb_o, itb_i,
                     side_out(s, {0.98f, 0.0f, 0.16f}), sp_itb, MuscleRegionMask::HipThigh, 3.2f, 0.0f, 1.0f);

          // 4e. Sartorius (flush oblique anteromedial strap hugging quadriceps cleanly!)
          const AnchorPoint sar_o = resolve_bone_anchor(pel, 0.86f, 0.68f, 0.88f, {0.45f, 0.0f, 0.88f}, 1.0f);
          const AnchorPoint sar_i = resolve_bone_anchor(tib, 0.12f, 0.88f, 0.62f, {-0.88f, 0.0f, 0.46f}, 1.0f);
          MuscleLoftSpec sp_sar{};
          sp_sar.width_origin_mm = 15.0f; sp_sar.width_belly_mm = 21.0f; sp_sar.width_insert_mm = 10.0f;
          sp_sar.thick_belly_mm = 9.5f; sp_sar.u_peak = 0.48f; sp_sar.t_tendon_prox = 0.05f; sp_sar.t_tendon_dist = 0.90f;
          sp_sar.bow_out_mm = 3.0f; sp_sar.flat_inner = 0.48f; sp_sar.avoid = {fem, nullptr, nullptr, nullptr};
          sp_sar.has_via1 = true;
          sp_sar.via1 = bone_hug_via(fem, 0.34f, 0.50f, 0.86f, {-0.38f, 0.0f, 0.92f}, 23.0f);
          sp_sar.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("Sartorius") + suf, "TA2:2613", "Musculus sartorius",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, sar_o, sar_i,
                     side_out(s, {-0.30f, 0.0f, 0.95f}), sp_sar, MuscleRegionMask::HipThigh, 2.8f, 0.0f, 0.50f);
        }

        // 4f. Quadriceps Femoris (4 cohesive bone-hugging heads converging into Quadriceps Tendon -> Patella!)
        const AnchorPoint pat_top = pat
            ? resolve_bone_anchor(pat, 0.50f, 0.92f, 0.68f, {0.0f, 0.45f, 0.88f}, 1.0f)
            : resolve_bone_anchor(fem, 0.50f, 0.10f, 0.94f, {0.0f, 0.0f, 1.0f}, 1.0f);
        const AnchorPoint pat_lat = pat
            ? resolve_bone_anchor(pat, 0.86f, 0.82f, 0.66f, {0.55f, 0.30f, 0.78f}, 1.0f)
            : resolve_bone_anchor(fem, 0.75f, 0.10f, 0.92f, {0.4f, 0.0f, 0.9f}, 1.0f);
        const AnchorPoint pat_med = pat
            ? resolve_bone_anchor(pat, 0.16f, 0.76f, 0.66f, {-0.55f, 0.25f, 0.78f}, 1.0f)
            : resolve_bone_anchor(fem, 0.25f, 0.10f, 0.92f, {-0.4f, 0.0f, 0.9f}, 1.0f);
        const std::string pat_nm = pat ? pat->mesh->name : fem->mesh->name;

        {
          // Rectus Femoris
          const AnchorPoint rf_o = resolve_bone_anchor(pel, 0.68f, 0.50f, 0.84f, {0.15f, 0.0f, 0.98f}, 1.0f);
          MuscleLoftSpec sp_rf{};
          sp_rf.width_origin_mm = 15.0f; sp_rf.width_belly_mm = 42.0f; sp_rf.width_insert_mm = 20.0f;
          sp_rf.thick_belly_mm = 26.0f; sp_rf.u_peak = 0.44f; sp_rf.t_tendon_prox = 0.10f; sp_rf.t_tendon_dist = 0.82f;
          sp_rf.bow_out_mm = 3.0f; sp_rf.flat_inner = 0.50f; sp_rf.avoid = {fem, nullptr, nullptr, nullptr};
          sp_rf.has_via1 = true;
          sp_rf.via1 = bone_hug_via(fem, 0.52f, 0.52f, 0.92f, {0.06f, 0.0f, 0.99f}, 16.0f);
          sp_rf.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("RectusFemoris") + suf, "TA2:2615", "Musculus rectus femoris",
                     std::string("Pelvis") + suf, pat_nm, rf_o, pat_top,
                     side_out(s, {0.05f, 0.0f, 0.99f}), sp_rf, MuscleRegionMask::HipThigh, 13.5f, 14.0f, 0.38f);

          // Vastus Lateralis (tightly hugging lateral Femur shaft -> ZERO floating banana handle!)
          const AnchorPoint vl_o = resolve_bone_anchor(fem, 0.90f, 0.82f, 0.46f, {0.92f, 0.0f, 0.36f}, 1.0f);
          MuscleLoftSpec sp_vl{};
          sp_vl.width_origin_mm = 24.0f; sp_vl.width_belly_mm = 54.0f; sp_vl.width_insert_mm = 22.0f;
          sp_vl.thick_belly_mm = 26.0f; sp_vl.u_peak = 0.46f; sp_vl.t_tendon_prox = 0.06f; sp_vl.t_tendon_dist = 0.84f;
          sp_vl.bow_out_mm = 2.0f; sp_vl.flat_inner = 0.46f; sp_vl.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vl.has_via1 = true;
          sp_vl.via1 = bone_hug_via(fem, 0.86f, 0.50f, 0.56f, {0.90f, 0.0f, 0.42f}, 10.0f);
          sp_vl.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusLateralis") + suf, "TA2:2616", "Musculus vastus lateralis",
                     std::string("Femur") + suf, pat_nm, vl_o, pat_lat,
                     side_out(s, {0.86f, 0.0f, 0.50f}), sp_vl, MuscleRegionMask::HipThigh, 34.0f, 18.0f, 0.44f);

          // Vastus Medialis Obliquus (sculpted distal medial teardrop right above patella!)
          const AnchorPoint vm_o = resolve_bone_anchor(fem, 0.24f, 0.68f, 0.54f, {-0.85f, 0.0f, 0.52f}, 1.0f);
          MuscleLoftSpec sp_vm{};
          sp_vm.width_origin_mm = 18.0f; sp_vm.width_belly_mm = 46.0f; sp_vm.width_insert_mm = 20.0f;
          sp_vm.thick_belly_mm = 27.0f; sp_vm.u_peak = 0.66f; sp_vm.t_tendon_prox = 0.06f; sp_vm.t_tendon_dist = 0.90f;
          sp_vm.bow_out_mm = 2.5f; sp_vm.flat_inner = 0.48f; sp_vm.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vm.has_via1 = true;
          sp_vm.via1 = bone_hug_via(fem, 0.20f, 0.34f, 0.72f, {-0.78f, 0.0f, 0.62f}, 11.0f);
          sp_vm.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusMedialis") + suf, "TA2:2618", "Musculus vastus medialis",
                     std::string("Femur") + suf, pat_nm, vm_o, pat_med,
                     side_out(s, {-0.76f, 0.0f, 0.64f}), sp_vm, MuscleRegionMask::HipThigh, 22.0f, 22.0f, 0.52f);

          // Vastus Intermedius (deep anterior femoral sleeve)
          const AnchorPoint vi_o = resolve_bone_anchor(fem, 0.54f, 0.76f, 0.84f, {0.0f, 0.0f, 1.0f}, 1.0f);
          MuscleLoftSpec sp_vi{};
          sp_vi.width_origin_mm = 26.0f; sp_vi.width_belly_mm = 38.0f; sp_vi.width_insert_mm = 20.0f;
          sp_vi.thick_belly_mm = 19.0f; sp_vi.u_peak = 0.46f; sp_vi.t_tendon_prox = 0.06f; sp_vi.t_tendon_dist = 0.82f;
          sp_vi.bow_out_mm = 5.5f; sp_vi.avoid = {fem, nullptr, nullptr, nullptr};
          sp_vi.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("VastusIntermedius") + suf, "TA2:2617", "Musculus vastus intermedius",
                     std::string("Femur") + suf, pat_nm, vi_o, pat_top,
                     side_out(s, {0.0f, 0.0f, 1.0f}), sp_vi, MuscleRegionMask::HipThigh, 18.0f, 10.0f, 0.50f);
        }

        // 4g. Adductor Longus, Adductor Magnus & Gracilis
        {
          const AnchorPoint al_o = resolve_bone_anchor(pel, 0.14f, 0.24f, 0.88f, {-0.35f, 0.0f, 0.92f}, 1.0f);
          const AnchorPoint al_i = resolve_bone_anchor(fem, 0.22f, 0.46f, 0.44f, {-0.90f, 0.0f, 0.25f}, 1.0f);
          MuscleLoftSpec sp_ad{};
          sp_ad.width_origin_mm = 16.0f; sp_ad.width_belly_mm = 36.0f; sp_ad.width_insert_mm = 20.0f;
          sp_ad.thick_belly_mm = 22.0f; sp_ad.u_peak = 0.44f; sp_ad.t_tendon_prox = 0.09f; sp_ad.t_tendon_dist = 0.90f;
          sp_ad.bow_out_mm = 5.0f; sp_ad.avoid = {fem, nullptr, nullptr, nullptr};
          sp_ad.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("AdductorLongus") + suf, "TA2:2624", "Musculus adductor longus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, al_o, al_i,
                     side_out(s, {-0.76f, 0.0f, 0.64f}), sp_ad, MuscleRegionMask::HipThigh, 10.5f, 8.0f, 0.52f);

          const AnchorPoint am_o = resolve_bone_anchor(pel, 0.22f, 0.12f, 0.48f, {-0.55f, -0.2f, -0.60f}, 1.0f);
          const AnchorPoint am_i = resolve_bone_anchor(fem, 0.16f, 0.16f, 0.42f, {-0.92f, 0.0f, -0.25f}, 1.0f);
          sp_ad.width_origin_mm = 24.0f; sp_ad.width_belly_mm = 46.0f; sp_ad.width_insert_mm = 16.0f;
          sp_ad.thick_belly_mm = 26.0f; sp_ad.u_peak = 0.36f; sp_ad.t_tendon_dist = 0.85f; sp_ad.bow_out_mm = 6.0f;
          add_muscle(mesh, std::string("AdductorMagnus") + suf, "TA2:2626", "Musculus adductor magnus",
                     std::string("Pelvis") + suf, std::string("Femur") + suf, am_o, am_i,
                     side_out(s, {-0.88f, 0.0f, -0.45f}), sp_ad, MuscleRegionMask::HipThigh, 24.5f, 14.0f, 0.56f);

          if (tib) {
            const AnchorPoint gr_o = resolve_bone_anchor(pel, 0.10f, 0.16f, 0.72f, {-0.90f, -0.2f, 0.30f}, 1.0f);
            const AnchorPoint gr_i = resolve_bone_anchor(tib, 0.10f, 0.88f, 0.54f, {-0.98f, 0.0f, 0.10f}, 1.0f);
            MuscleLoftSpec sp_gr{};
            sp_gr.width_origin_mm = 16.0f; sp_gr.width_belly_mm = 24.0f; sp_gr.width_insert_mm = 8.0f;
            sp_gr.thick_belly_mm = 14.0f; sp_gr.u_peak = 0.36f; sp_gr.t_tendon_prox = 0.07f; sp_gr.t_tendon_dist = 0.76f;
            sp_gr.bow_out_mm = 4.0f; sp_gr.avoid = {fem, nullptr, nullptr, nullptr};
            sp_gr.belly_joint_override = j_thigh;
            add_muscle(mesh, std::string("Gracilis") + suf, "TA2:2627", "Musculus gracilis",
                       std::string("Pelvis") + suf, std::string("Tibia") + suf, gr_o, gr_i,
                       side_out(s, {-0.99f, 0.0f, 0.08f}), sp_gr, MuscleRegionMask::HipThigh, 4.2f, 4.0f, 0.52f);
          }
        }

        // 4h. Hamstrings (tightly bone-hugging posterior thigh columns!)
        if (tib) {
          const AnchorPoint bf_o = resolve_bone_anchor(pel, 0.34f, 0.10f, 0.30f, {0.20f, -0.2f, -0.96f}, 1.0f);
          const AnchorPoint bf_i = fib
              ? resolve_bone_anchor(fib, 0.76f, 0.94f, 0.34f, {0.75f, 0.1f, -0.65f}, 1.0f)
              : resolve_bone_anchor(tib, 0.88f, 0.92f, 0.24f, {0.75f, 0.0f, -0.65f}, 1.0f);
          MuscleLoftSpec sp_bf{};
          sp_bf.width_origin_mm = 18.0f; sp_bf.width_belly_mm = 44.0f; sp_bf.width_insert_mm = 11.0f;
          sp_bf.thick_belly_mm = 28.0f; sp_bf.u_peak = 0.44f; sp_bf.t_tendon_prox = 0.10f; sp_bf.t_tendon_dist = 0.78f;
          sp_bf.bow_out_mm = 2.5f; sp_bf.flat_inner = 0.48f; sp_bf.avoid = {fem, nullptr, nullptr, nullptr};
          sp_bf.has_via1 = true;
          sp_bf.via1 = bone_hug_via(fem, 0.68f, 0.50f, 0.14f, {0.42f, 0.0f, -0.90f}, 14.0f);
          sp_bf.belly_joint_override = j_thigh;
          add_muscle(mesh, std::string("BicepsFemoris") + suf, "TA2:2631", "Musculus biceps femoris",
                     std::string("Pelvis") + suf, fib ? fib->mesh->name : tib->mesh->name, bf_o, bf_i,
                     side_out(s, {0.42f, 0.0f, -0.90f}), sp_bf, MuscleRegionMask::HipThigh, 15.8f, 11.0f, 0.48f);

          const AnchorPoint st_o = resolve_bone_anchor(pel, 0.24f, 0.10f, 0.30f, {-0.15f, -0.2f, -0.96f}, 1.0f);
          const AnchorPoint st_i = resolve_bone_anchor(tib, 0.16f, 0.90f, 0.32f, {-0.65f, 0.0f, -0.75f}, 1.0f);
          MuscleLoftSpec sp_st = sp_bf;
          sp_st.width_belly_mm = 42.0f; sp_st.thick_belly_mm = 26.0f; sp_st.u_peak = 0.40f; sp_st.t_tendon_dist = 0.72f;
          sp_st.via1 = bone_hug_via(fem, 0.32f, 0.50f, 0.14f, {-0.38f, 0.0f, -0.92f}, 13.0f);
          add_muscle(mesh, std::string("Semitendinosus") + suf, "TA2:2634", "Musculus semitendinosus",
                     std::string("Pelvis") + suf, std::string("Tibia") + suf, st_o, st_i,
                     side_out(s, {-0.38f, 0.0f, -0.92f}), sp_st, MuscleRegionMask::HipThigh, 17.5f, 10.0f, 0.50f);
        }
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }
}

void MuscleBuildContext::build_procedural_lower_leg() {
  // =================================================================================================
  // 5. LOWER LEG & FOOT (`Muscles_LowerLeg`): Sculpted heart-shaped Gastrocnemius tapering cleanly
  //    into ONE sleek shared Achilles Tendon + Soleus, bone-hugging Tibialis Anterior & Fibularis!
  // =================================================================================================
  if (has_muscle_region(opts.regions, MuscleRegionMask::LowerLeg)) {
    auto mesh = make_region_mesh("FMA:71300", "Muscles_LowerLeg");
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const int j_leg  = static_cast<int>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const int j_foot = static_cast<int>((si == 0) ? RigJointId::FootL : RigJointId::FootR);
      const BoneIndex* fem  = get_b(std::string("Femur") + suf);
      const BoneIndex* tib  = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib  = get_b(std::string("Fibula") + suf);
      const BoneIndex* cal  = get_b(std::string("Cal") + suf);
      const BoneIndex* tal  = get_b(std::string("Tal") + suf);
      const BoneIndex* nav  = get_b(std::string("Nav") + suf);
      const BoneIndex* cub  = get_b(std::string("Cub") + suf);
      const BoneIndex* mcun = get_b(std::string("MedCun") + suf);
      const BoneIndex* fm3  = get_b(std::string("FootMeta3") + suf);

      // 5a. Gastrocnemius (Sculpted twin heads converging into ONE sleek midline Achilles Tendon!)
      if (fem && tib && cal) {
        const AnchorPoint ach_ins = resolve_bone_anchor(cal, 0.50f, 0.48f, 0.05f, {0.0f, 0.0f, -1.0f}, 1.0f);
        const Vec3 ach_mid = bone_hug_via(tib, 0.50f, 0.34f, 0.12f, {0.0f, 0.0f, -1.0f}, 14.0f);

        const AnchorPoint gm_o = resolve_bone_anchor(fem, 0.26f, 0.08f, 0.18f, {-0.30f, 0.0f, -0.95f}, 1.0f);
        MuscleLoftSpec sp_gm{};
        sp_gm.width_origin_mm = 15.0f; sp_gm.width_belly_mm = 38.0f; sp_gm.width_insert_mm = 9.0f;
        sp_gm.thick_belly_mm = 26.0f; sp_gm.u_peak = 0.32f; sp_gm.t_tendon_prox = 0.06f; sp_gm.t_tendon_dist = 0.56f;
        sp_gm.bow_out_mm = 2.0f; sp_gm.flat_inner = 0.48f; sp_gm.avoid = {tib, fib, nullptr, nullptr};
        sp_gm.has_via1 = true; sp_gm.via1 = bone_hug_via(tib, 0.26f, 0.72f, 0.12f, {-0.35f, 0.0f, -0.94f}, 16.0f);
        sp_gm.has_via2 = true; sp_gm.via2 = ach_mid;
        sp_gm.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("GastrocnemiusMedial") + suf, "TA2:2650", "Musculus gastrocnemius (caput mediale)",
                   std::string("Femur") + suf, std::string("Cal") + suf, gm_o, ach_ins,
                   side_out(s, {-0.30f, 0.0f, -0.95f}), sp_gm, MuscleRegionMask::LowerLeg, 21.0f, 17.0f, 0.50f);

        const AnchorPoint gl_o = resolve_bone_anchor(fem, 0.80f, 0.08f, 0.18f, {0.32f, 0.0f, -0.94f}, 1.0f);
        MuscleLoftSpec sp_gl = sp_gm;
        sp_gl.width_belly_mm = 34.0f; sp_gl.thick_belly_mm = 23.0f; sp_gl.u_peak = 0.28f; sp_gl.t_tendon_dist = 0.52f;
        sp_gl.via1 = bone_hug_via(tib, 0.78f, 0.76f, 0.12f, {0.38f, 0.0f, -0.92f}, 14.0f);
        sp_gl.via2 = ach_mid;
        add_muscle(mesh, std::string("GastrocnemiusLateral") + suf, "TA2:2649", "Musculus gastrocnemius (caput laterale)",
                   std::string("Femur") + suf, std::string("Cal") + suf, gl_o, ach_ins,
                   side_out(s, {0.34f, 0.0f, -0.94f}), sp_gl, MuscleRegionMask::LowerLeg, 13.5f, 12.0f, 0.48f);

        // 5b. Soleus + Sleek Achilles Tendon Core (`Tendo calcaneus`)
        const AnchorPoint sol_o = resolve_bone_anchor(tib, 0.58f, 0.82f, 0.16f, {0.15f, 0.0f, -0.98f}, 1.0f);
        MuscleLoftSpec sp_sol{};
        sp_sol.width_origin_mm = 26.0f; sp_sol.width_belly_mm = 50.0f; sp_sol.width_insert_mm = 11.5f;
        sp_sol.thick_belly_mm = 20.0f; sp_sol.u_peak = 0.42f; sp_sol.t_tendon_prox = 0.05f; sp_sol.t_tendon_dist = 0.70f;
        sp_sol.bow_out_mm = 3.0f; sp_sol.flat_inner = 0.46f; sp_sol.avoid = {tib, fib, nullptr, nullptr};
        sp_sol.has_via1 = true;
        sp_sol.via1 = bone_hug_via(tib, 0.52f, 0.52f, 0.12f, {0.05f, 0.0f, -0.99f}, 12.0f);
        sp_sol.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("SoleusAchilles") + suf, "TA2:2651", "Musculus soleus (tendo calcaneus)",
                   std::string("Tibia") + suf, std::string("Cal") + suf, sol_o, ach_ins,
                   side_out(s, {0.05f, 0.0f, -0.99f}), sp_sol, MuscleRegionMask::LowerLeg, 46.0f, 25.0f, 0.84f);
      }

      // 5c. Tibialis Anterior (flush anterolateral shin muscle hugging Tibia!)
      if (tib) {
        const BoneIndex* ta_tgt = mcun ? mcun : (nav ? nav : tal);
        if (ta_tgt) {
          const AnchorPoint ta_o = resolve_bone_anchor(tib, 0.74f, 0.86f, 0.76f, {0.65f, 0.0f, 0.75f}, 1.0f);
          const AnchorPoint ta_i = resolve_bone_anchor(ta_tgt, 0.20f, 0.56f, 0.64f, {-0.55f, 0.45f, 0.65f}, 1.0f);
          MuscleLoftSpec sp_ta{};
          sp_ta.width_origin_mm = 16.0f; sp_ta.width_belly_mm = 26.0f; sp_ta.width_insert_mm = 7.0f;
          sp_ta.thick_belly_mm = 18.0f; sp_ta.u_peak = 0.32f; sp_ta.t_tendon_prox = 0.05f; sp_ta.t_tendon_dist = 0.68f;
          sp_ta.bow_out_mm = 2.0f; sp_ta.flat_inner = 0.46f; sp_ta.avoid = {tib, tal, nullptr, nullptr};
          sp_ta.has_via1 = true;
          sp_ta.via1 = bone_hug_via(tib, 0.74f, 0.56f, 0.82f, {0.55f, 0.0f, 0.84f}, 8.0f);
          sp_ta.has_via2 = true;
          sp_ta.via2 = bone_hug_via(tib, 0.45f, 0.10f, 0.88f, {0.0f, 0.0f, 1.0f}, 5.0f);
          sp_ta.belly_joint_override = j_leg;
          add_muscle(mesh, std::string("TibialisAnterior") + suf, "TA2:2639", "Musculus tibialis anterior",
                     std::string("Tibia") + suf, ta_tgt->mesh->name, ta_o, ta_i,
                     side_out(s, {0.52f, 0.0f, 0.85f}), sp_ta, MuscleRegionMask::LowerLeg, 10.6f, 9.0f, 0.72f);
        }
      }

      // 5d. Fibularis Longus (tightly hugging lateral Fibula & passing cleanly behind lateral malleolus!)
      if (fib) {
        const BoneIndex* fl_tgt = cub ? cub : cal;
        if (fl_tgt) {
          const AnchorPoint fl_o = resolve_bone_anchor(fib, 0.78f, 0.88f, 0.46f, {0.96f, 0.0f, 0.10f}, 1.0f);
          const AnchorPoint fl_i = resolve_bone_anchor(fl_tgt, 0.84f, 0.36f, 0.52f, {0.85f, -0.25f, 0.10f}, 1.0f);
          MuscleLoftSpec sp_fl{};
          sp_fl.width_origin_mm = 14.0f; sp_fl.width_belly_mm = 22.0f; sp_fl.width_insert_mm = 6.5f;
          sp_fl.thick_belly_mm = 14.5f; sp_fl.u_peak = 0.30f; sp_fl.t_tendon_prox = 0.06f; sp_fl.t_tendon_dist = 0.65f;
          sp_fl.bow_out_mm = 2.0f; sp_fl.flat_inner = 0.46f; sp_fl.avoid = {fib, tib, nullptr, nullptr};
          sp_fl.has_via1 = true;
          sp_fl.via1 = bone_hug_via(fib, 0.86f, 0.56f, 0.46f, {0.98f, 0.0f, -0.08f}, 7.0f);
          sp_fl.has_via2 = true;
          sp_fl.via2 = bone_hug_via(fib, 0.84f, 0.08f, 0.22f, {0.75f, 0.0f, -0.65f}, 4.0f);
          sp_fl.belly_joint_override = j_leg;
          add_muscle(mesh, std::string("FibularisLongus") + suf, "TA2:2645", "Musculus fibularis longus",
                     std::string("Fibula") + suf, fl_tgt->mesh->name, fl_o, fl_i,
                     side_out(s, {0.98f, 0.0f, -0.10f}), sp_fl, MuscleRegionMask::LowerLeg, 10.2f, 10.0f, 0.62f);
        }
      }

      // 5e. Extensor Digitorum Longus (tightly hugging anterior Fibula/interosseous trough!)
      if (fib && (fm3 || nav || tal)) {
        const BoneIndex* edl_tgt = fm3 ? fm3 : (nav ? nav : tal);
        const AnchorPoint edl_o = resolve_bone_anchor(fib, 0.50f, 0.84f, 0.74f, {0.55f, 0.0f, 0.82f}, 1.0f);
        const AnchorPoint edl_i = resolve_bone_anchor(edl_tgt, 0.50f, 0.78f, 0.56f, {0.0f, 0.90f, 0.40f}, 1.0f);
        MuscleLoftSpec sp_edl{};
        sp_edl.width_origin_mm = 13.0f; sp_edl.width_belly_mm = 19.0f; sp_edl.width_insert_mm = 7.0f;
        sp_edl.thick_belly_mm = 13.0f; sp_edl.u_peak = 0.34f; sp_edl.t_tendon_prox = 0.06f; sp_edl.t_tendon_dist = 0.68f;
        sp_edl.bow_out_mm = 2.0f; sp_edl.flat_inner = 0.48f; sp_edl.avoid = {fib, tib, tal, nullptr};
        sp_edl.has_via1 = true;
        sp_edl.via1 = bone_hug_via(fib, 0.45f, 0.54f, 0.82f, {0.50f, 0.0f, 0.86f}, 7.0f);
        sp_edl.has_via2 = true;
        sp_edl.via2 = bone_hug_via(tib, 0.72f, 0.08f, 0.88f, {0.35f, 0.0f, 0.94f}, 4.5f);
        sp_edl.belly_joint_override = j_leg;
        add_muscle(mesh, std::string("ExtensorDigitorumLongus") + suf, "TA2:2640", "Musculus extensor digitorum longus",
                   std::string("Fibula") + suf, edl_tgt->mesh->name, edl_o, edl_i,
                   side_out(s, {0.65f, 0.0f, 0.75f}), sp_edl, MuscleRegionMask::LowerLeg, 5.8f, 11.0f, 0.48f);
      }

      // 5f. Plantar Aponeurosis (tucked neatly inside plantar foot arch!)
      if (cal && (fm3 || cub || nav)) {
        const BoneIndex* pa_tgt = fm3 ? fm3 : (cub ? cub : nav);
        const AnchorPoint pa_o = resolve_bone_anchor(cal, 0.50f, 0.18f, 0.34f, {0.0f, -1.0f, 0.0f}, 2.2f);
        const AnchorPoint pa_i = resolve_bone_anchor(pa_tgt, 0.50f, 0.24f, 0.74f, {0.0f, -1.0f, 0.0f}, 2.2f);
        MuscleLoftSpec sp_pa{};
        sp_pa.width_origin_mm = 11.0f; sp_pa.width_belly_mm = 16.0f; sp_pa.width_insert_mm = 18.0f;
        sp_pa.thick_belly_mm = 2.8f; sp_pa.u_peak = 0.58f; sp_pa.bow_out_mm = 0.8f;
        sp_pa.is_aponeurosis = true; sp_pa.flat_inner = 0.85f;
        sp_pa.belly_joint_override = j_foot;
        add_muscle(mesh, std::string("PlantarAponeurosis") + suf, "TA2:2690", "Aponeurosis plantaris",
                   std::string("Cal") + suf, pa_tgt->mesh->name, pa_o, pa_i,
                   {0.0f, -1.0f, 0.0f}, sp_pa, MuscleRegionMask::LowerLeg, 2.2f, 0.0f, 1.0f);
      }
    }

    finalize_mesh_normals(mesh);
    if (!mesh.indices.empty()) res.meshes.push_back(std::move(mesh));
  }
}

}  // namespace bs::anatomy::muscle_detail
