// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

namespace bs::anatomy::lymphatic_detail {

void LymphBuildCtx::build_axial_layers() {
  // ================================================================================================
  // LAYER 1: `Lymph_ThoracicDuctCentral` — Cisterna Chyli, Thoracic Duct (T5 crossover), Right Duct
  // ================================================================================================
  if (do_td) {
    const float chyle_sw = 1.0f + 0.18f * opt.physio_in.prandial_state_01;
    const BoneMaterialKind td_mat = (opt.include_chyle_lacteals && opt.physio_in.prandial_state_01 >= 0.35f)
                                        ? BoneMaterialKind::ChyleLacteal
                                        : BoneMaterialKind::LymphaticVessel;
    // 1A. Saccular Multi-Chambered Cisterna Chyli at L1-L2 (ChyleLacteal milky-celadon ampulla!)
    acc_td.append_cisterna_chyli(
        {cis_bot, lerp3(cis_bot, cis_mid, 0.5f), cis_mid, lerp3(cis_mid, cis_top, 0.5f), cis_top},
        20, td_r * 1.18f, 0.0052f * h_sc * chyle_sw,
        j_lu, j_th, 0.85f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1B. Thoracic Duct (~42 cm, right of T12-T6 -> oblique T5 left-crossover -> C7 arch -> Left Pirogoff!)
    const V3 arch_rise{va_left.x * 0.54f, p_c7.y + 0.004f * h_sc, va_left.z - 0.015f * h_sc};
    const V3 arch_peak{va_left.x * 0.78f, va_left.y + 0.024f * h_sc, va_left.z - 0.009f * h_sc};
    acc_td.append_beaded_vessel(
        {{cis_top,                                                    td_r * 1.24f, j_lu, j_th, 0.50f},
         {p_t12 + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},            td_r * 1.16f, j_th, j_lu, 0.80f},
         {p_t8  + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},            td_r * 1.08f, j_th, j_th, 1.00f},
         {td_t5_pt,                                                   td_r * 1.05f, j_th, j_th, 1.00f},
         {p_t2  + V3{+0.012f * h_sc, 0.0f, 0.006f * h_sc},            td_r * 1.05f, j_th, j_cv, 0.75f},
         {arch_rise,                                                  td_r * 1.08f, j_cv, j_th, 0.70f},
         {arch_peak,                                                  td_r * 1.12f, j_cv, j_th, 0.82f},
         {va_left,                                                    td_r * 1.20f, j_cv, j_th, 0.75f}},
        86, 9, td_mat, 0.24f, 0.018f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1C. Right Lymphatic Duct (~15 mm beaded conduit draining Right Jugular + Subclavian + Bronchomediastinal -> Right Pirogoff!)
    acc_td.append_beaded_vessel(
        {{rd_root,                                                           td_r * 0.84f, j_th, j_cv, 0.60f},
         {lerp3(rd_root, va_right, 0.50f) + V3{-0.002f * h_sc, 0.003f * h_sc, 0.0f}, td_r * 0.90f, j_cv, j_th, 0.65f},
         {va_right,                                                          td_r * 0.98f, j_cv, j_th, 0.75f}},
        18, 8, BoneMaterialKind::LymphaticVessel, 0.22f, 0.007f, bh_ptr, true, res.bone_clearance_pushes);
    ++res.collecting_vessels_built;

    // 1D. Left & Right Lumbar Trunks feeding Cisterna Chyli inferiorly + Terminal Thoracic-Duct Valve Ampulla Node
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 lb = lumb_bot_anchor[static_cast<size_t>(si)];
      acc_td.append_beaded_vessel(
          {{lb,                                                                    td_r * 0.82f, j_lu, j_pe, 0.75f},
           {lerp3(lb, cis_bot, 0.55f) + V3{s * 0.005f * h_sc, 0.0f, 0.004f * h_sc}, td_r * 0.92f, j_lu, j_lu, 1.00f},
           {cis_bot,                                                               td_r * 1.05f, j_lu, j_th, 0.85f}},
          16, 8, BoneMaterialKind::LymphaticVessel, 0.16f, 0.012f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }
  }

  // ================================================================================================
  // LAYER 2: `Lymph_HeadNeckWaldeyer` — Waldeyer's Ring, Pericranial Collar, Robbins Levels I-VII,
  //          Left Virchow's Supraclavicular Sentinel Node & Bone-Hugging Craniofacial Collectors
  // ================================================================================================
  if (do_hn) {
    // 2A. Waldeyer's Pharyngeal Lymphatic Ring (Pharyngeal, Tubal, Palatine, Lingual tonsils — LymphoidMalt!)
    if (opt.include_waldeyer_malt) {
      const V3 phar_t = head_c + V3{0.0f, -0.050f * h_sc, 0.012f * h_sc};
      const V3 ling_t = jaw_c  + V3{0.0f,  0.008f * h_sc, -0.014f * h_sc};
      acc_hn.append_lymph_node(phar_t, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                               0.0082f * t_sc, 0.0052f * t_sc, 0.0044f * t_sc,
                               j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                               nullptr, false, res.bone_clearance_pushes, 0.14f);
      acc_hn.append_lymph_node(ling_t, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                               0.0095f * t_sc, 0.0048f * t_sc, 0.0045f * t_sc,
                               j_md, j_cv, 0.70f, BoneMaterialKind::LymphoidMalt,
                               nullptr, false, res.bone_clearance_pushes, 0.14f);
      res.malt_structures_built += 2u;

      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 tub_t = phar_t + V3{s * 0.012f * h_sc, -0.006f * h_sc,  0.002f * h_sc};
        const V3 pal_t = jaw_c  + V3{s * 0.017f * h_sc,  0.018f * h_sc, -0.012f * h_sc};
        acc_hn.append_lymph_node(tub_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.3f},
                                 0.0045f * t_sc, 0.0032f * t_sc, 0.0030f * t_sc,
                                 j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                                 nullptr, false, res.bone_clearance_pushes, 0.12f);
        acc_hn.append_lymph_node(pal_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.2f},
                                 0.0086f * t_sc, 0.0056f * t_sc, 0.0048f * t_sc,
                                 j_cr, j_md, 0.65f, BoneMaterialKind::LymphoidMalt,
                                 nullptr, false, res.bone_clearance_pushes, 0.16f);
        res.malt_structures_built += 2u;
        // Ring connecting Waldeyer tonsils -> Jugulodigastric (Level II) sentinel drainage!
        const V3 jd_node{s * 0.044f * h_sc, p_c2.y - 0.006f * h_sc, p_c2.z + 0.018f * h_sc};
        acc_hn.append_beaded_vessel(
            {{phar_t, 0.00075f * r_sc, j_cr, j_cv, 0.85f},
             {tub_t,  0.00080f * r_sc, j_cr, j_cv, 0.85f},
             {pal_t,  0.00090f * r_sc, j_cr, j_md, 0.70f},
             {ling_t, 0.00080f * r_sc, j_md, j_cv, 0.70f}},
            14, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
        acc_hn.append_beaded_vessel(
            {{pal_t,   0.00085f * r_sc, j_cr, j_cv, 0.75f},
             {jd_node, 0.00100f * r_sc, j_cv, j_cr, 0.80f}},
            8, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
        res.collecting_vessels_built += 2u;
      }
    }

    // 2B. Midline Anterior Compartment (Robbins Level IA Submental & Level VI Delphian/Pretracheal)
    // Curves gently along the left paratracheal groove into Left Pirogoff (no sharp triangular hairpin!)
    {
      const V3 subment = hug_surface("Jaw", jaw_c, jaw_c + V3{0.0f, -0.026f * h_sc, 0.026f * h_sc}, 0.0042f);
      const V3 delph   = p_c4 + V3{+0.003f * h_sc, -0.006f * h_sc, 0.030f * h_sc};
      const V3 pretr1  = p_c6 + V3{+0.010f * h_sc, -0.004f * h_sc, 0.026f * h_sc};
      const V3 pretr2  = lerp3(pretr1, va_left, 0.52f) + V3{+0.002f * h_sc, -0.002f * h_sc, 0.004f * h_sc};
      emit_node_chain(acc_hn, {subment, delph, pretr1, pretr2},
                      {0.0f, 0.0f, -1.0f}, 0.0050f, 0.0035f, 0.0028f,
                      td_r * 0.56f, j_cv, j_th, 0.82f, va_left);
    }

    // 2C. Bilateral Pericranial Collar + Robbins Neck Levels IB, II, III, IV, VA/VB (w/ Left Virchow Node!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const V3 va = (si == 0) ? va_left : va_right;

      // Pericranial collar (Occipital, Mastoid/Retroauricular, Parotid Preauricular, Submandibular IB)
      const V3 occ_n  = hug_surface("Head", head_c, head_c + V3{s * 0.032f * h_sc, -0.052f * h_sc, -0.084f * h_sc}, 0.0042f);
      const V3 mast_n = hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, -0.044f * h_sc, -0.022f * h_sc}, 0.0042f);
      const V3 par_n1 = hug_surface("Head", head_c, head_c + V3{s * 0.068f * h_sc, -0.034f * h_sc,  0.016f * h_sc}, 0.0042f);
      const V3 par_n2 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.058f * h_sc,  0.010f * h_sc,  0.004f * h_sc}, 0.0045f);
      const V3 submd1 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.028f * h_sc, -0.022f * h_sc,  0.018f * h_sc}, 0.0045f);
      const V3 submd2 = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.042f * h_sc, -0.018f * h_sc,  0.002f * h_sc}, 0.0045f);

      // Robbins Levels II (Jugulodigastric), III (Jugulo-omohyoid), IV (Lower Internal Jugular) -> Jugular Trunk -> Pirogoff!
      const V3 lvl2a{s * 0.042f * h_sc, p_c2.y - 0.004f * h_sc, p_c2.z + 0.016f * h_sc};  // Jugulodigastric (Kuttner)
      const V3 lvl2b{s * 0.040f * h_sc, p_c2.y - 0.024f * h_sc, p_c2.z + 0.015f * h_sc};
      const V3 lvl3a{s * 0.038f * h_sc, p_c4.y + 0.002f * h_sc, p_c4.z + 0.016f * h_sc};
      const V3 lvl3b{s * 0.036f * h_sc, p_c4.y - 0.018f * h_sc, p_c4.z + 0.016f * h_sc};  // Jugulo-omohyoid
      const V3 lvl4a{s * 0.034f * h_sc, p_c6.y + 0.004f * h_sc, p_c6.z + 0.018f * h_sc};
      const V3 lvl4b = va + V3{s * 0.007f * h_sc, 0.018f * h_sc, 0.000f};

      emit_node_chain(acc_hn, {lvl2a, lvl2b, lvl3a, lvl3b, lvl4a, lvl4b},
                      V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0042f, 0.0033f,
                      td_r * 0.72f, j_cv, j_th, 0.85f, va);

      // Submandibular IB + Parotid -> Level II Jugulodigastric
      emit_node_chain(acc_hn, {submd1, submd2}, V3{-s, 0.2f, -0.4f}, 0.0058f, 0.0039f, 0.0030f,
                      td_r * 0.56f, j_md, j_cv, 0.55f, lvl2a);
      emit_node_chain(acc_hn, {par_n1, par_n2}, V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0029f,
                      td_r * 0.54f, j_cr, j_cv, 0.65f, lvl2a);

      // Robbins Level VA/VB Posterior Triangle (tucked tightly along cervical transverse processes -> Supraclavicular!)
      const V3 va_n1{s * 0.048f * h_sc, p_c2.y - 0.016f * h_sc, p_c2.z - 0.012f * h_sc};
      const V3 va_n2{s * 0.050f * h_sc, p_c4.y - 0.008f * h_sc, p_c4.z - 0.010f * h_sc};
      const V3 vb_n1{s * 0.050f * h_sc, p_c6.y - 0.002f * h_sc, p_c6.z - 0.004f * h_sc};
      const V3 supraclav_n = va + V3{s * 0.022f * h_sc, 0.014f * h_sc, -0.002f * h_sc};  // Left = Virchow's Node!
      emit_node_chain(acc_hn, {occ_n, mast_n, va_n1, va_n2, vb_n1},
                      V3{-s, 0.0f, 0.2f}, 0.0054f, 0.0037f, 0.0029f,
                      td_r * 0.55f, j_cv, j_th, 0.78f, supraclav_n);

      const float virch_mult = (si == 0) ? 1.24f : 1.00f;  // Left Virchow sentinel prominence!
      acc_hn.append_lymph_node(supraclav_n, {s, -0.25f, 0.0f}, {0.0f, -0.4f, -0.9f},
                               0.0068f * virch_mult * n_sc, 0.0046f * virch_mult * n_sc, 0.0036f * virch_mult * n_sc,
                               j_cv, j_th, 0.68f, BoneMaterialKind::LymphNode,
                               bh_ptr, true, res.bone_clearance_pushes);
      ++res.lymph_nodes_built;
      acc_hn.append_beaded_vessel(
          {{supraclav_n, td_r * 0.64f, j_cv, j_th, 0.68f},
           {va + V3{s * 0.006f * h_sc, 0.006f * h_sc, -0.002f * h_sc}, td_r * 0.72f, j_cv, j_th, 0.74f},
           {va, td_r * 0.78f, j_cv, j_th, 0.75f}},
          12, 7, BoneMaterialKind::LymphaticVessel, 0.20f, 0.010f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      // Dense Bone-Hugging Scalp & Facial Superficial Collectors (tightly contouring Head & Jaw!)
      const V3 fr_top = hug_surface("Head", head_c, head_c + V3{s * 0.022f * h_sc, 0.088f * h_sc, 0.056f * h_sc}, 0.0034f);
      const V3 fr_mid = hug_surface("Head", head_c, head_c + V3{s * 0.056f * h_sc, 0.044f * h_sc, 0.050f * h_sc}, 0.0034f);
      const V3 fr_zyg = hug_surface("Head", head_c, head_c + V3{s * 0.070f * h_sc, -0.004f * h_sc, 0.030f * h_sc}, 0.0036f);
      acc_hn.append_beaded_vessel(
          {{fr_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {fr_mid, 0.00074f * r_sc, j_cr, j_cr, 1.0f},
           {fr_zyg, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
           {par_n1, 0.00086f * r_sc, j_cr, j_cv, 0.85f}},
          22, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      const V3 par_vtx = hug_surface("Head", head_c, head_c + V3{s * 0.024f * h_sc, 0.095f * h_sc, -0.018f * h_sc}, 0.0034f);
      const V3 par_lat = hug_surface("Head", head_c, head_c + V3{s * 0.066f * h_sc, 0.035f * h_sc, -0.034f * h_sc}, 0.0034f);
      acc_hn.append_beaded_vessel(
          {{par_vtx, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {par_lat, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {mast_n,  0.00084f * r_sc, j_cr, j_cv, 0.85f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      const V3 occ_top = hug_surface("Head", head_c, head_c + V3{s * 0.018f * h_sc, 0.050f * h_sc, -0.086f * h_sc}, 0.0034f);
      const V3 occ_mid = hug_surface("Head", head_c, head_c + V3{s * 0.030f * h_sc, -0.006f * h_sc, -0.094f * h_sc}, 0.0034f);
      acc_hn.append_beaded_vessel(
          {{occ_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {occ_mid, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {occ_n,   0.00084f * r_sc, j_cr, j_cv, 0.80f}},
          18, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);

      // Facial collector hugging actual maxilla/malar/mandible contour smoothly into Submandibular IB!
      const V3 fac_nas = hug_surface("Head", head_c, head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.068f * h_sc}, 0.0034f);
      const V3 fac_max = hug_surface("Head", head_c, head_c + V3{s * 0.032f * h_sc, -0.038f * h_sc, 0.058f * h_sc}, 0.0036f);
      const V3 fac_jaw = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.036f * h_sc,  0.004f * h_sc, 0.022f * h_sc}, 0.0038f);
      const V3 fac_inf = hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.032f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.0040f);
      acc_hn.append_beaded_vessel(
          {{fac_nas, 0.00066f * r_sc, j_cr, j_cr, 1.0f},
           {fac_max, 0.00074f * r_sc, j_cr, j_md, 0.75f},
           {fac_jaw, 0.00080f * r_sc, j_md, j_md, 1.0f},
           {fac_inf, 0.00084f * r_sc, j_md, j_cv, 0.65f},
           {submd1,  0.00088f * r_sc, j_md, j_cv, 0.60f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.010f, bh_ptr, true, res.bone_clearance_pushes);
      res.collecting_vessels_built += 4u;
    }
  }

  // ================================================================================================
  // LAYER 3: `Lymph_MediastinalThoracic` — IASLC Stations 2-11, Subcarinal, Hilar, Parasternal
  //          (Internal Mammary 1st-6th ICS), Posterior Intercostals & Diaphragmatic Phrenic Chains
  // ================================================================================================
  if (do_med) {
    // 3A. IASLC Paratracheal (2/4), Aortopulmonary (5/6), Pulmonary Hilar (10) & Interlobar (11)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? va_left : rd_root;
      V3 hilum_p{s * 0.042f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.036f * h_sc};
      const char* lung_nm = (si == 0) ? "Organ_LungLeftLobes" : "Organ_LungRightLobes";
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, lung_nm, hilum_p, 0.045f * h_sc, sn)) {
        hilum_p = lerp3(hilum_p, sn, 0.68f);
        res.bridged_live_lungs_hilum = true;
      }
      const V3 interlob = hilum_p + V3{s * 0.014f * h_sc, -0.012f * h_sc, 0.004f * h_sc};  // Station 11
      const V3 st10     = hilum_p;                                                            // Station 10 Hilar
      const V3 st4      = lerp3(st10, V3{s * 0.019f * h_sc, p_t2.y + 0.008f * h_sc, p_t2.z + 0.026f * h_sc}, 0.45f);
      const V3 st2      = V3{s * 0.018f * h_sc, p_t2.y + 0.014f * h_sc, p_t2.z + 0.025f * h_sc};
      emit_node_chain(acc_med, {interlob, st10, st4, st2},
                      V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0044f, 0.0035f,
                      td_r * 0.68f, j_th, j_th, 1.0f, drain);
    }

    // 3B. IASLC Station 7 Subcarinal Cluster + Station 8/9 Paraesophageal -> Thoracic Duct (T5)
    {
      const V3 sc_l{+0.009f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.028f * h_sc};
      const V3 sc_m{ 0.000f,        p_t5.y - 0.018f * h_sc, p_t5.z + 0.025f * h_sc};
      const V3 sc_r{-0.009f * h_sc, p_t5.y - 0.012f * h_sc, p_t5.z + 0.028f * h_sc};
      const V3 st8 {+0.004f * h_sc, p_t8.y + 0.006f * h_sc, p_t8.z + 0.018f * h_sc};
      emit_node_chain(acc_med, {st8, sc_m, sc_l}, {0.0f, 0.0f, -1.0f},
                      0.0068f, 0.0046f, 0.0035f, td_r * 0.64f, j_th, j_th, 1.0f, td_t5_pt);
      acc_med.append_lymph_node(sc_r, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                0.0065f * n_sc, 0.0044f * n_sc, 0.0034f * n_sc,
                                j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                bh_ptr, true, res.bone_clearance_pushes);
      ++res.lymph_nodes_built;
      acc_med.append_beaded_vessel(
          {{sc_r, td_r * 0.58f, j_th, j_th, 1.0f},
           {sc_m, td_r * 0.62f, j_th, j_th, 1.0f},
           {td_t5_pt, td_r * 0.68f, j_th, j_th, 1.0f}},
          10, 7, BoneMaterialKind::LymphaticVessel, 0.14f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }

    // 3C. Bilateral Parasternal (Internal Mammary, 1st-5th ICS) & Anterior Diaphragmatic Chains
    //     (Critical medial mammary drainage behind costal cartilages -> Bronchomediastinal Trunk -> Pirogoff!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? va_left : rd_root;
      std::vector<V3> ps_nodes;
      for (int k = 0; k < 5; ++k) {
        const float t = static_cast<float>(k) / 4.0f;  // 0 = 5th ICS/diaphragmatic, 1 = 1st ICS
        V3 q = lerp3(stern_bot, stern_top, 0.05f + 0.88f * t);
        q.x = s * (0.024f + 0.004f * (1.0f - t)) * h_sc;
        q.z -= 0.013f * h_sc;  // Strictly posterior to sternum & costal cartilages!
        ps_nodes.push_back(q);
      }
      // Anchor inferior diaphragmatic phrenic node to live Organ_Diaphragm when present
      V3 diaph_n = ps_nodes.front() + V3{s * 0.018f * h_sc, -0.028f * h_sc, -0.008f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Diaphragm", diaph_n, 0.045f * h_sc, sn)) {
        diaph_n = lerp3(diaph_n, sn, 0.65f);
      }
      std::vector<V3> full_ps;
      full_ps.push_back(diaph_n);
      full_ps.insert(full_ps.end(), ps_nodes.begin(), ps_nodes.end());
      emit_node_chain(acc_med, full_ps, V3{-s, 0.0f, -0.6f},
                      0.0052f, 0.0036f, 0.0028f, td_r * 0.56f, j_th, j_th, 1.0f, drain);
    }

    // 3D. Posterior Intercostal Nodes (Ribs 4, 6, 8, 10) curving naturally along inner posterior rib arches -> Thoracic Duct!
    const std::array<const char*, 4> ic_t{"T4", "T6", "T8", "T10"};
    const std::array<int, 4> ic_r{4, 6, 8, 10};
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      for (size_t k = 0; k < ic_t.size(); ++k) {
        const V3 tv = vert_ant(ic_t[k], lerp3(p_t2, p_t12, 0.25f + 0.20f * static_cast<float>(k)));
        const std::string rib_nm = "Rib" + std::to_string(ic_r[k]) + suf;
        const V3 ic_n = tv + V3{s * 0.028f * h_sc, -0.002f * h_sc, -0.005f * h_sc};
        const V3 td_hit = tv + V3{(k == 0u ? +0.006f : -0.006f) * h_sc, 0.010f * h_sc, 0.005f * h_sc};
        // Follow curved inner costal groove of the actual posterior rib instead of a straight horizontal pin!
        V3 rib_post = tv + V3{s * 0.062f * h_sc, -0.014f * h_sc, -0.014f * h_sc};
        V3 rib_lat  = tv + V3{s * 0.092f * h_sc, -0.028f * h_sc,  0.012f * h_sc};
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, rib_nm, rib_post, 0.040f * h_sc, sn)) {
          rib_post = sn + V3{-s * 0.004f * h_sc, -0.004f * h_sc, 0.006f * h_sc};
        }
        if (snap_to_part_vertex(skel, pm, rib_nm, rib_lat, 0.045f * h_sc, sn)) {
          rib_lat = sn + V3{-s * 0.006f * h_sc, -0.005f * h_sc, 0.004f * h_sc};
        }
        acc_med.append_lymph_node(ic_n, {s, 0.25f, 0.1f}, {-s, 0.0f, 0.5f},
                                  0.0046f * n_sc, 0.0032f * n_sc, 0.0026f * n_sc,
                                  j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                  bh_ptr, true, res.bone_clearance_pushes);
        ++res.lymph_nodes_built;
        acc_med.append_beaded_vessel(
            {{rib_lat,  0.00062f * r_sc, j_th, j_th, 1.0f},
             {rib_post, 0.00070f * r_sc, j_th, j_th, 1.0f},
             {ic_n,     0.00078f * r_sc, j_th, j_th, 1.0f},
             {td_hit,   0.00086f * r_sc, j_th, j_th, 1.0f}},
            18, 6, BoneMaterialKind::LymphaticVessel, 0.20f, 0.012f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // ================================================================================================
  // LAYER 4: `Lymph_AbdominopelvicMesenteric` — Celiac/Hepatic/Splenic, 3-Tier SMA Mesenteric
  //          Milky Lacteal Arcade, Peyer/Appendiceal GALT, IMA, Para-Aortic/Aortocaval (Renal &
  //          Gonadal direct drainage!) & Common/External/Internal Iliac + Obturator + Presacral
  // ================================================================================================
  if (do_abd) {
    // 4A. Celiac Trunk Cluster + Curved Hepatic Hilar (Porta Hepatis, -X) & Splenic Hilar (+X) Arches!
    const V3 celiac_c = p_t12 + V3{0.0f, -0.016f * h_sc, 0.028f * h_sc};
    V3 liver_hil = p_t12 + V3{-0.048f * h_sc, 0.004f * h_sc, 0.040f * h_sc};
    V3 spleen_hil = p_t12 + V3{+0.082f * h_sc, 0.006f * h_sc, 0.004f * h_sc};
    {
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Liver", liver_hil, 0.055f * h_sc, sn)) {
        liver_hil = lerp3(liver_hil, sn, 0.72f);
        res.bridged_live_spleen_liver = true;
      }
      if (snap_to_part_vertex(skel, pm, "Organ_Spleen", spleen_hil, 0.055f * h_sc, sn)) {
        spleen_hil = lerp3(spleen_hil, sn, 0.80f);
        res.bridged_live_spleen_liver = true;
      }
    }
    const V3 hep_mid = lerp3(liver_hil, celiac_c, 0.50f) + V3{0.0f, -0.010f * h_sc, 0.010f * h_sc};
    const V3 spl_mid = lerp3(spleen_hil, celiac_c, 0.48f) + V3{0.0f, -0.012f * h_sc, 0.014f * h_sc};
    emit_node_chain(acc_abd,
                    {liver_hil, hep_mid, celiac_c},
                    {0.0f, 0.0f, -1.0f}, 0.0066f, 0.0044f, 0.0035f,
                    td_r * 0.72f, j_lu, j_th, 0.65f, cis_top);
    emit_node_chain(acc_abd,
                    {spleen_hil, spl_mid, lerp3(spl_mid, celiac_c, 0.62f)},
                    {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0043f, 0.0034f,
                    td_r * 0.68f, j_lu, j_th, 0.65f, celiac_c);

    // 4B. Superior Mesenteric (SMA) 3-Tier Lacteal Arcade + Interconnected Marginal Arcade Web -> Cisterna Chyli!
    const BoneMaterialKind lact_mat = opt.include_chyle_lacteals
                                          ? BoneMaterialKind::ChyleLacteal
                                          : BoneMaterialKind::LymphaticVessel;
    const V3 sma_root = p_l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.028f * h_sc};
    {
      const V3 sma_c1 = sma_root + V3{+0.008f * h_sc, -0.016f * h_sc, 0.010f * h_sc};
      const V3 sma_c2 = sma_root + V3{-0.008f * h_sc, -0.012f * h_sc, 0.008f * h_sc};
      emit_node_chain(acc_abd, {sma_c1, sma_c2, sma_root}, {0.0f, 0.0f, -1.0f},
                      0.0068f, 0.0046f, 0.0036f, td_r * 0.88f, j_lu, j_th, 0.80f, cis_mid, lact_mat);

      struct RaySpec { float dx; float dy; float dz; bool has_peyer; };
      const std::array<RaySpec, 6> rays = {{
          {+0.064f, -0.026f, 0.054f, false},  // Proximal jejunal (left upper)
          {+0.056f, -0.058f, 0.062f, false},  // Mid jejunal
          {+0.032f, -0.084f, 0.064f, true},   // Distal jejunal/ileal Peyer
          {+0.004f, -0.092f, 0.062f, true},   // Mid ileal Peyer
          {-0.034f, -0.086f, 0.058f, true},   // Terminal ileal Peyer
          {-0.062f, -0.068f, 0.048f, true},   // Ileocecal & Appendiceal GALT (Right Iliac Fossa, -X!)
      }};
      std::vector<CtrlPt> marginal_arcade;
      std::vector<CtrlPt> inter_arcade;
      for (const auto& ry : rays) {
        const V3 juxta = sma_root + V3{ry.dx * h_sc, ry.dy * h_sc, ry.dz * h_sc};
        const V3 inter = lerp3(juxta, sma_root, 0.48f) + V3{0.0f, 0.0f, 0.006f * h_sc};
        marginal_arcade.push_back({juxta, td_r * 0.48f, j_lu, j_pe, 0.72f});
        inter_arcade.push_back({inter, td_r * 0.54f, j_lu, j_pe, 0.78f});
        emit_node_chain(acc_abd, {juxta, inter}, {0.0f, 0.0f, -1.0f},
                        0.0052f, 0.0036f, 0.0029f, td_r * 0.62f, j_lu, j_pe, 0.72f, sma_root, lact_mat);
        if (opt.include_waldeyer_malt && ry.has_peyer) {
          const V3 peyer_p = juxta + V3{0.0f, -0.006f * h_sc, 0.005f * h_sc};
          acc_abd.append_lymph_node(peyer_p, {0.4f, 0.8f, 0.2f}, {0.0f, 0.0f, -1.0f},
                                    0.0068f * t_sc, 0.0036f * t_sc, 0.0024f * t_sc,
                                    j_lu, j_pe, 0.65f, BoneMaterialKind::LymphoidMalt,
                                    bh_ptr, true, res.bone_clearance_pushes, 0.10f);
          ++res.malt_structures_built;
        }
      }
      // Interconnecting 1st-tier & 2nd-tier marginal lacteal arcades (authentic mesenteric web!)
      acc_abd.append_beaded_vessel(marginal_arcade, 30, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      acc_abd.append_beaded_vessel(inter_arcade,    24, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, res.bone_clearance_pushes);
      res.collecting_vessels_built += 2u;
    }

    // 4C. Inferior Mesenteric (IMA) & Left Paracolic Chain (Descending/Sigmoid Colon -> Left Para-Aortic!)
    {
      const V3 ima_r  = p_l4 + V3{+0.016f * h_sc, 0.028f * h_sc, 0.022f * h_sc};
      const V3 para_c1 = p_l4 + V3{+0.072f * h_sc, 0.036f * h_sc, 0.034f * h_sc};
      const V3 para_c2 = p_l4 + V3{+0.062f * h_sc, -0.014f * h_sc, 0.036f * h_sc};
      emit_node_chain(acc_abd, {para_c1, para_c2, ima_r}, {-0.8f, 0.0f, -0.5f},
                      0.0056f, 0.0038f, 0.0030f, td_r * 0.60f, j_lu, j_pe, 0.75f, cis_bot);
    }

    // 4D. Para-Aortic, Interaortocaval & Precaval Lumbar Columns (L4 -> L1 -> Cisterna Chyli)
    //     + Direct Renal Hilar & Gonadal (Testis/Ovary) Lymphatic Drainage!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      std::vector<V3> pa_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;
        V3 q = lerp3(p_l4, p_l1, t) + V3{s * (0.018f + 0.004f * std::sin(kPi * t)) * h_sc, 0.0f, 0.011f * h_sc};
        pa_nodes.push_back(q);
      }
      lumb_bot_anchor[static_cast<size_t>(si)] = pa_nodes.front();
      emit_node_chain(acc_abd, pa_nodes, V3{-s, 0.0f, -0.4f},
                      0.0068f, 0.0045f, 0.0035f, td_r * 0.76f, j_lu, j_pe, 0.80f, cis_bot);

      // Renal Hilar nodes bridged directly to live Organ_Kidneys!
      V3 kid_h = lerp3(p_l1, p_l2, 0.5f) + V3{s * 0.048f * h_sc, (si == 0 ? 0.008f : -0.006f) * h_sc, 0.002f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Kidneys", kid_h, 0.050f * h_sc, sn)) {
        kid_h = lerp3(kid_h, sn, 0.76f);
        res.bridged_live_kidneys_pelvis = true;
      }
      emit_node_chain(acc_abd, {kid_h, lerp3(kid_h, pa_nodes[4], 0.52f)},
                      V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0030f,
                      td_r * 0.58f, j_lu, j_lu, 1.0f, pa_nodes[4]);

      // Gonadal lymphatic collectors ascending directly from pelvic brim/gonad to Para-Aortic L1-L2 (bypassing inguinal!)
      const V3 gon_start{s * 0.036f * h_sc, pelv_mid.y + 0.004f * h_sc, pelv_mid.z + 0.022f * h_sc};
      const V3 gon_mid  {s * 0.042f * h_sc, p_l4.y + 0.010f * h_sc,     p_l4.z + 0.018f * h_sc};
      acc_abd.append_beaded_vessel(
          {{gon_start, 0.00066f * r_sc, j_pe, j_lu, 0.70f},
           {gon_mid,   0.00074f * r_sc, j_lu, j_pe, 0.75f},
           {pa_nodes[4], 0.00084f * r_sc, j_lu, j_lu, 1.00f}},
          16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.014f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;
    }
    // Central Interaortocaval column (3 midline nodes between aorta & IVC!)
    emit_node_chain(acc_abd,
                    {p_l4 + V3{0.0f, 0.012f * h_sc, 0.014f * h_sc},
                     lerp3(p_l4, p_l2, 0.55f) + V3{0.0f, 0.0f, 0.015f * h_sc},
                     p_l2 + V3{0.0f, 0.002f * h_sc, 0.014f * h_sc}},
                    {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0042f, 0.0033f,
                    td_r * 0.70f, j_lu, j_lu, 1.0f, cis_bot);

    // 4E. Bilateral Common Iliac, External Iliac, Internal Iliac (Hypogastric), Obturator & Presacral Basins!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 target = lumb_bot_anchor[static_cast<size_t>(si)];
      const V3 ei_ant{s * 0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc};
      const V3 ei_mid{s * 0.056f * h_sc, pelv_mid.y + 0.044f * h_sc, pelv_mid.z + 0.008f * h_sc};
      const V3 ci_mid{s * 0.040f * h_sc, lerp3(pelv_mid, p_l4, 0.52f).y, p_l4.z + 0.010f * h_sc};
      const V3 ci_sup{s * 0.026f * h_sc, lerp3(pelv_mid, p_l4, 0.78f).y, p_l4.z + 0.010f * h_sc};
      ext_iliac_anchor[static_cast<size_t>(si)] = ei_ant;

      emit_node_chain(acc_abd, {ei_ant, lerp3(ei_ant, ei_mid, 0.5f), ei_mid, ci_mid, ci_sup},
                      V3{-s, 0.0f, -0.35f}, 0.0068f, 0.0044f, 0.0034f,
                      td_r * 0.72f, j_pe, j_lu, 0.80f, target);

      // Internal Iliac + Obturator Sentinel Node + Paravesical Bridge to Live Bladder!
      V3 paraves{s * 0.026f * h_sc, sym_c.y + 0.022f * h_sc, sym_c.z - 0.024f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_UretersBladder", paraves, 0.045f * h_sc, sn)) {
        paraves = lerp3(paraves, sn, 0.74f);
        res.bridged_live_kidneys_pelvis = true;
      }
      const V3 obt_n{s * 0.048f * h_sc, pelv_mid.y - 0.004f * h_sc, pelv_mid.z + 0.010f * h_sc};  // Obturator sentinel!
      const V3 ii_n1{s * 0.036f * h_sc, pelv_mid.y + 0.018f * h_sc, pelv_mid.z - 0.014f * h_sc};
      const V3 ii_n2{s * 0.032f * h_sc, pelv_mid.y + 0.042f * h_sc, pelv_mid.z - 0.012f * h_sc};
      emit_node_chain(acc_abd, {paraves, obt_n, ii_n1, ii_n2},
                      V3{-s, 0.0f, 0.25f}, 0.0060f, 0.0041f, 0.0032f,
                      td_r * 0.62f, j_pe, j_pe, 1.0f, ci_mid);
    }
    // Presacral / Sacral Promontory cluster draining into Common Iliac
    emit_node_chain(acc_abd,
                    {sac_c + V3{0.0f, -0.010f * h_sc, 0.022f * h_sc},
                     sac_c + V3{0.0f,  0.022f * h_sc, 0.020f * h_sc},
                     sac_c + V3{0.0f,  0.052f * h_sc, 0.024f * h_sc}},
                    {0.0f, 0.0f, 1.0f}, 0.0056f, 0.0038f, 0.0030f,
                    td_r * 0.60f, j_pe, j_lu, 0.85f, lumb_bot_anchor[0]);
  }

}

}  // namespace bs::anatomy::lymphatic_detail
