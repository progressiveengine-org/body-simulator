// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

namespace bs::anatomy::lymphatic_detail {

void LymphBuildCtx::emit_node_chain(
    LymphMeshAccum& acc, const std::vector<V3>& pts, const V3& hilum_dir,
    float r_len, float r_wid, float r_thk, float duct_r,
    uint8_t ja, uint8_t jb, float wa, const V3& drain_target,
    BoneMaterialKind duct_mat, bool enforce_clear) {
  if (pts.empty()) return;
  std::vector<CtrlPt> path;
  path.reserve(pts.size() + 1u);
  for (size_t i = 0; i < pts.size(); ++i) {
    const V3 ax = (pts.size() > 1u)
                      ? ((i == 0u) ? (pts[1] - pts[0])
                                   : ((i + 1u == pts.size()) ? (pts[i] - pts[i - 1u])
                                                             : (pts[i + 1u] - pts[i - 1u])))
                      : (drain_target - pts[0]);
    acc.append_lymph_node(pts[i], ax, hilum_dir,
                          r_len * n_sc, r_wid * n_sc, r_thk * n_sc,
                          ja, jb, wa, BoneMaterialKind::LymphNode,
                          bh_ptr, enforce_clear, res.bone_clearance_pushes);
    ++res.lymph_nodes_built;
    const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, pts.size()));
    path.push_back({pts[i], duct_r * (0.92f + 0.22f * t), ja, jb, wa});
  }
  path.push_back({drain_target, duct_r * 1.15f, ja, jb, wa});
  const int n_samp = std::max(8, static_cast<int>(path.size()) * 5);
  acc.append_beaded_vessel(path, n_samp, 7, duct_mat, 0.16f, 0.012f,
                           bh_ptr, enforce_clear, res.bone_clearance_pushes);
  ++res.collecting_vessels_built;
}

void LymphBuildCtx::initialize() {
  res.physio = physiology::evaluate_lymphatic_physiology(genome, opt.physio_in);
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(), [&](const ProceduralBoneMesh& p) {
        if (is_lymph_part_name(p.name)) return true;
        if (opt.replace_wave8_placeholder && p.name == "Organ_LymphaticSystem") return true;
        return false;
      }),
      skel.parts.end());

  pm = index_all_parts(skel);
  rig = extract_ct_skeleton_rig(skel);

  h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  sex_r = (genome.sex == BiologicalSex::Male) ? 1.05f : 1.00f;
  r_sc = std::sqrt(h_sc) * sex_r;
  n_sc = res.physio.node_scale_3d * r_sc;
  t_sc = res.physio.waldeyer_tonsil_scale_3d * r_sc;
  td_r = std::clamp(res.physio.thoracic_duct_diameter_mm * 0.0005f, 0.00125f, 0.0024f);

  if (opt.enforce_bone_clearance) {
    bh.build(skel);
  }
  bh_ptr = opt.enforce_bone_clearance ? &bh : nullptr;

  j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  j_th = static_cast<uint8_t>(RigJointId::Thorax);
  j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  j_md = static_cast<uint8_t>(RigJointId::Mandible);

  bb_head  = get_bb("Head");
  bb_jaw   = get_bb("Jaw");
  bb_stern = get_bb("Sternum");
  bb_sac   = get_bb("Sacrum");
  bb_sym   = get_bb("PubicSymphysisFibrocartilage");

  head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};
  jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                       : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                       : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, -0.058f * h_sc,  0.064f * h_sc};
  pelv_mid = {0.5f * (sac_c.x + sym_c.x), 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};

  p_c2  = vert_ant("C2",  {0.0f, 0.542f * h_sc, -0.012f * h_sc});
  p_c4  = vert_ant("C4",  {0.0f, 0.506f * h_sc, -0.012f * h_sc});
  p_c6  = vert_ant("C6",  {0.0f, 0.474f * h_sc, -0.016f * h_sc});
  p_c7  = vert_ant("C7",  {0.0f, 0.456f * h_sc, -0.018f * h_sc});
  p_t2  = vert_ant("T2",  {0.0f, 0.414f * h_sc, -0.022f * h_sc});
  p_t5  = vert_ant("T5",  {0.0f, 0.342f * h_sc, -0.028f * h_sc});
  p_t8  = vert_ant("T8",  {0.0f, 0.268f * h_sc, -0.026f * h_sc});
  p_t12 = vert_ant("T12", {0.0f, 0.168f * h_sc, -0.014f * h_sc});
  p_l1  = vert_ant("L1",  {0.0f, 0.136f * h_sc, -0.008f * h_sc});
  p_l2  = vert_ant("L2",  {0.0f, 0.104f * h_sc, -0.004f * h_sc});
  p_l4  = vert_ant("L4",  {0.0f, 0.044f * h_sc, -0.002f * h_sc});

  va_left  = {+0.028f * h_sc, stern_top.y + 0.014f * h_sc, stern_top.z - 0.020f * h_sc};
  va_right = {-0.028f * h_sc, stern_top.y + 0.014f * h_sc, stern_top.z - 0.020f * h_sc};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    V3& va = (si == 0) ? va_left : va_right;
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, (si == 0) ? "Clavicula_L" : "Clavicula_R", va.x, 0.022f * h_sc, cz)) {
      va.z = std::min(va.z, cz - 0.010f * h_sc);
    }
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", va, 0.045f * h_sc, sn)) {
      va = sn;
      res.bridged_live_pirogoff_veins = true;
    } else if (snap_to_part_vertex(skel, pm, "Vascular_Veins", va, 0.040f * h_sc, sn)) {
      va = sn;
      res.bridged_live_pirogoff_veins = true;
    }
    if (s * va.x < 0.014f * h_sc) va.x = s * 0.026f * h_sc;
  }

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
    V3 h{s * 0.078f * h_sc,
         bb_clav ? (bb_clav->bmin.y - 0.008f * h_sc) : (stern_top.y + 0.008f * h_sc),
         bb_clav ? (bb_clav->ctr.z - 0.012f * h_sc) : (stern_top.z - 0.026f * h_sc)};
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, h.x, 0.024f * h_sc, cz)) {
      h.z = std::min(h.z, cz - 0.0085f * h_sc);
    }
    subclav_hub[static_cast<size_t>(si)] = h;
  }

  cis_bot = p_l2 + V3{-0.005f * h_sc, -0.010f * h_sc, 0.006f * h_sc};
  cis_mid = lerp3(p_l1, p_l2, 0.48f) + V3{-0.006f * h_sc, 0.0f, 0.008f * h_sc};
  cis_top = p_l1 + V3{-0.006f * h_sc,  0.018f * h_sc, 0.006f * h_sc};
  rd_root = va_right + V3{-0.008f * h_sc, -0.012f * h_sc, -0.005f * h_sc};
  td_t5_pt = p_t5 + V3{+0.002f * h_sc, 0.0f, 0.006f * h_sc};

  lumb_bot_anchor = {
      p_l4 + V3{+0.018f * h_sc, 0.0f, 0.011f * h_sc},
      p_l4 + V3{-0.018f * h_sc, 0.0f, 0.011f * h_sc},
  };
  ext_iliac_anchor = {
      V3{+0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc},
      V3{-0.068f * h_sc, pelv_mid.y + 0.010f * h_sc, pelv_mid.z + 0.032f * h_sc},
  };

  m_full = (opt.view_mode == LymphaticSystemViewMode::FullBody);
  do_hn  = m_full || opt.view_mode == LymphaticSystemViewMode::HeadNeckWaldeyer;
  do_td  = m_full || opt.view_mode == LymphaticSystemViewMode::ThoracicCentral ||
           opt.view_mode == LymphaticSystemViewMode::HeadNeckWaldeyer ||
           opt.view_mode == LymphaticSystemViewMode::Abdominopelvic;
  do_med = m_full || opt.view_mode == LymphaticSystemViewMode::ThoracicCentral;
  do_abd = m_full || opt.view_mode == LymphaticSystemViewMode::Abdominopelvic;
  do_ul  = m_full || opt.view_mode == LymphaticSystemViewMode::UpperLimbAxillary;
  do_ll  = m_full || opt.view_mode == LymphaticSystemViewMode::LowerLimbInguinal;

  acc_hn.init("FMA5031",  "Lymph_HeadNeckWaldeyer",         BoneMaterialKind::LymphaticVessel, 18.0f);
  acc_td.init("FMA5031",  "Lymph_ThoracicDuctCentral",      BoneMaterialKind::LymphaticVessel, 15.0f);
  acc_med.init("FMA12767","Lymph_MediastinalThoracic",      BoneMaterialKind::LymphNode,       28.0f);
  acc_abd.init("FMA12792","Lymph_AbdominopelvicMesenteric", BoneMaterialKind::LymphNode,       26.0f);
  acc_ul.init("FMA14166", "Lymph_UpperLimbAxillary",        BoneMaterialKind::LymphaticVessel, 20.0f);
  acc_ll.init("FMA44225", "Lymph_LowerLimbInguinal",        BoneMaterialKind::LymphaticVessel, 20.0f);
}

void LymphBuildCtx::build_limb_layers() {
  // ================================================================================================
  // LAYER 5: `Lymph_UpperLimbAxillary` — Bilateral Berg Levels I-III Axillary, Rotter's,
  //          Deltopectoral (Mohrenheim), Epitrochlear & Basilic/Cephalic/Deep/Palmar Collectors
  // ================================================================================================
  if (do_ul) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const V3 va = (si == 0) ? va_left : va_right;
      const V3 sc_hub = subclav_hub[static_cast<size_t>(si)];

      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      const V3 p_sh{rig.joints[j_arm].pivot[0],  rig.joints[j_arm].pivot[1],  rig.joints[j_arm].pivot[2]};
      const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

      const PartBBox* bb_hum = get_bb(std::string("Humerus") + suf);
      const PartBBox* bb_rad = get_bb(std::string("Radius") + suf);
      const PartBBox* bb_uln = get_bb(std::string("Ulna") + suf);
      const PartBBox* bb_hm1 = get_bb(std::string("HandMeta1") + suf);
      const PartBBox* bb_hm3 = get_bb(std::string("HandMeta3") + suf);
      const PartBBox* bb_hm5 = get_bb(std::string("HandMeta5") + suf);

      const V3 arm_down  = norm3(p_el - p_sh);
      const V3 fore_down = norm3(p_wr - p_el);
      const V3 arm_lat   = norm3(V3{s, 0.0f, 0.0f} - arm_down * dot3(V3{s, 0.0f, 0.0f}, arm_down));
      const V3 arm_ant   = norm3(cross3(arm_lat * s, arm_down));
      const V3 fore_lat  = norm3(V3{s, 0.0f, 0.0f} - fore_down * dot3(V3{s, 0.0f, 0.0f}, fore_down));
      const V3 fore_ant  = norm3(cross3(fore_lat * s, fore_down));

      // Axillary anatomical pocket just medial & inferior to glenohumeral head (clear of ribs & humerus!)
      const V3 ax_base = bb_hum
                             ? V3{(si == 0 ? bb_hum->bmin.x : bb_hum->bmax.x) - s * 0.014f * h_sc,
                                  bb_hum->bmax.y - 0.048f * h_sc,
                                  bb_hum->ctr.z + 0.010f * h_sc}
                             : (p_sh + V3{-s * 0.024f * h_sc, -0.036f * h_sc, 0.012f * h_sc});

      // Berg Level I: Anterior Pectoral (Sorgius breast sentinel!), Posterior Subscapular, Lateral Humeral
      const V3 ax_pec1 = ax_base + V3{-s * 0.012f * h_sc, -0.050f * h_sc,  0.032f * h_sc};  // Sorgius anterior pectoral
      const V3 ax_pec2 = ax_base + V3{-s * 0.008f * h_sc, -0.026f * h_sc,  0.026f * h_sc};
      const V3 ax_sub1 = ax_base + V3{-s * 0.006f * h_sc, -0.034f * h_sc, -0.016f * h_sc};  // Posterior subscapular
      const V3 ax_lat1 = ax_base + V3{ s * 0.004f * h_sc, -0.036f * h_sc,  0.004f * h_sc};  // Lateral humeral 1
      const V3 ax_lat2 = ax_base + V3{ s * 0.002f * h_sc, -0.012f * h_sc,  0.006f * h_sc};  // Lateral humeral 2

      // Berg Level II: Central Axillary + Interpectoral (Rotter's)
      const V3 ax_cen1 = ax_base + V3{-s * 0.016f * h_sc, -0.006f * h_sc,  0.014f * h_sc};
      const V3 ax_cen2 = ax_base + V3{-s * 0.026f * h_sc,  0.010f * h_sc,  0.010f * h_sc};
      const V3 ax_rot  = lerp3(ax_pec2, sc_hub, 0.45f) + V3{0.0f, 0.004f * h_sc, 0.018f * h_sc};

      // Berg Level III: Apical Axillary -> Retroclavicular Subclavian Lymphatic Trunk -> Pirogoff Angle!
      const V3 ax_api1 = lerp3(ax_cen2, sc_hub, 0.52f);
      const V3 ax_api2 = sc_hub;  // Strictly posterior to clavicle!

      emit_node_chain(acc_ul, {ax_lat1, ax_lat2, ax_cen1, ax_cen2, ax_api1, ax_api2},
                      V3{-s, 0.3f, 0.0f}, 0.0072f, 0.0048f, 0.0036f,
                      td_r * 0.74f, j_sh, j_th, 0.65f, va);
      emit_node_chain(acc_ul, {ax_pec1, ax_pec2, ax_rot},
                      V3{-s, 0.2f, -0.6f}, 0.0068f, 0.0045f, 0.0035f,
                      td_r * 0.64f, j_sh, j_th, 0.55f, ax_api1);
      emit_node_chain(acc_ul, {ax_sub1}, V3{-s, 0.2f, 0.6f},
                      0.0064f, 0.0042f, 0.0033f, td_r * 0.60f, j_sh, j_th, 0.60f, ax_cen1);

      // Deltopectoral (Infraclavicular / Mohrenheim) sentinel nodes along Cephalic groove -> Apical Level III!
      const V3 dp_n1 = p_sh + V3{-s * 0.006f * h_sc, -0.018f * h_sc, 0.030f * h_sc};
      const V3 dp_n2 = lerp3(dp_n1, sc_hub, 0.46f) + V3{0.0f, 0.004f * h_sc, 0.014f * h_sc};
      emit_node_chain(acc_ul, {dp_n1, dp_n2}, V3{-s, -0.2f, -0.7f},
                      0.0056f, 0.0038f, 0.0030f, td_r * 0.58f, j_sh, j_arm, 0.70f, ax_api2);

      // Epitrochlear (Supratrochlear) sentinel nodes (~35 mm proximal to medial humeral epicondyle!)
      const V3 epi_n1 = p_el - arm_down * (0.038f * h_sc) - arm_lat * (0.024f * h_sc) + arm_ant * (0.010f * h_sc);
      const V3 epi_n2 = p_el - arm_down * (0.054f * h_sc) - arm_lat * (0.022f * h_sc) + arm_ant * (0.009f * h_sc);
      emit_node_chain(acc_ul, {epi_n1, epi_n2}, arm_lat,
                      0.0054f, 0.0037f, 0.0029f, td_r * 0.56f, j_arm, j_fore, 0.80f, ax_lat1);

      // Hand axes (live metacarpals 1, 3, 5) — anchored to live distal wrist pivot `p_wr` (NOT whole-bone Ulna bbox!)
      const V3 h_palm = norm3(fore_ant);
      const V3 h_dist = norm3(bb_hm3 ? (bb_hm3->ctr - p_wr) : fore_down);
      const V3 wr_rad = p_wr + fore_lat * (0.015f * h_sc) + fore_ant * (0.006f * h_sc);
      const V3 wr_uln = p_wr - fore_lat * (0.015f * h_sc) + fore_ant * (0.005f * h_sc);
      const V3 wr_mid = lerp3(wr_rad, wr_uln, 0.5f) + h_palm * (0.005f * h_sc);
      const V3 palm_arch = bb_hm3 ? (bb_hm3->ctr + h_palm * (0.007f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc));
      const V3 dors_arch = bb_hm3 ? (bb_hm3->ctr - h_palm * (0.008f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc) - h_palm * (0.014f * h_sc));
      (void)bb_rad; (void)bb_uln;

      // Suami Medial (Basilic) Superficial Bundle (tightly hugging medial Ulna/Humerus alongside Basilic Vein!)
      for (int bi = 0; bi < 2; ++bi) {
        const float off = (bi == 0 ? -0.002f : 0.004f) * h_sc;
        const V3 f_mid = lerp3(wr_uln, epi_n1, 0.50f) - fore_lat * (0.004f * h_sc) + fore_ant * (0.008f * h_sc + off);
        const V3 a_mid = lerp3(epi_n1, ax_lat1, 0.50f) - arm_lat * (0.004f * h_sc) + arm_ant * (0.006f * h_sc + off);
        acc_ul.append_beaded_vessel(
            {{palm_arch - fore_lat * (0.012f * h_sc), 0.00066f * r_sc, j_hand, j_hand, 1.0f},
             {wr_uln + h_palm * (off * 0.4f),         0.00074f * r_sc, j_hand, j_fore, 0.55f},
             {f_mid,                                  0.00080f * r_sc, j_fore, j_fore, 1.0f},
             {epi_n1 + arm_ant * (off * 0.5f),        0.00086f * r_sc, j_arm,  j_fore, 0.72f},
             {a_mid,                                  0.00092f * r_sc, j_arm,  j_arm,  1.0f},
             {ax_lat1,                                0.00102f * r_sc, j_sh,   j_arm,  0.65f}},
            44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Suami Lateral (Cephalic) Superficial Bundle (tightly hugging lateral Radius/Humerus alongside Cephalic Vein!)
      {
        const V3 el_lat = p_el + arm_lat * (0.016f * h_sc) + arm_ant * (0.012f * h_sc);
        const V3 f_lat  = lerp3(wr_rad, el_lat, 0.50f) + fore_lat * (0.005f * h_sc) + fore_ant * (0.006f * h_sc);
        const V3 a_lat  = lerp3(el_lat, dp_n1, 0.50f) + arm_lat * (0.006f * h_sc) + arm_ant * (0.010f * h_sc);
        acc_ul.append_beaded_vessel(
            {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.007f * h_sc)) : (dors_arch + fore_lat * (0.018f * h_sc)),
              0.00068f * r_sc, j_hand, j_hand, 1.0f},
             {wr_rad, 0.00076f * r_sc, j_hand, j_fore, 0.55f},
             {f_lat,  0.00082f * r_sc, j_fore, j_fore, 1.0f},
             {el_lat, 0.00086f * r_sc, j_fore, j_arm,  0.50f},
             {a_lat,  0.00090f * r_sc, j_arm,  j_arm,  1.0f},
             {dp_n1,  0.00096f * r_sc, j_sh,   j_arm,  0.65f}},
            44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Deep Brachial Collector (Deep palm -> Cubital fossa -> Medial arm -> Lateral Axillary)
      {
        const V3 cf_mid = p_el + fore_ant * (0.016f * h_sc);
        const V3 br_mid = lerp3(p_el, p_sh, 0.50f) - arm_lat * (0.016f * h_sc) + arm_ant * (0.006f * h_sc);
        acc_ul.append_beaded_vessel(
            {{palm_arch, 0.00066f * r_sc, j_hand, j_hand, 1.0f},
             {wr_mid,    0.00074f * r_sc, j_hand, j_fore, 0.55f},
             {lerp3(wr_mid, cf_mid, 0.50f) + fore_ant * (0.008f * h_sc), 0.00080f * r_sc, j_fore, j_fore, 1.0f},
             {cf_mid,    0.00086f * r_sc, j_fore, j_arm,  0.50f},
             {br_mid,    0.00092f * r_sc, j_arm,  j_arm,  1.0f},
             {ax_lat2,   0.00102f * r_sc, j_sh,   j_arm,  0.60f}},
            28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.015f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Dorsal & Palmar Hand Lymphatic Arch + 5 Digital Web Collectors (hug metacarpals & proximal phalanges!)
      acc_ul.append_beaded_vessel(
          {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.008f * h_sc)) : (dors_arch + fore_lat * (0.022f * h_sc)),
            0.00064f * r_sc, j_hand, j_hand, 1.0f},
           {dors_arch, 0.00068f * r_sc, j_hand, j_hand, 1.0f},
           {bb_hm5 ? (bb_hm5->ctr - h_palm * (0.008f * h_sc)) : (dors_arch - fore_lat * (0.022f * h_sc)),
            0.00064f * r_sc, j_hand, j_hand, 1.0f},
           {wr_uln - h_palm * (0.004f * h_sc), 0.00074f * r_sc, j_hand, j_fore, 0.60f}},
          16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      for (int d = 1; d <= 5; ++d) {
        const PartBBox* bm = get_bb("HandMeta" + std::to_string(d) + suf);
        const PartBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
        const PartBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
        const V3 p0 = (d <= 2) ? dors_arch : palm_arch;
        const V3 pm_pt = bm ? (bm->ctr - h_palm * (0.006f * h_sc)) : lerp3(p0, p0 + h_dist * (0.040f * h_sc), 0.4f);
        const V3 pp_pt = bp ? (bp->ctr - h_palm * (0.005f * h_sc)) : (pm_pt + h_dist * (0.032f * h_sc));
        const V3 pd_pt = bd ? (bd->ctr - h_palm * (0.004f * h_sc)) : (pp_pt + h_dist * (0.026f * h_sc));
        acc_ul.append_beaded_vessel(
            {{p0,    0.00062f * r_sc, j_hand, j_hand, 1.0f},
             {pm_pt, 0.00058f * r_sc, j_hand, j_hand, 1.0f},
             {pp_pt, 0.00054f * r_sc, j_hand, j_hand, 1.0f},
             {pd_pt, 0.00050f * r_sc, j_hand, j_hand, 1.0f}},
            12, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // ================================================================================================
  // LAYER 6: `Lymph_LowerLimbInguinal` — Bilateral Daseler 5-Zone Superficial Inguinal T-Cluster,
  //          Deep Inguinal + Node of Cloquet (Rosenmuller), Popliteal Fossa Cluster, Anteromedial
  //          Great Saphenous, Posterolateral Small Saphenous, Deep & Dorsal/Plantar Pedal Bundles
  // ================================================================================================
  if (do_ll) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const V3 ei_target = ext_iliac_anchor[static_cast<size_t>(si)];

      const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      const PartBBox* bb_fem = get_bb(std::string("Femur") + suf);
      const PartBBox* bb_tib = get_bb(std::string("Tibia") + suf);
      const PartBBox* bb_fib = get_bb(std::string("Fibula") + suf);
      const PartBBox* bb_fm1 = get_bb(std::string("FootMeta1") + suf);
      const PartBBox* bb_fm3 = get_bb(std::string("FootMeta3") + suf);
      const PartBBox* bb_fm5 = get_bb(std::string("FootMeta5") + suf);

      // Femoral triangle apex just anterior-medial to proximal femur
      const V3 fem_tri = bb_fem
                             ? V3{bb_fem->ctr.x - s * 0.016f * h_sc,
                                  bb_fem->bmax.y - 0.032f * h_sc,
                                  bb_fem->bmax.z + 0.022f * h_sc}
                             : (p_hp + V3{-s * 0.014f * h_sc, -0.028f * h_sc, 0.042f * h_sc});

      // Daseler 5-Zone Superficial Inguinal T-Cluster (Horizontal + Vertical along Saphenofemoral Junction!)
      const V3 ing_slat = fem_tri + V3{ s * 0.028f * h_sc,  0.014f * h_sc,  0.008f * h_sc};  // Superolateral (flank/gluteal)
      const V3 ing_smed = fem_tri + V3{-s * 0.024f * h_sc,  0.006f * h_sc,  0.012f * h_sc};  // Superomedial (perineum/genitalia!)
      const V3 ing_cen  = fem_tri + V3{ 0.000f,            -0.004f * h_sc,  0.014f * h_sc};  // Central saphenofemoral
      const V3 ing_ilat = fem_tri + V3{ s * 0.012f * h_sc, -0.034f * h_sc,  0.010f * h_sc};  // Inferolateral
      const V3 ing_imed = fem_tri + V3{-s * 0.014f * h_sc, -0.056f * h_sc,  0.008f * h_sc};  // Inferomedial vertical

      // Deep Inguinal (3 nodes inside femoral sheath) topped by Node of Cloquet (Rosenmuller) -> External Iliac!
      const V3 ding_1   = fem_tri + V3{-s * 0.008f * h_sc, -0.024f * h_sc, -0.004f * h_sc};
      const V3 ding_2   = fem_tri + V3{-s * 0.006f * h_sc, -0.004f * h_sc, -0.002f * h_sc};
      const V3 cloquet  = lerp3(ding_2, ei_target, 0.52f) + V3{0.0f, 0.0f, 0.008f * h_sc};   // Node of Cloquet!

      emit_node_chain(acc_ll, {ing_imed, ing_cen, ding_2, cloquet},
                      V3{-s * 0.3f, 0.2f, -0.9f}, 0.0076f, 0.0050f, 0.0038f,
                      td_r * 0.72f, j_pe, j_thg, 0.65f, ei_target);
      emit_node_chain(acc_ll, {ing_slat}, V3{-s, 0.0f, -0.8f},
                      0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, j_pe, j_thg, 0.75f, ing_cen);
      emit_node_chain(acc_ll, {ing_smed}, V3{ s, 0.0f, -0.8f},
                      0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, j_pe, j_thg, 0.75f, ing_cen);
      emit_node_chain(acc_ll, {ing_ilat, ding_1}, V3{-s * 0.4f, 0.0f, -0.8f},
                      0.0066f, 0.0044f, 0.0034f, td_r * 0.60f, j_thg, j_pe, 0.60f, ding_2);

      // Popliteal Lymph Node Cluster (5 nodes nestled cleanly inside posterior popliteal fossa!)
      const V3 pop_c = p_kn + V3{0.0f, 0.008f * h_sc, -0.044f * h_sc};
      const V3 pop_n1 = pop_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.002f * h_sc};
      const V3 pop_n2 = pop_c + V3{ s * 0.007f * h_sc, -0.004f * h_sc, -0.003f * h_sc};
      const V3 pop_n3 = pop_c + V3{-s * 0.006f * h_sc,  0.014f * h_sc, -0.002f * h_sc};
      const V3 pop_n4 = pop_c + V3{ s * 0.005f * h_sc,  0.028f * h_sc,  0.002f * h_sc};

      // Deep Femoral collector ascending from Popliteal Fossa through Hunter's adductor canal -> Deep Inguinal!
      const V3 hunter_mid = lerp3(p_kn, p_hp, 0.48f) + V3{-s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
      emit_node_chain(acc_ll, {pop_n1, pop_n2, pop_n3, pop_n4}, {0.0f, 0.0f, 1.0f},
                      0.0058f, 0.0040f, 0.0031f, td_r * 0.62f, j_leg, j_thg, 0.55f, hunter_mid);
      acc_ll.append_beaded_vessel(
          {{hunter_mid, td_r * 0.64f, j_thg, j_leg, 0.72f},
           {lerp3(hunter_mid, ding_1, 0.55f) + V3{-s * 0.008f * h_sc, 0.0f, 0.012f * h_sc}, td_r * 0.68f, j_thg, j_thg, 1.0f},
           {ding_1,     td_r * 0.72f, j_thg, j_pe,  0.65f}},
          18, 7, BoneMaterialKind::LymphaticVessel, 0.16f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      // Ankle & Foot landmarks — anchored to live distal ankle pivot `p_ak` (NOT whole-bone Fibula knee bbox!)
      const V3 med_mal = p_ak + V3{-s * 0.024f * h_sc, 0.006f * h_sc,  0.014f * h_sc};
      const V3 lat_mal = p_ak + V3{ s * 0.022f * h_sc, 0.002f * h_sc, -0.014f * h_sc};
      (void)bb_fib;
      const V3 foot_m1 = bb_fm1 ? (bb_fm1->ctr + V3{0.0f, 0.010f * h_sc, 0.012f * h_sc})
                                : (p_ak + V3{-s * 0.022f * h_sc, -0.056f * h_sc, 0.118f * h_sc});
      const V3 foot_m3 = bb_fm3 ? (bb_fm3->ctr + V3{0.0f, 0.011f * h_sc, 0.010f * h_sc})
                                : (p_ak + V3{ 0.000f,            -0.054f * h_sc, 0.115f * h_sc});
      const V3 foot_m5 = bb_fm5 ? (bb_fm5->ctr + V3{0.0f, 0.010f * h_sc, 0.008f * h_sc})
                                : (p_ak + V3{ s * 0.028f * h_sc, -0.056f * h_sc, 0.100f * h_sc});

      // Suami Anteromedial (Great Saphenous) Superficial Bundle — tightly hugging medial Tibia/Femur
      // directly alongside the Great Saphenous Vein (zero midline thigh bow-out!)
      const float tib_med_x = bb_tib ? (si == 0 ? bb_tib->bmin.x : bb_tib->bmax.x) : (p_ak.x - s * 0.020f * h_sc);
      const float fem_med_x = bb_fem ? (si == 0 ? bb_fem->bmin.x : bb_fem->bmax.x) : (p_kn.x - s * 0.024f * h_sc);
      const float kn_med_x  = (si == 0) ? std::max(0.044f * h_sc, std::min(tib_med_x, fem_med_x) - 0.005f * h_sc)
                                        : std::min(-0.044f * h_sc, std::max(tib_med_x, fem_med_x) + 0.005f * h_sc);
      for (int bi = 0; bi < 3; ++bi) {
        const float bo = (static_cast<float>(bi) - 1.0f) * 0.0038f * h_sc;
        const V3 kn_med{kn_med_x, p_kn.y, p_kn.z - 0.008f * h_sc + bo};
        const V3 calf_m{lerp3(med_mal, kn_med, 0.50f).x - s * 0.004f * h_sc,
                        lerp3(med_mal, kn_med, 0.50f).y,
                        lerp3(med_mal, kn_med, 0.50f).z + 0.004f * h_sc + bo};
        const V3 th_med{lerp3(kn_med, ing_imed, 0.52f).x - s * 0.003f * h_sc,
                        lerp3(kn_med, ing_imed, 0.52f).y,
                        lerp3(kn_med, ing_imed, 0.52f).z + 0.010f * h_sc + bo};
        const V3 start_f = (bi == 0) ? foot_m1 : ((bi == 1) ? foot_m3 : lerp3(foot_m1, foot_m3, 0.5f));
        acc_ll.append_beaded_vessel(
            {{start_f,                               0.00068f * r_sc, j_ft,  j_ft,  1.0f},
             {med_mal + V3{0.0f, 0.0f, bo * 0.5f},   0.00078f * r_sc, j_ft,  j_leg, 0.55f},
             {calf_m,                                0.00084f * r_sc, j_leg, j_leg, 1.0f},
             {kn_med,                                0.00090f * r_sc, j_leg, j_thg, 0.50f},
             {th_med,                                0.00096f * r_sc, j_thg, j_thg, 1.0f},
             {ing_imed,                              0.00106f * r_sc, j_thg, j_pe,  0.55f}},
            56, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.018f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Suami Posterolateral (Small Saphenous) Bundle — hugs posterior calf midline directly alongside
      // Small Saphenous Vein into Popliteal Fossa (ZERO lateral bow outside Fibula!)
      const float calf_mid_x = 0.5f * (p_ak.x + p_kn.x);
      for (int bi = 0; bi < 2; ++bi) {
        const float bo = (bi == 0 ? -0.0035f : 0.0035f) * h_sc;
        const V3 achil_p{lerp3(lat_mal, V3{calf_mid_x, p_ak.y, p_ak.z}, 0.55f).x + bo,
                         p_ak.y + 0.048f * h_sc, p_ak.z - 0.024f * h_sc};
        const V3 calf_p1{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.42f).y, p_ak.z - 0.028f * h_sc};
        const V3 calf_p2{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.76f).y, p_kn.z - 0.042f * h_sc};
        acc_ll.append_beaded_vessel(
            {{foot_m5,  0.00066f * r_sc, j_ft,  j_ft,  1.0f},
             {lat_mal,  0.00076f * r_sc, j_ft,  j_leg, 0.55f},
             {achil_p,  0.00080f * r_sc, j_leg, j_leg, 1.0f},
             {calf_p1,  0.00084f * r_sc, j_leg, j_leg, 1.0f},
             {calf_p2,  0.00090f * r_sc, j_leg, j_leg, 1.0f},
             {pop_n1,   0.00098f * r_sc, j_leg, j_thg, 0.72f}},
            40, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Deep Anterior/Posterior Tibial Collector (Dorsal foot -> Anterior interosseous -> Popliteal!)
      {
        const V3 ant_shin = lerp3(p_ak, p_kn, 0.50f) + V3{s * 0.012f * h_sc, 0.0f, 0.020f * h_sc};
        const V3 pop_in   = p_kn + V3{s * 0.010f * h_sc, -0.036f * h_sc, -0.022f * h_sc};
        acc_ll.append_beaded_vessel(
            {{foot_m3,                                          0.00066f * r_sc, j_ft,  j_ft,  1.0f},
             {p_ak + V3{0.0f, 0.012f * h_sc, 0.024f * h_sc},   0.00074f * r_sc, j_ft,  j_leg, 0.55f},
             {ant_shin,                                         0.00080f * r_sc, j_leg, j_leg, 1.0f},
             {pop_in,                                           0.00086f * r_sc, j_leg, j_leg, 1.0f},
             {pop_n2,                                           0.00092f * r_sc, j_leg, j_thg, 0.72f}},
            28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.016f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }

      // Dorsal Pedal Lymphatic Arch + 5 Pedal Digital Web Collectors!
      acc_ll.append_beaded_vessel(
          {{foot_m1, 0.00066f * r_sc, j_ft, j_ft, 1.0f},
           {foot_m3, 0.00070f * r_sc, j_ft, j_ft, 1.0f},
           {foot_m5, 0.00066f * r_sc, j_ft, j_ft, 1.0f}},
          14, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, res.bone_clearance_pushes);
      ++res.collecting_vessels_built;

      for (int d = 1; d <= 5; ++d) {
        const PartBBox* bm = get_bb("FootMeta" + std::to_string(d) + suf);
        const PartBBox* bp = get_bb("FootProxP" + std::to_string(d) + suf);
        const V3 base_f = (d <= 2) ? foot_m1 : ((d == 3) ? foot_m3 : foot_m5);
        const V3 pm_pt = bm ? (bm->ctr + V3{0.0f, 0.009f * h_sc, 0.006f * h_sc}) : base_f;
        const V3 pp_pt = bp ? (bp->ctr + V3{0.0f, 0.008f * h_sc, 0.008f * h_sc}) : (pm_pt + V3{0.0f, -0.004f * h_sc, 0.036f * h_sc});
        acc_ll.append_beaded_vessel(
            {{base_f, 0.00062f * r_sc, j_ft, j_ft, 1.0f},
             {pm_pt,  0.00058f * r_sc, j_ft, j_ft, 1.0f},
             {pp_pt,  0.00052f * r_sc, j_ft, j_ft, 1.0f}},
            10, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, res.bone_clearance_pushes);
        ++res.collecting_vessels_built;
      }
    }
  }

  // Finalize and attach all non-empty Phase 5C layers onto `skel`
}

void LymphBuildCtx::finalize_layers() {
  std::array<LymphMeshAccum*, 6> layers{&acc_hn, &acc_td, &acc_med, &acc_abd, &acc_ul, &acc_ll};
  for (auto* acc : layers) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    if (opt.enforce_bone_clearance && bh_ptr) {
      const size_t nv = acc->mesh.positions.size() / 3u;
      for (int pass = 0; pass < 6; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          if (i < acc->mesh.vertex_material.size() &&
              acc->mesh.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt)) {
            continue;
          }
          V3 p{acc->mesh.positions[i * 3u], acc->mesh.positions[i * 3u + 1u], acc->mesh.positions[i * 3u + 2u]};
          if (bh_ptr->push_outside_bones(p, 0.0024f)) {
            acc->mesh.positions[i * 3u] = p.x;
            acc->mesh.positions[i * 3u + 1u] = p.y;
            acc->mesh.positions[i * 3u + 2u] = p.z;
            ++res.bone_clearance_pushes;
          }
        }
      }
    }
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(acc->mesh));
  }
}

}  // namespace bs::anatomy::lymphatic_detail

namespace bs::anatomy {
using namespace lymphatic_detail;

LymphaticSystemResult attach_lymphatic_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticSystemOptions& opt) {
  LymphBuildCtx ctx(skel, genome, opt);
  ctx.initialize();
  ctx.build_axial_layers();
  ctx.build_limb_layers();
  ctx.finalize_layers();
  return std::move(ctx.res);
}

LymphaticSystemContinuityReport audit_lymphatic_system_continuity(
    const ProceduralSkeleton& skel) {
  LymphaticSystemContinuityReport rep{};
  const auto pm = index_all_parts(skel);

  auto find_part = [&](const char* nm) -> const ProceduralBoneMesh* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &skel.parts[it->second.part_idx] : nullptr;
  };

  for (const auto& pt : skel.parts) {
    if (is_lymph_part_name(pt.name) && !pt.positions.empty()) ++rep.lymph_layer_count;
  }

  const auto* td  = find_part("Lymph_ThoracicDuctCentral");
  const auto* med = find_part("Lymph_MediastinalThoracic");
  const auto* abd = find_part("Lymph_AbdominopelvicMesenteric");
  const auto* ul  = find_part("Lymph_UpperLimbAxillary");
  const auto* ll  = find_part("Lymph_LowerLimbInguinal");

  // 1. Thoracic Duct & Cisterna Chyli vertical spans
  if (td && !td->positions.empty()) {
    float ymin = 1e9f, ymax = -1e9f;
    float cmin = 1e9f, cmax = -1e9f;
    const size_t nv = td->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float y = td->positions[i * 3u + 1u];
      ymin = std::min(ymin, y);
      ymax = std::max(ymax, y);
      if (i < td->vertex_material.size() &&
          td->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ChyleLacteal)) {
        cmin = std::min(cmin, y);
        cmax = std::max(cmax, y);
      }
    }
    rep.thoracic_duct_span_mm = (ymax > ymin) ? (ymax - ymin) * 1000.0f : 0.0f;
    rep.cisterna_chyli_span_mm = (cmax > cmin) ? (cmax - cmin) * 1000.0f : 0.0f;

    // Left & Right Pirogoff venous angle gaps against MRI Organ_LymphVenousConfluence or Vascular_Veins!
    const auto* veins = find_part("Organ_LymphVenousConfluence");
    if (!veins) veins = find_part("Vascular_Veins");
    if (veins && !veins->positions.empty()) {
      const auto it_st = pm.find("Sternum");
      const float y_ref = (it_st != pm.end() && it_st->second.ok) ? (it_st->second.bmax.y + 0.014f) : 0.42f;
      const size_t nvv = veins->positions.size() / 3u;
      float best_l = 999.0f, best_r = 999.0f;
      for (size_t i = 0; i < nvv; i += std::max<size_t>(1u, nvv / 3000u)) {
        const V3 vp{veins->positions[i * 3u], veins->positions[i * 3u + 1u], veins->positions[i * 3u + 2u]};
        if (std::fabs(vp.y - y_ref) > 0.055f) continue;
        if (vp.x > 0.012f && vp.x < 0.055f) {
          best_l = std::min(best_l, min_dist_part_to_point_mm(*td, vp));
        } else if (vp.x < -0.012f && vp.x > -0.055f) {
          best_r = std::min(best_r, min_dist_part_to_point_mm(*td, vp));
        }
      }
      rep.left_pirogoff_gap_mm = best_l;
      rep.right_pirogoff_gap_mm = best_r;
    }
  }

  // 2. Extremity collector reach (hand & foot)
  if (ul) {
    if (const auto* hp = find_part("HandDistP3_L")) {
      rep.hand_collector_reach_gap_mm = min_dist_between_parts_mm(*ul, *hp);
    } else if (const auto* hm = find_part("HandMeta3_L")) {
      rep.hand_collector_reach_gap_mm = min_dist_between_parts_mm(*ul, *hm);
    }
  }
  if (ll) {
    if (const auto* fp = find_part("FootProxP1_L")) {
      rep.foot_collector_reach_gap_mm = min_dist_between_parts_mm(*ll, *fp);
    } else if (const auto* fm = find_part("FootMeta1_L")) {
      rep.foot_collector_reach_gap_mm = min_dist_between_parts_mm(*ll, *fm);
    }
  }

  // 3. Live Phase 4 organ hilum bridges
  if (med) {
    if (const auto* lg = find_part("Organ_LungLeftLobes")) {
      rep.lung_hilum_gap_mm = min_dist_between_parts_mm(*med, *lg);
    }
  }
  if (abd) {
    if (const auto* sp = find_part("Organ_Spleen")) {
      rep.spleen_hilum_gap_mm = min_dist_between_parts_mm(*abd, *sp);
    }
    if (const auto* kd = find_part("Organ_Kidneys")) {
      rep.kidney_hilum_gap_mm = min_dist_between_parts_mm(*abd, *kd);
    }
    if (const auto* bl = find_part("Organ_UretersBladder")) {
      rep.bladder_pelvic_gap_mm = min_dist_between_parts_mm(*abd, *bl);
    }
  }

  // 4. Cortical bone clearance check (exempting deep pharyngeal MALT tonsils inside oral/nasopharynx)
  BoneSpatialHash bh;
  bh.build(skel);
  for (const auto& pt : skel.parts) {
    if (!is_lymph_part_name(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t stride = std::max<size_t>(1u, nv / 2400u);
    for (size_t i = 0; i < nv; i += stride) {
      if (i < pt.vertex_material.size() &&
          pt.vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt)) {
        continue;
      }
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.0020f, ns, d)) {
        if (dot3(p - ns.p, ns.n) < -0.0012f) {
          ++rep.bone_penetration_verts;
        }
      }
    }
  }

  rep.valid = (rep.lymph_layer_count >= 1u && rep.thoracic_duct_span_mm >= 300.0f);
  return rep;
}


}  // namespace bs::anatomy
