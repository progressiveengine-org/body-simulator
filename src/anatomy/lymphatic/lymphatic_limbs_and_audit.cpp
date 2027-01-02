// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::lymphatic_detail {

// Defined in `lymphatic_axial.cpp` for unified single-barrier parallel dispatch across all 6 layers.
void merge_lymph_accums(LymphMeshAccum& dst, const std::vector<const LymphMeshAccum*>& srcs);
void emit_node_chain_local(
    const LymphBuildCtx& ctx, LymphMeshAccum& acc,
    size_t& out_nodes, size_t& out_vessels, size_t& out_pushes,
    const std::vector<V3>& pts, const V3& hilum_dir,
    float r_len, float r_wid, float r_thk, float duct_r,
    uint8_t ja, uint8_t jb, float wa, const V3& drain_target,
    BoneMaterialKind duct_mat = BoneMaterialKind::LymphaticVessel,
    bool enforce_clear = true);
void run_axial_lymph_task_group(
    const LymphBuildCtx& ctx, int layer_kind, int si, int sub,
    LymphMeshAccum& out_acc, size_t& out_nodes, size_t& out_malt,
    size_t& out_vessels, size_t& out_pushes,
    bool& out_bridged_lungs, bool& out_bridged_spleen_liver, bool& out_bridged_kidneys_pelvis);

namespace {

void run_upper_limb_task_group(
    const LymphBuildCtx& ctx,
    int si,
    int sub,
    LymphMeshAccum& out_acc,
    size_t& out_nodes,
    size_t& out_vessels,
    size_t& out_pushes) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float td_r = ctx.td_r;
  const BoneSpatialHash* bh_ptr = ctx.bh_ptr;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const char* suf = (si == 0) ? "_L" : "_R";
  const V3 va = (si == 0) ? ctx.va_left : ctx.va_right;
  const V3 sc_hub = ctx.subclav_hub[static_cast<size_t>(si)];

  const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
  const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
  const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
  const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

  const V3 p_sh{ctx.rig.joints[j_arm].pivot[0],  ctx.rig.joints[j_arm].pivot[1],  ctx.rig.joints[j_arm].pivot[2]};
  const V3 p_el{ctx.rig.joints[j_fore].pivot[0], ctx.rig.joints[j_fore].pivot[1], ctx.rig.joints[j_fore].pivot[2]};
  const V3 p_wr{ctx.rig.joints[j_hand].pivot[0], ctx.rig.joints[j_hand].pivot[1], ctx.rig.joints[j_hand].pivot[2]};

  const PartBBox* bb_hum = ctx.get_bb(std::string("Humerus") + suf);
  const PartBBox* bb_hm1 = ctx.get_bb(std::string("HandMeta1") + suf);
  const PartBBox* bb_hm3 = ctx.get_bb(std::string("HandMeta3") + suf);
  const PartBBox* bb_hm5 = ctx.get_bb(std::string("HandMeta5") + suf);

  const V3 arm_down  = norm3(p_el - p_sh);
  const V3 fore_down = norm3(p_wr - p_el);
  const V3 arm_lat   = norm3(V3{s, 0.0f, 0.0f} - arm_down * dot3(V3{s, 0.0f, 0.0f}, arm_down));
  const V3 arm_ant   = norm3(cross3(arm_lat * s, arm_down));
  const V3 fore_lat  = norm3(V3{s, 0.0f, 0.0f} - fore_down * dot3(V3{s, 0.0f, 0.0f}, fore_down));
  const V3 fore_ant  = norm3(cross3(fore_lat * s, fore_down));

  const V3 ax_base = bb_hum
                         ? V3{(si == 0 ? bb_hum->bmin.x : bb_hum->bmax.x) - s * 0.014f * h_sc,
                              bb_hum->bmax.y - 0.048f * h_sc,
                              bb_hum->ctr.z + 0.010f * h_sc}
                         : (p_sh + V3{-s * 0.024f * h_sc, -0.036f * h_sc, 0.012f * h_sc});

  const V3 ax_pec1 = ax_base + V3{-s * 0.012f * h_sc, -0.050f * h_sc,  0.032f * h_sc};
  const V3 ax_pec2 = ax_base + V3{-s * 0.008f * h_sc, -0.026f * h_sc,  0.026f * h_sc};
  const V3 ax_sub1 = ax_base + V3{-s * 0.006f * h_sc, -0.034f * h_sc, -0.016f * h_sc};
  const V3 ax_lat1 = ax_base + V3{ s * 0.004f * h_sc, -0.036f * h_sc,  0.004f * h_sc};
  const V3 ax_lat2 = ax_base + V3{ s * 0.002f * h_sc, -0.012f * h_sc,  0.006f * h_sc};

  const V3 ax_cen1 = ax_base + V3{-s * 0.016f * h_sc, -0.006f * h_sc,  0.014f * h_sc};
  const V3 ax_cen2 = ax_base + V3{-s * 0.026f * h_sc,  0.010f * h_sc,  0.010f * h_sc};
  const V3 ax_rot  = lerp3(ax_pec2, sc_hub, 0.45f) + V3{0.0f, 0.004f * h_sc, 0.018f * h_sc};
  const V3 ax_api1 = lerp3(ax_cen2, sc_hub, 0.52f);
  const V3 ax_api2 = sc_hub;

  const V3 dp_n1 = p_sh + V3{-s * 0.006f * h_sc, -0.018f * h_sc, 0.030f * h_sc};
  const V3 dp_n2 = lerp3(dp_n1, sc_hub, 0.46f) + V3{0.0f, 0.004f * h_sc, 0.014f * h_sc};
  const V3 epi_n1 = p_el - arm_down * (0.038f * h_sc) - arm_lat * (0.024f * h_sc) + arm_ant * (0.010f * h_sc);
  const V3 epi_n2 = p_el - arm_down * (0.054f * h_sc) - arm_lat * (0.022f * h_sc) + arm_ant * (0.009f * h_sc);

  if (sub == 0) {
    // Berg Levels I-III Axillary, Rotter's, Subscapular, Deltopectoral & Epitrochlear nodes
    auto emit_chain = [&](const std::vector<V3>& pts, const V3& hdir,
                          float rl, float rw, float rt, float dr,
                          uint8_t ja, uint8_t jb, float wa, const V3& target) {
      emit_node_chain_local(ctx, out_acc, out_nodes, out_vessels, out_pushes,
                            pts, hdir, rl, rw, rt, dr, ja, jb, wa, target);
    };
    emit_chain({ax_lat1, ax_lat2, ax_cen1, ax_cen2, ax_api1, ax_api2},
               V3{-s, 0.3f, 0.0f}, 0.0072f, 0.0048f, 0.0036f,
               td_r * 0.74f, j_sh, ctx.j_th, 0.65f, va);
    emit_chain({ax_pec1, ax_pec2, ax_rot},
               V3{-s, 0.2f, -0.6f}, 0.0068f, 0.0045f, 0.0035f,
               td_r * 0.64f, j_sh, ctx.j_th, 0.55f, ax_api1);
    emit_chain({ax_sub1}, V3{-s, 0.2f, 0.6f},
               0.0064f, 0.0042f, 0.0033f, td_r * 0.60f, j_sh, ctx.j_th, 0.60f, ax_cen1);
    emit_chain({dp_n1, dp_n2}, V3{-s, -0.2f, -0.7f},
               0.0056f, 0.0038f, 0.0030f, td_r * 0.58f, j_sh, j_arm, 0.70f, ax_api2);
    emit_chain({epi_n1, epi_n2}, arm_lat,
               0.0054f, 0.0037f, 0.0029f, td_r * 0.56f, j_arm, j_fore, 0.80f, ax_lat1);
    return;
  }

  const V3 h_palm = norm3(fore_ant);
  const V3 h_dist = norm3(bb_hm3 ? (bb_hm3->ctr - p_wr) : fore_down);
  const V3 wr_rad = p_wr + fore_lat * (0.015f * h_sc) + fore_ant * (0.006f * h_sc);
  const V3 wr_uln = p_wr - fore_lat * (0.015f * h_sc) + fore_ant * (0.005f * h_sc);
  const V3 wr_mid = lerp3(wr_rad, wr_uln, 0.5f) + h_palm * (0.005f * h_sc);
  const V3 palm_arch = bb_hm3 ? (bb_hm3->ctr + h_palm * (0.007f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc));
  const V3 dors_arch = bb_hm3 ? (bb_hm3->ctr - h_palm * (0.008f * h_sc)) : (wr_mid + h_dist * (0.048f * h_sc) - h_palm * (0.014f * h_sc));

  if (sub == 1) {
    // Suami Medial (Basilic) x2 + Lateral (Cephalic) Superficial Bundles
    for (int bi = 0; bi < 2; ++bi) {
      const float off = (bi == 0 ? -0.002f : 0.004f) * h_sc;
      const V3 f_mid = lerp3(wr_uln, epi_n1, 0.50f) - fore_lat * (0.004f * h_sc) + fore_ant * (0.008f * h_sc + off);
      const V3 a_mid = lerp3(epi_n1, ax_lat1, 0.50f) - arm_lat * (0.004f * h_sc) + arm_ant * (0.006f * h_sc + off);
      out_acc.append_beaded_vessel(
          {{palm_arch - fore_lat * (0.012f * h_sc), 0.00066f * r_sc, j_hand, j_hand, 1.0f},
           {wr_uln + h_palm * (off * 0.4f),         0.00074f * r_sc, j_hand, j_fore, 0.55f},
           {f_mid,                                  0.00080f * r_sc, j_fore, j_fore, 1.0f},
           {epi_n1 + arm_ant * (off * 0.5f),        0.00086f * r_sc, j_arm,  j_fore, 0.72f},
           {a_mid,                                  0.00092f * r_sc, j_arm,  j_arm,  1.0f},
           {ax_lat1,                                0.00102f * r_sc, j_sh,   j_arm,  0.65f}},
          44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }

    const V3 el_lat = p_el + arm_lat * (0.016f * h_sc) + arm_ant * (0.012f * h_sc);
    const V3 f_lat  = lerp3(wr_rad, el_lat, 0.50f) + fore_lat * (0.005f * h_sc) + fore_ant * (0.006f * h_sc);
    const V3 a_lat  = lerp3(el_lat, dp_n1, 0.50f) + arm_lat * (0.006f * h_sc) + arm_ant * (0.010f * h_sc);
    out_acc.append_beaded_vessel(
        {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.007f * h_sc)) : (dors_arch + fore_lat * (0.018f * h_sc)),
          0.00068f * r_sc, j_hand, j_hand, 1.0f},
         {wr_rad, 0.00076f * r_sc, j_hand, j_fore, 0.55f},
         {f_lat,  0.00082f * r_sc, j_fore, j_fore, 1.0f},
         {el_lat, 0.00086f * r_sc, j_fore, j_arm,  0.50f},
         {a_lat,  0.00090f * r_sc, j_arm,  j_arm,  1.0f},
         {dp_n1,  0.00096f * r_sc, j_sh,   j_arm,  0.65f}},
        44, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.015f, bh_ptr, true, out_pushes);
    ++out_vessels;
  } else if (sub == 2) {
    // Deep Brachial Collector + Dorsal Hand Lymphatic Arch
    const V3 cf_mid = p_el + fore_ant * (0.016f * h_sc);
    const V3 br_mid = lerp3(p_el, p_sh, 0.50f) - arm_lat * (0.016f * h_sc) + arm_ant * (0.006f * h_sc);
    out_acc.append_beaded_vessel(
        {{palm_arch, 0.00066f * r_sc, j_hand, j_hand, 1.0f},
         {wr_mid,    0.00074f * r_sc, j_hand, j_fore, 0.55f},
         {lerp3(wr_mid, cf_mid, 0.50f) + fore_ant * (0.008f * h_sc), 0.00080f * r_sc, j_fore, j_fore, 1.0f},
         {cf_mid,    0.00086f * r_sc, j_fore, j_arm,  0.50f},
         {br_mid,    0.00092f * r_sc, j_arm,  j_arm,  1.0f},
         {ax_lat2,   0.00102f * r_sc, j_sh,   j_arm,  0.60f}},
        28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.015f, bh_ptr, true, out_pushes);
    ++out_vessels;

    out_acc.append_beaded_vessel(
        {{bb_hm1 ? (bb_hm1->ctr - h_palm * (0.008f * h_sc)) : (dors_arch + fore_lat * (0.022f * h_sc)),
          0.00064f * r_sc, j_hand, j_hand, 1.0f},
         {dors_arch, 0.00068f * r_sc, j_hand, j_hand, 1.0f},
         {bb_hm5 ? (bb_hm5->ctr - h_palm * (0.008f * h_sc)) : (dors_arch - fore_lat * (0.022f * h_sc)),
          0.00064f * r_sc, j_hand, j_hand, 1.0f},
         {wr_uln - h_palm * (0.004f * h_sc), 0.00074f * r_sc, j_hand, j_fore, 0.60f}},
        16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, out_pushes);
    ++out_vessels;
  } else {
    // 5 Hand Digital Web Collectors
    for (int d = 1; d <= 5; ++d) {
      const PartBBox* bm = ctx.get_bb("HandMeta" + std::to_string(d) + suf);
      const PartBBox* bp = ctx.get_bb("HandProxP" + std::to_string(d) + suf);
      const PartBBox* bd = ctx.get_bb("HandDistP" + std::to_string(d) + suf);
      const V3 p0 = (d <= 2) ? dors_arch : palm_arch;
      const V3 pm_pt = bm ? (bm->ctr - h_palm * (0.006f * h_sc)) : lerp3(p0, p0 + h_dist * (0.040f * h_sc), 0.4f);
      const V3 pp_pt = bp ? (bp->ctr - h_palm * (0.005f * h_sc)) : (pm_pt + h_dist * (0.032f * h_sc));
      const V3 pd_pt = bd ? (bd->ctr - h_palm * (0.004f * h_sc)) : (pp_pt + h_dist * (0.026f * h_sc));
      out_acc.append_beaded_vessel(
          {{p0,    0.00062f * r_sc, j_hand, j_hand, 1.0f},
           {pm_pt, 0.00058f * r_sc, j_hand, j_hand, 1.0f},
           {pp_pt, 0.00054f * r_sc, j_hand, j_hand, 1.0f},
           {pd_pt, 0.00050f * r_sc, j_hand, j_hand, 1.0f}},
          12, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }
  }
}

void run_lower_limb_task_group(
    const LymphBuildCtx& ctx,
    int si,
    int sub,
    LymphMeshAccum& out_acc,
    size_t& out_nodes,
    size_t& out_vessels,
    size_t& out_pushes) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float td_r = ctx.td_r;
  const BoneSpatialHash* bh_ptr = ctx.bh_ptr;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const char* suf = (si == 0) ? "_L" : "_R";
  const V3 ei_target = ctx.ext_iliac_anchor[static_cast<size_t>(si)];

  const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
  const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
  const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

  const V3 p_hp{ctx.rig.joints[j_thg].pivot[0], ctx.rig.joints[j_thg].pivot[1], ctx.rig.joints[j_thg].pivot[2]};
  const V3 p_kn{ctx.rig.joints[j_leg].pivot[0], ctx.rig.joints[j_leg].pivot[1], ctx.rig.joints[j_leg].pivot[2]};
  const V3 p_ak{ctx.rig.joints[j_ft].pivot[0],  ctx.rig.joints[j_ft].pivot[1],  ctx.rig.joints[j_ft].pivot[2]};

  const PartBBox* bb_fem = ctx.get_bb(std::string("Femur") + suf);
  const PartBBox* bb_tib = ctx.get_bb(std::string("Tibia") + suf);
  const PartBBox* bb_fm1 = ctx.get_bb(std::string("FootMeta1") + suf);
  const PartBBox* bb_fm3 = ctx.get_bb(std::string("FootMeta3") + suf);
  const PartBBox* bb_fm5 = ctx.get_bb(std::string("FootMeta5") + suf);

  const V3 fem_tri = bb_fem
                         ? V3{bb_fem->ctr.x - s * 0.016f * h_sc,
                              bb_fem->bmax.y - 0.032f * h_sc,
                              bb_fem->bmax.z + 0.022f * h_sc}
                         : (p_hp + V3{-s * 0.014f * h_sc, -0.028f * h_sc, 0.042f * h_sc});

  const V3 ing_slat = fem_tri + V3{ s * 0.028f * h_sc,  0.014f * h_sc,  0.008f * h_sc};
  const V3 ing_smed = fem_tri + V3{-s * 0.024f * h_sc,  0.006f * h_sc,  0.012f * h_sc};
  const V3 ing_cen  = fem_tri + V3{ 0.000f,            -0.004f * h_sc,  0.014f * h_sc};
  const V3 ing_ilat = fem_tri + V3{ s * 0.012f * h_sc, -0.034f * h_sc,  0.010f * h_sc};
  const V3 ing_imed = fem_tri + V3{-s * 0.014f * h_sc, -0.056f * h_sc,  0.008f * h_sc};

  const V3 ding_1  = fem_tri + V3{-s * 0.008f * h_sc, -0.024f * h_sc, -0.004f * h_sc};
  const V3 ding_2  = fem_tri + V3{-s * 0.006f * h_sc, -0.004f * h_sc, -0.002f * h_sc};
  const V3 cloquet = lerp3(ding_2, ei_target, 0.52f) + V3{0.0f, 0.0f, 0.008f * h_sc};

  const V3 pop_c  = p_kn + V3{0.0f, 0.008f * h_sc, -0.044f * h_sc};
  const V3 pop_n1 = pop_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.002f * h_sc};
  const V3 pop_n2 = pop_c + V3{ s * 0.007f * h_sc, -0.004f * h_sc, -0.003f * h_sc};
  const V3 pop_n3 = pop_c + V3{-s * 0.006f * h_sc,  0.014f * h_sc, -0.002f * h_sc};
  const V3 pop_n4 = pop_c + V3{ s * 0.005f * h_sc,  0.028f * h_sc,  0.002f * h_sc};

  if (sub == 0) {
    // Daseler 5-Zone Superficial Inguinal + Deep Inguinal + Cloquet + Popliteal + Deep Femoral
    auto emit_chain = [&](const std::vector<V3>& pts, const V3& hdir,
                          float rl, float rw, float rt, float dr,
                          uint8_t ja, uint8_t jb, float wa, const V3& target) {
      emit_node_chain_local(ctx, out_acc, out_nodes, out_vessels, out_pushes,
                            pts, hdir, rl, rw, rt, dr, ja, jb, wa, target);
    };
    emit_chain({ing_imed, ing_cen, ding_2, cloquet},
               V3{-s * 0.3f, 0.2f, -0.9f}, 0.0076f, 0.0050f, 0.0038f,
               td_r * 0.72f, ctx.j_pe, j_thg, 0.65f, ei_target);
    emit_chain({ing_slat}, V3{-s, 0.0f, -0.8f},
               0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, ctx.j_pe, j_thg, 0.75f, ing_cen);
    emit_chain({ing_smed}, V3{ s, 0.0f, -0.8f},
               0.0068f, 0.0046f, 0.0034f, td_r * 0.58f, ctx.j_pe, j_thg, 0.75f, ing_cen);
    emit_chain({ing_ilat, ding_1}, V3{-s * 0.4f, 0.0f, -0.8f},
               0.0066f, 0.0044f, 0.0034f, td_r * 0.60f, j_thg, ctx.j_pe, 0.60f, ding_2);

    const V3 hunter_mid = lerp3(p_kn, p_hp, 0.48f) + V3{-s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
    emit_chain({pop_n1, pop_n2, pop_n3, pop_n4}, {0.0f, 0.0f, 1.0f},
               0.0058f, 0.0040f, 0.0031f, td_r * 0.62f, j_leg, j_thg, 0.55f, hunter_mid);
    out_acc.append_beaded_vessel(
        {{hunter_mid, td_r * 0.64f, j_thg, j_leg, 0.72f},
         {lerp3(hunter_mid, ding_1, 0.55f) + V3{-s * 0.008f * h_sc, 0.0f, 0.012f * h_sc}, td_r * 0.68f, j_thg, j_thg, 1.0f},
         {ding_1,     td_r * 0.72f, j_thg, ctx.j_pe, 0.65f}},
        18, 7, BoneMaterialKind::LymphaticVessel, 0.16f, 0.016f, bh_ptr, true, out_pushes);
    ++out_vessels;
    return;
  }

  const V3 med_mal = p_ak + V3{-s * 0.024f * h_sc, 0.006f * h_sc,  0.014f * h_sc};
  const V3 lat_mal = p_ak + V3{ s * 0.022f * h_sc, 0.002f * h_sc, -0.014f * h_sc};
  const V3 foot_m1 = bb_fm1 ? (bb_fm1->ctr + V3{0.0f, 0.010f * h_sc, 0.012f * h_sc})
                            : (p_ak + V3{-s * 0.022f * h_sc, -0.056f * h_sc, 0.118f * h_sc});
  const V3 foot_m3 = bb_fm3 ? (bb_fm3->ctr + V3{0.0f, 0.011f * h_sc, 0.010f * h_sc})
                            : (p_ak + V3{ 0.000f,            -0.054f * h_sc, 0.115f * h_sc});
  const V3 foot_m5 = bb_fm5 ? (bb_fm5->ctr + V3{0.0f, 0.010f * h_sc, 0.008f * h_sc})
                            : (p_ak + V3{ s * 0.028f * h_sc, -0.056f * h_sc, 0.100f * h_sc});

  if (sub == 1) {
    // Suami Anteromedial (Great Saphenous) Superficial Bundle x3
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
      out_acc.append_beaded_vessel(
          {{start_f,                             0.00068f * r_sc, j_ft,  j_ft,     1.0f},
           {med_mal + V3{0.0f, 0.0f, bo * 0.5f}, 0.00078f * r_sc, j_ft,  j_leg,    0.55f},
           {calf_m,                              0.00084f * r_sc, j_leg, j_leg,    1.0f},
           {kn_med,                              0.00090f * r_sc, j_leg, j_thg,    0.50f},
           {th_med,                              0.00096f * r_sc, j_thg, j_thg,    1.0f},
           {ing_imed,                            0.00106f * r_sc, j_thg, ctx.j_pe, 0.55f}},
          56, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.018f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }
  } else if (sub == 2) {
    // Suami Posterolateral (Small Saphenous) Bundle x2 + Deep Anterior/Posterior Tibial Collector
    const float calf_mid_x = 0.5f * (p_ak.x + p_kn.x);
    for (int bi = 0; bi < 2; ++bi) {
      const float bo = (bi == 0 ? -0.0035f : 0.0035f) * h_sc;
      const V3 achil_p{lerp3(lat_mal, V3{calf_mid_x, p_ak.y, p_ak.z}, 0.55f).x + bo,
                       p_ak.y + 0.048f * h_sc, p_ak.z - 0.024f * h_sc};
      const V3 calf_p1{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.42f).y, p_ak.z - 0.028f * h_sc};
      const V3 calf_p2{calf_mid_x + bo, lerp3(p_ak, pop_n1, 0.76f).y, p_kn.z - 0.042f * h_sc};
      out_acc.append_beaded_vessel(
          {{foot_m5, 0.00066f * r_sc, j_ft,  j_ft,  1.0f},
           {lat_mal, 0.00076f * r_sc, j_ft,  j_leg, 0.55f},
           {achil_p, 0.00080f * r_sc, j_leg, j_leg, 1.0f},
           {calf_p1, 0.00084f * r_sc, j_leg, j_leg, 1.0f},
           {calf_p2, 0.00090f * r_sc, j_leg, j_leg, 1.0f},
           {pop_n1,  0.00098f * r_sc, j_leg, j_thg, 0.72f}},
          40, 6, BoneMaterialKind::LymphaticVessel, 0.21f, 0.016f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }

    const V3 ant_shin = lerp3(p_ak, p_kn, 0.50f) + V3{s * 0.012f * h_sc, 0.0f, 0.020f * h_sc};
    const V3 pop_in   = p_kn + V3{s * 0.010f * h_sc, -0.036f * h_sc, -0.022f * h_sc};
    out_acc.append_beaded_vessel(
        {{foot_m3,                                        0.00066f * r_sc, j_ft,  j_ft,  1.0f},
         {p_ak + V3{0.0f, 0.012f * h_sc, 0.024f * h_sc}, 0.00074f * r_sc, j_ft,  j_leg, 0.55f},
         {ant_shin,                                       0.00080f * r_sc, j_leg, j_leg, 1.0f},
         {pop_in,                                         0.00086f * r_sc, j_leg, j_leg, 1.0f},
         {pop_n2,                                         0.00092f * r_sc, j_leg, j_thg, 0.72f}},
        28, 6, BoneMaterialKind::LymphaticVessel, 0.15f, 0.016f, bh_ptr, true, out_pushes);
    ++out_vessels;
  } else {
    // Dorsal Pedal Lymphatic Arch + 5 Pedal Digital Web Collectors
    out_acc.append_beaded_vessel(
        {{foot_m1, 0.00066f * r_sc, j_ft, j_ft, 1.0f},
         {foot_m3, 0.00070f * r_sc, j_ft, j_ft, 1.0f},
         {foot_m5, 0.00066f * r_sc, j_ft, j_ft, 1.0f}},
        14, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.009f, bh_ptr, true, out_pushes);
    ++out_vessels;

    for (int d = 1; d <= 5; ++d) {
      const PartBBox* bm = ctx.get_bb("FootMeta" + std::to_string(d) + suf);
      const PartBBox* bp = ctx.get_bb("FootProxP" + std::to_string(d) + suf);
      const V3 base_f = (d <= 2) ? foot_m1 : ((d == 3) ? foot_m3 : foot_m5);
      const V3 pm_pt = bm ? (bm->ctr + V3{0.0f, 0.009f * h_sc, 0.006f * h_sc}) : base_f;
      const V3 pp_pt = bp ? (bp->ctr + V3{0.0f, 0.008f * h_sc, 0.008f * h_sc}) : (pm_pt + V3{0.0f, -0.004f * h_sc, 0.036f * h_sc});
      out_acc.append_beaded_vessel(
          {{base_f, 0.00062f * r_sc, j_ft, j_ft, 1.0f},
           {pm_pt,  0.00058f * r_sc, j_ft, j_ft, 1.0f},
           {pp_pt,  0.00052f * r_sc, j_ft, j_ft, 1.0f}},
          10, 5, BoneMaterialKind::LymphaticVessel, 0.12f, 0.008f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }
  }
}

// Exact AABB-pruned minimum distance over the canonical `min_dist_between_parts_mm` sample grid (sa/sb = n/2400).
// Mathematically identical to brute-force pair scan down to IEEE-754 bit parity, deterministic 1T == 8T.
float exact_min_dist_lymph_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2400u);
  const size_t sb = std::max<size_t>(1u, nb / 2400u);
  const size_t n_a = (na + sa - 1u) / sa;
  const size_t n_b = (nb + sb - 1u) / sb;

  std::vector<V3> b_pts(n_b);
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  for (size_t k = 0, j = 0; j < nb; ++k, j += sb) {
    const V3 p{b.positions[j * 3u], b.positions[j * 3u + 1u], b.positions[j * 3u + 2u]};
    b_pts[k] = p;
    bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
    bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
    bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
  }

  const V3 bctr = (bmin + bmax) * 0.5f;
  size_t seed_ka = 0u;
  float seed_c2 = 1e30f;
  for (size_t ka = 0; ka < n_a; ++ka) {
    const size_t i = ka * sa;
    const float dx = a.positions[i * 3u] - bctr.x;
    const float dy = a.positions[i * 3u + 1u] - bctr.y;
    const float dz = a.positions[i * 3u + 2u] - bctr.z;
    const float c2 = dx * dx + dy * dy + dz * dz;
    if (c2 < seed_c2) {
      seed_c2 = c2;
      seed_ka = ka;
    }
  }
  float best2 = 1e9f;
  {
    const size_t i = seed_ka * sa;
    const float ax = a.positions[i * 3u];
    const float ay = a.positions[i * 3u + 1u];
    const float az = a.positions[i * 3u + 2u];
    for (size_t kb = 0; kb < n_b; ++kb) {
      const float dx = ax - b_pts[kb].x;
      const float dy = ay - b_pts[kb].y;
      const float dz = az - b_pts[kb].z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }

  for (size_t ka = 0; ka < n_a; ++ka) {
    const size_t i = ka * sa;
    const float ax = a.positions[i * 3u];
    const float ay = a.positions[i * 3u + 1u];
    const float az = a.positions[i * 3u + 2u];
    const float cx = (ax < bmin.x) ? (bmin.x - ax) : ((ax > bmax.x) ? (ax - bmax.x) : 0.0f);
    const float cy = (ay < bmin.y) ? (bmin.y - ay) : ((ay > bmax.y) ? (ay - bmax.y) : 0.0f);
    const float cz = (az < bmin.z) ? (bmin.z - az) : ((az > bmax.z) ? (az - bmax.z) : 0.0f);
    if (cx * cx + cy * cy + cz * cz > best2 + 1e-7f) continue;
    for (size_t kb = 0; kb < n_b; ++kb) {
      const float dx = ax - b_pts[kb].x;
      const float dy = ay - b_pts[kb].y;
      const float dz = az - b_pts[kb].z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return std::sqrt(best2) * 1000.0f;
}

float exact_min_dist_point_set_to_part_mm(const ProceduralBoneMesh& td, const std::vector<V3>& pts) {
  if (pts.empty()) return 999.0f;
  const size_t na = td.positions.size() / 3u;
  if (na == 0u) return 999.0f;

  V3 tmin{1e9f, 1e9f, 1e9f};
  V3 tmax{-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i < na; ++i) {
    const float x = td.positions[i * 3u];
    const float y = td.positions[i * 3u + 1u];
    const float z = td.positions[i * 3u + 2u];
    tmin.x = std::min(tmin.x, x); tmax.x = std::max(tmax.x, x);
    tmin.y = std::min(tmin.y, y); tmax.y = std::max(tmax.y, y);
    tmin.z = std::min(tmin.z, z); tmax.z = std::max(tmax.z, z);
  }

  float best2 = 1e9f;
  for (const V3& p : pts) {
    const float cx = (p.x < tmin.x) ? (tmin.x - p.x) : ((p.x > tmax.x) ? (p.x - tmax.x) : 0.0f);
    const float cy = (p.y < tmin.y) ? (tmin.y - p.y) : ((p.y > tmax.y) ? (p.y - tmax.y) : 0.0f);
    const float cz = (p.z < tmin.z) ? (tmin.z - p.z) : ((p.z > tmax.z) ? (p.z - tmax.z) : 0.0f);
    if (cx * cx + cy * cy + cz * cz > best2 + 1e-7f) continue;
    for (size_t i = 0; i < na; ++i) {
      const float dx = td.positions[i * 3u] - p.x;
      const float dy = td.positions[i * 3u + 1u] - p.y;
      const float dz = td.positions[i * 3u + 2u] - p.z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return (best2 < 1e8f) ? (std::sqrt(best2) * 1000.0f) : 999.0f;
}

struct UnifiedLymphTask {
  int layer_kind = 0;  // 0=td, 1=hn, 2=med, 3=abd, 4=ul, 5=ll
  int si = 0;
  int sub = 0;
};

void dispatch_and_merge_lymph_tasks(LymphBuildCtx& ctx, const std::vector<UnifiedLymphTask>& tasks) {
  if (tasks.empty()) return;
  struct Slot {
    LymphMeshAccum acc{};
    size_t nodes = 0u;
    size_t malt = 0u;
    size_t vessels = 0u;
    size_t pushes = 0u;
    bool bridged_lungs = false;
    bool bridged_spleen_liver = false;
    bool bridged_kidneys_pelvis = false;
  };
  std::vector<Slot> slots(tasks.size());
  bs::parallel_for(0u, tasks.size(), [&](size_t t) {
    const UnifiedLymphTask& ut = tasks[t];
    Slot& sl = slots[t];
    if (ut.layer_kind < 4) {
      run_axial_lymph_task_group(ctx, ut.layer_kind, ut.si, ut.sub, sl.acc,
                                 sl.nodes, sl.malt, sl.vessels, sl.pushes,
                                 sl.bridged_lungs, sl.bridged_spleen_liver, sl.bridged_kidneys_pelvis);
    } else if (ut.layer_kind == 4) {
      run_upper_limb_task_group(ctx, ut.si, ut.sub, sl.acc, sl.nodes, sl.vessels, sl.pushes);
    } else {
      run_lower_limb_task_group(ctx, ut.si, ut.sub, sl.acc, sl.nodes, sl.vessels, sl.pushes);
    }
  }, 1u);

  std::array<std::vector<const LymphMeshAccum*>, 6> layer_srcs{};
  for (size_t t = 0; t < tasks.size(); ++t) {
    const UnifiedLymphTask& ut = tasks[t];
    const Slot& sl = slots[t];
    layer_srcs[static_cast<size_t>(ut.layer_kind)].push_back(&sl.acc);
    ctx.res.lymph_nodes_built += sl.nodes;
    ctx.res.malt_structures_built += sl.malt;
    ctx.res.collecting_vessels_built += sl.vessels;
    ctx.res.bone_clearance_pushes += sl.pushes;
    if (sl.bridged_lungs) ctx.res.bridged_live_lungs_hilum = true;
    if (sl.bridged_spleen_liver) ctx.res.bridged_live_spleen_liver = true;
    if (sl.bridged_kidneys_pelvis) ctx.res.bridged_live_kidneys_pelvis = true;
  }
  merge_lymph_accums(ctx.acc_td,  layer_srcs[0]);
  merge_lymph_accums(ctx.acc_hn,  layer_srcs[1]);
  merge_lymph_accums(ctx.acc_med, layer_srcs[2]);
  merge_lymph_accums(ctx.acc_abd, layer_srcs[3]);
  merge_lymph_accums(ctx.acc_ul,  layer_srcs[4]);
  merge_lymph_accums(ctx.acc_ll,  layer_srcs[5]);
}

}  // namespace

void LymphBuildCtx::emit_node_chain(
    LymphMeshAccum& acc, const std::vector<V3>& pts, const V3& hilum_dir,
    float r_len, float r_wid, float r_thk, float duct_r,
    uint8_t ja, uint8_t jb, float wa, const V3& drain_target,
    BoneMaterialKind duct_mat, bool enforce_clear) {
  emit_node_chain_local(*this, acc, res.lymph_nodes_built, res.collecting_vessels_built,
                        res.bone_clearance_pushes, pts, hilum_dir, r_len, r_wid, r_thk,
                        duct_r, ja, jb, wa, drain_target, duct_mat, enforce_clear);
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
  std::array<V3, 2> va_init{va_left, va_right};
  std::array<bool, 2> bridged_pv{false, false};
  std::array<V3, 2> sc_init{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
    sc_init[static_cast<size_t>(si)] = {
        s * 0.078f * h_sc,
        bb_clav ? (bb_clav->bmin.y - 0.008f * h_sc) : (stern_top.y + 0.008f * h_sc),
        bb_clav ? (bb_clav->ctr.z - 0.012f * h_sc) : (stern_top.z - 0.026f * h_sc)};
  }

  const bool has_live_veins = get_bb("Organ_LymphVenousConfluence") || get_bb("Vascular_Veins");
  auto eval_piro_subclav = [&](size_t qi) {
    if (qi < 2u) {
      const size_t si = qi;
      const float s = (si == 0u) ? 1.0f : -1.0f;
      V3 va = va_init[si];
      float cz = 0.0f;
      if (part_min_z_near_x(skel, pm, (si == 0u) ? "Clavicula_L" : "Clavicula_R", va.x, 0.022f * h_sc, cz)) {
        va.z = std::min(va.z, cz - 0.010f * h_sc);
      }
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", va, 0.045f * h_sc, sn)) {
        va = sn;
        bridged_pv[si] = true;
      } else if (snap_to_part_vertex(skel, pm, "Vascular_Veins", va, 0.040f * h_sc, sn)) {
        va = sn;
        bridged_pv[si] = true;
      }
      if (s * va.x < 0.014f * h_sc) va.x = s * 0.026f * h_sc;
      va_init[si] = va;
    } else {
      const size_t si = qi - 2u;
      V3 h = sc_init[si];
      float cz = 0.0f;
      if (part_min_z_near_x(skel, pm, (si == 0u) ? "Clavicula_L" : "Clavicula_R", h.x, 0.024f * h_sc, cz)) {
        h.z = std::min(h.z, cz - 0.0085f * h_sc);
      }
      sc_init[si] = h;
    }
  };
  if (has_live_veins && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, 4u, eval_piro_subclav, 1u);
  } else {
    for (size_t qi = 0; qi < 4u; ++qi) eval_piro_subclav(qi);
  }
  va_left = va_init[0];
  va_right = va_init[1];
  if (bridged_pv[0] || bridged_pv[1]) res.bridged_live_pirogoff_veins = true;
  subclav_hub = sc_init;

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
  std::vector<UnifiedLymphTask> tasks;
  tasks.reserve(16u);
  if (do_ul) {
    for (int si = 0; si < 2; ++si) {
      for (int sub = 0; sub < 4; ++sub) tasks.push_back({4, si, sub});
    }
  }
  if (do_ll) {
    for (int si = 0; si < 2; ++si) {
      for (int sub = 0; sub < 4; ++sub) tasks.push_back({5, si, sub});
    }
  }
  dispatch_and_merge_lymph_tasks(*this, tasks);
}

void LymphBuildCtx::finalize_layers() {
  std::array<LymphMeshAccum*, 6> layers{&acc_hn, &acc_td, &acc_med, &acc_abd, &acc_ul, &acc_ll};

  // Single-barrier parallel cortical bone clearance across all 6 layers with exact per-vertex early exit.
  if (opt.enforce_bone_clearance && bh_ptr) {
    struct LayerSpan {
      LymphMeshAccum* acc = nullptr;
      size_t nv = 0u;
      size_t prefix_start = 0u;
    };
    std::array<LayerSpan, 6> spans{};
    size_t n_spans = 0u;
    size_t total_verts = 0u;
    for (auto* acc : layers) {
      if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
      const size_t nv = acc->mesh.positions.size() / 3u;
      spans[n_spans++] = {acc, nv, total_verts};
      total_verts += nv;
    }

    if (total_verts > 0u) {
      constexpr size_t kBlocks = 64u;
      const size_t n_blocks = std::min<size_t>(kBlocks, std::max<size_t>(1u, (total_verts + 127u) / 128u));
      std::array<size_t, kBlocks> blk_pushes{};
      blk_pushes.fill(0u);
      const size_t chunk = (total_verts + n_blocks - 1u) / n_blocks;
      const uint8_t malt_u8 = static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt);

      bs::parallel_for(0u, n_blocks, [&](size_t bi) {
        const size_t g0 = bi * chunk;
        const size_t g1 = std::min(total_verts, g0 + chunk);
        size_t local_pushes = 0u;
        size_t sp_i = 0u;
        while (sp_i + 1u < n_spans && spans[sp_i].prefix_start + spans[sp_i].nv <= g0) {
          ++sp_i;
        }
        size_t g = g0;
        while (g < g1 && sp_i < n_spans) {
          const LayerSpan& sp = spans[sp_i];
          const size_t sp_end = sp.prefix_start + sp.nv;
          const size_t seg_end = std::min(g1, sp_end);
          auto& mesh = sp.acc->mesh;
          const size_t mat_sz = mesh.vertex_material.size();
          for (size_t gi = g; gi < seg_end; ++gi) {
            const size_t i = gi - sp.prefix_start;
            if (i < mat_sz && mesh.vertex_material[i] == malt_u8) continue;
            V3 p{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
            bool moved = false;
            for (int pass = 0; pass < 6; ++pass) {
              if (bh_ptr->push_outside_bones(p, 0.0024f)) {
                ++local_pushes;
                moved = true;
              } else {
                break;
              }
            }
            if (moved) {
              mesh.positions[i * 3u + 0u] = p.x;
              mesh.positions[i * 3u + 1u] = p.y;
              mesh.positions[i * 3u + 2u] = p.z;
            }
          }
          g = seg_end;
          if (g >= sp_end) ++sp_i;
        }
        blk_pushes[bi] = local_pushes;
      }, 1u);

      for (size_t bi = 0; bi < n_blocks; ++bi) {
        res.bone_clearance_pushes += blk_pushes[bi];
      }
    }
  }

  for (auto* acc : layers) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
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

  // Unified single-barrier parallel dispatch across all 6 axial & limb lymphatic layers (1T == 8T bit-exact).
  std::vector<UnifiedLymphTask> tasks;
  tasks.reserve(48u);
  if (ctx.do_td) {
    tasks.push_back({0, 0, 0});
    tasks.push_back({0, 0, 1});
    tasks.push_back({0, 0, 2});
  }
  if (ctx.do_hn) {
    tasks.push_back({1, 0, 0});
    for (int si = 0; si < 2; ++si) {
      for (int sub = 1; sub <= 4; ++sub) tasks.push_back({1, si, sub});
    }
  }
  if (ctx.do_med) {
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 0});
    tasks.push_back({2, 0, 1});
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 2});
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 3});
  }
  if (ctx.do_abd) {
    tasks.push_back({3, 0, 0});
    tasks.push_back({3, 0, 1});
    tasks.push_back({3, 0, 2});
    tasks.push_back({3, 0, 3});
    for (int si = 0; si < 2; ++si) tasks.push_back({3, si, 4});
    tasks.push_back({3, 0, 5});
    for (int si = 0; si < 2; ++si) tasks.push_back({3, si, 6});
    tasks.push_back({3, 0, 7});
  }
  if (ctx.do_ul) {
    for (int si = 0; si < 2; ++si) {
      for (int sub = 0; sub < 4; ++sub) tasks.push_back({4, si, sub});
    }
  }
  if (ctx.do_ll) {
    for (int si = 0; si < 2; ++si) {
      for (int sub = 0; sub < 4; ++sub) tasks.push_back({5, si, sub});
    }
  }
  dispatch_and_merge_lymph_tasks(ctx, tasks);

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

  // 1. Thoracic Duct & Cisterna Chyli vertical spans + Pirogoff candidate filtering
  std::vector<V3> piro_l_pts;
  std::vector<V3> piro_r_pts;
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

    const auto* veins = find_part("Organ_LymphVenousConfluence");
    if (!veins) veins = find_part("Vascular_Veins");
    if (veins && !veins->positions.empty()) {
      const auto it_st = pm.find("Sternum");
      const float y_ref = (it_st != pm.end() && it_st->second.ok) ? (it_st->second.bmax.y + 0.014f) : 0.42f;
      const size_t nvv = veins->positions.size() / 3u;
      const size_t vstep = std::max<size_t>(1u, nvv / 3000u);
      for (size_t i = 0; i < nvv; i += vstep) {
        const V3 vp{veins->positions[i * 3u], veins->positions[i * 3u + 1u], veins->positions[i * 3u + 2u]};
        if (std::fabs(vp.y - y_ref) > 0.055f) continue;
        if (vp.x > 0.012f && vp.x < 0.055f) {
          piro_l_pts.push_back(vp);
        } else if (vp.x < -0.012f && vp.x > -0.055f) {
          piro_r_pts.push_back(vp);
        }
      }
    }
  }

  // 2 & 3. Pirogoff venous angle gaps, extremity collector reach & live Phase 4 organ hilum bridges in parallel
  const ProceduralBoneMesh* hand_ref = ul ? (find_part("HandDistP3_L") ? find_part("HandDistP3_L") : find_part("HandMeta3_L")) : nullptr;
  const ProceduralBoneMesh* foot_ref = ll ? (find_part("FootProxP1_L") ? find_part("FootProxP1_L") : find_part("FootMeta1_L")) : nullptr;
  const ProceduralBoneMesh* lung_ref = med ? find_part("Organ_LungLeftLobes") : nullptr;
  const ProceduralBoneMesh* spl_ref  = abd ? find_part("Organ_Spleen") : nullptr;
  const ProceduralBoneMesh* kid_ref  = abd ? find_part("Organ_Kidneys") : nullptr;
  const ProceduralBoneMesh* bld_ref  = abd ? find_part("Organ_UretersBladder") : nullptr;

  struct GapJob {
    size_t slot = 0u;
    bool is_point_set = false;
    const ProceduralBoneMesh* a = nullptr;
    const ProceduralBoneMesh* b = nullptr;
    const std::vector<V3>* pts = nullptr;
  };
  std::vector<GapJob> gjobs;
  gjobs.reserve(8u);
  if (td && !piro_l_pts.empty()) gjobs.push_back({0u, true,  td,  nullptr,  &piro_l_pts});
  if (td && !piro_r_pts.empty()) gjobs.push_back({1u, true,  td,  nullptr,  &piro_r_pts});
  if (ul && hand_ref)            gjobs.push_back({2u, false, ul,  hand_ref, nullptr});
  if (ll && foot_ref)            gjobs.push_back({3u, false, ll,  foot_ref, nullptr});
  if (med && lung_ref)           gjobs.push_back({4u, false, med, lung_ref, nullptr});
  if (abd && spl_ref)            gjobs.push_back({5u, false, abd, spl_ref,  nullptr});
  if (abd && kid_ref)            gjobs.push_back({6u, false, abd, kid_ref,  nullptr});
  if (abd && bld_ref)            gjobs.push_back({7u, false, abd, bld_ref,  nullptr});

  std::array<float, 8> gap_vals{999.0f, 999.0f, 999.0f, 999.0f, 999.0f, 999.0f, 999.0f, 999.0f};
  auto run_gap = [&](size_t gi) {
    const GapJob& gj = gjobs[gi];
    gap_vals[gj.slot] = gj.is_point_set
                            ? exact_min_dist_point_set_to_part_mm(*gj.a, *gj.pts)
                            : exact_min_dist_lymph_mm(*gj.a, *gj.b);
  };
  if (gjobs.size() >= 2u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, gjobs.size(), run_gap, 1u);
  } else {
    for (size_t gi = 0; gi < gjobs.size(); ++gi) run_gap(gi);
  }

  rep.left_pirogoff_gap_mm        = gap_vals[0];
  rep.right_pirogoff_gap_mm       = gap_vals[1];
  rep.hand_collector_reach_gap_mm = gap_vals[2];
  rep.foot_collector_reach_gap_mm = gap_vals[3];
  rep.lung_hilum_gap_mm           = gap_vals[4];
  rep.spleen_hilum_gap_mm         = gap_vals[5];
  rep.kidney_hilum_gap_mm         = gap_vals[6];
  rep.bladder_pelvic_gap_mm       = gap_vals[7];

  // 4. Whole-body cortical bone clearance check across all Lymph_* layers in a single parallel dispatch.
  BoneSpatialHash bh;
  bh.build(skel);
  struct AuditSpan {
    const ProceduralBoneMesh* pt = nullptr;
    size_t stride = 1u;
    size_t n_samp = 0u;
    size_t prefix_start = 0u;
  };
  std::vector<AuditSpan> spans;
  spans.reserve(8u);
  size_t total_samp = 0u;
  for (const auto& pt : skel.parts) {
    if (!is_lymph_part_name(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t stride = std::max<size_t>(1u, nv / 2400u);
    const size_t ns = (nv + stride - 1u) / stride;
    spans.push_back({&pt, stride, ns, total_samp});
    total_samp += ns;
  }

  if (total_samp > 0u) {
    constexpr size_t kBlocks = 64u;
    const size_t n_blocks = std::min<size_t>(kBlocks, std::max<size_t>(1u, (total_samp + 63u) / 64u));
    std::array<size_t, kBlocks> blk_pen{};
    blk_pen.fill(0u);
    const size_t chunk = (total_samp + n_blocks - 1u) / n_blocks;
    const uint8_t malt_u8 = static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt);

    bs::parallel_for(0u, n_blocks, [&](size_t bi) {
      const size_t s0 = bi * chunk;
      const size_t s1 = std::min(total_samp, s0 + chunk);
      size_t loc_pen = 0u;
      size_t sp_i = 0u;
      while (sp_i + 1u < spans.size() && spans[sp_i].prefix_start + spans[sp_i].n_samp <= s0) {
        ++sp_i;
      }
      size_t s = s0;
      while (s < s1 && sp_i < spans.size()) {
        const AuditSpan& sp = spans[sp_i];
        const size_t sp_end = sp.prefix_start + sp.n_samp;
        const size_t seg_end = std::min(s1, sp_end);
        const auto& pt = *sp.pt;
        const size_t mat_sz = pt.vertex_material.size();
        for (size_t si = s; si < seg_end; ++si) {
          const size_t i = (si - sp.prefix_start) * sp.stride;
          if (i < mat_sz && pt.vertex_material[i] == malt_u8) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          BoneSpatialHash::Sample ns{};
          float d = 0.0f;
          if (bh.nearest(p, 0.0020f, ns, d)) {
            if (dot3(p - ns.p, ns.n) < -0.0012f) {
              ++loc_pen;
            }
          }
        }
        s = seg_end;
        if (s >= sp_end) ++sp_i;
      }
      blk_pen[bi] = loc_pen;
    }, 1u);

    for (size_t bi = 0; bi < n_blocks; ++bi) {
      rep.bone_penetration_verts += blk_pen[bi];
    }
  }

  rep.valid = (rep.lymph_layer_count >= 1u && rep.thoracic_duct_span_mm >= 300.0f);
  return rep;
}

}  // namespace bs::anatomy
