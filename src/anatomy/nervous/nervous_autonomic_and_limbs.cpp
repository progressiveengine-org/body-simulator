// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

#include "core/parallel_for.h"

namespace bs::anatomy {

namespace nervous_detail {

// Defined in `nervous_cranial_and_brachial.cpp` for unified single-barrier parallel dispatch.
void merge_nerve_accums(NerveMeshAccum& dst, const std::vector<const NerveMeshAccum*>& srcs);
void run_cranial_task_group(
    const NervousBuildCtx& ctx, int si, int group_id,
    NerveMeshAccum& out_cn, NerveMeshAccum& out_gang,
    size_t& out_trunks, size_t& out_ganglia, size_t& out_pushes, bool& out_bridged_heart);
void run_brachial_task_group(
    const NervousBuildCtx& ctx, int si, int group_id,
    NerveMeshAccum& out_brach, NerveMeshAccum& out_gang,
    size_t& out_trunks, size_t& out_ganglia, size_t& out_pushes, bool& out_bridged_diaph);

namespace {

inline V3 preclear_hub(V3 p, float radius_m, const BoneSpatialHash* bh) {
  if (bh) {
    (void)bh->push_outside_bones(p, radius_m + 0.0018f);
  }
  return p;
}

struct SymChainCoords {
  V3 gang_impar{};
  V3 scg{}, mcg{}, stg{};
  std::array<V3, 11> t_gp{};  // T2..T12
  std::array<V3, 4>  l_gp{};  // L1..L4
  std::array<V3, 4>  s_gp{};  // S1..S4
};

SymChainCoords compute_sym_chain_coords(const NervousBuildCtx& ctx, int si) {
  SymChainCoords c{};
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float s = (si == 0) ? 1.0f : -1.0f;
  c.gang_impar = ctx.coc_c + V3{0.0f, 0.004f * h_sc, 0.011f * h_sc};
  c.scg = preclear_hub(ctx.vert_ant("C2", lerp3(ctx.c1, ctx.c3, 0.5f)) + V3{s * 0.018f * h_sc, 0.002f * h_sc, 0.002f * h_sc},
                       0.00110f * r_sc, ctx.bh_ptr);
  c.mcg = preclear_hub(ctx.vert_ant("C6", ctx.c6) + V3{s * 0.019f * h_sc, 0.0f, 0.002f * h_sc},
                       0.00110f * r_sc, ctx.bh_ptr);
  c.stg = preclear_hub(ctx.vert_ant("T1", ctx.t1) + V3{s * 0.022f * h_sc, 0.008f * h_sc, 0.002f * h_sc},
                       0.00125f * r_sc, ctx.bh_ptr);
  for (int tn = 2; tn <= 12; ++tn) {
    const V3 tv = ctx.vert_ant(ctx.t_names[static_cast<size_t>(tn - 1)], lerp3(ctx.t1_ant, ctx.t12_ant, static_cast<float>(tn - 1) / 11.0f));
    c.t_gp[static_cast<size_t>(tn - 2)] =
        preclear_hub(tv + V3{s * 0.024f * h_sc, 0.0f, -0.006f * h_sc}, 0.00115f * r_sc, ctx.bh_ptr);
  }
  for (int ln = 1; ln <= 4; ++ln) {
    const V3 lv = ctx.vert_ant(ctx.l_names[static_cast<size_t>(ln - 1)], lerp3(ctx.l1, ctx.l4, static_cast<float>(ln - 1) / 3.0f));
    c.l_gp[static_cast<size_t>(ln - 1)] =
        preclear_hub(lv + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc}, 0.00115f * r_sc, ctx.bh_ptr);
  }
  for (int sn = 0; sn < 4; ++sn) {
    const float fs = static_cast<float>(sn) / 3.0f;
    c.s_gp[static_cast<size_t>(sn)] = lerp3(ctx.sac_c + V3{s * 0.022f * h_sc, 0.032f * h_sc, 0.018f * h_sc},
                                            c.gang_impar + V3{s * 0.008f * h_sc, 0.010f * h_sc, 0.002f * h_sc}, fs);
  }
  return c;
}

void run_thoracic_intercostal_group(
    const NervousBuildCtx& ctx,
    int si,
    int half,
    NerveMeshAccum& out_thor,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_th = ctx.j_th;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const char* suf = (si == 0) ? "_L" : "_R";
  const int rn_begin = (half == 0) ? 1 : 7;
  const int rn_end = (half == 0) ? 6 : 12;

  for (int rn = rn_begin; rn <= rn_end; ++rn) {
    const V3 tv = ctx.vert_canal(ctx.t_names[static_cast<size_t>(rn - 1)], lerp3(ctx.t1, ctx.t12, static_cast<float>(rn - 1) / 11.0f));
    const V3 drg = tv + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
    if (ctx.do_gang) {
      append_ganglion_node(out_gang, drg, V3{s, 0.0f, 0.0f}, 0.0020f * r_sc, 0.0031f * r_sc, 0.0020f * r_sc, j_th, j_th, 1.0f);
      ++out_ganglia;
    }
    if (rn < 3) continue;
    const PartBBox* rb = ctx.get_bb("Rib" + std::to_string(rn) + suf);
    const float fr = static_cast<float>(rn - 3) / 9.0f;
    V3 p_back, p_lat, p_ant;
    if (rb) {
      const float lat_x = (s > 0.0f) ? (rb->bmax.x - 0.005f * h_sc) : (rb->bmin.x + 0.005f * h_sc);
      p_back = {s * 0.036f * h_sc, rb->bmax.y - 0.0144f * h_sc, rb->bmin.z + 0.008f * h_sc};
      p_lat  = {lat_x, rb->ctr.y - 0.0104f * h_sc, rb->ctr.z};
      p_ant  = (rn <= 10)
                   ? V3{s * (0.032f + 0.010f * std::max(0, rn - 6)) * h_sc, rb->bmin.y - 0.0054f * h_sc, rb->bmax.z - 0.006f * h_sc}
                   : V3{lat_x * 0.72f, rb->bmin.y - 0.0054f * h_sc, rb->bmax.z - 0.012f * h_sc};
    } else {
      const float y_fb = lerp3(ctx.t4, ctx.t12, fr).y;
      p_back = {s * 0.036f * h_sc, y_fb - 0.0024f * h_sc, -0.065f * h_sc};
      p_lat  = {s * 0.125f * h_sc, y_fb - 0.0184f * h_sc, 0.0f};
      p_ant  = {s * 0.042f * h_sc, y_fb - 0.0344f * h_sc, 0.072f * h_sc};
    }
    append_nerve_tube(out_thor,
                      {{drg, 0.00105f * r_sc, j_th, j_th, 1.0f},
                       {p_back, 0.00095f * r_sc, j_th, j_th, 1.0f},
                       {p_lat, 0.00088f * r_sc, j_th, j_th, 1.0f},
                       {p_ant, 0.00072f * r_sc, j_th, j_th, 1.0f}},
                      14, 5, true, ctx.bh_ptr, out_pushes, true, true);
    ++out_trunks;
  }
}

void run_autonomic_midline_group(
    const NervousBuildCtx& ctx,
    NerveMeshAccum& out_thor,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes) {
  if (!(ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax)) return;
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu, j_th = ctx.j_th;
  const V3 gang_impar = ctx.coc_c + V3{0.0f, 0.004f * h_sc, 0.011f * h_sc};

  auto emit_gang = [&](const V3& ctr, const V3& axis, float rx, float ry, float rz,
                       uint8_t ja, uint8_t jb, float wa) {
    if (!ctx.do_gang) return;
    append_ganglion_node(out_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++out_ganglia;
  };
  auto emit_thor = [&](const std::vector<NerveCtrl>& c, int rings, int segs,
                       bool bone_clr, bool p0, bool p1) {
    append_nerve_tube(out_thor, c, rings, segs, bone_clr, ctx.bh_ptr, out_pushes, p0, p1);
    ++out_trunks;
  };

  emit_gang(gang_impar,   V3{0.0f, 1.0f, 0.0f},  0.0026f * r_sc, 0.0036f * r_sc, 0.0022f * r_sc, j_pe, j_pe, 1.0f);
  emit_gang(ctx.celiac_l, V3{0.2f, 0.9f, 0.1f},  0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
  emit_gang(ctx.celiac_r, V3{-0.2f, 0.9f, 0.1f}, 0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
  emit_gang(ctx.smg_hub,  V3{0.0f, 1.0f, 0.0f},  0.0046f * r_sc, 0.0054f * r_sc, 0.0032f * r_sc, j_lu, j_lu, 1.0f);
  emit_gang(ctx.img_hub,  V3{0.0f, 1.0f, 0.0f},  0.0038f * r_sc, 0.0046f * r_sc, 0.0028f * r_sc, j_lu, j_pe, 0.6f);
  emit_gang(ctx.shyp_hub, V3{0.0f, 1.0f, 0.0f},  0.0042f * r_sc, 0.0050f * r_sc, 0.0026f * r_sc, j_pe, j_lu, 0.7f);

  emit_thor({{ctx.celiac_l, 0.00105f * r_sc, j_lu, j_lu, 1.0f}, {ctx.celiac_r, 0.00105f * r_sc, j_lu, j_lu, 1.0f}}, 6, 5, false, true, true);
  emit_thor({{ctx.celiac_l, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {ctx.smg_hub, 0.00110f * r_sc, j_lu, j_lu, 1.0f},
             {ctx.img_hub, 0.00100f * r_sc, j_lu, j_pe, 0.6f}, {ctx.shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
  emit_thor({{ctx.celiac_r, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {ctx.smg_hub, 0.00105f * r_sc, j_lu, j_lu, 1.0f},
             {ctx.img_hub + V3{-0.006f * h_sc, 0.0f, 0.002f * h_sc}, 0.00095f * r_sc, j_lu, j_pe, 0.6f},
             {ctx.shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
}

void run_autonomic_side_group(
    const NervousBuildCtx& ctx,
    int si,
    int sub_group,
    NerveMeshAccum& out_thor,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes,
    bool& out_bridged_pelvic) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu, j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;
  const SymChainCoords ch = compute_sym_chain_coords(ctx, si);

  auto emit_gang = [&](const V3& ctr, const V3& axis, float rx, float ry, float rz,
                       uint8_t ja, uint8_t jb, float wa) {
    if (!ctx.do_gang) return;
    append_ganglion_node(out_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++out_ganglia;
  };
  auto emit_thor = [&](const std::vector<NerveCtrl>& c, int rings, int segs,
                       bool bone_clr, bool p0, bool p1) {
    append_nerve_tube(out_thor, c, rings, segs, bone_clr, ctx.bh_ptr, out_pushes, p0, p1);
    ++out_trunks;
  };

  if (sub_group == 0) {
    // Cervical + Paravertebral Sympathetic Ganglia & Rami Communicantes
    emit_gang(ch.scg, V3{0.0f, 1.0f, 0.0f},    0.0026f * r_sc, 0.0078f * r_sc, 0.0024f * r_sc, j_cv, j_cr, 0.7f);
    emit_gang(ch.mcg, V3{0.0f, 1.0f, 0.0f},    0.0024f * r_sc, 0.0040f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
    emit_gang(ch.stg, V3{0.1f * s, 1.0f, 0.0f}, 0.0034f * r_sc, 0.0064f * r_sc, 0.0028f * r_sc, j_th, j_cv, 0.6f);

    if (ctx.opt.view_mode == NervousViewMode::CranialHeadNeck) {
      emit_thor({{ch.scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f},
                 {ch.mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f},
                 {ch.stg, 0.00120f * r_sc, j_th, j_cv, 0.6f}}, 14, 7, true, true, true);
      return;
    }

    for (int tn = 2; tn <= 12; ++tn) {
      const V3& gp = ch.t_gp[static_cast<size_t>(tn - 2)];
      emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0025f * r_sc, 0.0039f * r_sc, 0.0023f * r_sc, j_th, j_th, 1.0f);
      const V3 drg_t = ctx.vert_canal(ctx.t_names[static_cast<size_t>(tn - 1)], lerp3(ctx.t1, ctx.t12, static_cast<float>(tn - 1) / 11.0f))
                       + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
      emit_thor({{gp, 0.00062f * r_sc, j_th, j_th, 1.0f}, {drg_t, 0.00062f * r_sc, j_th, j_th, 1.0f}}, 5, 5, false, true, true);
    }
    for (int ln = 1; ln <= 4; ++ln) {
      const V3& gp = ch.l_gp[static_cast<size_t>(ln - 1)];
      emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0027f * r_sc, 0.0043f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
      const V3 drg_l = ctx.vert_canal(ctx.l_names[static_cast<size_t>(ln - 1)], lerp3(ctx.l1, ctx.l4, static_cast<float>(ln - 1) / 3.0f))
                       + V3{s * (0.024f + 0.001f * static_cast<float>(ln - 1)) * h_sc, 0.0f, 0.002f * h_sc};
      emit_thor({{gp, 0.00065f * r_sc, j_lu, j_lu, 1.0f}, {drg_l, 0.00065f * r_sc, j_lu, j_lu, 1.0f}}, 5, 5, false, true, true);
    }
    for (int sn = 0; sn < 4; ++sn) {
      emit_gang(ch.s_gp[static_cast<size_t>(sn)], V3{0.0f, 1.0f, 0.0f}, 0.0021f * r_sc, 0.0032f * r_sc, 0.0019f * r_sc, j_pe, j_pe, 1.0f);
    }
    return;
  }

  // Sub-group 1: Continuous Sympathetic Chain + Splanchnics + Pelvic Visceral Plexus
  if (ctx.opt.view_mode == NervousViewMode::CranialHeadNeck) return;
  std::vector<NerveCtrl> chain;
  chain.reserve(24u);
  chain.push_back({ch.scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f});
  chain.push_back({ch.mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f});
  chain.push_back({ch.stg, 0.00125f * r_sc, j_th, j_cv, 0.6f});
  for (int tn = 2; tn <= 12; ++tn) chain.push_back({ch.t_gp[static_cast<size_t>(tn - 2)], 0.00115f * r_sc, j_th, j_th, 1.0f});
  for (int ln = 1; ln <= 4; ++ln)  chain.push_back({ch.l_gp[static_cast<size_t>(ln - 1)], 0.00115f * r_sc, j_lu, j_lu, 1.0f});
  for (int sn = 0; sn < 4; ++sn)   chain.push_back({ch.s_gp[static_cast<size_t>(sn)],     0.00105f * r_sc, j_pe, j_pe, 1.0f});
  chain.push_back({ch.gang_impar, 0.00095f * r_sc, j_pe, j_pe, 1.0f});
  emit_thor(chain, 64, 7, true, true, true);

  const V3 cel_s = (si == 0) ? ctx.celiac_l : ctx.celiac_r;
  const V3 aoren = ctx.l2_ant + V3{s * 0.018f * h_sc, 0.004f * h_sc, 0.012f * h_sc};
  emit_gang(aoren, V3{0.0f, 1.0f, 0.0f}, 0.0030f * r_sc, 0.0038f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
  const V3& sym_t5  = ch.t_gp[3];
  const V3& sym_t9  = ch.t_gp[7];
  const V3& sym_t11 = ch.t_gp[9];
  const V3& sym_t12 = ch.t_gp[10];
  emit_thor({{sym_t5, 0.00085f * r_sc, j_th, j_th, 1.0f},
             {lerp3(sym_t5, cel_s, 0.52f) + V3{-s * 0.004f * h_sc, 0.0f, 0.008f * h_sc}, 0.00095f * r_sc, j_th, j_lu, 0.6f},
             {cel_s, 0.00100f * r_sc, j_lu, j_lu, 1.0f}}, 16, 5, true, true, true);
  emit_thor({{sym_t9,  0.00080f * r_sc, j_th, j_th, 1.0f}, {cel_s, 0.00090f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
  emit_thor({{sym_t11, 0.00078f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00085f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
  emit_thor({{sym_t12, 0.00072f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00080f * r_sc, j_lu, j_lu, 1.0f}}, 8, 5, true, true, true);

  V3 pelv_visc = ctx.sym_c + V3{s * 0.022f * h_sc, 0.022f * h_sc, -0.044f * h_sc};
  V3 sn{};
  if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_UretersBladder", pelv_visc, 0.055f * h_sc, sn)) {
    pelv_visc = sn;
    out_bridged_pelvic = true;
  }
  emit_thor({{ctx.shyp_hub, 0.00100f * r_sc, j_pe, j_pe, 1.0f},
             {ctx.sac_c + V3{s * 0.026f * h_sc, 0.008f * h_sc, 0.032f * h_sc}, 0.00092f * r_sc, j_pe, j_pe, 1.0f},
             {pelv_visc, 0.00082f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
}

struct LumbosacralSideFrame {
  float s = 1.0f;
  const char* suf = "_L";
  uint8_t j_thg = 0u, j_leg = 0u, j_ft = 0u;
  V3 p_hp{}, p_kn{}, p_ak{};
  V3 rl1{}, rl2{}, rl3{}, rl4{}, rl5{}, rs1{}, rs2{}, rs3{};
  V3 sci_ntch{}, sci_glu{}, sci_mid{}, sci_bif{};
  V3 fm1_c{}, fm3_c{}, fm5_c{};
};

LumbosacralSideFrame compute_ls_frame(const NervousBuildCtx& ctx, int si) {
  LumbosacralSideFrame f{};
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const char* suf = (si == 0) ? "_L" : "_R";
  f.s = s;
  f.suf = suf;
  f.j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
  f.j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
  f.j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

  f.p_hp = {ctx.rig.joints[f.j_thg].pivot[0], ctx.rig.joints[f.j_thg].pivot[1], ctx.rig.joints[f.j_thg].pivot[2]};
  f.p_kn = {ctx.rig.joints[f.j_leg].pivot[0], ctx.rig.joints[f.j_leg].pivot[1], ctx.rig.joints[f.j_leg].pivot[2]};
  f.p_ak = {ctx.rig.joints[f.j_ft].pivot[0],  ctx.rig.joints[f.j_ft].pivot[1],  ctx.rig.joints[f.j_ft].pivot[2]};

  f.rl1 = ctx.vert_canal("L1", ctx.l1) + V3{s * 0.024f * h_sc, 0.0f, 0.002f * h_sc};
  f.rl2 = ctx.vert_canal("L2", ctx.l2) + V3{s * 0.025f * h_sc, 0.0f, 0.002f * h_sc};
  f.rl3 = ctx.vert_canal("L3", lerp3(ctx.l2, ctx.l4, 0.5f)) + V3{s * 0.026f * h_sc, 0.0f, 0.002f * h_sc};
  f.rl4 = ctx.vert_canal("L4", ctx.l4) + V3{s * 0.027f * h_sc, 0.0f, 0.002f * h_sc};
  f.rl5 = ctx.vert_canal("L5", ctx.l5) + V3{s * 0.027f * h_sc, 0.0f, 0.000f};
  f.rs1 = ctx.sac_c + V3{s * 0.028f * h_sc, 0.026f * h_sc, 0.012f * h_sc};
  f.rs2 = ctx.sac_c + V3{s * 0.026f * h_sc, 0.006f * h_sc, 0.006f * h_sc};
  f.rs3 = ctx.sac_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, 0.002f * h_sc};

  f.sci_ntch = preclear_hub(ctx.sac_c + V3{s * 0.052f * h_sc, -0.026f * h_sc, -0.024f * h_sc}, 0.0043f * r_sc, ctx.bh_ptr);
  f.sci_glu  = f.p_hp + V3{-s * 0.020f * h_sc, -0.036f * h_sc, -0.038f * h_sc};
  f.sci_mid  = lerp3(f.p_hp, f.p_kn, 0.45f) + V3{-s * 0.006f * h_sc, 0.0f, -0.032f * h_sc};
  f.sci_bif  = preclear_hub(lerp3(f.p_hp, f.p_kn, 0.78f) + V3{0.0f, 0.0f, -0.030f * h_sc}, 0.0030f * r_sc, ctx.bh_ptr);

  const PartBBox* bb_fm1 = ctx.get_bb(std::string("FootMeta1") + suf);
  const PartBBox* bb_fm3 = ctx.get_bb(std::string("FootMeta3") + suf);
  const PartBBox* bb_fm5 = ctx.get_bb(std::string("FootMeta5") + suf);
  f.fm3_c = bb_fm3 ? bb_fm3->ctr : (f.p_ak + V3{0.0f, -0.048f * h_sc, 0.115f * h_sc});
  f.fm1_c = bb_fm1 ? bb_fm1->ctr : (f.fm3_c + V3{-s * 0.026f * h_sc, 0.0f, 0.010f * h_sc});
  f.fm5_c = bb_fm5 ? bb_fm5->ctr : (f.fm3_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
  return f;
}

void run_ls_task_group(
    const NervousBuildCtx& ctx,
    int si,
    int group_id,
    NerveMeshAccum& out_ls,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu;
  const V3& sac_c = ctx.sac_c;
  const V3& sym_c = ctx.sym_c;
  const LumbosacralSideFrame f = compute_ls_frame(ctx, si);
  const float s = f.s;

  auto emit_ls = [&](const std::vector<NerveCtrl>& c, int rings, int segs,
                     bool bone_clr = true, bool p0 = true, bool p1 = false, float oval = 1.0f) {
    append_nerve_tube(out_ls, c, rings, segs, bone_clr, ctx.bh_ptr, out_pushes, p0, p1, oval);
    ++out_trunks;
  };

  if (group_id == 0) {
    // Lumbar DRGs, Iliohypogastric, LFCN, Femoral/Saphenous, Quadriceps & Obturator
    if (ctx.do_gang) {
      const std::array<V3, 5> lum_drg{f.rl1, f.rl2, f.rl3, f.rl4, f.rl5};
      for (const V3& dp : lum_drg) {
        append_ganglion_node(out_gang, dp, V3{s, -0.2f, 0.0f}, 0.0028f * r_sc, 0.0044f * r_sc, 0.0026f * r_sc, j_lu, j_lu, 1.0f);
        ++out_ganglia;
      }
    }

    const PartBBox* bb_pel = ctx.get_bb(std::string("Pelvis") + f.suf);
    const V3 asis_p = bb_pel
        ? V3{(s > 0.0f ? bb_pel->bmax.x : bb_pel->bmin.x) - s * 0.012f * h_sc,
             bb_pel->bmax.y - 0.042f * h_sc, bb_pel->bmax.z - 0.012f * h_sc}
        : (f.p_hp + V3{s * 0.026f * h_sc, 0.072f * h_sc, 0.054f * h_sc});
    emit_ls({{f.rl1, 0.00125f * r_sc, j_lu, j_pe, 0.6f},
             {asis_p + V3{-s * 0.008f * h_sc, 0.018f * h_sc, -0.012f * h_sc}, 0.00110f * r_sc, j_pe, j_pe, 1.0f},
             {sym_c + V3{s * 0.028f * h_sc, 0.024f * h_sc, 0.014f * h_sc}, 0.00085f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
    emit_ls({{f.rl2, 0.00120f * r_sc, j_lu, j_pe, 0.6f},
             {asis_p + V3{-s * 0.010f * h_sc, -0.008f * h_sc, 0.004f * h_sc}, 0.00105f * r_sc, j_pe, f.j_thg, 0.5f},
             {lerp3(f.p_hp, f.p_kn, 0.42f) + V3{s * 0.020f * h_sc, 0.0f, 0.024f * h_sc}, 0.00075f * r_sc, f.j_thg, f.j_thg, 1.0f}}, 16, 5, true, true, true);

    const V3 fem_n_hub = preclear_hub(lerp3(f.rl3, f.p_hp, 0.45f) + V3{s * 0.018f * h_sc, 0.018f * h_sc, 0.020f * h_sc},
                                      0.0031f * r_sc, ctx.bh_ptr);
    const V3 ing_n     = preclear_hub(f.p_hp + V3{-s * 0.004f * h_sc, 0.020f * h_sc, 0.044f * h_sc},
                                      0.0030f * r_sc, ctx.bh_ptr);
    emit_ls({{f.rl2, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
    emit_ls({{f.rl3, 0.0020f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0026f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
    emit_ls({{f.rl4, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);

    const V3 saph_hi = lerp3(f.p_hp, f.p_kn, 0.22f) + V3{-s * 0.008f * h_sc, 0.0f, 0.036f * h_sc};
    const V3 saph_md = lerp3(f.p_hp, f.p_kn, 0.56f) + V3{-s * 0.018f * h_sc, 0.0f, 0.018f * h_sc};
    const V3 saph_kn = f.p_kn + V3{-s * 0.030f * h_sc, -0.004f * h_sc, -0.010f * h_sc};
    const V3 saph_ak = f.p_ak + V3{-s * 0.024f * h_sc, 0.006f * h_sc, 0.014f * h_sc};
    emit_ls({{fem_n_hub, 0.0031f * r_sc, j_pe, j_pe, 1.0f},
             {ing_n, 0.0030f * r_sc, j_pe, f.j_thg, 0.5f},
             {saph_hi, 0.0019f * r_sc, f.j_thg, f.j_thg, 1.0f},
             {saph_md, 0.0014f * r_sc, f.j_thg, f.j_thg, 1.0f},
             {saph_kn, 0.00115f * r_sc, f.j_thg, f.j_leg, 0.5f},
             {lerp3(f.p_kn, f.p_ak, 0.52f) + V3{-s * 0.024f * h_sc, 0.0f, 0.006f * h_sc}, 0.00095f * r_sc, f.j_leg, f.j_leg, 1.0f},
             {saph_ak, 0.00075f * r_sc, f.j_leg, f.j_ft, 0.5f}}, 38, 7, true, true, true);
    emit_ls({{ing_n, 0.0019f * r_sc, f.j_thg, j_pe, 0.7f},
             {lerp3(f.p_hp, f.p_kn, 0.36f) + V3{s * 0.006f * h_sc, 0.0f, 0.036f * h_sc}, 0.0014f * r_sc, f.j_thg, f.j_thg, 1.0f},
             {lerp3(f.p_hp, f.p_kn, 0.66f) + V3{s * 0.008f * h_sc, 0.0f, 0.032f * h_sc}, 0.00090f * r_sc, f.j_thg, f.j_thg, 1.0f}}, 14, 6, true, true, true);

    const V3 obt_for = sym_c + V3{s * 0.044f * h_sc, -0.018f * h_sc, -0.020f * h_sc};
    emit_ls({{f.rl3, 0.0014f * r_sc, j_lu, j_pe, 0.5f},
             {sac_c + V3{s * 0.046f * h_sc, 0.012f * h_sc, 0.026f * h_sc}, 0.0015f * r_sc, j_pe, j_pe, 1.0f},
             {obt_for, 0.00145f * r_sc, j_pe, f.j_thg, 0.6f},
             {lerp3(f.p_hp, f.p_kn, 0.38f) + V3{-s * 0.034f * h_sc, 0.0f, 0.004f * h_sc}, 0.00105f * r_sc, f.j_thg, f.j_thg, 1.0f}},
            18, 6, false, true, true);
    return;
  }

  if (group_id == 1) {
    // Sciatic Roots, Superior Gluteal, Sciatic Trunk, Tibial, Plantar & Sural
    emit_ls({{f.rl4, 0.0022f * r_sc, j_lu, j_pe, 0.5f}, {f.rl5, 0.0028f * r_sc, j_pe, j_lu, 0.7f}, {f.sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 12, 6, true, true, true);
    emit_ls({{f.rs1, 0.0028f * r_sc, j_pe, j_pe, 1.0f}, {f.sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
    emit_ls({{f.rs2, 0.0024f * r_sc, j_pe, j_pe, 1.0f}, {f.sci_ntch, 0.0028f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
    emit_ls({{f.rs3, 0.0019f * r_sc, j_pe, j_pe, 1.0f}, {f.sci_ntch, 0.0022f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);

    emit_ls({{f.sci_ntch, 0.0016f * r_sc, j_pe, j_pe, 1.0f},
             {sac_c + V3{s * 0.068f * h_sc, 0.012f * h_sc, -0.052f * h_sc}, 0.00115f * r_sc, j_pe, j_pe, 1.0f}}, 10, 5, true, true, true);

    emit_ls({{f.sci_ntch, 0.0043f * r_sc, j_pe, f.j_thg, 0.6f},
             {f.sci_glu, 0.0044f * r_sc, f.j_thg, j_pe, 0.8f},
             {f.sci_mid, 0.0040f * r_sc, f.j_thg, f.j_thg, 1.0f},
             {lerp3(f.sci_mid, f.sci_bif, 0.68f), 0.0036f * r_sc, f.j_thg, f.j_thg, 1.0f},
             {f.sci_bif, 0.0030f * r_sc, f.j_thg, f.j_leg, 0.8f}}, 28, 10, true, true, true, 1.22f);

    const V3 tib_kn  = preclear_hub(f.p_kn + V3{0.0f, 0.0f, -0.036f * h_sc}, 0.00260f * r_sc, ctx.bh_ptr);
    const V3 tib_mid = lerp3(f.p_kn, f.p_ak, 0.48f) + V3{-s * 0.006f * h_sc, 0.0f, -0.028f * h_sc};
    const V3 tib_tt  = preclear_hub(f.p_ak + V3{-s * 0.020f * h_sc, -0.010f * h_sc, -0.018f * h_sc}, 0.00195f * r_sc, ctx.bh_ptr);
    const V3 pl_mid  = f.fm3_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.016f * h_sc};
    emit_ls({{f.sci_bif, 0.00285f * r_sc, f.j_thg, f.j_leg, 0.6f},
             {tib_kn, 0.00260f * r_sc, f.j_thg, f.j_leg, 0.5f},
             {tib_mid, 0.00230f * r_sc, f.j_leg, f.j_leg, 1.0f},
             {tib_tt, 0.00195f * r_sc, f.j_leg, f.j_ft, 0.5f},
             {pl_mid, 0.00140f * r_sc, f.j_ft, f.j_ft, 1.0f},
             {f.fm1_c + V3{0.0f, -0.014f * h_sc, 0.028f * h_sc}, 0.00090f * r_sc, f.j_ft, f.j_ft, 1.0f}}, 32, 8, true, true, true);
    emit_ls({{tib_tt, 0.0014f * r_sc, f.j_ft, f.j_leg, 0.7f},
             {f.fm5_c + V3{-s * 0.006f * h_sc, -0.016f * h_sc, -0.024f * h_sc}, 0.0011f * r_sc, f.j_ft, f.j_ft, 1.0f},
             {f.fm5_c + V3{0.0f, -0.012f * h_sc, 0.022f * h_sc}, 0.00080f * r_sc, f.j_ft, f.j_ft, 1.0f}}, 12, 5, true, true, true);

    // Medial Sural Cutaneous Nerve bifurcating cleanly off Tibial trunk in popliteal fossa
    const V3 sural_org = preclear_hub(lerp3(tib_kn, tib_mid, 0.08f), 0.00115f * r_sc, ctx.bh_ptr);
    emit_ls({{sural_org, 0.00115f * r_sc, f.j_leg, f.j_leg, 1.0f},
             {lerp3(f.p_kn, f.p_ak, 0.48f) + V3{s * 0.008f * h_sc, 0.0f, -0.040f * h_sc}, 0.00105f * r_sc, f.j_leg, f.j_leg, 1.0f},
             {f.p_ak + V3{s * 0.028f * h_sc, -0.004f * h_sc, -0.016f * h_sc}, 0.00095f * r_sc, f.j_leg, f.j_ft, 0.5f},
             {f.fm5_c + V3{s * 0.008f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.00072f * r_sc, f.j_ft, f.j_ft, 1.0f}},
            20, 6, true, true, true);
    return;
  }

  // Group 2: Common/Deep/Superficial Fibular & Pudendal Nerves
  const PartBBox* bb_fib = ctx.get_bb(std::string("Fibula") + f.suf);
  const std::string fib_nm = std::string("Fibula") + f.suf;
  const V3 fib_top_c = bb_fib
      ? V3{bb_fib->ctr.x, bb_fib->bmax.y - 0.032f * h_sc, bb_fib->ctr.z}
      : (lerp3(f.p_kn, f.p_ak, 0.14f) + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
  const V3 fib_post = ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.008f * h_sc, 0.010f * h_sc, -0.012f * h_sc}, 0.0032f);
  const V3 fib_lat  = ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.014f * h_sc, -0.004f * h_sc, 0.000f}, 0.0032f);
  const V3 fib_ant  = preclear_hub(
      ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.006f * h_sc, -0.018f * h_sc, 0.012f * h_sc}, 0.0032f),
      0.00155f * r_sc, ctx.bh_ptr);
  emit_ls({{f.sci_bif, 0.00235f * r_sc, f.j_thg, f.j_leg, 0.6f},
           {f.p_kn + V3{s * 0.022f * h_sc, -0.006f * h_sc, -0.024f * h_sc}, 0.00210f * r_sc, f.j_thg, f.j_leg, 0.5f},
           {fib_post, 0.00195f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {fib_lat, 0.00180f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {fib_ant, 0.00155f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {lerp3(f.p_kn, f.p_ak, 0.56f) + V3{s * 0.014f * h_sc, 0.0f, 0.022f * h_sc}, 0.00125f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {f.p_ak + V3{s * 0.004f * h_sc, 0.006f * h_sc, 0.030f * h_sc}, 0.00105f * r_sc, f.j_leg, f.j_ft, 0.5f},
           {f.fm1_c + V3{s * 0.010f * h_sc, 0.011f * h_sc, 0.022f * h_sc}, 0.00078f * r_sc, f.j_ft, f.j_ft, 1.0f}},
          34, 7, true, true, true);
  emit_ls({{fib_ant, 0.00145f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {lerp3(f.p_kn, f.p_ak, 0.58f) + V3{s * 0.025f * h_sc, 0.0f, 0.008f * h_sc}, 0.00120f * r_sc, f.j_leg, f.j_leg, 1.0f},
           {f.p_ak + V3{s * 0.018f * h_sc, 0.008f * h_sc, 0.022f * h_sc}, 0.00100f * r_sc, f.j_leg, f.j_ft, 0.5f},
           {f.fm3_c + V3{s * 0.010f * h_sc, 0.012f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, f.j_ft, f.j_ft, 1.0f}},
          20, 6, true, true, true);

  const V3 isch_sp = sac_c + V3{s * 0.048f * h_sc, -0.048f * h_sc, -0.014f * h_sc};
  const V3 alcock  = sym_c + V3{s * 0.036f * h_sc, -0.036f * h_sc, -0.034f * h_sc};
  const V3 perin   = sym_c + V3{s * 0.010f * h_sc, -0.026f * h_sc, -0.016f * h_sc};
  emit_ls({{f.rs2, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
           {f.rs3, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
           {isch_sp, 0.00130f * r_sc, j_pe, j_pe, 1.0f},
           {alcock, 0.00115f * r_sc, j_pe, j_pe, 1.0f},
           {perin, 0.00090f * r_sc, j_pe, j_pe, 1.0f}}, 16, 6, false, true, true);
}

// Exact AABB-pruned minimum distance over the canonical `min_dist_between_parts_mm` sample grid (sa/sb = n/2200).
// Mathematically identical to brute-force pair scan down to IEEE-754 bit parity, with deterministic 1T == 8T result.
float exact_min_dist_nervous_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2200u);
  const size_t sb = std::max<size_t>(1u, nb / 2200u);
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

  // Deterministic tight upper bound from the sample of `a` nearest `b`'s AABB center.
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
  float init_best2 = 1e9f;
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
      if (d2 < init_best2) init_best2 = d2;
    }
  }

  // Pre-filter candidate indices in `a` whose distance-squared to `b`'s AABB <= init_best2.
  const float aabb_limit = init_best2 + 1e-7f;
  std::vector<size_t> cand_a;
  cand_a.reserve(std::min<size_t>(n_a, 256u));
  for (size_t ka = 0; ka < n_a; ++ka) {
    const size_t i = ka * sa;
    const float ax = a.positions[i * 3u];
    const float ay = a.positions[i * 3u + 1u];
    const float az = a.positions[i * 3u + 2u];
    const float cx = (ax < bmin.x) ? (bmin.x - ax) : ((ax > bmax.x) ? (ax - bmax.x) : 0.0f);
    const float cy = (ay < bmin.y) ? (bmin.y - ay) : ((ay > bmax.y) ? (ay - bmax.y) : 0.0f);
    const float cz = (az < bmin.z) ? (bmin.z - az) : ((az > bmax.z) ? (az - bmax.z) : 0.0f);
    if (cx * cx + cy * cy + cz * cz <= aabb_limit) {
      cand_a.push_back(i);
    }
  }
  if (cand_a.empty()) return std::sqrt(init_best2) * 1000.0f;

  float best2 = init_best2;
  for (size_t i : cand_a) {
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

enum class UnifiedGroupKind : uint8_t {
  Cranial = 0u,
  Brachial = 1u,
  ThorIntercostal = 2u,
  AutoMidline = 3u,
  AutoSide = 4u,
  Lumbosacral = 5u,
};

struct UnifiedNerveTask {
  UnifiedGroupKind kind = UnifiedGroupKind::Cranial;
  uint8_t layer = 0u;  // 0=cn, 1=brach, 2=thor, 3=ls
  int si = 0;
  int sub = 0;
};

void dispatch_and_merge_nerve_tasks(NervousBuildCtx& ctx, const std::vector<UnifiedNerveTask>& tasks) {
  if (tasks.empty()) return;
  struct Slot {
    NerveMeshAccum layer_acc{};
    NerveMeshAccum gang_acc{};
    size_t trunks = 0u;
    size_t ganglia = 0u;
    size_t pushes = 0u;
    bool bridged_heart = false;
    bool bridged_diaph = false;
    bool bridged_pelvic = false;
  };
  std::vector<Slot> slots(tasks.size());
  for (auto& sl : slots) {
    sl.layer_acc.mesh.material = BoneMaterialKind::PeripheralNerve;
    sl.gang_acc.mesh.material = BoneMaterialKind::AutonomicGanglion;
  }

  bs::parallel_for(0u, tasks.size(), [&](size_t t) {
    const UnifiedNerveTask& ut = tasks[t];
    Slot& sl = slots[t];
    switch (ut.kind) {
      case UnifiedGroupKind::Cranial:
        run_cranial_task_group(ctx, ut.si, ut.sub, sl.layer_acc, sl.gang_acc,
                               sl.trunks, sl.ganglia, sl.pushes, sl.bridged_heart);
        break;
      case UnifiedGroupKind::Brachial:
        run_brachial_task_group(ctx, ut.si, ut.sub, sl.layer_acc, sl.gang_acc,
                                sl.trunks, sl.ganglia, sl.pushes, sl.bridged_diaph);
        break;
      case UnifiedGroupKind::ThorIntercostal:
        run_thoracic_intercostal_group(ctx, ut.si, ut.sub, sl.layer_acc, sl.gang_acc,
                                       sl.trunks, sl.ganglia, sl.pushes);
        break;
      case UnifiedGroupKind::AutoMidline:
        run_autonomic_midline_group(ctx, sl.layer_acc, sl.gang_acc, sl.trunks, sl.ganglia, sl.pushes);
        break;
      case UnifiedGroupKind::AutoSide:
        run_autonomic_side_group(ctx, ut.si, ut.sub, sl.layer_acc, sl.gang_acc,
                                 sl.trunks, sl.ganglia, sl.pushes, sl.bridged_pelvic);
        break;
      case UnifiedGroupKind::Lumbosacral:
        run_ls_task_group(ctx, ut.si, ut.sub, sl.layer_acc, sl.gang_acc,
                          sl.trunks, sl.ganglia, sl.pushes);
        break;
    }
  }, 1u);

  std::array<std::vector<const NerveMeshAccum*>, 4> layer_srcs{};
  std::vector<const NerveMeshAccum*> gang_srcs;
  gang_srcs.reserve(slots.size());
  for (size_t t = 0; t < tasks.size(); ++t) {
    const UnifiedNerveTask& ut = tasks[t];
    const Slot& sl = slots[t];
    layer_srcs[ut.layer].push_back(&sl.layer_acc);
    gang_srcs.push_back(&sl.gang_acc);
    if (ut.layer == 0u) ctx.res.cranial_nerve_trunks += sl.trunks;
    else if (ut.layer == 1u || ut.layer == 3u) ctx.res.spinal_plexus_trunks += sl.trunks;
    else ctx.res.autonomic_trunks += sl.trunks;
    ctx.res.ganglia_nodes_built += sl.ganglia;
    ctx.res.bone_clearance_pushes += sl.pushes;
    if (sl.bridged_heart) ctx.res.bridged_live_heart_vagus = true;
    if (sl.bridged_diaph) ctx.res.bridged_live_diaphragm = true;
    if (sl.bridged_pelvic) ctx.res.bridged_live_pelvic_viscera = true;
  }
  merge_nerve_accums(ctx.acc_cn, layer_srcs[0]);
  merge_nerve_accums(ctx.acc_brach, layer_srcs[1]);
  merge_nerve_accums(ctx.acc_thor, layer_srcs[2]);
  merge_nerve_accums(ctx.acc_ls, layer_srcs[3]);
  merge_nerve_accums(ctx.acc_gang, gang_srcs);
}

}  // namespace

void build_thoracic_and_autonomic(NervousBuildCtx& ctx, bool do_thor, bool do_auto) {
  std::vector<UnifiedNerveTask> tasks;
  if (do_thor) {
    for (int si = 0; si < 2; ++si) {
      tasks.push_back({UnifiedGroupKind::ThorIntercostal, 2u, si, 0});
      tasks.push_back({UnifiedGroupKind::ThorIntercostal, 2u, si, 1});
    }
  }
  if (do_auto) {
    tasks.push_back({UnifiedGroupKind::AutoMidline, 2u, 0, 0});
    for (int si = 0; si < 2; ++si) {
      tasks.push_back({UnifiedGroupKind::AutoSide, 2u, si, 0});
      tasks.push_back({UnifiedGroupKind::AutoSide, 2u, si, 1});
    }
  }
  dispatch_and_merge_nerve_tasks(ctx, tasks);
}

void build_lumbosacral_plexus(NervousBuildCtx& ctx) {
  std::vector<UnifiedNerveTask> tasks;
  tasks.reserve(6u);
  for (int si = 0; si < 2; ++si) {
    for (int g = 0; g < 3; ++g) tasks.push_back({UnifiedGroupKind::Lumbosacral, 3u, si, g});
  }
  dispatch_and_merge_nerve_tasks(ctx, tasks);
}

}  // namespace nervous_detail

NervousBuildResult attach_nervous_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const NervousBuildOptions& opt) {
  using namespace nervous_detail;
  NervousBuildResult res{};
  res.physio = physiology::evaluate_pns_electrophysiology(genome, opt.pns);

  const bool mode_full = (opt.view_mode == NervousViewMode::FullBody);
  const bool do_cn     = opt.include_cranial_nerves &&
                         (mode_full || opt.view_mode == NervousViewMode::CranialHeadNeck ||
                          opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_brach  = opt.include_cervical_brachial &&
                         (mode_full || opt.view_mode == NervousViewMode::BrachialUpperLimb ||
                          opt.view_mode == NervousViewMode::CranialHeadNeck ||
                          opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_upper_arm = opt.include_cervical_brachial &&
                            (mode_full || opt.view_mode == NervousViewMode::BrachialUpperLimb);
  const bool do_thor   = opt.include_thoracic_intercostals &&
                         (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax);
  const bool do_auto   = opt.include_autonomic_sympathetic &&
                         (mode_full || opt.view_mode == NervousViewMode::AutonomicThorax ||
                          opt.view_mode == NervousViewMode::CranialHeadNeck);
  const bool do_ls     = opt.include_lumbosacral_pelvic &&
                         (mode_full || opt.view_mode == NervousViewMode::LumbosacralLimb);

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float sex_r = (genome.sex == BiologicalSex::Male) ? 1.05f : 1.00f;
  const float r_sc = std::sqrt(h_sc) * sex_r;

  BoneSpatialHash bh;
  if (opt.enforce_bone_clearance) bh.build(skel);

  NervousBuildCtx ctx{skel, opt, pm, rig, opt.enforce_bone_clearance ? &bh : nullptr, res};
  ctx.mode_full = mode_full;
  ctx.do_upper_arm = do_upper_arm;
  ctx.do_gang = opt.include_ganglia;
  ctx.h_sc = h_sc;
  ctx.r_sc = r_sc;
  ctx.j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  ctx.j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  ctx.j_th = static_cast<uint8_t>(RigJointId::Thorax);
  ctx.j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  ctx.j_cr = static_cast<uint8_t>(RigJointId::Cranium);

  ctx.c1  = ctx.vert_canal("C1", {0.0f, 0.560f * h_sc, -0.024f * h_sc});
  ctx.c3  = ctx.vert_canal("C3", {0.0f, 0.525f * h_sc, -0.022f * h_sc});
  ctx.c5  = ctx.vert_canal("C5", {0.0f, 0.492f * h_sc, -0.024f * h_sc});
  ctx.c6  = ctx.vert_canal("C6", {0.0f, 0.474f * h_sc, -0.026f * h_sc});
  ctx.c7  = ctx.vert_canal("C7", {0.0f, 0.456f * h_sc, -0.028f * h_sc});
  ctx.t1  = ctx.vert_canal("T1", {0.0f, 0.435f * h_sc, -0.028f * h_sc});
  ctx.t4  = ctx.vert_canal("T4", {0.0f, 0.365f * h_sc, -0.042f * h_sc});
  ctx.t8  = ctx.vert_canal("T8", {0.0f, 0.265f * h_sc, -0.046f * h_sc});
  ctx.t12 = ctx.vert_canal("T12", {0.0f, 0.162f * h_sc, -0.032f * h_sc});
  ctx.l1  = ctx.vert_canal("L1", {0.0f, 0.132f * h_sc, -0.024f * h_sc});
  ctx.l2  = ctx.vert_canal("L2", {0.0f, 0.100f * h_sc, -0.018f * h_sc});
  ctx.l4  = ctx.vert_canal("L4", {0.0f, 0.042f * h_sc, -0.016f * h_sc});
  ctx.l5  = ctx.vert_canal("L5", {0.0f, 0.012f * h_sc, -0.022f * h_sc});

  ctx.t1_ant  = ctx.vert_ant("T1", ctx.t1 + V3{0.0f, 0.0f, 0.016f * h_sc});
  ctx.t4_ant  = ctx.vert_ant("T4", ctx.t4 + V3{0.0f, 0.0f, 0.020f * h_sc});
  ctx.t8_ant  = ctx.vert_ant("T8", ctx.t8 + V3{0.0f, 0.0f, 0.022f * h_sc});
  ctx.t12_ant = ctx.vert_ant("T12", ctx.t12 + V3{0.0f, 0.0f, 0.022f * h_sc});
  ctx.l2_ant  = ctx.vert_ant("L2", ctx.l2 + V3{0.0f, 0.0f, 0.024f * h_sc});
  ctx.l4_ant  = ctx.vert_ant("L4", ctx.l4 + V3{0.0f, 0.0f, 0.024f * h_sc});

  const PartBBox* bb_stern = ctx.get_bb("Sternum");
  const PartBBox* bb_sac   = ctx.get_bb("Sacrum");
  const PartBBox* bb_coc   = ctx.get_bb("CoccyxCo1ToCo4");
  const PartBBox* bb_sym   = ctx.get_bb("PubicSymphysisFibrocartilage");
  const PartBBox* bb_head  = ctx.get_bb("Head");
  const PartBBox* bb_jaw   = ctx.get_bb("Jaw");

  ctx.stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                           : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  ctx.stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                           : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  ctx.max_retrostern_z = ctx.stern_top.z - 0.011f * h_sc;
  ctx.head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};
  ctx.jaw_c  = bb_jaw  ? bb_jaw->ctr  : (ctx.head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  ctx.sac_c  = bb_sac  ? bb_sac->ctr  : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  ctx.coc_c  = bb_coc  ? bb_coc->ctr  : (ctx.sac_c + V3{0.0f, -0.065f * h_sc, -0.008f * h_sc});
  ctx.sym_c  = bb_sym  ? bb_sym->ctr  : V3{0.0f, -0.058f * h_sc, 0.064f * h_sc};

  ctx.bs_midbrain   = ctx.head_c + V3{0.0f, -0.012f * h_sc, -0.004f * h_sc};
  ctx.bs_pons       = ctx.head_c + V3{0.0f, -0.030f * h_sc, -0.010f * h_sc};
  ctx.bs_medulla    = ctx.head_c + V3{0.0f, -0.054f * h_sc, -0.018f * h_sc};
  ctx.ao_arch_under = lerp3(ctx.t4_ant, ctx.stern_top, 0.34f) + V3{+0.018f * h_sc, -0.022f * h_sc, -0.012f * h_sc};

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_r1 = ctx.get_bb(std::string("Rib1") + suf);
    ctx.rib1_nerve_hub[static_cast<size_t>(si)] = bb_r1
        ? V3{s * (std::max(std::fabs(bb_r1->bmin.x), std::fabs(bb_r1->bmax.x)) * 0.74f),
             bb_r1->bmax.y + 0.015f * h_sc,
             bb_r1->ctr.z - 0.005f * h_sc}
        : (ctx.t1 + V3{s * 0.070f * h_sc, 0.014f * h_sc, 0.004f * h_sc});
  }

  // Resolve the 6 independent live-organ & clavicle anchor queries (parallelize only when live organs exist).
  V3 sn_pons{}, sn_med{}, sn_cord{}, sn_ao{};
  bool hit_pons = false, hit_med = false, hit_cord = false, hit_ao = false;
  std::array<float, 2> clav_z{};
  std::array<bool, 2> hit_clav{false, false};
  const bool has_live_anchor_organs =
      ctx.get_bb("Organ_CerebellumBrainstem") || ctx.get_bb("Organ_SpinalCord") || ctx.get_bb("Organ_GreatVessels");
  auto eval_anchor = [&](size_t qi) {
    if (qi == 0u) {
      hit_pons = snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", ctx.bs_pons, 0.045f * h_sc, sn_pons);
    } else if (qi == 1u) {
      hit_med = snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", ctx.bs_medulla, 0.045f * h_sc, sn_med);
    } else if (qi == 2u) {
      hit_cord = snap_to_part_vertex(skel, pm, "Organ_SpinalCord", ctx.t4, 0.040f * h_sc, sn_cord);
    } else if (qi == 3u) {
      hit_ao = snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ctx.ao_arch_under, 0.045f * h_sc, sn_ao);
    } else {
      const size_t si = qi - 4u;
      const char* cnm = (si == 0u) ? "Clavicula_L" : "Clavicula_R";
      hit_clav[si] = part_min_z_near_x(skel, pm, cnm, ctx.rib1_nerve_hub[si].x, 0.022f * h_sc, clav_z[si]);
    }
  };
  if (has_live_anchor_organs && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, 6u, eval_anchor, 1u);
  } else {
    for (size_t qi = 0; qi < 6u; ++qi) eval_anchor(qi);
  }
  if (hit_pons) {
    ctx.bs_pons = lerp3(ctx.bs_pons, sn_pons, 0.78f);
    res.bridged_live_brainstem = true;
  }
  if (hit_med) {
    ctx.bs_medulla = sn_med;
    res.bridged_live_brainstem = true;
  }
  if (hit_cord) res.bridged_live_spinal_cord = true;
  if (hit_ao) ctx.ao_arch_under = sn_ao + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
  for (size_t si = 0; si < 2u; ++si) {
    if (hit_clav[si]) {
      ctx.rib1_nerve_hub[si].z = std::min(ctx.rib1_nerve_hub[si].z, clav_z[si] - 0.014f * h_sc);
    }
  }

  ctx.acc_cn.init("FMA50860",    "Nerves_CranialCN1To12",         BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_brach.init("FMA5906",  "Nerves_CervicalBrachialPlexus", BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_thor.init("FMA6258",   "Nerves_ThoracicAutonomic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_ls.init("FMA5908",     "Nerves_LumbosacralPelvic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_gang.init("FMA5884",   "Nerves_AutonomicGanglia",       BoneMaterialKind::AutonomicGanglion, 35.0f);

  ctx.celiac_l = ctx.t12_ant + V3{+0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  ctx.celiac_r = ctx.t12_ant + V3{-0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  ctx.smg_hub  = ctx.l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.038f * h_sc};
  ctx.img_hub  = lerp3(ctx.l2_ant, ctx.l4_ant, 0.56f) + V3{0.004f * h_sc, 0.0f, 0.014f * h_sc};
  ctx.shyp_hub = ctx.l5 + V3{0.0f, 0.002f * h_sc, 0.028f * h_sc};

  // Unified single-barrier parallel dispatch across all active cranial, brachial, autonomic & limb groups.
  std::vector<UnifiedNerveTask> tasks;
  tasks.reserve(36u);
  if (do_cn) {
    for (int si = 0; si < 2; ++si) {
      for (int g = 0; g < 4; ++g) tasks.push_back({UnifiedGroupKind::Cranial, 0u, si, g});
    }
  }
  if (do_brach) {
    const int n_bg = do_upper_arm ? 4 : 1;
    for (int si = 0; si < 2; ++si) {
      for (int g = 0; g < n_bg; ++g) tasks.push_back({UnifiedGroupKind::Brachial, 1u, si, g});
    }
  }
  if (do_thor) {
    for (int si = 0; si < 2; ++si) {
      tasks.push_back({UnifiedGroupKind::ThorIntercostal, 2u, si, 0});
      tasks.push_back({UnifiedGroupKind::ThorIntercostal, 2u, si, 1});
    }
  }
  if (do_auto) {
    tasks.push_back({UnifiedGroupKind::AutoMidline, 2u, 0, 0});
    for (int si = 0; si < 2; ++si) {
      tasks.push_back({UnifiedGroupKind::AutoSide, 2u, si, 0});
      tasks.push_back({UnifiedGroupKind::AutoSide, 2u, si, 1});
    }
  }
  if (do_ls) {
    for (int si = 0; si < 2; ++si) {
      for (int g = 0; g < 3; ++g) tasks.push_back({UnifiedGroupKind::Lumbosacral, 3u, si, g});
    }
  }
  dispatch_and_merge_nerve_tasks(ctx, tasks);

  auto push_layer = [&](NerveMeshAccum& acc) {
    if (!acc.mesh.indices.empty()) {
      res.total_vertices_added += acc.mesh.positions.size() / 3u;
      res.total_triangles_added += acc.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc.mesh));
    }
  };
  push_layer(ctx.acc_cn);
  push_layer(ctx.acc_brach);
  push_layer(ctx.acc_thor);
  push_layer(ctx.acc_ls);
  push_layer(ctx.acc_gang);

  return res;
}

NervousContinuityReport audit_nervous_continuity(const ProceduralSkeleton& skel) {
  using namespace nervous_detail;
  NervousContinuityReport rep{};
  auto find_part = [&](const std::string& nm) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == nm) return &p;
    }
    return nullptr;
  };
  const auto* cn    = find_part("Nerves_CranialCN1To12");
  const auto* brach = find_part("Nerves_CervicalBrachialPlexus");
  const auto* thor  = find_part("Nerves_ThoracicAutonomic");
  const auto* ls    = find_part("Nerves_LumbosacralPelvic");

  const auto* bs = cn ? find_part("Organ_CerebellumBrainstem") : nullptr;
  const auto* ht = cn ? find_part("Organ_HeartMyocardium") : nullptr;
  const auto* di = brach ? find_part("Organ_Diaphragm") : nullptr;
  const auto* hd = brach ? find_part("HandDistP3_L") : nullptr;
  const auto* bl = thor ? find_part("Organ_UretersBladder") : nullptr;
  const auto* fm = ls ? find_part("FootMeta1_L") : nullptr;

  struct AuditPair {
    size_t slot = 0u;
    const ProceduralBoneMesh* a = nullptr;
    const ProceduralBoneMesh* b = nullptr;
  };
  std::vector<AuditPair> pairs;
  pairs.reserve(6u);
  if (cn && bs) pairs.push_back({0u, cn, bs});
  if (cn && ht) pairs.push_back({1u, cn, ht});
  if (brach && di) pairs.push_back({2u, brach, di});
  if (brach && hd) pairs.push_back({3u, brach, hd});
  if (thor && bl) pairs.push_back({4u, thor, bl});
  if (ls && fm) pairs.push_back({5u, ls, fm});

  std::array<float, 6> out_vals{999.0f, 999.0f, 999.0f, 999.0f, 999.0f, 999.0f};
  if (pairs.size() >= 2u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, pairs.size(), [&](size_t pi) {
      out_vals[pairs[pi].slot] = exact_min_dist_nervous_mm(*pairs[pi].a, *pairs[pi].b);
    }, 1u);
  } else {
    for (const auto& pr : pairs) out_vals[pr.slot] = exact_min_dist_nervous_mm(*pr.a, *pr.b);
  }
  if (ls) {
    const size_t nv = ls->positions.size() / 3u;
    float y_min = 1e9f, y_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float y = ls->positions[i * 3u + 1u];
      y_min = std::min(y_min, y);
      y_max = std::max(y_max, y);
    }
    if (y_max > y_min) rep.sciatic_span_mm = (y_max - y_min) * 1000.0f;
  }

  rep.brainstem_cn_gap_mm = out_vals[0];
  rep.vagus_heart_gap_mm = out_vals[1];
  rep.phrenic_diaphragm_gap_mm = out_vals[2];
  rep.median_hand_reach_gap_mm = out_vals[3];
  rep.pelvic_bladder_gap_mm = out_vals[4];
  rep.tibial_foot_reach_gap_mm = out_vals[5];
  return rep;
}

}  // namespace bs::anatomy
