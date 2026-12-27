// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

namespace bs::anatomy {

namespace nervous_detail {

void build_thoracic_and_autonomic(NervousBuildCtx& ctx, bool do_thor, bool do_auto) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu, j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;

  if (do_thor) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";

      for (int rn = 1; rn <= 12; ++rn) {
        const V3 tv = ctx.vert_canal(ctx.t_names[static_cast<size_t>(rn - 1)], lerp3(ctx.t1, ctx.t12, static_cast<float>(rn - 1) / 11.0f));
        const V3 drg = tv + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
        ctx.emit_gang(drg, V3{s, 0.0f, 0.0f}, 0.0020f * r_sc, 0.0031f * r_sc, 0.0020f * r_sc, j_th, j_th, 1.0f);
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
        ctx.emit_thor({{drg, 0.00105f * r_sc, j_th, j_th, 1.0f},
                       {p_back, 0.00095f * r_sc, j_th, j_th, 1.0f},
                       {p_lat, 0.00088f * r_sc, j_th, j_th, 1.0f},
                       {p_ant, 0.00072f * r_sc, j_th, j_th, 1.0f}}, 14, 5, true, true, true);
      }
    }
  }

  if (!do_auto) return;

  const V3 gang_impar = ctx.coc_c + V3{0.0f, 0.004f * h_sc, 0.011f * h_sc};
  if (ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax) {
    ctx.emit_gang(gang_impar, V3{0.0f, 1.0f, 0.0f}, 0.0026f * r_sc, 0.0036f * r_sc, 0.0022f * r_sc, j_pe, j_pe, 1.0f);
    ctx.emit_gang(ctx.celiac_l, V3{0.2f, 0.9f, 0.1f}, 0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
    ctx.emit_gang(ctx.celiac_r, V3{-0.2f, 0.9f, 0.1f}, 0.0052f * r_sc, 0.0068f * r_sc, 0.0034f * r_sc, j_lu, j_th, 0.7f);
    ctx.emit_gang(ctx.smg_hub,  V3{0.0f, 1.0f, 0.0f}, 0.0046f * r_sc, 0.0054f * r_sc, 0.0032f * r_sc, j_lu, j_lu, 1.0f);
    ctx.emit_gang(ctx.img_hub,  V3{0.0f, 1.0f, 0.0f}, 0.0038f * r_sc, 0.0046f * r_sc, 0.0028f * r_sc, j_lu, j_pe, 0.6f);
    ctx.emit_gang(ctx.shyp_hub, V3{0.0f, 1.0f, 0.0f}, 0.0042f * r_sc, 0.0050f * r_sc, 0.0026f * r_sc, j_pe, j_lu, 0.7f);

    ctx.emit_thor({{ctx.celiac_l, 0.00105f * r_sc, j_lu, j_lu, 1.0f}, {ctx.celiac_r, 0.00105f * r_sc, j_lu, j_lu, 1.0f}}, 6, 5, false, true, true);
    ctx.emit_thor({{ctx.celiac_l, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {ctx.smg_hub, 0.00110f * r_sc, j_lu, j_lu, 1.0f},
                   {ctx.img_hub, 0.00100f * r_sc, j_lu, j_pe, 0.6f}, {ctx.shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
    ctx.emit_thor({{ctx.celiac_r, 0.00100f * r_sc, j_lu, j_lu, 1.0f}, {ctx.smg_hub, 0.00105f * r_sc, j_lu, j_lu, 1.0f},
                   {ctx.img_hub + V3{-0.006f * h_sc, 0.0f, 0.002f * h_sc}, 0.00095f * r_sc, j_lu, j_pe, 0.6f},
                   {ctx.shyp_hub, 0.00105f * r_sc, j_pe, j_lu, 0.7f}}, 16, 6, true, true, true);
  }

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;

    const V3 scg = ctx.vert_ant("C2", lerp3(ctx.c1, ctx.c3, 0.5f)) + V3{s * 0.018f * h_sc, 0.002f * h_sc, 0.002f * h_sc};
    const V3 mcg = ctx.vert_ant("C6", ctx.c6) + V3{s * 0.019f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 stg = ctx.vert_ant("T1", ctx.t1) + V3{s * 0.022f * h_sc, 0.008f * h_sc, 0.002f * h_sc};
    ctx.emit_gang(scg, V3{0.0f, 1.0f, 0.0f}, 0.0026f * r_sc, 0.0078f * r_sc, 0.0024f * r_sc, j_cv, j_cr, 0.7f);
    ctx.emit_gang(mcg, V3{0.0f, 1.0f, 0.0f}, 0.0024f * r_sc, 0.0040f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
    ctx.emit_gang(stg, V3{0.1f * s, 1.0f, 0.0f}, 0.0034f * r_sc, 0.0064f * r_sc, 0.0028f * r_sc, j_th, j_cv, 0.6f);

    if (ctx.opt.view_mode == NervousViewMode::CranialHeadNeck) {
      ctx.emit_thor({{scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f},
                     {mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f},
                     {stg, 0.00120f * r_sc, j_th, j_cv, 0.6f}}, 14, 6, true, true, true);
      continue;
    }

    std::vector<NerveCtrl> chain;
    chain.reserve(24u);
    chain.push_back({scg, 0.00110f * r_sc, j_cv, j_cr, 0.7f});
    chain.push_back({mcg, 0.00110f * r_sc, j_cv, j_cv, 1.0f});
    chain.push_back({stg, 0.00125f * r_sc, j_th, j_cv, 0.6f});

    V3 sym_t5{}, sym_t9{}, sym_t11{}, sym_t12{};
    for (int tn = 2; tn <= 12; ++tn) {
      const V3 tv = ctx.vert_ant(ctx.t_names[static_cast<size_t>(tn - 1)], lerp3(ctx.t1_ant, ctx.t12_ant, static_cast<float>(tn - 1) / 11.0f));
      const V3 gp = tv + V3{s * 0.024f * h_sc, 0.0f, -0.006f * h_sc};
      chain.push_back({gp, 0.00115f * r_sc, j_th, j_th, 1.0f});
      ctx.emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0025f * r_sc, 0.0039f * r_sc, 0.0023f * r_sc, j_th, j_th, 1.0f);
      const V3 drg_t = ctx.vert_canal(ctx.t_names[static_cast<size_t>(tn - 1)], lerp3(ctx.t1, ctx.t12, static_cast<float>(tn - 1) / 11.0f))
                       + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.001f * h_sc};
      ctx.emit_thor({{gp, 0.00062f * r_sc, j_th, j_th, 1.0f}, {drg_t, 0.00062f * r_sc, j_th, j_th, 1.0f}}, 5, 5, false, true, true);
      if (tn == 5) sym_t5 = gp;
      if (tn == 9) sym_t9 = gp;
      if (tn == 11) sym_t11 = gp;
      if (tn == 12) sym_t12 = gp;
    }
    for (int ln = 1; ln <= 4; ++ln) {
      const V3 lv = ctx.vert_ant(ctx.l_names[static_cast<size_t>(ln - 1)], lerp3(ctx.l1, ctx.l4, static_cast<float>(ln - 1) / 3.0f));
      const V3 gp = lv + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
      chain.push_back({gp, 0.00115f * r_sc, j_lu, j_lu, 1.0f});
      ctx.emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0027f * r_sc, 0.0043f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
      const V3 drg_l = ctx.vert_canal(ctx.l_names[static_cast<size_t>(ln - 1)], lerp3(ctx.l1, ctx.l4, static_cast<float>(ln - 1) / 3.0f))
                       + V3{s * (0.024f + 0.001f * static_cast<float>(ln - 1)) * h_sc, 0.0f, 0.002f * h_sc};
      ctx.emit_thor({{gp, 0.00065f * r_sc, j_lu, j_lu, 1.0f}, {drg_l, 0.00065f * r_sc, j_lu, j_lu, 1.0f}}, 5, 5, false, true, true);
    }
    for (int sn = 0; sn < 4; ++sn) {
      const float fs = static_cast<float>(sn) / 3.0f;
      const V3 gp = lerp3(ctx.sac_c + V3{s * 0.022f * h_sc, 0.032f * h_sc, 0.018f * h_sc},
                          gang_impar + V3{s * 0.008f * h_sc, 0.010f * h_sc, 0.002f * h_sc}, fs);
      chain.push_back({gp, 0.00105f * r_sc, j_pe, j_pe, 1.0f});
      ctx.emit_gang(gp, V3{0.0f, 1.0f, 0.0f}, 0.0021f * r_sc, 0.0032f * r_sc, 0.0019f * r_sc, j_pe, j_pe, 1.0f);
    }
    chain.push_back({gang_impar, 0.00095f * r_sc, j_pe, j_pe, 1.0f});
    ctx.emit_thor(chain, 64, 6, true, true, true);

    const V3 cel_s = (si == 0) ? ctx.celiac_l : ctx.celiac_r;
    const V3 aoren = ctx.l2_ant + V3{s * 0.018f * h_sc, 0.004f * h_sc, 0.012f * h_sc};
    ctx.emit_gang(aoren, V3{0.0f, 1.0f, 0.0f}, 0.0030f * r_sc, 0.0038f * r_sc, 0.0024f * r_sc, j_lu, j_lu, 1.0f);
    ctx.emit_thor({{sym_t5, 0.00085f * r_sc, j_th, j_th, 1.0f},
                   {lerp3(sym_t5, cel_s, 0.52f) + V3{-s * 0.004f * h_sc, 0.0f, 0.008f * h_sc}, 0.00095f * r_sc, j_th, j_lu, 0.6f},
                   {cel_s, 0.00100f * r_sc, j_lu, j_lu, 1.0f}}, 16, 5, true, true, true);
    ctx.emit_thor({{sym_t9, 0.00080f * r_sc, j_th, j_th, 1.0f}, {cel_s, 0.00090f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
    ctx.emit_thor({{sym_t11, 0.00078f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00085f * r_sc, j_lu, j_lu, 1.0f}}, 10, 5, true, true, true);
    ctx.emit_thor({{sym_t12, 0.00072f * r_sc, j_th, j_lu, 0.5f}, {aoren, 0.00080f * r_sc, j_lu, j_lu, 1.0f}}, 8, 5, true, true, true);

    V3 pelv_visc = ctx.sym_c + V3{s * 0.022f * h_sc, 0.022f * h_sc, -0.044f * h_sc};
    V3 sn{};
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_UretersBladder", pelv_visc, 0.055f * h_sc, sn)) {
      pelv_visc = sn;
      ctx.res.bridged_live_pelvic_viscera = true;
    }
    ctx.emit_thor({{ctx.shyp_hub, 0.00100f * r_sc, j_pe, j_pe, 1.0f},
                   {ctx.sac_c + V3{s * 0.026f * h_sc, 0.008f * h_sc, 0.032f * h_sc}, 0.00092f * r_sc, j_pe, j_pe, 1.0f},
                   {pelv_visc, 0.00082f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
  }
}

void build_lumbosacral_plexus(NervousBuildCtx& ctx) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu;
  const V3& sac_c = ctx.sac_c;
  const V3& sym_c = ctx.sym_c;

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
    const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
    const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

    const V3 p_hp{ctx.rig.joints[j_thg].pivot[0], ctx.rig.joints[j_thg].pivot[1], ctx.rig.joints[j_thg].pivot[2]};
    const V3 p_kn{ctx.rig.joints[j_leg].pivot[0], ctx.rig.joints[j_leg].pivot[1], ctx.rig.joints[j_leg].pivot[2]};
    const V3 p_ak{ctx.rig.joints[j_ft].pivot[0],  ctx.rig.joints[j_ft].pivot[1],  ctx.rig.joints[j_ft].pivot[2]};

    const PartBBox* bb_fib = ctx.get_bb(std::string("Fibula") + suf);
    const PartBBox* bb_fm1 = ctx.get_bb(std::string("FootMeta1") + suf);
    const PartBBox* bb_fm3 = ctx.get_bb(std::string("FootMeta3") + suf);
    const PartBBox* bb_fm5 = ctx.get_bb(std::string("FootMeta5") + suf);
    const PartBBox* bb_pel = ctx.get_bb(std::string("Pelvis") + suf);

    const V3 rl1 = ctx.vert_canal("L1", ctx.l1) + V3{s * 0.024f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 rl2 = ctx.vert_canal("L2", ctx.l2) + V3{s * 0.025f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 rl3 = ctx.vert_canal("L3", lerp3(ctx.l2, ctx.l4, 0.5f)) + V3{s * 0.026f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 rl4 = ctx.vert_canal("L4", ctx.l4) + V3{s * 0.027f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 rl5 = ctx.vert_canal("L5", ctx.l5) + V3{s * 0.027f * h_sc, 0.0f, 0.000f};
    const V3 rs1 = sac_c + V3{s * 0.028f * h_sc, 0.026f * h_sc, 0.012f * h_sc};
    const V3 rs2 = sac_c + V3{s * 0.026f * h_sc, 0.006f * h_sc, 0.006f * h_sc};
    const V3 rs3 = sac_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, 0.002f * h_sc};

    const std::array<V3, 5> lum_drg{rl1, rl2, rl3, rl4, rl5};
    for (const V3& dp : lum_drg) {
      ctx.emit_gang(dp, V3{s, -0.2f, 0.0f}, 0.0028f * r_sc, 0.0044f * r_sc, 0.0026f * r_sc, j_lu, j_lu, 1.0f);
    }

    const V3 asis_p = bb_pel
        ? V3{(s > 0.0f ? bb_pel->bmax.x : bb_pel->bmin.x) - s * 0.012f * h_sc,
             bb_pel->bmax.y - 0.042f * h_sc, bb_pel->bmax.z - 0.012f * h_sc}
        : (p_hp + V3{s * 0.026f * h_sc, 0.072f * h_sc, 0.054f * h_sc});
    ctx.emit_ls({{rl1, 0.00125f * r_sc, j_lu, j_pe, 0.6f},
                 {asis_p + V3{-s * 0.008f * h_sc, 0.018f * h_sc, -0.012f * h_sc}, 0.00110f * r_sc, j_pe, j_pe, 1.0f},
                 {sym_c + V3{s * 0.028f * h_sc, 0.024f * h_sc, 0.014f * h_sc}, 0.00085f * r_sc, j_pe, j_pe, 1.0f}}, 14, 5, true, true, true);
    ctx.emit_ls({{rl2, 0.00120f * r_sc, j_lu, j_pe, 0.6f},
                 {asis_p + V3{-s * 0.010f * h_sc, -0.008f * h_sc, 0.004f * h_sc}, 0.00105f * r_sc, j_pe, j_thg, 0.5f},
                 {lerp3(p_hp, p_kn, 0.42f) + V3{s * 0.020f * h_sc, 0.0f, 0.024f * h_sc}, 0.00075f * r_sc, j_thg, j_thg, 1.0f}}, 16, 5, true, true, true);

    const V3 fem_n_hub = lerp3(rl3, p_hp, 0.45f) + V3{s * 0.018f * h_sc, 0.018f * h_sc, 0.020f * h_sc};
    const V3 ing_n     = p_hp + V3{-s * 0.004f * h_sc, 0.020f * h_sc, 0.044f * h_sc};
    ctx.emit_ls({{rl2, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_ls({{rl3, 0.0020f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0026f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_ls({{rl4, 0.0018f * r_sc, j_lu, j_pe, 0.6f}, {fem_n_hub, 0.0024f * r_sc, j_pe, j_lu, 0.6f}}, 8, 6, true, true, true);

    const V3 saph_hi = lerp3(p_hp, p_kn, 0.22f) + V3{-s * 0.008f * h_sc, 0.0f, 0.036f * h_sc};
    const V3 saph_md = lerp3(p_hp, p_kn, 0.56f) + V3{-s * 0.018f * h_sc, 0.0f, 0.018f * h_sc};
    const V3 saph_kn = p_kn + V3{-s * 0.030f * h_sc, -0.004f * h_sc, -0.010f * h_sc};
    const V3 saph_ak = p_ak + V3{-s * 0.024f * h_sc, 0.006f * h_sc, 0.014f * h_sc};
    ctx.emit_ls({{fem_n_hub, 0.0031f * r_sc, j_pe, j_pe, 1.0f},
                 {ing_n, 0.0030f * r_sc, j_pe, j_thg, 0.5f},
                 {saph_hi, 0.0019f * r_sc, j_thg, j_thg, 1.0f},
                 {saph_md, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
                 {saph_kn, 0.00115f * r_sc, j_thg, j_leg, 0.5f},
                 {lerp3(p_kn, p_ak, 0.52f) + V3{-s * 0.024f * h_sc, 0.0f, 0.006f * h_sc}, 0.00095f * r_sc, j_leg, j_leg, 1.0f},
                 {saph_ak, 0.00075f * r_sc, j_leg, j_ft, 0.5f}}, 38, 6, true, true, true);
    ctx.emit_ls({{ing_n, 0.0019f * r_sc, j_thg, j_pe, 0.7f},
                 {lerp3(p_hp, p_kn, 0.36f) + V3{s * 0.006f * h_sc, 0.0f, 0.036f * h_sc}, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
                 {lerp3(p_hp, p_kn, 0.66f) + V3{s * 0.008f * h_sc, 0.0f, 0.032f * h_sc}, 0.00090f * r_sc, j_thg, j_thg, 1.0f}}, 14, 6, true, true, true);

    const V3 obt_for = sym_c + V3{s * 0.044f * h_sc, -0.018f * h_sc, -0.020f * h_sc};
    ctx.emit_ls({{rl3, 0.0014f * r_sc, j_lu, j_pe, 0.5f},
                 {sac_c + V3{s * 0.046f * h_sc, 0.012f * h_sc, 0.026f * h_sc}, 0.0015f * r_sc, j_pe, j_pe, 1.0f},
                 {obt_for, 0.00145f * r_sc, j_pe, j_thg, 0.6f},
                 {lerp3(p_hp, p_kn, 0.38f) + V3{-s * 0.034f * h_sc, 0.0f, 0.004f * h_sc}, 0.00105f * r_sc, j_thg, j_thg, 1.0f}},
                18, 6, false, true, true);

    const V3 sci_ntch = sac_c + V3{s * 0.052f * h_sc, -0.026f * h_sc, -0.024f * h_sc};
    const V3 sci_glu  = p_hp + V3{-s * 0.020f * h_sc, -0.036f * h_sc, -0.038f * h_sc};
    const V3 sci_mid  = lerp3(p_hp, p_kn, 0.45f) + V3{-s * 0.006f * h_sc, 0.0f, -0.032f * h_sc};
    const V3 sci_bif  = lerp3(p_hp, p_kn, 0.78f) + V3{0.0f, 0.0f, -0.030f * h_sc};

    ctx.emit_ls({{rl4, 0.0022f * r_sc, j_lu, j_pe, 0.5f}, {rl5, 0.0028f * r_sc, j_pe, j_lu, 0.7f}, {sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 12, 6, true, true, true);
    ctx.emit_ls({{rs1, 0.0028f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0034f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
    ctx.emit_ls({{rs2, 0.0024f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0028f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);
    ctx.emit_ls({{rs3, 0.0019f * r_sc, j_pe, j_pe, 1.0f}, {sci_ntch, 0.0022f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6, true, true, true);

    ctx.emit_ls({{sci_ntch, 0.0016f * r_sc, j_pe, j_pe, 1.0f},
                 {sac_c + V3{s * 0.068f * h_sc, 0.012f * h_sc, -0.052f * h_sc}, 0.00115f * r_sc, j_pe, j_pe, 1.0f}}, 10, 5, true, true, true);

    ctx.emit_ls({{sci_ntch, 0.0043f * r_sc, j_pe, j_thg, 0.6f},
                 {sci_glu, 0.0044f * r_sc, j_thg, j_pe, 0.8f},
                 {sci_mid, 0.0040f * r_sc, j_thg, j_thg, 1.0f},
                 {lerp3(sci_mid, sci_bif, 0.68f), 0.0036f * r_sc, j_thg, j_thg, 1.0f},
                 {sci_bif, 0.0030f * r_sc, j_thg, j_leg, 0.8f}}, 28, 9, true, true, true, 1.22f);

    const V3 fm3_c = bb_fm3 ? bb_fm3->ctr : (p_ak + V3{0.0f, -0.048f * h_sc, 0.115f * h_sc});
    const V3 fm1_c = bb_fm1 ? bb_fm1->ctr : (fm3_c + V3{-s * 0.026f * h_sc, 0.0f, 0.010f * h_sc});
    const V3 fm5_c = bb_fm5 ? bb_fm5->ctr : (fm3_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});

    const V3 tib_kn  = p_kn + V3{0.0f, 0.0f, -0.036f * h_sc};
    const V3 tib_mid = lerp3(p_kn, p_ak, 0.48f) + V3{-s * 0.006f * h_sc, 0.0f, -0.028f * h_sc};
    const V3 tib_tt  = p_ak + V3{-s * 0.020f * h_sc, -0.010f * h_sc, -0.018f * h_sc};
    const V3 pl_mid  = fm3_c + V3{-s * 0.008f * h_sc, -0.018f * h_sc, -0.016f * h_sc};
    ctx.emit_ls({{sci_bif, 0.00285f * r_sc, j_thg, j_leg, 0.6f},
                 {tib_kn, 0.00260f * r_sc, j_thg, j_leg, 0.5f},
                 {tib_mid, 0.00230f * r_sc, j_leg, j_leg, 1.0f},
                 {tib_tt, 0.00195f * r_sc, j_leg, j_ft, 0.5f},
                 {pl_mid, 0.00140f * r_sc, j_ft, j_ft, 1.0f},
                 {fm1_c + V3{0.0f, -0.014f * h_sc, 0.028f * h_sc}, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 32, 7, true, true, true);
    ctx.emit_ls({{tib_tt, 0.0014f * r_sc, j_ft, j_leg, 0.7f},
                 {fm5_c + V3{-s * 0.006f * h_sc, -0.016f * h_sc, -0.024f * h_sc}, 0.0011f * r_sc, j_ft, j_ft, 1.0f},
                 {fm5_c + V3{0.0f, -0.012f * h_sc, 0.022f * h_sc}, 0.00080f * r_sc, j_ft, j_ft, 1.0f}}, 12, 5, true, true, true);

    const std::string fib_nm = std::string("Fibula") + suf;
    const V3 fib_top_c = bb_fib
        ? V3{bb_fib->ctr.x, bb_fib->bmax.y - 0.032f * h_sc, bb_fib->ctr.z}
        : (lerp3(p_kn, p_ak, 0.14f) + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
    const V3 fib_post = ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.008f * h_sc, 0.010f * h_sc, -0.012f * h_sc}, 0.0032f);
    const V3 fib_lat  = ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.014f * h_sc, -0.004f * h_sc, 0.000f}, 0.0032f);
    const V3 fib_ant  = ctx.hug_surface(fib_nm, fib_top_c, fib_top_c + V3{s * 0.006f * h_sc, -0.018f * h_sc, 0.012f * h_sc}, 0.0032f);
    ctx.emit_ls({{sci_bif, 0.00235f * r_sc, j_thg, j_leg, 0.6f},
                 {p_kn + V3{s * 0.022f * h_sc, -0.006f * h_sc, -0.024f * h_sc}, 0.00210f * r_sc, j_thg, j_leg, 0.5f},
                 {fib_post, 0.00195f * r_sc, j_leg, j_leg, 1.0f},
                 {fib_lat, 0.00180f * r_sc, j_leg, j_leg, 1.0f},
                 {fib_ant, 0.00155f * r_sc, j_leg, j_leg, 1.0f},
                 {lerp3(p_kn, p_ak, 0.56f) + V3{s * 0.014f * h_sc, 0.0f, 0.022f * h_sc}, 0.00125f * r_sc, j_leg, j_leg, 1.0f},
                 {p_ak + V3{s * 0.004f * h_sc, 0.006f * h_sc, 0.030f * h_sc}, 0.00105f * r_sc, j_leg, j_ft, 0.5f},
                 {fm1_c + V3{s * 0.010f * h_sc, 0.011f * h_sc, 0.022f * h_sc}, 0.00078f * r_sc, j_ft, j_ft, 1.0f}},
                34, 6, true, true, true);
    ctx.emit_ls({{fib_ant, 0.00145f * r_sc, j_leg, j_leg, 1.0f},
                 {lerp3(p_kn, p_ak, 0.58f) + V3{s * 0.025f * h_sc, 0.0f, 0.008f * h_sc}, 0.00120f * r_sc, j_leg, j_leg, 1.0f},
                 {p_ak + V3{s * 0.018f * h_sc, 0.008f * h_sc, 0.022f * h_sc}, 0.00100f * r_sc, j_leg, j_ft, 0.5f},
                 {fm3_c + V3{s * 0.010f * h_sc, 0.012f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, j_ft, j_ft, 1.0f}},
                20, 6, true, true, true);

    ctx.emit_ls({{tib_kn + V3{0.0f, -0.016f * h_sc, -0.004f * h_sc}, 0.00115f * r_sc, j_leg, j_leg, 1.0f},
                 {lerp3(p_kn, p_ak, 0.48f) + V3{s * 0.008f * h_sc, 0.0f, -0.040f * h_sc}, 0.00105f * r_sc, j_leg, j_leg, 1.0f},
                 {p_ak + V3{s * 0.028f * h_sc, -0.004f * h_sc, -0.016f * h_sc}, 0.00095f * r_sc, j_leg, j_ft, 0.5f},
                 {fm5_c + V3{s * 0.008f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.00072f * r_sc, j_ft, j_ft, 1.0f}},
                20, 5, true, true, true);

    const V3 isch_sp = sac_c + V3{s * 0.048f * h_sc, -0.048f * h_sc, -0.014f * h_sc};
    const V3 alcock  = sym_c + V3{s * 0.036f * h_sc, -0.036f * h_sc, -0.034f * h_sc};
    const V3 perin   = sym_c + V3{s * 0.010f * h_sc, -0.026f * h_sc, -0.016f * h_sc};
    ctx.emit_ls({{rs2, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
                 {rs3, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
                 {isch_sp, 0.00130f * r_sc, j_pe, j_pe, 1.0f},
                 {alcock, 0.00115f * r_sc, j_pe, j_pe, 1.0f},
                 {perin, 0.00090f * r_sc, j_pe, j_pe, 1.0f}}, 16, 6, false, true, true);
  }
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

  ctx.bs_midbrain = ctx.head_c + V3{0.0f, -0.012f * h_sc, -0.004f * h_sc};
  ctx.bs_pons     = ctx.head_c + V3{0.0f, -0.030f * h_sc, -0.010f * h_sc};
  ctx.bs_medulla  = ctx.head_c + V3{0.0f, -0.054f * h_sc, -0.018f * h_sc};
  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", ctx.bs_pons, 0.045f * h_sc, sn)) {
      ctx.bs_pons = lerp3(ctx.bs_pons, sn, 0.78f);
      res.bridged_live_brainstem = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_CerebellumBrainstem", ctx.bs_medulla, 0.045f * h_sc, sn)) {
      ctx.bs_medulla = sn;
      res.bridged_live_brainstem = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_SpinalCord", ctx.t4, 0.040f * h_sc, sn)) {
      res.bridged_live_spinal_cord = true;
    }
  }

  ctx.ao_arch_under = lerp3(ctx.t4_ant, ctx.stern_top, 0.34f) + V3{+0.018f * h_sc, -0.022f * h_sc, -0.012f * h_sc};
  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ctx.ao_arch_under, 0.045f * h_sc, sn)) {
      ctx.ao_arch_under = sn + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
    }
  }

  ctx.acc_cn.init("FMA50860",    "Nerves_CranialCN1To12",         BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_brach.init("FMA5906",  "Nerves_CervicalBrachialPlexus", BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_thor.init("FMA6258",   "Nerves_ThoracicAutonomic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_ls.init("FMA5908",     "Nerves_LumbosacralPelvic",      BoneMaterialKind::PeripheralNerve,   32.0f);
  ctx.acc_gang.init("FMA5884",   "Nerves_AutonomicGanglia",       BoneMaterialKind::AutonomicGanglion, 35.0f);

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const PartBBox* bb_r1 = ctx.get_bb(std::string("Rib1") + suf);
    V3 h1 = bb_r1
        ? V3{s * (std::max(std::fabs(bb_r1->bmin.x), std::fabs(bb_r1->bmax.x)) * 0.74f),
             bb_r1->bmax.y + 0.015f * h_sc,
             bb_r1->ctr.z - 0.005f * h_sc}
        : (ctx.t1 + V3{s * 0.070f * h_sc, 0.014f * h_sc, 0.004f * h_sc});
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, std::string("Clavicula") + suf, h1.x, 0.022f * h_sc, cz)) {
      h1.z = std::min(h1.z, cz - 0.014f * h_sc);
    }
    ctx.rib1_nerve_hub[static_cast<size_t>(si)] = h1;
  }

  ctx.celiac_l = ctx.t12_ant + V3{+0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  ctx.celiac_r = ctx.t12_ant + V3{-0.016f * h_sc, -0.010f * h_sc, 0.016f * h_sc};
  ctx.smg_hub  = ctx.l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.038f * h_sc};
  ctx.img_hub  = lerp3(ctx.l2_ant, ctx.l4_ant, 0.56f) + V3{0.004f * h_sc, 0.0f, 0.014f * h_sc};
  ctx.shyp_hub = ctx.l5 + V3{0.0f, 0.002f * h_sc, 0.028f * h_sc};

  if (do_cn) build_cranial_nerves(ctx);
  if (do_brach) build_cervical_brachial_plexus(ctx);
  if (do_thor || do_auto) build_thoracic_and_autonomic(ctx, do_thor, do_auto);
  if (do_ls) build_lumbosacral_plexus(ctx);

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

  if (cn) {
    if (const auto* bs = find_part("Organ_CerebellumBrainstem")) {
      rep.brainstem_cn_gap_mm = min_dist_between_parts_mm(*cn, *bs);
    }
    if (const auto* ht = find_part("Organ_HeartMyocardium")) {
      rep.vagus_heart_gap_mm = min_dist_between_parts_mm(*cn, *ht);
    }
  }
  if (brach) {
    if (const auto* di = find_part("Organ_Diaphragm")) {
      rep.phrenic_diaphragm_gap_mm = min_dist_between_parts_mm(*brach, *di);
    }
    if (const auto* hd = find_part("HandDistP3_L")) {
      rep.median_hand_reach_gap_mm = min_dist_between_parts_mm(*brach, *hd);
    }
  }
  if (thor) {
    if (const auto* bl = find_part("Organ_UretersBladder")) {
      rep.pelvic_bladder_gap_mm = min_dist_between_parts_mm(*thor, *bl);
    }
  }
  if (ls) {
    if (const auto* fm = find_part("FootMeta1_L")) {
      rep.tibial_foot_reach_gap_mm = min_dist_between_parts_mm(*ls, *fm);
    }
    const size_t nv = ls->positions.size() / 3u;
    float y_min = 1e9f, y_max = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float y = ls->positions[i * 3u + 1u];
      y_min = std::min(y_min, y);
      y_max = std::max(y_max, y);
    }
    if (y_max > y_min) rep.sciatic_span_mm = (y_max - y_min) * 1000.0f;
  }
  return rep;
}

}  // namespace bs::anatomy
