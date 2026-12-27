// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

namespace bs::anatomy::nervous_detail {

void build_cranial_nerves(NervousBuildCtx& ctx) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_lu = ctx.j_lu, j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;
  const V3& head_c = ctx.head_c;
  const V3& jaw_c = ctx.jaw_c;
  const V3& bs_midbrain = ctx.bs_midbrain;
  const V3& bs_pons = ctx.bs_pons;
  const V3& bs_medulla = ctx.bs_medulla;
  const V3& c1 = ctx.c1, c3 = ctx.c3, c5 = ctx.c5, c6 = ctx.c6, t1 = ctx.t1;
  const V3& t1_ant = ctx.t1_ant, t4_ant = ctx.t4_ant, t8_ant = ctx.t8_ant;

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;

    // CN I: Olfactory Tract & Bulb
    const V3 olf_tr = head_c + V3{s * 0.006f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
    const V3 olf_bl = head_c + V3{s * 0.005f * h_sc, -0.009f * h_sc, 0.056f * h_sc};
    ctx.emit_cn({{olf_tr, 0.0010f * r_sc, j_cr, j_cr, 1.0f},
                 {olf_bl, 0.0016f * r_sc, j_cr, j_cr, 1.0f}}, 8, 6, false);

    // CN II: Optic Chiasm -> Optic Nerve
    const V3 opt_ch = head_c + V3{s * 0.005f * h_sc, -0.018f * h_sc, 0.018f * h_sc};
    const V3 opt_gl = head_c + V3{s * 0.030f * h_sc, -0.016f * h_sc, 0.058f * h_sc};
    ctx.emit_cn({{opt_ch, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
                 {lerp3(opt_ch, opt_gl, 0.5f), 0.0018f * r_sc, j_cr, j_cr, 1.0f},
                 {opt_gl, 0.0019f * r_sc, j_cr, j_cr, 1.0f}}, 9, 7, false);

    // CN III, IV, VI -> Superior Orbital Fissure
    const V3 sof_p = head_c + V3{s * 0.024f * h_sc, -0.018f * h_sc, 0.044f * h_sc};
    ctx.emit_cn({{bs_midbrain + V3{s * 0.005f * h_sc, -0.004f * h_sc, 0.008f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
                 {head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.022f * h_sc}, 0.0010f * r_sc, j_cr, j_cr, 1.0f},
                 {sof_p + V3{0.0f, 0.004f * h_sc, 0.008f * h_sc}, 0.0009f * r_sc, j_cr, j_cr, 1.0f}}, 9, 6, false);
    ctx.emit_cn({{bs_midbrain + V3{s * 0.008f * h_sc, -0.002f * h_sc, -0.008f * h_sc}, 0.00055f * r_sc, j_cr, j_cr, 1.0f},
                 {head_c + V3{s * 0.018f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.00050f * r_sc, j_cr, j_cr, 1.0f},
                 {sof_p + V3{0.0f, 0.007f * h_sc, 0.006f * h_sc}, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);
    ctx.emit_cn({{bs_pons + V3{s * 0.005f * h_sc, -0.010f * h_sc, 0.010f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
                 {head_c + V3{s * 0.015f * h_sc, -0.024f * h_sc, 0.016f * h_sc}, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
                 {sof_p + V3{s * 0.004f * h_sc, -0.002f * h_sc, 0.008f * h_sc}, 0.00062f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);

    // CN V: Trigeminal Root -> Gasserian Ganglion -> V1, V2, V3
    const V3 cn5_root = bs_pons + V3{s * 0.014f * h_sc, 0.002f * h_sc, 0.006f * h_sc};
    const V3 cn5_gang = head_c + V3{s * 0.022f * h_sc, -0.028f * h_sc, 0.008f * h_sc};
    ctx.emit_cn({{cn5_root, 0.0021f * r_sc, j_cr, j_cr, 1.0f},
                 {cn5_gang, 0.0024f * r_sc, j_cr, j_cr, 1.0f}}, 7, 7, false);
    ctx.emit_gang(cn5_gang, V3{0.0f, 0.2f, 1.0f}, 0.0046f * r_sc, 0.0062f * r_sc, 0.0032f * r_sc, j_cr, j_cr, 1.0f);

    const V3 v1_so = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.025f * h_sc, 0.006f * h_sc, 0.082f * h_sc}, 0.0026f);
    const V3 v1_md = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.032f * h_sc, 0.078f * h_sc}, 0.0025f);
    const V3 v1_fr = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.056f * h_sc, 0.068f * h_sc}, 0.0024f);
    ctx.emit_cn({{cn5_gang, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
                 {head_c + V3{s * 0.022f * h_sc, -0.012f * h_sc, 0.044f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
                 {v1_so, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
                 {v1_md, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
                 {v1_fr, 0.00064f * r_sc, j_cr, j_cr, 1.0f}}, 16, 6, false, true, true);

    const V3 v2_io = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.030f * h_sc, -0.034f * h_sc, 0.076f * h_sc}, 0.0030f);
    const V3 v2_md = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, -0.046f * h_sc, 0.079f * h_sc}, 0.0028f);
    const V3 v2_lp = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.019f * h_sc, -0.056f * h_sc, 0.081f * h_sc}, 0.0025f);
    ctx.emit_cn({{cn5_gang, 0.0015f * r_sc, j_cr, j_cr, 1.0f},
                 {head_c + V3{s * 0.025f * h_sc, -0.032f * h_sc, 0.036f * h_sc}, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
                 {v2_io, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
                 {v2_md, 0.00088f * r_sc, j_cr, j_cr, 1.0f},
                 {v2_lp, 0.00068f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);

    const V3 v3_ov  = head_c + V3{s * 0.028f * h_sc, -0.044f * h_sc, 0.006f * h_sc};
    const V3 v3_ram = jaw_c + V3{s * 0.040f * h_sc, 0.002f * h_sc, -0.006f * h_sc};
    const V3 v3_mnt = ctx.hug_surface("Jaw", jaw_c, jaw_c + V3{s * 0.022f * h_sc, -0.022f * h_sc, 0.042f * h_sc}, 0.0026f);
    ctx.emit_cn({{cn5_gang, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
                 {v3_ov, 0.0016f * r_sc, j_cr, j_cr, 1.0f},
                 {v3_ram, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
                 {v3_mnt, 0.00085f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);
    ctx.emit_cn({{v3_ov, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
                 {jaw_c + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.004f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
                 {jaw_c + V3{s * 0.008f * h_sc, 0.002f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f}}, 10, 5, false);

    // CN VII & VIII
    const V3 cpa_p  = bs_pons + V3{s * 0.016f * h_sc, -0.010f * h_sc, -0.004f * h_sc};
    const V3 iam_p  = head_c + V3{s * 0.036f * h_sc, -0.040f * h_sc, -0.012f * h_sc};
    const V3 smf_p  = head_c + V3{s * 0.048f * h_sc, -0.056f * h_sc, -0.012f * h_sc};
    const V3 pes_p  = ctx.hug_surface("Jaw", jaw_c, head_c + V3{s * 0.058f * h_sc, -0.058f * h_sc, 0.006f * h_sc}, 0.0040f);
    ctx.emit_cn({{cpa_p + V3{0.0f, -0.002f * h_sc, -0.003f * h_sc}, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
                 {iam_p + V3{s * 0.005f * h_sc, -0.002f * h_sc, -0.002f * h_sc}, 0.00110f * r_sc, j_cr, j_cr, 1.0f}}, 8, 6, false);
    ctx.emit_cn({{cpa_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
                 {iam_p, 0.00110f * r_sc, j_cr, j_cr, 1.0f},
                 {smf_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
                 {pes_p, 0.00120f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false, true, true);

    const V3 f7_tmp = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.054f * h_sc, 0.024f * h_sc, 0.048f * h_sc}, 0.0028f);
    const V3 f7_zm1 = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, -0.034f * h_sc, 0.032f * h_sc}, 0.0032f);
    const V3 f7_zyg = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.050f * h_sc, -0.022f * h_sc, 0.060f * h_sc}, 0.0032f);
    const V3 f7_bm1 = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.050f * h_sc, 0.004f * h_sc, 0.022f * h_sc}, 0.0042f);
    const V3 f7_buc = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.042f * h_sc, -0.054f * h_sc, 0.068f * h_sc}, 0.0036f);
    const V3 f7_mm1 = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.046f * h_sc, -0.024f * h_sc, 0.008f * h_sc}, 0.0036f);
    const V3 f7_mmd = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.032f * h_sc, -0.026f * h_sc, 0.034f * h_sc}, 0.0034f);
    const V3 f7_cer = c3 + V3{s * 0.036f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
    ctx.emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
                 {ctx.hug_surface("Head", head_c, head_c + V3{s * 0.066f * h_sc, -0.016f * h_sc, 0.024f * h_sc}, 0.0030f), 0.00062f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_tmp, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    ctx.emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_zm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_zyg, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    ctx.emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_bm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_buc, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    ctx.emit_cn({{pes_p, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_mm1, 0.00060f * r_sc, j_cr, j_cr, 1.0f},
                 {f7_mmd, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    ctx.emit_cn({{pes_p, 0.00068f * r_sc, j_cr, j_cv, 0.6f}, {f7_cer, 0.00046f * r_sc, j_cv, j_cv, 1.0f}}, 8, 5, true, true, true);

    // CN IX, XI, XII
    const V3 jug_f = c1 + V3{s * 0.032f * h_sc, 0.020f * h_sc, 0.000f * h_sc};
    ctx.emit_cn({{bs_medulla + V3{s * 0.010f * h_sc, 0.008f * h_sc, 0.002f * h_sc}, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
                 {jug_f, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
                 {jaw_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, -0.008f * h_sc}, 0.00060f * r_sc, j_cr, j_cv, 0.7f}}, 10, 5, false);
    ctx.emit_cn({{c3 + V3{s * 0.010f * h_sc, 0.0f, -0.004f * h_sc}, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
                 {bs_medulla + V3{s * 0.011f * h_sc, -0.004f * h_sc, -0.002f * h_sc}, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
                 {jug_f + V3{s * 0.003f * h_sc, -0.002f * h_sc, -0.003f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.5f},
                 {c5 + V3{s * 0.038f * h_sc, -0.002f * h_sc, -0.018f * h_sc}, 0.00082f * r_sc, j_cv, j_th, 0.6f},
                 {t1 + V3{s * 0.048f * h_sc, 0.008f * h_sc, -0.036f * h_sc}, 0.00068f * r_sc, j_th, j_cv, 0.7f}}, 16, 6, true, true, true);
    ctx.emit_cn({{bs_medulla + V3{s * 0.006f * h_sc, 0.002f * h_sc, 0.006f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
                 {c1 + V3{s * 0.022f * h_sc, 0.012f * h_sc, 0.008f * h_sc}, 0.00092f * r_sc, j_cr, j_cv, 0.6f},
                 {c3 + V3{s * 0.026f * h_sc, 0.010f * h_sc, 0.024f * h_sc}, 0.00088f * r_sc, j_cv, j_cr, 0.5f},
                 {jaw_c + V3{s * 0.012f * h_sc, -0.010f * h_sc, 0.018f * h_sc}, 0.00074f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false);

    // CN X: Complete Vagus Nerve + Asymmetric RLN + Cardiac Plexus
    const V3 vag_nod = c1 + V3{s * 0.030f * h_sc, 0.004f * h_sc, 0.004f * h_sc};
    const V3 vag_c3  = c3 + V3{s * 0.029f * h_sc, 0.004f * h_sc, 0.018f * h_sc};
    const V3 vag_c6  = c6 + V3{s * 0.027f * h_sc, 0.0f, 0.017f * h_sc};
    V3 vag_t1        = t1_ant + V3{s * 0.025f * h_sc, 0.002f * h_sc, 0.014f * h_sc};
    vag_t1.z = std::min(vag_t1.z, ctx.max_retrostern_z - 0.006f * h_sc);
    const V3 vag_t4  = t4_ant + V3{s * 0.018f * h_sc, 0.0f, 0.008f * h_sc};
    const V3 vag_t8  = t8_ant + V3{s * 0.006f * h_sc, 0.0f, (si == 0 ? 0.016f : 0.006f) * h_sc};
    const V3 vag_cel = (si == 0) ? ctx.celiac_l : ctx.celiac_r;

    ctx.emit_gang(vag_nod, V3{0.0f, 1.0f, 0.0f}, 0.0024f * r_sc, 0.0056f * r_sc, 0.0022f * r_sc, j_cr, j_cv, 0.6f);
    if (ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax) {
      ctx.emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
                   {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
                   {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
                   {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
                   {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
                   {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f},
                   {vag_t4, 0.00135f * r_sc, j_th, j_th, 1.0f},
                   {vag_t8, 0.00125f * r_sc, j_th, j_th, 1.0f},
                   {vag_cel, 0.00110f * r_sc, j_lu, j_th, 0.6f}}, 36, 7, true, true, true);

      const V3 lar_t = c6 + V3{s * 0.011f * h_sc, 0.012f * h_sc, 0.030f * h_sc};
      if (si == 0) {
        ctx.emit_cn({{vag_t4, 0.00085f * r_sc, j_th, j_th, 1.0f},
                     {ctx.ao_arch_under, 0.00082f * r_sc, j_th, j_th, 1.0f},
                     {t1_ant + V3{+0.011f * h_sc, 0.004f * h_sc, 0.016f * h_sc}, 0.00078f * r_sc, j_th, j_cv, 0.5f},
                     {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 16, 6, true, true, true);
      } else {
        const V3 r_subc_under = lerp3(vag_t1, ctx.rib1_nerve_hub[1], 0.35f) + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
        ctx.emit_cn({{vag_t1, 0.00085f * r_sc, j_th, j_cv, 0.6f},
                     {r_subc_under, 0.00080f * r_sc, j_th, j_cv, 0.6f},
                     {t1_ant + V3{-0.011f * h_sc, 0.008f * h_sc, 0.016f * h_sc}, 0.00075f * r_sc, j_cv, j_th, 0.6f},
                     {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 14, 6, true, true, true);
      }

      V3 card_t = lerp3(t4_ant, ctx.stern_bot, 0.45f) + V3{s * 0.010f * h_sc, 0.048f * h_sc, 0.010f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_HeartMyocardium", card_t, 0.055f * h_sc, sn)) {
        card_t = sn;
        ctx.res.bridged_live_heart_vagus = true;
      }
      ctx.emit_cn({{vag_t4, 0.00082f * r_sc, j_th, j_th, 1.0f},
                   {lerp3(vag_t4, card_t, 0.52f), 0.00076f * r_sc, j_th, j_th, 1.0f},
                   {card_t, 0.00068f * r_sc, j_th, j_th, 1.0f}}, 10, 5, true, true, true);
    } else {
      ctx.emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
                   {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
                   {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
                   {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
                   {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
                   {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f}}, 18, 7, true, true, true);
    }
  }
}

void build_cervical_brachial_plexus(NervousBuildCtx& ctx) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;
  const V3& c1 = ctx.c1, c3 = ctx.c3, c5 = ctx.c5, c6 = ctx.c6, c7 = ctx.c7, t1 = ctx.t1;
  const V3& head_c = ctx.head_c;

  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
    const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
    const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
    const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

    const V3 r_c2 = ctx.vert_canal("C2", lerp3(c1, c3, 0.5f)) + V3{s * 0.017f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 r_c3 = c3 + V3{s * 0.018f * h_sc, 0.0f, 0.003f * h_sc};
    const V3 r_c4 = ctx.vert_canal("C4", lerp3(c3, c5, 0.5f)) + V3{s * 0.019f * h_sc, 0.0f, 0.004f * h_sc};
    const V3 r_c5 = c5 + V3{s * 0.020f * h_sc, 0.0f, 0.004f * h_sc};
    const V3 r_c6 = c6 + V3{s * 0.021f * h_sc, 0.0f, 0.003f * h_sc};
    const V3 r_c7 = c7 + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 r_c8 = lerp3(c7, t1, 0.52f) + V3{s * 0.023f * h_sc, 0.0f, 0.001f * h_sc};
    const V3 r_t1 = t1 + V3{s * 0.023f * h_sc, -0.004f * h_sc, 0.001f * h_sc};

    const std::array<V3, 3> upper_cerv_drg{r_c2, r_c3, r_c4};
    for (const V3& dp : upper_cerv_drg) {
      ctx.emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0022f * r_sc, 0.0034f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
    }
    if (ctx.do_upper_arm) {
      const std::array<V3, 4> lower_cerv_drg{r_c5, r_c6, r_c7, r_c8};
      for (const V3& dp : lower_cerv_drg) {
        ctx.emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0023f * r_sc, 0.0035f * r_sc, 0.0023f * r_sc, j_cv, j_cv, 1.0f);
      }
    }

    const V3 goc_m = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.024f * h_sc, -0.024f * h_sc, -0.082f * h_sc}, 0.0025f);
    const V3 goc_t = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.022f * h_sc, 0.036f * h_sc, -0.072f * h_sc}, 0.0024f);
    ctx.emit_brach({{r_c2, 0.00095f * r_sc, j_cv, j_cr, 0.6f},
                    {c1 + V3{s * 0.024f * h_sc, 0.002f * h_sc, -0.036f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.6f},
                    {goc_m, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
                    {goc_t, 0.00058f * r_sc, j_cr, j_cr, 1.0f}}, 14, 5, false, true, true);

    ctx.emit_brach({{r_c2, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
                    {c3 + V3{s * 0.034f * h_sc, -0.006f * h_sc, 0.024f * h_sc}, 0.00078f * r_sc, j_cv, j_cv, 1.0f},
                    {c5 + V3{s * 0.026f * h_sc, 0.0f, 0.030f * h_sc}, 0.00075f * r_sc, j_cv, j_cv, 1.0f},
                    {r_c3, 0.00080f * r_sc, j_cv, j_cv, 1.0f}}, 12, 5, true, true, true);

    const V3 phr_hub = c5 + V3{s * 0.036f * h_sc, 0.004f * h_sc, 0.012f * h_sc};
    ctx.emit_brach({{r_c3, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    ctx.emit_brach({{r_c4, 0.00095f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00105f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    ctx.emit_brach({{r_c5, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    if (ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax) {
      V3 phr_in = ctx.t1_ant + V3{s * 0.038f * h_sc, 0.0f, 0.012f * h_sc};
      phr_in.z = std::min(phr_in.z, ctx.max_retrostern_z - 0.004f * h_sc);
      const V3 phr_pc = lerp3(ctx.t8_ant, ctx.stern_bot, 0.50f) + V3{s * (si == 0 ? 0.056f : 0.044f) * h_sc, 0.036f * h_sc, 0.012f * h_sc};
      V3 phr_di = lerp3(ctx.t12_ant, ctx.stern_bot, 0.56f) + V3{s * 0.064f * h_sc, 0.022f * h_sc, 0.014f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Diaphragm", phr_di, 0.065f * h_sc, sn)) {
        phr_di = sn;
        ctx.res.bridged_live_diaphragm = true;
      }
      ctx.emit_brach({{phr_hub, 0.00112f * r_sc, j_cv, j_cv, 1.0f},
                      {phr_in, 0.00110f * r_sc, j_th, j_cv, 0.6f},
                      {phr_pc, 0.00108f * r_sc, j_th, j_th, 1.0f},
                      {phr_di, 0.00100f * r_sc, j_th, j_th, 1.0f}}, 24, 6, true, true, true);
    }

    if (!ctx.do_upper_arm) continue;

    const V3 p_sh{ctx.rig.joints[j_arm].pivot[0], ctx.rig.joints[j_arm].pivot[1], ctx.rig.joints[j_arm].pivot[2]};
    const V3 p_el{ctx.rig.joints[j_fore].pivot[0], ctx.rig.joints[j_fore].pivot[1], ctx.rig.joints[j_fore].pivot[2]};
    const V3 p_wr{ctx.rig.joints[j_hand].pivot[0], ctx.rig.joints[j_hand].pivot[1], ctx.rig.joints[j_hand].pivot[2]};

    const PartBBox* bb_clav = ctx.get_bb(std::string("Clavicula") + suf);
    const PartBBox* bb_rad  = ctx.get_bb(std::string("Radius") + suf);
    const PartBBox* bb_uln  = ctx.get_bb(std::string("Ulna") + suf);
    const PartBBox* bb_hm1  = ctx.get_bb(std::string("HandMeta1") + suf);
    const PartBBox* bb_hm3  = ctx.get_bb(std::string("HandMeta3") + suf);
    const PartBBox* bb_hm5  = ctx.get_bb(std::string("HandMeta5") + suf);

    const V3 arm_down  = norm3(p_el - p_sh);
    const V3 fore_down = norm3(p_wr - p_el);
    V3 fore_rad = (bb_rad && bb_uln) ? norm3(bb_rad->ctr - bb_uln->ctr) : V3{s * 0.4f, 0.0f, 0.9f};
    fore_rad = norm3(fore_rad - fore_down * dot3(fore_rad, fore_down));
    V3 fore_ant = norm3(cross3(fore_rad, fore_down) * s);
    if (fore_ant.z < 0.0f && std::fabs(fore_ant.z) > 0.25f) fore_ant = fore_ant * -1.0f;
    V3 arm_med = norm3(V3{-s, 0.0f, 0.0f} - arm_down * dot3(V3{-s, 0.0f, 0.0f}, arm_down));
    V3 arm_ant = norm3(V3{0.0f, 0.0f, 1.0f} - arm_down * dot3(V3{0.0f, 0.0f, 1.0f}, arm_down));

    const V3 hm3_c = bb_hm3 ? bb_hm3->ctr : (p_wr + fore_down * (0.068f * h_sc));
    const V3 h_dist = norm3(hm3_c - p_wr);
    V3 h_rad = (bb_hm1 && bb_hm5) ? norm3(bb_hm1->ctr - bb_hm5->ctr) : fore_rad;
    h_rad = norm3(h_rad - h_dist * dot3(h_rad, h_dist));
    V3 h_palm = norm3(cross3(h_rad, h_dist) * s);
    if (dot3(h_palm, V3{-s * 0.65f, 0.0f, 0.76f}) < 0.0f) h_palm = h_palm * -1.0f;

    const V3 bp_hub = ctx.rib1_nerve_hub[static_cast<size_t>(si)];
    const V3 tr_sup = lerp3(r_c5, bp_hub, 0.56f) + V3{0.0f, 0.012f * h_sc, -0.002f * h_sc};
    const V3 tr_mid = lerp3(r_c7, bp_hub, 0.58f) + V3{0.0f, 0.002f * h_sc, -0.003f * h_sc};
    const V3 tr_inf = lerp3(r_t1, bp_hub, 0.60f) + V3{0.0f, -0.008f * h_sc, -0.002f * h_sc};

    const V3 ax_ctr = bb_clav
        ? V3{lerp3(bp_hub, p_sh, 0.58f).x, bb_clav->bmin.y - 0.025f * h_sc, p_sh.z + 0.012f * h_sc}
        : (p_sh + V3{-s * 0.044f * h_sc, -0.025f * h_sc, 0.012f * h_sc});
    const V3 cord_lat  = ax_ctr + V3{s * 0.007f * h_sc, 0.006f * h_sc, 0.006f * h_sc};
    const V3 cord_post = ax_ctr + V3{0.0f, 0.002f * h_sc, -0.009f * h_sc};
    const V3 cord_med  = ax_ctr + V3{-s * 0.008f * h_sc, -0.006f * h_sc, 0.004f * h_sc};

    ctx.emit_brach({{r_c5, 0.0018f * r_sc, j_cv, j_sh, 0.7f}, {tr_sup, 0.0023f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{r_c6, 0.0019f * r_sc, j_cv, j_sh, 0.7f}, {tr_sup, 0.0023f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{r_c7, 0.0021f * r_sc, j_cv, j_sh, 0.7f}, {tr_mid, 0.0022f * r_sc, j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{r_c8, 0.0019f * r_sc, j_cv, j_sh, 0.6f}, {tr_inf, 0.0023f * r_sc, j_sh, j_th, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{r_t1, 0.0018f * r_sc, j_th, j_sh, 0.6f}, {tr_inf, 0.0023f * r_sc, j_sh, j_th, 0.6f}}, 8, 6, true, true, true);

    ctx.emit_brach({{tr_sup, 0.0020f * r_sc, j_sh, j_sh, 1.0f}, {cord_lat, 0.0022f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{tr_mid, 0.0018f * r_sc, j_sh, j_sh, 1.0f}, {cord_lat, 0.0020f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{tr_sup, 0.0017f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{tr_mid, 0.0018f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{tr_inf, 0.0017f * r_sc, j_sh, j_sh, 1.0f}, {cord_post, 0.0024f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);
    ctx.emit_brach({{tr_inf, 0.0020f * r_sc, j_sh, j_sh, 1.0f}, {cord_med, 0.0022f * r_sc, j_sh, j_arm, 0.6f}}, 8, 6, true, true, true);

    ctx.emit_brach({{tr_sup, 0.0011f * r_sc, j_sh, j_sh, 1.0f},
                    {p_sh + V3{-s * 0.036f * h_sc, 0.016f * h_sc, -0.048f * h_sc}, 0.00095f * r_sc, j_sh, j_sh, 1.0f}}, 10, 5);
    ctx.emit_brach({{tr_mid, 0.0010f * r_sc, j_sh, j_th, 0.5f},
                    {ax_ctr + V3{-s * 0.012f * h_sc, -0.068f * h_sc, -0.018f * h_sc}, 0.00090f * r_sc, j_th, j_th, 1.0f},
                    {ax_ctr + V3{-s * 0.016f * h_sc, -0.150f * h_sc, -0.006f * h_sc}, 0.00075f * r_sc, j_th, j_th, 1.0f}}, 14, 5);

    const std::string hum_nm = std::string("Humerus") + suf;
    const V3 hum_neck_c = p_sh + arm_down * (0.036f * h_sc);
    const V3 ax_post = ctx.hug_surface(hum_nm, hum_neck_c, hum_neck_c - arm_ant * (0.022f * h_sc), 0.0032f);
    const V3 ax_lat  = ctx.hug_surface(hum_nm, hum_neck_c, hum_neck_c - arm_med * (0.018f * h_sc) - arm_ant * (0.006f * h_sc), 0.0032f);
    ctx.emit_brach({{cord_post, 0.0015f * r_sc, j_sh, j_arm, 0.6f},
                    {ax_post, 0.0013f * r_sc, j_arm, j_sh, 0.7f},
                    {ax_lat, 0.00095f * r_sc, j_arm, j_arm, 1.0f}}, 14, 6, true, true, true);

    ctx.emit_brach({{cord_lat, 0.00155f * r_sc, j_sh, j_arm, 0.6f},
                    {lerp3(p_sh, p_el, 0.36f) + arm_ant * (0.022f * h_sc) + arm_med * (0.004f * h_sc), 0.00135f * r_sc, j_arm, j_arm, 1.0f},
                    {p_el + fore_rad * (0.020f * h_sc) + fore_ant * (0.018f * h_sc), 0.00105f * r_sc, j_fore, j_arm, 0.6f},
                    {lerp3(p_el, p_wr, 0.66f) + fore_rad * (0.018f * h_sc) + fore_ant * (0.014f * h_sc), 0.00075f * r_sc, j_fore, j_fore, 1.0f}},
                   18, 6, true, true, true);

    const V3 med_m   = lerp3(p_sh, p_el, 0.16f) + arm_med * (0.023f * h_sc) + arm_ant * (0.014f * h_sc);
    const V3 med_el  = p_el + fore_down * (0.014f * h_sc) - fore_rad * (0.008f * h_sc) + fore_ant * (0.021f * h_sc);
    const V3 med_mid = lerp3(p_el, p_wr, 0.50f) + fore_ant * (0.015f * h_sc);
    const V3 med_ct  = p_wr + fore_ant * (0.013f * h_sc);
    const V3 med_pm  = hm3_c - h_dist * (0.014f * h_sc) + h_palm * (0.013f * h_sc);
    ctx.emit_brach({{cord_lat, 0.0017f * r_sc, j_sh, j_arm, 0.6f}, {med_m, 0.0021f * r_sc, j_arm, j_sh, 0.8f}}, 8, 6, true, true, true);
    ctx.emit_brach({{cord_med, 0.0017f * r_sc, j_sh, j_arm, 0.6f}, {med_m, 0.0021f * r_sc, j_arm, j_sh, 0.8f}}, 8, 6, true, true, true);
    ctx.emit_brach({{med_m, 0.00215f * r_sc, j_arm, j_arm, 1.0f},
                    {lerp3(p_sh, p_el, 0.54f) + arm_med * (0.020f * h_sc) + arm_ant * (0.013f * h_sc), 0.0020f * r_sc, j_arm, j_arm, 1.0f},
                    {med_el, 0.0019f * r_sc, j_fore, j_arm, 0.5f},
                    {med_mid, 0.00175f * r_sc, j_fore, j_fore, 1.0f},
                    {med_ct, 0.00170f * r_sc, j_fore, j_hand, 0.5f},
                    {med_pm, 0.00150f * r_sc, j_hand, j_hand, 1.0f}}, 30, 7, true, true, true);
    for (int d = 1; d <= 3; ++d) {
      const PartBBox* bm = ctx.get_bb("HandMeta" + std::to_string(d) + suf);
      const PartBBox* bp = ctx.get_bb("HandProxP" + std::to_string(d) + suf);
      const PartBBox* bd = ctx.get_bb("HandDistP" + std::to_string(d) + suf);
      const V3 p1 = bp ? (bp->ctr + h_palm * (0.0042f * h_sc)) : (med_pm + h_dist * (0.040f * h_sc));
      const V3 p2 = bd ? (bd->ctr + h_palm * (0.0032f * h_sc)) : (p1 + h_dist * (0.036f * h_sc));
      const V3 pm_mid = bm ? (bm->ctr + h_palm * (0.0052f * h_sc)) : lerp3(med_pm, p1, 0.5f);
      ctx.emit_brach({{med_pm, 0.00086f * r_sc, j_hand, j_hand, 1.0f},
                      {pm_mid, 0.00076f * r_sc, j_hand, j_hand, 1.0f},
                      {p1, 0.00064f * r_sc, j_hand, j_hand, 1.0f},
                      {p2, 0.00044f * r_sc, j_hand, j_hand, 1.0f}}, 11, 5, true, true, true);
    }

    const V3 uln_cub = p_el - fore_rad * (0.024f * h_sc) - fore_ant * (0.015f * h_sc);
    const V3 uln_mid = lerp3(p_el, p_wr, 0.50f) - fore_rad * (0.018f * h_sc) + fore_ant * (0.010f * h_sc);
    const V3 uln_guy = p_wr - fore_rad * (0.016f * h_sc) + fore_ant * (0.011f * h_sc);
    const V3 uln_pm  = uln_guy + h_dist * (0.030f * h_sc) + h_palm * (0.008f * h_sc);
    ctx.emit_brach({{cord_med, 0.0019f * r_sc, j_sh, j_arm, 0.6f},
                    {lerp3(p_sh, p_el, 0.45f) + arm_med * (0.021f * h_sc) - arm_ant * (0.005f * h_sc), 0.0018f * r_sc, j_arm, j_arm, 1.0f},
                    {uln_cub, 0.00175f * r_sc, j_fore, j_arm, 0.5f},
                    {uln_mid, 0.00160f * r_sc, j_fore, j_fore, 1.0f},
                    {uln_guy, 0.00145f * r_sc, j_fore, j_hand, 0.5f},
                    {uln_pm, 0.00115f * r_sc, j_hand, j_hand, 1.0f}}, 30, 7, true, true, true);
    for (int d = 4; d <= 5; ++d) {
      const PartBBox* bp = ctx.get_bb("HandProxP" + std::to_string(d) + suf);
      const PartBBox* bd = ctx.get_bb("HandDistP" + std::to_string(d) + suf);
      const V3 p1 = bp ? (bp->ctr + h_palm * (0.0046f * h_sc)) : (uln_pm + h_dist * (0.036f * h_sc));
      const V3 p2 = bd ? (bd->ctr + h_palm * (0.0034f * h_sc)) : (p1 + h_dist * (0.034f * h_sc));
      ctx.emit_brach({{uln_pm, 0.00080f * r_sc, j_hand, j_hand, 1.0f},
                      {p1, 0.00062f * r_sc, j_hand, j_hand, 1.0f},
                      {p2, 0.00044f * r_sc, j_hand, j_hand, 1.0f}}, 9, 5, true, true, true);
    }

    const V3 arm_c1  = lerp3(p_sh, p_el, 0.36f);
    const V3 arm_c2  = lerp3(p_sh, p_el, 0.64f);
    const V3 rad_sp1 = ctx.hug_surface(hum_nm, arm_c1, arm_c1 + arm_med * (0.006f * h_sc) - arm_ant * (0.020f * h_sc), 0.0034f);
    const V3 rad_sp2 = ctx.hug_surface(hum_nm, arm_c2, arm_c2 - arm_med * (0.018f * h_sc) - arm_ant * (0.012f * h_sc), 0.0034f);
    const V3 rad_el  = p_el + fore_rad * (0.022f * h_sc) + fore_ant * (0.006f * h_sc);
    const V3 rad_srw = p_wr + fore_rad * (0.018f * h_sc) - fore_ant * (0.006f * h_sc);
    ctx.emit_brach({{cord_post, 0.0022f * r_sc, j_sh, j_arm, 0.6f},
                    {rad_sp1, 0.0021f * r_sc, j_arm, j_arm, 1.0f},
                    {rad_sp2, 0.00195f * r_sc, j_arm, j_arm, 1.0f},
                    {rad_el, 0.00180f * r_sc, j_fore, j_arm, 0.5f},
                    {lerp3(p_el, p_wr, 0.52f) + fore_rad * (0.019f * h_sc) + fore_ant * (0.008f * h_sc), 0.00115f * r_sc, j_fore, j_fore, 1.0f},
                    {rad_srw, 0.00095f * r_sc, j_fore, j_hand, 0.5f},
                    {hm3_c + h_rad * (0.014f * h_sc) - h_palm * (0.010f * h_sc), 0.00072f * r_sc, j_hand, j_hand, 1.0f}},
                   32, 7, true, true, true);
    ctx.emit_brach({{rad_el, 0.0013f * r_sc, j_fore, j_fore, 1.0f},
                    {lerp3(p_el, p_wr, 0.45f) + fore_rad * (0.006f * h_sc) - fore_ant * (0.014f * h_sc), 0.00105f * r_sc, j_fore, j_fore, 1.0f},
                    {p_wr - fore_ant * (0.010f * h_sc), 0.00075f * r_sc, j_fore, j_hand, 0.6f}}, 14, 5, true, true, true);
  }
}

}  // namespace bs::anatomy::nervous_detail
