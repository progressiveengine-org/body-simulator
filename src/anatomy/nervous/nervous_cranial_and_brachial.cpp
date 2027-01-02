// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/nervous/nervous_internal.h"

#include <cstring>

#include "core/parallel_for.h"

namespace bs::anatomy::nervous_detail {

void merge_nerve_accums(NerveMeshAccum& dst, const std::vector<const NerveMeshAccum*>& srcs) {
  size_t add_v = 0u;
  size_t add_i = 0u;
  for (const NerveMeshAccum* s : srcs) {
    if (!s || s->mesh.indices.empty()) continue;
    add_v += s->mesh.positions.size() / 3u;
    add_i += s->mesh.indices.size();
  }
  if (add_v == 0u || add_i == 0u) return;

  const size_t base_v = dst.mesh.positions.size() / 3u;
  const size_t base_i = dst.mesh.indices.size();
  const size_t final_v = base_v + add_v;
  const size_t final_i = base_i + add_i;

  dst.mesh.positions.resize(final_v * 3u);
  dst.mesh.normals.resize(final_v * 3u);
  dst.mesh.vertex_ao.resize(final_v);
  dst.mesh.vertex_material.resize(final_v);
  dst.mesh.vertex_joint_id.resize(final_v);
  dst.mesh.vertex_joint_id_b.resize(final_v);
  dst.mesh.vertex_joint_w_a.resize(final_v);
  dst.mesh.indices.resize(final_i);

  size_t cur_v = base_v;
  size_t cur_i = base_i;
  for (const NerveMeshAccum* s : srcs) {
    if (!s || s->mesh.indices.empty()) continue;
    const auto& sm = s->mesh;
    const size_t nv = sm.positions.size() / 3u;
    const size_t ni = sm.indices.size();
    std::memcpy(dst.mesh.positions.data() + cur_v * 3u, sm.positions.data(), nv * 3u * sizeof(float));
    std::memcpy(dst.mesh.normals.data() + cur_v * 3u, sm.normals.data(), nv * 3u * sizeof(float));
    std::memcpy(dst.mesh.vertex_ao.data() + cur_v, sm.vertex_ao.data(), nv * sizeof(uint8_t));
    std::memcpy(dst.mesh.vertex_material.data() + cur_v, sm.vertex_material.data(), nv * sizeof(uint8_t));
    std::memcpy(dst.mesh.vertex_joint_id.data() + cur_v, sm.vertex_joint_id.data(), nv * sizeof(uint8_t));
    std::memcpy(dst.mesh.vertex_joint_id_b.data() + cur_v, sm.vertex_joint_id_b.data(), nv * sizeof(uint8_t));
    std::memcpy(dst.mesh.vertex_joint_w_a.data() + cur_v, sm.vertex_joint_w_a.data(), nv * sizeof(float));
    const uint32_t v_off = static_cast<uint32_t>(cur_v);
    for (size_t k = 0; k < ni; ++k) {
      dst.mesh.indices[cur_i + k] = v_off + sm.indices[k];
    }
    cur_v += nv;
    cur_i += ni;
  }
}

namespace {

inline V3 preclear_hub(V3 p, float radius_m, const BoneSpatialHash* bh) {
  if (bh) {
    (void)bh->push_outside_bones(p, radius_m + 0.0018f);
  }
  return p;
}

struct BrachialSideFrame {
  float s = 1.0f;
  const char* suf = "_L";
  uint8_t j_sh = 0u, j_arm = 0u, j_fore = 0u, j_hand = 0u;
  V3 r_c2{}, r_c3{}, r_c4{}, r_c5{}, r_c6{}, r_c7{}, r_c8{}, r_t1{};
  V3 p_sh{}, p_el{}, p_wr{};
  V3 arm_down{}, fore_down{}, fore_rad{}, fore_ant{}, arm_med{}, arm_ant{};
  V3 hm3_c{}, h_dist{}, h_rad{}, h_palm{};
  V3 tr_sup{}, tr_mid{}, tr_inf{};
  V3 ax_ctr{}, cord_lat{}, cord_post{}, cord_med{};
  V3 med_m{}, med_pm{}, uln_pm{}, rad_el{};
};

BrachialSideFrame compute_brachial_frame(const NervousBuildCtx& ctx, int si) {
  BrachialSideFrame f{};
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const char* suf = (si == 0) ? "_L" : "_R";
  f.s = s;
  f.suf = suf;
  f.j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
  f.j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
  f.j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
  f.j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

  f.r_c2 = ctx.vert_canal("C2", lerp3(ctx.c1, ctx.c3, 0.5f)) + V3{s * 0.017f * h_sc, 0.0f, 0.002f * h_sc};
  f.r_c3 = ctx.c3 + V3{s * 0.018f * h_sc, 0.0f, 0.003f * h_sc};
  f.r_c4 = ctx.vert_canal("C4", lerp3(ctx.c3, ctx.c5, 0.5f)) + V3{s * 0.019f * h_sc, 0.0f, 0.004f * h_sc};
  f.r_c5 = ctx.c5 + V3{s * 0.020f * h_sc, 0.0f, 0.004f * h_sc};
  f.r_c6 = ctx.c6 + V3{s * 0.021f * h_sc, 0.0f, 0.003f * h_sc};
  f.r_c7 = ctx.c7 + V3{s * 0.022f * h_sc, 0.0f, 0.002f * h_sc};
  f.r_c8 = lerp3(ctx.c7, ctx.t1, 0.52f) + V3{s * 0.023f * h_sc, 0.0f, 0.001f * h_sc};
  f.r_t1 = ctx.t1 + V3{s * 0.023f * h_sc, -0.004f * h_sc, 0.001f * h_sc};

  if (!ctx.do_upper_arm) return f;

  f.p_sh = {ctx.rig.joints[f.j_arm].pivot[0],  ctx.rig.joints[f.j_arm].pivot[1],  ctx.rig.joints[f.j_arm].pivot[2]};
  f.p_el = {ctx.rig.joints[f.j_fore].pivot[0], ctx.rig.joints[f.j_fore].pivot[1], ctx.rig.joints[f.j_fore].pivot[2]};
  f.p_wr = {ctx.rig.joints[f.j_hand].pivot[0], ctx.rig.joints[f.j_hand].pivot[1], ctx.rig.joints[f.j_hand].pivot[2]};

  const PartBBox* bb_clav = ctx.get_bb(std::string("Clavicula") + suf);
  const PartBBox* bb_rad  = ctx.get_bb(std::string("Radius") + suf);
  const PartBBox* bb_uln  = ctx.get_bb(std::string("Ulna") + suf);
  const PartBBox* bb_hm1  = ctx.get_bb(std::string("HandMeta1") + suf);
  const PartBBox* bb_hm3  = ctx.get_bb(std::string("HandMeta3") + suf);
  const PartBBox* bb_hm5  = ctx.get_bb(std::string("HandMeta5") + suf);

  f.arm_down  = norm3(f.p_el - f.p_sh);
  f.fore_down = norm3(f.p_wr - f.p_el);
  f.fore_rad = (bb_rad && bb_uln) ? norm3(bb_rad->ctr - bb_uln->ctr) : V3{s * 0.4f, 0.0f, 0.9f};
  f.fore_rad = norm3(f.fore_rad - f.fore_down * dot3(f.fore_rad, f.fore_down));
  f.fore_ant = norm3(cross3(f.fore_rad, f.fore_down) * s);
  if (f.fore_ant.z < 0.0f && std::fabs(f.fore_ant.z) > 0.25f) f.fore_ant = f.fore_ant * -1.0f;
  f.arm_med = norm3(V3{-s, 0.0f, 0.0f} - f.arm_down * dot3(V3{-s, 0.0f, 0.0f}, f.arm_down));
  f.arm_ant = norm3(V3{0.0f, 0.0f, 1.0f} - f.arm_down * dot3(V3{0.0f, 0.0f, 1.0f}, f.arm_down));

  f.hm3_c  = bb_hm3 ? bb_hm3->ctr : (f.p_wr + f.fore_down * (0.068f * h_sc));
  f.h_dist = norm3(f.hm3_c - f.p_wr);
  f.h_rad  = (bb_hm1 && bb_hm5) ? norm3(bb_hm1->ctr - bb_hm5->ctr) : f.fore_rad;
  f.h_rad  = norm3(f.h_rad - f.h_dist * dot3(f.h_rad, f.h_dist));
  f.h_palm = norm3(cross3(f.h_rad, f.h_dist) * s);
  if (dot3(f.h_palm, V3{-s * 0.65f, 0.0f, 0.76f}) < 0.0f) f.h_palm = f.h_palm * -1.0f;

  const V3 bp_hub = ctx.rib1_nerve_hub[static_cast<size_t>(si)];
  f.tr_sup = preclear_hub(lerp3(f.r_c5, bp_hub, 0.56f) + V3{0.0f, 0.012f * h_sc, -0.002f * h_sc}, 0.0023f * r_sc, ctx.bh_ptr);
  f.tr_mid = preclear_hub(lerp3(f.r_c7, bp_hub, 0.58f) + V3{0.0f, 0.002f * h_sc, -0.003f * h_sc}, 0.0022f * r_sc, ctx.bh_ptr);
  f.tr_inf = preclear_hub(lerp3(f.r_t1, bp_hub, 0.60f) + V3{0.0f, -0.008f * h_sc, -0.002f * h_sc}, 0.0023f * r_sc, ctx.bh_ptr);

  f.ax_ctr = bb_clav
      ? V3{lerp3(bp_hub, f.p_sh, 0.58f).x, bb_clav->bmin.y - 0.025f * h_sc, f.p_sh.z + 0.012f * h_sc}
      : (f.p_sh + V3{-s * 0.044f * h_sc, -0.025f * h_sc, 0.012f * h_sc});
  f.cord_lat  = preclear_hub(f.ax_ctr + V3{s * 0.007f * h_sc, 0.006f * h_sc, 0.006f * h_sc}, 0.0022f * r_sc, ctx.bh_ptr);
  f.cord_post = preclear_hub(f.ax_ctr + V3{0.0f, 0.002f * h_sc, -0.009f * h_sc}, 0.0024f * r_sc, ctx.bh_ptr);
  f.cord_med  = preclear_hub(f.ax_ctr + V3{-s * 0.008f * h_sc, -0.006f * h_sc, 0.004f * h_sc}, 0.0022f * r_sc, ctx.bh_ptr);

  f.med_m  = preclear_hub(lerp3(f.p_sh, f.p_el, 0.16f) + f.arm_med * (0.023f * h_sc) + f.arm_ant * (0.014f * h_sc),
                          0.00215f * r_sc, ctx.bh_ptr);
  f.med_pm = preclear_hub(f.hm3_c - f.h_dist * (0.014f * h_sc) + f.h_palm * (0.013f * h_sc),
                          0.00150f * r_sc, ctx.bh_ptr);
  const V3 uln_guy = f.p_wr - f.fore_rad * (0.016f * h_sc) + f.fore_ant * (0.011f * h_sc);
  f.uln_pm = preclear_hub(uln_guy + f.h_dist * (0.030f * h_sc) + f.h_palm * (0.008f * h_sc),
                          0.00115f * r_sc, ctx.bh_ptr);
  f.rad_el = preclear_hub(f.p_el + f.fore_rad * (0.022f * h_sc) + f.fore_ant * (0.006f * h_sc),
                          0.00180f * r_sc, ctx.bh_ptr);
  return f;
}

}  // namespace

void run_cranial_task_group(
    const NervousBuildCtx& ctx,
    int si,
    int group_id,
    NerveMeshAccum& out_cn,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes,
    bool& out_bridged_heart) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float s = (si == 0) ? 1.0f : -1.0f;
  const uint8_t j_lu = ctx.j_lu, j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;
  const V3& head_c = ctx.head_c;
  const V3& jaw_c = ctx.jaw_c;
  const V3& bs_midbrain = ctx.bs_midbrain;
  const V3& bs_pons = ctx.bs_pons;
  const V3& bs_medulla = ctx.bs_medulla;
  const V3& c1 = ctx.c1, c3 = ctx.c3, c5 = ctx.c5, c6 = ctx.c6, t1 = ctx.t1;
  const V3& t1_ant = ctx.t1_ant, t4_ant = ctx.t4_ant, t8_ant = ctx.t8_ant;

  auto emit_cn = [&](const std::vector<NerveCtrl>& c, int rings, int segs,
                     bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(out_cn, c, rings, segs, bone_clr, ctx.bh_ptr, out_pushes, p0, p1);
    ++out_trunks;
  };
  auto emit_gang = [&](const V3& ctr, const V3& axis, float rx, float ry, float rz,
                       uint8_t ja, uint8_t jb, float wa) {
    if (!ctx.do_gang) return;
    append_ganglion_node(out_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++out_ganglia;
  };

  if (group_id == 0) {
    // CN I: Olfactory Tract & Bulb with smooth ventral frontal curve
    const V3 olf_tr = head_c + V3{s * 0.006f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
    const V3 olf_bl = head_c + V3{s * 0.005f * h_sc, -0.009f * h_sc, 0.056f * h_sc};
    const V3 olf_md = lerp3(olf_tr, olf_bl, 0.52f) + V3{0.0f, -0.0012f * h_sc, 0.0f};
    emit_cn({{olf_tr, 0.00100f * r_sc, j_cr, j_cr, 1.0f},
             {olf_md, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
             {olf_bl, 0.00165f * r_sc, j_cr, j_cr, 1.0f}}, 10, 7, false);

    // CN II: Optic Chiasm -> Optic Nerve
    const V3 opt_ch = head_c + V3{s * 0.005f * h_sc, -0.018f * h_sc, 0.018f * h_sc};
    const V3 opt_gl = head_c + V3{s * 0.030f * h_sc, -0.016f * h_sc, 0.058f * h_sc};
    emit_cn({{opt_ch, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
             {lerp3(opt_ch, opt_gl, 0.5f), 0.0018f * r_sc, j_cr, j_cr, 1.0f},
             {opt_gl, 0.0019f * r_sc, j_cr, j_cr, 1.0f}}, 10, 8, false);

    // CN III, IV, VI -> Superior Orbital Fissure
    const V3 sof_p = head_c + V3{s * 0.024f * h_sc, -0.018f * h_sc, 0.044f * h_sc};
    emit_cn({{bs_midbrain + V3{s * 0.005f * h_sc, -0.004f * h_sc, 0.008f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
             {head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.022f * h_sc}, 0.0010f * r_sc, j_cr, j_cr, 1.0f},
             {sof_p + V3{0.0f, 0.004f * h_sc, 0.008f * h_sc}, 0.0009f * r_sc, j_cr, j_cr, 1.0f}}, 9, 6, false);
    emit_cn({{bs_midbrain + V3{s * 0.008f * h_sc, -0.002f * h_sc, -0.008f * h_sc}, 0.00055f * r_sc, j_cr, j_cr, 1.0f},
             {head_c + V3{s * 0.018f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.00050f * r_sc, j_cr, j_cr, 1.0f},
             {sof_p + V3{0.0f, 0.007f * h_sc, 0.006f * h_sc}, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);
    emit_cn({{bs_pons + V3{s * 0.005f * h_sc, -0.010f * h_sc, 0.010f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
             {head_c + V3{s * 0.015f * h_sc, -0.024f * h_sc, 0.016f * h_sc}, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
             {sof_p + V3{s * 0.004f * h_sc, -0.002f * h_sc, 0.008f * h_sc}, 0.00062f * r_sc, j_cr, j_cr, 1.0f}}, 9, 5, false);
    return;
  }

  if (group_id == 1) {
    // CN V: Trigeminal Root -> Gasserian Ganglion -> V1, V2, V3 + Lingual
    const V3 cn5_root = bs_pons + V3{s * 0.014f * h_sc, 0.002f * h_sc, 0.006f * h_sc};
    const V3 cn5_gang = head_c + V3{s * 0.022f * h_sc, -0.028f * h_sc, 0.008f * h_sc};
    emit_cn({{cn5_root, 0.0021f * r_sc, j_cr, j_cr, 1.0f},
             {cn5_gang, 0.0024f * r_sc, j_cr, j_cr, 1.0f}}, 7, 7, false);
    emit_gang(cn5_gang, V3{0.0f, 0.2f, 1.0f}, 0.0046f * r_sc, 0.0062f * r_sc, 0.0032f * r_sc, j_cr, j_cr, 1.0f);

    const V3 v1_so = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.025f * h_sc, 0.006f * h_sc, 0.082f * h_sc}, 0.0026f);
    const V3 v1_md = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.032f * h_sc, 0.078f * h_sc}, 0.0025f);
    const V3 v1_fr = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, 0.056f * h_sc, 0.068f * h_sc}, 0.0024f);
    emit_cn({{cn5_gang, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
             {head_c + V3{s * 0.022f * h_sc, -0.012f * h_sc, 0.044f * h_sc}, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
             {v1_so, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
             {v1_md, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
             {v1_fr, 0.00064f * r_sc, j_cr, j_cr, 1.0f}}, 16, 6, false, true, true);

    const V3 v2_io = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.030f * h_sc, -0.034f * h_sc, 0.076f * h_sc}, 0.0030f);
    const V3 v2_md = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.026f * h_sc, -0.046f * h_sc, 0.079f * h_sc}, 0.0028f);
    const V3 v2_lp = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.019f * h_sc, -0.056f * h_sc, 0.081f * h_sc}, 0.0025f);
    emit_cn({{cn5_gang, 0.0015f * r_sc, j_cr, j_cr, 1.0f},
             {head_c + V3{s * 0.025f * h_sc, -0.032f * h_sc, 0.036f * h_sc}, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
             {v2_io, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
             {v2_md, 0.00088f * r_sc, j_cr, j_cr, 1.0f},
             {v2_lp, 0.00068f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);

    const V3 v3_ov  = head_c + V3{s * 0.028f * h_sc, -0.044f * h_sc, 0.006f * h_sc};
    const V3 v3_ram = jaw_c + V3{s * 0.040f * h_sc, 0.002f * h_sc, -0.006f * h_sc};
    const V3 v3_mnt = ctx.hug_surface("Jaw", jaw_c, jaw_c + V3{s * 0.022f * h_sc, -0.022f * h_sc, 0.042f * h_sc}, 0.0026f);
    emit_cn({{cn5_gang, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
             {v3_ov, 0.0016f * r_sc, j_cr, j_cr, 1.0f},
             {v3_ram, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
             {v3_mnt, 0.00085f * r_sc, j_cr, j_cr, 1.0f}}, 14, 6, false, true, true);
    emit_cn({{v3_ov, 0.0011f * r_sc, j_cr, j_cr, 1.0f},
             {jaw_c + V3{s * 0.022f * h_sc, -0.004f * h_sc, 0.004f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
             {jaw_c + V3{s * 0.008f * h_sc, 0.002f * h_sc, 0.024f * h_sc}, 0.00072f * r_sc, j_cr, j_cr, 1.0f}}, 10, 5, false);
    return;
  }

  if (group_id == 2) {
    // CN VII & VIII: Vestibulocochlear + Facial Trunk & Pes Anserinus 5 Branches
    const V3 cpa_p  = bs_pons + V3{s * 0.016f * h_sc, -0.010f * h_sc, -0.004f * h_sc};
    const V3 iam_p  = head_c + V3{s * 0.036f * h_sc, -0.040f * h_sc, -0.012f * h_sc};
    const V3 smf_p  = head_c + V3{s * 0.048f * h_sc, -0.056f * h_sc, -0.012f * h_sc};
    const V3 pes_p  = ctx.hug_surface("Jaw", jaw_c, head_c + V3{s * 0.058f * h_sc, -0.058f * h_sc, 0.006f * h_sc}, 0.0040f);
    emit_cn({{cpa_p + V3{0.0f, -0.002f * h_sc, -0.003f * h_sc}, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
             {iam_p + V3{s * 0.005f * h_sc, -0.002f * h_sc, -0.002f * h_sc}, 0.00110f * r_sc, j_cr, j_cr, 1.0f}}, 8, 6, false);
    emit_cn({{cpa_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
             {iam_p, 0.00110f * r_sc, j_cr, j_cr, 1.0f},
             {smf_p, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
             {pes_p, 0.00120f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false, true, true);

    const V3 f7_tm0 = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.066f * h_sc, -0.016f * h_sc, 0.024f * h_sc}, 0.0030f);
    const V3 f7_tmp = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.054f * h_sc, 0.024f * h_sc, 0.048f * h_sc}, 0.0028f);
    const V3 f7_zm1 = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, -0.034f * h_sc, 0.032f * h_sc}, 0.0032f);
    const V3 f7_zyg = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.050f * h_sc, -0.022f * h_sc, 0.060f * h_sc}, 0.0032f);
    const V3 f7_bm1 = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.050f * h_sc, 0.004f * h_sc, 0.022f * h_sc}, 0.0042f);
    const V3 f7_buc = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.042f * h_sc, -0.054f * h_sc, 0.068f * h_sc}, 0.0036f);
    const V3 f7_mm1 = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.046f * h_sc, -0.024f * h_sc, 0.008f * h_sc}, 0.0036f);
    const V3 f7_mmd = ctx.hug_surface("Jaw",  jaw_c,  jaw_c  + V3{s * 0.032f * h_sc, -0.026f * h_sc, 0.034f * h_sc}, 0.0034f);
    const V3 f7_cer = c3 + V3{s * 0.036f * h_sc, -0.008f * h_sc, 0.024f * h_sc};
    emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
             {f7_tm0, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
             {f7_tmp, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
             {f7_zm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
             {f7_zyg, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    emit_cn({{pes_p, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
             {f7_bm1, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
             {f7_buc, 0.00050f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    emit_cn({{pes_p, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
             {f7_mm1, 0.00060f * r_sc, j_cr, j_cr, 1.0f},
             {f7_mmd, 0.00048f * r_sc, j_cr, j_cr, 1.0f}}, 12, 5, false, true, true);
    emit_cn({{pes_p, 0.00068f * r_sc, j_cr, j_cv, 0.6f}, {f7_cer, 0.00046f * r_sc, j_cv, j_cv, 1.0f}}, 8, 5, true, true, true);
    return;
  }

  // Group 3: CN IX, XI, XII + CN X Complete Vagus Nerve + Asymmetric RLN + Cardiac Plexus
  const V3 jug_f = c1 + V3{s * 0.032f * h_sc, 0.020f * h_sc, 0.000f * h_sc};
  emit_cn({{bs_medulla + V3{s * 0.010f * h_sc, 0.008f * h_sc, 0.002f * h_sc}, 0.00075f * r_sc, j_cr, j_cr, 1.0f},
           {jug_f, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
           {jaw_c + V3{s * 0.024f * h_sc, -0.014f * h_sc, -0.008f * h_sc}, 0.00060f * r_sc, j_cr, j_cv, 0.7f}}, 10, 5, false);
  emit_cn({{c3 + V3{s * 0.010f * h_sc, 0.0f, -0.004f * h_sc}, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
           {bs_medulla + V3{s * 0.011f * h_sc, -0.004f * h_sc, -0.002f * h_sc}, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
           {jug_f + V3{s * 0.003f * h_sc, -0.002f * h_sc, -0.003f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.5f},
           {c5 + V3{s * 0.038f * h_sc, -0.002f * h_sc, -0.018f * h_sc}, 0.00082f * r_sc, j_cv, j_th, 0.6f},
           {t1 + V3{s * 0.048f * h_sc, 0.008f * h_sc, -0.036f * h_sc}, 0.00068f * r_sc, j_th, j_cv, 0.7f}}, 16, 6, true, true, true);
  emit_cn({{bs_medulla + V3{s * 0.006f * h_sc, 0.002f * h_sc, 0.006f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
           {c1 + V3{s * 0.022f * h_sc, 0.012f * h_sc, 0.008f * h_sc}, 0.00092f * r_sc, j_cr, j_cv, 0.6f},
           {c3 + V3{s * 0.026f * h_sc, 0.010f * h_sc, 0.024f * h_sc}, 0.00088f * r_sc, j_cv, j_cr, 0.5f},
           {jaw_c + V3{s * 0.012f * h_sc, -0.010f * h_sc, 0.018f * h_sc}, 0.00074f * r_sc, j_cr, j_cr, 1.0f}}, 12, 6, false);

  const V3 vag_nod = c1 + V3{s * 0.030f * h_sc, 0.004f * h_sc, 0.004f * h_sc};
  const V3 vag_c3  = c3 + V3{s * 0.029f * h_sc, 0.004f * h_sc, 0.018f * h_sc};
  const V3 vag_c6  = c6 + V3{s * 0.027f * h_sc, 0.0f, 0.017f * h_sc};
  V3 vag_t1        = t1_ant + V3{s * 0.025f * h_sc, 0.002f * h_sc, 0.014f * h_sc};
  vag_t1.z = std::min(vag_t1.z, ctx.max_retrostern_z - 0.006f * h_sc);
  vag_t1 = preclear_hub(vag_t1, 0.00140f * r_sc, ctx.bh_ptr);
  const V3 vag_t4  = preclear_hub(t4_ant + V3{s * 0.018f * h_sc, 0.0f, 0.008f * h_sc}, 0.00135f * r_sc, ctx.bh_ptr);
  const V3 vag_t8  = t8_ant + V3{s * 0.006f * h_sc, 0.0f, (si == 0 ? 0.016f : 0.006f) * h_sc};
  const V3 vag_cel = (si == 0) ? ctx.celiac_l : ctx.celiac_r;

  emit_gang(vag_nod, V3{0.0f, 1.0f, 0.0f}, 0.0024f * r_sc, 0.0056f * r_sc, 0.0022f * r_sc, j_cr, j_cv, 0.6f);
  if (ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax) {
    emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
             {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
             {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
             {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
             {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
             {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f},
             {vag_t4, 0.00135f * r_sc, j_th, j_th, 1.0f},
             {vag_t8, 0.00125f * r_sc, j_th, j_th, 1.0f},
             {vag_cel, 0.00110f * r_sc, j_lu, j_th, 0.6f}}, 36, 8, true, true, true);

    const V3 lar_t = c6 + V3{s * 0.011f * h_sc, 0.012f * h_sc, 0.030f * h_sc};
    if (si == 0) {
      emit_cn({{vag_t4, 0.00085f * r_sc, j_th, j_th, 1.0f},
               {ctx.ao_arch_under, 0.00082f * r_sc, j_th, j_th, 1.0f},
               {t1_ant + V3{+0.011f * h_sc, 0.004f * h_sc, 0.016f * h_sc}, 0.00078f * r_sc, j_th, j_cv, 0.5f},
               {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 16, 6, true, true, true);
    } else {
      const V3 r_subc_under = lerp3(vag_t1, ctx.rib1_nerve_hub[1], 0.35f) + V3{0.0f, -0.008f * h_sc, -0.004f * h_sc};
      emit_cn({{vag_t1, 0.00085f * r_sc, j_th, j_cv, 0.6f},
               {r_subc_under, 0.00080f * r_sc, j_th, j_cv, 0.6f},
               {t1_ant + V3{-0.011f * h_sc, 0.008f * h_sc, 0.016f * h_sc}, 0.00075f * r_sc, j_cv, j_th, 0.6f},
               {lar_t, 0.00070f * r_sc, j_cv, j_cv, 1.0f}}, 14, 6, true, true, true);
    }

    V3 card_t = lerp3(t4_ant, ctx.stern_bot, 0.45f) + V3{s * 0.010f * h_sc, 0.048f * h_sc, 0.010f * h_sc};
    V3 sn{};
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_HeartMyocardium", card_t, 0.055f * h_sc, sn)) {
      card_t = sn;
      out_bridged_heart = true;
    }
    emit_cn({{vag_t4, 0.00082f * r_sc, j_th, j_th, 1.0f},
             {lerp3(vag_t4, card_t, 0.52f), 0.00076f * r_sc, j_th, j_th, 1.0f},
             {card_t, 0.00068f * r_sc, j_th, j_th, 1.0f}}, 10, 5, true, true, true);
  } else {
    emit_cn({{bs_medulla + V3{s * 0.011f * h_sc, 0.002f * h_sc, 0.000f}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
             {jug_f, 0.00140f * r_sc, j_cr, j_cv, 0.6f},
             {vag_nod, 0.00150f * r_sc, j_cv, j_cr, 0.7f},
             {vag_c3, 0.00145f * r_sc, j_cv, j_cv, 1.0f},
             {vag_c6, 0.00142f * r_sc, j_cv, j_cv, 1.0f},
             {vag_t1, 0.00140f * r_sc, j_th, j_cv, 0.6f}}, 18, 8, true, true, true);
  }
}

void run_brachial_task_group(
    const NervousBuildCtx& ctx,
    int si,
    int group_id,
    NerveMeshAccum& out_brach,
    NerveMeshAccum& out_gang,
    size_t& out_trunks,
    size_t& out_ganglia,
    size_t& out_pushes,
    bool& out_bridged_diaph) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const uint8_t j_th = ctx.j_th, j_cv = ctx.j_cv, j_cr = ctx.j_cr;
  const V3& c1 = ctx.c1, c3 = ctx.c3, c5 = ctx.c5;
  const V3& head_c = ctx.head_c;
  const BrachialSideFrame f = compute_brachial_frame(ctx, si);
  const float s = f.s;

  auto emit_brach = [&](const std::vector<NerveCtrl>& c, int rings, int segs,
                        bool bone_clr = true, bool p0 = true, bool p1 = false) {
    append_nerve_tube(out_brach, c, rings, segs, bone_clr, ctx.bh_ptr, out_pushes, p0, p1);
    ++out_trunks;
  };
  auto emit_gang = [&](const V3& ctr, const V3& axis, float rx, float ry, float rz,
                       uint8_t ja, uint8_t jb, float wa) {
    if (!ctx.do_gang) return;
    append_ganglion_node(out_gang, ctr, axis, rx, ry, rz, ja, jb, wa);
    ++out_ganglia;
  };

  if (group_id == 0) {
    const std::array<V3, 3> upper_cerv_drg{f.r_c2, f.r_c3, f.r_c4};
    for (const V3& dp : upper_cerv_drg) {
      emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0022f * r_sc, 0.0034f * r_sc, 0.0022f * r_sc, j_cv, j_cv, 1.0f);
    }
    if (ctx.do_upper_arm) {
      const std::array<V3, 4> lower_cerv_drg{f.r_c5, f.r_c6, f.r_c7, f.r_c8};
      for (const V3& dp : lower_cerv_drg) {
        emit_gang(dp, V3{s, 0.0f, 0.1f}, 0.0023f * r_sc, 0.0035f * r_sc, 0.0023f * r_sc, j_cv, j_cv, 1.0f);
      }
    }

    const V3 goc_m = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.024f * h_sc, -0.024f * h_sc, -0.082f * h_sc}, 0.0025f);
    const V3 goc_t = ctx.hug_surface("Head", head_c, head_c + V3{s * 0.022f * h_sc, 0.036f * h_sc, -0.072f * h_sc}, 0.0024f);
    emit_brach({{f.r_c2, 0.00095f * r_sc, j_cv, j_cr, 0.6f},
                {c1 + V3{s * 0.024f * h_sc, 0.002f * h_sc, -0.036f * h_sc}, 0.00090f * r_sc, j_cr, j_cv, 0.6f},
                {goc_m, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
                {goc_t, 0.00058f * r_sc, j_cr, j_cr, 1.0f}}, 14, 5, false, true, true);

    emit_brach({{f.r_c2, 0.00080f * r_sc, j_cv, j_cv, 1.0f},
                {c3 + V3{s * 0.034f * h_sc, -0.006f * h_sc, 0.024f * h_sc}, 0.00078f * r_sc, j_cv, j_cv, 1.0f},
                {c5 + V3{s * 0.026f * h_sc, 0.0f, 0.030f * h_sc}, 0.00075f * r_sc, j_cv, j_cv, 1.0f},
                {f.r_c3, 0.00080f * r_sc, j_cv, j_cv, 1.0f}}, 12, 5, true, true, true);

    const V3 phr_hub = preclear_hub(c5 + V3{s * 0.036f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.00112f * r_sc, ctx.bh_ptr);
    emit_brach({{f.r_c3, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    emit_brach({{f.r_c4, 0.00095f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00105f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    emit_brach({{f.r_c5, 0.00075f * r_sc, j_cv, j_cv, 1.0f}, {phr_hub, 0.00095f * r_sc, j_cv, j_cv, 1.0f}}, 6, 5, true, true, true);
    if (ctx.mode_full || ctx.opt.view_mode == NervousViewMode::AutonomicThorax) {
      V3 phr_in = ctx.t1_ant + V3{s * 0.038f * h_sc, 0.0f, 0.012f * h_sc};
      phr_in.z = std::min(phr_in.z, ctx.max_retrostern_z - 0.004f * h_sc);
      const V3 phr_pc = lerp3(ctx.t8_ant, ctx.stern_bot, 0.50f) + V3{s * (si == 0 ? 0.056f : 0.044f) * h_sc, 0.036f * h_sc, 0.012f * h_sc};
      V3 phr_di = lerp3(ctx.t12_ant, ctx.stern_bot, 0.56f) + V3{s * 0.064f * h_sc, 0.022f * h_sc, 0.014f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Diaphragm", phr_di, 0.065f * h_sc, sn)) {
        phr_di = sn;
        out_bridged_diaph = true;
      }
      emit_brach({{phr_hub, 0.00112f * r_sc, j_cv, j_cv, 1.0f},
                  {phr_in, 0.00110f * r_sc, j_th, j_cv, 0.6f},
                  {phr_pc, 0.00108f * r_sc, j_th, j_th, 1.0f},
                  {phr_di, 0.00100f * r_sc, j_th, j_th, 1.0f}}, 24, 6, true, true, true);
    }
    return;
  }

  if (!ctx.do_upper_arm) return;

  if (group_id == 1) {
    // Brachial Plexus Roots, Trunks, Divisions/Cords, Suprascapular, Long Thoracic, Axillary & Musculocutaneous
    emit_brach({{f.r_c5, 0.0018f * r_sc, j_cv, f.j_sh, 0.7f}, {f.tr_sup, 0.0023f * r_sc, f.j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.r_c6, 0.0019f * r_sc, j_cv, f.j_sh, 0.7f}, {f.tr_sup, 0.0023f * r_sc, f.j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.r_c7, 0.0021f * r_sc, j_cv, f.j_sh, 0.7f}, {f.tr_mid, 0.0022f * r_sc, f.j_sh, j_cv, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.r_c8, 0.0019f * r_sc, j_cv, f.j_sh, 0.6f}, {f.tr_inf, 0.0023f * r_sc, f.j_sh, j_th, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.r_t1, 0.0018f * r_sc, j_th, f.j_sh, 0.6f}, {f.tr_inf, 0.0023f * r_sc, f.j_sh, j_th, 0.6f}}, 8, 6, true, true, true);

    emit_brach({{f.tr_sup, 0.0020f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_lat,  0.0022f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.tr_mid, 0.0018f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_lat,  0.0020f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.tr_sup, 0.0017f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_post, 0.0024f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.tr_mid, 0.0018f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_post, 0.0024f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.tr_inf, 0.0017f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_post, 0.0024f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);
    emit_brach({{f.tr_inf, 0.0020f * r_sc, f.j_sh, f.j_sh, 1.0f}, {f.cord_med,  0.0022f * r_sc, f.j_sh, f.j_arm, 0.6f}}, 8, 6, true, true, true);

    emit_brach({{f.tr_sup, 0.0011f * r_sc, f.j_sh, f.j_sh, 1.0f},
                {f.p_sh + V3{-s * 0.036f * h_sc, 0.016f * h_sc, -0.048f * h_sc}, 0.00095f * r_sc, f.j_sh, f.j_sh, 1.0f}}, 10, 5);
    emit_brach({{f.tr_mid, 0.0010f * r_sc, f.j_sh, j_th, 0.5f},
                {f.ax_ctr + V3{-s * 0.012f * h_sc, -0.068f * h_sc, -0.018f * h_sc}, 0.00090f * r_sc, j_th, j_th, 1.0f},
                {f.ax_ctr + V3{-s * 0.016f * h_sc, -0.150f * h_sc, -0.006f * h_sc}, 0.00075f * r_sc, j_th, j_th, 1.0f}}, 14, 5);

    const std::string hum_nm = std::string("Humerus") + f.suf;
    const V3 hum_neck_c = f.p_sh + f.arm_down * (0.036f * h_sc);
    const V3 ax_post = ctx.hug_surface(hum_nm, hum_neck_c, hum_neck_c - f.arm_ant * (0.022f * h_sc), 0.0032f);
    const V3 ax_lat  = ctx.hug_surface(hum_nm, hum_neck_c, hum_neck_c - f.arm_med * (0.018f * h_sc) - f.arm_ant * (0.006f * h_sc), 0.0032f);
    emit_brach({{f.cord_post, 0.0015f * r_sc, f.j_sh, f.j_arm, 0.6f},
                {ax_post, 0.0013f * r_sc, f.j_arm, f.j_sh, 0.7f},
                {ax_lat, 0.00095f * r_sc, f.j_arm, f.j_arm, 1.0f}}, 14, 6, true, true, true);

    emit_brach({{f.cord_lat, 0.00155f * r_sc, f.j_sh, f.j_arm, 0.6f},
                {lerp3(f.p_sh, f.p_el, 0.36f) + f.arm_ant * (0.022f * h_sc) + f.arm_med * (0.004f * h_sc), 0.00135f * r_sc, f.j_arm, f.j_arm, 1.0f},
                {f.p_el + f.fore_rad * (0.020f * h_sc) + f.fore_ant * (0.018f * h_sc), 0.00105f * r_sc, f.j_fore, f.j_arm, 0.6f},
                {lerp3(f.p_el, f.p_wr, 0.66f) + f.fore_rad * (0.018f * h_sc) + f.fore_ant * (0.014f * h_sc), 0.00075f * r_sc, f.j_fore, f.j_fore, 1.0f}},
               18, 6, true, true, true);
    return;
  }

  if (group_id == 2) {
    // Median Nerve Roots, Trunk & Palmar Digital Branches (Digits 1-3)
    const V3 med_el  = f.p_el + f.fore_down * (0.014f * h_sc) - f.fore_rad * (0.008f * h_sc) + f.fore_ant * (0.021f * h_sc);
    const V3 med_mid = lerp3(f.p_el, f.p_wr, 0.50f) + f.fore_ant * (0.015f * h_sc);
    const V3 med_ct  = f.p_wr + f.fore_ant * (0.013f * h_sc);
    emit_brach({{f.cord_lat, 0.0017f * r_sc, f.j_sh, f.j_arm, 0.6f}, {f.med_m, 0.0021f * r_sc, f.j_arm, f.j_sh, 0.8f}}, 8, 6, true, true, true);
    emit_brach({{f.cord_med, 0.0017f * r_sc, f.j_sh, f.j_arm, 0.6f}, {f.med_m, 0.0021f * r_sc, f.j_arm, f.j_sh, 0.8f}}, 8, 6, true, true, true);
    emit_brach({{f.med_m, 0.00215f * r_sc, f.j_arm, f.j_arm, 1.0f},
                {lerp3(f.p_sh, f.p_el, 0.54f) + f.arm_med * (0.020f * h_sc) + f.arm_ant * (0.013f * h_sc), 0.0020f * r_sc, f.j_arm, f.j_arm, 1.0f},
                {med_el, 0.0019f * r_sc, f.j_fore, f.j_arm, 0.5f},
                {med_mid, 0.00175f * r_sc, f.j_fore, f.j_fore, 1.0f},
                {med_ct, 0.00170f * r_sc, f.j_fore, f.j_hand, 0.5f},
                {f.med_pm, 0.00150f * r_sc, f.j_hand, f.j_hand, 1.0f}}, 30, 8, true, true, true);
    for (int d = 1; d <= 3; ++d) {
      const PartBBox* bm = ctx.get_bb("HandMeta" + std::to_string(d) + f.suf);
      const PartBBox* bp = ctx.get_bb("HandProxP" + std::to_string(d) + f.suf);
      const PartBBox* bd = ctx.get_bb("HandDistP" + std::to_string(d) + f.suf);
      const V3 p1 = bp ? (bp->ctr + f.h_palm * (0.0042f * h_sc)) : (f.med_pm + f.h_dist * (0.040f * h_sc));
      const V3 p2 = bd ? (bd->ctr + f.h_palm * (0.0032f * h_sc)) : (p1 + f.h_dist * (0.036f * h_sc));
      const V3 pm_mid = bm ? (bm->ctr + f.h_palm * (0.0052f * h_sc)) : lerp3(f.med_pm, p1, 0.5f);
      emit_brach({{f.med_pm, 0.00086f * r_sc, f.j_hand, f.j_hand, 1.0f},
                  {pm_mid, 0.00076f * r_sc, f.j_hand, f.j_hand, 1.0f},
                  {p1, 0.00064f * r_sc, f.j_hand, f.j_hand, 1.0f},
                  {p2, 0.00044f * r_sc, f.j_hand, f.j_hand, 1.0f}}, 11, 5, true, true, true);
    }
    return;
  }

  // Group 3: Ulnar Nerve + Digits 4-5 & Radial Nerve + Posterior Interosseous Branch
  const V3 uln_cub = f.p_el - f.fore_rad * (0.024f * h_sc) - f.fore_ant * (0.015f * h_sc);
  const V3 uln_mid = lerp3(f.p_el, f.p_wr, 0.50f) - f.fore_rad * (0.018f * h_sc) + f.fore_ant * (0.010f * h_sc);
  const V3 uln_guy = f.p_wr - f.fore_rad * (0.016f * h_sc) + f.fore_ant * (0.011f * h_sc);
  emit_brach({{f.cord_med, 0.0019f * r_sc, f.j_sh, f.j_arm, 0.6f},
              {lerp3(f.p_sh, f.p_el, 0.45f) + f.arm_med * (0.021f * h_sc) - f.arm_ant * (0.005f * h_sc), 0.0018f * r_sc, f.j_arm, f.j_arm, 1.0f},
              {uln_cub, 0.00175f * r_sc, f.j_fore, f.j_arm, 0.5f},
              {uln_mid, 0.00160f * r_sc, f.j_fore, f.j_fore, 1.0f},
              {uln_guy, 0.00145f * r_sc, f.j_fore, f.j_hand, 0.5f},
              {f.uln_pm, 0.00115f * r_sc, f.j_hand, f.j_hand, 1.0f}}, 30, 8, true, true, true);
  for (int d = 4; d <= 5; ++d) {
    const PartBBox* bp = ctx.get_bb("HandProxP" + std::to_string(d) + f.suf);
    const PartBBox* bd = ctx.get_bb("HandDistP" + std::to_string(d) + f.suf);
    const V3 p1 = bp ? (bp->ctr + f.h_palm * (0.0046f * h_sc)) : (f.uln_pm + f.h_dist * (0.036f * h_sc));
    const V3 p2 = bd ? (bd->ctr + f.h_palm * (0.0034f * h_sc)) : (p1 + f.h_dist * (0.034f * h_sc));
    emit_brach({{f.uln_pm, 0.00080f * r_sc, f.j_hand, f.j_hand, 1.0f},
                {p1, 0.00062f * r_sc, f.j_hand, f.j_hand, 1.0f},
                {p2, 0.00044f * r_sc, f.j_hand, f.j_hand, 1.0f}}, 9, 5, true, true, true);
  }

  const std::string hum_nm = std::string("Humerus") + f.suf;
  const V3 arm_c1  = lerp3(f.p_sh, f.p_el, 0.36f);
  const V3 arm_c2  = lerp3(f.p_sh, f.p_el, 0.64f);
  const V3 rad_sp1 = ctx.hug_surface(hum_nm, arm_c1, arm_c1 + f.arm_med * (0.006f * h_sc) - f.arm_ant * (0.020f * h_sc), 0.0034f);
  const V3 rad_sp2 = ctx.hug_surface(hum_nm, arm_c2, arm_c2 - f.arm_med * (0.018f * h_sc) - f.arm_ant * (0.012f * h_sc), 0.0034f);
  const V3 rad_srw = f.p_wr + f.fore_rad * (0.018f * h_sc) - f.fore_ant * (0.006f * h_sc);
  emit_brach({{f.cord_post, 0.0022f * r_sc, f.j_sh, f.j_arm, 0.6f},
              {rad_sp1, 0.0021f * r_sc, f.j_arm, f.j_arm, 1.0f},
              {rad_sp2, 0.00195f * r_sc, f.j_arm, f.j_arm, 1.0f},
              {f.rad_el, 0.00180f * r_sc, f.j_fore, f.j_arm, 0.5f},
              {lerp3(f.p_el, f.p_wr, 0.52f) + f.fore_rad * (0.019f * h_sc) + f.fore_ant * (0.008f * h_sc), 0.00115f * r_sc, f.j_fore, f.j_fore, 1.0f},
              {rad_srw, 0.00095f * r_sc, f.j_fore, f.j_hand, 0.5f},
              {f.hm3_c + f.h_rad * (0.014f * h_sc) - f.h_palm * (0.010f * h_sc), 0.00072f * r_sc, f.j_hand, f.j_hand, 1.0f}},
             32, 8, true, true, true);
  emit_brach({{f.rad_el, 0.0013f * r_sc, f.j_fore, f.j_fore, 1.0f},
              {lerp3(f.p_el, f.p_wr, 0.45f) + f.fore_rad * (0.006f * h_sc) - f.fore_ant * (0.014f * h_sc), 0.00105f * r_sc, f.j_fore, f.j_fore, 1.0f},
              {f.p_wr - f.fore_ant * (0.010f * h_sc), 0.00075f * r_sc, f.j_fore, f.j_hand, 0.6f}}, 14, 6, true, true, true);
}

void build_cranial_nerves(NervousBuildCtx& ctx) {
  struct Slot {
    NerveMeshAccum cn{};
    NerveMeshAccum gang{};
    size_t trunks = 0u;
    size_t ganglia = 0u;
    size_t pushes = 0u;
    bool bridged_heart = false;
  };
  std::array<Slot, 8> slots{};
  for (auto& sl : slots) {
    sl.cn.mesh.material = ctx.acc_cn.mesh.material;
    sl.gang.mesh.material = ctx.acc_gang.mesh.material;
  }
  bs::parallel_for(0u, slots.size(), [&](size_t t) {
    const int si = static_cast<int>(t / 4u);
    const int grp = static_cast<int>(t % 4u);
    run_cranial_task_group(ctx, si, grp, slots[t].cn, slots[t].gang,
                           slots[t].trunks, slots[t].ganglia, slots[t].pushes, slots[t].bridged_heart);
  }, 1u);

  std::vector<const NerveMeshAccum*> cn_srcs;
  std::vector<const NerveMeshAccum*> gang_srcs;
  cn_srcs.reserve(slots.size());
  gang_srcs.reserve(slots.size());
  for (const auto& sl : slots) {
    cn_srcs.push_back(&sl.cn);
    gang_srcs.push_back(&sl.gang);
    ctx.res.cranial_nerve_trunks += sl.trunks;
    ctx.res.ganglia_nodes_built += sl.ganglia;
    ctx.res.bone_clearance_pushes += sl.pushes;
    if (sl.bridged_heart) ctx.res.bridged_live_heart_vagus = true;
  }
  merge_nerve_accums(ctx.acc_cn, cn_srcs);
  merge_nerve_accums(ctx.acc_gang, gang_srcs);
}

void build_cervical_brachial_plexus(NervousBuildCtx& ctx) {
  const size_t groups_per_side = ctx.do_upper_arm ? 4u : 1u;
  struct Slot {
    NerveMeshAccum brach{};
    NerveMeshAccum gang{};
    size_t trunks = 0u;
    size_t ganglia = 0u;
    size_t pushes = 0u;
    bool bridged_diaph = false;
  };
  std::vector<Slot> slots(2u * groups_per_side);
  for (auto& sl : slots) {
    sl.brach.mesh.material = ctx.acc_brach.mesh.material;
    sl.gang.mesh.material = ctx.acc_gang.mesh.material;
  }
  bs::parallel_for(0u, slots.size(), [&](size_t t) {
    const int si = static_cast<int>(t / groups_per_side);
    const int grp = static_cast<int>(t % groups_per_side);
    run_brachial_task_group(ctx, si, grp, slots[t].brach, slots[t].gang,
                            slots[t].trunks, slots[t].ganglia, slots[t].pushes, slots[t].bridged_diaph);
  }, 1u);

  std::vector<const NerveMeshAccum*> br_srcs;
  std::vector<const NerveMeshAccum*> gang_srcs;
  br_srcs.reserve(slots.size());
  gang_srcs.reserve(slots.size());
  for (const auto& sl : slots) {
    br_srcs.push_back(&sl.brach);
    gang_srcs.push_back(&sl.gang);
    ctx.res.spinal_plexus_trunks += sl.trunks;
    ctx.res.ganglia_nodes_built += sl.ganglia;
    ctx.res.bone_clearance_pushes += sl.pushes;
    if (sl.bridged_diaph) ctx.res.bridged_live_diaphragm = true;
  }
  merge_nerve_accums(ctx.acc_brach, br_srcs);
  merge_nerve_accums(ctx.acc_gang, gang_srcs);
}

}  // namespace bs::anatomy::nervous_detail
