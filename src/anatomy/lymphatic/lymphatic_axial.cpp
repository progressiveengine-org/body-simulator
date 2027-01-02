// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/lymphatic/lymphatic_common.h"

#include <cstring>

#include "core/parallel_for.h"

namespace bs::anatomy::lymphatic_detail {

void merge_lymph_accums(LymphMeshAccum& dst, const std::vector<const LymphMeshAccum*>& srcs) {
  size_t add_v = 0u;
  size_t add_i = 0u;
  for (const LymphMeshAccum* s : srcs) {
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
  dst.mesh.vertex_fiber_oct.resize(final_v * 2u);
  dst.mesh.indices.resize(final_i);

  size_t cur_v = base_v;
  size_t cur_i = base_i;
  for (const LymphMeshAccum* s : srcs) {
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
    if (sm.vertex_fiber_oct.size() == nv * 2u) {
      std::memcpy(dst.mesh.vertex_fiber_oct.data() + cur_v * 2u, sm.vertex_fiber_oct.data(), nv * 2u * sizeof(int8_t));
    }
    const uint32_t v_off = static_cast<uint32_t>(cur_v);
    for (size_t k = 0; k < ni; ++k) {
      dst.mesh.indices[cur_i + k] = v_off + sm.indices[k];
    }
    cur_v += nv;
    cur_i += ni;
  }
}

void emit_node_chain_local(
    const LymphBuildCtx& ctx,
    LymphMeshAccum& acc,
    size_t& out_nodes,
    size_t& out_vessels,
    size_t& out_pushes,
    const std::vector<V3>& pts,
    const V3& hilum_dir,
    float r_len,
    float r_wid,
    float r_thk,
    float duct_r,
    uint8_t ja,
    uint8_t jb,
    float wa,
    const V3& drain_target,
    BoneMaterialKind duct_mat = BoneMaterialKind::LymphaticVessel,
    bool enforce_clear = true) {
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
                          r_len * ctx.n_sc, r_wid * ctx.n_sc, r_thk * ctx.n_sc,
                          ja, jb, wa, BoneMaterialKind::LymphNode,
                          ctx.bh_ptr, enforce_clear, out_pushes);
    ++out_nodes;
    const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, pts.size()));
    path.push_back({pts[i], duct_r * (0.92f + 0.22f * t), ja, jb, wa});
  }
  path.push_back({drain_target, duct_r * 1.15f, ja, jb, wa});
  const int n_samp = std::max(8, static_cast<int>(path.size()) * 5);
  acc.append_beaded_vessel(path, n_samp, 7, duct_mat, 0.16f, 0.012f,
                           ctx.bh_ptr, enforce_clear, out_pushes);
  ++out_vessels;
}

void run_axial_lymph_task_group(
    const LymphBuildCtx& ctx,
    int layer_kind,
    int si,
    int sub,
    LymphMeshAccum& out_acc,
    size_t& out_nodes,
    size_t& out_malt,
    size_t& out_vessels,
    size_t& out_pushes,
    bool& out_bridged_lungs,
    bool& out_bridged_spleen_liver,
    bool& out_bridged_kidneys_pelvis) {
  const float h_sc = ctx.h_sc;
  const float r_sc = ctx.r_sc;
  const float n_sc = ctx.n_sc;
  const float t_sc = ctx.t_sc;
  const float td_r = ctx.td_r;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu, j_th = ctx.j_th;
  const uint8_t j_cv = ctx.j_cv, j_cr = ctx.j_cr, j_md = ctx.j_md;
  const BoneSpatialHash* bh_ptr = ctx.bh_ptr;

  auto emit_chain = [&](const std::vector<V3>& pts, const V3& hilum_dir,
                        float r_len, float r_wid, float r_thk, float duct_r,
                        uint8_t ja, uint8_t jb, float wa, const V3& drain_target,
                        BoneMaterialKind duct_mat = BoneMaterialKind::LymphaticVessel,
                        bool enforce_clear = true) {
    emit_node_chain_local(ctx, out_acc, out_nodes, out_vessels, out_pushes,
                          pts, hilum_dir, r_len, r_wid, r_thk, duct_r,
                          ja, jb, wa, drain_target, duct_mat, enforce_clear);
  };

  // ================================================================================================
  // LAYER 1: `Lymph_ThoracicDuctCentral` -- Cisterna Chyli, Thoracic Duct (T5 crossover), Right Duct
  // ================================================================================================
  if (layer_kind == 0) {
    const float chyle_sw = 1.0f + 0.18f * ctx.opt.physio_in.prandial_state_01;
    const BoneMaterialKind td_mat = (ctx.opt.include_chyle_lacteals && ctx.opt.physio_in.prandial_state_01 >= 0.35f)
                                        ? BoneMaterialKind::ChyleLacteal
                                        : BoneMaterialKind::LymphaticVessel;
    if (sub == 0) {
      // 1A. Saccular Multi-Chambered Cisterna Chyli at L1-L2 + 1D. Bilateral Lumbar Trunks
      out_acc.append_cisterna_chyli(
          {ctx.cis_bot, lerp3(ctx.cis_bot, ctx.cis_mid, 0.5f), ctx.cis_mid, lerp3(ctx.cis_mid, ctx.cis_top, 0.5f), ctx.cis_top},
          20, td_r * 1.18f, 0.0052f * h_sc * chyle_sw,
          j_lu, j_th, 0.85f, bh_ptr, true, out_pushes);
      ++out_vessels;

      for (int lsi = 0; lsi < 2; ++lsi) {
        const float s = (lsi == 0) ? 1.0f : -1.0f;
        const V3 lb = ctx.lumb_bot_anchor[static_cast<size_t>(lsi)];
        out_acc.append_beaded_vessel(
            {{lb,                                                                         td_r * 0.82f, j_lu, j_pe, 0.75f},
             {lerp3(lb, ctx.cis_bot, 0.55f) + V3{s * 0.005f * h_sc, 0.0f, 0.004f * h_sc}, td_r * 0.92f, j_lu, j_lu, 1.00f},
             {ctx.cis_bot,                                                                td_r * 1.05f, j_lu, j_th, 0.85f}},
            16, 8, BoneMaterialKind::LymphaticVessel, 0.16f, 0.012f, bh_ptr, true, out_pushes);
        ++out_vessels;
      }
    } else if (sub == 1) {
      // 1B. Thoracic Duct (~42 cm, right of T12-T6 -> oblique T5 left-crossover -> C7 arch -> Left Pirogoff)
      const V3 arch_rise{ctx.va_left.x * 0.54f, ctx.p_c7.y + 0.004f * h_sc, ctx.va_left.z - 0.015f * h_sc};
      const V3 arch_peak{ctx.va_left.x * 0.78f, ctx.va_left.y + 0.024f * h_sc, ctx.va_left.z - 0.009f * h_sc};
      out_acc.append_beaded_vessel(
          {{ctx.cis_top,                                                 td_r * 1.24f, j_lu, j_th, 0.50f},
           {ctx.p_t12 + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},         td_r * 1.16f, j_th, j_lu, 0.80f},
           {ctx.p_t8  + V3{-0.006f * h_sc, 0.0f, 0.005f * h_sc},         td_r * 1.08f, j_th, j_th, 1.00f},
           {ctx.td_t5_pt,                                                td_r * 1.05f, j_th, j_th, 1.00f},
           {ctx.p_t2  + V3{+0.012f * h_sc, 0.0f, 0.006f * h_sc},         td_r * 1.05f, j_th, j_cv, 0.75f},
           {arch_rise,                                                   td_r * 1.08f, j_cv, j_th, 0.70f},
           {arch_peak,                                                   td_r * 1.12f, j_cv, j_th, 0.82f},
           {ctx.va_left,                                                 td_r * 1.20f, j_cv, j_th, 0.75f}},
          86, 9, td_mat, 0.24f, 0.018f, bh_ptr, true, out_pushes);
      ++out_vessels;
    } else {
      // 1C. Right Lymphatic Duct (~15 mm beaded conduit -> Right Pirogoff)
      out_acc.append_beaded_vessel(
          {{ctx.rd_root,                                                                         td_r * 0.84f, j_th, j_cv, 0.60f},
           {lerp3(ctx.rd_root, ctx.va_right, 0.50f) + V3{-0.002f * h_sc, 0.003f * h_sc, 0.0f},  td_r * 0.90f, j_cv, j_th, 0.65f},
           {ctx.va_right,                                                                        td_r * 0.98f, j_cv, j_th, 0.75f}},
          18, 8, BoneMaterialKind::LymphaticVessel, 0.22f, 0.007f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }
    return;
  }

  // ================================================================================================
  // LAYER 2: `Lymph_HeadNeckWaldeyer` -- Waldeyer's Ring, Pericranial Collar, Robbins Levels I-VII,
  //          Left Virchow's Supraclavicular Sentinel Node & Bone-Hugging Craniofacial Collectors
  // ================================================================================================
  if (layer_kind == 1) {
    if (sub == 0) {
      // 2A. Waldeyer's Pharyngeal Lymphatic Ring
      if (ctx.opt.include_waldeyer_malt) {
        const V3 phar_t = ctx.head_c + V3{0.0f, -0.050f * h_sc, 0.012f * h_sc};
        const V3 ling_t = ctx.jaw_c  + V3{0.0f,  0.008f * h_sc, -0.014f * h_sc};
        out_acc.append_lymph_node(phar_t, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                  0.0082f * t_sc, 0.0052f * t_sc, 0.0044f * t_sc,
                                  j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                                  nullptr, false, out_pushes, 0.14f);
        out_acc.append_lymph_node(ling_t, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                  0.0095f * t_sc, 0.0048f * t_sc, 0.0045f * t_sc,
                                  j_md, j_cv, 0.70f, BoneMaterialKind::LymphoidMalt,
                                  nullptr, false, out_pushes, 0.14f);
        out_malt += 2u;

        for (int wsi = 0; wsi < 2; ++wsi) {
          const float s = (wsi == 0) ? 1.0f : -1.0f;
          const V3 tub_t = phar_t + V3{s * 0.012f * h_sc, -0.006f * h_sc,  0.002f * h_sc};
          const V3 pal_t = ctx.jaw_c + V3{s * 0.017f * h_sc, 0.018f * h_sc, -0.012f * h_sc};
          out_acc.append_lymph_node(tub_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.3f},
                                    0.0045f * t_sc, 0.0032f * t_sc, 0.0030f * t_sc,
                                    j_cr, j_cv, 0.85f, BoneMaterialKind::LymphoidMalt,
                                    nullptr, false, out_pushes, 0.12f);
          out_acc.append_lymph_node(pal_t, {0.0f, 1.0f, 0.0f}, {-s, 0.0f, 0.2f},
                                    0.0086f * t_sc, 0.0056f * t_sc, 0.0048f * t_sc,
                                    j_cr, j_md, 0.65f, BoneMaterialKind::LymphoidMalt,
                                    nullptr, false, out_pushes, 0.16f);
          out_malt += 2u;
          // Direct efferent bridge into exact Level IIa Jugulodigastric (Kuttner) sentinel node center
          const V3 jd_node{s * 0.042f * h_sc, ctx.p_c2.y - 0.004f * h_sc, ctx.p_c2.z + 0.016f * h_sc};
          out_acc.append_beaded_vessel(
              {{phar_t, 0.00075f * r_sc, j_cr, j_cv, 0.85f},
               {tub_t,  0.00080f * r_sc, j_cr, j_cv, 0.85f},
               {pal_t,  0.00090f * r_sc, j_cr, j_md, 0.70f},
               {ling_t, 0.00080f * r_sc, j_md, j_cv, 0.70f}},
              14, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, out_pushes);
          out_acc.append_beaded_vessel(
              {{pal_t,   0.00085f * r_sc, j_cr, j_cv, 0.75f},
               {jd_node, 0.00100f * r_sc, j_cv, j_cr, 0.80f}},
              8, 6, BoneMaterialKind::LymphaticVessel, 0.13f, 0.009f, bh_ptr, true, out_pushes);
          out_vessels += 2u;
        }
      }

      // 2B. Midline Anterior Compartment (Robbins Level IA Submental & Level VI Delphian/Pretracheal)
      const V3 subment = ctx.hug_surface("Jaw", ctx.jaw_c, ctx.jaw_c + V3{0.0f, -0.026f * h_sc, 0.026f * h_sc}, 0.0042f);
      const V3 delph   = ctx.p_c4 + V3{+0.003f * h_sc, -0.006f * h_sc, 0.030f * h_sc};
      const V3 pretr1  = ctx.p_c6 + V3{+0.010f * h_sc, -0.004f * h_sc, 0.026f * h_sc};
      const V3 pretr2  = lerp3(pretr1, ctx.va_left, 0.52f) + V3{+0.002f * h_sc, -0.002f * h_sc, 0.004f * h_sc};
      emit_chain({subment, delph, pretr1, pretr2},
                 {0.0f, 0.0f, -1.0f}, 0.0050f, 0.0035f, 0.0028f,
                 td_r * 0.56f, j_cv, j_th, 0.82f, ctx.va_left);
      return;
    }

    const float s = (si == 0) ? 1.0f : -1.0f;
    const V3 va = (si == 0) ? ctx.va_left : ctx.va_right;
    if (sub == 1) {
      // 2C-A: Robbins Levels II-IV, Submandibular IB & Parotid chains
      const V3 par_n1 = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.068f * h_sc, -0.034f * h_sc, 0.016f * h_sc}, 0.0042f);
      const V3 par_n2 = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.058f * h_sc,  0.010f * h_sc, 0.004f * h_sc}, 0.0045f);
      const V3 submd1 = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.028f * h_sc, -0.022f * h_sc, 0.018f * h_sc}, 0.0045f);
      const V3 submd2 = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.042f * h_sc, -0.018f * h_sc, 0.002f * h_sc}, 0.0045f);

      const V3 lvl2a{s * 0.042f * h_sc, ctx.p_c2.y - 0.004f * h_sc, ctx.p_c2.z + 0.016f * h_sc};
      const V3 lvl2b{s * 0.040f * h_sc, ctx.p_c2.y - 0.024f * h_sc, ctx.p_c2.z + 0.015f * h_sc};
      const V3 lvl3a{s * 0.038f * h_sc, ctx.p_c4.y + 0.002f * h_sc, ctx.p_c4.z + 0.016f * h_sc};
      const V3 lvl3b{s * 0.036f * h_sc, ctx.p_c4.y - 0.018f * h_sc, ctx.p_c4.z + 0.016f * h_sc};
      const V3 lvl4a{s * 0.034f * h_sc, ctx.p_c6.y + 0.004f * h_sc, ctx.p_c6.z + 0.018f * h_sc};
      const V3 lvl4b = va + V3{s * 0.007f * h_sc, 0.018f * h_sc, 0.000f};

      emit_chain({lvl2a, lvl2b, lvl3a, lvl3b, lvl4a, lvl4b},
                 V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0042f, 0.0033f,
                 td_r * 0.72f, j_cv, j_th, 0.85f, va);
      emit_chain({submd1, submd2}, V3{-s, 0.2f, -0.4f}, 0.0058f, 0.0039f, 0.0030f,
                 td_r * 0.56f, j_md, j_cv, 0.55f, lvl2a);
      emit_chain({par_n1, par_n2}, V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0029f,
                 td_r * 0.54f, j_cr, j_cv, 0.65f, lvl2a);
    } else if (sub == 2) {
      // 2C-B: Occipital/Mastoid + Level VA/VB Posterior Triangle + Virchow's Supraclavicular Sentinel
      const V3 occ_n  = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.032f * h_sc, -0.052f * h_sc, -0.084f * h_sc}, 0.0042f);
      const V3 mast_n = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.064f * h_sc, -0.044f * h_sc, -0.022f * h_sc}, 0.0042f);
      const V3 va_n1{s * 0.048f * h_sc, ctx.p_c2.y - 0.016f * h_sc, ctx.p_c2.z - 0.012f * h_sc};
      const V3 va_n2{s * 0.050f * h_sc, ctx.p_c4.y - 0.008f * h_sc, ctx.p_c4.z - 0.010f * h_sc};
      const V3 vb_n1{s * 0.050f * h_sc, ctx.p_c6.y - 0.002f * h_sc, ctx.p_c6.z - 0.004f * h_sc};
      const V3 supraclav_n = va + V3{s * 0.022f * h_sc, 0.014f * h_sc, -0.002f * h_sc};
      emit_chain({occ_n, mast_n, va_n1, va_n2, vb_n1},
                 V3{-s, 0.0f, 0.2f}, 0.0054f, 0.0037f, 0.0029f,
                 td_r * 0.55f, j_cv, j_th, 0.78f, supraclav_n);

      const float virch_mult = (si == 0) ? 1.24f : 1.00f;
      out_acc.append_lymph_node(supraclav_n, {s, -0.25f, 0.0f}, {0.0f, -0.4f, -0.9f},
                                0.0068f * virch_mult * n_sc, 0.0046f * virch_mult * n_sc, 0.0036f * virch_mult * n_sc,
                                j_cv, j_th, 0.68f, BoneMaterialKind::LymphNode,
                                bh_ptr, true, out_pushes);
      ++out_nodes;
      out_acc.append_beaded_vessel(
          {{supraclav_n, td_r * 0.64f, j_cv, j_th, 0.68f},
           {va + V3{s * 0.006f * h_sc, 0.006f * h_sc, -0.002f * h_sc}, td_r * 0.72f, j_cv, j_th, 0.74f},
           {va, td_r * 0.78f, j_cv, j_th, 0.75f}},
          12, 7, BoneMaterialKind::LymphaticVessel, 0.20f, 0.010f, bh_ptr, true, out_pushes);
      ++out_vessels;
    } else if (sub == 3) {
      // 2C-C: Dense Bone-Hugging Scalp Superficial Collectors (Frontal, Parietal, Occipital)
      const V3 par_n1 = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.068f * h_sc, -0.034f * h_sc,  0.016f * h_sc}, 0.0042f);
      const V3 mast_n = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.064f * h_sc, -0.044f * h_sc, -0.022f * h_sc}, 0.0042f);
      const V3 occ_n  = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.032f * h_sc, -0.052f * h_sc, -0.084f * h_sc}, 0.0042f);

      const V3 fr_top = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.022f * h_sc, 0.088f * h_sc, 0.056f * h_sc}, 0.0034f);
      const V3 fr_mid = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.056f * h_sc, 0.044f * h_sc, 0.050f * h_sc}, 0.0034f);
      const V3 fr_zyg = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.070f * h_sc, -0.004f * h_sc, 0.030f * h_sc}, 0.0036f);
      out_acc.append_beaded_vessel(
          {{fr_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {fr_mid, 0.00074f * r_sc, j_cr, j_cr, 1.0f},
           {fr_zyg, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
           {par_n1, 0.00086f * r_sc, j_cr, j_cv, 0.85f}},
          22, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, out_pushes);

      const V3 par_vtx = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.024f * h_sc, 0.095f * h_sc, -0.018f * h_sc}, 0.0034f);
      const V3 par_lat = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.066f * h_sc, 0.035f * h_sc, -0.034f * h_sc}, 0.0034f);
      out_acc.append_beaded_vessel(
          {{par_vtx, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {par_lat, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {mast_n,  0.00084f * r_sc, j_cr, j_cv, 0.85f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, out_pushes);

      const V3 occ_top = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.018f * h_sc, 0.050f * h_sc, -0.086f * h_sc}, 0.0034f);
      const V3 occ_mid = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.030f * h_sc, -0.006f * h_sc, -0.094f * h_sc}, 0.0034f);
      out_acc.append_beaded_vessel(
          {{occ_top, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
           {occ_mid, 0.00076f * r_sc, j_cr, j_cr, 1.0f},
           {occ_n,   0.00084f * r_sc, j_cr, j_cv, 0.80f}},
          18, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.011f, bh_ptr, true, out_pushes);
      out_vessels += 3u;
    } else {
      // 2C-D: Facial collector hugging maxilla/malar/mandible contour into Submandibular IB
      const V3 submd1  = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.028f * h_sc, -0.022f * h_sc, 0.018f * h_sc}, 0.0045f);
      const V3 fac_nas = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.014f * h_sc, -0.018f * h_sc, 0.068f * h_sc}, 0.0034f);
      const V3 fac_max = ctx.hug_surface("Head", ctx.head_c, ctx.head_c + V3{s * 0.032f * h_sc, -0.038f * h_sc, 0.058f * h_sc}, 0.0036f);
      const V3 fac_jaw = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.036f * h_sc,  0.004f * h_sc, 0.022f * h_sc}, 0.0038f);
      const V3 fac_inf = ctx.hug_surface("Jaw",  ctx.jaw_c,  ctx.jaw_c  + V3{s * 0.032f * h_sc, -0.014f * h_sc, 0.016f * h_sc}, 0.0040f);
      out_acc.append_beaded_vessel(
          {{fac_nas, 0.00066f * r_sc, j_cr, j_cr, 1.0f},
           {fac_max, 0.00074f * r_sc, j_cr, j_md, 0.75f},
           {fac_jaw, 0.00080f * r_sc, j_md, j_md, 1.0f},
           {fac_inf, 0.00084f * r_sc, j_md, j_cv, 0.65f},
           {submd1,  0.00088f * r_sc, j_md, j_cv, 0.60f}},
          20, 6, BoneMaterialKind::LymphaticVessel, 0.19f, 0.010f, bh_ptr, true, out_pushes);
      ++out_vessels;
    }
    return;
  }

  // ================================================================================================
  // LAYER 3: `Lymph_MediastinalThoracic` -- IASLC Stations 2-11, Subcarinal, Hilar, Parasternal,
  //          Posterior Intercostals & Diaphragmatic Phrenic Chains
  // ================================================================================================
  if (layer_kind == 2) {
    if (sub == 0) {
      // 3A. IASLC Paratracheal (2/4), Aortopulmonary (5/6), Pulmonary Hilar (10) & Interlobar (11)
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? ctx.va_left : ctx.rd_root;
      V3 hilum_p{s * 0.042f * h_sc, ctx.p_t5.y - 0.012f * h_sc, ctx.p_t5.z + 0.036f * h_sc};
      const char* lung_nm = (si == 0) ? "Organ_LungLeftLobes" : "Organ_LungRightLobes";
      V3 sn{};
      if (snap_to_part_vertex(ctx.skel, ctx.pm, lung_nm, hilum_p, 0.045f * h_sc, sn)) {
        hilum_p = lerp3(hilum_p, sn, 0.68f);
        out_bridged_lungs = true;
      }
      const V3 interlob = hilum_p + V3{s * 0.014f * h_sc, -0.012f * h_sc, 0.004f * h_sc};
      const V3 st10     = hilum_p;
      const V3 st4      = lerp3(st10, V3{s * 0.019f * h_sc, ctx.p_t2.y + 0.008f * h_sc, ctx.p_t2.z + 0.026f * h_sc}, 0.45f);
      const V3 st2      = V3{s * 0.018f * h_sc, ctx.p_t2.y + 0.014f * h_sc, ctx.p_t2.z + 0.025f * h_sc};
      emit_chain({interlob, st10, st4, st2},
                 V3{-s, 0.0f, -0.35f}, 0.0066f, 0.0044f, 0.0035f,
                 td_r * 0.68f, j_th, j_th, 1.0f, drain);
    } else if (sub == 1) {
      // 3B. IASLC Station 7 Subcarinal Cluster + Station 8/9 Paraesophageal -> Thoracic Duct (T5)
      const V3 sc_l{+0.009f * h_sc, ctx.p_t5.y - 0.012f * h_sc, ctx.p_t5.z + 0.028f * h_sc};
      const V3 sc_m{ 0.000f,        ctx.p_t5.y - 0.018f * h_sc, ctx.p_t5.z + 0.025f * h_sc};
      const V3 sc_r{-0.009f * h_sc, ctx.p_t5.y - 0.012f * h_sc, ctx.p_t5.z + 0.028f * h_sc};
      const V3 st8 {+0.004f * h_sc, ctx.p_t8.y + 0.006f * h_sc, ctx.p_t8.z + 0.018f * h_sc};
      emit_chain({st8, sc_m, sc_l}, {0.0f, 0.0f, -1.0f},
                 0.0068f, 0.0046f, 0.0035f, td_r * 0.64f, j_th, j_th, 1.0f, ctx.td_t5_pt);
      out_acc.append_lymph_node(sc_r, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                0.0065f * n_sc, 0.0044f * n_sc, 0.0034f * n_sc,
                                j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                bh_ptr, true, out_pushes);
      ++out_nodes;
      out_acc.append_beaded_vessel(
          {{sc_r, td_r * 0.58f, j_th, j_th, 1.0f},
           {sc_m, td_r * 0.62f, j_th, j_th, 1.0f},
           {ctx.td_t5_pt, td_r * 0.68f, j_th, j_th, 1.0f}},
          10, 7, BoneMaterialKind::LymphaticVessel, 0.14f, 0.011f, bh_ptr, true, out_pushes);
      ++out_vessels;
    } else if (sub == 2) {
      // 3C. Bilateral Parasternal (Internal Mammary, 1st-5th ICS) & Anterior Diaphragmatic Chains
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 drain = (si == 0) ? ctx.va_left : ctx.rd_root;
      std::vector<V3> ps_nodes;
      ps_nodes.reserve(5u);
      for (int k = 0; k < 5; ++k) {
        const float t = static_cast<float>(k) / 4.0f;
        V3 q = lerp3(ctx.stern_bot, ctx.stern_top, 0.05f + 0.88f * t);
        q.x = s * (0.024f + 0.004f * (1.0f - t)) * h_sc;
        q.z -= 0.013f * h_sc;
        ps_nodes.push_back(q);
      }
      V3 diaph_n = ps_nodes.front() + V3{s * 0.018f * h_sc, -0.028f * h_sc, -0.008f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Diaphragm", diaph_n, 0.045f * h_sc, sn)) {
        diaph_n = lerp3(diaph_n, sn, 0.65f);
      }
      std::vector<V3> full_ps;
      full_ps.reserve(6u);
      full_ps.push_back(diaph_n);
      full_ps.insert(full_ps.end(), ps_nodes.begin(), ps_nodes.end());
      emit_chain(full_ps, V3{-s, 0.0f, -0.6f},
                 0.0052f, 0.0036f, 0.0028f, td_r * 0.56f, j_th, j_th, 1.0f, drain);
    } else {
      // 3D. Posterior Intercostal Nodes (Ribs 4, 6, 8, 10) curving along inner posterior rib arches -> Thoracic Duct
      const std::array<const char*, 4> ic_t{"T4", "T6", "T8", "T10"};
      const std::array<int, 4> ic_r{4, 6, 8, 10};
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      for (size_t k = 0; k < ic_t.size(); ++k) {
        const V3 tv = ctx.vert_ant(ic_t[k], lerp3(ctx.p_t2, ctx.p_t12, 0.25f + 0.20f * static_cast<float>(k)));
        const std::string rib_nm = "Rib" + std::to_string(ic_r[k]) + suf;
        const V3 ic_n = tv + V3{s * 0.028f * h_sc, -0.002f * h_sc, -0.005f * h_sc};
        const V3 td_hit = tv + V3{(k == 0u ? +0.006f : -0.006f) * h_sc, 0.010f * h_sc, 0.005f * h_sc};
        V3 rib_post = tv + V3{s * 0.062f * h_sc, -0.014f * h_sc, -0.014f * h_sc};
        V3 rib_lat  = tv + V3{s * 0.092f * h_sc, -0.028f * h_sc,  0.012f * h_sc};
        V3 sn{};
        if (snap_to_part_vertex(ctx.skel, ctx.pm, rib_nm, rib_post, 0.040f * h_sc, sn)) {
          rib_post = sn + V3{-s * 0.004f * h_sc, -0.004f * h_sc, 0.006f * h_sc};
        }
        if (snap_to_part_vertex(ctx.skel, ctx.pm, rib_nm, rib_lat, 0.045f * h_sc, sn)) {
          rib_lat = sn + V3{-s * 0.006f * h_sc, -0.005f * h_sc, 0.004f * h_sc};
        }
        out_acc.append_lymph_node(ic_n, {s, 0.25f, 0.1f}, {-s, 0.0f, 0.5f},
                                  0.0046f * n_sc, 0.0032f * n_sc, 0.0026f * n_sc,
                                  j_th, j_th, 1.0f, BoneMaterialKind::LymphNode,
                                  bh_ptr, true, out_pushes);
        ++out_nodes;
        out_acc.append_beaded_vessel(
            {{rib_lat,  0.00062f * r_sc, j_th, j_th, 1.0f},
             {rib_post, 0.00070f * r_sc, j_th, j_th, 1.0f},
             {ic_n,     0.00078f * r_sc, j_th, j_th, 1.0f},
             {td_hit,   0.00086f * r_sc, j_th, j_th, 1.0f}},
            18, 6, BoneMaterialKind::LymphaticVessel, 0.20f, 0.012f, bh_ptr, true, out_pushes);
        ++out_vessels;
      }
    }
    return;
  }

  // ================================================================================================
  // LAYER 4: `Lymph_AbdominopelvicMesenteric` -- Celiac/Hepatic/Splenic, 3-Tier SMA Lacteal Arcade,
  //          Peyer/Appendiceal GALT, IMA, Para-Aortic/Renal/Gonadal & Iliac/Obturator/Presacral
  // ================================================================================================
  if (sub == 0) {
    // 4A. Celiac Trunk Cluster + Curved Hepatic Hilar (-X) & Splenic Hilar (+X) Arches
    const V3 celiac_c = ctx.p_t12 + V3{0.0f, -0.016f * h_sc, 0.028f * h_sc};
    V3 liver_hil  = ctx.p_t12 + V3{-0.048f * h_sc, 0.004f * h_sc, 0.040f * h_sc};
    V3 spleen_hil = ctx.p_t12 + V3{+0.082f * h_sc, 0.006f * h_sc, 0.004f * h_sc};
    V3 sn{};
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Liver", liver_hil, 0.055f * h_sc, sn)) {
      liver_hil = lerp3(liver_hil, sn, 0.72f);
      out_bridged_spleen_liver = true;
    }
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Spleen", spleen_hil, 0.055f * h_sc, sn)) {
      spleen_hil = lerp3(spleen_hil, sn, 0.80f);
      out_bridged_spleen_liver = true;
    }
    const V3 hep_mid = lerp3(liver_hil, celiac_c, 0.50f) + V3{0.0f, -0.010f * h_sc, 0.010f * h_sc};
    const V3 spl_mid = lerp3(spleen_hil, celiac_c, 0.48f) + V3{0.0f, -0.012f * h_sc, 0.014f * h_sc};
    emit_chain({liver_hil, hep_mid, celiac_c},
               {0.0f, 0.0f, -1.0f}, 0.0066f, 0.0044f, 0.0035f,
               td_r * 0.72f, j_lu, j_th, 0.65f, ctx.cis_top);
    emit_chain({spleen_hil, spl_mid, lerp3(spl_mid, celiac_c, 0.62f)},
               {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0043f, 0.0034f,
               td_r * 0.68f, j_lu, j_th, 0.65f, celiac_c);
  } else if (sub == 1 || sub == 2) {
    // 4B. Superior Mesenteric (SMA) 3-Tier Lacteal Arcade + Interconnected Marginal Arcade Web -> Cisterna Chyli
    const BoneMaterialKind lact_mat = ctx.opt.include_chyle_lacteals
                                          ? BoneMaterialKind::ChyleLacteal
                                          : BoneMaterialKind::LymphaticVessel;
    const V3 sma_root = ctx.p_l1 + V3{0.002f * h_sc, -0.006f * h_sc, 0.028f * h_sc};
    struct RaySpec { float dx; float dy; float dz; bool has_peyer; };
    const std::array<RaySpec, 6> rays = {{
        {+0.064f, -0.026f, 0.054f, false},  // Proximal jejunal (left upper)
        {+0.056f, -0.058f, 0.062f, false},  // Mid jejunal
        {+0.032f, -0.084f, 0.064f, true},   // Distal jejunal/ileal Peyer
        {+0.004f, -0.092f, 0.062f, true},   // Mid ileal Peyer
        {-0.034f, -0.086f, 0.058f, true},   // Terminal ileal Peyer
        {-0.062f, -0.068f, 0.048f, true},   // Ileocecal & Appendiceal GALT (Right Iliac Fossa, -X)
    }};
    if (sub == 1) {
      const V3 sma_c1 = sma_root + V3{+0.008f * h_sc, -0.016f * h_sc, 0.010f * h_sc};
      const V3 sma_c2 = sma_root + V3{-0.008f * h_sc, -0.012f * h_sc, 0.008f * h_sc};
      emit_chain({sma_c1, sma_c2, sma_root}, {0.0f, 0.0f, -1.0f},
                 0.0068f, 0.0046f, 0.0036f, td_r * 0.88f, j_lu, j_th, 0.80f, ctx.cis_mid, lact_mat);
    }
    const size_t r_begin = (sub == 1) ? 0u : 3u;
    const size_t r_end   = (sub == 1) ? 3u : 6u;
    for (size_t ri = r_begin; ri < r_end; ++ri) {
      const auto& ry = rays[ri];
      const V3 juxta = sma_root + V3{ry.dx * h_sc, ry.dy * h_sc, ry.dz * h_sc};
      const V3 inter = lerp3(juxta, sma_root, 0.48f) + V3{0.0f, 0.0f, 0.006f * h_sc};
      emit_chain({juxta, inter}, {0.0f, 0.0f, -1.0f},
                 0.0052f, 0.0036f, 0.0029f, td_r * 0.62f, j_lu, j_pe, 0.72f, sma_root, lact_mat);
      if (ctx.opt.include_waldeyer_malt && ry.has_peyer) {
        const V3 peyer_p = juxta + V3{0.0f, -0.006f * h_sc, 0.005f * h_sc};
        out_acc.append_lymph_node(peyer_p, {0.4f, 0.8f, 0.2f}, {0.0f, 0.0f, -1.0f},
                                  0.0068f * t_sc, 0.0036f * t_sc, 0.0024f * t_sc,
                                  j_lu, j_pe, 0.65f, BoneMaterialKind::LymphoidMalt,
                                  bh_ptr, true, out_pushes, 0.10f);
        ++out_malt;
      }
    }
    if (sub == 2) {
      std::vector<CtrlPt> marginal_arcade;
      std::vector<CtrlPt> inter_arcade;
      marginal_arcade.reserve(6u);
      inter_arcade.reserve(6u);
      for (const auto& ry : rays) {
        const V3 juxta = sma_root + V3{ry.dx * h_sc, ry.dy * h_sc, ry.dz * h_sc};
        const V3 inter = lerp3(juxta, sma_root, 0.48f) + V3{0.0f, 0.0f, 0.006f * h_sc};
        marginal_arcade.push_back({juxta, td_r * 0.48f, j_lu, j_pe, 0.72f});
        inter_arcade.push_back({inter, td_r * 0.54f, j_lu, j_pe, 0.78f});
      }
      out_acc.append_beaded_vessel(marginal_arcade, 30, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, out_pushes);
      out_acc.append_beaded_vessel(inter_arcade,    24, 6, lact_mat, 0.18f, 0.011f, bh_ptr, true, out_pushes);
      out_vessels += 2u;
    }
  } else if (sub == 3) {
    // 4C. Inferior Mesenteric (IMA) & Left Paracolic Chain
    const V3 ima_r   = ctx.p_l4 + V3{+0.016f * h_sc, 0.028f * h_sc, 0.022f * h_sc};
    const V3 para_c1 = ctx.p_l4 + V3{+0.072f * h_sc, 0.036f * h_sc, 0.034f * h_sc};
    const V3 para_c2 = ctx.p_l4 + V3{+0.062f * h_sc, -0.014f * h_sc, 0.036f * h_sc};
    emit_chain({para_c1, para_c2, ima_r}, {-0.8f, 0.0f, -0.5f},
               0.0056f, 0.0038f, 0.0030f, td_r * 0.60f, j_lu, j_pe, 0.75f, ctx.cis_bot);
  } else if (sub == 4) {
    // 4D. Bilateral Para-Aortic Lumbar Column + Direct Renal Hilar & Gonadal Drainage
    const float s = (si == 0) ? 1.0f : -1.0f;
    std::vector<V3> pa_nodes;
    pa_nodes.reserve(6u);
    for (int k = 0; k < 6; ++k) {
      const float t = static_cast<float>(k) / 5.0f;
      V3 q = lerp3(ctx.p_l4, ctx.p_l1, t) + V3{s * (0.018f + 0.004f * std::sin(kPi * t)) * h_sc, 0.0f, 0.011f * h_sc};
      pa_nodes.push_back(q);
    }
    emit_chain(pa_nodes, V3{-s, 0.0f, -0.4f},
               0.0068f, 0.0045f, 0.0035f, td_r * 0.76f, j_lu, j_pe, 0.80f, ctx.cis_bot);

    V3 kid_h = lerp3(ctx.p_l1, ctx.p_l2, 0.5f) + V3{s * 0.048f * h_sc, (si == 0 ? 0.008f : -0.006f) * h_sc, 0.002f * h_sc};
    V3 sn{};
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_Kidneys", kid_h, 0.050f * h_sc, sn)) {
      kid_h = lerp3(kid_h, sn, 0.76f);
      out_bridged_kidneys_pelvis = true;
    }
    emit_chain({kid_h, lerp3(kid_h, pa_nodes[4], 0.52f)},
               V3{-s, 0.0f, -0.3f}, 0.0056f, 0.0038f, 0.0030f,
               td_r * 0.58f, j_lu, j_lu, 1.0f, pa_nodes[4]);

    const V3 gon_start{s * 0.036f * h_sc, ctx.pelv_mid.y + 0.004f * h_sc, ctx.pelv_mid.z + 0.022f * h_sc};
    const V3 gon_mid  {s * 0.042f * h_sc, ctx.p_l4.y + 0.010f * h_sc,     ctx.p_l4.z + 0.018f * h_sc};
    out_acc.append_beaded_vessel(
        {{gon_start,   0.00066f * r_sc, j_pe, j_lu, 0.70f},
         {gon_mid,     0.00074f * r_sc, j_lu, j_pe, 0.75f},
         {pa_nodes[4], 0.00084f * r_sc, j_lu, j_lu, 1.00f}},
        16, 6, BoneMaterialKind::LymphaticVessel, 0.14f, 0.014f, bh_ptr, true, out_pushes);
    ++out_vessels;
  } else if (sub == 5) {
    // Central Interaortocaval column (3 midline nodes between aorta & IVC)
    emit_chain({ctx.p_l4 + V3{0.0f, 0.012f * h_sc, 0.014f * h_sc},
                lerp3(ctx.p_l4, ctx.p_l2, 0.55f) + V3{0.0f, 0.0f, 0.015f * h_sc},
                ctx.p_l2 + V3{0.0f, 0.002f * h_sc, 0.014f * h_sc}},
               {0.0f, 0.0f, -1.0f}, 0.0064f, 0.0042f, 0.0033f,
               td_r * 0.70f, j_lu, j_lu, 1.0f, ctx.cis_bot);
  } else if (sub == 6) {
    // 4E. Bilateral Common Iliac, External Iliac, Internal Iliac (Hypogastric) & Obturator Basins
    const float s = (si == 0) ? 1.0f : -1.0f;
    const V3 target = ctx.lumb_bot_anchor[static_cast<size_t>(si)];
    const V3 ei_ant = ctx.ext_iliac_anchor[static_cast<size_t>(si)];
    const V3 ei_mid{s * 0.056f * h_sc, ctx.pelv_mid.y + 0.044f * h_sc, ctx.pelv_mid.z + 0.008f * h_sc};
    const V3 ci_mid{s * 0.040f * h_sc, lerp3(ctx.pelv_mid, ctx.p_l4, 0.52f).y, ctx.p_l4.z + 0.010f * h_sc};
    const V3 ci_sup{s * 0.026f * h_sc, lerp3(ctx.pelv_mid, ctx.p_l4, 0.78f).y, ctx.p_l4.z + 0.010f * h_sc};

    emit_chain({ei_ant, lerp3(ei_ant, ei_mid, 0.5f), ei_mid, ci_mid, ci_sup},
               V3{-s, 0.0f, -0.35f}, 0.0068f, 0.0044f, 0.0034f,
               td_r * 0.72f, j_pe, j_lu, 0.80f, target);

    V3 paraves{s * 0.026f * h_sc, ctx.sym_c.y + 0.022f * h_sc, ctx.sym_c.z - 0.024f * h_sc};
    V3 sn{};
    if (snap_to_part_vertex(ctx.skel, ctx.pm, "Organ_UretersBladder", paraves, 0.045f * h_sc, sn)) {
      paraves = lerp3(paraves, sn, 0.74f);
      out_bridged_kidneys_pelvis = true;
    }
    const V3 obt_n{s * 0.048f * h_sc, ctx.pelv_mid.y - 0.004f * h_sc, ctx.pelv_mid.z + 0.010f * h_sc};
    const V3 ii_n1{s * 0.036f * h_sc, ctx.pelv_mid.y + 0.018f * h_sc, ctx.pelv_mid.z - 0.014f * h_sc};
    const V3 ii_n2{s * 0.032f * h_sc, ctx.pelv_mid.y + 0.042f * h_sc, ctx.pelv_mid.z - 0.012f * h_sc};
    emit_chain({paraves, obt_n, ii_n1, ii_n2},
               V3{-s, 0.0f, 0.25f}, 0.0060f, 0.0041f, 0.0032f,
               td_r * 0.62f, j_pe, j_pe, 1.0f, ci_mid);
  } else {
    // Presacral / Sacral Promontory cluster draining into Common Iliac
    emit_chain({ctx.sac_c + V3{0.0f, -0.010f * h_sc, 0.022f * h_sc},
                ctx.sac_c + V3{0.0f,  0.022f * h_sc, 0.020f * h_sc},
                ctx.sac_c + V3{0.0f,  0.052f * h_sc, 0.024f * h_sc}},
               {0.0f, 0.0f, 1.0f}, 0.0056f, 0.0038f, 0.0030f,
               td_r * 0.60f, j_pe, j_lu, 0.85f, ctx.lumb_bot_anchor[0]);
  }
}

void LymphBuildCtx::build_axial_layers() {
  struct TaskDesc {
    int layer_kind = 0;  // 0=td, 1=hn, 2=med, 3=abd
    int si = 0;
    int sub = 0;
  };
  std::vector<TaskDesc> tasks;
  tasks.reserve(28u);
  if (do_td) {
    tasks.push_back({0, 0, 0});
    tasks.push_back({0, 0, 1});
    tasks.push_back({0, 0, 2});
  }
  if (do_hn) {
    tasks.push_back({1, 0, 0});
    for (int si = 0; si < 2; ++si) {
      tasks.push_back({1, si, 1});
      tasks.push_back({1, si, 2});
      tasks.push_back({1, si, 3});
      tasks.push_back({1, si, 4});
    }
  }
  if (do_med) {
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 0});
    tasks.push_back({2, 0, 1});
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 2});
    for (int si = 0; si < 2; ++si) tasks.push_back({2, si, 3});
  }
  if (do_abd) {
    tasks.push_back({3, 0, 0});
    tasks.push_back({3, 0, 1});
    tasks.push_back({3, 0, 2});
    tasks.push_back({3, 0, 3});
    for (int si = 0; si < 2; ++si) tasks.push_back({3, si, 4});
    tasks.push_back({3, 0, 5});
    for (int si = 0; si < 2; ++si) tasks.push_back({3, si, 6});
    tasks.push_back({3, 0, 7});
  }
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
    const TaskDesc& td = tasks[t];
    Slot& sl = slots[t];
    run_axial_lymph_task_group(*this, td.layer_kind, td.si, td.sub, sl.acc,
                               sl.nodes, sl.malt, sl.vessels, sl.pushes,
                               sl.bridged_lungs, sl.bridged_spleen_liver, sl.bridged_kidneys_pelvis);
  }, 1u);

  std::array<std::vector<const LymphMeshAccum*>, 4> layer_srcs{};
  for (size_t t = 0; t < tasks.size(); ++t) {
    const TaskDesc& td = tasks[t];
    const Slot& sl = slots[t];
    layer_srcs[static_cast<size_t>(td.layer_kind)].push_back(&sl.acc);
    res.lymph_nodes_built += sl.nodes;
    res.malt_structures_built += sl.malt;
    res.collecting_vessels_built += sl.vessels;
    res.bone_clearance_pushes += sl.pushes;
    if (sl.bridged_lungs) res.bridged_live_lungs_hilum = true;
    if (sl.bridged_spleen_liver) res.bridged_live_spleen_liver = true;
    if (sl.bridged_kidneys_pelvis) res.bridged_live_kidneys_pelvis = true;
  }
  merge_lymph_accums(acc_td, layer_srcs[0]);
  merge_lymph_accums(acc_hn, layer_srcs[1]);
  merge_lymph_accums(acc_med, layer_srcs[2]);
  merge_lymph_accums(acc_abd, layer_srcs[3]);
}

}  // namespace bs::anatomy::lymphatic_detail
