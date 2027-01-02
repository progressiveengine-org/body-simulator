// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Layer builders 3-6: the mammary glandular tree with Cooper suspensory retinacula, the
 * interlocking facial fat compartments, the structural visceral fat pads, the FULL-edition
 * perineal layer and the final ordered assembly of every accumulated layer onto the skeleton.
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/geriatric_ptosis_physics.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace adipose_detail {

namespace {

void merge_tissue_mesh(TissueMeshAccum& dst, const TissueMeshAccum& src) {
  if (src.mesh.positions.empty()) return;
  const uint32_t v_base = static_cast<uint32_t>(dst.mesh.positions.size() / 3u);
  auto& dm = dst.mesh;
  const auto& sm = src.mesh;
  dm.positions.insert(dm.positions.end(), sm.positions.begin(), sm.positions.end());
  dm.normals.insert(dm.normals.end(), sm.normals.begin(), sm.normals.end());
  dm.vertex_ao.insert(dm.vertex_ao.end(), sm.vertex_ao.begin(), sm.vertex_ao.end());
  dm.vertex_material.insert(dm.vertex_material.end(), sm.vertex_material.begin(), sm.vertex_material.end());
  dm.vertex_joint_id.insert(dm.vertex_joint_id.end(), sm.vertex_joint_id.begin(), sm.vertex_joint_id.end());
  dm.vertex_joint_id_b.insert(dm.vertex_joint_id_b.end(), sm.vertex_joint_id_b.begin(), sm.vertex_joint_id_b.end());
  dm.vertex_joint_w_a.insert(dm.vertex_joint_w_a.end(), sm.vertex_joint_w_a.begin(), sm.vertex_joint_w_a.end());
  dm.vertex_fiber_oct.insert(dm.vertex_fiber_oct.end(), sm.vertex_fiber_oct.begin(), sm.vertex_fiber_oct.end());
  dm.indices.reserve(dm.indices.size() + sm.indices.size());
  for (uint32_t idx : sm.indices) dm.indices.push_back(v_base + idx);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// 3. `Adipose_MammaryCooper` - packed compound tubuloalveolar glandular tree:
//    16 multi-acinar lobes x 4 berries = 64 clusters per side, sculpted subareolar hub,
//    tortuous lactiferous ducts with dilated ampullae and 12 webbed Cooper retinacula.
// ---------------------------------------------------------------------------------------------
void build_mammary_glandular_tree(AttachContext& ctx, const EnvelopeContext& env) {
  const AdiposeFasciaOptions& opt = *ctx.opt;
  AdiposeFasciaResult& res = *ctx.res;
  LiveSubstrateGrid& grid = *ctx.grid;
  const physiology::RegionalSatThicknessMm& sat = *ctx.sat;
  const bool is_male = ctx.is_male, m_hemi = ctx.m_hemi, m_mcut = ctx.m_mcut, do_mam = ctx.do_mam;
  const float h_sc = ctx.h_sc, fas_thick = ctx.fas_thick;
  const uint8_t j_th = ctx.j_th;
  const V3 stern_top = ctx.stern_top;
  TissueMeshAccum& acc_fas = *ctx.acc_fas;
  TissueMeshAccum& acc_mam = *ctx.acc_mam;
  const float mam_rx = ctx.mam_rx, mam_ry = ctx.mam_ry, mam_proj = ctx.mam_proj;
  const float ptosis_m = ctx.ptosis_m, gland_sc = ctx.gland_sc;
  float& mam_x_off = ctx.mam_x_off;
  float& mam_y_ctr = ctx.mam_y_ctr;
  const bool used_standing_benv2 = ctx.used_standing_benv2;
  const std::vector<V3>& pts_sat_intact = env.pts_sat_intact;

  // Age-continuous (25 -> 90y) Regnault Grade-IV pendulous teardrop base sculpt on torso SAT & fascia.
  // Strictly 0.000 mm no-op for age <= 25y; active across ALL presets including clean-slate 3D targets!
  GeriatricStandingSculptReport ger_rep{};
  if (ctx.genome != nullptr && !is_male && ctx.age_y > 25.0f &&
      ctx.acc_tor != nullptr && !ctx.acc_tor->mesh.positions.empty()) {
    ProceduralBoneMesh* fas_ptr =
        (ctx.acc_fas != nullptr && !ctx.acc_fas->mesh.positions.empty()) ? &ctx.acc_fas->mesh : nullptr;
    ger_rep = apply_geriatric_grade4_standing_sculpt(ctx.acc_tor->mesh, fas_ptr, *ctx.genome, h_sc);
    if (ger_rep.applied) {
      mam_x_off = ger_rep.live_apex_x_m;
      mam_y_ctr = ger_rep.live_apex_y_m;
    }
  }

  auto eval_45_55_offset = [&](float u_norm, float cph, float sph) -> float {
    return gravity_draped_breast_offset(u_norm, cph, sph, is_male, mam_proj);
  };
  if (do_mam) {
    const size_t n_sides = m_hemi ? 1u : 2u;
    // Compact anterior-chest ROI subsets in exact vertex order so mammary z-queries stay bit-exact!
    const float roi_x = mam_x_off + mam_rx * 1.25f + 0.06f * h_sc;
    const float roi_ylo = mam_y_ctr - mam_ry * 1.25f - ptosis_m - 0.08f * h_sc;
    const float roi_yhi = mam_y_ctr + mam_ry * 1.25f + 0.12f * h_sc;
    auto filter_mesh_roi = [&](const ProceduralBoneMesh& m) -> std::vector<V3> {
      std::vector<V3> out;
      const size_t nv_m = m.positions.size() / 3u;
      out.reserve(nv_m / 6u + 64u);
      for (size_t i = 0u; i < nv_m; ++i) {
        const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
        if (std::fabs(x) <= roi_x && y >= roi_ylo && y <= roi_yhi) out.push_back({x, y, z});
      }
      return out;
    };
    const std::vector<V3> fas_roi = filter_mesh_roi(acc_fas.mesh);
    const bool use_ger_tor = (ger_rep.applied && ctx.acc_tor != nullptr && !ctx.acc_tor->mesh.positions.empty());
    const std::vector<V3> tor_roi = use_ger_tor ? filter_mesh_roi(ctx.acc_tor->mesh) : std::vector<V3>{};
    std::vector<V3> sat_roi;
    if (!use_ger_tor && !pts_sat_intact.empty()) {
      sat_roi.reserve(pts_sat_intact.size() / 6u + 64u);
      for (const auto& p : pts_sat_intact) {
        if (std::fabs(p.x) <= roi_x && p.y >= roi_ylo && p.y <= roi_yhi) sat_roi.push_back(p);
      }
    }

    struct SideSetup {
      float s = 1.0f, cx = 0.0f, center_chest_z = 0.0f;
      float y_gland_ctr = 0.0f, cover_margin = 0.0f, apex_z_max = 0.0f;
      bool is_cut_side = false;
      V3 apex_hub{};
    };
    std::array<SideSetup, 2> sides{};
    const float fallback_z = stern_top.z + 0.012f * h_sc;
    const bool anchor_live = used_standing_benv2 || ger_rep.applied;

    auto eval_base_sat_z = [&](float px, float py, float ccz) -> float {
      const float ch_z = grid.sample_anterior_chest_z(px, py, 0.032f * h_sc, ccz - 0.002f) + fas_thick + 0.0012f;
      if (!acc_fas.mesh.positions.empty()) {
        return std::max(ch_z, sample_pts_anterior_z(fas_roi, px, py, 0.022f * h_sc, ch_z, false));
      }
      return ch_z;
    };
    auto eval_dome_world_z = [&](const SideSetup& st, float px, float py) -> float {
      const float nx = (px - st.cx) * st.s / std::max(1e-4f, mam_rx);
      const float ny = (py - mam_y_ctr) / std::max(1e-4f, mam_ry);
      const float u_n = std::min(1.0f, std::sqrt(nx * nx + ny * ny));
      const float cph = (u_n > 1e-4f) ? (nx / u_n) : 0.0f;
      const float sph = (u_n > 1e-4f) ? (ny / u_n) : 0.0f;
      const float analytic_z =
          eval_base_sat_z(px, py, st.center_chest_z) + sat.anterior_chest_mm * 0.00085f + eval_45_55_offset(u_n, cph, sph);
      if (use_ger_tor) {
        return sample_pts_anterior_z(tor_roi, px, py, 0.018f * h_sc, analytic_z, false);
      }
      if (!pts_sat_intact.empty()) {
        // Tight conservative live standing outer breast Z -> mathematically guarantees ZERO lateral lobe poke-through!
        const float live_sat_z = sample_pts_anterior_z(sat_roi, px, py, 0.014f * h_sc, analytic_z, !st.is_cut_side);
        return used_standing_benv2 ? live_sat_z : std::min(analytic_z, live_sat_z);
      }
      return analytic_z;
    };

    if (opt.include_mammary_internal_lobes) {
      bs::parallel_for(0u, n_sides, [&](size_t si) {
        auto& st = sides[si];
        st.s = (si == 0u) ? 1.0f : -1.0f;
        st.is_cut_side = (m_mcut && si == 1u && !is_male);
        st.cx = st.s * mam_x_off;
        st.center_chest_z = grid.sample_anterior_chest_z(st.cx, mam_y_ctr, 0.040f * h_sc, fallback_z) + fas_thick + 0.0015f;
        st.y_gland_ctr = anchor_live
                             ? mam_y_ctr
                             : (mam_y_ctr - (!is_male ? (0.011f * h_sc + ptosis_m * 0.34f) : 0.0f));
        const float apex_x = st.cx + ((!is_male && !anchor_live) ? st.s * 0.004f * h_sc : 0.0f);
        const float apex_y = st.y_gland_ctr - ((!is_male && !anchor_live) ? (0.004f * h_sc) : 0.0f);
        // Safe clearance inside intact breast (`-12.5 mm` female, `-12.5 mm` male); lush `-4.6 mm` in open cutaway!
        st.cover_margin = is_male ? 0.0125f : (st.is_cut_side ? 0.0046f : 0.0125f);
        st.apex_z_max = eval_dome_world_z(st, apex_x, apex_y) - st.cover_margin;
        st.apex_hub = {apex_x, apex_y, st.apex_z_max};
      }, 1u);

      // 3B. PACKED Compound Tubuloalveolar Glandular Tree across BOTH breasts in ONE parallel dispatch
      //     (Subareolar Hub + 16 Compound Lobes + 12 Cooper Retinacula per side -> deterministic merge order!).
      constexpr size_t kLobes = 16u;
      constexpr size_t kCooper = 12u;
      constexpr size_t kPerSide = 1u + kLobes + kCooper;
      std::vector<TissueMeshAccum> part_accs(n_sides * kPerSide);
      bs::parallel_for(0u, n_sides * kPerSide, [&](size_t gtask) {
        const size_t si = gtask / kPerSide;
        const size_t local_i = gtask % kPerSide;
        const SideSetup& st = sides[si];
        TissueMeshAccum& local_acc = part_accs[gtask];
        if (local_i == 0u) {
          const float hub_sc = is_male ? 0.12f : 0.92f;
          const float z_lo = eval_base_sat_z(st.apex_hub.x, st.apex_hub.y, st.center_chest_z) - (is_male ? 0.014f : 0.002f);
          const float z_hi = st.apex_z_max - (st.is_cut_side ? 0.0f : 0.0025f);
          local_acc.append_sculpted_pad(
              {st.apex_hub.x, st.apex_hub.y, std::min(z_hi, st.apex_hub.z - 0.0015f * h_sc)}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
              0.0080f * hub_sc * h_sc, 0.0080f * hub_sc * h_sc, 0.0040f * hub_sc * h_sc, 6, 10, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.10f, 0.0f, 0.06f, std::min(z_lo, z_hi), z_hi, 224u);
        } else if (local_i <= kLobes) {
          const int l = static_cast<int>(local_i - 1u);
          const float ph = 2.0f * kPi * static_cast<float>(l) / static_cast<float>(kLobes) + 0.14f;
          const float r_ring = (l % 2 == 0) ? 0.24f : 0.38f;
          const float lx = st.cx + st.s * std::cos(ph) * mam_rx * r_ring * gland_sc;
          const float ly = st.y_gland_ctr + std::sin(ph) * mam_ry * r_ring * gland_sc * (std::sin(ph) > 0.0f ? 0.86f : 0.96f);
          const float loc_base = eval_base_sat_z(lx, ly, st.center_chest_z);
          const float loc_dome = eval_dome_world_z(st, lx, ly);
          const float lz_max = loc_dome - st.cover_margin;
          const float lz_min = std::min(lz_max - 0.002f, loc_base - (is_male ? 0.014f : 0.0020f));
          const float lz = std::clamp(loc_base + (loc_dome - loc_base) * 0.38f, lz_min, lz_max);
          const V3 lobe_c{lx, ly, lz};
          const V3 to_hub = norm3(st.apex_hub - lobe_c);
          const V3 side_ax = norm3(cross3(to_hub, V3{0.0f, 0.0f, 1.0f}));

          const float lr = (is_male ? 0.0012f : (0.0112f * gland_sc)) * h_sc;
          const float lw = (is_male ? 0.0009f : (0.0084f * gland_sc)) * h_sc;
          const float lthick = (is_male ? 0.0007f : std::min(0.0058f * gland_sc * h_sc, std::max(0.0020f, (lz_max - lz_min) * 0.46f)));
          local_acc.append_sculpted_pad(
              lobe_c, side_ax, to_hub, lw, lr, lthick, 6, 8, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.24f, 0.0f, 0.16f, std::min(lz_min, lz_max), lz_max, 234u);

          constexpr std::array<std::array<float, 3>, 3> kSubOff{{{+0.68f, -0.32f, -0.08f}, {-0.66f, -0.28f, -0.10f}, {+0.04f, -0.76f, -0.16f}}};
          for (const auto& so : kSubOff) {
            const V3 sc = lobe_c + side_ax * (so[0] * lw) + to_hub * (so[1] * lr) + V3{0.0f, 0.0f, so[2] * lthick};
            const float sd = eval_dome_world_z(st, sc.x, sc.y) - st.cover_margin;
            const float sb = std::min(sd - 0.002f, eval_base_sat_z(sc.x, sc.y, st.center_chest_z) - (is_male ? 0.014f : 0.002f));
            const V3 sc_c{sc.x, sc.y, std::clamp(sc.z, sb, sd)};
            local_acc.append_sculpted_pad(
                sc_c, side_ax, to_hub, lw * 0.72f, lr * 0.64f, lthick * 0.78f, 5, 7, j_th, j_th, 1.0f,
                BoneMaterialKind::MammaryParenchyma, 0.16f, 0.0f, 0.14f, sb, sd, 222u);
          }

          const V3 duct_mid = lerp3(lobe_c, st.apex_hub, 0.50f) + side_ax * (((l % 2 == 0) ? 0.0022f : -0.0022f) * h_sc);
          const V3 duct_mid_c{duct_mid.x, duct_mid.y,
                              std::min(duct_mid.z, eval_dome_world_z(st, duct_mid.x, duct_mid.y) - st.cover_margin)};
          local_acc.append_curved_tube(
              lobe_c, duct_mid_c, st.apex_hub,
              (is_male ? 0.00025f : 0.00115f) * h_sc, (is_male ? 0.00025f : 0.00088f) * h_sc,
              j_th, j_th, 1.0f, BoneMaterialKind::MammaryParenchyma, is_male ? 0.0f : 0.65f);
        } else {
          const int c_idx = static_cast<int>(local_i - 1u - kLobes);
          const float ph = 2.0f * kPi * static_cast<float>(c_idx) / static_cast<float>(kCooper) + 0.26f;
          const float px0 = st.cx + st.s * std::cos(ph) * mam_rx * 0.56f;
          const float sup_stretch = (ger_rep.applied && !is_male && std::sin(ph) > 0.0f)
                                        ? (0.052f * ger_rep.ptosis_factor_01 * std::sin(ph) * h_sc)
                                        : 0.0f;
          const float py0 = st.y_gland_ctr + std::sin(ph) * mam_ry * 0.54f + sup_stretch;
          const float px1 = st.cx + st.s * std::cos(ph) * mam_rx * 0.28f;
          const float py1 = st.y_gland_ctr + std::sin(ph) * mam_ry * 0.28f;
          const float z0 = std::min(eval_base_sat_z(px0, py0, st.center_chest_z) + 0.0005f,
                                    eval_dome_world_z(st, px0, py0) - st.cover_margin - 0.0010f);
          const float z1 = eval_dome_world_z(st, px1, py1) - st.cover_margin - 0.0010f;
          const float mx = 0.5f * (px0 + px1), my = 0.5f * (py0 + py1) + 0.003f * h_sc;
          const float zm = std::min(0.5f * (z0 + z1) + 0.0020f * h_sc,
                                    eval_dome_world_z(st, mx, my) - st.cover_margin - 0.0010f);
          local_acc.append_curved_tube(
              {px0, py0, z0}, {mx, my, zm}, {px1, py1, z1},
              (is_male ? 0.00025f : 0.00115f) * h_sc, (is_male ? 0.00020f : 0.00080f) * h_sc,
              j_th, j_th, 1.0f, BoneMaterialKind::DeepFasciaAponeurosis);
          const float ph2 = ph + 0.24f;
          const float bx1 = st.cx + st.s * std::cos(ph2) * mam_rx * 0.42f;
          const float by1 = st.y_gland_ctr + std::sin(ph2) * mam_ry * 0.40f;
          const float bz1 = eval_dome_world_z(st, bx1, by1) - st.cover_margin - 0.0010f;
          const float bmx = 0.5f * (mx + bx1), bmy = 0.5f * (my + by1);
          const float bmz = std::min(0.5f * (zm + bz1), eval_dome_world_z(st, bmx, bmy) - st.cover_margin - 0.0010f);
          local_acc.append_curved_tube(
              {mx, my, zm}, {bmx, bmy, bmz}, {bx1, by1, bz1},
              (is_male ? 0.00020f : 0.00080f) * h_sc, (is_male ? 0.00018f : 0.00060f) * h_sc,
              j_th, j_th, 1.0f, BoneMaterialKind::DeepFasciaAponeurosis);
        }
      }, 1u);
      for (const auto& pa : part_accs) merge_tissue_mesh(acc_mam, pa);
      res.mammary_lobes_built += n_sides * kLobes;
      res.cooper_ligaments_built += n_sides * kCooper;
    }
    res.specialized_pads_built += n_sides;
  }
}

// ---------------------------------------------------------------------------------------------
// 4. `Adipose_FacialPads` - true 12-compartment Rohrich & Pessa (2007) / Gierloff (2012)
//    continuous interlocking superficial + deep facial fat mosaic hugging the LIVE skull and
//    mimetic muscles with crisp 2 mm septal boundaries.
// ---------------------------------------------------------------------------------------------
void build_facial_fat_compartments(AttachContext& ctx) {
  AdiposeFasciaResult& res = *ctx.res;
  LiveSubstrateGrid& grid = *ctx.grid;
  const physiology::RegionalSatThicknessMm& sat = *ctx.sat;
  const float h_sc = ctx.h_sc;
  const uint8_t j_cv = ctx.j_cv, j_cr = ctx.j_cr, j_md = ctx.j_md;
  const V3 head_c = ctx.head_c, jaw_c = ctx.jaw_c;
  const bool m_hemi = ctx.m_hemi, do_fac = ctx.do_fac;
  TissueMeshAccum& acc_fac = *ctx.acc_fac;
  // ================================================================================================
  if (do_fac) {
    const float f_sc = std::clamp(sat.facial_malar_mm / 4.8f, 0.72f, 1.35f) * h_sc;
    const float bich_sc = std::cbrt(res.physio.buccal_bichat_vol_cm3_side / 9.8f) * h_sc;
    const V3 head_proj_ref = head_c + V3{0.0f, -0.012f * h_sc, -0.014f * h_sc};
    const V3 jaw_proj_ref  = jaw_c  + V3{0.0f,  0.008f * h_sc, -0.024f * h_sc};

    struct FacialCompSpec {
      V3 ref_c, ctr_hint, ax_u, ax_v;
      float ru, rv, max_thick_m, base_offset_m, crescent_bend, teardrop_taper;
      uint8_t ja, jb;
      float wa, shape_pow;
      BoneMaterialKind mat_kind = BoneMaterialKind::SubcutaneousAdipose;
    };
    std::vector<FacialCompSpec> specs;
    specs.reserve(23u);

    // 4A. Midline Central Forehead Compartment (broad confluent anatomical shield down to glabella!)
    specs.push_back({head_proj_ref, head_c + V3{0.0f, 0.042f * h_sc, 0.072f * h_sc},
                     {1.0f, 0.0f, 0.0f}, {0.0f, 0.94f, -0.34f},
                     0.032f * h_sc, 0.037f * h_sc, 0.0020f * f_sc, 0.0003f, 0.0f, -0.06f,
                     j_cr, j_cr, 1.0f, 3.8f});

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      if (m_hemi && si == 1) continue;

      // 4B. Middle Forehead Compartment (broad confluent tile bridging Central Forehead -> temporal crest!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.042f * h_sc, 0.040f * h_sc, 0.056f * h_sc},
                       {s * 0.72f, 0.04f, -0.69f}, {0.05f * s, 0.94f, -0.32f},
                       0.036f * h_sc, 0.036f * h_sc, 0.0020f * f_sc, 0.0003f, -0.04f, 0.0f,
                       j_cr, j_cr, 1.0f, 3.8f});
      // 4C. ROOF (Retro-Orbicularis Oculi Brow Fat -- sleek crescent hugging full superior orbital rim!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.032f * h_sc, 0.015f * h_sc, 0.068f * h_sc},
                       {s * 0.88f, 0.12f, -0.46f}, {-0.08f * s, 0.97f, 0.22f},
                       0.029f * h_sc, 0.0085f * h_sc, 0.0022f * f_sc, 0.0003f, -0.26f, 0.0f,
                       j_cr, j_cr, 1.0f, 2.8f});
      // 4D. SOOF (Sub-Orbicularis Oculi Fat -- curved infraorbital crescent along full lower orbital rim!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.033f * h_sc, -0.022f * h_sc, 0.066f * h_sc},
                       {s * 0.86f, -0.10f, -0.50f}, {0.10f * s, 0.96f, 0.24f},
                       0.028f * f_sc, 0.0105f * f_sc, 0.0023f * f_sc, 0.0003f, 0.24f, 0.0f,
                       j_cr, j_cr, 1.0f, 2.8f});
      // 4E. Nasolabial Fat Compartment (broad oblique anatomical fold flanking nasal ala -> oral commissure!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.025f * h_sc, -0.045f * h_sc, 0.065f * h_sc},
                       {s * 0.84f, -0.42f, -0.34f}, {s * 0.42f, 0.88f, 0.22f},
                       0.0165f * f_sc, 0.0300f * f_sc, 0.0024f * f_sc, 0.0002f, 0.0f, -0.16f,
                       j_cr, j_md, 0.85f, 3.2f});
      // 4F. Medial Cheek / Malar Superficial Fat Compartment (interlocks flush from infraorbital -> nasolabial -> zygoma!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.041f * h_sc, -0.038f * h_sc, 0.056f * h_sc},
                       {s * 0.70f, -0.14f, -0.70f}, {0.12f * s, 0.97f, 0.20f},
                       0.030f * f_sc, 0.028f * f_sc, 0.0025f * f_sc, 0.0003f, 0.0f, 0.06f,
                       j_cr, j_md, 0.82f, 3.8f});
      // 4G. Middle Cheek Fat Compartment (broad continuous cheek plate bridging malar -> jowl -> masseter!)
      specs.push_back({jaw_proj_ref, head_c + V3{s * 0.054f * h_sc, -0.046f * h_sc, 0.030f * h_sc},
                       {s * 0.34f, -0.08f, -0.93f}, {0.06f * s, 0.99f, 0.10f},
                       0.031f * f_sc, 0.034f * f_sc, 0.0023f * f_sc, 0.0003f, 0.0f, -0.04f,
                       j_cr, j_md, 0.70f, 3.8f});
      // 4H. Lateral Temporal-Cheek Fat Compartment (broad continuous vertical mosaic from temple -> preauricular!)
      specs.push_back({head_proj_ref, head_c + V3{s * 0.062f * h_sc, 0.004f * h_sc, 0.018f * h_sc},
                       {s * 0.20f, 0.0f, 0.98f}, {0.0f, 1.0f, 0.0f},
                       0.038f * f_sc, 0.060f * f_sc, 0.0020f * f_sc, 0.0002f, 0.0f, -0.06f,
                       j_cr, j_cr, 1.0f, 3.8f});
      // 4I. Deep Medial Cheek Fat (DMCF) -- flush sub-malar maxillary cushion!
      specs.push_back({head_proj_ref, head_c + V3{s * 0.031f * h_sc, -0.036f * h_sc, 0.058f * h_sc},
                       {s * 0.80f, -0.20f, -0.56f}, {0.16f * s, 0.94f, 0.28f},
                       0.017f * f_sc, 0.016f * f_sc, 0.0017f * f_sc, -0.0004f, 0.0f, 0.0f,
                       j_cr, j_cr, 1.0f, 3.0f});
      // 4J. Deep Buccal Fat Pad of Bichat -- recessed cleanly inside the buccal hollow!
      specs.push_back({jaw_proj_ref, jaw_c + V3{s * 0.044f * h_sc, 0.012f * h_sc, 0.016f * h_sc},
                       {s * 0.34f, 0.0f, 0.94f}, {0.10f * s, 0.98f, 0.14f},
                       0.0165f * bich_sc, 0.0195f * bich_sc, 0.0024f * bich_sc, -0.0014f, 0.0f, -0.10f,
                       j_cr, j_md, 0.65f, 2.8f, BoneMaterialKind::VisceralAdipose});
      // 4K. Superior & Inferior Jowl Compartment (broad interlocking plate along mandibular border!)
      specs.push_back({jaw_proj_ref, jaw_c + V3{s * 0.036f * h_sc, -0.006f * h_sc, 0.028f * h_sc},
                       {s * 0.65f, -0.14f, -0.74f}, {0.10f * s, 0.98f, 0.14f},
                       0.0290f * f_sc, 0.0235f * f_sc, 0.0023f * f_sc, 0.0003f, 0.0f, -0.05f,
                       j_md, j_md, 1.0f, 3.8f});
    }

    // 4L. Pre-Mental Chin Cushion + Submental Fat Pad beneath mandibular symphysis!
    const float sub_sc = std::clamp(sat.submental_neck_mm / 4.2f, 0.68f, 1.52f) * h_sc;
    specs.push_back({jaw_proj_ref, jaw_c + V3{0.0f, -0.012f * h_sc, 0.048f * h_sc},
                     {1.0f, 0.0f, 0.0f}, {0.0f, 0.94f, 0.34f},
                     0.029f * h_sc, 0.018f * h_sc, 0.0022f * f_sc, 0.0003f, 0.0f, 0.0f,
                     j_md, j_md, 1.0f, 3.6f});
    specs.push_back({jaw_c + V3{0.0f, 0.024f * h_sc, -0.006f * h_sc},
                     jaw_c + V3{0.0f, -0.026f * h_sc, 0.016f * h_sc},
                     {1.0f, 0.0f, 0.0f}, {0.0f, 0.34f, 0.94f},
                     0.034f * sub_sc, 0.021f * sub_sc, 0.0027f * sub_sc, 0.0003f, 0.0f, -0.10f,
                     j_md, j_cv, 0.72f, 3.6f});

    // Build all facial compartments in parallel with exact ray-cone culling of `head_samples`
    // (preserves exact original sample order -> 100% bit-exact 1T == 8T parity!), then merge in order.
    std::vector<TissueMeshAccum> comp_accs(specs.size());
    bs::parallel_for(0u, specs.size(), [&](size_t ci) {
      const auto& c = specs[ci];
      const V3 eu = norm3(c.ax_u);
      V3 ev = c.ax_v - eu * dot3(c.ax_v, eu);
      if (len3(ev) < 0.1f) ev = cross3(eu, {0.0f, 1.0f, 0.0f});
      ev = norm3(ev);
      const V3 dir_c = norm3(c.ctr_hint - c.ref_c);
      float min_cos = 1.0f;
      constexpr int kR = 7, kS = 24;
      for (int ir = 0; ir <= kR; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kR);
        for (int is = 0; is < kS; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kS);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const float se = std::pow(std::pow(std::fabs(cph), c.shape_pow) + std::pow(std::fabs(sph), c.shape_pow) + 1e-6f, -1.0f / c.shape_pow);
          const float org = 1.0f + 0.03f * std::sin(2.0f * ph + 0.7f);
          const float lu = cph * se * c.ru * u * (1.0f + c.teardrop_taper * sph) * org;
          const float lv = sph * se * c.rv * u * org + c.crescent_bend * (cph * cph * u * u) * c.rv;
          min_cos = std::min(min_cos, dot3(norm3(c.ctr_hint + eu * lu + ev * lv - c.ref_c), dir_c));
        }
      }
      LiveSubstrateGrid local_grid;
      const LiveSubstrateGrid* use_grid = &grid;
      if (min_cos > 0.05f && !grid.head_samples.empty()) {
        const float cos_a = std::max(0.0f, min_cos - 1e-4f);
        const float sin_a = std::sqrt(std::max(0.0f, 1.0f - cos_a * cos_a));
        local_grid.head_samples.reserve(grid.head_samples.size() / 4u + 64u);
        for (const auto& s : grid.head_samples) {
          const V3 d = s.p - c.ref_c;
          const float l2 = dot3(d, d);
          if (l2 <= 0.0195f * 0.0195f) continue;
          const float L = std::sqrt(l2);
          const float c_th = std::clamp(dot3(d, dir_c) / L, -1.0f, 1.0f);
          if (c_th < cos_a) {
            const float s_th = std::sqrt(std::max(0.0f, 1.0f - c_th * c_th));
            if (c_th * cos_a + s_th * sin_a <= 0.0f || L * (s_th * cos_a - c_th * sin_a) > 0.023f) continue;
          }
          local_grid.head_samples.push_back(s);
        }
        use_grid = &local_grid;
      }
      comp_accs[ci].append_facial_compartment(
          *use_grid, c.ref_c, c.ctr_hint, c.ax_u, c.ax_v, c.ru, c.rv, c.max_thick_m, c.base_offset_m,
          c.crescent_bend, c.teardrop_taper, c.ja, c.jb, c.wa, c.shape_pow, c.mat_kind);
    }, 1u);
    for (const auto& ca : comp_accs) merge_tissue_mesh(acc_fac, ca);
    res.specialized_pads_built += specs.size();
  }
}

// ---------------------------------------------------------------------------------------------
// 5. `Adipose_StructuralVisceralPads` (`VisceralAdipose = 184u`): C-shaped perirenal /
//    Gerota capsules, fenestrated multi-lobulated greater omentum apron, Y-branching
//    epicardial coronary sulcus fat, Retzius & ischioanal pads, multi-lobulated Hoffa +
//    suprapatellar/prefemoral knee pads, Kager pre-Achilles, cupped heel and plantar pads.
// ---------------------------------------------------------------------------------------------
void build_structural_visceral_pads(AttachContext& ctx) {
  ProceduralSkeleton& skel = *ctx.skel;
  AdiposeFasciaResult& res = *ctx.res;
  LiveSubstrateGrid& grid = *ctx.grid;
  const std::unordered_map<std::string, PartBBox>& pm = *ctx.pm;
  const SkeletonRig& rig = *ctx.rig;
  const physiology::RegionalSatThicknessMm& sat = *ctx.sat;
  const float h_sc = ctx.h_sc, t12_y = ctx.t12_y, l3_y = ctx.l3_y;
  const uint8_t j_pe = ctx.j_pe, j_lu = ctx.j_lu, j_th = ctx.j_th;
  const V3 stern_top = ctx.stern_top, stern_bot = ctx.stern_bot, sym_c = ctx.sym_c, pelv_c = ctx.pelv_c;
  const bool do_str = ctx.do_str;
  TissueMeshAccum& acc_str = *ctx.acc_str;
  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };
  if (do_str) {
    const float vat_sc = std::clamp(res.physio.perirenal_fat_mm / 8.0f, 0.62f, 1.82f) * h_sc;
    const float hof_sc = std::cbrt(res.physio.hoffa_pad_vol_cm3_side / 23.0f) * h_sc;
    const float heel_sc = (sat.plantar_heel_pad_mm / 17.5f) * h_sc;

    // Synthesize 5A(L/R), 5C, 5D, 5E(L/R) concurrently into isolated accumulators, then merge in exact order!
    std::array<TissueMeshAccum, 6> pad_accs{};
    std::array<uint8_t, 6> pad_bridged{};
    bs::parallel_for(0u, 6u, [&](size_t ti) {
      TissueMeshAccum& loc = pad_accs[ti];
      if (ti < 2u) {
        const int si = static_cast<int>(ti);
        const float s = (si == 0) ? 1.0f : -1.0f;
        V3 kid_c{s * 0.052f * h_sc, lerp3(V3{0.0f, t12_y, 0.0f}, V3{0.0f, l3_y, 0.0f}, 0.45f).y + (si == 0 ? 0.008f : -0.008f) * h_sc,
                 pelv_c.z - 0.012f * h_sc};
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_Kidneys", kid_c, 0.068f * h_sc, sn)) {
          kid_c = sn + V3{s * 0.008f * h_sc, 0.0f, -0.011f * h_sc};
          pad_bridged[ti] = 1u;
        }
        loc.append_sculpted_pad(kid_c, {s, 0.0f, 0.28f}, {0.0f, 1.0f, 0.0f},
                                0.025f * vat_sc, 0.052f * vat_sc, 0.017f * vat_sc,
                                10, 14, j_lu, j_th, 0.78f, BoneMaterialKind::VisceralAdipose, 0.10f, 0.42f, 0.12f);
        loc.append_sculpted_pad(kid_c + V3{-s * 0.006f * h_sc, +0.044f * vat_sc, 0.006f * h_sc},
                                {s, 0.25f, 0.2f}, {0.0f, 1.0f, 0.2f},
                                0.018f * vat_sc, 0.018f * vat_sc, 0.014f * vat_sc,
                                7, 10, j_lu, j_th, 0.65f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.30f, 0.11f);
        loc.append_sculpted_pad(kid_c + V3{-s * 0.004f * h_sc, -0.046f * vat_sc, 0.008f * h_sc},
                                {s, -0.25f, 0.2f}, {0.0f, 1.0f, 0.2f},
                                0.020f * vat_sc, 0.021f * vat_sc, 0.015f * vat_sc,
                                7, 10, j_lu, j_pe, 0.82f, BoneMaterialKind::VisceralAdipose, 0.15f, 0.28f, 0.11f);
      } else if (ti == 2u) {
        // 5C. Sleek Y-Branching Epicardial Coronary Sulcus Fat Ribbons (LAD + Diagonal + Right AV Sulcus!)
        const PartBBox* bb_ht = get_bb("Organ_Heart");
        const V3 hc = bb_ht ? bb_ht->ctr : V3{+0.024f * h_sc, lerp3(stern_bot, stern_top, 0.36f).y, stern_bot.z - 0.024f * h_sc};
        auto snap_heart = [&](const V3& q) -> V3 {
          V3 sn{}, hn{};
          if (snap_to_part_vertex(skel, pm, "Organ_Heart", q, 0.060f * h_sc, sn, &hn)) {
            pad_bridged[ti] = 1u;
            return sn + hn * (0.0012f * h_sc);
          }
          return q;
        };
        const float ep_r = std::clamp(res.physio.epicardial_fat_mm * 0.00072f, 0.0022f, 0.0062f);
        const V3 lad0 = snap_heart(hc + V3{+0.004f * h_sc, +0.036f * h_sc, +0.032f * h_sc});
        const V3 lad1 = snap_heart(hc + V3{+0.022f * h_sc, +0.006f * h_sc, +0.038f * h_sc});
        const V3 lad2 = snap_heart(hc + V3{+0.040f * h_sc, -0.026f * h_sc, +0.030f * h_sc});
        loc.append_curved_tube(lad0, lad1, lad2, ep_r * 1.10f, ep_r * 0.45f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
        const V3 diag_end = snap_heart(hc + V3{+0.044f * h_sc, -0.004f * h_sc, +0.024f * h_sc});
        loc.append_curved_tube(lad1, lerp3(lad1, diag_end, 0.5f), diag_end, ep_r * 0.72f, ep_r * 0.32f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
        const V3 rca0 = snap_heart(hc + V3{-0.006f * h_sc, +0.034f * h_sc, +0.032f * h_sc});
        const V3 rca1 = snap_heart(hc + V3{-0.026f * h_sc, +0.004f * h_sc, +0.032f * h_sc});
        const V3 rca2 = snap_heart(hc + V3{-0.018f * h_sc, -0.028f * h_sc, +0.026f * h_sc});
        loc.append_curved_tube(rca0, rca1, rca2, ep_r * 1.15f, ep_r * 0.52f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
      } else if (ti == 3u) {
        // 5D. Retropubic Space of Retzius + Bilateral Pyramidal Ischioanal Fossa Cushions
        const V3 retz_c = sym_c + V3{0.0f, 0.012f * h_sc, -0.014f * h_sc};
        loc.append_sculpted_pad(retz_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.2f},
                                0.026f * h_sc, 0.017f * h_sc, 0.0085f * vat_sc,
                                7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.24f, 0.09f);
        for (int si = 0; si < 2; ++si) {
          const float s = (si == 0) ? 1.0f : -1.0f;
          const V3 isch_c{s * 0.034f * h_sc, sym_c.y - 0.022f * h_sc, pelv_c.z - 0.016f * h_sc};
          loc.append_sculpted_pad(isch_c, {s, 0.0f, 0.2f}, {0.0f, 1.0f, 0.0f},
                                  0.017f * h_sc, 0.023f * h_sc, 0.020f * h_sc,
                                  7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.28f, 0.16f, 0.10f);
        }
      } else {
        // 5E. Complete Bilateral Knee (Hoffa + Alar + Ligamentum Mucosum + Suprapatellar + Prefemoral) & Foot
        const bool is_left = (ti == 4u);
        const char* suf = is_left ? "_L" : "_R";
        const uint8_t j_thg = static_cast<uint8_t>(is_left ? RigJointId::ThighL    : RigJointId::ThighR);
        const uint8_t j_leg = static_cast<uint8_t>(is_left ? RigJointId::LowerLegL : RigJointId::LowerLegR);
        const uint8_t j_ft  = static_cast<uint8_t>(is_left ? RigJointId::FootL     : RigJointId::FootR);
        const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
        const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

        const PartBBox* bb_pat = get_bb(std::string("Patella") + suf);
        const V3 hoffa_c = bb_pat
                               ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.008f * h_sc, bb_pat->bmin.z - 0.007f * h_sc}
                               : (p_kn + V3{0.0f, -0.016f * h_sc, 0.032f * h_sc});
        loc.append_sculpted_pad(hoffa_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, -0.94f},
                                0.024f * hof_sc, 0.017f * hof_sc, 0.012f * hof_sc,
                                9, 12, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.44f, 0.30f, 0.11f);
        for (int w = -1; w <= 1; w += 2) {
          const V3 wing_c = hoffa_c + V3{static_cast<float>(w) * 0.015f * hof_sc, 0.003f * h_sc, -0.004f * h_sc};
          loc.append_sculpted_pad(wing_c, {static_cast<float>(w) * 0.7f, 0.7f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                  0.010f * hof_sc, 0.009f * hof_sc, 0.006f * hof_sc,
                                  6, 8, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.35f, 0.25f, 0.08f);
        }
        loc.append_curved_tube(
            hoffa_c + V3{0.0f, 0.003f * h_sc, -0.008f * h_sc},
            hoffa_c + V3{0.0f, 0.010f * h_sc, -0.022f * h_sc},
            p_kn + V3{0.0f, 0.008f * h_sc, -0.004f * h_sc},
            0.0032f * h_sc, 0.0018f * h_sc, j_leg, j_thg, 0.65f, BoneMaterialKind::VisceralAdipose);
        const V3 supra_c = bb_pat
                               ? V3{bb_pat->ctr.x, bb_pat->bmax.y + 0.010f * h_sc, bb_pat->bmin.z - 0.002f * h_sc}
                               : (p_kn + V3{0.0f, 0.036f * h_sc, 0.028f * h_sc});
        loc.append_sculpted_pad(supra_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.15f},
                                0.016f * h_sc, 0.011f * h_sc, 0.0065f * h_sc,
                                6, 9, j_thg, j_leg, 0.65f, BoneMaterialKind::VisceralAdipose, 0.35f, 0.22f, 0.09f);
        loc.append_sculpted_pad(supra_c + V3{0.0f, 0.006f * h_sc, -0.013f * h_sc}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.10f},
                                0.018f * h_sc, 0.014f * h_sc, 0.0065f * h_sc,
                                6, 9, j_thg, j_thg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.30f, 0.26f, 0.09f);

        const PartBBox* bb_cal = get_bb(std::string("Cal") + suf);
        const V3 kager_c = bb_cal
                               ? V3{bb_cal->ctr.x, bb_cal->bmax.y + 0.022f * h_sc, bb_cal->bmin.z + 0.014f * h_sc}
                               : (p_ak + V3{0.0f, 0.020f * h_sc, -0.028f * h_sc});
        loc.append_sculpted_pad(kager_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.15f},
                                0.013f * h_sc, 0.024f * h_sc, 0.0135f * h_sc,
                                7, 10, j_leg, j_ft, 0.65f, BoneMaterialKind::VisceralAdipose, 0.44f, 0.20f, 0.09f);

        const float cal_hw = bb_cal ? std::clamp((bb_cal->bmax.x - bb_cal->bmin.x) * 0.49f, 0.014f * h_sc, 0.022f * h_sc)
                                    : (0.018f * h_sc);
        const float cal_hl = bb_cal ? std::clamp((bb_cal->bmax.z - bb_cal->bmin.z) * 0.34f, 0.018f * h_sc, 0.026f * h_sc)
                                    : (0.022f * h_sc);
        const V3 heel_c = bb_cal
                              ? V3{bb_cal->ctr.x, bb_cal->bmin.y - 0.0040f * heel_sc, bb_cal->bmin.z + cal_hl * 0.72f}
                              : (p_ak + V3{0.0f, -0.064f * h_sc, -0.024f * h_sc});
        loc.append_sculpted_pad(heel_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                cal_hw, cal_hl, 0.0085f * heel_sc,
                                8, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.14f, 0.44f, 0.06f);

        const PartBBox* bb_m1 = get_bb(std::string("FootMeta1") + suf);
        const PartBBox* bb_m5 = get_bb(std::string("FootMeta5") + suf);
        if (bb_m1 && bb_m5) {
          const V3 ball_c{0.5f * (bb_m1->ctr.x + bb_m5->ctr.x),
                          std::min(bb_m1->bmin.y, bb_m5->bmin.y) - 0.0032f * h_sc,
                          0.5f * (bb_m1->bmax.z + bb_m5->bmax.z) - 0.008f * h_sc};
          const float ball_w = std::clamp(std::fabs(bb_m1->ctr.x - bb_m5->ctr.x) * 0.62f, 0.024f * h_sc, 0.044f * h_sc);
          loc.append_sculpted_pad(ball_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                  ball_w, 0.017f * h_sc, 0.0058f * heel_sc,
                                  7, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.10f, 0.36f, 0.07f);
        }
      }
    }, 1u);

    merge_tissue_mesh(acc_str, pad_accs[0]);
    merge_tissue_mesh(acc_str, pad_accs[1]);
    if (pad_bridged[0] || pad_bridged[1] || pad_bridged[2]) res.bridged_live_organs = true;
    res.specialized_pads_built += 2u;

    // 5B. High-Res Draped Multi-Lobulated Greater Omentum Apron (48x36 continuous scalloped epiploic
    //     fabric with organic gastroepiploic vascular arcade ridges & soft peritoneal dimples -- ZERO square holes!)
    {
      const PartBBox* bb_si = get_bb("Organ_SmallIntestine");
      const float y_top = bb_si ? (bb_si->bmax.y - 0.004f * h_sc) : (t12_y - 0.068f * h_sc);
      const float y_bot = bb_si ? (bb_si->bmin.y + 0.028f * h_sc) : (l3_y - 0.080f * h_sc);
      const float x_half = bb_si ? std::min(0.090f * h_sc, (bb_si->bmax.x - bb_si->bmin.x) * 0.49f) : (0.078f * h_sc);
      const float base_fb_z = bb_si ? (bb_si->bmax.z + 0.004f * h_sc) : (stern_bot.z + 0.004f * h_sc);
      if (bb_si) res.bridged_live_organs = true;

      constexpr int kOU = 48, kOV = 36;
      const size_t n_sheet = static_cast<size_t>(kOU * kOV);
      const uint32_t v_base = static_cast<uint32_t>(acc_str.mesh.positions.size() / 3u);
      const uint8_t mat_va = static_cast<uint8_t>(BoneMaterialKind::VisceralAdipose);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
      const float om_thick = std::clamp(res.physio.omental_thickness_mm * 0.00058f, 0.0034f, 0.0098f);

      std::vector<V3> pts(n_sheet * 2u);
      std::vector<uint8_t> aos(n_sheet * 2u, 226u);
      std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});

      bs::parallel_for(0u, static_cast<size_t>(kOV), [&](size_t iv_u) {
        const int iv = static_cast<int>(iv_u);
        const float vf = static_cast<float>(iv) / static_cast<float>(kOV - 1);
        for (int iu = 0; iu < kOU; ++iu) {
          const float uf = (static_cast<float>(iu) / static_cast<float>(kOU - 1)) * 2.0f - 1.0f;
          const float top_round = 0.86f + 0.14f * smoothstep01(0.0f, 0.24f, vf);
          const float bot_round = 1.0f - 0.16f * vf * vf;
          const float side_wave = 1.0f + 0.04f * std::sin(vf * 4.5f * kPi + uf);
          const float px = uf * x_half * top_round * bot_round * side_wave;
          const float y_top_curved = y_top - 0.015f * h_sc * (uf * uf);
          const float scallop = (0.0110f * std::sin(uf * 3.5f * kPi + 0.35f) +
                                 0.0062f * std::cos(uf * 6.5f * kPi - 0.80f) +
                                 0.0032f * std::sin(uf * 11.0f * kPi)) * h_sc * (1.0f - 0.45f * uf * uf) * std::pow(vf, 1.6f);
          const float arch_bot = 0.020f * h_sc * (uf * uf);
          const float py = y_top_curved * (1.0f - vf) + (y_bot + arch_bot + scallop) * vf;
          const float bowel_z = grid.sample_anterior_bowel_z(px, py, 0.036f * h_sc, base_fb_z - 0.012f * h_sc * uf * uf);
          const float arcade = 0.5f + 0.5f * std::cos(uf * 4.5f * kPi + 0.85f * std::sin(vf * 2.8f * kPi));
          const float lob_mac = 0.5f + 0.5f * std::sin(uf * 7.5f * kPi + 0.6f * vf) * std::cos(vf * 6.5f * kPi - 0.5f * uf);
          const float lob_fin = 0.5f + 0.5f * std::sin(uf * 15.0f * kPi - vf * 5.0f) * std::cos(vf * 13.0f * kPi + uf * 4.0f);
          const float drape_wave = 0.0022f * std::sin(uf * 2.5f * kPi + 0.8f * vf) * std::sin(vf * kPi) * h_sc;
          const float pz_back = bowel_z + 0.0028f * h_sc + drape_wave;
          const float edge_t = smoothstep01(0.0f, 0.14f, 1.0f - std::fabs(uf)) *
                               smoothstep01(0.0f, 0.14f, 1.0f - vf) * smoothstep01(0.0f, 0.10f, vf);
          const float relief = 0.42f + 0.58f * (0.48f * arcade + 0.34f * lob_mac + 0.18f * lob_fin);
          const float pz_front = pz_back + om_thick * (0.18f + 0.82f * edge_t) * relief;
          const size_t idx = static_cast<size_t>(iv * kOU + iu);
          pts[idx] = {px, py, pz_front};
          pts[n_sheet + idx] = {px, py, pz_back};
          const float ao_v = 0.64f + 0.34f * relief;
          aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_v * 255.0f), 140L, 250L));
          aos[n_sheet + idx] = 172u;
        }
      }, 1u);

      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((kOU - 1) * (kOV - 1) * 12));
      auto emit_apron = [&](size_t off, bool back_face) {
        for (int iv = 0; iv + 1 < kOV; ++iv) {
          for (int iu = 0; iu + 1 < kOU; ++iu) {
            const uint32_t a = static_cast<uint32_t>(off + static_cast<size_t>(iv * kOU + iu));
            const uint32_t b = static_cast<uint32_t>(off + static_cast<size_t>(iv * kOU + iu + 1));
            const uint32_t c = static_cast<uint32_t>(off + static_cast<size_t>((iv + 1) * kOU + iu));
            const uint32_t d = static_cast<uint32_t>(off + static_cast<size_t>((iv + 1) * kOU + iu + 1));
            const uint32_t q_ant[6] = {a, c, d, a, d, b};
            const uint32_t q_pos[6] = {a, d, c, a, b, d};
            const uint32_t* qt = back_face ? q_pos : q_ant;
            for (int t = 0; t < 2; ++t) {
              const uint32_t t0 = qt[t * 3 + 0], t1 = qt[t * 3 + 1], t2 = qt[t * 3 + 2];
              const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
              nrms[t0] = nrms[t0] + fn; nrms[t1] = nrms[t1] + fn; nrms[t2] = nrms[t2] + fn;
              tris.push_back(v_base + t0); tris.push_back(v_base + t1); tris.push_back(v_base + t2);
            }
          }
        }
      };
      emit_apron(0u, false);
      emit_apron(n_sheet, true);
      for (size_t i = 0; i < pts.size(); ++i) {
        const V3 vn = (len3(nrms[i]) > 1e-8f) ? norm3(nrms[i]) : V3{0.0f, 0.0f, (i < n_sheet ? 1.0f : -1.0f)};
        acc_str.mesh.positions.push_back(pts[i].x); acc_str.mesh.positions.push_back(pts[i].y); acc_str.mesh.positions.push_back(pts[i].z);
        acc_str.mesh.normals.push_back(vn.x);       acc_str.mesh.normals.push_back(vn.y);       acc_str.mesh.normals.push_back(vn.z);
        acc_str.mesh.vertex_ao.push_back(aos[i]);
        acc_str.mesh.vertex_material.push_back(mat_va);
        acc_str.mesh.vertex_joint_id.push_back(j_lu);
        acc_str.mesh.vertex_joint_id_b.push_back(j_pe);
        acc_str.mesh.vertex_joint_w_a.push_back(0.72f);
        acc_str.mesh.vertex_fiber_oct.push_back(f_oct[0]); acc_str.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      acc_str.mesh.indices.insert(acc_str.mesh.indices.end(), tris.begin(), tris.end());
      ++res.specialized_pads_built;
    }

    for (size_t ti = 2u; ti < 6u; ++ti) merge_tissue_mesh(acc_str, pad_accs[ti]);
    res.specialized_pads_built += 14u;
  }
}

// ---------------------------------------------------------------------------------------------
// 6. `Adipose_PerinealGenital` (`FMA20462`, 7th layer, FULL EDITION ONLY, morph=1, rig=1)
//    plus the final ordered assembly of every accumulated layer onto the skeleton.
// ---------------------------------------------------------------------------------------------
void assemble_adipose_layer_meshes(AttachContext& ctx, const EnvelopeContext& env) {
  ProceduralSkeleton& skel = *ctx.skel;
  AdiposeFasciaResult& res = *ctx.res;
  TissueMeshAccum& acc_fas = *ctx.acc_fas, &acc_fac = *ctx.acc_fac, &acc_tor = *ctx.acc_tor;
  TissueMeshAccum& acc_mam = *ctx.acc_mam, &acc_str = *ctx.acc_str, &acc_lmb = *ctx.acc_lmb;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const BodyGenome& genome = *ctx.genome;
  const bool is_male = ctx.is_male, do_per = ctx.do_per;
  const float h_sc = ctx.h_sc, age_y = ctx.age_y;
  const uint8_t j_pe = ctx.j_pe;
  const V3 sym_c = ctx.sym_c, pelv_c = ctx.pelv_c;
  const std::vector<V3>& pts_sat_intact = env.pts_sat_intact;
  TissueMeshAccum& acc_per = *ctx.acc_per;
  const std::vector<uint8_t>& pr_clean_saved = env.pr_clean_saved;
  // 6. `Adipose_PerinealGenital` (`FMA20462`, 7th Layer -- FULL EDITION ONLY, morph=1, rig=1):
  //    Clinical adult external perineal & genital adipose-mucosal structures anchored to `pts_sat_intact`.
  if (do_per) {
    res.perineal_structures_built = build_adult_perineal_genital_layer(
        acc_per, pts_sat_intact, pr_clean_saved, sym_c, pelv_c, is_male, age_y, h_sc, genome.phenotype, j_pe);
  }
  if (!is_male && age_y > 25.0f && !acc_tor.mesh.positions.empty()) {
    ProceduralBoneMesh* fas_ptr = !acc_fas.mesh.positions.empty() ? &acc_fas.mesh : nullptr;
    ProceduralBoneMesh* per_ptr = (do_per && !acc_per.mesh.positions.empty()) ? &acc_per.mesh : nullptr;
    (void)apply_geriatric_perineal_involution(acc_tor.mesh, fas_ptr, per_ptr, genome, h_sc);
  }
  std::array<TissueMeshAccum*, 7> layers{&acc_fas, &acc_fac, &acc_tor, &acc_mam, &acc_str, &acc_lmb, &acc_per};
#else
  (void)env;
  std::array<TissueMeshAccum*, 6> layers{&acc_fas, &acc_fac, &acc_tor, &acc_mam, &acc_str, &acc_lmb};
#endif
  for (auto* acc : layers) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(acc->mesh));
  }
}

// ---------------------------------------------------------------------------------------------
// 7. Hannah Moeller (#07) C2-Smooth Upper-Torso, Clavicles, Shoulders, Exposed Scapulae/Back,
//    Slender Arms (Deltoid/Elbow/Forearm) & Natural Feminine Bust SAT Refinement.
//    Calibrated directly against the 3D Full-Body OBJ (`output.obj`) and 2K swimsuit refs.
//    Strictly isolated to `hannah_moeller` clean-slate path:
//      - 0.0000 mm drift on neck collar (`yn >= 1.470`), wrist cuffs (`cuff_w == 0`), ankle cuffs
//      - 0.0000 mm bilateral L/R asymmetry (pure symmetric arm centerline + |x| fields)
//      - Pure radial bone-axis arm diffeomorphism & Z-directed trunk relief -> 0 flipped tris
// ---------------------------------------------------------------------------------------------
void refine_hannah_upper_body_sat(
    std::vector<V3>& pts_sat, const std::vector<V3>& nrm_sat, const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff, const std::vector<float>& cuff_w,
    const std::vector<std::vector<uint32_t>>& adj, float st_scale, std::vector<float>& extra_shadow) {
  const size_t nv = pts_sat.size();
  if (nv == 0u || nrm_sat.size() != nv || pr_clean.size() != nv || is_cuff.size() != nv ||
      cuff_w.size() != nv || adj.size() != nv || extra_shadow.size() != nv) return;

  auto sqf = [](float v) noexcept -> float { return v * v; };
  const float inv_sc = 1.0f / std::max(0.5f, st_scale);

  // 1. Bilaterally symmetric live arm centerline `(cx_bin(yn), cz_bin(yn))` across yn in [0.86..1.34]
  constexpr int kArmBins = 17;
  constexpr float kArmYLo = 0.86f, kArmYHi = 1.34f;
  std::array<float, kArmBins> cx_sum{}, cz_sum{}, cx_bin{}, cz_bin{};
  std::array<int, kArmBins> c_cnt{};
  for (size_t i = 0u; i < nv; ++i) {
    if (pr_clean[i] != 1u && pr_clean[i] != 2u) continue;
    const float yn = pts_sat[i].y * inv_sc;
    if (yn < kArmYLo - 0.02f || yn > kArmYHi + 0.02f) continue;
    const size_t ku = static_cast<size_t>(std::clamp(
        static_cast<int>(std::lround((yn - kArmYLo) / (kArmYHi - kArmYLo) * static_cast<float>(kArmBins - 1))), 0, kArmBins - 1));
    cx_sum[ku] += std::fabs(pts_sat[i].x) * inv_sc;
    cz_sum[ku] += pts_sat[i].z * inv_sc;
    ++c_cnt[ku];
  }
  for (int k = 0; k < kArmBins; ++k) {
    const size_t ku = static_cast<size_t>(k);
    if (c_cnt[ku] >= 4) { const float inv_c = 1.0f / static_cast<float>(c_cnt[ku]); cx_bin[ku] = cx_sum[ku] * inv_c; cz_bin[ku] = cz_sum[ku] * inv_c; }
    else if (k > 0) { cx_bin[ku] = cx_bin[ku - 1u]; cz_bin[ku] = cz_bin[ku - 1u]; }
  }
  for (int k = kArmBins - 2; k >= 0; --k) {
    const size_t ku = static_cast<size_t>(k);
    if (c_cnt[ku] < 4) { cx_bin[ku] = cx_bin[ku + 1u]; cz_bin[ku] = cz_bin[ku + 1u]; }
  }
  for (int sm = 0; sm < 2; ++sm) {
    auto nx_b = cx_bin, nz_b = cz_bin;
    for (int k = 1; k + 1 < kArmBins; ++k) {
      const size_t ku = static_cast<size_t>(k);
      nx_b[ku] = 0.25f * cx_bin[ku - 1u] + 0.50f * cx_bin[ku] + 0.25f * cx_bin[ku + 1u];
      nz_b[ku] = 0.25f * cz_bin[ku - 1u] + 0.50f * cz_bin[ku] + 0.25f * cz_bin[ku + 1u];
    }
    cx_bin = nx_b; cz_bin = nz_b;
  }

  auto sample_arm_ctr = [&](float yn, float& out_cx, float& out_cz) noexcept {
    const float f = std::clamp(
        (yn - kArmYLo) / (kArmYHi - kArmYLo) * static_cast<float>(kArmBins - 1),
        0.0f, static_cast<float>(kArmBins - 1) - 1e-4f);
    const size_t k0 = static_cast<size_t>(std::floor(f));
    const float t = f - static_cast<float>(k0);
    out_cx = cx_bin[k0] * (1.0f - t) + cx_bin[k0 + 1u] * t;
    out_cz = cz_bin[k0] * (1.0f - t) + cz_bin[k0 + 1u] * t;
  };

  // 2. Apply C2-smooth anatomical refinements (preserving exact 0.0000 mm cuff/collar seams)
  std::vector<float> breast_polish_w(nv, 0.0f);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (is_cuff[i]) continue;
      const uint8_t pr = pr_clean[i];
      if (pr != 0u && pr != 1u && pr != 2u) continue;

      const V3& p = pts_sat[i];
      const V3& n = nrm_sat[i];
      const float yn = p.y * inv_sc;
      const float axn = std::fabs(p.x) * inv_sc;
      const float zn = p.z * inv_sc;
      const float sgn = (p.x >= 0.0f) ? 1.0f : -1.0f;

      // Strict 0.0000 mm seam guards: neck collar begins at yn = 1.4723, wrist cuff at yn = 0.854..0.885
      const float neck_safe = 1.0f - smoothstep01(1.452f, 1.470f, yn);
      const float wrist_safe = cuff_w[i] * smoothstep01(0.882f, 0.908f, yn);

      float dx = 0.0f;
      float dy = 0.0f;
      float dz = 0.0f;
      float sh_ao = 0.0f;

      // A. Shared superior shoulder / acromion cap elevation across pr == 0, 1, 2 (0.000 mm seam step)
      if (yn > 1.340f && yn < 1.470f && axn > 0.100f && axn < 0.240f && n.y > 0.12f) {
        const float sh_top_w = smoothstep01(0.105f, 0.168f, axn) *
                               (1.0f - smoothstep01(0.198f, 0.238f, axn)) *
                               smoothstep01(1.345f, 1.388f, yn) *
                               (1.0f - smoothstep01(1.438f, 1.466f, yn)) *
                               smoothstep01(0.14f, 0.60f, n.y) * neck_safe;
        dy += 0.0034f * sh_top_w * st_scale;
      }

      if (pr == 0u) {
        // B1. Neck-base, suprasternal notch, S-curved clavicles, supra/infraclavicular hollows,
        //     Mohrenheim deltopectoral groove, subtle SCM V-tendons & concave trapezius transition
        //     (aligned coherently with skin_system.cpp y_clav = 1.420 + 0.015 * smoothstep(0.025..0.125)).
        if (yn > 1.315f && yn < 1.470f && neck_safe > 1e-4f) {
          const float y_clav = 1.418f + 0.015f * smoothstep01(0.024f, 0.132f, axn);
          const float clav_x = smoothstep01(0.018f, 0.036f, axn) * (1.0f - smoothstep01(0.132f, 0.158f, axn));
          const float ant_cl_w = smoothstep01(-0.010f, 0.024f, zn) * smoothstep01(0.10f, 0.52f, n.z) * neck_safe;

          const float jug_w = std::exp(-sqf((yn - 1.419f) / 0.0145f)) * std::exp(-sqf(axn / 0.019f)) * ant_cl_w;
          const float clav_s = 1.0f - 0.25f * smoothstep01(0.068f, 0.128f, axn);
          const float clav_r = std::exp(-sqf((yn - y_clav) / 0.0095f)) * clav_x * clav_s * ant_cl_w;
          const float sc_head = std::exp(-sqf((axn - 0.025f) / 0.010f)) *
                                std::exp(-sqf((yn - 1.418f) / 0.010f)) * ant_cl_w;
          const float sup_x = smoothstep01(0.030f, 0.052f, axn) * (1.0f - smoothstep01(0.110f, 0.140f, axn));
          const float sup_f = std::exp(-sqf((yn - (y_clav + 0.020f)) / 0.0145f)) * sup_x *
                              smoothstep01(-0.018f, 0.018f, zn) * neck_safe;
          const float inf_f = std::exp(-sqf((yn - (y_clav - 0.025f)) / 0.0185f)) * clav_x * ant_cl_w;
          const float dp_x_line = 0.112f + 0.022f * clamp01((yn - 1.335f) / 0.075f);
          const float dp_g = std::exp(-sqf((axn - dp_x_line) / 0.016f)) *
                             smoothstep01(1.325f, 1.350f, yn) * (1.0f - smoothstep01(1.392f, 1.418f, yn)) * ant_cl_w;
          const float scm_u = clamp01((yn - 1.418f) / 0.052f);
          const float scm_x = 0.015f + 0.022f * scm_u;
          const float scm_r = std::exp(-sqf((axn - scm_x) / 0.0105f)) *
                              smoothstep01(1.412f, 1.425f, yn) * (1.0f - smoothstep01(1.448f, 1.466f, yn)) * ant_cl_w;
          const float trap_conc = std::exp(-sqf((axn - 0.068f) / 0.022f)) *
                                  smoothstep01(1.422f, 1.438f, yn) * (1.0f - smoothstep01(1.454f, 1.468f, yn)) *
                                  (1.0f - 0.50f * smoothstep01(0.45f, 0.85f, -n.z)) * neck_safe;

          dz += (-0.0044f * jug_w + 0.0024f * clav_r + 0.0012f * sc_head - 0.0044f * sup_f -
                 0.0025f * inf_f - 0.0023f * dp_g + 0.0015f * scm_r) * st_scale;
          dx += (n.x * (-0.0018f * trap_conc)) * st_scale;
          dy += (n.y * (-0.0018f * trap_conc) - 0.0014f * sup_f) * st_scale;
          // Keep jugular/supraclavicular SAT AO subtle so it complements skin_system.cpp without double-darkening
          sh_ao += 0.06f * jug_w + 0.05f * sup_f + 0.07f * inf_f + 0.08f * dp_g;
        }

        // B2. Exposed upper-back anatomy around the narrow v254 racerback Y-cut & lower back:
        //     scapular blades/spines/medial borders, inferior angle, posterior axillary fold,
        //     smooth thoracic-to-lumbar spinal groove, paraspinal erector spinae & PSIS Dimples of Venus.
        if (yn > 0.915f && yn < 1.455f && zn < -0.022f && n.z < -0.14f) {
          const float post_z_w = smoothstep01(-0.025f, -0.068f, zn) * smoothstep01(0.15f, 0.55f, -n.z);
          const float scap_blade = std::exp(-sqf((axn - 0.082f) / 0.030f)) *
                                   std::exp(-sqf((yn - 1.302f) / 0.048f)) * post_z_w * neck_safe;
          const float y_spine = 1.335f + 0.0306f * clamp01((axn - 0.050f) / 0.085f);
          const float scap_spine = std::exp(-sqf((yn - y_spine) / 0.015f)) *
                                   smoothstep01(0.046f, 0.065f, axn) * (1.0f - smoothstep01(0.116f, 0.140f, axn)) *
                                   post_z_w * neck_safe;
          const float scap_inf = std::exp(-sqf((axn - 0.076f) / 0.018f)) *
                                 std::exp(-sqf((yn - 1.242f) / 0.020f)) * post_z_w * neck_safe;
          const float scap_med_trough = std::exp(-sqf((axn - 0.046f) / 0.016f)) *
                                        smoothstep01(1.235f, 1.265f, yn) * (1.0f - smoothstep01(1.340f, 1.375f, yn)) *
                                        post_z_w * neck_safe;
          const float supra_trim = std::exp(-sqf((yn - 1.388f) / 0.026f)) *
                                   smoothstep01(0.015f, 0.040f, axn) * (1.0f - smoothstep01(0.095f, 0.130f, axn)) *
                                   post_z_w * neck_safe;
          const float y_pax = 1.225f + 0.052f * clamp01((axn - 0.088f) / 0.044f);
          const float pax_env = smoothstep01(0.082f, 0.100f, axn) * (1.0f - smoothstep01(0.120f, 0.140f, axn)) *
                                post_z_w;
          const float pax_ridge = std::exp(-sqf((yn - y_pax) / 0.019f)) * pax_env;
          const float pax_hollow = std::exp(-sqf((yn - (y_pax - 0.025f)) / 0.019f)) * pax_env;
          const float spine_env = smoothstep01(0.955f, 1.005f, yn) * (1.0f - smoothstep01(1.355f, 1.405f, yn)) *
                                  post_z_w * neck_safe;
          const float furrow_w = std::exp(-sqf(axn / 0.018f)) * spine_env;
          const float erect_w = std::exp(-sqf((axn - 0.038f) / 0.020f)) *
                                smoothstep01(0.980f, 1.040f, yn) * (1.0f - smoothstep01(1.255f, 1.315f, yn)) *
                                post_z_w;
          const float venus_w = std::exp(-sqf((axn - 0.044f) / 0.016f)) *
                                std::exp(-sqf((yn - 0.962f) / 0.017f)) * post_z_w;

          dz += (-0.0028f * scap_blade - 0.0017f * scap_spine - 0.0013f * scap_inf + 0.0018f * scap_med_trough +
                 0.0024f * supra_trim - 0.0015f * pax_ridge + 0.0013f * pax_hollow +
                 0.0026f * furrow_w - 0.0017f * erect_w + 0.0026f * venus_w) * st_scale;
          sh_ao += 0.08f * scap_med_trough + 0.07f * pax_hollow + 0.09f * furrow_w + 0.10f * venus_w;
        }

        // B3. Uncompressed natural 22y Mallucci 45:55 athletic teardrop bare bust contour & curved IMF
        //     Pure spatial zn mask avoids normal-shearing across fine base-atlas areola stars (0 flipped tris!);
        //     elastic swimsuits subsequently compress & lift this living tissue to match 2K swimsuit refs.
        if (yn > 1.120f && yn < 1.365f && zn > 0.022f) {
          const float bust_z_w = smoothstep01(0.026f, 0.072f, zn);
          const float dy_b = yn - 1.232f;
          const float sig_yb = (dy_b >= 0.0f) ? 0.060f : 0.042f;
          const float bust_dome = std::exp(-sqf((axn - 0.075f) / 0.048f)) *
                                  std::exp(-sqf(dy_b / sig_yb)) *
                                  smoothstep01(0.014f, 0.042f, axn) * bust_z_w;
          const float bust_low = std::exp(-sqf((axn - 0.076f) / 0.042f)) *
                                 std::exp(-sqf((yn - 1.202f) / 0.028f)) *
                                 smoothstep01(0.018f, 0.045f, axn) * bust_z_w;
          const float bust_lat = std::exp(-sqf((axn - 0.108f) / 0.031f)) *
                                 std::exp(-sqf((yn - 1.228f) / 0.045f)) *
                                 smoothstep01(0.018f, 0.058f, zn);
          const float stern_cleft = std::exp(-sqf(axn / 0.022f)) *
                                    std::exp(-sqf((yn - 1.242f) / 0.045f)) * bust_z_w;
          const float y_imf = 1.168f + 0.011f * smoothstep01(0.078f, 0.128f, axn);
          const float imf_tuck = std::exp(-sqf((yn - y_imf) / 0.017f)) *
                                 smoothstep01(0.034f, 0.062f, axn) * (1.0f - smoothstep01(0.112f, 0.140f, axn)) *
                                 bust_z_w;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          // Subtle C2 subareolar fullness dome (+1.5 mm centered on athletic breast meridian; inside swimsuit margin)
          const float subar_mound = std::exp(-sqf((axn - 0.077f) / 0.024f)) *
                                    std::exp(-sqf((yn - 1.216f) / 0.024f)) * bust_z_w;
#else
          const float subar_mound = 0.0f;
#endif

          dz += (0.0156f * bust_dome + 0.0044f * bust_low + 0.0015f * subar_mound - 0.0038f * stern_cleft -
                 0.0026f * imf_tuck + 0.0038f * bust_lat) * st_scale;
          dx += (sgn * 0.0024f * bust_lat) * st_scale;
          dy += (-0.0030f * bust_dome * smoothstep01(1.245f, 1.185f, yn) - 0.0018f * bust_low) * st_scale;
          sh_ao += 0.08f * imf_tuck;
          breast_polish_w[i] = smoothstep01(1.150f, 1.188f, yn) * (1.0f - smoothstep01(1.306f, 1.342f, yn)) *
                               smoothstep01(0.018f, 0.045f, axn) * (1.0f - smoothstep01(0.128f, 0.158f, axn)) *
                               bust_z_w;
        }
      } else {
        // C. Slender feminine arms: pure radial diffeomorphic sculpt around symmetric bone centerline
        //    (deltoid cap, biceps/triceps contour, olecranon/epicondyles/antecubital fossa, brachioradialis).
        float cx_arm = 0.0f;
        float cz_arm = 0.0f;
        sample_arm_ctr(yn, cx_arm, cz_arm);
        const float u_lat = axn - cx_arm;
        const float v_ant = zn - cz_arm;
        const float r_loc = std::max(0.016f, std::hypot(u_lat, v_ant));
        const float inv_r = 1.0f / r_loc;
        const float dir_x = sgn * (u_lat * inv_r);
        const float dir_z = v_ant * inv_r;
        const float w_lat = clamp01(u_lat * inv_r);
        const float w_med = clamp01(-u_lat * inv_r);
        const float w_ant = clamp01(v_ant * inv_r);
        const float w_pos = clamp01(-v_ant * inv_r);
        const float axilla_safe = 1.0f - smoothstep01(1.230f, 1.275f, yn) * w_med;

        const float med_bi_trim = std::exp(-sqf((yn - 1.205f) / 0.032f)) * w_med * axilla_safe * cuff_w[i];
        const float delt_cap = std::exp(-sqf((yn - 1.326f) / 0.038f)) * w_lat * cuff_w[i];
        const float delt_trans = std::exp(-sqf((yn - 1.242f) / 0.025f)) * w_lat * cuff_w[i];
        const float bi_sul = std::exp(-sqf((yn - 1.185f) / 0.045f)) *
                             std::exp(-sqf((v_ant - 0.002f) / 0.014f)) * w_lat * cuff_w[i];
        const float tri_head = std::exp(-sqf((yn - 1.198f) / 0.042f)) * w_pos * cuff_w[i];
        const float olec_c = std::exp(-sqf((yn - 1.078f) / 0.017f)) * std::exp(-sqf(u_lat / 0.014f)) *
                             w_pos * cuff_w[i];
        const float olec_side = std::exp(-sqf((yn - 1.084f) / 0.020f)) *
                                std::exp(-sqf((std::fabs(u_lat) - 0.021f) / 0.011f)) * w_pos * cuff_w[i];
        const float epi_m = std::exp(-sqf((yn - 1.085f) / 0.025f)) * w_med * cuff_w[i];
        const float ant_fossa = std::exp(-sqf((yn - 1.066f) / 0.018f)) * std::exp(-sqf(u_lat / 0.016f)) *
                                w_ant * cuff_w[i];
        const float w_brach = clamp01((v_ant + 0.35f * u_lat) * inv_r);
        const float brachio_w = std::exp(-sqf((yn - 1.002f) / 0.044f)) * w_brach * wrist_safe;
        const float fore_ant_fill = std::exp(-sqf((yn - 0.945f) / 0.046f)) * w_ant * wrist_safe;
        const float fore_ml_slim = std::exp(-sqf((yn - 0.922f) / 0.034f)) *
                                   (w_lat * w_lat + w_med * w_med) * wrist_safe;

        const float dr_arm = (-0.0032f * med_bi_trim + 0.0022f * delt_cap - 0.0022f * delt_trans -
                              0.0013f * bi_sul + 0.0018f * tri_head +
                              0.0025f * olec_c - 0.0018f * olec_side + 0.0018f * epi_m - 0.0024f * ant_fossa +
                              0.0036f * brachio_w + 0.0022f * fore_ant_fill - 0.0016f * fore_ml_slim) * st_scale;
        dx += dir_x * dr_arm;
        dz += dir_z * dr_arm;
        sh_ao += 0.08f * ant_fossa + 0.07f * olec_side + 0.04f * bi_sul;
      }

      pts_sat[i].x += dx;
      pts_sat[i].y += dy;
      pts_sat[i].z += dz;
      if (sh_ao > 0.005f) {
        extra_shadow[i] = std::min(0.24f, extra_shadow[i] + sh_ao);
      }
    }
  }, 256u);

  // 3. Erase stranded legacy BENV0002 lateral pale nipple star via automatic high-density vertex-star
  //    detection (zero hardcoded height offsets!) + 3-term linear plane fit over the tight clean outer
  //    annulus (`r in [11..22 mm]`) in local lateral-wall normal frame `(t_u, t_v, n_w)` -> 0 double-bump!
  {
    const float r_in = 0.0110f * st_scale, r_out = 0.0235f * st_scale, r_erase = 0.0145f * st_scale;
    const float r_dens = 0.0085f * st_scale;
    std::vector<uint32_t> ant_b;
    ant_b.reserve(640u);
    for (size_t i = 0u; i < nv; ++i) {
      if (pr_clean[i] != 0u || is_cuff[i]) continue;
      const float ax = std::fabs(pts_sat[i].x), y = pts_sat[i].y, z = pts_sat[i].z;
      if (ax > 0.055f * st_scale && ax < 0.145f * st_scale &&
          y > 1.12f * st_scale && y < 1.32f * st_scale && z > 0.065f * st_scale) {
        ant_b.push_back(static_cast<uint32_t>(i));
      }
    }
    bs::parallel_for(0u, 2u, [&](size_t si_u) {
      const float sgn = (si_u == 0u) ? 1.0f : -1.0f;
      V3 p0{0.0f, 0.0f, 0.0f};
      int best_d = 0;
      for (uint32_t vi : ant_b) {
        const V3 pi = pts_sat[vi];
        if (pi.x * sgn < 0.082f * st_scale || pi.x * sgn > 0.120f * st_scale || pi.z < 0.095f * st_scale) continue;
        int dcnt = 0;
        for (uint32_t vj : ant_b) {
          if (pts_sat[vj].x * sgn <= 0.0f) continue;
          if (len3(pts_sat[vj] - pi) < r_dens) ++dcnt;
        }
        if (dcnt > best_d) { best_d = dcnt; p0 = pi; }
      }
      if (best_d < 20) return;
      {
        V3 sc{0.0f, 0.0f, 0.0f}; int cc = 0;
        for (uint32_t vj : ant_b) {
          if (pts_sat[vj].x * sgn <= 0.0f) continue;
          if (len3(pts_sat[vj] - p0) < 0.0065f * st_scale) { sc = sc + pts_sat[vj]; ++cc; }
        }
        if (cc > 0) p0 = sc * (1.0f / static_cast<float>(cc));
      }
      const V3 n_w = norm3({sgn * 0.58f, 0.0f, 0.815f});
      const V3 t_u = norm3({sgn * 0.815f, 0.0f, -0.58f});
      const V3 t_v{0.0f, 1.0f, 0.0f};
      double A[3][4]{};
      int cnt = 0;
      for (uint32_t vi : ant_b) {
        if (pts_sat[vi].x * sgn <= 0.0f) continue;
        const V3 dp = pts_sat[vi] - p0;
        const float u = dot3(dp, t_u), v = dot3(dp, t_v), h = dot3(dp, n_w);
        const float r = std::hypot(u, v);
        if (r < r_in || r > r_out || std::fabs(h) > 0.024f * st_scale) continue;
        const double b[3] = {1.0, u, v};
        const double dr = static_cast<double>(r - 0.015f * st_scale);
        const double w = std::exp(-(dr * dr) / (0.0065 * 0.0065));
        for (int r0 = 0; r0 < 3; ++r0) {
          for (int c0 = 0; c0 < 3; ++c0) A[r0][c0] += w * b[r0] * b[c0];
          A[r0][3] += w * b[r0] * static_cast<double>(h);
        }
        ++cnt;
      }
      if (cnt < 8) return;
      for (int k = 0; k < 3; ++k) A[k][k] += 1e-8;
      bool ok = true;
      for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r0 = col + 1; r0 < 3; ++r0) if (std::fabs(A[r0][col]) > std::fabs(A[piv][col])) piv = r0;
        if (std::fabs(A[piv][col]) < 1e-12) { ok = false; break; }
        if (piv != col) for (int c0 = col; c0 <= 3; ++c0) std::swap(A[col][c0], A[piv][c0]);
        for (int r0 = col + 1; r0 < 3; ++r0) {
          const double f = A[r0][col] / A[col][col];
          for (int c0 = col; c0 <= 3; ++c0) A[r0][c0] -= f * A[col][c0];
        }
      }
      if (!ok) return;
      double cf[3]{};
      for (int r0 = 2; r0 >= 0; --r0) {
        double s = A[r0][3];
        for (int c0 = r0 + 1; c0 < 3; ++c0) s -= A[r0][c0] * cf[c0];
        cf[r0] = s / A[r0][r0];
      }
      for (uint32_t vi : ant_b) {
        if (pts_sat[vi].x * sgn <= 0.0f) continue;
        const V3 dp = pts_sat[vi] - p0;
        const float u = dot3(dp, t_u), v = dot3(dp, t_v), h = dot3(dp, n_w);
        const float r = std::hypot(u, v);
        if (r >= r_erase || std::fabs(h) > 0.020f * st_scale) continue;
        const float rn = clamp01(r / r_erase);
        const float h_fit = static_cast<float>(cf[0] + cf[1] * u + cf[2] * v) +
                            0.00085f * (1.0f - rn * rn) * st_scale;
        const float w = 1.0f - smoothstep01(0.0095f * st_scale, r_erase, r);
        pts_sat[vi] = pts_sat[vi] + n_w * ((h_fit - h) * w);
        breast_polish_w[vi] = std::max(breast_polish_w[vi], w);
      }
    }, 1u);
  }

  // 4. Localized 4-pass C2 polish strictly over the anterior breast-perimeter transition
  //    to remove residual base-atlas papilla/IMF facets while preserving smooth feminine fullness.
  std::vector<V3> nxt(nv);
  for (int pass = 0; pass < 4; ++pass) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (breast_polish_w[i] < 0.01f || is_cuff[i] || adj[i].empty()) { nxt[i] = pts_sat[i]; continue; }
        V3 avg{0.0f, 0.0f, 0.0f};
        for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        nxt[i] = pts_sat[i] + (avg - pts_sat[i]) * (0.24f * breast_polish_w[i]);
      }
    }, 256u);
    pts_sat.swap(nxt);
  }
}

}  // namespace adipose_detail

// ---------------------------------------------------------------------------------------------
// 8. Age-Continuous (25 -> 90y) Regnault Grade-IV Pendulous Teardrop Standing Sculpt
//    (`geriatric_ptosis_physics.h`). Strictly 0.000 mm no-op for `age_years <= 25.0`; active
//    across ALL female presets including `hannah_moeller` with exact `morph=1, rig=1` topology.
// ---------------------------------------------------------------------------------------------
namespace {

using adipose_detail::V3; using adipose_detail::clamp01; using adipose_detail::cross3;
using adipose_detail::norm3; using adipose_detail::smoothstep01;

inline bool finite3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline V3 get_p(const ProceduralBoneMesh& m, size_t i) noexcept { return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]}; }
inline void set_p(ProceduralBoneMesh& m, size_t i, const V3& p) noexcept { m.positions[i * 3u] = p.x; m.positions[i * 3u + 1u] = p.y; m.positions[i * 3u + 2u] = p.z; }
inline V3 get_n(const ProceduralBoneMesh& m, size_t i) noexcept {
  return (m.normals.size() == m.positions.size()) ? norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
}
inline void sub_ao(ProceduralBoneMesh& m, size_t i, float drop, int lo) noexcept {
  if (i >= m.vertex_ao.size() || drop <= 0.5f) return;
  m.vertex_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(m.vertex_ao[i]) - static_cast<int>(std::lround(drop)), lo, 255));
}

void recompute_mesh_normals_inplace(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  if (nv < 3u || nt == 0u) return;
  std::vector<V3> face_n(nt, {0.0f, 0.0f, 0.0f});
  auto eval_faces = [&](size_t b, size_t e) {
    for (size_t ti = b; ti < e; ++ti) {
      const size_t t = ti * 3u;
      const uint32_t ia = m.indices[t], ib = m.indices[t + 1u], ic = m.indices[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      face_n[ti] = cross3(get_p(m, ib) - get_p(m, ia), get_p(m, ic) - get_p(m, ia));
    }
  };
  if (nt >= 24576u) bs::parallel_for_range(0u, nt, eval_faces, 1024u);
  else eval_faces(0u, nt);
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t ti = 0u; ti < nt; ++ti) {
    const uint32_t ia = m.indices[ti * 3u], ib = m.indices[ti * 3u + 1u], ic = m.indices[ti * 3u + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const V3& fn = face_n[ti];
    acc[ia] = acc[ia] + fn; acc[ib] = acc[ib] + fn; acc[ic] = acc[ic] + fn;
  }
  m.normals.resize(nv * 3u);
  auto norm_verts = [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 u = norm3(acc[i]);
      m.normals[i * 3u] = u.x; m.normals[i * 3u + 1u] = u.y; m.normals[i * 3u + 2u] = u.z;
    }
  };
  if (nv >= 16384u) bs::parallel_for_range(0u, nv, norm_verts, 1024u);
  else norm_verts(0u, nv);
}

void build_mesh_adj_seam(
    const ProceduralBoneMesh& m, std::vector<std::vector<uint32_t>>& adj, std::vector<float>& seam_safe) {
  const size_t nv = m.positions.size() / 3u;
  adj.assign(nv, std::vector<uint32_t>{});
  seam_safe.assign(nv, 1.0f);
  if (nv < 3u || m.indices.size() < 3u) return;
  std::vector<uint32_t> deg(nv, 0u);
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    deg[a] += 2u; deg[b] += 2u; deg[c] += 2u;
  }
  for (size_t i = 0u; i < nv; ++i) adj[i].reserve(deg[i]);
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
  }
  std::vector<uint8_t> ring(nv, 255u);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      auto& nb = adj[i];
      if (nb.empty()) continue;
      std::sort(nb.begin(), nb.end());
      const uint32_t self = static_cast<uint32_t>(i);
      for (size_t k = 0u; k < nb.size();) {
        size_t j = k + 1u;
        while (j < nb.size() && nb[j] == nb[k]) ++j;
        const size_t cnt = j - k;
        if ((nb[k] != self && cnt == 1u) || (nb[k] == self && cnt == 2u)) ring[i] = 0u;
        k = j;
      }
      nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
  }, 512u);
  std::vector<uint8_t> nxt(nv);
  for (uint8_t r = 0u; r < 3u; ++r) {
    for (size_t i = 0u; i < nv; ++i) {
      uint8_t cur = ring[i];
      if (cur == 255u) {
        for (uint32_t nb : adj[i]) if (ring[nb] == r) { cur = static_cast<uint8_t>(r + 1u); break; }
      }
      nxt[i] = cur;
    }
    ring.swap(nxt);
  }
  constexpr std::array<float, 4u> kRW{0.0f, 0.25f, 0.65f, 0.92f};
  for (size_t i = 0u; i < nv; ++i) seam_safe[i] = (ring[i] < 4u) ? kRW[ring[i]] : 1.0f;
}

void fair_masked_taubin(
    ProceduralBoneMesh& m, const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<float>& fw, const std::vector<float>& ss, int passes, float lam, float mu) {
  const size_t nv = m.positions.size() / 3u;
  if (nv < 4u || adj.size() != nv || fw.size() != nv || ss.size() != nv) return;
  std::vector<V3> cur(nv);
  for (size_t i = 0u; i < nv; ++i) cur[i] = get_p(m, i);
  std::vector<V3> nxt = cur;
  for (int p = 0; p < passes; ++p) {
    for (float k : {lam, mu}) {
      auto step = [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const float w = fw[i] * ss[i];
          if (w < 0.01f || adj[i].empty()) { nxt[i] = cur[i]; continue; }
          V3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + cur[nb];
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
          const V3 c = cur[i] + (avg - cur[i]) * (k * w);
          nxt[i] = finite3(c) ? c : cur[i];
        }
      };
      if (nv >= 16384u) bs::parallel_for_range(0u, nv, step, 1024u);
      else step(0u, nv);
      cur.swap(nxt);
    }
  }
  for (size_t i = 0u; i < nv; ++i) set_p(m, i, cur[i]);
}

}  // namespace

GeriatricStandingSculptReport apply_geriatric_grade4_standing_sculpt(
    ProceduralBoneMesh& torso_sat,
    ProceduralBoneMesh* deep_fascia,
    const BodyGenome& genome,
    float h_scale) {
  GeriatricStandingSculptReport rep{};
  const float ptosis_01 = eval_geriatric_ptosis_factor(genome);
  rep.ptosis_factor_01 = ptosis_01;
  if (ptosis_01 <= 1e-4f || genome.sex == BiologicalSex::Male) return rep;

  const size_t nv = torso_sat.positions.size() / 3u;
  if (nv < 64u || torso_sat.indices.size() < 96u) return rep;
  const float hs = std::clamp(h_scale, 0.72f, 1.32f), inv_hs = 1.0f / hs;
  const float pt_sen = smoothstep01(0.22f, 1.00f, ptosis_01);

  std::vector<std::vector<uint32_t>> adj;
  std::vector<float> seam_safe;
  build_mesh_adj_seam(torso_sat, adj, seam_safe);

  // Measure live standing anterior ribcage + abdominal wall z_wall(yn, axn) down to pubis
  constexpr size_t kB = 28u;
  constexpr float kY0 = 0.84f, kY1 = 1.42f;
  std::array<float, kB> zm{}, zl{};
  std::array<int, kB> cm{}, cl{};
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = get_p(torso_sat, i);
    const float yn = p.y * inv_hs, zn = p.z * inv_hs, ax = std::fabs(p.x) * inv_hs;
    if (!finite3(p) || yn < kY0 || yn > kY1 || zn < 0.005f || get_n(torso_sat, i).z < 0.12f) continue;
    const size_t b = static_cast<size_t>(std::clamp(
        static_cast<int>(std::lround((yn - kY0) / (kY1 - kY0) * static_cast<float>(kB - 1u))), 0, static_cast<int>(kB - 1u)));
    if (ax < 0.028f) { zm[b] += zn; ++cm[b]; }
    else if (ax > 0.132f && ax < 0.168f) { zl[b] += zn; ++cl[b]; }
  }
  size_t ok_m = 0u;
  for (size_t b = 0u; b < kB; ++b) {
    if (cm[b] > 0) { zm[b] /= static_cast<float>(cm[b]); ++ok_m; } else zm[b] = 0.082f;
    zl[b] = (cl[b] > 0) ? (zl[b] / static_cast<float>(cl[b])) : (zm[b] - 0.036f);
  }
  if (ok_m < 3u) return rep;
  auto fill_sm = [](std::array<float, kB>& a, const std::array<int, kB>& c) {
    for (size_t b = 0u; b < kB; ++b) {
      if (c[b] > 0) continue;
      size_t best = b, bd = kB + 1u;
      for (size_t j = 0u; j < kB; ++j) {
        if (c[j] <= 0) continue;
        const size_t d = (j > b) ? (j - b) : (b - j);
        if (d < bd) { bd = d; best = j; }
      }
      if (bd <= kB) a[b] = a[best];
    }
    for (int s = 0; s < 3; ++s) {
      const auto pr = a;
      for (size_t b = 1u; b + 1u < kB; ++b) a[b] = 0.25f * pr[b - 1u] + 0.50f * pr[b] + 0.25f * pr[b + 1u];
    }
  };
  fill_sm(zm, cm); fill_sm(zl, cl);
  for (size_t b = 0u; b < kB; ++b) zl[b] = std::min(zl[b], zm[b] - 0.015f);
  auto eval_wall = [&](float yn, float axn) noexcept -> float {
    const float f = std::clamp((yn - kY0) / (kY1 - kY0) * static_cast<float>(kB - 1u), 0.0f, static_cast<float>(kB - 1u) - 1e-4f);
    const size_t i0 = static_cast<size_t>(std::floor(f)), i1 = std::min(i0 + 1u, kB - 1u);
    const float t = f - static_cast<float>(i0), u = clamp01((axn - 0.015f) / (0.150f - 0.015f));
    return (zm[i0] * (1.0f - t) + zm[i1] * t) * (1.0f - u * u) + (zl[i0] * (1.0f - t) + zl[i1] * t) * (u * u);
  };

  // Detect live standing breast apex, prominence & IMF per side in parallel (target-driven across Hannah & canonical!)
  std::array<float, 2u> cur_ax{0.086f, 0.086f}, cur_y{1.235f, 1.235f}, cur_imf{1.162f, 1.162f}, cur_pr{0.042f, 0.042f};
  bs::parallel_for(0u, 2u, [&](size_t si) {
    const float sgn = (si == 0u) ? 1.0f : -1.0f;
    float best_p = -1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = get_p(torso_sat, i);
      const float yn = p.y * inv_hs;
      if (p.x * sgn < 0.036f * hs || p.x * sgn > 0.148f * hs || yn < 1.08f || yn > 1.34f) continue;
      best_p = std::max(best_p, p.z * inv_hs - eval_wall(yn, std::fabs(p.x) * inv_hs));
    }
    if (best_p <= 0.008f) return;
    cur_pr[si] = best_p;
    double sx = 0.0, sy = 0.0; int cnt = 0;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = get_p(torso_sat, i);
      const float yn = p.y * inv_hs;
      if (p.x * sgn < 0.036f * hs || p.x * sgn > 0.148f * hs || yn < 1.08f || yn > 1.34f) continue;
      if (p.z * inv_hs - eval_wall(yn, std::fabs(p.x) * inv_hs) >= best_p - 0.006f) {
        sx += std::fabs(p.x) * inv_hs; sy += yn; ++cnt;
      }
    }
    if (cnt > 0) {
      cur_ax[si] = std::clamp(static_cast<float>(sx / cnt), 0.068f, 0.112f);
      cur_y[si] = std::clamp(static_cast<float>(sy / cnt), 1.135f, 1.265f);
    }
    float min_p = 1e9f, imf_y = cur_y[si] - 0.068f;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = get_p(torso_sat, i);
      const float ax = std::fabs(p.x) * inv_hs, yn = p.y * inv_hs;
      if (p.x * sgn < 0.0f || std::fabs(ax - cur_ax[si]) > 0.025f) continue;
      if (yn < cur_y[si] - 0.105f || yn > cur_y[si] - 0.030f) continue;
      const float pr = p.z * inv_hs - eval_wall(yn, ax);
      if (pr < min_p) { min_p = pr; imf_y = yn; }
    }
    cur_imf[si] = std::clamp(imf_y, 1.120f, 1.182f);
  }, 1u);

  std::vector<V3> orig_p(nv), orig_n(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) { orig_p[i] = get_p(torso_sat, i); orig_n[i] = get_n(torso_sat, i); }
  }, 256u);
  std::vector<float> fair_w(nv, 0.0f);
  std::atomic<size_t> sculpted_cnt{0u};

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    size_t local_sculpted = 0u;
    for (size_t i = b; i < e; ++i) {
      const float ws = seam_safe[i];
      if (ws < 1e-4f) continue;
      const V3& p0 = orig_p[i];
      const V3& n0 = orig_n[i];
      const float xn = p0.x * inv_hs, yn = p0.y * inv_hs, zn = p0.z * inv_hs, axn = std::fabs(xn);
      const float sgn = (xn >= 0.0f) ? 1.0f : -1.0f;
      const float nk = 1.0f - smoothstep01(1.425f, 1.455f, yn);
      if (nk < 1e-4f || yn < 0.910f || zn < 0.0f) continue;

      const float ant_w = smoothstep01(0.08f, 0.48f, n0.z) * nk * ws;
      V3 pn = p0;
      float ao_d = 0.0f;

      // A. Pre-pose Thorax-localized base breast flattening & mild relaxation (strictly inside Thorax yn >= 1.11):
      //    Keeps 100% of breast vertices strictly bound to `RigJointId::Thorax` BEFORE skeletal posing so lumbar/pelvis
      //    bending NEVER tears the torso! Full 200-230 mm world-gravity teardrop pendulum & seated thigh-rest flattening
      //    are computed cleanly POST-POSE along world gravity (0, -1, 0) in `geriatric_ptosis_physics.cpp`.
      const float asym = (sgn > 0.0f) ? 1.035f : 0.965f;
      const float y_top = 1.320f;
      const float y_bot = 1.125f - 0.015f * ptosis_01 * asym;
      if (ant_w > 0.01f && yn > y_bot - 0.025f && yn < 1.415f && axn < 0.170f) {
        const float zw_n = eval_wall(yn, axn);
        const float w_zone_x = smoothstep01(0.016f, 0.044f, axn) * (1.0f - smoothstep01(0.140f, 0.170f, axn));
        // Flatten empty upper pole (yn in 1.24..1.40) toward bony thoracic wall
        if (yn > 1.240f && zn > zw_n + 0.004f) {
          const float wu = smoothstep01(1.240f, 1.300f, yn) * (1.0f - smoothstep01(1.370f, 1.415f, yn)) *
                           w_zone_x * ant_w * pt_sen;
          pn.z -= (zn - (zw_n + 0.004f)) * (0.72f * wu) * hs;
        }
        // Mild strictly-monotonic relaxation within Thorax domain so standing unposed audits remain smooth
        const float w_th_b = smoothstep01(y_bot, y_bot + 0.045f, yn) * (1.0f - smoothstep01(1.255f, y_top, yn)) *
                             w_zone_x * ant_w * ptosis_01;
        if (w_th_b > 0.005f) {
          pn.y -= (0.026f * asym * w_th_b) * hs;
          fair_w[i] = std::max(fair_w[i], w_th_b);
          ++local_sculpted;
        }
      }
      if (finite3(pn)) { set_p(torso_sat, i, pn); sub_ao(torso_sat, i, ao_d, 58); }
    }
    if (local_sculpted > 0u) sculpted_cnt.fetch_add(local_sculpted, std::memory_order_relaxed);
  }, 256u);
  rep.torso_verts_sculpted += sculpted_cnt.load(std::memory_order_relaxed);

  fair_masked_taubin(torso_sat, adj, fair_w, seam_safe, 3, 0.25f, -0.23f);
  // Cuff-locked Tutte anti-inversion unfolding strictly on any remaining folded triangles (`inv == 0`)
  for (int up = 0; up < 40 && torso_sat.indices.size() >= 3u; ++up) {
    const size_t nt = torso_sat.indices.size() / 3u;
    std::vector<V3> fn(nt), vn(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = torso_sat.indices[t * 3u], b = torso_sat.indices[t * 3u + 1u], c = torso_sat.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      fn[t] = cross3(get_p(torso_sat, b) - get_p(torso_sat, a), get_p(torso_sat, c) - get_p(torso_sat, a));
      vn[a] = vn[a] + fn[t]; vn[b] = vn[b] + fn[t]; vn[c] = vn[c] + fn[t];
    }
    for (size_t i = 0u; i < nv; ++i) vn[i] = norm3(vn[i]);
    std::vector<uint8_t> bad(nv, 0u); bool any_bad = false;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = torso_sat.indices[t * 3u], b = torso_sat.indices[t * 3u + 1u], c = torso_sat.indices[t * 3u + 2u];
      if (a < nv && b < nv && c < nv && dot3(fn[t], fn[t]) > 1e-24f && dot3(fn[t], vn[a] + vn[b] + vn[c]) <= 0.0f) {
        bad[a] = bad[b] = bad[c] = 1u; any_bad = true;
      }
    }
    if (!any_bad) break;
    std::vector<uint8_t> dil = bad;
    for (int r = 0; r < 2; ++r) { auto nd = dil; for (size_t i = 0u; i < nv; ++i) if (dil[i]) for (uint32_t nb : adj[i]) nd[nb] = 1u; dil.swap(nd); }
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p0 = get_p(torso_sat, i); nxt[i] = p0;
      if (!dil[i] || seam_safe[i] < 1e-4f || adj[i].empty()) continue;
      V3 avg{}; for (uint32_t nb : adj[i]) avg = avg + get_p(torso_sat, nb);
      const V3 cand = p0 + (avg * (1.0f / static_cast<float>(adj[i].size())) - p0) * (bad[i] ? 0.68f : 0.34f);
      if (finite3(cand)) nxt[i] = cand;
    }
    for (size_t i = 0u; i < nv; ++i) set_p(torso_sat, i, nxt[i]);
  }
  recompute_mesh_normals_inplace(torso_sat);

  if (deep_fascia != nullptr && !deep_fascia->positions.empty()) {
    constexpr int kX = 24, kY = 28;
    const float x0 = -0.175f * hs, x1 = 0.175f * hs, y0 = 1.16f * hs, y1 = 1.44f * hs, clr = 0.0022f * hs;
    std::array<float, static_cast<size_t>(kX * kY)> zmin{}; std::array<uint8_t, static_cast<size_t>(kX * kY)> hit{};
    zmin.fill(1e9f);
    auto gidx = [&](float x, float y) noexcept -> size_t {
      const int ix = std::clamp(static_cast<int>((x - x0) / std::max(1e-5f, x1 - x0) * static_cast<float>(kX - 1)), 0, kX - 1);
      const int iy = std::clamp(static_cast<int>((y - y0) / std::max(1e-5f, y1 - y0) * static_cast<float>(kY - 1)), 0, kY - 1);
      return static_cast<size_t>(iy * kX + ix);
    };
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = get_p(torso_sat, i);
      if (p.z < 0.005f * hs || p.y < y0 || p.y > y1 || p.x < x0 || p.x > x1) continue;
      const size_t bi = gidx(p.x, p.y); zmin[bi] = std::min(zmin[bi], p.z); hit[bi] = 1u;
    }
    const size_t nf = deep_fascia->positions.size() / 3u;
    std::atomic<size_t> fascia_cnt{0u};
    bs::parallel_for_range(0u, nf, [&](size_t b, size_t e) {
      size_t local_f = 0u;
      for (size_t i = b; i < e; ++i) {
        V3 p = get_p(*deep_fascia, i);
        if (p.z < 0.012f * hs || p.y < y0 || p.y > y1 || p.x < x0 || p.x > x1) continue;
        const size_t bi = gidx(p.x, p.y);
        if (hit[bi] && p.z > zmin[bi] - clr) { p.z = zmin[bi] - clr; set_p(*deep_fascia, i, p); ++local_f; }
      }
      if (local_f > 0u) fascia_cnt.fetch_add(local_f, std::memory_order_relaxed);
    }, 256u);
    const size_t conformed = fascia_cnt.load(std::memory_order_relaxed);
    rep.fascia_verts_conformed += conformed;
    if (conformed > 0u) recompute_mesh_normals_inplace(*deep_fascia);
  }

  // Match adipose_torso_sat top-4.5mm centroid apex so Cooper hub & stripped NAC align <= 1.0 mm across 26-95y!
  float best_z = -1e9f, ax_l = 0.090f * hs, ay_l = 1.100f * hs, min_y = 1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = get_p(torso_sat, i);
    if (fair_w[i] >= 0.20f && p.x > 0.032f * hs && p.x < 0.155f * hs) min_y = std::min(min_y, p.y);
    if (p.x > 0.042f * hs && p.x < 0.150f * hs && p.y > 1.04f * hs && p.y < 1.33f * hs && p.z > best_z) best_z = p.z;
  }
  double sx_a = 0.0, sy_a = 0.0; int cnt_a = 0;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = get_p(torso_sat, i);
    if (p.x > 0.042f * hs && p.x < 0.150f * hs && p.y > 1.04f * hs && p.y < 1.33f * hs && p.z >= best_z - 0.0045f * hs) {
      sx_a += p.x; sy_a += p.y; ++cnt_a;
    }
  }
  if (cnt_a > 0) { ax_l = static_cast<float>(sx_a / cnt_a); ay_l = static_cast<float>(sy_a / cnt_a); }
  rep.applied = (rep.torso_verts_sculpted > 0u);
  if (best_z > -1e5f) {
    rep.live_apex_x_m = ax_l; rep.live_apex_y_m = ay_l; rep.live_apex_z_m = best_z;
    rep.breast_hang_length_mm = std::max(0.0f, (1.255f * hs - min_y) * 1000.0f);
    rep.imf_overhang_depth_mm = std::max(0.0f, (best_z - eval_wall(ay_l * inv_hs, ax_l * inv_hs) * hs) * 1000.0f);
  }
  return rep;
}

}  // namespace bs::anatomy
