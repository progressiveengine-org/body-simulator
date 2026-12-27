// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Regional subcutaneous adipose thickness evaluation, the seamless unified manifold subset
 * emitter (hemisection bevel and surgical mammary cutaway) and the procedural fallback body
 * shells used when the envelope atlas is unavailable.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// Peer-reviewed regional ultrasound / MRI subcutaneous adipose thickness.
// ---------------------------------------------------------------------------------------------
/// Evaluates peer-reviewed regional ultrasound/MRI subcutaneous adipose thickness (in meters)
/// on the seamless body manifold from `sat_region_id` + anatomical position + bony/crease masks!
float eval_manifold_sat_thickness_m(
    const V3& p,
    const V3& n,
    uint8_t sat_id,
    float lm_thin,
    float cr_tether,
    const physiology::RegionalSatThicknessMm& sat,
    float effective_bf,
    bool is_male,
    float h_sc) {
  float t_mm = sat.anterior_abdomen_mm;
  switch (sat_id) {
    case 0u:  // Anterior Chest
      t_mm = sat.anterior_chest_mm * 1.04f;
      break;
    case 1u:  // Anterior Abdomen (Camper thicker infra-umbilically!)
      t_mm = sat.anterior_abdomen_mm * (0.94f + 0.24f * smoothstep01(1.10f * h_sc, 0.94f * h_sc, p.y));
      break;
    case 2u:  // Suprailiac Flank (sculpted female hourglass waist taper vs male flank!)
      t_mm = sat.suprailiac_flank_mm * (is_male ? 1.02f : (0.84f + 0.26f * smoothstep01(1.06f * h_sc, 0.95f * h_sc, p.y)));
      break;
    case 3u:  // Posterior Upper Back & Scapular
      t_mm = sat.posterior_upper_back_mm * (0.94f + 0.16f * smoothstep01(1.36f * h_sc, 1.02f * h_sc, p.y));
      break;
    case 4u:  // Gluteal Cheeks (plush bilateral gluteal fat cushions, deeply split along cleft!)
      t_mm = sat.gluteal_mm * (0.96f + 0.16f * smoothstep01(0.02f, 0.08f, std::fabs(p.x)));
      break;
    case 5u:  // Trochanteric Hip (gynoid lateral hip contour)
      t_mm = sat.trochanteric_hip_mm * 1.04f;
      break;
    case 6u:  // Anterior Thigh
      t_mm = sat.anterior_thigh_mm * (0.72f + 0.34f * smoothstep01(0.50f * h_sc, 0.78f * h_sc, p.y));
      break;
    case 7u:  // Posterior Thigh
      t_mm = sat.posterior_thigh_mm * (0.76f + 0.30f * smoothstep01(0.50f * h_sc, 0.78f * h_sc, p.y));
      break;
    case 8u:  // Calf (thicker posteriorly over gastrocnemius, very thin anteriorly over tibial shin!)
      t_mm = sat.calf_mm * (0.52f + 0.54f * clamp01(-n.z * 0.5f + 0.5f));
      break;
    case 9u:  // Upper Arm (classic triceps skinfold thicker posteriorly than biceps anteriorly!)
      t_mm = sat.posterior_triceps_mm * (0.58f + 0.46f * clamp01(-n.z * 0.5f + 0.5f));
      break;
    case 10u:  // Forearm (tapers cleanly toward wrist retinaculum!)
      t_mm = sat.forearm_mm * (0.48f + 0.52f * smoothstep01(0.84f * h_sc, 1.05f * h_sc, p.y));
      break;
    default:  // Neck / Clavicular Base
      t_mm = sat.submental_neck_mm * 0.72f;
      break;
  }

  // BF-adaptive bony-landmark & Lockwood retinacular thinning: razor-crisp on athletic lean bodies,
  // softens naturally over ribs/flanks/back as adult adiposity increases!
  const float bf_soft = clamp01((effective_bf - 0.16f) / 0.24f);
  const float lm_k = (0.76f - 0.18f * bf_soft) * lm_thin;
  const float cr_k = (0.68f - 0.14f * bf_soft) * cr_tether;
  t_mm = t_mm * (1.0f - lm_k) + (2.0f + 1.8f * bf_soft) * lm_k;
  t_mm = t_mm * (1.0f - cr_k) + (1.5f + 1.2f * bf_soft) * cr_k;
  // Subtle medial inner-thigh guard so left & right SAT cushions stay cleanly separated at x = 0!
  if ((sat_id == 6u || sat_id == 7u || sat_id == 8u) && std::fabs(p.x) < 0.036f * h_sc) {
    const float med_w = 1.0f - smoothstep01(0.008f * h_sc, 0.036f * h_sc, std::fabs(p.x));
    t_mm *= (1.0f - 0.52f * med_w);
  }
  return std::clamp(t_mm * 0.001f, 0.0014f, 0.056f);
}

// ---------------------------------------------------------------------------------------------
// Seamless unified manifold subset emitter (hemisection bevel & surgical mammary cutaway).
// ---------------------------------------------------------------------------------------------
/// Emits a clean subset of triangles from a unified seamless manifold while copying exact vertex positions
/// AND unified smooth normals -> ZERO visible seam across `Adipose_TorsoSubcutaneous` / `Adipose_LimbsGluteal`!
/// In `hemisect_left_only` dissection mode, straddling triangles are sliced EXACTLY on the sagittal plane
/// `x == 0.0f` and (when `pts_fas_for_bevel` is supplied) bridged cleanly down to Deep Investing Fascia
/// with a razor-straight beveled subcutaneous fat cross-section wall!
/// In `MammaryCutaway` mode (`cut_win.active`), cleanly carves a beveled surgical window over the right
/// breast directly out of the unified SAT manifold to reveal the live 3D glandular lobes & Cooper webs!
void emit_unified_manifold_subset(
    const EnvelopeAtlas& atlas,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& ja_clean,
    const std::vector<uint8_t>& jb_clean,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<uint8_t>& aos,
    BoneMaterialKind mat,
    int region_filter,  // -1 = all, 0 = torso only, 1 = limbs only
    bool hemisect_left_only,
    TissueMeshAccum& acc,
    const std::vector<V3>* pts_fas_for_bevel = nullptr,
    const MammaryCutWindow* cut_win = nullptr) {
  const size_t nv = pts.size();
  const size_t nt = atlas.indices.size() / 3u;
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);

  std::vector<int32_t> remap(nv, -1);
  std::vector<uint32_t> local_tris;
  local_tris.reserve(nt * 3u);

  auto get_base_v = [&](uint32_t vi) -> uint32_t {
    if (remap[vi] < 0) {
      const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      remap[vi] = static_cast<int32_t>(new_i);
      acc.mesh.positions.push_back(pts[vi].x);
      acc.mesh.positions.push_back(pts[vi].y);
      acc.mesh.positions.push_back(pts[vi].z);
      acc.mesh.normals.push_back(nrms[vi].x);
      acc.mesh.normals.push_back(nrms[vi].y);
      acc.mesh.normals.push_back(nrms[vi].z);
      acc.mesh.vertex_ao.push_back(aos[vi]);
      acc.mesh.vertex_material.push_back(mat_u8);
      acc.mesh.vertex_joint_id.push_back(ja_clean[vi]);
      acc.mesh.vertex_joint_id_b.push_back(jb_clean[vi]);
      acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[vi]) / 255.0f);
      acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[vi * 2u + 0u]);
      acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[vi * 2u + 1u]);
    }
    return static_cast<uint32_t>(remap[vi]);
  };

  struct CutPointInfo {
    uint32_t out_idx = 0u;
    V3 p_sat{};
    V3 p_fas{};
    uint32_t src_pos_v = 0u;
  };
  std::unordered_map<uint64_t, CutPointInfo> cut_map;
  auto get_cut_v = [&](uint32_t u, uint32_t v) -> const CutPointInfo& {
    uint32_t a_k = u, b_k = v;
    if (a_k > b_k) std::swap(a_k, b_k);
    const uint64_t key = (static_cast<uint64_t>(a_k) << 32u) | static_cast<uint64_t>(b_k);
    auto it = cut_map.find(key);
    if (it != cut_map.end()) return it->second;

    const float xa = pts[a_k].x;
    const float xb = pts[b_k].x;
    const float denom = xa - xb;
    const float t = (std::fabs(denom) > 1e-8f) ? clamp01(xa / denom) : 0.5f;
    V3 ps = lerp3(pts[a_k], pts[b_k], t);
    ps.x = 0.0f;
    V3 pf = ps;
    if (pts_fas_for_bevel != nullptr) {
      pf = lerp3((*pts_fas_for_bevel)[a_k], (*pts_fas_for_bevel)[b_k], t);
      pf.x = 0.0f;
    }
    const V3 nn = norm3(lerp3(nrms[a_k], nrms[b_k], t));
    const uint8_t ao_i = static_cast<uint8_t>(std::clamp(
        std::lround(static_cast<float>(aos[a_k]) * (1.0f - t) + static_cast<float>(aos[b_k]) * t), 72L, 255L));
    const uint32_t pos_v = (xa >= xb) ? a_k : b_k;
    const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    acc.mesh.positions.push_back(ps.x);
    acc.mesh.positions.push_back(ps.y);
    acc.mesh.positions.push_back(ps.z);
    acc.mesh.normals.push_back(nn.x);
    acc.mesh.normals.push_back(nn.y);
    acc.mesh.normals.push_back(nn.z);
    acc.mesh.vertex_ao.push_back(ao_i);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(ja_clean[pos_v]);
    acc.mesh.vertex_joint_id_b.push_back(jb_clean[pos_v]);
    acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[pos_v]) / 255.0f);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 0u]);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 1u]);
    return cut_map.emplace(key, CutPointInfo{new_i, ps, pf, pos_v}).first->second;
  };

  struct BevelSeg {
    V3 s0, s1, f0, f1;
    uint32_t v0, v1;
  };
  std::vector<BevelSeg> bevel_segs;

  const bool use_cut_win = (cut_win != nullptr && cut_win->active && !hemisect_left_only);
  // Signed smooth oval cutaway field (`phi_w < 0` = inside surgical window, `phi_w >= 0` = kept breast skin!)
  // Enables razor-smooth exact-ellipse triangle slicing with ZERO sawtooth edges around the `a09` cutaway!
  auto eval_win_phi = [&](const V3& p) -> float {
    if (!use_cut_win || p.z < 0.005f) return 1.0f;
    const float dx = (p.x - cut_win->cx) / std::max(1e-4f, cut_win->rx * 0.68f);
    const float dy = (p.y - cut_win->cy) / std::max(1e-4f, cut_win->ry * 0.68f);
    return (dx * dx + dy * dy) - 1.0f;
  };
  std::unordered_map<uint64_t, CutPointInfo> win_cut_map;
  std::vector<BevelSeg> win_bevel_segs;
  auto get_win_cut_v = [&](uint32_t u, uint32_t v) -> const CutPointInfo& {
    uint32_t a_k = u, b_k = v;
    if (a_k > b_k) std::swap(a_k, b_k);
    const uint64_t key = (static_cast<uint64_t>(a_k) << 32u) | static_cast<uint64_t>(b_k);
    auto it = win_cut_map.find(key);
    if (it != win_cut_map.end()) return it->second;

    const float pa = eval_win_phi(pts[a_k]);
    const float pb = eval_win_phi(pts[b_k]);
    const float denom = pa - pb;
    const float t = (std::fabs(denom) > 1e-8f) ? clamp01(pa / denom) : 0.5f;
    const V3 ps = lerp3(pts[a_k], pts[b_k], t);
    const V3 pf = (pts_fas_for_bevel != nullptr) ? lerp3((*pts_fas_for_bevel)[a_k], (*pts_fas_for_bevel)[b_k], t) : ps;
    const V3 nn = norm3(lerp3(nrms[a_k], nrms[b_k], t));
    const uint8_t ao_i = static_cast<uint8_t>(std::clamp(
        std::lround(static_cast<float>(aos[a_k]) * (1.0f - t) + static_cast<float>(aos[b_k]) * t), 72L, 255L));
    const uint32_t pos_v = (pa >= pb) ? a_k : b_k;
    const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    acc.mesh.positions.push_back(ps.x); acc.mesh.positions.push_back(ps.y); acc.mesh.positions.push_back(ps.z);
    acc.mesh.normals.push_back(nn.x);   acc.mesh.normals.push_back(nn.y);   acc.mesh.normals.push_back(nn.z);
    acc.mesh.vertex_ao.push_back(ao_i);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(ja_clean[pos_v]);
    acc.mesh.vertex_joint_id_b.push_back(jb_clean[pos_v]);
    acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[pos_v]) / 255.0f);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 0u]);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 1u]);
    return win_cut_map.emplace(key, CutPointInfo{new_i, ps, pf, pos_v}).first->second;
  };

  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = atlas.indices[t * 3u + 0u];
    const uint32_t b = atlas.indices[t * 3u + 1u];
    const uint32_t c = atlas.indices[t * 3u + 2u];
    if (region_filter >= 0) {
      const int torso_votes = (pr_clean[a] == 0u ? 1 : 0) +
                              (pr_clean[b] == 0u ? 1 : 0) +
                              (pr_clean[c] == 0u ? 1 : 0);
      const bool is_torso_tri = (torso_votes >= 2);
      if (region_filter == 0 && !is_torso_tri) continue;
      if (region_filter == 1 && is_torso_tri) continue;
    }
    if (use_cut_win) {
      const bool ka = (eval_win_phi(pts[a]) >= 0.0f);
      const bool kb = (eval_win_phi(pts[b]) >= 0.0f);
      const bool kc = (eval_win_phi(pts[c]) >= 0.0f);
      const int kcnt = (ka ? 1 : 0) + (kb ? 1 : 0) + (kc ? 1 : 0);
      if (kcnt == 0) continue;
      if (kcnt == 3) {
        local_tris.push_back(get_base_v(a));
        local_tris.push_back(get_base_v(b));
        local_tris.push_back(get_base_v(c));
      } else if (kcnt == 1) {
        uint32_t v0 = a, v1 = b, v2 = c;
        if (kb) { v0 = b; v1 = c; v2 = a; }
        else if (kc) { v0 = c; v1 = a; v2 = b; }
        const auto& m01 = get_win_cut_v(v0, v1);
        const auto& m02 = get_win_cut_v(v0, v2);
        local_tris.push_back(get_base_v(v0));
        local_tris.push_back(m01.out_idx);
        local_tris.push_back(m02.out_idx);
        if (pts_fas_for_bevel != nullptr) {
          win_bevel_segs.push_back({m01.p_sat, m02.p_sat, m01.p_fas, m02.p_fas, m01.src_pos_v, m02.src_pos_v});
        }
      } else {
        uint32_t v0 = a, v1 = b, v2 = c;
        if (!ka) { v0 = b; v1 = c; v2 = a; }
        else if (!kb) { v0 = c; v1 = a; v2 = b; }
        const auto& m12 = get_win_cut_v(v1, v2);
        const auto& m20 = get_win_cut_v(v2, v0);
        const uint32_t ov0 = get_base_v(v0);
        const uint32_t ov1 = get_base_v(v1);
        local_tris.push_back(ov0); local_tris.push_back(ov1);         local_tris.push_back(m12.out_idx);
        local_tris.push_back(ov0); local_tris.push_back(m12.out_idx); local_tris.push_back(m20.out_idx);
        if (pts_fas_for_bevel != nullptr) {
          win_bevel_segs.push_back({m12.p_sat, m20.p_sat, m12.p_fas, m20.p_fas, m12.src_pos_v, m20.src_pos_v});
        }
      }
      continue;
    }
    if (!hemisect_left_only) {
      local_tris.push_back(get_base_v(a));
      local_tris.push_back(get_base_v(b));
      local_tris.push_back(get_base_v(c));
      continue;
    }

    const bool ka = (pts[a].x >= 0.0f);
    const bool kb = (pts[b].x >= 0.0f);
    const bool kc = (pts[c].x >= 0.0f);
    const int kcnt = (ka ? 1 : 0) + (kb ? 1 : 0) + (kc ? 1 : 0);
    if (kcnt == 0) continue;
    if (kcnt == 3) {
      local_tris.push_back(get_base_v(a));
      local_tris.push_back(get_base_v(b));
      local_tris.push_back(get_base_v(c));
    } else if (kcnt == 1) {
      uint32_t v0 = a, v1 = b, v2 = c;
      if (kb) { v0 = b; v1 = c; v2 = a; }
      else if (kc) { v0 = c; v1 = a; v2 = b; }
      const auto& m01 = get_cut_v(v0, v1);
      const auto& m02 = get_cut_v(v0, v2);
      local_tris.push_back(get_base_v(v0));
      local_tris.push_back(m01.out_idx);
      local_tris.push_back(m02.out_idx);
      if (pts_fas_for_bevel != nullptr) {
        bevel_segs.push_back({m01.p_sat, m02.p_sat, m01.p_fas, m02.p_fas, m01.src_pos_v, m02.src_pos_v});
      }
    } else {  // kcnt == 2
      uint32_t v0 = a, v1 = b, v2 = c;
      if (!ka) { v0 = b; v1 = c; v2 = a; }
      else if (!kb) { v0 = c; v1 = a; v2 = b; }
      const auto& m12 = get_cut_v(v1, v2);
      const auto& m20 = get_cut_v(v2, v0);
      const uint32_t ov0 = get_base_v(v0);
      const uint32_t ov1 = get_base_v(v1);
      local_tris.push_back(ov0); local_tris.push_back(ov1);         local_tris.push_back(m12.out_idx);
      local_tris.push_back(ov0); local_tris.push_back(m12.out_idx); local_tris.push_back(m20.out_idx);
      if (pts_fas_for_bevel != nullptr) {
        bevel_segs.push_back({m12.p_sat, m20.p_sat, m12.p_fas, m20.p_fas, m12.src_pos_v, m20.src_pos_v});
      }
    }
  }
  acc.mesh.indices.insert(acc.mesh.indices.end(), local_tris.begin(), local_tris.end());

  // Emit razor-smooth oval beveled surgical cutaway stroma wall in MammaryCutaway mode!
  if (use_cut_win && pts_fas_for_bevel != nullptr && !win_bevel_segs.empty()) {
    const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    for (const auto& seg : win_bevel_segs) {
      if (len3(seg.s1 - seg.s0) < 1e-5f || len3(seg.s0 - seg.f0) < 0.0004f) continue;
      const V3 mid = (seg.s0 + seg.s1) * 0.5f;
      const V3 wn = norm3(V3{cut_win->cx - mid.x, cut_win->cy - mid.y, 0.28f});
      const uint32_t vb = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      const V3 quad[4] = {seg.s0, seg.s1, seg.f1, seg.f0};
      const uint32_t src_v[4] = {seg.v0, seg.v1, seg.v1, seg.v0};
      const uint8_t q_ao[4] = {228u, 228u, 148u, 148u};
      for (int q = 0; q < 4; ++q) {
        acc.mesh.positions.push_back(quad[q].x); acc.mesh.positions.push_back(quad[q].y); acc.mesh.positions.push_back(quad[q].z);
        acc.mesh.normals.push_back(wn.x);       acc.mesh.normals.push_back(wn.y);       acc.mesh.normals.push_back(wn.z);
        acc.mesh.vertex_ao.push_back(q_ao[q]);
        acc.mesh.vertex_material.push_back(mat_u8);
        acc.mesh.vertex_joint_id.push_back(ja_clean[src_v[q]]);
        acc.mesh.vertex_joint_id_b.push_back(jb_clean[src_v[q]]);
        acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[src_v[q]]) / 255.0f);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[0]); acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      const V3 fn = cross3(seg.s1 - seg.s0, seg.f0 - seg.s0);
      if (dot3(fn, wn) >= 0.0f) {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 1u); acc.mesh.indices.push_back(vb + 2u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 3u);
      } else {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 1u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 3u); acc.mesh.indices.push_back(vb + 2u);
      }
    }
  }

  // Emit razor-straight sagittal cross-section bevel wall bridging SAT (`x == 0`) down to Deep Fascia!
  if (hemisect_left_only && pts_fas_for_bevel != nullptr && !bevel_segs.empty()) {
    const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    for (const auto& seg : bevel_segs) {
      if (len3(seg.s1 - seg.s0) < 1e-5f || len3(seg.s0 - seg.f0) < 0.0004f) continue;
      const V3 fn = cross3(seg.s1 - seg.s0, seg.f0 - seg.s0);
      const V3 wall_n = (len3(fn) > 1e-9f) ? ((fn.x < 0.0f) ? norm3(fn) : norm3(fn * -1.0f)) : V3{-1.0f, 0.0f, 0.0f};
      const uint32_t vb = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      const V3 quad[4] = {seg.s0, seg.s1, seg.f1, seg.f0};
      const uint32_t src_v[4] = {seg.v0, seg.v1, seg.v1, seg.v0};
      const uint8_t q_ao[4] = {232u, 232u, 152u, 152u};
      for (int q = 0; q < 4; ++q) {
        acc.mesh.positions.push_back(quad[q].x);
        acc.mesh.positions.push_back(quad[q].y);
        acc.mesh.positions.push_back(quad[q].z);
        acc.mesh.normals.push_back(wall_n.x);
        acc.mesh.normals.push_back(wall_n.y);
        acc.mesh.normals.push_back(wall_n.z);
        acc.mesh.vertex_ao.push_back(q_ao[q]);
        acc.mesh.vertex_material.push_back(mat_u8);
        acc.mesh.vertex_joint_id.push_back(ja_clean[src_v[q]]);
        acc.mesh.vertex_joint_id_b.push_back(jb_clean[src_v[q]]);
        acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[src_v[q]]) / 255.0f);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[0]);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      const bool flip = dot3(fn, wall_n) < 0.0f;
      if (!flip) {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 1u); acc.mesh.indices.push_back(vb + 2u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 3u);
      } else {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 1u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 3u); acc.mesh.indices.push_back(vb + 2u);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Clean procedural fallback envelope (used ONLY when the envelope atlas is absent on disk).
// ---------------------------------------------------------------------------------------------
/// Clean procedural fallback envelope used ONLY if `bs_envelope_atlas.bin` is absent on disk.
void build_fallback_body_shells(
    const LiveSubstrateGrid& grid,
    const SkeletonRig& rig,
    const physiology::RegionalSatThicknessMm& sat,
    float fas_thick,
    float h_sc,
    bool do_fas,
    bool do_tor,
    bool do_lmb,
    bool m_hemi,
    TissueMeshAccum& acc_fas,
    TissueMeshAccum& acc_tor,
    TissueMeshAccum& acc_lmb) {
  auto emit_tube = [&](const V3& p0, const V3& p1, float r_base, float sat_m, uint8_t part_reg,
                       uint8_t j0, uint8_t j1, TissueMeshAccum& sat_acc, bool skip_sat) {
    constexpr int kV = 24, kT = 28;
    const V3 ax = norm3(p1 - p0);
    V3 e1 = V3{0.0f, 0.0f, 1.0f} - ax * ax.z;
    if (len3(e1) < 0.15f) e1 = V3{1.0f, 0.0f, 0.0f} - ax * ax.x;
    e1 = norm3(e1);
    const V3 e2 = norm3(cross3(ax, e1));
    std::vector<V3> pf(kV * kT), ps(kV * kT);
    for (int iv = 0; iv < kV; ++iv) {
      const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
      const V3 c = lerp3(p0, p1, vf);
      for (int it = 0; it < kT; ++it) {
        const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(kT);
        const V3 n = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
        const V3 pr = c + n * r_base;
        float s_hit = 0.0f;
        const bool ok = grid.probe_live_surface(pr, n, part_reg, 0.018f * h_sc, -r_base * 0.85f, 0.06f * h_sc, s_hit);
        const float r_f = ok ? std::max(r_base * 0.45f, r_base + s_hit + 0.002f + fas_thick) : (r_base + fas_thick);
        pf[static_cast<size_t>(iv * kT + it)] = c + n * r_f;
        ps[static_cast<size_t>(iv * kT + it)] = c + n * (r_f + sat_m);
      }
    }
    auto emit_arr = [&](TissueMeshAccum& dst, const std::vector<V3>& pts, BoneMaterialKind mat, bool hemi) {
      const uint32_t vb = static_cast<uint32_t>(dst.mesh.positions.size() / 3u);
      const uint8_t mu = static_cast<uint8_t>(mat);
      const auto fo = encode_oct_fiber_i8(ax.x, ax.y, ax.z);
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
        for (int it = 0; it < kT; ++it) {
          const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(kT);
          const V3 n = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
          const V3& p = pts[static_cast<size_t>(iv * kT + it)];
          dst.mesh.positions.push_back(p.x); dst.mesh.positions.push_back(p.y); dst.mesh.positions.push_back(p.z);
          dst.mesh.normals.push_back(n.x);   dst.mesh.normals.push_back(n.y);   dst.mesh.normals.push_back(n.z);
          dst.mesh.vertex_ao.push_back(228u);
          dst.mesh.vertex_material.push_back(mu);
          dst.mesh.vertex_joint_id.push_back(j0);
          dst.mesh.vertex_joint_id_b.push_back(j1);
          dst.mesh.vertex_joint_w_a.push_back(1.0f - vf);
          dst.mesh.vertex_fiber_oct.push_back(fo[0]); dst.mesh.vertex_fiber_oct.push_back(fo[1]);
        }
      }
      for (int iv = 0; iv + 1 < kV; ++iv) {
        for (int it = 0; it < kT; ++it) {
          const int itn = (it + 1) % kT;
          const uint32_t a = vb + static_cast<uint32_t>(iv * kT + it);
          const uint32_t b = vb + static_cast<uint32_t>(iv * kT + itn);
          const uint32_t c = vb + static_cast<uint32_t>((iv + 1) * kT + it);
          const uint32_t d = vb + static_cast<uint32_t>((iv + 1) * kT + itn);
          if (hemi && pts[static_cast<size_t>(iv * kT + it)].x < -0.002f) continue;
          dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(b); dst.mesh.indices.push_back(d);
          dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(d); dst.mesh.indices.push_back(c);
        }
      }
    };
    if (do_fas) emit_arr(acc_fas, pf, BoneMaterialKind::DeepFasciaAponeurosis, false);
    if (!skip_sat) emit_arr(sat_acc, ps, BoneMaterialKind::SubcutaneousAdipose, (part_reg == 0u) && m_hemi);
  };
  auto jp = [&](RigJointId j) -> V3 {
    const auto& p = rig.joints[static_cast<size_t>(j)].pivot;
    return {p[0], p[1], p[2]};
  };
  if (do_fas || do_tor) {
    emit_tube(jp(RigJointId::PelvisRoot) + V3{0.0f, -0.15f * h_sc, 0.0f},
              jp(RigJointId::Cervical) + V3{0.0f, 0.05f * h_sc, 0.0f}, 0.165f * h_sc, sat.anterior_abdomen_mm * 0.001f, 0u,
              static_cast<uint8_t>(RigJointId::PelvisRoot), static_cast<uint8_t>(RigJointId::Thorax),
              acc_tor, !do_tor);
  }
  if (do_fas || do_lmb) {
    emit_tube(jp(RigJointId::UpperArmL), jp(RigJointId::HandL), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 1u,
              static_cast<uint8_t>(RigJointId::UpperArmL), static_cast<uint8_t>(RigJointId::ForearmL), acc_lmb, !do_lmb);
    emit_tube(jp(RigJointId::UpperArmR), jp(RigJointId::HandR), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 2u,
              static_cast<uint8_t>(RigJointId::UpperArmR), static_cast<uint8_t>(RigJointId::ForearmR), acc_lmb, !do_lmb || m_hemi);
    emit_tube(jp(RigJointId::ThighL), jp(RigJointId::FootL), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 3u,
              static_cast<uint8_t>(RigJointId::ThighL), static_cast<uint8_t>(RigJointId::LowerLegL), acc_lmb, !do_lmb);
    emit_tube(jp(RigJointId::ThighR), jp(RigJointId::FootR), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 4u,
              static_cast<uint8_t>(RigJointId::ThighR), static_cast<uint8_t>(RigJointId::LowerLegR), acc_lmb, !do_lmb || m_hemi);
  }
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
