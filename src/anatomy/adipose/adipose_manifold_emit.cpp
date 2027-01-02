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
#include "core/parallel_for.h"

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
    const std::vector<V3>* pts_fas_for_bevel,
    const MammaryCutWindow* cut_win) {
  const size_t nv = pts.size();
  const size_t nt = atlas.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const bool use_cut_win = (cut_win != nullptr && cut_win->active && !hemisect_left_only);

  auto resize_vertex_buffers = [&](size_t total_verts) {
    acc.mesh.positions.resize(total_verts * 3u);
    acc.mesh.normals.resize(total_verts * 3u);
    acc.mesh.vertex_ao.resize(total_verts);
    acc.mesh.vertex_material.resize(total_verts);
    acc.mesh.vertex_joint_id.resize(total_verts);
    acc.mesh.vertex_joint_id_b.resize(total_verts);
    acc.mesh.vertex_joint_w_a.resize(total_verts);
    acc.mesh.vertex_fiber_oct.resize(total_verts * 2u);
  };

  auto write_base_vertex = [&](size_t dst, uint32_t vi) {
    acc.mesh.positions[dst * 3u + 0u] = pts[vi].x;
    acc.mesh.positions[dst * 3u + 1u] = pts[vi].y;
    acc.mesh.positions[dst * 3u + 2u] = pts[vi].z;
    acc.mesh.normals[dst * 3u + 0u] = nrms[vi].x;
    acc.mesh.normals[dst * 3u + 1u] = nrms[vi].y;
    acc.mesh.normals[dst * 3u + 2u] = nrms[vi].z;
    acc.mesh.vertex_ao[dst] = aos[vi];
    acc.mesh.vertex_material[dst] = mat_u8;
    acc.mesh.vertex_joint_id[dst] = ja_clean[vi];
    acc.mesh.vertex_joint_id_b[dst] = jb_clean[vi];
    acc.mesh.vertex_joint_w_a[dst] = static_cast<float>(atlas.joint_w_a[vi]) / 255.0f;
    acc.mesh.vertex_fiber_oct[dst * 2u + 0u] = atlas.fiber_oct[vi * 2u + 0u];
    acc.mesh.vertex_fiber_oct[dst * 2u + 1u] = atlas.fiber_oct[vi * 2u + 1u];
  };

  // Fast intact manifold subset path (zero reallocations, parallel classification + parallel scatter).
  // Preserves exact first-encounter vertex ordering and bit-exact 1T == 8T parity (0.000000 mm drift).
  if (!use_cut_win && !hemisect_left_only) {
    std::vector<uint8_t> tri_keep;
    if (region_filter >= 0) {
      tri_keep.resize(nt, 0u);
      auto classify_range = [&](size_t b, size_t e) {
        for (size_t t = b; t < e; ++t) {
          const uint32_t a = atlas.indices[t * 3u + 0u];
          const uint32_t bb = atlas.indices[t * 3u + 1u];
          const uint32_t c = atlas.indices[t * 3u + 2u];
          const int torso_votes = (pr_clean[a] == 0u ? 1 : 0) +
                                  (pr_clean[bb] == 0u ? 1 : 0) +
                                  (pr_clean[c] == 0u ? 1 : 0);
          const bool is_torso_tri = (torso_votes >= 2);
          const bool skip = (region_filter == 0 && !is_torso_tri) || (region_filter == 1 && is_torso_tri);
          tri_keep[t] = skip ? 0u : 1u;
        }
      };
      if (nt >= 8192u) {
        bs::parallel_for_range(0u, nt, classify_range, 4096u);
      } else {
        classify_range(0u, nt);
      }
    }

    const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    std::vector<int32_t> remap(nv, -1);
    std::vector<uint32_t> order_src;
    order_src.reserve(nv);
    std::vector<uint32_t> kept_tris;
    if (region_filter >= 0) kept_tris.reserve(nt);

    for (size_t t = 0u; t < nt; ++t) {
      if (region_filter >= 0 && !tri_keep[t]) continue;
      if (region_filter >= 0) kept_tris.push_back(static_cast<uint32_t>(t));
      const uint32_t a = atlas.indices[t * 3u + 0u];
      const uint32_t bb = atlas.indices[t * 3u + 1u];
      const uint32_t c = atlas.indices[t * 3u + 2u];
      if (remap[a] < 0) {
        remap[a] = static_cast<int32_t>(v_base + static_cast<uint32_t>(order_src.size()));
        order_src.push_back(a);
      }
      if (remap[bb] < 0) {
        remap[bb] = static_cast<int32_t>(v_base + static_cast<uint32_t>(order_src.size()));
        order_src.push_back(bb);
      }
      if (remap[c] < 0) {
        remap[c] = static_cast<int32_t>(v_base + static_cast<uint32_t>(order_src.size()));
        order_src.push_back(c);
      }
    }

    const size_t n_new_v = order_src.size();
    const size_t n_kept = (region_filter >= 0) ? kept_tris.size() : nt;
    resize_vertex_buffers(static_cast<size_t>(v_base) + n_new_v);
    auto scatter_verts = [&](size_t b, size_t e) {
      for (size_t k = b; k < e; ++k) {
        write_base_vertex(static_cast<size_t>(v_base) + k, order_src[k]);
      }
    };
    if (n_new_v >= 4096u) {
      bs::parallel_for_range(0u, n_new_v, scatter_verts, 2048u);
    } else {
      scatter_verts(0u, n_new_v);
    }

    const size_t i_base = acc.mesh.indices.size();
    acc.mesh.indices.resize(i_base + n_kept * 3u);
    auto remap_tris = [&](size_t b, size_t e) {
      for (size_t kt = b; kt < e; ++kt) {
        const size_t t = (region_filter >= 0) ? static_cast<size_t>(kept_tris[kt]) : kt;
        acc.mesh.indices[i_base + kt * 3u + 0u] = static_cast<uint32_t>(remap[atlas.indices[t * 3u + 0u]]);
        acc.mesh.indices[i_base + kt * 3u + 1u] = static_cast<uint32_t>(remap[atlas.indices[t * 3u + 1u]]);
        acc.mesh.indices[i_base + kt * 3u + 2u] = static_cast<uint32_t>(remap[atlas.indices[t * 3u + 2u]]);
      }
    };
    if (n_kept >= 8192u) {
      bs::parallel_for_range(0u, n_kept, remap_tris, 4096u);
    } else {
      remap_tris(0u, n_kept);
    }
    return;
  }

  // Cutaway path (`use_cut_win` oval surgical mammary window OR `hemisect_left_only` x == 0 sagittal slice).
  // Parallelizes scalar field evaluation, triangle classification, vertex/cut-edge interpolation, and bevel walls.
  std::vector<float> v_phi(nv, 1.0f);
  if (use_cut_win) {
    const float cw_cx = cut_win->cx;
    const float cw_cy = cut_win->cy;
    const float cw_rx = std::max(1e-4f, cut_win->rx * 0.68f);
    const float cw_ry = std::max(1e-4f, cut_win->ry * 0.68f);
    auto eval_phi_range = [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const V3& p = pts[i];
        if (p.z < 0.005f) {
          v_phi[i] = 1.0f;
        } else {
          const float dx = (p.x - cw_cx) / cw_rx;
          const float dy = (p.y - cw_cy) / cw_ry;
          v_phi[i] = (dx * dx + dy * dy) - 1.0f;
        }
      }
    };
    if (nv >= 4096u) {
      bs::parallel_for_range(0u, nv, eval_phi_range, 2048u);
    } else {
      eval_phi_range(0u, nv);
    }
  } else {
    for (size_t i = 0u; i < nv; ++i) v_phi[i] = pts[i].x;
  }

  std::vector<uint8_t> tri_kcnt(nt, 0u);
  auto classify_cut_tris = [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t a = atlas.indices[t * 3u + 0u];
      const uint32_t bb = atlas.indices[t * 3u + 1u];
      const uint32_t c = atlas.indices[t * 3u + 2u];
      if (region_filter >= 0) {
        const int torso_votes = (pr_clean[a] == 0u ? 1 : 0) +
                                (pr_clean[bb] == 0u ? 1 : 0) +
                                (pr_clean[c] == 0u ? 1 : 0);
        const bool is_torso_tri = (torso_votes >= 2);
        if ((region_filter == 0 && !is_torso_tri) || (region_filter == 1 && is_torso_tri)) {
          tri_kcnt[t] = 0u;
          continue;
        }
      }
      const int kcnt = (v_phi[a] >= 0.0f ? 1 : 0) + (v_phi[bb] >= 0.0f ? 1 : 0) + (v_phi[c] >= 0.0f ? 1 : 0);
      tri_kcnt[t] = static_cast<uint8_t>(kcnt);
    }
  };
  if (nt >= 8192u) {
    bs::parallel_for_range(0u, nt, classify_cut_tris, 4096u);
  } else {
    classify_cut_tris(0u, nt);
  }

  struct EmitVertDesc {
    uint32_t a = 0u;
    uint32_t b = 0u;
    uint32_t cut_idx = 0u;
    uint8_t is_cut = 0u;
  };
  struct CutPair {
    uint32_t c0 = 0u;
    uint32_t c1 = 0u;
  };

  const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
  std::vector<int32_t> remap(nv, -1);
  std::vector<EmitVertDesc> emit_v;
  emit_v.reserve(nv);
  std::unordered_map<uint64_t, uint32_t> cut_map;
  std::vector<uint32_t> cut_out_idx;
  std::vector<uint32_t> local_tris;
  local_tris.reserve(nt * 3u);
  std::vector<CutPair> bevel_pairs;

  auto get_base_v = [&](uint32_t vi) -> uint32_t {
    if (remap[vi] < 0) {
      const uint32_t new_i = v_base + static_cast<uint32_t>(emit_v.size());
      remap[vi] = static_cast<int32_t>(new_i);
      emit_v.push_back({vi, vi, 0u, 0u});
    }
    return static_cast<uint32_t>(remap[vi]);
  };

  auto get_cut_cid = [&](uint32_t u, uint32_t v) -> uint32_t {
    uint32_t a_k = u, b_k = v;
    if (a_k > b_k) std::swap(a_k, b_k);
    const uint64_t key = (static_cast<uint64_t>(a_k) << 32u) | static_cast<uint64_t>(b_k);
    auto it = cut_map.find(key);
    if (it != cut_map.end()) return it->second;
    const uint32_t cid = static_cast<uint32_t>(cut_out_idx.size());
    const uint32_t new_i = v_base + static_cast<uint32_t>(emit_v.size());
    emit_v.push_back({a_k, b_k, cid, 1u});
    cut_out_idx.push_back(new_i);
    cut_map.emplace(key, cid);
    return cid;
  };

  for (size_t t = 0u; t < nt; ++t) {
    const uint8_t kcnt = tri_kcnt[t];
    if (kcnt == 0u) continue;
    const uint32_t a = atlas.indices[t * 3u + 0u];
    const uint32_t bb = atlas.indices[t * 3u + 1u];
    const uint32_t c = atlas.indices[t * 3u + 2u];
    if (kcnt == 3u) {
      local_tris.push_back(get_base_v(a));
      local_tris.push_back(get_base_v(bb));
      local_tris.push_back(get_base_v(c));
    } else if (kcnt == 1u) {
      const bool kb = (v_phi[bb] >= 0.0f);
      const bool kc = (v_phi[c] >= 0.0f);
      uint32_t v0 = a, v1 = bb, v2 = c;
      if (kb) { v0 = bb; v1 = c; v2 = a; }
      else if (kc) { v0 = c; v1 = a; v2 = bb; }
      const uint32_t c01 = get_cut_cid(v0, v1);
      const uint32_t c02 = get_cut_cid(v0, v2);
      local_tris.push_back(get_base_v(v0));
      local_tris.push_back(cut_out_idx[c01]);
      local_tris.push_back(cut_out_idx[c02]);
      if (pts_fas_for_bevel != nullptr) {
        bevel_pairs.push_back({c01, c02});
      }
    } else {
      const bool ka = (v_phi[a] >= 0.0f);
      const bool kb = (v_phi[bb] >= 0.0f);
      uint32_t v0 = a, v1 = bb, v2 = c;
      if (!ka) { v0 = bb; v1 = c; v2 = a; }
      else if (!kb) { v0 = c; v1 = a; v2 = bb; }
      const uint32_t c12 = get_cut_cid(v1, v2);
      const uint32_t c20 = get_cut_cid(v2, v0);
      const uint32_t ov0 = get_base_v(v0);
      const uint32_t ov1 = get_base_v(v1);
      local_tris.push_back(ov0); local_tris.push_back(ov1);              local_tris.push_back(cut_out_idx[c12]);
      local_tris.push_back(ov0); local_tris.push_back(cut_out_idx[c12]); local_tris.push_back(cut_out_idx[c20]);
      if (pts_fas_for_bevel != nullptr) {
        bevel_pairs.push_back({c12, c20});
      }
    }
  }

  const size_t n_emit_v = emit_v.size();
  const size_t n_cuts = cut_out_idx.size();
  resize_vertex_buffers(static_cast<size_t>(v_base) + n_emit_v);
  std::vector<V3> cut_sat(n_cuts);
  std::vector<V3> cut_fas(n_cuts);
  std::vector<uint32_t> cut_src_v(n_cuts, 0u);

  auto materialize_verts = [&](size_t b, size_t e) {
    for (size_t k = b; k < e; ++k) {
      const EmitVertDesc& ev = emit_v[k];
      const size_t dst = static_cast<size_t>(v_base) + k;
      if (!ev.is_cut) {
        write_base_vertex(dst, ev.a);
      } else {
        const uint32_t a_k = ev.a;
        const uint32_t b_k = ev.b;
        const float pa = v_phi[a_k];
        const float pb = v_phi[b_k];
        const float denom = pa - pb;
        const float t_lin = (std::fabs(denom) > 1e-8f) ? clamp01(pa / denom) : 0.5f;
        V3 ps = lerp3(pts[a_k], pts[b_k], t_lin);
        if (!use_cut_win) ps.x = 0.0f;
        V3 pf = ps;
        if (pts_fas_for_bevel != nullptr) {
          pf = lerp3((*pts_fas_for_bevel)[a_k], (*pts_fas_for_bevel)[b_k], t_lin);
          if (!use_cut_win) pf.x = 0.0f;
        }
        const V3 nn = norm3(lerp3(nrms[a_k], nrms[b_k], t_lin));
        const uint8_t ao_i = static_cast<uint8_t>(std::clamp(
            std::lround(static_cast<float>(aos[a_k]) * (1.0f - t_lin) + static_cast<float>(aos[b_k]) * t_lin), 72L, 255L));
        const uint32_t pos_v = (pa >= pb) ? a_k : b_k;
        acc.mesh.positions[dst * 3u + 0u] = ps.x;
        acc.mesh.positions[dst * 3u + 1u] = ps.y;
        acc.mesh.positions[dst * 3u + 2u] = ps.z;
        acc.mesh.normals[dst * 3u + 0u] = nn.x;
        acc.mesh.normals[dst * 3u + 1u] = nn.y;
        acc.mesh.normals[dst * 3u + 2u] = nn.z;
        acc.mesh.vertex_ao[dst] = ao_i;
        acc.mesh.vertex_material[dst] = mat_u8;
        acc.mesh.vertex_joint_id[dst] = ja_clean[pos_v];
        acc.mesh.vertex_joint_id_b[dst] = jb_clean[pos_v];
        acc.mesh.vertex_joint_w_a[dst] = static_cast<float>(atlas.joint_w_a[pos_v]) / 255.0f;
        acc.mesh.vertex_fiber_oct[dst * 2u + 0u] = atlas.fiber_oct[pos_v * 2u + 0u];
        acc.mesh.vertex_fiber_oct[dst * 2u + 1u] = atlas.fiber_oct[pos_v * 2u + 1u];
        cut_sat[ev.cut_idx] = ps;
        cut_fas[ev.cut_idx] = pf;
        cut_src_v[ev.cut_idx] = pos_v;
      }
    }
  };
  if (n_emit_v >= 4096u) {
    bs::parallel_for_range(0u, n_emit_v, materialize_verts, 2048u);
  } else {
    materialize_verts(0u, n_emit_v);
  }

  acc.mesh.indices.insert(acc.mesh.indices.end(), local_tris.begin(), local_tris.end());

  // Emit beveled cutaway wall (surgical oval stroma wall in MammaryCutaway OR sagittal wall in hemisect).
  if (pts_fas_for_bevel != nullptr && !bevel_pairs.empty()) {
    std::vector<CutPair> valid_bevels;
    valid_bevels.reserve(bevel_pairs.size());
    for (const auto& bp : bevel_pairs) {
      if (len3(cut_sat[bp.c1] - cut_sat[bp.c0]) < 1e-5f || len3(cut_sat[bp.c0] - cut_fas[bp.c0]) < 0.0004f) continue;
      valid_bevels.push_back(bp);
    }
    if (!valid_bevels.empty()) {
      const size_t n_bev = valid_bevels.size();
      const uint32_t bv_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      const size_t bi_base = acc.mesh.indices.size();
      resize_vertex_buffers(static_cast<size_t>(bv_base) + n_bev * 4u);
      acc.mesh.indices.resize(bi_base + n_bev * 6u);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
      const uint8_t q_ao_hi = use_cut_win ? 228u : 232u;
      const uint8_t q_ao_lo = use_cut_win ? 148u : 152u;

      auto emit_bevels = [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
          const CutPair& bp = valid_bevels[k];
          const V3& s0 = cut_sat[bp.c0];
          const V3& s1 = cut_sat[bp.c1];
          const V3& f0 = cut_fas[bp.c0];
          const V3& f1 = cut_fas[bp.c1];
          const V3 fn = cross3(s1 - s0, f0 - s0);
          V3 wn{};
          if (use_cut_win) {
            const V3 mid = (s0 + s1) * 0.5f;
            wn = norm3(V3{cut_win->cx - mid.x, cut_win->cy - mid.y, 0.28f});
          } else {
            wn = (len3(fn) > 1e-9f) ? ((fn.x < 0.0f) ? norm3(fn) : norm3(fn * -1.0f)) : V3{-1.0f, 0.0f, 0.0f};
          }
          const uint32_t vb = bv_base + static_cast<uint32_t>(k * 4u);
          const V3 quad[4] = {s0, s1, f1, f0};
          const uint32_t src_v[4] = {cut_src_v[bp.c0], cut_src_v[bp.c1], cut_src_v[bp.c1], cut_src_v[bp.c0]};
          const uint8_t q_ao[4] = {q_ao_hi, q_ao_hi, q_ao_lo, q_ao_lo};
          for (int q = 0; q < 4; ++q) {
            const size_t dst = static_cast<size_t>(vb + static_cast<uint32_t>(q));
            acc.mesh.positions[dst * 3u + 0u] = quad[q].x;
            acc.mesh.positions[dst * 3u + 1u] = quad[q].y;
            acc.mesh.positions[dst * 3u + 2u] = quad[q].z;
            acc.mesh.normals[dst * 3u + 0u] = wn.x;
            acc.mesh.normals[dst * 3u + 1u] = wn.y;
            acc.mesh.normals[dst * 3u + 2u] = wn.z;
            acc.mesh.vertex_ao[dst] = q_ao[q];
            acc.mesh.vertex_material[dst] = mat_u8;
            acc.mesh.vertex_joint_id[dst] = ja_clean[src_v[q]];
            acc.mesh.vertex_joint_id_b[dst] = jb_clean[src_v[q]];
            acc.mesh.vertex_joint_w_a[dst] = static_cast<float>(atlas.joint_w_a[src_v[q]]) / 255.0f;
            acc.mesh.vertex_fiber_oct[dst * 2u + 0u] = f_oct[0];
            acc.mesh.vertex_fiber_oct[dst * 2u + 1u] = f_oct[1];
          }
          const size_t io = bi_base + k * 6u;
          if (dot3(fn, wn) >= 0.0f) {
            acc.mesh.indices[io + 0u] = vb + 0u; acc.mesh.indices[io + 1u] = vb + 1u; acc.mesh.indices[io + 2u] = vb + 2u;
            acc.mesh.indices[io + 3u] = vb + 0u; acc.mesh.indices[io + 4u] = vb + 2u; acc.mesh.indices[io + 5u] = vb + 3u;
          } else {
            acc.mesh.indices[io + 0u] = vb + 0u; acc.mesh.indices[io + 1u] = vb + 2u; acc.mesh.indices[io + 2u] = vb + 1u;
            acc.mesh.indices[io + 3u] = vb + 0u; acc.mesh.indices[io + 4u] = vb + 3u; acc.mesh.indices[io + 5u] = vb + 2u;
          }
        }
      };
      if (n_bev >= 1024u) {
        bs::parallel_for_range(0u, n_bev, emit_bevels, 256u);
      } else {
        emit_bevels(0u, n_bev);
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
  constexpr int kV = 24;
  constexpr int kT = 28;
  constexpr size_t kPtsPerTube = static_cast<size_t>(kV * kT);

  struct TubeSpec {
    V3 p0{};
    V3 p1{};
    V3 ax{};
    V3 e1{};
    V3 e2{};
    float r_base = 0.0f;
    float sat_m = 0.0f;
    uint8_t part_reg = 0u;
    uint8_t j0 = 0u;
    uint8_t j1 = 0u;
    TissueMeshAccum* sat_acc = nullptr;
    bool skip_sat = false;
  };

  auto jp = [&](RigJointId j) -> V3 {
    const auto& p = rig.joints[static_cast<size_t>(j)].pivot;
    return {p[0], p[1], p[2]};
  };

  std::vector<TubeSpec> specs;
  specs.reserve(5u);
  auto add_spec = [&](const V3& p0, const V3& p1, float r_base, float sat_m, uint8_t part_reg,
                      uint8_t j0, uint8_t j1, TissueMeshAccum& sat_acc, bool skip_sat) {
    const V3 ax = norm3(p1 - p0);
    V3 e1 = V3{0.0f, 0.0f, 1.0f} - ax * ax.z;
    if (len3(e1) < 0.15f) e1 = V3{1.0f, 0.0f, 0.0f} - ax * ax.x;
    e1 = norm3(e1);
    const V3 e2 = norm3(cross3(ax, e1));
    specs.push_back({p0, p1, ax, e1, e2, r_base, sat_m, part_reg, j0, j1, &sat_acc, skip_sat});
  };

  if (do_fas || do_tor) {
    add_spec(jp(RigJointId::PelvisRoot) + V3{0.0f, -0.15f * h_sc, 0.0f},
             jp(RigJointId::Cervical) + V3{0.0f, 0.05f * h_sc, 0.0f}, 0.165f * h_sc, sat.anterior_abdomen_mm * 0.001f, 0u,
             static_cast<uint8_t>(RigJointId::PelvisRoot), static_cast<uint8_t>(RigJointId::Thorax),
             acc_tor, !do_tor);
  }
  if (do_fas || do_lmb) {
    add_spec(jp(RigJointId::UpperArmL), jp(RigJointId::HandL), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 1u,
             static_cast<uint8_t>(RigJointId::UpperArmL), static_cast<uint8_t>(RigJointId::ForearmL), acc_lmb, !do_lmb);
    add_spec(jp(RigJointId::UpperArmR), jp(RigJointId::HandR), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 2u,
             static_cast<uint8_t>(RigJointId::UpperArmR), static_cast<uint8_t>(RigJointId::ForearmR), acc_lmb, !do_lmb || m_hemi);
    add_spec(jp(RigJointId::ThighL), jp(RigJointId::FootL), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 3u,
             static_cast<uint8_t>(RigJointId::ThighL), static_cast<uint8_t>(RigJointId::LowerLegL), acc_lmb, !do_lmb);
    add_spec(jp(RigJointId::ThighR), jp(RigJointId::FootR), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 4u,
             static_cast<uint8_t>(RigJointId::ThighR), static_cast<uint8_t>(RigJointId::LowerLegR), acc_lmb, !do_lmb || m_hemi);
  }
  if (specs.empty()) return;

  const size_t n_tubes = specs.size();
  const size_t total_pts = n_tubes * kPtsPerTube;
  std::vector<V3> all_pf(total_pts);
  std::vector<V3> all_ps(total_pts);
  std::vector<V3> all_rad_n(total_pts);

  // Parallel live-substrate directional probing across all body tubes (1T == 8T bit-exact).
  bs::parallel_for_range(0u, total_pts, [&](size_t b, size_t e) {
    for (size_t g = b; g < e; ++g) {
      const size_t ti = g / kPtsPerTube;
      const size_t rem = g % kPtsPerTube;
      const int iv = static_cast<int>(rem / static_cast<size_t>(kT));
      const int it = static_cast<int>(rem % static_cast<size_t>(kT));
      const TubeSpec& sp = specs[ti];
      const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
      const V3 c = lerp3(sp.p0, sp.p1, vf);
      const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(kT);
      const V3 n = norm3(sp.e1 * std::cos(ang) + sp.e2 * std::sin(ang));
      const V3 pr = c + n * sp.r_base;
      float s_hit = 0.0f;
      const bool ok = grid.probe_live_surface(pr, n, sp.part_reg, 0.018f * h_sc, -sp.r_base * 0.85f, 0.06f * h_sc, s_hit);
      const float r_f = ok ? std::max(sp.r_base * 0.45f, sp.r_base + s_hit + 0.002f + fas_thick) : (sp.r_base + fas_thick);
      all_pf[g] = c + n * r_f;
      all_ps[g] = c + n * (r_f + sp.sat_m);
      all_rad_n[g] = n;
    }
  }, 32u);

  auto emit_arr = [&](TissueMeshAccum& dst, size_t base_off, const std::vector<V3>& pts_all,
                      const TubeSpec& sp, BoneMaterialKind mat, bool hemi) {
    const uint32_t vb = static_cast<uint32_t>(dst.mesh.positions.size() / 3u);
    const uint8_t mu = static_cast<uint8_t>(mat);
    const auto fo = encode_oct_fiber_i8(sp.ax.x, sp.ax.y, sp.ax.z);
    const size_t new_nv = static_cast<size_t>(vb) + kPtsPerTube;
    dst.mesh.positions.resize(new_nv * 3u);
    dst.mesh.normals.resize(new_nv * 3u);
    dst.mesh.vertex_ao.resize(new_nv);
    dst.mesh.vertex_material.resize(new_nv);
    dst.mesh.vertex_joint_id.resize(new_nv);
    dst.mesh.vertex_joint_id_b.resize(new_nv);
    dst.mesh.vertex_joint_w_a.resize(new_nv);
    dst.mesh.vertex_fiber_oct.resize(new_nv * 2u);

    for (size_t loc = 0u; loc < kPtsPerTube; ++loc) {
      const int iv = static_cast<int>(loc / static_cast<size_t>(kT));
      const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
      const V3& p = pts_all[base_off + loc];
      const V3& n = all_rad_n[base_off + loc];
      const size_t d = static_cast<size_t>(vb) + loc;
      dst.mesh.positions[d * 3u + 0u] = p.x;
      dst.mesh.positions[d * 3u + 1u] = p.y;
      dst.mesh.positions[d * 3u + 2u] = p.z;
      dst.mesh.normals[d * 3u + 0u] = n.x;
      dst.mesh.normals[d * 3u + 1u] = n.y;
      dst.mesh.normals[d * 3u + 2u] = n.z;
      dst.mesh.vertex_ao[d] = 228u;
      dst.mesh.vertex_material[d] = mu;
      dst.mesh.vertex_joint_id[d] = sp.j0;
      dst.mesh.vertex_joint_id_b[d] = sp.j1;
      dst.mesh.vertex_joint_w_a[d] = 1.0f - vf;
      dst.mesh.vertex_fiber_oct[d * 2u + 0u] = fo[0];
      dst.mesh.vertex_fiber_oct[d * 2u + 1u] = fo[1];
    }

    dst.mesh.indices.reserve(dst.mesh.indices.size() + static_cast<size_t>((kV - 1) * kT * 6));
    for (int iv = 0; iv + 1 < kV; ++iv) {
      for (int it = 0; it < kT; ++it) {
        const int itn = (it + 1) % kT;
        const uint32_t a = vb + static_cast<uint32_t>(iv * kT + it);
        const uint32_t b = vb + static_cast<uint32_t>(iv * kT + itn);
        const uint32_t c = vb + static_cast<uint32_t>((iv + 1) * kT + it);
        const uint32_t d = vb + static_cast<uint32_t>((iv + 1) * kT + itn);
        if (hemi && pts_all[base_off + static_cast<size_t>(iv * kT + it)].x < -0.002f) continue;
        dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(b); dst.mesh.indices.push_back(d);
        dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(d); dst.mesh.indices.push_back(c);
      }
    }
  };

  for (size_t ti = 0u; ti < n_tubes; ++ti) {
    const TubeSpec& sp = specs[ti];
    const size_t base_off = ti * kPtsPerTube;
    if (do_fas) emit_arr(acc_fas, base_off, all_pf, sp, BoneMaterialKind::DeepFasciaAponeurosis, false);
    if (!sp.skip_sat) emit_arr(*sp.sat_acc, base_off, all_ps, sp, BoneMaterialKind::SubcutaneousAdipose, (sp.part_reg == 0u) && m_hemi);
  }
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
