// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Deep-Fold & 180-deg Vertical-Split Swimwear Seamless Leg-Arc & Zero-Notch Crotch Guard (`bs_anatomy`).
 *
 * Strictly gated on `deep_seat_w > 0.01f` (0.000000 mm no-op in upright/standing/neutral poses!):
 *   1. Constructs an exact un-skewed orthonormal anatomical frame `(side_ax, leg_up, back_ax)`
 *      from `spine_up` and `joint_warp_axes[j_flex]`, and extracts the ordered standing-hip
 *      leg-opening boundary loop (`arc_post` posterior buttock vs `arc_ant` anterior groin).
 *   2. Shapes `arc_post` across the standing buttock into ONE smooth, monotonic, convex arc
 *      sweeping cleanly from the outer lateral hip into the medial crotch exit (ZERO inward
 *      V-notch, ZERO wavy scallops, ZERO triangular skin wedge).
 *   3. Bridges the superior medial buttock edge (`arc_post`) smoothly and flush onto the outer
 *      pubis/crotch crest while leaving the anterior-groin lip (`arc_ant`) cleanly tucked behind
 *      without pulling it through the pubis wall (ZERO 180-deg fold-back, ZERO dark vertical
 *      seam crease, ZERO backfacing sliver!).
 *   4. Smoothly recesses the closed-hairpin trim & live-shell-tracked gusset liner behind the
 *      outer shell while fairing all visible leg-opening & underarm elastic binding ribbons.
 *   5. Unfolds all crotch/glute/hip/underarm creases (`< 35 deg`, `inv == 0`), harmonizes cross-
 *      seam shading normals (`C1` continuous), and lifts pre-baked intergluteal vertex AO.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/clothing/cloth_xpbd_internal.h"
#include "anatomy/clothing/swimsuit_split_hem_polish.h"
#include "core/parallel_for.h"

namespace bs::anatomy::cloth_xpbd_detail {

inline V3 split_closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(1e-12f, d1 - d3));
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(1e-12f, d2 - d6));
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    return b + (c - b) * ((d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)));
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  return a + ab * (vb * inv) + ac * (vc * inv);
}

inline void split_recompute_normals(
    const ProceduralBoneMesh& mesh, const std::vector<V3>& sw_p, std::vector<V3>& sw_n,
    const std::vector<V3>& fallback_n) {
  const size_t nv = sw_p.size(), nt = mesh.indices.size() / 3u;
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 fn = cross3(sw_p[b] - sw_p[a], sw_p[c] - sw_p[a]);
    acc[a] = acc[a] + fn; acc[b] = acc[b] + fn; acc[c] = acc[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    sw_n[i] = (len2_3(acc[i]) > 1e-12f) ? norm3(acc[i]) : fallback_n[i];
  }
}

template <typename TrimBindT>
inline void run_deep_fold_swim_seam_guard(
    ProceduralBoneMesh& mesh,
    const MeshComponentPartition& part,
    const ClothContactGrid& collider,
    const std::array<V3, 20>& joint_warp_axes,
    const std::vector<TrimBindT>& trim_binds,
    const std::vector<V3>& p_init,
    const std::vector<V3>& n_init,
    const std::vector<uint8_t>& is_boundary,
    const std::vector<uint8_t>& is_swim_trim,
    const std::vector<std::vector<uint32_t>>& sw_adj,
    std::vector<V3>& sw_p,
    std::vector<V3>& sw_n,
    float deep_seat_w,
    float h_scale) {
  const size_t nv = sw_p.size(), nt = mesh.indices.size() / 3u;
  if (deep_seat_w <= 0.01f || nv < 24u || collider.nx <= 0 || collider.ny <= 0 || collider.nz <= 0) return;

  const bool has_vm = (mesh.vertex_material.size() == nv);
  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  const bool has_jb = (mesh.vertex_joint_id_b.size() == nv && mesh.vertex_joint_w_a.size() == nv);

  std::vector<uint8_t> is_gusset(nv, 0u);
  std::vector<uint8_t> is_active(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] && !is_swim_trim[i] && has_vm && is_cloth_material(mesh.vertex_material[i])) {
      is_gusset[i] = 1u;
    }
    if (part.vert_is_shell[i] || is_swim_trim[i] || is_gusset[i]) is_active[i] = 1u;
  }

  // Two-tier closest-point-on-triangle skin query across ALL non-arm skin (Torso + both Legs).
  auto query_skin = [&](const V3& qp, const V3& nh, const V3& n0, int max_rad, float max_r,
                        V3& oq, V3& on, float& od) -> bool {
    const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
    const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
    const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
    const float r2_max = max_r * max_r;
    const float fast_ok2 = (0.022f * h_scale) * (0.022f * h_scale);
    const float mid_ok2 = (0.048f * h_scale) * (0.048f * h_scale);
    float bd1 = r2_max, bd2 = std::min(r2_max, (0.038f * h_scale) * (0.038f * h_scale));
    V3 q1{}, n1{}, q2{}, n2{};
    bool ok1 = false, ok2 = false;
    for (int rad = 0; rad <= max_rad; ++rad) {
      for (int dz = -rad; dz <= rad; ++dz)
        for (int dy = -rad; dy <= rad; ++dy)
          for (int dx = -rad; dx <= rad; ++dx) {
            if (rad > 0 && std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != rad) continue;
            const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
            if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
            const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
            for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
              const auto& tr = collider.tris[collider.cell_tris[k]];
              if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
              const float lim2 = std::max(bd1, bd2);
              if (len2_3(qp - tr.ctr) > 2.05f * (lim2 + tr.aabb_r2)) continue;
              const V3 q = split_closest_pt_tri(qp, tr.a, tr.b, tr.c);
              const float d2 = len2_3(qp - q);
              if (dot3(nh, tr.n) >= 0.18f && dot3(n0, tr.n) >= 0.10f) {
                if (d2 < bd1) { bd1 = d2; q1 = q; n1 = tr.n; ok1 = true; }
              } else if (d2 < bd2 && dot3(qp - q, tr.n) > -0.020f * h_scale) {
                bd2 = d2; q2 = q; n2 = tr.n; ok2 = true;
              }
            }
          }
      if (rad == 0 && ok1 && bd1 <= fast_ok2) break;
      if (rad == 1 && (ok1 || ok2) && std::min(bd1, bd2) <= mid_ok2) break;
    }
    if (ok1 && (!ok2 || bd1 <= (0.038f * h_scale) * (0.038f * h_scale) || bd1 <= bd2 * 2.5f)) {
      oq = q1; on = n1; od = std::sqrt(bd1); return true;
    }
    if (ok2) { oq = q2; on = n2; od = std::sqrt(bd2); return true; }
    return false;
  };

  // Fast local Baerentzen-Aanaes pseudonormal unilateral skin barrier.
  auto push_out_all_skin = [&](V3& qp, const V3& nh, const V3& n0, float req_h, float blend,
                               float max_push, bool allow_oblique) -> bool {
    const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
    const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
    const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
    if (ix < 0 || ix >= collider.nx || iy < 0 || iy >= collider.ny || iz < 0 || iz >= collider.nz) return false;
    const size_t ci = (static_cast<size_t>(iz) * collider.ny + iy) * collider.nx + ix;
    const uint32_t beg = collider.cell_offsets[ci], end = collider.cell_offsets[ci + 1u];
    if (beg >= end) return false;

    const float r_compat = 0.022f * h_scale, r_any = 0.0080f * h_scale;
    float bd_c = r_compat * r_compat, bd_a = r_any * r_any;
    V3 qc{}, nc{}, qa{}, na{};
    bool ok_c = false, ok_a = false;
    for (uint32_t k = beg; k < end; ++k) {
      const auto& tr = collider.tris[collider.cell_tris[k]];
      if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
      const float lim2 = std::max(bd_c, bd_a);
      if (len2_3(qp - tr.ctr) > 2.05f * (lim2 + tr.aabb_r2)) continue;
      const V3 q = split_closest_pt_tri(qp, tr.a, tr.b, tr.c);
      const float d2 = len2_3(qp - q);
      const bool compat = (dot3(nh, tr.n) >= 0.24f || dot3(n0, tr.n) >= 0.24f);
      if (compat && d2 < bd_c) { bd_c = d2; qc = q; nc = tr.n; ok_c = true; }
      if (allow_oblique && (compat || dot3(nh, tr.n) >= -0.35f || dot3(n0, tr.n) >= -0.35f) && d2 < bd_a) {
        bd_a = d2; qa = q; na = tr.n; ok_a = true;
      }
    }
    if (!ok_c && !ok_a) return false;
    auto eval_pseudo_cell = [&](const V3& bn, float bd2, bool compat_only) -> V3 {
      const float tr_r = std::sqrt(bd2) + 0.00038f * h_scale, tr_r2 = tr_r * tr_r;
      V3 acc{};
      for (uint32_t k = beg; k < end; ++k) {
        const auto& tr = collider.tris[collider.cell_tris[k]];
        if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
        if (compat_only && dot3(nh, tr.n) < 0.24f && dot3(n0, tr.n) < 0.24f) continue;
        if (!compat_only && dot3(nh, tr.n) < -0.35f && dot3(n0, tr.n) < -0.35f) continue;
        if (len2_3(qp - tr.ctr) > 2.05f * (tr_r2 + tr.aabb_r2)) continue;
        if (len2_3(qp - split_closest_pt_tri(qp, tr.a, tr.b, tr.c)) <= tr_r2) acc = acc + tr.n;
      }
      return (len2_3(acc) > 1e-8f) ? norm3(acc) : bn;
    };
    bool pushed = false;
    if (ok_c) {
      const V3 np = eval_pseudo_cell(nc, bd_c, true);
      const float sh = dot3(qp - qc, np);
      if (sh < req_h && sh > -0.020f * h_scale) {
        qp = qp + np * (std::min(req_h - sh, max_push) * blend);
        pushed = true;
      }
    }
    if (ok_a) {
      const V3 np = eval_pseudo_cell(na, bd_a, false);
      const float sh = dot3(qp - qa, np);
      if (sh < req_h * 0.88f && sh > -0.0055f * h_scale) {
        qp = qp + np * (std::min(req_h * 0.90f - sh, std::min(max_push, 0.0042f * h_scale)) * blend);
        pushed = true;
      }
    }
    return pushed;
  };

  // Smooth 3x3x3 Baerentzen-Aanaes pseudonormal unilateral skin barrier (shared by Stages 2 & 5).
  // Optional `proj_out_ax` strips opposing +-X cleft scissoring across the intergluteal valley so
  // unilateral outward clearance NEVER folds cloth across the 95-deg intergluteal skin ridge!
  auto push_out_pseudonormal_3x3 = [&](V3& qp, const V3& nh, float req_h, float blend,
                                       uint8_t skip_reg, float min_ndot,
                                       const V3* strip_ax, float strip_w) -> bool {
    const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
    const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
    const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
    const float max_r = 0.030f * h_scale;
    float bd2 = max_r * max_r;
    V3 bq{}, bn{};
    bool ok = false;
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
          if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
          const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
          for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
            const auto& tr = collider.tris[collider.cell_tris[k]];
            if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
            if (skip_reg != 0u && tr.region == skip_reg) continue;
            if (dot3(tr.n, nh) < min_ndot) continue;
            if (len2_3(qp - tr.ctr) > 2.05f * (bd2 + tr.aabb_r2)) continue;
            const V3 q = split_closest_pt_tri(qp, tr.a, tr.b, tr.c);
            const float d2 = len2_3(qp - q);
            if (d2 < bd2) { bd2 = d2; bq = q; bn = tr.n; ok = true; }
          }
        }
    if (!ok) return false;
    const float tr_r = std::sqrt(bd2) + 0.00045f * h_scale, tr_r2 = tr_r * tr_r;
    V3 p_acc{};
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
          if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
          const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
          for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
            const auto& tr = collider.tris[collider.cell_tris[k]];
            if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
            if (skip_reg != 0u && tr.region == skip_reg) continue;
            if (dot3(tr.n, nh) < min_ndot) continue;
            if (len2_3(qp - tr.ctr) > 2.05f * (tr_r2 + tr.aabb_r2)) continue;
            if (len2_3(qp - split_closest_pt_tri(qp, tr.a, tr.b, tr.c)) <= tr_r2) p_acc = p_acc + tr.n;
          }
        }
    const V3 np = (len2_3(p_acc) > 1e-8f) ? norm3(p_acc) : bn;
    const float sh = dot3(qp - bq, np);
    if (sh < req_h && sh > -0.026f * h_scale) {
      V3 dir = np;
      float scale = 1.0f;
      if (strip_ax && strip_w > 0.02f) {
        const V3 cand = np - (*strip_ax) * (dot3(np, *strip_ax) * strip_w);
        if (len2_3(cand) > 0.16f) {
          dir = norm3(cand);
          scale = 1.0f / std::max(0.55f, dot3(dir, np));
        }
      }
      qp = qp + dir * (std::min((req_h - sh) * scale, 0.016f * h_scale) * blend);
      return true;
    }
    return false;
  };

  // True shell AND trim boundary adjacencies (`edge count == 1` within each layer only).
  std::vector<std::vector<uint32_t>> bnd_adj(nv);
  std::vector<std::vector<uint32_t>> trim_bnd_adj(nv);
  std::vector<uint8_t> is_trim_bnd(nv, 0u);
  std::vector<uint8_t> near_bnd_1(nv, 0u);
  {
    std::unordered_map<uint64_t, uint8_t> ec, tec;
    ec.reserve(nt * 2u);
    tec.reserve(nt);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (part.vert_is_shell[a] && part.vert_is_shell[b] && part.vert_is_shell[c]) {
        ++ec[edge_key(a, b)]; ++ec[edge_key(b, c)]; ++ec[edge_key(c, a)];
        if (is_boundary[a] || is_boundary[b] || is_boundary[c]) {
          near_bnd_1[a] = near_bnd_1[b] = near_bnd_1[c] = 1u;
        }
      } else if (is_swim_trim[a] && is_swim_trim[b] && is_swim_trim[c]) {
        ++tec[edge_key(a, b)]; ++tec[edge_key(b, c)]; ++tec[edge_key(c, a)];
      }
    }
    for (const auto& [k, cnt] : ec) {
      if (cnt != 1u) continue;
      const uint32_t u = static_cast<uint32_t>(k >> 32), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      bnd_adj[u].push_back(v); bnd_adj[v].push_back(u);
    }
    for (const auto& [k, cnt] : tec) {
      if (cnt != 1u) continue;
      const uint32_t u = static_cast<uint32_t>(k >> 32), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      trim_bnd_adj[u].push_back(v); trim_bnd_adj[v].push_back(u);
      is_trim_bnd[u] = is_trim_bnd[v] = 1u;
    }
  }

  // Extract ordered closed boundary loops of the main shell (`comp[0]`).
  std::vector<std::vector<uint32_t>> shell_loops;
  {
    std::vector<uint8_t> vis(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (vis[i] || bnd_adj[i].empty()) continue;
      std::vector<uint32_t> lp;
      uint32_t cur = static_cast<uint32_t>(i), prev = 0xFFFFFFFFu;
      while (!vis[cur]) {
        vis[cur] = 1u;
        lp.push_back(cur);
        uint32_t nxt = 0xFFFFFFFFu;
        for (uint32_t nb : bnd_adj[cur]) {
          if (nb != prev && !vis[nb]) { nxt = nb; break; }
        }
        if (nxt == 0xFFFFFFFFu) break;
        prev = cur; cur = nxt;
      }
      if (lp.size() >= 16u) shell_loops.push_back(std::move(lp));
    }
  }

  std::vector<V3> p_anchor = p_init;
  std::vector<uint8_t> is_wedged_v(nv, 0u);
  std::vector<uint8_t> is_seam_v(nv, 0u);
  std::vector<uint8_t> is_ant_tuck_v(nv, 0u);
  std::vector<uint8_t> is_ant_crease_v(nv, 0u);
  std::vector<float> bridge_w(nv, 0.0f);
  const float seat_h = 0.0029f * h_scale;
  const float trim_h = 0.0018f * h_scale;
  const float max_lift = 0.140f * h_scale, max_anchor = 0.056f * h_scale;

  struct FlexHipFrame {
    bool valid = false;
    uint8_t j_flex = 14u;
    float flex_w = 0.0f;
    V3 pel_c{};
    V3 leg_up{};
    V3 side_ax{};
    V3 back_ax{};
    float s_pk = 0.0f;
    float s_exit = 0.0f;
    float xl_apex = 0.015f;
    float xl_exit = 0.018f;
    std::array<float, 24> zb_bridge{};
  };
  std::vector<FlexHipFrame> flex_frames;

  // Monotone-decreasing height smoother staying close to natural vertex distribution (zero foldover!).
  auto build_monotone_sv = [](const std::vector<float>& raw_sv, float s_start, float s_end) -> std::vector<float> {
    const size_t n = raw_sv.size();
    std::vector<float> out(n, s_start);
    if (n <= 1u) return out;
    out[0] = s_start;
    out[n - 1u] = s_end;
    for (size_t k = 1u; k + 1u < n; ++k) out[k] = std::clamp(raw_sv[k], s_end, s_start);
    for (int it = 0; it < 16; ++it) {
      for (size_t k = 1u; k + 1u < n; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(n - 1u);
        const float lin = s_start * (1.0f - u) + s_end * u;
        const float avg = 0.5f * (out[k - 1u] + out[k + 1u]);
        out[k] = out[k] * 0.35f + avg * 0.57f + lin * 0.08f;
      }
      for (size_t k = 1u; k < n; ++k) if (out[k] > out[k - 1u]) out[k] = out[k - 1u];
      for (size_t k = n - 1u; k > 0u; --k) if (out[k - 1u] < out[k]) out[k - 1u] = out[k];
      out[0] = s_start;
      out[n - 1u] = s_end;
    }
    return out;
  };

  // Stage 2: Loop-Driven Seamless Posterior Buttock Leg-Arc + Flush Pubis-Crest Bridge + Harmonic Diffusion!
  if (has_j) {
    const V3 spine_up = joint_warp_axes[2u];
    V3 pel_sum{}; size_t pel_cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i]) continue;
      if (mesh.vertex_joint_id[i] == 0u &&
          (!has_jb || mesh.vertex_joint_id_b[i] == 0u || mesh.vertex_joint_w_a[i] > 0.92f)) {
        pel_sum = pel_sum + p_init[i]; ++pel_cnt;
      }
    }
    const V3 pel_c = (pel_cnt > 8u) ? (pel_sum * (1.0f / static_cast<float>(pel_cnt)))
                                    : V3{0.0f, 0.92f * h_scale, 0.0f};

    for (uint8_t j_flex : {uint8_t{14u}, uint8_t{15u}}) {
      const V3 leg_up = joint_warp_axes[j_flex];
      const float flex_w = smoothstep01(-0.35f, -0.75f, dot3(spine_up, leg_up)) * deep_seat_w;
      if (flex_w < 0.05f) continue;

      V3 lat_acc{}; size_t flex_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i]) continue;
        const bool on_flex = (mesh.vertex_joint_id[i] == j_flex) ||
                             (has_jb && mesh.vertex_joint_id_b[i] == j_flex && mesh.vertex_joint_w_a[i] < 0.85f);
        if (!on_flex) continue;
        const V3 r = p_init[i] - pel_c;
        lat_acc = lat_acc + (r - leg_up * dot3(r, leg_up));
        ++flex_cnt;
      }
      if (flex_cnt < 16u || len3(lat_acc) < 1e-4f) continue;

      // Exact un-skewed orthonormal anatomical frame `(side_ax, leg_up, back_ax)`.
      const float side_sgn = (j_flex == 14u) ? 1.0f : -1.0f;
      const V3 fwd_perp = spine_up - leg_up * dot3(spine_up, leg_up);
      V3 back_ax{};
      V3 side_ax{};
      if (len3(fwd_perp) > 0.08f) {
        back_ax = norm3(fwd_perp * -1.0f);
        side_ax = norm3(cross3(back_ax, leg_up) * side_sgn);
        if (dot3(side_ax, lat_acc) < 0.0f) {
          side_ax = side_ax * -1.0f;
          back_ax = norm3(cross3(leg_up, side_ax) * side_sgn);
        }
      } else {
        side_ax = norm3(lat_acc);
        back_ax = norm3(cross3(leg_up, side_ax) * side_sgn);
      }

      // Identify the exact closed boundary loop of the flexed standing leg opening.
      const std::vector<uint32_t>* flex_loop = nullptr;
      float best_loop_smax = -1e9f;
      for (const auto& lp : shell_loops) {
        if (lp.size() < 48u) continue;
        double xl_sum = 0.0;
        float smax = -1e9f;
        for (uint32_t vi : lp) {
          const V3 r = p_init[vi] - pel_c;
          xl_sum += static_cast<double>(dot3(r, side_ax));
          smax = std::max(smax, dot3(r, leg_up));
        }
        const float xl_mean = static_cast<float>(xl_sum / static_cast<double>(lp.size()));
        if (xl_mean > 0.035f * h_scale && smax > best_loop_smax) {
          best_loop_smax = smax;
          flex_loop = &lp;
        }
      }
      if (!flex_loop) continue;

      const auto& L = *flex_loop;
      const size_t M = L.size();
      size_t k_apex = 0u, k_lat = 0u;
      float best_apex_s = -1e9f, best_lat_x = -1e9f;
      for (size_t k = 0u; k < M; ++k) {
        const V3 r = p_init[L[k]] - pel_c;
        const float sv = dot3(r, leg_up), xl = dot3(r, side_ax);
        if (xl < 0.060f * h_scale && sv > best_apex_s) { best_apex_s = sv; k_apex = k; }
        if (xl > best_lat_x) { best_lat_x = xl; k_lat = k; }
      }
      if (k_apex == k_lat || best_apex_s < -1e8f) continue;

      std::vector<uint32_t> path_fwd, path_bwd;
      for (size_t k = k_apex;; k = (k + 1u) % M) {
        path_fwd.push_back(L[k]);
        if (k == k_lat) break;
      }
      for (size_t k = k_apex;; k = (k + M - 1u) % M) {
        path_bwd.push_back(L[k]);
        if (k == k_lat) break;
      }
      auto mean_zb = [&](const std::vector<uint32_t>& seq) -> float {
        double s = 0.0;
        for (uint32_t v : seq) s += static_cast<double>(dot3(p_init[v] - pel_c, back_ax));
        return static_cast<float>(s / static_cast<double>(std::max<size_t>(1u, seq.size())));
      };
      const std::vector<uint32_t>& arc_post = (mean_zb(path_fwd) >= mean_zb(path_bwd)) ? path_fwd : path_bwd;
      const std::vector<uint32_t>& arc_ant  = (mean_zb(path_fwd) >= mean_zb(path_bwd)) ? path_bwd : path_fwd;
      if (arc_post.size() < 24u || arc_ant.size() < 24u) continue;

      const float s_pk = best_apex_s;
      const float s_exit = s_pk - 0.154f * h_scale;
      // Land `arc_post` cleanly FLUSH right on top of the flat outer pubis plateau (`xl ~ +0.008..+0.012`)
      // with ~4 mm solid overlap onto the flat `-Z` pubis face -> ZERO pinhole gap, ZERO vertical step shadow!
      const float xl_apex = std::clamp(dot3(p_init[arc_post.front()] - pel_c, side_ax) - 0.0115f * h_scale,
                                       0.0015f * h_scale, 0.0056f * h_scale);
      const float xl_exit = 0.0066f * h_scale;

      // Measure 24-bin exact posterior `zb` of the outer pubis crest (`xl in [xl_seam - 16mm .. xl_seam]`)
      // and the adjacent standing buttock cheek (`xl in [xl_seam + 24mm .. xl_seam + 72mm]`).
      // Exclude raised opposing-leg skin (`opp_leg_reg`) so `zb_br` NEVER shoots out onto the raised thigh!
      const uint8_t flex_leg_reg = (j_flex == 14u) ? 3u : 4u;
      const uint8_t opp_leg_reg = (j_flex == 14u) ? 4u : 3u;

      constexpr int kNB = 24;
      const float s_lo = s_exit - 0.012f * h_scale, s_hi = s_pk + 0.004f * h_scale;
      const float inv_span = 1.0f / std::max(1e-5f, s_hi - s_lo);
      auto eval_xl_seam = [&](float sv) -> float {
        const float u = clamp01((s_pk - sv) / std::max(1e-5f, s_pk - s_exit));
        return xl_apex * (1.0f - u) + xl_exit * u;
      };
      std::array<float, kNB> zb_l{}, zb_pub{}, zb_br{};
      std::array<uint8_t, kNB> ok_l{}, ok_pub{};
      std::array<std::vector<float>, kNB> pub_samples{};
      zb_l.fill(-1e9f); zb_pub.fill(-1e9f); ok_l.fill(0u); ok_pub.fill(0u);
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i]) continue;
        const V3 r = p_init[i] - pel_c;
        const float sv = dot3(r, leg_up), xl = dot3(r, side_ax), zb = dot3(r, back_ax);
        if (sv < s_lo || sv > s_hi || zb < 0.020f * h_scale) continue;
        const int bi = std::clamp(static_cast<int>((sv - s_lo) * inv_span * kNB), 0, kNB - 1);
        const float xs = eval_xl_seam(sv);
        if (xl >= xs + 0.024f * h_scale && xl <= xs + 0.072f * h_scale) {
          zb_l[bi] = std::max(zb_l[bi], zb); ok_l[bi] = 1u;
        } else if (xl >= xs - 0.018f * h_scale && xl <= xs + 0.002f * h_scale && dot3(n_init[i], back_ax) > 0.50f) {
          const uint8_t j_opp = (j_flex == 14u) ? 15u : 14u;
          const bool on_opp = (mesh.vertex_joint_id[i] == j_opp) ||
                              (has_jb && mesh.vertex_joint_id_b[i] == j_opp && mesh.vertex_joint_w_a[i] < 0.80f);
          if (!on_opp) pub_samples[bi].push_back(zb);
        }
      }
      for (int bi = 0; bi < kNB; ++bi) {
        if (!pub_samples[bi].empty()) {
          std::sort(pub_samples[bi].begin(), pub_samples[bi].end());
          const size_t idx75 = (pub_samples[bi].size() * 3u) / 4u;
          zb_pub[bi] = pub_samples[bi][std::min(idx75, pub_samples[bi].size() - 1u)];
          ok_pub[bi] = 1u;
        }
      }
      auto fill_1d = [](std::array<float, kNB>& a, std::array<uint8_t, kNB>& ok) {
        for (int bi = 0; bi < kNB; ++bi) {
          if (ok[bi]) continue;
          int best = -1, bd = 999;
          for (int bj = 0; bj < kNB; ++bj) if (ok[bj] && std::abs(bj - bi) < bd) { bd = std::abs(bj - bi); best = bj; }
          if (best >= 0) { a[bi] = a[best]; ok[bi] = 1u; }
        }
      };
      fill_1d(zb_l, ok_l); fill_1d(zb_pub, ok_pub);

      const V3 post_n_hint = norm3(back_ax * 0.88f + leg_up * 0.16f);
      for (int bi = 0; bi < kNB; ++bi) {
        const float sv_bi = s_lo + (static_cast<float>(bi) + 0.5f) / static_cast<float>(kNB) * (s_hi - s_lo);
        const float xs = eval_xl_seam(sv_bi);
        const float zl = ok_l[bi] ? zb_l[bi] : (0.100f * h_scale);
        const float zp = ok_pub[bi] ? zb_pub[bi] : zl;
        // Stay strictly flush with the flat outer pubis wall (`zp + 0.4 mm`), NEVER shooting out onto raised thigh!
        const float z_taut = zp * 0.94f + std::min(zl, zp + 0.004f * h_scale) * 0.06f + 0.0004f * h_scale;
        // Query ONLY Torso + standing-leg skin strictly on the standing side (`xl >= xs - 6 mm`)!
        V3 probe = pel_c + leg_up * sv_bi + side_ax * xs + back_ax * (zp + 0.012f * h_scale);
        float z_sk = z_taut - 0.015f * h_scale;
        {
          const int ix = static_cast<int>(std::floor((probe.x - collider.bmin.x) * collider.inv_cell));
          const int iy = static_cast<int>(std::floor((probe.y - collider.bmin.y) * collider.inv_cell));
          const int iz = static_cast<int>(std::floor((probe.z - collider.bmin.z) * collider.inv_cell));
          float bd2 = (0.045f * h_scale) * (0.045f * h_scale);
          V3 sq{}, sn{}; bool ok = false;
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
                if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
                const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
                for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
                  const auto& tr = collider.tris[collider.cell_tris[k]];
                  if (tr.layer != 0u || (tr.region != 0u && tr.region != flex_leg_reg)) continue;
                  if (dot3(tr.n, back_ax) < 0.30f) continue;
                  const V3 q = split_closest_pt_tri(probe, tr.a, tr.b, tr.c);
                  if (dot3(q - pel_c, side_ax) < xs - 0.006f * h_scale) continue;
                  const float d2 = len2_3(probe - q);
                  if (d2 < bd2) { bd2 = d2; sq = q; sn = tr.n; ok = true; }
                }
              }
          if (ok) z_sk = dot3(sq + sn * (seat_h * 1.15f) - pel_c, back_ax);
        }
        zb_br[bi] = std::min(zp + 0.0022f * h_scale, std::max(z_taut, z_sk));
      }
      for (int sp = 0; sp < 8; ++sp) {
        auto nxt = zb_br;
        for (int bi = 1; bi < kNB - 1; ++bi) nxt[bi] = zb_br[bi] * 0.50f + 0.25f * (zb_br[bi - 1] + zb_br[bi + 1]);
        zb_br = nxt;
      }
      auto eval_zb_bridge = [&](float sv) -> float {
        const float f = std::clamp((sv - s_lo) * inv_span * static_cast<float>(kNB) - 0.5f, 0.0f, static_cast<float>(kNB - 1));
        const int i0 = static_cast<int>(std::floor(f));
        const int i1 = std::min(kNB - 1, i0 + 1);
        const float a = f - static_cast<float>(i0);
        return zb_br[i0] * (1.0f - a) + zb_br[i1] * a;
      };

      FlexHipFrame ff{};
      ff.valid = true; ff.j_flex = j_flex; ff.flex_w = flex_w;
      ff.pel_c = pel_c; ff.leg_up = leg_up; ff.side_ax = side_ax; ff.back_ax = back_ax;
      ff.s_pk = s_pk; ff.s_exit = s_exit; ff.xl_apex = xl_apex; ff.xl_exit = xl_exit;
      ff.zb_bridge = zb_br;
      flex_frames.push_back(ff);

      size_t idx_corner = std::min<size_t>(arc_post.size() / 3u, 22u);
      for (size_t k = 6u; k + 12u < arc_post.size(); ++k) {
        const V3 r = p_init[arc_post[k]] - pel_c;
        const float xl_k = dot3(r, side_ax), sv_k = dot3(r, leg_up);
        if (xl_k >= 0.045f * h_scale && sv_k <= s_exit + 0.028f * h_scale) { idx_corner = k; break; }
      }
      size_t k_hip_outer = arc_post.size() - 1u;
      for (size_t k = idx_corner + 8u; k < arc_post.size(); ++k) {
        const V3 r = p_init[arc_post[k]] - pel_c;
        if (dot3(r, side_ax) > 0.148f * h_scale && dot3(r, back_ax) <= 0.062f * h_scale) {
          k_hip_outer = k; break;
        }
      }
      size_t idx_exit = std::min<size_t>(arc_ant.size() / 3u, 30u);
      for (size_t k = 4u; k + 12u < arc_ant.size(); ++k) {
        const V3 r = p_init[arc_ant[k]] - pel_c;
        const float sv_k = dot3(r, leg_up), xl_k = dot3(r, side_ax);
        if (sv_k <= s_exit || xl_k > 0.028f * h_scale) { idx_exit = k; break; }
      }

      std::vector<uint8_t> h_pin(nv, 0u);
      std::vector<V3> h_disp(nv, {0.0f, 0.0f, 0.0f});
      const V3 diff_ctr = pel_c + leg_up * (s_pk - 0.065f * h_scale) + side_ax * (0.068f * h_scale) +
                          back_ax * (0.078f * h_scale);
      const float diff_r2 = (0.215f * h_scale) * (0.215f * h_scale);
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i]) { h_pin[i] = 1u; continue; }
        const V3 r = p_init[i] - pel_c;
        const float sv = dot3(r, leg_up), xl = dot3(r, side_ax), zb = dot3(r, back_ax);
        if (is_boundary[i] || len2_3(p_init[i] - diff_ctr) > diff_r2 ||
            sv < s_exit - 0.085f * h_scale || xl < -0.045f * h_scale) {
          h_pin[i] = 1u;
        }
        // Mark hidden anterior groin fold vertices (`sv < s_exit + 18mm`, `zb < 42mm`, `xl > 32mm`) where thigh
        // and inverted belly press together so Stage 3/5 unfold them cleanly instead of fighting opposing skin!
        if (sv < s_exit + 0.018f * h_scale && sv > s_exit - 0.080f * h_scale &&
            xl > 0.032f * h_scale && zb < 0.044f * h_scale) {
          is_ant_crease_v[i] = 1u;
        }
      }

      auto project_unilateral = [&](V3 cand, const V3& nh, const V3& n0) -> V3 {
        V3 sq{}, sn{}; float sd = 0.0f;
        if (query_skin(cand, nh, n0, 1, 0.050f * h_scale, sq, sn, sd)) {
          const float sh = dot3(cand - sq, sn);
          if (sh < seat_h) cand = sq + sn * seat_h;
        }
        return cand;
      };

      // Segment 1: Posterior-medial standing buttock edge (`arc_post[0 .. idx_corner]`):
      // Lands cleanly FLUSH on the outer pubis crest (`xl_seam`, `zb_bridge`), NEVER pulling top-crest
      // vertices downward off the upper buttock dome (`sv_t >= sv_init` near `w_top`)!
      std::vector<float> post_raw_sv(idx_corner + 1u);
      for (size_t k = 0u; k <= idx_corner; ++k) post_raw_sv[k] = dot3(p_init[arc_post[k]] - pel_c, leg_up);
      const std::vector<float> post_sv = build_monotone_sv(post_raw_sv, s_pk, s_exit);
      for (size_t k = 0u; k <= idx_corner; ++k) {
        const uint32_t vi = arc_post[k];
        const V3 r0 = p_init[vi] - pel_c;
        const float sv_0 = dot3(r0, leg_up);
        const float w_top = smoothstep01(s_pk - 0.036f * h_scale, s_pk - 0.002f * h_scale, std::max(post_sv[k], sv_0));
        const float sv_t = post_sv[k] * (1.0f - 0.70f * w_top) + std::max(post_sv[k], sv_0 + 0.003f * h_scale) * (0.70f * w_top);
        const float xl_t = eval_xl_seam(sv_t);
        const float zb_t = eval_zb_bridge(sv_t);
        const float zb_use = std::max(zb_t, dot3(r0, back_ax) * (0.20f * w_top) + zb_t * (1.0f - 0.20f * w_top));
        V3 cand = pel_c + leg_up * sv_t + side_ax * xl_t + back_ax * zb_use;
        const V3 nh_top = norm3(post_n_hint * (1.0f - 0.50f * w_top) + leg_up * (0.50f * w_top));
        cand = project_unilateral(cand, nh_top, n_init[vi]);
        h_disp[vi] = (cand - p_init[vi]) * flex_w;
        is_seam_v[vi] = 1u; is_wedged_v[vi] = 1u;
      }

      // Segment 2: Anterior-medial pubis lip (`arc_ant[0 .. idx_exit]`):
      // Keep this folded-under lip smoothly recessed behind `zb_bridge` (gradual ramp from `k=0..8` at top
      // apex so the apex triangle fan NEVER kinks into a 179-deg knife-edge fold!).
      std::vector<float> ant_raw_sv(idx_exit + 1u);
      for (size_t k = 0u; k <= idx_exit; ++k) ant_raw_sv[k] = dot3(p_init[arc_ant[k]] - pel_c, leg_up);
      const std::vector<float> ant_sv = build_monotone_sv(ant_raw_sv, s_pk, s_exit);
      for (size_t k = 0u; k <= idx_exit; ++k) {
        const uint32_t vi = arc_ant[k];
        const float sv_t = ant_sv[k];
        const float w_apex = 1.0f - smoothstep01(0.0f, 8.0f, static_cast<float>(k));
        const V3 r0 = p_init[vi] - pel_c;
        const float zb_br_s = eval_zb_bridge(sv_t);
        const float zb_max_tuck = zb_br_s - (0.0042f * (1.0f - w_apex) + 0.0002f * w_apex) * h_scale;
        const float zb_t = (w_apex > 0.01f)
                               ? (std::min(dot3(r0, back_ax), zb_max_tuck) * (1.0f - w_apex) + zb_max_tuck * w_apex)
                               : std::min(dot3(r0, back_ax), zb_max_tuck);
        const float xl_t = std::clamp(dot3(r0, side_ax), eval_xl_seam(sv_t) - 0.003f * h_scale,
                                      eval_xl_seam(sv_t) + 0.005f * h_scale);
        V3 cand = pel_c + leg_up * sv_t + side_ax * xl_t + back_ax * zb_t;
        h_disp[vi] = (cand - p_init[vi]) * flex_w;
        is_ant_tuck_v[vi] = 1u;
      }

      // Segment 3: Visible standing left-buttock lower hem (`arc_post[idx_corner .. k_hip_outer]`):
      // ONE smooth, monotonic, convex cheek arc sweeping cleanly from outer hip -> medial crotch exit!
      const V3 r_outer = p_init[arc_post[k_hip_outer]] - pel_c;
      const float xl_outer = dot3(r_outer, side_ax);
      const float s_outer = std::clamp(dot3(r_outer, leg_up), s_exit + 0.032f * h_scale, s_pk - 0.112f * h_scale);
      const float zb_corner = eval_zb_bridge(s_exit);
      const size_t n_arc = (k_hip_outer > idx_corner) ? (k_hip_outer - idx_corner) : 1u;

      std::vector<float> cum_t(n_arc + 1u, 0.0f);
      for (size_t j = 1u; j <= n_arc; ++j) {
        const V3 a = p_init[arc_post[idx_corner + j - 1u]];
        const V3 b = p_init[arc_post[idx_corner + j]];
        cum_t[j] = cum_t[j - 1u] + std::max(0.0005f * h_scale, len3(b - a));
      }
      const float tot_arc = std::max(1e-5f, cum_t.back());

      for (size_t j = 1u; j <= n_arc; ++j) {
        const uint32_t vi = arc_post[idx_corner + j];
        const float t = cum_t[j] / tot_arc;
        const float xl_t = xl_exit + (xl_outer - xl_exit) * t;
        const float sv_t = s_exit + (s_outer - s_exit) * std::pow(t, 0.72f);
        const V3 r_i = p_init[vi] - pel_c;
        const float zb_init = std::max(dot3(r_i, back_ax), 0.055f * h_scale);
        const V3 probe = pel_c + leg_up * sv_t + side_ax * xl_t + back_ax * (std::max(zb_init, zb_corner) + 0.025f * h_scale);
        const V3 nh_cheek = norm3(back_ax * (0.92f - 0.35f * t * t) + side_ax * (0.48f * t * t));
        V3 sq{}, sn{}; float sd = 0.0f;
        V3 cand = pel_c + leg_up * sv_t + side_ax * xl_t + back_ax * zb_init;
        if (query_skin(probe, nh_cheek, nh_cheek, 2, 0.085f * h_scale, sq, sn, sd)) {
          const V3 c_sk = sq + sn * seat_h;
          const float zb_sk = dot3(c_sk - pel_c, back_ax);
          const float w_br = 1.0f - smoothstep01(0.0f, 0.30f, t);
          const float zb_f = std::max(zb_sk, zb_sk * (1.0f - w_br) + zb_corner * w_br);
          cand = pel_c + leg_up * sv_t + side_ax * xl_t + back_ax * zb_f;
          cand = project_unilateral(cand, nh_cheek, sn);
        }
        h_disp[vi] = (cand - p_init[vi]) * flex_w;
        is_wedged_v[vi] = 1u;
        for (uint32_t nb : sw_adj[vi]) if (part.vert_is_shell[nb]) is_wedged_v[nb] = 1u;
      }
      const V3 outer_disp = h_disp[arc_post[k_hip_outer]];
      const size_t lat_rem = (arc_post.size() - 1u > k_hip_outer) ? (arc_post.size() - 1u - k_hip_outer) : 0u;
      for (size_t j = 1u; j <= lat_rem; ++j) {
        const uint32_t vi = arc_post[k_hip_outer + j];
        const float w = 1.0f - smoothstep01(0.0f, static_cast<float>(lat_rem + 1u), static_cast<float>(j));
        V3 cand = project_unilateral(p_init[vi] + outer_disp * w, n_init[vi], n_init[vi]);
        h_disp[vi] = cand - p_init[vi];
      }

      for (int bs = 0; bs < 12; ++bs) {
        auto nxt_b = h_disp;
        const size_t j_beg = (idx_corner > 4u) ? (idx_corner - 4u) : 1u;
        for (size_t k = j_beg; k < k_hip_outer; ++k) {
          const uint32_t u0 = arc_post[k - 1u];
          const uint32_t vi = arc_post[k];
          const uint32_t u1 = arc_post[k + 1u];
          nxt_b[vi] = h_disp[vi] * 0.50f + (h_disp[u0] + h_disp[u1]) * 0.25f;
        }
        h_disp.swap(nxt_b);
      }

      // 72-pass harmonic interior Laplacian diffusion across standing buttock & medial crotch!
      for (int hp = 0; hp < 72; ++hp) {
        auto nxt_d = h_disp;
        for (size_t i = 0u; i < nv; ++i) {
          if (h_pin[i] || sw_adj[i].empty()) continue;
          V3 s{}; int cnt = 0;
          for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { s = s + h_disp[nb]; ++cnt; }
          if (cnt > 0) nxt_d[i] = s * (1.0f / static_cast<float>(cnt));
        }
        h_disp.swap(nxt_d);
      }

      // Taut-bridge mask `bridge_w[i]` spans the ENTIRE intergluteal hollow & top crotch arch
      // (`sv` all the way up to `s_pk + 56 mm`, `zb` from `-55 mm` over the top dome to `+150 mm`)
      // so Stage 3/5 NEVER suck cloth down into the `x=+0.030/+0.006/-0.007` intergluteal cleft!
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i]) continue;
        const V3 cand = p_init[i] + h_disp[i];
        const V3 r = cand - pel_c;
        const float sv = dot3(r, leg_up), xl = dot3(r, side_ax), zb = dot3(r, back_ax);
        const float wx = smoothstep01(-0.024f * h_scale, -0.008f * h_scale, xl) *
                         (1.0f - smoothstep01(0.056f * h_scale, 0.088f * h_scale, xl));
        const float ws = smoothstep01(s_exit - 0.010f * h_scale, s_exit + 0.006f * h_scale, sv) *
                         (1.0f - smoothstep01(s_pk + 0.048f * h_scale, s_pk + 0.068f * h_scale, sv));
        const float w_top_dome = smoothstep01(s_pk - 0.048f * h_scale, s_pk - 0.012f * h_scale, sv) *
                                 smoothstep01(-0.058f * h_scale, -0.016f * h_scale, zb);
        const float wz = std::max(smoothstep01(0.014f * h_scale, 0.044f * h_scale, zb), w_top_dome);
        bridge_w[i] = std::max(bridge_w[i], wx * ws * wz * flex_w);
      }

      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i]) continue;
        if (len2_3(h_disp[i]) < 1e-10f && !is_wedged_v[i] && bridge_w[i] < 0.01f) continue;
        V3 cand = p_init[i] + h_disp[i];
        if (!is_ant_tuck_v[i]) {
          V3 bq{}, bn{}; float bd = 0.0f;
          if (query_skin(cand, sw_n[i], n_init[i], 1, 0.052f * h_scale, bq, bn, bd)) {
            const float bh = dot3(cand - bq, bn);
            if (bh < seat_h) {
              cand = bq + bn * seat_h;
            } else if (bridge_w[i] < 0.99f && !is_seam_v[i]) {
              const float pull_in = (1.0f - bridge_w[i]) * 0.85f;
              cand = cand * (1.0f - pull_in) + (bq + bn * seat_h) * pull_in;
            }
          }
        }
        sw_p[i] = cand;
        p_anchor[i] = cand;
        is_wedged_v[i] = 1u;
      }

      // Volume-preserving Taubin unfolding (+0.48 / -0.49) inside `bridge_w` with strict unilateral dome-skin
      // barrier (`push_out_dome_skin`): erases LBS accordion pleats WITHOUT shrinking the convex buttock dome
      // or collapsing the top crotch arch (`y ~ 1.036`) into the skin!
      const V3 dome_ctr = pel_c + leg_up * (s_pk - 0.075f * h_scale) + side_ax * (0.042f * h_scale) -
                          back_ax * (0.015f * h_scale);
      split_recompute_normals(mesh, sw_p, sw_n, n_init);
      for (int bp = 0; bp < 24; ++bp) {
        if (bp > 0 && (bp % 6) == 0) split_recompute_normals(mesh, sw_p, sw_n, n_init);
        for (int sub = 0; sub < 2; ++sub) {
          const float sgn = (sub == 0) ? 0.48f : -0.46f;
          auto nxt_p = sw_p;
          for (size_t i = 0u; i < nv; ++i) {
            if (!part.vert_is_shell[i] || is_boundary[i] || bridge_w[i] < 0.08f || sw_adj[i].empty()) continue;
            V3 avg{}; int ac = 0;
            for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { avg = avg + sw_p[nb]; ++ac; }
            if (ac >= 3) {
              const float wl = sgn * smoothstep01(0.08f, 0.40f, bridge_w[i]);
              V3 step = (avg * (1.0f / static_cast<float>(ac)) - sw_p[i]) * wl;
              const float sl = len3(step);
              if (sl > 0.0045f * h_scale) step = step * ((0.0045f * h_scale) / sl);
              nxt_p[i] = sw_p[i] + step;
            }
          }
          sw_p.swap(nxt_p);
        }
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (!part.vert_is_shell[i] || bridge_w[i] < 0.08f || is_ant_tuck_v[i]) continue;
            const V3 r_d = sw_p[i] - dome_ctr;
            const V3 nh_dome = norm3(r_d * 0.50f + sw_n[i] * 0.50f);
            const float req_b = seat_h * 1.35f;
            const uint8_t skip_reg = (dot3(sw_p[i] - pel_c, side_ax) > -0.002f * h_scale) ? opp_leg_reg : 0u;
            (void)push_out_pseudonormal_3x3(sw_p[i], nh_dome, req_b, 1.00f, skip_reg, 0.02f, &side_ax, bridge_w[i]);
            (void)push_out_all_skin(sw_p[i], nh_dome, sw_n[i], req_b, 0.85f, 0.012f * h_scale, false);
          }
        }, 64u);
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (part.vert_is_shell[i] && bridge_w[i] >= 0.08f) p_anchor[i] = sw_p[i];
      }
    }
  }

  auto clamp_anchor = [&](const V3& cand, size_t idx, float lim) -> V3 {
    const V3 da = cand - p_anchor[idx];
    const float l = len3(da);
    return (l > lim) ? (p_anchor[idx] + da * (lim / l)) : cand;
  };

  split_recompute_normals(mesh, sw_p, sw_n, n_init);

      // Stage 3: Anti-Retraction Shell Seating (Bridge-Preserving!) + Smooth Hem Curve Fairing (`comp[0]`)!
  for (int sit = 0; sit < 4; ++sit) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!part.vert_is_shell[i] || is_ant_tuck_v[i] || is_ant_crease_v[i]) continue;
        V3 bq{}, bn{}; float bd = 0.0f;
        if (!query_skin(sw_p[i], sw_n[i], n_init[i], (sit < 2) ? 2 : 1, max_lift, bq, bn, bd)) continue;
        const float bh = dot3(sw_p[i] - bq, bn);
        const float lim = (is_boundary[i] && is_wedged_v[i]) ? (0.008f * h_scale) : max_anchor;
        const V3 tgt = clamp_anchor(bq + bn * seat_h, i, lim);
        const float in_keep = is_seam_v[i] ? 0.0f : (1.0f - bridge_w[i]);
        const float w = (bh < seat_h) ? deep_seat_w
                                      : ((sit == 3 ? 0.90f : 0.78f) * deep_seat_w * in_keep);
        if (w > 1e-4f) sw_p[i] = sw_p[i] * (1.0f - w) + tgt * w;
      }
    }, 64u);

    const int nfp = (sit == 3) ? 10 : 4;
    for (int fp = 0; fp < nfp; ++fp) {
      auto nxt = sw_p;
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i] || sw_adj[i].empty()) continue;
        if (is_boundary[i]) {
          if (bnd_adj[i].size() == 2u) {
            const V3 p0 = sw_p[bnd_adj[i][0]], p1 = sw_p[bnd_adj[i][1]];
            const float d0 = std::max(1e-4f * h_scale, len3(sw_p[i] - p0));
            const float d1 = std::max(1e-4f * h_scale, len3(p1 - sw_p[i]));
            const V3 bavg = ((p0 * d1 + p1 * d0) * (1.0f / (d0 + d1))) * 0.55f + (p0 + p1) * 0.225f;
            V3 cand = sw_p[i] * 0.48f + bavg * 0.52f;
            const V3 da = p_anchor[i] - cand;
            const V3 da_tan = da - sw_n[i] * dot3(da, sw_n[i]);
            const float anchor_k = (is_seam_v[i] || is_ant_tuck_v[i]) ? 0.70f : (is_wedged_v[i] ? 0.52f : 0.14f);
            nxt[i] = cand + ((is_seam_v[i] || is_ant_tuck_v[i]) ? (da * anchor_k) : (da_tan * anchor_k));
          }
        } else {
          V3 avg{}; int ac = 0;
          for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { avg = avg + sw_p[nb]; ++ac; }
          if (ac >= 3) {
            avg = avg * (1.0f / static_cast<float>(ac));
            const float wl = (len3(sw_p[i] - avg) > 0.0032f * h_scale)
                                 ? 0.68f
                                 : ((bridge_w[i] > 0.25f || near_bnd_1[i]) ? (0.48f * deep_seat_w)
                                                                           : (0.36f * deep_seat_w));
            nxt[i] = sw_p[i] * (1.0f - wl) + avg * wl;
          }
        }
      }
      sw_p.swap(nxt);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (!part.vert_is_shell[i] || is_ant_tuck_v[i] || is_ant_crease_v[i]) continue;
          const float lim = (is_boundary[i] && is_wedged_v[i]) ? (0.008f * h_scale) : max_anchor;
          V3 bq{}, bn{}; float bd = 0.0f;
          if (query_skin(sw_p[i], sw_n[i], n_init[i], 0, 0.042f * h_scale, bq, bn, bd)) {
            const float bh = dot3(sw_p[i] - bq, bn);
            const float in_keep = is_seam_v[i] ? 0.0f : (1.0f - bridge_w[i]);
            if (bh < seat_h) sw_p[i] = clamp_anchor(bq + bn * seat_h, i, lim);
            else if (in_keep > 0.05f && bd > seat_h + 0.0014f * h_scale)
              sw_p[i] = clamp_anchor(sw_p[i] * (1.0f - 0.68f * in_keep) + (bq + bn * seat_h) * (0.68f * in_keep), i, lim);
          }
          if (!is_ant_crease_v[i]) {
            (void)push_out_all_skin(sw_p[i], sw_n[i], n_init[i], seat_h, 0.92f, 0.016f * h_scale, is_boundary[i] != 0u);
          }
        }
      }, 64u);
    }
  }
  split_recompute_normals(mesh, sw_p, sw_n, n_init);

  // Stage 4: Live-Tracked Gusset + Tight-Dihedral (< 35 deg) & Zero-Inversion Shell/Gusset Polish!
  for (const auto& ff : flex_frames) {
    constexpr int kNB = 24;
    const float s_lo = ff.s_exit - 0.012f * h_scale, s_hi = ff.s_pk + 0.004f * h_scale;
    const float inv_span = 1.0f / std::max(1e-5f, s_hi - s_lo);
    std::array<float, kNB> zb_live{};
    std::array<uint8_t, kNB> ok_lv{};
    zb_live.fill(1e9f); ok_lv.fill(0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || is_ant_tuck_v[i]) continue;
      const V3 r = sw_p[i] - ff.pel_c;
      const float sv = dot3(r, ff.leg_up), xl = dot3(r, ff.side_ax), zb = dot3(r, ff.back_ax);
      if (sv < s_lo || sv > s_hi || zb < 0.030f * h_scale) continue;
      const float u = clamp01((ff.s_pk - sv) / std::max(1e-5f, ff.s_pk - ff.s_exit));
      const float xs = ff.xl_apex * (1.0f - u) + ff.xl_exit * u;
      if (std::fabs(xl - xs) <= 0.016f * h_scale) {
        const int bi = std::clamp(static_cast<int>((sv - s_lo) * inv_span * kNB), 0, kNB - 1);
        zb_live[bi] = std::min(zb_live[bi], zb);
        ok_lv[bi] = 1u;
      }
    }
    for (int bi = 0; bi < kNB; ++bi) {
      if (!ok_lv[bi]) zb_live[bi] = ff.zb_bridge[bi] - 0.002f * h_scale;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_gusset[i]) continue;
      const V3 r = p_init[i] - ff.pel_c;
      const float xl = dot3(r, ff.side_ax), sv = dot3(r, ff.leg_up);
      const float sv_c = std::clamp(sv, ff.s_exit + 0.010f * h_scale, ff.s_pk - 0.012f * h_scale);
      const float u = clamp01((ff.s_pk - sv_c) / std::max(1e-5f, ff.s_pk - ff.s_exit));
      const float xs = ff.xl_apex * (1.0f - u) + ff.xl_exit * u;
      const float xl_new = xs + std::clamp(xl * 0.72f, -0.009f * h_scale, 0.009f * h_scale);
      const float fb = std::clamp((sv_c - s_lo) * inv_span * 24.0f - 0.5f, 0.0f, 23.0f);
      const int b0 = static_cast<int>(std::floor(fb)), b1 = std::min(23, b0 + 1);
      const float zl = zb_live[b0] * (1.0f - (fb - b0)) + zb_live[b1] * (fb - b0);
      sw_p[i] = ff.pel_c + ff.leg_up * sv_c + ff.side_ax * xl_new + ff.back_ax * (zl - 0.0022f * h_scale);
    }
  }
  for (int gp_g = 0; gp_g < 16; ++gp_g) {
    auto nxt = sw_p;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_gusset[i] || sw_adj[i].empty()) continue;
      V3 avg{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) if (is_gusset[nb]) { avg = avg + sw_p[nb]; ++ac; }
      if (ac >= 2) nxt[i] = sw_p[i] * 0.45f + avg * (0.55f / static_cast<float>(ac));
    }
    sw_p.swap(nxt);
  }

  split_recompute_normals(mesh, sw_p, sw_n, n_init);
  std::vector<std::array<uint32_t, 3>> sw_tris;
  sw_tris.reserve(nt);
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> sw_emap;
  sw_emap.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!((part.vert_is_shell[a] && part.vert_is_shell[b] && part.vert_is_shell[c]) ||
          (is_swim_trim[a] && is_swim_trim[b] && is_swim_trim[c]) ||
          (is_gusset[a] && is_gusset[b] && is_gusset[c]))) continue;
    const uint32_t ti = static_cast<uint32_t>(sw_tris.size());
    sw_tris.push_back({a, b, c});
    const uint32_t tv[3] = {a, b, c};
    for (int e = 0; e < 3; ++e) {
      const uint64_t ek = edge_key(tv[e], tv[(e + 1) % 3]);
      auto it = sw_emap.find(ek);
      if (it == sw_emap.end()) sw_emap.emplace(ek, std::pair{ti, 0xFFFFFFFFu});
      else if (it->second.second == 0xFFFFFFFFu) it->second.second = ti;
    }
  }

  std::vector<uint8_t> in_tight_zone(nv, 0u);
  std::vector<uint8_t> in_pelvis_dome(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] && !is_gusset[i]) continue;
    for (const auto& ff : flex_frames) {
      const float sv = dot3(sw_p[i] - ff.pel_c, ff.leg_up);
      if (sv >= ff.s_exit - 0.085f * h_scale && sv <= ff.s_pk + 0.068f * h_scale) in_tight_zone[i] = 1u;
      if (sv >= ff.s_exit - 0.010f * h_scale && sv <= ff.s_pk + 0.068f * h_scale) in_pelvis_dome[i] = 1u;
    }
    if (sw_p[i].y >= 0.50f * h_scale && sw_p[i].y <= 0.78f * h_scale && std::fabs(sw_p[i].x) >= 0.075f * h_scale) {
      in_tight_zone[i] = 1u;
    }
  }

  std::vector<V3> st_n(sw_tris.size()), st_nb(sw_tris.size());
  std::vector<uint8_t> st_cnt(sw_tris.size()), bad_v(nv), sev_v(nv), inv_v(nv);
  auto unflip_inverted_tris = [&](bool trim_only) {
    for (int pass = 0; pass < 6; ++pass) {
      std::fill(st_nb.begin(), st_nb.end(), V3{0.0f, 0.0f, 0.0f});
      std::fill(st_cnt.begin(), st_cnt.end(), 0u);
      for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
        const auto& tr = sw_tris[ti];
        if (trim_only ? !is_swim_trim[tr[0]] : is_swim_trim[tr[0]]) continue;
        st_n[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
      }
      for (const auto& [ek, pr] : sw_emap) {
        if (pr.second == 0xFFFFFFFFu) continue;
        const uint32_t u = static_cast<uint32_t>(ek >> 32);
        if (trim_only ? !is_swim_trim[u] : is_swim_trim[u]) continue;
        st_nb[pr.first] = st_nb[pr.first] + st_n[pr.second]; ++st_cnt[pr.first];
        st_nb[pr.second] = st_nb[pr.second] + st_n[pr.first]; ++st_cnt[pr.second];
      }
      bool any_flipped = false;
      for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
        const auto& tr = sw_tris[ti];
        if ((trim_only ? !is_swim_trim[tr[0]] : is_swim_trim[tr[0]]) || st_cnt[ti] < 1u) continue;
        const V3 n_ref = norm3(st_nb[ti]);
        if (dot3(st_n[ti], n_ref) >= 0.05f) continue;
        int pick = 0; float best_elen = -1.0f;
        for (int k = 0; k < 3; ++k) {
          const float el = len3(sw_p[tr[(k + 2) % 3]] - sw_p[tr[(k + 1) % 3]]);
          if (el > best_elen) { best_elen = el; pick = k; }
        }
        const uint32_t va = tr[(pick + 1) % 3], vb = tr[(pick + 2) % 3], vc = tr[pick];
        if (best_elen < 1e-6f) continue;
        const V3 e = norm3(sw_p[vb] - sw_p[va]);
        const V3 pos_dir = norm3(cross3(n_ref, e));
        const V3 mid = (sw_p[va] + sw_p[vb]) * 0.5f;
        const V3 proj = sw_p[va] + e * std::clamp(dot3(sw_p[vc] - sw_p[va], e), 0.15f * best_elen, 0.85f * best_elen);
        sw_p[vc] = proj * 0.70f + mid * 0.30f + pos_dir * (0.0012f * h_scale);
        any_flipped = true;
      }
      if (!any_flipped) break;
    }
  };

  for (int gp = 0; gp < 152; ++gp) {
    std::fill(st_nb.begin(), st_nb.end(), V3{0.0f, 0.0f, 0.0f});
    std::fill(st_cnt.begin(), st_cnt.end(), 0u);
    std::fill(bad_v.begin(), bad_v.end(), 0u);
    std::fill(sev_v.begin(), sev_v.end(), 0u);
    std::fill(inv_v.begin(), inv_v.end(), 0u);
    for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
      const auto& tr = sw_tris[ti];
      if (is_swim_trim[tr[0]]) continue;
      st_n[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
    }
    const bool final_inv_only = (gp >= 112);
    for (const auto& [ek, pr] : sw_emap) {
      if (pr.second == 0xFFFFFFFFu) continue;
      const uint32_t u = static_cast<uint32_t>(ek >> 32), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
      if (is_swim_trim[u]) continue;
      st_nb[pr.first] = st_nb[pr.first] + st_n[pr.second]; ++st_cnt[pr.first];
      st_nb[pr.second] = st_nb[pr.second] + st_n[pr.first]; ++st_cnt[pr.second];
      const float d = dot3(st_n[pr.first], st_n[pr.second]);
      const float cos_lim = final_inv_only ? 0.150f : ((in_tight_zone[u] || in_tight_zone[v]) ? 0.875f : 0.720f);
      if (d < cos_lim) {
        for (uint32_t wv : sw_tris[pr.first]) bad_v[wv] = 2u;
        for (uint32_t wv : sw_tris[pr.second]) bad_v[wv] = 2u;
        if (d < 0.800f) {
          for (uint32_t wv : sw_tris[pr.first]) sev_v[wv] = 1u;
          for (uint32_t wv : sw_tris[pr.second]) sev_v[wv] = 1u;
        }
        if (d < 0.200f) {
          for (uint32_t wv : sw_tris[pr.first]) inv_v[wv] = 1u;
          for (uint32_t wv : sw_tris[pr.second]) inv_v[wv] = 1u;
        }
      }
    }
    for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
      if (is_swim_trim[sw_tris[ti][0]]) continue;
      if (st_cnt[ti] >= 2u && dot3(st_n[ti], norm3(st_nb[ti])) < (final_inv_only ? 0.10f : 0.50f)) {
        bad_v[sw_tris[ti][0]] = bad_v[sw_tris[ti][1]] = bad_v[sw_tris[ti][2]] = 2u;
        sev_v[sw_tris[ti][0]] = sev_v[sw_tris[ti][1]] = sev_v[sw_tris[ti][2]] = 1u;
        inv_v[sw_tris[ti][0]] = inv_v[sw_tris[ti][1]] = inv_v[sw_tris[ti][2]] = 1u;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if ((!part.vert_is_shell[i] && !is_gusset[i]) || sw_adj[i].empty()) continue;
      if (final_inv_only && is_boundary[i]) continue;
      V3 avg{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) {
        if (part.vert_is_shell[nb] == part.vert_is_shell[i] && is_gusset[nb] == is_gusset[i]) {
          avg = avg + sw_p[nb]; ++ac;
        }
      }
      const float sp_thr = final_inv_only ? (0.0040f * h_scale) : (0.0034f * h_scale);
      if (ac >= 2 && len3(sw_p[i] - avg * (1.0f / static_cast<float>(ac))) > sp_thr) {
        bad_v[i] = 2u;
        if (!is_boundary[i]) sev_v[i] = 1u;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (bad_v[i] != 2u || is_swim_trim[i]) continue;
      for (uint32_t nb : sw_adj[i]) {
        if (bad_v[nb] == 0u && part.vert_is_shell[nb] == part.vert_is_shell[i] && is_gusset[nb] == is_gusset[i]) bad_v[nb] = 1u;
      }
    }

    auto nxt = sw_p;
    bool any_bad = false;
    for (size_t i = 0u; i < nv; ++i) {
      if (bad_v[i] == 0u || (!part.vert_is_shell[i] && !is_gusset[i]) || sw_adj[i].empty()) continue;
      V3 avg{}; int ac = 0;
      const bool unfold_pinched_bnd =
          part.vert_is_shell[i] && is_boundary[i] && (is_seam_v[i] ? (inv_v[i] != 0u) : (sev_v[i] != 0u));
      if (part.vert_is_shell[i] && is_boundary[i] && bnd_adj[i].size() == 2u && !unfold_pinched_bnd) {
        avg = sw_p[bnd_adj[i][0]] + sw_p[bnd_adj[i][1]]; ac = 2;
      } else {
        for (uint32_t nb : sw_adj[i]) {
          if (part.vert_is_shell[nb] == part.vert_is_shell[i] && is_gusset[nb] == is_gusset[i]) {
            avg = avg + sw_p[nb]; ++ac;
          }
        }
      }
      if (ac < 2) continue;
      const bool on_edge = (part.vert_is_shell[i] && is_boundary[i]);
      const float lam = final_inv_only ? ((bad_v[i] == 2u) ? 0.46f : 0.22f)
                                       : (on_edge ? ((bad_v[i] == 2u) ? 0.56f : 0.24f)
                                                  : ((bad_v[i] == 2u) ? 0.72f : 0.32f));
      V3 step = (avg * (1.0f / static_cast<float>(ac)) - sw_p[i]) * lam;
      if (gp >= 18 && !sev_v[i] && part.vert_is_shell[i] && !is_ant_crease_v[i] && !is_ant_tuck_v[i]) {
        const float dn = dot3(step, sw_n[i]);
        if (dn < 0.0f) step = step - sw_n[i] * (dn * ((bad_v[i] == 1u || in_pelvis_dome[i]) ? 0.99f : 0.80f));
      }
      nxt[i] = sw_p[i] + step;
      any_bad = true;
    }
    sw_p.swap(nxt);
    if (!any_bad && gp >= 28) break;

    if (gp == 12 || gp == 28 || gp == 48 || gp == 72 || gp == 96) split_recompute_normals(mesh, sw_p, sw_n, n_init);
    if (gp < 112) {
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (!part.vert_is_shell[i] || is_ant_tuck_v[i] || is_ant_crease_v[i]) continue;
          if (gp >= 14 && !in_pelvis_dome[i]) continue;
          const float req = seat_h * (gp < 72 ? 1.28f : 1.18f);
          if (in_pelvis_dome[i]) {
            uint8_t skip_reg = 0u;
            V3 nh_d = sw_n[i];
            const V3* strip_ax = nullptr;
            float strip_w = 0.0f;
            for (const auto& ff : flex_frames) {
              const float xl = dot3(sw_p[i] - ff.pel_c, ff.side_ax);
              if (xl > -0.014f * h_scale) {
                if (xl > -0.002f * h_scale) skip_reg = (ff.j_flex == 14u) ? 4u : 3u;
                const V3 dc = ff.pel_c + ff.leg_up * (ff.s_pk - 0.075f * h_scale) + ff.side_ax * (0.042f * h_scale) -
                              ff.back_ax * (0.015f * h_scale);
                nh_d = norm3((sw_p[i] - dc) * 0.45f + sw_n[i] * 0.55f);
                strip_ax = &ff.side_ax;
                strip_w = bridge_w[i];
              }
            }
            (void)push_out_pseudonormal_3x3(sw_p[i], nh_d, req, (gp < 72) ? 0.85f : 0.78f, skip_reg, 0.06f, strip_ax, strip_w);
          }
          if (gp < 36) {
            if (!is_seam_v[i]) {
              V3 bq{}, bn{}; float bd = 0.0f;
              if (query_skin(sw_p[i], sw_n[i], n_init[i], (gp < 14) ? 1 : 0, 0.042f * h_scale, bq, bn, bd)) {
                const float bh = dot3(sw_p[i] - bq, bn);
                const float in_keep = (gp < 14) ? (1.0f - bridge_w[i]) : 0.0f;
                V3 step{0.0f, 0.0f, 0.0f};
                if (bh < req) step = (bq + bn * req - sw_p[i]) * (gp < 16 ? 0.85f : 0.68f);
                else if (in_keep > 0.05f && bd > req + 0.0020f * h_scale)
                  step = (bq + bn * req - sw_p[i]) * (0.50f * in_keep);
                const float sl = len3(step), sl_cap = (gp < 16) ? (0.0045f * h_scale) : (0.0028f * h_scale);
                if (sl > sl_cap) step = step * (sl_cap / sl);
                sw_p[i] = sw_p[i] + step;
              }
            }
            (void)push_out_all_skin(sw_p[i], sw_n[i], n_init[i], req, (gp < 16) ? 0.85f : 0.62f,
                                    (gp < 16) ? (0.0065f * h_scale) : (0.0026f * h_scale), false);
          }
        }
      }, 64u);
    }
  }
  unflip_inverted_tris(false);

  // Stage 4.5: Geodesic B-Spline Leg-Hem Curvature Regularization (smooths visible split-pose leg hems while keeping
  // sealed crotch seam `is_seam_v` and anterior tuck `is_ant_tuck_v` 100% locked -> zero hero15_back regression!)
  {
    auto bnd_other = [&](uint32_t cur, uint32_t prev) -> int32_t {
      if (bnd_adj[cur].size() != 2u) return -1;
      return (bnd_adj[cur][0] == prev) ? int32_t(bnd_adj[cur][1])
                                       : ((bnd_adj[cur][1] == prev) ? int32_t(bnd_adj[cur][0]) : -1);
    };
    std::vector<uint8_t> reg_bnd(nv, 0u), reg_r1(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (part.vert_is_shell[i] && is_boundary[i] && bnd_adj[i].size() == 2u &&
          !is_seam_v[i] && !is_ant_tuck_v[i] && !is_ant_crease_v[i]) reg_bnd[i] = 1u;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || is_boundary[i] || is_seam_v[i] || is_ant_tuck_v[i] || is_ant_crease_v[i]) continue;
      for (uint32_t nb : sw_adj[i]) if (reg_bnd[nb]) { reg_r1[i] = 1u; break; }
    }
    for (int hp = 0; hp < 10; ++hp) {
      auto nxt = sw_p;
      for (size_t i = 0u; i < nv; ++i) {
        if (!reg_bnd[i]) continue;
        const uint32_t u = bnd_adj[i][0], v = bnd_adj[i][1];
        const V3 &p0 = sw_p[i], &pu = sw_p[u], &pv = sw_p[v];
        const float d0 = len3(p0 - pu), d1 = len3(pv - p0);
        const int32_t uu = reg_bnd[u] ? bnd_other(u, uint32_t(i)) : -1;
        const int32_t vv = reg_bnd[v] ? bnd_other(v, uint32_t(i)) : -1;
        const V3 tgt = (uu >= 0 && vv >= 0)
                           ? ((sw_p[size_t(uu)] + pu * 4.0f + p0 * 6.0f + pv * 4.0f + sw_p[size_t(vv)]) * (1.0f / 16.0f))
                           : ((pu + pv) * 0.5f);
        V3 step = (tgt - p0) * 0.46f + norm3(pv - pu) * (0.10f * (d1 - d0));
        if (const float dn = dot3(step, sw_n[i]); dn < 0.0f) step = step - sw_n[i] * (dn * 0.85f);
        if (const float sl = len3(step), cap = 0.0012f * h_scale; sl > cap) step = step * (cap / sl);
        nxt[i] = p0 + step;
        (void)push_out_all_skin(nxt[i], sw_n[i], n_init[i], seat_h * 1.15f, 0.80f, 0.0024f * h_scale, false);
      }
      if ((hp % 3) == 2) {
        for (size_t i = 0u; i < nv; ++i) {
          if (!reg_r1[i] || sw_adj[i].empty()) continue;
          V3 av{}; int ac = 0;
          for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { av = av + nxt[nb]; ++ac; }
          if (ac < 2) continue;
          V3 step = (av * (1.0f / static_cast<float>(ac)) - sw_p[i]) * 0.30f;
          if (const float dn = dot3(step, sw_n[i]); dn < 0.0f) step = step - sw_n[i] * (dn * 0.88f);
          nxt[i] = sw_p[i] + step;
          (void)push_out_all_skin(nxt[i], sw_n[i], n_init[i], seat_h * 1.15f, 0.78f, 0.0024f * h_scale, false);
        }
      }
      sw_p.swap(nxt);
    }
    unflip_inverted_tris(false);
  }
  polish_vertical_split_swimsuit_hem(mesh, part, collider, bnd_adj, sw_adj, is_boundary, is_seam_v,
                                     is_ant_tuck_v, n_init, sw_p, sw_n, deep_seat_w, h_scale);

  // Stage 5: Rigid-Frame 7-Station Shingled Binding Transfer onto FINAL Shell (0.0 mm Sliver, 0.0 mm Notch, Zero Cuff Flattening!)
  split_recompute_normals(mesh, sw_p, sw_n, n_init);
  for (int np = 0; np < 2; ++np) {
    auto nxt_n = sw_n;
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || sw_adj[i].empty()) continue;
      V3 s = sw_n[i] * 2.0f;
      for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) s = s + sw_n[nb];
      nxt_n[i] = norm3(s);
    }
    sw_n.swap(nxt_n);
  }
  std::vector<V3> bnd_inward(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] || !is_boundary[i]) continue;
    V3 acc{}; int cnt = 0;
    for (uint32_t nb : sw_adj[i]) {
      if (part.vert_is_shell[nb] && !is_boundary[nb]) { acc = acc + (sw_p[nb] - sw_p[i]); ++cnt; }
    }
    if (cnt > 0 && len2_3(acc) > 1e-10f) bnd_inward[i] = norm3(acc - sw_n[i] * dot3(acc, sw_n[i]));
  }
  for (int ip = 0; ip < 8; ++ip) {
    auto ni = bnd_inward;
    for (size_t i = 0u; i < nv; ++i) {
      if (!part.vert_is_shell[i] || !is_boundary[i] || is_seam_v[i] || bnd_adj[i].size() != 2u) continue;
      V3 acc = bnd_inward[i] * 2.0f + bnd_inward[bnd_adj[i][0]] + bnd_inward[bnd_adj[i][1]];
      acc = acc - sw_n[i] * dot3(acc, sw_n[i]);
      if (len2_3(acc) > 1e-10f) ni[i] = norm3(acc);
    }
    bnd_inward.swap(ni);
  }
  auto rot_a2b = [](const V3& a, const V3& b, const V3& v) noexcept -> V3 {
    const float c = dot3(a, b);
    if (c > 0.9999f) return v;
    if (c < -0.9999f) return v * -1.0f;
    const V3 k = cross3(a, b);
    return v + cross3(k, v) + cross3(k, cross3(k, v)) * (1.0f / (1.0f + c));
  };

  std::vector<uint32_t> trim_parent(nv, 0xFFFFFFFFu);
  std::vector<uint8_t> is_inner_shingle(nv, 0u);
  std::vector<float> trim_tuck_w(nv, 0.0f);
  std::vector<uint8_t> trim_is_hip_band(nv, 0u);
  std::vector<uint8_t> trim_in_ant_crease(nv, 0u);
  std::vector<V3> p_trim_rig = sw_p;
  for (const auto& tb : trim_binds) {
    const uint32_t vi = tb.vert_idx, si = tb.shell_idx;
    if (vi >= nv || si >= nv) continue;
    trim_parent[vi] = si;
    if (!is_swim_trim[vi]) continue;
    if (dot3(n_init[vi], n_init[si]) < -0.15f) is_inner_shingle[vi] = 1u;
    const V3 rel_r = rot_a2b(n_init[si], sw_n[si], p_init[vi] - p_init[si]);
    p_trim_rig[vi] = sw_p[si] + rel_r;
    sw_p[vi] = p_trim_rig[vi];
    // Tag ALL pelvic/thigh leg-opening trim (both standing & 155..175 deg raised leg!) as hip-band cuff.
    if (is_boundary[si] && has_j) {
      const uint8_t j0 = mesh.vertex_joint_id[si], j1 = has_jb ? mesh.vertex_joint_id_b[si] : j0;
      if (j0 == 0u || j0 == 14u || j0 == 15u || j1 == 0u || j1 == 14u || j1 == 15u) trim_is_hip_band[vi] = 1u;
    }
  }
  for (const auto& ff : flex_frames) {
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i]) continue;
      const V3 r = sw_p[i] - ff.pel_c;
      const float sv = dot3(r, ff.leg_up), xl = dot3(r, ff.side_ax), zb = dot3(r, ff.back_ax);
      if (sv >= ff.s_exit - 0.085f * h_scale && sv <= ff.s_pk + 0.045f * h_scale) trim_is_hip_band[i] = 1u;
      const float u = clamp01((ff.s_pk - sv) / std::max(1e-5f, ff.s_pk - ff.s_exit));
      const float xs = ff.xl_apex * (1.0f - u) + ff.xl_exit * u;
      const float ws = smoothstep01(ff.s_exit - 0.006f * h_scale, ff.s_exit + 0.010f * h_scale, sv) *
                       (1.0f - smoothstep01(ff.s_pk + 0.010f * h_scale, ff.s_pk + 0.026f * h_scale, sv));
      const float wx = smoothstep01(xs - 0.022f * h_scale, xs - 0.007f * h_scale, xl) *
                       (1.0f - smoothstep01(xs + 0.008f * h_scale, xs + 0.022f * h_scale, xl));
      const float wz = smoothstep01(0.028f * h_scale, 0.056f * h_scale, zb);
      trim_tuck_w[i] = std::max(trim_tuck_w[i], ws * wx * wz * ff.flex_w);
      if (sv < ff.s_exit + 0.008f * h_scale && xl > 0.010f * h_scale && zb < 0.060f * h_scale) trim_in_ant_crease[i] = 1u;
    }
  }
  for (int ts = 0; ts < 3; ++ts) {
    auto nxt_tw = trim_tuck_w;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || sw_adj[i].empty()) continue;
      float s = trim_tuck_w[i] * 2.0f; int c = 2;
      for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb]) { s += trim_tuck_w[nb]; ++c; }
      nxt_tw[i] = s / static_cast<float>(c);
    }
    trim_tuck_w.swap(nxt_tw);
  }
  // Seal leg-opening 7-station cuff rigidly over final shell boundary (>= 2.8 mm overlap, ZERO sliver, ZERO notch!)
  for (size_t i = 0u; i < nv; ++i) {
    if (!is_swim_trim[i]) continue;
    const uint32_t si = trim_parent[i];
    if (si >= nv) continue;
    const V3 sn = sw_n[si], inw = bnd_inward[si];
    const float tw = trim_tuck_w[i];
    V3 rel_r = p_trim_rig[i] - sw_p[si];
    if (trim_is_hip_band[i] && is_boundary[si]) {
      // Clamp any LBS/pose-deform detachment past the designed 7-station cuff radius while keeping 3D roll intact!
      const float rlen = len3(rel_r);
      const float r_cap = is_inner_shingle[i] ? (0.0028f * h_scale) : (0.0035f * h_scale);
      if (rlen > r_cap) rel_r = rel_r * (r_cap / rlen);
      if (len2_3(inw) > 0.25f) {
        const float out_p = -dot3(rel_r, inw);
        const float out_lim = is_inner_shingle[i] ? (-0.0005f * h_scale) : (0.0010f * h_scale);
        if (out_p > out_lim) rel_r = rel_r + inw * (out_p - out_lim);
        if (is_inner_shingle[i]) rel_r = rel_r + inw * (0.0009f * h_scale) - sn * (0.00030f * h_scale);
        else rel_r = rel_r + inw * (0.0010f * h_scale) + sn * (0.00022f * h_scale * (1.0f - tw));
      }
    }
    V3 pt = sw_p[si] + rel_r;
    if (tw > 0.01f) {
      // Always recess closed vertical hairpin strictly into the body (`-back_ax`), NEVER outward toward back camera!
      V3 tuck_dir = sn * -1.0f;
      for (const auto& ff : flex_frames) { tuck_dir = ff.back_ax * -1.0f; break; }
      pt = pt + tuck_dir * (0.0028f * h_scale * tw);
    }
    p_trim_rig[i] = pt;
    sw_p[i] = pt;
  }
  // 4 gentle rigid-tethered smoothing passes + targeted inversion-only polish (`> 81 deg` folds only, preserving 3D rolled cuff!)
  for (int tp = 0; tp < 4; ++tp) {
    auto nxt = sw_p;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || sw_adj[i].empty()) continue;
      V3 avg{}; int ac = 0;
      if (is_trim_bnd[i] && trim_bnd_adj[i].size() == 2u) {
        avg = sw_p[trim_bnd_adj[i][0]] + sw_p[trim_bnd_adj[i][1]]; ac = 2;
      } else {
        for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb] && is_inner_shingle[nb] == is_inner_shingle[i]) {
          avg = avg + sw_p[nb]; ++ac;
        }
      }
      if (ac >= 2) nxt[i] = (sw_p[i] * 0.65f + avg * (0.35f / static_cast<float>(ac))) * 0.40f + p_trim_rig[i] * 0.60f;
    }
    sw_p.swap(nxt);
  }
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (!is_swim_trim[i] || is_inner_shingle[i] || !trim_is_hip_band[i] || trim_in_ant_crease[i] || trim_tuck_w[i] > 0.20f) continue;
      (void)push_out_all_skin(sw_p[i], sw_n[trim_parent[i]], n_init[trim_parent[i]], trim_h, 0.55f, 0.0012f * h_scale, false);
    }
  }, 64u);
  for (int tp_f = 0; tp_f < 40; ++tp_f) {
    std::fill(st_nb.begin(), st_nb.end(), V3{0.0f, 0.0f, 0.0f});
    std::fill(st_cnt.begin(), st_cnt.end(), 0u);
    std::fill(bad_v.begin(), bad_v.end(), 0u);
    for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
      const auto& tr = sw_tris[ti];
      if (!is_swim_trim[tr[0]]) continue;
      st_n[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
    }
    for (const auto& [ek, pr] : sw_emap) {
      if (pr.second == 0xFFFFFFFFu) continue;
      const uint32_t u = static_cast<uint32_t>(ek >> 32), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
      if (!is_swim_trim[u] || !is_swim_trim[v]) continue;
      st_nb[pr.first] = st_nb[pr.first] + st_n[pr.second]; ++st_cnt[pr.first];
      st_nb[pr.second] = st_nb[pr.second] + st_n[pr.first]; ++st_cnt[pr.second];
      if (dot3(st_n[pr.first], st_n[pr.second]) < 0.62f) {
        for (uint32_t wv : sw_tris[pr.first]) bad_v[wv] = 2u;
        for (uint32_t wv : sw_tris[pr.second]) bad_v[wv] = 2u;
      }
    }
    for (size_t ti = 0u; ti < sw_tris.size(); ++ti) {
      if (is_swim_trim[sw_tris[ti][0]] && st_cnt[ti] >= 2u && dot3(st_n[ti], norm3(st_nb[ti])) < 0.30f) {
        bad_v[sw_tris[ti][0]] = bad_v[sw_tris[ti][1]] = bad_v[sw_tris[ti][2]] = 2u;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || bad_v[i] != 0u || sw_adj[i].empty()) continue;
      V3 avg{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb]) { avg = avg + sw_p[nb]; ++ac; }
      if (ac >= 2 && len3(sw_p[i] - avg * (1.0f / static_cast<float>(ac))) > 0.0048f * h_scale) bad_v[i] = 2u;
    }
    auto nxt_t = sw_p;
    bool any_tb = false;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || bad_v[i] == 0u || sw_adj[i].empty()) continue;
      V3 avg{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb]) { avg = avg + sw_p[nb]; ++ac; }
      if (ac >= 2) { nxt_t[i] = sw_p[i] + (avg * (1.0f / static_cast<float>(ac)) - sw_p[i]) * 0.45f; any_tb = true; }
    }
    sw_p.swap(nxt_t);
    if (!any_tb) break;
  }
  unflip_inverted_tris(true);
  polish_vertical_split_swimsuit_trim(mesh, collider, is_swim_trim, is_inner_shingle, trim_is_hip_band,
                                      trim_parent, trim_tuck_w, sw_adj, sw_p, sw_n, n_init, h_scale);

  // Final recompute + 2 topological normal smoothing passes + cross-seam spatial C1 normal harmony!
  split_recompute_normals(mesh, sw_p, sw_n, n_init);
  for (int np = 0; np < 2; ++np) {
    auto nxt_n = sw_n;
    for (size_t i = 0u; i < nv; ++i) {
      if (sw_adj[i].empty()) continue;
      V3 s = sw_n[i] * 2.0f;
      for (uint32_t nb : sw_adj[i]) s = s + sw_n[nb];
      nxt_n[i] = norm3(s);
    }
    sw_n.swap(nxt_n);
  }

  // Spatial cross-seam normal blending across the flush pubis-crest join (makes seam C1 invisible!).
  std::vector<uint32_t> seam_zone;
  seam_zone.reserve(960u);
  for (size_t i = 0u; i < nv; ++i) {
    if (part.vert_is_shell[i] && !is_ant_tuck_v[i] && (is_seam_v[i] || bridge_w[i] > 0.10f)) {
      seam_zone.push_back(static_cast<uint32_t>(i));
    }
  }
  if (seam_zone.size() >= 8u) {
    const float r_blend = 0.018f * h_scale, r2_blend = r_blend * r_blend;
    for (int sp = 0; sp < 5; ++sp) {
      std::vector<V3> blended(seam_zone.size());
      for (size_t a = 0u; a < seam_zone.size(); ++a) {
        const uint32_t vi = seam_zone[a];
        V3 acc = sw_n[vi] * 1.2f;
        for (size_t b = 0u; b < seam_zone.size(); ++b) {
          const uint32_t vj = seam_zone[b];
          const float d2 = len2_3(sw_p[vj] - sw_p[vi]);
          if (d2 >= r2_blend || dot3(sw_n[vi], sw_n[vj]) < 0.30f) continue;
          const float w = 1.0f - std::sqrt(d2) / r_blend;
          acc = acc + sw_n[vj] * w;
        }
        blended[a] = norm3(acc);
      }
      for (size_t a = 0u; a < seam_zone.size(); ++a) sw_n[seam_zone[a]] = blended[a];
    }
  }

  // Harmonize pre-baked standing intergluteal & inguinal crease vertex AO across stretched crotch/leg-hem arcs.
  if (mesh.vertex_ao.size() == nv) {
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_active[i]) continue;
      float ao_lift_w = bridge_w[i];
      if (is_seam_v[i] || is_gusset[i]) ao_lift_w = std::max(ao_lift_w, deep_seat_w);
      if (is_swim_trim[i] && trim_tuck_w[i] > 0.05f) ao_lift_w = std::max(ao_lift_w, trim_tuck_w[i]);
      if ((is_boundary[i] && near_bnd_1[i]) || (is_swim_trim[i] && trim_is_hip_band[i]))
        ao_lift_w = std::max(ao_lift_w, 0.72f * deep_seat_w);
      if (ao_lift_w > 0.02f && mesh.vertex_ao[i] < 238u) {
        const float cur = static_cast<float>(mesh.vertex_ao[i]);
        const float tgt = cur * (1.0f - ao_lift_w) + 238.0f * ao_lift_w;
        mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(tgt), 96L, 250L));
      }
    }
  }
}

}  // namespace bs::anatomy::cloth_xpbd_detail
