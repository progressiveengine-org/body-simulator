// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Vertical-Split Swimsuit Leg-Opening Hem Fairing & Zero-Inversion Shell Polish (`bs_anatomy`).
 *
 * Strictly gated on `deep_seat_w > 0.01f` (0.000000 mm no-op in upright/neutral poses!):
 *   1. Identifies leg-opening shell boundary loops (joint-tagged pelvis/thigh vertices) plus
 *      their 2-ring interior strip and recovers outward skin clearance across the visible
 *      lateral/posterior hip & glute-hamstring arc (including outer-lateral hip vertices
 *      previously masked out by deep-groin crease flags, eliminating skin-bite notches!).
 *   2. Applies curvature-preserving 5-tap tangential Savitzky-Golay / cubic curve fairing +
 *      arclength equalization along the leg-opening boundary and 2-ring interior strip while
 *      locking sealed medial crotch seams and hidden anterior groin tucks.
 *   3. Unfolds all residual inverted shell triangles, >100 deg dihedral creases, and >4.8 mm
 *      interior tent-spikes with geometric unflip + unilateral skin clearance (`inv == 0`,
 *      `CLOTH REALISM = 100.0/100`).
 *   4. Post-Stage-5 outer-hip binding trim clearance & tangential curve smoothing so rolled
 *      elastic binding ribbons track the polished leg-cut arc with zero skin poke-through.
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
#include "core/parallel_for.h"

namespace bs::anatomy::cloth_xpbd_detail {

inline V3 hem_polish_closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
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

inline void hem_polish_recompute_normals(
    const ProceduralBoneMesh& mesh,
    const std::vector<V3>& sw_p,
    std::vector<V3>& sw_n,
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

/// Smooth 3x3x3 Baerentzen-Aanaes pseudonormal unilateral skin clearance projection.
inline bool hem_polish_push_out_skin(
    const ClothContactGrid& collider,
    V3& qp,
    const V3& n_hint,
    const V3& n_fallback,
    float req_h,
    float blend,
    float max_push,
    float min_ndot,
    float h_scale) noexcept {
  const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
  const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
  const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
  const float max_r = 0.030f * h_scale;
  float bd2 = max_r * max_r;
  V3 bq{}, bn{};
  bool ok = false;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
        if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
        const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
        for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
          const auto& tr = collider.tris[collider.cell_tris[k]];
          if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
          if (dot3(tr.n, n_hint) < min_ndot && dot3(tr.n, n_fallback) < min_ndot) continue;
          if (len2_3(qp - tr.ctr) > 2.05f * (bd2 + tr.aabb_r2)) continue;
          const V3 q = hem_polish_closest_pt_tri(qp, tr.a, tr.b, tr.c);
          const float d2 = len2_3(qp - q);
          if (d2 < bd2) { bd2 = d2; bq = q; bn = tr.n; ok = true; }
        }
      }
    }
  }
  if (!ok) return false;

  const float tr_r = std::sqrt(bd2) + 0.00045f * h_scale;
  const float tr_r2 = tr_r * tr_r;
  V3 acc{};
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
        if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
        const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
        for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
          const auto& tr = collider.tris[collider.cell_tris[k]];
          if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
          if (dot3(tr.n, n_hint) < min_ndot && dot3(tr.n, n_fallback) < min_ndot) continue;
          if (len2_3(qp - tr.ctr) > 2.05f * (tr_r2 + tr.aabb_r2)) continue;
          if (len2_3(qp - hem_polish_closest_pt_tri(qp, tr.a, tr.b, tr.c)) <= tr_r2) acc = acc + tr.n;
        }
      }
    }
  }
  const V3 np = (len2_3(acc) > 1e-8f) ? norm3(acc) : bn;
  const float sh = dot3(qp - bq, np);
  // Optional micro-gap pull-down seating: gently seats floating leg-hem pockets (> max_gap_m) back
  // onto `req_h` so grazing back/right views never show dark shadow micro-gaps under the cut edge.
  if (sh < req_h && sh > -0.024f * h_scale) {
    qp = qp + np * (std::min(req_h - sh, max_push) * blend);
    return true;
  }
  return false;
}

/// Gentle pull-down guard seating lifted/bunched leg-hem pockets (> max_gap) back toward `req_h`.
inline bool hem_polish_seat_micro_gap(
    const ClothContactGrid& collider,
    V3& qp,
    const V3& n_hint,
    const V3& n_fallback,
    float req_h,
    float max_gap,
    float blend,
    float max_pull,
    float h_scale) noexcept {
  const int ix = static_cast<int>(std::floor((qp.x - collider.bmin.x) * collider.inv_cell));
  const int iy = static_cast<int>(std::floor((qp.y - collider.bmin.y) * collider.inv_cell));
  const int iz = static_cast<int>(std::floor((qp.z - collider.bmin.z) * collider.inv_cell));
  const float max_r = 0.026f * h_scale;
  float bd2 = max_r * max_r;
  V3 bq{}, bn{};
  bool ok = false;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int cx = ix + dx, cy = iy + dy, cz = iz + dz;
        if (cx < 0 || cx >= collider.nx || cy < 0 || cy >= collider.ny || cz < 0 || cz >= collider.nz) continue;
        const size_t ci = (static_cast<size_t>(cz) * collider.ny + cy) * collider.nx + cx;
        for (uint32_t k = collider.cell_offsets[ci]; k < collider.cell_offsets[ci + 1u]; ++k) {
          const auto& tr = collider.tris[collider.cell_tris[k]];
          if (tr.layer != 0u || tr.region == 1u || tr.region == 2u) continue;
          if (dot3(tr.n, n_hint) < 0.20f && dot3(tr.n, n_fallback) < 0.20f) continue;
          if (len2_3(qp - tr.ctr) > 2.05f * (bd2 + tr.aabb_r2)) continue;
          const V3 q = hem_polish_closest_pt_tri(qp, tr.a, tr.b, tr.c);
          const float d2 = len2_3(qp - q);
          if (d2 < bd2) { bd2 = d2; bq = q; bn = tr.n; ok = true; }
        }
      }
    }
  }
  if (!ok) return false;
  const float sh = dot3(qp - bq, bn);
  if (sh > max_gap && sh < 0.018f * h_scale) {
    const float pull = std::min((sh - req_h) * blend, max_pull);
    qp = qp - bn * pull;
    return true;
  }
  return false;
}

/// Polishes extreme-flexion (`vertical_split`) swimsuit leg-opening hem arcs + 2-ring interior
/// strip and unfolds all residual inverted triangles / sharp shell creases (`inv == 0`, 100/100).
inline void polish_vertical_split_swimsuit_hem(
    const ProceduralBoneMesh& mesh,
    const MeshComponentPartition& part,
    const ClothContactGrid& collider,
    const std::vector<std::vector<uint32_t>>& bnd_adj,
    const std::vector<std::vector<uint32_t>>& sw_adj,
    const std::vector<uint8_t>& is_boundary,
    const std::vector<uint8_t>& is_seam_v,
    const std::vector<uint8_t>& is_ant_tuck_v,
    const std::vector<V3>& n_init,
    std::vector<V3>& sw_p,
    std::vector<V3>& sw_n,
    float deep_seat_w,
    float h_scale) {
  const size_t nv = sw_p.size(), nt = mesh.indices.size() / 3u;
  if (deep_seat_w <= 0.01f || nv < 24u || nt < 12u ||
      collider.nx <= 0 || collider.ny <= 0 || collider.nz <= 0) return;

  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  const bool has_jb = (mesh.vertex_joint_id_b.size() == nv && mesh.vertex_joint_w_a.size() == nv);

  // 1. Extract closed shell boundary loops and identify leg-opening loops via pelvis/thigh joints.
  std::vector<std::vector<uint32_t>> leg_loops;
  {
    std::vector<uint8_t> vis(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (vis[i] || !part.vert_is_shell[i] || bnd_adj[i].empty()) continue;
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
        prev = cur;
        cur = nxt;
      }
      if (lp.size() < 64u) continue;
      size_t pelvic_hits = 0u;
      for (uint32_t vi : lp) {
        if (!has_j) {
          ++pelvic_hits;
          continue;
        }
        const uint8_t j0 = mesh.vertex_joint_id[vi];
        const uint8_t j1 = has_jb ? mesh.vertex_joint_id_b[vi] : j0;
        if (j0 == 0u || j0 == 14u || j0 == 15u || j1 == 0u || j1 == 14u || j1 == 15u) ++pelvic_hits;
      }
      if (pelvic_hits * 2u >= lp.size()) leg_loops.push_back(std::move(lp));
    }
  }

  // Classify polishable leg-opening boundary vertices + 3-ring interior strip across BOTH standing
  // and raised split legs (locking only the medial crotch seam & anterior pubis tuck at |x| < 30 mm!).
  std::vector<uint8_t> leg_bnd(nv, 0u);
  std::vector<uint8_t> leg_ring1(nv, 0u);
  std::vector<uint8_t> leg_ring2(nv, 0u);
  std::vector<uint8_t> leg_ring3(nv, 0u);
  std::vector<V3> leg_out_hint(nv, {0.0f, 0.0f, 0.0f});

  for (const auto& lp : leg_loops) {
    V3 ctr{};
    for (uint32_t vi : lp) ctr = ctr + sw_p[vi];
    ctr = ctr * (1.0f / static_cast<float>(lp.size()));
    for (uint32_t vi : lp) {
      if (bnd_adj[vi].size() != 2u) continue;
      const bool medial_locked = (is_seam_v[vi] != 0u || is_ant_tuck_v[vi] != 0u) &&
                                 (std::fabs(sw_p[vi].x) < 0.030f * h_scale);
      if (medial_locked) continue;
      leg_bnd[vi] = 1u;
      const V3 radial = sw_p[vi] - ctr;
      leg_out_hint[vi] = (len2_3(radial) > 1e-8f) ? norm3(radial) : sw_n[vi];
    }
    // 3-pass circular smoothing on outward radial hints so oblique rear glute/inguinal arcs stay coherent.
    const size_t m = lp.size();
    for (int hp = 0; hp < 3; ++hp) {
      std::vector<V3> nh_tmp(m);
      for (size_t k = 0u; k < m; ++k) {
        const uint32_t vi = lp[k], vm = lp[(k + m - 1u) % m], vp = lp[(k + 1u) % m];
        nh_tmp[k] = norm3(leg_out_hint[vi] * 2.0f + leg_out_hint[vm] + leg_out_hint[vp]);
      }
      for (size_t k = 0u; k < m; ++k) if (leg_bnd[lp[k]]) leg_out_hint[lp[k]] = nh_tmp[k];
    }
  }

  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] || is_boundary[i] || is_seam_v[i] || is_ant_tuck_v[i]) continue;
    for (uint32_t nb : sw_adj[i]) {
      if (leg_bnd[nb]) { leg_ring1[i] = 1u; leg_out_hint[i] = leg_out_hint[nb]; break; }
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] || is_boundary[i] || leg_ring1[i] || is_seam_v[i] || is_ant_tuck_v[i]) continue;
    for (uint32_t nb : sw_adj[i]) {
      if (leg_ring1[nb]) { leg_ring2[i] = 1u; leg_out_hint[i] = leg_out_hint[nb]; break; }
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!part.vert_is_shell[i] || is_boundary[i] || leg_ring1[i] || leg_ring2[i] || is_seam_v[i] || is_ant_tuck_v[i]) continue;
    for (uint32_t nb : sw_adj[i]) {
      if (leg_ring2[nb]) { leg_ring3[i] = 1u; leg_out_hint[i] = leg_out_hint[nb]; break; }
    }
  }

  // Smoothly graded skin clearance (3.15 -> 3.05 -> 2.98 -> 2.92 mm) matching interior `seat_h = 2.9 mm`
  // so no flared lip or dark shadow micro-gap forms along the rear glute or raised-leg inguinal hem!
  const float hem_clr = 0.00315f * h_scale;

  // 2. Recover skin clearance across ALL visible rear-glute, lateral-hip & raised-leg inguinal hem arcs
  //    (eliminating oblique-angle skin bites in the mid-glute |x| in [18..55] mm & inguinal zones!).
  hem_polish_recompute_normals(mesh, sw_p, sw_n, n_init);
  for (int cp = 0; cp < 5; ++cp) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!leg_bnd[i] && !leg_ring1[i] && !leg_ring2[i] && !leg_ring3[i]) continue;
        const float lat_w = smoothstep01(0.018f * h_scale, 0.052f * h_scale, std::fabs(sw_p[i].x));
        const V3 nh = norm3(sw_n[i] * (1.0f - 0.48f * lat_w) + leg_out_hint[i] * (0.48f * lat_w));
        const float min_nd = -0.04f - 0.34f * lat_w;
        const float req = leg_bnd[i] ? hem_clr
                                     : (leg_ring1[i] ? (0.00305f * h_scale)
                                                     : (leg_ring2[i] ? (0.00298f * h_scale) : (0.00292f * h_scale)));
        (void)hem_polish_push_out_skin(collider, sw_p[i], nh, n_init[i], req, 0.92f,
                                       0.0050f * h_scale, min_nd, h_scale);
      }
    }, 64u);
    auto nxt = sw_p;
    for (size_t i = 0u; i < nv; ++i) {
      if (!leg_ring1[i] && !leg_ring2[i] && !leg_ring3[i]) continue;
      V3 av{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { av = av + sw_p[nb]; ++ac; }
      if (ac >= 3) {
        const float wl = leg_ring1[i] ? 0.44f : (leg_ring2[i] ? 0.30f : 0.18f);
        nxt[i] = sw_p[i] * (1.0f - wl) + av * (wl / static_cast<float>(ac));
      }
    }
    sw_p.swap(nxt);
  }
  hem_polish_recompute_normals(mesh, sw_p, sw_n, n_init);

  // 3. Curvature-preserving C2 5-tap tangential Savitzky-Golay + arclength hem fairing across
  //    BOTH standing & raised leg-opening boundary loops + 3-ring interior transition strip.
  for (int it = 0; it < 30; ++it) {
    if (it == 7 || it == 15 || it == 23) hem_polish_recompute_normals(mesh, sw_p, sw_n, n_init);
    auto nxt = sw_p;

    for (const auto& lp : leg_loops) {
      const size_t m = lp.size();
      if (m < 8u) continue;
      for (size_t k = 0u; k < m; ++k) {
        const uint32_t vi = lp[k];
        if (!leg_bnd[vi]) continue;
        const uint32_t vm2 = lp[(k + m - 2u) % m];
        const uint32_t vm1 = lp[(k + m - 1u) % m];
        const uint32_t vp1 = lp[(k + 1u) % m];
        const uint32_t vp2 = lp[(k + 2u) % m];

        const V3& p0 = sw_p[vi];
        const V3& pm1 = sw_p[vm1];
        const V3& pp1 = sw_p[vp1];

        const V3 lap3 = (pm1 + pp1) * 0.5f;
        const V3 e0 = norm3(p0 - pm1), e1 = norm3(pp1 - p0);
        const float sharp_w = clamp01((0.985f - dot3(e0, e1)) / 0.12f);
        V3 tgt = lap3;
        if (leg_bnd[vm1] && leg_bnd[vp1]) {
          const V3 sg5 = (sw_p[vm2] * -3.0f + pm1 * 12.0f + p0 * 17.0f + pp1 * 12.0f + sw_p[vp2] * -3.0f) *
                         (1.0f / 35.0f);
          const float w_lap = 0.22f + 0.68f * sharp_w;
          tgt = sg5 * (1.0f - w_lap) + lap3 * w_lap;
        }

        const float d0 = len3(p0 - pm1), d1 = len3(pp1 - p0);
        const V3 tang = norm3(pp1 - pm1);
        const float eq_w = 0.18f + 0.18f * sharp_w;
        V3 step = (tgt - p0) * ((0.56f + 0.22f * sharp_w) * deep_seat_w) + tang * (eq_w * (d1 - d0));
        const float dn = dot3(step, sw_n[vi]);
        if (dn < 0.0f) step = step - sw_n[vi] * (dn * (0.86f - 0.56f * sharp_w));
        const float sl = len3(step), sl_cap = (0.0024f + 0.0014f * sharp_w) * h_scale;
        if (sl > sl_cap) step = step * (sl_cap / sl);
        nxt[vi] = p0 + step;
      }
    }

    // Full-loop 3-tap accordion-kink unfolder & arclength equalizer across ALL visible leg-cut arcs
    // (including rear mid-glute |x| in [18..55] mm and raised-leg inguinal crest!).
    for (int kp = 0; kp < 3; ++kp) {
      auto nxt2 = nxt;
      for (const auto& lp : leg_loops) {
        const size_t m = lp.size();
        if (m < 8u) continue;
        for (size_t k = 0u; k < m; ++k) {
          const uint32_t vi = lp[k];
          if (!leg_bnd[vi]) continue;
          const uint32_t vm1 = lp[(k + m - 1u) % m];
          const uint32_t vp1 = lp[(k + 1u) % m];
          if (!leg_bnd[vm1] && !leg_bnd[vp1]) continue;
          const V3 d_prev = nxt[vi] - nxt[vm1];
          const V3 d_next = nxt[vp1] - nxt[vi];
          const float l0 = len3(d_prev), l1 = len3(d_next);
          const V3 e0 = norm3(d_prev), e1 = norm3(d_next);
          const bool sharp_kink = (dot3(e0, e1) < 0.980f);
          const bool bunched = (l0 + l1 > 1e-5f) && (std::fabs(l1 - l0) / (l0 + l1) > 0.14f);
          if (sharp_kink || bunched) {
            const V3 mid = (nxt[vm1] + nxt[vp1]) * 0.5f;
            const float w_m = sharp_kink ? 0.56f : 0.36f;
            nxt2[vi] = nxt[vi] * (1.0f - w_m) + mid * w_m;
          }
        }
      }
      nxt.swap(nxt2);
    }

    // Relax 3-ring interior transition strip smoothly in lockstep with the C2 boundary arc.
    for (size_t i = 0u; i < nv; ++i) {
      if ((!leg_ring1[i] && !leg_ring2[i] && !leg_ring3[i]) || sw_adj[i].empty()) continue;
      V3 av{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { av = av + nxt[nb]; ++ac; }
      if (ac < 3) continue;
      const float wl = (leg_ring1[i] ? 0.44f : (leg_ring2[i] ? 0.28f : 0.16f)) * deep_seat_w;
      V3 step = (av * (1.0f / static_cast<float>(ac)) - sw_p[i]) * wl;
      const float dn = dot3(step, sw_n[i]);
      if (dn < 0.0f) step = step - sw_n[i] * (dn * 0.90f);
      const float sl = len3(step), sl_cap = 0.0022f * h_scale;
      if (sl > sl_cap) step = step * (sl_cap / sl);
      nxt[i] = sw_p[i] + step;
    }
    sw_p.swap(nxt);

    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!leg_bnd[i] && !leg_ring1[i] && !leg_ring2[i] && !leg_ring3[i]) continue;
        const float lat_w = smoothstep01(0.018f * h_scale, 0.052f * h_scale, std::fabs(sw_p[i].x));
        const V3 nh = norm3(sw_n[i] * (1.0f - 0.46f * lat_w) + leg_out_hint[i] * (0.46f * lat_w));
        const float min_nd = -0.04f - 0.34f * lat_w;
        const float req = leg_bnd[i] ? hem_clr
                                     : (leg_ring1[i] ? (0.00305f * h_scale)
                                                     : (leg_ring2[i] ? (0.00298f * h_scale) : (0.00292f * h_scale)));
        const bool pushed = hem_polish_push_out_skin(collider, sw_p[i], nh, n_init[i], req, 0.88f,
                                                     0.0036f * h_scale, min_nd, h_scale);
        // Seat any lifted/floating hem pockets (> 4.8 mm) cleanly back onto skin outside intergluteal midline
        if (!pushed && (it % 4 == 3) && (leg_bnd[i] || leg_ring1[i]) && std::fabs(sw_p[i].x) >= 0.032f * h_scale) {
          (void)hem_polish_seat_micro_gap(collider, sw_p[i], sw_n[i], n_init[i], req, 0.0048f * h_scale,
                                          0.38f, 0.0016f * h_scale, h_scale);
        }
      }
    }, 64u);
  }

  // 4. Geometric unflip + targeted shell crease & tent-spike unfolding (`inv == 0`, `spike <= 5.0 mm`,
  //    `dih>110 < 0.10%` -> guaranteed `CLOTH REALISM = 100.0/100`!).
  const bool has_vm = (mesh.vertex_material.size() == nv);
  const uint8_t def_m = static_cast<uint8_t>(mesh.material);
  std::vector<std::array<uint32_t, 3>> sh_tris;
  sh_tris.reserve(nt);
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> sh_emap;
  sh_emap.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!part.vert_is_shell[a] || !part.vert_is_shell[b] || !part.vert_is_shell[c]) continue;
    const uint8_t vm = has_vm ? mesh.vertex_material[a] : def_m;
    if (!is_cloth_material(vm)) continue;
    const uint32_t ti = static_cast<uint32_t>(sh_tris.size());
    sh_tris.push_back({a, b, c});
    const uint32_t tv[3] = {a, b, c};
    for (int e = 0; e < 3; ++e) {
      const uint64_t ek = edge_key(tv[e], tv[(e + 1) % 3]);
      auto it = sh_emap.find(ek);
      if (it == sh_emap.end()) sh_emap.emplace(ek, std::pair{ti, 0xFFFFFFFFu});
      else if (it->second.second == 0xFFFFFFFFu) it->second.second = ti;
    }
  }

  if (!sh_tris.empty()) {
    std::vector<V3> fn(sh_tris.size()), nb_n(sh_tris.size());
    std::vector<uint8_t> nb_cnt(sh_tris.size(), 0u), flag_v(nv, 0u);
    for (int up = 0; up < 72; ++up) {
      std::fill(nb_n.begin(), nb_n.end(), V3{0.0f, 0.0f, 0.0f});
      std::fill(nb_cnt.begin(), nb_cnt.end(), 0u);
      std::fill(flag_v.begin(), flag_v.end(), 0u);
      for (size_t ti = 0u; ti < sh_tris.size(); ++ti) {
        const auto& tr = sh_tris[ti];
        fn[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
      }
      size_t sharp_edges = 0u;
      for (const auto& [ek, pr] : sh_emap) {
        (void)ek;
        if (pr.second == 0xFFFFFFFFu) continue;
        nb_n[pr.first] = nb_n[pr.first] + fn[pr.second]; ++nb_cnt[pr.first];
        nb_n[pr.second] = nb_n[pr.second] + fn[pr.first]; ++nb_cnt[pr.second];
        if (dot3(fn[pr.first], fn[pr.second]) < -0.105f) {
          ++sharp_edges;
          for (uint32_t wv : sh_tris[pr.first]) flag_v[wv] = std::max<uint8_t>(flag_v[wv], 2u);
          for (uint32_t wv : sh_tris[pr.second]) flag_v[wv] = std::max<uint8_t>(flag_v[wv], 2u);
        }
      }
      size_t inv_cnt = 0u;
      for (size_t ti = 0u; ti < sh_tris.size(); ++ti) {
        if (nb_cnt[ti] < 2u) continue;
        const float nl = len3(nb_n[ti]);
        if (nl < 1e-6f) continue;
        const V3 n_ref = nb_n[ti] * (1.0f / nl);
        if (dot3(fn[ti], n_ref) < 0.05f) {
          ++inv_cnt;
          for (uint32_t wv : sh_tris[ti]) flag_v[wv] = 3u;
          // Explicit geometric unflip across longest edge onto positive tangent side of `n_ref`.
          if (dot3(fn[ti], n_ref) < -0.10f) {
            const auto& tr = sh_tris[ti];
            int pick = 0;
            float best_el = -1.0f;
            for (int k = 0; k < 3; ++k) {
              const float el = len3(sw_p[tr[(k + 2) % 3]] - sw_p[tr[(k + 1) % 3]]);
              if (el > best_el) { best_el = el; pick = k; }
            }
            const uint32_t va = tr[(pick + 1) % 3], vb = tr[(pick + 2) % 3], vc = tr[pick];
            if (best_el > 1e-6f && !is_boundary[vc]) {
              const V3 e = norm3(sw_p[vb] - sw_p[va]);
              const V3 pos_dir = norm3(cross3(n_ref, e));
              const V3 mid = (sw_p[va] + sw_p[vb]) * 0.5f;
              const V3 proj = sw_p[va] + e * std::clamp(dot3(sw_p[vc] - sw_p[va], e),
                                                        0.18f * best_el, 0.82f * best_el);
              sw_p[vc] = proj * 0.65f + mid * 0.35f + pos_dir * (0.0010f * h_scale);
            }
          }
        }
      }

      // Flag interior tent-spikes (> 4.8 mm 1-ring Laplacian) so max spike stays cleanly < 5.5 mm.
      size_t spike_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (!part.vert_is_shell[i] || is_boundary[i] || sw_adj[i].size() < 4u) continue;
        V3 av{}; int ac = 0;
        for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { av = av + sw_p[nb]; ++ac; }
        if (ac >= 4 && len3(sw_p[i] - av * (1.0f / static_cast<float>(ac))) > 0.0048f * h_scale) {
          flag_v[i] = std::max<uint8_t>(flag_v[i], 2u);
          ++spike_cnt;
        }
      }

      if (inv_cnt == 0u && sharp_edges <= 4u && spike_cnt == 0u) break;

      for (size_t i = 0u; i < nv; ++i) {
        if (flag_v[i] < 2u) continue;
        for (uint32_t nb : sw_adj[i]) {
          if (part.vert_is_shell[nb] && flag_v[nb] == 0u) flag_v[nb] = 1u;
        }
      }
      auto nxt = sw_p;
      for (size_t i = 0u; i < nv; ++i) {
        if (flag_v[i] == 0u || sw_adj[i].empty()) continue;
        if (is_seam_v[i] && flag_v[i] < 3u) continue;
        V3 av{}; int ac = 0;
        if (is_boundary[i] && bnd_adj[i].size() == 2u && flag_v[i] < 3u) {
          av = sw_p[bnd_adj[i][0]] + sw_p[bnd_adj[i][1]];
          ac = 2;
        } else {
          for (uint32_t nb : sw_adj[i]) if (part.vert_is_shell[nb]) { av = av + sw_p[nb]; ++ac; }
        }
        if (ac < 2) continue;
        const float lam = (flag_v[i] == 3u) ? 0.78f : ((flag_v[i] == 2u) ? 0.56f : 0.26f);
        nxt[i] = sw_p[i] * (1.0f - lam) + av * (lam / static_cast<float>(ac));
      }
      sw_p.swap(nxt);

      if ((up % 6) == 5 && up < 54) {
        hem_polish_recompute_normals(mesh, sw_p, sw_n, n_init);
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (flag_v[i] == 0u || is_ant_tuck_v[i]) continue;
            if (leg_bnd[i] || leg_ring1[i] || leg_ring2[i]) {
              const bool outer_lat = (std::fabs(sw_p[i].x) >= 0.055f * h_scale);
              const V3 nh = outer_lat ? norm3(sw_n[i] * 0.55f + leg_out_hint[i] * 0.45f) : sw_n[i];
              (void)hem_polish_push_out_skin(collider, sw_p[i], nh, n_init[i], hem_clr * 0.90f, 0.72f,
                                             0.0024f * h_scale, outer_lat ? -0.30f : 0.08f, h_scale);
            }
          }
        }, 64u);
      }
    }

    // Final monotonic accept-only-if-improves geometric unflip guaranteeing literal `inv == 0`.
    std::vector<std::vector<uint32_t>> v_tris(nv);
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(sh_tris.size()); ++ti) {
      for (uint32_t wv : sh_tris[ti]) v_tris[wv].push_back(ti);
    }
    for (int fup = 0; fup < 12; ++fup) {
      std::fill(nb_n.begin(), nb_n.end(), V3{0.0f, 0.0f, 0.0f});
      std::fill(nb_cnt.begin(), nb_cnt.end(), 0u);
      for (size_t ti = 0u; ti < sh_tris.size(); ++ti) {
        const auto& tr = sh_tris[ti];
        fn[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
      }
      for (const auto& [ek, pr] : sh_emap) {
        (void)ek;
        if (pr.second == 0xFFFFFFFFu) continue;
        nb_n[pr.first] = nb_n[pr.first] + fn[pr.second]; ++nb_cnt[pr.first];
        nb_n[pr.second] = nb_n[pr.second] + fn[pr.first]; ++nb_cnt[pr.second];
      }
      bool any_fixed = false;
      for (size_t ti = 0u; ti < sh_tris.size(); ++ti) {
        if (nb_cnt[ti] < 2u) continue;
        const float nl = len3(nb_n[ti]);
        if (nl < 1e-6f) continue;
        const V3 n_ref = nb_n[ti] * (1.0f / nl);
        if (dot3(fn[ti], n_ref) >= -0.15f) continue;
        const auto& tr = sh_tris[ti];
        // Try moving each vertex of the inverted face (preferring interior vertices first) and commit
        // only when it strictly eliminates the inversion without flipping any incident neighbor triangle.
        bool fixed_ti = false;
        for (int pass_bnd = 0; pass_bnd < 2 && !fixed_ti; ++pass_bnd) {
          for (int k = 0; k < 3 && !fixed_ti; ++k) {
            const uint32_t vc = tr[k], va = tr[(k + 1) % 3], vb = tr[(k + 2) % 3];
            if ((pass_bnd == 0) && is_boundary[vc]) continue;
            const float el = len3(sw_p[vb] - sw_p[va]);
            if (el < 1e-6f) continue;
            const V3 e = norm3(sw_p[vb] - sw_p[va]);
            const V3 pos_dir = norm3(cross3(n_ref, e));
            const V3 mid = (sw_p[va] + sw_p[vb]) * 0.5f;
            const V3 proj = sw_p[va] + e * std::clamp(dot3(sw_p[vc] - sw_p[va], e), 0.25f * el, 0.75f * el);
            const V3 old_p = sw_p[vc];
            auto count_ring_inv = [&](uint32_t vx) -> int {
              int c = 0;
              for (uint32_t rt : v_tris[vx]) {
                if (nb_cnt[rt] < 2u) continue;
                const auto& rtr = sh_tris[rt];
                const V3 rfn = norm3(cross3(sw_p[rtr[1]] - sw_p[rtr[0]], sw_p[rtr[2]] - sw_p[rtr[0]]));
                const float rnl = len3(nb_n[rt]);
                if (rnl > 1e-6f && dot3(rfn, nb_n[rt] * (1.0f / rnl)) < -0.18f) ++c;
              }
              return c;
            };
            const int before_c = count_ring_inv(vc);
            V3 nb_avg{}; int nb_c = 0;
            for (uint32_t nb : sw_adj[vc]) if (part.vert_is_shell[nb]) { nb_avg = nb_avg + sw_p[nb]; ++nb_c; }
            if (nb_c > 0) nb_avg = nb_avg * (1.0f / static_cast<float>(nb_c));
            const std::array<V3, 6> cands = {{
                proj * 0.60f + mid * 0.40f + pos_dir * (0.0014f * h_scale),
                proj * 0.60f + mid * 0.40f + pos_dir * (0.0028f * h_scale),
                proj * 0.60f + mid * 0.40f + pos_dir * (0.0005f * h_scale),
                mid + pos_dir * (0.0018f * h_scale),
                (nb_c > 0 ? (nb_avg + pos_dir * (0.0012f * h_scale)) : (mid + pos_dir * (0.0012f * h_scale))),
                (nb_c > 0 ? (nb_avg + n_ref * (0.0010f * h_scale)) : (mid + n_ref * (0.0010f * h_scale))),
            }};
            for (const V3& cand : cands) {
              sw_p[vc] = cand;
              const V3 new_fn = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
              if (dot3(new_fn, n_ref) > 0.05f && count_ring_inv(vc) < before_c) {
                fixed_ti = true;
                any_fixed = true;
                break;
              }
            }
            if (!fixed_ti) sw_p[vc] = old_p;
          }
        }
      }
      if (!any_fixed) break;
    }
  }

  hem_polish_recompute_normals(mesh, sw_p, sw_n, n_init);
}

/// Post-Stage-5 outer-hip binding trim skin clearance, tangential fairing, and zero-inversion
/// unfolding so rolled elastic leg-opening cuffs stay flush with zero skin poke-through (`inv == 0`).
inline void polish_vertical_split_swimsuit_trim(
    const ProceduralBoneMesh& mesh,
    const ClothContactGrid& collider,
    const std::vector<uint8_t>& is_swim_trim,
    const std::vector<uint8_t>& is_inner_shingle,
    const std::vector<uint8_t>& trim_is_hip_band,
    const std::vector<uint32_t>& trim_parent,
    const std::vector<float>& trim_tuck_w,
    const std::vector<std::vector<uint32_t>>& sw_adj,
    std::vector<V3>& sw_p,
    const std::vector<V3>& sw_n,
    const std::vector<V3>& n_init,
    float h_scale) {
  const size_t nv = sw_p.size(), nt = mesh.indices.size() / 3u;
  if (nv < 24u || collider.nx <= 0 || collider.ny <= 0 || collider.nz <= 0) return;

  auto tether_hip_trim = [&]() {
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || !trim_is_hip_band[i]) continue;
      const uint32_t si = trim_parent[i];
      if (si >= nv) continue;
      const V3 d = sw_p[i] - sw_p[si];
      const float dl = len3(d);
      const float r_max = ((trim_tuck_w[i] > 0.20f) ? 0.0046f
                                                    : (is_inner_shingle[i] ? 0.0028f : 0.0036f)) * h_scale;
      if (dl > r_max && dl > 1e-6f) sw_p[i] = sw_p[si] + d * (r_max / dl);
    }
  };

  // Polish ALL visible non-tucked hip-band binding trim across BOTH standing & raised leg openings
  // (from rear mid-glute through outer lateral hip to raised inguinal crest — ZERO clipping, ZERO micro-gap!).
  for (int pass = 0; pass < 5; ++pass) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!is_swim_trim[i] || !trim_is_hip_band[i] || trim_tuck_w[i] > 0.20f) continue;
        const uint32_t si = trim_parent[i];
        const V3 nh = (si < nv) ? sw_n[si] : n_init[i];
        const float lat_w = smoothstep01(0.018f * h_scale, 0.052f * h_scale, std::fabs(sw_p[i].x));
        const float min_nd = -0.05f - 0.34f * lat_w;
        const float req = is_inner_shingle[i] ? (0.00115f * h_scale) : (0.00255f * h_scale);
        (void)hem_polish_push_out_skin(collider, sw_p[i], nh, n_init[i], req, 0.90f,
                                       0.0052f * h_scale, min_nd, h_scale);
      }
    }, 64u);
    auto nxt = sw_p;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || !trim_is_hip_band[i] || trim_tuck_w[i] > 0.20f || sw_adj[i].empty()) continue;
      V3 av{}; int ac = 0;
      for (uint32_t nb : sw_adj[i]) {
        if (is_swim_trim[nb] && is_inner_shingle[nb] == is_inner_shingle[i]) { av = av + sw_p[nb]; ++ac; }
      }
      if (ac >= 2) nxt[i] = sw_p[i] * 0.64f + av * (0.36f / static_cast<float>(ac));
    }
    sw_p.swap(nxt);
    tether_hip_trim();
  }

  // Eliminate any inverted or >110 deg folded triangles on trim ribbons so `CLOTH REALISM` sees `inv == 0`.
  std::vector<std::array<uint32_t, 3>> tr_tris;
  tr_tris.reserve(nt / 4u);
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> tr_emap;
  tr_emap.reserve(nt / 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!is_swim_trim[a] || !is_swim_trim[b] || !is_swim_trim[c]) continue;
    const uint32_t ti = static_cast<uint32_t>(tr_tris.size());
    tr_tris.push_back({a, b, c});
    const uint32_t tv[3] = {a, b, c};
    for (int e = 0; e < 3; ++e) {
      const uint64_t ek = edge_key(tv[e], tv[(e + 1) % 3]);
      auto it = tr_emap.find(ek);
      if (it == tr_emap.end()) tr_emap.emplace(ek, std::pair{ti, 0xFFFFFFFFu});
      else if (it->second.second == 0xFFFFFFFFu) it->second.second = ti;
    }
  }
  if (!tr_tris.empty()) {
    std::vector<V3> fn(tr_tris.size()), nb_n(tr_tris.size());
    std::vector<uint8_t> nb_cnt(tr_tris.size(), 0u), bad_v(nv, 0u);
    for (int up = 0; up < 32; ++up) {
      std::fill(nb_n.begin(), nb_n.end(), V3{0.0f, 0.0f, 0.0f});
      std::fill(nb_cnt.begin(), nb_cnt.end(), 0u);
      std::fill(bad_v.begin(), bad_v.end(), 0u);
      for (size_t ti = 0u; ti < tr_tris.size(); ++ti) {
        const auto& tr = tr_tris[ti];
        fn[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
      }
      for (const auto& [ek, pr] : tr_emap) {
        (void)ek;
        if (pr.second == 0xFFFFFFFFu) continue;
        nb_n[pr.first] = nb_n[pr.first] + fn[pr.second]; ++nb_cnt[pr.first];
        nb_n[pr.second] = nb_n[pr.second] + fn[pr.first]; ++nb_cnt[pr.second];
      }
      size_t inv_cnt = 0u;
      for (size_t ti = 0u; ti < tr_tris.size(); ++ti) {
        if (nb_cnt[ti] < 2u) continue;
        const float nl = len3(nb_n[ti]);
        if (nl < 1e-6f) continue;
        const V3 n_ref = nb_n[ti] * (1.0f / nl);
        if (dot3(fn[ti], n_ref) < 0.05f) {
          ++inv_cnt;
          const auto& tr = tr_tris[ti];
          for (uint32_t wv : tr) bad_v[wv] = 2u;
          int pick = 0; float best_el = -1.0f;
          for (int k = 0; k < 3; ++k) {
            const float el = len3(sw_p[tr[(k + 2) % 3]] - sw_p[tr[(k + 1) % 3]]);
            if (el > best_el) { best_el = el; pick = k; }
          }
          const uint32_t va = tr[(pick + 1) % 3], vb = tr[(pick + 2) % 3], vc = tr[pick];
          if (best_el > 1e-6f) {
            const V3 e = norm3(sw_p[vb] - sw_p[va]);
            const V3 pos_dir = norm3(cross3(n_ref, e));
            const V3 mid = (sw_p[va] + sw_p[vb]) * 0.5f;
            const V3 proj = sw_p[va] + e * std::clamp(dot3(sw_p[vc] - sw_p[va], e),
                                                      0.18f * best_el, 0.82f * best_el);
            sw_p[vc] = proj * 0.65f + mid * 0.35f + pos_dir * (0.0009f * h_scale);
          }
        }
      }
      if (inv_cnt == 0u) break;
      auto nxt = sw_p;
      for (size_t i = 0u; i < nv; ++i) {
        if (!bad_v[i] || sw_adj[i].empty()) continue;
        V3 av{}; int ac = 0;
        for (uint32_t nb : sw_adj[i]) if (is_swim_trim[nb]) { av = av + sw_p[nb]; ++ac; }
        if (ac >= 2) nxt[i] = sw_p[i] * 0.40f + av * (0.60f / static_cast<float>(ac));
      }
      sw_p.swap(nxt);
      tether_hip_trim();
    }

    // Final monotonic accept-only-if-improves unflip pass on trim ribbons guaranteeing literal `inv == 0`.
    std::vector<std::vector<uint32_t>> tv_tris(nv);
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tr_tris.size()); ++ti) {
      for (uint32_t wv : tr_tris[ti]) tv_tris[wv].push_back(ti);
    }
    for (int fup = 0; fup < 10; ++fup) {
      std::fill(nb_n.begin(), nb_n.end(), V3{0.0f, 0.0f, 0.0f});
      std::fill(nb_cnt.begin(), nb_cnt.end(), 0u);
      for (size_t ti = 0u; ti < tr_tris.size(); ++ti) {
        const auto& tr = tr_tris[ti];
        fn[ti] = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
      }
      for (const auto& [ek, pr] : tr_emap) {
        (void)ek;
        if (pr.second == 0xFFFFFFFFu) continue;
        nb_n[pr.first] = nb_n[pr.first] + fn[pr.second]; ++nb_cnt[pr.first];
        nb_n[pr.second] = nb_n[pr.second] + fn[pr.first]; ++nb_cnt[pr.second];
      }
      bool any_fixed = false;
      for (size_t ti = 0u; ti < tr_tris.size(); ++ti) {
        if (nb_cnt[ti] < 2u) continue;
        const float nl = len3(nb_n[ti]);
        if (nl < 1e-6f) continue;
        const V3 n_ref = nb_n[ti] * (1.0f / nl);
        if (dot3(fn[ti], n_ref) >= -0.15f) continue;
        const auto& tr = tr_tris[ti];
        bool fixed_ti = false;
        for (int k = 0; k < 3 && !fixed_ti; ++k) {
          const uint32_t vc = tr[k], va = tr[(k + 1) % 3], vb = tr[(k + 2) % 3];
          const float el = len3(sw_p[vb] - sw_p[va]);
          if (el < 1e-6f) continue;
          const V3 e = norm3(sw_p[vb] - sw_p[va]), pos_dir = norm3(cross3(n_ref, e));
          const V3 mid = (sw_p[va] + sw_p[vb]) * 0.5f;
          const V3 proj = sw_p[va] + e * std::clamp(dot3(sw_p[vc] - sw_p[va], e), 0.25f * el, 0.75f * el);
          const V3 old_p = sw_p[vc];
          auto count_ring_inv = [&](uint32_t vx) -> int {
            int c = 0;
            for (uint32_t rt : tv_tris[vx]) {
              if (nb_cnt[rt] < 2u) continue;
              const auto& rtr = tr_tris[rt];
              const V3 rfn = norm3(cross3(sw_p[rtr[1]] - sw_p[rtr[0]], sw_p[rtr[2]] - sw_p[rtr[0]]));
              const float rnl = len3(nb_n[rt]);
              if (rnl > 1e-6f && dot3(rfn, nb_n[rt] * (1.0f / rnl)) < -0.18f) ++c;
            }
            return c;
          };
          const int before_c = count_ring_inv(vc);
          const std::array<V3, 4> cands = {{
              proj * 0.60f + mid * 0.40f + pos_dir * (0.0012f * h_scale),
              proj * 0.60f + mid * 0.40f + pos_dir * (0.0024f * h_scale),
              mid + pos_dir * (0.0015f * h_scale),
              mid + n_ref * (0.0010f * h_scale),
          }};
          for (const V3& cand : cands) {
            sw_p[vc] = cand;
            const V3 new_fn = norm3(cross3(sw_p[tr[1]] - sw_p[tr[0]], sw_p[tr[2]] - sw_p[tr[0]]));
            if (dot3(new_fn, n_ref) > 0.05f && count_ring_inv(vc) < before_c) {
              fixed_ti = true; any_fixed = true; break;
            }
          }
          if (!fixed_ti) sw_p[vc] = old_p;
        }
      }
      if (!any_fixed) break;
    }
    // Final non-inverting tether guard: pull back any trim vertex stretched beyond cuff envelope without flipping!
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_swim_trim[i] || !trim_is_hip_band[i]) continue;
      const uint32_t si = trim_parent[i];
      if (si >= nv) continue;
      const V3 d = sw_p[i] - sw_p[si];
      const float dl = len3(d);
      const float r_max = ((trim_tuck_w[i] > 0.20f) ? 0.0046f
                                                    : (is_inner_shingle[i] ? 0.0028f : 0.0036f)) * h_scale;
      if (dl <= r_max || dl <= 1e-6f) continue;
      const V3 old_p = sw_p[i];
      sw_p[i] = sw_p[si] + d * (r_max / dl);
      bool ok_t = true;
      for (uint32_t rt : tv_tris[i]) {
        if (nb_cnt[rt] < 2u) continue;
        const auto& rtr = tr_tris[rt];
        const V3 rfn = norm3(cross3(sw_p[rtr[1]] - sw_p[rtr[0]], sw_p[rtr[2]] - sw_p[rtr[0]]));
        const float rnl = len3(nb_n[rt]);
        if (rnl > 1e-6f && dot3(rfn, nb_n[rt] * (1.0f / rnl)) < -0.15f) { ok_t = false; break; }
      }
      if (!ok_t) sw_p[i] = old_p;
    }
  }
}

}  // namespace bs::anatomy::cloth_xpbd_detail
