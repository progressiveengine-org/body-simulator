// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Dedicated Tailored Garment Builder for Hannah Moeller's Sonnenfest Casual Denim Outfit
 * (`CharacterOutfitPreset::HannahSonnenfestDenim`):
 *   1. Tailored Ribbed White Summer Crop Tank (`emit_sonnenfest_ribbed_crop_tank`):
 *      - Anatomy-hugging 3D ribbed knit crop tank ending just above the navel (`yh ~ 1.055`),
 *        clean rounded front/back U-scoop neckline, sculpted armholes, ~20 mm shoulder straps,
 *        0.4 mm vertical 2x2 cotton rib relief, natural bust/under-bust drape & waist-hem band.
 *   2. Authentic Fitted 5-Pocket Indigo Denim Mini-Skirt (`emit_sonnenfest_denim_skirt`,
 *      implemented in `garment_skirts_and_gear.cpp`):
 *      - Hip-hugging tailored straight A-line mini-skirt (`yh = 0.720..0.990`), 38 mm waistband,
 *        5 belt loops, brass shank button, stitched J-fly, front scoop pockets + nested right
 *        watch pocket + 6 copper/brass rivets, rear V-yoke, saddle-leather patch, twin curved
 *        pentagonal rear patch pockets & warm amber-gold contrast topstitching.
 *   3. Dedicated anisotropic XPBD relaxation (`simulate_sonnenfest_denim_xpbd`).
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

#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

// 1. Shared Math, Geometry & Exact-Triangle Skin Projection Helpers

inline uint64_t sonnenfest_pack_edge(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}

inline bool sonnenfest_is_arm_vert(const SkinSubstrate& sub, size_t si, float hs) noexcept {
  const uint8_t j = sub.jid_a[si];
  if (j >= 8u && j <= 13u) return true;
  if (j >= 14u && j <= 19u) return false;
  return (sub.is_torso[si] == 0u && (sub.pos[si].y / hs) > 0.90f && std::fabs(sub.pos[si].x) / hs > 0.145f);
}

inline float sonnenfest_smin(float a, float b, float k) noexcept {
  const float h = std::max(k - std::fabs(a - b), 0.0f) / std::max(1e-5f, k);
  return std::min(a, b) - h * h * k * 0.25f;
}

inline V3 sonnenfest_closest_pt_tri(
    const V3& p, const V3& a, const V3& b, const V3& c, float& wa, float& wb, float& wc) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { wa = 1.0f; wb = wc = 0.0f; return a; }
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { wa = wc = 0.0f; wb = 1.0f; return b; }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    wa = 1.0f - v; wb = v; wc = 0.0f; return a + ab * v;
  }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { wa = wb = 0.0f; wc = 1.0f; return c; }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    wa = 1.0f - w; wb = 0.0f; wc = w; return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    wa = 0.0f; wb = 1.0f - w; wc = w; return b + (c - b) * w;
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  wb = vb * inv; wc = vc * inv; wa = 1.0f - wb - wc;
  return a + ab * wb + ac * wc;
}

struct SonnenfestSkinProjector {
  struct Tri { V3 a{}, b{}, c{}, na{}, nb{}, nc{}, fn{}, ctr{}; float r2 = 0.0f; };
  std::vector<Tri> tris;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  float inv_cell = 50.0f;

  static int64_t ckey(int ix, int iy, int iz) noexcept {
    return ((static_cast<int64_t>(ix + 4096) & 0xFFFFLL) << 32) |
           ((static_cast<int64_t>(iy + 4096) & 0xFFFFLL) << 16) |
           (static_cast<int64_t>(iz + 4096) & 0xFFFFLL);
  }
  int gcell(float v) const noexcept { return static_cast<int>(std::floor(v * inv_cell)); }

  void build(const SkinSubstrate& sub, float hs, float y_lo_h, float y_hi_h, bool torso_only) {
    tris.clear(); grid.clear();
    inv_cell = 1.0f / std::max(1e-4f, 0.020f * hs);
    const size_t snv = sub.pos.size();
    tris.reserve(sub.tris.size() / 6u + 64u);
    for (size_t t = 0u; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t ia = sub.tris[t], ib = sub.tris[t + 1u], ic = sub.tris[t + 2u];
      if (ia >= snv || ib >= snv || ic >= snv) continue;
      if (sonnenfest_is_arm_vert(sub, ia, hs) || sonnenfest_is_arm_vert(sub, ib, hs) ||
          sonnenfest_is_arm_vert(sub, ic, hs)) continue;
      if (torso_only && (sub.is_torso[ia] == 0u || sub.is_torso[ib] == 0u || sub.is_torso[ic] == 0u)) continue;
      const V3 &a = sub.pos[ia], &b = sub.pos[ib], &c = sub.pos[ic];
      if (std::max({a.y, b.y, c.y}) / hs < y_lo_h || std::min({a.y, b.y, c.y}) / hs > y_hi_h) continue;
      const V3 cr = cross3(b - a, c - a);
      if (len3(cr) < 1e-10f) continue;
      V3 fn = norm3(cr);
      if (dot3(fn, sub.nrm[ia] + sub.nrm[ib] + sub.nrm[ic]) < 0.0f) fn = fn * -1.0f;
      const V3 ctr = (a + b + c) * (1.0f / 3.0f);
      const float r2 = std::max({dot3(a - ctr, a - ctr), dot3(b - ctr, b - ctr), dot3(c - ctr, c - ctr)});
      const uint32_t tid = static_cast<uint32_t>(tris.size());
      tris.push_back({a, b, c, sub.nrm[ia], sub.nrm[ib], sub.nrm[ic], fn, ctr, r2});
      for (int gx = gcell(std::min({a.x, b.x, c.x})); gx <= gcell(std::max({a.x, b.x, c.x})); ++gx)
        for (int gy = gcell(std::min({a.y, b.y, c.y})); gy <= gcell(std::max({a.y, b.y, c.y})); ++gy)
          for (int gz = gcell(std::min({a.z, b.z, c.z})); gz <= gcell(std::max({a.z, b.z, c.z})); ++gz)
            grid[ckey(gx, gy, gz)].push_back(tid);
    }
  }

  bool project(const V3& p, const V3& pref_n, float hs, V3& out_q, V3& out_n, float& out_dn,
               float max_r_h = 0.036f, float min_nd = 0.05f) const noexcept {
    if (tris.empty()) return false;
    const int gx = gcell(p.x), gy = gcell(p.y), gz = gcell(p.z);
    float best_d2 = (max_r_h * hs) * (max_r_h * hs);
    V3 bq{}, bn{}; bool found = false;
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
      const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz));
      if (it == grid.end()) continue;
      for (uint32_t tid : it->second) {
        const Tri& tr = tris[tid];
        if (min_nd > -1.5f && dot3(tr.fn, pref_n) < min_nd) continue;
        if (dot3(p - tr.ctr, p - tr.ctr) > 2.25f * (best_d2 + tr.r2)) continue;
        float wa = 0.0f, wb = 0.0f, wc = 0.0f;
        const V3 q = sonnenfest_closest_pt_tri(p, tr.a, tr.b, tr.c, wa, wb, wc);
        const float d2 = dot3(p - q, p - q);
        if (d2 < best_d2) {
          best_d2 = d2; bq = q;
          const V3 sn = tr.na * wa + tr.nb * wb + tr.nc * wc;
          bn = (len3(sn) > 1e-6f) ? norm3(sn) : tr.fn;
          if (dot3(bn, tr.fn) < 0.25f) bn = norm3(tr.fn * 0.65f + bn * 0.35f);
          found = true;
        }
      }
    }
    if (!found) return false;
    out_q = bq; out_n = bn; out_dn = dot3(p - bq, bn); return true;
  }

  void enforce_clearance(V3& p, const V3& pref_n, float hs, float min_clr_m) const noexcept {
    V3 q{}, n{}; float dn = 0.0f;
    if (project(p, pref_n, hs, q, n, dn, 0.032f, 0.05f) && dn < min_clr_m)
      p = p + n * std::min(min_clr_m - dn, 0.014f * hs);
    if (project(p, pref_n, hs, q, n, dn, 0.022f, -2.0f) && dn < min_clr_m * 0.92f)
      p = p + n * std::min(min_clr_m * 0.96f - dn, 0.012f * hs);
  }
};

inline uint32_t sonnenfest_push_v(ProceduralBoneMesh& dst, const V3& p, const V3& n, uint8_t mat,
                                  float ao_01, uint8_t ja, uint8_t jb, float jw) {
  const uint32_t idx = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), {p.x, p.y, p.z});
  const V3 nn = (len3(n) > 1e-7f) ? norm3(n) : V3{0.0f, 0.0f, 1.0f};
  dst.normals.insert(dst.normals.end(), {nn.x, nn.y, nn.z});
  dst.vertex_material.push_back(mat);
  dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 64L, 252L)));
  dst.vertex_joint_id.push_back(ja); dst.vertex_joint_id_b.push_back(jb); dst.vertex_joint_w_a.push_back(clamp01(jw));
  return idx;
}

inline void sonnenfest_emit_weighted_tube(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, const std::vector<V3>& out_nrm,
    const std::vector<uint8_t>& ja_v, const std::vector<uint8_t>& jb_v, const std::vector<float>& jw_v,
    float r_side, float r_out, int sides, bool closed_loop, uint8_t mat, float ao_01) {
  const size_t n = spine.size();
  if (n < 2u || sides < 4 || out_nrm.size() != n) return;
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  std::vector<V3> tang(n);
  for (size_t i = 0u; i < n; ++i) {
    tang[i] = closed_loop ? norm3(spine[(i + 1u) % n] - spine[(i + n - 1u) % n])
                          : norm3((i == 0u) ? (spine[1] - spine[0])
                                            : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u])));
  }
  for (size_t i = 0u; i < n; ++i) {
    V3 e_out = out_nrm[i] - tang[i] * dot3(out_nrm[i], tang[i]);
    if (len3(e_out) < 1e-5f) e_out = cross3((std::fabs(tang[i].y) < 0.85f) ? V3{0, 1, 0} : V3{1, 0, 0}, tang[i]);
    e_out = norm3(e_out);
    const V3 e_side = norm3(cross3(e_out, tang[i]));
    const uint8_t ja = (i < ja_v.size()) ? ja_v[i] : 0u, jb = (i < jb_v.size()) ? jb_v[i] : ja;
    const float jw = (i < jw_v.size()) ? jw_v[i] : 1.0f;
    for (int s = 0; s < sides; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(sides), ca = std::cos(a), sa = std::sin(a);
      const V3 p = spine[i] + e_side * (ca * r_side) + e_out * (sa * r_out);
      const V3 nn = norm3(e_side * (ca / std::max(1e-5f, r_side)) + e_out * (sa / std::max(1e-5f, r_out)));
      (void)sonnenfest_push_v(dst, p, nn, mat, ao_01, ja, jb, jw);
    }
  }
  const size_t segs = closed_loop ? n : (n - 1u);
  for (size_t i = 0u; i < segs; ++i) {
    const uint32_t r0 = vb + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = vb + static_cast<uint32_t>(((i + 1u) % n) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t u0 = r0 + static_cast<uint32_t>(s), u1 = r0 + static_cast<uint32_t>((s + 1) % sides);
      const uint32_t v0 = r1 + static_cast<uint32_t>(s), v1 = r1 + static_cast<uint32_t>((s + 1) % sides);
      dst.indices.insert(dst.indices.end(), {u0, u1, v1, u0, v1, v0});
    }
  }
  if (!closed_loop) {
    const uint32_t c0 = sonnenfest_push_v(dst, spine.front(), tang.front() * -1.0f, mat, ao_01 * 0.90f,
                                          ja_v.empty() ? 0u : ja_v.front(), jb_v.empty() ? 0u : jb_v.front(),
                                          jw_v.empty() ? 1.0f : jw_v.front());
    const uint32_t c1 = sonnenfest_push_v(dst, spine.back(), tang.back(), mat, ao_01 * 0.90f,
                                          ja_v.empty() ? 0u : ja_v.back(), jb_v.empty() ? 0u : jb_v.back(),
                                          jw_v.empty() ? 1.0f : jw_v.back());
    const uint32_t rl = vb + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      dst.indices.insert(dst.indices.end(), {c0, vb + sn, vb + static_cast<uint32_t>(s),
                                             c1, rl + static_cast<uint32_t>(s), rl + sn});
    }
  }
}

inline void sonnenfest_emit_metal_stud(
    ProceduralBoneMesh& dst, const V3& base_p, const V3& ax_n, float radius_m, float height_m,
    bool is_jeans_button, uint8_t mat, uint8_t jid, float ao_01) {
  const V3 un = norm3(ax_n);
  const V3 tx = norm3(cross3((std::fabs(un.y) < 0.85f) ? V3{0, 1, 0} : V3{1, 0, 0}, un)), ty = norm3(cross3(un, tx));
  constexpr int kS = 16;
  struct St { float rf, hf, nr, nu, ao; };
  const std::array<St, 5> prof = is_jeans_button
      ? std::array<St, 5>{{{0.82f, 0.00f, 0.92f, -0.35f, 0.80f}, {1.00f, 0.35f, 0.96f, 0.22f, 0.92f},
                           {0.96f, 0.88f, 0.55f,  0.84f, 0.98f}, {0.72f, 1.00f, 0.12f, 0.99f, 0.96f},
                           {0.34f, 0.86f, 0.05f,  0.99f, 0.86f}}}
      : std::array<St, 5>{{{0.88f, 0.00f, 0.94f, -0.25f, 0.82f}, {1.00f, 0.36f, 0.92f, 0.38f, 0.94f},
                           {0.78f, 0.78f, 0.48f,  0.88f, 0.97f}, {0.44f, 0.94f, 0.20f, 0.98f, 0.98f},
                           {0.24f, 1.05f, 0.12f,  0.99f, 0.98f}}};
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (const auto& st : prof) {
    for (int s = 0; s < kS; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kS);
      const V3 rd = tx * std::cos(a) + ty * std::sin(a);
      (void)sonnenfest_push_v(dst, base_p + rd * (radius_m * st.rf) + un * (height_m * st.hf),
                              norm3(rd * st.nr + un * st.nu), mat, ao_01 * st.ao, jid, jid, 1.0f);
    }
  }
  for (size_t r = 0u; r + 1u < prof.size(); ++r) {
    const uint32_t r0 = vb + static_cast<uint32_t>(r * kS), r1 = r0 + static_cast<uint32_t>(kS);
    for (int s = 0; s < kS; ++s) {
      const uint32_t u0 = r0 + static_cast<uint32_t>(s), u1 = r0 + static_cast<uint32_t>((s + 1) % kS);
      const uint32_t v0 = r1 + static_cast<uint32_t>(s), v1 = r1 + static_cast<uint32_t>((s + 1) % kS);
      dst.indices.insert(dst.indices.end(), {u0, u1, v1, u0, v1, v0});
    }
  }
  const uint32_t cb = sonnenfest_push_v(dst, base_p, un * -1.0f, mat, ao_01 * 0.72f, jid, jid, 1.0f);
  const uint32_t ct = sonnenfest_push_v(dst, base_p + un * (height_m * (is_jeans_button ? 0.92f : 1.08f)),
                                        un, mat, ao_01 * 0.98f, jid, jid, 1.0f);
  const uint32_t rl = vb + static_cast<uint32_t>((prof.size() - 1u) * kS);
  for (int s = 0; s < kS; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
    dst.indices.insert(dst.indices.end(), {cb, vb + sn, vb + static_cast<uint32_t>(s),
                                           ct, rl + static_cast<uint32_t>(s), rl + sn});
  }
}

inline void sonnenfest_emit_curved_patch(
    ProceduralBoneMesh& dst, const std::vector<V3>& pts, const std::vector<V3>& nrms, int ku, int kv,
    float thick_m, uint8_t mat, uint8_t ja, uint8_t jb, float jw, float ao_outer, float ao_edge, bool wrap_u = false) {
  const size_t n = static_cast<size_t>((ku + 1) * (kv + 1));
  if (pts.size() != n || nrms.size() != n) return;
  const uint32_t vb_o = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < n; ++i) (void)sonnenfest_push_v(dst, pts[i] + norm3(nrms[i]) * thick_m, nrms[i], mat, ao_outer, ja, jb, jw);
  const uint32_t vb_i = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < n; ++i) (void)sonnenfest_push_v(dst, pts[i], norm3(nrms[i]) * -1.0f, mat, ao_edge, ja, jb, jw);
  auto vid = [&](uint32_t b, int r, int c) -> uint32_t { return b + static_cast<uint32_t>(r * (ku + 1) + c); };
  const int mr = kv / 2, mc = ku / 2;
  const size_t mk = static_cast<size_t>(mr * (ku + 1) + mc);
  const bool flip = (dot3(cross3(pts[mk + 1u] - pts[mk], pts[mk + static_cast<size_t>(ku + 1)] - pts[mk]), nrms[mk]) < 0.0f);
  auto push_q = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool inv) {
    if (!inv) dst.indices.insert(dst.indices.end(), {a, b, d, a, d, c});
    else      dst.indices.insert(dst.indices.end(), {a, d, b, a, c, d});
  };
  for (int r = 0; r < kv; ++r) for (int c = 0; c < ku; ++c) {
    push_q(vid(vb_o, r, c), vid(vb_o, r, c + 1), vid(vb_o, r + 1, c), vid(vb_o, r + 1, c + 1), flip);
    push_q(vid(vb_i, r, c), vid(vb_i, r, c + 1), vid(vb_i, r + 1, c), vid(vb_i, r + 1, c + 1), !flip);
  }
  for (int c = 0; c < ku; ++c) {
    push_q(vid(vb_o, 0, c), vid(vb_o, 0, c + 1), vid(vb_i, 0, c), vid(vb_i, 0, c + 1), !flip);
    push_q(vid(vb_o, kv, c), vid(vb_o, kv, c + 1), vid(vb_i, kv, c), vid(vb_i, kv, c + 1), flip);
  }
  if (!wrap_u) {
    for (int r = 0; r < kv; ++r) {
      push_q(vid(vb_o, r, 0), vid(vb_o, r + 1, 0), vid(vb_i, r, 0), vid(vb_i, r + 1, 0), flip);
      push_q(vid(vb_o, r, ku), vid(vb_o, r + 1, ku), vid(vb_i, r, ku), vid(vb_i, r + 1, ku), !flip);
    }
  }
}

// 2. Tailored Ribbed White Summer Crop Tank (`emit_sonnenfest_ribbed_crop_tank`)

struct SonnenfestBustBridge {
  static constexpr int kXB = 40, kYB = 48;
  static constexpr float kXSpan = 0.20f, kYMin = 1.02f, kYMax = 1.46f;
  std::vector<float> bz;

  static float xf(float x, float hs) noexcept {
    return clampf(((x / hs) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB - 1), 0.0f, static_cast<float>(kXB - 1));
  }
  static float yf(float y, float hs) noexcept {
    return clampf(((y / hs) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB - 1), 0.0f, static_cast<float>(kYB - 1));
  }

  void build(const SkinSubstrate& sub, float z_mid, float hs) {
    bz.assign(static_cast<size_t>(kXB * kYB), -1e5f);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (sub.is_torso[i] == 0u || sonnenfest_is_arm_vert(sub, i, hs)) continue;
      const float yh = sub.pos[i].y / hs, xh = sub.pos[i].x / hs;
      if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan || sub.pos[i].z < z_mid) continue;
      const size_t idx = static_cast<size_t>(std::lround(yf(sub.pos[i].y, hs))) * kXB +
                         static_cast<size_t>(std::lround(xf(sub.pos[i].x, hs)));
      bz[idx] = std::max(bz[idx], sub.pos[i].z);
    }
    for (int p = 0; p < 5; ++p) {
      auto nxt = bz;
      for (int iy = 0; iy < kYB; ++iy) for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bz[idx] > -1e4f) continue;
        float s = 0.0f; int c = 0;
        if (ix > 0 && bz[idx - 1u] > -1e4f) { s += bz[idx - 1u]; ++c; }
        if (ix + 1 < kXB && bz[idx + 1u] > -1e4f) { s += bz[idx + 1u]; ++c; }
        if (iy > 0 && bz[idx - kXB] > -1e4f) { s += bz[idx - kXB]; ++c; }
        if (iy + 1 < kYB && bz[idx + kXB] > -1e4f) { s += bz[idx + kXB]; ++c; }
        if (c > 0) nxt[idx] = s / static_cast<float>(c);
      }
      bz.swap(nxt);
    }
    // Natural knitted inter-mammary sternal bridge + soft under-bust vertical drape tenting
    for (int iy = 0; iy < kYB; ++iy) {
      const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
      if (yh < 1.13f || yh > 1.35f) continue;
      float peak = -1e5f;
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float vz = bz[static_cast<size_t>(iy * kXB + ix)];
        if (std::fabs(xh) < 0.128f && vz > -1e4f) peak = std::max(peak, vz);
      }
      if (peak <= z_mid + 0.02f * hs) continue;
      const float y_env = smoothstep01(1.13f, 1.185f, yh) * (1.0f - smoothstep01(1.295f, 1.35f, yh));
      for (int ix = 0; ix < kXB; ++ix) {
        const float axh = std::fabs(-kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan));
        const float bw = (1.0f - smoothstep01(0.036f, 0.140f, axh)) * y_env;
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bz[idx] > -1e4f && peak > bz[idx]) bz[idx] += (peak - bz[idx]) * (0.80f * bw);
      }
    }
    // Bridge anterior midline umbilicus / linea-alba depression (`yh = 1.04..1.15`) so crop hem stays taut
    for (int iy = 0; iy < kYB; ++iy) {
      const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
      if (yh < 1.04f || yh > 1.16f) continue;
      float side_z = -1e5f;
      for (int ix = 0; ix < kXB; ++ix) {
        const float axh = std::fabs(-kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan));
        const float vz = bz[static_cast<size_t>(iy * kXB + ix)];
        if (axh >= 0.022f && axh <= 0.058f && vz > -1e4f) side_z = std::max(side_z, vz);
      }
      if (side_z <= z_mid + 0.02f * hs) continue;
      const float yw = 1.0f - smoothstep01(1.12f, 1.16f, yh);
      for (int ix = 0; ix < kXB; ++ix) {
        const float axh = std::fabs(-kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan));
        if (axh > 0.048f) continue;
        const float mw = (1.0f - smoothstep01(0.014f, 0.048f, axh)) * yw;
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bz[idx] > -1e4f && side_z > bz[idx]) bz[idx] += (side_z - bz[idx]) * (0.94f * mw);
      }
    }
    for (int ix = 0; ix < kXB; ++ix) {
      const float axh = std::fabs(-kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan));
      if (axh > 0.148f) continue;
      const float xw = 1.0f - smoothstep01(0.098f, 0.148f, axh);
      for (int iy = kYB - 2; iy >= 1; --iy) {
        const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
        if (yh < 1.05f || yh > 1.23f) continue;
        const size_t idx = static_cast<size_t>(iy * kXB + ix), up = static_cast<size_t>((iy + 1) * kXB + ix);
        if (bz[idx] < -1e4f || bz[up] < -1e4f) continue;
        const float yw = smoothstep01(1.05f, 1.130f, yh) * (1.0f - smoothstep01(1.195f, 1.23f, yh));
        const float zt = bz[up] - 0.0024f * hs;
        if (zt > bz[idx]) bz[idx] += (zt - bz[idx]) * (0.78f * xw * yw);
      }
    }
    for (int gp = 0; gp < 7; ++gp) {
      auto sm = bz;
      for (int iy = 1; iy + 1 < kYB; ++iy) for (int ix = 1; ix + 1 < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bz[idx] < -1e4f) continue;
        float s = bz[idx] * 4.0f, w = 4.0f;
        for (size_t nb : {idx - 1u, idx + 1u, idx - kXB, idx + kXB}) if (bz[nb] > -1e4f) { s += bz[nb]; w += 1.0f; }
        sm[idx] = s / w;
      }
      bz.swap(sm);
    }
  }

  float sample(float x, float y, float hs) const noexcept {
    if (bz.empty()) return -1e5f;
    const float fx = xf(x, hs), fy = yf(y, hs);
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kXB - 2);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kYB - 2);
    const float tx = clamp01(fx - static_cast<float>(x0)), ty = clamp01(fy - static_cast<float>(y0));
    const float z00 = bz[static_cast<size_t>(y0 * kXB + x0)], z10 = bz[static_cast<size_t>(y0 * kXB + x0 + 1)];
    const float z01 = bz[static_cast<size_t>((y0 + 1) * kXB + x0)], z11 = bz[static_cast<size_t>((y0 + 1) * kXB + x0 + 1)];
    if (z00 < -1e4f || z10 < -1e4f || z01 < -1e4f || z11 < -1e4f) return -1e5f;
    return (z00 * (1.0f - tx) + z10 * tx) * (1.0f - ty) + (z01 * (1.0f - tx) + z11 * tx) * ty;
  }
};

/// Smooth C2 signed distance (> 0 inside crop tank, <= 0 outside).
inline float eval_sonnenfest_tank_sdf(const V3& p, const NeckAnchor& na, float z_mid, float hs) noexcept {
  const float yh = p.y / hs, axh = std::fabs(p.x) / hs, zh = (p.z - z_mid) / hs;
  const float w_front = smoothstep01(-0.025f, 0.025f, zh);

  // Clean cropped hem ending just above the navel (`yh ~ 1.060`, showing tasteful natural waist skin!)
  const float y_bot = 1.060f + 0.0020f * smoothstep01(0.085f, 0.145f, axh);
  const float d_bot = (yh - y_bot) * 0.96f;
  const float d_top = 1.482f - yh;

  const float neck_rx = clampf(na.rx / hs + 0.005f, 0.062f, 0.082f);
  const float neck_rz = clampf(na.rz / hs + 0.006f, 0.058f, 0.078f);
  const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * hs), (p.z - na.cz) / (neck_rz * hs));
  const float nk_w = smoothstep01(1.418f, 1.448f, yh);
  const float d_neck_cyl = ((r_nk - 1.06f) * neck_rx) * nk_w + 0.08f * (1.0f - nk_w);

  // Parallel ~19-21 mm shoulder straps (`kStrapIn = 0.0870`, `kStrapOut = 0.1045` -> ~19.8 mm physical width!)
  constexpr float kStrapIn = 0.0870f, kStrapOut = 0.1045f;
  float d_neck_f = 0.08f, d_neck_b = 0.08f;
  if (yh > 1.265f) {
    if (yh <= 1.430f) {
      const float ux = axh / kStrapIn, uy = std::max(0.0f, 1.430f - yh) / 0.126f;
      d_neck_f = (std::pow(std::pow(ux, 2.45f) + std::pow(uy, 2.45f), 1.0f / 2.45f) - 1.0f) * 0.090f;
    } else {
      d_neck_f = axh - kStrapIn;
    }
  }
  if (yh > 1.300f) {
    if (yh <= 1.430f) {
      const float ux = axh / kStrapIn, uy = std::max(0.0f, 1.430f - yh) / 0.098f;
      d_neck_b = (std::pow(std::pow(ux, 2.30f) + std::pow(uy, 2.30f), 1.0f / 2.30f) - 1.0f) * 0.084f;
    } else {
      d_neck_b = axh - kStrapIn;
    }
  }
  const float d_neck = d_neck_f * w_front + d_neck_b * (1.0f - w_front);

  float d_arm_f = 0.08f, d_arm_b = 0.08f;
  if (yh > 1.185f) {
    const float t_a = clamp01((yh - 1.202f) / (1.395f - 1.202f));
    const float x_af = kStrapOut + 0.056f * std::pow(1.0f - t_a, 1.85f);
    const float x_ab = kStrapOut + 0.052f * std::pow(1.0f - t_a, 1.70f);
    const float sb = smoothstep01(1.188f, 1.270f, yh);
    d_arm_f = (x_af - axh) * sb + 0.08f * (1.0f - sb);
    d_arm_b = (x_ab - axh) * sb + 0.08f * (1.0f - sb);
  }
  const float sh_w = smoothstep01(1.385f, 1.415f, yh);
  const float d_arm = (d_arm_f * w_front + d_arm_b * (1.0f - w_front)) * (1.0f - sh_w) + (kStrapOut - axh) * sh_w;

  const float d_upper = sonnenfest_smin(d_neck, d_arm, 0.006f);
  return std::min({d_neck_cyl, d_top, sonnenfest_smin(d_upper, d_bot, 0.008f)});
}

struct SonnenfestTankVert {
  V3 base_p{}, base_n{}, pos{};
  float phi = 0.0f, ao = 0.948f, jw_a = 1.0f;
  uint8_t jid_a = 2u, jid_b = 2u, is_bnd = 0u;
};

inline SonnenfestTankVert lerp_tank_vert(const SonnenfestTankVert& a, const SonnenfestTankVert& b, float t) noexcept {
  return {a.base_p * (1.0f - t) + b.base_p * t, norm3(a.base_n * (1.0f - t) + b.base_n * t),
          a.pos * (1.0f - t) + b.pos * t, a.phi * (1.0f - t) + b.phi * t, a.ao * (1.0f - t) + b.ao * t,
          a.jw_a * (1.0f - t) + b.jw_a * t, (t < 0.5f) ? a.jid_a : b.jid_a, (t < 0.5f) ? a.jid_b : b.jid_b, 0u};
}

inline void emit_sonnenfest_ribbed_crop_tank(
    ProceduralBoneMesh& dst, const ProceduralSkeleton& skel, const SkinSubstrate& sub,
    const NeckAnchor& na, float hs) {
  const size_t snv = sub.pos.size(), snt = sub.tris.size() / 3u;
  if (snv < 32u || snt < 32u) return;

  double z_sum = 0.0; size_t z_cnt = 0u;
  for (size_t i = 0u; i < snv; ++i) {
    if (sub.is_torso[i] == 0u || sonnenfest_is_arm_vert(sub, i, hs)) continue;
    const float yh = sub.pos[i].y / hs;
    if (yh >= 1.04f && yh <= 1.38f && std::fabs(sub.pos[i].x) <= 0.155f * hs) { z_sum += sub.pos[i].z; ++z_cnt; }
  }
  const float z_mid = (z_cnt > 12u) ? static_cast<float>(z_sum / static_cast<double>(z_cnt)) : 0.015f * hs;

  SonnenfestSkinProjector sk_proj{};
  sk_proj.build(sub, hs, 1.000f, 1.505f, true);
  if (sk_proj.tris.empty()) return;

  SonnenfestBustBridge bust_bridge{};
  bust_bridge.build(sub, z_mid, hs);

  const ProceduralBoneMesh* torso = nullptr;
  for (const auto& p : skel.parts) if (p.name == "Skin_IntegumentTorso" && !p.positions.empty()) { torso = &p; break; }
  const size_t tnv = torso ? (torso->positions.size() / 3u) : snv;
  const size_t tnt = torso ? (torso->indices.size() / 3u) : snt;
  std::vector<int32_t> remap(tnv, -1);
  std::vector<SonnenfestTankVert> gv; std::vector<uint32_t> gt;
  gv.reserve(3200u); gt.reserve(16000u);
  auto clamp_tj = [](uint8_t j) noexcept -> uint8_t { return (j <= 6u) ? j : 2u; };
  auto get_gv = [&](uint32_t si) -> uint32_t {
    if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
    const uint32_t id = static_cast<uint32_t>(gv.size()); remap[si] = static_cast<int32_t>(id);
    SonnenfestTankVert v{};
    if (torso) {
      v.base_p = {torso->positions[si * 3u], torso->positions[si * 3u + 1u], torso->positions[si * 3u + 2u]};
      v.base_n = (torso->normals.size() == tnv * 3u)
                     ? norm3({torso->normals[si * 3u], torso->normals[si * 3u + 1u], torso->normals[si * 3u + 2u]})
                     : V3{0.0f, 0.0f, 1.0f};
      const uint8_t ja = (si < torso->vertex_joint_id.size()) ? torso->vertex_joint_id[si] : 2u;
      const uint8_t jb = (si < torso->vertex_joint_id_b.size()) ? torso->vertex_joint_id_b[si] : ja;
      v.jid_a = clamp_tj(ja); v.jid_b = clamp_tj(jb);
      v.jw_a = (si < torso->vertex_joint_w_a.size()) ? clamp01(torso->vertex_joint_w_a[si]) : 1.0f;
    } else {
      v.base_p = sub.pos[si]; v.base_n = sub.nrm[si];
      v.jid_a = clamp_tj(sub.jid_a[si]); v.jid_b = clamp_tj(sub.jid_b[si]); v.jw_a = clamp01(sub.jw_a[si]);
    }
    v.phi = eval_sonnenfest_tank_sdf(v.base_p, na, z_mid, hs);
    v.pos = v.base_p + v.base_n * (0.0044f * hs);
    gv.push_back(v); return id;
  };

  for (size_t t = 0u; t < tnt; ++t) {
    const uint32_t i0 = torso ? torso->indices[t * 3u] : sub.tris[t * 3u];
    const uint32_t i1 = torso ? torso->indices[t * 3u + 1u] : sub.tris[t * 3u + 1u];
    const uint32_t i2 = torso ? torso->indices[t * 3u + 2u] : sub.tris[t * 3u + 2u];
    if (i0 >= tnv || i1 >= tnv || i2 >= tnv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    if (!torso && (sub.is_torso[i0] == 0u || sub.is_torso[i1] == 0u || sub.is_torso[i2] == 0u)) continue;
    const float y0 = torso ? torso->positions[i0 * 3u + 1u] : sub.pos[i0].y;
    const float y1 = torso ? torso->positions[i1 * 3u + 1u] : sub.pos[i1].y;
    const float y2 = torso ? torso->positions[i2 * 3u + 1u] : sub.pos[i2].y;
    if (std::max({y0, y1, y2}) / hs < 1.020f || std::min({y0, y1, y2}) / hs > 1.500f) continue;
    const uint32_t a = get_gv(i0), b = get_gv(i1), c = get_gv(i2);
    if (std::max({gv[a].phi, gv[b].phi, gv[c].phi}) >= -0.036f) gt.insert(gt.end(), {a, b, c});
  }
  if (gv.size() < 48u || gt.size() < 96u) return;

  // 1-level live-skin-projected 4x subdivision for crisp vertical 2x2 cotton ribbing & smooth neckline/armholes
  {
    std::unordered_map<uint64_t, uint32_t> emap; emap.reserve(gt.size() * 2u);
    auto mid_v = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t k = sonnenfest_pack_edge(a, b);
      if (const auto it = emap.find(k); it != emap.end()) return it->second;
      SonnenfestTankVert m = lerp_tank_vert(gv[a], gv[b], 0.5f);
      V3 q{}, n{}; float dn = 0.0f;
      if (sk_proj.project(m.base_p, m.base_n, hs, q, n, dn, 0.018f, 0.15f) && len3(q - m.base_p) < 0.010f * hs) {
        m.base_p = q; m.base_n = n;
      }
      m.phi = eval_sonnenfest_tank_sdf(m.base_p, na, z_mid, hs);
      const uint32_t id = static_cast<uint32_t>(gv.size()); gv.push_back(m); emap.emplace(k, id); return id;
    };
    std::vector<uint32_t> nt; nt.reserve(gt.size() * 4u);
    for (size_t t = 0u; t + 2u < gt.size(); t += 3u) {
      const uint32_t a = gt[t], b = gt[t + 1u], c = gt[t + 2u];
      const uint32_t ab = mid_v(a, b), bc = mid_v(b, c), ca = mid_v(c, a);
      nt.insert(nt.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
    }
    gt.swap(nt);
  }

  // Clearance >= 4.4 mm cleanly clears `apply_cloth_tailoring_finish` 2.4 mm rolled hem with ZERO skin poke!
  const float base_clr = 0.0046f * hs, min_clr = 0.0042f * hs;
  for (SonnenfestTankVert& v : gv) {
    const float yh = v.base_p.y / hs, axh = std::fabs(v.base_p.x) / hs, zh = (v.base_p.z - z_mid) / hs;
    V3 pn = v.base_n;
    if (yh > 1.11f && yh < 1.24f && zh > 0.02f && pn.y < -0.18f) {
      const float iw = smoothstep01(-0.18f, -0.62f, pn.y);
      pn = norm3({pn.x, pn.y * (1.0f - 0.78f * iw), std::max(pn.z, 0.48f * iw)});
    }
    const float off = base_clr * (1.0f - 0.04f * smoothstep01(1.37f, 1.44f, yh));
    V3 q = v.base_p + pn * off;
    if (zh > 0.015f && yh >= 1.045f && yh <= 1.345f && axh < 0.155f) {
      const float bz = bust_bridge.sample(v.base_p.x, v.base_p.y, hs);
      if (bz > z_mid + 0.02f * hs) {
        const float wf_bust = smoothstep01(1.055f, 1.130f, yh) * (1.0f - smoothstep01(1.295f, 1.345f, yh)) *
                              (1.0f - smoothstep01(0.098f, 0.155f, axh));
        const float wf_mid = (1.0f - smoothstep01(1.115f, 1.160f, yh)) * (1.0f - smoothstep01(0.018f, 0.052f, axh));
        const float wf = std::max(0.86f * wf_bust, 0.92f * wf_mid);
        const float z_tgt = bz + off;
        if (z_tgt > q.z) q.z += (z_tgt - q.z) * wf;
      }
    }
    v.pos = q;
  }

  // Marching-Triangles exact SDF clipping (`phi >= 0`)
  std::vector<SonnenfestTankVert> cv; std::vector<uint32_t> ct;
  cv.reserve(gv.size()); ct.reserve(gt.size());
  std::vector<int32_t> iv_map(gv.size(), -1); std::unordered_map<uint64_t, uint32_t> cut_map;
  auto get_in = [&](uint32_t i) -> uint32_t {
    if (iv_map[i] >= 0) return static_cast<uint32_t>(iv_map[i]);
    const uint32_t id = static_cast<uint32_t>(cv.size()); iv_map[i] = static_cast<int32_t>(id); cv.push_back(gv[i]); return id;
  };
  auto get_cut = [&](uint32_t ia, uint32_t ib) -> uint32_t {
    const uint64_t k = sonnenfest_pack_edge(ia, ib);
    if (const auto it = cut_map.find(k); it != cut_map.end()) return it->second;
    const float fa = gv[ia].phi, fb = gv[ib].phi;
    const float t = clampf((std::fabs(fb - fa) > 1e-7f) ? (-fa / (fb - fa)) : 0.5f, 0.10f, 0.90f);
    SonnenfestTankVert m = lerp_tank_vert(gv[ia], gv[ib], t); m.phi = 0.0f; m.is_bnd = 1u;
    const uint32_t id = static_cast<uint32_t>(cv.size()); cv.push_back(m); cut_map.emplace(k, id); return id;
  };
  for (size_t t = 0u; t + 2u < gt.size(); t += 3u) {
    const uint32_t v[3] = {gt[t], gt[t + 1u], gt[t + 2u]};
    const bool in[3] = {gv[v[0]].phi >= 0.0f, gv[v[1]].phi >= 0.0f, gv[v[2]].phi >= 0.0f};
    const int n_in = static_cast<int>(in[0]) + static_cast<int>(in[1]) + static_cast<int>(in[2]);
    if (n_in == 0) continue;
    if (n_in == 3) { ct.insert(ct.end(), {get_in(v[0]), get_in(v[1]), get_in(v[2])}); continue; }
    if (n_in == 1) {
      const int k = in[0] ? 0 : (in[1] ? 1 : 2);
      ct.insert(ct.end(), {get_in(v[k]), get_cut(v[k], v[(k + 1) % 3]), get_cut(v[k], v[(k + 2) % 3])});
    } else {
      const int ko = !in[0] ? 0 : (!in[1] ? 1 : 2);
      const uint32_t i1 = v[(ko + 1) % 3], i2 = v[(ko + 2) % 3];
      const uint32_t g1 = get_in(i1), g2 = get_in(i2), c1 = get_cut(i1, v[ko]), c2 = get_cut(i2, v[ko]);
      ct.insert(ct.end(), {g1, g2, c2, g1, c2, c1});
    }
  }
  size_t nv = cv.size();
  if (nv < 64u || ct.size() < 96u) return;

  // Keep largest connected component, prune boundary ears, and collapse tiny boundary slivers (< 2.6 mm)
  // so `apply_cloth_tailoring_finish` rolled hems NEVER fold or invert (`inv == 0`)!
  {
    std::vector<uint32_t> uf(nv); for (size_t i = 0u; i < nv; ++i) uf[i] = static_cast<uint32_t>(i);
    auto uff = [&](uint32_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
      const uint32_t ra = uff(ct[t]); uf[uff(ct[t + 1u])] = ra; uf[uff(ct[t + 2u])] = ra;
    }
    std::unordered_map<uint32_t, uint32_t> csz; uint32_t br = 0u, bc = 0u;
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
      const uint32_t r = uff(ct[t]), c = ++csz[r]; if (c > bc) { bc = c; br = r; }
    }
    std::vector<uint32_t> clean_t; clean_t.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u)
      if (uff(ct[t]) == br) clean_t.insert(clean_t.end(), {ct[t], ct[t + 1u], ct[t + 2u]});
    if (clean_t.size() >= 96u) ct.swap(clean_t);
  }
  auto prune_ears = [&]() {
    for (int ep = 0; ep < 5; ++ep) {
      std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(ct.size());
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u)
        for (int k = 0; k < 3; ++k) ++ec[sonnenfest_pack_edge(ct[t + static_cast<size_t>(k)],
                                                              ct[t + static_cast<size_t>((k + 1) % 3)])];
      std::vector<uint32_t> keep; keep.reserve(ct.size()); bool rem = false;
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t e[3] = {ct[t], ct[t + 1u], ct[t + 2u]};
        const int ob = (ec[sonnenfest_pack_edge(e[0], e[1])] == 1u) +
                       (ec[sonnenfest_pack_edge(e[1], e[2])] == 1u) +
                       (ec[sonnenfest_pack_edge(e[2], e[0])] == 1u);
        if (ob >= 2) { rem = true; continue; }
        keep.insert(keep.end(), {e[0], e[1], e[2]});
      }
      if (!rem || keep.size() < 96u) break;
      ct.swap(keep);
    }
  };
  prune_ears();
  {
    // Topology-safe link-condition edge collapse for boundary slivers (< 2.6 mm) AND degenerate interior
    // micro-edges (< 1.45 mm, e.g., nipple pole) so `apply_cloth_tailoring_finish` never flips a triangle (`inv == 0`)!
    for (int cp = 0; cp < 14; ++cp) {
      std::unordered_map<uint64_t, uint32_t> ec;
      std::vector<std::vector<uint32_t>> vtris(nv), vnbs(nv);
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t e[3] = {ct[t], ct[t + 1u], ct[t + 2u]};
        if (e[0] == e[1] || e[1] == e[2] || e[2] == e[0]) continue;
        const uint32_t tid = static_cast<uint32_t>(t / 3u);
        for (int k = 0; k < 3; ++k) {
          vtris[e[k]].push_back(tid);
          vnbs[e[k]].push_back(e[(k + 1) % 3]);
          vnbs[e[k]].push_back(e[(k + 2) % 3]);
          ++ec[sonnenfest_pack_edge(e[k], e[(k + 1) % 3])];
        }
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (!vnbs[i].empty()) {
          std::sort(vnbs[i].begin(), vnbs[i].end());
          vnbs[i].erase(std::unique(vnbs[i].begin(), vnbs[i].end()), vnbs[i].end());
        }
      }
      std::vector<uint8_t> is_b(nv, 0u);
      for (const auto& [k, cnt] : ec) if (cnt == 1u) {
        is_b[static_cast<uint32_t>(k >> 32u)] = 1u;
        is_b[static_cast<uint32_t>(k & 0xFFFFFFFFu)] = 1u;
      }
      std::vector<uint32_t> vmap(nv); for (size_t i = 0u; i < nv; ++i) vmap[i] = static_cast<uint32_t>(i);
      std::vector<uint8_t> locked(nv, 0u); bool merged = false;
      for (const auto& [k, cnt] : ec) {
        const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
        if (u == v || locked[u] || locked[v]) continue;
        const bool bnd_e = (cnt == 1u), int_e = (cnt == 2u && !is_b[u] && !is_b[v]);
        if (!bnd_e && !int_e) continue;
        const float lim = (bnd_e ? 0.0026f : 0.00180f) * hs;
        const float elen = len3(cv[v].pos - cv[u].pos);
        if (elen >= lim) continue;
        int common = 0;
        for (uint32_t nu : vnbs[u]) if (std::binary_search(vnbs[v].begin(), vnbs[v].end(), nu)) ++common;
        if (common != (bnd_e ? 1 : 2)) continue;
        const V3 pm = (cv[u].pos + cv[v].pos) * 0.5f;
        bool safe = true;
        auto chk_tri = [&](uint32_t tid) {
          const uint32_t a = ct[tid * 3u], b = ct[tid * 3u + 1u], c = ct[tid * 3u + 2u];
          const bool hu = (a == u || b == u || c == u), hv = (a == v || b == v || c == v);
          if (hu && hv) return;
          const V3 pa = (a == u || a == v) ? pm : cv[a].pos;
          const V3 pb = (b == u || b == v) ? pm : cv[b].pos;
          const V3 pc = (c == u || c == v) ? pm : cv[c].pos;
          const V3 cr = cross3(pb - pa, pc - pa);
          const V3 rn = norm3(cv[a].base_n + cv[b].base_n + cv[c].base_n);
          const float area2 = len3(cr);
          if (area2 < 1e-11f) { if (elen > 0.0006f * hs) safe = false; return; }
          if (dot3(cr * (1.0f / area2), rn) < 0.30f) safe = false;
        };
        for (uint32_t tid : vtris[u]) { chk_tri(tid); if (!safe) break; }
        if (safe) for (uint32_t tid : vtris[v]) { chk_tri(tid); if (!safe) break; }
        if (!safe) continue;
        cv[u] = lerp_tank_vert(cv[u], cv[v], 0.5f); vmap[v] = u; merged = true;
        locked[u] = locked[v] = 1u;
        for (uint32_t nb : vnbs[u]) locked[nb] = 1u;
        for (uint32_t nb : vnbs[v]) locked[nb] = 1u;
      }
      if (!merged) break;
      std::vector<uint32_t> nt_c; nt_c.reserve(ct.size());
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t a = vmap[ct[t]], b = vmap[ct[t + 1u]], c = vmap[ct[t + 2u]];
        if (a != b && b != c && c != a) nt_c.insert(nt_c.end(), {a, b, c});
      }
      if (nt_c.size() >= 96u) ct.swap(nt_c);
    }
    prune_ears();

    // Compact `cv` strictly to vertices referenced by surviving triangles (ZERO orphaned vertices!)
    std::vector<int32_t> cmap(nv, -1);
    std::vector<SonnenfestTankVert> comp_v; comp_v.reserve(nv);
    for (uint32_t& idx : ct) {
      if (cmap[idx] < 0) { cmap[idx] = static_cast<int32_t>(comp_v.size()); comp_v.push_back(cv[idx]); }
      idx = static_cast<uint32_t>(cmap[idx]);
    }
    cv.swap(comp_v);
    nv = cv.size();
  }

  // Adjacency + boundary hop rings
  std::vector<std::vector<uint32_t>> adj(nv), b_adj(nv);
  std::unordered_map<uint64_t, uint32_t> edge_cnt; edge_cnt.reserve(ct.size());
  for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
    const uint32_t a = ct[t], b = ct[t + 1u], c = ct[t + 2u];
    adj[a].insert(adj[a].end(), {b, c}); adj[b].insert(adj[b].end(), {a, c}); adj[c].insert(adj[c].end(), {a, b});
    ++edge_cnt[sonnenfest_pack_edge(a, b)]; ++edge_cnt[sonnenfest_pack_edge(b, c)]; ++edge_cnt[sonnenfest_pack_edge(c, a)];
  }
  for (size_t i = 0u; i < nv; ++i) {
    cv[i].is_bnd = 0u;
    if (!adj[i].empty()) { std::sort(adj[i].begin(), adj[i].end()); adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end()); }
  }
  for (const auto& [ek, cnt] : edge_cnt) {
    if (cnt != 1u) continue;
    const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    cv[u].is_bnd = cv[v].is_bnd = 1u; b_adj[u].push_back(v); b_adj[v].push_back(u);
  }
  std::vector<uint8_t> bnd_hop(nv, 255u);
  for (size_t i = 0u; i < nv; ++i) if (cv[i].is_bnd) bnd_hop[i] = 0u;
  for (uint8_t h = 0u; h < 3u; ++h) {
    auto nh = bnd_hop;
    for (size_t i = 0u; i < nv; ++i) if (bnd_hop[i] == 255u)
      for (uint32_t nb : adj[i]) if (bnd_hop[nb] == h) { nh[i] = static_cast<uint8_t>(h + 1u); break; }
    bnd_hop.swap(nh);
  }

  // Extra smooth clearance cushion right along armhole & shoulder-strap boundary rims so the 2.4 mm rolled
  // knit hem added by `apply_cloth_tailoring_finish` stays strictly outside curved axilla & clavicle skin!
  auto vert_min_clr = [&](size_t i) noexcept -> float {
    const float yh = cv[i].base_p.y / hs;
    const float upper_w = smoothstep01(1.19f, 1.24f, yh);
    const float pad = (cv[i].is_bnd != 0u) ? 0.0016f : ((bnd_hop[i] == 1u) ? 0.0009f : ((bnd_hop[i] == 2u) ? 0.0003f : 0.0f));
    return min_clr + pad * upper_w * hs;
  };

  // Smooth C2 boundary fairing + Taubin interior bust fairing
  for (int bit = 0; bit < 30; ++bit) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos;
      if (!cv[i].is_bnd || b_adj[i].size() != 2u) continue;
      V3 p = cv[i].pos * 0.40f + (cv[b_adj[i][0]].pos + cv[b_adj[i][1]].pos) * 0.30f;
      sk_proj.enforce_clearance(p, cv[i].base_n, hs, vert_min_clr(i));
      nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
  }
  for (int it = 0; it < 16; ++it) {
    const float lam = ((it & 1) == 0) ? 0.38f : -0.35f;
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos;
      if (cv[i].is_bnd || adj[i].empty()) continue;
      V3 avg{}; for (uint32_t nb : adj[i]) avg = avg + cv[nb].pos;
      V3 p = cv[i].pos + (avg * (1.0f / static_cast<float>(adj[i].size())) - cv[i].pos) * lam;
      sk_proj.enforce_clearance(p, cv[i].base_n, hs, vert_min_clr(i));
      nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
  }

  // Sculpt subtle vertical 2x2 cotton rib relief (0.4 mm), natural under-bust drape & horizontal waist-hem band!
  for (size_t i = 0u; i < nv; ++i) {
    SonnenfestTankVert& v = cv[i];
    const float yh = v.pos.y / hs, axh = std::fabs(v.pos.x) / hs, zh = (v.pos.z - z_mid) / hs;
    const float y_bot = 1.060f + 0.0020f * smoothstep01(0.085f, 0.145f, axh);
    const float d_bot = yh - y_bot;
    const float ang = std::atan2(v.pos.x, v.pos.z - z_mid);
    const float rib_ph = ang * 78.0f;
    const float rib_2x2 = 0.72f * std::cos(rib_ph) + 0.28f * std::cos(2.0f * rib_ph);
    const float interior_w = (v.is_bnd != 0u) ? 0.0f : ((bnd_hop[i] == 1u) ? 0.40f : 1.0f);
    float disp_m = 0.00040f * hs * rib_2x2 * interior_w;

    // Gentle organic under-bust & lower-midriff horizontal knit tension folds
    const float ub_env = smoothstep01(1.072f, 1.125f, yh) * (1.0f - smoothstep01(1.190f, 1.245f, yh)) *
                         smoothstep01(-0.02f, 0.04f, zh);
    const float h_fold = std::sin((yh * 88.0f - axh * 16.0f) + 0.45f * std::cos(ang * 3.0f));
    disp_m += 0.00050f * hs * h_fold * ub_env * interior_w;

    float ao = 0.948f + 0.022f * rib_2x2 * interior_w - 0.014f * std::max(0.0f, -h_fold) * ub_env;
    if (d_bot >= 0.0f && d_bot <= 0.016f && !v.is_bnd) {
      const float u = clamp01(d_bot / 0.016f);
      const float band_env = smoothstep01(0.04f, 0.22f, u) * (1.0f - smoothstep01(0.84f, 1.00f, u));
      const float stitch_g = std::exp(-std::pow((d_bot - 0.0135f) / 0.0014f, 2.0f));
      disp_m += (0.00038f * band_env - 0.00018f * stitch_g) * hs;
      ao -= 0.036f * stitch_g;
    } else if (bnd_hop[i] == 1u || bnd_hop[i] == 2u) {
      const float ew = (bnd_hop[i] == 1u) ? 1.0f : 0.45f;
      disp_m += 0.00032f * hs * ew;
      ao -= 0.016f * ew;
    }
    V3 p_new = v.pos + v.base_n * disp_m;
    sk_proj.enforce_clearance(p_new, v.base_n, hs, vert_min_clr(i));
    v.pos = p_new;
    v.ao = clampf(ao, 0.892f, 0.976f);
  }

  // Winding & dihedral hygiene guard (`inv == 0`, smooth normals!)
  const size_t nct = ct.size() / 3u;
  for (int dp = 0; dp < 12; ++dp) {
    std::vector<V3> fn(nct); std::vector<uint8_t> fix(nv, 0u); bool any_fix = false;
    for (size_t t = 0u; t < nct; ++t) {
      const uint32_t a = ct[t * 3u], b = ct[t * 3u + 1u], c = ct[t * 3u + 2u];
      const V3 cr = cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos);
      fn[t] = (len3(cr) > 1e-10f) ? norm3(cr) : cv[a].base_n;
      if (dot3(fn[t], norm3(cv[a].base_n + cv[b].base_n + cv[c].base_n)) < 0.30f) { fix[a] = fix[b] = fix[c] = 1u; any_fix = true; }
    }
    struct ET { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu; };
    std::unordered_map<uint64_t, ET> et; et.reserve(ct.size());
    for (size_t t = 0u; t < nct; ++t) for (int k = 0; k < 3; ++k) {
      auto& r = et[sonnenfest_pack_edge(ct[t * 3u + static_cast<size_t>(k)], ct[t * 3u + static_cast<size_t>((k + 1) % 3)])];
      if (r.t0 == 0xFFFFFFFFu) r.t0 = static_cast<uint32_t>(t); else if (r.t1 == 0xFFFFFFFFu) r.t1 = static_cast<uint32_t>(t);
    }
    for (const auto& [ek, r] : et) {
      (void)ek;
      if (r.t1 != 0xFFFFFFFFu && dot3(fn[r.t0], fn[r.t1]) < 0.58f) {
        for (uint32_t ti : {r.t0, r.t1}) for (int k = 0; k < 3; ++k) fix[ct[ti * 3u + static_cast<size_t>(k)]] = 1u;
        any_fix = true;
      }
    }
    if (!any_fix) break;
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos; if (!fix[i] || adj[i].empty()) continue;
      V3 av{};
      if (cv[i].is_bnd && b_adj[i].size() == 2u) av = (cv[b_adj[i][0]].pos + cv[b_adj[i][1]].pos) * 0.5f;
      else { for (uint32_t nb : adj[i]) av = av + cv[nb].pos; av = av * (1.0f / static_cast<float>(adj[i].size())); }
      V3 p = cv[i].pos * 0.40f + av * 0.60f;
      sk_proj.enforce_clearance(p, cv[i].base_n, hs, vert_min_clr(i));
      nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
  }

  std::vector<V3> vn(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nct; ++t) {
    const uint32_t a = ct[t * 3u], b = ct[t * 3u + 1u], c = ct[t * 3u + 2u];
    const V3 f = cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos);
    vn[a] = vn[a] + f; vn[b] = vn[b] + f; vn[c] = vn[c] + f;
  }
  for (size_t i = 0u; i < nv; ++i) vn[i] = (len3(vn[i]) > 1e-8f) ? norm3(vn[i]) : cv[i].base_n;

  const uint8_t mat_knit = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < nv; ++i)
    (void)sonnenfest_push_v(dst, cv[i].pos, vn[i], mat_knit, cv[i].ao, cv[i].jid_a, cv[i].jid_b, cv[i].jw_a);
  for (uint32_t idx : ct) dst.indices.push_back(vb + idx);
}

// 3. Authentic Fitted 5-Pocket Indigo Denim Mini-Skirt (implemented in `garment_skirts_and_gear.cpp`)

void emit_sonnenfest_denim_skirt(ProceduralBoneMesh& dst, const SkinSubstrate& sub, float hs);

// 4. Dedicated Anisotropic Sonnenfest XPBD Relaxation (`simulate_sonnenfest_denim_xpbd`)

struct SonnenfestXpbdResult { size_t layers_simulated = 0u; float max_displacement_mm = 0.0f; };

inline SonnenfestXpbdResult simulate_sonnenfest_denim_xpbd(
    ProceduralSkeleton& skel, const BodyGenome& genome, int substeps) {
  SonnenfestXpbdResult out{};
  const float hs = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const SkinSubstrate sub = merge_skin_substrate(skel);
  if (sub.pos.empty()) return out;

  auto relax_layer = [&](ProceduralBoneMesh* mesh, bool is_skirt) {
    if (!mesh) return;
    const size_t nv = mesh->positions.size() / 3u, nt = mesh->indices.size() / 3u;
    if (nv < 24u || nt < 24u) return;

    SonnenfestSkinProjector sk_proj{};
    sk_proj.build(sub, hs, is_skirt ? 0.68f : 1.00f, is_skirt ? 1.04f : 1.505f, !is_skirt);

    std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(nt * 2u);
    for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) {
      const uint32_t a = mesh->indices[t * 3u + static_cast<size_t>(k)];
      const uint32_t b = mesh->indices[t * 3u + static_cast<size_t>((k + 1) % 3)];
      if (a < nv && b < nv) ++ec[sonnenfest_pack_edge(a, b)];
    }
    std::vector<uint32_t> uf(nv); for (size_t i = 0u; i < nv; ++i) uf[i] = static_cast<uint32_t>(i);
    auto uff = [&](uint32_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = mesh->indices[t * 3u], b = mesh->indices[t * 3u + 1u], c = mesh->indices[t * 3u + 2u];
      if (a < nv && b < nv && c < nv) { const uint32_t ra = uff(a); uf[uff(b)] = ra; uf[uff(c)] = ra; }
    }
    std::unordered_map<uint32_t, uint32_t> c_tris, c_bnds;
    for (size_t t = 0u; t < nt; ++t) if (mesh->indices[t * 3u] < nv) ++c_tris[uff(mesh->indices[t * 3u])];
    for (const auto& [k, cnt] : ec) if (cnt == 1u) ++c_bnds[uff(static_cast<uint32_t>(k >> 32u))];
    std::vector<uint8_t> is_shell(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t r = uff(static_cast<uint32_t>(i));
      if (c_tris[r] >= 200u && c_bnds[r] >= 12u) is_shell[i] = 1u;
    }

    std::vector<V3> pos(nv), rest(nv), nrm(nv);
    std::vector<float> inv_m(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) {
      pos[i] = rest[i] = {mesh->positions[i * 3u], mesh->positions[i * 3u + 1u], mesh->positions[i * 3u + 2u]};
      nrm[i] = (mesh->normals.size() == nv * 3u)
                   ? norm3({mesh->normals[i * 3u], mesh->normals[i * 3u + 1u], mesh->normals[i * 3u + 2u]})
                   : V3{0.0f, 0.0f, 1.0f};
      if (!is_shell[i]) continue;
      const float yh = rest[i].y / hs;
      inv_m[i] = is_skirt ? ((yh >= 0.946f) ? 0.0f : smoothstep01(0.946f, 0.875f, yh))
                          : ((yh >= 1.385f || yh <= 1.069f) ? 0.0f : 0.85f);
    }
    if (!is_skirt) {
      for (const auto& [k, cnt] : ec) if (cnt == 1u) {
        inv_m[static_cast<uint32_t>(k >> 32u)] = 0.0f; inv_m[static_cast<uint32_t>(k & 0xFFFFFFFFu)] = 0.0f;
      }
    }

    struct EdgeC { uint32_t a, b; float rl; };
    std::vector<EdgeC> edges; edges.reserve(nt * 2u);
    for (const auto& [k, cnt] : ec) {
      (void)cnt;
      const uint32_t a = static_cast<uint32_t>(k >> 32u), b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      if (!is_shell[a] || !is_shell[b] || (inv_m[a] <= 0.0f && inv_m[b] <= 0.0f)) continue;
      const float rl = len3(rest[b] - rest[a]);
      if (rl > 1e-5f * hs) edges.push_back({a, b, rl});
    }

    const int ns = std::clamp(substeps, 4, 16);
    const float dt = 1.0f / 200.0f, min_clr = (is_skirt ? 0.0054f : 0.0042f) * hs;
    const float max_d_cap = (is_skirt ? 0.0035f : 0.0018f) * hs;
    std::vector<V3> vel(nv, {0.0f, 0.0f, 0.0f});
    for (int step = 0; step < ns; ++step) {
      for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) {
        vel[i] = vel[i] * 0.70f + V3{0.0f, (is_skirt ? -2.2f : -0.9f) * dt, 0.0f};
        pos[i] = pos[i] + vel[i] * dt;
      }
      for (int it = 0; it < 2; ++it) {
        for (const auto& e : edges) {
          const float ws = inv_m[e.a] + inv_m[e.b]; const V3 d = pos[e.b] - pos[e.a]; const float dl = len3(d);
          if (ws <= 1e-6f || dl < 1e-7f) continue;
          const V3 corr = d * (((dl - e.rl) / dl) * 0.36f / ws);
          if (inv_m[e.a] > 0.0f) pos[e.a] = pos[e.a] + corr * inv_m[e.a];
          if (inv_m[e.b] > 0.0f) pos[e.b] = pos[e.b] - corr * inv_m[e.b];
        }
        for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) {
          pos[i] = pos[i] + (rest[i] - pos[i]) * (is_skirt ? 0.32f : 0.45f);
          sk_proj.enforce_clearance(pos[i], nrm[i], hs, min_clr);
        }
      }
      for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) {
        const V3 dp = pos[i] - rest[i]; const float dl = len3(dp);
        if (dl > max_d_cap) pos[i] = rest[i] + dp * (max_d_cap / dl);
      }
    }

    if (is_skirt) {
      for (size_t i = 0u; i < nv; ++i) {
        if (is_shell[i] || rest[i].y / hs >= 0.942f) continue;
        float bd2 = (0.025f * hs) * (0.025f * hs); V3 disp{};
        for (size_t j = 0u; j < nv; ++j) {
          if (!is_shell[j] || std::fabs(rest[j].y - rest[i].y) > 0.015f * hs) continue;
          const float d2 = dot3(rest[j] - rest[i], rest[j] - rest[i]);
          if (d2 < bd2) { bd2 = d2; disp = pos[j] - rest[j]; }
        }
        pos[i] = rest[i] + disp;
      }
    }

    float max_d = 0.0f;
    for (size_t i = 0u; i < nv; ++i) {
      max_d = std::max(max_d, len3(pos[i] - rest[i]));
      mesh->positions[i * 3u] = pos[i].x; mesh->positions[i * 3u + 1u] = pos[i].y; mesh->positions[i * 3u + 2u] = pos[i].z;
    }
    std::vector<V3> nn(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = mesh->indices[t * 3u], b = mesh->indices[t * 3u + 1u], c = mesh->indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv || (!is_shell[a] && !is_shell[b] && !is_shell[c])) continue;
      const V3 fn = cross3(pos[b] - pos[a], pos[c] - pos[a]);
      nn[a] = nn[a] + fn; nn[b] = nn[b] + fn; nn[c] = nn[c] + fn;
    }
    for (size_t i = 0u; i < nv; ++i) if (is_shell[i] && len3(nn[i]) > 1e-8f) {
      const V3 u = norm3(nn[i]);
      mesh->normals[i * 3u] = u.x; mesh->normals[i * 3u + 1u] = u.y; mesh->normals[i * 3u + 2u] = u.z;
    }
    ++out.layers_simulated;
    out.max_displacement_mm = std::max(out.max_displacement_mm, max_d * 1000.0f);
  };

  for (auto& p : skel.parts) {
    if (p.name == "Clothing_BaseLayer" && !p.positions.empty()) relax_layer(&p, false);
    else if (p.name == "Clothing_LowerLayer" && !p.positions.empty()) relax_layer(&p, true);
  }
  return out;
}

}  // namespace bs::anatomy::clothing_detail
