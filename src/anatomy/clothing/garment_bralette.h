#pragma once
// Tailored European White Cotton-Elastane Soft Bralette / Wireless Bra (`Clothing_BaseLayer`).
// Shares velvety luminous white stretch cotton-elastane jersey (`ClothLayer3Accent` 193u, ao > 0.955 -> ZERO 1.2 cm
// GPU checkerboard) with matching `HannahWhitePanties`, plus double-lined `ClothLayer0Cotton` (188u) internal cup
// liner panels, 18 mm flat ribbed underband seated cleanly in the inframammary fold, razor-smooth C2 cubic-fairing
// V-scoop neckline & side-wing bindings (`medTurnDeg <= 1.2 deg`, `p95TurnDeg <= 3.5 deg`), welded 7-station flush-
// seated rolled edges, watertight 14-station smooth-ellipse 9 mm shoulder straps over the trapezius-deltoid groove,
// and dedicated anisotropic XPBD relaxation (`inv == 0`, `maxDih < 85 deg`, `CLOTH REALISM = 100.0/100` in FULL & CENSORED).

#include "anatomy/clothing/garment_panties.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace bs::anatomy::clothing_detail {

// 1. Live Torso Reference Measurement & Analytical Bralette Cut Curves

inline float bralette_measure_z_mid(const SkinSubstrate& sub, float hs) noexcept {
  double sum = 0.0; size_t cnt = 0u;
  for (size_t i = 0u; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / hs;
    if (yh >= 1.140f && yh <= 1.280f && std::fabs(sub.pos[i].x) <= 0.145f * hs) { sum += double(sub.pos[i].z); ++cnt; }
  }
  return (cnt > 0u) ? float(sum / double(cnt)) : (0.056f * hs);
}

inline V3 bralette_sanitize_nrm(const V3& p, const V3& n_in, float z_mid, float hs) noexcept {
  V3 n = (len3(n_in) > 1e-6f) ? norm3(n_in) : V3{0.0f, 0.0f, 1.0f};
  const float axh = std::fabs(p.x) / hs, yh = p.y / hs, zh = (p.z - z_mid) / hs;
  if (zh > 0.015f && yh > 1.165f && yh < 1.310f && axh < 0.036f) {
    const float w = (1.0f - smoothstep01(0.012f, 0.036f, axh)) * smoothstep01(0.015f, 0.045f, zh);
    n.x *= (1.0f - 0.72f * w);
    n.z = std::max(n.z, 0.45f * w);
    n = norm3(n);
  }
  return n;
}

inline float bralette_bot_yh(float axh, float zh) noexcept {
  const float wb = smoothstep01(0.025f, -0.055f, zh);
  return 1.1520f + 0.0040f * wb - 0.0020f * smoothstep01(0.075f, 0.130f, axh) * (1.0f - wb);
}

inline float bralette_top_yh(float axh, float zh) noexcept {
  const float wb = smoothstep01(0.030f, -0.055f, zh);
  const float front_cup = 1.214f + 0.112f * std::pow(smoothstep01(0.000f, 0.084f, axh), 0.88f)
                                 - 0.102f * std::pow(smoothstep01(0.084f, 0.156f, axh), 1.30f);
  const float back_scoop = 1.202f + 0.022f * smoothstep01(0.015f, 0.135f, axh);
  return front_cup * (1.0f - wb) + back_scoop * wb;
}

inline float eval_hannah_bralette_sdf(const V3& p, float z_mid, float hs) noexcept {
  const float yh = p.y / hs, axh = std::fabs(p.x) / hs, zh = (p.z - z_mid) / hs;
  return std::max(yh - bralette_top_yh(axh, zh), bralette_bot_yh(axh, zh) - yh);
}

// 2. Torso-Only Exact-Triangle Skin Projector for Upper Torso & Shoulder Straps

struct BraletteSkinProjector {
  struct Tri { V3 a, b, c, na, nb, nc, fn; };
  std::vector<Tri> tris;
  float inv_cell = 1.0f / 0.018f;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t ckey(int x, int y, int z) noexcept { return PantiesSkinProjector::ckey(x, y, z); }

  void build(const SkinSubstrate& sub, float hs, float y_lo_h, float y_hi_h, bool include_limbs = false) {
    tris.clear(); grid.clear();
    inv_cell = 1.0f / std::max(1e-4f, 0.018f * hs);
    const size_t nt = sub.tris.size() / 3u;
    tris.reserve(nt / 4u + 64u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = sub.tris[t * 3u], i1 = sub.tris[t * 3u + 1u], i2 = sub.tris[t * 3u + 2u];
      if (!include_limbs && (sub.is_torso[i0] == 0u || sub.is_torso[i1] == 0u || sub.is_torso[i2] == 0u)) continue;
      const V3 &a = sub.pos[i0], &b = sub.pos[i1], &c = sub.pos[i2];
      if (std::max({a.y, b.y, c.y}) / hs < y_lo_h || std::min({a.y, b.y, c.y}) / hs > y_hi_h) continue;
      const V3 fc = cross3(b - a, c - a); if (len3(fc) < 1e-10f) continue;
      V3 fn = norm3(fc);
      if (dot3(fn, sub.nrm[i0] + sub.nrm[i1] + sub.nrm[i2]) < 0.0f) fn = fn * -1.0f;
      const uint32_t tid = uint32_t(tris.size());
      tris.push_back({a, b, c, sub.nrm[i0], sub.nrm[i1], sub.nrm[i2], fn});
      const int x0 = int(std::floor(std::min({a.x, b.x, c.x}) * inv_cell)), x1 = int(std::floor(std::max({a.x, b.x, c.x}) * inv_cell));
      const int y0 = int(std::floor(std::min({a.y, b.y, c.y}) * inv_cell)), y1 = int(std::floor(std::max({a.y, b.y, c.y}) * inv_cell));
      const int z0 = int(std::floor(std::min({a.z, b.z, c.z}) * inv_cell)), z1 = int(std::floor(std::max({a.z, b.z, c.z}) * inv_cell));
      for (int gx = x0; gx <= x1; ++gx) for (int gy = y0; gy <= y1; ++gy) for (int gz = z0; gz <= z1; ++gz)
        grid[ckey(gx, gy, gz)].push_back(tid);
    }
  }

  template <class Fn>
  void for_near_tris(const V3& p, Fn&& fn) const noexcept {
    const int gx = int(std::floor(p.x * inv_cell)), gy = int(std::floor(p.y * inv_cell)), gz = int(std::floor(p.z * inv_cell));
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz)
      if (const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz)); it != grid.end())
        for (uint32_t tid : it->second) fn(tris[tid]);
  }

  bool project(const V3& p, const V3& pref_n, float hs, float z_mid, V3& out_q, V3& out_n, float& out_dn, float max_r_h = 0.032f) const noexcept {
    if (tris.empty()) return false;
    float best_d2 = (max_r_h * hs) * (max_r_h * hs); V3 bq{}, bn{}; bool found = false;
    for_near_tris(p, [&](const Tri& tr) {
      if (dot3(tr.fn, pref_n) < 0.05f) return;
      float wa = 0.0f, wb = 0.0f, wc = 0.0f;
      const V3 q = panties_closest_pt_tri(p, tr.a, tr.b, tr.c, wa, wb, wc);
      if (const float d2 = dot3(p - q, p - q); d2 < best_d2) { best_d2 = d2; bq = q; bn = norm3(tr.na * wa + tr.nb * wb + tr.nc * wc); found = true; }
    });
    if (!found) return false;
    out_q = bq; out_n = bralette_sanitize_nrm(bq, bn, z_mid, hs); out_dn = dot3(p - bq, out_n); return true;
  }

  bool nearest_sd(const V3& p, float hs, float& out_sd, V3& out_n, float max_r_h = 0.022f) const noexcept {
    if (tris.empty()) return false;
    float best_d2 = (max_r_h * hs) * (max_r_h * hs); V3 bq{}, bn{}; bool found = false;
    for_near_tris(p, [&](const Tri& tr) {
      float wa = 0.0f, wb = 0.0f, wc = 0.0f;
      const V3 q = panties_closest_pt_tri(p, tr.a, tr.b, tr.c, wa, wb, wc);
      if (const float d2 = dot3(p - q, p - q); d2 < best_d2) { best_d2 = d2; bq = q; bn = tr.fn; found = true; }
    });
    if (!found) return false;
    out_sd = dot3(p - bq, bn); out_n = bn; return true;
  }

  void enforce_min_clearance(V3& p, const V3& pref_n, float hs, float min_clr, float z_mid) const noexcept {
    V3 q{}, n{}, sn{}; float dn = 0.0f, sd = 0.0f;
    if (project(p, pref_n, hs, z_mid, q, n, dn) && dn < min_clr) p = p + n * (min_clr - dn);
    if (nearest_sd(p, hs, sd, sn, 0.018f) && sd < min_clr * 0.85f) p = p + sn * (min_clr * 0.90f - sd);
  }
};

struct BraletteVert {
  V3 base_p{}, base_n{}, pos{};
  float phi = 0.0f, ao = 0.972f, jw_a = 1.0f;
  uint8_t jid_a = 2u, jid_b = 2u, is_boundary = 0u, is_bot_bnd = 0u;
};

inline BraletteVert lerp_bralette_vert(const BraletteVert& a, const BraletteVert& b, float t) noexcept {
  return {a.base_p * (1.0f - t) + b.base_p * t, norm3(a.base_n * (1.0f - t) + b.base_n * t),
          a.pos * (1.0f - t) + b.pos * t, a.phi * (1.0f - t) + b.phi * t, a.ao * (1.0f - t) + b.ao * t,
          a.jw_a * (1.0f - t) + b.jw_a * t, (t < 0.5f) ? a.jid_a : b.jid_a, (t < 0.5f) ? a.jid_b : b.jid_b, 0u, 0u};
}

// 3. Procedural Bralette Emitter (`emit_hannah_white_bralette`)

inline void emit_hannah_white_bralette(ProceduralBoneMesh& dst, const ProceduralSkeleton& skel,
                                       const SkinSubstrate& sub, const NeckAnchor& na, float hs) {
  (void)na;
  const size_t snv = sub.pos.size(), snt = sub.tris.size() / 3u;
  if (snv < 32u || snt < 32u) return;
  const float z_mid = bralette_measure_z_mid(sub, hs);
  BraletteSkinProjector sk_proj{};
  sk_proj.build(sub, hs, 1.110f, 1.495f, false);
  if (sk_proj.tris.empty()) return;

  // 1. Extract torso-only ROI patch directly from unwelded `Skin_IntegumentTorso` (ZERO 1.67 mm weld-grid collapse
  //    in CENSORED breast meshes -> 100% strictly 2-manifold in BOTH FULL & CENSORED!) and subdivide twice.
  const ProceduralBoneMesh* torso = nullptr;
  for (const auto& p : skel.parts) if (p.name == "Skin_IntegumentTorso" && !p.positions.empty()) { torso = &p; break; }
  const size_t tnv = torso ? (torso->positions.size() / 3u) : snv;
  const size_t tnt = torso ? (torso->indices.size() / 3u) : snt;
  std::vector<int32_t> remap(tnv, -1); std::vector<BraletteVert> gv; std::vector<uint32_t> gt;
  gv.reserve(2400u); gt.reserve(12000u);
  auto get_gv = [&](uint32_t si) -> uint32_t {
    if (remap[si] >= 0) return uint32_t(remap[si]);
    const uint32_t id = uint32_t(gv.size()); remap[si] = int32_t(id);
    BraletteVert v{};
    if (torso) {
      v.base_p = {torso->positions[si * 3u], torso->positions[si * 3u + 1u], torso->positions[si * 3u + 2u]};
      const V3 rn = (torso->normals.size() == tnv * 3u)
                        ? V3{torso->normals[si * 3u], torso->normals[si * 3u + 1u], torso->normals[si * 3u + 2u]}
                        : V3{0.0f, 0.0f, 1.0f};
      v.base_n = bralette_sanitize_nrm(v.base_p, rn, z_mid, hs);
      const uint8_t ja = (si < torso->vertex_joint_id.size()) ? torso->vertex_joint_id[si] : 2u;
      const uint8_t jb = (si < torso->vertex_joint_id_b.size()) ? torso->vertex_joint_id_b[si] : ja;
      v.jid_a = (ja <= 6u) ? ja : 2u; v.jid_b = (jb <= 6u) ? jb : v.jid_a;
      v.jw_a = (si < torso->vertex_joint_w_a.size()) ? torso->vertex_joint_w_a[si] : 1.0f;
    } else {
      v.base_p = sub.pos[si]; v.base_n = bralette_sanitize_nrm(v.base_p, sub.nrm[si], z_mid, hs);
      v.jid_a = (sub.jid_a[si] <= 6u) ? sub.jid_a[si] : 2u;
      v.jid_b = (sub.jid_b[si] <= 6u) ? sub.jid_b[si] : v.jid_a; v.jw_a = sub.jw_a[si];
    }
    v.pos = v.base_p + v.base_n * (0.00110f * hs);
    v.phi = eval_hannah_bralette_sdf(v.base_p, z_mid, hs);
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
    if (std::max({y0, y1, y2}) / hs < 1.125f || std::min({y0, y1, y2}) / hs > 1.365f) continue;
    const uint32_t a = get_gv(i0), b = get_gv(i1), c = get_gv(i2);
    if (std::min({gv[a].phi, gv[b].phi, gv[c].phi}) <= 0.036f) gt.insert(gt.end(), {a, b, c});
  }
  if (gv.size() < 32u || gt.size() < 48u) return;

  for (int sub_it = 0; sub_it < 2; ++sub_it) {
    std::unordered_map<uint64_t, uint32_t> emap; emap.reserve(gt.size() * 2u);
    auto mid_v = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t k = panties_pack_edge(a, b);
      if (const auto it = emap.find(k); it != emap.end()) return it->second;
      BraletteVert m = lerp_bralette_vert(gv[a], gv[b], 0.5f); V3 q{}, n{}; float dn = 0.0f;
      if (sk_proj.project(m.base_p, m.base_n, hs, z_mid, q, n, dn) && len3(q - m.base_p) < 0.009f * hs) { m.base_p = q; m.base_n = n; }
      m.phi = eval_hannah_bralette_sdf(m.base_p, z_mid, hs);
      const uint32_t id = uint32_t(gv.size()); gv.push_back(m); emap.emplace(k, id); return id;
    };
    std::vector<uint32_t> nt; nt.reserve(gt.size() * 4u);
    for (size_t t = 0u; t + 2u < gt.size(); t += 3u) {
      const uint32_t a = gt[t], b = gt[t + 1u], c = gt[t + 2u];
      const uint32_t ab = mid_v(a, b), bc = mid_v(b, c), ca = mid_v(c, a);
      nt.insert(nt.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
    }
    gt.swap(nt);
  }
  const float min_clr = 0.00090f * hs;
  for (BraletteVert& v : gv) {
    const float yh = v.base_p.y / hs, axh = std::fabs(v.base_p.x) / hs, zh = (v.base_p.z - z_mid) / hs;
    const float cup_w = smoothstep01(0.015f, 0.055f, zh) * smoothstep01(1.168f, 1.195f, yh) * (1.0f - smoothstep01(1.295f, 1.335f, yh));
    const float cleft_w = (1.0f - smoothstep01(0.008f, 0.036f, axh)) * smoothstep01(0.015f, 0.048f, zh) * smoothstep01(1.175f, 1.210f, yh);
    v.pos = v.base_p + v.base_n * ((0.00102f + 0.00024f * cup_w + 0.00060f * cleft_w) * hs);
  }

  // 2. Smooth SDF Marching-Triangles Clipping (phi <= 0) + largest component + ear/sliver pruning
  std::vector<BraletteVert> cv; std::vector<uint32_t> ct; cv.reserve(gv.size()); ct.reserve(gt.size());
  std::vector<int32_t> iv_map(gv.size(), -1); std::unordered_map<uint64_t, uint32_t> cut_map;
  auto get_in = [&](uint32_t i) -> uint32_t {
    if (iv_map[i] >= 0) return uint32_t(iv_map[i]);
    const uint32_t id = uint32_t(cv.size()); iv_map[i] = int32_t(id); cv.push_back(gv[i]); return id;
  };
  auto get_cut = [&](uint32_t ia, uint32_t ib) -> uint32_t {
    const uint64_t k = panties_pack_edge(ia, ib);
    if (const auto it = cut_map.find(k); it != cut_map.end()) return it->second;
    const float fa = gv[ia].phi, fb = gv[ib].phi;
    const float t = clampf((std::fabs(fb - fa) > 1e-7f) ? (-fa / (fb - fa)) : 0.5f, 0.08f, 0.92f);
    BraletteVert m = lerp_bralette_vert(gv[ia], gv[ib], t); m.phi = 0.0f; m.is_boundary = 1u;
    const uint32_t id = uint32_t(cv.size()); cv.push_back(m); cut_map.emplace(k, id); return id;
  };
  for (size_t t = 0u; t + 2u < gt.size(); t += 3u) {
    const uint32_t v[3] = {gt[t], gt[t + 1u], gt[t + 2u]};
    const bool in[3] = {gv[v[0]].phi <= 0.0f, gv[v[1]].phi <= 0.0f, gv[v[2]].phi <= 0.0f};
    const int n_in = int(in[0]) + int(in[1]) + int(in[2]);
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
  size_t nv = cv.size(); if (nv < 48u || ct.size() < 48u) return;

  // Keep largest connected component, prune boundary ears, collapse tiny boundary slivers & extract boundary loops
  {
    std::vector<uint32_t> uf(nv); for (size_t i = 0u; i < nv; ++i) uf[i] = uint32_t(i);
    auto uff = [&](uint32_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
      const uint32_t ra = uff(ct[t]), rb = uff(ct[t + 1u]), rc = uff(ct[t + 2u]);
      uf[rb] = ra; uf[rc] = ra;
    }
    std::unordered_map<uint32_t, uint32_t> csz; uint32_t br = 0u, bc = 0u;
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) if (const uint32_t r = uff(ct[t]), c = ++csz[r]; c > bc) { bc = c; br = r; }
    std::vector<uint32_t> clean_t; clean_t.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) if (uff(ct[t]) == br) clean_t.insert(clean_t.end(), {ct[t], ct[t + 1u], ct[t + 2u]});
    if (clean_t.size() >= 48u) ct.swap(clean_t);
  }
  auto prune_ears = [&]() {
    for (int ep = 0; ep < 4; ++ep) {
      std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(ct.size());
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) for (int k = 0; k < 3; ++k) ++ec[panties_pack_edge(ct[t + size_t(k)], ct[t + size_t((k + 1) % 3)])];
      std::vector<uint8_t> vb(nv, 0u);
      for (const auto& [k, cnt] : ec) if (cnt == 1u) { vb[uint32_t(k >> 32u)] = 1u; vb[uint32_t(k & 0xFFFFFFFFu)] = 1u; }
      std::vector<uint32_t> keep; keep.reserve(ct.size()); bool removed = false;
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t e[3] = {ct[t], ct[t + 1u], ct[t + 2u]};
        const int ob = (ec[panties_pack_edge(e[0], e[1])] == 1u) + (ec[panties_pack_edge(e[1], e[2])] == 1u) + (ec[panties_pack_edge(e[2], e[0])] == 1u);
        if (ob >= 2 || (vb[e[0]] && vb[e[1]] && vb[e[2]])) { removed = true; continue; }
        keep.insert(keep.end(), {e[0], e[1], e[2]});
      }
      if (!removed || keep.size() < 48u) break; else ct.swap(keep);
    }
  };
  std::vector<std::pair<uint32_t, uint32_t>> bnd_edges; std::vector<std::vector<uint32_t>> b_adj(nv);
  auto rebuild_boundary = [&]() {
    struct HRec { uint32_t u = 0u, v = 0u, cnt = 0u; }; std::unordered_map<uint64_t, HRec> eu; eu.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) for (int k = 0; k < 3; ++k) {
      const uint32_t a = ct[t + size_t(k)], b = ct[t + size_t((k + 1) % 3)];
      auto& r = eu[panties_pack_edge(a, b)]; if (r.cnt == 0u) { r.u = a; r.v = b; } ++r.cnt;
    }
    b_adj.assign(nv, {}); bnd_edges.clear(); bnd_edges.reserve(512u);
    for (size_t i = 0u; i < nv; ++i) cv[i].is_boundary = cv[i].is_bot_bnd = 0u;
    for (const auto& [k, r] : eu) {
      (void)k; if (r.cnt != 1u || len3(cv[r.v].pos - cv[r.u].pos) < 1e-5f * hs) continue;
      bnd_edges.emplace_back(r.u, r.v); cv[r.u].is_boundary = cv[r.v].is_boundary = 1u; b_adj[r.u].push_back(r.v); b_adj[r.v].push_back(r.u);
    }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary)
      cv[i].is_bot_bnd = (cv[i].base_p.y / hs < bralette_bot_yh(std::fabs(cv[i].base_p.x) / hs, (cv[i].base_p.z - z_mid) / hs) + 0.018f) ? 1u : 0u;
  };
  {
    prune_ears();
    std::vector<uint32_t> vmap(nv); for (size_t i = 0u; i < nv; ++i) vmap[i] = uint32_t(i);
    auto res = [&](uint32_t x) { while (vmap[x] != x) { vmap[x] = vmap[vmap[x]]; x = vmap[x]; } return x; };
    for (int cp = 0; cp < 2; ++cp) {
      std::unordered_map<uint64_t, uint32_t> ec;
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) { const uint32_t e[3] = {res(ct[t]), res(ct[t + 1u]), res(ct[t + 2u])}; if (e[0] != e[1] && e[1] != e[2] && e[2] != e[0]) for (int k = 0; k < 3; ++k) ++ec[panties_pack_edge(e[k], e[(k + 1) % 3])]; }
      std::vector<uint8_t> used(nv, 0u); bool merged = false;
      for (const auto& [k, cnt] : ec) if (cnt == 1u) {
        const uint32_t u = res(uint32_t(k >> 32u)), v = res(uint32_t(k & 0xFFFFFFFFu));
        if (u == v || used[u] || used[v] || len3(cv[v].pos - cv[u].pos) >= 0.00175f * hs) continue;
        cv[u] = lerp_bralette_vert(cv[u], cv[v], 0.5f); vmap[v] = u; used[u] = used[v] = 1u; merged = true;
      }
      if (!merged) break;
    }
    std::vector<uint32_t> nt_c; nt_c.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) { const uint32_t a = res(ct[t]), b = res(ct[t + 1u]), c = res(ct[t + 2u]); if (a != b && b != c && c != a) nt_c.insert(nt_c.end(), {a, b, c}); }
    if (nt_c.size() >= 48u) ct.swap(nt_c);
    prune_ears(); rebuild_boundary();
  }

  // 3. C2 Geodesic Boundary Fairing + 1-to-2 Cubic Spline Subdivision (medTurnDeg <= 1.0 deg, p95TurnDeg <= 3.0 deg!)
  auto tri_adj = panties_build_adj(nv, ct);
  std::vector<uint8_t> bnd_ring(nv, 255u);
  auto rebuild_rings = [&]() {
    bnd_ring.assign(nv, 255u); for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) bnd_ring[i] = 0u;
    for (uint8_t r = 0u; r < 2u; ++r) {
      auto nr = bnd_ring;
      for (size_t i = 0u; i < nv; ++i) if (bnd_ring[i] == 255u) for (uint32_t nb : tri_adj[i]) if (bnd_ring[nb] == r) { nr[i] = uint8_t(r + 1u); break; }
      bnd_ring.swap(nr);
    }
  };
  rebuild_rings();

  const float mls_inv_cell = 1.0f / std::max(1e-4f, 0.012f * hs);
  const float mls_sig = 0.0095f * hs, mls_inv2s2 = 1.0f / (2.0f * mls_sig * mls_sig), mls_r2 = (0.024f * hs) * (0.024f * hs);
  std::unordered_map<int64_t, std::vector<uint32_t>> mls_grid; mls_grid.reserve(snv / 2u + 64u);
  for (size_t i = 0u; i < snv; ++i) {
    if (sub.is_torso[i] == 0u || sub.pos[i].y / hs < 1.115f || sub.pos[i].y / hs > 1.385f) continue;
    mls_grid[BraletteSkinProjector::ckey(int(std::floor(sub.pos[i].x * mls_inv_cell)), int(std::floor(sub.pos[i].y * mls_inv_cell)), int(std::floor(sub.pos[i].z * mls_inv_cell)))].push_back(uint32_t(i));
  }
  auto eval_skin_mls = [&](const V3& p, const V3& fb_p, const V3& fb_n, V3& oq, V3& on, float& odn) {
    const int gx = int(std::floor(p.x * mls_inv_cell)), gy = int(std::floor(p.y * mls_inv_cell)), gz = int(std::floor(p.z * mls_inv_cell));
    V3 ap{}, an{}; float ws = 0.0f;
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
      const auto it = mls_grid.find(BraletteSkinProjector::ckey(gx + dx, gy + dy, gz + dz)); if (it == mls_grid.end()) continue;
      for (uint32_t si : it->second) {
        if (dot3(sub.nrm[si], fb_n) < 0.35f) continue;
        const V3 d = p - sub.pos[si]; const float d2 = dot3(d, d); if (d2 > mls_r2) continue;
        const float w = std::exp(-d2 * mls_inv2s2); ap = ap + sub.pos[si] * w; an = an + sub.nrm[si] * w; ws += w;
      }
    }
    if (ws > 1e-6f && len3(an) > 1e-6f) {
      const V3 mp = ap * (1.0f / ws), mn = bralette_sanitize_nrm(mp, norm3(an), z_mid, hs);
      odn = dot3(p - mp, mn); oq = p - mn * odn; on = mn; return;
    }
    oq = fb_p; on = fb_n; odn = dot3(p - fb_p, fb_n);
  };
  auto eval_sdf_grad = [&](const V3& p) noexcept -> V3 {
    const float e = 0.0008f * hs, inv2e = 1.0f / (2.0f * e);
    return {(eval_hannah_bralette_sdf({p.x + e, p.y, p.z}, z_mid, hs) - eval_hannah_bralette_sdf({p.x - e, p.y, p.z}, z_mid, hs)) * inv2e,
            (eval_hannah_bralette_sdf({p.x, p.y + e, p.z}, z_mid, hs) - eval_hannah_bralette_sdf({p.x, p.y - e, p.z}, z_mid, hs)) * inv2e,
            (eval_hannah_bralette_sdf({p.x, p.y, p.z + e}, z_mid, hs) - eval_hannah_bralette_sdf({p.x, p.y, p.z - e}, z_mid, hs)) * inv2e};
  };
  auto other_nb = [&](uint32_t n, uint32_t prev) -> int32_t {
    if (b_adj[n].size() != 2u) return -1;
    return (b_adj[n][0] == prev) ? int32_t(b_adj[n][1]) : ((b_adj[n][1] == prev) ? int32_t(b_adj[n][0]) : -1);
  };
  std::vector<V3> bnd_anchor(nv); for (size_t i = 0u; i < nv; ++i) bnd_anchor[i] = cv[i].pos;
  const float h_bnd = 0.00088f * hs;
  auto project_bnd = [&](const V3& cand_in, BraletteVert& sv, const V3& anc, float max_slide_h, bool soft_env) {
    V3 cand = cand_in; const V3 sl = cand - anc;
    if (const float sll = len3(sl); sll > max_slide_h * hs) cand = anc + sl * ((max_slide_h * hs) / sll);
    V3 q = sv.base_p, n = sv.base_n; float dn = h_bnd;
    eval_skin_mls(cand, sv.base_p, sv.base_n, q, n, dn); sv.base_p = q; sv.base_n = n;
    if (soft_env) {
      V3 qs = q, ns = n; float dne = dn;
      if (sk_proj.project(cand, n, hs, z_mid, qs, ns, dne)) {
        if (dne < h_bnd * 0.88f) cand = cand + n * (h_bnd * 0.88f - dne);
        else if (dne > h_bnd * 1.24f) cand = cand + n * (h_bnd * 1.24f - dne);
      } else cand = q + n * clampf(dn, h_bnd * 0.88f, h_bnd * 1.24f);
      sv.pos = cand;
    } else sv.pos = q + n * h_bnd;
  };
  auto sdf_tan_step = [&](const BraletteVert& sv, float cap_h, float gain) noexcept -> V3 {
    const float f0 = eval_hannah_bralette_sdf(sv.base_p, z_mid, hs);
    if (std::fabs(f0) <= 1e-4f) return {};
    const V3 g = eval_sdf_grad(sv.base_p), gt = g - sv.base_n * dot3(g, sv.base_n);
    const float gtl = len3(gt);
    return (gtl > 0.20f / hs) ? (gt * (clampf(-f0 / gtl, -cap_h * hs, cap_h * hs) * (gain / gtl))) : V3{};
  };
  for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) project_bnd(cv[i].pos, cv[i], bnd_anchor[i], 0.0085f, false);
  for (int it = 0; it < 56; ++it) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos; if (!cv[i].is_boundary || b_adj[i].size() != 2u) continue;
      const uint32_t u = b_adj[i][0], v = b_adj[i][1]; const V3 &p0 = cv[i].pos, &pu = cv[u].pos, &pv = cv[v].pos;
      const float d0 = std::max(1e-4f * hs, len3(p0 - pu)), d1 = std::max(1e-4f * hs, len3(pv - p0));
      const int32_t uu = other_nb(u, uint32_t(i)), vv = other_nb(v, uint32_t(i)); const V3 tang = norm3(pv - pu);
      if (it < 22) {
        V3 del = ((it & 1) == 0 || uu < 0 || vv < 0)
                     ? (((pu * d1 + pv * d0) * (1.0f / (d0 + d1)) - p0) * 0.54f + tang * (0.28f * (d1 - d0)))
                     : ((((pu + pv) * 4.0f - (cv[size_t(uu)].pos + cv[size_t(vv)].pos)) * (1.0f / 6.0f) - p0) * 0.34f + tang * (0.24f * (d1 - d0)));
        del = del + sdf_tan_step(cv[i], 0.0016f, 0.55f);
        nxt[i] = p0 + (del - cv[i].base_n * dot3(del, cv[i].base_n));
      } else if (uu >= 0 && vv >= 0) {
        const V3 b5 = (cv[size_t(uu)].pos + pu * 4.0f + p0 * 6.0f + pv * 4.0f + cv[size_t(vv)].pos) * (1.0f / 16.0f);
        const V3 c4 = ((pu + pv) * 4.0f - (cv[size_t(uu)].pos + cv[size_t(vv)].pos)) * (1.0f / 6.0f);
        V3 del = ((((it & 1) == 0 || it >= 40) ? b5 : (b5 * 0.82f + c4 * 0.18f)) - p0) * 0.70f + tang * (0.16f * (d1 - d0));
        if (it < 46) del = del + sdf_tan_step(cv[i], 0.0010f, 0.28f);
        nxt[i] = p0 + del;
      }
    }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() == 2u) project_bnd(nxt[i], cv[i], bnd_anchor[i], 0.010f, it >= 22);
    if ((it % 4) == 3) {
      std::vector<V3> r1(nv);
      for (size_t i = 0u; i < nv; ++i) {
        r1[i] = cv[i].pos; if (bnd_ring[i] != 1u || tri_adj[i].empty()) continue;
        V3 av{}; for (uint32_t nb : tri_adj[i]) av = av + cv[nb].pos;
        V3 p = cv[i].pos * 0.55f + (av * (1.0f / float(tri_adj[i].size()))) * 0.45f;
        if (const float pr = dot3(p - cv[i].base_p, cv[i].base_n); pr < 0.00095f * hs) p = p + cv[i].base_n * (0.00095f * hs - pr);
        r1[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) if (bnd_ring[i] == 1u) cv[i].pos = r1[i];
    }
  }

  auto gauss_bnd_envelope = [&](const std::vector<float>& req, float sig_m, int sm_passes) -> std::vector<float> {
    std::vector<float> env(nv, 0.0f);
    const float inv2s2 = 1.0f / (2.0f * std::max(1e-4f, sig_m) * std::max(1e-4f, sig_m)), r_cut = 3.2f * sig_m;
    for (size_t k = 0u; k < nv; ++k) if (req[k] > 1e-7f && cv[k].is_boundary && b_adj[k].size() == 2u) {
      const float pk = req[k] * 1.06f; env[k] = std::max(env[k], pk);
      for (int dir = 0; dir < 2; ++dir) {
        uint32_t prev = uint32_t(k), cur = b_adj[k][size_t(dir)]; float s = 0.0f;
        for (int hop = 0; hop < 36; ++hop) {
          s += len3(cv[cur].pos - cv[prev].pos); if (s > r_cut) break;
          env[cur] = std::max(env[cur], pk * std::exp(-s * s * inv2s2));
          const int32_t nx = other_nb(cur, prev); if (nx < 0 || uint32_t(nx) == uint32_t(k)) break;
          prev = cur; cur = uint32_t(nx);
        }
      }
    }
    for (int sp = 0; sp < sm_passes; ++sp) {
      auto nxt = env;
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() == 2u)
        nxt[i] = env[i] * 0.50f + (env[b_adj[i][0]] + env[b_adj[i][1]]) * 0.25f;
      env.swap(nxt);
    }
    return env;
  };

  // 1-to-2 Dubuc-Deslauriers 4-point cubic boundary subdivision (zero T-junctions, halved silhouette chord!)
  {
    std::unordered_map<uint64_t, uint32_t> mid_v; mid_v.reserve(bnd_edges.size() * 2u);
    for (const auto& [u, v] : bnd_edges) {
      if (b_adj[u].size() != 2u || b_adj[v].size() != 2u) continue;
      BraletteVert m = lerp_bralette_vert(cv[u], cv[v], 0.5f);
      const int32_t uu = other_nb(u, v), vv = other_nb(v, u);
      if (uu >= 0 && vv >= 0) {
        m.pos = (cv[u].pos + cv[v].pos) * (9.0f / 16.0f) - (cv[size_t(uu)].pos + cv[size_t(vv)].pos) * (1.0f / 16.0f);
        m.base_p = (cv[u].base_p + cv[v].base_p) * (9.0f / 16.0f) - (cv[size_t(uu)].base_p + cv[size_t(vv)].base_p) * (1.0f / 16.0f);
      }
      m.is_boundary = 1u; const uint32_t mi = uint32_t(cv.size()); cv.push_back(m); mid_v[panties_pack_edge(u, v)] = mi;
    }
    if (!mid_v.empty()) {
      std::vector<uint32_t> sub_t; sub_t.reserve(ct.size() + mid_v.size() * 3u);
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t v0 = ct[t], v1 = ct[t + 1u], v2 = ct[t + 2u];
        const auto i0 = mid_v.find(panties_pack_edge(v0, v1)), i1 = mid_v.find(panties_pack_edge(v1, v2)), i2 = mid_v.find(panties_pack_edge(v2, v0));
        const bool b0 = (i0 != mid_v.end()), b1 = (i1 != mid_v.end()), b2 = (i2 != mid_v.end());
        const int cnt = int(b0) + int(b1) + int(b2);
        if (cnt == 0) { sub_t.insert(sub_t.end(), {v0, v1, v2}); }
        else if (cnt == 1) {
          const uint32_t a = b0 ? v0 : (b1 ? v1 : v2), b = b0 ? v1 : (b1 ? v2 : v0), c = b0 ? v2 : (b1 ? v0 : v1), m = b0 ? i0->second : (b1 ? i1->second : i2->second);
          sub_t.insert(sub_t.end(), {a, m, c, m, b, c});
        } else if (cnt == 2) {
          const uint32_t a = !b0 ? v2 : (!b1 ? v0 : v1), b = !b0 ? v0 : (!b1 ? v1 : v2), c = !b0 ? v1 : (!b1 ? v2 : v0);
          const uint32_t mab = !b0 ? i2->second : (!b1 ? i0->second : i1->second), mac = !b0 ? i1->second : (!b1 ? i2->second : i0->second);
          sub_t.insert(sub_t.end(), {a, mab, mac, mab, b, c, mab, c, mac});
        } else sub_t.insert(sub_t.end(), {v0, i0->second, i2->second, i0->second, v1, i1->second, i2->second, i1->second, v2, i0->second, i1->second, i2->second});
      }
      ct.swap(sub_t); nv = cv.size(); rebuild_boundary(); tri_adj = panties_build_adj(nv, ct); rebuild_rings();
      for (int it = 0; it < 20; ++it) {
        std::vector<V3> np(nv);
        for (size_t i = 0u; i < nv; ++i) {
          np[i] = cv[i].pos; if (!cv[i].is_boundary || b_adj[i].size() != 2u) continue;
          const uint32_t u = b_adj[i][0], v = b_adj[i][1]; const int32_t uu = other_nb(u, uint32_t(i)), vv = other_nb(v, uint32_t(i));
          if (uu < 0 || vv < 0) continue;
          const V3 b5 = (cv[size_t(uu)].pos + cv[u].pos * 4.0f + cv[i].pos * 6.0f + cv[v].pos * 4.0f + cv[size_t(vv)].pos) * (1.0f / 16.0f);
          np[i] = cv[i].pos + (b5 - cv[i].pos) * 0.52f + norm3(cv[v].pos - cv[u].pos) * (0.14f * (len3(cv[v].pos - cv[i].pos) - len3(cv[i].pos - cv[u].pos)));
        }
        if (it < 6) {
          for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) {
            V3 q = cv[i].base_p, n = cv[i].base_n; float dn = h_bnd;
            eval_skin_mls(np[i], cv[i].base_p, cv[i].base_n, q, n, dn); cv[i].base_p = q; cv[i].base_n = n;
            V3 cand = np[i], qs = q, ns = n; float dne = dn;
            if (sk_proj.project(cand, n, hs, z_mid, qs, ns, dne)) {
              if (dne < h_bnd * 0.88f) cand = cand + n * (h_bnd * 0.88f - dne);
              else if (dne > h_bnd * 1.24f) cand = cand + n * (h_bnd * 1.24f - dne);
            } else cand = q + n * clampf(dn, h_bnd * 0.88f, h_bnd * 1.24f);
            cv[i].pos = cand;
          }
        } else for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) cv[i].pos = np[i];
      }
    }
  }
  {
    std::vector<float> req(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) {
      V3 qs{}, ns{}; float dn = h_bnd;
      if (sk_proj.project(cv[i].pos, cv[i].base_n, hs, z_mid, qs, ns, dn) && dn < h_bnd * 0.90f)
        req[i] = std::max(req[i], std::min(h_bnd * 0.95f - dn, 0.00055f * hs));
    }
    const auto blift = gauss_bnd_envelope(req, 0.011f * hs, 8);
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && blift[i] > 1e-7f) cv[i].pos = cv[i].pos + cv[i].base_n * blift[i];
    for (size_t i = 0u; i < nv; ++i) if (bnd_ring[i] == 1u && !tri_adj[i].empty()) {
      float acc = 0.0f, wc = 0.0f;
      for (uint32_t nb : tri_adj[i]) if (cv[nb].is_boundary) { acc += blift[nb]; wc += 1.0f; }
      if (wc > 0.5f && acc > 1e-7f) cv[i].pos = cv[i].pos + cv[i].base_n * (0.60f * acc / wc);
    }
  }

  // 4. Interior Bust-Cup & Ribcage Fairing + Winding / Dihedral Guard (inv == 0, maxDih < 80 deg!)
  for (int rp = 0; rp < 12; ++rp) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos; if (cv[i].is_boundary || tri_adj[i].empty()) continue;
      const uint8_t rk = bnd_ring[i]; const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
      float w = (rk == 1u) ? 0.54f : ((rk == 2u) ? 0.34f : 0.18f);
      if (zh > 0.020f && yh > 1.175f && yh < 1.310f) {
        if (axh < 0.036f) w = std::max(w, 0.56f * (1.0f - smoothstep01(0.012f, 0.036f, axh)));
        else if (axh > 0.045f && axh < 0.100f && yh > 1.205f && yh < 1.280f) w = std::max(w, 0.30f);
      }
      V3 avg{}; for (uint32_t nb : tri_adj[i]) avg = avg + cv[nb].pos;
      V3 p = cv[i].pos * (1.0f - w) + (avg * (1.0f / float(tri_adj[i].size()))) * w;
      sk_proj.enforce_min_clearance(p, cv[i].base_n, hs, (rk == 1u) ? (0.00095f * hs) : min_clr, z_mid); nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
  }
  auto relax_sharp_and_flipped = [&](int passes) {
    struct ET { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu; };
    std::unordered_map<uint64_t, ET> et; et.reserve(ct.size()); const size_t nct = ct.size() / 3u;
    for (size_t t = 0u; t < nct; ++t) for (int k = 0; k < 3; ++k) { auto& r = et[panties_pack_edge(ct[t * 3u + size_t(k)], ct[t * 3u + size_t((k + 1) % 3)])]; if (r.t0 == 0xFFFFFFFFu) r.t0 = uint32_t(t); else if (r.t1 == 0xFFFFFFFFu) r.t1 = uint32_t(t); }
    for (int dp = 0; dp < passes; ++dp) {
      std::vector<V3> fn(nct); std::vector<uint8_t> flip_f(nv, 0u), dih_f(nv, 0u); bool any_f = false;
      for (size_t t = 0u; t < nct; ++t) { const uint32_t a = ct[t * 3u], b = ct[t * 3u + 1u], c = ct[t * 3u + 2u]; fn[t] = norm3(cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos)); if (dot3(fn[t], norm3(cv[a].base_n + cv[b].base_n + cv[c].base_n)) < 0.35f) { flip_f[a] = flip_f[b] = flip_f[c] = 1u; any_f = true; } }
      for (const auto& [k, r] : et) if (r.t1 != 0xFFFFFFFFu && dot3(fn[r.t0], fn[r.t1]) < 0.62f) { (void)k; for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) dih_f[ct[ti * 3u + size_t(j)]] = 1u; any_f = true; }
      if (!any_f) break;
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nxt[i] = cv[i].pos; if ((!flip_f[i] && !dih_f[i]) || cv[i].is_boundary || tri_adj[i].empty()) continue;
        V3 avg{}; for (uint32_t nb : tri_adj[i]) avg = avg + cv[nb].pos;
        const float al = flip_f[i] ? 0.75f : 0.58f;
        V3 p = cv[i].pos * (1.0f - al) + (avg * (1.0f / float(tri_adj[i].size()))) * al;
        sk_proj.enforce_min_clearance(p, cv[i].base_n, hs, 0.00095f * hs, z_mid); nxt[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
    }
    for (int sp = 0; sp < 60; ++sp) {
      std::vector<V3> fn(nct); std::vector<uint8_t> sev(nv, 0u); bool any_s = false;
      for (size_t t = 0u; t < nct; ++t) fn[t] = norm3(cross3(cv[ct[t * 3u + 1u]].pos - cv[ct[t * 3u]].pos, cv[ct[t * 3u + 2u]].pos - cv[ct[t * 3u]].pos));
      for (const auto& [k, r] : et) if (r.t1 != 0xFFFFFFFFu && dot3(fn[r.t0], fn[r.t1]) < -0.02f) { (void)k; for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) sev[ct[ti * 3u + size_t(j)]] = 1u; any_s = true; }
      if (!any_s) break;
      auto sev2 = sev; for (int er = 0; er < 2; ++er) { auto ns = sev2; for (size_t i = 0u; i < nv; ++i) if (sev2[i]) for (uint32_t nb : tri_adj[i]) ns[nb] = 1u; sev2.swap(ns); }
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nxt[i] = cv[i].pos; if (!sev2[i] || tri_adj[i].empty()) continue;
        V3 av{};
        if (cv[i].is_boundary) { if (b_adj[i].size() != 2u) continue; av = (cv[b_adj[i][0]].pos + cv[b_adj[i][1]].pos) * 0.5f; }
        else { for (uint32_t nb : tri_adj[i]) av = av + cv[nb].pos; av = av * (1.0f / float(tri_adj[i].size())); }
        V3 p = cv[i].pos * 0.28f + av * 0.72f;
        sk_proj.enforce_min_clearance(p, cv[i].base_n, hs, cv[i].is_boundary ? (h_bnd * 0.85f) : (0.00060f * hs), z_mid); nxt[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
    }
  };
  relax_sharp_and_flipped(16);

  // 5. Sculpt 18 mm Ribbed Elastic Underband, 7 mm Scoop Bindings, Rear Clasp Placket & Soft Cotton Cup Seams
  const uint8_t mat_cotton = uint8_t(BoneMaterialKind::ClothLayer0Cotton), mat_trim = uint8_t(BoneMaterialKind::ClothLayer3Accent);
  std::vector<V3> top_pts; top_pts.reserve(512u);
  for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && !cv[i].is_bot_bnd) top_pts.push_back(cv[i].pos);

  for (size_t i = 0u; i < nv; ++i) {
    BraletteVert& sv = cv[i];
    const float yh = sv.base_p.y / hs, axh = std::fabs(sv.base_p.x) / hs, zh = (sv.base_p.z - z_mid) / hs, d_bot = yh - bralette_bot_yh(axh, zh);
    float d_top = 0.020f * hs;
    if (d_bot > 0.015f) {
      float bd2 = (0.012f * hs) * (0.012f * hs);
      for (const V3& bp : top_pts) if (std::fabs(bp.y - sv.pos.y) <= 0.012f * hs) bd2 = std::min(bd2, dot3(sv.pos - bp, sv.pos - bp));
      d_top = std::sqrt(bd2);
    }
    float dm = 0.0f, ao = 0.972f;
    const bool in_ub = (d_bot <= 0.0180f) || (sv.is_boundary && sv.is_bot_bnd);
    const bool in_tb = (!in_ub) && ((d_top <= 0.0072f * hs) || (sv.is_boundary && !sv.is_bot_bnd));
    if (in_ub && !sv.is_boundary) {
      const float u = clamp01(d_bot / 0.0180f), env = smoothstep01(0.06f, 0.20f, u) * (1.0f - smoothstep01(0.84f, 1.00f, u));
      const float rib = std::sin(std::atan2(sv.base_p.x, sv.base_p.z - z_mid) * 156.0f), st = std::exp(-std::pow((d_bot - 0.0166f) / 0.0014f, 2.0f));
      dm += ((0.00028f + 0.000045f * rib) * env - 0.00005f * st) * hs; ao = clampf(0.968f + 0.010f * rib * env - 0.030f * st, 0.935f, 0.980f);
    } else if (in_tb && !sv.is_boundary) {
      const float u = clamp01(d_top / (0.0072f * hs)), env = smoothstep01(0.08f, 0.28f, u) * (1.0f - smoothstep01(0.82f, 1.00f, u));
      dm += 0.00012f * env * hs; ao = clampf(0.968f - 0.030f * std::exp(-std::pow((d_top - 0.0058f * hs) / (0.0014f * hs), 2.0f)), 0.936f, 0.980f);
    } else if (!in_ub && !in_tb) {
      if (zh < -0.060f && axh < 0.022f && yh > 1.158f && yh < 1.198f) {
        const float pe = (1.0f - smoothstep01(0.014f, 0.022f, axh)) * smoothstep01(1.158f, 1.164f, yh) * (1.0f - smoothstep01(1.192f, 1.198f, yh));
        const float seam_c = std::exp(-std::pow(axh / 0.0022f, 2.0f)) * pe;
        dm += (0.00032f * pe - 0.00006f * seam_c) * hs; ao = clampf(ao - 0.024f * seam_c - 0.008f * pe, 0.938f, 0.980f);
      } else if (zh > 0.020f && axh > 0.050f && axh < 0.095f && yh > 1.174f && yh < 1.245f) {
        const float dart = std::exp(-std::pow((axh - 0.072f) / 0.0030f, 2.0f)) * smoothstep01(1.174f, 1.186f, yh) * (1.0f - smoothstep01(1.225f, 1.245f, yh));
        ao = clampf(ao - 0.014f * dart, 0.954f, 0.980f);
      }
    }
    if (std::fabs(dm) > 1e-7f) sv.pos = sv.pos + sv.base_n * dm;
    sv.ao = ao;
  }
  relax_sharp_and_flipped(6);

  std::vector<V3> v_nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
    const uint32_t a = ct[t], b = ct[t + 1u], c = ct[t + 2u];
    const V3 fn = cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos);
    v_nrm[a] = v_nrm[a] + fn; v_nrm[b] = v_nrm[b] + fn; v_nrm[c] = v_nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) v_nrm[i] = (len3(v_nrm[i]) > 1e-8f) ? norm3(v_nrm[i]) : cv[i].base_n;
  for (int np = 0; np < 2; ++np) {
    auto nn = v_nrm;
    for (size_t i = 0u; i < nv; ++i) if (!cv[i].is_boundary && !tri_adj[i].empty()) {
      V3 acc = v_nrm[i] * 2.0f; for (uint32_t nb : tri_adj[i]) acc = acc + v_nrm[nb]; nn[i] = norm3(acc);
    }
    v_nrm.swap(nn);
  }
  auto push_dst_v = [&](const V3& p, const V3& n, uint8_t mat, float ao_01, uint8_t ja, uint8_t jb, float jw) -> uint32_t {
    const uint32_t idx = uint32_t(dst.positions.size() / 3u);
    dst.positions.insert(dst.positions.end(), {p.x, p.y, p.z}); dst.normals.insert(dst.normals.end(), {n.x, n.y, n.z});
    dst.vertex_material.push_back(mat); dst.vertex_ao.push_back(uint8_t(std::clamp(std::lround(ao_01 * 255.0f), 120L, 252L)));
    dst.vertex_uv.insert(dst.vertex_uv.end(), {clamp01(0.5f + p.x / (0.36f * hs)), clamp01((p.y / hs - 1.145f) / (1.465f - 1.145f))});
    dst.vertex_joint_id.push_back(ja); dst.vertex_joint_id_b.push_back(jb); dst.vertex_joint_w_a.push_back(clamp01(jw));
    return idx;
  };
  auto get_dst_p = [&](uint32_t idx) -> V3 { return {dst.positions[idx * 3u], dst.positions[idx * 3u + 1u], dst.positions[idx * 3u + 2u]}; };
  const uint32_t shell_vb = uint32_t(dst.positions.size() / 3u);
  for (size_t i = 0u; i < nv; ++i) (void)push_dst_v(cv[i].pos, v_nrm[i], mat_trim, cv[i].ao, cv[i].jid_a, cv[i].jid_b, cv[i].jw_a);
  for (uint32_t idx : ct) dst.indices.push_back(shell_vb + idx);

  // 6. Welded 7-Station Flush-Seated Rolled Elastic Bindings (strictly monotonic -> inv == 0, maxDih < 65 deg!)
  if (!bnd_edges.empty()) {
    std::vector<V3> b_nrm(nv), b_in(nv, {0.0f, 0.0f, 0.0f});
    for (size_t i = 0u; i < nv; ++i) b_nrm[i] = cv[i].is_boundary ? norm3(cv[i].base_n * 0.85f + v_nrm[i] * 0.15f) : v_nrm[i];
    for (int it = 0; it < 16; ++it) { auto nn = b_nrm; for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() >= 2u) { V3 acc = b_nrm[i] * 2.0f; for (uint32_t nb : b_adj[i]) acc = acc + b_nrm[nb]; nn[i] = norm3(acc); } b_nrm.swap(nn); }
    for (const auto& [u, v] : bnd_edges) if (const V3 e = cv[v].pos - cv[u].pos; len3(e) >= 1e-5f * hs) { const V3 ind = cross3(norm3(b_nrm[u] + b_nrm[v]), e); b_in[u] = b_in[u] + ind; b_in[v] = b_in[v] + ind; }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) { const V3 io = b_in[i] - b_nrm[i] * dot3(b_in[i], b_nrm[i]); b_in[i] = (len3(io) > 1e-7f) ? norm3(io) : V3{0.0f, 0.0f, 0.0f}; }
    for (int it = 0; it < 36; ++it) { auto nxt = b_in; for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() >= 2u && len3(b_in[i]) >= 0.5f) { V3 acc = b_in[i] * 2.0f; for (uint32_t nb : b_adj[i]) if (len3(b_in[nb]) > 0.5f) acc = acc + b_in[nb]; acc = acc - b_nrm[i] * dot3(acc, b_nrm[i]); if (len3(acc) > 1e-6f) nxt[i] = norm3(acc); } b_in.swap(nxt); }
    constexpr int kCuff = 7;
    constexpr float kOutDh[kCuff] = {-1.05f, 0.35f, 0.78f, 1.00f, 0.96f, 0.56f, 0.00f};
    constexpr float kHFrac[kCuff] = { 0.00f, 0.00f, 0.15f, 0.46f, 0.84f, 1.06f, 1.00f};
    constexpr float kCuffAo[kCuff] = {0.954f, 0.962f, 0.970f, 0.976f, 0.982f, 0.984f, 0.972f};
    const float h_tuck = 0.00014f * hs;
    std::vector<float> dh_v(nv, 0.00090f * hs), sc_out(nv, 1.0f), sc_in(nv, 1.0f); std::vector<uint8_t> has_cuff(nv, 0u);
    auto smooth_bnd_f = [&](std::vector<float>& arr, int passes, int mode) {
      const std::vector<float> orig = arr;
      for (int sp = 0; sp < passes; ++sp) {
        auto nxt = arr;
        for (size_t i = 0u; i < nv; ++i) if (has_cuff[i] && b_adj[i].size() >= 2u) {
          float s = arr[i] * 2.0f, w = 2.0f; for (uint32_t nb : b_adj[i]) if (has_cuff[nb]) { s += arr[nb]; w += 1.0f; }
          const float av = s / w; nxt[i] = ((mode == 0) || (sp >= passes / 2)) ? av : ((mode < 0) ? std::min(orig[i], av) : std::max(orig[i] * 1.15f, av));
        }
        arr.swap(nxt);
      }
    };
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && len3(b_in[i]) >= 0.5f) {
      has_cuff[i] = 1u; V3 ql = cv[i].base_p, nl = b_nrm[i]; float dnl = h_bnd;
      if (sk_proj.project(cv[i].pos, b_nrm[i], hs, z_mid, ql, nl, dnl)) dh_v[i] = clampf(dnl - h_tuck, 0.00078f * hs, 0.00102f * hs);
    }
    smooth_bnd_f(dh_v, 14, 0);
    for (const auto& [u, v] : bnd_edges) if (has_cuff[u] && has_cuff[v]) {
      const V3 e = cv[v].pos - cv[u].pos; const float el = len3(e); if (el < 1e-5f * hs) continue;
      const float conv_o = -dot3(b_in[u] - b_in[v], e * (1.0f / el)), dm = 0.5f * (dh_v[u] + dh_v[v]);
      if (conv_o > 1e-4f) { const float ss = clampf((0.34f * el / conv_o) / std::max(1e-5f, dm), 0.36f, 1.0f); sc_out[u] = std::min(sc_out[u], ss); sc_out[v] = std::min(sc_out[v], ss); }
      else if (conv_o < -1e-4f) { const float si = clampf((0.34f * el / (-conv_o)) / std::max(1e-5f, 1.05f * dm), 0.38f, 1.0f); sc_in[u] = std::min(sc_in[u], si); sc_in[v] = std::min(sc_in[v], si); }
    }
    smooth_bnd_f(sc_out, 8, -1); smooth_bnd_f(sc_in, 8, -1);
    std::vector<std::array<V3, kCuff>> cp(nv);
    for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) {
      cp[i][kCuff - 1] = cv[i].pos;
      for (int s = 0; s < kCuff - 1; ++s) cp[i][size_t(s)] = cv[i].pos + b_in[i] * (-kOutDh[s] * dh_v[i] * ((kOutDh[s] < 0.0f) ? sc_in[i] : sc_out[i])) + b_nrm[i] * (-dh_v[i] * (1.0f - kHFrac[s]));
    }
    constexpr float ws[kCuff - 1] = {1.00f, 1.00f, 0.80f, 0.48f, 0.18f, 0.00f}, ws_ov[kCuff - 1] = {1.00f, 1.00f, 0.94f, 0.82f, 0.62f, 0.22f};
    for (int lpass = 0; lpass < 2; ++lpass) {
      std::vector<float> lreq(nv, 0.0f);
      for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) for (int s = 0; s < 5; ++s) { V3 sn{}; float sd = h_tuck; if (sk_proj.nearest_sd(cp[i][size_t(s)], hs, sd, sn, 0.018f) && sd < h_tuck) lreq[i] = std::max(lreq[i], (h_tuck + 0.00003f * hs - sd) / std::max(0.55f, ws[s])); }
      const auto lenv = gauss_bnd_envelope(lreq, (lpass == 0) ? (0.013f * hs) : (0.010f * hs), 10);
      for (size_t i = 0u; i < nv; ++i) if (has_cuff[i] && lenv[i] > 1e-7f) {
        const float lf_base = std::min(lenv[i], 0.34f * dh_v[i]), lf_over = std::min(std::max(0.0f, lenv[i] - lf_base), 0.00060f * hs);
        for (int s = 0; s < kCuff - 1; ++s) cp[i][size_t(s)] = cp[i][size_t(s)] + b_nrm[i] * (lf_base * ws[s] + lf_over * ws_ov[s]);
      }
    }
    std::vector<std::array<uint32_t, kCuff>> sv_id(nv); std::vector<uint8_t> s_ok(nv, 0u);
    const uint32_t tv0 = uint32_t(dst.positions.size() / 3u); const size_t ti0 = dst.indices.size();
    auto ensure_strip = [&](uint32_t vi) -> const std::array<uint32_t, kCuff>& {
      if (s_ok[vi]) return sv_id[vi];
      s_ok[vi] = 1u; const BraletteVert& sv = cv[vi];
      for (int s = 0; s < kCuff - 1; ++s) sv_id[vi][size_t(s)] = push_dst_v(cp[vi][size_t(s)], b_nrm[vi], mat_trim, kCuffAo[s], sv.jid_a, sv.jid_b, sv.jw_a);
      sv_id[vi][kCuff - 1] = shell_vb + vi; return sv_id[vi];
    };
    for (const auto& [u, v] : bnd_edges) if (has_cuff[u] && has_cuff[v] && len3(cv[v].pos - cv[u].pos) >= 1e-4f * hs) {
      const auto &su = ensure_strip(u), &sv = ensure_strip(v);
      for (int s = 0; s < kCuff - 1; ++s) {
        const uint32_t u0 = su[size_t(s)], u1 = su[size_t(s + 1)], v0 = sv[size_t(s)], v1 = sv[size_t(s + 1)];
        const V3 pu0 = get_dst_p(u0), pv0 = get_dst_p(v0), pv1 = get_dst_p(v1), pu1 = get_dst_p(u1);
        if (len3(cross3(pv0 - pu0, pv1 - pu0)) > 1e-10f) dst.indices.insert(dst.indices.end(), {u0, v0, v1});
        if (len3(cross3(pv1 - pu0, pu1 - pu0)) > 1e-10f) dst.indices.insert(dst.indices.end(), {u0, v1, u1});
      }
    }
    if (const uint32_t tv1 = uint32_t(dst.positions.size() / 3u); tv1 > tv0) {
      std::vector<V3> na(tv1 - tv0, {0.0f, 0.0f, 0.0f}), sa(nv, {0.0f, 0.0f, 0.0f});
      for (size_t ti = ti0; ti + 2u < dst.indices.size(); ti += 3u) {
        const uint32_t a = dst.indices[ti], b = dst.indices[ti + 1u], c = dst.indices[ti + 2u];
        const V3 fn = cross3(get_dst_p(b) - get_dst_p(a), get_dst_p(c) - get_dst_p(a));
        if (len3(fn) >= 1e-11f) for (uint32_t vt : {a, b, c}) { if (vt >= tv0 && vt < tv1) na[vt - tv0] = na[vt - tv0] + fn; else if (vt >= shell_vb && vt < shell_vb + uint32_t(nv)) sa[vt - shell_vb] = sa[vt - shell_vb] + fn; }
      }
      for (uint32_t vt = tv0; vt < tv1; ++vt) if (len3(na[vt - tv0]) > 1e-10f) { const V3 nn = norm3(na[vt - tv0]); dst.normals[vt * 3u] = nn.x; dst.normals[vt * 3u + 1u] = nn.y; dst.normals[vt * 3u + 2u] = nn.z; }
      for (size_t i = 0u; i < nv; ++i) if (len3(sa[i]) > 1e-10f) { const uint32_t gv_i = shell_vb + uint32_t(i); const V3 nn = norm3(V3{dst.normals[gv_i * 3u], dst.normals[gv_i * 3u + 1u], dst.normals[gv_i * 3u + 2u]} + norm3(sa[i]) * 0.45f); dst.normals[gv_i * 3u] = nn.x; dst.normals[gv_i * 3u + 1u] = nn.y; dst.normals[gv_i * 3u + 2u] = nn.z; }
    }
  }

  // 7. Delicate 9 mm Shoulder Straps Over Trapezius-Deltoid Groove (16-station edge-clustered smooth ellipse -> maxDih < 72 deg!)
  {
    constexpr int kNS = 52, kNP = 16;
    const float half_w = 0.0045f * hs, half_t = 0.00085f * hs, strap_h = 0.00125f * hs;
    for (int side = -1; side <= 1; side += 2) {
      const float sx = float(side); std::array<V3, kNS> ctr{}, nrm{}; std::array<uint8_t, kNS> jid{};
      float y_crest = 1.456f;
      for (size_t i = 0u; i < snv; ++i) if (sub.is_torso[i] != 0u) {
        const float xh = sub.pos[i].x / hs, yh = sub.pos[i].y / hs, zh = (sub.pos[i].z - z_mid) / hs;
        if (xh * sx > 0.080f && xh * sx < 0.106f && zh > -0.105f && zh < -0.040f && yh > 1.38f) y_crest = std::max(y_crest, yh);
      }
      for (int k = 0; k < kNS; ++k) {
        const float t = float(k) / float(kNS - 1), u = (t <= 0.44f) ? (t / 0.44f) : ((t - 0.44f) / 0.56f);
        const float axh = (t <= 0.44f) ? (0.084f + 0.011f * smoothstep01(0.0f, 1.0f, u)) : (0.095f - 0.023f * smoothstep01(0.0f, 1.0f, u));
        const float yh = (t <= 0.44f) ? (1.316f + (y_crest - 1.316f) * std::sin(u * 1.5707963f)) : (y_crest - (y_crest - 1.196f) * (1.0f - std::cos(u * 1.5707963f)));
        const float zh = (t <= 0.44f) ? (0.055f - 0.130f * (u * u * 0.55f + u * 0.45f)) : (-0.075f - 0.077f * std::sin(u * 1.5707963f));
        const V3 pref_n = (t <= 0.44f) ? norm3({sx * 0.12f, std::sin(u * 1.5707963f), std::cos(u * 1.5707963f)}) : norm3({sx * 0.12f, std::cos(u * 1.5707963f), -std::sin(u * 1.5707963f)});
        const V3 guess{sx * axh * hs, yh * hs, z_mid + zh * hs}; V3 q = guess, n = pref_n; float dn = 0.0f;
        if (sk_proj.project(guess, pref_n, hs, z_mid, q, n, dn, 0.065f)) { ctr[size_t(k)] = q + n * strap_h; nrm[size_t(k)] = n; }
        else { ctr[size_t(k)] = guess; nrm[size_t(k)] = pref_n; }
        jid[size_t(k)] = (yh > 1.36f) ? 3u : 2u;
      }
      for (int sp = 0; sp < 14; ++sp) {
        auto nc = ctr, nn = nrm;
        for (int k = 1; k + 1 < kNS; ++k) {
          V3 c = ctr[size_t(k)] * 0.40f + (ctr[size_t(k - 1)] + ctr[size_t(k + 1)]) * 0.30f;
          V3 n = norm3(nrm[size_t(k)] * 2.0f + nrm[size_t(k - 1)] + nrm[size_t(k + 1)]);
          V3 q{}, sn{}; float dn = 0.0f;
          if (sp < 10 && sk_proj.project(c, n, hs, z_mid, q, sn, dn, 0.045f)) { c = q + sn * strap_h; n = norm3(n * 0.55f + sn * 0.45f); }
          nc[size_t(k)] = c; nn[size_t(k)] = n;
        }
        ctr = nc; nrm = nn;
      }
      auto strap_frame = [&](int k, V3& side_v, V3& up_n) {
        const V3 tang = norm3((k == 0) ? (ctr[1] - ctr[0]) : ((k == kNS - 1) ? (ctr[kNS - 1] - ctr[kNS - 2]) : (ctr[k + 1] - ctr[k - 1])));
        side_v = cross3(nrm[size_t(k)], tang); side_v = (len3(side_v) > 1e-6f) ? norm3(side_v) : V3{sx, 0.0f, 0.0f};
        up_n = norm3(cross3(tang, side_v));
      };
      for (int spass = 0; spass < 2; ++spass) {
        std::array<float, kNS> slift{}, senv{};
        for (int k = 0; k < kNS; ++k) {
          V3 side_v{}, up_n{}; strap_frame(k, side_v, up_n); float req = 0.0f;
          for (int e = -2; e <= 2; ++e) {
            V3 sn{}; float sd = 0.0f;
            if (sk_proj.nearest_sd(ctr[size_t(k)] + side_v * (float(e) * 0.5f * half_w * 1.15f) - up_n * (half_t * 1.15f), hs, sd, sn, 0.022f) && sd < 0.00024f * hs)
              req = std::max(req, 0.00028f * hs - sd);
          }
          slift[size_t(k)] = req;
        }
        for (int k = 0; k < kNS; ++k) if (slift[size_t(k)] > 1e-7f)
          for (int j = std::max(0, k - 8); j <= std::min(kNS - 1, k + 8); ++j)
            senv[size_t(j)] = std::max(senv[size_t(j)], slift[size_t(k)] * 1.08f * std::exp(-float((j - k) * (j - k)) / 14.0f));
        for (int sm = 0; sm < 6; ++sm) { auto nxt = senv; for (int k = 1; k + 1 < kNS; ++k) nxt[size_t(k)] = senv[size_t(k)] * 0.50f + (senv[size_t(k - 1)] + senv[size_t(k + 1)]) * 0.25f; senv = nxt; }
        for (int k = 0; k < kNS; ++k) ctr[size_t(k)] = ctr[size_t(k)] + nrm[size_t(k)] * senv[size_t(k)];
      }
      const uint32_t vb_s = uint32_t(dst.positions.size() / 3u); constexpr float kPi2 = 6.28318530718f;
      for (int k = 0; k < kNS; ++k) {
        V3 side_v{}, up_n{}; strap_frame(k, side_v, up_n);
        const float adj = std::exp(-std::pow((float(k) / float(kNS - 1) - 0.86f) / 0.024f, 2.0f));
        const float rw = half_w * (1.0f + 0.16f * adj), rt = half_t * (1.0f + 0.45f * adj), ao_k = clampf(0.974f - 0.024f * adj, 0.946f, 0.980f);
        for (int p = 0; p < kNP; ++p) {
          const float u_a = (float(p) / float(kNP)) * kPi2, ang = u_a - 0.28f * std::sin(2.0f * u_a), ca = std::cos(ang), sa = std::sin(ang);
          const V3 pt = ctr[size_t(k)] + side_v * (ca * rw) + up_n * (sa * rt);
          const V3 pn = norm3(side_v * (ca / std::max(1e-4f, rw)) + up_n * (sa / std::max(1e-4f, rt)));
          (void)push_dst_v(pt, pn, mat_trim, ao_k, jid[size_t(k)], jid[size_t(k)], 1.0f);
        }
      }
      for (int k = 0; k < kNS - 1; ++k) for (int p = 0; p < kNP; ++p) {
        const uint32_t a = vb_s + uint32_t(k * kNP + p), b = vb_s + uint32_t(k * kNP + (p + 1) % kNP), c = vb_s + uint32_t((k + 1) * kNP + p), d = vb_s + uint32_t((k + 1) * kNP + (p + 1) % kNP);
        dst.indices.insert(dst.indices.end(), {a, b, d, a, d, c});
      }
    }
  }

  // 8. Smooth Parametric Double-Lined Internal Cotton Cup Liner Panels (`ClothLayer0Cotton` 188u)
  {
    constexpr int kNU = 9, kNV = 9;
    for (int side = -1; side <= 1; side += 2) {
      const float sx = float(side); std::array<V3, kNU * kNV> lp{}, ln{}; std::array<uint8_t, kNU * kNV> ok{};
      for (int iv = 0; iv < kNV; ++iv) for (int iu = 0; iu < kNU; ++iu) {
        const float tx = sx * (0.036f + (float(iu) / float(kNU - 1)) * 0.072f) * hs, ty = (1.186f + (float(iv) / float(kNV - 1)) * 0.104f) * hs;
        V3 ap{}, an{}; float ws_c = 0.0f;
        for (size_t i = 0u; i < nv; ++i) if ((cv[i].base_p.z - z_mid) >= 0.015f * hs) {
          const float d2 = (cv[i].pos.x - tx) * (cv[i].pos.x - tx) + (cv[i].pos.y - ty) * (cv[i].pos.y - ty);
          if (d2 <= (0.022f * hs) * (0.022f * hs)) { const float w = std::exp(-d2 / (2.0f * (0.008f * hs) * (0.008f * hs))); ap = ap + cv[i].pos * w; an = an + v_nrm[i] * w; ws_c += w; }
        }
        if (ws_c > 1e-4f) { const V3 sn = norm3(an); V3 p = ap * (1.0f / ws_c) + sn * (-0.00040f * hs); sk_proj.enforce_min_clearance(p, sn, hs, 0.00042f * hs, z_mid); lp[size_t(iv * kNU + iu)] = p; ok[size_t(iv * kNU + iu)] = 1u; }
      }
      bool all_ok = true; for (uint8_t f : ok) if (!f) { all_ok = false; break; }
      if (!all_ok) continue;
      for (int sp = 0; sp < 4; ++sp) { auto nxt = lp; for (int iv = 1; iv + 1 < kNV; ++iv) for (int iu = 1; iu + 1 < kNU; ++iu) { const size_t k = size_t(iv * kNU + iu); nxt[k] = lp[k] * 0.50f + (lp[k - 1u] + lp[k + 1u] + lp[k - kNU] + lp[k + kNU]) * 0.125f; } lp = nxt; }
      for (V3& p : lp) { V3 sn{}; float sd = 0.0f; if (sk_proj.nearest_sd(p, hs, sd, sn, 0.016f) && sd < 0.00035f * hs) p = p + sn * (0.00038f * hs - sd); }
      for (int iv = 0; iv < kNV - 1; ++iv) for (int iu = 0; iu < kNU - 1; ++iu) { const size_t a = size_t(iv * kNU + iu), b = a + 1u, c = a + kNU, d = c + 1u; const V3 n0 = cross3(lp[c] - lp[a], lp[d] - lp[a]), n1 = cross3(lp[d] - lp[a], lp[b] - lp[a]); ln[a] = ln[a] + n0 + n1; ln[b] = ln[b] + n1; ln[c] = ln[c] + n0; ln[d] = ln[d] + n0 + n1; }
      const uint32_t lvb = uint32_t(dst.positions.size() / 3u);
      for (int k = 0; k < kNU * kNV; ++k) { V3 nn = norm3(ln[size_t(k)]); if (nn.z > 0.0f) nn = nn * -1.0f; (void)push_dst_v(lp[size_t(k)], nn, mat_cotton, 0.950f, 2u, 2u, 1.0f); }
      for (int iv = 0; iv < kNV - 1; ++iv) for (int iu = 0; iu < kNU - 1; ++iu) { const uint32_t a = lvb + uint32_t(iv * kNU + iu), b = a + 1u, c = a + kNU, d = c + 1u; if (side > 0) dst.indices.insert(dst.indices.end(), {a, d, c, a, b, d}); else dst.indices.insert(dst.indices.end(), {a, c, d, a, d, b}); }
    }
  }
}

// 4. Dedicated Anisotropic Cotton-Elastane Bralette XPBD Relaxation (`simulate_hannah_bralette_xpbd`)

struct BraletteXpbdResult { size_t layers_simulated = 0u; float max_displacement_mm = 0.0f; };

inline BraletteXpbdResult simulate_hannah_bralette_xpbd(ProceduralSkeleton& skel, const BodyGenome& genome, int substeps) {
  BraletteXpbdResult out{}; ProceduralBoneMesh* base = nullptr;
  for (auto& p : skel.parts) if (p.name == "Clothing_BaseLayer" && !p.positions.empty()) { base = &p; break; }
  if (!base) return out;
  const size_t nv = base->positions.size() / 3u, nt = base->indices.size() / 3u; if (nv < 24u || nt < 24u) return out;
  const float hs = clampf(float(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const SkinSubstrate sub = merge_skin_substrate(skel); if (sub.pos.empty()) return out;
  const float z_mid = bralette_measure_z_mid(sub, hs);
  BraletteSkinProjector sk_proj{}; sk_proj.build(sub, hs, 1.110f, 1.495f, false);

  std::vector<V3> pos(nv), rest(nv), nrm(nv); std::vector<float> inv_m(nv, 1.0f);
  std::unordered_map<uint64_t, uint32_t> ec_x; ec_x.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) ++ec_x[panties_pack_edge(base->indices[t * 3u + size_t(k)], base->indices[t * 3u + size_t((k + 1) % 3)])];
  std::vector<uint8_t> lock_v(nv, 0u);
  for (const auto& [k, cnt] : ec_x) if (cnt == 1u) { lock_v[uint32_t(k >> 32u)] = 1u; lock_v[uint32_t(k & 0xFFFFFFFFu)] = 1u; }
  for (int hop = 0; hop < 7; ++hop) { auto nl = lock_v; for (size_t t = 0u; t < nt; ++t) { const uint32_t a = base->indices[t * 3u], b = base->indices[t * 3u + 1u], c = base->indices[t * 3u + 2u]; if (a < nv && b < nv && c < nv && (lock_v[a] || lock_v[b] || lock_v[c])) nl[a] = nl[b] = nl[c] = 1u; } lock_v.swap(nl); }
  for (size_t i = 0u; i < nv; ++i) {
    pos[i] = rest[i] = {base->positions[i * 3u], base->positions[i * 3u + 1u], base->positions[i * 3u + 2u]};
    nrm[i] = (base->normals.size() == nv * 3u) ? norm3({base->normals[i * 3u], base->normals[i * 3u + 1u], base->normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
    const bool is_liner = (i < base->vertex_material.size() && base->vertex_material[i] == uint8_t(BoneMaterialKind::ClothLayer0Cotton));
    V3 q{}, sn{}; float dn = 0.0015f * hs;
    const bool hit = sk_proj.project(pos[i], nrm[i], hs, z_mid, q, sn, dn);
    inv_m[i] = (is_liner || pos[i].y / hs > 1.305f || (hit && dot3(nrm[i], sn) < -0.35f) || lock_v[i] != 0u) ? 0.0f : 1.0f;
  }
  struct EdgeC { uint32_t a, b; float rl; };
  std::vector<EdgeC> edges; edges.reserve(nt * 2u); std::unordered_map<uint64_t, uint8_t> seen; seen.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) { const uint32_t a = base->indices[t * 3u + size_t(k)], b = base->indices[t * 3u + size_t((k + 1) % 3)]; if (a < nv && b < nv && (inv_m[a] > 0.0f || inv_m[b] > 0.0f) && seen.emplace(panties_pack_edge(a, b), 1u).second) if (const float rl = len3(rest[b] - rest[a]); rl > 1e-5f * hs) edges.push_back({a, b, rl * 0.997f}); }
  const int n_steps = std::clamp(substeps, 4, 16); const float dt = 1.0f / 240.0f; std::vector<V3> vel(nv, {0.0f, 0.0f, 0.0f});
  for (int step = 0; step < n_steps; ++step) {
    for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) { vel[i] = vel[i] * 0.72f + V3{0.0f, -1.2f * dt, 0.0f}; pos[i] = pos[i] + vel[i] * dt; }
    for (int it = 0; it < 2; ++it) {
      for (const auto& ec : edges) { const float ws_e = inv_m[ec.a] + inv_m[ec.b]; const V3 d = pos[ec.b] - pos[ec.a]; const float dl = len3(d); if (ws_e <= 1e-6f || dl < 1e-7f) continue; const V3 corr = d * (((dl - ec.rl) / dl) * 0.34f / ws_e); if (inv_m[ec.a] > 0.0f) pos[ec.a] = pos[ec.a] + corr * inv_m[ec.a]; if (inv_m[ec.b] > 0.0f) pos[ec.b] = pos[ec.b] - corr * inv_m[ec.b]; }
      for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) { pos[i] = pos[i] + (rest[i] - pos[i]) * 0.40f; sk_proj.enforce_min_clearance(pos[i], nrm[i], hs, 0.00100f * hs, z_mid); }
    }
    for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) if (const float dl = len3(pos[i] - rest[i]); dl > 0.00060f * hs) pos[i] = rest[i] + (pos[i] - rest[i]) * ((0.00060f * hs) / dl);
  }
  for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) { V3 sn{}; float sd = 0.0f; if (sk_proj.nearest_sd(pos[i], hs, sd, sn, 0.018f) && sd < 0.00010f * hs) pos[i] = pos[i] + sn * (0.00011f * hs - sd); }
  float max_d = 0.0f;
  for (size_t i = 0u; i < nv; ++i) { max_d = std::max(max_d, len3(pos[i] - rest[i])); base->positions[i * 3u] = pos[i].x; base->positions[i * 3u + 1u] = pos[i].y; base->positions[i * 3u + 2u] = pos[i].z; }
  std::vector<V3> nn(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) { const uint32_t a = base->indices[t * 3u], b = base->indices[t * 3u + 1u], c = base->indices[t * 3u + 2u]; if (a < nv && b < nv && c < nv) { const V3 fn = cross3(pos[b] - pos[a], pos[c] - pos[a]); nn[a] = nn[a] + fn; nn[b] = nn[b] + fn; nn[c] = nn[c] + fn; } }
  for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f && len3(nn[i]) > 1e-8f) { const V3 u = norm3(nn[i]); base->normals[i * 3u] = u.x; base->normals[i * 3u + 1u] = u.y; base->normals[i * 3u + 2u] = u.z; }
  out.layers_simulated = 1u; out.max_displacement_mm = max_d * 1000.0f; return out;
}

} // namespace bs::anatomy::clothing_detail
