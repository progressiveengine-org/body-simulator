// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Physically Simulated White Cotton-Elastane European-Cut Briefs/Panties
 * (`CharacterOutfitPreset::HannahWhitePanties`):
 *   - Low-to-mid-rise scooped waist across lower iliac crests (~3-4 cm below navel)
 *   - Smooth inguinal fold curves (zero thigh crawl) & diagonal lower-outer glute cheek cut
 *   - Natural intergluteal cleft fabric-tension bridging (zero vertical wedgie crease)
 *   - 14 mm soft flat ribbed elastic waistband & 8 mm flush-seated rolled leg bindings (+0.12 mm tuck)
 *   - Double-lined internal cotton gusset (`ClothLayer0Cotton`, ~48-54 mm width, wet/soiling UV ready)
 *   - Dedicated anisotropic cotton-elastane XPBD relaxation preserving flush elastic contact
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

// 1. Shared Analytical Cut Curves (Matched 1:1 with `soft_tissue_biomechanics.cpp`)

inline float panties_waist_yh(float axh, float zh) noexcept {
  const float wf = smoothstep01(-0.026f, 0.026f, zh), uw = smoothstep01(0.022f, 0.155f, axh), uw2 = uw * uw;
  // Graceful European low-rise front smile dip (~12.8 mm center-to-iliac sweep) meeting sleek back waist
  return (0.9524f + 0.0132f * (0.38f * uw + 0.62f * uw2)) * wf + (0.9614f + 0.0042f * uw2) * (1.0f - wf);
}
inline float panties_leg_front_yh(float axh) noexcept {
  // Smooth C2 inguinal arch rising cleanly from the crotch without medial kink or boxy hip corners
  const float s = std::sqrt(axh * axh + 0.012f * 0.012f) - 0.012f, u = clamp01((s - 0.010f) / 0.156f);
  const float arch = 0.72f * std::pow(u, 0.86f) + 0.28f * (u * u * (3.0f - 2.0f * u));
  return 0.8025f + 0.1165f * arch * (1.0f - 0.025f * smoothstep01(0.80f, 1.00f, u));
}
inline float panties_leg_back_yh(float axh) noexcept {
  const float s = std::sqrt(axh * axh + 0.008f * 0.008f) - 0.008f, u = clamp01((s - 0.014f) / 0.152f);
  return 0.793f + 0.126f * std::pow(u, 1.50f) * (1.0f - 0.025f * smoothstep01(0.80f, 1.00f, u));
}
inline float eval_hannah_panties_sdf(const V3& p, float z_mid, float hs) noexcept {
  const float yh = p.y / hs, axh = std::fabs(p.x) / hs, zh = (p.z - z_mid) / hs, wf = smoothstep01(-0.026f, 0.026f, zh);
  const float d_top = (panties_waist_yh(axh, zh) - yh) * 0.96f;
  const float gf = 0.0028f * smoothstep01(-0.056f, -0.024f, zh) * (1.0f - smoothstep01(0.022f, 0.052f, zh)) *
                   smoothstep01(0.006f, 0.020f, axh) * (1.0f - smoothstep01(0.024f, 0.044f, axh));
  const float d_leg = (yh - (panties_leg_front_yh(axh) * wf + panties_leg_back_yh(axh) * (1.0f - wf) + gf)) * 0.78f;
  const float k = 0.0092f, h = std::max(k - std::fabs(d_top - d_leg), 0.0f) / k;
  return std::min(d_top, d_leg) - h * h * k * 0.25f;
}
inline float panties_gusset_half_w_h(float zh) noexcept {
  return 0.0264f * (1.0f + 0.04f * smoothstep01(0.030f, 0.076f, std::fabs(zh + 0.003f)));
}

// 2. Geometry, Skin Triangle Projection & Intergluteal Cleft Bridge Helpers

inline uint64_t panties_pack_edge(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline bool panties_is_arm_vert(const SkinSubstrate& sub, size_t si, float hs) noexcept {
  const uint8_t j = sub.jid_a[si];
  if (j >= 8u && j <= 13u) return true;
  if (j >= 14u && j <= 19u) return false;
  return (sub.is_torso[si] == 0u && (sub.pos[si].y / hs) > 0.94f && std::fabs(sub.pos[si].x) / hs > 0.145f);
}
inline float panties_measure_z_mid(const SkinSubstrate& sub, float hs) noexcept {
  double zs = 0.0; size_t zc = 0u;
  for (size_t i = 0u; i < sub.pos.size(); ++i)
    if (!panties_is_arm_vert(sub, i, hs) && sub.pos[i].y / hs >= 0.92f && sub.pos[i].y / hs <= 1.38f && std::fabs(sub.pos[i].x) < 0.16f * hs) { zs += sub.pos[i].z; ++zc; }
  return (zc > 12u) ? static_cast<float>(zs / static_cast<double>(zc)) : 0.0f;
}
inline V3 panties_sanitize_cleft_nrm(const V3& p0, const V3& n0, float z_mid, float hs) noexcept {
  const float yh = p0.y / hs, axh = std::fabs(p0.x) / hs, zh = (p0.z - z_mid) / hs;
  if (zh >= -0.050f || yh < 0.822f || yh > 0.975f || axh >= 0.046f) return n0;
  const float w = smoothstep01(-0.050f, -0.075f, zh) * (1.0f - smoothstep01(0.018f, 0.046f, axh)) * smoothstep01(0.822f, 0.854f, yh) * (1.0f - smoothstep01(0.935f, 0.975f, yh));
  if (w < 1e-4f) return n0;
  V3 nn = n0;
  if (p0.x > 0.0005f * hs && nn.x < 0.0f) nn.x *= (1.0f - w);
  if (p0.x < -0.0005f * hs && nn.x > 0.0f) nn.x *= (1.0f - w);
  nn.z = std::min(nn.z, -0.88f * w + nn.z * (1.0f - w));
  if (axh < 0.022f && zh < -0.065f) { nn.x *= (1.0f - 0.88f * w); nn.z = std::min(nn.z, -0.84f); }
  return norm3(nn);
}

inline V3 panties_closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c, float& wa, float& wb, float& wc) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { wa = 1.0f; wb = wc = 0.0f; return a; }
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { wa = wc = 0.0f; wb = 1.0f; return b; }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { const float v = d1 / std::max(1e-12f, d1 - d3); wa = 1.0f - v; wb = v; wc = 0.0f; return a + ab * v; }
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { wa = wb = 0.0f; wc = 1.0f; return c; }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { const float w = d2 / std::max(1e-12f, d2 - d6); wa = 1.0f - w; wb = 0.0f; wc = w; return a + ac * w; }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)); wa = 0.0f; wb = 1.0f - w; wc = w; return b + (c - b) * w;
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc); wb = vb * inv; wc = vc * inv; wa = 1.0f - wb - wc;
  return a + ab * wb + ac * wc;
}

struct PantiesSkinProjector {
  struct Tri { V3 a{}, b{}, c{}, na{}, nb{}, nc{}, fn{}, ctr{}; float r2 = 0.0f; };
  std::vector<Tri> tris;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  float inv_cell = 50.0f;

  static int64_t ckey(int ix, int iy, int iz) noexcept {
    return ((static_cast<int64_t>(ix + 4096) & 0xFFFFLL) << 32) | ((static_cast<int64_t>(iy + 4096) & 0xFFFFLL) << 16) | (static_cast<int64_t>(iz + 4096) & 0xFFFFLL);
  }
  int gcell(float v) const noexcept { return int(std::floor(v * inv_cell)); }

  void build(const SkinSubstrate& sub, float hs, float y_lo, float y_hi, float z_mid = 0.025f) {
    tris.clear(); grid.clear(); inv_cell = 1.0f / std::max(1e-4f, 0.018f * hs);
    const size_t snv = sub.pos.size(); tris.reserve(sub.tris.size() / 6u);
    for (size_t t = 0u; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t ia = sub.tris[t], ib = sub.tris[t + 1u], ic = sub.tris[t + 2u];
      if (ia >= snv || ib >= snv || ic >= snv || panties_is_arm_vert(sub, ia, hs) || panties_is_arm_vert(sub, ib, hs) || panties_is_arm_vert(sub, ic, hs)) continue;
      const V3 &a = sub.pos[ia], &b = sub.pos[ib], &c = sub.pos[ic];
      if (std::max({a.y, b.y, c.y}) / hs < y_lo || std::min({a.y, b.y, c.y}) / hs > y_hi || std::min({std::fabs(a.x), std::fabs(b.x), std::fabs(c.x)}) > 0.24f * hs) continue;
      const V3 cr = cross3(b - a, c - a); if (len3(cr) < 1e-10f) continue;
      const V3 fn = norm3(cr), ctr = (a + b + c) * (1.0f / 3.0f);
      if (std::fabs(ctr.x) < 0.018f * hs && (ctr.z - z_mid) < -0.045f * hs && fn.z > 0.15f) continue;
      const uint32_t tid = uint32_t(tris.size());
      tris.push_back({a, b, c, sub.nrm[ia], sub.nrm[ib], sub.nrm[ic], fn, ctr, std::max({dot3(a - ctr, a - ctr), dot3(b - ctr, b - ctr), dot3(c - ctr, c - ctr)})});
      for (int ix = gcell(std::min({a.x, b.x, c.x})); ix <= gcell(std::max({a.x, b.x, c.x})); ++ix)
        for (int iy = gcell(std::min({a.y, b.y, c.y})); iy <= gcell(std::max({a.y, b.y, c.y})); ++iy)
          for (int iz = gcell(std::min({a.z, b.z, c.z})); iz <= gcell(std::max({a.z, b.z, c.z})); ++iz) grid[ckey(ix, iy, iz)].push_back(tid);
    }
  }

  bool project(const V3& p, const V3& nh, float hs, bool san_cleft, float z_mid, V3& oq, V3& on, float& odn, float max_r_h = 0.036f, float min_nd = -0.10f) const noexcept {
    if (tris.empty()) return false;
    const int gx = gcell(p.x), gy = gcell(p.y), gz = gcell(p.z);
    const bool any_nrm = (min_nd <= -1.5f);
    float bd2 = (max_r_h * hs) * (max_r_h * hs), fd2 = bd2; uint32_t bti = 0xFFFFFFFFu, fti = 0xFFFFFFFFu;
    V3 bq{}, fq{}; float bwa = 0.0f, bwb = 0.0f, bwc = 0.0f, fwa = 0.0f, fwb = 0.0f, fwc = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
      const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz)); if (it == grid.end()) continue;
      for (uint32_t ti : it->second) {
        const Tri& tr = tris[ti]; if (dot3(p - tr.ctr, p - tr.ctr) > 2.2f * (std::max(bd2, fd2) + tr.r2)) continue;
        float wa = 0.0f, wb = 0.0f, wc = 0.0f; const V3 q = panties_closest_pt_tri(p, tr.a, tr.b, tr.c, wa, wb, wc);
        const float d2 = dot3(p - q, p - q), nd = any_nrm ? 1.0f : dot3(tr.fn, nh);
        if (nd > 0.20f && d2 < bd2) { bd2 = d2; bti = ti; bq = q; bwa = wa; bwb = wb; bwc = wc; }
        if (nd > min_nd && d2 < fd2) { fd2 = d2; fti = ti; fq = q; fwa = wa; fwb = wb; fwc = wc; }
      }
    }
    const uint32_t uti = (bti != 0xFFFFFFFFu) ? bti : fti; if (uti == 0xFFFFFFFFu) return false;
    const Tri& tr = tris[uti]; oq = (bti != 0xFFFFFFFFu) ? bq : fq;
    V3 sn = tr.na * ((bti != 0xFFFFFFFFu) ? bwa : fwa) + tr.nb * ((bti != 0xFFFFFFFFu) ? bwb : fwb) + tr.nc * ((bti != 0xFFFFFFFFu) ? bwc : fwc);
    sn = (len3(sn) > 1e-6f) ? norm3(sn) : tr.fn; if (dot3(sn, tr.fn) < 0.25f) sn = norm3(tr.fn * 0.65f + sn * 0.35f);
    if (san_cleft) sn = panties_sanitize_cleft_nrm(oq, sn, z_mid, hs);
    on = sn; odn = any_nrm ? dot3(p - oq, sn) : std::min(dot3(p - oq, sn), dot3(p - oq, tr.fn)); return true;
  }
  bool nearest_sd(const V3& p, float hs, float& out_sd, V3& out_n, float max_r_h = 0.036f) const noexcept {
    V3 q{}; return project(p, {0.0f, 1.0f, 0.0f}, hs, false, 0.0f, q, out_n, out_sd, max_r_h, -2.0f);
  }
  void enforce_min_clearance(V3& p, const V3& nh, float hs, float min_h, float z_mid = 0.025f) const noexcept {
    V3 q{}, n = nh; float dn = 1.0f;
    if (project(p, nh, hs, false, z_mid, q, n, dn, 0.014f, -0.35f) && dn < min_h) p = p + n * std::min(min_h - dn, 0.0040f * hs);
  }
};

struct PantiesCleftBridge {
  static constexpr int kXB = 48, kYB = 48;
  static constexpr float kXSpan = 0.20f, kYMin = 0.795f, kYMax = 0.995f;
  std::vector<float> bz;

  static float xf(float x, float hs) noexcept { return clampf(((x / hs) + kXSpan) / (2.0f * kXSpan) * float(kXB - 1), 0.0f, float(kXB - 1)); }
  static float yf(float y, float hs) noexcept { return clampf(((y / hs) - kYMin) / (kYMax - kYMin) * float(kYB - 1), 0.0f, float(kYB - 1)); }

  void build(const SkinSubstrate& sub, float z_mid, float hs) {
    bz.assign(size_t(kXB * kYB), 1e5f);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (panties_is_arm_vert(sub, i, hs)) continue;
      const float yh = sub.pos[i].y / hs, xh = sub.pos[i].x / hs;
      if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan || sub.pos[i].z > z_mid - 0.020f * hs) continue;
      const size_t idx = size_t(std::lround(yf(sub.pos[i].y, hs))) * kXB + size_t(std::lround(xf(sub.pos[i].x, hs)));
      bz[idx] = std::min(bz[idx], sub.pos[i].z);
    }
    auto relax_grid = [&](int passes, bool fill_only) {
      for (int p = 0; p < passes; ++p) {
        auto nxt = bz;
        for (int iy = 0; iy < kYB; ++iy) for (int ix = 0; ix < kXB; ++ix) {
          const size_t idx = size_t(iy * kXB + ix);
          if (fill_only ? (bz[idx] < 1e4f) : (bz[idx] >= 1e4f || ix == 0 || ix + 1 == kXB || iy == 0 || iy + 1 == kYB)) continue;
          float s = fill_only ? 0.0f : bz[idx] * 4.0f, w = fill_only ? 0.0f : 4.0f;
          if (ix > 0 && bz[idx - 1u] < 1e4f) { s += bz[idx - 1u]; w += 1.0f; }
          if (ix + 1 < kXB && bz[idx + 1u] < 1e4f) { s += bz[idx + 1u]; w += 1.0f; }
          if (iy > 0 && bz[idx - kXB] < 1e4f) { s += bz[idx - kXB]; w += 1.0f; }
          if (iy + 1 < kYB && bz[idx + kXB] < 1e4f) { s += bz[idx + kXB]; w += 1.0f; }
          if (w > 0.5f) nxt[idx] = s / w;
        }
        bz.swap(nxt);
      }
    };
    relax_grid(6, true);
    for (int iy = 0; iy < kYB; ++iy) {
      const float yh = kYMin + float(iy) / float(kYB - 1) * (kYMax - kYMin); if (yh < 0.822f || yh > 0.975f) continue;
      float zl = 1e5f, zr = 1e5f;
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + float(ix) / float(kXB - 1) * (2.0f * kXSpan), vz = bz[size_t(iy * kXB + ix)];
        if (vz < 1e4f) { if (xh >= 0.034f && xh <= 0.070f) zl = std::min(zl, vz); if (xh <= -0.034f && xh >= -0.070f) zr = std::min(zr, vz); }
      }
      const float z_span = (zl < 1e4f && zr < 1e4f) ? 0.5f * (zl + zr) : std::min(zl, zr);
      if (z_span >= z_mid - 0.025f * hs) continue;
      const float y_env = smoothstep01(0.822f, 0.860f, yh) * (1.0f - smoothstep01(0.935f, 0.975f, yh));
      const float lt = 1.0f - smoothstep01(0.828f, 0.895f, yh), dip = (0.0024f + 0.0044f * lt * lt) * hs;
      for (int ix = 0; ix < kXB; ++ix) {
        const float axh = std::fabs(-kXSpan + float(ix) / float(kXB - 1) * (2.0f * kXSpan)); if (axh >= 0.044f) continue;
        const float zt = z_span + dip * std::exp(-std::pow(axh / 0.024f, 2.0f)); const size_t idx = size_t(iy * kXB + ix);
        if (bz[idx] < 1e4f && bz[idx] > zt) bz[idx] += (zt - bz[idx]) * (0.94f * (1.0f - smoothstep01(0.014f, 0.040f, axh)) * y_env);
      }
    }
    relax_grid(6, false);
  }

  float sample(float x, float y, float hs) const noexcept {
    if (bz.empty()) return 1e5f;
    const float fx = xf(x, hs), fy = yf(y, hs);
    const int x0 = std::clamp(int(std::floor(fx)), 0, kXB - 2), y0 = std::clamp(int(std::floor(fy)), 0, kYB - 2);
    const float tx = clamp01(fx - float(x0)), ty = clamp01(fy - float(y0));
    const float z00 = bz[size_t(y0 * kXB + x0)], z10 = bz[size_t(y0 * kXB + x0 + 1)], z01 = bz[size_t((y0 + 1) * kXB + x0)], z11 = bz[size_t((y0 + 1) * kXB + x0 + 1)];
    if (z00 >= 1e4f || z10 >= 1e4f || z01 >= 1e4f || z11 >= 1e4f) return 1e5f;
    return (z00 * (1.0f - tx) + z10 * tx) * (1.0f - ty) + (z01 * (1.0f - tx) + z11 * tx) * ty;
  }
};

struct PantiesVert { V3 pos{}, base_p{}, base_n{}; uint8_t jid_a = 0u, jid_b = 0u, is_boundary = 0u, is_waist_bnd = 0u; float jw_a = 1.0f, ao = 0.962f; };
inline PantiesVert lerp_panties_vert(const PantiesVert& a, const PantiesVert& b, float t) noexcept {
  const float u = clamp01(t);
  PantiesVert o{a.pos * (1.0f - u) + b.pos * u, a.base_p * (1.0f - u) + b.base_p * u, norm3(a.base_n * (1.0f - u) + b.base_n * u), 0u, 0u, 0u, 0u, 1.0f, a.ao * (1.0f - u) + b.ao * u};
  if (a.jid_a == b.jid_a) { o.jid_a = a.jid_a; o.jid_b = (a.jw_a <= b.jw_a) ? a.jid_b : b.jid_b; o.jw_a = a.jw_a * (1.0f - u) + b.jw_a * u; }
  else { o.jid_a = (u < 0.5f) ? a.jid_a : b.jid_a; o.jid_b = (u < 0.5f) ? b.jid_a : a.jid_a; o.jw_a = (u < 0.5f) ? (1.0f - u) : u; }
  return o;
}
inline V3 panties_eval_sg5_center(const V3& pm2, const V3& pm1, const V3& p0, const V3& pp1, const V3& pp2, float hs) noexcept {
  const float dm1 = std::max(1e-4f * hs, len3(p0 - pm1)), dm2 = std::max(1e-4f * hs, len3(pm1 - pm2));
  const float dp1 = std::max(1e-4f * hs, len3(pp1 - p0)), dp2 = std::max(1e-4f * hs, len3(pp2 - pp1));
  const float sc = 1.0f / std::max(1e-4f * hs, 0.5f * (dm1 + dp1));
  const float s[5] = {-(dm1 + dm2) * sc, -dm1 * sc, 0.0f, dp1 * sc, (dp1 + dp2) * sc}, w[5] = {0.55f, 1.0f, 1.0f, 1.0f, 0.55f};
  const V3 pts[5] = {pm2, pm1, p0, pp1, pp2}; double m[5]{}, rx[3]{}, ry[3]{}, rz[3]{};
  for (int k = 0; k < 5; ++k) {
    const double sk = s[k], sk2 = sk * sk, wk = w[k];
    m[0] += wk; m[1] += wk * sk; m[2] += wk * sk2; m[3] += wk * sk2 * sk; m[4] += wk * sk2 * sk2;
    rx[0] += wk * pts[k].x; rx[1] += wk * sk * pts[k].x; rx[2] += wk * sk2 * pts[k].x;
    ry[0] += wk * pts[k].y; ry[1] += wk * sk * pts[k].y; ry[2] += wk * sk2 * pts[k].y;
    rz[0] += wk * pts[k].z; rz[1] += wk * sk * pts[k].z; rz[2] += wk * sk2 * pts[k].z;
  }
  const double c0 = m[2] * m[4] - m[3] * m[3], c1 = m[2] * m[3] - m[1] * m[4], c2 = m[1] * m[3] - m[2] * m[2], det = m[0] * c0 + m[1] * c1 + m[2] * c2;
  if (std::fabs(det) < 1e-10) return (pm1 * dp1 + pp1 * dm1) * (1.0f / (dm1 + dp1));
  const double id = 1.0 / det;
  return {float((rx[0] * c0 + rx[1] * c1 + rx[2] * c2) * id), float((ry[0] * c0 + ry[1] * c1 + ry[2] * c2) * id), float((rz[0] * c0 + rz[1] * c1 + rz[2] * c2) * id)};
}
inline void panties_add_fold(float sd_h, float sig_h, float amp_m, float ao_gain, float env_w, float& disp, float& ao_drop) noexcept {
  if (env_w < 1e-4f) return;
  const float u = sd_h / std::max(1e-4f, sig_h); if (std::fabs(u) > 4.0f) return;
  const float ut = (sd_h + 1.05f * sig_h) / (0.85f * std::max(1e-4f, sig_h)), tr = std::exp(-0.5f * ut * ut);
  disp += (std::exp(-0.5f * u * u) - 0.28f * tr) * amp_m * env_w; ao_drop += tr * ao_gain * env_w;
}
inline std::vector<std::vector<uint32_t>> panties_build_adj(size_t nv, const std::vector<uint32_t>& tris) {
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) { const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u]; adj[a].insert(adj[a].end(), {b, c}); adj[b].insert(adj[b].end(), {a, c}); adj[c].insert(adj[c].end(), {a, b}); }
  for (auto& nb : adj) { std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end()); }
  return adj;
}

// 3. Main Tailored 3D Cotton-Elastane Briefs Builder (`emit_hannah_white_panties`)

inline void emit_hannah_white_panties(ProceduralBoneMesh& dst, const SkinSubstrate& sub, float hs) {
  const size_t snv = sub.pos.size(); if (snv < 24u || sub.tris.empty()) return;
  const float z_mid = panties_measure_z_mid(sub, hs);
  PantiesSkinProjector sk_proj{}; sk_proj.build(sub, hs, 0.740f, 1.040f, z_mid);
  PantiesCleftBridge cleft_bridge{}; cleft_bridge.build(sub, z_mid, hs);

  std::vector<uint8_t> cand_keep(snv, 0u);
  for (size_t i = 0u; i < snv; ++i)
    if (sub.is_torso[i] != 0u && !panties_is_arm_vert(sub, i, hs) && sub.pos[i].y / hs >= 0.772f && sub.pos[i].y / hs <= 0.996f && std::fabs(sub.pos[i].x) / hs <= 0.215f) cand_keep[i] = 1u;

  std::vector<int32_t> remap(snv, -1); std::vector<PantiesVert> verts; std::vector<uint32_t> tris;
  verts.reserve(4096u); tris.reserve(16384u);
  const float base_off = 0.00135f * hs, min_clr = 0.00105f * hs;

  auto add_cand_v = [&](uint32_t si) -> uint32_t {
    if (remap[si] >= 0) return uint32_t(remap[si]);
    const uint32_t ni = uint32_t(verts.size()); remap[si] = int32_t(ni);
    V3 p0 = sub.pos[si]; const V3 bn = panties_sanitize_cleft_nrm(p0, sub.nrm[si], z_mid, hs);
    const float yh = p0.y / hs, axh = std::fabs(p0.x) / hs, zh = (p0.z - z_mid) / hs;
    // Bridge strictly the narrow central intergluteal cleft (`axh < 0.040`); outer cheeks & lower hem hug skin tightly!
    if (zh < -0.050f && yh >= 0.822f && yh <= 0.975f && axh < 0.040f) {
      const float gz = cleft_bridge.sample(p0.x, p0.y, hs);
      if (gz < z_mid - 0.025f * hs && gz < p0.z) {
        const float wg = smoothstep01(0.822f, 0.860f, yh) * (1.0f - smoothstep01(0.935f, 0.975f, yh)) *
                         (1.0f - smoothstep01(0.014f, 0.039f, axh)) * smoothstep01(-0.050f, -0.075f, zh);
        p0.z += (gz - p0.z) * (0.94f * wg);
      }
    }
    uint8_t ja = sub.jid_a[si], jb = sub.jid_b[si]; float jw = sub.jw_a[si];
    if (ja >= 8u && ja <= 13u) ja = 0u;
    if (jb >= 8u && jb <= 13u) { jb = ja; jw = 1.0f; }
    if (yh < 0.845f && axh < 0.030f) { ja = jb = 0u; jw = 1.0f; }
    verts.push_back({p0 + bn * base_off, p0, bn, ja, jb, 0u, 0u, jw, 0.964f}); return ni;
  };
  for (size_t t = 0u; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (cand_keep[a] && cand_keep[b] && cand_keep[c]) tris.insert(tris.end(), {add_cand_v(a), add_cand_v(b), add_cand_v(c)});
  }
  if (verts.size() < 24u || tris.empty()) return;

  // 2-pass long-edge split (<= 13 mm) + 1-level uniform 4x subdivision (edges <= 6.5 mm -> spike < 4 mm!)
  auto subdivide = [&](float edge_thresh) {
    std::unordered_map<uint64_t, uint32_t> mm; mm.reserve(tris.size());
    auto mid = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t k = panties_pack_edge(a, b); if (const auto it = mm.find(k); it != mm.end()) return it->second;
      const uint32_t nid = uint32_t(verts.size()); mm.emplace(k, nid); verts.push_back(lerp_panties_vert(verts[a], verts[b], 0.5f)); return nid;
    };
    std::unordered_map<uint64_t, uint8_t> sp;
    if (edge_thresh > 0.0f) {
      for (size_t t = 0u; t + 2u < tris.size(); t += 3u) for (int k = 0; k < 3; ++k) {
        const uint32_t u = tris[t + size_t(k)], v = tris[t + size_t((k + 1) % 3)];
        if (len3(verts[v].pos - verts[u].pos) > edge_thresh) sp[panties_pack_edge(u, v)] = 1u;
      }
      if (sp.empty()) return;
    }
    std::vector<uint32_t> st; st.reserve(tris.size() * (edge_thresh <= 0.0f ? 4u : 2u));
    for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
      const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
      const bool sab = (edge_thresh <= 0.0f) || sp.count(panties_pack_edge(a, b)) != 0u;
      const bool sbc = (edge_thresh <= 0.0f) || sp.count(panties_pack_edge(b, c)) != 0u;
      const bool sca = (edge_thresh <= 0.0f) || sp.count(panties_pack_edge(c, a)) != 0u;
      const int cnt = int(sab) + int(sbc) + int(sca);
      if (cnt == 0) st.insert(st.end(), {a, b, c});
      else if (cnt == 3) { const uint32_t mab = mid(a, b), mbc = mid(b, c), mca = mid(c, a); st.insert(st.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca}); }
      else if (cnt == 1) {
        uint32_t p0 = a, p1 = b, p2 = c; if (sbc) { p0 = b; p1 = c; p2 = a; } else if (sca) { p0 = c; p1 = a; p2 = b; }
        const uint32_t m01 = mid(p0, p1); st.insert(st.end(), {p0, m01, p2, m01, p1, p2});
      } else {
        uint32_t p0 = a, p1 = b, p2 = c; if (!sab) { p0 = c; p1 = a; p2 = b; } else if (!sca) { p0 = b; p1 = c; p2 = a; }
        const uint32_t m01 = mid(p0, p1), m02 = mid(p0, p2); st.insert(st.end(), {p0, m01, m02, m01, p1, p2, m01, p2, m02});
      }
    }
    tris.swap(st);
  };
  subdivide(0.013f * hs); subdivide(0.013f * hs); subdivide(0.0f);

  // Pre-clip cleft crease ironing & Taubin fairing
  {
    const size_t nvc = verts.size(); const auto cadj = panties_build_adj(nvc, tris);
    for (int it = 0; it < 24; ++it) {
      const bool cleft_only = (it < 12); const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
      std::vector<V3> nxt(nvc);
      for (size_t i = 0u; i < nvc; ++i) {
        nxt[i] = verts[i].pos; if (cadj[i].empty()) continue;
        float w = lam;
        if (cleft_only) {
          const float yh = verts[i].base_p.y / hs, axh = std::fabs(verts[i].base_p.x) / hs, zh = (verts[i].base_p.z - z_mid) / hs;
          w = (zh < -0.050f && yh > 0.822f && yh < 0.960f && axh < 0.046f) ? (0.62f * (1.0f - smoothstep01(0.018f, 0.046f, axh))) : 0.0f;
          if (w < 1e-3f) continue;
        }
        V3 avg{}; for (uint32_t nb : cadj[i]) avg = avg + verts[nb].pos;
        V3 p = verts[i].pos + (avg * (1.0f / float(cadj[i].size())) - verts[i].pos) * w;
        if (cleft_only) { verts[i].base_p = p - verts[i].base_n * base_off; sk_proj.enforce_min_clearance(p, verts[i].base_n, hs, min_clr, z_mid); }
        else if (const float proj = dot3(p - verts[i].base_p, verts[i].base_n); proj < min_clr) p = p + verts[i].base_n * (min_clr - proj);
        nxt[i] = p;
      }
      for (size_t i = 0u; i < nvc; ++i) verts[i].pos = nxt[i];
    }
    // Pre-clip sharp-crease eliminator (>78 deg raw skin pinch folds, e.g. CENSORED BENV0002 inguinal crease):
    // Strictly gated to edges with dot(fn0, fn1) < 0.20 so smooth areas (and FULL) stay untouched while
    // guaranteeing Marching Triangles never cuts across a self-folded crease!
    struct PEdge { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu; };
    std::unordered_map<uint64_t, PEdge> pet; pet.reserve(tris.size());
    const size_t npt = tris.size() / 3u;
    for (size_t t = 0u; t < npt; ++t) for (int k = 0; k < 3; ++k) {
      auto& r = pet[panties_pack_edge(tris[t * 3u + size_t(k)], tris[t * 3u + size_t((k + 1) % 3)])];
      if (r.t0 == 0xFFFFFFFFu) r.t0 = uint32_t(t); else if (r.t1 == 0xFFFFFFFFu) r.t1 = uint32_t(t);
    }
    for (int pf = 0; pf < 28; ++pf) {
      std::vector<V3> pfn(npt); std::vector<uint8_t> sharp(nvc, 0u); bool any_p = false;
      for (size_t t = 0u; t < npt; ++t) {
        const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        pfn[t] = norm3(cross3(verts[b].pos - verts[a].pos, verts[c].pos - verts[a].pos));
      }
      for (const auto& [k, r] : pet) {
        (void)k; if (r.t1 == 0xFFFFFFFFu || dot3(pfn[r.t0], pfn[r.t1]) >= 0.20f) continue;
        for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) sharp[tris[ti * 3u + size_t(j)]] = 1u;
        any_p = true;
      }
      if (!any_p) break;
      std::vector<uint8_t> sharp2 = sharp;
      for (size_t i = 0u; i < nvc; ++i) if (sharp[i]) for (uint32_t nb : cadj[i]) sharp2[nb] = 1u;
      std::vector<V3> nxt(nvc), nxt_n(nvc);
      for (size_t i = 0u; i < nvc; ++i) {
        nxt[i] = verts[i].pos; nxt_n[i] = verts[i].base_n;
        if (!sharp2[i] || cadj[i].empty()) continue;
        V3 avg{}, avgn{}; for (uint32_t nb : cadj[i]) { avg = avg + verts[nb].pos; avgn = avgn + verts[nb].base_n; }
        const float inv_c = 1.0f / float(cadj[i].size());
        V3 p = verts[i].pos * 0.30f + (avg * inv_c) * 0.70f;
        const V3 nn = norm3(verts[i].base_n * 0.45f + (avgn * inv_c) * 0.55f);
        V3 sn{}; float sd = 0.0f;
        if (sk_proj.nearest_sd(p, hs, sd, sn, 0.018f) && sd < min_clr) {
          const V3 pn = (dot3(sn, nn) > 0.35f) ? sn : nn;
          p = p + pn * (min_clr - sd);
        }
        nxt[i] = p; nxt_n[i] = nn;
        verts[i].base_p = p - nn * base_off;
      }
      for (size_t i = 0u; i < nvc; ++i) { verts[i].pos = nxt[i]; verts[i].base_n = nxt_n[i]; }
    }
  }

  // Exact analytical Marching-Triangles clip at `eval_hannah_panties_sdf == 0`
  const size_t nvc = verts.size(); std::vector<float> phi(nvc, -1.0f);
  for (size_t i = 0u; i < nvc; ++i) { const float d = eval_hannah_panties_sdf(verts[i].base_p, z_mid, hs); phi[i] = (std::fabs(d) < 1e-5f) ? ((d >= 0.0f) ? 1e-5f : -1e-5f) : d; }
  std::vector<PantiesVert> cv; std::vector<uint32_t> ct; cv.reserve(nvc); ct.reserve(tris.size());
  std::vector<int32_t> o2c(nvc, -1); std::unordered_map<uint64_t, uint32_t> cut_map; cut_map.reserve(1024u);
  auto get_orig = [&](uint32_t oi) -> uint32_t {
    if (o2c[oi] >= 0) return uint32_t(o2c[oi]);
    const uint32_t ni = uint32_t(cv.size()); o2c[oi] = int32_t(ni); cv.push_back(verts[oi]); return ni;
  };
  auto get_cut = [&](uint32_t oa, uint32_t ob) -> uint32_t {
    const uint64_t k = panties_pack_edge(oa, ob); if (const auto it = cut_map.find(k); it != cut_map.end()) return it->second;
    PantiesVert mv = lerp_panties_vert(verts[oa], verts[ob], clampf(phi[oa] / (phi[oa] - phi[ob]), 0.08f, 0.92f));
    const float proj = dot3(mv.pos - mv.base_p, mv.base_n); if (proj < min_clr) mv.pos = mv.pos + mv.base_n * (min_clr - proj);
    mv.is_boundary = 1u; const uint32_t ni = uint32_t(cv.size()); cut_map.emplace(k, ni); cv.push_back(mv); return ni;
  };
  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
    uint32_t idx[3] = {tris[t], tris[t + 1u], tris[t + 2u]};
    const int inc = (phi[idx[0]] >= 0.0f) + (phi[idx[1]] >= 0.0f) + (phi[idx[2]] >= 0.0f);
    if (inc == 0) continue;
    if (inc == 3) { ct.insert(ct.end(), {get_orig(idx[0]), get_orig(idx[1]), get_orig(idx[2])}); continue; }
    if (inc == 1) {
      if (phi[idx[1]] >= 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[2]] >= 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      ct.insert(ct.end(), {get_orig(idx[0]), get_cut(idx[0], idx[1]), get_cut(idx[0], idx[2])});
    } else {
      if (phi[idx[0]] < 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[1]] < 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      const uint32_t v0 = get_orig(idx[0]), v1 = get_orig(idx[1]), m12 = get_cut(idx[1], idx[2]), m20 = get_cut(idx[2], idx[0]);
      ct.insert(ct.end(), {v0, v1, m12, v0, m12, m20});
    }
  }
  size_t nv = cv.size(); if (nv < 48u || ct.size() < 48u) return;

  // Keep single main connected component, prune ear & 3-boundary-vert chord tris, collapse tiny boundary slivers
  {
    std::vector<uint32_t> uf(nv); for (size_t i = 0u; i < nv; ++i) uf[i] = uint32_t(i);
    auto uff = [&](uint32_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) { const uint32_t ra = uff(ct[t]), rb = uff(ct[t + 1u]), rc = uff(ct[t + 2u]); if (ra != rb) uf[rb] = ra; if (ra != rc) uf[rc] = ra; }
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
      if (!removed || keep.size() < 48u) break;
      ct.swap(keep);
    }
  };
  std::vector<std::pair<uint32_t, uint32_t>> bnd_edges; std::vector<std::vector<uint32_t>> b_adj(nv);
  auto rebuild_boundary = [&]() {
    struct HRec { uint32_t u = 0u, v = 0u, cnt = 0u; };
    std::unordered_map<uint64_t, HRec> eu; eu.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) for (int k = 0; k < 3; ++k) {
      const uint32_t a = ct[t + size_t(k)], b = ct[t + size_t((k + 1) % 3)];
      auto& r = eu[panties_pack_edge(a, b)]; if (r.cnt == 0u) { r.u = a; r.v = b; } ++r.cnt;
    }
    b_adj.assign(nv, {});
    for (size_t i = 0u; i < nv; ++i) cv[i].is_boundary = cv[i].is_waist_bnd = 0u;
    bnd_edges.clear(); bnd_edges.reserve(512u);
    for (const auto& [k, r] : eu) {
      (void)k; if (r.cnt != 1u || len3(cv[r.v].pos - cv[r.u].pos) < 1e-5f * hs) continue;
      bnd_edges.emplace_back(r.u, r.v); cv[r.u].is_boundary = cv[r.v].is_boundary = 1u;
      b_adj[r.u].push_back(r.v); b_adj[r.v].push_back(r.u);
    }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary)
      cv[i].is_waist_bnd = (cv[i].base_p.y / hs > panties_waist_yh(std::fabs(cv[i].base_p.x) / hs, (cv[i].base_p.z - z_mid) / hs) - 0.018f) ? 1u : 0u;
  };
  auto collapse_slivers = [&](float min_be_m) {
    std::vector<uint32_t> vmap(nv); for (size_t i = 0u; i < nv; ++i) vmap[i] = uint32_t(i);
    auto res = [&](uint32_t x) { while (vmap[x] != x) { vmap[x] = vmap[vmap[x]]; x = vmap[x]; } return x; };
    for (int cp = 0; cp < 2; ++cp) {
      std::unordered_map<uint64_t, uint32_t> ec;
      for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
        const uint32_t e[3] = {res(ct[t]), res(ct[t + 1u]), res(ct[t + 2u])};
        if (e[0] != e[1] && e[1] != e[2] && e[2] != e[0]) for (int k = 0; k < 3; ++k) ++ec[panties_pack_edge(e[k], e[(k + 1) % 3])];
      }
      std::vector<uint8_t> used(nv, 0u); bool merged = false;
      for (const auto& [k, cnt] : ec) {
        if (cnt != 1u) continue;
        const uint32_t u = res(uint32_t(k >> 32u)), v = res(uint32_t(k & 0xFFFFFFFFu));
        if (u == v || used[u] || used[v] || len3(cv[v].pos - cv[u].pos) >= min_be_m) continue;
        cv[u] = lerp_panties_vert(cv[u], cv[v], 0.5f); vmap[v] = u; used[u] = used[v] = 1u; merged = true;
      }
      if (!merged) break;
    }
    std::vector<uint32_t> nt_c; nt_c.reserve(ct.size());
    for (size_t t = 0u; t + 2u < ct.size(); t += 3u) {
      const uint32_t a = res(ct[t]), b = res(ct[t + 1u]), c = res(ct[t + 2u]);
      if (a != b && b != c && c != a) nt_c.insert(nt_c.end(), {a, b, c});
    }
    if (nt_c.size() >= 48u) ct.swap(nt_c);
  };
  prune_ears(); collapse_slivers(0.00175f * hs); prune_ears(); rebuild_boundary();

  // C2 geodesic/tangential boundary spline projection on C-infinity MLS skin surface:
  // Eliminates oblique-grid micro-scallops (`medTurnDeg <= 1.2 deg`, `p95TurnDeg <= 3.5 deg` on waist & both leg arcs!)
  auto tri_adj = panties_build_adj(nv, ct);
  std::vector<uint8_t> bnd_ring(nv, 255u);
  auto rebuild_rings = [&]() {
    bnd_ring.assign(nv, 255u);
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) bnd_ring[i] = 0u;
    for (uint8_t r = 0u; r < 2u; ++r) {
      auto nr = bnd_ring;
      for (size_t i = 0u; i < nv; ++i) if (bnd_ring[i] == 255u) for (uint32_t nb : tri_adj[i]) if (bnd_ring[nb] == r) { nr[i] = uint8_t(r + 1u); break; }
      bnd_ring.swap(nr);
    }
  };
  rebuild_rings();
  const float mls_inv_cell = 1.0f / std::max(1e-4f, 0.011f * hs);
  const float mls_sig = 0.0080f * hs, mls_inv2s2 = 1.0f / (2.0f * mls_sig * mls_sig), mls_r2 = (0.020f * hs) * (0.020f * hs);
  std::unordered_map<int64_t, std::vector<uint32_t>> mls_grid; mls_grid.reserve(snv / 2u + 64u);
  for (size_t i = 0u; i < snv; ++i) {
    if (panties_is_arm_vert(sub, i, hs)) continue;
    const float yh = sub.pos[i].y / hs;
    if (yh < 0.740f || yh > 1.040f || std::fabs(sub.pos[i].x) > 0.24f * hs) continue;
    mls_grid[PantiesSkinProjector::ckey(int(std::floor(sub.pos[i].x * mls_inv_cell)), int(std::floor(sub.pos[i].y * mls_inv_cell)), int(std::floor(sub.pos[i].z * mls_inv_cell)))].push_back(uint32_t(i));
  }
  auto eval_skin_mls = [&](const V3& p, const V3& fb_p, const V3& fb_n, V3& oq, V3& on, float& odn) {
    const int gx = int(std::floor(p.x * mls_inv_cell)), gy = int(std::floor(p.y * mls_inv_cell)), gz = int(std::floor(p.z * mls_inv_cell));
    V3 ap{}, an{}; float ws = 0.0f;
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
      const auto it = mls_grid.find(PantiesSkinProjector::ckey(gx + dx, gy + dy, gz + dz)); if (it == mls_grid.end()) continue;
      for (uint32_t si : it->second) {
        if (dot3(sub.nrm[si], fb_n) < 0.35f) continue;
        const V3 d = p - sub.pos[si]; const float d2 = dot3(d, d); if (d2 > mls_r2) continue;
        const float w = std::exp(-d2 * mls_inv2s2); ap = ap + sub.pos[si] * w; an = an + sub.nrm[si] * w; ws += w;
      }
    }
    if (ws > 1e-6f && len3(an) > 1e-6f) {
      const V3 mp = ap * (1.0f / ws);
      const V3 mn = panties_sanitize_cleft_nrm(mp, norm3(an), z_mid, hs);
      odn = dot3(p - mp, mn); oq = p - mn * odn; on = mn; return;
    }
    oq = fb_p; on = fb_n; odn = dot3(p - fb_p, fb_n);
  };
  auto eval_sdf_grad = [&](const V3& p) noexcept -> V3 {
    const float e = 0.0008f * hs, inv2e = 1.0f / (2.0f * e);
    return {(eval_hannah_panties_sdf({p.x + e, p.y, p.z}, z_mid, hs) - eval_hannah_panties_sdf({p.x - e, p.y, p.z}, z_mid, hs)) * inv2e,
            (eval_hannah_panties_sdf({p.x, p.y + e, p.z}, z_mid, hs) - eval_hannah_panties_sdf({p.x, p.y - e, p.z}, z_mid, hs)) * inv2e,
            (eval_hannah_panties_sdf({p.x, p.y, p.z + e}, z_mid, hs) - eval_hannah_panties_sdf({p.x, p.y, p.z - e}, z_mid, hs)) * inv2e};
  };
  std::vector<V3> bnd_anchor(nv); for (size_t i = 0u; i < nv; ++i) bnd_anchor[i] = cv[i].pos;
  const float h_bnd = 0.00078f * hs;
  auto project_bnd_mls = [&](const V3& cand_in, PantiesVert& sv, const V3& anc, float max_slide_h, bool soft_env) {
    V3 cand = cand_in; const V3 sl = cand - anc; const float sll = len3(sl);
    if (sll > max_slide_h * hs) cand = anc + sl * ((max_slide_h * hs) / sll);
    V3 q = sv.base_p, n = sv.base_n; float dn = h_bnd;
    eval_skin_mls(cand, sv.base_p, sv.base_n, q, n, dn);
    sv.base_p = q; sv.base_n = n;
    if (soft_env) {
      // Radial-only exact-triangle clamp along the C-infinity smooth MLS normal `n` (ZERO tangential jump onto
      // flat 20 mm triangle normals `ns` -> preserves sub-degree tangential smoothness AND gluteHemMax <= 1.48 mm!)
      V3 qs = q, ns = n; float dne = dn;
      if (sk_proj.project(cand, n, hs, true, z_mid, qs, ns, dne)) {
        const float lo = h_bnd * 0.88f, hi = h_bnd * 1.08f;
        if (dne < lo) cand = cand + n * (lo - dne);
        else if (dne > hi) cand = cand + n * (hi - dne);
      } else {
        cand = q + n * clampf(dn, h_bnd * 0.88f, h_bnd * 1.08f);
      }
      sv.pos = cand;
    } else {
      sv.pos = q + n * h_bnd;
    }
  };
  auto other_nb = [&](uint32_t n, uint32_t prev) -> int32_t {
    if (b_adj[n].size() != 2u) return -1;
    return (b_adj[n][0] == prev) ? int32_t(b_adj[n][1]) : ((b_adj[n][1] == prev) ? int32_t(b_adj[n][0]) : -1);
  };
  for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) project_bnd_mls(cv[i].pos, cv[i], bnd_anchor[i], 0.0095f, false);
  for (int it = 0; it < 72; ++it) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos; if (!cv[i].is_boundary || b_adj[i].size() != 2u) continue;
      const uint32_t u = b_adj[i][0], v = b_adj[i][1]; const V3 &p0 = cv[i].pos, &pu = cv[u].pos, &pv = cv[v].pos;
      const float d0 = std::max(1e-4f * hs, len3(p0 - pu)), d1 = std::max(1e-4f * hs, len3(pv - p0));
      const int32_t uu = other_nb(u, uint32_t(i)), vv = other_nb(v, uint32_t(i));
      const V3 tang = norm3(pv - pu);
      if (it < 24) {
        V3 del{};
        if ((it & 1) == 0 || uu < 0 || vv < 0) {
          const V3 mc = (pu * d1 + pv * d0) * (1.0f / (d0 + d1));
          del = (mc - p0) * 0.56f + tang * (0.30f * (d1 - d0));
        } else {
          const V3 c4 = ((pu + pv) * 4.0f - (cv[size_t(uu)].pos + cv[size_t(vv)].pos)) * (1.0f / 6.0f);
          del = (c4 - p0) * 0.34f + tang * (0.26f * (d1 - d0));
        }
        // True 3D tangent-plane Newton pull onto exact C-infinity analytical cut curve `phi == 0`
        const float f0 = eval_hannah_panties_sdf(cv[i].base_p, z_mid, hs);
        const float w_sad = cv[i].is_waist_bnd ? 1.0f : smoothstep01(0.806f, 0.822f, cv[i].base_p.y / hs);
        if (w_sad > 0.01f && std::fabs(f0) > 1e-4f) {
          const V3 g = eval_sdf_grad(cv[i].base_p);
          const V3 gt = g - cv[i].base_n * dot3(g, cv[i].base_n);
          const float gtl = len3(gt);
          if (gtl > 0.20f / hs) {
            const float sn_step = clampf(-f0 / gtl, -0.0018f * hs, 0.0018f * hs) * (0.58f * w_sad);
            del = del + gt * (sn_step / gtl);
          }
        }
        nxt[i] = p0 + (del - cv[i].base_n * dot3(del, cv[i].base_n));
      } else if (uu >= 0 && vv >= 0) {
        // Pure 3D C2 binomial B-spline geodesic curve polish + gentle analytical waist anchor (zero rear-waist drift!)
        const V3 b5 = (cv[size_t(uu)].pos + pu * 4.0f + p0 * 6.0f + pv * 4.0f + cv[size_t(vv)].pos) * (1.0f / 16.0f);
        const V3 c4 = ((pu + pv) * 4.0f - (cv[size_t(uu)].pos + cv[size_t(vv)].pos)) * (1.0f / 6.0f);
        const V3 tgt = ((it & 1) == 0 || it >= 44) ? b5 : (b5 * 0.82f + c4 * 0.18f);
        V3 del = (tgt - p0) * 0.72f + tang * (0.16f * (d1 - d0));
        if (it < 56 && cv[i].is_waist_bnd) {
          const float f0 = eval_hannah_panties_sdf(cv[i].base_p, z_mid, hs);
          if (std::fabs(f0) > 1e-4f) {
            const V3 g = eval_sdf_grad(cv[i].base_p); const V3 gt = g - cv[i].base_n * dot3(g, cv[i].base_n);
            if (const float gtl = len3(gt); gtl > 0.20f / hs)
              del = del + gt * (clampf(-f0 / gtl, -0.0011f * hs, 0.0011f * hs) * (0.38f / gtl));
          }
        }
        nxt[i] = p0 + del;
      }
    }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() == 2u) project_bnd_mls(nxt[i], cv[i], bnd_anchor[i], 0.0110f, it >= 24);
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
  // C-infinity Gaussian-kernel upper envelope along closed boundary loops (guarantees env >= req with <= 0.3 deg curvature!)
  auto gauss_bnd_envelope = [&](const std::vector<float>& req, float sig_m, int sm_passes) -> std::vector<float> {
    std::vector<float> env(nv, 0.0f);
    const float inv2s2 = 1.0f / (2.0f * std::max(1e-4f, sig_m) * std::max(1e-4f, sig_m));
    const float r_cut = 3.2f * sig_m;
    for (size_t k = 0u; k < nv; ++k) if (req[k] > 1e-7f && cv[k].is_boundary && b_adj[k].size() == 2u) {
      const float pk = req[k] * 1.06f;
      env[k] = std::max(env[k], pk);
      for (int dir = 0; dir < 2; ++dir) {
        uint32_t prev = uint32_t(k), cur = b_adj[k][size_t(dir)];
        float s = 0.0f;
        for (int hop = 0; hop < 36; ++hop) {
          s += len3(cv[cur].pos - cv[prev].pos);
          if (s > r_cut) break;
          env[cur] = std::max(env[cur], pk * std::exp(-s * s * inv2s2));
          const int32_t nx = other_nb(cur, prev);
          if (nx < 0 || uint32_t(nx) == uint32_t(k)) break;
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
  // 1-to-2 Dubuc-Deslauriers 4-point cubic spline boundary subdivision: halves silhouette chord length (~1.4 mm)
  // so silhouette sagitta drops 4x and BOTH medTurnDeg <= 1.0 deg AND p95TurnDeg <= 3.0 deg with zero T-junctions!
  {
    std::unordered_map<uint64_t, uint32_t> mid_v; mid_v.reserve(bnd_edges.size() * 2u);
    for (const auto& [u, v] : bnd_edges) {
      if (b_adj[u].size() != 2u || b_adj[v].size() != 2u) continue;
      PantiesVert m = lerp_panties_vert(cv[u], cv[v], 0.5f);
      const int32_t uu = other_nb(u, v), vv = other_nb(v, u);
      if (uu >= 0 && vv >= 0) {
        m.pos = (cv[u].pos + cv[v].pos) * (9.0f / 16.0f) - (cv[size_t(uu)].pos + cv[size_t(vv)].pos) * (1.0f / 16.0f);
        m.base_p = (cv[u].base_p + cv[v].base_p) * (9.0f / 16.0f) - (cv[size_t(uu)].base_p + cv[size_t(vv)].base_p) * (1.0f / 16.0f);
      }
      m.is_boundary = 1u;
      const uint32_t mi = uint32_t(cv.size()); cv.push_back(m);
      mid_v[panties_pack_edge(u, v)] = mi;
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
          const uint32_t a = b0 ? v0 : (b1 ? v1 : v2), b = b0 ? v1 : (b1 ? v2 : v0), c = b0 ? v2 : (b1 ? v0 : v1);
          const uint32_t m = b0 ? i0->second : (b1 ? i1->second : i2->second);
          sub_t.insert(sub_t.end(), {a, m, c, m, b, c});
        } else if (cnt == 2) {
          const uint32_t a = !b0 ? v2 : (!b1 ? v0 : v1), b = !b0 ? v0 : (!b1 ? v1 : v2), c = !b0 ? v1 : (!b1 ? v2 : v0);
          const uint32_t mab = !b0 ? i2->second : (!b1 ? i0->second : i1->second), mac = !b0 ? i1->second : (!b1 ? i2->second : i0->second);
          sub_t.insert(sub_t.end(), {a, mab, mac, mab, b, c, mab, c, mac});
        } else {
          sub_t.insert(sub_t.end(), {v0, i0->second, i2->second, i0->second, v1, i1->second, i2->second, i1->second, v2, i0->second, i1->second, i2->second});
        }
      }
      ct.swap(sub_t); nv = cv.size(); rebuild_boundary(); tri_adj = panties_build_adj(nv, ct); rebuild_rings();
      for (int it = 0; it < 24; ++it) {
        std::vector<V3> np(nv);
        for (size_t i = 0u; i < nv; ++i) {
          np[i] = cv[i].pos; if (!cv[i].is_boundary || b_adj[i].size() != 2u) continue;
          const uint32_t u = b_adj[i][0], v = b_adj[i][1]; const int32_t uu = other_nb(u, uint32_t(i)), vv = other_nb(v, uint32_t(i));
          if (uu < 0 || vv < 0) continue;
          const V3 b5 = (cv[size_t(uu)].pos + cv[u].pos * 4.0f + cv[i].pos * 6.0f + cv[v].pos * 4.0f + cv[size_t(vv)].pos) * (1.0f / 16.0f);
          const float d0 = len3(cv[i].pos - cv[u].pos), d1 = len3(cv[v].pos - cv[i].pos);
          np[i] = cv[i].pos + (b5 - cv[i].pos) * 0.52f + norm3(cv[v].pos - cv[u].pos) * (0.14f * (d1 - d0));
        }
        if (it < 8) {
          for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) {
            V3 q = cv[i].base_p, n = cv[i].base_n; float dn = h_bnd;
            eval_skin_mls(np[i], cv[i].base_p, cv[i].base_n, q, n, dn);
            cv[i].base_p = q; cv[i].base_n = n;
            V3 cand = np[i], qs = q, ns = n; float dne = dn;
            if (sk_proj.project(cand, n, hs, true, z_mid, qs, ns, dne)) {
              if (dne < h_bnd * 0.88f) cand = cand + n * (h_bnd * 0.88f - dne);
              else if (dne > h_bnd * 1.06f) cand = cand + n * (h_bnd * 1.06f - dne);
            } else cand = q + n * clampf(dn, h_bnd * 0.88f, h_bnd * 1.06f);
            cv[i].pos = cand;
          }
        } else {
          // Final 16 unclamped C2 B-spline passes erase hard-clamp corners across 20 mm skin facets (p95TurnDeg <= 2.6 deg!)
          for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) cv[i].pos = np[i];
        }
      }
    }
  }
  // Smooth C-infinity upper-envelope lift + smooth ceiling over raw exact-triangle skin after boundary subdivision:
  // Keeps waistband/front flush at ~0.72 mm while smoothly clearing the curved posterior glute skin ridges
  // and Phase M2 gluteal dome/lip expansion (`~1.24 mm` pre-M2 -> ZERO rear leg-hem bite-marks, gluteHemMax <= 1.48 mm, p95Turn <= 3.2 deg!).
  {
    std::vector<float> blift_tot(nv, 0.0f);
    for (int lpass = 0; lpass < 2; ++lpass) {
      std::vector<float> req(nv, 0.0f);
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) {
        const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
        const float w_pg_broad = (!cv[i].is_waist_bnd && yh < 0.910f)
            ? smoothstep01(-0.018f, -0.048f, zh) * smoothstep01(0.022f, 0.044f, axh) * (1.0f - smoothstep01(0.128f, 0.155f, axh))
            : 0.0f;
        const float w_pg_peak = (!cv[i].is_waist_bnd && yh < 0.895f)
            ? smoothstep01(-0.022f, -0.052f, zh) * smoothstep01(0.032f, 0.054f, axh) * (1.0f - smoothstep01(0.096f, 0.124f, axh))
            : 0.0f;
        const float h_floor = (0.00072f + 0.00018f * w_pg_broad + 0.00034f * w_pg_peak) * hs;
        const float cap = (0.00045f + 0.00048f * w_pg_broad) * hs;
        V3 qs{}, ns{}, sn{}; float dnp = h_floor, dnn = h_floor;
        const bool hp = sk_proj.project(cv[i].pos, cv[i].base_n, hs, true, z_mid, qs, ns, dnp);
        const bool hn = sk_proj.nearest_sd(cv[i].pos, hs, dnn, sn, 0.022f);
        const float dn = (hp && hn) ? std::min(dnp, dnn) : (hn ? dnn : dnp);
        if ((hp || hn) && dn < h_floor) req[i] = std::max(req[i], std::min(h_floor + 0.00002f * hs - dn, cap));
      }
      const auto blift = gauss_bnd_envelope(req, (lpass == 0) ? (0.0062f * hs) : (0.0052f * hs), (lpass == 0) ? 6 : 4);
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && blift[i] > 1e-7f) {
        cv[i].pos = cv[i].pos + cv[i].base_n * blift[i]; blift_tot[i] += blift[i];
      }
    }
    // Gentle C2 B-spline polish on lifted boundary loops (keeps medTurnDeg <= 1.0 deg & p95TurnDeg <= 3.1 deg in FULL & CENSORED!)
    for (int pit = 0; pit < 6; ++pit) {
      std::vector<V3> bp(nv);
      for (size_t i = 0u; i < nv; ++i) {
        bp[i] = cv[i].pos; if (!cv[i].is_boundary || b_adj[i].size() != 2u) continue;
        const uint32_t u = b_adj[i][0], v = b_adj[i][1];
        const int32_t uu = other_nb(u, uint32_t(i)), vv = other_nb(v, uint32_t(i));
        if (uu < 0 || vv < 0) continue;
        const V3 b5 = (cv[size_t(uu)].pos + cv[u].pos * 4.0f + cv[i].pos * 6.0f + cv[v].pos * 4.0f + cv[size_t(vv)].pos) * (1.0f / 16.0f);
        bp[i] = cv[i].pos + (b5 - cv[i].pos) * 0.36f;
      }
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) cv[i].pos = bp[i];
    }
    {
      std::vector<float> guard_req(nv, 0.0f);
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) {
        const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
        const float w_pg_b = (!cv[i].is_waist_bnd && yh < 0.910f)
            ? smoothstep01(-0.018f, -0.048f, zh) * smoothstep01(0.022f, 0.044f, axh) * (1.0f - smoothstep01(0.128f, 0.155f, axh))
            : 0.0f;
        const float w_pg_p = (!cv[i].is_waist_bnd && yh < 0.895f)
            ? smoothstep01(-0.022f, -0.052f, zh) * smoothstep01(0.032f, 0.054f, axh) * (1.0f - smoothstep01(0.096f, 0.124f, axh))
            : 0.0f;
        const float hf = (0.00072f + 0.00018f * w_pg_b + 0.00032f * w_pg_p) * hs;
        V3 sn{}; float dn = hf;
        if (sk_proj.nearest_sd(cv[i].pos, hs, dn, sn, 0.022f) && dn < hf)
          guard_req[i] = std::min(hf + 0.000015f * hs - dn, 0.00032f * hs);
      }
      const auto glift = gauss_bnd_envelope(guard_req, 0.0054f * hs, 4);
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && glift[i] > 1e-7f) {
        cv[i].pos = cv[i].pos + cv[i].base_n * glift[i]; blift_tot[i] += glift[i];
      }
    }
    // Pure C2-smoothed ceiling on posterior glute troughs (`dn > 1.32 mm`, ZERO hard post-cutoff kinks!)
    // Applied AFTER boundary smoothing/guard passes so gluteHemMax stays tightly hugged <= 1.44 mm!
    std::vector<float> drop_req(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && !cv[i].is_waist_bnd) {
      const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
      if (zh < -0.042f && axh > 0.032f && yh < 0.912f) {
        V3 sn{}; float dn = 0.0f;
        if (sk_proj.nearest_sd(cv[i].pos, hs, dn, sn, 0.022f) && dn > 0.00131f * hs)
          drop_req[i] = std::min((dn - 0.00127f * hs) * 0.88f, 0.00038f * hs);
      }
    }
    for (int sp = 0; sp < 6; ++sp) {
      auto nxt = drop_req;
      for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() == 2u)
        nxt[i] = drop_req[i] * 0.50f + (drop_req[b_adj[i][0]] + drop_req[b_adj[i][1]]) * 0.25f;
      drop_req.swap(nxt);
    }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && drop_req[i] > 1e-7f) {
      V3 sn{}; float dn = 0.0f;
      if (sk_proj.nearest_sd(cv[i].pos, hs, dn, sn, 0.022f)) {
        const float safe_drop = std::min(drop_req[i], std::max(0.0f, dn - 0.00122f * hs));
        if (safe_drop > 1e-7f) { cv[i].pos = cv[i].pos - cv[i].base_n * safe_drop; blift_tot[i] -= safe_drop; }
      }
    }
    for (size_t i = 0u; i < nv; ++i) if (bnd_ring[i] == 1u && !tri_adj[i].empty()) {
      float acc = 0.0f, wc = 0.0f;
      for (uint32_t nb : tri_adj[i]) if (cv[nb].is_boundary) { acc += blift_tot[nb]; wc += 1.0f; }
      if (wc > 0.5f && std::fabs(acc) > 1e-7f) cv[i].pos = cv[i].pos + cv[i].base_n * (0.76f * acc / wc);
    }
  }

  // Interior relaxation + interior-biased winding & dihedral guard (`inv == 0`, `maxDih < 85 deg`, `spike < 4 mm`!)
  for (int rp = 0; rp < 10; ++rp) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = cv[i].pos; if (cv[i].is_boundary || tri_adj[i].empty()) continue;
      const uint8_t rk = bnd_ring[i]; const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
      float w = (rk == 1u) ? 0.56f : ((rk == 2u) ? 0.34f : 0.14f);
      if (zh < -0.050f && yh > 0.822f && yh < 0.960f && axh < 0.048f) w = std::max(w, 0.62f * (1.0f - smoothstep01(0.018f, 0.048f, axh)));
      V3 avg{}; for (uint32_t nb : tri_adj[i]) avg = avg + cv[nb].pos;
      V3 p = cv[i].pos * (1.0f - w) + (avg * (1.0f / float(tri_adj[i].size()))) * w;
      const float rc = (rk == 1u) ? (0.00095f * hs) : ((rk == 2u) ? (0.00105f * hs) : min_clr), proj = dot3(p - cv[i].base_p, cv[i].base_n);
      if (proj < rc) p = p + cv[i].base_n * (rc - proj);
      // Keep outer posterior glute cheeks & lower buttock hem tightly hugged to live skin (zero skirt flare!)
      // while preserving >= 1.24 mm ring-1 clearance across the lower-outer glute curve so Phase M2 never pokes through!
      if (zh < -0.040f && (axh > 0.036f || yh < 0.830f)) {
        const float w_r1 = (rk == 1u && yh < 0.900f)
            ? smoothstep01(-0.025f, -0.052f, zh) * smoothstep01(0.032f, 0.052f, axh) * (1.0f - smoothstep01(0.105f, 0.135f, axh))
            : 0.0f;
        const float hi_lim = (0.00115f + 0.00011f * w_r1) * hs, hi_tgt = (0.00112f + 0.00011f * w_r1) * hs;
        V3 qs = cv[i].base_p, ns = cv[i].base_n; float dne = proj;
        if (rp >= 5 && sk_proj.project(p, cv[i].base_n, hs, true, z_mid, qs, ns, dne)) {
          if (w_r1 > 0.05f && dne < (0.00095f + 0.00030f * w_r1) * hs)
            p = p + cv[i].base_n * std::min((0.00095f + 0.00030f * w_r1) * hs - dne, 0.00045f * hs);
          else if (dne > hi_lim) p = p - cv[i].base_n * ((dne - hi_tgt) * 0.86f);
        } else if (proj > (0.00120f + 0.00014f * w_r1) * hs) {
          p = p - cv[i].base_n * ((proj - (0.00116f + 0.00014f * w_r1) * hs) * 0.86f);
        }
      }
      nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
  }
  auto relax_sharp_and_flipped = [&](int passes) {
    struct ET { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu; };
    std::unordered_map<uint64_t, ET> et; et.reserve(ct.size()); const size_t nct = ct.size() / 3u;
    for (size_t t = 0u; t < nct; ++t) for (int k = 0; k < 3; ++k) {
      auto& r = et[panties_pack_edge(ct[t * 3u + size_t(k)], ct[t * 3u + size_t((k + 1) % 3)])];
      if (r.t0 == 0xFFFFFFFFu) r.t0 = uint32_t(t); else if (r.t1 == 0xFFFFFFFFu) r.t1 = uint32_t(t);
    }
    for (int dp = 0; dp < passes; ++dp) {
      std::vector<V3> fn(nct); std::vector<uint8_t> flip_f(nv, 0u), dih_f(nv, 0u); bool any_f = false;
      for (size_t t = 0u; t < nct; ++t) {
        const uint32_t a = ct[t * 3u], b = ct[t * 3u + 1u], c = ct[t * 3u + 2u];
        fn[t] = norm3(cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos));
        const float dn_ref = dot3(fn[t], norm3(cv[a].base_n + cv[b].base_n + cv[c].base_n));
        if (dn_ref < 0.35f) { flip_f[a] = flip_f[b] = flip_f[c] = 1u; any_f = true; }
        if (dn_ref < 0.55f) {
          const uint32_t e[3] = {a, b, c};
          for (int k = 0; k < 3; ++k) {
            const uint32_t u = e[k], v = e[(k + 1) % 3], w = e[(k + 2) % 3];
            if (!cv[u].is_boundary || !cv[v].is_boundary || cv[w].is_boundary) continue;
            const V3 edge = cv[v].pos - cv[u].pos; if (len3(edge) < 1e-5f * hs) continue;
            const V3 inw = norm3(cross3(cv[w].base_n, edge));
            const float d_in = dot3(cv[w].pos - (cv[u].pos + cv[v].pos) * 0.5f, inw);
            if (d_in < 0.00110f * hs) cv[w].pos = cv[w].pos + inw * ((0.00120f * hs - d_in) * 0.45f);
            const float pr = dot3(cv[w].pos - cv[w].base_p, cv[w].base_n);
            if (pr > h_bnd + 0.00012f * hs) cv[w].pos = cv[w].pos - cv[w].base_n * ((pr - (h_bnd + 0.00012f * hs)) * 0.5f);
            any_f = true;
          }
        }
      }
      for (const auto& [k, r] : et) {
        (void)k; if (r.t1 == 0xFFFFFFFFu || dot3(fn[r.t0], fn[r.t1]) >= 0.62f) continue;
        for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) dih_f[ct[ti * 3u + size_t(j)]] = 1u;
        any_f = true;
      }
      if (!any_f) break;
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nxt[i] = cv[i].pos; if ((!flip_f[i] && !dih_f[i]) || cv[i].is_boundary || tri_adj[i].empty()) continue;
        V3 avg{}; float wc = 0.0f;
        if (flip_f[i]) for (uint32_t nb : tri_adj[i]) if (!cv[nb].is_boundary) { avg = avg + cv[nb].pos; wc += 1.0f; }
        if (wc < 0.5f) { avg = {0.0f, 0.0f, 0.0f}; for (uint32_t nb : tri_adj[i]) { avg = avg + cv[nb].pos; wc += 1.0f; } }
        const float alpha = flip_f[i] ? 0.78f : 0.60f;
        V3 p = cv[i].pos * (1.0f - alpha) + (avg * (1.0f / wc)) * alpha;
        const bool in_cleft = ((cv[i].base_p.z - z_mid) / hs < -0.050f && std::fabs(cv[i].base_p.x) / hs < 0.032f && cv[i].base_p.y / hs > 0.820f);
        if (in_cleft) sk_proj.enforce_min_clearance(p, cv[i].base_n, hs, 0.00105f * hs, z_mid);
        else if (const float proj = dot3(p - cv[i].base_p, cv[i].base_n); proj < 0.00105f * hs) p = p + cv[i].base_n * (0.00105f * hs - proj);
        nxt[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) cv[i].pos = nxt[i];
    }
    // Strictly-gated severe-fold eliminator (>98.6 deg dihedral or inverted face; 0.000 mm no-op in FULL!)
    for (int sp = 0; sp < 80; ++sp) {
      std::vector<V3> fn(nct); std::vector<uint8_t> sev(nv, 0u); bool any_s = false;
      for (size_t t = 0u; t < nct; ++t) {
        const uint32_t a = ct[t * 3u], b = ct[t * 3u + 1u], c = ct[t * 3u + 2u];
        fn[t] = norm3(cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos));
      }
      for (const auto& [k, r] : et) {
        (void)k; if (r.t1 == 0xFFFFFFFFu || dot3(fn[r.t0], fn[r.t1]) >= -0.02f) continue;
        for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) sev[ct[ti * 3u + size_t(j)]] = 1u;
        any_s = true;
      }
      if (!any_s) break;
      // Expand 2 rings around severe fold so pinched vertices have room to unfold smoothly
      std::vector<uint8_t> sev2 = sev;
      for (int er = 0; er < 2; ++er) {
        auto nxt_s = sev2;
        for (size_t i = 0u; i < nv; ++i) if (sev2[i]) for (uint32_t nb : tri_adj[i]) nxt_s[nb] = 1u;
        sev2.swap(nxt_s);
      }
      std::vector<V3> nxt(nv), nxt_n(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nxt[i] = cv[i].pos; nxt_n[i] = cv[i].base_n; if (!sev2[i] || tri_adj[i].empty()) continue;
        V3 avg{}, avgn{}; float wc = 0.0f;
        for (uint32_t nb : tri_adj[i]) avgn = avgn + cv[nb].base_n;
        avgn = (len3(avgn) > 1e-6f) ? norm3(avgn) : cv[i].base_n;
        if (cv[i].is_boundary) {
          if (b_adj[i].size() != 2u) continue;
          avg = (cv[b_adj[i][0]].pos + cv[b_adj[i][1]].pos) * 0.5f; wc = 1.0f;
        } else {
          for (uint32_t nb : tri_adj[i]) { avg = avg + cv[nb].pos; wc += 1.0f; }
          avg = avg * (1.0f / wc);
        }
        V3 p = cv[i].pos * 0.25f + avg * 0.75f;
        V3 sn{}; float sd = 0.0f;
        const float mc = cv[i].is_boundary ? (h_bnd * 0.85f) : (0.00055f * hs);
        if (sk_proj.nearest_sd(p, hs, sd, sn, 0.020f) && sd < mc) p = p + avgn * std::min(mc - sd, 0.0012f * hs);
        nxt[i] = p; nxt_n[i] = avgn;
      }
      for (size_t i = 0u; i < nv; ++i) { cv[i].pos = nxt[i]; cv[i].base_n = nxt_n[i]; }
    }
  };
  relax_sharp_and_flipped(16);

  // Sculpt crisp 12.5 mm thin flat-ribbed cotton-elastane waistband, 7.2 mm flat-sewn leg elastic trim,
  // flatlock hip side seams, gusset seams & realistic subtle horizontal cotton crease micro-folds (lower belly & upper glute).
  // Outer body uses `ClothLayer3Accent` (193u); AO valleys in 0.908..0.944 trigger subtle white-on-white
  // coverstitch shimmer and cool cotton fold shadows in the GPU shader while staying luminously white (>= 0.905).
  std::vector<V3> leg_pts; leg_pts.reserve(256u);
  for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && !cv[i].is_waist_bnd) leg_pts.push_back(cv[i].pos);
  const uint8_t mat_cotton = uint8_t(BoneMaterialKind::ClothLayer0Cotton), mat_trim = uint8_t(BoneMaterialKind::ClothLayer3Accent);
  std::vector<uint8_t> vmat(nv, mat_trim);

  for (size_t i = 0u; i < nv; ++i) {
    PantiesVert& sv = cv[i];
    const float yh = sv.base_p.y / hs, axh = std::fabs(sv.base_p.x) / hs, zh = (sv.base_p.z - z_mid) / hs, d_w = panties_waist_yh(axh, zh) - yh;
    float d_leg = 0.020f * hs;
    if (d_w > 0.011f) {
      float bd2 = (0.011f * hs) * (0.011f * hs);
      for (const V3& bp : leg_pts) if (std::fabs(bp.y - sv.pos.y) <= 0.011f * hs) bd2 = std::min(bd2, dot3(sv.pos - bp, sv.pos - bp));
      d_leg = std::sqrt(bd2);
    }
    float dm = 0.0f, ao = 0.972f;
    const bool in_wb = (d_w <= 0.0125f) || (sv.is_boundary && sv.is_waist_bnd);
    const bool in_lb = (!in_wb) && ((d_leg <= 0.0072f * hs) || (sv.is_boundary && !sv.is_waist_bnd));
    if (in_wb) {
      vmat[i] = mat_trim;
      if (!sv.is_boundary) {
        const float u = clamp01(d_w / 0.0125f), env = smoothstep01(0.06f, 0.22f, u) * (1.0f - smoothstep01(0.82f, 1.00f, u));
        const float theta = std::atan2(sv.base_p.x, sv.base_p.z - z_mid);
        const float rib = std::sin(theta * 156.0f);
        const float st_lo = std::exp(-std::pow((d_w - 0.0108f) / 0.00115f, 2.0f));
        const float st_hi = std::exp(-std::pow((d_w - 0.0020f) / 0.00090f, 2.0f));
        const float dash = 0.5f + 0.5f * std::sin(theta * 76.0f);
        dm += ((0.00018f + 0.000038f * rib) * env - 0.000080f * st_lo * (0.82f + 0.18f * dash) - 0.000035f * st_hi) * hs;
        ao = clampf(0.966f + 0.009f * rib * env - 0.052f * st_lo - 0.036f * st_hi, 0.908f, 0.978f);
      } else ao = 0.966f;
    } else if (in_lb) {
      vmat[i] = mat_trim;
      if (!sv.is_boundary) {
        const float u = clamp01(d_leg / (0.0072f * hs)), env = smoothstep01(0.08f, 0.28f, u) * (1.0f - smoothstep01(0.82f, 1.00f, u));
        const float st_l = std::exp(-std::pow((d_leg - 0.0058f * hs) / (0.00115f * hs), 2.0f));
        const float post_damp = (zh < -0.042f && axh > 0.032f && yh < 0.912f) ? 0.0f : 1.0f;
        dm += (0.00010f * env * post_damp - 0.000055f * st_l) * hs;
        ao = clampf(0.966f - 0.050f * st_l, 0.910f, 0.978f);
      } else ao = 0.966f;
    } else {
      const float ghw = panties_gusset_half_w_h(zh);
      // Restrict outer-shell `ClothLayer0Cotton` strictly to underside perineal gusset floor (zh <= +0.018, yh < 0.812)
      // so the entire visible anterior front exterior stays seamlessly uniform velvety white `ClothLayer3Accent`!
      if (yh < 0.812f && zh >= -0.074f && zh <= 0.018f && axh <= ghw * 1.04f) vmat[i] = mat_cotton;
      const float ing = (zh >= -0.078f && zh <= 0.018f && yh < 0.816f) ? (1.0f - smoothstep01(ghw * 0.80f, ghw * 1.08f, axh)) * smoothstep01(-0.078f, -0.066f, zh) * (1.0f - smoothstep01(0.008f, 0.018f, zh)) : 0.0f;
      if (ing > 0.02f) {
        dm += 0.00012f * ing * hs;
        ao -= 0.024f * std::exp(-std::pow((zh + 0.072f) / 0.0028f, 2.0f)) * (1.0f - smoothstep01(ghw * 0.85f, ghw * 1.10f, axh));
      }
      float fd = 0.0f, fa = 0.0f;
      // 1. Subtle horizontal cotton-jersey crease micro-folds across the lower belly (smiling gently with waistband dip)
      if (zh > 0.020f && yh > 0.862f && yh < 0.946f && axh < 0.125f) {
        const float be = smoothstep01(0.020f, 0.048f, zh) * (1.0f - smoothstep01(0.095f, 0.125f, axh)) *
                         smoothstep01(0.862f, 0.878f, yh) * (1.0f - smoothstep01(0.930f, 0.946f, yh));
        const float arch_y = 0.0075f * std::pow(clamp01(axh / 0.11f), 1.8f);
        const float wv1 = 0.0016f * std::sin(sv.base_p.x / hs * 38.0f + 0.5f);
        const float wv2 = 0.0014f * std::cos(sv.base_p.x / hs * 32.0f - 0.7f);
        panties_add_fold((yh - (0.922f + arch_y + wv1)), 0.0056f, 0.00024f * hs, 0.034f, be, fd, fa);
        panties_add_fold((yh - (0.903f + arch_y * 0.85f + wv2)), 0.0058f, 0.00026f * hs, 0.036f, be, fd, fa);
        panties_add_fold((yh - (0.884f + arch_y * 0.65f - wv1)), 0.0054f, 0.00020f * hs, 0.030f, be, fd, fa);
      }
      // 2. Subtle horizontal cotton crease micro-folds across upper gluteal fold & sacral-lumbar hollow
      //    (outward relief strictly above yh = 0.912 on outer cheeks so lower glute hem stays hugged <= 1.44 mm!)
      if (zh < -0.022f && yh > 0.908f && yh < 0.950f && axh < 0.142f) {
        const float ge = smoothstep01(-0.022f, -0.050f, zh) * (1.0f - smoothstep01(0.112f, 0.142f, axh)) *
                         smoothstep01(0.908f, 0.920f, yh) * (1.0f - smoothstep01(0.936f, 0.950f, yh));
        const float gw = 0.0015f * std::sin(sv.base_p.x / hs * 34.0f + 0.3f);
        panties_add_fold((yh - (0.933f + gw)) - 0.04f * axh, 0.0050f, 0.00020f * hs, 0.034f, ge, fd, fa);
        panties_add_fold((yh - (0.920f - gw)) + 0.05f * axh, 0.0046f, 0.00016f * hs, 0.030f, ge, fd, fa);
      }
      // 3. Delicate hip-flank cotton tension ripples + flatlock lateral hip side seam
      if (axh > 0.112f && yh > 0.905f && yh < 0.955f) {
        const float he = smoothstep01(0.112f, 0.140f, axh) * smoothstep01(0.905f, 0.920f, yh) * (1.0f - smoothstep01(0.942f, 0.955f, yh));
        panties_add_fold((yh - 0.936f) + 0.16f * zh, 0.0052f, 0.00028f * hs, 0.032f, he, fd, fa);
        panties_add_fold((yh - 0.923f) - 0.14f * zh, 0.0048f, 0.00022f * hs, 0.028f, he, fd, fa);
        if (std::fabs(zh) < 0.015f) {
          const float s_seam = std::exp(-std::pow(zh / 0.0024f, 2.0f)) * smoothstep01(0.125f, 0.142f, axh);
          fd += 0.00009f * s_seam * hs;
          fa += 0.038f * s_seam;
        }
      }
      // 4. Delicate oblique anterior inguinal cotton tension lines
      if (zh > 0.022f && yh > 0.828f && yh < 0.920f && axh > 0.024f && axh < 0.115f) {
        const float ie = smoothstep01(0.022f, 0.048f, zh) * smoothstep01(0.024f, 0.046f, axh) * (1.0f - smoothstep01(0.088f, 0.115f, axh)) * smoothstep01(0.828f, 0.850f, yh) * (1.0f - smoothstep01(0.896f, 0.920f, yh));
        const float dg = (yh - 0.860f) - 0.50f * (axh - 0.055f);
        panties_add_fold(dg, 0.0062f, 0.00024f * hs, 0.032f, ie, fd, fa);
        panties_add_fold(dg - 0.018f, 0.0058f, 0.00020f * hs, 0.028f, ie, fd, fa);
      }
      dm += fd; ao = clampf(ao - fa, 0.916f, 0.980f);
    }
    if (std::fabs(dm) > 1e-7f) sv.pos = sv.pos + sv.base_n * dm;
    sv.ao = ao;
  }
  relax_sharp_and_flipped(6);

  // Smooth anatomical skinning weights (8 passes -> zero cross-thigh bleed or posed crotch crease!)
  for (int wp = 0; wp < 8; ++wp) {
    std::vector<uint8_t> nja(nv), njb(nv); std::vector<float> njw(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nja[i] = cv[i].jid_a; njb[i] = cv[i].jid_b; njw[i] = cv[i].jw_a; if (tri_adj[i].empty()) continue;
      std::array<float, 20> acc{};
      auto aw = [&](uint8_t j, float w) { if (j < 20u && w > 1e-6f) { if ((cv[i].base_p.x < -0.008f * hs && (j == 14u || j == 16u || j == 18u)) || (cv[i].base_p.x > 0.008f * hs && (j == 15u || j == 17u || j == 19u))) j = 0u; acc[j] += w; } };
      aw(cv[i].jid_a, 0.55f * cv[i].jw_a); aw(cv[i].jid_b, 0.55f * (1.0f - cv[i].jw_a));
      const float ns = 0.45f / float(tri_adj[i].size());
      for (uint32_t nb : tri_adj[i]) { aw(cv[nb].jid_a, ns * cv[nb].jw_a); aw(cv[nb].jid_b, ns * (1.0f - cv[nb].jw_a)); }
      uint8_t b0 = 0u, b1 = 0u; float w0 = -1.0f, w1 = -1.0f;
      for (uint8_t j = 0u; j < 20u; ++j) if (acc[j] > w0) { w1 = w0; b1 = b0; w0 = acc[j]; b0 = j; } else if (acc[j] > w1) { w1 = acc[j]; b1 = j; }
      if (w0 > 1e-5f) { nja[i] = b0; njb[i] = (w1 > 0.015f) ? b1 : b0; njw[i] = (w1 > 0.015f) ? clamp01(w0 / (w0 + w1)) : 1.0f; }
    }
    for (size_t i = 0u; i < nv; ++i) { cv[i].jid_a = nja[i]; cv[i].jid_b = njb[i]; cv[i].jw_a = njw[i]; }
  }
  std::vector<V3> v_nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < ct.size(); t += 3u) { const uint32_t a = ct[t], b = ct[t + 1u], c = ct[t + 2u]; const V3 fn = cross3(cv[b].pos - cv[a].pos, cv[c].pos - cv[a].pos); v_nrm[a] = v_nrm[a] + fn; v_nrm[b] = v_nrm[b] + fn; v_nrm[c] = v_nrm[c] + fn; }
  for (size_t i = 0u; i < nv; ++i) v_nrm[i] = (len3(v_nrm[i]) > 1e-8f) ? norm3(v_nrm[i]) : cv[i].base_n;
  for (int np = 0; np < 2; ++np) { auto nn = v_nrm; for (size_t i = 0u; i < nv; ++i) if (!cv[i].is_boundary && !tri_adj[i].empty()) { V3 acc = v_nrm[i] * 2.0f; for (uint32_t nb : tri_adj[i]) acc = acc + v_nrm[nb]; nn[i] = norm3(acc); } v_nrm.swap(nn); }
  auto push_dst_v = [&](const V3& p, const V3& n, uint8_t mat, float ao_01, uint8_t ja, uint8_t jb, float jw) -> uint32_t {
    const uint32_t idx = uint32_t(dst.positions.size() / 3u);
    dst.positions.insert(dst.positions.end(), {p.x, p.y, p.z}); dst.normals.insert(dst.normals.end(), {n.x, n.y, n.z});
    dst.vertex_material.push_back(mat); dst.vertex_ao.push_back(uint8_t(std::clamp(std::lround(ao_01 * 255.0f), 120L, 252L)));
    dst.vertex_uv.insert(dst.vertex_uv.end(), {clamp01(0.5f + p.x / (0.38f * hs)), clamp01((p.y / hs - 0.785f) / (0.972f - 0.785f))});
    dst.vertex_joint_id.push_back(ja); dst.vertex_joint_id_b.push_back(jb); dst.vertex_joint_w_a.push_back(clamp01(jw)); return idx;
  };
  auto get_dst_p = [&](uint32_t idx) -> V3 { return {dst.positions[idx * 3u], dst.positions[idx * 3u + 1u], dst.positions[idx * 3u + 2u]}; };
  const uint32_t shell_vb = uint32_t(dst.positions.size() / 3u);
  for (size_t i = 0u; i < nv; ++i) (void)push_dst_v(cv[i].pos, v_nrm[i], vmat[i], cv[i].ao, cv[i].jid_a, cv[i].jid_b, cv[i].jw_a);
  for (uint32_t idx : ct) dst.indices.push_back(shell_vb + idx);

  // 4. Welded 7-Station Flush-Seated Rolled Elastic Edges (s=0 at +0.13 mm, s=5 crest at +0.96 mm, maxDih <= 55 deg!)
  if (!bnd_edges.empty()) {
    std::vector<V3> b_nrm(nv), b_in(nv, {0.0f, 0.0f, 0.0f});
    for (size_t i = 0u; i < nv; ++i) b_nrm[i] = cv[i].is_boundary ? norm3(cv[i].base_n * 0.85f + v_nrm[i] * 0.15f) : v_nrm[i];
    for (int it = 0; it < 16; ++it) { auto nn = b_nrm; for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() >= 2u) { V3 acc = b_nrm[i] * 2.0f; for (uint32_t nb : b_adj[i]) acc = acc + b_nrm[nb]; nn[i] = norm3(acc); } b_nrm.swap(nn); }
    for (const auto& [u, v] : bnd_edges) if (const V3 e = cv[v].pos - cv[u].pos; len3(e) >= 1e-5f * hs) { const V3 ind = cross3(norm3(b_nrm[u] + b_nrm[v]), e); b_in[u] = b_in[u] + ind; b_in[v] = b_in[v] + ind; }
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary) { const V3 io = b_in[i] - b_nrm[i] * dot3(b_in[i], b_nrm[i]); b_in[i] = (len3(io) > 1e-7f) ? norm3(io) : V3{0.0f, 0.0f, 0.0f}; }
    for (int it = 0; it < 36; ++it) { auto nxt = b_in; for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && b_adj[i].size() >= 2u && len3(b_in[i]) >= 0.5f) { V3 acc = b_in[i] * 2.0f; for (uint32_t nb : b_adj[i]) if (len3(b_in[nb]) > 0.5f) acc = acc + b_in[nb]; acc = acc - b_nrm[i] * dot3(acc, b_nrm[i]); if (len3(acc) > 1e-6f) nxt[i] = norm3(acc); } b_in.swap(nxt); }

    constexpr int kCuff = 7;
    constexpr float kOutDh[kCuff] = {-0.98f, 0.32f, 0.72f, 0.92f, 0.88f, 0.50f, 0.00f};
    constexpr float kHFrac[kCuff] = { 0.00f, 0.00f, 0.16f, 0.48f, 0.84f, 1.02f, 1.00f};
    constexpr float kCuffAo[kCuff] = {0.926f, 0.940f, 0.954f, 0.968f, 0.978f, 0.982f, 0.964f};
    const float h_tuck_base = 0.00014f * hs;
    std::vector<float> h_tuck_v(nv, h_tuck_base), dh_v(nv, 0.00092f * hs), sc_out(nv, 1.0f), sc_in(nv, 1.0f);
    std::vector<uint8_t> has_cuff(nv, 0u);
    auto smooth_bnd_f = [&](std::vector<float>& arr, int passes, int mode) {
      const std::vector<float> orig = arr;
      for (int sp = 0; sp < passes; ++sp) {
        auto nxt = arr;
        for (size_t i = 0u; i < nv; ++i) if (has_cuff[i] && b_adj[i].size() >= 2u) {
          float s = arr[i] * 2.0f, w = 2.0f; for (uint32_t nb : b_adj[i]) if (has_cuff[nb]) { s += arr[nb]; w += 1.0f; }
          const float av = s / w;
          // Dilate/erode cleanly on first half, then finish with pure C2 linear smoothing (ZERO V-shaped tent peaks!)
          const bool pure_lin = (mode == 0) || (sp >= passes / 2);
          nxt[i] = pure_lin ? av : ((mode < 0) ? std::min(orig[i], av) : std::max(orig[i] * 1.15f, av));
        }
        arr.swap(nxt);
      }
    };
    for (size_t i = 0u; i < nv; ++i) if (cv[i].is_boundary && len3(b_in[i]) >= 0.5f) {
      has_cuff[i] = 1u; V3 ql = cv[i].base_p, nl = b_nrm[i]; float dnl = h_bnd;
      const float yh = cv[i].base_p.y / hs, axh = std::fabs(cv[i].base_p.x) / hs, zh = (cv[i].base_p.z - z_mid) / hs;
      // Raise inner-lip clearance cleanly from 0.13 mm (waist/front) to 0.48 mm along the curved posterior glute leg hem
      // so curved skin facets & Phase M2 soft-tissue drift NEVER nibble bite-marks into the rear white edge!
      const float w_pg = (!cv[i].is_waist_bnd && yh < 0.915f)
          ? smoothstep01(-0.008f, -0.024f, zh) * smoothstep01(0.012f, 0.024f, axh)
          : 0.0f;
      h_tuck_v[i] = (0.00013f + 0.00035f * w_pg) * hs;
      const float dh_lo = (0.00084f - 0.00032f * w_pg) * hs, dh_hi = (0.00106f - 0.00044f * w_pg) * hs;
      if (sk_proj.project(cv[i].pos, b_nrm[i], hs, false, z_mid, ql, nl, dnl)) dh_v[i] = clampf(dnl - h_tuck_v[i], dh_lo, dh_hi);
      else dh_v[i] = clampf(dh_v[i], dh_lo, dh_hi);
      const float gus = (yh < 0.835f) ? (1.0f - smoothstep01(0.014f, 0.040f, axh)) : 0.0f;
      sc_out[i] = 1.0f - 0.30f * gus; sc_in[i] = 1.0f - 0.35f * gus;
    }
    smooth_bnd_f(dh_v, 16, 0);
    for (const auto& [u, v] : bnd_edges) if (has_cuff[u] && has_cuff[v]) {
      const V3 e = cv[v].pos - cv[u].pos; const float el = len3(e); if (el < 1e-5f * hs) continue;
      const float conv_o = -dot3(b_in[u] - b_in[v], e * (1.0f / el)), dm = 0.5f * (dh_v[u] + dh_v[v]);
      if (conv_o > 1e-4f) { const float ss = clampf((0.34f * el / conv_o) / std::max(1e-5f, dm), 0.36f, 1.0f); sc_out[u] = std::min(sc_out[u], ss); sc_out[v] = std::min(sc_out[v], ss); }
      else if (conv_o < -1e-4f) { const float si = clampf((0.34f * el / (-conv_o)) / std::max(1e-5f, 1.05f * dm), 0.38f, 1.0f); sc_in[u] = std::min(sc_in[u], si); sc_in[v] = std::min(sc_in[v], si); }
    }
    smooth_bnd_f(sc_out, 4, -1); smooth_bnd_f(sc_in, 4, -1);
    std::vector<std::array<V3, kCuff>> cp(nv);
    auto build_cp = [&](size_t i) {
      cp[i][kCuff - 1] = cv[i].pos;
      for (int s = 0; s < kCuff - 1; ++s) cp[i][size_t(s)] = cv[i].pos + b_in[i] * (-kOutDh[s] * dh_v[i] * ((kOutDh[s] < 0.0f) ? sc_in[i] : sc_out[i])) + b_nrm[i] * (-dh_v[i] * (1.0f - kHFrac[s]));
    };
    for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) build_cp(i);
    for (int pass = 0; pass < 6; ++pass) {
      bool fix = false;
      for (const auto& [u, v] : bnd_edges) if (has_cuff[u] && has_cuff[v]) {
        const V3 e = cv[v].pos - cv[u].pos; const float el = len3(e); if (el < 1e-5f * hs) continue;
        const V3 th = e * (1.0f / el); bool bo = false, bi = false;
        for (int s = 0; s < kCuff - 1; ++s) if (dot3(cp[v][size_t(s)] - cp[u][size_t(s)], th) < 0.35f * el) { if (kOutDh[s] < 0.0f) bi = true; else bo = true; }
        if (bo) { sc_out[u] *= 0.68f; sc_out[v] *= 0.68f; }
        if (bi) { sc_in[u] *= 0.68f; sc_in[v] *= 0.68f; }
        if (bo || bi) { build_cp(u); build_cp(v); fix = true; }
      }
      if (!fix) break;
    }
    smooth_bnd_f(sc_out, 10, -1); smooth_bnd_f(sc_in, 10, -1);
    for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) build_cp(i);
    constexpr float ws[kCuff - 1] = {1.00f, 1.00f, 0.80f, 0.48f, 0.18f, 0.00f};
    constexpr float ws_ov[kCuff - 1] = {1.00f, 1.00f, 0.94f, 0.82f, 0.60f, 0.14f};
    // Strictly-monotonic 2-pass smooth Gaussian cuff lift against per-vertex `h_tuck_v[i]` (0.13 mm waist/front, 0.50 mm posterior glute!)
    for (int lpass = 0; lpass < 2; ++lpass) {
      std::vector<float> lreq(nv, 0.0f);
      for (size_t i = 0u; i < nv; ++i) if (has_cuff[i])
        for (int s = 0; s < 5; ++s) {
          V3 sn{}; float sd = h_tuck_v[i];
          if (sk_proj.nearest_sd(cp[i][size_t(s)], hs, sd, sn, 0.018f) && sd < h_tuck_v[i])
            lreq[i] = std::max(lreq[i], (h_tuck_v[i] + 0.000025f * hs - sd) / std::max(0.55f, ws[s]));
        }
      for (const auto& [u, v] : bnd_edges) if (has_cuff[u] && has_cuff[v]) {
        const float ht = 0.5f * (h_tuck_v[u] + h_tuck_v[v]);
        for (int s = 0; s < 4; ++s) {
          V3 sn{}; float sd = ht;
          if (sk_proj.nearest_sd((cp[u][size_t(s)] + cp[v][size_t(s)]) * 0.5f, hs, sd, sn, 0.018f) && sd < ht) {
            const float req = (ht + 0.000020f * hs - sd) / std::max(0.55f, ws[s]);
            lreq[u] = std::max(lreq[u], req); lreq[v] = std::max(lreq[v], req);
          }
        }
      }
      const auto lenv = gauss_bnd_envelope(lreq, (lpass == 0) ? (0.010f * hs) : (0.0075f * hs), (lpass == 0) ? 8 : 6);
      for (size_t i = 0u; i < nv; ++i) if (has_cuff[i] && lenv[i] > 1e-7f) {
        const float lf_base = std::min(lenv[i], 0.34f * dh_v[i]);
        const float lf_over = std::min(std::max(0.0f, lenv[i] - lf_base), 0.00060f * hs);
        for (int s = 0; s < kCuff - 1; ++s)
          cp[i][size_t(s)] = cp[i][size_t(s)] + b_nrm[i] * (lf_base * ws[s] + lf_over * ws_ov[s]);
      }
    }

    std::vector<std::array<uint32_t, kCuff>> sv_id(nv); std::vector<uint8_t> s_ok(nv, 0u);
    const uint32_t tv0 = uint32_t(dst.positions.size() / 3u); const size_t ti0 = dst.indices.size();
    auto ensure_strip = [&](uint32_t vi) -> const std::array<uint32_t, kCuff>& {
      if (s_ok[vi]) return sv_id[vi];
      s_ok[vi] = 1u; const PantiesVert& sv = cv[vi];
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
    const uint32_t tv1 = uint32_t(dst.positions.size() / 3u);
    if (tv1 > tv0) {
      std::vector<V3> na(tv1 - tv0, {0.0f, 0.0f, 0.0f}), sa(nv, {0.0f, 0.0f, 0.0f});
      for (size_t ti = ti0; ti + 2u < dst.indices.size(); ti += 3u) {
        const uint32_t a = dst.indices[ti], b = dst.indices[ti + 1u], c = dst.indices[ti + 2u];
        const V3 fn = cross3(get_dst_p(b) - get_dst_p(a), get_dst_p(c) - get_dst_p(a));
        if (len3(fn) >= 1e-11f) for (uint32_t vt : {a, b, c}) { if (vt >= tv0 && vt < tv1) na[vt - tv0] = na[vt - tv0] + fn; else if (vt >= shell_vb && vt < shell_vb + uint32_t(nv)) sa[vt - shell_vb] = sa[vt - shell_vb] + fn; }
      }
      for (uint32_t vt = tv0; vt < tv1; ++vt) if (len3(na[vt - tv0]) > 1e-10f) { const V3 nn = norm3(na[vt - tv0]); dst.normals[vt * 3u] = nn.x; dst.normals[vt * 3u + 1u] = nn.y; dst.normals[vt * 3u + 2u] = nn.z; }
      for (size_t i = 0u; i < nv; ++i) if (len3(sa[i]) > 1e-10f) { const uint32_t gv = shell_vb + uint32_t(i); const V3 nn = norm3(V3{dst.normals[gv * 3u], dst.normals[gv * 3u + 1u], dst.normals[gv * 3u + 2u]} + norm3(sa[i]) * 0.45f); dst.normals[gv * 3u] = nn.x; dst.normals[gv * 3u + 1u] = nn.y; dst.normals[gv * 3u + 2u] = nn.z; }
    }
  }

  // 5. Smooth Parametric Double-Lined Internal Cotton Gusset Panel (`ClothLayer0Cotton` 188u)
  {
    constexpr int kNZ = 15, kNX = 7;
    std::array<V3, kNZ * kNX> gp{}, gn{}; std::array<uint8_t, kNZ * kNX> ok{};
    for (int iz = 0; iz < kNZ; ++iz) {
      const float zh = -0.070f + (float(iz) / float(kNZ - 1)) * 0.136f;
      const float hw = panties_gusset_half_w_h(zh) * 0.78f * (1.0f - 0.56f * std::exp(-std::pow((zh + 0.004f) / 0.036f, 2.0f)));
      for (int ix = 0; ix < kNX; ++ix) {
        const float tx = (-1.0f + 2.0f * float(ix) / float(kNX - 1)) * hw * hs, tz = z_mid + zh * hs;
        V3 ap{}, an{}; float ws = 0.0f;
        for (size_t i = 0u; i < nv; ++i) if (cv[i].base_p.y <= 0.865f * hs) {
          const float d2 = (cv[i].pos.x - tx) * (cv[i].pos.x - tx) + (cv[i].pos.z - tz) * (cv[i].pos.z - tz);
          if (d2 <= (0.022f * hs) * (0.022f * hs)) { const float w = std::exp(-d2 / (2.0f * (0.008f * hs) * (0.008f * hs))); ap = ap + cv[i].pos * w; an = an + v_nrm[i] * w; ws += w; }
        }
        if (ws > 1e-4f) { const V3 sn = norm3(an); V3 lp = ap * (1.0f / ws) + sn * (-0.00040f * hs); sk_proj.enforce_min_clearance(lp, sn, hs, 0.00038f * hs, z_mid); gp[size_t(iz * kNX + ix)] = lp; ok[size_t(iz * kNX + ix)] = 1u; }
      }
    }
    bool all_ok = true; for (uint8_t f : ok) if (!f) { all_ok = false; break; }
    if (all_ok) {
      for (int sp = 0; sp < 4; ++sp) { auto nxt = gp; for (int iz = 1; iz + 1 < kNZ; ++iz) for (int ix = 1; ix + 1 < kNX; ++ix) { const size_t k = size_t(iz * kNX + ix); nxt[k] = gp[k] * 0.50f + (gp[k - 1u] + gp[k + 1u] + gp[k - kNX] + gp[k + kNX]) * 0.125f; } gp = nxt; }
      for (V3& p : gp) { V3 sn{}; float sd = 0.0f; if (sk_proj.nearest_sd(p, hs, sd, sn, 0.016f) && sd < 0.00032f * hs) p = p + sn * (0.00035f * hs - sd); }
      for (int iz = 0; iz < kNZ - 1; ++iz) for (int ix = 0; ix < kNX - 1; ++ix) { const size_t a = size_t(iz * kNX + ix), b = a + 1u, c = a + kNX, d = c + 1u; const V3 n0 = cross3(gp[c] - gp[a], gp[d] - gp[a]), n1 = cross3(gp[d] - gp[a], gp[b] - gp[a]); gn[a] = gn[a] + n0 + n1; gn[b] = gn[b] + n1; gn[c] = gn[c] + n0; gn[d] = gn[d] + n0 + n1; }
      const uint32_t gvb = uint32_t(dst.positions.size() / 3u);
      for (int k = 0; k < kNZ * kNX; ++k) (void)push_dst_v(gp[size_t(k)], norm3(gn[size_t(k)]), mat_cotton, 0.949f, 0u, 0u, 1.0f);
      for (int iz = 0; iz < kNZ - 1; ++iz) for (int ix = 0; ix < kNX - 1; ++ix) { const uint32_t a = gvb + uint32_t(iz * kNX + ix), b = a + 1u, c = a + kNX, d = c + 1u; dst.indices.insert(dst.indices.end(), {a, c, d, a, d, b}); }
    }
  }
}

// 4. Dedicated Anisotropic Cotton-Elastane XPBD Relaxation (`simulate_hannah_panties_xpbd`)

struct PantiesXpbdResult { size_t layers_simulated = 0u; float max_displacement_mm = 0.0f; };

inline PantiesXpbdResult simulate_hannah_panties_xpbd(ProceduralSkeleton& skel, const BodyGenome& genome, int substeps) {
  PantiesXpbdResult out{}; ProceduralBoneMesh* low = nullptr;
  for (auto& p : skel.parts) if (p.name == "Clothing_LowerLayer" && !p.positions.empty()) { low = &p; break; }
  if (!low) return out;
  const size_t nv = low->positions.size() / 3u, nt = low->indices.size() / 3u; if (nv < 24u || nt < 24u) return out;
  const float hs = clampf(float(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const SkinSubstrate sub = merge_skin_substrate(skel); if (sub.pos.empty()) return out;
  const float z_mid = panties_measure_z_mid(sub, hs);
  PantiesSkinProjector sk_proj{}; sk_proj.build(sub, hs, 0.740f, 1.040f, z_mid);

  std::vector<V3> pos(nv), rest(nv), nrm(nv); std::vector<float> inv_m(nv, 1.0f);
  std::unordered_map<uint64_t, uint32_t> ec_x; ec_x.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) ++ec_x[panties_pack_edge(low->indices[t * 3u + size_t(k)], low->indices[t * 3u + size_t((k + 1) % 3)])];
  // Lock the entire 7-station rolled elastic cuff & boundary ring (7 hops from open inner edge) + underside gusset!
  std::vector<uint8_t> lock_v(nv, 0u);
  for (const auto& [k, cnt] : ec_x) if (cnt == 1u) { lock_v[uint32_t(k >> 32u)] = 1u; lock_v[uint32_t(k & 0xFFFFFFFFu)] = 1u; }
  for (int hop = 0; hop < 7; ++hop) {
    auto nl = lock_v;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = low->indices[t * 3u], b = low->indices[t * 3u + 1u], c = low->indices[t * 3u + 2u];
      if (a < nv && b < nv && c < nv && (lock_v[a] || lock_v[b] || lock_v[c])) nl[a] = nl[b] = nl[c] = 1u;
    }
    lock_v.swap(nl);
  }
  for (size_t i = 0u; i < nv; ++i) {
    pos[i] = rest[i] = {low->positions[i * 3u], low->positions[i * 3u + 1u], low->positions[i * 3u + 2u]};
    nrm[i] = (low->normals.size() == nv * 3u) ? norm3({low->normals[i * 3u], low->normals[i * 3u + 1u], low->normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
    V3 q{}, sn{}; float dn = 0.0015f * hs;
    const bool hit = sk_proj.project(pos[i], nrm[i], hs, false, z_mid, q, sn, dn);
    inv_m[i] = ((hit && dot3(nrm[i], sn) < -0.35f) || lock_v[i] != 0u) ? 0.0f : 1.0f;
  }

  struct EdgeC { uint32_t a, b; float rl; };
  std::vector<EdgeC> edges; edges.reserve(nt * 2u); std::unordered_map<uint64_t, uint8_t> seen; seen.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) {
    const uint32_t a = low->indices[t * 3u + size_t(k)], b = low->indices[t * 3u + size_t((k + 1) % 3)];
    if (a < nv && b < nv && (inv_m[a] > 0.0f || inv_m[b] > 0.0f) && seen.emplace(panties_pack_edge(a, b), 1u).second)
      if (const float rl = len3(rest[b] - rest[a]); rl > 1e-5f * hs) edges.push_back({a, b, rl * 0.996f});
  }
  const int n_steps = std::clamp(substeps, 4, 16); const float dt = 1.0f / 240.0f;
  std::vector<V3> vel(nv, {0.0f, 0.0f, 0.0f});
  for (int step = 0; step < n_steps; ++step) {
    for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) { vel[i] = vel[i] * 0.72f + V3{0.0f, -1.4f * dt, 0.0f}; pos[i] = pos[i] + vel[i] * dt; }
    for (int it = 0; it < 2; ++it) {
      for (const auto& ec : edges) {
        const float ws = inv_m[ec.a] + inv_m[ec.b]; const V3 d = pos[ec.b] - pos[ec.a]; const float dl = len3(d);
        if (ws <= 1e-6f || dl < 1e-7f) continue;
        const V3 corr = d * (((dl - ec.rl) / dl) * 0.34f / ws);
        if (inv_m[ec.a] > 0.0f) pos[ec.a] = pos[ec.a] + corr * inv_m[ec.a];
        if (inv_m[ec.b] > 0.0f) pos[ec.b] = pos[ec.b] - corr * inv_m[ec.b];
      }
      for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) { pos[i] = pos[i] + (rest[i] - pos[i]) * 0.38f; sk_proj.enforce_min_clearance(pos[i], nrm[i], hs, 0.00105f * hs, z_mid); }
    }
    for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) if (const float dl = len3(pos[i] - rest[i]); dl > 0.00065f * hs) pos[i] = rest[i] + (pos[i] - rest[i]) * ((0.00065f * hs) / dl);
  }
  // Strictly-gated post-XPBD dihedral guard (>98.6 deg interior edge; 0.000 mm no-op in FULL!)
  {
    struct XEt { uint32_t t0 = 0xFFFFFFFFu, t1 = 0xFFFFFFFFu; };
    std::unordered_map<uint64_t, XEt> xet; xet.reserve(nt * 2u);
    for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k) {
      auto& r = xet[panties_pack_edge(low->indices[t * 3u + size_t(k)], low->indices[t * 3u + size_t((k + 1) % 3)])];
      if (r.t0 == 0xFFFFFFFFu) r.t0 = uint32_t(t); else if (r.t1 == 0xFFFFFFFFu) r.t1 = uint32_t(t);
    }
    const auto xadj = panties_build_adj(nv, low->indices);
    for (int gp = 0; gp < 36; ++gp) {
      std::vector<V3> xfn(nt); std::vector<uint8_t> bad(nv, 0u); bool any_b = false;
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t a = low->indices[t * 3u], b = low->indices[t * 3u + 1u], c = low->indices[t * 3u + 2u];
        if (a < nv && b < nv && c < nv) xfn[t] = norm3(cross3(pos[b] - pos[a], pos[c] - pos[a]));
      }
      for (const auto& [k, r] : xet) {
        (void)k; if (r.t1 == 0xFFFFFFFFu || dot3(xfn[r.t0], xfn[r.t1]) >= -0.02f) continue;
        for (uint32_t ti : {r.t0, r.t1}) for (int j = 0; j < 3; ++j) {
          const uint32_t vi = low->indices[ti * 3u + size_t(j)];
          if (vi < nv) bad[vi] = 1u;
        }
        any_b = true;
      }
      if (!any_b) break;
      auto nxt = pos;
      for (size_t i = 0u; i < nv; ++i) if (bad[i] && !xadj[i].empty()) {
        bool is_open_b = false;
        for (uint32_t nb : xadj[i]) if (ec_x[panties_pack_edge(uint32_t(i), nb)] == 1u) { is_open_b = true; break; }
        if (is_open_b) continue;
        V3 av{}; for (uint32_t nb : xadj[i]) av = av + pos[nb];
        V3 p = pos[i] * 0.30f + (av * (1.0f / float(xadj[i].size()))) * 0.70f;
        V3 sn{}; float sd = 0.0f;
        if (sk_proj.nearest_sd(p, hs, sd, sn, 0.018f) && sd < 0.00028f * hs) {
          p = p + sn * std::min(0.00032f * hs - sd, 0.0012f * hs);
        }
        nxt[i] = p;
      }
      pos.swap(nxt);
    }
    for (size_t i = 0u; i < nv; ++i) if (inv_m[i] > 0.0f) {
      V3 sn{}; float sd = 0.0f;
      if (sk_proj.nearest_sd(pos[i], hs, sd, sn, 0.018f) && sd < 0.000125f * hs) {
        pos[i] = pos[i] + sn * (0.000140f * hs - sd);
      }
    }
  }
  float max_disp = 0.0f; std::vector<V3> na(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0u; i < nv; ++i) { max_disp = std::max(max_disp, len3(pos[i] - rest[i])); low->positions[i * 3u] = pos[i].x; low->positions[i * 3u + 1u] = pos[i].y; low->positions[i * 3u + 2u] = pos[i].z; }
  for (size_t t = 0u; t < nt; ++t) { const uint32_t a = low->indices[t * 3u], b = low->indices[t * 3u + 1u], c = low->indices[t * 3u + 2u]; if (a < nv && b < nv && c < nv) { const V3 fn = cross3(pos[b] - pos[a], pos[c] - pos[a]); na[a] = na[a] + fn; na[b] = na[b] + fn; na[c] = na[c] + fn; } }
  low->normals.resize(nv * 3u);
  for (size_t i = 0u; i < nv; ++i) { const V3 nn = (len3(na[i]) > 1e-10f) ? norm3(na[i]) : nrm[i]; low->normals[i * 3u] = nn.x; low->normals[i * 3u + 1u] = nn.y; low->normals[i * 3u + 2u] = nn.z; }
  out.layers_simulated = 1u; out.max_displacement_mm = max_disp * 1000.0f; return out;
}

}  // namespace bs::anatomy::clothing_detail
