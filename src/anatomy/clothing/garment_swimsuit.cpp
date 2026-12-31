// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Dedicated SOTA Multi-Hero Swimwear Builder Suite:
 *   1. `emit_hannah_white_swimsuit` / `emit_sabine_white_swimsuit`:
 *      - One-piece athletic swimsuit calibrated 1:1 to 2K front/side/back references.
 *      - Hannah (`v223`): superellipse front U-scoop, high racerback Y-cut, high-cut inguinal leg
 *        opening (`0.798 -> 0.942` front, `0.772 -> 0.942` back), folded elastic binding trim.
 *      - Sabina: rounded scoop front, deep low U-scoop back (`back_swimsuit_2k.png`), wide tank
 *        straps, high-cut leg opening, folded elastic binding trim.
 *   2. `emit_kira_white_bikini`:
 *      - Crisp white triangle halter bikini top with thin neck halter ties, horizontal back clasp
 *        strap + clasp, lined cup fairing (zero skin poke-through), and low-rise tie-side bikini
 *        bottom with lateral hip tie-bows & hanging string tails.
 *   3. `emit_lukas_swim_shorts`:
 *      - Crisp white (or navy via cloth albedo) elastic-waist athletic swim trunks ending mid-upper
 *        thigh, with gathered waistband channel, vertical faux-fly stitch seam, side pocket seam
 *        welts, twin braided front drawstring cords with eyelets and molded aglets, and clean hems.
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

namespace {

inline uint64_t pack_edge_u64(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

struct SwimVert {
  V3 pos{};
  V3 base_p{};
  V3 base_n{};
  uint8_t jid_a = 2u;
  uint8_t jid_b = 2u;
  float jw_a = 1.0f;
  float ao = 0.94f;
  uint8_t is_boundary = 0u;
};

inline SwimVert lerp_swim_vert(const SwimVert& a, const SwimVert& b, float t) noexcept {
  const float u = clamp01(t);
  SwimVert o{};
  o.pos = a.pos * (1.0f - u) + b.pos * u;
  o.base_p = a.base_p * (1.0f - u) + b.base_p * u;
  o.base_n = norm3(a.base_n * (1.0f - u) + b.base_n * u);
  o.ao = a.ao * (1.0f - u) + b.ao * u;
  if (a.jid_a == b.jid_a) {
    o.jid_a = a.jid_a;
    o.jid_b = (a.jw_a <= b.jw_a) ? a.jid_b : b.jid_b;
    o.jw_a = a.jw_a * (1.0f - u) + b.jw_a * u;
  } else {
    o.jid_a = (u < 0.5f) ? a.jid_a : b.jid_a;
    o.jid_b = (u < 0.5f) ? b.jid_a : a.jid_a;
    o.jw_a = (u < 0.5f) ? (1.0f - u) : u;
  }
  o.is_boundary = 1u;
  return o;
}

inline bool is_left_leg_j(uint8_t j) noexcept { return j == 14u || j == 16u || j == 18u; }
inline bool is_right_leg_j(uint8_t j) noexcept { return j == 15u || j == 17u || j == 19u; }

inline bool is_arm_vert_sub(const SkinSubstrate& sub, size_t si, float h_scale) noexcept {
  const uint8_t j = sub.jid_a[si];
  if (j >= 8u && j <= 13u) return true;
  if (j >= 14u && j <= 19u) return false;
  const float yh = sub.pos[si].y / h_scale;
  const float axh = std::fabs(sub.pos[si].x) / h_scale;
  return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
}

float measure_torso_z_mid(const SkinSubstrate& sub, float h_scale, float y_lo = 0.92f, float y_hi = 1.38f) {
  float z_sum = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0u; i < sub.pos.size(); ++i) {
    if (is_arm_vert_sub(sub, i, h_scale)) continue;
    const float yh = sub.pos[i].y / h_scale;
    if (yh >= y_lo && yh <= y_hi && std::fabs(sub.pos[i].x) < 0.16f * h_scale) {
      z_sum += sub.pos[i].z;
      ++z_cnt;
    }
  }
  return (z_cnt > 12u) ? (z_sum / static_cast<float>(z_cnt)) : 0.0f;
}

float sample_substrate_z(const SkinSubstrate& sub, float h_scale, float xh, float yh, float z_mid,
                         float fallback_zh, bool back_side, float win_x = 0.022f, float win_y = 0.022f) {
  float best_zh = fallback_zh;
  bool any = false;
  const float tx = xh * h_scale, ty = yh * h_scale, wx = win_x * h_scale, wy = win_y * h_scale;
  for (size_t i = 0u; i < sub.pos.size(); ++i) {
    if (is_arm_vert_sub(sub, i, h_scale)) continue;
    const V3& p = sub.pos[i];
    if (std::fabs(p.x - tx) <= wx && std::fabs(p.y - ty) <= wy) {
      const float zh = (p.z - z_mid) / h_scale;
      if (!any || (back_side ? (zh < best_zh) : (zh > best_zh))) {
        best_zh = zh;
        any = true;
      }
    }
  }
  return best_zh;
}

/// C-infinity smooth bilinear sternal bust-bridge envelope (`48x64` Gaussian-blurred grid).
struct SternalBridge {
  static constexpr int kXB = 48;
  static constexpr int kYB = 64;
  static constexpr float kXSpan = 0.22f, kYMin = 0.74f, kYMax = 1.48f;
  std::vector<float> bridge_z;

  static float x_to_f(float x, float h_scale) noexcept {
    return clampf(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB - 1), 0.0f, static_cast<float>(kXB - 1));
  }
  static float y_to_f(float y, float h_scale) noexcept {
    return clampf(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB - 1), 0.0f, static_cast<float>(kYB - 1));
  }

  void build(const SkinSubstrate& sub, float z_mid, float h_scale) {
    const size_t n = static_cast<size_t>(kXB * kYB);
    bridge_z.assign(n, -1e5f);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (is_arm_vert_sub(sub, i, h_scale)) continue;
      const float yh = sub.pos[i].y / h_scale, xh = sub.pos[i].x / h_scale;
      if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan || sub.pos[i].z < z_mid) continue;
      const size_t idx = static_cast<size_t>(std::lround(y_to_f(sub.pos[i].y, h_scale))) * kXB +
                         static_cast<size_t>(std::lround(x_to_f(sub.pos[i].x, h_scale)));
      bridge_z[idx] = std::max(bridge_z[idx], sub.pos[i].z);
    }
    for (int pass = 0; pass < 5; ++pass) {
      auto nxt = bridge_z;
      for (int iy = 0; iy < kYB; ++iy) for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] > -1e4f) continue;
        float s = 0.0f; int c = 0;
        if (ix > 0 && bridge_z[idx - 1u] > -1e4f) { s += bridge_z[idx - 1u]; ++c; }
        if (ix + 1 < kXB && bridge_z[idx + 1u] > -1e4f) { s += bridge_z[idx + 1u]; ++c; }
        if (iy > 0 && bridge_z[idx - kXB] > -1e4f) { s += bridge_z[idx - kXB]; ++c; }
        if (iy + 1 < kYB && bridge_z[idx + kXB] > -1e4f) { s += bridge_z[idx + kXB]; ++c; }
        if (c > 0) nxt[idx] = s / static_cast<float>(c);
      }
      bridge_z.swap(nxt);
    }
    for (int iy = 0; iy < kYB; ++iy) {
      const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
      if (yh < 1.11f || yh > 1.38f) continue;
      float row_peak = -1e5f;
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float vz = bridge_z[static_cast<size_t>(iy * kXB + ix)];
        if (std::fabs(xh) < 0.130f && vz > -1e4f) row_peak = std::max(row_peak, vz);
      }
      if (row_peak <= z_mid + 0.02f * h_scale) continue;
      const float y_env = smoothstep01(1.100f, 1.185f, yh) * (1.0f - smoothstep01(1.31f, 1.38f, yh));
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float bw = (1.0f - smoothstep01(0.040f, 0.142f, std::fabs(xh))) * y_env;
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] > -1e4f && row_peak > bridge_z[idx]) bridge_z[idx] += (row_peak - bridge_z[idx]) * (0.82f * bw);
      }
    }
    for (int gp = 0; gp < 8; ++gp) {
      auto sm = bridge_z;
      for (int iy = 1; iy + 1 < kYB; ++iy) for (int ix = 1; ix + 1 < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] < -1e4f) continue;
        float s = bridge_z[idx] * 4.0f, w = 4.0f;
        for (size_t nb : {idx - 1u, idx + 1u, idx - kXB, idx + kXB}) {
          if (bridge_z[nb] > -1e4f) { s += bridge_z[nb]; w += 1.0f; }
        }
        sm[idx] = s / w;
      }
      bridge_z.swap(sm);
    }
  }

  float sample(float x, float y, float h_scale) const noexcept {
    if (bridge_z.empty()) return -1e5f;
    const float fx = x_to_f(x, h_scale), fy = y_to_f(y, h_scale);
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kXB - 2);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kYB - 2);
    const float tx = clamp01(fx - static_cast<float>(x0)), ty = clamp01(fy - static_cast<float>(y0));
    const float z00 = bridge_z[static_cast<size_t>(y0 * kXB + x0)];
    const float z10 = bridge_z[static_cast<size_t>(y0 * kXB + x0 + 1)];
    const float z01 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0)];
    const float z11 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0 + 1)];
    if (z00 < -1e4f || z10 < -1e4f || z01 < -1e4f || z11 < -1e4f) return -1e5f;
    return (z00 * (1.0f - tx) + z10 * tx) * (1.0f - ty) + (z01 * (1.0f - tx) + z11 * tx) * ty;
  }
};

inline float swim_smin(float a, float b, float k) noexcept {
  const float h = std::max(k - std::fabs(a - b), 0.0f) / std::max(1e-5f, k);
  return std::min(a, b) - h * h * k * 0.25f;
}

/// Hannah Moeller `v257` white one-piece swimsuit SDF (1:1 racerback Y-cut & scapular armhole curve,
/// groin/subgluteal-locked leg cut with zero thigh crawl, smooth shoulder strap merge & watertight underside).
float eval_hannah_swimsuit_sdf(const V3& p, const NeckAnchor& na, float z_mid, float h_scale) noexcept {
  const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, zh = (p.z - z_mid) / h_scale;
  const float w_front = smoothstep01(-0.028f, 0.028f, zh);
  const float w_arm_f = smoothstep01(-0.045f, 0.045f, zh);

  const float neck_rx = clampf(na.rx / h_scale + 0.003f, 0.056f, 0.074f);
  const float neck_rz = clampf(na.rz / h_scale + 0.004f, 0.056f, 0.074f);
  const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
  const float neck_cyl_w = smoothstep01(1.420f, 1.452f, yh);
  const float d_neck_cyl = ((r_nk - 1.03f) * neck_rx) * neck_cyl_w + 0.08f * (1.0f - neck_cyl_w);
  const float d_top = 1.488f - yh;

  // Rounded athletic U-scoop front neckline (`yh_nadir = 1.326`, parallel straps `0.082` merging seamlessly over shoulder)
  float d_neck_front = 0.08f;
  if (yh > 1.270f) {
    if (yh <= 1.462f) {
      const float ux = axh / 0.0820f, uy = std::max(0.0f, 1.462f - yh) / 0.136f;
      d_neck_front = (std::pow(std::pow(ux, 2.25f) + std::pow(uy, 2.25f), 1.0f / 2.25f) - 1.0f) * 0.094f;
    } else {
      d_neck_front = axh - 0.0820f;
    }
  }
  // Athletic converging racerback Y-neck (`yh_nadir = 1.356`, matching `back_body_white_swimsuit_2k.png` 1:1!)
  float d_neck_back = 0.08f;
  if (yh > 1.335f) {
    if (yh <= 1.462f) {
      const float ux = axh / 0.0820f, uy = std::max(0.0f, 1.462f - yh) / 0.106f;
      d_neck_back = (std::pow(std::pow(ux, 1.60f) + std::pow(uy, 1.85f), 1.0f / 1.72f) - 1.0f) * 0.072f;
    } else {
      d_neck_back = axh - 0.0820f;
    }
  }
  const float d_neck = d_neck_front * w_front + d_neck_back * (1.0f - w_front);

  // Smooth C2 front armhole & 1:1 sculpted racerback Y-cut (`pinch yh = 1.302, axh = 0.037` exposing scapulae!)
  float d_arm_front = 0.08f, d_arm_back = 0.08f;
  if (yh > 1.185f) {
    const float t_arm = clamp01((yh - 1.202f) / (1.462f - 1.202f));
    const float x_arm_f = 0.1080f + 0.047f * std::pow(1.0f - t_arm, 1.95f);
    const float sb_f = smoothstep01(1.188f, 1.280f, yh);
    d_arm_front = (x_arm_f - axh) * sb_f + 0.08f * (1.0f - sb_f);
    const float x_arm_b = (yh >= 1.302f)
                              ? (0.0370f + 0.0710f * std::pow(clamp01((yh - 1.302f) / (1.462f - 1.302f)), 1.42f))
                              : (0.0370f + 0.1180f * std::pow(clamp01((1.302f - yh) / (1.302f - 1.202f)), 2.00f));
    const float sb_b = smoothstep01(1.188f, 1.258f, yh);
    d_arm_back = (x_arm_b - axh) * sb_b + 0.08f * (1.0f - sb_b);
  }
  const float sh_top_w = smoothstep01(1.435f, 1.465f, yh);
  const float d_arm = (d_arm_front * w_arm_f + d_arm_back * (1.0f - w_arm_f)) * (1.0f - sh_top_w) + (0.108f - axh) * sh_top_w;

  // High-cut athletic groin-crease front cut (+7..10 mm above upper medial/anterior thighs matching
  // front_body_swimsuit_2k.png) & subgluteal-crease back cheek cut locked strictly to perineal saddle.
  const float u_lf = clamp01((axh - 0.013f) / (0.170f - 0.013f));
  const float u_lb = clamp01((axh - 0.022f) / (0.172f - 0.022f));
  const float y_leg_f = 0.799f + 0.135f * std::pow(u_lf, 0.86f) * (1.0f - 0.040f * smoothstep01(0.78f, 1.00f, u_lf));
  const float y_leg_b = 0.795f + 0.137f * std::pow(u_lb, 2.02f) * (1.0f - 0.035f * smoothstep01(0.80f, 1.00f, u_lb));
  const float y_leg = y_leg_f * w_front + y_leg_b * (1.0f - w_front);
  const float d_leg = (yh - y_leg) * 0.74f;
  const float d_upper = swim_smin(d_neck, d_arm, 0.008f);
  return std::min({d_neck_cyl, d_top, swim_smin(d_upper, d_leg, 0.012f)});
}

/// Sabina Steinbach white scoop-back one-piece swimsuit SDF (`back_swimsuit_2k.png` low U-scoop back).
float eval_sabine_swimsuit_sdf(const V3& p, const NeckAnchor& na, float z_mid, float h_scale) noexcept {
  const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, zh = (p.z - z_mid) / h_scale;
  const float w_front = smoothstep01(-0.022f, 0.022f, zh);

  const float neck_rx = clampf(na.rx / h_scale + 0.003f, 0.056f, 0.074f);
  const float neck_rz = clampf(na.rz / h_scale + 0.004f, 0.056f, 0.074f);
  const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
  const float neck_cyl_w = smoothstep01(1.415f, 1.445f, yh);
  const float d_neck_cyl = ((r_nk - 1.03f) * neck_rx) * neck_cyl_w + 0.08f * (1.0f - neck_cyl_w);
  const float d_top = 1.490f - yh;

  float d_neck_front = 0.08f;
  if (yh > 1.265f) {
    if (yh <= 1.460f) {
      const float ux = axh / 0.092f, uy = std::max(0.0f, 1.460f - yh) / 0.154f;
      d_neck_front = (std::pow(std::pow(ux, 2.15f) + std::pow(uy, 2.15f), 1.0f / 2.15f) - 1.0f) * 0.105f;
    } else {
      d_neck_front = axh - 0.092f;
    }
  }
  float d_neck_back = 0.08f;
  if (yh > 1.135f) {
    if (yh <= 1.460f) {
      const float ux = axh / 0.108f, uy = std::max(0.0f, 1.460f - yh) / 0.310f;
      d_neck_back = (std::pow(std::pow(ux, 2.15f) + std::pow(uy, 2.15f), 1.0f / 2.15f) - 1.0f) * 0.108f;
    } else {
      d_neck_back = axh - 0.092f;
    }
  }
  const float d_neck = d_neck_front * w_front + d_neck_back * (1.0f - w_front);

  float d_arm_front = 0.08f, d_arm_back = 0.08f;
  if (yh > 1.188f) {
    const float t_arm = clamp01((yh - 1.210f) / (1.465f - 1.210f));
    const float x_arm_f = 0.114f + 0.050f * std::pow(1.0f - t_arm, 1.80f);
    const float sb_f = smoothstep01(1.190f, 1.292f, yh);
    d_arm_front = (x_arm_f - axh) * sb_f + 0.08f * (1.0f - sb_f);
    const float t_ab = clamp01((yh - 1.200f) / (1.465f - 1.200f));
    const float x_arm_b = 0.118f + 0.052f * std::pow(1.0f - t_ab, 1.55f);
    const float sb_b = smoothstep01(1.190f, 1.275f, yh);
    d_arm_back = (x_arm_b - axh) * sb_b + 0.08f * (1.0f - sb_b);
  }
  const float sh_top_w = smoothstep01(1.400f, 1.455f, yh);
  const float d_arm = (d_arm_front * w_front + d_arm_back * (1.0f - w_front)) * (1.0f - sh_top_w) + (0.120f - axh) * sh_top_w;

  const float u_lf = clamp01((axh - 0.016f) / (0.156f - 0.016f));
  const float u_lb = clamp01((axh - 0.022f) / (0.156f - 0.022f));
  const float y_leg = (0.802f + 0.143f * std::pow(u_lf, 0.92f)) * w_front +
                      (0.775f + 0.170f * std::pow(u_lb, 1.85f)) * (1.0f - w_front);
  return std::min({d_neck_cyl, d_top, d_neck, d_arm, (yh - y_leg) * 0.74f});
}

struct Vec2 { float x = 0.0f; float y = 0.0f; };

float edge_halfplane_2d(const Vec2& p, const Vec2& p1, const Vec2& p2, const Vec2& inside_pt) noexcept {
  const float dx = p2.x - p1.x, dy = p2.y - p1.y;
  const float nl = std::hypot(dx, dy);
  if (nl < 1e-6f) return 0.08f;
  float nx = -dy / nl, ny = dx / nl;
  if ((inside_pt.x - p1.x) * nx + (inside_pt.y - p1.y) * ny < 0.0f) { nx = -nx; ny = -ny; }
  return (p.x - p1.x) * nx + (p.y - p1.y) * ny;
}

/// Kira white triangle halter bikini cup SDF (anterior + lateral wrap).
float eval_kira_bikini_top_sdf(const V3& p, float z_mid, float h_scale) noexcept {
  const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, zh = (p.z - z_mid) / h_scale;
  const Vec2 A{0.018f, 1.335f}, B{0.074f, 1.122f}, C{0.144f, 1.222f};
  const Vec2 cen{(A.x + B.x + C.x) / 3.0f, (A.y + B.y + C.y) / 3.0f};
  const Vec2 q{axh, yh};
  const float d_tri = std::min({edge_halfplane_2d(q, A, B, cen),
                                edge_halfplane_2d(q, B, C, cen),
                                edge_halfplane_2d(q, C, A, cen)}) + 0.0025f;
  return std::min(d_tri, zh + 0.018f);
}

/// Kira low-rise tie-side bikini bottom SDF (`kira_neumann_leiselsee_sup` + `back_full_2k` + sides).
float eval_kira_bikini_bottom_sdf(const V3& p, float z_mid, float h_scale) noexcept {
  const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, zh = (p.z - z_mid) / h_scale;
  const float w_front = smoothstep01(-0.022f, 0.022f, zh);
  const float y_top = (0.935f - 0.012f * smoothstep01(0.020f, 0.135f, axh)) * w_front +
                      (0.928f - 0.002f * smoothstep01(0.020f, 0.135f, axh)) * (1.0f - w_front);
  const float u_lf = clamp01((axh - 0.014f) / (0.172f - 0.014f));
  const float u_lb = clamp01((axh - 0.020f) / (0.172f - 0.020f));
  const float y_leg = (0.790f + 0.150f * std::pow(u_lf, 0.90f)) * w_front +
                      (0.762f + 0.168f * std::pow(u_lb, 1.60f)) * (1.0f - w_front);
  return std::min({(y_top - yh) * 0.92f, (yh - y_leg) * 0.74f, 0.178f - axh});
}

/// Lukas Weber elastic-waist athletic swim shorts SDF (mid-upper thigh hem with side-vent notch).
float eval_lukas_shorts_sdf(const V3& p, float z_mid, float h_scale) noexcept {
  const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, zh = (p.z - z_mid) / h_scale;
  const float w_front = smoothstep01(-0.022f, 0.022f, zh);
  const float y_top = (0.986f - 0.005f * (1.0f - smoothstep01(0.0f, 0.080f, axh))) * w_front + 1.008f * (1.0f - w_front);
  const float y_hem = 0.685f + 0.022f * smoothstep01(0.095f, 0.158f, axh) + 0.004f * (1.0f - w_front);
  return std::min((y_top - yh) * 0.90f, (yh - y_hem) * 0.95f);
}

// ============================================================================================
// Shared Watertight Subdivision + Marching-Triangles Clipping Engine
// ============================================================================================

struct SwimSheetParams {
  float y_min_cand = 0.758f, y_max_cand = 1.515f, max_axh_cand = 0.215f;
  float cross_leg_y_avg = 0.762f;
  bool cross_leg_by_x_sig = false;
  float medial_excl_y = 0.820f, medial_excl_axh = 0.056f, medial_excl_hard_y = 0.768f;
  float medial_excl_keep_cleft_axh = 0.0f;
  float base_off = 0.0036f, min_clr = 0.0030f;
  float sternal_bridge_strength = 0.90f;
  float apex_soft_crown_m = 0.0f;
  bool use_sternal_bridge = true, use_micro_ripples = true, lock_crotch_pelvis = true;
  bool use_bust_dome = true, fair_boundary_xyz = true;
  int taubin_iters = 16, dome_bust_passes = 22, apex_fair_passes = 6;
};

struct SwimClippedMesh {
  std::vector<SwimVert> verts;
  std::vector<uint32_t> tris;
  std::vector<std::pair<uint32_t, uint32_t>> bnd_edges;
  std::vector<V3> v_nrm;
};

void recompute_mesh_normals(SwimClippedMesh& m) {
  const size_t nv = m.verts.size();
  m.v_nrm.assign(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.tris.size(); t += 3u) {
    const uint32_t a = m.tris[t], b = m.tris[t + 1u], c = m.tris[t + 2u];
    const V3 fn = cross3(m.verts[b].pos - m.verts[a].pos, m.verts[c].pos - m.verts[a].pos);
    m.v_nrm[a] = m.v_nrm[a] + fn; m.v_nrm[b] = m.v_nrm[b] + fn; m.v_nrm[c] = m.v_nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    m.v_nrm[i] = (len3(m.v_nrm[i]) > 1e-7f) ? norm3(m.v_nrm[i]) : m.verts[i].base_n;
  }
}

template <typename SdfFn>
SwimClippedMesh build_and_clip_swim_sheet(
    const SkinSubstrate& sub, float h_scale, float z_mid, const SwimSheetParams& sp, SdfFn&& eval_sdf) {
  SwimClippedMesh out{};
  const size_t snv = sub.pos.size();
  if (snv < 24u || sub.tris.empty()) return out;

  std::vector<uint8_t> cand_keep(snv, 0u);
  for (size_t i = 0u; i < snv; ++i) {
    if (is_arm_vert_sub(sub, i, h_scale)) continue;
    const float yh = sub.pos[i].y / h_scale, axh = std::fabs(sub.pos[i].x) / h_scale;
    if (sp.medial_excl_axh > 0.0f && sub.is_torso[i] == 0u && yh < sp.medial_excl_y && axh < sp.medial_excl_axh &&
        (yh < sp.medial_excl_hard_y || (axh >= sp.medial_excl_keep_cleft_axh && sub.pos[i].x * sub.nrm[i].x < -0.18f))) continue;
    if (yh >= sp.y_min_cand && yh <= sp.y_max_cand && axh <= sp.max_axh_cand) cand_keep[i] = 1u;
  }

  SternalBridge bridge{};
  if (sp.use_sternal_bridge) bridge.build(sub, z_mid, h_scale);

  std::vector<int32_t> remap(snv, -1);
  std::vector<SwimVert> verts;
  std::vector<uint32_t> tris;
  verts.reserve(4096u);
  tris.reserve(16384u);

  const float base_off = sp.base_off * h_scale;
  auto add_cand_vert = [&](uint32_t si) -> uint32_t {
    if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
    const uint32_t ni = static_cast<uint32_t>(verts.size());
    remap[si] = static_cast<int32_t>(ni);
    const V3 p0 = sub.pos[si], n0 = sub.nrm[si];
    const float yh = p0.y / h_scale, axh = std::fabs(p0.x) / h_scale, zh = (p0.z - z_mid) / h_scale;

    V3 push_n = n0;
    if (sp.use_bust_dome && yh > 1.10f && yh < 1.24f && zh > 0.02f && n0.y < -0.22f) {
      const float iw = smoothstep01(-0.22f, -0.68f, n0.y);
      push_n = norm3({n0.x, n0.y * (1.0f - 0.65f * iw), std::max(n0.z, 0.38f * iw)});
    }
    V3 q = p0 + push_n * base_off;

    if (sp.use_sternal_bridge && zh > 0.015f && yh >= 1.11f && yh <= 1.39f && axh < 0.148f) {
      const float bz = bridge.sample(p0.x, p0.y, h_scale);
      if (bz > z_mid + 0.02f * h_scale) {
        const float wf = smoothstep01(1.11f, 1.18f, yh) * (1.0f - smoothstep01(1.32f, 1.38f, yh)) *
                         (1.0f - smoothstep01(0.088f, 0.145f, axh));
        const float z_t = bz + base_off;
        if (z_t > q.z) q.z += (z_t - q.z) * (sp.sternal_bridge_strength * wf);
      }
    }

    float micro_disp = 0.0f, ao = 0.955f;
    if (sp.use_micro_ripples) {
      if (yh > 1.13f && yh < 1.25f && axh > 0.088f && axh < 0.155f) {
        const float env = std::exp(-std::pow((yh - 1.19f) / 0.036f, 2.0f)) * smoothstep01(0.088f, 0.122f, axh);
        const float wv = std::sin(yh * 195.0f + axh * 45.0f);
        micro_disp += (0.5f + 0.5f * wv) * 0.00055f * env * h_scale;
        ao -= clamp01(-wv) * 0.035f * env;
      }
      if (zh > 0.01f && yh > 0.78f && yh < 0.89f && axh < 0.075f) {
        const float env = std::exp(-std::pow((yh - 0.835f) / 0.034f, 2.0f)) * (1.0f - smoothstep01(0.030f, 0.075f, axh));
        const float wv = std::sin((yh * 150.0f - axh * 115.0f) + 0.6f);
        micro_disp += (0.5f + 0.5f * wv) * 0.00045f * env * h_scale;
        ao -= clamp01(-wv) * 0.030f * env;
      }
    }
    q = q + n0 * micro_disp;

    uint8_t ja = sub.jid_a[si], jb = sub.jid_b[si];
    float jw = sub.jw_a[si];
    const bool chest_no_clav = (yh < 1.365f && zh > 0.010f);
    if ((ja >= 8u && ja <= 13u) || (chest_no_clav && (ja == 6u || ja == 7u))) ja = 2u;
    if ((jb >= 8u && jb <= 13u) || (chest_no_clav && (jb == 6u || jb == 7u))) { jb = ja; jw = 1.0f; }
    if (sp.lock_crotch_pelvis && yh < 0.840f && axh < 0.026f) { ja = 0u; jb = 0u; jw = 1.0f; }
    verts.push_back({q, p0, n0, ja, jb, jw, ao, 0u});
    return ni;
  };

  for (size_t t = 0u; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!cand_keep[a] || !cand_keep[b] || !cand_keep[c]) continue;
    const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
    if (y_avg < sp.cross_leg_y_avg) {
      const bool any_l = is_left_leg_j(sub.jid_a[a]) || is_left_leg_j(sub.jid_a[b]) || is_left_leg_j(sub.jid_a[c]);
      const bool any_r = is_right_leg_j(sub.jid_a[a]) || is_right_leg_j(sub.jid_a[b]) || is_right_leg_j(sub.jid_a[c]);
      if (any_l && any_r) continue;
      if (sp.cross_leg_by_x_sig && sub.is_torso[a] == 0u && sub.is_torso[b] == 0u && sub.is_torso[c] == 0u) {
        const float eps = 0.004f * h_scale;
        const bool pos_x = (sub.pos[a].x > eps) || (sub.pos[b].x > eps) || (sub.pos[c].x > eps);
        const bool neg_x = (sub.pos[a].x < -eps) || (sub.pos[b].x < -eps) || (sub.pos[c].x < -eps);
        if (pos_x && neg_x) continue;
      }
    }
    tris.push_back(add_cand_vert(a));
    tris.push_back(add_cand_vert(b));
    tris.push_back(add_cand_vert(c));
  }
  if (verts.size() < 24u || tris.empty()) return out;

  // 1-level watertight 4x midpoint subdivision before clipping
  {
    std::unordered_map<uint64_t, uint32_t> mid_map;
    mid_map.reserve(tris.size());
    auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t key = pack_edge_u64(a, b);
      const auto it = mid_map.find(key);
      if (it != mid_map.end()) return it->second;
      const uint32_t nid = static_cast<uint32_t>(verts.size());
      mid_map.emplace(key, nid);
      SwimVert mv = lerp_swim_vert(verts[a], verts[b], 0.5f);
      mv.is_boundary = 0u;
      verts.push_back(mv);
      return nid;
    };
    std::vector<uint32_t> sub_tris;
    sub_tris.reserve(tris.size() * 4u);
    for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
      const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
      const uint32_t mab = get_mid(a, b), mbc = get_mid(b, c), mca = get_mid(c, a);
      sub_tris.insert(sub_tris.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca});
    }
    tris.swap(sub_tris);
  }

  const float min_clr = sp.min_clr * h_scale;
  {
    const size_t nvc = verts.size();
    std::vector<std::vector<uint32_t>> cadj(nvc);
    for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
      const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
      cadj[a].insert(cadj[a].end(), {b, c}); cadj[b].insert(cadj[b].end(), {a, c}); cadj[c].insert(cadj[c].end(), {a, b});
    }
    for (int it = 0; it < sp.taubin_iters; ++it) {
      const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
      std::vector<V3> nxt(nvc);
      for (size_t i = 0u; i < nvc; ++i) {
        if (cadj[i].empty()) { nxt[i] = verts[i].pos; continue; }
        V3 avg{};
        for (uint32_t nb : cadj[i]) avg = avg + verts[nb].pos;
        avg = avg * (1.0f / static_cast<float>(cadj[i].size()));
        V3 p = verts[i].pos + (avg - verts[i].pos) * lam;
        const float proj = dot3(p - verts[i].base_p, verts[i].base_n);
        if (proj < min_clr) p = p + verts[i].base_n * (min_clr - proj);
        nxt[i] = p;
      }
      for (size_t i = 0u; i < nvc; ++i) verts[i].pos = nxt[i];
    }

    if (sp.use_bust_dome) {
      V3 apex_l{0.088f * h_scale, 1.235f * h_scale, -1e5f}, apex_r{-0.088f * h_scale, 1.235f * h_scale, -1e5f};
      for (size_t i = 0u; i < nvc; ++i) {
        const float yh = verts[i].base_p.y / h_scale, axh = std::fabs(verts[i].base_p.x) / h_scale;
        const float zh = (verts[i].base_p.z - z_mid) / h_scale;
        if (yh > 1.15f && yh < 1.31f && axh > 0.045f && axh < 0.140f && zh > 0.045f) {
          if (verts[i].pos.x >= 0.0f && verts[i].pos.z > apex_l.z) apex_l = verts[i].pos;
          if (verts[i].pos.x < 0.0f && verts[i].pos.z > apex_r.z) apex_r = verts[i].pos;
        }
      }
      if (apex_l.z > -1e4f && apex_r.z > -1e4f) {
        for (size_t i = 0u; i < nvc; ++i) {
          const V3& ap = (verts[i].pos.x >= 0.0f) ? apex_l : apex_r;
          const float r_ap = std::hypot(verts[i].pos.x - ap.x, verts[i].pos.y - ap.y) / h_scale;
          const float nz_push = smoothstep01(0.05f, 0.36f, verts[i].base_n.z);
          if (r_ap < 0.074f && nz_push > 1e-4f) {
            const float dome_pad = 1.0f - smoothstep01(0.020f, 0.070f, r_ap);
            const float ring = smoothstep01(0.004f, 0.018f, r_ap) * (1.0f - smoothstep01(0.028f, 0.072f, r_ap));
            verts[i].pos = verts[i].pos + verts[i].base_n * ((0.0026f * dome_pad + 0.0026f * ring) * nz_push * h_scale);
          }
        }
        for (int bp = 0; bp < sp.dome_bust_passes; ++bp) {
          std::vector<V3> nxt(nvc);
          for (size_t i = 0u; i < nvc; ++i) {
            const float yh = verts[i].base_p.y / h_scale, axh = std::fabs(verts[i].base_p.x) / h_scale;
            const V3& ap = (verts[i].pos.x >= 0.0f) ? apex_l : apex_r;
            const float r_ap = std::hypot(verts[i].pos.x - ap.x, verts[i].pos.y - ap.y) / h_scale;
            const float nz_bust = smoothstep01(0.02f, 0.28f, verts[i].base_n.z);
            const bool in_bust = (r_ap < 0.092f && nz_bust > 1e-4f);
            // Smooth across the full anterior-lateral breast mound (axh 0.04..0.138) to erase lateral nipple-cliff crescents.
            const bool in_lat_bust = (verts[i].base_n.z > 0.14f && axh > 0.042f && axh < 0.138f && yh > 1.150f && yh < 1.315f);
            const bool in_imf = (verts[i].base_n.z > 0.15f && axh < 0.145f && yh > 1.105f && yh < 1.210f);
            const bool in_mid_f = (verts[i].base_n.z > 0.25f && axh < 0.068f && yh > 0.745f && yh < 1.32f);
            const bool in_mid_b = (verts[i].base_n.z < -0.18f && axh < 0.056f && yh > 0.750f && yh < 1.02f);
            if (cadj[i].empty() || (!in_bust && !in_lat_bust && !in_imf && !in_mid_f && !in_mid_b)) { nxt[i] = verts[i].pos; continue; }
            const float w_lat = in_lat_bust
                                    ? (0.62f * smoothstep01(0.14f, 0.42f, verts[i].base_n.z) *
                                       smoothstep01(0.042f, 0.065f, axh) * (1.0f - smoothstep01(0.118f, 0.138f, axh)) *
                                       smoothstep01(1.150f, 1.185f, yh) * (1.0f - smoothstep01(1.285f, 1.315f, yh)))
                                    : 0.0f;
            const float w_sm = (in_imf || in_mid_f || in_mid_b)
                                   ? std::max(0.50f, w_lat)
                                   : std::max(w_lat, 0.56f * nz_bust * (1.0f - smoothstep01(0.056f, 0.092f, r_ap)));
            V3 avg{};
            for (uint32_t nb : cadj[i]) avg = avg + verts[nb].pos;
            avg = avg * (1.0f / static_cast<float>(cadj[i].size()));
            V3 p = verts[i].pos + (avg - verts[i].pos) * w_sm;
            const float proj = dot3(p - verts[i].base_p, verts[i].base_n);
            const float ap_soft = (1.0f - smoothstep01(0.014f, 0.028f, r_ap)) * smoothstep01(0.15f, 0.35f, verts[i].base_n.z);
            const float lat_clr = min_clr + std::max(0.0f, 0.0030f * h_scale - min_clr) * clamp01(w_lat * 1.6f);
            const float loc_clr = std::max(lat_clr, min_clr * (1.0f - 0.22f * ap_soft));
            if (proj < loc_clr) p = p + verts[i].base_n * (loc_clr - proj);
            nxt[i] = p;
          }
          for (size_t i = 0u; i < nvc; ++i) verts[i].pos = nxt[i];
        }
        // Localized apex + lateral-areola cliff fairing erases sharp nipple ridges & grazing crescents cleanly.
        for (int np = 0; np < sp.apex_fair_passes + 4; ++np) {
          std::vector<V3> nxt(nvc);
          for (size_t i = 0u; i < nvc; ++i) {
            const float yh = verts[i].base_p.y / h_scale, axh = std::fabs(verts[i].base_p.x) / h_scale;
            const V3& ap = (verts[i].pos.x >= 0.0f) ? apex_l : apex_r;
            const float r_ap = std::hypot(verts[i].pos.x - ap.x, verts[i].pos.y - ap.y) / h_scale;
            const bool in_ap = (np < sp.apex_fair_passes && r_ap < 0.026f && verts[i].base_n.z > 0.22f);
            const bool in_nip_cliff = (axh > 0.078f && axh < 0.130f && yh > 1.210f && yh < 1.285f && verts[i].base_n.z > 0.24f);
            if (cadj[i].empty() || (!in_ap && !in_nip_cliff)) { nxt[i] = verts[i].pos; continue; }
            const float w_ap = in_ap ? (0.56f * (1.0f - smoothstep01(0.012f, 0.026f, r_ap))) : 0.0f;
            const float w_nc = in_nip_cliff
                                   ? (0.58f * smoothstep01(0.078f, 0.092f, axh) * (1.0f - smoothstep01(0.114f, 0.130f, axh)) *
                                      smoothstep01(1.210f, 1.228f, yh) * (1.0f - smoothstep01(1.268f, 1.285f, yh)))
                                   : 0.0f;
            V3 avg{};
            for (uint32_t nb : cadj[i]) avg = avg + verts[nb].pos;
            avg = avg * (1.0f / static_cast<float>(cadj[i].size()));
            V3 p = verts[i].pos + (avg - verts[i].pos) * std::max(w_ap, w_nc);
            const float proj = dot3(p - verts[i].base_p, verts[i].base_n);
            const float base_ap_clr = std::max(0.0020f * h_scale, min_clr * 0.74f);
            const float apex_clr = base_ap_clr + std::max(0.0f, 0.0030f * h_scale - base_ap_clr) * clamp01(w_nc * 1.7f);
            if (proj < apex_clr) p = p + verts[i].base_n * (apex_clr - proj);
            nxt[i] = p;
          }
          for (size_t i = 0u; i < nvc; ++i) verts[i].pos = nxt[i];
        }
        if (sp.apex_soft_crown_m > 1e-6f) {
          for (size_t i = 0u; i < nvc; ++i) {
            const V3& ap = (verts[i].pos.x >= 0.0f) ? apex_l : apex_r;
            const float r_ap = std::hypot(verts[i].pos.x - ap.x, verts[i].pos.y - ap.y) / h_scale;
            if (r_ap < 0.038f && verts[i].base_n.z > 0.20f) {
              const float crown_w = std::exp(-std::pow(r_ap / 0.020f, 2.0f));
              verts[i].pos = verts[i].pos + verts[i].base_n * (sp.apex_soft_crown_m * crown_w * h_scale);
            }
          }
        }
      }
    }
  }

  // Exact analytical Marching-Triangles iso-contour clip at `sdf == 0`
  const size_t nvc = verts.size();
  std::vector<float> phi(nvc, -1.0f);
  for (size_t i = 0u; i < nvc; ++i) {
    float d = eval_sdf(verts[i].base_p);
    if (std::fabs(d) < 1e-5f) d = (d >= 0.0f) ? 1e-5f : -1e-5f;
    phi[i] = d;
  }

  std::vector<SwimVert>& clip_v = out.verts;
  std::vector<uint32_t>& clip_t = out.tris;
  std::vector<std::pair<uint32_t, uint32_t>>& bnd_edges = out.bnd_edges;
  clip_v.reserve(nvc);
  clip_t.reserve(tris.size());
  bnd_edges.reserve(512u);

  std::vector<int32_t> orig_to_clip(nvc, -1);
  std::unordered_map<uint64_t, uint32_t> cut_edge_map;
  cut_edge_map.reserve(1024u);

  auto get_orig_v = [&](uint32_t oi) -> uint32_t {
    if (orig_to_clip[oi] >= 0) return static_cast<uint32_t>(orig_to_clip[oi]);
    const uint32_t ni = static_cast<uint32_t>(clip_v.size());
    orig_to_clip[oi] = static_cast<int32_t>(ni);
    clip_v.push_back(verts[oi]);
    return ni;
  };
  auto get_cut_v = [&](uint32_t oa, uint32_t ob) -> uint32_t {
    const uint64_t key = pack_edge_u64(oa, ob);
    const auto it = cut_edge_map.find(key);
    if (it != cut_edge_map.end()) return it->second;
    const float t = clamp01(phi[oa] / (phi[oa] - phi[ob]));
    SwimVert cv = lerp_swim_vert(verts[oa], verts[ob], t);
    const float proj = dot3(cv.pos - cv.base_p, cv.base_n);
    if (proj < min_clr) cv.pos = cv.pos + cv.base_n * (min_clr - proj);
    const uint32_t ni = static_cast<uint32_t>(clip_v.size());
    cut_edge_map.emplace(key, ni);
    clip_v.push_back(cv);
    return ni;
  };

  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
    uint32_t idx[3] = {tris[t], tris[t + 1u], tris[t + 2u]};
    const int in_cnt = (phi[idx[0]] >= 0.0f) + (phi[idx[1]] >= 0.0f) + (phi[idx[2]] >= 0.0f);
    if (in_cnt == 0) continue;
    if (in_cnt == 3) {
      clip_t.insert(clip_t.end(), {get_orig_v(idx[0]), get_orig_v(idx[1]), get_orig_v(idx[2])});
      continue;
    }
    if (in_cnt == 1) {
      if (phi[idx[1]] >= 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[2]] >= 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      const uint32_t v0 = get_orig_v(idx[0]), m01 = get_cut_v(idx[0], idx[1]), m02 = get_cut_v(idx[0], idx[2]);
      clip_t.insert(clip_t.end(), {v0, m01, m02});
      bnd_edges.emplace_back(m01, m02);
    } else {
      if (phi[idx[0]] < 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[1]] < 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      const uint32_t v0 = get_orig_v(idx[0]), v1 = get_orig_v(idx[1]);
      const uint32_t m12 = get_cut_v(idx[1], idx[2]), m20 = get_cut_v(idx[2], idx[0]);
      clip_t.insert(clip_t.end(), {v0, v1, m12, v0, m12, m20});
      bnd_edges.emplace_back(m12, m20);
    }
  }
  const size_t nv = clip_v.size();
  if (nv < 24u || clip_t.empty()) return out;

  if (sp.fair_boundary_xyz) {
    // 1. Cull tiny disconnected clipped scrap components (< 20 tris) from Torso/Limbs seam overlap.
    std::vector<uint32_t> uf(nv);
    for (size_t i = 0u; i < nv; ++i) uf[i] = static_cast<uint32_t>(i);
    auto uf_find = [&](uint32_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) {
      const uint32_t ra = uf_find(clip_t[t]), rb = uf_find(clip_t[t + 1u]), rc = uf_find(clip_t[t + 2u]);
      if (ra != rb) uf[rb] = ra;
      if (ra != rc) uf[rc] = ra;
    }
    std::unordered_map<uint32_t, uint32_t> comp_tris;
    for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) ++comp_tris[uf_find(clip_t[t])];
    std::vector<uint32_t> clean_t; clean_t.reserve(clip_t.size());
    for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) {
      if (comp_tris[uf_find(clip_t[t])] >= 20u) clean_t.insert(clean_t.end(), {clip_t[t], clip_t[t + 1u], clip_t[t + 2u]});
    }
    if (clean_t.size() >= 24u) {
      clip_t.swap(clean_t);
      std::vector<std::pair<uint32_t, uint32_t>> kept_be; kept_be.reserve(bnd_edges.size());
      for (const auto& [u, v] : bnd_edges) {
        if (comp_tris[uf_find(u)] >= 20u && comp_tris[uf_find(v)] >= 20u && len3(clip_v[v].pos - clip_v[u].pos) > 1e-5f * h_scale) {
          kept_be.emplace_back(u, v);
        }
      }
      bnd_edges.swap(kept_be);
    }
    // 2. Spatial hash grid on live non-arm SkinSubstrate for exact skin-surface offset snapping (+1.6 mm).
    const float cell_sz = 0.016f * h_scale;
    auto ckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
      return (static_cast<uint64_t>(ix + 32768) << 40u) | (static_cast<uint64_t>(iy + 32768) << 20u) | static_cast<uint64_t>(iz + 32768);
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> sk_grid;
    sk_grid.reserve(sub.pos.size() / 4u + 64u);
    for (size_t si = 0u; si < sub.pos.size(); ++si) {
      if (is_arm_vert_sub(sub, si, h_scale)) continue;
      const float yh = sub.pos[si].y / h_scale;
      if (yh < sp.y_min_cand - 0.045f || yh > sp.y_max_cand + 0.045f) continue;
      sk_grid[ckey(static_cast<int>(std::floor(sub.pos[si].x / cell_sz)), static_cast<int>(std::floor(sub.pos[si].y / cell_sz)),
                   static_cast<int>(std::floor(sub.pos[si].z / cell_sz)))].push_back(static_cast<uint32_t>(si));
    }
    auto snap_skin = [&](const V3& p, SwimVert& sv, float off_lo, float off_hi) {
      const int gx = static_cast<int>(std::floor(p.x / cell_sz)), gy = static_cast<int>(std::floor(p.y / cell_sz)), gz = static_cast<int>(std::floor(p.z / cell_sz));
      const float r2_lim = (0.022f * h_scale) * (0.022f * h_scale);
      V3 acc_p{}, acc_n{}; float acc_w = 0.0f;
      for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
        const auto it = sk_grid.find(ckey(gx + dx, gy + dy, gz + dz));
        if (it == sk_grid.end()) continue;
        for (uint32_t si : it->second) {
          const V3 d = p - sub.pos[si]; const float d2 = dot3(d, d);
          if (d2 > r2_lim) continue;
          const float w = 1.0f / (d2 + 1e-6f * h_scale * h_scale);
          acc_p = acc_p + sub.pos[si] * w; acc_n = acc_n + sub.nrm[si] * w; acc_w += w;
        }
      }
      if (acc_w > 1e-6f && len3(acc_n) > 1e-5f) { sv.base_p = acc_p * (1.0f / acc_w); sv.base_n = norm3(acc_n); }
      const float dn = dot3(p - sv.base_p, sv.base_n);
      sv.pos = p + sv.base_n * (clampf(dn, off_lo, off_hi) - dn);
    };
    // 3. Build boundary ring adjacency, weld <= 3.5 mm seam splits, & run 4-pass arc-weighted curve smoothing.
    std::vector<std::vector<uint32_t>> b_adj(nv);
    auto add_bl = [&](uint32_t a, uint32_t b) {
      if (a == b) return;
      if (std::find(b_adj[a].begin(), b_adj[a].end(), b) == b_adj[a].end()) b_adj[a].push_back(b);
      if (std::find(b_adj[b].begin(), b_adj[b].end(), a) == b_adj[b].end()) b_adj[b].push_back(a);
    };
    for (const auto& [u, v] : bnd_edges) add_bl(u, v);
    std::vector<uint32_t> oends;
    for (size_t i = 0u; i < nv; ++i) if (clip_v[i].is_boundary && b_adj[i].size() == 1u) oends.push_back(static_cast<uint32_t>(i));
    for (size_t a = 0u; a < oends.size(); ++a) {
      const uint32_t va = oends[a];
      if (b_adj[va].size() != 1u) continue;
      uint32_t best_b = va; float best_d = 0.0035f * h_scale;
      for (size_t b = a + 1u; b < oends.size(); ++b) {
        const uint32_t vb = oends[b];
        if (b_adj[vb].size() != 1u) continue;
        const float d = len3(clip_v[vb].pos - clip_v[va].pos);
        if (d < best_d) { best_d = d; best_b = vb; }
      }
      if (best_b != va) add_bl(va, best_b);
    }
    const float off_lo = 0.0016f * h_scale, off_hi = std::max(0.0022f, sp.min_clr * 0.78f) * h_scale;
    for (int bit = 0; bit < 4; ++bit) {
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (!clip_v[i].is_boundary || b_adj[i].size() < 2u) { nxt[i] = clip_v[i].pos; continue; }
        V3 tgt{};
        if (b_adj[i].size() == 2u) {
          const V3 p0 = clip_v[b_adj[i][0]].pos, p1 = clip_v[b_adj[i][1]].pos;
          const float d0 = std::max(1e-4f * h_scale, len3(clip_v[i].pos - p0)), d1 = std::max(1e-4f * h_scale, len3(p1 - clip_v[i].pos));
          tgt = ((p0 * d1 + p1 * d0) * (1.0f / (d0 + d1))) * 0.55f + (p0 + p1) * 0.225f;
        } else {
          for (uint32_t nb : b_adj[i]) tgt = tgt + clip_v[nb].pos;
          tgt = tgt * (1.0f / static_cast<float>(b_adj[i].size()));
        }
        nxt[i] = clip_v[i].pos * 0.38f + tgt * 0.62f;
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (!clip_v[i].is_boundary || b_adj[i].size() < 2u) continue;
        const float yh = clip_v[i].base_p.y / h_scale, zh = (clip_v[i].base_p.z - z_mid) / h_scale;
        const bool sternal = (sp.use_sternal_bridge && yh > 1.12f && yh < 1.35f && zh > 0.02f);
        snap_skin(nxt[i], clip_v[i], off_lo, sternal ? (0.0042f * h_scale) : off_hi);
      }
    }
    // 4. Relax 1-ring interior neighbors adjacent to smoothed hem & drop <4-vert stray boundary fragments.
    std::vector<std::vector<uint32_t>> tri_adj(nv);
    std::vector<uint8_t> near_bnd(nv, 0u);
    for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) {
      const uint32_t a = clip_t[t], b = clip_t[t + 1u], c = clip_t[t + 2u];
      tri_adj[a].insert(tri_adj[a].end(), {b, c}); tri_adj[b].insert(tri_adj[b].end(), {a, c}); tri_adj[c].insert(tri_adj[c].end(), {a, b});
      if (clip_v[a].is_boundary || clip_v[b].is_boundary || clip_v[c].is_boundary) near_bnd[a] = near_bnd[b] = near_bnd[c] = 1u;
    }
    for (int rp = 0; rp < 2; ++rp) {
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (clip_v[i].is_boundary || !near_bnd[i] || tri_adj[i].empty()) { nxt[i] = clip_v[i].pos; continue; }
        V3 avg{}; for (uint32_t nb : tri_adj[i]) avg = avg + clip_v[nb].pos;
        V3 p = clip_v[i].pos * 0.65f + (avg * (1.0f / static_cast<float>(tri_adj[i].size()))) * 0.35f;
        const float proj = dot3(p - clip_v[i].base_p, clip_v[i].base_n);
        if (proj < off_lo) p = p + clip_v[i].base_n * (off_lo - proj);
        nxt[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) clip_v[i].pos = nxt[i];
    }
    std::vector<int32_t> b_comp(nv, -1); std::vector<uint32_t> b_sz, q_bfs;
    for (size_t i = 0u; i < nv; ++i) {
      if (!clip_v[i].is_boundary || b_adj[i].empty() || b_comp[i] >= 0) continue;
      const int32_t cid = static_cast<int32_t>(b_sz.size()); uint32_t cnt = 0u;
      q_bfs.assign(1u, static_cast<uint32_t>(i)); b_comp[i] = cid;
      for (size_t qi = 0u; qi < q_bfs.size(); ++qi) {
        ++cnt;
        for (uint32_t nb : b_adj[q_bfs[qi]]) if (b_comp[nb] < 0) { b_comp[nb] = cid; q_bfs.push_back(nb); }
      }
      b_sz.push_back(cnt);
    }
    std::vector<std::pair<uint32_t, uint32_t>> filt_be; filt_be.reserve(bnd_edges.size());
    for (const auto& [u, v] : bnd_edges) if (b_comp[u] >= 0 && b_sz[static_cast<size_t>(b_comp[u])] >= 4u) filt_be.emplace_back(u, v);
    if (!filt_be.empty()) bnd_edges.swap(filt_be);
  }
  // Smooth 2-bone LBS joint weight transitions across Pelvis/Thigh/Lumbar/Thorax boundaries (zero standing drift!)
  {
    std::vector<std::vector<uint32_t>> wadj(nv);
    for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) {
      const uint32_t a = clip_t[t], b = clip_t[t + 1u], c = clip_t[t + 2u];
      wadj[a].insert(wadj[a].end(), {b, c}); wadj[b].insert(wadj[b].end(), {a, c}); wadj[c].insert(wadj[c].end(), {a, b});
    }
    for (int wp = 0; wp < 6; ++wp) {
      std::vector<uint8_t> nja(nv), njb(nv); std::vector<float> njw(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nja[i] = clip_v[i].jid_a; njb[i] = clip_v[i].jid_b; njw[i] = clip_v[i].jw_a;
        if (wadj[i].empty()) continue;
        const float xi = clip_v[i].base_p.x;
        std::array<float, 20> acc{};
        auto add_w = [&](uint8_t j, float w) {
          if (j >= 20u || w <= 1e-6f) return;
          if (xi < -0.008f * h_scale && is_left_leg_j(j)) j = 0u;
          if (xi >  0.008f * h_scale && is_right_leg_j(j)) j = 0u;
          acc[j] += w;
        };
        add_w(clip_v[i].jid_a, 0.55f * clip_v[i].jw_a);
        add_w(clip_v[i].jid_b, 0.55f * (1.0f - clip_v[i].jw_a));
        const float nb_s = 0.45f / static_cast<float>(wadj[i].size());
        for (uint32_t nb : wadj[i]) { add_w(clip_v[nb].jid_a, nb_s * clip_v[nb].jw_a); add_w(clip_v[nb].jid_b, nb_s * (1.0f - clip_v[nb].jw_a)); }
        uint8_t b0 = 0u, b1 = 0u; float w0 = -1.0f, w1 = -1.0f;
        for (uint8_t j = 0u; j < 20u; ++j) {
          if (acc[j] > w0) { w1 = w0; b1 = b0; w0 = acc[j]; b0 = j; } else if (acc[j] > w1) { w1 = acc[j]; b1 = j; }
        }
        if (w0 > 1e-5f) { nja[i] = b0; njb[i] = (w1 > 0.015f) ? b1 : b0; njw[i] = (w1 > 0.015f) ? clamp01(w0 / (w0 + w1)) : 1.0f; }
      }
      for (size_t i = 0u; i < nv; ++i) { clip_v[i].jid_a = nja[i]; clip_v[i].jid_b = njb[i]; clip_v[i].jw_a = njw[i]; }
    }
  }
  recompute_mesh_normals(out);
  return out;
}

void append_swim_body_shell(ProceduralBoneMesh& dst, const SwimClippedMesh& m, uint8_t body_mat) {
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty()) return;
  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const SwimVert& sv = m.verts[i];
    dst.positions.insert(dst.positions.end(), {sv.pos.x, sv.pos.y, sv.pos.z});
    dst.normals.insert(dst.normals.end(), {m.v_nrm[i].x, m.v_nrm[i].y, m.v_nrm[i].z});
    dst.vertex_material.push_back(body_mat);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(clampf(sv.ao, 0.52f, 0.98f) * 255.0f), 96L, 250L)));
    dst.vertex_joint_id.push_back(sv.jid_a);
    dst.vertex_joint_id_b.push_back(sv.jid_b);
    dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
  }
  for (uint32_t idx : m.tris) dst.indices.push_back(dst_vb + idx);
}

void emit_swim_bound_ribbon(
    ProceduralBoneMesh& dst, const SwimClippedMesh& m, float h_scale, uint8_t trim_mat,
    float band_w_m = 0.0082f, float strap_w_m = 0.0054f, float strap_yh_thresh = 1.370f) {
  const size_t nv = m.verts.size();
  if (nv < 24u || m.bnd_edges.empty()) return;

  std::vector<V3> b_nrm(nv);
  for (size_t i = 0u; i < nv; ++i) {
    b_nrm[i] = m.verts[i].is_boundary ? norm3(m.verts[i].base_n * 0.72f + m.v_nrm[i] * 0.28f) : m.v_nrm[i];
  }
  std::vector<V3> b_in_dir(nv, {0.0f, 0.0f, 0.0f});
  for (const auto& [u, v] : m.bnd_edges) {
    const V3 e = m.verts[v].pos - m.verts[u].pos;
    if (len3(e) < 1e-5f * h_scale) continue;
    const V3 ind = cross3(norm3(b_nrm[u] + b_nrm[v]), norm3(e));
    b_in_dir[u] = b_in_dir[u] + ind;
    b_in_dir[v] = b_in_dir[v] + ind;
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const V3 ind = b_in_dir[i] - b_nrm[i] * dot3(b_in_dir[i], b_nrm[i]);
    b_in_dir[i] = (len3(ind) > 1e-7f) ? norm3(ind) : V3{0.0f, 0.0f, 0.0f};
  }
  std::vector<std::vector<uint32_t>> ba(nv);
  for (const auto& [u, v] : m.bnd_edges) { ba[u].push_back(v); ba[v].push_back(u); }
  for (int it = 0; it < 12; ++it) {
    auto nxt = b_in_dir;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u || len3(b_in_dir[i]) < 0.5f) continue;
      V3 acc = b_in_dir[i] * 2.0f;
      for (uint32_t nb : ba[i]) if (len3(b_in_dir[nb]) > 0.5f) acc = acc + b_in_dir[nb];
      acc = acc - b_nrm[i] * dot3(acc, b_nrm[i]);
      if (len3(acc) > 1e-6f) nxt[i] = norm3(acc);
    }
    b_in_dir.swap(nxt);
  }

  // Smooth convex folded athletic elastic binding cross-section (solid clean white surface sitting
  // cleanly above the body shell with zero Z-fighting grey dots and low cross-section dihedral).
  constexpr int kSec = 7;
  constexpr float kInFrac[kSec] = {0.00f, 0.16f, 0.36f, 0.56f, 0.74f, 0.88f, 1.00f};
  constexpr float kOutMm[kSec]  = {0.00015f, 0.00095f, 0.00122f, 0.00118f, 0.00102f, 0.00084f, 0.00058f};
  constexpr float kSecAo[kSec]  = {0.91f, 0.98f, 0.98f, 0.96f, 0.95f, 0.93f, 0.95f};
  std::vector<int32_t> bnd_strip_base(nv, -1);
  auto get_strip_base = [&](uint32_t vi) -> uint32_t {
    if (bnd_strip_base[vi] >= 0) return static_cast<uint32_t>(bnd_strip_base[vi]);
    const uint32_t sb = static_cast<uint32_t>(dst.positions.size() / 3u);
    bnd_strip_base[vi] = static_cast<int32_t>(sb);
    const SwimVert& sv = m.verts[vi];
    const V3 n = b_nrm[vi], ind = b_in_dir[vi];
    const float sw = smoothstep01(strap_yh_thresh - 0.030f, strap_yh_thresh + 0.030f, sv.base_p.y / h_scale);
    const float bw = (band_w_m * (1.0f - sw) + strap_w_m * sw) * h_scale;
    for (int s = 0; s < kSec; ++s) {
      const V3 pp = sv.pos + ind * (bw * kInFrac[s]) + n * (kOutMm[s] * h_scale);
      V3 sn = n;
      if (s == 0) sn = norm3(n * 0.72f + ind * (-0.69f));
      else if (s == 1) sn = norm3(n * 0.94f + ind * (-0.34f));
      else if (s == 5) sn = norm3(n * 0.96f + ind * 0.28f);
      else if (s == 6) sn = norm3(n * 0.94f + ind * 0.34f);
      dst.positions.insert(dst.positions.end(), {pp.x, pp.y, pp.z});
      dst.normals.insert(dst.normals.end(), {sn.x, sn.y, sn.z});
      dst.vertex_material.push_back(trim_mat);
      dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(kSecAo[s] * 255.0f), 96L, 250L)));
      dst.vertex_joint_id.push_back(sv.jid_a);
      dst.vertex_joint_id_b.push_back(sv.jid_b);
      dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
    }
    return sb;
  };

  for (const auto& [u, v] : m.bnd_edges) {
    if (len3(b_in_dir[u]) < 0.5f || len3(b_in_dir[v]) < 0.5f) continue;
    if (dot3(b_in_dir[u], b_in_dir[v]) < 0.40f) continue;
    if (len3(m.verts[v].pos - m.verts[u].pos) < 0.00005f * h_scale) continue;
    const uint32_t su = get_strip_base(u), sv = get_strip_base(v);
    for (int s = 0; s < kSec - 1; ++s) {
      const uint32_t u0 = su + static_cast<uint32_t>(s), u1 = u0 + 1u;
      const uint32_t v0 = sv + static_cast<uint32_t>(s), v1 = v0 + 1u;
      dst.indices.insert(dst.indices.end(), {u0, v0, v1, u0, v1, u1});
    }
  }
}

/// Hidden watertight perineal-to-intergluteal gusset liner sealing the posterior intergluteal seam
/// (`-55 deg`) cleanly into the anterior crotch (`+35 deg`). Seated strictly inside/above the inferior
/// pelvic skin silhouette (`y >= skin_crotch_y + 1.8 mm`), recessed `-1.2 mm` behind the outer swimsuit
/// shell, and tapering narrow (`<= 13.6 mm` width anteriorly) -> ZERO front protruding tab, ZERO back pinhole.
void append_swim_gusset_bridge(
    ProceduralBoneMesh& dst, const SwimClippedMesh& m, const SkinSubstrate& sub,
    float z_mid, float h_scale, uint8_t body_mat) {
  constexpr int kNArc = 22, kNX = 9;
  constexpr float kAngMin = -0.96f, kAngMax = 0.62f;  // -55 deg intergluteal -> +35 deg recessed anterior
  const float yc = 0.855f * h_scale;
  std::array<float, kNArc> r_shell{}, r_skin{};
  r_shell.fill(-1.0f); r_skin.fill(-1.0f);

  float skin_crotch_y = 0.794f * h_scale, shell_front_min_y = 0.796f * h_scale;
  bool has_sk = false, has_sh = false;
  for (size_t si = 0u; si < sub.pos.size(); ++si) {
    if (is_arm_vert_sub(sub, si, h_scale)) continue;
    const V3& p = sub.pos[si]; const float yh = p.y / h_scale;
    if (std::fabs(p.x) <= 0.011f * h_scale && yh >= 0.760f && yh <= 0.860f && std::fabs(p.z - z_mid) <= 0.055f * h_scale) {
      if (!has_sk || p.y < skin_crotch_y) { skin_crotch_y = p.y; has_sk = true; }
    }
  }
  for (const auto& sv : m.verts) {
    const float yh = sv.pos.y / h_scale;
    if (std::fabs(sv.pos.x) <= 0.022f * h_scale && sv.pos.z >= z_mid - 0.008f * h_scale && yh >= 0.760f && yh <= 0.860f) {
      if (!has_sh || sv.pos.y < shell_front_min_y) { shell_front_min_y = sv.pos.y; has_sh = true; }
    }
  }
  for (int ia = 0; ia < kNArc; ++ia) {
    const float ang = kAngMin + (kAngMax - kAngMin) * static_cast<float>(ia) / static_cast<float>(kNArc - 1);
    const float d_z = std::sin(ang), d_y = -std::cos(ang);
    float min_r = 1e9f, max_sr = -1.0f; int cnt_r = 0;
    for (const auto& sv : m.verts) {
      if (std::fabs(sv.pos.x) > 0.024f * h_scale) continue;
      const float ry = sv.pos.y - yc, rz = sv.pos.z - z_mid, rl = std::hypot(ry, rz);
      if (rl >= 0.036f * h_scale && rl <= 0.165f * h_scale && (ry * d_y + rz * d_z) / rl > 0.965f) {
        min_r = std::min(min_r, rl); ++cnt_r;
      }
    }
    if (cnt_r > 0) r_shell[static_cast<size_t>(ia)] = min_r;
    for (size_t si = 0u; si < sub.pos.size(); ++si) {
      if (is_arm_vert_sub(sub, si, h_scale) || std::fabs(sub.pos[si].x) > 0.011f * h_scale) continue;
      const float ry = sub.pos[si].y - yc, rz = sub.pos[si].z - z_mid, rl = std::hypot(ry, rz);
      if (rl >= 0.032f * h_scale && rl <= 0.155f * h_scale && (ry * d_y + rz * d_z) / rl > 0.965f && rl > max_sr) max_sr = rl;
    }
    if (max_sr > 0.0f) r_skin[static_cast<size_t>(ia)] = max_sr;
  }

  auto fill_and_smooth = [](std::array<float, kNArc>& arr) {
    for (int pass = 0; pass < 8; ++pass) {
      auto nxt = arr;
      for (int ia = 0; ia < kNArc; ++ia) {
        const size_t i = static_cast<size_t>(ia);
        if (arr[i] < 0.0f) {
          float s = 0.0f; int c = 0;
          if (ia > 0 && arr[i - 1u] > 0.0f) { s += arr[i - 1u]; ++c; }
          if (ia + 1 < kNArc && arr[i + 1u] > 0.0f) { s += arr[i + 1u]; ++c; }
          if (c > 0) nxt[i] = s / static_cast<float>(c);
        } else if (ia > 0 && ia + 1 < kNArc && arr[i - 1u] > 0.0f && arr[i + 1u] > 0.0f) {
          nxt[i] = arr[i] * 0.50f + 0.25f * (arr[i - 1u] + arr[i + 1u]);
        }
      }
      arr = nxt;
    }
  };
  fill_and_smooth(r_shell);
  fill_and_smooth(r_skin);
  for (float r : r_shell) if (r < 0.034f * h_scale) return;

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  const float y_crotch_floor = std::max(skin_crotch_y + 0.0018f * h_scale, shell_front_min_y + 0.0015f * h_scale);
  std::array<V3, kNArc * kNX> gpos{}, gnrm{};
  for (int ia = 0; ia < kNArc; ++ia) {
    const float u = static_cast<float>(ia) / static_cast<float>(kNArc - 1), ang = kAngMin + (kAngMax - kAngMin) * u;
    const float d_z = std::sin(ang), d_y = -std::cos(ang), end_t = std::fabs(u * 2.0f - 1.0f);
    const float ant_w = smoothstep01(-0.28f, 0.28f, ang);
    const float half_w = (0.0110f * (1.0f - ant_w) + 0.0068f * ant_w) * (1.0f - 0.32f * smoothstep01(0.55f, 1.0f, end_t)) * h_scale;
    const float end_tuck = -0.0026f * h_scale * std::pow(end_t, 2.2f);
    const float r_sh = r_shell[static_cast<size_t>(ia)] - 0.0012f * h_scale;
    const float r_sk = (r_skin[static_cast<size_t>(ia)] > 0.030f * h_scale)
                           ? std::min(r_shell[static_cast<size_t>(ia)] - 0.0008f * h_scale, r_skin[static_cast<size_t>(ia)] + 0.0008f * h_scale)
                           : r_sh;
    const float r_base = std::min(r_sh, std::max(r_sh - 0.0006f * h_scale, r_sk)) + end_tuck;
    const float y_lim = (ang >= -0.22f) ? y_crotch_floor : (skin_crotch_y + 0.0015f * h_scale);
    for (int ix = 0; ix < kNX; ++ix) {
      const float sx = -1.0f + 2.0f * static_cast<float>(ix) / static_cast<float>(kNX - 1);
      const float r_pt = r_base - 0.0016f * h_scale * sx * sx;
      gpos[static_cast<size_t>(ia * kNX + ix)] = {sx * half_w, std::max(y_lim, yc + d_y * r_pt + 0.0014f * h_scale * sx * sx), z_mid + d_z * r_pt};
    }
  }
  for (int ia = 0; ia < kNArc - 1; ++ia) for (int ix = 0; ix < kNX - 1; ++ix) {
    const size_t i0 = static_cast<size_t>(ia * kNX + ix), i1 = i0 + 1u, i2 = i0 + static_cast<size_t>(kNX), i3 = i2 + 1u;
    const V3 n0 = cross3(gpos[i1] - gpos[i0], gpos[i3] - gpos[i0]), n1 = cross3(gpos[i3] - gpos[i0], gpos[i2] - gpos[i0]);
    gnrm[i0] = gnrm[i0] + n0 + n1; gnrm[i1] = gnrm[i1] + n0; gnrm[i2] = gnrm[i2] + n1; gnrm[i3] = gnrm[i3] + n0 + n1;
  }
  for (int ia = 0; ia < kNArc; ++ia) {
    const float ang = kAngMin + (kAngMax - kAngMin) * static_cast<float>(ia) / static_cast<float>(kNArc - 1);
    const V3 fn_fb = norm3({0.0f, -std::cos(ang), std::sin(ang)});
    for (int ix = 0; ix < kNX; ++ix) {
      const size_t idx = static_cast<size_t>(ia * kNX + ix);
      const float sx = -1.0f + 2.0f * static_cast<float>(ix) / static_cast<float>(kNX - 1);
      const V3 nrm = (len3(gnrm[idx]) > 1e-8f) ? norm3(gnrm[idx]) : fn_fb;
      dst.positions.insert(dst.positions.end(), {gpos[idx].x, gpos[idx].y, gpos[idx].z});
      dst.normals.insert(dst.normals.end(), {nrm.x, nrm.y, nrm.z});
      dst.vertex_material.push_back(body_mat);
      dst.vertex_ao.push_back(static_cast<uint8_t>(242u - static_cast<uint8_t>(std::fabs(sx) * 10.0f)));
      dst.vertex_joint_id.push_back(0u); dst.vertex_joint_id_b.push_back(0u); dst.vertex_joint_w_a.push_back(1.0f);
    }
  }
  for (int ia = 0; ia < kNArc - 1; ++ia) for (int ix = 0; ix < kNX - 1; ++ix) {
    const uint32_t a = vb + static_cast<uint32_t>(ia * kNX + ix), b = a + 1u, c = a + static_cast<uint32_t>(kNX), d = c + 1u;
    dst.indices.insert(dst.indices.end(), {a, b, d, a, d, c});
  }
}

template <typename SdfFn>
void emit_onepiece_swimsuit_impl(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale,
    SdfFn&& eval_sdf, bool is_hannah_cut = false) {
  if (sub.pos.size() < 24u || sub.tris.empty()) return;
  const float z_mid = measure_torso_z_mid(sub, h_scale, 0.92f, 1.38f);
  SwimSheetParams sp{};
  if (is_hannah_cut) {
    // Keep triangles straddling the `y_leg = 0.794` pelvic saddle intact for exact Marching-Triangles
    // clipping while excluding medial thigh tubes (`axh >= 0.022`), preserving gentle athletic bust contour.
    sp.y_min_cand = 0.778f;
    sp.cross_leg_y_avg = 0.784f;
    sp.medial_excl_y = 0.818f;
    sp.medial_excl_axh = 0.048f;
    sp.medial_excl_hard_y = 0.782f;
    sp.medial_excl_keep_cleft_axh = 0.022f;
    sp.sternal_bridge_strength = 0.78f;
    sp.dome_bust_passes = 22;
    sp.apex_fair_passes = 4;
    sp.apex_soft_crown_m = 0.00055f;
  }
  SwimClippedMesh m = build_and_clip_swim_sheet(
      sub, h_scale, z_mid, sp,
      [&](const V3& base_p) noexcept { return eval_sdf(base_p, na, z_mid, h_scale); });
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty()) return;

  for (size_t i = 0u; i < nv; ++i) {
    const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
    const float zh = (m.verts[i].base_p.z - z_mid) / h_scale;
    // Lateral flatlock torso side seam (`right_side_body_white_swimsuit_2k.png`).
    if (!m.verts[i].is_boundary && yh > 0.915f && yh < 1.235f && axh > 0.095f && std::fabs(zh) < 0.014f) {
      const float seam_w = std::exp(-std::pow(zh / 0.0052f, 2.0f));
      m.verts[i].pos = m.verts[i].pos + m.verts[i].base_n * (0.00058f * seam_w * h_scale);
      m.verts[i].ao -= 0.070f * seam_w;
    }
    if (is_hannah_cut && !m.verts[i].is_boundary) {
      // 1. Posterior athletic princess/side-panel vertical flatlock seams (`back_body_white_swimsuit_2k.png`).
      if (zh < -0.018f && yh > 0.910f && yh < 1.230f) {
        const float post_s = smoothstep01(-0.018f, -0.036f, zh);
        const float x_princess = 0.110f - 0.018f * std::exp(-std::pow((yh - 1.055f) / 0.078f, 2.0f));
        const float pr_w = std::exp(-std::pow((axh - x_princess) / 0.0038f, 2.0f)) * post_s *
                           smoothstep01(0.910f, 0.935f, yh) * (1.0f - smoothstep01(1.205f, 1.230f, yh));
        if (pr_w > 1e-3f) {
          m.verts[i].pos = m.verts[i].pos + m.verts[i].base_n * (0.00048f * pr_w * h_scale);
          m.verts[i].ao -= 0.062f * pr_w;
        }
      }
      // 2. Lower-back lumbar hollow & mid-back horizontal/chevron Lycra tension folds (`REF Back`).
      if (zh < -0.020f && yh > 0.930f && yh < 1.235f && axh < 0.148f) {
        const float post_w = smoothstep01(-0.020f, -0.048f, zh);
        const float lat_fade = 1.0f - smoothstep01(0.088f, 0.144f, axh);
        const float y_cat = yh - 0.16f * axh * axh - 0.040f * axh;
        const float env_main = std::exp(-std::pow((yh - 1.052f) / 0.070f, 2.0f)) * post_w * lat_fade;
        const float w1 = 0.5f + 0.5f * std::cos((y_cat - 1.054f) * 172.0f);
        const float w2 = 0.5f + 0.5f * std::cos((y_cat - 1.014f) * 268.0f + 0.85f);
        const float ridge_m = 0.64f * std::pow(w1, 1.35f) + 0.36f * std::pow(w2, 1.45f);
        const float env_ray = std::exp(-std::pow((yh - 0.988f) / 0.044f, 2.0f)) *
                              smoothstep01(0.030f, 0.072f, axh) * (1.0f - smoothstep01(0.110f, 0.145f, axh)) * post_w;
        const float w_ray = 0.5f + 0.5f * std::cos((yh * 198.0f - axh * 148.0f) + 0.45f);
        const float ridge_r = std::pow(w_ray, 1.40f);
        // Subtle upper-mid-back horizontal tension crease below the racerback armhole scoop.
        const float env_ub = std::exp(-std::pow((yh - 1.178f) / 0.032f, 2.0f)) * post_w *
                             (1.0f - smoothstep01(0.075f, 0.132f, axh));
        const float w_ub = 0.5f + 0.5f * std::cos((y_cat - 1.178f) * 185.0f);
        const float ridge_ub = std::pow(w_ub, 1.40f);
        const float disp_m = (ridge_m * 0.00108f * env_main + ridge_r * 0.00074f * env_ray +
                              ridge_ub * 0.00058f * env_ub) * h_scale;
        m.verts[i].pos = m.verts[i].pos + m.verts[i].base_n * disp_m;
        m.verts[i].ao -= ((1.0f - ridge_m) * 0.102f * env_main + (1.0f - ridge_r) * 0.068f * env_ray +
                          (1.0f - ridge_ub) * 0.052f * env_ub);
      }
      // 3. Front & lateral taut Lycra tension creases: lateral bust margin, anterior waist hollow &
      //    lower-abdomen / inguinal diagonal folds (`REF Front` & `REF Side`).
      if (zh > -0.015f) {
        const float ant_w = smoothstep01(-0.012f, 0.024f, zh);
        float f_disp = 0.0f;
        float f_ao = 0.0f;
        // 3a. Lateral underbust-to-armpit diagonal tension creases (strictly below lateral breast mound).
        if (yh > 1.125f && yh < 1.225f && axh > 0.092f && axh < 0.158f) {
          const float env_lb = std::exp(-std::pow((yh - 1.178f) / 0.032f, 2.0f)) *
                               smoothstep01(0.092f, 0.122f, axh) * (1.0f - smoothstep01(0.142f, 0.158f, axh)) * ant_w;
          const float w_lb = 0.5f + 0.5f * std::cos((yh * 188.0f + axh * 112.0f) - 0.55f);
          const float r_lb = std::pow(w_lb, 1.45f);
          f_disp += r_lb * 0.00048f * env_lb;
          f_ao += (1.0f - r_lb) * 0.036f * env_lb;
        }
        // 3b. Subtle waist-hollow horizontal/oblique taut Lycra creases.
        if (yh > 0.985f && yh < 1.125f && axh < 0.132f) {
          const float env_wh = std::exp(-std::pow((yh - 1.055f) / 0.046f, 2.0f)) *
                               (1.0f - smoothstep01(0.082f, 0.132f, axh)) * ant_w;
          const float w_wh = 0.5f + 0.5f * std::cos(((yh - 0.10f * axh * axh) * 162.0f) + 0.40f);
          const float r_wh = std::pow(w_wh, 1.40f);
          f_disp += r_wh * 0.00050f * env_wh;
          f_ao += (1.0f - r_wh) * 0.042f * env_wh;
        }
        // 3c. Lower abdomen & high-cut inguinal diagonal tension folds.
        if (yh > 0.805f && yh < 0.955f && axh < 0.128f) {
          const float env_ab = std::exp(-std::pow((yh - 0.875f) / 0.048f, 2.0f)) *
                               (1.0f - smoothstep01(0.072f, 0.128f, axh)) * ant_w;
          const float w_ab = 0.5f + 0.5f * std::cos((yh * 168.0f - axh * 135.0f) + 0.70f);
          const float r_ab = std::pow(w_ab, 1.45f);
          f_disp += r_ab * 0.00054f * env_ab;
          f_ao += (1.0f - r_ab) * 0.046f * env_ab;
        }
        if (f_disp > 1e-7f || f_ao > 1e-5f) {
          m.verts[i].pos = m.verts[i].pos + m.verts[i].base_n * (f_disp * h_scale);
          m.verts[i].ao -= f_ao;
        }
      }
    }
  }
  recompute_mesh_normals(m);
  const uint8_t body_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t trim_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  append_swim_body_shell(dst, m, body_mat);
  if (is_hannah_cut) append_swim_gusset_bridge(dst, m, sub, z_mid, h_scale, body_mat);
  emit_swim_bound_ribbon(dst, m, h_scale, trim_mat, is_hannah_cut ? 0.0090f : 0.0082f, is_hannah_cut ? 0.0058f : 0.0054f, 1.370f);
}

void emit_swim_strap_tube(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, float radius_m,
    uint8_t mat, uint8_t joint_id, float ao_01 = 0.90f, bool cap_ends = false) {
  if (spine.size() >= 2u) emit_tube(dst, spine, radius_m, radius_m, 8, false, mat, joint_id, ao_01, cap_ends);
}

}  // namespace

// ============================================================================================
// Public Entry Points
// ============================================================================================

void emit_hannah_white_swimsuit(ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale) {
  emit_onepiece_swimsuit_impl(dst, sub, na, h_scale, eval_hannah_swimsuit_sdf, true);
}

void emit_sabine_white_swimsuit(ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale) {
  emit_onepiece_swimsuit_impl(dst, sub, na, h_scale, eval_sabine_swimsuit_sdf);
}

void emit_kira_white_bikini(ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv < 24u || sub.tris.empty()) return;
  const float z_mid = measure_torso_z_mid(sub, h_scale, 0.92f, 1.38f);
  const uint8_t body_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t trim_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint8_t hw_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);

  // A. White Triangle Halter Bikini Top
  {
    SwimSheetParams sp{};
    sp.y_min_cand = 1.095f; sp.y_max_cand = 1.365f; sp.max_axh_cand = 0.165f; sp.cross_leg_y_avg = 0.0f;
    sp.medial_excl_axh = 0.0f; sp.base_off = 0.0034f; sp.min_clr = 0.0029f;
    sp.use_sternal_bridge = false; sp.use_micro_ripples = false; sp.lock_crotch_pelvis = false;
    sp.use_bust_dome = true; sp.fair_boundary_xyz = true; sp.taubin_iters = 14; sp.dome_bust_passes = 22;

    SwimClippedMesh top = build_and_clip_swim_sheet(
        sub, h_scale, z_mid, sp,
        [&](const V3& base_p) noexcept { return eval_kira_bikini_top_sdf(base_p, z_mid, h_scale); });
    if (!top.verts.empty() && !top.tris.empty()) {
      for (auto& v : top.verts) {
        const float axh = std::fabs(v.base_p.x) / h_scale, yh = v.base_p.y / h_scale;
        const float dart = std::exp(-std::pow((axh - 0.078f) / 0.007f, 2.0f)) *
                           smoothstep01(1.13f, 1.18f, yh) * (1.0f - smoothstep01(1.28f, 1.33f, yh));
        v.ao -= 0.045f * dart;
      }
      append_swim_body_shell(dst, top, body_mat);
      emit_swim_bound_ribbon(dst, top, h_scale, trim_mat, 0.0048f, 0.0048f, 2.0f);
    }

    // Thin neck halter ties rising from inner cup apex to rear nape knot
    const float nape_y = na.y_base + 0.028f * h_scale, nape_z = na.cz - na.rz - 0.004f * h_scale;
    for (float sx : {1.0f, -1.0f}) {
      const float z_top = z_mid + (sample_substrate_z(sub, h_scale, sx * 0.020f, 1.332f, z_mid, 0.095f, false) + 0.0045f) * h_scale;
      const V3 p0{sx * 0.020f * h_scale, 1.332f * h_scale, z_top};
      const V3 p1{na.cx + sx * (na.rx + 0.0045f * h_scale), 1.472f * h_scale, na.cz + 0.016f * h_scale};
      const V3 p2{na.cx + sx * 0.032f * h_scale, nape_y, nape_z};
      std::vector<V3> spine;
      spine.reserve(14);
      for (int k = 0; k <= 12; ++k) {
        const float u = static_cast<float>(k) / 12.0f, u1 = 1.0f - u;
        V3 pt = p0 * (u1 * u1) + p1 * (2.0f * u1 * u) + p2 * (u * u);
        if (u < 0.45f) {
          const float zf = z_mid + (sample_substrate_z(sub, h_scale, pt.x / h_scale, pt.y / h_scale, z_mid, 0.06f, false) + 0.0048f) * h_scale;
          if (pt.z < zf) pt.z = zf;
        }
        spine.push_back(pt);
      }
      emit_swim_strap_tube(dst, spine, 0.0024f * h_scale, trim_mat, 2u, 0.92f, true);
    }
    emit_box(dst, {na.cx, nape_y, nape_z - 0.002f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.0065f * h_scale, 0.0055f * h_scale, 0.0045f * h_scale}, trim_mat, 3u, 0.88f);

    // Thin horizontal back clasp band + metallic snap-hook clasp
    const float y_band = 1.224f * h_scale;
    std::vector<V3> band;
    constexpr int kSeg = 22;
    band.reserve(kSeg);
    for (int i = 0; i < kSeg; ++i) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
      const float sx = std::cos(a), sz = std::sin(a);
      float max_r = 0.136f * h_scale;
      for (size_t k = 0u; k < snv; ++k) {
        if (is_arm_vert_sub(sub, k, h_scale)) continue;
        const V3& p = sub.pos[k];
        if (std::fabs(p.y - y_band) > 0.026f * h_scale) continue;
        const float rx = p.x - na.cx, rz = p.z - z_mid, r = std::hypot(rx, rz);
        if (r < 0.085f * h_scale || r > 0.195f * h_scale) continue;
        if ((rx * sx + rz * sz) / std::max(1e-5f, r) > 0.94f && r > max_r) max_r = r;
      }
      const float rad = max_r + 0.0042f * h_scale * (sz < 0.0f ? 1.15f : 0.90f);
      band.push_back({na.cx + sx * rad, y_band, z_mid + sz * rad * 0.96f});
    }
    emit_tube(dst, band, 0.0026f * h_scale, 0.0034f * h_scale, 8, true, trim_mat, 2u, 0.92f, false);
    const float z_back = z_mid + sample_substrate_z(sub, h_scale, 0.0f, 1.224f, z_mid, -0.105f, true, 0.024f) * h_scale;
    emit_box(dst, {na.cx, y_band, z_back - 0.0068f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.0062f * h_scale, 0.0058f * h_scale, 0.0024f * h_scale}, hw_mat, 2u, 0.94f);
  }

  // B. White Low-Rise Tie-Side Bikini Bottom
  {
    SwimSheetParams sp{};
    sp.y_min_cand = 0.735f; sp.y_max_cand = 0.990f; sp.max_axh_cand = 0.205f;
    sp.cross_leg_y_avg = 0.760f; sp.medial_excl_y = 0.810f; sp.medial_excl_axh = 0.050f;
    sp.medial_excl_hard_y = 0.755f; sp.base_off = 0.0034f; sp.min_clr = 0.0029f;
    sp.use_sternal_bridge = false; sp.use_micro_ripples = false; sp.lock_crotch_pelvis = true;
    sp.use_bust_dome = false; sp.fair_boundary_xyz = true; sp.taubin_iters = 14;

    SwimClippedMesh bot = build_and_clip_swim_sheet(
        sub, h_scale, z_mid, sp,
        [&](const V3& base_p) noexcept { return eval_kira_bikini_bottom_sdf(base_p, z_mid, h_scale); });
    if (!bot.verts.empty() && !bot.tris.empty()) {
      for (auto& v : bot.verts) {
        const float zh = (v.base_p.z - z_mid) / h_scale, yh = v.base_p.y / h_scale;
        if (yh > 0.910f && yh < 0.945f) {
          const float t = 0.5f + 0.5f * std::sin((0.925f - yh) * 140.0f);
          v.ao -= 0.025f * t * (0.35f + 0.65f * smoothstep01(-0.022f, 0.022f, zh));
        }
      }
      append_swim_body_shell(dst, bot, body_mat);
      emit_swim_bound_ribbon(dst, bot, h_scale, trim_mat, 0.0048f, 0.0048f, 2.0f);
    }

    // Side hip tie-knot bows & twin hanging string tails
    for (float sx : {1.0f, -1.0f}) {
      const float y_tie_h = 0.888f, y_tie = y_tie_h * h_scale;
      float ax_hip = 0.165f * h_scale, z_hip = z_mid;
      for (size_t k = 0u; k < snv; ++k) {
        if (is_arm_vert_sub(sub, k, h_scale)) continue;
        const V3& p = sub.pos[k];
        if (std::fabs(p.y - y_tie) > 0.025f * h_scale || p.x * sx < 0.125f * h_scale) continue;
        if (std::fabs(p.x) > ax_hip) { ax_hip = std::fabs(p.x); z_hip = p.z; }
      }
      const V3 knot_c{sx * (ax_hip + 0.0055f * h_scale), y_tie, z_hip + 0.008f * h_scale};
      emit_box(dst, knot_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0048f * h_scale, 0.0052f * h_scale, 0.0048f * h_scale}, trim_mat, 0u, 0.90f);
      const std::array<float, 2> tail_lens_h = {0.068f, 0.082f}, tail_dz_h = {0.014f, -0.016f};
      for (size_t ti = 0u; ti < 2u; ++ti) {
        std::vector<V3> tail;
        tail.reserve(7);
        for (int k = 0; k <= 6; ++k) {
          const float u = static_cast<float>(k) / 6.0f, yh_k = y_tie_h - tail_lens_h[ti] * u;
          float ax_local = ax_hip / h_scale;
          for (size_t si = 0u; si < snv; ++si) {
            if (is_arm_vert_sub(sub, si, h_scale)) continue;
            const V3& sp_v = sub.pos[si];
            if (std::fabs(sp_v.y - yh_k * h_scale) <= 0.024f * h_scale && sp_v.x * sx >= 0.04f * h_scale &&
                std::fabs(sp_v.z - (z_hip + tail_dz_h[ti] * u * h_scale)) < 0.032f * h_scale) {
              ax_local = std::max(ax_local, std::fabs(sp_v.x) / h_scale);
            }
          }
          const float xh_k = ax_local + (0.0052f + 0.0025f * std::sin(u * 2.3f)) * sx;
          const float zh_k = (z_hip / h_scale) + tail_dz_h[ti] * u * u + (ti == 0u ? 0.006f : -0.004f) * std::sin(u * kPi);
          tail.push_back({xh_k * h_scale, yh_k * h_scale, zh_k * h_scale});
        }
        emit_swim_strap_tube(dst, tail, 0.0020f * h_scale, trim_mat, 0u, 0.91f, true);
      }
    }
  }
}

void emit_lukas_swim_shorts(
    ProceduralBoneMesh& dst, const SkinSubstrate& sub, const NeckAnchor& na, float h_scale, bool navy_variant) {
  (void)na;
  if (sub.pos.size() < 24u || sub.tris.empty()) return;
  const float z_mid = measure_torso_z_mid(sub, h_scale, 0.88f, 1.05f);
  const uint8_t body_mat = navy_variant
                               ? static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers)
                               : static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t trim_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint8_t hw_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);

  SwimSheetParams sp{};
  sp.y_min_cand = 0.650f;
  sp.y_max_cand = 1.045f;
  sp.max_axh_cand = 0.205f;
  sp.cross_leg_y_avg = 0.822f; sp.cross_leg_by_x_sig = true; sp.medial_excl_axh = 0.0f;
  sp.base_off = 0.0054f; sp.min_clr = 0.0046f;
  sp.use_sternal_bridge = false; sp.use_micro_ripples = false; sp.lock_crotch_pelvis = false;
  sp.use_bust_dome = false; sp.fair_boundary_xyz = false; sp.taubin_iters = 10;

  SwimClippedMesh m = build_and_clip_swim_sheet(
      sub, h_scale, z_mid, sp,
      [&](const V3& base_p) noexcept { return eval_lukas_shorts_sdf(base_p, z_mid, h_scale); });
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty()) return;

  for (size_t i = 0u; i < nv; ++i) {
    SwimVert& v = m.verts[i];
    const float yh = v.base_p.y / h_scale, axh = std::fabs(v.base_p.x) / h_scale, zh = (v.base_p.z - z_mid) / h_scale;
    const float ang = std::atan2(v.base_p.x, zh + 0.06f * h_scale);
    float disp = 0.0f;

    if (yh > 0.950f) {
      const float wb_t = smoothstep01(0.950f, 0.972f, yh);
      const float seam_ridge = std::exp(-std::pow((yh - 0.962f) / 0.0055f, 2.0f));
      const float gather = 0.5f + 0.5f * std::sin(ang * 36.0f + yh * 90.0f);
      disp += (0.0014f * wb_t + 0.0009f * gather * wb_t - 0.0008f * seam_ridge) * h_scale;
      v.ao -= 0.055f * seam_ridge + 0.025f * (1.0f - gather) * wb_t;
    }
    if (zh > 0.015f && yh > 0.832f && yh < 0.960f && axh < 0.016f) {
      const float fly_env = smoothstep01(0.832f, 0.848f, yh) * (1.0f - smoothstep01(0.946f, 0.960f, yh));
      const float line = std::exp(-std::pow((axh - 0.0055f) / 0.0028f, 2.0f)) * fly_env;
      disp += 0.00085f * line * h_scale;
      v.ao -= 0.075f * line;
    }
    if (yh > 0.818f && yh < 0.958f && axh > 0.095f) {
      const float pocket_x = 0.132f - 0.048f * smoothstep01(0.818f, 0.954f, yh);
      const float p_line = std::exp(-std::pow((axh - pocket_x) / 0.0036f, 2.0f)) *
                           smoothstep01(0.005f, 0.045f, zh) * smoothstep01(0.818f, 0.835f, yh) *
                           (1.0f - smoothstep01(0.940f, 0.958f, yh));
      disp += 0.00095f * p_line * h_scale;
      v.ao -= 0.065f * p_line;
    }
    if (yh > 0.755f && yh < 0.865f) {
      const float env_d = std::exp(-std::pow((yh - 0.810f) / 0.042f, 2.0f));
      const float wave_d = std::sin(yh * 135.0f + axh * 42.0f + zh * 36.0f);
      disp += (0.5f + 0.5f * wave_d) * 0.00060f * env_d * h_scale;
      v.ao -= clamp01(-wave_d) * 0.032f * env_d;
    }
    if (v.is_boundary) disp += 0.00045f * (1.0f - smoothstep01(0.680f, 0.715f, yh)) * h_scale;
    v.pos = v.pos + v.base_n * disp;
  }
  recompute_mesh_normals(m);
  append_swim_body_shell(dst, m, body_mat);
  emit_swim_bound_ribbon(dst, m, h_scale, trim_mat, 0.0062f, 0.0062f, 2.0f);

  // Twin White Braided Front Drawstring Cords with Eyelets & Molded Aglets
  const float y_eye_h = 0.962f, x_eye_h = 0.0115f;
  for (float sx : {1.0f, -1.0f}) {
    const float xh_e = sx * x_eye_h;
    const float zh_e = sample_substrate_z(sub, h_scale, xh_e, y_eye_h, z_mid, 0.075f, false) + (sp.base_off + 0.0028f);
    const V3 eye_p{xh_e * h_scale, y_eye_h * h_scale, z_mid + zh_e * h_scale};
    emit_cylinder(dst, eye_p + V3{0.0f, 0.0f, -0.0015f * h_scale}, eye_p + V3{0.0f, 0.0f, 0.0026f * h_scale},
                  0.0032f * h_scale, 0.0030f * h_scale, 8, true,
                  navy_variant ? trim_mat : hw_mat, 0u, 0.88f);

    std::vector<V3> cord_spine;
    cord_spine.reserve(10);
    const int kSteps = 9;
    for (int k = 0; k <= kSteps; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kSteps);
      const float xh_k = xh_e * (1.0f + 0.85f * u + 0.25f * std::sin(u * 2.4f));
      const float yh_k = y_eye_h - 0.003f - 0.062f * u;
      const float zh_skin = sample_substrate_z(sub, h_scale, xh_k, yh_k, z_mid, 0.072f, false);
      const float zh_surf = zh_skin + sp.base_off + 0.0042f + 0.0045f * std::sin(u * kPi * 0.85f) +
                            0.0022f * std::sin(u * 4.2f + sx);
      const float lift = (k == 0) ? 0.0030f : 0.0f;
      cord_spine.push_back({xh_k * h_scale, yh_k * h_scale, z_mid + (zh_surf + lift) * h_scale});
    }
    emit_swim_strap_tube(dst, cord_spine, 0.0022f * h_scale, trim_mat, 0u, 0.92f, false);

    const V3 tip_end = cord_spine.back();
    const V3 tip_dir = norm3(cord_spine.back() - cord_spine[cord_spine.size() - 2u]);
    const V3 ag0 = tip_end - tip_dir * 0.002f * h_scale;
    const V3 ag1 = tip_end + tip_dir * 0.0135f * h_scale;
    emit_cylinder(dst, ag0, ag0 + tip_dir * 0.0028f * h_scale,
                  0.0030f * h_scale, 0.0029f * h_scale, 8, true, trim_mat, 0u, 0.90f);
    emit_cylinder(dst, ag0 + tip_dir * 0.0028f * h_scale, ag1,
                  0.0025f * h_scale, 0.0027f * h_scale, 8, true, hw_mat, 0u, 0.94f);
  }
}

}  // namespace bs::anatomy::clothing_detail
