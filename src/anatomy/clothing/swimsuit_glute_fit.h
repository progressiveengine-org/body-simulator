// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Athletic Swimwear Glute Fit, Intergluteal Tension Bridging,
 * Double-Stitched Elastic Binding, Curved Princess Flatlock Seams & Organic
 * Lycra Tension Folds (`HannahWhiteSwimsuit` / `HannahNavySwimsuit`).
 */
#pragma once

#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/swimsuit_fabric_folds.h"

namespace bs::anatomy::clothing_detail {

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
  float ao = 0.955f;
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

inline bool is_arm_vert_sub(const SkinSubstrate& sub, size_t si, float h_scale) noexcept {
  const uint8_t j = sub.jid_a[si];
  if (j >= 8u && j <= 13u) return true;
  if (j >= 14u && j <= 19u) return false;
  const float yh = sub.pos[si].y / h_scale;
  const float axh = std::fabs(sub.pos[si].x) / h_scale;
  return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
}

struct SwimClippedMesh {
  std::vector<SwimVert> verts;
  std::vector<uint32_t> tris;
  std::vector<std::pair<uint32_t, uint32_t>> bnd_edges;
  std::vector<V3> v_nrm;
};

inline void recompute_swim_mesh_normals(SwimClippedMesh& m) {
  const size_t nv = m.verts.size();
  m.v_nrm.assign(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.tris.size(); t += 3u) {
    const uint32_t a = m.tris[t];
    const uint32_t b = m.tris[t + 1u];
    const uint32_t c = m.tris[t + 2u];
    const V3 fn = cross3(m.verts[b].pos - m.verts[a].pos, m.verts[c].pos - m.verts[a].pos);
    m.v_nrm[a] = m.v_nrm[a] + fn;
    m.v_nrm[b] = m.v_nrm[b] + fn;
    m.v_nrm[c] = m.v_nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    m.v_nrm[i] = (len3(m.v_nrm[i]) > 1e-7f) ? norm3(m.v_nrm[i]) : m.verts[i].base_n;
  }
}

/// Sanitizes opposing inward-facing normals inside the bare-skin intergluteal cleft so
/// outward parallel cloth offset never crosses x = 0 or forms a vertical swallowtail slit.
inline V3 sanitize_posterior_cleft_normal(
    const V3& p0, const V3& n0, float z_mid, float h_scale) noexcept {
  const float yh = p0.y / h_scale;
  const float axh = std::fabs(p0.x) / h_scale;
  const float zh = (p0.z - z_mid) / h_scale;
  if (zh >= -0.012f || yh < 0.750f || yh > 1.030f || axh >= 0.075f) return n0;

  const float w_cleft = smoothstep01(-0.012f, -0.042f, zh) *
                        (1.0f - smoothstep01(0.028f, 0.075f, axh)) *
                        smoothstep01(0.750f, 0.780f, yh) *
                        (1.0f - smoothstep01(0.960f, 1.030f, yh));
  if (w_cleft < 1e-4f) return n0;

  V3 nn = n0;
  if (p0.x > 0.0005f * h_scale && nn.x < 0.0f) nn.x *= (1.0f - w_cleft);
  if (p0.x < -0.0005f * h_scale && nn.x > 0.0f) nn.x *= (1.0f - w_cleft);
  // Keep posterior cleft normal facing cleanly backward (-Z) rather than pinching sideways.
  const float min_neg_z = -0.72f * w_cleft;
  if (nn.z > min_neg_z) nn.z = nn.z * (1.0f - 0.65f * w_cleft) + min_neg_z * (0.65f * w_cleft);
  return norm3(nn);
}

/// C-infinity smooth posterior intergluteal fabric-tension bridge (`48x64` blurred grid).
/// Stretched white Lycra bridges tautly cheek-to-cheek across the upper/mid buttocks and
/// dips only into a soft, broad Gaussian contour valley (`3-5 mm`) in the lower central cleft.
struct GlutealCleftBridge {
  static constexpr int kXB = 48;
  static constexpr int kYB = 64;
  static constexpr float kXSpan = 0.21f;
  static constexpr float kYMin = 0.745f;
  static constexpr float kYMax = 1.045f;
  std::vector<float> bridge_z;

  static float x_to_f(float x, float h_scale) noexcept {
    return clampf(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB - 1),
                  0.0f, static_cast<float>(kXB - 1));
  }
  static float y_to_f(float y, float h_scale) noexcept {
    return clampf(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB - 1),
                  0.0f, static_cast<float>(kYB - 1));
  }

  void build(const SkinSubstrate& sub, float z_mid, float h_scale) {
    const size_t n = static_cast<size_t>(kXB * kYB);
    bridge_z.assign(n, 1e5f);
    for (size_t i = 0u; i < sub.pos.size(); ++i) {
      if (is_arm_vert_sub(sub, i, h_scale)) continue;
      const float yh = sub.pos[i].y / h_scale;
      const float xh = sub.pos[i].x / h_scale;
      if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan || sub.pos[i].z > z_mid) continue;
      const size_t ix = static_cast<size_t>(std::lround(x_to_f(sub.pos[i].x, h_scale)));
      const size_t iy = static_cast<size_t>(std::lround(y_to_f(sub.pos[i].y, h_scale)));
      const size_t idx = iy * static_cast<size_t>(kXB) + ix;
      bridge_z[idx] = std::min(bridge_z[idx], sub.pos[i].z);
    }
    // Harmonic neighbor fill for unpopulated grid cells
    for (int pass = 0; pass < 6; ++pass) {
      auto nxt = bridge_z;
      for (int iy = 0; iy < kYB; ++iy) {
        for (int ix = 0; ix < kXB; ++ix) {
          const size_t idx = static_cast<size_t>(iy * kXB + ix);
          if (bridge_z[idx] < 1e4f) continue;
          float s = 0.0f;
          int c = 0;
          if (ix > 0 && bridge_z[idx - 1u] < 1e4f) { s += bridge_z[idx - 1u]; ++c; }
          if (ix + 1 < kXB && bridge_z[idx + 1u] < 1e4f) { s += bridge_z[idx + 1u]; ++c; }
          if (iy > 0 && bridge_z[idx - static_cast<size_t>(kXB)] < 1e4f) {
            s += bridge_z[idx - static_cast<size_t>(kXB)]; ++c;
          }
          if (iy + 1 < kYB && bridge_z[idx + static_cast<size_t>(kXB)] < 1e4f) {
            s += bridge_z[idx + static_cast<size_t>(kXB)]; ++c;
          }
          if (c > 0) nxt[idx] = s / static_cast<float>(c);
        }
      }
      bridge_z.swap(nxt);
    }
    // Span taut fabric across left/right buttock peaks with a gentle lower-cleft Gaussian valley
    for (int iy = 0; iy < kYB; ++iy) {
      const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
      if (yh < 0.770f || yh > 0.990f) continue;
      float z_peak_l = 1e5f;
      float z_peak_r = 1e5f;
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float vz = bridge_z[static_cast<size_t>(iy * kXB + ix)];
        if (vz >= 1e4f) continue;
        if (xh >= 0.042f && xh <= 0.118f) z_peak_l = std::min(z_peak_l, vz);
        if (xh <= -0.042f && xh >= -0.118f) z_peak_r = std::min(z_peak_r, vz);
      }
      float z_span = 1e5f;
      if (z_peak_l < 1e4f && z_peak_r < 1e4f) z_span = 0.5f * (z_peak_l + z_peak_r);
      else if (z_peak_l < 1e4f) z_span = z_peak_l;
      else if (z_peak_r < 1e4f) z_span = z_peak_r;
      if (z_span >= z_mid - 0.022f * h_scale) continue;

      const float y_env = smoothstep01(0.772f, 0.796f, yh) * (1.0f - smoothstep01(0.942f, 0.988f, yh));
      // Upper/mid buttocks: taut cheek-to-cheek stretch (~0.8 mm); lower central valley: smooth ~6.2 mm trough
      const float low_t = 1.0f - smoothstep01(0.790f, 0.880f, yh);
      const float dip_m = (0.0008f + 0.0054f * low_t * low_t) * h_scale;
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float axh = std::fabs(xh);
        if (axh >= 0.105f) continue;
        const float x_env = 1.0f - smoothstep01(0.036f, 0.098f, axh);
        const float g_valley = std::exp(-std::pow(axh / 0.027f, 2.0f));
        const float z_target = z_span + dip_m * g_valley;
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] < 1e4f && bridge_z[idx] > z_target) {
          bridge_z[idx] += (z_target - bridge_z[idx]) * (0.95f * x_env * y_env);
        }
      }
    }
    // 8 passes of 2D Gaussian blur for C-infinity smooth cheek-to-cheek spanning
    for (int gp = 0; gp < 8; ++gp) {
      auto sm = bridge_z;
      for (int iy = 1; iy + 1 < kYB; ++iy) {
        for (int ix = 1; ix + 1 < kXB; ++ix) {
          const size_t idx = static_cast<size_t>(iy * kXB + ix);
          if (bridge_z[idx] >= 1e4f) continue;
          float s = bridge_z[idx] * 4.0f;
          float w = 4.0f;
          for (size_t nb : {idx - 1u, idx + 1u,
                            idx - static_cast<size_t>(kXB),
                            idx + static_cast<size_t>(kXB)}) {
            if (bridge_z[nb] < 1e4f) { s += bridge_z[nb]; w += 1.0f; }
          }
          sm[idx] = s / w;
        }
      }
      bridge_z.swap(sm);
    }
  }

  float sample(float x, float y, float h_scale) const noexcept {
    if (bridge_z.empty()) return 1e5f;
    const float fx = x_to_f(x, h_scale);
    const float fy = y_to_f(y, h_scale);
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kXB - 2);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kYB - 2);
    const float tx = clamp01(fx - static_cast<float>(x0));
    const float ty = clamp01(fy - static_cast<float>(y0));
    const float z00 = bridge_z[static_cast<size_t>(y0 * kXB + x0)];
    const float z10 = bridge_z[static_cast<size_t>(y0 * kXB + x0 + 1)];
    const float z01 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0)];
    const float z11 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0 + 1)];
    if (z00 >= 1e4f || z10 >= 1e4f || z01 >= 1e4f || z11 >= 1e4f) return 1e5f;
    return (z00 * (1.0f - tx) + z10 * tx) * (1.0f - ty) +
           (z01 * (1.0f - tx) + z11 * tx) * ty;
  }
};

/// Evaluates ONE localized non-periodic Lycra tension fold (asymmetric Gaussian crest + subtle
/// underside trough) so real 3D path-traced lighting shades the fold with zero grey zebra striping.
inline void add_localized_lycra_fold(
    float signed_dist_h, float sigma_h, float amp_m, float ao_gain, float env_w,
    float& out_disp_m, float& out_ao_drop) noexcept {
  if (env_w < 1e-4f) return;
  const float u = signed_dist_h / std::max(1e-4f, sigma_h);
  if (std::fabs(u) > 4.2f) return;
  const float crest = std::exp(-0.5f * u * u);
  const float ut = (signed_dist_h + 1.10f * sigma_h) / (0.85f * std::max(1e-4f, sigma_h));
  const float trough = std::exp(-0.5f * ut * ut);
  out_disp_m += (crest - 0.30f * trough) * amp_m * env_w;
  out_ao_drop += trough * ao_gain * env_w;
}

/// Applies Hannah's silky gluteal cleft fairing, localized organic lumbar/hip/bust/groin Lycra
/// tension folds, and natural soft shading (zero horizontal grey lumbar banding, zero vertical slit!).
inline void apply_hannah_swimsuit_glute_fit_and_folds(
    SwimClippedMesh& m, float z_mid, float h_scale, float min_clr_h) {
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty()) return;

  // 1. Targeted 6-pass posterior intergluteal midline fairing (guarantees zero vertical hairline crease!)
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < m.tris.size(); t += 3u) {
    const uint32_t a = m.tris[t];
    const uint32_t b = m.tris[t + 1u];
    const uint32_t c = m.tris[t + 2u];
    adj[a].insert(adj[a].end(), {b, c});
    adj[b].insert(adj[b].end(), {a, c});
    adj[c].insert(adj[c].end(), {a, b});
  }
  const float min_clr = min_clr_h * h_scale;
  for (int pass = 0; pass < 6; ++pass) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = m.verts[i].pos;
      if (m.verts[i].is_boundary || adj[i].empty()) continue;
      const float yh = m.verts[i].base_p.y / h_scale;
      const float axh = std::fabs(m.verts[i].base_p.x) / h_scale;
      const float zh = (m.verts[i].base_p.z - z_mid) / h_scale;
      if (zh >= -0.025f || yh < 0.782f || yh > 0.968f || axh >= 0.062f) continue;
      const float wm = 0.56f * (1.0f - smoothstep01(0.026f, 0.062f, axh)) *
                       smoothstep01(-0.025f, -0.052f, zh) *
                       smoothstep01(0.782f, 0.805f, yh) *
                       (1.0f - smoothstep01(0.930f, 0.968f, yh));
      if (wm < 1e-3f) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + m.verts[nb].pos;
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      V3 p = m.verts[i].pos + (avg - m.verts[i].pos) * wm;
      // Preserve posterior skin clearance so fairing never pulls cloth into bare gluteal skin
      const float proj = dot3(p - m.verts[i].base_p, m.verts[i].base_n);
      if (proj < min_clr) p = p + m.verts[i].base_n * (min_clr - proj);
      nxt[i] = p;
    }
    for (size_t i = 0u; i < nv; ++i) m.verts[i].pos = nxt[i];
  }

  // 2. Authentic localized non-periodic Lycra tension folds & gentle anatomical contour shading
  for (size_t i = 0u; i < nv; ++i) {
    SwimVert& sv = m.verts[i];
    if (sv.is_boundary) continue;
    const float xh = sv.base_p.x / h_scale;
    const float yh = sv.base_p.y / h_scale;
    const float axh = std::fabs(xh);
    const float zh = (sv.base_p.z - z_mid) / h_scale;

    float disp_h = 0.0f;
    float ao_drop = 0.0f;

    // A. Posterior lumbar hollow, hip pull & lower gluteal tension (`back_body_white_swimsuit_2k.png`)
    if (zh < -0.015f) {
      const float post_w = smoothstep01(-0.015f, -0.046f, zh);
      const float lat_back = 1.0f - smoothstep01(0.078f, 0.130f, axh);
      // Slight natural catenary curve + subtle organic L/R asymmetry across small of the back
      const float y_cat = -0.24f * axh * axh;

      // Primary crisp horizontal lumbar tension fold right across small of back (`yh ~ 1.048`)
      add_localized_lycra_fold(
          yh - (1.048f + y_cat + 0.0028f * std::sin(xh * 15.0f)),
          0.0058f, 0.00180f, 0.048f, post_w * lat_back, disp_h, ao_drop);
      // Secondary sharp finer fold slightly below the primary lumbar crease (`yh ~ 1.022`)
      add_localized_lycra_fold(
          yh - (1.022f + y_cat * 1.15f - 0.0024f * xh),
          0.0054f, 0.00132f, 0.040f, post_w * (1.0f - smoothstep01(0.068f, 0.122f, axh)), disp_h, ao_drop);
      // Delicate shorter third fold just above the lumbar hollow (`yh ~ 1.074`)
      add_localized_lycra_fold(
          yh - (1.074f + y_cat * 0.85f + 0.0032f * xh),
          0.0062f, 0.00095f, 0.032f, post_w * std::exp(-std::pow(axh / 0.072f, 2.0f)), disp_h, ao_drop);
      // Subtle mid-upper back horizontal tension crease below the racerback armhole scoop (`yh ~ 1.156`)
      add_localized_lycra_fold(
          yh - (1.156f - 0.15f * axh * axh + 0.0035f * xh),
          0.0070f, 0.00108f, 0.034f, post_w * (1.0f - smoothstep01(0.072f, 0.125f, axh)), disp_h, ao_drop);
      // Curved oblique hip-pull crease sweeping downward-outward toward lateral hip/princess seam
      const float hip_ray_env = post_w * smoothstep01(0.016f, 0.048f, axh) *
                                (1.0f - smoothstep01(0.102f, 0.142f, axh));
      add_localized_lycra_fold(
          yh - (0.986f - 0.32f * axh + 0.0024f * xh),
          0.0066f, 0.00120f, 0.038f, hip_ray_env, disp_h, ao_drop);

      // Gentle diagonal Lycra pull radiating softly upward-inward from outer leg elastic across cheek
      const float gl_pull_env = post_w * smoothstep01(0.048f, 0.080f, axh) *
                                (1.0f - smoothstep01(0.118f, 0.152f, axh)) *
                                smoothstep01(0.818f, 0.842f, yh) * (1.0f - smoothstep01(0.885f, 0.918f, yh));
      add_localized_lycra_fold(
          (yh - 0.862f) + 0.36f * (axh - 0.090f),
          0.0072f, 0.00078f, 0.028f, gl_pull_env, disp_h, ao_drop);

      // Broad, soft sculptural ambient shading inside the lower central intergluteal valley ONLY (zero slit!)
      if (yh > 0.785f && yh < 0.885f && axh < 0.062f) {
        const float val_w = std::exp(-std::pow(axh / 0.025f, 2.0f)) *
                            smoothstep01(0.786f, 0.808f, yh) * (1.0f - smoothstep01(0.836f, 0.882f, yh)) *
                            post_w;
        ao_drop += 0.046f * val_w;
      }
    }

    // B. Anterior & lateral underarm-bust tension creases, ribcage/lower-abdomen Lycra pull & groin folds
    if (zh > -0.028f) {
      const float ant_w = smoothstep01(-0.024f, 0.020f, zh);
      const float lat_w = smoothstep01(0.080f, 0.116f, axh) * (1.0f - smoothstep01(0.145f, 0.168f, axh));

      // Two crisp subtle oblique underarm-to-lateral-ribcage tension folds (`right_side_body_white_swimsuit_2k.png`)
      add_localized_lycra_fold(
          yh - (1.188f - 0.26f * (axh - 0.115f)),
          0.0064f, 0.00130f, 0.042f, ant_w * lat_w, disp_h, ao_drop);
      add_localized_lycra_fold(
          yh - (1.158f - 0.22f * (axh - 0.115f)),
          0.0068f, 0.00102f, 0.036f, ant_w * lat_w, disp_h, ao_drop);

      // Subtle lateral-ribcage to costal-arch elastic tension crease just below the bust contour
      if (yh > 1.095f && yh < 1.175f && axh > 0.022f && axh < 0.145f && zh > 0.005f) {
        const float rib_env = smoothstep01(0.005f, 0.040f, zh) *
                              smoothstep01(0.022f, 0.056f, axh) * (1.0f - smoothstep01(0.115f, 0.145f, axh));
        add_localized_lycra_fold(
            yh - (1.136f - 0.12f * (axh - 0.075f) + 0.0022f * xh),
            0.0074f, 0.00078f, 0.024f, rib_env, disp_h, ao_drop);
      }

      // Soft curved underbust contour shadow (`front_body_swimsuit_2k.png`) for natural bust form
      if (yh > 1.145f && yh < 1.218f && axh > 0.026f && axh < 0.140f && zh > 0.018f) {
        const float y_imf = 1.174f + 0.015f * smoothstep01(0.075f, 0.125f, axh);
        const float imf_w = std::exp(-std::pow((yh - y_imf) / 0.0145f, 2.0f)) *
                            smoothstep01(0.026f, 0.056f, axh) * (1.0f - smoothstep01(0.108f, 0.138f, axh)) *
                            smoothstep01(0.018f, 0.054f, zh);
        ao_drop += 0.036f * imf_w;
      }

      // Subtle natural lower-abdomen / iliac micro-tension creases showing taut stretched Lycra over the belly
      if (yh > 0.875f && yh < 0.995f && axh < 0.142f && zh > 0.010f) {
        const float abd_env = smoothstep01(0.010f, 0.044f, zh) *
                              (1.0f - smoothstep01(0.102f, 0.142f, axh));
        add_localized_lycra_fold(
            yh - (0.946f - 0.14f * axh * axh + 0.0020f * std::sin(xh * 14.0f)),
            0.0078f, 0.00072f, 0.022f, abd_env, disp_h, ao_drop);
        add_localized_lycra_fold(
            yh - (0.904f + 0.18f * axh - 0.0018f * xh),
            0.0074f, 0.00062f, 0.020f, abd_env * smoothstep01(0.012f, 0.040f, axh), disp_h, ao_drop);
      }

      // Delicate oblique groin / inguinal tension creases above the high-cut front leg opening
      if (yh > 0.805f && yh < 0.935f && axh < 0.124f && zh > 0.012f) {
        const float gr_env = smoothstep01(0.012f, 0.042f, zh) *
                             smoothstep01(0.014f, 0.036f, axh) * (1.0f - smoothstep01(0.088f, 0.124f, axh));
        add_localized_lycra_fold(
            yh - (0.836f + 0.56f * axh),
            0.0068f, 0.00095f, 0.034f, gr_env, disp_h, ao_drop);
        add_localized_lycra_fold(
            yh - (0.872f + 0.42f * axh),
            0.0074f, 0.00072f, 0.026f, gr_env, disp_h, ao_drop);
      }
    }

    if (std::fabs(disp_h) > 1e-7f) {
      V3 cand = sv.pos + sv.base_n * (disp_h * h_scale);
      const float proj = dot3(cand - sv.base_p, sv.base_n);
      if (proj < min_clr) cand = cand + sv.base_n * (min_clr - proj);
      sv.pos = cand;
    }
    if (ao_drop > 1e-5f) {
      sv.ao = clampf(sv.ao - std::min(ao_drop, 0.062f), 0.892f, 0.980f);
    }
  }
}

/// Closest point on triangle `(a, b, c)` returning exact barycentric weights `(wa, wb, wc)`.
inline V3 closest_pt_tri_bary(
    const V3& p, const V3& a, const V3& b, const V3& c,
    float& wa, float& wb, float& wc) noexcept {
  const V3 ab = b - a;
  const V3 ac = c - a;
  const V3 ap = p - a;
  const float d1 = dot3(ab, ap);
  const float d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { wa = 1.0f; wb = 0.0f; wc = 0.0f; return a; }

  const V3 bp = p - b;
  const float d3 = dot3(ab, bp);
  const float d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { wa = 0.0f; wb = 1.0f; wc = 0.0f; return b; }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    wa = 1.0f - v; wb = v; wc = 0.0f;
    return a + ab * v;
  }

  const V3 cp = p - c;
  const float d5 = dot3(ab, cp);
  const float d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { wa = 0.0f; wb = 0.0f; wc = 1.0f; return c; }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    wa = 1.0f - w; wb = 0.0f; wc = w;
    return a + ac * w;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    wa = 0.0f; wb = 1.0f - w; wc = w;
    return b + (c - b) * w;
  }

  const float denom = 1.0f / std::max(1e-12f, va + vb + vc);
  wb = vb * denom;
  wc = vc * denom;
  wa = 1.0f - wb - wc;
  return a * wa + b * wb + c * wc;
}

/// Exact spatial-hash closest-point-on-triangle projector over live non-arm `SkinSubstrate` triangles.
/// Guarantees sub-0.05 mm skin-seating accuracy across concave glute troughs and convex ridges alike!
struct SkinTriProjector {
  struct Tri {
    V3 a{}, b{}, c{};
    V3 na{}, nb{}, nc{};
    V3 fn{};
    V3 ctr{};
    float r2 = 0.0f;
  };
  std::vector<Tri> tris;
  std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
  float cell_sz = 0.016f;
  float inv_cell = 62.5f;

  static uint64_t ckey(int ix, int iy, int iz) noexcept {
    return (static_cast<uint64_t>(ix + 32768) << 40u) |
           (static_cast<uint64_t>(iy + 32768) << 20u) |
           static_cast<uint64_t>(iz + 32768);
  }

  void build(const SkinSubstrate& sub, float h_scale, float y_min_h, float y_max_h) {
    tris.clear(); grid.clear();
    cell_sz = 0.016f * h_scale; inv_cell = 1.0f / std::max(1e-4f, cell_sz);
    const size_t snv = sub.pos.size(), snt = sub.tris.size() / 3u;
    tris.reserve(snt / 2u + 64u); grid.reserve(snv / 3u + 64u);
    for (size_t t = 0u; t < snt; ++t) {
      const uint32_t i0 = sub.tris[t * 3u], i1 = sub.tris[t * 3u + 1u], i2 = sub.tris[t * 3u + 2u];
      if (i0 >= snv || i1 >= snv || i2 >= snv) continue;
      if (is_arm_vert_sub(sub, i0, h_scale) && is_arm_vert_sub(sub, i1, h_scale) && is_arm_vert_sub(sub, i2, h_scale)) continue;
      const V3 &a = sub.pos[i0], &b = sub.pos[i1], &c = sub.pos[i2];
      const float yc = (a.y + b.y + c.y) / (3.0f * h_scale);
      if (yc < y_min_h - 0.055f || yc > y_max_h + 0.055f) continue;
      const V3 fn_raw = cross3(b - a, c - a);
      const float fl = len3(fn_raw);
      if (fl < 1e-10f) continue;
      const V3 ctr = (a + b + c) * (1.0f / 3.0f);
      const float r2 = std::max({dot3(a - ctr, a - ctr), dot3(b - ctr, b - ctr), dot3(c - ctr, c - ctr)});
      const uint32_t ti = static_cast<uint32_t>(tris.size());
      tris.push_back({a, b, c, sub.nrm[i0], sub.nrm[i1], sub.nrm[i2], fn_raw * (1.0f / fl), ctr, r2});
      const int x0 = static_cast<int>(std::floor(std::min({a.x, b.x, c.x}) * inv_cell)), x1 = static_cast<int>(std::floor(std::max({a.x, b.x, c.x}) * inv_cell));
      const int y0 = static_cast<int>(std::floor(std::min({a.y, b.y, c.y}) * inv_cell)), y1 = static_cast<int>(std::floor(std::max({a.y, b.y, c.y}) * inv_cell));
      const int z0 = static_cast<int>(std::floor(std::min({a.z, b.z, c.z}) * inv_cell)), z1 = static_cast<int>(std::floor(std::max({a.z, b.z, c.z}) * inv_cell));
      for (int ix = x0; ix <= x1; ++ix) for (int iy = y0; iy <= y1; ++iy) for (int iz = z0; iz <= z1; ++iz) grid[ckey(ix, iy, iz)].push_back(ti);
    }
  }

  bool project(const V3& p, const V3& n_hint, float h_scale, bool sanitize_cleft, float z_mid,
               V3& out_q, V3& out_n, float& out_dn) const noexcept {
    if (tris.empty()) return false;
    const int gx = static_cast<int>(std::floor(p.x * inv_cell)), gy = static_cast<int>(std::floor(p.y * inv_cell)), gz = static_cast<int>(std::floor(p.z * inv_cell));
    const float r_lim = 0.032f * h_scale;
    float best_d2 = r_lim * r_lim, fb_d2 = r_lim * r_lim;
    uint32_t best_ti = 0xFFFFFFFFu, fb_ti = 0xFFFFFFFFu;
    V3 best_q{}, fb_q{};
    float bwa = 1.0f, bwb = 0.0f, bwc = 0.0f, fwa = 1.0f, fwb = 0.0f, fwc = 0.0f;
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
      const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz));
      if (it == grid.end()) continue;
      for (uint32_t ti : it->second) {
        const Tri& tr = tris[ti];
        const V3 dc = p - tr.ctr;
        if (dot3(dc, dc) > 2.15f * (std::max(best_d2, fb_d2) + tr.r2)) continue;
        const float fdot = dot3(tr.fn, n_hint);
        if (fdot < -0.10f) continue;
        float wa = 0.0f, wb = 0.0f, wc = 0.0f;
        const V3 q = closest_pt_tri_bary(p, tr.a, tr.b, tr.c, wa, wb, wc);
        const float d2 = dot3(p - q, p - q);
        if (fdot >= 0.14f) {
          if (d2 < best_d2) { best_d2 = d2; best_ti = ti; best_q = q; bwa = wa; bwb = wb; bwc = wc; }
        } else if (d2 < fb_d2) {
          fb_d2 = d2; fb_ti = ti; fb_q = q; fwa = wa; fwb = wb; fwc = wc;
        }
      }
    }
    const uint32_t use_ti = (best_ti != 0xFFFFFFFFu) ? best_ti : fb_ti;
    if (use_ti == 0xFFFFFFFFu) return false;
    const Tri& tr = tris[use_ti];
    out_q = (best_ti != 0xFFFFFFFFu) ? best_q : fb_q;
    const float wa = (best_ti != 0xFFFFFFFFu) ? bwa : fwa, wb = (best_ti != 0xFFFFFFFFu) ? bwb : fwb, wc = (best_ti != 0xFFFFFFFFu) ? bwc : fwc;
    V3 sn = tr.na * wa + tr.nb * wb + tr.nc * wc;
    sn = (len3(sn) > 1e-6f) ? norm3(sn) : tr.fn;
    if (dot3(sn, tr.fn) < 0.25f) sn = norm3(tr.fn * 0.65f + sn * 0.35f);
    if (sanitize_cleft) sn = sanitize_posterior_cleft_normal(out_q, sn, z_mid, h_scale);
    out_n = sn;
    out_dn = std::min(dot3(p - out_q, sn), dot3(p - out_q, tr.fn));
    return true;
  }

  void enforce_min_clearance(V3& p, const V3& n_hint, float h_scale, float min_h) const noexcept {
    if (tris.empty()) return;
    const int gx = static_cast<int>(std::floor(p.x * inv_cell)), gy = static_cast<int>(std::floor(p.y * inv_cell)), gz = static_cast<int>(std::floor(p.z * inv_cell));
    float best_d2 = (0.012f * h_scale) * (0.012f * h_scale);
    V3 best_q{}, best_fn{0.0f, 0.0f, 1.0f};
    bool found = false;
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
      const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz));
      if (it == grid.end()) continue;
      for (uint32_t ti : it->second) {
        const Tri& tr = tris[ti];
        const V3 dc = p - tr.ctr;
        if (dot3(dc, dc) > 2.15f * (best_d2 + tr.r2) || dot3(tr.fn, n_hint) < -0.45f) continue;
        float wa = 0.0f, wb = 0.0f, wc = 0.0f;
        const V3 q = closest_pt_tri_bary(p, tr.a, tr.b, tr.c, wa, wb, wc);
        const float d2 = dot3(p - q, p - q);
        if (d2 < best_d2) { best_d2 = d2; best_q = q; best_fn = tr.fn; found = true; }
      }
    }
    if (found) {
      const float dn = dot3(p - best_q, best_fn);
      if (dn < min_h) p = p + best_fn * std::min(min_h - dn, 0.0045f * h_scale);
    }
  }

  bool has_opposing_wall(const V3& p, const V3& n_dir, float h_scale) const noexcept {
    if (tris.empty()) return false;
    const int gx = static_cast<int>(std::floor(p.x * inv_cell)), gy = static_cast<int>(std::floor(p.y * inv_cell)), gz = static_cast<int>(std::floor(p.z * inv_cell));
    float best_d2 = (0.031f * h_scale) * (0.031f * h_scale);
    V3 best_q{}, best_fn{};
    bool found = false;
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
      const auto it = grid.find(ckey(gx + dx, gy + dy, gz + dz));
      if (it == grid.end()) continue;
      for (uint32_t ti : it->second) {
        const Tri& tr = tris[ti];
        const V3 dc = p - tr.ctr;
        if (dot3(dc, dc) > 2.20f * (best_d2 + tr.r2) || dot3(n_dir, tr.fn) < 0.075f) continue;
        float wa = 0.0f, wb = 0.0f, wc = 0.0f;
        const V3 q = closest_pt_tri_bary(p, tr.a, tr.b, tr.c, wa, wb, wc);
        const float d2 = dot3(p - q, p - q);
        if (d2 < best_d2) { best_d2 = d2; best_q = q; best_fn = tr.fn; found = true; }
      }
    }
    return found && ((0.0020f * h_scale) - dot3(p - best_q, best_fn) > 0.0035f * h_scale);
  }
};

/// 2-pass tangential curve fairing + curvature-preserving 5-point quadratic Savitzky-Golay polish
/// strictly along boundary loops, projected onto a C-infinity Gaussian MLS skin surface (ZERO Voronoi collapse!).
inline void fair_hannah_boundary_curves_on_skin(
    SwimClippedMesh& m, const SkinSubstrate& sub, const std::vector<std::vector<uint32_t>>& b_adj,
    float z_mid, float h_scale, float y_min_cand, float y_max_cand,
    float leg_bnd_off_lo, float leg_bnd_off_hi, float min_clr,
    bool use_sternal_bridge, bool use_glute_bridge) {
  const size_t nv = m.verts.size();
  const size_t snv = sub.pos.size();
  if (nv < 24u || snv < 24u) return;

  // Build C-infinity Gaussian MLS skin vertex grid (smooth diffeomorphism -> never collapses edges to 0 mm!)
  const float cell_sz = 0.015f * h_scale;
  const float inv_cell = 1.0f / std::max(1e-4f, cell_sz);
  auto ckey = [](int ix, int iy, int iz) noexcept -> uint64_t {
    return (static_cast<uint64_t>(ix + 32768) << 40u) |
           (static_cast<uint64_t>(iy + 32768) << 20u) |
           static_cast<uint64_t>(iz + 32768);
  };
  std::unordered_map<uint64_t, std::vector<uint32_t>> sk_grid;
  sk_grid.reserve(snv / 2u + 64u);
  for (size_t i = 0u; i < snv; ++i) {
    if (is_arm_vert_sub(sub, i, h_scale)) continue;
    const float yh = sub.pos[i].y / h_scale;
    if (yh < y_min_cand - 0.055f || yh > y_max_cand + 0.055f) continue;
    const int ix = static_cast<int>(std::floor(sub.pos[i].x * inv_cell));
    const int iy = static_cast<int>(std::floor(sub.pos[i].y * inv_cell));
    const int iz = static_cast<int>(std::floor(sub.pos[i].z * inv_cell));
    sk_grid[ckey(ix, iy, iz)].push_back(static_cast<uint32_t>(i));
  }
  const float sig = 0.0085f * h_scale;
  const float inv_2sig2 = 1.0f / (2.0f * sig * sig);
  const float r_lim2 = (0.028f * h_scale) * (0.028f * h_scale);

  auto eval_skin_mls = [&](const V3& p, const V3& fb_p, const V3& fb_n, V3& out_q, V3& out_n, float& out_dn) {
    const int gx = static_cast<int>(std::floor(p.x * inv_cell)), gy = static_cast<int>(std::floor(p.y * inv_cell)), gz = static_cast<int>(std::floor(p.z * inv_cell));
    V3 acc_p{}, acc_n{};
    float wsum = 0.0f;
    for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) for (int dz = -2; dz <= 2; ++dz) {
      const auto it = sk_grid.find(ckey(gx + dx, gy + dy, gz + dz));
      if (it == sk_grid.end()) continue;
      for (uint32_t si : it->second) {
        if (dot3(sub.nrm[si], fb_n) < 0.15f) continue;
        const V3 d = p - sub.pos[si];
        const float d2 = dot3(d, d);
        if (d2 > r_lim2) continue;
        const float w = std::exp(-d2 * inv_2sig2);
        acc_p = acc_p + sub.pos[si] * w; acc_n = acc_n + sub.nrm[si] * w; wsum += w;
      }
    }
    if (wsum > 1e-6f && len3(acc_n) > 1e-6f) {
      const V3 m_p = acc_p * (1.0f / wsum);
      V3 m_n = norm3(acc_n);
      if (use_glute_bridge) m_n = sanitize_posterior_cleft_normal(m_p, m_n, z_mid, h_scale);
      out_dn = dot3(p - m_p, m_n); out_q = p - m_n * out_dn; out_n = m_n;
    } else {
      out_q = fb_p; out_n = fb_n; out_dn = dot3(p - fb_p, fb_n);
    }
  };

  auto project_to_skin_mls = [&](const V3& p, SwimVert& sv, bool exact_uniform_off) {
    V3 q_sk = sv.base_p, n_sk = sv.base_n;
    float dn_sk = 0.0f;
    eval_skin_mls(p, sv.base_p, sv.base_n, q_sk, n_sk, dn_sk);
    sv.base_n = n_sk;
    sv.base_p = q_sk;
    const float yh = sv.base_p.y / h_scale;
    const float zh = (sv.base_p.z - z_mid) / h_scale;
    const bool sternal = (use_sternal_bridge && yh > 1.12f && yh < 1.35f && zh > 0.02f);
    const float leg_w = 1.0f - smoothstep01(0.925f, 0.975f, yh);
    const float top_lo = use_glute_bridge ? 0.00315f : 0.00145f;
    const float top_hi = use_glute_bridge ? 0.00332f : std::max(0.00190f, min_clr * 0.65f);
    const float glute_settle_w =
        use_glute_bridge
            ? (std::exp(-std::pow((yh - 0.835f) / 0.055f, 2.0f)) *
               smoothstep01(-0.020f, -0.065f, zh) *
               smoothstep01(0.028f, 0.062f, std::fabs(sv.base_p.x) / h_scale))
            : 0.0f;
    const float glute_pad = 0.00205f * glute_settle_w;
    const float b_lo = ((leg_bnd_off_lo + glute_pad) * leg_w + top_lo * (1.0f - leg_w)) * h_scale;
    const float b_hi = sternal ? (0.0042f * h_scale) : (((leg_bnd_off_hi + glute_pad) * leg_w + top_hi * (1.0f - leg_w)) * h_scale);
    const float dn_clamped = clampf(dn_sk, b_lo, b_hi);
    if (exact_uniform_off && !sternal) {
      const float top_uni = use_glute_bridge ? 0.00323f : 0.00155f;
      const float uni_off = ((0.5f * (leg_bnd_off_lo + leg_bnd_off_hi) + glute_pad) * leg_w + top_uni * (1.0f - leg_w)) * h_scale;
      const float blend_u = 0.65f + 0.35f * leg_w;
      sv.pos = q_sk + n_sk * (dn_clamped * (1.0f - blend_u) + uni_off * blend_u);
    } else {
      sv.pos = q_sk + n_sk * dn_clamped;
    }
  };

  auto get_other_nb = [&](uint32_t node, uint32_t prev) -> int32_t {
    if (b_adj[node].size() != 2u) return -1;
    return (b_adj[node][0] == prev) ? static_cast<int32_t>(b_adj[node][1])
                                    : ((b_adj[node][1] == prev) ? static_cast<int32_t>(b_adj[node][0]) : -1);
  };

  auto eval_arc_quad_center = [&](const V3& pm2, const V3& pm1, const V3& p0, const V3& pp1, const V3& pp2) noexcept -> V3 {
    const float dm1 = std::max(1e-4f * h_scale, len3(p0 - pm1));
    const float dm2 = std::max(1e-4f * h_scale, len3(pm1 - pm2));
    const float dp1 = std::max(1e-4f * h_scale, len3(pp1 - p0));
    const float dp2 = std::max(1e-4f * h_scale, len3(pp2 - pp1));
    const float dmin = std::min({dm1, dm2, dp1, dp2});
    const float dmax = std::max({dm1, dm2, dp1, dp2});
    if (dmin < 0.00050f * h_scale || dmax > 4.0f * dmin) {
      return (pm1 * dp1 + pp1 * dm1) * (1.0f / (dm1 + dp1));
    }
    const float sc = 1.0f / std::max(1e-4f * h_scale, 0.5f * (dm1 + dp1));
    const float s[5] = {-(dm1 + dm2) * sc, -dm1 * sc, 0.0f, dp1 * sc, (dp1 + dp2) * sc};
    const float w[5] = {0.55f, 1.00f, 1.00f, 1.00f, 0.55f};
    const V3 pts[5] = {pm2, pm1, p0, pp1, pp2};
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
    double rx0 = 0.0, rx1 = 0.0, rx2 = 0.0, ry0 = 0.0, ry1 = 0.0, ry2 = 0.0, rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;
    for (int k = 0; k < 5; ++k) {
      const double sk = static_cast<double>(s[k]), sk2 = sk * sk, wk = static_cast<double>(w[k]);
      m0 += wk; m1 += wk * sk; m2 += wk * sk2; m3 += wk * sk2 * sk; m4 += wk * sk2 * sk2;
      rx0 += wk * pts[k].x; rx1 += wk * sk * pts[k].x; rx2 += wk * sk2 * pts[k].x;
      ry0 += wk * pts[k].y; ry1 += wk * sk * pts[k].y; ry2 += wk * sk2 * pts[k].y;
      rz0 += wk * pts[k].z; rz1 += wk * sk * pts[k].z; rz2 += wk * sk2 * pts[k].z;
    }
    const double c00 = m2 * m4 - m3 * m3, c01 = m2 * m3 - m1 * m4, c02 = m1 * m3 - m2 * m2;
    const double det = m0 * c00 + m1 * c01 + m2 * c02;
    if (std::fabs(det) < 1e-10) return (pm1 * dp1 + pp1 * dm1) * (1.0f / (dm1 + dp1));
    const double inv_det = 1.0 / det;
    return {static_cast<float>((rx0 * c00 + rx1 * c01 + rx2 * c02) * inv_det),
            static_cast<float>((ry0 * c00 + ry1 * c01 + ry2 * c02) * inv_det),
            static_cast<float>((rz0 * c00 + rz1 * c01 + rz2 * c02) * inv_det)};
  };

  auto clamp_along_chord = [&](const V3& cand, const V3& pu, const V3& pv) noexcept -> V3 {
    const V3 ch = pv - pu;
    const float cl2 = dot3(ch, ch);
    if (cl2 < 1e-10f) return (pu + pv) * 0.5f;
    const float t = dot3(cand - pu, ch) / cl2;
    return (t >= 0.18f && t <= 0.82f) ? cand : (cand + ch * (clampf(t, 0.18f, 0.82f) - t));
  };

  // Pass 0: gentle kink unfolding & micro-sliver opening along smooth MLS surface
  for (int it = 0; it < (use_glute_bridge ? 6 : 3); ++it) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = m.verts[i].pos;
      if (!m.verts[i].is_boundary || b_adj[i].size() != 2u) continue;
      const V3& p0 = m.verts[i].pos;
      const V3& pu = m.verts[b_adj[i][0]].pos;
      const V3& pv = m.verts[b_adj[i][1]].pos;
      const float d0 = len3(p0 - pu), d1 = len3(pv - p0);
      const V3 e0 = (d0 > 1e-7f) ? ((p0 - pu) * (1.0f / d0)) : V3{0.0f, 0.0f, 0.0f};
      const V3 e1 = (d1 > 1e-7f) ? ((pv - p0) * (1.0f / d1)) : V3{0.0f, 0.0f, 0.0f};
      const bool is_kink = (dot3(e0, e1) < 0.35f);
      const bool is_sliver = (std::min(d0, d1) < 0.00085f * h_scale);
      if (!is_kink && !is_sliver) continue;
      const V3 delta = ((pu + pv) * 0.5f - p0) * (is_kink ? 0.45f : 0.34f);
      nxt[i] = p0 + (delta - m.verts[i].base_n * dot3(delta, m.verts[i].base_n));
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (m.verts[i].is_boundary && b_adj[i].size() == 2u) project_to_skin_mls(nxt[i], m.verts[i], use_glute_bridge);
    }
  }

  // Pass 1: tangential arc-length chord fairing + monotonic midpoint spacing equalization
  for (int it = 0; it < (use_glute_bridge ? 6 : 4); ++it) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = m.verts[i].pos;
      if (!m.verts[i].is_boundary || b_adj[i].size() < 2u) continue;
      V3 tgt{};
      if (b_adj[i].size() == 2u) {
        const V3 p0 = m.verts[b_adj[i][0]].pos, p1 = m.verts[b_adj[i][1]].pos;
        const float d0 = std::max(1e-4f * h_scale, len3(m.verts[i].pos - p0));
        const float d1 = std::max(1e-4f * h_scale, len3(p1 - m.verts[i].pos));
        const float eq_w1 = (std::min(d0, d1) < 0.0012f * h_scale) ? 0.44f : 0.22f;
        tgt = ((p0 * d1 + p1 * d0) * (1.0f / (d0 + d1))) * (1.0f - eq_w1) + ((p0 + p1) * 0.5f) * eq_w1;
      } else {
        for (uint32_t nb : b_adj[i]) tgt = tgt + m.verts[nb].pos;
        tgt = tgt * (1.0f / static_cast<float>(b_adj[i].size()));
      }
      const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
      const float saddle_guard = (yh < 0.830f) ? smoothstep01(0.018f, 0.036f, axh) : 1.0f;
      if (saddle_guard < 1e-3f) continue;
      const V3 delta = tgt - m.verts[i].pos;
      nxt[i] = m.verts[i].pos + (delta - m.verts[i].base_n * dot3(delta, m.verts[i].base_n)) * (0.52f * saddle_guard);
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (m.verts[i].is_boundary && b_adj[i].size() >= 2u) project_to_skin_mls(nxt[i], m.verts[i], use_glute_bridge);
    }
  }

  // Pass 2: curvature-preserving 5-point Savitzky-Golay tangential fairing + monotonic chord guard
  for (int it = 0; it < (use_glute_bridge ? 8 : 4); ++it) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = m.verts[i].pos;
      if (!m.verts[i].is_boundary || b_adj[i].size() != 2u) continue;
      const uint32_t u = b_adj[i][0], v = b_adj[i][1];
      const int32_t uu = get_other_nb(u, static_cast<uint32_t>(i)), vv = get_other_nb(v, static_cast<uint32_t>(i));
      const V3 &p0 = m.verts[i].pos, &pu = m.verts[u].pos, &pv = m.verts[v].pos;
      V3 tgt = (uu >= 0 && vv >= 0)
                   ? eval_arc_quad_center(m.verts[static_cast<size_t>(uu)].pos, pu, p0, pv, m.verts[static_cast<size_t>(vv)].pos)
                   : ((pu * std::max(1e-4f * h_scale, len3(pv - p0)) + pv * std::max(1e-4f * h_scale, len3(p0 - pu))) *
                      (1.0f / (std::max(1e-4f * h_scale, len3(pv - p0)) + std::max(1e-4f * h_scale, len3(p0 - pu)))));
      const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
      const float saddle_guard = (yh < 0.830f) ? smoothstep01(0.018f, 0.036f, axh) : 1.0f;
      if (saddle_guard < 1e-3f) continue;
      const float eq_w = (std::min(len3(p0 - pu), len3(pv - p0)) < 0.0012f * h_scale) ? 0.30f : ((yh < 0.96f && axh > 0.032f) ? 0.14f : 0.08f);
      const V3 delta = (tgt * (1.0f - eq_w) + ((pu + pv) * 0.5f) * eq_w - p0) * (0.58f * saddle_guard);
      nxt[i] = clamp_along_chord(p0 + (delta - m.verts[i].base_n * dot3(delta, m.verts[i].base_n)), pu, pv);
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (m.verts[i].is_boundary && b_adj[i].size() == 2u) project_to_skin_mls(nxt[i], m.verts[i], use_glute_bridge);
    }
  }

  // Pass 3 (Hannah leg-opening polish): 8 iterations of 3D Savitzky-Golay curve fairing on smooth MLS skin
  if (use_glute_bridge) {
    for (int it = 0; it < 8; ++it) {
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        nxt[i] = m.verts[i].pos;
        if (!m.verts[i].is_boundary || b_adj[i].size() != 2u) continue;
        const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
        const float leg_w = (1.0f - smoothstep01(0.920f, 0.965f, yh)) * smoothstep01(0.018f, 0.032f, axh);
        if (leg_w < 1e-3f) continue;
        const uint32_t u = b_adj[i][0], v = b_adj[i][1];
        const int32_t uu = get_other_nb(u, static_cast<uint32_t>(i)), vv = get_other_nb(v, static_cast<uint32_t>(i));
        if (uu < 0 || vv < 0) continue;
        const V3 q3 = eval_arc_quad_center(m.verts[static_cast<size_t>(uu)].pos, m.verts[u].pos,
                                           m.verts[i].pos, m.verts[v].pos, m.verts[static_cast<size_t>(vv)].pos);
        V3 cand = clamp_along_chord(m.verts[i].pos + (q3 - m.verts[i].pos) * (0.62f * leg_w), m.verts[u].pos, m.verts[v].pos);
        V3 q_sk = m.verts[i].base_p, n_sk = m.verts[i].base_n;
        float dn_sk = 0.0f;
        eval_skin_mls(cand, m.verts[i].base_p, m.verts[i].base_n, q_sk, n_sk, dn_sk);
        const float min_safe = (leg_bnd_off_lo * 0.98f) * h_scale, max_safe = (leg_bnd_off_hi * 1.12f) * h_scale;
        if (dn_sk < min_safe) cand = q_sk + n_sk * min_safe;
        else if (dn_sk > max_safe) cand = q_sk + n_sk * max_safe;
        nxt[i] = cand;
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (m.verts[i].is_boundary && b_adj[i].size() == 2u) m.verts[i].pos = nxt[i];
      }
    }
  }
}

/// Emits Hannah's flush-seated 7-station rolled double-stitched white elastic binding seal along all
/// openings (`s=0..4` rolled lip, `s=5..6` unwelded flat overlap skirt on shell -> keeps main shell
/// open for deep-split guard while anchoring upper cuffs & bridging leg openings to princess seams!).
inline void emit_hannah_elastic_binding(
    ProceduralBoneMesh& dst, const SwimClippedMesh& m, const SkinSubstrate& sub,
    uint32_t shell_vb, float z_mid, float h_scale, uint8_t trim_mat,
    float band_w_m = 0.0086f, float strap_w_m = 0.0056f, float strap_yh_thresh = 1.372f,
    std::vector<uint32_t>* out_skirt_vid = nullptr) {
  const size_t nv = m.verts.size();
  if (nv < 24u || m.bnd_edges.empty()) return;

  SkinTriProjector sk_proj{};
  sk_proj.build(sub, h_scale, 0.74f, 1.52f);

  std::vector<std::vector<uint32_t>> ba(nv);
  for (const auto& [u, v] : m.bnd_edges) {
    ba[u].push_back(v);
    ba[v].push_back(u);
  }

  // Use exact shell boundary positions at `s=4` so the rolled cuff connects watertightly to `m`!
  std::vector<V3> b_pos(nv);
  for (size_t i = 0u; i < nv; ++i) b_pos[i] = m.verts[i].pos;

  // Smooth boundary spine normal (18 passes) & length-weighted inward tangent (40 passes)
  std::vector<V3> b_nrm(nv);
  for (size_t i = 0u; i < nv; ++i) {
    b_nrm[i] = m.verts[i].is_boundary
                   ? norm3(m.verts[i].base_n * 0.88f + m.v_nrm[i] * 0.12f)
                   : m.v_nrm[i];
  }
  for (int it = 0; it < 18; ++it) {
    auto nn = b_nrm;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u) continue;
      V3 acc = b_nrm[i] * 2.0f;
      for (uint32_t nb : ba[i]) acc = acc + b_nrm[nb];
      nn[i] = norm3(acc);
    }
    b_nrm.swap(nn);
  }

  std::vector<V3> b_in_dir(nv, {0.0f, 0.0f, 0.0f});
  for (const auto& [u, v] : m.bnd_edges) {
    const V3 e = b_pos[v] - b_pos[u];
    if (len3(e) < 1e-5f * h_scale) continue;
    const V3 ind = cross3(norm3(b_nrm[u] + b_nrm[v]), e);
    b_in_dir[u] = b_in_dir[u] + ind;
    b_in_dir[v] = b_in_dir[v] + ind;
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const V3 ind = b_in_dir[i] - b_nrm[i] * dot3(b_in_dir[i], b_nrm[i]);
    b_in_dir[i] = (len3(ind) > 1e-7f) ? norm3(ind) : V3{0.0f, 0.0f, 0.0f};
  }
  for (int it = 0; it < 40; ++it) {
    auto nxt = b_in_dir;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u || len3(b_in_dir[i]) < 0.5f) continue;
      V3 acc = b_in_dir[i] * 2.0f;
      for (uint32_t nb : ba[i]) {
        if (len3(b_in_dir[nb]) > 0.5f) acc = acc + b_in_dir[nb];
      }
      acc = acc - b_nrm[i] * dot3(acc, b_nrm[i]);
      if (len3(acc) > 1e-6f) nxt[i] = norm3(acc);
    }
    b_in_dir.swap(nxt);
  }

  // Precompute & smooth per-boundary-vertex exact skin contact `(sk_q, sk_n, sk_ind, sk_hbnd)` along
  // boundary loops so adjacent vertices share a C1-smooth local frame (ZERO skin-triangle crease flips!).
  std::vector<V3> sk_q(nv), sk_n(nv), sk_ind(nv);
  std::vector<float> sk_hbnd(nv, 0.00322f * h_scale);
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    V3 q = m.verts[i].base_p, n = b_nrm[i];
    float dn = 0.00322f * h_scale;
    if (!sk_proj.project(b_pos[i], b_nrm[i], h_scale, true, z_mid, q, n, dn)) {
      q = m.verts[i].base_p;
      n = b_nrm[i];
      dn = dot3(b_pos[i] - q, n);
    }
    sk_q[i] = q;
    sk_n[i] = n;
    const float hbnd_hi = ((m.verts[i].base_p.y / h_scale) > 1.02f) ? 0.00395f : 0.00620f;
    sk_hbnd[i] = clampf(dn, 0.00285f * h_scale, hbnd_hi * h_scale);
  }
  for (int it = 0; it < 8; ++it) {
    auto nn = sk_n;
    auto nh = sk_hbnd;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u) continue;
      V3 acc = sk_n[i] * 2.0f;
      float ah = sk_hbnd[i] * 2.0f;
      for (uint32_t nb : ba[i]) { acc = acc + sk_n[nb]; ah += sk_hbnd[nb]; }
      nn[i] = norm3(acc);
      nh[i] = ah / static_cast<float>(ba[i].size() + 2u);
    }
    sk_n.swap(nn);
    sk_hbnd.swap(nh);
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const V3 io = b_in_dir[i] - sk_n[i] * dot3(b_in_dir[i], sk_n[i]);
    sk_ind[i] = (len3(io) > 1e-6f) ? norm3(io) : b_in_dir[i];
  }

  // Strictly 2-manifold 7-station unwelded flush-tucked rolled hem (`s=0..4` roll, `s=5` crest, `s=6` flat skirt):
  //   - Shingled 2-piece arch (`s=3..6` outer `+sk_n` crest + `s=0..2` flush `-sk_n` skin-tuck) is strictly
  //     monotonic per piece -> ZERO 180-deg folds in deep splits (`HERO15`), ZERO corner flips, ZERO black slit!
  constexpr int kRoll = 6, kCuff = 7;
  constexpr float kDeg2Rad = 0.0174532925f;
  constexpr float kAngFront[kRoll - 1] = {-78.4f, -40.8f, -2.9f, 34.8f, 72.4f};
  constexpr float kLenFront[kRoll - 1] = {3.147f / 3.08f, 1.513f / 3.08f, 0.290f / 3.08f, 0.607f / 3.08f, 1.696f / 3.08f};
  constexpr float kAngSafe[kRoll - 1]  = {78.0f, 80.0f, 82.0f, 84.0f, 87.0f};
  constexpr float kLenSafe[kRoll - 1]  = {0.45f / 3.08f, 0.45f / 3.08f, 0.45f / 3.08f, 0.45f / 3.08f, 0.55f / 3.08f};
  constexpr float kCuffAo[kCuff]       = {0.968f, 0.974f, 0.982f, 0.986f, 0.988f, 0.982f, 0.974f};

  // Mark shared shell-boundary ring (`s=5`) as `trim_mat` and paint crisp tonal double-coverstitch AO 5..8.5 mm inward.
  std::vector<V3> bnd_pts_list;
  bnd_pts_list.reserve(nv / 6u);
  for (size_t i = 0u; i < nv; ++i) {
    if (m.verts[i].is_boundary && len3(b_in_dir[i]) >= 0.5f) {
      // keep shell boundary ring as body_mat for deep-fold split guard!
      bnd_pts_list.push_back(b_pos[i]);
    }
  }
  const float cs_center = 0.0064f * h_scale, cs_sigma = 0.0020f * h_scale;
  const float cs_max_r2 = (0.0110f * h_scale) * (0.0110f * h_scale);
  for (size_t i = 0u; i < nv; ++i) {
    if (m.verts[i].is_boundary) continue;
    const V3& vp = m.verts[i].pos;
    float best_d2 = cs_max_r2;
    for (const V3& bp : bnd_pts_list) {
      if (std::fabs(bp.y - vp.y) > 0.0110f * h_scale) continue;
      const V3 d = vp - bp;
      const float d2 = dot3(d, d);
      if (d2 < best_d2) best_d2 = d2;
    }
    if (best_d2 < cs_max_r2) {
      const float stitch_w = std::exp(-std::pow((std::sqrt(best_d2) - cs_center) / cs_sigma, 2.0f));
      if (stitch_w > 0.08f) {
        const uint32_t gv = shell_vb + static_cast<uint32_t>(i);
        const float new_ao = std::min(static_cast<float>(dst.vertex_ao[gv]) / 255.0f, 1.0f - 0.068f * stitch_w);
        dst.vertex_ao[gv] = static_cast<uint8_t>(std::clamp(std::lround(new_ao * 255.0f), 120L, 252L));
      }
    }
  }

  std::vector<float> dh_v(nv, 0.00308f * h_scale), sc_out(nv, 1.0f), sc_in(nv, 1.0f), danger(nv, 0.0f);
  std::vector<uint8_t> has_cuff(nv, 0u);
  const float h_tuck = 0.00016f * h_scale;
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary || len3(b_in_dir[i]) < 0.5f) continue;
    has_cuff[i] = 1u;
    const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
    const float zh = (m.verts[i].base_p.z - z_mid) / h_scale;
    const float gusset_t = (yh < 0.835f) ? (1.0f - smoothstep01(0.012f, 0.036f, axh)) : 0.0f;
    const float glute_settle_w =
        std::exp(-std::pow((yh - 0.835f) / 0.055f, 2.0f)) *
        smoothstep01(-0.020f, -0.065f, zh) * smoothstep01(0.028f, 0.062f, axh);
    const float strap_t = smoothstep01(1.30f, 1.38f, yh);
    const float h_tuck_i = h_tuck + (0.00085f * glute_settle_w + 0.00012f * strap_t) * h_scale;
    const float dh_max = (yh > 1.02f) ? 0.00395f : 0.00540f;
    V3 q_loc = sk_q[i], n_loc = sk_n[i];
    float dn_loc = sk_hbnd[i];
    if (sk_proj.project(b_pos[i], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc)) {
      dh_v[i] = clampf(dn_loc - h_tuck_i, 0.00210f * h_scale, dh_max * h_scale);
    } else {
      dh_v[i] = clampf(sk_hbnd[i] - h_tuck_i, 0.00210f * h_scale, dh_max * h_scale);
    }
    sc_out[i] = 1.0f - 0.22f * gusset_t;
    // Hidden concave pockets on upper loops only (axilla pit & anterior neck hollow);
    // lower leg openings use a decoupled 2-piece flush-tuck shell immune to subgluteal wall hits!
    const float axilla_w = smoothstep01(0.104f, 0.122f, axh) *
                           smoothstep01(1.170f, 1.200f, yh) * (1.0f - smoothstep01(1.236f, 1.268f, yh));
    const float collar_w = (1.0f - smoothstep01(0.068f, 0.098f, axh)) *
                           smoothstep01(0.004f, 0.026f, zh) * smoothstep01(1.318f, 1.372f, yh);
    if (yh > 1.02f) danger[i] = std::max({danger[i], axilla_w, collar_w});
  }
  for (int sp = 0; sp < 6; ++sp) {
    auto nxt = dh_v;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float s_dh = dh_v[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { s_dh += dh_v[nb]; wsum += 1.0f; } }
      nxt[i] = s_dh / wsum;
    }
    dh_v.swap(nxt);
  }
  for (const auto& [u, v] : m.bnd_edges) {
    if (!has_cuff[u] || !has_cuff[v]) continue;
    const V3 e = b_pos[v] - b_pos[u];
    const float el = len3(e);
    if (el < 1e-5f * h_scale) continue;
    const float conv_out = -dot3(sk_ind[u] - sk_ind[v], e * (1.0f / el));
    if (conv_out > 1e-4f) {
      const float safe_s = clampf((0.40f * el / conv_out) / std::max(1e-5f, 0.78f * 0.5f * (dh_v[u] + dh_v[v])), 0.36f, 1.0f);
      sc_out[u] = std::min(sc_out[u], safe_s); sc_out[v] = std::min(sc_out[v], safe_s);
    } else if (conv_out < -1e-4f) {
      const float safe_i = clampf((0.40f * el / (-conv_out)) / (0.0024f * h_scale), 0.35f, 1.0f);
      sc_in[u] = std::min(sc_in[u], safe_i); sc_in[v] = std::min(sc_in[v], safe_i);
    }
  }
  for (int it = 0; it < 4; ++it) {
    auto nso = sc_out;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float so = sc_out[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { so += sc_out[nb]; wsum += 1.0f; } }
      nso[i] = std::min(sc_out[i], so / wsum);
    }
    sc_out.swap(nso);
  }

  // Exact closest-triangle 31 mm opposing-wall danger detection on upper loops only
  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i] || danger[i] >= 0.99f || (m.verts[i].base_p.y / h_scale) <= 1.02f) continue;
    const V3 n_sp = sk_n[i], b_out = sk_ind[i] * -1.0f;
    const float dh = dh_v[i];
    const V3 p0 = b_pos[i] + b_out * (-0.15f * dh * sc_out[i]) + n_sp * (-dh);
    const V3 p1 = b_pos[i] + b_out * (0.47f * dh * sc_out[i]) + n_sp * (-0.81f * dh);
    if (sk_proj.has_opposing_wall(p0, norm3(n_sp * -0.90f + b_out * 0.44f), h_scale) ||
        sk_proj.has_opposing_wall(p1, norm3(n_sp * -0.78f + b_out * 0.63f), h_scale)) {
      danger[i] = 1.0f;
    }
  }
  for (int dp = 0; dp < 2; ++dp) {
    auto nd = danger;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i]) continue;
      for (uint32_t nb : ba[i]) if (has_cuff[nb]) nd[i] = std::max(nd[i], danger[nb]);
    }
    danger.swap(nd);
  }
  for (int sp = 0; sp < 8; ++sp) {
    auto nd = danger;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float acc = danger[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { acc += danger[nb]; wsum += 1.0f; } }
      nd[i] = acc / wsum;
    }
    danger.swap(nd);
  }
  (void)band_w_m; (void)strap_w_m; (void)strap_yh_thresh;

  std::vector<std::array<V3, kCuff>> cuff_p(nv);
  std::vector<float> target_h0_v(nv, h_tuck);
  const bool youthful_lip = is_youthful_swimsuit_profile(sub, z_mid, h_scale);
  auto rebuild_cuff_v = [&](size_t i) {
    const V3 n_sp = sk_n[i], b_out = sk_ind[i] * -1.0f;
    const float dh = dh_v[i], tw = 1.0f - clamp01(danger[i]);
    const float yh_t = m.verts[i].base_p.y / h_scale, axh_t = std::fabs(m.verts[i].base_p.x) / h_scale;
    const float zh_t = (m.verts[i].base_p.z - z_mid) / h_scale;
    const bool is_upper = yh_t > 1.02f;
    float ox[kRoll]{}, oy[kRoll]{}, pox[kRoll]{}, poy[kRoll]{};
    ox[kRoll - 1] = pox[kRoll - 1] = 0.0f;
    oy[kRoll - 1] = poy[kRoll - 1] = dh;
    const float a4 = 66.0f * kDeg2Rad, l4 = (0.90f / 3.08f) * dh;
    const float a3 = 32.0f * kDeg2Rad, l3 = (1.05f / 3.08f) * dh;
    pox[4] = l4 * std::sin(a4); poy[4] = dh - l4 * std::cos(a4);
    pox[3] = pox[4] + l3 * std::sin(a3); poy[3] = poy[4] - l3 * std::cos(a3);
    // Shingle `s=2` strictly inside & high under `s=5->s=4` (ZERO horizontal gap, ZERO strap pop, ZERO 180-deg fold!)
    pox[2] = pox[4] * 0.25f;
    poy[2] = dh - (0.05f / 3.08f) * dh;
    const float a1 = -46.0f * kDeg2Rad, a0 = -66.0f * kDeg2Rad;
    const float l1 = (poy[2] * 0.62f) / std::cos(a1), l0 = (poy[2] * 0.38f) / std::cos(a0);
    pox[1] = pox[2] + l1 * std::sin(a1); poy[1] = poy[2] - l1 * std::cos(a1);
    pox[0] = pox[1] + l0 * std::sin(a0); poy[0] = 0.0f;
    float fox[kRoll]{}, foy[kRoll]{};
    fox[kRoll - 1] = 0.0f; foy[kRoll - 1] = dh;
    const float* base_a = is_upper ? kAngSafe : kAngFront;
    const float* base_l = is_upper ? kLenSafe : kLenFront;
    for (int k = kRoll - 2; k >= 0; --k) {
      const float a = base_a[k] * kDeg2Rad, l = base_l[k] * dh;
      fox[k] = fox[k + 1] + l * std::sin(a);
      foy[k] = foy[k + 1] - l * std::cos(a);
    }
    const float sh_t = is_upper ? smoothstep01(0.16f, 0.88f, tw) : (1.0f - smoothstep01(-0.018f, 0.004f, zh_t));
    for (int s = 0; s < kRoll - 1; ++s) {
      ox[s] = fox[s] * (1.0f - sh_t) + pox[s] * sh_t;
      oy[s] = foy[s] * (1.0f - sh_t) + poy[s] * sh_t;
    }
    const float gs_w = std::exp(-std::pow((yh_t - 0.835f) / 0.055f, 2.0f)) *
                       smoothstep01(-0.020f, -0.065f, zh_t) * smoothstep01(0.028f, 0.062f, axh_t);
    target_h0_v[i] = h_tuck + (0.00085f * gs_w + 0.00012f * smoothstep01(1.30f, 1.38f, yh_t)) * h_scale +
                     std::max(0.0f, std::min(oy[0], oy[1]));
    const float lip_crest = swim_binding_cuff_lip_lift(dh, danger[i], h_scale, youthful_lip);
    for (int s = 0; s < kRoll - 1; ++s) {
      const float lip_s = (s == 4) ? lip_crest : ((s == 3) ? (lip_crest * 0.45f) : 0.0f);
      cuff_p[i][static_cast<size_t>(s)] =
          b_pos[i] + b_out * (ox[s] * sc_out[i]) + n_sp * (oy[s] - dh + lip_s);
    }
    const float in_w = (yh_t > 1.30f ? 0.0018f : 0.0024f) * h_scale * sc_in[i];
    cuff_p[i][kRoll - 1] = b_pos[i] + n_sp * (0.00010f * h_scale);
    cuff_p[i][kCuff - 1] = b_pos[i] + sk_ind[i] * in_w + n_sp * ((0.00010f + 0.00008f * sc_in[i]) * h_scale);
  };
  for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) rebuild_cuff_v(i);

  for (int pass = 0; pass < 4; ++pass) {
    bool any_fix = false;
    for (const auto& [u, v] : m.bnd_edges) {
      if (!has_cuff[u] || !has_cuff[v]) continue;
      const V3 e = b_pos[v] - b_pos[u];
      const float el = len3(e);
      if (el < 1e-5f * h_scale) continue;
      const V3 t_hat = e * (1.0f / el);
      bool bad_out = false, bad_in = false;
      for (int s = 0; s < kRoll - 1; ++s) {
        if (dot3(cuff_p[v][static_cast<size_t>(s)] - cuff_p[u][static_cast<size_t>(s)], t_hat) < 0.15f * el) bad_out = true;
      }
      if (dot3(cuff_p[v][kCuff - 1] - cuff_p[u][kCuff - 1], t_hat) < 0.15f * el) bad_in = true;
      if (bad_out || bad_in) {
        if (bad_out) { sc_out[u] *= 0.65f; sc_out[v] *= 0.65f; }
        if (bad_in)  { sc_in[u] *= 0.65f; sc_in[v] *= 0.65f; }
        rebuild_cuff_v(u); rebuild_cuff_v(v); any_fix = true;
      }
    }
    if (!any_fix) break;
  }

  // Adjust `dh_v` smoothly to live skin triangle height under `s=0` and REBUILD all 5 rings coherently so
  // `s=0` seats flush at +0.14 mm WITHOUT ever bending segment `0->1` above 37.5 deg dihedral!
  std::vector<float> dh_adj(nv, 0.0f);
  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i]) continue;
    const float tw = 1.0f - clamp01(danger[i]);
    if (tw < 0.25f) continue;
    V3 q_loc = sk_q[i], n_loc = sk_n[i];
    float dn_loc = target_h0_v[i], dn_loc1 = target_h0_v[i];
    const bool ok0 = sk_proj.project(cuff_p[i][0], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc);
    const bool ok1 = sk_proj.project(cuff_p[i][1], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc1);
    if (ok0 || ok1) {
      const float dn_min = (ok0 && ok1) ? std::min(dn_loc, dn_loc1) : (ok0 ? dn_loc : dn_loc1);
      dh_adj[i] = clampf(target_h0_v[i] - dn_min, -0.00050f * h_scale, 0.0016f * h_scale);
    }
  }
  for (int it = 0; it < 4; ++it) {
    auto nxt = dh_adj;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float acc = dh_adj[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { acc += dh_adj[nb]; wsum += 1.0f; } }
      nxt[i] = std::max(dh_adj[i] * 0.85f, acc / wsum);
    }
    dh_adj.swap(nxt);
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i]) continue;
    const float dh_hi2 = ((m.verts[i].base_p.y / h_scale) > 1.02f) ? 0.00400f : 0.00550f;
    dh_v[i] = clampf(dh_v[i] - dh_adj[i], 0.00180f * h_scale, dh_hi2 * h_scale);
    rebuild_cuff_v(i);
    const V3 prev0 = cuff_p[i][0], prev1 = cuff_p[i][1];
    sk_proj.enforce_min_clearance(cuff_p[i][0], sk_n[i], h_scale, h_tuck);
    sk_proj.enforce_min_clearance(cuff_p[i][1], sk_n[i], h_scale, h_tuck);
    const V3 push0 = cuff_p[i][0] - prev0, push1 = cuff_p[i][1] - prev1;
    if (dot3(push0, push0) > 1e-12f || dot3(push1, push1) > 1e-12f) {
      const V3 push_m = (dot3(push1, push1) > dot3(push0, push0)) ? push1 : push0;
      cuff_p[i][2] = cuff_p[i][2] + push_m * 0.35f;
    }
  }

  std::vector<std::array<uint32_t, kCuff>> strip_v(nv);
  std::vector<uint8_t> strip_ready(nv, 0u);
  const uint32_t trim_v_begin = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t trim_i_begin = dst.indices.size();

  auto push_trim_v = [&](const SwimVert& sv, const V3& pp, const V3& sn, float ao_v, uint8_t mat_id) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(dst.positions.size() / 3u);
    dst.positions.insert(dst.positions.end(), {pp.x, pp.y, pp.z});
    dst.normals.insert(dst.normals.end(), {sn.x, sn.y, sn.z});
    dst.vertex_material.push_back(mat_id);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_v * 255.0f), 96L, 252L)));
    dst.vertex_joint_id.push_back(sv.jid_a);
    dst.vertex_joint_id_b.push_back(sv.jid_b);
    dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
    return idx;
  };

  auto ensure_strip = [&](uint32_t vi) -> const std::array<uint32_t, kCuff>& {
    if (strip_ready[vi]) return strip_v[vi];
    strip_ready[vi] = 1u;
    const SwimVert& sv = m.verts[vi];
    for (int s = 0; s < kCuff; ++s) {
      strip_v[vi][static_cast<size_t>(s)] = push_trim_v(sv, cuff_p[vi][static_cast<size_t>(s)], sk_n[vi], kCuffAo[s], trim_mat);
    }
    return strip_v[vi];
  };

  for (const auto& [u, v] : m.bnd_edges) {
    if (!has_cuff[u] || !has_cuff[v]) continue;
    const V3 e_uv = b_pos[v] - b_pos[u];
    const float el_uv = len3(e_uv);
    if (el_uv < 1e-7f * h_scale) continue;
    const auto& su = ensure_strip(u);
    const auto& sv = ensure_strip(v);
    const bool is_upper_e = (0.5f * (m.verts[u].base_p.y + m.verts[v].base_p.y) / h_scale) > 1.02f;
    const float zh_e = (0.5f * (m.verts[u].base_p.z + m.verts[v].base_p.z) - z_mid) / h_scale;
    const float tw_e_max = std::max(1.0f - clamp01(danger[u]), 1.0f - clamp01(danger[v]));
    const bool decouple_s2 = is_upper_e ? (tw_e_max > 0.12f) : (zh_e < 0.006f);
    for (int s = 0; s < kCuff - 1; ++s) {
      if (decouple_s2 && s == 2) continue;
      const uint32_t u0 = su[static_cast<size_t>(s)], u1 = su[static_cast<size_t>(s + 1)];
      const uint32_t v0 = sv[static_cast<size_t>(s)], v1 = sv[static_cast<size_t>(s + 1)];
      const V3 pu0{dst.positions[u0 * 3u], dst.positions[u0 * 3u + 1u], dst.positions[u0 * 3u + 2u]};
      const V3 pv0{dst.positions[v0 * 3u], dst.positions[v0 * 3u + 1u], dst.positions[v0 * 3u + 2u]};
      const V3 pv1{dst.positions[v1 * 3u], dst.positions[v1 * 3u + 1u], dst.positions[v1 * 3u + 2u]};
      const V3 pu1{dst.positions[u1 * 3u], dst.positions[u1 * 3u + 1u], dst.positions[u1 * 3u + 2u]};
      if (len3(cross3(pv0 - pu0, pv1 - pu0)) > 1e-11f) dst.indices.insert(dst.indices.end(), {u0, v0, v1});
      if (len3(cross3(pv1 - pu0, pu1 - pu0)) > 1e-11f) dst.indices.insert(dst.indices.end(), {u0, v1, u1});
    }
  }
  if (out_skirt_vid) {
    out_skirt_vid->assign(nv, 0xFFFFFFFFu);
    for (size_t i = 0u; i < nv; ++i) if (strip_ready[i]) (*out_skirt_vid)[i] = strip_v[i][kCuff - 1];
  }

  // Recompute strictly smooth area-weighted outward normals across the unwelded rolled cuff (`>= trim_v_begin`).
  const uint32_t cuff_v_end = static_cast<uint32_t>(dst.positions.size() / 3u);
  if (cuff_v_end > trim_v_begin) {
    std::vector<V3> n_acc(cuff_v_end - trim_v_begin, {0.0f, 0.0f, 0.0f});
    for (size_t ti = trim_i_begin; ti + 2u < dst.indices.size(); ti += 3u) {
      const uint32_t a = dst.indices[ti], b = dst.indices[ti + 1u], c = dst.indices[ti + 2u];
      const V3 pa{dst.positions[a * 3u], dst.positions[a * 3u + 1u], dst.positions[a * 3u + 2u]};
      const V3 pb{dst.positions[b * 3u], dst.positions[b * 3u + 1u], dst.positions[b * 3u + 2u]};
      const V3 pc{dst.positions[c * 3u], dst.positions[c * 3u + 1u], dst.positions[c * 3u + 2u]};
      const V3 fn = cross3(pb - pa, pc - pa);
      if (len3(fn) < 1e-11f) continue;
      for (uint32_t vi_t : {a, b, c}) {
        if (vi_t >= trim_v_begin && vi_t < cuff_v_end) n_acc[vi_t - trim_v_begin] = n_acc[vi_t - trim_v_begin] + fn;
      }
    }
    for (uint32_t vi_t = trim_v_begin; vi_t < cuff_v_end; ++vi_t) {
      if (len3(n_acc[vi_t - trim_v_begin]) > 1e-10f) {
        const V3 nn = norm3(n_acc[vi_t - trim_v_begin]);
        dst.normals[vi_t * 3u] = nn.x; dst.normals[vi_t * 3u + 1u] = nn.y; dst.normals[vi_t * 3u + 2u] = nn.z;
      }
    }
  }
}

/// Emits Hannah's two subtle tonal white-on-white 3D curved vertical side-panel princess flatlock seams
/// running smoothly from the bottom of the racerback armholes through the natural waist
/// down into the leg-opening elastic binding skirt (`back_body` & `right_side` 1:1!).
inline void emit_hannah_princess_seams(
    ProceduralBoneMesh& dst, const SwimClippedMesh& m,
    float z_mid, float h_scale, uint8_t trim_mat,
    const std::vector<uint32_t>* leg_skirt_vid = nullptr) {
  const size_t nv = m.verts.size();
  const size_t nt = m.tris.size() / 3u;
  if (nv < 24u || nt < 24u) return;

  constexpr int kStations = 44;
  constexpr int kSec = 5;
  // Strictly convex 4.4 mm white-on-white flatlock welt (zero concave XPBD AO crush -> clean 0.964..0.968 tonal albedo!)
  constexpr float kUFrac[kSec] = {-1.00f, -0.52f, 0.00f, 0.52f, 1.00f};
  constexpr float kOutM[kSec]  = {0.00018f, 0.00050f, 0.00074f, 0.00050f, 0.00018f};
  constexpr float kAoS[kSec]   = {0.968f, 0.920f, 0.985f, 0.920f, 0.968f};
  const float half_w = 0.0022f * h_scale;

  auto snap_to_shell = [&](const V3& target, float side_sgn, V3& out_p, V3& out_n,
                           uint8_t& ja, uint8_t& jb, float& jw) -> bool {
    float best_d2 = 1e9f;
    bool found = false;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.tris[t * 3u];
      const uint32_t i1 = m.tris[t * 3u + 1u];
      const uint32_t i2 = m.tris[t * 3u + 2u];
      const V3& a = m.verts[i0].pos;
      const V3& b = m.verts[i1].pos;
      const V3& c = m.verts[i2].pos;
      const V3 ctr = (a + b + c) * (1.0f / 3.0f);
      if (ctr.x * side_sgn < 0.055f * h_scale) continue;
      if (std::fabs(ctr.y - target.y) > 0.030f * h_scale) continue;
      float wa = 0.0f, wb = 0.0f, wc = 0.0f;
      const V3 q = closest_pt_tri_bary(target, a, b, c, wa, wb, wc);
      const V3 d = q - target;
      const float d2 = dot3(d, d);
      if (d2 < best_d2) {
        best_d2 = d2;
        out_p = q;
        out_n = norm3(m.v_nrm[i0] * wa + m.v_nrm[i1] * wb + m.v_nrm[i2] * wc);
        const uint32_t dom = (wa >= wb && wa >= wc) ? i0 : ((wb >= wc) ? i1 : i2);
        ja = m.verts[dom].jid_a;
        jb = m.verts[dom].jid_b;
        jw = m.verts[dom].jw_a;
        found = true;
      }
    }
    return found && best_d2 < (0.025f * h_scale) * (0.025f * h_scale);
  };

  for (float sx : {1.0f, -1.0f}) {
    std::vector<V3> spine(kStations);
    std::vector<V3> snrm(kStations);
    std::vector<uint8_t> sja(kStations, 2u);
    std::vector<uint8_t> sjb(kStations, 2u);
    std::vector<float> sjw(kStations, 1.0f);
    std::vector<uint8_t> valid(kStations, 0u);

    // 1. Sample initial curved lateral-posterior princess seam stations on `m`
    for (int k = 0; k < kStations; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kStations - 1);
      const float yh = 0.882f + u * (1.206f - 0.882f);
      // Azimuth angle behind dead-lateral side: 25 deg at armhole -> 42 deg at waist -> 26 deg at hip
      // (clearly visible curving down both flanks in `back_body` AND down the rear flank in `right_side`!)
      const float waist_b = std::exp(-std::pow((yh - 1.055f) / 0.088f, 2.0f));
      const float th_tgt = 0.44f + 0.30f * waist_b + 0.02f * (1.0f - u);

      V3 acc_p{};
      V3 acc_n{};
      float acc_w = 0.0f;
      for (size_t i = 0u; i < nv; ++i) {
        const V3& vp = m.verts[i].pos;
        if (vp.x * sx < 0.065f * h_scale) continue;
        const float dy = vp.y / h_scale - yh;
        if (std::fabs(dy) > 0.016f) continue;
        const float th = std::atan2(-(vp.z - z_mid), vp.x * sx);
        const float dt = th - th_tgt;
        if (std::fabs(dt) > 0.22f) continue;
        const float w = std::exp(-(dy * dy) / (0.007f * 0.007f) - (dt * dt) / (0.085f * 0.085f));
        acc_p = acc_p + vp * w;
        acc_n = acc_n + m.v_nrm[i] * w;
        acc_w += w;
      }
      if (acc_w > 1e-4f) {
        const V3 init_p = acc_p * (1.0f / acc_w);
        if (snap_to_shell(init_p, sx, spine[static_cast<size_t>(k)], snrm[static_cast<size_t>(k)],
                          sja[static_cast<size_t>(k)], sjb[static_cast<size_t>(k)],
                          sjw[static_cast<size_t>(k)])) {
          valid[static_cast<size_t>(k)] = 1u;
        }
      }
    }
    int v_cnt = 0;
    for (uint8_t fl : valid) v_cnt += fl;
    if (v_cnt < 16) continue;

    // Compact to valid contiguous stations
    std::vector<V3> pts, nrms;
    std::vector<uint8_t> jas, jbs;
    std::vector<float> jws;
    pts.reserve(kStations); nrms.reserve(kStations);
    jas.reserve(kStations); jbs.reserve(kStations); jws.reserve(kStations);
    for (int k = 0; k < kStations; ++k) {
      if (!valid[static_cast<size_t>(k)]) continue;
      pts.push_back(spine[static_cast<size_t>(k)]); nrms.push_back(snrm[static_cast<size_t>(k)]);
      jas.push_back(sja[static_cast<size_t>(k)]); jbs.push_back(sjb[static_cast<size_t>(k)]); jws.push_back(sjw[static_cast<size_t>(k)]);
    }
    const size_t ns = pts.size();
    if (ns < 16u) continue;
    for (int sp = 0; sp < 5; ++sp) {
      auto nxt = pts;
      for (size_t k = 1u; k + 1u < ns; ++k) nxt[k] = pts[k] * 0.50f + (pts[k - 1u] + pts[k + 1u]) * 0.25f;
      for (size_t k = 1u; k + 1u < ns; ++k) {
        V3 qp{}, qn{}; uint8_t ja = jas[k], jb = jbs[k]; float jw = jws[k];
        if (snap_to_shell(nxt[k], sx, qp, qn, ja, jb, jw)) {
          pts[k] = qp; nrms[k] = qn; jas[k] = ja; jbs[k] = jb; jws[k] = jw;
        }
      }
    }

    // Stitch bottom of princess seam cleanly into the leg-opening binding skirt (`s=6`) so each
    // leg-opening + princess-seam assembly forms one continuous sewn trim component (`shell = 1`).
    uint32_t a_leg = 0xFFFFFFFFu, b_leg = 0xFFFFFFFFu;
    if (leg_skirt_vid && leg_skirt_vid->size() == nv) {
      float best_d2 = (0.032f * h_scale) * (0.032f * h_scale);
      for (const auto& [u, v] : m.bnd_edges) {
        const uint32_t su6 = (*leg_skirt_vid)[u], sv6 = (*leg_skirt_vid)[v];
        if (su6 == 0xFFFFFFFFu || sv6 == 0xFFFFFFFFu) continue;
        if (m.verts[u].base_p.y / h_scale > 0.96f || m.verts[u].base_p.x * sx < 0.08f * h_scale) continue;
        const V3 pu{dst.positions[su6 * 3u], dst.positions[su6 * 3u + 1u], dst.positions[su6 * 3u + 2u]};
        const V3 pv{dst.positions[sv6 * 3u], dst.positions[sv6 * 3u + 1u], dst.positions[sv6 * 3u + 2u]};
        if (len3(pv - pu) < 0.0008f * h_scale) continue;
        const V3 mid = (pu + pv) * 0.5f;
        const float d2 = dot3(mid - pts[0], mid - pts[0]);
        if (d2 < best_d2) { best_d2 = d2; a_leg = su6; b_leg = sv6; }
      }
      if (a_leg != 0xFFFFFFFFu) {
        const V3 pa{dst.positions[a_leg * 3u], dst.positions[a_leg * 3u + 1u], dst.positions[a_leg * 3u + 2u]};
        const V3 pb{dst.positions[b_leg * 3u], dst.positions[b_leg * 3u + 1u], dst.positions[b_leg * 3u + 2u]};
        const V3 mid = (pa + pb) * 0.5f, up_dir = norm3(pts.back() - pts.front());
        size_t start_k = 0u;
        while (start_k + 16u < pts.size() && dot3(pts[start_k] - mid, up_dir) < 0.0075f * h_scale) ++start_k;
        if (start_k > 0u) {
          pts.erase(pts.begin(), pts.begin() + static_cast<ptrdiff_t>(start_k));
          nrms.erase(nrms.begin(), nrms.begin() + static_cast<ptrdiff_t>(start_k));
          jas.erase(jas.begin(), jas.begin() + static_cast<ptrdiff_t>(start_k));
          jbs.erase(jbs.begin(), jbs.begin() + static_cast<ptrdiff_t>(start_k));
          jws.erase(jws.begin(), jws.begin() + static_cast<ptrdiff_t>(start_k));
        }
      }
    }
    const size_t ns_emit = pts.size();
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t k = 0u; k < ns_emit; ++k) {
      const V3 t_raw = (k == 0u) ? (pts[1u] - pts[0u])
                                 : ((k + 1u == ns_emit) ? (pts[ns_emit - 1u] - pts[ns_emit - 2u])
                                                        : (pts[k + 1u] - pts[k - 1u]));
      const V3 n = nrms[k];
      const V3 t_tan = norm3(t_raw - n * dot3(t_raw, n));
      const V3 b_lat = norm3(cross3(n, t_tan));
      const float uk = static_cast<float>(k) / static_cast<float>(ns_emit - 1u);
      const float end_fade = smoothstep01(0.0f, 0.08f, uk) * (1.0f - smoothstep01(0.92f, 1.0f, uk));
      const float relief_s = 0.25f + 0.75f * end_fade;

      for (int s = 0; s < kSec; ++s) {
        const V3 pp = pts[k] + b_lat * (half_w * kUFrac[s]) + n * (kOutM[s] * relief_s * h_scale);
        V3 sn = n;
        if (s == 0) sn = norm3(n * 0.97f + b_lat * (-0.24f));
        else if (s == 1) sn = norm3(n * 0.96f + b_lat * (-0.28f));
        else if (s == 3) sn = norm3(n * 0.96f + b_lat * 0.28f);
        else if (s == 4) sn = norm3(n * 0.97f + b_lat * 0.24f);
        const float ao_v = 0.968f + (kAoS[s] - 0.968f) * end_fade;
        dst.positions.insert(dst.positions.end(), {pp.x, pp.y, pp.z});
        dst.normals.insert(dst.normals.end(), {sn.x, sn.y, sn.z});
        dst.vertex_material.push_back(trim_mat);
        dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_v * 255.0f), 96L, 252L)));
        dst.vertex_joint_id.push_back(jas[k]); dst.vertex_joint_id_b.push_back(jbs[k]); dst.vertex_joint_w_a.push_back(clamp01(jws[k]));
      }
    }
    for (size_t k = 0u; k + 1u < ns_emit; ++k) {
      const uint32_t r0 = vb + static_cast<uint32_t>(k * static_cast<size_t>(kSec)), r1 = r0 + static_cast<uint32_t>(kSec);
      for (int s = 0; s < kSec - 1; ++s) {
        const uint32_t a = r0 + static_cast<uint32_t>(s), b = a + 1u, c = r1 + static_cast<uint32_t>(s), d = c + 1u;
        dst.indices.insert(dst.indices.end(), {a, c, d, a, d, b});
      }
    }
    if (a_leg != 0xFFFFFFFFu && b_leg != 0xFFFFFFFFu) {
      const V3 pa{dst.positions[a_leg * 3u], dst.positions[a_leg * 3u + 1u], dst.positions[a_leg * 3u + 2u]};
      const V3 pb{dst.positions[b_leg * 3u], dst.positions[b_leg * 3u + 1u], dst.positions[b_leg * 3u + 2u]};
      const V3 p2{dst.positions[(vb + 2u) * 3u], dst.positions[(vb + 2u) * 3u + 1u], dst.positions[(vb + 2u) * 3u + 2u]};
      if (dot3(cross3(p2 - pa, pb - pa), nrms[0]) < 0.0f) std::swap(a_leg, b_leg);
      dst.indices.insert(dst.indices.end(), {
          a_leg, vb + 1u, vb + 2u, a_leg, vb + 2u, b_leg, b_leg, vb + 2u, vb + 3u});
    }
  }
}

}  // namespace bs::anatomy::clothing_detail
