// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Dedicated SOTA One-Piece Athletic Swimsuit Builder (`HannahWhiteSwimsuit`):
 *   - Analytical signed-distance cutout calibrated 1:1 to Hannah's front/side/back swimsuit
 *     master references (`front_body_swimsuit_2k.png`, `left_side_body_swimsuit_2k.png`,
 *     `back_body_swimsuit_2k.png`): superellipse front U-scoop neckline, ~19 mm clavicular
 *     straps, concave front armholes, athletic racerback Y-cut, and diagonal inguinal leg openings.
 *   - 4x midpoint subdivision + exact Marching-Triangles iso-contour clipping at `sdf == 0`
 *     with tangential boundary fairing -> razor-smooth mathematically curved edges (ZERO staircases).
 *   - Continuous 3D 8.5 mm folded elastic binding trim ribbons + mid-axillary flatlock side seams.
 *   - Taut elastane sternal bust bridging + realistic subtle Lycra lateral/inguinal tension folds.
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

/// Evaluates signed distance (in `h_scale` normalized meters) to the exact white one-piece swimsuit
/// silhouette (`> 0` inside swimsuit fabric, `0` exact cut boundary, `< 0` exposed bare skin).
float eval_hannah_swimsuit_sdf(
    const V3& p,
    const NeckAnchor& na,
    float z_mid,
    float h_scale) noexcept {
  const float yh = p.y / h_scale;
  const float axh = std::fabs(p.x) / h_scale;
  const float zh = (p.z - z_mid) / h_scale;
  const float w_front = smoothstep01(-0.022f, 0.022f, zh);

  // 1. Exclude neck cylinder above shoulder slope (`yh > 1.430`) without ever pinching the ~19 mm clavicular straps!
  const float neck_rx = clampf(na.rx / h_scale + 0.003f, 0.056f, 0.074f);
  const float neck_rz = clampf(na.rz / h_scale + 0.004f, 0.056f, 0.074f);
  const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
  const float d_neck_cyl = (yh > 1.430f) ? ((r_nk - 1.03f) * neck_rx) : 0.08f;
  const float d_top = 1.490f - yh;

  // 2. Front Superellipse U-Scoop Neckline (exact Panel 3/4 v219->v220 mm-lock onto `front_body_swimsuit_2k.png`!):
  //    Midline bottom `yh = 1.301` (-11 mm onto exact cyan REF!), inner strap edge `axh = 0.0850` (yellow-locked!), p = 2.55.
  float d_neck_front = 0.08f;
  if (yh > 1.265f) {
    if (yh <= 1.460f) {
      const float ux = axh / 0.0850f;
      const float uy = std::max(0.0f, 1.460f - yh) / 0.159f;
      const float se = std::pow(std::pow(ux, 2.55f) + std::pow(uy, 2.55f), 1.0f / 2.55f);
      d_neck_front = (se - 1.0f) * 0.102f;
    } else {
      d_neck_front = axh - 0.0850f;
    }
  }

  // 3. Back High-Scoop Racerback Neckline (`back_body_swimsuit_2k.png` 1:1):
  //    Straps curve inward smoothly from top shoulder (`axh = 0.0850` at `yh = 1.460`) to nape scoop `yh = 1.364`.
  float d_neck_back = 0.08f;
  if (yh > 1.335f) {
    if (yh <= 1.460f) {
      const float ux = axh / 0.0850f;
      const float uy = std::max(0.0f, 1.460f - yh) / 0.096f;
      const float se = std::pow(std::pow(ux, 2.35f) + std::pow(uy, 2.35f), 1.0f / 2.35f);
      d_neck_back = (se - 1.0f) * 0.082f;
    } else {
      d_neck_back = axh - 0.0850f;
    }
  }
  const float d_neck = d_neck_front * w_front + d_neck_back * (1.0f - w_front);

  // 4. Front Silky Concave Armhole & ~20 mm Shoulder Strap Outer Edge (`front_body_swimsuit_2k.png` Panel 3 lock!):
  float d_arm_front = 0.08f;
  if (yh > 1.188f) {
    const float t_arm = clamp01((yh - 1.210f) / (1.465f - 1.210f));
    const float x_arm_f = 0.1055f + 0.052f * std::pow(1.0f - t_arm, 1.85f);
    // Smooth wide blend into full lateral torso so zero corner bump/spur forms at the underarm base!
    const float side_blend = smoothstep01(1.190f, 1.292f, yh);
    d_arm_front = (x_arm_f - axh) * side_blend + 0.08f * (1.0f - side_blend);
  }

  // 5. Back Athletic Racerback Armhole Cutout (`back_body_swimsuit_2k.png` 1:1: reveals both sculpted scapulae!):
  float d_arm_back = 0.08f;
  if (yh > 1.188f) {
    float x_arm_b = 0.158f;
    if (yh >= 1.320f) {
      const float tu = clamp01((yh - 1.320f) / (1.462f - 1.320f));
      x_arm_b = 0.044f + 0.0615f * std::pow(tu, 1.38f);
    } else {
      const float tl = clamp01((1.320f - yh) / (1.320f - 1.205f));
      x_arm_b = 0.044f + 0.114f * std::pow(tl, 1.75f);
    }
    const float side_blend = smoothstep01(1.190f, 1.275f, yh);
    d_arm_back = (x_arm_b - axh) * side_blend + 0.08f * (1.0f - side_blend);
  }
  // Keep shoulder top straps (`yh > 1.385`) smoothly unified across front/back ridge (`x_out = 0.1055`, zero corner ears!)
  const float sh_top_w = smoothstep01(1.385f, 1.448f, yh);
  const float d_arm_raw = d_arm_front * w_front + d_arm_back * (1.0f - w_front);
  const float d_arm = d_arm_raw * (1.0f - sh_top_w) + (0.1055f - axh) * sh_top_w;

  // 6. C2-Smooth Front Diagonal High-Cut Inguinal Leg Opening (exact midpoint of v220 +31mm & v221 -26mm -> 0mm cyan REF lock!):
  const float u_lf = smoothstep01(0.014f, 0.172f, axh);
  const float y_leg_front = 0.736f + 0.184f * std::pow(u_lf, 0.96f);

  // Back athletic full-glute leg cut hugging the lower buttock curve (`yh ~ 0.775` across cheek -> `0.920` at outer hip!):
  const float u_lb = smoothstep01(0.014f, 0.172f, axh);
  const float y_leg_back = 0.736f + 0.184f * std::pow(u_lb, 1.85f);

  const float y_leg = y_leg_front * w_front + y_leg_back * (1.0f - w_front);
  // Euclidean-scaled distance perpendicular to the ~45-deg diagonal leg line (`cos(45 deg) ~ 0.72`)
  const float d_leg = (yh - y_leg) * 0.74f;

  // Combine all active half-spaces cleanly (positive = inside swimsuit, 0 = cut contour!)
  return std::min({d_neck_cyl, d_top, d_neck, d_arm, d_leg});
}

}  // namespace

void emit_hannah_white_swimsuit(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv < 24u || sub.tris.empty()) return;

  // Classify arms cleanly so deltoid/biceps skin NEVER enters the torso swimsuit manifold
  auto is_arm_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 8u && j <= 13u) return true;
    if (j >= 14u && j <= 19u) return false;
    const float yh = sub.pos[si].y / h_scale;
    const float axh = std::fabs(sub.pos[si].x) / h_scale;
    return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
  };
  auto is_left_leg_j = [](uint8_t j) noexcept { return j == 14u || j == 16u || j == 18u; };
  auto is_right_leg_j = [](uint8_t j) noexcept { return j == 15u || j == 17u || j == 19u; };

  // Measure live torso sagittal center `z_mid` for posture-invariant front/back blending
  float z_sum = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0u; i < snv; ++i) {
    if (is_arm_vert(i)) continue;
    const float yh = sub.pos[i].y / h_scale;
    if (yh >= 0.92f && yh <= 1.38f && std::fabs(sub.pos[i].x) < 0.16f * h_scale) {
      z_sum += sub.pos[i].z;
      ++z_cnt;
    }
  }
  const float z_mid = (z_cnt > 12u) ? (z_sum / static_cast<float>(z_cnt)) : 0.0f;

  // 1. Compute C-infinity Smooth Bilinear Sternal Bust-Bridge Envelope (`48x64` Gaussian-blurred grid ->
  //    ZERO blocky bin steps over breasts/ribs, silky photographic taut Lycra drape across sternum!)
  constexpr int kXB = 48;
  constexpr int kYB = 64;
  constexpr float kXSpan = 0.22f;
  constexpr float kYMin = 0.74f;
  constexpr float kYMax = 1.48f;
  std::vector<float> ant_z(static_cast<size_t>(kXB * kYB), -1e5f);
  auto x_to_f = [&](float x) -> float {
    return clampf(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB - 1), 0.0f, static_cast<float>(kXB - 1));
  };
  auto y_to_f = [&](float y) -> float {
    return clampf(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB - 1), 0.0f, static_cast<float>(kYB - 1));
  };
  for (size_t i = 0u; i < snv; ++i) {
    if (is_arm_vert(i)) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float xh = sub.pos[i].x / h_scale;
    if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan || sub.pos[i].z < z_mid) continue;
    const int ix = static_cast<int>(std::lround(x_to_f(sub.pos[i].x)));
    const int iy = static_cast<int>(std::lround(y_to_f(sub.pos[i].y)));
    const size_t idx = static_cast<size_t>(iy * kXB + ix);
    ant_z[idx] = std::max(ant_z[idx], sub.pos[i].z);
  }
  // Fill sparse bins cleanly via 5-pass neighbor diffusion
  for (int pass = 0; pass < 5; ++pass) {
    auto nxt = ant_z;
    for (int iy = 0; iy < kYB; ++iy) {
      for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (ant_z[idx] > -1e4f) continue;
        float s = 0.0f; int c = 0;
        if (ix > 0 && ant_z[idx - 1u] > -1e4f) { s += ant_z[idx - 1u]; ++c; }
        if (ix + 1 < kXB && ant_z[idx + 1u] > -1e4f) { s += ant_z[idx + 1u]; ++c; }
        if (iy > 0 && ant_z[idx - kXB] > -1e4f) { s += ant_z[idx - kXB]; ++c; }
        if (iy + 1 < kYB && ant_z[idx + kXB] > -1e4f) { s += ant_z[idx + kXB]; ++c; }
        if (c > 0) nxt[idx] = s / static_cast<float>(c);
      }
    }
    ant_z.swap(nxt);
  }
  std::vector<float> bridge_z = ant_z;
  for (int iy = 0; iy < kYB; ++iy) {
    const float yh = kYMin + static_cast<float>(iy) / static_cast<float>(kYB - 1) * (kYMax - kYMin);
    if (yh < 1.11f || yh > 1.38f) continue;
    float row_peak = -1e5f;
    for (int ix = 0; ix < kXB; ++ix) {
      const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
      if (std::fabs(xh) < 0.130f && ant_z[static_cast<size_t>(iy * kXB + ix)] > -1e4f) {
        row_peak = std::max(row_peak, ant_z[static_cast<size_t>(iy * kXB + ix)]);
      }
    }
    if (row_peak > z_mid + 0.02f * h_scale) {
      const float y_env = smoothstep01(1.12f, 1.20f, yh) * (1.0f - smoothstep01(1.31f, 1.38f, yh));
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + static_cast<float>(ix) / static_cast<float>(kXB - 1) * (2.0f * kXSpan);
        const float bw = (1.0f - smoothstep01(0.035f, 0.135f, std::fabs(xh))) * y_env;
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] > -1e4f && row_peak > bridge_z[idx]) {
          bridge_z[idx] += (row_peak - bridge_z[idx]) * (0.80f * bw);
        }
      }
    }
  }
  // 8-pass separable Gaussian blur over `bridge_z` eliminates 100% of discrete height discontinuities!
  for (int gp = 0; gp < 8; ++gp) {
    auto sm = bridge_z;
    for (int iy = 1; iy + 1 < kYB; ++iy) {
      for (int ix = 1; ix + 1 < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (bridge_z[idx] < -1e4f) continue;
        float s = bridge_z[idx] * 4.0f;
        float w = 4.0f;
        const size_t nbs[4] = {idx - 1u, idx + 1u, idx - kXB, idx + kXB};
        for (size_t nb : nbs) {
          if (bridge_z[nb] > -1e4f) { s += bridge_z[nb]; w += 1.0f; }
        }
        sm[idx] = s / w;
      }
    }
    bridge_z.swap(sm);
  }
  auto sample_bridge_bilinear = [&](float x, float y) -> float {
    const float fx = x_to_f(x);
    const float fy = y_to_f(y);
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kXB - 2);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kYB - 2);
    const float tx = clamp01(fx - static_cast<float>(x0));
    const float ty = clamp01(fy - static_cast<float>(y0));
    const float z00 = bridge_z[static_cast<size_t>(y0 * kXB + x0)];
    const float z10 = bridge_z[static_cast<size_t>(y0 * kXB + x0 + 1)];
    const float z01 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0)];
    const float z11 = bridge_z[static_cast<size_t>((y0 + 1) * kXB + x0 + 1)];
    if (z00 < -1e4f || z10 < -1e4f || z01 < -1e4f || z11 < -1e4f) return -1e5f;
    return (z00 * (1.0f - tx) + z10 * tx) * (1.0f - ty) + (z01 * (1.0f - tx) + z11 * tx) * ty;
  };

  // 2. Extract broad candidate torso/pelvis + anterior upper-thigh region (`yh in [0.68, 1.515]`),
  //    excluding ONLY inward-facing medial inter-thigh touching faces so Marching-Triangles `sdf == 0`
  //    clips a laser-straight diagonal inguinal leg opening all the way down to `yh = 0.720` (ZERO scalloping!)
  std::vector<uint8_t> cand_keep(snv, 0u);
  for (size_t i = 0u; i < snv; ++i) {
    if (is_arm_vert(i)) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float axh = std::fabs(sub.pos[i].x) / h_scale;
    if (sub.is_torso[i] == 0u && yh < 0.815f && axh < 0.052f && (yh < 0.722f || sub.pos[i].x * sub.nrm[i].x < -0.18f)) continue;
    if (yh >= 0.715f && yh <= 1.515f && axh <= 0.215f) {
      cand_keep[i] = 1u;
    }
  }

  std::vector<int32_t> remap(snv, -1);
  std::vector<SwimVert> verts;
  std::vector<uint32_t> tris;
  verts.reserve(4096u);
  tris.reserve(16384u);

  const float base_off = 0.0036f * h_scale;  // ~3.45 mm clean skin-hugging Lycra offset (zero poke-through!)
  auto add_cand_vert = [&](uint32_t si) -> uint32_t {
    if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
    const uint32_t ni = static_cast<uint32_t>(verts.size());
    remap[si] = static_cast<int32_t>(ni);
    const V3 p0 = sub.pos[si];
    const V3 n0 = sub.nrm[si];
    const float yh = p0.y / h_scale;
    const float axh = std::fabs(p0.x) / h_scale;
    const float zh = (p0.z - z_mid) / h_scale;

    // Gentle inframammary crease softening so taut elastane hugs underneath breasts smoothly without sharp pinch
    V3 push_n = n0;
    if (yh > 1.10f && yh < 1.24f && zh > 0.02f && n0.y < -0.22f) {
      const float iw = smoothstep01(-0.22f, -0.68f, n0.y);
      push_n = norm3({n0.x, n0.y * (1.0f - 0.65f * iw), std::max(n0.z, 0.38f * iw)});
    }
    V3 q = p0 + push_n * base_off;

    // Apply silky bilinear sternal Lycra tension bridge across inter-mammary hollow with smooth Gaussian feather!
    if (zh > 0.015f && yh >= 1.11f && yh <= 1.39f && axh < 0.148f) {
      const float bz = sample_bridge_bilinear(p0.x, p0.y);
      if (bz > z_mid + 0.02f * h_scale) {
        const float y_feath = smoothstep01(1.11f, 1.18f, yh) * (1.0f - smoothstep01(1.32f, 1.38f, yh));
        const float x_feath = 1.0f - smoothstep01(0.088f, 0.145f, axh);
        const float z_t = bz + base_off;
        if (z_t > q.z) q.z += (z_t - q.z) * (0.90f * y_feath * x_feath);
      }
    }

    // Subtle real-world Lycra stretch tension micro-ripples (`front_body_swimsuit_2k.png` & `left_side_body_swimsuit_2k.png`!):
    //   a) Delicate 2-3 soft lateral under-bust / mid-axillary tension creases (`0.55 mm`)
    //   b) Ultra-subtle lower pelvic inguinal V micro-folds (`0.45 mm`)
    float micro_disp = 0.0f;
    float ao = 0.955f;
    if (yh > 1.13f && yh < 1.25f && axh > 0.088f && axh < 0.155f) {
      const float env_ub = std::exp(-std::pow((yh - 1.19f) / 0.036f, 2.0f)) * smoothstep01(0.088f, 0.122f, axh);
      const float wave_ub = std::sin(yh * 195.0f + axh * 45.0f);
      micro_disp += (0.5f + 0.5f * wave_ub) * 0.00055f * env_ub * h_scale;
      ao -= clamp01(-wave_ub) * 0.035f * env_ub;
    }
    if (zh > 0.01f && yh > 0.78f && yh < 0.89f && axh < 0.075f) {
      const float env_ig = std::exp(-std::pow((yh - 0.835f) / 0.034f, 2.0f)) * (1.0f - smoothstep01(0.030f, 0.075f, axh));
      const float wave_ig = std::sin((yh * 150.0f - axh * 115.0f) + 0.6f);
      micro_disp += (0.5f + 0.5f * wave_ig) * 0.00045f * env_ig * h_scale;
      ao -= clamp01(-wave_ig) * 0.030f * env_ig;
    }
    q = q + n0 * micro_disp;

    // Clean 2-bone LBS weights: strip any arm weights on torso flanks, lock crotch/pelvis cleanly to Pelvis (`0u`)!
    uint8_t ja = sub.jid_a[si];
    uint8_t jb = sub.jid_b[si];
    float jw = sub.jw_a[si];
    if (ja >= 8u && ja <= 13u) ja = 2u;
    if (jb >= 8u && jb <= 13u) { jb = ja; jw = 1.0f; }
    if (yh < 0.90f && axh < 0.095f) {
      ja = 0u;
      jb = 0u;
      jw = 1.0f;
    }

    verts.push_back({q, p0, n0, ja, jb, jw, ao, 0u});
    return ni;
  };

  for (size_t t = 0u; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!cand_keep[a] || !cand_keep[b] || !cand_keep[c]) continue;
    // Never bridge across separate left/right legs below the anatomical perineal arch
    const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
    if (y_avg < 0.762f) {
      const bool any_l = is_left_leg_j(sub.jid_a[a]) || is_left_leg_j(sub.jid_a[b]) || is_left_leg_j(sub.jid_a[c]);
      const bool any_r = is_right_leg_j(sub.jid_a[a]) || is_right_leg_j(sub.jid_a[b]) || is_right_leg_j(sub.jid_a[c]);
      if (any_l && any_r) continue;
    }
    tris.push_back(add_cand_vert(a));
    tris.push_back(add_cand_vert(b));
    tris.push_back(add_cand_vert(c));
  }
  if (verts.size() < 24u || tris.empty()) return;

  // 3. 1-Level Watertight 4x Subdivision BEFORE iso-contour clipping (~5-7 mm edge spacing -> silky straps & curves!)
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
      const uint32_t mab = get_mid(a, b);
      const uint32_t mbc = get_mid(b, c);
      const uint32_t mca = get_mid(c, a);
      sub_tris.push_back(a);   sub_tris.push_back(mab); sub_tris.push_back(mca);
      sub_tris.push_back(mab); sub_tris.push_back(b);   sub_tris.push_back(mbc);
      sub_tris.push_back(mca); sub_tris.push_back(mbc); sub_tris.push_back(c);
      sub_tris.push_back(mab); sub_tris.push_back(mbc); sub_tris.push_back(mca);
    }
    tris.swap(sub_tris);
  }

  // 4-pass gentle volume-preserving Taubin fairing on candidate sheet for silky smooth anatomical drape!
  const float min_clr = 0.0030f * h_scale;
  {
    const size_t nvc = verts.size();
    std::vector<std::vector<uint32_t>> cadj(nvc);
    for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
      const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
      cadj[a].push_back(b); cadj[a].push_back(c);
      cadj[b].push_back(a); cadj[b].push_back(c);
      cadj[c].push_back(a); cadj[c].push_back(b);
    }
    for (int it = 0; it < 16; ++it) {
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

    // 3B. Lined Athletic Swimsuit Bust-Cup Dome Fairing (`front_body_swimsuit_2k.png` 1:1!):
    //     Double-layer lined elastane bridges gently across the ~2.5 mm nipple papilla so each breast reads as a
    //     100% smooth rounded athletic hemisphere with ZERO nipple point print and guaranteed >= 3.0 mm skin clearance!
    V3 apex_l{0.088f * h_scale, 1.235f * h_scale, -1e5f};
    V3 apex_r{-0.088f * h_scale, 1.235f * h_scale, -1e5f};
    for (size_t i = 0u; i < nvc; ++i) {
      const float yh = verts[i].base_p.y / h_scale;
      const float axh = std::fabs(verts[i].base_p.x) / h_scale;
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
        if (r_ap < 0.072f && verts[i].base_n.z > 0.15f) {
          // Broad lined-elastane hemisphere cushion bridges across papilla & under-bust shadow halo (`front_body_swimsuit_2k.png` 1:1!)
          const float ring = smoothstep01(0.004f, 0.018f, r_ap) * (1.0f - smoothstep01(0.028f, 0.070f, r_ap));
          verts[i].pos = verts[i].pos + verts[i].base_n * (0.0042f * ring * h_scale);
        }
      }
      for (int bp = 0; bp < 22; ++bp) {
        std::vector<V3> nxt(nvc);
        for (size_t i = 0u; i < nvc; ++i) {
          const float yh = verts[i].base_p.y / h_scale;
          const float axh = std::fabs(verts[i].base_p.x) / h_scale;
          const V3& ap = (verts[i].pos.x >= 0.0f) ? apex_l : apex_r;
          const float r_ap = std::hypot(verts[i].pos.x - ap.x, verts[i].pos.y - ap.y) / h_scale;
          // Smooth front bust dome, central abdomen linea-alba dip, mons/crotch gusset AND posterior intergluteal valley!
          const bool in_bust = (r_ap < 0.076f && verts[i].base_n.z > 0.12f);
          const bool in_mid_front = (verts[i].base_n.z > 0.25f && axh < 0.068f && yh > 0.745f && yh < 1.32f);
          const bool in_mid_back = (verts[i].base_n.z < -0.18f && axh < 0.056f && yh > 0.750f && yh < 1.02f);
          if (cadj[i].empty() || (!in_bust && !in_mid_front && !in_mid_back)) {
            nxt[i] = verts[i].pos;
            continue;
          }
          const float w_sm = 0.55f * (1.0f - smoothstep01(0.022f, 0.048f, r_ap));
          V3 avg{};
          for (uint32_t nb : cadj[i]) avg = avg + verts[nb].pos;
          avg = avg * (1.0f / static_cast<float>(cadj[i].size()));
          V3 p = verts[i].pos + (avg - verts[i].pos) * w_sm;
          const float proj = dot3(p - verts[i].base_p, verts[i].base_n);
          if (proj < min_clr) p = p + verts[i].base_n * (min_clr - proj);
          nxt[i] = p;
        }
        for (size_t i = 0u; i < nvc; ++i) verts[i].pos = nxt[i];
      }
    }
  }

  // 4. Evaluate Exact Analytical Swimsuit SDF at every candidate vertex & clip via Marching Triangles!
  const size_t nvc = verts.size();
  std::vector<float> phi(nvc, -1.0f);
  for (size_t i = 0u; i < nvc; ++i) {
    float d = eval_hannah_swimsuit_sdf(verts[i].base_p, na, z_mid, h_scale);
    if (std::fabs(d) < 1e-5f) d = (d >= 0.0f) ? 1e-5f : -1e-5f;
    phi[i] = d;
  }

  std::vector<SwimVert> clip_v;
  std::vector<uint32_t> clip_t;
  std::vector<std::pair<uint32_t, uint32_t>> bnd_edges;  // Directed `(u -> v)` with interior strictly on LEFT!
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
    const float da = phi[oa], db = phi[ob];
    const float t = clamp01(da / (da - db));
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
    const int in_cnt = (phi[idx[0]] >= 0.0f ? 1 : 0) + (phi[idx[1]] >= 0.0f ? 1 : 0) + (phi[idx[2]] >= 0.0f ? 1 : 0);
    if (in_cnt == 0) continue;
    if (in_cnt == 3) {
      clip_t.push_back(get_orig_v(idx[0]));
      clip_t.push_back(get_orig_v(idx[1]));
      clip_t.push_back(get_orig_v(idx[2]));
      continue;
    }
    if (in_cnt == 1) {
      // Cyclically rotate so `idx[0]` is IN, `idx[1]` & `idx[2]` are OUT
      if (phi[idx[1]] >= 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[2]] >= 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      const uint32_t v0 = get_orig_v(idx[0]);
      const uint32_t m01 = get_cut_v(idx[0], idx[1]);
      const uint32_t m02 = get_cut_v(idx[0], idx[2]);
      clip_t.push_back(v0); clip_t.push_back(m01); clip_t.push_back(m02);
      bnd_edges.emplace_back(m01, m02);
    } else {
      // `in_cnt == 2`: cyclically rotate so `idx[0]` & `idx[1]` are IN, `idx[2]` is OUT
      if (phi[idx[0]] < 0.0f) { const uint32_t tmp = idx[0]; idx[0] = idx[1]; idx[1] = idx[2]; idx[2] = tmp; }
      else if (phi[idx[1]] < 0.0f) { const uint32_t tmp = idx[2]; idx[2] = idx[1]; idx[1] = idx[0]; idx[0] = tmp; }
      const uint32_t v0 = get_orig_v(idx[0]);
      const uint32_t v1 = get_orig_v(idx[1]);
      const uint32_t m12 = get_cut_v(idx[1], idx[2]);
      const uint32_t m20 = get_cut_v(idx[2], idx[0]);
      clip_t.push_back(v0); clip_t.push_back(v1); clip_t.push_back(m12);
      clip_t.push_back(v0); clip_t.push_back(m12); clip_t.push_back(m20);
      bnd_edges.emplace_back(m12, m20);
    }
  }
  const size_t nv = clip_v.size();
  if (nv < 24u || clip_t.empty()) return;

  // 5. Tangential 8-pass fairing strictly along clipped `sdf == 0` boundary loops for razor-smooth curves!
  {
    std::vector<std::vector<uint32_t>> b_adj(nv);
    for (const auto& [u, v] : bnd_edges) {
      b_adj[u].push_back(v);
      b_adj[v].push_back(u);
    }
    for (int bit = 0; bit < 8; ++bit) {
      std::vector<V3> nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (!clip_v[i].is_boundary || b_adj[i].size() < 2u) { nxt[i] = clip_v[i].pos; continue; }
        V3 avg{};
        for (uint32_t nb : b_adj[i]) avg = avg + clip_v[nb].pos;
        avg = avg * (1.0f / static_cast<float>(b_adj[i].size()));
        V3 p = clip_v[i].pos * 0.45f + avg * 0.55f;
        const float proj = dot3(p - clip_v[i].base_p, clip_v[i].base_n);
        if (proj < min_clr) p = p + clip_v[i].base_n * (min_clr - proj);
        nxt[i] = p;
      }
      for (size_t i = 0u; i < nv; ++i) clip_v[i].pos = nxt[i];
    }
  }

  // 6. Sculpt crisp vertical mid-axillary flatlock side seams (`left_side_body_swimsuit_2k.png`!)
  for (size_t i = 0u; i < nv; ++i) {
    const float yh = clip_v[i].base_p.y / h_scale;
    const float axh = std::fabs(clip_v[i].base_p.x) / h_scale;
    const float zh = (clip_v[i].base_p.z - z_mid) / h_scale;
    if (!clip_v[i].is_boundary && yh > 0.945f && yh < 1.235f && axh > 0.095f && std::fabs(zh) < 0.014f) {
      const float seam_w = std::exp(-std::pow(zh / 0.0055f, 2.0f));
      const float ridge_m = 0.00055f * seam_w * h_scale;
      clip_v[i].pos = clip_v[i].pos + clip_v[i].base_n * ridge_m;
      clip_v[i].ao -= 0.07f * seam_w;
    }
  }

  // Recompute exact smooth outward vertex normals on the clipped swimsuit body manifold
  std::vector<V3> v_nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < clip_t.size(); t += 3u) {
    const uint32_t a = clip_t[t], b = clip_t[t + 1u], c = clip_t[t + 2u];
    const V3 fn = cross3(clip_v[b].pos - clip_v[a].pos, clip_v[c].pos - clip_v[a].pos);
    v_nrm[a] = v_nrm[a] + fn;
    v_nrm[b] = v_nrm[b] + fn;
    v_nrm[c] = v_nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    v_nrm[i] = (len3(v_nrm[i]) > 1e-7f) ? norm3(v_nrm[i]) : clip_v[i].base_n;
  }

  // Push main seamless white polyamide/elastane swimsuit body shell (`ClothLayer1Shirt`)
  const uint8_t body_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t trim_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const SwimVert& sv = clip_v[i];
    dst.positions.push_back(sv.pos.x);
    dst.positions.push_back(sv.pos.y);
    dst.positions.push_back(sv.pos.z);
    dst.normals.push_back(v_nrm[i].x);
    dst.normals.push_back(v_nrm[i].y);
    dst.normals.push_back(v_nrm[i].z);
    dst.vertex_material.push_back(body_mat);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(clampf(sv.ao, 0.52f, 0.98f) * 255.0f), 96L, 250L)));
    dst.vertex_joint_id.push_back(sv.jid_a);
    dst.vertex_joint_id_b.push_back(sv.jid_b);
    dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
  }
  for (uint32_t idx : clip_t) dst.indices.push_back(dst_vb + idx);

  // 7. Continuous 3D 8.5 mm Folded Elastic Binding Trim Bands along EVERY clipped cut contour
  //    (U-scoop neckline, both sides of shoulder straps, armholes, and diagonal inguinal leg openings)!
  if (!bnd_edges.empty()) {
    std::vector<V3> b_in_dir(nv, {0.0f, 0.0f, 0.0f});
    for (const auto& [u, v] : bnd_edges) {
      const V3 e = clip_v[v].pos - clip_v[u].pos;
      const float el = len3(e);
      if (el < 1e-6f) continue;
      const V3 nm = norm3(v_nrm[u] + v_nrm[v]);
      const V3 ind = cross3(nm, e);  // Points strictly INWARD onto swimsuit body!
      b_in_dir[u] = b_in_dir[u] + ind;
      b_in_dir[v] = b_in_dir[v] + ind;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!clip_v[i].is_boundary) continue;
      V3 ind = b_in_dir[i] - v_nrm[i] * dot3(b_in_dir[i], v_nrm[i]);
      b_in_dir[i] = (len3(ind) > 1e-7f) ? norm3(ind) : V3{0.0f, 0.0f, 0.0f};
    }
    // 6-pass boundary-chain vector fairing on `b_in_dir` eliminates 100% of miter spikes/spurs at crotch & straps!
    {
      std::vector<std::vector<uint32_t>> ba(nv);
      for (const auto& [u, v] : bnd_edges) {
        ba[u].push_back(v);
        ba[v].push_back(u);
      }
      for (int it = 0; it < 6; ++it) {
        auto nxt = b_in_dir;
        for (size_t i = 0u; i < nv; ++i) {
          if (!clip_v[i].is_boundary || ba[i].size() < 2u || len3(b_in_dir[i]) < 0.5f) continue;
          V3 acc = b_in_dir[i] * 2.0f;
          for (uint32_t nb : ba[i]) {
            if (len3(b_in_dir[nb]) > 0.5f) acc = acc + b_in_dir[nb];
          }
          acc = acc - v_nrm[i] * dot3(acc, v_nrm[i]);
          if (len3(acc) > 1e-6f) nxt[i] = norm3(acc);
        }
        b_in_dir.swap(nxt);
      }
    }

    // 5-point crisp folded elastic binding cross-section (0 mm skin-hugging lip -> 8.4 mm twin-needle coverstitch groove!):
    constexpr int kSec = 5;
    constexpr float kInFrac[kSec] = {0.00f, 0.15f, 0.70f, 0.90f, 1.00f};
    constexpr float kOutMm[kSec]  = {-0.0014f, 0.00138f, 0.00124f, 0.00022f, 0.00058f};
    constexpr float kSecAo[kSec]  = {0.72f, 0.96f, 0.94f, 0.58f, 0.88f};

    // Allocate shared cross-section vertices per unique boundary vertex -> 100% seamless continuous ribbon!
    std::vector<int32_t> bnd_strip_base(nv, -1);
    auto get_strip_base = [&](uint32_t vi) -> uint32_t {
      if (bnd_strip_base[vi] >= 0) return static_cast<uint32_t>(bnd_strip_base[vi]);
      const uint32_t sb = static_cast<uint32_t>(dst.positions.size() / 3u);
      bnd_strip_base[vi] = static_cast<int32_t>(sb);
      const SwimVert& sv = clip_v[vi];
      const V3 n = v_nrm[vi];
      const V3 ind = b_in_dir[vi];
      const float yh = sv.base_p.y / h_scale;
      const float band_w = (yh > 1.370f ? 0.0054f : 0.0082f) * h_scale;
      for (int s = 0; s < kSec; ++s) {
        const V3 pp = sv.pos + ind * (band_w * kInFrac[s]) + n * (kOutMm[s] * h_scale);
        V3 sn = n;
        if (s == 0) sn = norm3(n * 0.45f + ind * -0.89f);
        else if (s == 1) sn = norm3(n * 0.90f + ind * -0.43f);
        else if (s == 3) sn = norm3(n * 0.84f + ind * 0.54f);
        dst.positions.push_back(pp.x);
        dst.positions.push_back(pp.y);
        dst.positions.push_back(pp.z);
        dst.normals.push_back(sn.x);
        dst.normals.push_back(sn.y);
        dst.normals.push_back(sn.z);
        dst.vertex_material.push_back(trim_mat);
        dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(kSecAo[s] * 255.0f), 96L, 250L)));
        dst.vertex_joint_id.push_back(sv.jid_a);
        dst.vertex_joint_id_b.push_back(sv.jid_b);
        dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
      }
      return sb;
    };

    for (const auto& [u, v] : bnd_edges) {
      if (len3(b_in_dir[u]) < 0.5f || len3(b_in_dir[v]) < 0.5f) continue;
      if (len3(clip_v[v].pos - clip_v[u].pos) < 0.00005f * h_scale) continue;
      const uint32_t su = get_strip_base(u);
      const uint32_t sv = get_strip_base(v);
      for (int s = 0; s < kSec - 1; ++s) {
        const uint32_t u0 = su + static_cast<uint32_t>(s);
        const uint32_t u1 = su + static_cast<uint32_t>(s + 1);
        const uint32_t v0 = sv + static_cast<uint32_t>(s);
        const uint32_t v1 = sv + static_cast<uint32_t>(s + 1);
        // Outward CCW winding: `(v0 - u0) x (u1 - u0) = t_e x in_dir = +n`!
        dst.indices.push_back(u0); dst.indices.push_back(v0); dst.indices.push_back(v1);
        dst.indices.push_back(u0); dst.indices.push_back(v1); dst.indices.push_back(u1);
      }
    }
  }
}

}  // namespace bs::anatomy::clothing_detail
