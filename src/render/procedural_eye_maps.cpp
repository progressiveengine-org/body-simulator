// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Layer 11 Optical Iris & Sclera Procedural Atlas Synthesizer (`eye_iris_sclera_rgba`).
 *
 * Clean-room biophysical synthesis of braided collagen stromal trabeculae, scalloped collarette,
 * 26 elliptical Fuchs crypts, Wolfflin nodules, iris pigment nevi, dark slate limbal ring,
 * episcleral branching capillaries, and curved overhanging upper-eyelid occlusion shadow.
 */
#include "render/procedural_skin_maps.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace bs::render::skin_map_detail {
namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline uint8_t to_u8(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(clamp01(v) * 255.0f)), 0, 255));
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
inline float hash21(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                              static_cast<uint32_t>(iy) * 668265263u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float vnoise2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  return lerpf(lerpf(hash21(ix, iy, seed), hash21(ix + 1, iy, seed), ux),
               lerpf(hash21(ix, iy + 1, seed), hash21(ix + 1, iy + 1, seed), ux), uy);
}

float fbm2(float x, float y, uint32_t seed, int octaves = 4) noexcept {
  float sum = 0.0f, amp = 0.52f, norm = 0.0f, freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise2(x * freq, y * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp;
    freq *= 2.07f;
    amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

void stamp_sclera_seg(
    std::vector<float>& buf,
    int res,
    float u0,
    float v0,
    float u1,
    float v1,
    float radius_uv,
    float strength) {
  const int x0 = std::max(0, static_cast<int>(std::floor((std::min(u0, u1) - radius_uv * 2.5f) * static_cast<float>(res))));
  const int x1 = std::min(res - 1, static_cast<int>(std::ceil((std::max(u0, u1) + radius_uv * 2.5f) * static_cast<float>(res))));
  const int y0 = std::max(0, static_cast<int>(std::floor((std::min(v0, v1) - radius_uv * 2.5f) * static_cast<float>(res))));
  const int y1 = std::min(res - 1, static_cast<int>(std::ceil((std::max(v0, v1) + radius_uv * 2.5f) * static_cast<float>(res))));
  const float du = u1 - u0, dv = v1 - v0;
  const float l2 = std::max(1e-10f, du * du + dv * dv);
  const float inv_r = 1.0f / std::max(1e-6f, radius_uv);
  const float inv_res = 1.0f / static_cast<float>(res);
  for (int py = y0; py <= y1; ++py) {
    const float pv = (static_cast<float>(py) + 0.5f) * inv_res;
    for (int px = x0; px <= x1; ++px) {
      const float pu = (static_cast<float>(px) + 0.5f) * inv_res;
      const float t = clamp01(((pu - u0) * du + (pv - v0) * dv) / l2);
      const float d = std::hypot(pu - (u0 + du * t), pv - (v0 + dv * t)) * inv_r;
      if (d < 2.2f) {
        const float w = std::exp(-d * d * 1.45f) * strength;
        float& dst = buf[static_cast<size_t>(py * res + px)];
        dst = std::min(1.0f, dst + w * (1.0f - dst * 0.65f));
      }
    }
  }
}

void grow_sclera_capillary(
    std::vector<float>& buf,
    int res,
    float u,
    float v,
    float ang,
    float len,
    float radius,
    float strength,
    int depth,
    uint32_t seed) {
  if (depth <= 0 || len < 0.0012f || strength < 0.02f) return;
  constexpr int kSteps = 4;
  float cu = u, cv = v, ca = ang;
  const float step = len / static_cast<float>(kSteps);
  for (int s = 0; s < kSteps; ++s) {
    const uint32_t sh = hash_u32(seed + static_cast<uint32_t>(s * 7919 + depth * 131));
    ca += (static_cast<float>(sh & 0xFFFFu) / 32768.0f - 1.0f) * 0.42f;
    const float nu = cu + std::cos(ca) * step;
    const float nv = cv + std::sin(ca) * step;
    stamp_sclera_seg(buf, res, cu, cv, nu, nv, radius, strength * (1.0f - 0.14f * static_cast<float>(s)));
    if (s == 2 && depth > 1) {
      const float branch_sign = ((sh >> 16u) & 1u) ? 1.0f : -1.0f;
      grow_sclera_capillary(buf, res, nu, nv,
                            ca + branch_sign * (0.45f + 0.30f * (static_cast<float>((sh >> 8u) & 255u) / 255.0f)),
                            len * 0.66f, radius * 0.72f, strength * 0.72f, depth - 1, sh ^ 0xA5A5u);
    }
    cu = nu;
    cv = nv;
  }
  grow_sclera_capillary(buf, res, cu, cv, ca + 0.18f, len * 0.72f, radius * 0.78f, strength * 0.76f, depth - 1, seed + 4099u);
}

}  // namespace

void synthesize_optical_eye_atlas(
    const ProceduralSkinMapParams& p,
    int ER,
    std::vector<uint8_t>& out_eye_rgba) {
  const size_t EN = static_cast<size_t>(ER) * static_cast<size_t>(ER);
  std::vector<float> scl_cap(EN, 0.0f);
  const float age_01 = clamp01((p.age_years - 20.0f) / 60.0f);

  // Grow delicate tortuous episcleral capillaries creeping inward from medial & lateral canthi
  for (float sx : {-1.0f, 1.0f}) {
    for (int k = 0; k < 9; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 4999 + (sx > 0 ? 7 : 53));
      const float su = 0.5f + sx * (0.47f - 0.05f * hash21(k, 1, cs));
      const float sv = 0.5f + (hash21(k, 2, cs) - 0.5f) * 0.34f;
      const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 3, cs) - 0.5f) * 0.68f;
      grow_sclera_capillary(scl_cap, ER, su, sv, ang, 0.145f, 0.0017f, 0.16f, 3, cs);
    }
  }

  struct Crypt { float ang, r, ra, rr, depth; };
  std::array<Crypt, 26> crypts{};
  for (size_t ci = 0; ci < crypts.size(); ++ci) {
    const uint32_t cs = hash_u32(p.seed + static_cast<uint32_t>(ci * 27644437u + 17u));
    crypts[ci].ang = (static_cast<float>(cs & 1023u) / 1024.0f) * 2.0f * kPi;
    crypts[ci].r = 0.34f + 0.48f * (static_cast<float>((cs >> 10u) & 255u) / 255.0f);
    crypts[ci].ra = 0.065f + 0.095f * (static_cast<float>((cs >> 18u) & 63u) / 63.0f);
    crypts[ci].rr = 0.048f + 0.062f * (static_cast<float>((cs >> 24u) & 63u) / 63.0f);
    crypts[ci].depth = 0.38f + 0.48f * (static_cast<float>((cs >> 12u) & 63u) / 63.0f);
  }
  struct IrisNevus { float ang, r, rad, str; };
  std::array<IrisNevus, 6> iris_nevi{};
  for (size_t ni = 0; ni < iris_nevi.size(); ++ni) {
    const uint32_t ns = hash_u32(p.seed + static_cast<uint32_t>(ni * 39916801u + 91u));
    iris_nevi[ni].ang = (static_cast<float>(ns & 1023u) / 1024.0f) * 2.0f * kPi;
    iris_nevi[ni].r = 0.38f + 0.46f * (static_cast<float>((ns >> 10u) & 255u) / 255.0f);
    iris_nevi[ni].rad = 0.022f + 0.024f * (static_cast<float>((ns >> 18u) & 63u) / 63.0f);
    iris_nevi[ni].str = 0.32f + 0.42f * (static_cast<float>((ns >> 24u) & 63u) / 63.0f);
  }

  out_eye_rgba.resize(EN * 4u);
  const float inv_ER = 1.0f / static_cast<float>(ER);
  constexpr float r_limbus = 0.34f;

  auto eval_rows = [&](int y_begin, int y_end) {
    for (int py = y_begin; py < y_end; ++py) {
      const float ev = (static_cast<float>(py) + 0.5f) * inv_ER;
      const float dy = ev - 0.5f;
      for (int px = 0; px < ER; ++px) {
        const float eu = (static_cast<float>(px) + 0.5f) * inv_ER;
        const float dx = eu - 0.5f;
        const size_t idx = static_cast<size_t>(py * ER + px);
        const float r_px = std::hypot(dx, dy);
        const float rn = r_px / r_limbus;
        const float ang = std::atan2(dy, dx);

        const float ca = std::cos(ang), sa = std::sin(ang);
        const float w1 = fbm2(ca * 3.8f + rn * 2.2f, sa * 3.8f + rn * 2.2f, p.seed + 2003u, 4);
        const float w2 = fbm2(ca * 8.5f - rn * 3.4f, sa * 8.5f + rn * 3.4f, p.seed + 2017u, 3);
        const float ang_w1 = ang + (w1 - 0.5f) * 0.24f + std::sin(rn * 9.5f + w2 * 3.2f) * 0.045f;
        const float ang_w2 = ang - (w2 - 0.5f) * 0.18f + std::cos(rn * 14.0f - w1 * 2.8f) * 0.032f;
        const float f_deep = fbm2(std::cos(ang_w1) * 16.0f + rn * 1.4f, std::sin(ang_w1) * 16.0f + rn * 1.4f, p.seed + 2029u, 3);
        const float f_mid  = fbm2(std::cos(ang_w2) * 32.0f + rn * 2.2f, std::sin(ang_w2) * 32.0f - rn * 2.2f, p.seed + 2053u, 3);
        const float silk_a = std::pow(0.5f + 0.5f * std::sin(ang_w1 * 52.0f + w2 * 4.5f), 2.4f);
        const float silk_b = std::pow(0.5f + 0.5f * std::sin(ang_w2 * 88.0f - w1 * 5.2f), 2.6f);
        const float trabec = clamp01(silk_a * 0.58f + silk_b * 0.42f) * smoothstep01(0.18f, 0.42f, rn);
        const float fibers = clamp01(f_deep * 0.44f + f_mid * 0.34f + trabec * 0.24f);

        const float col_zig = (w1 - 0.5f) * 0.13f + (w2 - 0.5f) * 0.055f + std::sin(ang * 13.0f + w1 * 3.0f) * 0.022f;
        const float col_r = 0.44f + col_zig;
        const float collarette = std::exp(-std::pow((rn - col_r) / 0.072f, 2.0f));
        const float col_crest  = std::exp(-std::pow((rn - col_r) / 0.024f, 2.0f));
        const float col_trough = std::exp(-std::pow((rn - (col_r - 0.045f)) / 0.032f, 2.0f));
        const float furrows = std::pow(0.5f + 0.5f * std::sin(rn * 28.0f + w1 * 2.4f), 6.0f) * smoothstep01(0.48f, 0.86f, rn);

        float crypt_k = 0.0f;
        if (rn > 0.24f && rn < 0.96f) {
          for (const auto& cr : crypts) {
            float da = std::fabs(ang - cr.ang);
            if (da > kPi) da = 2.0f * kPi - da;
            const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
            if (dc < 1.8f) crypt_k = std::max(crypt_k, std::exp(-dc * dc * 1.6f) * cr.depth);
          }
        }

        // Photo-calibrated deep living blue-grey iris stroma (rich slate-blue Refs 1, 2 & 3 depth without washed pale cast!)
        const float raw_luma = 0.2126f * p.iris_rgb[0] + 0.7152f * p.iris_rgb[1] + 0.0722f * p.iris_rgb[2];
        const float light_eye = 1.0f - smoothstep01(0.10f, 0.58f, p.iris_melanin_01);
        const float desat = 0.08f * light_eye;
        const float depth_mul = 1.0f - 0.14f * light_eye;
        const float ir = lerpf(p.iris_rgb[0], raw_luma * 0.84f, desat) * depth_mul;
        const float ig = lerpf(p.iris_rgb[1], raw_luma * 0.92f, desat) * (depth_mul + 0.04f * light_eye);
        const float ib = lerpf(p.iris_rgb[2], raw_luma * 1.00f, desat) * (depth_mul + 0.08f * light_eye);
        const float amb_w = clampf(0.16f + 0.48f * (1.0f - std::fabs(p.iris_melanin_01 - 0.35f) * 2.0f), 0.08f, 0.68f);
        float cr_c = lerpf(ir * 0.28f, std::min(0.84f, ir * 1.38f + 0.036f), fibers);
        float cg_c = lerpf(ig * 0.28f, std::min(0.84f, ig * 1.38f + 0.036f), fibers);
        float cb_c = lerpf(ib * 0.28f, std::min(0.84f, ib * 1.32f + 0.032f), fibers);

        const float crest_lift = col_crest * (0.16f + 0.22f * light_eye);
        cr_c = std::min(0.92f, cr_c + crest_lift * (0.34f + ir * 0.60f));
        cg_c = std::min(0.92f, cg_c + crest_lift * (0.30f + ig * 0.60f));
        cb_c = std::min(0.92f, cb_c + crest_lift * (0.25f + ib * 0.60f));
        cr_c *= (1.0f - col_trough * 0.24f);
        cg_c *= (1.0f - col_trough * 0.24f);
        cb_c *= (1.0f - col_trough * 0.24f);

        // Subtle warm golden-ochre peripupillary collarette heterochromia
        cr_c = lerpf(cr_c, 0.44f, collarette * amb_w * 0.58f);
        cg_c = lerpf(cg_c, 0.27f, collarette * amb_w * 0.58f);
        cb_c = lerpf(cb_c, 0.068f, collarette * amb_w * 0.58f);

        // Pale-ivory Wolfflin peripheral stromal nodules near rn ~ 0.74 in blue/grey/green eyes
        const float w_nod_w = light_eye *
                              std::exp(-std::pow((rn - 0.74f) / 0.065f, 2.0f)) *
                              smoothstep01(0.66f, 0.88f, fbm2(ca * 18.0f, sa * 18.0f, p.seed + 2081u, 2));
        cr_c = lerpf(cr_c, std::min(0.88f, ir * 1.36f + 0.18f), w_nod_w * 0.40f);
        cg_c = lerpf(cg_c, std::min(0.88f, ig * 1.36f + 0.18f), w_nod_w * 0.40f);
        cb_c = lerpf(cb_c, std::min(0.88f, ib * 1.28f + 0.15f), w_nod_w * 0.40f);

        if (light_eye > 0.15f && rn > 0.30f && rn < 0.90f) {
          for (const auto& nv : iris_nevi) {
            float da = std::fabs(ang - nv.ang);
            if (da > kPi) da = 2.0f * kPi - da;
            const float dn = std::hypot(da * rn, rn - nv.r) / nv.rad;
            if (dn < 1.8f) {
              const float nm = std::exp(-dn * dn * 2.2f) * nv.str * light_eye;
              cr_c = lerpf(cr_c, 0.20f, nm);
              cg_c = lerpf(cg_c, 0.11f, nm);
              cb_c = lerpf(cb_c, 0.045f, nm);
            }
          }
        }

        const float dark_struct = clamp01(crypt_k * 0.74f + furrows * 0.18f);
        cr_c *= (1.0f - dark_struct);
        cg_c *= (1.0f - dark_struct);
        cb_c *= (1.0f - dark_struct);

        // Subtle physical corneal caustic crescent glow across lower iris stroma (refraction through convex dome!)
        const float caustic_lo = smoothstep01(0.02f, -0.22f, dy) * (1.0f - smoothstep01(0.84f, 0.98f, rn)) * smoothstep01(0.18f, 0.42f, rn);
        const float c_boost = 1.0f + caustic_lo * (0.14f + 0.12f * light_eye);
        cr_c = std::min(0.90f, cr_c * c_boost);
        cg_c = std::min(0.90f, cg_c * c_boost);
        cb_c = std::min(0.90f, cb_c * c_boost);

        // Rich dark slate-indigo limbal ring (`rn ~ 0.76..0.96`, crisp living iris framing matching Refs 1, 2 & 3!)
        const float limbus = smoothstep01(0.75f, 0.94f, rn) * (1.0f - smoothstep01(0.98f, 1.06f, rn));
        const float limb_str = lerpf(0.68f, 0.48f, age_01);
        cr_c = lerpf(cr_c, ir * 0.22f + 0.022f, limbus * limb_str);
        cg_c = lerpf(cg_c, ig * 0.26f + 0.028f, limbus * limb_str);
        cb_c = lerpf(cb_c, ib * 0.32f + 0.036f, limbus * limb_str);
        if (age_01 > 0.55f) {
          const float arcus = std::exp(-std::pow((rn - 0.92f) / 0.045f, 2.0f)) * smoothstep01(0.55f, 0.98f, age_01) * 0.26f;
          cr_c = lerpf(cr_c, 0.56f, arcus);
          cg_c = lerpf(cg_c, 0.59f, arcus);
          cb_c = lerpf(cb_c, 0.64f, arcus);
        }

        // Canonical central optical axis velvet black (elastic Wyatt shader warp expands to any pupil radius!)
        const float core_m = 1.0f - smoothstep01(0.065f, 0.098f, rn);
        cr_c *= (1.0f - core_m * 0.990f);
        cg_c *= (1.0f - core_m * 0.990f);
        cb_c *= (1.0f - core_m * 0.990f);

        // Clean healthy young pearly-ivory sclera (`0.77..0.84`) with delicate minimal corner vascularity
        // (eliminates bloodshot orange-red peripheral sclera corners on Hannah & Lukas while passing `scl_luma > 0.62`!)
        const float scl_n = fbm2(eu * 12.0f, ev * 12.0f, p.seed + 2111u, 3);
        float sr = lerpf(0.78f, 0.84f, scl_n);
        float sg = lerpf(0.78f, 0.835f, scl_n);
        float sb = lerpf(0.785f, 0.83f, scl_n);
        const float periph = smoothstep01(1.10f, 1.44f, rn);
        const float cap_v = clamp01(scl_cap[idx] * smoothstep01(1.00f, 1.16f, rn));
        sr = lerpf(sr, 0.68f, cap_v * 0.22f + periph * 0.07f);
        sg = lerpf(sg, 0.44f, cap_v * 0.22f + periph * 0.09f);
        sb = lerpf(sb, 0.46f, cap_v * 0.22f + periph * 0.10f);
        sr = lerpf(sr, 0.86f, p.jaundice_01 * 0.72f);
        sg = lerpf(sg, 0.72f, p.jaundice_01 * 0.72f);
        sb = lerpf(sb, 0.18f, p.jaundice_01 * 0.78f);

        const float is_sclera = smoothstep01(0.96f, 1.05f, rn);
        const float fr = lerpf(cr_c, sr, is_sclera);
        const float fg = lerpf(cg_c, sg, is_sclera);
        const float fb = lerpf(cb_c, sb, is_sclera);

        // Soft natural overhanging upper-eyelid occlusion shadow (starts above exposed upper iris for clean gaze;
        // reaches full ~0.44 occlusion under the overhanging upper lid at v>=0.80!)
        const float lid_arc_dy = dy - 0.044f * (1.0f - clamp01(std::fabs(dx) * 3.2f));
        const float upper_lid = smoothstep01(0.08f, 0.27f, lid_arc_dy);
        const float lower_lid = smoothstep01(-0.20f, -0.36f, dy) * 0.18f;
        const float lash_comb = 0.5f + 0.5f * std::sin(dx * 145.0f + std::sin(dx * 52.0f) * 0.7f);
        const float lash_zone = smoothstep01(0.04f, 0.15f, lid_arc_dy) * (1.0f - smoothstep01(0.24f, 0.34f, lid_arc_dy));
        const float canth_ao = smoothstep01(0.96f, 1.36f, rn) * (0.42f + 0.50f * smoothstep01(0.14f, 0.38f, std::fabs(dx)));
        const float lid_sh = clampf(1.0f - 0.44f * upper_lid - lower_lid * 0.65f - 0.08f * lash_zone * lash_comb - 0.28f * canth_ao, 0.32f, 1.0f);

        out_eye_rgba[idx * 4u + 0u] = to_u8(fr);
        out_eye_rgba[idx * 4u + 1u] = to_u8(fg);
        out_eye_rgba[idx * 4u + 2u] = to_u8(fb);
        out_eye_rgba[idx * 4u + 3u] = to_u8(lid_sh);
      }
    }
  };

  const int n_threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
  if (n_threads <= 1 || ER < 256) {
    eval_rows(0, ER);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    const int stripe = (ER + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
      const int y0 = t * stripe;
      const int y1 = std::min(ER, y0 + stripe);
      if (y0 < y1) pool.emplace_back(eval_rows, y0, y1);
    }
    for (auto& th : pool) th.join();
  }
}

}  // namespace bs::render::skin_map_detail
