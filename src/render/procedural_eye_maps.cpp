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

  // Phase H4: Hair-thin tortuous crimson-rose episcleral capillaries creeping organically from canthi toward limbus
  // (8K macro eye reference calibrated: 14 branching 4-level trunks/side on clean pearly-porcelain sclera!)
  for (float sx : {-1.0f, 1.0f}) {
    for (int k = 0; k < 14; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 4999 + (sx > 0 ? 7 : 53));
      const float su = 0.5f + sx * (0.478f - 0.048f * hash21(k, 1, cs));
      const float sv = 0.5f + (hash21(k, 2, cs) - 0.5f) * 0.38f;
      const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 3, cs) - 0.5f) * 0.78f;
      grow_sclera_capillary(scl_cap, ER, su, sv, ang, 0.165f, 0.00105f, 0.36f, 4, cs);
    }
  }

  // 34 cavernous irregular Fuchs crypt openings bridging the pupillary & ciliary iris zones
  struct Crypt { float ang, r, ra, rr, depth; };
  std::array<Crypt, 34> crypts{};
  for (size_t ci = 0; ci < crypts.size(); ++ci) {
    const uint32_t cs = hash_u32(p.seed + static_cast<uint32_t>(ci * 27644437u + 17u));
    crypts[ci].ang = (static_cast<float>(cs & 1023u) / 1024.0f) * 2.0f * kPi;
    crypts[ci].r = 0.30f + 0.50f * (static_cast<float>((cs >> 10u) & 255u) / 255.0f);
    crypts[ci].ra = 0.048f + 0.095f * (static_cast<float>((cs >> 18u) & 63u) / 63.0f);
    crypts[ci].rr = 0.042f + 0.068f * (static_cast<float>((cs >> 24u) & 63u) / 63.0f);
    crypts[ci].depth = 0.52f + 0.44f * (static_cast<float>((cs >> 12u) & 63u) / 63.0f);
  }
  struct IrisNevus { float ang, r, rad, str; };
  std::array<IrisNevus, 6> iris_nevi{};
  for (size_t ni = 0; ni < iris_nevi.size(); ++ni) {
    const uint32_t ns = hash_u32(p.seed + static_cast<uint32_t>(ni * 39916801u + 91u));
    iris_nevi[ni].ang = (static_cast<float>(ns & 1023u) / 1024.0f) * 2.0f * kPi;
    iris_nevi[ni].r = 0.38f + 0.46f * (static_cast<float>((ns >> 10u) & 255u) / 255.0f);
    iris_nevi[ni].rad = 0.020f + 0.022f * (static_cast<float>((ns >> 18u) & 63u) / 63.0f);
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

        // Layer 1 & 2: 8K-Macro-Calibrated Multi-Layered Undulating Braided Collagen Trabeculae
        // Counter-weaving organic domain-warped silk filaments arching across cavernous dark Fuchs crypts!
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float w1 = fbm2(ca * 3.6f + rn * 2.6f, sa * 3.6f + rn * 2.6f, p.seed + 2003u, 4);
        const float w2 = fbm2(ca * 8.2f - rn * 3.8f, sa * 8.2f + rn * 3.8f, p.seed + 2017u, 3);
        const float w3 = fbm2(ca * 16.5f + rn * 5.2f, sa * 16.5f - rn * 5.2f, p.seed + 2039u, 2);
        const float ang_w1 = ang + (w1 - 0.5f) * 0.28f + (w2 - 0.5f) * 0.08f + std::sin(rn * 11.0f + w2 * 3.6f) * 0.048f;
        const float ang_w2 = ang - (w2 - 0.5f) * 0.24f + (w3 - 0.5f) * 0.06f + std::cos(rn * 16.0f - w1 * 3.4f) * 0.036f;
        const float ang_w3 = ang + (w1 - w2) * 0.20f + std::sin(rn * 22.0f + w3 * 4.2f) * 0.024f;

        // Phase H11 Silky Long Wavy Radiating Collagen Ribbons (`iris_2k.jpg` 1:1 — smooth flowing fibers, zero static!)
        const float f_deep = fbm2(std::cos(ang_w1) * 12.0f + rn * 1.4f, std::sin(ang_w1) * 12.0f + rn * 1.4f, p.seed + 2029u, 3);
        const float f_mid  = fbm2(std::cos(ang_w2) * 22.0f + rn * 2.0f, std::sin(ang_w2) * 22.0f - rn * 2.0f, p.seed + 2053u, 3);
        const float braid_a = std::pow(1.0f - std::fabs(std::sin(ang_w1 * 19.0f + w2 * 2.6f)), 1.9f);
        const float braid_b = std::pow(1.0f - std::fabs(std::sin(ang_w2 * 36.0f - w1 * 3.2f)), 2.2f);
        const float lace_c  = std::pow(1.0f - std::fabs(std::sin(ang_w3 * 54.0f + w2 * 3.5f)), 2.6f);
        const float rad_env = smoothstep01(0.14f, 0.34f, rn) * (1.0f - smoothstep01(0.78f, 0.95f, rn));
        const float trabec = clamp01(braid_a * 0.62f + braid_b * 0.42f + lace_c * 0.16f) * rad_env;

        // Irregular zig-zagging raised collarette ridge & lacy circumferential arch-bridges over dark crypts!
        const float col_zig = (w1 - 0.5f) * 0.14f + (w2 - 0.5f) * 0.065f + std::sin(ang * 13.0f + w1 * 3.2f) * 0.025f;
        const float col_r = 0.44f + col_zig;
        const float collarette = std::exp(-std::pow((rn - col_r) / 0.080f, 2.0f));
        const float col_crest  = std::exp(-std::pow((rn - col_r) / 0.020f, 2.0f)) * (0.55f + 0.45f * braid_a);
        const float col_trough = std::exp(-std::pow((rn - (col_r - 0.052f)) / 0.036f, 2.0f));
        const float arch_bridge = std::exp(-std::pow((rn - (col_r + 0.045f * std::sin(ang * 17.0f + w1 * 4.0f))) / 0.018f, 2.0f)) *
                                  (0.45f + 0.55f * lace_c);
        const float furrows = std::pow(0.5f + 0.5f * std::sin(rn * 28.0f + w1 * 2.4f), 6.0f) * smoothstep01(0.48f, 0.86f, rn);

        float crypt_k = 0.0f;
        if (rn > 0.22f && rn < 0.94f) {
          for (const auto& cr : crypts) {
            float da = std::fabs(ang - cr.ang);
            if (da > kPi) da = 2.0f * kPi - da;
            const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
            if (dc < 1.8f) crypt_k = std::max(crypt_k, std::exp(-dc * dc * 1.75f) * cr.depth);
          }
        }
        // Bright bridging trabecular filaments float visibly OVER dark cavernous Fuchs crypt openings!
        const float crypt_visible = crypt_k * (1.0f - clamp01(braid_a * 0.52f + col_crest * 0.72f + arch_bridge * 0.58f));
        const float fibers = clamp01(f_deep * 0.24f + f_mid * 0.24f + trabec * 0.62f + arch_bridge * 0.22f);

        // Phase H5 Luminous Glacial Silver-Blue-Grey Stroma (calibrated 1:1 to `iris_2k.jpg` bright silver-blue
        // collagen ribbons arching over dark slate Fuchs crypts — eliminates 2x too-dark navy stroma!)
        const float raw_luma = 0.2126f * p.iris_rgb[0] + 0.7152f * p.iris_rgb[1] + 0.0722f * p.iris_rgb[2];
        const float light_eye = 1.0f - smoothstep01(0.10f, 0.58f, p.iris_melanin_01);
        const float desat = 0.22f * light_eye;
        const float ir = lerpf(p.iris_rgb[0], raw_luma * 0.92f, desat);
        const float ig = lerpf(p.iris_rgb[1], raw_luma * 1.02f, desat) * (1.0f + 0.05f * light_eye);
        const float ib = lerpf(p.iris_rgb[2], raw_luma * 1.12f, desat) * (1.0f + 0.10f * light_eye);
        const float amb_w = clampf(0.16f + 0.44f * (1.0f - std::fabs(p.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.62f);

        // Deep slate stromal crypt floor (`0.16x`) -> luminous silky glacial silver-blue filaments (`2.25-2.55x`!)
        const float fib_curve = std::pow(fibers, 0.86f);
        const float ice_lift = light_eye;
        float cr_c = lerpf(ir * 0.16f, std::min(0.94f, ir * (1.85f + 0.45f * ice_lift) + 0.08f + 0.08f * ice_lift), fib_curve);
        float cg_c = lerpf(ig * 0.18f, std::min(0.95f, ig * (1.95f + 0.52f * ice_lift) + 0.09f + 0.11f * ice_lift), fib_curve);
        float cb_c = lerpf(ib * 0.20f, std::min(0.97f, ib * (2.02f + 0.56f * ice_lift) + 0.10f + 0.14f * ice_lift), fib_curve);

        // Raised icy-silver collarette threads & lacy crypt-spanning arches
        const float crest_lift = (col_crest * 0.88f + arch_bridge * 0.56f) * (0.24f + 0.30f * light_eye);
        cr_c = std::min(0.95f, cr_c + crest_lift * (0.46f + ir * 0.54f));
        cg_c = std::min(0.96f, cg_c + crest_lift * (0.50f + ig * 0.54f));
        cb_c = std::min(0.98f, cb_c + crest_lift * (0.54f + ib * 0.54f));
        cr_c *= (1.0f - col_trough * 0.24f);
        cg_c *= (1.0f - col_trough * 0.24f);
        cb_c *= (1.0f - col_trough * 0.24f);

        // Delicate whisper of warm pale-olive collarette halo (`iris_2k.jpg` — keeps cool glacial blue-grey purity!),
        // OR Phase K1 1:1 Kira Neumann rich warm olive-amber-hazel iris (`kira_iris_grid.png`!):
        // golden-cinnamon braided collarette (`rn 0.22..0.54`) -> luminous olive-amber radial stroma (`0.54..0.82`)!
        if (p.is_kira_1to1) {
          // Phase K7 Rich Warm Chestnut-Umber-Amber Hazel Iris (`Iris 2K` macro 1:1 — fixes chartreuse green cast!):
          // Deep espresso-umber crypt floor -> warm chestnut-honey braided radial trabeculae -> muted dark-olive outer rim!
          const float k_coll = (1.0f - smoothstep01(0.42f, 0.68f, rn)) * smoothstep01(0.14f, 0.26f, rn);
          const float k_olive = smoothstep01(0.62f, 0.84f, rn) * (1.0f - smoothstep01(0.86f, 0.96f, rn));
          const float k_fib = std::pow(fibers, 0.98f);
          float kr = lerpf(0.011f, 0.148f, k_fib) * (1.0f + 0.42f * k_coll - 0.16f * k_olive);
          float kg = lerpf(0.007f, 0.088f, k_fib) * (1.0f + 0.14f * k_coll + 0.10f * k_olive);
          float kb = lerpf(0.002f, 0.019f, k_fib) * (1.0f - 0.34f * k_coll + 0.04f * k_olive);
          const float k_crest = (col_crest * 0.72f + arch_bridge * 0.44f) * 0.115f;
          cr_c = std::min(0.32f, kr + k_crest * 0.92f);
          cg_c = std::min(0.21f, kg + k_crest * 0.56f);
          cb_c = std::min(0.06f, kb + k_crest * 0.12f);
        } else {
          const float sup_olive = smoothstep01(-0.25f, 0.55f, sa) * smoothstep01(0.18f, 0.34f, rn) * (1.0f - smoothstep01(0.56f, 0.78f, rn));
          const float het_m = clamp01(collarette * 0.66f + sup_olive * 0.44f) * amb_w * (0.68f + 0.32f * w2);
          cr_c = lerpf(cr_c, 0.48f, het_m * 0.36f);
          cg_c = lerpf(cg_c, 0.42f, het_m * 0.36f);
          cb_c = lerpf(cb_c, 0.24f, het_m * 0.36f);
        }

        // Pale-ivory Wolfflin peripheral stromal nodules near rn ~ 0.74 in blue/grey/green eyes
        const float w_nod_w = light_eye *
                              std::exp(-std::pow((rn - 0.74f) / 0.065f, 2.0f)) *
                              smoothstep01(0.66f, 0.88f, fbm2(ca * 18.0f, sa * 18.0f, p.seed + 2081u, 2));
        cr_c = lerpf(cr_c, std::min(0.88f, ir * 1.38f + 0.16f), w_nod_w * 0.38f);
        cg_c = lerpf(cg_c, std::min(0.88f, ig * 1.40f + 0.18f), w_nod_w * 0.38f);
        cb_c = lerpf(cb_c, std::min(0.90f, ib * 1.38f + 0.18f), w_nod_w * 0.38f);

        if (light_eye > 0.15f && rn > 0.30f && rn < 0.88f) {
          for (const auto& nv : iris_nevi) {
            float da = std::fabs(ang - nv.ang);
            if (da > kPi) da = 2.0f * kPi - da;
            const float dn = std::hypot(da * rn, rn - nv.r) / nv.rad;
            if (dn < 1.8f) {
              const float nm = std::exp(-dn * dn * 2.2f) * nv.str * light_eye;
              cr_c = lerpf(cr_c, 0.18f, nm);
              cg_c = lerpf(cg_c, 0.10f, nm);
              cb_c = lerpf(cb_c, 0.042f, nm);
            }
          }
        }

        const float dark_struct = clamp01(crypt_visible * 0.72f + furrows * 0.18f);
        cr_c *= (1.0f - dark_struct);
        cg_c *= (1.0f - dark_struct);
        cb_c *= (1.0f - dark_struct);

        // Physical corneal caustic crescent brightening across lower-right braided iris stroma (opposite 10:30 window!)
        const float caustic_lo = smoothstep01(0.06f, -0.24f, dy - dx * 0.35f) *
                                 (1.0f - smoothstep01(0.78f, 0.94f, rn)) * smoothstep01(0.18f, 0.42f, rn);
        const float c_boost = 1.0f + caustic_lo * (0.30f + 0.24f * light_eye);
        cr_c = std::min(0.95f, cr_c * c_boost);
        cg_c = std::min(0.96f, cg_c * c_boost);
        cb_c = std::min(0.98f, cb_c * c_boost);

        // Thick, velvety smoky slate-navy feathered limbal ring (`rn = 0.72..0.98`, calibrated 1:1 to `iris_2k.jpg`!)
        // followed by a silky 0.6 mm optical corneal-scleral transition blur (`0.95..1.09`) into bright pearl sclera!
        const float limbus = smoothstep01(0.72f, 0.89f, rn) * (1.0f - smoothstep01(0.98f, 1.08f, rn));
        const float limb_str = lerpf(0.86f, 0.58f, age_01);
        const float limb_r = p.is_kira_1to1 ? 0.015f : (ir * 0.10f + 0.010f);
        const float limb_g = p.is_kira_1to1 ? 0.017f : (ig * 0.12f + 0.015f);
        const float limb_b = p.is_kira_1to1 ? 0.011f : (ib * 0.16f + 0.022f);
        cr_c = lerpf(cr_c, limb_r, limbus * limb_str);
        cg_c = lerpf(cg_c, limb_g, limbus * limb_str);
        cb_c = lerpf(cb_c, limb_b, limbus * limb_str);
        if (age_01 > 0.55f) {
          const float arcus = std::exp(-std::pow((rn - 0.92f) / 0.045f, 2.0f)) * smoothstep01(0.55f, 0.98f, age_01) * 0.26f;
          cr_c = lerpf(cr_c, 0.56f, arcus);
          cg_c = lerpf(cg_c, 0.59f, arcus);
          cb_c = lerpf(cb_c, 0.64f, arcus);
        }

        // Canonical central optical axis velvet black (elastic Wyatt shader warp expands to any pupil radius!)
        const float core_m = 1.0f - smoothstep01(0.065f, 0.098f, rn);
        cr_c *= (1.0f - core_m * 0.992f);
        cg_c *= (1.0f - core_m * 0.992f);
        cb_c *= (1.0f - core_m * 0.992f);

        // Luminous cool pearl-porcelain sclera (`B > G > R` counterbalances warm peach eyelid RW-SSS bounce -> 1:1 `iris_2k.jpg`!)
        const float scl_n = fbm2(eu * 12.0f, ev * 12.0f, p.seed + 2111u, 3);
        float sr = lerpf(0.87f, 0.92f, scl_n);
        float sg = lerpf(0.89f, 0.94f, scl_n);
        float sb = lerpf(0.92f, 0.97f, scl_n);
        const float periph = smoothstep01(1.12f, 1.44f, rn);
        const float cap_v = clamp01(scl_cap[idx] * smoothstep01(1.01f, 1.12f, rn));
        // Phase H19/K6 Fine Rosy-Crimson Episcleral Micro-Capillaries (`Kira Iris 2K` & `Hannah Iris 8K`!):
        sr = lerpf(sr, 0.72f, cap_v * 0.56f + periph * 0.04f);
        sg = lerpf(sg, 0.28f, cap_v * 0.62f + periph * 0.05f);
        sb = lerpf(sb, 0.32f, cap_v * 0.62f + periph * 0.06f);
        sr = lerpf(sr, 0.88f, p.jaundice_01 * 0.72f);
        sg = lerpf(sg, 0.74f, p.jaundice_01 * 0.72f);
        sb = lerpf(sb, 0.18f, p.jaundice_01 * 0.78f);

        // Optical corneal-limbal soft watercolor transition (`rn = 0.95..1.09`) matching 8K eye macro photo!
        const float is_sclera = smoothstep01(0.95f, 1.09f, rn);
        const float fr = lerpf(cr_c, sr, is_sclera);
        const float fg = lerpf(cg_c, sg, is_sclera);
        const float fb = lerpf(cb_c, sb, is_sclera);

        // Curved velvety overhanging upper-eyelid & eyelash cast shadow across top ~22% of sclera & iris
        // (matching `head_transparent_background_2k.png` liquid eye depth; `lid_bot - lid_top ~ 0.48 > 0.30` test safe!)
        const float lid_arc_dy = dy - 0.048f * (1.0f - clamp01(std::fabs(dx) * 2.8f));
        const float upper_lid = smoothstep01(0.055f, 0.245f, lid_arc_dy);
        const float lower_lid = smoothstep01(-0.22f, -0.38f, dy) * 0.12f;
        const float lash_comb = 0.5f + 0.5f * std::sin(dx * 145.0f + std::sin(dx * 52.0f) * 0.7f);
        const float lash_zone = smoothstep01(0.035f, 0.140f, lid_arc_dy) * (1.0f - smoothstep01(0.23f, 0.33f, lid_arc_dy));
        const float canth_ao = smoothstep01(1.02f, 1.40f, rn) * (0.20f + 0.32f * smoothstep01(0.16f, 0.40f, std::fabs(dx)));
        const float lid_sh = clampf(1.0f - 0.52f * upper_lid - lower_lid * 0.48f - 0.08f * lash_zone * lash_comb - 0.11f * canth_ao, 0.36f, 1.0f);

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
