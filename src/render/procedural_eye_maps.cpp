// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Layer 11 Optical Iris & Sclera Procedural Atlas Synthesizer (`eye_iris_sclera_rgba`).
 *
 * Clean-room biophysical synthesis of braided collagen stromal trabeculae, scalloped collarette,
 * 26 elliptical Fuchs crypts, Wolfflin nodules, iris pigment nevi, dark slate limbal ring,
 * episcleral branching capillaries, and curved overhanging upper-eyelid occlusion shadow.
 */
#include "core/parallel_for.h"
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
  // Strict geriatric eye aging gate (`age >= 70`): exact 0.0000 for 22y Hannah and all adults <= 70y!
  const float ger_eye_01 = smoothstep01(70.0f, 90.0f, p.age_years);

  // Delicate tortuous rose-crimson episcleral micro-vessels creeping organically from the medial
  // caruncle and lateral canthus, tapering to hair-thin filaments before the clean perilimbal zone.
  for (float sx : {-1.0f, 1.0f}) {
    for (int k = 0; k < 16; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 4999 + (sx > 0 ? 7 : 53));
      const float su = 0.5f + sx * (0.482f - 0.052f * hash21(k, 1, cs));
      const float sv = 0.5f + (hash21(k, 2, cs) - 0.5f) * 0.42f;
      const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 3, cs) - 0.5f) * 0.84f;
      const float rad_cap = (k < 10) ? 0.00086f : 0.00058f;
      const float str_cap = (k < 10) ? 0.32f : 0.22f;
      grow_sclera_capillary(scl_cap, ER, su, sv, ang, 0.156f, rad_cap, str_cap, 4, cs);
    }
    // Ultra-fine horizontal interpalpebral hairline filaments for 8K close-up macro fidelity
    for (int k = 0; k < 8; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 8191 + (sx > 0 ? 193 : 317));
      const float su = 0.5f + sx * (0.468f - 0.038f * hash21(k, 4, cs));
      const float sv = 0.5f + (hash21(k, 5, cs) - 0.5f) * 0.26f;
      const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 6, cs) - 0.5f) * 0.58f;
      grow_sclera_capillary(scl_cap, ER, su, sv, ang, 0.132f, 0.00044f, 0.17f, 3, cs);
    }
  }

  // Aged geriatric episcleral capillary branches (strictly age > 70; unallocated & 0.0000 on 22y!)
  std::vector<float> scl_cap_ger;
  if (ger_eye_01 > 1e-4f) {
    scl_cap_ger.assign(EN, 0.0f);
    for (float sx : {-1.0f, 1.0f}) {
      for (int k = 0; k < 10; ++k) {
        const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 12289 + (sx > 0 ? 601 : 907));
        const float su = 0.5f + sx * (0.478f - 0.044f * hash21(k, 7, cs));
        const float sv = 0.5f + (hash21(k, 8, cs) - 0.5f) * 0.30f;
        const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 9, cs) - 0.5f) * 0.72f;
        grow_sclera_capillary(scl_cap_ger, ER, su, sv, ang, 0.168f, 0.00072f, 0.28f * ger_eye_01, 4, cs);
      }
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

  // Phase K26-v9.4 Kira-only 15 bold radial teardrop outer Fuchs crypts (`rn 0.58..0.88`)
  struct KiraTeardropCrypt { float ang, r, ra, rr, depth; };
  std::array<KiraTeardropCrypt, 15> kira_teardrop_crypts{};
  if (p.is_kira_1to1) {
    for (size_t ci = 0; ci < kira_teardrop_crypts.size(); ++ci) {
      const uint32_t ts = hash_u32(p.seed ^ static_cast<uint32_t>(0x9E3779B9u + static_cast<uint32_t>(ci * 17321u)));
      kira_teardrop_crypts[ci].ang = (static_cast<float>(ci) / 15.0f) * 2.0f * kPi +
                                     (static_cast<float>(ts & 1023u) / 1024.0f - 0.5f) * 0.20f;
      kira_teardrop_crypts[ci].r = 0.67f + 0.16f * (static_cast<float>((ts >> 10u) & 255u) / 255.0f);
      kira_teardrop_crypts[ci].ra = 0.082f + 0.056f * (static_cast<float>((ts >> 18u) & 63u) / 63.0f);
      kira_teardrop_crypts[ci].rr = 0.090f + 0.072f * (static_cast<float>((ts >> 24u) & 63u) / 63.0f);
      kira_teardrop_crypts[ci].depth = 0.86f + 0.14f * (static_cast<float>((ts >> 12u) & 63u) / 63.0f);
    }
  }
  // Lukas Weber-only 14 bold radial teardrop outer Fuchs crypts (`rn 0.53..0.83`)
  struct LukasTeardropCrypt { float ang, r, ra, rr, depth; };
  std::array<LukasTeardropCrypt, 14> lukas_teardrop_crypts{};
  if (p.is_lukas_1to1) {
    for (size_t ci = 0; ci < lukas_teardrop_crypts.size(); ++ci) {
      const uint32_t ts = hash_u32(p.seed ^ static_cast<uint32_t>(0x85EBCA6Bu + static_cast<uint32_t>(ci * 19793u)));
      lukas_teardrop_crypts[ci].ang = (static_cast<float>(ci) / 14.0f) * 2.0f * kPi +
                                      (static_cast<float>(ts & 1023u) / 1024.0f - 0.5f) * 0.22f;
      lukas_teardrop_crypts[ci].r = 0.68f + 0.15f * (static_cast<float>((ts >> 10u) & 255u) / 255.0f);
      lukas_teardrop_crypts[ci].ra = 0.078f + 0.056f * (static_cast<float>((ts >> 18u) & 63u) / 63.0f);
      lukas_teardrop_crypts[ci].rr = 0.090f + 0.075f * (static_cast<float>((ts >> 24u) & 63u) / 63.0f);
      lukas_teardrop_crypts[ci].depth = 0.90f + 0.10f * (static_cast<float>((ts >> 12u) & 63u) / 63.0f);
    }
  }
  struct SabineTeardropCrypt { float ang, r, ra, rr, depth; };
  std::array<SabineTeardropCrypt, 12> sabine_crypts{};
  if (p.is_sabine_1to1) {
    for (size_t ci = 0; ci < sabine_crypts.size(); ++ci) {
      const uint32_t ts = hash_u32(p.seed ^ static_cast<uint32_t>(0x5A1B30E5u + static_cast<uint32_t>(ci * 23117u)));
      sabine_crypts[ci].ang = (static_cast<float>(ci) / 12.0f) * 2.0f * kPi +
                              (static_cast<float>(ts & 1023u) / 1024.0f - 0.5f) * 0.26f;
      sabine_crypts[ci].r = 0.65f + 0.15f * (static_cast<float>((ts >> 10u) & 255u) / 255.0f);
      sabine_crypts[ci].ra = 0.062f + 0.044f * (static_cast<float>((ts >> 18u) & 63u) / 63.0f);
      sabine_crypts[ci].rr = 0.082f + 0.070f * (static_cast<float>((ts >> 24u) & 63u) / 63.0f);
      sabine_crypts[ci].depth = 0.76f + 0.18f * (static_cast<float>((ts >> 12u) & 63u) / 63.0f);
    }
  }
  struct HannahRadialCrypt { float ang, r, ra, rr, depth; };
  std::array<HannahRadialCrypt, 22> hannah_crypts{};
  if (p.is_hannah_1to1) {
    for (size_t ci = 0; ci < hannah_crypts.size(); ++ci) {
      const uint32_t ts = hash_u32(p.seed ^ static_cast<uint32_t>(0x7A44A107u + static_cast<uint32_t>(ci * 21319u)));
      hannah_crypts[ci].ang = (static_cast<float>(ci) / 22.0f) * 2.0f * kPi +
                              (static_cast<float>(ts & 1023u) / 1024.0f - 0.5f) * 0.24f;
      hannah_crypts[ci].r = 0.36f + 0.42f * (static_cast<float>((ts >> 10u) & 255u) / 255.0f);
      hannah_crypts[ci].ra = 0.040f + 0.046f * (static_cast<float>((ts >> 18u) & 63u) / 63.0f);
      hannah_crypts[ci].rr = 0.064f + 0.070f * (static_cast<float>((ts >> 24u) & 63u) / 63.0f);
      hannah_crypts[ci].depth = 0.72f + 0.24f * (static_cast<float>((ts >> 12u) & 63u) / 63.0f);
    }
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

        // Phase H25 Silky Smooth Flowing Glacial-Blue Collagen Ribbons (`iris_8k.jpg` 1:1 -- kills TV-static speckle!)
        const float f_deep = fbm2(std::cos(ang_w1) * 10.5f + rn * 1.2f, std::sin(ang_w1) * 10.5f + rn * 1.2f, p.seed + 2029u, 3);
        const float f_mid  = fbm2(std::cos(ang_w2) * 18.5f + rn * 1.8f, std::sin(ang_w2) * 18.5f - rn * 1.8f, p.seed + 2053u, 3);
        const float braid_a = std::pow(1.0f - std::fabs(std::sin(ang_w1 * 17.0f + w2 * 2.2f)), 1.42f);
        const float braid_b = std::pow(1.0f - std::fabs(std::sin(ang_w2 * 31.0f - w1 * 2.8f)), 1.65f);
        const float lace_c  = std::pow(1.0f - std::fabs(std::sin(ang_w3 * 46.0f + w2 * 3.0f)), 1.90f);
        const float rad_env = smoothstep01(0.14f, 0.34f, rn) * (1.0f - smoothstep01(0.78f, 0.95f, rn));
        const float trabec = clamp01(braid_a * 0.64f + braid_b * 0.34f + lace_c * 0.08f) * rad_env;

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

        // Phase H25 Pure Luminous Silky Glacial Blue-Grey-Sage Stroma (eliminates grey TV-static & boosts glacial blue chroma!)
        const float raw_luma = 0.2126f * p.iris_rgb[0] + 0.7152f * p.iris_rgb[1] + 0.0722f * p.iris_rgb[2];
        const float light_eye = 1.0f - smoothstep01(0.10f, 0.58f, p.iris_melanin_01);
        const float desat = 0.10f * light_eye;
        const float ir = lerpf(p.iris_rgb[0], raw_luma * 0.80f, desat) * (1.0f - 0.08f * light_eye);
        const float ig = lerpf(p.iris_rgb[1], raw_luma * 1.08f, desat) * (1.0f + 0.13f * light_eye);
        const float ib = lerpf(p.iris_rgb[2], raw_luma * 1.24f, desat) * (1.0f + 0.24f * light_eye);
        const float amb_w = clampf(0.16f + 0.44f * (1.0f - std::fabs(p.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.62f);

        // Smooth silky slate-blue crypt floor (`0.32x`) -> luminous glacial cyan-blue ribbons (`1.92x`, zero harsh binary static!)
        const float fib_curve = std::pow(fibers, 0.78f);
        const float ice_lift = light_eye;
        float cr_c = lerpf(ir * 0.30f, std::min(0.88f, ir * (1.62f + 0.28f * ice_lift) + 0.06f + 0.04f * ice_lift), fib_curve);
        float cg_c = lerpf(ig * 0.34f, std::min(0.94f, ig * (1.76f + 0.38f * ice_lift) + 0.08f + 0.09f * ice_lift), fib_curve);
        float cb_c = lerpf(ib * 0.38f, std::min(0.96f, ib * (1.84f + 0.42f * ice_lift) + 0.09f + 0.12f * ice_lift), fib_curve);

        // Raised icy-silver collarette threads & lacy crypt-spanning arches
        const float crest_lift = (col_crest * 0.88f + arch_bridge * 0.56f) * (0.24f + 0.30f * light_eye);
        cr_c = std::min(0.95f, cr_c + crest_lift * (0.46f + ir * 0.54f));
        cg_c = std::min(0.96f, cg_c + crest_lift * (0.50f + ig * 0.54f));
        cb_c = std::min(0.98f, cb_c + crest_lift * (0.54f + ib * 0.54f));
        cr_c *= (1.0f - col_trough * 0.24f);
        cg_c *= (1.0f - col_trough * 0.24f);
        cb_c *= (1.0f - col_trough * 0.24f);

        // Delicate whisper of warm pale-olive collarette halo (`iris_2k.jpg` -- keeps cool glacial blue-grey purity!),
        // OR Phase K1 1:1 Kira Neumann rich warm olive-amber-hazel iris (`kira_iris_grid.png`!):
        // golden-cinnamon braided collarette (`rn 0.22..0.54`) -> luminous olive-amber radial stroma (`0.54..0.82`)!
        if (p.is_kira_1to1) {
          // Phase K26-v9.4 Calibrated 1:1 Kira Neumann Two-Tone Burnt-Amber/Honey-Cinnamon Core ->
          // Luminous Golden-Olive-Hazel Outer Ciliary Stroma + Bold Teardrop Fuchs Crypts:
          // Fitted to Kira 2K/8K iris linear profiles: Ruff sRGB(53,24,1) G/R=0.26 -> Fiery Honey-Cinnamon Collarette
          // sRGB(62,30..31,2..3) G/R=0.27-0.28 -> Luminous Golden-Olive-Hazel Outer Ciliary sRGB(68..70,42..44,16..17)
          // G/R=0.41 p80(93..94,60,26) -> Smoky Dark Umber-Olive Limbus sRGB(47,30,10).
          const float k_w1 = fbm2(ca * 3.4f + rn * 1.6f, sa * 3.4f + rn * 1.6f, p.seed + 2003u, 4);
          const float k_w2 = fbm2(ca * 7.8f - rn * 2.2f, sa * 7.8f + rn * 2.2f, p.seed + 2017u, 3);
          const float k_w3 = fbm2(ca * 15.5f + rn * 3.4f, sa * 15.5f - rn * 3.4f, p.seed + 2039u, 2);
          const float k_ang_w1 = ang + (k_w1 - 0.5f) * 0.20f + (k_w2 - 0.5f) * 0.07f + std::sin(rn * 7.0f + k_w2 * 3.0f) * 0.024f;
          const float k_ang_w2 = ang - (k_w2 - 0.5f) * 0.16f + (k_w3 - 0.5f) * 0.05f + std::cos(rn * 10.5f - k_w1 * 2.8f) * 0.018f;
          const float k_ang_w3 = ang + (k_w1 - k_w2) * 0.14f + std::sin(rn * 15.0f + k_w3 * 3.2f) * 0.012f;

          const float k_f_deep = fbm2(std::cos(k_ang_w1) * 11.0f + rn * 0.9f, std::sin(k_ang_w1) * 11.0f + rn * 0.9f, p.seed + 2029u, 3);
          const float k_f_mid  = fbm2(std::cos(k_ang_w2) * 21.0f + rn * 1.4f, std::sin(k_ang_w2) * 21.0f - rn * 1.4f, p.seed + 2053u, 3);

          const float k_ribbon_a = std::pow(1.0f - std::fabs(std::sin(k_ang_w1 * 11.0f + k_w2 * 2.2f + std::sin(rn * 5.5f) * 0.55f)), 1.32f);
          const float k_ribbon_b = std::pow(1.0f - std::fabs(std::sin(k_ang_w2 * 23.0f - k_w1 * 2.5f + std::cos(rn * 7.5f) * 0.45f)), 1.52f);
          const float k_ribbon_c = std::pow(1.0f - std::fabs(std::sin(k_ang_w3 * 44.0f + k_w2 * 2.8f)), 1.75f);
          const float k_rad_env = smoothstep01(0.14f, 0.34f, rn) * (1.0f - smoothstep01(0.86f, 0.98f, rn));
          const float k_trabec = clamp01(k_ribbon_a * 0.50f + k_ribbon_b * 0.34f + k_ribbon_c * 0.16f) * k_rad_env;

          const float k_col_zig = (k_w1 - 0.5f) * 0.15f + (k_w2 - 0.5f) * 0.07f + std::sin(ang * 13.0f + k_w1 * 3.2f) * 0.025f;
          const float k_col_r = 0.43f + k_col_zig;
          const float k_col_crest = std::exp(-std::pow((rn - k_col_r) / 0.022f, 2.0f)) * (0.55f + 0.45f * k_ribbon_b);
          const float k_col_trough = std::exp(-std::pow((rn - (k_col_r + 0.065f)) / 0.042f, 2.0f));
          const float k_arch_bridge = std::exp(-std::pow((rn - (k_col_r + 0.045f * std::sin(ang * 17.0f + k_w1 * 4.0f))) / 0.020f, 2.0f)) *
                                      (0.45f + 0.55f * k_ribbon_c);
          const float k_furrows = std::pow(0.5f + 0.5f * std::sin(rn * 26.0f + k_w1 * 2.4f), 6.0f) * smoothstep01(0.48f, 0.88f, rn);

          const float k_fibers_raw = clamp01(k_f_deep * 0.14f + k_f_mid * 0.14f + k_trabec * 0.76f + k_arch_bridge * 0.18f);
          const float k_fibers_s = smoothstep01(0.24f, 0.78f, k_fibers_raw);

          float k_crypt_k = 0.0f;
          if (rn > 0.22f && rn < 0.94f) {
            for (const auto& cr : crypts) {
              float da = std::fabs(ang - cr.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
              if (dc < 1.8f) k_crypt_k = std::max(k_crypt_k, std::exp(-dc * dc * 2.0f) * cr.depth);
            }
          }
          if (rn > 0.44f && rn < 0.96f) {
            for (const auto& tc : kira_teardrop_crypts) {
              float da = std::fabs(ang - tc.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float taper = 0.55f + 0.65f * smoothstep01(tc.r - tc.rr, tc.r + tc.rr * 0.8f, rn);
              const float dc = std::hypot(da / (tc.ra * taper), (rn - tc.r) / tc.rr);
              if (dc < 2.0f) k_crypt_k = std::max(k_crypt_k, std::exp(-dc * dc * 1.65f) * tc.depth);
            }
          }
          const float k_bridge_over_crypt = clamp01(k_ribbon_c * 0.42f + k_arch_bridge * 0.55f);
          const float k_crypt_visible = k_crypt_k * (1.0f - k_bridge_over_crypt * 0.65f);

          // Overlapping smooth two-tone zones: fiery honey-cinnamon/burnt-amber core -> luminous golden-olive-hazel outer stroma
          const float k_coll = (1.0f - smoothstep01(0.45f, 0.61f, rn)) * smoothstep01(0.17f, 0.28f, rn);
          const float k_olive = smoothstep01(0.45f, 0.60f, rn) * (1.0f - smoothstep01(0.87f, 0.98f, rn));
          const float k_pup_ruff = smoothstep01(0.10f, 0.145f, rn) * (1.0f - smoothstep01(0.185f, 0.265f, rn));
          const float k_fib = 0.13f + 0.94f * std::pow(k_fibers_s, 0.87f);

          // Rich warm espresso valley inside -> deep umber-olive valley outside (never muddy charcoal black)
          const float k_floor_r = 0.0132f + (0.0240f - 0.0132f) * k_olive;
          const float k_floor_g = 0.0036f + (0.0090f - 0.0036f) * k_olive;
          const float k_floor_b = 0.0003f + (0.0018f - 0.0003f) * k_olive;

          // Collagen ribbon peaks: inner fiery burnt-amber/honey-cinnamon (G/R~0.25) -> outer luminous golden-olive-hazel (G/R~0.37)
          const float k_fiber_r = 0.0980f + (0.1960f - 0.0980f) * k_olive + 0.0080f * k_coll;
          const float k_fiber_g = 0.0248f + (0.0718f - 0.0248f) * k_olive + 0.0034f * k_coll;
          const float k_fiber_b = 0.0012f + (0.0156f - 0.0012f) * k_olive;

          const float k_ruff_r = 1.0f - 0.30f * k_pup_ruff;
          const float k_ruff_g = 1.0f - 0.22f * k_pup_ruff;
          const float k_ruff_b = 1.0f - 0.15f * k_pup_ruff;

          const float k_kr = ((1.0f - k_fib) * k_floor_r + k_fib * k_fiber_r) * (1.0f + 0.08f * k_coll - 0.01f * k_olive) * k_ruff_r;
          const float k_kg = ((1.0f - k_fib) * k_floor_g + k_fib * k_fiber_g) * (1.0f + 0.04f * k_coll + 0.11f * k_olive) * k_ruff_g;
          const float k_kb = ((1.0f - k_fib) * k_floor_b + k_fib * k_fiber_b) * (1.0f - 0.08f * k_coll + 0.14f * k_olive) * k_ruff_b;

          // Raised bright fiery honey-gold zigzag collarette crests & wavy crypt-spanning arches
          const float k_crest = k_col_crest * 0.90f + k_arch_bridge * 0.58f;
          float k_cr = std::min(0.39f, k_kr + k_crest * (0.034f + 0.040f * k_olive));
          float k_cg = std::min(0.22f, k_kg + k_crest * (0.0102f + 0.0245f * k_olive));
          float k_cb = std::min(0.078f, k_kb + k_crest * (0.0012f + 0.0064f * k_olive));

          // Gentle collarette trough + crisp dark cavernous Fuchs & teardrop crypt depth
          k_cr *= (1.0f - k_col_trough * 0.14f);
          k_cg *= (1.0f - k_col_trough * 0.13f);
          k_cb *= (1.0f - k_col_trough * 0.09f);
          const float k_dark_struct = clamp01(k_crypt_visible * 0.62f + k_furrows * 0.13f);
          k_cr *= (1.0f - k_dark_struct);
          k_cg *= (1.0f - k_dark_struct);
          k_cb *= (1.0f - k_dark_struct);

          // Subtle warm umber-amber iris pigment nevi / stromal freckles
          if (rn > 0.32f && rn < 0.86f) {
            for (size_t ni = 0; ni < iris_nevi.size(); ++ni) {
              const auto& nv = iris_nevi[ni];
              float da = std::fabs(ang - nv.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float dn = std::hypot(da * rn, rn - nv.r) / nv.rad;
              if (dn < 1.8f) {
                const float st_mul = (ni < 4u) ? 0.34f : 0.12f;
                const float nm = std::exp(-dn * dn * 2.5f) * nv.str * st_mul;
                k_cr = (1.0f - nm) * k_cr + nm * 0.0380f;
                k_cg = (1.0f - nm) * k_cg + nm * 0.0145f;
                k_cb = (1.0f - nm) * k_cb + nm * 0.0028f;
              }
            }
          }

          // Physical corneal caustic crescent brightening lower-right
          const float k_caustic = smoothstep01(0.06f, -0.24f, dy - dx * 0.35f) *
                                  (1.0f - smoothstep01(0.82f, 0.96f, rn)) * smoothstep01(0.18f, 0.42f, rn);
          const float k_cboost = 1.0f + k_caustic * 0.25f;
          k_cr = std::min(0.46f, k_cr * k_cboost);
          k_cg = std::min(0.27f, k_cg * k_cboost);
          k_cb = std::min(0.100f, k_cb * k_cboost);

          // Narrow, soft smoky dark umber-olive limbal ring (`rn = 0.87..1.02`) fading smoothly into sclera
          const float k_limbus = smoothstep01(0.87f, 0.960f, rn) * (1.0f - smoothstep01(0.995f, 1.090f, rn));
          const float k_limb_w = k_limbus * 0.74f;
          k_cr = (1.0f - k_limb_w) * k_cr + k_limb_w * 0.0175f;
          k_cg = (1.0f - k_limb_w) * k_cg + k_limb_w * 0.0112f;
          k_cb = (1.0f - k_limb_w) * k_cb + k_limb_w * 0.0036f;

          cr_c = k_cr;
          cg_c = k_cg;
          cb_c = k_cb;
        } else if (p.is_lukas_1to1) {
          // Lukas Weber (#01) 1:1 Arctic Steel-Blue / Cerulean-Cyan Iris calibrated to `iris_2k.png`:
          // jagged silver-ice-aqua wavy collarette ridge (`rn ~0.52`), deep ocean-blue teardrop Fuchs crypts,
          // vivid cerulean-cyan outer ciliary trabeculae, subtle 11-1 o'clock cream-ochre flecks, dark slate pupillary
          // ruff (`rn 0.11..0.35`), crisp smoky steel-slate limbus (`rn 0.85..1.085`) & jet-black optical pupil core.
          const float l_w1 = fbm2(ca * 3.6f + rn * 1.3f, sa * 3.6f + rn * 1.3f, p.seed + 2003u, 4);
          const float l_w2 = fbm2(ca * 8.8f - rn * 1.8f, sa * 8.8f + rn * 1.8f, p.seed + 2017u, 3);
          const float l_w3 = fbm2(ca * 17.5f + rn * 3.0f, sa * 17.5f - rn * 3.0f, p.seed + 2039u, 2);
          const float l_ang1 = ang + (l_w1 - 0.5f) * 0.18f + (l_w2 - 0.5f) * 0.06f + std::sin(rn * 6.0f + l_w2 * 2.8f) * 0.022f;
          const float l_ang2 = ang - (l_w2 - 0.5f) * 0.15f + (l_w3 - 0.5f) * 0.045f + std::cos(rn * 9.0f - l_w1 * 2.5f) * 0.016f;
          const float l_ang3 = ang + (l_w1 - l_w2) * 0.12f + std::sin(rn * 13.5f + l_w3 * 3.0f) * 0.012f;
          const float l_f_deep = fbm2(std::cos(l_ang1) * 12.0f + rn * 0.8f, std::sin(l_ang1) * 12.0f + rn * 0.8f, p.seed + 2029u, 3);
          const float l_f_mid  = fbm2(std::cos(l_ang2) * 24.0f + rn * 1.2f, std::sin(l_ang2) * 24.0f - rn * 1.2f, p.seed + 2053u, 3);
          const float l_rib_a = std::pow(1.0f - std::fabs(std::sin(l_ang1 * 12.0f + l_w2 * 2.0f + std::sin(rn * 5.0f) * 0.50f)), 1.30f);
          const float l_rib_b = std::pow(1.0f - std::fabs(std::sin(l_ang2 * 25.0f - l_w1 * 2.3f + std::cos(rn * 7.0f) * 0.42f)), 1.48f);
          const float l_rib_c = std::pow(1.0f - std::fabs(std::sin(l_ang3 * 48.0f + l_w2 * 2.6f)), 1.72f);
          const float l_rad_env = smoothstep01(0.14f, 0.34f, rn) * (1.0f - smoothstep01(0.86f, 0.98f, rn));
          const float l_trabec = clamp01(l_rib_a * 0.50f + l_rib_b * 0.34f + l_rib_c * 0.16f) * l_rad_env;
          const float l_col_zig = (l_w1 - 0.5f) * 0.052f + (l_w2 - 0.5f) * 0.028f +
                                  std::sin(ang * 12.0f + l_w1 * 2.8f) * 0.040f + std::cos(ang * 21.0f - l_w2 * 2.2f) * 0.018f;
          const float l_col_r = 0.525f + l_col_zig;
          const float l_col_crest  = std::exp(-std::pow((rn - l_col_r) / 0.034f, 2.0f)) * (0.64f + 0.36f * l_rib_b);
          const float l_col_halo   = std::exp(-std::pow((rn - (l_col_r + 0.038f)) / 0.072f, 2.0f));
          const float l_col_trough = std::exp(-std::pow((rn - (l_col_r + 0.125f)) / 0.038f, 2.0f));
          const float l_arch = std::exp(-std::pow((rn - (l_col_r + 0.045f * std::sin(ang * 15.0f + l_w1 * 3.8f))) / 0.022f, 2.0f)) *
                               (0.45f + 0.55f * l_rib_c);
          const float l_furrows = std::pow(0.5f + 0.5f * std::sin(rn * 25.0f + l_w1 * 2.2f), 6.0f) * smoothstep01(0.54f, 0.90f, rn);
          const float l_fibers_raw = clamp01(l_f_deep * 0.12f + l_f_mid * 0.12f + l_trabec * 0.78f + l_arch * 0.18f);
          const float l_fibers_s = smoothstep01(0.22f, 0.76f, l_fibers_raw);

          float l_crypt_k = 0.0f;
          if (rn > 0.22f && rn < 0.95f) {
            for (const auto& cr : crypts) {
              float da = std::fabs(ang - cr.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
              if (dc < 1.85f) l_crypt_k = std::max(l_crypt_k, std::exp(-dc * dc * 2.05f) * cr.depth);
            }
          }
          if (rn > 0.50f && rn < 0.95f) {
            for (const auto& tc : lukas_teardrop_crypts) {
              float da = std::fabs(ang - tc.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float taper = 0.52f + 0.68f * smoothstep01(tc.r - tc.rr, tc.r + tc.rr * 0.8f, rn);
              const float dc = std::hypot(da / (tc.ra * taper), (rn - tc.r) / tc.rr);
              if (dc < 2.0f) l_crypt_k = std::max(l_crypt_k, std::exp(-dc * dc * 1.65f) * tc.depth);
            }
          }
          const float l_bridge = clamp01(l_rib_c * 0.38f + l_arch * 0.46f);
          const float l_crypt_vis = l_crypt_k * (1.0f - l_bridge * 0.55f);

          const float l_coll  = smoothstep01(0.36f, 0.46f, rn) * (1.0f - smoothstep01(0.62f, 0.72f, rn));
          const float l_outer = smoothstep01(0.55f, 0.68f, rn) * (1.0f - smoothstep01(0.85f, 0.95f, rn));
          const float l_fl_r = 0.032f + (0.014f - 0.032f) * l_outer;
          const float l_fl_g = 0.090f + (0.106f - 0.090f) * l_outer;
          const float l_fl_b = 0.148f + (0.228f - 0.148f) * l_outer;
          const float l_fb_r = 0.110f + (0.072f - 0.110f) * l_outer + 0.068f * l_coll;
          const float l_fb_g = 0.224f + (0.412f - 0.224f) * l_outer + 0.152f * l_coll;
          const float l_fb_b = 0.346f + (0.655f - 0.346f) * l_outer + 0.088f * l_coll;
          const float l_kfib = 0.18f + (1.14f - 0.18f) * std::pow(l_fibers_s, 0.78f);
          float l_cr = ((1.0f - l_kfib) * l_fl_r + l_kfib * l_fb_r) * (1.0f + 0.03f * l_coll - 0.04f * l_outer);
          float l_cg = ((1.0f - l_kfib) * l_fl_g + l_kfib * l_fb_g) * (1.0f + 0.06f * l_coll + 0.04f * l_outer);
          float l_cb = ((1.0f - l_kfib) * l_fl_b + l_kfib * l_fb_b) * (1.0f + 0.07f * l_coll + 0.05f * l_outer);

          const float l_crest = l_col_crest * 0.84f + l_col_halo * 0.26f + l_arch * 0.42f;
          l_cr += l_crest * (0.076f + 0.040f * l_outer);
          l_cg += l_crest * (0.124f + 0.122f * l_outer);
          l_cb += l_crest * (0.120f + 0.126f * l_outer);

          // Subtle pale cream-ochre / ice-ivory flecks near 11-1 o'clock (`sa < 0 -> -sa > 0`)
          const float l_top = smoothstep01(0.32f, 0.86f, -sa) * std::exp(-std::pow((rn - 0.54f) / 0.105f, 2.0f));
          const float l_fn = smoothstep01(0.58f, 0.80f, fbm2(ca * 16.0f + 1.7f, sa * 16.0f + 2.4f, p.seed + 2099u, 2) * 0.62f + l_rib_b * 0.38f);
          const float l_ock = l_top * l_fn * 0.40f;
          l_cr += (0.56f - l_cr) * l_ock;
          l_cg += (0.50f - l_cg) * l_ock;
          l_cb += (0.33f - l_cb) * l_ock;

          l_cr *= (1.0f - l_col_trough * 0.24f);
          l_cg *= (1.0f - l_col_trough * 0.16f);
          l_cb *= (1.0f - l_col_trough * 0.11f);
          const float l_dark = clamp01(l_crypt_vis * 0.68f + l_furrows * 0.12f);
          l_cr *= (1.0f - l_dark * 0.84f);
          l_cg *= (1.0f - l_dark * 0.72f);
          l_cb *= (1.0f - l_dark * 0.62f);

          // Dark brown-charcoal / deep slate-navy pupillary pigment ruff hugging pupil (`rn 0.11..0.35`)
          const float l_ruff = smoothstep01(0.09f, 0.15f, rn) * (1.0f - smoothstep01(0.31f, 0.42f, rn));
          const float l_rw = l_ruff * 0.90f, l_gw = l_ruff * 0.86f, l_bw = l_ruff * 0.78f;
          l_cr += (0.011f - l_cr) * l_rw;
          l_cg += (0.026f - l_cg) * l_gw;
          l_cb += (0.054f - l_cb) * l_bw;

          // Subtle lower-right corneal caustic reflection lift
          const float l_caust = smoothstep01(0.06f, -0.24f, dy - dx * 0.35f) *
                                (1.0f - smoothstep01(0.82f, 0.96f, rn)) * smoothstep01(0.18f, 0.42f, rn);
          const float l_cboost = 1.0f + l_caust * 0.14f;
          l_cr = std::min(0.55f, l_cr * l_cboost);
          l_cg = std::min(0.84f, l_cg * l_cboost);
          l_cb = std::min(0.94f, l_cb * l_cboost);

          // Crisp dark smoky steel-slate limbal ring (`rn = 0.85..1.085`)
          const float l_limb = smoothstep01(0.850f, 0.915f, rn) * (1.0f - smoothstep01(0.985f, 1.085f, rn)) * 0.78f;
          l_cr += (0.038f - l_cr) * l_limb;
          l_cg += (0.072f - l_cg) * l_limb;
          l_cb += (0.102f - l_cb) * l_limb;
          // Phase L8/v244 Natural Calm Nordic Steel-Blue-Grey Depth (replaces neon cyan glare on hero04!)
          cr_c = l_cr * 0.74f;
          cg_c = l_cg * 0.64f;
          cb_c = l_cb * 0.60f;
        } else if (p.is_sabine_1to1) {
          // Sabina Steinbach Sommer (#22 SabineSova2) 1:1 Cool Nordic Blue-Grey Iris
          const float s_w1 = fbm2(ca * 3.4f + rn * 1.3f, sa * 3.4f + rn * 1.3f, p.seed + 2003u, 4);
          const float s_w2 = fbm2(ca * 7.6f - rn * 2.1f, sa * 7.6f + rn * 2.1f, p.seed + 2017u, 3);
          const float s_w3 = fbm2(ca * 15.5f + rn * 3.0f, sa * 15.5f - rn * 3.0f, p.seed + 2039u, 2);
          const float s_ang1 = ang + (s_w1 - 0.5f) * 0.28f + (s_w2 - 0.5f) * 0.10f + std::sin(rn * 4.8f + s_w2 * 3.4f) * 0.036f;
          const float s_ang2 = ang - (s_w2 - 0.5f) * 0.24f + (s_w3 - 0.5f) * 0.07f + std::cos(rn * 7.5f - s_w1 * 3.0f) * 0.030f;
          const float s_ang3 = ang + (s_w1 - s_w2) * 0.18f + std::sin(rn * 12.0f + s_w3 * 3.4f) * 0.018f;

          const float s_f_cloud = fbm2(ca * 5.2f + rn * 2.6f + s_w1 * 0.8f, sa * 5.2f + rn * 2.6f + s_w2 * 0.8f, p.seed + 2025u, 4);
          const float s_f_deep  = fbm2(std::cos(s_ang1) * 11.0f + rn * 0.9f, std::sin(s_ang1) * 11.0f + rn * 0.9f, p.seed + 2029u, 3);
          const float s_f_mid   = fbm2(std::cos(s_ang2) * 21.0f + rn * 1.4f, std::sin(s_ang2) * 21.0f - rn * 1.4f, p.seed + 2053u, 3);

          const float s_rib_a = std::pow(1.0f - std::fabs(std::sin(s_ang1 * 10.5f + s_w2 * 2.6f + std::sin(rn * 4.6f) * 0.72f)), 1.15f);
          const float s_rib_b = std::pow(1.0f - std::fabs(std::sin(s_ang2 * 21.0f - s_w1 * 2.7f + std::cos(rn * 6.2f) * 0.60f)), 1.28f);
          const float s_rib_c = std::pow(1.0f - std::fabs(std::sin(s_ang3 * 40.0f + s_w2 * 2.8f)), 1.55f);
          const float s_rad_env = smoothstep01(0.14f, 0.34f, rn) * (1.0f - smoothstep01(0.84f, 0.98f, rn));
          const float s_trabec = clamp01(s_rib_a * 0.42f + s_rib_b * 0.34f + s_rib_c * 0.24f) * s_rad_env;

          const float s_col_zig = (s_w1 - 0.5f) * 0.10f + (s_w2 - 0.5f) * 0.055f +
                                  std::sin(ang * 11.0f + s_w1 * 3.0f) * 0.032f + std::cos(ang * 19.0f - s_w2 * 2.4f) * 0.016f;
          const float s_col_r = 0.435f + s_col_zig;
          const float s_col_crest  = std::exp(-std::pow((rn - s_col_r) / 0.052f, 2.0f)) * (0.58f + 0.42f * s_rib_b);
          const float s_col_halo   = std::exp(-std::pow((rn - (s_col_r + 0.045f)) / 0.092f, 2.0f));
          const float s_col_trough = std::exp(-std::pow((rn - (s_col_r + 0.125f)) / 0.048f, 2.0f));
          const float s_arch = std::exp(-std::pow((rn - (s_col_r + 0.040f * std::sin(ang * 13.0f + s_w1 * 3.6f))) / 0.028f, 2.0f)) *
                               (0.45f + 0.55f * s_rib_c);
          const float s_furrows = std::pow(0.5f + 0.5f * std::sin(rn * 22.0f + s_w1 * 2.2f), 5.0f) * smoothstep01(0.52f, 0.90f, rn);

          const float s_fibers_raw = clamp01(s_f_cloud * 0.28f + s_f_deep * 0.14f + s_f_mid * 0.14f + s_trabec * 0.40f + s_arch * 0.14f);
          const float s_fibers_s = smoothstep01(0.14f, 0.86f, s_fibers_raw);

          float s_crypt_k = 0.0f;
          if (rn > 0.22f && rn < 0.94f) {
            for (const auto& cr : crypts) {
              float da = std::fabs(ang - cr.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
              if (dc < 1.85f) s_crypt_k = std::max(s_crypt_k, std::exp(-dc * dc * 1.90f) * cr.depth);
            }
          }
          if (rn > 0.50f && rn < 0.95f) {
            for (const auto& tc : sabine_crypts) {
              float da = std::fabs(ang - tc.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float taper = 0.52f + 0.68f * smoothstep01(tc.r - tc.rr, tc.r + tc.rr * 0.8f, rn);
              const float dc = std::hypot(da / (tc.ra * taper), (rn - tc.r) / tc.rr);
              if (dc < 2.0f) s_crypt_k = std::max(s_crypt_k, std::exp(-dc * dc * 1.65f) * tc.depth);
            }
          }
          const float s_bridge = clamp01(s_rib_c * 0.34f + s_arch * 0.42f);
          const float s_crypt_vis = s_crypt_k * (1.0f - s_bridge * 0.62f);

          const float s_coll  = smoothstep01(0.26f, 0.38f, rn) * (1.0f - smoothstep01(0.48f, 0.60f, rn));
          const float s_outer = smoothstep01(0.44f, 0.62f, rn) * (1.0f - smoothstep01(0.74f, 0.90f, rn));
          const float s_ruff_r = 0.285f + (s_w1 - 0.5f) * 0.075f + (s_w2 - 0.5f) * 0.042f + std::sin(ang * 17.0f + s_w1 * 4.0f) * 0.022f;
          const float s_pup_ruff = smoothstep01(0.105f, 0.155f, rn) * (1.0f - smoothstep01(s_ruff_r - 0.045f, s_ruff_r + 0.055f, rn));

          const float s_floor_r = 0.032f + 0.018f * s_outer;
          const float s_floor_g = 0.039f + 0.024f * s_outer;
          const float s_floor_b = 0.044f + 0.030f * s_outer;

          const float s_fiber_r = 0.086f + 0.044f * s_outer + 0.092f * s_coll;
          const float s_fiber_g = 0.104f + 0.064f * s_outer + 0.088f * s_coll;
          const float s_fiber_b = 0.126f + 0.088f * s_outer + 0.078f * s_coll;

          const float s_kfib = 0.24f + 0.84f * std::pow(s_fibers_s, 0.90f);
          float s_cr = ((1.0f - s_kfib) * s_floor_r + s_kfib * s_fiber_r) * (1.0f + 0.03f * s_coll - 0.03f * s_outer);
          float s_cg = ((1.0f - s_kfib) * s_floor_g + s_kfib * s_fiber_g) * (1.0f + 0.04f * s_coll + 0.03f * s_outer);
          float s_cb = ((1.0f - s_kfib) * s_floor_b + s_kfib * s_fiber_b) * (1.0f + 0.05f * s_coll + 0.05f * s_outer);

          const float s_crest = s_col_crest * 0.72f + s_col_halo * 0.26f + s_arch * 0.28f;
          s_cr += s_crest * (0.036f + 0.024f * s_outer);
          s_cg += s_crest * (0.042f + 0.030f * s_outer);
          s_cb += s_crest * (0.046f + 0.036f * s_outer);

          const float s_top_outer = smoothstep01(0.28f, 0.85f, -sa) * std::exp(-std::pow((rn - 0.66f) / 0.13f, 2.0f));
          const float s_sage_n = smoothstep01(0.55f, 0.80f, fbm2(ca * 14.0f + 2.3f, sa * 14.0f + 1.9f, p.seed + 2099u, 2) * 0.60f + s_rib_b * 0.40f);
          const float s_sage_w = s_top_outer * s_sage_n * 0.20f;
          s_cr = (1.0f - s_sage_w) * s_cr + s_sage_w * 0.150f;
          s_cg = (1.0f - s_sage_w) * s_cg + s_sage_w * 0.154f;
          s_cb = (1.0f - s_sage_w) * s_cb + s_sage_w * 0.128f;

          s_cr *= (1.0f - s_col_trough * 0.15f);
          s_cg *= (1.0f - s_col_trough * 0.13f);
          s_cb *= (1.0f - s_col_trough * 0.10f);
          const float s_dark_struct = clamp01(s_crypt_vis * 0.54f + s_furrows * 0.09f);
          s_cr *= (1.0f - s_dark_struct * 0.72f);
          s_cg *= (1.0f - s_dark_struct * 0.68f);
          s_cb *= (1.0f - s_dark_struct * 0.64f);

          const float s_ruff_w = s_pup_ruff * 0.82f;
          s_cr = (1.0f - s_ruff_w) * s_cr + s_ruff_w * 0.024f;
          s_cg = (1.0f - s_ruff_w) * s_cg + s_ruff_w * 0.032f;
          s_cb = (1.0f - s_ruff_w) * s_cb + s_ruff_w * 0.040f;

          const float s_caust = smoothstep01(0.06f, -0.24f, dy - dx * 0.35f) *
                                (1.0f - smoothstep01(0.80f, 0.94f, rn)) * smoothstep01(0.18f, 0.42f, rn);
          const float s_cboost = 1.0f + s_caust * 0.14f;
          s_cr = std::min(0.38f, s_cr * s_cboost);
          s_cg = std::min(0.42f, s_cg * s_cboost);
          s_cb = std::min(0.48f, s_cb * s_cboost);

          const float s_limb_r0 = 0.790f + (s_w1 - 0.5f) * 0.048f;
          const float s_limbus = smoothstep01(s_limb_r0, s_limb_r0 + 0.095f, rn) * (1.0f - smoothstep01(0.985f, 1.085f, rn));
          const float s_limb_w = s_limbus * 0.84f;
          s_cr = (1.0f - s_limb_w) * s_cr + s_limb_w * 0.026f;
          s_cg = (1.0f - s_limb_w) * s_cg + s_limb_w * 0.036f;
          s_cb = (1.0f - s_limb_w) * s_cb + s_limb_w * 0.050f;

          cr_c = s_cr;
          cg_c = s_cg;
          cb_c = s_cb;
        } else if (p.is_hannah_1to1) {
          // Hannah Weber Moeller (#07) 8K Photographic Macro Northern European Blue-Grey-Green Iris
          // calibrated 1:1 to iris_2k.jpg & eyebrow_original_crop_2k.png:
          //   - 3-stratum undulating collagen trabecular ropes + translucent misty blue-grey-sage stroma
          //   - 22 radiating spindle/teardrop Fuchs crypts with pale ice-silk fibrils arching overhead
          //   - Delicate golden-ochre / dusty olive-amber peripupillary central heterochromia collarette
          //   - Scalloped warm dark-espresso pupillary pigment ruff hugging the pupil edge
          //   - Organically feathered smoky dark charcoal-slate limbal ring (zero hard cartoon circle!)
          const float h_w1 = fbm2(ca * 3.8f + rn * 1.5f, sa * 3.8f + rn * 1.5f, p.seed + 2003u, 4);
          const float h_w2 = fbm2(ca * 8.8f - rn * 2.3f, sa * 8.8f + rn * 2.3f, p.seed + 2017u, 3);
          const float h_w3 = fbm2(ca * 18.2f + rn * 3.6f, sa * 18.2f - rn * 3.6f, p.seed + 2039u, 2);
          const float h_ang1 = ang + (h_w1 - 0.5f) * 0.26f + (h_w2 - 0.5f) * 0.090f + std::sin(rn * 7.2f + h_w2 * 3.2f) * 0.034f;
          const float h_ang2 = ang - (h_w2 - 0.5f) * 0.22f + (h_w3 - 0.5f) * 0.065f + std::cos(rn * 11.8f - h_w1 * 3.0f) * 0.025f;
          const float h_ang3 = ang + (h_w1 - h_w2) * 0.18f + std::sin(rn * 18.5f + h_w3 * 3.6f) * 0.018f;

          // Three optical depth strata + soft translucent anterior stromal clouding (breaks uniform CG banding)
          const float h_f_cloud = fbm2(ca * 4.8f + rn * 2.4f + h_w1 * 0.7f, sa * 4.8f + rn * 2.4f + h_w2 * 0.7f, p.seed + 2025u, 4);
          const float h_f_deep  = fbm2(std::cos(h_ang1) * 11.2f + rn * 0.9f, std::sin(h_ang1) * 11.2f + rn * 0.9f, p.seed + 2029u, 3);
          const float h_f_mid   = fbm2(std::cos(h_ang2) * 22.0f + rn * 1.3f, std::sin(h_ang2) * 22.0f - rn * 1.3f, p.seed + 2053u, 3);
          const float h_rib_a = std::pow(1.0f - std::fabs(std::sin(h_ang1 * 15.0f + h_w2 * 2.5f + std::sin(rn * 5.4f) * 0.56f)), 1.26f);
          const float h_rib_b = std::pow(1.0f - std::fabs(std::sin(h_ang2 * 29.0f - h_w1 * 2.7f + std::cos(rn * 7.8f) * 0.46f)), 1.46f);
          const float h_rib_c = std::pow(1.0f - std::fabs(std::sin(h_ang3 * 54.0f + h_w2 * 3.0f)), 1.74f);
          const float h_rad_env = smoothstep01(0.13f, 0.30f, rn) * (1.0f - smoothstep01(0.84f, 0.98f, rn));
          const float h_trabec = clamp01(h_rib_a * 0.45f + h_rib_b * 0.35f + h_rib_c * 0.20f) * h_rad_env;

          // Irregular zig-zagging scalloped collarette wreath + lacy crypt-bridging radial arches
          const float h_col_zig = (h_w1 - 0.5f) * 0.135f + (h_w2 - 0.5f) * 0.062f +
                                  std::sin(ang * 13.0f + h_w1 * 3.2f) * 0.032f + std::cos(ang * 23.0f - h_w2 * 2.4f) * 0.016f;
          const float h_col_r = 0.425f + h_col_zig;
          const float h_col_crest  = std::exp(-std::pow((rn - h_col_r) / 0.025f, 2.0f)) * (0.56f + 0.44f * h_rib_b);
          const float h_col_trough = std::exp(-std::pow((rn - (h_col_r + 0.062f)) / 0.038f, 2.0f));
          const float h_arch = std::exp(-std::pow((rn - (h_col_r + 0.044f * std::sin(ang * 17.0f + h_w1 * 3.9f))) / 0.019f, 2.0f)) *
                               (0.45f + 0.55f * h_rib_c);
          const float h_furrows = std::pow(0.5f + 0.5f * std::sin(rn * 28.0f + h_w1 * 2.4f), 6.0f) * smoothstep01(0.52f, 0.88f, rn);

          float h_crypt_k = 0.0f;
          if (rn > 0.22f && rn < 0.94f) {
            for (const auto& cr : crypts) {
              float da = std::fabs(ang - cr.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
              if (dc < 1.85f) h_crypt_k = std::max(h_crypt_k, std::exp(-dc * dc * 1.95f) * cr.depth);
            }
          }
          if (rn > 0.26f && rn < 0.92f) {
            for (const auto& hc : hannah_crypts) {
              float da = std::fabs(ang - hc.ang);
              if (da > kPi) da = 2.0f * kPi - da;
              const float taper = 0.50f + 0.68f * smoothstep01(hc.r - hc.rr, hc.r + hc.rr * 0.8f, rn);
              const float dc = std::hypot(da / (hc.ra * taper), (rn - hc.r) / hc.rr);
              if (dc < 2.0f) h_crypt_k = std::max(h_crypt_k, std::exp(-dc * dc * 1.65f) * hc.depth);
            }
          }
          // Fine raised collagen fibrils float visibly OVER dark cavernous Fuchs crypts for 8K 3D depth!
          const float h_bridge = clamp01(h_rib_c * 0.52f + h_arch * 0.56f + h_col_crest * 0.44f);
          const float h_crypt_vis = h_crypt_k * (1.0f - h_bridge * 0.64f);
          const float h_fib_raw = clamp01(h_f_cloud * 0.14f + h_f_deep * 0.13f + h_f_mid * 0.15f + h_trabec * 0.68f + h_arch * 0.18f);
          const float h_fib_s = smoothstep01(0.15f, 0.82f, h_fib_raw);

          // Authentic Northern European blue-grey-green ciliary stroma (`iris_2k.jpg`):
          // deep muted teal-slate crypt floor -> misty glacial blue-grey-sage mid-stroma -> silky silver-ice fibrils
          const float h_yng = 1.0f - smoothstep01(34.0f, 48.0f, p.age_years);
          const float h_inner = 1.0f - smoothstep01(0.40f, 0.58f, rn);
          const float h_outer = smoothstep01(0.45f, 0.68f, rn) * (1.0f - smoothstep01(0.82f, 0.96f, rn));
          // Subtle localized sage-grey-green stromal shift across organic clock sectors (never flat single-hue blue!)
          const float h_sage_sec = smoothstep01(0.32f, 0.78f, h_f_cloud) * (0.45f + 0.55f * h_outer);
          const float h_fl_r = 0.015f + 0.010f * h_outer;
          const float h_fl_g = 0.028f + 0.017f * h_outer + 0.004f * h_sage_sec;
          const float h_fl_b = 0.039f + 0.022f * h_outer;
          const float h_fb_r = (0.118f + 0.048f * h_outer + 0.006f * h_sage_sec) * (1.0f + 0.05f * h_yng);
          const float h_fb_g = (0.162f + 0.068f * h_outer + 0.014f * h_sage_sec) * (1.0f + 0.09f * h_yng);
          const float h_fb_b = (0.188f + 0.076f * h_outer - 0.005f * h_sage_sec) * (1.0f + 0.12f * h_yng);
          const float h_kfib = 0.22f + 0.86f * std::pow(h_fib_s, 0.82f);
          float h_cr = (1.0f - h_kfib) * h_fl_r + h_kfib * h_fb_r;
          float h_cg = (1.0f - h_kfib) * h_fl_g + h_kfib * h_fb_g;
          float h_cb = (1.0f - h_kfib) * h_fl_b + h_kfib * h_fb_b;

          // Luminous top-stratum silky ice-silver collagen filaments catching directional anterior-chamber light
          const float h_silk_top = std::pow(clamp01(h_rib_c * 0.70f + h_rib_b * 0.30f) * h_rad_env, 1.32f) * (1.0f - h_crypt_vis * 0.32f);
          h_cr += h_silk_top * (0.044f + 0.016f * h_outer);
          h_cg += h_silk_top * (0.054f + 0.020f * h_outer);
          h_cb += h_silk_top * (0.060f + 0.022f * h_outer);

          // Delicate golden-ochre / dusty olive-amber peripupillary central heterochromia collarette (`iris_2k.jpg`):
          // woven in organic radial spokes strongest at 10-2 o'clock superiorly, feathering softly into blue-grey-green stroma.
          const float h_sup_bias = 0.58f + 0.58f * smoothstep01(-0.22f, 0.68f, sa);
          const float h_ochre_patch = 0.62f + 0.38f * smoothstep01(0.28f, 0.76f, fbm2(ca * 7.5f + 1.3f, sa * 7.5f - 2.1f, p.seed + 2071u, 2));
          const float h_wisp_rad = 0.44f + 0.56f * clamp01(h_rib_b * 0.58f + h_rib_c * 0.24f + h_w2 * 0.18f);
          const float h_spoke_ext = std::exp(-std::pow((rn - (h_col_r + 0.045f * h_rib_a)) / 0.078f, 2.0f)) * 0.54f;
          const float h_ochre_m = clamp01((h_inner * smoothstep01(0.14f, 0.28f, rn) + h_spoke_ext) *
                                          h_wisp_rad * h_sup_bias * h_ochre_patch);
          const float h_ochre_l = 0.56f + 0.58f * h_fib_s;
          h_cr = lerpf(h_cr, 0.206f * h_ochre_l, h_ochre_m * 0.64f);
          h_cg = lerpf(h_cg, 0.158f * h_ochre_l, h_ochre_m * 0.64f);
          h_cb = lerpf(h_cb, 0.074f * h_ochre_l, h_ochre_m * 0.64f);

          // Delicate raised icy silver-slate collarette wreath & crypt-spanning collagen arches
          const float h_crest = h_col_crest * 0.80f + h_arch * 0.46f;
          h_cr += h_crest * (0.046f + 0.006f * h_yng);
          h_cg += h_crest * (0.056f + 0.011f * h_yng);
          h_cb += h_crest * (0.062f + 0.014f * h_yng);

          // Subtle pale-ivory Wolfflin peripheral stromal wisps near rn ~ 0.74
          const float h_wolff = std::exp(-std::pow((rn - 0.74f) / 0.055f, 2.0f)) *
                                smoothstep01(0.66f, 0.88f, fbm2(ca * 19.0f, sa * 19.0f, p.seed + 2081u, 2));
          h_cr = lerpf(h_cr, 0.25f, h_wolff * 0.24f);
          h_cg = lerpf(h_cg, 0.28f, h_wolff * 0.24f);
          h_cb = lerpf(h_cb, 0.29f, h_wolff * 0.24f);

          // Cavernous Fuchs crypts, collarette trough & subtle Schwalbe contraction furrows
          h_cr *= (1.0f - h_col_trough * 0.18f);
          h_cg *= (1.0f - h_col_trough * 0.15f);
          h_cb *= (1.0f - h_col_trough * 0.13f);
          const float h_dark = clamp01(h_crypt_vis * 0.68f + h_furrows * 0.13f);
          h_cr *= (1.0f - h_dark * 0.78f);
          h_cg *= (1.0f - h_dark * 0.72f);
          h_cb *= (1.0f - h_dark * 0.67f);

          // Crisp scalloped dark warm-espresso pupillary pigment ruff hugging the pupil edge (`iris_2k.jpg`)
          const float h_ruff_cren = 0.74f + 0.26f * std::sin(ang * 48.0f + h_w2 * 2.2f);
          const float h_ruff = smoothstep01(0.086f, 0.132f, rn) * (1.0f - smoothstep01(0.185f, 0.262f, rn)) * 0.82f * h_ruff_cren;
          h_cr = lerpf(h_cr, 0.018f, h_ruff);
          h_cg = lerpf(h_cg, 0.013f, h_ruff);
          h_cb = lerpf(h_cb, 0.009f, h_ruff);

          // Physical lower-right corneal refractive caustic glow inside lower blue-grey-green stroma
          const float h_caust = smoothstep01(0.06f, -0.24f, dy - dx * 0.35f) *
                                (1.0f - smoothstep01(0.76f, 0.92f, rn)) * smoothstep01(0.20f, 0.44f, rn);
          const float h_cbst = 1.0f + h_caust * (0.22f + 0.04f * h_yng);
          h_cr = std::min(0.35f + 0.04f * h_yng, h_cr * h_cbst);
          h_cg = std::min(0.41f + 0.06f * h_yng, h_cg * h_cbst);
          h_cb = std::min(0.46f + 0.08f * h_yng, h_cb * h_cbst);

          // Organically feathered dark smoky slate-charcoal limbal ring (radial fibers penetrate inner border,
          // velvety corneal-bevel optical blur softens outer border -> ZERO hard cartoon black circle!)
          const float h_limb_r0 = 0.748f + (h_w1 - 0.5f) * 0.052f + (h_w2 - 0.5f) * 0.026f +
                                  0.024f * h_rib_a - 0.018f * smoothstep01(0.15f, 0.75f, sa);
          const float h_limbus_in = smoothstep01(h_limb_r0, h_limb_r0 + 0.165f, rn);
          const float h_limbus_out = 1.0f - smoothstep01(0.955f, 1.095f, rn);
          const float h_fiber_tooth = 0.86f + 0.14f * (1.0f - clamp01(h_rib_c * 0.65f + h_rib_b * 0.35f));
          const float h_limb_w = h_limbus_in * h_limbus_out * lerpf(0.83f, 0.56f, age_01) * h_fiber_tooth;
          h_cr = lerpf(h_cr, 0.017f, h_limb_w);
          h_cg = lerpf(h_cg, 0.025f, h_limb_w);
          h_cb = lerpf(h_cb, 0.034f, h_limb_w);

          cr_c = h_cr;
          cg_c = h_cg;
          cb_c = h_cb;
        } else {
          const float sup_olive = smoothstep01(-0.20f, 0.55f, sa) * smoothstep01(0.18f, 0.34f, rn) * (1.0f - smoothstep01(0.58f, 0.80f, rn));
          const float het_m = clamp01(collarette * 0.68f + sup_olive * 0.50f) * amb_w * (0.68f + 0.32f * w2);
          cr_c = lerpf(cr_c, 0.46f, het_m * 0.44f);
          cg_c = lerpf(cg_c, 0.39f, het_m * 0.44f);
          cb_c = lerpf(cb_c, 0.21f, het_m * 0.44f);
        }

        if (!p.is_kira_1to1 && !p.is_lukas_1to1 && !p.is_sabine_1to1 && !p.is_hannah_1to1) {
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

          const float dark_struct = clamp01(crypt_visible * 0.54f + furrows * 0.14f);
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

          // Organically feathered dark slate limbal ring (radial fibers penetrate inner edge -> zero hard CG circle)
          const float g_limb_r0 = 0.735f + (w1 - 0.5f) * 0.048f + 0.022f * braid_a;
          const float limbus = smoothstep01(g_limb_r0, g_limb_r0 + 0.175f, rn) * (1.0f - smoothstep01(0.960f, 1.095f, rn));
          const float limb_str = lerpf(0.84f, 0.56f, age_01);
          const float limb_r = ir * 0.09f + 0.012f;
          const float limb_g = ig * 0.11f + 0.016f;
          const float limb_b = ib * 0.15f + 0.022f;
          cr_c = lerpf(cr_c, limb_r, limbus * limb_str);
          cg_c = lerpf(cg_c, limb_g, limbus * limb_str);
          cb_c = lerpf(cb_c, limb_b, limbus * limb_str);
        }

        // Geriatric 70-95y Arcus Senilis (gerontoxon): soft milky-pearl peripheral corneal lipid ring
        // preserving the narrow lucid interval of Vogt (rn ~ 0.965..1.005), strongest superiorly & inferiorly
        // (strictly guarded by `ger_eye_01 > 1e-4f` -> exact 0.0000 change on 22y Hannah and adults <= 70y!).
        if (ger_eye_01 > 1e-4f) {
          const float iris_luma_g = 0.2126f * cr_c + 0.7152f * cg_c + 0.0722f * cb_c;
          const float ger_desat = 0.12f * ger_eye_01;
          cr_c = lerpf(cr_c, iris_luma_g * 0.98f, ger_desat);
          cg_c = lerpf(cg_c, iris_luma_g * 0.99f, ger_desat);
          cb_c = lerpf(cb_c, iris_luma_g * 1.01f, ger_desat);

          const float arcus_in = smoothstep01(0.76f, 0.875f, rn);
          const float vogt_lucid = 1.0f - smoothstep01(0.928f, 0.978f, rn);
          const float sup_inf_crescent = 0.70f + 0.30f * sa * sa;
          const float lipid_cloud = 0.78f + 0.22f * fbm2(ca * 13.5f + rn * 2.0f, sa * 13.5f - rn * 2.0f, p.seed + 2197u, 2);
          const float arcus_w = clamp01(arcus_in * vogt_lucid * sup_inf_crescent * lipid_cloud * ger_eye_01 * 0.56f);
          cr_c = lerpf(cr_c, 0.60f, arcus_w);
          cg_c = lerpf(cg_c, 0.62f, arcus_w);
          cb_c = lerpf(cb_c, 0.65f, arcus_w);
        }

        // Canonical central optical axis velvet black (elastic Wyatt shader warp expands to any pupil radius!)
        const float core_m = 1.0f - smoothstep01(0.065f, 0.098f, rn);
        cr_c *= (1.0f - core_m * 0.992f);
        cg_c *= (1.0f - core_m * 0.992f);
        cb_c *= (1.0f - core_m * 0.992f);

        // Sclera synthesis: realistic living warm ivory with subtle Tenon's capsule organic translucency,
        // clean pearly perilimbal halo, delicate rose-crimson episcleral capillary filaments tapering
        // from medial caruncle and lateral canthus (zero flat bright-white CG eyeballs!).
        const float scl_n = fbm2(eu * 12.0f, ev * 12.0f, p.seed + 2111u, 3);
        const float scl_micro = vnoise2(eu * 44.0f + 1.9f, ev * 44.0f - 3.1f, p.seed + 2143u);
        const float perilimbal_clean = 1.0f - smoothstep01(1.03f, 1.24f, rn);
        float sr = p.is_hannah_1to1 ? lerpf(0.838f, 0.884f, scl_n) : lerpf(0.855f, 0.905f, scl_n);
        float sg = p.is_hannah_1to1 ? lerpf(0.816f, 0.864f, scl_n) : lerpf(0.848f, 0.896f, scl_n);
        float sb = p.is_hannah_1to1 ? lerpf(0.782f, 0.834f, scl_n) : lerpf(0.828f, 0.878f, scl_n);
        // Subtle organic subconjunctival tonal variation prevents sterile flat white patches
        sr += (scl_micro - 0.5f) * 0.014f;
        sg += (scl_micro - 0.5f) * 0.016f;
        sb += (scl_micro - 0.5f) * 0.018f;
        // Subtle pearly translucent Tenon's capsule sheen right outside the corneal limbus
        sr = lerpf(sr, p.is_hannah_1to1 ? 0.868f : 0.888f, perilimbal_clean * 0.24f);
        sg = lerpf(sg, p.is_hannah_1to1 ? 0.860f : 0.886f, perilimbal_clean * 0.28f);
        sb = lerpf(sb, p.is_hannah_1to1 ? 0.848f : 0.880f, perilimbal_clean * 0.32f);

        const float periph = smoothstep01(1.14f, 1.46f, rn);
        const float corner_edge = smoothstep01(1.16f, 1.46f, rn) * (0.28f + 0.72f * smoothstep01(0.16f, 0.42f, std::fabs(dx)));
        // Fine episcleral capillary filaments creep from medial caruncle & lateral canthus, tapering before limbus
        const float cap_limbus_taper = smoothstep01(1.06f, 1.24f, rn);
        const float cap_ger_add = (ger_eye_01 > 1e-4f && !scl_cap_ger.empty()) ? scl_cap_ger[idx] : 0.0f;
        const float cap_v = clamp01((scl_cap[idx] * (1.0f + 0.28f * ger_eye_01) + cap_ger_add) * cap_limbus_taper);
        if (p.is_hannah_1to1) {
          // Soft warm rosy-ivory conjunctival corner transition + delicate rose-crimson capillary filaments
          sr = lerpf(sr, 0.81f, periph * 0.24f);
          sg = lerpf(sg, 0.65f, periph * 0.26f);
          sb = lerpf(sb, 0.61f, periph * 0.28f);
          sr = lerpf(sr, 0.73f, cap_v * 0.54f);
          sg = lerpf(sg, 0.31f, cap_v * 0.60f);
          sb = lerpf(sb, 0.33f, cap_v * 0.60f);
          sr *= (1.0f - corner_edge * 0.14f);
          sg *= (1.0f - corner_edge * 0.21f);
          sb *= (1.0f - corner_edge * 0.23f);
        } else {
          sr = lerpf(sr, 0.82f, periph * 0.16f);
          sg = lerpf(sg, 0.69f, periph * 0.18f);
          sb = lerpf(sb, 0.66f, periph * 0.20f);
          sr = lerpf(sr, 0.73f, cap_v * 0.64f);
          sg = lerpf(sg, 0.27f, cap_v * 0.70f);
          sb = lerpf(sb, 0.30f, cap_v * 0.70f);
          sr *= (1.0f - corner_edge * 0.10f);
          sg *= (1.0f - corner_edge * 0.15f);
          sb *= (1.0f - corner_edge * 0.17f);
        }
        // Mild 70-95y senile scleral yellowing (lipofuscin + horizontal interpalpebral pinguecula warmth;
        // strictly 0.0000 on 22y Hannah and distinct from severe clinical hyperbilirubinemia!)
        if (ger_eye_01 > 1e-4f) {
          const float pinguecula = smoothstep01(1.10f, 1.34f, rn) * (1.0f - smoothstep01(1.36f, 1.50f, rn)) *
                                   std::exp(-std::pow(dy / 0.115f, 2.0f)) * smoothstep01(0.18f, 0.38f, std::fabs(dx));
          sr = lerpf(sr, 0.85f, ger_eye_01 * 0.22f + pinguecula * ger_eye_01 * 0.16f);
          sg = lerpf(sg, 0.78f, ger_eye_01 * 0.26f + pinguecula * ger_eye_01 * 0.22f);
          sb = lerpf(sb, 0.60f, ger_eye_01 * 0.34f + pinguecula * ger_eye_01 * 0.32f);
        }
        sr = lerpf(sr, 0.88f, p.jaundice_01 * 0.72f);
        sg = lerpf(sg, 0.74f, p.jaundice_01 * 0.72f);
        sb = lerpf(sb, 0.18f, p.jaundice_01 * 0.78f);

        // Soft optical corneal-limbal blur (rn = 0.945..1.095 melts smoky slate limbus organically into moist ivory sclera)
        const float is_sclera = smoothstep01(0.945f, 1.095f, rn);
        float fr = lerpf(cr_c, sr, is_sclera);
        float fg = lerpf(cg_c, sg, is_sclera);
        float fb = lerpf(cb_c, sb, is_sclera);

        // Curved velvety overhanging upper-eyelid corneal-refraction shadow band cast cleanly across
        // the top 18-24% of the iris & superior sclera (leaves lower/central 75%+ of iris luminous;
        // guarantees lid_bot - lid_top >> 0.30 for procedural_skin_maps_test!).
        const float lid_arc_dy = dy - (p.is_hannah_1to1 ? 0.052f : 0.044f) * (1.0f - clamp01(std::fabs(dx) * 2.35f));
        const float upper_lid = smoothstep01(p.is_hannah_1to1 ? 0.052f : 0.025f, p.is_hannah_1to1 ? 0.242f : 0.240f, lid_arc_dy);
        const float refr_band = smoothstep01(0.035f, 0.195f, lid_arc_dy) * (1.0f - is_sclera) * smoothstep01(0.18f, 0.95f, rn);
        const float lower_lid = smoothstep01(-0.24f, -0.39f, dy) * (p.is_hannah_1to1 ? 0.16f : 0.12f);
        const float lash_comb = 0.5f + 0.5f * std::sin(dx * 145.0f + std::sin(dx * 52.0f) * 0.7f);
        const float lash_zone = smoothstep01(0.052f, 0.155f, lid_arc_dy) * (1.0f - smoothstep01(0.24f, 0.34f, lid_arc_dy));
        const float canth_ao = smoothstep01(1.06f, 1.42f, rn) * (0.18f + 0.34f * smoothstep01(0.18f, 0.40f, std::fabs(dx)));
        if (p.is_hannah_1to1) {
          // Soft curved upper-lid corneal-refraction darkening band baked into top 18-24% RGB
          const float rgb_lid_sh = 1.0f - (0.42f * is_sclera + 0.36f * (1.0f - is_sclera)) * upper_lid -
                                   0.09f * refr_band - 0.08f * lower_lid - 0.055f * lash_zone * lash_comb;
          fr *= rgb_lid_sh;
          fg *= rgb_lid_sh * (1.0f - 0.042f * upper_lid * is_sclera);
          fb *= rgb_lid_sh * (1.0f - 0.032f * upper_lid * is_sclera);
        } else if (refr_band > 1e-4f) {
          // Subtle superior corneal-refraction darkening band on non-Hannah eyes as well
          const float g_refr_sh = 1.0f - 0.14f * refr_band;
          fr *= g_refr_sh;
          fg *= g_refr_sh;
          fb *= g_refr_sh;
        }
        const float lid_sh = p.is_hannah_1to1
                                 ? clampf(1.0f - 0.80f * upper_lid - lower_lid * 0.48f - 0.12f * lash_zone * lash_comb - 0.18f * canth_ao, 0.16f, 1.0f)
                                 : clampf(1.0f - 0.60f * upper_lid - lower_lid * 0.48f - 0.09f * lash_zone * lash_comb - 0.11f * canth_ao, 0.28f, 1.0f);

        out_eye_rgba[idx * 4u + 0u] = to_u8(fr);
        out_eye_rgba[idx * 4u + 1u] = to_u8(fg);
        out_eye_rgba[idx * 4u + 2u] = to_u8(fb);
        out_eye_rgba[idx * 4u + 3u] = to_u8(lid_sh);
      }
    }
  };

  if (ER < 128) {
    eval_rows(0, ER);
  } else {
    bs::parallel_for_range(0u, static_cast<size_t>(ER), [&](size_t b, size_t e) {
      eval_rows(static_cast<int>(b), static_cast<int>(e));
    }, 8u);
  }
}

}  // namespace bs::render::skin_map_detail
