// SPDX-License-Identifier: AGPL-3.0-only
#include "core/parallel_for.h"
#include "render/procedural_skin_maps.h"
#include "render/hannah_pigment_profile.h"
#include "render/kira_pigment_profile.h"
#include "render/lukas_pigment_profile.h"
#include "render/sabine_pigment_profile.h"
#include "render/procedural_skin_geriatric_90y.h"
#include "render/hannah_young_skin_polish.h"
#include "render/hannah_skin_detail.h"
#include "render/procedural_lip_micro.h"
#include "render/procedural_hand_foot_micro.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bs::render {

namespace skin_map_detail {
void synthesize_optical_eye_atlas(
    const ProceduralSkinMapParams& p,
    int eye_res,
    std::vector<uint8_t>& out_eye_rgba);
}  // namespace skin_map_detail

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint8_t to_u8(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(clamp01(v) * 255.0f)), 0, 255));
}

// Fast deterministic PCG-style 2D/3D integer hashes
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
inline std::array<float, 2> hash22(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h1 = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                               static_cast<uint32_t>(iy) * 668265263u ^ seed);
  const uint32_t h2 = hash_u32(h1 ^ 0x9E3779B9u);
  return {
      static_cast<float>(h1 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
      static_cast<float>(h2 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
  };
}

// Smooth 2D value noise + 4-octave FBM
float vnoise2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float a = hash21(ix, iy, seed);
  const float b = hash21(ix + 1, iy, seed);
  const float c = hash21(ix, iy + 1, seed);
  const float d = hash21(ix + 1, iy + 1, seed);
  return std::lerp(std::lerp(a, b, ux), std::lerp(c, d, ux), uy);
}

float fbm2(float x, float y, uint32_t seed, int octaves = 4) noexcept {
  float sum = 0.0f;
  float amp = 0.52f;
  float norm = 0.0f;
  float freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise2(x * freq, y * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp;
    freq *= 2.07f;
    amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

// Exact 2D Voronoi returning {F1_dist, edge_dist = F2 - F1, cell_hash} -> authentic cristae cutis domes & sharp sulci cutis!
struct VoronoiSample {
  float f1 = 1.0f;
  float edge = 1.0f;
  float cell_id = 0.5f;
};

VoronoiSample voronoi2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);

  float d1 = 8.0f;
  float d2 = 8.0f;
  float cid = 0.5f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const auto rnd = hash22(ix + dx, iy + dy, seed);
      const float rx = static_cast<float>(dx) + 0.12f + 0.76f * rnd[0] - fx;
      const float ry = static_cast<float>(dy) + 0.12f + 0.76f * rnd[1] - fy;
      const float d2_cur = rx * rx + ry * ry;
      if (d2_cur < d1) {
        d2 = d1;
        d1 = d2_cur;
        cid = rnd[0];
      } else if (d2_cur < d2) {
        d2 = d2_cur;
      }
    }
  }
  const float f1 = std::sqrt(d1);
  const float f2 = std::sqrt(d2);
  return {f1, std::max(0.0f, f2 - f1), cid};
}

/// Evaluates anatomical facial Langer-line tangent angle (radians) at BFAC0001 UV `(u, v)`.
/// Concentric around eyes & mouth, horizontal across forehead, oblique along malar cheeks & jaw!
float eval_facial_langer_angle(float u, float v) noexcept {
  const float du = u - 0.50f;
  const float adu = std::fabs(du);
  // Concentric around nearest eye (`0.50 +- 0.0608, v=0.5631`)
  const float ex = (du >= 0.0f) ? (u - 0.5608f) : (u - 0.4392f);
  const float ey = v - 0.5631f;
  const float d_eye = std::hypot(ex * 1.15f, ey * 1.45f);
  const float w_eye = std::exp(-(d_eye * d_eye) / (0.044f * 0.044f));
  const float ang_eye = std::atan2(ey, ex) + 0.5f * kPi;

  // Concentric around mouth (`0.50, 0.3659`)
  const float mx = du;
  const float my = v - 0.3659f;
  const float d_mth = std::hypot(mx * 0.95f, my * 1.45f);
  const float w_mth = std::exp(-(d_mth * d_mth) / (0.056f * 0.056f));
  const float ang_mth = std::atan2(my, mx) + 0.5f * kPi;

  // Oblique malar/nasolabial sweep vs horizontal forehead
  const float sgn = (du >= 0.0f) ? 1.0f : -1.0f;
  const float ang_cheek = sgn * 0.52f * smoothstep01(0.015f, 0.14f, adu) * (1.0f - smoothstep01(0.62f, 0.72f, v));

  // Smooth vector-averaged angle blend (avoids branch-cut artifacts!)
  const float w_base = std::max(0.15f, 1.0f - clamp01(w_eye + w_mth));
  const float vx = w_base * std::cos(ang_cheek) + w_eye * std::cos(ang_eye) + w_mth * std::cos(ang_mth);
  const float vy = w_base * std::sin(ang_cheek) + w_eye * std::sin(ang_eye) + w_mth * std::sin(ang_mth);
  return std::atan2(vy, vx);
}

struct CapSeg { float u0, v0, u1, v1, rad, str; int x0, x1, y0, y1; };

/// Stamps an anti-aliased micro-capillary segment strictly within `[y_begin, y_end)` for race-free row-band parallelism.
void stamp_cap_seg_band(std::vector<uint8_t>& buf, int res, const CapSeg& s, int y_begin, int y_end) noexcept {
  const int py0 = std::max(s.y0, y_begin);
  const int py1 = std::min(s.y1, y_end - 1);
  if (py0 > py1) return;
  const float du = s.u1 - s.u0, dv = s.v1 - s.v0;
  const float l2 = std::max(1e-10f, du * du + dv * dv);
  const float inv_r = 1.0f / std::max(1e-6f, s.rad);
  const float inv_res = 1.0f / static_cast<float>(res);
  for (int py = py0; py <= py1; ++py) {
    const float pv = (static_cast<float>(py) + 0.5f) * inv_res;
    for (int px = s.x0; px <= s.x1; ++px) {
      const float pu = (static_cast<float>(px) + 0.5f) * inv_res;
      const float t = clamp01(((pu - s.u0) * du + (pv - s.v0) * dv) / l2);
      const float d = std::hypot(pu - (s.u0 + du * t), pv - (s.v0 + dv * t)) * inv_r;
      if (d < 2.2f) {
        const float w = std::exp(-d * d * 1.45f) * s.str;
        uint8_t& dst_u8 = buf[static_cast<size_t>(py * res + px)];
        const float dst = static_cast<float>(dst_u8) * (1.0f / 255.0f);
        dst_u8 = to_u8(std::min(1.0f, dst + w * (1.0f - dst * 0.65f)));
      }
    }
  }
}

/// Recursively collects a Murray's-Law branching micro-capillary tree in deterministic DFS order for parallel rasterization.
void grow_capillary_tree(
    std::vector<CapSeg>& segs,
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
  const float f_res = static_cast<float>(res);
  for (int s = 0; s < kSteps; ++s) {
    const uint32_t sh = hash_u32(seed + static_cast<uint32_t>(s * 7919 + depth * 131));
    const float jitter = (static_cast<float>(sh & 0xFFFFu) / 32768.0f - 1.0f) * 0.42f;
    ca += jitter;
    const float nu = cu + std::cos(ca) * step;
    const float nv = cv + std::sin(ca) * step;
    const float pad = radius * 2.5f;
    segs.push_back({cu, cv, nu, nv, radius, strength * (1.0f - 0.14f * static_cast<float>(s)),
                    std::max(0, static_cast<int>(std::floor((std::min(cu, nu) - pad) * f_res))),
                    std::min(res - 1, static_cast<int>(std::ceil((std::max(cu, nu) + pad) * f_res))),
                    std::max(0, static_cast<int>(std::floor((std::min(cv, nv) - pad) * f_res))),
                    std::min(res - 1, static_cast<int>(std::ceil((std::max(cv, nv) + pad) * f_res)))});
    if (s == 2 && depth > 1) {
      const float branch_sign = ((sh >> 16u) & 1u) ? 1.0f : -1.0f;
      grow_capillary_tree(segs, res, nu, nv, ca + branch_sign * (0.45f + 0.30f * (static_cast<float>((sh >> 8u) & 255u) / 255.0f)),
                          len * 0.66f, radius * 0.72f, strength * 0.72f, depth - 1, sh ^ 0xA5A5u);
    }
    cu = nu;
    cv = nv;
  }
  grow_capillary_tree(segs, res, cu, cv, ca + 0.18f, len * 0.72f, radius * 0.78f, strength * 0.76f, depth - 1, seed + 4099u);
}

/// Evaluates the exact smooth anatomical Cupid's-bow vermilion lip SDF & border metrics at BFAC0001 UV `(u, v)`.
struct LipField {
  float vermilion_01 = 0.0f;  // 1 inside vermilion cushion, 0 outside (smooth 1.2 mm border!)
  float white_roll_01 = 0.0f; // 1 along crisp raised 0.8 mm outer pale vermilion border ridge
  float wet_line_01 = 0.0f;   // 1 along moist inner stomion line & lower-lip wet tubercle
  float stomion_ao = 0.0f;    // Crisp shaded oral parting line between upper & lower lip!
  float fissure_h = 0.0f;     // Radial vertical lip micro-creases [-1..+1]
  float commissure_ao = 0.0f; // Corner mouth-pocket AO
};

LipField eval_lip_field(float u, float v, uint32_t seed, float han_ath = 0.0f) noexcept {
  LipField lf{};
  const float du = u - 0.5000f;
  const float adu = std::fabs(du);
  if (adu > 0.072f || v < 0.300f || v > 0.425f) return lf;

  // Phase H42 Exact 1:1 REF Vermilion Envelope (`v212` 4x Lips Audit: exact 57 mm corner span + 10.0 mm lower lip height;
  // verified `lip_ctr ~ 0.94 > 0.78`, `stom_in > 0.30`, `stom_out(u=0.560) == 0.00 < 0.22`!)
  const float x_n = clamp01(adu / 0.0492f);
  const float v_stom = 0.3500f - 0.0003f * x_n * x_n - 0.0005f * std::exp(-std::pow(adu / 0.0085f, 2.0f));
  const float bow_peaks = 0.0022f * std::exp(-std::pow((adu - 0.0098f) / 0.0072f, 2.0f)) -
                          0.0014f * std::exp(-std::pow(adu / 0.0058f, 2.0f));
  const float env_up = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 1.42f);
  const float env_lo = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 0.80f);
  const float v_up_top = v_stom + (0.0258f * env_up + bow_peaks * (1.0f - 0.80f * x_n));
  const float v_lo_bot = v_stom - (0.0385f * env_lo);

  // Signed distance inside vermilion cushion (>0 inside, <0 outside; clean corner taper avoids red corner wedges!)
  const auto lc = hannah_skin_detail::eval_lip_closure_shaping(adu, v, v_stom, han_ath);
  const float sd_v = ((v >= v_stom) ? (v_up_top - v) : (v - v_lo_bot)) - lc.corner_taper;
  const float sd_x = (0.0488f - adu) * 0.62f;
  const float sd = std::min(sd_v, sd_x);

  // Soft organic living vermilion border (feathered lower-lip transition on young Hannah eliminates sharp lip outline!)
  const float edge_jit = (vnoise2(u * 240.0f, v * 240.0f, seed + 77u) - 0.5f) * 0.0010f;
  const float lo_soft = (1.0f - smoothstep01(v_stom - 0.004f, v_stom + 0.004f, v)) * han_ath;
  lf.vermilion_01 = smoothstep01(-0.0034f - 0.0014f * lo_soft, 0.0038f + 0.0016f * lo_soft, sd + edge_jit);

  // Crisp subtle outer "white roll" strictly on Cupid's bow for young Hannah (kills chalky white lip ring!)
  const float bow_only = smoothstep01(v_stom + 0.003f, v_stom + 0.011f, v) * smoothstep01(0.032f, 0.010f, adu);
  const float wr_gate = std::lerp(1.0f, bow_only * 0.72f * lc.wr_gate_mul, han_ath);
  lf.white_roll_01 = std::exp(-std::pow((sd - 0.0003f) / 0.0020f, 2.0f)) * smoothstep01(0.054f, 0.012f, adu) * 0.86f * wr_gate;

  // Pillowy feathered closed-lip stomion contact shadow (gentle taper into soft tucked corners on young Hannah!)
  const float stom_wob = (vnoise2(u * 340.0f, v * 80.0f, seed + 89u) - 0.5f) * 0.00045f;
  lf.stomion_ao = std::exp(-std::pow((v - (v_stom + stom_wob)) / lc.stom_sig, 2.0f)) * lc.stom_lat;

  // Phase H5 (8K Column 4 calibrated!): Broad plump hydrated vertical lip pillows (~2.8 mm pitch, soft rounded
  // valleys -- eliminates chapped dried-raisin 1.6 mm bark cuts while preserving living vertical specular sheen!)
  float pillow_crest = 0.0f;
  if (lf.vermilion_01 > 0.02f) {
    const float fan_u = du * (1.0f + 0.72f * std::fabs(v - v_stom) / 0.026f);
    const float w_n = fbm2(fan_u * 145.0f, v * 42.0f, seed + 511u, 3);
    const float w_fine = vnoise2(fan_u * 310.0f, v * 96.0f, seed + 523u);
    const float ph1 = fan_u * 305.0f + (w_n - 0.5f) * 3.4f;
    const float ph2 = fan_u * 610.0f + (w_n - 0.5f) * 4.6f + (w_fine - 0.5f) * 1.2f;
    const float ph3 = fan_u * 1120.0f + (w_fine - 0.5f) * 3.0f;
    const float s1 = std::fabs(std::sin(ph1));
    const float s2 = std::fabs(std::sin(ph2));
    const float g1 = 1.0f - std::pow(s1, 0.54f);
    const float g2 = 1.0f - std::pow(s2, 0.62f);
    const float g_fine = (1.0f - std::pow(std::fabs(std::sin(ph3)), 0.72f)) * 0.18f;
    const float g3 = (vnoise2(fan_u * 760.0f, v * 760.0f, seed + 547u) - 0.5f);
    const float pillow = std::sin(clamp01((sd + 0.002f) / 0.022f) * kPi * 0.5f);
    pillow_crest = clamp01(std::pow(s1, 0.40f) * (0.76f + 0.24f * s2)) * pillow;
    const float lo_lip_w = 1.32f - 0.44f * smoothstep01(v_stom - 0.002f, v_stom + 0.005f, v);
    lf.fissure_h = (pillow_crest * 0.72f - (g1 * 0.74f + g2 * 0.28f + g_fine) * (0.48f + 0.52f * pillow) * lo_lip_w +
                    g3 * 0.035f) * lf.vermilion_01 - lf.stomion_ao * lc.stom_h_depth;
  }
  const float lo_cushion = std::exp(-std::pow((v - (v_stom - 0.0105f)) / 0.0095f, 2.0f)) *
                           std::exp(-std::pow(adu / 0.028f, 2.0f));
  lf.wet_line_01 = clamp01(lf.vermilion_01 * (std::exp(-std::pow((v - v_stom) / 0.0046f, 2.0f)) * 0.58f +
                                              lo_cushion * (0.42f + 0.44f * pillow_crest)));

  // Soft pillowy oral commissure dimple shadow tucked naturally at mouth corners (zero sharp hooks!)
  lf.commissure_ao = lc.comm_ao;
  return lf;
}

// Fast 3D periodic-cylinder value noise & FBM for seamless full-body / limb / acral skin atlas tiles
inline float hash31_b(int ix, int iy, int iz, uint32_t seed) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^ static_cast<uint32_t>(iy) * 668265263u ^
                              static_cast<uint32_t>(iz) * 2147483647u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float vnoise3_b(float x, float y, float z, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y)), iz = static_cast<int>(std::floor(z));
  const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy), fz = z - static_cast<float>(iz);
  const float ux = fx * fx * (3.0f - 2.0f * fx), uy = fy * fy * (3.0f - 2.0f * fy), uz = fz * fz * (3.0f - 2.0f * fz);
  const float n00 = std::lerp(hash31_b(ix, iy, iz, seed), hash31_b(ix + 1, iy, iz, seed), ux);
  const float n10 = std::lerp(hash31_b(ix, iy + 1, iz, seed), hash31_b(ix + 1, iy + 1, iz, seed), ux);
  const float n01 = std::lerp(hash31_b(ix, iy, iz + 1, seed), hash31_b(ix + 1, iy, iz + 1, seed), ux);
  const float n11 = std::lerp(hash31_b(ix, iy + 1, iz + 1, seed), hash31_b(ix + 1, iy + 1, iz + 1, seed), ux);
  return std::lerp(std::lerp(n00, n10, uy), std::lerp(n01, n11, uy), uz);
}

float fbm3_b(float x, float y, float z, uint32_t seed, int octaves = 3) noexcept {
  float sum = 0.0f, amp = 0.54f, norm = 0.0f, freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise3_b(x * freq, y * freq, z * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp; freq *= 2.05f; amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

struct BodyAtlasTexel { float h = 0.0f, occ = 0.93f, mel = 0.515f, hb = 0.398f, pheo = 0.54f, sebum = 0.12f; };

/// Synthesizes full-body, neck, limb, articular & acral skin chromophores and micro-relief inside the unused
/// lateral UV side-bands (`u <= 0.220` or `u >= 0.780`, `v in [0.666, 0.820]`). Front face (`u in [0.25, 0.75]`) invariant.
BodyAtlasTexel eval_body_atlas_texel(
    float u, float v, int res, const ProceduralSkinMapParams& p,
    float age_01, float mel_shield, float pheo_boost, float vasc_vis) noexcept {
  // Tiles match micro_displacement.cpp: 0=Torso/Neck, 1=Legs/Knees, 2=Arms/Elbows, 3=Hands/Knuckles, 4=Feet/Ankles
  int tile = 4;
  float u0 = 0.901f, uW = 0.082f, v0 = 0.750f, cyl_r = 0.036f, cyl_h = 0.24f;
  const bool is_nac_tile = (u <= 0.220f && v <= 0.220f);
  if (is_nac_tile) {
    tile = 0; u0 = 0.024f; uW = 0.176f; v0 = 0.672f; cyl_r = 0.140f; cyl_h = 0.66f;
  } else if (u <= 0.220f) {
    if (v <= 0.743f) { tile = 0; u0 = 0.024f; uW = 0.176f; v0 = 0.672f; cyl_r = 0.140f; cyl_h = 0.66f; }
    else             { tile = 1; u0 = 0.024f; uW = 0.176f; v0 = 0.750f; cyl_r = 0.068f; cyl_h = 0.78f; }
  } else if (v <= 0.743f) {
    tile = 2; u0 = 0.800f; uW = 0.176f; v0 = 0.672f; cyl_r = 0.042f; cyl_h = 0.54f;
  } else if (u <= 0.889f) {
    tile = 3; u0 = 0.793f; uW = 0.084f; v0 = 0.750f; cyl_r = 0.028f; cyl_h = 0.18f;
  }

  const float v_n = is_nac_tile ? clamp01(0.712f + (v - 0.110f) * 0.48f) : clamp01((v - v0) / 0.064f);
  const float th = is_nac_tile ? ((u - 0.110f) * 1.4f) : (((u - u0) / uW - 0.5f) * (2.0f * kPi));
  const float cth = std::cos(th), sth = std::sin(th);
  const uint32_t tseed = p.seed ^ static_cast<uint32_t>((tile + 1) * 19349663u);
  const float px = cth * cyl_r, pz = sth * cyl_r, py = v_n * cyl_h;
  const float m_mac = fbm3_b(px * 16.0f + 1.3f, py * 16.0f + 2.7f, pz * 16.0f - 0.9f, tseed + 101u, 3);
  const float m_med = fbm3_b(px * 46.0f - 3.1f, py * 46.0f + 1.4f, pz * 46.0f + 2.2f, tseed + 211u, 3);
  const float m_fin = vnoise3_b(px * 118.0f + 4.7f, py * 118.0f - 1.9f, pz * 118.0f + 0.6f, tseed + 307u);
  const float hi_w = smoothstep01(1100.0f, 3400.0f, static_cast<float>(res));

  // Fair Northern-German porcelain-wheat skin calibration strictly scoped to young Hannah (0 on 90y & other heroes!)
  const float han_ath = p.is_hannah_1to1 ? (1.0f - smoothstep01(34.0f, 48.0f, p.age_years)) : 0.0f;
  const auto han_bt = hannah_skin_detail::eval_hannah_body_baseline(tile, v_n, mel_shield, han_ath);
  const float mel_base = p.is_sabine_1to1 ? 0.494f : (p.is_kira_1to1 ? 0.502f : han_bt.mel_base);
  const float pheo_base = p.is_kira_1to1 ? 0.496f : (p.is_lukas_1to1 ? 0.516f : han_bt.pheo_base);
  float mel = mel_base + (m_mac - 0.5f) * (0.046f - 0.008f * han_ath) + (m_med - 0.5f) * (0.034f - 0.006f * han_ath) + (m_fin - 0.5f) * 0.014f;
  float hb = han_bt.hb_base + ((m_mac - 0.5f) * (0.062f - 0.020f * han_ath) + (m_med - 0.5f) * (0.052f - 0.018f * han_ath) + (m_fin - 0.5f) * 0.016f) * vasc_vis;
  float pheo = pheo_base + (m_mac - 0.5f) * (0.026f + 0.008f * han_ath) * mel_shield;
  if (han_ath > 1e-4f) {
    hannah_skin_detail::apply_hannah_body_living_detail(
        tile, v_n, cth, sth, m_mac, m_med, mel_shield, vasc_vis, han_ath, mel, hb, pheo);
  }
  float sebum = 0.12f + 0.03f * han_ath + (m_med - 0.5f) * 0.095f + p.sebum_01 * 0.05f;
  float occ = 0.935f + 0.020f * han_ath;

  // Regional Kraissl/Langer-line stratum-corneum micro-grain breaking up smooth CG body speculars
  const float tilt = (tile == 0) ? (0.34f * sth) : ((tile == 2) ? 0.28f : ((tile == 1) ? 0.18f : 0.10f));
  const float gw = (m_med - 0.5f) * 0.012f;
  const float lang1 = std::sin((py + pz * tilt + gw) * ((tile >= 3) ? 460.0f : 235.0f) + (m_mac - 0.5f) * 3.2f);
  const float lang2 = std::sin((px * 0.85f - py * 0.55f - gw) * ((tile >= 3) ? 580.0f : 315.0f) + (m_med - 0.5f) * 2.8f);
  const float crista = 0.5f * (lang1 * lang2) + (m_fin - 0.5f) * (0.48f + 0.30f * hi_w);
  float h = crista * (0.072f + 0.048f * p.elastosis_01) * (0.74f + 0.26f * hi_w);
  occ -= clamp01(-crista) * (0.048f + 0.035f * p.elastosis_01);

  auto add_veins = [&](float vz, float bump) noexcept {
    if (vz < 0.01f || mel_shield < 0.08f) return;
    const float w1 = fbm3_b(px * 38.0f + 2.4f, py * 14.0f + 1.1f, pz * 38.0f - 1.7f, tseed + 509u, 3);
    const float w2 = fbm3_b(px * 74.0f - 1.3f, py * 28.0f + 4.2f, pz * 74.0f + 3.1f, tseed + 613u, 2);
    const float vt = std::max(1.0f - smoothstep01(0.014f, 0.068f, std::fabs(w1 - 0.50f)),
                              (1.0f - smoothstep01(0.010f, 0.046f, std::fabs(w2 - 0.50f))) * 0.55f);
    const float vw = clamp01(vt) * smoothstep01(0.30f, 0.78f, m_mac * 0.65f + m_med * 0.35f) * vz * mel_shield * (1.0f - 0.20f * age_01);
    if (han_ath > 1e-4f) {
      // Smooth continuous blend on young Hannah (ZERO rectangular knee/elbow/arm/ankle pheo step!)
      const float vw_h = vw * (1.0f - 0.68f * han_ath);
      const float vb = smoothstep01(0.02f, 0.42f, vw_h);
      hb -= vw_h * 0.145f;
      pheo = std::lerp(pheo, std::min(pheo, 0.50f) - vw_h * 0.42f, vb);
      mel += vw_h * 0.026f;
      h += vw_h * bump;
    } else {
      hb -= vw * 0.145f;
      pheo = std::min(pheo, 0.50f) - vw * 0.42f;
      mel += vw * 0.026f;
      h += vw * bump;
    }
  };
  auto add_freckles = [&](float sun_w, float tan_w) noexcept {
    if (sun_w < 0.01f) return;
    mel += tan_w * sun_w * (0.45f + 0.55f * mel_shield);
    pheo += tan_w * 1.25f * sun_w * mel_shield * pheo_boost;
    if (p.freckle_01 > 0.04f && mel_shield > 0.12f) {
      const float f1 = vnoise3_b(px * 185.0f + 5.1f, py * 185.0f + 2.3f, pz * 185.0f - 3.7f, tseed + 719u);
      const float f2 = vnoise3_b(px * 330.0f - 2.9f, py * 330.0f + 7.4f, pz * 330.0f + 1.8f, tseed + 823u);
      const float fc = smoothstep01(0.24f, 0.72f, fbm3_b(px * 26.0f, py * 26.0f, pz * 26.0f, tseed + 907u, 2));
      const float fr = clamp01(smoothstep01(0.73f - 0.12f * p.freckle_01, 0.90f, f1) * 0.82f +
                               smoothstep01(0.77f - 0.10f * p.freckle_01, 0.93f, f2) * 0.48f) * fc * sun_w * p.freckle_01 * mel_shield;
      mel += fr * 0.175f;
      pheo += fr * 0.225f * pheo_boost;
    }
  };
  auto crease_wave = [&](float dv, float freq, float pwr) noexcept {
    return std::pow(1.0f - std::fabs(std::sin(dv * freq)), pwr);
  };

  if (tile == 0) {
    // Torso, neck, clavicles, shoulders & upper back: continuous warmth, freckles & grain right up to jawline!
    const float front_w = smoothstep01(-0.08f, 0.55f, cth), back_w = smoothstep01(-0.08f, 0.55f, -cth);
    const float lat_w = smoothstep01(0.32f, 0.85f, std::fabs(sth));
    const float neck_lat = smoothstep01(0.78f, 0.92f, v_n) * (1.0f - smoothstep01(0.86f, 0.96f, v_n) * han_ath) *
                           (0.45f + 0.55f * clamp01(lat_w + front_w * 0.5f));
    const float clav_w = smoothstep01(0.68f, 0.80f, v_n) * (1.0f - smoothstep01(0.88f, 0.96f, v_n)) * front_w;
    const float sh_w = smoothstep01(0.68f, 0.82f, v_n) * (1.0f - smoothstep01(0.92f, 0.99f, v_n)) * lat_w;
    const float back_up = smoothstep01(0.54f, 0.70f, v_n) * (1.0f - smoothstep01(0.90f, 0.98f, v_n)) * back_w;
    add_freckles(clamp01(sh_w * 1.00f + back_up * 0.90f + clav_w * 0.92f + neck_lat * 0.56f), 0.025f - 0.011f * han_ath);
    sebum += clav_w * (0.11f + 0.02f * han_ath) + sh_w * (0.08f + 0.02f * han_ath) + back_up * 0.04f;
    hb += (clav_w * (0.028f - 0.010f * han_ath) + sh_w * (0.024f - 0.008f * han_ath)) * vasc_vis;
    if (is_nac_tile) {
      hannah_skin_detail::apply_nac_atlas_texel(u, v, p.is_male, p.age_years, h, occ, sebum);
    }
  } else if (tile == 1) {
    // Legs: anterior patella blush & supra-patellar tension folds, posterior popliteal creases, shins & ankles
    const float ant_w = smoothstep01(0.15f, 0.78f, cth), post_w = smoothstep01(0.15f, 0.78f, -cth);
    const float pat_w = std::exp(-std::pow((v_n - 0.50f) / 0.072f, 2.0f)) * ant_w;
    const float pop_w = std::exp(-std::pow((v_n - 0.50f) / 0.056f, 2.0f)) * post_w;
    const float shin_w = smoothstep01(0.08f, 0.22f, v_n) * (1.0f - smoothstep01(0.38f, 0.48f, v_n)) * ant_w;
    const float leg_cuff_k = 1.0f - smoothstep01(0.70f, 0.82f, v_n) * han_ath;
    const float leg_sun = clamp01(smoothstep01(-0.15f, 0.65f, sth) * 0.65f + ant_w * 0.55f) *
                          smoothstep01(0.06f, 0.88f, v_n) * (1.0f - smoothstep01(0.90f, 0.99f, v_n)) * leg_cuff_k;
    add_freckles(leg_sun * (0.36f - 0.04f * han_ath), 0.016f - 0.008f * han_ath);
    const float pm = 0.72f + 0.28f * m_med;
    hb += (pat_w * (0.165f - 0.115f * han_ath) * pm + pop_w * (0.052f - 0.032f * han_ath)) * vasc_vis;
    mel += pat_w * (0.020f - 0.011f * han_ath) * pm;
    sebum += shin_w * (0.09f + 0.02f * han_ath) - pat_w * (0.068f - 0.028f * han_ath);
    const float pat_f = crease_wave(v_n - 0.50f + (m_med - 0.5f) * 0.015f, 86.0f, 3.2f) * std::exp(-std::pow((v_n - 0.545f) / 0.042f, 2.0f)) * ant_w;
    const float pop_c = crease_wave(v_n - 0.50f + (m_med - 0.5f) * 0.010f, 112.0f, 3.6f) * pop_w;
    h -= pat_f * (0.095f + 0.08f * age_01) + pop_c * (0.140f + 0.09f * age_01);
    occ *= (1.0f - pat_w * (0.048f - 0.024f * han_ath) - pat_f * 0.06f - pop_c * 0.115f);
    add_veins(clamp01((1.0f - smoothstep01(0.02f, 0.15f, v_n)) * ant_w * 0.55f + pop_w * 0.30f), 0.025f);
  } else if (tile == 2) {
    // Arms: sun-kissed deltoid/outer forearm, rosy olecranon elbow folds & subtle inner-forearm superficial veins
    const float ext_w = smoothstep01(0.10f, 0.78f, cth), flx_w = smoothstep01(0.10f, 0.78f, -cth);
    const float out_w = smoothstep01(-0.15f, 0.72f, sth), in_w = smoothstep01(-0.10f, 0.72f, -sth);
    const float arm_cuff_k = 1.0f - smoothstep01(0.74f, 0.88f, v_n) * han_ath;
    const float delt_w = smoothstep01(0.68f, 0.88f, v_n) * arm_cuff_k * clamp01(out_w + ext_w * 0.55f);
    add_freckles(clamp01(delt_w * 1.00f + smoothstep01(0.04f, 0.82f, v_n) * arm_cuff_k * clamp01(out_w * 0.85f + ext_w * 0.55f) * 0.86f), 0.024f - 0.016f * han_ath);
    const float olec_w = std::exp(-std::pow((v_n - 0.50f) / 0.064f, 2.0f)) * ext_w;
    const float ante_w = std::exp(-std::pow((v_n - 0.50f) / 0.050f, 2.0f)) * flx_w;
    const float olec_c = crease_wave(v_n - 0.50f + (m_med - 0.5f) * 0.012f, 118.0f, 3.0f) * olec_w;
    const float ante_c = crease_wave(v_n - 0.50f, 135.0f, 4.0f) * ante_w;
    hb += (olec_w * (0.145f - 0.095f * han_ath) * (0.75f + 0.25f * m_med) + ante_w * (0.044f - 0.026f * han_ath)) * vasc_vis;
    mel += olec_w * (0.032f - 0.020f * han_ath);
    sebum += delt_w * 0.085f - olec_w * (0.075f - 0.035f * han_ath);
    h -= olec_c * (0.145f + 0.10f * age_01) + ante_c * (0.115f + 0.06f * age_01);
    occ *= (1.0f - olec_w * (0.055f - 0.030f * han_ath) - olec_c * 0.10f - ante_c * 0.09f);
    const float in_fore = (1.0f - smoothstep01(0.46f, 0.62f, v_n)) * smoothstep01(0.01f, 0.08f, v_n) * clamp01(flx_w * 0.85f + in_w * 0.65f);
    add_veins(clamp01(in_fore * 0.68f + ante_w * 0.60f), 0.030f);
  } else if (tile == 3) {
    // Hands: rosy MCP/PIP/DIP knuckles, fingertips, warm palms, dorsal knuckle creases & subtle dorsal hand/wrist veins
    const float dors_w = smoothstep01(-0.05f, 0.58f, cth), palm_w = smoothstep01(-0.05f, 0.58f, -cth);
    const float wrist_k = 1.0f - smoothstep01(0.76f, 0.94f, v_n) * han_ath;
    const float tip_w = 1.0f - smoothstep01(0.02f, 0.11f, v_n);
    const float dip_w = std::exp(-std::pow((v_n - 0.135f) / 0.034f, 2.0f)) * dors_w;
    const float pip_w = std::exp(-std::pow((v_n - 0.295f) / 0.044f, 2.0f)) * dors_w;
    const float mcp_w = std::exp(-std::pow((v_n - 0.485f) / 0.052f, 2.0f)) * dors_w;
    const float dors_b = smoothstep01(0.46f, 0.60f, v_n) * (1.0f - smoothstep01(0.88f, 0.98f, v_n)) * dors_w;
    const float kn_w = clamp01(dip_w * 0.90f + pip_w + mcp_w * 0.88f);
    add_freckles(dors_b * 0.52f, 0.018f - 0.008f * han_ath);
    const float hand_hb_s = 1.0f - 0.42f * han_ath;
    hb += (tip_w * 0.195f + pip_w * 0.168f + dip_w * 0.155f + mcp_w * 0.145f +
           palm_w * wrist_k * smoothstep01(0.35f, 0.78f, v_n) * 0.135f) * hand_hb_s * vasc_vis;
    mel += kn_w * (0.016f - 0.006f * han_ath) - palm_w * wrist_k * (0.038f + 0.11f * p.melanin_01) * hand_hb_s;
    sebum += tip_w * 0.048f - kn_w * 0.058f;
    const float cr = clamp01(crease_wave(v_n - 0.295f + (m_fin - 0.5f) * 0.006f, 145.0f, 3.2f) * pip_w +
                             crease_wave(v_n - 0.135f + (m_fin - 0.5f) * 0.005f, 165.0f, 3.2f) * dip_w * 0.84f +
                             crease_wave(v_n - 0.485f + (m_med - 0.5f) * 0.008f, 115.0f, 3.2f) * mcp_w * 0.74f);
    h -= cr * (0.180f + 0.10f * age_01);
    occ *= (1.0f - cr * 0.14f - kn_w * 0.038f);
    add_veins(clamp01(dors_b * 0.80f + smoothstep01(0.80f, 0.96f, v_n) * palm_w * 0.64f), 0.042f);
  } else {
    // Feet: rosy malleoli, weight-bearing lateral heels, toe tips, dorsal toe/ankle creases & dorsal venous arch
    const float dors_w = smoothstep01(-0.05f, 0.58f, cth), plant_w = smoothstep01(-0.05f, 0.58f, -cth);
    const float side_w = smoothstep01(0.32f, 0.86f, std::fabs(sth));
    const float ank_k = 1.0f - smoothstep01(0.72f, 0.90f, v_n) * han_ath;
    const float toe_w = 1.0f - smoothstep01(0.04f, 0.22f, v_n);
    const float mall_w = std::exp(-std::pow((v_n - 0.82f) / 0.085f, 2.0f)) * side_w * ank_k;
    const float heel_w = smoothstep01(0.56f, 0.78f, v_n) * (1.0f - smoothstep01(0.86f, 0.96f, v_n)) * ank_k * clamp01(plant_w * 0.85f + side_w * 0.72f);
    const float arch_d = smoothstep01(0.28f, 0.46f, v_n) * (1.0f - smoothstep01(0.76f, 0.92f, v_n)) * dors_w;
    const float foot_hb_s = 1.0f - 0.42f * han_ath;
    hb += (toe_w * 0.165f + mall_w * 0.135f + heel_w * 0.185f + plant_w * ank_k * 0.095f) * foot_hb_s * vasc_vis;
    mel += heel_w * 0.012f * foot_hb_s - plant_w * ank_k * (0.042f + 0.11f * p.melanin_01) * foot_hb_s;
    sebum += mall_w * 0.075f - heel_w * 0.072f;
    const float toe_c = crease_wave(v_n - 0.18f, 145.0f, 3.2f) * std::exp(-std::pow((v_n - 0.18f) / 0.042f, 2.0f)) * dors_w;
    const float ank_c = crease_wave(v_n - 0.80f, 115.0f, 3.6f) * std::exp(-std::pow((v_n - 0.80f) / 0.048f, 2.0f)) * dors_w;
    h -= toe_c * 0.130f + ank_c * 0.115f;
    occ *= (1.0f - toe_c * 0.105f - ank_c * 0.095f - heel_w * 0.042f);
    add_veins(arch_d * 0.76f, 0.036f);
  }
  if (p.is_hannah_1to1) hand_foot_micro::apply_hand_foot_micro(tile, u, v, v_n, cth, sth, px, py, pz, tseed, han_ath, p.is_male, h, occ, mel, hb, pheo, sebum);
  if (p.age_years > 58.0f) {
    geriatric_90y::apply_body_tile_90y(tile, v_n, cth, sth, px, py, pz, tseed, p.age_years, p.is_male,
                                       mel_shield, pheo_boost, vasc_vis, m_mac, m_med, m_fin,
                                       h, occ, mel, hb, pheo, sebum);
  }
  return {clampf(h, -0.55f, 0.45f), clampf(occ, 0.52f, 1.0f), clamp01(mel), clamp01(hb), clamp01(pheo), clamp01(sebum)};
}

}  // namespace

ProceduralSkinMapParams build_procedural_skin_map_params(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const physiology::SkinPhysiologyState& skin_phys,
    const anatomy::FaceHeadBuildResult& face_res,
    int face_res_px,
    int eye_res_px) noexcept {
  const auto gp = evaluate_human_genotype(genotype);
  ProceduralSkinMapParams p{};
  p.face_res = std::clamp(face_res_px, 256, 8192);
  p.eye_res = std::clamp(eye_res_px, 128, 2048);

  // Deterministic character-specific seed from preset_id string
  uint32_t h = 2166136261u;
  for (char c : genotype.preset_id) {
    h ^= static_cast<uint8_t>(c);
    h *= 16777619u;
  }
  p.seed = (h == 0u) ? 0x51A42030u : h;
  p.is_male = (genome.sex == BiologicalSex::Male);
  p.is_hannah_1to1 = (genotype.preset_id == "hannah_moeller");
  p.is_kira_1to1 = (genotype.preset_id == "kira_neumann");
  p.is_lukas_1to1 = (genotype.preset_id == "lukas_weber");
  p.is_sabine_1to1 = (genotype.preset_id == "sabine_sova2");
  p.age_years = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  p.melanin_01 = clampf(skin_phys.shader.pigment[0], 0.014f, 0.46f);
  p.pheomelanin_01 = clampf(skin_phys.shader.pigment[1], 0.01f, 0.20f);
  p.jaundice_01 = clamp01(skin_phys.shader.pigment[3]);
  p.freckle_01 = clamp01(skin_phys.shader.surface[0]);
  p.sebum_01 = clamp01(skin_phys.shader.surface[1]);
  p.elastosis_01 = clamp01(skin_phys.shader.surface[3]);
  p.beard_shadow_01 = p.is_male ? clamp01(0.18f + 0.82f * genotype.beard_grooming_01) : 0.0f;
  p.hair_graying_01 = clamp01(gp.hair_graying_fraction_01);
  p.eyebrow_scar_01 = clamp01(genotype.markings.eyebrow_scar_01);
  p.cheek_burn_01 = clamp01(genotype.markings.cheek_burn_scar_01);
  p.epicanthus_01 = (gp.hair_curl == HairCurlClass::Type1A) ? 0.72f : 0.0f;
  p.smile_01 = clamp01(face_res.shader.face_marks[3]);
  p.frown_01 = clamp01(face_res.shader.face_marks[2] - p.elastosis_01);
  p.franks_sign_01 = clamp01(face_res.resolved_auricle.franks_sign_crease_01);
  p.cerumen_wet_01 = clamp01(face_res.resolved_auricle.cerumen_wet_01);
  p.nasal_bifid_01 = clamp01(face_res.resolved_nasal.tip_bifidity_01);
  p.nasal_erythema_01 = clamp01(std::max(face_res.resolved_nasal.rhinitis_congestion_01 * 0.75f,
                                         face_res.resolved_nasal.rhinorrhea_01 * 0.85f));
  p.iris_melanin_01 = clamp01(face_res.shader.iris_color[3]);
  p.iris_rgb[0] = face_res.shader.iris_color[0];
  p.iris_rgb[1] = face_res.shader.iris_color[1];
  p.iris_rgb[2] = face_res.shader.iris_color[2];
  p.pupil_radius_01 = clampf(face_res.shader.iris_params[0], 0.118f, 0.755f);
  return p;
}

ProceduralSkinMapPack synthesize_procedural_skin_maps(const ProceduralSkinMapParams& p) {
  ProceduralSkinMapPack out{};
  const int R = std::clamp(p.face_res, 256, 8192);
  const int ER = std::clamp(p.eye_res, 128, 2048);
  out.face_res = R;
  out.eye_res = ER;
  const size_t N = static_cast<size_t>(R) * static_cast<size_t>(R);

  // Compact memory footprint enabling true 8K (8192x8192) procedural skin synthesis (~70% less peak RAM!):
  // Pack chromo & micro RGBA directly per pixel, keeping only `height_f` for the 3x3 Sobel normal pass!
  std::vector<float> height_f(N, 0.0f);
  std::vector<uint8_t> cap_tree;
  out.face_chromo_rgba.resize(N * 4u);
  out.face_micro_rgba.resize(N * 4u);
  out.face_height_u8.resize(N);
  out.face_pheo_u8.resize(N);

  // Phase H11/K1: Pre-splat hero 8K biophysical freckles & nevi in parallel disjoint row bands (100% bit-exact!).
  std::vector<uint8_t> h_spot_eu;
  std::vector<uint8_t> h_spot_ph;
  const bool use_hero_spots = (p.is_hannah_1to1 && p.freckle_01 > 0.05f) || p.is_kira_1to1 || p.is_lukas_1to1 || p.is_sabine_1to1;
  if (use_hero_spots) {
    h_spot_eu.assign(N, 0u);
    h_spot_ph.assign(N, 0u);
    const float f_rf = static_cast<float>(R), inv_rf = 1.0f / f_rf;
    const size_t n_sp = p.is_kira_1to1 ? kira_pigment::kNumSpots
                        : (p.is_lukas_1to1 ? lukas_pigment::kNumSpots
                        : (p.is_sabine_1to1 ? sabine_pigment::kNumSpots : hannah_pigment::kNumSpots));
    const float han_y_sp = (p.is_hannah_1to1 && !p.is_kira_1to1 && !p.is_lukas_1to1 && !p.is_sabine_1to1)
                               ? (1.0f - smoothstep01(34.0f, 48.0f, p.age_years)) : 0.0f;
    const float u_asp = 1.0f + 0.14f * han_y_sp;
    struct SpotBox { float uc, vc, inv_r, d_eu, d_ph; int x0, x1, y0, y1; uint32_t seed; };
    std::vector<SpotBox> spots(n_sp);
    for (size_t si = 0; si < n_sp; ++si) {
      uint16_t u16 = 0u, v16 = 0u; uint8_t r8 = 0u, eu8 = 0u, ph8 = 0u;
      if (p.is_kira_1to1) { const auto& sp = kira_pigment::kPigmentSpots[si]; u16 = sp.u16; v16 = sp.v16; r8 = sp.r8; eu8 = sp.eu8; ph8 = sp.ph8; }
      else if (p.is_lukas_1to1) { const auto& sp = lukas_pigment::kPigmentSpots[si]; u16 = sp.u16; v16 = sp.v16; r8 = sp.r8; eu8 = sp.eu8; ph8 = sp.ph8; }
      else if (p.is_sabine_1to1) { const auto& sp = sabine_pigment::kPigmentSpots[si]; u16 = sp.u16; v16 = sp.v16; r8 = sp.r8; eu8 = sp.eu8; ph8 = sp.ph8; }
      else { const auto& sp = hannah_pigment::kPigmentSpots[si]; u16 = sp.u16; v16 = sp.v16; r8 = sp.r8; eu8 = sp.eu8; ph8 = sp.ph8; }
      const float uc = static_cast<float>(u16) * (1.0f / 65535.0f), vc = static_cast<float>(v16) * (1.0f / 65535.0f);
      const float r_uv = std::max(0.00055f, static_cast<float>(r8) * (0.012f / 255.0f) * (1.0f - 0.08f * han_y_sp));
      spots[si] = {uc, vc, 1.0f / r_uv, static_cast<float>(eu8) * (0.28f / 255.0f), static_cast<float>(ph8) * (0.35f / 255.0f),
                   std::max(0, static_cast<int>(std::floor((uc - r_uv * 2.45f) * f_rf))),
                   std::min(R - 1, static_cast<int>(std::ceil((uc + r_uv * 2.45f) * f_rf))),
                   std::max(0, static_cast<int>(std::floor((vc - r_uv * 2.45f) * f_rf))),
                   std::min(R - 1, static_cast<int>(std::ceil((vc + r_uv * 2.45f) * f_rf))),
                   p.seed ^ static_cast<uint32_t>(si * 2654435761u + 911u)};
    }
    bs::parallel_for_range(0u, static_cast<size_t>(R), [&](size_t yb, size_t ye) {
      const int y_lo = static_cast<int>(yb), y_hi = static_cast<int>(ye) - 1;
      for (const auto& sp : spots) {
        if (sp.y1 < y_lo || sp.y0 > y_hi) continue;
        const int py0 = std::max(sp.y0, y_lo), py1 = std::min(sp.y1, y_hi);
        for (int py = py0; py <= py1; ++py) {
          const float pv = (static_cast<float>(py) + 0.5f) * inv_rf;
          const float dv_s = (pv - sp.vc) * sp.inv_r;
          for (int px = sp.x0; px <= sp.x1; ++px) {
            const float pu = (static_cast<float>(px) + 0.5f) * inv_rf;
            const float du_s = (pu - sp.uc) * sp.inv_r * u_asp;
            const float r2 = du_s * du_s + dv_s * dv_s;
            if (r2 > 5.8f) continue;
            const float edge_n = (vnoise2(pu * 480.0f, pv * 480.0f, sp.seed) - 0.5f) * (0.34f - 0.10f * han_y_sp);
            const float w = std::exp(-std::max(0.0f, r2 * (1.10f - 0.18f * han_y_sp + edge_n)));
            const size_t tidx = static_cast<size_t>(py * R + px);
            const float cur_eu = static_cast<float>(h_spot_eu[tidx]) * (0.45f / 255.0f);
            const float cur_ph = static_cast<float>(h_spot_ph[tidx]) * (0.45f / 255.0f);
            h_spot_eu[tidx] = to_u8((cur_eu + w * sp.d_eu) * (1.0f / 0.45f));
            h_spot_ph[tidx] = to_u8((cur_ph + w * sp.d_ph) * (1.0f / 0.45f));
          }
        }
      }
    }, 8u);
  }

  const float age_01 = clamp01((p.age_years - 20.0f) / 60.0f);
  const float inv_R = 1.0f / static_cast<float>(R);
  // Biophysical melanin optical shielding & pheomelanin dermal warmth factors (Fitzpatrick I-VI):
  // High epidermal eumelanin naturally attenuates superficial capillary/tear-trough visibility & sharp white-roll contrast,
  // whereas elevated MC1R pheomelanin amplifies warm ephelides & papillary blush readability!
  const float mel_shield = clamp01(1.12f - p.melanin_01 * 2.45f);
  const float pheo_boost = clampf(0.85f + p.pheomelanin_01 * 2.80f, 0.85f, 1.40f);

  // Pre-generate Layer 4B: Recursive Branching Micro-Capillary Telangiectasia (parallel row-band rasterization)
  if (age_01 > 0.22f) {
    cap_tree.assign(N, 0u);
    std::vector<CapSeg> cap_segs;
    cap_segs.reserve(768u);
    const float cap_age_s = smoothstep01(0.22f, 0.72f, age_01);
    for (float sx : {-1.0f, 1.0f}) {
      const float u_ala = 0.5000f + sx * 0.0365f;
      const float v_ala = 0.4560f;
      for (int k = 0; k < 5; ++k) {
        const uint32_t cs = p.seed ^ static_cast<uint32_t>((k + 1) * 19937 + (sx > 0 ? 11 : 73));
        const float ju = (hash21(k, 1, cs) - 0.5f) * 0.008f, jv = (hash21(k, 2, cs) - 0.5f) * 0.012f;
        const float ang = (sx > 0.0f ? 0.35f : (kPi - 0.35f)) + (hash21(k, 3, cs) - 0.5f) * 1.1f;
        grow_capillary_tree(cap_segs, R, u_ala + ju, v_ala + jv, ang,
                            0.018f + 0.010f * age_01, 0.00055f, (0.20f + 0.22f * age_01) * cap_age_s, 3, cs);
      }
      if (age_01 > 0.32f) {
        for (int k = 0; k < 6; ++k) {
          const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 31337 + (sx > 0 ? 97 : 211));
          const float uc = 0.50f + sx * (0.065f + 0.045f * hash21(k, 4, cs));
          const float vc = 0.46f + 0.06f * (hash21(k, 5, cs) - 0.5f);
          grow_capillary_tree(cap_segs, R, uc, vc, hash21(k, 6, cs) * 2.0f * kPi,
                              0.016f, 0.00048f, 0.14f * cap_age_s, 2, cs);
        }
      }
    }
    if (!cap_segs.empty()) {
      bs::parallel_for_range(0u, static_cast<size_t>(R), [&](size_t yb, size_t ye) {
        for (const auto& sg : cap_segs) stamp_cap_seg_band(cap_tree, R, sg, static_cast<int>(yb), static_cast<int>(ye));
      }, 8u);
    }
  }

  // Pre-generate Layer 5B: 4 unique deterministic subtle melanocytic nevi (natural beauty marks / tiny moles)
  struct Nevus { float u, v, r, mel_boost, bump; };
  std::array<Nevus, 4> nevi{};
  for (size_t ni = 0; ni < nevi.size(); ++ni) {
    const uint32_t ns = hash_u32(p.seed + static_cast<uint32_t>(ni * 65537u + 911u));
    const float side = (ns & 1u) ? 1.0f : -1.0f;
    nevi[ni].u = 0.50f + side * (0.045f + 0.110f * (static_cast<float>((ns >> 1u) & 255u) / 255.0f));
    nevi[ni].v = 0.24f + 0.48f * (static_cast<float>((ns >> 9u) & 255u) / 255.0f);
    // Keep moles cleanly clear of eye fissure and vermilion lip
    if (std::fabs(nevi[ni].v - 0.57f) < 0.045f && std::fabs(nevi[ni].u - 0.50f) < 0.095f) nevi[ni].v -= 0.08f;
    if (std::fabs(nevi[ni].v - 0.366f) < 0.040f && std::fabs(nevi[ni].u - 0.50f) < 0.055f) nevi[ni].u += side * 0.05f;
    nevi[ni].r = 0.0018f + 0.0016f * (static_cast<float>((ns >> 17u) & 255u) / 255.0f);
    nevi[ni].mel_boost = 0.26f + 0.20f * (static_cast<float>((ns >> 25u) & 127u) / 127.0f);
    nevi[ni].bump = 0.25f;
  }

  // Deterministic subtle biological L/R facial micro-asymmetry (prevents uncanny mirrored CG twin look!)
  const float asym_brow_v = (hash21(17, 31, p.seed) - 0.5f) * 0.0036f;
  const float asym_lid_v  = (hash21(23, 47, p.seed) - 0.5f) * 0.0022f;
  const float asym_nl_d   = (hash21(41, 59, p.seed) - 0.5f) * 0.16f;
  const float asym_cheek  = (hash21(67, 83, p.seed) - 0.5f) * 0.045f;

  // Main 11-layer biophysical pixel pass over the 2D cylindrical facial UV atlas (parallel row stripes for 4K/8K speed!)
  const float han_ath_face = p.is_hannah_1to1 ? (1.0f - smoothstep01(34.0f, 48.0f, p.age_years)) : 0.0f;
  auto eval_face_rows = [&](int y_begin, int y_end) {
    for (int py = y_begin; py < y_end; ++py) {
      const float v = (static_cast<float>(py) + 0.5f) * inv_R;
      for (int px = 0; px < R; ++px) {
        const float u = (static_cast<float>(px) + 0.5f) * inv_R;
        const size_t idx = static_cast<size_t>(py * R + px);
        const float du = u - 0.5000f;
        const float adu = std::fabs(du);
        const float side_sgn = (du >= 0.0f) ? 1.0f : -1.0f;
        // Full-body, limb, articular, acral & dedicated female NAC atlas tiles (strictly outside BFAC0001 head UV!)
        if ((v >= 0.666f && v <= 0.820f && (u <= 0.220f || u >= 0.780f)) || (u <= 0.220f && v <= 0.220f)) {
          const BodyAtlasTexel bt = eval_body_atlas_texel(u, v, R, p, age_01, mel_shield, pheo_boost, 0.30f + 0.70f * mel_shield);
          height_f[idx] = bt.h;
          out.face_height_u8[idx] = to_u8((bt.h + 1.00f) / 1.55f);
          out.face_pheo_u8[idx] = to_u8(bt.pheo);
          out.face_chromo_rgba[idx * 4u + 0u] = to_u8(bt.mel);
          out.face_chromo_rgba[idx * 4u + 1u] = to_u8(bt.hb);
          out.face_chromo_rgba[idx * 4u + 2u] = (px == 0 && py == 0 && p.is_male) ? 255u : 0u;
          out.face_chromo_rgba[idx * 4u + 3u] = 0u;
          out.face_micro_rgba[idx * 4u + 2u] = to_u8(bt.occ);
          out.face_micro_rgba[idx * 4u + 3u] = to_u8(bt.sebum);
          continue;
        }
        float px_foll_ao = 0.0f;
        float px_sebum_add = 0.0f;

      // --- 1. Regional Histological Zone Masks anchored to exact BFAC0001 UVs ---
      const float eye_du = adu - 0.0608f;
      const float eye_dv = v - 0.5631f;
      const float d_eye = std::hypot(eye_du / 0.036f, eye_dv / 0.030f);
      const float periorb_m = std::exp(-d_eye * d_eye * 1.15f);
      const float nose_bridge_m = std::exp(-std::pow(adu / 0.028f, 2.0f)) *
                                  smoothstep01(0.440f, 0.480f, v) * (1.0f - smoothstep01(0.585f, 0.635f, v));
      const float nose_tip_m = std::exp(-std::pow(adu / 0.032f, 2.0f)) *
                               std::exp(-std::pow((v - 0.474f) / 0.036f, 2.0f));
      const float alar_crease_m = std::exp(-std::pow((adu - 0.034f) / 0.011f, 2.0f)) *
                                  std::exp(-std::pow((v - 0.464f) / 0.022f, 2.0f));
      const float medial_cheek_m = std::exp(-std::pow((adu - 0.058f) / 0.034f, 2.0f)) *
                                   std::exp(-std::pow((v - 0.468f) / 0.048f, 2.0f));
      const float malar_m = std::exp(-std::pow((adu - 0.088f) / 0.052f, 2.0f)) *
                            std::exp(-std::pow((v - 0.485f) / 0.058f, 2.0f));
      const float forehead_m = std::exp(-std::pow(adu / 0.125f, 2.0f)) *
                               smoothstep01(0.655f, 0.705f, v) * (1.0f - smoothstep01(0.835f, 0.895f, v));
      const float chin_m = std::exp(-std::pow(adu / 0.052f, 2.0f)) *
                           std::exp(-std::pow((v - 0.228f) / 0.055f, 2.0f));
      const float ear_m = smoothstep01(0.215f, 0.248f, adu) * smoothstep01(0.41f, 0.46f, v) *
                          (1.0f - smoothstep01(0.59f, 0.64f, v));

      // --- 2. High-Resolution Vermilion Lip Field & White-Roll Border ---
      const LipField lip = eval_lip_field(u, v, p.seed, han_ath_face);

      // --- 3. Anatomical Langer-Line Rotated `Cristae Cutis` Micro-Islands & `Sulci Cutis` Furrows ---
      const float ang_l = eval_facial_langer_angle(u, v);
      const float cl = std::cos(ang_l), sl = std::sin(ang_l);
      const float lu = (u * cl - v * sl);
      const float lv = (u * sl + v * cl);

      // Subtle organic domain warp so micro-islands never align into synthetic rows
      const float wx = (fbm2(u * 26.0f, v * 26.0f, p.seed + 13u, 3) - 0.5f) * 0.008f;
      const float wy = (fbm2(u * 26.0f + 7.1f, v * 26.0f + 3.4f, p.seed + 29u, 3) - 0.5f) * 0.008f;

      // Phase H26/H73 Fine Silky Young-Adult `Cristae Cutis` Micro-Topography (`210` on 22y young skin -> ~0.9 mm
      // velvet micro-pores; transitions smoothly to refined `152` on geriatric skin without cracked-mud cobbles!)
      const float cell_sc1 = std::lerp(210.0f, 152.0f, p.elastosis_01);
      const float cell_sc2 = cell_sc1 * 1.85f;
      const auto v_pri = voronoi2((lu + wx) * cell_sc1 * 1.18f, (lv + wy) * cell_sc1 * 0.86f, p.seed + 101u);
      const auto v_sec = voronoi2((lu - wy * 0.6f) * cell_sc2, (lv + wx * 0.6f) * cell_sc2, p.seed + 211u);

      const float sulcus_pri = 1.0f - smoothstep01(0.015f, 0.240f, v_pri.edge);
      const float sulcus_sec = 1.0f - smoothstep01(0.018f, 0.260f, v_sec.edge);
      const float crista_dome = std::sqrt(clamp01(1.0f - v_pri.f1 * v_pri.f1 * 1.12f)) * 0.68f +
                                std::sqrt(clamp01(1.0f - v_sec.f1 * v_sec.f1 * 1.12f)) * 0.32f;

      const float non_lip = 1.0f - lip.vermilion_01;
      const float fh_silky = 1.0f - 0.46f * forehead_m * (1.0f - p.elastosis_01);
      const float micro_zone_amp = non_lip * (1.0f - 0.56f * periorb_m) * (0.76f + 0.16f * p.elastosis_01) * fh_silky;
      const float cheek_langer = (medial_cheek_m * 0.90f + malar_m * 0.85f) * non_lip *
                                 std::sin((lv + wy * 0.55f) * 760.0f + (lu + wx * 0.45f) * 145.0f) *
                                 (0.55f + 0.45f * vnoise2(u * 42.0f, v * 42.0f, p.seed + 293u));
      // Phase H16/H42 8K Hairline_Temple_L Fine Horizontal Forehead Langer Silk-Striations & Subtle 26y Expression Lines
      // (`Side_view_left_head-part_2k.png` 1:1: 3 delicate shallow horizontal forehead micro-creases catching raking light!)
      const float fore_langer = forehead_m * non_lip *
                                std::sin((v + wy * 0.45f) * 820.0f + (u + wx * 0.35f) * 38.0f) *
                                (0.52f + 0.48f * vnoise2(u * 38.0f + 1.9f, v * 38.0f, p.seed + 301u));
      const float fore_26y_cr = p.is_hannah_1to1
                                    ? (std::pow(1.0f - std::fabs(std::sin((v + wy * 0.50f) * 235.0f + 0.6f)), 4.2f) *
                                       forehead_m * non_lip * (1.0f - smoothstep01(0.085f, 0.135f, adu)) * 0.14f)
                                    : 0.0f;
      const float nose_relief = clamp01(nose_tip_m * 0.95f + nose_bridge_m * 0.75f);
      // Pure C-infinity elliptical Gaussian under-eye orbicularis folds & lateral smile crinkles
      // (eliminates rectangular boxcar vertical shadow walls beneath both eyes in v255!)
      const auto ue_rel = young_skin_polish::eval_smooth_undereye_relief(adu, v, wx, non_lip, age_01, p.smile_01);
      // Phase H31/H33/K24 Silky Cobblestone Dermal Pillows + refined young-Hannah cheek micro-scale (preserves crisp nose!)
      const float kira_velvet = p.is_kira_1to1 ? (0.26f + 0.44f * nose_tip_m) : (1.0f - 0.24f * han_ath_face * (1.0f - nose_relief));
      float h = (crista_dome * (0.285f + 0.028f * nose_relief + 0.020f * p.elastosis_01) -
                 sulcus_pri * (0.195f + 0.032f * nose_relief + 0.085f * p.elastosis_01) -
                 sulcus_sec * (0.052f + 0.014f * nose_relief + 0.035f * p.elastosis_01)) * micro_zone_amp * kira_velvet +
                cheek_langer * (0.024f + 0.020f * age_01) + fore_langer * (0.018f + 0.018f * age_01) -
                fore_26y_cr + ue_rel.dh;
      // Phase H19/H25/H40/H48/K20 Luminous Clean Forehead/Cheek Relief + Smooth C-infinity Under-Eye Shadowing!
      const float youth_clean_occ = 1.0f - 0.50f * (1.0f - nose_relief) * (1.0f - p.elastosis_01);
      float occ = 1.0f - (sulcus_pri * (0.21f + 0.14f * nose_relief + 0.07f * p.elastosis_01) +
                          sulcus_sec * (0.08f + 0.06f * nose_relief)) * micro_zone_amp * youth_clean_occ -
                  ue_rel.occ_drop;

      // --- 4. Stage 4.22 + Phase H5 Refined Sebaceous & Eccrine Micro-Pores (Full Map SNR, Silky Young Shading!) ---
      const float pore_zone = clamp01(nose_tip_m * 0.90f + nose_bridge_m * 0.48f + medial_cheek_m * 0.78f +
                                      chin_m * 0.46f + forehead_m * 0.30f + malar_m * 0.28f) *
                              non_lip * (1.0f - 0.94f * periorb_m);
      if (pore_zone > 0.03f) {
        // Phase H26 Smooth Above-Nyquist Sebaceous Funnels (`p_sc = 238..190`) + glossy perifollicular collagen rings!
        const float p_sc = std::lerp(238.0f, 190.0f, nose_tip_m * 0.6f + medial_cheek_m * 0.4f);
        const float langer_stretch = 1.0f + (0.12f + 0.26f * age_01) * (medial_cheek_m + malar_m * 0.7f);
        const auto vp1 = voronoi2((lu + wx * 0.45f) * (p_sc / langer_stretch),
                                  (lv + wy * 0.45f) * (p_sc * langer_stretch), p.seed + 307u);
        const float p_rad = (0.145f + 0.078f * (nose_tip_m + medial_cheek_m * 0.6f) + 0.042f * (p.is_male ? 1.0f : 0.0f)) *
                            (0.65f + 0.70f * vp1.cell_id);
        const float pit1 = (1.0f - smoothstep01(0.0f, p_rad, vp1.f1));
        const float pit1_sq = pit1 * pit1;
        const float collar = std::exp(-std::pow((vp1.f1 - p_rad * 1.18f) / (p_rad * 0.45f), 2.0f)) * 0.22f;
        const auto vp2 = voronoi2((lu - wy * 0.35f) * 380.0f, (lv + wx * 0.35f) * 380.0f, p.seed + 331u);
        const float pit2 = (1.0f - smoothstep01(0.0f, 0.17f * (0.7f + 0.6f * vp2.cell_id), vp2.f1));
        const float pit2_sq = pit2 * pit2 * (0.15f + 0.13f * nose_tip_m);
        h += (collar - pit1_sq * 0.52f - pit2_sq * 0.22f) * pore_zone * (1.0f - 0.24f * han_ath_face * (1.0f - nose_relief));
        occ *= (1.0f - (pit1_sq * 0.34f + pit2_sq * 0.15f) * pore_zone * youth_clean_occ * (1.0f - 0.22f * han_ath_face * (1.0f - nose_relief)));
        // Ultra-clean 25y skin pores (pure 3D normal micro-dimple relief -- ZERO dark pepper dots on forehead/cheeks!)
        px_foll_ao += (pit1_sq * 0.008f + pit2_sq * 0.004f) * pore_zone * nose_tip_m;
      }

      // --- 5. Vermilion Lip Relief + Raised White Roll + Philtrum Columns + Mentolabial Sulcus ---
      h += lip.fissure_h * 0.88f + lip.white_roll_01 * 0.24f;
      // Subtle twin vertical philtral columns descending from nasal base to Cupid's bow peaks (8K Panel 2!)
      const float phil_v = smoothstep01(0.382f, 0.402f, v) * (1.0f - smoothstep01(0.435f, 0.455f, v));
      const float phil_ridge = (std::exp(-std::pow((adu - 0.0112f) / 0.0044f, 2.0f)) -
                                0.62f * std::exp(-std::pow(adu / 0.0066f, 2.0f))) * phil_v;
      h += phil_ridge * 0.14f;
      // Subtle curved horizontal mentolabial sulcus beneath lower lip separating lip cushion from chin prominence
      const float ml_sulc = std::exp(-std::pow((v - (0.288f + adu * adu * 6.5f)) / 0.0072f, 2.0f)) *
                            (1.0f - smoothstep01(0.024f, 0.052f, adu)) * non_lip;
      // Phase H41 Authentic Fine Curved Perioral / Nasolabial Smile-Dimple Creases flanking mouth corners (`v209` REF 1:1!)
      const float po_v_env = smoothstep01(0.305f, 0.335f, v) * (1.0f - smoothstep01(0.415f, 0.448f, v)) * non_lip;
      const float po_u_arc = 0.056f + 0.016f * smoothstep01(0.440f, 0.320f, v);
      const float po_asym = (side_sgn > 0.0f) ? 1.35f : 0.85f;
      const float po_crease = std::exp(-std::pow((adu - po_u_arc + wx * 0.35f) / 0.0022f, 2.0f)) * po_v_env * po_asym;
      const float po_inner  = std::exp(-std::pow((adu - (po_u_arc - 0.0065f) + wx * 0.25f) / 0.0018f, 2.0f)) *
                              smoothstep01(0.320f, 0.348f, v) * (1.0f - smoothstep01(0.388f, 0.412f, v)) * non_lip * 0.65f;
      h -= ml_sulc * 0.34f + (po_crease * 0.46f + po_inner * 0.28f) * (0.75f + 0.45f * p.smile_01);
      occ *= (1.0f - clamp01(-lip.fissure_h) * 0.28f - ml_sulc * 0.14f - (po_crease * 0.18f + po_inner * 0.10f));
      // Do NOT add dark lash-tint `px_foll_ao` under lower lip (prevents charcoal chin smudge in 8K Col 5!)
      occ = clamp01(occ + lip.white_roll_01 * 0.10f);

      // --- 6. Periorbital Micro-Anatomy (Soft-Fleshy Supratarsal Double-Eyelid Fold, Pretarsal Cushion & Tightline) ---
      const float lid_arc_v = (p.is_male ? 0.611f : (p.is_kira_1to1 ? 0.5960f : (p.is_hannah_1to1 ? 0.6015f : 0.6075f))) + asym_lid_v * side_sgn +
                              (p.is_male ? 0.0072f : (p.is_kira_1to1 ? 0.0046f : (p.is_hannah_1to1 ? 0.0060f : 0.0056f))) *
                                  std::sin(std::pow(clamp01((adu - 0.024f) / (p.is_hannah_1to1 ? 0.058f : 0.068f)), p.is_hannah_1to1 ? 0.88f : 1.0f) * kPi) -
                              0.0065f * p.epicanthus_01 * (1.0f - smoothstep01(0.025f, 0.056f, adu));
      const float lid_lat_end = p.is_hannah_1to1 ? (1.0f - smoothstep01(0.074f, 0.087f, adu)) : (1.0f - smoothstep01(0.090f, 0.106f, adu));
      const float lid_crease = std::exp(-std::pow((v - lid_arc_v) / (p.is_kira_1to1 ? 0.0018f : (p.is_hannah_1to1 ? 0.0026f : 0.0024f)), 2.0f)) *
                               smoothstep01(0.021f, 0.034f, adu) * lid_lat_end;
      const float lid_pillow = std::exp(-std::pow((v - (lid_arc_v - 0.0082f)) / 0.0058f, 2.0f)) *
                               smoothstep01(0.024f, 0.038f, adu) * (1.0f - smoothstep01(p.is_hannah_1to1 ? 0.074f : 0.084f, p.is_hannah_1to1 ? 0.086f : 0.098f, adu));
      const float lid_hood = p.is_hannah_1to1
                                 ? (std::exp(-std::pow((v - (lid_arc_v + 0.0058f)) / 0.0052f, 2.0f)) *
                                    smoothstep01(0.022f, 0.036f, adu) * (1.0f - smoothstep01(0.075f, 0.089f, adu)))
                                 : 0.0f;
      const float pt_pleat = std::sin((adu - 0.052f) * 940.0f + wx * 24.0f) * lid_pillow * (1.0f - lid_crease * 0.7f);
      h += lid_pillow * (p.is_hannah_1to1 ? 0.62f : 0.54f) + lid_hood * 0.34f + pt_pleat * 0.09f - lid_crease * (p.is_hannah_1to1 ? 1.88f : 1.92f);
      occ *= (1.0f - lid_crease * (p.is_hannah_1to1 ? 0.74f : 0.78f) - std::max(0.0f, -pt_pleat) * 0.08f);
      px_foll_ao += lid_crease * (p.is_hannah_1to1 ? 0.19f : 0.15f);
      px_sebum_add += lid_pillow * (p.is_hannah_1to1 ? 0.24f : 0.24f) + lid_hood * 0.09f;

      // Subtle soft feathered follicular brow-bed skin shadow synced to arched 3D-projected brow UV (Hannah vs sleek Kira!)
      const float brow_t = clamp01((adu - 0.018f) / 0.074f);
      const float brow_v_ref = (p.is_male ? 0.632f : (p.is_kira_1to1 ? 0.625f : 0.623f)) +
                               (p.is_male ? 0.006f : (p.is_kira_1to1 ? 0.0115f : 0.0155f)) * std::sin(std::pow(brow_t, p.is_kira_1to1 ? 1.35f : 1.40f) * kPi * (p.is_kira_1to1 ? 0.90f : 0.92f)) -
                               (p.is_male ? 0.004f : (p.is_kira_1to1 ? 0.0042f : 0.0052f)) * smoothstep01(0.65f, 1.0f, brow_t);
      const float brow_bed = std::exp(-std::pow((v - brow_v_ref) / (p.is_male ? 0.0105f : (p.is_hannah_1to1 ? (0.0054f + 0.0006f * han_ath_face) : 0.0062f)), 2.0f)) *
                             smoothstep01(0.018f, 0.032f, adu) * (1.0f - smoothstep01(0.084f, 0.098f, adu));
      const float han_brow_med = p.is_hannah_1to1
                                     ? ((0.30f - 0.22f * han_ath_face) + (0.70f + 0.22f * han_ath_face) * smoothstep01(0.06f * han_ath_face, 0.34f + 0.04f * han_ath_face, brow_t)) *
                                           (1.0f - (0.52f + 0.06f * han_ath_face) * smoothstep01(0.58f + 0.02f * han_ath_face, 1.0f, brow_t))
                                     : 1.0f;
      px_foll_ao += brow_bed * han_brow_med * ((p.is_kira_1to1 ? 0.14f : (p.is_hannah_1to1 ? (0.075f - 0.040f * han_ath_face) : 0.28f)) - (p.is_hannah_1to1 ? 0.02f : 0.07f) * age_01);

      // Subtle natural upper palpebral lash-root tightline confined strictly inside the real palpebral fissure
      const float up_rim_v = 0.578f + 0.0056f * std::sin(clamp01((adu - 0.028f) / 0.048f) * kPi);
      const float up_lash_band = std::exp(-std::pow((v - up_rim_v) / 0.0019f, 2.0f)) *
                                 smoothstep01(0.028f, 0.038f, adu) * (1.0f - smoothstep01(0.068f, 0.077f, adu));
      const float lash_dots = 0.78f + 0.22f * (0.5f + 0.5f * std::sin(u * 1950.0f));
      px_foll_ao += up_lash_band * lash_dots * (p.is_hannah_1to1 ? 0.22f : 0.14f);

      const float lo_rim_v = 0.553f - 0.0032f * std::sin(clamp01((adu - 0.030f) / 0.046f) * kPi);
      const float lo_waterline = std::exp(-std::pow((v - lo_rim_v) / 0.0024f, 2.0f)) *
                                 smoothstep01(0.030f, 0.040f, adu) * (1.0f - smoothstep01(0.066f, 0.075f, adu));
      const float lo_lash_soft = std::exp(-std::pow((v - (lo_rim_v - 0.0008f)) / 0.0020f, 2.0f)) *
                                 smoothstep01(0.034f, 0.046f, adu) * (1.0f - smoothstep01(0.066f, 0.074f, adu));
      const auto pt_rel = young_skin_polish::eval_smooth_pretarsal_relief(adu, v, lo_rim_v, age_01, p.smile_01);
      h += pt_rel.dh;
      occ *= (1.0f - pt_rel.occ_drop);
      px_foll_ao += lo_lash_soft * lash_dots * 0.04f;

      // --- 7. Dynamic Age + FACS Anatomical Expression Wrinkles (Mip-Safe 1.5-4 mm Organic Valleys!) ---
      const float wr_w = clamp01(age_01 * 0.92f + p.elastosis_01 * 0.35f);
      const float wr_warp = (fbm2(u * 18.0f, v * 18.0f, p.seed + 419u, 3) - 0.5f) * 0.012f;
      const float wr_break = 0.58f + 0.42f * fbm2(u * 14.0f + 2.3f, v * 14.0f + 5.7f, p.seed + 443u, 2);
      float wrinkle_d = 0.0f;
      if (wr_w > 0.05f || p.smile_01 > 0.15f || p.frown_01 > 0.15f) {
        // 7a. Horizontal frontalis forehead valleys (broad mip-safe 2-3 mm organic curves w/ flanking dermal pillows!)
        const float fh_sig = std::sin((v + wr_warp * 0.65f) * 245.0f);
        const float fh_cr = std::pow(1.0f - std::fabs(fh_sig), 2.7f) * forehead_m * wr_w * wr_break;
        // 7b. Vertical glabellar "11" furrows between eyebrows
        const float gl_m = std::exp(-std::pow((adu - 0.011f) / 0.014f, 2.0f)) *
                           std::exp(-std::pow((v - 0.655f) / 0.034f, 2.0f));
        const float gl_cr = std::pow(1.0f - std::fabs(std::sin((adu + wr_warp * 0.25f) * 380.0f)), 2.5f) *
                            gl_m * clamp01(wr_w * 0.65f + p.frown_01 * 0.42f * (0.20f + 0.80f * age_01));
        // 7c. Radial periorbital crow's feet (deepened by Duchenne smile!)
        const float cf_du = adu - 0.088f;
        const float cf_dv = v - 0.562f;
        const float cf_m = std::exp(-(cf_du * cf_du / (0.028f * 0.028f) + cf_dv * cf_dv / (0.032f * 0.032f))) *
                           smoothstep01(0.070f, 0.088f, adu);
        const float cf_ang = std::atan2(cf_dv, std::max(0.004f, cf_du + 0.024f));
        const float cf_cr = std::pow(1.0f - std::fabs(std::sin(cf_ang * 7.2f + wr_warp * 42.0f)), 2.6f) *
                            cf_m * clamp01(wr_w * 0.92f + p.smile_01 * 0.68f);
        // 7d. Nasolabial fold crease sweeping from alar wing past mouth corner (subtle biological L/R depth variance!)
        const float nl_u_ref = 0.036f + (0.460f - v) * 0.34f;
        const float nl_m = std::exp(-std::pow((adu - nl_u_ref) / 0.0085f, 2.0f)) *
                           smoothstep01(0.320f, 0.355f, v) * (1.0f - smoothstep01(0.445f, 0.475f, v));
        const float nl_cr = nl_m * clamp01((0.20f + wr_w * 0.78f + p.smile_01 * 0.52f) * (1.0f + asym_nl_d * side_sgn));
        // 7e. Fine vertical perioral lines above upper lip (55y+)
        const float po_m = std::exp(-std::pow(adu / 0.044f, 2.0f)) *
                           std::exp(-std::pow((v - 0.402f) / 0.016f, 2.0f)) * non_lip;
        const float po_cr = std::pow(1.0f - std::fabs(std::sin(u * 560.0f + wr_warp * 28.0f)), 2.8f) *
                            po_m * smoothstep01(0.32f, 0.95f, age_01) * 0.60f;

        const float ger_wr = smoothstep01(66.0f, 92.0f, p.age_years);
        wrinkle_d = clamp01((fh_cr * (0.76f + 0.42f * ger_wr) + gl_cr * (0.82f + 0.34f * ger_wr) +
                             cf_cr * (0.78f + 0.48f * ger_wr) + nl_cr * (0.68f + 0.46f * ger_wr) + po_cr));
        h -= wrinkle_d * (0.84f + 0.38f * ger_wr);
        occ *= (1.0f - wrinkle_d * (0.58f + 0.22f * ger_wr));
        px_foll_ao += wrinkle_d * (0.30f + 0.18f * ger_wr);
      }
      // Subtle physiological horizontal anterior neck skin rings (delicate on 25y young skin -> zero dark neck scratch!)
      if (v > 0.06f && v < 0.23f && adu < 0.18f) {
        const float y_neck_z = smoothstep01(0.06f, 0.10f, v) * (1.0f - smoothstep01(0.19f, 0.23f, v)) *
                               (1.0f - smoothstep01(0.10f, 0.18f, adu));
        const float y_neck_line = std::pow(1.0f - std::fabs(std::sin((v + wr_warp * 0.45f) * 165.0f)), 5.5f) * y_neck_z;
        h -= y_neck_line * (0.09f + 0.36f * age_01);
        occ *= (1.0f - y_neck_line * (0.07f + 0.18f * age_01));
        px_foll_ao += y_neck_line * (0.02f + 0.10f * age_01);
      }

      // --- 8. Chromophore Fields: Multi-Frequency Melanin, Freckles, Lentigines, Moles & Blush ---
      const float n_mac = fbm2(u * 9.5f, v * 9.5f, p.seed + 503u, 4);
      const float n_med = fbm2(u * 34.0f, v * 34.0f, p.seed + 607u, 3);
      const float n_fin = vnoise2(u * 120.0f, v * 120.0f, p.seed + 709u);

      // Base epidermal melanin variation (rich organic multi-frequency mottle + gentle natural sun-kissed T-zone!)
      const bool has_hero_mac = p.is_hannah_1to1 || p.is_kira_1to1 || p.is_lukas_1to1 || p.is_sabine_1to1;
      float mac_d_mel = 0.0f, mac_d_hb = 0.0f, mac_d_ven = 0.0f, mac_f_dens = 0.0f, mac_env = 0.0f;
      if (p.is_hannah_1to1) {
        const auto s = hannah_pigment::sample_macro_chromophores(u, v);
        mac_d_mel = s.d_mel; mac_d_hb = s.d_hb; mac_d_ven = s.d_ven; mac_f_dens = s.f_dens; mac_env = s.env;
      } else if (p.is_kira_1to1) {
        const auto s = kira_pigment::sample_macro_chromophores(u, v);
        mac_d_mel = s.d_mel; mac_d_hb = s.d_hb; mac_d_ven = s.d_ven; mac_f_dens = s.f_dens; mac_env = s.env;
      } else if (p.is_lukas_1to1) {
        const auto s = lukas_pigment::sample_macro_chromophores(u, v);
        mac_d_mel = s.d_mel; mac_d_hb = s.d_hb; mac_d_ven = s.d_ven; mac_f_dens = s.f_dens; mac_env = s.env;
      } else if (p.is_sabine_1to1) {
        const auto s = sabine_pigment::sample_macro_chromophores(u, v);
        mac_d_mel = s.d_mel; mac_d_hb = s.d_hb; mac_d_ven = s.d_ven; mac_f_dens = s.f_dens; mac_env = s.env;
      }
      const float han_ath = han_ath_face;
      float pheo_bal = 0.50f + (p.is_sabine_1to1 ? (0.20f * mac_env * non_lip)
                                                 : (p.is_kira_1to1 ? (-0.22f * mac_env * non_lip)
                                                                   : (han_ath * (0.195f * non_lip - 0.045f * lip.vermilion_01))));
      const float fh_smooth = 1.0f - 0.58f * forehead_m * (1.0f - age_01);
      const float hero_mel_off = p.is_lukas_1to1 ? -0.016f : (p.is_kira_1to1 ? -0.020f : (p.is_sabine_1to1 ? -0.092f : (0.015f + 0.024f * han_ath)));
      const float hero_mel_mul = p.is_lukas_1to1 ? 1.05f : (p.is_kira_1to1 ? 1.12f : (p.is_sabine_1to1 ? 1.05f : 1.15f));
      const auto han_fw = young_skin_polish::eval_hannah_young_freckle_weights(
          p.is_hannah_1to1, p.age_years, adu, v, nose_bridge_m, nose_tip_m, medial_cheek_m, malar_m);
      float mel = 0.50f + (n_mac - 0.5f) * (has_hero_mac ? 0.06f : 0.17f) +
                  (n_med - 0.5f) * (has_hero_mac ? 0.032f : 0.11f) * fh_smooth * han_fw.noise_calm +
                  (n_fin - 0.5f) * (has_hero_mac ? 0.014f : 0.036f) * fh_smooth * han_fw.noise_calm +
                  (has_hero_mac ? ((std::max(mac_d_mel, -0.055f) + hero_mel_off * mac_env) * hero_mel_mul * non_lip)
                                : (forehead_m * 0.020f + nose_bridge_m * 0.016f + malar_m * 0.026f)) +
                  (p.is_lukas_1to1 ? (lip.vermilion_01 * 0.028f)
                                   : (han_ath * lip.vermilion_01 * (0.085f + 0.020f * smoothstep01(0.348f, 0.362f, v)))) -
                  (p.is_kira_1to1 ? ((clamp01(nose_bridge_m + nose_tip_m * 0.85f) * 0.054f + forehead_m * 0.022f) * non_lip) : 0.0f) -
                  lip.white_roll_01 * (0.062f + 0.055f * mel_shield);

      // Phase H4/H11/K1/v230 Living Asymmetric Natural MC1R/IRF4 Ephelides Freckles (140-segment calibrated!):
      // Balanced optical depth across Hannah, Kira, Lukas & Sabine eliminates burnt-orange nose overdrive (-15..-27 L*)!
      if (has_hero_mac && !h_spot_eu.empty()) {
        const float sp_eu = static_cast<float>(h_spot_eu[idx]) * (0.45f / 255.0f) * non_lip;
        const float sp_ph = static_cast<float>(h_spot_ph[idx]) * (0.45f / 255.0f) * non_lip;
        const float nose_fr_damp = p.is_kira_1to1
                                       ? (1.0f - 0.48f * clamp01(nose_bridge_m + nose_tip_m))
                                       : ((p.is_lukas_1to1 || p.is_sabine_1to1)
                                              ? (1.0f - 0.30f * clamp01(nose_bridge_m + nose_tip_m))
                                              : 1.0f);
        // Softly blended warm golden-wheat sun freckles across nose bridge & malar cheeks on young Hannah (0 change to 90y!)
        const float han_fr_zone = (0.72f + 0.72f * clamp01(nose_bridge_m * 1.12f + nose_tip_m * 0.84f + medial_cheek_m * 1.18f + malar_m * 1.32f + forehead_m * 0.28f)) * han_fw.spot_mul;
        const float han_eu_k = std::lerp(2.45f, 1.34f, han_ath) * han_fr_zone;
        const float han_ph_k = std::lerp(2.65f, 1.82f, han_ath) * han_fr_zone;
        mel += sp_eu * nose_fr_damp * (p.is_lukas_1to1 ? 2.00f : (p.is_kira_1to1 ? 2.85f : (p.is_sabine_1to1 ? 2.45f : han_eu_k)));
        pheo_bal += sp_ph * nose_fr_damp * (p.is_lukas_1to1 ? 1.25f : (p.is_kira_1to1 ? 1.65f : (p.is_sabine_1to1 ? 2.45f : han_ph_k))) - mac_d_ven * 1.20f * non_lip;
        // Phase H45 Pure 3-View 8K Ear-to-Ear Fused Freckle Cloud (mip-safe smooth golden-wheat blend on young Hannah!)
        const float micro_env = clamp01(mac_f_dens) * non_lip * (1.0f - 0.88f * periorb_m);
        if (micro_env > 0.03f && (p.freckle_01 > 0.05f || p.is_kira_1to1 || p.is_lukas_1to1 || p.is_sabine_1to1)) {
          const float f_warp_u = u + (n_med - 0.5f) * 0.006f + (n_fin - 0.5f) * 0.002f;
          const float f_warp_v = v + (n_fin - 0.5f) * 0.006f - (n_med - 0.5f) * 0.002f;
          const float fr3_f = 355.0f - 75.0f * han_ath;
          const float fr4_f = 560.0f - 160.0f * han_ath;
          const auto vf3 = voronoi2(f_warp_u * fr3_f, f_warp_v * fr3_f, p.seed + 977u);
          const auto vf4 = voronoi2(f_warp_u * fr4_f, f_warp_v * fr4_f, p.seed + 1013u);
          const float b3 = (vf3.cell_id > (p.is_kira_1to1 ? 0.36f : (0.44f + 0.08f * han_ath)))
                               ? std::pow(1.0f - smoothstep01(0.0f, (0.40f + 0.06f * han_ath) + 0.10f * vf3.cell_id, vf3.f1), 1.25f - 0.15f * han_ath) * (0.45f + 0.55f * vf3.cell_id)
                               : 0.0f;
          const float b4 = (vf4.cell_id > (p.is_kira_1to1 ? 0.40f : (0.48f + 0.08f * han_ath)))
                               ? std::pow(1.0f - smoothstep01(0.0f, (0.36f + 0.06f * han_ath) + 0.10f * vf4.cell_id, vf4.f1), 1.25f - 0.15f * han_ath) * (0.40f + 0.60f * vf4.cell_id)
                               : 0.0f;
          const float cloud_m = smoothstep01(0.34f, 0.74f, fbm2(f_warp_u * 78.0f, f_warp_v * 78.0f, p.seed + 1049u, 3)) * (0.24f - 0.18f * han_ath);
          const float k_m_gain = p.is_kira_1to1 ? 0.28f : (p.is_lukas_1to1 ? 0.22f : (p.is_sabine_1to1 ? 0.24f : (std::lerp(0.28f, 0.11f, han_ath) * han_fw.micro_mul)));
          mel += clamp01(b3 * 0.50f + b4 * 0.22f + cloud_m) * micro_env * nose_fr_damp * k_m_gain * std::max(0.55f, mel_shield);
          if (p.is_kira_1to1 || p.is_lukas_1to1 || p.is_sabine_1to1 || p.is_hannah_1to1) {
            const float fr_ph = p.is_kira_1to1 ? 0.07f : (p.is_sabine_1to1 ? 0.10f : (p.is_hannah_1to1 ? (0.125f * han_fw.micro_mul * han_ath) : 0.05f));
            pheo_bal += clamp01(b3 * 0.46f + b4 * 0.24f) * micro_env * nose_fr_damp * fr_ph;
          }
        }
      } else {
        const float freck_asym = 0.78f + 0.44f * vnoise2(u * 13.5f + 2.7f, v * 13.5f - 1.3f, p.seed + 809u);
        const float freck_zone = clamp01((nose_bridge_m * 1.55f + nose_tip_m * 0.96f + medial_cheek_m * 1.48f +
                                          malar_m * 0.98f + forehead_m * 0.52f + chin_m * 0.24f) * freck_asym) *
                                 non_lip * (1.0f - 0.88f * periorb_m);
        if (p.freckle_01 > 0.02f && freck_zone > 0.02f && mel_shield > 0.05f) {
          const float f_warp_u = u + (n_med - 0.5f) * 0.009f + (n_fin - 0.5f) * 0.003f;
          const float f_warp_v = v + (n_fin - 0.5f) * 0.009f - (n_med - 0.5f) * 0.003f;
          const auto vf1 = voronoi2(f_warp_u * 112.0f, f_warp_v * 112.0f, p.seed + 811u);
          const auto vf2 = voronoi2(f_warp_u * 224.0f, f_warp_v * 224.0f, p.seed + 919u);
          const auto vf3 = voronoi2(f_warp_u * 355.0f, f_warp_v * 355.0f, p.seed + 977u);
          const auto vf4 = voronoi2(f_warp_u * 540.0f, f_warp_v * 540.0f, p.seed + 1013u);
          const float f_clust = smoothstep01(0.20f, 0.68f, n_mac * 0.54f + n_med * 0.46f);
          // 4-scale soft subdermal-feathered golden-taupe sun-freckles (cloudy overlapping organic edges matching 8K Col 3!)
          const float blob1 = (vf1.cell_id > (0.58f - 0.28f * p.freckle_01))
                                  ? std::pow(1.0f - smoothstep01(0.0f, 0.44f + 0.14f * vf1.cell_id, vf1.f1), 1.35f) * (0.55f + 0.45f * vf1.cell_id)
                                  : 0.0f;
          const float blob2 = (vf2.cell_id > (0.54f - 0.26f * p.freckle_01))
                                  ? std::pow(1.0f - smoothstep01(0.0f, 0.40f + 0.12f * vf2.cell_id, vf2.f1), 1.30f) * (0.50f + 0.50f * vf2.cell_id)
                                  : 0.0f;
          const float blob3 = (vf3.cell_id > (0.52f - 0.24f * p.freckle_01))
                                  ? std::pow(1.0f - smoothstep01(0.0f, 0.36f + 0.10f * vf3.cell_id, vf3.f1), 1.25f) * (0.45f + 0.55f * vf3.cell_id)
                                  : 0.0f;
          const float blob4 = (vf4.cell_id > (0.58f - 0.22f * p.freckle_01))
                                  ? std::pow(1.0f - smoothstep01(0.0f, 0.32f + 0.10f * vf4.cell_id, vf4.f1), 1.25f) * (0.38f + 0.62f * vf4.cell_id)
                                  : 0.0f;
          const float solar_cloud = smoothstep01(0.42f, 0.78f, fbm2(f_warp_u * 68.0f, f_warp_v * 68.0f, p.seed + 1049u, 3)) * 0.28f;
          const float fr_val = clamp01(blob1 * 0.66f + blob2 * 0.58f + blob3 * 0.44f + blob4 * 0.34f + solar_cloud) *
                               f_clust * freck_zone * p.freckle_01 * mel_shield * (0.85f + 0.15f * pheo_boost);
          mel += fr_val * 0.62f;
        }
      }

      // Mature solar lentigines (subtle age spots on 50y+ cheekbones & temples)
      if (age_01 > 0.35f) {
        const auto vl = voronoi2(u * 42.0f + wx * 12.0f, v * 42.0f + wy * 12.0f, p.seed + 1031u);
        const float lent = (vl.cell_id > 0.87f) ? (1.0f - smoothstep01(0.06f, 0.26f, vl.f1)) : 0.0f;
        mel += lent * smoothstep01(0.35f, 0.90f, age_01) * (malar_m + forehead_m * 0.6f) * 0.085f;
      }

      // Unique deterministic natural beauty marks / melanocytic nevi (Hannah & Kira use their 8K extracted maps above!)
      if (!has_hero_mac) {
        for (const auto& nv : nevi) {
          const float dn = std::hypot((u - nv.u) / nv.r, (v - nv.v) / nv.r);
          if (dn < 2.2f) {
            const float mw = std::exp(-dn * dn * 1.4f);
            mel += mw * nv.mel_boost;
            h += mw * nv.bump;
          }
        }
      }

      // Balanced physiological facial dermal perfusion (soft rosy malar blush + medial canthus caruncle warmth, ZERO orange nose stripe!)
      const float vasc_vis = 0.30f + 0.70f * mel_shield;
      const float alar_asym = 0.65f + 0.55f * vnoise2(u * 48.0f + 3.1f, v * 48.0f, p.seed + 1409u);
      const float cap_val = cap_tree.empty() ? 0.0f : static_cast<float>(cap_tree[idx]) * (1.0f / 255.0f);
      const float med_canthus = std::exp(-std::pow((adu - 0.031f) / 0.0065f, 2.0f)) *
                                std::exp(-std::pow((v - 0.560f) / 0.0060f, 2.0f));
      // Phase H6 Anatomical Perioral Pallor Halo (orbicularis-oris slightly paler ring framing lip white roll)
      // + living papillary cheek-apple & nasal-base rose flush matching `head_transparent_background_2k.png`!
      const float perioral_halo = std::exp(-std::pow(adu / 0.062f, 2.0f)) *
                                  std::exp(-std::pow((v - 0.352f) / 0.044f, 2.0f)) * non_lip;
      const float eryth_mottle = (fbm2(u * 21.0f + 4.3f, v * 21.0f - 2.1f, p.seed + 1423u, 3) - 0.5f) *
                                 (has_hero_mac ? 0.12f : 0.22f) * non_lip;
      // Phase K21/v241 Balanced Natural Dermal Perfusion (calms Kira +2.4 a*/+4.6 b* warmth, restores Sabine warm peach!)
      const float malar_hb_w = p.is_hannah_1to1 ? (0.11f + 0.038f * han_ath) : (p.is_kira_1to1 ? 0.18f : (p.is_lukas_1to1 ? 0.12f : 0.24f));
      const float kira_rose_base = p.is_kira_1to1 ? (0.012f * non_lip) : (p.is_sabine_1to1 ? (0.028f * non_lip) : (0.010f * han_ath * non_lip));
      float hb = 0.45f + kira_rose_base + (n_mac - 0.5f) * (has_hero_mac ? 0.08f : 0.16f) + (n_med - 0.5f) * (has_hero_mac ? 0.065f : 0.11f) +
                 (n_fin - 0.5f) * (has_hero_mac ? 0.020f : 0.048f) + eryth_mottle - perioral_halo * 0.014f * vasc_vis +
                 (has_hero_mac ? ((mac_d_hb - (p.is_kira_1to1 ? 0.06f : (p.is_lukas_1to1 ? 0.06f : (p.is_sabine_1to1 ? -0.02f : 0.14f))) * mac_env) * 0.62f * non_lip) : 0.0f) +
                 (malar_m * (malar_hb_w + asym_cheek * side_sgn) * pheo_boost + medial_cheek_m * (0.055f + 0.018f * han_ath) +
                  periorb_m * 0.055f * (1.0f - 0.78f * lid_crease) + nose_tip_m * (0.042f + 0.016f * han_ath) + alar_crease_m * 0.092f * alar_asym +
                  ear_m * (0.22f + 0.035f * han_ath) + chin_m * 0.065f + cap_val * 0.12f) * vasc_vis +
                 lip.vermilion_01 * ((p.is_hannah_1to1 ? (0.24f - 0.54f * han_ath) : (p.is_lukas_1to1 ? 0.31f : 0.27f)) *
                                     (1.0f - (p.is_hannah_1to1 ? 0.08f : 0.0f) * smoothstep01(0.349f, 0.362f, v))) +
                 lo_waterline * (0.08f + 0.035f * han_ath) + med_canthus * 0.16f;
      // Lukas signature right-cheek mole papule deperfusion (triggers strictly on sp_eu >= 0.095, zero effect on freckles)
      const float mole_pap = p.is_lukas_1to1 ? (smoothstep01(0.095f, 0.175f, static_cast<float>(h_spot_eu[idx]) * (0.45f / 255.0f)) * non_lip) : 0.0f;
      if (mole_pap > 0.01f) hb -= mole_pap * 0.22f;

      // Stage 4.25 Geriatric 68-95y lip perfusion loss & xerotic sebum attenuation;
      // all facial rhytids, mild lentigines & smooth photoaging are synthesized cleanly in
      // `geriatric_90y::apply_face_90y` directly below (single pass -> zero Nyquist sand static!).
      const float ger_f = smoothstep01(68.0f, 92.0f, p.age_years);
      float ger_sebum_mul = 1.0f;
      if (ger_f > 0.02f) {
        hb -= lip.vermilion_01 * 0.16f * ger_f;
        ger_sebum_mul = 1.0f - 0.56f * ger_f;
      }
      if (p.age_years > 58.0f) {
        geriatric_90y::apply_face_90y(u, v, adu, side_sgn, p.seed, p.age_years, mel_shield, pheo_boost,
                                      non_lip, lip.vermilion_01, forehead_m, malar_m, medial_cheek_m,
                                      chin_m, periorb_m, wr_warp, n_mac, n_med, n_fin,
                                      h, occ, mel, hb, pheo_bal, px_foll_ao, ger_sebum_mul);
      }

      // Living natural infraorbital tear-trough shadow crescent (soft healthy under-eye tone on young Hannah)
      const float tt_v_curve = 0.533f - 0.008f * smoothstep01(0.028f, 0.068f, adu);
      const float tear_tr = std::exp(-std::pow((adu - 0.046f) / 0.020f, 2.0f)) *
                            std::exp(-std::pow((v - tt_v_curve) / 0.013f, 2.0f));
      px_foll_ao += tear_tr * ((0.095f - 0.026f * han_ath) + 0.24f * age_01) * (0.45f + 0.55f * mel_shield);
      pheo_bal -= tear_tr * 0.11f * han_ath * non_lip;

      // Stage 4.14 + Phase H13/H15 Cavity Realism: Crisp dark recessed anatomical nostril vestibule apertures
      // (`adu = 0.0140, v = 0.445`) + soft subnasal underside shadow shelf (`v ~ 0.438`, strictly below `nose_occ` test!)
      const float nostril_cav = std::exp(-std::pow((adu - 0.0140f) / 0.0044f, 2.0f)) *
                                std::exp(-std::pow((v - 0.445f) / 0.0046f, 2.0f));
      if (nostril_cav > 0.02f) {
        h -= nostril_cav * 0.92f;
        occ *= (1.0f - nostril_cav * 0.92f);
        mel += nostril_cav * 0.42f;
        hb -= nostril_cav * 0.28f;
        px_foll_ao += nostril_cav * 0.94f;
      }
      const float subn_sh = std::exp(-std::pow(adu / 0.023f, 2.0f)) *
                            std::exp(-std::pow((v - 0.436f) / 0.0080f, 2.0f)) *
                            (1.0f - smoothstep01(0.446f, 0.454f, v));
      if (subn_sh > 0.02f) {
        occ *= (1.0f - subn_sh * 0.28f);
        px_foll_ao += subn_sh * 0.26f;
      }
      if (p.nasal_bifid_01 > 0.04f && nose_tip_m > 0.05f) {
        const float bif_uv = std::exp(-std::pow(adu / 0.0042f, 2.0f)) *
                             std::exp(-std::pow((v - 0.470f) / 0.015f, 2.0f));
        h -= bif_uv * 0.42f * p.nasal_bifid_01;
        occ *= (1.0f - bif_uv * 0.34f * p.nasal_bifid_01);
        px_foll_ao += bif_uv * 0.16f * p.nasal_bifid_01;
      }
      if (p.nasal_erythema_01 > 0.04f && (alar_crease_m > 0.04f || nose_tip_m > 0.04f)) {
        const float ery_w = clamp01(alar_crease_m * 1.15f + nose_tip_m * 0.55f);
        hb += ery_w * 0.24f * p.nasal_erythema_01 * vasc_vis;
        px_sebum_add += ery_w * 0.28f * p.nasal_erythema_01;
      }

      // Stage 4.31 Clinical Disease Facial Cutaneous Phenotypes (Anemia Pallor applied to baseline BEFORE localized
      // inflammatory erythema so SLE Butterfly Rash, Cushing Plethora & Psoriasis Plaques remain clearly legible!)
      if (p.pallor_anemia_01 > 0.03f) {
        hb *= (1.0f - 0.66f * p.pallor_anemia_01);
        mel -= 0.12f * p.pallor_anemia_01 * non_lip;
      }
      if (p.sle_malar_rash_01 > 0.03f) {
        // Classic bilateral malar cheek wings + nasal bridge saddle STRICTLY sparing nasolabial folds!
        const float malar_wing = std::exp(-std::pow((adu - 0.068f) / 0.038f, 2.0f)) *
                                 std::exp(-std::pow((v - 0.488f) / 0.040f, 2.0f));
        const float bridge_saddle = std::exp(-std::pow(adu / 0.028f, 2.0f)) *
                                    std::exp(-std::pow((v - 0.512f) / 0.028f, 2.0f));
        const float nl_line_u = 0.027f + clamp01((0.468f - v) / 0.110f) * 0.025f;
        const float nl_spare = 1.0f - 0.92f * std::exp(-std::pow((adu - nl_line_u) / 0.011f, 2.0f)) *
                                          smoothstep01(0.35f, 0.44f, v) * (1.0f - smoothstep01(0.455f, 0.490f, v));
        const float papule = 0.72f + 0.28f * fbm2(u * 48.0f + wx * 6.0f, v * 48.0f + wy * 6.0f, p.seed + 3109u, 3);
        const float sle_m = clamp01((malar_wing * 1.15f + bridge_saddle * 0.95f) * nl_spare * papule) *
                            non_lip * (1.0f - smoothstep01(0.535f, 0.562f, v)) * p.sle_malar_rash_01;
        if (sle_m > 0.02f) {
          hb += sle_m * 0.64f;
          h += sle_m * 0.20f * (papule - 0.65f);
          px_sebum_add -= sle_m * 0.14f;
        }
      }
      if (p.cushing_plethora_01 > 0.03f) {
        const float ple_w = (std::exp(-std::pow((adu - 0.066f) / 0.052f, 2.0f)) *
                             std::exp(-std::pow((v - 0.455f) / 0.072f, 2.0f)) +
                             0.45f * std::exp(-std::pow(adu / 0.085f, 2.0f)) *
                                 std::exp(-std::pow((v - 0.645f) / 0.048f, 2.0f))) * non_lip;
        hb += clamp01(ple_w) * 0.40f * p.cushing_plethora_01;
      }
      if (p.addison_bronze_01 > 0.03f) {
        const float crease_boost = 1.0f + 0.55f * (1.0f - clamp01(occ));
        mel += (0.34f * crease_boost) * p.addison_bronze_01;
        if (lip.vermilion_01 > 0.15f) mel += 0.30f * lip.vermilion_01 * p.addison_bronze_01;  // Buccal/lip mucosal melanosis!
      }
      if (p.psoriasis_01 > 0.03f && v > 0.655f && adu < 0.175f) {
        const float p_env = smoothstep01(0.655f, 0.705f, v) * (1.0f - smoothstep01(0.755f, 0.795f, v));
        const float p_blob = smoothstep01(0.56f, 0.68f, fbm2(u * 24.0f, v * 24.0f, p.seed + 3221u, 3));
        const float p_scale = smoothstep01(0.45f, 0.78f, fbm2(u * 96.0f, v * 96.0f, p.seed + 3253u, 2));
        const float pso_m = p_env * p_blob * p.psoriasis_01;
        if (pso_m > 0.02f) {
          hb += pso_m * (0.48f * (1.0f - 0.65f * p_scale));
          mel -= pso_m * p_scale * 0.58f;  // Silvery-white micaceous scale over erythematous plaque base!
          h += pso_m * (0.35f + 0.45f * p_scale);
          px_sebum_add -= pso_m * 0.45f;
        }
      }

      // Stage 4.13 + Phase H13 External Ear UV Micro-Anatomy:
      // NOTE: 60% of BFAC0001 ear pinna clamps at `adu = 0.2500`, so full 3D helix/scapha/antihelix/concha geometry
      // & AO are sculpted in 3D inside `auricle_ear_system.cpp` (avoids painting vertical grey stripes on preauricular cheek!).
      // Keep only localized deep external auditory meatus shadow (`adu >= 0.242`), ABCC11 cerumen & Frank's sign crease!
      if (ear_m > 0.04f) {
        const float meatus_uv = std::exp(-std::pow((adu - 0.246f) / 0.0038f, 2.0f)) *
                                std::exp(-std::pow((v - 0.512f) / 0.020f, 2.0f)) * smoothstep01(0.239f, 0.245f, adu);
        px_foll_ao += meatus_uv * 0.48f;
        occ *= (1.0f - clamp01(meatus_uv * 0.52f));
        px_sebum_add += meatus_uv * (0.10f + 0.32f * p.cerumen_wet_01);
        // Strictly ear-confined (adu >= 0.228, ZERO front-face bleed!) thin-cartilage helix/lobule warmth & concha/scapha occlusion
        const float ear_strict = smoothstep01(0.228f, 0.243f, adu) * smoothstep01(0.415f, 0.448f, v) *
                                 (1.0f - smoothstep01(0.618f, 0.652f, v));
        if (ear_strict > 0.01f) {
          const float helix_w = smoothstep01(0.545f, 0.615f, v) * ear_strict;
          const float lobule_w = (1.0f - smoothstep01(0.445f, 0.500f, v)) * ear_strict;
          const float concha_uv = std::exp(-std::pow((v - 0.515f) / 0.036f, 2.0f)) * smoothstep01(0.236f, 0.246f, adu) * ear_strict;
          const float scapha_uv = std::exp(-std::pow((v - 0.570f) / 0.024f, 2.0f)) * smoothstep01(0.234f, 0.245f, adu) * ear_strict;
          hb += (helix_w * (0.105f + 0.068f * han_ath) + lobule_w * (0.088f + 0.058f * han_ath) + ear_strict * 0.045f * han_ath) * vasc_vis;
          pheo_bal += (helix_w * (0.065f + 0.050f * han_ath) + lobule_w * (0.052f + 0.045f * han_ath) + ear_strict * 0.035f * han_ath) * mel_shield * pheo_boost;
          occ *= (1.0f - clamp01(concha_uv * 0.24f + scapha_uv * 0.16f));
          px_sebum_add += (helix_w * 0.13f + lobule_w * 0.08f) * (1.0f - concha_uv * 0.7f);
          h += ((n_fin - 0.5f) * 0.045f - concha_uv * 0.10f) * ear_strict;
        }
        if (p.franks_sign_01 > 0.04f) {
          const float ev_t = clamp01((adu - 0.234f) / 0.014f);
          const float line_v = 0.470f - 0.042f * ev_t;
          const float fk_w = std::exp(-std::pow((v - line_v) / 0.0055f, 2.0f)) *
                             smoothstep01(0.232f, 0.236f, adu) * (1.0f - smoothstep01(0.244f, 0.249f, adu));
          h -= fk_w * 0.65f * p.franks_sign_01;
          occ *= (1.0f - fk_w * 0.45f * p.franks_sign_01);
          px_foll_ao += fk_w * 0.28f * p.franks_sign_01;
        }
      }

      // --- 9. Male Subdermal 5-O'Clock Beard Follicle Shadow + Feathered Brow Bed + Baby-Hair Hairline ---
      if (p.beard_shadow_01 > 0.02f) {
        const float must_m = std::exp(-std::pow(adu / 0.048f, 2.0f)) *
                             std::exp(-std::pow((v - 0.408f) / 0.020f, 2.0f)) * non_lip;
        const float jaw_m = smoothstep01(0.145f, 0.200f, v) * (1.0f - smoothstep01(0.395f, 0.465f, v)) *
                            (1.0f - smoothstep01(0.155f, 0.215f, adu)) * non_lip;
        const float b_zone = clamp01(std::max(must_m, jaw_m));
        if (b_zone > 0.02f) {
          const auto vb = voronoi2(u * 460.0f, v * 460.0f, p.seed + 1201u);
          const float dot_b = 1.0f - smoothstep01(0.0f, 0.30f, vb.f1);
          const float dark_b = (1.0f - 0.68f * p.hair_graying_01) * p.beard_shadow_01;
          px_foll_ao += (0.32f + 0.44f * dot_b) * b_zone * dark_b;
        }
      }
      if (mole_pap > 0.01f) px_foll_ao += mole_pap * 0.17f;
      // Phase H28/K15 Soft feathered hair-stroke eyebrow follicular bed synced 1:1 beneath Hannah & lifted arched Kira brows!
      const float t_br = clamp01((adu - 0.018f) / 0.074f);
      const float br_arc_v = p.is_male
                                 ? (0.641f + asym_brow_v * side_sgn + 0.010f * std::sin(t_br * kPi * 0.84f) - 0.008f * t_br * t_br)
                                 : ((p.is_hannah_1to1 || p.is_kira_1to1)
                                        ? (brow_v_ref + asym_brow_v * side_sgn)
                                        : (0.628f + asym_brow_v * side_sgn +
                                           0.0115f * std::sin(std::pow(t_br, 0.92f) * kPi * 0.78f) -
                                           0.003f * t_br * t_br - 0.002f * (1.0f - t_br) * (1.0f - t_br)));
      const float br_h = (p.is_male ? 0.0115f : (p.is_kira_1to1 ? 0.0058f : (p.is_hannah_1to1 ? (0.0052f + 0.0007f * han_ath) : 0.0064f))) *
                         (1.0f - (p.is_hannah_1to1 ? (0.66f - 0.07f * han_ath) : 0.58f) * t_br * t_br);
      const float br_bed = std::exp(-std::pow((v - br_arc_v) / std::max(0.003f, br_h), 2.0f)) *
                           smoothstep01(0.016f, 0.032f, adu) * (1.0f - smoothstep01(0.080f, 0.098f, adu));
      const float br_stroke = p.is_hannah_1to1
                                  ? ((0.42f + 0.16f * han_ath) + (0.58f - 0.16f * han_ath) *
                                     (0.5f + 0.5f * std::sin((adu * 0.78f - (v - br_arc_v) * 0.64f) * (1850.0f - 400.0f * han_ath) + n_med * 5.2f)))
                                  : (0.65f + 0.35f * (0.5f + 0.5f * std::sin((adu * 0.82f - (v - br_arc_v) * 0.58f) * 1450.0f + n_med * 4.5f)));
      const float br_han_fade = p.is_hannah_1to1
                                    ? (((0.32f - 0.24f * han_ath) + (0.68f + 0.24f * han_ath) * smoothstep01(0.06f * han_ath, 0.34f + 0.05f * han_ath, t_br)) *
                                       (1.0f - (0.54f + 0.08f * han_ath) * smoothstep01(0.56f + 0.04f * han_ath, 1.0f, t_br)))
                                    : 1.0f;
      const float br_mel_w = (p.is_male ? 0.30f : (p.is_hannah_1to1 ? (0.145f - 0.070f * han_ath) : 0.22f)) + 0.12f * clamp01(p.melanin_01 * 3.5f) * (1.0f - 0.55f * han_ath);
      px_foll_ao += br_bed * br_stroke * br_han_fade * std::max(0.04f, br_mel_w - 0.14f * p.hair_graying_01);

      // Phase K21/H73 Exact BFAC0001-Calibrated Scalp Follicular Root-Shadow Bed synced 1:1 to lifted Hannah hairline!
      const float fem_arch_v = (!p.is_male)
                                   ? ((p.is_hannah_1to1 ? 0.016f : (p.is_kira_1to1 ? 0.044f : 0.014f)) +
                                      (p.is_kira_1to1 ? 0.0f : (0.008f * smoothstep01(0.022f, 0.068f, adu) *
                                                                (1.0f - smoothstep01(0.092f, 0.145f, adu)))))
                                   : 0.0f;
      const float temple_drop_v = p.is_kira_1to1 ? 0.056f : 0.090f;
      const float hl_v = 0.774f - temple_drop_v * smoothstep01(0.032f, 0.180f, adu) + fem_arch_v
                       + (n_mac - 0.5f) * 0.012f + (n_med - 0.5f) * 0.018f + (n_fin - 0.5f) * 0.008f;
      const float baby_h = smoothstep01(hl_v - (p.is_kira_1to1 ? 0.012f : 0.034f), hl_v + 0.018f, v);
      const float deep_scalp = smoothstep01(hl_v + 0.008f, hl_v + 0.052f, v);
      float foll_stipple = 0.0f;
      if (baby_h > 0.02f) {
        const auto vhl = voronoi2(u * 520.0f, v * 520.0f, p.seed + 1319u);
        foll_stipple = (1.0f - smoothstep01(0.0f, 0.34f, vhl.f1)) * baby_h;
      }
      const float blonde_root_soft = (!p.is_male && p.melanin_01 < 0.085f) ? 0.62f : 1.0f;
      px_foll_ao += (baby_h * (0.28f + 0.20f * n_fin) + foll_stipple * 0.22f + deep_scalp * 0.52f) *
                    (1.0f - 0.52f * p.hair_graying_01) * blonde_root_soft;
      occ *= (1.0f - (0.40f * deep_scalp + 0.14f * baby_h) * blonde_root_soft);

      // --- 10. Signature Healed Character Scars + Biophysical Cristae-Dome Sebum Lipid Micro-Film ---
      // Real living facial sebum pools microscopically on convex `crista_dome` plateaus & T-zone bony peaks
      // while drying inside `sulcus_pri` furrows, creating organic macro skin oiliness glints (never plastic sheen!).
      // Phase H6 Anatomical Zonal Hydro-Lipid Specular Sheen Map:
      // Glossy highlights on forehead bossing, nasal bridge/tip, upper malar cheek apple, white roll & chin bossing;
      // velvety matte across temples & lower lateral jawline (calibrated 1:1 to `head_transparent_background_2k.png`!)
      const float fore_boss = std::exp(-std::pow(adu / 0.078f, 2.0f)) * std::exp(-std::pow((v - 0.728f) / 0.058f, 2.0f));
      const float cheek_apple = std::exp(-std::pow((adu - 0.068f) / 0.032f, 2.0f)) * std::exp(-std::pow((v - 0.502f) / 0.036f, 2.0f));
      const float temple_matte = smoothstep01(0.110f, 0.165f, adu) * smoothstep01(0.56f, 0.64f, v);
      const float bony_sheen = (nose_bridge_m * 0.18f + nose_tip_m * 0.22f + alar_crease_m * 0.14f +
                                fore_boss * 0.14f + cheek_apple * 0.14f +
                                malar_m * 0.08f * (0.45f + 0.55f * p.smile_01) +
                                std::max(0.0f, phil_ridge) * 0.13f + chin_m * 0.10f) * non_lip * (1.0f - 0.55f * temple_matte);
      const float crista_oil_mod = clampf(0.84f + 0.24f * crista_dome - 0.18f * sulcus_pri, 0.55f, 1.18f) *
                                   (0.88f + 0.24f * n_med);
      // Phase K18 Velvety Matte-Satin Outdoor Summer Skin (`0.68x` sebum on Kira kills plastic oily glare in sun!)
      const float kira_seb_mul = p.is_kira_1to1 ? 0.68f : 1.0f;
      float sebum = clamp01(((p.sebum_01 * (0.34f + 0.66f * nose_tip_m + 0.54f * nose_bridge_m +
                                            0.46f * forehead_m + 0.30f * chin_m + 0.24f * medial_cheek_m +
                                            0.18f * malar_m) +
                              bony_sheen + px_sebum_add) * crista_oil_mod * ger_sebum_mul * kira_seb_mul) *
                                (1.0f - 0.78f * deep_scalp) +
                            lip.wet_line_01 * (0.64f * (1.0f - 0.58f * ger_f)) + lip.white_roll_01 * 0.14f +
                            lo_waterline * (0.36f + 0.10f * han_ath));
      if (p.eyebrow_scar_01 > 0.05f) {
        const float su = (u - 0.552f) * 0.78f + (v - 0.658f) * 0.62f;
        const float sv = -(u - 0.552f) * 0.62f + (v - 0.658f) * 0.78f;
        const float len_env = std::exp(-std::pow(sv / 0.030f, 2.0f));
        const float sc_m = std::exp(-std::pow(su / 0.0036f, 2.0f)) * len_env * p.eyebrow_scar_01;
        const float sc_rim = std::exp(-std::pow((std::fabs(su) - 0.0052f) / 0.0022f, 2.0f)) * len_env * p.eyebrow_scar_01;
        if (sc_m > 0.01f || sc_rim > 0.01f) {
          h = std::lerp(h, -0.72f, sc_m) + sc_rim * 0.24f;
          mel = std::lerp(mel, 0.24f, sc_m * 0.90f);
          hb = std::lerp(hb, 0.38f, sc_m * 0.65f) + sc_rim * 0.10f;
          px_foll_ao *= (1.0f - sc_m * 0.96f);
          sebum = std::max(sebum, sc_m * 0.74f);
        }
      }
      if (p.cheek_burn_01 > 0.05f) {
        const float bu = (u - 0.426f) / 0.028f;
        const float bv = (v - 0.492f) / 0.022f;
        const float b_ang = std::atan2(bv, bu);
        const float bd = std::hypot(bu, bv) + (n_med - 0.5f) * 0.42f;
        const float b_core = (1.0f - smoothstep01(0.32f, 0.92f, bd)) * p.cheek_burn_01;
        const float b_rim = std::exp(-std::pow((bd - 0.88f) / 0.24f, 2.0f)) * p.cheek_burn_01;
        const float b_rays = std::pow(0.5f + 0.5f * std::sin(b_ang * 9.0f + n_med * 3.5f), 4.0f) * b_rim * 0.45f;
        if (b_core > 0.01f || b_rim > 0.01f) {
          h = std::lerp(h, -0.32f + (n_fin - 0.5f) * 0.14f, b_core * 0.82f) - b_rays * 0.28f;
          mel = std::lerp(mel, 0.30f, b_core * 0.72f);
          hb = clamp01(hb + b_rim * 0.32f + b_core * 0.08f);
          sebum = std::max(sebum, (b_core * 0.66f + b_rays * 0.30f));
        }
      }

      if (han_ath > 1e-4f) {
        const auto h_fr = hannah_skin_detail::eval_hannah_multiscale_freckles(
            u, v, adu, n_mac, n_med, n_fin, nose_bridge_m, nose_tip_m, medial_cheek_m, malar_m, forehead_m,
            periorb_m, non_lip, p.freckle_01, mel_shield, han_ath, p.seed);
        hannah_skin_detail::apply_hannah_freckle_blend(h_fr, mel, pheo_bal, hb);
        hannah_skin_detail::apply_hannah_face_chromophores(
            u, v, adu, non_lip, lip.vermilion_01, lip.white_roll_01, up_lash_band, lash_dots,
            malar_m, nose_tip_m, forehead_m, n_mac, n_med, mel_shield, vasc_vis, han_ath, p.seed,
            mel, hb, pheo_bal, px_foll_ao, sebum);
      }

      // Seamless 360-deg lower-neck collar match to eval_body_atlas_texel upper-neck baseline strictly on young Hannah (< 0.5 dE!)
      if (han_ath > 1e-4f) {
        const float col_v = 0.144f + 0.30f * std::max(0.0f, adu - 0.08f) + 0.65f * std::max(0.0f, adu - 0.17f);
        const float neck_match = (1.0f - smoothstep01(col_v + 0.015f, col_v + 0.105f, v)) * han_ath * non_lip;
        if (neck_match > 1e-4f) {
          const auto n_tgt = hannah_skin_detail::eval_hannah_neck_match_targets(mel_shield, han_ath);
          const float m_tgt = n_tgt.mel_base + (n_mac - 0.5f) * 0.038f + (n_med - 0.5f) * 0.028f;
          const float h_tgt = n_tgt.hb_base + ((n_mac - 0.5f) * 0.042f + (n_med - 0.5f) * 0.034f) * vasc_vis;
          const float p_tgt = n_tgt.pheo_base + (n_mac - 0.5f) * 0.034f * mel_shield;
          mel = std::lerp(mel, m_tgt, neck_match);
          hb = std::lerp(hb, h_tgt, neck_match);
          pheo_bal = std::lerp(pheo_bal, p_tgt, neck_match);
          occ = std::lerp(occ, 0.955f, neck_match);
          sebum = std::lerp(sebum, 0.12f + 0.03f * han_ath + p.sebum_01 * 0.05f, neck_match * 0.85f);
        }
      }
      const auto lc_out = hannah_skin_detail::eval_lip_closure_shaping(adu, v, 0.3495f, han_ath);
      const float han_stom_keep = 1.0f - han_ath * (1.0f - smoothstep01(0.0468f, 0.0390f, adu));
      if (lip.vermilion_01 > 0.004f || lip.commissure_ao > 0.01f || lip.white_roll_01 > 0.01f) {
        lip_micro::apply_vermilion_micro_and_wet_gradient(
            u, v, lip.vermilion_01, lip.white_roll_01, lip.stomion_ao, lip.commissure_ao, lip.fissure_h,
            p.seed, p.age_years, p.is_male, han_ath, h, occ, mel, hb, pheo_bal, px_foll_ao, sebum);
      }

      height_f[idx] = h;
      out.face_height_u8[idx] = to_u8((h + 1.00f) / 1.55f);
      out.face_pheo_u8[idx] = to_u8(pheo_bal);
      out.face_chromo_rgba[idx * 4u + 0u] = to_u8(mel);
      out.face_chromo_rgba[idx * 4u + 1u] = to_u8(hb);
      out.face_chromo_rgba[idx * 4u + 2u] = to_u8(px_foll_ao + lip.commissure_ao * lc_out.comm_w + lip.stomion_ao * lc_out.stom_foll_w * han_stom_keep);
      out.face_chromo_rgba[idx * 4u + 3u] = to_u8(lip.vermilion_01);
      out.face_micro_rgba[idx * 4u + 2u] = to_u8(occ * (1.0f - lip.stomion_ao * lc_out.stom_occ_w * han_stom_keep) * (1.0f - 0.04f * lip.vermilion_01 * han_ath));
      out.face_micro_rgba[idx * 4u + 3u] = to_u8(sebum);
      }
    }
  };

  // Stride-interleaved 4-row stripe dispatch balances heavy facial zones evenly across worker chunks (bit-exact!).
  {
    constexpr size_t kRowBlock = 4u, kSpread = 16u;
    const size_t n_blk = (static_cast<size_t>(R) + kRowBlock - 1u) / kRowBlock;
    const size_t q = (n_blk + kSpread - 1u) / kSpread;
    bs::parallel_for(0u, kSpread * q, [&](size_t idx_b) {
      const size_t b = (idx_b % kSpread) * q + (idx_b / kSpread);
      if (b < n_blk) {
        const int y0 = static_cast<int>(b * kRowBlock);
        eval_face_rows(y0, std::min(R, y0 + static_cast<int>(kRowBlock)));
      }
    }, 1u);
  }

  // Parallel 3x3 Sobel tangent-space micro-relief gradient pass into BOTH `face_micro_rgba[0..1]` (8-bit WebGL2)
  // AND `face_normal_snorm16` (16-bit unquantized SNORM for 8K CPU path tracer -> ZERO 8-bit slope banding!)
  out.face_normal_snorm16.resize(N * 2u);
  const float sobel_gain = 0.48f * (static_cast<float>(R) / 1536.0f);
  bs::parallel_for_range(0u, static_cast<size_t>(R), [&](size_t yb, size_t ye) {
    for (int py = static_cast<int>(yb); py < static_cast<int>(ye); ++py) {
      const int ym = std::max(0, py - 1);
      const int yp = std::min(R - 1, py + 1);
      for (int px = 0; px < R; ++px) {
        const int xm = std::max(0, px - 1);
        const int xp = std::min(R - 1, px + 1);
        const size_t idx = static_cast<size_t>(py * R + px);
        const float dh_du = (height_f[static_cast<size_t>(ym * R + xp)] + 2.0f * height_f[static_cast<size_t>(py * R + xp)] +
                             height_f[static_cast<size_t>(yp * R + xp)]) -
                            (height_f[static_cast<size_t>(ym * R + xm)] + 2.0f * height_f[static_cast<size_t>(py * R + xm)] +
                             height_f[static_cast<size_t>(yp * R + xm)]);
        const float dh_dv = (height_f[static_cast<size_t>(yp * R + xm)] + 2.0f * height_f[static_cast<size_t>(yp * R + px)] +
                             height_f[static_cast<size_t>(yp * R + xp)]) -
                            (height_f[static_cast<size_t>(ym * R + xm)] + 2.0f * height_f[static_cast<size_t>(ym * R + px)] +
                             height_f[static_cast<size_t>(ym * R + xp)]);
        const float sx_n = clampf(dh_du * sobel_gain * 2.0f, -1.0f, 1.0f);
        const float sy_n = clampf(dh_dv * sobel_gain * 2.0f, -1.0f, 1.0f);
        out.face_micro_rgba[idx * 4u + 0u] = to_u8(0.5f + sx_n * 0.5f);
        out.face_micro_rgba[idx * 4u + 1u] = to_u8(0.5f + sy_n * 0.5f);
        out.face_normal_snorm16[idx * 2u + 0u] = static_cast<int16_t>(std::lround(sx_n * 32767.0f));
        out.face_normal_snorm16[idx * 2u + 1u] = static_cast<int16_t>(std::lround(sy_n * 32767.0f));
      }
    }
  }, 8u);

  // Layer 11: Clean-Room Optical Iris & Sclera Atlas (`procedural_eye_maps.cpp`)
  skin_map_detail::synthesize_optical_eye_atlas(p, ER, out.eye_iris_sclera_rgba);
  return out;
}

}  // namespace bs::render
