// SPDX-License-Identifier: AGPL-3.0-only
#include "render/procedural_skin_maps.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bs::render {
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
  return lerpf(lerpf(a, b, ux), lerpf(c, d, ux), uy);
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

/// Draws a soft organic anti-aliased micro-capillary line segment directly into a float buffer!
void stamp_soft_segment(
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
      const float dx = pu - (u0 + du * t);
      const float dy = pv - (v0 + dv * t);
      const float d = std::hypot(dx, dy) * inv_r;
      if (d < 2.2f) {
        const float w = std::exp(-d * d * 1.45f) * strength;
        float& dst = buf[static_cast<size_t>(py * res + px)];
        dst = std::min(1.0f, dst + w * (1.0f - dst * 0.65f));
      }
    }
  }
}

/// Recursively grows a Murray's-Law branching micro-capillary tree (for alar creases, cheeks & episclera)!
void grow_capillary_tree(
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
    const float jitter = (static_cast<float>(sh & 0xFFFFu) / 32768.0f - 1.0f) * 0.42f;
    ca += jitter;
    const float nu = cu + std::cos(ca) * step;
    const float nv = cv + std::sin(ca) * step;
    stamp_soft_segment(buf, res, cu, cv, nu, nv, radius, strength * (1.0f - 0.14f * static_cast<float>(s)));
    if (s == 2 && depth > 1) {
      const float branch_sign = ((sh >> 16u) & 1u) ? 1.0f : -1.0f;
      grow_capillary_tree(buf, res, nu, nv, ca + branch_sign * (0.45f + 0.30f * (static_cast<float>((sh >> 8u) & 255u) / 255.0f)),
                          len * 0.66f, radius * 0.72f, strength * 0.72f, depth - 1, sh ^ 0xA5A5u);
    }
    cu = nu;
    cv = nv;
  }
  grow_capillary_tree(buf, res, cu, cv, ca + 0.18f, len * 0.72f, radius * 0.78f, strength * 0.76f, depth - 1, seed + 4099u);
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

LipField eval_lip_field(float u, float v, uint32_t seed) noexcept {
  LipField lf{};
  const float du = u - 0.5000f;
  const float adu = std::fabs(du);
  if (adu > 0.068f || v < 0.300f || v > 0.425f) return lf;

  // Exact BFAC0001 vermilion envelope measured directly from 3D LipMucosa vertex UVs:
  //   actual recessed stomion slit at v=0.3500, upper vermilion border at v=0.3815,
  //   lower vermilion bottom border at v=0.3205, oral commissures at adu=0.0445!
  const float x_n = clamp01(adu / 0.0445f);
  // Subtle organic smile-arch stomion line (curves gently up toward corners, tiny central tubercle dip)
  const float v_stom = 0.3500f + 0.0022f * x_n * x_n - 0.0008f * std::exp(-std::pow(adu / 0.008f, 2.0f));
  // Classic Cupid's bow M-curve on upper lip crest: locked strictly to exact 3D vermilion border (ZERO painted over-lip band!)
  const float bow_peaks = 0.0038f * std::exp(-std::pow((adu - 0.0108f) / 0.0076f, 2.0f)) -
                          0.0028f * std::exp(-std::pow(adu / 0.0064f, 2.0f));
  const float env_x = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 0.76f);
  const float v_up_top = v_stom + (0.0285f * env_x + bow_peaks * (1.0f - 0.72f * x_n));
  const float v_lo_bot = v_stom - (0.0315f * std::pow(std::max(0.0f, 1.0f - x_n * x_n), 0.68f));

  // Signed distance inside vermilion cushion (>0 inside, <0 outside)
  const float sd_v = (v >= v_stom) ? (v_up_top - v) : (v - v_lo_bot);
  const float sd_x = (0.0445f - adu) * 0.56f;
  const float sd = std::min(sd_v, sd_x);

  // Smooth organic feathered transition (~1.8 mm) so lips blend seamlessly into perioral skin (zero painted edge!)
  const float edge_jit = (vnoise2(u * 280.0f, v * 280.0f, seed + 77u) - 0.5f) * 0.0012f;
  lf.vermilion_01 = smoothstep01(-0.0042f, 0.0048f, sd + edge_jit);

  // Crisp raised pale "white roll" tracing strictly around the outer lip margin!
  lf.white_roll_01 = std::exp(-std::pow((sd - 0.0002f) / 0.0024f, 2.0f)) * smoothstep01(0.047f, 0.012f, adu);

  // Crisp shaded oral stomion crease parting upper and lower vermilion cushions!
  lf.stomion_ao = std::exp(-std::pow((v - v_stom) / 0.0028f, 2.0f)) * smoothstep01(0.048f, 0.036f, adu);

  // Skin Realism 3.0 Two-Zone Klein's Line Wetness:
  // Restrict saliva gloss STRICTLY to the inner oral parting margin (`|v - v_stom| < 4.6 mm`) + delicate inner
  // tubercle satin sheen so the outer 75% of the vermilion stays natural matte-satin human lip (ZERO lip-gloss look!)
  const float lo_cushion = std::exp(-std::pow((v - (v_stom - 0.0105f)) / 0.0075f, 2.0f)) *
                           std::exp(-std::pow(adu / 0.022f, 2.0f));
  lf.wet_line_01 = clamp01(lf.vermilion_01 * (std::exp(-std::pow((v - v_stom) / 0.0046f, 2.0f)) * 0.72f + lo_cushion * 0.22f));

  // Deep oral commissure shadow pockets at mouth corners (`adu ~ 0.045`)
  lf.commissure_ao = std::exp(-std::pow((adu - 0.0455f) / 0.0055f, 2.0f)) *
                     std::exp(-std::pow((v - v_stom) / 0.0065f, 2.0f));

  // Radial vertical vermilion lip micro-fissures fanning cleanly out from stomion!
  if (lf.vermilion_01 > 0.02f) {
    const float fan_u = du * (1.0f + 0.85f * std::fabs(v - v_stom) / 0.028f);
    const float w_n = fbm2(fan_u * 210.0f, v * 52.0f, seed + 511u, 3);
    const float ph1 = fan_u * 1150.0f + (w_n - 0.5f) * 5.2f;
    const float ph2 = fan_u * 2350.0f + (w_n - 0.5f) * 7.8f;
    // Sharp narrow concave grooves (`pow(abs(sin), 0.45)`) between plump vertical lip pillow ridges!
    const float g1 = 1.0f - std::pow(std::fabs(std::sin(ph1)), 0.48f);
    const float g2 = 1.0f - std::pow(std::fabs(std::sin(ph2)), 0.55f);
    const float pillow = std::sin(clamp01((sd + 0.001f) / 0.022f) * kPi * 0.5f);
    lf.fissure_h = -(g1 * 0.68f + g2 * 0.32f) * lf.vermilion_01 * (0.45f + 0.55f * pillow) - lf.stomion_ao * 0.85f;
  }
  return lf;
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
  p.face_res = std::clamp(face_res_px, 256, 4096);
  p.eye_res = std::clamp(eye_res_px, 128, 1024);

  // Deterministic character-specific seed from preset_id string
  uint32_t h = 2166136261u;
  for (char c : genotype.preset_id) {
    h ^= static_cast<uint8_t>(c);
    h *= 16777619u;
  }
  p.seed = (h == 0u) ? 0x51A42030u : h;
  p.is_male = (genome.sex == BiologicalSex::Male);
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
  const int R = std::clamp(p.face_res, 256, 3072);
  const int ER = std::clamp(p.eye_res, 128, 1024);
  out.face_res = R;
  out.eye_res = ER;
  const size_t N = static_cast<size_t>(R) * static_cast<size_t>(R);

  // Intermediate full-precision biological fields for clean multi-pass Sobel normal + cavity extraction
  std::vector<float> height_f(N, 0.0f);
  std::vector<float> mel_mod(N, 0.50f);
  std::vector<float> hb_mod(N, 0.50f);
  std::vector<float> foll_ao(N, 0.0f);
  std::vector<float> lip_m(N, 0.0f);
  std::vector<float> spec_occ(N, 1.0f);
  std::vector<float> sebum_m(N, 0.35f);
  std::vector<float> cap_tree(N, 0.0f);

  const float age_01 = clamp01((p.age_years - 20.0f) / 60.0f);
  const float inv_R = 1.0f / static_cast<float>(R);
  // Biophysical melanin optical shielding & pheomelanin dermal warmth factors (Fitzpatrick I-VI):
  // High epidermal eumelanin naturally attenuates superficial capillary/tear-trough visibility & sharp white-roll contrast,
  // whereas elevated MC1R pheomelanin amplifies warm ephelides & papillary blush readability!
  const float mel_shield = clamp01(1.12f - p.melanin_01 * 2.45f);
  const float pheo_boost = clampf(0.85f + p.pheomelanin_01 * 2.80f, 0.85f, 1.40f);

  // Pre-generate Layer 4B: True Recursive Branching Micro-Capillary Trees along both nasal alar creases
  // + ultra-delicate mature cheek telangiectasia (58y Anna, 64y Doc)!
  for (float sx : {-1.0f, 1.0f}) {
    const float u_ala = 0.5000f + sx * 0.0365f;
    const float v_ala = 0.4560f;
    for (int k = 0; k < 5; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>((k + 1) * 19937 + (sx > 0 ? 11 : 73));
      const float ju = (hash21(k, 1, cs) - 0.5f) * 0.008f;
      const float jv = (hash21(k, 2, cs) - 0.5f) * 0.012f;
      const float ang = (sx > 0.0f ? 0.35f : (kPi - 0.35f)) + (hash21(k, 3, cs) - 0.5f) * 1.1f;
      grow_capillary_tree(cap_tree, R, u_ala + ju, v_ala + jv, ang,
                          0.018f + 0.010f * age_01, 0.00055f, 0.24f + 0.22f * age_01, 3, cs);
    }
    if (age_01 > 0.25f) {
      for (int k = 0; k < 6; ++k) {
        const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 31337 + (sx > 0 ? 97 : 211));
        const float uc = 0.50f + sx * (0.065f + 0.045f * hash21(k, 4, cs));
        const float vc = 0.46f + 0.06f * (hash21(k, 5, cs) - 0.5f);
        grow_capillary_tree(cap_tree, R, uc, vc, hash21(k, 6, cs) * 2.0f * kPi,
                            0.016f, 0.00048f, 0.14f * age_01, 2, cs);
      }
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

  // Main 11-layer biophysical pixel pass over the 2D cylindrical facial UV atlas!
  for (int py = 0; py < R; ++py) {
    const float v = (static_cast<float>(py) + 0.5f) * inv_R;
    for (int px = 0; px < R; ++px) {
      const float u = (static_cast<float>(px) + 0.5f) * inv_R;
      const size_t idx = static_cast<size_t>(py * R + px);
      const float du = u - 0.5000f;
      const float adu = std::fabs(du);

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
      const LipField lip = eval_lip_field(u, v, p.seed);

      // --- 3. Anatomical Langer-Line Rotated `Cristae Cutis` Micro-Islands & `Sulci Cutis` Furrows ---
      const float ang_l = eval_facial_langer_angle(u, v);
      const float cl = std::cos(ang_l), sl = std::sin(ang_l);
      const float lu = (u * cl - v * sl);
      const float lv = (u * sl + v * cl);

      // Subtle organic domain warp so micro-islands never align into synthetic rows
      const float wx = (fbm2(u * 26.0f, v * 26.0f, p.seed + 13u, 3) - 0.5f) * 0.008f;
      const float wy = (fbm2(u * 26.0f + 7.1f, v * 26.0f + 3.4f, p.seed + 29u, 3) - 0.5f) * 0.008f;

      // Primary epidermal rhomboids (scale widens slightly with age elastosis: 22y fine -> 64y broader)
      const float cell_sc1 = lerpf(215.0f, 165.0f, p.elastosis_01);
      const float cell_sc2 = cell_sc1 * 2.15f;
      const auto v_pri = voronoi2((lu + wx) * cell_sc1 * 1.18f, (lv + wy) * cell_sc1 * 0.86f, p.seed + 101u);
      const auto v_sec = voronoi2((lu - wy * 0.6f) * cell_sc2, (lv + wx * 0.6f) * cell_sc2, p.seed + 211u);

      // Crisp concave sulci grooves + convex rounded cristae micro-domes!
      const float sulcus_pri = 1.0f - smoothstep01(0.012f, 0.135f, v_pri.edge);
      const float sulcus_sec = 1.0f - smoothstep01(0.015f, 0.165f, v_sec.edge);
      const float crista_dome = std::sqrt(clamp01(1.0f - v_pri.f1 * v_pri.f1 * 1.15f)) * 0.62f +
                                std::sqrt(clamp01(1.0f - v_sec.f1 * v_sec.f1 * 1.15f)) * 0.38f;

      const float non_lip = 1.0f - lip.vermilion_01;
      const float micro_zone_amp = non_lip * (1.0f - 0.62f * periorb_m) * (0.72f + 0.55f * p.elastosis_01);
      float h = (crista_dome * 0.24f - sulcus_pri * (0.34f + 0.20f * p.elastosis_01) - sulcus_sec * 0.18f) * micro_zone_amp;
      float occ = 1.0f - (sulcus_pri * 0.38f + sulcus_sec * 0.18f) * micro_zone_amp;

      // --- 4. Stage 4.22 Langer-Line Directional Sebaceous & Eccrine Micro-Pores (ZERO on eyelids/lips!) ---
      const float pore_zone = clamp01(nose_tip_m * 1.05f + nose_bridge_m * 0.85f + medial_cheek_m * 0.88f +
                                      chin_m * 0.62f + forehead_m * 0.42f + malar_m * 0.34f) *
                              non_lip * (1.0f - 0.92f * periorb_m);
      if (pore_zone > 0.03f) {
        // Anisotropically elongated sebaceous funnels aligned with local Langer tension lines (ovality increases with age!)
        const float p_sc = lerpf(295.0f, 232.0f, nose_tip_m * 0.6f + medial_cheek_m * 0.4f);
        const float langer_stretch = 1.0f + (0.12f + 0.26f * age_01) * (medial_cheek_m + malar_m * 0.7f);
        const auto vp1 = voronoi2((lu + wx * 0.45f) * (p_sc / langer_stretch),
                                  (lv + wy * 0.45f) * (p_sc * langer_stretch), p.seed + 307u);
        const float p_rad = (0.138f + 0.078f * (nose_tip_m + medial_cheek_m * 0.6f) + 0.042f * (p.is_male ? 1.0f : 0.0f)) *
                            (0.65f + 0.70f * vp1.cell_id);
        const float pit1 = (1.0f - smoothstep01(0.0f, p_rad, vp1.f1));
        const float pit1_sq = pit1 * pit1;
        // Subtle raised perifollicular keratin donut rim right around each sebaceous pore funnel
        const float collar = std::exp(-std::pow((vp1.f1 - p_rad * 1.15f) / (p_rad * 0.42f), 2.0f)) * 0.18f;
        // Secondary ultra-fine eccrine sweat / vellus ostia between macro sebaceous pores (2K macro crispness!)
        const auto vp2 = voronoi2((lu - wy * 0.35f) * 520.0f, (lv + wx * 0.35f) * 520.0f, p.seed + 331u);
        const float pit2 = (1.0f - smoothstep01(0.0f, 0.18f * (0.7f + 0.6f * vp2.cell_id), vp2.f1));
        const float pit2_sq = pit2 * pit2 * 0.32f;
        h += (collar - pit1_sq * 0.96f - pit2_sq * 0.42f) * pore_zone;
        occ *= (1.0f - (pit1_sq * 0.76f + pit2_sq * 0.28f) * pore_zone);
        // Subtle nasal-tip & alar sebaceous filament pore contrast (authentic 35mm macro nose skin!)
        const float seb_fil = nose_tip_m * pit1_sq * 0.22f;
        foll_ao[idx] += ((pit1_sq * 0.36f + pit2_sq * 0.14f) * pore_zone + seb_fil);
      }

      // --- 5. Vermilion Lip Relief + Raised White Roll + Philtrum Columns ---
      h += lip.fissure_h * 1.04f + lip.white_roll_01 * 0.26f;
      // Subtle twin vertical philtral columns descending from nasal base to Cupid's bow peaks
      const float phil_v = smoothstep01(0.382f, 0.402f, v) * (1.0f - smoothstep01(0.435f, 0.455f, v));
      const float phil_ridge = (std::exp(-std::pow((adu - 0.0115f) / 0.0042f, 2.0f)) -
                                0.65f * std::exp(-std::pow(adu / 0.0065f, 2.0f))) * phil_v;
      h += phil_ridge * 0.18f;
      occ *= (1.0f - clamp01(-lip.fissure_h) * 0.42f);
      occ = clamp01(occ + lip.white_roll_01 * 0.14f);

      // --- 6. Periorbital Micro-Anatomy (Supratarsal Upper Eyelid Crease & Lash Tightline) ---
      const float lid_arc_v = 0.608f + 0.0085f * std::sin(clamp01((adu - 0.025f) / 0.068f) * kPi) -
                              0.0065f * p.epicanthus_01 * (1.0f - smoothstep01(0.025f, 0.056f, adu));
      const float lid_crease = std::exp(-std::pow((v - lid_arc_v) / 0.0040f, 2.0f)) *
                               smoothstep01(0.022f, 0.036f, adu) * (1.0f - smoothstep01(0.088f, 0.104f, adu));
      h -= lid_crease * 0.88f;
      occ *= (1.0f - lid_crease * 0.66f);
      foll_ao[idx] += lid_crease * 0.58f;

      // Stage 4.39 + Realism Pass: Crisp dark upper palpebral lash-root tightline + subtle moist lower-lid waterline!
      const float up_rim_v = 0.586f + 0.0055f * std::sin(clamp01((adu - 0.028f) / 0.062f) * kPi);
      const float up_lash_band = std::exp(-std::pow((v - up_rim_v) / 0.0044f, 2.0f)) *
                                 smoothstep01(0.026f, 0.036f, adu) * (1.0f - smoothstep01(0.084f, 0.095f, adu));
      const float lash_dots = 0.72f + 0.28f * (0.5f + 0.5f * std::sin(u * 1950.0f));
      foll_ao[idx] += up_lash_band * lash_dots * 0.96f;

      const float lo_rim_v = 0.548f - 0.0038f * std::sin(clamp01((adu - 0.028f) / 0.062f) * kPi);
      const float lo_waterline = std::exp(-std::pow((v - lo_rim_v) / 0.0030f, 2.0f)) *
                                 smoothstep01(0.028f, 0.038f, adu) * (1.0f - smoothstep01(0.082f, 0.094f, adu));
      const float lo_lash_soft = std::exp(-std::pow((v - (lo_rim_v - 0.0042f)) / 0.0032f, 2.0f)) *
                                 smoothstep01(0.030f, 0.042f, adu) * (1.0f - smoothstep01(0.082f, 0.094f, adu));
      foll_ao[idx] += lo_lash_soft * lash_dots * 0.42f;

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
                            gl_m * clamp01(wr_w + p.frown_01 * 0.75f);
        // 7c. Radial periorbital crow's feet (deepened by Duchenne smile!)
        const float cf_du = adu - 0.088f;
        const float cf_dv = v - 0.562f;
        const float cf_m = std::exp(-(cf_du * cf_du / (0.028f * 0.028f) + cf_dv * cf_dv / (0.032f * 0.032f))) *
                           smoothstep01(0.070f, 0.088f, adu);
        const float cf_ang = std::atan2(cf_dv, std::max(0.004f, cf_du + 0.024f));
        const float cf_cr = std::pow(1.0f - std::fabs(std::sin(cf_ang * 7.2f + wr_warp * 42.0f)), 2.6f) *
                            cf_m * clamp01(wr_w * 0.92f + p.smile_01 * 0.68f);
        // 7d. Nasolabial fold crease sweeping from alar wing past mouth corner!
        const float nl_u_ref = 0.036f + (0.460f - v) * 0.34f;
        const float nl_m = std::exp(-std::pow((adu - nl_u_ref) / 0.0085f, 2.0f)) *
                           smoothstep01(0.320f, 0.355f, v) * (1.0f - smoothstep01(0.445f, 0.475f, v));
        const float nl_cr = nl_m * clamp01(0.20f + wr_w * 0.78f + p.smile_01 * 0.52f);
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
        foll_ao[idx] += wrinkle_d * (0.30f + 0.18f * ger_wr);
      }

      // --- 8. Chromophore Fields: Multi-Frequency Melanin, Freckles, Lentigines, Moles & Blush ---
      const float n_mac = fbm2(u * 9.5f, v * 9.5f, p.seed + 503u, 4);
      const float n_med = fbm2(u * 34.0f, v * 34.0f, p.seed + 607u, 3);
      const float n_fin = vnoise2(u * 120.0f, v * 120.0f, p.seed + 709u);

      // Base epidermal melanin variation (rich organic multi-frequency mottle + sun-exposed T-zone warmth!)
      float mel = 0.50f + (n_mac - 0.5f) * 0.17f + (n_med - 0.5f) * 0.11f + (n_fin - 0.5f) * 0.045f +
                  (forehead_m * 0.048f + nose_bridge_m * 0.058f + malar_m * 0.034f) -
                  lip.white_roll_01 * (0.045f + 0.055f * mel_shield);

      // Organic multi-scale irregular MC1R/IRF4 ephelides freckles (concentrated on nose bridge & upper malar!)
      const float freck_zone = clamp01(nose_bridge_m * 1.15f + nose_tip_m * 0.95f + medial_cheek_m * 0.95f +
                                       malar_m * 0.72f + forehead_m * 0.22f) * non_lip * (1.0f - 0.85f * periorb_m);
      if (p.freckle_01 > 0.02f && freck_zone > 0.02f && mel_shield > 0.05f) {
        const float f_warp_u = u + (n_med - 0.5f) * 0.008f;
        const float f_warp_v = v + (n_fin - 0.5f) * 0.008f;
        const auto vf1 = voronoi2(f_warp_u * 82.0f, f_warp_v * 82.0f, p.seed + 811u);
        const auto vf2 = voronoi2(f_warp_u * 155.0f, f_warp_v * 155.0f, p.seed + 919u);
        const auto vf3 = voronoi2(f_warp_u * 245.0f, f_warp_v * 245.0f, p.seed + 977u);
        const float f_clust = smoothstep01(0.28f, 0.74f, n_mac * 0.62f + n_med * 0.38f);
        const float blob1 = (vf1.cell_id > (0.64f - 0.28f * p.freckle_01))
                                ? (1.0f - smoothstep01(0.06f, 0.30f + 0.14f * vf1.cell_id, vf1.f1))
                                : 0.0f;
        const float blob2 = (vf2.cell_id > (0.58f - 0.26f * p.freckle_01))
                                ? (1.0f - smoothstep01(0.05f, 0.28f + 0.12f * vf2.cell_id, vf2.f1))
                                : 0.0f;
        const float blob3 = (vf3.cell_id > (0.56f - 0.24f * p.freckle_01))
                                ? (1.0f - smoothstep01(0.04f, 0.26f + 0.10f * vf3.cell_id, vf3.f1))
                                : 0.0f;
        const float fr_val = clamp01(blob1 * 0.72f + blob2 * 0.54f + blob3 * 0.36f) * f_clust * freck_zone * p.freckle_01 * mel_shield * pheo_boost;
        mel += fr_val * 0.38f;
      }

      // Mature solar lentigines (subtle age spots on 50y+ cheekbones & temples)
      if (age_01 > 0.35f) {
        const auto vl = voronoi2(u * 48.0f + wx * 12.0f, v * 48.0f + wy * 12.0f, p.seed + 1031u);
        const float lent = (vl.cell_id > 0.86f) ? (1.0f - smoothstep01(0.05f, 0.26f, vl.f1)) : 0.0f;
        mel += lent * smoothstep01(0.35f, 0.90f, age_01) * (malar_m + forehead_m * 0.6f) * 0.28f;
      }

      // Unique deterministic natural beauty marks / melanocytic nevi
      for (const auto& nv : nevi) {
        const float dn = std::hypot((u - nv.u) / nv.r, (v - nv.v) / nv.r);
        if (dn < 2.2f) {
          const float mw = std::exp(-dn * dn * 1.4f);
          mel += mw * nv.mel_boost;
          h += mw * nv.bump;
        }
      }

      // Skin Realism 3.0: Asymmetric alar-crease micro-telangiectasias & weathered cheek capillary flush + tarsal pink!
      const float vasc_vis = 0.30f + 0.70f * mel_shield;
      const float alar_asym = 0.65f + 0.55f * vnoise2(u * 48.0f + 3.1f, v * 48.0f, p.seed + 1409u);
      float hb = 0.44f + (n_mac - 0.5f) * 0.22f + (n_med - 0.5f) * 0.20f + (n_fin - 0.5f) * 0.075f +
                 (malar_m * 0.19f * pheo_boost + nose_tip_m * 0.15f + alar_crease_m * 0.21f * alar_asym + ear_m * 0.22f +
                  chin_m * 0.06f + cap_tree[idx] * 0.48f) * vasc_vis + lip.vermilion_01 * 0.34f + lo_waterline * 0.14f;

      // Stage 4.25 Geriatric 68-95y diffuse facial dermatoporosis crepe, perioral barcode vertical lip rhytids,
      // senile lentigines, guttate hypomelanosis (IGH) & rare ruby cherry angiomas!
      const float ger_f = smoothstep01(68.0f, 92.0f, p.age_years);
      float ger_sebum_mul = 1.0f;
      if (ger_f > 0.02f) {
        // Phase G2 + G6 + G7 Photo-Calibrated Extreme Cutis Rhomboidalis Faciei (68-95y):
        //   (1) Deep polygonal criss-crossing solar-elastotic trenches carving the ENTIRE exposed face
        //       (forehead, cheeks, under-eyes, nasal sidewalls, jawline & chin — NOT gentle smooth skin!)
        const float face_exp = (1.0f - smoothstep01(0.195f, 0.235f, adu)) *
                               smoothstep01(0.14f, 0.22f, v) * (1.0f - smoothstep01(0.79f, 0.86f, v)) * non_lip;
        const float cr_g1 = (1.0f - std::fabs(std::sin((u + v * 0.65f + wr_warp * 1.3f) * 440.0f))) *
                            (1.0f - std::fabs(std::sin((v - u * 0.55f + wr_warp * 1.2f) * 410.0f)));
        const float cr_g2 = (1.0f - std::fabs(std::sin((u * 0.85f - v * 0.72f + wr_warp * 1.8f) * 245.0f))) *
                            (1.0f - std::fabs(std::sin((v * 0.92f + u * 0.42f - wr_warp * 1.5f) * 230.0f)));
        // Polygonal Voronoi-edge deep cobblestone solar-elastosis cracks across cheeks, forehead & chin!
        const auto v_rhom = voronoi2((u + wr_warp * 0.85f) * 62.0f, (v - wr_warp * 0.75f) * 62.0f, p.seed + 1871u);
        const float rhom_crack = (1.0f - smoothstep01(0.012f, 0.145f, v_rhom.edge)) * face_exp;
        const float cr_g = (cr_g1 * 0.65f + cr_g2 * 0.60f + rhom_crack * 0.92f) * non_lip;
        //   (2) Deep organic curved cheek & preauricular vertical/oblique accordion folds (eliminates smooth cheeks!)
        const float cheek_zone = smoothstep01(0.042f, 0.072f, adu) * (1.0f - smoothstep01(0.195f, 0.235f, adu)) *
                                 smoothstep01(0.24f, 0.32f, v) * (1.0f - smoothstep01(0.58f, 0.65f, v)) * non_lip;
        const float acc_sig1 = std::sin((adu * 1.15f + (0.50f - v) * 0.34f + wr_warp * 1.8f) * 270.0f);
        const float acc_sig2 = std::sin((v * 1.10f - adu * 0.48f + wr_warp * 1.5f) * 200.0f);
        const float cheek_acc = (std::pow(1.0f - std::fabs(acc_sig1), 3.6f) * 1.05f +
                                 std::pow(1.0f - std::fabs(acc_sig2), 4.0f) * 0.68f) * cheek_zone;
        //   (2b) Lower-eyelid & infraorbital cross-hatched crepe + horizontal nasal-root radix crease + deep orbital hollow!
        const float lid_crepe_z = std::exp(-std::pow((adu - 0.058f) / 0.038f, 2.0f)) *
                                  std::exp(-std::pow((v - 0.528f) / 0.026f, 2.0f)) * non_lip;
        const float lid_crepe = std::pow(1.0f - std::fabs(std::sin((v + adu * 0.30f + wr_warp * 0.9f) * 390.0f)), 3.6f) * lid_crepe_z;
        const float radix_cr = std::exp(-std::pow(adu / 0.026f, 2.0f)) *
                               std::exp(-std::pow((v - 0.592f) / 0.0062f, 2.0f)) * non_lip;
        //   (3) Horizontal anterior neck "necklace" creases (`v in [0.08..0.28]`)
        const float neck_cr_z = smoothstep01(0.08f, 0.13f, v) * (1.0f - smoothstep01(0.24f, 0.29f, v)) * (1.0f - smoothstep01(0.14f, 0.24f, adu));
        const float neck_rings = std::pow(1.0f - std::fabs(std::sin((v + wr_warp * 0.8f) * 195.0f)), 4.0f) * neck_cr_z;
        h -= (cr_g * 0.85f + cheek_acc * 1.18f + lid_crepe * 0.85f + radix_cr * 0.88f + neck_rings * 0.96f) * ger_f;
        occ *= (1.0f - clamp01((cr_g * 0.56f + cheek_acc * 0.72f + lid_crepe * 0.56f + radix_cr * 0.60f + neck_rings * 0.64f) * ger_f));
        foll_ao[idx] += (rhom_crack * 0.34f + cheek_acc * 0.44f + lid_crepe * 0.28f + radix_cr * 0.34f + neck_rings * 0.38f) * ger_f;
        // Deep radial/vertical perioral "barcode" trenches above upper vermilion & across chin
        const float bar_band = (std::exp(-std::pow((v - 0.398f) / 0.018f, 2.0f)) +
                                0.85f * std::exp(-std::pow((v - 0.322f) / 0.016f, 2.0f))) *
                               (1.0f - smoothstep01(0.038f, 0.062f, adu)) * non_lip;
        if (bar_band > 0.02f) {
          const float bar_wave = std::pow(clamp01(0.5f - 0.5f * std::cos(u * 420.0f + wr_warp * 13.0f)), 1.8f);
          h -= bar_wave * bar_band * 1.08f * ger_f;
          occ *= (1.0f - bar_wave * bar_band * 0.64f * ger_f);
          foll_ao[idx] += bar_wave * bar_band * 0.34f * ger_f;
        }
        // Marionette line crease shadow descending from mouth corners (`adu ~ 0.044, v in [0.24..0.36]`)
        const float mar_uv = std::exp(-std::pow((adu - (0.044f + (0.35f - v) * 0.12f)) / 0.0062f, 2.0f)) *
                             smoothstep01(0.24f, 0.28f, v) * (1.0f - smoothstep01(0.34f, 0.37f, v)) * non_lip;
        if (mar_uv > 0.02f) {
          h -= mar_uv * 0.92f * ger_f;
          foll_ao[idx] += mar_uv * 0.44f * ger_f;
        }
        // Geriatric near-vanished pale lip perfusion + deep dry xerotic sebum loss (70-95y, preserved into final pack!)
        hb -= lip.vermilion_01 * 0.30f * ger_f;
        ger_sebum_mul = 1.0f - 0.72f * ger_f;
        // Stage 4.39 + Phase G4 3-Tone Organic Ragged Solar Lentigines + Rare Raised Facial Seborrheic Keratoses!
        const float lw_u = u * 44.0f + wx * 16.0f + (n_med - 0.5f) * 1.65f + (n_fin - 0.5f) * 0.55f;
        const float lw_v = v * 44.0f + wy * 16.0f + (n_fin - 0.5f) * 1.45f - (n_med - 0.5f) * 0.65f;
        const auto vgl = voronoi2(lw_u, lw_v, p.seed + 1597u);
        const float edge_r = 0.22f + 0.14f * n_med + 0.08f * n_fin;
        const float s_lent = (vgl.cell_id > 0.80f)
                                 ? (1.0f - smoothstep01(0.05f, edge_r, vgl.f1 + (n_fin - 0.5f) * 0.12f)) * (0.55f + 0.45f * n_med)
                                 : 0.0f;
        // Multi-tone depth variation across individual lentigines (pale ochre -> warm sepia)
        const float tone_mul = 0.65f + 0.75f * clamp01((vgl.cell_id - 0.80f) * 5.0f);
        mel += s_lent * tone_mul * ger_f * 0.26f * non_lip;
        // Rare slightly raised waxy seborrheic keratosis on temples & lateral cheeks (`ger_f > 0.25`)
        const float sk_zone = smoothstep01(0.075f, 0.125f, adu) * smoothstep01(0.42f, 0.50f, v) * (1.0f - smoothstep01(0.68f, 0.74f, v)) * non_lip;
        const auto vsk = voronoi2(u * 30.0f + wx * 10.0f, v * 30.0f + wy * 10.0f, p.seed + 2903u);
        if (vsk.cell_id > 0.935f && sk_zone > 0.05f) {
          const float sk_m = (1.0f - smoothstep01(0.04f, 0.18f + 0.05f * n_fin, vsk.f1)) * sk_zone * smoothstep01(0.25f, 0.95f, ger_f);
          if (sk_m > 0.01f) {
            mel += sk_m * 0.42f;
            h += sk_m * (0.54f - 0.18f * n_fin);
            occ *= (1.0f - sk_m * 0.26f * (1.0f - n_fin));
          }
        }
        const auto vigh = voronoi2(u * 62.0f + wy * 11.0f, v * 62.0f - wx * 11.0f, p.seed + 2411u);
        const float s_igh = (vigh.cell_id > 0.87f) ? (1.0f - smoothstep01(0.04f, 0.24f, vigh.f1)) : 0.0f;
        mel -= s_igh * ger_f * 0.22f * non_lip;
      }

      // Infraorbital thin-dermis venous tear trough (`v ~ 0.538`, below lower lid)
      const float tear_tr = std::exp(-std::pow((adu - 0.054f) / 0.026f, 2.0f)) *
                            std::exp(-std::pow((v - 0.534f) / 0.015f, 2.0f));
      foll_ao[idx] += tear_tr * (0.14f + 0.18f * age_01) * (0.45f + 0.55f * mel_shield);

      // Stage 4.14 + Cavity Realism: Deep velvety nostril aperture occlusion + bifid tip cleft & alar erythema!
      const float nostril_cav = std::exp(-std::pow((adu - 0.0175f) / 0.0085f, 2.0f)) *
                                std::exp(-std::pow((v - 0.445f) / 0.0095f, 2.0f));
      if (nostril_cav > 0.02f) {
        h -= nostril_cav * 0.95f;
        occ *= (1.0f - nostril_cav * 0.86f);
        foll_ao[idx] += nostril_cav * 0.84f;
      }
      if (p.nasal_bifid_01 > 0.04f && nose_tip_m > 0.05f) {
        const float bif_uv = std::exp(-std::pow(adu / 0.0042f, 2.0f)) *
                             std::exp(-std::pow((v - 0.470f) / 0.015f, 2.0f));
        h -= bif_uv * 0.42f * p.nasal_bifid_01;
        occ *= (1.0f - bif_uv * 0.34f * p.nasal_bifid_01);
        foll_ao[idx] += bif_uv * 0.16f * p.nasal_bifid_01;
      }
      if (p.nasal_erythema_01 > 0.04f && (alar_crease_m > 0.04f || nose_tip_m > 0.04f)) {
        const float ery_w = clamp01(alar_crease_m * 1.15f + nose_tip_m * 0.55f);
        hb += ery_w * 0.24f * p.nasal_erythema_01 * vasc_vis;
        sebum_m[idx] += ery_w * 0.28f * p.nasal_erythema_01;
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
          sebum_m[idx] -= sle_m * 0.14f;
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
          sebum_m[idx] -= pso_m * 0.45f;
        }
      }

      // Stage 4.13 External Ear UV Micro-Anatomy (`adu in [0.224..0.250], v in [0.408..0.674]`):
      // Dark recessed external auditory meatus shadow, ABCC11 cerumen tint & Frank's sign diagonal earlobe crease!
      if (ear_m > 0.04f) {
        const float meatus_uv = std::exp(-std::pow((adu - 0.231f) / 0.0055f, 2.0f)) *
                                std::exp(-std::pow((v - 0.512f) / 0.024f, 2.0f));
        foll_ao[idx] += meatus_uv * 0.72f;
        occ *= (1.0f - meatus_uv * 0.78f);
        sebum_m[idx] += meatus_uv * (0.12f + 0.36f * p.cerumen_wet_01);
        if (p.franks_sign_01 > 0.04f) {
          const float ev_t = clamp01((adu - 0.228f) / 0.016f);
          const float line_v = 0.470f - 0.042f * ev_t;
          const float fk_w = std::exp(-std::pow((v - line_v) / 0.0055f, 2.0f)) *
                             smoothstep01(0.226f, 0.230f, adu) * (1.0f - smoothstep01(0.242f, 0.248f, adu));
          h -= fk_w * 0.65f * p.franks_sign_01;
          occ *= (1.0f - fk_w * 0.45f * p.franks_sign_01);
          foll_ao[idx] += fk_w * 0.28f * p.franks_sign_01;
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
          // Richer continuous subdermal hair-root bed beneath stubble & full beards so skin has cool follicular depth!
          foll_ao[idx] += (0.32f + 0.44f * dot_b) * b_zone * dark_b;
        }
      }
      // Stage 4.15 Feathered eyebrow follicular bed + sub-follicular micro-dot pigment beneath 3D brow strands
      const float t_br = clamp01((adu - 0.019f) / 0.062f);
      const float br_arc_v = 0.646f + 0.015f * std::sin(t_br * kPi * 0.82f) - 0.008f * t_br * t_br;
      const float br_h = (p.is_male ? 0.016f : 0.0115f) * (1.0f - 0.55f * t_br * t_br);
      const float br_bed = std::exp(-std::pow((v - br_arc_v) / std::max(0.003f, br_h), 2.0f)) *
                           smoothstep01(0.014f, 0.025f, adu) * (1.0f - smoothstep01(0.078f, 0.090f, adu));
      foll_ao[idx] += br_bed * (0.32f - 0.18f * p.hair_graying_01);

      // Stage 4.15 + 4.33 Exact BFAC0001-Calibrated Scalp Follicular Root-Shadow Bed (`v > hl_v`):
      // Measured directly from bs_face_atlas.bin (`adu=0 -> v=0.768`, `adu=0.10 -> v=0.715`, `adu=0.18 -> v=0.678`)
      // so natural follicular root-shadow sits EXACTLY underneath the real anterior hairline & parting!
      const float hl_v = 0.768f - 0.090f * smoothstep01(0.032f, 0.180f, adu)
                       + (n_mac - 0.5f) * 0.012f + (n_med - 0.5f) * 0.018f + (n_fin - 0.5f) * 0.008f;
      const float baby_h = smoothstep01(hl_v - 0.034f, hl_v + 0.018f, v);
      const float deep_scalp = smoothstep01(hl_v + 0.008f, hl_v + 0.052f, v);
      float foll_stipple = 0.0f;
      if (baby_h > 0.02f) {
        const auto vhl = voronoi2(u * 520.0f, v * 520.0f, p.seed + 1319u);
        foll_stipple = (1.0f - smoothstep01(0.0f, 0.34f, vhl.f1)) * baby_h;
      }
      foll_ao[idx] += (baby_h * (0.38f + 0.24f * n_fin) + foll_stipple * 0.28f + deep_scalp * 0.70f) *
                      (1.0f - 0.52f * p.hair_graying_01);
      occ *= (1.0f - 0.56f * deep_scalp - 0.22f * baby_h);

      // --- 10. Signature Healed Character Scars + Bony-Prominence Epidermal Tension Micro-Sheen ---
      const float bony_sheen = (nose_bridge_m * 0.12f + malar_m * 0.08f * (0.4f + 0.6f * p.smile_01) + chin_m * 0.06f) * non_lip;
      float sebum = clamp01(((p.sebum_01 * (0.38f + 0.62f * nose_tip_m + 0.52f * nose_bridge_m +
                                            0.42f * forehead_m + 0.28f * chin_m + 0.20f * medial_cheek_m) +
                              bony_sheen) * ger_sebum_mul) * (1.0f - 0.78f * deep_scalp) +
                            lip.wet_line_01 * (0.64f * (1.0f - 0.58f * ger_f)) + lip.white_roll_01 * 0.14f + lo_waterline * 0.84f);
      if (p.eyebrow_scar_01 > 0.05f) {
        // Stage 4.22: Diagonal healed fibrotic laceration slicing across anatomical Left eyebrow (`u ~ 0.552, v ~ 0.658`)
        // with recessed avascular collagen cleft + subtle raised hypertrophic wound margins (matches Maxim Walter!)
        const float su = (u - 0.552f) * 0.78f + (v - 0.658f) * 0.62f;
        const float sv = -(u - 0.552f) * 0.62f + (v - 0.658f) * 0.78f;
        const float len_env = std::exp(-std::pow(sv / 0.030f, 2.0f));
        const float sc_m = std::exp(-std::pow(su / 0.0036f, 2.0f)) * len_env * p.eyebrow_scar_01;
        const float sc_rim = std::exp(-std::pow((std::fabs(su) - 0.0052f) / 0.0022f, 2.0f)) * len_env * p.eyebrow_scar_01;
        if (sc_m > 0.01f || sc_rim > 0.01f) {
          h = lerpf(h, -0.72f, sc_m) + sc_rim * 0.24f;
          mel = lerpf(mel, 0.24f, sc_m * 0.90f);  // Pale avascular hypopigmented fibrous scar core
          hb = lerpf(hb, 0.38f, sc_m * 0.65f) + sc_rim * 0.10f;
          foll_ao[idx] *= (1.0f - sc_m * 0.96f);  // Suppress eyebrow pigment cleanly across scar gap!
          sebum = std::max(sebum, sc_m * 0.74f);  // Smooth fibrotic collagen sheen
        }
      }
      if (p.cheek_burn_01 > 0.05f) {
        // Stage 4.22: Healed irregular electrical arc-burn plaque on Right cheekbone (`u ~ 0.426, v ~ 0.492`)
        // with pale atrophic collagen center, subtle vascular halo & radiating fine contracture lines (matches Nico Becker!)
        const float bu = (u - 0.426f) / 0.028f;
        const float bv = (v - 0.492f) / 0.022f;
        const float b_ang = std::atan2(bv, bu);
        const float bd = std::hypot(bu, bv) + (n_med - 0.5f) * 0.42f;
        const float b_core = (1.0f - smoothstep01(0.32f, 0.92f, bd)) * p.cheek_burn_01;
        const float b_rim = std::exp(-std::pow((bd - 0.88f) / 0.24f, 2.0f)) * p.cheek_burn_01;
        const float b_rays = std::pow(0.5f + 0.5f * std::sin(b_ang * 9.0f + n_med * 3.5f), 4.0f) * b_rim * 0.45f;
        if (b_core > 0.01f || b_rim > 0.01f) {
          h = lerpf(h, -0.32f + (n_fin - 0.5f) * 0.14f, b_core * 0.82f) - b_rays * 0.28f;
          mel = lerpf(mel, 0.30f, b_core * 0.72f);
          hb = clamp01(hb + b_rim * 0.32f + b_core * 0.08f);
          sebum = std::max(sebum, (b_core * 0.66f + b_rays * 0.30f));
        }
      }

      height_f[idx] = h;
      mel_mod[idx] = clamp01(mel);
      hb_mod[idx] = clamp01(hb);
      foll_ao[idx] = clamp01(foll_ao[idx] + lip.commissure_ao * 0.42f + lip.stomion_ao * 0.54f);
      lip_m[idx] = lip.vermilion_01;
      spec_occ[idx] = clamp01(occ * (1.0f - lip.stomion_ao * 0.78f));
      sebum_m[idx] = clamp01(sebum);
    }
  }

  // Pack `face_chromo_rgba` and Sobel-filtered tangent-space `face_micro_rgba`!
  out.face_chromo_rgba.resize(N * 4u);
  out.face_micro_rgba.resize(N * 4u);
  for (int py = 0; py < R; ++py) {
    const int ym = std::max(0, py - 1);
    const int yp = std::min(R - 1, py + 1);
    for (int px = 0; px < R; ++px) {
      const int xm = std::max(0, px - 1);
      const int xp = std::min(R - 1, px + 1);
      const size_t idx = static_cast<size_t>(py * R + px);
      // 3x3 Sobel height gradient -> crisp anti-aliased tangent-space normal perturbation!
      const float dh_du = (height_f[static_cast<size_t>(ym * R + xp)] + 2.0f * height_f[static_cast<size_t>(py * R + xp)] +
                           height_f[static_cast<size_t>(yp * R + xp)]) -
                          (height_f[static_cast<size_t>(ym * R + xm)] + 2.0f * height_f[static_cast<size_t>(py * R + xm)] +
                           height_f[static_cast<size_t>(yp * R + xm)]);
      const float dh_dv = (height_f[static_cast<size_t>(yp * R + xm)] + 2.0f * height_f[static_cast<size_t>(yp * R + px)] +
                           height_f[static_cast<size_t>(yp * R + xp)]) -
                          (height_f[static_cast<size_t>(ym * R + xm)] + 2.0f * height_f[static_cast<size_t>(ym * R + px)] +
                           height_f[static_cast<size_t>(ym * R + xp)]);

      out.face_chromo_rgba[idx * 4u + 0u] = to_u8(mel_mod[idx]);
      out.face_chromo_rgba[idx * 4u + 1u] = to_u8(hb_mod[idx]);
      out.face_chromo_rgba[idx * 4u + 2u] = to_u8(foll_ao[idx]);
      out.face_chromo_rgba[idx * 4u + 3u] = to_u8(lip_m[idx]);

      out.face_micro_rgba[idx * 4u + 0u] = to_u8(0.5f + dh_du * 0.24f);
      out.face_micro_rgba[idx * 4u + 1u] = to_u8(0.5f + dh_dv * 0.24f);
      out.face_micro_rgba[idx * 4u + 2u] = to_u8(spec_occ[idx]);
      out.face_micro_rgba[idx * 4u + 3u] = to_u8(sebum_m[idx]);
    }
  }

  // ============================================================================================
  // Layer 11: Clean-Room Procedural Optical Iris & Sclera Texture (`eye_iris_sclera_rgba`)
  // Polar/planar map centered at `(0.5, 0.5)`: `r in [0..0.34]` = pupil + woven iris + feathered limbus;
  // `r in [0.34..0.50]` = warm ivory-blue sclera w/ branched episcleral capillaries & upper-lid shadow!
  // ============================================================================================
  const size_t EN = static_cast<size_t>(ER) * static_cast<size_t>(ER);
  std::vector<float> scl_cap(EN, 0.0f);
  // Grow delicate tortuous episcleral capillaries creeping inward from medial & lateral canthi (`u ~ 0.06..0.94`)!
  for (float sx : {-1.0f, 1.0f}) {
    for (int k = 0; k < 9; ++k) {
      const uint32_t cs = p.seed ^ static_cast<uint32_t>(k * 4999 + (sx > 0 ? 7 : 53));
      const float su = 0.5f + sx * (0.47f - 0.05f * hash21(k, 1, cs));
      const float sv = 0.5f + (hash21(k, 2, cs) - 0.5f) * 0.34f;
      const float ang = (sx > 0 ? kPi : 0.0f) + (hash21(k, 3, cs) - 0.5f) * 0.68f;
      grow_capillary_tree(scl_cap, ER, su, sv, ang, 0.145f, 0.0019f, 0.32f, 3, cs);
    }
  }

  // Pre-generate 26 organic elliptical Fuchs crypts + 6 tiny iris pigment nevi across the ciliary zone!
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

  out.eye_iris_sclera_rgba.resize(EN * 4u);
  const float inv_ER = 1.0f / static_cast<float>(ER);
  const float r_limbus = 0.34f;
  const float pup_r = p.pupil_radius_01;

  for (int py = 0; py < ER; ++py) {
    const float ev = (static_cast<float>(py) + 0.5f) * inv_ER;
    const float dy = ev - 0.5f;
    for (int px = 0; px < ER; ++px) {
      const float eu = (static_cast<float>(px) + 0.5f) * inv_ER;
      const float dx = eu - 0.5f;
      const size_t idx = static_cast<size_t>(py * ER + px);
      const float r_px = std::hypot(dx, dy);
      const float rn = r_px / r_limbus;  // 0 = pupil center, 1.0 = limbus, >1.0 = sclera
      const float ang = std::atan2(dy, dx);

      // 1) Multi-depth sinuous braided radial stromal collagen trabeculae (Canon 100mm macro iris fidelity!)
      const float ca = std::cos(ang), sa = std::sin(ang);
      // Seamless circular polar sampling (`cos(ang), sin(ang)`) -> ZERO seam at +-pi!
      const float w1 = fbm2(ca * 3.8f + rn * 2.2f, sa * 3.8f + rn * 2.2f, p.seed + 2003u, 4);
      const float w2 = fbm2(ca * 8.5f - rn * 3.4f, sa * 8.5f + rn * 3.4f, p.seed + 2017u, 3);
      // Domain-warped braided radial strands (primary deep layer + fine raised silk trabeculae!)
      const float ang_w1 = ang + (w1 - 0.5f) * 0.24f + std::sin(rn * 9.5f + w2 * 3.2f) * 0.045f;
      const float ang_w2 = ang - (w2 - 0.5f) * 0.18f + std::cos(rn * 14.0f - w1 * 2.8f) * 0.032f;
      const float f_deep = fbm2(std::cos(ang_w1) * 16.0f + rn * 1.4f, std::sin(ang_w1) * 16.0f + rn * 1.4f, p.seed + 2029u, 3);
      const float f_mid  = fbm2(std::cos(ang_w2) * 32.0f + rn * 2.2f, std::sin(ang_w2) * 32.0f - rn * 2.2f, p.seed + 2053u, 3);
      // Fine radial silk trabecular filaments (interwoven over deeper dark stromal layer)
      const float silk_a = std::pow(0.5f + 0.5f * std::sin(ang_w1 * 52.0f + w2 * 4.5f), 2.4f);
      const float silk_b = std::pow(0.5f + 0.5f * std::sin(ang_w2 * 88.0f - w1 * 5.2f), 2.6f);
      const float trabec = clamp01(silk_a * 0.58f + silk_b * 0.42f) * smoothstep01(0.18f, 0.42f, rn);
      const float fibers = clamp01(f_deep * 0.36f + f_mid * 0.34f + trabec * 0.38f);

      // Irregular zigzag scalloped collarette ridge at canonical rn ~ 0.44 (bright raised crest + dark inner valley!)
      const float col_zig = (w1 - 0.5f) * 0.13f + (w2 - 0.5f) * 0.055f + std::sin(ang * 13.0f + w1 * 3.0f) * 0.022f;
      const float col_r = 0.44f + col_zig;
      const float collarette = std::exp(-std::pow((rn - col_r) / 0.072f, 2.0f));
      const float col_crest  = std::exp(-std::pow((rn - col_r) / 0.024f, 2.0f));
      const float col_trough = std::exp(-std::pow((rn - (col_r - 0.045f)) / 0.032f, 2.0f));
      // Subtle baseline stromal micro-ripples (deep Schwalbe contraction furrows are driven dynamically in shader!)
      const float furrows = std::pow(0.5f + 0.5f * std::sin(rn * 28.0f + w1 * 2.4f), 6.0f) * smoothstep01(0.48f, 0.86f, rn);

      // Elliptical dark Fuchs crypts across canonical stroma [0.24..0.96] so elastic shader warp preserves all 26 crypts!
      float crypt_k = 0.0f;
      if (rn > 0.24f && rn < 0.96f) {
        for (const auto& cr : crypts) {
          float da = std::fabs(ang - cr.ang);
          if (da > kPi) da = 2.0f * kPi - da;
          const float dc = std::hypot(da / cr.ra, (rn - cr.r) / cr.rr);
          if (dc < 1.8f) {
            crypt_k = std::max(crypt_k, std::exp(-dc * dc * 1.6f) * cr.depth);
          }
        }
      }

      // Base stromal iris color + deep dark-velvet stromal pits + raised luminous trabeculae + warm lipochrome collarette!
      const float ir = p.iris_rgb[0], ig = p.iris_rgb[1], ib = p.iris_rgb[2];
      const float light_eye = 1.0f - smoothstep01(0.10f, 0.58f, p.iris_melanin_01);
      const float amb_w = clampf(0.18f + 0.54f * (1.0f - std::fabs(p.iris_melanin_01 - 0.35f) * 2.0f), 0.10f, 0.74f);
      float cr_c = lerpf(ir * 0.34f, std::min(0.96f, ir * 1.54f + 0.07f), fibers);
      float cg_c = lerpf(ig * 0.34f, std::min(0.96f, ig * 1.54f + 0.07f), fibers);
      float cb_c = lerpf(ib * 0.34f, std::min(0.96f, ib * 1.52f + 0.07f), fibers);

      // Luminous raised anterior collagen fibers & scalloped collarette crest + inner pupillary zone depth!
      const float crest_lift = col_crest * (0.20f + 0.26f * light_eye);
      cr_c = std::min(0.97f, cr_c + crest_lift * (0.38f + ir * 0.65f));
      cg_c = std::min(0.97f, cg_c + crest_lift * (0.34f + ig * 0.65f));
      cb_c = std::min(0.97f, cb_c + crest_lift * (0.28f + ib * 0.65f));
      cr_c *= (1.0f - col_trough * 0.22f);
      cg_c *= (1.0f - col_trough * 0.22f);
      cb_c *= (1.0f - col_trough * 0.22f);

      // Collarette golden-amber lipochrome central heterochromia
      cr_c = lerpf(cr_c, 0.46f, collarette * amb_w * 0.56f);
      cg_c = lerpf(cg_c, 0.28f, collarette * amb_w * 0.56f);
      cb_c = lerpf(cb_c, 0.065f, collarette * amb_w * 0.56f);

      // True pale-ivory Wolfflin peripheral stromal nodules near rn ~ 0.74 in blue/green/hazel eyes!
      const float w_nod_w = light_eye *
                            std::exp(-std::pow((rn - 0.74f) / 0.065f, 2.0f)) *
                            smoothstep01(0.66f, 0.88f, fbm2(ca * 18.0f, sa * 18.0f, p.seed + 2081u, 2));
      cr_c = lerpf(cr_c, std::min(0.94f, ir * 1.48f + 0.24f), w_nod_w * 0.45f);
      cg_c = lerpf(cg_c, std::min(0.94f, ig * 1.48f + 0.24f), w_nod_w * 0.45f);
      cb_c = lerpf(cb_c, std::min(0.94f, ib * 1.38f + 0.20f), w_nod_w * 0.45f);

      // Tiny organic iris pigment nevi (sepia-amber flecks common in living adult irises)
      if (light_eye > 0.15f && rn > 0.30f && rn < 0.90f) {
        for (const auto& nv : iris_nevi) {
          float da = std::fabs(ang - nv.ang);
          if (da > kPi) da = 2.0f * kPi - da;
          const float dn = std::hypot(da * rn, rn - nv.r) / nv.rad;
          if (dn < 1.8f) {
            const float nm = std::exp(-dn * dn * 2.2f) * nv.str * light_eye;
            cr_c = lerpf(cr_c, 0.22f, nm);
            cg_c = lerpf(cg_c, 0.12f, nm);
            cb_c = lerpf(cb_c, 0.045f, nm);
          }
        }
      }

      const float dark_struct = clamp01(crypt_k * 0.72f + furrows * 0.16f);
      cr_c *= (1.0f - dark_struct);
      cg_c *= (1.0f - dark_struct);
      cb_c *= (1.0f - dark_struct);

      // Feathered dark limbal ring + subtle senescent corneal arcus haze on 58y+ adults (Anna, Doc)
      const float limbus = smoothstep01(0.76f, 0.96f, rn) * (1.0f - smoothstep01(0.98f, 1.07f, rn));
      cr_c = lerpf(cr_c, ir * 0.18f + 0.015f, limbus * 0.72f);
      cg_c = lerpf(cg_c, ig * 0.20f + 0.020f, limbus * 0.72f);
      cb_c = lerpf(cb_c, ib * 0.24f + 0.028f, limbus * 0.72f);
      if (age_01 > 0.55f) {
        const float arcus = std::exp(-std::pow((rn - 0.92f) / 0.045f, 2.0f)) * smoothstep01(0.55f, 0.98f, age_01) * 0.26f;
        cr_c = lerpf(cr_c, 0.56f, arcus);
        cg_c = lerpf(cg_c, 0.59f, arcus);
        cb_c = lerpf(cb_c, 0.64f, arcus);
      }

      // Stage 4.11 (v119): Keep ONLY the tiny central optical axis (rn < 0.095) velvety black in the baked canonical atlas
      // so the live GPU shader can perform Wyatt (2000) incompressible elastic stroma deformation across ANY pupil size
      // [1.35..8.60 mm] (r_p in [0.118..0.755]) independently for Left & Right eyes with zero texture re-baking!
      (void)pup_r;
      const float core_m = 1.0f - smoothstep01(0.065f, 0.098f, rn);
      cr_c *= (1.0f - core_m * 0.988f);
      cg_c *= (1.0f - core_m * 0.988f);
      cb_c *= (1.0f - core_m * 0.988f);

      // 2) Warm realistic off-white sclera + delicate episcleral capillaries + clinical jaundice icterus!
      const float scl_n = fbm2(eu * 12.0f, ev * 12.0f, p.seed + 2111u, 3);
      float sr = lerpf(0.72f, 0.84f, scl_n);
      float sg = lerpf(0.70f, 0.82f, scl_n);
      float sb = lerpf(0.68f, 0.79f, scl_n);
      // Warm pinkish episcleral periphery & branched capillaries
      const float periph = smoothstep01(1.06f, 1.42f, rn);
      const float cap_v = clamp01(scl_cap[idx] * smoothstep01(0.98f, 1.12f, rn));
      sr = lerpf(sr, 0.62f, cap_v * 0.62f + periph * 0.10f);
      sg = lerpf(sg, 0.16f, cap_v * 0.62f + periph * 0.14f);
      sb = lerpf(sb, 0.18f, cap_v * 0.62f + periph * 0.16f);
      // Clinical hyperbilirubinemia scleral icterus (jaundice!)
      sr = lerpf(sr, 0.86f, p.jaundice_01 * 0.72f);
      sg = lerpf(sg, 0.72f, p.jaundice_01 * 0.72f);
      sb = lerpf(sb, 0.18f, p.jaundice_01 * 0.78f);

      // Soft translucent limbal transition (ZERO razor-sharp MS-Paint circle!)
      const float is_sclera = smoothstep01(0.96f, 1.05f, rn);
      float fr = lerpf(cr_c, sr, is_sclera);
      float fg = lerpf(cg_c, sg, is_sclera);
      float fb = lerpf(cb_c, sb, is_sclera);

      // Stage 4.28 Curved overhanging upper-eyelid AO + soft eyelash comb shadow teeth + canthal corner occlusion!
      const float lid_arc_dy = dy - 0.042f * (1.0f - clamp01(std::fabs(dx) * 3.2f));
      const float upper_lid = smoothstep01(0.03f, 0.31f, lid_arc_dy);
      const float lash_comb = 0.5f + 0.5f * std::sin(dx * 145.0f + std::sin(dx * 52.0f) * 0.7f);
      const float lash_zone = smoothstep01(0.03f, 0.14f, lid_arc_dy) * (1.0f - smoothstep01(0.22f, 0.34f, lid_arc_dy));
      const float canth_ao = smoothstep01(1.12f, 1.48f, rn) * (0.38f + 0.62f * smoothstep01(0.18f, 0.44f, std::fabs(dx)));
      const float lid_sh = clampf(1.0f - 0.62f * upper_lid - 0.12f * lash_zone * lash_comb - 0.24f * canth_ao, 0.16f, 1.0f);
      out.eye_iris_sclera_rgba[idx * 4u + 0u] = to_u8(fr);
      out.eye_iris_sclera_rgba[idx * 4u + 1u] = to_u8(fg);
      out.eye_iris_sclera_rgba[idx * 4u + 2u] = to_u8(fb);
      out.eye_iris_sclera_rgba[idx * 4u + 3u] = to_u8(lid_sh);
    }
  }

  return out;
}

}  // namespace bs::render
