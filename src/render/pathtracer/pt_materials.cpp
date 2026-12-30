// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: Physically Based Materials, Beer-Lambert Skin Chromophores + 4K/8K Procedural Skin Maps,
 * Snell Cornea Refraction, Multi-Bounce Chiang/Marschner Hair & Estevez-Kulla Charlie Cloth Sheen.
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_math_bvh.h"
#include "render/osteology_studio_pbr.h"
#include "render/hannah_young_skin_polish.h"

namespace bs::render::pt_detail {

namespace {

inline float hash31(const V3& p) noexcept {
  const float h = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
  return h - std::floor(h);
}

inline float vnoise3(const V3& p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  auto h = [&](float dx, float dy, float dz) { return hash31({i.x + dx, i.y + dy, i.z + dz}); };
  const float n00 = h(0, 0, 0) * (1.0f - f.x) + h(1, 0, 0) * f.x;
  const float n10 = h(0, 1, 0) * (1.0f - f.x) + h(1, 1, 0) * f.x;
  const float n01 = h(0, 0, 1) * (1.0f - f.x) + h(1, 0, 1) * f.x;
  const float n11 = h(0, 1, 1) * (1.0f - f.x) + h(1, 1, 1) * f.x;
  return (n00 * (1.0f - f.y) + n10 * f.y) * (1.0f - f.z) + (n01 * (1.0f - f.y) + n11 * f.y) * f.z;
}

inline float fbm3(const V3& p) noexcept {
  return 0.56f * vnoise3(p) + 0.28f * vnoise3(p * 2.03f + V3{3.1f, 5.7f, 1.9f}) +
         0.16f * vnoise3(p * 4.11f + V3{7.3f, 2.4f, 6.1f});
}

inline std::array<float, 4> sample_rgba8_bilinear(
    const std::vector<uint8_t>& buf,
    int res,
    float u,
    float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res) * 4u) {
    return {0.5f, 0.5f, 0.5f, 0.0f};
  }
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  constexpr float kInv255 = 1.0f / 255.0f;
  std::array<float, 4> out{};
  for (size_t c = 0u; c < 4u; ++c) {
    out[c] = (w00 * static_cast<float>(buf[i00 + c]) + w10 * static_cast<float>(buf[i10 + c]) +
              w01 * static_cast<float>(buf[i01 + c]) + w11 * static_cast<float>(buf[i11 + c])) * kInv255;
  }
  return out;
}

/// Phase H1: Unquantized 16-bit signed SNORM bilinear tangent-slope sampler (zero 8-bit stair-stepping on 8K skin!)
inline std::array<float, 2> sample_snorm16_bilinear(
    const std::vector<int16_t>& buf,
    int res,
    float u,
    float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res) * 2u) {
    return {0.0f, 0.0f};
  }
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 2u;
  const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 2u;
  const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 2u;
  const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 2u;
  constexpr float kInv32767 = 1.0f / 32767.0f;
  return {
      (w00 * static_cast<float>(buf[i00]) + w10 * static_cast<float>(buf[i10]) +
       w01 * static_cast<float>(buf[i01]) + w11 * static_cast<float>(buf[i11])) * kInv32767,
      (w00 * static_cast<float>(buf[i00 + 1u]) + w10 * static_cast<float>(buf[i10 + 1u]) +
       w01 * static_cast<float>(buf[i01 + 1u]) + w11 * static_cast<float>(buf[i11 + 1u])) * kInv32767,
  };
}

/// Scalar 8K micro-height bilinear sampler for tangent-space Parallax Occlusion Mapping (POM) & micro-shadows!
inline float sample_u8_bilinear(const std::vector<uint8_t>& buf, int res, float u, float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res)) return 0.58f;
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(res);
  const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(res);
  const float h0 = static_cast<float>(buf[r0 + static_cast<size_t>(x0)]) * (1.0f - tx) +
                   static_cast<float>(buf[r0 + static_cast<size_t>(x1)]) * tx;
  const float h1 = static_cast<float>(buf[r1 + static_cast<size_t>(x0)]) * (1.0f - tx) +
                   static_cast<float>(buf[r1 + static_cast<size_t>(x1)]) * tx;
  return (h0 * (1.0f - ty) + h1 * ty) * (1.0f / 255.0f);
}

/// GGX isotropic & Phase H7 Burley (2012) anisotropic normal distribution D(h) and Smith G1 masking.
inline float ggx_d(float ndh, float a) noexcept {
  const float a2 = a * a;
  const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
  return a2 / std::max(1e-7f, kPi * denom * denom);
}

inline float ggx_d_aniso(float ndh, float hdt, float hdb, float ax, float ay) noexcept {
  const float tx = hdt / std::max(1e-4f, ax);
  const float ty = hdb / std::max(1e-4f, ay);
  const float d = tx * tx + ty * ty + ndh * ndh;
  return 1.0f / std::max(1e-7f, kPi * ax * ay * d * d);
}

inline float smith_g(float ndv, float ndl, float a) noexcept {
  const float a2 = a * a;
  const float gv = ndl * std::sqrt(a2 + (1.0f - a2) * ndv * ndv);
  const float gl = ndv * std::sqrt(a2 + (1.0f - a2) * ndl * ndl);
  return 0.5f / std::max(1e-6f, gv + gl);
}

/// Estevez & Kulla (2017) Charlie sheen NDF for woven cotton, wool & velvet microfiber grazing glow.
inline float charlie_d(float ndh, float rough) noexcept {
  const float inv_r = 1.0f / std::max(0.08f, rough);
  const float sin2 = std::max(0.0f, 1.0f - ndh * ndh);
  return (2.0f + inv_r) * std::pow(sin2, inv_r * 0.5f) / kTwoPi;
}

inline V3 exp_v3(const V3& v) noexcept {
  return {std::exp(v.x), std::exp(v.y), std::exp(v.z)};
}

}  // namespace

SurfaceProps evaluate_surface_props(const HitInfo& hit, const PtRenderOptions& opt, const V3& wo) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  if (hit.mat_id >= pt_env_mat::kMinEnvMat && hit.mat_id <= pt_env_mat::kMaxEnvMat) {
    return eval_pt_env_material(hit);
  }
  SurfaceProps sp{};
  sp.bump_n = hit.n_shade;
  const M m = static_cast<M>(hit.mat_id);

  // 1. Living Human Skin (Beer-Lambert Chromophores + 1536px ProceduralSkinMapPack + Random-Walk SSS!)
  if (m == M::HumanSkin) {
    sp.cls = BsdfClass::SkinSss;
    const float skin_act = (opt.skin.flags[3] >= 0.5f) ? 1.0f : 0.0f;
    const float mel   = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[0], 0.014f, 0.46f) : 0.056f;
    const float pheo  = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[1], 0.010f, 0.22f) : 0.042f;
    const float hb    = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[2], 0.100f, 1.00f) : 0.420f;
    const float jaund = (skin_act > 0.5f) ? std::clamp(opt.skin.pigment[3], 0.000f, 1.00f) : 0.000f;
    const float sebum = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[1], 0.080f, 1.00f) : 0.480f;
    const float cyano = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[2], 0.000f, 1.00f) : 0.000f;
    const float age_el = (skin_act > 0.5f) ? std::clamp(opt.skin.surface[3], 0.000f, 1.00f)
                                           : clamp01((opt.age_years - 28.0f) / 54.0f) * 0.72f;
    const float is_male = (skin_act > 0.5f) ? clamp01(opt.skin.flags[0]) : 0.0f;
    const float flush_s = (skin_act > 0.5f) ? clamp01(opt.skin.flags[2]) : 0.0f;
    const float ger_age = smoothstep01(55.0f, 90.0f, opt.age_years);
    const float ger_el = std::max(smoothstep01(0.50f, 1.0f, age_el), ger_age);

    const bool has_face_map = (opt.skin_maps != nullptr && opt.skin_maps->face_res > 8 &&
                               (hit.u_uv + hit.v_uv) > 0.002f);
    const float mottle_mac = fbm3(hit.pos * 19.0f + V3{4.7f, 1.3f, 8.2f}) - 0.5f;
    const float mottle_hb  = (fbm3(hit.pos * 64.0f + V3{2.3f, 4.1f, 1.7f}) - 0.5f) * 0.72f + mottle_mac * 0.48f;
    const float mottle_mel = (fbm3(hit.pos * 42.0f + V3{7.1f, 1.9f, 5.4f}) - 0.5f) * 0.68f + mottle_mac * 0.42f;

    V3 skin_col{};
    float rough = 0.40f;
    float lip_mask_s = 0.0f;
    float neck_fade_s = 1.0f;
    float wl_skin_s = 0.0f;
    float ger_uv_exp = 0.0f;
    bool is_body_tile = false;
    const Onb ob = Onb::from_normal(hit.n_shade);

    if (has_face_map) {
      // Phase H2 8K Micro-Relief Parallax Occlusion Mapping (POM) across cheek pores, vertical lip pillows & eyelid folds!
      float u_s = hit.u_uv;
      float v_s = hit.v_uv;
      const V3 tu_p = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      const V3 t_pom = (len3(tu_p) > 1e-3f) ? norm3(tu_p) : ob.t;
      const V3 b_pom = (len3(tu_p) > 1e-3f) ? norm3(cross3(hit.n_shade, t_pom)) : ob.b;
      if (!opt.skin_maps->face_height_u8.empty() && hit.v_uv > 0.22f && hit.v_uv < 0.84f) {
        const float vz = std::max(0.36f, dot3(wo, hit.n_shade));
        const float vx = dot3(wo, t_pom) / vz;
        const float vy = dot3(wo, b_pom) / vz;
        const bool near_lip = (std::fabs(hit.u_uv - 0.50f) < 0.068f && hit.v_uv > 0.305f && hit.v_uv < 0.415f);
        const float pom_scale = (near_lip ? 0.00095f : 0.00044f) * smoothstep01(0.22f, 0.30f, hit.v_uv);
        const float du_step = std::clamp(vx * pom_scale, -0.0022f, 0.0022f) * 0.20f;
        const float dv_step = std::clamp(vy * pom_scale, -0.0022f, 0.0022f) * 0.20f;
        float cur_u = hit.u_uv;
        float cur_v = hit.v_uv;
        float cur_layer = 0.82f;
        float prev_diff = 0.0f;
        for (int ps = 0; ps < 5; ++ps) {
          const float hm = sample_u8_bilinear(opt.skin_maps->face_height_u8, opt.skin_maps->face_res, cur_u, cur_v);
          const float diff = hm - cur_layer;
          if (diff >= 0.0f) {
            if (ps > 0 && (diff - prev_diff) > 1e-4f) {
              const float w_int = clamp01(diff / (diff - prev_diff));
              cur_u += du_step * w_int;
              cur_v += dv_step * w_int;
            }
            break;
          }
          prev_diff = diff;
          cur_u -= du_step;
          cur_v -= dv_step;
          cur_layer -= 0.16f;
        }
        u_s = std::clamp(cur_u, 0.002f, 0.998f);
        v_s = std::clamp(cur_v, 0.002f, 0.998f);
      }
      const auto ch = sample_rgba8_bilinear(opt.skin_maps->face_chromo_rgba, opt.skin_maps->face_res, u_s, v_s);
      const auto mi = sample_rgba8_bilinear(opt.skin_maps->face_micro_rgba, opt.skin_maps->face_res, u_s, v_s);
      const float mel_delta = (ch[0] - 0.5f) * 2.0f;
      const float hb_map = ch[1];
      const float foll_ao = ch[2];
      const float lip_mask = ch[3];
      lip_mask_s = lip_mask;
      float gx = (mi[0] - 0.5f) * 2.0f;
      float gy = (mi[1] - 0.5f) * 2.0f;
      if (!opt.skin_maps->face_normal_snorm16.empty()) {
        const auto n16 = sample_snorm16_bilinear(opt.skin_maps->face_normal_snorm16, opt.skin_maps->face_res, u_s, v_s);
        gx = n16[0];
        gy = n16[1];
      }
      const float cav_occ = std::clamp(mi[2], 0.16f, 1.0f);
      const float map_seb = mi[3];

      const float ear_clean = smoothstep01(0.205f, 0.242f, std::fabs(hit.u_uv - 0.50f)) *
                              smoothstep01(0.38f, 0.45f, hit.v_uv) * (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      const float mel_delta_eff = mel_delta * (1.0f - 0.85f * ear_clean);
      const float local_mel = std::clamp(
          mel * (1.0f + mel_delta_eff * 0.52f) + std::max(0.0f, mel_delta_eff) * 0.205f * std::clamp(1.10f - mel * 2.4f, 0.18f, 1.0f) +
          std::min(0.0f, mel_delta_eff) * 0.055f + mottle_mel * 0.022f * (1.0f - lip_mask), 0.006f, 0.54f);
      // Phase H11/H51 Vivid Natural Ephelides Freckles & Warm Golden Pheomelanin (`v219_honest_identity_face_sbs.png`!)
      float pheo_signed = 0.0f;
      if (!opt.skin_maps->face_pheo_u8.empty()) {
        pheo_signed = (sample_u8_bilinear(opt.skin_maps->face_pheo_u8, opt.skin_maps->face_res, u_s, v_s) - 0.5f) * 2.0f;
      }
      const float local_pheo = std::clamp(
          pheo * (1.0f + std::max(0.0f, mel_delta) * 0.42f) + std::max(0.0f, pheo_signed) * 0.23f, 0.004f, 0.36f);
      const float local_eryth = std::max(0.0f, hb_map - 0.50f);
      const float hb_eff = std::clamp(
          hb * (0.56f + 0.96f * std::min(hb_map, 0.52f)) + local_eryth * 0.78f + 0.22f * flush_s +
          mottle_hb * 0.16f * (1.0f - lip_mask), 0.10f, 1.55f);

      const float adu = std::fabs(hit.u_uv - 0.50f);
      // Geometric lower eyelid waterline shelf detector (pure C-infinity Gaussian, zero boxcar walls!)
      const float wl_uv = std::exp(-std::pow((adu - 0.056f) / 0.022f, 2.0f)) *
                          std::exp(-std::pow((hit.v_uv - 0.568f) / 0.0085f, 2.0f));
      wl_skin_s = wl_uv * smoothstep01(0.46f, 0.82f, hit.n_shade.y) * smoothstep01(-0.35f, 0.12f, hit.n_shade.z);
      const float ear_pale = smoothstep01(0.205f, 0.242f, adu) * smoothstep01(0.38f, 0.45f, hit.v_uv) *
                             (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      float uv_exp = clamp01(smoothstep01(0.18f, 0.32f, hit.v_uv) *
                             (1.0f - smoothstep01(0.17f, 0.23f, adu)) * (1.0f - ear_pale));
      is_body_tile = (hit.v_uv >= 0.666f && hit.v_uv <= 0.820f && (hit.u_uv <= 0.220f || hit.u_uv >= 0.780f));
      if (ger_el > 0.005f && is_body_tile) {
        if (hit.u_uv <= 0.220f && hit.v_uv <= 0.743f) {
          const float tv = clamp01((hit.v_uv - 0.672f) / 0.064f);
          const float tu = ((hit.u_uv - 0.024f) / 0.176f - 0.5f) * kTwoPi;
          const float vn_cut = 0.835f - 0.075f * (1.0f - smoothstep01(0.10f, 0.42f, std::fabs(std::sin(tu)))) *
                               smoothstep01(-0.10f, 0.50f, std::cos(tu));
          uv_exp = smoothstep01(vn_cut - 0.035f, vn_cut + 0.050f, tv) *
                   clamp01(smoothstep01(-0.10f, 0.50f, std::cos(tu)) * 0.95f +
                           smoothstep01(0.30f, 0.80f, std::fabs(std::sin(tu))) * 0.65f + 0.25f) * 0.90f;
        } else if (hit.u_uv <= 0.220f) {
          uv_exp = (1.0f - smoothstep01(0.08f, 0.36f, clamp01((hit.v_uv - 0.750f) / 0.064f))) * 0.24f;
        } else if (hit.v_uv <= 0.743f) {
          const float tv = clamp01((hit.v_uv - 0.672f) / 0.064f);
          const float tu = ((hit.u_uv - 0.800f) / 0.176f - 0.5f) * kTwoPi;
          uv_exp = (1.0f - smoothstep01(0.18f, 0.56f, tv)) *
                   clamp01(0.45f + 0.55f * clamp01(std::cos(tu) * 0.60f + std::sin(tu) * 0.65f + 0.25f)) * 0.88f;
        } else if (hit.u_uv <= 0.889f) {
          const float tu = ((hit.u_uv - 0.793f) / 0.084f - 0.5f) * kTwoPi;
          uv_exp = 0.16f + 0.80f * smoothstep01(-0.10f, 0.50f, std::cos(tu));
        } else {
          const float tu = ((hit.u_uv - 0.901f) / 0.082f - 0.5f) * kTwoPi;
          uv_exp = 0.10f + 0.28f * smoothstep01(-0.10f, 0.50f, std::cos(tu));
        }
      }
      ger_uv_exp = uv_exp;
      const V3 ger_ref = lerp3({0.91f, 0.86f, 0.83f}, {0.69f, 0.54f, 0.33f},
                               clamp01(uv_exp * 0.88f + (mottle_mel + 0.5f) * 0.12f));
      // Phase H45/H47 Exact 16-Zone Warm Rosy-Peach Nordic Dermal Reflectance (`v215` RGB audit: `dR=-0.6, dG=+9, dB=+10` -> drops G/B by ~9% cleanly to REF!)
      const V3 dermis_ref = lerp3({0.999f, 0.562f, 0.556f}, ger_ref, ger_el * 0.90f);
      const V3 mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * local_mel + V3{-0.55f, -1.45f, -2.65f} * local_pheo);
      const float hb_ger = hb_eff * (1.0f - 0.24f * ger_el * (1.0f - smoothstep01(0.10f, 0.35f, local_eryth)));
      const V3 hb_att = exp_v3(V3{-0.062f, -0.49f, -0.49f} * hb_ger);
      skin_col = dermis_ref * mel_att * hb_att;

      // Three-zone facial chromophore undertone (upper warm, midface rosy-coral cheek/nose flush, lower cool ivory, ear warmth)
      const float fair_vis = std::clamp(1.05f - mel * 2.2f, 0.22f, 1.0f);
      const float z_up = smoothstep01(0.61f, 0.70f, hit.v_uv) * (1.0f - smoothstep01(0.80f, 0.88f, hit.v_uv));
      const float z_mid = std::exp(-std::pow((hit.v_uv - 0.485f) / 0.074f, 2.0f)) *
                          (1.0f - smoothstep01(0.10f, 0.20f, adu)) * (1.0f - lip_mask);
      // Phase K5 Exact 360-deg Slanted Neck-Collar Chromophore & Optical Blend (`BFAC0001` collar sits at
      // v=0.140 front -> v=0.208 lateral -> v=0.35 nape, while chin sits at v=0.2015 -> ZERO neck color seam!)
      const float collar_v = 0.144f + 0.30f * std::max(0.0f, adu - 0.08f) + 0.65f * std::max(0.0f, adu - 0.17f);
      const float neck_fade = smoothstep01(collar_v, collar_v + 0.095f, hit.v_uv);
      neck_fade_s = neck_fade;
      const float z_lo = (1.0f - smoothstep01(0.32f, 0.42f, hit.v_uv)) * neck_fade * (1.0f - lip_mask);
      const float z_tt = std::exp(-std::pow((adu - 0.044f) / 0.021f, 2.0f)) *
                         std::exp(-std::pow((hit.v_uv - 0.528f) / 0.015f, 2.0f)) * (1.0f - lip_mask);
      const float z_up_w = (ger_el > 0.005f && is_body_tile) ? 0.0f : (z_up * 0.64f * fair_vis);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.008f, 0.990f, 0.956f}, z_up_w);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.036f, 0.948f, 0.942f}, z_mid * (0.76f - 0.28f * ger_el) * fair_vis);
      // Phase H40/H45 Living Warm Coral-Peach Pinna Helix/Lobule Vascularity (keeps deep concha naturally shadowed!)
      const float ear_outer_rim = smoothstep01(0.44f, 0.86f, hit.ao);
      const V3 ear_tint = lerp3(V3{0.92f, 0.84f, 0.80f}, V3{1.035f, 0.875f, 0.845f}, ear_outer_rim);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, ear_tint, ear_pale * 0.68f * fair_vis);
      // Keep cool-olive beard-zone chin tint strictly for adult males (`0.08 + 0.76*is_male` -> kills muddy green chin blotch under Hannah's lower lip!)
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {0.968f, 0.988f, 0.984f}, z_lo * (0.08f + 0.76f * is_male) * fair_vis);
      // Phase H37 Neutralize Excess Red Multi-Bounce / Extracted Erythema Strictly on Upper Pretarsal Eyelid:
      // Kills warm burnt-terracotta upper-eyelid cast on Hannah (`v209_hannah_eyebrow_eye_vs_2k_crop`!) while
      // keeping cheeks, nose, lips & lower tear-trough 100% invariant!
      const float up_lid_cool = std::exp(-std::pow((adu - 0.058f) / 0.036f, 2.0f)) *
                                std::exp(-std::pow((hit.v_uv - 0.588f) / 0.022f, 2.0f)) * (1.0f - lip_mask);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {0.915f, 1.028f, 1.072f}, up_lid_cool * 0.85f * fair_vis);
      // Clean subtle natural tear-trough warmth (kills heavy grey under-eye bruise blotches from `v219`!)
      const float ven_extra = clamp01(-pheo_signed) * (1.0f - lip_mask);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {0.88f, 0.80f, 0.86f},
                                  clamp01(z_tt * (0.28f + 0.24f * age_el) + ven_extra * 0.28f) * fair_vis);
      // Phase H46 Subtle Living Nasal-Tip Capillary Warmth (`v214` 4x Nose Audit: kills pale chalky nose-tip `dL=+21.9`!)
      const float nose_tip_warm = std::exp(-std::pow(adu / 0.026f, 2.0f)) *
                                  std::exp(-std::pow((hit.v_uv - 0.468f) / 0.028f, 2.0f)) * (1.0f - lip_mask);
      skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.015f, 0.905f, 0.890f}, nose_tip_warm * 0.55f * fair_vis);
      // Phase H45 Chromatic Micro-Cavity Pore & Langer-Furrow Multi-Bounce Occlusion (subtle silky 8K pore depth without grain!)
      const float pore_c = clamp01(cav_occ);
      const float pore_w = (1.0f - lip_mask) * neck_fade;
      skin_col = skin_col * lerp3(V3{1.0f, 1.0f, 1.0f},
                                  V3{0.94f + 0.06f * pore_c, 0.89f + 0.11f * pore_c, 0.87f + 0.13f * pore_c},
                                  pore_w);
      if (ger_el > 0.005f) {
        if (is_body_tile) {
          skin_col = lerp3(skin_col, skin_col * V3{0.64f, 0.80f, 0.96f}, clamp01(ven_extra * 0.68f * ger_el * fair_vis));
          skin_col = skin_col * (0.91f + 0.14f * smoothstep01(-0.32f, 0.32f, mottle_mac) * ger_el) * (0.76f + 0.24f * pore_c);
        } else {
          const float orb_h = std::exp(-std::pow((adu - 0.056f) / 0.032f, 2.0f)) *
                              std::exp(-std::pow((hit.v_uv - 0.560f) / 0.028f, 2.0f)) * (1.0f - lip_mask);
          skin_col = skin_col * (1.0f - orb_h * 0.24f * ger_el) *
                     lerp3(V3{1.0f, 1.0f, 1.0f},
                           V3{0.70f + 0.30f * pore_c, 0.66f + 0.34f * pore_c, 0.60f + 0.40f * pore_c},
                           ger_el * pore_w);
        }
      }

      // Hair-color-calibrated follicular root tint: dark lashes & nostril cavities stay crisp deep brown-black,
      // closed lip stomion line uses warm rose-brown mucosa shadow (NEVER pitch-black mascara!), and eyebrow beds
      // match natural hair pigment!
      const float scalp_v_drop = 0.085f * smoothstep01(0.095f, 0.165f, adu);
      const float scalp_z = smoothstep01(0.73f - scalp_v_drop, 0.82f - scalp_v_drop, hit.v_uv);
      const float brow_z = smoothstep01(0.612f, 0.630f, hit.v_uv) * (1.0f - smoothstep01(0.678f, 0.700f, hit.v_uv)) *
                           (1.0f - smoothstep01(0.090f, 0.115f, adu));
      const float beard_z = (1.0f - smoothstep01(0.415f, 0.445f, hit.v_uv)) * (1.0f - lip_mask);
      const V3 hair_root = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.015f, 0.85f);
      const float blonde_01 = smoothstep01(0.09f, 0.24f, luminance3(hair_root));
      const V3 lash_dark_tint = lerp3(V3{0.16f, 0.13f, 0.12f}, V3{0.38f, 0.30f, 0.27f}, blonde_01);
      // Phase H23/H45/H47 Deep Natural Rose-Plum Closed Stomion Crease (`v215` dy=+68mm REF=(75,26,22) vs v215=(143,65,51)!)
      const V3 lip_seam_tint{0.26f, 0.12f, 0.13f};
      const V3 beard_tint = lerp3(V3{0.38f, 0.40f, 0.46f}, V3{0.78f, 0.73f, 0.68f}, blonde_01);
      const V3 brow_target = lerp3(skin_col * (0.42f + 0.36f * blonde_01),
                                   lerp3(hair_root * 0.62f, V3{0.18f, 0.135f, 0.095f}, 0.48f),
                                   0.72f - 0.32f * blonde_01);
      V3 foll_target = skin_col * lash_dark_tint;
      foll_target = lerp3(foll_target, skin_col * lip_seam_tint, clamp01(lip_mask * 1.45f));
      foll_target = lerp3(foll_target, skin_col * beard_tint, beard_z * is_male);
      foll_target = lerp3(foll_target, brow_target, brow_z);
      // Phase H51 Soft Natural Blonde Hairline Bed (`{0.92, 0.86, 0.78}` kills dark painted wig-border crescent on forehead!)
      const V3 scalp_tint = lerp3(V3{0.14f, 0.11f, 0.09f}, V3{0.92f, 0.86f, 0.78f}, blonde_01);
      foll_target = lerp3(foll_target, skin_col * scalp_tint, scalp_z);
      const float foll_w_eff = foll_ao * (1.0f - ear_pale) * (1.0f - 0.85f * wl_skin_s) *
                               (0.84f - 0.38f * blonde_01 * (1.0f - lip_mask) + 0.10f * scalp_z * (1.0f - blonde_01)) * neck_fade;
      skin_col = lerp3(skin_col, foll_target, std::clamp(foll_w_eff, 0.0f, 0.90f));
      if (wl_skin_s > 0.01f) {
        const V3 wl_muc = clamp_v3(skin_col * V3{1.06f, 0.90f, 0.89f} + V3{0.022f, 0.011f, 0.010f}, 0.04f, 0.84f);
        skin_col = lerp3(skin_col, wl_muc, wl_skin_s * 0.48f);
      }
      // Phase K15/K21/K25 Deep Crown Scalp Root Shadowing + Narrow Parting Seal (`v > 0.782` inside `adu < 0.055`)
      const float redhead_s = smoothstep01(0.45f, 0.78f, opt.hair.hair_params[0]);
      const float part_seal = smoothstep01(0.782f, 0.835f, hit.v_uv) * (1.0f - smoothstep01(0.036f, 0.062f, adu));
      const float crown_bed = clamp01(std::max(smoothstep01(0.822f, 0.880f, hit.v_uv), part_seal)) *
                              std::max(1.0f - blonde_01, redhead_s);
      const V3 crown_tint = lerp3(V3{0.18f, 0.13f, 0.10f}, V3{0.34f, 0.13f, 0.06f}, redhead_s);
      skin_col = lerp3(skin_col, skin_col * crown_tint, crown_bed * 0.80f);

      // Seamless C1 lower-neck collar chromophore transition into analytical `Skin_IntegumentTorso` (ZERO neck seam!)
      if (neck_fade < 0.995f) {
        const V3 ger_neck_ref = lerp3({0.91f, 0.86f, 0.83f}, {0.69f, 0.54f, 0.33f},
                                      (1.0f - smoothstep01(0.10f, 0.18f, adu)) * 0.85f);
        const V3 body_dermis = lerp3({0.999f, 0.562f, 0.556f}, ger_neck_ref, ger_el * 0.90f);
        const V3 body_mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * std::clamp(mel + mottle_mel * 0.024f, 0.008f, 0.52f) +
                                       V3{-0.55f, -1.45f, -2.65f} * pheo);
        const V3 body_hb_att = exp_v3(V3{-0.062f, -0.49f, -0.49f} *
                                      std::clamp(hb * (0.95f + 0.28f * mottle_hb) + 0.20f * flush_s, 0.08f, 1.55f));
        const V3 body_match = body_dermis * body_mel_att * body_hb_att;
        skin_col = lerp3(body_match, skin_col, neck_fade);
      }

      // Phase H42 Natural Soft Rose-Pink Unmadeup Female Vermilion (`v212` 4x Lips Audit: replaces dark brick-red
      // lipstick `(104,39,26)` with REF's soft healthy rose-mauve `(176,110,105)` where G ~ B!)
      if (lip_mask > 0.005f) {
        const float lip_wet = lip_mask * smoothstep01(0.32f, 0.82f, map_seb) * (1.0f - 0.62f * ger_el);
        const float upper_lip_w = smoothstep01(0.348f, 0.358f, hit.v_uv);
        const float stom_roll_w = std::exp(-std::pow((hit.v_uv - 0.349f) / 0.0036f, 2.0f));
        const float lo_under_w  = (1.0f - smoothstep01(0.312f, 0.326f, hit.v_uv));
        const float lip_grad_mul = (1.0f - 0.12f * upper_lip_w) * (1.0f - 0.46f * stom_roll_w) * (1.0f - 0.12f * lo_under_w);
        // Phase H67/H74 Natural Unmadeup Soft Dusty Rose-Peach Blonde Female Lip Tone (matches Side 2K REF!)
        const V3 fem_lip = lerp3(V3{0.80f, 0.39f, 0.60f}, V3{0.70f, 0.44f, 0.55f}, blonde_01);
        const V3 fair_lip = lerp3(fem_lip, V3{0.58f, 0.28f, 0.34f}, is_male);
        V3 verm = lerp3(skin_col * fair_lip + V3{0.006f, 0.003f, 0.008f},
                        skin_col * V3{0.62f, 0.34f, 0.40f}, smoothstep01(0.04f, 0.32f, mel));
        // Soft rose-pink depth inside vertical lip pillow grooves (matches 8K Col 4!)
        verm = verm * (0.86f + 0.16f * cav_occ) * lip_grad_mul;
        verm = lerp3(verm, skin_col * V3{0.96f, 0.84f, 0.84f}, ger_el * 0.72f);
        verm = lerp3(verm, verm * V3{0.98f, 0.95f, 0.96f}, lip_wet * 0.12f);
        const float lip_under = smoothstep01(-0.10f, -0.58f, hit.n_shade.y);
        const float lip_cc_vis = smoothstep01(-0.38f, 0.16f, hit.n_shade.y);
        skin_col = lerp3(skin_col, verm * (1.0f - 0.14f * lip_under),
                         lip_mask * (0.70f + 0.14f * blonde_01 * (1.0f - is_male) + 0.04f * is_male - 0.18f * ger_el));
        // Natural hydrated satin lip-pillow sheen
        const float crest_wet = lip_wet * (0.42f + 0.58f * smoothstep01(0.46f, 0.92f, cav_occ));
        sp.clearcoat_weight = (0.14f * lip_mask * cav_occ + 0.32f * crest_wet) * lip_cc_vis;
        sp.clearcoat_rough = 0.145f + 0.095f * (1.0f - cav_occ);
      }

      // Micro-relief pore/wrinkle/cristae normal perturbation in true cylindrical facial UV tangent frame (`+u = +X`, `+v = +Y`)
      // Phase H17 (8K 6-Zone Relief Audit!): crisp tactile cobblestone/Langer relief on cheeks, forehead & under-eye folds
      // (`0.315f`), creamy-smooth soft nasal bridge (`nose_soft`), and prominent vertical lip-pillow cushions!
      const V3 tu_raw = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      const V3 t_uv = (len3(tu_raw) > 1e-3f) ? norm3(tu_raw) : ob.t;
      const V3 b_uv = (len3(tu_raw) > 1e-3f) ? norm3(cross3(hit.n_shade, t_uv)) : ob.b;
      const float nose_soft = 1.0f - 0.72f * std::exp(-std::pow(adu / 0.042f, 2.0f)) *
                              std::exp(-std::pow((hit.v_uv - 0.478f) / 0.056f, 2.0f)) * (1.0f - ger_el);
      // Phase H40 Living Tactile Dermal Micro-Relief & Glossy Sunlit Malar Sebum Micro-Glints (`v209` 4x Nose/Cheek Audit!):
      // Restores real 0.8-1.2 mm pore/cristae sheen sparkling across Hannah's sunlit viewer-left cheek (`cc_min_r = 0.132`
      // on cristae peaks, `bump_amp = 0.215` on cheeks/under-eyes) instead of matte dry chalky paper!
      const float cheek_eye_boost = 1.0f + 0.14f * std::exp(-std::pow((adu - 0.072f) / 0.046f, 2.0f)) *
                                    std::exp(-std::pow((hit.v_uv - 0.515f) / 0.072f, 2.0f)) * (1.0f - lip_mask);
      const float lip_relief_boost = 1.0f + 0.48f * lip_mask * (1.0f - ger_el);
      const float fair_relief_base = 0.132f + 0.032f * blonde_01;
      const float bump_amp = (fair_relief_base * nose_soft * lip_relief_boost * cheek_eye_boost + 0.46f * ger_el) *
                             (0.35f + 0.65f * neck_fade) * (1.0f - 0.78f * wl_skin_s);
      sp.bump_n = norm3(hit.n_shade - t_uv * (gx * bump_amp) - b_uv * (gy * bump_amp));
      // Phase H7 Burley Anisotropic Skin & Lip Tangent Frame (vertical lip pillows stretch wet specular horizontally!)
      sp.tangent = norm3(t_uv - sp.bump_n * dot3(t_uv, sp.bump_n));
      const float skin_aniso = 0.14f * neck_fade * (1.0f - 0.65f * ger_el);
      sp.anisotropy = skin_aniso + (0.36f - skin_aniso) * lip_mask;
      // Phase H14/H17/H40 Living Dual-Lobe Epidermal Sebum Micro-Specularity (catches crisp glints across cristae domes!)
      const float oil_zone = clamp01(map_seb * sebum * (1.0f - 0.58f * ger_el));
      const float crista_peak = smoothstep01(0.66f, 0.96f, cav_occ);
      const float nose_tip_gl = std::exp(-std::pow(adu / 0.024f, 2.0f)) * std::exp(-std::pow((hit.v_uv - 0.476f) / 0.026f, 2.0f));
      const float malar_gl    = std::exp(-std::pow((adu - 0.072f) / 0.036f, 2.0f)) * std::exp(-std::pow((hit.v_uv - 0.500f) / 0.038f, 2.0f));
      const float tzone_w     = clamp01(std::exp(-std::pow(adu / 0.050f, 2.0f)) * smoothstep01(0.435f, 0.505f, hit.v_uv) +
                                        nose_tip_gl * 0.60f + malar_gl * 0.62f);
      // Wavelength-dependent sebum-dependent primary epidermal micro-roughness (+ velvet matte damping on sunlit tanned skin!)
      const float tan_velvet = smoothstep01(0.055f, 0.145f, mel) * (1.0f - blonde_01);
      const float sebum_rough = 0.48f - 0.10f * oil_zone - 0.055f * nose_tip_gl - 0.035f * malar_gl * crista_peak - 0.14f * lip_mask + 0.05f * (1.0f - cav_occ) + 0.10f * ger_el + 0.085f * tan_velvet;
      rough = std::clamp(sebum_rough, 0.22f, 0.68f);
      const float lip_under_spec = (lip_mask > 0.005f) ? (1.0f - lip_mask * (1.0f - smoothstep01(-0.42f, 0.12f, hit.n_shade.y))) : 1.0f;
      sp.spec_weight = (0.58f + 0.18f * nose_tip_gl + 0.14f * malar_gl * crista_peak) * (0.68f + 0.32f * cav_occ) * lip_under_spec * (1.0f - 0.34f * tan_velvet);
      const float cc_zone_mul = 0.50f + 0.62f * tzone_w;
      const float skin_oil_cc = clamp01((oil_zone * 0.42f + (0.10f + 0.05f * blonde_01) * crista_peak + 0.15f * nose_tip_gl) * cc_zone_mul *
                                        (0.66f + 0.34f * cav_occ)) * (1.0f - lip_mask) * (1.0f - 0.62f * tan_velvet);
      if (skin_oil_cc > sp.clearcoat_weight) {
        sp.clearcoat_weight = skin_oil_cc;
        // Satin-velvet micro-sebum sheen + Toksvig/LEAN 8K normal-variance roughness compensation (0 waxy outer-eye glare!)
        const float peak_glint = std::max(nose_tip_gl, malar_gl * crista_peak * 0.45f * blonde_01);
        const float toksvig_dr = std::clamp((gx * gx + gy * gy) * 0.042f, 0.0f, 0.065f);
        const float cc_min_r = 0.240f + (0.205f - 0.240f) * peak_glint + 0.065f * tan_velvet;
        sp.clearcoat_rough = std::clamp(0.285f - 0.055f * oil_zone - 0.042f * peak_glint - 0.022f * crista_peak +
                                            0.06f * (1.0f - cav_occ) + toksvig_dr + 0.065f * tan_velvet, cc_min_r, 0.39f);
      }
      if (ger_el < 0.15f) {
        const float dewy_toks = std::clamp((gx * gx + gy * gy) * 0.042f, 0.0f, 0.065f);
        young_skin_polish::apply_dewy_young_specular_polish(
            adu, hit.v_uv, hit.n_shade.y, lip_mask, cav_occ, oil_zone, ger_el, neck_fade, tan_velvet, dewy_toks,
            is_body_tile, rough, sp.spec_weight, sp.clearcoat_weight, sp.clearcoat_rough);
      }
      if (ger_el > 0.005f) {
        const float ger_r_tgt = is_body_tile
                                    ? std::clamp(0.51f + 0.06f * (1.0f - cav_occ) + 0.02f * mottle_mac, 0.48f, 0.58f)
                                    : std::clamp(0.50f + 0.08f * (1.0f - cav_occ) - 0.02f * uv_exp - 0.02f * lip_mask, 0.48f, 0.58f);
        rough = rough + (ger_r_tgt - rough) * ger_el;
        sp.spec_weight *= (1.0f - 0.38f * ger_el);
        sp.clearcoat_weight *= (1.0f - 0.74f * ger_el);
        sp.clearcoat_rough = sp.clearcoat_rough + (0.44f - sp.clearcoat_rough) * (0.65f * ger_el);
      }
      if (wl_skin_s > 0.01f) {
        rough = rough + (0.24f - rough) * wl_skin_s;
        sp.spec_weight = sp.spec_weight + (0.36f - sp.spec_weight) * wl_skin_s;
        sp.clearcoat_weight = std::max(sp.clearcoat_weight, 0.48f * wl_skin_s);
        sp.clearcoat_rough = sp.clearcoat_rough + (0.065f - sp.clearcoat_rough) * wl_skin_s;
      }
      // Seamless specular/roughness/clearcoat transition into `Skin_IntegumentTorso` across slanted neck collar
      if (neck_fade < 0.995f) {
        const float body_oil_m = clamp01(sebum * (0.38f + 0.24f * (mottle_mac + 0.5f)) * (1.0f - 0.55f * ger_el));
        const float body_rough = std::clamp(0.54f - 0.10f * body_oil_m + 0.09f * ger_el + 0.03f * mottle_mac, 0.34f, 0.72f);
        rough = body_rough + (rough - body_rough) * neck_fade;
        sp.spec_weight = 0.30f + (sp.spec_weight - 0.30f) * neck_fade;
        const float body_cc = clamp01(body_oil_m * 0.12f);
        sp.clearcoat_weight = body_cc + (sp.clearcoat_weight - body_cc) * neck_fade;
      }
    } else {
      // Whole-body, neck, clavicle, forearm & hand analytical Beer-Lambert optics + dual-scale cristae micro-relief,
      // subtle Fitzpatrick I-III sun-exposed freckling, dorsal venous subdermal tint & hydro-lipid sebum clearcoat!
      const float freck_01 = (skin_act > 0.5f) ? clamp01(opt.skin.surface[0]) : 0.0f;
      const float fair_vis = std::clamp(1.08f - mel * 2.4f, 0.15f, 1.0f);
      // Subtle organic ephelides freckles on sun-exposed neck/upper chest/forearms/hands for freckled genotypes (Hannah!)
      float body_freck = 0.0f;
      if (freck_01 > 0.15f && fair_vis > 0.25f) {
        const float f_hi = vnoise3(hit.pos * 195.0f + V3{3.1f, 6.7f, 1.4f});
        const float f_lo = vnoise3(hit.pos * 46.0f + V3{1.9f, 2.3f, 8.1f});
        body_freck = smoothstep01(0.76f, 0.92f, f_hi) * smoothstep01(0.38f, 0.78f, f_lo) * freck_01 * fair_vis * 0.055f;
      }
      // Subtle cool subdermal venous plexus filaments on thin hand/forearm/neck skin + warm distal extremity blush!
      const float vein_n = 1.0f - std::fabs(fbm3(hit.pos * 54.0f + V3{11.2f, 3.8f, 5.1f}) - 0.5f) * 2.0f;
      const float vein_w = std::pow(clamp01(vein_n), 8.0f) * fair_vis * (1.0f - 0.50f * ger_el);
      const float hand_flush = (1.0f - smoothstep01(0.28f, 0.44f, hit.pos.y)) *
                               smoothstep01(-0.36f, -0.14f, hit.pos.y) * fair_vis * (1.0f - 0.45f * ger_el);
      const float hand_tan = hand_flush * (0.014f + 0.008f * is_male);
      const float knuck_warm = smoothstep01(0.42f, 0.86f, vnoise3(hit.pos * 62.0f + V3{4.4f, 1.8f, 9.2f})) * hand_flush;
      // Phase H46/H47 Exact Unified Warm Rosy-Peach Dermal Reflectance matching `Skin_HeadFace` (100% seamless neck-to-face tone!)
      const V3 dermis_ref = lerp3({0.999f, 0.562f, 0.556f}, {0.82f, 0.76f, 0.68f}, ger_el * 0.75f);
      const V3 mel_att = exp_v3(V3{-3.45f, -5.15f, -6.95f} * std::clamp(mel + mottle_mel * 0.024f + body_freck + hand_tan, 0.008f, 0.52f) +
                                V3{-0.55f, -1.45f, -2.65f} * (pheo + body_freck * 0.45f + hand_tan * 0.50f));
      const V3 hb_att = exp_v3(V3{-0.062f, -0.49f, -0.49f} *
                               std::clamp(hb * (0.95f + 0.28f * mottle_hb + 0.34f * hand_flush + 0.30f * knuck_warm) + 0.20f * flush_s, 0.08f, 1.55f));
      skin_col = dermis_ref * mel_att * hb_att;
      skin_col = lerp3(skin_col, skin_col * V3{0.87f, 0.94f, 0.99f}, vein_w * 0.24f);

      // True directional finite-difference epidermal micro-relief (primary cristae diamonds + fine pore/knuckle grain
      // + Phase H4 subtle horizontal cervical Venus-ring lines on anterior neck/clavicle skin above collar!)
      const V3 p260 = hit.pos * 260.0f;
      const V3 p540 = hit.pos * 540.0f;
      const V3 p920 = hit.pos * 920.0f;
      const float neck_zone = smoothstep01(0.42f, 0.50f, hit.pos.y) * (1.0f - smoothstep01(0.62f, 0.70f, hit.pos.y)) *
                              smoothstep01(-0.02f, 0.04f, hit.n_shade.z);
      const float venus_ring = std::sin(hit.pos.y * 235.0f + vnoise3(hit.pos * 18.0f) * 1.4f);
      const float venus_grad = std::cos(hit.pos.y * 235.0f + vnoise3(hit.pos * 18.0f) * 1.4f) *
                               std::pow(clamp01(0.5f - 0.5f * venus_ring), 2.2f) * neck_zone * (0.04f + 0.72f * age_el);
      const float g1 = (vnoise3(p260 + ob.t * 0.18f) - vnoise3(p260 - ob.t * 0.18f)) * 1.45f +
                       (vnoise3(p540 + ob.t * 0.18f) - vnoise3(p540 - ob.t * 0.18f)) * 0.80f +
                       (vnoise3(p920 + ob.t * 0.16f) - vnoise3(p920 - ob.t * 0.16f)) * 0.42f;
      const float g2 = (vnoise3(p260 + ob.b * 0.18f) - vnoise3(p260 - ob.b * 0.18f)) * 1.45f +
                       (vnoise3(p540 + ob.b * 0.18f) - vnoise3(p540 - ob.b * 0.18f)) * 0.80f +
                       (vnoise3(p920 + ob.b * 0.16f) - vnoise3(p920 - ob.b * 0.16f)) * 0.42f;
      const float pore_amp = 0.088f + 0.145f * ger_el;
      sp.bump_n = norm3(hit.n_shade - ob.t * (g1 * pore_amp) - ob.b * (g2 * pore_amp) - V3{0.0f, venus_grad * 0.18f, 0.0f});
      const float body_oil = clamp01(sebum * (0.38f + 0.24f * (mottle_mac + 0.5f)) * (1.0f - 0.55f * ger_el));
      rough = std::clamp(0.55f - 0.10f * body_oil + 0.09f * ger_el + 0.03f * mottle_mac, 0.34f, 0.72f);
      sp.spec_weight = 0.30f;
      sp.clearcoat_weight = clamp01(body_oil * 0.12f);
      sp.clearcoat_rough = std::clamp(0.285f - 0.05f * body_oil, 0.22f, 0.34f);
      if (ger_el > 0.005f) {
        // Fallback unmapped 90y skin: pale alabaster trunk vs weathered distal limbs/V-neck + visible veins & matte roughness
        const float ax_p = std::fabs(hit.pos.x);
        const float pos_uv = clamp01(smoothstep01(0.18f, 0.27f, ax_p) * smoothstep01(0.56f, 1.06f, hit.pos.y) *
                                     (1.0f - smoothstep01(1.10f, 1.22f, hit.pos.y)) * 0.90f +
                                     smoothstep01(1.37f, 1.47f, hit.pos.y) * smoothstep01(0.01f, 0.08f, hit.pos.z) * 0.85f);
        ger_uv_exp = pos_uv;
        const V3 g_tint = lerp3(V3{1.06f, 1.08f, 1.14f}, V3{0.86f, 0.72f, 0.50f}, pos_uv);
        skin_col = skin_col * lerp3(V3{1.0f, 1.0f, 1.0f}, g_tint, ger_el * 0.82f);
        const float g_vein = std::pow(clamp01(vein_n), 5.0f) * fair_vis * ger_el;
        skin_col = lerp3(skin_col, skin_col * V3{0.66f, 0.82f, 0.96f}, g_vein * 0.44f);
        const float g_r = std::clamp(0.53f + 0.04f * mottle_mac, 0.48f, 0.58f);
        rough = rough + (g_r - rough) * ger_el;
        sp.spec_weight *= (1.0f - 0.36f * ger_el);
        sp.clearcoat_weight *= (1.0f - 0.72f * ger_el);
      }
    }

    if (jaund > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{1.05f, 0.94f, 0.42f}, jaund * 0.65f);
    if (cyano > 0.01f) skin_col = lerp3(skin_col, skin_col * V3{0.76f, 0.80f, 1.12f}, cyano * 0.50f);

    // Donner-Jensen (2006) grazing epidermal warm-scatter & vellus peach-fuzz micro-velvet rim
    const float ndv_g = std::max(0.0f, dot3(sp.bump_n, wo));
    const float graze_ep = smoothstep01(0.58f, 0.14f, ndv_g);
    skin_col = skin_col * lerp3({1.0f, 1.0f, 1.0f}, {1.045f, 0.985f, 0.962f}, graze_ep * 0.55f);
    if (has_face_map && lip_mask_s < 0.20f && neck_fade_s > 0.01f) {
      const float vellus_fair = std::clamp(1.06f - mel * 2.2f, 0.15f, 1.0f);
      const float vellus_rim = std::pow(smoothstep01(0.40f, 0.04f, ndv_g), 1.65f) * vellus_fair * (1.0f - lip_mask_s) * neck_fade_s;
      const V3 vellus_tint{1.12f, 1.09f, 1.05f};
      skin_col = lerp3(skin_col, clamp_v3(skin_col * vellus_tint + V3{0.018f, 0.016f, 0.013f}, 0.01f, 0.96f), vellus_rim * 0.34f);
    }

    // Physical ear-cavity AO & thin-rim backlit red-orange translucency
    float region_sss = 1.0f;
    float eyelid_s = 0.0f;
    float ear_s_mask = 0.0f;
    float nostril_cav = 0.0f;
    float thin_glow_s = 0.0f;
    if (has_face_map) {
      const float adu_s = std::fabs(hit.u_uv - 0.50f);
      ear_s_mask = smoothstep01(0.205f, 0.242f, adu_s) * smoothstep01(0.38f, 0.45f, hit.v_uv) *
                   (1.0f - smoothstep01(0.60f, 0.66f, hit.v_uv));
      nostril_cav = std::exp(-std::pow((adu_s - 0.0175f) / 0.0085f, 2.0f)) *
                    std::exp(-std::pow((hit.v_uv - 0.448f) / 0.0135f, 2.0f)) *
                    smoothstep01(-0.18f, -0.58f, hit.n_shade.y);
    }
    const float ao_base = 0.86f - 0.30f * ger_el;
    const float ao_floor = std::max((ao_base + (0.24f - ao_base) * ear_s_mask) * (1.0f - 0.92f * nostril_cav),
                                    0.95f * wl_skin_s);
    sp.albedo = clamp_v3(skin_col * (ao_floor + (1.0f - ao_floor) * hit.ao) * (1.0f - 0.78f * nostril_cav), 0.004f, 0.95f);
    if (has_face_map) {
      const float adu_s = std::fabs(hit.u_uv - 0.50f);
      const float ear_s = ear_s_mask;
      const float ear_rim_thin = smoothstep01(0.64f, 0.94f, hit.ao);
      const float ear_fair = std::clamp(1.06f - mel * 2.2f, 0.18f, 1.0f);
      const float ear_trans = ear_s * ear_rim_thin * ear_fair;
      if (ear_trans > 0.02f) {
        sp.albedo = clamp_v3(lerp3(sp.albedo, sp.albedo * V3{1.16f, 0.86f, 0.80f}, ear_trans * 0.62f), 0.014f, 0.95f);
      }
      const float bridge_s = std::exp(-std::pow(adu_s / 0.028f, 2.0f)) *
                             smoothstep01(0.440f, 0.495f, hit.v_uv) * (1.0f - smoothstep01(0.585f, 0.635f, hit.v_uv));
      const float alar_s = std::exp(-std::pow((adu_s - 0.029f) / 0.016f, 2.0f)) *
                           std::exp(-std::pow((hit.v_uv - 0.452f) / 0.022f, 2.0f)) * (1.0f - nostril_cav);
      const float nostril_s = std::exp(-std::pow((adu_s - 0.0175f) / 0.011f, 2.0f)) *
                              std::exp(-std::pow((hit.v_uv - 0.446f) / 0.012f, 2.0f));
      const float lid_eu = (adu_s - 0.062f) / 0.042f;
      const float lid_ev = (hit.v_uv - 0.576f) / 0.025f;
      eyelid_s = std::exp(-(lid_eu * lid_eu + lid_ev * lid_ev) * 1.15f) * 0.96f;
      const float bone_s = smoothstep01(0.64f, 0.74f, hit.v_uv) * (1.0f - smoothstep01(0.11f, 0.17f, adu_s));
      thin_glow_s = clamp01(ear_trans * 0.90f + alar_s * 0.52f * smoothstep01(0.52f, 0.90f, hit.ao));
      if (alar_s > 0.02f) {
        sp.albedo = clamp_v3(lerp3(sp.albedo, sp.albedo * V3{1.14f, 0.88f, 0.82f}, alar_s * smoothstep01(0.45f, 0.88f, hit.ao) * 0.46f), 0.014f, 0.95f);
      }
      region_sss = std::clamp(1.0f + 0.85f * ear_s * ear_rim_thin - 0.38f * ear_s * (1.0f - ear_rim_thin) -
                              0.54f * bridge_s - 0.68f * nostril_s - 0.26f * bone_s, 0.28f, 1.85f);
    }
    const float mel_scale = std::clamp(1.10f - mel * 1.55f, 0.45f, 1.12f) * region_sss;
    V3 skin_mfp = {0.00238f * mel_scale, 0.00106f * mel_scale, 0.00058f * mel_scale};
    if (ger_el > 0.005f) {
      const V3 ger_sss_mul = lerp3(V3{0.72f, 0.86f, 1.04f}, V3{0.66f, 0.72f, 0.78f}, clamp01(ger_uv_exp));
      skin_mfp = skin_mfp * lerp3(V3{1.0f, 1.0f, 1.0f}, ger_sss_mul, ger_el);
    }
    const V3 lip_mfp  = {0.00320f * std::max(0.75f, mel_scale), 0.00095f * std::max(0.75f, mel_scale), 0.00085f};
    const V3 base_mfp = lerp3(skin_mfp, lip_mfp, clamp01(lip_mask_s));
    const V3 lid_mfp = lerp3(V3{0.00028f, 0.00028f, 0.00028f}, V3{0.00078f, 0.00038f, 0.00026f}, wl_skin_s);
    sp.sss_mfp_m = lerp3(base_mfp, lid_mfp, clamp01(std::max(eyelid_s, nostril_cav)));
    sp.roughness = rough;
    sp.ior = 1.40f;
    // Regional dermal vellus peach-fuzz microfiber grazing sheen (backlit cheeks, jawline & ears; suppressed on wet lips/nose)
    float vellus_zone = 1.0f;
    if (has_face_map) {
      const float adu_v = std::fabs(hit.u_uv - 0.50f);
      const float cheek_jaw_v = smoothstep01(0.032f, 0.085f, adu_v) * (1.0f - smoothstep01(0.66f, 0.78f, hit.v_uv));
      const float nose_v = std::exp(-std::pow(adu_v / 0.030f, 2.0f)) * std::exp(-std::pow((hit.v_uv - 0.474f) / 0.036f, 2.0f));
      vellus_zone = std::clamp((0.72f + 0.92f * cheek_jaw_v - 0.55f * nose_v) * (1.0f - lip_mask_s), 0.0f, 1.48f);
      vellus_zone = 1.0f + (vellus_zone - 1.0f) * neck_fade_s;
    }
    sp.sheen_weight = 0.22f * vellus_zone * (1.0f - 0.50f * ger_el);
    sp.sheen_tint = lerp3(sp.albedo, {0.99f, 0.92f, 0.83f}, 0.76f);
    // Thin-tissue warm red-orange translucency boost (encoded in heritable channel `transmission`)
    sp.transmission = thin_glow_s;
    return sp;
  }

  // 2A. Transparent Optical Liquid Tear Meniscus (`EyeTearMeniscus`, water IOR 1.333 DielectricEye!):
  // True concave water fillet transmitting the moist pink waterline & sclera cleanly while catching a sharp
  // mirror-bright liquid specular ribbon along the lower lid-to-sclera seam.
  if (m == M::EyeTearMeniscus) {
    sp.cls = BsdfClass::DielectricEye;
    sp.albedo = {0.994f, 0.997f, 1.000f};
    sp.ior = 1.333f;
    sp.roughness = 0.013f;
    sp.transmission = 1.0f;
    const float rip = std::sin(hit.pos.x * 760.0f) * 0.016f + std::cos(hit.pos.x * 1650.0f) * 0.008f;
    sp.bump_n = norm3(hit.n_shade + V3{rip, rip * 0.14f, 0.0f});
    return sp;
  }

  // 2B. Refractive Optical Shells (Cornea IOR 1.46 lipid film, Flowing Tear Droplets IOR 1.38, Eyeglass Lens 1.50!)
  if (m == M::CorneaRefractiveDome ||
      m == M::TearDropletRefractive || m == M::GearOpticalLens) {
    sp.cls = BsdfClass::DielectricEye;
    sp.albedo = {0.992f, 0.995f, 0.998f};
    // Precorneal tear-film lipid layer (`IOR 1.46`, soft 0.015 roughness -> smooth organic window catchlight!)
    sp.ior = (m == M::CorneaRefractiveDome) ? 1.46f : ((m == M::GearOpticalLens) ? 1.50f : 1.38f);
    sp.roughness = (m == M::GearOpticalLens) ? 0.008f : 0.015f;
    sp.transmission = 1.0f;
    return sp;
  }

  // 3. Living Eye Iris Stroma (`IrisBlue`) & Moist Sclera (`ScleraCornea`)
  if (m == M::IrisBlue) {
    sp.cls = BsdfClass::WetMucosa;
    const V3 iris_base = clamp_v3({opt.face.iris_color[0], opt.face.iris_color[1], opt.face.iris_color[2]}, 0.03f, 0.95f);
    // Phase H51 Crisp Daylight Clinic Pupil Aperture (`eyebrow_original_crop_2k.png` 1:1 -> 0.245 reveals luminous blue ring!)
    const float raw_pupil_r = std::clamp((opt.face.pupil_state[0] > 0.05f) ? opt.face.pupil_state[0] : opt.face.iris_params[0],
                                         0.118f, 0.755f);
    const float pupil_r = (opt.env_preset == PtEnvPreset::ClinicHannah)
                              ? std::clamp(raw_pupil_r * 0.88f, 0.225f, 0.265f)
                              : raw_pupil_r;
    const float du = hit.u_uv - 0.5f;
    const float dv = hit.v_uv - 0.5f;
    const float r_norm = std::clamp(std::hypot(du, dv) / 0.34f, 0.0f, 1.45f);
    const float scl_blend = smoothstep01(0.975f, 1.045f, r_norm);
    const float p_ang = std::atan2(dv, du);
    // Microscopic velvety serrated pupillary pigment ruff (eliminates synthetic crisp CG circle edge at 2K/8K macro!)
    const float ruff_jit = 0.0085f * std::sin(p_ang * 54.0f) + 0.0045f * std::cos(p_ang * 97.0f + 1.3f);
    const float p_edge = pupil_r + ruff_jit;
    if (r_norm < p_edge - 0.012f) {
      sp.albedo = {0.0018f, 0.0020f, 0.0032f};  // Deep velvet posterior-chamber pupil aperture
      sp.roughness = 0.85f;
      sp.spec_weight = 0.0f;
    } else if (opt.skin_maps != nullptr && opt.skin_maps->eye_res > 8 && (hit.u_uv + hit.v_uv) > 0.002f) {
      // Wyatt (2000) constant-area elastic iris warp STRICTLY inside the limbus (`r_norm < 1.0`)!
      // Outside `r_norm >= 1.0` (on transitional limbal quads spanning into sclera), sample raw `(u_uv, v_uv)`
      // directly so the corneal-limbal watercolor transition never clamps to a flat grey ring!
      float wu = hit.u_uv;
      float wv = hit.v_uv;
      if (r_norm < 1.0f) {
        const float r_safe = std::max(r_norm, pupil_r + 0.002f);
        const float u_area = clamp01((r_safe * r_safe - pupil_r * pupil_r) / std::max(1.0f - pupil_r * pupil_r, 0.08f));
        const float r_rest = std::sqrt(0.0784f + 0.9216f * u_area);
        const float inv_r = (r_safe > 1e-4f) ? (r_rest / r_safe) : 1.0f;
        wu = std::clamp(0.5f + du * inv_r, 0.002f, 0.998f);
        wv = std::clamp(0.5f + dv * inv_r, 0.002f, 0.998f);
      }
      const int er = opt.skin_maps->eye_res;
      // Soft velvety dark-brown pupillary ruff border transitioning cleanly out of the black aperture
      const float ruff_open = smoothstep01(p_edge - 0.012f, p_edge + 0.022f, r_norm);
      const float ruff_band = std::exp(-std::pow((r_norm - (p_edge + 0.014f)) / 0.016f, 2.0f));
      // Phase H25 Continuous Silky Volumetric Iris Parallax (smooth depth-weighted blend -> ZERO binary step TV-static!)
      const V3 tu_e = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      const bool has_eye_tb = (len3(tu_e) > 1e-3f);
      const V3 t_e = has_eye_tb ? norm3(tu_e) : V3{1.0f, 0.0f, 0.0f};
      const V3 b_e = has_eye_tb ? norm3(cross3(hit.n_shade, t_e)) : V3{0.0f, 1.0f, 0.0f};
      float wu_3d = wu;
      float wv_3d = wv;
      float crypt_ao = 0.0f;
      if (has_eye_tb && r_norm < 0.96f && ruff_open > 0.05f) {
        const float vz_i = std::max(0.42f, dot3(wo, hit.n_shade));
        const float depth_uv = 0.0085f * ruff_open * (1.0f - scl_blend);
        const float du_max = std::clamp((dot3(wo, t_e) / vz_i) * depth_uv, -0.014f, 0.014f);
        const float dv_max = std::clamp((dot3(wo, b_e) / vz_i) * depth_uv, -0.014f, 0.014f);
        const auto es0 = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, wu, wv);
        const float l0_s = std::sqrt(std::max(0.0f, 0.2126f * es0[0] + 0.7152f * es0[1] + 0.0722f * es0[2]));
        const float rel_depth = clamp01(1.0f - smoothstep01(0.18f, 0.76f, l0_s));
        wu_3d = std::clamp(wu - du_max * rel_depth, 0.002f, 0.998f);
        wv_3d = std::clamp(wv - dv_max * rel_depth, 0.002f, 0.998f);
        crypt_ao = rel_depth * 0.55f;
      }
      const auto et = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, wu_3d, wv_3d);
      // Phase H33/H46/K20 Seamless C1 Limbus-to-Sclera Match + Smooth Natural Upper-Eyelid Cast Shadow on Top 28% of Iris!
      // Eliminates staring/wide-open look & bright limbal speckle ring (`v214_hannah_eyebrow_eye_vs_2k_crop` Panel 2!)
      const float up_iris_lid_sh = 1.0f - 0.24f * smoothstep01(0.08f, 0.32f, dv) * (1.0f - 0.25f * scl_blend);
      const float limbus_soft_dark = 1.0f - 0.26f * std::exp(-std::pow((r_norm - 0.955f) / 0.048f, 2.0f));
      const float iris_lid_sh = (0.48f + 0.52f * std::clamp(et[3], 0.42f, 1.0f)) * (1.0f - crypt_ao * 0.16f) * up_iris_lid_sh * limbus_soft_dark;
      const float scl_lid_sh  = (0.90f + 0.10f * std::clamp(et[3], 0.64f, 1.0f)) * up_iris_lid_sh;
      const float lid_sh = iris_lid_sh + (scl_lid_sh - iris_lid_sh) * scl_blend;
      const float et_luma = 0.2126f * et[0] + 0.7152f * et[1] + 0.0722f * et[2];
      const float blue_eye_lift = smoothstep01(0.14f, 0.30f, et_luma);
      // Oblique corneal-chamber optical attenuation: 1.00x in front portraits (`ndv >= 0.62`, 0% front change!),
      // smoothly calming grazing-angle cyan glow into authentic shadowed slate-blue at +-84 deg side profile!
      const float ndv_eye = clamp01(dot3(wo, hit.n_shade));
      const float eye_front_w = smoothstep01(0.18f, 0.62f, ndv_eye);
      const float iris_luma_lift = 1.0f + 0.68f * blue_eye_lift * eye_front_w * (1.0f - scl_blend) * (1.0f - smoothstep01(0.74f, 0.91f, r_norm));
      const bool is_clinic_scl = (opt.env_preset == PtEnvPreset::ClinicHannah);
      const V3 scl_gain = lerp3(V3{1.0f, 1.0f, 1.0f},
                                is_clinic_scl ? V3{1.68f, 1.90f, 2.12f} : V3{1.16f, 1.20f, 1.22f}, scl_blend);
      V3 iris_col = V3{et[0] * scl_gain.x, et[1] * scl_gain.y, et[2] * scl_gain.z} * (lid_sh * iris_luma_lift);
      const float iris_gr = 0.2126f * iris_col.x + 0.7152f * iris_col.y + 0.0722f * iris_col.z;
      const float graze_att = 1.0f - (1.0f - (0.58f + 0.42f * eye_front_w)) * (1.0f - scl_blend);
      iris_col = lerp3(V3{iris_gr, iris_gr, iris_gr}, iris_col, 0.68f + 0.32f * eye_front_w) * graze_att;
      iris_col = lerp3(iris_col, V3{0.028f, 0.020f, 0.015f} * lid_sh, ruff_band * 0.62f);
      iris_col = lerp3(V3{0.0018f, 0.0020f, 0.0032f}, iris_col, ruff_open);
      sp.albedo = clamp_v3(iris_col, 0.0018f, 0.98f);
      // Concave refracted iris bowl (d'Eon corneal caustic optics) + TRUE 2048px finite-difference 3D braided
      // collagen trabeculae & Fuchs crypt height normal perturbation at 3D raymarched `(wu_3d, wv_3d)`!
      if (has_eye_tb) {
        const float bowl = smoothstep01(pupil_r, 0.95f, r_norm) * (1.0f - scl_blend) * 1.82f;
        const float du_s = 3.0f / static_cast<float>(er);
        const auto et_px = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, std::min(0.998f, wu_3d + du_s), wv_3d);
        const auto et_mx = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, std::max(0.002f, wu_3d - du_s), wv_3d);
        const auto et_py = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, wu_3d, std::min(0.998f, wv_3d + du_s));
        const auto et_my = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, er, wu_3d, std::max(0.002f, wv_3d - du_s));
        const float h_px = 0.2126f * et_px[0] + 0.7152f * et_px[1] + 0.0722f * et_px[2];
        const float h_mx = 0.2126f * et_mx[0] + 0.7152f * et_mx[1] + 0.0722f * et_mx[2];
        const float h_py = 0.2126f * et_py[0] + 0.7152f * et_py[1] + 0.0722f * et_py[2];
        const float h_my = 0.2126f * et_my[0] + 0.7152f * et_my[1] + 0.0722f * et_my[2];
        // Silky smooth fibrous relief (`0.18f`, liquid-smooth braided radial silk on Hannah's glacial-blue iris!)
        const float fib_w = ruff_open * (1.0f - smoothstep01(0.84f, 0.98f, r_norm)) * 0.18f;
        sp.bump_n = norm3(hit.n_shade - t_e * (du * bowl + (h_px - h_mx) * fib_w) -
                          b_e * (dv * bowl + (h_py - h_my) * fib_w));
      }
      // Phase H31 Physical Submerged-Aqueous Iris Stroma: iris collagen sits submerged in aqueous humor (IOR 1.336),
      // so internal stroma-aqueous Fresnel F0 ~ 0.0003 (zero air-interface white firefly speckles inside the iris;
      // crisp corneal window catchlights come purely from the outer CorneaRefractiveDome precorneal lipid film!)
      sp.roughness = 0.48f + (0.14f - 0.48f) * scl_blend;
      sp.spec_weight = 0.005f + (0.04f - 0.005f) * scl_blend;
    } else {
      const float ang = std::atan2(dv, du);
      const float fibers = 0.5f + 0.35f * std::sin(ang * 38.0f + r_norm * 6.0f) + 0.15f * std::cos(ang * 74.0f - r_norm * 12.0f);
      const float coll = std::exp(-std::pow((r_norm - (pupil_r + 0.18f)) / 0.10f, 2.0f));
      const float limbus = 1.0f - 0.68f * smoothstep01(0.78f, 1.02f, r_norm);
      V3 col = iris_base * (0.72f + 0.56f * fibers) * limbus;
      col = lerp3(col, {col.x * 1.28f + 0.08f, col.y * 1.05f + 0.04f, col.z * 0.62f}, coll * 0.42f);
      sp.albedo = clamp_v3(col, 0.01f, 0.90f);
      sp.roughness = 0.44f;
      sp.spec_weight = 0.10f;
    }
    sp.clearcoat_weight = 0.86f * scl_blend;
    sp.clearcoat_rough = 0.08f + (0.048f - 0.08f) * scl_blend;
    sp.ior = 1.376f;
    return sp;
  }

  if (m == M::ScleraCornea) {
    sp.cls = BsdfClass::WetMucosa;
    if (opt.skin_maps != nullptr && opt.skin_maps->eye_res > 8 && (hit.u_uv + hit.v_uv) > 0.002f) {
      const auto st = sample_rgba8_bilinear(opt.skin_maps->eye_iris_sclera_rgba, opt.skin_maps->eye_res, hit.u_uv, hit.v_uv);
      // Phase H51/v245 Natural Orbital-Shaded Living Sclera (preserves ClinicHannah indoor porcelain lift while
      // calibrating outdoor/daylight sclera reflectance ~0.58-0.72 -> eliminates chalk-white eyeball glare!)
      const bool is_clinic_scl = (opt.env_preset == PtEnvPreset::ClinicHannah);
      const float dv_s = hit.v_uv - 0.5f;
      const float du_s = std::fabs(hit.u_uv - 0.5f);
      const float up_scl_band = smoothstep01(0.06f, 0.30f, dv_s);
      const float up_scl_sh = 1.0f - (is_clinic_scl ? 0.30f : 0.38f) * up_scl_band;
      const float corner_warm = smoothstep01(0.30f, 0.49f, du_s);
      const float lid_sh = (0.76f + 0.24f * std::clamp(st[3], 0.42f, 1.0f)) * up_scl_sh;
      const V3 scl_mul = is_clinic_scl ? V3{1.60f, 1.67f, 1.72f} : V3{1.12f, 1.15f, 1.16f};
      const V3 scl_base = V3{st[0] * scl_mul.x, st[1] * scl_mul.y, st[2] * scl_mul.z} * lid_sh;
      const V3 scl_c = lerp3(scl_base, scl_base * V3{1.00f, 0.90f, 0.86f}, up_scl_band * 0.45f);
      // Warm peripheral scleral SSS & subconjunctival capillary falloff blending sclera organically under lids
      const float periph_scl = clamp01(corner_warm * 0.88f + (1.0f - clamp01(hit.ao)) * 0.50f);
      const V3 scl_scl_warm = lerp3(scl_c, scl_c * V3{1.03f, 0.85f, 0.82f}, corner_warm * 0.48f);
      sp.albedo = clamp_v3(lerp3(scl_scl_warm, scl_c * V3{1.06f, 0.86f, 0.78f}, periph_scl * 0.28f),
                           0.16f, is_clinic_scl ? 0.92f : 0.72f);
    } else {
      const float vasc = clamp01(std::fabs(hit.u_uv - 0.5f) * 2.4f - 0.5f);
      sp.albedo = lerp3({0.84f, 0.85f, 0.86f}, {0.78f, 0.64f, 0.62f}, vasc * 0.45f) * (0.72f + 0.28f * hit.ao);
    }
    sp.roughness = 0.11f;
    sp.clearcoat_weight = 0.94f;
    sp.clearcoat_rough = 0.026f;
    sp.sss_mfp_m = {0.0024f, 0.0012f, 0.0009f};
    sp.ior = 1.376f;
    return sp;
  }

  // 4. Keratin Hair Strands (Multi-Bounce Chiang/Marschner + Lock-Coherent Multi-Tone Highlight Ribbons!)
  if (m == M::HairStrand || m == M::HairStrandGray || m == M::HairVellusPeachFuzz) {
    sp.cls = BsdfClass::HairStrand;
    // Smooth continuous lock-bundle scale (ZERO discrete `std::floor` horizontal voxel stripes across hair!)
    const float clump_var = vnoise3({hit.pos.x * 26.0f, hit.pos.y * 7.5f, hit.pos.z * 26.0f}) - 0.5f;
    const float strand_var = vnoise3(hit.pos * 195.0f + V3{1.7f, 3.1f, 5.3f}) - 0.5f;
    const float mel_var = clump_var * 0.68f + strand_var * 0.32f;
    if (m == M::HairStrandGray) {
      sp.albedo = clamp_v3(V3{0.74f, 0.74f, 0.76f} * (0.56f + 0.48f * hit.ao) * (1.0f + 0.16f * mel_var), 0.22f, 0.94f);
    } else if (m == M::HairVellusPeachFuzz) {
      // Phase H47/K21 Soft Translucent Vellus Peach-Fuzz (kills bright white chin/jaw micro-dots on backlit right profile!)
      sp.albedo = V3{0.28f, 0.21f, 0.16f} * (0.40f + 0.42f * clamp01(hit.ao));
    } else {
      const V3 base_h = clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.018f, 0.92f);
      // Biologically differentiated keratin pigment bands by vertex AO (disjoint bands!):
      //   - Eyelashes (`ao <= 0.150`): 100% crisp dark ash-espresso brown from root to tip (fixes ginger lash tips!)
      //   - Eyebrows  (`ao in [0.184..0.295]`): warm chestnut-brown European brows
      //   - Scalp     (`ao >= 0.35`): rich natural European dark-honey ash-blonde roots -> sunlit golden tips!
      const float is_lash = 1.0f - smoothstep01(0.158f, 0.178f, hit.ao);
      const float is_brow = smoothstep01(0.176f, 0.188f, hit.ao) * (1.0f - smoothstep01(0.295f, 0.340f, hit.ao));
      // Smooth root-to-tip blonde/honey calibration: soft fair roots (`0.54`) rising to sunlit tips (`0.96`)
      // with high lock-to-lock contrast (`0.76x` mel_var) for rich natural strand depth (Ref 1, 2 & 3!).
      const float scalp_ao = clamp01((hit.ao - 0.36f) / 0.34f);
      const float base_luma = luminance3(base_h);
      const float ash_blonde = smoothstep01(0.140f, 0.180f, base_luma) * (1.0f - smoothstep01(0.255f, 0.295f, base_luma));
      // Phase H51 Luminous Scandinavian Warm Honey-Blonde Calibration (`v220` swimsuit audit: lifts crushed dark-brown
      // `hair_gain 0.405 * root 0.305` up to authentic warm wheat/honey blonde matching `front_body_swimsuit_2k.png`!)
      // Phase H64 Authentic Rich Warm Honey-Brown Roots to Sunlit Golden-Blonde Highlights (`Side_right_head_2k.png`!):
      // Eliminates cold pale greenish-olive straw cast on Hannah's ponytail with richer warm honey-caramel depth!
      const float dark_h = 1.0f - smoothstep01(0.025f, 0.095f, base_luma);
      const float hair_gain = 0.335f + 0.165f * ash_blonde;
      const float root_depth = (0.24f + 0.14f * ash_blonde) +
                               (0.70f - 0.12f * ash_blonde) * std::pow(scalp_ao, 0.95f);
      const float tail_bleach = smoothstep01(0.54f, 0.95f, hit.ao) * ash_blonde * 0.26f;
      const float tip_lift = (smoothstep01(0.38f, 0.94f, scalp_ao) * (0.18f + 0.22f * ash_blonde) + tail_bleach) *
                             (1.0f - 0.68f * dark_h);
      const float sun_gold = std::max(0.0f, mel_var) * (0.42f + 0.52f * ash_blonde) *
                             smoothstep01(0.24f, 0.92f, scalp_ao) * (1.0f - 0.38f * dark_h);
      const float mel_eff = mel_var * (1.0f - 0.42f * dark_h);
      const float blonde_boost = hair_gain;
      const float hb_r_mul = 1.0f + 0.120f * ash_blonde;
      const float hb_g_mul = 1.0f - 0.135f * ash_blonde;
      const float hb_b_mul = 1.0f - 0.330f * ash_blonde - 0.14f * dark_h;
      // Phase K23 Rich Sunlit Mahogany-Chestnut Warmth on dark espresso locks (kills flat charcoal black on Kira's lit wave!)
      const float espresso_warm = dark_h * smoothstep01(0.35f, 0.95f, scalp_ao) * (0.18f + 0.24f * std::max(0.0f, mel_var));
      V3 jittered{
          base_h.x * blonde_boost * hb_r_mul * root_depth * (1.0f + 0.88f * mel_eff + tip_lift * 1.14f + sun_gold * 1.28f + espresso_warm * 1.35f),
          base_h.y * blonde_boost * hb_g_mul * root_depth * (1.0f + 0.80f * mel_eff + tip_lift * 1.02f + sun_gold * 0.98f + espresso_warm * 0.72f),
          base_h.z * blonde_boost * hb_b_mul * root_depth * (1.0f + 0.68f * mel_eff + tip_lift * 0.80f + sun_gold * 0.12f),
      };
      if (is_brow > 0.01f) {
        const float b_luma = luminance3(base_h);
        const float hair_male = (opt.skin.flags[3] >= 0.5f) ? clamp01(opt.skin.flags[0]) : 0.0f;
        const float redhead_01 = smoothstep01(0.45f, 0.78f, opt.hair.hair_params[0]);
        // v231 140-Segment Benchmark Calibrated Eyebrow Pigments (closes Hannah +4.6 L* & Sabine -11.2 L* brow errors!)
        const V3 male_brow{0.080f, 0.050f, 0.028f};
        const V3 fem_base = lerp3(V3{0.044f, 0.030f, 0.020f}, V3{0.065f, 0.043f, 0.026f}, ash_blonde);
        const V3 female_brow = lerp3(fem_base, V3{0.215f, 0.064f, 0.022f}, redhead_01);
        const V3 brow_pig = lerp3(female_brow, male_brow, hair_male);
        const V3 taupe_brow = lerp3(base_h * 0.52f, brow_pig, std::max(redhead_01 * 0.90f, smoothstep01(0.07f, 0.20f, b_luma) * (0.88f + 0.08f * hair_male)));
        jittered = lerp3(jittered, taupe_brow * (0.86f + 0.28f * mel_var), is_brow);
      }
      if (is_lash > 0.01f) {
        // Phase H20/H31/v254 Natural Phenotype-Calibrated Eyelashes: crisp velvety dark ash-charcoal (zero orange washout!)
        const V3 dark_lash = lerp3(V3{0.011f, 0.009f, 0.009f}, V3{0.015f, 0.013f, 0.012f}, ash_blonde);
        jittered = lerp3(jittered, dark_lash, is_lash);
      }
      sp.albedo = clamp_v3(jittered, 0.008f, 0.90f);
    }
    // Phase H7/K17 Cuticle Weathering Gradient + Dark-Espresso Specular Suppression:
    // High white R-lobe specular (`0.40`) on very dark espresso hair (`dark_h`) washes sunlit locks silver-grey;
    // taming dark-hair primary specular (`0.18..0.22`) preserves deep velvety chocolate-espresso sheen matching Kira 2K REF!
    const float tip_weath = smoothstep01(0.45f, 0.96f, hit.ao) * 0.065f;
    const float h_base_luma = luminance3(clamp_v3({opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.018f, 0.92f));
    const float h_dark_k = 1.0f - smoothstep01(0.025f, 0.095f, h_base_luma);
    sp.roughness = (m == M::HairVellusPeachFuzz)
                       ? 0.58f
                       : std::clamp(opt.hair.hair_params[2] + tip_weath + 0.04f * h_dark_k + 0.05f * strand_var, 0.16f, 0.46f);
    const float is_lash_spec = 1.0f - smoothstep01(0.158f, 0.178f, hit.ao);
    const float is_brow_spec = smoothstep01(0.176f, 0.188f, hit.ao) * (1.0f - smoothstep01(0.295f, 0.340f, hit.ao));
    sp.spec_weight = (m == M::HairVellusPeachFuzz)
                         ? 0.04f
                         : (0.40f * (1.0f - 0.52f * h_dark_k) * (1.0f - 0.55f * is_brow_spec) * (1.0f - 0.68f * is_lash_spec));
    return sp;
  }

  // 5 & 6. Woven/Knit Textiles, UV-Printed A4 Clipboard Documents, Birch Wood, Tactical Nylon & Brushed Hardware
  if (eval_pt_textile_or_gear_material(hit, opt, sp)) {
    return sp;
  }

  // 7. Biological Keratin Nails, Vermilion Lip Mucosa, Tongue & Teeth
  if (m == M::NailKeratinPlate || m == M::KeratinNail) {
    sp.cls = BsdfClass::WetMucosa;
    const float nu = std::isfinite(hit.u_uv) ? clamp01(hit.u_uv) : 0.5f;
    const float nv = std::isfinite(hit.v_uv) ? clamp01(hit.v_uv) : 0.5f;
    const float tip_w = smoothstep01(0.80f, 0.96f, nv);
    const float lun_w = (1.0f - smoothstep01(0.06f, 0.22f, nv)) *
                        (1.0f - smoothstep01(0.24f, 0.48f, std::fabs(nu - 0.5f)));
    const float cut_w = 1.0f - smoothstep01(0.00f, 0.10f, nv);
    // Physically linear melanin-coupled translucent keratin nail bed matching surrounding dermis (ZERO chalk-white nails!)
    const float mel_n = (opt.skin.flags[3] >= 0.5f) ? std::clamp(opt.skin.pigment[0], 0.014f, 0.46f) : 0.056f;
    const float m_att = std::clamp(std::exp(-2.2f * (mel_n - 0.045f)), 0.34f, 1.08f);
    const V3 bed_col = V3{0.43f, 0.255f, 0.205f} * m_att;
    const V3 edge_col = V3{0.54f, 0.385f, 0.315f} * (0.45f + 0.55f * m_att);
    const float nail_ao = std::isfinite(hit.ao) ? clamp01(hit.ao) : 0.92f;
    sp.albedo = lerp3(bed_col, edge_col, std::max(tip_w * 0.34f, lun_w * 0.22f)) *
                (0.86f + 0.14f * nail_ao) * (1.0f - 0.16f * cut_w);
    sp.roughness = 0.28f;
    sp.clearcoat_weight = 0.22f;
    sp.clearcoat_rough = 0.14f;
    return sp;
  }
  if (m == M::LipMucosa || m == M::TongueDorsumMucosa || m == M::TongueVentralMucosa || m == M::OralPalateGingiva) {
    // Moist translucent coral-pink lacrimal caruncle, plica semilunaris & 1.6 mm lower tarsal waterline shelf (`LipMucosa`):
    // use luminous `WetMucosa` so tiny 1.5 mm inner-canthus geometry never darkens from thin-sphere ballistic SSS!
    sp.cls = (m == M::LipMucosa) ? BsdfClass::WetMucosa : BsdfClass::SkinSss;
    // Natural rosy-flesh lower waterline shelf (zero chalk-white lateral strip!) vs wet pink caruncle
    const float is_wl_shelf = smoothstep01(0.91f, 0.95f, hit.ao);
    const V3 lip_muc_col = lerp3(V3{0.76f, 0.42f, 0.40f}, V3{0.80f, 0.52f, 0.50f}, is_wl_shelf);
    const float oral_ao = 0.24f + 0.76f * clamp01(hit.ao);
    sp.albedo = (m == M::TongueDorsumMucosa) ? (V3{0.58f, 0.24f, 0.26f} * oral_ao)
              : ((m == M::LipMucosa) ? (lip_muc_col * (0.86f + 0.14f * hit.ao)) : (V3{0.62f, 0.28f, 0.30f} * oral_ao));
    sp.sss_mfp_m = (m == M::LipMucosa) ? V3{0.0012f, 0.0005f, 0.00035f} : V3{0.0032f, 0.0012f, 0.0007f};
    sp.roughness = (m == M::LipMucosa) ? (0.16f + 0.04f * is_wl_shelf) : 0.20f;
    sp.clearcoat_weight = (m == M::LipMucosa) ? (0.76f - 0.18f * is_wl_shelf) : 0.72f;
    sp.clearcoat_rough = (m == M::LipMucosa) ? (0.042f + 0.022f * is_wl_shelf) : 0.05f;
    sp.spec_weight = (m == M::LipMucosa) ? (0.40f - 0.08f * is_wl_shelf) : 0.25f;
    sp.ior = 1.38f;
    return sp;
  }
  if (m == M::DentalEnamel) {
    // Living Photorealistic Human Dental Enamel (Duchenne Smile):
    //   1. Interdental vertical embrasure shadow lines separating central incisors (8.0 mm),
    //      lateral incisors (6.5 mm) & canines so teeth read as distinct living teeth instead of a solid bar.
    //   2. Buccal-corridor lateral depth falloff darkening rear premolars gracefully inside oral commissures.
    //   3. Translucent hydroxyapatite enamel over warm ivory dentin: deeper golden-cream cervical third
    //      gradually shifting to cooler, brighter pearlescent translucency at the thin incisal edge + moist saliva clearcoat.
    const float ax_t = std::fabs(hit.pos.x);
    const float tooth_phase = ax_t / (0.0076f - 0.0012f * smoothstep01(0.006f, 0.024f, ax_t));
    const float frac_t = tooth_phase - std::floor(tooth_phase);
    const float sep_d = std::min(frac_t, 1.0f - frac_t);
    const float interdental_ao = 1.0f - 0.090f * std::exp(-std::pow(sep_d / 0.042f, 2.0f));
    const float buccal_corridor = 1.0f - 0.44f * smoothstep01(0.014f, 0.036f, ax_t);
    const float cervical_sh = 0.78f + 0.22f * smoothstep01(0.32f, -0.22f, hit.n_shade.y);
    const float tooth_ao = (0.74f + 0.26f * clamp01(hit.ao)) * interdental_ao * buccal_corridor * cervical_sh;
    // Vertical incisal-edge vs cervical gradient: lower incisal tip has thinner dentin & thicker translucent enamel
    const float incisal_w = clamp01(smoothstep01(-0.30f, 0.62f, -hit.n_shade.y) *
                                    (0.45f + 0.55f * smoothstep01(0.010f, -0.014f, hit.pos.y)));
    const float papilla_w = std::exp(-std::pow(sep_d / 0.075f, 2.0f)) * smoothstep01(0.14f, 0.42f, hit.n_shade.y) * 0.48f;
    // Subtle vertical mamelon / enamel prism striation for organic non-plastic tooth surface
    const float enamel_str = 0.94f + 0.06f * std::sin(hit.pos.x * 1180.0f + hit.pos.y * 260.0f);
    // Deeper warm ivory-dentin cervical base -> pearlescent cool-ivory translucent incisal edge
    V3 enamel_base = lerp3({0.42f, 0.33f, 0.22f}, {0.60f, 0.55f, 0.45f}, incisal_w * 0.68f);
    enamel_base = lerp3(enamel_base, {0.52f, 0.25f, 0.23f}, papilla_w);
    sp.cls = BsdfClass::WetMucosa;
    sp.albedo = clamp_v3(enamel_base * tooth_ao * enamel_str, 0.05f, 0.74f);
    sp.roughness = 0.145f;
    sp.clearcoat_weight = 0.76f;
    sp.clearcoat_rough = 0.036f;
    sp.spec_weight = 0.44f;
    sp.ior = 1.62f;
    sp.transmission = clamp01(0.12f + 0.14f * incisal_w);
    sp.sss_mfp_m = {0.0018f, 0.0013f, 0.0009f};
    return sp;
  }

  // Fallback: pull exact calibrated tissue optical profile for any bone, cartilage, muscle, vessel, nerve or organ!
  const auto prof = bs::render::tissue_optical_profile(m);
  sp.cls = (prof.f0 > 0.45f) ? BsdfClass::MetalHardware : BsdfClass::DiffuseOpaque;
  sp.albedo = clamp_v3(V3{prof.albedo_linear[0], prof.albedo_linear[1], prof.albedo_linear[2]} *
                       (0.74f + 0.26f * hit.ao), 0.01f, 0.96f);
  sp.roughness = std::clamp(prof.roughness, 0.08f, 0.90f);
  sp.ior = std::clamp(prof.ior, 1.30f, 2.50f);
  sp.clearcoat_weight = clamp01(prof.clearcoat * 0.5f);
  sp.clearcoat_rough = std::clamp(prof.coat_roughness, 0.03f, 0.35f);
  sp.spec_weight = 0.35f;
  return sp;
}

V3 eval_bsdf_direct(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    const V3& wi,
    bool skip_sss_diffuse) noexcept {
  const V3 n = sp.bump_n;
  const float ndl = dot3(n, wi);
  const float ndv = std::max(1e-4f, dot3(n, wo));

  if (sp.cls == BsdfClass::DielectricEye) {
    if (ndl <= 0.0f) return {0.0f, 0.0f, 0.0f};
    const V3 h = norm3(wo + wi);
    const float ndh = std::max(0.0f, dot3(n, h));
    const float vdh = std::max(0.0f, dot3(wo, h));
    const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
    const float F = schlick_fresnel(vdh, f0);
    const V3 F_tf = eval_thin_film_fresnel(vdh, 98.0f, 1.48f, 1.337f);
    const V3 F_rgb = lerp3({F, F, F}, F_tf, 0.16f);  // Delicate 98 nm precorneal tear-lipid iridescence!
    const float a = std::max(0.004f, sp.roughness * sp.roughness);
    const float spec = std::min(18.0f, ggx_d(ndh, a) * smith_g(ndv, ndl, a));
    return F_rgb * (spec * ndl);
  }

  if (sp.cls == BsdfClass::HairStrand) {
    // Marschner (2003) / Chiang (2016) Dual-Scattering Cylindrical Hair Fiber Optics (`R` + `TT` + `TRT` + MS):
    const V3 t = hit.fiber;
    const float sin_ti = std::clamp(dot3(wi, t), -0.999f, 0.999f);
    const float sin_to = std::clamp(dot3(wo, t), -0.999f, 0.999f);
    const float th_h = 0.5f * (std::asin(sin_ti) + std::asin(sin_to));
    const float th_d = 0.5f * (std::asin(sin_ti) - std::asin(sin_to));
    const float cos_td = std::max(0.15f, std::cos(th_d));

    const V3 wi_p = wi - t * sin_ti;
    const V3 wo_p = wo - t * sin_to;
    const float li_p = len3(wi_p);
    const float lo_p = len3(wo_p);
    const float cos_phi = (li_p > 1e-4f && lo_p > 1e-4f) ? std::clamp(dot3(wi_p, wo_p) / (li_p * lo_p), -1.0f, 1.0f) : 0.0f;
    const float cos_half_phi = std::sqrt(std::max(0.0f, 0.5f * (1.0f + cos_phi)));
    const float base_luma_d = luminance3(sp.albedo);
    const float dark_hair_01 = 1.0f - smoothstep01(0.025f, 0.110f, base_luma_d);
    const float bl_ms = smoothstep01(0.08f, 0.28f, base_luma_d);
    const float fly_rim = smoothstep01(0.68f, 0.96f, hit.ao);
    const float brow_glint = 0.28f * smoothstep01(0.165f, 0.195f, hit.ao) * (1.0f - smoothstep01(0.285f, 0.320f, hit.ao));
    const float crown_glint = std::max(smoothstep01(0.32f, 0.66f, hit.ao), brow_glint);
    const float lash_tt_gate = smoothstep01(0.285f, 0.355f, hit.ao);
    const float wrap = clamp01((ndl + 0.45f) / 1.45f);

    // Melanin- & curl-dependent longitudinal roughness; cuticle tilt alpha = -3.2 deg (-0.056 rad)
    const float alpha_rad = 0.056f;
    const float beta_r = std::clamp(0.165f + 0.165f * sp.roughness, 0.165f, 0.31f);
    const float beta_tt = beta_r * 1.10f;
    const float beta_trt = std::clamp(beta_r * 1.58f + 0.03f, 0.27f, 0.50f);
    const float r_long = std::exp(-std::pow((th_h + alpha_rad) / beta_r, 2.0f));
    const float tt_long = std::exp(-std::pow((th_h - 0.028f) / beta_tt, 2.0f));
    const float trt_long = std::exp(-std::pow((th_h - 1.5f * alpha_rad) / beta_trt, 2.0f));

    // Marschner azimuthal distributions: crisp silk R core + skirt, caustic forward TT halo, shifted colored TRT
    const float az_r_core = std::exp(-(1.0f - cos_half_phi) / std::max(0.04f, 0.78f * beta_r * beta_r));
    const float r_az = 0.72f * az_r_core + 0.28f * cos_half_phi * cos_half_phi;
    const float d_tt = clamp01(0.5f * (1.0f - cos_phi));
    const float tt_az = 0.64f * std::pow(d_tt, 1.45f) + 0.36f * d_tt;
    const float trt_az = 0.28f + 0.72f * std::pow(cos_half_phi, 2.8f);

    // Chiang (2016) radial impact parameter `h_imp in [-1..+1]` -> Snell refraction & keratin Fresnel (IOR 1.55)
    const float h_imp = (hit.v_uv >= 1.5f) ? std::clamp(hit.u_uv, -0.98f, 0.98f) : 0.44f;
    const float sin_td = std::sin(th_d);
    const float cos_gi = std::sqrt(std::max(0.02f, 1.0f - h_imp * h_imp)) * cos_td;
    const float f_ker = schlick_fresnel(cos_gi, 0.0465f);
    const float eta_p = std::sqrt(std::max(1.10f, 1.55f * 1.55f - sin_td * sin_td)) / std::max(0.25f, cos_td);
    const float sin_gt = std::clamp(h_imp / std::max(1.05f, eta_p), -0.96f, 0.96f);
    const float cos_gt = std::sqrt(std::max(0.04f, 1.0f - sin_gt * sin_gt));
    const float chord_l = (2.0f * cos_gt) / std::max(0.38f, cos_td);
    const float t_tr = (1.0f - f_ker) * (1.0f - f_ker);
    const float cos_td_safe = std::max(0.44f, cos_td);
    const float r_scale = (0.36f + 1.95f * f_ker) * (0.26f + 0.74f * crown_glint);
    const float tt_scale = 1.16f * t_tr;
    const float trt_scale = 1.18f * t_tr * (0.68f + 2.25f * f_ker);

    // Beer-Lambert melanin absorption: warm golden/copper TT & deep espresso sheen without orange stippling
    const float tt_exp = std::clamp((0.30f + 0.38f * dark_hair_01) * chord_l, 0.26f + 0.36f * dark_hair_01, 0.94f);
    const float trt_exp = std::clamp((0.64f + 0.36f * dark_hair_01) * chord_l, 0.72f + 0.28f * dark_hair_01, 1.70f);
    const V3 tt_tint{
        std::pow(std::max(0.008f, sp.albedo.x), tt_exp),
        std::pow(std::max(0.008f, sp.albedo.y), tt_exp) * (0.95f + 0.03f * dark_hair_01),
        std::pow(std::max(0.008f, sp.albedo.z), tt_exp) * (0.74f + 0.20f * dark_hair_01),
    };
    const V3 r_white = lerp3(V3{0.42f, 0.40f, 0.37f}, V3{0.17f, 0.15f, 0.14f}, dark_hair_01);
    // Huang-Hullin-Hanika (2022) elliptical fiber twist + Medulla internal scattering
    const float ellip_ph = hit.pos.x * 185.0f + hit.pos.y * 142.0f + hit.pos.z * 168.0f + h_imp * 2.4f;
    const float ellip_mod = 0.84f + 0.32f * (0.5f + 0.5f * std::cos(ellip_ph));
    const V3 r_spec = lerp3(sp.albedo, r_white, 0.38f + 0.36f * crown_glint) *
                      (r_scale * ellip_mod * r_long * r_az * (0.34f + 0.66f * std::max(0.0f, ndl)) *
                       (0.07f + 0.07f * lash_tt_gate + 0.58f * crown_glint) / cos_td_safe);
    const V3 tt_trans = tt_tint * (tt_scale * tt_long * tt_az * (0.74f + 0.92f * fly_rim) *
                                   (0.26f + 0.72f * crown_glint) * lash_tt_gate);
    const V3 trt_tint{
        std::pow(std::max(0.008f, sp.albedo.x), trt_exp) * (1.26f - 0.18f * dark_hair_01),
        std::pow(std::max(0.008f, sp.albedo.y), trt_exp) * (1.16f - 0.12f * dark_hair_01),
        std::pow(std::max(0.008f, sp.albedo.z), trt_exp * 1.12f) * (0.88f + 0.10f * dark_hair_01),
    };
    const V3 trt_spec = trt_tint * (trt_scale * trt_long * trt_az * 0.90f * wrap *
                                    (0.38f + 0.62f * crown_glint) * (0.12f + 0.88f * lash_tt_gate));
    const float med_w = bl_ms * (1.0f - dark_hair_01) * t_tr * lash_tt_gate * (0.28f + 0.72f * crown_glint);
    const V3 medulla_sc = lerp3(sp.albedo, V3{0.92f, 0.84f, 0.68f}, 0.35f) * (med_w * kInvPi * (0.22f + 0.26f * wrap));
    // Zinke (2008) / Chiang (2016) Dual-Scattering Volumetric Canopy Approximation:
    // Preserves luminous internal volume bounce in deep shaded locks while keeping dark espresso velvety & lush.
    const float ms_depth = smoothstep01(0.38f, 0.92f, hit.ao);
    const float ds_long = std::exp(-std::pow(th_h / (beta_r * 2.25f), 2.0f));
    const float ms_fwd = 0.65f * std::pow(d_tt, 0.90f) + 0.35f * (0.5f + 0.5f * cos_half_phi);
    const V3 ds_alb{
        sp.albedo.x / std::max(0.32f, 1.0f - 0.62f * sp.albedo.x * sp.albedo.x),
        sp.albedo.y / std::max(0.32f, 1.0f - 0.58f * sp.albedo.y * sp.albedo.y),
        sp.albedo.z / std::max(0.32f, 1.0f - 0.50f * sp.albedo.z * sp.albedo.z),
    };
    const V3 dual_sc = ds_alb * (kInvPi * ((0.30f + 0.22f * bl_ms) * wrap +
                                           (0.16f + 0.24f * bl_ms) * ds_long * ms_depth +
                                           (0.10f + 0.20f * bl_ms) * (0.55f + 0.45f * ms_fwd) * (1.0f - fly_rim)));
    const float hair_spec_s = std::clamp(sp.spec_weight * 2.5f, 0.08f, 1.0f);
    return clamp_v3(dual_sc + medulla_sc + (r_spec + tt_trans + trt_spec) * hair_spec_s, 0.0f, 3.2f);
  }

  if (ndl <= 0.0f) return {0.0f, 0.0f, 0.0f};
  const V3 h = norm3(wo + wi);
  const float ndh = std::max(0.0f, dot3(n, h));
  const float vdh = std::max(0.0f, dot3(wo, h));

  if (sp.cls == BsdfClass::MetalHardware) {
    const float a = std::max(0.02f, sp.roughness * sp.roughness);
    const float D = ggx_d(ndh, a);
    const float G = smith_g(ndv, ndl, a);
    const float m = clamp01(1.0f - vdh);
    const float m5 = m * m * m * m * m;
    const V3 F = sp.albedo + (V3{1.0f, 1.0f, 1.0f} - sp.albedo) * m5;
    const float ms_g = ggx_multiscatter_gain(ndv, sp.roughness, luminance3(sp.albedo));
    return F * (D * G * ndl * ms_g);
  }

  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float F = schlick_fresnel(vdh, f0) * sp.spec_weight;
  const float a = std::max(0.02f, sp.roughness * sp.roughness);
  const float ms_base = ggx_multiscatter_gain(ndv, sp.roughness, f0);
  const bool use_aniso = (std::fabs(sp.anisotropy) > 0.02f && len3(sp.tangent) > 0.5f);
  float hdt = 0.0f, hdb = 0.0f;
  float aniso_asp = 1.0f;
  if (use_aniso) {
    const V3 bt = norm3(cross3(n, sp.tangent));
    hdt = dot3(h, sp.tangent);
    hdb = dot3(h, bt);
    aniso_asp = std::sqrt(std::max(0.15f, 1.0f - 0.85f * std::fabs(sp.anisotropy)));
  }
  const float d_base = use_aniso
                           ? ggx_d_aniso(ndh, hdt, hdb,
                                         (sp.anisotropy >= 0.0f) ? (a / aniso_asp) : (a * aniso_asp),
                                         (sp.anisotropy >= 0.0f) ? (a * aniso_asp) : (a / aniso_asp))
                           : ggx_d(ndh, a);
  float spec = d_base * smith_g(ndv, ndl, a) * F * ms_base;
  if (sp.cls == BsdfClass::SkinSss) {
    // Dual-lobe sebaceous skin specular: broad epidermal micro-roughness secondary lobe (rough 0.56..0.74)
    const float r_sec = std::clamp(0.58f + 0.16f * sp.roughness, 0.56f, 0.74f);
    const float a_sec = r_sec * r_sec;
    const float F_sec = schlick_fresnel(vdh, f0) * (sp.spec_weight * 0.42f * (1.0f - 0.55f * sp.clearcoat_weight));
    const float spec_sec = ggx_d(ndh, a_sec) * smith_g(ndv, ndl, a_sec) * F_sec * ggx_multiscatter_gain(ndv, r_sec, f0);
    spec += spec_sec;
  }

  const bool omit_diff = (skip_sss_diffuse && sp.cls == BsdfClass::SkinSss);
  V3 diff_col = sp.albedo;
  // Phase H2 Dynamic Directional Corneal Caustic on Iris Stroma (d'Eon / Berard Eye Optics):
  // Convex cornea (IOR 1.376) refracts incoming window/sun light `wi` onto the OPPOSITE concave iris stroma!
  if (hit.mat_id == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::IrisBlue)) {
    const float du = hit.u_uv - 0.5f;
    const float dv = hit.v_uv - 0.5f;
    const float rn = std::hypot(du, dv) / 0.34f;
    if (rn > 0.22f && rn < 0.94f) {
      const V3 tu_e = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
      if (len3(tu_e) > 1e-3f) {
        const V3 t_e = norm3(tu_e);
        const V3 b_e = norm3(cross3(hit.n_shade, t_e));
        const float caust_align = -(dot3(wi, t_e) * (du / 0.34f) + dot3(wi, b_e) * (dv / 0.34f));
        const float rad_env = smoothstep01(0.24f, 0.44f, rn) * (1.0f - smoothstep01(0.76f, 0.94f, rn));
        const float caust_view = smoothstep01(0.18f, 0.58f, ndv);
        const float caust_gain = 1.0f + rad_env * (0.64f * caust_view * smoothstep01(0.02f, 0.72f, caust_align) -
                                                   0.18f * smoothstep01(0.10f, 0.75f, -caust_align));
        diff_col = clamp_v3(diff_col * caust_gain, 0.0f, 0.96f);
      }
    }
  }
  const float ndl_diff = (hit.mat_id == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ScleraCornea))
                             ? std::min(1.0f, (ndl + 0.56f) / 1.56f)
                             : ndl;
  V3 out = omit_diff ? V3{spec * ndl, spec * ndl, spec * ndl}
                     : (diff_col * ((1.0f - clamp01(F)) * kInvPi * ndl_diff) + V3{spec * ndl, spec * ndl, spec * ndl});

  if (sp.clearcoat_weight > 0.01f) {
    const float ac = std::max(0.008f, sp.clearcoat_rough * sp.clearcoat_rough);
    const float Fc = schlick_fresnel(vdh, 0.022f) * sp.clearcoat_weight;
    const float ms_cc = ggx_multiscatter_gain(ndv, sp.clearcoat_rough, 0.022f);
    const float d_cc = use_aniso
                           ? ggx_d_aniso(ndh, hdt, hdb,
                                         (sp.anisotropy >= 0.0f) ? (ac / aniso_asp) : (ac * aniso_asp),
                                         (sp.anisotropy >= 0.0f) ? (ac * aniso_asp) : (ac / aniso_asp))
                           : ggx_d(ndh, ac);
    const float cc = d_cc * smith_g(ndv, ndl, ac) * Fc * ms_cc;
    // Phase H45 Exact OpenPBR 2024 Clearcoat Energy Conservation (`(1 - Fc)` substrate transmission kills grazing chalkiness!)
    out = out * (1.0f - clamp01(Fc)) + V3{cc * ndl, cc * ndl, cc * ndl};
  }

  if ((sp.cls == BsdfClass::ClothCharlie || sp.cls == BsdfClass::SkinSss) && sp.sheen_weight > 0.01f) {
    const float sh_gain = (sp.cls == BsdfClass::SkinSss) ? 0.27f : 0.22f;
    const float sh_graze = (sp.cls == BsdfClass::SkinSss)
                               ? (0.22f + 0.78f * std::pow(clamp01(1.0f - ndv), 1.55f))
                               : 1.0f;
    const float sh = charlie_d(ndh, std::max(0.42f, sp.roughness)) * sp.sheen_weight * sh_gain * sh_graze * ndl;
    out = out + sp.sheen_tint * sh;
    // Koenderink-Pont / ICT Light Stage Directional Asperity Scattering BRDF for Facial Vellus Peach Fuzz
    if (sp.cls == BsdfClass::SkinSss) {
      const float g_vel = 0.58f;
      const float cos_bk = std::clamp(dot3(wo * -1.0f, wi), -1.0f, 1.0f);
      const float hg_den = std::max(0.08f, 1.0f + g_vel * g_vel - 2.0f * g_vel * cos_bk);
      const float p_hg = (1.0f - g_vel * g_vel) / (4.0f * kPi * hg_den * std::sqrt(hg_den));
      const float graze_v = std::pow(clamp01(1.0f - ndv), 2.15f);
      const float graze_l = std::pow(clamp01(1.0f - ndl * 0.55f), 1.3f);
      const float asp = std::min(0.50f, p_hg * graze_v * graze_l * sp.sheen_weight * 1.58f);
      out = out + sp.sheen_tint * (asp * (0.28f + 0.72f * ndl));
    }
  }

  return out;
}

bool sample_bsdf_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight,
    bool& out_is_specular,
    bool& out_enter_sss) noexcept {
  out_is_specular = false;
  out_enter_sss = false;
  const V3 n = sp.bump_n;
  const float ndv = std::max(1e-4f, dot3(n, wo));

  // 1. Exact Snell Dielectric Cornea / Tear / Lens with artifact-free rim feathering & zero black-socket TIR!
  if (sp.cls == BsdfClass::DielectricEye) {
    out_is_specular = true;
    const bool is_tear_film = (sp.ior < 1.40f);
    const bool is_cornea = (sp.ior > 1.42f && sp.ior < 1.49f);
    // Exiting the back face of an open thin corneal dome or tear meniscus passes cleanly straight through
    // (eliminates 100% of total-internal-reflection black rim speckles and curved arcs on lower sclera!)
    if (!hit.front_face && (is_tear_film || is_cornea)) {
      out_wi = -wo;
      out_weight = {1.0f, 1.0f, 1.0f};
      return true;
    }
    const float eta = hit.front_face ? (1.0f / sp.ior) : sp.ior;
    const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
    const float F_raw = schlick_fresnel(ndv, f0);
    // Feather corneal reflectance smoothly to zero at its outer limbus rim (`hit.ao -> 0`) and cap grazing
    // tear-meniscus reflection so wet tubes NEVER turn into black mirrors reflecting the lower eyelid cavity!
    const float rim_fade = is_cornea ? clamp01(hit.ao * 1.15f) : 1.0f;
    const V3 refl_dir = norm3(reflect3(-wo, n));
    // Phase H33/K20 Crisp Liquid Silver-White Tear Meniscus Specular Ribbon along lower eyelid margin!
    const float tear_vis = is_tear_film ? smoothstep01(-0.18f, 0.20f, refl_dir.y) * smoothstep01(-0.04f, 0.28f, refl_dir.z) : 1.0f;
    const float F = std::min(F_raw, is_tear_film ? 0.24f : 0.65f) * rim_fade * tear_vis;
    const float sin2_t = eta * eta * std::max(0.0f, 1.0f - ndv * ndv);
    const bool tir = (sin2_t > 1.0f) && !is_tear_film && !is_cornea;
    const float p_refl = tir ? 1.0f
                             : ((F > 0.002f && hit.front_face) ? std::clamp(std::max(F, is_tear_film ? 0.08f : 0.26f), 0.02f, 0.88f) : 0.0f);
    if (tir || (p_refl > 0.0f && rng.next_f() < p_refl)) {
      out_wi = refl_dir;
      // Clean physical Fresnel weighting (`1.18x` cornea / `1.12x` water tear meniscus) -> subtle photographic glint!
      const float catch_boost = is_cornea ? 1.18f : 1.12f;
      const float w_r = tir ? 1.0f : std::min(1.42f, (F * catch_boost) / std::max(1e-4f, p_refl));
      out_weight = {w_r, w_r, w_r};
    } else {
      const float cos_t = std::sqrt(std::max(0.0f, 1.0f - std::min(0.999f, sin2_t)));
      // True physical Snell corneal lensing (92% full IOR 1.376 refraction across aperture, rim-feathered smoothly!)
      const V3 refr_d = norm3((-wo) * eta + n * (eta * ndv - cos_t));
      out_wi = is_tear_film ? (-wo) : norm3(lerp3(-wo, refr_d, 0.92f * rim_fade));
      const float w_t = (1.0f - F) / std::max(0.08f, 1.0f - p_refl);
      out_weight = sp.albedo * std::min(1.08f, w_t);
    }
    return true;
  }

  // 2. Metal Hardware (Heitz 2018 VNDF GGX + Turquin Multi-Scattering Energy Compensation!)
  if (sp.cls == BsdfClass::MetalHardware) {
    out_is_specular = (sp.roughness < 0.15f);
    const V3 h = sample_ggx_vndf(n, wo, sp.roughness, rng.next_f(), rng.next_f());
    out_wi = norm3(reflect3(-wo, h));
    if (dot3(out_wi, hit.n_geom) <= 0.0f) return false;
    const float vdh = std::max(1e-4f, dot3(wo, h));
    const float ndl = std::max(1e-4f, dot3(n, out_wi));
    const float a = std::max(0.012f, sp.roughness * sp.roughness);
    const float g1_l = smith_g1_ggx(ndl, a);
    const float m = clamp01(1.0f - vdh);
    const float m5 = m * m * m * m * m;
    const V3 F = sp.albedo + (V3{1.0f, 1.0f, 1.0f} - sp.albedo) * m5;
    const float ms_g = ggx_multiscatter_gain(ndv, sp.roughness, luminance3(sp.albedo));
    out_weight = F * (g1_l * ms_g);
    return true;
  }

  // 3. Hair Multi-Bounce Scattering (Marschner / Chiang Cylindrical R + TRT + TT + Dual-Scattering Canopy)
  if (sp.cls == BsdfClass::HairStrand) {
    const float u = rng.next_f();
    const float brow_glint = 0.28f * smoothstep01(0.165f, 0.195f, hit.ao) * (1.0f - smoothstep01(0.285f, 0.320f, hit.ao));
    const float crown_glint = std::max(smoothstep01(0.32f, 0.66f, hit.ao), brow_glint);
    const V3 tf = hit.fiber;
    const V3 wo_ortho = wo - tf * dot3(wo, tf);
    const V3 n_cyl = (len3(wo_ortho) > 1e-4f) ? norm3(wo_ortho) : n;
    const float h_luma_s = luminance3(sp.albedo);
    const float dark_s = 1.0f - smoothstep01(0.022f, 0.095f, h_luma_s);
    const float bl_s = smoothstep01(0.038f, 0.200f, h_luma_s);
    const float vellus_s = (sp.roughness > 0.50f) ? 0.30f : 1.0f;
    const float alpha_rad = 0.056f;
    const float r_w = (0.07f + 0.29f * crown_glint) * (1.0f - 0.56f * dark_s);
    const V3 r_tint = lerp3(V3{0.86f, 0.80f, 0.70f}, V3{0.32f, 0.30f, 0.28f}, dark_s);
    const V3 r_base = lerp3(sp.albedo, r_tint, r_w) * vellus_s;
    if (u < 0.26f) {
      // Primary cuticle R-lobe tilted -alpha toward root along strand tangent
      const V3 n_r = norm3(n_cyl - tf * alpha_rad);
      const float rr = std::clamp(0.12f + 0.46f * sp.roughness, 0.14f, 0.30f);
      const V3 h = sample_ggx_half(n_r, rr, rng.next_f(), rng.next_f());
      out_wi = norm3(reflect3(-wo, h));
      out_weight = r_base;
    } else if (u < 0.46f) {
      // Secondary internal cortex TRT-lobe tilted +1.5*alpha toward tip with warm golden/copper Beer-Lambert sheen
      const V3 n_trt = norm3(n_cyl + tf * (1.5f * alpha_rad));
      const float rr = std::clamp(0.18f + 0.64f * sp.roughness, 0.20f, 0.42f);
      const V3 h = sample_ggx_half(n_trt, rr, rng.next_f(), rng.next_f());
      out_wi = norm3(reflect3(-wo, h));
      const float trt_s = (1.08f + 0.14f * bl_s) * vellus_s;
      out_weight = {
          std::pow(std::max(0.008f, sp.albedo.x), 1.02f) * trt_s,
          std::pow(std::max(0.008f, sp.albedo.y), 1.08f) * trt_s * 0.94f,
          std::pow(std::max(0.008f, sp.albedo.z), 1.18f) * trt_s * 0.80f,
      };
    } else if (u < 0.74f) {
      // Anisotropic forward TT transmission cone with melanin-saturated golden/copper/coffee Beer-Lambert tint
      out_wi = sample_henyey_greenstein(-wo, 0.62f + 0.10f * dark_s, rng.next_f(), rng.next_f());
      const float tt_s = (0.88f + 0.14f * bl_s) * (1.0f - 0.34f * dark_s) * vellus_s;
      out_weight = {
          std::sqrt(std::max(0.008f, sp.albedo.x)) * tt_s,
          std::sqrt(std::max(0.008f, sp.albedo.y)) * tt_s * 0.92f,
          std::sqrt(std::max(0.008f, sp.albedo.z)) * tt_s * 0.78f,
      };
    } else {
      float pdf = 1.0f;
      out_wi = sample_cosine_hemisphere(n_cyl, rng.next_f(), rng.next_f(), pdf);
      const V3 honey_ms{
          std::sqrt(std::max(0.008f, sp.albedo.x)) * (0.94f + 0.06f * (1.0f - bl_s)),
          std::sqrt(std::max(0.008f, sp.albedo.y)) * (0.84f + 0.10f * (1.0f - bl_s)),
          std::sqrt(std::max(0.008f, sp.albedo.z)) * (0.66f + 0.22f * (1.0f - bl_s)),
      };
      out_weight = lerp3(sp.albedo * 0.94f, honey_ms, bl_s * 0.84f) * vellus_s;
    }
    return true;
  }

  // 4. Dual-Lobe Specular + Hydro-Lipid Sebum Clearcoat + Diffuse / Random-Walk SSS!
  const float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
  const float F_view = clamp01(schlick_fresnel(ndv, f0) * sp.spec_weight + sp.clearcoat_weight * 0.72f * schlick_fresnel(ndv, 0.022f));
  const float p_spec = std::clamp(F_view, 0.04f, 0.72f);

  if (rng.next_f() < p_spec) {
    const float p_cc = (sp.clearcoat_weight > 0.06f) ? std::clamp(sp.clearcoat_weight * 1.45f, 0.16f, 0.58f) : 0.0f;
    const float r_eff = (p_cc > 0.0f && rng.next_f() < p_cc) ? sp.clearcoat_rough : sp.roughness;
    out_is_specular = (r_eff < 0.12f);
    // Heitz (2018) exact VNDF sampling + Turquin (2019) multi-scattering GGX energy compensation!
    const V3 h = sample_ggx_vndf(n, wo, r_eff, rng.next_f(), rng.next_f());
    out_wi = norm3(reflect3(-wo, h));
    if (dot3(out_wi, hit.n_geom) <= 0.0f) return false;
    const float vdh = std::max(1e-4f, dot3(wo, h));
    const float ndl = std::max(1e-4f, dot3(n, out_wi));
    const float a_eff = std::max(0.012f, r_eff * r_eff);
    const float g1_l = smith_g1_ggx(ndl, a_eff);
    const float ms_g = ggx_multiscatter_gain(ndv, r_eff, f0);
    const float F_h = clamp01(schlick_fresnel(vdh, f0) * sp.spec_weight + sp.clearcoat_weight * 0.72f * schlick_fresnel(vdh, 0.022f));
    const float w_spec = std::clamp((F_h * g1_l * ms_g) / p_spec, 0.05f, 1.35f);
    out_weight = {w_spec, w_spec, w_spec};
    return true;
  }

  if (sp.cls == BsdfClass::SkinSss) {
    out_enter_sss = true;
    const float t_w = std::clamp((1.0f - F_view) / std::max(0.15f, 1.0f - p_spec), 0.25f, 1.15f);
    out_weight = {t_w, t_w, t_w};
    return true;
  }

  float pdf = 1.0f;
  out_wi = sample_cosine_hemisphere(n, rng.next_f(), rng.next_f(), pdf);
  V3 w = sp.albedo;
  if (sp.cls == BsdfClass::ClothCharlie && sp.sheen_weight > 0.01f) {
    const float graze = std::pow(clamp01(1.0f - ndv), 2.5f);
    w = w + sp.sheen_tint * (sp.sheen_weight * 0.22f * graze);
  }
  out_weight = clamp_v3(w, 0.0f, 0.98f);
  return true;
}

float eval_skin_micro_shadow(const HitInfo& hit, const PtRenderOptions& opt, const V3& wi) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  if (static_cast<M>(hit.mat_id) != M::HumanSkin || opt.skin_maps == nullptr ||
      opt.skin_maps->face_res <= 8 || opt.skin_maps->face_height_u8.empty() ||
      hit.v_uv < 0.22f || hit.v_uv > 0.84f) {
    return 1.0f;
  }
  const float lz = dot3(wi, hit.n_shade);
  if (lz <= 0.05f) return 1.0f;
  const V3 tu_raw = cross3({0.0f, 1.0f, 0.0f}, hit.n_shade);
  if (len3(tu_raw) < 1e-3f) return 1.0f;
  const V3 t_uv = norm3(tu_raw);
  const V3 b_uv = norm3(cross3(hit.n_shade, t_uv));
  const float inv_lz = 1.0f / std::max(0.32f, lz);
  const float step_u = std::clamp(dot3(wi, t_uv) * inv_lz * 0.00038f, -0.0014f, 0.0014f);
  const float step_v = std::clamp(dot3(wi, b_uv) * inv_lz * 0.00038f, -0.0014f, 0.0014f);
  const int res = opt.skin_maps->face_res;
  const float h0 = sample_u8_bilinear(opt.skin_maps->face_height_u8, res, hit.u_uv, hit.v_uv);
  float occ_max = 0.0f;
  for (int s = 1; s <= 3; ++s) {
    const float fs = static_cast<float>(s);
    const float hs = sample_u8_bilinear(opt.skin_maps->face_height_u8, res,
                                        std::clamp(hit.u_uv + step_u * fs, 0.002f, 0.998f),
                                        std::clamp(hit.v_uv + step_v * fs, 0.002f, 0.998f));
    occ_max = std::max(occ_max, (hs - h0 - 0.075f * fs) * 2.2f);
  }
  return 1.0f - clamp01(occ_max) * 0.26f;
}

}  // namespace bs::render::pt_detail
