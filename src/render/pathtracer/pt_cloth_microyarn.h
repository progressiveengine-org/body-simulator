// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-3C: Physically Based Micro-Yarn, 3-Ply Helical Twist, Knit-Loop & Flyaway Fuzz BSDF Engine.
 *
 * Analytically evaluates yarn-, ply-, and fiber-level textile micro-appearance in physical meters:
 *   - 8 weave/knit topologies (PlainWeave1x1, TwillDenim2x2, BoiledWoolMelton, ChunkyRibKnit2x2,
 *     FineJerseyKnit, TechnicalRipstopShell, SwimwearLycraTricot, WovenNylonWebbing)
 *   - Exact dual-criterion Nyquist LOD & Toksvig normal-variance roughness conservation (zero moire)
 *   - True alternating cylindrical plain weave with recessed square air-gap micro-pinholes,
 *     C2 quintic multi-angle felted wool nap, organic slubbed 2/2 indigo/ecru denim twill,
 *     interlocking 2x2 rib & single-jersey V-loop knits, 7-yarn ripstop grid, tricot & herringbone
 *   - Universal lockstitch thread, needle-puncture crater & soft transverse seam-pucker evaluator
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "render/pathtracer/pt_math_bvh.h"

namespace bs::render::pt {

using bs::render::PtRenderOptions;
using bs::render::pt_detail::BsdfClass;
using bs::render::pt_detail::HitInfo;
using bs::render::pt_detail::SurfaceProps;
using bs::render::pt_detail::V3;
using bs::render::pt_detail::clamp01;
using bs::render::pt_detail::clamp_v3;
using bs::render::pt_detail::cross3;
using bs::render::pt_detail::dot3;
using bs::render::pt_detail::kPi;
using bs::render::pt_detail::kTwoPi;
using bs::render::pt_detail::len3;
using bs::render::pt_detail::lerp3;
using bs::render::pt_detail::norm3;
using bs::render::pt_detail::smoothstep01;

/// Physical textile weave and knit topologies.
enum class ClothWeaveTopology : uint8_t {
  PlainWeave1x1 = 0u,         // 1. Crisp cotton poplin / shirting / canvas sneakers
  TwillDenim2x2 = 1u,         // 2. 2/2 indigo warp / ecru weft cotton twill with ring-dye fade
  BoiledWoolMelton = 2u,      // 3. Fulled 2/2 wool twill + tangled C2 nap + warm grazing fuzz halo
  ChunkyRibKnit2x2 = 3u,      // 4. Interlocking V-wale / recessed purl 2x2 rib wool knit
  FineJerseyKnit = 4u,        // 5. Tight interlocking single-jersey V-loop knit (T-shirts)
  TechnicalRipstopShell = 5u, // 6. Micro-plain matte nylon crossed by raised 7-yarn ripstop grid
  SwimwearLycraTricot = 6u,   // 7. Ultra-fine elastic warp-knit tricot elastomer sheen
  WovenNylonWebbing = 7u,     // 8. Heavy herringbone / grossgrain ballistic strap weave
};

/// Yarn-level analytical textile parameters (physical meters).
struct ClothMicroYarnParams {
  ClothWeaveTopology topology = ClothWeaveTopology::PlainWeave1x1;
  V3 base_color{0.72f, 0.74f, 0.76f};
  V3 warp_color{-1.0f, -1.0f, -1.0f};  // < 0 derives from base_color
  V3 weft_color{-1.0f, -1.0f, -1.0f};  // < 0 derives from base_color
  V3 fuzz_tint{-1.0f, -1.0f, -1.0f};   // < 0 derives from blended yarn color
  V3 n_geom{0.0f, 0.0f, 1.0f};
  V3 t_u{1.0f, 0.0f, 0.0f};            // Tangent along +u_m (warp/circumferential)
  V3 t_v{0.0f, 1.0f, 0.0f};            // Tangent along +v_m (weft/vertical)
  float u_m = 0.0f;
  float v_m = 0.0f;
  float pixel_footprint_m = 0.00015f;  // Camera pixel footprint on fabric in meters
  float wear_fade_01 = 0.0f;           // 0..1 ring-dye crown abrasion fade / patina
  float heather_marl_01 = 0.0f;        // 0..1 heather multi-ply melange contrast
  float twist_scale = 1.0f;
  float fuzz_scale = 1.0f;
  float weight_scale = 1.0f;
};

/// Yarn-level micro-geometry and BSDF modulation output.
struct ClothMicroYarnEval {
  V3 bump_n{0.0f, 0.0f, 1.0f};
  V3 t_yarn{1.0f, 0.0f, 0.0f};
  V3 albedo{0.7f, 0.7f, 0.7f};
  V3 fuzz_tint{0.9f, 0.9f, 0.9f};
  float height_m = 0.0f;
  float ao_crevice = 1.0f;
  float inter_yarn_shadow = 1.0f;
  float roughness = 0.76f;
  float anisotropy = 0.28f;
  float spec_weight = 0.24f;
  float fuzz_weight = 0.36f;
  float fuzz_roughness = 0.55f;
  float warp_fraction = 0.5f;
  float micro_height_norm = 0.0f;
};

/// Lockstitch seam, needle-puncture & pucker input parameters (physical meters).
struct ClothSeamInput {
  float d_seam_m = 0.0f;               // Signed perpendicular distance to seam line (m)
  float s_seam_m = 0.0f;               // Arc length along seam line (m)
  float pixel_footprint_m = 0.00015f;  // Camera pixel footprint in meters
  float strength = 1.0f;
  float lap_side = 1.0f;               // +1 or -1: side carrying lapped fabric overlap
  V3 thread_color{0.56f, 0.42f, 0.22f};
  V3 base_albedo{0.15f, 0.20f, 0.34f};
  V3 n_geom{0.0f, 0.0f, 1.0f};
  V3 t_along{1.0f, 0.0f, 0.0f};         // Unit tangent along +s_seam
  V3 t_perp{0.0f, 1.0f, 0.0f};          // Unit tangent along +d_seam
  bool enable_pucker = true;
};

/// Lockstitch seam, needle-puncture & pucker output.
struct ClothSeamEval {
  V3 bump_n{0.0f, 0.0f, 1.0f};
  V3 albedo{0.7f, 0.7f, 0.7f};
  float height_m = 0.0f;
  float ao = 1.0f;
  float thread_mask = 0.0f;
  float pucker_mask = 0.0f;
  float roughness_delta = 0.0f;
  float spec_delta = 0.0f;
};

namespace micro_detail {
inline float pt_micro_lerp(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline uint32_t micro_parity(float x) noexcept { return static_cast<uint32_t>(static_cast<int64_t>(std::floor(x))) & 1u; }
inline float micro_hash_u32(int32_t ix, int32_t iy) noexcept {
  uint32_t h = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u + 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h ^= (h >> 16u);
  return static_cast<float>(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
inline float micro_hash11(float x) noexcept {
  const int32_t i = static_cast<int32_t>(std::floor(x));
  return micro_hash_u32(i, 17);
}
inline float micro_hash21(float x, float y) noexcept {
  return micro_hash_u32(static_cast<int32_t>(std::floor(x)), static_cast<int32_t>(std::floor(y)));
}
inline float micro_noise1(float x) noexcept {
  const float ix = std::floor(x), f = x - ix;
  const int32_t i = static_cast<int32_t>(ix);
  return pt_micro_lerp(micro_hash_u32(i, 5), micro_hash_u32(i + 1, 5), f * f * (3.0f - 2.0f * f));
}
/// C2 quintic-interpolated value noise with exact C1 analytical derivatives (zero square lattice seams).
inline float micro_qnoise2(float x, float y, float& out_dx, float& out_dy) noexcept {
  const float ix = std::floor(x), iy = std::floor(y);
  const float fx = x - ix, fy = y - iy;
  const int32_t x0 = static_cast<int32_t>(ix), y0 = static_cast<int32_t>(iy);
  const float u = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
  const float v = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
  const float du = 30.0f * fx * fx * (1.0f - fx) * (1.0f - fx);
  const float dv = 30.0f * fy * fy * (1.0f - fy) * (1.0f - fy);
  const float a = micro_hash_u32(x0, y0), b = micro_hash_u32(x0 + 1, y0);
  const float c = micro_hash_u32(x0, y0 + 1), d = micro_hash_u32(x0 + 1, y0 + 1);
  const float ab = pt_micro_lerp(a, b, u), cd = pt_micro_lerp(c, d, u);
  out_dx = pt_micro_lerp(b - a, d - c, v) * du;
  out_dy = (cd - ab) * dv;
  return pt_micro_lerp(ab, cd, v);
}
inline float micro_qnoise2(float x, float y) noexcept { float dx = 0.0f, dy = 0.0f; return micro_qnoise2(x, y, dx, dy); }
/// Exact Gaussian pre-filter attenuation for micro-feature of wavelength `period_m` under footprint `fp`.
inline float micro_lod_atten(float period_m, float fp, float harmonic = 1.0f) noexcept {
  const float r = (kTwoPi * harmonic * std::max(0.0f, fp)) / std::max(1e-6f, period_m);
  return std::exp(-0.5f * r * r);
}
/// Smooth Nyquist LOD fade from 0 (crisp macro) to 1 (sub-pixel averaged).
inline float micro_lod_fade(float period_m, float fp, float f_lo = 0.12f, float f_hi = 0.54f) noexcept {
  const float ratio = std::max(0.0f, fp) / std::max(1e-6f, period_m);
  return smoothstep01(f_lo, f_hi, ratio);
}
struct PlyTwist {
  float grad_cross = 0.0f;  // +dh/ds_cross
  float grad_along = 0.0f;  // +dh/ds_along
  float ao_mod = 1.0f;
  float ply_hash = 0.5f;
};
/// 3-ply helical twist micro-relief: h_ply = amp * cos(psi), psi = 2*pi*(1.5*s_cross_norm - s_along / ply_pitch) + phase.
inline PlyTwist eval_ply_twist(
    float s_along_m, float s_cross_norm, float ply_pitch_m, float yarn_radius_m,
    float ply_phase, float fp, float twist_strength) noexcept {
  PlyTwist out{};
  const float p_pitch = std::max(6e-5f, ply_pitch_m);
  const float att = micro_lod_atten(p_pitch, fp, 1.0f);
  const float p_coord = 1.5f * s_cross_norm - s_along_m / p_pitch;
  const float psi = kTwoPi * p_coord + ply_phase;
  const float sin_p = std::sin(psi), cos_p = std::cos(psi);
  const float amp_m = 0.024f * yarn_radius_m * twist_strength * att;
  out.grad_cross = -amp_m * (3.0f * kPi) * sin_p;
  out.grad_along = amp_m * (kTwoPi / p_pitch) * sin_p;
  out.ao_mod = pt_micro_lerp(1.0f, 0.94f + 0.08f * cos_p, att);
  out.ply_hash = micro_hash_u32(static_cast<int32_t>(std::floor(p_coord * 3.0f)) + 4, 11);
  return out;
}
inline void ortho_frame(const V3& n_in, const V3& tu_in, V3& out_n, V3& out_tu, V3& out_tv) noexcept {
  out_n = norm3(n_in);
  V3 tu = tu_in - out_n * dot3(tu_in, out_n);
  if (len3(tu) < 1e-4f) tu = cross3({0.0f, 1.0f, 0.0f}, out_n);
  if (len3(tu) < 1e-4f) tu = {1.0f, 0.0f, 0.0f};
  out_tu = norm3(tu);
  out_tv = norm3(cross3(out_n, out_tu));
}
/// True plain 1/1 interlocking cylindrical weave: alternating over/under circular warp & weft arches,
/// recessed square air-gap micro-pinholes between crossing yarns, exact smooth-max derivatives.
inline float eval_plain_carrier(
    float u_m, float v_m, float pitch_u, float pitch_v, float fill, float h_amp_m,
    float& grad_u, float& grad_v, float& warp_sel, float& h_norm) noexcept {
  const float pu = u_m / pitch_u, pv = v_m / pitch_v;
  const float fu = pu - std::floor(pu + 0.5f), fv = pv - std::floor(pv + 0.5f);
  // Smooth global checkerboard parity: +1 at even (i+j), -1 at odd (i+j), 0 between yarns.
  const float cu_p = std::cos(kPi * pu), su_p = std::sin(kPi * pu);
  const float cv_p = std::cos(kPi * pv), sv_p = std::sin(kPi * pv);
  const float chk = cu_p * cv_p;
  const float undul_w = 0.5f + 0.5f * chk;
  const float undul_f = 0.5f - 0.5f * chk;
  const float dchk_du = -kPi * su_p * cv_p / pitch_u;
  const float dchk_dv = -kPi * cu_p * sv_p / pitch_v;
  // Circular yarn cross-section profiles (radius = fill * 0.5, leaving dark square air-gap pores).
  const float r_lim = std::max(0.42f, 0.485f * fill);
  const float cu = std::clamp(fu / r_lim, -0.985f, 0.985f);
  const float cv = std::clamp(fv / r_lim, -0.985f, 0.985f);
  auto cyl_prof = [](float c, float& out_dprof) noexcept -> float {
    const float q = 1.0f - c * c;
    if (q <= 0.035f) { out_dprof = 0.0f; return 0.0f; }
    const float s = std::sqrt(q);
    out_dprof = -c / s;
    return (s - 0.187f) / 0.813f;
  };
  float dpw_dcu = 0.0f, dpf_dcv = 0.0f;
  const float prof_w = std::max(0.0f, cyl_prof(cu, dpw_dcu));
  const float prof_f = std::max(0.0f, cyl_prof(cv, dpf_dcv));
  const float pw_wt = 0.28f + 0.72f * undul_w, pw_ft = 0.28f + 0.72f * undul_f;
  const float hw = prof_w * pw_wt, hf = prof_f * pw_ft;
  const float k_sm = 0.075f;
  const float diff = hw - hf;
  const float root = std::sqrt(diff * diff + k_sm * k_sm);
  h_norm = 0.5f * (hw + hf + root);
  warp_sel = 0.5f + 0.5f * (diff / root);
  const float dhw_du = (dpw_dcu / r_lim) * (h_amp_m * 0.85f) * pw_wt + prof_w * 0.72f * (0.5f * dchk_du) * h_amp_m;
  const float dhw_dv = prof_w * 0.72f * (0.5f * dchk_dv) * h_amp_m;
  const float dhf_du = prof_f * 0.72f * (-0.5f * dchk_du) * h_amp_m;
  const float dhf_dv = (dpf_dcv / r_lim) * (h_amp_m * 0.85f) * pw_ft + prof_f * 0.72f * (-0.5f * dchk_dv) * h_amp_m;
  grad_u = warp_sel * dhw_du + (1.0f - warp_sel) * dhf_du;
  grad_v = warp_sel * dhw_dv + (1.0f - warp_sel) * dhf_dv;
  return h_norm;
}
/// Interlocking knitted V-loop / purl-loop relief (shared by 2x2 rib knit & fine jersey).
inline float eval_knit_vloop_core(
    float u_m, float v_m, float pitch_u, float pitch_v, float h_amp_m, float rib_mix_2x2,
    float& grad_u, float& grad_v, float& is_knit_out, float& leg_s, float& leg_c) noexcept {
  const float pu = u_m / pitch_u, pv = v_m / pitch_v;
  const float fu = pu - std::floor(pu) - 0.5f, fv = pv - std::floor(pv) - 0.5f;
  const float abs_fu = std::fabs(fu) * 2.0f, sign_fu = (fu >= 0.0f) ? 1.0f : -1.0f;
  const float rib_u = (pu * 0.25f) - std::floor(pu * 0.25f);
  const float rc = std::cos(kTwoPi * (rib_u - 0.25f)), rs = std::sin(kTwoPi * (rib_u - 0.25f));
  const float r_den = std::sqrt(rc * rc + 0.16f), rib_plat = rc / r_den;
  const float dplat_dpu = (0.16f / std::max(0.05f, r_den * r_den * r_den)) * (-kTwoPi * rs) * 0.25f;
  const float k_t = clamp01((rib_plat + 0.14f) / 0.28f);
  const float is_knit = pt_micro_lerp(1.0f, k_t * k_t * (3.0f - 2.0f * k_t), rib_mix_2x2);
  const float disknit_dpu = rib_mix_2x2 * (6.0f * k_t * (1.0f - k_t) / 0.28f) * dplat_dpu;
  const float leg_x = 0.05f + 0.87f * (fv + 0.5f);
  const float d_leg = (abs_fu - leg_x) / 0.19f;
  const float prof_v = std::exp(-2.15f * d_leg * d_leg);
  const float loop_arch = 0.68f + 0.32f * std::cos(kTwoPi * fv);
  const float d_prof_d_abs = prof_v * (-4.30f * d_leg / 0.19f);
  const float d_prof_dfv = prof_v * (-4.30f * d_leg) * (-0.87f / 0.19f);
  const float d_arch_dfv = -0.32f * kTwoPi * std::sin(kTwoPi * fv);
  const float purl_env = std::exp(-6.0f * fv * fv);
  const float purl_bump = purl_env * (0.38f + 0.62f * std::cos(kPi * abs_fu));
  const float d_purl_dfv = purl_bump * (-12.0f * fv);
  const float d_purl_d_abs = -0.62f * purl_env * kPi * std::sin(kPi * abs_fu);
  const float cleft_t = clamp01((abs_fu - 0.78f) / 0.20f);
  const float cleft_ss = cleft_t * cleft_t * (3.0f - 2.0f * cleft_t);
  const float h_knit = (0.62f + 0.08f * rib_plat) + 0.38f * prof_v * loop_arch - 0.08f * cleft_ss;
  const float h_purl = (0.50f + 0.08f * rib_plat) - 0.40f + 0.24f * purl_bump;
  const float h_norm = pt_micro_lerp(h_purl, h_knit, is_knit);
  is_knit_out = is_knit;
  const float du_k = (2.0f * sign_fu) * d_prof_d_abs * loop_arch * 0.38f * (h_amp_m / pitch_u)
                   - 0.08f * 6.0f * cleft_t * (1.0f - cleft_t) * (2.0f * sign_fu / 0.20f) * (h_amp_m / pitch_u);
  const float dv_k = (d_prof_dfv * loop_arch + prof_v * d_arch_dfv) * 0.38f * (h_amp_m / pitch_v);
  const float du_p = (2.0f * sign_fu) * d_purl_d_abs * 0.24f * (h_amp_m / pitch_u);
  const float dv_p = d_purl_dfv * 0.24f * (h_amp_m / pitch_v);
  const float d_rib = dplat_dpu * 0.08f * (h_amp_m / pitch_u);
  grad_u = pt_micro_lerp(du_p, du_k, is_knit) + (h_knit - h_purl) * disknit_dpu / pitch_u + d_rib;
  grad_v = pt_micro_lerp(dv_p, dv_k, is_knit);
  const float leg_du = sign_fu * (0.435f * pitch_u), leg_dv = pitch_v;
  const float leg_len = std::hypot(leg_du, leg_dv);
  leg_c = leg_du / std::max(1e-6f, leg_len);
  leg_s = leg_dv / std::max(1e-6f, leg_len);
  return h_norm;
}
}  // namespace micro_detail

/// Camera pixel footprint in meters on a surface hit at distance `hit.t` (assuming ~32 deg vertical FOV).
inline float cloth_microyarn_pixel_footprint(const HitInfo& hit, const PtRenderOptions& opt) noexcept {
  const float pixel_angle = (2.0f * std::tan(16.0f * (kPi / 180.0f))) / static_cast<float>(std::max(64, opt.width));
  return std::max(0.02f, hit.t) * pixel_angle;
}

/// Seamless physical-meter (u_m, v_m) cylindrical garment coordinates around body Z axis.
inline void cloth_microyarn_uv_cylindrical(
    const V3& pos, float ref_radius_m, float center_z_m, float& out_u_m, float& out_v_m) noexcept {
  const float rz = pos.z - center_z_m;
  const float r_loc = std::max(0.04f, std::hypot(pos.x, rz));
  out_u_m = std::atan2(pos.x, rz) * std::clamp(ref_radius_m, 0.03f, 0.25f);
  out_v_m = pos.y + 0.35f * (r_loc - ref_radius_m);
}

/// Universal yarn-level micro-geometry, 3-ply twist, crevice AO, ring-dye & Charlie fuzz evaluator.
inline ClothMicroYarnEval eval_cloth_microyarn(const ClothMicroYarnParams& p) noexcept {
  using namespace micro_detail;
  ClothMicroYarnEval out{};
  V3 n{}, tu{}, tv{};
  ortho_frame(p.n_geom, p.t_u, n, tu, tv);

  const float u = p.u_m, v = p.v_m, fp = std::max(0.0f, p.pixel_footprint_m);
  const float w_sc = std::max(0.1f, p.weight_scale), tw_sc = std::max(0.2f, p.twist_scale);
  const float fz_sc = std::max(0.0f, p.fuzz_scale);
  const V3 warp_col = (p.warp_color.x >= 0.0f) ? p.warp_color : p.base_color;
  const V3 weft_col = (p.weft_color.x >= 0.0f) ? p.weft_color : (p.base_color * 0.94f);
  V3 fuzz_tint = (p.fuzz_tint.x >= 0.0f) ? p.fuzz_tint : lerp3(p.base_color, {0.95f, 0.95f, 0.96f}, 0.48f);

  float grad_u = 0.0f, grad_v = 0.0f, h_norm = 0.5f;
  float ao_raw = 0.86f, ao_mean = 0.82f, shadow_raw = 0.86f;
  float period_u = 0.0005f, period_v = 0.0005f, h_amp_m = 0.00012f;
  float base_rough = 0.78f, base_aniso = 0.28f, base_spec = 0.22f, base_fuzz = 0.34f, fuzz_rough = 0.56f;
  float warp_frac = 0.5f, ply_s_along = v, ply_s_cross = 0.0f, ply_pitch = 0.00030f / tw_sc;
  float yarn_rad = 0.00014f, twist_str = 1.0f;
  bool yarn_along_v = true;
  V3 col = p.base_color, macro_col = p.base_color;

  switch (p.topology) {
    case ClothWeaveTopology::PlainWeave1x1: {
      period_u = 0.00045f; period_v = 0.00045f; h_amp_m = 0.000125f * w_sc;
      const float pu = u / period_u, pv = v / period_v;
      const float fu = pu - std::floor(pu + 0.5f), fv = pv - std::floor(pv + 0.5f);
      eval_plain_carrier(u, v, period_u, period_v, 0.97f, h_amp_m, grad_u, grad_v, warp_frac, h_norm);
      macro_col = lerp3(weft_col, warp_col, 0.5f) * 0.92f;
      // Crisp dark square air-gap micro-pinholes where crossing yarns part (`h_norm -> 0`).
      const float pore_ao = smoothstep01(0.02f, 0.42f, h_norm);
      ao_raw = 0.30f + 0.70f * pore_ao;
      ao_mean = 0.80f;
      shadow_raw = 0.64f + 0.36f * smoothstep01(0.04f, 0.76f, h_norm);
      yarn_along_v = (warp_frac > 0.5f);
      ply_s_along = yarn_along_v ? v : u; ply_s_cross = (yarn_along_v ? fu : fv) * 1.9f;
      ply_pitch = 0.00024f / tw_sc; yarn_rad = 0.00014f; twist_str = 1.15f;
      const float slub_w = (micro_noise1(v / 0.0018f + pu * 1.3f) - 0.5f) * 0.14f;
      const float slub_f = (micro_noise1(u / 0.0018f + pv * 1.3f) - 0.5f) * 0.12f;
      const float cyl_lift = 0.82f + 0.18f * smoothstep01(0.06f, 0.66f, h_norm);
      col = lerp3(weft_col * (1.0f + slub_f), warp_col * (1.0f + slub_w), warp_frac) * cyl_lift;
      base_rough = 0.78f; base_aniso = 0.30f; base_spec = 0.22f; base_fuzz = 0.34f; fuzz_rough = 0.56f;
      break;
    }
    case ClothWeaveTopology::TwillDenim2x2: {
      period_u = 0.00052f; period_v = 0.00052f; h_amp_m = 0.000130f * w_sc;
      const float pu = u / period_u, pv = v / period_v;
      const float fu = pu - std::floor(pu + 0.5f), fv = pv - std::floor(pv + 0.5f);
      const float iu = std::floor(pu + 0.5f), iv = std::floor(pv + 0.5f);
      // Organic cotton slub width/height modulation along individual warp & weft yarns.
      const float slub_w = micro_qnoise2(v / 0.0026f + iu * 7.3f, iu * 0.37f + 1.1f) - 0.5f;
      const float slub_f = micro_qnoise2(u / 0.0026f + iv * 5.1f, iv * 0.41f + 3.7f) - 0.5f;
      // Smooth 2/2 right-hand diagonal twill float (period 4, gentle bevelled plateaus, indigo warp crowns dominate).
      const float phi_w = 0.5f * kPi * (pv - pu - 0.5f);
      const float t = std::cos(phi_w), st = std::sin(phi_w);
      const float den = std::sqrt(t * t + 0.42f);
      const float w_warp = 0.50f + 0.44f * (t / den);
      const float dw_dphi = 0.44f * (0.42f / std::max(0.08f, den * den * den)) * (-st);
      const float dw_dpu = dw_dphi * (-0.5f * kPi);
      const float dw_dpv = dw_dphi * (0.5f * kPi);
      // Continuous circular cylindrical warp & weft profiles.
      const float cu = std::clamp(fu / 0.47f, -0.97f, 0.97f);
      const float cv = std::clamp(fv / 0.47f, -0.97f, 0.97f);
      const float prof_w = std::sqrt(std::max(0.04f, 1.0f - cu * cu));
      const float prof_f = std::sqrt(std::max(0.04f, 1.0f - cv * cv));
      const float sw_k = 1.0f + 0.14f * slub_w, sf_k = 1.0f + 0.14f * slub_f;
      const float wt_w = 0.24f + 0.78f * w_warp, wt_f = 0.24f + 0.78f * (1.0f - w_warp);
      const float hw = prof_w * sw_k * wt_w, hf = prof_f * sf_k * wt_f;
      const float k_sm = 0.095f, diff = hw - hf;
      const float root = std::sqrt(diff * diff + k_sm * k_sm);
      h_norm = 0.5f * (hw + hf + root) * 0.88f;
      warp_frac = 0.5f + 0.5f * (diff / root);
      const float cx = h_amp_m * 0.78f;
      const float dhw_du = (-cu / prof_w) * (cx / (0.47f * period_u)) * sw_k * wt_w + prof_w * sw_k * 0.78f * dw_dpu * cx;
      const float dhw_dv = prof_w * sw_k * 0.78f * dw_dpv * cx;
      const float dhf_du = prof_f * sf_k * 0.78f * (-dw_dpu) * cx;
      const float dhf_dv = (-cv / prof_f) * (cx / (0.47f * period_v)) * sf_k * wt_f + prof_f * sf_k * 0.78f * (-dw_dpv) * cx;
      grad_u = warp_frac * dhw_du + (1.0f - warp_frac) * dhf_du;
      grad_v = warp_frac * dhw_dv + (1.0f - warp_frac) * dhf_dv;
      // Authentic indigo ring-dye fade on raised warp crowns; ecru weft peeks through diagonal valleys.
      const V3 indigo_w = (p.warp_color.x >= 0.0f) ? p.warp_color : p.base_color;
      const V3 ecru_f = (p.weft_color.x >= 0.0f) ? p.weft_color : lerp3(p.base_color, {0.56f, 0.58f, 0.62f}, 0.52f);
      const V3 pale_core = lerp3(indigo_w, {0.64f, 0.68f, 0.74f}, 0.72f);
      const float crown = clamp01(w_warp * prof_w), slub_n = micro_qnoise2(u / 0.0018f, v / 0.0028f) - 0.5f;
      const V3 dyed_warp = lerp3(indigo_w, pale_core, clamp01(p.wear_fade_01 * (0.26f + 0.94f * crown) + 0.16f * slub_w) * 0.72f);
      col = lerp3(ecru_f, dyed_warp, smoothstep01(0.12f, 0.58f, warp_frac)) * (0.93f + 0.07f * h_norm + 0.06f * slub_n);
      const V3 avg_warp = lerp3(indigo_w, pale_core, clamp01(p.wear_fade_01 * 0.54f) * 0.72f);
      macro_col = lerp3(ecru_f, avg_warp, 0.64f) * 0.94f;
      ao_raw = 0.58f + 0.42f * smoothstep01(0.10f, 0.76f, h_norm);
      ao_mean = 0.82f; shadow_raw = 0.76f + 0.24f * smoothstep01(0.12f, 0.76f, h_norm);
      yarn_along_v = (warp_frac > 0.5f);
      ply_s_along = yarn_along_v ? v : u; ply_s_cross = (yarn_along_v ? cu : cv) * 1.9f;
      ply_pitch = 0.00028f / tw_sc; yarn_rad = 0.00015f; twist_str = 1.25f;
      base_rough = 0.76f; base_aniso = 0.44f; base_spec = 0.28f; base_fuzz = 0.38f; fuzz_rough = 0.58f;
      break;
    }
    case ClothWeaveTopology::BoiledWoolMelton: {
      period_u = 0.00072f; period_v = 0.00072f; h_amp_m = 0.00012f * w_sc;
      const float pu = u / period_u, pv = v / period_v;
      const float t = std::cos(0.5f * kPi * (pv - pu - 0.5f));
      const float fulled = 0.46f + 0.14f * t;
      // C2 quintic-interpolated multi-angle curved felted wool fibers (zero square tile seams!).
      const float att_f = micro_lod_atten(0.0018f, fp, 1.0f), att_fine = micro_lod_atten(0.0010f, fp, 1.0f);
      float wx = 0.0f, wy = 0.0f;
      const float warp_u = micro_qnoise2(u * 260.0f + 1.7f, v * 260.0f + 4.1f, wx, wy) - 0.5f;
      float wu2 = 0.0f, wv2 = 0.0f;
      const float warp_v = micro_qnoise2(v * 240.0f + 6.3f, u * 240.0f + 2.9f, wu2, wv2) - 0.5f;
      float d1u = 0.0f, d1v = 0.0f, d2u = 0.0f, d2v = 0.0f, d3u = 0.0f, d3v = 0.0f;
      const float u1 = u * 520.0f + v * 180.0f + warp_u * 1.35f + 3.1f;
      const float v1 = v * 520.0f - u * 180.0f + warp_v * 1.35f + 1.7f;
      const float f1 = micro_qnoise2(u1, v1, d1u, d1v) - 0.5f;
      const float u2 = u * 580.0f - v * 290.0f + warp_v * 1.15f + 7.4f;
      const float v2 = v * 410.0f + u * 230.0f + warp_u * 1.15f + 2.9f;
      const float f2 = micro_qnoise2(u2, v2, d2u, d2v) - 0.5f;
      const float f3 = micro_qnoise2(u * 760.0f + 9.1f, v * 340.0f + 5.3f, d3u, d3v) - 0.5f;
      const float n1u = (d1u * 520.0f + d1v * 180.0f), n1v = (d1v * 520.0f - d1u * 180.0f);
      const float n2u = (d2u * 580.0f + d2v * 230.0f), n2v = (d2v * 410.0f - d2u * 290.0f);
      const float n3u = d3u * 760.0f, n3v = d3v * 340.0f;
      const float tw_sl = 0.22f * t;
      grad_u = (-0.5f * kPi * tw_sl) + ((n1u * 0.00054f * att_f + n2u * 0.00042f * att_f + n3u * 0.00022f * att_fine) * w_sc);
      grad_v = (0.5f * kPi * tw_sl) + ((n1v * 0.00054f * att_f + n2v * 0.00042f * att_f + n3v * 0.00022f * att_fine) * w_sc);
      h_norm = clamp01(fulled + 0.16f * f1 * att_f + 0.12f * f2 * att_f + 0.06f * f3 * att_fine);
      const float speck = smoothstep01(0.72f, 0.95f, micro_hash_u32(static_cast<int32_t>(std::floor(u * 580.0f)), static_cast<int32_t>(std::floor(v * 580.0f))));
      col = p.base_color * (0.86f + 0.20f * h_norm + 0.10f * f1 * att_f + 0.06f * f2 * att_f) + V3{0.018f, 0.020f, 0.026f} * speck;
      macro_col = p.base_color * 1.38f + V3{0.005f, 0.006f, 0.007f};
      ao_raw = 0.78f + 0.22f * h_norm; ao_mean = 0.88f; shadow_raw = 0.86f + 0.14f * h_norm;
      warp_frac = 0.5f + 0.10f * t;
      ply_s_along = u * 0.7071f + v * 0.7071f; ply_s_cross = (u * 0.7071f - v * 0.7071f) / period_u;
      ply_pitch = 0.00046f / tw_sc; yarn_rad = 0.00018f; twist_str = 0.45f;
      base_rough = 0.90f; base_aniso = 0.16f; base_spec = 0.14f; base_fuzz = 0.74f; fuzz_rough = 0.51f;
      if (p.fuzz_tint.x < 0.0f) fuzz_tint = lerp3(p.base_color, {0.96f, 0.94f, 0.90f}, 0.56f);
      break;
    }
    case ClothWeaveTopology::ChunkyRibKnit2x2: {
      period_u = 0.00140f; period_v = 0.00115f; h_amp_m = 0.00040f * w_sc;
      float is_knit = 1.0f, leg_c = 0.0f, leg_s = 1.0f;
      h_norm = eval_knit_vloop_core(u, v, period_u, period_v, h_amp_m, 1.0f, grad_u, grad_v, is_knit, leg_s, leg_c);
      macro_col = p.base_color * 0.94f;
      ao_raw = 0.50f + 0.50f * smoothstep01(0.08f, 0.86f, h_norm);
      ao_mean = 0.78f; shadow_raw = 0.72f + 0.28f * smoothstep01(0.10f, 0.84f, h_norm);
      const float att_m = 1.0f - micro_lod_fade(0.00070f, fp, 0.14f, 0.58f);
      const float m1 = micro_qnoise2(u * 480.0f, v * 210.0f) - 0.5f;
      const float m2 = micro_qnoise2(u * 920.0f + 3.7f, v * 420.0f + 1.9f) - 0.5f;
      const float m3 = micro_hash_u32(static_cast<int32_t>(std::floor((u / period_u) * 2.0f)) + 11,
                                      static_cast<int32_t>(std::floor((v / period_v) * 2.0f)) + 7) - 0.5f;
      const float marl = (0.42f * m1 + 0.34f * m2 + 0.24f * m3) * att_m;
      const float purl_ao = 0.72f + 0.28f * is_knit;
      col = p.base_color * (purl_ao * (0.88f + 0.16f * (h_norm - 0.35f))) *
            clamp01(0.90f + p.heather_marl_01 * 0.62f * marl) + V3{0.032f, 0.030f, 0.027f} * (p.heather_marl_01 * marl * att_m);
      ply_s_along = u * leg_c + v * leg_s; ply_s_cross = (-u * leg_s + v * leg_c) / period_u;
      ply_pitch = 0.00044f / tw_sc; yarn_rad = 0.00020f; twist_str = 1.05f;
      base_rough = 0.88f; base_aniso = 0.22f; base_spec = 0.16f; base_fuzz = 0.66f; fuzz_rough = 0.53f;
      if (p.fuzz_tint.x < 0.0f) fuzz_tint = lerp3(p.base_color, {0.95f, 0.94f, 0.92f}, 0.54f);
      break;
    }
    case ClothWeaveTopology::FineJerseyKnit: {
      period_u = 0.00092f; period_v = 0.00078f; h_amp_m = 0.00020f * w_sc;
      float is_knit = 1.0f, leg_c = 0.0f, leg_s = 1.0f;
      h_norm = eval_knit_vloop_core(u, v, period_u, period_v, h_amp_m, 0.0f, grad_u, grad_v, is_knit, leg_s, leg_c);
      macro_col = p.base_color * 0.98f;
      ao_raw = 0.62f + 0.38f * smoothstep01(0.14f, 0.86f, h_norm);
      ao_mean = 0.84f; shadow_raw = 0.80f + 0.20f * h_norm;
      col = p.base_color * (0.92f + 0.12f * h_norm + (micro_noise1(u / 0.0024f + v / 0.0042f) - 0.5f) * 0.07f);
      ply_s_along = u * leg_c + v * leg_s; ply_s_cross = (-u * leg_s + v * leg_c) / period_u;
      ply_pitch = 0.00026f / tw_sc; yarn_rad = 0.00012f;
      base_rough = 0.84f; base_aniso = 0.20f; base_spec = 0.18f; base_fuzz = 0.42f; fuzz_rough = 0.56f;
      break;
    }
    case ClothWeaveTopology::TechnicalRipstopShell: {
      period_u = 0.00022f; period_v = 0.00022f; h_amp_m = 0.000075f * w_sc;
      const float box_pitch = 7.0f * 0.00022f;
      float base_h = 0.0f;
      eval_plain_carrier(u, v, period_u, period_v, 0.98f, h_amp_m, grad_u, grad_v, warp_frac, base_h);
      const float bu = u / box_pitch, bv = v / box_pitch;
      const float du_g = bu - std::floor(bu + 0.5f), dv_g = bv - std::floor(bv + 0.5f);
      const float gu = std::fabs(du_g), gv = std::fabs(dv_g), inv_wr2 = 1.0f / (0.110f * 0.110f);
      const float rip_u = std::exp(-0.5f * gu * gu * inv_wr2), rip_v = std::exp(-0.5f * gv * gv * inv_wr2);
      const float att_rip = 1.0f - micro_lod_fade(box_pitch, fp, 0.12f, 0.54f);
      const float rip_m = (rip_u + rip_v - rip_u * rip_v) * att_rip, h_grid = 0.00028f * w_sc;
      grad_u += -rip_u * du_g * inv_wr2 * (1.0f - rip_v) * att_rip * (h_grid / box_pitch);
      grad_v += -rip_v * dv_g * inv_wr2 * (1.0f - rip_u) * att_rip * (h_grid / box_pitch);
      h_norm = clamp01(0.28f + 0.38f * base_h + 0.40f * rip_m);
      const float cu_g = std::exp(-0.5f * std::pow((gu - 0.23f) / 0.052f, 2.0f)) * att_rip;
      const float cv_g = std::exp(-0.5f * std::pow((gv - 0.23f) / 0.052f, 2.0f)) * att_rip;
      ao_raw = clamp01(0.86f + 0.12f * base_h - 0.20f * std::max(cu_g, cv_g)); ao_mean = 0.86f;
      shadow_raw = clamp01(0.86f + 0.14f * base_h - 0.16f * std::max(cu_g, cv_g));
      col = lerp3(weft_col, warp_col, warp_frac) * (0.90f + 0.16f * rip_m);
      macro_col = lerp3(weft_col, warp_col, 0.5f) * 0.91f;
      yarn_along_v = (warp_frac > 0.5f);
      ply_s_along = yarn_along_v ? v : u;
      ply_s_cross = (yarn_along_v ? (u / period_u - std::floor(u / period_u) - 0.5f) : (v / period_v - std::floor(v / period_v) - 0.5f)) * 1.8f;
      ply_pitch = 0.00018f / tw_sc; yarn_rad = 0.00007f; twist_str = 0.75f;
      base_rough = pt_micro_lerp(0.62f, 0.44f, clamp01(rip_m));
      base_aniso = 0.26f + 0.20f * rip_m; base_spec = 0.34f + 0.10f * rip_m; base_fuzz = 0.18f; fuzz_rough = 0.48f;
      break;
    }
    case ClothWeaveTopology::SwimwearLycraTricot: {
      // 2-bar stretched 210 g/m^2 polyamide/elastane warp-knit tricot:
      // raised cylindrical pillar wales with alternating diagonal underlap zig-zag, recessed
      // inter-wale pores, cross-course interlock ribs & band-limited macro stretch rib grain.
      period_u = 0.00056f; period_v = 0.00046f; h_amp_m = 0.000128f * w_sc;
      const float pu = u / period_u, pv = v / period_v;
      const float fu = pu - std::floor(pu) - 0.5f, fv = pv - std::floor(pv) - 0.5f;
      const float zig_ph = kTwoPi * (0.5f * pv + 0.25f * std::floor(pu));
      const float zig = 0.20f * std::sin(zig_ph);
      const float dzig_dv = (0.20f * kPi / period_v) * std::cos(zig_ph);
      const float su = std::clamp((fu + zig) * 1.92f, -0.94f, 0.94f);
      const float prof = std::sqrt(std::max(0.06f, 1.0f - su * su));
      const float dprof_dsu = -su / prof;
      const float course_c = std::cos(kTwoPi * fv), course_s = std::sin(kTwoPi * fv);
      const float interlock = 0.5f + 0.5f * course_c;
      const float pore_open = smoothstep01(0.18f, 0.84f, prof);
      h_norm = clamp01(0.24f + 0.58f * prof + 0.18f * interlock * (0.42f + 0.58f * prof));
      grad_u = (dprof_dsu * 1.92f / period_u) * (0.58f + 0.104f * interlock) * h_amp_m * w_sc;
      grad_v = (dprof_dsu * 1.92f * dzig_dv * (0.58f + 0.104f * interlock) -
                (course_s * kPi / period_v) * 0.18f * (0.42f + 0.58f * prof)) * h_amp_m * w_sc;
      const float warp_var = (micro_noise1(u / 0.0022f + 0.7f) - 0.5f) * 0.05f;
      const float course_var = (micro_noise1(v / 0.0038f + 1.3f) - 0.5f) * 0.04f;
      ao_raw = 0.80f + 0.20f * pore_open;
      ao_mean = 0.95f;
      shadow_raw = 0.88f + 0.12f * pore_open;
      col = lerp3(weft_col, warp_col, 0.30f + 0.66f * pore_open) *
            (0.94f + 0.09f * h_norm + warp_var + course_var);
      macro_col = lerp3(weft_col, warp_col, 0.72f) * 0.985f;
      warp_frac = 0.35f + 0.55f * pore_open;
      yarn_along_v = true; ply_s_along = v; ply_s_cross = su * 1.75f;
      ply_pitch = 0.00024f / tw_sc; yarn_rad = 0.000075f; twist_str = 0.78f;
      base_rough = pt_micro_lerp(0.37f, 0.24f, pore_open);
      base_aniso = 0.54f;
      base_spec = 0.50f + 0.12f * pore_open;
      base_fuzz = 0.24f; fuzz_rough = 0.42f;
      break;
    }
    case ClothWeaveTopology::WovenNylonWebbing: {
      period_u = 0.00064f; period_v = 0.00048f; h_amp_m = 0.00020f * w_sc;
      const float pu = u / period_u, pv = v / period_v;
      const float fu = pu - std::floor(pu) - 0.5f, fv = pv - std::floor(pv) - 0.5f;
      const float rib_c = 0.5f + 0.5f * std::cos(kTwoPi * fv), prof_rib = std::pow(std::max(0.0f, rib_c), 0.55f);
      const float dprof_dfv = (0.55f * std::pow(std::max(0.02f, rib_c), -0.45f)) * (-0.5f * kTwoPi * std::sin(kTwoPi * fv));
      const float h_dir = (micro_parity(pv) == 0u) ? 1.0f : -1.0f, u_chev = fu + h_dir * 0.26f * fv;
      const float w_cos = std::cos(kTwoPi * u_chev), w_sin = std::sin(kTwoPi * u_chev);
      h_norm = clamp01(0.64f * prof_rib + 0.36f * (0.5f + 0.5f * w_cos) * (0.42f + 0.58f * prof_rib));
      grad_u = -w_sin * kTwoPi * 0.36f * (0.42f + 0.58f * prof_rib) * (h_amp_m / period_u);
      grad_v = (0.64f * dprof_dfv - w_sin * kTwoPi * 0.36f * 0.26f * h_dir * (0.42f + 0.58f * prof_rib)) * (h_amp_m / period_v);
      const float crest = smoothstep01(0.45f, 0.88f, prof_rib);
      ao_raw = 0.58f + 0.42f * prof_rib; ao_mean = 0.84f; shadow_raw = 0.74f + 0.26f * prof_rib;
      col = p.base_color * (0.82f + 0.24f * h_norm + 0.08f * crest);
      macro_col = p.base_color * 0.96f;
      warp_frac = 0.72f; yarn_along_v = false; ply_s_along = u * 0.85f + v * 0.52f; ply_s_cross = fv * 1.9f;
      ply_pitch = 0.00030f / tw_sc; yarn_rad = 0.00014f; twist_str = 1.05f;
      base_rough = pt_micro_lerp(0.56f, 0.42f, crest); base_aniso = 0.34f;
      base_spec = 0.38f + 0.10f * crest; base_fuzz = 0.22f; fuzz_rough = 0.50f;
      break;
    }
  }

  // Add 3-ply helical twist micro-gradient (Gaussian band-limited).
  const float sgn = yarn_along_v ? 1.0f : -1.0f;
  const PlyTwist ply = eval_ply_twist(ply_s_along, ply_s_cross, ply_pitch, yarn_rad, 0.7f, fp, twist_str);
  grad_u += (yarn_along_v ? ply.grad_cross : ply.grad_along) * w_sc;
  grad_v += (yarn_along_v ? ply.grad_along : ply.grad_cross) * w_sc * sgn;

  // Dual-criterion Nyquist analytical band-limiting: fade micro-gradients & albedo toward macro average,
  // preserving crevice-AO mean + Toksvig normal-variance roughness + grazing fuzz sheen (zero moire!).
  const float fade_u = micro_lod_fade(period_u, fp, 0.12f, 0.54f), fade_v = micro_lod_fade(period_v, fp, 0.12f, 0.54f);
  const float fade_dom = std::max(fade_u, fade_v);
  grad_u *= (1.0f - 0.94f * fade_u);
  grad_v *= (1.0f - 0.94f * fade_v);
  col = lerp3(col, macro_col, fade_dom);
  warp_frac = pt_micro_lerp(warp_frac, 0.50f, fade_dom);

  // Secondary band-limited stretched tricot warp-column rib & diagonal locknit grain (~1.55 mm pitch)
  // so macro portraits (`fp ~ 0.20..0.48 mm`) resolve authentic fine woven texture with zero moire.
  float tricot_pore_bias = 0.0f;
  if (p.topology == ClothWeaveTopology::SwimwearLycraTricot) {
    constexpr float kRibU = 0.00155f, kRibV = 0.00130f;
    const float att_ru = 1.0f - micro_lod_fade(kRibU, fp, 0.14f, 0.62f);
    const float att_rv = 1.0f - micro_lod_fade(kRibV, fp, 0.14f, 0.62f);
    const float ph_u = kTwoPi * (u / kRibU);
    const float ph_v = kTwoPi * (v / kRibV);
    const float ph_d = kTwoPi * ((u * 0.85f + v * 0.52f) / 0.00185f);
    const float rib_c = std::cos(ph_u), rib_s = std::sin(ph_u);
    const float crs_c = std::cos(ph_v), crs_s = std::sin(ph_v);
    const float diag_c = std::cos(ph_d), diag_s = std::sin(ph_d);
    const float amp_ru = 0.088f * att_ru * w_sc;
    const float amp_rv = 0.048f * att_rv * w_sc;
    const float amp_d  = 0.036f * std::min(att_ru, att_rv) * w_sc;
    grad_u += (-rib_s * amp_ru - diag_s * amp_d * 0.85f);
    grad_v += (-crs_s * amp_rv - diag_s * amp_d * 0.52f);
    const float grain_l = 0.026f * rib_c * att_ru + 0.014f * crs_c * att_rv + 0.010f * diag_c * std::min(att_ru, att_rv);
    col = col * (1.0f + grain_l);
    tricot_pore_bias = clamp01(0.5f - 0.5f * rib_c) * att_ru * 0.35f;
  }

  const float grad_mag2 = clamp01(grad_u * grad_u + grad_v * grad_v);
  const V3 bump_n = norm3(n - tu * grad_u - tv * grad_v);
  const V3 t_axis = yarn_along_v ? tv : tu;
  const V3 t_yarn = norm3(t_axis - bump_n * dot3(t_axis, bump_n));

  out.ao_crevice = std::clamp(pt_micro_lerp(ao_raw, ao_mean, fade_dom) * ply.ao_mod, 0.28f, 1.0f);
  out.inter_yarn_shadow = std::clamp(pt_micro_lerp(shadow_raw, 0.88f, fade_dom), 0.56f, 1.0f);
  out.height_m = (h_norm - 0.5f) * h_amp_m * (1.0f - fade_dom) + 0.14f * yarn_rad * w_sc;
  out.micro_height_norm = clamp01(pt_micro_lerp(h_norm, 0.55f, fade_dom) - tricot_pore_bias);

  const float ply_tone = pt_micro_lerp(1.0f, 0.95f + 0.10f * ply.ply_hash, 0.7f * (1.0f - fade_dom));
  const float crevice_dye = pt_micro_lerp(0.88f + 0.12f * ao_raw, ao_mean, fade_dom);
  out.albedo = clamp_v3(col * ply_tone * crevice_dye, 0.004f, 0.94f);

  out.roughness = std::clamp(base_rough + 0.14f * fade_dom + 0.07f * grad_mag2, 0.26f, 0.96f);
  out.anisotropy = std::clamp(base_aniso * (1.0f - 0.35f * fade_dom) + 0.16f * grad_mag2, 0.0f, 0.56f);
  out.spec_weight = std::clamp(base_spec * (0.75f + 0.25f * out.ao_crevice), 0.05f, 0.65f);

  const float tip_n = micro_qnoise2(u / 0.00092f + 1.7f, v / 0.00092f + 4.3f) - 0.5f;
  const float tip_att = 1.0f - micro_lod_fade(0.00092f, fp, 0.14f, 0.58f);
  out.fuzz_weight = std::clamp(base_fuzz * fz_sc * (1.0f + 0.16f * fade_dom + 0.22f * tip_n * tip_att), 0.0f, 0.90f);
  out.fuzz_roughness = std::clamp(fuzz_rough, 0.40f, 0.72f);
  out.fuzz_tint = lerp3(fuzz_tint, lerp3(out.albedo, {0.97f, 0.96f, 0.95f}, 0.42f), 0.45f);
  out.warp_fraction = warp_frac;
  out.bump_n = bump_n;
  out.t_yarn = t_yarn;
  return out;
}

/// Universal lockstitch thread, needle-puncture crater & soft transverse seam-pucker evaluator.
inline ClothSeamEval eval_cloth_lockstitch_seam(const ClothSeamInput& in) noexcept {
  using namespace micro_detail;
  ClothSeamEval out{};
  V3 n{}, t_a{}, t_p{};
  ortho_frame(in.n_geom, in.t_along, n, t_a, t_p);
  const V3 tp_proj = in.t_perp - n * dot3(in.t_perp, n) - t_a * dot3(in.t_perp, t_a);
  if (len3(tp_proj) > 1e-4f) t_p = norm3(tp_proj);

  const float st = clamp01(in.strength);
  out.bump_n = n;
  out.albedo = in.base_albedo;
  if (st < 1e-4f) return out;

  const float d = in.d_seam_m, s = in.s_seam_m, fp = std::max(0.0f, in.pixel_footprint_m);
  const float lap_s = (in.lap_side >= 0.0f) ? 1.0f : -1.0f;
  // Lockstitch geometry: 3.8 mm pitch = 3.2 mm twisted thread segment + 0.6 mm gap.
  constexpr float kPitch = 0.0038f, kThreadLen = 0.0032f, kRThr = 0.00022f, kCap = 0.00015f;
  const float k_idx = std::floor(s / kPitch);
  const float s_loc = s - k_idx * kPitch, s_c = 0.5f * kPitch;
  const float dist_end = 0.5f * kThreadLen - std::fabs(s_loc - s_c);
  const float att_st = micro_lod_fade(kPitch, fp, 0.12f, 0.54f), att_fine = 1.0f - att_st;
  const float att_ply = att_fine * micro_lod_atten(0.00105f, fp, 1.0f);

  const float h_off = (micro_hash_u32(static_cast<int32_t>(k_idx), 3) - 0.5f) * 0.00007f;
  const float h_cant = (micro_hash_u32(static_cast<int32_t>(k_idx), 7) - 0.5f) * 0.00008f;
  const float h_ao = 0.92f + 0.08f * micro_hash_u32(static_cast<int32_t>(k_idx), 13);

  // Diagonal cant across the 3.2 mm thread + full-length rounded-cap cylinder.
  const float d_thr = d - (h_off + ((s_loc - s_c) / kThreadLen) * 0.00034f + h_cant);
  const float xn = d_thr / kRThr, xc = clamp01(std::fabs(xn));
  const float cy_sum = std::max(0.04f, 1.0f - xc);
  const float w_x = clamp01((dist_end + kCap) / (2.0f * kCap));
  const float axial_round = w_x * w_x * (3.0f - 2.0f * w_x);
  const float dax_ddist = 6.0f * w_x * (1.0f - w_x) / (2.0f * kCap);
  const float cyl = std::sqrt(std::max(0.0f, cy_sum * (1.0f + xc))), thr_prof = axial_round * cyl;
  const float thr_mask_fine = smoothstep01(0.14f, 0.52f, thr_prof) * h_ao * att_fine;
  const float thr_cont = 0.842f * std::exp(-0.5f * (d / 0.00034f) * (d / 0.00034f));
  const float thread_mask = clamp01(thr_mask_fine + thr_cont * att_st);

  // 3-ply twisted lockstitch thread cylindrical gradient + rounded end-caps.
  const float twist_xn = kTwoPi * (s_loc / 0.00105f) + k_idx * 1.9f + 1.4f * xn;
  const float grad_thr_perp = (-xn / std::max(0.35f, cyl)) * 0.82f * axial_round * att_ply;
  const float grad_thr_along = -std::sin(twist_xn) * kTwoPi * 0.22f * (0.30f + 0.70f * cyl) * axial_round * att_ply;
  const float grad_thr_end = ((s_loc >= s_c) ? -1.0f : 1.0f) * dax_ddist * kRThr * cyl * 0.85f * att_fine;
  const float twist_tone = 1.0f + 0.16f * std::cos(twist_xn) * att_fine;

  // Dark needle-puncture dimple craters at stitch entry/exit points (lateral +/-0.36 mm).
  auto wrap_pitch = [](float ds) noexcept { return ds - kPitch * std::floor(ds / kPitch + 0.5f); };
  const float ds1 = wrap_pitch(s_loc - 0.00006f), dd1 = d - 0.00036f;
  const float ds2 = wrap_pitch(s_loc - 0.00374f), dd2 = d + 0.00036f;
  constexpr float kPuncSig = 0.00038f, kInvPs2 = 1.0f / (kPuncSig * kPuncSig), kCraterH = 0.23e-3f;
  const float c1 = std::exp(-0.5f * (ds1 * ds1 + dd1 * dd1) * kInvPs2);
  const float c2 = std::exp(-0.5f * (ds2 * ds2 + dd2 * dd2) * kInvPs2);
  const float punc_h = -kCraterH * att_fine * (c1 + c2);
  const float grad_punc_perp = kCraterH * kInvPs2 * att_fine * (dd1 * c1 + dd2 * c2);
  const float grad_punc_along = -kCraterH * kInvPs2 * att_fine * (ds1 * c1 + ds2 * c2);
  const float ao_punc = clamp01(1.0f - 0.42f * att_fine * (c1 + c2));

  // Soft lapped-hem step & localized recessed seam groove (balanced shading across hem).
  const float lap_coord = d * lap_s, lap_tanh = std::tanh(lap_coord / 0.0034f);
  const float lap_h = 0.00009f * lap_tanh;
  const float grad_lap = (0.00009f / 0.0034f) * (1.0f - lap_tanh * lap_tanh) * lap_s;
  const float groove = std::exp(-0.5f * (d / 0.00075f) * (d / 0.00075f));
  const float groove_h = -0.00008f * groove;
  const float grad_groove = (0.00008f / 0.00075f) * (d / 0.00075f) * groove;
  const float lap_shadow = 1.0f - 0.14f * std::exp(-0.5f * (d / 0.0010f) * (d / 0.0010f)) * smoothstep01(-0.0014f, 0.0014f, lap_coord);

  // Gentle organic transverse seam-pucker ripples radiating ~10-15 mm into adjacent fabric.
  float grad_puck_perp = 0.0f, grad_puck_along = 0.0f, h_pucker = 0.0f, pucker_mask = 0.0f;
  if (in.enable_pucker) {
    const float ad = std::fabs(d), env_p = std::exp(-0.42f * std::pow(ad / 0.0115f, 1.65f));
    const float denv_dd = env_p * (-0.42f * 1.65f * std::pow(std::max(1e-7f, ad / 0.0115f), 0.65f) / 0.0115f) * ((d >= 0.0f) ? 1.0f : -1.0f);
    const float n1 = micro_qnoise2(s * 95.0f + 2.3f, 0.7f) - 0.5f;
    const float att_ps = 1.0f - micro_lod_fade(0.0048f, fp, 0.12f, 0.54f), att_pl = 1.0f - micro_lod_fade(0.0165f, fp, 0.12f, 0.54f);
    const float k_pl = 340.0f, a_pl = 0.042e-3f * att_pl, a_ps = 0.022e-3f * att_ps;
    const float c_pl = std::cos(s * k_pl + n1 * 3.2f), s_pl = std::sin(s * k_pl + n1 * 3.2f);
    const float w_ps = kTwoPi * s / 0.0048f;
    h_pucker = env_p * (a_pl * c_pl + a_ps * std::cos(w_ps));
    grad_puck_perp = denv_dd * (a_pl * c_pl + a_ps * std::cos(w_ps));
    grad_puck_along = env_p * (-a_pl * k_pl * s_pl - a_ps * (kTwoPi / 0.0048f) * std::sin(w_ps));
    pucker_mask = clamp01(env_p * (0.5f + 0.5f * c_pl));
  }

  const float thread_h = 0.32e-3f * thr_prof * att_fine;
  const float grad_perp = grad_thr_perp + grad_punc_perp + grad_lap + grad_groove + grad_puck_perp;
  const float grad_along = grad_thr_along + grad_thr_end + grad_punc_along + grad_puck_along;
  out.bump_n = norm3(n - t_p * (st * grad_perp) - t_a * (st * grad_along));
  out.height_m = st * (thread_h + punc_h + lap_h + groove_h + h_pucker);
  out.ao = std::clamp(pt_micro_lerp(1.0f, ao_punc * lap_shadow * (1.0f - 0.12f * groove), st), 0.35f, 1.0f);
  out.thread_mask = thread_mask * st;
  out.pucker_mask = pucker_mask * st;

  out.albedo = clamp_v3(lerp3(in.base_albedo, in.thread_color * twist_tone, out.thread_mask) * out.ao, 0.008f, 0.94f);
  out.roughness_delta = -0.16f * out.thread_mask;
  out.spec_delta = 0.22f * out.thread_mask;
  return out;
}

/// Twin-needle swimwear flat-lock coverstitch border evaluator (parallel 2.1 mm stitch rows +
/// delicate interlocking looper cross-threads, Nyquist band-limited with zero moire).
struct SwimwearCoverstitchEval {
  float grad_u = 0.0f;
  float grad_v = 0.0f;
  float stitch_mask = 0.0f;
  float groove_ao = 1.0f;
  float sheen_boost = 0.0f;
};

inline SwimwearCoverstitchEval eval_swimwear_flatlock_coverstitch(
    float u_m, float v_m, float band_01, float pixel_footprint_m) noexcept {
  using namespace micro_detail;
  SwimwearCoverstitchEval out{};
  const float bw = clamp01(band_01);
  if (bw < 1e-3f) return out;

  const float fp = std::max(0.0f, pixel_footprint_m);
  // Twin parallel needle rows (2.1 mm lateral spacing) + 2.6 mm longitudinal stitch pitch
  constexpr float kRowSpan = 0.0021f;
  constexpr float kStPitch = 0.0026f;
  const float att_row = 1.0f - micro_lod_fade(kRowSpan, fp, 0.14f, 0.65f);
  const float att_st  = 1.0f - micro_lod_fade(kStPitch, fp, 0.14f, 0.62f);

  const float ru = u_m / kRowSpan;
  const float fu = ru - std::floor(ru + 0.5f);  // [-0.5..0.5] across needle-row pair
  const float d_n1 = fu - 0.28f;
  const float d_n2 = fu + 0.28f;
  const float g_n1 = std::exp(-0.5f * (d_n1 / 0.095f) * (d_n1 / 0.095f));
  const float g_n2 = std::exp(-0.5f * (d_n2 / 0.095f) * (d_n2 / 0.095f));

  const float sv = v_m / kStPitch;
  const float dash_c = std::cos(kTwoPi * sv);
  const float dash_s = std::sin(kTwoPi * sv);
  const float dash = smoothstep01(-0.15f, 0.72f, dash_c);
  const float looper_z = std::cos(kTwoPi * (sv + fu * 1.4f));
  const float looper = smoothstep01(0.20f, 0.85f, looper_z) * smoothstep01(0.32f, 0.08f, std::fabs(fu));

  const float needle_mask = (g_n1 + g_n2) * (0.28f + 0.72f * dash) * att_row;
  const float looper_mask = 0.32f * looper * att_st;
  const float mask = clamp01((needle_mask + looper_mask) * bw);

  // Cylindrical raised polyester thread cross-section + delicate stitch puncture dimples
  const float dg_u = (-d_n1 * g_n1 - d_n2 * g_n2) * (1.0f / (0.095f * 0.095f)) * 0.011f * (0.28f + 0.72f * dash) * att_row;
  const float dg_v = (-dash_s * 0.075f * (g_n1 + g_n2) - std::sin(kTwoPi * (sv + fu * 1.4f)) * 0.025f) * att_st;

  out.grad_u = dg_u * bw;
  out.grad_v = dg_v * bw;
  out.stitch_mask = mask;
  out.groove_ao = std::clamp(1.0f - bw * (0.036f * (g_n1 + g_n2) * (1.0f - 0.55f * dash) * att_row + 0.018f), 0.90f, 1.0f);
  out.sheen_boost = mask * 0.14f;
  return out;
}

/// Applies an evaluated lockstitch seam onto an existing `SurfaceProps`.
inline void apply_cloth_seam_to_surface(const ClothSeamEval& se, SurfaceProps& sp) noexcept {
  sp.bump_n = se.bump_n;
  sp.albedo = clamp_v3(se.albedo, 0.004f, 0.95f);
  sp.roughness = std::clamp(sp.roughness + se.roughness_delta, 0.22f, 0.96f);
  sp.spec_weight = std::clamp(sp.spec_weight + se.spec_delta, 0.04f, 0.68f);
}

/// Applies yarn-level micro-evaluation onto an existing `SurfaceProps`.
inline void apply_cloth_microyarn_to_surface(const ClothMicroYarnEval& ce, SurfaceProps& sp) noexcept {
  sp.cls = BsdfClass::ClothCharlie;
  sp.bump_n = ce.bump_n;
  sp.tangent = ce.t_yarn;
  sp.albedo = ce.albedo;
  sp.roughness = ce.roughness;
  sp.anisotropy = ce.anisotropy;
  sp.spec_weight = ce.spec_weight;
  sp.sheen_weight = ce.fuzz_weight;
  sp.sheen_tint = ce.fuzz_tint;
  sp.ior = 1.46f;
}

}  // namespace bs::render::pt
