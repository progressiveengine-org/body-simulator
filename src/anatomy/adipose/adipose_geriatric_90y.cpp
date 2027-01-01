// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Continuous 22 -> 95y geriatric torso, limbs, bony-relief, and sarcopenia engine.
 * Calibrated 1:1 against clinical ~90-year-old female photographic morphometry while preserving
 * exact 0.0000 mm youth baseline on clean-slate 3D scans (`age <= 25y`), exact 0.0000 mm cuff
 * registration (neck collar, wrists, ankles), and exact 0.0000 mm bilateral L/R symmetry.
 */
#include "anatomy/adipose/adipose_geriatric_90y.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::anatomy {
namespace adipose_detail {
namespace {

inline float sqf(float v) noexcept { return v * v; }

// Bilaterally symmetric live centerlines & cuff bounds measured directly from `pts_sat`.
struct LiveBodyCenterlines {
  static constexpr int kTorBins = 25;
  static constexpr float kTorYLo = 0.78f;
  static constexpr float kTorYHi = 1.48f;
  static constexpr int kArmBins = 19;
  static constexpr float kArmYLo = 0.86f;
  static constexpr float kArmYHi = 1.41f;
  static constexpr int kLegBins = 25;
  static constexpr float kLegYLo = 0.10f;
  static constexpr float kLegYHi = 0.82f;

  std::array<float, kTorBins> tor_cz{};
  std::array<float, kArmBins> arm_cx{};
  std::array<float, kArmBins> arm_cz{};
  std::array<float, kLegBins> leg_cx{};
  std::array<float, kLegBins> leg_cz{};
  float yn_neck_cuff_min = 1.472f;
  float yn_wrist_cuff_max = 0.885f;
  float yn_ankle_cuff_max = 0.120f;

  template <int N>
  static void fill_and_smooth(std::array<float, N>& vals, const std::array<int, N>& cnts, float fb) noexcept {
    int fv = -1;
    for (int k = 0; k < N; ++k) {
      if (cnts[static_cast<size_t>(k)] >= 4) { fv = k; break; }
    }
    if (fv < 0) { vals.fill(fb); return; }
    for (int k = 0; k < fv; ++k) vals[static_cast<size_t>(k)] = vals[static_cast<size_t>(fv)];
    for (int k = fv + 1; k < N; ++k) {
      if (cnts[static_cast<size_t>(k)] < 4) vals[static_cast<size_t>(k)] = vals[static_cast<size_t>(k - 1)];
    }
    for (int k = N - 2; k >= 0; --k) {
      if (cnts[static_cast<size_t>(k)] < 4) vals[static_cast<size_t>(k)] = vals[static_cast<size_t>(k + 1)];
    }
    for (int sm = 0; sm < 2; ++sm) {
      auto nxt = vals;
      for (int k = 1; k + 1 < N; ++k) {
        const size_t ku = static_cast<size_t>(k);
        nxt[ku] = 0.25f * vals[ku - 1u] + 0.50f * vals[ku] + 0.25f * vals[ku + 1u];
      }
      vals = nxt;
    }
  }

  template <int N>
  static float sample(const std::array<float, N>& vals, float y0, float y1, float yn) noexcept {
    const float f = std::clamp((yn - y0) / std::max(1e-4f, y1 - y0) * static_cast<float>(N - 1),
                               0.0f, static_cast<float>(N - 1) - 1e-4f);
    const size_t k0 = static_cast<size_t>(std::floor(f));
    const float t = f - static_cast<float>(k0);
    return vals[k0] * (1.0f - t) + vals[k0 + 1u] * t;
  }

  float tor_cz_at(float yn) const noexcept { return sample<kTorBins>(tor_cz, kTorYLo, kTorYHi, yn); }
  void arm_at(float yn, float& cx, float& cz) const noexcept {
    cx = sample<kArmBins>(arm_cx, kArmYLo, kArmYHi, yn);
    cz = sample<kArmBins>(arm_cz, kArmYLo, kArmYHi, yn);
  }
  void leg_at(float yn, float& cx, float& cz) const noexcept {
    cx = sample<kLegBins>(leg_cx, kLegYLo, kLegYHi, yn);
    cz = sample<kLegBins>(leg_cz, kLegYLo, kLegYHi, yn);
  }
};

struct VertexEvalCtx {
  uint8_t pr = 0u;
  float yn = 0.0f;
  float axn = 0.0f;
  float zn = 0.0f;
  float z_rel = 0.0f;
  float sgn = 1.0f;
  V3 n{};
  float neck_safe = 1.0f;
  float wrist_safe = 1.0f;
  float ankle_safe = 1.0f;
  float y_clav_base = 1.414f;
  float breast_guard = 0.0f;
  float mid_w = 0.0f;
  float ger_w = 0.0f;
  float sen_w = 0.0f;
  bool is_male = false;
  bool is_clean_slate = false;
  float dx = 0.0f;
  float dy = 0.0f;
  float dz = 0.0f;
  float ao_add = 0.0f;
  float fold_w = 0.0f;
};

LiveBodyCenterlines build_live_centerlines(
    const std::vector<V3>& pts_sat,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    float inv_sc) {
  LiveBodyCenterlines cl{};
  std::array<float, LiveBodyCenterlines::kTorBins> tz_lo{}, tz_hi{};
  std::array<int, LiveBodyCenterlines::kTorBins> t_cnt{};
  tz_lo.fill(1e6f);
  tz_hi.fill(-1e6f);
  std::array<float, LiveBodyCenterlines::kArmBins> ax_s{}, az_s{};
  std::array<int, LiveBodyCenterlines::kArmBins> a_cnt{};
  std::array<float, LiveBodyCenterlines::kLegBins> lx_s{}, lz_s{};
  std::array<int, LiveBodyCenterlines::kLegBins> l_cnt{};
  float neck_min = 1e6f, wrist_max = -1e6f, ankle_max = -1e6f;

  auto bin_of = [](float y, float y0, float y1, int n) noexcept -> size_t {
    const float fk = (y - y0) / (y1 - y0) * static_cast<float>(n - 1);
    return static_cast<size_t>(std::clamp(static_cast<int>(std::lround(fk)), 0, n - 1));
  };

  for (size_t i = 0u; i < pts_sat.size(); ++i) {
    const uint8_t pr = pr_clean[i];
    const float yn = pts_sat[i].y * inv_sc;
    const float axn = std::fabs(pts_sat[i].x) * inv_sc;
    const float zn = pts_sat[i].z * inv_sc;
    if (is_cuff[i]) {
      if (pr == 0u && yn > 1.35f) neck_min = std::min(neck_min, yn);
      if ((pr == 1u || pr == 2u) && yn < 1.05f) wrist_max = std::max(wrist_max, yn);
      if ((pr == 3u || pr == 4u) && yn < 0.25f) ankle_max = std::max(ankle_max, yn);
    }
    if (pr == 0u && yn >= 0.76f && yn <= 1.50f) {
      const size_t ku = bin_of(yn, LiveBodyCenterlines::kTorYLo, LiveBodyCenterlines::kTorYHi, LiveBodyCenterlines::kTorBins);
      tz_lo[ku] = std::min(tz_lo[ku], zn);
      tz_hi[ku] = std::max(tz_hi[ku], zn);
      ++t_cnt[ku];
    } else if (((pr == 1u || pr == 2u) || (pr == 0u && axn > 0.145f && yn >= 1.24f)) &&
               yn >= 0.84f && yn <= 1.415f) {
      const size_t ku = bin_of(yn, LiveBodyCenterlines::kArmYLo, LiveBodyCenterlines::kArmYHi, LiveBodyCenterlines::kArmBins);
      ax_s[ku] += axn;
      az_s[ku] += zn;
      ++a_cnt[ku];
    } else if ((pr == 3u || pr == 4u) && yn >= 0.08f && yn <= 0.84f) {
      const size_t ku = bin_of(yn, LiveBodyCenterlines::kLegYLo, LiveBodyCenterlines::kLegYHi, LiveBodyCenterlines::kLegBins);
      lx_s[ku] += axn;
      lz_s[ku] += zn;
      ++l_cnt[ku];
    }
  }
  if (neck_min < 1e5f) cl.yn_neck_cuff_min = neck_min;
  if (wrist_max > -1e5f) cl.yn_wrist_cuff_max = wrist_max;
  if (ankle_max > -1e5f) cl.yn_ankle_cuff_max = ankle_max;

  for (size_t k = 0u; k < LiveBodyCenterlines::kTorBins; ++k) {
    if (t_cnt[k] >= 4) cl.tor_cz[k] = 0.5f * (tz_lo[k] + tz_hi[k]);
  }
  for (size_t k = 0u; k < LiveBodyCenterlines::kArmBins; ++k) {
    if (a_cnt[k] >= 4) {
      const float ic = 1.0f / static_cast<float>(a_cnt[k]);
      cl.arm_cx[k] = ax_s[k] * ic;
      cl.arm_cz[k] = az_s[k] * ic;
    }
  }
  for (size_t k = 0u; k < LiveBodyCenterlines::kLegBins; ++k) {
    if (l_cnt[k] >= 4) {
      const float ic = 1.0f / static_cast<float>(l_cnt[k]);
      cl.leg_cx[k] = lx_s[k] * ic;
      cl.leg_cz[k] = lz_s[k] * ic;
    }
  }
  LiveBodyCenterlines::fill_and_smooth<LiveBodyCenterlines::kTorBins>(cl.tor_cz, t_cnt, 0.0f);
  LiveBodyCenterlines::fill_and_smooth<LiveBodyCenterlines::kArmBins>(cl.arm_cx, a_cnt, 0.195f);
  LiveBodyCenterlines::fill_and_smooth<LiveBodyCenterlines::kArmBins>(cl.arm_cz, a_cnt, -0.02f);
  LiveBodyCenterlines::fill_and_smooth<LiveBodyCenterlines::kLegBins>(cl.leg_cx, l_cnt, 0.085f);
  LiveBodyCenterlines::fill_and_smooth<LiveBodyCenterlines::kLegBins>(cl.leg_cz, l_cnt, 0.0f);
  return cl;
}

// Excess BF% & SMMI deviations on clean-slate 3D bodies without disturbing default 22y baseline
// or double-counting natural age-related BF/SMMI drift across 22 -> 90y.
void compute_clean_slate_metabolic_excess(
    const Geriatric90yBodyParams& params, float& bf_ex, float& smmi_ex) noexcept {
  bf_ex = 0.0f;
  smmi_ex = 0.0f;
  if (!params.is_clean_slate_3d) return;
  const float age = std::clamp(params.age_years, 18.0f, 95.0f);
  const float bf_exp = 0.20064f + ((age > 25.0f) ? (age - 25.0f) * 0.0012f : 0.0f);
  const float smmi_exp = 7.3025f - ((age > 40.0f) ? (age - 40.0f) * 0.017f : 0.0f);
  if (params.has_explicit_bf_override) {
    bf_ex = params.effective_bf - bf_exp;
  } else {
    const float bf_hi = std::max(0.235f, bf_exp + 0.012f);
    if (params.effective_bf > bf_hi) bf_ex = params.effective_bf - bf_hi;
    else if (params.effective_bf < 0.194f) bf_ex = params.effective_bf - 0.194f;
  }
  const float smmi_lo = std::min(7.20f, smmi_exp - 0.15f);
  if (params.smmi > 8.50f) smmi_ex = params.smmi - 8.50f;
  else if (params.smmi < smmi_lo) smmi_ex = params.smmi - smmi_lo;
}

// Female breast-core guard mask (`1.0` inside active breast attachment, `0.0` above `yn >= 1.308`,
// along midline sternum, and across lateral ribcage) so mammary ptosis layers without conflict.
inline float eval_female_breast_core_guard(
    float yn, float axn, float z_rel, float nz, bool is_male) noexcept {
  if (is_male) return 0.0f;
  return smoothstep01(1.125f, 1.168f, yn) * (1.0f - smoothstep01(1.272f, 1.308f, yn)) *
         smoothstep01(0.024f, 0.048f, axn) * (1.0f - smoothstep01(0.125f, 0.152f, axn)) *
         smoothstep01(0.024f, 0.064f, z_rel) * smoothstep01(0.08f, 0.42f, nz);
}

// Feature 2: Upper thorax fat loss, sharp clavicles/acromion, deep supra/infraclavicular fossae,
// continuous C2 deltoid-to-humerus sarcopenia taper across pr == 0, 1, 2 (zero shoulder seam shelf!),
// thoracic kyphotic dorsal hump (T3-T8), winged medial scapulae & spinous processes (#01/#04/#05/#16/#18).
void eval_upper_thorax_and_back_90y(VertexEvalCtx& v, const LiveBodyCenterlines& cl) noexcept {
  const float g = 0.55f * v.ger_w + 0.45f * v.sen_w;

  // 2A. Shared angular bony acromion tip & continuous C2 deltoid-to-upper-arm sarcopenic taper
  //     evaluated IDENTICALLY across pr == 0, 1, 2 -> exact 0.000 mm step at the shoulder/arm seam!
  if (v.yn > 1.280f && v.yn < 1.455f && v.axn > 0.118f && v.axn < 0.235f && v.neck_safe > 1e-4f) {
    const float y_acr = v.y_clav_base - 0.028f;
    const float acr_tip = std::exp(-sqf((v.axn - 0.174f) / 0.025f)) *
                          std::exp(-sqf((v.yn - y_acr) / 0.022f)) *
                          smoothstep01(-0.08f, 0.55f, v.n.y) * v.neck_safe;
    v.dy += 0.0028f * acr_tip * g;
    v.dx += v.sgn * (0.0018f * acr_tip) * g;
  }
  // Unified C2 deltoid cap + upper-arm shaft sarcopenia (55-65 mm continuous slender arm from
  // acromion to elbow, zero horizontal notch/step at yn = 1.26..1.31!)
  if (v.yn > 1.085f && v.yn < 1.390f && v.axn > 0.138f && v.neck_safe > 1e-4f && v.wrist_safe > 1e-4f) {
    float cx_a = 0.0f, cz_a = 0.0f;
    cl.arm_at(v.yn, cx_a, cz_a);
    const float u_lat = v.axn - cx_a;
    const float v_ant = v.zn - cz_a;
    const float r_loc = std::max(0.018f, std::hypot(u_lat, v_ant));
    const float inv_r = 1.0f / r_loc;
    const float u_hat = u_lat * inv_r;
    const float v_hat = v_ant * inv_r;
    const float w_lat = clamp01(u_hat);
    const float w_med = clamp01(-u_hat);
    const float w_ant = clamp01(v_hat);
    const float w_pos = clamp01(-v_hat);

    // Smooth spatial gate clearing lateral ribcage & deep axillary vault identically on pr == 0, 1, 2
    const float outer_arm_x = smoothstep01(0.142f, 0.174f, v.axn);
    const float ua_y = smoothstep01(1.095f, 1.152f, v.yn) * (1.0f - smoothstep01(1.318f, 1.382f, v.yn));
    const float lat_ap = 0.42f + 0.58f * clamp01(w_lat + 0.55f * w_ant + 0.55f * w_pos);
    // Keep medial upper-arm slimming strictly below the axillary fold (yn <= 1.245) to avoid vault pinch
    const float med_low = w_med * smoothstep01(1.098f, 1.148f, v.yn) * (1.0f - smoothstep01(1.192f, 1.248f, v.yn));
    const float dr_ua = std::max(
        (-0.0056f * ua_y * lat_ap * outer_arm_x - 0.0038f * med_low * smoothstep01(0.138f, 0.156f, v.axn)) *
            g * v.neck_safe * v.wrist_safe,
        -0.28f * r_loc);
    v.dx += v.sgn * u_hat * dr_ua;
    v.dz += v_hat * dr_ua;
    // Gentle polish across the deltoid-to-humerus transition band (unified manifold smooths across seam!)
    const float trans_w = smoothstep01(1.205f, 1.245f, v.yn) * (1.0f - smoothstep01(1.320f, 1.365f, v.yn)) * outer_arm_x;
    v.fold_w = std::max(v.fold_w, 0.62f * trans_w * g);
  }
  if (v.pr != 0u) return;

  // 2B. Anterior upper chest, clavicles, fossae, bony manubrium/sternum & upper/lateral ribs (#04/#05/#12/#18)
  if (v.yn > 1.080f && v.yn < 1.468f && v.z_rel > -0.020f && v.neck_safe > 1e-4f) {
    const float ant_w = smoothstep01(-0.012f, 0.032f, v.z_rel) * smoothstep01(0.08f, 0.48f, v.n.z) * v.neck_safe;
    const float y_clav = v.y_clav_base + 0.014f * smoothstep01(0.022f, 0.132f, v.axn);
    const float seam_med = 1.0f - smoothstep01(0.095f, 0.124f, v.axn);

    if (v.yn > 1.250f) {
      const float sup_x = smoothstep01(0.024f, 0.048f, v.axn) * (1.0f - smoothstep01(0.102f, 0.128f, v.axn));
      const float sup_fossa = std::exp(-sqf((v.yn - (y_clav + 0.021f)) / 0.015f)) * sup_x *
                              smoothstep01(-0.022f, 0.022f, v.z_rel) * v.neck_safe;
      const float jug_notch = std::exp(-sqf((v.yn - v.y_clav_base) / 0.016f)) *
                              std::exp(-sqf(v.axn / 0.022f)) * ant_w;
      const float clav_x = smoothstep01(0.016f, 0.034f, v.axn) * (1.0f - smoothstep01(0.122f, 0.150f, v.axn));
      const float clav_ridge = std::exp(-sqf((v.yn - y_clav) / 0.0095f)) * clav_x * ant_w;
      const float sc_knob = std::exp(-sqf((v.yn - (v.y_clav_base + 0.002f)) / 0.012f)) *
                            std::exp(-sqf((v.axn - 0.024f) / 0.012f)) * ant_w;
      const float scm_x = 0.017f + 0.024f * clamp01((v.yn - v.y_clav_base) / 0.058f);
      const float scm_cord = std::exp(-sqf((v.axn - scm_x) / 0.011f)) *
                             smoothstep01(v.y_clav_base - 0.004f, v.y_clav_base + 0.012f, v.yn) * ant_w;
      // Lower anterior neck platysmal band continuation & inter-cord hollows (strictly neck_safe gated!)
      const float plat_env = smoothstep01(v.y_clav_base - 0.004f, v.y_clav_base + 0.012f, v.yn) *
                             (1.0f - smoothstep01(0.042f, 0.062f, v.axn)) * ant_w;
      const float y_pn = clamp01((v.yn - v.y_clav_base) / std::max(0.030f, cl.yn_neck_cuff_min - v.y_clav_base));
      const float p_cord1 = std::exp(-sqf((v.axn - (0.0148f - 0.0024f * y_pn)) / 0.0046f)) * plat_env;
      const float p_cord2 = std::exp(-sqf((v.axn - (0.0280f + 0.0032f * y_pn)) / 0.0048f)) * plat_env;
      const float p_mid_tr = std::exp(-sqf(v.axn / 0.0064f)) * plat_env;
      const float p_lat_tr = std::exp(-sqf((v.axn - 0.0212f) / 0.0046f)) * plat_env;
      const float inf_fossa = std::exp(-sqf((v.yn - (y_clav - 0.032f)) / 0.025f)) *
                              smoothstep01(0.016f, 0.044f, v.axn) * seam_med * ant_w;
      const float up_flat = smoothstep01(1.278f, 1.320f, v.yn) *
                            (1.0f - smoothstep01(y_clav - 0.012f, y_clav + 0.006f, v.yn)) *
                            seam_med * ant_w;
      const float manub = std::exp(-sqf((v.yn - (v.y_clav_base - 0.048f)) / 0.038f)) *
                          std::exp(-sqf(v.axn / 0.046f)) * ant_w;
      const float rib_e = smoothstep01(1.280f, 1.312f, v.yn) * (1.0f - smoothstep01(1.375f, 1.402f, v.yn)) *
                          smoothstep01(0.024f, 0.052f, v.axn) * seam_med * ant_w;
      const float rib_w = std::cos((v.yn - 1.300f + 0.16f * v.axn) * 215.0f) * 0.0014f * rib_e;

      const float dz_up = (-0.0088f * sup_fossa - 0.0056f * jug_notch +
                           0.0039f * clav_ridge + 0.0020f * sc_knob + 0.0016f * scm_cord +
                           0.0032f * p_cord1 + 0.0023f * p_cord2 - 0.0024f * p_mid_tr - 0.0018f * p_lat_tr -
                           0.0088f * inf_fossa - 0.0074f * up_flat - 0.0046f * manub + rib_w) * g -
                          (0.0024f * inf_fossa + 0.0022f * up_flat) * v.mid_w;
      v.dz += dz_up * (1.0f - 0.90f * v.breast_guard);
      v.dy += (-0.0022f * sup_fossa + 0.0012f * clav_ridge) * g;
      v.ao_add += (0.17f * sup_fossa + 0.16f * jug_notch + 0.11f * inf_fossa +
                   0.12f * p_mid_tr + 0.09f * p_lat_tr) * g;
    }
    if (v.yn > 1.080f && v.yn < 1.320f) {
      const float stern_val = smoothstep01(1.115f, 1.165f, v.yn) *
                              (1.0f - smoothstep01(1.275f, 1.318f, v.yn)) *
                              std::exp(-sqf(v.axn / 0.032f)) * ant_w;
      const float epig_h = std::exp(-sqf((v.yn - 1.135f) / 0.034f)) *
                           std::exp(-sqf(v.axn / 0.052f)) * ant_w;
      const float lat_rib_e = smoothstep01(1.090f, 1.145f, v.yn) *
                              (1.0f - smoothstep01(1.225f, 1.275f, v.yn)) *
                              smoothstep01(0.095f, 0.125f, v.axn) * (1.0f - smoothstep01(0.130f, 0.155f, v.axn)) *
                              (1.0f - v.breast_guard) * smoothstep01(-0.025f, 0.025f, v.z_rel);
      const float lat_rib_w = std::cos((v.yn - 1.115f + 0.22f * v.axn) * 205.0f) * 0.0011f * lat_rib_e;
      v.dz += (-0.0052f * stern_val - 0.0054f * epig_h) * g * (1.0f - v.breast_guard) + lat_rib_w * 0.45f * v.sen_w;
      v.dx += v.sgn * lat_rib_w * v.sen_w;
      v.ao_add += (0.09f * stern_val + 0.08f * epig_h) * g;
    }
  }

  // 2C. Posterior back: T3-T8 thoracic kyphotic dorsal hump, winged medial scapulae & spinous ridge (#01/#16)
  if (v.yn > 0.940f && v.yn < 1.455f && v.z_rel < 0.005f) {
    const float post_w = smoothstep01(-0.005f, -0.052f, v.z_rel) * smoothstep01(0.10f, 0.55f, -v.n.z);
    // Taper strictly medial to Torso-Arm seam (axn <= 0.124) & below neck_safe (SmoothOcciput safe!)
    const float back_med = 1.0f - smoothstep01(0.086f, 0.124f, v.axn);
    const float kyph_env = std::exp(-sqf((v.yn - 1.318f) / 0.068f)) * back_med *
                           smoothstep01(-0.010f, -0.055f, v.z_rel) * v.neck_safe;
    const float lumb_fill = std::exp(-sqf((v.yn - 1.055f) / 0.066f)) *
                            (1.0f - smoothstep01(0.088f, 0.132f, v.axn)) * post_w;
    const float spine_env = smoothstep01(0.970f, 1.025f, v.yn) *
                            (1.0f - smoothstep01(1.385f, 1.425f, v.yn)) * post_w * v.neck_safe;
    const float spinous = std::exp(-sqf(v.axn / 0.013f)) * spine_env * (0.82f + 0.18f * std::cos(v.yn * 245.0f));
    const float parasp = std::exp(-sqf((v.axn - 0.038f) / 0.020f)) * spine_env;
    const float scap_med = std::exp(-sqf((v.axn - 0.078f) / 0.019f)) *
                           smoothstep01(1.215f, 1.248f, v.yn) * (1.0f - smoothstep01(1.345f, 1.382f, v.yn)) *
                           post_w * v.neck_safe;
    const float y_sp = 1.330f + 0.040f * clamp01((v.axn - 0.056f) / 0.072f);
    const float scap_sp = std::exp(-sqf((v.yn - y_sp) / 0.014f)) *
                          smoothstep01(0.050f, 0.070f, v.axn) * back_med * post_w * v.neck_safe;
    const float infrascap = std::exp(-sqf((v.axn - 0.082f) / 0.030f)) *
                            std::exp(-sqf((v.yn - 1.182f) / 0.034f)) * post_w;
    const float wing_w = smoothstep01(1.115f, 1.160f, v.yn) * (1.0f - smoothstep01(1.225f, 1.275f, v.yn)) *
                         smoothstep01(0.082f, 0.122f, v.axn) * (1.0f - smoothstep01(0.125f, 0.150f, v.axn)) * post_w;
    const float wing_f = std::sin((v.yn - 1.135f - 0.16f * v.axn) * 88.0f) * 0.0026f * wing_w;

    v.dz += -(0.0165f * v.ger_w + 0.0035f * v.mid_w) * kyph_env -
            (0.0072f * v.ger_w + 0.0020f * v.mid_w) * lumb_fill +
            (-0.0036f * spinous + 0.0046f * parasp - 0.0046f * scap_med -
             0.0030f * scap_sp + 0.0036f * infrascap - wing_f) * g;
    v.dy -= 0.0105f * wing_w * v.sen_w;
    v.ao_add += (0.09f * parasp + 0.08f * infrascap + 0.06f * wing_w) * g;
    v.fold_w = std::max(v.fold_w, (0.38f * wing_w + 0.28f * scap_med) * g);
  }
}

// Feature 3: Sarcopenic forearms, bony elbows & gentle diffeomorphic posterior-medial
// triceps batwing skin/fat laxity pouch (#01, #04, #05, #13, #16).
// Upper-arm & deltoid radial wasting is handled uniformly across pr == 0, 1, 2 in Feature 2A!
void eval_sarcopenic_arms_and_batwing_90y(VertexEvalCtx& v, const LiveBodyCenterlines& cl) noexcept {
  if (v.wrist_safe <= 1e-5f) return;
  float cx_a = 0.0f, cz_a = 0.0f;
  cl.arm_at(v.yn, cx_a, cz_a);
  const float u_lat = v.axn - cx_a;
  const float v_ant = v.zn - cz_a;
  const float r_loc = std::max(0.016f, std::hypot(u_lat, v_ant));
  const float inv_r = 1.0f / r_loc;
  const float u_hat = u_lat * inv_r;
  const float v_hat = v_ant * inv_r;
  const float w_lat = clamp01(u_hat);
  const float w_med = clamp01(-u_hat);
  const float w_ant = clamp01(v_hat);
  const float w_pos = clamp01(-v_hat);
  const float axilla_safe = 1.0f - smoothstep01(1.205f, 1.265f, v.yn) * clamp01(w_med + 0.45f * w_pos);
  const float g = 0.55f * v.ger_w + 0.45f * v.sen_w;

  // Long C2 distal-forearm taper into the wrist cuff prevents any hourglass pinch or flare step above wrist seam!
  const float fore_w = smoothstep01(cl.yn_wrist_cuff_max + 0.018f, 1.002f, v.yn) *
                       (1.0f - smoothstep01(1.045f, 1.092f, v.yn));
  const float olec = std::exp(-sqf((v.yn - 1.078f) / 0.019f)) * std::exp(-sqf(u_lat / 0.016f)) * w_pos;
  const float epi = std::exp(-sqf((v.yn - 1.082f) / 0.023f)) * (w_lat * w_lat + w_med * w_med);
  const float antecub = std::exp(-sqf((v.yn - 1.068f) / 0.021f)) * std::exp(-sqf(u_lat / 0.017f)) * w_ant;
  const float para_ol = std::exp(-sqf((v.yn - 1.082f) / 0.023f)) *
                        std::exp(-sqf((std::fabs(u_lat) - 0.020f) / 0.012f)) * w_pos;

  const float dr_arm = std::max(
      (-0.0046f * fore_w + 0.0022f * olec + 0.0020f * epi - 0.0030f * antecub - 0.0022f * para_ol) *
          g * v.wrist_safe,
      -0.28f * r_loc);
  v.dx += v.sgn * u_hat * dr_arm;
  v.dz += v_hat * dr_arm;
  v.ao_add += (0.08f * antecub + 0.06f * para_ol) * g * v.wrist_safe;
  const float dist_wr_pol = smoothstep01(cl.yn_wrist_cuff_max + 0.008f, cl.yn_wrist_cuff_max + 0.032f, v.yn) *
                            (1.0f - smoothstep01(0.945f, 0.985f, v.yn));
  v.fold_w = std::max(v.fold_w, 0.55f * dist_wr_pol * g * v.wrist_safe);

  // Gentle diffeomorphic rest-pose triceps batwing drape (full live gravity drape layers post-pose
  // in geriatric_ptosis_physics.cpp; wide C2 vertical ramps guarantee 0 inverted triangles!)
  if (v.yn > 1.090f && v.yn < 1.285f) {
    const float w_pm = smoothstep01(-0.05f, 0.78f, -0.86f * v_hat - 0.40f * u_hat);
    const float bat = std::exp(-sqf((v.yn - 1.188f) / 0.056f)) *
                      smoothstep01(1.095f, 1.162f, v.yn) * (1.0f - smoothstep01(1.222f, 1.282f, v.yn)) *
                      w_pm * axilla_safe * v.wrist_safe;
    if (bat > 1e-4f) {
      const float crepe = std::sin((v.yn - 1.16f) * 78.0f + u_lat * 40.0f) * 0.0006f * bat;
      v.dy -= (0.0092f * g + 0.0020f * v.mid_w) * bat;
      v.dz -= (0.0064f * g + 0.0014f * v.mid_w) * bat + crepe * v.sen_w;
      v.ao_add += 0.08f * bat * g;
      v.fold_w = std::max(v.fold_w, bat * g);
    }
  }
}

// Feature 4: Rectangular waist-to-hip shift, prominent ASIS/iliac crests, horizontally hooded
// umbilicus, and thin lax lower-abdominal/flank crepe folds (#04, #05, #12, #13, #18, #21).
void eval_abdomen_waist_and_iliac_90y(VertexEvalCtx& v) noexcept {
  if (v.yn < 0.800f || v.yn > 1.200f) return;
  const float g = 0.55f * v.ger_w + 0.45f * v.sen_w;
  const float ant_w = smoothstep01(-0.005f, 0.048f, v.z_rel) * smoothstep01(0.08f, 0.55f, v.n.z);

  // 4A. Rectangular waist broadening (tapered cleanly below hanging arm at yn >= 1.148 -> positive arm gap!)
  const float arm_clr_y = 1.0f - smoothstep01(1.102f, 1.148f, v.yn);
  const float waist_band = std::exp(-sqf((v.yn - 1.056f) / 0.056f)) * smoothstep01(0.048f, 0.105f, v.axn) * arm_clr_y;
  const float waist_amp = v.is_clean_slate ? 0.0128f : 0.0085f;
  v.dx += v.sgn * (waist_amp * v.ger_w + (v.is_clean_slate ? 0.0040f * v.mid_w : 0.0f)) * waist_band;

  // 4B. Prominent anterior iliac crests / ASIS & oblique inguinal fold
  if (v.yn > 0.830f && v.yn < 1.020f && v.z_rel > -0.010f) {
    const float asis = std::exp(-sqf((v.yn - 0.952f) / 0.019f)) *
                       std::exp(-sqf((v.axn - 0.116f) / 0.024f)) * smoothstep01(-0.005f, 0.042f, v.z_rel);
    const float y_ing = 0.846f + 0.086f * clamp01((v.axn - 0.042f) / 0.078f);
    const float ing = std::exp(-sqf((v.yn - y_ing) / 0.014f)) *
                      smoothstep01(0.036f, 0.055f, v.axn) * (1.0f - smoothstep01(0.112f, 0.138f, v.axn)) * ant_w;
    v.dx += v.sgn * 0.0024f * asis * g;
    v.dz += (0.0036f * asis - 0.0040f * ing) * g;
    v.ao_add += 0.10f * ing * g;
  }

  // 4C. Depressed horizontal-slit umbilicus & overhanging supraumbilical skin hood
  if (v.yn > 0.975f && v.yn < 1.065f && v.axn < 0.055f && ant_w > 1e-4f) {
    const float slit = std::exp(-sqf((v.yn - 1.012f) / 0.011f)) * std::exp(-sqf(v.axn / 0.021f)) * ant_w;
    const float hood = std::exp(-sqf((v.yn - 1.028f) / 0.013f)) * std::exp(-sqf(v.axn / 0.034f)) * ant_w;
    v.dz += (-0.0054f * slit + 0.0028f * hood) * g;
    v.dy -= 0.0048f * hood * g;
    v.ao_add += 0.17f * slit * g;
  }

  // 4D. Thin lax inferior abdominal crepe apron, oblique flank folds & atrophic mons pubis
  if (v.yn > 0.835f && v.yn < 1.135f && v.z_rel > -0.015f) {
    const float abd_e = smoothstep01(0.848f, 0.892f, v.yn) * (1.0f - smoothstep01(1.040f, 1.095f, v.yn)) *
                        (1.0f - smoothstep01(0.105f, 0.155f, v.axn)) * ant_w;
    const float low_lax = std::exp(-sqf((v.yn - 0.935f) / 0.048f)) *
                          (1.0f - smoothstep01(0.088f, 0.140f, v.axn)) * ant_w;
    const float y_arc = v.yn - 0.010f * sqf(v.axn / 0.090f);
    const float f_mid = std::exp(-sqf((y_arc - 0.958f) / 0.014f)) - 0.75f * std::exp(-sqf((y_arc - 0.942f) / 0.012f));
    const float f_low = std::exp(-sqf((y_arc - 0.898f) / 0.014f)) - 0.75f * std::exp(-sqf((y_arc - 0.882f) / 0.012f));
    const float crepe = std::sin((y_arc - 0.910f) * 135.0f) * 0.0011f;

    v.dz += (0.0040f * low_lax) * (0.65f * v.ger_w + 0.35f * v.mid_w) +
            (0.0028f * f_mid + 0.0030f * f_low + crepe) * abd_e * g;
    v.dy -= (0.0115f * g + 0.0030f * v.mid_w) * abd_e * smoothstep01(1.065f, 0.900f, v.yn);
    v.ao_add += (0.08f * std::exp(-sqf((y_arc - 0.942f) / 0.013f)) +
                 0.09f * std::exp(-sqf((y_arc - 0.882f) / 0.013f))) * abd_e * g;
    v.fold_w = std::max(v.fold_w, abd_e * g * 0.85f);

    const float fl_e = smoothstep01(0.955f, 0.995f, v.yn) * (1.0f - smoothstep01(1.075f, 1.115f, v.yn)) *
                       smoothstep01(0.088f, 0.125f, v.axn) * smoothstep01(-0.018f, 0.030f, v.z_rel);
    if (fl_e > 1e-4f) {
      const float fl_w = std::sin((v.yn - 0.985f + 0.24f * v.axn) * 110.0f) * 0.0022f * fl_e;
      v.dx += v.sgn * fl_w * g;
      v.dz += fl_w * 0.55f * g;
      v.dy -= 0.0090f * fl_e * g;
      v.ao_add += 0.06f * fl_e * g;
      v.fold_w = std::max(v.fold_w, fl_e * g * 0.70f);
    }
    if (!v.is_male && v.yn > 0.818f && v.yn < 0.892f && v.axn < 0.072f) {
      const float mons = smoothstep01(0.818f, 0.842f, v.yn) * (1.0f - smoothstep01(0.865f, 0.892f, v.yn)) *
                         (1.0f - smoothstep01(0.032f, 0.072f, v.axn)) * ant_w;
      v.dz -= 0.0062f * mons * g;
      v.dy -= 0.0045f * mons * g;
    }
  }
}

// Feature 5: Atrophic flattened glutes, narrowed lateral hips, deep trochanteric hollows,
// and sagging double subgluteal banana folds (#01, #16). Shared across pr == 0, 3, 4.
void eval_glutes_and_subgluteal_90y(VertexEvalCtx& v) noexcept {
  if (v.yn < 0.695f || v.yn > 1.015f) return;
  const float g = 0.55f * v.ger_w + 0.45f * v.sen_w;

  // 5A. Lateral gynoid hip narrowing & deep lateral trochanteric hollows
  const float hip_lat = std::exp(-sqf((v.yn - 0.865f) / 0.064f)) * smoothstep01(0.105f, 0.152f, v.axn);
  const float troch_h = std::exp(-sqf((v.yn - 0.880f) / 0.036f)) * smoothstep01(0.118f, 0.158f, v.axn) *
                        smoothstep01(0.32f, 0.82f, std::fabs(v.n.x)) * (1.0f - smoothstep01(0.015f, 0.055f, v.z_rel));
  v.dx -= v.sgn * (0.0115f * hip_lat + 0.0068f * troch_h) * g;
  v.ao_add += 0.09f * troch_h * g;

  // 5B. Full-height gluteus maximus posterior flattening + double subgluteal banana folds (#01, #16)
  if (v.z_rel < -0.008f) {
    // Pure spatial posterior mask (no -n.z dependence!) so the vertical intergluteal cleft walls
    // translate coherently with the gluteal cheeks -> 0 cleft spikes & 0 flipped cleft triangles!
    const float post_w = smoothstep01(-0.012f, -0.058f, v.z_rel);
    const float cleft_u = 0.88f + 0.12f * smoothstep01(0.010f, 0.042f, v.axn);
    const float cheek_x = cleft_u * (1.0f - smoothstep01(0.130f, 0.175f, v.axn));

    // Broad gluteal flattening extending down to yn=0.755 so sagging lower skin is already flat (no posterior bubble!)
    const float gl_flat = std::exp(-sqf((v.yn - 0.858f) / 0.074f)) *
                          smoothstep01(0.742f, 0.798f, v.yn) * cheek_x * post_w;
    v.dz += (0.0255f * g + 0.0038f * v.mid_w) * gl_flat;

    const float gl_narrow = smoothstep01(0.760f, 0.818f, v.yn) * (1.0f - smoothstep01(0.925f, 0.975f, v.yn)) *
                            smoothstep01(0.068f, 0.122f, v.axn) * post_w;
    v.dx -= v.sgn * 0.0092f * gl_narrow * g;

    const float gl_sag = smoothstep01(0.718f, 0.780f, v.yn) * (1.0f - smoothstep01(0.860f, 0.935f, v.yn)) *
                         cheek_x * post_w;
    v.dy -= (0.0122f * g + 0.0032f * v.mid_w) * gl_sag;

    // Double subgluteal crease & banana fold curving gently upward laterally (#16)
    const float y_ig = 0.772f + 0.016f * smoothstep01(0.030f, 0.125f, v.axn);
    const float lip1 = std::exp(-sqf((v.yn - (y_ig + 0.016f)) / 0.017f)) * cheek_x * post_w;
    const float cr1  = std::exp(-sqf((v.yn - y_ig) / 0.015f)) * cheek_x * post_w;
    const float lip2 = std::exp(-sqf((v.yn - (y_ig - 0.028f)) / 0.017f)) * cheek_x * post_w;
    const float cr2  = std::exp(-sqf((v.yn - (y_ig - 0.044f)) / 0.015f)) * cheek_x * post_w;
    v.dz += (-0.0034f * lip1 + 0.0046f * cr1 - 0.0028f * lip2 + 0.0030f * cr2) * g;
    v.dy -= (0.0044f * lip1 + 0.0030f * lip2) * v.sen_w;
    v.ao_add += (0.14f * cr1 + 0.10f * cr2) * g;
    v.fold_w = std::max(v.fold_w, std::max(gl_sag, lip1 + lip2) * g * 0.85f);
  }
}

// Feature 6: Sarcopenic thighs (quads/hamstrings wasting, wide medial gap, medial skin curtain),
// bony prominent knees (patella + condyles + cascading suprapatellar shelves), and thin straight
// calves with visible tibial crest & Achilles tendon (#01, #04, #05, #09, #12, #16).
void eval_thighs_knees_calves_90y(VertexEvalCtx& v, const LiveBodyCenterlines& cl) noexcept {
  if (v.ankle_safe <= 1e-5f) return;
  float cx_l = 0.0f, cz_l = 0.0f;
  cl.leg_at(v.yn, cx_l, cz_l);
  const float u_lat = v.axn - cx_l;
  const float v_ant = v.zn - cz_l;
  const float r_loc = std::max(0.018f, std::hypot(u_lat, v_ant));
  const float inv_r = 1.0f / r_loc;
  const float u_hat = u_lat * inv_r;
  const float v_hat = v_ant * inv_r;
  const float w_lat = clamp01(u_hat);
  const float w_med = clamp01(-u_hat);
  const float w_ant = clamp01(v_hat);
  const float w_pos = clamp01(-v_hat);
  const float g = 0.55f * v.ger_w + 0.45f * v.sen_w;
  float dr_leg = 0.0f;

  // 6A. Quadriceps/hamstring/medial wasting (wide medial thigh gap) & medial hanging skin curtain
  if (v.yn > 0.505f && v.yn < 0.776f) {
    const float th_y = smoothstep01(0.508f, 0.568f, v.yn) * (1.0f - smoothstep01(0.718f, 0.774f, v.yn));
    const float dist_b = 0.75f + 0.35f * std::exp(-sqf((v.yn - 0.595f) / 0.068f));
    dr_leg += (-0.0135f * th_y * dist_b * w_ant - 0.0120f * th_y * w_pos -
               0.0092f * th_y * w_lat - 0.0132f * th_y * w_med) * g - 0.0024f * th_y * v.mid_w;

    const float mt = smoothstep01(0.565f, 0.615f, v.yn) * (1.0f - smoothstep01(0.715f, 0.770f, v.yn)) *
                     smoothstep01(0.28f, 0.85f, w_med);
    if (mt > 1e-4f) {
      dr_leg += std::sin((v.yn - 0.620f) * 120.0f + v_ant * 60.0f) * 0.0018f * mt * v.sen_w;
      v.dy -= (0.0130f * g + 0.0026f * v.mid_w) * mt;
      v.ao_add += 0.09f * mt * g;
      v.fold_w = std::max(v.fold_w, mt * g * 0.75f);
    }
  }

  // 6B. Bony prominent knees (natural patella + femoral condyles), popliteal hollow & smooth
  //     diffeomorphic peri-patellar/suprapatellar draping (strictly zero horizontal kneecap cut!)
  if (v.yn > 0.435f && v.yn < 0.605f) {
    const float pat = std::exp(-sqf((v.yn - 0.480f) / 0.026f)) * std::exp(-sqf(u_lat / 0.024f)) *
                      smoothstep01(0.30f, 0.82f, w_ant);
    const float cond = std::exp(-sqf((v.yn - 0.488f) / 0.030f)) *
                       (smoothstep01(0.38f, 0.88f, w_lat) + smoothstep01(0.38f, 0.88f, w_med));
    const float parapat = std::exp(-sqf((v.yn - 0.476f) / 0.024f)) *
                          std::exp(-sqf((std::fabs(u_lat) - 0.030f) / 0.015f)) * smoothstep01(0.18f, 0.72f, w_ant);
    const float pop = std::exp(-sqf((v.yn - 0.486f) / 0.028f)) * std::exp(-sqf(u_lat / 0.020f)) *
                      smoothstep01(0.35f, 0.85f, w_pos);
    const float ham_t = std::exp(-sqf((v.yn - 0.492f) / 0.034f)) *
                        std::exp(-sqf((std::fabs(u_lat) - 0.026f) / 0.010f)) * smoothstep01(0.28f, 0.80f, w_pos);
    dr_leg += (0.0036f * pat + 0.0034f * cond - 0.0026f * parapat - 0.0056f * pop + 0.0024f * ham_t) * g;
    v.ao_add += (0.06f * parapat + 0.11f * pop) * g;

    // Gentle crescentic suprapatellar drape strictly ABOVE the patella cap (`yn in [0.512..0.602]`),
    // keeping |d(dy)/dy| <= 0.15 so anterior knee vertices NEVER pile up into a horizontal crease!
    if (v.yn > 0.510f && v.yn < 0.602f && w_ant > 0.10f) {
      const float sp_e = smoothstep01(0.512f, 0.550f, v.yn) * (1.0f - smoothstep01(0.566f, 0.602f, v.yn)) *
                         smoothstep01(0.14f, 0.64f, w_ant);
      const float y_arc = v.yn + 0.014f * sqf(u_lat / 0.038f);
      const float r1 = std::exp(-sqf((y_arc - 0.542f) / 0.015f));
      const float c1 = std::exp(-sqf((y_arc - 0.526f) / 0.014f));
      const float r2 = std::exp(-sqf((y_arc - 0.568f) / 0.016f));
      const float c2 = std::exp(-sqf((y_arc - 0.554f) / 0.014f));
      dr_leg += (0.0018f * r1 - 0.0011f * c1 + 0.0013f * r2 - 0.0008f * c2) * sp_e * g;
      v.dy -= 0.0036f * sp_e * g;
      v.ao_add += (0.042f * c1 + 0.032f * c2) * sp_e * g;
      v.fold_w = std::max(v.fold_w, sp_e * g * 0.70f);
    }
    // Gentle C2 polish over the bony patella & suprapatellar transition
    const float pat_pol = std::exp(-sqf((v.yn - 0.502f) / 0.038f)) * smoothstep01(0.15f, 0.65f, w_ant);
    v.fold_w = std::max(v.fold_w, 0.55f * pat_pol * g);
  }

  // 6C. Thin straight atrophic calves, visible sharp tibial crest, cord-like Achilles & Kager hollow
  if (v.yn > 0.122f && v.yn < 0.468f) {
    const float calf_y = smoothstep01(0.135f, 0.215f, v.yn) * (1.0f - smoothstep01(0.405f, 0.462f, v.yn));
    const float gastroc = std::exp(-sqf((v.yn - 0.332f) / 0.088f));
    const float post_w = calf_y * (0.45f + 0.55f * gastroc) * w_pos;
    const float ml_w = calf_y * (0.40f + 0.60f * gastroc) * (w_lat + w_med);
    const float shin_e = smoothstep01(0.145f, 0.200f, v.yn) * (1.0f - smoothstep01(0.400f, 0.448f, v.yn));
    const float tib_c = std::exp(-sqf((u_lat + 0.004f) / 0.015f)) * smoothstep01(0.42f, 0.88f, w_ant) * shin_e;
    const float tib_h = std::exp(-sqf((u_lat - 0.022f) / 0.016f)) * smoothstep01(0.18f, 0.72f, w_ant) * shin_e;
    const float ach_e = smoothstep01(0.128f, 0.158f, v.yn) * (1.0f - smoothstep01(0.228f, 0.272f, v.yn));
    const float ach_c = std::exp(-sqf(u_lat / 0.013f)) * smoothstep01(0.48f, 0.90f, w_pos) * ach_e;
    const float kager = std::exp(-sqf((std::fabs(u_lat) - 0.023f) / 0.012f)) *
                        smoothstep01(0.15f, 0.75f, w_pos + 0.45f * (w_lat + w_med)) * ach_e;
    dr_leg += (-0.0148f * post_w - 0.0085f * ml_w + 0.0028f * tib_c - 0.0032f * tib_h +
               0.0026f * ach_c - 0.0048f * kager) * g;
    v.ao_add += (0.07f * tib_h + 0.12f * kager) * g;
  }

  dr_leg = std::max(dr_leg * v.ankle_safe, -0.34f * r_loc);
  v.dx += v.sgn * u_hat * dr_leg;
  v.dz += v_hat * dr_leg;
}

}  // namespace

Geriatric90yDeltaReport apply_geriatric_90y_body_morph(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const EnvelopeAtlas& atlas,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    const std::vector<float>& cuff_w,
    const std::vector<std::vector<uint32_t>>& adj,
    const Geriatric90yBodyParams& params,
    std::vector<float>& extra_shadow) {
  Geriatric90yDeltaReport rep{};
  const size_t nv = pts_sat.size();
  if (nv == 0u || nrm_sat.size() != nv || pr_clean.size() != nv || is_cuff.size() != nv ||
      cuff_w.size() != nv || adj.size() != nv || extra_shadow.size() != nv) {
    return rep;
  }

  const float age_f = std::clamp(params.age_years, 18.0f, 95.0f);
  const float mid_01 = smoothstep01(26.0f, 65.0f, age_f);
  const float ger_01 = smoothstep01(48.0f, 92.0f, age_f);
  const float sen_01 = smoothstep01(64.0f, 92.0f, age_f);

  float bf_excess = 0.0f, smmi_excess = 0.0f;
  compute_clean_slate_metabolic_excess(params, bf_excess, smmi_excess);

  // Clean-slate youth invariant: age <= 25y default -> exact 0.0000 mm; canonical engages > 64y.
  const float eff_mid = params.is_clean_slate_3d ? mid_01 : 0.0f;
  const float eff_ger = params.is_clean_slate_3d ? ger_01 : sen_01;
  const float eff_sen = sen_01;
  rep.midlife_weight_01 = eff_mid;
  rep.geriatric_weight_01 = eff_ger;
  rep.senescent_weight_01 = eff_sen;

  const bool any_aging = (eff_mid > 1e-5f || eff_ger > 1e-5f || eff_sen > 1e-5f);
  const bool any_metab = (std::fabs(bf_excess) > 1e-4f || std::fabs(smmi_excess) > 0.02f);
  if (!any_aging && !any_metab) return rep;

  const float st_scale = std::max(0.5f, params.st_scale);
  const float inv_sc = 1.0f / st_scale;
  const LiveBodyCenterlines cl = build_live_centerlines(pts_sat, pr_clean, is_cuff, inv_sc);
  const float y_clav_base = params.is_clean_slate_3d ? 1.414f : 1.420f;
  const bool has_bf_basis = atlas.has_adiposity_basis() &&
                            atlas.d_lean_f.size() == nv * 3u &&
                            atlas.d_heavy_f.size() == nv * 3u;

  std::vector<V3> pts_orig = pts_sat;
  std::vector<float> fold_polish_w(nv, 0.0f);

  for (size_t i = 0u; i < nv; ++i) {
    if (is_cuff[i]) continue;
    const uint8_t pr = pr_clean[i];
    const V3& p = pts_orig[i];
    const float yn = p.y * inv_sc;
    const float neck_safe = 1.0f - smoothstep01(cl.yn_neck_cuff_min - 0.032f, cl.yn_neck_cuff_min - 0.004f, yn);
    const float wrist_safe = cuff_w[i] * smoothstep01(cl.yn_wrist_cuff_max + 0.004f, cl.yn_wrist_cuff_max + 0.030f, yn);
    const float ankle_safe = cuff_w[i] * smoothstep01(cl.yn_ankle_cuff_max + 0.004f, cl.yn_ankle_cuff_max + 0.032f, yn);
    const float boundary_w = (pr == 0u) ? neck_safe : ((pr == 1u || pr == 2u) ? wrist_safe : ankle_safe);
    if (boundary_w <= 1e-5f) continue;

    VertexEvalCtx v{};
    v.pr = pr;
    v.yn = yn;
    v.axn = std::fabs(p.x) * inv_sc;
    v.zn = p.z * inv_sc;
    v.z_rel = v.zn - cl.tor_cz_at(yn);
    v.sgn = (pr == 3u) ? 1.0f : ((pr == 4u) ? -1.0f : ((p.x >= 0.0f) ? 1.0f : -1.0f));
    v.n = nrm_sat[i];
    v.neck_safe = neck_safe;
    v.wrist_safe = wrist_safe;
    v.ankle_safe = ankle_safe;
    v.y_clav_base = y_clav_base;
    v.mid_w = eff_mid;
    v.ger_w = eff_ger;
    v.sen_w = eff_sen;
    v.is_male = params.is_male;
    v.is_clean_slate = params.is_clean_slate_3d;

    if (any_metab && params.is_clean_slate_3d) {
      if (has_bf_basis && std::fabs(bf_excess) > 1e-4f) {
        const auto* basis = (bf_excess > 0.0f)
                                ? (params.is_male ? &atlas.d_heavy_m : &atlas.d_heavy_f)
                                : (params.is_male ? &atlas.d_lean_m : &atlas.d_lean_f);
        const float b_sc = (bf_excess > 0.0f)
                               ? (params.is_male ? atlas.scale_heavy_m : atlas.scale_heavy_f)
                               : (params.is_male ? atlas.scale_lean_m : atlas.scale_lean_f);
        const float b_g = (bf_excess > 0.0f) ? std::clamp(bf_excess / 0.12f, 0.0f, 1.40f)
                                             : std::clamp(-bf_excess / 0.08f, 0.0f, 1.30f);
        const float mult = b_sc * b_g * boundary_w;
        v.dx += static_cast<float>((*basis)[i * 3u + 0u]) * mult;
        v.dy += static_cast<float>((*basis)[i * 3u + 1u]) * mult;
        v.dz += static_cast<float>((*basis)[i * 3u + 2u]) * mult;
      }
      if (std::fabs(smmi_excess) > 0.02f) {
        const float lm = static_cast<float>(atlas.landmark_thin[i]) / 255.0f;
        const float dr_m = std::clamp(smmi_excess * 0.0038f, -0.014f, 0.018f) * (1.0f - 0.65f * lm) * boundary_w;
        v.dx += v.n.x * dr_m;
        v.dy += v.n.y * dr_m * 0.35f;
        v.dz += v.n.z * dr_m;
      }
    }

    if (any_aging) {
      if (pr == 0u) v.breast_guard = eval_female_breast_core_guard(v.yn, v.axn, v.z_rel, v.n.z, params.is_male);
      if (pr == 0u || pr == 1u || pr == 2u) eval_upper_thorax_and_back_90y(v, cl);
      if (pr == 1u || pr == 2u) eval_sarcopenic_arms_and_batwing_90y(v, cl);
      if (pr == 0u || pr == 3u || pr == 4u) {
        eval_abdomen_waist_and_iliac_90y(v);
        eval_glutes_and_subgluteal_90y(v);
      }
      if (pr == 3u || pr == 4u) eval_thighs_knees_calves_90y(v, cl);
    }

    V3 cand{p.x + v.dx * st_scale, p.y + v.dy * st_scale, p.z + v.dz * st_scale};
    const float leg_min_x = (0.0025f + 0.0025f * (1.0f - smoothstep01(0.55f, 0.72f, yn))) * st_scale;
    if (pr == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
    if (pr == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
    if (std::isfinite(cand.x) && std::isfinite(cand.y) && std::isfinite(cand.z)) pts_sat[i] = cand;
    if (v.ao_add > 0.004f) extra_shadow[i] = std::min(0.28f, extra_shadow[i] + v.ao_add * boundary_w);
    fold_polish_w[i] = clamp01(v.fold_w) * boundary_w;
  }

  // Gentle 2-pass localized C2 polish strictly over draped geriatric skin-fold pockets
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<V3> nxt = pts_sat;
    for (size_t i = 0u; i < nv; ++i) {
      const float pw = fold_polish_w[i];
      if (pw < 0.01f || is_cuff[i] || adj[i].empty()) continue;
      V3 avg{0.0f, 0.0f, 0.0f};
      for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      V3 cand = pts_sat[i] + (avg - pts_sat[i]) * (0.18f * pw);
      const uint8_t pr = pr_clean[i];
      const float yn = cand.y * inv_sc;
      const float leg_min_x = (0.0025f + 0.0025f * (1.0f - smoothstep01(0.55f, 0.72f, yn))) * st_scale;
      if (pr == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
      if (pr == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
      if (std::isfinite(cand.x) && std::isfinite(cand.y) && std::isfinite(cand.z)) nxt[i] = cand;
    }
    pts_sat.swap(nxt);
  }

  for (size_t i = 0u; i < nv; ++i) {
    const float d_mm = len3(pts_sat[i] - pts_orig[i]) * 1000.0f;
    if (d_mm > rep.max_vertex_delta_mm) rep.max_vertex_delta_mm = d_mm;
    if (is_cuff[i] && d_mm > rep.max_cuff_delta_mm) rep.max_cuff_delta_mm = d_mm;
  }
  return rep;
}

bool conform_deep_fascia_inside_sat(
    std::vector<V3>& pts_fas,
    const std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& is_cuff,
    float min_clearance_m) {
  const size_t nv = pts_sat.size();
  if (nv == 0u || pts_fas.size() != nv || nrm_sat.size() != nv || is_cuff.size() != nv) return false;
  bool adjusted = false;
  for (size_t i = 0u; i < nv; ++i) {
    if (is_cuff[i]) continue;
    const float d_out = dot3(pts_fas[i] - pts_sat[i], nrm_sat[i]);
    if (d_out > -min_clearance_m) {
      pts_fas[i] = pts_fas[i] - nrm_sat[i] * (d_out + min_clearance_m);
      adjusted = true;
    }
  }
  return adjusted;
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
