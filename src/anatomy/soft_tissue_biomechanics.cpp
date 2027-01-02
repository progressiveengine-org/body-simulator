// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Living Soft-Tissue Biomechanics Engine Implementation (`bs_core`, C++26).
 */
#include "anatomy/soft_tissue_biomechanics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace bs::anatomy {
namespace {

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float mexican_hat_indent(float d_m, float half_w_m) noexcept {
  const float u = d_m / std::max(0.003f, half_w_m);
  const float core = std::exp(-u * u * 1.35f);
  const float rim = 0.34f * std::exp(-std::pow((std::fabs(u) - 1.85f) / 0.72f, 2.0f));
  return -core + rim;
}

void recompute_smooth_normals(ProceduralBoneMesh& part) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 3u || part.indices.size() < 3u) return;
  part.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t ia = part.indices[t];
    const uint32_t ib = part.indices[t + 1u];
    const uint32_t ic = part.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const V3 a{part.positions[ia * 3u], part.positions[ia * 3u + 1u], part.positions[ia * 3u + 2u]};
    const V3 b{part.positions[ib * 3u], part.positions[ib * 3u + 1u], part.positions[ib * 3u + 2u]};
    const V3 c{part.positions[ic * 3u], part.positions[ic * 3u + 1u], part.positions[ic * 3u + 2u]};
    const V3 fn = cross3(b - a, c - a);
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += fn.x;
      part.normals[idx * 3u + 1u] += fn.y;
      part.normals[idx * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const V3 n{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]};
    const V3 u = norm3(n);
    part.normals[i * 3u] = u.x;
    part.normals[i * 3u + 1u] = u.y;
    part.normals[i * 3u + 2u] = u.z;
  }
}

struct SoftTissueEvalResult {
  V3 disp{};
  float grav_mm = 0.0f;
  float mus_mm = 0.0f;
  float garm_mm = 0.0f;
  float ao_drop = 0.0f;
};

struct LegCenterlineProfile {
  static constexpr size_t kBins = 16u;
  float y0 = 0.10f;
  float y1 = 0.78f;
  float dy = (0.78f - 0.10f) / static_cast<float>(kBins);
  std::array<float, kBins> cx{};
  std::array<float, kBins> cz{};
  std::array<float, kBins> rx{};
  std::array<float, kBins> rz{};
  bool valid = false;
};

LegCenterlineProfile build_leg_centerline_profile(
    const ProceduralSkeleton& skel,
    float hs) noexcept {
  LegCenterlineProfile lp{};
  const float inv_hs = 1.0f / std::max(0.5f, hs);

  const ProceduralBoneMesh* src = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentLimbs" && !pt.positions.empty()) {
      src = &pt;
      break;
    }
  }
  if (!src) {
    for (const auto& pt : skel.parts) {
      if (pt.name == "Adipose_LimbsGluteal" && !pt.positions.empty()) {
        src = &pt;
        break;
      }
    }
  }
  if (!src) return lp;

  std::array<float, LegCenterlineProfile::kBins> minx{};
  std::array<float, LegCenterlineProfile::kBins> maxx{};
  std::array<float, LegCenterlineProfile::kBins> minz{};
  std::array<float, LegCenterlineProfile::kBins> maxz{};
  std::array<uint32_t, LegCenterlineProfile::kBins> cnt{};
  minx.fill(1e9f);
  maxx.fill(-1e9f);
  minz.fill(1e9f);
  maxz.fill(-1e9f);
  cnt.fill(0u);

  const size_t nv = src->positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float px = src->positions[i * 3u];
    const float py = src->positions[i * 3u + 1u];
    const float pz = src->positions[i * 3u + 2u];
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
    const float yn = py * inv_hs;
    if (yn < lp.y0 || yn >= lp.y1) continue;
    const float axn = std::fabs(px) * inv_hs;
    if (axn <= 0.002f || axn >= 0.240f) continue;
    const float zn = pz * inv_hs;
    const int bi = std::clamp(
        static_cast<int>((yn - lp.y0) / lp.dy),
        0,
        static_cast<int>(LegCenterlineProfile::kBins) - 1);
    const size_t b = static_cast<size_t>(bi);
    minx[b] = std::min(minx[b], axn);
    maxx[b] = std::max(maxx[b], axn);
    minz[b] = std::min(minz[b], zn);
    maxz[b] = std::max(maxz[b], zn);
    ++cnt[b];
  }

  size_t valid_bins = 0u;
  for (size_t b = 0u; b < LegCenterlineProfile::kBins; ++b) {
    if (cnt[b] >= 4u) {
      lp.cx[b] = 0.5f * (minx[b] + maxx[b]);
      lp.cz[b] = 0.5f * (minz[b] + maxz[b]);
      lp.rx[b] = std::clamp(0.5f * (maxx[b] - minx[b]), 0.025f, 0.120f);
      lp.rz[b] = std::clamp(0.5f * (maxz[b] - minz[b]), 0.028f, 0.120f);
      ++valid_bins;
    } else {
      lp.cx[b] = 0.085f;
      lp.cz[b] = -0.015f;
      lp.rx[b] = 0.050f;
      lp.rz[b] = 0.055f;
    }
  }
  if (valid_bins < 4u) return lp;

  // Fill any sparse bin from nearest populated bin
  for (size_t b = 0u; b < LegCenterlineProfile::kBins; ++b) {
    if (cnt[b] >= 4u) continue;
    size_t best_nb = b;
    size_t best_dist = LegCenterlineProfile::kBins + 1u;
    for (size_t j = 0u; j < LegCenterlineProfile::kBins; ++j) {
      if (cnt[j] < 4u) continue;
      const size_t d = (j > b) ? (j - b) : (b - j);
      if (d < best_dist) {
        best_dist = d;
        best_nb = j;
      }
    }
    lp.cx[b] = lp.cx[best_nb];
    lp.cz[b] = lp.cz[best_nb];
    lp.rx[b] = lp.rx[best_nb];
    lp.rz[b] = lp.rz[best_nb];
  }

  // One gentle 3-tap axial smooth pass for C1-smooth local leg coordinates
  auto smooth3 = [](std::array<float, LegCenterlineProfile::kBins>& a) noexcept {
    const auto prev = a;
    for (size_t b = 1u; b + 1u < LegCenterlineProfile::kBins; ++b) {
      a[b] = 0.25f * prev[b - 1u] + 0.50f * prev[b] + 0.25f * prev[b + 1u];
    }
  };
  smooth3(lp.cx);
  smooth3(lp.cz);
  smooth3(lp.rx);
  smooth3(lp.rz);
  lp.valid = true;
  return lp;
}

inline void sample_leg_frame(
    const LegCenterlineProfile& lp,
    float yn,
    float& out_cx,
    float& out_cz,
    float& out_rx,
    float& out_rz) noexcept {
  const float max_f = static_cast<float>(LegCenterlineProfile::kBins) - 1.0001f;
  const float f = std::clamp((yn - lp.y0) / lp.dy - 0.5f, 0.0f, max_f);
  const size_t i0 = static_cast<size_t>(f);
  const size_t i1 = std::min(i0 + 1u, LegCenterlineProfile::kBins - 1u);
  const float t = f - static_cast<float>(i0);
  const float om = 1.0f - t;
  out_cx = lp.cx[i0] * om + lp.cx[i1] * t;
  out_cz = lp.cz[i0] * om + lp.cz[i1] * t;
  out_rx = lp.rx[i0] * om + lp.rx[i1] * t;
  out_rz = lp.rz[i0] * om + lp.rz[i1] * t;
}

struct BiomechContext {
  float hs = 1.0f;
  bool is_female = true;
  float fat_frac = 0.22f;
  float compliance = 0.55f;
  float tone = 0.45f;
  V3 gdir{0.0f, -1.0f, 0.0f};
  // Difference between current gravity and canonical standing gravity {0, -1, 0}
  V3 dg{0.0f, 0.0f, 0.0f};
  float supine_w = 0.0f;  // 1 when gravity points along -Z (lying on back)
  float prone_w = 0.0f;   // 1 when gravity points along +Z (lying face down)
  float stand_w = 1.0f;   // 1 when upright standing
  LegCenterlineProfile leg_profile{};
};

/// Evaluates the EXACT same continuous C2 displacement field for both `Skin_*` and `Adipose_*`
/// at any 3D coordinate `p`, ensuring 0.000 mm torso-limb seam slits and invariant SAT clearance!
SoftTissueEvalResult eval_living_field(
    const V3& p,
    const V3& n_out,
    bool is_head,
    const BiomechContext& ctx,
    const SoftTissueBiomechanicsState& st) noexcept {
  SoftTissueEvalResult out{};
  const float hs = ctx.hs;
  const float yn = p.y / hs;  // Canonical 1.74 m floor-referenced stature height (invariant to Skin_Feet!)
  const float xn = p.x / hs;
  const float zn = p.z / hs;
  const float axn = std::fabs(xn);
  const float sx = (xn >= 0.0f) ? 1.0f : -1.0f;

  // Smooth cuff safety envelope: strictly 0 near wrists/ankles/plantar sole and head collar boundary
  const float ankle_safe = smoothstep01(0.085f, 0.140f, yn);
  const float neck_body_safe = is_head ? 1.0f : (1.0f - smoothstep01(1.425f, 1.475f, yn));
  const float body_safe = ankle_safe * neck_body_safe;

  // -------------------------------------------------------------------------------------------
  // 1. GRAVITY & ELASTIC SOFT-TISSUE EQUILIBRIUM (Cooper's Ligament Breast Suspension + Glutes)
  // -------------------------------------------------------------------------------------------
  if (st.enable_gravity_drape && !is_head && body_safe > 1e-4f) {
    V3 d_grav{0.0f, 0.0f, 0.0f};

    // 1A. Mammary Parenchyma & Cooper's Ligament Suspension (female anterior chest: yn ~ 1.18..1.35)
    if (ctx.is_female && yn > 1.12f && yn < 1.38f && zn > 0.025f && axn > 0.020f && axn < 0.175f) {
      const float bx = 0.088f;
      const float by = 1.255f;
      const float w_breast = std::exp(-std::pow((axn - bx) / 0.056f, 2.0f)) *
                             std::exp(-std::pow((yn - by) / 0.062f, 2.0f)) *
                             smoothstep01(0.028f, 0.085f, zn) * body_safe;
      if (w_breast > 1e-4f) {
        const float elev_deg = (sx > 0.0f) ? st.left_shoulder_elev_deg : st.right_shoulder_elev_deg;
        const float arm_lift = clamp01(elev_deg / 145.0f);
        const float coop_amp = (0.0045f + 0.0075f * ctx.compliance) * hs;

        // Standing vs Supine/Prone Cooper's ligament equilibrium:
        // - Standing baseline adds subtle organic lower-pole fullness & gentle teardrop descent
        // - Supine (`supine_w -> 1`) shifts mammary mound posteriorly (-Z) and splays laterally (+sx*X)
        // - Overhead arm elevation lifts breast superiorly (+Y) & flattens anterior projection gently
        const float lo_pole = smoothstep01(1.275f, 1.195f, yn);
        const float up_pole = smoothstep01(1.245f, 1.330f, yn);
        const float stand_dy = (-0.0022f * ctx.compliance * lo_pole - 0.0008f * ctx.compliance * up_pole) * ctx.stand_w * hs;
        const float stand_dz = (0.0014f * ctx.compliance * lo_pole - 0.0007f * ctx.compliance * up_pole) * ctx.stand_w * hs;

        const float sup_dx = sx * (0.0165f * ctx.compliance) * ctx.supine_w * hs;
        const float sup_dy = (0.0075f * ctx.compliance) * ctx.supine_w * hs;
        const float sup_dz = (-0.0185f * ctx.compliance) * ctx.supine_w * hs;

        const float prone_dz = (0.0070f * ctx.compliance) * ctx.prone_w * hs;
        const float tilt_dx = ctx.dg.x * coop_amp * 0.65f;
        const float lift_dy = (0.0085f * arm_lift) * hs;
        const float lift_dz = (-0.0032f * arm_lift) * hs;

        d_grav.x += (sup_dx + tilt_dx) * w_breast;
        d_grav.y += (stand_dy + sup_dy + lift_dy) * w_breast;
        d_grav.z += (stand_dz + sup_dz + prone_dz + lift_dz) * w_breast;
      }
    }

    // 1B. Gluteal Adipose Settling & Subgluteal Compliance (`yn ~ 0.78..0.98`, posterior `zn < -0.02`)
    if (yn > 0.74f && yn < 1.02f && zn < -0.015f && axn > 0.018f && axn < 0.195f) {
      const float cleft_safe = smoothstep01(0.018f, 0.048f, axn);
      const float w_glute = std::exp(-std::pow((axn - 0.092f) / 0.068f, 2.0f)) *
                            std::exp(-std::pow((yn - 0.875f) / 0.075f, 2.0f)) *
                            smoothstep01(-0.015f, -0.075f, zn) * cleft_safe * body_safe;
      if (w_glute > 1e-4f) {
        const float g_amp = (0.0035f + 0.0050f * ctx.compliance) * hs;
        const float lo_g = smoothstep01(0.90f, 0.80f, yn);
        // Supine flattens posterior gluteal cushion gently forward (+Z) and widens slightly laterally!
        d_grav.x += sx * (0.0055f * ctx.supine_w * ctx.compliance) * hs * w_glute;
        d_grav.y += (-0.28f * ctx.stand_w * lo_g + 0.45f * ctx.supine_w) * g_amp * w_glute;
        d_grav.z += (0.0085f * ctx.supine_w * ctx.compliance - 0.0012f * ctx.stand_w * lo_g * ctx.compliance) * hs * w_glute;
      }
    }

    // 1C. Medial Thigh & Posterior Upper-Arm Soft-Tissue Compliance under Non-Standing Gravity
    if ((ctx.supine_w > 0.05f || ctx.prone_w > 0.05f) && yn > 0.52f && yn < 0.82f && axn > 0.035f && axn < 0.195f) {
      const float w_th = std::exp(-std::pow((yn - 0.68f) / 0.095f, 2.0f)) *
                         smoothstep01(0.035f, 0.075f, axn) * (1.0f - smoothstep01(0.16f, 0.21f, axn)) * body_safe;
      d_grav.z += (ctx.dg.z * 0.0042f * ctx.compliance * hs) * w_th;
    }

    out.disp = out.disp + d_grav;
    out.grav_mm = len3(d_grav) * 1000.0f;
  }

  // -------------------------------------------------------------------------------------------
  // 2. POSE-COUPLED MUSCLE CONTRACTION & TENDON RELIEF (Volume-Conserving Belly Bulges!)
  // -------------------------------------------------------------------------------------------
  if (st.enable_muscle_bulge) {
    V3 d_mus{0.0f, 0.0f, 0.0f};
    const float tone_gain = 0.65f + 0.70f * ctx.tone;

    // 2A. Contralateral Sternocleidomastoid (SCM) & Supraclavicular Fossa on Head Yaw / Pitch
    if (std::fabs(st.head_yaw_deg) > 3.5f && yn > 1.38f && yn < 1.54f && axn < 0.085f) {
      const float yaw_mag = clamp01((std::fabs(st.head_yaw_deg) - 3.5f) / 26.0f);
      const float taut_side = (st.head_yaw_deg > 0.0f) ? -1.0f : 1.0f;
      const float t_nk = clamp01((yn - 1.405f) / 0.115f);
      const float scm_x = taut_side * (0.012f + 0.046f * t_nk);
      const float scm_z = 0.040f - 0.054f * t_nk;
      const float d_cord = std::hypot(xn - scm_x, zn - scm_z);
      const float ridge = std::exp(-std::pow(d_cord / 0.014f, 2.0f)) * std::sin(t_nk * 3.14159265f);
      const float hol_d = std::hypot(xn - taut_side * (0.042f + 0.018f * t_nk), zn - (0.010f - 0.028f * t_nk));
      const float hollow = std::exp(-std::pow(hol_d / 0.019f, 2.0f)) * (1.0f - t_nk) * (1.0f - t_nk);
      const float dn = (0.0032f * ridge - 0.0020f * hollow) * yaw_mag * tone_gain * hs;
      d_mus = d_mus + n_out * dn;
      if (hollow > 0.25f) out.ao_drop = std::max(out.ao_drop, hollow * yaw_mag * 20.0f);
    }

    // 2B. Biceps Brachii Peak Bulge & Cubital Tendon Relief under Elbow Flexion
    if (!is_head && yn > 1.04f && yn < 1.32f && axn > 0.155f) {
      const float e_flex = clamp01(((sx > 0.0f) ? st.left_elbow_flex_deg : st.right_elbow_flex_deg) / 115.0f);
      if (e_flex > 0.03f) {
        const float w_bic = std::exp(-std::pow((yn - 1.195f) / 0.055f, 2.0f)) *
                            smoothstep01(0.155f, 0.195f, axn) * smoothstep01(-0.020f, 0.025f, zn) * body_safe;
        const float dn = (0.0052f * e_flex * tone_gain * hs) * w_bic;
        d_mus = d_mus + n_out * dn;
      }
    }

    // 2C. Anterior Axillary Pectoralis Fold & Deltoid Cap Lift under Shoulder Elevation
    if (!is_head && yn > 1.24f && yn < 1.46f && axn > 0.095f && axn < 0.245f) {
      const float s_elev = clamp01(((sx > 0.0f) ? st.left_shoulder_elev_deg : st.right_shoulder_elev_deg) / 135.0f);
      if (s_elev > 0.03f) {
        const float w_ax = std::exp(-std::pow((axn - 0.145f) / 0.034f, 2.0f)) *
                           std::exp(-std::pow((yn - 1.345f) / 0.042f, 2.0f)) *
                           smoothstep01(0.010f, 0.055f, zn) * body_safe;
        d_mus.y += (0.0058f * s_elev * hs) * w_ax;
        d_mus.z += (0.0028f * s_elev * tone_gain * hs) * w_ax;
      }
    }

    // 2D. Quadriceps (Rectus Femoris / Vastus Lateralis) & Gastrocnemius Calf Contraction under Leg Flexion
    if (!is_head && yn > 0.14f && yn < 0.80f && axn > 0.012f && axn < 0.225f) {
      const float ankle_cuff_safe = smoothstep01(0.125f, 0.165f, yn);
      const float hip_f = clamp01(std::fabs((sx > 0.0f) ? st.left_hip_flex_deg : st.right_hip_flex_deg) / 95.0f);
      const float knee_f = clamp01(((sx > 0.0f) ? st.left_knee_flex_deg : st.right_knee_flex_deg) / 110.0f);
      const float ank_p = clamp01(((sx > 0.0f) ? st.left_ankle_plantar_deg : st.right_ankle_plantar_deg) / 45.0f);
      const float quad_act = std::max(hip_f * 0.75f, knee_f * 0.65f);
      const float calf_act = std::max(ank_p, knee_f * 0.55f);
      if (quad_act > 0.03f || calf_act > 0.03f) {
        const float leg_safe = ankle_cuff_safe * neck_body_safe;
        if (ctx.leg_profile.valid) {
          float lcx = 0.085f;
          float lcz = -0.015f;
          float lrx = 0.050f;
          float lrz = 0.055f;
          sample_leg_frame(ctx.leg_profile, yn, lcx, lcz, lrx, lrz);
          const float u_lat = (axn - lcx) / std::max(0.025f, lrx);
          const float u_ant = (zn - lcz) / std::max(0.028f, lrz);
          const float on_l = 1.0f - smoothstep01(1.30f, 1.60f, std::hypot(u_lat, u_ant));
          if (quad_act > 0.03f && yn > 0.48f && u_ant > 0.0f) {
            const float w_quad = std::exp(-std::pow((yn - 0.650f) / 0.086f, 2.0f)) *
                                 std::exp(-std::pow((u_lat - 0.06f) / 0.68f, 2.0f)) *
                                 smoothstep01(0.05f, 0.55f, u_ant) * on_l * leg_safe;
            d_mus = d_mus + n_out * (0.0042f * quad_act * tone_gain * hs * w_quad);
          }
          if (calf_act > 0.03f && yn > 0.19f && yn < 0.44f && u_ant < 0.0f) {
            const float w_calf = std::exp(-std::pow((yn - 0.340f) / 0.056f, 2.0f)) *
                                 std::exp(-std::pow(u_lat / 0.72f, 2.0f)) *
                                 smoothstep01(-0.08f, -0.58f, u_ant) * on_l * leg_safe;
            d_mus = d_mus + n_out * (0.0036f * calf_act * tone_gain * hs * w_calf);
          }
        } else {
          if (quad_act > 0.03f && yn > 0.48f && zn > -0.01f) {
            const float w_quad = std::exp(-std::pow((yn - 0.655f) / 0.088f, 2.0f)) *
                                 std::exp(-std::pow((axn - 0.105f) / 0.052f, 2.0f)) *
                                 smoothstep01(-0.010f, 0.035f, zn) * leg_safe;
            d_mus = d_mus + n_out * (0.0044f * quad_act * tone_gain * hs * w_quad);
          }
          if (calf_act > 0.03f && yn > 0.20f && yn < 0.45f && zn < 0.01f) {
            const float w_calf = std::exp(-std::pow((yn - 0.345f) / 0.058f, 2.0f)) *
                                 std::exp(-std::pow((axn - 0.088f) / 0.044f, 2.0f)) *
                                 smoothstep01(0.010f, -0.035f, zn) * leg_safe;
            d_mus = d_mus + n_out * (0.0038f * calf_act * tone_gain * hs * w_calf);
          }
        }
      }
    }

    // 2E. Physiological Lower-Body Surface Micro-Anatomy (C2-smooth, 0.0000 mm on ankle cuff ring!)
    // Evaluates identically across Skin_* and Adipose_* in live local leg coordinates `(u_lat, u_ant, yn)`:
    //   - Anterior rectus femoris & anteromedial teardrop vastus medialis obliquus (VMO) sweep
    //   - Refined patella cap, suprapatellar transition, bilateral parapatellar hollows & patellar ligament
    //   - Clean posterior popliteal fossa diamond hollow & flanking hamstring tendon borders
    //   - Asymmetric lateral (higher) vs medial (lower/fuller) gastrocnemius heads & midline raphe
    //   - Slender Achilles tendon cord, retromalleolar Kager hollows & anterior tibial crest
    //   - Natural gluteal fullness & clean subgluteal crease (attenuated cleanly in supine / vertical split!)
    if (!is_head && ctx.leg_profile.valid && yn > 0.125f && yn < 0.96f) {
      const float ankle_micro_safe = smoothstep01(0.125f, 0.165f, yn);
      const float arm_excl = 1.0f - smoothstep01(0.165f, 0.195f, axn) * smoothstep01(0.70f, 0.80f, yn);
      const float micro_env = ankle_micro_safe * neck_body_safe * arm_excl;
      if (micro_env > 1e-4f) {
        const float vis = (0.50f + 0.55f * ctx.tone) * (1.0f - 0.52f * smoothstep01(0.24f, 0.42f, ctx.fat_frac));
        float dn_micro = 0.0f;

        if (yn < 0.83f) {
          float lcx = 0.085f;
          float lcz = -0.015f;
          float lrx = 0.050f;
          float lrz = 0.055f;
          sample_leg_frame(ctx.leg_profile, yn, lcx, lcz, lrx, lrz);
          const float u_lat = (axn - lcx) / std::max(0.025f, lrx);
          const float u_ant = (zn - lcz) / std::max(0.028f, lrz);
          const float r_leg = std::hypot(u_lat, u_ant);
          const float on_leg = (1.0f - smoothstep01(1.30f, 1.60f, r_leg)) *
                               (1.0f - smoothstep01(0.76f, 0.83f, yn)) * micro_env;
          if (on_leg > 1e-4f) {
            // (a) Anterior thigh: gentle rectus femoris sweep & teardrop vastus medialis (VMO)
            if (yn > 0.48f && yn < 0.78f && u_ant > 0.0f) {
              const float ant_w = smoothstep01(0.18f, 0.65f, u_ant);
              const float rf = std::exp(-std::pow((yn - 0.640f) / 0.072f, 2.0f)) *
                               std::exp(-std::pow((u_lat - 0.04f) / 0.42f, 2.0f)) * ant_w;
              const float vl_g = std::exp(-std::pow((yn - 0.620f) / 0.070f, 2.0f)) *
                                 std::exp(-std::pow((u_lat - 0.62f) / 0.24f, 2.0f)) *
                                 smoothstep01(0.05f, 0.55f, u_ant);
              const float vmo_safe = smoothstep01(-0.88f, -0.58f, u_lat);
              const float vmo = std::exp(-std::pow((yn - 0.548f) / 0.036f, 2.0f)) *
                                std::exp(-std::pow((u_lat + 0.42f) / 0.34f, 2.0f)) * ant_w * vmo_safe;
              dn_micro += (0.00095f * rf - 0.00045f * vl_g + 0.00110f * vmo) * on_leg * vis * hs;
            }

            // (b) Knee: refined patella cap, suprapatellar recess, parapatellar hollows & patellar ligament
            if (yn > 0.39f && yn < 0.56f && u_ant > 0.15f) {
              const float ant_kn = smoothstep01(0.32f, 0.78f, u_ant);
              const float patella = std::exp(-std::pow((yn - 0.478f) / 0.017f, 2.0f)) *
                                    std::exp(-std::pow((u_lat - 0.02f) / 0.35f, 2.0f)) * ant_kn;
              const float supra_r = std::exp(-std::pow((yn - 0.508f) / 0.013f, 2.0f)) *
                                    std::exp(-std::pow((u_lat - 0.02f) / 0.42f, 2.0f)) * ant_kn;
              const float para_w = smoothstep01(0.20f, 0.65f, u_ant);
              const float para_m = std::exp(-std::pow((yn - 0.448f) / 0.015f, 2.0f)) *
                                   std::exp(-std::pow((u_lat + 0.44f) / 0.26f, 2.0f)) * para_w;
              const float para_l = std::exp(-std::pow((yn - 0.446f) / 0.015f, 2.0f)) *
                                   std::exp(-std::pow((u_lat - 0.48f) / 0.26f, 2.0f)) * para_w;
              const float pat_lig = std::exp(-std::pow((yn - 0.440f) / 0.022f, 2.0f)) *
                                    std::exp(-std::pow(u_lat / 0.19f, 2.0f)) * ant_kn;
              dn_micro += (0.00135f * patella - 0.00062f * supra_r -
                           0.00095f * (para_m + para_l) + 0.00085f * pat_lig) * on_leg * vis * hs;
              const float kn_ao = (5.5f * supra_r + 9.0f * (para_m + para_l)) * on_leg * vis;
              if (kn_ao > 0.4f) out.ao_drop = std::max(out.ao_drop, kn_ao);
            }

            // (c) Posterior knee: clean popliteal fossa diamond hollow & flanking hamstring tendon borders
            if (yn > 0.41f && yn < 0.60f && u_ant < -0.18f) {
              const float post_kn = smoothstep01(-0.32f, -0.78f, u_ant);
              const float poplit = std::exp(-std::pow((yn - 0.468f) / 0.022f, 2.0f)) *
                                   std::exp(-std::pow((u_lat - 0.02f) / 0.34f, 2.0f)) * post_kn;
              const float ham_env = smoothstep01(0.455f, 0.485f, yn) * (1.0f - smoothstep01(0.545f, 0.590f, yn));
              const float ham_w = smoothstep01(-0.22f, -0.68f, u_ant) * ham_env;
              const float ham_m = std::exp(-std::pow((u_lat + 0.52f) / 0.20f, 2.0f)) * ham_w;
              const float ham_l = std::exp(-std::pow((u_lat - 0.55f) / 0.20f, 2.0f)) * ham_w;
              dn_micro += (-0.00155f * poplit + 0.00072f * (ham_m + ham_l)) * on_leg * vis * hs;
              const float pop_ao = 12.5f * poplit * on_leg * vis;
              if (pop_ao > 0.4f) out.ao_drop = std::max(out.ao_drop, pop_ao);
            }

            // (d) Asymmetric gastrocnemius heads (medial lower/fuller, lateral higher) + midline raphe
            if (yn > 0.22f && yn < 0.44f && u_ant < -0.14f) {
              const float post_cf = smoothstep01(-0.18f, -0.65f, u_ant);
              const float gast_m = std::exp(-std::pow((yn - 0.324f) / 0.044f, 2.0f)) *
                                   std::exp(-std::pow((u_lat + 0.42f) / 0.34f, 2.0f)) * post_cf;
              const float gast_l = std::exp(-std::pow((yn - 0.354f) / 0.042f, 2.0f)) *
                                   std::exp(-std::pow((u_lat - 0.44f) / 0.34f, 2.0f)) * post_cf;
              const float raphe = std::exp(-std::pow((yn - 0.348f) / 0.036f, 2.0f)) *
                                  std::exp(-std::pow((u_lat - 0.02f) / 0.17f, 2.0f)) *
                                  smoothstep01(-0.42f, -0.82f, u_ant);
              dn_micro += (0.00120f * gast_m + 0.00100f * gast_l - 0.00075f * raphe) * on_leg * vis * hs;
              const float rph_ao = 6.5f * raphe * on_leg * vis;
              if (rph_ao > 0.4f) out.ao_drop = std::max(out.ao_drop, rph_ao);
            }

            // (e) Slender Achilles tendon cord, retromalleolar Kager hollows & anterior tibial crest
            if (yn < 0.43f) {
              if (yn < 0.28f && u_ant < -0.08f) {
                const float ach_y = smoothstep01(0.125f, 0.155f, yn) * (1.0f - smoothstep01(0.225f, 0.275f, yn));
                const float ach_c = std::exp(-std::pow(u_lat / 0.20f, 2.0f)) * ach_y *
                                    smoothstep01(-0.48f, -0.85f, u_ant);
                const float kag_w = ach_y * smoothstep01(-0.10f, -0.58f, u_ant) *
                                    (1.0f - smoothstep01(-0.88f, -0.98f, u_ant));
                const float kag_m = std::exp(-std::pow((u_lat + 0.48f) / 0.25f, 2.0f)) * kag_w;
                const float kag_l = std::exp(-std::pow((u_lat - 0.48f) / 0.25f, 2.0f)) * kag_w;
                dn_micro += (0.00115f * ach_c - 0.00120f * (kag_m + kag_l)) * on_leg * vis * hs;
                const float kag_ao = 10.5f * (kag_m + kag_l) * on_leg * vis;
                if (kag_ao > 0.4f) out.ao_drop = std::max(out.ao_drop, kag_ao);
              }
              if (yn > 0.145f && u_ant > 0.12f) {
                const float shin_y = smoothstep01(0.145f, 0.185f, yn) * (1.0f - smoothstep01(0.385f, 0.425f, yn));
                const float tib_c = std::exp(-std::pow((u_lat + 0.10f) / 0.18f, 2.0f)) * shin_y *
                                    smoothstep01(0.55f, 0.88f, u_ant);
                const float tib_a = std::exp(-std::pow((yn - 0.305f) / 0.068f, 2.0f)) *
                                    std::exp(-std::pow((u_lat - 0.42f) / 0.30f, 2.0f)) *
                                    smoothstep01(0.15f, 0.65f, u_ant);
                dn_micro += (0.00090f * tib_c + 0.00058f * tib_a) * on_leg * vis * hs;
              }
            }
          }
        }

        // (f) Natural gluteal fullness & clean curved subgluteal crease (attenuates cleanly in supine/vertical split!)
        if (yn > 0.72f && yn < 0.96f && zn < -0.020f && n_out.z < -0.18f) {
          const float leg_hip_f = clamp01(std::fabs((sx > 0.0f) ? st.left_hip_flex_deg : st.right_hip_flex_deg) / 95.0f);
          const float stand_glute_w = smoothstep01(0.15f, 0.70f, -ctx.gdir.y) *
                                      (1.0f - smoothstep01(0.30f, 0.65f, leg_hip_f));
          if (stand_glute_w > 1e-4f) {
            const float cleft_safe = smoothstep01(0.024f, 0.056f, axn);
            const float lat_safe = 1.0f - smoothstep01(0.145f, 0.182f, axn);
            const float post_gl = smoothstep01(-0.025f, -0.072f, zn) * smoothstep01(-0.20f, -0.65f, n_out.z);
            const float y_sg = 0.778f + 0.018f * smoothstep01(0.055f, 0.140f, axn);
            const float sg_cr = std::exp(-std::pow((yn - y_sg) / 0.0105f, 2.0f)) * cleft_safe * lat_safe * post_gl;
            const float sg_lip = std::exp(-std::pow((yn - (y_sg + 0.022f)) / 0.022f, 2.0f)) * cleft_safe * lat_safe * post_gl;
            const float gl_dome = std::exp(-std::pow((yn - 0.865f) / 0.050f, 2.0f)) *
                                  std::exp(-std::pow((axn - 0.095f) / 0.055f, 2.0f)) * cleft_safe * post_gl;
            dn_micro += (-0.00140f * sg_cr + 0.00075f * sg_lip + 0.00080f * gl_dome) * stand_glute_w * micro_env * hs;
            const float sg_ao = 13.0f * sg_cr * stand_glute_w * micro_env;
            if (sg_ao > 0.4f) out.ao_drop = std::max(out.ao_drop, sg_ao);
          }
        }

        if (std::fabs(dn_micro) > 1e-6f) {
          d_mus = d_mus + n_out * dn_micro;
        }
      }
    }

    out.disp = out.disp + d_mus;
    out.mus_mm = len3(d_mus) * 1000.0f;
  }

  // -------------------------------------------------------------------------------------------
  // 3. JOINT-CREASE SOFT-TISSUE COMPLIANCE & PELVIC-LUMBAR / ABDOMINAL COUPLING
  // -------------------------------------------------------------------------------------------
  if (st.enable_joint_creases && !is_head && body_safe > 1e-4f) {
    const float hip_deg = std::fabs((sx > 0.0f) ? st.left_hip_flex_deg : st.right_hip_flex_deg);
    const float hip_f = clamp01(hip_deg / 95.0f);
    if (hip_f > 0.08f && yn > 0.77f && yn < 0.95f && zn > 0.018f && axn > 0.024f && axn < 0.175f) {
      const float y_ing = 0.805f + 0.095f * clamp01((axn - 0.030f) / 0.120f);
      const float d_ing = (yn - y_ing) * hs;
      const float lat_taper = smoothstep01(0.024f, 0.052f, axn) * (1.0f - smoothstep01(0.135f, 0.175f, axn));
      const float ant_taper = smoothstep01(0.018f, 0.050f, zn);
      if (std::fabs(d_ing) < 0.036f * hs && lat_taper > 1e-4f) {
        // Wider C2 inguinal compliance profile: avoids pre-notching a sharp crease before 90-125 deg
        // flexion while providing soft volume-preserving supra-inguinal & lateral adipose compliance.
        float prof = mexican_hat_indent(d_ing, 0.0125f * hs);
        // Under inverted vertical-split poses (`gdir.y > 0.25`), suppress outward rim pillowing
        // near the swimsuit leg opening to prevent hip garment poke-through.
        if (ctx.gdir.y > 0.25f) {
          prof = std::min(prof, 0.0f);
        } else if (hip_deg > 70.0f && prof < 0.0f) {
          // Attenuate pre-pose inward notch under deep flexion so 3D post-pose contact cushion dominates.
          prof *= (1.0f - 0.55f * smoothstep01(70.0f, 125.0f, hip_deg));
        }
        const float dn = prof * (0.0017f * hip_f * ctx.compliance * hs) * lat_taper * ant_taper * body_safe;
        out.disp = out.disp + n_out * dn;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * hip_f * 12.0f * lat_taper);
      }
    }
    // Deep-flexion infragluteal fold pre-softening (strictly 0.0000 mm in standing & garment_panties_test!).
    if (hip_deg > 42.0f && yn > 0.735f && yn < 0.855f && zn < -0.025f && axn > 0.024f && axn < 0.175f) {
      const float gl_soft = smoothstep01(42.0f, 115.0f, hip_deg);
      const float cleft_g = smoothstep01(0.024f, 0.056f, axn) * (1.0f - smoothstep01(0.140f, 0.175f, axn));
      const float post_g = smoothstep01(-0.025f, -0.068f, zn);
      const float y_sg = 0.778f + 0.018f * smoothstep01(0.055f, 0.140f, axn);
      const float sg_fill = std::exp(-std::pow((yn - y_sg) / 0.024f, 2.0f)) * cleft_g * post_g * body_safe;
      if (sg_fill > 1e-4f) {
        out.disp = out.disp + n_out * (0.0016f * gl_soft * (0.65f + 0.35f * ctx.compliance) * hs * sg_fill);
      }
    }
    // Pelvic-tilt <-> Lumbar lower-back & Abdominal soft-tissue coupling during squatting/sitting/bending
    // (strictly 0.0000 mm at standing neutral when hips & trunk are unflexed!).
    const float hip_l_f = clamp01(std::fabs(st.left_hip_flex_deg) / 95.0f);
    const float hip_r_f = clamp01(std::fabs(st.right_hip_flex_deg) / 95.0f);
    const float hip_couple = 0.65f * std::min(hip_l_f, hip_r_f) + 0.35f * 0.5f * (hip_l_f + hip_r_f);
    const float trunk_bend_f = clamp01(std::fabs(st.torso_side_bend_deg) / 30.0f);
    const float pelvic_lum_act = smoothstep01(0.15f, 0.85f, std::max(hip_couple, 0.55f * trunk_bend_f));
    if (pelvic_lum_act > 1e-4f && yn > 0.865f && yn < 1.115f && axn < 0.195f) {
      const float y_lum_env = smoothstep01(0.865f, 0.915f, yn) * (1.0f - smoothstep01(1.055f, 1.115f, yn)) * body_safe;
      if (y_lum_env > 1e-4f) {
        // (a) Posterior lumbar soft tissue smoothly flattens standing lordotic hollow during squat/sit.
        if (zn < -0.020f && axn < 0.150f) {
          const float post_l = smoothstep01(-0.020f, -0.065f, zn) *
                               std::exp(-std::pow(axn / 0.082f, 2.0f)) *
                               std::exp(-std::pow((yn - 0.985f) / 0.062f, 2.0f)) * y_lum_env;
          if (post_l > 1e-4f) {
            out.disp.z -= (0.0028f * pelvic_lum_act * (0.60f + 0.55f * ctx.compliance) * hs) * post_l;
          }
        }
        // (b) Anterior abdominal wall soft compression + volume-preserving lateral oblique fullness.
        if (zn > 0.020f && ctx.gdir.y <= 0.25f) {
          const float ant_l = smoothstep01(0.020f, 0.065f, zn) *
                              std::exp(-std::pow((yn - 0.965f) / 0.060f, 2.0f)) * y_lum_env;
          if (ant_l > 1e-4f) {
            const float mid_ab = std::exp(-std::pow(axn / 0.080f, 2.0f));
            const float lat_ob = std::exp(-std::pow((axn - 0.115f) / 0.036f, 2.0f)) *
                                 (1.0f - smoothstep01(0.155f, 0.195f, axn));
            const float k_ab = pelvic_lum_act * (0.55f + 0.65f * ctx.compliance) * hs * ant_l;
            out.disp.z -= 0.0024f * mid_ab * k_ab;
            out.disp.x += sx * 0.0020f * lat_ob * k_ab;
          }
        }
      }
    }
    const float knee_f = clamp01(((sx > 0.0f) ? st.left_knee_flex_deg : st.right_knee_flex_deg) / 115.0f);
    if (knee_f > 0.10f && yn > 0.44f && yn < 0.54f && zn < -0.01f && axn > 0.030f && axn < 0.165f) {
      const float d_pop = (yn - 0.488f) * hs;
      if (std::fabs(d_pop) < 0.024f) {
        const float prof = mexican_hat_indent(d_pop, 0.0075f);
        const float dn = prof * (0.0020f * knee_f * ctx.compliance * hs) * body_safe;
        out.disp = out.disp + n_out * dn;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * knee_f * 15.0f);
      }
    }
  }

  // -------------------------------------------------------------------------------------------
  // 4. SYNCHRONIZED SKIN+SAT VOLUME-CONSERVING GARMENT-TO-FLESH ELASTIC INDENTATION
  // -------------------------------------------------------------------------------------------
  if (st.enable_garment_contact && !is_head && st.outfit != CharacterOutfitPreset::None &&
      st.outfit != CharacterOutfitPreset::AutoFromCharacter && body_safe > 1e-4f) {
    float dn_garm = 0.0f;
    const float soft = 0.55f + 0.90f * ctx.compliance;
    const bool is_swim = (st.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
                          st.outfit == CharacterOutfitPreset::HannahNavySwimsuit);
    const bool is_panties = (st.outfit == CharacterOutfitPreset::HannahWhitePanties ||
                             st.outfit == CharacterOutfitPreset::HannahWhiteUnderwear);
    if (is_swim) {
      // Diagonal inguinal swimsuit leg-opening elastic indentation + gentle adjacent tissue pillowing
      if (yn > 0.70f && yn < 0.96f && axn > 0.016f && axn < 0.175f && zn > -0.02f) {
        const float u_d = clamp01((axn - 0.016f) / 0.136f);
        const float y_leg = 0.720f + 0.196f * std::pow(u_d, 0.90f);
        const float d_perp = (yn - y_leg) * 0.74f * hs;
        if (std::fabs(d_perp) < 0.020f) {
          const float prof = mexican_hat_indent(d_perp, 0.0055f);
          dn_garm += prof * (0.00095f * soft) * body_safe;
          if (prof < -0.30f) out.ao_drop = std::max(out.ao_drop, -prof * 11.0f);
        }
      }
      // Subtle clavicular shoulder-strap pressure impression
      if (yn > 1.38f && yn < 1.49f && n_out.y > 0.32f && axn > 0.072f && axn < 0.118f) {
        const float prof = mexican_hat_indent((axn - 0.094f) * hs, 0.0095f);
        dn_garm += prof * (0.00055f * soft) * body_safe;
        if (prof < -0.30f) out.ao_drop = std::max(out.ao_drop, -prof * 8.0f);
      }
    } else if (is_panties) {
      // Low-rise European brief waistband contact (matched to `y_waist`, never indents bare navel at yn=1.005!)
      const float wf_p = smoothstep01(-0.026f, 0.026f, zn - 0.026f);
      const float uw_p = smoothstep01(0.015f, 0.150f, axn);
      const float y_wp = (0.950f + 0.018f * uw_p) * wf_p + (0.960f + 0.008f * uw_p) * (1.0f - wf_p);
      const float dy_wp = (yn - (y_wp - 0.007f)) * hs;
      if (std::fabs(dy_wp) < 0.026f && axn < 0.21f) {
        const float prof = mexican_hat_indent(dy_wp, 0.0075f);
        dn_garm += prof * (0.00060f * soft) * body_safe;
        if (prof < -0.30f) out.ao_drop = std::max(out.ao_drop, -prof * 8.0f);
      }
    } else {
      // Standard waistband compression for trousers, skirts, leggings, shorts & harnesses
      const bool is_harness = (st.outfit == CharacterOutfitPreset::LinaClimberHarness);
      const float dy_w = (yn - 1.005f) * hs;
      if (std::fabs(dy_w) < 0.052f && axn < 0.23f) {
        const float prof = mexican_hat_indent(dy_w, is_harness ? 0.016f : 0.012f);
        dn_garm += prof * ((is_harness ? 0.0038f : 0.0024f) * soft) * body_safe;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * 15.0f);
      }
    }
    if (std::fabs(dn_garm) > 1e-6f) {
      out.disp = out.disp + n_out * dn_garm;
      out.garm_mm = std::fabs(dn_garm) * 1000.0f;
    }
  }

  return out;
}

}  // namespace

SoftTissueBiomechanicsReport apply_living_soft_tissue_biomechanics(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBiomechanicsState& state) {
  SoftTissueBiomechanicsReport rep{};

  float body_ymin = 1e9f, body_ymax = -1e9f;
  bool found_skin = false;
  for (const auto& pt : skel.parts) {
    if (pt.name.rfind("Skin_", 0) != 0) continue;
    for (size_t i = 1u; i < pt.positions.size(); i += 3u) {
      const float y = pt.positions[i];
      if (!std::isfinite(y)) continue;
      body_ymin = std::min(body_ymin, y);
      body_ymax = std::max(body_ymax, y);
      found_skin = true;
    }
  }
  if (!found_skin || (body_ymax - body_ymin) < 0.6f) {
    rep.valid = true;
    return rep;
  }

  BiomechContext ctx{};
  ctx.hs = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  ctx.is_female = (genome.sex == BiologicalSex::Female);
  ctx.fat_frac = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.08, 0.50));
  const float age_f = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.5, 13.5));

  ctx.compliance = (state.tissue_compliance_01 >= 0.0f)
                       ? clamp01(state.tissue_compliance_01)
                       : clamp01(0.28f + 1.35f * (ctx.fat_frac - 0.12f) + 0.30f * smoothstep01(28.0f, 72.0f, age_f));
  ctx.tone = (state.muscle_tone_01 >= 0.0f)
                 ? clamp01(state.muscle_tone_01)
                 : clamp01((smmi - 5.5f) / 5.5f);

  ctx.gdir = norm3({state.gravity_dir[0], state.gravity_dir[1], state.gravity_dir[2]});
  ctx.dg = ctx.gdir - V3{0.0f, -1.0f, 0.0f};
  ctx.stand_w = clamp01(-ctx.gdir.y);
  ctx.supine_w = clamp01(-ctx.gdir.z);
  ctx.prone_w = clamp01(ctx.gdir.z);
  ctx.leg_profile = build_leg_centerline_profile(skel, ctx.hs);

  for (auto& pt : skel.parts) {
    const bool is_skin_body = (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_IntegumentLimbs");
    const bool is_skin_head = (pt.name == "Skin_HeadFace");
    const bool is_sat_body = state.sync_subcutaneous_sat &&
                             (pt.name == "Adipose_TorsoSubcutaneous" || pt.name == "Adipose_LimbsGluteal");
    if (!is_skin_body && !is_skin_head && !is_sat_body) continue;

    const size_t nv = pt.positions.size() / 3u;
    if (nv < 3u) continue;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const bool has_ao = (is_skin_body || is_skin_head) && (pt.vertex_ao.size() == nv);
    bool modified = false;

    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        ++rep.non_finite_verts;
        continue;
      }
      const V3 n_out = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                             : norm3({p.x, 0.0f, p.z});
      const auto ev = eval_living_field(p, n_out, is_skin_head, ctx, state);
      const float d_mm = len3(ev.disp) * 1000.0f;
      if (d_mm > 0.005f) {
        pt.positions[i * 3u] += ev.disp.x;
        pt.positions[i * 3u + 1u] += ev.disp.y;
        pt.positions[i * 3u + 2u] += ev.disp.z;
        modified = true;
        if (is_sat_body) {
          ++rep.sat_verts_deformed;
        } else {
          ++rep.skin_verts_deformed;
          rep.max_gravity_shift_mm = std::max(rep.max_gravity_shift_mm, ev.grav_mm);
          rep.max_muscle_bulge_mm = std::max(rep.max_muscle_bulge_mm, ev.mus_mm);
          rep.max_garment_indent_mm = std::max(rep.max_garment_indent_mm, ev.garm_mm);
          rep.max_total_disp_mm = std::max(rep.max_total_disp_mm, d_mm);
        }
        if (has_ao && ev.ao_drop > 0.5f) {
          const int cur = static_cast<int>(pt.vertex_ao[i]);
          pt.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur - static_cast<int>(std::lround(ev.ao_drop)), 28, 255));
        }
      }
    }

    if (modified && state.recompute_normals && pt.indices.size() >= 3u) {
      recompute_smooth_normals(pt);
    }
  }

  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

SoftTissueBiomechanicsReport apply_elastic_garment_soft_tissue_compression(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    CharacterOutfitPreset outfit) {
  SoftTissueBiomechanicsReport rep{};
  rep.valid = true;

  // Classify elastic compression level of the target garment (0 = loose non-compressive clothing)
  const bool is_onepiece_swim = (outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
                                 outfit == CharacterOutfitPreset::HannahNavySwimsuit);
  const bool is_panties = (outfit == CharacterOutfitPreset::HannahWhitePanties ||
                           outfit == CharacterOutfitPreset::HannahWhiteUnderwear);
  const bool is_bikini = (outfit == CharacterOutfitPreset::KiraSupSwimBarefoot);
  const bool is_athletic_tank = (outfit == CharacterOutfitPreset::HannahAthleticLeggings ||
                                 outfit == CharacterOutfitPreset::HannahTrailRunner);
  if (!is_onepiece_swim && !is_panties && !is_bikini && !is_athletic_tank) return rep;

  const float hs = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const bool is_female = (genome.sex == BiologicalSex::Female);
  const float fat_frac = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.08, 0.50));
  const float age_f = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float comp_scale = std::clamp(0.75f + 1.15f * (fat_frac - 0.14f) + 0.15f * smoothstep01(30.0f, 65.0f, age_f),
                                      0.72f, 1.25f);

  // Mammary & gluteal elastic compression magnitudes calibrated to real 4-way polyamide/elastane & cotton-elastane tension
  const float bust_comp_k = is_onepiece_swim ? 1.00f : (is_athletic_tank ? 0.68f : (is_bikini ? 0.45f : 0.0f));
  const float glute_comp_k = is_onepiece_swim ? 1.00f : (is_bikini ? 0.55f : (is_athletic_tank ? 0.35f : 0.16f));
  const float band_scale = std::clamp(0.88f + 1.10f * (fat_frac - 0.14f) + 0.12f * smoothstep01(30.0f, 65.0f, age_f),
                                      0.78f, 1.22f);

  // Measure live torso mid-Z matching `garment_swimsuit.cpp` (`yh in [0.92..1.38]`, `axh < 0.16`)
  // so elastic leg-opening indentation tracks the exact diagonal swimsuit binding curve!
  float z_mid = 0.0f;
  {
    double z_sum = 0.0;
    size_t z_cnt = 0u;
    for (const auto& pt : skel.parts) {
      if (pt.name != "Skin_IntegumentTorso" && pt.name != "Skin_IntegumentLimbs") continue;
      const size_t nv_z = pt.positions.size() / 3u;
      const bool has_jz = (pt.vertex_joint_id.size() == nv_z);
      for (size_t i = 0u; i < nv_z; ++i) {
        if (has_jz && pt.vertex_joint_id[i] >= 8u && pt.vertex_joint_id[i] <= 13u) continue;
        const float yh = pt.positions[i * 3u + 1u] / hs;
        const float axh = std::fabs(pt.positions[i * 3u]) / hs;
        if (yh >= 0.92f && yh <= 1.38f && axh < 0.16f) {
          z_sum += static_cast<double>(pt.positions[i * 3u + 2u]);
          ++z_cnt;
        }
      }
    }
    if (z_cnt > 12u) z_mid = static_cast<float>(z_sum / static_cast<double>(z_cnt));
  }

  for (auto& pt : skel.parts) {
    const bool is_skin_body = (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_IntegumentLimbs");
    const bool is_sat_body = (pt.name == "Adipose_TorsoSubcutaneous" || pt.name == "Adipose_LimbsGluteal" ||
                              pt.name == "Adipose_MammaryCooper");
    if (!is_skin_body && !is_sat_body) continue;

    const size_t nv = pt.positions.size() / 3u;
    if (nv < 3u) continue;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const bool has_j = (pt.vertex_joint_id.size() == nv);
    const bool has_ao = is_skin_body && (pt.vertex_ao.size() == nv);
    bool modified = false;

    for (size_t i = 0u; i < nv; ++i) {
      if (has_j && pt.vertex_joint_id[i] >= 8u && pt.vertex_joint_id[i] <= 13u) continue;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        ++rep.non_finite_verts;
        continue;
      }
      const V3 n_out = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                             : norm3({p.x, 0.0f, p.z});
      const float yn = p.y / hs;
      const float axn = std::fabs(p.x) / hs;
      const float zn = p.z / hs;
      const float zh_rel = (p.z - z_mid) / hs;
      const float sgn = (p.x >= 0.0f) ? 1.0f : -1.0f;

      // Strict 0.0000 mm neck-collar, wrist-cuff & ankle-cuff guard (never moves any open boundary!)
      const float trunk_safe = (1.0f - smoothstep01(1.425f, 1.460f, yn)) * smoothstep01(0.700f, 0.755f, yn);
      if (trunk_safe < 1e-4f) continue;

      V3 disp{0.0f, 0.0f, 0.0f};
      float skin_ao_drop = 0.0f;

      // A. Volume-conserving female mammary elastic compression + superior Cooper's ligament unloading
      if (is_female && bust_comp_k > 0.01f && yn > 1.135f && yn < 1.380f && zn > 0.015f && axn < 0.170f) {
        const float ant_w = smoothstep01(0.015f, 0.056f, zn) * smoothstep01(0.08f, 0.48f, n_out.z) * trunk_safe;
        if (ant_w > 1e-4f) {
          const float k = bust_comp_k * comp_scale * hs;
          if (is_onepiece_swim) {
            // Tight 4-way Lycra one-piece swimsuit chest panel: strong C2 anterior flattening of the full
            // bare mammary mound paired with volume-preserving superior, sternal-bridge, and lateral
            // perimeter dispersion (strictly 0.000 mm when bare/nude or in topless panties!).
            const float dy_b = yn - 1.232f;
            const float sig_yb = (dy_b >= 0.0f) ? 0.058f : 0.046f;
            const float dome = std::exp(-std::pow((axn - 0.078f) / 0.048f, 2.0f)) *
                               std::exp(-std::pow(dy_b / sig_yb, 2.0f)) *
                               smoothstep01(0.012f, 0.036f, axn) * ant_w;
            // Targeted lower-mid mammary apex compression matching compressed Lycra chest silhouette
            const float apex_lo = std::exp(-std::pow((axn - 0.084f) / 0.038f, 2.0f)) *
                                  std::exp(-std::pow((yn - 1.188f) / 0.028f, 2.0f)) *
                                  smoothstep01(0.020f, 0.044f, axn) * ant_w;
            // Medial-mid & lateral-cup athletic Lycra containment hug (strictly one-piece swimsuit only!)
            const float med_cup = std::exp(-std::pow((axn - 0.068f) / 0.034f, 2.0f)) *
                                  std::exp(-std::pow((yn - 1.274f) / 0.038f, 2.0f)) *
                                  smoothstep01(0.018f, 0.042f, axn) * ant_w;
            const float lat_cup = std::exp(-std::pow((axn - 0.114f) / 0.028f, 2.0f)) *
                                  std::exp(-std::pow((yn - 1.256f) / 0.034f, 2.0f)) * ant_w;
            // Volume-preserving lateral-inferior consolidation & slight superior slope dispersion
            const float lat_hold = std::exp(-std::pow((axn - 0.106f) / 0.030f, 2.0f)) *
                                   std::exp(-std::pow((yn - 1.228f) / 0.044f, 2.0f)) * ant_w;
            const float upper_spread = std::exp(-std::pow((axn - 0.072f) / 0.050f, 2.0f)) *
                                       std::exp(-std::pow((yn - 1.335f) / 0.026f, 2.0f)) *
                                       smoothstep01(0.014f, 0.040f, axn) * ant_w;
            // Gentle sternal-valley Lycra bridging lift (reduces bare inter-mammary dip under taut fabric)
            const float stern_bridge = std::exp(-std::pow(axn / 0.026f, 2.0f)) *
                                       std::exp(-std::pow((yn - 1.250f) / 0.046f, 2.0f)) * ant_w;
            // Lined opaque compression swimwear flattens protruding nipple papilla cleanly
            const float pap_flat = std::exp(-std::pow((axn - 0.080f) / 0.016f, 2.0f)) *
                                   std::exp(-std::pow((yn - 1.224f) / 0.016f, 2.0f)) * ant_w;
            disp.z += (-0.0172f * dome - 0.0078f * apex_lo - 0.0031f * med_cup - 0.0037f * lat_cup -
                       0.0026f * lat_hold - 0.0018f * pap_flat +
                       0.0006f * upper_spread + 0.0040f * stern_bridge) * k;
            disp.y += (0.0050f * dome * (0.45f + 0.55f * smoothstep01(1.255f, 1.185f, yn))) * k;
            disp.x += (sgn * (0.0010f * upper_spread - 0.0016f * lat_hold - 0.0016f * lat_cup)) * k;
          } else {
            const float dy_b = yn - 1.240f;
            const float sig_yb = (dy_b >= 0.0f) ? 0.056f : 0.038f;
            const float dome = std::exp(-std::pow((axn - 0.075f) / 0.047f, 2.0f)) *
                               std::exp(-std::pow(dy_b / sig_yb, 2.0f)) *
                               smoothstep01(0.014f, 0.042f, axn) * ant_w;
            const float upper_fill = std::exp(-std::pow((axn - 0.074f) / 0.046f, 2.0f)) *
                                     std::exp(-std::pow((yn - 1.294f) / 0.028f, 2.0f)) *
                                     smoothstep01(0.016f, 0.044f, axn) * ant_w;
            const float lat_hold = std::exp(-std::pow((axn - 0.108f) / 0.028f, 2.0f)) *
                                   std::exp(-std::pow((yn - 1.236f) / 0.042f, 2.0f)) * ant_w;
            const float imf_bridge = std::exp(-std::pow((yn - 1.180f) / 0.016f, 2.0f)) *
                                     smoothstep01(0.034f, 0.062f, axn) * (1.0f - smoothstep01(0.110f, 0.138f, axn)) *
                                     ant_w;
            disp.z += (-0.0076f * dome + 0.0017f * upper_fill - 0.0013f * lat_hold + 0.0007f * imf_bridge) * k;
            disp.y += (0.0030f * dome * (0.45f + 0.55f * smoothstep01(1.260f, 1.190f, yn))) * k;
            disp.x += (-sgn * 0.0014f * lat_hold) * k;
          }
        }
      }

      // A2. One-piece swimsuit upper-back scapular strap smoothing, circumferential Lycra waist hug,
      //     and lower-abdominal vertical panel compression (strictly one-piece swimsuit ONLY; 0.000 mm bare/panties!)
      if (is_onepiece_swim) {
        const float k_sw = comp_scale * hs;
        if (yn > 1.205f && yn < 1.375f && zh_rel < -0.018f && axn > 0.016f && axn < 0.155f) {
          const float post_sc = smoothstep01(-0.018f, -0.052f, zh_rel) * smoothstep01(0.15f, 0.55f, -n_out.z) * trunk_safe;
          if (post_sc > 1e-4f) {
            const float w_scap = std::exp(-std::pow((axn - 0.090f) / 0.046f, 2.0f)) *
                                 std::exp(-std::pow((yn - 1.292f) / 0.046f, 2.0f)) *
                                 smoothstep01(0.016f, 0.040f, axn) * (1.0f - smoothstep01(0.125f, 0.152f, axn)) *
                                 post_sc;
            disp.z += (0.0054f * w_scap) * k_sw;  // +Z smooths posterior scapular soft tissue under racerback Lycra
          }
        }
        // Gentle circumferential mid-waist Lycra panel tension (yn in [0.975..1.160], anterior & posterior)
        if (yn > 0.975f && yn < 1.165f && axn < 0.155f) {
          const float wx_w = (1.0f - smoothstep01(0.115f, 0.150f, axn)) * trunk_safe;
          const float wy_ant = smoothstep01(0.980f, 1.018f, yn) * (1.0f - smoothstep01(1.088f, 1.135f, yn)) * wx_w;
          const float wy_pos = smoothstep01(0.975f, 1.012f, yn) * (1.0f - smoothstep01(1.115f, 1.158f, yn)) * wx_w;
          if (wy_ant > 1e-4f || wy_pos > 1e-4f) {
            const float ant_w = smoothstep01(0.014f, 0.048f, zh_rel) * smoothstep01(0.16f, 0.55f, n_out.z);
            const float pos_w = smoothstep01(-0.014f, -0.048f, zh_rel) * smoothstep01(0.16f, 0.55f, -n_out.z);
            const float pos_lo = 1.0f + 0.45f * (1.0f - smoothstep01(1.020f, 1.075f, yn));
            disp.z += (-0.0019f * ant_w * wy_ant + 0.0020f * pos_lo * pos_w * wy_pos) * k_sw;
          }
        }
        if (yn > 0.835f && yn < 1.010f && zh_rel > 0.018f && axn < 0.145f) {
          const float ant_ab = smoothstep01(0.018f, 0.052f, zh_rel) * smoothstep01(0.18f, 0.58f, n_out.z) * trunk_safe;
          if (ant_ab > 1e-4f) {
            const float w_abd = std::exp(-std::pow(axn / 0.094f, 2.0f)) *
                                std::exp(-std::pow((yn - 0.912f) / 0.048f, 2.0f)) *
                                (1.0f - smoothstep01(0.105f, 0.138f, axn)) * ant_ab;
            disp.z += (-0.0100f * w_abd) * k_sw;  // -Z flattens lower abdominal panel gently under taut one-piece Lycra
          }
        }
      }

      // B. Volume-conserving elastic gluteal support, diagonal leg-opening elastic indentation trough
      //    (-2.0..-2.8 mm under the ~8.6 mm binding) & distal bare-cheek soft fullness cushion (+0.8..+1.1 mm)!
      //    Strictly clothed-only (0.000 mm when bare/nude) and synced 1:1 across Skin + Gluteal SAT!
      if (glute_comp_k > 0.05f && yn > 0.740f && yn < 0.960f && zh_rel < -0.020f && axn < 0.185f) {
        const float post_w = smoothstep01(-0.020f, -0.058f, zh_rel) * smoothstep01(0.14f, 0.52f, -n_out.z) * trunk_safe;
        if (post_w > 1e-4f) {
          const float axh_sm = std::sqrt(axn * axn + 0.008f * 0.008f) - 0.008f;
          const float u_lb = is_panties ? clamp01((axh_sm - 0.014f) / (0.166f - 0.014f))
                                        : clamp01((axh_sm - 0.016f) / (0.170f - 0.016f));
          const float y_leg_b = is_panties
                                    ? (0.793f + 0.126f * std::pow(u_lb, 1.50f) *
                                                    (1.0f - 0.025f * smoothstep01(0.80f, 1.00f, u_lb)))
                                    : (0.790f + 0.132f * std::pow(u_lb, 1.52f) *
                                                    (1.0f - 0.030f * smoothstep01(0.80f, 1.00f, u_lb)));
          const float slope_lb = (u_lb > 1e-4f)
                                     ? ((is_panties ? 1.243f : 1.303f) * std::pow(u_lb, is_panties ? 0.50f : 0.52f))
                                     : 0.0f;
          const float inv_hyp_b = 1.0f / std::sqrt(1.0f + slope_lb * slope_lb);
          const float d_perp_b = (yn - y_leg_b) * inv_hyp_b * hs;

          // Gate broad fabric glute support strictly to cloth-covered region above the leg opening
          const float cover_w = (is_onepiece_swim || is_panties)
                                    ? smoothstep01(is_panties ? (0.010f * hs) : (-0.002f * hs),
                                                   is_panties ? (0.028f * hs) : (0.018f * hs), d_perp_b)
                                    : 1.0f;
          const float gl_peak = std::exp(-std::pow((axn - 0.088f) / 0.055f, 2.0f)) *
                                std::exp(-std::pow((yn - 0.864f) / 0.044f, 2.0f)) *
                                smoothstep01(0.014f, 0.036f, axn) * post_w * cover_w;
          const float gl_low = std::exp(-std::pow((axn - 0.086f) / 0.052f, 2.0f)) *
                               std::exp(-std::pow((yn - 0.818f) / 0.026f, 2.0f)) *
                               smoothstep01(0.016f, 0.038f, axn) * post_w * cover_w;
          const float kg = glute_comp_k * comp_scale * hs;
          if (is_onepiece_swim) {
            const float gl_mid = std::exp(-std::pow((axn - 0.094f) / 0.064f, 2.0f)) *
                                 std::exp(-std::pow((yn - 0.826f) / 0.046f, 2.0f)) *
                                 smoothstep01(0.012f, 0.034f, axn) * post_w;
            disp.z += (0.0052f * gl_peak + (0.0062f + 0.0042f * cover_w) * gl_mid) * kg;
            disp.y += (0.0022f * gl_low) * kg;
          } else {
            disp.z += (0.0015f * gl_peak) * kg;  // +Z compresses upper/mid glute peak gently anteriorly
            disp.y += (0.0016f * gl_low) * kg;   // +Y lifts covered lower gluteal pole smoothly
          }

          if (is_onepiece_swim || is_panties) {
            // Smooth medial cleft taper (0 inside cleft) & lateral hip taper (0 at hip flank)
            const float band_x_env = smoothstep01(0.026f, 0.058f, axn) *
                                     (1.0f - smoothstep01(0.132f, 0.162f, axn));
            const float band_w = band_x_env * smoothstep01(-0.024f, -0.058f, zh_rel) *
                                 smoothstep01(0.18f, 0.54f, -n_out.z) * trunk_safe;
            if (band_w > 1e-4f) {
              // 1. Gaussian inward elastic trough directly beneath the ~8 mm rolled leg binding
              const float g_trough = std::exp(-std::pow((d_perp_b - 0.0034f * hs) / (0.0066f * hs), 2.0f));
              // 2. Volume-preserving soft adipose fullness cushion 10-22 mm distal below the elastic edge,
              //    transitioning organically into the crisp curved infragluteal fold without blunting it!
              const float y_ig = 0.768f + 0.019f * smoothstep01(0.036f, 0.128f, axn);
              const float ig_guard = smoothstep01(y_ig - 0.002f, y_ig + 0.014f, yn);
              const float g_cush = std::exp(-std::pow((d_perp_b + (is_panties ? 0.0155f : 0.0165f) * hs) /
                                                      ((is_panties ? 0.0086f : 0.0092f) * hs), 2.0f)) * ig_guard;
              const float kb = band_scale * hs * band_w;
              const float trough_amp = is_panties ? 0.00222f : 0.00258f;
              const float cush_amp = is_panties ? 0.00093f : 0.00106f;
              const float dn_band = (-trough_amp * g_trough + cush_amp * g_cush) * kb;
              disp = disp + n_out * dn_band;
              // Soft organic contact shadow right under the outer elastic rim on clothed skin
              const float ao_rim = std::exp(-std::pow((d_perp_b - 0.0014f * hs) / (0.0056f * hs), 2.0f)) * band_w;
              skin_ao_drop = std::max(skin_ao_drop, ao_rim * (is_panties ? 15.0f : 18.0f));
            }
          }
        }
      }

      // C. Subtle anterior inguinal leg-opening elastic hug & soft upper-thigh transition (swimsuit & panties)
      if ((is_onepiece_swim || is_panties) && yn > 0.760f && yn < 0.955f && zh_rel > 0.016f && axn < 0.175f) {
        const float ant_leg_w = smoothstep01(0.016f, 0.048f, zh_rel) * smoothstep01(0.16f, 0.52f, n_out.z) *
                                smoothstep01(0.024f, 0.052f, axn) * (1.0f - smoothstep01(0.130f, 0.160f, axn)) *
                                trunk_safe;
        if (ant_leg_w > 1e-4f) {
          const float axh_sm = std::sqrt(axn * axn + 0.008f * 0.008f) - 0.008f;
          const float u_lf = is_panties ? clamp01((axh_sm - 0.012f) / (0.166f - 0.012f))
                                        : clamp01((axh_sm - 0.011f) / (0.168f - 0.011f));
          const float y_leg_f = is_panties
                                    ? (0.802f + 0.117f * std::pow(u_lf, 0.76f) *
                                                    (1.0f - 0.025f * smoothstep01(0.80f, 1.00f, u_lf)))
                                    : (0.798f + 0.125f * std::pow(u_lf, 0.88f) *
                                                    (1.0f - 0.032f * smoothstep01(0.78f, 1.00f, u_lf)));
          const float d_perp_f = (yn - y_leg_f) * 0.76f * hs;
          const float g_tr_f = std::exp(-std::pow((d_perp_f - 0.0032f * hs) / (0.0062f * hs), 2.0f));
          const float g_cu_f = std::exp(-std::pow((d_perp_f + 0.0145f * hs) / (0.0084f * hs), 2.0f));
          const float kf = band_scale * hs * ant_leg_w;
          const float ant_tr = is_panties ? 0.00105f : 0.00115f;
          const float ant_cu = is_panties ? 0.00042f : 0.00046f;
          disp = disp + n_out * ((-ant_tr * g_tr_f + ant_cu * g_cu_f) * kf);
          skin_ao_drop = std::max(skin_ao_drop, g_tr_f * ant_leg_w * 9.0f);
        }
      }

      // D. Low-rise 14 mm flat elastic waistband hug (-1.1..-1.4 mm inward trough + ~+0.4 mm soft cushion above)
      //    Strictly clothed-only on `HannahWhitePanties` (0.000 mm when bare/nude!).
      if (is_panties && yn > 0.910f && yn < 1.020f && axn < 0.215f) {
        const float wf_p = smoothstep01(-0.026f, 0.026f, zh_rel);
        const float uw_p = smoothstep01(0.025f, 0.155f, axn);
        const float uw_p2 = uw_p * uw_p;
        const float y_wp = (0.954f + 0.011f * (0.45f * uw_p + 0.55f * uw_p2)) * wf_p +
                           (0.961f + 0.004f * uw_p2) * (1.0f - wf_p);
        const float d_wb = (yn - (y_wp - 0.0070f)) * hs;
        const float wb_env = trunk_safe * (1.0f - smoothstep01(0.185f, 0.215f, axn));
        if (wb_env > 1e-4f && std::fabs(d_wb) < 0.038f * hs) {
          const float g_wb_tr = std::exp(-std::pow(d_wb / (0.0078f * hs), 2.0f));
          const float g_wb_cu = std::exp(-std::pow((d_wb - 0.0135f * hs) / (0.0092f * hs), 2.0f));
          const float kw = band_scale * hs * wb_env;
          disp = disp + n_out * ((-0.00136f * g_wb_tr + 0.00043f * g_wb_cu) * kw);
          skin_ao_drop = std::max(skin_ao_drop, g_wb_tr * wb_env * 10.5f);
        }
      }

      const float d_mm = len3(disp) * 1000.0f;
      if (d_mm > 0.005f || skin_ao_drop > 0.5f) {
        if (d_mm > 0.005f) {
          pt.positions[i * 3u] += disp.x;
          pt.positions[i * 3u + 1u] += disp.y;
          pt.positions[i * 3u + 2u] += disp.z;
          modified = true;
          if (is_sat_body) {
            ++rep.sat_verts_deformed;
          } else {
            ++rep.skin_verts_deformed;
            rep.max_garment_indent_mm = std::max(rep.max_garment_indent_mm, d_mm);
            rep.max_total_disp_mm = std::max(rep.max_total_disp_mm, d_mm);
          }
        }
        if (has_ao && skin_ao_drop > 0.5f) {
          const int cur_ao = static_cast<int>(pt.vertex_ao[i]);
          pt.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao - static_cast<int>(std::lround(skin_ao_drop)), 48, 255));
        }
      }
    }

    if (modified && pt.indices.size() >= 3u) {
      recompute_smooth_normals(pt);
    }
  }

  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
