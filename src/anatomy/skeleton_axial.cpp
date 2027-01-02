// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_sdf_math.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace bs::anatomy::detail {

namespace {

struct FastAABB {
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};

  void expand(Vec3 p, float pad) noexcept {
    mn.x = std::min(mn.x, p.x - pad); mx.x = std::max(mx.x, p.x + pad);
    mn.y = std::min(mn.y, p.y - pad); mx.y = std::max(mx.y, p.y + pad);
    mn.z = std::min(mn.z, p.z - pad); mx.z = std::max(mx.z, p.z + pad);
  }
  void expand_seg(Vec3 a, Vec3 b, float pad) noexcept {
    expand(a, pad);
    expand(b, pad);
  }
};

inline float aabb_outside_dist_sq(Vec3 p, const FastAABB& b) noexcept {
  const float dx = std::max({b.mn.x - p.x, 0.0f, p.x - b.mx.x});
  const float dy = std::max({b.mn.y - p.y, 0.0f, p.y - b.mx.y});
  const float dz = std::max({b.mn.z - p.z, 0.0f, p.z - b.mx.z});
  return dx * dx + dy * dy + dz * dz;
}

inline bool aabb_can_skip_scaled(
    Vec3 p, const FastAABB& b, float cur_d, float min_aspect = 1.0f, float k_smin = 0.0f) noexcept {
  const float d2 = aabb_outside_dist_sq(p, b);
  const float thresh = cur_d + k_smin;
  if (thresh <= 0.0f) return d2 > 0.0f;
  return (d2 * (min_aspect * min_aspect)) >= (thresh * thresh);
}

struct FastFlatSeg {
  Vec3 a, ba, t_ax, n_ax, w_ax;
  float inv_ba2, inv_rt, inv_rw, min_r;
};

inline FastFlatSeg make_fast_flat(Vec3 a, Vec3 b, Vec3 normal_dir, float r_width, float r_thick) noexcept {
  FastFlatSeg s{};
  s.a = a;
  s.ba = b - a;
  s.inv_ba2 = 1.0f / std::max(dot3(s.ba, s.ba), 1e-10f);
  s.t_ax = norm3(s.ba);
  s.n_ax = norm3(normal_dir - s.t_ax * dot3(normal_dir, s.t_ax));
  s.w_ax = cross3(s.t_ax, s.n_ax);
  s.inv_rt = 1.0f / std::max(r_thick, 1e-5f);
  s.inv_rw = 1.0f / std::max(r_width, 1e-5f);
  s.min_r = std::min(r_thick, r_width);
  return s;
}

inline float eval_fast_flat(Vec3 p, const FastFlatSeg& s) noexcept {
  const Vec3 pa = p - s.a;
  const float h = std::clamp(dot3(pa, s.ba) * s.inv_ba2, 0.0f, 1.0f);
  const Vec3 d = pa - s.ba * h;
  const float dn = dot3(d, s.n_ax) * s.inv_rt;
  const float dw = dot3(d, s.w_ax) * s.inv_rw;
  const float dt = dot3(d, s.t_ax) * s.inv_rt;
  return (std::sqrt(dn * dn + dw * dw + dt * dt) - 1.0f) * s.min_r;
}

struct FastTri {
  Vec3 a, b, c, ba, cb, ac, nor, e0, e1, e2;
  float inv_ba2, inv_cb2, inv_ac2, inv_n2;
};

inline FastTri make_fast_tri(Vec3 a, Vec3 b, Vec3 c) noexcept {
  FastTri t{};
  t.a = a; t.b = b; t.c = c;
  t.ba = b - a; t.cb = c - b; t.ac = a - c;
  t.inv_ba2 = 1.0f / std::max(dot3(t.ba, t.ba), 1e-10f);
  t.inv_cb2 = 1.0f / std::max(dot3(t.cb, t.cb), 1e-10f);
  t.inv_ac2 = 1.0f / std::max(dot3(t.ac, t.ac), 1e-10f);
  t.nor = cross3(t.ba, t.ac);
  t.inv_n2 = 1.0f / std::max(dot3(t.nor, t.nor), 1e-10f);
  t.e0 = cross3(t.ba, t.nor);
  t.e1 = cross3(t.cb, t.nor);
  t.e2 = cross3(t.ac, t.nor);
  return t;
}

inline float eval_fast_tri(Vec3 p, const FastTri& t) noexcept {
  const Vec3 pa = p - t.a, pb = p - t.b, pc = p - t.c;
  const float s = signf(dot3(t.e0, pa)) + signf(dot3(t.e1, pb)) + signf(dot3(t.e2, pc));
  if (s < 2.0f) {
    const float t0 = std::clamp(dot3(t.ba, pa) * t.inv_ba2, 0.0f, 1.0f);
    const Vec3 d0 = t.ba * t0 - pa;
    const float t1 = std::clamp(dot3(t.cb, pb) * t.inv_cb2, 0.0f, 1.0f);
    const Vec3 d1 = t.cb * t1 - pb;
    const float t2 = std::clamp(dot3(t.ac, pc) * t.inv_ac2, 0.0f, 1.0f);
    const Vec3 d2 = t.ac * t2 - pc;
    return std::sqrt(std::min({dot3(d0, d0), dot3(d1, d1), dot3(d2, d2)}));
  }
  const float dp = dot3(t.nor, pa);
  return std::sqrt((dp * dp) * t.inv_n2);
}

inline bool vec3_eq(Vec3 a, Vec3 b) noexcept {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

struct PelvisWingCache {
  bool valid = false;
  float hs = 0.0f, ix = 0.0f, iz = 0.0f;
  Vec3 aiis{}, si_joint{}, piis{}, psis{};
  std::array<Vec3, 7> row_t{};
  std::array<FastTri, 24> tris{};
  std::array<FastAABB, 6> strip_box{};
  FastAABB wing_box{};
};

const PelvisWingCache& get_pelvis_wing_cache(const SkeletalLayout& L) noexcept {
  thread_local PelvisWingCache c{};
  if (c.valid && c.hs == L.h_scale && c.ix == L.inlet_rx && c.iz == L.inlet_rz) return c;
  c = PelvisWingCache{};
  c.valid = true;
  const float hs = L.h_scale;
  const float ix = L.inlet_rx;
  const float iz = L.inlet_rz;
  c.hs = hs; c.ix = ix; c.iz = iz;
  c.aiis = {ix + 0.036f * hs, 0.008f * hs, 0.034f * hs};
  c.si_joint = {ix * 0.62f, 0.014f * hs, -iz - 0.004f};
  c.piis = {ix * 0.72f, 0.026f * hs, -iz - 0.016f};
  c.psis = {ix * 0.85f, 0.056f * hs, -iz - 0.016f};

  const Vec3 row_b[7] = {
      c.aiis,
      {ix + 0.028f * hs, -0.012f * hs, 0.022f * hs},
      {ix + 0.022f * hs, -0.020f * hs, 0.004f * hs},
      {ix + 0.012f * hs, -0.010f * hs, -0.018f * hs},
      {ix * 0.84f, 0.002f * hs, -0.042f * hs},
      c.si_joint,
      c.piis,
  };
  const Vec3 row_m[7] = {
      {ix + 0.050f * hs, 0.034f * hs, 0.042f * hs},
      {ix + 0.057f * hs, 0.035f * hs, 0.026f * hs},
      {ix + 0.057f * hs, 0.036f * hs, 0.005f * hs},
      {ix + 0.048f * hs, 0.039f * hs, -0.019f * hs},
      {ix + 0.032f * hs, 0.043f * hs, -0.042f * hs},
      {ix + 0.010f * hs, 0.044f * hs, -0.058f * hs},
      {ix * 0.84f, 0.040f * hs, -iz - 0.014f},
  };
  c.row_t = {{
      {ix + 0.058f * hs, 0.058f * hs, 0.044f * hs},
      {ix + 0.068f * hs, 0.074f * hs, 0.028f * hs},
      {ix + 0.069f * hs, 0.084f * hs, 0.005f * hs},
      {ix + 0.060f * hs, 0.086f * hs, -0.020f * hs},
      {ix + 0.042f * hs, 0.079f * hs, -0.042f * hs},
      {ix + 0.018f * hs, 0.068f * hs, -0.059f * hs},
      c.psis,
  }};
  for (int i = 0; i < 6; ++i) {
    c.tris[i * 4 + 0] = make_fast_tri(row_b[i], row_b[i + 1], row_m[i + 1]);
    c.tris[i * 4 + 1] = make_fast_tri(row_b[i], row_m[i + 1], row_m[i]);
    c.tris[i * 4 + 2] = make_fast_tri(row_m[i], row_m[i + 1], c.row_t[i + 1]);
    c.tris[i * 4 + 3] = make_fast_tri(row_m[i], c.row_t[i + 1], c.row_t[i]);
    FastAABB sb{};
    sb.expand(row_b[i], 0.0f); sb.expand(row_b[i + 1], 0.0f);
    sb.expand(row_m[i], 0.0f); sb.expand(row_m[i + 1], 0.0f);
    sb.expand(c.row_t[i], 0.0f); sb.expand(c.row_t[i + 1], 0.0f);
    c.strip_box[static_cast<size_t>(i)] = sb;
    c.wing_box.expand(sb.mn, 0.0f);
    c.wing_box.expand(sb.mx, 0.0f);
  }
  return c;
}

}  // namespace

SkeletalLayout build_complete_layout(const BodyGenome& genome) {
  SkeletalLayout L{};
  L.m = synthesize_skeleton_metrics(genome);
  L.is_female = (genome.sex == BiologicalSex::Female);
  L.h_scale = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.72, 1.35));
  const float hs = L.h_scale;

  L.inlet_rx = static_cast<float>(0.5 * L.m.pelvis.transverse_inlet_mm * 1e-3);
  L.inlet_rz = static_cast<float>(0.5 * L.m.pelvis.obstetric_conjugate_mm * 1e-3);
  L.bispinous_half = static_cast<float>(0.5 * L.m.pelvis.bispinous_midpelvis_mm * 1e-3);
  L.outlet_half = static_cast<float>(0.5 * L.m.pelvis.outlet_transverse_mm * 1e-3);
  L.subpubic_rad = static_cast<float>(L.m.pelvis.subpubic_angle_deg * (kPi / 180.0));
  L.obt_rx = static_cast<float>(0.5 * L.m.pelvis.obturator_foramen_width_mm * 1e-3);
  L.obt_ry = static_cast<float>(0.5 * L.m.pelvis.obturator_foramen_height_mm * 1e-3);

  // Relaxin surge slightly widens symphysis & SI joint separation in late pregnancy
  const float relax_expand = static_cast<float>((L.m.foot.ligament_relaxin_multiplier - 1.0) * 0.00045);

  L.symphysis = {0.0f, -0.058f * hs, L.inlet_rz + 0.008f + relax_expand};
  L.sacrum_top = {0.0f, 0.028f * hs, -(L.inlet_rz + 0.006f)};
  L.acetabulum_r = {L.inlet_rx + 0.026f + relax_expand, -0.044f * hs, 0.006f};

  // Sexually dimorphic ischial tuberosity spread driven by subpubic angle & pelvic outlet width
  const float pub_bot_y = -0.072f * hs;
  const float dy_arch = 0.036f * hs;
  L.isch_y = pub_bot_y - dy_arch;
  L.isch_x = std::clamp(
      std::max(L.outlet_half + 0.008f,
               0.012f * hs + std::tan(L.subpubic_rad * 0.5f) * (dy_arch + 0.018f * hs)),
      0.052f * hs, L.inlet_rx + 0.016f * hs);

  // Position obturator foramen right in the geometric center of the closed ischiopubic ring
  const float obt_x = 0.46f * L.isch_x + 0.011f * hs;
  const float obt_y = 0.52f * (-0.047f * hs) + 0.48f * (pub_bot_y - dy_arch * 0.56f);
  const float obt_z = 0.55f * (L.symphysis.z - 0.003f) + 0.45f * (0.002f * hs);
  L.obturator_r = {obt_x, obt_y, obt_z};
  L.iliac_fossa_r = {L.inlet_rx + 0.050f * hs, 0.036f * hs, -0.002f * hs};
  L.inf_ramus_r_mid = {
      L.isch_x * 0.60f,
      pub_bot_y - dy_arch * 0.56f,
      (L.symphysis.z - 0.003f) * 0.62f + (0.002f * hs) * 0.38f,
  };

  // Build 24 articulated vertebrae (L5 -> C1) along physiological S-curve
  const float disc_fac = static_cast<float>(L.m.axial.vertebral_disc_height_factor);
  const float canal_r_lumbar = static_cast<float>(0.5 * L.m.axial.lumbar_canal_ap_mm * 1e-3);
  const float lordosis_boost =
      static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.014);

  float cur_y = L.sacrum_top.y + 0.016f * hs;
  L.spine.reserve(24);
  for (int i = 0; i < 24; ++i) {
    float z = L.sacrum_top.z + 0.012f;
    if (i < 5) {
      const float t = static_cast<float>(i) / 4.0f;
      z += (0.022f + lordosis_boost) * std::sin(t * kPi * 0.85f);
    } else if (i < 17) {
      const float t = static_cast<float>(i - 5) / 11.0f;
      z += 0.010f * (1.0f - t) - 0.030f * std::sin(t * kPi);
    } else {
      const float t = static_cast<float>(i - 17) / 6.0f;
      z += 0.015f * std::sin(t * kPi * 0.9f);
    }

    SpineNode sn{};
    sn.level = i;
    if (i < 5) {
      // Lumbar L5..L1
      const float k = 1.0f - 0.04f * static_cast<float>(i);
      sn.body_rx = 0.0235f * k * hs;
      sn.body_ry = 0.0135f * hs;
      sn.body_rz = 0.0175f * k * hs;
      sn.canal_r = canal_r_lumbar;
      sn.spinous_len = 0.030f * hs;
      sn.trans_len = 0.038f * hs;
      sn.pitch_rad = 0.06f;
    } else if (i < 17) {
      // Thoracic T12..T1
      const float t = static_cast<float>(i - 5) / 11.0f;
      sn.body_rx = (0.0195f - 0.0055f * t) * hs;
      sn.body_ry = (0.0115f - 0.0032f * t) * hs;
      sn.body_rz = (0.0150f - 0.0040f * t) * hs;
      sn.canal_r = canal_r_lumbar * 0.92f;
      sn.spinous_len = (0.031f - 0.003f * t) * hs;
      sn.trans_len = (0.030f - 0.004f * t) * hs;
      // Mid-thoracic T4-T9 spinous processes angle steeply downward
      sn.pitch_rad = 0.22f + 0.34f * std::sin(t * kPi);
    } else {
      // Cervical C7..C1
      const float t = static_cast<float>(i - 17) / 6.0f;
      sn.body_rx = (0.0128f - 0.0020f * t) * hs;
      sn.body_ry = (0.0072f - 0.0010f * t) * hs;
      sn.body_rz = (0.0095f - 0.0015f * t) * hs;
      sn.canal_r = canal_r_lumbar * 1.08f;
      sn.spinous_len = (i == 17) ? 0.026f * hs : ((0.020f - 0.007f * t) * hs);  // C7 vertebra prominens!
      sn.trans_len = (0.024f - 0.001f * t) * hs;
      sn.pitch_rad = 0.14f * (1.0f - t);
    }

    sn.center = {0.0f, cur_y, z};
    sn.canal = {0.0f, cur_y, z - sn.body_rz - sn.canal_r * 1.08f};
    L.spine.push_back(sn);

    const float disc_h = ((i < 5) ? 0.0082f : (i < 17 ? 0.0048f : 0.0040f)) * disc_fac * hs;
    cur_y += sn.body_ry * 2.0f + disc_h;
  }

  // Sternum & Thoracic Cage anterior reference
  const auto& t1 = L.spine[16];
  const auto& t2 = L.spine[15];
  const auto& t9 = L.spine[8];
  const float chest_ap_boost = L.is_female ? 0.0f : 0.010f * hs;
  L.manubrium_top = {0.0f, t1.center.y - 0.016f * hs, t1.center.z + 0.104f * hs + chest_ap_boost};
  L.xiphoid_tip = {0.0f, t9.center.y - 0.036f * hs, t9.center.z + 0.150f * hs + chest_ap_boost};

  // Cranium rests atop C1 Atlas with open foramen magnum aligned to C1 spinal canal
  const auto& c1 = L.spine.back();
  const auto& c4 = L.spine[20];
  L.foramen_magnum = {0.0f, c1.center.y + 0.015f * hs, c1.canal.z};
  L.cranium_center = {0.0f, L.foramen_magnum.y + 0.075f * hs, L.foramen_magnum.z + 0.024f * hs};
  L.cranial_vertex_y = L.cranium_center.y + 0.088f * hs;
  L.hyoid_center = {0.0f, c4.center.y + 0.004f * hs, c4.center.z + 0.044f * hs};
  // Exact center of open temporal passage behind the right zygomatic arch (strictly lateral to temporal wall)
  L.zygomatic_gap_r = {0.060f * hs, L.cranium_center.y - 0.028f * hs, L.cranium_center.z + 0.025f * hs};

  // Dimorphic Shoulder Girdle & Upper Limb Joints (Right side X > 0)
  L.shoulder_half_w = (L.is_female ? 0.170f : 0.196f) * hs;
  L.sternoclavicular_r = {0.019f * hs, L.manubrium_top.y + 0.004f * hs, L.manubrium_top.z + 0.002f * hs};
  L.humerus_head_r = {L.shoulder_half_w, t2.center.y - 0.014f * hs, t2.center.z + 0.006f * hs};
  L.glenoid_r = L.humerus_head_r + Vec3{-0.021f * hs, 0.001f * hs, -0.004f * hs};
  L.acromion_r = L.humerus_head_r + Vec3{0.008f * hs, 0.030f * hs, -0.008f * hs};
  L.scapula_blade_r = {L.shoulder_half_w * 0.62f, L.spine[12].center.y, L.spine[12].center.z - 0.044f * hs};

  const float l_hum = static_cast<float>(L.m.humerus_length_mm * 1e-3);
  const float l_fore = l_hum * 0.77f;
  // Natural relaxed abduction (~8 deg) + sexually dimorphic carrying angle (~11 deg F vs ~6 deg M)
  L.elbow_r = L.humerus_head_r + Vec3{0.036f * hs, -l_hum * 0.988f, -0.010f * hs};
  const float carry_dx = (L.is_female ? 0.034f : 0.022f) * hs;
  L.wrist_r = L.elbow_r + Vec3{carry_dx, -l_fore * 0.985f, 0.026f * hs};
  L.hand_center_r = L.wrist_r + Vec3{0.008f * hs, -0.072f * hs, 0.012f * hs};

  // Full Lower Limb Joints (Right side X > 0, calibrated directly to femur/tibia morphometry & floor)
  const float l_fem = static_cast<float>(L.m.femur_length_mm * 1e-3);
  const float l_tib = static_cast<float>(L.m.tibia_length_mm * 1e-3);
  L.femur_troch_maj_r = L.acetabulum_r + Vec3{0.046f * hs, -0.008f * hs, -0.004f * hs};
  L.femur_neck_base_r = L.acetabulum_r + Vec3{0.036f * hs, -0.034f * hs, -0.002f * hs};
  // Physiological Q-angle convergence from hip to knee
  const float knee_x = (L.is_female ? 0.080f : 0.086f) * hs;
  L.knee_r = {knee_x, L.acetabulum_r.y - l_fem * 0.965f, 0.004f * hs};
  L.patella_r = L.knee_r + Vec3{0.0f, 0.012f * hs, 0.036f * hs};
  L.tibia_top_r = L.knee_r + Vec3{0.0f, -0.024f * hs, -0.002f * hs};
  L.ankle_r = {knee_x * 0.94f, L.tibia_top_r.y - l_tib, -0.006f * hs};
  L.floor_y = L.ankle_r.y - 0.070f * hs;
  L.foot_center_r = {L.ankle_r.x, L.floor_y + 0.026f * hs, L.ankle_r.z + 0.074f * hs};

  return L;
}

// ============================================================================
// 1. Sculpted Dimorphic Pelvis, Sacrum, Coccyx & Pubic Fibrocartilage Symphysis
// ============================================================================

float eval_pelvis_sacrum_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const float ix = L.inlet_rx;
  const float iz = L.inlet_rz;
  const Vec3 acet = L.acetabulum_r;

  // 1. Iliac wing (ala ossis ilii): smooth 7-column x 3-row (24-triangle) concave shell (ZERO holes!)
  const auto& wc = get_pelvis_wing_cache(L);
  const Vec3 aiis = wc.aiis;
  const Vec3 si_joint = wc.si_joint;
  const Vec3 piis = wc.piis;
  const Vec3 psis = wc.psis;

  float d_ilium = 1e9f;
  // Tight AABB guard around the iliac wing shell for major speedup outside the upper pelvis
  if (q.y > -0.055f * hs && q.x > ix * 0.40f) {
    float d_wing = 1e9f;
    for (int i = 0; i < 6; ++i) {
      if (d_wing < 1e8f && aabb_can_skip_scaled(q, wc.strip_box[static_cast<size_t>(i)], d_wing, 1.0f, 0.0f)) {
        continue;
      }
      d_wing = std::min(d_wing, eval_fast_tri(q, wc.tris[i * 4 + 0]));
      d_wing = std::min(d_wing, eval_fast_tri(q, wc.tris[i * 4 + 1]));
      d_wing = std::min(d_wing, eval_fast_tri(q, wc.tris[i * 4 + 2]));
      d_wing = std::min(d_wing, eval_fast_tri(q, wc.tris[i * 4 + 3]));
    }
    d_ilium = d_wing - 0.0052f * hs;

    // Smooth curved iliac crest lip (6 segments -> silky curve!)
    for (int i = 0; i < 6; ++i) {
      d_ilium = smin(d_ilium, sd_tapered_capsule(q, wc.row_t[i], wc.row_t[i + 1], 0.0086f * hs, 0.0092f * hs), 0.007f);
    }
    d_ilium = smin(d_ilium, sd_tapered_capsule(q, psis, piis, 0.0090f * hs, 0.0100f * hs), 0.007f);
  }
  d_ilium = smin(d_ilium, sd_tapered_capsule(q, si_joint, acet, 0.0140f * hs, 0.0160f * hs), 0.010f);
  d_ilium = smin(d_ilium, sd_tapered_capsule(q, aiis, acet, 0.0110f * hs, 0.0140f * hs), 0.009f);

  // 2. Closed Watertight Ischiopubic Ring framing twin Obturator Foramina + dimorphic Subpubic Arch
  const Vec3 pub_sym_top{0.004f * hs, -0.048f * hs, L.symphysis.z};
  const Vec3 pub_sym_bot{0.004f * hs, -0.072f * hs, L.symphysis.z - 0.004f};
  const Vec3 pub_sup_mid{0.50f * (acet.x + 0.010f * hs), -0.047f * hs, 0.72f * pub_sym_top.z + 0.28f * acet.z};

  const float dy_arch = 0.036f * hs;
  const Vec3 isch_tub{L.isch_x, L.isch_y, 0.002f * hs};
  const Vec3 inf_ramus_1{
      L.isch_x * 0.42f,
      pub_sym_bot.y - dy_arch * 0.34f,
      pub_sym_bot.z * 0.80f + isch_tub.z * 0.20f,
  };
  const Vec3 inf_ramus_2{
      L.isch_x * 0.78f,
      pub_sym_bot.y - dy_arch * 0.78f,
      pub_sym_bot.z * 0.44f + isch_tub.z * 0.56f,
  };
  const Vec3 isch_post{0.55f * L.isch_x + 0.45f * acet.x, 0.50f * (L.isch_y + acet.y),
                       0.50f * (isch_tub.z + acet.z) - 0.006f * hs};
  const Vec3 isch_spine{L.bispinous_half + 0.007f, acet.y - 0.018f * hs, acet.z - 0.028f * hs};

  float d_ring = sd_tapered_capsule(q, acet, pub_sup_mid, 0.0135f * hs, 0.0085f * hs);
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sup_mid, pub_sym_top, 0.0085f * hs, 0.0098f * hs), 0.005f);
  // Pubic body (leaves a narrow 3-4 mm midline cleft filled by Pubic Symphysis Fibrocartilage!)
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sym_top, pub_sym_bot, 0.0098f * hs, 0.0090f * hs), 0.004f);
  // Continuous 3-segment curved inferior ischiopubic ramus closing bottom of obturator ring
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sym_bot, inf_ramus_1, 0.0085f * hs, 0.0082f * hs), 0.005f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, inf_ramus_1, inf_ramus_2, 0.0082f * hs, 0.0092f * hs), 0.005f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, inf_ramus_2, isch_tub, 0.0092f * hs, 0.0135f * hs), 0.005f);
  // Posterior ischial body rising into acetabulum + ischial spine
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_tub, isch_post, 0.0135f * hs, 0.0115f * hs), 0.006f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_post, acet, 0.0120f * hs, 0.0155f * hs), 0.007f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_post, isch_spine, 0.0092f * hs, 0.0055f * hs), 0.005f);

  float d_coxae = smin(d_ilium, d_ring, 0.009f);
  d_coxae = smin(d_coxae, sd_sphere(q, acet, 0.030f * hs), 0.008f);

  // 3. Sacrum (with sacral promontory + median sacral crest) & Coccyx
  const Vec3 sac_top = L.sacrum_top;
  const Vec3 sac_mid{0.0f, -0.022f * hs, sac_top.z - 0.024f * hs};
  const Vec3 sac_apex{0.0f, -0.068f * hs, sac_top.z - 0.016f * hs};
  const Vec3 coccyx{0.0f, -0.088f * hs, sac_top.z - 0.002f * hs};

  float d_sacrum = sd_tapered_capsule(p, sac_top, sac_mid, 0.022f * hs, 0.016f * hs);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(p, sac_mid, sac_apex, 0.016f * hs, 0.009f * hs), 0.008f);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(p, sac_apex, coccyx, 0.008f * hs, 0.0045f * hs), 0.005f);
  // Posterior median sacral crest ridge
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(
      p, {0.0f, sac_top.y - 0.008f * hs, sac_top.z - 0.026f * hs},
      {0.0f, sac_apex.y + 0.008f * hs, sac_apex.z - 0.014f * hs}, 0.0065f * hs, 0.004f * hs), 0.004f);
  // Sacral alae articulating with SI joints
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(
      q, {0.0f, sac_top.y - 0.008f * hs, sac_top.z - 0.006f * hs}, si_joint, 0.018f * hs, 0.015f * hs), 0.009f);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(
      q, {0.0f, sac_mid.y, sac_mid.z},
      {si_joint.x * 0.78f, sac_mid.y + 0.012f * hs, sac_mid.z + 0.006f * hs}, 0.014f * hs, 0.011f * hs), 0.008f);

  float d = smin(d_coxae, d_sacrum, 0.006f);

  // 4. Carve EXACT topological apertures:
  // (a) Twin Obturator Foramina cleanly nested inside the closed ischiopubic ring
  const float obt_rx_c = std::min(L.obt_rx * 0.74f, (L.isch_x - 0.020f * hs) * 0.36f);
  const float obt_ry_c = std::min(L.obt_ry * 0.58f, 0.0135f * hs);
  const float d_obt = sd_elliptic_cyl_z(q, L.obturator_r, obt_rx_c, obt_ry_c, 0.040f);
  d = smax(d, -d_obt, 0.0020f);

  // (b) True Pelvic Inlet -> Midpelvis -> Outlet Canal (funnels smoothly without touching inferior rami)
  const float t_funnel = std::clamp((-0.030f * hs - p.y) / (0.065f * hs), 0.0f, 1.0f);
  const float rx_canal = (ix * 0.92f) * (1.0f - t_funnel) + (L.outlet_half * 0.72f) * t_funnel;
  const float rz_canal = (iz * 0.92f) * (1.0f - t_funnel) + (iz * 0.72f) * t_funnel;
  const float zc_canal = -0.014f * hs * t_funnel;
  const float d_inlet = sd_elliptic_cyl_y(p, {0.0f, -0.030f * hs, zc_canal}, rx_canal, rz_canal, 0.075f * hs);
  d = smax(d, -d_inlet, 0.0040f);

  // (c) Hemispherical Acetabular Sockets with inferior acetabular notch
  const Vec3 socket_c = acet + Vec3{0.011f * hs, -0.004f * hs, 0.003f * hs};
  d = smax(d, -sd_sphere(q, socket_c, 0.0255f * hs), 0.003f);

  // (d) Greater & Lesser Sciatic Notches (above and below the ischial spine)
  const Vec3 g_sciatic{ix * 0.88f, -0.028f * hs, -iz * 0.56f};
  d = smax(d, -sd_sphere(q, g_sciatic, 0.016f * hs), 0.003f);
  const Vec3 l_sciatic{L.isch_x * 0.96f, L.isch_y + 0.020f * hs, acet.z - 0.022f * hs};
  d = smax(d, -sd_sphere(q, l_sciatic, 0.010f * hs), 0.0025f);

  // (e) Four pairs of Sacral Foramina
  for (int k = 0; k < 4; ++k) {
    const float t = static_cast<float>(k) / 3.0f;
    const Vec3 sf{
        (0.019f - 0.005f * t) * hs,
        (sac_top.y - 0.014f - 0.056f * t) * hs,
        sac_top.z - 0.018f * hs,
    };
    const float r_sf = (0.0052f - 0.0010f * t) * hs;
    d = smax(d, -sd_elliptic_cyl_z(q, sf, r_sf, r_sf * 1.1f, 0.028f), 0.0015f);
  }

  return d;
}

float eval_pubic_symphysis_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const float relax_w = static_cast<float>(0.0036 * hs + (L.m.foot.ligament_relaxin_multiplier - 1.0) * 0.00035);
  return sd_round_box(p, {0.0f, -0.060f * hs, L.symphysis.z - 0.0015f},
                      {relax_w, 0.0125f * hs, 0.0075f * hs}, 0.0025f * hs);
}

/// High-detail anatomically isolated Right Os pubis (Pubic Bone, FMA:16595):
/// pubic body + oval symphyseal surface, pubic crest, pubic tubercle, superior pubic ramus
/// with sharp pectineal line (pecten pubis) & iliopubic eminence, obturator crest/groove,
/// anterior acetabular contribution, and inferior pubic ramus framing the obturator margin.
float eval_pubic_bone_r_isolated_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 acet = L.acetabulum_r;
  const Vec3 sym_top{0.0045f * hs, -0.047f * hs, L.symphysis.z};
  const Vec3 sym_bot{0.0045f * hs, -0.073f * hs, L.symphysis.z - 0.004f};
  const Vec3 pub_tub{0.0185f * hs, -0.045f * hs, L.symphysis.z + 0.0035f * hs};  // Pubic tubercle!
  const Vec3 sup_mid{0.50f * (acet.x + 0.012f * hs), -0.046f * hs, 0.72f * sym_top.z + 0.28f * acet.z};
  const Vec3 iliopub_em{acet.x - 0.014f * hs, -0.042f * hs, acet.z + 0.016f * hs};  // Iliopubic eminence
  const Vec3 acet_ant{acet.x - 0.005f * hs, acet.y, acet.z + 0.008f * hs};

  const float dy_arch = 0.036f * hs;
  const Vec3 isch_tub{L.isch_x, L.isch_y, 0.002f * hs};
  const Vec3 inf_1{L.isch_x * 0.42f, sym_bot.y - dy_arch * 0.34f, sym_bot.z * 0.80f + isch_tub.z * 0.20f};
  const Vec3 inf_end{L.isch_x * 0.64f, sym_bot.y - dy_arch * 0.58f, sym_bot.z * 0.60f + isch_tub.z * 0.40f};

  // Flat triangular Pubic Body with symphyseal face
  float d = sd_flat_segment(p, sym_top, sym_bot, {0.15f, 0.0f, 0.98f}, 0.0105f * hs, 0.0068f * hs);
  d = smin(d, sd_flat_segment(p, sym_top, pub_tub, {0.0f, 0.2f, 0.98f}, 0.0082f * hs, 0.0062f * hs), 0.004f);
  d = smin(d, sd_sphere(p, pub_tub, 0.0052f * hs), 0.0025f);  // Prominent pubic tubercle
  // Superior Pubic Ramus + sharp superior Pectineal Line (Pecten pubis) ridge!
  d = smin(d, sd_tapered_capsule(p, pub_tub, sup_mid, 0.0086f * hs, 0.0078f * hs), 0.0045f);
  d = smin(d, sd_tapered_capsule(p, sup_mid, iliopub_em, 0.0078f * hs, 0.0112f * hs), 0.005f);
  d = smin(d, sd_tapered_capsule(p, iliopub_em, acet_ant, 0.0112f * hs, 0.0135f * hs), 0.005f);
  // Crisp sharp pectineal crest along posterosuperior edge of superior pubic ramus
  d = smin(d, sd_capsule(p, pub_tub + Vec3{0.0f, 0.0042f * hs, -0.003f * hs},
                         iliopub_em + Vec3{0.0f, 0.0055f * hs, -0.005f * hs}, 0.0026f * hs), 0.0025f);
  // Flat ribbon Inferior Pubic Ramus descending toward ischial ramus junction
  d = smin(d, sd_flat_segment(p, sym_bot, inf_1, {0.32f, 0.0f, 0.94f}, 0.0080f * hs, 0.0046f * hs), 0.004f);
  d = smin(d, sd_flat_segment(p, inf_1, inf_end, {0.48f, 0.0f, 0.88f}, 0.0075f * hs, 0.0044f * hs), 0.004f);
  // Carve medial symphyseal articular plane cleanly flat at x = 0.0018*hs
  d = smax(d, (0.0018f * hs) - p.x, 0.0015f);
  // Carve anteromedial obturator groove along inferior surface of superior pubic ramus
  d = smax(d, -sd_elliptic_cyl_z(p, L.obturator_r, L.obt_rx * 0.72f, L.obt_ry * 0.56f, 0.040f), 0.0020f);
  // Carve anterior acetabular articular crescent at lateral end
  d = smax(d, -sd_sphere(p, acet + Vec3{0.011f * hs, -0.004f * hs, 0.003f * hs}, 0.0255f * hs), 0.0025f);
  return d;
}

// ============================================================================
// 2. Articulated Spine (C1 Atlas, C2 Axis with Dens, C3-L5 Facets & Canal) + Discs
// ============================================================================

namespace {

struct CachedVertebra {
  Vec3 ped_a{}, ped_b{}, lam_mid{}, facet_sup{}, facet_inf{}, sp_tip{}, tp_tip{};
  float ped_r = 0.0f;
  float sp_r0 = 0.0f;
  float y_lo = 0.0f, y_hi = 0.0f;
  FastAABB box{};
};

struct SpineCache {
  bool valid = false;
  float hs = 0.0f;
  size_t count = 0u;
  Vec3 l5_c{}, c1_c{};
  std::array<CachedVertebra, 24> verts{};
};

const SpineCache& get_spine_cache(const SkeletalLayout& L) noexcept {
  thread_local SpineCache sc{};
  const size_t n = std::min<size_t>(24u, L.spine.size());
  if (sc.valid && sc.hs == L.h_scale && sc.count == n && n > 0u &&
      vec3_eq(sc.l5_c, L.spine.front().center) && vec3_eq(sc.c1_c, L.spine[n - 1u].center)) {
    return sc;
  }
  sc = SpineCache{};
  sc.valid = true;
  sc.hs = L.h_scale;
  sc.count = n;
  if (n > 0u) {
    sc.l5_c = L.spine.front().center;
    sc.c1_c = L.spine[n - 1u].center;
  }
  const float hs = L.h_scale;
  for (size_t i = 0u; i < n; ++i) {
    const auto& v = L.spine[i];
    auto& cv = sc.verts[i];
    cv.y_lo = v.center.y - 0.048f * hs;
    cv.y_hi = v.center.y + 0.048f * hs;
    const float r_can = v.canal_r;
    if (v.level == 23) {
      const Vec3 ring_c{0.0f, v.center.y, v.canal.z + 0.003f * hs};
      cv.box.expand(ring_c, r_can + 0.012f * hs);
      cv.box.expand({v.trans_len * 1.05f, v.center.y, v.canal.z + 0.001f * hs}, 0.006f * hs);
      cv.box.expand({-v.trans_len * 1.05f, v.center.y, v.canal.z + 0.001f * hs}, 0.006f * hs);
      continue;
    }
    cv.ped_a = {v.body_rx * 0.72f, v.center.y, v.center.z - v.body_rz * 0.50f};
    cv.ped_b = {r_can + 0.0052f * hs, v.center.y, v.canal.z - 0.002f * hs};
    cv.ped_r = std::max(0.0034f * hs, v.body_ry * 0.45f);
    cv.lam_mid = {0.0f, v.center.y - 0.001f * hs, v.canal.z - r_can - 0.0048f * hs};
    cv.facet_sup = {cv.ped_b.x * 0.96f, v.center.y + v.body_ry * 1.15f, cv.ped_b.z - 0.001f * hs};
    cv.facet_inf = {cv.ped_b.x * 0.92f, v.center.y - v.body_ry * 1.15f, cv.ped_b.z - 0.003f * hs};
    cv.sp_tip = {0.0f,
                 cv.lam_mid.y - v.spinous_len * std::sin(v.pitch_rad),
                 cv.lam_mid.z - v.spinous_len * std::cos(v.pitch_rad)};
    cv.sp_r0 = (v.level < 5) ? (cv.ped_r * 0.85f) : (cv.ped_r * 0.72f);
    cv.tp_tip = {v.trans_len, v.center.y, cv.ped_b.z - 0.005f * hs};

    const float pad_body = std::max({v.body_rx, v.body_ry, v.body_rz}) + 0.004f * hs;
    cv.box.expand(v.center, pad_body);
    cv.box.expand(cv.sp_tip, cv.sp_r0 + 0.004f * hs);
    cv.box.expand(cv.tp_tip, cv.ped_r + 0.004f * hs);
    cv.box.expand({-cv.tp_tip.x, cv.tp_tip.y, cv.tp_tip.z}, cv.ped_r + 0.004f * hs);
    cv.box.expand(cv.facet_sup, cv.ped_r + 0.004f * hs);
    cv.box.expand(cv.facet_inf, cv.ped_r + 0.004f * hs);
    if (v.level == 22) {
      cv.box.expand({0.0f, v.center.y + v.body_ry + 0.0145f * hs, v.center.z - 0.003f * hs}, 0.006f * hs);
    }
  }
  return sc;
}

float eval_vertebra_cached_sdf(const SpineNode& v, const CachedVertebra& cv, float hs, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float r_can = v.canal_r;

  // Special case 1: C1 Atlas (level == 23) — pure bony ring + lateral masses, NO vertebral body!
  if (v.level == 23) {
    const Vec3 ring_c{0.0f, v.center.y, v.canal.z + 0.003f * hs};
    float d = sd_elliptic_cyl_y(p, ring_c, r_can + 0.0095f * hs, r_can + 0.0085f * hs, 0.0058f * hs);
    d = smin(d, sd_ellipsoid(q, {r_can + 0.007f * hs, v.center.y, v.canal.z + 0.002f * hs},
                             {0.0075f * hs, 0.0075f * hs, 0.0085f * hs}), 0.003f);
    d = smin(d, sd_tapered_capsule(q, {r_can + 0.006f * hs, v.center.y, v.canal.z + 0.002f * hs},
                                   {v.trans_len * 1.05f, v.center.y, v.canal.z + 0.001f * hs},
                                   0.0045f * hs, 0.0032f * hs), 0.0025f);
    const float d_hole = sd_elliptic_cyl_y(p, ring_c, r_can * 1.05f, r_can * 1.15f, 0.018f * hs);
    d = smax(d, -d_hole, 0.0012f);
    const float d_tf = sd_elliptic_cyl_y(q, {v.trans_len * 0.78f, v.center.y, v.canal.z + 0.001f * hs},
                                         0.0026f * hs, 0.0026f * hs, 0.014f * hs);
    d = smax(d, -d_tf, 0.0008f);
    return d;
  }

  // Standard waisted flat-endplate vertebral body (L5..C2)
  const float dy_norm = std::clamp(std::fabs(p.y - v.center.y) / std::max(v.body_ry, 1e-4f), 0.0f, 1.0f);
  const float waist = 0.88f + 0.12f * dy_norm * dy_norm;
  const float bevel = 0.0020f * hs;
  float d = sd_elliptic_cyl_y(p, v.center, v.body_rx * waist - bevel, v.body_rz * waist - bevel,
                              std::max(0.002f, v.body_ry - bevel)) - bevel;

  if (v.level == 22) {
    const Vec3 dens_base{0.0f, v.center.y + v.body_ry * 0.6f, v.center.z - 0.002f * hs};
    const Vec3 dens_tip{0.0f, v.center.y + v.body_ry + 0.0145f * hs, v.center.z - 0.003f * hs};
    d = smin(d, sd_tapered_capsule(p, dens_base, dens_tip, 0.0052f * hs, 0.0040f * hs), 0.0025f);
  }

  d = smin(d, sd_capsule(q, cv.ped_a, cv.ped_b, cv.ped_r), 0.0025f);
  d = smin(d, sd_capsule(q, cv.ped_b, cv.lam_mid, cv.ped_r * 0.90f), 0.0025f);
  d = smin(d, sd_tapered_capsule(q, cv.ped_b, cv.facet_sup, cv.ped_r * 0.65f, cv.ped_r * 0.55f), 0.002f);
  d = smin(d, sd_tapered_capsule(q, cv.ped_b, cv.facet_inf, cv.ped_r * 0.65f, cv.ped_r * 0.55f), 0.002f);
  d = smin(d, sd_tapered_capsule(p, cv.lam_mid, cv.sp_tip, cv.sp_r0, 0.0026f * hs), 0.0025f);
  d = smin(d, sd_tapered_capsule(q, cv.ped_b, cv.tp_tip, cv.ped_r * 0.72f, 0.0028f * hs), 0.0025f);

  if (v.level >= 18 && v.level <= 22) {
    const float d_tf = sd_elliptic_cyl_y(q, {v.trans_len * 0.74f, v.center.y, cv.ped_b.z - 0.002f * hs},
                                         0.0022f * hs, 0.0022f * hs, 0.012f * hs);
    d = smax(d, -d_tf, 0.0007f);
  }

  const float d_canal = sd_elliptic_cyl_y(p, v.canal, r_can * 1.05f, r_can * 0.96f, v.body_ry * 2.1f);
  d = smax(d, -d_canal, 0.0014f);
  return d;
}

}  // namespace

float eval_single_vertebra_sdf(const SkeletalLayout& L, int level, Vec3 p) {
  if (level < 0 || level >= static_cast<int>(L.spine.size())) return 1e9f;
  const auto& sc = get_spine_cache(L);
  const size_t idx = static_cast<size_t>(level);
  return eval_vertebra_cached_sdf(L.spine[idx], sc.verts[idx], L.h_scale, p);
}

float eval_spine_bones_sdf(const SkeletalLayout& L, Vec3 p) {
  const auto& sc = get_spine_cache(L);
  float d = 1e9f;
  for (size_t i = 0u; i < sc.count; ++i) {
    const auto& cv = sc.verts[i];
    if (p.y < cv.y_lo || p.y > cv.y_hi) continue;
    if (d < 1e8f && aabb_can_skip_scaled(p, cv.box, d, 0.72f, 0.0f)) continue;
    d = std::min(d, eval_vertebra_cached_sdf(L.spine[i], cv, L.h_scale, p));
  }
  return d;
}

float eval_discs_sdf(const SkeletalLayout& L, Vec3 p) {
  float d = 1e9f;
  // 22 intervertebral discs between L5..C2 (no disc between C1 Atlas & C2 Axis!) + L5-S1 disc
  for (size_t i = 0; i + 2 < L.spine.size(); ++i) {
    const auto& a = L.spine[i];
    const auto& b = L.spine[i + 1];
    const Vec3 mid = (a.center + b.center) * 0.5f;
    if (std::fabs(p.y - mid.y) > 0.016f * L.h_scale) continue;
    const float half_h = std::max(0.0015f, 0.5f * (b.center.y - a.center.y) - 0.5f * (a.body_ry + b.body_ry) + 0.0005f);
    const float rx = 0.5f * (a.body_rx + b.body_rx) * 0.97f;
    const float rz = 0.5f * (a.body_rz + b.body_rz) * 0.97f;
    d = std::min(d, sd_elliptic_cyl_y(p, mid, rx, rz, half_h));
  }
  // L5-S1 lumbosacral disc
  if (!L.spine.empty()) {
    const auto& l5 = L.spine[0];
    const Vec3 mid{(l5.center.x + L.sacrum_top.x) * 0.5f,
                   (l5.center.y - l5.body_ry + L.sacrum_top.y) * 0.5f,
                   (l5.center.z + L.sacrum_top.z) * 0.5f};
    if (std::fabs(p.y - mid.y) <= 0.018f * L.h_scale) {
      d = std::min(d, sd_elliptic_cyl_y(p, mid, l5.body_rx * 0.96f, l5.body_rz * 0.94f, 0.0046f * L.h_scale));
    }
  }
  return d;
}

// ============================================================================
// 3. Thoracic Cage: 3-Part Sternum, Flat Ribbon 12-Pair Ribs & Costal Cartilage
// ============================================================================

namespace {

struct RibCurve {
  Vec3 pts[15];
  int num_pts = 15;
  Vec3 cart_start{};
  Vec3 cart_end{};
  bool has_cartilage = false;
  int rib_index = 0;  // 0 = Rib 1 .. 11 = Rib 12
};

RibCurve compute_rib_curve(const SkeletalLayout& L, int r) {
  RibCurve rc{};
  rc.rib_index = r;
  const float hs = L.h_scale;
  const float u = static_cast<float>(r) / 11.0f;  // 0 = Rib 1 (T1) .. 1 = Rib 12 (T12)
  const auto& v = L.spine[16 - r];

  const float sex_w = L.is_female ? 0.96f : 1.07f;
  const float rx_rib = (0.068f + 0.072f * std::sin(std::pow(u, 0.65f) * kPi * 0.88f)) * sex_w * hs;
  const float rz_rib = (0.056f + 0.048f * std::sin(std::pow(u, 0.72f) * kPi * 0.86f)) * sex_w * hs;
  const float y_drop = (0.022f + 0.046f * std::sin(u * kPi * 0.82f)) * hs;

  // True ribs 1-7 end at costochondral junction (~0.76 pi); false 8-10 (~0.68 pi); floating 11-12
  float max_ang = kPi * 0.76f;
  if (r >= 7 && r <= 9) max_ang = kPi * (0.68f - 0.04f * static_cast<float>(r - 7));
  if (r == 10) max_ang = kPi * 0.56f;
  if (r == 11) max_ang = kPi * 0.42f;

  const Vec3 center{0.0f, v.center.y, v.center.z + rz_rib * 0.72f};
  constexpr int kSegs = 14;
  rc.num_pts = kSegs + 1;
  for (int s = 0; s <= kSegs; ++s) {
    const float frac = static_cast<float>(s) / static_cast<float>(kSegs);
    const float ang = max_ang * frac;
    // Slight posterior bulge near rib angle behind vertebral transverse process
    const float post_bulge = 0.015f * hs * std::sin(std::clamp(frac * 3.0f, 0.0f, 1.0f) * kPi);
    const float px = std::max(0.012f * hs, rx_rib * std::sin(ang));
    const float pz = center.z - rz_rib * std::cos(ang) - post_bulge;
    const float py = v.center.y - y_drop * (0.25f * frac + 0.75f * frac * frac);
    rc.pts[s] = {px, py, pz};
  }
  rc.pts[0] = {v.body_rx * 0.85f, v.center.y, v.center.z - 0.002f * hs};

  // Costal cartilage connections (Ribs 1-7 -> sternum; Ribs 8-10 -> costal arch into Rib 7 junction)
  if (r <= 9) {
    rc.has_cartilage = true;
    rc.cart_start = rc.pts[kSegs];
    const float st_y_top = L.manubrium_top.y - 0.008f * hs;
    const float st_y_bot = L.xiphoid_tip.y + 0.032f * hs;
    const float st_z_top = L.manubrium_top.z;
    const float st_z_bot = L.xiphoid_tip.z + 0.006f * hs;
    if (r <= 6) {
      const float st_t = static_cast<float>(r) / 6.0f;
      rc.cart_end = {0.014f * hs * (1.0f - 0.25f * st_t),
                     st_y_top * (1.0f - st_t) + st_y_bot * st_t,
                     st_z_top * (1.0f - st_t) + st_z_bot * st_t};
    } else {
      // False ribs 8-10 join progressively along the sweeping costal arch toward Rib 7 sternal end
      const float f = static_cast<float>(r - 6) / 4.0f;  // 0.25, 0.50, 0.75
      rc.cart_end = {0.014f * hs + 0.044f * hs * f,
                     st_y_bot - 0.034f * hs * f,
                     st_z_bot - 0.012f * hs * f};
    }
  }
  return rc;
}

struct RibcageCache {
  bool valid = false;
  bool is_female = true;
  float hs = 0.0f;
  Vec3 manubrium_top{};
  Vec3 xiphoid_tip{};
  Vec3 t1_center{};
  Vec3 t12_center{};
  std::array<RibCurve, 12> curves{};
  std::array<std::array<FastFlatSeg, 14>, 12> rib_segs{};
  std::array<FastAABB, 12> rib_box{};
  std::array<float, 12> rib_aspect{};
  std::array<float, 12> rib_y_lo{};
  std::array<float, 12> rib_y_hi{};
  FastFlatSeg st_man{};
  FastFlatSeg st_body{};
  Vec3 man_top{}, ang_louis{}, body_bot{}, xiph_tip{};
  std::array<FastFlatSeg, 10> cart_seg0{};
  std::array<FastFlatSeg, 10> cart_seg1{};
  std::array<FastAABB, 10> cart_box{};
  float cart_aspect = 0.5f;
};

const RibcageCache& get_ribcage_cache(const SkeletalLayout& L) noexcept {
  thread_local RibcageCache c{};
  const Vec3 t1c = L.spine[16].center;
  const Vec3 t12c = L.spine[5].center;
  if (c.valid && c.is_female == L.is_female && c.hs == L.h_scale &&
      vec3_eq(c.manubrium_top, L.manubrium_top) && vec3_eq(c.xiphoid_tip, L.xiphoid_tip) &&
      vec3_eq(c.t1_center, t1c) && vec3_eq(c.t12_center, t12c)) {
    return c;
  }
  c = RibcageCache{};
  c.valid = true;
  c.is_female = L.is_female;
  c.hs = L.h_scale;
  c.manubrium_top = L.manubrium_top;
  c.xiphoid_tip = L.xiphoid_tip;
  c.t1_center = t1c;
  c.t12_center = t12c;

  const float hs = L.h_scale;
  c.man_top = L.manubrium_top;
  c.ang_louis = {0.0f, c.man_top.y - 0.042f * hs, c.man_top.z + 0.014f * hs};
  c.body_bot = {0.0f, L.xiphoid_tip.y + 0.030f * hs, L.xiphoid_tip.z + 0.006f * hs};
  c.xiph_tip = L.xiphoid_tip;
  c.st_man = make_fast_flat(c.man_top + Vec3{0.0f, -0.006f * hs, 0.0f}, c.ang_louis,
                            {0.0f, 0.15f, 1.0f}, 0.024f * hs, 0.0062f * hs);
  c.st_body = make_fast_flat(c.ang_louis, c.body_bot, {0.0f, 0.08f, 1.0f},
                             0.0165f * hs, 0.0055f * hs);

  const float rt = 0.0033f * hs;
  const float rw = 0.0054f * hs;
  const float c_pad = std::max(rt, rw);
  c.cart_aspect = rt / rw;
  const Vec3 n_front{0.25f, 0.0f, 0.97f};
  Vec3 prev_arch{};

  for (int r = 0; r < 12; ++r) {
    const auto& v = L.spine[16 - r];
    const RibCurve rc = compute_rib_curve(L, r);
    c.curves[static_cast<size_t>(r)] = rc;
    c.rib_y_lo[static_cast<size_t>(r)] = v.center.y - 0.090f * hs;
    c.rib_y_hi[static_cast<size_t>(r)] = v.center.y + 0.022f * hs;
    const float r_thick = (r == 0 ? 0.0040f : 0.0036f) * hs;
    const float r_width = (r == 0 ? 0.0072f : 0.0062f) * hs;
    const float pad = std::max(r_width, r_thick);
    c.rib_aspect[static_cast<size_t>(r)] = r_thick / r_width;
    FastAABB rb{};
    for (int s = 0; s < rc.num_pts - 1; ++s) {
      const Vec3 mid = (rc.pts[s] + rc.pts[s + 1]) * 0.5f;
      const Vec3 out_n = norm3({mid.x, 0.0f, mid.z - v.center.z - 0.04f * hs});
      c.rib_segs[static_cast<size_t>(r)][static_cast<size_t>(s)] =
          make_fast_flat(rc.pts[s], rc.pts[s + 1], out_n, r_width, r_thick);
      rb.expand_seg(rc.pts[s], rc.pts[s + 1], pad);
    }
    c.rib_box[static_cast<size_t>(r)] = rb;

    if (r < 10 && rc.has_cartilage) {
      const Vec3 mid{
          0.5f * (rc.cart_start.x + rc.cart_end.x),
          0.5f * (rc.cart_start.y + rc.cart_end.y) - ((r >= 5) ? 0.007f * hs : 0.002f * hs),
          0.5f * (rc.cart_start.z + rc.cart_end.z) + 0.006f * hs,
      };
      c.cart_seg0[static_cast<size_t>(r)] = make_fast_flat(rc.cart_start, mid, n_front, rw, rt);
      c.cart_seg1[static_cast<size_t>(r)] = make_fast_flat(mid, rc.cart_end, n_front, rw, rt);
      FastAABB cb{};
      cb.expand_seg(rc.cart_start, mid, c_pad);
      cb.expand_seg(mid, rc.cart_end, c_pad);
      if (r >= 7) cb.expand_seg(prev_arch, rc.cart_end, 0.0038f * hs);
      c.cart_box[static_cast<size_t>(r)] = cb;
      prev_arch = rc.cart_end;
    }
  }
  return c;
}

}  // namespace

float eval_ribcage_bones_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const auto& rc_cache = get_ribcage_cache(L);
  float d = 1e9f;

  // 1. Sculpted 3-Part Anatomical Sternum (Manubrium + Sternal Angle + Body + Xiphoid Process)
  if (q.x < 0.045f * hs && p.z > 0.015f * hs) {
    float d_st = eval_fast_flat(p, rc_cache.st_man);
    d_st = smin(d_st, sd_sphere(q, {0.018f * hs, rc_cache.man_top.y - 0.004f * hs, rc_cache.man_top.z}, 0.0085f * hs), 0.004f);
    d_st = smax(d_st, -sd_sphere(p, rc_cache.man_top + Vec3{0.0f, 0.008f * hs, 0.0f}, 0.012f * hs), 0.0025f);
    d_st = smin(d_st, eval_fast_flat(p, rc_cache.st_body), 0.003f);
    d_st = smin(d_st, sd_tapered_capsule(p, rc_cache.body_bot, rc_cache.xiph_tip, 0.0065f * hs, 0.0026f * hs), 0.0025f);
    d = std::min(d, d_st);
  }

  // 2. 12 pairs of flat ribbon-cross-section bony ribs (precomputed frames + conservative AABB culling)
  for (int r = 0; r < 12; ++r) {
    const size_t ru = static_cast<size_t>(r);
    if (p.y > rc_cache.rib_y_hi[ru] || p.y < rc_cache.rib_y_lo[ru]) continue;
    if (d < 1e8f && aabb_can_skip_scaled(q, rc_cache.rib_box[ru], d, rc_cache.rib_aspect[ru], 0.0f)) continue;
    float d_rib = d;
    const auto& segs = rc_cache.rib_segs[ru];
    for (int s = 0; s < 14; ++s) {
      d_rib = std::min(d_rib, eval_fast_flat(q, segs[static_cast<size_t>(s)]));
    }
    d = std::min(d, d_rib);
  }

  return d;
}

float eval_costal_cartilage_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  if (p.z < -0.01f * hs) return 0.10f;  // Costal cartilages live strictly on anterior chest wall
  const auto& rc_cache = get_ribcage_cache(L);
  float d = 1e9f;

  // Individual hyaline costal cartilage bars for ribs 1-10 + continuous anterior costal arch rim
  for (int r = 0; r < 10; ++r) {
    const auto& v = L.spine[16 - r];
    if (p.y > v.center.y + 0.020f * hs || p.y < v.center.y - 0.115f * hs) continue;
    const size_t ru = static_cast<size_t>(r);
    const float k_sm = (r >= 7) ? 0.0025f : 0.0f;
    if (d < 1e8f && aabb_can_skip_scaled(q, rc_cache.cart_box[ru], d, rc_cache.cart_aspect, k_sm)) continue;
    d = std::min(d, eval_fast_flat(q, rc_cache.cart_seg0[ru]));
    d = std::min(d, eval_fast_flat(q, rc_cache.cart_seg1[ru]));
    // Connect costal arch rim seamlessly between ribs 7, 8, 9, 10
    if (r >= 7) {
      d = smin(d, sd_capsule(q, rc_cache.curves[ru - 1u].cart_end, rc_cache.curves[ru].cart_end, 0.0038f * hs), 0.0025f);
    }
  }
  return d;
}

// ============================================================================
// 4. Museum-Grade Dimorphic Cranium, Open Zygomatic Arches, Mandible, 32 Teeth & Hyoid
// ============================================================================

namespace {

struct CraniumMandibleCache {
  bool valid = false;
  bool is_female = true;
  float hs = 0.0f;
  Vec3 c{};
  FastFlatSeg zyg_f1{}, zyg_f2{};
  FastFlatSeg mand_f1{}, mand_f2{};
  FastAABB mand_box{};
  float mand_aspect = 0.42f;
};

const CraniumMandibleCache& get_cranium_cache(const SkeletalLayout& L) noexcept {
  thread_local CraniumMandibleCache cc{};
  if (cc.valid && cc.is_female == L.is_female && cc.hs == L.h_scale && vec3_eq(cc.c, L.cranium_center)) {
    return cc;
  }
  cc = CraniumMandibleCache{};
  cc.valid = true;
  cc.is_female = L.is_female;
  cc.hs = L.h_scale;
  cc.c = L.cranium_center;
  const Vec3 c = L.cranium_center;
  const float hs = L.h_scale;
  const float sex_chin = L.is_female ? 0.011f * hs : 0.017f * hs;

  const Vec3 zyg_ant{0.044f * hs, c.y - 0.024f * hs, c.z + 0.064f * hs};
  const Vec3 zyg_mid{0.066f * hs, c.y - 0.026f * hs, c.z + 0.026f * hs};
  const Vec3 zyg_post{0.059f * hs, c.y - 0.024f * hs, c.z - 0.012f * hs};
  cc.zyg_f1 = make_fast_flat(zyg_ant, zyg_mid, {1.0f, 0.0f, 0.35f}, 0.0055f * hs, 0.0032f * hs);
  cc.zyg_f2 = make_fast_flat(zyg_mid, zyg_post, {1.0f, 0.0f, -0.15f}, 0.0052f * hs, 0.0030f * hs);

  const Vec3 chin_l{sex_chin * 0.65f, c.y - 0.097f * hs, c.z + 0.078f * hs};
  const Vec3 jaw_mid{0.030f * hs, c.y - 0.091f * hs, c.z + 0.055f * hs};
  const Vec3 gonion{0.044f * hs, c.y - 0.080f * hs, c.z + 0.012f * hs};
  const Vec3 tmj_condyle{0.049f * hs, c.y - 0.036f * hs, c.z - 0.004f * hs};
  const Vec3 coronoid{0.045f * hs, c.y - 0.040f * hs, c.z + 0.024f * hs};
  cc.mand_f1 = make_fast_flat(gonion, tmj_condyle, {1.0f, 0.0f, 0.0f}, 0.0095f * hs, 0.0042f * hs);
  cc.mand_f2 = make_fast_flat(gonion + Vec3{0.0f, 0.010f * hs, 0.012f * hs}, coronoid,
                              {1.0f, 0.0f, 0.0f}, 0.0075f * hs, 0.0036f * hs);
  cc.mand_box.expand({0.0f, c.y - 0.098f * hs, c.z + 0.082f * hs}, 0.0095f * hs);
  cc.mand_box.expand(chin_l, 0.0095f * hs);
  cc.mand_box.expand(jaw_mid, 0.0095f * hs);
  cc.mand_box.expand(gonion, 0.0105f * hs);
  cc.mand_box.expand(tmj_condyle, 0.0105f * hs);
  cc.mand_box.expand(coronoid, 0.0085f * hs);
  cc.mand_aspect = 0.0042f / 0.0095f;
  return cc;
}

struct Teeth32Cache {
  bool valid = false;
  float hs = 0.0f;
  Vec3 c{};
  float occ_y = 0.0f;
  std::array<Vec3, 8> up_c{}, up_r{}, lo_c{}, lo_r{};
};

const Teeth32Cache& get_teeth_cache(const SkeletalLayout& L) noexcept {
  thread_local Teeth32Cache tc{};
  if (tc.valid && tc.hs == L.h_scale && vec3_eq(tc.c, L.cranium_center)) return tc;
  tc = Teeth32Cache{};
  tc.valid = true;
  tc.hs = L.h_scale;
  tc.c = L.cranium_center;
  const Vec3 c = L.cranium_center;
  const float hs = L.h_scale;
  tc.occ_y = c.y - 0.0755f * hs;
  const float arch_z_back = c.z + 0.036f * hs;
  const float arch_z_front = c.z + 0.0825f * hs;
  const float arch_hw = 0.0272f * hs;

  constexpr float kTheta[8] = {0.11f, 0.29f, 0.48f, 0.68f, 0.88f, 1.10f, 1.32f, 1.52f};
  constexpr float kCrownW[8] = {0.0036f, 0.0029f, 0.0033f, 0.0033f, 0.0033f, 0.0044f, 0.0042f, 0.0038f};
  constexpr float kCrownD[8] = {0.0023f, 0.0022f, 0.0030f, 0.0036f, 0.0037f, 0.0044f, 0.0042f, 0.0038f};
  constexpr float kCrownH[8] = {0.0048f, 0.0044f, 0.0052f, 0.0042f, 0.0040f, 0.0038f, 0.0036f, 0.0034f};
  for (int k = 0; k < 8; ++k) {
    const float th = kTheta[k];
    const float tx_u = arch_hw * std::sin(th);
    const float tz_u = arch_z_back + (arch_z_front - arch_z_back) * std::pow(std::max(0.0f, std::cos(th)), 0.78f);
    const float cw = kCrownW[k] * hs;
    const float cd = kCrownD[k] * hs;
    const float ch = kCrownH[k] * hs;
    tc.up_c[static_cast<size_t>(k)] = {tx_u, tc.occ_y + ch * 0.90f, tz_u};
    tc.up_r[static_cast<size_t>(k)] = {cw * 0.88f, ch * 1.10f, cd * 0.86f};
    tc.lo_c[static_cast<size_t>(k)] = {tx_u * 0.93f, tc.occ_y - ch * 0.94f - 0.0010f * hs,
                                       arch_z_back + (tz_u - arch_z_back) * 0.94f};
    tc.lo_r[static_cast<size_t>(k)] = {cw * 0.80f, ch * 1.04f, cd * 0.80f};
  }
  return tc;
}

}  // namespace

float eval_cranium_mandible_sdf(const SkeletalLayout& L, Vec3 p) {
  const auto& cc = get_cranium_cache(L);
  const Vec3 c = L.cranium_center;
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const float sex_brow = L.is_female ? 0.0015f * hs : 0.0055f * hs;
  const float sex_chin = L.is_female ? 0.011f * hs : 0.017f * hs;

  // 1. Anatomically elongated Neurocranium (narrower frontal/temporal, wider parietal bosses, occipital bun)
  const Vec3 parietal_c{c.x, c.y + 0.010f * hs, c.z - 0.012f * hs};
  float d_vault = sd_ellipsoid(p, parietal_c, {0.068f * hs, 0.075f * hs, 0.088f * hs});
  // Frontal bone forehead dome
  d_vault = smin(d_vault, sd_ellipsoid(p, {c.x, c.y + 0.014f * hs, c.z + 0.022f * hs},
                                       {0.056f * hs, 0.066f * hs, 0.064f * hs}), 0.014f);
  // Subtle lateral temporal fossa indentations (shallow enough to preserve solid 5.5 mm temporal bone wall!)
  d_vault = smax(d_vault, -sd_ellipsoid(q, {0.085f * hs, c.y - 0.008f * hs, c.z + 0.022f * hs},
                                        {0.021f * hs, 0.032f * hs, 0.030f * hs}), 0.009f);
  // Subtle dimorphic supraorbital brow arch blended seamlessly into frontal bone
  d_vault = smin(d_vault, sd_capsule(q, {0.0f, c.y + 0.007f * hs, c.z + 0.072f * hs + sex_brow},
                                     {0.040f * hs, c.y + 0.006f * hs, c.z + 0.065f * hs + sex_brow * 0.45f},
                                     0.0062f * hs + sex_brow * 0.25f), 0.011f);
  // External occipital protuberance & posterior skull base
  d_vault = smin(d_vault, sd_ellipsoid(p, {c.x, c.y - 0.030f * hs, c.z - 0.062f * hs},
                                       {0.048f * hs, 0.034f * hs, 0.036f * hs}), 0.010f);
  // Mastoid processes projecting downward right behind the ear canals
  const Vec3 mastoid{0.052f * hs, c.y - 0.058f * hs, c.z - 0.028f * hs};
  d_vault = smin(d_vault, sd_tapered_capsule(q, {0.055f * hs, c.y - 0.034f * hs, c.z - 0.026f * hs},
                                             mastoid, 0.011f * hs, 0.006f * hs), 0.005f);

  // 2. Midface: Maxilla, Cheekbones (Zygoma), Nasal Bridge, Alveolar Ridge
  const Vec3 face_c{c.x, c.y - 0.034f * hs, c.z + 0.046f * hs};
  float d_face = sd_ellipsoid(p, face_c, {0.046f * hs, 0.036f * hs, 0.038f * hs});
  // Maxillary alveolar horseshoe arch (holds upper 16 teeth!)
  const Vec3 alv_c{c.x, c.y - 0.060f * hs, c.z + 0.052f * hs};
  d_face = smin(d_face, sd_elliptic_cyl_y(p, alv_c, 0.0315f * hs, 0.035f * hs, 0.0105f * hs), 0.005f);
  // Protruding paired Nasal Bones bridge & Anterior Nasal Spine (sleek osteological contour)
  d_face = smin(d_face, sd_tapered_capsule(
      p, {0.0f, c.y + 0.001f * hs, c.z + 0.076f * hs},
      {0.0f, c.y - 0.015f * hs, c.z + 0.083f * hs}, 0.0052f * hs, 0.0036f * hs), 0.005f);
  d_face = smin(d_face, sd_capsule(
      p, {0.0f, c.y - 0.048f * hs, c.z + 0.078f * hs},
      {0.0f, c.y - 0.049f * hs, c.z + 0.087f * hs}, 0.0025f * hs), 0.002f);

  // Sculpted Cheekbone (Zygomatic body) + TRUE OPEN ZYGOMATIC ARCH sweeping back to temporal bone!
  const Vec3 zyg_ant{0.044f * hs, c.y - 0.024f * hs, c.z + 0.064f * hs};
  const Vec3 zyg_orb_lat{0.048f * hs, c.y - 0.002f * hs, c.z + 0.063f * hs};
  float d_zyg = sd_tapered_capsule(q, zyg_ant, zyg_orb_lat, 0.0085f * hs, 0.0060f * hs);
  d_zyg = smin(d_zyg, eval_fast_flat(q, cc.zyg_f1), 0.0035f);
  d_zyg = smin(d_zyg, eval_fast_flat(q, cc.zyg_f2), 0.0035f);

  float d_cranium = smin(d_vault, d_face, 0.008f);
  d_cranium = smin(d_cranium, d_zyg, 0.0045f);

  // Carve hollow cranial vault (solid ~5.5-6.5 mm calvaria + intact temporal wall -> zero side hole!)
  d_cranium = smax(d_cranium, -sd_ellipsoid(p, parietal_c + Vec3{0.0f, 0.003f * hs, 0.003f * hs},
                                            {0.056f * hs, 0.064f * hs, 0.076f * hs}), 0.003f);

  // Carve guaranteed OPEN temporal archway behind zygomatic arch (strictly lateral to intact temporal bone wall!)
  const float d_zyg_gap = sd_elliptic_cyl_y(q, L.zygomatic_gap_r, 0.0052f * hs, 0.013f * hs, 0.014f * hs);
  d_cranium = smax(d_cranium, -d_zyg_gap, 0.0015f);

  // Carve recessed rounded-trapezoidal Orbital Cavities (eye sockets) + optic recess
  const Vec3 orb_c{0.0275f * hs, c.y - 0.010f * hs, c.z + 0.074f * hs};
  const float d_orb_front = sd_round_box(q, orb_c, {0.0102f * hs, 0.0085f * hs, 0.025f * hs}, 0.0072f * hs);
  const float d_orb_cone = sd_tapered_capsule(q, orb_c + Vec3{0.0f, 0.0f, 0.010f * hs},
                                              {0.013f * hs, c.y - 0.011f * hs, c.z + 0.036f * hs},
                                              0.0140f * hs, 0.0045f * hs);
  d_cranium = smax(d_cranium, -std::min(d_orb_front, d_orb_cone), 0.0032f);

  // Carve inverted-pear Piriform Nasal Aperture (narrow at bridge, wider at floor)
  const float d_nasal = std::min(
      sd_tapered_capsule(p, {0.0f, c.y - 0.016f * hs, c.z + 0.076f * hs},
                         {0.0f, c.y - 0.041f * hs, c.z + 0.076f * hs}, 0.0055f * hs, 0.0115f * hs),
      sd_elliptic_cyl_z(p, {0.0f, c.y - 0.035f * hs, c.z + 0.068f * hs}, 0.0105f * hs, 0.0125f * hs, 0.028f * hs));
  d_cranium = smax(d_cranium, -d_nasal, 0.0018f);
  // Restore thin vertical internal bony Nasal Septum (Vomer + perpendicular ethmoid plate) inside aperture!
  const float d_septum = sd_round_box(p, {0.0f, c.y - 0.031f * hs, c.z + 0.064f * hs},
                                      {0.0012f * hs, 0.014f * hs, 0.012f * hs}, 0.0005f * hs);
  d_cranium = std::min(d_cranium, d_septum);

  // Carve Oral Palate vault underneath maxilla (separates upper arch cleanly from mandible!)
  d_cranium = smax(d_cranium, -sd_elliptic_cyl_y(p, {0.0f, c.y - 0.076f * hs, c.z + 0.050f * hs},
                                                 0.022f * hs, 0.025f * hs, 0.016f * hs), 0.002f);

  // Carve External Acoustic Meatus (bilateral ear canals anterior to mastoid processes!)
  d_cranium = smax(d_cranium, -sd_elliptic_cyl_x(q, {0.058f * hs, c.y - 0.037f * hs, c.z - 0.015f * hs},
                                                 0.0052f * hs, 0.0052f * hs, 0.020f * hs), 0.0015f);

  // Carve EXACT OPEN Foramen Magnum at skull base aligned to C1 spinal canal
  const float fm_rx = static_cast<float>(0.5 * L.m.axial.foramen_magnum_transverse_mm * 1e-3);
  const float fm_rz = static_cast<float>(0.5 * L.m.axial.foramen_magnum_ap_mm * 1e-3);
  d_cranium = smax(d_cranium, -sd_elliptic_cyl_y(p, L.foramen_magnum, fm_rx, fm_rz, 0.030f * hs), 0.0025f);

  // Conservative skip of mandible when voxel is strictly closer to neurocranium/upper vault
  if (aabb_can_skip_scaled(q, cc.mand_box, d_cranium, cc.mand_aspect, 0.0f)) {
    return d_cranium;
  }

  // 3. Sculpted Articulated Mandible (separate joint at TMJ fossa, coronoid process, mandibular notch!)
  const Vec3 chin_l{sex_chin * 0.65f, c.y - 0.097f * hs, c.z + 0.078f * hs};
  const Vec3 jaw_mid{0.030f * hs, c.y - 0.091f * hs, c.z + 0.055f * hs};
  const Vec3 gonion{0.044f * hs, c.y - 0.080f * hs, c.z + 0.012f * hs};
  const Vec3 tmj_condyle{0.049f * hs, c.y - 0.036f * hs, c.z - 0.004f * hs};

  float d_mand = sd_capsule(q, {0.0f, c.y - 0.098f * hs, c.z + 0.082f * hs}, chin_l, 0.0085f * hs);
  d_mand = smin(d_mand, sd_tapered_capsule(q, chin_l, jaw_mid, 0.0082f * hs, 0.0088f * hs), 0.004f);
  d_mand = smin(d_mand, sd_tapered_capsule(q, jaw_mid, gonion, 0.0088f * hs, 0.0092f * hs), 0.004f);
  // Ascending mandibular ramus (flat vertical plate splitting into condyle + coronoid!)
  d_mand = smin(d_mand, eval_fast_flat(q, cc.mand_f1), 0.004f);
  d_mand = smin(d_mand, eval_fast_flat(q, cc.mand_f2), 0.0035f);
  // Rounded mandibular condylar head at TMJ
  d_mand = smin(d_mand, sd_ellipsoid(q, tmj_condyle, {0.0080f * hs, 0.0048f * hs, 0.0052f * hs}), 0.002f);
  // Carve crisp U-shaped mandibular notch between coronoid and condyle!
  d_mand = smax(d_mand, -sd_elliptic_cyl_x(q, {0.047f * hs, c.y - 0.038f * hs, c.z + 0.010f * hs},
                                           0.0085f * hs, 0.0085f * hs, 0.016f * hs), 0.0015f);
  // Carve interior sublingual cavity inside mandible U-arch
  d_mand = smax(d_mand, -sd_elliptic_cyl_y(p, {0.0f, c.y - 0.088f * hs, c.z + 0.044f * hs},
                                           0.022f * hs, 0.025f * hs, 0.018f * hs), 0.002f);

  return std::min(d_cranium, d_mand);
}

/// 32 Individual Adult Permanent Teeth (16 maxillary + 16 mandibular, glossy DentalEnamel ~2800 HU).
float eval_teeth_32_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 c = L.cranium_center;
  const float hs = L.h_scale;
  const float occ_y = c.y - 0.0755f * hs;
  // Fast tight bounding box reject
  if (std::fabs(p.y - occ_y) > 0.024f * hs || std::fabs(p.x) > 0.038f * hs ||
      p.z < c.z + 0.020f * hs || p.z > c.z + 0.095f * hs) {
    return 0.05f;
  }

  const auto& tc = get_teeth_cache(L);
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float lo_plane = occ_y - 0.0010f * hs;
  float d = 1e9f;
  for (int k = 0; k < 8; ++k) {
    const size_t ku = static_cast<size_t>(k);
    const float up_crown = sd_ellipsoid(q, tc.up_c[ku], tc.up_r[ku]);
    const float up_flat = std::max(up_crown, occ_y - p.y);
    d = std::min(d, up_flat);

    const float lo_crown = sd_ellipsoid(q, tc.lo_c[ku], tc.lo_r[ku]);
    const float lo_flat = std::max(lo_crown, p.y - lo_plane);
    d = std::min(d, lo_flat);
  }
  return d;
}

/// Delicate U-shaped Hyoid bone (FMA:52749) suspended in anterior neck at C3-C4.
float eval_hyoid_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 h = L.hyoid_center;
  const float hs = L.h_scale;
  if (std::fabs(p.y - h.y) > 0.025f * hs) return 0.05f;
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  // Anterior hyoid body + bilateral greater horns sweeping posteriorly & slightly superiorly
  const Vec3 body_r{0.009f * hs, h.y, h.z + 0.008f * hs};
  const Vec3 horn_tip{0.019f * hs, h.y + 0.007f * hs, h.z - 0.015f * hs};
  float d = sd_capsule(q, {0.0f, h.y, h.z + 0.010f * hs}, body_r, 0.0032f * hs);
  d = smin(d, sd_tapered_capsule(q, body_r, horn_tip, 0.0026f * hs, 0.0016f * hs), 0.0015f);
  return d;
}

}  // namespace bs::anatomy::detail
