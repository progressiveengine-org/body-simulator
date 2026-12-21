// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265359f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(Vec3 a) {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 cross3(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float signf(float x) {
  return (x < 0.0f) ? -1.0f : (x > 0.0f ? 1.0f : 0.0f);
}
/// Exact unsigned 3D distance from point `p` to triangle `(a, b, c)`.
inline float ud_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  const Vec3 ba = b - a, pa = p - a;
  const Vec3 cb = c - b, pb = p - b;
  const Vec3 ac = a - c, pc = p - c;
  const Vec3 nor = cross3(ba, ac);
  const float s = signf(dot3(cross3(ba, nor), pa)) +
                  signf(dot3(cross3(cb, nor), pb)) +
                  signf(dot3(cross3(ac, nor), pc));
  if (s < 2.0f) {
    auto edge_d2 = [](Vec3 e, Vec3 v) {
      const float t = std::clamp(dot3(e, v) / std::max(dot3(e, e), 1e-10f), 0.0f, 1.0f);
      const Vec3 d = e * t - v;
      return dot3(d, d);
    };
    return std::sqrt(std::min({edge_d2(ba, pa), edge_d2(cb, pb), edge_d2(ac, pc)}));
  }
  const float n2 = std::max(dot3(nor, nor), 1e-10f);
  const float dp = dot3(nor, pa);
  return std::sqrt((dp * dp) / n2);
}

inline float smin(float a, float b, float k) {
  if (k <= 1e-6f) return std::min(a, b);
  const float h = std::clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
  return -smin(-a, -b, k);
}

inline float sd_sphere(Vec3 p, Vec3 c, float r) {
  return len3(p - c) - r;
}

inline float sd_capsule(Vec3 p, Vec3 a, Vec3 b, float r) {
  const Vec3 pa = p - a, ba = b - a;
  const float h = std::clamp(dot3(pa, ba) / std::max(dot3(ba, ba), 1e-10f), 0.0f, 1.0f);
  return len3(pa - ba * h) - r;
}

inline float sd_tapered_capsule(Vec3 p, Vec3 a, Vec3 b, float r0, float r1) {
  const Vec3 pa = p - a, ba = b - a;
  const float h = std::clamp(dot3(pa, ba) / std::max(dot3(ba, ba), 1e-10f), 0.0f, 1.0f);
  const float r = r0 + (r1 - r0) * h;
  return len3(pa - ba * h) - r;
}

inline float sd_ellipsoid(Vec3 p, Vec3 c, Vec3 r) {
  const Vec3 q{(p.x - c.x) / r.x, (p.y - c.y) / r.y, (p.z - c.z) / r.z};
  const float k0 = len3(q);
  if (k0 < 1e-6f) return -std::min({r.x, r.y, r.z});
  const Vec3 q2{q.x / r.x, q.y / r.y, q.z / r.z};
  const float k1 = len3(q2);
  return k0 * (k0 - 1.0f) / std::max(k1, 1e-6f);
}

inline float sd_elliptic_cyl_z(Vec3 p, Vec3 c, float rx, float ry, float half_z) {
  const float dx = (p.x - c.x) / rx;
  const float dy = (p.y - c.y) / ry;
  const float d_xy = (std::sqrt(dx * dx + dy * dy) - 1.0f) * std::min(rx, ry);
  const float d_z = std::fabs(p.z - c.z) - half_z;
  return std::min(std::max(d_xy, d_z), 0.0f) +
         std::sqrt(std::max(d_xy, 0.0f) * std::max(d_xy, 0.0f) + std::max(d_z, 0.0f) * std::max(d_z, 0.0f));
}

inline float sd_elliptic_cyl_y(Vec3 p, Vec3 c, float rx, float rz, float half_y) {
  const float dx = (p.x - c.x) / rx;
  const float dz = (p.z - c.z) / rz;
  const float d_xz = (std::sqrt(dx * dx + dz * dz) - 1.0f) * std::min(rx, rz);
  const float d_y = std::fabs(p.y - c.y) - half_y;
  return std::min(std::max(d_xz, d_y), 0.0f) +
         std::sqrt(std::max(d_xz, 0.0f) * std::max(d_xz, 0.0f) + std::max(d_y, 0.0f) * std::max(d_y, 0.0f));
}

// ============================================================================
// Parametric Anatomical Bone SDF Fields (driven 100% by SkeletonMorphometry)
// ============================================================================

struct SpineNode {
  Vec3 center;     // Center of vertebral body
  Vec3 canal;      // Center of spinal canal (posterior to body)
  float pitch_rad; // Sagittal tilt
  float body_rx;
  float body_ry;
  float body_rz;
  float canal_r;
  float spinous_len;
  float trans_len;
  int level;       // 0 = L5 .. 4 = L1, 5 = T12 .. 16 = T1, 17 = C7 .. 23 = C1
};

struct SkeletalLayout {
  SkeletonMorphometry m;
  bool is_female = true;
  float h_scale = 1.0f;
  float inlet_rx = 0.067f;
  float inlet_rz = 0.058f;
  float bispinous_half = 0.053f;
  float outlet_half = 0.056f;
  float subpubic_rad = 1.57f;
  float obt_rx = 0.0175f;
  float obt_ry = 0.024f;
  Vec3 acetabulum_r{0.094f, -0.044f, 0.008f};
  Vec3 obturator_r{0.040f, -0.068f, 0.034f};
  Vec3 iliac_fossa_r{0.115f, 0.036f, 0.000f};
  Vec3 inf_ramus_r_mid{0.036f, -0.090f, 0.040f};
  Vec3 symphysis{0.0f, -0.056f, 0.064f};
  Vec3 sacrum_top{0.0f, 0.026f, -0.062f};
  Vec3 cranium_center{0.0f, 0.67f, 0.005f};
  Vec3 foramen_magnum{0.0f, 0.595f, -0.018f};
  float isch_x = 0.064f;
  float isch_y = -0.106f;
  std::vector<SpineNode> spine;  // 24 vertebrae (L5 -> C1)
};

SkeletalLayout build_layout(const BodyGenome& genome) {
  SkeletalLayout L{};
  L.m = synthesize_skeleton_metrics(genome);
  L.is_female = (genome.sex == BiologicalSex::Female);
  L.h_scale = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.72, 1.35));

  L.inlet_rx = static_cast<float>(0.5 * L.m.pelvis.transverse_inlet_mm * 1e-3);
  L.inlet_rz = static_cast<float>(0.5 * L.m.pelvis.obstetric_conjugate_mm * 1e-3);
  L.bispinous_half = static_cast<float>(0.5 * L.m.pelvis.bispinous_midpelvis_mm * 1e-3);
  L.outlet_half = static_cast<float>(0.5 * L.m.pelvis.outlet_transverse_mm * 1e-3);
  L.subpubic_rad = static_cast<float>(L.m.pelvis.subpubic_angle_deg * (kPi / 180.0));
  L.obt_rx = static_cast<float>(0.5 * L.m.pelvis.obturator_foramen_width_mm * 1e-3);
  L.obt_ry = static_cast<float>(0.5 * L.m.pelvis.obturator_foramen_height_mm * 1e-3);

  // Relaxin surge slightly widens symphysis & SI joint separation in late pregnancy
  const float relax_expand = static_cast<float>((L.m.foot.ligament_relaxin_multiplier - 1.0) * 0.00045);

  L.symphysis = {0.0f, -0.058f * L.h_scale, L.inlet_rz + 0.008f + relax_expand};
  L.sacrum_top = {0.0f, 0.028f * L.h_scale, -(L.inlet_rz + 0.006f)};
  L.acetabulum_r = {L.inlet_rx + 0.026f + relax_expand, -0.044f * L.h_scale, 0.006f};

  // Sexually dimorphic ischial tuberosity spread driven by subpubic angle & pelvic outlet width
  const float pub_bot_y = -0.072f * L.h_scale;
  const float dy_arch = 0.036f * L.h_scale;
  L.isch_y = pub_bot_y - dy_arch;
  L.isch_x = std::clamp(
      std::max(L.outlet_half + 0.008f,
               0.012f * L.h_scale + std::tan(L.subpubic_rad * 0.5f) * (dy_arch + 0.018f * L.h_scale)),
      0.052f * L.h_scale, L.inlet_rx + 0.016f * L.h_scale);

  // Position obturator foramen right in the geometric center of the closed ischiopubic ring
  const float obt_x = 0.46f * L.isch_x + 0.011f * L.h_scale;
  const float obt_y = 0.52f * (-0.047f * L.h_scale) + 0.48f * (pub_bot_y - dy_arch * 0.56f);
  const float obt_z = 0.55f * (L.symphysis.z - 0.003f) + 0.45f * (0.002f * L.h_scale);
  L.obturator_r = {obt_x, obt_y, obt_z};
  L.iliac_fossa_r = {L.inlet_rx + 0.050f * L.h_scale, 0.036f * L.h_scale, -0.002f * L.h_scale};
  L.inf_ramus_r_mid = {
      L.isch_x * 0.60f,
      pub_bot_y - dy_arch * 0.56f,
      (L.symphysis.z - 0.003f) * 0.62f + (0.002f * L.h_scale) * 0.38f,
  };

  // Build 24 articulated vertebrae (L5 -> C1) along physiological S-curve
  const float disc_fac = static_cast<float>(L.m.axial.vertebral_disc_height_factor);
  const float canal_r_lumbar = static_cast<float>(0.5 * L.m.axial.lumbar_canal_ap_mm * 1e-3);
  const float lordosis_boost =
      static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.014);

  float cur_y = L.sacrum_top.y + 0.016f * L.h_scale;
  L.spine.reserve(24);
  for (int i = 0; i < 24; ++i) {
    // u in [0, 1] from L5 up to C1
    const float u = static_cast<float>(i) / 23.0f;
    // Physiological sagittal curve: lumbar lordosis (+Z), thoracic kyphosis (-Z), cervical lordosis (+Z)
    float z = L.sacrum_top.z + 0.012f;
    if (i < 5) {
      const float t = static_cast<float>(i) / 4.0f;
      z += (0.022f + lordosis_boost) * std::sin(t * kPi * 0.85f);
    } else if (i < 17) {
      const float t = static_cast<float>(i - 5) / 11.0f;
      z += 0.010f * (1.0f - t) - 0.030f * std::sin(t * kPi);
    } else {
      const float t = static_cast<float>(i - 17) / 6.0f;
      z += 0.014f * std::sin(t * kPi * 0.9f);
    }

    SpineNode sn{};
    sn.level = i;
    if (i < 5) {
      // Lumbar L5..L1
      const float k = 1.0f - 0.04f * static_cast<float>(i);
      sn.body_rx = 0.0235f * k * L.h_scale;
      sn.body_ry = 0.0135f * L.h_scale;
      sn.body_rz = 0.0175f * k * L.h_scale;
      sn.canal_r = canal_r_lumbar;
      sn.spinous_len = 0.032f * L.h_scale;
      sn.trans_len = 0.038f * L.h_scale;
    } else if (i < 17) {
      // Thoracic T12..T1
      const float t = static_cast<float>(i - 5) / 11.0f;
      sn.body_rx = (0.0195f - 0.0055f * t) * L.h_scale;
      sn.body_ry = (0.0115f - 0.0032f * t) * L.h_scale;
      sn.body_rz = (0.0150f - 0.0040f * t) * L.h_scale;
      sn.canal_r = canal_r_lumbar * 0.92f;
      sn.spinous_len = (0.030f - 0.004f * t) * L.h_scale;
      sn.trans_len = (0.030f - 0.004f * t) * L.h_scale;
    } else {
      // Cervical C7..C1
      const float t = static_cast<float>(i - 17) / 6.0f;
      sn.body_rx = (0.0125f - 0.0020f * t) * L.h_scale;
      sn.body_ry = (0.0072f - 0.0010f * t) * L.h_scale;
      sn.body_rz = (0.0095f - 0.0015f * t) * L.h_scale;
      sn.canal_r = canal_r_lumbar * 1.05f;
      sn.spinous_len = (0.022f - 0.008f * t) * L.h_scale;
      sn.trans_len = (0.023f - 0.002f * t) * L.h_scale;
    }

    sn.center = {0.0f, cur_y, z};
    sn.canal = {0.0f, cur_y, z - sn.body_rz - sn.canal_r * 1.08f};
    sn.pitch_rad = (i >= 5 && i < 17) ? 0.25f : 0.05f;
    L.spine.push_back(sn);

    const float disc_h = ((i < 5) ? 0.0082f : (i < 17 ? 0.0048f : 0.0040f)) * disc_fac * L.h_scale;
    cur_y += sn.body_ry * 2.0f + disc_h;
    (void)u;
  }

  // Cranium rests directly atop C1 atlas with foramen magnum aligned to C1 spinal canal
  const auto& c1 = L.spine.back();
  L.foramen_magnum = {0.0f, c1.center.y + 0.016f * L.h_scale, c1.canal.z};
  L.cranium_center = {0.0f, L.foramen_magnum.y + 0.072f * L.h_scale, L.foramen_magnum.z + 0.026f * L.h_scale};
  return L;
}

/// Topologically exact bilateral Pelvis (left + right os coxae + sacrum/coccyx).
float eval_pelvis_sacrum_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const float ix = L.inlet_rx;
  const float iz = L.inlet_rz;

  // 1. Iliac wing (ala ossis ilii): watertight 16-triangle concave bone shell (ZERO spurious holes!)
  //    smoothly blended with thickened iliac crest arch, ASIS/AIIS/PSIS, acetabular dome, and sciatic buttress.
  const Vec3 acet = L.acetabulum_r;
  const Vec3 aiis{ix + 0.036f * hs, 0.008f * hs, 0.034f * hs};
  const Vec3 acet_sup{ix + 0.022f * hs, -0.020f * hs, 0.008f * hs};
  const Vec3 arcuate_post{ix + 0.005f * hs, -0.004f * hs, -0.028f * hs};
  const Vec3 si_joint{ix * 0.62f, 0.014f * hs, -iz - 0.004f};
  const Vec3 piis{ix * 0.72f, 0.026f * hs, -iz - 0.016f * hs};

  const Vec3 mid_0{ix + 0.052f * hs, 0.034f * hs, 0.042f * hs};
  const Vec3 mid_1{ix + 0.056f * hs, 0.032f * hs, 0.014f * hs};
  const Vec3 mid_2{ix + 0.048f * hs, 0.038f * hs, -0.018f * hs};
  const Vec3 mid_3{ix + 0.024f * hs, 0.042f * hs, -0.048f * hs};
  const Vec3 mid_4{ix * 0.84f, 0.040f * hs, -iz - 0.014f};

  const Vec3 asis{ix + 0.058f * hs, 0.058f * hs, 0.044f * hs};
  const Vec3 crest_ant{ix + 0.068f * hs, 0.080f * hs, 0.016f * hs};
  const Vec3 crest_mid{ix + 0.062f * hs, 0.086f * hs, -0.018f * hs};
  const Vec3 crest_post{ix + 0.030f * hs, 0.072f * hs, -0.048f * hs};
  const Vec3 psis{ix * 0.86f, 0.054f * hs, -iz - 0.016f};

  const Vec3 row_b[5] = {aiis, acet_sup, arcuate_post, si_joint, piis};
  const Vec3 row_m[5] = {mid_0, mid_1, mid_2, mid_3, mid_4};
  const Vec3 row_t[5] = {asis, crest_ant, crest_mid, crest_post, psis};

  float d_wing_shell = 1e9f;
  for (int i = 0; i < 4; ++i) {
    // Lower quad (row_b -> row_m) split into 2 seamless triangles
    d_wing_shell = std::min(d_wing_shell, ud_triangle(q, row_b[i], row_b[i + 1], row_m[i + 1]));
    d_wing_shell = std::min(d_wing_shell, ud_triangle(q, row_b[i], row_m[i + 1], row_m[i]));
    // Upper quad (row_m -> row_t) split into 2 seamless triangles
    d_wing_shell = std::min(d_wing_shell, ud_triangle(q, row_m[i], row_m[i + 1], row_t[i + 1]));
    d_wing_shell = std::min(d_wing_shell, ud_triangle(q, row_m[i], row_t[i + 1], row_t[i]));
  }
  // Anatomically thin translucent iliac fossa (~5.6 mm half-thickness -> ~11 mm cortical+trabecular wing)
  float d_ilium = d_wing_shell - 0.0056f * hs;

  // Thickened sculpted iliac crest lip, anterior/posterior spines, and dense sciatic load buttress
  for (int i = 0; i < 4; ++i) {
    d_ilium = smin(d_ilium, sd_tapered_capsule(q, row_t[i], row_t[i + 1], 0.0092f * hs, 0.0098f * hs), 0.008f);
  }
  d_ilium = smin(d_ilium, sd_tapered_capsule(q, si_joint, acet, 0.0145f * hs, 0.0165f * hs), 0.011f);
  d_ilium = smin(d_ilium, sd_tapered_capsule(q, aiis, acet, 0.0115f * hs, 0.0145f * hs), 0.010f);
  d_ilium = smin(d_ilium, sd_tapered_capsule(q, psis, piis, 0.0095f * hs, 0.0105f * hs), 0.008f);

  // 2. Closed Watertight Ischiopubic Ring framing twin Obturator Foramina + exact dimorphic Subpubic Arch!
  const Vec3 pub_sym_top{0.0f, -0.048f * hs, L.symphysis.z};
  const Vec3 pub_sym_bot{0.0f, -0.072f * hs, L.symphysis.z - 0.004f};
  const Vec3 pub_sup_mid{0.50f * (acet.x + 0.010f * hs), -0.047f * hs, 0.72f * pub_sym_top.z + 0.28f * acet.z};

  const float dy_arch = 0.036f * hs;
  const Vec3 isch_tub{L.isch_x, L.isch_y, 0.002f * hs};
  // Curved anterolateral inferior ischiopubic ramus staying cleanly outside the tapered pelvic outlet!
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
  const Vec3 isch_spine{L.bispinous_half + 0.008f, acet.y - 0.018f * hs, acet.z - 0.028f * hs};

  // Superior pubic ramus (acetabulum -> pubic symphysis superior border)
  float d_ring = sd_tapered_capsule(q, acet, pub_sup_mid, 0.0135f * hs, 0.0085f * hs);
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sup_mid, pub_sym_top, 0.0085f * hs, 0.0102f * hs), 0.005f);
  // Pubic body & midline symphysis pubis (clean unified bridge with zero double-prong artifact)
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sym_top, pub_sym_bot, 0.0102f * hs, 0.0092f * hs), 0.004f);
  // Continuous 3-segment curved inferior ischiopubic ramus closing bottom of obturator ring!
  d_ring = smin(d_ring, sd_tapered_capsule(q, pub_sym_bot, inf_ramus_1, 0.0086f * hs, 0.0082f * hs), 0.005f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, inf_ramus_1, inf_ramus_2, 0.0082f * hs, 0.0092f * hs), 0.005f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, inf_ramus_2, isch_tub, 0.0092f * hs, 0.0135f * hs), 0.005f);
  // Posterior ischial body rising cleanly behind obturator foramen into acetabulum + ischial spine
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_tub, isch_post, 0.0135f * hs, 0.0115f * hs), 0.006f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_post, acet, 0.0120f * hs, 0.0155f * hs), 0.007f);
  d_ring = smin(d_ring, sd_tapered_capsule(q, isch_post, isch_spine, 0.0095f * hs, 0.0060f * hs), 0.005f);

  // Acetabular outer rim mass
  float d_coxae = smin(d_ilium, d_ring, 0.009f);
  d_coxae = smin(d_coxae, sd_sphere(q, acet, 0.030f * hs), 0.008f);

  // 3. Sacrum & Coccyx bridging posterior pelvic ring
  const Vec3 sac_top = L.sacrum_top;
  const Vec3 sac_mid{0.0f, -0.022f * hs, sac_top.z - 0.024f * hs};
  const Vec3 sac_apex{0.0f, -0.068f * hs, sac_top.z - 0.016f * hs};
  const Vec3 coccyx{0.0f, -0.088f * hs, sac_top.z - 0.002f * hs};

  float d_sacrum = sd_tapered_capsule(p, sac_top, sac_mid, 0.022f * hs, 0.016f * hs);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(p, sac_mid, sac_apex, 0.016f * hs, 0.009f * hs), 0.008f);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(p, sac_apex, coccyx, 0.008f * hs, 0.0045f * hs), 0.005f);
  // Sacral alae (wings articulating with SI joints)
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(q, {0.0f, sac_top.y - 0.008f * hs, sac_top.z - 0.006f * hs},
                                               si_joint, 0.018f * hs, 0.015f * hs), 0.009f);
  d_sacrum = smin(d_sacrum, sd_tapered_capsule(q, {0.0f, sac_mid.y, sac_mid.z},
                                               {si_joint.x * 0.78f, sac_mid.y + 0.012f * hs, sac_mid.z + 0.006f * hs},
                                               0.014f * hs, 0.011f * hs), 0.008f);

  float d = smin(d_coxae, d_sacrum, 0.006f);

  // 4. Carve EXACT topological apertures without breaching the closed ischiopubic ring or iliac wings:
  // (a) Twin Obturator Foramina cleanly nested inside the closed ischiopubic ring (8-12 mm solid wall all around)
  const float obt_rx_c = std::min(L.obt_rx * 0.74f, (L.isch_x - 0.020f * hs) * 0.36f);
  const float obt_ry_c = std::min(L.obt_ry * 0.58f, 0.0135f * hs);
  const float d_obt = sd_elliptic_cyl_z(q, L.obturator_r, obt_rx_c, obt_ry_c, 0.040f);
  d = smax(d, -d_obt, 0.0020f);

  // (b) True Pelvic Inlet -> Midpelvis -> Outlet Canal (anatomically tapers & clears anterior inferior pubic rami!)
  const float t_funnel = std::clamp((-0.030f * hs - p.y) / (0.065f * hs), 0.0f, 1.0f);
  const float rx_canal = (ix * 0.92f) * (1.0f - t_funnel) + (L.outlet_half * 0.72f) * t_funnel;
  const float rz_canal = (iz * 0.92f) * (1.0f - t_funnel) + (iz * 0.72f) * t_funnel;
  const float zc_canal = -0.014f * hs * t_funnel;
  const float d_inlet = sd_elliptic_cyl_y(p, {0.0f, -0.030f * hs, zc_canal}, rx_canal, rz_canal, 0.075f * hs);
  d = smax(d, -d_inlet, 0.0040f);

  // (c) Hemispherical Acetabular Sockets facing laterally & inferiorly
  const Vec3 socket_c = acet + Vec3{0.011f * hs, -0.004f * hs, 0.003f * hs};
  d = smax(d, -sd_sphere(q, socket_c, 0.0255f * hs), 0.003f);

  // (d) Greater Sciatic Notch carving between posterior ilium and ischial spine
  const Vec3 sciatic_c{ix * 0.88f, -0.028f * hs, -iz * 0.56f};
  d = smax(d, -sd_sphere(q, sciatic_c, 0.016f * hs), 0.003f);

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

/// Evaluates SDF of a single sculpted vertebra (waisted flat-endplate body + pedicles + laminae + processes + open canal).
float eval_vertebra_sdf(const SpineNode& v, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  // Anatomically waisted cylindrical vertebral body with flat superior/inferior endplates & beveled rims
  const float dy_norm = std::clamp(std::fabs(p.y - v.center.y) / std::max(v.body_ry, 1e-4f), 0.0f, 1.0f);
  const float waist = 0.88f + 0.12f * dy_norm * dy_norm;
  const float bevel = 0.0022f;
  float d = sd_elliptic_cyl_y(p, v.center, v.body_rx * waist - bevel, v.body_rz * waist - bevel,
                              std::max(0.002f, v.body_ry - bevel)) - bevel;
  const float r_can = v.canal_r;
  // Twin pedicles bridging body to posterior arch
  const Vec3 ped_front{v.body_rx * 0.58f, v.center.y + v.body_ry * 0.15f, v.center.z - v.body_rz * 0.65f};
  const Vec3 ped_back{r_can * 1.38f, v.center.y, v.canal.z - r_can * 0.25f};
  const Vec3 lamina_mid{0.0f, v.center.y - v.body_ry * 0.25f, v.canal.z - r_can * 1.45f};
  const float arch_r = std::max(0.0032f, v.body_ry * 0.42f);

  d = smin(d, sd_capsule(q, ped_front, ped_back, arch_r), 0.003f);
  d = smin(d, sd_capsule(q, ped_back, lamina_mid, arch_r * 0.92f), 0.003f);

  // Spinous process angled slightly inferiorly
  const Vec3 spinous_tip{0.0f, lamina_mid.y - v.spinous_len * std::sin(v.pitch_rad),
                         lamina_mid.z - v.spinous_len * std::cos(v.pitch_rad)};
  d = smin(d, sd_tapered_capsule(p, lamina_mid, spinous_tip, arch_r * 0.95f, arch_r * 0.58f), 0.0025f);

  // Paired transverse processes
  const Vec3 trans_tip{v.trans_len, ped_back.y + 0.002f, ped_back.z - 0.006f};
  d = smin(d, sd_tapered_capsule(q, ped_back, trans_tip, arch_r * 0.85f, arch_r * 0.52f), 0.0025f);

  // Exact open vertebral canal carving
  const float d_canal = sd_elliptic_cyl_y(p, v.canal, r_can * 1.12f, r_can, v.body_ry * 2.4f);
  d = smax(d, -d_canal, 0.002f);
  return d;
}

float eval_spine_bones_sdf(const SkeletalLayout& L, Vec3 p) {
  float d = 1e9f;
  for (const auto& v : L.spine) {
    if (std::fabs(p.y - v.center.y) > 0.048f) continue;
    d = std::min(d, eval_vertebra_sdf(v, p));
  }
  return d;
}

float eval_discs_sdf(const SkeletalLayout& L, Vec3 p) {
  float d = 1e9f;
  for (size_t i = 0; i + 1 < L.spine.size(); ++i) {
    const auto& a = L.spine[i];
    const auto& b = L.spine[i + 1];
    const Vec3 mid = (a.center + b.center) * 0.5f;
    if (std::fabs(p.y - mid.y) > 0.020f) continue;
    const float gap = std::max(0.0018f, 0.5f * ((b.center.y - b.body_ry) - (a.center.y + a.body_ry)));
    const float rx = 0.5f * (a.body_rx + b.body_rx) * 0.96f;
    const float rz = 0.5f * (a.body_rz + b.body_rz) * 0.96f;
    d = std::min(d, sd_ellipsoid(p, mid, {rx, gap * 1.18f, rz}));
  }
  return d;
}

float eval_proximal_femora_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const Vec3 head = L.acetabulum_r + Vec3{0.008f * hs, -0.003f * hs, 0.002f * hs};
  const float neck_angle = L.is_female ? 124.0f : 128.0f;
  const float rad = (neck_angle - 90.0f) * (kPi / 180.0f);
  const float neck_len = 0.048f * hs;
  const Vec3 troc_base{
      head.x + neck_len * std::cos(rad),
      head.y - neck_len * std::sin(rad),
      head.z - 0.005f * hs,
  };
  const Vec3 greater_troc{troc_base.x + 0.012f * hs, troc_base.y + 0.022f * hs, troc_base.z - 0.006f * hs};
  const Vec3 lesser_troc{troc_base.x - 0.016f * hs, troc_base.y - 0.022f * hs, troc_base.z - 0.012f * hs};
  // Femoral shaft angles slightly medially toward the knee (Q-angle stronger in females)
  const float shaft_len = 0.21f * hs;
  const float q_inward = (L.is_female ? 0.022f : 0.014f) * hs;
  const Vec3 shaft_end{troc_base.x - q_inward, troc_base.y - shaft_len, troc_base.z + 0.006f * hs};

  float d = sd_sphere(q, head, 0.0225f * hs);
  d = smin(d, sd_tapered_capsule(q, head, troc_base, 0.0135f * hs, 0.0155f * hs), 0.006f);
  d = smin(d, sd_ellipsoid(q, greater_troc, {0.014f * hs, 0.019f * hs, 0.015f * hs}), 0.008f);
  d = smin(d, sd_sphere(q, lesser_troc, 0.010f * hs), 0.006f);
  d = smin(d, sd_tapered_capsule(q, troc_base, shaft_end, 0.0165f * hs, 0.0145f * hs), 0.008f);
  return d;
}

float eval_ribcage_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const float frame = L.is_female ? 0.91f : 1.03f;
  float d = 1e9f;

  // Sternum (manubrium + gladiolus + xiphoid) positioned anteriorly opposite T2..T9
  const auto& t2 = L.spine[15];
  const auto& t9 = L.spine[8];
  const float stern_z = 0.095f * frame * hs;
  const Vec3 st_top{0.0f, t2.center.y - 0.008f * hs, stern_z - 0.008f * hs};
  const Vec3 st_bot{0.0f, t9.center.y, stern_z + 0.005f * hs};
  d = std::min(d, sd_ellipsoid(p, {0.0f, st_top.y, st_top.z}, {0.024f * hs, 0.020f * hs, 0.0065f * hs}));
  d = smin(d, sd_tapered_capsule(p, st_top, st_bot, 0.016f * hs, 0.012f * hs), 0.006f);

  // Paired S-shaped Clavicles bridging manubrium to shoulders
  const Vec3 clav_med{0.014f * hs, st_top.y + 0.014f * hs, st_top.z + 0.002f * hs};
  const Vec3 clav_mid{0.072f * frame * hs, st_top.y + 0.022f * hs, st_top.z + 0.014f * hs};
  const Vec3 clav_lat{0.150f * frame * hs, st_top.y + 0.020f * hs, st_top.z - 0.032f * hs};
  d = smin(d, sd_tapered_capsule(q, clav_med, clav_mid, 0.0075f * hs, 0.0062f * hs), 0.004f);
  d = smin(d, sd_tapered_capsule(q, clav_mid, clav_lat, 0.0062f * hs, 0.0072f * hs), 0.004f);

  // 12 pairs of smoothly curved ribs (16 segments per rib -> silky anatomical curvature)
  for (int r = 0; r < 12; ++r) {
    // r=0 is T1 (top), r=11 is T12 (bottom)
    const auto& tv = L.spine[16 - r];
    const float u = static_cast<float>(r) / 11.0f;
    const float rx = (0.072f + 0.068f * std::sin(std::clamp((u + 0.14f) * 1.15f, 0.0f, 1.0f) * kPi * 0.78f)) * frame * hs;
    const float rz = (0.056f + 0.052f * std::sin(std::clamp((u + 0.10f) * 1.10f, 0.0f, 1.0f) * kPi * 0.80f)) * frame * hs;
    const float y_drop = (0.022f + 0.018f * u) * hs;
    const float z_center = tv.center.z + rz * 0.78f;

    if (p.y > tv.center.y + 0.028f || p.y < tv.center.y - y_drop - 0.028f) continue;

    const float max_theta = (r < 7) ? 0.96f * kPi : (r < 10 ? 0.84f * kPi : 0.56f * kPi);
    const int segs = 16;
    const float rib_rad = 0.0044f * hs;
    Vec3 prev = {tv.trans_len * 0.55f, tv.center.y, tv.center.z - 0.008f};
    for (int s = 1; s <= segs; ++s) {
      const float a = (static_cast<float>(s) / static_cast<float>(segs)) * max_theta;
      const float x = std::max(0.013f * hs, std::sin(a) * rx);
      const float z = z_center - std::cos(a) * rz;
      const float y = tv.center.y - y_drop * (0.5f - 0.5f * std::cos(a));
      const Vec3 cur{x, y, z};
      d = std::min(d, sd_capsule(q, prev, cur, rib_rad));
      prev = cur;
    }
  }
  return d;
}

float eval_cranium_sdf(const SkeletalLayout& L, Vec3 p) {
  const Vec3 q{std::fabs(p.x), p.y, p.z};
  const float hs = L.h_scale;
  const Vec3 c = L.cranium_center;
  const float s = 0.93f + 0.07f * hs;

  // Neurocranium ovoid vault (hollowed slightly internally for authentic X-ray cranium rim!)
  float d = sd_ellipsoid(p, c, {0.074f * s, 0.082f * s, 0.094f * s});
  // Facial block (maxilla + malar)
  const Vec3 face_c{0.0f, c.y - 0.044f * s, c.z + 0.056f * s};
  d = smin(d, sd_ellipsoid(p, face_c, {0.056f * s, 0.044f * s, 0.042f * s}), 0.012f);

  // Subtle male brow prominence
  if (!L.is_female) {
    d = smin(d, sd_capsule(q, {0.0f, c.y - 0.002f * s, c.z + 0.088f * s},
                           {0.042f * s, c.y - 0.004f * s, c.z + 0.076f * s}, 0.008f * s), 0.006f);
  }

  // Zygomatic arches
  d = smin(d, sd_capsule(q, {0.050f * s, c.y - 0.036f * s, c.z + 0.068f * s},
                         {0.064f * s, c.y - 0.038f * s, c.z + 0.008f * s}, 0.0065f * s), 0.005f);

  // Mandible (U-shaped jaw + ascending rami)
  const Vec3 chin{0.0f, c.y - 0.096f * s, c.z + 0.078f * s};
  const Vec3 jaw_angle{0.046f * s, c.y - 0.082f * s, c.z + 0.022f * s};
  const Vec3 condyle{0.052f * s, c.y - 0.042f * s, c.z + 0.010f * s};
  d = smin(d, sd_tapered_capsule(q, chin, jaw_angle, 0.011f * s, 0.010f * s), 0.006f);
  d = smin(d, sd_tapered_capsule(q, jaw_angle, condyle, 0.0095f * s, 0.008f * s), 0.006f);

  // Carve paired orbital cavities
  const Vec3 orbit{0.031f * s, c.y - 0.018f * s, c.z + 0.085f * s};
  d = smax(d, -sd_ellipsoid(q, orbit, {0.018f * s, 0.016f * s, 0.026f * s}), 0.003f);

  // Carve nasal piriform aperture
  const Vec3 nasal{0.0f, c.y - 0.044f * s, c.z + 0.092f * s};
  d = smax(d, -sd_ellipsoid(p, nasal, {0.012f * s, 0.017f * s, 0.024f * s}), 0.0025f);

  // Carve cranial cavity interior (leaves ~7 mm calvaria skull thickness)
  const float d_brain = sd_ellipsoid(p, c + Vec3{0.0f, 0.004f * s, -0.004f * s},
                                     {0.065f * s, 0.072f * s, 0.084f * s});
  d = smax(d, -d_brain, 0.003f);

  // Carve EXACT Foramen Magnum at the skull base!
  const float fm_rx = static_cast<float>(0.5 * L.m.axial.foramen_magnum_transverse_mm * 1e-3);
  const float fm_rz = static_cast<float>(0.5 * L.m.axial.foramen_magnum_ap_mm * 1e-3);
  const float d_fm = sd_elliptic_cyl_y(p, L.foramen_magnum, fm_rx, fm_rz, 0.028f * s);
  d = smax(d, -d_fm, 0.0025f);

  return d;
}

// ============================================================================
// Watertight Marching Tetrahedra Surface Extractor with Analytic SDF Normals
// ============================================================================

constexpr int kCubeTets[6][4] = {
    {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
    {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6},
};

constexpr int kCubeCornerOff[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

template <typename SdfFn>
ProceduralBoneMesh extract_sdf_mesh(
    const std::string& fma_id, const std::string& name, BoneMaterialKind mat, float hu,
    Vec3 bmin, Vec3 bmax, float voxel_m, SdfFn&& sdf) {
  ProceduralBoneMesh mesh;
  mesh.fma_id = fma_id;
  mesh.name = name;
  mesh.material = mat;
  mesh.hounsfield_units = hu;

  const int nx = std::max(4, static_cast<int>(std::ceil((bmax.x - bmin.x) / voxel_m))) + 1;
  const int ny = std::max(4, static_cast<int>(std::ceil((bmax.y - bmin.y) / voxel_m))) + 1;
  const int nz = std::max(4, static_cast<int>(std::ceil((bmax.z - bmin.z) / voxel_m))) + 1;

  const float dx = (bmax.x - bmin.x) / static_cast<float>(nx - 1);
  const float dy = (bmax.y - bmin.y) / static_cast<float>(ny - 1);
  const float dz = (bmax.z - bmin.z) / static_cast<float>(nz - 1);

  // Parallel scalar field evaluation
  std::vector<float> field(static_cast<size_t>(nx) * ny * nz, 1.0f);
  const unsigned num_threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  for (unsigned t = 0; t < num_threads; ++t) {
    workers.emplace_back([&, t]() {
      const int z0 = (nz * static_cast<int>(t)) / static_cast<int>(num_threads);
      const int z1 = (nz * static_cast<int>(t + 1)) / static_cast<int>(num_threads);
      for (int z = z0; z < z1; ++z) {
        const float pz = bmin.z + static_cast<float>(z) * dz;
        for (int y = 0; y < ny; ++y) {
          const float py = bmin.y + static_cast<float>(y) * dy;
          const size_t row = (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx;
          for (int x = 0; x < nx; ++x) {
            const float px = bmin.x + static_cast<float>(x) * dx;
            field[row + static_cast<size_t>(x)] = sdf(Vec3{px, py, pz});
          }
        }
      }
    });
  }
  for (auto& w : workers) w.join();

  auto idx3 = [&](int x, int y, int z) -> size_t {
    return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
  };
  auto pos3 = [&](int x, int y, int z) -> Vec3 {
    return {bmin.x + static_cast<float>(x) * dx,
            bmin.y + static_cast<float>(y) * dy,
            bmin.z + static_cast<float>(z) * dz};
  };

  auto grad_normal = [&](Vec3 p) -> Vec3 {
    const float eps = voxel_m * 0.45f;
    const float gx = sdf({p.x + eps, p.y, p.z}) - sdf({p.x - eps, p.y, p.z});
    const float gy = sdf({p.x, p.y + eps, p.z}) - sdf({p.x, p.y - eps, p.z});
    const float gz = sdf({p.x, p.y, p.z + eps}) - sdf({p.x, p.y, p.z - eps});
    return norm3({gx, gy, gz});
  };

  // Deduplicate edge vertices cleanly via packed 64-bit undirected edge key
  std::unordered_map<uint64_t, uint32_t> edge_vert;
  edge_vert.reserve(16384);

  auto get_edge_vertex = [&](size_t ia, size_t ib, Vec3 pa, Vec3 pb, float va, float vb) -> uint32_t {
    if (ia > ib) {
      std::swap(ia, ib);
      std::swap(pa, pb);
      std::swap(va, vb);
    }
    const uint64_t key = (static_cast<uint64_t>(ia) << 32) | static_cast<uint64_t>(ib);
    auto it = edge_vert.find(key);
    if (it != edge_vert.end()) return it->second;

    const float denom = vb - va;
    const float t = (std::fabs(denom) > 1e-8f) ? std::clamp(-va / denom, 0.0f, 1.0f) : 0.5f;
    const Vec3 p = pa + (pb - pa) * t;
    const Vec3 n = grad_normal(p);
    const uint32_t vid = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.insert(mesh.positions.end(), {p.x, p.y, p.z});
    mesh.normals.insert(mesh.normals.end(), {n.x, n.y, n.z});
    edge_vert.emplace(key, vid);
    return vid;
  };

  auto emit_tri = [&](uint32_t v0, uint32_t v1, uint32_t v2) {
    // Orient winding outward against average analytic vertex normal
    const Vec3 p0{mesh.positions[v0 * 3], mesh.positions[v0 * 3 + 1], mesh.positions[v0 * 3 + 2]};
    const Vec3 p1{mesh.positions[v1 * 3], mesh.positions[v1 * 3 + 1], mesh.positions[v1 * 3 + 2]};
    const Vec3 p2{mesh.positions[v2 * 3], mesh.positions[v2 * 3 + 1], mesh.positions[v2 * 3 + 2]};
    const Vec3 e1 = p1 - p0, e2 = p2 - p0;
    const Vec3 fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
    const Vec3 vn{
        mesh.normals[v0 * 3] + mesh.normals[v1 * 3] + mesh.normals[v2 * 3],
        mesh.normals[v0 * 3 + 1] + mesh.normals[v1 * 3 + 1] + mesh.normals[v2 * 3 + 1],
        mesh.normals[v0 * 3 + 2] + mesh.normals[v1 * 3 + 2] + mesh.normals[v2 * 3 + 2],
    };
    if (dot3(fn, vn) < 0.0f) {
      std::swap(v1, v2);
    }
    mesh.indices.push_back(v0);
    mesh.indices.push_back(v1);
    mesh.indices.push_back(v2);
  };

  for (int z = 0; z < nz - 1; ++z) {
    for (int y = 0; y < ny - 1; ++y) {
      for (int x = 0; x < nx - 1; ++x) {
        size_t ci[8];
        float cv[8];
        int neg_cnt = 0;
        for (int c = 0; c < 8; ++c) {
          ci[c] = idx3(x + kCubeCornerOff[c][0], y + kCubeCornerOff[c][1], z + kCubeCornerOff[c][2]);
          cv[c] = field[ci[c]];
          if (cv[c] < 0.0f) neg_cnt++;
        }
        if (neg_cnt == 0 || neg_cnt == 8) continue;

        Vec3 cp[8];
        for (int c = 0; c < 8; ++c) {
          cp[c] = pos3(x + kCubeCornerOff[c][0], y + kCubeCornerOff[c][1], z + kCubeCornerOff[c][2]);
        }

        for (int ti = 0; ti < 6; ++ti) {
          int inside[4], outside[4];
          int n_in = 0, n_out = 0;
          for (int k = 0; k < 4; ++k) {
            const int c = kCubeTets[ti][k];
            if (cv[c] < 0.0f) inside[n_in++] = c;
            else outside[n_out++] = c;
          }
          if (n_in == 0 || n_in == 4) continue;

          if (n_in == 1) {
            const int a = inside[0];
            const uint32_t v0 = get_edge_vertex(ci[a], ci[outside[0]], cp[a], cp[outside[0]], cv[a], cv[outside[0]]);
            const uint32_t v1 = get_edge_vertex(ci[a], ci[outside[1]], cp[a], cp[outside[1]], cv[a], cv[outside[1]]);
            const uint32_t v2 = get_edge_vertex(ci[a], ci[outside[2]], cp[a], cp[outside[2]], cv[a], cv[outside[2]]);
            emit_tri(v0, v1, v2);
          } else if (n_in == 3) {
            const int a = outside[0];
            const uint32_t v0 = get_edge_vertex(ci[a], ci[inside[0]], cp[a], cp[inside[0]], cv[a], cv[inside[0]]);
            const uint32_t v1 = get_edge_vertex(ci[a], ci[inside[1]], cp[a], cp[inside[1]], cv[a], cv[inside[1]]);
            const uint32_t v2 = get_edge_vertex(ci[a], ci[inside[2]], cp[a], cp[inside[2]], cv[a], cv[inside[2]]);
            emit_tri(v0, v1, v2);
          } else {
            // n_in == 2, n_out == 2 -> quad split into 2 triangles
            const int i0 = inside[0], i1 = inside[1], o0 = outside[0], o1 = outside[1];
            const uint32_t e00 = get_edge_vertex(ci[i0], ci[o0], cp[i0], cp[o0], cv[i0], cv[o0]);
            const uint32_t e01 = get_edge_vertex(ci[i0], ci[o1], cp[i0], cp[o1], cv[i0], cv[o1]);
            const uint32_t e10 = get_edge_vertex(ci[i1], ci[o0], cp[i1], cp[o0], cv[i1], cv[o0]);
            const uint32_t e11 = get_edge_vertex(ci[i1], ci[o1], cp[i1], cp[o1], cv[i1], cv[o1]);
            emit_tri(e00, e01, e11);
            emit_tri(e00, e11, e10);
          }
        }
      }
    }
  }
  return mesh;
}

bool intersect_triangle(
    const Vec3& o, const Vec3& d, const Vec3& v0, const Vec3& v1, const Vec3& v2,
    float t_min, float t_max, float& t_out) noexcept {
  const Vec3 e1 = v1 - v0, e2 = v2 - v0;
  const Vec3 p{d.y * e2.z - d.z * e2.y, d.z * e2.x - d.x * e2.z, d.x * e2.y - d.y * e2.x};
  const float det = dot3(e1, p);
  if (std::fabs(det) < 1e-8f) return false;
  const float inv_det = 1.0f / det;
  const Vec3 tv = o - v0;
  const float u = dot3(tv, p) * inv_det;
  if (u < 0.0f || u > 1.0f) return false;
  const Vec3 q{tv.y * e1.z - tv.z * e1.y, tv.z * e1.x - tv.x * e1.z, tv.x * e1.y - tv.y * e1.x};
  const float v = dot3(d, q) * inv_det;
  if (v < 0.0f || u + v > 1.0f) return false;
  const float t = dot3(e2, q) * inv_det;
  if (t < t_min || t > t_max) return false;
  t_out = t;
  return true;
}

}  // namespace

size_t ProceduralSkeleton::total_triangles() const noexcept {
  size_t total = 0;
  for (const auto& p : parts) total += p.indices.size() / 3u;
  return total;
}

size_t ProceduralSkeleton::total_vertices() const noexcept {
  size_t total = 0;
  for (const auto& p : parts) total += p.positions.size() / 3u;
  return total;
}

ProceduralSkeleton build_procedural_skeleton(const BodyGenome& genome, const SkeletonBuildOptions& opts) {
  const SkeletalLayout L = build_layout(genome);
  ProceduralSkeleton skel;
  skel.morphometry = L.m;
  skel.landmarks.obturator_r_center = {L.obturator_r.x, L.obturator_r.y, L.obturator_r.z};
  skel.landmarks.iliac_fossa_r_center = {L.iliac_fossa_r.x, L.iliac_fossa_r.y, L.iliac_fossa_r.z};
  skel.landmarks.inferior_ramus_r_mid = {L.inf_ramus_r_mid.x, L.inf_ramus_r_mid.y, L.inf_ramus_r_mid.z};
  skel.landmarks.symphysis_center = {L.symphysis.x, L.symphysis.y, L.symphysis.z};
  if (L.spine.size() >= 4) {
    skel.landmarks.lumbar_canal_l3 = {L.spine[2].canal.x, L.spine[2].canal.y, L.spine[2].canal.z};
    skel.landmarks.lumbar_canal_l4 = {L.spine[1].canal.x, L.spine[1].canal.y, L.spine[1].canal.z};
  }
  skel.landmarks.foramen_magnum_center = {L.foramen_magnum.x, L.foramen_magnum.y, L.foramen_magnum.z};
  skel.landmarks.height_scale = L.h_scale;

  const float cortical_hu = static_cast<float>(1450.0 * L.m.cortical_bone_thickness_factor);
  const float hs = L.h_scale;

  if (opts.include_pelvis_sacrum) {
    const float vx = std::clamp(opts.pelvis_voxel_mm * 1e-3f, 0.0020f, 0.0060f);
    skel.parts.push_back(extract_sdf_mesh(
        "FMA:16585", "pelvis_sacrum", BoneMaterialKind::CorticalBone, cortical_hu,
        {-(L.inlet_rx + 0.095f * hs), -0.135f * hs, -(L.inlet_rz + 0.065f * hs)},
        { (L.inlet_rx + 0.095f * hs),  0.115f * hs,  (L.inlet_rz + 0.045f * hs)},
        vx, [&](Vec3 p) { return eval_pelvis_sacrum_sdf(L, p); }));
  }

  if (opts.include_spine_discs && !L.spine.empty()) {
    const float vx = std::clamp(opts.vertebra_voxel_mm * 1e-3f, 0.0020f, 0.0055f);
    const float y_lo = L.spine.front().center.y - 0.032f * hs;
    const float y_hi = L.spine.back().center.y + 0.025f * hs;
    skel.parts.push_back(extract_sdf_mesh(
        "FMA:9914", "vertebral_column_c1_l5", BoneMaterialKind::CorticalBone, cortical_hu * 0.92f,
        {-0.055f * hs, y_lo, -0.145f * hs},
        { 0.055f * hs, y_hi,  0.035f * hs},
        vx, [&](Vec3 p) { return eval_spine_bones_sdf(L, p); }));

    skel.parts.push_back(extract_sdf_mesh(
        "FMA:10446", "intervertebral_discs", BoneMaterialKind::IntervertebralDisc, 95.0f,
        {-0.035f * hs, y_lo, -0.105f * hs},
        { 0.035f * hs, y_hi,  0.030f * hs},
        vx * 1.15f, [&](Vec3 p) { return eval_discs_sdf(L, p); }));
  }

  if (opts.include_ribcage && L.spine.size() >= 17) {
    const float y_lo = L.spine[4].center.y;
    const float y_hi = L.spine[16].center.y + 0.030f * hs;
    skel.parts.push_back(extract_sdf_mesh(
        "FMA:7574", "thoracic_ribcage_sternum", BoneMaterialKind::CorticalBone, cortical_hu * 0.88f,
        {-0.175f * hs, y_lo, -0.125f * hs},
        { 0.175f * hs, y_hi,  0.140f * hs},
        0.0044f, [&](Vec3 p) { return eval_ribcage_sdf(L, p); }));
  }

  if (opts.include_proximal_femora) {
    const float x_lim = L.acetabulum_r.x + 0.085f * hs;
    skel.parts.push_back(extract_sdf_mesh(
        "FMA:9611", "proximal_femora", BoneMaterialKind::CorticalBone, cortical_hu * 1.05f,
        {-x_lim, -0.295f * hs, -0.045f * hs},
        { x_lim,  0.005f * hs,  0.055f * hs},
        0.0038f, [&](Vec3 p) { return eval_proximal_femora_sdf(L, p); }));
  }

  if (opts.include_cranium) {
    const float vx = std::clamp(opts.cranium_voxel_mm * 1e-3f, 0.0025f, 0.0060f);
    const Vec3 c = L.cranium_center;
    skel.parts.push_back(extract_sdf_mesh(
        "FMA:46565", "cranium_mandible", BoneMaterialKind::CorticalBone, cortical_hu * 1.02f,
        {c.x - 0.092f, c.y - 0.125f, c.z - 0.110f},
        {c.x + 0.092f, c.y + 0.105f, c.z + 0.115f},
        vx, [&](Vec3 p) { return eval_cranium_sdf(L, p); }));
  }

  return skel;
}

bool raycast_skeleton(
    const ProceduralSkeleton& skel, const std::array<float, 3>& origin,
    const std::array<float, 3>& dir, float t_min, float t_max, float* t_out) noexcept {
  const Vec3 o{origin[0], origin[1], origin[2]};
  const Vec3 d{dir[0], dir[1], dir[2]};
  bool hit_any = false;
  float best_t = t_max;

  for (const auto& part : skel.parts) {
    const size_t n_tris = part.indices.size() / 3u;
    for (size_t t = 0; t < n_tris; ++t) {
      const uint32_t i0 = part.indices[t * 3u];
      const uint32_t i1 = part.indices[t * 3u + 1u];
      const uint32_t i2 = part.indices[t * 3u + 2u];
      const Vec3 v0{part.positions[i0 * 3u], part.positions[i0 * 3u + 1u], part.positions[i0 * 3u + 2u]};
      const Vec3 v1{part.positions[i1 * 3u], part.positions[i1 * 3u + 1u], part.positions[i1 * 3u + 2u]};
      const Vec3 v2{part.positions[i2 * 3u], part.positions[i2 * 3u + 1u], part.positions[i2 * 3u + 2u]};
      float th = 0.0f;
      if (intersect_triangle(o, d, v0, v1, v2, t_min, best_t, th)) {
        hit_any = true;
        best_t = th;
      }
    }
  }
  if (hit_any && t_out) *t_out = best_t;
  return hit_any;
}

ApertureCheckReport verify_skeleton_3d_apertures(const ProceduralSkeleton& skel) noexcept {
  ApertureCheckReport r{};
  const auto& lm = skel.landmarks;
  const float hs = lm.height_scale;

  // 1. Pelvic inlet vertical ray straight through center (0, 0.12, 0) downward must NOT hit bone!
  r.pelvic_inlet_open = !raycast_skeleton(skel, {0.0f, 0.12f * hs, 0.0f}, {0.0f, -1.0f, 0.0f}, 0.001f, 0.30f);

  // 2. Left & right obturator foramina AP rays must pass cleanly through the open bone rings!
  r.right_obturator_open = !raycast_skeleton(
      skel, { lm.obturator_r_center[0], lm.obturator_r_center[1], 0.14f}, {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f);
  r.left_obturator_open = !raycast_skeleton(
      skel, {-lm.obturator_r_center[0], lm.obturator_r_center[1], 0.14f}, {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f);

  // 3. Solid-bone continuity checks: iliac wing center (ZERO spurious holes!) & inferior ischiopubic ramus!
  r.iliac_wing_solid =
      raycast_skeleton(skel, { lm.iliac_fossa_r_center[0], lm.iliac_fossa_r_center[1], 0.14f},
                       {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f) &&
      raycast_skeleton(skel, {-lm.iliac_fossa_r_center[0], lm.iliac_fossa_r_center[1], 0.14f},
                       {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f);
  r.inferior_ramus_closed =
      raycast_skeleton(skel, { lm.inferior_ramus_r_mid[0], lm.inferior_ramus_r_mid[1], 0.14f},
                       {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f) &&
      raycast_skeleton(skel, {-lm.inferior_ramus_r_mid[0], lm.inferior_ramus_r_mid[1], 0.14f},
                       {0.0f, 0.0f, -1.0f}, 0.001f, 0.28f);

  // 4. Rim sanity check: ray hitting pubic symphysis anteriorly MUST hit solid bone!
  r.bone_rim_confirmed = raycast_skeleton(
      skel, {0.0f, lm.symphysis_center[1], 0.14f}, {0.0f, 0.0f, -1.0f}, 0.001f, 0.20f);

  // 5. Lumbar vertebral canal probe along the actual physiological lordotic curve (L3 -> L4):
  //    must pass cleanly through the curved neural tunnel without hitting pedicles or laminae!
  {
    const Vec3 p_top{lm.lumbar_canal_l3[0], lm.lumbar_canal_l3[1] + 0.012f * hs, lm.lumbar_canal_l3[2]};
    const Vec3 p_bot{lm.lumbar_canal_l4[0], lm.lumbar_canal_l4[1] - 0.012f * hs, lm.lumbar_canal_l4[2]};
    const Vec3 seg = p_bot - p_top;
    const float seg_len = len3(seg);
    const Vec3 dir = norm3(seg);
    r.lumbar_canal_open = !raycast_skeleton(
        skel, {p_top.x, p_top.y, p_top.z}, {dir.x, dir.y, dir.z}, 0.001f, seg_len);
  }

  // 6. Foramen magnum probe: verify skull base opening aligned with C1 atlas!
  const ProceduralBoneMesh* skull = nullptr;
  for (const auto& p : skel.parts) {
    if (p.fma_id == "FMA:46565") skull = &p;
  }
  if (skull && !skull->positions.empty()) {
    r.foramen_magnum_open = !raycast_skeleton(
        skel, {0.0f, lm.foramen_magnum_center[1] + 0.025f, lm.foramen_magnum_center[2]},
        {0.0f, -1.0f, 0.0f}, 0.001f, 0.050f);
  } else {
    r.foramen_magnum_open = true;
  }

  return r;
}

bool export_skeleton_obj(const ProceduralSkeleton& skel, const std::string& path) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out) return false;
  out << "# Body Simulator Procedural Adult Skeleton (AGPL-3.0-only)\n";
  uint32_t v_offset = 1u;
  for (const auto& part : skel.parts) {
    out << "o " << part.name << "\n";
    const size_t nv = part.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      out << "v " << part.positions[i * 3u] << ' ' << part.positions[i * 3u + 1u] << ' '
          << part.positions[i * 3u + 2u] << '\n';
    }
    for (size_t i = 0; i < nv; ++i) {
      out << "vn " << part.normals[i * 3u] << ' ' << part.normals[i * 3u + 1u] << ' '
          << part.normals[i * 3u + 2u] << '\n';
    }
    const size_t nt = part.indices.size() / 3u;
    for (size_t t = 0; t < nt; ++t) {
      const uint32_t a = v_offset + part.indices[t * 3u];
      const uint32_t b = v_offset + part.indices[t * 3u + 1u];
      const uint32_t c = v_offset + part.indices[t * 3u + 2u];
      out << "f " << a << "//" << a << ' ' << b << "//" << b << ' ' << c << "//" << c << '\n';
    }
    v_offset += static_cast<uint32_t>(nv);
  }
  return static_cast<bool>(out);
}

std::vector<uint8_t> render_synthetic_skeleton_xray(
    const BodyGenome& genome, const XRayViewConfig& cfg, double* mean_bone_attenuation_out) {
  const SkeletalLayout L = build_layout(genome);
  const uint32_t w = std::max(16u, cfg.width);
  const uint32_t h = std::max(16u, cfg.height);
  std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4u, 255u);

  // Cortical shell thickness & Hounsfield attenuation scale directly with age & ECM Collagen I!
  const float cort_fac = static_cast<float>(L.m.cortical_bone_thickness_factor);
  const float cort_thick = 0.0042f * cort_fac;  // ~4.2 mm healthy young adult, ~2.0 mm severe osteopenia
  const float mu_cortical = (42.0f * cort_fac) / std::max(0.3f, cfg.kvp_softness);
  const float mu_trabecular = (11.5f * cort_fac) / std::max(0.3f, cfg.kvp_softness);
  const float mu_disc = 3.2f / std::max(0.3f, cfg.kvp_softness);

  // Evaluate combined bone SDF & material attenuation at 3D point (tight AABB pruning per region)
  auto sample_mu = [&](Vec3 p) -> float {
    float d_bone = 1e9f;
    const float ax = std::fabs(p.x);
    if (p.y < 0.12f * L.h_scale && p.y > -0.14f * L.h_scale && ax < 0.18f * L.h_scale && std::fabs(p.z) < 0.13f * L.h_scale) {
      d_bone = std::min(d_bone, eval_pelvis_sacrum_sdf(L, p));
    }
    if (p.y < 0.005f * L.h_scale && p.y > -0.30f * L.h_scale && ax > 0.06f * L.h_scale && ax < 0.19f * L.h_scale && std::fabs(p.z) < 0.06f * L.h_scale) {
      d_bone = std::min(d_bone, eval_proximal_femora_sdf(L, p));
    }
    if (p.y > 0.01f && p.y < 0.62f * L.h_scale && ax < 0.055f * L.h_scale && p.z < 0.04f && p.z > -0.15f * L.h_scale) {
      d_bone = std::min(d_bone, eval_spine_bones_sdf(L, p));
    }
    if (p.y > 0.14f * L.h_scale && p.y < 0.56f * L.h_scale && ax < 0.175f * L.h_scale && p.z > -0.13f * L.h_scale && p.z < 0.14f * L.h_scale) {
      d_bone = std::min(d_bone, eval_ribcage_sdf(L, p));
    }
    if (p.y > 0.54f * L.h_scale && ax < 0.095f && std::fabs(p.z - L.cranium_center.z) < 0.115f) {
      d_bone = std::min(d_bone, eval_cranium_sdf(L, p));
    }
    if (d_bone < 0.0f) {
      // Physically accurate bright cortical shell vs translucent trabecular medullary interior!
      const float depth = -d_bone;
      const float shell_blend = std::clamp(1.0f - (depth - cort_thick) / 0.0018f, 0.0f, 1.0f);
      return mu_trabecular + (mu_cortical - mu_trabecular) * shell_blend;
    }
    if (p.y > 0.02f && p.y < 0.60f * L.h_scale && ax < 0.035f * L.h_scale && p.z < 0.03f && p.z > -0.10f * L.h_scale) {
      if (eval_discs_sdf(L, p) < 0.0f) return mu_disc;
    }
    return 0.0f;
  };

  const int steps = 112;
  std::vector<double> row_sums(h, 0.0);
  std::vector<uint64_t> row_counts(h, 0);

  const unsigned num_threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  for (unsigned t = 0; t < num_threads; ++t) {
    workers.emplace_back([&, t]() {
      const uint32_t y0 = (h * t) / num_threads;
      const uint32_t y1 = (h * (t + 1)) / num_threads;
      for (uint32_t py = y0; py < y1; ++py) {
        const float v = 1.0f - (static_cast<float>(py) + 0.5f) / static_cast<float>(h);
        const float world_y = cfg.region_min[1] + v * (cfg.region_max[1] - cfg.region_min[1]);
        for (uint32_t px = 0; px < w; ++px) {
          const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(w);
          // Blue-noise-like R2 sub-voxel ray jitter eliminates thin-shell stepping contours
          const float jitter = std::fmod(0.75487766f * static_cast<float>(px) +
                                         0.56984029f * static_cast<float>(py), 1.0f);
          float optical_depth = 0.0f;
          if (!cfg.lateral_view) {
            const float wx = cfg.region_min[0] + u * (cfg.region_max[0] - cfg.region_min[0]);
            const float z0 = cfg.region_min[2], z1 = cfg.region_max[2];
            const float ds = (z1 - z0) / static_cast<float>(steps);
            for (int s = 0; s < steps; ++s) {
              const float wz = z0 + (static_cast<float>(s) + jitter) * ds;
              optical_depth += sample_mu({wx, world_y, wz}) * ds;
            }
          } else {
            const float wz = cfg.region_min[2] + u * (cfg.region_max[2] - cfg.region_min[2]);
            const float x0 = cfg.region_min[0], x1 = cfg.region_max[0];
            const float ds = (x1 - x0) / static_cast<float>(steps);
            for (int s = 0; s < steps; ++s) {
              const float wx = x0 + (static_cast<float>(s) + jitter) * ds;
              optical_depth += sample_mu({wx, world_y, wz}) * ds;
            }
          }

          if (optical_depth > 0.01f) {
            row_sums[py] += static_cast<double>(optical_depth);
            row_counts[py] += 1;
          }

          // Standard inverted clinical radiograph display: bone absorbs X-rays -> bright cool white!
          const float trans = std::exp(-optical_depth * cfg.exposure);
          const float intensity = std::clamp(1.0f - trans, 0.0f, 1.0f);
          // Subtle clinical blue-tinted monochrome LUT + soft film toe
          const float film = std::pow(intensity, 0.82f);
          const uint8_t r = static_cast<uint8_t>(std::clamp((0.025f + 0.91f * film) * 255.0f, 0.0f, 255.0f));
          const uint8_t g = static_cast<uint8_t>(std::clamp((0.032f + 0.94f * film) * 255.0f, 0.0f, 255.0f));
          const uint8_t b = static_cast<uint8_t>(std::clamp((0.042f + 0.98f * film) * 255.0f, 0.0f, 255.0f));
          const size_t idx = (static_cast<size_t>(py) * w + px) * 4u;
          rgba[idx + 0u] = r;
          rgba[idx + 1u] = g;
          rgba[idx + 2u] = b;
          rgba[idx + 3u] = 255u;
        }
      }
    });
  }
  for (auto& wk : workers) wk.join();

  if (mean_bone_attenuation_out) {
    double sum = 0.0;
    uint64_t cnt = 0;
    for (uint32_t y = 0; y < h; ++y) {
      sum += row_sums[y];
      cnt += row_counts[y];
    }
    *mean_bone_attenuation_out = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
  }
  return rgba;
}

}  // namespace bs::anatomy
