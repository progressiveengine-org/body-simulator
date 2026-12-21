// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_sdf_math.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy::detail {

// ============================================================================
// 1. Pectoral Girdle: Right Scapula (watertight blade + spine/acromion/coracoid/glenoid)
//    & Right S-Curved Clavicle (left side mirrored cleanly in skeleton_mesh.cpp)
// ============================================================================

float eval_scapula_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 glen = L.glenoid_r;
  const Vec3 acr = L.acromion_r;
  const Vec3 t2 = L.spine[15].center;
  const Vec3 t7 = L.spine[10].center;

  // Scapular triangular blade curved over posterior-lateral thoracic ribcage
  const float rib_back_z = t2.z - 0.044f * hs;
  const Vec3 sup_ang{0.062f * hs, t2.y + 0.014f * hs, rib_back_z - 0.004f * hs};
  const Vec3 med_spine{0.056f * hs, t2.y - 0.022f * hs, rib_back_z - 0.014f * hs};
  const Vec3 inf_ang{0.068f * hs, t7.y - 0.012f * hs, t7.z - 0.046f * hs};
  const Vec3 lat_mid{glen.x - 0.018f * hs, 0.5f * (glen.y + inf_ang.y), 0.5f * (glen.z + inf_ang.z) - 0.012f * hs};
  const Vec3 neck{glen.x - 0.014f * hs, glen.y, glen.z - 0.008f * hs};
  const Vec3 blade_ctr{0.5f * (med_spine.x + neck.x), 0.5f * (med_spine.y + lat_mid.y),
                       0.5f * (med_spine.z + lat_mid.z) - 0.008f * hs};

  // Watertight 6-triangle concave scapular blade (subscapular fossa — ZERO spurious holes!)
  float d_blade = ud_triangle(p, sup_ang, med_spine, blade_ctr);
  d_blade = std::min(d_blade, ud_triangle(p, sup_ang, blade_ctr, neck));
  d_blade = std::min(d_blade, ud_triangle(p, med_spine, inf_ang, blade_ctr));
  d_blade = std::min(d_blade, ud_triangle(p, blade_ctr, inf_ang, lat_mid));
  d_blade = std::min(d_blade, ud_triangle(p, blade_ctr, lat_mid, neck));
  d_blade = std::min(d_blade, ud_triangle(p, sup_ang, neck, med_spine));
  float d = d_blade - 0.0036f * hs;

  // Thickened medial & lateral borders + inferior angle
  d = smin(d, sd_tapered_capsule(p, sup_ang, med_spine, 0.0045f * hs, 0.0048f * hs), 0.004f);
  d = smin(d, sd_tapered_capsule(p, med_spine, inf_ang, 0.0048f * hs, 0.0055f * hs), 0.004f);
  d = smin(d, sd_tapered_capsule(p, inf_ang, neck, 0.0058f * hs, 0.0110f * hs), 0.006f);

  // Prominent Scapular Spine rising posteriorly from medial border up & out into overhanging Acromion!
  const Vec3 sp_mid{0.55f * med_spine.x + 0.45f * acr.x, 0.45f * med_spine.y + 0.55f * acr.y,
                    med_spine.z - 0.018f * hs};
  const Vec3 acr_post{acr.x + 0.004f * hs, acr.y - 0.002f * hs, acr.z - 0.022f * hs};
  d = smin(d, sd_flat_segment(p, med_spine, sp_mid, {0.0f, 0.92f, 0.38f}, 0.011f * hs, 0.0042f * hs), 0.005f);
  d = smin(d, sd_flat_segment(p, sp_mid, acr_post, {0.0f, 0.92f, 0.38f}, 0.012f * hs, 0.0045f * hs), 0.005f);
  d = smin(d, sd_flat_segment(p, acr_post, acr + Vec3{0.006f * hs, 0.0f, 0.012f * hs},
                              {0.0f, 1.0f, 0.0f}, 0.011f * hs, 0.0044f * hs), 0.004f);

  // Anterior Coracoid Process hooking forward medial to humeral head
  const Vec3 cor_elbow{neck.x - 0.006f * hs, neck.y + 0.018f * hs, neck.z + 0.014f * hs};
  const Vec3 cor_tip{neck.x + 0.006f * hs, neck.y + 0.014f * hs, neck.z + 0.032f * hs};
  d = smin(d, sd_tapered_capsule(p, neck, cor_elbow, 0.0065f * hs, 0.0055f * hs), 0.003f);
  d = smin(d, sd_tapered_capsule(p, cor_elbow, cor_tip, 0.0055f * hs, 0.0042f * hs), 0.0025f);

  // Pear-shaped Glenoid Cavity socket facing laterally toward humeral head
  d = smin(d, sd_ellipsoid(p, glen, {0.009f * hs, 0.016f * hs, 0.012f * hs}), 0.005f);
  d = smax(d, -sd_sphere(p, L.humerus_head_r, 0.0225f * hs), 0.002f);

  return d;
}

float eval_clavicle_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 p0 = L.sternoclavicular_r;
  const Vec3 p4 = L.acromion_r + Vec3{-0.004f * hs, 0.003f * hs, 0.008f * hs};
  // Anatomical double S-curve: medially convex anteriorly (+Z), laterally concave anteriorly (-Z)
  const Vec3 p1 = lerp3(p0, p4, 0.28f) + Vec3{0.0f, 0.005f * hs, 0.018f * hs};
  const Vec3 p2 = lerp3(p0, p4, 0.56f) + Vec3{0.0f, 0.008f * hs, 0.012f * hs};
  const Vec3 p3 = lerp3(p0, p4, 0.80f) + Vec3{0.0f, 0.006f * hs, -0.008f * hs};

  float d = sd_tapered_capsule(p, p0, p1, 0.0082f * hs, 0.0062f * hs);
  d = smin(d, sd_capsule(p, p1, p2, 0.0058f * hs), 0.004f);
  d = smin(d, sd_capsule(p, p2, p3, 0.0058f * hs), 0.004f);
  d = smin(d, sd_flat_segment(p, p3, p4, {0.0f, 1.0f, 0.0f}, 0.0092f * hs, 0.0048f * hs), 0.004f);
  return d;
}

// ============================================================================
// 2. Right Upper Limb: Humerus, Ulna & Radius (Forearm), and 27-Bone Hand
// ============================================================================

float eval_humerus_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 head = L.humerus_head_r;
  const Vec3 elbow = L.elbow_r;
  const Vec3 shaft_top = head + Vec3{0.011f * hs, -0.018f * hs, 0.0f};
  const Vec3 shaft_mid = lerp3(shaft_top, elbow, 0.45f) + Vec3{0.004f * hs, 0.0f, -0.002f * hs};
  const Vec3 distal_top = lerp3(shaft_top, elbow, 0.88f);

  // Spherical humeral head + greater/lesser tubercles
  float d = sd_sphere(p, head, 0.0215f * hs);
  d = smin(d, sd_sphere(p, head + Vec3{0.014f * hs, 0.003f * hs, -0.002f * hs}, 0.0125f * hs), 0.005f);  // Greater tubercle
  d = smin(d, sd_sphere(p, head + Vec3{0.005f * hs, -0.002f * hs, 0.013f * hs}, 0.0095f * hs), 0.004f);  // Lesser tubercle

  // Waisted diaphysis + sleek anatomical deltoid tuberosity ridge (not an exaggerated bump!)
  d = smin(d, sd_waisted_bone(p, shaft_top, distal_top, 0.0135f * hs, 0.0095f * hs, 0.0120f * hs), 0.006f);
  d = smin(d, sd_tapered_capsule(p, lerp3(shaft_top, elbow, 0.34f) + Vec3{0.0055f * hs, 0.0f, 0.001f * hs},
                                 shaft_mid + Vec3{0.0045f * hs, -0.012f * hs, 0.002f * hs},
                                 0.0058f * hs, 0.0042f * hs), 0.007f);

  // Flared distal humerus: medial & lateral epicondyles, trochlea (medial) & capitulum (lateral)
  const Vec3 med_epi = elbow + Vec3{-0.024f * hs, 0.008f * hs, -0.002f * hs};
  const Vec3 lat_epi = elbow + Vec3{0.022f * hs, 0.009f * hs, -0.001f * hs};
  const Vec3 trochlea = elbow + Vec3{-0.007f * hs, -0.003f * hs, 0.003f * hs};
  const Vec3 capitulum = elbow + Vec3{0.011f * hs, -0.003f * hs, 0.004f * hs};

  d = smin(d, sd_tapered_capsule(p, distal_top, med_epi, 0.010f * hs, 0.0075f * hs), 0.005f);
  d = smin(d, sd_tapered_capsule(p, distal_top, lat_epi, 0.010f * hs, 0.0072f * hs), 0.005f);
  d = smin(d, sd_capsule(p, trochlea + Vec3{-0.006f * hs, 0.0f, 0.0f}, capitulum + Vec3{0.003f * hs, 0.0f, 0.0f},
                         0.0092f * hs), 0.004f);
  d = smin(d, sd_sphere(p, capitulum, 0.0098f * hs), 0.003f);

  // Carve shallow anatomical Olecranon Fossa & Coronoid Fossa (preserving intact supratrochlear bone wall!)
  d = smax(d, -sd_sphere(p, elbow + Vec3{-0.003f * hs, 0.014f * hs, -0.0155f * hs}, 0.0090f * hs), 0.0025f);
  d = smax(d, -sd_sphere(p, elbow + Vec3{-0.003f * hs, 0.013f * hs,  0.0155f * hs}, 0.0072f * hs), 0.0025f);
  return d;
}

float eval_forearm_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 elbow = L.elbow_r;
  const Vec3 wrist = L.wrist_r;
  const Vec3 down = norm3(wrist - elbow);
  // Anatomical semi-supinated right forearm: Radius lateral (+X), Ulna medial (-X), crisp open interosseous space!
  const Vec3 lat{1.0f, 0.0f, 0.0f};
  const Vec3 ant{0.0f, 0.0f, 1.0f};

  // --- 1. ULNA (Medial bone: hooked olecranon wrapping behind trochlea, tapering to distal styloid) ---
  const Vec3 olecranon = elbow - lat * (0.007f * hs) - down * (0.009f * hs) - ant * (0.013f * hs);
  const Vec3 ulna_neck = elbow - lat * (0.009f * hs) + down * (0.024f * hs) - ant * (0.003f * hs);
  const Vec3 ulna_cor = elbow - lat * (0.007f * hs) + down * (0.014f * hs) + ant * (0.010f * hs);
  const Vec3 ulna_mid = lerp3(ulna_neck, wrist, 0.50f) - lat * (0.011f * hs) - ant * (0.004f * hs);
  const Vec3 ulna_dist = wrist - lat * (0.014f * hs) - down * (0.004f * hs) - ant * (0.002f * hs);
  const Vec3 ulna_styl = ulna_dist - lat * (0.004f * hs) + down * (0.008f * hs);

  float d_ulna = sd_tapered_capsule(p, olecranon, ulna_neck, 0.0092f * hs, 0.0082f * hs);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, ulna_neck, ulna_cor, 0.0075f * hs, 0.0055f * hs), 0.003f);
  // Carve concave trochlear notch on anterior face of olecranon
  d_ulna = smax(d_ulna, -sd_sphere(p, elbow - lat * (0.007f * hs) + ant * (0.003f * hs), 0.0102f * hs), 0.002f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, ulna_neck, ulna_mid, 0.0072f * hs, 0.0056f * hs), 0.004f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, ulna_mid, ulna_dist, 0.0056f * hs, 0.0062f * hs), 0.004f);
  d_ulna = smin(d_ulna, sd_tapered_capsule(p, ulna_dist, ulna_styl, 0.0042f * hs, 0.0024f * hs), 0.002f);

  // --- 2. RADIUS (Lateral bone: disc radial head below capitulum, bowed shaft, broad distal wrist flare) ---
  const Vec3 rad_head = elbow + lat * (0.011f * hs) + down * (0.015f * hs) + ant * (0.004f * hs);
  const Vec3 rad_tub = rad_head + down * (0.022f * hs) - lat * (0.002f * hs) + ant * (0.003f * hs);
  const Vec3 rad_mid = lerp3(rad_tub, wrist, 0.50f) + lat * (0.017f * hs) + ant * (0.003f * hs);
  const Vec3 rad_dist = wrist + lat * (0.008f * hs) + ant * (0.001f * hs);
  const Vec3 rad_styl = rad_dist + lat * (0.012f * hs) + down * (0.009f * hs);

  // Disc-shaped radial head
  float d_rad = sd_elliptic_cyl_y(p, rad_head, 0.0088f * hs, 0.0088f * hs, 0.0045f * hs);
  d_rad = smin(d_rad, sd_tapered_capsule(p, rad_head, rad_tub, 0.0058f * hs, 0.0072f * hs), 0.003f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, rad_tub, rad_mid, 0.0064f * hs, 0.0060f * hs), 0.004f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, rad_mid, rad_dist, 0.0062f * hs, 0.0092f * hs), 0.005f);
  // Broadened mediolateral distal radial articular flare + styloid process
  d_rad = smin(d_rad, sd_flat_segment(p, rad_dist - lat * (0.006f * hs), rad_dist + lat * (0.011f * hs),
                                      ant, 0.0082f * hs, 0.0062f * hs), 0.004f);
  d_rad = smin(d_rad, sd_tapered_capsule(p, rad_dist + lat * (0.008f * hs), rad_styl, 0.0055f * hs, 0.0026f * hs), 0.002f);

  return std::min(d_ulna, d_rad);
}

/// Complete 27-Bone Articulated Right Hand (8 Carpals + 5 Metacarpals + 14 Phalanges!).
float eval_hand_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 w = L.wrist_r;
  // Construct clean anatomical right-hand frame (palm facing anteriorly & slightly medially!)
  const Vec3 y_dist = norm3(L.hand_center_r - w);           // +Y_h = distal toward fingertips
  const Vec3 z_palm = norm3({-0.38f, 0.0f, 0.925f});        // +Z_h = palmar (anterior-medial)
  const Vec3 x_rad = norm3(cross3(z_palm, y_dist));         // +X_h = radial (thumb lateral!)
  const Vec3 z_ortho = norm3(cross3(y_dist, x_rad));

  // Transform world point `p` into hand-local coordinates (origin = wrist joint center)
  const Vec3 dp = p - w;
  const Vec3 q{dot3(dp, x_rad), dot3(dp, y_dist), dot3(dp, z_ortho)};

  // Fast bounding-box guard
  if (q.y < -0.01f * hs || q.y > 0.21f * hs || std::fabs(q.x) > 0.075f * hs || std::fabs(q.z) > 0.060f * hs) {
    return 0.06f;
  }

  float d = 1e9f;

  // 1. EIGHT DISTINCT CARPAL BONES arranged in Proximal & Distal arched rows around the Carpal Tunnel!
  //    Proximal row: Scaphoid (+X), Lunate, Triquetrum, Pisiform (palmar)
  //    Distal row:   Trapezium (+X), Trapezoid, Capitate (center keystone), Hamate (-X)
  struct CarpalDef { float x, y, z, rx, ry, rz; };
  constexpr CarpalDef kCarpals[8] = {
      { 0.0155f, 0.012f,  0.0010f, 0.0056f, 0.0064f, 0.0046f},  // Scaphoid
      { 0.0035f, 0.011f, -0.0015f, 0.0054f, 0.0054f, 0.0046f},  // Lunate
      {-0.0085f, 0.012f, -0.0010f, 0.0052f, 0.0052f, 0.0045f},  // Triquetrum
      {-0.0130f, 0.014f,  0.0062f, 0.0038f, 0.0042f, 0.0042f},  // Pisiform (palmar sesamoid)
      { 0.0205f, 0.024f,  0.0045f, 0.0056f, 0.0058f, 0.0050f},  // Trapezium (thumb saddle!)
      { 0.0100f, 0.024f, -0.0005f, 0.0048f, 0.0050f, 0.0046f},  // Trapezoid
      { 0.0000f, 0.025f, -0.0015f, 0.0058f, 0.0072f, 0.0054f},  // Capitate (largest central)
      {-0.0115f, 0.024f,  0.0020f, 0.0056f, 0.0062f, 0.0054f},  // Hamate
  };
  if (q.y < 0.042f * hs) {
    for (const auto& c : kCarpals) {
      d = std::min(d, sd_ellipsoid(q, {c.x * hs, c.y * hs, c.z * hs}, {c.rx * hs, c.ry * hs, c.rz * hs}));
    }
  }

  // 2. FIVE METACARPALS + FOURTEEN ARTICULATED PHALANGES with crisp synovial joint spaces!
  //    Each bone's rounded spherical endcaps are inset from the joint plane so every MCP/PIP/DIP joint reads cleanly!
  auto add_jointed_bone = [&](Vec3 j0, Vec3 j1, float r_base, float r_mid, float r_head, float gap_mm = 0.0014f) {
    const Vec3 dir = norm3(j1 - j0);
    const float len = len3(j1 - j0);
    const float inset0 = std::min(len * 0.35f, r_base + 0.5f * gap_mm * hs);
    const float inset1 = std::min(len * 0.35f, r_head + 0.5f * gap_mm * hs);
    const Vec3 a = j0 + dir * inset0;
    const Vec3 b = j1 - dir * inset1;
    d = std::min(d, sd_waisted_bone(q, a, b, r_base, r_mid, r_head));
  };

  // --- DIGIT 1: THUMB (1st Metacarpal + Proximal Phalanx + Distal Phalanx) ---
  {
    const Vec3 j_cmc{0.0225f * hs, 0.029f * hs, 0.0065f * hs};
    const Vec3 j_mcp{0.0475f * hs, 0.072f * hs, 0.0190f * hs};
    const Vec3 j_ip  = j_mcp + Vec3{0.0140f * hs, 0.0320f * hs, 0.0060f * hs};
    const Vec3 j_tip = j_ip  + Vec3{0.0075f * hs, 0.0245f * hs, 0.0055f * hs};
    add_jointed_bone(j_cmc, j_mcp, 0.0056f * hs, 0.0040f * hs, 0.0054f * hs);
    add_jointed_bone(j_mcp, j_ip,  0.0049f * hs, 0.0034f * hs, 0.0044f * hs);
    add_jointed_bone(j_ip,  j_tip, 0.0040f * hs, 0.0029f * hs, 0.0036f * hs);
  }

  // --- DIGITS 2-5: INDEX, MIDDLE, RING, PINKY (each: Metacarpal + Prox + Mid + Distal Phalanx!) ---
  struct FingerSpec {
    float x_base, x_knuckle;
    float mc_len, p_len, m_len, d_len;
    float r_scale;
    float flex_z;
  };
  constexpr FingerSpec kFingers[4] = {
      { 0.0115f,  0.0205f, 0.068f, 0.042f, 0.026f, 0.019f, 0.96f, 0.0045f},  // Index (2)
      { 0.0005f,  0.0050f, 0.070f, 0.047f, 0.030f, 0.020f, 1.00f, 0.0055f},  // Middle (3 - longest)
      {-0.0095f, -0.0108f, 0.064f, 0.044f, 0.028f, 0.019f, 0.94f, 0.0065f},  // Ring (4)
      {-0.0185f, -0.0255f, 0.056f, 0.035f, 0.022f, 0.017f, 0.84f, 0.0075f},  // Pinky (5)
  };
  for (int f = 0; f < 4; ++f) {
    const auto& fs = kFingers[f];
    const float rs = fs.r_scale * hs;
    const float z_arch = (f == 0 || f == 3) ? 0.0025f * hs : 0.0f;
    const Vec3 j_cmc{fs.x_base * hs, 0.031f * hs, z_arch};
    const Vec3 j_mcp{fs.x_knuckle * hs, (0.031f + fs.mc_len) * hs, z_arch + 0.001f * hs};
    const float fan_x = (fs.x_knuckle - fs.x_base) * 0.28f;

    const Vec3 j_pip = j_mcp + Vec3{fan_x * 0.6f * hs, fs.p_len * hs, fs.flex_z * hs};
    const Vec3 j_dip = j_pip + Vec3{fan_x * 0.3f * hs, fs.m_len * hs, fs.flex_z * 1.4f * hs};
    const Vec3 j_tip = j_dip + Vec3{fan_x * 0.1f * hs, fs.d_len * hs, fs.flex_z * 1.1f * hs};

    add_jointed_bone(j_cmc, j_mcp, 0.0044f * rs, 0.0031f * rs, 0.0050f * rs);  // Metacarpal + knuckle head
    add_jointed_bone(j_mcp, j_pip, 0.0043f * rs, 0.0030f * rs, 0.0039f * rs);  // Proximal phalanx
    add_jointed_bone(j_pip, j_dip, 0.0036f * rs, 0.0025f * rs, 0.0033f * rs);  // Middle phalanx
    add_jointed_bone(j_dip, j_tip, 0.0030f * rs, 0.0021f * rs, 0.0027f * rs);  // Distal phalanx + ungual tuft
  }

  return d;
}

// ============================================================================
// 3. Right Lower Limb: Complete Femur, Patella, Tibia & Fibula, and 26-Bone Foot
// ============================================================================

float eval_femur_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 head = L.acetabulum_r;
  const Vec3 troch_maj = L.femur_troch_maj_r;
  const Vec3 neck_base = L.femur_neck_base_r;
  const Vec3 troch_min = neck_base + Vec3{-0.013f * hs, -0.022f * hs, -0.014f * hs};
  const Vec3 knee = L.knee_r;

  // Subtly anteriorly bowed diaphysis (physiological anterior femoral bow!)
  const Vec3 shaft_mid = lerp3(neck_base, knee, 0.50f) + Vec3{0.0f, 0.0f, 0.012f * hs};
  const Vec3 dist_top = lerp3(neck_base, knee, 0.88f) + Vec3{0.0f, 0.0f, 0.005f * hs};

  // 1. Proximal Femur: spherical head seated in acetabulum, neck, greater/lesser trochanters, intertrochanteric crest
  float d = sd_sphere(p, head, 0.0235f * hs);
  d = smin(d, sd_tapered_capsule(p, head, neck_base, 0.0145f * hs, 0.0170f * hs), 0.005f);
  d = smin(d, sd_tapered_capsule(p, neck_base, troch_maj, 0.0165f * hs, 0.0145f * hs), 0.006f);
  d = smin(d, sd_sphere(p, troch_min, 0.0110f * hs), 0.005f);
  d = smin(d, sd_capsule(p, troch_maj + Vec3{0.0f, -0.005f * hs, -0.010f * hs}, troch_min, 0.0085f * hs), 0.004f);

  // 2. Curved Waisted Femoral Shaft
  d = smin(d, sd_waisted_bone(p, neck_base, shaft_mid, 0.0165f * hs, 0.0138f * hs, 0.0132f * hs), 0.008f);
  d = smin(d, sd_waisted_bone(p, shaft_mid, dist_top, 0.0132f * hs, 0.0135f * hs, 0.0175f * hs), 0.008f);

  // 3. Distal Femur: broad Medial & Lateral Condyles + deep posterior Intercondylar Fossa + anterior Patellar Groove!
  const Vec3 med_cond = knee + Vec3{-0.0185f * hs, 0.002f * hs, -0.004f * hs};
  const Vec3 lat_cond = knee + Vec3{0.0195f * hs, 0.003f * hs, -0.003f * hs};
  d = smin(d, sd_tapered_capsule(p, dist_top, med_cond + Vec3{0.0f, 0.008f * hs, 0.0f}, 0.0145f * hs, 0.0165f * hs), 0.007f);
  d = smin(d, sd_tapered_capsule(p, dist_top, lat_cond + Vec3{0.0f, 0.008f * hs, 0.0f}, 0.0145f * hs, 0.0165f * hs), 0.007f);
  d = smin(d, sd_ellipsoid(p, med_cond, {0.0165f * hs, 0.0195f * hs, 0.0255f * hs}), 0.005f);
  d = smin(d, sd_ellipsoid(p, lat_cond, {0.0160f * hs, 0.0190f * hs, 0.0250f * hs}), 0.005f);
  // Carve posterior intercondylar notch between medial & lateral condyles
  d = smax(d, -sd_elliptic_cyl_z(p, knee + Vec3{0.0f, -0.004f * hs, -0.020f * hs}, 0.0085f * hs, 0.016f * hs, 0.018f * hs), 0.003f);
  // Gentle anterior patellar trochlear groove
  d = smax(d, -sd_sphere(p, knee + Vec3{0.0f, 0.010f * hs, 0.028f * hs}, 0.012f * hs), 0.003f);

  return d;
}

float eval_patella_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 c = L.patella_r;
  // Rounded triangular sesamoid kneecap (wider superiorly, tapered apex inferiorly)
  float d = sd_ellipsoid(p, c + Vec3{0.0f, 0.003f * hs, 0.0f}, {0.0195f * hs, 0.0175f * hs, 0.0092f * hs});
  d = smin(d, sd_tapered_capsule(p, c + Vec3{0.0f, 0.006f * hs, 0.0f}, c + Vec3{0.0f, -0.017f * hs, -0.001f * hs},
                                 0.0135f * hs, 0.0055f * hs), 0.005f);
  return d;
}

float eval_lower_leg_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 tib_top = L.tibia_top_r;
  const Vec3 ankle = L.ankle_r;

  // --- 1. TIBIA (Broad flattened tibial plateau, tibial tuberosity, triangular shin shaft, medial malleolus) ---
  const Vec3 plat_med = tib_top + Vec3{-0.017f * hs, -0.003f * hs, -0.001f * hs};
  const Vec3 plat_lat = tib_top + Vec3{0.018f * hs, -0.003f * hs, -0.001f * hs};
  const Vec3 tib_tub = tib_top + Vec3{0.0f, -0.036f * hs, 0.016f * hs};
  const Vec3 tib_neck = tib_top + Vec3{0.0f, -0.048f * hs, 0.002f * hs};
  const Vec3 tib_dist = ankle + Vec3{-0.002f * hs, 0.008f * hs, 0.001f * hs};
  const Vec3 med_mall = ankle + Vec3{-0.0195f * hs, -0.007f * hs, 0.003f * hs};

  float d_tib = sd_ellipsoid(p, plat_med, {0.0185f * hs, 0.0135f * hs, 0.0220f * hs});
  d_tib = smin(d_tib, sd_ellipsoid(p, plat_lat, {0.0185f * hs, 0.0135f * hs, 0.0215f * hs}), 0.008f);
  // Flatten superior articular tibial plateau cleanly underneath femoral condyles
  d_tib = smax(d_tib, p.y - (tib_top.y + 0.007f * hs), 0.0025f);
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_top + Vec3{0.0f, -0.006f * hs, 0.0f}, tib_neck,
                                         0.0205f * hs, 0.0135f * hs), 0.007f);
  d_tib = smin(d_tib, sd_sphere(p, tib_tub, 0.0105f * hs), 0.005f);
  d_tib = smin(d_tib, sd_waisted_bone(p, tib_neck, tib_dist, 0.0132f * hs, 0.0108f * hs, 0.0155f * hs), 0.006f);
  // Crisp anterior tibial crest ridge along the shin!
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_tub, tib_dist + Vec3{0.0f, 0.025f * hs, 0.007f * hs},
                                         0.0072f * hs, 0.0050f * hs), 0.004f);
  // Distal tibial plafond & prominent downward-projecting Medial Malleolus
  d_tib = smin(d_tib, sd_ellipsoid(p, tib_dist, {0.0185f * hs, 0.0135f * hs, 0.0165f * hs}), 0.005f);
  d_tib = smin(d_tib, sd_tapered_capsule(p, tib_dist + Vec3{-0.014f * hs, 0.006f * hs, 0.002f * hs},
                                         med_mall, 0.0085f * hs, 0.0062f * hs), 0.003f);
  // Carve concave tibial plafond vault above talar dome
  d_tib = smax(d_tib, -sd_ellipsoid(p, ankle + Vec3{0.0f, -0.011f * hs, 0.002f * hs},
                                    {0.0145f * hs, 0.0125f * hs, 0.018f * hs}), 0.002f);

  // --- 2. FIBULA (Slender posterolateral bone: seamless head -> neck -> shaft -> lateral malleolus!) ---
  const Vec3 fib_head = tib_top + Vec3{0.026f * hs, -0.020f * hs, -0.013f * hs};
  const Vec3 fib_dist = ankle + Vec3{0.0215f * hs, 0.006f * hs, -0.007f * hs};
  const Vec3 lat_mall = ankle + Vec3{0.0210f * hs, -0.0135f * hs, -0.008f * hs};

  float d_fib = sd_ellipsoid(p, fib_head, {0.0092f * hs, 0.0115f * hs, 0.0100f * hs});
  d_fib = smin(d_fib, sd_waisted_bone(p, fib_head + Vec3{0.0f, -0.006f * hs, 0.0f}, fib_dist,
                                      0.0072f * hs, 0.0049f * hs, 0.0068f * hs), 0.0045f);
  d_fib = smin(d_fib, sd_tapered_capsule(p, fib_dist, lat_mall, 0.0072f * hs, 0.0058f * hs), 0.0035f);

  return std::min(d_tib, d_fib);
}

/// Complete 26-Bone Articulated Right Foot (7 Tarsals + 5 Metatarsals + 14 Phalanges)
/// calibrated directly to curated Wave 2 `PedalRaySpec` (`first_ray_angle_deg`, `arch_height_drop_mm`)!
float eval_foot_r_sdf(const SkeletalLayout& L, Vec3 p) {
  const float hs = L.h_scale;
  const Vec3 ank = L.ankle_r;
  const float fy = L.floor_y;

  // Foot-local coordinates: origin at (ankle.x, floor_y, ankle.z); +X = lateral, +Y = up, +Z = anterior (toes!)
  const Vec3 q{p.x - ank.x, p.y - fy, p.z - ank.z};
  if (q.y < -0.012f * hs || q.y > 0.095f * hs || q.x < -0.065f * hs || q.x > 0.075f * hs ||
      q.z < -0.080f * hs || q.z > 0.220f * hs) {
    return 0.07f;
  }

  // Wave 2 physiological arch height & first-ray splay coupling (pregnancy/parity relaxin drops medial arch!)
  const float arch_drop_m = static_cast<float>(L.m.foot.arch_height_drop_mm * 1e-3);
  const float arch_h = std::max(0.005f * hs, 0.023f * hs - arch_drop_m * 0.65f);
  const float ray1_rad = static_cast<float>(L.m.foot.first_ray_angle_deg * (kPi / 180.0));
  // Slight medial splay of 1st metatarsal proportional to Wave 2 first_ray_angle_deg (~8.74-10.44 deg)
  const float ray1_medial_dx = -std::sin(ray1_rad) * 0.060f * hs;

  float d = 1e9f;

  // --- 1. SEVEN DISTINCT TARSAL BONES (Hindfoot + Midfoot Longitudinal & Transverse Arch) ---
  // (a) Talus: domed trochlea seated snugly in ankle mortise + anteromedial talar head
  const Vec3 talus_dome{0.0f, 0.056f * hs, 0.002f * hs};
  const Vec3 talus_head{-0.011f * hs, 0.026f * hs + arch_h * 0.65f, 0.036f * hs};
  float d_tal = sd_ellipsoid(q, talus_dome, {0.0145f * hs, 0.0135f * hs, 0.0185f * hs});
  d_tal = smin(d_tal, sd_tapered_capsule(q, talus_dome + Vec3{0.0f, -0.006f * hs, 0.006f * hs},
                                         talus_head, 0.0120f * hs, 0.0108f * hs), 0.004f);
  d = std::min(d, d_tal);

  // (b) Calcaneus: strong heel bone resting on ground at posterior tuberosity & angling up anteriorly
  const Vec3 calc_heel{0.002f * hs, 0.020f * hs, -0.044f * hs};
  const Vec3 calc_ant{0.006f * hs, 0.027f * hs + arch_h * 0.25f, 0.024f * hs};
  float d_calc = sd_tapered_capsule(q, calc_heel, calc_ant, 0.0175f * hs, 0.0145f * hs);
  d_calc = smin(d_calc, sd_ellipsoid(q, calc_heel + Vec3{0.0f, -0.002f * hs, -0.006f * hs},
                                     {0.0155f * hs, 0.0185f * hs, 0.0165f * hs}), 0.004f);
  // Sustentaculum tali medial shelf supporting talus
  d_calc = smin(d_calc, sd_sphere(q, {-0.012f * hs, 0.034f * hs, 0.002f * hs}, 0.0082f * hs), 0.003f);
  d = std::min(d, d_calc);

  // (c) Navicular (medial keystone of longitudinal arch!)
  const Vec3 nav_c{-0.013f * hs, 0.022f * hs + arch_h * 0.72f, 0.052f * hs};
  d = std::min(d, sd_ellipsoid(q, nav_c, {0.0135f * hs, 0.0105f * hs, 0.0080f * hs}));

  // (d) Cuboid (organic rounded lateral midfoot tarsal)
  const Vec3 cub_c{0.019f * hs, 0.018f * hs + arch_h * 0.22f, 0.049f * hs};
  d = std::min(d, sd_ellipsoid(q, cub_c, {0.0115f * hs, 0.0098f * hs, 0.0130f * hs}));

  // (e) Three Organic Wedge-Shaped Cuneiforms (Medial, Intermediate, Lateral) bridging Navicular -> Metatarsals 1-3
  const Vec3 cun_m{-0.021f * hs, 0.019f * hs + arch_h * 0.65f, 0.068f * hs};
  const Vec3 cun_i{-0.007f * hs, 0.022f * hs + arch_h * 0.70f, 0.067f * hs};
  const Vec3 cun_l{ 0.005f * hs, 0.020f * hs + arch_h * 0.52f, 0.066f * hs};
  d = std::min(d, sd_ellipsoid(q, cun_m, {0.0078f * hs, 0.0098f * hs, 0.0102f * hs}));
  d = std::min(d, sd_ellipsoid(q, cun_i, {0.0066f * hs, 0.0088f * hs, 0.0092f * hs}));
  d = std::min(d, sd_ellipsoid(q, cun_l, {0.0070f * hs, 0.0088f * hs, 0.0096f * hs}));

  // --- 2. FIVE METATARSALS + FOURTEEN ARTICULATED PEDAL PHALANGES (crisp MTP/IP joint gaps!) ---
  auto add_pedal_jointed = [&](Vec3 j0, Vec3 j1, float r0, float rm, float r1, float gap_mm = 0.0014f) {
    const Vec3 dir = norm3(j1 - j0);
    const float len = len3(j1 - j0);
    const float inset0 = std::min(len * 0.35f, r0 + 0.5f * gap_mm * hs);
    const float inset1 = std::min(len * 0.35f, r1 + 0.5f * gap_mm * hs);
    d = std::min(d, sd_waisted_bone(q, j0 + dir * inset0, j1 - dir * inset1, r0, rm, r1));
  };

  // --- RAY 1: HALLUX (Thick 1st Metatarsal splayed by Wave 2 `first_ray_angle_deg` + 2 stout phalanges!) ---
  {
    const Vec3 j_tmt{-0.022f * hs, 0.018f * hs + arch_h * 0.55f, 0.075f * hs};
    const Vec3 j_mtp{-0.022f * hs + ray1_medial_dx, 0.0115f * hs, 0.141f * hs};
    const Vec3 j_ip  = j_mtp + Vec3{0.0010f * hs, -0.0010f * hs, 0.031f * hs};
    const Vec3 j_tip = j_ip  + Vec3{0.0005f * hs, -0.0015f * hs, 0.023f * hs};
    add_pedal_jointed(j_tmt, j_mtp, 0.0078f * hs, 0.0056f * hs, 0.0082f * hs);
    add_pedal_jointed(j_mtp, j_ip,  0.0064f * hs, 0.0046f * hs, 0.0056f * hs);
    add_pedal_jointed(j_ip,  j_tip, 0.0048f * hs, 0.0036f * hs, 0.0044f * hs);
  }

  // --- RAYS 2-5: LESSER TOES (each: Metatarsal + Proximal + Middle + Distal Phalanx!) ---
  struct ToeSpec {
    float x_base, x_head;
    float z_base, z_head;
    float arch_w;
    float p_len, m_len, d_len;
    float r_scale;
  };
  constexpr ToeSpec kToes[4] = {
      {-0.007f, -0.008f, 0.073f, 0.146f, 0.62f, 0.026f, 0.015f, 0.011f, 1.00f},  // 2nd toe (longest MT)
      { 0.005f,  0.007f, 0.072f, 0.141f, 0.45f, 0.024f, 0.014f, 0.010f, 0.94f},  // 3rd toe
      { 0.016f,  0.021f, 0.069f, 0.134f, 0.28f, 0.021f, 0.012f, 0.010f, 0.88f},  // 4th toe
      { 0.026f,  0.034f, 0.063f, 0.124f, 0.14f, 0.019f, 0.011f, 0.009f, 0.84f},  // 5th toe (with styloid!)
  };
  for (int t = 0; t < 4; ++t) {
    const auto& ts = kToes[t];
    const float rs = ts.r_scale * hs;
    const Vec3 j_tmt{ts.x_base * hs, 0.014f * hs + arch_h * ts.arch_w, ts.z_base * hs};
    const Vec3 j_mtp{ts.x_head * hs, 0.0090f * hs, ts.z_head * hs};
    add_pedal_jointed(j_tmt, j_mtp, 0.0050f * rs, 0.0033f * rs, 0.0052f * rs);

    if (t == 3) {
      d = std::min(d, sd_sphere(q, j_tmt + Vec3{0.006f * hs, -0.002f * hs, -0.006f * hs}, 0.0058f * hs));
    }

    const Vec3 j_pip = j_mtp + Vec3{0.001f * hs, 0.0012f * hs, ts.p_len * hs};
    const Vec3 j_dip = j_pip + Vec3{0.0f, -0.0010f * hs, ts.m_len * hs};
    const Vec3 j_tip = j_dip + Vec3{0.0f, -0.0018f * hs, ts.d_len * hs};

    add_pedal_jointed(j_mtp, j_pip, 0.0040f * rs, 0.0027f * rs, 0.0035f * rs);
    add_pedal_jointed(j_pip, j_dip, 0.0032f * rs, 0.0023f * rs, 0.0028f * rs);
    add_pedal_jointed(j_dip, j_tip, 0.0026f * rs, 0.0019f * rs, 0.0024f * rs);
  }

  return d;
}

}  // namespace bs::anatomy::detail
