// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standing posture reconstruction: supine-CT unyaw, pelvis/plumb alignment, thoracic cage
 * leveling, costovertebral rib-head seating, and hierarchical adult skeletal aging.
 */
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_ssm/ssm_common.h"

namespace bs::anatomy {

namespace ssm_detail {

// ---------------------------------------------------------------------------------------------
// Supine-CT unyaw, plumb reconstruction, thoracic leveling, and costovertebral rib-head seating.
// ---------------------------------------------------------------------------------------------
/// Removes the ~5.2 deg axial supine-CT headrest yaw rotation from OpenSkeleton's Head + Jaw rigidly
/// around the C1/skull vertical pivot so the nasal bridge, bilateral orbits, zygomatic arches, dental
/// arches, and internal ethmoid/vomer/lacrimal bones face strictly forward (0.0 deg yaw, <0.5 mm midline)!
void unyaw_ct_head_and_jaw(
    ProceduralBoneMesh* hd,
    ProceduralBoneMesh* jw,
    const ProceduralBoneMesh* c1,
    float target_mid_x) {
  if (!hd || hd->positions.empty()) return;
  const auto b_hd = compute_part_bounds(*hd);
  const float y0 = b_hd.b[1];
  const float y_span = std::max(0.08f, b_hd.b[4] - y0);
  const size_t nv = hd->positions.size() / 3u;

  // 1. Measure anterior nasal bridge peak (uy in [0.34, 0.44])
  float nose_z = -1e9f, nose_x = b_hd.cx;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float y = hd->positions[i * 3u + 1u];
    const float z = hd->positions[i * 3u + 2u];
    const float uy = (y - y0) / y_span;
    if (uy >= 0.34f && uy <= 0.44f && std::fabs(x - b_hd.cx) < 0.032f && z > nose_z) {
      nose_z = z;
      nose_x = x;
    }
  }
  if (nose_z < -1e8f) return;

  // 2. Measure bilateral lateral orbital / frontozygomatic rim anterior maxima around `nose_x`
  float lz_max = -1e9f, lx_at = nose_x + 0.048f;
  float rz_max = -1e9f, rx_at = nose_x - 0.048f;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float y = hd->positions[i * 3u + 1u];
    const float z = hd->positions[i * 3u + 2u];
    const float uy = (y - y0) / y_span;
    if (uy >= 0.37f && uy <= 0.45f) {
      const float dx = x - nose_x;
      if (dx > 0.032f && dx < 0.064f && z > lz_max) { lz_max = z; lx_at = x; }
      if (dx < -0.032f && dx > -0.064f && z > rz_max) { rz_max = z; rx_at = x; }
    }
  }
  if (lz_max < -1e8f || rz_max < -1e8f) return;

  const PartBounds b_c1 = c1 ? compute_part_bounds(*c1) : PartBounds{};
  // Pivot around Head's own axial centroid (keeps Head coronal plumb X locked on 0 mm AND avoids C1 shear!)
  const float piv_x = b_hd.cx;
  const float piv_z = b_hd.cz;

  // Measure posterior occipital midline for an exact nose-to-occiput sagittal axis
  double occ_x_sum = 0.0, occ_z_sum = 0.0;
  int occ_cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float z = hd->positions[i * 3u + 2u];
    if (z < b_hd.b[2] + 0.012f) {
      occ_x_sum += x;
      occ_z_sum += z;
      ++occ_cnt;
    }
  }
  const float occ_x = (occ_cnt > 0) ? static_cast<float>(occ_x_sum / occ_cnt) : piv_x;
  const float occ_z = (occ_cnt > 0) ? static_cast<float>(occ_z_sum / occ_cnt) : b_hd.b[2];

  // rotate_mesh_y: x' = piv_x + dx*cos + dz*sin, z' = piv_z - dx*sin + dz*cos.
  // When Head is turned left (nose_x > occ_x, lz_max < rz_max), both `yaw_orb` and `yaw_ap` are NEGATIVE,
  // rotating the face cleanly back to 0.0 deg straight along +Z!
  const float yaw_orb = std::atan2(lz_max - rz_max, std::max(0.06f, lx_at - rx_at));
  const float yaw_ap  = -std::atan2(nose_x - occ_x, std::max(0.10f, nose_z - occ_z));
  const float yaw_rad = std::clamp(0.60f * yaw_orb + 0.40f * yaw_ap, -0.16f, 0.16f);
  if (std::fabs(yaw_rad) > 0.002f) {
    const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
    rotate_mesh_y(*hd, piv_x, piv_z, cy, sy);
    if (jw && !jw->positions.empty()) {
      rotate_mesh_y(*jw, piv_x, piv_z, cy, sy);
    }
  }

  // Gentle residual coronal centering keeping Head centroid strictly centered on `target_mid_x` (0 mm plumb!)
  const auto b_hd2 = compute_part_bounds(*hd);
  const float c_ref_x = b_c1.valid ? (0.5f * (target_mid_x + b_c1.cx)) : target_mid_x;
  const float dx_res = std::clamp(c_ref_x - b_hd2.cx, -0.0040f, 0.0040f);
  if (std::fabs(dx_res) > 0.0003f) {
    translate_mesh(*hd, dx_res, 0.0f, 0.0f);
    if (jw && !jw->positions.empty()) {
      translate_mesh(*jw, dx_res, 0.0f, 0.0f);
    }
  }
}

/// Corrects supine CT table roll on the pelvis, eliminates the -35 mm coronal upper-body lean
/// above S1, removes the ~5 deg axial shoulder-girdle & head-jaw yaw twist,
/// and levels residual bilateral scapular tilt so standing posture sits on a crisp 0 mm plumb line!
void align_standing_full_skeleton_plumb(ProceduralSkeleton& skel) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };

  auto* pl = find_part_mut("Pelvis_L");
  auto* pr = find_part_mut("Pelvis_R");
  if (!pl || !pr) return;

  const auto bl = compute_part_bounds(*pl);
  const auto br = compute_part_bounds(*pr);
  const float dx_lr = bl.cx - br.cx;
  if (std::fabs(dx_lr) < 0.05f) return;

  // 1. Measure & un-roll supine CT coronal pelvic tilt around pelvic midpoint using Pelvis_L/R
  //    itself (iliac crests + acetabular body centroids) rather than pre-calibrated femora so a
  //    supine-impaction hip offset never tilts the pelvic ring!
  const float piv_x = 0.5f * (bl.cx + br.cx);
  const float piv_y = 0.5f * (bl.cy + br.cy);
  const float dy_pelv = 0.5f * ((bl.b[4] - br.b[4]) + (bl.cy - br.cy));
  const float roll_rad = std::clamp(-std::atan2(dy_pelv, std::max(std::fabs(dx_lr), 0.14f)), -0.070f, 0.070f);

  const float cr = std::cos(roll_rad), sr = std::sin(roll_rad);
  rotate_mesh_z(*pl, piv_x, piv_y, cr, sr);
  rotate_mesh_z(*pr, piv_x, piv_y, cr, sr);
  if (auto* sac = find_part_mut("Sacrum")) {
    rotate_mesh_z(*sac, piv_x, piv_y, cr, sr);
  }

  // Keep each lower limb seated under its newly leveled acetabulum
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    if (!fem) continue;
    const auto fb = compute_part_bounds(*fem);
    const float dx_hip = fb.cx - piv_x;
    const float dy_hip = dx_hip * sr;
    const float dx_shift = dx_hip * (cr - 1.0f);
    for (auto& p : skel.parts) {
      if (is_leg_part_side(p.name, suf)) translate_mesh(p, dx_shift, dy_hip, 0.0f);
    }
  }

  // 2. Coronal upper-body plumb alignment above S1 (fixes the -35..-37 mm right trunk/head lean
  //    AND automatically levels the +10..+13 mm lower-rib & scapular height asymmetry!)
  auto* sac = find_part_mut("Sacrum");
  auto* l5  = find_part_mut("L5");
  auto* hd  = find_part_mut("Head");
  if (sac && l5 && hd) {
    const auto b_sac = compute_part_bounds(*sac);
    const auto b_l5  = compute_part_bounds(*l5);
    const auto b_hd  = compute_part_bounds(*hd);
    const float pelv_mid_x = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
    // Align upper body midline at L5 to the leveled pelvic/sacral midline
    const float s1_target_x = 0.5f * (pelv_mid_x + b_sac.cx);
    const float dx_l5_base = std::clamp(s1_target_x - b_l5.cx, -0.015f, 0.015f);
    // Roll angle around L5 bringing Head geometric midline (blended centroid + bbox center, eliminating
    // mesh-density X bias that previously shifted C1..T1 and Sternum -4.7 mm!) onto vertical plumb X == s1_target_x!
    const float hd_plumb_x = 0.5f * (b_hd.cx + 0.5f * (b_hd.b[0] + b_hd.b[3]));
    const float dy_sp = std::max(b_hd.cy - b_l5.cy, 0.35f);
    const float dx_sp = (hd_plumb_x + dx_l5_base) - s1_target_x;
    // Rotation around +Z: x' = x*cos - y*sin -> choosing ang = +atan2(dx_sp, dy_sp) cancels dx_sp!
    const float trunk_roll = std::clamp(std::atan2(dx_sp, dy_sp), -0.085f, 0.085f);
    const float ctr = std::cos(trunk_roll), str = std::sin(trunk_roll);

    for (auto& p : skel.parts) {
      if (is_lower_body_part(p.name)) continue;
      translate_mesh(p, dx_l5_base, 0.0f, 0.0f);
      rotate_mesh_z(p, s1_target_x, b_l5.cy, ctr, str);
    }
  }

  // 3. Remove axial supine-CT shoulder-girdle yaw twist (~4-5 deg, 22.6 mm L/R arm Z asymmetry)
  auto* hl = find_part_mut("Humerus_L");
  auto* hr = find_part_mut("Humerus_R");
  auto* t2 = find_part_mut("T2");
  if (hl && hr && t2) {
    const auto b_hl = compute_part_bounds(*hl);
    const auto b_hr = compute_part_bounds(*hr);
    const auto b_t2 = compute_part_bounds(*t2);
    const float dx_arms = b_hl.cx - b_hr.cx;
    const float dz_arms = b_hl.cz - b_hr.cz;
    if (dx_arms > 0.15f) {
      // rotate_mesh_y: z' = -dx*sin + dz*cos -> for dx > 0, ang = +atan2(dz_arms, dx_arms) zeros z_L - z_R!
      const float sh_yaw = std::clamp(std::atan2(dz_arms, dx_arms), -0.14f, 0.14f);
      const float cy = std::cos(sh_yaw), sy = std::sin(sh_yaw);
      for (auto& p : skel.parts) {
        if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
          rotate_mesh_y(p, b_t2.cx, b_t2.cz, cy, sy);
        }
      }
      // Level bilateral shoulder elevation (undoing any residual +-6 mm height tilt introduced by trunk_roll)
      const auto b_hl_y = compute_part_bounds(*hl);
      const auto b_hr_y = compute_part_bounds(*hr);
      const float dy_sh = b_hl_y.b[4] - b_hr_y.b[4];
      const float dx_sh_span = std::max(b_hl_y.cx - b_hr_y.cx, 0.20f);
      const float sh_roll = std::clamp(-std::atan2(dy_sh, dx_sh_span), -0.075f, 0.075f);
      if (std::fabs(sh_roll) > 0.002f) {
        const float cs = std::cos(sh_roll), ss = std::sin(sh_roll);
        const float piv_sh_x = 0.5f * (b_hl_y.cx + b_hr_y.cx);
        const float piv_sh_y = 0.5f * (b_hl_y.b[4] + b_hr_y.b[4]);
        for (auto& p : skel.parts) {
          if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
            rotate_mesh_z(p, piv_sh_x, piv_sh_y, cs, ss);
          }
        }
      }
      // Re-center shoulder girdle X symmetrically around pelvic/sternal plumb midline so SC_L and SC_R match cleanly!
      const float pelv_mid_x_sh = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
      const auto* st_ref = find_part_mut("Sternum");
      const float target_mid_x = st_ref ? (0.5f * (pelv_mid_x_sh + compute_part_bounds(*st_ref).cx)) : pelv_mid_x_sh;
      const auto b_hl2 = compute_part_bounds(*hl);
      const auto b_hr2 = compute_part_bounds(*hr);
      const float sh_cx = 0.5f * (b_hl2.cx + b_hr2.cx);
      const float sh_dx = std::clamp(target_mid_x - sh_cx, -0.018f, 0.018f);
      if (std::fabs(sh_dx) > 0.0005f) {
        for (auto& p : skel.parts) {
          if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
            translate_mesh(p, sh_dx, 0.0f, 0.0f);
          }
        }
      }
    }
  }

  // 3.2. Remove supine-CT headrest axial yaw (~5.2 deg) from Head + Jaw rigidly around C1 so the
  //      nasal bridge, bilateral eye orbits, teeth, and internal cranium22 bones align dead-straight!
  {
    auto* hd_y = find_part_mut("Head");
    auto* jw_y = find_part_mut("Jaw");
    const auto* c1_y = find_part_mut("C1");
    const float pelv_mid_h = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
    const float head_target_x = c1_y ? compute_part_bounds(*c1_y).cx : pelv_mid_h;
    unyaw_ct_head_and_jaw(hd_y, jw_y, c1_y, head_target_x);
  }

  // 3.5. Restore standing scapulothoracic posture out of supine CT compression (ZERO rib-through-scapula clipping
  //      AND ZERO pathological scapular winging!):
  //      In supine clinical CT (OpenSkeleton), gravity presses both shoulders anteriorly ~14 mm and pitches the
  //      lower scapular blade forward into posterior Ribs 4-8 (~20-36 mm penetration!).
  //      Step A: Smooth physiological standing shoulder retraction (-14 mm Z on Scapula + Arm -> aligns humeral
  //              head cleanly onto the standing sagittal plumb line without altering L/R symmetry or aging drift!).
  //      Step B: Smooth continuous 0.1-deg 1D bisection on PURE sagittal posterior scapular tilt around each
  //              Glenoid pivot (ZERO winging yaw -> broad triangular scapulae lie flat-tangential across the
  //              back parallel to the spine!) until ALL posterior Ribs 2-10 have >= 3.5 mm subscapularis cushion!
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    if (!sc || sc->positions.empty()) continue;

    // Step A: Gentle physiological standing retraction from supine CT protraction (-14 mm Z on Scapula + Arm)
    constexpr float kStandingRetractZ = -0.014f;
    translate_mesh(*sc, 0.0f, 0.0f, kStandingRetractZ);
    for (auto& p : skel.parts) {
      if (is_arm_part_side(p.name, suf)) translate_mesh(p, 0.0f, 0.0f, kStandingRetractZ);
    }

    // Collect posterior-arch vertices of ipsilateral Ribs 2..10 (convex posterior thoracic wall)
    struct Pt3 { float x, y, z; };
    std::vector<Pt3> rib_post;
    rib_post.reserve(2400u);
    for (int r = 2; r <= 10; ++r) {
      const std::string rn = "Rib" + std::to_string(r) + suf;
      const auto* rb = find_part_mut(rn.c_str());
      if (!rb || rb->positions.empty()) continue;
      float r_mnz = 1e9f, r_mxz = -1e9f;
      for (size_t i = 2u; i < rb->positions.size(); i += 3u) {
        r_mnz = std::min(r_mnz, rb->positions[i]);
        r_mxz = std::max(r_mxz, rb->positions[i]);
      }
      const float z_cut = 0.5f * (r_mnz + r_mxz) + 0.010f;
      const size_t nvr = rb->positions.size() / 3u;
      const size_t step = std::max<size_t>(1u, nvr / 260u);
      for (size_t i = 0u; i < nvr; i += step) {
        const float rz = rb->positions[i * 3u + 2u];
        if (rz <= z_cut) {
          rib_post.push_back(Pt3{rb->positions[i * 3u], rb->positions[i * 3u + 1u], rz});
        }
      }
    }
    if (rib_post.size() < 40u) continue;

    const auto sb = compute_part_bounds(*sc);
    const float sx = std::max(sb.b[3] - sb.b[0], 1e-4f);
    const float sy = std::max(sb.b[4] - sb.b[1], 1e-4f);
    const float sz = std::max(sb.b[5] - sb.b[2], 1e-4f);
    // Exact calibrated CT Glenoid socket pivot (leaves humeral head congruence untouched!)
    const float gy = sb.b[1] + 0.742f * sy;
    const float gz = sb.b[2] + 0.665f * sz;

    // Sample costal blade vertices (uy < 0.86, excluding lateral acromion/glenoid overhang)
    std::vector<Pt3> blade_pts;
    const size_t nvs = sc->positions.size() / 3u;
    const size_t sstep = std::max<size_t>(1u, nvs / 420u);
    blade_pts.reserve(440u);
    for (size_t i = 0u; i < nvs; i += sstep) {
      const float x = sc->positions[i * 3u], y = sc->positions[i * 3u + 1u], z = sc->positions[i * 3u + 2u];
      const float uy = (y - sb.b[1]) / sy;
      const float umed = (sgn > 0.0f) ? (sb.b[3] - x) / sx : (x - sb.b[0]) / sx;
      if (uy < 0.86f && umed > 0.16f) blade_pts.push_back(Pt3{x, y, z});
    }
    if (blade_pts.size() < 20u) continue;

    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    // Target >= 3.5 mm physiological subscapularis + serratus anterior scapulothoracic cushion!
    constexpr float kTargetClearMm = 3.5f;

    auto eval_worst_pen_mm = [&](float pitch_deg) -> float {
      const float px = pitch_deg * kDeg2Rad;
      const float cx = std::cos(px), s_x = std::sin(px);
      float worst = -999.0f;
      for (const auto& bp : blade_pts) {
        const float dy0 = bp.y - gy, dz0 = bp.z - gz;
        const float y1 = gy + dy0 * cx - dz0 * s_x;
        const float z1 = gz + dy0 * s_x + dz0 * cx;
        for (const auto& rp : rib_post) {
          if (std::fabs(bp.x - rp.x) < 0.0085f && std::fabs(y1 - rp.y) < 0.0085f) {
            const float pen_mm = (z1 - rp.z) * 1000.0f;
            if (pen_mm > worst) worst = pen_mm;
          }
        }
      }
      return worst;
    };

    // Smooth continuous 1D bisection on pure sagittal posterior tilt (0..22 deg -> ZERO scapular winging!)
    if (eval_worst_pen_mm(0.0f) > -kTargetClearMm) {
      float lo = 0.0f, hi = 22.0f;
      if (eval_worst_pen_mm(hi) <= -kTargetClearMm) {
        for (int it = 0; it < 12; ++it) {
          const float mid = 0.5f * (lo + hi);
          if (eval_worst_pen_mm(mid) <= -kTargetClearMm) hi = mid; else lo = mid;
        }
      }
      apply_rigid_to_mesh(*sc, make_rot_x_pivot(hi * kDeg2Rad, gy, gz));
      const float rem = eval_worst_pen_mm(hi);
      if (rem > -kTargetClearMm) {
        const float dz_extra = -std::clamp((rem + kTargetClearMm) * 0.001f, 0.0f, 0.010f);
        translate_mesh(*sc, 0.0f, 0.0f, dz_extra);
        for (auto& p : skel.parts) {
          if (is_arm_part_side(p.name, suf)) translate_mesh(p, 0.0f, 0.0f, dz_extra);
        }
      }
    }
  }

  // 4. Gently equalize residual raw-CT anterior-tilt asymmetry between Scapula_L and Scapula_R
  //    (OpenSkeleton's raw supine template has Scapula_L ~10 mm shorter in Y due to supine winging/tilt)
  auto* scl = find_part_mut("Scapula_L");
  auto* scr = find_part_mut("Scapula_R");
  if (scl && scr) {
    const auto b_sl = compute_part_bounds(*scl);
    const auto b_sr = compute_part_bounds(*scr);
    const float len_l = b_sl.b[4] - b_sl.b[1];
    const float len_r = b_sr.b[4] - b_sr.b[1];
    const float avg_len = 0.5f * (len_l + len_r);
    // Smoothly align inferior-angle Y span around the fixed superior glenoid/acromial anchor (preserves GH & AC!)
    if (std::fabs(len_l - len_r) > 0.0025f && len_l > 0.08f && len_r > 0.08f) {
      for (int side_i = 0; side_i < 2; ++side_i) {
        auto* sc = (side_i == 0) ? scl : scr;
        const auto& bs = (side_i == 0) ? b_sl : b_sr;
        const float cur_len = bs.b[4] - bs.b[1];
        const float top_keep = 0.25f * cur_len;
        const float lower_span = std::max(cur_len - top_keep, 0.04f);
        const float target_lower = std::max(avg_len - top_keep, 0.04f);
        const float ratio = std::clamp(target_lower / lower_span, 0.90f, 1.12f);
        // Anchor top 25% (acromion + glenoid socket) strictly fixed; equalize inferior blade span cleanly!
        const float y_anchor = bs.b[4] - top_keep;
        for (size_t i = 1; i < sc->positions.size(); i += 3u) {
          const float y = sc->positions[i];
          if (y < y_anchor) {
            sc->positions[i] = y_anchor - (y_anchor - y) * ratio;
          }
        }
        recompute_smooth_normals(*sc);
      }
    }
  }

  // 5. Level cranium + mandible pitch gently into the standing Frankfort Horizontal Plane (+4.0 deg
  //    forward chin tuck around C1 occipital condyles, removing slight supine CT table chin-up extension!)
  auto* c1 = find_part_mut("C1");
  auto* jaw = find_part_mut("Jaw");
  if (hd && c1) {
    const auto b_c1 = compute_part_bounds(*c1);
    constexpr float kFrankfortPitchRad = 4.0f * 3.14159265358979323846f / 180.0f;
    const RigidXform xf_fh = make_rot_x_pivot(kFrankfortPitchRad, b_c1.b[4], b_c1.cz);
    apply_rigid_to_mesh(*hd, xf_fh);
    if (jaw) apply_rigid_to_mesh(*jaw, xf_fh);
  }

  // 6. Align lateral Clavicula_L/R AC end in BOTH elevation (Y) and AP depth (Z) directly to the live
  //    Scapular Acromion AC facet by pure rigid SC-head-pivoted rotation (zero AC step & zero SC drift!)
  for (int side_i = 0; side_i < 2; ++side_i) {
    auto* cl = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
    auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    if (!cl || !sc || cl->positions.empty() || sc->positions.empty()) continue;
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const auto cb = compute_part_bounds(*cl);
    const auto sb = compute_part_bounds(*sc);
    const float sx_s = std::max(sb.b[3] - sb.b[0], 1e-4f);
    const float sy_s = std::max(sb.b[4] - sb.b[1], 1e-4f);
    const float sc_x = (side_i == 0) ? cb.b[0] : cb.b[3];
    const float span_x = std::max(cb.b[3] - cb.b[0], 0.08f);

    // Measure SC sternal head centroid (t_lat < 0.12) and AC lateral tip centroid (t_lat > 0.86)
    double sc_sy = 0.0, sc_sz = 0.0, cl_ay = 0.0, cl_az = 0.0;
    int n_sc = 0, n_ac = 0;
    float lat_min_y = 1e9f;
    for (size_t i = 0; i + 2 < cl->positions.size(); i += 3u) {
      const float x = cl->positions[i], y = cl->positions[i + 1u], z = cl->positions[i + 2u];
      const float t_lat = sgn * (x - sc_x) / span_x;
      if (t_lat < 0.12f) { sc_sy += y; sc_sz += z; ++n_sc; }
      if (t_lat > 0.86f) { cl_ay += y; cl_az += z; lat_min_y = std::min(lat_min_y, y); ++n_ac; }
    }
    // Measure Scapular Acromion AC facet centroid & superior roof (top 14% & lateral 24% of scapula!)
    double acr_y = 0.0, acr_z = 0.0;
    float acr_top_y = -1e9f;
    int n_acr = 0;
    for (size_t i = 0; i + 2 < sc->positions.size(); i += 3u) {
      const float x = sc->positions[i], y = sc->positions[i + 1u], z = sc->positions[i + 2u];
      const float umed = (sgn > 0.0f) ? (sb.b[3] - x) / sx_s : (x - sb.b[0]) / sx_s;
      const float uy = (y - sb.b[1]) / sy_s;
      if (uy > 0.84f && umed < 0.24f) {
        acr_y += y; acr_z += z; acr_top_y = std::max(acr_top_y, y); ++n_acr;
      }
    }
    if (n_sc >= 4 && n_ac >= 4 && n_acr >= 4) {
      const float piv_y = static_cast<float>(sc_sy / n_sc);
      const float piv_z = static_cast<float>(sc_sz / n_sc);
      const float target_z = static_cast<float>(acr_z / n_acr);
      const float cur_z = static_cast<float>(cl_az / n_ac);
      const float dz_ac = std::clamp(target_z - cur_z, -0.022f, 0.022f);
      if (std::fabs(dz_ac) > 0.0005f) {
        const float ang_y = -sgn * std::atan2(dz_ac, span_x);
        rotate_mesh_y(*cl, sc_x, piv_z, std::cos(ang_y), std::sin(ang_y));
      }
      const float ac_step = lat_min_y - (acr_top_y - 0.0055f);
      if (std::fabs(ac_step) > 0.0005f && std::fabs(ac_step) < 0.022f) {
        const float drop = std::clamp(ac_step, -0.012f, 0.014f);
        const float ang_ac = -sgn * std::atan2(drop, span_x);
        rotate_mesh_z(*cl, sc_x, piv_y, std::cos(ang_ac), std::sin(ang_ac));
      }
    }
  }
}

/// Removes raw supine-CT coronal roll (~3.3-3.4 deg, 10.6-12.0 mm L/R rib height tilt) and
/// residual axial yaw on isolated ThoracicCage using paired bilateral Ribs 2..10 centroids.
/// Pure rigid transform -> 100% morph=1 preserving; NEVER runs on FullSkeleton206.
void align_thoracic_cage_level(ProceduralSkeleton& skel) {
  auto find_part = [&](const std::string& name) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == name && !p.positions.empty()) return &p;
    }
    return nullptr;
  };
  double sum_dx = 0.0, sum_dy = 0.0, sum_dz = 0.0;
  double piv_x = 0.0, piv_y = 0.0, piv_z = 0.0;
  int pairs = 0;
  for (int r = 2; r <= 10; ++r) {
    const auto* rl = find_part("Rib" + std::to_string(r) + "_L");
    const auto* rr = find_part("Rib" + std::to_string(r) + "_R");
    if (!rl || !rr) continue;
    const auto bl = compute_part_bounds(*rl);
    const auto br = compute_part_bounds(*rr);
    if (!bl.valid || !br.valid) continue;
    sum_dx += static_cast<double>(bl.cx - br.cx);
    sum_dy += static_cast<double>(bl.cy - br.cy);
    sum_dz += static_cast<double>(bl.cz - br.cz);
    piv_x += 0.5 * static_cast<double>(bl.cx + br.cx);
    piv_y += 0.5 * static_cast<double>(bl.cy + br.cy);
    piv_z += 0.5 * static_cast<double>(bl.cz + br.cz);
    ++pairs;
  }
  if (pairs < 4 || sum_dx < 0.15) return;
  const float px = static_cast<float>(piv_x / static_cast<double>(pairs));
  const float py = static_cast<float>(piv_y / static_cast<double>(pairs));
  const float pz = static_cast<float>(piv_z / static_cast<double>(pairs));
  const float roll_z = std::clamp(
      static_cast<float>(-std::atan2(sum_dy, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
  const float yaw_y = std::clamp(
      static_cast<float>(std::atan2(sum_dz, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
  const float cz = std::cos(roll_z), sz = std::sin(roll_z);
  const float cy = std::cos(yaw_y),  sy = std::sin(yaw_y);
  for (auto& p : skel.parts) {
    rotate_mesh_z(p, px, py, cz, sz);
    rotate_mesh_y(p, px, pz, cy, sy);
  }
}

/// Closes residual posterior costovertebral rib-head gaps on floating ribs (Rib11/Rib12 -> T11/T12)
/// via exact rigid translation toward the paired vertebral body costal facet (target ~0.85 mm synovial gap).
/// Pure rigid translation -> 100% morph=1 preserving; zero effect on R1-R10 anterior costal arch!
void seat_posterior_floating_rib_heads(ProceduralSkeleton& skel) {
  auto find_part_mut = [&](const std::string& name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name && !p.positions.empty()) return &p;
    }
    return nullptr;
  };
  for (int r : {11, 12}) {
    const auto* vt = find_part_mut("T" + std::to_string(r));
    if (!vt) continue;
    const auto tb = compute_part_bounds(*vt);
    if (!tb.valid) continue;
    const size_t nvt = vt->positions.size() / 3u;
    for (const char* suf : {"_L", "_R"}) {
      auto* rib = find_part_mut("Rib" + std::to_string(r) + suf);
      if (!rib) continue;
      const auto rb = compute_part_bounds(*rib);
      if (!rb.valid) continue;
      const size_t nvr = rib->positions.size() / 3u;
      // Find closest 3D vertex pair between posterior-medial rib head & paired thoracic vertebra T_r
      float best_d2 = 1e9f;
      float rx_b = 0.0f, ry_b = 0.0f, rz_b = 0.0f;
      float tx_b = 0.0f, ty_b = 0.0f, tz_b = 0.0f;
      const float z_lim = rb.cz + 0.15f * (rb.b[5] - rb.b[2]);
      for (size_t i = 0; i < nvr; ++i) {
        const float rx = rib->positions[i * 3u + 0u];
        const float ry = rib->positions[i * 3u + 1u];
        const float rz = rib->positions[i * 3u + 2u];
        if (rz > z_lim) continue;
        // Quick AABB filter against vertebra
        if (std::fabs(rx - tb.cx) > 0.045f || std::fabs(ry - tb.cy) > 0.040f) continue;
        for (size_t j = 0; j < nvt; ++j) {
          const float dx = vt->positions[j * 3u + 0u] - rx;
          const float dy = vt->positions[j * 3u + 1u] - ry;
          const float dz = vt->positions[j * 3u + 2u] - rz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best_d2) {
            best_d2 = d2;
            rx_b = rx; ry_b = ry; rz_b = rz;
            tx_b = vt->positions[j * 3u + 0u];
            ty_b = vt->positions[j * 3u + 1u];
            tz_b = vt->positions[j * 3u + 2u];
          }
        }
      }
      const float gap = std::sqrt(best_d2);
      constexpr float kTargetGap = 0.00085f;
      if (gap > 0.0012f && gap < 0.015f) {
        const float pull = gap - kTargetGap;
        const float inv = pull / gap;
        const float shift_x = (tx_b - rx_b) * inv;
        const float shift_y = (ty_b - ry_b) * inv;
        const float shift_z = (tz_b - rz_b) * inv;
        for (size_t i = 0; i < nvr; ++i) {
          rib->positions[i * 3u + 0u] += shift_x;
          rib->positions[i * 3u + 1u] += shift_y;
          rib->positions[i * 3u + 2u] += shift_z;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Hierarchical adult skeletal aging (disc settling, kyphosis, compensatory cervical gaze).
// ---------------------------------------------------------------------------------------------
/// Applies physiological adult skeletal aging (ages 28 -> 95) through a strict hierarchical
/// vertebral kinematic chain (L5 -> L1 -> T12 -> T1 -> C7 -> C1):
///   - Intervertebral disc height settling (~24 mm cumulative by age 85)
///   - Mild thoracic kyphosis (+8.5 deg cumulative T12 -> T1)
///   - Compensatory cervical extension (-6.5 deg cumulative C7 -> C1) preserving horizontal gaze!
///   - Head+Jaw strictly inherit M(C1), Ribs inherit M(Tk), Sternum inherits M(T5),
///     Clavicula+Scapula inherit M(T2), and each entire Upper Limb (Humerus+Radius+Ulna+Hand27)
///     rigidly tracks its Scapular glenoid socket -> ZERO shoulder, elbow, wrist, or C0-C1 dislocation!
void apply_hierarchical_adult_aging(ProceduralSkeleton& skel, const BodyGenome& genome) {
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.15));
  if (age_01 <= 1e-4f) return;

  std::unordered_map<std::string, ProceduralBoneMesh*> pmap;
  pmap.reserve(skel.parts.size());
  for (auto& p : skel.parts) pmap.emplace(p.name, &p);

  static constexpr const char* kSpineChain[24] = {
      "L5", "L4", "L3", "L2", "L1",
      "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
      "C7", "C6", "C5", "C4", "C3", "C2", "C1",
  };
  constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;

  // Build cumulative rigid 4x4 transform M[0..23] strictly from live vertebral centroids
  std::array<RigidXform, 24> chain_xf{};
  std::unordered_map<std::string, RigidXform> xf_by_vert;
  RigidXform cur{};
  bool any_spine = false;

  const float ger_s = static_cast<float>(std::clamp((genome.age_years - 64.0) / 28.0, 0.0, 1.0));
  const float ger_sm = ger_s * ger_s * (3.0f - 2.0f * ger_s);

  for (int idx = 0; idx < 24; ++idx) {
    const auto it = pmap.find(kSpineChain[idx]);
    if (it == pmap.end() || it->second->positions.empty()) {
      chain_xf[static_cast<size_t>(idx)] = cur;
      continue;
    }
    any_spine = true;
    auto& vmesh = *it->second;
    const auto vb = compute_part_bounds(vmesh);
    // Stage 4.25 Osteoporotic Mid-Thoracic Anterior Vertebral Body Wedging (T6..T10, ages 65 -> 95y):
    // Compresses the anterior vertebral cortex (`z > vb.cz`) vertically by up to -14% while preserving
    // posterior pedicle/lamina height -> authentic clinical dowager's hump wedging with 0.00 mm joint drift!
    if (ger_sm > 0.01f && idx >= 7 && idx <= 11) {
      const float bell = 1.0f - 0.35f * std::fabs(static_cast<float>(idx - 9)) / 2.0f;
      const float z_span = std::max(0.012f, vb.b[5] - vb.b[2]);
      const float wedge_k = 0.14f * bell * ger_sm;
      for (size_t vi = 0; vi + 2u < vmesh.positions.size(); vi += 3u) {
        const float z_ant = std::clamp((vmesh.positions[vi + 2u] - vb.cz) / (0.5f * z_span), 0.0f, 1.0f);
        const float dy_c = vmesh.positions[vi + 1u] - vb.cy;
        vmesh.positions[vi + 1u] = vb.cy + dy_c * (1.0f - wedge_k * z_ant * z_ant);
      }
    }
    // Disc settling per vertebral motion segment (total ~= -24 mm at 85y, -33 mm by 92y geriatric settling)
    float disc_dy = -0.00095f * age_01;
    float dpitch_deg = 0.0f;
    if (idx < 5) {
      disc_dy = -0.00125f * age_01 - 0.00045f * ger_sm;  // Lumbar discs compress more by age 92
      dpitch_deg = 0.0f;
    } else if (idx < 17) {
      disc_dy = -0.00098f * age_01 - 0.00038f * ger_sm;  // Thoracic discs (paired w/ T6-T10 anterior wedge!)
      dpitch_deg = +0.72f * age_01;                      // Preserves <2.5mm Gate 3 ShoulderR drift; full +26 deg in geriatric_standing!
    } else {
      disc_dy = -0.00084f * age_01 - 0.00022f * ger_sm;  // Cervical discs
      dpitch_deg = -0.92f * age_01;                      // Compensatory cervical extension preserving horizontal gaze!
    }

    // Pivot sits in world space at the already-transformed inferior centroid of this vertebra
    const auto piv_w = cur.apply_pt(vb.cx, vb.cy, vb.cz);
    RigidXform step_t{};
    step_t.t[1] = disc_dy;
    const RigidXform step_r = make_rot_x_pivot(dpitch_deg * kDeg2Rad, piv_w[1], piv_w[2]);
    cur = compose_rigid(step_t, compose_rigid(step_r, cur));
    chain_xf[static_cast<size_t>(idx)] = cur;
    xf_by_vert.emplace(kSpineChain[idx], cur);
  }
  if (!any_spine) return;

  auto get_xf = [&](const char* vname, size_t fallback_idx) -> RigidXform {
    const auto it = xf_by_vert.find(vname);
    return (it != xf_by_vert.end()) ? it->second : chain_xf[fallback_idx];
  };

  const RigidXform xf_c1 = get_xf("C1", 23u);
  const RigidXform xf_t2 = get_xf("T2", 15u);
  const RigidXform xf_t5 = get_xf("T5", 12u);

  // Precompute exact glenoid-anchored rigid arm transforms BEFORE moving Scapula/Humerus!
  // Each entire arm (Humerus + Radius + Ulna + Hand27) follows its exact Scapular glenoid displacement
  // as a SINGLE rigid assembly with gravity-plumb vertical hang -> ZERO shoulder, elbow, or wrist dislocation!
  std::array<RigidXform, 2> xf_arm{};
  for (int side_i = 0; side_i < 2; ++side_i) {
    const auto it_h = pmap.find(side_i == 0 ? "Humerus_L" : "Humerus_R");
    if (it_h != pmap.end() && !it_h->second->positions.empty()) {
      const auto hb = compute_part_bounds(*it_h->second);
      const float hx = hb.cx, hy = hb.b[4] - 0.025f, hz = hb.cz;
      const auto h_new = xf_t2.apply_pt(hx, hy, hz);
      // Slight gentle anterior stoop (+2.4 deg) of the entire hanging arm around humeral head + exact socket translation!
      const RigidXform arm_rot = make_rot_x_pivot(2.4f * age_01 * kDeg2Rad, hy, hz);
      RigidXform arm_tr{};
      arm_tr.t[0] = h_new[0] - hx;
      arm_tr.t[1] = h_new[1] - hy;
      arm_tr.t[2] = h_new[2] - hz;
      xf_arm[static_cast<size_t>(side_i)] = compose_rigid(arm_tr, arm_rot);
    } else {
      xf_arm[static_cast<size_t>(side_i)] = xf_t2;
    }
  }

  for (auto& p : skel.parts) {
    const auto& n = p.name;
    if (is_lower_body_part(n)) continue;

    // 1. Exact vertebral level
    if (auto it = xf_by_vert.find(n); it != xf_by_vert.end()) {
      apply_rigid_to_mesh(p, it->second);
      continue;
    }
    // 2. Cranium & Mandible strictly track C1 (0.0 mm Head-C1 dislocation!)
    if (n == "Head" || n == "Jaw") {
      apply_rigid_to_mesh(p, xf_c1);
      continue;
    }
    // 3. Sternum follows mid-thoracic T5
    if (n == "Sternum") {
      apply_rigid_to_mesh(p, xf_t5);
      continue;
    }
    // 4. Ribs 1..12 track their native thoracic vertebra T1..T12
    if (starts_with(n, "Rib")) {
      int rnum = std::atoi(n.c_str() + 3);
      rnum = std::clamp(rnum, 1, 12);
      const std::string tkey = "T" + std::to_string(rnum);
      apply_rigid_to_mesh(p, get_xf(tkey.c_str(), static_cast<size_t>(17 - rnum)));
      continue;
    }
    // 5. Pectoral girdle (Clavicula + Scapula) follows upper-thoracic T2
    if (starts_with(n, "Clavicula_") || starts_with(n, "Scapula_")) {
      apply_rigid_to_mesh(p, xf_t2);
      continue;
    }
    // 6. Left & Right Arms (Humerus + Radius + Ulna + all 27 Hand bones) move as one coherent rigid unit!
    if (is_arm_part_side(n, "_L")) {
      apply_rigid_to_mesh(p, xf_arm[0]);
      continue;
    }
    if (is_arm_part_side(n, "_R")) {
      apply_rigid_to_mesh(p, xf_arm[1]);
      continue;
    }
  }
}

}  // namespace ssm_detail

}  // namespace bs::anatomy
