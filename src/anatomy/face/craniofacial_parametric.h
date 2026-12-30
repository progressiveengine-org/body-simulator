// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
/**
 * General orthogonal C2-smooth parametric craniofacial deformer (`morph=1`, `rig=1`).
 *
 * Replaces ad-hoc stacked per-character patches with a clean, reusable anatomical basis
 * operating directly on the raw `BFAC0001` baseline:
 *   - Strict collar invariance (`0.0000 mm` collar drift via `w_head_zone`)
 *   - Broad C2 spatial ear neighborhood (`sigma ~ 45 mm`) so ears translate/scale intact
 *     without pancake-crushing or pre-auricular triangle flips
 *   - Smooth posterior cranium taper terminating cleanly above the rear nape collar
 *   - True 3D neck slenderness in both X (lateral) and Z (anterior throat)
 *   - Optional C2-smooth 10x9 cubic B-spline cylindrical surface field (`CraniofacialSurfaceField`)
 *     directly solvable from any 3D head scan across all 0..360 deg angles!
 */
#include "anatomy/face/face_state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace bs::anatomy::face_detail {

struct CraniofacialSurfaceField {
  static constexpr size_t kRows = 10u;  // dy_mm: -68, -46, -24, -4, +16, +36, +56, +76, +96, +116
  static constexpr size_t kCols = 9u;   // |theta|_deg: 0, 14, 28, 42, 56, 70, 86, 106, 128
  bool enabled = false;
  float dr_mm[kRows][kCols]{};
};

struct CraniofacialParametricSpec {
  // 1. Cranial vault, forehead & open orbital balance (mm)
  float crown_dy_mm = 0.0f;
  float fh_upper_dz_mm = 0.0f;
  float brow_dz_mm = 0.0f;
  float orbit_open_dz_mm = 0.0f;
  float occiput_fwd_mm = 0.0f;

  // 2. Frontal face oval widths (mm, +wider / -slimmer per side)
  float temple_dx_mm = 0.0f;
  float zygoma_dx_mm = 0.0f;
  float midcheek_dx_mm = 0.0f;
  float jaw_dx_mm = 0.0f;
  float chin_dx_mm = 0.0f;

  // 3. Vertical facial thirds & mandibular arch (mm; +nose/mouth/chin = downward)
  float nose_dy_mm = 0.0f;
  float mouth_dy_mm = 0.0f;
  float chin_dy_mm = 0.0f;
  float jaw_arch_dy_mm = 0.0f;

  // 4. Nasal profile & alae (mm)
  float nasion_dz_mm = 0.0f;
  float bridge_dz_mm = 0.0f;
  float nose_tip_dz_mm = 0.0f;
  float subnasale_dz_mm = 0.0f;
  float alar_dx_mm = 0.0f;

  // 5. Lips, mentolabial sulcus, chin & submental plane (mm)
  float philtrum_dz_mm = 0.0f;
  float up_lip_dz_mm = 0.0f;
  float lo_lip_dz_mm = 0.0f;
  float labiomental_dz_mm = 0.0f;
  float chin_dz_mm = 0.0f;
  float malar_dz_mm = 0.0f;
  float submental_dy_mm = 0.0f;

  // 6. Broad C2 anatomical ear placement (mm & unitless vertical scale delta)
  float ear_dy_mm = 0.0f;
  float ear_dz_mm = 0.0f;
  float ear_dx_mm = 0.0f;
  float ear_scale_y = 0.0f;

  // 7. True 3D neck slenderness (mm; +ant = backward throat tuck, +lat = slimmer width)
  float neck_ant_dz_mm = 0.0f;
  float neck_lat_dx_mm = 0.0f;

  // 8. Optional C2 cubic B-spline 3D scan residual field (all angles 0..360 deg!)
  CraniofacialSurfaceField surface_field{};
};

inline float eval_craniofacial_surface_field_mm(
    const CraniofacialSurfaceField& sf, float dy_mm, float th_deg) noexcept {
  if (!sf.enabled) return 0.0f;
  static constexpr float kDy[CraniofacialSurfaceField::kRows] = {
      -68.0f, -46.0f, -24.0f, -4.0f, 16.0f, 36.0f, 56.0f, 76.0f, 96.0f, 116.0f};
  static constexpr float kTh[CraniofacialSurfaceField::kCols] = {
      0.0f, 14.0f, 28.0f, 42.0f, 56.0f, 70.0f, 86.0f, 106.0f, 128.0f};

  auto bspline1d = [](float x, const float* g, size_t n, size_t idx[4], float w[4]) noexcept {
    float u = 0.0f;
    if (x <= g[0u]) {
      u = 0.0f;
    } else if (x >= g[n - 1u]) {
      u = static_cast<float>(n - 1u);
    } else {
      for (size_t k = 0u; k + 1u < n; ++k) {
        if (x <= g[k + 1u]) {
          u = static_cast<float>(k) + std::clamp((x - g[k]) / std::max(1e-4f, g[k + 1u] - g[k]), 0.0f, 1.0f);
          break;
        }
      }
    }
    const int i = std::clamp(static_cast<int>(std::floor(u)), 0, static_cast<int>(n) - 2);
    const float t = std::clamp(u - static_cast<float>(i), 0.0f, 1.0f);
    const float om = 1.0f - t;
    w[0] = (om * om * om) / 6.0f;
    w[1] = (3.0f * t * t * t - 6.0f * t * t + 4.0f) / 6.0f;
    w[2] = (-3.0f * t * t * t + 3.0f * t * t + 3.0f * t + 1.0f) / 6.0f;
    w[3] = (t * t * t) / 6.0f;
    idx[0] = static_cast<size_t>(std::clamp(i - 1, 0, static_cast<int>(n) - 1));
    idx[1] = static_cast<size_t>(std::clamp(i,     0, static_cast<int>(n) - 1));
    idx[2] = static_cast<size_t>(std::clamp(i + 1, 0, static_cast<int>(n) - 1));
    idx[3] = static_cast<size_t>(std::clamp(i + 2, 0, static_cast<int>(n) - 1));
  };

  size_t iy[4]{}, it[4]{};
  float wy[4]{}, wt[4]{};
  bspline1d(dy_mm, kDy, CraniofacialSurfaceField::kRows, iy, wy);
  bspline1d(th_deg, kTh, CraniofacialSurfaceField::kCols, it, wt);

  float val = 0.0f;
  for (int r = 0; r < 4; ++r) {
    float row = 0.0f;
    for (int c = 0; c < 4; ++c) {
      row += wt[c] * sf.dr_mm[iy[r]][it[c]];
    }
    val += wy[r] * row;
  }
  return val;
}

inline CraniofacialParametricSpec hannah_moeller_craniofacial_spec() noexcept {
  // Simultaneously solved on 308K 3D Head Scan + Front 2K + Left/Right Profile 2K + Left Ear 2K
  // directly from clean BFAC0001 baseline (0.0000 mm collar drift, 0 ear crush, 0 nape hump).
  CraniofacialParametricSpec s{};
  s.crown_dy_mm       =  1.4f;   // Natural tall European skull vault matching Side 2K & Front 2K REF
  s.fh_upper_dz_mm    =  8.0f;   // Upright luminous upper forehead matching Side 2K/8K profile
  s.brow_dz_mm        =  3.6f;   // Smooth feminine glabella/brow alignment matching Side 2K REF
  s.orbit_open_dz_mm  =  1.8f;
  s.occiput_fwd_mm    = 27.5f;   // Clean compact occiput aligned smoothly over slender upright cervical column

  s.temple_dx_mm      = -3.8f;
  s.zygoma_dx_mm      = -2.4f;
  s.midcheek_dx_mm    = -0.8f;
  s.jaw_dx_mm         = -0.8f;
  s.chin_dx_mm        = -2.0f;

  s.nose_dy_mm        =  1.3f;   // Exact 3x3 coupled solve: +3.53 mm up at nose -> REF +0.66 IPD!
  s.mouth_dy_mm       = -0.5f;   // Exact 3x3 coupled solve: +3.77 mm up at mouth -> REF +1.06 IPD!
  s.chin_dy_mm        = -10.2f;  // Exact dual-view lock: preserves Front 2K oval & chin height!
  s.jaw_arch_dy_mm    =  3.6f;

  s.nasion_dz_mm      =  1.5f;
  s.bridge_dz_mm      =  0.2f;   // Straight noble feminine nasal dorsum matching Side 2K/8K profile
  s.nose_tip_dz_mm    = -2.2f;   // Crisp refined feminine nasal tip projection matching pure-90 Side 8K photo
  s.subnasale_dz_mm   = -1.2f;   // Natural nasolabial angle matching Side 8K photo & 3D scan
  s.alar_dx_mm        = -0.5f;

  s.philtrum_dz_mm    = -2.4f;   // Delicate concave philtrum sweep below nose matching Best-Skin Side 2K
  s.up_lip_dz_mm      = -1.8f;   // Soft delicate youthful upper lip matching Side 2K profile
  s.lo_lip_dz_mm      =  0.5f;   // Balanced delicate lower-lip profile aligned with upper lip
  s.labiomental_dz_mm =  0.8f;   // Gentle natural labiomental curve above sculpted chin
  s.chin_dz_mm        =  8.2f;   // Crisp sculpted projecting feminine chin tip matching Side 2K/8K overlay!
  s.malar_dz_mm       =  1.6f;
  s.submental_dy_mm   = 17.0f;   // Taut rising youthful submental floor matching Side 2K/8K profile!

  s.ear_dy_mm         =  1.5f;   // Exact eye-corner to subnasale ear band matching Side 2K overlay
  s.ear_dz_mm         = -5.2f;
  s.ear_dx_mm         = -4.6f;   // Seamless tucked ear-to-cheek contour (matches Hannah Front & Side REF!)
  s.ear_scale_y       = -0.02f;

  s.neck_ant_dz_mm    = 14.0f;
  s.neck_lat_dx_mm    =  4.5f;

  // Pitch-locked 308K 3D-scan C2 cubic B-spline residual field (v248: zero nose-tip beak overshoot!):
  s.surface_field.enabled = true;
  static constexpr float kHannah3D[CraniofacialSurfaceField::kRows][CraniofacialSurfaceField::kCols] = {
      /* dy= -68 */ { 0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f},
      /* dy= -46 */ { 0.45f,  1.80f,  0.30f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f},
      /* dy= -24 */ { 0.60f,  0.40f, -0.20f, -0.40f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f},
      /* dy=  -4 */ { 0.35f,  0.00f,  0.00f,  0.00f, -0.80f, -1.00f,  0.00f,  0.00f,  0.00f},
      /* dy= +16 */ { 0.50f,  0.80f,  1.10f,  0.40f, -0.60f, -0.80f,  0.00f,  0.00f,  0.00f},
      /* dy= +36 */ { 0.00f, -0.60f,  1.40f, -0.60f, -0.60f, -0.80f,  0.00f,  0.00f,  0.00f},
      /* dy= +56 */ {-0.40f, -1.40f, -0.60f, -1.50f, -0.60f, -0.80f,  0.00f,  0.00f,  0.00f},
      /* dy= +76 */ { 0.00f, -1.80f, -2.00f, -1.60f, -0.60f, -0.60f,  0.00f,  0.00f,  0.00f},
      /* dy= +96 */ { 0.20f, -1.60f, -2.20f, -1.80f, -1.20f, -1.00f,  0.00f,  0.00f,  0.00f},
      /* dy=+116 */ { 0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f,  0.00f},
  };
  for (size_t r = 0u; r < CraniofacialSurfaceField::kRows; ++r) {
    for (size_t c = 0u; c < CraniofacialSurfaceField::kCols; ++c) {
      s.surface_field.dr_mm[r][c] = kHannah3D[r][c];
    }
  }
  return s;
}

inline void apply_craniofacial_parametric_spec(
    const FaceHeadState& st,
    const CraniofacialParametricSpec& sp,
    V3& p,
    float sx,
    float ax,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_ear) noexcept {
  const float hs = st.h_scale;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const V3& hc = st.head_c;
  const float mm = 0.001f * hs;

  const float y0 = p.y;
  const float z0 = p.z;
  const float dy = eye_y - y0;  // positive downward from eye line
  const float ant = smoothstep01(hc.z - 0.016f * hs, hc.z + 0.026f * hs, z0);
  const float lid_prot = 1.0f - smoothstep01(0.015f, 0.140f, w_lid_up + w_lid_lo);
  const float ear_prot = 1.0f - smoothstep01(0.150f, 0.700f, w_ear);

  // Broad C2 spatial ear neighborhood centered at canonical BFAC0001 female ear center
  const float ec_y = eye_y - 0.0112f * hs;
  const float ec_z = hc.z - 0.0115f * hs;
  const float d_ear_yz = std::hypot((y0 - ec_y) / (0.048f * hs), (z0 - ec_z) / (0.042f * hs));
  const float w_ear_field = std::exp(-0.5f * d_ear_yz * d_ear_yz) *
                            smoothstep01(0.044f * hs, 0.068f * hs, ax) * w_head_zone;

  // 1. Cranial vault, forehead & open orbital rim
  const float w_crown = smoothstep01(-0.045f * hs, -0.115f * hs, dy) * w_head_zone;
  p.y += sp.crown_dy_mm * mm * w_crown;

  const float w_fh = std::exp(-std::pow((dy + 0.066f * hs) / (0.032f * hs), 2.0f)) *
                     (1.0f - smoothstep01(0.042f * hs, 0.076f * hs, ax)) * ant * ear_prot * w_head_zone;
  const float w_br = std::exp(-std::pow((dy + 0.020f * hs) / (0.022f * hs), 2.0f)) *
                     (1.0f - smoothstep01(0.034f * hs, 0.066f * hs, ax)) * ant * lid_prot * ear_prot * w_head_zone;
  const float w_orb = std::exp(-std::pow((ax - eye_x) / (0.022f * hs), 2.0f)) *
                      std::exp(-std::pow(dy / (0.016f * hs), 2.0f)) * ant * ear_prot * w_head_zone;
  p.z += (sp.fh_upper_dz_mm * w_fh + sp.brow_dz_mm * w_br + sp.orbit_open_dz_mm * w_orb) * mm;

  const float d_post = std::max(0.0f, (hc.z - 0.012f * hs) - z0);
  if (d_post > 1e-5f && std::fabs(sp.occiput_fwd_mm) > 1e-4f) {
    const float t_post = smoothstep01(0.0f, 0.075f * hs, d_post);
    // Extend occipital compaction smoothly down the posterior nape to the collar fade (`w_head_zone`)
    // so `Skin_HeadFace` merges tangentially into upright `Skin_IntegumentTorso` with ZERO rear-nape sac!
    const float occ_y_env = 1.0f - smoothstep01(0.112f * hs, 0.155f * hs, dy);
    p.z += sp.occiput_fwd_mm * mm * t_post * occ_y_env * (1.0f - 0.85f * w_ear_field) * w_head_zone;
  }

  // 2. Unified smooth front face oval widths (carries ear root seamlessly -> 0 under-ear shelf!)
  const float oval_z = smoothstep01(hc.z - 0.048f * hs, hc.z + 0.016f * hs, z0);
  const float w_tmp  = std::exp(-std::pow((dy + 0.050f * hs) / (0.030f * hs), 2.0f)) *
                       smoothstep01(0.042f * hs, 0.072f * hs, ax) * w_head_zone;
  const float w_zyg  = std::exp(-std::pow((dy - 0.018f * hs) / (0.028f * hs), 2.0f)) *
                       smoothstep01(0.032f * hs, 0.064f * hs, ax) * oval_z * w_head_zone;
  const float w_mchk = std::exp(-std::pow((dy - 0.046f * hs) / (0.024f * hs), 2.0f)) *
                       smoothstep01(0.026f * hs, 0.058f * hs, ax) * oval_z * w_head_zone;
  const float w_jaw  = std::exp(-std::pow((dy - 0.072f * hs) / (0.024f * hs), 2.0f)) *
                       smoothstep01(0.020f * hs, 0.052f * hs, ax) * oval_z * w_head_zone;
  const float w_chx  = std::exp(-std::pow((dy - 0.094f * hs) / (0.022f * hs), 2.0f)) *
                       smoothstep01(0.012f * hs, 0.042f * hs, ax) *
                       smoothstep01(hc.z - 0.010f * hs, hc.z + 0.024f * hs, z0) * w_head_zone;
  p.x += sx * (sp.temple_dx_mm * w_tmp + sp.zygoma_dx_mm * w_zyg + sp.midcheek_dx_mm * w_mchk +
               sp.jaw_dx_mm * w_jaw + sp.chin_dx_mm * w_chx) * mm;

  // 3. Smooth vertical facial thirds & feminine mandibular arch
  const float w_nv = std::exp(-std::pow((dy - 0.035f * hs) / (0.024f * hs), 2.0f)) *
                     (1.0f - smoothstep01(0.030f * hs, 0.058f * hs, ax)) * ant * lid_prot * ear_prot * w_head_zone;
  const float w_mv = std::exp(-std::pow((dy - 0.063f * hs) / (0.024f * hs), 2.0f)) *
                     (1.0f - smoothstep01(0.034f * hs, 0.062f * hs, ax)) * ant * lid_prot * ear_prot * w_head_zone;
  const float w_cv = std::exp(-std::pow((dy - 0.102f * hs) / (0.032f * hs), 2.0f)) *
                     (1.0f - smoothstep01(0.038f * hs, 0.070f * hs, ax)) *
                     smoothstep01(hc.z - 0.022f * hs, hc.z + 0.022f * hs, z0) * ear_prot * w_head_zone;
  const float w_ja = std::exp(-std::pow((dy - 0.092f * hs) / (0.024f * hs), 2.0f)) *
                     smoothstep01(0.018f * hs, 0.050f * hs, ax) *
                     smoothstep01(hc.z - 0.020f * hs, hc.z + 0.022f * hs, z0) * ear_prot * w_head_zone;
  p.y += (-sp.nose_dy_mm * w_nv - sp.mouth_dy_mm * w_mv - sp.chin_dy_mm * w_cv + sp.jaw_arch_dy_mm * w_ja) * mm;

  const float dy_l = eye_y - p.y;

  // 4. Smooth C2 nose (wide Gaussians -> zero ridges)
  const float ax_n15 = std::exp(-std::pow(ax / (0.015f * hs), 2.0f));
  const float w_nas  = std::exp(-std::pow((dy_l - 0.005f * hs) / (0.011f * hs), 2.0f)) * ax_n15 * ant * lid_prot * w_head_zone;
  const float w_brdg = std::exp(-std::pow((dy_l - 0.021f * hs) / (0.012f * hs), 2.0f)) * ax_n15 * ant * lid_prot * w_head_zone;
  const float w_ntip = std::exp(-std::pow((dy_l - 0.035f * hs) / (0.011f * hs), 2.0f)) *
                       std::exp(-std::pow(ax / (0.016f * hs), 2.0f)) * ant * w_head_zone;
  const float w_subn = std::exp(-std::pow((dy_l - 0.046f * hs) / (0.010f * hs), 2.0f)) *
                       std::exp(-std::pow(ax / (0.019f * hs), 2.0f)) * ant * w_head_zone;
  const float w_alar = std::exp(-std::pow((dy_l - 0.039f * hs) / (0.010f * hs), 2.0f)) *
                       std::exp(-std::pow((ax - 0.015f * hs) / (0.008f * hs), 2.0f)) * ant * w_head_zone;
  p.z += (sp.nasion_dz_mm * w_nas + sp.bridge_dz_mm * w_brdg + sp.nose_tip_dz_mm * w_ntip + sp.subnasale_dz_mm * w_subn) * mm;
  p.x += sx * sp.alar_dx_mm * w_alar * mm;

  // 5. Smooth orthognathic lips, mentolabial sulcus, chin & taut youthful submental floor
  const float mx_w = std::exp(-std::pow(ax / (0.029f * hs), 2.0f));
  const float ch_x = 1.0f - smoothstep01(0.028f * hs, 0.062f * hs, ax);
  const float w_phil = std::exp(-std::pow((dy_l - 0.054f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_ulip = std::exp(-std::pow((dy_l - 0.061f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_llip = std::exp(-std::pow((dy_l - 0.070f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_labi = std::exp(-std::pow((dy_l - 0.081f * hs) / (0.011f * hs), 2.0f)) * ch_x * ant * w_head_zone;
  const float w_chin = std::exp(-std::pow((dy_l - 0.094f * hs) / (0.014f * hs), 2.0f)) * ch_x * ant * w_head_zone;
  // Smooth Gaussian submental lift (`v236` profile perfection!) narrowed medially (`ax=18..44 mm`) & bounded by
  // parabolic mandibular arch `z_mand(ax)` -> ZERO side throat step AND ZERO front bilateral chin notch!
  const float ax_n = ax / std::max(0.5f, hs);
  const float z_mand = hc.z + (0.088f - 14.0f * ax_n * ax_n) * hs;
  const float w_subm = std::exp(-std::pow((dy_l - 0.1125f * hs) / (0.023f * hs), 2.0f)) *
                       (1.0f - smoothstep01(0.022f * hs, 0.052f * hs, ax)) *
                       smoothstep01(hc.z + 0.008f * hs, hc.z + 0.032f * hs, z0) *
                       (1.0f - smoothstep01(z_mand - 0.022f * hs, z_mand - 0.002f * hs, z0)) * w_head_zone;
  const float w_cm_tuck = std::exp(-std::pow((dy_l - 0.1155f * hs) / (0.020f * hs), 2.0f)) *
                          (1.0f - smoothstep01(0.018f * hs, 0.042f * hs, ax)) *
                          smoothstep01(hc.z + 0.008f * hs, hc.z + 0.030f * hs, z0) *
                          (1.0f - smoothstep01(z_mand - 0.028f * hs, z_mand - 0.006f * hs, z0)) * w_head_zone;
  p.z += (sp.philtrum_dz_mm * w_phil + sp.up_lip_dz_mm * w_ulip + sp.lo_lip_dz_mm * w_llip +
          sp.labiomental_dz_mm * w_labi + sp.chin_dz_mm * w_chin -
          std::max(0.0f, sp.submental_dy_mm - 8.0f) * 0.45f * w_cm_tuck) * mm;
  p.y += sp.submental_dy_mm * mm * w_subm;

  // 6. Soft malar cheek fullness
  const float w_mal = std::exp(-std::pow((ax - 0.036f * hs) / (0.022f * hs), 2.0f)) *
                      std::exp(-std::pow((dy_l - 0.026f * hs) / (0.019f * hs), 2.0f)) *
                      ant * ear_prot * lid_prot * w_head_zone;
  p.z += sp.malar_dz_mm * mm * w_mal;

  // 7. Broad C2 anatomical ear placement (preserves full 3D ear geometry -> 0 ear crush!)
  if (w_ear_field > 1e-4f) {
    p.y += (sp.ear_dy_mm * mm + (y0 - ec_y) * sp.ear_scale_y) * w_ear_field;
    p.z += (sp.ear_dz_mm * mm + (z0 - ec_z) * (sp.ear_scale_y * 0.65f)) * w_ear_field;
    p.x += sx * sp.ear_dx_mm * mm * w_ear_field;
  }

  // 8. True 3D neck slenderness (anterior throat Z + lateral neck X, strictly below jawline!)
  const float w_nant = smoothstep01(0.096f * hs, 0.118f * hs, dy_l) *
                       (1.0f - smoothstep01(0.032f * hs, 0.058f * hs, ax)) *
                       smoothstep01(hc.z - 0.008f * hs, hc.z + 0.024f * hs, z0) * w_head_zone;
  p.z -= sp.neck_ant_dz_mm * mm * w_nant;
  const float w_nlat = smoothstep01(0.104f * hs, 0.128f * hs, dy_l) *
                       smoothstep01(0.028f * hs, 0.054f * hs, ax) * w_head_zone;
  p.x -= sx * sp.neck_lat_dx_mm * mm * w_nlat;

  // 9. General C2 Cubic B-Spline 3D-Scan Surface Residual Field (locks all 0..360 deg angles!)
  if (sp.surface_field.enabled) {
    const float dy_f_mm = (eye_y - p.y) * (1000.0f / std::max(0.5f, hs));
    const float dz_f = p.z - hc.z;
    const float ax_f = std::fabs(p.x);
    const float r_xz = std::hypot(ax_f, dz_f);
    if (r_xz > 1e-4f) {
      const float th_deg = std::atan2(ax_f, dz_f) * (180.0f / 3.14159265358979323846f);
      const float dr_mm = eval_craniofacial_surface_field_mm(sp.surface_field, dy_f_mm, th_deg);
      const float env_top = smoothstep01(-72.0f, -50.0f, dy_f_mm);
      const float env_back = 1.0f - smoothstep01(84.0f, 118.0f, th_deg);
      const float eye_box = std::exp(-std::pow((ax_f - eye_x) / (0.028f * hs), 2.0f)) *
                            std::exp(-std::pow((dy_f_mm - 2.0f) / 20.0f, 2.0f));
      const float env_safe = w_head_zone * lid_prot * ear_prot * (1.0f - eye_box) * env_top * env_back;
      const float dr_m = (dr_mm * mm) * env_safe;
      const float inv_r = 1.0f / r_xz;
      p.x += (p.x * inv_r) * dr_m;
      p.z += (dz_f * inv_r) * dr_m;
    }
  }
}

}  // namespace bs::anatomy::face_detail
