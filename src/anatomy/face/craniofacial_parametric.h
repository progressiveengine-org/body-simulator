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
 */
#include "anatomy/face/face_state.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy::face_detail {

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
};

inline CraniofacialParametricSpec hannah_moeller_craniofacial_spec() noexcept {
  // Simultaneously solved on Front 2K + Left Profile 2K + Right Profile 2K + Left Ear 2K
  // directly from clean BFAC0001 baseline (0.0000 mm collar drift, 0 ear crush, 0 nape hump).
  CraniofacialParametricSpec s{};
  s.crown_dy_mm       =  0.0f;
  s.fh_upper_dz_mm    =  7.2f;
  s.brow_dz_mm        =  3.8f;
  s.orbit_open_dz_mm  =  2.0f;
  s.occiput_fwd_mm    = 14.0f;

  s.temple_dx_mm      = -1.2f;
  s.zygoma_dx_mm      = -5.8f;
  s.midcheek_dx_mm    = -5.6f;
  s.jaw_dx_mm         = -5.2f;
  s.chin_dx_mm        = -5.8f;

  s.nose_dy_mm        =  4.2f;
  s.mouth_dy_mm       =  1.8f;
  s.chin_dy_mm        = -7.4f;
  s.jaw_arch_dy_mm    =  3.5f;

  s.nasion_dz_mm      =  0.8f;
  s.bridge_dz_mm      = -3.2f;
  s.nose_tip_dz_mm    =  1.2f;
  s.subnasale_dz_mm   = -4.5f;
  s.alar_dx_mm        = -0.5f;

  s.philtrum_dz_mm    = -0.8f;
  s.up_lip_dz_mm      = -0.6f;
  s.lo_lip_dz_mm      = -3.2f;
  s.labiomental_dz_mm =  2.2f;
  s.chin_dz_mm        =  1.4f;
  s.malar_dz_mm       =  1.6f;
  s.submental_dy_mm   =  4.5f;

  s.ear_dy_mm         = -7.6f;
  s.ear_dz_mm         = -6.8f;
  s.ear_dx_mm         = -2.4f;
  s.ear_scale_y       = -0.06f;

  s.neck_ant_dz_mm    = 14.5f;
  s.neck_lat_dx_mm    =  4.5f;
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
    const float nape_x = 1.0f - smoothstep01(0.036f * hs, 0.062f * hs, ax);
    const float occ_y_env = 1.0f - smoothstep01((0.032f - 0.016f * nape_x) * hs,
                                                (0.100f - 0.036f * nape_x) * hs, dy);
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

  // 5. Smooth orthognathic lips, mentolabial sulcus, chin & submental floor
  const float mx_w = std::exp(-std::pow(ax / (0.029f * hs), 2.0f));
  const float ch_x = 1.0f - smoothstep01(0.028f * hs, 0.062f * hs, ax);
  const float w_phil = std::exp(-std::pow((dy_l - 0.054f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_ulip = std::exp(-std::pow((dy_l - 0.061f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_llip = std::exp(-std::pow((dy_l - 0.070f * hs) / (0.010f * hs), 2.0f)) * mx_w * ant * w_head_zone;
  const float w_labi = std::exp(-std::pow((dy_l - 0.081f * hs) / (0.011f * hs), 2.0f)) * ch_x * ant * w_head_zone;
  const float w_chin = std::exp(-std::pow((dy_l - 0.095f * hs) / (0.015f * hs), 2.0f)) * ch_x * ant * w_head_zone;
  const float w_subm = std::exp(-std::pow((dy_l - 0.106f * hs) / (0.014f * hs), 2.0f)) *
                       (1.0f - smoothstep01(0.026f * hs, 0.056f * hs, ax)) *
                       smoothstep01(hc.z - 0.020f * hs, hc.z + 0.016f * hs, z0) *
                       (1.0f - smoothstep01(hc.z + 0.044f * hs, hc.z + 0.068f * hs, z0)) * w_head_zone;
  p.z += (sp.philtrum_dz_mm * w_phil + sp.up_lip_dz_mm * w_ulip + sp.lo_lip_dz_mm * w_llip +
          sp.labiomental_dz_mm * w_labi + sp.chin_dz_mm * w_chin) * mm;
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
  const float w_nant = smoothstep01(0.098f * hs, 0.120f * hs, dy_l) *
                       (1.0f - smoothstep01(0.032f * hs, 0.058f * hs, ax)) *
                       smoothstep01(hc.z - 0.008f * hs, hc.z + 0.024f * hs, z0) * w_head_zone;
  p.z -= sp.neck_ant_dz_mm * mm * w_nant;
  const float w_nlat = smoothstep01(0.104f * hs, 0.128f * hs, dy_l) *
                       smoothstep01(0.028f * hs, 0.054f * hs, ax) * w_head_zone;
  p.x -= sx * sp.neck_lat_dx_mm * mm * w_nlat;
}

}  // namespace bs::anatomy::face_detail
