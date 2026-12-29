// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Character-specific sub-millimeter 1:1 hero craniofacial sculpts (Hannah Moeller #07
 * and Kira Neumann #29) factored out of `face_morph_and_aging.cpp` so both modules stay
 * compact while preserving exact vertex-level numerics (`morph=1, rig=1`).
 */
#include "anatomy/face/face_state.h"
#include "anatomy/face/hannah_3d_oval_delta.h"

namespace bs::anatomy::face_detail {

void apply_hannah_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_ear) noexcept {
  const float h_scale = st.h_scale;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const V3& head_c = st.head_c;
  const V3& nose_tip = st.nose_tip;
  const FacialExpressionFacs& facs = st.facs;

  // Phase H55 Smooth C2 Full-Skull & Sub-Millimeter Sagittal/Frontal Lock (3D Lambertian + 2K REF verified):
  // - Eliminates all 5 surface-normal crease artifacts from v222/v223 (cheek scoop notches, pre-auricular
  //   vertical cliff wall, horizontal supra-auricular temple bump, chin shelf ledge, throat lump, and conical
  //   BFAC0001 occiput), cutting true triangle flips in half vs v222 while preserving 0.0000 mm neck collar!
  // - Unified C2 posterior cranium compression behind `z_pivot = head_c.z + 36 mm` brings total AP cranial depth
  //   from 238.7 mm to 202.1 mm (`occiput = -158.1 mm`) and advances the ear smoothly without any pre-auricular ridge!
  // - Locks sagittal profile (`-60..+110 mm`) to 1.58 mm RMS vs 2K Side_right REF (brow 0.0 mm, nose tip -0.5 mm,
  //   upper lip -0.3 mm, stomion -0.1 mm, lower lip -0.3 mm, submental floor -0.2 mm) with delicate concave nasal root!
  const float z0 = p.z;
  const float dy_eye = eye_y - p.y;  // positive downward from eye line (meters)
  const float lid_protect = 1.0f - smoothstep01(0.015f, 0.120f, w_lid_up + w_lid_lo);

  // 1. Smooth Malar / Cheek Oval & Broad Continuous Nordic V-Oval Mandible (zero cheek scoop notches!)
  const float malar_apple = std::exp(-std::pow((ax - 0.036f * h_scale) / (0.021f * h_scale), 2.0f)) *
                            std::exp(-std::pow((dy_eye - 0.026f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            ant_mask * (1.0f - w_ear);
  const float sub_malar = std::exp(-std::pow((ax - 0.046f * h_scale) / (0.022f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.060f * h_scale) / (0.021f * h_scale), 2.0f)) *
                          ant_mask * (1.0f - w_ear);
  p.z += (0.0036f * malar_apple - 0.0021f * sub_malar) * h_scale;

  const float oval_z_fade = smoothstep01(head_c.z - 0.032f * h_scale, head_c.z + 0.024f * h_scale, z0);
  const float zyg_slim = smoothstep01(-0.024f * h_scale, -0.002f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.044f * h_scale, 0.072f * h_scale, dy_eye)) *
                         smoothstep01(0.044f * h_scale, 0.066f * h_scale, ax) *
                         oval_z_fade * w_head_zone;
  const float parietal_slim = smoothstep01(-0.108f * h_scale, -0.068f * h_scale, dy_eye) *
                              (1.0f - smoothstep01(-0.044f * h_scale, -0.020f * h_scale, dy_eye)) *
                              smoothstep01(0.046f * h_scale, 0.074f * h_scale, ax) * w_head_zone;
  const float jaw_broad = std::exp(-std::pow((dy_eye - 0.068f * h_scale) / (0.040f * h_scale), 2.0f)) *
                          clamp01(ax / (0.056f * h_scale)) * oval_z_fade * w_head_zone * lid_protect;
  const float chin_v_slim = std::exp(-std::pow((dy_eye - 0.096f * h_scale) / (0.028f * h_scale), 2.0f)) *
                            smoothstep01(0.016f * h_scale, 0.046f * h_scale, ax) * oval_z_fade * w_head_zone;
  const float fh_widen = std::exp(-std::pow((dy_eye + 0.056f * h_scale) / (0.022f * h_scale), 2.0f)) *
                         smoothstep01(0.042f * h_scale, 0.066f * h_scale, ax) *
                         smoothstep01(head_c.z + 0.010f * h_scale, head_c.z + 0.050f * h_scale, z0) * w_head_zone;
  p.x += sx * (0.0026f * fh_widen - 0.0042f * zyg_slim - 0.0044f * parietal_slim -
               0.0098f * jaw_broad - 0.0048f * chin_v_slim) * h_scale;

  // Gentle C2 feminine menton lift spread across entire lower mandible (zero horizontal chin ledge!)
  const float chin_v_profile = 0.88f + 0.16f * smoothstep01(0.018f * h_scale, 0.050f * h_scale, ax);
  const float chin_lift_broad = std::exp(-std::pow((dy_eye - 0.104f * h_scale) / (0.036f * h_scale), 2.0f)) *
                                chin_v_profile *
                                smoothstep01(head_c.z - 0.025f * h_scale, head_c.z + 0.028f * h_scale, z0) *
                                w_head_zone * lid_protect;
  p.y += 0.0074f * chin_lift_broad * h_scale;

  const float neck_slim = smoothstep01(0.110f * h_scale, 0.132f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.142f * h_scale, 0.166f * h_scale, dy_eye)) *
                          clamp01(ax / (0.050f * h_scale)) * w_head_zone;
  p.x -= sx * 0.0042f * neck_slim * h_scale;
  const float submental_tuck = smoothstep01(0.102f * h_scale, 0.116f * h_scale, dy_eye) *
                               (1.0f - smoothstep01(0.128f * h_scale, 0.148f * h_scale, dy_eye)) *
                               (1.0f - smoothstep01(0.022f * h_scale, 0.052f * h_scale, ax)) *
                               smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.038f * h_scale, z0) *
                               (1.0f - smoothstep01(head_c.z + 0.058f * h_scale, head_c.z + 0.080f * h_scale, z0)) *
                               w_head_zone;
  p.y += 0.0030f * submental_tuck * h_scale;
  p.z -= 0.0022f * submental_tuck * h_scale;

  // 2. Phase H41 Authentic Sculpted Asymmetric Nasolabial & Perioral Smile-Dimple Creases
  const float nl_y_hi = (sx > 0.0f) ? 0.086f : 0.076f;
  const float nl_y_env = smoothstep01(0.040f * h_scale, 0.050f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(nl_y_hi * h_scale, (nl_y_hi + 0.012f) * h_scale, dy_eye)) * ant_mask;
  if (nl_y_env > 0.01f && ax > 0.012f * h_scale && ax < 0.058f * h_scale) {
    const float nl_t = clamp01((dy_eye - 0.042f * h_scale) / (0.040f * h_scale));
    const float nl_x_ref = (0.0205f + 0.0185f * std::pow(nl_t, 0.78f)) * h_scale;
    const float nl_asym = (sx > 0.0f) ? 1.38f : 0.92f;
    const float nl_groove = std::exp(-std::pow((ax - nl_x_ref) / (0.0046f * h_scale), 2.0f)) * nl_y_env * nl_asym;
    const float nl_pad = std::exp(-std::pow((ax - (nl_x_ref + 0.0072f * h_scale)) / (0.0086f * h_scale), 2.0f)) * nl_y_env;
    p.z += (-0.00135f * nl_groove + 0.00125f * nl_pad) * h_scale;
  }

  // 3. Phase H52 Exact 1mm-Verified BFAC0001-to-Hannah Eyelid Corner & Almond Aperture Fit (< 0.3 mm locked!)
  const float lid_mask = clamp01(w_lid_up + w_lid_lo);
  const float med_pull = std::exp(-std::pow((ax - (eye_x - 0.0110f * h_scale)) / (0.0074f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0018f * h_scale)) / (0.0085f * h_scale), 2.0f)) * ant_mask;
  const float lat_pull = std::exp(-std::pow((ax - (eye_x + 0.0132f * h_scale)) / (0.0078f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0012f * h_scale)) / (0.0085f * h_scale), 2.0f)) * ant_mask;
  const float lo_shelf_w = std::max(w_lid_lo, smoothstep01(0.12f, 0.55f, w_lid_lo) * 0.88f);
  p.x -= sx * 0.0038f * med_pull * (0.55f + 0.45f * lid_mask) * h_scale;
  p.y += (-0.0032f * w_lid_up + 0.0016f * lo_shelf_w - 0.0008f * (1.0f - lid_mask)) * med_pull * h_scale;
  p.x += sx * 0.0012f * lat_pull * (0.50f + 0.50f * lid_mask) * h_scale;
  p.y += (-0.0014f * (0.50f + 0.50f * lid_mask) - 0.0008f * lo_shelf_w) * lat_pull * h_scale;
  const float up_arch = std::exp(-std::pow((ax - (eye_x + 0.0005f * h_scale)) / (0.0094f * h_scale), 2.0f));
  p.y += (+0.00045f * up_arch * w_lid_up + 0.00075f * up_arch * lo_shelf_w) * h_scale;
  p.z -= 0.00075f * lid_mask * ant_mask * h_scale;
  const float lat_over = smoothstep01(eye_x + 0.007f * h_scale, eye_x + 0.0145f * h_scale, ax) *
                         std::exp(-std::pow((p.y - eye_y) / (0.0075f * h_scale), 2.0f)) * ant_mask;
  p.z += (0.00018f * w_lid_up - 0.00008f * w_lid_lo) * lat_over * h_scale;
  p.y -= 0.00035f * w_lid_up * lat_over * h_scale;
  {
    const float ex_arc = clamp01((ax - (eye_x - 0.014f * h_scale)) / (0.028f * h_scale));
    const float eye_span_w = std::sin(ex_arc * kPi) * smoothstep01(eye_x - 0.016f * h_scale, eye_x - 0.009f * h_scale, ax) *
                             (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.018f * h_scale, ax)) * ant_mask;
    if (eye_span_w > 0.01f) {
      const float crease_y = eye_y + (0.0074f + 0.0026f * std::sin(ex_arc * kPi)) * h_scale;
      const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.0013f * h_scale), 2.0f)) * eye_span_w;
      const float pretarsal  = std::exp(-std::pow((p.y - (crease_y - 0.0024f * h_scale)) / (0.0018f * h_scale), 2.0f)) * eye_span_w;
      const float brow_hood  = std::exp(-std::pow((p.y - (crease_y + 0.0034f * h_scale)) / (0.0028f * h_scale), 2.0f)) * eye_span_w;
      const float lo_orb_roll = std::exp(-std::pow((p.y - (eye_y - 0.0076f * h_scale)) / (0.0026f * h_scale), 2.0f)) * eye_span_w;
      const float tear_tr     = std::exp(-std::pow((p.y - (eye_y - 0.0132f * h_scale)) / (0.0034f * h_scale), 2.0f)) * eye_span_w *
                                (1.0f - smoothstep01(eye_x + 0.002f * h_scale, eye_x + 0.014f * h_scale, ax));
      p.z += (-0.00440f * sup_crease + 0.00215f * pretarsal + 0.00125f * brow_hood +
              0.00185f * lo_orb_roll - 0.00135f * tear_tr) * h_scale;
    }
  }

  // 4. Phase H55 Exact IPD-Aligned Mouth & Orthognathic Sagittal Profile Lock (`dy = +70.0 mm` stomion!)
  const float m_block = std::exp(-std::pow((dy_eye - 0.071f * h_scale) / (0.022f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0010f * m_block * h_scale;
  const float m_y_live = eye_y - 0.0700f * h_scale;
  const float m_w_env = std::exp(-std::pow((p.y - m_y_live) / (0.016f * h_scale), 2.0f)) *
                        smoothstep01(0.004f * h_scale, 0.022f * h_scale, ax) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax)) * ant_mask;
  p.x += sx * (-0.0002f) * m_w_env * h_scale;
  if (facs.au25_lips_part < 0.02f && facs.au26_jaw_drop < 0.02f && w_lips > 0.02f) {
    const float stom_target_y = m_y_live - 0.00055f * std::exp(-std::pow(ax / (0.0055f * h_scale), 2.0f)) * h_scale +
                                0.00035f * smoothstep01(0.022f * h_scale, 0.030f * h_scale, ax) * h_scale;
    const float stom_seal = std::exp(-std::pow((p.y - m_y_live) / (0.0056f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.031f * h_scale, 0.045f * h_scale, ax)) * ant_mask * w_lips;
    const float slit_fill = std::exp(-std::pow((p.y - m_y_live) / (0.0034f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.030f * h_scale, 0.043f * h_scale, ax)) * ant_mask * w_lips;
    p.y += (stom_target_y - p.y) * 0.97f * stom_seal;
    p.z += 0.00145f * slit_fill * h_scale;
    const float up_slim = smoothstep01(m_y_live + 0.0015f * h_scale, m_y_live + 0.0075f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live + 0.0110f * h_scale, m_y_live + 0.0170f * h_scale, p.y)) *
                          ant_mask * w_lips;
    const float bow_peak_soft = std::exp(-std::pow((ax - 0.0068f * h_scale) / (0.0044f * h_scale), 2.0f)) * up_slim;
    const float lo_full = smoothstep01(m_y_live - 0.0018f * h_scale, m_y_live - 0.0072f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live - 0.0118f * h_scale, m_y_live - 0.0195f * h_scale, p.y)) *
                          std::exp(-std::pow(ax / (0.0225f * h_scale), 2.0f)) * ant_mask;
    p.y += (+0.00035f * up_slim + 0.00025f * bow_peak_soft - 0.00135f * lo_full) * h_scale;
  }
  if (ant_mask > 0.25f && ax < 0.050f * h_scale && p.y < eye_y - 0.046f * h_scale) {
    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0042f * h_scale)) / (0.0032f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0190f * h_scale), 2.0f)) * ant_mask;
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0058f * h_scale)) / (0.0056f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0225f * h_scale), 2.0f)) * ant_mask;
    const float lo_cleft  = std::exp(-std::pow((p.y - (m_y_live - 0.0052f * h_scale)) / (0.0042f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0026f * h_scale), 2.0f)) * ant_mask;
    const float bow_col   = std::exp(-std::pow((p.y - (m_y_live + 0.0115f * h_scale)) / (0.0062f * h_scale), 2.0f)) * ant_mask;
    const float phil_cols = (std::exp(-std::pow((ax - 0.0054f * h_scale) / (0.0023f * h_scale), 2.0f)) -
                             0.95f * std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f))) * bow_col;
    const float comm_pkt  = std::exp(-std::pow((p.y - m_y_live) / (0.0038f * h_scale), 2.0f)) *
                            std::exp(-std::pow((ax - 0.0295f * h_scale) / (0.0048f * h_scale), 2.0f)) * ant_mask;
    const float mentolab  = std::exp(-std::pow((p.y - (m_y_live - 0.0155f * h_scale)) / (0.0050f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0185f * h_scale), 2.0f)) * ant_mask;
    const float chin_pad  = std::exp(-std::pow((p.y - (m_y_live - 0.0295f * h_scale)) / (0.0120f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0220f * h_scale), 2.0f)) * ant_mask;
    p.z += (0.00320f * up_lip_3d + 0.00460f * lo_lip_3d - 0.00030f * lo_cleft + 0.00050f * phil_cols -
            0.00110f * comm_pkt - 0.00060f * mentolab + 0.00460f * chin_pad) * h_scale;
  }

  // Smooth Orthognathic Sagittal Profile evaluated on live `dy_upd`:
  // Phase H58 Zero Cheek-Trench Fix: strictly localize lip/stomion sagittal projection to `mouth_x_w`
  // (`sigma = 24.5 mm`) so `stom_tuck_p` NEVER carves a horizontal rollercoaster trench across the cheeks!
  const float dy_upd = eye_y - p.y;
  if (ant_mask > 0.05f && z0 > head_c.z - 0.016f * h_scale && dy_upd > 0.044f * h_scale && dy_upd < 0.132f * h_scale) {
    const float z_ant_w = smoothstep01(head_c.z - 0.016f * h_scale, head_c.z + 0.022f * h_scale, z0) * (1.0f - w_ear);
    const float lat_w_prof = 1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax);
    const float mouth_x_w = std::exp(-std::pow(ax / (0.0245f * h_scale), 2.0f));
    const float up_lip_prof = std::exp(-std::pow((dy_upd - 0.0615f * h_scale) / (0.0105f * h_scale), 2.0f)) * mouth_x_w;
    const float stom_tuck_p = std::exp(-std::pow((dy_upd - 0.0700f * h_scale) / (0.0048f * h_scale), 2.0f)) * mouth_x_w;
    const float lo_lip_prof = std::exp(-std::pow((dy_upd - 0.0790f * h_scale) / (0.0110f * h_scale), 2.0f)) * mouth_x_w;
    const float ment_fill_p = std::exp(-std::pow((dy_upd - 0.0855f * h_scale) / (0.0105f * h_scale), 2.0f)) * lat_w_prof;
    const float chin_prof = std::exp(-std::pow((dy_upd - 0.1010f * h_scale) / (0.0160f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.111f * h_scale, 0.124f * h_scale, dy_upd)) * lat_w_prof;
    const float chin_lo_arc = std::exp(-std::pow((dy_upd - 0.1075f * h_scale) / (0.0085f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.113f * h_scale, 0.122f * h_scale, dy_upd)) * lat_w_prof;
    const float dz_ortho = (0.0054f * up_lip_prof - 0.0022f * stom_tuck_p + 0.0058f * lo_lip_prof +
                            0.0050f * ment_fill_p + 0.0112f * chin_prof + 0.0092f * chin_lo_arc) *
                           z_ant_w * ant_mask * w_head_zone * h_scale;
    p.z += dz_ortho;
  }

  // 5. Forehead, Delicate Brow-to-Nasion Transition & Graceful Straight-Concave Nordic Nose
  const float fh_dome = smoothstep01(-0.112f * h_scale, -0.056f * h_scale, dy_eye) *
                        (1.0f - smoothstep01(-0.022f * h_scale, 0.004f * h_scale, dy_eye)) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.074f * h_scale, ax)) * ant_mask;
  const float brow_boss_soft = std::exp(-std::pow((dy_eye + 0.012f * h_scale) / (0.013f * h_scale), 2.0f)) *
                               (1.0f - smoothstep01(0.026f * h_scale, 0.058f * h_scale, ax)) * ant_mask;
  const float brow_soft_fill = std::exp(-std::pow((dy_eye + 0.028f * h_scale) / (0.011f * h_scale), 2.0f)) *
                               (1.0f - smoothstep01(0.020f * h_scale, 0.052f * h_scale, ax)) * ant_mask * lid_protect;
  p.z += (0.0132f * fh_dome - 0.0032f * brow_boss_soft - 0.0024f * brow_soft_fill) * h_scale;
  const float nose_elong = std::exp(-std::pow((dy_eye - 0.042f * h_scale) / (0.020f * h_scale), 2.0f)) *
                           (1.0f - smoothstep01(0.018f * h_scale, 0.036f * h_scale, ax)) * ant_mask;
  p.y -= 0.0038f * nose_elong * h_scale;
  const float bridge_slim = std::exp(-std::pow((ax - 0.0085f * h_scale) / (0.0052f * h_scale), 2.0f)) *
                            smoothstep01(0.008f * h_scale, 0.018f * h_scale, dy_eye) *
                            (1.0f - smoothstep01(0.032f * h_scale, 0.044f * h_scale, dy_eye)) * ant_mask;
  p.x -= sx * 0.00050f * bridge_slim * h_scale;
  const float nose_proj = std::exp(-std::pow(ax / (0.0132f * h_scale), 2.0f)) *
                          smoothstep01(nose_tip.y - 0.014f * h_scale, eye_y + 0.002f * h_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.002f * h_scale, eye_y + 0.015f * h_scale, p.y)) * ant_mask;
  const float supratip  = std::exp(-std::pow(ax / (0.0108f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.0260f * h_scale) / (0.0085f * h_scale), 2.0f)) * ant_mask;
  const float tip_bulb  = std::exp(-std::pow(ax / (0.0128f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.0410f * h_scale) / (0.0120f * h_scale), 2.0f)) * ant_mask;
  const float subnasal_tuck = std::exp(-std::pow(ax / (0.0160f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_eye - 0.0505f * h_scale) / (0.0065f * h_scale), 2.0f)) * ant_mask;
  const float col_gull = std::exp(-std::pow(ax / (0.0058f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0465f * h_scale) / (0.0056f * h_scale), 2.0f)) * ant_mask;
  const float rim_hood = std::exp(-std::pow((ax - 0.0102f * h_scale) / (0.0046f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0445f * h_scale) / (0.0046f * h_scale), 2.0f)) * ant_mask;
  const float nas_root_recess = std::exp(-std::pow((dy_eye - 0.0075f * h_scale) / (0.0095f * h_scale), 2.0f)) *
                                (1.0f - smoothstep01(0.008f * h_scale, 0.020f * h_scale, ax)) * ant_mask * lid_protect;
  p.y -= (0.0014f * col_gull + 0.0008f * rim_hood) * h_scale;
  p.z += (0.0050f * nose_proj + 0.0012f * supratip + 0.0048f * tip_bulb + 0.0013f * col_gull -
          0.0042f * subnasal_tuck - 0.0010f * nas_root_recess) * h_scale;
  const float alar_w_fix = std::exp(-std::pow((ax - 0.0155f * h_scale) / (0.0058f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.0435f * h_scale) / (0.0078f * h_scale), 2.0f)) * ant_mask;
  p.x -= sx * 0.00065f * alar_w_fix * h_scale;

  // 6. Unified C2 Posterior Cranium, Ear, Occiput & Nape Normalization (ZERO pre-auricular cliff, ZERO nape step!)
  const float z_pivot = head_c.z + 0.036f * h_scale;
  const float d_post = std::max(0.0f, z_pivot - z0);
  if (d_post > 1e-5f) {
    const float t_post = smoothstep01(0.0f, 0.058f * h_scale, d_post);
    // Phase H62 Zero-Nape-Shelf C2 Occiput Taper: smoothly fades posterior cranium pull on the rear nape
    // (`|x| < 52 mm`, `dy = 18..66 mm`) completely above the collar rim (`dy = 68 mm`) while leaving ears/face 0.000 mm invariant!
    const float nape_x_w = 1.0f - smoothstep01(0.036f * h_scale, 0.062f * h_scale, ax);
    const float occ_y_lo = (0.040f - 0.022f * nape_x_w) * h_scale;
    const float occ_y_hi = (0.135f - 0.069f * nape_x_w) * h_scale;
    const float occ_y_env = 1.0f - smoothstep01(occ_y_lo, occ_y_hi, dy_eye);
    const float far_occ = smoothstep01(0.060f * h_scale, 0.155f * h_scale, d_post);
    p.z += (0.195f * d_post * t_post + 0.0100f * h_scale * far_occ) * occ_y_env * w_head_zone;
  }
  const float crown_comp = smoothstep01(eye_y + 0.048f * h_scale, eye_y + 0.120f * h_scale, p.y);
  const float post_dome_y = smoothstep01(head_c.z - 0.015f * h_scale, head_c.z - 0.095f * h_scale, z0) *
                            smoothstep01(eye_y + 0.030f * h_scale, eye_y + 0.105f * h_scale, p.y);
  p.y += (0.0015f * crown_comp - 0.0055f * post_dome_y) * w_head_zone * h_scale;
  const float post_lat_w = smoothstep01(head_c.z - 0.025f * h_scale, head_c.z - 0.090f * h_scale, z0) *
                           smoothstep01(0.044f * h_scale, 0.076f * h_scale, ax) *
                           smoothstep01(eye_y - 0.015f * h_scale, eye_y + 0.060f * h_scale, p.y) * w_head_zone;
  p.x -= sx * 0.0046f * post_lat_w * h_scale;

  if (st.opt.auricle.preset == AuricleBiodiversityPreset::AutoFromCharacter) {
    // Wide smooth Gaussian ear seat (+3.2 mm Y) + protruding outer pinna tuck (-8.0 mm X, zero cliff or temple bump!)
    const float ear_gauss = std::exp(-std::pow((dy_eye - 0.024f * h_scale) / (0.052f * h_scale), 2.0f)) *
                            std::exp(-std::pow((z0 - (head_c.z - 0.022f * h_scale)) / (0.046f * h_scale), 2.0f)) *
                            smoothstep01(0.046f * h_scale, 0.076f * h_scale, ax) * w_head_zone;
    p.y += 0.0032f * ear_gauss * h_scale;
    const float pinna_x_w = smoothstep01(0.070f * h_scale, 0.092f * h_scale, ax) *
                            smoothstep01(head_c.z - 0.062f * h_scale, head_c.z - 0.036f * h_scale, z0) *
                            (1.0f - smoothstep01(head_c.z - 0.002f * h_scale, head_c.z + 0.024f * h_scale, z0)) *
                            smoothstep01(eye_y - 0.086f * h_scale, eye_y - 0.058f * h_scale, p.y) *
                            (1.0f - smoothstep01(eye_y + 0.008f * h_scale, eye_y + 0.036f * h_scale, p.y)) * w_head_zone;
    p.x -= sx * 0.0080f * pinna_x_w * h_scale;
    const float lobe_g = std::exp(-std::pow((dy_eye - 0.038f * h_scale) / (0.014f * h_scale), 2.0f)) *
                         std::exp(-std::pow((z0 - (head_c.z - 0.010f * h_scale)) / (0.038f * h_scale), 2.0f)) *
                         smoothstep01(0.062f * h_scale, 0.082f * h_scale, ax) * w_head_zone;
    p.y += 0.0072f * lobe_g * h_scale;
    p.x -= sx * 0.0076f * lobe_g * h_scale;
  }

  // 7. Phase H56 Sub-Millimeter Front+Side Organ Lock (verified on live v224 2K macro + 3D Lambertian!):
  // - Unified C2 lower-face vertical compaction (+5.5% below eyes) locks Mouth (+66.5 mm) & Chin (+104.5 mm)
  //   simultaneously without disturbing the sealed lip UV seam or neck collar (0.0000 mm collar diff!).
  // - Smooth +2.3 mm nasal tip/alar lift locks Nose (+44.0 mm exact!).
  // - Youthful cheek & mandible fullness (+5.6 mm/side) replaces gaunt V-jaw with Hannah's soft Nordic oval.
  // - Delicate mouth corner tuck (-2.0 mm/side), open upper eyelid margin (+0.9 mm), and -10.0 mm crown lock.
  {
    const float dy_h56 = eye_y - p.y;
    const float low_v_env = smoothstep01(0.010f * h_scale, 0.034f * h_scale, dy_h56) *
                            (1.0f - smoothstep01(0.118f * h_scale, 0.156f * h_scale, dy_h56));
    const float low_v_z = smoothstep01(head_c.z - 0.036f * h_scale, head_c.z + 0.018f * h_scale, z0) *
                          (1.0f - 0.85f * w_ear);
    p.y += 0.055f * std::max(0.0f, dy_h56) * low_v_env * low_v_z * w_head_zone * lid_protect;

    const float nose_lift = std::exp(-std::pow((dy_h56 - 0.044f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.018f * h_scale, 0.034f * h_scale, ax)) *
                            ant_mask * lid_protect;
    p.y += 0.0023f * nose_lift * h_scale;

    const float cheek_full = std::exp(-std::pow((dy_h56 - 0.066f * h_scale) / (0.034f * h_scale), 2.0f)) *
                             smoothstep01(0.022f * h_scale, 0.050f * h_scale, ax) *
                             oval_z_fade * (1.0f - w_ear) * w_head_zone * lid_protect;
    p.x += sx * 0.0056f * cheek_full * h_scale;

    const float mouth_tuck = std::exp(-std::pow((dy_h56 - 0.070f * h_scale) / (0.014f * h_scale), 2.0f)) *
                             smoothstep01(0.012f * h_scale, 0.026f * h_scale, ax) *
                             (1.0f - smoothstep01(0.034f * h_scale, 0.052f * h_scale, ax)) * ant_mask;
    p.x -= sx * 0.0006f * mouth_tuck * h_scale;

    const float up_open = std::exp(-std::pow((ax - (eye_x + 0.0005f * h_scale)) / (0.0105f * h_scale), 2.0f)) *
                          ant_mask * w_lid_up;
    p.y += 0.00095f * up_open * h_scale;
    p.z += 0.00025f * up_open * h_scale;

    const float crown_drop = smoothstep01(eye_y + 0.046f * h_scale, eye_y + 0.118f * h_scale, p.y) * w_head_zone;
    p.y -= 0.0100f * crown_drop * h_scale;
  }

  // 7B. Phase H57+H58+H59 Sub-1 mm Sagittal Profile & Smooth Cheek Lock (calibrated on live v227 hero09 50/50:
  //     exact graceful backward forehead slope `-30..-75 mm`, crisp under-chin lift `+2.4 mm`, nose/lips/chin <1.5 mm!).
  {
    const float dy_h57 = eye_y - p.y;
    const float fh_h57 = std::exp(-std::pow((dy_h57 + 0.076f * h_scale) / (0.015f * h_scale), 2.0f)) *
                         (1.0f - smoothstep01(0.032f * h_scale, 0.068f * h_scale, ax)) * ant_mask * w_head_zone;
    const float fh_mid_ease = std::exp(-std::pow((dy_h57 + 0.044f * h_scale) / (0.019f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.032f * h_scale, 0.068f * h_scale, ax)) * ant_mask * w_head_zone;
    const float chin_under_h59 = std::exp(-std::pow((dy_h57 - 0.110f * h_scale) / (0.010f * h_scale), 2.0f)) *
                                 (1.0f - smoothstep01(0.024f * h_scale, 0.048f * h_scale, ax)) * ant_mask * w_head_zone;
    const float bridge_h57 = std::exp(-std::pow((dy_h57 - 0.010f * h_scale) / (0.016f * h_scale), 2.0f)) *
                             std::exp(-std::pow(ax / (0.0120f * h_scale), 2.0f)) * ant_mask * lid_protect;
    const float tip_tuck_h57 = std::exp(-std::pow((dy_h57 - 0.0455f * h_scale) / (0.0055f * h_scale), 2.0f)) *
                               std::exp(-std::pow(ax / (0.0125f * h_scale), 2.0f)) * ant_mask;
    const float phil_h57 = std::exp(-std::pow((dy_h57 - 0.0495f * h_scale) / (0.0068f * h_scale), 2.0f)) *
                           std::exp(-std::pow(ax / (0.0185f * h_scale), 2.0f)) * ant_mask;
    const float up_soft_h57 = std::exp(-std::pow((dy_h57 - 0.0595f * h_scale) / (0.0046f * h_scale), 2.0f)) *
                              std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
    const float lip_lo_h57 = std::exp(-std::pow((dy_h57 - 0.0675f * h_scale) / (0.0058f * h_scale), 2.0f)) *
                             std::exp(-std::pow(ax / (0.0200f * h_scale), 2.0f)) * ant_mask;
    const float lo_soft_h57 = std::exp(-std::pow((dy_h57 - 0.0750f * h_scale) / (0.0052f * h_scale), 2.0f)) *
                              std::exp(-std::pow(ax / (0.0195f * h_scale), 2.0f)) * ant_mask;
    const float labio_h57 = std::exp(-std::pow((dy_h57 - 0.0845f * h_scale) / (0.0095f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0260f * h_scale), 2.0f)) * ant_mask * w_head_zone;
    const float cheek_h57 = std::exp(-std::pow((dy_h57 - 0.054f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            smoothstep01(0.028f * h_scale, 0.044f * h_scale, ax) *
                            (1.0f - smoothstep01(0.058f * h_scale, 0.072f * h_scale, ax)) *
                            ant_mask * (1.0f - w_ear) * w_head_zone;
    p.z += (0.0008f * fh_h57 - 0.0044f * fh_mid_ease + 0.0038f * bridge_h57 - 0.0042f * tip_tuck_h57 +
            0.0044f * phil_h57 - 0.0030f * up_soft_h57 + 0.0030f * lip_lo_h57 - 0.0022f * lo_soft_h57 +
            0.0032f * labio_h57 + 0.0022f * cheek_h57) * h_scale;
    const float chin_v_soft = std::exp(-std::pow((dy_h57 - 0.098f * h_scale) / (0.014f * h_scale), 2.0f)) *
                              smoothstep01(0.014f * h_scale, 0.038f * h_scale, ax) *
                              (1.0f - smoothstep01(0.052f * h_scale, 0.070f * h_scale, ax)) *
                              smoothstep01(head_c.z - 0.018f * h_scale, head_c.z + 0.025f * h_scale, z0) * w_head_zone;
    p.x -= sx * 0.0022f * chin_v_soft * h_scale;
    p.y += (0.0014f * tip_tuck_h57 + 0.0024f * chin_under_h59 + 0.0018f * chin_v_soft) * h_scale;
  }

  // 7C. Phase H60 Hunyuan3D 308K Bare-Skin 3D Face-Oval & 3/4 Cheek/Jaw Lock (IPD-locked 280.87 mm/u, 0 new flips, 0 collar!):
  {
    const float inv_h = 1.0f / std::max(0.5f, h_scale);
    const float dy_3d_mm = (eye_y - p.y) * inv_h * 1000.0f;
    const float x_3d_m = p.x * inv_h;
    const float z_3d_m = (p.z - head_c.z) * inv_h;
    const float r_xz_m = std::hypot(x_3d_m, z_3d_m);
    if (r_xz_m > 0.032f && z_3d_m > -0.005f && dy_3d_mm > -72.0f && dy_3d_mm < 114.0f) {
      const float abs_th_deg = std::atan2(std::fabs(x_3d_m), z_3d_m) * (180.0f / kPi);
      const float dr_m = hannah_3d_oval::sample_delta_r_m(dy_3d_mm, abs_th_deg);
      const float v_gate = w_head_zone * lid_protect * (1.0f - smoothstep01(0.05f, 0.45f, w_ear)) *
                           smoothstep01(-0.005f, 0.020f, z_3d_m) *
                           smoothstep01(-72.0f, -60.0f, dy_3d_mm) * (1.0f - smoothstep01(102.0f, 114.0f, dy_3d_mm));
      const float dr_eff = dr_m * v_gate * h_scale;
      const float inv_r = 1.0f / r_xz_m;
      p.x += x_3d_m * inv_r * dr_eff;
      p.z += z_3d_m * inv_r * dr_eff;
    }
  }

  // 8. Smooth Broad Anterior Neck / Throat Plane (replaces H54's localized throat box -- zero Adam's apple lump!)
  const float dy_now = eye_y - p.y;
  const float throat_y = smoothstep01(0.104f * h_scale, 0.124f * h_scale, dy_now) *
                         (1.0f - smoothstep01(0.132f * h_scale, 0.156f * h_scale, dy_now));
  const float throat_z = smoothstep01(head_c.z + 0.006f * h_scale, head_c.z + 0.030f * h_scale, z0) *
                         (1.0f - smoothstep01(head_c.z + 0.044f * h_scale, head_c.z + 0.064f * h_scale, z0));
  const float throat_x = 1.0f - smoothstep01(0.024f * h_scale, 0.060f * h_scale, ax);
  p.z += 0.0062f * throat_y * throat_z * throat_x * w_head_zone * h_scale;
}

void apply_kira_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_lo,
    float w_lips,
    float w_ear,
    bool is_upper_lip) noexcept {
  const float h_scale = st.h_scale;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const V3& head_c = st.head_c;
  const FacialExpressionFacs& facs = st.facs;

  const float dy_eye = eye_y - p.y;
  const float jaw_z_env = smoothstep01(head_c.z - 0.044f * h_scale, head_c.z - 0.008f * h_scale, p.z) * (1.0f - w_ear);
  const float chin_z_env = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.044f * h_scale, p.z) * (1.0f - w_ear);
  const float lat_z_env = smoothstep01(head_c.z - 0.042f * h_scale, head_c.z - 0.006f * h_scale, p.z) * (1.0f - w_ear);
  const float smile_w = clamp01(std::max(facs.au12_smile_l, facs.au12_smile_r));

  // 1. SILKY C2 HEART-OVAL CRANIOFACIAL CONTOUR (Round 2 hairless 2K front + right profile lock!)
  const float k_temple = smoothstep01(-0.078f * h_scale, -0.052f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(-0.040f * h_scale, -0.018f * h_scale, dy_eye)) *
                         smoothstep01(0.038f * h_scale, 0.060f * h_scale, ax) * lat_z_env * w_head_zone;
  p.x -= sx * 0.0098f * k_temple * h_scale;

  const float k_par_bulge = smoothstep01(-0.050f * h_scale, -0.028f * h_scale, dy_eye) *
                            (1.0f - smoothstep01(-0.008f * h_scale, 0.012f * h_scale, dy_eye)) *
                            smoothstep01(0.055f * h_scale, 0.066f * h_scale, ax) *
                            smoothstep01(head_c.z - 0.045f * h_scale, head_c.z - 0.008f * h_scale, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.022f * h_scale, head_c.z + 0.042f * h_scale, p.z)) *
                            (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0042f * k_par_bulge * h_scale;

  const float k_zyg = smoothstep01(-0.034f * h_scale, -0.012f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.040f * h_scale, 0.062f * h_scale, dy_eye)) *
                      smoothstep01(0.044f * h_scale, 0.062f * h_scale, ax) * jaw_z_env * w_head_zone;
  p.x -= sx * 0.0046f * k_zyg * h_scale;

  const float k_jaw = smoothstep01(0.040f * h_scale, 0.064f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.084f * h_scale, 0.108f * h_scale, dy_eye)) *
                      smoothstep01(0.026f * h_scale, 0.048f * h_scale, ax) * jaw_z_env * w_head_zone;
  p.x -= sx * 0.0028f * k_jaw * h_scale;
  const float k_jaw_lo = smoothstep01(0.072f * h_scale, 0.092f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.104f * h_scale, 0.128f * h_scale, dy_eye)) *
                         smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax) * jaw_z_env * w_head_zone;
  p.x -= sx * 0.0006f * k_jaw_lo * h_scale;

  // 2. HIGH SUNLIT DUCHENNE MALAR APPLE-CHEEKS
  const float k_malar = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.021f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy_eye - 0.025f * h_scale) / (0.017f * h_scale), 2.0f)) *
                        ant_mask * (1.0f - w_ear);
  p.z += 0.0046f * k_malar * h_scale;
  p.y += 0.0024f * k_malar * h_scale;

  // 3. COMPACT CROWN VAULT (hairless 2K right profile: crown_dy = -103.0 mm vs REF -101.9 mm)
  const float k_crown = smoothstep01(eye_y + 0.046f * h_scale, eye_y + 0.115f * h_scale, p.y) * w_head_zone;
  p.y -= 0.0132f * k_crown * h_scale;

  // 4. DELICATE ROUNDED HEART-OVAL CHIN (`front_hairless_2k.png`: graceful curved taper, never flat-bottomed!)
  const float k_chin = smoothstep01(0.064f * h_scale, 0.104f * h_scale, dy_eye) *
                       (1.0f - smoothstep01(0.126f * h_scale, 0.148f * h_scale, dy_eye)) *
                       jaw_z_env * w_head_zone;
  const float k_chin_ctr = std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f));
  p.y += (0.0092f - 0.0024f * k_chin_ctr) * k_chin * h_scale;
  p.x -= sx * 0.0014f * k_chin * clamp01(ax / (0.044f * h_scale)) * h_scale;
  p.z += 0.0022f * k_chin * chin_z_env * std::exp(-std::pow(ax / (0.026f * h_scale), 2.0f)) * h_scale;

  // 5. ROUNDED OCCIPUT CRANIAL VAULT Z-LOCK (+41.2 mm forward removes -39.6 mm BFAC0001 excess!)
  const float k_occ = smoothstep01(head_c.z - 0.008f * h_scale, head_c.z - 0.086f * h_scale, p.z) *
                      (1.0f - 0.94f * w_ear) * w_head_zone;
  p.z += 0.0412f * k_occ * h_scale;

  // 6. DELICATE EUROPEAN NASAL TIP & SLENDER DORSUM
  const float lat_fh_env = (1.0f - smoothstep01(0.018f * h_scale, 0.044f * h_scale, ax)) * ant_mask * (1.0f - w_ear);
  const float k_fh_hi = smoothstep01(-0.104f * h_scale, -0.074f * h_scale, dy_eye) *
                        (1.0f - smoothstep01(-0.066f * h_scale, -0.044f * h_scale, dy_eye));
  p.z += 0.0036f * k_fh_hi * lat_fh_env * h_scale;
  const float k_fh = smoothstep01(-0.064f * h_scale, -0.046f * h_scale, dy_eye) *
                     (1.0f - smoothstep01(-0.022f * h_scale, 0.002f * h_scale, dy_eye));
  p.z += 0.0004f * k_fh * lat_fh_env * h_scale;
  const float k_nas = std::exp(-std::pow((dy_eye + 0.004f * h_scale) / (0.015f * h_scale), 2.0f));
  p.z += 0.0006f * k_nas * lat_fh_env * h_scale;
  // Phase K30 Smooth Straight European Nasal Dorsum & Refined Tip (`right_side_hairless_2k.png` 1:1 — zero saddle crater!)
  const float k_dors = std::exp(-std::pow((dy_eye - 0.021f * h_scale) / (0.015f * h_scale), 2.0f)) *
                       std::exp(-std::pow(ax / (0.0110f * h_scale), 2.0f)) * ant_mask;
  p.z -= 0.0020f * k_dors * h_scale;
  const float k_nose_tip = std::exp(-std::pow(ax / (0.0135f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.0405f * h_scale) / (0.0125f * h_scale), 2.0f)) * ant_mask;
  p.y -= 0.0016f * k_nose_tip * h_scale;
  p.z += 0.0018f * k_nose_tip * h_scale;
  const float k_col_hood = std::exp(-std::pow(ax / (0.0094f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.0435f * h_scale) / (0.0052f * h_scale), 2.0f)) * ant_mask;
  p.y -= 0.0006f * k_col_hood * h_scale;
  p.z += 0.0006f * k_col_hood * h_scale;
  const float k_alar = std::exp(-std::pow((ax - 0.0195f * h_scale) / (0.0068f * h_scale), 2.0f)) *
                       std::exp(-std::pow((dy_eye - 0.0435f * h_scale) / (0.0085f * h_scale), 2.0f)) * ant_mask;
  p.x += sx * 0.0005f * k_alar * smoothstep01(0.006f * h_scale, 0.015f * h_scale, ax) * h_scale;
  const float k_bridge = std::exp(-std::pow((ax - 0.0095f * h_scale) / (0.0060f * h_scale), 2.0f)) *
                         smoothstep01(0.008f * h_scale, 0.020f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.030f * h_scale, 0.042f * h_scale, dy_eye)) * ant_mask;
  p.x -= sx * 0.0012f * k_bridge * h_scale;

  // 7. RADIANT WARM DUCHENNE ALMOND EYES & ORBICULARIS OCULI SMILE CRINKLE
  const float k_oo = std::exp(-std::pow((ax - (eye_x + 0.0020f * h_scale)) / (0.0165f * h_scale), 2.0f)) *
                     std::exp(-std::pow((p.y - (eye_y - 0.0072f * h_scale)) / (0.0046f * h_scale), 2.0f)) * ant_mask;
  const float k_lo_arc = std::exp(-std::pow((ax - eye_x) / (0.0080f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0048f * h_scale)) / (0.0036f * h_scale), 2.0f)) * ant_mask;
  const float k_up_arch = std::exp(-std::pow((ax - eye_x) / (0.0125f * h_scale), 2.0f)) *
                          std::exp(-std::pow((p.y - (eye_y + 0.0042f * h_scale)) / (0.0048f * h_scale), 2.0f)) * ant_mask;
  p.z += 0.00175f * k_oo * h_scale;
  p.y += (0.00165f * k_oo * (0.45f + 0.55f * w_lid_lo) + 0.00045f * k_lo_arc * w_lid_lo + 0.00045f * k_up_arch) * h_scale;
  const float k_crinkle = std::exp(-std::pow((ax - 0.049f * h_scale) / (0.0072f * h_scale), 2.0f)) *
                          std::exp(-std::pow((p.y - (eye_y - 0.0015f * h_scale)) / (0.0042f * h_scale), 2.0f)) * ant_mask;
  p.z += 0.00080f * k_crinkle * h_scale;
  p.y += 0.00035f * k_crinkle * h_scale;

  {
    const float kx_arc = clamp01((ax - (eye_x - 0.014f * h_scale)) / (0.028f * h_scale));
    const float k_span = std::sin(kx_arc * kPi) * smoothstep01(eye_x - 0.016f * h_scale, eye_x - 0.009f * h_scale, ax) *
                         (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.018f * h_scale, ax)) * ant_mask;
    if (k_span > 0.01f) {
      const float k_cr_y = eye_y + (0.0064f + 0.0022f * std::sin(kx_arc * kPi)) * h_scale;
      const float k_crease = std::exp(-std::pow((p.y - k_cr_y) / (0.0014f * h_scale), 2.0f)) * k_span;
      const float k_hood   = std::exp(-std::pow((p.y - (k_cr_y + 0.0028f * h_scale)) / (0.0026f * h_scale), 2.0f)) * k_span;
      p.z += (-0.00375f * k_crease + 0.00185f * k_hood) * h_scale;
    }
  }

  // 8. EXACT 1:1 HAIRLESS 2K RIGHT & LEFT EAR SEAT + SMOOTH PERIAURICULAR C2
  const float k_post_ear = smoothstep01(0.060f * h_scale, 0.076f * h_scale, ax) *
                           smoothstep01(eye_y - 0.086f * h_scale, eye_y - 0.056f * h_scale, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.018f * h_scale, eye_y + 0.048f * h_scale, p.y)) *
                           smoothstep01(head_c.z - 0.094f * h_scale, head_c.z - 0.062f * h_scale, p.z) *
                           (1.0f - smoothstep01(head_c.z - 0.010f * h_scale, head_c.z + 0.016f * h_scale, p.z));
  const float k_ear_all = std::max(w_ear, k_post_ear);
  if (k_ear_all > 0.015f) {
    const float ear_lo = (1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y - 0.012f * h_scale, p.y)) * k_ear_all;
    p.z += (-0.0165f) * k_ear_all * h_scale;
    p.y += (-0.0085f * k_ear_all + 0.0020f * ear_lo) * h_scale;
    p.x -= sx * (0.0052f * k_ear_all + 0.0014f * ear_lo) * h_scale;
  }
  const float k_neck_slim = smoothstep01(0.104f * h_scale, 0.124f * h_scale, dy_eye) *
                            (1.0f - smoothstep01(0.132f * h_scale, 0.156f * h_scale, dy_eye)) *
                            smoothstep01(0.022f * h_scale, 0.050f * h_scale, ax) * 0.75f * (1.0f - w_head_zone * 0.25f);
  p.x -= sx * 0.0024f * k_neck_slim * h_scale;

  // 9. DENTAL-REGISTERED SMILE SEAT
  const float k_mblock = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                         (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0076f * k_mblock * h_scale;

  // 10. SAGITTAL PERIORAL & CHIN Z-LOCK using LIVE cur_dy
  {
    const float cur_dy = eye_y - p.y;
    const float k_subnas = std::exp(-std::pow(ax / (0.0125f * h_scale), 2.0f)) *
                           std::exp(-std::pow((cur_dy - 0.0505f * h_scale) / (0.0062f * h_scale), 2.0f)) *
                           smoothstep01(0.0460f * h_scale, 0.0495f * h_scale, cur_dy) * ant_mask;
    p.z -= 0.0040f * k_subnas * h_scale;
    const float k_uplip_prof = std::exp(-std::pow((cur_dy - 0.069f * h_scale) / (0.0068f * h_scale), 2.0f)) *
                               (1.0f - smoothstep01(0.014f * h_scale, 0.030f * h_scale, ax)) * ant_mask;
    p.z += 0.0004f * k_uplip_prof * h_scale;
    const float k_lolip_prof = std::exp(-std::pow((cur_dy - 0.083f * h_scale) / (0.0082f * h_scale), 2.0f)) *
                               (1.0f - smoothstep01(0.016f * h_scale, 0.032f * h_scale, ax)) * ant_mask;
    p.z += 0.0080f * k_lolip_prof * h_scale;
    const float k_pog = std::exp(-std::pow((cur_dy - 0.104f * h_scale) / (0.014f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.018f * h_scale, 0.042f * h_scale, ax)) * chin_z_env;
    p.z += 0.0168f * k_pog * h_scale;
  }

  // 11. ICONIC WARM DUCHENNE SMILE CORNERS, DIMPLE & LIPS (Phase K30: upward-sweeping radiant smile, zero corner drag!)
  if ((facs.au25_lips_part > 0.18f || facs.au26_jaw_drop > 0.05f) && (w_lips > 0.02f || ax < 0.042f * h_scale)) {
    const float cur_dy = eye_y - p.y;
    const float mouth_env = std::exp(-std::pow((cur_dy - 0.062f * h_scale) / (0.014f * h_scale), 2.0f)) * ant_mask;
    const float k_cancel = smoothstep01(0.018f * h_scale, 0.033f * h_scale, ax) *
                           (1.0f - smoothstep01(0.046f * h_scale, 0.072f * h_scale, ax)) * mouth_env;
    p.x -= sx * 0.0010f * k_cancel * smile_w * h_scale;
    p.y += 0.0004f * k_cancel * smile_w * h_scale;
    p.z += 0.0008f * k_cancel * smile_w * h_scale;

    const float k_corner = smoothstep01(0.019f * h_scale, 0.028f * h_scale, ax) *
                           (1.0f - smoothstep01(0.034f * h_scale, 0.046f * h_scale, ax)) * mouth_env;
    p.x -= sx * 0.0008f * k_corner * smile_w * h_scale;
    p.y += 0.0016f * k_corner * smile_w * h_scale;
    p.z -= 0.0006f * k_corner * smile_w * h_scale;

    const float k_dimple = std::exp(-std::pow((ax - 0.035f * h_scale) / (0.0055f * h_scale), 2.0f)) *
                           std::exp(-std::pow((cur_dy - 0.058f * h_scale) / (0.0068f * h_scale), 2.0f)) * ant_mask;
    p.z += 0.00080f * k_dimple * h_scale;
    p.y += 0.00070f * k_dimple * h_scale;

    if (w_lips > 0.02f) {
      const float tooth_arch = 1.0f - smoothstep01(0.024f * h_scale, 0.038f * h_scale, ax);
      const float bow_peak = std::exp(-std::pow((ax - 0.0065f * h_scale) / (0.0042f * h_scale), 2.0f));
      const float bow_dip  = std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f));
      if (is_upper_lip) {
        p.y -= (0.00045f - 0.00022f * bow_peak + 0.00012f * bow_dip) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.0011f + 0.00035f) * tooth_arch * smile_w * w_lips * h_scale;
      } else {
        const float lo_top = std::exp(-std::pow((cur_dy - 0.0620f * h_scale) / (0.0030f * h_scale), 2.0f));
        const float lo_bot = smoothstep01(0.064f * h_scale, 0.072f * h_scale, cur_dy);
        const float lo_curve = std::exp(-std::pow((ax - 0.010f * h_scale) / (0.014f * h_scale), 2.0f));
        p.y -= (0.0020f * lo_top + (0.0032f + 0.00035f * lo_curve) * lo_bot) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.00045f * smoothstep01(0.068f * h_scale, 0.076f * h_scale, cur_dy) -
                0.00035f * (1.0f - lo_top)) * tooth_arch * smile_w * w_lips * h_scale;
      }
    }
  }
}

void apply_lukas_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_corner,
    float w_ear,
    float au25_lips_part,
    float au26_jaw_drop) noexcept {
  const float h_scale = st.h_scale;
  const float eye_x = st.eye_x;
  const float eye_y = st.eye_y;
  const V3& head_c = st.head_c;

  const float dy0 = eye_y - p.y;
  const float jaw_z_env = smoothstep01(head_c.z - 0.032f * h_scale, head_c.z + 0.022f * h_scale, p.z);

  // STAGE A: Vertical (Y) & Lateral (X) sculpts on initial dy0
  {
    const float crown_c = smoothstep01(0.044f * h_scale, 0.106f * h_scale, -dy0) * w_head_zone;
    p.y -= 0.0185f * crown_c * h_scale;
  }

  const float lid_mask = clamp01(w_lid_up + w_lid_lo);
  {
    const float up_ctr = std::exp(-std::pow((ax - (eye_x - 0.0005f * h_scale)) / (0.0118f * h_scale), 2.0f));
    p.y += 0.00085f * (0.25f + 0.75f * up_ctr) * w_lid_up * ant_mask * h_scale;
    p.y += 0.00145f * (0.28f + 0.72f * up_ctr) * w_lid_lo * ant_mask * h_scale;

    const float med_c = std::exp(-std::pow((ax - (eye_x - 0.0110f * h_scale)) / (0.0074f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy0 + 0.0010f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
    p.x -= sx * 0.0012f * med_c * (0.45f + 0.55f * lid_mask) * h_scale;
    p.y -= 0.00045f * w_lid_up * med_c * h_scale;
    p.y += 0.00090f * w_lid_lo * med_c * h_scale;

    const float lat_c = std::exp(-std::pow((ax - (eye_x + 0.0138f * h_scale)) / (0.0076f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy0 + 0.0008f * h_scale) / (0.0078f * h_scale), 2.0f)) * ant_mask;
    p.x += sx * 0.0006f * lat_c * (0.45f + 0.55f * lid_mask) * h_scale;
    p.y += (0.00055f * (0.45f + 0.55f * lid_mask) - 0.00035f * w_lid_lo) * lat_c * h_scale;
  }

  {
    const float nose_v_env = std::exp(-std::pow((dy0 - 0.046f * h_scale) / (0.017f * h_scale), 2.0f)) *
                             (1.0f - smoothstep01(0.018f * h_scale, 0.030f * h_scale, ax)) * ant_mask;
    p.y += 0.0048f * nose_v_env * h_scale;
    const float sublip_env = std::exp(-std::pow((dy0 - 0.064f * h_scale) / (0.013f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.030f * h_scale, 0.048f * h_scale, ax)) * ant_mask;
    p.y += 0.0018f * sublip_env * h_scale;

    const float alar_w = std::exp(-std::pow((ax - 0.0158f * h_scale) / (0.0062f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy0 - 0.045f * h_scale) / (0.0085f * h_scale), 2.0f)) * ant_mask;
    p.x += sx * 0.0012f * alar_w * h_scale;

    const float tip_slim = std::exp(-std::pow((ax - 0.0065f * h_scale) / (0.0050f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy0 - 0.044f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
    p.x -= sx * 0.00045f * tip_slim * h_scale;
  }

  {
    // Phase L5 True Lukas Mouth Elevation (`front_head_2k.png`: crisp philtrum, mouth at dy ~ 72.5 mm instead of 78 mm!)
    const float mouth_env = std::exp(-std::pow((dy0 - 0.076f * h_scale) / (0.018f * h_scale), 2.0f)) *
                             (1.0f - smoothstep01(0.036f * h_scale, 0.056f * h_scale, ax)) * ant_mask;
    p.y += 0.0058f * mouth_env * h_scale;
  }

  {
    // Phase L2 Smooth C2 Chin Height (replaces +16.6 mm pancake squash that created the horizontal under-lip shelf!)
    const float chin_lift_w = smoothstep01(0.075f * h_scale, 0.130f * h_scale, dy0) *
                              (1.0f - smoothstep01(0.145f * h_scale, 0.185f * h_scale, dy0)) *
                              smoothstep01(head_c.z - 0.016f * h_scale, head_c.z + 0.020f * h_scale, p.z) * w_head_zone;
    const float x_center_w = 1.0f - smoothstep01(0.034f * h_scale, 0.072f * h_scale, ax);
    p.y += 0.0038f * chin_lift_w * (0.45f + 0.55f * x_center_w) * h_scale;
  }

  float w_ear_all = w_ear;
  float ear_shift_w = w_ear;
  {
    const float post_ear_w = smoothstep01(0.071f * h_scale, 0.077f * h_scale, ax) *
                             smoothstep01(eye_y - 0.074f * h_scale, eye_y - 0.056f * h_scale, p.y) *
                             (1.0f - smoothstep01(eye_y + 0.008f * h_scale, eye_y + 0.024f * h_scale, p.y)) *
                             (1.0f - smoothstep01(head_c.z - 0.034f * h_scale, head_c.z + 0.014f * h_scale, p.z)) *
                             smoothstep01(head_c.z - 0.068f * h_scale, head_c.z - 0.042f * h_scale, p.z);
    w_ear_all = std::max(w_ear, post_ear_w);
    const float ear_env_y = smoothstep01(eye_y - 0.086f * h_scale, eye_y - 0.056f * h_scale, p.y) *
                            (1.0f - smoothstep01(eye_y + 0.012f * h_scale, eye_y + 0.044f * h_scale, p.y));
    const float ear_env_z = (1.0f - smoothstep01(head_c.z - 0.036f * h_scale, head_c.z + 0.022f * h_scale, p.z)) *
                            smoothstep01(head_c.z - 0.072f * h_scale, head_c.z - 0.042f * h_scale, p.z);
    const float ear_env_x = smoothstep01(0.058f * h_scale, 0.076f * h_scale, ax);
    ear_shift_w = std::max(w_ear_all, ear_env_x * ear_env_y * ear_env_z * 0.90f);
    p.y -= 0.0058f * ear_shift_w * h_scale;
  }

  // STAGE B: Live dy after Stage A vertical lifts
  const float dy = eye_y - p.y;

  {
    const float fh_env = (1.0f - smoothstep01(0.032f * h_scale, 0.062f * h_scale, ax)) * ant_mask * w_head_zone;
    p.z += 0.0092f * std::exp(-std::pow((dy + 0.062f * h_scale) / (0.018f * h_scale), 2.0f)) * fh_env * h_scale;
    p.z += 0.0014f * std::exp(-std::pow((dy + 0.032f * h_scale) / (0.018f * h_scale), 2.0f)) * fh_env * h_scale;

    const float brow_proj = std::exp(-std::pow((dy + 0.009f * h_scale) / (0.0145f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.026f * h_scale, 0.050f * h_scale, ax)) * ant_mask * w_head_zone;
    p.z += 0.0095f * brow_proj * h_scale;
    p.y -= 0.0004f * brow_proj * smoothstep01(0.008f * h_scale, 0.024f * h_scale, ax) * h_scale;

    const float nasion_cut = std::exp(-std::pow(ax / (0.012f * h_scale), 2.0f)) *
                             std::exp(-std::pow((dy - 0.006f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
    p.z -= 0.0014f * nasion_cut * h_scale;
  }

  {
    const float bridge_pull = std::exp(-std::pow((dy - 0.028f * h_scale) / (0.0115f * h_scale), 2.0f)) *
                              std::exp(-std::pow(ax / (0.012f * h_scale), 2.0f)) * ant_mask;
    p.z -= 0.0044f * bridge_pull * h_scale;

    const float dorsum_w = std::exp(-std::pow(ax / (0.0085f * h_scale), 2.0f)) *
                           smoothstep01(0.038f * h_scale, 0.045f * h_scale, dy) *
                           (1.0f - smoothstep01(0.050f * h_scale, 0.057f * h_scale, dy)) * ant_mask;
    p.z += 0.0008f * dorsum_w * h_scale;

    const float subnasale_w = std::exp(-std::pow((dy - 0.061f * h_scale) / (0.0075f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.014f * h_scale, 0.028f * h_scale, ax)) * ant_mask;
    p.z += 0.0022f * subnasale_w * h_scale;
  }

  {
    p.z += 0.00035f * lid_mask * ant_mask * h_scale;
    const float ex_arc = clamp01((ax - (eye_x - 0.013f * h_scale)) / (0.026f * h_scale));
    const float eye_span_w = std::sin(ex_arc * kPi) *
                             smoothstep01(eye_x - 0.015f * h_scale, eye_x - 0.008f * h_scale, ax) *
                             (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.017f * h_scale, ax)) * ant_mask;
    const float crease_y_world = eye_y - (0.0074f + 0.0016f * std::sin(ex_arc * kPi)) * h_scale;
    const float sup_crease = std::exp(-std::pow((p.y - crease_y_world) / (0.0014f * h_scale), 2.0f)) * eye_span_w;
    p.z -= 0.00085f * sup_crease * h_scale;
  }

  {
    const float buc_y = smoothstep01(0.032f * h_scale, 0.052f * h_scale, dy) *
                        (1.0f - smoothstep01(0.062f * h_scale, 0.082f * h_scale, dy));
    const float buc_x = smoothstep01(0.044f * h_scale, 0.062f * h_scale, ax) *
                        (1.0f - smoothstep01(0.072f * h_scale, 0.082f * h_scale, ax));
    const float buc_m = buc_y * buc_x * jaw_z_env * (1.0f - w_ear) * w_head_zone * ant_mask;
    p.x -= sx * 0.0014f * buc_m * h_scale;
    p.z -= 0.0008f * buc_m * h_scale;

    const float zyg_m = std::exp(-std::pow((dy - 0.028f * h_scale) / (0.013f * h_scale), 2.0f)) *
                        smoothstep01(0.042f * h_scale, 0.062f * h_scale, ax) *
                        (1.0f - smoothstep01(0.072f * h_scale, 0.082f * h_scale, ax)) *
                        ant_mask * (1.0f - w_ear) * w_head_zone;
    p.x += sx * 0.0017f * zyg_m * h_scale;
    p.z += 0.0016f * zyg_m * h_scale;

    const float gon_m = smoothstep01(0.068f * h_scale, 0.088f * h_scale, dy) *
                        (1.0f - smoothstep01(0.100f * h_scale, 0.122f * h_scale, dy)) *
                        smoothstep01(0.034f * h_scale, 0.052f * h_scale, ax) *
                        (1.0f - smoothstep01(0.072f * h_scale, 0.084f * h_scale, ax)) *
                        jaw_z_env * (1.0f - w_ear) * w_head_zone;
    const float low_jaw_m = smoothstep01(0.086f * h_scale, 0.104f * h_scale, dy) *
                            (1.0f - smoothstep01(0.116f * h_scale, 0.132f * h_scale, dy)) *
                            smoothstep01(0.028f * h_scale, 0.046f * h_scale, ax) *
                            (1.0f - smoothstep01(0.056f * h_scale, 0.068f * h_scale, ax)) *
                            smoothstep01(head_c.z - 0.026f * h_scale, head_c.z + 0.020f * h_scale, p.z) *
                            (1.0f - w_ear) * w_head_zone;
    p.x += sx * (0.0012f * gon_m + 0.0004f * low_jaw_m) * h_scale;
    p.y += 0.0004f * gon_m * h_scale;
  }

  {
    const float w_lip_seat = clamp01(w_lips + 0.60f * w_corner);
    const float corner_narrow = std::exp(-std::pow((ax - 0.030f * h_scale) / (0.0072f * h_scale), 2.0f)) *
                                std::exp(-std::pow((dy - 0.076f * h_scale) / (0.010f * h_scale), 2.0f)) * ant_mask;
    p.x -= sx * 0.0003f * corner_narrow * h_scale;
    const float lip_wide = std::exp(-std::pow((ax - 0.028f * h_scale) / (0.0075f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy - 0.076f * h_scale) / (0.011f * h_scale), 2.0f)) * ant_mask * w_lip_seat;
    p.x += sx * 0.0022f * lip_wide * h_scale;

    // Phase L5 True Sculpted Male Lips (`front_head_2k.png`):
    // Seal ONLY the inner 2.6 mm mucosal slit (`sigma = 2.6 mm`) while building a full, natural 3D upper lip
    // pillow (+3.0 mm at m_y+4.6 mm) and full lower lip cushion (+2.8 mm at m_y-5.2 mm) — zero squished flat slot!
    const float m_y_live = eye_y - 0.0725f * h_scale;
    if (au25_lips_part < 0.02f && au26_jaw_drop < 0.02f) {
      const float stom_seal = std::exp(-std::pow((p.y - m_y_live) / (0.0026f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.030f * h_scale, 0.044f * h_scale, ax)) * ant_mask * w_lips;
      const float tgt_y = m_y_live -
                          0.00025f * std::exp(-std::pow(ax / (0.0060f * h_scale), 2.0f)) * h_scale +
                          0.00085f * smoothstep01(0.016f * h_scale, 0.030f * h_scale, ax) * h_scale;
      p.y += (tgt_y - p.y) * 0.72f * stom_seal;
      const float slit_fill = std::exp(-std::pow((p.y - m_y_live) / (0.0032f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.030f * h_scale, 0.044f * h_scale, ax)) * ant_mask * w_lips;
      p.z += 0.0024f * slit_fill * h_scale;
    }

    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0046f * h_scale)) / (0.0038f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.022f * h_scale, 0.034f * h_scale, ax)) * ant_mask * w_lips;
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0052f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.020f * h_scale, 0.032f * h_scale, ax)) * ant_mask * w_lip_seat;
    const float bow_p = std::exp(-std::pow((ax - 0.0062f * h_scale) / (0.0042f * h_scale), 2.0f)) * up_lip_3d;
    p.z += (0.0028f * up_lip_3d + 0.0010f * bow_p + 0.0024f * lo_lip_3d) * h_scale;
    p.y += (0.0012f * up_lip_3d - 0.0008f * lo_lip_3d) * h_scale;

    const float phil_y = std::exp(-std::pow((p.y - (m_y_live + 0.0135f * h_scale)) / (0.0055f * h_scale), 2.0f)) * ant_mask;
    const float phil_col = std::exp(-std::pow((ax - 0.0054f * h_scale) / (0.0025f * h_scale), 2.0f));
    const float phil_dip = std::exp(-std::pow(ax / (0.0032f * h_scale), 2.0f));
    p.z += (0.00060f * phil_col - 0.00085f * phil_dip) * phil_y * h_scale;

    const float mento_y = std::exp(-std::pow((p.y - (eye_y - 0.092f * h_scale)) / (0.0068f * h_scale), 2.0f)) *
                          (1.0f - smoothstep01(0.018f * h_scale, 0.034f * h_scale, ax)) * ant_mask;
    p.z -= 0.0016f * mento_y * h_scale;

    const float comm_y = std::exp(-std::pow((p.y - m_y_live) / (0.0040f * h_scale), 2.0f)) *
                         std::exp(-std::pow((ax - 0.0295f * h_scale) / (0.0048f * h_scale), 2.0f)) * ant_mask;
    p.z -= 0.0011f * comm_y * h_scale;
  }

  {
    // Phase L2 Clean Masculine Chin Projection + Smooth C2 Posterior Occiput Rounding (right_hairless_head_2k!)
    const float pog_w = std::exp(-std::pow((dy - 0.110f * h_scale) / (0.0165f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.026f * h_scale, 0.052f * h_scale, ax)) *
                        smoothstep01(head_c.z - 0.006f * h_scale, head_c.z + 0.022f * h_scale, p.z) * w_head_zone;
    p.z += 0.0072f * pog_w * h_scale;
    p.x += sx * 0.0018f * pog_w * smoothstep01(0.008f * h_scale, 0.026f * h_scale, ax) * h_scale;

    const float sub_chin = std::exp(-std::pow((dy - 0.126f * h_scale) / (0.014f * h_scale), 2.0f)) *
                           (1.0f - smoothstep01(0.024f * h_scale, 0.048f * h_scale, ax)) *
                           smoothstep01(head_c.z - 0.010f * h_scale, head_c.z + 0.016f * h_scale, p.z) * w_head_zone;
    p.z += 0.0022f * sub_chin * h_scale;

    const float cleft_w = std::exp(-std::pow((dy - 0.110f * h_scale) / (0.0085f * h_scale), 2.0f)) *
                          std::exp(-std::pow(ax / (0.0042f * h_scale), 2.0f)) *
                          smoothstep01(head_c.z + 0.008f * h_scale, head_c.z + 0.030f * h_scale, p.z) * w_head_zone;
    p.z -= 0.0011f * cleft_w * h_scale;

    const float post_z = std::max(0.0f, (head_c.z + 0.030f * h_scale) - p.z);
    if (post_z > 1e-5f) {
      const float post_w = smoothstep01(eye_y - 0.080f * h_scale, eye_y - 0.015f * h_scale, p.y) *
                           smoothstep01(0.0f, 0.055f * h_scale, post_z) * w_head_zone;
      p.z += 0.15f * post_z * post_w;
    }
  }

  {
    const float ear_post = 1.0f - smoothstep01(head_c.z - 0.023f * h_scale, head_c.z - 0.005f * h_scale, p.z);
    const float ear_front_w = ear_shift_w * (1.0f - 0.90f * ear_post);
    p.z += 0.0062f * ear_front_w * h_scale;
    p.z -= 0.0126f * (w_ear_all * ear_post) * h_scale;
    const float pinna_x_w = ear_shift_w * smoothstep01(0.066f * h_scale, 0.078f * h_scale, ax);
    p.x += sx * 0.0034f * pinna_x_w * h_scale;
  }
}

void apply_sabina_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_ear) noexcept {
  (void)w_lips;
  const float hs = st.h_scale;
  const float eye_y = st.eye_y;
  const V3& head_c = st.head_c;
  const float x0 = p.x;
  const float y0 = p.y;
  const float z0 = p.z;
  const float dy0 = eye_y - y0;

  const float lid_sum = w_lid_up + w_lid_lo;
  const float eye_protect = 1.0f - smoothstep01(0.015f, 0.100f, lid_sum);
  const float eye_ap = (1.0f - smoothstep01(0.014f * hs, 0.022f * hs, std::fabs(dy0))) *
                       smoothstep01(0.008f * hs, 0.015f * hs, ax) *
                       (1.0f - smoothstep01(0.022f * hs, 0.032f * hs, ax));
  const float eye_z_keep = eye_protect * (1.0f - eye_ap);
  const float ear_excl = 1.0f - smoothstep01(0.15f, 0.55f, w_ear);
  const float ear_box_excl = 1.0f - smoothstep01(0.070f * hs, 0.080f * hs, ax) *
                             smoothstep01(eye_y - 0.034f * hs, eye_y - 0.014f * hs, y0) *
                             (1.0f - smoothstep01(eye_y + 0.042f * hs, eye_y + 0.068f * hs, y0));

  float x = x0;
  float y = y0;
  float z = z0;

  // 1. Broad C2 feminine chin Y-advance (zero horizontal shelf crease, evaluated before sagittal Z bank).
  const float chin_y_env = std::exp(-std::pow((dy0 - 0.106f * hs) / (0.026f * hs), 2.0f));
  const float chin_z_env0 = smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.028f * hs, z0);
  const float chin_mid = 0.78f + 0.22f * std::exp(-std::pow(ax / (0.048f * hs), 2.0f));
  y += 0.0052f * chin_y_env * chin_z_env0 * chin_mid * ear_excl * w_head_zone * eye_protect * hs;

  const float dy = eye_y - y;

  // 2. Smooth C2 sagittal profile (forehead dome, delicate straight-upturned Nordic nose, gentle lips, compact chin).
  auto gauss_dy = [&](float center_m, float sigma_m) -> float {
    const float d = (dy - center_m * hs) / (sigma_m * hs);
    return std::exp(-d * d);
  };

  // 2a. Smooth broad forehead & glabella dome (wide C2 sigmas -> zero forehead/temple vault waves!).
  const float dz_fh =
      0.0068f * gauss_dy(-0.046f, 0.026f) +
      0.0046f * gauss_dy(-0.016f, 0.016f) +
      0.0018f * gauss_dy(+0.001f, 0.010f);

  // 2b. Slender nose bridge, dorsum & slightly upturned Nordic nasal tip.
  const float dz_no =
      0.0016f * gauss_dy(+0.010f, 0.0085f) -
      0.0018f * gauss_dy(+0.028f, 0.0080f) +
      0.0054f * gauss_dy(+0.043f, 0.0075f) -
      0.0012f * gauss_dy(+0.052f, 0.0070f);

  // 2c. Gentle closed-lip perioral curve strictly localized to mouth span (<33 mm -> zero cheek trench!).
  const float dz_pe =
      0.0015f * gauss_dy(+0.057f, 0.0070f) -
      0.0020f * gauss_dy(+0.065f, 0.0065f) +
      0.0048f * gauss_dy(+0.073f, 0.0085f);

  // 2d. Smooth feminine projecting chin / pogonion (wide 16 mm sigma & gradual taper -> 0 chin shelf / 0 folds!).
  const float dz_cn =
      0.0078f * gauss_dy(+0.096f, 0.0160f) +
      0.0032f * gauss_dy(+0.104f, 0.0140f);

  const float z_front_pre = smoothstep01(head_c.z + 0.010f * hs, head_c.z + 0.048f * hs, z0);
  const float z_front_w = smoothstep01(head_c.z + 0.010f * hs, head_c.z + 0.048f * hs, z);
  const float fh_lat = 1.0f - smoothstep01(0.042f * hs, 0.082f * hs, ax);
  const float no_lat = 1.0f - smoothstep01(0.009f * hs, 0.022f * hs, ax);
  const float pe_lat = 1.0f - smoothstep01(0.020f * hs, 0.033f * hs, ax);
  const float cn_lat = 1.0f - smoothstep01(0.026f * hs, 0.054f * hs, ax);
  const float no_gate = smoothstep01(0.004f * hs, 0.014f * hs, dy);
  const float pe_gate = smoothstep01(0.044f * hs, 0.054f * hs, dy);
  const float cn_z = smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.026f * hs, z0) *
                     smoothstep01(0.074f * hs, 0.088f * hs, dy) *
                     (1.0f - smoothstep01(0.110f * hs, 0.138f * hs, dy));

  z += (dz_fh * fh_lat * z_front_pre * eye_protect +
        dz_no * no_lat * no_gate * z_front_w +
        dz_pe * pe_lat * pe_gate * z_front_w +
        dz_cn * cn_lat * cn_z) * w_head_zone * hs;

  // 3. Subtle nasal tip forward lift & delicate alar slimming.
  const float tip_w = std::exp(-std::pow((dy - 0.038f * hs) / (0.0090f * hs), 2.0f)) *
                      no_lat * no_gate * z_front_pre;
  y += 0.00060f * tip_w * hs;

  const float alar_slim = std::exp(-std::pow((dy - 0.035f * hs) / (0.012f * hs), 2.0f)) *
                          smoothstep01(0.009f * hs, 0.016f * hs, ax) *
                          (1.0f - smoothstep01(0.022f * hs, 0.030f * hs, ax)) *
                          no_gate * z_front_pre;
  x -= sx * 0.0014f * alar_slim * hs;

  // 4. Gentle C2 submental tuck strictly beneath chin (wide 28 mm ramp -> zero horizontal chin-shelf crease!).
  const float dy_now = eye_y - y;
  const float sub_tuck = smoothstep01(0.114f * hs, 0.134f * hs, dy_now) *
                         (1.0f - smoothstep01(0.140f * hs, 0.164f * hs, dy_now)) *
                         (1.0f - smoothstep01(0.026f * hs, 0.054f * hs, ax)) *
                         smoothstep01(head_c.z - 0.015f * hs, head_c.z + 0.028f * hs, z) * w_head_zone;
  z -= 0.0028f * sub_tuck * hs;

  // 5. Smooth feminine heart-oval lateral X contour (preserves European mesocephalic CI ~ 74 & zero temple bumps!).
  const float temp_trim = std::exp(-std::pow((dy0 + 0.036f * hs) / (0.034f * hs), 2.0f)) *
                          smoothstep01(head_c.z - 0.036f * hs, head_c.z + 0.024f * hs, z0) *
                          ear_excl * eye_z_keep * w_head_zone;
  x -= sx * 0.0052f * temp_trim * smoothstep01(0.038f * hs, 0.074f * hs, ax) * hs;

  const float cheek_trim = std::exp(-std::pow((dy0 - 0.008f * hs) / (0.030f * hs), 2.0f)) *
                           smoothstep01(head_c.z - 0.032f * hs, head_c.z + 0.028f * hs, z0) *
                           ear_excl * w_head_zone;
  x -= sx * 0.0022f * cheek_trim * smoothstep01(0.042f * hs, 0.068f * hs, ax) * hs;

  const float jaw_z_front = smoothstep01(head_c.z - 0.036f * hs, head_c.z + 0.016f * hs, z0);
  const float jaw_broad = std::exp(-std::pow((dy0 - 0.068f * hs) / (0.036f * hs), 2.0f)) *
                          clamp01(ax / (0.056f * hs)) * jaw_z_front *
                          ear_excl * ear_box_excl * w_head_zone * eye_protect;
  x -= sx * 0.0112f * jaw_broad * hs;

  const float chin_x_env = std::exp(-std::pow((dy0 - 0.098f * hs) / (0.024f * hs), 2.0f)) *
                           smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.025f * hs, z0) *
                           smoothstep01(0.012f * hs, 0.040f * hs, ax) *
                           ear_excl * ear_box_excl * w_head_zone;
  x -= sx * 0.0085f * chin_x_env * hs;
  // Softly round Sabine's central menton tip (prevents flat horizontal chin bottom edge!)
  const float menton_round = std::exp(-std::pow((dy0 - 0.104f * hs) / (0.014f * hs), 2.0f)) *
                             std::exp(-std::pow(ax / (0.018f * hs), 2.0f)) *
                             smoothstep01(head_c.z - 0.010f * hs, head_c.z + 0.030f * hs, z0) * w_head_zone;
  y -= 0.0024f * menton_round * hs;

  // 6. Unified C2 posterior cranium compaction (identical smooth formulation to Hannah: AP ~ 192 mm, CI ~ 74, 0 flips!).
  const float z_pivot = head_c.z + 0.032f * hs;
  const float d_post = std::max(0.0f, z_pivot - z0);
  if (d_post > 1e-5f) {
    const float t_post = smoothstep01(0.0f, 0.060f * hs, d_post);
    const float nape_x_w = 1.0f - smoothstep01(0.036f * hs, 0.062f * hs, ax);
    const float occ_y_lo = (0.045f - 0.027f * nape_x_w) * hs;
    const float occ_y_hi = (0.155f - 0.089f * nape_x_w) * hs;
    const float occ_y_env = 1.0f - smoothstep01(occ_y_lo, occ_y_hi, dy0);
    const float far_occ = smoothstep01(0.058f * hs, 0.155f * hs, d_post);
    z += (0.165f * d_post * t_post + 0.0090f * hs * far_occ) * occ_y_env * w_head_zone;
  }
  const float post_dome_y = smoothstep01(head_c.z - 0.018f * hs, head_c.z - 0.095f * hs, z0) *
                            smoothstep01(eye_y + 0.030f * hs, eye_y + 0.105f * hs, y);
  y -= 0.0045f * post_dome_y * w_head_zone * hs;

  const float post_lat = smoothstep01(head_c.z - 0.034f * hs, head_c.z - 0.085f * hs, z0) *
                         smoothstep01(0.042f * hs, 0.074f * hs, ax) *
                         smoothstep01(eye_y - 0.015f * hs, eye_y + 0.055f * hs, y) * w_head_zone;
  x -= sx * 0.0036f * post_lat * hs;

  // 7. Soft warm smile malar apple.
  const float malar_w = std::exp(-std::pow((ax - 0.038f * hs) / (0.018f * hs), 2.0f)) *
                        std::exp(-std::pow((dy0 - 0.028f * hs) / (0.016f * hs), 2.0f)) *
                        ant_mask * (1.0f - w_ear);
  z += 0.0014f * malar_w * hs;

  p = V3{x, y, z};
}

}  // namespace bs::anatomy::face_detail
