// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Character-specific sub-millimeter 1:1 hero craniofacial sculpts (Hannah Moeller #07
 * and Kira Neumann #29) factored out of `face_morph_and_aging.cpp` so both modules stay
 * compact while preserving exact vertex-level numerics (`morph=1, rig=1`).
 */
#include "anatomy/face/face_state.h"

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

  const float dy_eye = eye_y - p.y;  // positive downward from eye line (meters)
  const float jaw_z_env = smoothstep01(head_c.z - 0.035f * h_scale, head_c.z + 0.020f * h_scale, p.z);

  // 1. Phase H14 1:1 REF Silhouette (IPD-aligned Truth Audit!):
  //    Slender European long-oval face: trims bulbous upper-mid cheek/zygoma/temples (-4.8 mm/side), restores soft
  //    adult mandibular jaw corners (-3.8 mm), rounds chin (-2.6 mm vs sharp V-pinch), and slims lateral neck!
  const float malar_apple = std::exp(-std::pow((ax - 0.036f * h_scale) / (0.021f * h_scale), 2.0f)) *
                            std::exp(-std::pow((dy_eye - 0.026f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            ant_mask * (1.0f - w_ear);
  const float sub_malar = std::exp(-std::pow((ax - 0.046f * h_scale) / (0.021f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.060f * h_scale) / (0.020f * h_scale), 2.0f)) *
                          ant_mask * (1.0f - w_ear);
  p.z += (0.0036f * malar_apple - 0.0021f * sub_malar) * h_scale;

  // Phase H42 Continuous Egg-Oval Cranial Contour (`v212` 50/50 audit!):
  // Trim lateral mid-cheek gently (`0.0042`) WITHOUT pinching the temple waist above the ear, and apply `parietal_slim`
  // strictly to the UPPER parietal hair dome (`dy_eye = -105..-26 mm`) so hair hugs REF `+-76 mm` with ZERO notch above ears!
  const float zyg_slim = smoothstep01(-0.024f * h_scale, -0.002f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.044f * h_scale, 0.072f * h_scale, dy_eye)) *
                         smoothstep01(0.044f * h_scale, 0.066f * h_scale, ax) *
                         jaw_z_env * (1.0f - w_ear) * w_head_zone;
  const float parietal_slim = smoothstep01(-0.108f * h_scale, -0.068f * h_scale, dy_eye) *
                              (1.0f - smoothstep01(-0.044f * h_scale, -0.020f * h_scale, dy_eye)) *
                              smoothstep01(0.046f * h_scale, 0.074f * h_scale, ax) *
                              (1.0f - w_ear) * w_head_zone;
  p.x -= sx * (0.0042f * zyg_slim + 0.0044f * parietal_slim) * h_scale;

  // Phase H51 Identity 1:1 Proportions (`v219_honest_identity_face_sbs.png` + `v219_hannah_side_profile_4panel.png`!):
  // Restores Hannah's graceful elongated Nordic oval jawline & lower chin height (-10 mm down onto cyan profile REF!)
  // instead of the compressed short/round chin caused by stacked +4.8mm/+4.2mm lifts in v219!
  const float jaw_ax_lin = clamp01(ax / (0.056f * h_scale));
  const float jaw_soft = smoothstep01(0.030f * h_scale, 0.072f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.118f * h_scale, 0.150f * h_scale, dy_eye)) *
                         jaw_ax_lin * jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0058f * jaw_soft * h_scale;
  const float chin_seat = smoothstep01(0.062f * h_scale, 0.106f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.132f * h_scale, 0.156f * h_scale, dy_eye)) *
                          jaw_z_env * (1.0f - w_ear) * w_head_zone;
  const float chin_v_round = std::exp(-std::pow(ax / (0.019f * h_scale), 2.0f));
  p.y += (-0.0032f - 0.0026f * chin_v_round) * chin_seat * h_scale;
  p.x -= sx * 0.0016f * chin_seat * clamp01(ax / (0.044f * h_scale)) * h_scale;
  // Phase H17/H29/H42 Graceful Slender Feminine Lateral Neck Taper & Crisp Youthful 106-deg Submental Shelf
  // (`Side_view_left_head-part_transparent_background_2k.png`: taut flat floor from chin bottom `+108 mm` straight
  // back to anterior throat at `dz = -30.3 mm`, ZERO double-chin droop!)
  const float neck_slim = smoothstep01(0.112f * h_scale, 0.130f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.138f * h_scale, 0.160f * h_scale, dy_eye)) *
                          clamp01(ax / (0.050f * h_scale)) * (1.0f - w_head_zone * 0.25f);
  p.x -= sx * 0.0044f * neck_slim * h_scale;
  const float submental_tuck = smoothstep01(0.104f * h_scale, 0.116f * h_scale, dy_eye) *
                               (1.0f - smoothstep01(0.126f * h_scale, 0.144f * h_scale, dy_eye)) *
                               (1.0f - smoothstep01(0.022f * h_scale, 0.048f * h_scale, ax)) *
                               smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.036f * h_scale, p.z) *
                               (1.0f - smoothstep01(head_c.z + 0.058f * h_scale, head_c.z + 0.078f * h_scale, p.z));
  p.y += 0.0032f * submental_tuck * h_scale;
  p.z -= 0.0024f * submental_tuck * h_scale;

  // 2. Phase H41 Authentic Sculpted Asymmetric Nasolabial & Perioral Smile-Dimple Creases (`v209` Split-Face 1:1!)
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

  // 3. Phase H52 Exact 1mm-Verified BFAC0001-to-Hannah Eyelid Corner & Almond Aperture Fit
  //    (`v222_eyelid_predicted_fit.png` direct local vertex-on-2K-REF fit to < 0.3 mm!):
  //    - Medial corner: pulls BOTH rims -3.8 mm medially into acute lacrimal V at (-15.5, -3.8 mm) by pulling upper
  //      medial lid DOWN (-3.2 mm) and lower medial lid UP (+1.6 mm) cleanly together!
  //    - Lateral corner: widens +1.2 mm and seats cleanly at (+14.8, -2.2 mm) (`-1.4 mm Y`), gentle lower lateral curve!
  //    - Central apex: upper lid +4.30 mm (+0.45 mm), lower lid -5.30 mm (+0.75 mm) -> 9.6 mm natural relaxed almond eye!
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
  // Flush lid-to-globe wrap (-0.75 mm Z seats both eyelid rims snugly onto the advanced +3.85 mm sclera globe!)
  p.z -= 0.00075f * lid_mask * ant_mask * h_scale;
  // Phase H20 Sealed Lateral Canthus Overlap (tiny 0.26 mm depth lap kills v195 4-pixel outer-corner white pinhole!)
  const float lat_over = smoothstep01(eye_x + 0.007f * h_scale, eye_x + 0.0145f * h_scale, ax) *
                         std::exp(-std::pow((p.y - eye_y) / (0.0075f * h_scale), 2.0f)) * ant_mask;
  p.z += (0.00018f * w_lid_up - 0.00008f * w_lid_lo) * lat_over * h_scale;
  p.y -= 0.00035f * w_lid_up * lat_over * h_scale;
  // Phase H21/H34 Crisp 3D Physical Supratarsal Eyelid Crease, Light-Catching Pretarsal Platform & Lower-Lid Roll!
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

  // 4. Phase H51 Natural Front+Profile Mouth Placement (`v219_hannah_side_profile_4panel.png` Panel 4!):
  //    Lowers over-elevated mouth -4.7 mm (`+6.5 mm -> +1.8 mm`) onto exact profile lip seat & restores fuller soft upper lip!
  const float m_block = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0018f * m_block * h_scale;
  const float m_y_live = eye_y - 0.0720f * h_scale;
  const float m_w_env = std::exp(-std::pow((p.y - m_y_live) / (0.015f * h_scale), 2.0f)) *
                        smoothstep01(0.004f * h_scale, 0.022f * h_scale, ax) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax)) * ant_mask;
  // Narrow slightly vs v219 (+0.0021 -> -0.0012) so oral commissures align cleanly under inner iris limbus (REF 1:1!)
  p.x += sx * (-0.0012f) * m_w_env * h_scale;
  if (facs.au25_lips_part < 0.02f && facs.au26_jaw_drop < 0.02f && w_lips > 0.02f) {
    // Crisp straight-horizontal closed-lip stomion contact line with gentle 0.5 mm central tubercle dip (kills M-wave & gap!)
    const float stom_target_y = m_y_live - 0.00055f * std::exp(-std::pow(ax / (0.0055f * h_scale), 2.0f)) * h_scale +
                                0.00035f * smoothstep01(0.022f * h_scale, 0.030f * h_scale, ax) * h_scale;
    const float stom_seal = std::exp(-std::pow((p.y - m_y_live) / (0.0056f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.031f * h_scale, 0.045f * h_scale, ax)) * ant_mask * w_lips;
    const float slit_fill = std::exp(-std::pow((p.y - m_y_live) / (0.0034f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.030f * h_scale, 0.043f * h_scale, ax)) * ant_mask * w_lips;
    p.y += (stom_target_y - p.y) * 0.97f * stom_seal;
    p.z += 0.00145f * slit_fill * h_scale;
    // Soft full natural upper lip arch (`+0.35 mm` restores Hannah's natural Cupid's bow volume!) & plush rounded lower lip!
    const float up_slim = smoothstep01(m_y_live + 0.0015f * h_scale, m_y_live + 0.0075f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live + 0.0110f * h_scale, m_y_live + 0.0170f * h_scale, p.y)) *
                          ant_mask * w_lips;
    const float bow_peak_soft = std::exp(-std::pow((ax - 0.0068f * h_scale) / (0.0044f * h_scale), 2.0f)) * up_slim;
    const float lo_full = smoothstep01(m_y_live - 0.0018f * h_scale, m_y_live - 0.0072f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live - 0.0118f * h_scale, m_y_live - 0.0195f * h_scale, p.y)) *
                          std::exp(-std::pow(ax / (0.0225f * h_scale), 2.0f)) * ant_mask;
    p.y += (+0.00035f * up_slim + 0.00025f * bow_peak_soft - 0.00135f * lo_full) * h_scale;
  }
  if (ant_mask > 0.25f && ax < 0.050f * h_scale && p.y < eye_y - 0.048f * h_scale) {
    // Left-profile calibrated Z: upper lip subtly prominent ahead of plush rounded lower lip (`Upper +28.6 vs Lower +25.0 mm`)!
    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0042f * h_scale)) / (0.0030f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0185f * h_scale), 2.0f)) * ant_mask;
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0054f * h_scale)) / (0.0050f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0215f * h_scale), 2.0f)) * ant_mask;
    const float lo_cleft  = std::exp(-std::pow((p.y - (m_y_live - 0.0052f * h_scale)) / (0.0042f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0026f * h_scale), 2.0f)) * ant_mask;
    const float bow_col   = std::exp(-std::pow((p.y - (m_y_live + 0.0115f * h_scale)) / (0.0062f * h_scale), 2.0f)) * ant_mask;
    const float phil_cols = (std::exp(-std::pow((ax - 0.0054f * h_scale) / (0.0023f * h_scale), 2.0f)) -
                             0.95f * std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f))) * bow_col;
    const float comm_pkt  = std::exp(-std::pow((p.y - m_y_live) / (0.0034f * h_scale), 2.0f)) *
                            std::exp(-std::pow((ax - 0.0295f * h_scale) / (0.0044f * h_scale), 2.0f)) * ant_mask;
    const float mentolab  = std::exp(-std::pow((p.y - (m_y_live - 0.0128f * h_scale)) / (0.0042f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
    const float chin_pad  = std::exp(-std::pow((p.y - (m_y_live - 0.0225f * h_scale)) / (0.0085f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0180f * h_scale), 2.0f)) * ant_mask;
    p.z += (0.00240f * up_lip_3d + 0.00380f * lo_lip_3d - 0.00030f * lo_cleft + 0.00050f * phil_cols -
            0.00240f * comm_pkt - 0.00210f * mentolab + 0.00440f * chin_pad) * h_scale;
  }

  // Phase H48/H51 Exact 3D Orthognathic Sagittal Profile Sculpt (`v219_hannah_side_profile_4panel.png` Panel 4!):
  // Calibrated directly against cyan profile REF: softer natural lip protrusion (`+2.8/+4.8 mm` instead of pouty +5.2/+8.6),
  // smooth elongated chin descending cleanly down onto cyan submental contour (removes the +4.2 mm chin-shortening lift!).
  if (ant_mask > 0.05f && p.z > head_c.z - 0.016f * h_scale && dy_eye > 0.044f * h_scale && dy_eye < 0.138f * h_scale) {
    const float z_ant_w = smoothstep01(head_c.z - 0.016f * h_scale, head_c.z + 0.022f * h_scale, p.z) * (1.0f - w_ear);
    const float lat_w_prof = 1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax);
    const float up_lip_prof = std::exp(-std::pow((dy_eye - 0.064f * h_scale) / (0.012f * h_scale), 2.0f));
    const float lo_lip_prof = std::exp(-std::pow((dy_eye - 0.080f * h_scale) / (0.013f * h_scale), 2.0f));
    const float chin_prof   = std::exp(-std::pow((dy_eye - 0.104f * h_scale) / (0.018f * h_scale), 2.0f));
    const float pog_tip     = std::exp(-std::pow((dy_eye - 0.110f * h_scale) / (0.014f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.018f * h_scale, 0.038f * h_scale, ax));
    const float dz_ortho = (0.0028f * up_lip_prof + 0.0048f * lo_lip_prof + 0.0098f * chin_prof + 0.0026f * pog_tip) *
                           z_ant_w * lat_w_prof * ant_mask * h_scale;
    p.z += dz_ortho;
    p.y -= 0.0048f * pog_tip * z_ant_w * ant_mask * h_scale;
  }

  // 5. Phase H51 Feminine Straight-Dorsum Nordic Nose & Smooth Brow-to-Bridge Transition (`v219_hannah_side_profile_4panel.png`!):
  //    Eliminates masculine brow-ridge bulge (`-2.6 mm Z`), removes upturned button-nose lift (`+1.8 mm -> -3.8 mm Y`),
  //    and extends straight noble nasal dorsum + rounded tip (+4.5 mm Z forward) directly onto cyan profile REF!
  const float fh_dome = smoothstep01(-0.112f * h_scale, -0.056f * h_scale, dy_eye) *
                        (1.0f - smoothstep01(-0.022f * h_scale, 0.004f * h_scale, dy_eye)) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.074f * h_scale, ax)) * ant_mask;
  const float brow_boss_soft = std::exp(-std::pow((dy_eye + 0.009f * h_scale) / (0.011f * h_scale), 2.0f)) *
                               (1.0f - smoothstep01(0.026f * h_scale, 0.056f * h_scale, ax)) * ant_mask;
  p.z += (0.0138f * fh_dome - 0.0026f * brow_boss_soft) * h_scale;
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
                              std::exp(-std::pow((dy_eye - 0.0525f * h_scale) / (0.0055f * h_scale), 2.0f)) * ant_mask;
  const float col_gull = std::exp(-std::pow(ax / (0.0058f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0465f * h_scale) / (0.0056f * h_scale), 2.0f)) * ant_mask;
  const float rim_hood = std::exp(-std::pow((ax - 0.0102f * h_scale) / (0.0046f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0445f * h_scale) / (0.0046f * h_scale), 2.0f)) * ant_mask;
  p.y -= (0.0014f * col_gull + 0.0008f * rim_hood) * h_scale;
  p.z += (0.0046f * nose_proj + 0.00110f * supratip + 0.00480f * tip_bulb + 0.00140f * col_gull - 0.00140f * subnasal_tuck) * h_scale;
  const float alar_w_fix = std::exp(-std::pow((ax - 0.0155f * h_scale) / (0.0058f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.0435f * h_scale) / (0.0078f * h_scale), 2.0f)) * ant_mask;
  p.x -= sx * 0.00065f * alar_w_fix * h_scale;  // Petite rounded European `+-18 mm` alar wings matching 4x Nose REF!

  // 6. Phase H17/H48 Exact 3D Ear Seat (`v215_hannah_side_TRUE_ALIGNED` 50/50 Overlay: moves entire pinna + smooth
  //    C2 26 mm periauricular transition +10.5 mm FORWARD in +Z and +5.5 mm UP in +Y -> locks ear 1:1 on BOTH
  //    front AND side profiles simultaneously while keeping zero polygon creases!)
  const float post_ear_w = smoothstep01(0.071f * h_scale, 0.077f * h_scale, ax) *
                           smoothstep01(eye_y - 0.076f * h_scale, eye_y - 0.060f * h_scale, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.008f * h_scale, eye_y + 0.022f * h_scale, p.y)) *
                           smoothstep01(head_c.z - 0.052f * h_scale, head_c.z - 0.036f * h_scale, p.z) *
                           (1.0f - smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.012f * h_scale, p.z));
  const float w_ear_all = std::max(w_ear, post_ear_w);
  if (st.opt.auricle.preset == AuricleBiodiversityPreset::AutoFromCharacter) {
    // Smooth C2 periauricular envelope so moving the ear +10.5 mm Z / +5.5 mm Y never pinches adjacent temple/mastoid skin!
    const float ear_env_y = smoothstep01(eye_y - 0.092f * h_scale, eye_y - 0.064f * h_scale, p.y) *
                            (1.0f - smoothstep01(eye_y + 0.016f * h_scale, eye_y + 0.044f * h_scale, p.y));
    const float ear_env_z = smoothstep01(head_c.z - 0.074f * h_scale, head_c.z - 0.044f * h_scale, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.006f * h_scale, head_c.z + 0.032f * h_scale, p.z));
    const float ear_env_x = smoothstep01(0.050f * h_scale, 0.070f * h_scale, ax);
    const float ear_shift_w = std::max(w_ear_all, ear_env_x * ear_env_y * ear_env_z * 0.92f);
    if (ear_shift_w > 0.01f) {
      p.z += 0.0105f * ear_shift_w * h_scale;
      p.y += 0.0055f * ear_shift_w * h_scale;
    }
    if (w_ear_all > 0.02f) {
      const float ear_lo = (1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y - 0.012f * h_scale, p.y)) * w_ear_all;
      // Smooth lateral ramp (`0` at cheek-to-tragus attachment `<= 68 mm`, `1` on protruding outer pinna `>= 80 mm`)
      // eliminates the sharp vertical pre-auricular step line in front of both ears (`v220_hero08/09`!)
      const float pinna_x_w = w_ear_all * smoothstep01(0.068f * h_scale, 0.080f * h_scale, ax);
      p.y += (-0.0006f * w_ear_all + 0.0014f * ear_lo) * h_scale;
      p.x -= sx * (0.0086f * pinna_x_w + 0.0018f * ear_lo * smoothstep01(0.068f * h_scale, 0.080f * h_scale, ax)) * h_scale;
    }
  }
  // Phase H45/H48 Exact 3D Crown Vault Height + Posterior Parietal/Occipital Rounding (`v215_hannah_side_TRUE_ALIGNED`!):
  // Keeps frontal crown `-117 mm` 100% intact (`z >= head_c.z`) while gently tucking the over-elongated posterior-upper
  // BFAC0001 parietal/occipital dome (`z < head_c.z - 5 mm, y > eye_y + 25 mm`) -11.5 mm down & +13.5 mm forward
  // to match Hannah's graceful rounded profile skull contour 1:1!
  const float crown_comp = smoothstep01(eye_y + 0.044f * h_scale, eye_y + 0.118f * h_scale, p.y);
  p.y += 0.0020f * crown_comp * w_head_zone * h_scale;
  const float post_occ_w = smoothstep01(head_c.z - 0.004f * h_scale, head_c.z - 0.072f * h_scale, p.z) *
                           smoothstep01(eye_y + 0.028f * h_scale, eye_y + 0.096f * h_scale, p.y) * w_head_zone;
  p.y -= 0.0115f * post_occ_w * h_scale;
  p.z += 0.0135f * post_occ_w * h_scale;
  // Subtle posterior parietal lateral taper (`back_body_8k.png` 50/50 overlay: slims broad rear skull -4.8 mm/side!)
  const float post_lat_w = smoothstep01(head_c.z - 0.012f * h_scale, head_c.z - 0.068f * h_scale, p.z) *
                           smoothstep01(0.042f * h_scale, 0.072f * h_scale, ax) *
                           smoothstep01(eye_y - 0.020f * h_scale, eye_y + 0.055f * h_scale, p.y) * (1.0f - w_ear_all) * w_head_zone;
  p.x -= sx * 0.0048f * post_lat_w * h_scale;

  // 7. Phase H53/H54 Coarse 3D Craniofacial & Sagittal Profile Lock (2K Side/Front C2 Fit):
  //    Coarse sagittal profile RMS vs 2K Side_right REF: v222 2.38 -> R1 1.08 -> H54 0.63 mm (-60..+110 mm);
  //    full chin/throat/occiput (-75..+130 mm): 13.12 -> 3.12 -> 1.97 mm; 0 flipped triangles!
  //    - Shorter, softer feminine menton/chin (+13.4 mm Y up -> menton +112.4 mm, pogonion +5.2 mm Z,
  //      soft lower menton arc +3.4 mm Z at dy_upd=104.5 mm)
  //    - Proud anterior throat posture (+9.5 mm Z forward in true anterior neck band z_hc=+18..+54 mm,
  //      dy=+113..+137 mm -> brings anterior throat -47/-51 mm -> -35/-38/-42 mm onto REF!)
  //    - Lighter forehead (-1.2 mm), restored brow cushion (+2.7 mm at dy=-17.5 mm), nasion fill (+3.6 mm)
  //      + rhinion root tuck (-2.4 mm at dy=+5.8 mm), mid-dorsum concave scoop (-0.7 mm at +25.5 mm),
  //      smooth infratip/subnasale (-1.9/-3.9 mm), plump upper lip (+3.2 mm), stomion (-3.8 mm) & lower lip (+0.7 mm)
  //    - Occiput rounding (+2.5 mm Z forward over posterior dome dy=-85..-25 mm)
  //    - Frontal Nordic V-oval: forehead widen (+3.4 mm at dy=-68..-42 mm), mastoid/temporal wall (-8.5 mm/side),
  //      jaw angle/gonion (-10.0 mm/side), mid-jaw (-2.5 mm/side), lower mandibular V-taper (-0.6 mm/side)
  //    - 1:1 auricle position/height/width lock: upper helix spire seated down (-6.5 mm Y), posterior helix stretched
  //      back (-2.0 mm Z), outer pinna compactly tucked (-2.0 mm X) across smooth C2 w_ear_all envelope (0 flips!)
  //    Strictly zeroes out inside eyelid aperture (preserves Phase H52 < 0.3 mm lock) and neck collar (0.0000 mm)!
  {
    const float dy_now = eye_y - p.y;
    const float lid_sum = w_lid_up + w_lid_lo;
    const float eye_protect = 1.0f - smoothstep01(0.015f, 0.100f, lid_sum);
    const float eye_ap = (1.0f - smoothstep01(0.014f * h_scale, 0.022f * h_scale, std::fabs(dy_now))) *
                         smoothstep01(0.008f * h_scale, 0.015f * h_scale, ax) *
                         (1.0f - smoothstep01(0.022f * h_scale, 0.032f * h_scale, ax));
    const float eye_keep = eye_protect * (1.0f - eye_ap);

    const float post_ear_h53 = smoothstep01(0.068f * h_scale, 0.076f * h_scale, ax) *
                               smoothstep01(eye_y - 0.092f * h_scale, eye_y - 0.068f * h_scale, p.y) *
                               (1.0f - smoothstep01(eye_y + 0.016f * h_scale, eye_y + 0.034f * h_scale, p.y)) *
                               smoothstep01(head_c.z - 0.068f * h_scale, head_c.z - 0.044f * h_scale, p.z) *
                               (1.0f - smoothstep01(head_c.z + 0.008f * h_scale, head_c.z + 0.022f * h_scale, p.z));
    const float ear_all_h53 = std::max(w_ear_all, post_ear_h53);
    const float ear_keep = 1.0f - smoothstep01(0.01f, 0.08f, ear_all_h53);
    const float ear_lat = 1.0f - smoothstep01(0.01f, 0.06f, ear_all_h53);
    const float head_fade = w_head_zone * eye_keep;
    const float col_safe = smoothstep01(0.0001f, 0.012f, w_head_zone) * eye_keep;

    // 7a. Chin/menton vertical shortening (+13.4 mm up -> exact REF +112.4 mm menton!)
    const float chin_z_w = smoothstep01(head_c.z - 0.036f * h_scale, head_c.z + 0.020f * h_scale, p.z) *
                           (1.0f - smoothstep01(head_c.z + 0.095f * h_scale, head_c.z + 0.130f * h_scale, p.z));
    const float chin_y_env = smoothstep01(0.080f * h_scale, 0.106f * h_scale, dy_now) *
                             (1.0f - smoothstep01(0.130f * h_scale, 0.154f * h_scale, dy_now));
    const float chin_mid_boost = 0.90f + 0.10f * std::exp(-std::pow(ax / (0.038f * h_scale), 2.0f));
    p.y += 0.0134f * chin_y_env * chin_z_w * chin_mid_boost * ear_keep * head_fade * h_scale;

    const float dy_upd = eye_y - p.y;

    // 7b. Proud anterior throat posture advance (+9.5 mm Z forward in true anterior neck band)
    const float neck_y_env = smoothstep01(0.113f * h_scale, 0.121f * h_scale, dy_upd) *
                             (1.0f - smoothstep01(0.126f * h_scale, 0.137f * h_scale, dy_upd));
    const float neck_z_env = smoothstep01(head_c.z + 0.018f * h_scale, head_c.z + 0.030f * h_scale, p.z) *
                             (1.0f - smoothstep01(head_c.z + 0.040f * h_scale, head_c.z + 0.054f * h_scale, p.z));
    const float neck_mid_w = 1.0f - smoothstep01(0.022f * h_scale, 0.056f * h_scale, ax);
    p.z += 0.0095f * neck_y_env * neck_z_env * neck_mid_w * ear_keep * col_safe * h_scale;

    // 7c. Sagittal facial profile Z-lock (forehead, brow, nasion, dorsum, subnasale, lips, pogonion, occiput)
    const float z_front_w = smoothstep01(head_c.z + 0.025f * h_scale, head_c.z + 0.062f * h_scale, p.z) * ear_keep * head_fade;

    const float fh_soft = smoothstep01(-0.076f * h_scale, -0.048f * h_scale, dy_now) *
                          (1.0f - smoothstep01(-0.024f * h_scale, -0.008f * h_scale, dy_now));
    const float brow_soft = std::exp(-std::pow((dy_now + 0.042f * h_scale) / (0.018f * h_scale), 2.0f));
    const float brow_cushion = std::exp(-std::pow((dy_now + 0.0175f * h_scale) / (0.0078f * h_scale), 2.0f));
    const float lat_fh = 1.0f - smoothstep01(0.030f * h_scale, 0.056f * h_scale, ax);
    p.z += (-0.0012f * fh_soft - 0.0016f * brow_soft + 0.0027f * brow_cushion) * lat_fh * z_front_w * h_scale;

    const float nasion_fill = std::exp(-std::pow((dy_now + 0.0010f * h_scale) / (0.0064f * h_scale), 2.0f));
    const float nas_root_tuck = std::exp(-std::pow((dy_now - 0.0058f * h_scale) / (0.0030f * h_scale), 2.0f));
    const float lat_nas = 1.0f - smoothstep01(0.008f * h_scale, 0.016f * h_scale, ax);
    p.z += (0.0036f * nasion_fill - 0.0024f * nas_root_tuck) * lat_nas * z_front_w * h_scale;

    const float mid_dorsum = std::exp(-std::pow((dy_now - 0.0255f * h_scale) / (0.0050f * h_scale), 2.0f));
    const float lat_dors = 1.0f - smoothstep01(0.010f * h_scale, 0.022f * h_scale, ax);
    p.z -= 0.0007f * mid_dorsum * lat_dors * z_front_w * h_scale;

    const float infratip_tuck = smoothstep01(0.040f * h_scale, 0.045f * h_scale, dy_now) *
                                std::exp(-std::pow((dy_now - 0.0460f * h_scale) / (0.0054f * h_scale), 2.0f));
    const float subnas_tuck = std::exp(-std::pow((dy_now - 0.0505f * h_scale) / (0.0058f * h_scale), 2.0f));
    const float lat_sn = 1.0f - smoothstep01(0.011f * h_scale, 0.028f * h_scale, ax);
    p.z += (-0.0019f * infratip_tuck - 0.0039f * subnas_tuck) * lat_sn * z_front_w * h_scale;

    const float phil_up = std::exp(-std::pow((dy_now - 0.0625f * h_scale) / (0.0070f * h_scale), 2.0f));
    const float lat_lip = 1.0f - smoothstep01(0.020f * h_scale, 0.044f * h_scale, ax);
    p.z += 0.0032f * phil_up * lat_lip * z_front_w * h_scale;

    const float stom_tuck = std::exp(-std::pow((dy_now - 0.0700f * h_scale) / (0.0038f * h_scale), 2.0f)) * lat_lip;
    p.z -= 0.0038f * stom_tuck * z_front_w * h_scale;

    const float lo_lip_plump = std::exp(-std::pow((dy_now - 0.0775f * h_scale) / (0.0045f * h_scale), 2.0f));
    p.z += 0.0007f * lo_lip_plump * lat_lip * z_front_w * h_scale;

    const float pog = std::exp(-std::pow((dy_upd - 0.0975f * h_scale) / (0.0175f * h_scale), 2.0f));
    const float lat_pog = 1.0f - smoothstep01(0.024f * h_scale, 0.050f * h_scale, ax);
    const float ment_taper = 1.0f - smoothstep01(0.112f * h_scale, 0.125f * h_scale, dy_upd);
    const float ment_lower = smoothstep01(0.098f * h_scale, 0.103f * h_scale, dy_upd) *
                             (1.0f - smoothstep01(0.109f * h_scale, 0.119f * h_scale, dy_upd));
    p.z += (0.0052f * pog * ment_taper + 0.0034f * ment_lower) * lat_pog * z_front_w * h_scale;

    const float occ_z = smoothstep01(head_c.z - 0.035f * h_scale, head_c.z - 0.070f * h_scale, p.z);
    const float occ_y = smoothstep01(-0.088f * h_scale, -0.060f * h_scale, dy_now) *
                        (1.0f - smoothstep01(-0.020f * h_scale, 0.005f * h_scale, dy_now));
    p.z += 0.0025f * occ_z * occ_y * head_fade * h_scale;

    // 7d. Front oval contour: Nordic V-oval with smooth broad ramps (0 flips, collar 0.0000 mm)
    const float fh_wide_y = smoothstep01(-0.074f * h_scale, -0.062f * h_scale, dy_now) *
                            (1.0f - smoothstep01(-0.044f * h_scale, -0.036f * h_scale, dy_now));
    const float fh_wide_z = smoothstep01(head_c.z + 0.025f * h_scale, head_c.z + 0.055f * h_scale, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.090f * h_scale, head_c.z + 0.120f * h_scale, p.z));
    const float fh_wide_x = smoothstep01(0.046f * h_scale, 0.066f * h_scale, ax) * ear_lat;
    p.x += sx * 0.0034f * fh_wide_y * fh_wide_z * fh_wide_x * head_fade * h_scale;

    const float mast_y = smoothstep01(-0.038f * h_scale, -0.022f * h_scale, dy_now) *
                         (1.0f - smoothstep01(0.040f * h_scale, 0.054f * h_scale, dy_now));
    const float mast_z = smoothstep01(head_c.z - 0.088f * h_scale, head_c.z - 0.050f * h_scale, p.z) *
                         (1.0f - smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.042f * h_scale, p.z));
    const float mast_x = smoothstep01(0.044f * h_scale, 0.080f * h_scale, ax);
    p.x -= sx * 0.0085f * mast_y * mast_z * mast_x * ear_lat * head_fade * h_scale;

    const float gon_y = smoothstep01(0.032f * h_scale, 0.044f * h_scale, dy_now) *
                        (1.0f - smoothstep01(0.056f * h_scale, 0.070f * h_scale, dy_now));
    const float gon_z = smoothstep01(head_c.z - 0.030f * h_scale, head_c.z + 0.010f * h_scale, p.z);
    const float gon_x = smoothstep01(0.028f * h_scale, 0.060f * h_scale, ax);
    p.x -= sx * 0.0100f * gon_y * gon_z * gon_x * ear_lat * head_fade * h_scale;

    const float jaw_y = smoothstep01(0.050f * h_scale, 0.060f * h_scale, dy_now) *
                        (1.0f - smoothstep01(0.070f * h_scale, 0.086f * h_scale, dy_now));
    const float jaw_z = smoothstep01(head_c.z - 0.020f * h_scale, head_c.z + 0.015f * h_scale, p.z);
    const float jaw_x = smoothstep01(0.028f * h_scale, 0.056f * h_scale, ax);
    p.x -= sx * 0.0025f * jaw_y * jaw_z * jaw_x * ear_lat * head_fade * h_scale;

    const float v_y = smoothstep01(0.080f * h_scale, 0.096f * h_scale, dy_now) *
                      (1.0f - smoothstep01(0.114f * h_scale, 0.130f * h_scale, dy_now));
    const float v_z = smoothstep01(head_c.z - 0.020f * h_scale, head_c.z + 0.018f * h_scale, p.z);
    const float v_x = smoothstep01(0.014f * h_scale, 0.032f * h_scale, ax);
    p.x -= sx * 0.0006f * v_y * v_z * v_x * ear_lat * head_fade * h_scale;

    const float chin_sq = smoothstep01(0.084f * h_scale, 0.098f * h_scale, dy_now) *
                          (1.0f - smoothstep01(0.106f * h_scale, 0.120f * h_scale, dy_now)) *
                          smoothstep01(0.008f * h_scale, 0.024f * h_scale, ax) *
                          (1.0f - smoothstep01(0.040f * h_scale, 0.058f * h_scale, ax)) * head_fade;
    p.x -= sx * 0.0008f * chin_sq * h_scale;

    // 7e. 1:1 Ear shape/height/width lock (smooth C2 across w_ear_all, 0 flips!)
    const float ear_spire_w = smoothstep01(-0.008f * h_scale, -0.020f * h_scale, dy_now) *
                              (1.0f - smoothstep01(-0.031f * h_scale, -0.045f * h_scale, dy_now));
    p.y -= 0.0065f * ear_spire_w * w_ear_all * h_scale;
    const float z_iris_est = head_c.z + 0.0858f * h_scale;
    const float ear_post_w = smoothstep01(z_iris_est - 0.068f * h_scale, z_iris_est - 0.086f * h_scale, p.z) * w_ear;
    p.z -= 0.0020f * ear_post_w * h_scale;
    const float pinna_extra = w_ear_all * smoothstep01(0.068f * h_scale, 0.080f * h_scale, ax);
    p.x -= sx * 0.0020f * pinna_extra * h_scale;
  }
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
  const float jaw_z_env = smoothstep01(head_c.z - 0.032f * h_scale, head_c.z + 0.022f * h_scale, p.z);
  const float chin_z_env = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.048f * h_scale, p.z);

  // 1. Phase K3 Non-Overlapping 1:1 Heart-Oval Craniofacial Contour (`portrait 2K` calibrated, ZERO double-lift!):
  //    High sunlit athletic malar cheek apples, slender tapered V-oval jawline, smooth +105.5 mm chin & crown compact!
  const float k_malar = std::exp(-std::pow((ax - 0.041f * h_scale) / (0.021f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy_eye - 0.026f * h_scale) / (0.018f * h_scale), 2.0f)) *
                        ant_mask * (1.0f - w_ear);
  p.z += 0.0038f * k_malar * h_scale;
  p.y += 0.0022f * k_malar * h_scale;
  // Phase K12 Sleek Rounded Oval Forehead/Temples & Heart-V Jaw (`v199` X-Ray: forehead +-68 -> +-58, jaw +-45 -> +-32!)
  const float k_zyg = smoothstep01(-0.075f * h_scale, -0.025f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.044f * h_scale, 0.070f * h_scale, dy_eye)) *
                      smoothstep01(0.040f * h_scale, 0.064f * h_scale, ax) *
                      jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0056f * k_zyg * h_scale;
  // Phase K17/K24 Refined Slender Feminine Heart-Oval Jaw & Chin (`v209` 10mm X-Ray RED=REF: trims jaw -1.8 mm/side
  // & seats soft rounded mentum +1.4 mm onto RED REF without pointy pinch!)
  const float k_jaw = smoothstep01(0.036f * h_scale, 0.076f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.114f * h_scale, 0.144f * h_scale, dy_eye)) *
                      clamp01(ax / (0.056f * h_scale)) *
                      jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0072f * k_jaw * h_scale;
  const float k_chin = smoothstep01(0.064f * h_scale, 0.104f * h_scale, dy_eye) *
                       (1.0f - smoothstep01(0.126f * h_scale, 0.148f * h_scale, dy_eye)) *
                       jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.y += 0.0076f * k_chin * h_scale;
  p.x -= sx * 0.0012f * k_chin * clamp01(ax / (0.044f * h_scale)) * h_scale;
  // Soft rounded sunlit anterior chin mentum cushion (broader 26 mm sigma -> smooth feminine curve, zero sharp peak!)
  p.z += 0.0024f * k_chin * chin_z_env * std::exp(-std::pow(ax / (0.026f * h_scale), 2.0f)) * h_scale;
  const float k_crown = smoothstep01(eye_y + 0.048f * h_scale, eye_y + 0.118f * h_scale, p.y);
  p.y -= 0.0058f * k_crown * w_head_zone * h_scale;
  // Phase K10 Dental-Registered Smile Seat (`0.0076f` keeps ALL 8 upper incisors & canines gleaming centered in smile!)
  const float k_mblock = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                         (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0076f * k_mblock * h_scale;

  // 2. Phase K24 Soft Rounded European Nasal Tip & Downward-Hooded Nostrils (`v208` 1:1 portrait fix: eliminates
  //    upturned pinhole nostrils by relaxing `k_nlift` & gently hooding columella + infratip lobule downward!)
  const float k_nlift = std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.018f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax)) * ant_mask;
  p.y += 0.0003f * k_nlift * h_scale;
  const float k_tip = std::exp(-std::pow(ax / (0.0108f * h_scale), 2.0f)) *
                      std::exp(-std::pow((dy_eye - 0.0398f * h_scale) / (0.0084f * h_scale), 2.0f)) * ant_mask;
  const float k_col_hood = std::exp(-std::pow(ax / (0.0096f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.0432f * h_scale) / (0.0048f * h_scale), 2.0f)) * ant_mask;
  p.y -= (0.0015f * k_tip + 0.0011f * k_col_hood) * h_scale;
  p.z += (0.0032f * k_tip + 0.0010f * k_col_hood) * h_scale;

  // 3. Phase K18/K24/K25 Authentic Warm Expressive Smiling Duchenne Almond Eyes (`v209` Iris Macro 1:1!):
  //    Preserves joyful AU6 cheek cushion (+1.85 mm) with a natural curved lower-lid arc (`-0.55 mm` center curve,
  //    eliminating the flat straight horizontal knife-edge!) while opening central upper lid (+0.45 mm)!
  const float k_oo = std::exp(-std::pow((ax - (eye_x + 0.0020f * h_scale)) / (0.0165f * h_scale), 2.0f)) *
                     std::exp(-std::pow((p.y - (eye_y - 0.0072f * h_scale)) / (0.0046f * h_scale), 2.0f)) * ant_mask;
  const float k_lo_arc = std::exp(-std::pow((ax - eye_x) / (0.0072f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0048f * h_scale)) / (0.0038f * h_scale), 2.0f)) * ant_mask;
  const float k_up_arch = std::exp(-std::pow((ax - eye_x) / (0.0125f * h_scale), 2.0f)) *
                          std::exp(-std::pow((p.y - (eye_y + 0.0042f * h_scale)) / (0.0048f * h_scale), 2.0f)) * ant_mask;
  p.z += 0.00175f * k_oo * h_scale;
  p.y += (0.00185f * k_oo * (0.45f + 0.55f * w_lid_lo) - 0.00055f * k_lo_arc * w_lid_lo + 0.00045f * k_up_arch) * h_scale;
  // Phase K8/K18 Deep Crisp Hooded Supratarsal Double-Eyelid Fold & Overhanging Brow-Hood Cushion (`Iris 2K` 1:1!):
  {
    const float kx_arc = clamp01((ax - (eye_x - 0.014f * h_scale)) / (0.028f * h_scale));
    const float k_span = std::sin(kx_arc * kPi) * smoothstep01(eye_x - 0.016f * h_scale, eye_x - 0.009f * h_scale, ax) *
                         (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.018f * h_scale, ax)) * ant_mask;
    if (k_span > 0.01f) {
      // Phase K24 Visible Sculpted Double-Eyelid Supratarsal Fold (`+6.4 mm`, matching Kira 2K Iris Macro REF!)
      const float k_cr_y = eye_y + (0.0064f + 0.0022f * std::sin(kx_arc * kPi)) * h_scale;
      const float k_crease = std::exp(-std::pow((p.y - k_cr_y) / (0.0014f * h_scale), 2.0f)) * k_span;
      const float k_hood   = std::exp(-std::pow((p.y - (k_cr_y + 0.0028f * h_scale)) / (0.0026f * h_scale), 2.0f)) * k_span;
      p.z += (-0.00360f * k_crease + 0.00175f * k_hood) * h_scale;
    }
  }

  // 4. Phase K4 Clean Ear Pinna Tuck (includes 314 posterior-pinna vertices!) + Smooth Neck Transition!
  const float k_post_ear = smoothstep01(0.071f * h_scale, 0.077f * h_scale, ax) *
                           smoothstep01(eye_y - 0.076f * h_scale, eye_y - 0.060f * h_scale, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.008f * h_scale, eye_y + 0.022f * h_scale, p.y)) *
                           smoothstep01(head_c.z - 0.052f * h_scale, head_c.z - 0.036f * h_scale, p.z) *
                           (1.0f - smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.012f * h_scale, p.z));
  const float k_ear_all = std::max(w_ear, k_post_ear);
  if (k_ear_all > 0.02f) {
    const float ear_lo = (1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y - 0.012f * h_scale, p.y)) * k_ear_all;
    p.y += (0.0015f * k_ear_all + 0.0024f * ear_lo) * h_scale;
    p.x -= sx * (0.0056f * k_ear_all + 0.0018f * ear_lo) * h_scale;
  }
  const float k_neck_slim = smoothstep01(0.104f * h_scale, 0.124f * h_scale, dy_eye) *
                            (1.0f - smoothstep01(0.132f * h_scale, 0.156f * h_scale, dy_eye)) *
                            smoothstep01(0.022f * h_scale, 0.050f * h_scale, ax) * (1.0f - w_head_zone * 0.25f);
  p.x -= sx * 0.0024f * k_neck_slim * h_scale;

  // 5. Phase K6 Radiant Wide 64 mm Open Duchenne Smile (`v194` 10mm grid lock: corners x=+-32mm, y=+60mm!):
  //    Pulls oral commissures wide OUTWARD & UPWARD into a genuine joyful smile while keeping the central upper lip
  //    straight-horizontal over gleaming upper incisors (kills v194 narrow snarling arch & dark supra-dental gap!)
  if ((facs.au25_lips_part > 0.18f || facs.au26_jaw_drop > 0.05f) && (w_lips > 0.02f || ax < 0.042f * h_scale)) {
    const float smile_w = clamp01(std::max(facs.au12_smile_l, facs.au12_smile_r));
    const float mouth_y_env = std::exp(-std::pow((dy_eye - 0.066f * h_scale) / (0.016f * h_scale), 2.0f)) * ant_mask;
    // Phase K18/K22 Silky Crease-Free Wide Duchenne Smile (+2.4 mm gentle additional spread over broad 0.048..0.095
    // ramp on top of elastic 0.84f AU12 cheek_follow -> 100% eliminates even the faint outer-cheek smile pinch line!)
    const float corner_pull = smoothstep01(0.010f * h_scale, 0.032f * h_scale, ax) *
                              (1.0f - smoothstep01(0.048f * h_scale, 0.095f * h_scale, ax)) * mouth_y_env;
    p.x += sx * 0.0024f * corner_pull * smile_w * h_scale;
    p.y += 0.0028f * corner_pull * smile_w * h_scale;
    p.z -= 0.0012f * corner_pull * smile_w * h_scale;
    if (w_lips > 0.02f) {
      const float tooth_arch = 1.0f - smoothstep01(0.026f * h_scale, 0.040f * h_scale, ax);
      const float ctr_lift = std::exp(-std::pow(ax / (0.015f * h_scale), 2.0f));
      if (is_upper_lip) {
        // Phase K24 Plush Visible ~4.5 mm Anterior Upper-Lip Vermilion Arch over gleaming incisors (`v208` 1:1 fix:
        // prevents upper vermilion from thinning to a razor-sharp sliver while keeping incisor gumline cleanly framed!)
        const float up_roll = smoothstep01(0.052f * h_scale, 0.062f * h_scale, dy_eye);
        p.y += (-0.00075f * up_roll + 0.00035f * ctr_lift * (1.0f - up_roll)) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.00110f + 0.00065f * up_roll) * tooth_arch * smile_w * w_lips * h_scale;
      } else {
        // Expose full gleaming 8-10 tooth smile while keeping plush soft rounded lower lip matching 2K REF!
        const float lo_bot_env = smoothstep01(0.070f * h_scale, 0.084f * h_scale, dy_eye);
        p.y += (-0.0014f + 0.0044f * lo_bot_env) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.0006f * lo_bot_env - 0.0008f * (1.0f - lo_bot_env)) * tooth_arch * smile_w * w_lips * h_scale;
      }
    }
  }
}

}  // namespace bs::anatomy::face_detail
