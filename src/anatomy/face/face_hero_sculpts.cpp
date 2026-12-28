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
  const float chin_z_env = smoothstep01(head_c.z + 0.010f * h_scale, head_c.z + 0.048f * h_scale, p.z);

  // 1. Phase H14 1:1 REF Silhouette (IPD-aligned Truth Audit!):
  //    Slender European long-oval face: trims bulbous upper-mid cheek/zygoma/temples (-4.8 mm/side), restores soft
  //    adult mandibular jaw corners (-3.8 mm), rounds chin (-2.6 mm vs sharp V-pinch), and slims lateral neck!
  const float malar_apple = std::exp(-std::pow((ax - 0.036f * h_scale) / (0.021f * h_scale), 2.0f)) *
                            std::exp(-std::pow((dy_eye - 0.026f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            ant_mask * (1.0f - w_ear);
  const float sub_malar = std::exp(-std::pow((ax - 0.046f * h_scale) / (0.021f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.060f * h_scale) / (0.020f * h_scale), 2.0f)) *
                          ant_mask * (1.0f - w_ear);
  p.z += (0.0034f * malar_apple - 0.0012f * sub_malar) * h_scale;

  // Trim wide lateral temple/zygoma/mid-cheek contour (`dy = -32..+68 mm`) inward to match REF slender oval!
  const float zyg_slim = smoothstep01(-0.042f * h_scale, -0.015f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.044f * h_scale, 0.072f * h_scale, dy_eye)) *
                         smoothstep01(0.040f * h_scale, 0.062f * h_scale, ax) *
                         jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0056f * zyg_slim * h_scale;

  // Phase H20 Slender Tapered Mandibular Jawline & Rounded Oval Chin (`v194` 10mm grid: jaw +-65 -> +-62mm, chin +109 -> +106.5mm!)
  const float jaw_soft = smoothstep01(0.036f * h_scale, 0.076f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.114f * h_scale, 0.146f * h_scale, dy_eye)) *
                         smoothstep01(0.018f * h_scale, 0.048f * h_scale, ax) *
                         jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0092f * jaw_soft * h_scale;
  const float chin_seat = smoothstep01(0.084f * h_scale, 0.106f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.128f * h_scale, 0.150f * h_scale, dy_eye)) *
                          chin_z_env * w_head_zone;
  // Exact +106.5 mm calm slender rounded feminine oval chin (snaps smoothly onto RED REF chin arc!)
  const float chin_v_round = std::exp(-std::pow(ax / (0.022f * h_scale), 2.0f));
  const float chin_side_pad = std::exp(-std::pow((ax - 0.018f * h_scale) / (0.011f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_eye - 0.102f * h_scale) / (0.011f * h_scale), 2.0f)) * ant_mask;
  p.y += (0.0096f - 0.0008f * chin_v_round) * chin_seat * h_scale;
  p.x -= sx * 0.0044f * chin_seat * smoothstep01(0.012f * h_scale, 0.036f * h_scale, ax) * h_scale;
  p.x += sx * 0.0005f * chin_side_pad * h_scale;
  // Phase H23 Gentle Lower-Cheek Oval Softening (`v198` 10mm grid: trims subtle +-2.2 mm jowl fullness at y=+78..+105!)
  const float lo_cheek_oval = smoothstep01(0.072f * h_scale, 0.092f * h_scale, dy_eye) *
                              (1.0f - smoothstep01(0.106f * h_scale, 0.124f * h_scale, dy_eye)) *
                              smoothstep01(0.022f * h_scale, 0.048f * h_scale, ax) * jaw_z_env * w_head_zone;
  p.x -= sx * 0.0022f * lo_cheek_oval * h_scale;
  // Phase H17/H20 Graceful Slender Feminine Lateral Neck Taper (feathers smoothly to 0 before torso collar weld -> ZERO neck bulge!)
  const float neck_slim = smoothstep01(0.104f * h_scale, 0.124f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.132f * h_scale, 0.156f * h_scale, dy_eye)) *
                          smoothstep01(0.020f * h_scale, 0.048f * h_scale, ax) * (1.0f - w_head_zone * 0.22f);
  p.x -= sx * 0.0052f * neck_slim * h_scale;

  // 2. Natural Subtle Asymmetric Nasolabial Cheek Roll & Viewer-Right Smile-Dimple Arc (`hannah_8k_4zone_micro_inspect.png`!)
  const float nl_y_hi = (sx > 0.0f) ? 0.082f : 0.070f;
  const float nl_y_env = smoothstep01(0.042f * h_scale, 0.052f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(nl_y_hi * h_scale, (nl_y_hi + 0.012f) * h_scale, dy_eye)) * ant_mask;
  if (nl_y_env > 0.01f && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
    const float nl_t = clamp01((dy_eye - 0.044f * h_scale) / (0.036f * h_scale));
    const float nl_x_ref = (0.0195f + 0.0195f * std::pow(nl_t, 0.78f)) * h_scale;
    const float nl_asym = (sx > 0.0f) ? 1.32f : 0.85f;
    const float nl_groove = std::exp(-std::pow((ax - nl_x_ref) / (0.0034f * h_scale), 2.0f)) * nl_y_env * nl_asym;
    const float nl_pad = std::exp(-std::pow((ax - (nl_x_ref + 0.0068f * h_scale)) / (0.0082f * h_scale), 2.0f)) * nl_y_env;
    p.z += (-0.00112f * nl_groove + 0.00105f * nl_pad) * h_scale;
  }

  // 3. Phase H14 Expressive Wide Almond Eyes (+2.4 mm horizontal fissure width & crisp acute inner canthus V!)
  const float lid_mask = clamp01(w_lid_up + w_lid_lo);
  const float med_pull = std::exp(-std::pow((ax - (eye_x - 0.012f * h_scale)) / (0.0088f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - eye_y) / (0.012f * h_scale), 2.0f)) * ant_mask;
  const float lat_pull = std::exp(-std::pow((ax - (eye_x + 0.013f * h_scale)) / (0.0095f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - eye_y) / (0.012f * h_scale), 2.0f)) * ant_mask;
  p.x -= sx * 0.0044f * med_pull * (0.45f + 0.55f * lid_mask) * h_scale;
  p.y -= 0.00085f * med_pull * lid_mask * h_scale;  // Crisp gently downturned medial canthus lacrimal V!
  p.x += sx * 0.0026f * lat_pull * (0.45f + 0.55f * lid_mask) * h_scale;
  p.y += 0.00060f * lat_pull * lid_mask * h_scale;  // Subtle natural upward outer-canthus almond tilt!
  const float up_arch = std::exp(-std::pow((ax - (eye_x - 0.0005f * h_scale)) / (0.0110f * h_scale), 2.0f));
  // Phase H22 Calm Natural Upper-Lid Drape (lowers wide-eyed +1.7 mm lift -> -0.35 mm so upper lid kisses top 15% of iris!)
  p.y += (-0.00035f * up_arch * w_lid_up + 0.00145f * up_arch * w_lid_lo) * h_scale;
  // Phase H20 Sealed Lateral Canthus Overlap (tiny 0.26 mm depth lap kills v195 4-pixel outer-corner white pinhole!)
  const float lat_over = smoothstep01(eye_x + 0.007f * h_scale, eye_x + 0.0145f * h_scale, ax) *
                         std::exp(-std::pow((p.y - eye_y) / (0.0075f * h_scale), 2.0f)) * ant_mask;
  p.z += (0.00018f * w_lid_up - 0.00008f * w_lid_lo) * lat_over * h_scale;
  p.y -= 0.00035f * w_lid_up * lat_over * h_scale;
  // Phase H21 Real 3D Physical Supratarsal Eyelid Crease, Pretarsal Shelf & Lower-Lid Orbicularis Roll (`periocular_8k`!):
  {
    const float ex_arc = clamp01((ax - (eye_x - 0.014f * h_scale)) / (0.028f * h_scale));
    const float eye_span_w = std::sin(ex_arc * kPi) * smoothstep01(eye_x - 0.016f * h_scale, eye_x - 0.009f * h_scale, ax) *
                             (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.018f * h_scale, ax)) * ant_mask;
    if (eye_span_w > 0.01f) {
      const float crease_y = eye_y + (0.0064f + 0.0022f * std::sin(ex_arc * kPi)) * h_scale;
      const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.0017f * h_scale), 2.0f)) * eye_span_w;
      const float pretarsal  = std::exp(-std::pow((p.y - (crease_y - 0.0026f * h_scale)) / (0.0018f * h_scale), 2.0f)) * eye_span_w;
      const float brow_hood  = std::exp(-std::pow((p.y - (crease_y + 0.0032f * h_scale)) / (0.0028f * h_scale), 2.0f)) * eye_span_w;
      const float lo_orb_roll = std::exp(-std::pow((p.y - (eye_y - 0.0066f * h_scale)) / (0.0026f * h_scale), 2.0f)) * eye_span_w;
      const float tear_tr     = std::exp(-std::pow((p.y - (eye_y - 0.0124f * h_scale)) / (0.0034f * h_scale), 2.0f)) * eye_span_w *
                                (1.0f - smoothstep01(eye_x + 0.002f * h_scale, eye_x + 0.014f * h_scale, ax));
      p.z += (-0.00155f * sup_crease + 0.00085f * pretarsal + 0.00085f * brow_hood +
              0.00065f * lo_orb_roll - 0.00055f * tear_tr) * h_scale;
    }
  }

  // 4. Phase H14/H15 Exact Wide 55.5 mm Composed Horizontal Lips + +2.4 mm Philtrum Lift (`v191` audit:
  //    brings `nostrils->stomion` from 26.2 mm -> 23.8 mm vs REF 23.5 mm and `eye->stomion` -> 64.6 mm vs REF 64.2 mm!)
  const float m_block = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0077f * m_block * h_scale;
  const float m_y_live = eye_y - 0.0666f * h_scale;
  const float m_w_env = std::exp(-std::pow((p.y - m_y_live) / (0.014f * h_scale), 2.0f)) *
                        smoothstep01(0.004f * h_scale, 0.022f * h_scale, ax) *
                        (1.0f - smoothstep01(0.034f * h_scale, 0.054f * h_scale, ax)) * ant_mask;
  p.x -= sx * 0.0008f * m_w_env * h_scale;  // Phase H20 exact +-24.5 mm mouth corners (v194 10mm grid was +-27 mm!)
  if (facs.au25_lips_part < 0.02f && facs.au26_jaw_drop < 0.02f && w_lips > 0.02f) {
    // Phase H18 Seamless Closed-Lip Contact Seal (`nose_lips_ears_8k_vs_v193` Panel 2!):
    // Seals inner stomion slit tightly and brings deep recessed slit rim +0.75 mm forward into soft lip contact
    // (eliminates the razor-thin black horizontal shadow knife-crack across Hannah's closed lips!)
    const float stom_seal = std::exp(-std::pow((p.y - m_y_live) / (0.0045f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.024f * h_scale, 0.036f * h_scale, ax)) * ant_mask * w_lips;
    const float slit_fill = std::exp(-std::pow((p.y - m_y_live) / (0.0022f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.022f * h_scale, 0.033f * h_scale, ax)) * ant_mask * w_lips;
    p.y += (m_y_live - p.y) * 0.62f * stom_seal;
    p.z += 0.00075f * slit_fill * h_scale;
    // Phase H20 Exact 10mm-Grid Vermilion Balance: soft +1.4 mm upper Cupid's bow (`+59.5 mm`) & compact lower lip (`+72.5 mm`)!
    const float up_slim = smoothstep01(m_y_live + 0.0015f * h_scale, m_y_live + 0.0078f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live + 0.0110f * h_scale, m_y_live + 0.0170f * h_scale, p.y)) *
                          ant_mask * w_lips;
    const float lo_slim = smoothstep01(m_y_live - 0.0020f * h_scale, m_y_live - 0.0095f * h_scale, p.y) *
                          (1.0f - smoothstep01(m_y_live - 0.0120f * h_scale, m_y_live - 0.0185f * h_scale, p.y)) *
                          ant_mask * w_lips;
    p.y += (-0.00085f * up_slim + 0.00260f * lo_slim) * h_scale;
  }
  if (ant_mask > 0.25f && ax < 0.048f * h_scale && p.y < eye_y - 0.048f * h_scale) {
    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0036f * h_scale)) / (0.0030f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0044f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0195f * h_scale), 2.0f)) * ant_mask;
    const float lo_cleft  = std::exp(-std::pow((p.y - (m_y_live - 0.0046f * h_scale)) / (0.0038f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0024f * h_scale), 2.0f)) * ant_mask;
    const float bow_col   = std::exp(-std::pow((p.y - (m_y_live + 0.0118f * h_scale)) / (0.0062f * h_scale), 2.0f)) * ant_mask;
    const float phil_cols = (std::exp(-std::pow((ax - 0.0052f * h_scale) / (0.0023f * h_scale), 2.0f)) -
                             0.95f * std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f))) * bow_col;
    const float comm_pkt  = std::exp(-std::pow((p.y - m_y_live) / (0.0036f * h_scale), 2.0f)) *
                            std::exp(-std::pow((ax - 0.0305f * h_scale) / (0.0046f * h_scale), 2.0f)) * ant_mask;
    const float mentolab  = std::exp(-std::pow((p.y - (m_y_live - 0.0135f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0165f * h_scale), 2.0f)) * ant_mask;
    const float chin_pad  = std::exp(-std::pow((p.y - (m_y_live - 0.0235f * h_scale)) / (0.0085f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
    p.z += (0.00075f * up_lip_3d + 0.00340f * lo_lip_3d - 0.00034f * lo_cleft + 0.00110f * phil_cols -
            0.00235f * comm_pkt - 0.00175f * mentolab + 0.00180f * chin_pad) * h_scale;
  }

  // 5. Phase H17 Exact 10mm-Grid Nasal Base Height & Slender Alae (`v192` nostrils 2 mm too high & 2.5 mm too wide!)
  const float nose_lift_h = std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.018f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax)) * ant_mask;
  p.y += 0.0020f * nose_lift_h * h_scale;
  const float bridge_slim = std::exp(-std::pow((ax - 0.0082f * h_scale) / (0.0048f * h_scale), 2.0f)) *
                            smoothstep01(0.008f * h_scale, 0.018f * h_scale, dy_eye) *
                            (1.0f - smoothstep01(0.030f * h_scale, 0.040f * h_scale, dy_eye)) * ant_mask;
  p.x -= sx * 0.00135f * bridge_slim * h_scale;
  const float nose_proj = std::exp(-std::pow(ax / (0.0115f * h_scale), 2.0f)) *
                          smoothstep01(nose_tip.y - 0.010f * h_scale, eye_y + 0.002f * h_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.002f * h_scale, eye_y + 0.016f * h_scale, p.y)) * ant_mask;
  const float tip_bulb  = std::exp(-std::pow(ax / (0.0078f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.039f * h_scale) / (0.0068f * h_scale), 2.0f)) * ant_mask;
  // Phase H15 Crisp Subnasal Base Overhang (`dy_eye ~ 47 mm`): tucks columella-philtrum junction inward -1.7 mm
  // so the inferior nasal plane turns physically downward to catch real upper-left skylight shadow!
  const float subnasal_tuck = std::exp(-std::pow(ax / (0.0155f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_eye - 0.0470f * h_scale) / (0.0052f * h_scale), 2.0f)) * ant_mask;
  // Phase H18 Refined European Gull-Wing Nasal Columella & Soft Nostril-Rim Hood (`nose_lips_ears_8k_vs_v193` Panel 1!):
  // Gently drops central infratip/columella -1.8 mm below nostril rims & softens forward-facing nostril glare!
  const float col_gull = std::exp(-std::pow(ax / (0.0052f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0435f * h_scale) / (0.0052f * h_scale), 2.0f)) * ant_mask;
  const float rim_hood = std::exp(-std::pow((ax - 0.0095f * h_scale) / (0.0042f * h_scale), 2.0f)) *
                         std::exp(-std::pow((dy_eye - 0.0415f * h_scale) / (0.0042f * h_scale), 2.0f)) * ant_mask;
  p.y -= (0.0018f * col_gull + 0.0010f * rim_hood) * h_scale;
  p.z += (0.0032f * nose_proj + 0.00335f * tip_bulb + 0.00125f * col_gull - 0.00170f * subnasal_tuck) * h_scale;
  const float alar_w_fix = std::exp(-std::pow((ax - 0.0155f * h_scale) / (0.0055f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
  p.x -= sx * 0.00045f * alar_w_fix * h_scale;  // Phase H22 softer fuller rounded European alar lobules (`nose_lips_ears_8k` Col 1!)

  // 6. Phase H17 Exact 10mm-Grid Ear Pinna Tuck (`±77 mm -> REF ±72 mm`) & Lobe Seat (`+52 mm -> REF +46 mm`!)
  //    Include ALL 314 posterior-pinna BFAC0001 vertices (`|x|>71 mm, z=-45..+4 mm`) so rear ear wall moves WITH front ear!
  const float post_ear_w = smoothstep01(0.071f * h_scale, 0.077f * h_scale, ax) *
                           smoothstep01(eye_y - 0.076f * h_scale, eye_y - 0.060f * h_scale, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.008f * h_scale, eye_y + 0.022f * h_scale, p.y)) *
                           smoothstep01(head_c.z - 0.052f * h_scale, head_c.z - 0.036f * h_scale, p.z) *
                           (1.0f - smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.012f * h_scale, p.z));
  const float w_ear_all = std::max(w_ear, post_ear_w);
  if (w_ear_all > 0.02f) {
    const float ear_lo = (1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y - 0.012f * h_scale, p.y)) * w_ear_all;
    p.y += (0.0018f * w_ear_all + 0.0026f * ear_lo) * h_scale;
    p.x -= sx * (0.0068f * w_ear_all + 0.0018f * ear_lo) * h_scale;
  }
  // Phase H15 Exact 1:1 Crown Dome Height (`BFAC0001` scaled skull apex is 123.5 mm above eyes vs REF hair top 116.7 mm!):
  // Compacts upper cranial vault -7.6 mm so bare skull (~115.9 mm) + sleek crown hair (~1.4 mm) locks onto REF 116.7 mm!
  const float crown_comp = smoothstep01(eye_y + 0.046f * h_scale, eye_y + 0.118f * h_scale, p.y);
  p.y -= 0.0076f * crown_comp * w_head_zone * h_scale;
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
  const float k_zyg = smoothstep01(-0.038f * h_scale, -0.012f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.044f * h_scale, 0.070f * h_scale, dy_eye)) *
                      smoothstep01(0.044f * h_scale, 0.066f * h_scale, ax) *
                      jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0034f * k_zyg * h_scale;
  // Phase K11 Smooth C2 Proportional Heart-Oval Jaw & Tapered V-Chin (`v199` 10mm grid: trims -3.5 mm lateral jaw smoothly!)
  const float k_jaw = smoothstep01(0.036f * h_scale, 0.074f * h_scale, dy_eye) *
                      (1.0f - smoothstep01(0.114f * h_scale, 0.144f * h_scale, dy_eye)) *
                      clamp01(ax / (0.056f * h_scale)) *
                      jaw_z_env * (1.0f - w_ear) * w_head_zone;
  p.x -= sx * 0.0094f * k_jaw * h_scale;
  const float k_chin = smoothstep01(0.080f * h_scale, 0.104f * h_scale, dy_eye) *
                       (1.0f - smoothstep01(0.126f * h_scale, 0.148f * h_scale, dy_eye)) *
                       chin_z_env * w_head_zone;
  p.y += 0.0076f * k_chin * h_scale;
  p.x -= sx * 0.0034f * k_chin * clamp01(ax / (0.042f * h_scale)) * h_scale;
  p.z += 0.0018f * k_chin * std::exp(-std::pow(ax / (0.018f * h_scale), 2.0f)) * h_scale;
  const float k_crown = smoothstep01(eye_y + 0.048f * h_scale, eye_y + 0.118f * h_scale, p.y);
  p.y -= 0.0058f * k_crown * w_head_zone * h_scale;
  // Phase K10 Dental-Registered Smile Seat (`0.0076f` keeps ALL 8 upper incisors & canines gleaming centered in smile!)
  const float k_mblock = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                         (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0076f * k_mblock * h_scale;

  // 2. Perky refined nose bridge & gently upturned rounded button tip (+3.6 mm lift)
  const float k_nlift = std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.018f * h_scale), 2.0f)) *
                        (1.0f - smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax)) * ant_mask;
  p.y += 0.0036f * k_nlift * h_scale;
  const float k_tip = std::exp(-std::pow(ax / (0.0085f * h_scale), 2.0f)) *
                      std::exp(-std::pow((dy_eye - 0.038f * h_scale) / (0.0072f * h_scale), 2.0f)) * ant_mask;
  p.y += 0.0016f * k_tip * h_scale;
  p.z += 0.0022f * k_tip * h_scale;

  // 3. Expressive Duchenne smiling eyes (lifted lower-lid orbicularis cushion + warm relaxed almond upper-lid drape!)
  const float k_oo = std::exp(-std::pow((ax - eye_x) / (0.0165f * h_scale), 2.0f)) *
                     std::exp(-std::pow((p.y - (eye_y - 0.0075f * h_scale)) / (0.0044f * h_scale), 2.0f)) * ant_mask;
  const float k_up_squint = std::exp(-std::pow((ax - eye_x) / (0.0155f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (eye_y + 0.0055f * h_scale)) / (0.0055f * h_scale), 2.0f)) * ant_mask;
  p.z += 0.00145f * k_oo * h_scale;
  p.y += (0.00185f * k_oo * (0.45f + 0.55f * w_lid_lo) - 0.00050f * k_up_squint) * h_scale;
  // Phase K8 Real 3D Supratarsal Upper Eyelid Fold & Overhanging Brow-Hood Cushion (`Iris 2K` 1:1!):
  {
    const float kx_arc = clamp01((ax - (eye_x - 0.014f * h_scale)) / (0.028f * h_scale));
    const float k_span = std::sin(kx_arc * kPi) * smoothstep01(eye_x - 0.016f * h_scale, eye_x - 0.009f * h_scale, ax) *
                         (1.0f - smoothstep01(eye_x + 0.011f * h_scale, eye_x + 0.018f * h_scale, ax)) * ant_mask;
    if (k_span > 0.01f) {
      const float k_cr_y = eye_y + (0.0058f + 0.0020f * std::sin(kx_arc * kPi)) * h_scale;
      const float k_crease = std::exp(-std::pow((p.y - k_cr_y) / (0.0017f * h_scale), 2.0f)) * k_span;
      const float k_hood   = std::exp(-std::pow((p.y - (k_cr_y + 0.0030f * h_scale)) / (0.0026f * h_scale), 2.0f)) * k_span;
      p.z += (-0.00115f * k_crease + 0.00065f * k_hood) * h_scale;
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
    const float corner_pull = smoothstep01(0.010f * h_scale, 0.028f * h_scale, ax) *
                              (1.0f - smoothstep01(0.036f * h_scale, 0.052f * h_scale, ax)) * mouth_y_env;
    // Widen smiling corners +7.5 mm/side & lift corners +6.4 mm upward into joyful Duchenne arc!
    p.x += sx * 0.0075f * corner_pull * smile_w * h_scale;
    p.y += 0.0064f * corner_pull * smile_w * h_scale;
    p.z -= 0.0028f * corner_pull * smile_w * h_scale;
    if (w_lips > 0.02f) {
      const float tooth_arch = 1.0f - smoothstep01(0.022f * h_scale, 0.036f * h_scale, ax);
      if (is_upper_lip) {
        // Phase K11 Seat Upper Lip Cleanly Against Maxillary Tooth Necks (kills dark gap above lateral incisors!)
        p.y -= 0.0008f * tooth_arch * smile_w * w_lips * h_scale;
        p.z += 0.0006f * tooth_arch * smile_w * w_lips * h_scale;
      } else {
        // Phase K11 Open Full-Height Maxillary Smile Aperture (drops inner lower-lip rim -1.6 mm below central incisor tips!)
        const float lo_bot_env = smoothstep01(0.072f * h_scale, 0.085f * h_scale, dy_eye);
        p.y += (-0.0028f + 0.0044f * lo_bot_env) * tooth_arch * smile_w * w_lips * h_scale;
        p.z -= 0.0010f * tooth_arch * smile_w * w_lips * h_scale;
      }
    }
  }
}

}  // namespace bs::anatomy::face_detail
