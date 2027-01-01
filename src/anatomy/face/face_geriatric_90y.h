// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
/**
 * Photo-calibrated 56..95y geriatric craniofacial, eyelid dermatochalasis, facial rhytid,
 * jowl, perioral, nasal/auricular and platysmal neck sculpt (`morph=1`, `rig=1`).
 *
 * Calibrated against 90-year-old clinical craniofacial reference anatomy:
 *   - Strictly zero (`0.000 mm`) displacement for `age_years <= 34` (preserves 22y Hannah,
 *     Lukas, Kira, Sabine and all young adult presets bit-for-bit!).
 *   - Smooth C2 progression across `34 -> 56 -> 64 -> 90..95y`.
 *   - Explicit Gullstrand eyeball + cornea non-penetration floor prevents heavy hooded
 *     upper-eyelid dermatochalasis from ever clipping through the globe.
 *   - Strict neck-collar invariance (`w_head_zone` gating guarantees `0.000 mm` collar drift).
 */
#include "anatomy/face/face_state.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy::face_detail {

/// Applies photo-calibrated 90-year-old craniofacial aging (hooded upper eyelids, deep orbital
/// and buccal hollowing, forehead/glabellar/crow's-feet/cheek rhytids, nasolabial & marionette
/// folds, hanging sub-mandibular jowls, thinned inward-rolled lips with radial barcode pleats,
/// senile nasal tip droop, elongated soft earlobes, and vertical anterior platysmal neck cords
/// with submental turkey-wattle laxity and hollowed SCM triangles).
inline void apply_geriatric_90y_face_and_neck_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_ear,
    bool is_hannah_1to1,
    float age_fold) noexcept {
  const float age_f = st.age_f;
  if (age_f <= 34.0f) return;

  const float hs = st.h_scale;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const V3& head_c = st.head_c;
  const float neck_y_min = st.neck_y_min;

  auto g1 = [&](float v, float c, float s_m) noexcept -> float {
    const float t = (v - c) / (s_m * hs);
    return std::exp(-t * t);
  };

  // Multi-stage C2 aging ramps: `ger_mid` (56..88y), `ger_90` (64..92y). Both 0.0 for <= 56y!
  const float ger_mid = smoothstep01(56.0f, 88.0f, age_f);
  const float ger_90  = smoothstep01(64.0f, 92.0f, age_f);

  // Live stomion, nasal-tip & chin vertical anchors synced with Hannah's parametric spec.
  const float mouth_y = is_hannah_1to1 ? (st.mouth_ctr.y - 0.0030f * hs) : st.mouth_ctr.y;
  const float nose_y  = is_hannah_1to1 ? (eye_y - 0.0365f * hs) : st.nose_tip.y;
  const float chin_y  = is_hannah_1to1 ? (eye_y - 0.0955f * hs) : st.chin_pt.y;

  // Biological non-mirror aging asymmetry (Left upper hood slightly heavier, Right jowl deeper).
  const float lr_lid = (sx >= 0.0f) ? 1.12f : 0.90f;
  const float lr_jaw = (sx >= 0.0f) ? 0.91f : 1.13f;

  // ============================================================================================
  // 1. PERIOCULAR: ORBITAL HOLLOWING, HEAVY HOODED UPPER EYELID DERMATOCHALASIS,
  //    TEAR TROUGH + MALAR FESTOONS, CROW'S FEET & GULLSTRAND GLOBE CLEARANCE GUARD
  // ============================================================================================
  if ((ger_mid > 0.01f || ger_90 > 0.01f) && ant_mask > 0.12f) {
    // 1a. Deep sunken superior orbital sulcus ("A-frame" hollow) & skeletonized brow ridge crest.
    if (p.y > eye_y + 0.005f * hs && p.y < eye_y + 0.030f * hs && ax > 0.006f * hs && ax < 0.062f * hs) {
      const float sup_med = g1(ax, eye_x - 0.0085f * hs, 0.0125f) * g1(p.y, eye_y + 0.0145f * hs, 0.0055f) *
                            (1.0f - clamp01(w_lid_up * 1.30f)) * ant_mask;
      const float sup_ctr = g1(ax, eye_x - 0.0010f * hs, 0.0135f) * g1(p.y, eye_y + 0.0155f * hs, 0.0052f) *
                            (1.0f - clamp01(w_lid_up * 1.35f)) * ant_mask;
      p.z -= ((0.0008f * ger_mid + 0.0030f * ger_90) * sup_med +
              (0.0005f * ger_mid + 0.0020f * ger_90) * sup_ctr) * hs;
      const float rim_crest = g1(ax, eye_x + 0.0015f * hs, 0.0195f) * g1(p.y, eye_y + 0.0215f * hs, 0.0046f) * ant_mask;
      p.z += 0.0013f * rim_crest * ger_90 * hs;
    }

    // 1b. Natural hooded upper eyelid dermatochalasis folding gently over supratarsal crease
    //     while preserving clean almond canthal corners (zero flat horizontal lid bar!).
    if (p.y > eye_y + 0.0020f * hs && p.y < eye_y + 0.027f * hs && ax > 0.012f * hs && ax < 0.064f * hs) {
      const float margin_prot = 1.0f - clamp01(w_lid_up * 1.15f);
      const float hood_fold = g1(ax, eye_x + 0.0045f * hs, 0.0155f) * g1(p.y, eye_y + 0.0108f * hs, 0.0048f) * ant_mask * margin_prot;
      const float lat_hood  = g1(ax, eye_x + 0.0115f * hs, 0.0105f) * g1(p.y, eye_y + 0.0095f * hs, 0.0052f) * ant_mask * margin_prot;
      const float hood_w = clamp01(hood_fold + 0.55f * lat_hood) * lr_lid;
      p.y -= (0.0008f * ger_mid + 0.0016f * ger_90) * hood_w * hs;
      p.z += (0.0007f * ger_mid + 0.0014f * ger_90) * hood_w * hs;

      // Deepened overhanging supratarsal fold crease directly under drooping preseptal hood.
      const float ex_u = clamp01((ax - (eye_x - 0.0130f * hs)) / (0.0275f * hs));
      const float span_u = std::sin(ex_u * kPi) * smoothstep01(eye_x - 0.0150f * hs, eye_x - 0.0080f * hs, ax) *
                           (1.0f - smoothstep01(eye_x + 0.0105f * hs, eye_x + 0.0175f * hs, ax));
      if (span_u > 0.01f) {
        const float fold_y = eye_y + (0.0050f + 0.0022f * std::sin(ex_u * kPi) - 0.0014f * ex_u) * hs;
        p.z -= 0.00135f * g1(p.y, fold_y, 0.0015f) * span_u * ant_mask * ger_90 * hs;
      }
      // Subtle lateral brow tail ptosis over outer orbital rim.
      const float brow_tail = g1(ax, eye_x + 0.0140f * hs, 0.0120f) * g1(p.y, eye_y + 0.0175f * hs, 0.0058f) * ant_mask;
      p.y -= 0.0022f * brow_tail * ger_90 * lr_lid * hs;
    }

    // 1c. Deep infraorbital tear-trough hollow + lower-lid fat herniation bag + malar festoon.
    if (p.y < eye_y - 0.006f * hs && p.y > eye_y - 0.036f * hs && ax > 0.010f * hs && ax < 0.058f * hs) {
      const float lo_prot = 1.0f - clamp01(w_lid_lo * 1.25f);
      const float lid_bag = g1(ax, eye_x - 0.0005f * hs, 0.0145f) * g1(p.y, eye_y - 0.0132f * hs, 0.0046f) * lo_prot * ant_mask;
      const float tt_y = eye_y - (0.0165f + 0.0075f * clamp01((ax - 0.014f * hs) / (0.034f * hs))) * hs;
      const float tt_gr = g1(p.y, tt_y, 0.0038f) * smoothstep01(0.011f * hs, 0.018f * hs, ax) *
                          (1.0f - smoothstep01(0.044f * hs, 0.056f * hs, ax)) * lo_prot * ant_mask;
      const float festoon = g1(ax, eye_x + 0.0085f * hs, 0.0135f) * g1(p.y, eye_y - 0.0255f * hs, 0.0048f) * ant_mask;
      p.z += ((0.0006f * ger_mid + 0.0022f * ger_90) * lid_bag -
              (0.0007f * ger_mid + 0.0023f * ger_90) * tt_gr + 0.0015f * ger_90 * festoon) * lr_lid * hs;
      p.y -= (0.0015f * lid_bag + 0.0009f * festoon) * ger_90 * lr_lid * hs;
    }

    // 1d. Deep radiating lateral canthal crow's-feet fan extending onto hollow temple & cheek.
    if (ax > eye_x + 0.008f * hs && ax < eye_x + 0.036f * hs && std::fabs(p.y - (eye_y - 0.0015f * hs)) < 0.019f * hs) {
      const float cf_dx = ax - (eye_x + 0.010f * hs);
      const float cf_dy = p.y - (eye_y - 0.0012f * hs);
      const float cf_ang = std::atan2(cf_dy, std::max(0.0025f * hs, cf_dx + 0.0055f * hs));
      const float cf_env = g1(ax, eye_x + 0.0195f * hs, 0.0110f) * g1(cf_dy, 0.0f, 0.0125f) * ant_mask;
      const float cf_ridge = std::pow(clamp01(0.5f + 0.5f * std::cos(cf_ang * 5.0f)), 1.6f);
      p.z -= (0.00025f * ger_mid + 0.00060f * ger_90) * cf_ridge * cf_env * hs;
    }

    // 1e. Mandatory Gullstrand eyeball + cornea non-penetration guard (keeps lower waterline flush!).
    {
      const float guard_age = std::max(ger_mid, ger_90);
      const float st_scale = hs * 1.095f;
      const float r_globe = 0.01245f * st_scale;
      const V3 eye_lm = (sx >= 0.0f) ? st.eye_l : st.eye_r;
      const V3 ec = eye_lm + V3{sx * 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
      const V3 p_rel = p - ec;
      const float dx_e = std::fabs(p_rel.x);
      const float dy_e = std::fabs(p_rel.y);
      if (guard_age > 1e-4f && dx_e < 0.0220f * st_scale && dy_e < 0.0175f * st_scale && p_rel.z > 0.0035f * st_scale) {
        const float up_hood_w = smoothstep01(-0.0025f * st_scale, 0.0015f * st_scale, p_rel.y);
        // Also protect lateral & medial canthal corner skin so Gullstrand sclera never clips outer/inner corners!
        const float canth_w = smoothstep01(0.0085f * st_scale, 0.0115f * st_scale, dx_e) *
                              (1.0f - smoothstep01(0.0055f * st_scale, 0.0105f * st_scale, dy_e));
        const float skin_outer = std::max({up_hood_w, canth_w, smoothstep01(0.45f, 0.80f, std::max(w_lid_up, w_lid_lo))});
        const float rho2 = dx_e * dx_e + dy_e * dy_e;
        const float cornea_pad = 0.00125f * st_scale * std::exp(-rho2 / (0.0066f * st_scale * 0.0066f * st_scale)) * up_hood_w;
        const float r_min = r_globe + 0.00155f * st_scale + cornea_pad;
        const float r_now = len3(p_rel);
        if (r_now < r_min && skin_outer > 1e-4f) {
          const float gx = 1.0f - smoothstep01(0.0155f * st_scale, 0.0220f * st_scale, dx_e);
          const float gy = 1.0f - smoothstep01(0.0115f * st_scale, 0.0175f * st_scale, dy_e);
          const float gz = smoothstep01(0.0035f * st_scale, 0.0080f * st_scale, p_rel.z);
          p.z += (r_min - r_now) * gx * gy * gz * skin_outer * guard_age;
        }
      }
    }
  }

  // ============================================================================================
  // 2. FOREHEAD/GLABELLAR RHYTIDS, TEMPORAL & BUCCAL HOLLOWING, CHEEK DRAPERY,
  //    NASOLABIAL/MARIONETTE FOLDS, JOWLS, PERIORAL BARCODE PLEATS & NASAL TIP DROOP
  // ============================================================================================
  if (ger_90 > 0.01f || ger_mid > 0.01f) {
    // 2a. Arched horizontal forehead creases, twin vertical glabellar "11" & nasal radix crease.
    if (p.y > eye_y + 0.004f * hs && p.y < eye_y + 0.072f * hs && ax < 0.062f * hs && ant_mask > 0.15f) {
      const float fh_env = smoothstep01(eye_y + 0.020f * hs, eye_y + 0.029f * hs, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.059f * hs, eye_y + 0.072f * hs, p.y)) *
                           (1.0f - smoothstep01(0.040f * hs, 0.060f * hs, ax)) * ant_mask;
      if (fh_env > 1e-4f) {
        // Mesh-resolved undulating transverse forehead furrows (wavelength ~21 mm, C2 smooth so
        // ~6 mm BFAC0001 forehead triangles stay alias-free while reading as deep geriatric grooves!)
        const float brow_arch = 0.0024f * g1(ax, eye_x, 0.022f) * hs;
        const float fh_warp = 0.0016f * std::sin(ax / (0.018f * hs) * kPi + 0.4f) * hs;
        const float fh_ph = (p.y + fh_warp - brow_arch - (eye_y + 0.028f * hs)) / (0.0102f * hs) * kPi;
        const float fh_wave = std::sin(fh_ph) + 0.16f * std::sin(2.0f * fh_ph + 0.7f);
        const float fh_mid_k = 0.55f + 0.45f * g1(ax, 0.0f, 0.034f);
        p.z += (0.00022f * ger_mid + 0.00086f * ger_90) * fh_wave * fh_env * fh_mid_k * hs;
      }
      const float glab_1 = g1(ax, 0.0072f * hs, 0.0042f) * g1(p.y, eye_y + 0.0195f * hs, 0.0110f) * ant_mask;
      const float glab_2 = g1(ax, 0.0205f * hs, 0.0040f) * g1(p.y, eye_y + 0.0180f * hs, 0.0095f) * ant_mask;
      const float rad_g  = g1(ax, 0.0f, 0.0135f) * g1(p.y, eye_y + 0.0068f * hs, 0.0044f) * ant_mask;
      // Oblique corrugator frown crease bridging inner superciliary head into glabella
      const float corr_d = (p.y - (eye_y + 0.0160f * hs + (ax - 0.006f * hs) * 0.42f)) / (0.0065f * hs);
      const float corr_g = std::exp(-corr_d * corr_d) *
                           smoothstep01(0.004f * hs, 0.012f * hs, ax) *
                           (1.0f - smoothstep01(0.026f * hs, 0.044f * hs, ax)) *
                           (1.0f - smoothstep01(0.014f * hs, 0.026f * hs, std::fabs(p.y - (eye_y + 0.019f * hs)))) * ant_mask;
      p.z -= ((0.00034f * ger_mid + 0.00108f * ger_90) * glab_1 +
              (0.00026f * ger_mid + 0.00078f * ger_90) * glab_2 +
              (0.00026f * ger_mid + 0.00082f * ger_90) * rad_g +
              0.00068f * ger_90 * corr_g) * hs;
    }

    if (ger_90 > 0.01f) {
      const float ear_free = 1.0f - smoothstep01(0.12f, 0.55f, w_ear);
      // 2b. Sunken lateral temporal fossa, skeletonized zygomatic arch & gaunt buccal cheek hollow.
      const float temp_h = g1(ax, 0.063f * hs, 0.0155f) * g1(p.y, eye_y + 0.023f * hs, 0.020f) *
                           smoothstep01(head_c.z - 0.006f * hs, head_c.z + 0.048f * hs, p.z) * ear_free;
      p.x -= sx * 0.0058f * temp_h * ger_90 * hs;
      p.z -= 0.0016f * temp_h * ger_90 * hs;

      const float zyg_c = g1(ax, 0.055f * hs, 0.0135f) * g1(p.y, eye_y - 0.0175f * hs, 0.0088f) * ant_mask * ear_free;
      p.z += 0.0021f * zyg_c * ger_90 * hs;
      p.x += sx * 0.0010f * zyg_c * ger_90 * hs;

      const float buc_h = g1(ax, 0.049f * hs, 0.0175f) * g1(p.y, mouth_y + 0.013f * hs, 0.0180f) * ant_mask * ear_free * w_head_zone;
      p.x -= sx * 0.0042f * buc_h * ger_90 * hs;
      p.z -= 0.0032f * buc_h * ger_90 * hs;

      // 2b2. Cutis rhomboidalis (cross-hatched solar-elastosis diamond furrowing) across
      //      sunken buccal/malar cheeks & temples (mesh-resolved ~14 mm wavelength, C2 smooth).
      if (ant_mask > 0.15f && ear_free > 0.08f && p.y > mouth_y - 0.004f * hs && p.y < eye_y - 0.006f * hs &&
          ax > 0.020f * hs && ax < 0.074f * hs && p.z > head_c.z - 0.004f * hs) {
        const float rh_env_x = smoothstep01(0.022f * hs, 0.034f * hs, ax) *
                               (1.0f - smoothstep01(0.058f * hs, 0.070f * hs, ax));
        const float rh_env_y = smoothstep01(mouth_y - 0.002f * hs, mouth_y + 0.016f * hs, p.y) *
                               (1.0f - smoothstep01(eye_y - 0.026f * hs, eye_y - 0.010f * hs, p.y));
        const float rh_env = rh_env_x * rh_env_y * ant_mask * ear_free;
        if (rh_env > 1e-4f) {
          const float du_c = (ax - 0.044f * hs) * (1.0f / hs);
          const float dv_c = (p.y - (mouth_y + 0.024f * hs)) * (1.0f / hs);
          const float ph_a = (du_c * 0.78f + dv_c * 0.62f) * (kPi / 0.0070f) +
                             0.72f * std::sin((du_c * 0.42f - dv_c * 0.55f) * (kPi / 0.020f));
          const float ph_b = (-du_c * 0.62f + dv_c * 0.78f) * (kPi / 0.0076f) + 1.35f +
                             0.68f * std::sin((du_c * 0.50f + dv_c * 0.38f) * (kPi / 0.019f) + 0.9f);
          const float w_a = std::cos(ph_a);
          const float w_b = std::cos(ph_b);
          const float diamond = (w_a * 0.60f + w_b * 0.52f) + 0.42f * (w_a * w_b);
          const float rh_amp = 0.00056f * ger_90 * rh_env *
                               (0.82f + 0.18f * std::sin(p.y * (kPi / (0.026f * hs)) + ax * 38.0f));
          p.z += rh_amp * diamond * hs;
          p.x += sx * rh_amp * 0.30f * diamond * hs;
        }
      }

      // 2c. Deepened 3D nasolabial fold overhang + oblique static cheek accordion drapery folds.
      if (ant_mask > 0.15f && p.y > chin_y + 0.004f * hs && p.y < eye_y - 0.008f * hs &&
          ax > 0.013f * hs && ax < 0.068f * hs) {
        const float nl_x = (0.0190f + clamp01((nose_y - p.y) / (0.044f * hs)) * 0.0175f) * hs;
        const float dx_nl = ax - nl_x;
        const float nl_env = smoothstep01(mouth_y - 0.016f * hs, mouth_y + 0.002f * hs, p.y) *
                             (1.0f - smoothstep01(nose_y - 0.002f * hs, nose_y + 0.012f * hs, p.y)) * ant_mask;
        if (nl_env > 1e-4f) {
          const float nl_gr = g1(dx_nl, 0.0f, 0.0052f);
          const float nl_ov = g1(dx_nl, 0.0088f * hs, 0.0092f);
          p.z += (nl_ov * 0.00215f - nl_gr * 0.00215f) * nl_env * ger_90 * lr_jaw * hs;
          p.y -= nl_ov * 0.00205f * nl_env * ger_90 * lr_jaw * hs;
        }
        // Static oblique cheek accordion drapery pleats paralleling the nasolabial sulcus
        if (ax > nl_x + 0.010f * hs && ax < nl_x + 0.034f * hs && p.y < eye_y - 0.014f * hs) {
          const float acc_z = g1(dx_nl - 0.020f * hs, 0.0f, 0.011f * hs) * nl_env * ger_90 * lr_jaw;
          if (acc_z > 1e-4f) {
            const float acc_ph = (dx_nl * 0.72f + (nose_y - p.y) * 0.42f) * (kPi / 0.0068f);
            p.z -= 0.00042f * std::cos(acc_ph) * acc_z * hs;
          }
        }
      }

      // 2d. Smooth marionette sulcus + pre-jowl notch + natural hanging sub-mandibular jowls.
      if (p.y < mouth_y + 0.006f * hs && p.y > chin_y - 0.022f * hs && ax > 0.015f * hs && ax < 0.068f * hs) {
        const float mar_x = (0.0258f + clamp01((mouth_y - p.y) / (0.042f * hs)) * 0.0070f) * hs;
        const float mar_g = g1(ax, mar_x, 0.0058f) * smoothstep01(chin_y - 0.014f * hs, chin_y + 0.002f * hs, p.y) * ant_mask;
        const float pj_notch = g1(ax, 0.0305f * hs, 0.0088f) * g1(p.y, chin_y + 0.005f * hs, 0.0115f) * ant_mask;
        const float jowl_p = g1(ax, 0.0435f * hs, 0.0165f) * g1(p.y, chin_y + 0.005f * hs, 0.0170f) * w_head_zone;
        p.z += (-0.00235f * mar_g * lr_jaw - 0.00165f * pj_notch + 0.0018f * jowl_p * lr_jaw) * ger_90 * hs;
        p.y -= 0.0032f * jowl_p * ger_90 * lr_jaw * hs;
        p.x += sx * 0.0014f * jowl_p * ger_90 * lr_jaw * hs;
      }

      // 2e. Perioral aging: alveolar resorption, philtrum elongation, thinned inward-rolled lips,
      //     downturned commissures & deepened mentolabial crease (fine vertical barcode lines live in skin maps).
      if (ant_mask > 0.15f) {
        if (p.y < nose_y - 0.006f * hs && p.y > chin_y - 0.010f * hs && ax < 0.056f * hs) {
          const float alv_w = smoothstep01(chin_y - 0.006f * hs, chin_y + 0.022f * hs, p.y) *
                              (1.0f - smoothstep01(mouth_y + 0.008f * hs, nose_y - 0.006f * hs, p.y)) *
                              (1.0f - smoothstep01(0.036f * hs, 0.056f * hs, ax)) * ant_mask;
          p.y += 0.0020f * alv_w * ger_90 * lr_jaw * hs;
          p.z -= 0.0022f * alv_w * ger_90 * hs;
        }
        if (p.y > mouth_y - 0.020f * hs && p.y < nose_y - 0.003f * hs && ax < 0.038f * hs) {
          const float up_bar = smoothstep01(mouth_y + 0.0012f * hs, mouth_y + 0.0052f * hs, p.y) *
                               (1.0f - smoothstep01(nose_y - 0.0095f * hs, nose_y - 0.0035f * hs, p.y)) *
                               (1.0f - smoothstep01(0.021f * hs, 0.035f * hs, ax)) * ant_mask;
          if (up_bar > 1e-4f) {
            p.y -= 0.0020f * up_bar * ger_90 * hs;
          }
          const float comm_w = g1(ax, 0.0255f * hs, 0.0068f) * g1(p.y, mouth_y, 0.0064f) * ant_mask;
          p.y -= 0.0022f * comm_w * ger_90 * lr_jaw * hs;
          p.z -= 0.0015f * comm_w * ger_90 * hs;
        }
        // Radial vertical perioral "barcode" pleats fanning perpendicular to thinned vermilion lips
        // (mouth-region BFAC0001 edge ~1.7 mm so 5.8 mm pleat pitch is cleanly mesh-resolved!).
        if (p.y > mouth_y - 0.024f * hs && p.y < nose_y - 0.003f * hs && ax < 0.046f * hs) {
          const float r_dist = std::hypot(p.x, (p.y - mouth_y) * 1.18f);
          const float po_out_env = smoothstep01(0.012f * hs, 0.020f * hs, r_dist) *
                                   (1.0f - smoothstep01(0.038f * hs, 0.050f * hs, r_dist)) *
                                   (1.0f - clamp01(w_lips * 1.35f)) * ant_mask;
          if (po_out_env > 1e-4f) {
            const float x_fan = p.x * (1.0f + 0.55f * std::fabs(p.y - mouth_y) / (0.028f * hs));
            const float bar_ph = (x_fan / (0.0029f * hs)) * kPi;
            const float bar_sharp = std::cos(bar_ph) + 0.22f * std::cos(2.0f * bar_ph);
            p.z += 0.00036f * ger_90 * po_out_env * bar_sharp;
          }
        }
        // Tongue-in-groove lateral chin-pebble crepiness (mesh-resolved ~12 mm cobblestone dimpling)
        if (p.y > chin_y - 0.012f * hs && p.y < mouth_y - 0.014f * hs && ax < 0.036f * hs) {
          const float chin_env = g1(ax, 0.0f, 0.024f * hs) * g1(p.y, mouth_y - 0.022f * hs, 0.014f * hs) * ant_mask;
          if (chin_env > 1e-4f) {
            const float peb1 = std::cos(p.x * (kPi / 0.0062f) + 0.6f * std::sin(p.y * 155.0f));
            const float peb2 = std::cos((p.y - (mouth_y - 0.022f * hs)) * (kPi / 0.0076f) + p.x * 48.0f);
            p.z += 0.00044f * ger_90 * chin_env * (peb1 * 0.56f + peb2 * 0.44f);
          }
        }
        if (w_lips > 0.06f) {
          p.z -= 0.0041f * w_lips * ger_90 * hs;
          // Fine vertical dry vermilion lip corrugation (~4.4 mm pitch, resolved on 1.7 mm lip edges)
          const float lip_corr = std::cos((p.x / (0.0022f * hs)) * kPi);
          p.z += 0.00030f * w_lips * ger_90 * lip_corr * hs;
          if (st.facs.au25_lips_part < 0.05f && st.facs.au26_jaw_drop < 0.05f) {
            const float dy_lip = clampf(mouth_y - p.y, -0.0065f * hs, 0.0065f * hs);
            p.y += dy_lip * (0.36f * w_lips * ger_90);
          }
        }
        const float mento_w = g1(ax, 0.0f, 0.0245f) * g1(p.y, mouth_y - 0.0155f * hs, 0.0042f) * ant_mask;
        p.z -= 0.0027f * mento_w * ger_90 * hs;
        // Balanced elderly chin height (compensates `lean_f` fadeout past 60y so chin stays naturally rounded, not pointy!)
        const float chin_comp = g1(ax, 0.0f, 0.028f) * g1(p.y, chin_y - 0.003f * hs, 0.018f) * ant_mask * w_head_zone;
        p.y += 0.0045f * chin_comp * ger_90 * hs;
        p.z -= 0.0018f * chin_comp * ger_90 * hs;
      }

      // 2f. Subtle senile nasal tip droop & alar widening (flush over nasal cartilage, zero nostril poke!).
      if (ant_mask > 0.25f && ax < 0.026f * hs && p.y > nose_y - 0.011f * hs && p.y < nose_y + 0.014f * hs) {
        const float tip_w = g1(ax, 0.0f, 0.0125f) * g1(p.y, nose_y + 0.0005f * hs, 0.0075f) * ant_mask;
        const float alar_w = g1(ax, 0.0158f * hs, 0.0055f) * g1(p.y, nose_y - 0.0010f * hs, 0.0068f) *
                             smoothstep01(0.006f * hs, 0.012f * hs, ax) * ant_mask;
        p.y -= 0.0013f * tip_w * ger_90 * hs;
        p.z += 0.0005f * tip_w * ger_90 * hs;
        p.x += sx * 0.0012f * alar_w * ger_90 * hs;
      }
    }
  }

  // ============================================================================================
  // 3. ANTERIOR NECK: CRISP 2-4 VERTICAL PLATYSMAL CORDS, INTER-CORD HOLLOWS, SOFT SUBMENTAL
  //    LAXITY & HOLLOW SCM TRIANGLES (STRICTLY BELOW CHIN APEX & 0.000 mm NECK COLLAR DRIFT!)
  // ============================================================================================
  if (ger_90 > 0.01f && w_head_zone > 1e-4f && p.y < chin_y - 0.009f * hs &&
      p.y > neck_y_min + 0.008f * hs && p.z > head_c.z - 0.012f * hs && ax < 0.064f * hs) {
    const float nk_v = smoothstep01(neck_y_min + 0.008f * hs, neck_y_min + 0.026f * hs, p.y) *
                       (1.0f - smoothstep01(chin_y - 0.024f * hs, chin_y - 0.009f * hs, p.y)) * w_head_zone;
    if (nk_v > 1e-4f) {
      const float nk_z = smoothstep01(head_c.z + 0.004f * hs, head_c.z + 0.028f * hs, p.z);
      const float y_nk = clamp01((p.y - neck_y_min) / std::max(0.035f * hs, (chin_y - 0.012f * hs) - neck_y_min));
      const float nk_asym = (sx >= 0.0f) ? 1.07f : 0.94f;
      // 4 slender vertical anterior platysmal cords (inner pair diverging toward clavicles + outer pair)
      const float cord1 = g1(ax, (0.0124f + 0.0032f * (1.0f - y_nk)) * hs, 0.0044f);
      const float cord2 = g1(ax, (0.0282f + 0.0036f * y_nk) * hs, 0.0046f);
      const float mid_tr = g1(ax, 0.0f, 0.0062f);
      const float lat_tr = g1(ax, 0.0204f * hs, 0.0046f);
      const float out_tr = g1(ax, 0.0365f * hs, 0.0052f);
      const float band_z = (0.0044f * cord1 * nk_asym + 0.0031f * cord2 - 0.0030f * mid_tr -
                            0.0023f * lat_tr - 0.0013f * out_tr) * nk_v * nk_z * ger_90 * hs;
      const float band_x = sx * (0.0008f * cord1 + 0.0015f * cord2 - 0.0008f * out_tr) * nk_v * nk_z * ger_90 * hs;
      const float sub_w = (1.0f - smoothstep01(0.010f * hs, 0.030f * hs, ax)) *
                          smoothstep01(chin_y - 0.056f * hs, chin_y - 0.016f * hs, p.y) * nk_v * nk_z;
      const float nk_ring = std::sin((p.y - neck_y_min) / (0.0105f * hs) * kPi) *
                            (1.0f - smoothstep01(0.026f * hs, 0.048f * hs, ax)) * 0.00065f * nk_v * nk_z * ger_90 * hs;
      const float scm_hol = g1(ax, 0.0415f * hs, 0.0125f) *
                            smoothstep01(head_c.z - 0.012f * hs, head_c.z + 0.018f * hs, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.026f * hs, head_c.z + 0.046f * hs, p.z)) *
                            (1.0f - smoothstep01(0.55f, 0.92f, y_nk)) * nk_v;
      p.z += band_z + nk_ring + (0.0020f * sub_w - 0.0022f * scm_hol) * ger_90 * hs;
      p.y -= 0.0028f * sub_w * ger_90 * hs;
      p.x += band_x - sx * 0.0024f * scm_hol * ger_90 * hs;
    }
  }

  // ============================================================================================
  // 4. NATURAL SOFT EARLOBE ELONGATION (1.2..1.5 mm at 85..95y, strictly lower lobule only!)
  // ============================================================================================
  if (w_ear > 0.15f && age_fold > 0.08f && p.y < eye_y - 0.022f * hs) {
    const float lobe_w = smoothstep01(eye_y - 0.022f * hs, eye_y - 0.044f * hs, p.y);
    p.y -= (0.0007f * age_fold + 0.0008f * ger_90) * lobe_w * w_ear * w_head_zone * hs;
    p.z += 0.0003f * ger_90 * lobe_w * w_ear * w_head_zone * hs;
  }
}

}  // namespace bs::anatomy::face_detail
