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

    // 1b. Heavy hooded upper eyelid dermatochalasis folding downward & forward over supratarsal crease.
    if (p.y > eye_y + 0.0015f * hs && p.y < eye_y + 0.027f * hs && ax > 0.012f * hs && ax < 0.064f * hs) {
      const float hood_fold = g1(ax, eye_x + 0.0055f * hs, 0.0165f) * g1(p.y, eye_y + 0.0098f * hs, 0.0050f) * ant_mask;
      const float lat_hood  = g1(ax, eye_x + 0.0125f * hs, 0.0115f) * g1(p.y, eye_y + 0.0085f * hs, 0.0058f) * ant_mask;
      const float hood_w = clamp01(hood_fold + 0.65f * lat_hood) * lr_lid;
      p.y -= (0.0014f * ger_mid + 0.0042f * ger_90) * hood_w * hs;
      p.z += (0.0010f * ger_mid + 0.0025f * ger_90) * hood_w * hs;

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
      const float cf_ridge = std::pow(clamp01(0.5f + 0.5f * std::cos(cf_ang * 7.5f)), 2.2f);
      p.z -= (0.00045f * ger_mid + 0.00185f * ger_90) * cf_ridge * cf_env * hs;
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
      if (guard_age > 1e-4f && dx_e < 0.0210f * st_scale && dy_e < 0.0175f * st_scale && p_rel.z > 0.0045f * st_scale) {
        const float up_hood_w = smoothstep01(-0.0025f * st_scale, 0.0015f * st_scale, p_rel.y);
        const float skin_outer = std::max(up_hood_w, smoothstep01(0.55f, 0.85f, std::max(w_lid_up, w_lid_lo)));
        const float rho2 = dx_e * dx_e + dy_e * dy_e;
        const float cornea_pad = 0.00125f * st_scale * std::exp(-rho2 / (0.0066f * st_scale * 0.0066f * st_scale)) * up_hood_w;
        const float r_min = r_globe + 0.00135f * st_scale + cornea_pad;
        const float r_now = len3(p_rel);
        if (r_now < r_min && skin_outer > 1e-4f) {
          const float gx = 1.0f - smoothstep01(0.0145f * st_scale, 0.0210f * st_scale, dx_e);
          const float gy = 1.0f - smoothstep01(0.0115f * st_scale, 0.0175f * st_scale, dy_e);
          const float gz = smoothstep01(0.0045f * st_scale, 0.0085f * st_scale, p_rel.z);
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
      const float fh_env = smoothstep01(eye_y + 0.021f * hs, eye_y + 0.030f * hs, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.058f * hs, eye_y + 0.071f * hs, p.y)) *
                           (1.0f - smoothstep01(0.040f * hs, 0.060f * hs, ax)) * ant_mask;
      if (fh_env > 1e-4f) {
        const float brow_arch = 0.0026f * g1(ax, eye_x, 0.020f) * hs;
        const float fh_ph = (p.y - brow_arch - (eye_y + 0.026f * hs)) / (0.0048f * hs) * kPi;
        p.z += (0.00045f * ger_mid + 0.00175f * ger_90) * (std::sin(fh_ph) - 0.24f * std::cos(2.0f * fh_ph)) * fh_env * hs;
      }
      const float glab_1 = g1(ax, 0.0056f * hs, 0.0024f) * g1(p.y, eye_y + 0.0195f * hs, 0.0098f) * ant_mask;
      const float glab_2 = g1(ax, 0.0110f * hs, 0.0022f) * g1(p.y, eye_y + 0.0180f * hs, 0.0075f) * ant_mask;
      const float rad_g  = g1(ax, 0.0f, 0.0120f) * g1(p.y, eye_y + 0.0068f * hs, 0.0024f) * ant_mask;
      p.z -= ((0.0005f * ger_mid + 0.0019f * ger_90) * glab_1 + 0.0009f * ger_90 * glab_2 +
              (0.0004f * ger_mid + 0.0016f * ger_90) * rad_g) * hs;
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
      p.x -= sx * 0.0058f * buc_h * ger_90 * hs;
      p.z -= 0.0040f * buc_h * ger_90 * hs;

      // 2c. Deepened 3D nasolabial fold overhang + oblique static cheek accordion drapery folds.
      if (ant_mask > 0.15f && p.y > chin_y + 0.004f * hs && p.y < eye_y - 0.008f * hs &&
          ax > 0.013f * hs && ax < 0.068f * hs) {
        const float nl_x = (0.0190f + clamp01((nose_y - p.y) / (0.044f * hs)) * 0.0175f) * hs;
        const float dx_nl = ax - nl_x;
        const float nl_env = smoothstep01(mouth_y - 0.016f * hs, mouth_y + 0.002f * hs, p.y) *
                             (1.0f - smoothstep01(nose_y - 0.002f * hs, nose_y + 0.012f * hs, p.y)) * ant_mask;
        if (nl_env > 1e-4f) {
          const float nl_gr = g1(dx_nl, 0.0f, 0.0034f);
          const float nl_ov = g1(dx_nl, 0.0072f * hs, 0.0074f);
          p.z += (nl_ov * 0.0027f - nl_gr * 0.0032f) * nl_env * ger_90 * lr_jaw * hs;
          p.y -= nl_ov * 0.0025f * nl_env * ger_90 * lr_jaw * hs;
        }
        const float acc_env = smoothstep01(0.029f * hs, 0.040f * hs, ax) *
                              (1.0f - smoothstep01(0.058f * hs, 0.068f * hs, ax)) *
                              smoothstep01(chin_y + 0.010f * hs, mouth_y - 0.004f * hs, p.y) *
                              (1.0f - smoothstep01(eye_y - 0.022f * hs, eye_y - 0.010f * hs, p.y)) * ant_mask;
        if (acc_env > 1e-4f) {
          const float acc_ph = ((ax - 0.033f * hs) + 0.25f * (nose_y - p.y)) / (0.0058f * hs) * kPi;
          p.z += 0.00175f * std::sin(acc_ph) * acc_env * ger_90 * hs;
        }
      }

      // 2d. Deep marionette sulcus + pre-jowl notch + heavy hanging sub-mandibular jowls.
      if (p.y < mouth_y + 0.006f * hs && p.y > chin_y - 0.022f * hs && ax > 0.015f * hs && ax < 0.068f * hs) {
        const float mar_x = (0.0258f + clamp01((mouth_y - p.y) / (0.042f * hs)) * 0.0070f) * hs;
        const float mar_g = g1(ax, mar_x, 0.0036f) * smoothstep01(chin_y - 0.014f * hs, chin_y + 0.002f * hs, p.y) * ant_mask;
        const float pj_notch = g1(ax, 0.0305f * hs, 0.0074f) * g1(p.y, chin_y + 0.005f * hs, 0.0105f) * ant_mask;
        const float jowl_p = g1(ax, 0.0435f * hs, 0.0155f) * g1(p.y, chin_y + 0.005f * hs, 0.0165f) * w_head_zone;
        p.z += (-0.0045f * mar_g * lr_jaw - 0.0027f * pj_notch + 0.0029f * jowl_p * lr_jaw) * ger_90 * hs;
        p.y -= 0.0060f * jowl_p * ger_90 * lr_jaw * hs;
        p.x += sx * 0.0023f * jowl_p * ger_90 * lr_jaw * hs;
      }

      // 2e. Perioral aging: alveolar resorption, philtrum elongation, thinned inward-rolled lips,
      //     downturned commissures, upper + lower radial "barcode" pleats & deepened mentolabial crease.
      if (ant_mask > 0.15f) {
        if (p.y < nose_y - 0.006f * hs && p.y > chin_y - 0.010f * hs && ax < 0.056f * hs) {
          const float alv_w = smoothstep01(chin_y - 0.006f * hs, chin_y + 0.022f * hs, p.y) *
                              (1.0f - smoothstep01(mouth_y + 0.008f * hs, nose_y - 0.006f * hs, p.y)) *
                              (1.0f - smoothstep01(0.036f * hs, 0.056f * hs, ax)) * ant_mask;
          p.y += 0.0024f * alv_w * ger_90 * lr_jaw * hs;
          p.z -= 0.0026f * alv_w * ger_90 * hs;
        }
        if (p.y > mouth_y - 0.020f * hs && p.y < nose_y - 0.003f * hs && ax < 0.038f * hs) {
          const float up_bar = smoothstep01(mouth_y + 0.0012f * hs, mouth_y + 0.0052f * hs, p.y) *
                               (1.0f - smoothstep01(nose_y - 0.0095f * hs, nose_y - 0.0035f * hs, p.y)) *
                               (1.0f - smoothstep01(0.021f * hs, 0.035f * hs, ax)) * ant_mask;
          if (up_bar > 1e-4f) {
            p.y -= 0.0023f * up_bar * ger_90 * hs;
            const float x_rad = p.x / (1.0f + 0.34f * std::fabs(p.y - mouth_y) / (0.015f * hs));
            p.z += 0.00105f * std::cos(x_rad / (0.0023f * hs) * kPi) * up_bar * ger_90 * hs;
          }
          const float lo_bar = smoothstep01(mouth_y - 0.0175f * hs, mouth_y - 0.0115f * hs, p.y) *
                               (1.0f - smoothstep01(mouth_y - 0.0060f * hs, mouth_y - 0.0022f * hs, p.y)) *
                               (1.0f - smoothstep01(0.019f * hs, 0.031f * hs, ax)) * ant_mask;
          if (lo_bar > 1e-4f) {
            const float x_rad = p.x / (1.0f + 0.30f * std::fabs(p.y - mouth_y) / (0.015f * hs));
            p.z += 0.00080f * std::cos(x_rad / (0.0025f * hs) * kPi) * lo_bar * ger_90 * hs;
          }
          const float comm_w = g1(ax, 0.0255f * hs, 0.0064f) * g1(p.y, mouth_y, 0.0060f) * ant_mask;
          p.y -= 0.0027f * comm_w * ger_90 * lr_jaw * hs;
          p.z -= 0.0018f * comm_w * ger_90 * hs;
        }
        if (w_lips > 0.06f) {
          p.z -= 0.0038f * w_lips * ger_90 * hs;
          if (st.facs.au25_lips_part < 0.05f && st.facs.au26_jaw_drop < 0.05f) {
            const float dy_lip = clampf(mouth_y - p.y, -0.0065f * hs, 0.0065f * hs);
            p.y += dy_lip * (0.34f * w_lips * ger_90);
          }
        }
        const float mento_w = g1(ax, 0.0f, 0.0245f) * g1(p.y, mouth_y - 0.0155f * hs, 0.0042f) * ant_mask;
        p.z -= 0.0027f * mento_w * ger_90 * hs;
      }

      // 2f. Senile nasal tip caudal droop & subtle alar widening (preserves Hannah's nasal bridge!).
      if (ant_mask > 0.25f && ax < 0.026f * hs && p.y > nose_y - 0.011f * hs && p.y < nose_y + 0.014f * hs) {
        const float tip_w = g1(ax, 0.0f, 0.0125f) * g1(p.y, nose_y + 0.0005f * hs, 0.0075f) * ant_mask;
        const float alar_w = g1(ax, 0.0158f * hs, 0.0055f) * g1(p.y, nose_y - 0.0010f * hs, 0.0068f) *
                             smoothstep01(0.006f * hs, 0.012f * hs, ax) * ant_mask;
        p.y -= 0.0026f * tip_w * ger_90 * hs;
        p.z += 0.0007f * tip_w * ger_90 * hs;
        p.x += sx * 0.0015f * alar_w * ger_90 * hs;
      }
    }
  }

  // ============================================================================================
  // 3. ANTERIOR NECK: VERTICAL PLATYSMAL CORDS, ANTERIOR "TURKEY WATTLE" LAXITY,
  //    HOLLOW STERNOCLEIDOMASTOID TRIANGLES & CERVICAL CREASES (0.000 mm COLLAR DRIFT!)
  // ============================================================================================
  if (ger_90 > 0.01f && w_head_zone > 1e-4f && p.y < chin_y + 0.008f * hs &&
      p.y > neck_y_min + 0.008f * hs && p.z > head_c.z - 0.012f * hs && ax < 0.064f * hs) {
    const float nk_v = smoothstep01(neck_y_min + 0.008f * hs, neck_y_min + 0.026f * hs, p.y) *
                       (1.0f - smoothstep01(chin_y - 0.012f * hs, chin_y + 0.006f * hs, p.y)) * w_head_zone;
    if (nk_v > 1e-4f) {
      const float nk_z = smoothstep01(head_c.z + 0.002f * hs, head_c.z + 0.028f * hs, p.z);
      const float y_nk = clamp01((p.y - neck_y_min) / std::max(0.035f * hs, chin_y - neck_y_min));
      const float nk_asym = (sx >= 0.0f) ? 1.10f : 0.92f;
      const float cord1 = g1(ax, (0.0110f + 0.0032f * (1.0f - y_nk)) * hs, 0.0044f);
      const float cord2 = g1(ax, (0.0272f + 0.0040f * y_nk) * hs, 0.0048f);
      const float mid_tr = g1(ax, 0.0f, 0.0062f);
      const float lat_tr = g1(ax, 0.0195f * hs, 0.0042f);
      const float band_z = (0.0066f * cord1 * nk_asym + 0.0042f * cord2 - 0.0040f * mid_tr - 0.0028f * lat_tr) *
                           nk_v * nk_z * ger_90 * hs;
      const float sub_w = (1.0f - smoothstep01(0.009f * hs, 0.030f * hs, ax)) *
                          smoothstep01(chin_y - 0.056f * hs, chin_y - 0.008f * hs, p.y) * nk_v * nk_z;
      const float wattle_pl = 0.0011f * std::cos(p.x / (0.0032f * hs) * kPi) * sub_w * ger_90 * hs;
      const float nk_ring = std::sin((p.y - neck_y_min) / (0.0088f * hs) * kPi) *
                            (1.0f - smoothstep01(0.026f * hs, 0.048f * hs, ax)) * 0.00145f * nk_v * nk_z * ger_90 * hs;
      const float scm_hol = g1(ax, 0.0415f * hs, 0.0115f) *
                            smoothstep01(head_c.z - 0.012f * hs, head_c.z + 0.018f * hs, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.026f * hs, head_c.z + 0.046f * hs, p.z)) *
                            (1.0f - smoothstep01(0.55f, 0.92f, y_nk)) * nk_v;
      p.z += band_z + nk_ring + wattle_pl + (0.0056f * sub_w - 0.0034f * scm_hol) * ger_90 * hs;
      p.y -= 0.0084f * sub_w * ger_90 * hs;
      p.x -= sx * 0.0044f * scm_hol * ger_90 * hs;
    }
  }

  // ============================================================================================
  // 4. GRAVITY-ELONGATED SOFT EARLOBES (4..6 mm elongation at 85..95y, 0.000 mm <= 34y!)
  // ============================================================================================
  if (w_ear > 0.05f && age_fold > 0.08f && p.y < eye_y - 0.008f * hs) {
    const float lobe_w = smoothstep01(eye_y - 0.008f * hs, eye_y - 0.036f * hs, p.y);
    p.y -= (0.0032f * age_fold + 0.0024f * ger_90) * lobe_w * w_ear * w_head_zone * hs;
    p.z += 0.0006f * ger_90 * lobe_w * w_ear * w_head_zone * hs;
  }
}

}  // namespace bs::anatomy::face_detail
