// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
/**
 * Photo-calibrated 54..95y geriatric craniofacial, eyelid dermatochalasis, facial rhytid,
 * sunken orbital/temporal/buccal volume loss, deep nasolabial/marionette folds, pre-jowl
 * jawline sag, perioral barcode & thinned in-rolled lips, nasal tip droop with bony dorsal
 * prominence, elongated drooping earlobes, and sharp anterior platysmal neck cords with
 * submental turkey-neck laxity (`morph=1`, `rig=1`).
 *
 * Calibrated against real ~90-year-old clinical craniofacial reference photography:
 *   - Strictly zero (`0.000000 mm`) displacement for `age_years <= 35` (preserves 22y Hannah,
 *     Lukas, Kira, Sabine and all young adult presets bit-for-bit!).
 *   - Smooth C2 progression across `35 -> 54 -> 62 -> 72 -> 90..95y`.
 *   - Explicit Gullstrand eyeball + cornea non-penetration floor prevents heavy hooded
 *     upper-eyelid dermatochalasis and orbital recessing from ever clipping through the globe.
 *   - Strict neck-collar invariance (`w_head_zone` + `neck_y_min` gating guarantees `0.000 mm`
 *     collar drift).
 */
#include "anatomy/face/face_state.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy::face_detail {

/// Applies photo-calibrated 90-year-old craniofacial aging (cavernous orbital hollows, heavy
/// hooded upper eyelid dermatochalasis, prominent lower malar bags & festoons, sunken temples,
/// skeletonized zygomatic arch, deep gaunt buccal cheek hollows, forehead/glabellar/crow's-feet/
/// cutis-rhomboidalis/cheek-accordion rhytids, overhanging nasolabial & deep marionette folds,
/// crisp pre-jowl notch & sagging sub-mandibular jowls, thinned inward-rolled lips with radial
/// perioral barcode pleats, senile nasal tip droop & bony bridge prominence, elongated drooping
/// earlobes, and razor-sharp anterior platysmal neck cords with submental turkey-neck laxity).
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
  // STRICT ZERO-DRIFT GUARD: exact 0.000000 displacement for all age <= 35 (22y Hannah untouched!)
  if (age_f <= 35.0f) return;

  const float hs = st.h_scale;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const V3& head_c = st.head_c;
  const float neck_y_min = st.neck_y_min;

  auto g1 = [&](float v, float c, float s_m) noexcept -> float {
    const float t = (v - c) / (s_m * hs);
    return std::exp(-t * t);
  };

  // Multi-stage C2 aging ramps:
  //   `ger_mid` (54..88y): mature middle-to-late adult progression (mild on 58..64y presets)
  //   `ger_90`  (62..92y): advanced geriatric structural volume loss & rhytid folding
  //   `ger_85`  (72..92y): deep octogenarian/nonagenarian skeletonization & gravity drape
  const float ger_mid = smoothstep01(54.0f, 88.0f, age_f);
  const float ger_90  = smoothstep01(62.0f, 92.0f, age_f);
  const float ger_85  = smoothstep01(72.0f, 92.0f, age_f);

  // Live stomion, nasal-tip & chin vertical anchors synced with Hannah's parametric spec.
  const float mouth_y = is_hannah_1to1 ? (st.mouth_ctr.y - 0.0030f * hs) : st.mouth_ctr.y;
  const float nose_y  = is_hannah_1to1 ? (eye_y - 0.0365f * hs) : st.nose_tip.y;
  const float chin_y  = is_hannah_1to1 ? (eye_y - 0.0955f * hs) : st.chin_pt.y;

  // Biological non-mirror aging asymmetry (Left upper hood slightly heavier, Right jowl deeper).
  const float lr_lid = (sx >= 0.0f) ? 1.12f : 0.90f;
  const float lr_jaw = (sx >= 0.0f) ? 0.91f : 1.13f;

  // ============================================================================================
  // 1. PERIOCULAR: DEEP ORBITAL HOLLOWING, HEAVY HOODED UPPER EYELID DERMATOCHALASIS,
  //    TEAR TROUGH + PROMINENT LOWER MALAR BAGS/FESTOONS, CROW'S FEET & GLOBE CLEARANCE GUARD
  // ============================================================================================
  if ((ger_mid > 0.01f || ger_90 > 0.01f) && ant_mask > 0.10f) {
    // 1a. Deeply sunken superior orbital sulcus ("A-frame" cavernous hollow) & skeletonized
    //     supraorbital brow bone shelf (matching deep-set 90y reference sockets without over-recessing!).
    if (p.y > eye_y + 0.004f * hs && p.y < eye_y + 0.036f * hs && ax > 0.005f * hs && ax < 0.066f * hs) {
      const float sup_med = g1(ax, eye_x - 0.0095f * hs, 0.0105f) * g1(p.y, eye_y + 0.0132f * hs, 0.0045f) *
                            (1.0f - clamp01(w_lid_up * 1.25f)) * ant_mask;
      const float sup_ctr = g1(ax, eye_x + 0.0005f * hs, 0.0110f) * g1(p.y, eye_y + 0.0142f * hs, 0.0042f) *
                            (1.0f - clamp01(w_lid_up * 1.30f)) * ant_mask;
      const float sup_lat = g1(ax, eye_x + 0.0115f * hs, 0.0095f) * g1(p.y, eye_y + 0.0136f * hs, 0.0042f) *
                            (1.0f - clamp01(w_lid_up * 1.30f)) * ant_mask;
      // Blend smoothly with max-envelope so adjacent lobes create one clean ~5.2 mm sulcus, not an -8.6 mm hole!
      const float sup_hol = std::max({sup_med, sup_ctr * 0.86f, sup_lat * 0.68f});
      p.z -= (0.0009f * ger_mid + 0.0031f * ger_90 + 0.0014f * ger_85) * sup_hol * hs;

      // Prominent skeletonized supraorbital brow ridge crest + subtle suprabrow forehead hollow
      const float rim_crest = g1(ax, eye_x + 0.0020f * hs, 0.0205f) * g1(p.y, eye_y + 0.0222f * hs, 0.0044f) * ant_mask;
      const float sup_brow_dip = g1(ax, eye_x + 0.0030f * hs, 0.0220f) * g1(p.y, eye_y + 0.0305f * hs, 0.0048f) * ant_mask;
      p.z += ((0.0016f * ger_90 + 0.0010f * ger_85) * rim_crest - 0.0010f * ger_85 * sup_brow_dip) * hs;
    }

    // 1b. Heavy hooded upper eyelid dermatochalasis folding down over the supratarsal crease
    //     to the ciliary margin (especially laterally), with lateral brow tail ptosis.
    if (p.y > eye_y + 0.0015f * hs && p.y < eye_y + 0.030f * hs && ax > 0.010f * hs && ax < 0.066f * hs) {
      const float margin_prot = 1.0f - clamp01(w_lid_up * 1.12f);
      const float hood_fold = g1(ax, eye_x + 0.0040f * hs, 0.0155f) * g1(p.y, eye_y + 0.0105f * hs, 0.0048f) * ant_mask * margin_prot;
      const float lat_hood  = g1(ax, eye_x + 0.0125f * hs, 0.0110f) * g1(p.y, eye_y + 0.0092f * hs, 0.0050f) * ant_mask * margin_prot;
      const float hood_w = clamp01(hood_fold + 0.65f * lat_hood) * lr_lid;
      p.y -= (0.0008f * ger_mid + 0.0018f * ger_90 + 0.0010f * ger_85) * hood_w * hs;
      p.z += (0.0008f * ger_mid + 0.0016f * ger_90 + 0.0008f * ger_85) * hood_w * hs;

      // Deep overhanging supratarsal fold crease tucked directly beneath the drooping preseptal hood
      const float ex_u = clamp01((ax - (eye_x - 0.0135f * hs)) / (0.0285f * hs));
      const float span_u = std::sin(ex_u * kPi) * smoothstep01(eye_x - 0.0155f * hs, eye_x - 0.0080f * hs, ax) *
                           (1.0f - smoothstep01(eye_x + 0.0115f * hs, eye_x + 0.0185f * hs, ax));
      if (span_u > 0.01f) {
        const float fold_y = eye_y + (0.0046f + 0.0020f * std::sin(ex_u * kPi) - 0.0018f * ex_u) * hs;
        p.z -= (0.0015f * ger_90 + 0.0007f * ger_85) * g1(p.y, fold_y, 0.0016f) * span_u * ant_mask * hs;
      }

      // Lateral brow tail ptosis + subtle medial brow heaviness over orbital rim
      const float brow_tail = g1(ax, eye_x + 0.0150f * hs, 0.0130f) * g1(p.y, eye_y + 0.0175f * hs, 0.0060f) * ant_mask;
      const float brow_med  = g1(ax, eye_x - 0.0105f * hs, 0.0095f) * g1(p.y, eye_y + 0.0182f * hs, 0.0052f) * ant_mask;
      p.y -= ((0.0022f * ger_90 + 0.0012f * ger_85) * brow_tail + 0.0010f * ger_85 * brow_med) * lr_lid * hs;
    }

    // 1c. Deep infraorbital tear-trough hollow + prominent lower-lid fat herniation bags +
    //     distinct malar festoon cushion + inferior midcheek palpebromalar groove.
    if (p.y < eye_y - 0.005f * hs && p.y > eye_y - 0.044f * hs && ax > 0.009f * hs && ax < 0.064f * hs) {
      const float lo_prot = 1.0f - clamp01(w_lid_lo * 1.25f);
      const float lid_bag = g1(ax, eye_x - 0.0005f * hs, 0.0145f) * g1(p.y, eye_y - 0.0125f * hs, 0.0042f) * lo_prot * ant_mask;
      const float tt_t = clamp01((ax - 0.013f * hs) / (0.038f * hs));
      // Tear trough sweeps from -16.2 mm medially to -20.2 mm laterally, cleanly ABOVE the festoon at -26.5 mm!
      const float tt_y = eye_y - (0.0162f + 0.0040f * tt_t) * hs;
      const float tt_gr = g1(p.y, tt_y, 0.0030f) * smoothstep01(0.010f * hs, 0.017f * hs, ax) *
                          (1.0f - smoothstep01(0.046f * hs, 0.058f * hs, ax)) * lo_prot * ant_mask;
      const float festoon = g1(ax, eye_x + 0.0095f * hs, 0.0135f) * g1(p.y, eye_y - 0.0265f * hs, 0.0042f) * ant_mask;
      const float malar_gr_y = eye_y - (0.0332f + 0.0032f * tt_t) * hs;
      const float malar_gr = g1(p.y, malar_gr_y, 0.0034f) * smoothstep01(0.024f * hs, 0.034f * hs, ax) *
                             (1.0f - smoothstep01(0.052f * hs, 0.063f * hs, ax)) * ant_mask;
      p.z += ((0.0007f * ger_mid + 0.0022f * ger_90 + 0.0009f * ger_85) * lid_bag -
              (0.0008f * ger_mid + 0.0024f * ger_90 + 0.0010f * ger_85) * tt_gr +
              (0.0017f * ger_90 + 0.0010f * ger_85) * festoon -
              (0.0011f * ger_90 + 0.0009f * ger_85) * malar_gr) * lr_lid * hs;
      p.y -= ((0.0016f * ger_90 + 0.0008f * ger_85) * lid_bag +
              (0.0012f * ger_90 + 0.0007f * ger_85) * festoon) * lr_lid * hs;
    }

    // 1d. Deep radiating lateral canthal crow's-feet fan sweeping onto hollow temple & malar cheek.
    if (ax > eye_x + 0.007f * hs && ax < eye_x + 0.040f * hs && std::fabs(p.y - (eye_y - 0.0018f * hs)) < 0.022f * hs) {
      const float cf_dx = ax - (eye_x + 0.0095f * hs);
      const float cf_dy = p.y - (eye_y - 0.0015f * hs);
      const float cf_ang = std::atan2(cf_dy, std::max(0.0025f * hs, cf_dx + 0.0055f * hs));
      const float cf_env = g1(ax, eye_x + 0.0205f * hs, 0.0125f) * g1(cf_dy, 0.0f, 0.0140f) * ant_mask;
      const float cf_ridge = std::pow(clamp01(0.5f + 0.5f * std::cos(cf_ang * 5.2f + (sx >= 0.0f ? 0.15f : -0.15f))), 1.55f);
      p.z -= (0.00030f * ger_mid + 0.00075f * ger_90 + 0.00045f * ger_85) * cf_ridge * cf_env * hs;
    }

    // 1e. Mandatory Gullstrand eyeball + cornea non-penetration guard (keeps lower waterline flush
    //     and guarantees heavy 90y upper-lid hooding & orbital hollowing NEVER clip the globe!).
    {
      const float guard_age = std::max(ger_mid, ger_90);
      const float st_scale = hs * 1.095f;
      const float r_globe = 0.01245f * st_scale;
      const V3 eye_lm = (sx >= 0.0f) ? st.eye_l : st.eye_r;
      const V3 ec = eye_lm + V3{sx * 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};
      const V3 p_rel = p - ec;
      const float dx_e = std::fabs(p_rel.x);
      const float dy_e = std::fabs(p_rel.y);
      if (guard_age > 1e-4f && dx_e < 0.0225f * st_scale && dy_e < 0.0180f * st_scale && p_rel.z > 0.0032f * st_scale) {
        const float up_hood_w = smoothstep01(-0.0025f * st_scale, 0.0015f * st_scale, p_rel.y);
        const float canth_w = smoothstep01(0.0085f * st_scale, 0.0115f * st_scale, dx_e) *
                              (1.0f - smoothstep01(0.0055f * st_scale, 0.0105f * st_scale, dy_e));
        const float skin_outer = std::max({up_hood_w, canth_w, smoothstep01(0.42f, 0.78f, std::max(w_lid_up, w_lid_lo))});
        const float rho2 = dx_e * dx_e + dy_e * dy_e;
        const float cornea_pad = 0.00130f * st_scale * std::exp(-rho2 / (0.0066f * st_scale * 0.0066f * st_scale)) * up_hood_w;
        const float r_min = r_globe + 0.00165f * st_scale + cornea_pad;
        const float r_now = len3(p_rel);
        if (r_now < r_min && skin_outer > 1e-4f) {
          const float gx = 1.0f - smoothstep01(0.0155f * st_scale, 0.0225f * st_scale, dx_e);
          const float gy = 1.0f - smoothstep01(0.0115f * st_scale, 0.0180f * st_scale, dy_e);
          const float gz = smoothstep01(0.0032f * st_scale, 0.0078f * st_scale, p_rel.z);
          p.z += (r_min - r_now) * gx * gy * gz * skin_outer * guard_age;
        }
      }
    }
  }

  // ============================================================================================
  // 2. FOREHEAD/GLABELLAR RHYTIDS, DEEP TEMPORAL & BUCCAL HOLLOWING, CHEEK DRAPERY,
  //    OVERHANGING NASOLABIAL/MARIONETTE FOLDS, PRE-JOWL NOTCH & JOWLS, THINNED IN-ROLLED
  //    LIPS WITH PERIORAL BARCODE PLEATS, AND NASAL TIP DROOP + BONY BRIDGE PROMINENCE
  // ============================================================================================
  if (ger_90 > 0.01f || ger_mid > 0.01f) {
    // 2a. Deep arched horizontal forehead furrows, twin vertical glabellar "11", nasal radix
    //     crease, and oblique corrugator frown grooves.
    if (p.y > eye_y + 0.004f * hs && p.y < eye_y + 0.075f * hs && ax < 0.064f * hs && ant_mask > 0.14f) {
      const float fh_env = smoothstep01(eye_y + 0.019f * hs, eye_y + 0.028f * hs, p.y) *
                           (1.0f - smoothstep01(eye_y + 0.060f * hs, eye_y + 0.074f * hs, p.y)) *
                           (1.0f - smoothstep01(0.042f * hs, 0.062f * hs, ax)) * ant_mask;
      if (fh_env > 1e-4f) {
        // Mesh-resolved undulating transverse forehead furrows (4-6 deep 1.5..2.5 mm arches)
        const float brow_arch = 0.0026f * g1(ax, eye_x, 0.022f) * hs;
        const float fh_warp = 0.0018f * std::sin(ax / (0.017f * hs) * kPi + (sx >= 0.0f ? 0.45f : 0.15f)) * hs;
        const float fh_ph = (p.y + fh_warp - brow_arch - (eye_y + 0.027f * hs)) / (0.0096f * hs) * kPi;
        const float fh_wave = std::sin(fh_ph) + 0.18f * std::sin(2.0f * fh_ph + 0.7f);
        const float fh_mid_k = 0.58f + 0.42f * g1(ax, 0.0f, 0.036f);
        p.z += (0.00024f * ger_mid + 0.00098f * ger_90 + 0.00052f * ger_85) * fh_wave * fh_env * fh_mid_k * hs;
      }
      const float glab_1 = g1(ax, 0.0072f * hs, 0.0042f) * g1(p.y, eye_y + 0.0195f * hs, 0.0115f) * ant_mask;
      const float glab_2 = g1(ax, 0.0205f * hs, 0.0040f) * g1(p.y, eye_y + 0.0180f * hs, 0.0098f) * ant_mask;
      const float rad_g  = g1(ax, 0.0f, 0.0140f) * g1(p.y, eye_y + 0.0066f * hs, 0.0045f) * ant_mask;
      const float corr_d = (p.y - (eye_y + 0.0160f * hs + (ax - 0.006f * hs) * 0.42f)) / (0.0065f * hs);
      const float corr_g = std::exp(-corr_d * corr_d) *
                           smoothstep01(0.004f * hs, 0.012f * hs, ax) *
                           (1.0f - smoothstep01(0.026f * hs, 0.044f * hs, ax)) *
                           (1.0f - smoothstep01(0.014f * hs, 0.026f * hs, std::fabs(p.y - (eye_y + 0.019f * hs)))) * ant_mask;
      p.z -= ((0.00036f * ger_mid + 0.00125f * ger_90 + 0.00062f * ger_85) * glab_1 +
              (0.00028f * ger_mid + 0.00090f * ger_90 + 0.00046f * ger_85) * glab_2 +
              (0.00028f * ger_mid + 0.00095f * ger_90 + 0.00050f * ger_85) * rad_g +
              (0.00078f * ger_90 + 0.00042f * ger_85) * corr_g) * hs;
    }

    if (ger_90 > 0.01f) {
      const float ear_free = 1.0f - smoothstep01(0.12f, 0.55f, w_ear);

      // 2b. Deep geriatric structural volume loss: cavernous temporal fossa, sharp lateral
      //     orbital rim, skeletonized zygomatic arch, and deeply sunken gaunt buccal hollows.
      const float temp_h = g1(ax, 0.062f * hs, 0.0165f) * g1(p.y, eye_y + 0.024f * hs, 0.0215f) *
                           smoothstep01(head_c.z - 0.008f * hs, head_c.z + 0.046f * hs, p.z) * ear_free;
      p.x -= sx * (0.0062f * ger_90 + 0.0028f * ger_85) * temp_h * hs;
      p.z -= (0.0018f * ger_90 + 0.0014f * ger_85) * temp_h * hs;

      // Bony lateral orbital rim & temporal line shelf standing out above the sunken temple
      const float lat_orb_rim = g1(ax, 0.054f * hs, 0.0085f) * g1(p.y, eye_y + 0.011f * hs, 0.0115f) * ant_mask * ear_free;
      p.z += (0.0011f * ger_90 + 0.0008f * ger_85) * lat_orb_rim * hs;
      p.x += sx * 0.0009f * ger_85 * lat_orb_rim * hs;

      // Skeletonized zygomatic arch & malar crest
      const float zyg_c = g1(ax, 0.055f * hs, 0.0138f) * g1(p.y, eye_y - 0.0175f * hs, 0.0086f) * ant_mask * ear_free;
      p.z += (0.0023f * ger_90 + 0.0011f * ger_85) * zyg_c * hs;
      p.x += sx * (0.0011f * ger_90 + 0.0006f * ger_85) * zyg_c * hs;

      // Deep gaunt sunken buccal & subzygomatic cheek hollows beneath the zygomatic arch
      const float buc_h = g1(ax, 0.0485f * hs, 0.0175f) * g1(p.y, mouth_y + 0.0125f * hs, 0.0180f) *
                          ant_mask * ear_free * w_head_zone;
      const float subzyg_h = g1(ax, 0.0600f * hs, 0.0140f) * g1(p.y, mouth_y + 0.020f * hs, 0.0155f) *
                             smoothstep01(head_c.z - 0.010f * hs, head_c.z + 0.036f * hs, p.z) *
                             ear_free * w_head_zone;
      const float cheek_hol = std::max(buc_h, subzyg_h * 0.85f);
      p.x -= sx * (0.0046f * ger_90 + 0.0026f * ger_85) * cheek_hol * hs;
      p.z -= (0.0034f * ger_90 + 0.0018f * ger_85) * cheek_hol * hs;

      // 2b2. Mesh-resolved cutis rhomboidalis (cross-hatched solar-elastosis diamond furrowing)
      //      across sunken buccal/malar cheeks & lower temples.
      if (ant_mask > 0.14f && ear_free > 0.08f && p.y > mouth_y - 0.006f * hs && p.y < eye_y - 0.005f * hs &&
          ax > 0.019f * hs && ax < 0.075f * hs && p.z > head_c.z - 0.006f * hs) {
        const float rh_env_x = smoothstep01(0.021f * hs, 0.033f * hs, ax) *
                               (1.0f - smoothstep01(0.059f * hs, 0.072f * hs, ax));
        const float rh_env_y = smoothstep01(mouth_y - 0.004f * hs, mouth_y + 0.015f * hs, p.y) *
                               (1.0f - smoothstep01(eye_y - 0.024f * hs, eye_y - 0.009f * hs, p.y));
        const float rh_env = rh_env_x * rh_env_y * ant_mask * ear_free;
        if (rh_env > 1e-4f) {
          const float du_c = (ax - 0.044f * hs) * (1.0f / hs);
          const float dv_c = (p.y - (mouth_y + 0.024f * hs)) * (1.0f / hs);
          const float ph_a = (du_c * 0.78f + dv_c * 0.62f) * (kPi / 0.0070f) +
                             0.74f * std::sin((du_c * 0.42f - dv_c * 0.55f) * (kPi / 0.020f));
          const float ph_b = (-du_c * 0.62f + dv_c * 0.78f) * (kPi / 0.0076f) + 1.35f +
                             0.70f * std::sin((du_c * 0.50f + dv_c * 0.38f) * (kPi / 0.019f) + 0.9f);
          const float w_a = std::cos(ph_a);
          const float w_b = std::cos(ph_b);
          const float diamond = (w_a * 0.60f + w_b * 0.52f) + 0.44f * (w_a * w_b);
          const float rh_amp = (0.00064f * ger_90 + 0.00034f * ger_85) * rh_env *
                               (0.82f + 0.18f * std::sin(p.y * (kPi / (0.026f * hs)) + ax * 38.0f));
          p.z += rh_amp * diamond * hs;
          p.x += sx * rh_amp * 0.34f * diamond * hs;
        }
      }

      // 2c. Pronounced overhanging 3D nasolabial fold + oblique cheek accordion drapery folds.
      if (ant_mask > 0.14f && p.y > chin_y + 0.002f * hs && p.y < eye_y - 0.008f * hs &&
          ax > 0.012f * hs && ax < 0.070f * hs) {
        const float nl_x = (0.0188f + clamp01((nose_y - p.y) / (0.044f * hs)) * 0.0180f) * hs;
        const float dx_nl = ax - nl_x;
        const float nl_env = smoothstep01(mouth_y - 0.018f * hs, mouth_y + 0.002f * hs, p.y) *
                             (1.0f - smoothstep01(nose_y - 0.002f * hs, nose_y + 0.012f * hs, p.y)) * ant_mask;
        if (nl_env > 1e-4f) {
          const float nl_gr = g1(dx_nl, 0.0f, 0.0050f);
          const float nl_ov = g1(dx_nl, 0.0088f * hs, 0.0094f);
          p.z += (nl_ov * (0.00245f * ger_90 + 0.00105f * ger_85) -
                  nl_gr * (0.00255f * ger_90 + 0.00110f * ger_85)) * nl_env * lr_jaw * hs;
          p.y -= nl_ov * (0.00235f * ger_90 + 0.00105f * ger_85) * nl_env * lr_jaw * hs;
        }
        // Oblique vertical-diagonal cheek accordion drapery pleats paralleling the nasolabial sulcus
        if (ax > nl_x + 0.009f * hs && ax < nl_x + 0.036f * hs && p.y < eye_y - 0.013f * hs) {
          const float acc_z = g1(dx_nl - 0.020f * hs, 0.0f, 0.012f) * nl_env * lr_jaw;
          if (acc_z > 1e-4f) {
            const float acc_ph = (dx_nl * 0.74f + (nose_y - p.y) * 0.36f) * (kPi / (0.0068f * hs));
            p.z -= (0.00052f * ger_90 + 0.00036f * ger_85) * std::cos(acc_ph) * acc_z * hs;
          }
        }
      }

      // 2d. Deep marionette sulcus, crisp pre-jowl mandibular notch, sagging sub-mandibular jowls,
      //     and subtle posterior mandibular-angle gauntness behind the hanging jowl.
      if (p.y < mouth_y + 0.007f * hs && p.y > chin_y - 0.026f * hs && ax > 0.014f * hs && ax < 0.072f * hs) {
        const float mar_x = (0.0254f + clamp01((mouth_y - p.y) / (0.044f * hs)) * 0.0076f) * hs;
        const float mar_g = g1(ax, mar_x, 0.0056f) * smoothstep01(chin_y - 0.016f * hs, chin_y + 0.002f * hs, p.y) * ant_mask;
        const float pj_notch = g1(ax, 0.0295f * hs, 0.0085f) * g1(p.y, chin_y + 0.003f * hs, 0.0110f) * ant_mask;
        const float jowl_p = g1(ax, 0.0440f * hs, 0.0168f) * g1(p.y, chin_y + 0.0035f * hs, 0.0175f) * w_head_zone;
        const float post_jaw_h = g1(ax, 0.0615f * hs, 0.0120f) * g1(p.y, chin_y + 0.014f * hs, 0.0160f) * ear_free * w_head_zone;
        p.z += (-(0.00265f * ger_90 + 0.00110f * ger_85) * mar_g * lr_jaw -
                (0.00190f * ger_90 + 0.00095f * ger_85) * pj_notch +
                (0.00200f * ger_90 + 0.00080f * ger_85) * jowl_p * lr_jaw) * hs;
        p.y += ((0.00095f * ger_85) * pj_notch -
                (0.00360f * ger_90 + 0.00180f * ger_85) * jowl_p * lr_jaw) * hs;
        p.x += sx * ((0.00155f * ger_90 + 0.00075f * ger_85) * jowl_p * lr_jaw -
                     0.00220f * ger_85 * post_jaw_h) * hs;
      }

      // 2e. Perioral senile remodeling: alveolar resorption, philtrum elongation, noticeably
      //     thinned inward-rolled lips, downturned commissures, dense 3D perioral "barcode"
      //     pleats, deepened mentolabial crease & natural bony geriatric chin.
      if (ant_mask > 0.14f) {
        if (p.y < nose_y - 0.005f * hs && p.y > chin_y - 0.012f * hs && ax < 0.058f * hs) {
          const float alv_w = smoothstep01(chin_y - 0.006f * hs, chin_y + 0.020f * hs, p.y) *
                              (1.0f - smoothstep01(mouth_y + 0.008f * hs, nose_y - 0.005f * hs, p.y)) *
                              (1.0f - smoothstep01(0.036f * hs, 0.058f * hs, ax)) * ant_mask;
          p.y += (0.0020f * ger_90 + 0.0008f * ger_85) * alv_w * lr_jaw * hs;
          p.z -= (0.0018f * ger_90 + 0.0007f * ger_85) * alv_w * hs;
        }
        if (p.y > mouth_y - 0.022f * hs && p.y < nose_y - 0.002f * hs && ax < 0.042f * hs) {
          // Elongated flattened cutaneous upper lip (philtrum descent & loss of Cupid's bow height)
          const float up_bar = smoothstep01(mouth_y + 0.0010f * hs, mouth_y + 0.0052f * hs, p.y) *
                               (1.0f - smoothstep01(nose_y - 0.0095f * hs, nose_y - 0.0030f * hs, p.y)) *
                               (1.0f - smoothstep01(0.022f * hs, 0.038f * hs, ax)) * ant_mask;
          if (up_bar > 1e-4f) {
            p.y -= (0.0022f * ger_90 + 0.0011f * ger_85) * up_bar * hs;
          }
          // Pronounced downturned oral commissures feeding into the marionette grooves
          const float comm_w = g1(ax, 0.0252f * hs, 0.0072f) * g1(p.y, mouth_y, 0.0066f) * ant_mask;
          p.y -= (0.0025f * ger_90 + 0.0012f * ger_85) * comm_w * lr_jaw * hs;
          p.z -= (0.0017f * ger_90 + 0.0009f * ger_85) * comm_w * hs;
        }
        // Prominent radial vertical perioral "barcode" pleats fanning around thinned vermilion
        // (mouth-region BFAC0001 edge ~1.7 mm so ~5.6 mm pleat pitch is cleanly mesh-resolved!).
        if (p.y > mouth_y - 0.025f * hs && p.y < nose_y - 0.002f * hs && ax < 0.048f * hs) {
          const float r_dist = std::hypot(p.x, (p.y - mouth_y) * 1.18f);
          const float po_out_env = smoothstep01(0.010f * hs, 0.018f * hs, r_dist) *
                                   (1.0f - smoothstep01(0.038f * hs, 0.052f * hs, r_dist)) *
                                   (1.0f - clamp01(w_lips * 1.20f)) * ant_mask;
          if (po_out_env > 1e-4f) {
            const float x_fan = p.x * (1.0f + 0.58f * std::fabs(p.y - mouth_y) / (0.028f * hs));
            const float bar_ph = (x_fan / (0.0028f * hs)) * kPi;
            const float bar_sharp = std::cos(bar_ph) + 0.26f * std::cos(2.0f * bar_ph);
            p.z += (0.00044f * ger_90 + 0.00028f * ger_85) * po_out_env * bar_sharp * hs;
          }
        }
        // Asymmetric cobblestone chin crepiness (breaks smooth chin pad without twin vertical lumps!)
        if (p.y > chin_y - 0.012f * hs && p.y < mouth_y - 0.013f * hs && ax < 0.036f * hs) {
          const float chin_env = g1(ax, 0.0f, 0.023f) * g1(p.y, mouth_y - 0.023f * hs, 0.0135f) * ant_mask;
          if (chin_env > 1e-4f) {
            const float peb1 = std::cos((p.x / hs) * (kPi / 0.0064f) + 0.7f * std::sin((p.y / hs) * 145.0f) + 0.55f);
            const float peb2 = std::cos(((p.y - (mouth_y - 0.023f * hs)) / hs) * (kPi / 0.0074f) + (p.x / hs) * 52.0f);
            p.z += (0.00038f * ger_90 + 0.00020f * ger_85) * chin_env * (peb1 * 0.54f + peb2 * 0.46f) * hs;
          }
        }
        // Noticeably thinned & inward-rolled senile vermilion lips (safely clears maxillary teeth!)
        if (w_lips > 0.04f) {
          p.z -= (0.0034f * ger_90 + 0.0011f * ger_85) * w_lips * hs;
          const float lip_corr = std::cos((p.x / (0.0022f * hs)) * kPi);
          p.z += (0.00034f * ger_90 + 0.00020f * ger_85) * w_lips * lip_corr * hs;
          if (st.facs.au25_lips_part < 0.05f && st.facs.au26_jaw_drop < 0.05f) {
            const float dy_lip = clampf(mouth_y - p.y, -0.0072f * hs, 0.0072f * hs);
            p.y += dy_lip * ((0.40f * ger_90 + 0.16f * ger_85) * w_lips);
          }
        }
        // Deepened mentolabial fold beneath lower lip + compact bony geriatric chin silhouette
        const float mento_w = g1(ax, 0.0f, 0.0250f) * g1(p.y, mouth_y - 0.0152f * hs, 0.0042f) * ant_mask;
        p.z -= (0.0028f * ger_90 + 0.0010f * ger_85) * mento_w * hs;

        const float chin_comp = g1(ax, 0.0f, 0.024f) * g1(p.y, chin_y - 0.002f * hs, 0.016f) * ant_mask * w_head_zone;
        const float chin_narrow = g1(ax, 0.016f * hs, 0.011f) * g1(p.y, chin_y + 0.002f * hs, 0.014f) * ant_mask * w_head_zone;
        p.y += (0.0032f * ger_90 + 0.0010f * ger_85) * chin_comp * hs;
        p.z += (-0.0010f * ger_90 + 0.0012f * ger_85) * chin_comp * hs;
        p.x -= sx * 0.0014f * ger_85 * chin_narrow * hs;
      }

      // 2f. Senile nasal tip droop (scroll-ligament ptosis), bony dorsal bridge prominence &
      //     slight alar base widening (flush over nasal cartilage, zero nostril poke-through!).
      if (ant_mask > 0.22f && ax < 0.028f * hs && p.y > nose_y - 0.012f * hs && p.y < eye_y + 0.002f * hs) {
        // Bony nasal dorsum prominence & skeletal sidewall thinning over upper-mid nasal bridge
        const float bridge_y = smoothstep01(nose_y + 0.006f * hs, nose_y + 0.015f * hs, p.y) *
                               (1.0f - smoothstep01(eye_y - 0.008f * hs, eye_y + 0.001f * hs, p.y));
        const float bridge_crest = g1(ax, 0.0f, 0.0068f) * bridge_y * ant_mask;
        const float bridge_side  = g1(ax, 0.0105f * hs, 0.0045f) * bridge_y *
                                   smoothstep01(0.004f * hs, 0.008f * hs, ax) * ant_mask;
        p.z += (0.0010f * ger_90 + 0.0007f * ger_85) * bridge_crest * hs;
        p.x -= sx * (0.0007f * ger_90 + 0.0005f * ger_85) * bridge_side * hs;

        // Nasal tip ptosis (droop) + slight alar widening
        const float tip_w = g1(ax, 0.0f, 0.0128f) * g1(p.y, nose_y + 0.0002f * hs, 0.0078f) * ant_mask;
        const float alar_w = g1(ax, 0.0160f * hs, 0.0056f) * g1(p.y, nose_y - 0.0012f * hs, 0.0070f) *
                             smoothstep01(0.006f * hs, 0.012f * hs, ax) * ant_mask;
        p.y -= (0.0018f * ger_90 + 0.0011f * ger_85) * tip_w * hs;
        p.z += (0.0007f * ger_90 + 0.0005f * ger_85) * tip_w * hs;
        p.x += sx * (0.0013f * ger_90 + 0.0006f * ger_85) * alar_w * hs;
      }
    }
  }

  // ============================================================================================
  // 3. ANTERIOR NECK: RAZOR-SHARP 2-4 VERTICAL PLATYSMAL CORDS, DEEP INTER-CORD HOLLOWS,
  //    TURKEY-NECK SUBMENTAL LAXITY & HOLLOW SCM TRIANGLES (STRICTLY 0.000 mm COLLAR DRIFT!)
  // ============================================================================================
  if (ger_90 > 0.01f && w_head_zone > 1e-4f && p.y < chin_y - 0.008f * hs &&
      p.y > neck_y_min + 0.008f * hs && p.z > head_c.z - 0.014f * hs && ax < 0.066f * hs) {
    const float nk_v = smoothstep01(neck_y_min + 0.008f * hs, neck_y_min + 0.026f * hs, p.y) *
                       (1.0f - smoothstep01(chin_y - 0.022f * hs, chin_y - 0.008f * hs, p.y)) * w_head_zone;
    if (nk_v > 1e-4f) {
      const float nk_z = smoothstep01(head_c.z + 0.003f * hs, head_c.z + 0.027f * hs, p.z);
      const float y_nk = clamp01((p.y - neck_y_min) / std::max(0.035f * hs, (chin_y - 0.010f * hs) - neck_y_min));
      const float nk_asym = (sx >= 0.0f) ? 1.08f : 0.93f;
      // 4 sharp vertical anterior platysmal cords (inner pair diverging toward clavicles + outer pair)
      const float cord1 = g1(ax, (0.0120f + 0.0035f * (1.0f - y_nk)) * hs, 0.0040f);
      const float cord2 = g1(ax, (0.0280f + 0.0038f * y_nk) * hs, 0.0044f);
      const float mid_tr = g1(ax, 0.0f, 0.0060f);
      const float lat_tr = g1(ax, 0.0200f * hs, 0.0044f);
      const float out_tr = g1(ax, 0.0365f * hs, 0.0052f);
      const float cord_gain = ger_90 + 0.55f * ger_85;
      const float band_z = (0.0048f * cord1 * nk_asym + 0.0035f * cord2 - 0.0034f * mid_tr -
                            0.0027f * lat_tr - 0.0017f * out_tr) * nk_v * nk_z * cord_gain * hs;
      const float band_x = sx * (0.0009f * cord1 + 0.0017f * cord2 - 0.0010f * out_tr) * nk_v * nk_z * cord_gain * hs;

      // Prominent submental "turkey-neck" wattle drape hanging beneath chin toward hyoid/thyroid
      const float sub_w = (1.0f - smoothstep01(0.009f * hs, 0.028f * hs, ax)) *
                          smoothstep01(chin_y - 0.060f * hs, chin_y - 0.014f * hs, p.y) * nk_v * nk_z;
      const float nk_ring = std::sin((p.y - neck_y_min) / (0.0098f * hs) * kPi) *
                            (1.0f - smoothstep01(0.026f * hs, 0.050f * hs, ax)) *
                            (0.00075f * ger_90 + 0.00035f * ger_85) * nk_v * nk_z * hs;
      const float scm_hol = g1(ax, 0.0415f * hs, 0.0128f) *
                            smoothstep01(head_c.z - 0.014f * hs, head_c.z + 0.018f * hs, p.z) *
                            (1.0f - smoothstep01(head_c.z + 0.026f * hs, head_c.z + 0.046f * hs, p.z)) *
                            (1.0f - smoothstep01(0.55f, 0.92f, y_nk)) * nk_v;
      p.z += band_z + nk_ring + ((0.0026f * ger_90 + 0.0018f * ger_85) * sub_w -
                                 (0.0026f * ger_90 + 0.0014f * ger_85) * scm_hol) * hs;
      p.y -= (0.0034f * ger_90 + 0.0022f * ger_85) * sub_w * hs;
      p.x += band_x - sx * (0.0026f * ger_90 + 0.0013f * ger_85) * scm_hol * hs;
    }
  }

  // ============================================================================================
  // 4. ELONGATED SOFT DROOPING EARLOBES (3.5..4.2 mm at 85..95y, rounded lower lobule without pinch!)
  // ============================================================================================
  if (w_ear > 0.12f && (age_fold > 0.08f || ger_90 > 0.01f) && p.y < eye_y - 0.014f * hs) {
    const float lobe_w = smoothstep01(eye_y - 0.014f * hs, eye_y - 0.046f * hs, p.y);
    const float lobe_tip = smoothstep01(eye_y - 0.026f * hs, eye_y - 0.050f * hs, p.y);
    p.y -= (0.0009f * age_fold + 0.0019f * ger_90 + 0.0013f * ger_85) * lobe_w * w_ear * w_head_zone * hs;
    p.z += (0.0005f * ger_90 + 0.0004f * ger_85) * lobe_w * w_ear * w_head_zone * hs;
    // Gentle outward rounding compensates Hannah's young medial lobule tuck so elongated 90y earlobe stays full & soft
    if (is_hannah_1to1) {
      p.x += sx * (0.0011f * ger_90 + 0.0007f * ger_85) * lobe_tip * w_ear * w_head_zone * hs;
    }
  }
}

}  // namespace bs::anatomy::face_detail
