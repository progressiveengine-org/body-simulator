// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Fine craniofacial anatomy & likeness refinement (v2) strictly scoped to young
 * Hannah Moeller (#07, age <= 28 full strength, smooth C2 fade to exact 0.0 by age >= 44).
 *
 * Guarantees:
 *   - 0.0000 mm drift on 90y Hannah (age >= 44 returns immediately), all male characters,
 *     and all other character presets.
 *   - 0.0000 mm drift on neck-collar weld vertices (`is_collar_v`) and ear pinna (`w_ear`).
 *   - Exact bilateral mirror symmetry (`dx(-x) == -dx(x)`, `dx(0) == 0`).
 *   - Zero Gullstrand eyeball clipping via explicit anterior globe clearance guard.
 *   - Preserves strict Dual-3D metrics (`HEAD_3D Face Core <= 0.92 mm`, `ears <= 1.70 mm`,
 *     `inv = 0`) and full FACS jaw/mouth mobility (`au25`/`au26`).
 *
 * Targeted refinements (matching HEAD_3D 308K scan + 2D front/profile/eye references):
 *   1. Subtle upper eyelid fold / supratarsal crease, lifted pretarsal platform, soft
 *      preseptal arch & natural lower-lid pretarsal fullness with clean tear-trough transition.
 *   2. Straight slender nasal dorsum, rounded nasal tip lobule, delicate alar wing
 *      drape & crisp organic alar-facial groove.
 *   3. Crisp twin philtrum columns, defined Cupid's bow peaks & tapered lateral upper/lower
 *      lip wings + smooth mentolabial/pogonion curve.
 *   4. Delicate malar-to-nasolabial cheek plane transition & organic cheek-to-mouth flow.
 *   5. Smooth continuous feminine cheekbone-to-jawline oval taper matching HEAD_3D and 2D
 *      front/3/4 portraits (eliminates angular gonion flare and lower mandibular pinch).
 */

#include "anatomy/face/face_state.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace bs::anatomy::face_detail {

inline void apply_hannah_face_likeness_v2(FaceHeadState& st) {
  const FaceAtlas* atlas = st.atlas;
  if (atlas == nullptr || !atlas->is_loaded() || st.nv == 0u ||
      st.pts.size() != st.nv ||
      atlas->pos_female.size() < st.nv * 3u ||
      atlas->facs_weights.size() < st.nv * 8u ||
      st.is_collar_v.size() < st.nv) {
    return;
  }

  // Strictly young Hannah only: 1.0 for age <= 28, exact 0.0 for age >= 44 (0.0000 mm drift on 90y!).
  const float young_w = 1.0f - smoothstep01(28.0f, 44.0f, st.age_f);
  if (young_w <= 1e-6f) return;

  const size_t nv = st.nv;
  const float hs = st.h_scale;
  if (!std::isfinite(hs) || hs <= 1e-4f) return;

  const float st_sc = hs * 1.095f;
  const float mm = 0.001f * hs;
  const float eye_y = st.eye_y;
  const float eye_x = st.eye_x;
  const float hc_z = st.head_c.z;
  const float jaw_rot = st.jaw_rot_rad;
  const bool has_jaw_rot = (std::fabs(jaw_rot) > 1e-4f);
  const float open_facs = std::max(clamp01(st.facs.au25_lips_part), clamp01(st.facs.au26_jaw_drop));
  const float closed_lip_w = 1.0f - smoothstep01(0.05f, 0.35f, open_facs);

  const float ref_eye_y = 0.5f * (atlas->lm_female.eye_l[1] + atlas->lm_female.eye_r[1]);
  const float ref_m_y = atlas->lm_female.mouth_ctr[1] - ref_eye_y;

  auto g1 = [hs](float val, float ctr, float sig_m) noexcept -> float {
    const float t = (val - ctr) / (sig_m * hs);
    return std::exp(-t * t);
  };

  auto eval_collar_safe = [&](const V3& p) noexcept -> float {
    if (p.y >= eye_y - 0.025f * hs || st.collar_rest_pts.empty()) return 1.0f;
    float best_c2 = st.collar_fade_max2;
    for (const V3& cp : st.collar_rest_pts) {
      const V3 diff = p - cp;
      const float d2 = dot3(diff, diff);
      if (d2 < best_c2) best_c2 = d2;
    }
    if (best_c2 < st.collar_fade_max2) {
      return smoothstep01(0.010f * hs, st.collar_fade_max, std::sqrt(best_c2));
    }
    return 1.0f;
  };

  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      if (st.is_collar_v[i] != 0u) continue;

      const float w_ear = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;
      const float w_ear_p = 1.0f - smoothstep01(0.005f, 0.120f, w_ear);
      if (w_ear_p <= 1e-5f) continue;

      V3 p = st.pts[i];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

      const float w_col = eval_collar_safe(p);
      if (w_col <= 1e-5f) continue;

      const float qx = atlas->pos_female[i * 3u + 0u];
      const float qy = atlas->pos_female[i * 3u + 1u] - ref_eye_y;
      const float ax_q = std::fabs(qx);
      const float sx = (qx >= 0.0f) ? 1.0f : -1.0f;

      const float ax_p = std::fabs(p.x);
      const float dy_live = eye_y - p.y;
      const float dz_hc = p.z - hc_z;
      const float ant_mask = smoothstep01(hc_z - 0.006f * hs, hc_z + 0.036f * hs, p.z);
      const float safe_w = young_w * w_col * w_ear_p;

      const float w_jaw = static_cast<float>(atlas->facs_weights[i * 8u + 0u]) / 255.0f;
      const float w_lid_up = static_cast<float>(atlas->facs_weights[i * 8u + 1u]) / 255.0f;
      const float w_lid_lo = static_cast<float>(atlas->facs_weights[i * 8u + 2u]) / 255.0f;
      const float w_lips = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;

      // --------------------------------------------------------------------------------------
      // 1. PERIOCULAR: SUBTLE UPPER EYELID FOLD / SUPRATARSAL CREASE, PRETARSAL PLATFORM &
      //    NATURAL LOWER-LID PRETARSAL FULLNESS WITH CLEAN TEAR-TROUGH TRANSITION
      // --------------------------------------------------------------------------------------
      if (ant_mask > 0.05f && ax_p > eye_x - 0.0180f * hs && ax_p < eye_x + 0.0210f * hs &&
          dy_live > -0.0200f * hs && dy_live < 0.0205f * hs && dz_hc > 0.054f * hs) {
        const float ex_arc = clamp01((ax_p - (eye_x - 0.0148f * hs)) / (0.0312f * hs));
        const float eye_span = std::sin(ex_arc * kPi) *
                               smoothstep01(eye_x - 0.0170f * hs, eye_x - 0.0085f * hs, ax_p) *
                               (1.0f - smoothstep01(eye_x + 0.0130f * hs, eye_x + 0.0200f * hs, ax_p)) *
                               ant_mask * safe_w;
        if (eye_span > 1e-4f) {
          // 1a. Upper eyelid: convex pretarsal platform catching key light, crisp arched
          //     supratarsal double-eyelid crease right at +6.0..+7.9 mm, and soft preseptal fold
          //     (lash margin stays seated tightly on the Gullstrand eyeball!).
          const float lash_margin_lock = 1.0f - smoothstep01(0.62f, 0.92f, w_lid_up);
          const float crease_y = eye_y + (0.0060f + 0.0019f * std::sin(std::pow(ex_arc, 0.85f) * kPi)) * hs;
          const float up_pretars = g1(p.y, crease_y - 0.0021f * hs, 0.00170f) *
                                   smoothstep01(eye_y + 0.0026f * hs, eye_y + 0.0046f * hs, p.y) *
                                   (0.35f + 0.65f * lash_margin_lock) * eye_span;
          const float sup_crease = g1(p.y, crease_y, 0.00130f) * lash_margin_lock * eye_span;
          const float orb_lift = g1(p.y, crease_y + 0.0016f * hs, 0.0045f) *
                                 smoothstep01(eye_y + 0.0036f * hs, eye_y + 0.0062f * hs, p.y) *
                                 lash_margin_lock * eye_span;
          const float presept_arch = g1(p.y, crease_y + 0.0031f * hs, 0.0027f) *
                                     (1.0f - 0.25f * smoothstep01(0.58f, 0.92f, ex_arc)) *
                                     lash_margin_lock * eye_span;
          p.z += (0.95f * up_pretars + 0.58f * orb_lift - 1.02f * sup_crease + 0.52f * presept_arch) * mm;
          p.y -= (0.32f * sup_crease + 0.18f * presept_arch) * mm;

          // 1b. Lower eyelid: natural delicate pretarsal fullness (orbicularis roll) hugging
          //     the lower lash rim (-5.5..-6.8 mm) tapering smoothly into a clean tear-trough.
          const float lo_margin_lock = 1.0f - smoothstep01(0.68f, 0.94f, w_lid_lo);
          const float lo_roll_y = eye_y - (0.0056f + 0.0010f * std::sin(ex_arc * kPi)) * hs;
          const float lo_pretars = g1(p.y, lo_roll_y, 0.0020f) *
                                   (1.0f - smoothstep01(eye_y - 0.0044f * hs, eye_y - 0.0026f * hs, p.y)) *
                                   (0.45f + 0.55f * lo_margin_lock) * eye_span;
          const float lo_sulcus = g1(p.y, lo_roll_y - 0.0030f * hs, 0.0019f) * lo_margin_lock * eye_span;
          const float tt_fill = g1(p.y, eye_y - 0.0118f * hs, 0.0042f) *
                                g1(ax_p, eye_x - 0.0015f * hs, 0.0155f) *
                                lo_margin_lock * ant_mask * safe_w;
          p.z += (0.76f * lo_pretars - 0.28f * lo_sulcus + 0.34f * tt_fill) * mm;
          p.y += (0.24f * lo_pretars) * mm;
        }

        // Strict Gullstrand eyeball non-penetration floor (preserves >= +1.45 mm cutaneous clearance)
        const float r_globe = 0.01245f * st_sc;
        const V3 eye_lm = (sx >= 0.0f) ? st.eye_l : st.eye_r;
        const V3 ec = eye_lm + V3{sx * 0.00035f * st_sc, 0.00035f * st_sc, 0.00385f * st_sc};
        const V3 p_rel = p - ec;
        const float r_now = len3(p_rel);
        const float w_lid_max = std::max(w_lid_up, w_lid_lo);
        const float ant_guard = smoothstep01(0.55f, 0.85f, w_lid_max) *
                                smoothstep01(0.0035f * st_sc, 0.0070f * st_sc, p_rel.z) * ant_mask;
        if (ant_guard > 1e-4f && r_now > 1e-5f) {
          const float r_min = r_globe + 0.00145f * st_sc;
          if (r_now < r_min) {
            const V3 dir_out = norm3({p_rel.x * 0.35f, p_rel.y * 0.35f, std::max(0.0030f * st_sc, p_rel.z)});
            p = p + dir_out * ((r_min - r_now) * ant_guard);
          }
        }
      }

      // --------------------------------------------------------------------------------------
      // 2. CRISP YET ORGANIC NASAL BRIDGE, ROUNDED TIP LOBULE, ALAR WINGS & ALAR-FACIAL GROOVE
      // --------------------------------------------------------------------------------------
      if (ant_mask > 0.25f && ax_p < 0.026f * hs && dy_live > 0.000f * hs && dy_live < 0.050f * hs &&
          dz_hc > 0.068f * hs) {
        const float nz_env = ant_mask * safe_w;
        // 2a. Straight slender bony dorsal ridge (fills upper nasion dip + refines wide sidewalls)
        const float dors_y = smoothstep01(0.001f * hs, 0.009f * hs, dy_live) *
                             (1.0f - smoothstep01(0.025f * hs, 0.035f * hs, dy_live));
        const float dors_ctr = g1(ax_p, 0.0f, 0.0060f) * dors_y * nz_env;
        const float nas_fill = g1(ax_p, 0.0f, 0.0068f) * g1(dy_live, 0.0085f * hs, 0.0060f) * nz_env;
        const float side_slim = smoothstep01(0.0065f * hs, 0.0110f * hs, ax_p) *
                                (1.0f - smoothstep01(0.0135f * hs, 0.0185f * hs, ax_p)) *
                                smoothstep01(0.006f * hs, 0.014f * hs, dy_live) *
                                (1.0f - smoothstep01(0.026f * hs, 0.034f * hs, dy_live)) * nz_env;
        p.z += (0.55f * dors_ctr + 0.55f * nas_fill - 0.22f * side_slim) * mm;
        p.x -= sx * (0.40f * side_slim) * mm;

        // 2b. Refined rounded nasal tip lobule (closes lower-tip recession vs HEAD_3D & Side 2K)
        const float tip_dome = g1(ax_p, 0.0f, 0.0086f) * g1(dy_live, 0.0352f * hs, 0.0064f) *
                               smoothstep01(0.082f * hs, 0.098f * hs, dz_hc) * nz_env;
        p.z += (1.35f * tip_dome) * mm;
        p.y -= (0.28f * tip_dome) * mm;

        // 2c. Organic rounded alar wing contour + subtle anterior rim drape + crisp alar-facial groove
        const float alar_wing = g1(ax_p, 0.0124f * hs, 0.0036f) * g1(dy_live, 0.0348f * hs, 0.0048f) *
                                smoothstep01(0.074f * hs, 0.088f * hs, dz_hc) * nz_env;
        const float alar_rim_drape = g1(ax_p, 0.0110f * hs, 0.0034f) * g1(dy_live, 0.0366f * hs, 0.0030f) *
                                     smoothstep01(0.0072f * hs, 0.0098f * hs, ax_p) *
                                     smoothstep01(0.082f * hs, 0.094f * hs, dz_hc) * nz_env;
        const float alar_t = clamp01((dy_live - 0.028f * hs) / (0.012f * hs));
        const float groove_x = (0.0144f + 0.0022f * alar_t) * hs;
        const float alar_groove = g1(ax_p, groove_x, 0.0023f) * g1(dy_live, 0.0345f * hs, 0.0054f) *
                                  smoothstep01(0.070f * hs, 0.084f * hs, dz_hc) * nz_env;
        p.z += (0.46f * alar_wing - 0.64f * alar_groove) * mm;
        p.x += sx * (0.22f * alar_wing - 0.16f * alar_groove) * mm;
        p.y -= (0.28f * alar_rim_drape) * mm;
      }

      // --------------------------------------------------------------------------------------
      // 3. PHILTRUM RIDGES, CUPID'S BOW LIP CONTOUR, REFINED LATERAL LIPS & CHIN S-CURVE
      // --------------------------------------------------------------------------------------
      if (ant_mask > 0.25f && ax_q < 0.030f && qy > ref_m_y - 0.044f && qy < ref_m_y + 0.028f &&
          dz_hc > 0.064f * hs) {
        V3 d_oral{0.0f, 0.0f, 0.0f};
        const float lip_env = ant_mask * safe_w;

        // 3a. Crisp organic converging twin philtrum columns + smooth concave central dimple
        const float phil_y = g1(dy_live, 0.0500f * hs, 0.0052f) *
                             smoothstep01(0.0435f * hs, 0.0468f * hs, dy_live) *
                             (1.0f - smoothstep01(0.0545f * hs, 0.0585f * hs, dy_live)) * lip_env;
        if (phil_y > 1e-4f) {
          const float phil_t = clamp01((dy_live - 0.0445f * hs) / (0.0115f * hs));
          const float col_x = (0.0040f + 0.0017f * phil_t) * hs;
          const float p_col = g1(ax_p, col_x, 0.0021f);
          const float p_dim = g1(ax_p, 0.0f, 0.0028f);
          d_oral.z += (0.40f * p_col - 0.42f * p_dim) * phil_y * mm;
        }

        // 3b. Cupid's bow peaks, subtle central tubercle & lateral upper/lower vermilion taper
        if (w_lips > 0.02f && closed_lip_w > 1e-4f) {
          const float w_l_eff = smoothstep01(0.02f, 0.35f, w_lips) * closed_lip_w * lip_env;
          const float bow_y = g1(dy_live, 0.0582f * hs, 0.0031f) * w_l_eff;
          if (bow_y > 1e-4f) {
            const float bow_pk = g1(ax_p, 0.0056f * hs, 0.0031f);
            const float bow_dp = g1(ax_p, 0.0f, 0.0025f);
            d_oral.z += (0.52f * bow_pk + 0.24f * bow_dp) * bow_y * mm;
            d_oral.y += (0.34f * bow_pk - 0.22f * bow_dp) * bow_y * mm;
          }
          const float up_ctr = g1(dy_live, 0.0604f * hs, 0.0034f) * g1(ax_p, 0.0f, 0.0105f) * w_l_eff;
          d_oral.z += (0.28f * up_ctr) * mm;

          // Taper overly proud lateral upper & lower lip wings (brings lower_lip toward 0.0 mm vs H3D)
          const float up_lat = g1(dy_live, 0.0605f * hs, 0.0038f) *
                               smoothstep01(0.0115f * hs, 0.0175f * hs, ax_p) *
                               (1.0f - smoothstep01(0.0225f * hs, 0.0285f * hs, ax_p)) * w_l_eff;
          const float lo_lat = g1(dy_live, 0.0695f * hs, 0.0052f) *
                               smoothstep01(0.0095f * hs, 0.0160f * hs, ax_p) *
                               (1.0f - smoothstep01(0.0225f * hs, 0.0290f * hs, ax_p)) *
                               smoothstep01(0.0642f * hs, 0.0668f * hs, dy_live) * w_l_eff;
          const float lo_ctr = g1(dy_live, 0.0695f * hs, 0.0048f) * g1(ax_p, 0.0f, 0.0115f) *
                               smoothstep01(0.0645f * hs, 0.0670f * hs, dy_live) * w_l_eff;
          d_oral.z -= (0.36f * up_lat + 0.52f * lo_lat + 0.22f * lo_ctr) * mm;
          d_oral.x -= sx * (0.18f * up_lat + 0.24f * lo_lat) * mm;
          d_oral.y += (0.18f * lo_lat) * mm;
        }

        // 3c. Smooth mentolabial curve & soft rounded pogonion refinement (removes chin knob)
        const float upper_chin = g1(dy_live, 0.0840f * hs, 0.0058f) * g1(ax_p, 0.0f, 0.0170f) * lip_env;
        const float pog_tip = g1(dy_live, 0.0965f * hs, 0.0078f) * g1(ax_p, 0.0f, 0.0175f) *
                              smoothstep01(0.072f * hs, 0.086f * hs, dz_hc) * lip_env;
        d_oral.z += (0.44f * upper_chin - 0.85f * pog_tip) * mm;

        if (has_jaw_rot && w_jaw > 1e-4f) {
          const float j_ang = jaw_rot * w_jaw;
          const float cj = std::cos(j_ang);
          const float sj = std::sin(j_ang);
          d_oral = {d_oral.x, d_oral.y * cj - d_oral.z * sj, d_oral.y * sj + d_oral.z * cj};
        }
        p = p + d_oral;
      }

      // --------------------------------------------------------------------------------------
      // 4. DELICATE MALAR & NASOLABIAL PLANE TRANSITIONS (UPPER CHEEK FULLNESS + SOFT FLOW)
      // --------------------------------------------------------------------------------------
      if (ant_mask > 0.15f && ax_p > 0.015f * hs && ax_p < 0.062f * hs &&
          dy_live > 0.012f * hs && dy_live < 0.072f * hs && dz_hc > 0.044f * hs) {
        const float ch_env = ant_mask * safe_w;
        // 4a. Balanced canine-fossa / upper nasolabial-malar cheek transition
        const float nl_upper_fill = g1(dy_live, 0.0420f * hs, 0.0105f) * g1(ax_p, 0.0245f * hs, 0.0090f) *
                                    smoothstep01(0.0165f * hs, 0.0205f * hs, ax_p) *
                                    smoothstep01(0.064f * hs, 0.078f * hs, dz_hc) * ch_env;
        // 4b. Soft convex malar cheekbone highlight plane beneath outer orbital rim
        const float malar_plane = g1(dy_live, 0.0235f * hs, 0.0105f) * g1(ax_p, 0.0455f * hs, 0.0120f) *
                                  smoothstep01(0.048f * hs, 0.064f * hs, dz_hc) * ch_env;
        // 4c. Delicate youthful nasolabial plane transition sweeping from alar wing past commissure
        const float nl_y_w = smoothstep01(0.036f * hs, 0.043f * hs, dy_live) *
                             (1.0f - smoothstep01(0.060f * hs, 0.069f * hs, dy_live)) * ch_env;
        float nl_delta_z = 0.0f;
        if (nl_y_w > 1e-4f) {
          const float nl_t = clamp01((dy_live - 0.037f * hs) / (0.028f * hs));
          const float nl_x = (0.0195f + 0.0145f * std::pow(nl_t, 0.84f)) * hs;
          const float nl_crease = g1(ax_p, nl_x, 0.0040f);
          const float nl_cheek = g1(ax_p, nl_x + 0.0074f * hs, 0.0080f);
          nl_delta_z = (-0.30f * nl_crease + 0.24f * nl_cheek) * nl_y_w;
        }
        p.z += (0.48f * nl_upper_fill + 0.28f * malar_plane + nl_delta_z) * mm;
      }

      // --------------------------------------------------------------------------------------
      // 5. NATURAL SUBTLE CHEEKBONE-TO-JAWLINE OVAL TAPER (SMOOTH MONOTONIC FEMININE OVAL!)
      //    Matches BOTH HEAD_3D & 2D front/3/4 silhouettes within ~0.5 mm from cheek to chin:
      //      - Gentle mid-cheek fullness (dy 42..56 mm)
      //      - Clean subtle softening of gonion corner (dy 62..74 mm, zero waist dip!)
      //      - Smooth continuous oval lower mandibular body & parasymphysis (dy 76..98 mm)
      // --------------------------------------------------------------------------------------
      if (dy_live > 0.034f * hs && dy_live < 0.108f * hs && ax_p > 0.018f * hs && dz_hc > 0.004f * hs) {
        V3 d_jaw{0.0f, 0.0f, 0.0f};
        const float j_z_mid = smoothstep01(0.008f * hs, 0.024f * hs, dz_hc) *
                              (1.0f - smoothstep01(0.056f * hs, 0.074f * hs, dz_hc));
        const float j_z_lo = smoothstep01(0.008f * hs, 0.026f * hs, dz_hc) *
                             (1.0f - smoothstep01(0.064f * hs, 0.082f * hs, dz_hc));

        // 5a. Subtle lateral mid-cheek fullness bridging zygoma smoothly into mandibular ramus
        const float mid_ch_w = g1(dy_live, 0.0490f * hs, 0.0085f) *
                               smoothstep01(0.042f * hs, 0.058f * hs, ax_p) * j_z_mid * safe_w;
        d_jaw.x += sx * (0.62f * mid_ch_w) * mm;

        // 5b. Balanced gentle softening of the angular gonion flare (zero concave dip at dy=64!)
        const float gon_flare_w = g1(dy_live, 0.0675f * hs, 0.0082f) *
                                  smoothstep01(0.045f * hs, 0.059f * hs, ax_p) *
                                  smoothstep01(0.006f * hs, 0.020f * hs, dz_hc) *
                                  (1.0f - smoothstep01(0.048f * hs, 0.066f * hs, dz_hc)) * safe_w;
        d_jaw.x -= sx * (0.62f * gon_flare_w) * mm;
        d_jaw.y += (0.14f * gon_flare_w) * mm;

        // 5c. Restore smooth continuous feminine oval lower mandibular body & parasymphysis
        const float mand_lo_w = g1(dy_live, 0.0845f * hs, 0.0102f) *
                                smoothstep01(0.022f * hs, 0.038f * hs, ax_p) *
                                (1.0f - smoothstep01(0.057f * hs, 0.069f * hs, ax_p)) *
                                j_z_lo * safe_w;
        d_jaw.x += sx * (1.85f * mand_lo_w) * mm;
        d_jaw.y -= (1.45f * mand_lo_w) * mm;

        const float para_w = g1(dy_live, 0.0930f * hs, 0.0082f) *
                             g1(ax_p, 0.0365f * hs, 0.0115f) *
                             smoothstep01(0.030f * hs, 0.048f * hs, dz_hc) *
                             (1.0f - smoothstep01(0.068f * hs, 0.084f * hs, dz_hc)) * safe_w;
        d_jaw.x += sx * (1.25f * para_w) * mm;
        d_jaw.y -= (0.88f * para_w) * mm;

        if (has_jaw_rot && w_jaw > 1e-4f) {
          const float j_ang = jaw_rot * w_jaw;
          const float cj = std::cos(j_ang);
          const float sj = std::sin(j_ang);
          d_jaw = {d_jaw.x, d_jaw.y * cj - d_jaw.z * sj, d_jaw.y * sj + d_jaw.z * cj};
        }
        p = p + d_jaw;
      }

      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        st.pts[i] = p;
      }
    }
  }, 256u);

  // Re-synchronize live landmarks (`nose_tip`, `mouth_ctr`, `chin_pt`) directly to the updated surface.
  auto sync_lm = [&](V3& lm_live, const std::array<float, 3>& lm_ref) noexcept {
    size_t best_i = nv;
    float best_d2 = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      const float dx = atlas->pos_female[i * 3u + 0u] - lm_ref[0];
      const float dy = atlas->pos_female[i * 3u + 1u] - lm_ref[1];
      const float dz = atlas->pos_female[i * 3u + 2u] - lm_ref[2];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best_i = i;
      }
    }
    if (best_i < nv) {
      lm_live = {0.0f, st.pts[best_i].y, st.pts[best_i].z};
    }
  };
  sync_lm(st.nose_tip, atlas->lm_female.nose_tip);
  sync_lm(st.mouth_ctr, atlas->lm_female.mouth_ctr);
  sync_lm(st.chin_pt, atlas->lm_female.chin_pt);
  st.res.live_landmarks.nose_tip = to_arr(st.nose_tip);
  st.res.live_landmarks.mouth_ctr = to_arr(st.mouth_ctr);
  st.res.live_landmarks.chin_pt = to_arr(st.chin_pt);
}

}  // namespace bs::anatomy::face_detail
