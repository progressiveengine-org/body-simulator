// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Character-specific sub-millimeter 1:1 hero craniofacial sculpts (Hannah Moeller #07
 * and Kira Neumann #29) factored out of `face_morph_and_aging.cpp` so both modules stay
 * compact while preserving exact vertex-level numerics (`morph=1, rig=1`).
 */
#include "anatomy/face/craniofacial_parametric.h"
#include "anatomy/face/face_state.h"

namespace bs::anatomy::face_detail {

namespace {

/// Pure C2 diffeomorphic spherical-globe eyelid contact seat and monotonic lower-waterline
/// shelf tilt (morph=1, rig=1). Pulls detached periocular eyelid skin cleanly back onto the
/// Gullstrand eyeball sphere (R_globe) while preserving front 2D fissure X/Y silhouettes,
/// smooth lateral canthal posterior wrap, upper-over-lower lateral overlap, and zero drift
/// on SmoothCheek / SmoothForeheadTemple realism zones.
void apply_periocular_globe_seat_c2(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ant_mask,
    float w_lid_up,
    float w_lid_lo,
    float center_pull_up_mm,
    float center_pull_lo_mm,
    float lat_pull_mm,
    float med_pull_mm,
    float shelf_tilt_mm,
    bool smooth_lat_canth = false) noexcept {
  const float h_scale = st.h_scale;
  const float st_scale = h_scale * 1.095f;
  const float r_globe = 0.01245f * st_scale;
  const V3 eye_lm = (sx >= 0.0f) ? st.eye_l : st.eye_r;
  const V3 ec = eye_lm + V3{sx * 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};

  const float dx_e = (p.x - ec.x) * sx;
  const float dy_e = p.y - ec.y;
  const float dz_e = p.z - ec.z;
  const float max_dx_lim = smooth_lat_canth ? (0.0320f * st_scale) : (0.0215f * st_scale);
  const float max_dy_lim = smooth_lat_canth ? (0.0240f * st_scale) : (0.0180f * st_scale);
  const float min_dz_lim = smooth_lat_canth ? (-0.0040f * st_scale) : (0.0015f * st_scale);
  if (std::fabs(dx_e) > max_dx_lim || std::fabs(dy_e) > max_dy_lim ||
      dz_e < min_dz_lim || ant_mask <= 0.02f) {
    return;
  }

  float wx_orb = 0.0f;
  float wy_orb = 0.0f;
  float wz_orb = 0.0f;
  if (smooth_lat_canth) {
    // Broad C2 lateral & inferior feathering into the malar cheek (eliminates vertical step directly below outer canthus!)
    wx_orb = (dx_e >= 0.0f)
                 ? (1.0f - smoothstep01(0.0095f * st_scale, 0.0295f * st_scale, dx_e))
                 : (1.0f - smoothstep01(0.0130f * st_scale, 0.0205f * st_scale, -dx_e));
    wy_orb = (dy_e >= 0.0f)
                 ? (1.0f - smoothstep01(0.0095f * st_scale, 0.0175f * st_scale, dy_e))
                 : (1.0f - smoothstep01(0.0055f * st_scale, 0.0215f * st_scale, -dy_e));
    wz_orb = smoothstep01(-0.0035f * st_scale, 0.0040f * st_scale, dz_e) * ant_mask;
  } else {
    wx_orb = 1.0f - smoothstep01(0.0130f * st_scale, 0.0205f * st_scale, std::fabs(dx_e));
    wy_orb = 1.0f - smoothstep01(0.0095f * st_scale, 0.0170f * st_scale, std::fabs(dy_e));
    wz_orb = smoothstep01(0.0020f * st_scale, 0.0075f * st_scale, dz_e) * ant_mask;
  }
  const float orb_env = wx_orb * wy_orb * wz_orb;
  if (orb_env <= 1e-4f) return;

  const float up_y = smoothstep01(-0.0025f * st_scale, 0.0025f * st_scale, dy_e);
  const float lo_y = 1.0f - up_y;
  const float lat_w = smooth_lat_canth
                          ? (std::exp(-std::pow((dx_e - 0.0095f * st_scale) / (0.0072f * st_scale), 2.0f)) *
                             std::exp(-std::pow((dy_e - 0.0005f * st_scale) / (0.0058f * st_scale), 2.0f)))
                          : (smoothstep01(0.0025f * st_scale, 0.0115f * st_scale, dx_e) *
                             (1.0f - smoothstep01(0.0135f * st_scale, 0.0205f * st_scale, dx_e)));
  const float med_w = smoothstep01(-0.0035f * st_scale, -0.0115f * st_scale, dx_e) *
                      (1.0f - smoothstep01(0.0135f * st_scale, 0.0195f * st_scale, -dx_e));

  const float mm = 0.001f * h_scale;
  const float base_pull_mm = center_pull_up_mm * up_y + center_pull_lo_mm * lo_y;
  const float dz_pull = -(base_pull_mm + lat_pull_mm * lat_w + med_pull_mm * med_w) * mm * orb_env;

  const float fiss_y = 1.0f - smoothstep01(0.0050f * st_scale, 0.0105f * st_scale, std::fabs(dy_e));
  const float ant_depth_t = smoothstep01(0.0115f * st_scale, 0.0170f * st_scale, dz_e);
  const float dz_thin = -0.00040f * h_scale * ant_depth_t * fiss_y * orb_env;

  // Authentic tight lateral canthal overlap (upper lid sweeping smoothly slightly over lower lid)
  const float lat_ov = smoothstep01(0.0055f * st_scale, 0.0105f * st_scale, dx_e) *
                       (1.0f - smoothstep01(0.0125f * st_scale, 0.0175f * st_scale, dx_e)) * fiss_y * wz_orb;
  const float dz_ov = (0.00028f * w_lid_up - 0.00016f * w_lid_lo) * lat_ov * h_scale;

  p.z += dz_pull + dz_thin + dz_ov;

  // Monotonic lower waterline shelf upward-forward tilt: restores natural up-and-forward facing
  // wet margo palpebralis (n.z > +0.25) so the 2 mm lower lid margin catches key light cleanly.
  const float dz_new = p.z - ec.z;
  const float rho2 = std::min(dx_e * dx_e + dy_e * dy_e, (0.94f * r_globe) * (0.94f * r_globe));
  const float z_sph_lo = std::sqrt(std::max(1e-6f, r_globe * r_globe - rho2));
  const float t_back = 1.0f - smoothstep01(-0.0004f * st_scale, 0.0022f * st_scale, dz_new - z_sph_lo);
  const float in_lo_shelf_y = smoothstep01(-0.0095f * st_scale, -0.0058f * st_scale, dy_e) *
                              (1.0f - smoothstep01(-0.0022f * st_scale, 0.0006f * st_scale, dy_e));
  const float in_lo_shelf_z = smoothstep01(-0.0038f * st_scale, -0.0014f * st_scale, dz_new - z_sph_lo);
  const float in_lo_shelf_x = 1.0f - smoothstep01(0.0090f * st_scale, 0.0135f * st_scale, std::fabs(dx_e));
  const float lo_only = smoothstep01(0.08f, 0.22f, w_lid_lo) * (1.0f - smoothstep01(0.05f, 0.20f, w_lid_up));
  p.y += (shelf_tilt_mm * mm) * t_back * in_lo_shelf_y * in_lo_shelf_z * in_lo_shelf_x * lo_only * ant_mask;

  // Non-penetration floor on anterior cutaneous eyelid skin AND lateral canthus corner
  // (keeps anterior lid & lateral canthal skin >= +1.45 mm outside R_globe so white ScleraCornea
  // NEVER pokes out as a vertical white triangle past the outer eye corner in front or side views!).
  const float w_lid_max = std::max(w_lid_up, w_lid_lo);
  const V3 p_rel = p - ec;
  const float r_now = len3(p_rel);
  const float ant_w = smoothstep01(0.62f, 0.85f, w_lid_max) *
                      smoothstep01(0.0035f * st_scale, 0.0068f * st_scale, p_rel.z);
  if (smooth_lat_canth) {
    // Wide C2 lateral canthus non-penetration knee (eliminates narrow 2.2 mm vertical ridge beneath outer eye corner!)
    const float lat_w_c2 = smoothstep01(-0.0020f * st_scale, 0.0085f * st_scale, dx_e) *
                           (1.0f - smoothstep01(0.0155f * st_scale, 0.0235f * st_scale, dx_e)) *
                           (1.0f - smoothstep01(0.0055f * st_scale, 0.0135f * st_scale, std::fabs(dy_e))) *
                           smoothstep01(0.0005f * st_scale, 0.0035f * st_scale, p_rel.z);
    const float guard_w = std::max(ant_w, lat_w_c2) * ant_mask;
    if (guard_w > 1e-4f && r_now > 1e-5f) {
      const float r_min = r_globe + 0.00145f * st_scale;
      const float margin = 0.0018f * st_scale;
      const float deficit = (r_min + margin) - r_now;
      if (deficit > 0.0f) {
        const float tk = clamp01(deficit / (2.0f * margin));
        const float soft_delta = (deficit > 2.0f * margin) ? (r_min - r_now) : (margin * tk * tk);
        const V3 dir_out = norm3({p_rel.x * (0.35f + 0.35f * lat_w_c2),
                                  p_rel.y * 0.35f,
                                  std::max(0.0030f * st_scale, p_rel.z)});
        p = p + dir_out * (soft_delta * guard_w);
      }
    }
  } else {
    const float lat_canth_w = smoothstep01(0.0076f * st_scale, 0.0098f * st_scale, dx_e) *
                              (1.0f - smoothstep01(0.0145f * st_scale, 0.0185f * st_scale, dx_e)) *
                              (1.0f - smoothstep01(0.0065f * st_scale, 0.0115f * st_scale, std::fabs(dy_e))) *
                              smoothstep01(0.0005f * st_scale, 0.0035f * st_scale, p_rel.z);
    const float guard_w = std::max(ant_w, lat_canth_w) * ant_mask;
    if (guard_w > 1e-4f && r_now > 1e-5f) {
      const float r_min = r_globe + 0.00145f * st_scale;
      if (r_now < r_min) {
        const float push = (r_min - r_now) * guard_w;
        const V3 dir_out = norm3({p_rel.x * (0.35f + 0.65f * lat_canth_w),
                                  p_rel.y * 0.35f,
                                  std::max(0.0025f * st_scale, p_rel.z)});
        p = p + dir_out * push;
      }
    }
  }
}

}  // namespace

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
  const FacialExpressionFacs& facs = st.facs;

  // Continuous Hannah identity preservation + youth soft-tissue attenuation:
  //   - At `age_years <= 28`: `youth_w == 1.0f` EXACTLY (`0.000 mm` change on 22y Hannah!).
  //   - Across `28 -> 75y`: smoothly releases taut youthful soft-tissue plumping/lifting
  //     (malar cushion, submental floor tuck, tight throat vacuum, taut eyelid arch, plush
  //     vermilion) while preserving 100% of Hannah's skeletal identity (nose bridge length,
  //     eye spacing, brow width, oval & jaw proportions, chin bone).
  const float youth_w = 1.0f - smoothstep01(28.0f, 75.0f, st.age_f);
  const float age_rel = 1.0f - youth_w;  // Exactly 0.0f for age_years <= 28!

  // Phase H64+H82 Dual-3D + 8K 2D Consensus Parametric Craniofacial Architecture:
  // Overrides Hannah's local parametric copy directly (zero impact on Lukas/Kira/Sabine)
  // to lock crown vault, tapered oval-heart jaw, compact rounded chin, taut submental line,
  // refined straight nasal bridge/tip, sculpted Cupid's bow/lips, and anatomical ear seat
  // simultaneously to HEAD_3D (308K), BODY_3D (35K, 1.69 m) and 2K/8K studio photos.
  CraniofacialParametricSpec hannah_spec = hannah_moeller_craniofacial_spec();
  hannah_spec.crown_dy_mm       = -9.0f;   // Sleek compact European vault (+108 mm bare -> +119-120 mm w/ hair)
  hannah_spec.fh_upper_dz_mm    =  2.2f;   // Smooth luminous upper forehead aligned to HEAD_3D + BODY_3D
  hannah_spec.brow_dz_mm        = -1.8f;   // Smooth glabella/brow plane (+13 mm vs cornea, zero cavity dent)
  hannah_spec.orbit_open_dz_mm  =  1.2f;
  hannah_spec.occiput_fwd_mm    = 25.0f;   // Balanced compact rounded occiput over upright cervical column

  hannah_spec.temple_dx_mm      = -1.6f;   // Balanced upper temples matching HEAD_3D + BODY_3D lateral forehead
  hannah_spec.zygoma_dx_mm      = -1.4f;   // Dual-3D lateral zygomatic arch balance (+0.6 mm vs v2, locks ICP scale)
  hannah_spec.midcheek_dx_mm    = -2.0f;   // Gentle sub-zygomatic taper balanced against HEAD_3D + BODY_3D cheeks
  hannah_spec.jaw_dx_mm         = -3.5f;   // Smooth tapering feminine mandibular body balanced to dual-3D consensus
  hannah_spec.chin_dx_mm        = -4.5f;   // Graceful oval lower chin / parasymphysis fullness (avoid sharp V-pinch)

  hannah_spec.nose_dy_mm        =  3.9f;   // Refined nasal tip height (+0.81 mm upward consensus vs 2D refs & HEAD_3D)
  hannah_spec.mouth_dy_mm       = -0.5f;   // Locked 1:1 to Front 2K (+66 mm) & geriatric 90y anchor
  hannah_spec.chin_dy_mm        = -2.0f;   // Exact dual-3D & 2D menton height lock (+106.5..107.5 mm below eye)
  hannah_spec.jaw_arch_dy_mm    =  3.4f;   // Graceful sweeping feminine mandibular oval into rounded chin

  hannah_spec.nasion_dz_mm      = -3.6f;   // Clean nasion concavity (+11.5 mm vs cornea, exact HEAD_3D & BODY_3D!)
  hannah_spec.bridge_dz_mm      = -2.0f;   // Straight slender dorsal bridge aligned to 2D refs & HEAD_3D
  hannah_spec.nose_tip_dz_mm    = -2.1f;   // Retracted delicate tip (-2.26 mm consensus vs 2D refs & HEAD_3D)
  hannah_spec.subnasale_dz_mm   = -0.8f;   // Clean obtuse nasolabial angle into philtrum
  hannah_spec.alar_dx_mm        = -0.7f;

  hannah_spec.philtrum_dz_mm    = -2.2f;   // Smooth concave philtrum sweep to upper vermilion (+17 mm vs cornea)
  hannah_spec.up_lip_dz_mm      = -4.2f;   // Balanced youthful upper lip projection (+17.5..18.2 mm vs cornea)
  hannah_spec.lo_lip_dz_mm      = -2.2f;   // Rounded central lower lip cushion (+14.0..14.6 mm vs cornea)
  hannah_spec.labiomental_dz_mm = -0.8f;   // Soft natural mentolabial curve (+8.0..8.8 mm vs cornea, zero shelf)
  hannah_spec.chin_dz_mm        =  5.6f;   // Softly rounded feminine pogonion locked to HEAD_3D + BODY_3D
  hannah_spec.malar_dz_mm       =  1.4f;
  hannah_spec.submental_dy_mm   =  8.0f;   // Curved submental floor preserving menton height (youth-attenuated at 90y)

  hannah_spec.ear_dy_mm         =  4.4f;   // Seats top helix and lobule cleanly to HEAD_3D
  hannah_spec.ear_dz_mm         =  3.0f;   // Balanced posterior ear seat matching HEAD_3D
  hannah_spec.ear_dx_mm         = -9.0f;   // Neatly tucked auricle matching HEAD_3D (zero clipping)
  hannah_spec.ear_scale_y       = -0.06f;  // Compact 55-56 mm vertical pinna height (HEAD_3D & Side 2K)

  // Clean smooth B-spline residual field (eliminates legacy v248 jaw widening & cheek bias;
  // fine 3D-scan locking runs cleanly in the 2-tier Wendland-C2 RBF pass below).
  hannah_spec.surface_field.enabled = false;

  if (age_rel > 1e-5f) {
    hannah_spec.orbit_open_dz_mm  *= youth_w;
    hannah_spec.jaw_arch_dy_mm    *= (1.0f - 0.55f * age_rel);
    hannah_spec.philtrum_dz_mm    *= (1.0f - 0.50f * age_rel);
    hannah_spec.lo_lip_dz_mm      *= youth_w;
    hannah_spec.labiomental_dz_mm *= (1.0f - 0.65f * age_rel);
    hannah_spec.malar_dz_mm       *= youth_w;
    hannah_spec.submental_dy_mm   *= (1.0f - 0.78f * age_rel);
    hannah_spec.ear_scale_y       *= (0.35f + 0.65f * youth_w);
    hannah_spec.neck_ant_dz_mm    *= (1.0f - 0.65f * age_rel);
  }
  apply_craniofacial_parametric_spec(
      st, hannah_spec, p, sx, ax, w_head_zone, w_lid_up, w_lid_lo, w_ear);

  // 0. Posterior Parietal-Crown Vault Rounding (strictly HannahMoeller):
  // Lowers and softly rounds the pointy upper-back parietal dome (~6.5 mm extra on top of
  // crown_dy_mm) so bare skull + swept-back hair loft matches BOTH HEAD_3D and BODY_3D at 84 deg!
  {
    const float post_cr_z = smoothstep01(st.head_c.z + 0.015f * h_scale, st.head_c.z - 0.068f * h_scale, p.z);
    const float post_cr_y = smoothstep01(eye_y + 0.032f * h_scale, eye_y + 0.098f * h_scale, p.y);
    const float ear_safe = 1.0f - smoothstep01(0.08f, 0.45f, w_ear);
    const float dome_w = post_cr_z * post_cr_y * ear_safe * w_head_zone;
    if (dome_w > 1e-4f) {
      p.y -= 0.0064f * dome_w * h_scale;
      const float lat_par = smoothstep01(0.038f * h_scale, 0.072f * h_scale, ax);
      p.x -= sx * 0.0018f * dome_w * lat_par * h_scale;
    }
  }

  // 0b. Smooth Rounded Oval Lower-Jaw & Chin Contour + Curved Submental Transition:
  // Preserves soft bilateral chin/parasymphysis fullness (+2.0..2.4 mm vs sharp V-pinch) blended
  // smoothly upward into the mandibular body while rounding the anterior chin underside cleanly.
  {
    const float dy_cur = eye_y - p.y;
    const float ear_safe = 1.0f - smoothstep01(0.10f, 0.50f, w_ear);
    const float jaw_z_w = smoothstep01(st.head_c.z - 0.028f * h_scale, st.head_c.z + 0.020f * h_scale, p.z);
    const float lower_taper = smoothstep01(0.068f * h_scale, 0.094f * h_scale, dy_cur) *
                              (1.0f - smoothstep01(0.112f * h_scale, 0.132f * h_scale, dy_cur)) *
                              smoothstep01(0.014f * h_scale, 0.044f * h_scale, ax) *
                              jaw_z_w * ear_safe * w_head_zone;
    if (lower_taper > 1e-4f) {
      p.x -= sx * (0.0024f * (0.78f + 0.22f * youth_w)) * lower_taper * h_scale;
      p.y += (0.0018f * (0.70f + 0.30f * youth_w)) * lower_taper * h_scale;
    }
    // Gentle bilateral mental-tubercle / parasymphysis oval fullness blended into mandibular body
    const float chin_oval = std::exp(-std::pow((dy_cur - 0.094f * h_scale) / (0.015f * h_scale), 2.0f)) *
                            smoothstep01(0.008f * h_scale, 0.024f * h_scale, ax) *
                            (1.0f - smoothstep01(0.046f * h_scale, 0.064f * h_scale, ax)) *
                            smoothstep01(st.head_c.z - 0.005f * h_scale, st.head_c.z + 0.028f * h_scale, p.z) *
                            ear_safe * w_head_zone;
    if (chin_oval > 1e-4f) {
      p.x += sx * (0.0011f * (0.75f + 0.25f * youth_w)) * chin_oval * h_scale;
    }
    // Gentle posterior-to-mid submental tightening (fades behind anterior chin pad to avoid flat cut)
    const float subm_taut = smoothstep01(0.102f * h_scale, 0.116f * h_scale, dy_cur) *
                            (1.0f - smoothstep01(0.126f * h_scale, 0.144f * h_scale, dy_cur)) *
                            (1.0f - smoothstep01(0.022f * h_scale, 0.054f * h_scale, ax)) *
                            smoothstep01(st.head_c.z + 0.008f * h_scale, st.head_c.z + 0.034f * h_scale, p.z) *
                            (1.0f - smoothstep01(st.head_c.z + 0.050f * h_scale, st.head_c.z + 0.074f * h_scale, p.z)) *
                            ear_safe * w_head_zone;
    if (subm_taut > 1e-4f) {
      p.y += (0.0019f * (0.35f + 0.65f * youth_w)) * subm_taut * h_scale;
    }
    // Soft curved anterior chin-underside rounding directly below pogonion (eliminates flat shelf)
    const float chin_pad_round = std::exp(-std::pow((dy_cur - 0.101f * h_scale) / (0.009f * h_scale), 2.0f)) *
                                 std::exp(-std::pow(ax / (0.022f * h_scale), 2.0f)) *
                                 smoothstep01(st.head_c.z + 0.048f * h_scale, st.head_c.z + 0.074f * h_scale, p.z) *
                                 ear_safe * w_head_zone;
    if (chin_pad_round > 1e-4f) {
      p.y -= (0.0010f * (0.50f + 0.50f * youth_w)) * chin_pad_round * h_scale;
    }
  }

  // 0c. Smooth Lower-Auricle / Lobule Medial Taper (strictly HannahMoeller):
  // Eliminates BFAC0001's wide horizontal earlobe flare in front view so the pinna tapers
  // naturally inward from upper helix (~78-80 mm) down to a neat jaw-hugging lobule (~71-73 mm)
  // matching HEAD_3D 0deg, head_natural_background.png, and left_ear_less_hair_2k.png while
  // preserving full 55-56 mm anatomical pinna height.
  {
    const float dy_ear = eye_y - p.y;
    const float lobe_y = smoothstep01(0.010f * h_scale, 0.034f * h_scale, dy_ear) *
                         (1.0f - smoothstep01(0.048f * h_scale, 0.066f * h_scale, dy_ear));
    const float lobe_z = smoothstep01(st.head_c.z - 0.048f * h_scale, st.head_c.z - 0.022f * h_scale, p.z) *
                         (1.0f - smoothstep01(st.head_c.z + 0.010f * h_scale, st.head_c.z + 0.034f * h_scale, p.z));
    const float lobe_x = smoothstep01(0.058f * h_scale, 0.074f * h_scale, ax);
    const float lobe_w = lobe_y * lobe_z * lobe_x * w_head_zone;
    if (lobe_w > 1e-4f) {
      p.x -= sx * 0.0068f * lobe_w * h_scale;
      p.y += 0.0018f * lobe_w * h_scale;
    }
  }

  const float dy_live = eye_y - p.y;

  // 1. Delicate Asymmetric Nasolabial Smile-Dimple Transition (soft organic cheek-to-mouth plane)
  const float nl_y_hi = (sx > 0.0f) ? 0.080f : 0.072f;
  const float nl_y_env = smoothstep01(0.036f * h_scale, 0.046f * h_scale, dy_live) *
                         (1.0f - smoothstep01(nl_y_hi * h_scale, (nl_y_hi + 0.012f) * h_scale, dy_live)) * ant_mask;
  if (nl_y_env > 0.01f && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
    const float nl_t = clamp01((dy_live - 0.038f * h_scale) / (0.038f * h_scale));
    const float nl_x_ref = (0.0195f + 0.0175f * std::pow(nl_t, 0.78f)) * h_scale;
    const float nl_asym = (sx > 0.0f) ? 1.25f : 0.85f;
    const float nl_groove = std::exp(-std::pow((ax - nl_x_ref) / (0.0052f * h_scale), 2.0f)) * nl_y_env * nl_asym;
    const float nl_pad = std::exp(-std::pow((ax - (nl_x_ref + 0.0075f * h_scale)) / (0.0092f * h_scale), 2.0f)) * nl_y_env;
    p.z += (-0.00105f * nl_groove + 0.00095f * nl_pad * youth_w) * h_scale;
  }

  // 2. Crisp Almond Eyelid Fissure, High Arch, Positive Canthal Tilt & Supratarsal Crease (v254 2mm-grid 1:1!)
  const float lid_mask = clamp01(w_lid_up + w_lid_lo);
  if (ant_mask > 0.20f && ax < 0.066f * h_scale && std::fabs(dy_live) < 0.028f * h_scale) {
    // Tight medial teardrop caruncle convergence (narrow 4.4 mm sigma keeps central upper eyelid arch open!)
    const float med_pull = std::exp(-std::pow((ax - (eye_x - 0.0122f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (eye_y - 0.0018f * h_scale)) / (0.0072f * h_scale), 2.0f)) * ant_mask;
    // Snug, slightly upturned lateral almond canthus (-1.25 mm narrower X, +0.95 mm positive canthal lift!)
    const float lat_pull = std::exp(-std::pow((ax - (eye_x + 0.0130f * h_scale)) / (0.0054f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (eye_y - 0.0008f * h_scale)) / (0.0076f * h_scale), 2.0f)) * ant_mask;
    const float lo_shelf_w = std::max(w_lid_lo, smoothstep01(0.12f, 0.55f, w_lid_lo) * 0.88f);
    p.x -= sx * 0.00035f * med_pull * (0.55f + 0.45f * lid_mask) * h_scale;
    p.y += (-0.0009f * w_lid_up + 0.0008f * lo_shelf_w) * med_pull * h_scale;
    p.x -= sx * 0.00125f * lat_pull * (0.50f + 0.50f * lid_mask) * h_scale;
    p.y += 0.00095f * lat_pull * lid_mask * (1.0f - 0.75f * age_rel) * h_scale;
    // Graceful high rainbow upper-lid arch peaking slightly medial of pupil (+1.65 mm -> REF +4.8 mm!)
    const float up_open = std::exp(-std::pow((ax - (eye_x - 0.0012f * h_scale)) / (0.0076f * h_scale), 2.0f)) *
                          ant_mask * w_lid_up;
    p.y += 0.00165f * up_open * (1.0f - 0.60f * age_rel) * h_scale;
    // Smooth almond lower-lid hammock kissing lower iris rim (+0.85 mm central, +0.35 mm lateral lift -> REF -5.2 mm!)
    const float lo_arch = std::exp(-std::pow((ax - (eye_x + 0.0010f * h_scale)) / (0.0108f * h_scale), 2.0f)) *
                          ant_mask * lo_shelf_w;
    const float lo_lat_lift = smoothstep01(eye_x + 0.0025f * h_scale, eye_x + 0.0125f * h_scale, ax) * lo_arch;
    p.y += (0.00085f * lo_arch + 0.00035f * lo_lat_lift) * (1.0f - 0.55f * age_rel) * h_scale;
    const float ex_arc = clamp01((ax - (eye_x - 0.0132f * h_scale)) / (0.0292f * h_scale));
    const float eye_span_w = std::sin(ex_arc * kPi) * smoothstep01(eye_x - 0.0155f * h_scale, eye_x - 0.0085f * h_scale, ax) *
                             (1.0f - smoothstep01(eye_x + 0.0120f * h_scale, eye_x + 0.0185f * h_scale, ax)) * ant_mask;
    if (eye_span_w > 0.01f) {
      // Crisp arched supratarsal fold crease extending smoothly across the lateral third (never flat/hooded!)
      const float crease_y = eye_y + (0.0058f + 0.0026f * std::sin(std::pow(ex_arc, 0.85f) * kPi)) * h_scale;
      const float sup_crease = std::exp(-std::pow((p.y - crease_y) / (0.00145f * h_scale), 2.0f)) * eye_span_w;
      const float pretarsal  = std::exp(-std::pow((p.y - (crease_y - 0.0023f * h_scale)) / (0.00165f * h_scale), 2.0f)) * eye_span_w;
      const float lat_unhood = 1.0f - 0.32f * smoothstep01(0.55f, 0.92f, ex_arc);
      const float preseptal  = std::exp(-std::pow((p.y - (crease_y + 0.0026f * h_scale)) / (0.00245f * h_scale), 2.0f)) * eye_span_w * lat_unhood;
      const float lo_orb_roll = std::exp(-std::pow((p.y - (eye_y - 0.0073f * h_scale)) / (0.0024f * h_scale), 2.0f)) * eye_span_w;
      p.z += (-0.00245f * sup_crease * (1.0f - 0.55f * age_rel) +
              (0.00055f * pretarsal + 0.00105f * preseptal + 0.00085f * lo_orb_roll) * youth_w) * h_scale;
    }
    // Spherical globe-wrap contact seat with silky C2 lateral canthus knee (ZERO vertical outer-canthus shadow ridge!)
    apply_periocular_globe_seat_c2(st, p, sx, ant_mask, w_lid_up, w_lid_lo, 2.45f, 1.25f, 0.85f, 0.95f, 0.55f, true);
  }

  // 3. Soft Natural Closed-Lip Stomion Seal, Relaxed Width (~50.5 mm), Delicate Cupid's Bow
  //    & Softly Rounded Central Lower Lip (post-RBF kissing seal finalizes exact 0.12 mm contact!)
  const float m_y_live = st.mouth_ctr.y - 0.00300f * h_scale;
  const float lip_closed_w = 1.0f - smoothstep01(0.01f, 0.12f, std::max(clamp01(facs.au25_lips_part), clamp01(facs.au26_jaw_drop)));
  if (lip_closed_w > 1e-4f && (w_lips > 0.02f || (ax < 0.036f * h_scale && std::fabs(p.y - m_y_live) < 0.008f * h_scale))) {
    const float lat_corner_w = smoothstep01(0.014f * h_scale, 0.024f * h_scale, ax) *
                               (1.0f - smoothstep01(0.029f * h_scale, 0.039f * h_scale, ax));
    const float stom_target_y = m_y_live - 0.00020f * std::exp(-std::pow(ax / (0.0058f * h_scale), 2.0f)) * h_scale +
                                0.00012f * smoothstep01(0.018f * h_scale, 0.030f * h_scale, ax) * h_scale;
    const float lip_corner_mask = clamp01(w_lips * (1.0f + 0.45f * lat_corner_w) + 0.45f * lat_corner_w * smoothstep01(0.005f, 0.08f, w_lips));
    const float stom_seal = std::exp(-std::pow((p.y - stom_target_y) / ((0.0046f + 0.0012f * lat_corner_w) * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.030f * h_scale, 0.044f * h_scale, ax)) * ant_mask * lip_corner_mask * lip_closed_w;
    const float seal_gain = 0.66f + 0.22f * lat_corner_w;
    p.y += (stom_target_y - p.y) * seal_gain * stom_seal;
    p.z += (0.00080f + 0.00045f * lat_corner_w) * stom_seal * youth_w * h_scale;
  }
  if (ant_mask > 0.25f && ax < 0.052f * h_scale && dy_live > 0.044f * h_scale && dy_live < 0.094f * h_scale) {
    // Relaxed natural C2 oral commissure width (~50.5 mm matching head_natural_background.png, smooth modiolus blend!)
    const float comm_wide = std::exp(-std::pow((p.y - m_y_live) / (0.0145f * h_scale), 2.0f)) *
                            smoothstep01(0.006f * h_scale, 0.020f * h_scale, ax) *
                            (1.0f - smoothstep01(0.036f * h_scale, 0.052f * h_scale, ax)) * ant_mask * w_head_zone;
    p.x += sx * 0.00095f * comm_wide * h_scale;

    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0042f * h_scale)) / (0.0038f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0195f * h_scale), 2.0f)) * ant_mask;
    // Soft natural Cupid's bow twin peaks + subtle white-roll ridge + delicate central tubercle on upper vermilion
    const float bow_peaks = std::exp(-std::pow((ax - 0.0054f * h_scale) / (0.0036f * h_scale), 2.0f)) * up_lip_3d;
    const float bow_dip   = std::exp(-std::pow(ax / (0.0028f * h_scale), 2.0f)) * up_lip_3d;
    const float white_roll = std::exp(-std::pow((p.y - (m_y_live + 0.0064f * h_scale)) / (0.0018f * h_scale), 2.0f)) *
                             std::exp(-std::pow(ax / (0.0125f * h_scale), 2.0f)) * ant_mask;
    const float up_tub    = std::exp(-std::pow((p.y - (m_y_live + 0.0020f * h_scale)) / (0.0025f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0050f * h_scale), 2.0f)) * ant_mask * w_lips;
    // Slightly fuller, softly rounded central lower lip tapering smoothly toward gently sealed corners
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0054f * h_scale)) / (0.0052f * h_scale), 2.0f)) *
                            std::exp(-std::pow(ax / (0.0185f * h_scale), 2.0f)) * ant_mask;
    const float lo_ctr_plump = std::exp(-std::pow((p.y - (m_y_live - 0.0058f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                               std::exp(-std::pow(ax / (0.0122f * h_scale), 2.0f)) * ant_mask * w_lips;
    const float bow_col   = std::exp(-std::pow((p.y - (m_y_live + 0.0115f * h_scale)) / (0.0062f * h_scale), 2.0f)) * ant_mask;
    const float phil_cols = (std::exp(-std::pow((ax - 0.0050f * h_scale) / (0.0025f * h_scale), 2.0f)) -
                             0.82f * std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f))) * bow_col;
    // Broad soft anatomical commissure dimple (avoids sharp pinched corner pocket)
    const float comm_pkt  = std::exp(-std::pow((p.y - m_y_live) / (0.0048f * h_scale), 2.0f)) *
                            std::exp(-std::pow((ax - 0.0282f * h_scale) / (0.0056f * h_scale), 2.0f)) * ant_mask;
    p.z += ((0.00112f * up_lip_3d + 0.00056f * bow_peaks + 0.00022f * white_roll + 0.00044f * up_tub +
             0.00064f * lo_lip_3d + 0.00038f * lo_ctr_plump + 0.00046f * phil_cols) * youth_w -
            0.00034f * comm_pkt) * h_scale;
    p.y += ((0.00068f * bow_peaks - 0.00035f * bow_dip - 0.00052f * lo_ctr_plump) * youth_w +
            0.00038f * comm_pkt * youth_w) * h_scale;
  }

  // 4. Straight Slender Nasal Bridge, Refined Non-Bulbous Tip, Subtle Alar Crease & Clean Nasolabial Junction
  if (ant_mask > 0.30f && ax < 0.028f * h_scale && dy_live > 0.004f * h_scale && dy_live < 0.052f * h_scale) {
    // Slender straight dorsal sidewall narrowing (zero wide boxy bridge)
    const float dors_slim = smoothstep01(0.008f * h_scale, 0.018f * h_scale, dy_live) *
                            (1.0f - smoothstep01(0.030f * h_scale, 0.042f * h_scale, dy_live)) *
                            smoothstep01(0.0025f * h_scale, 0.0085f * h_scale, ax) *
                            (1.0f - smoothstep01(0.0115f * h_scale, 0.0185f * h_scale, ax)) * ant_mask;
    p.x -= sx * 0.00085f * dors_slim * h_scale;

    const float alar_groove = std::exp(-std::pow((ax - 0.0158f * h_scale) / (0.0032f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_live - 0.0345f * h_scale) / (0.0056f * h_scale), 2.0f)) * ant_mask;
    const float nost_gate   = smoothstep01(0.0345f * h_scale, 0.0375f * h_scale, dy_live);
    const float nost_3d     = std::exp(-std::pow((ax - 0.0084f * h_scale) / (0.0032f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_live - 0.0392f * h_scale) / (0.0028f * h_scale), 2.0f)) * nost_gate * ant_mask;
    // Refined delicate nasal tip/columella gentle lift & tip projection lock to 2D refs + HEAD_3D
    const float tip_ref     = std::exp(-std::pow(ax / (0.0076f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_live - 0.0342f * h_scale) / (0.0056f * h_scale), 2.0f)) * ant_mask;
    const float tip_lat     = smoothstep01(0.0035f * h_scale, 0.0095f * h_scale, ax) *
                              (1.0f - smoothstep01(0.0115f * h_scale, 0.0165f * h_scale, ax)) *
                              std::exp(-std::pow((dy_live - 0.0335f * h_scale) / (0.0050f * h_scale), 2.0f)) * ant_mask;
    p.z += (-0.00145f * alar_groove - 0.00205f * nost_3d) * h_scale;
    p.y += (0.00110f * tip_ref * youth_w) * h_scale;
    p.x -= sx * 0.00055f * tip_lat * h_scale;
  }

  // 5. Smooth Feminine Anterior Throat Contour (softens residual thyroid prominence on 22F side profiles!)
  if (ant_mask > 0.15f && ax < 0.030f * h_scale && dy_live > 0.112f * h_scale && dy_live < 0.168f * h_scale) {
    const float th_y = std::exp(-std::pow((dy_live - 0.136f * h_scale) / (0.0145f * h_scale), 2.0f));
    const float th_x = std::exp(-std::pow(ax / (0.0155f * h_scale), 2.0f));
    p.z -= 0.0032f * th_y * th_x * ant_mask * youth_w * h_scale;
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
  const float jaw_z_env = smoothstep01(head_c.z - 0.044f * h_scale, head_c.z - 0.008f * h_scale, p.z) * (1.0f - w_ear);
  const float chin_z_env = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.044f * h_scale, p.z) * (1.0f - w_ear);
  const float lat_z_env = smoothstep01(head_c.z - 0.042f * h_scale, head_c.z - 0.006f * h_scale, p.z) * (1.0f - w_ear);
  const float smile_w = clamp01(std::max(facs.au12_smile_l, facs.au12_smile_r));

  // 1. SILKY C2 HEART-OVAL CRANIOFACIAL CONTOUR (v245: smooth wide lateral temple taper -- ZERO forehead pinch ridge!)
  const float k_temple = smoothstep01(-0.078f * h_scale, -0.052f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(-0.040f * h_scale, -0.018f * h_scale, dy_eye)) *
                         smoothstep01(0.048f * h_scale, 0.076f * h_scale, ax) *
                         (1.0f - smoothstep01(head_c.z + 0.020f * h_scale, head_c.z + 0.052f * h_scale, p.z)) *
                         lat_z_env * w_head_zone;
  p.x -= sx * 0.0038f * k_temple * h_scale;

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
  p.x -= sx * 0.0008f * k_jaw * h_scale;
  const float k_jaw_lo = smoothstep01(0.072f * h_scale, 0.092f * h_scale, dy_eye) *
                         (1.0f - smoothstep01(0.104f * h_scale, 0.128f * h_scale, dy_eye)) *
                         smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax) * jaw_z_env * w_head_zone;
  p.x -= sx * 0.0003f * k_jaw_lo * h_scale;

  // 2. HIGH SUNLIT DUCHENNE MALAR APPLE-CHEEKS
  const float k_malar = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.021f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy_eye - 0.025f * h_scale) / (0.017f * h_scale), 2.0f)) *
                        ant_mask * (1.0f - w_ear);
  p.z += 0.0046f * k_malar * h_scale;
  p.y += 0.0024f * k_malar * h_scale;

  // 3. COMPACT CROWN VAULT (hairless 2K right profile: crown_dy = -103.0 mm vs REF -101.9 mm)
  const float k_crown = smoothstep01(eye_y + 0.046f * h_scale, eye_y + 0.115f * h_scale, p.y) * w_head_zone;
  p.y -= 0.0132f * k_crown * h_scale;

  // 4. SMOOTH ROUNDED HEART-OVAL CHIN (`v246` 50% overlay lock: eliminates cheek-to-chin V-pinch!)
  const float k_chin = smoothstep01(0.064f * h_scale, 0.104f * h_scale, dy_eye) *
                       (1.0f - smoothstep01(0.126f * h_scale, 0.148f * h_scale, dy_eye)) *
                       jaw_z_env * w_head_zone;
  const float k_chin_ctr = std::exp(-std::pow(ax / (0.028f * h_scale), 2.0f));
  p.y += (0.0068f - 0.0012f * k_chin_ctr) * k_chin * h_scale;
  p.x -= sx * (0.0008f * clamp01(ax / (0.044f * h_scale)) + 0.0010f * smoothstep01(0.014f * h_scale, 0.040f * h_scale, ax)) * k_chin * h_scale;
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
  // Phase K30 Smooth Straight European Nasal Dorsum & Refined Tip (`right_side_hairless_2k.png` 1:1 -- zero saddle crater!)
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
  p.z += 0.00145f * k_oo * h_scale;
  p.y += (0.00105f * k_oo * (0.45f + 0.55f * w_lid_lo) + 0.00035f * k_lo_arc * w_lid_lo + 0.00055f * k_up_arch * (1.0f - w_lid_lo)) * h_scale;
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
    apply_periocular_globe_seat_c2(st, p, sx, ant_mask, 0.0f, w_lid_lo, 0.65f, 0.85f, 1.25f, 0.80f, 0.75f);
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

  // 9. DENTAL-REGISTERED SMILE SEAT (`v246` 50% overlay lock: restores convex lower-cheek-to-jaw transition!)
  const float k_mblock = std::exp(-std::pow((dy_eye - 0.072f * h_scale) / (0.022f * h_scale), 2.0f)) *
                         (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
  p.y += 0.0036f * k_mblock * h_scale;
  const float k_jaw_v = std::exp(-std::pow((dy_eye - 0.094f * h_scale) / (0.026f * h_scale), 2.0f)) *
                        smoothstep01(0.022f * h_scale, 0.052f * h_scale, ax) *
                        smoothstep01(head_c.z - 0.016f * h_scale, head_c.z + 0.024f * h_scale, p.z) * (1.0f - w_ear) * w_head_zone;
  p.x += sx * 0.0028f * k_jaw_v * h_scale;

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
    p.x -= sx * 0.0012f * k_cancel * smile_w * h_scale;
    p.y += 0.0004f * k_cancel * smile_w * h_scale;
    p.z += 0.0008f * k_cancel * smile_w * h_scale;

    const float k_corner = smoothstep01(0.019f * h_scale, 0.028f * h_scale, ax) *
                           (1.0f - smoothstep01(0.034f * h_scale, 0.046f * h_scale, ax)) * mouth_env;
    p.x -= sx * 0.0010f * k_corner * smile_w * h_scale;
    p.y += 0.0015f * k_corner * smile_w * h_scale;
    p.z -= 0.0004f * k_corner * smile_w * h_scale;

    const float k_dimple = std::exp(-std::pow((ax - 0.035f * h_scale) / (0.0055f * h_scale), 2.0f)) *
                           std::exp(-std::pow((cur_dy - 0.058f * h_scale) / (0.0068f * h_scale), 2.0f)) * ant_mask;
    p.z += 0.00080f * k_dimple * h_scale;
    p.y += 0.00070f * k_dimple * h_scale;

    if (w_lips > 0.02f) {
      const float tooth_arch = 1.0f - smoothstep01(0.024f * h_scale, 0.038f * h_scale, ax);
      const float bow_peak = std::exp(-std::pow((ax - 0.0065f * h_scale) / (0.0042f * h_scale), 2.0f));
      const float bow_dip  = std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f));
      if (is_upper_lip) {
        // Phase K31/v244 Natural Radiant Smile Upper-Lip Lift (+2.8 mm exposes crisp upper white incisors 1:1!)
        p.y += (0.00280f + 0.00045f * bow_peak - 0.00030f * bow_dip) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.0011f + 0.00035f) * tooth_arch * smile_w * w_lips * h_scale;
      } else {
        const float lo_top = std::exp(-std::pow((cur_dy - 0.0620f * h_scale) / (0.0030f * h_scale), 2.0f));
        const float lo_bot = smoothstep01(0.064f * h_scale, 0.072f * h_scale, cur_dy);
        const float lo_curve = std::exp(-std::pow((ax - 0.010f * h_scale) / (0.014f * h_scale), 2.0f));
        p.y -= (0.0012f * lo_top + (0.0012f + 0.00025f * lo_curve) * lo_bot) * tooth_arch * smile_w * w_lips * h_scale;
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
    // Phase L10/v246 Calm Natural Nordic Male Gaze + snug lower-lid eyeball seat (kills double-eyelid sag)
    p.y += 0.00065f * (0.25f + 0.75f * up_ctr) * w_lid_up * ant_mask * h_scale;
    p.y += 0.00245f * (0.40f + 0.60f * up_ctr) * w_lid_lo * ant_mask * h_scale;

    const float med_c = std::exp(-std::pow((ax - (eye_x - 0.0110f * h_scale)) / (0.0074f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy0 + 0.0010f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
    p.x -= sx * 0.0012f * med_c * (0.45f + 0.55f * lid_mask) * h_scale;
    p.y -= 0.00045f * w_lid_up * med_c * h_scale;
    p.y += 0.00055f * w_lid_lo * med_c * h_scale;

    const float lat_c = std::exp(-std::pow((ax - (eye_x + 0.0138f * h_scale)) / (0.0076f * h_scale), 2.0f)) *
                        std::exp(-std::pow((dy0 + 0.0008f * h_scale) / (0.0078f * h_scale), 2.0f)) * ant_mask;
    p.x += sx * 0.0006f * lat_c * (0.45f + 0.55f * lid_mask) * h_scale;
    p.y += (-0.00040f * (0.45f + 0.55f * w_lid_up) + 0.00045f * w_lid_lo) * lat_c * h_scale;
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
    // Phase L5/v242 True Lukas Mouth & Chin Elevation (50% overlay lock: +2.4 mm mouth, +4.2 mm compact male chin!)
    const float mouth_env = std::exp(-std::pow((dy0 - 0.076f * h_scale) / (0.018f * h_scale), 2.0f)) *
                             (1.0f - smoothstep01(0.036f * h_scale, 0.056f * h_scale, ax)) * ant_mask;
    p.y += 0.0082f * mouth_env * h_scale;
  }

  {
    // Phase L2/v242 Smooth C2 Chin Height (wide 55 mm ramp -> compact 1:1 chin height with zero under-lip shelf!)
    const float chin_lift_w = smoothstep01(0.072f * h_scale, 0.128f * h_scale, dy0) *
                              (1.0f - smoothstep01(0.145f * h_scale, 0.188f * h_scale, dy0)) *
                              smoothstep01(head_c.z - 0.018f * h_scale, head_c.z + 0.020f * h_scale, p.z) * w_head_zone;
    const float x_center_w = 1.0f - smoothstep01(0.034f * h_scale, 0.072f * h_scale, ax);
    p.y += 0.0080f * chin_lift_w * (0.50f + 0.50f * x_center_w) * h_scale;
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
    p.y -= 0.0020f * ear_shift_w * h_scale;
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
    apply_periocular_globe_seat_c2(st, p, sx, ant_mask, w_lid_up, w_lid_lo, 0.60f, 0.80f, 1.40f, 0.65f, 0.70f);
  }

  {
    const float buc_y = smoothstep01(0.032f * h_scale, 0.052f * h_scale, dy) *
                        (1.0f - smoothstep01(0.062f * h_scale, 0.082f * h_scale, dy));
    const float buc_x = smoothstep01(0.044f * h_scale, 0.062f * h_scale, ax) *
                        (1.0f - smoothstep01(0.072f * h_scale, 0.082f * h_scale, ax));
    const float buc_m = buc_y * buc_x * jaw_z_env * (1.0f - w_ear) * w_head_zone * ant_mask;
    p.x -= sx * 0.0014f * buc_m * h_scale;
    p.z -= 0.0008f * buc_m * h_scale;

    // Phase L6 Lean Athletic Lukas Oval-Square Jaw & Tapered Chin (`50% pupil-locked overlay`: cuts -10.5 mm blocky jaw!)
    const float zyg_m = std::exp(-std::pow((dy - 0.028f * h_scale) / (0.022f * h_scale), 2.0f)) *
                        smoothstep01(0.036f * h_scale, 0.066f * h_scale, ax) *
                        ant_mask * (1.0f - w_ear) * w_head_zone;
    p.x -= sx * 0.0035f * zyg_m * h_scale;
    p.z += 0.0014f * zyg_m * h_scale;

    const float gon_m = std::exp(-std::pow((dy - 0.078f * h_scale) / (0.032f * h_scale), 2.0f)) *
                        smoothstep01(0.030f * h_scale, 0.066f * h_scale, ax) *
                        jaw_z_env * (1.0f - w_ear) * w_head_zone;
    const float low_jaw_m = std::exp(-std::pow((dy - 0.106f * h_scale) / (0.024f * h_scale), 2.0f)) *
                            smoothstep01(0.018f * h_scale, 0.052f * h_scale, ax) *
                            smoothstep01(head_c.z - 0.022f * h_scale, head_c.z + 0.020f * h_scale, p.z) *
                            (1.0f - w_ear) * w_head_zone;
    p.x -= sx * (0.0088f * gon_m + 0.0070f * low_jaw_m) * h_scale;
    p.y += 0.0012f * gon_m * h_scale;
    // Phase L7/v246 Slim Athletic Male Neck below jaw (`dy > 104 mm` locks 1:1 inside 50% overlay!)
    const float l_neck_x = smoothstep01(0.104f * h_scale, 0.132f * h_scale, dy) *
                           smoothstep01(0.030f * h_scale, 0.056f * h_scale, ax) * w_head_zone;
    p.x -= sx * 0.0142f * l_neck_x * h_scale;
  }

  {
    const float w_lip_seat = clamp01(w_lips + 0.60f * w_corner);
    const float corner_narrow = std::exp(-std::pow((ax - 0.030f * h_scale) / (0.0072f * h_scale), 2.0f)) *
                                std::exp(-std::pow((dy - 0.076f * h_scale) / (0.010f * h_scale), 2.0f)) * ant_mask;
    p.x -= sx * 0.0003f * corner_narrow * h_scale;
    const float lip_wide = std::exp(-std::pow((ax - 0.028f * h_scale) / (0.0075f * h_scale), 2.0f)) *
                           std::exp(-std::pow((dy - 0.076f * h_scale) / (0.011f * h_scale), 2.0f)) * ant_mask * w_lip_seat;
    p.x += sx * 0.0022f * lip_wide * h_scale;

    // Phase L5/v245 True Sculpted Male Lips anchored to ACTUAL live lifted mouth (`st.mouth_ctr.y + 8.2 mm`):
    // Full natural upper lip pillow & balanced lower lip cushion; watertight closed-lip seal runs post-FACS!
    const float m_y_live = st.mouth_ctr.y + 0.0082f * h_scale;
    (void)au25_lips_part;
    (void)au26_jaw_drop;

    const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0044f * h_scale)) / (0.0038f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.022f * h_scale, 0.034f * h_scale, ax)) * ant_mask * w_lips;
    const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0050f * h_scale)) / (0.0042f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.020f * h_scale, 0.032f * h_scale, ax)) * ant_mask * w_lip_seat;
    const float bow_p = std::exp(-std::pow((ax - 0.0062f * h_scale) / (0.0042f * h_scale), 2.0f)) * up_lip_3d;
    p.z += (0.0030f * up_lip_3d + 0.0010f * bow_p + 0.0018f * lo_lip_3d) * h_scale;
    p.y += (0.0010f * up_lip_3d - 0.0006f * lo_lip_3d) * h_scale;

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
    p.x -= sx * 0.0022f * pog_w * smoothstep01(0.012f * h_scale, 0.034f * h_scale, ax) * h_scale;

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
    const float pinna_x_w = ear_shift_w * smoothstep01(0.062f * h_scale, 0.078f * h_scale, ax);
    const float ear_lobe = 1.0f - smoothstep01(eye_y - 0.038f * h_scale, eye_y - 0.012f * h_scale, p.y);
    p.x -= sx * (0.0026f + 0.0054f * ear_lobe) * pinna_x_w * h_scale;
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
  const float hs = st.h_scale;
  const float eye_y = st.eye_y;
  const V3& head_c = st.head_c;
  const FacialExpressionFacs& facs = st.facs;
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

  // 1. Broad C2 feminine vertical thirds lock (`Sabine 50% overlay`: +4.5 mm nose, +4.8 mm mouth, +5.0 mm chin!)
  const float sab_nose_y = std::exp(-std::pow((dy0 - 0.036f * hs) / (0.020f * hs), 2.0f)) *
                           (1.0f - smoothstep01(0.028f * hs, 0.056f * hs, ax)) * ant_mask * eye_protect * w_head_zone;
  const float sab_mouth_y = std::exp(-std::pow((dy0 - 0.064f * hs) / (0.020f * hs), 2.0f)) *
                            (1.0f - smoothstep01(0.034f * hs, 0.062f * hs, ax)) * ant_mask * eye_protect * w_head_zone;
  const float sab_smile_c = std::exp(-std::pow((dy0 - 0.062f * hs) / (0.008f * hs), 2.0f)) *
                            std::exp(-std::pow((ax - 0.026f * hs) / (0.008f * hs), 2.0f)) * ant_mask * w_head_zone;
  const float chin_y_env = std::exp(-std::pow((dy0 - 0.106f * hs) / (0.026f * hs), 2.0f));
  const float chin_z_env0 = smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.028f * hs, z0);
  // Phase S6/v246 True Soft Youthful Feminine Oval Jaw & Chin (50% overlay lock: ZERO hourglass cheek-chin pinch!)
  const float chin_ctr = std::exp(-std::pow(ax / (0.032f * hs), 2.0f));
  const float chin_mid = 1.00f - 0.12f * chin_ctr;
  y += (0.0038f * sab_nose_y + 0.0062f * sab_mouth_y + 0.0022f * sab_smile_c +
        0.0080f * chin_y_env * chin_z_env0 * chin_mid * ear_excl * w_head_zone * eye_protect) * hs;
  x += sx * 0.0046f * sab_smile_c * hs;
  (void)facs;
  (void)w_lips;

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
      0.0025f * gauss_dy(+0.057f, 0.0070f) -
      0.0016f * gauss_dy(+0.065f, 0.0065f) +
      0.0030f * gauss_dy(+0.073f, 0.0085f);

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

  // 5. Smooth soft youthful heart-oval cheeks, gentle jaw & tucked high delicate ears (`Sabine 50% overlay`: ZERO ear shelf!)
  const float temp_trim = std::exp(-std::pow((dy0 + 0.036f * hs) / (0.034f * hs), 2.0f)) *
                          smoothstep01(head_c.z - 0.036f * hs, head_c.z + 0.024f * hs, z0) *
                          ear_excl * eye_z_keep * w_head_zone;
  x -= sx * 0.0042f * temp_trim * smoothstep01(0.038f * hs, 0.074f * hs, ax) * hs;

  const float cheek_full = std::exp(-std::pow((dy0 - 0.024f * hs) / (0.032f * hs), 2.0f)) *
                           smoothstep01(head_c.z - 0.032f * hs, head_c.z + 0.028f * hs, z0) *
                           ear_excl * w_head_zone;
  x += sx * 0.0042f * cheek_full * smoothstep01(0.038f * hs, 0.068f * hs, ax) * hs;

  const float jaw_z_front = smoothstep01(head_c.z - 0.036f * hs, head_c.z + 0.016f * hs, z0);
  const float jaw_broad = std::exp(-std::pow((dy0 - 0.068f * hs) / (0.036f * hs), 2.0f)) *
                          clamp01(ax / (0.056f * hs)) * jaw_z_front *
                          ear_excl * ear_box_excl * w_head_zone * eye_protect;
  x += sx * 0.0008f * jaw_broad * hs;

  const float chin_x_env = std::exp(-std::pow((dy0 - 0.098f * hs) / (0.032f * hs), 2.0f)) *
                           smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.025f * hs, z0) *
                           smoothstep01(0.016f * hs, 0.048f * hs, ax) *
                           ear_excl * ear_box_excl * w_head_zone;
  x += sx * 0.0016f * chin_x_env * hs;
  // Smooth continuous youthful oval lower jaw contour (`v247` tightens lower jaw corners cleanly onto Sabine oval!)
  const float chin_sq_w = std::exp(-std::pow((dy0 - 0.092f * hs) / (0.034f * hs), 2.0f)) *
                          smoothstep01(0.020f * hs, 0.042f * hs, ax) *
                          (1.0f - smoothstep01(0.058f * hs, 0.078f * hs, ax)) *
                          smoothstep01(head_c.z - 0.018f * hs, head_c.z + 0.026f * hs, z0) * w_head_zone;
  x += sx * 0.0005f * chin_sq_w * hs;
  const float sab_ear_f = std::exp(-0.5f * (std::pow((y0 - (eye_y - 0.012f * hs)) / (0.045f * hs), 2.0f) +
                                            std::pow((z0 - (head_c.z - 0.012f * hs)) / (0.040f * hs), 2.0f))) *
                          smoothstep01(0.046f * hs, 0.068f * hs, ax) * w_head_zone;
  if (sab_ear_f > 1e-4f) {
    y += 0.0055f * sab_ear_f * hs;
    x -= sx * 0.0084f * sab_ear_f * hs;
    z -= 0.0040f * sab_ear_f * hs;
  }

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
  apply_periocular_globe_seat_c2(st, p, sx, ant_mask, w_lid_up, w_lid_lo, 0.60f, 0.25f, 0.85f, 0.65f, 0.55f);
}

}  // namespace bs::anatomy::face_detail
