// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Modular young-adult Hannah HighPonytail organic undulating hairline, swept
 * temple/temporal-peak & pre-auricular sideburn coverage, HEAD_3D-calibrated
 * upper-occiput ponytail tie anchor, soft fronto-parietal crown loft,
 * translucent golden-blonde forehead baby hairs and natural face-framing wisps
 * (`cfg.gather == GatherKind::HighPonytail && age_f < 60.0f`).
 * Strictly gated against `age_f >= 60.0f`, `preserve_morph_topology`, and all
 * other heroes.
 */
#pragma once

#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

// Shared curve math defined in `hair_primitives.cpp`.
V3 geodesic_slerp_dir(const V3& u0, const V3& u1, float t) noexcept;
void smooth_hair_spine_c2(std::vector<V3>& spine, int passes);
void eval_ponytail_combed_ribbon(float phi_c, float& out_lock_frac, float& out_lock_crest) noexcept;
V3 eval_hannah_hairline_arch(const V3& p, const V3& n, const V3& head_c, float h_scale) noexcept;

/// True strictly for non-morph young-adult (< 60y) HighPonytail builds.
inline bool is_hannah_young_ponytail(const HairBuildState& st, const ScalpStyleConfig& cfg) noexcept {
  return !st.opt.preserve_morph_topology && cfg.gather == GatherKind::HighPonytail && st.age_f < 60.0f;
}

/// Upper-occiput ponytail tie anchor calibrated to HEAD_3D (~38 deg elevation, chin-to-crown frac ~0.76)
/// and 2K side/back references (seated snugly against the occiput with zero protruding stalk).
inline void adjust_hannah_ponytail_tie_pt(const HairBuildState& st,
                                          const ScalpStyleConfig& cfg,
                                          V3& tie_pt) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return;
  const V3 tie_dir_hi = norm3(V3{0.003f, 0.064f, -0.082f});
  tie_pt = st.head_c + tie_dir_hi * (st.collider.query_radius(tie_dir_hi) + 0.0074f * st.h_scale);
}

/// Softness factor for young Hannah's curved frontal hairline transition (`0.88` -> feathery Scandinavian edge).
inline constexpr float kHannahHairlineSoftness = 0.88f;

/// Evaluates young Hannah's cascading ponytail centerline point and C2-smooth Bishop cross-section
/// normal `n_out` perpendicular to the spine. When `grav_local_dir` reflects an upright head (`y <= -0.84`),
/// executes the exact upright S-cascade (ZERO change on standing neutral/clinic poses); when the head is
/// deeply pitched forward or inverted (`y > -0.84`, e.g. forward fold / vertical split), smoothly aligns
/// the free ponytail drape along `grav_local_dir` (world -Y in head rest frame).
inline void eval_hannah_ponytail_frame_grav(const V3& tie_pt,
                                            const V3& tie_dir_h,
                                            float t_len,
                                            float arch_scale,
                                            float hs,
                                            float u,
                                            const V3& grav_local_dir,
                                            V3& out_center,
                                            V3& out_n_out) noexcept {
  const float inv_w = smoothstep01(-0.84f, -0.30f, grav_local_dir.y);
  auto eval_c = [&](float s) noexcept -> V3 {
    const float sc = std::max(0.0f, s);
    // Gentle upper-crown arch right at the hair tie (+10..15 mm net lift), then natural
    // C2-delayed downward gravitational cascade hugging the occiput, nape and upper back
    // (no stiff backward flagpole!).
    const float t_l = sc / 0.27f;
    const float lift_shape =
        (t_l > 0.0f) ? (std::pow(t_l, 0.42f) * std::exp(0.42f * (1.0f - t_l))) : 0.0f;
    const float y_lift = (arch_scale * 0.371f) * lift_shape;
    const float grav_ratio = sc / (sc + 1.0f);
    const float grav_ramp = (sc * grav_ratio * grav_ratio) * std::sqrt(std::sqrt(grav_ratio));
    const float y_grav = -t_len * 4.136f * grav_ramp;
    // Compact gentle backward launch behind occiput followed by quadratic spine flow and
    // a soft nape-hug plateau that tracks the natural occiput/nape/scapular contour.
    const float z_launch = -0.040f * (1.0f - std::exp(-3.40f * sc));
    const float z_flow = -0.049f * (sc * sc);
    const float z_hug = 0.020f * smoothstep01(0.31f, 0.41f, sc);
    const float x_drape = 0.0040f * smoothstep01(0.14f, 0.70f, sc) *
                          (1.0f - 0.12f * smoothstep01(0.78f, 1.0f, sc));
    const V3 p_up = tie_pt - tie_dir_h * (0.0012f * hs) +
                    V3{x_drape * hs, y_lift * hs + y_grav, (z_launch + z_flow + z_hug) * hs};
    if (inv_w <= 1e-4f) return p_up;
    // Cohesive single-bundle inverted drape: lift smoothly out of the tie and fall cleanly
    // off to Hannah's left (+X) side as ONE unified ponytail (zero twin-curtain split over eyes).
    const float exit_r = 0.048f * hs * (1.0f - std::exp(-3.6f * sc));
    const float drop_r = t_len * (1.22f * sc * sc / (sc + 0.28f));
    const float side_sweep_x = 0.046f * hs * smoothstep01(0.06f, 0.56f, sc) *
                               (1.0f - 0.12f * smoothstep01(0.80f, 1.0f, sc));
    const V3 p_inv = tie_pt - tie_dir_h * (0.0024f * hs) +
                     tie_dir_h * exit_r + grav_local_dir * drop_r + V3{side_sweep_x, 0.0f, 0.0f};
    return p_up * (1.0f - inv_w) + p_inv * inv_w;
  };
  out_center = eval_c(u);
  const float du = 0.012f;
  const V3 c_prev = eval_c(std::max(0.0f, u - du));
  const V3 c_next = eval_c(std::min(1.0f, u + du));
  const V3 tang = (u < 0.01f) ? norm3(tie_dir_h * 0.42f + norm3(c_next - c_prev) * 0.58f)
                              : norm3(c_next - c_prev);
  const V3 ref_x = (std::fabs(tang.x) < 0.90f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
  out_n_out = norm3(cross3(ref_x, tang));
}

/// Upright convenience wrapper preserving exact 8-argument call signature.
inline void eval_hannah_ponytail_frame(const V3& tie_pt,
                                       const V3& tie_dir_h,
                                       float t_len,
                                       float arch_scale,
                                       float hs,
                                       float u,
                                       V3& out_center,
                                       V3& out_n_out) noexcept {
  eval_hannah_ponytail_frame_grav(tie_pt, tie_dir_h, t_len, arch_scale, hs, u,
                                  V3{0.0f, -1.0f, 0.0f}, out_center, out_n_out);
}

/// Emits young Hannah's clean, smooth, matte-black wrapped fabric hair elastic at `eff_tie_pt`:
///   1. 5 tightly overlapping continuous 360-deg cylindrical `HairCurveSeg` cords (`HairStrand`, `ao = 0.08f`
///      -> pure matte black `rgb ~ [0.013..0.025]` with zero split gap across CPU PT, GPU PT & Implicit PT!).
///   2. Smooth recessed closed manifold `GearLeather` core torus (`r_tube = 1.1 mm`, strictly inside the 2.5 mm
///      black fabric cords) so WebGL2 renders a zero-gap dark cuff AND `soft_tissue_pose_deform.cpp` detects
///      the exact ponytail tie centroid for inverted poses (`tie_cnt >= 16u`, 0 brown bleed in path tracers!).
inline void emit_hannah_matte_black_hair_elastic(const HairBuildState& st,
                                                 ProceduralBoneMesh& scalp_mesh,
                                                 const V3& eff_tie_pt,
                                                 const V3& tie_dir_h) {
  const float hs = st.h_scale;
  const V3 tie_ctr = eff_tie_pt + tie_dir_h * (0.0036f * hs);
  V3 e1{1.0f, 0.0f, 0.0f};
  V3 e2 = norm3(cross3(tie_dir_h, e1));
  if (e2.y < 0.0f) e2 = e2 * -1.0f;
  const float r_base = 0.0204f * hs;
  const float ov_x = 1.05f;
  const float ov_y = 0.96f;

  // A. Seamless solid multi-wrap matte-black fabric elastic cords (`ao = 0.08f` lash band -> pure matte black).
  constexpr int kRingSeg = 48;
  constexpr int kWraps = 6;
  const uint8_t kBlackMat = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  if (scalp_mesh.hair_curves.capacity() < scalp_mesh.hair_curves.size() + static_cast<size_t>(kWraps * kRingSeg)) {
    scalp_mesh.hair_curves.reserve(scalp_mesh.hair_curves.size() + static_cast<size_t>(kWraps * kRingSeg) + 64u);
  }
  for (int w = 0; w < kWraps; ++w) {
    const float wf = (static_cast<float>(w) / static_cast<float>(kWraps - 1)) * 2.0f - 1.0f;  // [-1..+1]
    const float ax_off = wf * 0.0036f * hs;
    // Plush continuous matte-black hair-tie cuff hugging the cinched ponytail root cleanly in back & side views.
    const float r_maj = r_base * (1.0f - 0.022f * wf * wf + 0.015f * std::cos(wf * kPi * 1.5f));
    const float r_cord = (0.00290f - 0.00024f * std::fabs(wf)) * hs;
    auto ring_pt = [&](int idx) noexcept -> V3 {
      const float a = (2.0f * kPi * static_cast<float>(idx % kRingSeg)) / static_cast<float>(kRingSeg);
      const float r_mod = r_maj * (1.0f + 0.015f * std::sin(a * 2.0f + static_cast<float>(w) * 0.7f));
      const float ax_wob = 0.00025f * std::sin(a * 3.0f + static_cast<float>(w) * 1.3f) * hs;
      return tie_ctr + tie_dir_h * (ax_off + ax_wob) +
             e1 * (std::cos(a) * r_mod * ov_x) + e2 * (std::sin(a) * r_mod * ov_y);
    };
    V3 p_prev = ring_pt(0);
    for (int bi = 1; bi <= kRingSeg; ++bi) {
      const V3 p_cur = ring_pt(bi);
      HairCurveSeg seg{};
      seg.p0 = {p_prev.x, p_prev.y, p_prev.z};
      seg.p1 = {p_cur.x, p_cur.y, p_cur.z};
      seg.r0 = r_cord;
      seg.r1 = r_cord;
      seg.ao0 = 0.08f;
      seg.ao1 = 0.08f;
      seg.mat_id = kBlackMat;
      seg.joint_a = 4u;
      seg.joint_b = 4u;
      seg.joint_wa = 1.0f;
      scalp_mesh.hair_curves.push_back(seg);
      p_prev = p_cur;
    }
  }

  // B. Recessed closed manifold `GearLeather` core torus (hidden inside the 2.45 mm black cords in PT,
  //    provides zero-gap band for WebGL2 and exact `tie_rest` centroid for `soft_tissue_pose_deform.cpp`).
  constexpr int kU = 32;
  constexpr int kV = 10;
  const uint32_t v_base = static_cast<uint32_t>(scalp_mesh.positions.size() / 3u);
  const uint8_t kCoreMat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const float r_tube_ax = 0.0022f * hs;
  const float r_tube_rad = 0.00105f * hs;
  for (int iu = 0; iu < kU; ++iu) {
    const float a = (2.0f * kPi * static_cast<float>(iu)) / static_cast<float>(kU);
    const float ca = std::cos(a), sa = std::sin(a);
    const V3 rad_d = norm3(e1 * (ca * ov_x) + e2 * (sa * ov_y));
    const V3 tang_d = norm3(e1 * (-sa * ov_x) + e2 * (ca * ov_y));
    const V3 c_u = tie_ctr + e1 * (ca * r_base * ov_x) + e2 * (sa * r_base * ov_y);
    const auto fo = encode_oct_dir_i8(tang_d);
    for (int iv = 0; iv < kV; ++iv) {
      const float b = (2.0f * kPi * static_cast<float>(iv)) / static_cast<float>(kV);
      const float cb = std::cos(b), sb = std::sin(b);
      const V3 vp = c_u + rad_d * (cb * r_tube_rad) + tie_dir_h * (sb * r_tube_ax);
      const V3 vn = norm3(rad_d * (cb / std::max(1e-5f, r_tube_rad)) + tie_dir_h * (sb / std::max(1e-5f, r_tube_ax)));
      scalp_mesh.positions.push_back(vp.x);
      scalp_mesh.positions.push_back(vp.y);
      scalp_mesh.positions.push_back(vp.z);
      scalp_mesh.normals.push_back(vn.x);
      scalp_mesh.normals.push_back(vn.y);
      scalp_mesh.normals.push_back(vn.z);
      scalp_mesh.vertex_material.push_back(kCoreMat);
      scalp_mesh.vertex_ao.push_back(20u);
      scalp_mesh.vertex_joint_id.push_back(4u);
      scalp_mesh.vertex_joint_id_b.push_back(4u);
      scalp_mesh.vertex_joint_w_a.push_back(1.0f);
      scalp_mesh.vertex_fiber_oct.push_back(fo[0]);
      scalp_mesh.vertex_fiber_oct.push_back(fo[1]);
    }
  }
  for (int iu = 0; iu < kU; ++iu) {
    const int iun = (iu + 1) % kU;
    for (int iv = 0; iv < kV; ++iv) {
      const int ivn = (iv + 1) % kV;
      const uint32_t a0 = v_base + static_cast<uint32_t>(iu * kV + iv);
      const uint32_t a1 = v_base + static_cast<uint32_t>(iu * kV + ivn);
      const uint32_t b0 = v_base + static_cast<uint32_t>(iun * kV + iv);
      const uint32_t b1 = v_base + static_cast<uint32_t>(iun * kV + ivn);
      scalp_mesh.indices.push_back(a0);
      scalp_mesh.indices.push_back(b0);
      scalp_mesh.indices.push_back(b1);
      scalp_mesh.indices.push_back(a0);
      scalp_mesh.indices.push_back(b1);
      scalp_mesh.indices.push_back(a1);
    }
  }
}

/// Gentle organic lateral cross-flow wave (`+/- 2.5..5.5 mm` slow sinusoidal sweep + diagonal clump crossing)
/// strictly for young Hannah's crown/forehead strands so adjacent clumps overlap naturally instead of running
/// as uniform parallel vertical comb tines (`v258r2_hero05` -> `head_natural_background.png`).
inline float eval_hannah_crown_organic_lat_wave(const HairBuildState& st,
                                                const V3& root_p,
                                                uint32_t seed,
                                                float t,
                                                float front_z_w) noexcept {
  const float hs = st.h_scale;
  const float inv_hs = 1.0f / std::max(0.02f, hs);
  const float x_n = root_p.x * inv_hs;
  const float z_n = (root_p.z - st.head_c.z) * inv_hs;
  const float sx = (root_p.x >= -0.004f * hs) ? 1.0f : -1.0f;
  const float clump_ph = std::sin(x_n * 38.0f + z_n * 24.0f) * 1.45f +
                         std::cos(x_n * 76.0f - z_n * 31.0f) * 0.72f;
  const float strand_ph = rand_signed(seed + 41u) * 1.25f;
  const float env = std::sin(t * kPi) * smoothstep01(0.03f, 0.24f, t) * (1.0f - 0.32f * t);
  const float slow_s = std::sin(t * 1.65f * kPi + clump_ph + strand_ph * 0.55f) *
                       (0.0031f + 0.0019f * rand01(seed + 43u));
  const float diag_cross =
      (sx * (0.0016f + 0.0015f * smoothstep01(0.008f * hs, 0.048f * hs, std::fabs(root_p.x))) * front_z_w +
       rand_signed(seed + 47u) * (0.0015f + 0.0015f * front_z_w)) *
      std::sin(t * 1.15f * kPi + 0.35f);
  return clampf((slow_s + diag_cross) * env, -0.0055f, 0.0055f) * hs;
}

/// Soft natural brushed-back crown & supra-auricular temple volume for young Hannah Layer A/B bulk scalp
/// strands (tapers strictly to 0.0 mm across the front 20..25 mm of the hairline so roots lie silky flush,
/// then rises smoothly into lush brushed-back parietal crown & lateral temple loft while keeping nape tucked).
inline float eval_hannah_crown_temple_loft_m(float top_apex,
                                             float side_lat,
                                             float temple_lat,
                                             float front_z_w,
                                             float ridge_relief,
                                             bool is_cross_strand,
                                             float nape_hug,
                                             float loft_t,
                                             float t) noexcept {
  const float front_delay = 1.0f - front_z_w * (1.0f - smoothstep01(0.20f, 0.46f, t));
  const float temple_delay = 1.0f - temple_lat * (1.0f - smoothstep01(0.14f, 0.36f, t));
  const float crown_vol = 0.0036f + 0.0052f * top_apex + 0.0012f * front_z_w;
  const float temple_vol = (0.0044f * side_lat + 0.0024f * temple_lat) * (1.0f - 0.55f * nape_hug);
  const float base = std::max(0.0004f, crown_vol + temple_vol + ridge_relief * 1.25f + (is_cross_strand ? 0.0008f : 0.0f));
  return base * std::sin(t * kPi * 0.94f) * loft_t * front_delay * temple_delay * (1.0f - 0.76f * nape_hug);
}

/// Convenience 2-argument overload for clean 1-line hook in `hair_scalp_builder.cpp`.
inline void adjust_hannah_ponytail_tie_pt(const HairBuildState& st, V3& tie_pt) noexcept {
  adjust_hannah_ponytail_tie_pt(st, make_scalp_style_config(st.style), tie_pt);
}

/// Organic softly-rounded Scandinavian frontal hairline height Y(x) for young-adult HighPonytail.
/// Combines a graceful rounded oval dome arch, gentle central widow's-peak softness, and natural
/// temple-bay curvature (`head_natural_background.png` & `Side_view_left_head-part_2k.png`),
/// eliminating any flat straight-cut horizontal helmet bar across the forehead.
inline float hannah_oval_hairline_recess_y(const HairBuildState& st, float px) noexcept {
  const float hs = st.h_scale;
  const float ax = std::fabs(px);
  const float u_x = clamp01(ax / (0.064f * hs));
  const float oval_rise = 0.0266f * std::pow(clamp01(1.0f - u_x * u_x), 1.06f);
  // Gentle natural lateral temple-bay curvature rising smoothly around ax = 22..54 mm.
  const float temp_bay = 0.0072f * smoothstep01(0.018f * hs, 0.038f * hs, ax) *
                         (1.0f - smoothstep01(0.050f * hs, 0.068f * hs, ax));
  // Subtle soft organic widow's-peak central curve (-3.2 mm over +/- 15 mm, never a sharp V).
  const float center_soft = -0.0032f * std::exp(-std::pow(px / (0.015f * hs), 2.0f));
  const float lat_fade = 1.0f - smoothstep01(0.054f * hs, 0.074f * hs, ax);
  const float asym = 0.0012f * std::sin(px * 24.0f + 0.35f) * lat_fade;
  const float micro = (0.0016f * std::sin(px * 48.0f + 0.55f) +
                       0.0007f * std::cos(px * 112.0f - 0.70f) +
                       0.0003f * std::sin(px * 215.0f + 1.10f)) * kHannahHairlineSoftness * lat_fade;
  return st.head_c.y + (0.0566f + oval_rise + temp_bay + center_soft + asym + micro) * hs;
}

/// Anatomical anterior Z(y) border of Hannah's swept temple, temporal peak & pre-auricular sideburn
/// (`Side_right_head-part_best_skin_8k.png` + `HEAD_3D 84deg`), eliminating the bare pink pre-ear triangle.
inline float hannah_temple_front_z(const HairBuildState& st, float py) noexcept {
  const float hs = st.h_scale;
  const float dy = (py - st.ear_max_y) / hs;
  const float t_up = clamp01((dy + 0.024f) / 0.076f);
  const float z_sweep = 0.0075f + 0.0345f * std::pow(t_up, 0.88f);
  const float peak_bump = 0.0082f * std::exp(-std::pow((dy - 0.011f) / 0.0125f, 2.0f));
  const float recess_dip = -0.0052f * std::exp(-std::pow((dy - 0.032f) / 0.0105f, 2.0f));
  const float wave = 0.0014f * std::sin(dy * 155.0f + 0.40f) + 0.0008f * std::cos(dy * 310.0f - 0.80f);
  return st.ear_z_ant + (z_sweep + peak_bump + recess_dip + wave) * hs;
}

/// Smooth [0..1] occipital nape tuck weight burying the solid follicular under-cap beneath lower-nape skin
/// strictly below the lowered natural nape curve (kills jagged dark nape notch without exposing bare undercut!).
inline float hannah_nape_tuck_weight(const HairBuildState& st, const V3& p) noexcept {
  const float hs = st.h_scale;
  const float ax = std::fabs(p.x) / hs;
  const float post_w = 1.0f - smoothstep01(st.head_c.z - 0.022f * hs, st.head_c.z + 0.006f * hs, p.z);
  const float tuck_y = st.ear_min_y + (-0.0075f + 0.0055f * smoothstep01(0.020f, 0.058f, ax)) * hs;
  const float low_w = 1.0f - smoothstep01(tuck_y, tuck_y + 0.016f * hs, p.y);
  return post_w * low_w;
}

/// Smooth [0..1] organic U/W-curved occipital nape hairline emitter weight matching `head_back_transparent_background_2k.png`.
/// Extends smoothly into the retro-auricular mastoid zone behind the lower ear to eliminate any dark nape notch.
inline float hannah_nape_hairline_weight(const HairBuildState& st,
                                         const ScalpStyleConfig& cfg,
                                         const V3& p) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return 1.0f;
  const float hs = st.h_scale;
  if (p.z >= st.ear_z_post + 0.006f * hs) return 1.0f;
  const float ax = std::fabs(p.x) / hs;
  // Natural low occipital nape curve (~9 mm below earlobe at center, curving gently behind mastoid with no notch).
  const float nape_y0 = st.ear_min_y + (-0.0092f + 0.0052f * smoothstep01(0.022f, 0.058f, ax) +
                                        0.0012f * std::sin(p.x * 74.0f + 0.4f)) * hs;
  const float post_g = 1.0f - smoothstep01(st.ear_z_post - 0.014f * hs, st.ear_z_post + 0.006f * hs, p.z);
  return 1.0f - post_g * (1.0f - smoothstep01(nape_y0 - 0.0040f * hs, nape_y0 + 0.0110f * hs, p.y));
}

/// Smooth [0..1] forehead emitter weight for 1-line coordinator hook in `hair_scalp_builder.cpp`.
/// Graduated 16 mm density ramp (`soft_lo = 2.0 mm`, `soft_hi = 14.0 mm`) dissolves bulk clumps softly
/// behind the silky frontal baby-hair transition (zero abrupt helmet cut-off!).
inline float hannah_oval_hairline_weight(const HairBuildState& st,
                                         const ScalpStyleConfig& cfg,
                                         const V3& p) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return 1.0f;
  const float hs = st.h_scale;
  if (p.z <= st.head_c.z + 0.012f * hs) return 1.0f;
  const float z_gate = smoothstep01(st.head_c.z + 0.014f * hs, st.head_c.z + 0.042f * hs, p.z);
  const float y_lim = hannah_oval_hairline_recess_y(st, p.x);
  const float soft_lo = 0.0020f * hs;
  const float soft_hi = (0.0128f + 0.0014f * kHannahHairlineSoftness) * hs;
  return 1.0f - z_gate * (1.0f - smoothstep01(y_lim - soft_lo, y_lim + soft_hi, p.y));
}

/// Smooth [0..1] proximity to Hannah's actual curved frontal or temporal hairline border.
/// Covers a soft graduated 18 mm frontal transition & 16.5 mm temporal border.
inline float hannah_hairline_margin_01(const HairBuildState& st,
                                       const ScalpStyleConfig& cfg,
                                       const V3& p) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return 0.0f;
  const float hs = st.h_scale;
  float m_front = 0.0f;
  if (p.z > st.head_c.z + 0.012f * hs && std::fabs(p.x) < 0.068f * hs) {
    const float y_lim = hannah_oval_hairline_recess_y(st, p.x);
    const float dy = p.y - y_lim;
    if (dy >= -0.0045f * hs && dy <= 0.0135f * hs) {
      const float z_w = smoothstep01(st.head_c.z + 0.012f * hs, st.head_c.z + 0.036f * hs, p.z);
      const float band = smoothstep01(-0.0045f * hs, 0.0015f * hs, dy) *
                         (1.0f - smoothstep01(0.0050f * hs, 0.0135f * hs, dy));
      m_front = z_w * band;
    }
  }
  float m_temp = 0.0f;
  if (std::fabs(p.x) > 0.044f * hs &&
      p.y >= st.ear_max_y - 0.020f * hs && p.y <= st.ear_max_y + 0.056f * hs) {
    const float z_tf = hannah_temple_front_z(st, p.y);
    const float dz = z_tf - p.z;
    if (dz >= -0.0040f * hs && dz <= 0.0125f * hs) {
      m_temp = smoothstep01(-0.0040f * hs, 0.0015f * hs, dz) *
               (1.0f - smoothstep01(0.0042f * hs, 0.0125f * hs, dz));
    }
  }
  return std::max(m_front, m_temp);
}

/// Organic micro-undulation along Hannah's curved hairline without double-recessing above `y_lim`.
inline V3 hannah_hairline_micro_arch(const HairBuildState& st,
                                     const ScalpStyleConfig& cfg,
                                     const V3& p,
                                     const V3& n) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return {0.0f, 0.0f, 0.0f};
  const float hs = st.h_scale;
  const float fz = smoothstep01(st.head_c.z + 0.016f * hs, st.head_c.z + 0.052f * hs, p.z);
  if (fz <= 0.001f) return {0.0f, 0.0f, 0.0f};
  const float lat_fade = 1.0f - smoothstep01(0.058f * hs, 0.080f * hs, std::fabs(p.x));
  const float wave = (0.0013f * std::sin(p.x * 58.0f + 0.45f) +
                      0.0007f * std::cos(p.x * 136.0f - 0.85f) +
                      0.0003f * std::sin(p.x * 260.0f + 1.30f)) * lat_fade;
  const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - n * dot3(V3{0.0f, 0.68f, -0.73f}, n));
  return up_back * (wave * fz * hs);
}

/// Pushes a ponytail or long wisp point cleanly outside live neck, shoulder and upper-thorax capsules.
inline V3 push_outside_neck_and_thorax(const HairBuildState& st, V3 q, float extra_clr_m) noexcept {
  for (const auto& cap : st.phys_rig.capsules) {
    const V3 a{cap.a[0], cap.a[1], cap.a[2]};
    const V3 b{cap.b[0], cap.b[1], cap.b[2]};
    const V3 ab = b - a;
    const float ab2 = dot3(ab, ab);
    const float t = (ab2 > 1e-8f) ? clamp01(dot3(q - a, ab) / ab2) : 0.0f;
    const V3 closest = a + ab * t;
    const V3 d = q - closest;
    const float dist = len3(d);
    const float r_lim = cap.radius_m + extra_clr_m;
    if (dist < r_lim) {
      const V3 push_dir = (dist > 1e-5f) ? (d * (1.0f / dist)) : V3{0.0f, 0.0f, -1.0f};
      q = closest + push_dir * r_lim;
    }
  }
  return q;
}

/// True when a live head-face vertex lies inside the anatomical ear pinna oval (zero ear-cartilage roots,
/// while preserving all 340 pre-auricular & supra-auricular temple skin vertices where ear FACS weights bleed).
inline bool hannah_is_ear_pinna_vert(const HairBuildState& st, size_t vi) noexcept {
  if (st.atlas->facs_weights[vi * 8u + 7u] > 16u &&
      std::fabs(st.atlas->pos_female[vi * 3u]) > 0.0768f &&
      st.atlas->pos_female[vi * 3u + 1u] <= 1.630f) {
    return true;
  }
  const float hs = st.h_scale;
  const V3& p = st.f_pos[vi];
  if (std::fabs(p.x) <= st.ear_x_root - 0.0055f * hs) return false;
  const float ey_c = 0.5f * (st.ear_min_y + st.ear_max_y);
  const float ez_c = 0.5f * (st.ear_z_post + st.ear_z_ant);
  const float ery = std::max(0.016f * hs, 0.5f * (st.ear_max_y - st.ear_min_y) + 0.0018f * hs);
  const float erz = std::max(0.012f * hs, 0.5f * (st.ear_z_ant - st.ear_z_post) + 0.0018f * hs);
  const float edy = (p.y - ey_c) / ery;
  const float edz = (p.z - ez_c) / erz;
  return (edy * edy + edz * edz < 1.0f);
}

/// Emits Hannah's swept temple, temporal-peak, supra-auricular sulcus bridge, and brushed
/// fronto-parietal crown loft (called alongside the coherent frontal ribbons & studio ear wisps
/// from `hannah_ponytail_waves.h`).
inline void emit_hannah_temple_and_crown_loft(HairBuildState& st,
                                              ProceduralBoneMesh& scalp_mesh,
                                              const V3& tie_pt) {
  const float hs = st.h_scale;
  const V3 u1 = norm3(tie_pt - st.head_c);
  const float off1 = std::max(0.001f * hs, len3(tie_pt - st.head_c) - st.collider.query_radius(u1));

  auto snap_skull = [&](const V3& p, float clr_m) -> V3 {
    const V3 d = p - st.collider.center;
    const float r = len3(d);
    if (r < 1e-4f) return p;
    const V3 u = d * (1.0f / r);
    return st.collider.center + u * (st.collider.query_radius(u) + clr_m);
  };
  auto safe_lat = [](const V3& v) noexcept -> V3 {
    const V3 ref = (std::fabs(v.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, 0.0f, -1.0f};
    return norm3(cross3(v, ref));
  };

  std::vector<V3> sp;
  std::vector<V3> fsp;
  sp.reserve(18u);
  fsp.reserve(18u);

  // --------------------------------------------------------------------------------------------
  // 2. Swept Temple, Temporal-Peak & Pre-Auricular Sideburn Coverage (Kills Bald Pre-Ear Triangle!)
  //    Routes strands cleanly up-and-over the upper ear helix groove toward `tie_pt` (zero ear clip).
  // --------------------------------------------------------------------------------------------
  for (int side = 0; side < 2; ++side) {
    const float s = (side == 0) ? 1.0f : -1.0f;
    std::vector<uint32_t> temp_full_v;
    std::vector<uint32_t> temp_edge_v;
    temp_full_v.reserve(256u);
    temp_edge_v.reserve(256u);
    for (size_t i = 0u; i < st.nv; ++i) {
      if (hannah_is_ear_pinna_vert(st, i)) continue;
      const V3& p = st.f_pos[i];
      if (p.x * s < 0.044f * hs) continue;
      if (p.y < st.ear_max_y - 0.025f * hs || p.y > st.ear_max_y + 0.056f * hs) continue;
      const float z_tf = hannah_temple_front_z(st, p.y);
      const bool supra_sulcus = (p.y >= st.ear_max_y - 0.0065f * hs && p.y <= st.ear_max_y + 0.026f * hs &&
                                 p.z >= st.ear_z_post - 0.022f * hs && p.z <= st.ear_z_ant + 0.012f * hs);
      if (!supra_sulcus && (p.z < st.ear_z_ant - 0.014f * hs || p.z > z_tf + 0.009f * hs)) continue;
      if (supra_sulcus || (p.y >= st.ear_max_y - 0.019f * hs && p.z <= z_tf + 0.003f * hs)) {
        temp_full_v.push_back(static_cast<uint32_t>(i));
        // Double-weight lower/mid temporal-peak & supra-auricular sulcus so zero bare skin triangle opens above ear.
        if (supra_sulcus || (p.y <= st.ear_max_y + 0.022f * hs && p.z >= st.ear_z_ant - 0.004f * hs)) {
          temp_full_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (p.z >= z_tf - 0.009f * hs && p.z <= z_tf + 0.009f * hs) {
        temp_edge_v.push_back(static_cast<uint32_t>(i));
      }
    }

    // 2a. Full-density swept blonde temple & pre-auricular ribbons hugging the superior auricular sulcus cleanly.
    if (!temp_full_v.empty()) {
      const int n_sweep = static_cast<int>(std::max(160.0f, 500.0f * st.dens_sc));
      for (int ti = 0; ti < n_sweep; ++ti) {
        const uint32_t tseed = 0x5B21u + static_cast<uint32_t>((side * 1024 + ti) * 2654435761u);
        const uint32_t vi = temp_full_v[(static_cast<size_t>(ti) * 747796405u) % temp_full_v.size()];
        const V3 rn = st.f_nrm[vi];
        const V3 ju = safe_lat(rn);
        const V3 jv = norm3(cross3(rn, ju));
        V3 r0 = st.f_pos[vi] + ju * (rand_signed(tseed + 1u) * 0.0034f * hs) +
                jv * (rand_signed(tseed + 2u) * 0.0036f * hs);
        // Organic tight anterior temporal-edge staggering (clean silky transition, zero grainy fuzz band).
        const float z_tf = hannah_temple_front_z(st, r0.y);
        const float dist_front = z_tf - r0.z;
        const float edge_w = 1.0f - smoothstep01(0.0f, 0.010f * hs, dist_front);
        if (edge_w > 0.01f) {
          r0.z -= (-0.0014f + 0.0052f * std::pow(rand01(tseed + 3u), 0.85f)) * edge_w * hs;
        }
        r0 = snap_skull(r0, 0.00038f * hs);

        const float low_pre_w = 1.0f - smoothstep01(st.ear_max_y - 0.016f * hs, st.ear_max_y + 0.008f * hs, r0.y);
        const float y_hi_frac = clamp01((r0.y - (st.ear_max_y - 0.018f * hs)) / (0.072f * hs));
        // Tightly seated supra-auricular sulcus waypoint right over upper ear crease closes the bare
        // triangular skin pocket above/behind the helix while staying strictly medial to the outer ear pinna!
        const V3 over_pt{
            s * (st.ear_x_root - 0.0076f * hs),
            st.ear_max_y + (0.0022f + 0.024f * y_hi_frac) * hs,
            st.ear_z_ant - (0.0075f + 0.0145f * (1.0f - y_hi_frac)) * hs,
        };
        const bool behind_over = (r0.z < over_pt.z - 0.002f * hs);
        const V3 u0 = norm3(r0 - st.head_c);
        const V3 u_over = norm3(over_pt - st.head_c);
        const float reach_t = 1.0f - 0.34f * low_pre_w * (0.35f + 0.65f * rand01(tseed + 4u));

        float lock_frac = 0.0f;
        float lock_crest = 0.0f;
        eval_ponytail_combed_ribbon(std::atan2(r0.y - st.head_c.y, r0.z - st.head_c.z + 1e-4f), lock_frac, lock_crest);
        const float loft_t = (0.0034f + 0.0046f * y_hi_frac + 0.0018f * std::max(0.0f, lock_crest)) *
                             (1.0f - 0.55f * low_pre_w) * hs;
        const float wph = rand01(tseed + 5u) * 2.0f * kPi;

        sp.clear();
        sp.push_back(r0);
        constexpr int kSteps = 9;
        for (int k = 1; k <= kSteps; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kSteps);
          const float t = u * reach_t;
          const V3 dt = behind_over
                            ? geodesic_slerp_dir(u0, u1, t)
                            : geodesic_slerp_dir(geodesic_slerp_dir(u0, u_over, t),
                                                 geodesic_slerp_dir(u_over, u1, t), t);
          const float sm_t = t * t * (3.0f - 2.0f * t);
          const float env = std::sin(u * kPi) * smoothstep01(0.14f, 0.42f, u);
          const float r_off = 0.00028f * hs * (1.0f - sm_t) + off1 * sm_t * (1.0f - 0.55f * low_pre_w) + loft_t * env;
          V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off) +
                 V3{0.0f, (-lock_frac * 0.0020f + std::sin(u * 1.7f * kPi + wph) * 0.0009f) * env * hs, 0.0f};
          if (t < 0.90f) {
            q = st.deflect_around_auricles(q);
            q = st.collider.push_outside(q, (0.00045f + 0.00110f * smoothstep01(0.04f, 0.28f, u)) * hs);
            q = st.deflect_around_auricles(q);
          }
          sp.push_back(q);
        }
        smooth_hair_spine_c2(sp, 2);
        for (size_t k = 1u; k + 1u < sp.size(); ++k) {
          sp[k] = st.collider.push_outside(st.deflect_around_auricles(sp[k]), 0.00055f * hs);
        }
        const uint8_t mat = st.pick_strand_mat(tseed, r0, false);
        const float ao0 = clampf(0.55f + 0.05f * edge_w + 0.02f * low_pre_w + 0.08f * lock_crest, 0.50f, 0.68f);
        const float ao1 = clampf(0.66f + 0.10f * lock_crest, 0.58f, 0.77f);
        if ((ti % 4) == 0 && low_pre_w < 0.55f) {
          emit_tapered_strand_tube(scalp_mesh, sp, 0.00026f * st.shaft_scale * hs, 1.38f,
                                   mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(tseed + 6u) * 0.05f, false);
        }
        fsp.resize(sp.size());
        const int n_sf = (low_pre_w > 0.45f) ? 3 : 3;
        for (int sf = 0; sf < n_sf; ++sf) {
          const uint32_t ss = tseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
          const float ang = static_cast<float>(sf) * (2.0f * kPi / static_cast<float>(n_sf)) + rand01(ss + 1u) * 0.65f;
          const float off_m = (0.00018f + 0.00022f * rand01(ss + 2u)) * hs;
          for (size_t k = 0u; k < sp.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(sp.size() - 1u);
            const float env = 0.25f + 0.75f * std::sin(uk * kPi);
            const V3 dn = norm3(sp[k] - st.head_c);
            V3 qs = sp[k] + V3{0.0f, std::cos(ang) * off_m * env, std::sin(ang) * off_m * 0.65f * env} +
                    dn * (0.00026f * env * hs);
            if (k > 0u && k + 1u < sp.size()) {
              qs = st.collider.push_outside(st.deflect_around_auricles(qs), 0.00055f * hs);
            }
            fsp[k] = qs;
          }
          const float fr = ((low_pre_w > 0.45f) ? (0.000026f + 0.000009f * rand01(ss + 3u))
                                                : (0.000030f + 0.000012f * rand01(ss + 3u))) *
                           (1.0f - 0.10f * edge_w) * st.shaft_scale * hs;
          emit_native_hair_curve(scalp_mesh, fsp, fr, mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(ss + 4u) * 0.05f);
        }
        ++st.res.scalp_strands;
      }
    }

    // 2b. Coherent silky sweeping temporal-peak & pre-auricular baby-hair ribbons (length 26..50 mm,
    //     42..54 um fiber diameter in tightly bundled 3-fiber ribbons -> zero speckled aliasing!).
    const auto& edge_src = temp_edge_v.empty() ? temp_full_v : temp_edge_v;
    if (!edge_src.empty()) {
      const int n_sb = static_cast<int>(std::max(56.0f, 150.0f * st.dens_sc));
      for (int bi = 0; bi < n_sb; ++bi) {
        const uint32_t bseed = 0x5E91u + static_cast<uint32_t>((side * 1024 + bi) * 2246822519u);
        const uint32_t vi = edge_src[(static_cast<size_t>(bi) * 374761393u) % edge_src.size()];
        const V3 rn = st.f_nrm[vi];
        const V3 jv = norm3(cross3(rn, safe_lat(rn)));
        V3 r0 = st.f_pos[vi] + jv * (rand_signed(bseed + 1u) * 0.0028f * hs);
        const float z_tf = hannah_temple_front_z(st, r0.y);
        r0.z = z_tf + (-0.0060f + 0.0082f * std::pow(rand01(bseed + 2u), 0.84f)) * hs;
        r0 = snap_skull(r0, 0.00050f * hs);
        const bool is_lower_sb = (r0.y < st.ear_max_y - 0.003f * hs);
        const float blen = (is_lower_sb ? (0.022f + 0.016f * rand01(bseed + 3u))
                                        : (0.030f + 0.022f * rand01(bseed + 3u))) * hs;
        const V3 sw_dir = is_lower_sb
                              ? norm3(V3{-s * 0.06f, 0.08f + 0.24f * rand01(bseed + 4u), -0.94f})
                              : norm3(V3{-s * 0.08f, 0.28f + 0.24f * rand01(bseed + 4u), -0.90f});
        const float ph = rand01(bseed + 5u) * 2.0f * kPi;
        sp.clear();
        sp.push_back(r0);
        V3 cur = r0;
        constexpr int kBS = 7;
        for (int k = 1; k <= kBS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kBS);
          const V3 sn = norm3(cur - st.collider.center);
          const V3 tang = norm3(sw_dir - sn * dot3(sw_dir, sn));
          const V3 blat = norm3(cross3(tang, sn));
          V3 q = cur + tang * (blen / static_cast<float>(kBS)) +
                 blat * (std::sin(u * 1.4f * kPi + ph) * 0.00050f * hs);
          q = snap_skull(st.deflect_around_auricles(q), (0.00052f + 0.00055f * std::sin(u * kPi)) * hs);
          sp.push_back(q);
          cur = q;
        }
        smooth_hair_spine_c2(sp, 1);
        const uint8_t bmat = st.pick_strand_mat(bseed, r0, false);
        for (int sf = 0; sf < 3; ++sf) {
          const uint32_t ss = bseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
          fsp = sp;
          const float dy_s = (static_cast<float>(sf) - 1.0f) * 0.00010f * hs;
          for (size_t k = 1u; k < fsp.size(); ++k) {
            fsp[k] = st.collider.push_outside(st.deflect_around_auricles(fsp[k] + V3{0.0f, dy_s, 0.0f}), 0.00052f * hs);
          }
          emit_native_hair_curve(
              scalp_mesh, fsp, (0.0000255f + 0.0000075f * rand01(ss + 6u)) * st.shaft_scale * hs,
              bmat, 4u, 4u, 1.0f, 0.60f, 0.74f, rand_signed(ss + 7u) * 0.04f);
        }
        ++st.res.scalp_strands;
      }
    }

    // 2c. Dedicated supra-/retro-auricular sulcus bridge sealing the pale skin wedge right above/behind
    //     the upper ear helix (`hero08` & `hero09`), strictly above & medial/posterior to lower ear lobe!
    {
      std::vector<uint32_t> sulc_v;
      sulc_v.reserve(128u);
      for (size_t i = 0u; i < st.nv; ++i) {
        if (hannah_is_ear_pinna_vert(st, i)) continue;
        const V3& p = st.f_pos[i];
        if (p.x * s >= 0.046f * hs &&
            p.y >= st.ear_max_y - 0.0040f * hs && p.y <= st.ear_max_y + 0.018f * hs &&
            p.z >= st.ear_z_post - 0.0265f * hs && p.z <= st.ear_z_ant + 0.0035f * hs &&
            (p.y >= st.ear_max_y + 0.0010f * hs || p.z <= st.ear_z_post - 0.0025f * hs)) {
          sulc_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (!sulc_v.empty()) {
        const int n_sulc = static_cast<int>(std::max(64.0f, 200.0f * st.dens_sc));
        for (int si = 0; si < n_sulc; ++si) {
          const uint32_t sseed = 0x5C71u + static_cast<uint32_t>((side * 512 + si) * 2654435761u);
          const uint32_t vi = sulc_v[(static_cast<size_t>(si) * 747796405u) % sulc_v.size()];
          const V3 rn = st.f_nrm[vi];
          const V3 ju = safe_lat(rn);
          const V3 jv = norm3(cross3(rn, ju));
          V3 r0 = snap_skull(st.deflect_around_auricles(st.f_pos[vi] + ju * (rand_signed(sseed + 1u) * 0.0025f * hs) +
                             jv * (rand_signed(sseed + 2u) * 0.0025f * hs)), 0.00050f * hs);
          const V3 u0 = norm3(r0 - st.head_c);
          sp.clear();
          sp.push_back(r0);
          constexpr int kSS = 8;
          for (int k = 1; k <= kSS; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(kSS);
            const V3 dt = geodesic_slerp_dir(u0, u1, t);
            const float sm_t = t * t * (3.0f - 2.0f * t);
            const float r_off = 0.00050f * hs * (1.0f - sm_t) + off1 * sm_t + 0.00095f * std::sin(t * kPi) * hs;
            V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off);
            if (q.y < st.ear_max_y + 0.011f * hs && q.z > st.ear_z_post - 0.0145f * hs && q.z < st.ear_z_ant + 0.004f * hs) {
              const float max_x_sulc = st.ear_x_root - 0.0055f * hs;
              if (q.x * s > max_x_sulc) q.x = s * max_x_sulc;
            }
            q = st.collider.push_outside(st.deflect_around_auricles(q), 0.00052f * hs);
            sp.push_back(q);
          }
          smooth_hair_spine_c2(sp, 2);
          const uint8_t smat = st.pick_strand_mat(sseed, r0, false);
          for (int sf = 0; sf < 3; ++sf) {
            const uint32_t fs = sseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
            fsp = sp;
            const float dy_j = (static_cast<float>(sf) - 1.0f) * 0.00014f * hs;
            for (size_t k = 1u; k + 1u < fsp.size(); ++k) {
              const float sv = std::sin(static_cast<float>(k) / static_cast<float>(fsp.size() - 1u) * kPi);
              fsp[k].y += dy_j * sv;
            }
            emit_native_hair_curve(
                scalp_mesh, fsp, (0.000027f + 0.000011f * rand01(fs + 2u)) * st.shaft_scale * hs,
                smat, 4u, 4u, 1.0f, 0.56f, 0.74f, rand_signed(fs + 3u) * 0.06f);
          }
          ++st.res.scalp_strands;
        }
      }
    }

    // 2d. Retro-auricular mastoid & lower-nape fill bridge closing the tiny dark nape notch right behind
    //     the lower ear (`hero08` side profile), with >= 0.5 mm scalp/neck clearance and zero ear piercing.
    {
      std::vector<uint32_t> mast_v;
      mast_v.reserve(160u);
      for (size_t i = 0u; i < st.nv; ++i) {
        if (hannah_is_ear_pinna_vert(st, i)) continue;
        const V3& p = st.f_pos[i];
        if (p.x * s >= 0.036f * hs &&
            p.y >= st.ear_min_y - 0.0095f * hs && p.y <= st.ear_max_y - 0.0010f * hs &&
            p.z >= st.ear_z_post - 0.032f * hs && p.z <= st.ear_z_post + 0.0045f * hs) {
          mast_v.push_back(static_cast<uint32_t>(i));
          if (p.z >= st.ear_z_post - 0.014f * hs && p.y <= st.ear_min_y + 0.022f * hs) {
            mast_v.push_back(static_cast<uint32_t>(i));
          }
        }
      }
      if (!mast_v.empty()) {
        const int n_mast = static_cast<int>(std::max(72.0f, 180.0f * st.dens_sc));
        for (int mi = 0; mi < n_mast; ++mi) {
          const uint32_t mseed = 0x5D31u + static_cast<uint32_t>((side * 512 + mi) * 2246822519u);
          const uint32_t vi = mast_v[(static_cast<size_t>(mi) * 374761393u) % mast_v.size()];
          const V3 rn = st.f_nrm[vi];
          const V3 ju = safe_lat(rn);
          const V3 jv = norm3(cross3(rn, ju));
          V3 r0 = st.f_pos[vi] + ju * (rand_signed(mseed + 1u) * 0.0022f * hs) +
                  jv * (rand_signed(mseed + 2u) * 0.0024f * hs);
          r0 = snap_skull(st.deflect_around_auricles(r0), 0.00052f * hs);
          const V3 u0 = norm3(r0 - st.head_c);
          sp.clear();
          sp.push_back(r0);
          constexpr int kMS = 8;
          for (int k = 1; k <= kMS; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(kMS);
            const V3 dt = geodesic_slerp_dir(u0, u1, t);
            const float sm_t = t * t * (3.0f - 2.0f * t);
            const float r_off = 0.00052f * hs * (1.0f - sm_t) + off1 * sm_t + 0.00075f * std::sin(t * kPi) * hs;
            V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off);
            q = st.collider.push_outside(st.deflect_around_auricles(q), 0.00055f * hs);
            q = push_outside_neck_and_thorax(st, q, 0.0012f * hs);
            sp.push_back(q);
          }
          smooth_hair_spine_c2(sp, 2);
          const uint8_t mmat = st.pick_strand_mat(mseed, r0, false);
          for (int sf = 0; sf < 3; ++sf) {
            const uint32_t fs = mseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
            fsp = sp;
            const float off_s = (static_cast<float>(sf) - 1.0f) * 0.00011f * hs;
            for (size_t k = 1u; k + 1u < fsp.size(); ++k) {
              const float sv = std::sin(static_cast<float>(k) / static_cast<float>(fsp.size() - 1u) * kPi);
              fsp[k].y += off_s * sv;
              fsp[k].z += off_s * 0.65f * sv;
              fsp[k] = st.collider.push_outside(st.deflect_around_auricles(fsp[k]), 0.00052f * hs);
            }
            emit_native_hair_curve(
                scalp_mesh, fsp, (0.000026f + 0.000008f * rand01(fs + 2u)) * st.shaft_scale * hs,
                mmat, 4u, 4u, 1.0f, 0.56f, 0.74f, rand_signed(fs + 3u) * 0.05f);
          }
          ++st.res.scalp_strands;
        }
      }
    }
  }

  // --------------------------------------------------------------------------------------------
  // 3. Soft Fuller Natural Fronto-Parietal Crown Loft & Brushed Side-Volume Bridge into `tie_pt`
  // --------------------------------------------------------------------------------------------
  {
    std::vector<uint32_t> crown_v;
    crown_v.reserve(640u);
    for (size_t i = 0u; i < st.nv; ++i) {
      if (hannah_is_ear_pinna_vert(st, i) || st.atlas->follicles[i * 4u] < 92u) continue;
      const V3& p = st.f_pos[i];
      if (p.y > st.ear_max_y + 0.008f * hs && p.z > st.head_c.z - 0.058f * hs &&
          (p.z <= st.head_c.z + 0.020f * hs || p.y >= hannah_oval_hairline_recess_y(st, p.x) + 0.003f * hs)) {
        crown_v.push_back(static_cast<uint32_t>(i));
      }
    }
    const int n_crown = crown_v.empty() ? 0 : static_cast<int>(std::max(140.0f, 480.0f * st.dens_sc));
    for (int ci = 0; ci < n_crown; ++ci) {
      const uint32_t cseed = 0xC801u + static_cast<uint32_t>(ci * 2654435761u);
      const uint32_t vi = crown_v[(static_cast<size_t>(ci) * 747796405u) % crown_v.size()];
      const V3 rn = st.f_nrm[vi];
      const V3 ju = safe_lat(rn);
      const V3 jv = norm3(cross3(rn, ju));
      const V3 r0 = snap_skull(st.f_pos[vi] + ju * (rand_signed(cseed + 1u) * 0.0034f * hs) +
                               jv * (rand_signed(cseed + 2u) * 0.0034f * hs), 0.00040f * hs);
      const V3 d0 = r0 - st.head_c;
      const V3 u0 = d0 * (1.0f / std::max(0.02f, len3(d0)));
      float lock_frac = 0.0f;
      float lock_crest = 0.0f;
      eval_ponytail_combed_ribbon(std::atan2(r0.x, r0.z - st.head_c.z + 1e-4f), lock_frac, lock_crest);
      const float crown_top_w = smoothstep01(0.28f, 0.84f, u0.y);
      const float front_parietal_w = smoothstep01(-0.08f, 0.56f, u0.z) * smoothstep01(0.22f, 0.78f, u0.y);
      const float side_vol_w = smoothstep01(0.34f, 0.78f, std::fabs(u0.x)) * (1.0f - 0.50f * crown_top_w);
      // Fuller natural brushed-back crown & upper-temple volume matching 2K front/side refs & HEAD_3D.
      const float loft_peak = (0.0044f + 0.0048f * crown_top_w + 0.0024f * front_parietal_w +
                               0.0044f * side_vol_w + 0.0024f * std::max(0.0f, lock_crest)) * hs;
      const float wave_ph = rand01(cseed + 3u) * 2.0f * kPi;
      sp.clear();
      sp.push_back(r0);
      constexpr int kCS = 9;
      for (int k = 1; k <= kCS; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kCS);
        const V3 dt = geodesic_slerp_dir(u0, u1, t);
        const float sm_t = t * t * (3.0f - 2.0f * t);
        const float arch_env = std::sin(t * kPi) *
                               smoothstep01(0.16f + 0.14f * front_parietal_w, 0.44f + 0.14f * front_parietal_w, t);
        const float r_off = 0.00040f * hs * (1.0f - sm_t) + off1 * sm_t + loft_peak * arch_env;
        const float side_damp = 1.0f - 0.45f * smoothstep01(0.42f, 0.78f, std::fabs(dt.x));
        const float org_lat = eval_hannah_crown_organic_lat_wave(st, r0, cseed, t, front_parietal_w) * side_damp;
        V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off) +
               safe_lat(dt) * (org_lat + (-lock_frac * 0.0026f + std::sin(t * 1.8f * kPi + wave_ph) * 0.0008f) * arch_env * hs);
        if (t < 0.90f) q = st.deflect_around_auricles(st.collider.push_outside(st.deflect_around_auricles(q), 0.00060f * hs));
        sp.push_back(q);
      }
      smooth_hair_spine_c2(sp, 2);
      for (size_t k = 1u; k + 1u < sp.size(); ++k) {
        sp[k] = st.collider.push_outside(st.deflect_around_auricles(sp[k]), 0.00055f * hs);
      }
      const uint8_t mat = st.pick_strand_mat(cseed, r0, false);
      const float ao0 = clampf(0.55f + 0.09f * lock_crest, 0.51f, 0.67f);
      const float ao1 = clampf(0.67f + 0.09f * lock_crest, 0.60f, 0.77f);
      if ((ci % 3) == 0) {
        emit_tapered_strand_tube(scalp_mesh, sp, 0.00030f * st.shaft_scale * hs, 1.40f,
                                 mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(cseed + 4u) * 0.06f, false);
      }
      fsp.resize(sp.size());
      for (int sf = 0; sf < 2; ++sf) {
        const uint32_t ss = cseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
        const float ang = static_cast<float>(sf) * kPi + rand01(ss + 1u) * 1.1f;
        const float off_m = (0.00042f + 0.00052f * rand01(ss + 2u)) * hs;
        for (size_t k = 0u; k < sp.size(); ++k) {
          const float env = std::sin(static_cast<float>(k) / static_cast<float>(sp.size() - 1u) * kPi);
          const V3 dn = norm3(sp[k] - st.head_c);
          V3 qs = sp[k] + safe_lat(dn) * (std::cos(ang) * off_m * env) + dn * (std::sin(ang) * off_m * 0.45f * env);
          if (k > 0u && k + 1u < sp.size()) qs = st.collider.push_outside(st.deflect_around_auricles(qs), 0.00060f * hs);
          fsp[k] = qs;
        }
        emit_native_hair_curve(scalp_mesh, fsp, (0.000038f + 0.000020f * rand01(ss + 3u)) * st.shaft_scale * hs,
                               mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(ss + 4u) * 0.07f);
      }
      ++st.res.scalp_strands;
    }
  }
}

/// Young-Hannah volumetric canopy self-shadowing pass (Round-5 Scandinavian Honey-Ash Blonde sweet spot):
///   - Preserves matte-black hair elastic (`ao < 0.14f`) verbatim.
///   - Balances scalp/root AO into `0.45..0.64` (authentic medium honey-ash blonde roots, right between Round 3
///     espresso and Round 4 bleached platinum) with warm golden-blonde outer streaks up to `0.78..0.84`.
///   - Keeps occipital nape softly lit (`-7%`) with balanced free-tail depth (`0.44..0.84`).
inline void apply_hannah_canopy_self_shadowing(const HairBuildState& st,
                                               ProceduralBoneMesh& scalp_mesh) {
  constexpr int kCPhi = HeadSurfaceCollider::kPhi;
  constexpr int kCTh = HeadSurfaceCollider::kTheta;
  std::array<float, kCPhi * kCTh> r_canopy{};
  r_canopy.fill(0.0f);
  const float hs = st.h_scale;
  const size_t snv = scalp_mesh.positions.size() / 3u;
  for (size_t i = 0u; i < snv; ++i) {
    const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
    const V3 d = p - st.collider.center;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float ph = std::atan2(d.x, d.z);
    const float th = std::acos(clampf(d.y / r, -1.0f, 1.0f));
    const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kCPhi)), 0, kCPhi - 1);
    const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kCTh)), 0, kCTh - 1);
    float& cell = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
    if (r > cell) cell = r;
  }
  for (int spass = 0; spass < 2; ++spass) {
    auto sm = r_canopy;
    for (int it = 0; it < kCTh; ++it) {
      for (int ip = 0; ip < kCPhi; ++ip) {
        const float c0 = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
        if (c0 <= 1e-5f) continue;
        float acc = c0 * 2.0f, w = 2.0f;
        const float cl = r_canopy[static_cast<size_t>(it * kCPhi + ((ip + kCPhi - 1) % kCPhi))];
        const float cr = r_canopy[static_cast<size_t>(it * kCPhi + ((ip + 1) % kCPhi))];
        if (cl > 1e-5f) { acc += cl; w += 1.0f; }
        if (cr > 1e-5f) { acc += cr; w += 1.0f; }
        if (it > 0 && r_canopy[static_cast<size_t>((it - 1) * kCPhi + ip)] > 1e-5f) {
          acc += r_canopy[static_cast<size_t>((it - 1) * kCPhi + ip)]; w += 1.0f;
        }
        if (it + 1 < kCTh && r_canopy[static_cast<size_t>((it + 1) * kCPhi + ip)] > 1e-5f) {
          acc += r_canopy[static_cast<size_t>((it + 1) * kCPhi + ip)]; w += 1.0f;
        }
        sm[static_cast<size_t>(it * kCPhi + ip)] = acc / w;
      }
    }
    r_canopy = sm;
  }
  auto sample_canopy = [&](float ph, float th) noexcept -> float {
    const float fp = ((ph + kPi) / (2.0f * kPi)) * static_cast<float>(kCPhi) - 0.5f;
    const float ft = (th / kPi) * static_cast<float>(kCTh) - 0.5f;
    const int ip0 = ((static_cast<int>(std::floor(fp)) % kCPhi) + kCPhi) % kCPhi;
    const int ip1 = (ip0 + 1) % kCPhi;
    const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kCTh - 1);
    const int it1 = std::min(kCTh - 1, it0 + 1);
    const float tx = fp - std::floor(fp);
    const float ty = clamp01(ft - static_cast<float>(it0));
    const float c00 = r_canopy[static_cast<size_t>(it0 * kCPhi + ip0)];
    const float c10 = r_canopy[static_cast<size_t>(it0 * kCPhi + ip1)];
    const float c01 = r_canopy[static_cast<size_t>(it1 * kCPhi + ip0)];
    const float c11 = r_canopy[static_cast<size_t>(it1 * kCPhi + ip1)];
    return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
  };
  const uint8_t kPigmentStrand = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  const uint8_t kGrayStrand = static_cast<uint8_t>(BoneMaterialKind::HairStrandGray);
  auto shade_ao = [&](const V3& p, float ao_in, bool is_curve, uint8_t mat_id) noexcept -> float {
    // Preserve matte-black hair elastic (`ao = 0.08f` lash band) strictly untouched!
    if (ao_in < 0.14f) return ao_in;
    const bool is_pig = (mat_id == kPigmentStrand);
    const float ao_min = is_pig ? 0.515f : 0.48f;
    const V3 d = p - st.collider.center;
    const float r = len3(d);
    if (r < 1e-4f) return clampf(ao_in, ao_min, 0.775f);
    const V3 dir = d * (1.0f / r);
    const float r_out = sample_canopy(std::atan2(dir.x, dir.z), std::acos(clampf(dir.y, -1.0f, 1.0f)));
    const float h_skull = std::max(0.0f, r - st.collider.query_radius(dir));
    const float free_tail = smoothstep01(0.028f * hs, 0.062f * hs, h_skull);
    const float depth_in = std::max(0.0f, r_out - r) * (1.0f - 0.94f * free_tail);
    const float canopy_vis = std::exp(-depth_in / std::max(0.004f, 0.0115f * hs));
    if (is_pig) {
      // Unified Northern-German medium honey-ash blonde: soft ash-blonde roots (`0.52..0.64`,
      // zero dark espresso buzz-cut rim!) harmonizing smoothly with warm honey-ash crown &
      // ponytail ribbons (`0.60..0.77`, strictly <= 0.775 to prevent chalky-white TT blowout!).
      const float root_elev = smoothstep01(0.0004f * hs, 0.0042f * hs, h_skull);
      const float skull_vis = (is_curve ? 0.92f : 0.89f) + (is_curve ? 0.08f : 0.11f) * root_elev;
      const float nape_vis = 1.0f - 0.030f * (1.0f - free_tail) * smoothstep01(0.10f, -0.58f, dir.y);
      const float can_mix = 0.80f + 0.20f * canopy_vis;
      const float front_soft = 0.052f * smoothstep01(0.26f, 0.62f, dir.z) * (1.0f - free_tail) *
                               (1.0f - 0.50f * root_elev);
      const float sun_crown = 0.058f * canopy_vis * (0.50f + 0.50f * root_elev) *
                              smoothstep01(-0.12f, 0.70f, dir.y) * (1.0f - free_tail);
      const float scalp_ao = ao_in * can_mix * skull_vis * nape_vis + sun_crown + front_soft;
      const float tail_ao = ao_in * (0.87f + 0.08f * canopy_vis);
      const float ao_out = scalp_ao * (1.0f - free_tail) + tail_ao * free_tail;
      const float ao_lo = ao_min * (1.0f - free_tail) + 0.505f * free_tail;
      const float ao_hi = 0.775f;
      return clampf(ao_out, ao_lo, ao_hi);
    }
    const float skull_vis = (is_curve ? 0.82f : 0.78f) +
                            (is_curve ? 0.18f : 0.22f) * smoothstep01(0.0004f * hs, 0.0055f * hs, h_skull);
    const float nape_vis = 1.0f - 0.08f * (1.0f - free_tail) * smoothstep01(0.15f, -0.58f, dir.y);
    return clampf(ao_in * (0.66f + 0.34f * canopy_vis) * skull_vis * nape_vis, ao_min, 0.94f);
  };
  for (size_t i = 0u; i < snv && i < scalp_mesh.vertex_ao.size(); ++i) {
    const V3 p{scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]};
    const uint8_t vmat = (i < scalp_mesh.vertex_material.size()) ? scalp_mesh.vertex_material[i] : kPigmentStrand;
    if (vmat != kPigmentStrand && vmat != kGrayStrand) continue;
    const float ao_old = static_cast<float>(scalp_mesh.vertex_ao[i]) / 255.0f;
    if (ao_old < 0.14f) continue;
    const float ao_new = shade_ao(p, ao_old, false, vmat);
    scalp_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_new * 255.0f), 128L, 198L));
  }
  for (auto& seg : scalp_mesh.hair_curves) {
    if (seg.mat_id == kPigmentStrand || seg.mat_id == kGrayStrand) {
      seg.ao0 = shade_ao({seg.p0[0], seg.p0[1], seg.p0[2]}, seg.ao0, true, seg.mat_id);
      seg.ao1 = shade_ao({seg.p1[0], seg.p1[1], seg.p1[2]}, seg.ao1, true, seg.mat_id);
    }
  }
}

}  // namespace bs::anatomy::hair_detail

#include "anatomy/hair/hannah_ponytail_waves.h"

namespace bs::anatomy::hair_detail {

/// Full young-Hannah silky hairline ribbons, swept temple/crown loft, and studio ear/temple wisps.
inline void emit_hannah_soft_oval_hairline_and_wisps(HairBuildState& st,
                                                     ProceduralBoneMesh& scalp_mesh,
                                                     const V3& tie_pt) {
  if (st.opt.preserve_morph_topology || st.age_f >= 60.0f) return;
  if (make_scalp_style_config(st.style).gather != GatherKind::HighPonytail) return;
  emit_hannah_silky_frontal_hairline_ribbons(st, scalp_mesh, tie_pt);
  emit_hannah_temple_and_crown_loft(st, scalp_mesh, tie_pt);
  emit_hannah_studio_ear_and_temple_wisps(st, scalp_mesh, tie_pt);
}

}  // namespace bs::anatomy::hair_detail
