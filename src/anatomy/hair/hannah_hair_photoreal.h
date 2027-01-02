// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic young-adult Hannah Moeller (`HighPonytail`, age < 60y) hair
 * synthesis primitives:
 *   1. C2 quintic hairline oval contour & 20 mm graduated follicular feathering
 *      with sub-dermal root emergence (eliminates buzz-cut stubs & comb teeth).
 *   2. Sleek skull-hugging temporal sweeps + softly rounded parietal crown dome
 *      with tightly packed multi-fiber silky ribbon strips (eliminates patchy
 *      crown/temple transparency and high-frequency sparkling pixel noise).
 *   3. Realistic root-to-tip thickness & coherent balayage AO graduation
 *      (rich warm ash-blonde root/crevice depth -> luminous honey-blonde crests).
 *   4. True C2 Euler-Bernoulli elastica ponytail exit arch with zero post-tie
 *      kink and graceful gravitational drape across upright & tilted poses.
 *
 * Strictly gated to non-morph young-adult HighPonytail builds; zero impact on
 * other heroes, geriatric (>= 60y), or `preserve_morph_topology` exports.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

// Shared curve primitives implemented in `hair_primitives.cpp`.
V3 geodesic_slerp_dir(const V3& u0, const V3& u1, float t) noexcept;
void smooth_hair_spine_c2(std::vector<V3>& spine, int passes);
void eval_ponytail_combed_ribbon(float phi_c, float& out_lock_frac, float& out_lock_crest) noexcept;

/// True C2 quintic smootherstep (zero 1st and 2nd derivative at both endpoints).
inline float quintic_step01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline V3 photoreal_safe_lat(const V3& v) noexcept {
  const V3 ref = (std::fabs(v.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, 0.0f, -1.0f};
  return norm3(cross3(v, ref));
}

inline V3 photoreal_snap_skull(const HairBuildState& st, const V3& p, float clr_m) noexcept {
  const V3 d = p - st.collider.center;
  const float r = len3(d);
  if (r < 1e-4f) return p;
  const V3 u = d * (1.0f / r);
  return st.collider.center + u * (st.collider.query_radius(u) + clr_m);
}

/// Tall, softly rounded Nordic oval frontal hairline contour Y(x) matching Hannah's
/// reference photos (`head_natural_background.png` & `char_07...864p.jpg`): smooth
/// domed central arch flowing naturally into the lateral temporal bays without any
/// boxy flat forehead bar or periodic comb-tooth notches.
inline float eval_hannah_hairline_oval_y(const HairBuildState& st, float px) noexcept {
  const float hs = st.h_scale;
  const float ax = std::fabs(px);
  const float u_x = clamp01(ax / (0.065f * hs));
  const float oval_rise = 0.0292f * std::pow(clamp01(1.0f - u_x * u_x), 0.94f);
  const float temp_bay = 0.0028f * smoothstep01(0.026f * hs, 0.046f * hs, ax) *
                         (1.0f - smoothstep01(0.054f * hs, 0.070f * hs, ax));
  const float center_soft = -0.0012f * std::exp(-std::pow(px / (0.015f * hs), 2.0f));
  const float lat_fade = 1.0f - smoothstep01(0.052f * hs, 0.072f * hs, ax);
  const float asym = 0.0009f * std::sin(px * 22.0f + 0.35f) * lat_fade;
  const float micro = (0.0011f * std::sin(px * 42.0f + 0.55f) +
                       0.0005f * std::cos(px * 98.0f - 0.65f) +
                       0.0002f * std::sin(px * 188.0f + 1.05f)) * lat_fade;
  return st.head_c.y + (0.0548f + oval_rise + temp_bay + center_soft + asym + micro) * hs;
}

/// Smooth [0..1] inward depth past Hannah's frontal/temporal hairline margin over a 20 mm
/// transition zone (`0.0` = foremost feather edge, `1.0` = full-density interior scalp).
inline float eval_hannah_hairline_depth_01(const HairBuildState& st, const V3& p) noexcept {
  const float hs = st.h_scale;
  float d_front = 1.0f;
  if (p.z > st.head_c.z + 0.008f * hs && std::fabs(p.x) < 0.072f * hs) {
    const float y_lim = eval_hannah_hairline_oval_y(st, p.x);
    const float z_w = smoothstep01(st.head_c.z + 0.008f * hs, st.head_c.z + 0.036f * hs, p.z);
    const float ramp = quintic_step01(-0.0020f * hs, 0.0185f * hs, p.y - y_lim);
    d_front = 1.0f - z_w * (1.0f - ramp);
  }
  float d_temp = 1.0f;
  if (std::fabs(p.x) > 0.042f * hs && p.y >= st.ear_max_y - 0.022f * hs && p.y <= st.ear_max_y + 0.060f * hs) {
    const float dy = (p.y - st.ear_max_y) / hs;
    const float t_up = clamp01((dy + 0.024f) / 0.076f);
    const float z_tf = st.ear_z_ant + (0.0075f + 0.0345f * std::pow(t_up, 0.88f) +
                                       0.0072f * std::exp(-std::pow((dy - 0.011f) / 0.0125f, 2.0f)) -
                                       0.0046f * std::exp(-std::pow((dy - 0.032f) / 0.0105f, 2.0f))) * hs;
    const float ramp_t = quintic_step01(-0.0020f * hs, 0.0160f * hs, z_tf - p.z);
    d_temp = ramp_t;
  }
  return std::min(d_front, d_temp);
}

/// Sleek, skull-hugging lateral temple contour paired with softly rounded natural
/// parietal crown fullness (`head_natural_background.png` & `Side_view_left_head-part_2k.png`).
/// Eliminates both floating frontal hairline ridges and boxy ear-muff side bulges.
inline float eval_hannah_sleek_crown_loft_m(float top_apex,
                                            float side_lat,
                                            float temple_lat,
                                            float front_z_w,
                                            float ridge_relief,
                                            bool is_cross_strand,
                                            float nape_hug,
                                            float loft_t,
                                            float t) noexcept {
  const float front_delay = 1.0f - front_z_w * (1.0f - quintic_step01(0.18f, 0.48f, t));
  const float temple_delay = 1.0f - temple_lat * (1.0f - quintic_step01(0.14f, 0.38f, t));
  const float crown_vol = 0.0032f + 0.0054f * top_apex + 0.0012f * front_z_w;
  // Sleek lateral temporal hug (1.6..2.8 mm instead of bulky 7..9 mm boxy side puff!).
  const float temple_vol = (0.0017f * side_lat + 0.0011f * temple_lat) * (1.0f - 0.62f * nape_hug);
  const float base = std::max(0.00035f, crown_vol + temple_vol + ridge_relief * 1.05f +
                                            (is_cross_strand ? 0.00055f : 0.0f));
  return base * std::sin(t * kPi * 0.94f) * loft_t * front_delay * temple_delay * (1.0f - 0.78f * nape_hug);
}

/// Coherent ribbon-level AO & root-to-tip graduation for young Hannah's medium
/// Scandinavian honey-ash blonde hair: keeps natural deeper ash-blonde root/crevice
/// depth, luminous warm golden-blonde crests, soft lighter leading hairline edge,
/// and minimal uncorrelated fiber noise (kills salt-and-pepper Monte Carlo sparkle!).
struct HannahRibbonTone {
  float ao_root = 0.50f;
  float ao_tip = 0.70f;
  float jitter = 0.0f;
};

inline HannahRibbonTone eval_hannah_photoreal_ribbon_tone(float lock_crest,
                                                          float hairline_depth_01,
                                                          float rib_slot_norm,
                                                          uint32_t fiber_seed,
                                                          bool is_baby_hair) noexcept {
  HannahRibbonTone out{};
  const float crest01 = clamp01(0.5f + 0.5f * lock_crest);
  const float edge_soft = 1.0f - hairline_depth_01;
  // Subtle rounded cross-ribbon highlight sheen (center of ribbon brighter, lateral edges gently shaded).
  const float cross_sheen = 0.032f * (1.0f - clamp01(rib_slot_norm * rib_slot_norm));
  if (is_baby_hair) {
    out.ao_root = clampf(0.56f + 0.055f * crest01 + 0.045f * edge_soft + cross_sheen * 0.5f, 0.53f, 0.68f);
    out.ao_tip = clampf(0.65f + 0.065f * crest01 + 0.025f * edge_soft + cross_sheen * 0.5f, 0.61f, 0.74f);
    out.jitter = rand_signed(fiber_seed + 4u) * 0.022f;
    return out;
  }
  out.ao_root = clampf(0.47f + 0.085f * crest01 + 0.070f * edge_soft + cross_sheen, 0.44f, 0.65f);
  out.ao_tip = clampf(0.61f + 0.115f * crest01 + 0.025f * edge_soft + cross_sheen, 0.57f, 0.75f);
  out.jitter = rand_signed(fiber_seed + 4u) * 0.026f;
  return out;
}

/// Emits 6 tightly packed parallel silky flat-ribbon fibers for young Hannah Layer A
/// crown/scalp under-coverage (replaces scattered 1.2..3.1 mm loose dust fibers, seals
/// crown/temple gaps cleanly, and embeds leading hairline roots sub-dermally).
inline void emit_hannah_under_ribbon_fibers(const HairBuildState& st,
                                            ProceduralBoneMesh& scalp_mesh,
                                            const std::vector<V3>& spine,
                                            uint32_t seed,
                                            uint8_t s_mat,
                                            float u_crest) {
  const size_t ns = spine.size();
  if (ns < 3u) return;
  const float hs = st.h_scale;
  const float depth01 = eval_hannah_hairline_depth_01(st, spine[0]);
  const float edge01 = 1.0f - depth01;
  constexpr int kRibFibs = 6;
  std::vector<V3> u_sp(ns);
  const float rib_half_w = (0.00058f + 0.00024f * depth01) * hs;
  const float base_r = (0.000050f + 0.000038f * depth01) * st.shaft_scale * hs;
  for (int uf = 0; uf < kRibFibs; ++uf) {
    const uint32_t us = seed ^ static_cast<uint32_t>((uf + 1) * 2654435761u);
    const float slot = (static_cast<float>(uf) - 2.5f) / 2.5f;  // [-1..+1]
    const float lat_off = (slot * rib_half_w + rand_signed(us + 1u) * 0.00006f * hs);
    const float rad_off = ((1.0f - slot * slot) * 0.00014f + rand_signed(us + 2u) * 0.00005f) * hs;
    for (size_t k = 0u; k < ns; ++k) {
      const float uk = static_cast<float>(k) / static_cast<float>(ns - 1u);
      const V3 tg = norm3((k == 0u) ? (spine[1] - spine[0])
                                    : ((k + 1u == ns) ? (spine[k] - spine[k - 1u])
                                                      : (spine[k + 1u] - spine[k - 1u])));
      const V3 rn = norm3(spine[k] - st.head_c);
      const V3 bl = norm3(cross3(tg, rn));
      const float env = 0.52f + 0.48f * std::sin(uk * kPi * 0.90f);
      V3 q = spine[k] + bl * (lat_off * env) + rn * (rad_off * std::sin(uk * kPi));
      if (k == 0u && edge01 > 0.15f) {
        // Sub-dermal follicular emergence at frontal/temporal hairline eliminates floating bristle dots!
        q = photoreal_snap_skull(st, q, (-0.00024f * edge01 + 0.00018f * depth01) * hs);
      } else if (k > 0u && q.y > st.head_c.y - 0.130f * hs) {
        const float clr = (0.00026f + 0.00022f * smoothstep01(0.06f, 0.28f, uk)) * hs;
        q = st.collider.push_outside(st.deflect_around_auricles(q), clr);
      }
      u_sp[k] = q;
    }
    const float u_r = base_r * (0.90f + 0.20f * rand01(us + 3u));
    const auto tone = eval_hannah_photoreal_ribbon_tone(u_crest, depth01, slot, us, false);
    emit_native_hair_curve(scalp_mesh, u_sp, u_r, s_mat, 4u, 4u, 1.0f, tone.ao_root, tone.ao_tip, tone.jitter);
  }
}

/// Emits 4 tightly coherent parallel silky flat-ribbon fibers for young Hannah Layer B
/// combed guide locks (replaces noisy uncorrelated sub-fibers with smooth layered ribbons).
inline void emit_hannah_guide_ribbon_fibers(const HairBuildState& st,
                                            ProceduralBoneMesh& scalp_mesh,
                                            const std::vector<V3>& child_spine,
                                            uint32_t cseed,
                                            uint8_t c_mat,
                                            float g_crest,
                                            float front_edge,
                                            bool is_fly) {
  const size_t ns = child_spine.size();
  if (ns < 3u) return;
  const float hs = st.h_scale;
  const float depth01 = std::min(1.0f - front_edge, eval_hannah_hairline_depth_01(st, child_spine[0]));
  const float edge01 = 1.0f - depth01;
  if (is_fly) {
    const float fly_r = (0.000026f + 0.000010f * rand01(cseed + 9u)) * st.shaft_scale * hs;
    const auto tone = eval_hannah_photoreal_ribbon_tone(g_crest + 0.15f, depth01, 0.0f, cseed, true);
    emit_native_hair_curve(scalp_mesh, child_spine, fly_r, c_mat, 4u, 4u, 1.0f,
                           tone.ao_root, tone.ao_tip, tone.jitter);
    return;
  }
  constexpr int kSubFibs = 3;
  std::vector<V3> sub_sp(ns);
  const float sub_r_base = (0.000048f + 0.000042f * depth01) * st.shaft_scale * hs;
  const float rib_w = (0.00028f + 0.00014f * depth01) * hs;
  for (int sf = 0; sf < kSubFibs; ++sf) {
    const uint32_t sf_seed = cseed ^ static_cast<uint32_t>((sf + 1) * 2654435761u);
    const float slot = static_cast<float>(sf) - 1.0f;  // [-1, 0, +1]
    const float lat_off = slot * rib_w + rand_signed(sf_seed + 1u) * 0.000035f * hs;
    const float rad_off = ((1.0f - slot * slot) * 0.000095f + rand_signed(sf_seed + 2u) * 0.000030f) * hs;
    const float sf_ph = rand01(sf_seed + 4u) * 2.0f * kPi;
    for (size_t k = 0u; k < ns; ++k) {
      const float tk = static_cast<float>(k) / static_cast<float>(ns - 1u);
      const V3 tang_s = norm3((k == 0u) ? (child_spine[1] - child_spine[0])
                                        : ((k + 1u == ns) ? (child_spine[k] - child_spine[k - 1u])
                                                          : (child_spine[k + 1u] - child_spine[k - 1u])));
      const V3 rn_s = norm3(child_spine[k] - st.head_c);
      const V3 bl_s = norm3(cross3(tang_s, rn_s));
      const V3 bn_s = norm3(cross3(bl_s, tang_s));
      const float env_s = 0.50f + 0.50f * std::sin(tk * kPi);
      const float micro_wave = std::sin(tk * 2.0f * kPi + sf_ph) * 0.000065f * hs * env_s;
      V3 qs = child_spine[k] + bl_s * (lat_off * env_s + micro_wave) + bn_s * (rad_off * env_s);
      if (k == 0u && edge01 > 0.12f) {
        qs = photoreal_snap_skull(st, qs, (-0.00022f * edge01 + 0.00020f * depth01) * hs);
      } else if (k > 0u && qs.y > st.head_c.y - 0.130f * hs) {
        const float clr = (0.00032f + 0.00058f * smoothstep01(0.08f, 0.34f, tk)) * hs;
        qs = st.collider.push_outside(st.deflect_around_auricles(qs), clr);
      }
      sub_sp[k] = qs;
    }
    const float sub_r = sub_r_base * (0.90f + 0.20f * rand01(sf_seed + 5u));
    const auto tone = eval_hannah_photoreal_ribbon_tone(g_crest, depth01, slot, sf_seed, false);
    emit_native_hair_curve(scalp_mesh, sub_sp, sub_r, c_mat, 4u, 4u, 1.0f,
                           tone.ao_root, tone.ao_tip, tone.jitter);
  }
}

/// Multi-tiered graduated frontal hairline feathering & soft baby-hair swoops for young Hannah
/// (replaces noisy isolated stubble fibers in Layer B3 & Layer C inside `hair_scalp_builder.cpp`).
inline void emit_hannah_frontal_feather_layers(HairBuildState& st,
                                               ProceduralBoneMesh& scalp_mesh,
                                               const TriSurfaceSampler& hairline_samp,
                                               const V3& tie_pt) {
  if (hairline_samp.empty()) return;
  const float hs = st.h_scale;
  const V3 u1 = norm3(tie_pt - st.head_c);
  const float off1 = std::max(0.001f * hs, len3(tie_pt - st.head_c) - st.collider.query_radius(u1));
  std::vector<V3> sp;
  std::vector<V3> fsp;
  sp.reserve(12u);
  fsp.reserve(12u);

  // Tier 1: Graduated transitional 3-fiber silky ribbons emerging across the 2..18 mm frontal/temple band.
  const size_t n_trans = static_cast<size_t>(std::max(220.0f, 520.0f * st.dens_sc));
  for (size_t fi = 0u; fi < n_trans; ++fi) {
    const uint32_t fseed = 0xF10Du + static_cast<uint32_t>(fi * 2246822519u);
    const auto smp = hairline_samp.sample(fseed, st.f_pos, st.f_nrm, st.atlas->follicles.data(), 0u);
    const float y_arch = eval_hannah_hairline_oval_y(st, smp.pos.x);
    const V3 up_back = norm3(V3{0.0f, 0.70f, -0.71f} - smp.nrm * dot3(V3{0.0f, 0.70f, -0.71f}, smp.nrm));
    const V3 lat_j = photoreal_safe_lat(smp.nrm);
    const float stag_u = std::pow(rand01(fseed + 13u), 0.78f);
    const float dy_pull = clampf(y_arch - smp.pos.y, -0.008f * hs, 0.010f * hs);
    const float stag_m = (0.0010f + 0.0165f * stag_u + rand_signed(fseed + 17u) * 0.0012f) * hs;
    const V3 r0_raw = smp.pos + up_back * (dy_pull * 0.85f + stag_m) + lat_j * (rand_signed(fseed + 19u) * 0.0032f * hs);
    // Embed root smoothly at -0.22..+0.12 mm so it grows seamlessly out of forehead pores.
    const V3 r0 = photoreal_snap_skull(st, r0_raw, (-0.00022f + 0.00034f * stag_u) * hs);
    const V3 u0 = norm3(r0 - st.head_c);
    float lf = 0.0f, lcrest = 0.0f;
    eval_ponytail_combed_ribbon(std::atan2(r0.x, r0.z - st.head_c.z + 1e-4f), lf, lcrest);
    const float sweep_f = 0.62f + 0.34f * rand01(fseed + 23u);
    const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
    const float lat_w = smoothstep01(0.014f * hs, 0.056f * hs, std::fabs(r0.x));
    const float wph = rand01(fseed + 29u) * 2.0f * kPi;
    sp.clear();
    sp.push_back(r0);
    constexpr int kTS = 9;
    for (int k = 1; k <= kTS; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kTS);
      const float t = u * sweep_f;
      const V3 dt = geodesic_slerp_dir(u0, u1, t);
      const float emerge = quintic_step01(0.0f, 0.24f, u);
      const float loft = (0.00032f + 0.00120f * std::max(0.0f, lcrest)) * std::sin(u * kPi) * quintic_step01(0.20f, 0.56f, u) * hs;
      const float r_off = (0.00036f * emerge + off1 * (t * t) * 0.42f) * hs + loft;
      V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off) +
             photoreal_safe_lat(dt) * ((sx * (0.0022f + 0.0038f * lat_w) * std::sin(u * kPi * 0.85f) -
                                        lf * 0.0016f * emerge + std::sin(u * 1.6f * kPi + wph) * 0.00065f) * hs);
      sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), (0.00034f + 0.00032f * emerge) * hs));
    }
    smooth_hair_spine_c2(sp, 2);
    const uint8_t f_mat = st.pick_strand_mat(fseed, r0, false);
    const float depth_f = clamp01(0.20f + 0.80f * stag_u);
    const float r_base = (0.000042f + 0.000024f * stag_u) * st.shaft_scale * hs;
    for (int sf = 0; sf < 3; ++sf) {
      const uint32_t ss = fseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
      const float slot = static_cast<float>(sf) - 1.0f;  // [-1, 0, +1]
      fsp = sp;
      const float dx = (slot * 0.00028f + rand_signed(ss + 1u) * 0.00004f) * hs;
      for (size_t k = 1u; k < fsp.size(); ++k) {
        const float uk = static_cast<float>(k) / static_cast<float>(kTS);
        fsp[k] = st.collider.push_outside(st.deflect_around_auricles(fsp[k] + lat_j * (dx * (0.35f + 0.65f * uk))),
                                          (0.00034f + 0.00026f * uk) * hs);
      }
      const auto tone = eval_hannah_photoreal_ribbon_tone(lcrest, depth_f, slot, ss, false);
      emit_native_hair_curve(scalp_mesh, fsp, r_base * (0.92f + 0.16f * rand01(ss + 3u)),
                             f_mat, 4u, 4u, 1.0f, tone.ao_root, tone.ao_tip, tone.jitter);
    }
    ++st.res.scalp_strands;
  }

  // Tier 2: Soft translucent golden-blonde baby-hair swoops dissolving the outermost -2..+9 mm edge.
  const size_t n_baby = static_cast<size_t>(std::max(140.0f, 300.0f * st.dens_sc));
  for (size_t bi = 0u; bi < n_baby; ++bi) {
    const uint32_t bseed = 0xBABEu + static_cast<uint32_t>(bi * 3266489917u);
    const auto smp = hairline_samp.sample(bseed, st.f_pos, st.f_nrm, st.atlas->follicles.data(), 0u);
    const float y_arch = eval_hannah_hairline_oval_y(st, smp.pos.x);
    const V3 back_c = norm3(V3{0.0f, 0.56f, -0.83f} - smp.nrm * dot3(V3{0.0f, 0.56f, -0.83f}, smp.nrm));
    const V3 lat_c = photoreal_safe_lat(smp.nrm);
    const float feather_u = std::pow(rand01(bseed + 18u), 0.85f);
    const float dy_pull = clampf(y_arch - smp.pos.y, -0.008f * hs, 0.010f * hs);
    const float fwd_m = (-0.0024f + 0.0115f * feather_u) * hs;
    const V3 r0 = photoreal_snap_skull(st, smp.pos + back_c * (dy_pull * 0.85f + fwd_m) +
                                           lat_c * (rand_signed(bseed + 15u) * 0.0030f * hs),
                                       -0.00018f * hs);
    const float sx = std::tanh(r0.x / (0.016f * hs));
    const float lat_w = smoothstep01(0.012f * hs, 0.056f * hs, std::fabs(r0.x));
    const V3 slerp_tan = norm3(geodesic_slerp_dir(norm3(r0 - st.head_c), u1, 0.06f) - norm3(r0 - st.head_c));
    const V3 flow_raw = norm3(slerp_tan * 0.58f + V3{sx * (0.58f + 0.24f * lat_w), 0.42f - 0.14f * lat_w, -0.68f} * 0.42f);
    const float blen = (0.020f + 0.022f * rand01(bseed + 4u) + 0.010f * lat_w) * hs;
    const float scurve = rand_signed(bseed + 6u) * 0.0014f * hs;
    sp.clear();
    sp.push_back(r0);
    V3 cur_b = r0;
    constexpr int kBS = 6;
    for (int k = 1; k <= kBS; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kBS);
      const V3 sn = norm3(cur_b - st.collider.center);
      const V3 tang = norm3(flow_raw - sn * dot3(flow_raw, sn));
      const V3 lat_b = norm3(cross3(tang, sn));
      const V3 q_raw = cur_b + tang * (blen / static_cast<float>(kBS)) + lat_b * (scurve * std::sin(u * 1.4f * kPi) * 0.22f);
      const float lift_u = (0.00028f + 0.00048f * std::sin(u * kPi)) * hs;
      cur_b = photoreal_snap_skull(st, st.deflect_around_auricles(q_raw), lift_u);
      sp.push_back(cur_b);
    }
    smooth_hair_spine_c2(sp, 1);
    const uint8_t b_mat = st.pick_strand_mat(bseed, r0, false);
    const float r_b = (0.000026f + 0.000010f * rand01(bseed + 14u)) * st.shaft_scale * hs;
    for (int sf = 0; sf < 2; ++sf) {
      const uint32_t ss = bseed ^ static_cast<uint32_t>((sf + 1) * 2654435761u);
      const float slot = (sf == 0) ? -0.6f : 0.6f;
      fsp = sp;
      const float dx = slot * 0.000085f * hs;
      for (size_t k = 1u; k < fsp.size(); ++k) {
        fsp[k] = st.collider.push_outside(fsp[k] + lat_c * dx, 0.00032f * hs);
      }
      const auto tone = eval_hannah_photoreal_ribbon_tone(0.15f, feather_u * 0.35f, slot, ss, true);
      emit_native_hair_curve(scalp_mesh, fsp, r_b, b_mat, 4u, 4u, 1.0f, tone.ao_root, tone.ao_tip, tone.jitter);
    }
    ++st.res.scalp_strands;
  }
}

/// True C2-smooth Euler-Bernoulli elastica ponytail centerline & continuous Bishop normal.
/// Eliminates the `pow(t, 0.42)` infinite-slope exit spike and the abrupt `z_hug` forward
/// elbow step so the ponytail arches smoothly out of the matte-black elastic band and
/// drapes gracefully under gravity across both upright and bent/inverted poses.
inline void eval_hannah_c2_ponytail_frame_grav(const V3& tie_pt,
                                               const V3& tie_dir_h,
                                               float t_len,
                                               float arch_scale,
                                               float hs,
                                               float u,
                                               const V3& grav_local_dir,
                                               V3& out_center,
                                               V3& out_n_out) noexcept {
  const float u_cl = clamp01(u);
  const float inv_w = quintic_step01(-0.84f, -0.30f, grav_local_dir.y);
  // Gentle natural exit tangent (~18..22 deg above horizontal) matching real elastic-band gravity drape
  // (eliminates both upward stiff flagpole and abrupt post-tie elbow kink!).
  const float arch_lift = std::clamp((arch_scale - 0.032f) * 2.5f, -0.04f, 0.08f);
  const V3 t_exit = norm3(tie_dir_h * 0.56f + V3{0.0f, 0.06f + arch_lift, -0.996f} * 0.44f);
  const V3 t_grav_up = norm3(V3{0.034f, -0.998f, -0.044f});
  const V3 t_grav_inv = norm3(grav_local_dir + V3{0.16f, 0.0f, 0.0f});
  const V3 t_grav = norm3(t_grav_up * (1.0f - inv_w) + t_grav_inv * inv_w);

  // Smooth C2 Weibull-elastica geodesic tangent rotation: curvature rises smoothly from 0 at the elastic
  // cuff, peaks gently around 3..4 cm past the tie (<= 10 deg/step!), and decays smoothly along gravity.
  auto eval_tangent = [&](float s) noexcept -> V3 {
    const float sc = std::max(0.0f, s);
    const float tau = 0.34f - 0.04f * inv_w;
    const float w_turn = 1.0f - std::exp(-std::pow(sc / tau, 1.48f));
    return geodesic_slerp_dir(t_exit, t_grav, clamp01(w_turn));
  };

  // 32-step midpoint quadrature along arc-length [0..u_cl] guarantees exact C2 continuous curvature.
  constexpr int kQuad = 32;
  const float ds_full = std::max(0.01f, t_len) / static_cast<float>(kQuad);
  const float f_steps = u_cl * static_cast<float>(kQuad);
  const int n_full = std::min(kQuad, static_cast<int>(std::floor(f_steps)));
  const float frac = clamp01(f_steps - static_cast<float>(n_full));
  V3 pos = tie_pt - tie_dir_h * (0.0018f * hs);
  for (int i = 0; i < n_full; ++i) {
    const float s_mid = (static_cast<float>(i) + 0.5f) / static_cast<float>(kQuad);
    pos = pos + eval_tangent(s_mid) * ds_full;
  }
  if (frac > 1e-5f && n_full < kQuad) {
    const float s_mid = (static_cast<float>(n_full) + 0.5f * frac) / static_cast<float>(kQuad);
    pos = pos + eval_tangent(s_mid) * (ds_full * frac);
  }
  out_center = pos;
  const V3 tang = eval_tangent(u_cl);
  const V3 ref_x = (std::fabs(tang.x) < 0.90f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
  out_n_out = norm3(cross3(ref_x, tang));
}

/// Cohesive flat-ribbon fiber generator for one sculpted ponytail wave strand.
/// Packs `n_tf` fibers neatly inside the lock's silky ribbon plane with smooth
/// root-to-tip thickness and low per-fiber noise (zero fuzzy static brush look!).
inline void build_hannah_ponytail_ribbon_fibers(const std::vector<V3>& spine,
                                                uint32_t seed,
                                                float h_scale,
                                                float shaft_scale,
                                                float ao_root,
                                                float ao_tip,
                                                float underside_01,
                                                bool tail_fly,
                                                std::vector<std::vector<V3>>& out_spines,
                                                std::vector<float>& out_radii,
                                                std::vector<float>& out_ao0,
                                                std::vector<float>& out_ao1,
                                                std::vector<float>& out_jit) {
  const size_t ns = spine.size();
  const int n_tf = tail_fly ? 1 : 5;
  out_spines.resize(static_cast<size_t>(n_tf));
  out_radii.resize(static_cast<size_t>(n_tf));
  out_ao0.resize(static_cast<size_t>(n_tf));
  out_ao1.resize(static_cast<size_t>(n_tf));
  out_jit.resize(static_cast<size_t>(n_tf));
  if (ns < 3u) return;

  const float rib_angle = rand01(seed + 19u) * kPi;
  const float ca_r = std::cos(rib_angle);
  const float sa_r = std::sin(rib_angle);
  const float rib_half_w = (tail_fly ? 0.00010f : (0.00042f + 0.00022f * rand01(seed + 23u))) * h_scale;
  const float rib_thick = (tail_fly ? 0.00006f : 0.00014f) * h_scale;

  for (int tf = 0; tf < n_tf; ++tf) {
    const uint32_t ts = seed ^ static_cast<uint32_t>((tf + 1) * 2654435761u);
    const float slot = (n_tf > 1) ? ((static_cast<float>(tf) / static_cast<float>(n_tf - 1)) * 2.0f - 1.0f) : 0.0f;
    const float w_off = slot * rib_half_w + rand_signed(ts + 1u) * 0.00004f * h_scale;
    const float t_off = (1.0f - slot * slot) * rib_thick + rand_signed(ts + 2u) * 0.00003f * h_scale;
    const float tr = (tail_fly ? (0.000028f + 0.000009f * rand01(ts + 3u))
                               : (0.000060f + 0.000028f * rand01(ts + 3u))) * shaft_scale * h_scale;

    auto& fsp = out_spines[static_cast<size_t>(tf)];
    fsp.resize(ns);
    for (size_t k = 0u; k < ns; ++k) {
      const float uk = static_cast<float>(k) / static_cast<float>(ns - 1u);
      const float root_pin = (k == 0u) ? 0.0f : quintic_step01(0.0f, 0.14f, uk);
      const float tip_taper = 1.0f - 0.62f * quintic_step01(0.62f, 1.0f, uk);
      const float splay = root_pin * (tail_fly ? (0.35f + 0.65f * uk) : ((0.42f + 0.58f * std::sin(uk * kPi * 0.88f)) * tip_taper));
      const float ox = (ca_r * w_off - sa_r * t_off) * splay;
      const float oz = (sa_r * w_off + ca_r * t_off) * splay * 0.72f;
      fsp[k] = spine[k] + V3{ox, 0.0f, oz};
    }
    const float crest_lift = (1.0f - slot * slot) * 0.036f * (1.0f - 0.50f * underside_01);
    out_radii[static_cast<size_t>(tf)] = tr;
    out_ao0[static_cast<size_t>(tf)] = tail_fly ? 0.59f : clampf(ao_root + crest_lift * 0.5f, 0.44f, 0.64f);
    out_ao1[static_cast<size_t>(tf)] = tail_fly ? 0.73f : clampf(ao_tip + crest_lift, 0.54f, 0.76f);
    out_jit[static_cast<size_t>(tf)] = rand_signed(ts + 4u) * 0.022f;
  }
}

/// Photorealistic volumetric canopy self-shadowing pass for young Hannah's medium
/// honey-ash blonde hair: preserves matte-black elastic (`ao < 0.14f`) verbatim,
/// deepens internal ribbon crevices & scalp underlayers (`0.43..0.54`) for natural
/// 3D sculptural separation, and lifts sunlit outer crown ridges & ponytail waves
/// (`0.60..0.76`) with zero chalky blowout and zero dark buzz-cut forehead rim.
inline void apply_hannah_photoreal_canopy_ao(const HairBuildState& st, ProceduralBoneMesh& scalp_mesh) {
  constexpr int kCPhi = HeadSurfaceCollider::kPhi;
  constexpr int kCTh = HeadSurfaceCollider::kTheta;
  std::array<float, kCPhi * kCTh> r_canopy{};
  r_canopy.fill(0.0f);
  const float hs = st.h_scale;
  const size_t snv = scalp_mesh.positions.size() / 3u;
  auto accum_pt = [&](const V3& p) noexcept {
    const V3 d = p - st.collider.center;
    const float r = len3(d);
    if (r < 1e-4f) return;
    const float ph = std::atan2(d.x, d.z);
    const float th = std::acos(clampf(d.y / r, -1.0f, 1.0f));
    const int ip = std::clamp(static_cast<int>((ph + kPi) / (2.0f * kPi) * static_cast<float>(kCPhi)), 0, kCPhi - 1);
    const int it = std::clamp(static_cast<int>(th / kPi * static_cast<float>(kCTh)), 0, kCTh - 1);
    float& cell = r_canopy[static_cast<size_t>(it * kCPhi + ip)];
    if (r > cell) cell = r;
  };
  for (size_t i = 0u; i < snv; ++i) {
    accum_pt({scalp_mesh.positions[i * 3u], scalp_mesh.positions[i * 3u + 1u], scalp_mesh.positions[i * 3u + 2u]});
  }
  for (const auto& seg : scalp_mesh.hair_curves) {
    if (seg.ao0 >= 0.14f) accum_pt({seg.p0[0], seg.p0[1], seg.p0[2]});
  }
  for (int spass = 0; spass < 3; ++spass) {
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
    if (ao_in < 0.14f) return ao_in;  // Preserve matte-black hair elastic verbatim!
    const bool is_pig = (mat_id == kPigmentStrand);
    const float ao_min = is_pig ? 0.435f : 0.46f;
    const V3 d = p - st.collider.center;
    const float r = len3(d);
    if (r < 1e-4f) return clampf(ao_in, ao_min, 0.765f);
    const V3 dir = d * (1.0f / r);
    const float r_out = sample_canopy(std::atan2(dir.x, dir.z), std::acos(clampf(dir.y, -1.0f, 1.0f)));
    const float h_skull = std::max(0.0f, r - st.collider.query_radius(dir));
    const float free_tail = smoothstep01(0.028f * hs, 0.062f * hs, h_skull);
    const float depth_in = std::max(0.0f, r_out - r) * (1.0f - 0.92f * free_tail);
    const float canopy_vis = std::exp(-depth_in / std::max(0.004f, 0.0092f * hs));
    if (is_pig) {
      const float root_elev = smoothstep01(0.0002f * hs, 0.0046f * hs, h_skull);
      const float skull_vis = (is_curve ? 0.85f : 0.82f) + (is_curve ? 0.15f : 0.18f) * root_elev;
      const float nape_vis = 1.0f - 0.065f * (1.0f - free_tail) * smoothstep01(0.10f, -0.58f, dir.y);
      const float can_mix = 0.72f + 0.28f * canopy_vis;
      // Soft luminous blend strictly at the leading frontal forehead edge (zero buzz-cut rim!).
      const float front_edge = 1.0f - eval_hannah_hairline_depth_01(st, p);
      const float front_soft = 0.065f * front_edge * (1.0f - free_tail);
      const float sun_crown = 0.068f * canopy_vis * (0.45f + 0.55f * root_elev) *
                              smoothstep01(-0.08f, 0.74f, dir.y) * (1.0f - free_tail);
      const float scalp_ao = ao_in * can_mix * skull_vis * nape_vis + sun_crown + front_soft;
      const float tail_ao = ao_in * (0.82f + 0.16f * canopy_vis) + 0.028f * canopy_vis * free_tail;
      const float ao_out = scalp_ao * (1.0f - free_tail) + tail_ao * free_tail;
      const float ao_lo = ao_min * (1.0f - free_tail) + 0.445f * free_tail;
      return clampf(ao_out, ao_lo, 0.765f);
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
    scalp_mesh.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_new * 255.0f), 110L, 196L));
  }
  for (auto& seg : scalp_mesh.hair_curves) {
    if (seg.mat_id == kPigmentStrand || seg.mat_id == kGrayStrand) {
      seg.ao0 = shade_ao({seg.p0[0], seg.p0[1], seg.p0[2]}, seg.ao0, true, seg.mat_id);
      seg.ao1 = shade_ao({seg.p1[0], seg.p1[1], seg.p1[2]}, seg.ao1, true, seg.mat_id);
    }
  }
}

/// Emits 3 tightly packed silky retro-auricular / nape sweep fibers for young Hannah (`Layer C2B`).
inline void emit_hannah_retro_ribbon_fibers(const HairBuildState& st,
                                            ProceduralBoneMesh& scalp_mesh,
                                            const std::vector<V3>& spine,
                                            uint32_t rseed,
                                            uint8_t r_mat,
                                            float r_crest) {
  const float hs = st.h_scale;
  for (int rf = 0; rf < 3; ++rf) {
    const uint32_t fs = rseed ^ static_cast<uint32_t>((rf + 1) * 374761393u);
    std::vector<V3> rsp = spine;
    const float rslot = static_cast<float>(rf) - 1.0f;
    const float jy = rslot * 0.00028f * hs;
    const float jz = rslot * 0.00018f * hs;
    for (size_t k = 1u; k + 1u < rsp.size(); ++k) {
      const float sv = std::sin(static_cast<float>(k) / static_cast<float>(rsp.size() - 1u) * kPi);
      rsp[k].y += jy * sv;
      rsp[k].z += jz * sv;
      rsp[k] = st.deflect_around_auricles(rsp[k]);
    }
    const float r_fr = (0.000050f + 0.000022f * rand01(fs + 2u)) * st.shaft_scale * hs;
    emit_native_hair_curve(scalp_mesh, rsp, r_fr, r_mat, 4u, 4u, 1.0f, 0.48f, 0.72f,
                           0.08f * r_crest + rand_signed(fs + 3u) * 0.024f);
  }
}

/// Feathery translucent frontal & temple silver baby hairs for geriatric (68..95y) nape-bun builds.
inline void emit_geriatric_forehead_silver_baby_hairs(HairBuildState& st,
                                                      ProceduralBoneMesh& scalp_mesh) {
  const float hs = st.h_scale;
  std::vector<uint32_t> fh_v;
  for (size_t i = 0u; i < st.nv; ++i) {
    const uint8_t fw = st.atlas->follicles[i * 4u];
    if (fw >= 56u && fw <= 200u && st.f_pos[i].z > st.head_c.z + 0.014f * hs &&
        st.f_pos[i].y > st.live_eye_l.y + 0.022f * hs) {
      fh_v.push_back(static_cast<uint32_t>(i));
    }
  }
  const size_t n_fh = fh_v.empty() ? 0u : static_cast<size_t>(std::max(60.0f, 320.0f * st.dens_sc));
  std::vector<V3> fh_sp;
  for (size_t fi = 0u; fi < n_fh; ++fi) {
    const uint32_t fs = 0x90F1u + static_cast<uint32_t>(fi * 2654435761u);
    const V3 r0 = photoreal_snap_skull(st, st.f_pos[fh_v[(fi * 747796405u) % fh_v.size()]], 0.00022f * hs);
    const V3 dir_b = norm3(V3{(r0.x >= 0.0f ? 1.0f : -1.0f) * (0.48f + 0.30f * rand01(fs + 1u)),
                              0.14f + 0.18f * rand01(fs + 2u), -0.82f});
    const float blen = (0.012f + 0.016f * rand01(fs + 3u)) * hs;
    const float ph = rand01(fs + 4u) * 2.0f * kPi;
    fh_sp.clear();
    fh_sp.push_back(r0);
    V3 cur = r0;
    for (int k = 1; k <= 5; ++k) {
      const float u = static_cast<float>(k) * 0.2f;
      const V3 sn = norm3(cur - st.head_c);
      const V3 tang = norm3(dir_b - sn * dot3(dir_b, sn));
      cur = photoreal_snap_skull(st, cur + tang * (blen * 0.20f) + V3{std::sin(u * 1.6f * kPi + ph) * 0.0009f * hs, 0.0f, 0.0f},
                                 (0.00026f + 0.00085f * std::sin(u * kPi)) * hs);
      fh_sp.push_back(cur);
    }
    emit_native_hair_curve(scalp_mesh, fh_sp, (0.000018f + 0.000013f * rand01(fs + 5u)) * st.shaft_scale * hs,
                           st.pick_strand_mat(fs, r0, false), 4u, 4u, 1.0f, 0.54f, 0.88f, rand_signed(fs + 6u) * 0.10f);
    ++st.res.scalp_strands;
  }
}

}  // namespace bs::anatomy::hair_detail
