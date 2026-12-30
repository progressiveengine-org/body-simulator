// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Modular young-adult Hannah HighPonytail oval hairline, raised upper-occiput
 * tie anchor, plush swept-back crown loft, sunlit translucent baby hairs and
 * delicate ear-framing face wisps (`cfg.gather == GatherKind::HighPonytail && age_f < 60.0f`).
 * Strictly gated against `age_f >= 60.0f`, `preserve_morph_topology`, and all other heroes.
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

/// Idempotent +18..22 mm raised upper-occiput ponytail tie anchor matching 3D head/body refs.
inline void adjust_hannah_ponytail_tie_pt(const HairBuildState& st,
                                          const ScalpStyleConfig& cfg,
                                          V3& tie_pt) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return;
  const V3 tie_dir_hi = norm3(V3{0.004f, 0.082f, -0.068f});
  tie_pt = st.head_c + tie_dir_hi * (st.collider.query_radius(tie_dir_hi) + 0.0074f * st.h_scale);
}

/// Convenience 2-argument overload for clean 1-line hook in `hair_scalp_builder.cpp`.
inline void adjust_hannah_ponytail_tie_pt(const HairBuildState& st, V3& tie_pt) noexcept {
  adjust_hannah_ponytail_tie_pt(st, make_scalp_style_config(st.style), tie_pt);
}

/// Smooth oval forehead hairline target height Y(x) for young-adult HighPonytail (zero flat comb wall).
inline float hannah_oval_hairline_recess_y(const HairBuildState& st, float px) noexcept {
  const float hs = st.h_scale;
  const float ax = std::fabs(px);
  const float u_x = clamp01(ax / (0.062f * hs));
  const float oval_rise = 0.0255f * std::pow(clamp01(1.0f - u_x * u_x), 1.18f);
  const float temp_bay = 0.0052f * smoothstep01(0.020f * hs, 0.040f * hs, ax) *
                         (1.0f - smoothstep01(0.046f * hs, 0.066f * hs, ax));
  const float lat_fade = 1.0f - smoothstep01(0.052f * hs, 0.072f * hs, ax);
  const float micro = (0.0011f * std::sin(px * 62.0f + 0.65f) + 0.0007f * std::cos(px * 145.0f - 0.50f)) * lat_fade;
  return st.head_c.y + (0.0540f + oval_rise + temp_bay + micro) * hs;
}

/// Smooth [0..1] forehead emitter weight for 1-line coordinator hook in `hair_scalp_builder.cpp`.
inline float hannah_oval_hairline_weight(const HairBuildState& st,
                                         const ScalpStyleConfig& cfg,
                                         const V3& p) noexcept {
  if (!is_hannah_young_ponytail(st, cfg)) return 1.0f;
  const float hs = st.h_scale;
  if (p.z <= st.head_c.z + 0.016f * hs) return 1.0f;
  const float z_gate = smoothstep01(st.head_c.z + 0.018f * hs, st.head_c.z + 0.046f * hs, p.z);
  const float y_lim = hannah_oval_hairline_recess_y(st, p.x);
  return 1.0f - z_gate * (1.0f - smoothstep01(y_lim - 0.0085f * hs, y_lim + 0.0095f * hs, p.y));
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

/// Emits Hannah's translucent oval-arch forehead baby hairs, plush swept-back crown loft &
/// brushed temporal side-volume bridge into `tie_pt`, airy upper-temple flyaways and delicate
/// curving ear-framing blonde tendrils (zero ear clipping, lean native curve budget).
inline void emit_hannah_soft_oval_hairline_and_wisps(HairBuildState& st,
                                                     ProceduralBoneMesh& scalp_mesh,
                                                     const V3& tie_pt) {
  if (st.opt.preserve_morph_topology || st.age_f >= 60.0f) return;
  if (make_scalp_style_config(st.style).gather != GatherKind::HighPonytail) return;

  const float hs = st.h_scale;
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
  sp.reserve(16u);

  // 1. Translucent sunlit golden-blonde oval-hairline baby hairs sweeping tangentially along the arch.
  {
    std::vector<uint32_t> fh_verts;
    fh_verts.reserve(280u);
    for (size_t i = 0u; i < st.nv; ++i) {
      const uint8_t fw = st.atlas->follicles[i * 4u];
      if (st.atlas->facs_weights[i * 8u + 7u] > 16u || fw < 56u || fw > 210u) continue;
      const V3& p = st.f_pos[i];
      if (p.z > st.head_c.z + 0.026f * hs && std::fabs(p.x) < 0.066f * hs &&
          p.y > st.live_eye_l.y + 0.024f * hs) {
        const float y_arch = hannah_oval_hairline_recess_y(st, p.x);
        if (p.y >= y_arch - 0.018f * hs && p.y <= y_arch + 0.018f * hs) fh_verts.push_back(static_cast<uint32_t>(i));
      }
    }
    const int n_baby = fh_verts.empty() ? 0 : static_cast<int>(std::max(80.0f, 380.0f * st.dens_sc));
    for (int bi = 0; bi < n_baby; ++bi) {
      const uint32_t bseed = 0xA41Eu + static_cast<uint32_t>(bi * 2246822519u);
      const uint32_t vi = fh_verts[(static_cast<size_t>(bi) * 374761393u) % fh_verts.size()];
      const V3 rn = st.f_nrm[vi];
      const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - rn * dot3(V3{0.0f, 0.68f, -0.73f}, rn));
      const V3 lat_j = safe_lat(rn);
      const float dy_pull = clampf(hannah_oval_hairline_recess_y(st, st.f_pos[vi].x) - st.f_pos[vi].y, -0.008f * hs, 0.014f * hs);
      const float feather = (-0.0065f + 0.0145f * std::pow(rand01(bseed + 1u), 0.85f)) * hs;
      const V3 r0 = snap_skull(st.f_pos[vi] + up_back * (dy_pull * 0.72f + feather) +
                               lat_j * (rand_signed(bseed + 2u) * 0.0038f * hs), 0.00022f * hs);
      const float sx = (r0.x >= -0.004f * hs) ? 1.0f : -1.0f;
      const float lat_bias = 0.68f + 0.24f * smoothstep01(0.008f * hs, 0.048f * hs, std::fabs(r0.x));
      const V3 sweep_d = norm3(V3{sx * (lat_bias + 0.16f * rand_signed(bseed + 3u)),
                                  0.18f + 0.22f * rand01(bseed + 4u), -0.76f});
      const float blen = (0.0085f + 0.0115f * rand01(bseed + 5u)) * hs;
      const float curl_a = rand_signed(bseed + 6u) * 0.0014f * hs;
      const float curl_p = rand01(bseed + 7u) * 2.0f * kPi;
      sp.clear();
      sp.push_back(r0);
      V3 cur = r0;
      constexpr int kSteps = 5;
      for (int k = 1; k <= kSteps; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kSteps);
        const V3 sn = norm3(cur - st.collider.center);
        const V3 tang = norm3(sweep_d - sn * dot3(sweep_d, sn));
        const V3 blat = norm3(cross3(tang, sn));
        cur = snap_skull(cur + tang * (blen / static_cast<float>(kSteps)) +
                         blat * (curl_a * std::sin(u * 1.6f * kPi + curl_p) * 0.32f),
                         (0.00020f + 0.00042f * std::sin(u * kPi)) * hs);
        sp.push_back(cur);
      }
      emit_native_hair_curve(
          scalp_mesh, sp, (0.000016f + 0.000011f * rand01(bseed + 8u)) * st.shaft_scale * hs,
          st.pick_strand_mat(bseed, r0, false), 4u, 4u, 1.0f, 0.56f, 0.84f, rand_signed(bseed + 9u) * 0.09f);
      ++st.res.scalp_strands;
    }
  }

  // 2. Plush swept-back crown loft & brushed temporal side-volume bridge into raised `tie_pt`.
  {
    std::vector<uint32_t> crown_v;
    crown_v.reserve(512u);
    for (size_t i = 0u; i < st.nv; ++i) {
      if (st.atlas->facs_weights[i * 8u + 7u] > 16u || st.atlas->follicles[i * 4u] < 96u) continue;
      const V3& p = st.f_pos[i];
      if (p.y > st.ear_max_y + 0.006f * hs && p.z > st.head_c.z - 0.060f * hs &&
          (p.z <= st.head_c.z + 0.024f * hs || p.y >= hannah_oval_hairline_recess_y(st, p.x) - 0.004f * hs)) {
        crown_v.push_back(static_cast<uint32_t>(i));
      }
    }
    const int n_crown = crown_v.empty() ? 0 : static_cast<int>(std::max(110.0f, 420.0f * st.dens_sc));
    const V3 u1 = norm3(tie_pt - st.head_c);
    const float off1 = std::max(0.001f * hs, len3(tie_pt - st.head_c) - st.collider.query_radius(u1));
    std::vector<V3> fsp;
    for (int ci = 0; ci < n_crown; ++ci) {
      const uint32_t cseed = 0xC801u + static_cast<uint32_t>(ci * 2654435761u);
      const uint32_t vi = crown_v[(static_cast<size_t>(ci) * 747796405u) % crown_v.size()];
      const V3 rn = st.f_nrm[vi];
      const V3 ju = safe_lat(rn);
      const V3 jv = norm3(cross3(rn, ju));
      const V3 r0 = snap_skull(st.f_pos[vi] + eval_hannah_hairline_arch(st.f_pos[vi], rn, st.head_c, hs) +
                               ju * (rand_signed(cseed + 1u) * 0.0032f * hs) +
                               jv * (rand_signed(cseed + 2u) * 0.0032f * hs), 0.00040f * hs);
      const V3 d0 = r0 - st.head_c;
      const V3 u0 = d0 * (1.0f / std::max(0.02f, len3(d0)));
      float lock_frac = 0.0f;
      float lock_crest = 0.0f;
      eval_ponytail_combed_ribbon(std::atan2(r0.x, r0.z - st.head_c.z + 1e-4f), lock_frac, lock_crest);
      const float crown_top_w = smoothstep01(0.32f, 0.85f, u0.y);
      const float side_vol_w = smoothstep01(0.36f, 0.78f, std::fabs(u0.x)) * (1.0f - 0.55f * crown_top_w);
      const float loft_peak = (0.0042f + 0.0034f * crown_top_w + 0.0028f * side_vol_w +
                               0.0014f * std::max(0.0f, lock_crest)) * hs;
      const float wave_ph = rand01(cseed + 3u) * 2.0f * kPi;
      sp.clear();
      sp.push_back(r0);
      constexpr int kCS = 9;
      for (int k = 1; k <= kCS; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kCS);
        const V3 dt = geodesic_slerp_dir(u0, u1, t);
        const float sm_t = t * t * (3.0f - 2.0f * t);
        const float arch_env = std::sin(t * kPi) * (0.42f + 0.58f * smoothstep01(0.06f, 0.36f, t));
        const float r_off = 0.00040f * hs * (1.0f - sm_t) + off1 * sm_t + loft_peak * arch_env;
        V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off) +
               safe_lat(dt) * ((-lock_frac * 0.0032f + std::sin(t * 1.8f * kPi + wave_ph) * 0.0010f) * arch_env * hs);
        if (t < 0.90f) q = st.deflect_around_auricles(st.collider.push_outside(st.deflect_around_auricles(q), 0.00080f * hs));
        sp.push_back(q);
      }
      smooth_hair_spine_c2(sp, 2);
      for (size_t k = 1u; k + 1u < sp.size(); ++k) {
        sp[k] = st.collider.push_outside(st.deflect_around_auricles(sp[k]), 0.00075f * hs);
      }
      const uint8_t mat = st.pick_strand_mat(cseed, r0, false);
      const float ao0 = clampf(0.49f + 0.08f * lock_crest, 0.42f, 0.62f);
      const float ao1 = clampf(0.79f + 0.10f * lock_crest, 0.66f, 0.92f);
      if ((ci % 3) == 0) {
        emit_tapered_strand_tube(scalp_mesh, sp, 0.00032f * st.shaft_scale * hs, 1.42f,
                                 mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(cseed + 4u) * 0.07f, false);
      }
      fsp.resize(sp.size());
      for (int sf = 0; sf < 2; ++sf) {
        const uint32_t ss = cseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
        const float ang = static_cast<float>(sf) * kPi + rand01(ss + 1u) * 1.1f;
        const float off_m = (0.00045f + 0.00055f * rand01(ss + 2u)) * hs;
        for (size_t k = 0u; k < sp.size(); ++k) {
          const float env = std::sin(static_cast<float>(k) / static_cast<float>(sp.size() - 1u) * kPi);
          const V3 dn = norm3(sp[k] - st.head_c);
          V3 qs = sp[k] + safe_lat(dn) * (std::cos(ang) * off_m * env) + dn * (std::sin(ang) * off_m * 0.45f * env);
          if (k > 0u && k + 1u < sp.size()) qs = st.collider.push_outside(st.deflect_around_auricles(qs), 0.00060f * hs);
          fsp[k] = qs;
        }
        emit_native_hair_curve(scalp_mesh, fsp, (0.000038f + 0.000022f * rand01(ss + 3u)) * st.shaft_scale * hs,
                               mat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(ss + 4u) * 0.09f);
      }
      ++st.res.scalp_strands;
    }
  }

  // 3. Airy backlit upper-temple flyaways + delicate curving ear-framing blonde tendrils (zero ear clip!).
  for (int side = 0; side < 2; ++side) {
    const float s = (side == 0) ? 1.0f : -1.0f;
    std::vector<uint32_t> upper_tv, ear_tv;
    upper_tv.reserve(128u);
    ear_tv.reserve(128u);
    for (size_t i = 0u; i < st.nv; ++i) {
      if (st.atlas->facs_weights[i * 8u + 7u] > 16u) continue;
      const V3& p = st.f_pos[i];
      if (p.x * s < 0.040f * hs) continue;
      const uint8_t fw = st.atlas->follicles[i * 4u];
      if (fw >= 22u && p.y >= st.ear_max_y + 0.010f * hs && p.y <= st.head_c.y + 0.088f * hs &&
          p.z >= st.ear_z_ant - 0.022f * hs && p.z <= st.head_c.z + 0.056f * hs) upper_tv.push_back(static_cast<uint32_t>(i));
      if (fw >= 36u && p.y >= st.ear_min_y + 0.006f * hs && p.y <= st.ear_max_y + 0.016f * hs &&
          p.z >= st.ear_z_post - 0.028f * hs && p.z <= st.ear_z_post - 0.003f * hs) ear_tv.push_back(static_cast<uint32_t>(i));
    }
    if (!upper_tv.empty()) {
      for (int fi = 0; fi < 20; ++fi) {
        const uint32_t fseed = 0x7A21u + static_cast<uint32_t>((side * 64 + fi) * 3266489917u);
        const V3 root_f = snap_skull(st.f_pos[upper_tv[(static_cast<size_t>(fi) * 2246822519u) % upper_tv.size()]], 0.00020f * hs);
        const float flen = (0.028f + 0.036f * rand01(fseed + 1u)) * hs;
        const float out_lift = (0.0045f + 0.0075f * rand01(fseed + 2u)) * hs;
        const float fph = rand01(fseed + 3u) * 2.0f * kPi;
        const float y_tilt = (-0.06f + 0.34f * rand01(fseed + 4u)) * flen;
        sp.clear();
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) * 0.1f;
          const float bow = out_lift * std::sin(std::min(1.0f, u * 1.08f) * kPi * 0.90f);
          V3 q = root_f + V3{s * (bow + 0.0022f * std::sin(u * 2.1f * kPi + fph) * u * hs),
                             y_tilt * u - 0.0055f * u * u * hs, -flen * 0.84f * u};
          sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), (0.0006f + 0.0014f * u) * hs));
        }
        smooth_hair_spine_c2(sp, 2);
        emit_native_hair_curve(scalp_mesh, sp, (0.000024f + 0.000014f * rand01(fseed + 5u)) * st.shaft_scale * hs,
                               st.pick_strand_mat(fseed, root_f, false), 4u, 4u, 1.0f, 0.58f, 0.88f, rand_signed(fseed + 6u) * 0.11f);
        ++st.res.scalp_strands;
      }
    }
    const auto& src_v = ear_tv.empty() ? upper_tv : ear_tv;
    if (!src_v.empty()) {
      for (int ti = 0; ti < 12; ++ti) {
        const uint32_t tseed = 0xE921u + static_cast<uint32_t>((side * 64 + ti) * 2246822519u);
        const V3 root_t = snap_skull(st.f_pos[src_v[(static_cast<size_t>(ti) * 374761393u) % src_v.size()]], 0.00020f * hs);
        const bool is_outer_arc = (ti < 4);
        const float tlen = (is_outer_arc ? (0.068f + 0.028f * rand01(tseed + 1u)) : (0.052f + 0.026f * rand01(tseed + 1u))) * hs;
        const float out_bow = (is_outer_arc ? ((s > 0.0f ? 0.0115f : 0.0095f) + 0.0050f * rand01(tseed + 2u))
                                            : (0.0048f + 0.0034f * rand01(tseed + 2u))) * hs;
        const float fwd_curve = (is_outer_arc ? (0.0075f + 0.0055f * rand01(tseed + 3u))
                                              : (-0.0065f - 0.0050f * rand01(tseed + 3u))) * hs;
        const float ph_w = rand01(tseed + 4u) * 2.0f * kPi;
        sp.clear();
        for (int k = 0; k <= 14; ++k) {
          const float u = static_cast<float>(k) / 14.0f;
          const float c_bow = out_bow * std::sin(std::min(1.0f, u * 1.10f) * kPi * 0.88f) -
                              (is_outer_arc ? 0.0125f : 0.0090f) * u * u * hs;
          const float arc_z = -0.0080f * std::sin(std::min(1.0f, u * 1.8f) * 0.5f * kPi) * hs +
                              fwd_curve * smoothstep01(0.28f, 0.92f, u) + 0.0026f * std::cos(u * 1.6f * kPi + ph_w) * u * hs;
          V3 q = root_t + V3{s * (c_bow + 0.0024f * std::sin(u * 1.9f * kPi + ph_w) * u * hs), -tlen * std::pow(u, 1.05f), arc_z};
          if (u > 0.04f && u < 0.78f) q = st.deflect_around_auricles(q);
          const float cw = smoothstep01(st.head_c.y - 0.160f * hs, st.head_c.y - 0.095f * hs, q.y);
          if (cw > 1e-3f) q = q + (st.collider.push_outside(q, (0.0010f + 0.0020f * u) * hs) - q) * cw;
          sp.push_back(push_outside_neck_and_thorax(st, q, 0.0022f * hs));
        }
        smooth_hair_spine_c2(sp, 3);
        for (size_t k = 1u; k + 1u < sp.size(); ++k) {
          const float uk = static_cast<float>(k) / static_cast<float>(sp.size() - 1u);
          if (uk < 0.78f) sp[k] = st.deflect_around_auricles(sp[k]);
          sp[k] = push_outside_neck_and_thorax(st, sp[k], 0.0020f * hs);
        }
        const uint8_t tmat = st.pick_strand_mat(tseed, root_t, false);
        for (int sf = 0; sf < 4; ++sf) {
          const uint32_t ss = tseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
          std::vector<V3> fsp = sp;
          const float sx_j = rand_signed(ss + 1u) * 0.0012f * hs;
          const float sz_j = rand_signed(ss + 2u) * 0.0010f * hs;
          for (size_t k = 1u; k < fsp.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
            const float splay = uk * (1.0f - 0.48f * smoothstep01(0.62f, 1.0f, uk));
            fsp[k].x += sx_j * splay;
            fsp[k].z += sz_j * splay;
            if (uk < 0.78f) fsp[k] = st.deflect_around_auricles(fsp[k]);
          }
          emit_native_hair_curve(scalp_mesh, fsp, (0.000024f + 0.000014f * rand01(ss + 3u)) * st.shaft_scale * hs,
                                 tmat, 4u, 3u, 0.85f, 0.58f, 0.90f, rand_signed(ss + 4u) * 0.10f);
        }
        ++st.res.scalp_strands;
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
