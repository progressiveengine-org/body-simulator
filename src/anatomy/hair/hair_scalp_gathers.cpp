// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3 `Hair_Scalp` gathered-style geometry: cascading high ponytail, coiled low
 * chignon bun, high messy top-knot, right-shoulder 3-strand braid and face-framing
 * temple wisps.
 */
#include "anatomy/hair/hair_build_state.h"
#include "anatomy/hair/hannah_hairline_wisps.h"
#include "core/parallel_for.h"

namespace bs::anatomy::hair_detail {

namespace {

struct NativeFiberOut {
  std::vector<V3> spine;
  float radius = 0.0f;
  float ao0 = 0.0f;
  float ao1 = 0.0f;
  float jitter = 0.0f;
  uint8_t j_a = 4u;
  uint8_t j_b = 3u;
  float j_wa = 1.0f;
};

struct StrandOut {
  std::vector<V3> spine;
  std::vector<NativeFiberOut> fibers;
  V3 mat_root{};
  uint32_t seed = 0u;
  float radius = 0.0f;
  float width_aspect = 1.0f;
  float ao0 = 0.0f;
  float ao1 = 0.0f;
  float jitter = 0.0f;
  uint8_t j_a = 4u;
  uint8_t j_b = 3u;
  float j_wa = 1.0f;
  bool emit_tube = true;
  bool tube_emit_curve = true;
  bool has_xpbd = false;
  physics::HairPhysicsReport xpbd_rep{};
};

void emit_strand_batch(
    HairBuildState& st,
    ProceduralBoneMesh& scalp_mesh,
    const std::vector<StrandOut>& batch,
    bool count_scalp_strands) {
  for (const auto& s : batch) {
    if (s.has_xpbd) {
      st.res.physics_report.strands_solved += s.xpbd_rep.strands_solved;
      st.res.physics_report.total_nodes += s.xpbd_rep.total_nodes;
      st.res.physics_report.collision_pushes += s.xpbd_rep.collision_pushes;
      st.res.physics_report.non_finite_nodes += s.xpbd_rep.non_finite_nodes;
      st.res.physics_report.max_length_strain_pct =
          std::max(st.res.physics_report.max_length_strain_pct, s.xpbd_rep.max_length_strain_pct);
      st.res.physics_report.max_tip_displacement_mm =
          std::max(st.res.physics_report.max_tip_displacement_mm, s.xpbd_rep.max_tip_displacement_mm);
    }
    const uint8_t s_mat = st.pick_strand_mat(s.seed, s.mat_root, false);
    if (s.emit_tube) {
      emit_tapered_strand_tube(
          scalp_mesh, s.spine, s.radius, s.width_aspect, s_mat,
          s.j_a, s.j_b, s.j_wa, s.ao0, s.ao1, s.jitter, s.tube_emit_curve);
    }
    for (const auto& f : s.fibers) {
      emit_native_hair_curve(
          scalp_mesh, f.spine, f.radius, s_mat,
          f.j_a, f.j_b, f.j_wa, f.ao0, f.ao1, f.jitter);
    }
    if (count_scalp_strands) ++st.res.scalp_strands;
  }
}

}  // namespace

void HairBuildState::build_scalp_gather_style(ProceduralBoneMesh& scalp_mesh,
                                              const ScalpStyleConfig& cfg,
                                              const V3& tie_pt) {
  // 1B. Sculpted Cascading High Ponytail (`#07 Hannah Moeller`) OR Coiled Low Chignon Bun (`#05 Anna Hartmann`)!
  if (cfg.gather == GatherKind::HighPonytail) {
    // Strictly gate young Hannah ponytail elevation, lush wavy arch & volume on `HighPonytail && age_f < 60.0f`.
    const bool young_hannah = is_hannah_young_ponytail(*this, cfg);
    V3 eff_tie_pt = tie_pt;
    if (young_hannah) {
      adjust_hannah_ponytail_tie_pt(*this, cfg, eff_tie_pt);
    }
    // Snug matte-black wrapped fabric hair elastic seated cleanly against the upper occiput collar
    // (young Hannah uses seamless solid multi-wrap matte-black cords + recessed tie core; zero split gap!).
    const V3 tie_dir_h = young_hannah ? norm3(eff_tie_pt - head_c) : norm3(V3{0.004f, 0.058f, -0.086f});
    if (young_hannah) {
      emit_hannah_matte_black_hair_elastic(*this, scalp_mesh, eff_tie_pt, tie_dir_h);
    } else {
      constexpr int kArcSeg = 20;
      const V3 tie_ctr = eff_tie_pt + tie_dir_h * (0.0012f * h_scale);
      V3 e1{1.0f, 0.0f, 0.0f};
      V3 e2 = norm3(cross3(tie_dir_h, e1));
      if (e2.y < 0.0f) e2 = e2 * -1.0f;
      std::vector<V3> band_sp;
      band_sp.reserve(kArcSeg + 1);
      for (int wrap = 0; wrap < 2; ++wrap) {
        const float ax_off = (wrap == 0 ? -0.0021f : 0.0021f) * h_scale;
        const float r_maj = (wrap == 0 ? 0.0170f : 0.0178f) * h_scale;
        for (int arc = 0; arc < 2; ++arc) {
          band_sp.clear();
          const float a_lo = (arc == 0) ? (0.18f * static_cast<float>(wrap)) : (kPi + 0.18f * static_cast<float>(wrap));
          for (int bi = 0; bi <= kArcSeg; ++bi) {
            const float a = a_lo + (210.0f * (kPi / 180.0f)) * static_cast<float>(bi) / static_cast<float>(kArcSeg);
            const float r_mod = r_maj * (1.0f + 0.03f * std::sin(a * 2.0f + static_cast<float>(wrap)));
            band_sp.push_back(tie_ctr + tie_dir_h * ax_off + e1 * (std::cos(a) * r_mod) + e2 * (std::sin(a) * r_mod));
          }
          emit_tapered_strand_tube(
              scalp_mesh, band_sp, 0.0026f * h_scale, 1.28f,
              static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 4u, 1.0f, 0.09f, 0.09f, 0.0f);
        }
      }
    }
    // Lush 26-Ribbon Silky Scandinavian Honey-Ash Blonde Ponytail (`young_hannah`: organic helical lock
    // width/depth variation, soft natural tip taper, zero underside white specular edge, gravity-aligned on
    // deeply pitched/inverted poses; legacy path preserved verbatim for age >= 60).
    const V3 raw_g{opt.physics.gravity_mps2[0], opt.physics.gravity_mps2[1], opt.physics.gravity_mps2[2]};
    const V3 grav_local = (len3(raw_g) > 0.2f) ? norm3(raw_g) : V3{0.0f, -1.0f, 0.0f};
    const float inv_grav_w = smoothstep01(-0.84f, -0.30f, grav_local.y);
    const size_t n_tail = static_cast<size_t>(std::max(520.0f, (young_hannah ? 3400.0f : 2600.0f) * dens_sc));
    const uint32_t kCoreLocks = young_hannah ? 8u : 5u;
    const uint32_t kMantleLocks = young_hannah ? 18u : 9u;
    const uint32_t kPrimaryLocks = kCoreLocks + kMantleLocks;
    constexpr uint32_t kSubPerPrimary = 3u;
    const V3 p_out = young_hannah ? norm3(V3{0.0f, 0.32f, -0.947f}) : norm3(V3{0.0f, 0.06f, -0.998f});
    V3 pe1{1.0f, 0.0f, 0.0f};
    V3 pe2 = norm3(cross3(tie_dir_h, pe1));
    if (pe2.y < 0.0f) pe2 = pe2 * -1.0f;
    std::vector<StrandOut> tail_out(n_tail);
    bs::parallel_for(0u, n_tail, [&](size_t ti) {
      const uint32_t seed = 0x51A7u + static_cast<uint32_t>(ti * 374761393u);
      const uint32_t p_id = static_cast<uint32_t>(ti % kPrimaryLocks);
      const uint32_t sub_id = static_cast<uint32_t>((ti / kPrimaryLocks) % kSubPerPrimary);
      const uint32_t pseed = 0x9C31u + p_id * 2654435761u;
      const uint32_t sub_seed = pseed ^ static_cast<uint32_t>((sub_id + 1u) * 2246822519u);
      const bool is_core = (p_id < kCoreLocks);
      const float p_ang = is_core
                              ? (static_cast<float>(p_id) * (2.0f * kPi / static_cast<float>(kCoreLocks)) + 0.35f + rand_signed(pseed + 1u) * 0.14f)
                              : (static_cast<float>(p_id - kCoreLocks) * (2.0f * kPi / static_cast<float>(kMantleLocks)) - 0.5f * kPi + rand_signed(pseed + 1u) * 0.12f);
      // Never spawn bright flyaways on the shadowed underside of young Hannah's ponytail (kills white underside rim!).
      const bool tail_fly = young_hannah ? (!is_core && std::sin(p_ang) > -0.20f && (ti % 42u == 0u)) : (!is_core && (ti % 14u == 0u));
      const float depth_tier = young_hannah ? (0.82f + 0.32f * rand01(pseed + 15u)) : 1.0f;
      const float p_rr = young_hannah
                             ? ((is_core ? (0.0034f + 0.0068f * std::sqrt(rand01(pseed + 2u)))
                                         : (0.0110f + 0.0074f * std::sqrt(rand01(pseed + 2u)) * depth_tier)) * h_scale)
                             : ((is_core ? (0.0024f + 0.0038f * std::sqrt(rand01(pseed + 2u)))
                                         : (0.0076f + 0.0042f * std::sqrt(rand01(pseed + 2u)))) * h_scale);
      const float sub_ang = static_cast<float>(sub_id) * (2.0f * kPi / static_cast<float>(kSubPerPrimary)) + rand_signed(sub_seed + 1u) * 0.34f;
      const float sub_off_r = (0.0022f + 0.0014f * rand01(sub_seed + 2u)) * h_scale;
      const float fib_ang = rand01(seed + 1u) * 2.0f * kPi;
      const float fib_rr = std::sqrt(rand01(seed + 2u)) * (young_hannah ? (tail_fly ? 0.0024f : 0.0018f)
                                                                        : (tail_fly ? 0.0026f : 0.0020f)) * h_scale;
      const float rib_u_tan = (static_cast<float>(sub_id) - 1.0f) * 0.45f + rand_signed(seed + 11u) * 0.54f;
      const float rib_u_rad = rand_signed(seed + 12u) * 0.78f;
      const float rib_twist = rand_signed(pseed + 11u) * (young_hannah ? 1.45f : 0.90f);
      const float rib_half_w = (is_core ? 0.0052f : ((young_hannah ? 0.0044f : 0.0062f) + (young_hannah ? 0.0058f : 0.0024f) * rand01(pseed + 12u))) * h_scale;
      const float rib_half_t = (is_core ? 0.0026f : (0.0022f + 0.0016f * rand01(pseed + 13u))) * h_scale;
      const float helix_drift = young_hannah ? (0.34f * rand_signed(pseed + 19u) + 0.18f * std::sin(p_ang * 2.0f + 0.6f)) : 0.0f;

      const float cx_raw = (std::cos(p_ang) * p_rr + std::cos(sub_ang) * (sub_off_r * 0.45f) + std::cos(fib_ang) * fib_rr) * (young_hannah ? 1.05f : 1.0f);
      const float cy_raw = (std::sin(p_ang) * p_rr + std::sin(sub_ang) * (sub_off_r * 0.42f) + std::sin(fib_ang) * fib_rr) * 0.94f;
      V3 r_col = pe1 * cx_raw + pe2 * cy_raw;
      const float r_col_lim = (young_hannah ? 0.0206f : 0.0144f) * h_scale;
      const float r_col_len = len3(r_col);
      const float r_col_sc = (r_col_len > r_col_lim) ? (r_col_lim / r_col_len) : 1.0f;
      r_col = r_col * r_col_sc;
      const float cx0 = cx_raw * r_col_sc;
      const float cy0 = cy_raw * r_col_sc;
      const V3 r0 = eff_tie_pt - tie_dir_h * (0.0028f * h_scale) + r_col;

      // Softly layered tapered ribbon ends draping cleanly down upper back (outer lateral & underside locks
      // naturally shorter than central locks for a soft organic tip taper matching `head_back_transparent_background_2k.png`).
      const float center_w = 1.0f - std::fabs(std::cos(p_ang)) * (young_hannah ? 0.56f : 0.36f);
      const float lower_w = 0.5f * (1.0f - std::sin(p_ang));
      const float primary_len = young_hannah
                                    ? ((is_core ? (0.284f + 0.036f * rand01(pseed + 3u))
                                                : (0.194f + 0.078f * center_w - 0.016f * lower_w + 0.030f * rand01(pseed + 3u))) * h_scale)
                                    : ((is_core ? (0.256f + 0.028f * rand01(pseed + 3u))
                                                : (0.198f + 0.046f * center_w + 0.026f * lower_w + 0.018f * rand01(pseed + 3u))) * h_scale);
      const float sub_len = young_hannah
                                ? (primary_len * (0.935f + 0.075f * rand01(sub_seed + 3u) - 0.042f * std::min(1.0f, rib_u_tan * rib_u_tan)))
                                : (primary_len * (0.91f + 0.12f * rand01(sub_seed + 3u)));
      const float t_len = young_hannah
                              ? (sub_len * (tail_fly ? (0.76f + 0.22f * rand01(seed + 3u)) : (0.940f + 0.070f * rand01(seed + 3u))))
                              : (sub_len * (tail_fly ? (0.76f + 0.28f * rand01(seed + 3u)) : (0.90f + 0.12f * rand01(seed + 3u))));

      const float p_flare = young_hannah
                                ? ((is_core ? 0.0042f : (0.0072f + 0.0052f * rand01(pseed + 4u))) * h_scale)
                                : ((is_core ? 0.0095f : (0.0175f + 0.0065f * rand01(pseed + 4u))) * h_scale);
      const float p_wave_ph = young_hannah
                                  ? (0.30f + std::sin(p_ang) * 0.55f + rand_signed(pseed + 5u) * 0.95f)
                                  : (0.30f + std::sin(p_ang) * 0.65f + std::cos(p_ang * 2.0f) * 0.35f + rand_signed(pseed + 5u) * 0.26f);
      const float p_wave_freq = young_hannah ? (1.38f + 0.72f * rand01(pseed + 6u)) : (1.55f + 0.28f * rand01(pseed + 6u));
      const float p_wave_amp = (young_hannah ? (0.0095f + 0.0072f * rand01(pseed + 7u))
                                             : (0.0075f + 0.0048f * rand01(pseed + 7u))) * h_scale;
      const float p_x_bias = std::cos(p_ang) * (is_core ? 0.0055f : 0.0125f) * h_scale;
      const float sub_wx_off = std::cos(sub_ang) * sub_off_r * (young_hannah ? 1.05f : 1.45f);
      const float sub_wz_off = std::sin(sub_ang) * sub_off_r * (young_hannah ? 0.85f : 1.15f);
      const float sub_ph_j = rand_signed(sub_seed + 5u) * (young_hannah ? 0.14f : 0.20f);
      const float fiber_ox_s = rand_signed(seed + 4u);
      const float fiber_oz_s = rand_signed(seed + 5u);
      const float fiber_ph_j = rand_signed(seed + 16u) * (young_hannah ? 0.08f : 0.16f);
      const float arch_h_scale = is_core ? 0.036f : (0.044f + 0.008f * std::max(0.0f, std::sin(p_ang)));
      const float underside_01 = smoothstep01(0.15f, -0.75f, std::sin(p_ang));
      constexpr int kTS = 18;
      StrandOut& out = tail_out[ti];
      out.spine.reserve(kTS + 1);
      for (int k = 0; k <= kTS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kTS);
        const float wave_env = smoothstep01(0.08f, 0.44f, u);
        const float global_freq = young_hannah ? 1.46f : 1.45f;
        const float global_wx = std::sin(u * global_freq * kPi + 0.25f) * (young_hannah ? 0.0052f : 0.0068f) * wave_env * h_scale;
        const float global_wz = std::cos(u * global_freq * kPi + 0.25f) * (young_hannah ? 0.0038f : 0.0046f) * wave_env * h_scale;
        const float lock_wx = std::sin(u * p_wave_freq * kPi + p_wave_ph + sub_ph_j * wave_env) * p_wave_amp * wave_env;
        const float lock_wz = std::cos(u * (p_wave_freq * 0.94f) * kPi + p_wave_ph + sub_ph_j * wave_env) * (p_wave_amp * 0.72f) * wave_env;
        const float micro_w = std::sin(u * 2.2f * kPi + p_wave_ph + fiber_ph_j) *
                              (tail_fly ? 0.0018f : (young_hannah ? 0.00045f : 0.00055f)) * wave_env * h_scale;
        V3 q{};
        if (young_hannah) {
          V3 c_u{}, n_out{};
          eval_hannah_ponytail_frame_grav(eff_tie_pt, tie_dir_h, t_len, arch_h_scale, h_scale, u, grav_local, c_u, n_out);
          const float belly_full = std::sin(std::min(1.0f, u * 1.28f) * 0.5f * kPi) *
                                   (1.0f - 0.42f * smoothstep01(0.48f, 1.0f, u));
          const float sx_u = 1.0f + 0.34f * belly_full - 0.62f * smoothstep01(0.50f, 1.0f, u);
          const float sz_u = 0.84f + 0.16f * belly_full - 0.48f * smoothstep01(0.50f, 1.0f, u);
          // Gentle helical inter-lock rotation breaks up uniform vertical parallel striping down the back ponytail.
          const float h_ang = helix_drift * smoothstep01(0.08f, 0.92f, u);
          const float ch = std::cos(h_ang), sh = std::sin(h_ang);
          const float rot_x = cx0 * ch - cy0 * sh;
          const float rot_y = cx0 * sh + cy0 * ch;
          const float rib_taper = (0.42f + 0.58f * std::sin(std::min(1.0f, u * 1.18f) * 0.5f * kPi)) *
                                  (1.0f - 0.68f * smoothstep01(0.56f, 1.0f, u));
          const float tw_a = p_ang + h_ang + rib_twist * u;
          const float rib_dx = (-std::sin(tw_a) * (rib_u_tan * rib_half_w) + std::cos(tw_a) * (rib_u_rad * rib_half_t)) * rib_taper;
          const float rib_dn = (std::cos(tw_a) * (rib_u_tan * rib_half_w) + std::sin(tw_a) * (rib_u_rad * rib_half_t)) * rib_taper * 0.68f;
          const float sub_env = (0.35f + 0.65f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.68f * smoothstep01(0.56f, 1.0f, u));
          const float fib_env = tail_fly ? (0.35f + 0.65f * u)
                                         : ((0.25f + 0.75f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.72f * smoothstep01(0.54f, 1.0f, u)));
          const float fib_amp_x = (tail_fly ? 0.0048f : 0.0020f) * h_scale;
          const float fib_amp_n = (tail_fly ? 0.0038f : 0.0016f) * h_scale;
          const float front_peek_bias = 0.0055f * smoothstep01(0.32f, 0.92f, u) * (1.0f - inv_grav_w) * h_scale;
          // Tuck underside silhouette strands gently inward behind the ponytail volume (kills sharp white edge!).
          const float under_tuck_n = 0.0032f * underside_01 * smoothstep01(0.14f, 0.80f, u) * h_scale;
          const float off_x = rot_x * sx_u + std::cos(p_ang + h_ang) * p_flare * belly_full + global_wx + front_peek_bias +
                              lock_wx + rib_dx + sub_wx_off * sub_env + fiber_ox_s * fib_amp_x * fib_env + micro_w;
          const float off_n = rot_y * sz_u + std::sin(p_ang + h_ang) * p_flare * 0.34f * belly_full + under_tuck_n +
                              rib_dn + sub_wz_off * sub_env + fiber_oz_s * fib_amp_n * fib_env;
          q = c_u + pe1 * off_x + n_out * off_n + V3{0.0f, 0.0f, global_wz + lock_wz};
          if (u < 0.14f) {
            const float tie_clear = smoothstep01(0.0f, 0.14f, u);
            const float r_cap = 0.0208f * h_scale * (1.0f + 2.15f * tie_clear * tie_clear);
            const V3 rel_t = q - eff_tie_pt;
            const V3 perp_t = rel_t - tie_dir_h * dot3(rel_t, tie_dir_h);
            const float r_perp = len3(perp_t);
            if (r_perp > r_cap) q = q + perp_t * ((r_cap / r_perp) - 1.0f);
          }
        } else {
          const float arch_y = (is_core ? 0.032f : (0.040f + 0.008f * std::max(0.0f, std::sin(p_ang)))) * h_scale *
                               std::sin(std::min(1.0f, u * 1.32f) * kPi) * (1.0f - 0.54f * u);
          const float y_drop = -t_len * std::pow(u, 1.12f) + arch_y;
          const float z_out = -(0.046f * std::pow(u, 0.44f) + 0.014f * std::pow(u, 1.38f) -
                                0.017f * smoothstep01(0.50f, 1.0f, u)) * h_scale;
          const float belly = std::sin(std::min(1.0f, u * 1.25f) * 0.5f * kPi) * (1.0f - 0.58f * smoothstep01(0.42f, 1.0f, u));
          const float tip_inward_x = -std::cos(p_ang) * (is_core ? 0.0032f : 0.0078f) * smoothstep01(0.56f, 1.0f, u) * h_scale;
          const float sub_env = (0.28f + 0.72f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.76f * smoothstep01(0.48f, 1.0f, u));
          const float fib_env = tail_fly ? (0.45f + 0.95f * u)
                                         : ((0.20f + 0.80f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.82f * smoothstep01(0.46f, 1.0f, u)));
          const float fib_amp_x = (tail_fly ? 0.0062f : 0.0030f) * h_scale;
          const float fib_amp_z = (tail_fly ? 0.0048f : 0.0024f) * h_scale;
          q = r0 + p_out * (0.014f * h_scale * smoothstep01(0.0f, 0.22f, u)) +
              pe1 * (std::cos(p_ang) * p_flare * belly + p_x_bias * belly + global_wx +
                     lock_wx + tip_inward_x + sub_wx_off * sub_env + fiber_ox_s * fib_amp_x * fib_env + micro_w) +
              V3{0.0f, y_drop,
                 z_out + std::sin(p_ang) * p_flare * belly * 0.56f + global_wz + lock_wz +
                     sub_wz_off * sub_env + fiber_oz_s * fib_amp_z * fib_env};
          if (u < 0.18f) {
            const float tie_clear = smoothstep01(0.03f, 0.18f, u);
            const float r_cap = 0.0148f * h_scale * (1.0f + 2.10f * tie_clear);
            const V3 rel_t = q - eff_tie_pt;
            const V3 perp_t = rel_t - tie_dir_h * dot3(rel_t, tie_dir_h);
            const float r_perp = len3(perp_t);
            if (r_perp > r_cap) q = q + perp_t * ((r_cap / r_perp) - 1.0f);
          }
        }
        if (young_hannah && q.y > ear_min_y - 0.020f * h_scale) {
          q = deflect_around_auricles(q);
        }
        const float col_w = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
        if (col_w > 1e-3f) {
          const V3 qp = collider.push_outside(q, (young_hannah ? 0.0062f : 0.0055f) * h_scale);
          q = q + (qp - q) * col_w;
        }
        if (young_hannah && u > 0.16f) {
          q = push_outside_neck_and_thorax(*this, q, 0.0048f * h_scale);
        }
        out.spine.push_back(q);
      }
      smooth_hair_spine_c2(out.spine, young_hannah ? 3 : 2);
      // Preserve sculpted cohesive salon curtain upright (`2.60f`), relaxing naturally under deep pitch/inversion!
      if (run_xpbd_physics && out.spine.size() >= 3u) {
        std::vector<std::array<float, 3>> arr(out.spine.size());
        for (size_t k = 0u; k < out.spine.size(); ++k) arr[k] = {out.spine[k].x, out.spine[k].y, out.spine[k].z};
        const float eff_stiff = young_hannah ? (2.60f * (1.0f - 0.72f * inv_grav_w)) : 2.60f;
        out.xpbd_rep = physics::solve_single_hair_strand_xpbd(arr, phys_rig, opt.physics, seed, eff_stiff);
        out.has_xpbd = true;
        for (size_t k = 0u; k < out.spine.size(); ++k) out.spine[k] = {arr[k][0], arr[k][1], arr[k][2]};
      }
      // Natural multi-tonal Scandinavian honey-ash blonde depth: soft organic lock variation (no zebra striping!)
      // and shadowed underside (`0.48..0.63`) eliminating the bright pale underside highlight edge in `hero08`.
      const float core_shadow = is_core ? 0.14f : (0.09f * underside_01);
      const float lock_balayage = rand_signed(pseed + 9u) * 0.075f + rand_signed(sub_seed + 4u) * 0.045f;
      const float outer_face_ao = tail_fly ? 0.06f : (0.045f * std::sin(sub_ang) + 0.030f * fiber_oz_s);
      float ao_root = clampf(0.45f - core_shadow + 0.35f * lock_balayage, 0.365f, 0.54f);
      float ao_tip = clampf(0.75f - core_shadow * 0.85f + lock_balayage + outer_face_ao, 0.52f, 0.84f);
      if (young_hannah) {
        const float rib_valley_01 = clamp01(rib_u_tan * rib_u_tan);
        const float rib_inner_01 = clamp01(0.5f * (1.0f - rib_u_rad));
        const float lock_layer_01 = 0.5f + 0.5f * std::cos(static_cast<float>(p_id) * 2.39996f + 0.4f);
        const float back_outer_01 = smoothstep01(-0.15f, 0.85f, std::sin(p_ang));
        if (is_core) {
          ao_root = clampf(0.44f + 0.045f * lock_layer_01 + 0.025f * rand_signed(pseed + 9u), 0.42f, 0.54f);
          ao_tip = clampf(0.49f + 0.065f * lock_layer_01 + 0.035f * rib_u_rad + 0.030f * rand_signed(pseed + 9u), 0.44f, 0.60f);
        } else {
          // Gentle ribbon-edge modulation (`0.26x` vs `0.72x` Round-3 zebra) + deep underside shadow suppression.
          const float crest_01 = clamp01((1.0f - 0.26f * rib_valley_01) * (1.0f - 0.34f * rib_inner_01) *
                                             (0.62f + 0.38f * lock_layer_01) * (1.0f - 0.62f * underside_01) +
                                         0.12f * back_outer_01);
          ao_root = clampf(0.46f + 0.14f * crest_01 - 0.04f * underside_01 + 0.035f * rand_signed(pseed + 9u), 0.44f, 0.64f);
          ao_tip = clampf(0.52f + 0.25f * std::pow(crest_01, 0.90f) - 0.07f * underside_01 +
                              0.050f * rand_signed(pseed + 9u) + 0.030f * rand_signed(sub_seed + 4u),
                          0.44f, 0.80f);
        }
      }
      out.mat_root = eff_tie_pt;
      out.seed = seed;
      out.radius = (tail_fly ? 0.00016f : (young_hannah ? 0.00036f : 0.00034f)) * shaft_scale * h_scale;
      out.width_aspect = tail_fly ? 1.0f : (young_hannah ? 1.38f : 1.24f);
      out.j_a = 4u;
      out.j_b = 3u;
      out.j_wa = 0.68f;
      out.ao0 = ao_root;
      out.ao1 = ao_tip;
      out.jitter = rand_signed(seed + 7u) * (young_hannah ? 0.030f : 0.04f);
      out.emit_tube = true;
      out.tube_emit_curve = false;
      if (out.spine.size() >= 3u) {
        const int n_tf = tail_fly ? 1 : 6;
        out.fibers.resize(static_cast<size_t>(n_tf));
        for (int tf = 0; tf < n_tf; ++tf) {
          const uint32_t ts = seed ^ static_cast<uint32_t>((tf + 1) * 2654435761u);
          const float ta = static_cast<float>(tf) * (2.0f * kPi / static_cast<float>(n_tf)) + rand01(ts + 1u) * 0.65f;
          // Silky tightly-bundled Scandinavian golden-blonde fibers (38-58 um ribbons, 20-28 um halo flyaways).
          const float tr = young_hannah
                               ? ((tail_fly ? (0.000020f + 0.000009f * rand01(ts + 2u))
                                            : (0.000038f + 0.000020f * rand01(ts + 2u))) * shaft_scale * h_scale)
                               : ((tail_fly ? (0.000022f + 0.000010f * rand01(ts + 2u))
                                            : (0.000036f + 0.000020f * rand01(ts + 2u))) * shaft_scale * h_scale);
          const float toff = young_hannah
                                 ? ((0.00016f + 0.00024f * rand01(ts + 3u)) * h_scale)
                                 : ((0.00022f + 0.00034f * rand01(ts + 3u)) * h_scale);
          NativeFiberOut& fib = out.fibers[static_cast<size_t>(tf)];
          fib.spine.resize(out.spine.size());
          for (size_t k = 0u; k < out.spine.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(out.spine.size() - 1u);
            const float splay = tail_fly
                                    ? (0.30f + 0.65f * uk)
                                    : ((0.20f + 0.80f * std::sin(uk * kPi * 0.86f)) * (1.0f - (young_hannah ? 0.88f : 0.78f) * smoothstep01(0.44f, 1.0f, uk)));
            fib.spine[k] = out.spine[k] + V3{std::cos(ta) * toff * splay, 0.0f, std::sin(ta) * toff * splay * 0.62f};
          }
          fib.radius = tr;
          fib.j_a = 4u;
          fib.j_b = 3u;
          fib.j_wa = 0.68f;
          const float fib_crest = young_hannah ? (0.045f * std::sin(ta) * (1.0f - 0.65f * underside_01)) : 0.0f;
          fib.ao0 = tail_fly ? (young_hannah ? 0.58f : 0.54f) : clampf(ao_root + fib_crest * 0.5f, young_hannah ? 0.44f : 0.355f, young_hannah ? 0.66f : 0.60f);
          fib.ao1 = tail_fly ? (young_hannah ? 0.78f : 0.86f) : clampf(ao_tip + fib_crest, young_hannah ? 0.44f : 0.36f, young_hannah ? 0.80f : 0.92f);
          fib.jitter = rand_signed(ts + 4u) * (young_hannah ? 0.055f : 0.055f);
        }
      }
    }, 8u);
    emit_strand_batch(*this, scalp_mesh, tail_out, true);
  } else if (cfg.gather == GatherKind::LowBun) {
    // Soft coiled chignon bun at low nape with authentic silver-grey streaks (`#05 Anna Hartmann`)
    const size_t n_bun = static_cast<size_t>(std::max(85.0f, 220.0f * dens_sc));
    const V3 bun_c = tie_pt + V3{0.0f, -0.006f * h_scale, -0.024f * h_scale};
    std::vector<StrandOut> bun_out(n_bun);
    bs::parallel_for(0u, n_bun, [&](size_t bi) {
      const uint32_t seed = 0xB041u + static_cast<uint32_t>(bi * 668265263u);
      const float th0 = rand01(seed + 1u) * 2.0f * kPi;
      const float r_major = (0.014f + 0.024f * rand01(seed + 2u)) * h_scale;
      const float z_layer = rand_signed(seed + 3u) * 0.014f * h_scale;
      const float arc_span = (1.1f + 1.4f * rand01(seed + 4u)) * kPi;
      constexpr int kBS = 10;
      StrandOut& out = bun_out[bi];
      out.spine.reserve(kBS + 1);
      for (int k = 0; k <= kBS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBS);
        const float a = th0 + u * arc_span;
        const float rm = r_major * (0.85f + 0.25f * std::sin(u * kPi));
        const V3 q = bun_c + V3{std::cos(a) * rm * 1.15f, std::sin(a) * rm * 0.92f,
                                z_layer - 0.012f * h_scale * std::sin(u * kPi)};
        out.spine.push_back(q);
      }
      out.mat_root = bun_c;
      out.seed = seed;
      out.radius = 0.0020f * shaft_scale * h_scale;
      out.width_aspect = 1.55f;
      out.j_a = 4u;
      out.j_b = 3u;
      out.j_wa = 0.85f;
      out.ao0 = 0.42f;
      out.ao1 = 0.86f;
      out.jitter = rand_signed(seed + 6u) * 0.11f;
    }, 8u);
    emit_strand_batch(*this, scalp_mesh, bun_out, true);
  } else if (cfg.gather == GatherKind::HighMessyBun) {
    // Sculpted high messy top-knot bun + playful flyaway crown loops (`S2 #01 Katja Lindemann`)
    const size_t n_bun = static_cast<size_t>(std::max(100.0f, 260.0f * dens_sc));
    const V3 bun_c = tie_pt + V3{0.0f, 0.022f * h_scale, -0.006f * h_scale};
    std::vector<StrandOut> bun_out(n_bun);
    bs::parallel_for(0u, n_bun, [&](size_t bi) {
      const uint32_t seed = 0xB071u + static_cast<uint32_t>(bi * 668265263u);
      const bool is_loop = (bi % 6u == 0u);
      const float th0 = rand01(seed + 1u) * 2.0f * kPi;
      const float r_major = (is_loop ? (0.028f + 0.022f * rand01(seed + 2u))
                                     : (0.012f + 0.024f * rand01(seed + 2u))) * h_scale;
      const float y_layer = rand_signed(seed + 3u) * 0.020f * h_scale;
      const float arc_span = (1.15f + 1.35f * rand01(seed + 4u)) * kPi;
      constexpr int kBS = 10;
      StrandOut& out = bun_out[bi];
      out.spine.reserve(kBS + 1);
      for (int k = 0; k <= kBS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBS);
        const float a = th0 + u * arc_span;
        const float rm = r_major * (0.82f + 0.30f * std::sin(u * kPi));
        const V3 q = bun_c + V3{std::cos(a) * rm * 1.12f,
                                y_layer + (is_loop ? 0.014f : 0.007f) * h_scale * std::sin(u * kPi),
                                std::sin(a) * rm * 1.05f};
        out.spine.push_back(q);
      }
      out.mat_root = bun_c;
      out.seed = seed;
      out.radius = (is_loop ? 0.0012f : 0.0020f) * shaft_scale * h_scale;
      out.width_aspect = is_loop ? 1.15f : 1.55f;
      out.j_a = 4u;
      out.j_b = 4u;
      out.j_wa = 1.0f;
      out.ao0 = 0.38f;
      out.ao1 = 0.88f;
      out.jitter = rand_signed(seed + 6u) * 0.12f;
    }, 8u);
    emit_strand_batch(*this, scalp_mesh, bun_out, true);
  } else if (cfg.gather == GatherKind::SideBraid) {
    // Dense 3-strand interlocking copper-ginger plait draped forward over RIGHT shoulder onto upper chest (`SabineSova2`).
    // Geometry locked to 8K front/side reference: 50 mm wide plait over right clavicle tapering to 22 mm at tie,
    // cinched with a double-wrapped matte-black elastic band at `u = 0.86` (h ~ 1.328 m) and a feathered 100 mm tassel.
    // High-resolution silky 96-step 3-strand copper plait (11.7 steps/cycle eliminates coarse faceted ribbon bends!).
    constexpr int kBraidSteps = 96;
    constexpr int kSubPerStrand = 64;
    const V3 br_start = head_c + V3{-0.054f * h_scale, -0.068f * h_scale, -0.042f * h_scale};
    const float br_len = 0.220f * h_scale;
    auto braid_center = [&](float u) -> V3 {
      // Sweeps from behind right ear -> forward over right clavicle -> vertically down upper right chest.
      const float sweep_u = std::sin(std::min(1.0f, u * 1.55f) * 0.5f * kPi);
      const float x = br_start.x - (0.062f * sweep_u - 0.004f * u) * h_scale;
      const float y = br_start.y - br_len * u;
      // Drape smoothly forward over clavicle & chest sweater (zero floating air-gap kink in front of throat!)
      const float z = br_start.z + (0.118f * smoothstep01(0.06f, 0.72f, u) + 0.022f * smoothstep01(0.45f, 1.0f, u)) * h_scale;
      return {x, y, z};
    };
    constexpr size_t kTotalBraid = 3u * static_cast<size_t>(kSubPerStrand);
    std::vector<StrandOut> braid_out(kTotalBraid);
    bs::parallel_for(0u, kTotalBraid, [&](size_t bi) {
      const int plait = static_cast<int>(bi / static_cast<size_t>(kSubPerStrand));
      const int si = static_cast<int>(bi % static_cast<size_t>(kSubPerStrand));
      const float ph0 = static_cast<float>(plait) * (2.0f * kPi / 3.0f);
      const uint32_t seed = 0xB8A1u + static_cast<uint32_t>((plait * 64 + si) * 374761393u);
      const float sub_a = rand01(seed + 1u) * 2.0f * kPi;
      const float sub_r = std::sqrt(rand01(seed + 2u)) * 0.0088f * h_scale;
      const bool is_wisp = (si % 9 == 0);
      StrandOut& out = braid_out[bi];
      out.spine.reserve(kBraidSteps + 1);
      for (int k = 0; k <= kBraidSteps; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBraidSteps);
        const V3 c = braid_center(u);
        const float taper = 1.0f - 0.52f * smoothstep01(0.0f, 0.86f, u);
        const float amp_x = 0.0145f * taper * h_scale;
        const float amp_z = 0.0092f * taper * h_scale;
        const float cycles = 4.2f * 2.0f * kPi * u + ph0;
        // Classic interlocking 3-strand figure-8 cross-section (sin x sin(2x)).
        const float ox = std::sin(cycles) * amp_x + std::cos(sub_a) * sub_r * taper;
        const float oz = std::sin(2.0f * cycles) * amp_z + std::sin(sub_a) * sub_r * taper;
        // Taper braided lobe tightly into cinched waist at `u = 0.86` before tassel releases below the tie!
        const float tie_cinch = 1.0f - 0.72f * smoothstep01(0.78f, 0.86f, u) * (1.0f - smoothstep01(0.86f, 0.94f, u));
        V3 q = c + V3{ox * tie_cinch, 0.0f, oz * tie_cinch};
        if (is_wisp && u < 0.86f) {
          q.x += std::sin(u * 15.0f + sub_a) * 0.0028f * h_scale;
          q.z += std::cos(u * 11.0f + sub_a) * 0.0020f * h_scale;
        }
        out.spine.push_back(q);
      }
      out.mat_root = br_start;
      out.seed = seed;
      out.radius = (is_wisp ? 0.0009f : 0.00145f) * shaft_scale * h_scale;
      out.width_aspect = is_wisp ? 1.05f : 1.28f;
      out.j_a = 2u;
      out.j_b = 3u;
      out.j_wa = 0.65f;
      out.ao0 = 0.38f;
      out.ao1 = 0.90f;
      out.jitter = rand_signed(seed + 5u) * 0.11f;
    }, 4u);
    emit_strand_batch(*this, scalp_mesh, braid_out, true);
    // Dedicated feathered copper tassel below elastic tie (`u = 0.86..1.02`, length ~ 100 mm, flaring 22 -> 42 mm).
    {
      constexpr int kTasselStrands = 36;
      constexpr int kTasselSteps = 14;
      const V3 c_tie = braid_center(0.86f);
      std::vector<StrandOut> tassel_out(static_cast<size_t>(kTasselStrands));
      bs::parallel_for(0u, static_cast<size_t>(kTasselStrands), [&](size_t ti) {
        const uint32_t tseed = 0x7A5Cu + static_cast<uint32_t>(ti * 2654435761u);
        const float ta = rand01(tseed + 1u) * 2.0f * kPi;
        const float tr0 = (0.0015f + 0.0062f * std::sqrt(rand01(tseed + 2u))) * h_scale;
        const float tlen = (0.088f + 0.026f * rand01(tseed + 3u)) * h_scale;
        const float flare = (0.0085f + 0.0085f * rand01(tseed + 4u)) * h_scale;
        const float tph = rand01(tseed + 5u) * 2.0f * kPi;
        const float tw = 0.0030f + 0.0024f * rand01(tseed + 6u);
        StrandOut& out = tassel_out[ti];
        out.spine.reserve(kTasselSteps + 1);
        const float ca = std::cos(ta);
        const float sa = std::sin(ta);
        for (int k = 0; k <= kTasselSteps; ++k) {
          const float s = static_cast<float>(k) / static_cast<float>(kTasselSteps);
          const float radial = tr0 * (1.0f - 0.18f * s) + flare * std::pow(s, 1.35f);
          const float wave_x = std::sin(s * 2.4f * kPi + tph) * tw * s * h_scale;
          const float wave_z = std::cos(s * 2.0f * kPi + tph) * (tw * 0.75f) * s * h_scale;
          V3 q = c_tie + V3{
              ca * radial + wave_x - 0.004f * s * h_scale,
              -tlen * s,
              sa * radial + wave_z,
          };
          out.spine.push_back(q);
        }
        out.mat_root = c_tie;
        out.seed = tseed;
        out.radius = (0.00085f + 0.00035f * rand01(tseed + 7u)) * shaft_scale * h_scale;
        out.width_aspect = 1.15f;
        out.j_a = 2u;
        out.j_b = 3u;
        out.j_wa = 0.80f;
        out.ao0 = 0.54f;
        out.ao1 = 0.95f;
        out.jitter = rand_signed(tseed + 8u) * 0.12f;
      }, 4u);
      emit_strand_batch(*this, scalp_mesh, tassel_out, true);
    }
    // Double-wrapped matte-black elastic hair-tie cinched perpendicular to the braid spine at `u = 0.86` (h ~ 1.328 m).
    {
      const V3 bc = braid_center(0.86f);
      const V3 tang = norm3(braid_center(0.88f) - braid_center(0.84f));
      V3 e1 = norm3(cross3(tang, V3{1.0f, 0.0f, 0.0f}));
      V3 e2 = norm3(cross3(tang, e1));
      for (int wrap = 0; wrap < 2; ++wrap) {
        const float y_off = (wrap == 0 ? -0.0024f : 0.0024f) * h_scale;
        const float rx = (wrap == 0 ? 0.0140f : 0.0152f) * h_scale;
        const float rz = (wrap == 0 ? 0.0118f : 0.0128f) * h_scale;
        std::vector<V3> band;
        band.reserve(25);
        for (int bi = 0; bi <= 24; ++bi) {
          const float a = 2.0f * kPi * static_cast<float>(bi) / 24.0f;
          band.push_back(bc + tang * y_off + e1 * (std::cos(a) * rx) + e2 * (std::sin(a) * rz));
        }
        emit_tapered_strand_tube(
            scalp_mesh, band, 0.0040f * h_scale, 1.30f,
            static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 2u, 2u, 1.0f, 0.10f, 0.10f, 0.0f);
      }
    }
  }
}

void HairBuildState::build_scalp_temple_wisps(ProceduralBoneMesh& scalp_mesh,
                                              const ScalpStyleConfig& cfg) {
  // Phase K26 Sunlit Cohesive 2B Espresso Wave Cascades + Face-Framing Tendrils (`KiraWavyEspresso`):
  if (!opt.preserve_morph_topology && style == HairStylePreset::KiraWavyEspresso) {
    for (int kside = 0; kside < 2; ++kside) {
      const float ks = (kside == 0) ? -1.0f : 1.0f;
      std::vector<uint32_t> front_v;
      front_v.reserve(160u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u &&
            std::fabs(atlas->pos_female[i * 3u]) > 0.0768f &&
            atlas->pos_female[i * 3u + 1u] <= 1.630f) continue;
        const V3& p = f_pos[i];
        const float sx_p = p.x * ks;
        const float dx_kh = (p.x - cfg.part_x * h_scale) / (0.064f * h_scale);
        const float k_hl_y = head_c.y + (0.048f + 0.0365f * std::pow(clamp01(1.0f - dx_kh * dx_kh), 1.35f)) * h_scale;
        const bool clear_forehead = (p.z < head_c.z + 0.022f * h_scale) || (p.y >= k_hl_y);
        if (clear_forehead && sx_p > ((kside == 0) ? 0.058f : 0.060f) * h_scale && sx_p < 0.095f * h_scale &&
            p.y > head_c.y + 0.010f * h_scale && p.y < head_c.y + 0.098f * h_scale &&
            p.z > head_c.z - 0.024f * h_scale && atlas->follicles[i * 4u] >= 22u) {
          front_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (!front_v.empty()) {
        const size_t n_fl = static_cast<size_t>(std::max(72.0f, ((kside == 0) ? 176.0f : 128.0f) * dens_sc));
        std::vector<StrandOut> fl_out(n_fl);
        bs::parallel_for(0u, n_fl, [&](size_t fi) {
          const uint32_t fseed = (kside == 0 ? 0x419Au : 0x52C3u) + static_cast<uint32_t>(fi * 2246822519u);
          const uint32_t vi = front_v[(fi * 374761393u) % front_v.size()];
          const V3 j_t = norm3(cross3(f_nrm[vi], V3{0.0f, 1.0f, 0.0f}));
          const V3 j_b = norm3(cross3(f_nrm[vi], j_t));
          const V3 r0 = f_pos[vi] + j_t * (rand_signed(fseed + 11u) * 0.0036f * h_scale) +
                        j_b * (rand_signed(fseed + 12u) * 0.0036f * h_scale) - f_nrm[vi] * (0.00018f * h_scale);
          const uint32_t grp = static_cast<uint32_t>(fi % 14u);
          const float flen = ((kside == 0 ? 0.45f : 0.41f) + 0.14f * rand01(fseed + 1u)) * h_scale;
          const float w_ph = static_cast<float>(grp) * 1.38f + rand_signed(fseed + 2u) * 0.36f;
          const float cheek_sweep = ((kside == 0 ? 0.017f : 0.008f) + (kside == 0 ? 0.018f : 0.010f) * rand01(fseed + 3u)) * h_scale;
          const float chest_fwd = ((fi % 4u != 0u) ? 0.050f : 0.016f) * h_scale;
          std::vector<V3> fl_sp;
          constexpr int kFS = 18;
          fl_sp.reserve(kFS + 1);
          for (int k = 0; k <= kFS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kFS);
            const float arch_up = ((kside == 0) ? 0.019f : 0.005f) * std::sin(std::min(1.0f, u * 2.3f) * kPi) * h_scale;
            const float wave_fr_x = (kside == 0) ? 4.4f : 3.8f;
            const float wave_amp_x = (kside == 0) ? 0.0185f : 0.0125f;
            const float w_env = smoothstep01(0.08f, 0.56f, u) * (0.82f + 0.26f * std::sin(u * kPi));
            const float wave_x = std::sin(u * wave_fr_x * kPi + w_ph) * wave_amp_x * w_env * h_scale;
            const float wave_z = std::cos(u * (wave_fr_x - 0.6f) * kPi + w_ph) * 0.0125f * w_env * h_scale;
            const float shld_drape = smoothstep01(0.34f, 0.88f, u);
            const float cheek_arc = std::sin(std::min(1.0f, u * 1.60f) * kPi) * (kside == 0 ? 0.017f : 0.006f) * h_scale;
            V3 q{
                r0.x + ks * (0.011f + cheek_sweep) * std::pow(u, 0.72f) +
                    ks * (cheek_arc + 0.024f * shld_drape * h_scale) + wave_x,
                r0.y + arch_up - flen * std::pow(u, 1.03f),
                r0.z + 0.011f * std::sin(std::min(1.0f, u * 1.8f) * kPi) * h_scale - 0.020f * u * h_scale +
                    chest_fwd * shld_drape + wave_z,
            };
            if (q.y > head_c.y - 0.135f * h_scale) {
              q = collider.push_outside(q, (0.0045f + 0.0075f * std::sin(u * kPi)) * h_scale);
            }
            fl_sp.push_back(q);
          }
          if (fl_sp.size() >= 4u) {
            auto sm = fl_sp;
            for (size_t k = 1u; k + 1u < fl_sp.size(); ++k) {
              sm[k] = fl_sp[k - 1u] * 0.25f + fl_sp[k] * 0.50f + fl_sp[k + 1u] * 0.25f;
            }
            fl_sp.swap(sm);
          }
          StrandOut& out = fl_out[fi];
          out.mat_root = r0;
          out.seed = fseed;
          out.emit_tube = false;
          out.fibers.resize(4u);
          for (int fb = 0; fb < 4; ++fb) {
            const uint32_t bs = fseed ^ static_cast<uint32_t>((fb + 1) * 2654435761u);
            const float ba = static_cast<float>(fb) * (0.5f * kPi) + rand01(bs + 1u) * 0.9f;
            const float boff = (0.0015f + 0.0028f * rand01(bs + 2u)) * h_scale;
            const float br = (0.000112f + 0.000052f * rand01(bs + 3u)) * shaft_scale * h_scale;
            NativeFiberOut& fib = out.fibers[static_cast<size_t>(fb)];
            fib.spine.resize(fl_sp.size());
            for (size_t k = 0u; k < fl_sp.size(); ++k) {
              const float uk = static_cast<float>(k) / static_cast<float>(fl_sp.size() - 1u);
              const float env_f = 0.25f + 0.95f * std::sin(uk * kPi * 0.85f);
              fib.spine[k] = fl_sp[k] + V3{std::cos(ba) * boff * env_f, 0.0f, std::sin(ba) * boff * env_f * 0.72f};
            }
            fib.radius = br;
            fib.j_a = 4u;
            fib.j_b = 2u;
            fib.j_wa = 0.52f;
            fib.ao0 = 0.42f;
            fib.ao1 = 0.88f;
            fib.jitter = rand_signed(bs + 5u) * 0.14f;
          }
        }, 8u);
        emit_strand_batch(*this, scalp_mesh, fl_out, true);
        std::vector<V3> fl_sp;

        // Phase K26 Soft Face-Framing Espresso Tendrils (6 graceful wispy tendrils/side hugging cheekbone/jawline)
        constexpr int kKiraTendrils = 6;
        for (int ti = 0; ti < kKiraTendrils; ++ti) {
          const uint32_t tseed = 0x6B29u + static_cast<uint32_t>((kside * 32 + ti) * 2246822519u);
          const uint32_t vi = front_v[(static_cast<size_t>(ti) * 2654435761u + 3u) % front_v.size()];
          const V3 rn = f_nrm[vi];
          const V3 r0 = f_pos[vi] - rn * (0.00015f * h_scale);
          const float tlen = ((kside == 0 ? 0.19f : 0.15f) + 0.07f * rand01(tseed + 1u)) * h_scale;
          const float tph = rand01(tseed + 2u) * 2.0f * kPi;
          const float keep_in = (0.006f + 0.004f * rand01(tseed + 3u)) * h_scale;
          const float out_curl = (0.009f + 0.007f * rand01(tseed + 4u)) * h_scale;
          fl_sp.clear();
          constexpr int kTS = 16;
          for (int k = 0; k <= kTS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kTS);
            // Keep Kira face-framing tendrils outside cheekbone contour (eliminates stray vertical strand across right cheek!)
            const float jaw_tuck = keep_in * std::sin(std::min(1.0f, u * 1.55f) * kPi);
            const float s_wave = out_curl * std::sin(u * 1.9f * kPi + tph) * smoothstep01(0.12f, 0.72f, u) * h_scale;
            const float fwd_drift = (0.005f + 0.005f * std::sin(u * kPi)) * smoothstep01(0.24f, 0.88f, u) * h_scale;
            V3 q{
                r0.x + ks * (0.008f * u + jaw_tuck + s_wave),
                r0.y - tlen * std::pow(u, 1.06f),
                r0.z + fwd_drift - 0.010f * u * h_scale,
            };
            if (q.y > head_c.y - 0.125f * h_scale && q.z > head_c.z + 0.005f * h_scale && std::fabs(q.x) < 0.069f * h_scale) {
              q.x = ks * 0.069f * h_scale;
            }
            if (u > 0.05f && u < 0.88f) {
              const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.090f * h_scale, q.y);
              if (cw > 1e-3f) {
                const V3 qp = collider.push_outside(q, (0.0020f + 0.0024f * u) * h_scale);
                q = q + (qp - q) * cw;
              }
            }
            fl_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 3 && fl_sp.size() >= 4u; ++sm_i) {
            auto sm = fl_sp;
            for (size_t k = 1u; k + 1u < fl_sp.size(); ++k) {
              sm[k] = fl_sp[k - 1u] * 0.25f + fl_sp[k] * 0.50f + fl_sp[k + 1u] * 0.25f;
            }
            fl_sp.swap(sm);
          }
          const uint8_t t_mat = pick_strand_mat(tseed, r0, false);
          for (int tf = 0; tf < 3; ++tf) {
            const uint32_t ts = tseed ^ static_cast<uint32_t>((tf + 1) * 3266489917u);
            std::vector<V3> tsp = fl_sp;
            const float dx_j = rand_signed(ts + 1u) * 0.0018f * h_scale;
            const float dz_j = rand_signed(ts + 2u) * 0.0014f * h_scale;
            for (size_t k = 1u; k < tsp.size(); ++k) {
              const float uk = static_cast<float>(k) / static_cast<float>(tsp.size() - 1u);
              tsp[k].x += dx_j * uk;
              tsp[k].z += dz_j * uk;
            }
            emit_native_hair_curve(
                scalp_mesh, tsp, (0.000044f + 0.000020f * rand01(ts + 3u)) * shaft_scale * h_scale,
                t_mat, 4u, 3u, 0.85f, 0.44f, 0.86f, rand_signed(ts + 4u) * 0.14f);
          }
          ++res.scalp_strands;
        }
      }
    }
  }
  // 1C (Stage 4.21 + Phase F1): Soft delicate face-framing temple wisps strictly anchored to LIVE temple skin vertices!
  // (Never spawn wisps at floating heuristic `ear_x_root` / `0.094 m` air offsets -> ZERO levitating hair off temples!)
  if (!opt.preserve_morph_topology && cfg.gather != GatherKind::None) {
    std::vector<V3> wisp_sp;
    const bool tidy_ponytail = (cfg.gather == GatherKind::HighPonytail);
    const bool young_hannah = is_hannah_young_ponytail(*this, cfg);
    for (int side = 0; side < 2; ++side) {
      const float s = (side == 0) ? 1.0f : -1.0f;
      std::vector<uint32_t> side_temp_v;
      side_temp_v.reserve(128u);
      const bool is_sabine_braid = (cfg.gather == GatherKind::SideBraid);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u &&
            std::fabs(atlas->pos_female[i * 3u]) > 0.0768f &&
            atlas->pos_female[i * 3u + 1u] <= 1.630f) continue;
        const V3& p = f_pos[i];
        const float y_lo_t = is_sabine_braid ? (ear_min_y + 0.012f * h_scale) : (ear_max_y + 0.003f * h_scale);
        const float y_hi_t = ear_max_y + (is_sabine_braid ? 0.052f : 0.036f) * h_scale;
        const float z_lo_t = ear_z_ant - (is_sabine_braid ? 0.008f : 0.002f) * h_scale;
        const float z_hi_t = ear_z_ant + (is_sabine_braid ? 0.046f : 0.030f) * h_scale;
        const uint8_t f_min_t = is_sabine_braid ? 4u : 28u;
        if (p.x * s > (is_sabine_braid ? 0.042f : 0.048f) * h_scale &&
            p.y >= y_lo_t && p.y <= y_hi_t && p.z >= z_lo_t && p.z <= z_hi_t &&
            atlas->follicles[i * 4u] >= f_min_t) {
          side_temp_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (side_temp_v.empty()) continue;
      const int kWispsPerSide = tidy_ponytail ? 32 : (is_sabine_braid ? 84 : 24);
      {
        std::vector<StrandOut> wisp_out(static_cast<size_t>(kWispsPerSide));
        bs::parallel_for(0u, static_cast<size_t>(kWispsPerSide), [&](size_t wi) {
          const uint32_t wseed = 0xFA5Eu + static_cast<uint32_t>((side * 64 + static_cast<int>(wi)) * 668265263u);
          const uint32_t vi = side_temp_v[(wi * 2654435761u) % side_temp_v.size()];
          const V3 rn = f_nrm[vi];
          const V3 root_w = f_pos[vi] - rn * (0.00018f * h_scale);
          const float wlen = (tidy_ponytail ? (0.016f + 0.014f * rand01(wseed + 3u))
                                            : (is_sabine_braid ? (0.034f + 0.038f * rand01(wseed + 3u))
                                                               : (0.032f + 0.042f * rand01(wseed + 3u)))) * h_scale;
          const float wph = rand01(wseed + 4u) * 2.0f * kPi;
          // Pre-auricular ear-tuck wisps: Hannah sweeps cleanly back; Sabine drapes soft ginger wisps smoothly along temple/jaw!
          const V3 raw_dir = tidy_ponytail ? norm3(V3{-s * 0.10f, 0.08f + 0.22f * rand01(wseed + 7u), -0.96f})
                                           : (is_sabine_braid
                                                  ? norm3(V3{-s * 0.14f, -0.88f, -0.28f + 0.24f * rand_signed(wseed + 7u)})
                                                  : norm3(V3{s * 0.08f, -0.92f, -0.25f}));
          const V3 tang = norm3(raw_dir - rn * dot3(raw_dir, rn));
          const V3 lat = norm3(cross3(tang, rn));
          StrandOut& out = wisp_out[wi];
          constexpr int kWS = 10;
          out.spine.reserve(kWS + 1);
          for (int k = 0; k <= kWS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kWS);
            const float bow_amp = (tidy_ponytail ? 0.0012f : (is_sabine_braid ? 0.0018f : 0.0018f)) * u * h_scale;
            const float lift_amp = (tidy_ponytail ? 0.0008f : (is_sabine_braid ? 0.0010f : 0.0012f)) * std::sin(u * kPi) * h_scale;
            V3 q = root_w + tang * (wlen * u) + lat * (std::sin(u * 1.6f * kPi + wph) * bow_amp) + rn * lift_amp;
            q = deflect_around_auricles(q);
            if (is_sabine_braid) {
              const float max_wx = std::min(f_pos[vi].x * s + 0.0038f * h_scale, ear_x_root + 0.0045f * h_scale);
              if (q.x * s > max_wx) q.x = s * max_wx;
            }
            const float clr_k = tidy_ponytail ? (0.00040f + 0.00055f * u)
                                              : (is_sabine_braid ? (0.00065f + 0.00110f * u) : (0.0008f + 0.0012f * u));
            q = collider.push_outside(q, clr_k * h_scale);
            out.spine.push_back(q);
          }
          for (int sm_i = 0; sm_i < 3 && out.spine.size() >= 4u; ++sm_i) {
            auto sm = out.spine;
            for (size_t k = 1u; k + 1u < out.spine.size(); ++k) {
              sm[k] = deflect_around_auricles(out.spine[k - 1u] * 0.25f + out.spine[k] * 0.50f + out.spine[k + 1u] * 0.25f);
            }
            out.spine.swap(sm);
          }
          out.mat_root = root_w;
          out.seed = wseed;
          out.radius = (young_hannah ? (0.000028f + 0.000016f * rand01(wseed + 6u))
                                     : (tidy_ponytail ? (0.00010f + 0.00005f * rand01(wseed + 6u))
                                                      : (is_sabine_braid ? (0.00022f + 0.00014f * rand01(wseed + 6u))
                                                                         : (0.00022f + 0.00010f * rand01(wseed + 6u))))) * shaft_scale * h_scale;
          out.width_aspect = 1.10f;
          out.j_a = 4u;
          out.j_b = 4u;
          out.j_wa = 1.0f;
          out.ao0 = young_hannah ? 0.54f : (tidy_ponytail ? 0.56f : (is_sabine_braid ? 0.58f : 0.40f));
          out.ao1 = young_hannah ? 0.76f : 0.94f;
          out.jitter = rand_signed(wseed + 5u) * 0.09f;
          if (is_sabine_braid && out.spine.size() >= 4u) {
            out.fibers.resize(2u);
            for (int sf = 0; sf < 2; ++sf) {
              const uint32_t sfs = wseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
              NativeFiberOut& fib = out.fibers[static_cast<size_t>(sf)];
              fib.spine = out.spine;
              const float jz = rand_signed(sfs + 1u) * 0.0014f * h_scale;
              const float jy = rand_signed(sfs + 2u) * 0.0010f * h_scale;
              for (size_t k = 1u; k < fib.spine.size(); ++k) {
                const float uk = static_cast<float>(k) / static_cast<float>(fib.spine.size() - 1u);
                fib.spine[k].z += jz * uk;
                fib.spine[k].y += jy * uk;
              }
              fib.radius = (0.000044f + 0.000022f * rand01(sfs + 3u)) * shaft_scale * h_scale;
              fib.j_a = 4u;
              fib.j_b = 4u;
              fib.j_wa = 1.0f;
              fib.ao0 = 0.54f;
              fib.ao1 = 0.92f;
              fib.jitter = rand_signed(sfs + 4u) * 0.12f;
            }
          }
        }, 4u);
        emit_strand_batch(*this, scalp_mesh, wisp_out, true);
      }

      // Phase H8 Loose Romantic Ear-Framing & Post-Auricular Stray Blonde Tendrils (`HighPonytail`, 1:1 to REF!):
      // Anchored strictly to live temple/post-auricular scalp skin, curving organically past the outer helix & earlobe
      // and trailing softly beside the neck in sunlit champagne-blonde arcs (`AO 0.68..0.98`, ZERO floating air roots!).
      if (tidy_ponytail && !young_hannah) {
        std::vector<uint32_t> ear_tail_v;
        ear_tail_v.reserve(96u);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
          const V3& p = f_pos[i];
          if (p.x * s > 0.044f * h_scale &&
              p.y >= ear_min_y + 0.006f * h_scale && p.y <= ear_min_y + 0.032f * h_scale &&
              p.z >= ear_z_post - 0.026f * h_scale && p.z <= ear_z_post - 0.006f * h_scale &&
              atlas->follicles[i * 4u] >= 48u) {
            ear_tail_v.push_back(static_cast<uint32_t>(i));
          }
        }
        const auto& src_v = ear_tail_v.empty() ? side_temp_v : ear_tail_v;
        // Graceful post-auricular golden tendrils matching 2K front & side refs (soft 4.4-6.4 cm C-curve past lower lobe).
        const int kLooseTendrils = 4;
        for (int ti = 0; ti < kLooseTendrils; ++ti) {
          const uint32_t tseed = 0xE8A1u + static_cast<uint32_t>((side * 64 + ti) * 2246822519u);
          const uint32_t vi = src_v[(static_cast<size_t>(ti) * 374761393u) % src_v.size()];
          const V3 rn = f_nrm[vi];
          const V3 root_t = f_pos[vi] - rn * (0.00015f * h_scale);
          const bool is_right_arc = (s > 0.0f);
          const float tlen = (0.044f + 0.020f * rand01(tseed + 1u)) * h_scale;
          const float out_bow = (0.0036f + 0.0020f * rand01(tseed + 2u)) * h_scale;
          const float back_drift = (0.007f + 0.005f * rand01(tseed + 3u)) * h_scale;
          const float ph_w = rand01(tseed + 4u) * 2.0f * kPi;
          wisp_sp.clear();
          constexpr int kTS = 14;
          for (int k = 0; k <= kTS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kTS);
            const float arc_curve = is_right_arc
                                        ? (out_bow * std::sin(u * kPi * 0.90f) - 0.0095f * u * u * h_scale)
                                        : (out_bow * std::sin(std::min(1.0f, u * 1.08f) * kPi * 0.86f) - 0.0075f * u * u * h_scale);
            const float arc_x = s * (arc_curve + 0.0022f * std::sin(u * 1.8f * kPi + ph_w) * u * h_scale);
            const float arc_y = -tlen * std::pow(u, 1.06f);
            const float arc_z = -back_drift * std::pow(u, 0.85f) + 0.0028f * std::cos(u * 1.6f * kPi + ph_w) * u * h_scale;
            V3 q = root_t + V3{arc_x, arc_y, arc_z};
            if (u > 0.06f && u < 0.72f) q = deflect_around_auricles(q);
            const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
            if (cw > 1e-3f) {
              const V3 qp = collider.push_outside(q, (0.0008f + 0.0018f * u) * h_scale);
              q = q + (qp - q) * cw;
            }
            wisp_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 3 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = deflect_around_auricles(wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f);
            }
            wisp_sp.swap(sm);
          }
          const uint8_t t_mat = pick_strand_mat(tseed, root_t, false);
          emit_tapered_strand_tube(
              scalp_mesh, wisp_sp, (0.000046f + 0.000018f * rand01(tseed + 5u)) * shaft_scale * h_scale,
              1.04f, t_mat, 4u, 3u, 0.85f, 0.48f, 0.76f, rand_signed(tseed + 6u) * 0.09f, false);
          for (int sf = 0; sf < 4; ++sf) {
            const uint32_t ss = tseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
            std::vector<V3> s_sp = wisp_sp;
            const float sx_j = rand_signed(ss + 1u) * 0.00095f * h_scale;
            const float sz_j = rand_signed(ss + 2u) * 0.00080f * h_scale;
            for (size_t k = 1u; k < s_sp.size(); ++k) {
              const float uk = static_cast<float>(k) / static_cast<float>(s_sp.size() - 1u);
              const float taper_spread = uk * (1.0f - 0.55f * smoothstep01(0.65f, 1.0f, uk));
              s_sp[k].x += sx_j * taper_spread;
              s_sp[k].z += sz_j * taper_spread;
              s_sp[k] = deflect_around_auricles(s_sp[k]);
            }
            emit_native_hair_curve(
                scalp_mesh, s_sp, (0.000026f + 0.000014f * rand01(ss + 3u)) * shaft_scale * h_scale,
                t_mat, 4u, 3u, 0.85f, 0.48f, 0.76f, rand_signed(ss + 4u) * 0.09f);
          }
          ++res.scalp_strands;
        }
        // Phase H16 8K Ear_R_Pinna Micro-Signature (`hannah_8k_4zone_micro_inspect.png`):
        // Delicate silky golden pre-auricular wisp (5 guides x 4 fine 42 um native fibers) drifting diagonally
        // across the viewer-right (`s > 0`) ear pinna & trailing softly past the lower outer helix rim!
        if (s > 0.0f && !side_temp_v.empty() && !tidy_ponytail) {
          for (int ew = 0; ew < 5; ++ew) {
            const uint32_t eseed = 0xEA91u + static_cast<uint32_t>(ew * 2654435761u);
            const uint32_t vi = side_temp_v[(static_cast<size_t>(ew) * 374761393u + 7u) % side_temp_v.size()];
            const V3 rn = f_nrm[vi];
            const V3 r0 = f_pos[vi] - rn * (0.00012f * h_scale);
            wisp_sp.clear();
            constexpr int kES = 8;
            const float drop_y = (0.026f + 0.012f * rand01(eseed + 1u)) * h_scale;
            const float sweep_z = (0.024f + 0.010f * rand01(eseed + 2u)) * h_scale;
            const float out_x = (0.0125f + 0.0040f * rand01(eseed + 3u)) * h_scale;
            for (int k = 0; k <= kES; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kES);
              V3 q = r0 + V3{out_x * std::sin(std::min(1.0f, u * 1.15f) * kPi * 0.65f),
                             -drop_y * std::pow(u, 1.12f),
                             -sweep_z * std::pow(u, 0.90f)};
              q = collider.push_outside(q, (0.0010f + 0.0022f * u) * h_scale);
              wisp_sp.push_back(q);
            }
            const uint8_t e_mat = pick_strand_mat(eseed, r0, false);
            for (int sf = 0; sf < 4; ++sf) {
              const uint32_t sfs = eseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
              std::vector<V3> esp = wisp_sp;
              const float dy_j = rand_signed(sfs + 1u) * 0.0018f * h_scale;
              const float dx_j = rand_signed(sfs + 2u) * 0.0011f * h_scale;
              for (size_t k = 1u; k < esp.size(); ++k) {
                const float uk = static_cast<float>(k) / static_cast<float>(esp.size() - 1u);
                esp[k].x += dx_j * uk;
                esp[k].y += dy_j * uk;
              }
              emit_native_hair_curve(
                  scalp_mesh, esp, (0.000038f + 0.000018f * rand01(sfs + 3u)) * shaft_scale * h_scale,
                  e_mat, 4u, 3u, 0.85f, 0.72f, 0.98f, rand_signed(sfs + 4u) * 0.14f);
            }
            ++res.scalp_strands;
          }
        }
      }

      if (tidy_ponytail) {
        // Phase H8 Feathery Translucent Champagne-Blonde Temple & Pre-Auricular Sideburn Veil (`hannah_temples_8k_audit`):
        //   (1) ~150..240 silky native `PtHairSeg` temple-recess & sideburn baby-hairs softening the lateral temple border!
        std::vector<uint32_t> temple_veil_v;
        temple_veil_v.reserve(160u);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->facs_weights[i * 8u + 7u] > 16u &&
            std::fabs(atlas->pos_female[i * 3u]) > 0.0768f &&
            atlas->pos_female[i * 3u + 1u] <= 1.630f) continue;
          const V3& p = f_pos[i];
          if (p.x * s >= 0.038f * h_scale &&
              p.y >= (young_hannah ? (ear_max_y - 0.016f * h_scale) : (ear_max_y + 0.002f * h_scale)) &&
              p.y <= head_c.y + 0.092f * h_scale &&
              p.z >= ear_z_ant - 0.018f * h_scale &&
              p.z <= (young_hannah ? (hannah_temple_front_z(*this, p.y) + 0.006f * h_scale) : (head_c.z + 0.068f * h_scale)) &&
              (young_hannah || (atlas->follicles[i * 4u] >= 18u && atlas->follicles[i * 4u] <= 215u))) {
            temple_veil_v.push_back(static_cast<uint32_t>(i));
          }
        }
        const auto& tv_src = temple_veil_v.empty() ? side_temp_v : temple_veil_v;
        const int n_tv = static_cast<int>(std::max(40.0f, (young_hannah ? 150.0f : 240.0f) * dens_sc));
        {
          std::vector<StrandOut> tv_out(static_cast<size_t>(n_tv));
          bs::parallel_for(0u, static_cast<size_t>(n_tv), [&](size_t vi_k) {
            const uint32_t vseed = 0x7E41u + static_cast<uint32_t>((side * 512 + static_cast<int>(vi_k)) * 2654435761u);
            const uint32_t vi = tv_src[(vi_k * 747796405u) % tv_src.size()];
            const V3 rn = f_nrm[vi];
            const V3 j_u = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
            const V3 j_v = norm3(cross3(rn, j_u));
            V3 r_tv = f_pos[vi] + j_u * (rand_signed(vseed + 1u) * 0.0042f * h_scale) +
                      j_v * (rand_signed(vseed + 2u) * 0.0042f * h_scale);
            r_tv = collider.push_outside(r_tv, 0.00012f * h_scale);
            const bool is_sideburn = (r_tv.y < ear_max_y + 0.016f * h_scale);
            const float vlen = (is_sideburn ? (0.010f + 0.008f * rand01(vseed + 3u))
                                            : (0.018f + 0.022f * rand01(vseed + 3u))) * h_scale;
            // Phase H69/v244 Sleek Pre-Auricular Sweep BACK & gently UP over upper helix (kills pale vertical ear clump!)
            const V3 raw_tv = is_sideburn
                                  ? norm3(V3{-s * 0.06f, 0.14f + 0.16f * rand01(vseed + 4u), -0.96f})
                                  : norm3(V3{s * (0.24f + 0.18f * rand01(vseed + 4u)), 0.34f + 0.22f * rand01(vseed + 5u), -0.88f});
            const float vph = rand01(vseed + 6u) * 2.0f * kPi;
            StrandOut& out = tv_out[vi_k];
            out.mat_root = r_tv;
            out.seed = vseed;
            out.emit_tube = false;
            out.fibers.resize(1u);
            NativeFiberOut& fib = out.fibers[0];
            constexpr int kTV = 5;
            fib.spine.reserve(kTV + 1);
            fib.spine.push_back(r_tv);
            V3 cur = r_tv;
            for (int k = 1; k <= kTV; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kTV);
              const V3 sn = norm3(cur - collider.center);
              const V3 tang = norm3(raw_tv - sn * dot3(raw_tv, sn));
              const V3 b_lat = norm3(cross3(tang, sn));
              V3 q = cur + tang * (vlen / static_cast<float>(kTV)) +
                     b_lat * (std::sin(u * 1.5f * kPi + vph) * 0.00055f * h_scale);
              q = deflect_around_auricles(q);
              const V3 qd = q - collider.center;
              const float qr = len3(qd);
              if (qr > 1e-4f) {
                q = collider.center + qd * ((collider.query_radius(qd * (1.0f / qr)) +
                                             (0.00020f + 0.00055f * std::sin(u * kPi)) * h_scale) / qr);
              }
              fib.spine.push_back(q);
              cur = q;
            }
            for (int sm_i = 0; sm_i < 2 && fib.spine.size() >= 4u; ++sm_i) {
              auto sm = fib.spine;
              for (size_t k = 1u; k + 1u < fib.spine.size(); ++k) {
                sm[k] = deflect_around_auricles(fib.spine[k - 1u] * 0.25f + fib.spine[k] * 0.50f + fib.spine[k + 1u] * 0.25f);
              }
              fib.spine.swap(sm);
            }
            fib.radius = (0.000024f + 0.000014f * rand01(vseed + 7u)) * shaft_scale * h_scale;
            fib.j_a = 4u;
            fib.j_b = 4u;
            fib.j_wa = 1.0f;
            fib.ao0 = young_hannah ? 0.52f : 0.43f;
            fib.ao1 = young_hannah ? 0.74f : 0.72f;
            fib.jitter = rand_signed(vseed + 8u) * 0.10f;
          }, 8u);
          emit_strand_batch(*this, scalp_mesh, tv_out, false);
        }

        // Phase H53 Smooth Supra-Auricular Temple Flyaways (for young_hannah handled in `hannah_hairline_wisps.h`!)
        if (!young_hannah) {
          constexpr int kTempleFly = 18;
          for (int fi = 0; fi < kTempleFly; ++fi) {
            const uint32_t fseed = 0x7F11u + static_cast<uint32_t>((side * 64 + fi) * 3266489917u);
            const uint32_t vi = tv_src[(static_cast<size_t>(fi) * 2246822519u) % tv_src.size()];
            if (f_pos[vi].y < ear_max_y + 0.010f * h_scale) continue;
            const V3 rn = f_nrm[vi];
            const V3 root_f = collider.push_outside(f_pos[vi] - rn * (0.00012f * h_scale), 0.00015f * h_scale);
            const float flen = (0.030f + 0.036f * rand01(fseed + 1u)) * h_scale;
            const float out_lift = (0.0025f + 0.0040f * rand01(fseed + 2u)) * h_scale;
            const float fph = rand01(fseed + 3u) * 2.0f * kPi;
            const float y_tilt = (0.08f + 0.42f * rand01(fseed + 4u)) * flen;
            wisp_sp.clear();
            constexpr int kFS = 12;
            for (int k = 0; k <= kFS; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kFS);
              const float bow = out_lift * std::sin(std::min(1.0f, u * 1.10f) * kPi * 0.90f);
              V3 q = root_f + V3{
                  s * (bow + 0.0014f * std::sin(u * 2.0f * kPi + fph) * u * h_scale),
                  y_tilt * u - 0.004f * u * u * h_scale,
                  -flen * 0.86f * u,
              };
              q = collider.push_outside(q, (0.0006f + 0.0012f * u) * h_scale);
              wisp_sp.push_back(q);
            }
            for (int sm_i = 0; sm_i < 3 && wisp_sp.size() >= 4u; ++sm_i) {
              auto sm = wisp_sp;
              for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
                sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
              }
              wisp_sp.swap(sm);
            }
            const uint8_t f_mat = pick_strand_mat(fseed, root_f, false);
            emit_native_hair_curve(
                scalp_mesh, wisp_sp, (0.000028f + 0.000016f * rand01(fseed + 5u)) * shaft_scale * h_scale,
                f_mat, 4u, 4u, 1.0f, 0.54f, 0.84f, rand_signed(fseed + 6u) * 0.12f);
          }
        }

        // Phase H54 Delicate Anterior-Ear Cheek-Hugging Wisps (`v223` fix: 2 short gossamer wisps curving backward
        // along cheek/jawline -- 100% eliminates the 8 cm straight vertical wire in front of right ear!)
        if (!side_temp_v.empty() && !tidy_ponytail && cfg.gather != GatherKind::SideBraid) {
          constexpr int kLooseTendrils = 2;
          for (int lt = 0; lt < kLooseTendrils; ++lt) {
            const uint32_t lseed = 0x8A31u + static_cast<uint32_t>((side * 64 + lt) * 2654435761u);
            const float flt = static_cast<float>(lt) / static_cast<float>(kLooseTendrils);
            const V3 r0 = collider.push_outside(
                V3{s * (ear_x_root - (0.004f + 0.003f * flt) * h_scale),
                   ear_max_y - (0.004f + 0.004f * flt) * h_scale,
                   ear_z_ant + (0.016f + 0.005f * rand01(lseed + 6u)) * h_scale},
                0.0008f * h_scale);
            const float drop_l = (0.022f + 0.014f * rand01(lseed + 1u)) * h_scale;
            const float out_l  = (0.0020f + 0.0020f * rand01(lseed + 2u)) * h_scale;
            const float ph_l   = rand01(lseed + 3u) * 2.0f * kPi;
            wisp_sp.clear();
            constexpr int kLT = 12;
            for (int k = 0; k <= kLT; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kLT);
              const float sway = std::sin(u * 1.4f * kPi + ph_l) * 0.0022f * u * h_scale;
              V3 q = r0 + V3{
                  s * (out_l * std::sin(u * kPi * 0.85f) - 0.0035f * u * u * h_scale) + sway,
                  -drop_l * std::pow(u, 1.08f),
                  -0.0095f * std::pow(u, 0.92f) * h_scale,
              };
              const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
              if (cw > 1e-3f) {
                const V3 qp = collider.push_outside(q, (0.0014f + 0.0018f * u) * h_scale);
                q = q + (qp - q) * cw;
              }
              wisp_sp.push_back(q);
            }
            for (int sm_i = 0; sm_i < 3 && wisp_sp.size() >= 4u; ++sm_i) {
              auto sm = wisp_sp;
              for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
                sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
              }
              wisp_sp.swap(sm);
            }
            const uint8_t l_mat = pick_strand_mat(lseed, r0, false);
            for (int sf = 0; sf < 3; ++sf) {
              const uint32_t sfs = lseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
              std::vector<V3> lsp = wisp_sp;
              const float dx_j = rand_signed(sfs + 1u) * 0.0014f * h_scale;
              const float dz_j = rand_signed(sfs + 2u) * 0.0012f * h_scale;
              for (size_t k = 1u; k < lsp.size(); ++k) {
                const float uk = static_cast<float>(k) / static_cast<float>(lsp.size() - 1u);
                lsp[k].x += dx_j * uk;
                lsp[k].z += dz_j * uk;
              }
              emit_native_hair_curve(
                  scalp_mesh, lsp, (0.000036f + 0.000018f * rand01(sfs + 3u)) * shaft_scale * h_scale,
                  l_mat, 4u, 3u, 0.80f, 0.68f, 0.96f, rand_signed(sfs + 4u) * 0.14f);
            }
            ++res.scalp_strands;
          }
        }
      }
    }

    // Phase F2 Geodesic Skull-Hugging Crown Micro-Wisps & Forehead Baby Hairs (for young_hannah, modularized in
    // `emit_hannah_soft_oval_hairline_and_wisps` to produce a tall oval arch, crown loft & curving ear tendrils!).
    if (cfg.gather == GatherKind::HighPonytail) {
      if (young_hannah) {
        V3 hannah_tie = head_c;
        adjust_hannah_ponytail_tie_pt(*this, cfg, hannah_tie);
        emit_hannah_soft_oval_hairline_and_wisps(*this, scalp_mesh, hannah_tie);
      } else {
      std::vector<uint32_t> crown_halo_v;
      crown_halo_v.reserve(512u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u &&
            std::fabs(atlas->pos_female[i * 3u]) > 0.0768f &&
            atlas->pos_female[i * 3u + 1u] <= 1.630f) continue;
        if (atlas->follicles[i * 4u] >= 120u && f_pos[i].y > head_c.y + 0.025f * h_scale &&
            f_pos[i].z > head_c.z - 0.045f * h_scale) {
          crown_halo_v.push_back(static_cast<uint32_t>(i));
        }
      }
      const int n_halo = crown_halo_v.empty() ? 0 : static_cast<int>(std::max(36.0f, 160.0f * dens_sc));
      if (n_halo > 0) {
        std::vector<StrandOut> halo_out(static_cast<size_t>(n_halo));
        bs::parallel_for(0u, static_cast<size_t>(n_halo), [&](size_t hi) {
          const uint32_t hseed = 0x4A10u + static_cast<uint32_t>(hi * 2654435761u);
          const uint32_t vi = crown_halo_v[(hi * 374761393u) % crown_halo_v.size()];
          const V3 rn = f_nrm[vi];
          const V3 root_h = f_pos[vi] + rn * (0.00030f * h_scale);
          const float hlen = (0.022f + 0.028f * rand01(hseed + 3u)) * h_scale;
          // Phase H57 Ultra-Fine Native Crown Halo: damp loft on anterior hairline (`0.22x`) & switch from thick bright
          // tubes to 42-68 um native curves -> ZERO bright white scratch needles on Hannah's forehead!
          const float front_damp = 1.0f - 0.78f * smoothstep01(head_c.z + 0.008f * h_scale, head_c.z + 0.052f * h_scale, root_h.z);
          const float loft_h = (0.0006f + 0.0032f * std::pow(rand01(hseed + 4u), 1.45f)) * front_damp * h_scale;
          const float wave_p = rand01(hseed + 5u) * 2.0f * kPi;
          const float lat_j = (f_pos[vi].x >= -0.010f * h_scale ? 0.14f : -0.14f) + rand_signed(hseed + 1u) * 0.10f;
          StrandOut& out = halo_out[hi];
          out.mat_root = root_h;
          out.seed = hseed;
          out.emit_tube = false;
          out.fibers.resize(1u);
          NativeFiberOut& fib = out.fibers[0];
          constexpr int kHS = 7;
          fib.spine.reserve(kHS + 1);
          fib.spine.push_back(root_h);
          V3 cur = root_h;
          const float step_h = hlen / static_cast<float>(kHS);
          for (int k = 1; k <= kHS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kHS);
            const V3 d_c = cur - collider.center;
            const V3 s_n = norm3(d_c);
            const V3 back_raw = norm3(V3{lat_j, 0.04f, -0.99f});
            const V3 back_t = norm3(back_raw - s_n * dot3(back_raw, s_n));
            V3 q = cur + back_t * step_h +
                   V3{std::sin(u * 1.4f * kPi + wave_p) * 0.00030f * h_scale, 0.0f, 0.0f};
            const V3 qd = q - collider.center;
            const float qr = len3(qd);
            if (qr > 1e-4f) {
              const V3 qdir = qd * (1.0f / qr);
              const float target_r = collider.query_radius(qdir) + 0.00040f * h_scale + loft_h * std::sin(u * kPi);
              q = collider.center + qdir * target_r;
            }
            fib.spine.push_back(q);
            cur = q;
          }
          fib.radius = (0.000042f + 0.000024f * rand01(hseed + 6u)) * shaft_scale * h_scale;
          fib.j_a = 4u;
          fib.j_b = 4u;
          fib.j_wa = 1.0f;
          fib.ao0 = 0.48f;
          fib.ao1 = 0.78f;
          fib.jitter = rand_signed(hseed + 7u) * 0.08f;
        }, 8u);
        emit_strand_batch(*this, scalp_mesh, halo_out, true);
      }

      // Ultra-fine translucent anterior forehead hairline baby-hairs (`0.08..0.12 mm`) hugging the curved forehead
      // geodesically backward into the hairline (ZERO upward-pointing forehead spikes!)
      {
        std::vector<uint32_t> fh_verts;
        fh_verts.reserve(256u);
        for (size_t i = 0; i < nv; ++i) {
          const uint8_t fw = atlas->follicles[i * 4u];
          if (fw < 92u || fw > 186u) continue;
          const V3& p = f_pos[i];
          if (p.z > head_c.z + 0.030f * h_scale && p.y > live_eye_l.y + 0.028f * h_scale) {
            fh_verts.push_back(static_cast<uint32_t>(i));
          }
        }
        if (!fh_verts.empty()) {
          // Phase H54 Dense Feathery Forehead Hairline Baby-Hairs (pinned to skull surface -> ZERO floating wires!)
          const int n_fh_baby = static_cast<int>(std::max(60.0f, 460.0f * dens_sc));
          std::vector<StrandOut> fh_out(static_cast<size_t>(n_fh_baby));
          bs::parallel_for(0u, static_cast<size_t>(n_fh_baby), [&](size_t bi) {
            const uint32_t bseed = 0xF08Eu + static_cast<uint32_t>(bi * 2246822519u);
            const uint32_t vi = fh_verts[(bi * 374761393u) % fh_verts.size()];
            const V3 rn = f_nrm[vi];
            const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - rn * dot3(V3{0.0f, 0.68f, -0.73f}, rn));
            const V3 lat_j = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
            // Share exact `eval_hannah_hairline_arch` with main scalp hair so baby hairs overlap seamlessly
            // across [-4.5 mm .. +7.5 mm] with ZERO bare gap ahead of the hairline!
            const float overlap_m = (-0.0045f + 0.0120f * std::pow(rand01(bseed + 1u), 0.90f)) * h_scale;
            V3 r0 = f_pos[vi] + eval_hannah_hairline_arch(f_pos[vi], rn, head_c, h_scale) +
                    up_back * overlap_m + lat_j * (rand_signed(bseed + 2u) * 0.0028f * h_scale);
            const V3 r0d = r0 - collider.center;
            const float r0l = std::max(0.02f, len3(r0d));
            const V3 r0u = r0d * (1.0f / r0l);
            r0 = collider.center + r0u * (collider.query_radius(r0u) + 0.00028f * h_scale);
            const float sx = (r0.x >= cfg.part_x * h_scale) ? 1.0f : -1.0f;
            const V3 sweep_d = norm3(V3{sx * (0.62f + 0.18f * rand01(bseed + 3u)),
                                        0.16f + 0.14f * rand01(bseed + 4u),
                                        -0.78f});
            const float blen = (0.0065f + 0.0065f * rand01(bseed + 5u)) * h_scale;
            const float sc = rand_signed(bseed + 6u) * 0.0012f * h_scale;
            StrandOut& out = fh_out[bi];
            constexpr int kFB = 5;
            out.spine.reserve(kFB + 1);
            out.spine.push_back(r0);
            V3 cur = r0;
            const float step_b = blen / static_cast<float>(kFB);
            for (int k = 1; k <= kFB; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kFB);
              const V3 sn = norm3(cur - collider.center);
              const V3 tang = norm3(sweep_d - sn * dot3(sweep_d, sn));
              const V3 b_lat = norm3(cross3(tang, sn));
              V3 q = cur + tang * step_b + b_lat * (sc * std::sin(u * 1.4f * kPi) / static_cast<float>(kFB));
              const V3 qd = q - collider.center;
              const float qr = len3(qd);
              if (qr > 1e-4f) {
                const V3 qdir = qd * (1.0f / qr);
                q = collider.center + qdir * (collider.query_radius(qdir) + (0.00022f + 0.00034f * std::sin(u * kPi)) * h_scale);
              }
              out.spine.push_back(q);
              cur = q;
            }
            out.mat_root = r0;
            out.seed = bseed;
            out.radius = (0.000036f + 0.000018f * rand01(bseed + 7u)) * shaft_scale * h_scale;
            out.width_aspect = 1.05f;
            out.j_a = 4u;
            out.j_b = 4u;
            out.j_wa = 1.0f;
            out.ao0 = 0.43f;
            out.ao1 = 0.68f;
            out.jitter = rand_signed(bseed + 8u) * 0.08f;
            out.emit_tube = true;
            out.tube_emit_curve = false;
            // Fine native forehead transition micro-strands pinned to skull surface (soft ash-blonde root blend).
            out.fibers.resize(2u);
            for (int bf = 0; bf < 2; ++bf) {
              const uint32_t bfs = bseed ^ static_cast<uint32_t>((bf + 1) * 747796405u);
              const V3 r_bf_raw = r0 + lat_j * (rand_signed(bfs + 1u) * 0.0035f * h_scale) +
                                  up_back * (rand_signed(bfs + 2u) * 0.0025f * h_scale);
              const V3 bfd = r_bf_raw - collider.center;
              const float bfl = std::max(0.02f, len3(bfd));
              const V3 bfu = bfd * (1.0f / bfl);
              const V3 r_bf = collider.center + bfu * (collider.query_radius(bfu) + 0.00022f * h_scale);
              const float len_bf = (0.0055f + 0.0080f * rand01(bfs + 3u)) * h_scale;
              const float side_s = (r_bf.x >= -0.010f * h_scale) ? 1.0f : -1.0f;
              const V3 dir_bf = norm3(V3{side_s * (0.58f + 0.30f * rand01(bfs + 4u)),
                                         0.12f + 0.24f * rand01(bfs + 5u), -0.74f});
              NativeFiberOut& fib = out.fibers[static_cast<size_t>(bf)];
              fib.spine.reserve(5u);
              fib.spine.push_back(r_bf);
              V3 bc = r_bf;
              for (int bk = 1; bk <= 4; ++bk) {
                const float bu = static_cast<float>(bk) / 4.0f;
                const V3 bsn = norm3(bc - collider.center);
                const V3 bt = norm3(dir_bf - bsn * dot3(dir_bf, bsn));
                V3 bq = bc + bt * (len_bf * 0.25f) +
                        V3{std::sin(bu * 1.8f * kPi + rand01(bfs + 6u) * 6.28f) * 0.00045f * h_scale, 0.0f, 0.0f};
                const V3 bqd = bq - collider.center;
                const float bqr = len3(bqd);
                if (bqr > 1e-4f) {
                  bq = collider.center + bqd * ((collider.query_radius(bqd * (1.0f / bqr)) +
                                                 (0.00018f + 0.00034f * std::sin(bu * kPi)) * h_scale) / bqr);
                }
                fib.spine.push_back(bq);
                bc = bq;
              }
              fib.radius = (0.000018f + 0.000012f * rand01(bfs + 7u)) * shaft_scale * h_scale;
              fib.j_a = 4u;
              fib.j_b = 4u;
              fib.j_wa = 1.0f;
              fib.ao0 = 0.43f;
              fib.ao1 = 0.68f;
              fib.jitter = rand_signed(bfs + 8u) * 0.09f;
            }
          }, 8u);
          emit_strand_batch(*this, scalp_mesh, fh_out, true);
        }
      }
      }

      // Symmetric live-skin-anchored sub-auricular & nape baby-hairs feathering the lower nape smoothly into neck skin
      // (matches the soft organic nape wisp transition in `head_back_transparent_background_2k.png`).
      std::vector<uint32_t> nape_skin_v;
      nape_skin_v.reserve(320u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u || atlas->follicles[i * 4u] < (young_hannah ? 20u : 48u)) continue;
        const V3& p = f_pos[i];
        if (p.y >= ear_min_y + (young_hannah ? -0.011f : -0.002f) * h_scale &&
            p.y <= (young_hannah ? (ear_min_y + 0.018f * h_scale) : (ear_max_y + 0.036f * h_scale)) &&
            p.z >= ear_z_post - (young_hannah ? 0.090f : 0.052f) * h_scale &&
            p.z <= ear_z_post + (young_hannah ? -0.006f : 0.014f) * h_scale &&
            std::fabs(p.x) <= 0.072f * h_scale &&
            (!young_hannah || hannah_nape_hairline_weight(*this, cfg, p) >= 0.04f)) {
          nape_skin_v.push_back(static_cast<uint32_t>(i));
        }
      }
      const V3 u1_h = young_hannah ? norm3(V3{0.003f, 0.064f, -0.082f}) : norm3(V3{0.004f, 0.058f, -0.092f});
      for (int side = 0; side < 2; ++side) {
        const int n_nape_side = static_cast<int>(std::max(16.0f, (young_hannah ? 72.0f : 38.0f) * dens_sc));
        for (int ni = 0; ni < n_nape_side; ++ni) {
          const uint32_t nseed = 0x9A9Eu + static_cast<uint32_t>((side * 128 + ni) * 374761393u);
          if (nape_skin_v.empty()) break;
          const uint32_t rn_vi = nape_skin_v[(static_cast<size_t>(ni) * 2654435761u + static_cast<size_t>(side) * 97u) % nape_skin_v.size()];
          const V3 rn_s = norm3(f_pos[rn_vi] - head_c);
          V3 root_n = collider.center + rn_s * (collider.query_radius(rn_s) + 0.00024f * h_scale);
          // Delicate soft wispy nape baby-hairs gently curving up-back toward tie with slight natural curl.
          const float nlen = (young_hannah ? (0.014f + 0.015f * rand01(nseed + 2u)) : (0.012f + 0.012f * rand01(nseed + 2u))) * h_scale;
          const float nph = rand01(nseed + 3u) * 2.0f * kPi;
          const float ncurl = rand_signed(nseed + 6u) * 0.0014f * h_scale;
          const V3 u0_n = norm3(root_n - collider.center);
          wisp_sp.clear();
          wisp_sp.push_back(root_n);
          constexpr int kNS = 6;
          for (int k = 1; k <= kNS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kNS);
            const float dt_u = young_hannah
                                   ? (nlen / std::max(0.058f, collider.query_radius(u0_n)))
                                   : (nlen / (static_cast<float>(kNS) * std::max(0.058f, collider.query_radius(u0_n))));
            const V3 du_n = norm3(u0_n * (1.0f - dt_u * u) + u1_h * (dt_u * u));
            V3 q = collider.center + du_n * (collider.query_radius(du_n) + (0.00020f + 0.00044f * std::sin(u * kPi)) * h_scale);
            q = q + V3{ncurl * std::sin(u * 1.4f * kPi + nph), 0.0f, std::sin(u * kPi * 0.9f + nph) * 0.0006f * h_scale};
            if (young_hannah) q = deflect_around_auricles(q);
            wisp_sp.push_back(q);
          }
          const uint8_t n_mat = pick_strand_mat(nseed, root_n, false);
          emit_native_hair_curve(
              scalp_mesh, wisp_sp,
              (young_hannah ? (0.000015f + 0.000010f * rand01(nseed + 4u)) : (0.000020f + 0.000014f * rand01(nseed + 4u))) * shaft_scale * h_scale,
              n_mat, 4u, 3u, 0.85f, young_hannah ? 0.50f : 0.42f, young_hannah ? 0.72f : 0.72f,
              rand_signed(nseed + 5u) * 0.07f);
          ++res.scalp_strands;
        }
        // Phase H54 Profile-Calibrated Face-Framing Wisps (for young_hannah handled cleanly in `hannah_hairline_wisps.h`!)
        if (!young_hannah) {
        const float s = (side == 0) ? 1.0f : -1.0f;
        const int n_airy_side = static_cast<int>(std::max(3.0f, (side == 0 ? 8.0f : 4.0f) * dens_sc));
        for (int ai = 0; ai < n_airy_side; ++ai) {
          const uint32_t aseed = 0x5F1Au + static_cast<uint32_t>((side * 256 + ai) * 2654435761u);
          if (nape_skin_v.empty()) break;
          const bool is_upper_temple = (ai < n_airy_side / 2);
          const float fa = rand01(aseed + 1u);
          V3 rp_raw;
          if (is_upper_temple) {
            rp_raw = V3{s * (ear_x_root - (0.008f + 0.014f * fa) * h_scale),
                        head_c.y + (0.016f + 0.044f * fa) * h_scale,
                        head_c.z + (0.016f - 0.024f * rand01(aseed + 2u)) * h_scale};
            const V3 rn_s = norm3(rp_raw - head_c);
            rp_raw = collider.center + rn_s * (collider.query_radius(rn_s) + 0.00035f * h_scale);
          } else {
            rp_raw = collider.push_outside(f_pos[nape_skin_v[(static_cast<size_t>(ai) * 747796405u) % nape_skin_v.size()]], 0.00035f * h_scale);
          }
          const float alen = (0.016f + 0.014f * rand01(aseed + 3u)) * h_scale;
          const V3 u0_a = norm3(rp_raw - head_c);
          wisp_sp.clear();
          wisp_sp.push_back(rp_raw);
          constexpr int kAS = 7;
          for (int k = 1; k <= kAS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kAS);
            V3 q = wisp_sp.back();
            if (is_upper_temple) {
              q = rp_raw + V3{0.0f, 0.003f * std::sin(u * kPi) * h_scale, -alen * u};
            } else {
              const V3 du = norm3(u0_a * (1.0f - 0.25f * u) + u1_h * (0.25f * u));
              q = collider.center + du * (collider.query_radius(du) + (0.00035f + 0.00055f * std::sin(u * kPi)) * h_scale);
            }
            const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
            if (cw > 1e-3f) {
              const V3 qp = collider.push_outside(q, 0.00045f * h_scale);
              q = q + (qp - q) * cw;
            }
            wisp_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 2 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = deflect_around_auricles(wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f);
            }
            wisp_sp.swap(sm);
          }
          const uint8_t a_mat = pick_strand_mat(aseed, rp_raw, false);
          emit_native_hair_curve(
              scalp_mesh, wisp_sp,
              (0.000032f + 0.000014f * rand01(aseed + 6u)) * shaft_scale * h_scale,
              a_mat, 4u, 3u, 0.80f, 0.58f, 0.96f, rand_signed(aseed + 7u) * 0.12f);
        }
        }
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
