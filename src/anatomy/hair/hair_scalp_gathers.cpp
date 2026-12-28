// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3 `Hair_Scalp` gathered-style geometry: cascading high ponytail, coiled low
 * chignon bun, high messy top-knot, right-shoulder 3-strand braid and face-framing
 * temple wisps.
 */
#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

void HairBuildState::build_scalp_gather_style(ProceduralBoneMesh& scalp_mesh,
                                              const ScalpStyleConfig& cfg,
                                              const V3& tie_pt) {
  // 1B. Sculpted Cascading High Ponytail (`#07 Hannah Moeller`) OR Coiled Low Chignon Bun (`#05 Anna Hartmann`)!
  if (cfg.gather == GatherKind::HighPonytail) {
    // Sculpted matte-black elastic fabric hair-tie band cinched cleanly 360-deg around tilted ponytail root (`back_body_2k.png`!)
    {
      std::vector<V3> band_sp;
      constexpr int kBR = 24;
      const float r_maj = 0.0215f * h_scale;
      for (int bi = 0; bi <= kBR; ++bi) {
        const float a = 2.0f * kPi * static_cast<float>(bi) / static_cast<float>(kBR);
        const float ca = std::cos(a), sa = std::sin(a);
        band_sp.push_back(tie_pt + V3{ca * r_maj,
                                      sa * r_maj * 0.86f + 0.004f * h_scale,
                                      -0.0055f * h_scale + sa * r_maj * 0.44f});
      }
      emit_tapered_strand_tube(
          scalp_mesh, band_sp, 0.0052f * h_scale, 1.35f,
          static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 4u, 4u, 1.0f, 0.06f, 0.10f, 0.0f);
    }
    // Phase H30/H45/H48/H52 Cohesive 24-Ribbon Lush 2B S-Wavy Layered Balayage Ponytail (`back_body_2k.png` 1:1!):
    // Flowing organic golden-honey ribbon locks with smooth 16-segment waves & rich multi-tone depth (kills broom spikes!)
    const size_t n_tail = static_cast<size_t>(std::max(440.0f, 2200.0f * dens_sc));
    constexpr uint32_t kNumLocks = 24u;
    std::vector<V3> spine;
    for (size_t ti = 0; ti < n_tail; ++ti) {
      const uint32_t seed = 0x51A7u + static_cast<uint32_t>(ti * 374761393u);
      const uint32_t lock_id = static_cast<uint32_t>(ti % kNumLocks);
      const uint32_t lseed = 0x9C31u + lock_id * 2654435761u;
      const bool tail_fly = (ti % 10u == 0u);
      // Cohesive lock anchor around matte-black elastic hair-tie + tight ribbon coherence inside each lock!
      const float lock_ang = (static_cast<float>(lock_id) / static_cast<float>(kNumLocks)) * 2.0f * kPi + rand_signed(lseed + 1u) * 0.14f;
      const float ang = lock_ang + rand_signed(seed + 1u) * (tail_fly ? 0.42f : 0.12f);
      const float lock_rr = (0.004f + 0.0140f * std::sqrt(rand01(lseed + 2u))) * h_scale;
      const float rr = std::clamp(lock_rr + rand_signed(seed + 2u) * 0.0030f * h_scale, 0.001f * h_scale, 0.020f * h_scale);
      const V3 r0 = tie_pt + V3{std::cos(ang) * rr, std::sin(ang) * rr * 0.88f, 0.0f};
      // Natural V-tapered salon layered length (`back_body_2k.png` 1:1: organic cascading layers!)
      const float center_w = 1.0f - std::fabs(std::cos(lock_ang)) * 0.62f;
      const float lock_len = (0.175f + 0.056f * center_w + 0.064f * rand01(lseed + 3u)) * h_scale;
      const float t_len = lock_len * (0.86f + 0.24f * rand01(seed + 3u));
      const float lock_flare = (0.015f + 0.014f * rand01(lseed + 4u)) * h_scale;
      const bool right_peek = (lock_id < 8u);
      const bool left_peek  = (lock_id >= 8u && lock_id < 12u);
      const float lock_x_bias = right_peek
                                    ? ((0.044f + 0.028f * rand01(lseed + 8u)) * h_scale)
                                    : (left_peek
                                           ? ((-0.026f - 0.018f * rand01(lseed + 8u)) * h_scale)
                                           : (rand_signed(lseed + 8u) * 0.024f * h_scale));
      const float lock_wave_ph = rand01(lseed + 5u) * 2.0f * kPi;
      const float lock_wave_freq = 1.75f + 0.75f * rand01(lseed + 11u);
      const float lock_wave_amp = (0.024f + 0.014f * rand01(lseed + 6u)) * h_scale;
      const float tip_curl_dir = (rand01(lseed + 12u) >= 0.5f) ? 1.0f : -1.0f;
      const float fiber_ox = rand_signed(seed + 4u) * (tail_fly ? 0.0095f : 0.0028f) * h_scale;
      const float fiber_oz = rand_signed(seed + 5u) * (tail_fly ? 0.0075f : 0.0024f) * h_scale;
      constexpr int kTS = 16;
      spine.clear();
      spine.reserve(kTS + 1);
      for (int k = 0; k <= kTS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kTS);
        const float y_drop = -t_len * std::pow(u, 1.15f) + 0.050f * h_scale * std::sin(std::min(1.0f, u * 1.22f) * kPi) * (1.0f - 0.54f * u);
        // Phase H50/H52 Posterior Vest-Clearance Cascade + Lush Organic 2B Ribbon Curl
        const float z_out = -(0.054f * std::pow(u, 0.42f) + 0.036f * std::pow(u, 1.35f)) * h_scale +
                            (right_peek ? (0.038f * std::pow(u, 1.25f) * h_scale) : 0.0f);
        const float belly = std::sin(std::min(1.0f, u * 1.28f) * 0.5f * kPi) * (1.0f - 0.46f * smoothstep01(0.45f, 1.0f, u));
        const float tip_pinch = tail_fly ? (0.45f + 0.75f * u) : (0.30f + 0.70f * std::sin(u * kPi * 0.90f) * (1.0f - 0.85f * smoothstep01(0.48f, 1.0f, u)));
        const float wave_env = smoothstep01(0.10f, 0.52f, u);
        const float wave_x = std::sin(u * lock_wave_freq * kPi + lock_wave_ph) * lock_wave_amp * wave_env +
                             tip_curl_dir * 0.011f * smoothstep01(0.65f, 1.0f, u) * h_scale +
                             lock_x_bias * std::pow(u, 0.85f) * (1.0f - 0.30f * smoothstep01(0.58f, 1.0f, u));
        const float wave_z = std::cos(u * (lock_wave_freq * 0.94f) * kPi + lock_wave_ph) * (lock_wave_amp * 0.65f) * wave_env;
        V3 q = r0 + V3{std::cos(lock_ang) * lock_flare * belly + wave_x + fiber_ox * tip_pinch,
                       y_drop,
                       z_out + std::sin(lock_ang) * lock_flare * belly * 0.48f + wave_z + fiber_oz * tip_pinch};
        const float col_w = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
        if (col_w > 1e-3f) {
          const V3 qp = collider.push_outside(q, 0.004f * h_scale);
          q = q + (qp - q) * col_w;
        }
        spine.push_back(q);
      }
      // Preserve sculpted lush 2B salon waves cleanly under gravity (`stiff_m = 0.85f`)!
      apply_xpbd_to_spine(spine, seed, 0.85f);
      const uint8_t s_mat = pick_strand_mat(seed, tie_pt, false);
      // Multi-tone natural blonde ribbon contrast: deeper honey under-locks -> luminous sunlit wave crests!
      const float lock_ao_off = rand_signed(lseed + 9u) * 0.16f - (std::sin(lock_ang) < 0.0f ? 0.06f : -0.04f);
      emit_tapered_strand_tube(
          scalp_mesh, spine, (tail_fly ? 0.00028f : 0.00044f) * shaft_scale * h_scale,
          tail_fly ? 1.0f : 1.24f, s_mat, 4u, 3u, 0.68f,
          0.36f, 0.86f, lock_ao_off + rand_signed(seed + 7u) * 0.05f, false);
      if (spine.size() >= 3u) {
        const int n_tf = tail_fly ? 1 : 4;
        std::vector<V3> tf_sp(spine.size());
        for (int tf = 0; tf < n_tf; ++tf) {
          const uint32_t ts = seed ^ static_cast<uint32_t>((tf + 1) * 2654435761u);
          const float ta = static_cast<float>(tf) * (0.5f * kPi) + rand01(ts + 1u) * 1.1f;
          const float tr = (tail_fly ? 0.000050f : (0.000084f + 0.000040f * rand01(ts + 2u))) * shaft_scale * h_scale;
          const float toff = (0.00024f + 0.00052f * rand01(ts + 3u)) * h_scale;
          for (size_t k = 0; k < spine.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(spine.size() - 1u);
            const float splay = tail_fly ? (0.30f + 0.90f * uk) : (0.25f + 0.72f * std::sin(uk * kPi * 0.88f) * (1.0f - 0.62f * smoothstep01(0.55f, 1.0f, uk)));
            tf_sp[k] = spine[k] + V3{std::cos(ta) * toff * splay, 0.0f, std::sin(ta) * toff * splay * 0.65f};
          }
          emit_native_hair_curve(
              scalp_mesh, tf_sp, tr, s_mat, 4u, 3u, 0.68f,
              0.42f, 0.86f, lock_ao_off + rand_signed(ts + 4u) * 0.07f);
        }
      }
      ++res.scalp_strands;
    }
  } else if (cfg.gather == GatherKind::LowBun) {
    // Soft coiled chignon bun at low nape with authentic silver-grey streaks (`#05 Anna Hartmann`)
    const size_t n_bun = static_cast<size_t>(std::max(85.0f, 220.0f * dens_sc));
    const V3 bun_c = tie_pt + V3{0.0f, -0.006f * h_scale, -0.024f * h_scale};
    std::vector<V3> spine;
    for (size_t bi = 0; bi < n_bun; ++bi) {
      const uint32_t seed = 0xB041u + static_cast<uint32_t>(bi * 668265263u);
      const float th0 = rand01(seed + 1u) * 2.0f * kPi;
      const float r_major = (0.014f + 0.024f * rand01(seed + 2u)) * h_scale;
      const float z_layer = rand_signed(seed + 3u) * 0.014f * h_scale;
      const float arc_span = (1.1f + 1.4f * rand01(seed + 4u)) * kPi;
      constexpr int kBS = 10;
      spine.clear();
      spine.reserve(kBS + 1);
      for (int k = 0; k <= kBS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBS);
        const float a = th0 + u * arc_span;
        const float rm = r_major * (0.85f + 0.25f * std::sin(u * kPi));
        const V3 q = bun_c + V3{std::cos(a) * rm * 1.15f, std::sin(a) * rm * 0.92f,
                                z_layer - 0.012f * h_scale * std::sin(u * kPi)};
        spine.push_back(q);
      }
      const uint8_t s_mat = pick_strand_mat(seed, bun_c, false);
      emit_tapered_strand_tube(
          scalp_mesh, spine, 0.0020f * shaft_scale * h_scale, 1.55f, s_mat, 4u, 3u, 0.85f,
          0.42f, 0.86f, rand_signed(seed + 6u) * 0.11f);
      ++res.scalp_strands;
    }
  } else if (cfg.gather == GatherKind::HighMessyBun) {
    // Sculpted high messy top-knot bun + playful flyaway crown loops (`S2 #01 Katja Lindemann`)
    const size_t n_bun = static_cast<size_t>(std::max(100.0f, 260.0f * dens_sc));
    const V3 bun_c = tie_pt + V3{0.0f, 0.022f * h_scale, -0.006f * h_scale};
    std::vector<V3> spine;
    for (size_t bi = 0; bi < n_bun; ++bi) {
      const uint32_t seed = 0xB071u + static_cast<uint32_t>(bi * 668265263u);
      const bool is_loop = (bi % 6u == 0u);
      const float th0 = rand01(seed + 1u) * 2.0f * kPi;
      const float r_major = (is_loop ? (0.028f + 0.022f * rand01(seed + 2u))
                                     : (0.012f + 0.024f * rand01(seed + 2u))) * h_scale;
      const float y_layer = rand_signed(seed + 3u) * 0.020f * h_scale;
      const float arc_span = (1.15f + 1.35f * rand01(seed + 4u)) * kPi;
      constexpr int kBS = 10;
      spine.clear();
      spine.reserve(kBS + 1);
      for (int k = 0; k <= kBS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBS);
        const float a = th0 + u * arc_span;
        const float rm = r_major * (0.82f + 0.30f * std::sin(u * kPi));
        const V3 q = bun_c + V3{std::cos(a) * rm * 1.12f,
                                y_layer + (is_loop ? 0.014f : 0.007f) * h_scale * std::sin(u * kPi),
                                std::sin(a) * rm * 1.05f};
        spine.push_back(q);
      }
      const uint8_t s_mat = pick_strand_mat(seed, bun_c, false);
      emit_tapered_strand_tube(
          scalp_mesh, spine, (is_loop ? 0.0012f : 0.0020f) * shaft_scale * h_scale,
          is_loop ? 1.15f : 1.55f, s_mat, 4u, 4u, 1.0f,
          0.38f, 0.88f, rand_signed(seed + 6u) * 0.12f);
      ++res.scalp_strands;
    }
  } else if (cfg.gather == GatherKind::SideBraid) {
    // Sculpted 3-strand interlocking copper plait draped forward over RIGHT shoulder onto chest (`S2 #05 Sabine`)!
    constexpr int kBraidSteps = 32;
    constexpr int kSubPerStrand = 26;
    const V3 br_start = head_c + V3{-0.068f * h_scale, -0.064f * h_scale, -0.036f * h_scale};
    const float br_len = 0.34f * h_scale;
    auto braid_center = [&](float u) -> V3 {
      // Sweeps gracefully from behind right ear -> forward over right clavicle -> hanging vertically on right chest!
      const float x = br_start.x - (0.042f * std::sin(std::min(1.0f, u * 1.6f) * 0.5f * kPi) - 0.016f * u) * h_scale;
      const float y = br_start.y - br_len * u;
      const float z = br_start.z + (0.148f * smoothstep01(0.0f, 0.42f, u) + 0.018f * std::sin(u * kPi)) * h_scale;
      return {x, y, z};
    };
    std::vector<V3> spine;
    for (int plait = 0; plait < 3; ++plait) {
      const float ph0 = static_cast<float>(plait) * (2.0f * kPi / 3.0f);
      for (int si = 0; si < kSubPerStrand; ++si) {
        const uint32_t seed = 0xB8A1u + static_cast<uint32_t>((plait * 64 + si) * 374761393u);
        const float sub_a = rand01(seed + 1u) * 2.0f * kPi;
        const float sub_r = std::sqrt(rand01(seed + 2u)) * 0.0052f * h_scale;
        const bool is_wisp = (si % 8 == 0);
        spine.clear();
        spine.reserve(kBraidSteps + 1);
        for (int k = 0; k <= kBraidSteps; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kBraidSteps);
          const V3 c = braid_center(u);
          const float taper = 1.0f - 0.52f * u;
          const float amp_x = 0.0125f * taper * h_scale;
          const float amp_z = 0.0072f * taper * h_scale;
          const float cycles = 8.5f * 2.0f * kPi * u + ph0;
          // Classic figure-8 3-strand weave cross-section (`sin(cycles)` x `sin(2*cycles)`)
          const float ox = std::sin(cycles) * amp_x + std::cos(sub_a) * sub_r * taper;
          const float oz = std::sin(2.0f * cycles) * amp_z + std::sin(sub_a) * sub_r * taper;
          const float tassel = smoothstep01(0.84f, 1.0f, u) * 0.011f * h_scale;
          V3 q = c + V3{ox + std::cos(sub_a) * tassel, 0.0f, oz + std::sin(sub_a) * tassel};
          if (is_wisp) {
            q.x += std::sin(u * 14.0f + sub_a) * 0.0032f * h_scale;
          }
          spine.push_back(q);
        }
        const uint8_t s_mat = pick_strand_mat(seed, br_start, false);
        emit_tapered_strand_tube(
            scalp_mesh, spine, (is_wisp ? 0.0009f : 0.0022f) * shaft_scale * h_scale,
            is_wisp ? 1.05f : 1.55f, s_mat, 2u, 3u, 0.65f,
            0.38f, 0.90f, rand_signed(seed + 5u) * 0.11f);
        ++res.scalp_strands;
      }
    }
    // Subtle dark elastic tie cinched right above the braid tassel (`u = 0.85`)
    {
      const V3 bc = braid_center(0.85f);
      std::vector<V3> band;
      for (int bi = 0; bi <= 14; ++bi) {
        const float a = 2.0f * kPi * static_cast<float>(bi) / 14.0f;
        band.push_back(bc + V3{std::cos(a) * 0.0085f * h_scale, 0.0f, std::sin(a) * 0.0075f * h_scale});
      }
      emit_tapered_strand_tube(
          scalp_mesh, band, 0.0028f * h_scale, 1.25f,
          static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 2u, 2u, 1.0f, 0.20f, 0.25f, 0.0f);
    }
  }
}

void HairBuildState::build_scalp_temple_wisps(ProceduralBoneMesh& scalp_mesh,
                                              const ScalpStyleConfig& cfg) {
  // Phase K9/K10 Bilateral Sunlit Chest-Draping 2B Espresso Wave Cascades (`KiraWavyEspresso`, Portrait + Full-Body 1:1!):
  // ~320 viewer-LEFT lush sweeping locks + ~180 viewer-RIGHT soft shoulder locks cascading 36-52 cm past collarbones!
  if (!opt.preserve_morph_topology && style == HairStylePreset::KiraWavyEspresso) {
    for (int kside = 0; kside < 2; ++kside) {
      const float ks = (kside == 0) ? -1.0f : 1.0f;  // -1 = viewer-LEFT lush cascade, +1 = viewer-RIGHT shoulder cascade
      std::vector<uint32_t> front_v;
      front_v.reserve(160u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
        const V3& p = f_pos[i];
        const float sx_p = p.x * ks;
        // Phase K17 Organic Outer-Temple 2B Wave Cascades (`sx_p > 64 mm`): removes the hard vertical `|x|=66mm` wall
        // clamp that squashed framing locks into two flat vertical straight grey ribbon curtains in `v203`!
        if (sx_p > 0.064f * h_scale && sx_p < 0.095f * h_scale &&
            p.y > head_c.y + 0.012f * h_scale && p.y < head_c.y + 0.098f * h_scale &&
            p.z > head_c.z - 0.024f * h_scale && atlas->follicles[i * 4u] >= 24u) {
          front_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (!front_v.empty()) {
        // Phase K17 Lush Asymmetric 2B Espresso Shoulder Cascades (viewer-LEFT lush 220 locks, viewer-RIGHT sleeker 135 locks!)
        const size_t n_fl = static_cast<size_t>(std::max(72.0f, ((kside == 0) ? 220.0f : 135.0f) * dens_sc));
        std::vector<V3> fl_sp;
        std::vector<V3> sub_fl;
        for (size_t fi = 0; fi < n_fl; ++fi) {
          const uint32_t fseed = (kside == 0 ? 0x419Au : 0x52C3u) + static_cast<uint32_t>(fi * 2246822519u);
          const uint32_t vi = front_v[(fi * 374761393u) % front_v.size()];
          const V3 r0 = f_pos[vi] - f_nrm[vi] * (0.00018f * h_scale);
          // Cohesive 2B wave clumps cascading organically around cheekbones & collarbones onto upper chest!
          const uint32_t grp = static_cast<uint32_t>(fi % 14u);
          const float flen = ((kside == 0 ? 0.42f : 0.38f) + 0.16f * rand01(fseed + 1u)) * h_scale;
          const float w_ph = static_cast<float>(grp) * 1.45f + rand_signed(fseed + 2u) * 0.42f;
          const float cheek_sweep = ((kside == 0 ? 0.018f : 0.006f) + (kside == 0 ? 0.018f : 0.008f) * rand01(fseed + 3u)) * h_scale;
          const float chest_fwd = ((fi % 4u != 0u) ? 0.052f : 0.016f) * h_scale;
          fl_sp.clear();
          constexpr int kFS = 18;
          for (int k = 0; k <= kFS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kFS);
            const float arch_up = ((kside == 0) ? 0.020f : 0.003f) * std::sin(std::min(1.0f, u * 2.4f) * kPi) * h_scale;
            const float wave_x = std::sin(u * 4.8f * kPi + w_ph) * (kside == 0 ? 0.016f : 0.009f) * smoothstep01(0.10f, 0.60f, u) * h_scale;
            const float wave_z = std::cos(u * 4.2f * kPi + w_ph) * 0.012f * smoothstep01(0.10f, 0.60f, u) * h_scale;
            const float shld_drape = smoothstep01(0.36f, 0.90f, u);
            const float cheek_arc = std::sin(std::min(1.0f, u * 1.65f) * kPi) * (kside == 0 ? 0.016f : 0.005f) * h_scale;
            V3 q{
                r0.x + ks * (0.012f + cheek_sweep) * std::pow(u, 0.72f) + ks * (cheek_arc + 0.026f * shld_drape * h_scale) + wave_x,
                r0.y + arch_up - flen * std::pow(u, 1.04f),
                r0.z + 0.010f * std::sin(std::min(1.0f, u * 1.8f) * kPi) * h_scale - 0.022f * u * h_scale +
                    chest_fwd * shld_drape + wave_z,
            };
            if (q.y > head_c.y - 0.135f * h_scale) {
              // Organic smooth 3D head-collider deflection ONLY (zero flat vertical wall clamping!)
              q = collider.push_outside(q, (0.0045f + 0.0075f * std::sin(u * kPi)) * h_scale);
            }
            fl_sp.push_back(q);
          }
          const uint8_t f_mat = pick_strand_mat(fseed, r0, false);
          sub_fl.resize(fl_sp.size());
          for (int fb = 0; fb < 4; ++fb) {
            const uint32_t bs = fseed ^ static_cast<uint32_t>((fb + 1) * 2654435761u);
            const float ba = static_cast<float>(fb) * (0.5f * kPi) + rand01(bs + 1u) * 0.9f;
            const float boff = (0.0014f + 0.0028f * rand01(bs + 2u)) * h_scale;
            const float br = (0.000110f + 0.000056f * rand01(bs + 3u)) * shaft_scale * h_scale;
            for (size_t k = 0; k < fl_sp.size(); ++k) {
              const float uk = static_cast<float>(k) / static_cast<float>(fl_sp.size() - 1u);
              const float env_f = 0.25f + 0.95f * std::sin(uk * kPi * 0.85f);
              sub_fl[k] = fl_sp[k] + V3{std::cos(ba) * boff * env_f, 0.0f, std::sin(ba) * boff * env_f * 0.72f};
            }
            emit_native_hair_curve(
                scalp_mesh, sub_fl, br, f_mat, 4u, 2u, 0.52f, 0.38f, 0.76f, rand_signed(bs + 5u) * 0.12f);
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
    for (int side = 0; side < 2; ++side) {
      const float s = (side == 0) ? 1.0f : -1.0f;
      std::vector<uint32_t> side_temp_v;
      side_temp_v.reserve(128u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
        const V3& p = f_pos[i];
        if (p.x * s > 0.048f * h_scale &&
            p.y >= ear_max_y - 0.004f * h_scale && p.y <= ear_max_y + 0.036f * h_scale &&
            p.z >= ear_z_ant - 0.002f * h_scale && p.z <= ear_z_ant + 0.030f * h_scale &&
            atlas->follicles[i * 4u] >= 28u) {
          side_temp_v.push_back(static_cast<uint32_t>(i));
        }
      }
      if (side_temp_v.empty()) continue;
      const int kWispsPerSide = tidy_ponytail ? 34 : 24;
      for (int wi = 0; wi < kWispsPerSide; ++wi) {
        const uint32_t wseed = 0xFA5Eu + static_cast<uint32_t>((side * 64 + wi) * 668265263u);
        const uint32_t vi = side_temp_v[(static_cast<size_t>(wi) * 2654435761u) % side_temp_v.size()];
        const V3 rn = f_nrm[vi];
        const V3 root_w = f_pos[vi] - rn * (0.00018f * h_scale);
        const float wlen = (tidy_ponytail ? (0.026f + 0.022f * rand01(wseed + 3u))
                                          : (0.032f + 0.042f * rand01(wseed + 3u))) * h_scale;
        const float wph = rand01(wseed + 4u) * 2.0f * kPi;
        // Pre-auricular ear-tuck wisps sweep gently back & slightly down behind the upper ear helix (v186 ear audit!)
        const V3 raw_dir = tidy_ponytail ? norm3(V3{-s * 0.10f, -0.14f + 0.28f * rand01(wseed + 7u), -0.96f})
                                         : norm3(V3{s * 0.08f, -0.92f, -0.25f});
        const V3 tang = norm3(raw_dir - rn * dot3(raw_dir, rn));
        const V3 lat = norm3(cross3(tang, rn));
        wisp_sp.clear();
        constexpr int kWS = 10;
        for (int k = 0; k <= kWS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kWS);
          V3 q = root_w + tang * (wlen * u) +
                 lat * (std::sin(u * 1.8f * kPi + wph) * (tidy_ponytail ? 0.0012f : 0.0018f) * u * h_scale) +
                 rn * ((tidy_ponytail ? 0.0008f : 0.0012f) * std::sin(u * kPi) * h_scale);
          q = deflect_around_auricles(q);
          q = collider.push_outside(q, (tidy_ponytail ? (0.00040f + 0.00055f * u) : (0.0008f + 0.0012f * u)) * h_scale);
          wisp_sp.push_back(q);
        }
        for (int sm_i = 0; sm_i < 3 && wisp_sp.size() >= 4u; ++sm_i) {
          auto sm = wisp_sp;
          for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
            sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
          }
          wisp_sp.swap(sm);
        }
        const uint8_t w_mat = pick_strand_mat(wseed, root_w, false);
        emit_tapered_strand_tube(
            scalp_mesh, wisp_sp,
            (tidy_ponytail ? (0.00010f + 0.00005f * rand01(wseed + 6u))
                           : (0.00022f + 0.00010f * rand01(wseed + 6u))) * shaft_scale * h_scale,
            1.10f, w_mat, 4u, 4u, 1.0f,
            tidy_ponytail ? 0.56f : 0.40f, 0.96f, rand_signed(wseed + 5u) * 0.09f);
        ++res.scalp_strands;
      }

      // Phase H8 Loose Romantic Ear-Framing & Post-Auricular Stray Blonde Tendrils (`HighPonytail`, 1:1 to REF!):
      // Anchored strictly to live temple/post-auricular scalp skin, curving organically past the outer helix & earlobe
      // and trailing softly beside the neck in sunlit champagne-blonde arcs (`AO 0.68..0.98`, ZERO floating air roots!).
      if (tidy_ponytail) {
        std::vector<uint32_t> ear_tail_v;
        ear_tail_v.reserve(96u);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
          const V3& p = f_pos[i];
          if (p.x * s > 0.044f * h_scale &&
              p.y >= ear_min_y + 0.012f * h_scale && p.y <= ear_max_y + 0.022f * h_scale &&
              p.z >= ear_z_ant - 0.036f * h_scale && p.z <= ear_z_ant + 0.012f * h_scale &&
              atlas->follicles[i * 4u] >= 48u) {
            ear_tail_v.push_back(static_cast<uint32_t>(i));
          }
        }
        const auto& src_v = ear_tail_v.empty() ? side_temp_v : ear_tail_v;
        // Phase H41/H45 Delicate Authentic Loose Temple/Ear Tendrils: 2 gossamer wisps on viewer-LEFT (`s < 0`)
        // & 8 soft locks blending into right ponytail (`s > 0`) — kills dangling vertical straw curtain on left neck!
        const int kLooseTendrils = (s < 0.0f) ? 2 : 8;
        for (int ti = 0; ti < kLooseTendrils; ++ti) {
          const uint32_t tseed = 0xE8A1u + static_cast<uint32_t>((side * 64 + ti) * 2246822519u);
          const uint32_t vi = src_v[(static_cast<size_t>(ti) * 374761393u) % src_v.size()];
          const V3 rn = f_nrm[vi];
          const V3 root_t = f_pos[vi] - rn * (0.00015f * h_scale);
          // Phase H13 Refined Subtle Ear-Framing Tendrils (tucked close behind ears & curving softly toward neck —
          // eliminates wide ghostly spider-web curtains floating outside both ears in `v190`!)
          const bool is_right_arc = (s > 0.0f);
          const float tlen = (is_right_arc ? (0.062f + 0.044f * rand01(tseed + 1u))
                                           : (0.056f + 0.046f * rand01(tseed + 1u))) * h_scale;
          const float out_bow = (is_right_arc ? (0.0055f + 0.0045f * rand01(tseed + 2u))
                                              : (0.0038f + 0.0044f * rand01(tseed + 2u))) * h_scale;
          const float back_drift = (0.012f + 0.016f * rand01(tseed + 3u)) * h_scale;
          const float ph_w = rand01(tseed + 4u) * 2.0f * kPi;
          wisp_sp.clear();
          constexpr int kTS = 10;
          for (int k = 0; k <= kTS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kTS);
            const float arc_curve = is_right_arc
                                        ? (out_bow * std::sin(u * kPi * 0.92f) - 0.0085f * u * u * h_scale)
                                        : (out_bow * std::sin(std::min(1.0f, u * 1.10f) * kPi * 0.85f) - 0.0055f * u * u * h_scale);
            const float arc_x = s * (arc_curve + 0.0032f * std::sin(u * 2.0f * kPi + ph_w) * u * h_scale);
            const float arc_y = -tlen * std::pow(u, 1.06f);
            const float arc_z = -back_drift * std::pow(u, 0.85f) + 0.0032f * std::cos(u * 1.8f * kPi + ph_w) * u * h_scale;
            V3 q = root_t + V3{arc_x, arc_y, arc_z};
            if (u > 0.06f && u < 0.72f) q = deflect_around_auricles(q);
            const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
            if (cw > 1e-3f) {
              const V3 qp = collider.push_outside(q, (0.0008f + 0.0018f * u) * h_scale);
              q = q + (qp - q) * cw;
            }
            wisp_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 2 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
            }
            wisp_sp.swap(sm);
          }
          const uint8_t t_mat = pick_strand_mat(tseed, root_t, false);
          emit_tapered_strand_tube(
              scalp_mesh, wisp_sp, (0.00011f + 0.00007f * rand01(tseed + 5u)) * shaft_scale * h_scale,
              1.08f, t_mat, 4u, 3u, 0.85f, 0.72f, 0.98f, rand_signed(tseed + 6u) * 0.14f, false);
          for (int sf = 0; sf < 3; ++sf) {
            const uint32_t ss = tseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
            std::vector<V3> s_sp = wisp_sp;
            const float sx_j = rand_signed(ss + 1u) * 0.0014f * h_scale;
            const float sz_j = rand_signed(ss + 2u) * 0.0012f * h_scale;
            for (size_t k = 1u; k < s_sp.size(); ++k) {
              const float uk = static_cast<float>(k) / static_cast<float>(s_sp.size() - 1u);
              s_sp[k].x += sx_j * uk;
              s_sp[k].z += sz_j * uk;
            }
            emit_native_hair_curve(
                scalp_mesh, s_sp, (0.000044f + 0.000024f * rand01(ss + 3u)) * shaft_scale * h_scale,
                t_mat, 4u, 3u, 0.85f, 0.72f, 0.98f, rand_signed(ss + 4u) * 0.16f);
          }
          ++res.scalp_strands;
        }
        // Phase H16 8K Ear_R_Pinna Micro-Signature (`hannah_8k_4zone_micro_inspect.png`):
        // Delicate silky golden pre-auricular wisp (5 guides x 4 fine 42 um native fibers) drifting diagonally
        // across the viewer-right (`s > 0`) ear pinna & trailing softly past the lower outer helix rim!
        if (s > 0.0f && !side_temp_v.empty()) {
          for (int ew = 0; ew < 5; ++ew) {
            const uint32_t eseed = 0xEA91u + static_cast<uint32_t>(ew * 2654435761u);
            const uint32_t vi = side_temp_v[(static_cast<size_t>(ew) * 374761393u + 7u) % side_temp_v.size()];
            const V3 rn = f_nrm[vi];
            const V3 r0 = f_pos[vi] - rn * (0.00012f * h_scale);
            wisp_sp.clear();
            constexpr int kES = 8;
            const float drop_y = (0.044f + 0.018f * rand01(eseed + 1u)) * h_scale;
            const float sweep_z = (0.026f + 0.012f * rand01(eseed + 2u)) * h_scale;
            const float out_x = (0.0145f + 0.0045f * rand01(eseed + 3u)) * h_scale;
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

        // Phase H8 Feathery Translucent Champagne-Blonde Temple & Pre-Auricular Sideburn Veil (`hannah_temples_8k_audit`):
        //   (1) ~240 silky 36-54 um native `PtHairSeg` temple-recess & sideburn baby-hairs/side softening the entire
        //       lateral temple boundary (`ax 42..74 mm`, `y = ear_mid .. upper_temple`) into peach skin (ZERO comb-teeth!)
        //   (2) ~28 sunlit airy outer-temple flyaway blonde wisps/side curving 6-15 mm off BOTH temple silhouettes!
        std::vector<uint32_t> temple_veil_v;
        temple_veil_v.reserve(160u);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
          const V3& p = f_pos[i];
          if (p.x * s >= 0.036f * h_scale &&
              p.y >= ear_min_y + 0.018f * h_scale && p.y <= head_c.y + 0.095f * h_scale &&
              p.z >= ear_z_ant - 0.020f * h_scale && p.z <= head_c.z + 0.068f * h_scale &&
              atlas->follicles[i * 4u] >= 18u && atlas->follicles[i * 4u] <= 215u) {
            temple_veil_v.push_back(static_cast<uint32_t>(i));
          }
        }
        const auto& tv_src = temple_veil_v.empty() ? side_temp_v : temple_veil_v;
        const int n_tv = static_cast<int>(std::max(40.0f, 240.0f * dens_sc));
        for (int vi_k = 0; vi_k < n_tv; ++vi_k) {
          const uint32_t vseed = 0x7E41u + static_cast<uint32_t>((side * 512 + vi_k) * 2654435761u);
          const uint32_t vi = tv_src[(static_cast<size_t>(vi_k) * 747796405u) % tv_src.size()];
          const V3 rn = f_nrm[vi];
          const V3 j_u = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
          const V3 j_v = norm3(cross3(rn, j_u));
          V3 r_tv = f_pos[vi] + j_u * (rand_signed(vseed + 1u) * 0.0042f * h_scale) +
                    j_v * (rand_signed(vseed + 2u) * 0.0042f * h_scale);
          r_tv = collider.push_outside(r_tv, 0.00012f * h_scale);
          const bool is_sideburn = (r_tv.y < ear_max_y + 0.016f * h_scale);
          const float vlen = (is_sideburn ? (0.014f + 0.018f * rand01(vseed + 3u))
                                          : (0.018f + 0.024f * rand01(vseed + 3u))) * h_scale;
          // Sideburn wisps feather softly DOWN & BACK in front of the ear; upper temple sweeps diagonally UP & BACK!
          const V3 raw_tv = is_sideburn
                                ? norm3(V3{-s * 0.08f, -0.46f + 0.24f * rand01(vseed + 4u), -0.88f})
                                : norm3(V3{s * (0.28f + 0.22f * rand01(vseed + 4u)), 0.34f + 0.22f * rand01(vseed + 5u), -0.86f});
          const float vph = rand01(vseed + 6u) * 2.0f * kPi;
          wisp_sp.clear();
          wisp_sp.push_back(r_tv);
          V3 cur = r_tv;
          constexpr int kTV = 5;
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
            wisp_sp.push_back(q);
            cur = q;
          }
          for (int sm_i = 0; sm_i < 2 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
            }
            wisp_sp.swap(sm);
          }
          const uint8_t tv_mat = pick_strand_mat(vseed, r_tv, false);
          emit_native_hair_curve(
              scalp_mesh, wisp_sp, (0.000036f + 0.000018f * rand01(vseed + 7u)) * shaft_scale * h_scale,
              tv_mat, 4u, 4u, 1.0f, 0.66f, 0.95f, rand_signed(vseed + 8u) * 0.14f);
        }

        // Phase H53 Smooth Supra-Auricular Temple Flyaways (`v222` fix: routed strictly ABOVE the ear pinna
        // with 12 smooth segments + 3-pass C2 smoothing -> 100% eliminates polygonal zig-zag ear wires in `v221_hero09`!)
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
              scalp_mesh, wisp_sp, (0.000044f + 0.000022f * rand01(fseed + 5u)) * shaft_scale * h_scale,
              f_mat, 4u, 4u, 1.0f, 0.74f, 0.98f, rand_signed(fseed + 6u) * 0.14f);
        }

        // Phase H53 Delicate Anterior-Ear Cheek-Hugging Tendrils (`v222` fix: 3 gossamer 3-strand wisps strictly
        // anterior to the tragus hugging cheek/jawline -> kills floating broom in `v221_hero10` & ear zig-zags in `v221_hero09`!)
        if (!side_temp_v.empty()) {
          constexpr int kLooseTendrils = 3;
          for (int lt = 0; lt < kLooseTendrils; ++lt) {
            const uint32_t lseed = 0x8A31u + static_cast<uint32_t>((side * 64 + lt) * 2654435761u);
            const float flt = static_cast<float>(lt) / static_cast<float>(kLooseTendrils);
            const V3 r0 = collider.push_outside(
                V3{s * (ear_x_root - (0.004f + 0.003f * flt) * h_scale),
                   ear_max_y - (0.008f + 0.012f * flt) * h_scale,
                   ear_z_ant + (0.014f + 0.006f * rand01(lseed + 6u)) * h_scale},
                0.0008f * h_scale);
            const float drop_l = (0.058f + 0.032f * rand01(lseed + 1u)) * h_scale;
            const float out_l  = (0.0025f + 0.0025f * rand01(lseed + 2u)) * h_scale;
            const float ph_l   = rand01(lseed + 3u) * 2.0f * kPi;
            wisp_sp.clear();
            constexpr int kLT = 14;
            for (int k = 0; k <= kLT; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kLT);
              const float sway = std::sin(u * 1.4f * kPi + ph_l) * 0.0028f * u * h_scale;
              V3 q = r0 + V3{
                  s * (out_l * std::sin(u * kPi * 0.85f) - 0.0045f * u * u * h_scale) + sway,
                  -drop_l * std::pow(u, 1.04f),
                  (0.0045f * std::sin(u * kPi * 0.80f) - 0.0030f * u * u) * h_scale,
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

    // Phase F2 Geodesic Skull-Hugging Crown Micro-Wisps (`0.08..0.12 mm` silky hairs curving smoothly BACK along
    // the cranial surface — never straight-line tangent needles shooting upward off the curved skull!)
    if (cfg.gather == GatherKind::HighPonytail) {
      std::vector<uint32_t> crown_halo_v;
      crown_halo_v.reserve(512u);
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->facs_weights[i * 8u + 7u] > 16u) continue;
        if (atlas->follicles[i * 4u] >= 120u && f_pos[i].y > head_c.y + 0.025f * h_scale &&
            f_pos[i].z > head_c.z - 0.045f * h_scale) {
          crown_halo_v.push_back(static_cast<uint32_t>(i));
        }
      }
      const int n_halo = crown_halo_v.empty() ? 0 : static_cast<int>(std::max(48.0f, 340.0f * dens_sc));
      for (int hi = 0; hi < n_halo; ++hi) {
        const uint32_t hseed = 0x4A10u + static_cast<uint32_t>(hi * 2654435761u);
        const uint32_t vi = crown_halo_v[(static_cast<size_t>(hi) * 374761393u) % crown_halo_v.size()];
        const V3 rn = f_nrm[vi];
        const V3 root_h = f_pos[vi] + rn * (0.00035f * h_scale);
        const float hlen = (0.024f + 0.032f * rand01(hseed + 3u)) * h_scale;
        // Phase H48 Airy Sunlit Outer-Crown Flyaway Halo (`1.2..6.2 mm` loft breaks rigid CG helmet silhouette!)
        const float loft_h = (0.0012f + 0.0050f * std::pow(rand01(hseed + 4u), 1.35f)) * h_scale;
        const float wave_p = rand01(hseed + 5u) * 2.0f * kPi;
        const float lat_j = (f_pos[vi].x >= -0.010f * h_scale ? 0.24f : -0.24f) + rand_signed(hseed + 1u) * 0.14f;
        wisp_sp.clear();
        wisp_sp.push_back(root_h);
        V3 cur = root_h;
        constexpr int kHS = 7;
        const float step_h = hlen / static_cast<float>(kHS);
        for (int k = 1; k <= kHS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kHS);
          const V3 d_c = cur - collider.center;
          const V3 s_n = norm3(d_c);
          const V3 back_raw = norm3(V3{lat_j, 0.04f, -0.99f});
          const V3 back_t = norm3(back_raw - s_n * dot3(back_raw, s_n));
          V3 q = cur + back_t * step_h +
                 V3{std::sin(u * 1.4f * kPi + wave_p) * 0.00035f * h_scale, 0.0f, 0.0f};
          // Clamp strictly to cranial geodesic shell `r_surf + loft_h` (ZERO straight-up porcupine spikes!)
          const V3 qd = q - collider.center;
          const float qr = len3(qd);
          if (qr > 1e-4f) {
            const V3 qdir = qd * (1.0f / qr);
            const float target_r = collider.query_radius(qdir) + 0.0005f * h_scale + loft_h * std::sin(u * kPi);
            q = collider.center + qdir * target_r;
          }
          wisp_sp.push_back(q);
          cur = q;
        }
        const uint8_t h_mat = pick_strand_mat(hseed, root_h, false);
        emit_tapered_strand_tube(
            scalp_mesh, wisp_sp, (0.000080f + 0.000040f * rand01(hseed + 6u)) * shaft_scale * h_scale,
            1.05f, h_mat, 4u, 4u, 1.0f, 0.50f, 0.94f, rand_signed(hseed + 7u) * 0.09f);
        ++res.scalp_strands;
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
          // Phase H1 (8K Panels 5 & 6): dense feathery translucent forehead & temple baby-hair transition zone!
          const int n_fh_baby = static_cast<int>(std::max(80.0f, 680.0f * dens_sc));
          for (int bi = 0; bi < n_fh_baby; ++bi) {
            const uint32_t bseed = 0xF08Eu + static_cast<uint32_t>(bi * 2246822519u);
            const uint32_t vi = fh_verts[(static_cast<size_t>(bi) * 374761393u) % fh_verts.size()];
            const V3 rn = f_nrm[vi];
            const float ax = std::fabs(f_pos[vi].x) / h_scale;
            const float lat_f = 1.0f - smoothstep01(0.058f, 0.080f, ax);
            const float temp_rc = 0.0115f * smoothstep01(0.022f, 0.050f, ax) * (1.0f - smoothstep01(0.058f, 0.080f, ax));
            const float left_sf = -0.0042f * smoothstep01(-0.012f, -0.054f, f_pos[vi].x / h_scale) * lat_f;
            const float oval_c = (0.0235f * std::pow(1.0f - smoothstep01(0.008f, 0.068f, ax), 1.15f) + temp_rc + left_sf) * lat_f;
            const float arch_m = (oval_c +
                                  0.0012f * std::sin(f_pos[vi].x * 110.0f + 0.7f) * lat_f +
                                  rand_signed(bseed + 1u) * 0.0016f) * h_scale;
            const V3 up_back = norm3(V3{0.0f, 0.68f, -0.73f} - rn * dot3(V3{0.0f, 0.68f, -0.73f}, rn));
            const V3 lat_j = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
            V3 r0 = f_pos[vi] + up_back * (arch_m + 0.0018f * h_scale) + lat_j * (rand_signed(bseed + 2u) * 0.0030f * h_scale);
            r0 = collider.push_outside(r0, -0.00010f * h_scale);
            const float sx = (r0.x >= cfg.part_x * h_scale) ? 1.0f : -1.0f;
            const V3 sweep_d = norm3(V3{sx * (0.62f + 0.18f * rand01(bseed + 3u)),
                                        0.16f + 0.14f * rand01(bseed + 4u),
                                        -0.78f});
            const float blen = (0.0080f + 0.0085f * rand01(bseed + 5u)) * h_scale;
            const float sc = rand_signed(bseed + 6u) * 0.0014f * h_scale;
            wisp_sp.clear();
            wisp_sp.push_back(r0);
            V3 cur = r0;
            constexpr int kFB = 5;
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
                q = collider.center + qdir * (collider.query_radius(qdir) + (0.00025f + 0.00045f * std::sin(u * kPi)) * h_scale);
              }
              wisp_sp.push_back(q);
              cur = q;
            }
            const uint8_t fb_mat = pick_strand_mat(bseed, r0, false);
            emit_tapered_strand_tube(
                scalp_mesh, wisp_sp, (0.000054f + 0.000028f * rand01(bseed + 7u)) * shaft_scale * h_scale,
                1.05f, fb_mat, 4u, 4u, 1.0f, 0.50f, 0.80f, rand_signed(bseed + 8u) * 0.08f, false);
            ++res.scalp_strands;
            // Phase H6 Translucent 34-48 um Native `PtHairSeg` Forehead Baby-Hair Feathering (~1,360 extra curved
            // micro-strands softening the forehead-to-hairline transition 1:1 to `head_transparent_background_2k`!)
            for (int bf = 0; bf < 2; ++bf) {
              const uint32_t bfs = bseed ^ static_cast<uint32_t>((bf + 1) * 747796405u);
              const V3 r_bf = r0 + lat_j * (rand_signed(bfs + 1u) * 0.0038f * h_scale) +
                              up_back * (rand_signed(bfs + 2u) * 0.0032f * h_scale);
              const float len_bf = (0.0065f + 0.0110f * rand01(bfs + 3u)) * h_scale;
              const float side_s = (r_bf.x >= -0.010f * h_scale) ? 1.0f : -1.0f;
              const V3 dir_bf = norm3(V3{side_s * (0.58f + 0.30f * rand01(bfs + 4u)),
                                         0.12f + 0.24f * rand01(bfs + 5u), -0.74f});
              std::vector<V3> bf_sp;
              bf_sp.reserve(5u);
              bf_sp.push_back(collider.push_outside(r_bf, 0.00010f * h_scale));
              V3 bc = bf_sp.back();
              for (int bk = 1; bk <= 4; ++bk) {
                const float bu = static_cast<float>(bk) / 4.0f;
                const V3 bsn = norm3(bc - collider.center);
                const V3 bt = norm3(dir_bf - bsn * dot3(dir_bf, bsn));
                V3 bq = bc + bt * (len_bf * 0.25f) +
                        V3{std::sin(bu * 1.8f * kPi + rand01(bfs + 6u) * 6.28f) * 0.00055f * h_scale, 0.0f, 0.0f};
                const V3 bqd = bq - collider.center;
                const float bqr = len3(bqd);
                if (bqr > 1e-4f) {
                  bq = collider.center + bqd * ((collider.query_radius(bqd * (1.0f / bqr)) +
                                                 (0.00018f + 0.00042f * std::sin(bu * kPi)) * h_scale) / bqr);
                }
                bf_sp.push_back(bq);
                bc = bq;
              }
              emit_native_hair_curve(
                  scalp_mesh, bf_sp, (0.000032f + 0.000016f * rand01(bfs + 7u)) * shaft_scale * h_scale,
                  fb_mat, 4u, 4u, 1.0f, 0.54f, 0.86f, rand_signed(bfs + 8u) * 0.12f);
            }
          }
        }
      }

      // Phase H42 Asymmetric REF Sub-Auricular & Nape Baby-Hairs (`v212` fix: viewer-LEFT `side==1` gets ONLY 8 short
      // tucked 2-3 cm nape wisps instead of a 42-strand dangling broom; viewer-RIGHT `side==0` keeps soft tendrils!)
      for (int side = 0; side < 2; ++side) {
        const float s = (side == 0) ? 1.0f : -1.0f;
        const int n_nape_side = (side == 0) ? static_cast<int>(std::max(10.0f, 24.0f * dens_sc))
                                            : static_cast<int>(std::max(6.0f, 8.0f * dens_sc));
        for (int ni = 0; ni < n_nape_side; ++ni) {
          const uint32_t nseed = 0x9A9Eu + static_cast<uint32_t>((side * 64 + ni) * 374761393u);
          const float fn = static_cast<float>(ni) / static_cast<float>(std::max(1, n_nape_side - 1));
          const bool is_tendril = (side == 0 && ni < 5);
          const V3 root_n = is_tendril
                                ? V3{s * (ear_x_root - (0.004f + 0.008f * fn) * h_scale),
                                     ear_min_y + (0.006f + 0.016f * rand01(nseed + 6u)) * h_scale,
                                     ear_z_post + (0.004f - 0.010f * rand01(nseed + 7u)) * h_scale}
                                : V3{s * (ear_x_root - (0.016f + 0.016f * fn) * h_scale + rand_signed(nseed + 1u) * 0.002f * h_scale),
                                     ear_min_y - (0.004f + 0.020f * fn) * h_scale,
                                     ear_z_post - (0.010f + 0.018f * fn) * h_scale};
          const float nlen = (is_tendril ? (0.048f + 0.028f * rand01(nseed + 2u))
                                         : (0.018f + 0.016f * rand01(nseed + 2u))) * h_scale;
          const float nph = rand01(nseed + 3u) * 2.0f * kPi;
          wisp_sp.clear();
          constexpr int kNS = 8;
          for (int k = 0; k <= kNS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kNS);
            const float out_bow = is_tendril ? (0.0095f * std::sin(u * kPi * 0.90f) - 0.0050f * u * u) : (0.0030f * u + 0.0025f * u * u);
            V3 q = root_n + V3{
                s * (out_bow + 0.0010f * std::sin(u * 0.9f * kPi + nph)) * h_scale,
                -nlen * u,
                (0.0040f * std::sin(u * kPi * 0.85f) - 0.0055f * u * u) * h_scale,
            };
            q = deflect_around_auricles(q);
            const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
            if (cw > 1e-3f) {
              const V3 qp = collider.push_outside(q, 0.0012f * h_scale);
              q = q + (qp - q) * cw;
            }
            wisp_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 2 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
            }
            wisp_sp.swap(sm);
          }
          const uint8_t n_mat = pick_strand_mat(nseed, root_n, false);
          // Phase H47 Silky 42 um native nape wisps (eliminates dark wire-scribble triangles below earlobe in `v215` left profile!)
          emit_native_hair_curve(
              scalp_mesh, wisp_sp,
              (is_tendril ? (0.000042f + 0.000018f * rand01(nseed + 4u)) : (0.000038f + 0.000016f * rand01(nseed + 4u))) * shaft_scale * h_scale,
              n_mat, 4u, 3u, 0.85f, 0.62f, 0.96f, rand_signed(nseed + 5u) * 0.12f);
          ++res.scalp_strands;
        }
        // Phase H42 Profile-Calibrated Face-Framing Wisps (`Side_view_left_head-part_2k.png` + front 2K 1:1!):
        // Sleek skull-hugging upper temple strands (eliminates levitating side-head halo), restrained viewer-LEFT
        // (`side==1`) preauricular/nape baby hairs, and Hannah's signature delicate golden loose wisp curving
        // gracefully across the anterior left ear & earlobe (`side==0`, +X)!
        const int n_airy_side = static_cast<int>(std::max(4.0f, (side == 0 ? 14.0f : 5.0f) * dens_sc));
        for (int ai = 0; ai < n_airy_side; ++ai) {
          const uint32_t aseed = 0x5F1Au + static_cast<uint32_t>((side * 256 + ai) * 2654435761u);
          const bool is_ear_wisp = (side == 0 && ai < 4);
          const bool is_upper_temple = (!is_ear_wisp && ai < n_airy_side / 2);
          const float fa = rand01(aseed + 1u);
          const V3 root_a = is_ear_wisp
                                ? V3{s * (ear_x_root - (0.004f + 0.003f * fa) * h_scale),
                                     ear_max_y - (0.014f + 0.010f * fa) * h_scale,
                                     ear_z_ant + (0.008f - 0.006f * rand01(aseed + 2u)) * h_scale}
                                : (is_upper_temple
                                       ? V3{s * (ear_x_root - (0.008f + 0.014f * fa) * h_scale),
                                            head_c.y + (0.016f + 0.044f * fa) * h_scale,
                                            head_c.z + (0.016f - 0.024f * rand01(aseed + 2u)) * h_scale}
                                       : V3{s * (ear_x_root - (0.008f + 0.014f * fa) * h_scale),
                                            ear_min_y + (0.010f - 0.020f * fa) * h_scale,
                                            ear_z_post + (0.002f - 0.014f * rand01(aseed + 2u)) * h_scale});
          const float alen = (is_ear_wisp ? (0.068f + 0.024f * rand01(aseed + 3u))
                                          : (is_upper_temple ? (0.046f + 0.036f * rand01(aseed + 3u))
                                                             : (0.042f + 0.042f * rand01(aseed + 3u)))) * h_scale;
          const float aph = rand01(aseed + 4u) * 2.0f * kPi;
          const float sway = (is_ear_wisp ? (0.0045f + 0.0025f * rand01(aseed + 5u))
                                          : (0.0026f + 0.0036f * rand01(aseed + 5u))) * h_scale;
          wisp_sp.clear();
          constexpr int kAS = 9;
          for (int k = 0; k <= kAS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kAS);
            V3 q{};
            if (is_ear_wisp) {
              // Signature delicate golden-blonde wisp draping softly across anterior left concha & earlobe (`Side_view_left_head-part_2k.png`!)
              q = root_a + V3{
                  s * (sway * std::sin(u * kPi * 0.85f) + 0.0012f * std::sin(u * 1.8f * kPi + aph) * h_scale),
                  -alen * u,
                  (-0.011f * std::sin(u * kPi * 0.90f) - 0.006f * u * u) * h_scale,
              };
            } else if (is_upper_temple) {
              // Sweeps cleanly back toward the high ponytail hugging the parietal skull (zero levitating hair puff!)
              q = root_a + V3{
                  s * (sway * std::sin(u * kPi * 0.85f) + 0.0014f * std::sin(u * 1.8f * kPi + aph) * h_scale),
                  0.004f * std::sin(u * kPi) * h_scale - alen * 0.24f * u * u,
                  -alen * (0.82f * u) + 0.003f * std::sin(u * kPi) * h_scale,
              };
            } else {
              // Softly tucked nape/sub-auricular wisps (restrained on viewer-LEFT `side==1` to eliminate floating strands!)
              const float cheek_flare = (side == 0 ? 0.0042f : 0.0022f) * std::sin(u * kPi * 0.85f) * h_scale;
              q = root_a + V3{
                  s * (sway * (0.35f + 0.55f * std::sin(u * kPi * 0.90f)) + cheek_flare + 0.0018f * std::sin(u * 2.0f * kPi + aph) * h_scale),
                  -alen * u,
                  (0.006f * std::sin(u * kPi * 0.80f) - 0.007f * u * u) * h_scale,
              };
            }
            if (!is_ear_wisp) q = deflect_around_auricles(q);
            const float cw = smoothstep01(head_c.y - 0.155f * h_scale, head_c.y - 0.095f * h_scale, q.y);
            if (cw > 1e-3f) {
              const V3 qp = collider.push_outside(q, (is_ear_wisp ? 0.0014f : 0.0016f) * h_scale);
              q = q + (qp - q) * cw;
            }
            wisp_sp.push_back(q);
          }
          for (int sm_i = 0; sm_i < 2 && wisp_sp.size() >= 4u; ++sm_i) {
            auto sm = wisp_sp;
            for (size_t k = 1u; k + 1u < wisp_sp.size(); ++k) {
              sm[k] = wisp_sp[k - 1u] * 0.25f + wisp_sp[k] * 0.50f + wisp_sp[k + 1u] * 0.25f;
            }
            wisp_sp.swap(sm);
          }
          const uint8_t a_mat = pick_strand_mat(aseed, root_a, false);
          emit_native_hair_curve(
              scalp_mesh, wisp_sp,
              (is_ear_wisp ? (0.000038f + 0.000014f * rand01(aseed + 6u))
                           : (0.000036f + 0.000020f * rand01(aseed + 6u))) * shaft_scale * h_scale,
              a_mat, 4u, 3u, 0.80f, 0.56f, 0.96f, rand_signed(aseed + 7u) * 0.14f);
        }
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
