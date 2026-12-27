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
    // Sculpted dark matte elastic fabric hair-tie band cinched cleanly around the ponytail root!
    {
      std::vector<V3> band_sp;
      constexpr int kBR = 20;
      const float r_maj = 0.0175f * h_scale;
      for (int bi = 0; bi <= kBR; ++bi) {
        const float a = 2.0f * kPi * static_cast<float>(bi) / static_cast<float>(kBR);
        band_sp.push_back(tie_pt + V3{std::cos(a) * r_maj, std::sin(a) * r_maj * 0.94f, -0.004f * h_scale});
      }
      emit_tapered_strand_tube(
          scalp_mesh, band_sp, 0.0042f * h_scale, 1.35f,
          static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers), 4u, 4u, 1.0f, 0.18f, 0.22f, 0.0f);
    }
    const size_t n_tail = static_cast<size_t>(std::max(380.0f, 1620.0f * dens_sc));
    std::vector<V3> spine;
    for (size_t ti = 0; ti < n_tail; ++ti) {
      const uint32_t seed = 0x51A7u + static_cast<uint32_t>(ti * 374761393u);
      const float ang = rand01(seed + 1u) * 2.0f * kPi;
      const float rr = std::sqrt(rand01(seed + 2u)) * 0.026f * h_scale;
      const V3 r0 = tie_pt + V3{std::cos(ang) * rr, std::sin(ang) * rr, 0.0f};
      const float t_len = (0.27f + 0.13f * rand01(seed + 3u)) * h_scale;
      const float flare = (0.048f + 0.050f * rand01(seed + 4u)) * h_scale;
      // Reference Photos 2 & 3: full airy ash-honey-blonde ponytail cascades smoothly behind upper back & left shoulder (`+X`)
      // with only sparse organic outer wisps catching backlight (prevents single stray horizontal hair under chin!)
      const float side_peek = ((ti % 8u == 0u) ? (0.070f + 0.085f * rand01(seed + 8u)) : 0.0f) * h_scale;
      const float w_ph = rand01(seed + 5u) * 2.0f * kPi;
      constexpr int kTS = 11;
      spine.clear();
      spine.reserve(kTS + 1);
      for (int k = 0; k <= kTS; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kTS);
        // Graceful elevated puff out of elastic band -> cascading visibly behind crown & right ear/neck (Ref 2 & 3!)
        const float y_drop = -t_len * std::pow(u, 1.36f) + 0.042f * h_scale * std::sin(u * kPi) * (1.0f - 0.56f * u);
        const float z_out = -(0.032f * std::pow(u, 0.55f) + 0.022f * u) * h_scale;
        const float spread = flare * std::sin(std::min(1.0f, u * 1.30f) * 0.5f * kPi);
        const float wave_x = std::sin(u * 2.8f * kPi + w_ph) * 0.0075f * h_scale * u + side_peek * std::pow(u, 1.15f);
        V3 q = r0 + V3{std::cos(ang) * spread + wave_x, y_drop, z_out + std::sin(ang) * spread * 0.45f};
        if (q.y > head_c.y - 0.13f * h_scale) q = collider.push_outside(q, 0.004f * h_scale);
        spine.push_back(q);
      }
      // Cascading ponytail physically sways in wind, tilts along real world gravity & drapes over neck/shoulders!
      apply_xpbd_to_spine(spine, seed, 0.42f);
      const uint8_t s_mat = pick_strand_mat(seed, tie_pt, false);
      const bool tail_fly = (ti % 9u == 0u);
      emit_tapered_strand_tube(
          scalp_mesh, spine, (tail_fly ? 0.00040f : 0.00068f) * shaft_scale * h_scale,
          tail_fly ? 1.0f : 1.35f, s_mat, 4u, 3u, 0.70f,
          0.42f, 0.92f, rand_signed(seed + 7u) * 0.10f);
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
  // 1C (Stage 4.21 Hair 2.0): Soft delicate face-framing temple wisps for gathered styles (Hannah ponytail & Anna bun!)
  if (!opt.preserve_morph_topology && cfg.gather != GatherKind::None) {
    std::vector<V3> wisp_sp;
    for (int side = 0; side < 2; ++side) {
      const float s = (side == 0) ? 1.0f : -1.0f;
      const bool tidy_ponytail = (cfg.gather == GatherKind::HighPonytail);
      const int kWispsPerSide = tidy_ponytail ? 26 : 24;
      for (int wi = 0; wi < kWispsPerSide; ++wi) {
        const uint32_t wseed = 0xFA5Eu + static_cast<uint32_t>((side * 32 + wi) * 668265263u);
        const float fw = static_cast<float>(wi) / static_cast<float>(std::max(1, kWispsPerSide - 1));
        const V3 root_w{
            s * (ear_x_root - 0.007f * h_scale + rand_signed(wseed + 1u) * 0.0045f * h_scale),
            ear_max_y + (0.002f + 0.026f * fw) * h_scale,
            ear_z_ant + (0.005f + 0.015f * rand01(wseed + 2u)) * h_scale,
        };
        // Delicate close-hugging honey-blonde temple tendrils sweeping smoothly BACKWARD over upper temple toward ear
        // (eliminates vertical hanging temple gap curtain off viewer's left cheek in Ref 2 & 3!)
        const float wlen = (tidy_ponytail ? (0.016f + 0.020f * rand01(wseed + 3u))
                                          : (0.036f + 0.048f * rand01(wseed + 3u))) * h_scale;
        const float wph = rand01(wseed + 4u) * 2.0f * kPi;
        wisp_sp.clear();
        constexpr int kWS = 8;
        for (int k = 0; k <= kWS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kWS);
          V3 q = root_w + V3{
              s * (tidy_ponytail ? (-0.0022f * u + 0.0008f * std::sin(u * kPi))
                                 : (0.0018f * std::sin(u * kPi) + 0.0014f * std::sin(u * 2.4f * kPi + wph))) * h_scale,
              -(tidy_ponytail ? (wlen * 0.62f * u) : (wlen * u)),
              (tidy_ponytail ? (-0.018f * u) : (0.0080f * std::sin(u * kPi * 0.85f) - 0.0045f * u * u)) * h_scale,
          };
          q = collider.push_outside(q, (tidy_ponytail ? (0.0004f + 0.0005f * u) : (0.0009f + 0.0014f * u)) * h_scale);
          wisp_sp.push_back(q);
        }
        const uint8_t w_mat = pick_strand_mat(wseed, root_w, false);
        emit_tapered_strand_tube(
            scalp_mesh, wisp_sp,
            (tidy_ponytail ? (0.00012f + 0.00006f * rand01(wseed + 6u))
                           : (0.00024f + 0.00012f * rand01(wseed + 6u))) * shaft_scale * h_scale,
            1.12f, w_mat, 4u, 4u, 1.0f,
            tidy_ponytail ? 0.46f : 0.40f, tidy_ponytail ? 0.94f : 0.94f, rand_signed(wseed + 5u) * 0.09f);
        ++res.scalp_strands;
      }
    }

    // Phase L&H-8 Ultra-Fine Sunlit Backlit Hairline & Crown Halo Baby-Hairs (`0.13..0.20 mm` silky close-hugging wisps!):
    // Hugs 1.2..3.6 mm above the sleek brushed crown toward the ponytail (ZERO curly spring-wire antenna loops!)
    if (cfg.gather == GatherKind::HighPonytail) {
      const int n_halo = static_cast<int>(std::max(44.0f, 112.0f * dens_sc));
      for (int hi = 0; hi < n_halo; ++hi) {
        const uint32_t hseed = 0x4A10u + static_cast<uint32_t>(hi * 2654435761u);
        const float az = (-0.42f + 0.84f * (static_cast<float>(hi) / static_cast<float>(std::max(1, n_halo - 1)))) * kPi +
                         rand_signed(hseed + 1u) * 0.04f;
        const float elev = 0.24f + 0.60f * std::cos(az) + rand_signed(hseed + 2u) * 0.10f;
        const V3 radial_dir = norm3({std::sin(az), elev, 0.50f * std::cos(az) - 0.16f});
        const V3 root_h = collider.push_outside(head_c + radial_dir * (0.094f * h_scale), 0.0008f * h_scale);
        const float hlen = (0.024f + 0.034f * rand01(hseed + 3u)) * h_scale;
        const float loft_h = (0.0017f + 0.0032f * rand01(hseed + 4u)) * h_scale;
        const float wave_p = rand01(hseed + 5u) * 2.0f * kPi;
        wisp_sp.clear();
        constexpr int kHS = 7;
        for (int k = 0; k <= kHS; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kHS);
          const V3 back_sweep = norm3({std::sin(az) * 0.24f, 0.22f * std::cos(az), -0.94f});
          V3 q = root_h + back_sweep * (hlen * u) +
                 radial_dir * (loft_h * std::sin(u * kPi * 0.85f)) +
                 V3{std::sin(u * 1.1f * kPi + wave_p) * 0.0006f * h_scale * u,
                    std::cos(u * 1.0f * kPi - wave_p) * 0.0005f * h_scale * u,
                    0.0f};
          q = collider.push_outside(q, (0.0010f + 0.0022f * u) * h_scale);
          wisp_sp.push_back(q);
        }
        const uint8_t h_mat = pick_strand_mat(hseed, root_h, false);
        emit_tapered_strand_tube(
            scalp_mesh, wisp_sp, (0.000095f + 0.000050f * rand01(hseed + 6u)) * shaft_scale * h_scale,
            1.05f, h_mat, 4u, 4u, 1.0f, 0.48f, 0.96f, rand_signed(hseed + 7u) * 0.10f);
        ++res.scalp_strands;
      }

      // Ultra-fine translucent anterior forehead hairline baby-hairs (`0.09..0.14 mm`) curving softly from the
      // rounded female forehead hairline into the temples & crown so skin-to-hair transition melts seamlessly!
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
          const int n_fh_baby = static_cast<int>(std::max(80.0f, 240.0f * dens_sc));
          for (int bi = 0; bi < n_fh_baby; ++bi) {
            const uint32_t bseed = 0xF08Eu + static_cast<uint32_t>(bi * 2246822519u);
            const uint32_t vi = fh_verts[(static_cast<size_t>(bi) * 374761393u) % fh_verts.size()];
            const V3 rn = f_nrm[vi];
            const float ax = std::fabs(f_pos[vi].x) / h_scale;
            const float oval_c = 0.0080f * (1.0f - smoothstep01(0.010f, 0.058f, ax)) +
                                 0.0038f * smoothstep01(0.018f, 0.044f, ax) * (1.0f - smoothstep01(0.046f, 0.072f, ax));
            const float arch_m = (oval_c +
                                  0.0022f * std::sin(f_pos[vi].x * 110.0f + 0.7f) +
                                  rand_signed(bseed + 1u) * 0.0022f) * h_scale;
            const V3 up_back = norm3(V3{0.0f, 0.56f, -0.83f} - rn * dot3(V3{0.0f, 0.56f, -0.83f}, rn));
            const V3 lat_j = norm3(cross3(rn, V3{0.0f, 1.0f, 0.0f}));
            V3 r0 = f_pos[vi] + up_back * arch_m + lat_j * (rand_signed(bseed + 2u) * 0.0032f * h_scale);
            r0 = collider.push_outside(r0, -0.00010f * h_scale);
            const float sx = (r0.x >= cfg.part_x * h_scale) ? 1.0f : -1.0f;
            const V3 sweep_d = norm3(V3{sx * (0.52f + 0.25f * rand01(bseed + 3u)),
                                        0.38f + 0.22f * rand01(bseed + 4u),
                                        -0.78f});
            const V3 tang = norm3(sweep_d - rn * dot3(sweep_d, rn));
            const V3 b_lat = norm3(cross3(tang, rn));
            const float blen = (0.0085f + 0.0125f * rand01(bseed + 5u)) * h_scale;
            const float sc = rand_signed(bseed + 6u) * 0.0024f * h_scale;
            wisp_sp.clear();
            constexpr int kFB = 5;
            for (int k = 0; k <= kFB; ++k) {
              const float u = static_cast<float>(k) / static_cast<float>(kFB);
              V3 q = r0 + tang * (blen * u) + b_lat * (sc * std::sin(u * 1.4f * kPi)) +
                     rn * (0.00055f * std::sin(u * kPi) * h_scale);
              q = collider.push_outside(q, (0.00025f + 0.00055f * u) * h_scale);
              wisp_sp.push_back(q);
            }
            const uint8_t fb_mat = pick_strand_mat(bseed, r0, false);
            emit_tapered_strand_tube(
                scalp_mesh, wisp_sp, (0.00009f + 0.00005f * rand01(bseed + 7u)) * shaft_scale * h_scale,
                1.05f, fb_mat, 4u, 4u, 1.0f, 0.46f, 0.92f, rand_signed(bseed + 8u) * 0.08f);
            ++res.scalp_strands;
          }
        }
      }

      // Delicate backlit sub-auricular & lateral nape baby-hair wisps escaping softly behind ears onto neck (Ref 2 & 3!)
      const int n_nape_side = static_cast<int>(std::max(10.0f, 19.0f * dens_sc));
      for (int side = 0; side < 2; ++side) {
        const float s = (side == 0) ? 1.0f : -1.0f;
        for (int ni = 0; ni < n_nape_side; ++ni) {
          const uint32_t nseed = 0x9A9Eu + static_cast<uint32_t>((side * 64 + ni) * 374761393u);
          const float fn = static_cast<float>(ni) / static_cast<float>(std::max(1, n_nape_side - 1));
          const V3 root_n{
              s * (ear_x_root - (0.014f + 0.016f * fn) * h_scale + rand_signed(nseed + 1u) * 0.003f * h_scale),
              ear_min_y - (0.002f + 0.022f * fn) * h_scale,
              ear_z_post - (0.008f + 0.018f * fn) * h_scale,
          };
          const float nlen = (0.024f + 0.032f * rand01(nseed + 2u)) * h_scale;
          const float nph = rand01(nseed + 3u) * 2.0f * kPi;
          wisp_sp.clear();
          constexpr int kNS = 7;
          for (int k = 0; k <= kNS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kNS);
            V3 q = root_n + V3{
                s * (0.0045f * u + 0.0042f * u * u + 0.0018f * std::sin(u * 2.2f * kPi + nph)) * h_scale,
                -nlen * u,
                (0.0055f * std::sin(u * kPi * 0.85f) - 0.0060f * u * u) * h_scale,
            };
            if (q.y > head_c.y - 0.14f * h_scale) q = collider.push_outside(q, 0.0014f * h_scale);
            wisp_sp.push_back(q);
          }
          const uint8_t n_mat = pick_strand_mat(nseed, root_n, false);
          emit_tapered_strand_tube(
              scalp_mesh, wisp_sp, (0.00014f + 0.00006f * rand01(nseed + 4u)) * shaft_scale * h_scale,
              1.08f, n_mat, 4u, 3u, 0.85f, 0.44f, 0.92f, rand_signed(nseed + 5u) * 0.10f);
          ++res.scalp_strands;
        }
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
