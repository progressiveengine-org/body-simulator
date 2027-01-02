// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Reusable Watertight Botanical Plant & Foliage Prop Builders
 * (`bs::scene::detail::botanical`, C++20/C++23).
 *
 * Synthesizes photorealistic, strictly watertight, outward-wound indoor botanical
 * specimens stamped with `bs::scene::apartment_mat` material IDs (240..254):
 *   - Multi-tier curved-petiole Monstera & Ficus elastica floor/tabletop plants
 *     with cupped midribbed leaves, heart-shaped cordate sinuses, organic wavy
 *     margins, rolled terracotta/ceramic planters, saucers, and organic soil mounds.
 *   - Lush cascading trailing Pothos / ivy shelf planters with undulating vines.
 *   - Dense Mediterranean culinary herb pots (cupped basil & rosemary clusters).
 *   - Sculptural olive/eucalyptus botanical branches for ceramic tabletop vases.
 *
 * Strictly English ASCII only. Never uses unary `-` on 3D vectors.
 * Compiles identically under BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "scene/apartment_decor_details.h"

namespace bs::scene::detail::botanical {

enum class LeafBladeKind : uint8_t {
  CordateMonstera = 0u,
  OvateFicus = 1u,
  HerbBasil = 2u,
  TrailingPothos = 3u,
  OliveLance = 4u,
};

inline void emit_watertight_leaf_grid(ApartmentMeshBuilder& mb, int w, int h,
                                      const std::vector<F3>& pt, const std::vector<F3>& pb,
                                      uint8_t mat_id, float u_tag, uint8_t ao_top, uint8_t ao_bot) {
  auto emit_side = [&](const std::vector<F3>& p, bool du_x_dv, uint8_t ao_base) {
    const size_t vb = mb.mesh.positions.size() / 3u;
    const size_t tb = mb.mesh.indices.size() / 3u;
    std::vector<uint32_t> g(static_cast<size_t>(w * h));
    for (int iv = 0; iv < h; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(std::max(1, h - 1));
      // Subtle stem-to-tip AO lift so the basal sinus stays grounded and sunlit lamina glows.
      const int ao_v = std::clamp(static_cast<int>(ao_base) - static_cast<int>((1.0f - v) * 14.0f), 175, 252);
      for (int iu = 0; iu < w; ++iu) {
        const float w_abs = std::fabs(-1.0f + 2.0f * (static_cast<float>(iu) / static_cast<float>(std::max(1, w - 1))));
        // Thin-margin & drip-tip translucency modulation fed into `eval_botanical_leaf` chlorophyll glow.
        const float u_vtx = (u_tag < 1.5f)
                                ? std::clamp(u_tag * (0.90f + 0.14f * w_abs + 0.10f * v), 0.08f, 0.98f)
                                : u_tag;
        const size_t idx = static_cast<size_t>(iv * w + iu);
        g[idx] = mb.push_vertex(p[idx], {0.0f, 1.0f, 0.0f}, mat_id, {u_vtx, v},
                                static_cast<uint8_t>(ao_v));
      }
    }
    for (int iv = 0; iv + 1 < h; ++iv) {
      for (int iu = 0; iu + 1 < w; ++iu) {
        const uint32_t a = g[static_cast<size_t>(iv * w + iu)];
        const uint32_t b = g[static_cast<size_t>(iv * w + iu + 1)];
        const uint32_t c = g[static_cast<size_t>((iv + 1) * w + iu + 1)];
        const uint32_t d = g[static_cast<size_t>((iv + 1) * w + iu)];
        if (du_x_dv) {
          mb.push_tri_idx(a, b, c);
          mb.push_tri_idx(a, c, d);
        } else {
          mb.push_tri_idx(a, d, c);
          mb.push_tri_idx(a, c, b);
        }
      }
    }
    mb.recompute_smooth_normals(vb, tb);
  };
  emit_side(pt, false, ao_top);
  emit_side(pb, true, ao_bot);

  auto edge_q = [&](size_t i0, size_t i1, float v_uv, bool rev) {
    if (rev) {
      mb.add_flat_quad(pt[i0], pt[i1], pb[i1], pb[i0], mat_id, u_tag, v_uv, ao_top);
    } else {
      mb.add_flat_quad(pt[i0], pb[i0], pb[i1], pt[i1], mat_id, u_tag, v_uv, ao_top);
    }
  };
  for (int iu = 0; iu + 1 < w; ++iu) {
    const size_t b0 = static_cast<size_t>(iu);
    const size_t t0 = static_cast<size_t>((h - 1) * w + iu);
    edge_q(b0, b0 + 1u, 0.0f, true);
    edge_q(t0, t0 + 1u, 1.0f, false);
  }
  for (int iv = 0; iv + 1 < h; ++iv) {
    const size_t l0 = static_cast<size_t>(iv * w);
    const size_t l1 = static_cast<size_t>((iv + 1) * w);
    edge_q(l0, l1, 0.5f, false);
    edge_q(l0 + static_cast<size_t>(w - 1), l1 + static_cast<size_t>(w - 1), 0.5f, true);
  }
}

/// Sculpted, cupped, midribbed watertight 3D botanical leaf blade with species-authentic contour.
inline void add_cupped_organic_leaf(ApartmentMeshBuilder& mb,
                                    const F3& stem_tip,
                                    const F3& leaf_dir,
                                    const F3& leaf_up,
                                    float length,
                                    float width,
                                    float arch_drop,
                                    float roll_rad,
                                    LeafBladeKind kind,
                                    uint8_t mat_id,
                                    float u_tag,
                                    uint8_t ao = 238u) {
  if (length < 0.016f || width < 0.008f) return;
  const F3 fwd = norm3(leaf_dir, {1.0f, 0.0f, 0.0f});
  const F3 up_n = norm3(leaf_up, {0.0f, 1.0f, 0.0f});
  const F3 ref_up = (std::fabs(dot3(fwd, up_n)) < 0.92f) ? up_n : F3{0.0f, 1.0f, 0.0f};
  const F3 side0 = norm3(cross3(ref_up, fwd), {0.0f, 0.0f, 1.0f});
  const F3 up0 = norm3(cross3(fwd, side0), {0.0f, 1.0f, 0.0f});
  const float cr = std::cos(roll_rad), sr = std::sin(roll_rad);
  const F3 side = norm3(add3(mul3(side0, cr), mul3(up0, sr)), side0);
  const F3 up = norm3(cross3(fwd, side), up0);

  const bool broad_hero = (kind == LeafBladeKind::CordateMonstera || kind == LeafBladeKind::OvateFicus);
  const int ns = broad_hero ? 10 : 8;
  const int nw = broad_hero ? 8 : 6;
  const float thickness = std::clamp(0.014f * std::min(length, width), 0.0028f, 0.0052f);

  std::vector<F3> p_top(static_cast<size_t>((ns + 1) * (nw + 1)));
  std::vector<F3> p_bot(static_cast<size_t>((ns + 1) * (nw + 1)));

  for (int is = 0; is <= ns; ++is) {
    const float s = static_cast<float>(is) / static_cast<float>(ns);
    float w_prof = 0.5f;
    float s_arch = 0.20f * length * std::sin(kPi * s) - arch_drop * s * s;
    float cup_k = 0.10f;
    float margin_wave = 0.0f;
    float basal_pull = 0.0f;
    float rib_amp = 0.0f;

    if (kind == LeafBladeKind::CordateMonstera) {
      // Broad heart-shaped basal lobes flaring quickly, scalloped Monstera lobe wave & pointed drip tip.
      const float env = std::pow(std::max(0.015f, std::sin(kPi * (0.04f + 0.90f * std::pow(s, 0.78f)))), 0.60f);
      const float scallop = 1.0f - 0.20f * std::pow(std::max(0.0f, std::sin(s * 3.5f * kPi - 0.35f)), 2.0f) *
                                   std::sin(kPi * s);
      w_prof = 0.10f + 0.90f * env * scallop;
      s_arch = 0.19f * length * std::sin(kPi * std::pow(s, 0.85f)) - arch_drop * std::pow(s, 1.85f);
      cup_k = 0.120f;
      margin_wave = 0.022f * width * std::sin(s * 4.5f * kPi);
      basal_pull = -0.12f * length * (1.0f - std::min(1.0f, s / 0.28f));
      rib_amp = 0.016f * width;
    } else if (kind == LeafBladeKind::OvateFicus) {
      // Sleek elliptical-ovate rubber-plant blade with taut upright arch, fine parallel ribbing & sharp tip.
      const float env = std::pow(std::max(0.015f, std::sin(kPi * (0.05f + 0.90f * s))), 0.66f);
      w_prof = 0.10f + 0.90f * env;
      s_arch = 0.22f * length * std::sin(kPi * s) - arch_drop * s * s * 0.90f;
      cup_k = 0.140f;
      margin_wave = 0.011f * width * std::sin(s * 3.0f * kPi);
      rib_amp = 0.010f * width;
    } else if (kind == LeafBladeKind::HerbBasil) {
      // Deeply spoon-cupped aromatic basil leaf with domed center & recurved outer margin.
      const float env = std::pow(std::max(0.02f, std::sin(kPi * (0.06f + 0.88f * s))), 0.58f);
      w_prof = 0.14f + 0.86f * env;
      s_arch = 0.26f * length * std::sin(kPi * s) - arch_drop * s * s;
      cup_k = -0.155f;  // Domed convex cup characteristic of sweet basil
      margin_wave = 0.012f * width * std::cos(s * 3.0f * kPi);
    } else if (kind == LeafBladeKind::TrailingPothos) {
      // Heart-shaped trailing ivy/pothos leaf with graceful reflex droop.
      const float env = std::pow(std::max(0.015f, std::sin(kPi * (0.05f + 0.90f * std::pow(s, 0.72f)))), 0.64f);
      w_prof = 0.11f + 0.89f * env;
      s_arch = 0.12f * length * std::sin(kPi * s) - arch_drop * std::pow(s, 1.65f);
      cup_k = 0.11f;
      basal_pull = -0.07f * length * (1.0f - std::min(1.0f, s / 0.26f));
    } else {
      // Slender lanceolate olive/eucalyptus leaf.
      const float env = std::pow(std::max(0.02f, std::sin(kPi * (0.05f + 0.90f * s))), 0.78f);
      w_prof = 0.12f + 0.88f * env;
      s_arch = 0.14f * length * std::sin(kPi * s) - arch_drop * s * s;
      cup_k = 0.12f;
    }

    const float hw = std::max(0.0024f, 0.5f * width * w_prof);
    for (int iw = 0; iw <= nw; ++iw) {
      const float w = -1.0f + 2.0f * (static_cast<float>(iw) / static_cast<float>(nw));
      const float aw = std::fabs(w);
      // Distinct central V-midrib channel + transverse lamina cup + ribbed 42-deg lateral vein corrugations!
      const float v_midrib = 0.046f * width * aw * std::sin(kPi * (0.12f + 0.78f * s));
      const float cup = cup_k * width * (w * w) * (0.35f + 0.65f * std::sin(kPi * s));
      const float lat_rib = rib_amp * std::sin((s * 5.5f - aw * 1.8f) * kTwoPi) *
                            std::sin(kPi * s) * (aw * (1.0f - 0.35f * aw));
      const float edge_ruffle = margin_wave * (w * w) * w;
      const float cordate_s = s * length + basal_pull * (aw * (1.0f - 0.35f * aw));
      // Raised underside midrib keel gives tactile profile & prevents zero-thickness degeneracy.
      const float rib_bump = 0.62f * thickness * std::exp(-w * w * 18.0f) * (1.0f - 0.65f * s);
      const float ht_top = 0.5f * thickness * (0.66f + 0.34f * (1.0f - w * w));
      const float ht_bot = ht_top + rib_bump;

      const F3 base = add3(stem_tip, add3(mul3(fwd, cordate_s),
                                          add3(mul3(side, w * hw),
                                               mul3(up, s_arch + v_midrib + cup + lat_rib + edge_ruffle))));
      const size_t idx = static_cast<size_t>(is * (nw + 1) + iw);
      p_top[idx] = add3(base, mul3(up, ht_top));
      p_bot[idx] = sub3(base, mul3(up, ht_bot));
    }
  }

  const uint8_t ao_bot = static_cast<uint8_t>(ao > 24u ? ao - 24u : ao);
  emit_watertight_leaf_grid(mb, nw + 1, ns + 1, p_top, p_bot, mat_id, u_tag, ao, ao_bot);
}

/// Smooth 5-point cubic Bezier arched living petiole stem from soil crown to leaf base.
inline F3 add_arched_petiole(ApartmentMeshBuilder& mb,
                             const F3& soil_root,
                             const F3& tip,
                             float bow_out_m,
                             float arch_lift_m,
                             float r_base,
                             float r_tip,
                             float u_stem_tone = 0.19f,
                             uint8_t ao = 216u) {
  const F3 d = sub3(tip, soil_root);
  const float horiz = std::hypot(d[0], d[2]);
  const F3 hdir = (horiz > 1e-4f) ? F3{d[0] / horiz, 0.0f, d[2] / horiz} : F3{1.0f, 0.0f, 0.0f};
  // Control points: rise steeply from crown, then arch gracefully outward toward the leaf sinus.
  const F3 c1{soil_root[0] + d[0] * 0.14f + hdir[0] * (bow_out_m * 0.20f),
              soil_root[1] + d[1] * 0.56f + arch_lift_m,
              soil_root[2] + d[2] * 0.14f + hdir[2] * (bow_out_m * 0.20f)};
  const F3 c2{soil_root[0] + d[0] * 0.72f + hdir[0] * bow_out_m,
              soil_root[1] + d[1] * 1.04f + arch_lift_m * 0.55f,
              soil_root[2] + d[2] * 0.72f + hdir[2] * bow_out_m};
  auto bez = [&](float t) -> F3 {
    const float u = 1.0f - t;
    const float b0 = u * u * u;
    const float b1 = 3.0f * u * u * t;
    const float b2 = 3.0f * u * t * t;
    const float b3 = t * t * t;
    return {b0 * soil_root[0] + b1 * c1[0] + b2 * c2[0] + b3 * tip[0],
            b0 * soil_root[1] + b1 * c1[1] + b2 * c2[1] + b3 * tip[1],
            b0 * soil_root[2] + b1 * c1[2] + b2 * c2[2] + b3 * tip[2]};
  };
  const std::vector<F3> pts{bez(0.0f), bez(0.26f), bez(0.54f), bez(0.80f), tip};
  const std::vector<float> rads{
      std::max(0.0022f, r_base),
      std::max(0.0020f, r_base * 0.84f + r_tip * 0.16f),
      std::max(0.0018f, r_base * 0.58f + r_tip * 0.42f),
      std::max(0.0017f, r_base * 0.26f + r_tip * 0.74f),
      std::max(0.0016f, r_tip),
  };
  mb.add_tapered_tube_path(pts, rads, 8, apartment_mat::kBotanicalLeaf, u_stem_tone, ao);
  return norm3(sub3(tip, pts[3]), {hdir[0], 0.25f, hdir[2]});
}

/// Lathe-turned terracotta/ceramic planter with thick rolled rim, subtle decorative groove,
/// matching saucer (when `add_saucer`), and organically domed dark potting soil mound.
inline float append_planter_vessel_with_soil(ApartmentMeshBuilder& mb,
                                             float cx,
                                             float base_y,
                                             float cz,
                                             float r_bot,
                                             float r_top,
                                             float pot_h,
                                             uint8_t pot_mat_id,
                                             float pot_u,
                                             bool add_saucer) {
  using namespace apartment_mat;
  float y0 = base_y;
  if (add_saucer) {
    const float sh = std::clamp(pot_h * 0.12f, 0.016f, 0.032f);
    const float sr0 = r_bot * 1.06f, sr1 = r_bot * 1.24f;
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{base_y, 0.0f, 0.0f}, {base_y, sr0, sr0}, {base_y + sh, sr1, sr1},
         {base_y + sh, sr1 - 0.008f, sr1 - 0.008f}, {base_y + 0.008f, sr0 - 0.006f, sr0 - 0.006f},
         {base_y + 0.008f, 0.0f, 0.0f}},
        24, pot_mat_id, pot_u * 0.94f, 224u);
    y0 = base_y + 0.007f;
  }

  const float rim_h = std::clamp(pot_h * 0.14f, 0.018f, 0.044f);
  const float r_rim = r_top + std::clamp(r_top * 0.075f, 0.006f, 0.016f);
  const float wall_t = std::clamp(r_top * 0.105f, 0.008f, 0.019f);
  const float r_in = std::max(0.016f, r_top - wall_t);
  const float soil_y = y0 + pot_h - std::clamp(pot_h * 0.13f, 0.016f, 0.042f);

  // Tapered wheel-thrown terracotta/ceramic vessel with tactile horizontal ribs, rolled rim & hollow cavity.
  const float r_mid1 = r_bot + (r_top - r_bot) * 0.48f;
  const float r_mid2 = r_bot + (r_top - r_bot) * 0.74f;
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y0, 0.0f, 0.0f},
       {y0, r_bot, r_bot},
       {y0 + pot_h * 0.30f, r_mid1 * 0.985f, r_mid1 * 0.985f},
       {y0 + pot_h * 0.34f, r_mid1 * 1.012f, r_mid1 * 1.012f},
       {y0 + pot_h * 0.56f, r_mid2 * 0.988f, r_mid2 * 0.988f},
       {y0 + pot_h * 0.62f, r_mid2 * 1.010f, r_mid2 * 1.010f},
       {y0 + pot_h - rim_h, r_top * 0.975f, r_top * 0.975f},
       {y0 + pot_h - rim_h * 0.85f, r_rim, r_rim},
       {y0 + pot_h - rim_h * 0.15f, r_rim * 1.005f, r_rim * 1.005f},
       {y0 + pot_h, r_rim * 0.96f, r_rim * 0.96f},
       {y0 + pot_h, r_in, r_in},
       {soil_y - 0.010f, r_in * 0.95f, r_in * 0.95f},
       {soil_y - 0.010f, 0.0f, 0.0f}},
      28, pot_mat_id, pot_u, 236u);

  // Domed rich dark organic potting soil mound + pine-bark mulch chips & pale perlite mineral flecks.
  const float dome_h = std::clamp(pot_h * 0.075f, 0.008f, 0.024f);
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{soil_y - 0.012f, 0.0f, 0.0f},
       {soil_y - 0.012f, r_in * 0.94f, r_in * 0.94f},
       {soil_y, r_in * 0.93f, r_in * 0.93f},
       {soil_y + dome_h * 0.65f, r_in * 0.58f, r_in * 0.58f},
       {soil_y + dome_h, r_in * 0.22f, r_in * 0.22f},
       {soil_y + dome_h, 0.0f, 0.0f}},
      20, kTurnedOakWood, 0.08f, 178u);
  for (int m = 0; m < 7; ++m) {
    const float a = static_cast<float>(m) * 0.8976f + 0.35f;
    const float mr = r_in * (0.24f + 0.44f * static_cast<float>(m % 3) * 0.5f);
    const float pr = std::clamp(r_in * 0.13f, 0.007f, 0.021f);
    mb.add_ellipsoid({cx + mr * std::cos(a), soil_y + dome_h * 0.34f, cz + mr * std::sin(a)},
                     pr, pr * 0.46f, pr * 0.82f, 5, 8, kTurnedOakWood, 0.09f, 172u);
  }
  for (int p = 0; p < 5; ++p) {
    const float a = static_cast<float>(p) * 1.2566f + 0.92f;
    const float mr = r_in * (0.30f + 0.38f * static_cast<float>(p % 2));
    const float gr = std::clamp(r_in * 0.045f, 0.0032f, 0.0068f);
    mb.add_ellipsoid({cx + mr * std::cos(a), soil_y + dome_h * 0.42f, cz + mr * std::sin(a)},
                     gr, gr * 0.65f, gr * 0.85f, 4, 6, kWallPlasterFine, 0.90f, 226u);
  }
  return soil_y + dome_h * 0.55f;
}

/// Lush 3-tier potted Monstera / Ficus architectural floor or tabletop plant
/// with arched living green petioles, dense rim-hugging lower skirt leaves, broad cupped
/// midribbed cordate/ovate canopy leaves, and unfurling young emerald shoots.
inline void append_lush_monstera_ficus_plant(ApartmentMeshBuilder& mb,
                                             float cx,
                                             float base_y,
                                             float cz,
                                             float scale,
                                             bool on_oak_stand,
                                             uint8_t pot_mat_id) {
  using namespace apartment_mat;
  const float s = std::clamp(scale, 0.24f, 1.45f);
  float pot_y0 = base_y;
  if (on_oak_stand) {
    pot_y0 = base_y + 0.105f * s;
    for (int i = 0; i < 3; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / 3.0f + 0.35f;
      const float c = std::cos(th), sn = std::sin(th);
      mb.add_tapered_tube_path({{cx + 0.195f * s * c, base_y, cz + 0.195f * s * sn},
                                {cx + 0.172f * s * c, base_y + 0.255f * s, cz + 0.172f * s * sn}},
                               {0.013f * s, 0.0165f * s}, 10, kTurnedOakWood, 0.58f, 224u);
      mb.add_tube_path({{cx, pot_y0 - 0.010f * s, cz},
                        {cx + 0.178f * s * c, pot_y0 - 0.010f * s, cz + 0.178f * s * sn}},
                       0.012f * s, 8, kTurnedOakWood, 0.56f, 222u);
    }
  }

  const float pot_h = 0.33f * s;
  const float soil_y = append_planter_vessel_with_soil(
      mb, cx, pot_y0, cz, 0.122f * s, 0.178f * s, pot_h, pot_mat_id,
      (pot_mat_id == kTerracottaPot) ? 0.54f : 0.86f, !on_oak_stand);

  // Subtle central woody/green rhizome clump + slender aerial roots curving organically into the soil.
  mb.add_vertical_frustum(cx, cz, soil_y - 0.010f * s, soil_y + 0.068f * s,
                          0.036f * s, 0.024f * s, 12, kBotanicalLeaf, 0.14f, 198u);
  if (s >= 0.45f) {
    for (int ar = 0; ar < 3; ++ar) {
      const float az = static_cast<float>(ar) * 2.0944f + 0.72f;
      const float ca = std::cos(az), sa = std::sin(az);
      mb.add_tapered_tube_path(
          {{cx + 0.022f * s * ca, soil_y + 0.052f * s, cz + 0.022f * s * sa},
           {cx + 0.064f * s * ca, soil_y + 0.032f * s, cz + 0.064f * s * sa},
           {cx + 0.092f * s * ca, soil_y - 0.006f * s, cz + 0.092f * s * sa}},
          {0.0042f * s, 0.0034f * s, 0.0026f * s}, 6, kTurnedOakWood, 0.24f, 206u);
    }
    // Two slender unfurling juvenile chartreuse Monstera/Ficus spear shoots rising from the crown.
    for (int sp = 0; sp < 2; ++sp) {
      const float az = 1.15f + static_cast<float>(sp) * 3.10f;
      const float ca = std::cos(az), sa = std::sin(az);
      const float sh_h = (0.28f + 0.08f * static_cast<float>(sp)) * s;
      const F3 base_s{cx + 0.016f * s * ca, soil_y + 0.030f * s, cz + 0.016f * s * sa};
      const F3 mid_s{cx + 0.036f * s * ca, soil_y + sh_h * 0.65f, cz + 0.036f * s * sa};
      const F3 tip_s{cx + 0.048f * s * ca, soil_y + sh_h, cz + 0.048f * s * sa};
      mb.add_tapered_tube_path({base_s, mid_s, tip_s},
                               {0.0062f * s, 0.0085f * s, 0.0026f * s}, 8,
                               kBotanicalLeaf, 0.80f + 0.06f * static_cast<float>(sp), 246u);
    }
  }

  const bool compact = (s < 0.55f);
  const float golden = 2.3999632f;

  // Tier 1: Lower rim-clothing skirt leaves (prevents bare-stick silhouette above the terracotta rim,
  // kept within a crisp ~0.285 * s corner-safe horizontal envelope so corner walls are never clipped).
  const int n_lower = compact ? 5 : 8;
  for (int i = 0; i < n_lower; ++i) {
    const float az = static_cast<float>(i) * (kTwoPi / static_cast<float>(n_lower)) + 0.24f;
    const float ca = std::cos(az), sa = std::sin(az);
    const float reach = (0.105f + 0.032f * static_cast<float>(i % 3)) * s;
    const float h = (0.120f + 0.048f * static_cast<float>((i * 2) % 3)) * s;
    const F3 root{cx + 0.024f * s * ca, soil_y - 0.004f * s, cz + 0.024f * s * sa};
    const F3 tip{cx + reach * ca, soil_y + h, cz + reach * sa};
    const F3 tang = add_arched_petiole(mb, root, tip, 0.032f * s, 0.048f * s,
                                       0.0070f * s, 0.0040f * s, 0.16f, 208u);
    const F3 ldir = norm3({ca * 0.88f + tang[0] * 0.16f, 0.10f + 0.12f * static_cast<float>(i % 2),
                           sa * 0.88f + tang[2] * 0.16f});
    const float roll = ((i % 2 == 0) ? 1.0f : -1.0f) * (0.14f + 0.08f * static_cast<float>(i % 3));
    add_cupped_organic_leaf(mb, tip, ldir, {0.0f, 1.0f, 0.0f},
                            (0.165f + 0.024f * static_cast<float>(i % 3)) * s,
                            (0.128f + 0.018f * static_cast<float>(i % 2)) * s,
                            0.068f * s, roll,
                            compact ? LeafBladeKind::OvateFicus : LeafBladeKind::CordateMonstera,
                            kBotanicalLeaf, 0.22f + 0.08f * static_cast<float>(i % 3), 226u);
  }

  // Tier 2: Full mid-crown sculptural broad foliage catching directional window light.
  const int n_mid = compact ? 6 : 10;
  for (int i = 0; i < n_mid; ++i) {
    const float az = static_cast<float>(i) * golden + 0.58f;
    const float ca = std::cos(az), sa = std::sin(az);
    const float reach = (0.115f + 0.048f * static_cast<float>(i % 4) * 0.33f) * s;
    const float h = (0.275f + 0.072f * static_cast<float>(i % 4)) * s;
    const F3 root{cx + 0.020f * s * ca, soil_y + 0.008f * s, cz + 0.020f * s * sa};
    const F3 tip{cx + reach * ca, soil_y + h, cz + reach * sa};
    const F3 tang = add_arched_petiole(mb, root, tip, 0.040f * s, 0.078f * s,
                                       0.0082f * s, 0.0044f * s, 0.20f, 216u);
    const F3 ldir = norm3({ca * 0.78f + tang[0] * 0.18f, 0.36f - 0.08f * static_cast<float>(i % 3),
                           sa * 0.78f + tang[2] * 0.18f});
    const float roll = ((i % 2 == 0) ? -1.0f : 1.0f) * (0.16f + 0.07f * static_cast<float>(i % 3));
    const LeafBladeKind bkind = (compact || (i % 3 == 2)) ? LeafBladeKind::OvateFicus : LeafBladeKind::CordateMonstera;
    add_cupped_organic_leaf(mb, tip, ldir, {0.0f, 1.0f, 0.0f},
                            (0.200f + 0.028f * static_cast<float>(i % 3)) * s,
                            (0.156f + 0.022f * static_cast<float>((i + 1) % 3)) * s,
                            0.086f * s, roll, bkind,
                            kBotanicalLeaf, 0.42f + 0.08f * static_cast<float>(i % 4), 240u);
  }

  // Tier 3: Upper hero arching crest & vibrant younger emerald shoots.
  const int n_top = compact ? 4 : 6;
  for (int i = 0; i < n_top; ++i) {
    const float az = static_cast<float>(i) * golden + 1.42f;
    const float ca = std::cos(az), sa = std::sin(az);
    const float reach = (0.068f + 0.048f * static_cast<float>(i % 3) * 0.5f) * s;
    const float h = (0.50f + 0.078f * static_cast<float>(i % 3)) * s;
    const F3 root{cx + 0.012f * s * ca, soil_y + 0.020f * s, cz + 0.012f * s * sa};
    const F3 tip{cx + reach * ca, soil_y + h, cz + reach * sa};
    (void)add_arched_petiole(mb, root, tip, 0.028f * s, 0.088f * s,
                             0.0072f * s, 0.0038f * s, 0.24f, 222u);
    const F3 ldir = norm3({ca * 0.68f, 0.48f - 0.09f * static_cast<float>(i % 3), sa * 0.68f});
    const float roll = ((i % 2 == 0) ? 1.0f : -1.0f) * 0.14f;
    add_cupped_organic_leaf(mb, tip, ldir, {0.0f, 1.0f, 0.0f},
                            (0.185f + 0.022f * static_cast<float>(i % 2)) * s,
                            (0.142f + 0.016f * static_cast<float>(i % 2)) * s,
                            0.068f * s, roll,
                            (i % 2 == 0) ? LeafBladeKind::CordateMonstera : LeafBladeKind::OvateFicus,
                            kBotanicalLeaf, 0.64f + 0.08f * static_cast<float>(i % 3), 246u);
  }
}

/// Lush dense Mediterranean culinary herb pot (sweet basil & rosemary clumps in terracotta/porcelain).
inline void append_lush_kitchen_herb_pot(ApartmentMeshBuilder& mb,
                                         float cx,
                                         float base_y,
                                         float cz,
                                         float scale,
                                         uint8_t pot_mat_id,
                                         bool add_saucer = true) {
  using namespace apartment_mat;
  const float s = std::clamp(scale, 0.45f, 1.40f);
  const float soil_y = append_planter_vessel_with_soil(
      mb, cx, base_y, cz, 0.046f * s, 0.066f * s, 0.122f * s, pot_mat_id,
      (pot_mat_id == kTerracottaPot) ? 0.54f : 0.88f, add_saucer);

  const int n_stems = (s < 0.72f) ? 8 : 12;
  const float golden = 2.3999632f;
  for (int i = 0; i < n_stems; ++i) {
    const float az = static_cast<float>(i) * golden + 0.30f;
    const float ca = std::cos(az), sa = std::sin(az);
    const bool outer = (i >= n_stems / 3);
    const float rad = (outer ? (0.042f + 0.024f * static_cast<float>(i % 3) * 0.5f)
                             : (0.014f + 0.012f * static_cast<float>(i % 2))) * s;
    const float h = (outer ? (0.062f + 0.036f * static_cast<float>(i % 3))
                           : (0.102f + 0.028f * static_cast<float>(i % 3))) * s;
    const F3 root{cx + 0.014f * s * ca, soil_y - 0.004f * s, cz + 0.014f * s * sa};
    const F3 tip{cx + rad * ca, soil_y + h, cz + rad * sa};
    (void)add_arched_petiole(mb, root, tip, 0.016f * s, 0.022f * s,
                             0.0030f * s, 0.0018f * s, 0.22f, 218u);

    // Opposite leaf pair midway along the stem + crowning terminal basil leaf.
    const F3 mid{0.42f * root[0] + 0.58f * tip[0], 0.42f * root[1] + 0.58f * tip[1] + 0.010f * s,
                 0.42f * root[2] + 0.58f * tip[2]};
    for (float sg : {-1.0f, 1.0f}) {
      const float laz = az + sg * 0.78f;
      const F3 ldir = norm3({std::cos(laz) * 0.88f, 0.34f, std::sin(laz) * 0.88f});
      add_cupped_organic_leaf(mb, mid, ldir, {0.0f, 1.0f, 0.0f},
                              0.044f * s, 0.032f * s, 0.011f * s, sg * 0.18f,
                              LeafBladeKind::HerbBasil, kBotanicalLeaf,
                              0.44f + 0.10f * static_cast<float>((i + (sg > 0.0f ? 1 : 0)) % 3), 236u);
    }
    const F3 tdir = norm3({ca * 0.76f, 0.52f, sa * 0.76f});
    add_cupped_organic_leaf(mb, tip, tdir, {0.0f, 1.0f, 0.0f},
                            0.052f * s, 0.038f * s, 0.013f * s, 0.08f,
                            LeafBladeKind::HerbBasil, kBotanicalLeaf,
                            0.60f + 0.08f * static_cast<float>(i % 3), 244u);
  }
}

/// Lush cascading Pothos / trailing ivy planter for high oak bookcase shelves.
/// `trail_dir` is the horizontal outward unit direction (e.g. `{-1, 0, 0}` off East bookcase).
inline void append_lush_trailing_shelf_plant(ApartmentMeshBuilder& mb,
                                             float cx,
                                             float shelf_y,
                                             float cz,
                                             const F3& trail_dir,
                                             float scale = 1.0f,
                                             uint8_t pot_mat_id = apartment_mat::kTerracottaPot) {
  using namespace apartment_mat;
  const float s = std::clamp(scale, 0.55f, 1.30f);
  const F3 fwd = norm3({trail_dir[0], 0.0f, trail_dir[2]}, {-1.0f, 0.0f, 0.0f});
  const F3 side = norm3(cross3({0.0f, 1.0f, 0.0f}, fwd), {0.0f, 0.0f, 1.0f});
  const float soil_y = append_planter_vessel_with_soil(
      mb, cx, shelf_y, cz, 0.062f * s, 0.086f * s, 0.148f * s, pot_mat_id,
      (pot_mat_id == kTerracottaPot) ? 0.54f : 0.86f, false);

  // Full upper crown rosettes inside the terracotta rim so the pot looks abundantly rooted.
  for (int i = 0; i < 8; ++i) {
    const float az = static_cast<float>(i) * (kTwoPi / 8.0f) + 0.30f;
    const float ca = std::cos(az), sa = std::sin(az);
    const F3 root{cx + 0.018f * s * ca, soil_y - 0.004f * s, cz + 0.018f * s * sa};
    const F3 tip{cx + 0.072f * s * ca, soil_y + (0.055f + 0.032f * static_cast<float>(i % 3)) * s,
                 cz + 0.072f * s * sa};
    (void)add_arched_petiole(mb, root, tip, 0.018f * s, 0.025f * s,
                             0.0034f * s, 0.0020f * s, 0.20f, 218u);
    add_cupped_organic_leaf(mb, tip, norm3({ca * 0.86f, 0.36f, sa * 0.86f}), {0.0f, 1.0f, 0.0f},
                            0.076f * s, 0.056f * s, 0.020f * s, 0.12f,
                            LeafBladeKind::TrailingPothos, kBotanicalLeaf,
                            0.44f + 0.09f * static_cast<float>(i % 3), 238u);
  }

  // Seven organically undulating cascading vines draping gracefully below the oak shelf.
  for (int tr = 0; tr < 7; ++tr) {
    const float lateral = (-0.21f + 0.070f * static_cast<float>(tr)) * s;
    const float drop = (0.20f + 0.115f * static_cast<float>((tr * 2 + 1) % 4)) * s;
    const float sway = ((tr % 2 == 0) ? 1.0f : -1.0f) * 0.032f * s;
    const F3 p0 = add3({cx, soil_y + 0.010f * s, cz}, add3(mul3(fwd, 0.035f * s), mul3(side, lateral * 0.22f)));
    const F3 p1 = add3({cx, shelf_y + 0.165f * s, cz}, add3(mul3(fwd, 0.125f * s), mul3(side, lateral * 0.50f)));
    const F3 p2 = add3({cx, shelf_y + 0.025f * s, cz}, add3(mul3(fwd, 0.205f * s), mul3(side, lateral * 0.78f + sway)));
    const F3 p3 = add3({cx, shelf_y - drop * 0.55f, cz}, add3(mul3(fwd, 0.228f * s), mul3(side, lateral * 0.94f - sway * 0.6f)));
    const F3 p4 = add3({cx, shelf_y - drop, cz}, add3(mul3(fwd, 0.236f * s), mul3(side, lateral + sway * 0.4f)));
    mb.add_tapered_tube_path({p0, p1, p2, p3, p4},
                             {0.0038f * s, 0.0032f * s, 0.0028f * s, 0.0023f * s, 0.0018f * s},
                             6, kBotanicalLeaf, 0.20f, 222u);

    const std::array<F3, 4> nodes{
        add3(mul3(p1, 0.35f), mul3(p2, 0.65f)),
        add3(mul3(p2, 0.50f), mul3(p3, 0.50f)),
        add3(mul3(p3, 0.42f), mul3(p4, 0.58f)),
        p4,
    };
    for (int lf = 0; lf < 4; ++lf) {
      const float sg = ((lf + tr) % 2 == 0) ? 1.0f : -1.0f;
      const F3 ldir = norm3(add3(add3(mul3(fwd, 0.72f), mul3(side, sg * 0.46f)), {0.0f, -0.52f, 0.0f}));
      const float lf_sc = (1.0f - 0.12f * static_cast<float>(lf)) * s;
      add_cupped_organic_leaf(mb, nodes[static_cast<size_t>(lf)], ldir, {0.0f, 1.0f, 0.0f},
                              0.088f * lf_sc, 0.062f * lf_sc, 0.022f * lf_sc, sg * 0.22f,
                              LeafBladeKind::TrailingPothos, kBotanicalLeaf,
                              0.40f + 0.10f * static_cast<float>(lf), 240u);
    }
  }
}

/// Sculptural arched olive / eucalyptus botanical branches arranged in a tabletop ceramic vase.
inline void append_vase_botanical_branches(ApartmentMeshBuilder& mb,
                                           float cx,
                                           float vase_neck_y,
                                           float cz,
                                           float scale = 1.0f) {
  using namespace apartment_mat;
  const float s = std::clamp(scale, 0.5f, 1.5f);
  for (int b = 0; b < 5; ++b) {
    const float az = 0.42f + static_cast<float>(b) * 1.2566f;
    const float ca = std::cos(az), sa = std::sin(az);
    const float reach = (0.085f + 0.032f * static_cast<float>(b % 3)) * s;
    const float h = (0.165f + 0.048f * static_cast<float>(b % 3)) * s;
    const F3 p0{cx + 0.006f * s * ca, vase_neck_y - 0.045f * s, cz + 0.006f * s * sa};
    const F3 p1{cx + reach * 0.42f * ca, vase_neck_y + h * 0.54f, cz + reach * 0.42f * sa};
    const F3 p2{cx + reach * ca, vase_neck_y + h, cz + reach * sa};
    mb.add_tapered_tube_path({p0, p1, p2}, {0.0036f * s, 0.0026f * s, 0.0018f * s},
                             6, kBotanicalLeaf, 0.18f, 222u);
    for (int lf = 0; lf < 3; ++lf) {
      const float t = 0.46f + 0.27f * static_cast<float>(lf);
      const F3 anc{p0[0] + (p2[0] - p0[0]) * t + (p1[0] - 0.5f * (p0[0] + p2[0])) * (4.0f * t * (1.0f - t) * 0.45f),
                   p0[1] + (p2[1] - p0[1]) * t + (p1[1] - 0.5f * (p0[1] + p2[1])) * (4.0f * t * (1.0f - t) * 0.45f),
                   p0[2] + (p2[2] - p0[2]) * t + (p1[2] - 0.5f * (p0[2] + p2[2])) * (4.0f * t * (1.0f - t) * 0.45f)};
      const float laz = az + ((lf % 2 == 0) ? 0.58f : -0.58f);
      const F3 ldir = norm3({std::cos(laz) * 0.84f, 0.42f - 0.10f * static_cast<float>(lf), std::sin(laz) * 0.84f});
      add_cupped_organic_leaf(mb, anc, ldir, {0.0f, 1.0f, 0.0f},
                              (0.072f - 0.008f * static_cast<float>(lf)) * s,
                              (0.036f - 0.004f * static_cast<float>(lf)) * s,
                              0.016f * s, ((lf % 2 == 0) ? 0.18f : -0.18f),
                              LeafBladeKind::OliveLance, kBotanicalLeaf,
                              0.46f + 0.10f * static_cast<float>(lf), 240u);
    }
  }
}

/// Sculptural watertight Mediterranean terracotta balcony trough planter populated with
/// aromatic flowering lavender spikes and silver-green olive branches (`open_edges == 0`).
/// `variant == 0`: lavender-dominant tuft with central olive sprig;
/// `variant == 1`: sculpted miniature Mediterranean olive crown flanked by lavender tufts.
inline void append_mediterranean_balcony_planter(ApartmentMeshBuilder& mb,
                                                 float cx,
                                                 float base_y,
                                                 float cz,
                                                 float depth_x,
                                                 float length_z,
                                                 float pot_h,
                                                 int variant = 0) {
  using namespace apartment_mat;
  const float hx = 0.5f * std::max(0.12f, depth_x);
  const float hz = 0.5f * std::max(0.24f, length_z);
  const float h = std::max(0.14f, pot_h);
  const float rim_h = std::clamp(h * 0.16f, 0.022f, 0.034f);
  const float wall_t = 0.018f;
  const float soil_y = base_y + h - 0.020f;

  // Tapered ribbed terracotta trough body + rolled collar rim rails + recessed organic soil bed.
  mb.add_rounded_box(cx - hx * 0.84f, base_y, cz - hz * 0.88f,
                     cx + hx * 0.84f, base_y + h * 0.34f, cz + hz * 0.88f,
                     0.026f, 0.006f, 3, kTerracottaPot, 0.50f, 226u);
  mb.add_rounded_box(cx - hx * 0.94f, base_y + h * 0.31f, cz - hz * 0.95f,
                     cx + hx * 0.94f, base_y + h - rim_h + 0.004f, cz + hz * 0.95f,
                     0.028f, 0.006f, 3, kTerracottaPot, 0.54f, 236u);
  // Subtle horizontal potter's clay decorative rib bands.
  for (float rf : {0.48f, 0.66f}) {
    const float ry = base_y + h * rf;
    mb.add_rounded_box(cx - hx * 0.965f, ry, cz - hz * 0.968f,
                       cx + hx * 0.965f, ry + 0.009f, cz + hz * 0.968f,
                       0.028f, 0.0025f, 2, kTerracottaPot, 0.58f, 240u);
  }
  // Thick rolled terracotta perimeter collar forming a crisp recessed rim cavity.
  const float rx_out = hx + 0.008f;
  const float rz_out = hz + 0.008f;
  const float rx_in = std::max(0.03f, hx - wall_t);
  const float rz_in = std::max(0.06f, hz - wall_t);
  const float ry0 = base_y + h - rim_h;
  const float ry1 = base_y + h;
  mb.add_rounded_box(cx - rx_out, ry0, cz - rz_out, cx + rx_out, ry1, cz - rz_in, 0.006f, 0.003f, 2, kTerracottaPot, 0.56f, 242u);
  mb.add_rounded_box(cx - rx_out, ry0, cz + rz_in, cx + rx_out, ry1, cz + rz_out, 0.006f, 0.003f, 2, kTerracottaPot, 0.56f, 242u);
  mb.add_rounded_box(cx - rx_out, ry0, cz - rz_in, cx - rx_in, ry1, cz + rz_in, 0.005f, 0.0025f, 2, kTerracottaPot, 0.56f, 242u);
  mb.add_rounded_box(cx + rx_in, ry0, cz - rz_in, cx + rx_out, ry1, cz + rz_in, 0.005f, 0.0025f, 2, kTerracottaPot, 0.56f, 242u);
  // Dark organic soil bed + textured bark mulch pebbles tucked inside the terracotta trough.
  mb.add_rounded_box(cx - rx_in + 0.002f, ry0 - 0.006f, cz - rz_in + 0.002f,
                     cx + rx_in - 0.002f, soil_y, cz + rz_in - 0.002f,
                     0.012f, 0.004f, 2, kTurnedOakWood, 0.08f, 178u);
  for (int m = 0; m < 6; ++m) {
    const float fz = -0.72f + 0.288f * static_cast<float>(m);
    const float fx = ((m % 2 == 0) ? 1.0f : -1.0f) * 0.34f;
    mb.add_ellipsoid({cx + fx * rx_in, soil_y + 0.004f, cz + fz * rz_in},
                     0.015f, 0.007f, 0.018f, 4, 8, kTurnedOakWood, 0.10f, 174u);
  }

  auto add_lavender_tuft = [&](float tx, float tz, int n_stalks, float h_scale, float seed_ph) {
    const float golden = 2.3999632f;
    // Basal fountain of narrow Mediterranean silver-green lavender foliage blades.
    for (int lf = 0; lf < 8; ++lf) {
      const float az = static_cast<float>(lf) * (kTwoPi / 8.0f) + seed_ph;
      const float ca = std::cos(az), sa = std::sin(az);
      const F3 base{tx + 0.012f * ca, soil_y - 0.002f, tz + 0.012f * sa};
      const F3 ldir = norm3({ca * 0.84f, 0.54f + 0.12f * static_cast<float>(lf % 2), sa * 0.84f});
      add_cupped_organic_leaf(mb, base, ldir, {0.0f, 1.0f, 0.0f},
                              0.092f * h_scale, 0.024f * h_scale, 0.022f * h_scale,
                              ((lf % 2 == 0) ? 0.14f : -0.14f), LeafBladeKind::OliveLance,
                              kBotanicalLeaf, 0.28f + 0.10f * static_cast<float>(lf % 3), 232u);
    }
    // Slender arching lavender stems topped with multi-whorl sculptural flowering spikes.
    for (int st = 0; st < n_stalks; ++st) {
      const float az = static_cast<float>(st) * golden + seed_ph;
      const float ca = std::cos(az), sa = std::sin(az);
      const float spread = (0.028f + 0.044f * (static_cast<float>(st % 4) / 3.0f)) * h_scale;
      const float sh = (0.195f + 0.072f * (static_cast<float>((st * 2 + 1) % 4) / 3.0f)) * h_scale;
      const F3 p0{tx + 0.010f * ca, soil_y - 0.004f, tz + 0.010f * sa};
      const F3 p1{tx + spread * 0.44f * ca, soil_y + sh * 0.54f, tz + spread * 0.44f * sa};
      const F3 p2{tx + spread * ca, soil_y + sh, tz + spread * sa};
      mb.add_tapered_tube_path({p0, p1, p2}, {0.0030f, 0.0024f, 0.0017f}, 6, kBotanicalLeaf, 0.24f, 222u);
      const F3 sdir = norm3(sub3(p2, p1), {0.0f, 1.0f, 0.0f});
      // Five staggered floral whorls forming an authentic tapering Mediterranean lavender spike.
      for (int wh = 0; wh < 5; ++wh) {
        const float wt = static_cast<float>(wh) / 4.0f;
        const F3 wc = add3(p2, mul3(sdir, -0.048f * h_scale + wt * 0.068f * h_scale));
        const float wr = (0.0115f - 0.0032f * wt) * h_scale;
        const bool is_calyx = ((wh + st) % 2 == 0);
        mb.add_ellipsoid(wc, wr, wr * 1.45f, wr, 5, 8,
                         is_calyx ? kPebbledGymVinyl : kBotanicalLeaf,
                         is_calyx ? 0.14f : (2.74f + 0.05f * static_cast<float>(wh % 3)),
                         is_calyx ? 236u : 244u);
      }
    }
  };

  auto add_olive_bush = [&](float ox, float oz, int n_boughs, float h_scale, float seed_ph) {
    const float golden = 2.3999632f;
    // Gnarled woody olive crown trunk rooted in the dark soil bed.
    mb.add_tapered_tube_path({{ox, soil_y - 0.008f, oz},
                              {ox + 0.008f * std::cos(seed_ph), soil_y + 0.075f * h_scale, oz + 0.008f * std::sin(seed_ph)},
                              {ox - 0.006f * std::cos(seed_ph), soil_y + 0.145f * h_scale, oz + 0.006f * std::sin(seed_ph)}},
                             {0.0115f * h_scale, 0.0092f * h_scale, 0.0070f * h_scale}, 8, kTurnedOakWood, 0.26f, 224u);
    for (int b = 0; b < n_boughs; ++b) {
      const float az = static_cast<float>(b) * golden + seed_ph;
      const float ca = std::cos(az), sa = std::sin(az);
      const float base_h = (0.068f + 0.072f * (static_cast<float>(b % 3) / 2.0f)) * h_scale;
      const float reach = (0.065f + 0.048f * (static_cast<float>((b + 1) % 3) / 2.0f)) * h_scale;
      const float rise = (0.140f + 0.078f * (static_cast<float>(b % 4) / 3.0f)) * h_scale;
      const F3 b0{ox + 0.004f * ca, soil_y + base_h, oz + 0.004f * sa};
      const F3 b1{ox + reach * 0.52f * ca, soil_y + base_h + rise * 0.58f, oz + reach * 0.52f * sa};
      const F3 b2{ox + reach * ca, soil_y + base_h + rise, oz + reach * sa};
      mb.add_tapered_tube_path({b0, b1, b2}, {0.0048f * h_scale, 0.0034f * h_scale, 0.0020f * h_scale},
                               6, kTurnedOakWood, 0.28f, 226u);
      for (int node = 0; node < 3; ++node) {
        const float f = 0.36f + 0.28f * static_cast<float>(node);
        const F3 anc{b0[0] + (b2[0] - b0[0]) * f, b0[1] + (b2[1] - b0[1]) * f + 0.008f * std::sin(f * kPi),
                     b0[2] + (b2[2] - b0[2]) * f};
        for (float sg : {-1.0f, 1.0f}) {
          const float laz = az + sg * (0.95f - 0.14f * static_cast<float>(node));
          const F3 ldir = norm3({std::cos(laz) * 0.84f, 0.44f - 0.08f * static_cast<float>(node), std::sin(laz) * 0.84f});
          add_cupped_organic_leaf(mb, anc, ldir, {0.0f, 1.0f, 0.0f},
                                  (0.068f - 0.008f * static_cast<float>(node)) * h_scale,
                                  (0.025f - 0.003f * static_cast<float>(node)) * h_scale,
                                  0.012f * h_scale, sg * 0.18f, LeafBladeKind::OliveLance,
                                  kBotanicalLeaf, 0.34f + 0.12f * static_cast<float>((b + node) % 3), 240u);
        }
      }
      const F3 tdir = norm3({ca * 0.72f, 0.68f, sa * 0.72f});
      add_cupped_organic_leaf(mb, b2, tdir, {0.0f, 1.0f, 0.0f},
                              0.056f * h_scale, 0.021f * h_scale, 0.010f * h_scale, 0.06f,
                              LeafBladeKind::OliveLance, kBotanicalLeaf, 0.58f, 244u);
    }
  };

  if (variant == 0) {
    // Lavender-dominant Mediterranean railing planter with a central sculptural olive sprig.
    add_lavender_tuft(cx, cz - hz * 0.48f, 7, 1.02f, 0.35f);
    add_olive_bush(cx, cz, 5, 0.88f, 1.15f);
    add_lavender_tuft(cx, cz + hz * 0.48f, 7, 0.96f, 2.05f);
  } else {
    // Sculptural miniature Mediterranean olive crown flanked by aromatic lavender tufts.
    add_lavender_tuft(cx, cz - hz * 0.54f, 5, 0.88f, 0.75f);
    add_olive_bush(cx, cz, 7, 1.08f, 0.42f);
    add_lavender_tuft(cx, cz + hz * 0.54f, 5, 0.86f, 1.85f);
  }
}

}  // namespace bs::scene::detail::botanical
