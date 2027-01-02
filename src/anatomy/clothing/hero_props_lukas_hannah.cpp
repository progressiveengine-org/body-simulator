// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-2: SOTA Hero Props, Tailored Hardware & Post-Pose Handheld Clipboards for
 * #01 Lukas Weber (Courtyard Council Coat) and #07 Hannah Moeller (Clinic Surgical Scrubs & Trauma Vest).
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

namespace {

float live_z_multi(
    const ProceduralBoneMesh& primary,
    const ProceduralBoneMesh* fallback_a,
    const ProceduralBoneMesh* fallback_b,
    float x_h,
    float y_h,
    float h_scale,
    float pad_m) {
  const float fb = 0.132f * h_scale;
  float z = sample_garment_front_z(primary, x_h * h_scale, y_h * h_scale, h_scale, -1e8f);
  if (z < -1e7f && fallback_a && !fallback_a->positions.empty()) {
    z = sample_garment_front_z(*fallback_a, x_h * h_scale, y_h * h_scale, h_scale, -1e8f);
  }
  if (z < -1e7f && fallback_b && !fallback_b->positions.empty()) {
    z = sample_garment_front_z(*fallback_b, x_h * h_scale, y_h * h_scale, h_scale, fb);
  }
  if (z < -1e7f) z = fb;
  return z + pad_m * h_scale;
}

/// Samples posterior (back-facing, minimum Z) surface of a live garment mesh around `(x, y)`
/// so back-collar label boxes, set-in sleeve seams & hem topstitching hug the back cleanly.
float sample_garment_back_z(
    const ProceduralBoneMesh& mesh,
    float x,
    float y,
    float h_scale,
    float fallback_z) {
  const size_t nv = mesh.positions.size() / 3u;
  float best_z = 1e9f;
  const float rx = 0.015f * h_scale;
  const float ry = 0.016f * h_scale;
  for (size_t i = 0; i < nv; ++i) {
    const float px = mesh.positions[i * 3u];
    const float py = mesh.positions[i * 3u + 1u];
    const float pz = mesh.positions[i * 3u + 2u];
    if (pz < -0.02f * h_scale && std::fabs(px - x) <= rx && std::fabs(py - y) <= ry) {
      best_z = std::min(best_z, pz);
    }
  }
  if (best_z > 1e8f) {
    const float rx_w = 0.030f * h_scale;
    const float ry_w = 0.028f * h_scale;
    for (size_t i = 0; i < nv; ++i) {
      const float px = mesh.positions[i * 3u];
      const float py = mesh.positions[i * 3u + 1u];
      const float pz = mesh.positions[i * 3u + 2u];
      if (pz < -0.02f * h_scale && std::fabs(px - x) <= rx_w && std::fabs(py - y) <= ry_w) {
        best_z = std::min(best_z, pz);
      }
    }
  }
  return (best_z < 1e8f) ? best_z : fallback_z;
}

/// Emits a sharp 5-sided pentagonal embroidered shield patch with raised gold perimeter & double chevron!
void emit_union_shield_patch(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& coat_mesh,
    float cx_h,
    float cy_h,
    float h_scale) {
  const uint8_t m_green = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const uint8_t m_gold  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float cx = cx_h * h_scale;
  const float cy = cy_h * h_scale;
  const float hw = 0.0195f * h_scale;
  const float hh = 0.0245f * h_scale;
  const float z0 = live_z_multi(coat_mesh, nullptr, nullptr, cx_h, cy_h, h_scale, 0.0034f);

  // Pentagonal shield contour (flat top, straight upper sides, tapered chevron point at bottom)
  constexpr int kU = 4;
  constexpr int kV = 4;
  std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
  std::vector<V3> nrms(pts.size());
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 bottom tip -> 1 flat top
    const float y = cy + (-1.0f + 2.0f * fv) * hh;
    const float w_row = (fv < 0.42f) ? (hw * (0.14f + 0.86f * (fv / 0.42f))) : hw;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float x = cx + (-1.0f + 2.0f * fu) * w_row;
      const float zs = std::clamp(sample_garment_front_z(coat_mesh, x, y, h_scale, z0),
                                  z0 - 0.010f * h_scale, z0 + 0.0028f * h_scale);
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      pts[k] = {x, y, zs + 0.0028f * h_scale};
      nrms[k] = norm3({0.20f, 0.02f, 0.98f});
    }
  }
  emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0020f * h_scale, m_green, 2u, 0.92f, 0.55f, false);

  // Raised gold stitched perimeter border around the 5-sided shield (clamped flush on athletic pec curve)
  auto pt_on_coat = [&](float dx, float dy, float dz_add) -> V3 {
    const float x = cx + dx, y = cy + dy;
    const float zs = std::clamp(sample_garment_front_z(coat_mesh, x, y, h_scale, z0),
                                z0 - 0.010f * h_scale, z0 + 0.0028f * h_scale);
    return {x, y, zs + dz_add * h_scale};
  };
  const std::vector<V3> rim{
      pt_on_coat(-hw,  hh,       0.0046f),
      pt_on_coat( hw,  hh,       0.0046f),
      pt_on_coat( hw, -hh * 0.16f, 0.0046f),
      pt_on_coat(0.0f,-hh,       0.0046f),
      pt_on_coat(-hw, -hh * 0.16f, 0.0046f),
  };
  emit_tube(props, rim, 0.0014f * h_scale, 0.0014f * h_scale, 6, true, m_gold, 2u, 0.99f);

  // Double gold V-chevrons + top diamond emblem inside the shield!
  for (int ci = 0; ci < 2; ++ci) {
    const float yo = (0.001f - static_cast<float>(ci) * 0.0075f) * h_scale;
    const std::vector<V3> chev{
        pt_on_coat(-hw * 0.58f, yo + 0.0042f * h_scale, 0.0048f),
        pt_on_coat(0.0f,        yo - 0.0045f * h_scale, 0.0048f),
        pt_on_coat( hw * 0.58f, yo + 0.0042f * h_scale, 0.0048f),
    };
    emit_tube(props, chev, 0.0013f * h_scale, 0.0013f * h_scale, 5, false, m_gold, 2u, 0.99f, true);
  }
  const V3 diam = pt_on_coat(0.0f, hh * 0.48f, 0.0050f);
  emit_box(props, diam, {0.707f, 0.707f, 0.0f}, {-0.707f, 0.707f, 0.0f}, {0.0f, 0.0f, 1.0f},
           {0.0038f * h_scale, 0.0038f * h_scale, 0.0014f * h_scale}, m_gold, 2u, 0.99f);
}

/// Emits an inner anterior waist belt (tactical nylon OR saddle leather) strictly UNDER open outerwear!
/// Runs cleanly across the open anterior waist gap (`|ang| <= arc_rad`) with slim profile so open navy
/// coats & utility vests drape 100% OVER the belt sides (ZERO belt poking through outer coat/vest panels!).
void emit_under_outer_waist_belt(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh& ref_garment,
    float h_scale,
    float y_belt_h,
    bool is_black_tactical,
    float arc_rad) {
  const uint8_t m_web = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_hw  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float y_b = y_belt_h * h_scale;
  constexpr int kSeg = 18;
  std::vector<V3> arc;
  arc.reserve(kSeg + 1);

  for (int i = 0; i <= kSeg; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kSeg);
    const float ang = -arc_rad + u * (2.0f * arc_rad);
    float r_best = 0.092f * h_scale;
    const float sa = std::sin(ang), ca = std::cos(ang);
    for (size_t vi = 0; vi < sub.pos.size(); ++vi) {
      if (sub.is_torso[vi] == 0u || std::fabs(sub.pos[vi].y - y_b) > 0.022f * h_scale) continue;
      const float r = std::hypot(sub.pos[vi].x, sub.pos[vi].z);
      if (r < 0.05f * h_scale || r > 0.22f * h_scale) continue;
      const float a_v = std::atan2(sub.pos[vi].x, sub.pos[vi].z);
      if (std::fabs(a_v - ang) < 0.14f) r_best = std::max(r_best, r);
    }
    // Slightly hug the live garment surface cleanly so Lukas's saddle-leather belt sits visibly proud
    // of his indigo jeans waistband with zero clipping (Hannah's tactical belt keeps original fit).
    if (!is_black_tactical) r_best += 0.0070f * h_scale;
    const size_t rnv = ref_garment.positions.size() / 3u;
    for (size_t vi = 0; vi < rnv; ++vi) {
      const float py = ref_garment.positions[vi * 3u + 1u];
      if (std::fabs(py - y_b) > 0.022f * h_scale) continue;
      const float px = ref_garment.positions[vi * 3u], pz = ref_garment.positions[vi * 3u + 2u];
      if (std::fabs(px) > 0.18f * h_scale) continue;
      const float r = std::hypot(px, pz);
      if (r < 0.05f * h_scale || r > 0.22f * h_scale) continue;
      const float a_v = std::atan2(px, pz);
      if (std::fabs(a_v - ang) < 0.14f) r_best = std::max(r_best, r);
    }
    // Slight tuck toward sides so belt ends vanish smoothly inside the open coat/vest lining!
    const float edge_tuck = (is_black_tactical ? 0.0022f : 0.0045f) * (1.0f - 1.6f * std::pow(std::fabs(u - 0.5f) * 2.0f, 2.0f));
    const float r_final = r_best + edge_tuck * h_scale;
    arc.push_back({sa * r_final, y_b, ca * r_final});
  }
  const float belt_ao = is_black_tactical ? 0.70f : 0.85f;
  emit_tube(props, arc, 0.0026f * h_scale, (is_black_tactical ? 0.0165f : 0.0172f) * h_scale,
            8, false, m_web, 1u, belt_ao, true);

  const V3 mid = arc[kSeg / 2];
  if (is_black_tactical) {
    // Chunky matte-black rectangular side-release buckle centered at anterior waist (Hannah!)
    emit_box(props, mid + V3{0.0f, 0.0f, 0.0045f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.024f * h_scale, 0.019f * h_scale, 0.0052f * h_scale}, m_web, 1u, 0.62f);
    for (float sx : {-1.0f, 1.0f}) {
      emit_box(props, mid + V3{sx * 0.025f * h_scale, 0.0f, 0.0038f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0042f * h_scale, 0.013f * h_scale, 0.0038f * h_scale}, m_hw, 1u, 0.78f);
    }
  } else {
    // Framed brushed-silver rectangular D-prong buckle + twin belt keeper loops on Lukas's saddle-leather belt!
    const V3 bctr = mid + V3{0.0f, 0.0f, 0.0052f * h_scale};
    emit_box(props, bctr, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.021f * h_scale, 0.0175f * h_scale, 0.0032f * h_scale}, m_hw, 1u, 0.90f);
    emit_box(props, bctr - V3{0.008f * h_scale, 0.0f, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.011f * h_scale, 0.0122f * h_scale, 0.0038f * h_scale}, m_web, 1u, 0.80f);
    emit_box(props, bctr + V3{0.004f * h_scale, 0.0f, 0.0046f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.011f * h_scale, 0.0020f * h_scale, 0.0018f * h_scale}, m_hw, 1u, 0.92f);
    for (float sx : {-1.0f, 1.0f}) {
      emit_box(props, mid + V3{sx * 0.036f * h_scale, 0.0f, 0.0032f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0046f * h_scale, 0.0190f * h_scale, 0.0040f * h_scale}, m_web, 1u, 0.84f);
    }
  }
}

/// Phase H18 Organic Paired Folded Sky-Blue Nitrile Exam Gloves (Ref 2 & Ref 3!):
/// Emits TWO overlapping crinkled matte-satin gloves draped over the tactical belt with natural soft rounded fingers!
void emit_organic_nitrile_gloves(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& scrub_mesh,
    float cx_h,
    float y_belt_h,
    float h_scale) {
  const uint8_t m_nitrile = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const float cx = cx_h * h_scale;
  const float yb = y_belt_h * h_scale;
  const float z_belt = sample_garment_front_z(scrub_mesh, cx, yb, h_scale, 0.125f * h_scale) + 0.022f * h_scale;

  // Two overlapping draped nitrile glove palms (back glove shifted +10 mm right / -3 mm depth, front glove crinkled!)
  for (int gi = 0; gi < 2; ++gi) {
    const float g_dx = (gi == 0 ? -0.006f : 0.010f) * h_scale;
    const float g_dz = (gi == 0 ? 0.002f : -0.003f) * h_scale;
    const float g_ph = (gi == 0 ? 0.4f : 2.1f);
    constexpr int kU = 8;
    constexpr int kV = 7;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 bottom palm -> 1 top fold over belt
      const float y = yb + (0.015f - 0.092f * (1.0f - fv)) * h_scale;
      const float width = (0.021f + 0.007f * std::sin(fv * kPi) - 0.003f * (1.0f - fv)) * h_scale;
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float u_s = -1.0f + 2.0f * fu;
        const float x = cx + g_dx + u_s * width + 0.0042f * std::sin(fv * 4.2f + g_ph) * h_scale;
        const float crinkle = (0.0052f * std::sin(fu * 3.6f * kPi + fv * 3.0f + g_ph) +
                               0.0028f * std::cos(fu * 5.0f * kPi - fv * 2.4f)) * (1.0f - fv * 0.35f) * h_scale;
        const float z = z_belt + g_dz + (0.0062f * std::sin(fv * kPi) - 0.0035f * (1.0f - fv) + crinkle) * h_scale;
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {x, y, z};
        nrms[k] = norm3({u_s * 0.34f, 0.08f, 0.94f});
      }
    }
    emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0020f * h_scale, m_nitrile, 1u,
                           gi == 0 ? 0.92f : 0.86f, 0.72f, false);

    // Phase H27 Soft Gathered Limp Nitrile Exam Gloves (Ref 2 & 3!): soft tucked palm drape + gently converging
    // limp overlapping fingers (eliminates stiff comb-like parallel sausage tubes!)
    struct FingerSpec { float dx, len, curve_x, z_off, r_base, r_tip, sway; };
    const std::array<FingerSpec, 5> fingers{{
        {-0.012f, 0.038f,  0.003f, 0.001f, 0.0072f, 0.0052f, -0.002f},
        {-0.006f, 0.052f,  0.002f, 0.004f, 0.0074f, 0.0054f,  0.002f},
        {-0.000f, 0.058f, -0.001f, 0.005f, 0.0076f, 0.0055f, -0.002f},
        { 0.006f, 0.050f, -0.003f, 0.003f, 0.0072f, 0.0050f,  0.002f},
        { 0.011f, 0.040f, -0.004f, 0.001f, 0.0066f, 0.0046f, -0.001f},
    }};
    for (const auto& f : fingers) {
      const float x0 = cx + g_dx + f.dx * h_scale;
      const float y0 = yb - 0.072f * h_scale;
      const float z0 = z_belt + g_dz + f.z_off * h_scale;
      std::vector<V3> sp;
      std::vector<float> rx_v, ry_v;
      for (int k = 0; k <= 7; ++k) {
        const float t = static_cast<float>(k) / 7.0f;
        const float tip_round = (k == 7) ? 0.54f : 1.0f;
        sp.push_back({
            x0 + (f.curve_x * t * t + f.sway * std::sin(t * kPi + g_ph)) * h_scale,
            y0 - f.len * t * h_scale,
            z0 + (0.0032f * std::sin(t * kPi) - 0.0062f * t * t) * h_scale,
        });
        const float rad = (f.r_base * (1.0f - t) + f.r_tip * t) * tip_round * h_scale;
        rx_v.push_back(rad);
        ry_v.push_back(rad * 0.48f);  // Thin limp flattened nitrile elastomer cross-section!
      }
      emit_tube_var(props, sp, rx_v, ry_v, 8, false, m_nitrile, 1u, gi == 0 ? 0.90f : 0.84f, true);
    }
  }
}

/// Emits detailed curved trauma shears (twin black finger rings + stainless angled blades),
/// folded sterile beige gauze pack w/ crimson tab, pen & Velcro/D-ring on Hannah's anatomical LEFT chest
/// (`+X`, viewer's RIGHT — exact 1:1 match to Reference Photos 2 & 3!) + lower utility chest pocket on viewer's LEFT!
void emit_hannah_chest_trauma_tools(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& vest_mesh,
    float h_scale) {
  const uint8_t m_vest = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
  const uint8_t m_blk  = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_stl  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_wht  = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

  // 1. Structured multi-slot chest trauma organizer pouch on ANATOMICAL LEFT CHEST (`+0.088f`, viewer's RIGHT!)
  const float cx = 0.088f * h_scale;
  const float cy = 1.215f * h_scale;
  const float z_v = live_z_multi(vest_mesh, nullptr, nullptr, 0.088f, 1.215f, h_scale, 0.0085f);
  const V3 ax_x{0.96f, 0.0f, -0.28f};
  const V3 ax_y{0.0f, 1.0f, 0.0f};
  const V3 ax_z{0.28f, 0.0f, 0.96f};
  emit_box(props, {cx, cy, z_v}, ax_x, ax_y, ax_z,
           {0.039f * h_scale, 0.048f * h_scale, 0.0095f * h_scale}, m_vest, 2u, 0.78f);
  // Horizontal retention webbing strap across pouch front (`ao = 0.68f` -> matte black!)
  emit_box(props, {cx, cy + 0.006f * h_scale, z_v + 0.0098f * h_scale}, ax_x, ax_y, ax_z,
           {0.040f * h_scale, 0.0085f * h_scale, 0.0030f * h_scale}, m_blk, 2u, 0.68f);

  // Left slot (`cx - 0.017`): folded sterile beige/white gauze pack protruding neatly out top + narrow vertical sleeve ribs!
  emit_box(props, {cx - 0.017f * h_scale, cy + 0.042f * h_scale, z_v + 0.0045f * h_scale},
           ax_x, ax_y, ax_z, {0.0135f * h_scale, 0.017f * h_scale, 0.0062f * h_scale}, m_wht, 2u, 0.88f);
  // Crimson-red medical triage marker cap beside white gauze + 2 stitched vertical divider pleats separating gauze, shears & pen!
  emit_box(props, {cx - 0.032f * h_scale, cy + 0.046f * h_scale, z_v + 0.0050f * h_scale},
           ax_x, ax_y, ax_z, {0.0044f * h_scale, 0.013f * h_scale, 0.0040f * h_scale}, m_blk, 2u, 0.775f);
  for (float dx_rib : {-0.003f, 0.024f}) {
    emit_box(props, {cx + dx_rib * h_scale, cy - 0.002f * h_scale, z_v + 0.0102f * h_scale},
             ax_x, ax_y, ax_z, {0.0022f * h_scale, 0.044f * h_scale, 0.0022f * h_scale}, m_blk, 2u, 0.64f);
  }
  // Inner elastic black loop sleeve around gauze
  emit_box(props, {cx - 0.017f * h_scale, cy + 0.024f * h_scale, z_v + 0.0095f * h_scale},
           ax_x, ax_y, ax_z, {0.015f * h_scale, 0.008f * h_scale, 0.0032f * h_scale}, m_blk, 2u, 0.66f);

  // Right-center slot (`cx + 0.012`): Curved Black-Handle Trauma Shears sticking crisply out of top of pouch!
  const V3 sh_p{cx + 0.011f * h_scale, cy + 0.042f * h_scale, z_v + 0.0055f * h_scale};
  // Stainless steel scissor blades descending through pouch with metallic tips peeking below!
  emit_cylinder(props, sh_p - V3{0.0f, 0.098f * h_scale, -0.002f * h_scale},
                sh_p + V3{0.004f * h_scale, 0.012f * h_scale, 0.002f * h_scale},
                0.0032f * h_scale, 0.0044f * h_scale, 6, true, m_stl, 2u, 0.94f);
  // Twin matte-black ergonomic scissor handle rings protruding crisply above pouch rim!
  for (int ri = 0; ri < 2; ++ri) {
    const V3 rc = sh_p + V3{(-0.010f + 0.020f * static_cast<float>(ri)) * h_scale,
                            (0.026f + 0.005f * static_cast<float>(ri)) * h_scale, 0.004f * h_scale};
    std::vector<V3> ring;
    constexpr int kR = 14;
    for (int k = 0; k < kR; ++k) {
      const float a = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kR);
      ring.push_back(rc + V3{std::cos(a) * 0.0088f * h_scale, std::sin(a) * 0.0118f * h_scale, 0.0f});
    }
    emit_tube(props, ring, 0.0025f * h_scale, 0.0025f * h_scale, 6, true, m_blk, 2u, 0.68f);
  }
  // Brushed stainless pen clipped along outer-right edge of trauma pouch!
  emit_cylinder(props, {cx + 0.033f * h_scale, cy - 0.008f * h_scale, z_v + 0.009f * h_scale},
                {cx + 0.033f * h_scale, cy + 0.058f * h_scale, z_v + 0.010f * h_scale},
                0.0030f * h_scale, 0.0028f * h_scale, 8, true, m_stl, 2u, 0.92f);

  // Upper Velcro strip + matte-black D-ring directly ABOVE the chest trauma pouch (`+0.088f, 1.318f`)!
  const float vz_u = live_z_multi(vest_mesh, nullptr, nullptr, 0.088f, 1.318f, h_scale, 0.005f);
  emit_box(props, {0.088f * h_scale, 1.318f * h_scale, vz_u}, ax_x, ax_y, ax_z,
           {0.032f * h_scale, 0.011f * h_scale, 0.0026f * h_scale}, m_blk, 2u, 0.68f);
  {
    std::vector<V3> dr;
    const V3 dc{0.104f * h_scale, 1.298f * h_scale, vz_u + 0.003f * h_scale};
    for (int k = 0; k < 10; ++k) {
      const float a = 2.0f * kPi * static_cast<float>(k) / 10.0f;
      dr.push_back(dc + V3{std::cos(a) * 0.0075f * h_scale, std::sin(a) * 0.0085f * h_scale, 0.0f});
    }
    emit_tube(props, dr, 0.0020f * h_scale, 0.0020f * h_scale, 6, true, m_blk, 2u, 0.66f);
  }

  // Subtle double-needle edge topstitching along chest trauma organizer pouch & left utility pocket borders
  for (float sx_st : {-1.0f, 1.0f}) {
    const float px_s = cx + sx_st * 0.0365f * h_scale;
    const float pz_s = z_v + 0.0098f * h_scale;
    emit_tube(props,
              {{px_s, cy - 0.045f * h_scale, pz_s}, {px_s, cy + 0.045f * h_scale, pz_s}},
              0.00095f * h_scale, 0.00095f * h_scale, 5, false, m_vest, 2u, 0.72f, true);
  }
  emit_tube(props,
            {{cx - 0.0365f * h_scale, cy - 0.045f * h_scale, z_v + 0.0098f * h_scale},
             {cx + 0.0365f * h_scale, cy - 0.045f * h_scale, z_v + 0.0098f * h_scale}},
            0.00095f * h_scale, 0.00095f * h_scale, 5, false, m_vest, 2u, 0.72f, true);

  // 2. Opposite-side sleek lower chest utility pocket on ANATOMICAL RIGHT chest (`-0.094f, 1.235f`, viewer's LEFT!)
  //    plus subtle upper flap welt & bilateral shoulder-yoke black webbing tabs (Ref Photos 2 & 3!)
  const float lz_v = live_z_multi(vest_mesh, nullptr, nullptr, -0.094f, 1.235f, h_scale, 0.007f);
  emit_box(props, {-0.094f * h_scale, 1.235f * h_scale, lz_v},
           {0.96f, 0.0f, 0.28f}, {0.0f, 1.0f, 0.0f}, {-0.28f, 0.0f, 0.96f},
           {0.032f * h_scale, 0.044f * h_scale, 0.0072f * h_scale}, m_vest, 2u, 0.80f);
  emit_box(props, {-0.094f * h_scale, 1.275f * h_scale, lz_v + 0.0028f * h_scale},
           {0.96f, 0.0f, 0.28f}, {0.0f, 1.0f, 0.0f}, {-0.28f, 0.0f, 0.96f},
           {0.033f * h_scale, 0.0095f * h_scale, 0.0042f * h_scale}, m_vest, 2u, 0.72f);
  for (float sx : {-1.0f, 1.0f}) {
    const float sz_y = live_z_multi(vest_mesh, nullptr, nullptr, sx * 0.114f, 1.425f, h_scale, 0.0042f);
    emit_box(props, {sx * 0.114f * h_scale, 1.425f * h_scale, sz_y},
             {0.94f, 0.0f, -sx * 0.34f}, {0.0f, 1.0f, 0.0f}, {sx * 0.34f, 0.0f, 0.94f},
             {0.013f * h_scale, 0.0048f * h_scale, 0.0022f * h_scale}, m_blk, 2u, 0.66f);
  }
}

/// Emits crisp exposed metallic toothed front zippers + lower hip diagonal pocket zippers on Hannah's open vest!
void emit_hannah_vest_zippers(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& vest_mesh,
    float h_scale) {
  const uint8_t m_stl = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  constexpr int kSteps = 14;
  for (float sx : {-1.0f, 1.0f}) {
    std::vector<V3> track;
    track.reserve(kSteps + 1);
    for (int k = 0; k <= kSteps; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kSteps);
      const float yh = 0.962f + u * 0.448f;
      const float vest_v = 0.008f * smoothstep01(1.30f, 1.46f, yh);
      const float gap = 0.050f * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, yh)) + vest_v;
      const float xh = sx * (gap + 0.002f);
      const float z = live_z_multi(vest_mesh, nullptr, nullptr, xh, yh, h_scale, 0.0035f);
      track.push_back({xh * h_scale, yh * h_scale, z});
    }
    emit_tube(props, track, 0.0010f * h_scale, 0.0012f * h_scale, 6, false, m_stl, 2u, 0.56f, true);
    // Subtle dark-gunmetal bottom zipper slider box + dangling black woven cord pull tab on viewer's right front edge (`+X`)!
    if (sx > 0.0f) {
      const V3 bot = track.front();
      const uint8_t m_blk = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
      emit_box(props, bot + V3{0.0f, 0.012f * h_scale, 0.0030f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0040f * h_scale, 0.0095f * h_scale, 0.0026f * h_scale}, m_blk, 2u, 0.64f);
      emit_box(props, bot + V3{0.003f * h_scale, -0.012f * h_scale, 0.0045f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0034f * h_scale, 0.0135f * h_scale, 0.0020f * h_scale}, m_blk, 2u, 0.66f);
    }
    // Subtle dark-gunmetal diagonal cargo pocket zipper + sleek trim 3D hip pocket body seated cleanly ABOVE vest hem!
    const uint8_t m_vest = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
    const float hpx = sx * 0.098f;
    const float hpy = 1.028f;
    const float hpz = live_z_multi(vest_mesh, nullptr, nullptr, hpx, hpy, h_scale, 0.0050f);
    emit_box(props, {hpx * h_scale, hpy * h_scale, hpz},
             {0.92f, 0.0f, -sx * 0.39f}, {0.0f, 1.0f, 0.0f}, {sx * 0.39f, 0.0f, 0.92f},
             {0.024f * h_scale, 0.034f * h_scale, 0.0056f * h_scale}, m_vest, 1u, 0.78f);
    const float pz0 = live_z_multi(vest_mesh, nullptr, nullptr, sx * 0.074f, 1.062f, h_scale, 0.0085f);
    const float pz1 = live_z_multi(vest_mesh, nullptr, nullptr, sx * 0.122f, 1.072f, h_scale, 0.0085f);
    emit_tube(props,
              {{sx * 0.074f * h_scale, 1.062f * h_scale, pz0},
               {sx * 0.122f * h_scale, 1.072f * h_scale, pz1}},
              0.0011f * h_scale, 0.0013f * h_scale, 6, false, m_stl, 1u, 0.58f, true);
  }
}

/// Emits a detailed 3D Clipboard (birch plywood OR brushed aluminum) with UV-mapped printed white A4 document
/// (evaluated by high-resolution 2D procedural street-map / clinical-form shader in CPU Path Tracer!) and
/// polished stamped stainless steel spring clip in an arbitrary local basis!
/// When `show_metal_back_face` is true (Hannah Photo 2 chest hold!), the brushed aluminum back faces `+ax_fwd`
/// with the crisp white paper stack & spring clip peeking cleanly along the upper rim!
void emit_detailed_clipboard(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& ax_right,
    const V3& ax_up,
    const V3& ax_fwd,
    float h_scale,
    bool is_wood_street_map,
    uint8_t joint_id,
    bool show_metal_back_face = false,
    int clip_edge = 0) {  // 0 = top (+ax_up), -1 = left (-ax_right, Hannah Ref 2), +1 = right (+ax_right, Lukas Ref 1!)
  const uint8_t m_board = is_wood_street_map
                              ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                              : static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_paper = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t m_clip  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);

  // True realistic European field/clinical clipboard dimensions (Ref 1 birch map board, Ref 3 wide landscape aluminum!)
  const float bw = (show_metal_back_face ? 0.108f : 0.084f) * h_scale;
  const float bh = (show_metal_back_face ? 0.086f : 0.116f) * h_scale;
  const float bt = (show_metal_back_face ? 0.0030f : 0.0024f) * h_scale;

  auto pad_uv_zeros = [&]() {
    const size_t nv = dst.positions.size() / 3u;
    if (dst.vertex_uv.size() < nv * 2u) dst.vertex_uv.resize(nv * 2u, 0.0f);
  };

  // 1. Rigid Clipboard Backing Board (`ao = 0.92f` -> warm birch plywood; `0.65f` -> brushed gunmetal aluminum Ref 3!)
  emit_box(dst, ctr, ax_right, ax_up, ax_fwd, {bw, bh, bt}, m_board, joint_id, is_wood_street_map ? 0.92f : 0.65f);
  pad_uv_zeros();

  if (show_metal_back_face) {
    // Hannah Reference Photo 3: Camera-facing (`+ax_fwd`) machined brushed-aluminum slab with recessed satin inner
    // deck, crisp stepped perimeter bevel lips, protruding white A4 paper stack edge & folded steel spring-clip hinge!
    const V3 front_f = ax_fwd;
    const V3 inner_c = ctr + front_f * (bt + 0.00045f * h_scale);
    emit_box(dst, inner_c, ax_right, ax_up, ax_fwd, {bw * 0.93f, bh * 0.91f, 0.00055f * h_scale}, m_board, joint_id, 0.68f);
    // Stepped machined steel/aluminum perimeter bumper lips framing all 4 edges on camera-facing underside
    for (float sy : {-1.0f, 1.0f}) {
      const V3 rim_c = ctr + ax_up * (sy * bh * 0.97f) + front_f * (bt + 0.00060f * h_scale);
      emit_box(dst, rim_c, ax_right, ax_up, ax_fwd, {bw * 1.01f, 0.0026f * h_scale, 0.0016f * h_scale}, m_clip, joint_id, 0.92f);
    }
    for (float sx : {-1.0f, 1.0f}) {
      const V3 rim_c = ctr + ax_right * (sx * bw * 0.975f) + front_f * (bt + 0.00060f * h_scale);
      emit_box(dst, rim_c, ax_right, ax_up, ax_fwd, {0.0026f * h_scale, bh * 0.99f, 0.0016f * h_scale}, m_clip, joint_id, 0.92f);
    }
    // White A4 paper stack edge peeking ~3.2 mm beyond top rim & 2.2 mm along right rim (authentic back-of-clipboard silhouette!)
    const V3 paper_peek_top = ctr + ax_up * (bh + 0.0014f * h_scale) - front_f * (bt * 0.55f);
    emit_box(dst, paper_peek_top, ax_right, ax_up, ax_fwd, {bw * 0.92f, 0.0032f * h_scale, bt * 0.85f}, m_paper, joint_id, 0.94f);
    const V3 paper_peek_side = ctr + ax_right * (bw + 0.0012f * h_scale) - front_f * (bt * 0.55f);
    emit_box(dst, paper_peek_side, ax_right, ax_up, ax_fwd, {0.0022f * h_scale, bh * 0.92f, bt * 0.85f}, m_paper, joint_id, 0.92f);
    // Folded brushed-steel spring-clip hinge assembly mounted along upper rim facing camera + dark fatigue-rubber pad
    const V3 clip_top = ctr + ax_up * (bh * 0.975f) + front_f * (bt + 0.0014f * h_scale);
    emit_box(dst, clip_top, ax_right, ax_up, ax_fwd, {0.044f * h_scale, 0.0076f * h_scale, 0.0022f * h_scale}, m_clip, joint_id, 0.94f);
    emit_box(dst, clip_top - ax_up * (0.0085f * h_scale) + front_f * (0.0012f * h_scale),
             ax_right, ax_up, ax_fwd, {0.030f * h_scale, 0.0038f * h_scale, 0.0018f * h_scale}, m_clip, joint_id, 0.95f);
    // Twin dark rivets & rubber hinge pad on clip bar
    for (float rx : {-0.028f, 0.028f}) {
      const V3 rv = clip_top + ax_right * (rx * h_scale) + front_f * (0.0022f * h_scale);
      emit_cylinder(dst, rv, rv + front_f * (0.0014f * h_scale), 0.0024f * h_scale, 0.0022f * h_scale, 8, true, m_clip, joint_id, 0.92f);
    }
    pad_uv_zeros();
    return;
  }

  // 2. Crisp Pinned Multi-Sheet White A4 Document Stack (subtle fanned under-sheets + UV-mapped printed top sheet!)
  const V3 paper_under = ctr + ax_fwd * (bt + 0.00055f * h_scale) - ax_up * (0.0075f * h_scale) + ax_right * (0.0012f * h_scale);
  const V3 paper_c = ctr + ax_fwd * (bt + 0.00125f * h_scale) - ax_up * (0.0055f * h_scale);
  const float pw = bw * 0.89f;
  const float ph = bh * 0.87f;
  emit_box(dst, paper_under, ax_right, ax_up, ax_fwd, {pw * 1.015f, ph * 1.010f, 0.0005f * h_scale}, m_paper, joint_id, 0.90f);
  emit_box(dst, paper_c, ax_right, ax_up, ax_fwd, {pw, ph, 0.0007f * h_scale}, m_paper, joint_id, 0.96f);
  pad_uv_zeros();

  // UV-mapped printed front paper sheet:
  //   u in [0.02..0.48] = Lukas's German municipal street map + council roster
  //   u in [0.52..0.98] = Hannah's German clinical intake chart + checkboxes
  const V3 pf = paper_c + ax_fwd * (0.0011f * h_scale);
  const float u0 = is_wood_street_map ? 0.02f : 0.52f;
  const float u1 = is_wood_street_map ? 0.48f : 0.98f;
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  const std::array<V3, 4> corners{{
      pf - ax_right * pw - ax_up * ph,
      pf + ax_right * pw - ax_up * ph,
      pf + ax_right * pw + ax_up * ph,
      pf - ax_right * pw + ax_up * ph,
  }};
  const std::array<std::array<float, 2>, 4> uvs{{
      {u0, 0.02f}, {u1, 0.02f}, {u1, 0.98f}, {u0, 0.98f},
  }};
  for (size_t k = 0; k < 4u; ++k) {
    push_vert(dst, corners[k], ax_fwd, m_paper, joint_id, 0.98f);
    dst.vertex_uv.push_back(uvs[k][0]);
    dst.vertex_uv.push_back(uvs[k][1]);
  }
  dst.indices.push_back(vb + 0u); dst.indices.push_back(vb + 1u); dst.indices.push_back(vb + 2u);
  dst.indices.push_back(vb + 0u); dst.indices.push_back(vb + 2u); dst.indices.push_back(vb + 3u);

  // 3. Stamped Polished Steel Spring Clip Assembly w/ Twin Rivets & Lever Ear (Top / Left on Hannah Ref 2 / Right on Lukas Ref 1!)
  if (clip_edge < 0) {
    // Hannah Reference Photo 2: left-edge steel clip assembly
    const float es = -1.0f;
    const V3 clip_c = ctr + ax_right * (es * bw * 0.84f) + ax_fwd * (bt + 0.0046f * h_scale);
    emit_box(dst, clip_c, ax_right, ax_up, ax_fwd, {0.014f * h_scale, 0.044f * h_scale, 0.0036f * h_scale}, m_clip, joint_id, 0.96f);
    emit_box(dst, clip_c + ax_right * (es * 0.012f * h_scale) + ax_fwd * (0.0035f * h_scale),
             ax_right, ax_up, ax_fwd, {0.010f * h_scale, 0.022f * h_scale, 0.0024f * h_scale}, m_clip, joint_id, 0.95f);
    for (float ry : {-0.028f, 0.028f}) {
      const V3 rv = clip_c + ax_up * (ry * h_scale) + ax_fwd * (0.0032f * h_scale);
      emit_cylinder(dst, rv, rv + ax_fwd * (0.0022f * h_scale), 0.0026f * h_scale, 0.0024f * h_scale, 8, true, m_clip, joint_id, 0.92f);
    }
  } else if (clip_edge > 0) {
    // SOTA Lukas Weber Ref 1 Right-Edge Machined Steel Spring Clip cradling the page edge:
    //   - Dark steel mounting backing plate hugging the right page margin
    //   - Protruding brushed-steel spring clip overlapping paper & casting contact AO
    //   - Twin stamped mounting rivets + dual circular wire thumb-loops protruding past right wooden edge!
    const V3 clip_base = ctr + ax_right * (bw * 0.80f) + ax_up * (0.008f * h_scale) + ax_fwd * (bt + 0.0024f * h_scale);
    emit_box(dst, clip_base, ax_right, ax_up, ax_fwd, {0.0100f * h_scale, 0.050f * h_scale, 0.0022f * h_scale}, m_clip, joint_id, 0.68f);
    const V3 clip_arm = clip_base + ax_right * (0.0075f * h_scale) + ax_fwd * (0.0022f * h_scale);
    emit_box(dst, clip_arm, ax_right, ax_up, ax_fwd, {0.0085f * h_scale, 0.042f * h_scale, 0.0026f * h_scale}, m_clip, joint_id, 0.90f);
    for (float sy : {-0.032f, 0.032f}) {
      const V3 hinge = clip_arm + ax_up * (sy * h_scale) + ax_right * (0.0070f * h_scale) + ax_fwd * (0.0022f * h_scale);
      emit_box(dst, hinge, ax_right, ax_up, ax_fwd, {0.0095f * h_scale, 0.0085f * h_scale, 0.0026f * h_scale}, m_clip, joint_id, 0.96f);
    }
    for (float ry : {-0.020f, 0.018f}) {
      const V3 rv = clip_arm + ax_up * (ry * h_scale) + ax_fwd * (0.0034f * h_scale);
      emit_cylinder(dst, rv, rv + ax_fwd * (0.0028f * h_scale), 0.0046f * h_scale, 0.0042f * h_scale, 10, true, m_clip, joint_id, 0.94f);
    }
    for (int li = 0; li < 2; ++li) {
      const V3 lc = clip_base + ax_right * (0.0155f * h_scale) + ax_up * ((0.016f - 0.024f * static_cast<float>(li)) * h_scale) + ax_fwd * (0.0030f * h_scale);
      std::vector<V3> ring;
      constexpr int kR = 14;
      for (int k = 0; k < kR; ++k) {
        const float a = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kR);
        ring.push_back(lc + ax_right * (std::cos(a) * 0.0076f * h_scale) + ax_up * (std::sin(a) * 0.0076f * h_scale));
      }
      emit_tube(dst, ring, 0.0018f * h_scale, 0.0018f * h_scale, 6, true, m_clip, joint_id, 0.96f);
    }
  } else {
    const V3 clip_c = ctr + ax_up * (bh * 0.82f) + ax_fwd * (bt + 0.0046f * h_scale);
    emit_box(dst, clip_c, ax_right, ax_up, ax_fwd, {0.044f * h_scale, 0.015f * h_scale, 0.0036f * h_scale}, m_clip, joint_id, 0.96f);
    emit_box(dst, clip_c + ax_up * (0.014f * h_scale) + ax_fwd * (0.0035f * h_scale),
             ax_right, ax_up, ax_fwd, {0.022f * h_scale, 0.011f * h_scale, 0.0024f * h_scale}, m_clip, joint_id, 0.95f);
    for (float rx : {-0.028f, 0.028f}) {
      const V3 rv = clip_c + ax_right * (rx * h_scale) + ax_fwd * (0.0032f * h_scale);
      emit_cylinder(dst, rv, rv + ax_fwd * (0.0022f * h_scale), 0.0026f * h_scale, 0.0024f * h_scale, 8, true, m_clip, joint_id, 0.92f);
    }
  }
  pad_uv_zeros();
}

/// Phase L&H-3 Anatomical Resting Finger Cascade & Natural Clipboard Grip Curl on live posed `Skin_Hands`!
/// Eliminates flat stiff mannequin paddle hands by bending distal MCP/PIP/DIP phalanges into organic
/// physiological resting arcs (`18..36 deg` progressive index-to-pinky curl) or active clipboard grip!
void apply_hero_natural_hand_cascade_and_grip(
    ProceduralSkeleton& skel,
    float curl_left_deg,
    float curl_right_deg,
    float h_scale) {
  for (auto& part : skel.parts) {
    if (part.name != "Skin_Hands") continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 24u || part.vertex_joint_id.size() != nv) continue;

    std::vector<uint8_t> curled_vert(nv, 0u);
    for (int side = 0; side < 2; ++side) {
      const uint8_t target_j = (side == 0) ? 12u : 13u;
      const uint8_t forearm_j = (side == 0) ? 10u : 11u;
      const float curl_deg = (side == 0) ? curl_left_deg : curl_right_deg;
      if (curl_deg < 1.0f) continue;

      // Locate live posed wrist pivot (proximal cuff blended with forearm `10u`/`11u`) & palm centroid
      V3 wrist{}, tip_sum{};
      size_t w_cnt = 0u, h_cnt = 0u;
      std::vector<size_t> h_ids;
      h_ids.reserve(nv / 2u);
      for (size_t i = 0u; i < nv; ++i) {
        const uint8_t ja = part.vertex_joint_id[i];
        const uint8_t jb = (i < part.vertex_joint_id_b.size()) ? part.vertex_joint_id_b[i] : ja;
        const bool is_hand_v = (ja == target_j) || (ja == forearm_j && jb == target_j);
        if (!is_hand_v) continue;
        const V3 v{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        if (ja == target_j) {
          h_ids.push_back(i);
          tip_sum = tip_sum + v;
          ++h_cnt;
        }
        const bool near_wrist = (ja == forearm_j) ||
                                (i < part.vertex_joint_w_a.size() && part.vertex_joint_w_a[i] < 0.85f);
        if (near_wrist) { wrist = wrist + v; ++w_cnt; }
      }
      if (h_cnt < 12u) continue;
      const V3 palm_c = tip_sum * (1.0f / static_cast<float>(h_cnt));
      if (w_cnt >= 3u) {
        wrist = wrist * (1.0f / static_cast<float>(w_cnt));
      } else {
        // Fallback: pick vertex highest / closest to shoulder
        wrist = palm_c + V3{0.0f, 0.085f * h_scale, 0.0f};
      }

      const V3 ax_dist = norm3(palm_c - wrist);  // Wrist -> fingertips longitudinal axis
      // Inward palmar curl axis points toward body midline (`-X` for Left hand, `+X` for Right hand) + slightly anterior
      const V3 pal_hint = norm3({(side == 0) ? -0.82f : 0.82f, 0.10f, 0.56f});
      const V3 ax_palm = norm3(pal_hint - ax_dist * dot3(pal_hint, ax_dist));
      const V3 ax_lat = norm3(cross3(ax_dist, ax_palm));  // Across-knuckles axis (thumb -> pinky!)

      // Measure hand length along `ax_dist` from wrist
      float s_min = 1e9f, s_max = -1e9f;
      for (size_t i : h_ids) {
        const V3 v{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        const float s = dot3(v - wrist, ax_dist);
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
      }
      const float h_len = std::max(0.08f * h_scale, s_max - s_min);
      const float mcp_s = s_min + h_len * 0.48f;  // Knuckle flex line (MCP joints!)

      const float base_rad = curl_deg * (kPi / 180.0f);
      for (size_t i : h_ids) {
        const V3 v{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        const float s = dot3(v - wrist, ax_dist);
        if (s <= mcp_s) continue;
        const float u_f = clamp01((s - mcp_s) / std::max(0.03f * h_scale, s_max - mcp_s));
        // Signed radial->ulnar coordinate (`-` = thumb side, `+` = pinky side) symmetric on BOTH Left & Right hands!
        const float lat_v = dot3(v - palm_c, ax_lat) * ((side == 0) ? 1.0f : -1.0f);
        const float ulnar_01 = clamp01(0.5f + lat_v / (0.054f * h_scale));
        // Concentric anatomical finger cascade: thumb opposes softly (`0.50x`), index (`0.76x`) -> pinky (`1.16x`)
        // curves cleanly toward a unified cradle (kills splayed flat-paddle claws on Lukas Ref 1!)
        const float cascade = 0.50f + 0.66f * std::pow(ulnar_01, 0.88f);
        const float ang_max = base_rad * cascade;
        // Smooth logarithmic polar curl about knuckle line so all phalanges form a continuous natural C-arc
        // without stretching index fingertip past middle fingertip!
        const float eff_ang = ang_max * std::pow(u_f, 1.02f);
        const float ds = std::max(0.0f, s - mcp_s);
        const float r0 = std::max(0.012f * h_scale, std::hypot(ds, 0.006f * h_scale));
        const float r_curl = r0 * (1.0f - 0.14f * std::sin(eff_ang));
        const float s_new = mcp_s + r_curl * std::cos(eff_ang);
        const float p_new = 0.006f * h_scale + r_curl * std::sin(eff_ang) * 0.78f;
        // Progressive lateral adduction pulls all 4 fingertips together into a cohesive anatomical silhouette
        const float l_new = lat_v * (1.0f - 0.64f * std::pow(u_f, 0.85f));
        const V3 wp = wrist + ax_dist * s_new + ax_palm * p_new + ax_lat * l_new;
        part.positions[i * 3u + 0u] = wp.x;
        part.positions[i * 3u + 1u] = wp.y;
        part.positions[i * 3u + 2u] = wp.z;
        curled_vert[i] = 1u;
      }
    }

    // Recompute smooth area-weighted vertex normals ONLY on curled distal finger vertices (`curled_vert[i]`)
    // so `extremity_system.cpp`'s seamless welded wrist-cuff normals remain 100% intact (ZERO dark wrist seam step!)
    if (part.normals.size() == nv * 3u && part.indices.size() >= 3u) {
      std::vector<V3> n_acc(nv, {0.0f, 0.0f, 0.0f});
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const V3 pa{part.positions[a * 3u], part.positions[a * 3u + 1u], part.positions[a * 3u + 2u]};
        const V3 pb{part.positions[b * 3u], part.positions[b * 3u + 1u], part.positions[b * 3u + 2u]};
        const V3 pc{part.positions[c * 3u], part.positions[c * 3u + 1u], part.positions[c * 3u + 2u]};
        const V3 fn = cross3(pb - pa, pc - pa);
        n_acc[a] = n_acc[a] + fn;
        n_acc[b] = n_acc[b] + fn;
        n_acc[c] = n_acc[c] + fn;
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (!curled_vert[i]) continue;
        if (i < part.vertex_joint_w_a.size() && part.vertex_joint_w_a[i] < 0.96f) continue;
        if (len3(n_acc[i]) > 1e-10f) {
          const V3 nn = norm3(n_acc[i]);
          part.normals[i * 3u + 0u] = nn.x;
          part.normals[i * 3u + 1u] = nn.y;
          part.normals[i * 3u + 2u] = nn.z;
        }
      }
    }
  }
}

}  // namespace

void emit_lukas_hero_props(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& low_mesh,
    const ProceduralBoneMesh& out_mesh,
    float h_scale,
    ClothingBuildResult& res) {
  // 1. Sharp 5-sided embroidered olive-green Union Council shield badge w/ gold border & double chevron
  //    stitched cleanly ABOVE his left chest pocket (`+0.136f, 1.294f` — pixel-locked to Ref 1 overlay!)
  emit_union_shield_patch(props, out_mesh, 0.136f, 1.294f, h_scale);

  // 2. Dark-brown saddle leather belt cinched strictly inside the open navy wool coat front gap (ZERO side poke-through!)
  (void)base_mesh;
  emit_under_outer_waist_belt(props, sub, low_mesh, h_scale, 1.004f, false, 0.50f);

  // 2B. Crisp sleeve cuffs: single dark horn button + vertical outer cuff placket slit on both forearms
  //     (1:1 match to 8K back/side reference, flush on live forearm cuff contour across athletic builds!)
  {
    const uint8_t m_btn = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
    const uint8_t m_wool = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
    const size_t onv = out_mesh.positions.size() / 3u;
    const bool has_j = (out_mesh.vertex_joint_id.size() == onv);
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? 1.0f : -1.0f;
      const uint8_t j_fa = (side == 0) ? 10u : 11u;
      V3 csum{};
      size_t ccnt = 0u;
      for (size_t i = 0u; i < onv; ++i) {
        if (has_j && out_mesh.vertex_joint_id[i] != j_fa) continue;
        const float px = out_mesh.positions[i * 3u], py = out_mesh.positions[i * 3u + 1u], pz = out_mesh.positions[i * 3u + 2u];
        if (sx * px > 0.16f * h_scale && std::fabs(py / h_scale - 0.884f) < 0.022f) {
          csum = csum + V3{px, py, pz};
          ++ccnt;
        }
      }
      if (ccnt >= 4u) {
        const V3 cc = csum * (1.0f / static_cast<float>(ccnt));
        // Measure actual live forearm cuff radius around `cc` so cuff slit & single dark horn button
        // sit 100% flush on athletic OR lean wrists with ZERO floating or clipping!
        float r_sum = 0.0f;
        size_t r_cnt = 0u;
        for (size_t i = 0u; i < onv; ++i) {
          if (has_j && out_mesh.vertex_joint_id[i] != j_fa) continue;
          const float px = out_mesh.positions[i * 3u], py = out_mesh.positions[i * 3u + 1u], pz = out_mesh.positions[i * 3u + 2u];
          if (sx * px <= 0.16f * h_scale || std::fabs(py / h_scale - 0.878f) > 0.024f) continue;
          r_sum += std::hypot(px - cc.x, pz - cc.z);
          ++r_cnt;
        }
        const float r_cuff = std::max(0.032f * h_scale, (r_cnt >= 4u) ? (r_sum / static_cast<float>(r_cnt)) : (0.041f * h_scale));
        const V3 cuff_n = norm3({sx * 0.76f, 0.0f, -0.65f});
        const V3 cuff_t = norm3(cross3({0.0f, 1.0f, 0.0f}, cuff_n));
        const float base_y = std::clamp(cc.y - 0.004f * h_scale, 0.862f * h_scale, 0.896f * h_scale);
        const V3 base_pt{cc.x + cuff_n.x * r_cuff, base_y, cc.z + cuff_n.z * r_cuff};
        // Vertical outer placket slit + single dark horn button centered on outer cuff lapel
        const V3 slit_c = base_pt + cuff_n * (0.0004f * h_scale);
        emit_box(props, slit_c, cuff_t, {0.0f, 1.0f, 0.0f}, cuff_n,
                 {0.0036f * h_scale, 0.0175f * h_scale, 0.0014f * h_scale}, m_btn, j_fa, 0.56f);
        const V3 btn_c = slit_c + V3{0.0f, 0.0065f * h_scale, 0.0f} + cuff_n * (0.0020f * h_scale);
        emit_cylinder(props, btn_c, btn_c + cuff_n * (0.0034f * h_scale),
                      0.0052f * h_scale, 0.0048f * h_scale, 10, true, m_btn, j_fa, 0.66f);
        // Subtle stitched cuff edge band (conformal posterior-lateral trim above cuff hem)
        const V3 band_c = slit_c + V3{0.0f, -0.006f * h_scale, 0.0f};
        emit_box(props, band_c, cuff_t, {0.0f, 1.0f, 0.0f}, cuff_n,
                 {0.016f * h_scale, 0.0011f * h_scale, 0.0011f * h_scale}, m_wool, j_fa, 0.76f);
      }
    }
  }

  // 2C. Back-view Lukas chore jacket tailoring (8K back reference 1:1!):
  //     - Subtle rectangular tone-on-tone woven label box below center back collar
  //     - Double-needle curved set-in sleeve seams along posterior shoulder armholes
  //     - Flat straight bottom hem topstitch (no back vent!)
  {
    const uint8_t m_wool = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
    const float y_lbl = 1.396f * h_scale;
    const float lbl_hw = 0.0165f * h_scale;
    const float lbl_hh = 0.0205f * h_scale;
    const float lbl_z = sample_garment_back_z(out_mesh, 0.0f, y_lbl, h_scale, -0.125f * h_scale);
    constexpr int kLU = 2;
    constexpr int kLV = 2;
    std::vector<V3> lpts(static_cast<size_t>((kLU + 1) * (kLV + 1)));
    std::vector<V3> lnrm(lpts.size());
    for (int r = 0; r <= kLV; ++r) {
      const float y = y_lbl + (-1.0f + 2.0f * static_cast<float>(r) / static_cast<float>(kLV)) * lbl_hh;
      for (int c = 0; c <= kLU; ++c) {
        // Right-to-left column ordering => T_u x T_v = -Z so outer `ao=0.84` face faces backward (-Z)!
        const float x = -(-1.0f + 2.0f * static_cast<float>(c) / static_cast<float>(kLU)) * lbl_hw;
        const float zs = std::clamp(sample_garment_back_z(out_mesh, x, y, h_scale, lbl_z),
                                    lbl_z - 0.008f * h_scale, lbl_z + 0.008f * h_scale);
        const size_t k = static_cast<size_t>(r * (kLU + 1) + c);
        lpts[k] = {x, y, zs - 0.0004f * h_scale};
        lnrm[k] = norm3({0.0f, 0.0f, -1.0f});
      }
    }
    emit_thick_cloth_sheet(props, lpts, lnrm, kLU, kLV, 0.0012f * h_scale, m_wool, 2u, 0.84f, 0.42f, false);
    // Delicate tone-on-tone topstitch perimeter outline around the back label box
    const std::vector<V3> l_rim{
        {-(lbl_hw + 0.0012f * h_scale), y_lbl + lbl_hh + 0.0012f * h_scale, std::clamp(sample_garment_back_z(out_mesh, -lbl_hw, y_lbl + lbl_hh, h_scale, lbl_z), lbl_z - 0.009f * h_scale, lbl_z + 0.006f * h_scale) - 0.0015f * h_scale},
        { (lbl_hw + 0.0012f * h_scale), y_lbl + lbl_hh + 0.0012f * h_scale, std::clamp(sample_garment_back_z(out_mesh,  lbl_hw, y_lbl + lbl_hh, h_scale, lbl_z), lbl_z - 0.009f * h_scale, lbl_z + 0.006f * h_scale) - 0.0015f * h_scale},
        { (lbl_hw + 0.0012f * h_scale), y_lbl - lbl_hh - 0.0012f * h_scale, std::clamp(sample_garment_back_z(out_mesh,  lbl_hw, y_lbl - lbl_hh, h_scale, lbl_z), lbl_z - 0.009f * h_scale, lbl_z + 0.006f * h_scale) - 0.0015f * h_scale},
        {-(lbl_hw + 0.0012f * h_scale), y_lbl - lbl_hh - 0.0012f * h_scale, std::clamp(sample_garment_back_z(out_mesh, -lbl_hw, y_lbl - lbl_hh, h_scale, lbl_z), lbl_z - 0.009f * h_scale, lbl_z + 0.006f * h_scale) - 0.0015f * h_scale},
    };
    emit_tube(props, l_rim, 0.00085f * h_scale, 0.00085f * h_scale, 5, true, m_wool, 2u, 0.68f);

    // Double-needle curved set-in sleeve seams around posterior shoulder / back armhole (both sides)
    for (float sx : {-1.0f, 1.0f}) {
      constexpr int kSeamN = 9;
      std::vector<V3> seam_a, seam_b;
      seam_a.reserve(kSeamN + 1);
      seam_b.reserve(kSeamN + 1);
      for (int si = 0; si <= kSeamN; ++si) {
        const float t = static_cast<float>(si) / static_cast<float>(kSeamN);
        const float arc = t * kPi * 0.74f;
        const float xh = sx * (0.118f + 0.044f * std::sin(arc) - 0.018f * t * t);
        const float yh = 1.442f - 0.242f * t;
        const float z_ref = sample_garment_back_z(out_mesh, sx * 0.095f * h_scale, yh * h_scale, h_scale, -0.125f * h_scale);
        const float zb = std::clamp(sample_garment_back_z(out_mesh, xh * h_scale, yh * h_scale, h_scale, z_ref),
                                    z_ref - 0.024f * h_scale, z_ref + 0.016f * h_scale);
        seam_a.push_back({xh * h_scale, yh * h_scale, zb - 0.0011f * h_scale});
        seam_b.push_back({(xh + sx * 0.0024f) * h_scale, (yh - 0.0018f) * h_scale, zb - 0.0011f * h_scale});
      }
      emit_tube(props, seam_a, 0.00095f * h_scale, 0.00095f * h_scale, 5, false, m_wool, 2u, 0.72f, true);
      emit_tube(props, seam_b, 0.00095f * h_scale, 0.00095f * h_scale, 5, false, m_wool, 2u, 0.72f, true);
    }

    // Flat straight back hem topstitch ridge sitting 5 mm above bottom coat hem (no back vent!)
    std::vector<V3> hem_st;
    constexpr int kHemN = 8;
    hem_st.reserve(kHemN + 1);
    const float y_hem = 0.840f * h_scale;
    const float z_hem_ref = sample_garment_back_z(out_mesh, 0.0f, y_hem, h_scale, -0.115f * h_scale);
    for (int hi = 0; hi <= kHemN; ++hi) {
      const float xh = (-1.0f + 2.0f * static_cast<float>(hi) / static_cast<float>(kHemN)) * 0.105f;
      const float zb = std::clamp(sample_garment_back_z(out_mesh, xh * h_scale, y_hem, h_scale, z_hem_ref),
                                  z_hem_ref - 0.018f * h_scale, z_hem_ref + 0.014f * h_scale);
      hem_st.push_back({xh * h_scale, y_hem, zb - 0.0010f * h_scale});
    }
    emit_tube(props, hem_st, 0.00090f * h_scale, 0.00090f * h_scale, 5, false, m_wool, 1u, 0.74f, true);
  }

  // 3. Rugged Black Motorola-Style BaunaMesh Radio clipped neatly to Lukas's belt/open-coat border (`+0.118f`)!
  //    Adapts cleanly to broader athletic V-taper chest: samples BOTH jeans (`low_mesh`) and wool coat (`out_mesh`)
  //    so radio sits 100% proud of belt/coat edge with ZERO coat clipping or floating air gap!
  const uint8_t m_rad = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_hw  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float rx = 0.118f * h_scale;
  const float ry = 0.996f * h_scale;
  const float low_z = sample_garment_front_z(low_mesh, rx, ry, h_scale, 0.098f * h_scale);
  const float coat_z = sample_garment_front_z(out_mesh, rx, ry, h_scale, -1e8f);
  const float rz = std::max(low_z + 0.019f * h_scale, coat_z + 0.017f * h_scale);
  // Main rugged housing tilted cleanly along hip/waist contour (`+30 deg` yaw wrapping torso!)
  const V3 ax_x{0.86f, 0.0f, -0.51f};
  const V3 ax_y{0.0f, 1.0f, 0.0f};
  const V3 ax_z{0.51f, 0.0f, 0.86f};
  emit_box(props, {rx, ry, rz}, ax_x, ax_y, ax_z,
           {0.0205f * h_scale, 0.054f * h_scale, 0.0145f * h_scale}, m_rad, 1u, 0.66f);
  // Lower heavy-duty battery pack base & molded shoulder bevel ring
  const V3 rbot = V3{rx, ry, rz} - ax_y * (0.046f * h_scale) - ax_z * (0.0022f * h_scale);
  emit_box(props, rbot, ax_x, ax_y, ax_z,
           {0.0190f * h_scale, 0.016f * h_scale, 0.0156f * h_scale}, m_rad, 1u, 0.58f);
  // Recessed dark speaker grille frame + 6 crisp horizontal speaker louvers on front face!
  const V3 rface = V3{rx, ry, rz} + ax_z * (0.0150f * h_scale);
  emit_box(props, rface + ax_y * (-0.012f * h_scale), ax_x, ax_y, ax_z,
           {0.0148f * h_scale, 0.025f * h_scale, 0.0014f * h_scale}, m_rad, 1u, 0.50f);
  for (int sl = 0; sl < 6; ++sl) {
    const float sy = (-0.032f + static_cast<float>(sl) * 0.0060f) * h_scale;
    emit_box(props, rface + V3{0.0f, sy, 0.0f}, ax_x, ax_y, ax_z,
             {0.0138f * h_scale, 0.0014f * h_scale, 0.0018f * h_scale}, m_hw, 1u, 0.72f);
  }
  // Upper metallic/glass display window & tactile keypad bevel
  emit_box(props, rface + ax_y * (0.025f * h_scale), ax_x, ax_y, ax_z,
           {0.0132f * h_scale, 0.0125f * h_scale, 0.0018f * h_scale}, m_hw, 1u, 0.84f);
  // Small warm-red TX status LED on upper-left corner of radio front bezel
  emit_box(props, rface + ax_x * (-0.0145f * h_scale) + ax_y * (0.014f * h_scale) + ax_z * (0.0012f * h_scale),
           ax_x, ax_y, ax_z, {0.0022f * h_scale, 0.0022f * h_scale, 0.0014f * h_scale}, m_hw, 1u, 0.48f);
  // Lateral Push-To-Talk (PTT) side button bar
  emit_box(props, V3{rx, ry + 0.006f * h_scale, rz} + ax_x * (0.022f * h_scale), ax_x, ax_y, ax_z,
           {0.0024f * h_scale, 0.018f * h_scale, 0.006f * h_scale}, m_rad, 1u, 0.60f);
  // Dual top rotary volume/channel knobs + flexible 13.5 cm tapered whip antenna
  emit_cylinder(props, {rx + 0.008f * h_scale, ry + 0.054f * h_scale, rz},
                {rx + 0.008f * h_scale, ry + 0.069f * h_scale, rz},
                0.0058f * h_scale, 0.0050f * h_scale, 8, true, m_rad, 1u, 0.68f);
  emit_cylinder(props, {rx - 0.008f * h_scale, ry + 0.054f * h_scale, rz},
                {rx - 0.005f * h_scale, ry + 0.187f * h_scale, rz - 0.004f * h_scale},
                0.0028f * h_scale, 0.0014f * h_scale, 8, true, m_rad, 1u, 0.66f);
  emit_cylinder(props, {rx - 0.008f * h_scale, ry + 0.053f * h_scale, rz},
                {rx - 0.008f * h_scale, ry + 0.064f * h_scale, rz},
                0.0052f * h_scale, 0.0036f * h_scale, 8, true, m_rad, 1u, 0.62f);
  res.prop_primitives += 18u;
}

void emit_hannah_stethoscope(
    ProceduralBoneMesh& props,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    float h_scale,
    ClothingBuildResult& res) {
  const uint8_t m_tube = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_stl  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_wht  = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

  // Curved Full-Size Littmann Dual-Head Stethoscope draping freely AROUND neck base & over vest shoulders!
  // Default orientation matches Reference Photo 3 (chestpiece viewer's RIGHT `+X`, wide U-binaurals viewer's LEFT `-X`);
  // `attach_hero_handheld_clipboard_after_pose` mirrors cleanly for Reference Photo 2 (`hannah_clinic_hip_clipboard`)!
  // Phase H27 Wider Shoulder-to-Vest Littmann Stethoscope Drape (Ref 2 & Ref 3!):
  // Flairs smoothly outward onto the navy vest panels instead of squeezing inside the white V-neck,
  // seating both the stainless chestpiece & wide U-binaurals cleanly ABOVE trauma pouch & Ref 3 clipboard!
  std::vector<V3> steth;
  for (int i = 0; i <= 30; ++i) {
    const float u = static_cast<float>(i) / 30.0f;
    const float a = 0.16f * kPi + u * 1.68f * kPi;
    const float t_l = (u < 0.34f) ? (1.0f - u / 0.34f) : 0.0f;
    const float t_r = (u > 0.66f) ? (1.0f - (1.0f - u) / 0.34f) : 0.0f;
    const float drop_l = 0.118f * h_scale * t_l;
    const float drop_r = 0.106f * h_scale * t_r;
    const float vest_flare = 0.032f * h_scale * std::pow(t_l + t_r, 0.85f);
    const float side_sgn = (std::sin(a) >= 0.0f) ? 1.0f : -1.0f;
    const float post_w = smoothstep01(0.08f, -0.58f, std::cos(a));
    const float rx_off = (0.024f + (0.007f - 0.024f) * post_w) * h_scale;
    const float rz_off = (0.021f + (0.008f - 0.021f) * post_w) * h_scale;
    const float trap_slope = 0.012f * h_scale * std::pow(std::max(0.0f, std::cos(a)), 0.70f) + 0.026f * h_scale * post_w;
    const float x = na.cx + std::sin(a) * (na.rx + rx_off) + side_sgn * vest_flare;
    const float y = na.y_base + 0.014f * h_scale - trap_slope - (drop_l + drop_r);
    float z = na.cz + std::cos(a) * (na.rz + rz_off);
    if (std::cos(a) > 0.02f && y < 1.515f * h_scale) {
      z = std::max(z, sample_garment_front_z(live_chest_ref, x, y, h_scale, z) + 0.0085f * h_scale);
    }
    steth.push_back({x, y, z});
  }
  emit_tube(props, steth, 0.0045f * h_scale, 0.0045f * h_scale, 8, false, m_tube, 2u, 0.70f, true);

  // Dual-head polished stainless steel bell + dark non-chill rim + white diaphragm chestpiece (`+X` -> viewer's RIGHT!)
  // Seated proudly ABOVE the chest trauma shears pouch so the stainless bell shines unobstructed in Ref 2 & Ref 3!
  const V3 cp_end = steth.front();
  const V3 cp{cp_end.x, cp_end.y - 0.012f * h_scale,
              live_z_multi(live_chest_ref, &out_mesh, &base_mesh, cp_end.x / h_scale, (cp_end.y - 0.012f * h_scale) / h_scale, h_scale, 0.0140f)};
  emit_cylinder(props, cp - V3{0, 0, 0.0040f * h_scale}, cp + V3{0, 0, 0.0080f * h_scale},
                0.0225f * h_scale, 0.0225f * h_scale, 18, true, m_stl, 2u, 0.96f);
  emit_cylinder(props, cp + V3{0, 0, 0.0075f * h_scale}, cp + V3{0, 0, 0.0105f * h_scale},
                0.0205f * h_scale, 0.0205f * h_scale, 18, true, m_tube, 2u, 0.68f);  // Non-chill black rubber bezel ring!
  emit_cylinder(props, cp + V3{0, 0, 0.0095f * h_scale}, cp + V3{0, 0, 0.0115f * h_scale},
                0.0175f * h_scale, 0.0175f * h_scale, 16, true, m_wht, 2u, 0.96f);  // Crisp white diaphragm membrane!

  // Full-size Littmann U-shaped brushed stainless binaural spring & curved ear-tubes (`~7.4 cm` wide span, Ref 2 & 3!)
  const V3 bin = steth.back();
  const float z_bin_base = live_z_multi(live_chest_ref, &out_mesh, &base_mesh, bin.x / h_scale, (bin.y - 0.045f * h_scale) / h_scale, h_scale, 0.0180f);
  // Moulded matte-black acoustic Y-junction collar + arched brushed-steel binaural tension leaf spring!
  emit_cylinder(props, {bin.x, bin.y + 0.008f * h_scale, std::max(bin.z, z_bin_base) + 0.001f * h_scale},
                {bin.x, bin.y - 0.014f * h_scale, std::max(bin.z, z_bin_base) + 0.003f * h_scale},
                0.0068f * h_scale, 0.0076f * h_scale, 10, true, m_tube, 2u, 0.66f);
  {
    std::vector<V3> spring_arc{
        {bin.x - 0.025f * h_scale, bin.y - 0.026f * h_scale, std::max(bin.z, z_bin_base) + 0.004f * h_scale},
        {bin.x - 0.012f * h_scale, bin.y - 0.012f * h_scale, std::max(bin.z, z_bin_base) + 0.005f * h_scale},
        {bin.x,                    bin.y - 0.008f * h_scale, std::max(bin.z, z_bin_base) + 0.005f * h_scale},
        {bin.x + 0.012f * h_scale, bin.y - 0.012f * h_scale, std::max(bin.z, z_bin_base) + 0.005f * h_scale},
        {bin.x + 0.025f * h_scale, bin.y - 0.026f * h_scale, std::max(bin.z, z_bin_base) + 0.004f * h_scale},
    };
    emit_tube(props, spring_arc, 0.0018f * h_scale, 0.0032f * h_scale, 6, false, m_stl, 2u, 0.94f, true);
  }
  for (float bs : {-1.0f, 1.0f}) {
    std::vector<V3> arm;
    arm.push_back(bin);
    arm.push_back({bin.x + bs * 0.022f * h_scale, bin.y - 0.014f * h_scale, std::max(bin.z, z_bin_base) + 0.003f * h_scale});
    arm.push_back({bin.x + bs * 0.036f * h_scale, bin.y - 0.048f * h_scale, std::max(bin.z, z_bin_base) + 0.005f * h_scale});
    arm.push_back({bin.x + bs * 0.032f * h_scale, bin.y - 0.088f * h_scale, std::max(bin.z, z_bin_base) + 0.006f * h_scale});
    const V3 tip{bin.x + bs * 0.018f * h_scale, bin.y - 0.102f * h_scale, std::max(bin.z, z_bin_base) + 0.007f * h_scale};
    arm.push_back(tip);
    emit_tube(props, arm, 0.0026f * h_scale, 0.0026f * h_scale, 6, false, m_stl, 2u, 0.95f, true);
    // Soft off-white contoured ear-tip olive angled medially
    emit_cylinder(props, tip, tip + V3{-bs * 0.0075f * h_scale, -0.003f * h_scale, 0.001f * h_scale},
                  0.0056f * h_scale, 0.0040f * h_scale, 8, true, m_wht, 2u, 0.94f);
  }
  res.prop_primitives += 7u;
}

void emit_hannah_hero_props(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const ProceduralBoneMesh& base_mesh,
    const ProceduralBoneMesh& out_mesh,
    const ProceduralBoneMesh& live_chest_ref,
    float h_scale,
    ClothingBuildResult& res) {
  (void)na;
  (void)live_chest_ref;
  // 1. Exposed metallic toothed front vest zippers + diagonal hip cargo pocket zippers!
  emit_hannah_vest_zippers(props, out_mesh, h_scale);

  // 2. Chest Trauma Organizer Pouch with Curved Trauma Shears, Gauze Pack & Pen!
  emit_hannah_chest_trauma_tools(props, out_mesh, h_scale);

  // 3. Black Nylon Tactical Web Belt cinched strictly inside the open vest center gap (NEVER pokes out vest sides!)
  emit_under_outer_waist_belt(props, sub, base_mesh, h_scale, 1.005f, true, 0.46f);

  // 4. Organic Draped & Folded Sky-Blue Nitrile Exam Gloves tucked neatly viewer-left of belt buckle (Ref 2 & 3!)
  emit_organic_nitrile_gloves(props, base_mesh, -0.084f, 1.005f, h_scale);

  res.prop_primitives += 16u;
}

/// Emits Hannah's realistic soft gathered fabric scrunchie / pleated hair-tie hugging her live
/// occipital ponytail gather (measured directly from `Hair_Scalp` GearLeather core vertices so it
/// NEVER floats on 90y geriatric nape-bun builds and NEVER clips the cranium or ponytail strands!).
void emit_hannah_ponytail_scrunchie(
    ProceduralBoneMesh& props, const ProceduralSkeleton& skel, float h_scale,
    ClothingBuildResult& res, uint8_t fabric_mat, float base_ao, float fullness_01) {
  const ProceduralBoneMesh* scalp = nullptr;
  const ProceduralBoneMesh* head_m = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Hair_Scalp" && !p.positions.empty()) scalp = &p;
    else if ((p.name == "Head" || p.name == "Skin_Face") && !p.positions.empty() && !head_m) head_m = &p;
  }
  if (!scalp) return;
  const size_t snv = scalp->positions.size() / 3u;
  if (snv < 16u || scalp->vertex_material.size() != snv) return;

  const uint8_t kTieMat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  std::vector<V3> tie_pts;
  tie_pts.reserve(384u);
  V3 tie_sum{};
  for (size_t i = 0u; i < snv; ++i) {
    if (scalp->vertex_material[i] != kTieMat) continue;
    const V3 vp{scalp->positions[i * 3u], scalp->positions[i * 3u + 1u], scalp->positions[i * 3u + 2u]};
    if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) continue;
    tie_pts.push_back(vp);
    tie_sum = tie_sum + vp;
  }
  if (tie_pts.size() < 16u) return;

  const V3 tie_ctr = tie_sum * (1.0f / static_cast<float>(tie_pts.size()));
  V3 head_c{0.0f, tie_ctr.y - 0.032f * h_scale, tie_ctr.z + 0.095f * h_scale};
  if (head_m) {
    V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0u; i + 2u < head_m->positions.size(); i += 3u) {
      hmn.x = std::min(hmn.x, head_m->positions[i]);      hmx.x = std::max(hmx.x, head_m->positions[i]);
      hmn.y = std::min(hmn.y, head_m->positions[i + 1u]); hmx.y = std::max(hmx.y, head_m->positions[i + 1u]);
      hmn.z = std::min(hmn.z, head_m->positions[i + 2u]); hmx.z = std::max(hmx.z, head_m->positions[i + 2u]);
    }
    if (hmn.x < 1e8f) head_c = (hmn + hmx) * 0.5f;
  }
  const V3 tie_axis = norm3(tie_ctr - head_c);
  V3 e1 = norm3(cross3({0.0f, 1.0f, 0.0f}, tie_axis));
  if (e1.x < 0.0f) e1 = e1 * -1.0f;
  V3 e2 = norm3(cross3(tie_axis, e1));
  if (e2.y < 0.0f) e2 = e2 * -1.0f;

  float r_cx = 0.0f, r_cy = 0.0f;
  for (const V3& vp : tie_pts) {
    const V3 d = vp - tie_ctr;
    r_cx = std::max(r_cx, std::fabs(dot3(d, e1)));
    r_cy = std::max(r_cy, std::fabs(dot3(d, e2)));
  }
  const float rx_in = std::clamp(r_cx - 0.0004f * h_scale, 0.0170f * h_scale, 0.0255f * h_scale);
  const float ry_in = std::clamp(r_cy - 0.0004f * h_scale, 0.0160f * h_scale, 0.0245f * h_scale);
  const float full = clampf(fullness_01, 0.45f, 1.15f);
  const V3 sc_ctr = tie_ctr + tie_axis * (0.0018f * h_scale);

  // Closed watertight 64x16 gathered fabric scrunchie (asymmetric pinched ruche pleats, flat occipital seat).
  constexpr int kU = 64, kV = 16;
  const uint32_t vb = static_cast<uint32_t>(props.positions.size() / 3u);
  const bool is_dark_mat = (fabric_mat == kTieMat);
  std::vector<V3> ring_p(static_cast<size_t>(kU * kV));
  std::vector<float> ring_ao(static_cast<size_t>(kU * kV), base_ao);
  for (int iu = 0; iu < kU; ++iu) {
    const float a = (2.0f * kPi * static_cast<float>(iu)) / static_cast<float>(kU);
    const float ca = std::cos(a), sa = std::sin(a);
    const float pleat_s = 0.44f * std::sin(11.0f * a + 0.35f) + 0.28f * std::cos(17.0f * a - 0.75f) +
                          0.16f * std::sin(23.0f * a + 1.40f) + 0.12f * std::cos(7.0f * a - 0.50f);
    const float p01 = clamp01(0.5f + 0.5f * pleat_s);
    const float valley = std::pow(1.0f - p01, 1.70f), crest = std::pow(p01, 1.10f);
    const float ax_u = (0.00095f * std::sin(9.0f * a + 0.6f) + 0.00060f * std::cos(15.0f * a - 0.4f)) * full * h_scale;
    const V3 rad_d = norm3(e1 * ca + e2 * sa);
    const float r_bu = std::hypot(rx_in * ca, ry_in * sa);
    const float tr_rad = (0.0028f + (0.0018f + 0.0024f * crest - 0.0011f * valley) * full) * h_scale;
    const float tr_ax = (0.0044f + (0.0016f + 0.0019f * crest - 0.0009f * valley) * full) * h_scale;
    const float maj_r = r_bu + tr_rad * 0.74f;
    const V3 c_u = sc_ctr + e1 * (ca * maj_r * (rx_in / std::max(1e-5f, r_bu))) +
                   e2 * (sa * maj_r * (ry_in / std::max(1e-5f, r_bu))) + tie_axis * ax_u;
    for (int iv = 0; iv < kV; ++iv) {
      const float b = (2.0f * kPi * static_cast<float>(iv)) / static_cast<float>(kV);
      const float cb = std::cos(b), sb = std::sin(b), outer_w = clamp01(cb);
      const float occ_flat = (sb < 0.0f) ? 0.80f : 1.06f;
      const float tuck = 1.0f - 0.14f * valley * outer_w - 0.07f * std::exp(-std::pow(sb / 0.24f, 2.0f)) * outer_w;
      const size_t k = static_cast<size_t>(iu * kV + iv);
      ring_p[k] = c_u + rad_d * (cb * tr_rad * tuck) + tie_axis * (sb * tr_ax * occ_flat * (1.0f + 0.14f * crest * outer_w));
      const float fold_ao = base_ao + 0.045f * crest * outer_w - 0.105f * valley - 0.045f * clamp01(-cb);
      ring_ao[k] = is_dark_mat ? clampf(fold_ao, 0.48f, 0.72f) : clampf(fold_ao, 0.70f, 0.94f);
    }
  }
  std::vector<V3> n_acc(ring_p.size(), {0.0f, 0.0f, 0.0f});
  for (int iu = 0; iu < kU; ++iu) {
    const int iun = (iu + 1) % kU;
    for (int iv = 0; iv < kV; ++iv) {
      const int ivn = (iv + 1) % kV;
      const uint32_t a0 = static_cast<uint32_t>(iu * kV + iv), a1 = static_cast<uint32_t>(iu * kV + ivn);
      const uint32_t b0 = static_cast<uint32_t>(iun * kV + iv), b1 = static_cast<uint32_t>(iun * kV + ivn);
      const V3 f1 = cross3(ring_p[b0] - ring_p[a0], ring_p[b1] - ring_p[a0]);
      const V3 f2 = cross3(ring_p[b1] - ring_p[a0], ring_p[a1] - ring_p[a0]);
      n_acc[a0] = n_acc[a0] + f1 + f2; n_acc[b0] = n_acc[b0] + f1; n_acc[b1] = n_acc[b1] + f1 + f2; n_acc[a1] = n_acc[a1] + f2;
    }
  }
  for (size_t k = 0u; k < ring_p.size(); ++k) push_vert(props, ring_p[k], norm3(n_acc[k]), fabric_mat, 4u, ring_ao[k]);
  for (int iu = 0; iu < kU; ++iu) {
    const int iun = (iu + 1) % kU;
    for (int iv = 0; iv < kV; ++iv) {
      const int ivn = (iv + 1) % kV;
      const uint32_t a0 = vb + static_cast<uint32_t>(iu * kV + iv), a1 = vb + static_cast<uint32_t>(iu * kV + ivn);
      const uint32_t b0 = vb + static_cast<uint32_t>(iun * kV + iv), b1 = vb + static_cast<uint32_t>(iun * kV + ivn);
      props.indices.insert(props.indices.end(), {a0, b0, b1, a0, b1, a1});
    }
  }
  std::vector<V3> gather_seam;
  gather_seam.reserve(32u);
  for (int iu = 0; iu < 32; ++iu) {
    const float a = (2.0f * kPi * static_cast<float>(iu)) / 32.0f;
    const float ro = (0.0040f + 0.0018f * full * (0.5f + 0.22f * std::sin(11.0f * a + 0.35f) + 0.14f * std::cos(17.0f * a - 0.75f))) * h_scale;
    gather_seam.push_back(sc_ctr + e1 * (std::cos(a) * (rx_in + ro)) + e2 * (std::sin(a) * (ry_in + ro)) +
                          tie_axis * (0.0005f * std::sin(9.0f * a) * h_scale));
  }
  emit_tube(props, gather_seam, 0.00085f * h_scale, 0.00085f * h_scale, 5, true, fabric_mat, 4u, is_dark_mat ? 0.54f : 0.76f);
  res.prop_primitives += 2u;
}

/// Emits photographic sneaker micro-details flush onto Hannah's live low-top / athletic sneakers:
/// metallic lace eyelets, tied shoelace bow + aglets, 360-deg foxing welt, quarter seams & heel pull-tab.
void emit_hannah_sneaker_micro_details(
    ProceduralBoneMesh& props, const ProceduralSkeleton& skel, float h_scale,
    uint8_t upper_mat, uint8_t lace_mat, bool is_trail_height, ClothingBuildResult& res) {
  const ProceduralBoneMesh* feet = nullptr;
  bool has_footwear = false;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Feet" && !p.positions.empty()) feet = &p;
    else if (p.name == "Clothing_Footwear" && !p.positions.empty()) has_footwear = true;
  }
  if (!has_footwear) return;
  const uint8_t m_metal = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_foot = (side == 0) ? 18u : 19u;
    V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
    if (feet) {
      for (size_t i = 0u; i + 2u < feet->positions.size(); i += 3u) {
        const float x = feet->positions[i];
        if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
        fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
        fmin.y = std::min(fmin.y, feet->positions[i + 1u]); fmax.y = std::max(fmax.y, feet->positions[i + 1u]);
        fmin.z = std::min(fmin.z, feet->positions[i + 2u]); fmax.z = std::max(fmax.z, feet->positions[i + 2u]);
      }
    }
    if (fmin.x > 1e8f) {
      fmin = {sx > 0.0f ? 0.055f * h_scale : -0.145f * h_scale, 0.0f, -0.065f * h_scale};
      fmax = {sx > 0.0f ? 0.145f * h_scale : -0.055f * h_scale, 0.095f * h_scale, 0.175f * h_scale};
    }
    const float cx = 0.5f * (fmin.x + fmax.x), rx = std::max(0.045f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.0068f * h_scale);
    const float z0 = fmin.z - 0.011f * h_scale, z1 = fmax.z + 0.014f * h_scale;
    const float y_sole = std::max(0.0f, fmin.y - 0.003f * h_scale) + (is_trail_height ? 0.024f : 0.020f) * h_scale;
    const float y_cuff = y_sole + (is_trail_height ? 0.072f : 0.058f) * h_scale;
    std::vector<V3> es_l, es_r;
    for (int li = 0; li < 5; ++li) {
      const float t = static_cast<float>(li) / 4.0f;
      const float ly = y_sole + (0.034f + 0.023f * t) * h_scale, lz = z0 + (0.156f - 0.036f * t) * h_scale;
      const float lw = rx * (0.43f - 0.05f * t);
      for (float es : {-1.0f, 1.0f}) {
        const V3 ep{cx + es * (lw + 0.0022f * h_scale), ly + 0.0018f * h_scale, lz - 0.0012f * h_scale};
        const V3 en = norm3({es * 0.28f, 0.86f, 0.42f});
        emit_cylinder(props, ep - en * (0.0005f * h_scale), ep + en * (0.0014f * h_scale),
                      0.0030f * h_scale, 0.0026f * h_scale, 8, true, m_metal, j_foot, 0.88f);
        (es < 0.0f ? es_l : es_r).push_back(ep + V3{es * 0.0042f * h_scale, -0.0010f * h_scale, 0.0006f * h_scale});
      }
    }
    emit_tube(props, es_l, 0.0011f * h_scale, 0.0011f * h_scale, 5, false, upper_mat, j_foot, 0.84f, true);
    emit_tube(props, es_r, 0.0011f * h_scale, 0.0011f * h_scale, 5, false, upper_mat, j_foot, 0.84f, true);
    const V3 kc{cx, y_sole + 0.0595f * h_scale, z0 + 0.1185f * h_scale};
    emit_box(props, kc, {1, 0, 0}, {0, 0.84f, 0.54f}, {0, -0.54f, 0.84f},
             {0.0056f * h_scale, 0.0038f * h_scale, 0.0036f * h_scale}, lace_mat, j_foot, 0.94f);
    for (float bs : {-1.0f, 1.0f}) {
      std::vector<V3> bow;
      for (int k = 0; k <= 10; ++k) {
        const float u = static_cast<float>(k) / 10.0f, ang = u * kPi;
        bow.push_back(kc + V3{bs * (0.0035f + 0.0175f * std::sin(ang)) * h_scale,
                              (0.0042f * std::sin(ang * 1.1f) - 0.0075f * u) * h_scale,
                              (0.0045f * std::sin(ang) + 0.0030f * (1.0f - std::cos(ang))) * h_scale});
      }
      emit_tube(props, bow, 0.0020f * h_scale, 0.0014f * h_scale, 6, false, lace_mat, j_foot, 0.95f, true);
      const V3 t0 = kc + V3{bs * 0.003f * h_scale, -0.001f * h_scale, 0.001f * h_scale};
      const V3 t1 = kc + V3{bs * 0.013f * h_scale, -0.011f * h_scale, 0.011f * h_scale};
      const V3 t2 = kc + V3{bs * 0.020f * h_scale, -0.023f * h_scale, 0.017f * h_scale};
      emit_tube(props, {t0, t1, t2}, 0.0018f * h_scale, 0.0013f * h_scale, 6, false, lace_mat, j_foot, 0.93f, true);
      emit_cylinder(props, t2, t2 + norm3(t2 - t1) * (0.0068f * h_scale), 0.0016f * h_scale, 0.0014f * h_scale, 6, true, m_metal, j_foot, 0.90f);
    }
    const float zc = 0.5f * (z1 + z0), rz = std::max(0.040f * h_scale, 0.5f * (z1 - z0));
    std::vector<V3> welt;
    for (int s = 0; s < 32; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / 32.0f, ca = std::cos(ang), sa = std::sin(ang);
      const float w = 1.0f - 0.14f * std::exp(-std::pow((sa + 0.08f) / 0.32f, 2.0f));
      const float rxl = rx * 1.042f * w * (1.0f - 0.20f * smoothstep01(0.40f, 1.0f, sa)) * (1.0f - 0.16f * smoothstep01(0.45f, 1.0f, -sa));
      welt.push_back({cx + ca * rxl, y_sole + 0.0014f * h_scale, zc + sa * (rz + 0.0010f * h_scale)});
    }
    emit_tube(props, welt, 0.0015f * h_scale, 0.0014f * h_scale, 6, true, upper_mat, j_foot, 0.78f);
    for (float ss : {-1.0f, 1.0f}) {
      std::vector<V3> qs;
      for (int k = 0; k <= 7; ++k) {
        const float u = static_cast<float>(k) / 7.0f, sz = z0 + (0.048f + 0.086f * u) * h_scale;
        const float sa = std::clamp((sz - zc) / rz, -0.95f, 0.95f), ca = std::sqrt(std::max(0.05f, 1.0f - sa * sa));
        const float w = 1.0f - 0.14f * std::exp(-std::pow((sa + 0.08f) / 0.32f, 2.0f));
        qs.push_back({cx + ss * rx * (1.015f - 0.05f * u) * w * ca, y_sole + (0.008f + 0.038f * std::pow(u, 0.82f)) * h_scale, sz});
      }
      emit_tube(props, qs, 0.0011f * h_scale, 0.0011f * h_scale, 5, false, upper_mat, j_foot, 0.82f, true);
    }
    const float zh = z0 + 0.0045f * h_scale;
    emit_tube(props, {{cx, y_sole + 0.006f * h_scale, zh - 0.0012f * h_scale}, {cx, y_cuff - 0.004f * h_scale, zh + 0.0010f * h_scale}},
              0.0018f * h_scale, 0.0014f * h_scale, 6, false, upper_mat, j_foot, 0.84f, true);
    emit_tube(props, {{cx - 0.0045f * h_scale, y_cuff - 0.006f * h_scale, zh + 0.0015f * h_scale},
                      {cx - 0.0040f * h_scale, y_cuff + 0.007f * h_scale, zh - 0.0045f * h_scale},
                      {cx + 0.0040f * h_scale, y_cuff + 0.007f * h_scale, zh - 0.0045f * h_scale},
                      {cx + 0.0045f * h_scale, y_cuff - 0.006f * h_scale, zh + 0.0015f * h_scale}},
              0.0018f * h_scale, 0.0013f * h_scale, 6, false, upper_mat, j_foot, 0.86f, true);
  }
  res.prop_primitives += 16u;
}

/// Emits live-wrist-fitted Hannah accessories: contoured GPS smartwatch w/ sapphire dial or woven Sonnenfest bracelet.
void emit_hannah_wrist_and_casual_accessories(
    ProceduralBoneMesh& props, const SkinSubstrate& sub, float h_scale, bool is_sonnenfest, ClothingBuildResult& res) {
  float w_min_y = 1e9f;
  for (size_t i = 0u; i < sub.pos.size(); ++i)
    if (sub.jid_a[i] == 10u && sub.pos[i].x > 0.0f) w_min_y = std::min(w_min_y, sub.pos[i].y);
  V3 wc{0.238f * h_scale, 0.892f * h_scale, 0.006f * h_scale};
  float w_rx = 0.024f * h_scale, w_rz = 0.022f * h_scale;
  if (w_min_y < 1e8f) {
    V3 ws{}; size_t wn = 0u;
    for (size_t i = 0u; i < sub.pos.size(); ++i)
      if (sub.jid_a[i] == 10u && sub.pos[i].x > 0.0f && sub.pos[i].y <= w_min_y + 0.036f * h_scale) { ws = ws + sub.pos[i]; ++wn; }
    if (wn >= 8u) {
      wc = ws * (1.0f / static_cast<float>(wn));
      float rxm = 0.019f * h_scale, rzm = 0.018f * h_scale;
      for (size_t i = 0u; i < sub.pos.size(); ++i) {
        if (sub.jid_a[i] != 10u || sub.pos[i].x <= 0.0f || sub.pos[i].y > w_min_y + 0.036f * h_scale) continue;
        rxm = std::max(rxm, std::fabs(sub.pos[i].x - wc.x)); rzm = std::max(rzm, std::fabs(sub.pos[i].z - wc.z));
      }
      w_rx = std::clamp(rxm + 0.0024f * h_scale, 0.021f * h_scale, 0.036f * h_scale);
      w_rz = std::clamp(rzm + 0.0024f * h_scale, 0.020f * h_scale, 0.034f * h_scale);
    }
  }
  const uint8_t m_b = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_m = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_l = static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens);
  const uint8_t m_a = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  if (is_sonnenfest) {
    for (int bi = 0; bi < 2; ++bi) {
      const float wy = wc.y + (-0.003f + 0.0072f * static_cast<float>(bi)) * h_scale;
      std::vector<V3> cord;
      for (int k = 0; k < 18; ++k) {
        const float a = (2.0f * kPi * static_cast<float>(k)) / 18.0f;
        cord.push_back({wc.x + (w_rx + 0.0008f * h_scale) * std::cos(a), wy, wc.z + (w_rz + 0.0008f * h_scale) * std::sin(a)});
      }
      emit_tube(props, cord, 0.0018f * h_scale, 0.0018f * h_scale, 6, true, bi == 0 ? m_a : m_b, 10u, bi == 0 ? 0.90f : 0.66f);
    }
    const V3 cc{wc.x + w_rx + 0.0012f * h_scale, wc.y + 0.0006f * h_scale, wc.z};
    emit_cylinder(props, cc - V3{0, 0.0055f * h_scale, 0}, cc + V3{0, 0.0055f * h_scale, 0}, 0.0024f * h_scale, 0.0024f * h_scale, 8, true, m_m, 10u, 0.92f);
    res.prop_primitives += 3u;
    return;
  }
  std::vector<V3> strap;
  for (int k = 0; k < 20; ++k) {
    const float a = (2.0f * kPi * static_cast<float>(k)) / 20.0f;
    strap.push_back({wc.x + (w_rx + 0.0012f * h_scale) * std::cos(a), wc.y, wc.z + (w_rz + 0.0012f * h_scale) * std::sin(a)});
  }
  emit_tube(props, strap, 0.0026f * h_scale, 0.0082f * h_scale, 8, true, m_b, 10u, 0.62f);
  const V3 dn = norm3({0.78f, 0.0f, 0.62f}), dc{wc.x + dn.x * (w_rx + 0.0022f * h_scale), wc.y, wc.z + dn.z * (w_rz + 0.0022f * h_scale)};
  emit_cylinder(props, dc - dn * (0.0022f * h_scale), dc + dn * (0.0038f * h_scale), 0.0145f * h_scale, 0.0140f * h_scale, 18, true, m_m, 10u, 0.88f);
  emit_cylinder(props, dc + dn * (0.0032f * h_scale), dc + dn * (0.0046f * h_scale), 0.0118f * h_scale, 0.0116f * h_scale, 18, true, m_l, 10u, 0.94f);
  const V3 ds = norm3(cross3({0.0f, 1.0f, 0.0f}, dn)), cr = dc + ds * (0.0142f * h_scale);
  emit_cylinder(props, cr, cr + ds * (0.0032f * h_scale), 0.0022f * h_scale, 0.0022f * h_scale, 8, true, m_m, 10u, 0.92f);
  res.prop_primitives += 4u;
}

}  // namespace bs::anatomy::clothing_detail

namespace bs::anatomy {

void attach_hero_handheld_clipboard_after_pose(
    ProceduralSkeleton& skel,
    CharacterOutfitPreset outfit,
    std::string_view pose_name,
    float h_scale) {
  using namespace clothing_detail;
  const std::string p = to_lower_slug(pose_name);
  const bool is_lukas_clip = (p == "lukas_courtyard_clipboard" || p == "lukas_ref" || p == "lukas_courtyard");
  const bool is_hannah_hip = (p == "hannah_clinic_hip_clipboard" || p == "hannah_ref1" || p == "hannah_hip");
  const bool is_hannah_chest = (p == "hannah_clinic_chest_clipboard" || p == "hannah_ref2" || p == "hannah_chest");
  if (!is_lukas_clip && !is_hannah_hip && !is_hannah_chest) return;

  // Measure LIVE posed Left & Right hand centroids and anterior torso front Z directly from the posed skeleton!
  V3 hand_l{}, hand_r{};
  size_t cnt_l = 0u, cnt_r = 0u;
  float torso_z_max = 0.12f * h_scale;
  float torso_z_right = 0.09f * h_scale;
  float torso_y_mid = 1.15f * h_scale;
  double ty_sum = 0.0;
  size_t ty_cnt = 0u;

  for (const auto& part : skel.parts) {
    const size_t nv = part.positions.size() / 3u;
    if (part.name == "Skin_Hands" || part.name == "Skin_IntegumentLimbs") {
      const bool has_j = (part.vertex_joint_id.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        const V3 v{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        if (has_j) {
          if (part.vertex_joint_id[i] == 12u) { hand_l = hand_l + v; ++cnt_l; }
          else if (part.vertex_joint_id[i] == 13u) { hand_r = hand_r + v; ++cnt_r; }
        }
      }
    } else if (part.name == "Clothing_OuterLayer" || part.name == "Clothing_BaseLayer" || part.name == "Skin_IntegumentTorso") {
      for (size_t i = 0u; i < nv; ++i) {
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float pz = part.positions[i * 3u + 2u];
        if (std::fabs(px) < 0.15f * h_scale) {
          ty_sum += static_cast<double>(py);
          ++ty_cnt;
          if (pz > torso_z_max) torso_z_max = pz;
        }
        if (px < -0.075f * h_scale && px > -0.195f * h_scale && py > 0.90f * h_scale && py < 1.24f * h_scale) {
          if (pz > torso_z_right) torso_z_right = pz;
        }
      }
    }
  }
  if (ty_cnt > 16u) torso_y_mid = static_cast<float>(ty_sum / static_cast<double>(ty_cnt));
  if (cnt_l > 4u) hand_l = hand_l * (1.0f / static_cast<float>(cnt_l));
  else hand_l = {0.18f * h_scale, torso_y_mid - 0.10f * h_scale, torso_z_max + 0.05f * h_scale};
  if (cnt_r > 4u) hand_r = hand_r * (1.0f / static_cast<float>(cnt_r));
  else hand_r = {-0.18f * h_scale, torso_y_mid - 0.08f * h_scale, torso_z_max + 0.05f * h_scale};

  ProceduralBoneMesh clip_mesh{};
  clip_mesh.fma_id = "BS_CLOTH_HERO_CLIPBOARD";
  clip_mesh.name = "Clothing_HeroClipboard";
  clip_mesh.material = BoneMaterialKind::GearMetalHardware;
  clip_mesh.hounsfield_units = 850.0f;

  if (is_lukas_clip) {
    // SOTA Reference Photo 1: Lukas's birch wooden German street-map clipboard cradled cleanly UP-RIGHT across
    // his waist/lower chest (+30 deg clockwise) with right fingers gently gripping the lower clipboard edge
    // and steel spring-clip + paper stack resting cleanly in front of right torso/coat (ZERO thumb clipping!)
    apply_hero_natural_hand_cascade_and_grip(skel, 22.0f, 38.0f, h_scale);
    // Recompute hand_r centroid AFTER finger cascade so clipboard seats against the curled palm & cradle!
    V3 hand_r_post{};
    size_t cnt_r_post = 0u;
    for (const auto& part : skel.parts) {
      if (part.name != "Skin_Hands") continue;
      const size_t nv = part.positions.size() / 3u;
      if (part.vertex_joint_id.size() != nv) continue;
      for (size_t i = 0u; i < nv; ++i) {
        if (part.vertex_joint_id[i] == 13u) {
          hand_r_post = hand_r_post + V3{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
          ++cnt_r_post;
        }
      }
    }
    if (cnt_r_post > 4u) hand_r = hand_r_post * (1.0f / static_cast<float>(cnt_r_post));
    // Local torso/coat front Z directly behind clipboard center (adapts cleanly to broader athletic chest Z
    // without getting pushed forward by lateral sleeve/arm vertices on wide deltoid frames!)
    const float clip_cx = hand_r.x + 0.030f * h_scale;
    const float clip_cy = hand_r.y + 0.002f * h_scale;
    float coat_front_z = torso_z_right;
    for (const auto& part : skel.parts) {
      if (part.name != "Clothing_OuterLayer") continue;
      const size_t nv = part.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float pz = part.positions[i * 3u + 2u];
        if (px > clip_cx - 0.085f * h_scale && px < clip_cx + 0.085f * h_scale &&
            py > clip_cy - 0.090f * h_scale && py < clip_cy + 0.135f * h_scale) {
          coat_front_z = std::max(coat_front_z, pz);
        }
      }
    }
    // Place clipboard cleanly in front of local chest/coat AND curled right fingers (prevents finger poke-through!)
    const V3 ctr{
        clip_cx,
        clip_cy,
        std::max(hand_r.z + 0.044f * h_scale, coat_front_z + 0.016f * h_scale),
    };
    // Clockwise tilt matching Ref 1 (~30 deg): top-left to bottom-right long axis angled ~32 deg from vertical
    const V3 ax_r = norm3({0.82f, -0.55f,  0.14f});
    const V3 ax_u = norm3({0.53f,  0.83f, -0.15f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    // Reference Photo 1: machined steel spring clip w/ twin thumb-loops sits along the right long edge (`clip_edge = +1`)!
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, true, 13u, false, 1);
  } else if (is_hannah_hip) {
    // Reference Photo 2 (Hannah #1): Mirror `Clothing_HeroStethoscope` across live neck/chest centerline so the
    // round stainless chestpiece hangs on viewer's LEFT (`-X`) & twin steel binaurals hang on viewer's RIGHT (`+X`)!
    for (auto& part : skel.parts) {
      if (part.name != "Clothing_HeroStethoscope") continue;
      const size_t nv = part.positions.size() / 3u;
      if (nv == 0u) continue;
      double x_sum = 0.0;
      for (size_t i = 0u; i < nv; ++i) x_sum += static_cast<double>(part.positions[i * 3u]);
      const float x_mid = static_cast<float>(x_sum / static_cast<double>(nv));
      for (size_t i = 0u; i < nv; ++i) {
        part.positions[i * 3u] = 2.0f * x_mid - part.positions[i * 3u];
        if (part.normals.size() == nv * 3u) part.normals[i * 3u] = -part.normals[i * 3u];
      }
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        std::swap(part.indices[t + 1u], part.indices[t + 2u]);
      }
    }
    // Compact aluminum clinic clipboard cradled cleanly against left hip behind curled fingertips (soft relaxed right hand!)
    apply_hero_natural_hand_cascade_and_grip(skel, 36.0f, 22.0f, h_scale);
    const V3 ctr{
        hand_l.x - 0.036f * h_scale,
        hand_l.y + 0.104f * h_scale,
        std::max(hand_l.z - 0.028f * h_scale, torso_z_max + 0.008f * h_scale),
    };
    const V3 ax_r = norm3({0.88f,  0.16f, -0.44f});
    const V3 ax_u = norm3({-0.17f, 0.98f,  0.04f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, false, 12u, false, -1);
  } else if (is_hannah_chest) {
    // Reference Photo 3 (Hannah #2): Brushed-aluminum clipboard tilted gently landscape across waist/lower chest,
    // seated cleanly ABOVE & BEHIND both gracefully curved bottom-edge resting hands (zero crab-claw finger clipping!)
    apply_hero_natural_hand_cascade_and_grip(skel, 48.0f, 46.0f, h_scale);
    const V3 mid = (hand_l + hand_r) * 0.5f;
    // Phase H34 Upright Chest Clipboard cleanly behind both hands & curled thumbs (matches Ref 3 angle, zero thumb poke!)
    const float z_behind_hands = std::min(hand_l.z, hand_r.z) - 0.020f * h_scale;
    const V3 ctr{
        mid.x - 0.014f * h_scale,
        mid.y + 0.064f * h_scale,
        std::max(z_behind_hands, torso_z_max + 0.006f * h_scale),
    };
    const V3 ax_r = norm3({0.97f, -0.20f,  0.10f});
    const V3 ax_u = norm3({0.14f,  0.93f, -0.34f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, false, 2u, true);
  }

  (void)outfit;
  if (!clip_mesh.positions.empty()) {
    skel.parts.push_back(std::move(clip_mesh));
  }
}

}  // namespace bs::anatomy
