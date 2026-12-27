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
  const float z0 = live_z_multi(coat_mesh, nullptr, nullptr, cx_h, cy_h, h_scale, 0.0028f);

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
      const float zs = sample_garment_front_z(coat_mesh, x, y, h_scale, z0);
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      pts[k] = {x, y, zs + 0.0028f * h_scale};
      nrms[k] = norm3({0.20f, 0.02f, 0.98f});
    }
  }
  emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0020f * h_scale, m_green, 2u, 0.92f, 0.55f, false);

  // Raised gold stitched perimeter border around the 5-sided shield
  auto pt_on_coat = [&](float dx, float dy, float dz_add) -> V3 {
    const float x = cx + dx, y = cy + dy;
    return {x, y, sample_garment_front_z(coat_mesh, x, y, h_scale, z0) + dz_add * h_scale};
  };
  const std::vector<V3> rim{
      pt_on_coat(-hw,  hh,       0.0046f),
      pt_on_coat( hw,  hh,       0.0046f),
      pt_on_coat( hw, -hh * 0.16f, 0.0046f),
      pt_on_coat(0.0f,-hh,       0.0046f),
      pt_on_coat(-hw, -hh * 0.16f, 0.0046f),
  };
  emit_tube(props, rim, 0.0014f * h_scale, 0.0014f * h_scale, 6, true, m_gold, 2u, 0.96f);

  // Double gold V-chevrons + top diamond emblem inside the shield!
  for (int ci = 0; ci < 2; ++ci) {
    const float yo = (0.001f - static_cast<float>(ci) * 0.0075f) * h_scale;
    const std::vector<V3> chev{
        pt_on_coat(-hw * 0.58f, yo + 0.0042f * h_scale, 0.0048f),
        pt_on_coat(0.0f,        yo - 0.0045f * h_scale, 0.0048f),
        pt_on_coat( hw * 0.58f, yo + 0.0042f * h_scale, 0.0048f),
    };
    emit_tube(props, chev, 0.0013f * h_scale, 0.0013f * h_scale, 5, false, m_gold, 2u, 0.96f, true);
  }
  const V3 diam = pt_on_coat(0.0f, hh * 0.48f, 0.0050f);
  emit_box(props, diam, {0.707f, 0.707f, 0.0f}, {-0.707f, 0.707f, 0.0f}, {0.0f, 0.0f, 1.0f},
           {0.0038f * h_scale, 0.0038f * h_scale, 0.0014f * h_scale}, m_gold, 2u, 0.96f);
}

/// Emits a matte black nylon tactical belt with rectangular side-release buckle strictly on `ref_garment`!
void emit_tactical_web_belt(
    ProceduralBoneMesh& props,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh& ref_garment,
    float h_scale,
    float y_belt_h) {
  const uint8_t m_web = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_hw  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float y_b = y_belt_h * h_scale;
  constexpr int kSeg = 36;
  std::array<float, kSeg> r_max{};
  r_max.fill(0.095f * h_scale);

  auto scan = [&](const std::vector<float>& pos) {
    const size_t nv = pos.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float py = pos[i * 3u + 1u];
      if (std::fabs(py - y_b) > 0.024f * h_scale) continue;
      const float px = pos[i * 3u];
      const float pz = pos[i * 3u + 2u];
      if (std::fabs(px) > 0.21f * h_scale) continue;  // Ignore hanging wrists/hands!
      const float r = std::hypot(px, pz);
      if (r < 0.05f * h_scale || r > 0.24f * h_scale) continue;
      const float ang = std::atan2(px, pz);
      const int bi = std::clamp(static_cast<int>(((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kSeg)), 0, kSeg - 1);
      r_max[static_cast<size_t>(bi)] = std::max(r_max[static_cast<size_t>(bi)], r);
    }
  };
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    if (std::fabs(sub.pos[i].y - y_b) > 0.024f * h_scale) continue;
    const float r = std::hypot(sub.pos[i].x, sub.pos[i].z);
    if (r < 0.05f * h_scale || r > 0.24f * h_scale) continue;
    const float ang = std::atan2(sub.pos[i].x, sub.pos[i].z);
    const int bi = std::clamp(static_cast<int>(((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kSeg)), 0, kSeg - 1);
    r_max[static_cast<size_t>(bi)] = std::max(r_max[static_cast<size_t>(bi)], r);
  }
  scan(ref_garment.positions);

  // Smooth radial contour for taut flat nylon webbing
  for (int pass = 0; pass < 3; ++pass) {
    auto sm = r_max;
    for (int i = 0; i < kSeg; ++i) {
      sm[static_cast<size_t>(i)] =
          0.50f * r_max[static_cast<size_t>(i)] +
          0.25f * r_max[static_cast<size_t>((i + kSeg - 1) % kSeg)] +
          0.25f * r_max[static_cast<size_t>((i + 1) % kSeg)];
    }
    r_max = sm;
  }

  std::vector<V3> ring;
  ring.reserve(kSeg);
  for (int i = 0; i < kSeg; ++i) {
    const float ang = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kSeg) * 2.0f * kPi;
    const float r = r_max[static_cast<size_t>(i)] + 0.0038f * h_scale;
    ring.push_back({std::sin(ang) * r, y_b, std::cos(ang) * r});
  }
  emit_tube(props, ring, 0.0038f * h_scale, 0.0175f * h_scale, 8, true, m_web, 1u, 0.72f);

  // Chunky matte rectangular tactical side-release buckle centered at anterior waist
  const float bz = sample_garment_front_z(ref_garment, 0.0f, y_b, h_scale, r_max[kSeg / 2] + 0.004f * h_scale) + 0.008f * h_scale;
  emit_box(props, {0.0f, y_b, bz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
           {0.025f * h_scale, 0.020f * h_scale, 0.0065f * h_scale}, m_web, 1u, 0.62f);
  for (float sx : {-1.0f, 1.0f}) {
    emit_box(props, {sx * 0.026f * h_scale, y_b, bz - 0.001f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.0045f * h_scale, 0.014f * h_scale, 0.0045f * h_scale}, m_hw, 1u, 0.78f);
  }
}

/// Emits organic folded & draped sky-blue nitrile exam gloves (folded cuff over belt + 5 soft drooping fingers!).
void emit_organic_nitrile_gloves(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& scrub_mesh,
    float cx_h,
    float y_belt_h,
    float h_scale) {
  const uint8_t m_nitrile = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
  const float cx = cx_h * h_scale;
  const float yb = y_belt_h * h_scale;
  const float z_belt = sample_garment_front_z(scrub_mesh, cx, yb, h_scale, 0.125f * h_scale) + 0.010f * h_scale;

  // 1. Folded overlapping nitrile palm & wrist cuff draped cleanly over the belt!
  constexpr int kU = 7;
  constexpr int kV = 6;
  std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
  std::vector<V3> nrms(pts.size());
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0 bottom palm -> 1 top fold over belt
    const float y = yb + (0.018f - 0.095f * (1.0f - fv)) * h_scale;
    const float width = (0.030f + 0.007f * std::sin(fv * kPi)) * h_scale;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float u_s = -1.0f + 2.0f * fu;
      const float x = cx + u_s * width + 0.005f * std::sin(fv * 4.2f) * h_scale;
      // Soft crumpled latex fold waves along the hanging palm
      const float crinkle = 0.0042f * std::sin(fu * 3.0f * kPi + fv * 2.5f) * (1.0f - fv * 0.5f) * h_scale;
      const float z = z_belt + (0.006f * std::sin(fv * kPi) - 0.004f * (1.0f - fv) + crinkle) * h_scale;
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      pts[k] = {x, y, z};
      nrms[k] = norm3({u_s * 0.25f, 0.08f, 0.96f});
    }
  }
  emit_thick_cloth_sheet(props, pts, nrms, kU, kV, 0.0032f * h_scale, m_nitrile, 1u, 0.92f, 0.72f, false);

  // 2. Five soft limp curved hanging nitrile glove fingers drooping naturally below the folded palm!
  struct FingerSpec { float dx, len, curve_x, z_off, rad; };
  const std::array<FingerSpec, 5> fingers{{
      {-0.025f, 0.044f, -0.012f, 0.002f, 0.0062f},  // Thumb angled outward-left
      {-0.014f, 0.062f, -0.005f, 0.005f, 0.0056f},  // Index
      {-0.002f, 0.068f,  0.002f, 0.007f, 0.0058f},  // Middle (longest!)
      { 0.010f, 0.062f,  0.006f, 0.004f, 0.0055f},  // Ring
      { 0.020f, 0.050f,  0.010f, 0.001f, 0.0049f},  // Little
  }};
  for (const auto& f : fingers) {
    const float x0 = cx + f.dx * h_scale;
    const float y0 = yb - 0.068f * h_scale;
    const float z0 = z_belt + f.z_off * h_scale;
    std::vector<V3> sp;
    for (int k = 0; k <= 5; ++k) {
      const float t = static_cast<float>(k) / 5.0f;
      sp.push_back({
          x0 + f.curve_x * t * t * h_scale + 0.0025f * std::sin(t * kPi) * h_scale,
          y0 - f.len * t * h_scale,
          z0 + (0.0035f * std::sin(t * kPi) - 0.0040f * t * t) * h_scale,
      });
    }
    emit_tube(props, sp, f.rad * h_scale, f.rad * 0.72f * h_scale, 7, false, m_nitrile, 1u, 0.90f, true);
  }
}

/// Emits detailed curved trauma shears (twin black finger rings + stainless angled blades),
/// folded gauze, CAT tourniquet & stainless pen inside Hannah's chest trauma organizer pouch!
void emit_hannah_chest_trauma_tools(
    ProceduralBoneMesh& props,
    const ProceduralBoneMesh& vest_mesh,
    float h_scale) {
  const uint8_t m_vest = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
  const uint8_t m_blk  = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_stl  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_wht  = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

  // Structured multi-slot chest organizer pouch on anatomical RIGHT chest (viewer's LEFT: `-0.096f, 1.245f`)!
  const float cx = -0.096f * h_scale;
  const float cy = 1.235f * h_scale;
  const float z_v = live_z_multi(vest_mesh, nullptr, nullptr, -0.096f, 1.235f, h_scale, 0.009f);
  emit_box(props, {cx, cy, z_v}, {0.96f, 0, 0.28f}, {0, 1, 0}, {-0.28f, 0, 0.96f},
           {0.036f * h_scale, 0.046f * h_scale, 0.0095f * h_scale}, m_vest, 2u, 0.78f);
  // Horizontal retention webbing strap + Velcro patch strip across pouch front
  emit_box(props, {cx, cy + 0.012f * h_scale, z_v + 0.010f * h_scale}, {0.96f, 0, 0.28f}, {0, 1, 0}, {-0.28f, 0, 0.96f},
           {0.037f * h_scale, 0.009f * h_scale, 0.0032f * h_scale}, m_blk, 2u, 0.68f);

  // Curved Black-Handle Trauma Shears sticking crisply out of top-left slot of the chest pouch!
  const V3 sh_p{cx - 0.012f * h_scale, cy + 0.044f * h_scale, z_v + 0.005f * h_scale};
  // Stainless steel scissor blades descending into pouch
  emit_cylinder(props, sh_p - V3{0.0f, 0.034f * h_scale, 0.0f}, sh_p + V3{-0.006f * h_scale, 0.012f * h_scale, 0.002f * h_scale},
                0.0042f * h_scale, 0.0035f * h_scale, 6, true, m_stl, 2u, 0.94f);
  // Twin black ergonomic scissor handle rings protruding cleanly above pouch rim!
  for (int ri = 0; ri < 2; ++ri) {
    const V3 rc = sh_p + V3{(-0.013f + 0.020f * static_cast<float>(ri)) * h_scale,
                            (0.026f + 0.006f * static_cast<float>(ri)) * h_scale, 0.004f * h_scale};
    std::vector<V3> ring;
    constexpr int kR = 14;
    for (int k = 0; k < kR; ++k) {
      const float a = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kR);
      ring.push_back(rc + V3{std::cos(a) * 0.0085f * h_scale, std::sin(a) * 0.0115f * h_scale, 0.0f});
    }
    emit_tube(props, ring, 0.0024f * h_scale, 0.0024f * h_scale, 6, true, m_blk, 2u, 0.72f);
  }

  // Folded sterile beige/white gauze pack & brushed stainless pen clipped beside shears!
  emit_box(props, {cx + 0.015f * h_scale, cy + 0.046f * h_scale, z_v + 0.003f * h_scale},
           {0.96f, 0, 0.28f}, {0, 1, 0}, {-0.28f, 0, 0.96f},
           {0.014f * h_scale, 0.016f * h_scale, 0.0055f * h_scale}, m_wht, 2u, 0.88f);
  emit_cylinder(props, {cx + 0.032f * h_scale, cy - 0.005f * h_scale, z_v + 0.009f * h_scale},
                {cx + 0.032f * h_scale, cy + 0.068f * h_scale, z_v + 0.010f * h_scale},
                0.0032f * h_scale, 0.0028f * h_scale, 8, true, m_stl, 2u, 0.96f);

  // Opposite-side upper chest Velcro strip + matte metal D-ring (`+0.098f, 1.325f`, viewer's RIGHT)
  const float rz_v = live_z_multi(vest_mesh, nullptr, nullptr, 0.098f, 1.325f, h_scale, 0.005f);
  emit_box(props, {0.098f * h_scale, 1.325f * h_scale, rz_v},
           {0.96f, 0, -0.28f}, {0, 1, 0}, {0.28f, 0, 0.96f},
           {0.028f * h_scale, 0.011f * h_scale, 0.0026f * h_scale}, m_blk, 2u, 0.68f);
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
      const float yh = 0.925f + u * 0.485f;
      const float gap = 0.044f * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
      const float xh = sx * (gap + 0.003f);
      const float z = live_z_multi(vest_mesh, nullptr, nullptr, xh, yh, h_scale, 0.0035f);
      track.push_back({xh * h_scale, yh * h_scale, z});
    }
    emit_tube(props, track, 0.0018f * h_scale, 0.0024f * h_scale, 6, false, m_stl, 2u, 0.88f, true);
    // Metallic bottom zipper slider box & pull tab on viewer's left front edge
    if (sx < 0.0f) {
      const V3 bot = track.front();
      emit_box(props, bot + V3{0.0f, 0.012f * h_scale, 0.0035f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0048f * h_scale, 0.0115f * h_scale, 0.0030f * h_scale}, m_stl, 2u, 0.94f);
    }
    // Diagonal metallic cargo pocket zipper on lower vest hip pockets
    const float pz0 = live_z_multi(vest_mesh, nullptr, nullptr, sx * 0.072f, 1.035f, h_scale, 0.009f);
    const float pz1 = live_z_multi(vest_mesh, nullptr, nullptr, sx * 0.132f, 1.062f, h_scale, 0.009f);
    emit_tube(props,
              {{sx * 0.072f * h_scale, 1.035f * h_scale, pz0},
               {sx * 0.132f * h_scale, 1.062f * h_scale, pz1}},
              0.0018f * h_scale, 0.0022f * h_scale, 6, false, m_stl, 2u, 0.90f, true);
  }
}

/// Emits a detailed 3D Clipboard (birch plywood OR brushed aluminum) with UV-mapped printed white A4 document
/// (evaluated by high-resolution 2D procedural street-map / clinical-form shader in CPU Path Tracer!) and
/// polished stamped stainless steel spring clip in an arbitrary local basis!
void emit_detailed_clipboard(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& ax_right,
    const V3& ax_up,
    const V3& ax_fwd,
    float h_scale,
    bool is_wood_street_map,
    uint8_t joint_id) {
  const uint8_t m_board = is_wood_street_map
                              ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                              : static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_paper = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
  const uint8_t m_clip  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);

  const float bw = 0.114f * h_scale;  // 22.8 cm full width
  const float bh = 0.156f * h_scale;  // 31.2 cm full A4 clipboard height
  const float bt = 0.0028f * h_scale;

  auto pad_uv_zeros = [&]() {
    const size_t nv = dst.positions.size() / 3u;
    if (dst.vertex_uv.size() < nv * 2u) dst.vertex_uv.resize(nv * 2u, 0.0f);
  };

  // 1. Rigid Clipboard Backing Board (`ao = 0.92f` selects warm birch plywood in GearLeather!)
  emit_box(dst, ctr, ax_right, ax_up, ax_fwd, {bw, bh, bt}, m_board, joint_id, is_wood_street_map ? 0.92f : 0.88f);
  pad_uv_zeros();

  // 2. Crisp Pinned White A4 Document Sheet (+1.2 mm backing + UV-mapped printed front page!)
  const V3 paper_c = ctr + ax_fwd * (bt + 0.0010f * h_scale) - ax_up * (0.006f * h_scale);
  const float pw = bw * 0.89f;
  const float ph = bh * 0.87f;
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

  // 3. Stamped Polished Steel Spring Clip Assembly at Top Center!
  const V3 clip_c = ctr + ax_up * (bh * 0.82f) + ax_fwd * (bt + 0.0046f * h_scale);
  emit_box(dst, clip_c, ax_right, ax_up, ax_fwd, {0.044f * h_scale, 0.015f * h_scale, 0.0036f * h_scale}, m_clip, joint_id, 0.96f);
  emit_box(dst, clip_c + ax_up * (0.014f * h_scale) + ax_fwd * (0.0035f * h_scale),
           ax_right, ax_up, ax_fwd, {0.022f * h_scale, 0.011f * h_scale, 0.0024f * h_scale}, m_clip, joint_id, 0.95f);
  pad_uv_zeros();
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
  //    stitched cleanly ABOVE his left chest pocket (`+0.106f, 1.336f`)!
  emit_union_shield_patch(props, out_mesh, 0.106f, 1.336f, h_scale);

  // 2. Dark-brown leather belt cinched over jeans/sweater UNDER his open navy wool coat
  emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.006f, 0.004f, false, true);

  // 3. Rugged Black Motorola-Style BaunaMesh Radio on ANATOMICAL LEFT HIP (`+0.140f`, viewer's RIGHT!)
  //    neatly tucked under the open coat flap (fixes previous wrong-side hip placement!)
  const uint8_t m_rad = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_hw  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float rx = 0.140f * h_scale;
  const float ry = 0.992f * h_scale;
  const float rz = sample_garment_front_z(low_mesh, rx, ry, h_scale, 0.095f * h_scale) + 0.016f * h_scale;
  // Main rugged housing tilted cleanly along hip contour
  const V3 ax_x{0.82f, 0.0f, -0.57f};
  const V3 ax_y{0.0f, 1.0f, 0.0f};
  const V3 ax_z{0.57f, 0.0f, 0.82f};
  emit_box(props, {rx, ry, rz}, ax_x, ax_y, ax_z,
           {0.022f * h_scale, 0.052f * h_scale, 0.014f * h_scale}, m_rad, 1u, 0.65f);
  // Circular speaker grille bezel + metallic display trim on radio face
  const V3 rface = V3{rx, ry, rz} + ax_z * (0.0145f * h_scale);
  emit_cylinder(props, rface + V3{0, -0.014f * h_scale, 0}, rface + V3{0, -0.014f * h_scale, 0} + ax_z * (0.0022f * h_scale),
                0.013f * h_scale, 0.012f * h_scale, 12, true, m_hw, 1u, 0.72f);
  emit_box(props, rface + V3{0, 0.022f * h_scale, 0}, ax_x, ax_y, ax_z,
           {0.014f * h_scale, 0.012f * h_scale, 0.0018f * h_scale}, m_hw, 1u, 0.82f);
  // Dual top volume/channel knobs + flexible 13 cm whip antenna!
  emit_cylinder(props, {rx + 0.008f * h_scale, ry + 0.052f * h_scale, rz},
                {rx + 0.008f * h_scale, ry + 0.066f * h_scale, rz},
                0.0055f * h_scale, 0.0048f * h_scale, 8, true, m_rad, 1u, 0.68f);
  emit_cylinder(props, {rx - 0.008f * h_scale, ry + 0.052f * h_scale, rz},
                {rx - 0.005f * h_scale, ry + 0.182f * h_scale, rz - 0.004f * h_scale},
                0.0030f * h_scale, 0.0017f * h_scale, 8, true, m_rad, 1u, 0.66f);
  res.prop_primitives += 10u;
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
  const uint8_t m_tube = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t m_stl  = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const uint8_t m_wht  = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

  // 1. Curved Dual-Head Littmann-Style Stethoscope hugging neck & draping smoothly over vest collar!
  std::vector<V3> steth;
  for (int i = 0; i <= 28; ++i) {
    const float u = static_cast<float>(i) / 28.0f;
    const float a = 0.22f * kPi + u * 1.56f * kPi;
    const float drop_l = (u < 0.28f) ? (0.175f * h_scale * (1.0f - u / 0.28f)) : 0.0f;
    const float drop_r = (u > 0.72f) ? (0.165f * h_scale * (1.0f - (1.0f - u) / 0.28f)) : 0.0f;
    const float x = na.cx + std::sin(a) * (na.rx + 0.024f * h_scale);
    const float y = na.y_base + 0.010f * h_scale - (drop_l + drop_r);
    float z = na.cz + std::cos(a) * (na.rz + 0.025f * h_scale);
    if (std::cos(a) > 0.15f && y < 1.43f * h_scale) {
      z = std::max(z, sample_garment_front_z(live_chest_ref, x, y, h_scale, z) + 0.0065f * h_scale);
    }
    steth.push_back({x, y, z});
  }
  emit_tube(props, steth, 0.0044f * h_scale, 0.0044f * h_scale, 8, false, m_tube, 2u, 0.74f, true);

  // Dual-head polished stainless steel bell + diaphragm chestpiece on anatomical LEFT chest (`+0.088f`, viewer's RIGHT!)
  const V3 cp_end = steth.front();
  const V3 cp{cp_end.x, cp_end.y - 0.012f * h_scale, live_z_multi(live_chest_ref, &out_mesh, &base_mesh, cp_end.x / h_scale, (cp_end.y - 0.012f * h_scale) / h_scale, h_scale, 0.009f)};
  emit_cylinder(props, cp - V3{0, 0, 0.0035f * h_scale}, cp + V3{0, 0, 0.0075f * h_scale},
                0.0215f * h_scale, 0.0215f * h_scale, 18, true, m_stl, 2u, 0.96f);
  emit_cylinder(props, cp + V3{0, 0, 0.0075f * h_scale}, cp + V3{0, 0, 0.0105f * h_scale},
                0.0175f * h_scale, 0.0175f * h_scale, 16, true, m_wht, 2u, 0.96f);  // White diaphragm membrane!

  // Twin curved brushed stainless binaural arms + off-white soft ear-tips on anatomical RIGHT chest (`-0.088f`, viewer's LEFT!)
  const V3 bin = steth.back();
  for (float bs : {-1.0f, 1.0f}) {
    const V3 tip = bin + V3{bs * 0.018f * h_scale, -0.052f * h_scale, 0.005f * h_scale};
    emit_tube(props,
              {bin,
               bin + V3{bs * 0.015f * h_scale, -0.024f * h_scale, 0.006f * h_scale},
               tip},
              0.0026f * h_scale, 0.0026f * h_scale, 6, false, m_stl, 2u, 0.95f, true);
    emit_cylinder(props, tip, tip + V3{-bs * 0.005f * h_scale, -0.005f * h_scale, 0.001f * h_scale},
                  0.0052f * h_scale, 0.0038f * h_scale, 8, true, m_wht, 2u, 0.94f);
  }

  // 2. Exposed metallic toothed front vest zippers + diagonal hip cargo pocket zippers!
  emit_hannah_vest_zippers(props, out_mesh, h_scale);

  // 3. Chest Trauma Organizer Pouch with Curved Trauma Shears, Gauze Pack & Pen!
  emit_hannah_chest_trauma_tools(props, out_mesh, h_scale);

  // 4. Black Nylon Tactical Web Belt cinched cleanly on WHITE SCRUB TUNIC *UNDER* open vest!
  emit_tactical_web_belt(props, sub, base_mesh, h_scale, 1.005f);

  // 5. Organic Draped & Folded Sky-Blue Nitrile Exam Gloves tucked neatly over belt on viewer's LEFT!
  emit_organic_nitrile_gloves(props, base_mesh, -0.068f, 1.005f, h_scale);

  res.prop_primitives += 22u;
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
    // Reference Photo 1: Lukas holds wooden German street-map clipboard with right hand against lower-left front!
    const V3 ctr{
        hand_r.x + 0.055f * h_scale,
        hand_r.y + 0.070f * h_scale,
        std::max(hand_r.z + 0.016f * h_scale, torso_z_max + 0.036f * h_scale),
    };
    const V3 ax_r = norm3({0.95f, -0.14f, 0.28f});
    const V3 ax_u = norm3({0.14f,  0.98f, -0.10f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, true, 13u);
  } else if (is_hannah_hip) {
    // Reference Photo 2 (Hannah #1): Cradled vertically at her anatomical LEFT hip (`+X`, viewer's RIGHT)!
    const V3 ctr{
        hand_l.x + 0.015f * h_scale,
        hand_l.y + 0.045f * h_scale,
        std::max(hand_l.z + 0.018f * h_scale, torso_z_max - 0.015f * h_scale),
    };
    const V3 ax_r = norm3({0.58f, -0.10f, -0.81f});
    const V3 ax_u = norm3({0.12f,  0.99f, -0.04f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, false, 12u);
  } else if (is_hannah_chest) {
    // Reference Photo 3 (Hannah #2): Held securely with BOTH hands across her lower chest/upper abdomen!
    const V3 mid = (hand_l + hand_r) * 0.5f;
    const V3 ctr{
        mid.x,
        mid.y + 0.035f * h_scale,
        std::max(mid.z + 0.018f * h_scale, torso_z_max + 0.040f * h_scale),
    };
    const V3 ax_r = norm3({0.99f,  0.05f, 0.12f});
    const V3 ax_u = norm3({-0.06f, 0.94f, -0.34f});
    const V3 ax_f = norm3(cross3(ax_r, ax_u));
    emit_detailed_clipboard(clip_mesh, ctr, ax_r, ax_u, ax_f, h_scale, false, 2u);
  }

  (void)outfit;
  if (!clip_mesh.positions.empty()) {
    skel.parts.push_back(std::move(clip_mesh));
  }
}

}  // namespace bs::anatomy
