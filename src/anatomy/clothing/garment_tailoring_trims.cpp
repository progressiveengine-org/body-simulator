// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Tailored garment 3D collars (ribbed crewneck, standing storm collar, turned-down shirt/coat
 * collar, draped hoodie hood, shawl collar), contoured surface-hugging patch pockets, and
 * stitched high-visibility sleeve stripe bands.
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

// Forward declarations of upgraded fasteners/trims implemented in `clothing_primitives.cpp`.
void emit_sculpted_dish_button(
    ProceduralBoneMesh& dst, const V3& center, const V3& axis_out, const V3& up_hint,
    float radius_m, uint8_t btn_mat, uint8_t thread_mat, uint8_t joint_id,
    float ao_01, bool four_hole);
void emit_overcast_keyhole_buttonhole(
    ProceduralBoneMesh& dst, const V3& center, const V3& along_dir, const V3& normal_out,
    const V3& up_dir, float half_len_m, float slit_half_w_m, uint8_t cloth_mat,
    uint8_t thread_mat, uint8_t joint_id, float ao_01);
void emit_metal_zipper_assembly(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, const V3& normal_out,
    float tooth_pitch_m, uint8_t tape_mat, uint8_t metal_mat, uint8_t joint_id, float ao_01);
void emit_flat_felled_seam_beads(
    ProceduralBoneMesh& dst, const std::vector<V3>& spine, const V3& normal_out,
    float half_width_m, uint8_t cloth_mat, uint8_t thread_mat, uint8_t joint_id, float ao_outer);
void emit_tied_drawstring_knot_and_aglet(
    ProceduralBoneMesh& dst, const std::vector<V3>& cord_spine, const V3& pull_dir,
    const V3& side_dir, const V3& normal_out, float cord_radius_m, uint8_t cord_mat,
    uint8_t aglet_mat, uint8_t joint_id, bool with_bow_loops);

}  // namespace bs::anatomy::clothing_detail

namespace bs::anatomy::clothing_detail {

void emit_tailored_collar(
    ProceduralBoneMesh& dst,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  if (gs.collar_style == CollarStyle::None) return;
  const uint8_t cmat = (gs.collar_mat != 0u) ? gs.collar_mat : gs.primary_mat;
  const float rx0 = na.rx + gs.collar_clearance_m * h_scale;
  const float rz0 = na.rz + gs.collar_clearance_m * h_scale;
  const float y0 = na.y_base - 0.006f * h_scale;

  if (gs.collar_style == CollarStyle::RibbedCrewNeck) {
    // Thin ribbed textile crew-neck/scoop contour hugging clavicles, trapezius slope & posterior C7
    // (0.73 AO sentinel activates authentic 2x2 radial knit ribbing in `pt_textiles_and_docs.cpp`).
    const bool is_thin_scoop = (gs.collar_clearance_m <= 0.0030f);
    const bool is_chunky_knit = (cmat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit));
    constexpr int kS = 40;
    std::vector<V3> ring, seam_grv;
    ring.reserve(kS);
    seam_grv.reserve(kS);
    const float band_r = (is_thin_scoop ? 0.0014f : (is_chunky_knit ? 0.0030f : 0.0016f)) * h_scale;
    const float band_h = (is_thin_scoop ? 0.0058f : (is_chunky_knit ? 0.0110f : 0.0076f)) * h_scale;
    const float r_pad_x = (is_thin_scoop ? 0.0020f : (is_chunky_knit ? 0.0055f : 0.0034f)) * h_scale;
    const float r_pad_z = (is_thin_scoop ? 0.0026f : (is_chunky_knit ? 0.0072f : 0.0044f)) * h_scale;
    for (int i = 0; i < kS; ++i) {
      const float ang = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kS);
      const float sa = std::sin(ang), ca = std::cos(ang);
      const float front_w = smoothstep01(-0.15f, 0.92f, ca);
      const float back_w = smoothstep01(0.40f, 0.92f, -ca);
      const float trap_w = sa * sa * (1.0f - 0.5f * std::fabs(ca));
      const float pleat = 0.00045f * h_scale * std::sin(ang * 10.0f + 0.5f);
      const float dip = (is_thin_scoop ? -0.013f : (is_chunky_knit ? -0.021f : -0.018f)) * h_scale * front_w;
      const float y_c7_trap = (0.0032f * back_w + 0.0026f * trap_w) * h_scale;
      const float r_c7 = 0.0020f * h_scale * back_w;
      const float px = na.cx + sa * (rx0 + r_pad_x + r_c7 + pleat);
      const float pz = na.cz + ca * (rz0 + r_pad_z + r_c7 + pleat);
      const float py = y0 + (is_thin_scoop ? 0.004f : (is_chunky_knit ? 0.010f : 0.007f)) * h_scale + dip + y_c7_trap;
      ring.push_back({px, py, pz});
      seam_grv.push_back({na.cx + sa * (rx0 + r_pad_x + r_c7 + band_r * 0.35f),
                          py - band_h * 0.88f,
                          na.cz + ca * (rz0 + r_pad_z + r_c7 + band_r * 0.35f)});
    }
    emit_tube(dst, ring, band_r, band_h, 10, true, cmat, 3u, 0.73f);
    if (!is_thin_scoop) {
      // Crisp micro-shadow attachment groove along collar-to-body join seam
      emit_tube(dst, seam_grv, 0.00065f * h_scale, 0.0013f * h_scale, 6, true, cmat, 3u, 0.44f);
    }
    return;
  }

  if (gs.collar_style == CollarStyle::StandingStormCollar) {
    // Solid double-walled standing collar contoured over clavicles & C7 spinous process.
    const bool is_shirt_col = (cmat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt));
    constexpr int kU = 36;
    constexpr int kV = 7;
    const float h_col = gs.collar_height_m * h_scale;
    const float a_min = gs.open_front ? (0.14f * kPi) : 0.0f;
    const float a_max = gs.open_front ? (1.86f * kPi) : (2.0f * kPi);
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      const float y = y0 + fv * h_col;
      // Subtle natural fabric stand bulge & gentle neck taper at top lip
      const float flare = 1.0f + 0.06f * std::sin(fv * kPi) + (gs.open_front ? 0.07f * fv : 0.025f * fv);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float c7_clr = 0.0024f * h_scale * smoothstep01(0.40f, 0.92f, -ca) * (1.0f - 0.55f * fv);
        const float ripple = 0.0011f * h_scale * std::sin(ang * 7.0f + fv * 3.0f) * std::sin(fv * kPi);
        const float y_dip = -0.012f * h_scale * std::max(0.0f, ca) * (1.0f - 0.55f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 * flare + c7_clr + ripple), y + y_dip, na.cz + ca * (rz0 * flare + c7_clr + ripple)};
        nrms[k] = norm3({sa, 0.08f * (fv - 0.4f), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, (is_shirt_col ? 0.0022f : 0.0030f) * h_scale,
                           cmat, 3u, 0.88f, 0.56f, !gs.open_front);
    return;
  }

  if (gs.collar_style == CollarStyle::TurnedDownShirtCollar) {
    // Tailored point collar hugging neck stand, clavicles & C7 with thin woven textile edge thickness.
    const bool is_shirt_col = (cmat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt));
    constexpr int kU = 40;
    constexpr int kV = 11;
    const float y_col_base = na.y_base + 0.003f * h_scale;
    const float stand_h = gs.collar_height_m * 0.62f * h_scale;
    const float flap_drop = gs.collar_height_m * 1.12f * h_scale;
    const float flap_flare = gs.collar_height_m * 0.64f * h_scale;
    const float rx_c = rx0 + 0.0070f * h_scale;
    const float rz_c = rz0 + 0.0098f * h_scale;
    const float a_min_base = (gs.open_front ? 0.13f : 0.05f) * kPi;
    const float a_max_base = (2.0f - (gs.open_front ? 0.13f : 0.05f)) * kPi;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      const float t_flap = (fv > 0.54f) ? ((fv - 0.54f) / 0.46f) : 0.0f;
      // Angle the anterior collar opening cleanly outward as it folds down -> crisp tailored point collar!
      const float tip_spread = (gs.open_front ? 0.055f : 0.03f) * kPi * t_flap;
      const float a_min = a_min_base + tip_spread;
      const float a_max = a_max_base - tip_spread;
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float front_tip = smoothstep01(0.15f, 0.85f, ca);
        const float c7_clr = 0.0022f * h_scale * smoothstep01(0.40f, 0.92f, -ca);
        const float lat_drop = std::fabs(sa) * 0.0060f * h_scale;
        const float tip_len = 1.0f + 0.34f * front_tip;
        const float y_dip = -0.015f * h_scale * std::max(0.0f, ca) - lat_drop;

        float rad_add = 0.0020f * h_scale + c7_clr;
        float dy = 0.0f;
        float ny = 0.0f;
        if (fv <= 0.38f) {
          const float t = fv / 0.38f;
          rad_add += 0.0020f * h_scale * t;
          dy = t * stand_h;
          ny = 0.08f;
        } else if (fv <= 0.54f) {
          const float t = (fv - 0.38f) / 0.16f;
          const float arc = t * kPi;
          rad_add += (0.0020f + 0.0060f * (1.0f - std::cos(arc)) * 0.5f) * h_scale;
          dy = stand_h + 0.0024f * h_scale * std::sin(arc);
          ny = std::sin(arc) * 0.88f;
        } else {
          const float t = t_flap;
          rad_add += 0.0080f * h_scale + t * (flap_flare + 0.0042f * h_scale * front_tip) * tip_len;
          dy = stand_h - t * flap_drop * tip_len;
          ny = 0.28f - 0.14f * t;
        }
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx_c + rad_add), y_col_base + y_dip + dy, na.cz + ca * (rz_c + rad_add)};
        nrms[k] = norm3({sa, ny, ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, (is_shirt_col ? 0.0016f : 0.0026f) * h_scale,
                           cmat, 3u, 0.92f, 0.34f, false);
    return;
  }

  if (gs.collar_style == CollarStyle::DrapedHoodieHood) {
    // Softly draped 3D fabric hood resting over trapezius & C7 + braided drawstrings (zero thick clay walls).
    constexpr int kU = 36;
    constexpr int kV = 9;
    const float h_fold = gs.collar_height_m * h_scale;
    const float a_min = gs.open_front ? (0.22f * kPi) : (0.04f * kPi);
    const float a_max = gs.open_front ? (1.78f * kPi) : (1.96f * kPi);
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float back_w = smoothstep01(-0.15f, 0.85f, -ca);  // Heavy bunched hood mass behind neck/shoulders!
        const float front_taper = gs.open_front ? (smoothstep01(0.0f, 0.16f, fu) * smoothstep01(1.0f, 0.84f, fu)) : 1.0f;
        const float c7_pad = 0.0026f * h_scale * smoothstep01(0.42f, 0.92f, -ca) * (1.0f - 0.50f * fv);
        const float micro_pleat = 0.0012f * h_scale * std::sin(ang * 9.0f + fv * 2.6f) * std::sin(fv * kPi);
        // Layered accordion fold billows behind neck, tapering softly at open lapel edges (zero thick cardboard walls!)
        const float billow = ((0.007f + 0.034f * back_w) * h_scale * std::sin(fv * kPi * 0.92f) +
                              0.0034f * h_scale * std::sin(fv * 3.0f * kPi) * (0.4f + 0.6f * back_w)) * (0.35f + 0.65f * front_taper);
        const float y_rise = (h_fold * (0.55f + 0.48f * back_w) * std::sin(fv * kPi * 0.72f) * (0.28f + 0.72f * front_taper)) -
                             0.022f * h_scale * fv * fv * back_w -
                             0.016f * h_scale * std::max(0.0f, ca) * (1.0f - 0.4f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 + 0.0055f * h_scale + c7_pad + billow * 0.75f + micro_pleat),
                  y0 + y_rise,
                  na.cz + ca * (rz0 + 0.0055f * h_scale + c7_pad + billow + micro_pleat)};
        nrms[k] = norm3({sa, 0.35f * (1.0f - fv), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0025f * h_scale, cmat, 3u, 0.88f, 0.54f, false);

    // Optional braided cotton hoodie drawstrings hanging down anterior chest (`#06 Timur`, `#09 Jonas`)
    // with realistic tied overhand knot / bow loops & crimped metal/plastic aglets!
    if (gs.hood_drawstrings) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> ds;
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) / 10.0f;
          const float sway = sx * (0.022f + 0.0055f * std::sin(u * kPi * 1.15f)) * h_scale;
          const float y = (na.y_base - 0.004f * h_scale) - u * 0.145f * h_scale;
          const float z = na.cz + rz0 + (0.014f + 0.028f * smoothstep01(0.0f, 0.45f, u)) * h_scale;
          ds.push_back({na.cx + sway, y, z});
        }
        const uint8_t cord_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        emit_tube(dst, ds, 0.0018f * h_scale, 0.0018f * h_scale, 6, false, cord_mat, 2u, 0.84f, true);
        // Tied drawstring overhand knot + twin aglets at tail tip (`+X` bow loops, `-X` knotted twin tails)
        emit_tied_drawstring_knot_and_aglet(
            dst, ds, {0.0f, -1.0f, 0.0f}, {sx, 0.0f, 0.18f}, {0.0f, 0.0f, 1.0f},
            0.0018f * h_scale, cord_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware),
            2u, sx > 0.0f);
      }
    }
    return;
  }

  if (gs.collar_style == CollarStyle::DrapedShawlCollar) {
    // Chunky rolled ribbed knit shawl collar cascading down open cardigan front (`#05 Anna Hartmann`)!
    std::vector<V3> spine;
    std::vector<float> rx_v, ry_v;
    constexpr int kN = 32;
    for (int i = 0; i <= kN; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(kN);  // 0 = left waist -> 0.5 = nape -> 1.0 = right waist
      const float s = (u - 0.5f) * 2.0f;  // -1 .. +1
      const float as = std::fabs(s);
      if (as < 0.35f) {
        // Wrap around posterior nape & clavicles
        const float ang = kPi + (s / 0.35f) * (0.78f * kPi);
        spine.push_back({na.cx + std::sin(ang) * (rx0 + 0.012f * h_scale),
                         y0 + 0.015f * h_scale * (1.0f - as / 0.35f),
                         na.cz + std::cos(ang) * (rz0 + 0.012f * h_scale)});
        rx_v.push_back(0.0058f * h_scale);
        ry_v.push_back(0.0195f * h_scale);
      } else {
        const float t = (as - 0.35f) / 0.65f;  // 0 clavicle -> 1 hip hem
        const float sgn = (s >= 0.0f) ? 1.0f : -1.0f;
        const float x = sgn * (gs.front_gap_m + 0.010f + 0.012f * std::sin(t * kPi)) * h_scale;
        const float y = (y0 - 0.005f * h_scale) - t * (y0 - gs.y_bottom_h * h_scale);
        const float z = (na.cz + rz0 + 0.046f * h_scale) + 0.030f * h_scale * std::sin(t * kPi);
        spine.push_back({x, y, z});
        rx_v.push_back(0.0052f * h_scale);
        ry_v.push_back((0.0180f - 0.0045f * t) * h_scale);
      }
    }
    emit_tube_var(dst, spine, rx_v, ry_v, 10, false, cmat, 2u, 0.88f, true);
  }
}

/// Stage 4.38 Clothing 4.0 Contoured Surface-Hugging 3D Patch Pocket + Recessed Dark Pocket-Slit Shadow +
/// Sculpted Beveled Top Flap & Optional Snap Button (curves 100% flush with live torso curvature — ZERO floating tiles!).
void emit_patch_pocket(
    ProceduralBoneMesh& dst,
    const ProceduralBoneMesh& ref_garment,
    float x_h,
    float y_h,
    float hw_h,
    float hh_h,
    float h_scale,
    uint8_t mat,
    uint8_t btn_mat,
    bool with_flap) {
  const float cx = x_h * h_scale;
  const float cy = y_h * h_scale;
  const float hw = hw_h * h_scale;
  const float hh = hh_h * h_scale;
  const uint8_t pkt_jid = (y_h < 1.08f) ? 1u : 2u;
  const float z_ctr = sample_garment_front_z(ref_garment, cx, cy, h_scale, 0.135f * h_scale);
  constexpr int kU = 6;
  constexpr int kV = 6;
  const size_t gsz = static_cast<size_t>((kU + 1) * (kV + 1));
  std::vector<float> z_grid(gsz, z_ctr);
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);
    const float py = cy + (-1.0f + 2.0f * fv) * hh;
    const float corner_taper = (!with_flap && fv < 0.28f) ? (0.76f + 0.24f * (fv / 0.28f)) : 1.0f;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float px = cx + (-1.0f + 2.0f * fu) * hw * corner_taper;
      const float zs = sample_garment_front_z(ref_garment, px, py, h_scale, z_ctr);
      // Clamp outliers where lateral chest/axilla curve dips sharply (eliminates dark origami pocket knots!)
      z_grid[static_cast<size_t>(r * (kU + 1) + c)] =
          std::clamp(zs, z_ctr - 0.016f * h_scale, z_ctr + 0.012f * h_scale);
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    auto sm = z_grid;
    for (int r = 0; r <= kV; ++r) {
      for (int c = 0; c <= kU; ++c) {
        float acc = z_grid[static_cast<size_t>(r * (kU + 1) + c)] * 2.0f;
        float w = 2.0f;
        if (r > 0)  { acc += z_grid[static_cast<size_t>((r - 1) * (kU + 1) + c)]; w += 1.0f; }
        if (r < kV) { acc += z_grid[static_cast<size_t>((r + 1) * (kU + 1) + c)]; w += 1.0f; }
        if (c > 0)  { acc += z_grid[static_cast<size_t>(r * (kU + 1) + (c - 1))]; w += 1.0f; }
        if (c < kU) { acc += z_grid[static_cast<size_t>(r * (kU + 1) + (c + 1))]; w += 1.0f; }
        sm[static_cast<size_t>(r * (kU + 1) + c)] = acc / w;
      }
    }
    z_grid.swap(sm);
  }
  std::vector<V3> pts(gsz);
  std::vector<V3> nrms(gsz);
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);
    const float py = cy + (-1.0f + 2.0f * fv) * hh;
    // Open-top work-coat utility patch pockets taper cleanly at bottom mitered corners (Lukas Ref Photo 1!)
    const float corner_taper = (!with_flap && fv < 0.28f) ? (0.76f + 0.24f * (fv / 0.28f)) : 1.0f;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float px = cx + (-1.0f + 2.0f * fu) * hw * corner_taper;
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      const float zs = z_grid[k];
      // Softly pillowed center tapering cleanly to stitched pocket perimeter (zero rigid protruding brick corners!)
      const float edge_b = std::sin(fu * kPi) * std::sin(fv * kPi);
      const float loft = (0.0009f + 0.0018f * std::sqrt(std::max(0.0f, edge_b))) * h_scale;
      pts[k] = {px, py, zs + loft};
      nrms[k] = norm3({(px - cx) * 2.2f, (py - cy) * 1.4f, 1.0f});
    }
  }
  emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0014f * h_scale, mat, pkt_jid, 0.88f, 0.36f, false);

  // Dark recessed pocket opening crease right at top rim (or beneath top flap)
  std::vector<V3> slit;
  const float slit_y = with_flap ? (cy + hh * 0.62f) : (cy + hh * 0.94f);
  for (int c = 0; c <= kU; ++c) {
    const float fu = static_cast<float>(c) / static_cast<float>(kU);
    const float px = cx + (-0.94f + 1.88f * fu) * hw;
    const float zs = z_grid[static_cast<size_t>(kV * (kU + 1) + c)];
    slit.push_back({px, slit_y, zs + 0.0018f * h_scale});
  }
  emit_tube(dst, slit, 0.00085f * h_scale, 0.0014f * h_scale, 6, false, mat, pkt_jid, 0.28f, true);

  if (!with_flap) {
    // Crisp folded top hem band along open utility pocket rim + double-needle pocket perimeter topstitching
    std::vector<V3> rim;
    const float rim_y = cy + hh * 0.84f;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float px = cx + (-0.98f + 1.96f * fu) * hw;
      const float zs = z_grid[static_cast<size_t>(kV * (kU + 1) + c)];
      rim.push_back({px, rim_y, zs + 0.0024f * h_scale});
    }
    emit_tube(dst, rim, 0.0011f * h_scale, 0.0038f * h_scale, 6, false, mat, pkt_jid, 0.90f, true);
    // Perimeter double-needle stitched flange along open utility pocket (chest & hip pockets)
    emit_flat_felled_seam_beads(dst, rim, {0.0f, 0.0f, 1.0f}, 0.0020f * h_scale,
                                mat, mat, pkt_jid, 0.88f);
    for (float side : {-1.0f, 1.0f}) {
      std::vector<V3> pside;
      pside.reserve(static_cast<size_t>(kV + 1));
      for (int r = 0; r <= kV; ++r) {
        const float fv = static_cast<float>(r) / static_cast<float>(kV);
        const float corner_taper = (fv < 0.28f) ? (0.76f + 0.24f * (fv / 0.28f)) : 1.0f;
        const float px = cx + side * hw * corner_taper;
        const float py = cy + (-1.0f + 2.0f * fv) * hh;
        const float zs = z_grid[static_cast<size_t>(r * (kU + 1) + ((side < 0.0f) ? 0 : kU))];
        pside.push_back({px, py, zs + 0.0015f * h_scale});
      }
      emit_flat_felled_seam_beads(dst, pside, {0.0f, 0.0f, 1.0f}, 0.0016f * h_scale,
                                  mat, mat, pkt_jid, 0.86f);
    }
    return;
  }

  // Contoured beveled top pocket flap hugging live chest curvature with dark underside shadow (`ao_inner = 0.32`)!
  constexpr int kFV = 3;
  std::vector<V3> fpts(static_cast<size_t>((kU + 1) * (kFV + 1)));
  std::vector<V3> fnrms(fpts.size());
  for (int r = 0; r <= kFV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kFV);
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float u_mid = 1.0f - std::fabs(fu - 0.5f) * 2.0f;  // Classic mitered chevron flap peak at bottom center!
      const float px = cx + (-1.04f + 2.08f * fu) * hw;
      const float y_bot = cy + hh * (0.50f - 0.14f * u_mid);
      const float y_top = cy + hh * 1.02f;
      const float py = y_bot + (y_top - y_bot) * fv;
      const float zs = z_grid[static_cast<size_t>(kV * (kU + 1) + c)];
      const float loft = (0.0030f + 0.0011f * (1.0f - fv)) * h_scale;
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      fpts[k] = {px, py, zs + loft};
      fnrms[k] = norm3({(px - cx) * 1.8f, 0.15f, 1.0f});
    }
  }
  emit_thick_cloth_sheet(dst, fpts, fnrms, kU, kFV, 0.0013f * h_scale, mat, pkt_jid, 0.90f, 0.32f, false);

  if (btn_mat != 0u) {
    const float by = cy + hh * 0.60f;
    const float bz = z_grid[static_cast<size_t>(kV * (kU + 1) + (kU / 2))];
    const V3 bp{cx, by, bz + 0.0044f * h_scale};
    const bool is_metal = (btn_mat == static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
    emit_sculpted_dish_button(dst, bp, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f},
                              0.0048f * h_scale, btn_mat, mat, pkt_jid, 0.90f, !is_metal);
  }
  // Subtle stitched pocket border topstitching around the flap bottom & side edges
  {
    std::vector<V3> flap_edge;
    flap_edge.reserve(static_cast<size_t>(kU + 1));
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float u_mid = 1.0f - std::fabs(fu - 0.5f) * 2.0f;
      const float px = cx + (-0.96f + 1.92f * fu) * hw;
      const float py = cy + hh * (0.48f - 0.14f * u_mid);
      const float zs = z_grid[static_cast<size_t>(kV * (kU + 1) + c)];
      flap_edge.push_back({px, py, zs + 0.0042f * h_scale});
    }
    emit_flat_felled_seam_beads(dst, flap_edge, {0.0f, 0.0f, 1.0f}, 0.0016f * h_scale,
                                mat, mat, pkt_jid, 0.88f);
  }
}

/// Emits crisp stitched 3D faded-yellow high-voltage safety stripe bands cleanly around Nico's sleeves
/// (replaces jagged per-vertex triangle stair-steps with razor-sharp tailored bands!).
void emit_sleeve_hv_stripes(
    ProceduralBoneMesh& dst,
    const ProceduralBoneMesh& outer_mesh,
    float h_scale,
    uint8_t stripe_mat) {
  const std::array<float, 2> y_bands{{1.205f, 0.995f}};
  const size_t nv = outer_mesh.positions.size() / 3u;
  const bool has_jid = (outer_mesh.vertex_joint_id.size() == nv);
  for (int side = 0; side < 2; ++side) {
    const uint8_t j_up = (side == 0) ? 8u : 9u;
    const uint8_t j_lo = (side == 0) ? 10u : 11u;
    for (float yb_h : y_bands) {
      const float yb = yb_h * h_scale;
      const uint8_t j_band = (yb_h > 1.10f) ? j_up : j_lo;
      V3 ctr{};
      std::vector<V3> pts;
      for (size_t i = 0; i < nv; ++i) {
        if (has_jid) {
          const uint8_t jid = outer_mesh.vertex_joint_id[i];
          if (jid != j_up && jid != j_lo) continue;
        }
        const float px = outer_mesh.positions[i * 3u];
        const float py = outer_mesh.positions[i * 3u + 1u];
        const float pz = outer_mesh.positions[i * 3u + 2u];
        if ((side == 0 && px < 0.165f * h_scale) || (side == 1 && px > -0.165f * h_scale)) continue;
        if (std::fabs(py - yb) < 0.020f * h_scale) {
          ctr = ctr + V3{px, py, pz};
          pts.push_back({px, py, pz});
        }
      }
      if (pts.size() < 8u) continue;
      ctr = ctr * (1.0f / static_cast<float>(pts.size()));
      float r_x = 0.036f * h_scale;
      float r_z = 0.036f * h_scale;
      for (const auto& p : pts) {
        r_x = std::max(r_x, std::fabs(p.x - ctr.x));
        r_z = std::max(r_z, std::fabs(p.z - ctr.z));
      }
      // Strictly clamp band radii to anatomical sleeve diameter so zero floating hula-hoops ever appear!
      const float r_lim = (yb_h > 1.10f ? 0.058f : 0.050f) * h_scale;
      r_x = std::clamp(r_x, 0.036f * h_scale, r_lim);
      r_z = std::clamp(r_z, 0.036f * h_scale, r_lim);
      std::vector<V3> ring, grv_hi, grv_lo;
      constexpr int kS = 24;
      for (int s = 0; s < kS; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float vx = ctr.x + std::cos(a) * (r_x + 0.0012f * h_scale);
        const float vz = ctr.z + std::sin(a) * (r_z + 0.0012f * h_scale);
        ring.push_back({vx, yb, vz});
        grv_hi.push_back({vx, yb + 0.0138f * h_scale, vz});
        grv_lo.push_back({vx, yb - 0.0138f * h_scale, vz});
      }
      emit_tube(dst, ring, 0.0012f * h_scale, 0.0140f * h_scale, 8, true, stripe_mat, j_band, 0.90f);
      emit_tube(dst, grv_hi, 0.0005f * h_scale, 0.0008f * h_scale, 5, true, stripe_mat, j_band, 0.48f);
      emit_tube(dst, grv_lo, 0.0005f * h_scale, 0.0008f * h_scale, 5, true, stripe_mat, j_band, 0.48f);
    }
  }
}

/// Emits crisp double-faced front coat/vest plackets, tailored buttons & stitched horizontal buttonholes
/// (Lukas Ref 1!), closed storm-flap zippers, and overlapping surgical V-neck collar binding (Hannah Ref 2/3!).
void emit_front_plackets_and_vneck(
    ProceduralBoneMesh& dst,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  if (!gs.is_lower_garment && !gs.apron_bib_cut && !gs.arm_only_sleeves && (gs.open_front || gs.offset_m >= 0.012f)) {
    constexpr int kLP = 16;
    const float y_lo = std::max(gs.y_bottom_h + 0.014f, 0.72f);
    const float y_hi = 1.466f;
    if (gs.open_front) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> lapel;
        std::vector<float> lrx, lry;
        lapel.reserve(static_cast<size_t>(kLP + 1));
        for (int k = 0; k <= kLP; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kLP);
          const float yh = y_lo + (y_hi - y_lo) * u;
          const float vest_v = (gs.sleeve_min_y_h >= 1.9f && gs.straight_placket)
                                   ? (0.008f * smoothstep01(1.30f, 1.46f, yh))
                                   : 0.0f;
          const float gap_h = (gs.straight_placket
                                   ? (gs.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, yh)))
                                   : (gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh)))) + vest_v;
          const float lx = sx * (gap_h + (gs.straight_placket ? 0.005f : 0.010f)) * h_scale;
          const float z_live = sample_garment_front_z(dst, lx, yh * h_scale, h_scale, 0.130f * h_scale);
          lapel.push_back({lx, yh * h_scale, z_live + 0.0018f * h_scale});
          const bool is_vest_placket = (gs.sleeve_min_y_h >= 1.9f && gs.straight_placket);
          const float top_taper = is_vest_placket ? (1.0f - 0.72f * smoothstep01(0.80f, 1.0f, u)) : 1.0f;
          const float notch_w = gs.straight_placket ? 1.0f : (1.0f + 0.56f * smoothstep01(0.62f, 0.96f, u));
          lrx.push_back((is_vest_placket ? 0.0013f : (gs.straight_placket ? 0.0020f : 0.0018f)) * top_taper * h_scale);
          lry.push_back((is_vest_placket ? 0.0068f : (gs.straight_placket ? 0.0135f : 0.0155f)) * notch_w * top_taper * h_scale);
        }
        emit_tube_var(dst, lapel, lrx, lry, 8, false, gs.primary_mat, 2u, 0.88f, true);
      }
      // Crisp tailored thin bound armhole scye + flush top shoulder-yoke seam piping on sleeveless vests
      if (gs.sleeve_min_y_h >= 1.9f && !gs.racerback_tank && !gs.halter_crop) {
        const bool is_heavy_vest = (gs.offset_m >= 0.018f);
        const float bind_r = (is_heavy_vest ? 0.0019f : 0.0011f) * h_scale;
        const float bind_t = (is_heavy_vest ? 0.0052f : 0.0032f) * h_scale;
        const float bind_ao = is_heavy_vest ? 0.86f : 0.80f;
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> scye;
          constexpr int kAS = 12;
          for (int k = 0; k <= kAS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kAS);
            // Phase H19 Flush Armhole Scye capped cleanly at live shoulder apex `1.428f` (kills v194 protruding shoulder sticks!)
            const float yh = 1.18f + u * 0.248f;
            const float ax_s = 0.150f + 0.010f * smoothstep01(1.32f, 1.43f, yh);
            const float px = sx * ax_s * h_scale;
            const float pz = sample_garment_front_z(dst, px, yh * h_scale, h_scale, 0.105f * h_scale);
            scye.push_back({px, yh * h_scale, pz + 0.0008f * h_scale});
          }
          emit_tube(dst, scye, bind_r, bind_t, 8, false, gs.primary_mat, 2u, bind_ao, true);
          // Sleek flush shoulder-strap top binding sloping naturally along anatomical shoulder drop (`1.456 -> 1.428`)!
          std::vector<V3> sh_bind;
          constexpr int kSB = 6;
          for (int k = 0; k <= kSB; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kSB);
            const float xh = sx * (gs.front_gap_m + 0.008f + u * (0.160f - (gs.front_gap_m + 0.008f)));
            const float yh = (1.456f - 0.028f * u);
            const float pz = sample_garment_front_z(dst, xh * h_scale, yh * h_scale, h_scale, 0.055f * h_scale);
            sh_bind.push_back({xh * h_scale, yh * h_scale, pz - 0.0014f * h_scale});
          }
          emit_tube(dst, sh_bind, bind_r, bind_t, 8, false, gs.primary_mat, 2u, bind_ao, true);
        }
      }
      // Sleek flat bottom-hem stitching welt on straight-placket coats & vests (clamped cleanly inside vest hip span!)
      if (gs.straight_placket) {
        const float y_hb = (gs.y_bottom_h + 0.010f) * h_scale;
        const float span_x = (gs.sleeve_min_y_h >= 1.9f) ? 0.095f : 0.120f;
        for (float sx : {-1.0f, 1.0f}) {
          const float gap_bot = gs.front_gap_m * 1.04f;
          std::vector<V3> hem_seg;
          constexpr int kHS = 10;
          for (int k = 0; k <= kHS; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kHS);
            const float xh = sx * (gap_bot + u * span_x);
            const float z_h = sample_garment_front_z(dst, xh * h_scale, y_hb, h_scale, 0.125f * h_scale);
            hem_seg.push_back({xh * h_scale, y_hb, z_h + 0.0006f * h_scale});
          }
          emit_tube(dst, hem_seg, 0.0010f * h_scale, 0.0028f * h_scale, 6, false, gs.primary_mat, 1u, 0.84f, true);
        }
      }
      // Tailored coat buttons along right anterior placket (`-X`) with sculpted 4-hole dished rim +
      // real crossed X-stitches, paired with overcast keyhole buttonholes on `+X`!
      if (gs.emit_lapel_buttons) {
        const bool is_metal_btn = (gs.button_mat == static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        const uint8_t thread_mat = gs.primary_mat;
        for (int bi = 0; bi < 4; ++bi) {
          const float by = (1.35f - static_cast<float>(bi) * 0.092f) * h_scale;
          if (by < (gs.y_bottom_h + 0.05f) * h_scale) break;
          const float gap_h = gs.straight_placket
                                  ? (gs.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, by / h_scale)))
                                  : (gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, by / h_scale)));
          const float bx = -(gap_h + 0.015f) * h_scale;
          const float bz = sample_garment_front_z(dst, bx, by, h_scale, 0.135f * h_scale);
          emit_sculpted_dish_button(
              dst, {bx, by, bz + 0.0020f * h_scale}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f},
              0.0094f * h_scale, gs.button_mat, thread_mat, 2u, gs.button_ao_01, !is_metal_btn);
          const float hx = +(gap_h + 0.015f) * h_scale;
          const float hz = sample_garment_front_z(dst, hx, by, h_scale, 0.135f * h_scale);
          emit_overcast_keyhole_buttonhole(
              dst, {hx, by, hz + 0.0036f * h_scale}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
              {0.0f, 1.0f, 0.0f}, 0.0108f * h_scale, 0.0014f * h_scale,
              gs.primary_mat, thread_mat, 2u, 0.84f);
        }
      }
    } else {
      std::vector<V3> placket;
      placket.reserve(static_cast<size_t>(kLP + 1));
      for (int k = 0; k <= kLP; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kLP);
        const float yh = y_lo + (y_hi - y_lo) * u;
        const float z_live = sample_garment_front_z(dst, 0.0f, yh * h_scale, h_scale, 0.132f * h_scale);
        placket.push_back({0.0f, yh * h_scale, z_live + 0.0020f * h_scale});
      }
      emit_tube(dst, placket, 0.0019f * h_scale, 0.0112f * h_scale, 8, false, gs.primary_mat, 2u, 0.84f, true);
      // Realistic interlocking metal/Vislon zipper tape + alternating teeth + slider body + hanging pull tab!
      std::vector<V3> zip_track = placket;
      for (auto& zp_i : zip_track) zp_i.z += 0.0020f * h_scale;
      emit_metal_zipper_assembly(
          dst, zip_track, {0.0f, 0.0f, 1.0f}, 0.0025f * h_scale, gs.primary_mat,
          static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
    }
  }

  // Phase H17 Crisp Overlapping Flat Double-Stitched V-Neck Collar Band (`#07 Hannah` white medical scrub top!)
  if (gs.emit_vneck_trim && gs.v_neck && !gs.is_lower_garment && !gs.open_front) {
    constexpr int kVT = 12;
    const float v_apex_yh = 1.468f - gs.v_neck_depth_m;
    const float v_top_yh = 1.454f;
    for (float sx : {-1.0f, 1.0f}) {
      std::vector<V3> trim;
      trim.reserve(kVT + 1);
      const float x_cross = (sx > 0.0f) ? -0.0024f : 0.0014f;
      const float z_cross = (sx > 0.0f) ? 0.0008f : 0.0002f;
      for (int k = 0; k <= kVT; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kVT);
        const float yh = v_apex_yh + (v_top_yh - v_apex_yh) * u;
        const float half_w = 0.003f + (yh - v_apex_yh) * 0.41f;
        const float x = (sx * half_w + x_cross * (1.0f - smoothstep01(0.0f, 0.25f, u))) * h_scale;
        const float y = yh * h_scale;
        const float z_fb = na.cz + na.rz + (0.020f - 0.015f * u) * h_scale;
        const float z = sample_garment_front_z(dst, x, y, h_scale, z_fb) + (0.0009f + z_cross * (1.0f - u)) * h_scale;
        trim.push_back({x, y, z});
      }
      emit_tube(dst, trim, 0.0011f * h_scale, 0.0072f * h_scale, 6, false, gs.primary_mat, 2u, 0.96f, true);
    }
  }
}

/// Emits tailored lower-garment thin 3D waistband (flat compression elastic on leggings; double-folded
/// waistband + contact shadow groove, belt loops, flat fly placket & sculpted button on trousers/shorts).
void emit_lower_waistband_hardware(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& cur_p,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t lnv = cur_p.size();
  const bool want_leggings_band = (gs.is_lower_garment && gs.fitted_leggings && !gs.bikini_bottom &&
                                   gs.y_top_h > 0.90f && gs.y_bottom_h < 0.86f && lnv >= 24u);
  const bool want_trouser_hw = (gs.is_lower_garment && gs.emit_waistband_hardware && !gs.fitted_leggings &&
                                !gs.bikini_bottom && gs.y_top_h > 0.90f && gs.y_bottom_h < 0.86f && lnv >= 24u);
  if (!want_leggings_band && !want_trouser_hw) {
    return;
  }
  constexpr int kWB = 36;
  std::array<V3, kWB> wb_pts{};
  std::array<int, kWB> wb_cnt{};
  const float y_wb = gs.y_top_h * h_scale;
  for (size_t li = 0u; li < lnv; ++li) {
    if (std::fabs(cur_p[li].y - y_wb) < 0.022f * h_scale) {
      const float ang = std::atan2(cur_p[li].x, cur_p[li].z);
      const int bi = std::clamp(static_cast<int>(((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kWB)), 0, kWB - 1);
      wb_pts[static_cast<size_t>(bi)] = wb_pts[static_cast<size_t>(bi)] + cur_p[li];
      ++wb_cnt[static_cast<size_t>(bi)];
    }
  }
  std::vector<V3> wb_ring;
  wb_ring.reserve(kWB);
  V3 wb_ctr{};
  int valid_bins = 0;
  for (int i = 0; i < kWB; ++i) {
    if (wb_cnt[static_cast<size_t>(i)] > 0) {
      wb_pts[static_cast<size_t>(i)] = wb_pts[static_cast<size_t>(i)] * (1.0f / static_cast<float>(wb_cnt[static_cast<size_t>(i)]));
      wb_ctr = wb_ctr + wb_pts[static_cast<size_t>(i)];
      ++valid_bins;
    }
  }
  if (valid_bins < 18) return;
  wb_ctr = wb_ctr * (1.0f / static_cast<float>(valid_bins));
  const float wb_rad_off = (want_leggings_band ? 0.0008f : 0.0014f) * h_scale;
  const float wb_y_drop = (want_leggings_band ? 0.014f : 0.011f) * h_scale;
  for (int i = 0; i < kWB; ++i) {
    V3 p = wb_pts[static_cast<size_t>(i)];
    if (wb_cnt[static_cast<size_t>(i)] == 0) {
      int prev = (i + kWB - 1) % kWB, next = (i + 1) % kWB;
      for (int step = 0; step < kWB && wb_cnt[static_cast<size_t>(prev)] == 0; ++step) prev = (prev + kWB - 1) % kWB;
      for (int step = 0; step < kWB && wb_cnt[static_cast<size_t>(next)] == 0; ++step) next = (next + 1) % kWB;
      p = (wb_pts[static_cast<size_t>(prev)] + wb_pts[static_cast<size_t>(next)]) * 0.5f;
    }
    const V3 rad_d = norm3({p.x - wb_ctr.x, 0.0f, p.z - wb_ctr.z});
    wb_ring.push_back({p.x + rad_d.x * wb_rad_off, y_wb - wb_y_drop, p.z + rad_d.z * wb_rad_off});
  }
  for (int pass = 0; pass < 2; ++pass) {
    auto sm = wb_ring;
    for (int i = 0; i < kWB; ++i) {
      sm[static_cast<size_t>(i)] = wb_ring[static_cast<size_t>(i)] * 0.50f +
          (wb_ring[static_cast<size_t>((i + kWB - 1) % kWB)] + wb_ring[static_cast<size_t>((i + 1) % kWB)]) * 0.25f;
    }
    wb_ring.swap(sm);
  }
  if (want_leggings_band) {
    // Sleek 1.0 mm flat athletic compression waistband + delicate lower flatlock seam shadow groove
    emit_tube(dst, wb_ring, 0.0010f * h_scale, 0.0175f * h_scale, 8, true, gs.primary_mat, 0u, 0.90f);
    std::vector<V3> grv = wb_ring;
    for (auto& g : grv) g.y -= 0.0168f * h_scale;
    emit_tube(dst, grv, 0.00055f * h_scale, 0.0009f * h_scale, 6, true, gs.primary_mat, 0u, 0.58f);
    return;
  }
  emit_tube(dst, wb_ring, 0.0019f * h_scale, 0.0155f * h_scale, 8, true, gs.primary_mat, 0u, 0.85f);
  // Crisp lower waistband stitching contact-shadow groove
  {
    std::vector<V3> wb_grv = wb_ring;
    for (auto& g : wb_grv) g.y -= 0.0148f * h_scale;
    emit_tube(dst, wb_grv, 0.00070f * h_scale, 0.0012f * h_scale, 6, true, gs.primary_mat, 0u, 0.46f);
  }
  const std::array<int, 5> loop_bins{{21, 15, 27, 9, 0}};
  for (int lb : loop_bins) {
    const V3 lp = wb_ring[static_cast<size_t>(lb)];
    const V3 rad_d = norm3({lp.x - wb_ctr.x, 0.0f, lp.z - wb_ctr.z});
    const std::vector<V3> loop_spine{
        lp + V3{0.0f, -0.017f * h_scale, 0.0f} + rad_d * (0.0022f * h_scale),
        lp + rad_d * (0.0036f * h_scale),
        lp + V3{0.0f, +0.016f * h_scale, 0.0f} + rad_d * (0.0022f * h_scale),
    };
    emit_tube(dst, loop_spine, 0.0012f * h_scale, 0.0046f * h_scale, 6, false, gs.primary_mat, 0u, 0.86f, true);
  }
  std::vector<V3> fly;
  constexpr int kFly = 7;
  for (int k = 0; k <= kFly; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(kFly);
    const float fy = y_wb - (0.014f + 0.142f * u) * h_scale;
    const float fx = -0.007f * h_scale * (1.0f - 0.30f * u);
    const float fz = sample_garment_front_z(dst, fx, fy, h_scale, wb_ctr.z + 0.115f * h_scale);
    fly.push_back({fx, fy, fz + 0.0018f * h_scale});
  }
  emit_tube(dst, fly, 0.0013f * h_scale, 0.0102f * h_scale, 6, false, gs.primary_mat, 0u, 0.76f, true);
  // Flat-felled double-needle topstitching along the curved trouser J-fly
  emit_flat_felled_seam_beads(dst, fly, {0.0f, 0.0f, 1.0f}, 0.0022f * h_scale,
                              gs.primary_mat, gs.primary_mat, 0u, 0.84f);
  const float bz = sample_garment_front_z(dst, 0.0f, y_wb - 0.011f * h_scale, h_scale, wb_ctr.z + 0.120f * h_scale);
  emit_sculpted_dish_button(
      dst, {0.0f, y_wb - 0.011f * h_scale, bz + 0.0016f * h_scale}, {0.0f, 0.0f, 1.0f},
      {0.0f, 1.0f, 0.0f}, 0.0074f * h_scale,
      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), gs.primary_mat, 0u, 0.90f, false);

  // Curved tailored denim front scoop-pocket welts with flat-felled twin topstitching & corner rivets (Lukas Ref 1!)
  for (float sx : {-1.0f, 1.0f}) {
    std::vector<V3> scoop;
    constexpr int kSP = 6;
    for (int k = 0; k <= kSP; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kSP);  // 0 medial waist -> 1 lateral hip
      const float px = sx * (0.068f + 0.088f * u) * h_scale;
      const float py = y_wb - (0.022f + 0.062f * std::pow(u, 1.45f)) * h_scale;
      const float pz = sample_garment_front_z(dst, px, py, h_scale, wb_ctr.z + 0.105f * h_scale);
      scoop.push_back({px, py, pz + 0.0012f * h_scale});
    }
    emit_flat_felled_seam_beads(dst, scoop, {0.0f, 0.0f, 1.0f}, 0.0020f * h_scale,
                                gs.primary_mat, gs.primary_mat, 0u, 0.86f);
    const V3 rv_med = scoop.front();
    emit_cylinder(dst, rv_med + V3{0.0f, 0.0f, 0.0006f * h_scale}, rv_med + V3{0.0f, 0.0f, 0.0026f * h_scale},
                  0.0028f * h_scale, 0.0024f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.88f);
  }
}

}  // namespace bs::anatomy::clothing_detail
