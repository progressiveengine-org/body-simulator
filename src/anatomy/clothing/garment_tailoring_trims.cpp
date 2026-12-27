// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Tailored garment 3D collars (ribbed crewneck, standing storm collar, turned-down shirt/coat
 * collar, draped hoodie hood, shawl collar), contoured surface-hugging patch pockets, and
 * stitched high-visibility sleeve stripe bands.
 */
#include "anatomy/clothing/clothing_common.h"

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
    // Thick rounded ribbed crew-neck collar hugging clavicles cleanly ABOVE torso/neck skin (Lukas sweater, Hannah olive thermal!)
    constexpr int kS = 36;
    std::vector<V3> ring;
    ring.reserve(kS);
    for (int i = 0; i < kS; ++i) {
      const float ang = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kS);
      const float front_w = std::max(0.0f, std::cos(ang));
      const float dip = -0.016f * h_scale * front_w;
      const float px = na.cx + std::sin(ang) * (rx0 + 0.012f * h_scale);
      const float pz = na.cz + std::cos(ang) * (rz0 + 0.016f * h_scale);
      ring.push_back({px, y0 + 0.020f * h_scale + dip, pz});
    }
    emit_tube(dst, ring, 0.0056f * h_scale, 0.0125f * h_scale, 10, true, cmat, 3u, 0.86f);
    return;
  }

  if (gs.collar_style == CollarStyle::StandingStormCollar) {
    // Solid double-walled standing collar (Leon tall 66 mm anorak collar, Marek quilted vest, Maxim wool gaiter!)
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
      const float flare = 1.0f + 0.07f * std::sin(fv * kPi) + (gs.open_front ? 0.08f * fv : 0.03f * fv);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float ripple = 0.0014f * h_scale * std::sin(ang * 7.0f + fv * 3.0f) * std::sin(fv * kPi);
        const float y_dip = -0.012f * h_scale * std::max(0.0f, ca) * (1.0f - 0.55f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 * flare + ripple), y + y_dip, na.cz + ca * (rz0 * flare + ripple)};
        nrms[k] = norm3({sa, 0.08f * (fv - 0.4f), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0052f * h_scale, cmat, 3u, 0.88f, 0.64f, !gs.open_front);
    return;
  }

  if (gs.collar_style == CollarStyle::TurnedDownShirtCollar) {
    // Stage 4.38 + Phase L&H-5.1 Tailored Sleek Two-Piece Folded Shirt/Coat Collar (sits flat & natural against
    // neck/clavicles over crewneck knitwear — ZERO oversized stiff plastic shoulder wings!)
    constexpr int kU = 38;
    constexpr int kV = 10;
    const float y_col_base = na.y_base - 0.002f * h_scale;
    const float stand_h = gs.collar_height_m * 0.68f * h_scale;
    const float flap_drop = gs.collar_height_m * 0.72f * h_scale;
    const float flap_flare = gs.collar_height_m * 0.56f * h_scale;
    const float rx_c = rx0 + 0.008f * h_scale;
    const float rz_c = rz0 + 0.011f * h_scale;
    const float a_min = (gs.open_front ? 0.13f : 0.06f) * kPi;
    const float a_max = (2.0f - (gs.open_front ? 0.13f : 0.06f)) * kPi;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float front_tip = smoothstep01(0.32f, 0.94f, ca);
        const float tip_len = 1.0f + 0.28f * front_tip;
        const float y_dip = -0.010f * h_scale * std::max(0.0f, ca);

        float rad_add = 0.0055f * h_scale;
        float dy = 0.0f;
        float ny = 0.0f;
        if (fv <= 0.42f) {
          const float t = fv / 0.42f;
          rad_add += 0.0026f * h_scale * t;
          dy = t * stand_h;
          ny = 0.05f;
        } else if (fv <= 0.58f) {
          const float t = (fv - 0.42f) / 0.16f;
          const float arc = t * kPi;
          rad_add += (0.0026f + 0.0072f * (1.0f - std::cos(arc)) * 0.5f) * h_scale;
          dy = stand_h + 0.0038f * h_scale * std::sin(arc);
          ny = std::sin(arc) * 0.85f;
        } else {
          const float t = (fv - 0.58f) / 0.42f;
          rad_add += 0.0098f * h_scale + t * (flap_flare + 0.0055f * h_scale * front_tip) * tip_len;
          dy = stand_h - t * flap_drop * tip_len;
          ny = 0.34f - 0.16f * t;
        }
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx_c + rad_add), y_col_base + y_dip + dy, na.cz + ca * (rz_c + rad_add)};
        nrms[k] = norm3({sa, ny, ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0036f * h_scale, cmat, 3u, 0.90f, 0.44f, false);
    return;
  }

  if (gs.collar_style == CollarStyle::DrapedHoodieHood) {
    // Bunched 3D fabric hood resting behind nape & cascading onto shoulders + optional braided drawstrings!
    // Used for Timur Eckhardt's worn black hoodie AND Jonas Schilling's cream sherpa-lined arctic parka!
    constexpr int kU = 36;
    constexpr int kV = 9;
    const float h_fold = gs.collar_height_m * h_scale;
    const float a_min = gs.open_front ? (0.14f * kPi) : (0.04f * kPi);
    const float a_max = gs.open_front ? (1.86f * kPi) : (1.96f * kPi);
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float back_w = smoothstep01(-0.15f, 0.85f, -ca);  // Heavy bunched hood mass behind neck/shoulders!
        // Layered accordion fold billows behind neck
        const float billow = (0.016f + 0.042f * back_w) * h_scale * std::sin(fv * kPi * 0.92f) +
                             0.0045f * h_scale * std::sin(fv * 3.0f * kPi) * (0.4f + 0.6f * back_w);
        const float y_rise = h_fold * (0.65f + 0.45f * back_w) * std::sin(fv * kPi * 0.72f) -
                             0.024f * h_scale * fv * fv * back_w -
                             0.018f * h_scale * std::max(0.0f, ca) * (1.0f - 0.4f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 + 0.008f * h_scale + billow * 0.75f),
                  y0 + y_rise,
                  na.cz + ca * (rz0 + 0.008f * h_scale + billow)};
        nrms[k] = norm3({sa, 0.35f * (1.0f - fv), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0085f * h_scale, cmat, 3u, 0.86f, 0.82f, false);

    // Optional braided cotton hoodie drawstrings hanging down anterior chest (`#06 Timur`)
    if (gs.hood_drawstrings) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> ds;
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) / 10.0f;
          const float sway = sx * (0.022f + 0.006f * std::sin(u * kPi)) * h_scale;
          const float y = (na.y_base - 0.004f * h_scale) - u * 0.145f * h_scale;
          const float z = na.cz + rz0 + (0.016f + 0.030f * smoothstep01(0.0f, 0.45f, u)) * h_scale;
          ds.push_back({na.cx + sway, y, z});
        }
        emit_tube(dst, ds, 0.0024f * h_scale, 0.0024f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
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
        spine.push_back({na.cx + std::sin(ang) * (rx0 + 0.014f * h_scale),
                         y0 + 0.016f * h_scale * (1.0f - as / 0.35f),
                         na.cz + std::cos(ang) * (rz0 + 0.014f * h_scale)});
        rx_v.push_back(0.011f * h_scale);
        ry_v.push_back(0.022f * h_scale);
      } else {
        const float t = (as - 0.35f) / 0.65f;  // 0 clavicle -> 1 hip hem
        const float sgn = (s >= 0.0f) ? 1.0f : -1.0f;
        const float x = sgn * (gs.front_gap_m + 0.010f + 0.014f * std::sin(t * kPi)) * h_scale;
        const float y = (y0 - 0.005f * h_scale) - t * (y0 - gs.y_bottom_h * h_scale);
        const float z = (na.cz + rz0 + 0.048f * h_scale) + 0.032f * h_scale * std::sin(t * kPi);
        spine.push_back({x, y, z});
        rx_v.push_back(0.010f * h_scale);
        ry_v.push_back((0.020f - 0.005f * t) * h_scale);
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
  const float z_ctr = sample_garment_front_z(ref_garment, cx, cy, h_scale, 0.135f * h_scale);
  constexpr int kU = 6;
  constexpr int kV = 6;
  std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
  std::vector<V3> nrms(pts.size());
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);
    const float py = cy + (-1.0f + 2.0f * fv) * hh;
    // Open-top work-coat utility patch pockets taper cleanly at bottom mitered corners (Lukas Ref Photo 1!)
    const float corner_taper = (!with_flap && fv < 0.28f) ? (0.76f + 0.24f * (fv / 0.28f)) : 1.0f;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float px = cx + (-1.0f + 2.0f * fu) * hw * corner_taper;
      const float zs = sample_garment_front_z(ref_garment, px, py, h_scale, z_ctr);
      // Softly pillowed center tapering cleanly to stitched pocket perimeter (zero rigid protruding brick corners!)
      const float edge_b = std::sin(fu * kPi) * std::sin(fv * kPi);
      const float loft = (0.0014f + 0.0026f * std::sqrt(std::max(0.0f, edge_b))) * h_scale;
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      pts[k] = {px, py, zs + loft};
      nrms[k] = norm3({(px - cx) * 2.2f, (py - cy) * 1.4f, 1.0f});
    }
  }
  emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0024f * h_scale, mat, 2u, 0.86f, 0.44f, false);

  // Dark recessed pocket opening crease right at top rim (or beneath top flap)
  std::vector<V3> slit;
  const float slit_y = with_flap ? (cy + hh * 0.62f) : (cy + hh * 0.94f);
  for (int c = 0; c <= kU; ++c) {
    const float fu = static_cast<float>(c) / static_cast<float>(kU);
    const float px = cx + (-0.94f + 1.88f * fu) * hw;
    const float zs = sample_garment_front_z(ref_garment, px, slit_y, h_scale, z_ctr);
    slit.push_back({px, slit_y, zs + 0.0030f * h_scale});
  }
  emit_tube(dst, slit, 0.0016f * h_scale, 0.0020f * h_scale, 6, false, mat, 2u, 0.36f, true);

  if (!with_flap) {
    // Crisp folded top hem band along open utility pocket rim
    std::vector<V3> rim;
    const float rim_y = cy + hh * 0.84f;
    for (int c = 0; c <= kU; ++c) {
      const float fu = static_cast<float>(c) / static_cast<float>(kU);
      const float px = cx + (-0.98f + 1.96f * fu) * hw;
      const float zs = sample_garment_front_z(ref_garment, px, rim_y, h_scale, z_ctr);
      rim.push_back({px, rim_y, zs + 0.0040f * h_scale});
    }
    emit_tube(dst, rim, 0.0022f * h_scale, 0.0048f * h_scale, 6, false, mat, 2u, 0.90f, true);
    return;
  }

  // Contoured beveled top pocket flap hugging live chest curvature with dark underside shadow (`ao_inner = 0.38`)!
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
      const float zs = sample_garment_front_z(ref_garment, px, py, h_scale, z_ctr);
      const float loft = (0.0046f + 0.0014f * (1.0f - fv)) * h_scale;
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      fpts[k] = {px, py, zs + loft};
      fnrms[k] = norm3({(px - cx) * 1.8f, 0.15f, 1.0f});
    }
  }
  emit_thick_cloth_sheet(dst, fpts, fnrms, kU, kFV, 0.0022f * h_scale, mat, 2u, 0.90f, 0.38f, false);

  if (btn_mat != 0u) {
    const float by = cy + hh * 0.60f;
    const float bz = sample_garment_front_z(ref_garment, cx, by, h_scale, z_ctr);
    const V3 bp{cx, by, bz + 0.0068f * h_scale};
    emit_cylinder(dst, bp, bp + V3{0.0f, 0.0f, 0.0028f * h_scale}, 0.0044f * h_scale, 0.0042f * h_scale,
                  10, true, btn_mat, 2u, 0.90f);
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
      std::vector<V3> ring;
      constexpr int kS = 24;
      for (int s = 0; s < kS; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        ring.push_back({ctr.x + std::cos(a) * (r_x + 0.0018f * h_scale),
                        yb,
                        ctr.z + std::sin(a) * (r_z + 0.0018f * h_scale)});
      }
      emit_tube(dst, ring, 0.0026f * h_scale, 0.0145f * h_scale, 8, true, stripe_mat, j_band, 0.90f);
    }
  }
}

}  // namespace bs::anatomy::clothing_detail
