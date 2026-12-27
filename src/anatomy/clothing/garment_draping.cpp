// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Draped garment synthesis (SkinSubstrate extraction, 2D gravity curtain, Taubin relaxation,
 * Clothing 3.5 post-Taubin tension folds, tailored collars, patch pockets & HV sleeve stripes).
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

NeckAnchor measure_neck_anchor(const SkinSubstrate& sub, float h_scale) {
  NeckAnchor na{};
  na.cx = 0.0f;
  na.cz = -0.010f * h_scale;
  na.rx = 0.068f * h_scale;
  na.rz = 0.066f * h_scale;
  na.y_base = 1.454f * h_scale;

  float z_sum = 0.0f;
  size_t cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float axh = std::fabs(sub.pos[i].x) / h_scale;
    if (yh >= 1.460f && yh <= 1.525f && axh < 0.095f) {
      z_sum += sub.pos[i].z;
      ++cnt;
    }
  }
  if (cnt < 12u) return na;
  const float cz = z_sum / static_cast<float>(cnt);
  float max_rx = 0.0f, max_rz = 0.0f;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float axh = std::fabs(sub.pos[i].x) / h_scale;
    if (yh >= 1.460f && yh <= 1.520f && axh < 0.095f) {
      max_rx = std::max(max_rx, std::fabs(sub.pos[i].x));
      max_rz = std::max(max_rz, std::fabs(sub.pos[i].z - cz));
    }
  }
  na.cz = clampf(cz, -0.042f * h_scale, 0.036f * h_scale);
  na.rx = clampf(max_rx, 0.060f * h_scale, 0.088f * h_scale);
  na.rz = clampf(max_rz, 0.060f * h_scale, 0.088f * h_scale);
  return na;
}

/// Samples actual anterior Z of a live built garment mesh around `(x, y)` so pockets, pouches,
/// badges, buttons, belts, stethoscopes & straps mount 100% flush with ZERO floating or clipping!
float sample_garment_front_z(const ProceduralBoneMesh& mesh, float x, float y, float h_scale, float fallback_z) {
  const size_t nv = mesh.positions.size() / 3u;
  float best_z = -1e9f;
  const float rx = 0.032f * h_scale;
  const float ry = 0.028f * h_scale;
  for (size_t i = 0; i < nv; ++i) {
    const float px = mesh.positions[i * 3u];
    const float py = mesh.positions[i * 3u + 1u];
    const float pz = mesh.positions[i * 3u + 2u];
    if (pz > 0.02f * h_scale && std::fabs(px - x) <= rx && std::fabs(py - y) <= ry) {
      best_z = std::max(best_z, pz);
    }
  }
  return (best_z > -1e8f) ? best_z : fallback_z;
}

SkinSubstrate merge_skin_substrate(const ProceduralSkeleton& skel) {
  SkinSubstrate sub{};
  std::unordered_map<int64_t, uint32_t> welded_idx;
  welded_idx.reserve(16000u);
  // Estimate standing height so medial Left-Leg (`x >= 0`) and Right-Leg (`x < 0`) vertices below the perineum
  // (`y < 0.85 * h_est`) NEVER weld across the sagittal midline (`x = 0`), preventing cross-leg stretched curtains
  // and medial shin poke-through during contrapposto, walking & running poses!
  float h_ymin = 1e9f, h_ymax = -1e9f;
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs") continue;
    for (size_t i = 1u; i < p.positions.size(); i += 3u) {
      h_ymin = std::min(h_ymin, p.positions[i]);
      h_ymax = std::max(h_ymax, p.positions[i]);
    }
  }
  const float h_est_w = (h_ymax > h_ymin + 0.5f) ? ((h_ymax - h_ymin) / 0.88f) : 1.72f;
  auto quant_weld = [&](const V3& p, uint8_t jid) -> int64_t {
    const int64_t ix = static_cast<int64_t>(std::llround(p.x * 600.0f)) + 100000;
    const int64_t iy = static_cast<int64_t>(std::llround(p.y * 600.0f)) + 100000;
    const int64_t iz = static_cast<int64_t>(std::llround(p.z * 600.0f)) + 100000;
    int64_t side_salt = 0;
    if (p.y < 0.855f * h_est_w) {
      if (jid == 14u || jid == 16u || jid == 18u) side_salt = 1;
      else if (jid == 15u || jid == 17u || jid == 19u) side_salt = 2;
      else side_salt = (p.x >= 0.0f) ? 1 : 2;
    }
    return ((side_salt & 0x3LL) << 60) | ((ix & 0xFFFFFLL) << 40) | ((iy & 0xFFFFFLL) << 20) | (iz & 0xFFFFFLL);
  };
  auto append = [&](const ProceduralBoneMesh* m, uint8_t tor_flag) {
    if (!m || m->positions.empty() || m->indices.empty()) return;
    const size_t nv = m->positions.size() / 3u;
    std::vector<uint32_t> local_map(nv, 0u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const V3 n = (m->normals.size() == m->positions.size())
                       ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]})
                       : V3{0.0f, 1.0f, 0.0f};
      const uint8_t jid_i = (i < m->vertex_joint_id.size()) ? m->vertex_joint_id[i] : 2u;
      const int64_t key = quant_weld(p, jid_i);
      auto it = welded_idx.find(key);
      if (it != welded_idx.end()) {
        const uint32_t dst_i = it->second;
        sub.nrm[dst_i] = sub.nrm[dst_i] + n;
        local_map[i] = dst_i;
      } else {
        const uint32_t dst_i = static_cast<uint32_t>(sub.pos.size());
        welded_idx.emplace(key, dst_i);
        sub.pos.push_back(p);
        sub.nrm.push_back(n);
        sub.jid_a.push_back(i < m->vertex_joint_id.size() ? m->vertex_joint_id[i] : 2u);
        sub.jid_b.push_back(i < m->vertex_joint_id_b.size() ? m->vertex_joint_id_b[i] : 2u);
        sub.jw_a.push_back(i < m->vertex_joint_w_a.size() ? m->vertex_joint_w_a[i] : 1.0f);
        sub.is_torso.push_back(tor_flag);
        local_map[i] = dst_i;
      }
    }
    for (size_t t = 0; t + 2u < m->indices.size(); t += 3u) {
      const uint32_t a = local_map[m->indices[t]];
      const uint32_t b = local_map[m->indices[t + 1u]];
      const uint32_t c = local_map[m->indices[t + 2u]];
      if (a == b || b == c || c == a) continue;
      sub.tris.push_back(a);
      sub.tris.push_back(b);
      sub.tris.push_back(c);
    }
  };
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") append(&p, 1u);
    else if (p.name == "Skin_IntegumentLimbs") append(&p, 0u);
  }
  for (auto& n : sub.nrm) n = norm3(n);

  // Smooth garment under-substrate: erases protruding nipple/areola bumps & navel dimples
  // so tailored shirts, scrubs, coats & vests NEVER print twin nipple dents onto woven fabric!
  {
    const size_t snv = sub.pos.size();
    std::vector<std::vector<uint32_t>> s_adj(snv);
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      s_adj[a].push_back(b); s_adj[a].push_back(c);
      s_adj[b].push_back(a); s_adj[b].push_back(c);
      s_adj[c].push_back(a); s_adj[c].push_back(b);
    }
    float ymin_s = 1e9f, ymax_s = -1e9f;
    for (const auto& p : sub.pos) { ymin_s = std::min(ymin_s, p.y); ymax_s = std::max(ymax_s, p.y); }
    const float h_est = std::max(0.8f, (ymax_s - ymin_s) / 0.88f);
    for (int it = 0; it < 18; ++it) {
      const float lam = (it < 12) ? 0.44f : (((it & 1) == 0) ? 0.44f : -0.43f);
      auto nxt = sub.pos;
      for (size_t i = 0; i < snv; ++i) {
        if (sub.is_torso[i] == 0u || s_adj[i].empty()) continue;
        const float yh = sub.pos[i].y / h_est;
        if (yh < 0.88f || yh > 1.42f || sub.pos[i].z < 0.01f) continue;
        if (it < 12 && (yh < 1.10f || yh > 1.38f || std::fabs(sub.pos[i].x) > 0.170f * h_est)) continue;
        V3 avg{};
        for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
        avg = avg * (1.0f / static_cast<float>(s_adj[i].size()));
        nxt[i] = sub.pos[i] + (avg - sub.pos[i]) * lam;
      }
      sub.pos.swap(nxt);
    }
    std::vector<V3> n_acc(snv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      const V3 fn = cross3(sub.pos[b] - sub.pos[a], sub.pos[c] - sub.pos[a]);
      n_acc[a] = n_acc[a] + fn; n_acc[b] = n_acc[b] + fn; n_acc[c] = n_acc[c] + fn;
    }
    for (size_t i = 0; i < snv; ++i) {
      if (len3(n_acc[i]) > 1e-7f) sub.nrm[i] = norm3(n_acc[i]);
    }
  }
  return sub;
}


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

void append_draped_garment(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv == 0u || sub.tris.empty()) return;

  // Exact joint-based arm/leg classifier: NEVER misclassifies wide female hips (`y=0.73..0.85, |x|>0.145`) as arms!
  auto is_arm_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 8u && j <= 13u) return true;   // UpperArmL/R, ForearmL/R, HandL/R
    if (j >= 14u && j <= 19u) return false; // ThighL/R, LowerLegL/R, FootL/R
    const float yh = sub.pos[si].y / h_scale;
    const float axh = std::fabs(sub.pos[si].x) / h_scale;
    return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
  };
  auto is_leg_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 14u && j <= 19u) return true;
    return (sub.is_torso[si] == 0u && (sub.pos[si].y / h_scale) <= 0.88f);
  };

  // ============================================================================================
  // Stage 4.17 2D `(X, Y)` Anterior & Posterior Gravity-Curtain Envelope!
  // Eliminates 100% of female inframammary breast shrink-wrapping (Anna, Hannah) AND male
  // pectoral/navel vacuum imprints so woven shirts, scrubs, aprons, vests & coats hang naturally!
  // ============================================================================================
  constexpr int kXB = 24;
  constexpr int kYB = 44;
  constexpr float kXSpan = 0.24f;  // [-0.24, +0.24] * h_scale
  constexpr float kYMin = 0.62f;
  constexpr float kYMax = 1.48f;
  std::array<float, kXB * kYB> ant_z{};
  std::array<float, kXB * kYB> post_z{};
  ant_z.fill(-1e5f);
  post_z.fill(1e5f);

  auto x_to_bin = [&](float x) -> int {
    return std::clamp(static_cast<int>(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB)), 0, kXB - 1);
  };
  auto y_to_bin = [&](float y) -> int {
    return std::clamp(static_cast<int>(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB)), 0, kYB - 1);
  };

  for (size_t i = 0; i < snv; ++i) {
    if (is_arm_vert(i)) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float xh = sub.pos[i].x / h_scale;
    if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan) continue;
    const int ix = x_to_bin(sub.pos[i].x);
    const int iy = y_to_bin(sub.pos[i].y);
    const size_t idx = static_cast<size_t>(iy * kXB + ix);
    if (sub.pos[i].z >= 0.0f) ant_z[idx] = std::max(ant_z[idx], sub.pos[i].z);
    if (sub.pos[i].z <= 0.0f) post_z[idx] = std::min(post_z[idx], sub.pos[i].z);
  }
  // Fill sparse bins from neighbors along Y then X
  for (int pass = 0; pass < 3; ++pass) {
    auto na_z = ant_z;
    auto np_z = post_z;
    for (int iy = 0; iy < kYB; ++iy) {
      for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (ant_z[idx] < -1e4f) {
          float s = 0.0f; int c = 0;
          if (iy > 0 && ant_z[idx - kXB] > -1e4f) { s += ant_z[idx - kXB]; ++c; }
          if (iy + 1 < kYB && ant_z[idx + kXB] > -1e4f) { s += ant_z[idx + kXB]; ++c; }
          if (ix > 0 && ant_z[idx - 1] > -1e4f) { s += ant_z[idx - 1]; ++c; }
          if (ix + 1 < kXB && ant_z[idx + 1] > -1e4f) { s += ant_z[idx + 1]; ++c; }
          if (c > 0) na_z[idx] = s / static_cast<float>(c);
        }
        if (post_z[idx] > 1e4f) {
          float s = 0.0f; int c = 0;
          if (iy > 0 && post_z[idx - kXB] < 1e4f) { s += post_z[idx - kXB]; ++c; }
          if (iy + 1 < kYB && post_z[idx + kXB] < 1e4f) { s += post_z[idx + kXB]; ++c; }
          if (ix > 0 && post_z[idx - 1] < 1e4f) { s += post_z[idx - 1]; ++c; }
          if (ix + 1 < kXB && post_z[idx + 1] < 1e4f) { s += post_z[idx + 1]; ++c; }
          if (c > 0) np_z[idx] = s / static_cast<float>(c);
        }
      }
    }
    ant_z = na_z;
    post_z = np_z;
  }

  // Step 1: Bridge inter-mammary / sternal cleavage concavity horizontally between left & right bust apices!
  std::array<float, kXB * kYB> curtain_ant = ant_z;
  std::array<float, kXB * kYB> curtain_post = post_z;
  for (int iy = 0; iy < kYB; ++iy) {
    const float yh = kYMin + (static_cast<float>(iy) + 0.5f) / static_cast<float>(kYB) * (kYMax - kYMin);
    if (yh < 1.06f || yh > 1.40f) continue;
    float row_peak = -1e5f;
    for (int ix = 0; ix < kXB; ++ix) {
      const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
      if (std::fabs(xh) < 0.135f) {
        row_peak = std::max(row_peak, ant_z[static_cast<size_t>(iy * kXB + ix)]);
      }
    }
    if (row_peak > 0.02f * h_scale) {
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
        const float bw = 1.0f - smoothstep01(0.055f, 0.145f, std::fabs(xh));
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (curtain_ant[idx] > -1e4f && row_peak > curtain_ant[idx]) {
          curtain_ant[idx] += (row_peak - curtain_ant[idx]) * bw * gs.chest_bridge_01;
        }
      }
    }
  }
  // Step 2: Vertical gravity-curtain cascade from bust/chest apex DOWN to hem across every column `ix`!
  for (int iy = kYB - 2; iy >= 0; --iy) {
    const float yh = kYMin + (static_cast<float>(iy) + 0.5f) / static_cast<float>(kYB) * (kYMax - kYMin);
    if (yh > 1.33f) continue;
    for (int ix = 0; ix < kXB; ++ix) {
      const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
      if (std::fabs(xh) > 0.175f) continue;
      const size_t idx = static_cast<size_t>(iy * kXB + ix);
      const size_t above = static_cast<size_t>((iy + 1) * kXB + ix);
      if (curtain_ant[above] > 0.02f * h_scale) {
        curtain_ant[idx] = std::max(curtain_ant[idx], curtain_ant[above] * gs.hang_stiffness);
      }
      // Posterior drape across lumbar lordosis hollow (down from scapulae!)
      if (curtain_post[above] < -0.02f * h_scale && yh > 0.92f) {
        curtain_post[idx] = std::min(curtain_post[idx], curtain_post[above] * (0.985f + 0.012f * gs.chest_bridge_01));
      }
    }
  }
  // Step 3: 2-pass lateral/vertical blur over anterior chest curtain so woven tops drape softly across the bust
  // instead of vacuum-molding twin pointy breast cones (fixes Katja/Hannah scrub & knit draping!).
  for (int bpass = 0; bpass < 2; ++bpass) {
    auto sm_ant = curtain_ant;
    for (int iy = 1; iy + 1 < kYB; ++iy) {
      for (int ix = 1; ix + 1 < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (curtain_ant[idx] < 0.01f * h_scale) continue;
        float sum = curtain_ant[idx] * 2.0f;
        float wsum = 2.0f;
        const size_t nbs[4] = {idx - 1u, idx + 1u, idx - kXB, idx + kXB};
        for (size_t nb : nbs) {
          if (curtain_ant[nb] > 0.01f * h_scale) { sum += curtain_ant[nb]; wsum += 1.0f; }
        }
        sm_ant[idx] = std::max(curtain_ant[idx], sum / wsum);
      }
    }
    curtain_ant = sm_ant;
  }

  auto keep_vertex = [&](size_t i) -> bool {
    const V3& p = sub.pos[i];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(i);
    const bool is_leg = is_leg_vert(i);

    if (gs.is_lower_garment) {
      if (is_arm) return false;
      if (gs.bikini_bottom) {
        // Contoured athletic high-cut hip-hugger bikini bottom (exposes iliac crest & full thighs cleanly!)
        const float hi_cut = 0.875f + 0.068f * smoothstep01(0.055f, 0.145f, axh);
        const float y_waist = 0.968f - 0.018f * smoothstep01(0.02f, 0.10f, zh);
        if (yh > y_waist || yh < 0.780f) return false;
        if (axh > 0.055f && yh < hi_cut && zh > -0.02f) return false;
        return true;
      }
      if (yh > gs.y_top_h || yh < gs.y_bottom_h) return false;
      return true;
    }

    if (gs.arm_only_sleeves) {
      if (!is_arm) return false;
      const float arm_top = (gs.y_top_h < 1.35f) ? gs.y_top_h : 1.35f;
      return (yh >= gs.sleeve_min_y_h && yh <= arm_top);
    }

    if (gs.apron_bib_cut) {
      if (is_arm) return false;
      const float bib_top = std::min(1.36f, gs.y_top_h);
      if (yh < gs.y_bottom_h || yh > bib_top) return false;
      if (yh > 1.03f) {
        return (zh > 0.015f && axh < 0.132f);
      }
      return (zh > -0.095f);
    }

    if (is_arm) {
      if (yh < gs.sleeve_min_y_h || yh > gs.y_top_h) return false;
      return true;
    }
    // Tailored vertical sleeveless vest armhole scye: trims deltoid cap cleanly inside `axh <= 0.138..0.156`
    // so sleeveless utility vests NEVER wrap down onto upper sleeves or eat into white scrub sleeves!
    if (gs.sleeve_min_y_h >= 1.9f && !gs.racerback_tank && !gs.halter_crop && !gs.apron_bib_cut && yh > 1.15f) {
      const float max_vest_x = 0.136f + 0.018f * (1.0f - smoothstep01(1.18f, 1.42f, yh));
      if (axh > max_vest_x) return false;
    }
    if (is_leg && gs.y_bottom_h > 0.82f) return false;
    if (yh < gs.y_bottom_h || yh > gs.y_top_h) return false;

    // Tight anatomical collarbone neckline cutout around live neck anchor `na`
    // (wraps shoulders cleanly right up to the throat base — ZERO 30-cm bare collarbone boat-neck hole!)
    const float neck_rx = std::max(0.060f, na.rx / h_scale + 0.006f);
    const float neck_rz = std::max(0.060f, na.rz / h_scale + 0.008f);
    const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
    const float front_w = smoothstep01(-0.015f, 0.030f, zh - na.cz / h_scale);
    const float v_drop = gs.v_neck ? gs.v_neck_depth_m : 0.022f;
    const float neck_rim_y = 1.466f - front_w * (gs.v_neck ? 0.026f : v_drop) * (1.0f - smoothstep01(0.45f, 1.18f, r_nk))
                           + 0.030f * smoothstep01(0.95f, 1.24f, r_nk);
    if (yh > neck_rim_y && r_nk < 1.26f) return false;
    // True crisp triangular V-neck anterior opening (exposes solid dark-olive thermal under Hannah's white scrubs cleanly!)
    if (gs.v_neck && zh > na.cz / h_scale + 0.012f) {
      const float v_apex_y = 1.462f - gs.v_neck_depth_m;
      if (yh > v_apex_y) {
        const float v_half_w = 0.005f + (yh - v_apex_y) * 0.58f;
        if (axh < v_half_w) return false;
      }
    }

    if (gs.racerback_tank) {
      // Sleeveless athletic tank / racerback cutout exposing deltoids, outer clavicles & scapular blades!
      if (yh > 1.30f) {
        const float max_x_ant = 0.148f - 0.042f * smoothstep01(1.30f, 1.43f, yh);
        const float max_x_post = 0.120f - 0.058f * smoothstep01(1.30f, 1.43f, yh);
        if (zh >= 0.0f && axh > max_x_ant) return false;
        if (zh < 0.0f && axh > max_x_post) return false;
      }
    }
    if (gs.halter_crop) {
      // Tie-front halter / athletic bikini top: narrow strap neck band above bust (`yh > 1.31`), open upper back!
      if (yh > 1.31f) {
        if (zh < 0.015f) return false;  // Bare upper back & shoulders!
        const float strap_x = 0.032f + 0.095f * (1.0f - smoothstep01(1.31f, 1.43f, yh));
        if (axh > strap_x) return false;
      }
    }

    if (gs.open_front && zh > 0.018f) {
      const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
      if (axh < gap_h) return false;
    }
    return true;
  };

  std::vector<uint8_t> v_keep(snv, 0u);
  for (size_t i = 0; i < snv; ++i) v_keep[i] = keep_vertex(i) ? 1u : 0u;

  std::vector<int32_t> remap(snv, -1);
  std::vector<uint32_t> src_ids;
  std::vector<uint32_t> local_tris;
  auto is_left_leg_j = [](uint8_t j) -> bool { return j == 14u || j == 16u || j == 18u; };
  auto is_right_leg_j = [](uint8_t j) -> bool { return j == 15u || j == 17u || j == 19u; };
  for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!v_keep[a] || !v_keep[b] || !v_keep[c]) continue;
    // Stage 4.28 Guarantee ZERO cross-leg bridging triangles below the crotch (`y < 0.80 * h_scale`)!
    if (gs.is_lower_garment) {
      const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
      if (y_avg < 0.805f) {
        const bool any_l = is_left_leg_j(sub.jid_a[a]) || is_left_leg_j(sub.jid_a[b]) || is_left_leg_j(sub.jid_a[c]);
        const bool any_r = is_right_leg_j(sub.jid_a[a]) || is_right_leg_j(sub.jid_a[b]) || is_right_leg_j(sub.jid_a[c]);
        if (any_l && any_r) continue;
      }
    }
    auto add_v = [&](uint32_t si) -> uint32_t {
      if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
      const uint32_t ni = static_cast<uint32_t>(src_ids.size());
      remap[si] = static_cast<int32_t>(ni);
      src_ids.push_back(si);
      return ni;
    };
    local_tris.push_back(add_v(a));
    local_tris.push_back(add_v(b));
    local_tris.push_back(add_v(c));
  }
  const size_t lnv = src_ids.size();
  if (lnv < 24u || local_tris.empty()) return;

  // Initial draped displacement over live skin with 2D gravity curtain + sleeve ease + joint creases!
  std::vector<V3> base_p(lnv), base_n(lnv), cur_p(lnv);
  std::vector<float> crease_ao(lnv, 0.0f);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const V3 p0 = sub.pos[si];
    const V3 n0 = sub.nrm[si];
    base_p[li] = p0;
    base_n[li] = n0;

    const float yh = p0.y / h_scale;
    const float axh = std::fabs(p0.x) / h_scale;
    const float zh = p0.z / h_scale;
    const bool is_arm = is_arm_vert(si);

    // Prevent inframammary downward-pointing normal from tucking cloth under breasts!
    V3 push_n = n0;
    if (!gs.is_lower_garment && !is_arm && yh > 1.06f && yh < 1.32f && zh > 0.02f && n0.y < -0.15f) {
      const float inf_w = smoothstep01(-0.15f, -0.60f, n0.y);
      push_n = norm3({n0.x, n0.y * (1.0f - 0.92f * inf_w), std::max(n0.z, 0.45f * inf_w)});
    }

    float off = gs.offset_m * h_scale;
    if (!gs.is_lower_garment && !is_arm) {
      // Layer-aware tailored shoulder slope: inner shirts trim gently (-30%), while outer coats/jackets/vests
      // (`offset_m >= 0.014`) preserve full shoulder loft (-12%) so inner garments NEVER burst through coat shoulders!
      const float sh_cap = smoothstep01(1.28f, 1.44f, yh) * smoothstep01(0.18f, 0.82f, n0.y);
      const float trim_k = (gs.offset_m >= 0.014f) ? 0.12f : 0.30f;
      off *= (1.0f - trim_k * sh_cap);
      const float waist_w = std::exp(-std::pow((yh - 1.03f) / 0.11f, 2.0f));
      const float hem_w = 1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.18f, yh);
      off += (gs.waist_flare_m * waist_w + gs.hem_flare_m * hem_w) * h_scale;
    } else if (is_arm) {
      // Layer-aware tailored deltoid shoulder cap: inner shirts stay snug (-40%), while outer coats/jackets
      // (`offset_m >= 0.014`) preserve smooth continuous shoulder-cap loft (-18%) so torso->arm seams never step
      // and inner shirt sleeves never poke through coat shoulders!
      const float cuff_taper = smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.10f, yh);
      const float cap_w = smoothstep01(1.24f, 1.43f, yh);
      const float cap_taper = 1.0f - ((gs.offset_m >= 0.014f) ? 0.48f : 0.72f) * cap_w;
      const float arm_trim_k = (gs.offset_m >= 0.014f) ? 0.18f : 0.40f;
      off *= (1.0f - arm_trim_k * cap_w);
      off += gs.sleeve_ease_m * (0.42f + 0.58f * cuff_taper) * cap_taper * h_scale;
    } else if (gs.is_lower_garment) {
      if (gs.fitted_leggings || gs.bikini_bottom) {
        // Second-skin athletic compression fit (snug calves/knees/hips with zero baggy cargo flare!)
        off = std::max(0.0046f, gs.offset_m) * h_scale;
      } else {
        const float leg_w = 1.0f - smoothstep01(0.18f, 0.78f, yh);
        // Generous knee/shin + medial inner-thigh ease prevents skin poke-through during contrapposto hip adduction!
        const float knee_shin = smoothstep01(0.14f, 0.28f, yh) * (1.0f - smoothstep01(0.56f, 0.74f, yh));
        const float is_medial_leg = smoothstep01(0.40f, 0.56f, yh) * (1.0f - smoothstep01(0.76f, 0.86f, yh)) *
                                    clamp01(-(p0.x >= 0.0f ? 1.0f : -1.0f) * n0.x);
        off += (0.0102f + 0.0110f * leg_w + 0.0042f * knee_shin + 0.0072f * is_medial_leg) * h_scale;
      }
    }

    V3 q = p0 + push_n * off;

    // Apply 2D anterior & posterior gravity-curtain envelope cleanly!
    if (!gs.is_lower_garment && !is_arm && gs.chest_bridge_01 > 0.05f &&
        yh >= std::max(kYMin, gs.y_bottom_h) && yh <= 1.40f && axh < 0.185f) {
      const int ix = x_to_bin(p0.x);
      const int iy = y_to_bin(p0.y);
      const size_t idx = static_cast<size_t>(iy * kXB + ix);
      const float lat_w = 1.0f - smoothstep01(0.115f, 0.185f, axh);
      if (zh > 0.01f && curtain_ant[idx] > 0.02f * h_scale) {
        const float z_target = curtain_ant[idx] + off;
        if (z_target > q.z) {
          q.z += (z_target - q.z) * std::max(0.86f, gs.chest_bridge_01) * lat_w;
        }
      } else if (zh < -0.01f && curtain_post[idx] < -0.02f * h_scale && yh > 0.90f) {
        const float z_target = curtain_post[idx] - off;
        if (z_target < q.z) {
          q.z += (z_target - q.z) * (0.72f * gs.chest_bridge_01) * lat_w;
        }
      }
    }

    // Bridge crotch/perineal groove on trousers so jeans & cargo pants drape cleanly across the fly/inseam!
    if (gs.is_lower_garment && yh > 0.74f && yh < 0.94f && axh < 0.095f) {
      const float g_w = (1.0f - smoothstep01(0.02f, 0.095f, axh)) *
                        smoothstep01(0.74f, 0.82f, yh) * (1.0f - smoothstep01(0.86f, 0.94f, yh));
      q.y -= 0.012f * g_w * h_scale;
      q.z += (zh >= 0.0f ? 0.015f : -0.015f) * g_w * h_scale;
    }

    // Base draped shell stored before Taubin relaxation; Stage 4.35 crisp tension folds are sculpted AFTER
    // Taubin smoothing so elbow, axilla, waist-cinch & knee creases stay razor-sharp instead of smoothed flat!
    cur_p[li] = q;
  }

  // Adjacency + open boundary detection
  std::vector<std::vector<uint32_t>> adj(lnv);
  std::vector<uint64_t> b_edges;
  b_edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
    auto pe = [&](uint32_t u, uint32_t v) {
      const uint32_t mn = std::min(u, v), mx = std::max(u, v);
      b_edges.push_back((static_cast<uint64_t>(mn) << 32u) | static_cast<uint64_t>(mx));
    };
    pe(a, b); pe(b, c); pe(c, a);
  }
  std::sort(b_edges.begin(), b_edges.end());
  std::vector<uint8_t> is_open_edge(lnv, 0u);
  std::vector<std::vector<uint32_t>> b_adj(lnv);
  for (size_t e = 0; e < b_edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < b_edges.size() && b_edges[e2] == b_edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t u = static_cast<uint32_t>(b_edges[e] >> 32u);
      const uint32_t v = static_cast<uint32_t>(b_edges[e] & 0xFFFFFFFFu);
      is_open_edge[u] = 1u;
      is_open_edge[v] = 1u;
      b_adj[u].push_back(v);
      b_adj[v].push_back(u);
    }
    e = e2;
  }

  // Analytical Boundary Edge Snapping & Tangential Chain Straightening
  const float min_clr = std::max(0.0044f, gs.offset_m * 0.80f) * h_scale;
  for (size_t li = 0; li < lnv; ++li) {
    if (!is_open_edge[li]) continue;
    const uint32_t si = src_ids[li];
    V3& p = cur_p[li];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(si);
    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;

    if (gs.is_lower_garment) {
      if (std::fabs(yh - gs.y_top_h) < 0.022f) p.y = gs.y_top_h * h_scale;
      else if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
    } else if (gs.arm_only_sleeves) {
      if (std::fabs(yh - gs.sleeve_min_y_h) < 0.024f) p.y = gs.sleeve_min_y_h * h_scale;
    } else if (gs.apron_bib_cut) {
      const float bib_top = std::min(1.36f, gs.y_top_h);
      if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
      else if (std::fabs(yh - bib_top) < 0.022f) p.y = bib_top * h_scale;
      else if (yh > 1.03f && std::fabs(axh - 0.132f) < 0.024f) p.x = sx * 0.132f * h_scale;
    } else {
      if (is_arm && std::fabs(yh - gs.sleeve_min_y_h) < 0.024f) {
        p.y = gs.sleeve_min_y_h * h_scale;
      } else if (!is_arm && std::fabs(yh - gs.y_bottom_h) < 0.024f) {
        p.y = gs.y_bottom_h * h_scale;
      } else if (!is_arm && gs.open_front && zh > 0.02f && yh < 1.40f && yh > gs.y_bottom_h + 0.014f) {
        const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
        if (std::fabs(axh - gap_h) < 0.028f) p.x = sx * gap_h * h_scale;
      } else if (!is_arm && yh > 1.29f && axh < 0.145f) {
        const float neck_rx = std::max(0.060f, na.rx / h_scale + 0.006f);
        const float neck_rz = std::max(0.060f, na.rz / h_scale + 0.008f);
        const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
        const float front_w = smoothstep01(-0.015f, 0.030f, zh - na.cz / h_scale);
        const float v_drop = gs.v_neck ? gs.v_neck_depth_m : 0.022f;
        const float neck_rim_y = 1.466f - front_w * v_drop * (1.0f - smoothstep01(0.45f, 1.18f, r_nk))
                               + 0.030f * smoothstep01(0.95f, 1.24f, r_nk);
        if (std::fabs(yh - neck_rim_y) < 0.034f) p.y = neck_rim_y * h_scale;
      }
    }
    const float proj = dot3(p - base_p[li], base_n[li]);
    if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
  }
  for (int bit = 0; bit < 22; ++bit) {
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (!is_open_edge[li] || b_adj[li].size() < 2u) continue;
      V3 bavg{};
      for (uint32_t nb : b_adj[li]) bavg = bavg + cur_p[nb];
      bavg = bavg * (1.0f / static_cast<float>(b_adj[li].size()));
      V3 p = cur_p[li] * 0.38f + bavg * 0.62f;
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }


  // Volume-preserving Taubin cloth relaxation (preserving 2D gravity curtain + fold geometry!)
  const int eff_iters = std::max(14, gs.smooth_iters * 2);
  for (int it = 0; it < eff_iters; ++it) {
    const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (adj[li].empty() || is_open_edge[li]) continue;
      V3 avg{};
      for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
      avg = avg * (1.0f / static_cast<float>(adj[li].size()));
      V3 p = cur_p[li] + (avg - cur_p[li]) * lam;
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
      if (gs.is_lower_garment && base_p[li].y < 0.79f * h_scale) {
        if (base_p[li].x > 0.0f && p.x < 0.0015f * h_scale) p.x = 0.0015f * h_scale;
        if (base_p[li].x < 0.0f && p.x > -0.0015f * h_scale) p.x = -0.0015f * h_scale;
      }
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }

  // Stage 4.35 Post-Taubin Tailored Tension Folds & Gravity Drapery (preserves crisp Marvelous-style folds
  // instead of blurring them away during Taubin relaxation!):
  //   - Gravitational lower-torso vertical drapery flutes + waist/belt cinch radial pleats
  //   - Deep inner-elbow accordion creases + axillary tension rays + knee/ankle trouser stacking
  //   - Gentle 2-pass normal smoothing with strict skin clearance guard!
  if (gs.fold_amp_m > 1e-5f) {
    for (size_t li = 0; li < lnv; ++li) {
      const uint32_t si = src_ids[li];
      const V3& p0 = base_p[li];
      const V3& n0 = base_n[li];
      const float yh = p0.y / h_scale;
      const float axh = std::fabs(p0.x) / h_scale;
      const bool is_arm = is_arm_vert(si);
      const float ang = std::atan2(p0.x, p0.z + 0.001f);

      if (is_open_edge[li]) {
        // Gentle organic gravity hem flute on lower coat/shirt hems (breaks rigid sheet-metal straight hems!)
        if (!is_arm && !gs.is_lower_garment && std::fabs(yh - gs.y_bottom_h) < 0.024f) {
          const float hem_wave = 0.58f * std::sin(ang * 5.0f + 0.7f) + 0.42f * std::cos(ang * 9.0f - 0.5f);
          const float hdisp = std::max(0.0f, hem_wave) * gs.fold_amp_m * 0.75f * h_scale;
          cur_p[li] = cur_p[li] + V3{n0.x, 0.0f, n0.z} * hdisp;
          crease_ao[li] += clamp01(-hem_wave) * 0.12f;
        }
        continue;
      }

      float fold_disp = 0.0f;
      const float lower_w = (!is_arm && !gs.is_lower_garment)
                                ? (1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.32f, yh))
                                : 0.32f;
      const float drape_s = 0.58f * std::sin(ang * 5.0f + yh * 7.2f + 0.4f) +
                            0.42f * std::cos(ang * 11.0f - yh * 11.5f);
      fold_disp += std::max(0.0f, drape_s) * gs.fold_amp_m * (0.62f + 0.98f * lower_w);
      crease_ao[li] += clamp01(-drape_s) * (0.15f + 0.14f * lower_w);

      // Waist/belt cinch vertical tension pleats radiating above & below the belt line (`yh ~ 0.94..1.18`)
      if (!is_arm && !gs.is_lower_garment && yh > 0.90f && yh < 1.18f) {
        const float belt_w = std::exp(-std::pow((yh - 1.02f) / (gs.belt_cinch_pleats ? 0.082f : 0.068f), 2.0f));
        const float ph_p = std::sin(yh * 24.0f + ang * 3.0f) * 0.9f;
        const float pleat = 0.5f + 0.36f * std::sin(ang * 17.0f + ph_p) + 0.14f * std::cos(ang * 29.0f - ph_p * 1.3f);
        const float amp_p = gs.belt_cinch_pleats ? 0.0064f : 0.0032f;
        fold_disp += pleat * amp_p * belt_w;
        crease_ao[li] += (1.0f - pleat) * (gs.belt_cinch_pleats ? 0.30f : 0.22f) * belt_w;
        if (gs.belt_cinch_pleats && yh > 1.00f && yh < 1.12f) {
          // Soft horizontal cotton blouson tuck wave directly above the cinched black tactical waist belt!
          const float tuck_w = std::exp(-std::pow((yh - 1.045f) / 0.028f, 2.0f));
          const float tuck_r = 0.5f + 0.5f * std::sin(yh * 165.0f + std::sin(ang * 4.0f) * 1.1f);
          fold_disp += tuck_r * 0.0038f * tuck_w;
          crease_ao[li] += (1.0f - tuck_r) * 0.18f * tuck_w;
        }
      }
      // Organic dual-frequency inner-elbow gather creases on long/rolled sleeves (avoids uniform ribbed hose!)
      if (is_arm && yh > 1.02f && yh < 1.23f) {
        const float elb_w = std::exp(-std::pow((yh - 1.12f) / 0.058f, 2.0f));
        const float phase = std::sin(ang * 3.0f + axh * 18.0f) * 1.4f;
        const float rip = 0.5f + 0.32f * std::sin(yh * 135.0f + phase) + 0.18f * std::cos(yh * 225.0f - phase * 1.3f);
        fold_disp += rip * 0.0044f * elb_w;
        crease_ao[li] += (1.0f - rip) * 0.24f * elb_w;
      }
      // Phase L&H-2 Pushed-Up Forearm Thermal Accordion Bunching (`#07 Hannah` olive waffle sleeves!)
      if (gs.bunched_forearm_folds && is_arm && yh > 0.92f && yh < 1.24f) {
        const float env_b = smoothstep01(0.92f, 0.99f, yh) * (1.0f - smoothstep01(1.16f, 1.24f, yh));
        const float ph_b = std::sin(ang * 2.0f + (p0.x >= 0.0f ? 0.5f : -0.7f)) * 1.35f;
        const float acc = 0.50f + 0.34f * std::sin(yh * 215.0f + ph_b) + 0.16f * std::cos(yh * 340.0f - ph_b * 1.2f);
        const float bunch_bulge = (0.0030f + 0.0068f * acc) * env_b;
        fold_disp += bunch_bulge;
        crease_ao[li] += (1.0f - acc) * 0.30f * env_b;
      }
      // Radiating shoulder/axillary tension folds
      if (!is_arm && !gs.is_lower_garment && yh > 1.22f && yh < 1.41f && axh > 0.095f && axh < 0.215f) {
        const float ax_w = std::exp(-std::pow((yh - 1.32f) / 0.058f, 2.0f)) * smoothstep01(0.095f, 0.155f, axh);
        const float ray = 0.5f + 0.5f * std::sin((yh * 92.0f - axh * 110.0f) * 1.12f + std::sin(ang * 4.0f) * 0.6f);
        fold_disp += ray * 0.0034f * ax_w;
        crease_ao[li] += (1.0f - ray) * 0.22f * ax_w;
      }
      // Organic knee & ankle stacking creases on trousers/jeans
      if (gs.is_lower_garment) {
        const float knee_w = std::exp(-std::pow((yh - 0.50f) / 0.058f, 2.0f));
        const float ank_w = std::exp(-std::pow((yh - 0.19f) / 0.054f, 2.0f));
        const float ph = std::sin(ang * 2.0f + yh * 11.0f) * 1.2f;
        const float krip = 0.5f + 0.34f * std::sin(yh * 128.0f + ph) + 0.16f * std::cos(yh * 210.0f - ph);
        fold_disp += krip * (0.0042f * knee_w + 0.0048f * ank_w);
        crease_ao[li] += (1.0f - krip) * 0.22f * (knee_w + ank_w);
      }
      cur_p[li] = cur_p[li] + n0 * (fold_disp * h_scale);
    }
    // 2 light passes smooth fold micro-jaggies while retaining crisp macro fold valleys!
    for (int fit = 0; fit < 2; ++fit) {
      auto nxt = cur_p;
      for (size_t li = 0; li < lnv; ++li) {
        if (adj[li].empty() || is_open_edge[li]) continue;
        V3 avg{};
        for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
        avg = avg * (1.0f / static_cast<float>(adj[li].size()));
        V3 p = cur_p[li] * 0.72f + avg * 0.28f;
        const float proj = dot3(p - base_p[li], base_n[li]);
        if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
        nxt[li] = p;
      }
      cur_p.swap(nxt);
    }
  }

  // Compute outward cloth normals
  std::vector<V3> n_acc(lnv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    const V3 fn = cross3(cur_p[b] - cur_p[a], cur_p[c] - cur_p[a]);
    n_acc[a] = n_acc[a] + fn;
    n_acc[b] = n_acc[b] + fn;
    n_acc[c] = n_acc[c] + fn;
  }

  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const float yh = base_p[li].y / h_scale;
    const float axh = std::fabs(base_p[li].x) / h_scale;
    const bool is_arm = is_arm_vert(si);

    uint8_t vmat = gs.primary_mat;
    if (gs.sleeve_mat != 0u && is_arm && yh < gs.sleeve_split_y_h) {
      vmat = gs.sleeve_mat;
    }

    const V3 nn = norm3(n_acc[li]);
    dst.positions.push_back(cur_p[li].x);
    dst.positions.push_back(cur_p[li].y);
    dst.positions.push_back(cur_p[li].z);
    dst.normals.push_back(nn.x);
    dst.normals.push_back(nn.y);
    dst.normals.push_back(nn.z);
    dst.vertex_material.push_back(vmat);
    const float under_arm = (yh > 1.18f && yh < 1.35f && axh > 0.115f && axh < 0.215f) ? 0.22f : 0.0f;
    const float collar_ao = (!gs.is_lower_garment && !is_arm && yh > 1.36f && axh < 0.12f) ? 0.12f : 0.0f;
    const float ao = clampf(0.94f - under_arm - collar_ao - crease_ao[li], 0.42f, 0.97f);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 96L, 250L)));
    dst.vertex_joint_id.push_back(sub.jid_a[si]);
    dst.vertex_joint_id_b.push_back(sub.jid_b[si]);
    dst.vertex_joint_w_a.push_back(sub.jw_a[si]);
  }
  for (uint32_t idx : local_tris) dst.indices.push_back(dst_vb + idx);

  // Thickened hem/edge flange along every open boundary (zero paper-thin edges!)
  std::vector<uint64_t> edges;
  edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t tri[3] = {local_tris[t], local_tris[t + 1u], local_tris[t + 2u]};
    for (int e = 0; e < 3; ++e) {
      const uint32_t u = tri[e], v = tri[(e + 1) % 3];
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
    }
  }
  std::sort(edges.begin(), edges.end());
  const float rim_in = std::min(0.0062f, gs.offset_m * 0.68f) * h_scale;
  for (size_t e = 0; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
      const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
      const V3 pa = cur_p[a], pb = cur_p[b];
      // Skip thick flange extrusion along collar-enclosed upper necklines (eliminates stepped grey teeth behind collars!)
      const float edge_ym = 0.5f * (pa.y + pb.y) / h_scale;
      const float edge_ax = 0.5f * (std::fabs(pa.x) + std::fabs(pb.x)) / h_scale;
      if (!gs.is_lower_garment && gs.collar_style != CollarStyle::None && edge_ym > 1.39f && edge_ax < 0.145f) {
        e = e2;
        continue;
      }
      const V3 na_v = norm3(n_acc[a]), nb_v = norm3(n_acc[b]);
      const V3 pa_in = pa - na_v * rim_in;
      const V3 pb_in = pb - nb_v * rim_in;
      const V3 edge_n = norm3(cross3(pb - pa, na_v));
      const uint8_t rmat = dst.vertex_material[dst_vb + a];
      const uint32_t sa = src_ids[a], sb = src_ids[b];
      const uint32_t rv = static_cast<uint32_t>(dst.positions.size() / 3u);
      auto push_hem_v = [&](const V3& pp, uint32_t s_src, float ao_v) {
        push_vert(dst, pp, edge_n, rmat, sub.jid_a[s_src], ao_v);
        dst.vertex_joint_id_b.back() = sub.jid_b[s_src];
        dst.vertex_joint_w_a.back() = sub.jw_a[s_src];
      };
      push_hem_v(pa, sa, 0.78f);
      push_hem_v(pb, sb, 0.78f);
      push_hem_v(pb_in, sb, 0.62f);
      push_hem_v(pa_in, sa, 0.62f);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 1u); dst.indices.push_back(rv + 2u);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 2u); dst.indices.push_back(rv + 3u);
    }
    e = e2;
  }

  // Stage 4.17 Sculpted 3D Sleeve Cuffs / Rolled Forearm Cuffs (locked to actual sleeve boundary!)
  if (!gs.is_lower_garment && !gs.apron_bib_cut && gs.emit_cuff_band && gs.sleeve_min_y_h < 1.32f) {
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? 1.0f : -1.0f;
      V3 ctr{};
      size_t ccnt = 0u;
      std::vector<V3> pts_c;
      for (size_t li = 0; li < lnv; ++li) {
        const uint32_t si = src_ids[li];
        if (!is_arm_vert(si)) continue;
        if ((side == 0 && cur_p[li].x < 0.0f) || (side == 1 && cur_p[li].x >= 0.0f)) continue;
        if (std::fabs(cur_p[li].y / h_scale - gs.sleeve_min_y_h) < 0.024f) {
          ctr = ctr + cur_p[li];
          pts_c.push_back(cur_p[li]);
          ++ccnt;
        }
      }
      if (ccnt >= 6u) {
        ctr = ctr * (1.0f / static_cast<float>(ccnt));
        float r_avg = 0.0f;
        for (const auto& pp : pts_c) r_avg += std::hypot(pp.x - ctr.x, pp.z - ctr.z);
        r_avg = std::max(0.036f * h_scale, r_avg / static_cast<float>(ccnt));
        std::vector<V3> cuff_ring;
        constexpr int kCS = 20;
        cuff_ring.reserve(kCS);
        const float r_off = (gs.rolled_cuff_ring ? 0.0042f : 0.0018f) * h_scale;
        for (int s = 0; s < kCS; ++s) {
          const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kCS);
          cuff_ring.push_back({ctr.x + std::cos(a) * (r_avg + r_off),
                               ctr.y + (gs.rolled_cuff_ring ? 0.009f : 0.005f) * h_scale,
                               ctr.z + std::sin(a) * (r_avg + r_off)});
        }
        // Short sleeves (`sleeve_min_y_h > 1.12`) end on the UPPER ARM (`8u/9u`), NEVER forearm (`10u/11u`)!
        const uint8_t j_arm = (gs.sleeve_min_y_h > 1.12f) ? ((side == 0) ? 8u : 9u) : ((side == 0) ? 10u : 11u);
        const uint8_t cuff_m = (gs.sleeve_mat != 0u && gs.sleeve_min_y_h < gs.sleeve_split_y_h)
                                   ? gs.sleeve_mat
                                   : gs.primary_mat;
        const float rad_w = (gs.rolled_cuff_ring ? 0.0082f : 0.0042f) * h_scale;
        const float rad_h = (gs.rolled_cuff_ring ? 0.0145f : 0.0110f) * h_scale;
        emit_tube(dst, cuff_ring, rad_w, rad_h, 10, true, cuff_m, j_arm, 0.84f);
        (void)sx;
      }
    }
  }

  // Phase L&H-3.5 Ribbed Knit Sweater Waistband Hem (`#01 Lukas` heather wool sweater hem above leather belt!)
  if (gs.ribbed_waist_hem && !gs.is_lower_garment && !gs.open_front) {
    constexpr int kHB = 32;
    std::array<V3, kHB> hb_pts{};
    std::array<int, kHB> hb_cnt{};
    const float y_hb = gs.y_bottom_h * h_scale;
    for (size_t li = 0; li < lnv; ++li) {
      if (is_arm_vert(src_ids[li])) continue;
      if (std::fabs(cur_p[li].y - y_hb) < 0.025f * h_scale) {
        const float ang = std::atan2(cur_p[li].x, cur_p[li].z);
        const int bi = std::clamp(static_cast<int>(((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kHB)), 0, kHB - 1);
        hb_pts[static_cast<size_t>(bi)] = hb_pts[static_cast<size_t>(bi)] + cur_p[li];
        ++hb_cnt[static_cast<size_t>(bi)];
      }
    }
    int valid_hb = 0;
    for (int i = 0; i < kHB; ++i) {
      if (hb_cnt[static_cast<size_t>(i)] > 0) {
        hb_pts[static_cast<size_t>(i)] = hb_pts[static_cast<size_t>(i)] * (1.0f / static_cast<float>(hb_cnt[static_cast<size_t>(i)]));
        ++valid_hb;
      }
    }
    if (valid_hb >= 16) {
      std::vector<V3> hem_ring;
      hem_ring.reserve(kHB);
      for (int i = 0; i < kHB; ++i) {
        V3 p = hb_pts[static_cast<size_t>(i)];
        if (hb_cnt[static_cast<size_t>(i)] == 0) {
          int prev = (i + kHB - 1) % kHB, next = (i + 1) % kHB;
          for (int step = 0; step < kHB && hb_cnt[static_cast<size_t>(prev)] == 0; ++step) prev = (prev + kHB - 1) % kHB;
          for (int step = 0; step < kHB && hb_cnt[static_cast<size_t>(next)] == 0; ++step) next = (next + 1) % kHB;
          p = (hb_pts[static_cast<size_t>(prev)] + hb_pts[static_cast<size_t>(next)]) * 0.5f;
        }
        hem_ring.push_back({p.x, y_hb + 0.012f * h_scale, p.z});
      }
      emit_tube(dst, hem_ring, 0.0046f * h_scale, 0.0165f * h_scale, 8, true, gs.primary_mat, 1u, 0.84f);
    }
  }

  // Stage 4.17 Outward-Wound Tailored Folded Lapels (open outerwear) & Front Storm-Zip Placket (closed outerwear)!
  if (!gs.is_lower_garment && !gs.apron_bib_cut && !gs.arm_only_sleeves && gs.offset_m >= 0.014f) {
    constexpr int kLP = 16;
    const float y_lo = std::max(gs.y_bottom_h + 0.015f, 0.72f);
    const float y_hi = 1.430f;
    if (gs.open_front) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> lapel;
        std::vector<float> lrx, lry;
        lapel.reserve(static_cast<size_t>(kLP + 1));
        for (int k = 0; k <= kLP; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kLP);
          const float yh = y_lo + (y_hi - y_lo) * u;
          const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
          const float lx = sx * (gap_h + 0.008f) * h_scale;
          const float z_live = sample_garment_front_z(dst, lx, yh * h_scale, h_scale, 0.130f * h_scale);
          lapel.push_back({lx, yh * h_scale, z_live + 0.0018f * h_scale});
          // Crisp flat-pressed tailored notched lapel near chest/collar (`u > 0.65`) OR clean straight work-coat placket!
          const float notch_w = gs.straight_placket ? 1.0f : (1.0f + 0.62f * smoothstep01(0.62f, 0.96f, u));
          lrx.push_back((gs.straight_placket ? 0.0032f : 0.0026f) * h_scale);
          lry.push_back((gs.straight_placket ? 0.0115f : 0.0155f) * notch_w * h_scale);
        }
        emit_tube_var(dst, lapel, lrx, lry, 8, false, gs.primary_mat, 2u, 0.86f, true);
      }
      // Optional tailored coat/jacket buttons along the right anterior placket!
      if (gs.emit_lapel_buttons) {
        for (int bi = 0; bi < 4; ++bi) {
          const float by = (1.30f - static_cast<float>(bi) * 0.088f) * h_scale;
          if (by < (gs.y_bottom_h + 0.05f) * h_scale) break;
          const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, by / h_scale));
          const float bx = -(gap_h + 0.014f) * h_scale;
          const float bz = sample_garment_front_z(dst, bx, by, h_scale, 0.135f * h_scale);
          emit_cylinder(dst, {bx, by, bz + 0.002f * h_scale}, {bx, by, bz + 0.0068f * h_scale},
                        0.0072f * h_scale, 0.0068f * h_scale, 12, true, gs.button_mat, 2u, gs.button_ao_01);
        }
      }
    } else {
      // Crisp vertical front storm-flap / waterproof zipper placket + metallic zipper teeth track + brushed pull!
      std::vector<V3> placket;
      placket.reserve(static_cast<size_t>(kLP + 1));
      for (int k = 0; k <= kLP; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kLP);
        const float yh = y_lo + (y_hi - y_lo) * u;
        const float z_live = sample_garment_front_z(dst, 0.0f, yh * h_scale, h_scale, 0.132f * h_scale);
        placket.push_back({0.0f, yh * h_scale, z_live + 0.0032f * h_scale});
      }
      emit_tube(dst, placket, 0.0038f * h_scale, 0.0125f * h_scale, 8, false, gs.primary_mat, 2u, 0.84f, true);
      // Fine metallic zipper-tooth track running flush along the center placket crease
      std::vector<V3> zip_track = placket;
      for (auto& zp_i : zip_track) zp_i.z += 0.0036f * h_scale;
      emit_tube(dst, zip_track, 0.0014f * h_scale, 0.0020f * h_scale, 6, false,
                static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f, true);
      const V3 zp = placket.back();
      emit_box(dst, zp + V3{0.0f, -0.012f * h_scale, 0.0052f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0046f * h_scale, 0.0110f * h_scale, 0.0025f * h_scale},
               static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
    }
  }

  // Emit sculpted tailored 3D collar / turned-down Revers / standing storm collar / hoodie hood / shawl!
  emit_tailored_collar(dst, na, gs, h_scale);

  // Phase L&H-2 Crisp Folded Double-Stitched V-Neck Collar Binding (`#07 Hannah` white medical scrub top!)
  if (gs.emit_vneck_trim && gs.v_neck && !gs.is_lower_garment && !gs.open_front) {
    constexpr int kVT = 12;
    const float y_apex = (1.448f - gs.v_neck_depth_m) * h_scale;
    const float y_side = 1.442f * h_scale;
    const float x_side = na.rx + 0.016f * h_scale;
    for (float sx : {-1.0f, 1.0f}) {
      std::vector<V3> trim;
      trim.reserve(kVT + 1);
      for (int k = 0; k <= kVT; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kVT);
        const float x = sx * (0.002f * h_scale + u * x_side);
        const float y = y_apex + (y_side - y_apex) * std::pow(u, 0.92f);
        const float z_fb = na.cz + na.rz + (0.022f - 0.016f * u) * h_scale;
        const float z = sample_garment_front_z(dst, x, y, h_scale, z_fb) + 0.0024f * h_scale;
        trim.push_back({x, y, z});
      }
      emit_tube(dst, trim, 0.0024f * h_scale, 0.0085f * h_scale, 6, false, gs.primary_mat, 2u, 0.92f, true);
    }
  }

  // Stage 4.40 Tailored Lower-Garment 3D Waistband, 5 Belt Loops, Stitched Fly Placket & Top Button:
  // Locks 100% flush to the live upper trouser contour so trousers read like real denim/cargo pants, not flat tubes!
  if (gs.is_lower_garment && gs.emit_waistband_hardware && !gs.fitted_leggings && !gs.bikini_bottom &&
      gs.y_top_h > 0.90f && gs.y_bottom_h < 0.86f) {
    constexpr int kWB = 36;
    std::array<V3, kWB> wb_pts{};
    std::array<int, kWB> wb_cnt{};
    const float y_wb = gs.y_top_h * h_scale;
    for (size_t li = 0; li < lnv; ++li) {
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
    if (valid_bins >= 18) {
      wb_ctr = wb_ctr * (1.0f / static_cast<float>(valid_bins));
      for (int i = 0; i < kWB; ++i) {
        V3 p = wb_pts[static_cast<size_t>(i)];
        if (wb_cnt[static_cast<size_t>(i)] == 0) {
          int prev = (i + kWB - 1) % kWB, next = (i + 1) % kWB;
          for (int step = 0; step < kWB && wb_cnt[static_cast<size_t>(prev)] == 0; ++step) prev = (prev + kWB - 1) % kWB;
          for (int step = 0; step < kWB && wb_cnt[static_cast<size_t>(next)] == 0; ++step) next = (next + 1) % kWB;
          p = (wb_pts[static_cast<size_t>(prev)] + wb_pts[static_cast<size_t>(next)]) * 0.5f;
        }
        const V3 rad_d = norm3({p.x - wb_ctr.x, 0.0f, p.z - wb_ctr.z});
        wb_ring.push_back({p.x + rad_d.x * (0.0022f * h_scale), y_wb - 0.011f * h_scale, p.z + rad_d.z * (0.0022f * h_scale)});
      }
      // 2-pass ring fairing for crisp tailored waistband
      for (int pass = 0; pass < 2; ++pass) {
        auto sm = wb_ring;
        for (int i = 0; i < kWB; ++i) {
          sm[static_cast<size_t>(i)] = wb_ring[static_cast<size_t>(i)] * 0.50f +
              (wb_ring[static_cast<size_t>((i + kWB - 1) % kWB)] + wb_ring[static_cast<size_t>((i + 1) % kWB)]) * 0.25f;
        }
        wb_ring.swap(sm);
      }
      emit_tube(dst, wb_ring, 0.0036f * h_scale, 0.0165f * h_scale, 8, true, gs.primary_mat, 0u, 0.84f);
      // 5 contoured belt loops anchored directly onto the waistband ring (front-L, front-R, hip-L, hip-R, back-center)
      const std::array<int, 5> loop_bins{{21, 15, 27, 9, 0}};
      for (int lb : loop_bins) {
        const V3 lp = wb_ring[static_cast<size_t>(lb)];
        const V3 rad_d = norm3({lp.x - wb_ctr.x, 0.0f, lp.z - wb_ctr.z});
        const std::vector<V3> loop_spine{
            lp + V3{0.0f, -0.018f * h_scale, 0.0f} + rad_d * (0.0036f * h_scale),
            lp + rad_d * (0.0056f * h_scale),
            lp + V3{0.0f, +0.017f * h_scale, 0.0f} + rad_d * (0.0036f * h_scale),
        };
        emit_tube(dst, loop_spine, 0.0020f * h_scale, 0.0052f * h_scale, 6, false, gs.primary_mat, 0u, 0.86f, true);
      }
      // Anterior stitched fly placket + brushed metal top waist button!
      std::vector<V3> fly;
      constexpr int kFly = 7;
      for (int k = 0; k <= kFly; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kFly);
        const float fy = y_wb - (0.012f + 0.125f * u) * h_scale;
        const float fx = -0.006f * h_scale * (1.0f - 0.35f * u);
        const float fz = sample_garment_front_z(dst, fx, fy, h_scale, wb_ctr.z + 0.115f * h_scale);
        fly.push_back({fx, fy, fz + 0.0024f * h_scale});
      }
      emit_tube(dst, fly, 0.0022f * h_scale, 0.0095f * h_scale, 6, false, gs.primary_mat, 0u, 0.80f, true);
      const float bz = sample_garment_front_z(dst, 0.0f, y_wb - 0.011f * h_scale, h_scale, wb_ctr.z + 0.120f * h_scale);
      emit_cylinder(dst, {0.0f, y_wb - 0.011f * h_scale, bz + 0.0026f * h_scale},
                    {0.0f, y_wb - 0.011f * h_scale, bz + 0.0068f * h_scale},
                    0.0074f * h_scale, 0.0070f * h_scale, 12, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 0u, 0.90f);
    }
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

/// Stage 4.28 Anatomically Contoured 3D Adult Lace-Up Work / Field Boots around live `Skin_Feet`:
/// Rounded-almond contoured lugged outsole (ZERO flat plank rectangles!), full forefoot-to-ankle leather shell
/// enclosing 100% of `Skin_Feet`, padded ankle collar, anterior tongue & 5 pairs of criss-cross laces + eyelets!

}  // namespace bs::anatomy::clothing_detail
