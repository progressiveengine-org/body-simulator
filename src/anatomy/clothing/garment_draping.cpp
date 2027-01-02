// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Draped garment synthesis (SkinSubstrate extraction, 2D gravity curtain, Taubin relaxation,
 * Clothing 3.5 post-Taubin tension folds, tailored collars, patch pockets & HV sleeve stripes).
 */
#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/collar_soft_drape.h"
#include "core/parallel_for.h"

namespace bs::anatomy::clothing_detail {

namespace {
/// Deterministic parallel face-normal evaluation + ascending-order vertex accumulation (bit-exact 1T == 8T).
void accumulate_vertex_normals_parallel(
    const std::vector<V3>& pos, const std::vector<uint32_t>& tris, std::vector<V3>& n_acc) {
  const size_t nt = tris.size() / 3u;
  n_acc.assign(pos.size(), {0.0f, 0.0f, 0.0f});
  if (nt == 0u) return;
  std::vector<V3> tri_fn(nt);
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t a = tris[t * 3u], bi = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      tri_fn[t] = cross3(pos[bi] - pos[a], pos[c] - pos[a]);
    }
  }, 256u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = tris[t * 3u], bi = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    const V3 fn = tri_fn[t];
    n_acc[a] = n_acc[a] + fn; n_acc[bi] = n_acc[bi] + fn; n_acc[c] = n_acc[c] + fn;
  }
}
}  // namespace

NeckAnchor measure_neck_anchor(const SkinSubstrate& sub, float h_scale) {
  NeckAnchor na{0.0f, -0.010f * h_scale, 0.068f * h_scale, 0.066f * h_scale, 1.468f * h_scale};
  float z_sum = 0.0f;
  size_t cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale, axh = std::fabs(sub.pos[i].x) / h_scale;
    if (yh >= 1.460f && yh <= 1.525f && axh < 0.095f) { z_sum += sub.pos[i].z; ++cnt; }
  }
  if (cnt < 12u) return na;
  const float cz = z_sum / static_cast<float>(cnt);
  float max_rx = 0.0f, max_rz = 0.0f;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale, axh = std::fabs(sub.pos[i].x) / h_scale;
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

/// Samples actual anterior Z of a live built garment mesh around `(x, y)` for flush prop/trim mounting.
float sample_garment_front_z(const ProceduralBoneMesh& mesh, float x, float y, float h_scale, float fallback_z) {
  const size_t nv = mesh.positions.size() / 3u;
  float best_z = -1e9f;
  for (const auto& [rx0, ry0] : std::array<std::pair<float, float>, 2>{{{0.015f, 0.016f}, {0.032f, 0.028f}}}) {
    const float rx = rx0 * h_scale, ry = ry0 * h_scale;
    for (size_t i = 0; i < nv; ++i) {
      const float px = mesh.positions[i * 3u], py = mesh.positions[i * 3u + 1u], pz = mesh.positions[i * 3u + 2u];
      if (pz > 0.02f * h_scale && std::fabs(px - x) <= rx && std::fabs(py - y) <= ry) best_z = std::max(best_z, pz);
    }
    if (best_z > -1e8f) return best_z;
  }
  return fallback_z;
}

static float sample_garment_back_z(const ProceduralBoneMesh& mesh, float x, float y, float h_scale, float fb) {
  const size_t nv = mesh.positions.size() / 3u;
  float best = 1e9f;
  for (float r : {0.018f, 0.034f}) {
    const float rx = r * h_scale, ry = r * 0.90f * h_scale;
    for (size_t i = 0; i < nv; ++i) {
      const float px = mesh.positions[i * 3u], py = mesh.positions[i * 3u + 1u], pz = mesh.positions[i * 3u + 2u];
      if (pz < -0.02f * h_scale && std::fabs(px - x) <= rx && std::fabs(py - y) <= ry) best = std::min(best, pz);
    }
    if (best < 1e8f) return best;
  }
  return fb;
}

/// SOTA Tailored European Work-Coat Turned-Down Point Collar for Lukas Weber (`#01`).
void emit_lukas_tailored_collar(ProceduralBoneMesh& dst, const NeckAnchor& na, const GarmentSpec& gs, float h_scale) {
  constexpr int kU = 44, kV = 10;
  const float y_col_base = na.y_base - 0.008f * h_scale, stand_h = 0.0155f * h_scale;
  const float flap_drop = 0.043f * h_scale, flap_flare = 0.0195f * h_scale;
  const float rx_c = na.rx + 0.0128f * h_scale, rz_c = na.rz + 0.0138f * h_scale;
  const float a_min_base = 0.165f * kPi, a_max_base = 1.835f * kPi;
  std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1))), nrms(pts.size());
  for (int r = 0; r <= kV; ++r) {
    const float fv = static_cast<float>(r) / static_cast<float>(kV);
    const float t_flap = (fv > 0.50f) ? ((fv - 0.50f) / 0.50f) : 0.0f;
    const float tip_spread = 0.048f * kPi * t_flap;
    const float a_min = a_min_base + tip_spread, a_max = a_max_base - tip_spread;
    for (int c = 0; c <= kU; ++c) {
      const float ang = a_min + (static_cast<float>(c) / static_cast<float>(kU)) * (a_max - a_min);
      const float sa = std::sin(ang), ca = std::cos(ang), front_w = smoothstep01(-0.15f, 0.72f, ca);
      const float y_dip = -0.014f * h_scale * front_w, tip_len = 1.0f + 0.24f * front_w;
      float rad_add = 0.0020f * h_scale, dy = 0.0f, ny = 0.0f;
      if (fv <= 0.34f) {
        const float t = fv / 0.34f;
        rad_add += 0.0018f * h_scale * t; dy = t * stand_h; ny = 0.06f;
      } else if (fv <= 0.50f) {
        const float arc = ((fv - 0.34f) / 0.16f) * kPi;
        rad_add += (0.0018f + 0.0046f * (1.0f - std::cos(arc)) * 0.5f) * h_scale;
        dy = stand_h + 0.0024f * h_scale * std::sin(arc); ny = std::sin(arc) * 0.86f;
      } else {
        rad_add += 0.0064f * h_scale + t_flap * (flap_flare + 0.0032f * h_scale * front_w) * tip_len;
        dy = stand_h - t_flap * flap_drop * tip_len; ny = 0.26f - 0.12f * t_flap;
      }
      const float px = na.cx + sa * (rx_c + rad_add), py = y_col_base + y_dip + dy;
      float pz = na.cz + ca * (rz_c + rad_add);
      if (ca > 0.10f && fv > 0.58f) pz = std::max(pz, sample_garment_front_z(dst, px, py, h_scale, pz) + 0.0032f * h_scale);
      else if (ca < -0.15f && fv > 0.54f) {
        const float z_bk = sample_garment_back_z(dst, px, py, h_scale, pz);
        if (z_bk < 1e8f) pz = std::clamp(pz, z_bk - 0.0085f * h_scale, z_bk - 0.0024f * h_scale);
      }
      const size_t k = static_cast<size_t>(r * (kU + 1) + c);
      pts[k] = {px, py, pz}; nrms[k] = norm3({sa, ny, ca});
    }
  }
  emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0025f * h_scale, gs.primary_mat, 3u, 0.90f, 0.40f, false);
}

/// SOTA Flat Tailored Double-Faced Coat Placket + Sculpted Horn Buttons & Recessed Welts (`#01 Lukas`).
void emit_lukas_tailored_placket(ProceduralBoneMesh& dst, const GarmentSpec& gs, float h_scale) {
  constexpr int kRows = 18, kCols = 2;
  const float y_lo = std::max(gs.y_bottom_h + 0.014f, 0.78f), y_hi = 1.445f;
  std::vector<V3> pts(static_cast<size_t>((kCols + 1) * (kRows + 1))), nrms(pts.size());
  for (float sx : {-1.0f, 1.0f}) {
    for (int r = 0; r <= kRows; ++r) {
      const float yh = y_lo + (y_hi - y_lo) * (static_cast<float>(r) / static_cast<float>(kRows));
      const float gap_h = gs.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, yh));
      const float xa = sx * (gap_h - 0.003f) * h_scale, xb = sx * (gap_h + 0.024f) * h_scale;
      const float x0 = std::min(xa, xb), x1 = std::max(xa, xb), xm = 0.5f * (x0 + x1);
      const float zm = sample_garment_front_z(dst, xm, yh * h_scale, h_scale, 0.130f * h_scale);
      for (int c = 0; c <= kCols; ++c) {
        const float px = x0 + (x1 - x0) * (static_cast<float>(c) / static_cast<float>(kCols));
        const float zs = std::clamp(sample_garment_front_z(dst, px, yh * h_scale, h_scale, zm), zm - 0.005f * h_scale, zm + 0.005f * h_scale);
        const size_t k = static_cast<size_t>(r * (kCols + 1) + c);
        pts[k] = {px, yh * h_scale, zs + 0.0018f * h_scale}; nrms[k] = norm3({sx * 0.24f, 0.02f, 0.97f});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kCols, kRows, 0.0015f * h_scale, gs.primary_mat, 2u, 0.90f, 0.46f, false);
  }
  if (gs.emit_lapel_buttons) {
    for (int bi = 0; bi < 4; ++bi) {
      const float byh = 1.29f - static_cast<float>(bi) * 0.088f;
      if (byh < gs.y_bottom_h + 0.055f) break;
      const float gap_h = gs.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, byh));
      const float bx = -(gap_h + 0.013f) * h_scale, by = byh * h_scale;
      const float bz = sample_garment_front_z(dst, bx, by, h_scale, 0.135f * h_scale) + 0.0046f * h_scale;
      emit_cylinder(dst, {bx, by, bz}, {bx, by, bz + 0.0044f * h_scale}, 0.0092f * h_scale, 0.0085f * h_scale, 16, true, gs.button_mat, 2u, gs.button_ao_01);
      emit_cylinder(dst, {bx, by, bz + 0.0038f * h_scale}, {bx, by, bz + 0.0054f * h_scale}, 0.0066f * h_scale, 0.0058f * h_scale, 12, true, gs.button_mat, 2u, gs.button_ao_01 * 0.88f);
      for (float dx_t : {-0.0018f, 0.0018f}) for (float dy_t : {-0.0018f, 0.0018f}) {
        const V3 tp{bx + dx_t * h_scale, by + dy_t * h_scale, bz + 0.0054f * h_scale};
        emit_cylinder(dst, tp, tp + V3{0.0f, 0.0f, 0.0008f * h_scale}, 0.0009f * h_scale, 0.0009f * h_scale, 6, true, gs.primary_mat, 2u, 0.24f);
      }
      const float hx = +(gap_h + 0.013f) * h_scale;
      const float hz = sample_garment_front_z(dst, hx, by, h_scale, 0.135f * h_scale) + 0.0042f * h_scale;
      emit_box(dst, {hx, by, hz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0085f * h_scale, 0.0015f * h_scale, 0.0011f * h_scale}, gs.primary_mat, 2u, 0.32f);
    }
  }
}

SkinSubstrate merge_skin_substrate(const ProceduralSkeleton& skel) {
  SkinSubstrate sub{};
  std::unordered_map<uint64_t, uint32_t> welded_idx;
  welded_idx.reserve(16000u);
  // Prevent medial legs below perineum AND medial arms below axilla from welding to each other or to torso flanks!
  float h_ymin = 1e9f, h_ymax = -1e9f;
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs") continue;
    for (size_t i = 1u; i < p.positions.size(); i += 3u) {
      h_ymin = std::min(h_ymin, p.positions[i]);
      h_ymax = std::max(h_ymax, p.positions[i]);
    }
  }
  const float h_est_w = (h_ymax > h_ymin + 0.5f) ? ((h_ymax - h_ymin) / 0.88f) : 1.72f;
  auto quant_weld = [&](const V3& p, uint8_t jid) -> uint64_t {
    const uint64_t ix = static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.x * 600.0f)) + 100000);
    const uint64_t iy = static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.y * 600.0f)) + 100000);
    const uint64_t iz = static_cast<uint64_t>(static_cast<int64_t>(std::llround(p.z * 600.0f)) + 100000);
    uint64_t side_salt = 0u;
    if (p.y < 0.855f * h_est_w) {
      if (jid == 14u || jid == 16u || jid == 18u) side_salt = 1u;
      else if (jid == 15u || jid == 17u || jid == 19u) side_salt = 2u;
      else side_salt = (p.x >= 0.0f) ? 1u : 2u;
    } else if (p.y < 1.30f * h_est_w) {
      if (jid == 8u || jid == 10u || jid == 12u) side_salt = 3u;
      else if (jid == 9u || jid == 11u || jid == 13u) side_salt = 4u;
    }
    return ((side_salt & 0x7ULL) << 60u) | ((ix & 0xFFFFFULL) << 40u) | ((iy & 0xFFFFFULL) << 20u) | (iz & 0xFFFFFULL);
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
      const uint64_t key = quant_weld(p, jid_i);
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
    for (auto& nb : s_adj) { std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end()); }
    float ymin_s = 1e9f, ymax_s = -1e9f;
    for (const auto& p : sub.pos) { ymin_s = std::min(ymin_s, p.y); ymax_s = std::max(ymax_s, p.y); }
    const float h_est = std::max(0.8f, (ymax_s - ymin_s) / 0.88f);
    std::vector<V3> nxt(snv);
    for (int it = 0; it < 18; ++it) {
      const float lam = (it < 12) ? 0.44f : (((it & 1) == 0) ? 0.44f : -0.43f);
      nxt = sub.pos;
      bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (sub.is_torso[i] == 0u || s_adj[i].empty()) continue;
          const float yh = sub.pos[i].y / h_est;
          if (yh < 0.88f || yh > 1.42f || sub.pos[i].z < 0.01f) continue;
          if (it < 12 && (yh < 1.10f || yh > 1.38f || std::fabs(sub.pos[i].x) > 0.170f * h_est)) continue;
          V3 avg{};
          for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
          nxt[i] = sub.pos[i] + (avg * (1.0f / static_cast<float>(s_adj[i].size())) - sub.pos[i]) * lam;
        }
      }, 256u);
      sub.pos.swap(nxt);
    }
    sanitize_skin_substrate_parallel(sub, s_adj, h_est);
  }
  return sub;
}

void append_draped_garment(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv == 0u || sub.tris.empty()) return;

  auto is_arm_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 8u && j <= 13u) return true;
    if (j >= 14u && j <= 19u) return false;
    return (sub.is_torso[si] == 0u && (sub.pos[si].y / h_scale) > 0.94f && std::fabs(sub.pos[si].x) / h_scale > 0.145f);
  };
  auto is_leg_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    return (j >= 14u && j <= 19u) || (sub.is_torso[si] == 0u && (sub.pos[si].y / h_scale) <= 0.88f);
  };

  // Stage 4.17 2D (X, Y) Anterior & Posterior Gravity-Curtain Envelope!
  constexpr int kXB = 24, kYB = 44;
  constexpr float kXSpan = 0.24f, kYMin = 0.62f, kYMax = 1.48f;
  std::array<float, kXB * kYB> ant_z{}, post_z{};
  ant_z.fill(-1e5f); post_z.fill(1e5f);
  auto x_to_bin = [&](float x) -> int { return std::clamp(static_cast<int>(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB)), 0, kXB - 1); };
  auto y_to_bin = [&](float y) -> int { return std::clamp(static_cast<int>(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB)), 0, kYB - 1); };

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
  auto fill_sparse_grid = [&](std::array<float, kXB * kYB>& grid, bool is_ant) {
    auto nx_g = grid;
    auto ok = [&](float v) { return is_ant ? (v > -1e4f) : (v < 1e4f); };
    for (int iy = 0; iy < kYB; ++iy) {
      for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (ok(grid[idx])) continue;
        float s = 0.0f; int c = 0;
        if (iy > 0 && ok(grid[idx - kXB])) { s += grid[idx - kXB]; ++c; }
        if (iy + 1 < kYB && ok(grid[idx + kXB])) { s += grid[idx + kXB]; ++c; }
        if (ix > 0 && ok(grid[idx - 1u])) { s += grid[idx - 1u]; ++c; }
        if (ix + 1 < kXB && ok(grid[idx + 1u])) { s += grid[idx + 1u]; ++c; }
        if (c > 0) nx_g[idx] = s / static_cast<float>(c);
      }
    }
    grid = nx_g;
  };
  for (int pass = 0; pass < 3; ++pass) { fill_sparse_grid(ant_z, true); fill_sparse_grid(post_z, false); }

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

  // Shared open-front placket gap & Hannah surgical scrubs/vest classifiers
  const bool is_hannah_vest = (!gs.is_lower_garment && gs.open_front && gs.straight_placket &&
                               gs.sleeve_min_y_h >= 1.9f && gs.collar_style == CollarStyle::None);
  const bool is_hannah_scrub = (!gs.is_lower_garment && !gs.open_front && gs.v_neck && gs.emit_vneck_trim);
  auto eval_open_gap_h = [&](float yh) -> float {
    if (is_hannah_vest) {
      return gs.front_gap_m * (0.94f + 0.10f * smoothstep01(1.36f, 0.96f, yh)) +
             0.015f * smoothstep01(1.26f, 1.448f, yh);
    }
    const float vest_v = (gs.sleeve_min_y_h >= 1.9f && gs.straight_placket)
                             ? (0.008f * smoothstep01(1.30f, 1.46f, yh)) : 0.0f;
    return (gs.straight_placket
                ? (gs.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, yh)))
                : (gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh)))) + vest_v;
  };
  auto eval_vneck_half_w = [&](float yh) -> float {
    const float v_apex_y = 1.468f - gs.v_neck_depth_m;
    const float v_flare = is_hannah_scrub ? (0.018f * smoothstep01(1.392f, 1.448f, yh)) : 0.0f;
    return 0.004f + std::max(0.0f, yh - v_apex_y) * 0.42f + v_flare;
  };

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
    // Phase H19/H37 Sleek Fitted Armhole Scye & Full 10 cm Vest Shoulder (`v194` fix: eliminates jutting lower armhole wings!)
    // Also keeps Hannah's inner olive thermal collar bib (`RibbedCrewNeck`, `y_bottom >= 1.28`) strictly within the
    // anterior clavicle/V-neck zone (`axh <= 0.105`) so zero olive slivers ever peek out at the scrub armpits!
    if (gs.sleeve_min_y_h >= 1.9f && !gs.racerback_tank && !gs.halter_crop && !gs.apron_bib_cut && yh > 1.135f) {
      const bool is_inner_collar_bib = (!gs.open_front && gs.y_bottom_h >= 1.28f && gs.offset_m <= 0.005f);
      const float scye_in = smoothstep01(1.135f, 1.245f, yh);
      const float vest_scye_x = 0.215f - 0.068f * scye_in + 0.011f * smoothstep01(1.32f, 1.43f, yh);
      const float max_vest_x = is_inner_collar_bib ? 0.086f : vest_scye_x;
      if (axh > max_vest_x) return false;
      if (is_inner_collar_bib && zh < 0.0f) return false;
    }
    if (is_leg && gs.y_bottom_h > 0.82f) return false;
    const float y_bot_eff = gs.ribbed_waist_hem ? (gs.y_bottom_h + 0.017f) : gs.y_bottom_h;
    if (yh < y_bot_eff || yh > gs.y_top_h) return false;

    // Anatomical collarbone neckline cutout around live neck anchor `na`:
    const float neck_pad = is_hannah_vest ? 0.009f : 0.0f;
    const float neck_rx = std::max(0.058f, na.rx / h_scale + 0.005f + neck_pad);
    const float neck_rz = std::max(0.058f, na.rz / h_scale + 0.007f + neck_pad);
    const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
    const float front_w = smoothstep01(-0.015f, 0.030f, zh - na.cz / h_scale);
    const float v_drop = is_hannah_scrub ? 0.032f : (is_hannah_vest ? 0.022f : (gs.v_neck ? 0.026f : 0.024f));
    const float rim_base = is_hannah_vest ? 1.454f : (is_hannah_scrub ? 1.452f : 1.468f);
    const float r_lim = is_hannah_vest ? 1.28f : 1.24f;
    const float neck_rim_y = rim_base - front_w * v_drop * (1.0f - smoothstep01(0.45f, r_lim - 0.06f, r_nk))
                           + (is_hannah_vest ? 0.024f : 0.032f) * smoothstep01(r_lim - 0.32f, r_lim, r_nk);
    if (!gs.halter_crop && yh > neck_rim_y && r_nk < r_lim) return false;
    if (gs.v_neck && zh > na.cz / h_scale + 0.012f) {
      const float v_apex_y = 1.468f - gs.v_neck_depth_m;
      if (yh > v_apex_y && axh < eval_vneck_half_w(yh)) return false;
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
      // Phase K12 Full-Bust Sculpted Ribbed Tie-Front Halter Top (`portrait 2K` & Main Concept 1:1!):
      //   1. Full contoured side-bust coverage under armpits smoothly tapering up into collarbone straps (`yh = 1.398`)!
      //   2. Smooth deep rounded U-scoop neckline (`yh = 1.250..1.398`) & petite oval center keyhole below bow!
      if (yh > 1.18f) {
        const float u_arm = smoothstep01(1.22f, 1.402f, yh);
        const float max_arm_x = 0.156f - 0.084f * std::pow(u_arm, 1.18f);
        if (axh > max_arm_x) return false;
      }
      if (yh > 1.398f) return false;  // Seamless hand-off into smooth 3D ribbed halter straps over collarbones & nape!
      if (yh > 1.262f) {
        if (zh < 0.012f) return false;
        const float u_sc = smoothstep01(1.262f, 1.398f, yh);
        const float scoop_in = 0.044f * std::pow(u_sc, 0.72f);  // Smooth sculpted U-scoop hugging center tie-front bridge!
        if (axh < scoop_in) return false;
      }
      if (zh > 0.015f && yh > 1.210f && yh < 1.252f) {
        const float kh_w = 0.0095f * std::sin((yh - 1.210f) / 0.042f * kPi);
        if (axh < kh_w) return false;
      }
    }

    if (gs.open_front) {
      const float z_cut = is_hannah_vest ? (na.cz / h_scale + 0.004f) : 0.018f;
      if (zh > z_cut) {
        const float z_blend = is_hannah_vest ? smoothstep01(z_cut, z_cut + 0.018f, zh) : 1.0f;
        const float gap_h = eval_open_gap_h(yh) * (is_hannah_vest ? (0.94f + 0.06f * z_blend) : 1.0f);
        if (axh < gap_h) return false;
      }
    }
    return true;
  };

  std::vector<uint8_t> v_keep(snv, 0u);
  bs::parallel_for_range(0u, snv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) v_keep[i] = keep_vertex(i) ? 1u : 0u;
  }, 256u);

  std::vector<int32_t> remap(snv, -1);
  std::vector<uint32_t> src_ids;
  std::vector<uint32_t> local_tris;
  auto is_left_leg_j = [](uint8_t j) -> bool { return j == 14u || j == 16u || j == 18u; };
  auto is_right_leg_j = [](uint8_t j) -> bool { return j == 15u || j == 17u || j == 19u; };
  for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!v_keep[a] || !v_keep[b] || !v_keep[c]) continue;
    // Split medial legs below crotch fork AND split long sleeves from torso flanks below axilla (`yh < 1.285`)!
    if (gs.is_lower_garment) {
      const float y_fork = gs.frayed_denim_hem ? 0.786f : 0.768f;
      const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
      if (y_avg < y_fork) {
        const bool any_l = is_left_leg_j(sub.jid_a[a]) || is_left_leg_j(sub.jid_a[b]) || is_left_leg_j(sub.jid_a[c]);
        const bool any_r = is_right_leg_j(sub.jid_a[a]) || is_right_leg_j(sub.jid_a[b]) || is_right_leg_j(sub.jid_a[c]);
        if (any_l && any_r) continue;
      }
    } else if (!gs.arm_only_sleeves && gs.sleeve_min_y_h < 1.9f) {
      const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
      if (y_avg < 1.285f) {
        const bool any_arm = is_arm_vert(a) || is_arm_vert(b) || is_arm_vert(c);
        const bool any_tor = !is_arm_vert(a) || !is_arm_vert(b) || !is_arm_vert(c);
        if (any_arm && any_tor) continue;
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
  size_t lnv = src_ids.size();
  if (lnv < 24u || local_tris.empty()) return;

  // Initial draped displacement over live skin with 2D gravity curtain + sleeve ease (deterministic parallel)!
  std::vector<V3> base_p(lnv), base_n(lnv), cur_p(lnv);
  std::vector<float> crease_ao(lnv, 0.0f);
  std::vector<uint8_t> loc_jid_a(lnv), loc_jid_b(lnv);
  std::vector<float> loc_jw_a(lnv);
  bs::parallel_for_range(0u, lnv, [&](size_t b_li, size_t e_li) {
   for (size_t li = b_li; li < e_li; ++li) {
    const uint32_t si = src_ids[li];
    loc_jid_a[li] = sub.jid_a[si];
    loc_jid_b[li] = sub.jid_b[si];
    loc_jw_a[li] = sub.jw_a[si];
    // Sleeveless vests & torso flanks below the axilla must NEVER inherit arm/forearm secondary skinning
    // weights (`8u..13u`), preventing vest hip panels from ballooning outward when arms flex across the chest!
    if (!gs.is_lower_garment && !gs.arm_only_sleeves && !is_arm_vert(si)) {
      const bool is_sleeveless = (gs.sleeve_min_y_h >= 1.9f);
      if ((is_sleeveless || (sub.pos[si].y / h_scale) < 1.24f) &&
          loc_jid_b[li] >= 8u && loc_jid_b[li] <= 13u) {
        loc_jid_b[li] = loc_jid_a[li];
        loc_jw_a[li] = 1.0f;
      }
    }
    // Phase K25 Pure Thigh-Leg Skinning on Cutoff Denim Shorts Hem (`yh < 0.776f`): prevents stray pelvis (`0u`)
    // weights on medial hem triangles from dragging a jagged notch when Kira lifts her right foot onto the skateboard!
    if (gs.is_lower_garment && gs.frayed_denim_hem && (sub.pos[si].y / h_scale) < 0.776f) {
      const uint8_t leg_j = (sub.pos[si].x >= 0.0f) ? 14u : 15u;
      if (loc_jid_a[li] == 0u || loc_jid_b[li] == 0u) {
        loc_jid_a[li] = leg_j;
        loc_jid_b[li] = leg_j;
        loc_jw_a[li] = 1.0f;
      }
    }
    const V3 p0 = sub.pos[si];
    const V3 n0 = sub.nrm[si];
    base_p[li] = p0;
    base_n[li] = n0;

    const float yh = p0.y / h_scale;
    const float axh = std::fabs(p0.x) / h_scale;
    const float zh = p0.z / h_scale;
    const bool is_arm = is_arm_vert(si);

    // Prevent inframammary, gluteal-cleft & pubic-fork concave skin normals from shooting opposing walls through each other!
    V3 push_n = n0;
    if (!gs.is_lower_garment && !is_arm && yh > 1.06f && yh < 1.32f && zh > 0.02f && n0.y < -0.15f) {
      const float inf_w = smoothstep01(-0.15f, -0.60f, n0.y);
      push_n = norm3({n0.x, n0.y * (1.0f - 0.92f * inf_w), std::max(n0.z, 0.45f * inf_w)});
      base_n[li] = push_n;
    } else if (gs.is_lower_garment && !gs.bikini_bottom && axh < 0.056f && yh > 0.74f && yh < 0.98f) {
      const float cleft_w = (1.0f - smoothstep01(0.012f, 0.056f, axh));
      if (zh < -0.015f) {
        push_n = norm3({n0.x * (1.0f - 0.92f * cleft_w), n0.y * (1.0f - 0.45f * cleft_w), std::min(n0.z, -0.82f * cleft_w)});
        base_n[li] = push_n;
      } else if (zh > -0.015f && yh < 0.88f) {
        push_n = norm3({n0.x * (1.0f - 0.88f * cleft_w), n0.y, std::max(n0.z, 0.68f * cleft_w)});
        base_n[li] = push_n;
      }
    }

    const bool is_outer_coat = (gs.open_front || gs.offset_m >= 0.014f);
    const bool is_inner_bib_off = (!gs.is_lower_garment && !gs.open_front && gs.sleeve_min_y_h >= 1.9f &&
                                   gs.y_bottom_h >= 1.28f && gs.offset_m <= 0.005f);
    float off = (is_inner_bib_off ? 0.0020f : gs.offset_m) * h_scale;
    if (!gs.is_lower_garment && !is_arm) {
      // Layer-aware tailored shoulder slope: inner shirts trim gently (-30%), while outer coats/jackets/vests
      // preserve full shoulder loft (-12%) so inner garments NEVER burst through coat shoulders!
      const float sh_cap = smoothstep01(1.28f, 1.44f, yh) * smoothstep01(0.18f, 0.82f, n0.y);
      const float trim_k = is_outer_coat ? 0.12f : 0.30f;
      off *= (1.0f - trim_k * sh_cap);
      const float waist_w = std::exp(-std::pow((yh - 1.03f) / 0.11f, 2.0f));
      const float hem_w = 1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.18f, yh);
      // Trim lateral flank flare below axilla (`|n0.x| > 0.45`) so sleeves separate cleanly from coat/parka sides!
      const float lat_flank = (yh < 1.29f) ? smoothstep01(0.45f, 0.85f, std::fabs(n0.x)) : 0.0f;
      off *= (1.0f - (is_outer_coat ? 0.24f : 0.12f) * lat_flank);
      off += (gs.waist_flare_m * waist_w + gs.hem_flare_m * hem_w) * (1.0f - 0.65f * lat_flank) * h_scale;
    } else if (is_arm) {
      const bool is_short_open_sleeve = (!gs.arm_only_sleeves && gs.sleeve_min_y_h > 1.15f);
      const float cuff_taper = smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.10f, yh);
      const float cap_w = smoothstep01(1.25f, 1.42f, yh);
      const float cap_taper = 1.0f - (is_outer_coat ? 0.48f : (is_short_open_sleeve ? 0.88f : 0.78f)) * cap_w;
      const float arm_trim_k = is_outer_coat ? 0.18f : (is_short_open_sleeve ? 0.68f : 0.46f);
      off *= (1.0f - arm_trim_k * cap_w);
      if (is_short_open_sleeve) {
        const float open_bell = 1.0f - smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.135f, yh);
        off += (gs.sleeve_ease_m * (0.50f + 0.36f * open_bell) + 0.0030f * open_bell) * cap_taper * h_scale;
      } else if (gs.arm_only_sleeves) {
        const float top_tuck = smoothstep01(gs.y_top_h - 0.065f, gs.y_top_h, yh);
        off = (off + gs.sleeve_ease_m * (0.42f + 0.58f * cuff_taper) * cap_taper * h_scale) * (1.0f - 0.34f * top_tuck);
      } else {
        off += gs.sleeve_ease_m * (0.42f + 0.58f * cuff_taper) * cap_taper * h_scale;
        // Trim medial inner-sleeve thickness below axilla so hanging arms NEVER collide into coat flanks!
        const float med_in = (yh < 1.29f) ? smoothstep01(0.25f, 0.78f, -(p0.x >= 0.0f ? 1.0f : -1.0f) * n0.x) : 0.0f;
        off *= (1.0f - 0.48f * med_in);
      }
    } else if (gs.is_lower_garment) {
      if (gs.fitted_leggings || gs.bikini_bottom) {
        // Second-skin athletic compression fit (snug calves/knees/hips with zero baggy cargo flare!)
        off = std::max(0.0046f, gs.offset_m) * h_scale;
      } else if (gs.frayed_denim_hem) {
        // Phase K17 Fitted High-Waisted Denim Cutoff Shorts: sleek contoured thigh cuffs without baggy cargo flare!
        const float is_medial_leg = smoothstep01(0.66f, 0.74f, yh) * (1.0f - smoothstep01(0.80f, 0.86f, yh)) *
                                    clamp01(-(p0.x >= 0.0f ? 1.0f : -1.0f) * n0.x);
        off += (0.0024f + 0.0022f * is_medial_leg) * h_scale;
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
    if (!gs.is_lower_garment && !is_arm && !is_inner_bib_off && gs.chest_bridge_01 > 0.05f &&
        yh >= std::max(kYMin, gs.y_bottom_h) && yh <= 1.40f && axh < 0.185f) {
      const int ix = x_to_bin(p0.x);
      const int iy = y_to_bin(p0.y);
      const size_t idx = static_cast<size_t>(iy * kXB + ix);
      const float lat_w = 1.0f - smoothstep01(0.115f, 0.185f, axh);
      const float ant_cw = smoothstep01(0.010f, 0.052f, zh);
      const float post_cw = smoothstep01(-0.010f, -0.052f, zh);
      if (ant_cw > 1e-4f && curtain_ant[idx] > 0.02f * h_scale) {
        const float z_target = curtain_ant[idx] + off;
        if (z_target > q.z) q.z += (z_target - q.z) * std::max(0.86f, gs.chest_bridge_01) * lat_w * ant_cw;
      } else if (post_cw > 1e-4f && curtain_post[idx] < -0.02f * h_scale && yh > 0.90f) {
        const float z_target = curtain_post[idx] - off;
        if (z_target < q.z) q.z += (z_target - q.z) * (0.72f * gs.chest_bridge_01) * lat_w * post_cw;
      }
    }

    // Smooth 2D anterior & posterior pelvic/inguinal bridge strictly above anatomical crotch:
    // Eliminates vacuum-molded groin imprints & posterior intergluteal cleft crossovers while preserving thigh legs!
    const float y_pelv_lo = gs.frayed_denim_hem ? 0.780f : 0.764f;
    if (gs.is_lower_garment && !gs.bikini_bottom && yh > y_pelv_lo && yh < 1.02f && axh < 0.165f) {
      const int iy = y_to_bin(p0.y);
      float row_ant_max = -1e5f, row_post_min = 1e5f;
      const float x_scan = gs.fitted_leggings ? 0.068f : 0.135f;
      for (int jx = 0; jx < kXB; ++jx) {
        const float x_b = -kXSpan + (static_cast<float>(jx) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
        if (std::fabs(x_b) < x_scan) {
          const size_t ridx = static_cast<size_t>(iy * kXB + jx);
          if (ant_z[ridx] > -1e4f) row_ant_max = std::max(row_ant_max, ant_z[ridx]);
          if (post_z[ridx] < 1e4f) row_post_min = std::min(row_post_min, post_z[ridx]);
        }
      }
      const float post_fw = smoothstep01(-0.012f, -0.052f, zh);
      if (gs.fitted_leggings) {
        // Tensioned compression Lycra spans smoothly over narrow posterior gluteal cleft (zero opposing-cheek crossover)
        const float cl_w = (1.0f - smoothstep01(0.018f, 0.058f, axh)) *
                           smoothstep01(0.766f, 0.805f, yh) * (1.0f - smoothstep01(0.93f, 0.99f, yh));
        if (post_fw > 1e-4f && row_post_min < -0.015f * h_scale) {
          const float z_flat = row_post_min - off * 0.72f;
          if (z_flat < q.z) q.z += (z_flat - q.z) * (0.62f * cl_w * post_fw);
        }
      } else {
        const float pelv_x = 1.0f - smoothstep01(0.080f, 0.155f, axh);
        const float pelv_y = smoothstep01(y_pelv_lo + 0.002f, y_pelv_lo + 0.036f, yh) * (1.0f - smoothstep01(0.95f, 1.02f, yh));
        const float pelv_w = pelv_x * pelv_y;
        const float ant_fw = smoothstep01(0.012f, 0.052f, zh);
        if (ant_fw > 1e-4f && row_ant_max > 0.015f * h_scale) {
          const float z_flat = row_ant_max + off * 0.92f;
          if (z_flat > q.z) q.z += (z_flat - q.z) * (0.90f * pelv_w * ant_fw);
        } else if (post_fw > 1e-4f && row_post_min < -0.015f * h_scale) {
          const float z_flat = row_post_min - off * 0.84f;
          if (z_flat < q.z) q.z += (z_flat - q.z) * (0.82f * pelv_w * post_fw);
        }
        const float g_w = (1.0f - smoothstep01(0.018f, 0.088f, axh)) *
                          smoothstep01(y_pelv_lo + 0.004f, y_pelv_lo + 0.044f, yh) * (1.0f - smoothstep01(0.89f, 0.95f, yh));
        if (!gs.frayed_denim_hem) q.y += 0.0012f * g_w * h_scale;
        q.z += (0.0038f * ant_fw - 0.0038f * post_fw) * g_w * h_scale;
      }
    }

    // Base draped shell stored before Taubin relaxation; Stage 4.35 crisp tension folds are sculpted AFTER
    // Taubin smoothing so elbow, axilla, waist-cinch & knee creases stay razor-sharp instead of smoothed flat!
    if (gs.halter_crop && !is_arm && yh < gs.y_bottom_h + 0.036f) {
      // Phase K2 Delicate Scalloped "Lettuce-Edge" Hem Ripple on Kira's white ribbed tie-front halter crop top!
      const float hem_t = 1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.032f, yh);
      const float ang_h = std::atan2(p0.x, std::max(0.03f, p0.z + 0.04f));
      const float wave_h = std::sin(ang_h * 18.0f + 0.5f);
      q.y += 0.0024f * wave_h * hem_t * h_scale;
      q.z += 0.0018f * (0.5f + 0.5f * std::cos(ang_h * 18.0f)) * hem_t * h_scale;
    }
    cur_p[li] = q;
   }
  }, 256u);

  // Adjacency + open boundary detection (reused cleanly before & after 4x subdivision)
  std::vector<std::vector<uint32_t>> adj, b_adj;
  std::vector<uint8_t> is_open_edge;
  auto rebuild_topology = [&](bool mark_open) {
    adj.assign(lnv, {}); b_adj.assign(lnv, {});
    if (mark_open) is_open_edge.assign(lnv, 0u);
    std::vector<uint64_t> ek;
    ek.reserve(local_tris.size());
    for (size_t t = 0u; t + 2u < local_tris.size(); t += 3u) {
      const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
      adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
      auto pe = [&](uint32_t u, uint32_t v) { ek.push_back((static_cast<uint64_t>(std::min(u, v)) << 32u) | static_cast<uint64_t>(std::max(u, v))); };
      pe(a, b); pe(b, c); pe(c, a);
    }
    for (auto& nb : adj) { std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end()); }
    std::sort(ek.begin(), ek.end());
    for (size_t e = 0u; e < ek.size();) {
      size_t e2 = e + 1u;
      while (e2 < ek.size() && ek[e2] == ek[e]) ++e2;
      if (e2 - e == 1u) {
        const uint32_t u = static_cast<uint32_t>(ek[e] >> 32u), v = static_cast<uint32_t>(ek[e] & 0xFFFFFFFFu);
        if (mark_open) { is_open_edge[u] = 1u; is_open_edge[v] = 1u; }
        b_adj[u].push_back(v); b_adj[v].push_back(u);
      }
      e = e2;
    }
  };
  rebuild_topology(true);

  // Orientation-aware open-front corner snap: prevents collapsing multiple hem & placket vertices onto one corner point!
  const bool is_lukas_coat_placket = (!gs.is_lower_garment && gs.open_front && gs.straight_placket && gs.sleeve_min_y_h < 1.9f);
  auto snap_open_front_edge = [&](V3& p, size_t li, float tol_y, float tol_x) -> bool {
    const float yh = p.y / h_scale, axh = std::fabs(p.x) / h_scale, sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    const float y_bot_eff = gs.ribbed_waist_hem ? (gs.y_bottom_h + 0.017f) : gs.y_bottom_h;
    const float oz_min = is_hannah_vest ? (na.cz + 0.004f * h_scale) : (0.012f * h_scale);
    const bool near_bot = (std::fabs(yh - y_bot_eff) < tol_y);
    const float gap_h = eval_open_gap_h(yh);
    const bool near_plk = (gs.open_front && p.z > oz_min && yh < (is_hannah_vest ? 1.462f : 1.44f) &&
                           yh >= gs.y_bottom_h - tol_y && std::fabs(axh - gap_h) < tol_x);
    if (near_bot && near_plk) {
      bool pick_h = (std::fabs(yh - y_bot_eff) <= std::fabs(axh - gap_h));
      if (b_adj[li].size() == 2u) {
        const V3 bt = base_p[b_adj[li][1]] - base_p[b_adj[li][0]];
        const float bh = std::hypot(bt.x, bt.z), bv = std::fabs(bt.y);
        if (bh > bv * 1.15f) pick_h = true;
        else if (bv > bh * 1.15f) pick_h = false;
      }
      if (pick_h) { p.y = y_bot_eff * h_scale; if (axh < gap_h) p.x = sx * gap_h * h_scale; }
      else { p.x = sx * gap_h * h_scale; if (yh < y_bot_eff) p.y = y_bot_eff * h_scale; }
      return true;
    }
    if (near_bot) { p.y = y_bot_eff * h_scale; return true; }
    if (near_plk) { p.x = sx * gap_h * h_scale; return true; }
    return false;
  };
  // Analytical Boundary Edge Snapping & Tangential Chain Straightening (deterministic parallel)
  const float min_clr = std::max(0.0044f, gs.offset_m * 0.80f) * h_scale;
  bs::parallel_for_range(0u, lnv, [&](size_t b_li, size_t e_li) {
   for (size_t li = b_li; li < e_li; ++li) {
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
      const float y_bot_eff = gs.ribbed_waist_hem ? (gs.y_bottom_h + 0.017f) : gs.y_bottom_h;
      const bool on_bot_hem = (!is_arm && std::fabs(yh - y_bot_eff) < 0.022f);
      if (is_arm && std::fabs(yh - gs.sleeve_min_y_h) < 0.022f) {
        p.y = gs.sleeve_min_y_h * h_scale;
      } else {
        const bool snapped_open = (!is_arm) && snap_open_front_edge(p, li, 0.022f, 0.026f);
        if (!snapped_open && !on_bot_hem && !is_arm && gs.sleeve_min_y_h >= 1.9f && !gs.racerback_tank && !gs.halter_crop &&
            !gs.apron_bib_cut && yh > 1.135f && axh > 0.115f) {
          const float scye_in = smoothstep01(1.135f, 1.245f, yh);
          const float max_vest_x = 0.215f - 0.068f * scye_in + 0.011f * smoothstep01(1.32f, 1.43f, yh);
          if (std::fabs(axh - max_vest_x) < 0.024f) p.x = sx * max_vest_x * h_scale;
        } else if (!snapped_open && !on_bot_hem && !is_arm && gs.v_neck && zh > na.cz / h_scale + 0.010f && yh > (1.468f - gs.v_neck_depth_m) - 0.015f && yh < 1.478f && axh < 0.140f) {
          const float v_half_w = eval_vneck_half_w(yh);
          if (std::fabs(axh - v_half_w) < 0.028f) p.x = sx * v_half_w * h_scale;
        }
        // Smooth collarbone neckline snap on ALL upper tops & sleeveless vests (kills jagged staircase collar teeth!)
        if (!on_bot_hem && !is_arm && yh > 1.35f && axh < 0.155f) {
          const float neck_pad = is_hannah_vest ? 0.009f : 0.0f;
          const float neck_rx = std::max(0.058f, na.rx / h_scale + 0.005f + neck_pad);
          const float neck_rz = std::max(0.058f, na.rz / h_scale + 0.007f + neck_pad);
          const float r_nk = std::hypot((p.x - na.cx) / (neck_rx * h_scale), (p.z - na.cz) / (neck_rz * h_scale));
          const float front_w = smoothstep01(-0.015f, 0.030f, zh - na.cz / h_scale);
          const float v_drop = is_hannah_scrub ? 0.032f : (is_hannah_vest ? 0.022f : (gs.v_neck ? 0.026f : 0.024f));
          const float rim_base = is_hannah_vest ? 1.454f : (is_hannah_scrub ? 1.452f : 1.468f);
          const float r_lim = is_hannah_vest ? 1.24f : 1.16f;
          const float neck_rim_y = rim_base - front_w * v_drop * (1.0f - smoothstep01(0.45f, r_lim, r_nk))
                                 + (is_hannah_vest ? 0.018f * smoothstep01(0.96f, r_lim, r_nk) : 0.0f);
          const float max_rim_y = base_p[li].y / h_scale + 0.004f;
          if (r_nk < r_lim && std::fabs(yh - neck_rim_y) < 0.026f) p.y = std::min(neck_rim_y, max_rim_y) * h_scale;
        }
      }
    }
    const float proj = dot3(p - base_p[li], base_n[li]);
    if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
   }
  }, 256u);
  auto clamp_open_front_corner = [&](V3& p, size_t li) {
    if (gs.is_lower_garment || gs.arm_only_sleeves || gs.apron_bib_cut || is_arm_vert(src_ids[li])) return;
    (void)snap_open_front_edge(p, li, 0.020f, is_lukas_coat_placket ? 0.038f : 0.028f);
  };
  auto smooth_open_boundaries = [&](int passes, float w_avg) {
    std::vector<V3> nxt(cur_p.size());
    for (int bit = 0; bit < passes; ++bit) {
      nxt = cur_p;
      bs::parallel_for_range(0u, cur_p.size(), [&](size_t b, size_t e) {
        for (size_t li = b; li < e; ++li) {
          if (!is_open_edge[li] || b_adj[li].size() < 2u) continue;
          V3 bavg{};
          for (uint32_t nb : b_adj[li]) bavg = bavg + cur_p[nb];
          V3 p = cur_p[li] * (1.0f - w_avg) + (bavg * (1.0f / static_cast<float>(b_adj[li].size()))) * w_avg;
          clamp_open_front_corner(p, li);
          const float proj = dot3(p - base_p[li], base_n[li]);
          if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
          nxt[li] = p;
        }
      }, 256u);
      cur_p.swap(nxt);
    }
  };
  smooth_open_boundaries(22, 0.62f);

  // Phase L&H-9 Watertight 4x Cloth Subdivision before Taubin fairing & Post-Taubin tension folds
  if (local_tris.size() / 3u < 9500u) {
    std::unordered_map<uint64_t, uint8_t> edge_cnt;
    edge_cnt.reserve(local_tris.size());
    for (size_t t = 0u; t + 2u < local_tris.size(); t += 3u) {
      const uint32_t tr[3] = {local_tris[t], local_tris[t + 1u], local_tris[t + 2u]};
      for (int e = 0; e < 3; ++e) {
        const uint64_t key = (static_cast<uint64_t>(std::min(tr[e], tr[(e + 1) % 3])) << 32u) |
                             static_cast<uint64_t>(std::max(tr[e], tr[(e + 1) % 3]));
        auto& cnt = edge_cnt[key];
        if (cnt < 2u) ++cnt;
      }
    }
    std::unordered_map<uint64_t, uint32_t> edge_mid;
    edge_mid.reserve(edge_cnt.size());
    auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
      const auto it = edge_mid.find(key);
      if (it != edge_mid.end()) return it->second;
      const uint32_t m = static_cast<uint32_t>(cur_p.size());
      edge_mid.emplace(key, m);
      cur_p.push_back((cur_p[a] + cur_p[b]) * 0.5f);
      base_p.push_back((base_p[a] + base_p[b]) * 0.5f);
      base_n.push_back(norm3(base_n[a] + base_n[b]));
      crease_ao.push_back(0.5f * (crease_ao[a] + crease_ao[b]));
      src_ids.push_back(src_ids[a]);
      if (loc_jid_a[a] == loc_jid_a[b]) {
        loc_jid_a.push_back(loc_jid_a[a]);
        loc_jid_b.push_back((loc_jw_a[a] <= loc_jw_a[b]) ? loc_jid_b[a] : loc_jid_b[b]);
        loc_jw_a.push_back(0.5f * (loc_jw_a[a] + loc_jw_a[b]));
      } else {
        loc_jid_a.push_back(loc_jid_a[a]); loc_jid_b.push_back(loc_jid_a[b]); loc_jw_a.push_back(0.5f);
      }
      is_open_edge.push_back((edge_cnt[key] == 1u) ? 1u : 0u);
      return m;
    };
    std::vector<uint32_t> sub_tris;
    sub_tris.reserve(local_tris.size() * 4u);
    for (size_t t = 0u; t + 2u < local_tris.size(); t += 3u) {
      const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
      const uint32_t mab = get_mid(a, b), mbc = get_mid(b, c), mca = get_mid(c, a);
      sub_tris.insert(sub_tris.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca});
    }
    local_tris.swap(sub_tris);
    lnv = cur_p.size();
    rebuild_topology(false);
    smooth_open_boundaries(14, 0.58f);
  }

  // Volume-preserving Taubin cloth relaxation (deterministic parallel Jacobi passes!)
  const int eff_iters = std::max(14, gs.smooth_iters * 2);
  std::vector<V3> nxt(lnv);
  for (int it = 0; it < eff_iters; ++it) {
    const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
    nxt = cur_p;
    bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
      const float y_mid_lim = gs.frayed_denim_hem ? 0.782f : 0.766f;
      for (size_t li = b; li < e; ++li) {
        if (adj[li].empty() || is_open_edge[li]) continue;
        V3 avg{};
        for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
        avg = avg * (1.0f / static_cast<float>(adj[li].size()));
        V3 p = cur_p[li] + (avg - cur_p[li]) * lam;
        const float proj = dot3(p - base_p[li], base_n[li]);
        if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
        if (gs.is_lower_garment && base_p[li].y < y_mid_lim * h_scale) {
          if (base_p[li].x > 0.0f && p.x < 0.0018f * h_scale) p.x = 0.0018f * h_scale;
          if (base_p[li].x < 0.0f && p.x > -0.0018f * h_scale) p.x = -0.0018f * h_scale;
        }
        nxt[li] = p;
      }
    }, 256u);
    cur_p.swap(nxt);
  }

  // Dedicated anterior trouser-fly fairing on woven pants & denim jeans (deterministic parallel)
  if (gs.is_lower_garment && !gs.fitted_leggings && !gs.bikini_bottom) {
    const int fly_passes = gs.frayed_denim_hem ? 8 : 14;
    for (int pit = 0; pit < fly_passes; ++pit) {
      nxt = cur_p;
      bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
        const float y_fly_lo = gs.frayed_denim_hem ? 0.790f : 0.756f;
        for (size_t li = b; li < e; ++li) {
          if (adj[li].empty() || is_open_edge[li]) continue;
          const float yh = base_p[li].y / h_scale, axh = std::fabs(base_p[li].x) / h_scale;
          if (yh < y_fly_lo || yh > 0.96f || axh > 0.125f || base_p[li].z < -0.01f) continue;
          V3 avg{};
          for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
          V3 p = cur_p[li] * 0.42f + (avg * (1.0f / static_cast<float>(adj[li].size()))) * 0.58f;
          if (!gs.frayed_denim_hem && axh < 0.075f && yh > 0.755f && yh < 0.87f) {
            p.z += (std::max(cur_p[li].z, 0.088f * h_scale) - p.z) * 0.35f;
          }
          const float proj = dot3(p - base_p[li], base_n[li]);
          if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
          nxt[li] = p;
        }
      }, 256u);
      cur_p.swap(nxt);
    }
  }

  // Stage 4.35 Post-Taubin Tailored Tension Folds & Gravity Drapery (deterministic parallel)
  const bool is_lukas_coat_fold = (!gs.is_lower_garment && gs.open_front && gs.straight_placket && gs.sleeve_min_y_h < 1.0f);
  if (gs.fold_amp_m > 1e-5f) {
    bs::parallel_for_range(0u, lnv, [&](size_t b_li, size_t e_li) {
     for (size_t li = b_li; li < e_li; ++li) {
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
      const float drape_s = 0.52f * std::sin(ang * 5.0f + yh * 8.2f + 0.4f) +
                            0.34f * std::cos(ang * 11.0f - yh * 12.5f) +
                            0.24f * std::sin((p0.x / h_scale) * 28.0f + yh * 22.0f + 1.1f);
      fold_disp += std::max(0.0f, drape_s) * gs.fold_amp_m * (0.72f + 1.05f * lower_w);
      crease_ao[li] += clamp01(-drape_s) * (0.18f + 0.16f * lower_w);

      // Waist/belt cinch vertical tension pleats & diagonal cotton bust-to-belt creases (`yh ~ 0.90..1.30`)
      if (!is_arm && !gs.is_lower_garment && yh > 0.90f && yh < 1.30f) {
        // Keep posterior inner-shirt pleats subtle & damp waist pleats on sleek fitted athletic tanks!
        const float fit_k = gs.belt_cinch_pleats ? 1.0f : smoothstep01(0.30f, 0.72f, gs.chest_bridge_01);
        const float back_calm = (0.28f + 0.72f * smoothstep01(-0.04f, 0.04f, p0.z / h_scale)) * fit_k;
        const float belt_w = std::exp(-std::pow((yh - 1.02f) / (gs.belt_cinch_pleats ? 0.095f : 0.068f), 2.0f));
        const float ph_p = std::sin(yh * 24.0f + ang * 3.0f) * 0.9f;
        const float pleat = 0.5f + 0.36f * std::sin(ang * 17.0f + ph_p) + 0.14f * std::cos(ang * 29.0f - ph_p * 1.3f);
        const float amp_p = (gs.belt_cinch_pleats ? 0.0052f : 0.0032f) * back_calm;
        fold_disp += pleat * amp_p * belt_w;
        crease_ao[li] += (1.0f - pleat) * (gs.belt_cinch_pleats ? 0.34f : 0.22f) * belt_w * back_calm;
        if (gs.belt_cinch_pleats && yh > 1.00f && yh < 1.14f) {
          const float tuck_w = std::exp(-std::pow((yh - 1.045f) / 0.032f, 2.0f));
          const float tuck_r = 0.5f + 0.5f * std::sin(yh * 165.0f + std::sin(ang * 4.0f) * 1.1f);
          fold_disp += tuck_r * 0.0032f * tuck_w * back_calm;
          crease_ao[li] += (1.0f - tuck_r) * 0.22f * tuck_w * back_calm;
        }
        if (gs.belt_cinch_pleats && yh > 1.10f && yh < 1.34f) {
          const float diag_w = std::exp(-std::pow((yh - 1.21f) / 0.082f, 2.0f));
          const float diag_r = 0.5f + 0.5f * std::sin((yh * 76.0f + axh * 92.0f) + std::sin(ang * 3.0f) * 0.85f);
          fold_disp += diag_r * 0.0040f * diag_w * back_calm;
          crease_ao[li] += (1.0f - diag_r) * 0.32f * diag_w * back_calm;
        }
      }
      // Crisp vertical cotton gravity drapery flutes hanging down open short sleeves (Hannah Ref 2 & 3!)
      if (is_arm && !gs.arm_only_sleeves && gs.sleeve_min_y_h > 1.15f && yh > gs.sleeve_min_y_h && yh < 1.38f) {
        const float fl_w = (1.0f - smoothstep01(gs.sleeve_min_y_h + 0.02f, 1.36f, yh));
        const float fl_r = 0.5f + 0.36f * std::sin(ang * 5.0f + 0.8f) + 0.14f * std::cos(ang * 9.0f - 0.5f);
        fold_disp += fl_r * 0.0044f * fl_w;
        crease_ao[li] += (1.0f - fl_r) * 0.24f * fl_w;
      }
      // Organic dual-frequency inner-elbow gather creases on woven long/rolled sleeves (skip double-bulge on bunched knits!)
      if (is_arm && !gs.bunched_forearm_folds && yh > 1.00f && yh < 1.25f) {
        const float elb_w = std::exp(-std::pow((yh - 1.12f) / 0.064f, 2.0f));
        const float phase = std::sin(ang * 3.0f + axh * 18.0f) * 1.4f;
        const float rip = 0.5f + 0.32f * std::sin(yh * 132.0f + phase) + 0.18f * std::cos(yh * 220.0f - phase * 1.3f);
        fold_disp += rip * 0.0064f * elb_w;
        crease_ao[li] += (1.0f - rip) * 0.38f * elb_w;
      }
      // Lukas boiled-wool work coat: asymmetric natural forearm drape creases + crisp cuff gather pleats
      if (is_lukas_coat_fold && is_arm && !gs.bunched_forearm_folds) {
        if (yh > gs.sleeve_min_y_h && yh < 1.24f) {
          const float lslv_w = smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.032f, yh) *
                               (1.0f - smoothstep01(1.12f, 1.23f, yh));
          const float diag_sw = 0.5f + 0.36f * std::sin(yh * 96.0f + ang * 4.0f + axh * 24.0f) +
                                0.14f * std::cos(yh * 164.0f - ang * 6.0f + 0.8f);
          fold_disp += diag_sw * 0.0038f * lslv_w;
          crease_ao[li] += (1.0f - diag_sw) * 0.28f * lslv_w;
          const float cuff_g = std::exp(-std::pow((yh - (gs.sleeve_min_y_h + 0.026f)) / 0.018f, 2.0f));
          const float g_rib = 0.5f + 0.5f * std::sin(ang * 8.0f + 0.6f);
          fold_disp += g_rib * 0.0026f * cuff_g;
          crease_ao[li] += (1.0f - g_rib) * 0.18f * cuff_g;
        }
      }
      // Lukas boiled-wool work coat: tailored heavy vertical drape along lower hanging coat panels
      if (is_lukas_coat_fold && !is_arm && yh > gs.y_bottom_h && yh < 1.14f) {
        const float c_hem_w = (1.0f - smoothstep01(gs.y_bottom_h, 1.12f, yh)) *
                              smoothstep01(gs.y_bottom_h - 0.005f, gs.y_bottom_h + 0.035f, yh);
        const float p_flute = 0.5f + 0.34f * std::sin(ang * 6.0f + yh * 5.5f + 0.9f) +
                              0.16f * std::cos(axh * 46.0f - yh * 11.0f);
        fold_disp += p_flute * ((p0.z < -0.02f * h_scale) ? 0.0022f : 0.0030f) * c_hem_w;
        crease_ao[li] += (1.0f - p_flute) * 0.20f * c_hem_w;
      }
      // Phase L&H-2/H13 Snug Pushed-Up Forearm Thermal Accordion Bunching (`#07 Hannah` olive waffle sleeves!)
      // Crisp form-fitting horizontal waffle knit rings tapering to snug wrist cuff (ZERO ballooning in `hannah_chest`!)
      if (gs.bunched_forearm_folds && is_arm && yh > gs.sleeve_min_y_h - 0.01f && yh < 1.24f) {
        const float env_b = smoothstep01(gs.sleeve_min_y_h + 0.008f, gs.sleeve_min_y_h + 0.048f, yh) *
                            (1.0f - smoothstep01(1.16f, 1.235f, yh));
        const float ph_b = std::sin(ang * 2.0f + (p0.x >= 0.0f ? 0.5f : -0.7f)) * 1.35f;
        const float acc = 0.50f + 0.34f * std::sin(yh * 215.0f + ph_b) + 0.16f * std::cos(yh * 345.0f - ph_b * 1.15f);
        const float cuff_hug = (1.0f - smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.032f, yh)) * -0.0014f;
        const float bunch_bulge = (0.0010f + 0.0038f * acc) * env_b + cuff_hug;
        fold_disp += bunch_bulge;
        crease_ao[li] += (1.0f - acc) * 0.44f * env_b;
      }
      // Radiating shoulder/axillary tension folds
      if (!is_arm && !gs.is_lower_garment && yh > 1.22f && yh < 1.41f && axh > 0.095f && axh < 0.215f) {
        const float ax_w = std::exp(-std::pow((yh - 1.32f) / 0.058f, 2.0f)) * smoothstep01(0.095f, 0.155f, axh);
        const float ray = 0.5f + 0.5f * std::sin((yh * 92.0f - axh * 110.0f) * 1.12f + std::sin(ang * 4.0f) * 0.6f);
        fold_disp += ray * 0.0034f * ax_w;
        crease_ao[li] += (1.0f - ray) * 0.22f * ax_w;
      }
      // Organic knee, upper-thigh drape & ankle stacking creases (scaled physically for leggings/shorts/trousers!)
      if (gs.is_lower_garment && !gs.bikini_bottom) {
        const float knee_w = std::exp(-std::pow((yh - 0.50f) / 0.062f, 2.0f));
        const float ank_w = std::exp(-std::pow((yh - 0.19f) / 0.056f, 2.0f));
        const float ph = std::sin(ang * 2.0f + yh * 11.0f) * 1.2f;
        const float krip = 0.5f + 0.34f * std::sin(yh * 128.0f + ph) + 0.16f * std::cos(yh * 210.0f - ph);
        if (gs.fitted_leggings) {
          // Second-skin compression Lycra: subtle popliteal/ankle micro-creases only (zero baggy denim flutes!)
          const float post_k = 0.35f + 0.65f * smoothstep01(0.02f, -0.04f, p0.z / h_scale);
          fold_disp += krip * (0.00075f * knee_w * post_k + 0.00065f * ank_w);
          crease_ao[li] += (1.0f - krip) * (0.09f * knee_w * post_k + 0.07f * ank_w);
        } else {
          const float thigh_w = std::exp(-std::pow((yh - 0.78f) / 0.125f, 2.0f)) * (1.0f - smoothstep01(0.14f, 0.28f, axh));
          const float thigh_flute = 0.5f + 0.34f * std::sin(ang * 7.0f + yh * 16.0f + 0.5f) + 0.16f * std::sin((p0.x / h_scale) * 44.0f - yh * 22.0f);
          const float fly_calm = (base_p[li].z > 0.02f * h_scale && yh < 0.89f && axh < 0.085f) ? 0.22f : 1.0f;
          const float short_k = (!gs.frayed_denim_hem && gs.y_bottom_h > 0.60f) ? 0.55f : 1.0f;
          fold_disp += krip * (0.0054f * knee_w + 0.0058f * ank_w) + thigh_flute * 0.0064f * thigh_w * fly_calm * short_k;
          crease_ao[li] += (1.0f - krip) * 0.24f * (knee_w + ank_w) + (1.0f - thigh_flute) * 0.30f * thigh_w * fly_calm * short_k;
        }
      }
      cur_p[li] = cur_p[li] + n0 * (fold_disp * h_scale);
     }
    }, 256u);
    // 2 parallel passes smooth fold micro-jaggies while retaining crisp macro fold valleys!
    for (int fit = 0; fit < 2; ++fit) {
      nxt = cur_p;
      bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
        for (size_t li = b; li < e; ++li) {
          if (adj[li].empty() || is_open_edge[li]) continue;
          V3 avg{};
          for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
          V3 p = cur_p[li] * 0.72f + (avg * (1.0f / static_cast<float>(adj[li].size()))) * 0.28f;
          const float proj = dot3(p - base_p[li], base_n[li]);
          if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
          nxt[li] = p;
        }
      }, 256u);
      cur_p.swap(nxt);
    }
  }

  if (!is_hannah_vest) {
    apply_collar_soft_drape(cur_p, base_p, base_n, adj, b_adj, is_open_edge, na, gs, h_scale);
    if (is_hannah_scrub) {
      // Keep white scrub V-neck cleanly outside the 2.0 mm olive thermal bib while staying inside the outer vest!
      const float scrub_clr = 0.0054f * h_scale;
      for (size_t li = 0u; li < lnv; ++li) {
        if (base_p[li].y / h_scale < 1.30f) continue;
        const float hn = dot3(cur_p[li] - base_p[li], base_n[li]);
        if (hn < scrub_clr) cur_p[li] = cur_p[li] + base_n[li] * (scrub_clr - hn);
      }
    }
  } else {
    // Layer-aware outer vest collar fairing: seats vest snugly on shoulders (`11.4..20.0 mm` radial clearance)
    // strictly outside the `5.4..9.4 mm` white scrub top with zero dark hollow or poke-through.
    std::vector<int> vring(lnv, 99);
    for (size_t li = 0u; li < lnv; ++li) {
      const float yhb = base_p[li].y / h_scale, axhb = std::fabs(base_p[li].x) / h_scale;
      if (is_open_edge[li] && yhb > 1.335f && axhb < 0.155f && !(yhb < 1.425f && axhb > 0.120f)) vring[li] = 0;
    }
    for (int hop = 1; hop <= 4; ++hop) {
      for (size_t li = 0u; li < lnv; ++li) {
        if (vring[li] != 99 || base_p[li].y / h_scale <= 1.28f) continue;
        for (uint32_t nb : adj[li]) if (vring[nb] == hop - 1) { vring[li] = hop; break; }
      }
    }
    const float vest_rim = 0.0114f * h_scale, vest_min = 0.0108f * h_scale, vest_loft = gs.offset_m * h_scale;
    bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
      for (size_t li = b; li < e; ++li) {
        if (vring[li] > 4) continue;
        const float w = 1.0f - smoothstep01(0.0f, 4.0f, static_cast<float>(vring[li]));
        const V3 d = cur_p[li] - base_p[li];
        const float hc = dot3(d, base_n[li]);
        V3 tang = d - base_n[li] * hc;
        if (tang.y > 0.0f) tang.y *= (1.0f - 0.88f * w);
        tang = tang * (1.0f - 0.60f * w);
        cur_p[li] = base_p[li] + tang + base_n[li] * (vest_rim * w + std::max(vest_loft * 0.92f, hc) * (1.0f - w));
      }
    }, 256u);
    for (int pass = 0; pass < 10; ++pass) {
      nxt = cur_p;
      bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
        for (size_t li = b; li < e; ++li) {
          if (vring[li] > 4) continue;
          const auto& nbs = (is_open_edge[li] && b_adj[li].size() >= 2u) ? b_adj[li] : adj[li];
          if (nbs.empty()) continue;
          const float w = 1.0f - smoothstep01(0.0f, 4.0f, static_cast<float>(vring[li]));
          V3 avg{};
          for (uint32_t nb : nbs) avg = avg + cur_p[nb];
          V3 p = cur_p[li] * (1.0f - 0.46f * w) + (avg * (1.0f / static_cast<float>(nbs.size()))) * (0.46f * w);
          const float hn = dot3(p - base_p[li], base_n[li]);
          const float hmax = vest_rim + 0.0018f * h_scale + (1.0f - w) * (vest_loft - vest_rim + 0.003f * h_scale);
          if (hn < vest_min) p = p + base_n[li] * (vest_min - hn);
          else if (hn > hmax) p = p - base_n[li] * (hn - hmax);
          const float ymax = base_p[li].y + (vest_rim + 0.0016f * h_scale) * w + (vest_loft * 1.15f) * (1.0f - w);
          if (p.y > ymax) p.y = ymax;
          nxt[li] = p;
        }
      }, 256u);
      cur_p.swap(nxt);
    }
  }

  // Deterministic parallel anti-inversion & tent-spike manifold polish (drives inv -> 0 & spike < 4 mm)
  const float polish_clr = is_hannah_vest ? (0.0108f * h_scale) : (is_hannah_scrub ? std::max(min_clr, 0.0054f * h_scale) : min_clr);
  polish_draped_shell_manifold_parallel(cur_p, base_p, base_n, adj, b_adj, is_open_edge, local_tris, polish_clr, h_scale);

  // Deterministic parallel outward cloth normals + vertex buffer assembly
  std::vector<V3> n_acc;
  accumulate_vertex_normals_parallel(cur_p, local_tris, n_acc);

  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t new_nv = static_cast<size_t>(dst_vb) + lnv;
  dst.positions.resize(new_nv * 3u);
  dst.normals.resize(new_nv * 3u);
  dst.vertex_material.resize(new_nv);
  dst.vertex_ao.resize(new_nv);
  dst.vertex_joint_id.resize(new_nv);
  dst.vertex_joint_id_b.resize(new_nv);
  dst.vertex_joint_w_a.resize(new_nv);
  bs::parallel_for_range(0u, lnv, [&](size_t b, size_t e) {
    for (size_t li = b; li < e; ++li) {
      const uint32_t si = src_ids[li];
      const float yh = base_p[li].y / h_scale, axh = std::fabs(base_p[li].x) / h_scale;
      const bool is_arm = is_arm_vert(si);
      const uint8_t vmat = (gs.sleeve_mat != 0u && is_arm && yh < gs.sleeve_split_y_h) ? gs.sleeve_mat : gs.primary_mat;
      const V3 nn = norm3(n_acc[li]);
      const size_t gi = static_cast<size_t>(dst_vb) + li;
      dst.positions[gi * 3u] = cur_p[li].x; dst.positions[gi * 3u + 1u] = cur_p[li].y; dst.positions[gi * 3u + 2u] = cur_p[li].z;
      dst.normals[gi * 3u] = nn.x; dst.normals[gi * 3u + 1u] = nn.y; dst.normals[gi * 3u + 2u] = nn.z;
      dst.vertex_material[gi] = vmat;
      const float under_arm = (yh > 1.18f && yh < 1.35f && axh > 0.115f && axh < 0.215f) ? 0.22f : 0.0f;
      const float collar_ao = (!gs.is_lower_garment && !is_arm && yh > 1.36f && axh < 0.12f) ? 0.12f : 0.0f;
      const float hem_grv = (is_open_edge[li] && vmat != static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit)) ? 0.05f : 0.0f;
      const float ao = clampf(0.94f - under_arm - collar_ao - hem_grv - crease_ao[li], 0.42f, 0.97f);
      dst.vertex_ao[gi] = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 96L, 250L));
      dst.vertex_joint_id[gi] = loc_jid_a[li];
      dst.vertex_joint_id_b[gi] = loc_jid_b[li];
      dst.vertex_joint_w_a[gi] = loc_jw_a[li];
    }
  }, 256u);
  dst.indices.reserve(dst.indices.size() + local_tris.size());
  for (uint32_t idx : local_tris) dst.indices.push_back(dst_vb + idx);

  // Anti-plasticine thin turned-under hem flange (0.85-1.75 mm) with directed outward CCW winding & contact shadow groove!
  struct BndHalfEdge { uint64_t key; uint32_t u; uint32_t v; };
  std::vector<BndHalfEdge> edges;
  edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t tri[3] = {local_tris[t], local_tris[t + 1u], local_tris[t + 2u]};
    for (int e = 0; e < 3; ++e) {
      const uint32_t u = tri[e], v = tri[(e + 1) % 3];
      edges.push_back({(static_cast<uint64_t>(std::min(u, v)) << 32u) | static_cast<uint64_t>(std::max(u, v)), u, v});
    }
  }
  std::sort(edges.begin(), edges.end(), [](const BndHalfEdge& x, const BndHalfEdge& y) { return x.key < y.key; });
  const bool is_thin_ath = (gs.fitted_leggings || gs.bikini_bottom || gs.racerback_tank || gs.halter_crop);
  const bool is_heavy_out = (!gs.is_lower_garment && (gs.open_front || gs.offset_m >= 0.014f));
  const float base_rim_m = is_thin_ath ? 0.00085f
      : (is_heavy_out ? 0.00175f
         : ((gs.primary_mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt) ||
             (!gs.is_lower_garment && gs.offset_m < 0.011f)) ? 0.00110f : 0.00135f));
  const float rim_in = std::min(base_rim_m, gs.offset_m * 0.36f) * h_scale;
  const float inner_grv_ao = (is_thin_ath || gs.primary_mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt)) ? 0.56f : 0.48f;
  for (size_t e = 0; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2].key == edges[e].key) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = edges[e].u, b = edges[e].v;
      const V3 pa = cur_p[a], pb = cur_p[b];
      const float edge_ym = 0.5f * (pa.y + pb.y) / h_scale;
      const float edge_ax = 0.5f * (std::fabs(pa.x) + std::fabs(pb.x)) / h_scale;
      const float edge_zm = 0.5f * (pa.z + pb.z) / h_scale;
      const bool skip_collar = (!gs.is_lower_garment && edge_ym > 1.37f &&
                                edge_ax < (gs.sleeve_min_y_h >= 1.9f ? 0.195f : 0.155f) &&
                                (gs.collar_style != CollarStyle::None || gs.open_front || gs.sleeve_min_y_h >= 1.9f));
      const bool skip_placket = (!gs.is_lower_garment && gs.open_front && edge_zm > 0.01f && edge_ym > gs.y_bottom_h + 0.015f);
      const bool skip_vneck = (!gs.is_lower_garment && gs.v_neck && edge_zm > 0.01f && edge_ym > 1.32f && edge_ax < 0.12f);
      const bool skip_vest_armhole = (!gs.is_lower_garment && gs.sleeve_min_y_h >= 1.9f && !gs.racerback_tank && !gs.halter_crop &&
                                      edge_ym > 1.02f && edge_ax > 0.110f);
      if (skip_collar || skip_placket || skip_vneck || skip_vest_armhole || (!gs.is_lower_garment && gs.offset_m < 0.0018f)) {
        e = e2;
        continue;
      }
      const V3 na_v = norm3(n_acc[a]), nb_v = norm3(n_acc[b]);
      const V3 edge_n = norm3(cross3(pb - pa, norm3(na_v + nb_v)));
      // Turned-under thin textile hem lip with recessed contact shadow groove (strictly outward CCW!)
      const V3 pa_in = pa - na_v * rim_in - edge_n * (0.24f * rim_in);
      const V3 pb_in = pb - nb_v * rim_in - edge_n * (0.24f * rim_in);
      const uint8_t rmat = dst.vertex_material[dst_vb + a];
      const uint32_t rv = static_cast<uint32_t>(dst.positions.size() / 3u);
      auto push_hem_v = [&](const V3& pp, uint32_t li_v, float ao_v) {
        push_vert(dst, pp, edge_n, rmat, loc_jid_a[li_v], ao_v);
        dst.vertex_joint_id_b.back() = loc_jid_b[li_v];
        dst.vertex_joint_w_a.back() = loc_jw_a[li_v];
      };
      push_hem_v(pa, a, 0.86f); push_hem_v(pb, b, 0.86f);
      push_hem_v(pb_in, b, inner_grv_ao); push_hem_v(pa_in, a, inner_grv_ao);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 3u); dst.indices.push_back(rv + 2u);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 2u); dst.indices.push_back(rv + 1u);
    }
    e = e2;
  }

  // Stage 4.17 Sculpted Thin 3D Sleeve Cuffs / Rolled Forearm Cuffs (locked to actual sleeve boundary!)
  if (!gs.is_lower_garment && !gs.apron_bib_cut && gs.emit_cuff_band && gs.sleeve_min_y_h < 1.32f) {
    for (int side = 0; side < 2; ++side) {
      V3 ctr{}; std::vector<V3> pts_c;
      for (size_t li = 0; li < lnv; ++li) {
        if (!is_arm_vert(src_ids[li]) || ((side == 0) ? (cur_p[li].x < 0.0f) : (cur_p[li].x >= 0.0f))) continue;
        if (std::fabs(cur_p[li].y / h_scale - gs.sleeve_min_y_h) < 0.024f) { ctr = ctr + cur_p[li]; pts_c.push_back(cur_p[li]); }
      }
      if (pts_c.size() < 6u) continue;
      ctr = ctr * (1.0f / static_cast<float>(pts_c.size()));
      float r_avg = 0.0f;
      for (const auto& pp : pts_c) r_avg += std::hypot(pp.x - ctr.x, pp.z - ctr.z);
      r_avg = std::max(0.036f * h_scale, r_avg / static_cast<float>(pts_c.size()));
      constexpr int kCS = 20;
      std::vector<V3> cuff_ring; cuff_ring.reserve(kCS);
      const bool is_short_hem = (gs.sleeve_min_y_h > 1.15f && !gs.rolled_cuff_ring);
      const bool is_shirt_slv = (gs.primary_mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt));
      const float r_off = (gs.rolled_cuff_ring ? 0.0026f : (is_short_hem ? 0.0004f : 0.0010f)) * h_scale;
      const float y_off = (gs.rolled_cuff_ring ? 0.0085f : (is_short_hem ? 0.0038f : 0.0048f)) * h_scale;
      for (int s = 0; s < kCS; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kCS);
        cuff_ring.push_back({ctr.x + std::cos(a) * (r_avg + r_off), ctr.y + y_off, ctr.z + std::sin(a) * (r_avg + r_off)});
      }
      const uint8_t j_arm = (gs.sleeve_min_y_h > 1.12f) ? ((side == 0) ? 8u : 9u) : ((side == 0) ? 10u : 11u);
      const uint8_t cuff_m = (gs.sleeve_mat != 0u && gs.sleeve_min_y_h < gs.sleeve_split_y_h) ? gs.sleeve_mat : gs.primary_mat;
      const float rad_w = (gs.rolled_cuff_ring ? 0.0042f : (is_short_hem ? 0.0012f : (is_shirt_slv ? 0.0014f : 0.0021f))) * h_scale;
      const float rad_h = (gs.rolled_cuff_ring ? 0.0135f : (is_short_hem ? 0.0082f : 0.0105f)) * h_scale;
      emit_tube(dst, cuff_ring, rad_w, rad_h, 10, true, cuff_m, j_arm, is_short_hem ? 0.90f : 0.85f);
    }
  }

  // Phase L&H-3.5 / SOTA Ribbed Knit Sweater Waistband Hem (sits cleanly ABOVE leather belt at y=0.992!)
  if (gs.ribbed_waist_hem && !gs.is_lower_garment && !gs.open_front) {
    constexpr int kHB = 32;
    std::array<V3, kHB> hb_pts{}; std::array<int, kHB> hb_cnt{};
    const float y_hb = (gs.y_bottom_h + 0.017f) * h_scale;
    for (size_t li = 0; li < lnv; ++li) {
      if (is_arm_vert(src_ids[li]) || std::fabs(cur_p[li].y - y_hb) >= 0.028f * h_scale) continue;
      const size_t bi = static_cast<size_t>(std::clamp(static_cast<int>(((std::atan2(cur_p[li].x, cur_p[li].z) + kPi) / (2.0f * kPi)) * static_cast<float>(kHB)), 0, kHB - 1));
      hb_pts[bi] = hb_pts[bi] + cur_p[li]; ++hb_cnt[bi];
    }
    int valid_hb = 0;
    for (int i = 0; i < kHB; ++i) if (hb_cnt[static_cast<size_t>(i)] > 0) {
      hb_pts[static_cast<size_t>(i)] = hb_pts[static_cast<size_t>(i)] * (1.0f / static_cast<float>(hb_cnt[static_cast<size_t>(i)])); ++valid_hb;
    }
    if (valid_hb >= 16) {
      std::vector<V3> hem_ring; hem_ring.reserve(kHB);
      for (int i = 0; i < kHB; ++i) {
        V3 p = hb_pts[static_cast<size_t>(i)];
        if (hb_cnt[static_cast<size_t>(i)] == 0) {
          int pr = (i + kHB - 1) % kHB, nx = (i + 1) % kHB;
          for (int st = 0; st < kHB && hb_cnt[static_cast<size_t>(pr)] == 0; ++st) pr = (pr + kHB - 1) % kHB;
          for (int st = 0; st < kHB && hb_cnt[static_cast<size_t>(nx)] == 0; ++st) nx = (nx + 1) % kHB;
          p = (hb_pts[static_cast<size_t>(pr)] + hb_pts[static_cast<size_t>(nx)]) * 0.5f;
        }
        hem_ring.push_back({p.x, y_hb, p.z});
      }
      // Vertex AO sentinel `0.73` activates authentic fine radial knit ribbing on Lukas & Sabine sweater hems!
      emit_tube(dst, hem_ring, 0.0024f * h_scale, 0.0118f * h_scale, 8, true, gs.primary_mat, 1u, 0.73f);
    }
  }

  // Phase K4 Raw Cutoff Denim Fringe Threads (`frayed_denim_hem` on Kira's light-wash denim shorts!)
  if (gs.is_lower_garment && gs.frayed_denim_hem) {
    const uint8_t m_fringe = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
    const float y_hem = gs.y_bottom_h * h_scale;
    std::vector<size_t> hem_l, hem_r;
    for (size_t li = 0u; li < lnv; ++li) {
      if (is_open_edge[li] && std::fabs(cur_p[li].y - y_hem) < 0.018f * h_scale) {
        (cur_p[li].x >= 0.0f ? hem_l : hem_r).push_back(li);
      }
    }
    auto emit_leg_fringe = [&](const std::vector<size_t>& pool, uint8_t j_leg) {
      if (pool.size() < 4u) return;
      const size_t step = std::max<size_t>(1u, pool.size() / 22u);
      for (size_t k = 0u; k < pool.size(); k += step) {
        const V3 p0 = cur_p[pool[k]];
        const float h_hash = std::fabs(std::sin(static_cast<float>(k * 37u + 13u) * 12.9898f) * 43758.5453f);
        const float f01 = h_hash - std::floor(h_hash), flen = (0.0038f + 0.0044f * f01) * h_scale;
        const float sway = ((k % 2u == 0u) ? 1.0f : -1.0f) * (0.0010f + 0.0015f * f01) * h_scale;
        emit_cylinder(dst, p0 + V3{0.0f, 0.0012f * h_scale, 0.0006f * h_scale},
                      p0 + V3{sway, -flen, 0.0014f * h_scale}, 0.0008f * h_scale, 0.0004f * h_scale, 5, true, m_fringe, j_leg, 0.90f);
      }
    };
    emit_leg_fringe(hem_l, 14u); emit_leg_fringe(hem_r, 15u);
  }

  // Emit sculpted tailored 3D front plackets, coat buttons, V-neck binding, collar & trouser waistband
  const bool is_lukas_coat_shell =
      (!gs.is_lower_garment && gs.open_front && gs.straight_placket && gs.emit_lapel_buttons &&
       gs.sleeve_min_y_h < 1.0f && gs.primary_mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy));
  if (is_lukas_coat_shell) {
    emit_lukas_tailored_placket(dst, gs, h_scale);
    emit_lukas_tailored_collar(dst, na, gs, h_scale);
  } else if (is_hannah_vest) {
    // Sleek flush armhole scye & bottom-hem stitching welt strictly below collar line (eliminates vertical placket sticks!).
    const float y_hb = (gs.y_bottom_h + 0.010f) * h_scale;
    for (float sx : {-1.0f, 1.0f}) {
      std::vector<V3> scye, hem_seg;
      for (int k = 0; k <= 10; ++k) {
        const float u = static_cast<float>(k) / 10.0f;
        const float yh = 1.18f + u * 0.232f, px = sx * (0.150f + 0.010f * smoothstep01(1.32f, 1.42f, yh)) * h_scale;
        scye.push_back({px, yh * h_scale, sample_garment_front_z(dst, px, yh * h_scale, h_scale, 0.105f * h_scale) + 0.0006f * h_scale});
        const float xh = sx * (gs.front_gap_m * 1.04f + u * 0.095f);
        hem_seg.push_back({xh * h_scale, y_hb, sample_garment_front_z(dst, xh * h_scale, y_hb, h_scale, 0.125f * h_scale) + 0.0006f * h_scale});
      }
      emit_tube(dst, scye, 0.0022f * h_scale, 0.0044f * h_scale, 8, false, gs.primary_mat, 2u, 0.86f, true);
      emit_tube(dst, hem_seg, 0.0014f * h_scale, 0.0034f * h_scale, 6, false, gs.primary_mat, 1u, 0.84f, true);
    }
  } else if (is_hannah_scrub) {
    // Low-profile tapered overlapping V-neck binding ending cleanly below collarbone (zero white collar spikes!).
    const float v_apex_yh = 1.468f - gs.v_neck_depth_m, v_top_yh = 1.426f;
    for (float sx : {-1.0f, 1.0f}) {
      std::vector<V3> trim; std::vector<float> rxv, ryv;
      for (int k = 0; k <= 12; ++k) {
        const float u = static_cast<float>(k) / 12.0f, yh = v_apex_yh + (v_top_yh - v_apex_yh) * u;
        const float x = (sx * eval_vneck_half_w(yh) + (sx > 0.0f ? -0.0020f : 0.0012f) * (1.0f - smoothstep01(0.0f, 0.28f, u))) * h_scale;
        const float y = yh * h_scale, z_fb = na.cz + na.rz + (0.018f - 0.014f * u) * h_scale;
        trim.push_back({x, y, sample_garment_front_z(dst, x, y, h_scale, z_fb) + 0.0007f * h_scale});
        const float tp = 1.0f - 0.78f * smoothstep01(0.70f, 1.0f, u);
        rxv.push_back(0.0012f * tp * h_scale); ryv.push_back(0.0046f * tp * h_scale);
      }
      emit_tube_var(dst, trim, rxv, ryv, 6, false, gs.primary_mat, 2u, 0.95f, true);
    }
  } else {
    emit_front_plackets_and_vneck(dst, na, gs, h_scale);
    NeckAnchor na_col = na;
    if (gs.ribbed_waist_hem && !gs.is_lower_garment && !gs.open_front) na_col.y_base -= 0.0055f * h_scale;
    emit_tailored_collar(dst, na_col, gs, h_scale);
  }
  emit_lower_waistband_hardware(dst, cur_p, gs, h_scale);
}

}  // namespace bs::anatomy::clothing_detail
