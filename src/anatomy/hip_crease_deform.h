// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Smooth Seated/Squat Inguinal Hip-Flexion Soft-Tissue Crease Fairing (`bs::anatomy`, C++23).
 *
 * Activates strictly when hip flexion >= 55 deg (EXACT 0.000000 mm no-op in upright/standing poses!)
 * and replaces sharp 90-deg thigh-into-abdomen stair-step intersections with an anatomical
 * volumetric inguinal soft-tissue crease + thigh-to-abdomen contact push-out + seam-welded
 * anterior inguinal fairing across Skin_IntegumentTorso, Skin_IntegumentLimbs, synchronized SAT,
 * and tight Clothing_BaseLayer while strictly preserving medial perineal/vulvar anatomy untouched!
 *
 * Strictly English ASCII, SI metric units, header-only C++23.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

struct HipCreaseFairingReport {
  bool activated = false;
  float left_hip_flex_deg = 0.0f, right_hip_flex_deg = 0.0f;
  size_t vertices_faired = 0u;
  float max_disp_mm = 0.0f;
};

struct HipCreaseSharpnessAudit {
  float max_anterior_dihedral_deg = 0.0f, p95_anterior_dihedral_deg = 0.0f;
  size_t edges_sampled = 0u, sharp_step_edges = 0u;
};

namespace hip_crease_detail {

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f && std::isfinite(l)) ? mul3(a, 1.0f / l) : fb;
}
inline float clamp01(float v) noexcept { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }
inline float smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline V3 xform_pt(const std::array<float, 16>& m, float x, float y, float z, float fy) noexcept {
  return {m[0]*x + m[4]*y + m[8]*z + m[12], m[1]*x + m[5]*y + m[9]*z + m[13] - fy, m[2]*x + m[6]*y + m[10]*z + m[14]};
}
inline float hip_flex_deg(const std::array<float, 16>& mp, const std::array<float, 16>& mt) noexcept {
  const V3 td = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, -1.0f, 0.0f});
  const float ty = mp[4]*td.x + mp[5]*td.y + mp[6]*td.z, tz = mp[8]*td.x + mp[9]*td.y + mp[10]*td.z;
  float r = std::atan2(std::max(0.0f, tz), 0.0f - ty);
  if (ty > 0.0f && tz < 0.0f) r = 3.14159265f;
  return r * (180.0f / 3.14159265f);
}
inline int64_t cell_key(int ix, int iy, int iz) noexcept {
  return ((static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL) << 42) |
         ((static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL) << 21) |
         (static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL);
}
inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}

}  // namespace hip_crease_detail

/// Smoothly blends seated/squatting anterior inguinal hip-flexion fold (hip flexion >= 55 deg),
/// eliminating 90-deg thigh-into-abdomen stair-steps with EXACT 0.000000 mm upright no-op!
inline HipCreaseFairingReport apply_inguinal_hip_flexion_crease_fairing(
    ProceduralBoneMesh* skin_tor, ProceduralBoneMesh* skin_lmb,
    ProceduralBoneMesh* sat_tor, ProceduralBoneMesh* sat_lmb, ProceduralBoneMesh* cloth_base,
    const SkeletonRig& rig, const std::array<std::array<float, 16>, kRigJointCount>& jmats,
    float floor_shift_y) {
  using namespace hip_crease_detail;
  HipCreaseFairingReport rep{};
  rep.left_hip_flex_deg = hip_flex_deg(jmats[0], jmats[14]);
  rep.right_hip_flex_deg = hip_flex_deg(jmats[0], jmats[15]);
  const float fl_l = smooth01(55.0f, 118.0f, rep.left_hip_flex_deg);
  const float fl_r = smooth01(55.0f, 118.0f, rep.right_hip_flex_deg);
  if (fl_l <= 0.0f && fl_r <= 0.0f) return rep;

  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (y_span <= 0.6f) return rep;
  const float hs = std::clamp(y_span / 1.355f, 0.72f, 1.35f);
  rep.activated = true;

  const auto& mp = jmats[0];
  const V3 pel_up = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 pel_fwd = norm3({mp[8], mp[9], mp[10]}, {0.0f, 0.0f, 1.0f});
  const V3 pel_left = norm3({mp[0], mp[1], mp[2]}, {1.0f, 0.0f, 0.0f});
  const V3 p_pel_w = xform_pt(mp, rig.joints[0].pivot[0], rig.joints[0].pivot[1], rig.joints[0].pivot[2], floor_shift_y);

  // Stage A: Volumetric soft-tissue inguinal crease fillet & thigh-to-abdomen contact push-out.
  ProceduralBoneMesh* targets[5] = {skin_tor, skin_lmb, sat_tor, sat_lmb, cloth_base};
  for (int side = 0; side < 2; ++side) {
    const float flex01 = (side == 0) ? fl_l : fl_r;
    if (flex01 <= 1e-4f) continue;
    const uint8_t j_th = (side == 0) ? 14u : 15u, j_opp = (side == 0) ? 15u : 14u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const auto& mt = jmats[j_th];
    const auto& ph = rig.joints[j_th].pivot;
    const V3 p_hip = xform_pt(mp, ph[0], ph[1], ph[2], floor_shift_y);
    const V3 pel_lat = mul3(pel_left, sgn);
    const V3 th_dn = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, 0.0f, 1.0f});
    const V3 th_ant = norm3({mt[8], mt[9], mt[10]}, {0.0f, 1.0f, 0.0f});
    const V3 u_bis = norm3(add3(pel_up, th_dn), norm3(add3(pel_fwd, th_ant)));
    const V3 u_perp = norm3(sub3(pel_up, th_dn), {0.0f, 0.707f, -0.707f});

    float abd_ref = 0.095f * hs, th_ref = 0.088f * hs;
    if (skin_tor && !skin_tor->positions.empty()) {
      float sf = 0.0f; size_t cf = 0u;
      for (size_t i = 0u; i < skin_tor->positions.size() / 3u; ++i) {
        const V3 r = sub3({skin_tor->positions[i*3u], skin_tor->positions[i*3u+1u], skin_tor->positions[i*3u+2u]}, p_hip);
        const float du = dot3(r, pel_up), df = dot3(r, pel_fwd), dl = dot3(r, pel_lat);
        if (du >= 0.035f*hs && du <= 0.115f*hs && df >= 0.050f*hs && dl >= -0.045f*hs && dl <= 0.075f*hs) { sf += df; ++cf; }
      }
      if (cf >= 8u) abd_ref = std::clamp(sf / static_cast<float>(cf), 0.068f * hs, 0.145f * hs);
    }
    if (skin_lmb && !skin_lmb->positions.empty()) {
      float sa = 0.0f; size_t ca = 0u;
      for (size_t i = 0u; i < skin_lmb->positions.size() / 3u; ++i) {
        const V3 r = sub3({skin_lmb->positions[i*3u], skin_lmb->positions[i*3u+1u], skin_lmb->positions[i*3u+2u]}, p_hip);
        const float dd = dot3(r, th_dn), da = dot3(r, th_ant), dl = dot3(r, pel_lat);
        if (dd >= 0.070f*hs && dd <= 0.165f*hs && da >= 0.045f*hs && dl >= -0.045f*hs && dl <= 0.085f*hs) { sa += da; ++ca; }
      }
      if (ca >= 8u) th_ref = std::clamp(sa / static_cast<float>(ca), 0.062f * hs, 0.135f * hs);
    }

    for (ProceduralBoneMesh* pm : targets) {
      if (!pm || pm->positions.empty()) continue;
      const size_t nv = pm->positions.size() / 3u;
      const bool hj = (pm->vertex_joint_id.size() == nv && pm->vertex_joint_id_b.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (hj) {
          const uint8_t ja = pm->vertex_joint_id[i], jb = pm->vertex_joint_id_b[i];
          if ((ja >= 3u && ja <= 13u) || (ja == j_opp && jb == j_opp)) continue;
        }
        const V3 vp{pm->positions[i*3u], pm->positions[i*3u+1u], pm->positions[i*3u+2u]};
        const float x_mid = dot3(sub3(vp, p_pel_w), pel_lat);
        if (x_mid < 0.028f * hs) continue;
        const V3 rel = sub3(vp, p_hip);
        const float d_lat = dot3(rel, pel_lat);
        if (d_lat < -0.085f * hs || d_lat > 0.145f * hs) continue;
        const float lat_env = smooth01(-0.085f*hs, -0.030f*hs, d_lat) * (1.0f - smooth01(0.085f*hs, 0.145f*hs, d_lat)) *
                              smooth01(0.028f*hs, 0.056f*hs, x_mid);
        if (lat_env <= 1e-4f) continue;

        const float ing_slope = 0.024f * hs * clamp01((d_lat + 0.045f * hs) / (0.140f * hs));
        const float d_bis = dot3(rel, u_bis), d_perp = dot3(rel, u_perp) - ing_slope;
        if (d_bis < 0.025f * hs || d_bis > 0.240f * hs || std::fabs(d_perp) > 0.115f * hs) continue;

        const float ant_env = smooth01(0.028f*hs, 0.072f*hs, d_bis) * (1.0f - smooth01(0.175f*hs, 0.240f*hs, d_bis));
        const float d_fwd = dot3(rel, pel_fwd), d_dn = dot3(rel, th_dn), d_ant = dot3(rel, th_ant);
        V3 disp{};

        // 1. Proximal anterior thigh-to-abdomen soft contact flattening & distal push-out.
        const float th_z = (1.0f - smooth01(-0.015f*hs, 0.028f*hs, d_perp)) * smooth01(0.005f*hs, 0.045f*hs, d_dn) *
                           (1.0f - smooth01(0.115f*hs, 0.195f*hs, d_dn)) * smooth01(0.025f*hs, 0.065f*hs, d_ant);
        if (th_z > 1e-4f) {
          const float wp = clamp01((abd_ref + 0.028f * hs - d_fwd) / (0.055f * hs));
          const float k = hs * th_z * lat_env * flex01;
          disp = add3(disp, add3(mul3(th_dn, (0.0085f + 0.0095f * wp) * k), mul3(th_ant, (0.0f - (0.0045f + 0.0065f * wp)) * k)));
        }
        // 2. Lower anterior abdomen soft cushion pillowing smoothly above flexed thigh.
        const float abd_z = smooth01(-0.012f*hs, 0.032f*hs, d_perp) * (1.0f - smooth01(0.055f*hs, 0.115f*hs, d_perp)) *
                            smooth01(0.035f*hs, 0.075f*hs, d_fwd);
        if (abd_z > 1e-4f) {
          const float roll = std::exp(0.0f - std::pow((d_perp - 0.032f * hs) / (0.028f * hs), 2.0f)) * hs * abd_z * lat_env * flex01;
          disp = add3(disp, add3(mul3(pel_up, 0.0072f * roll), mul3(pel_fwd, 0.0065f * roll)));
        }
        // 3. Smooth volumetric inguinal fillet rounding across the 90-deg intersection corner.
        const float cw = std::exp(0.0f - std::pow(d_perp / (0.030f * hs), 2.0f)) * ant_env * lat_env * flex01;
        if (cw > 1e-4f) {
          const float pull = std::clamp((0.56f * (abd_ref + th_ref) - d_bis) * 0.42f, -0.0085f * hs, 0.0110f * hs);
          disp = add3(disp, mul3(u_bis, pull * cw));
        }
        const float dl = len3(disp);
        if (dl > 1e-6f) {
          const float cap = 0.018f * hs * flex01;
          if (dl > cap) disp = mul3(disp, cap / dl);
          pm->positions[i*3u] += disp.x; pm->positions[i*3u+1u] += disp.y; pm->positions[i*3u+2u] += disp.z;
          if (pm == skin_tor || pm == skin_lmb) { ++rep.vertices_faired; rep.max_disp_mm = std::max(rep.max_disp_mm, std::min(dl, cap) * 1000.0f); }
        }
      }
    }
  }

  // Stage B: Seam-welded anterior inguinal Taubin fairing across Torso + Limbs.
  if (!skin_tor || !skin_lmb || skin_tor->positions.empty() || skin_lmb->positions.empty()) return rep;
  const size_t nt_v = skin_tor->positions.size() / 3u, nl_v = skin_lmb->positions.size() / 3u;
  if (nt_v < 32u || nl_v < 32u) return rep;

  auto eval_w = [&](const V3& vp, uint8_t ja) noexcept -> float {
    if (ja >= 3u && ja <= 13u) return 0.0f;
    float best = 0.0f;
    for (int side = 0; side < 2; ++side) {
      const float fl = (side == 0) ? fl_l : fl_r;
      if (fl <= 1e-4f) continue;
      const uint8_t j_th = (side == 0) ? 14u : 15u;
      const V3 lat = mul3(pel_left, (side == 0) ? 1.0f : -1.0f);
      const float xm = dot3(sub3(vp, p_pel_w), lat);
      if (xm < 0.032f * hs) continue;
      const auto& ph = rig.joints[j_th].pivot;
      const V3 rel = sub3(vp, xform_pt(mp, ph[0], ph[1], ph[2], floor_shift_y));
      const float dl = dot3(rel, lat);
      if (dl < -0.080f * hs || dl > 0.145f * hs) continue;
      const auto& mt = jmats[j_th];
      const V3 td = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, 0.0f, 1.0f});
      const float db = dot3(rel, norm3(add3(pel_up, td), {0.0f, 0.707f, 0.707f}));
      const float dp = dot3(rel, norm3(sub3(pel_up, td), {0.0f, 0.707f, -0.707f}));
      if (db < 0.032f * hs || db > 0.220f * hs || std::fabs(dp) > 0.095f * hs) continue;
      const float w = smooth01(0.032f*hs, 0.058f*hs, xm) * smooth01(-0.080f*hs, -0.028f*hs, dl) *
                      (1.0f - smooth01(0.090f*hs, 0.145f*hs, dl)) * smooth01(0.032f*hs, 0.072f*hs, db) *
                      (1.0f - smooth01(0.165f*hs, 0.220f*hs, db)) * (1.0f - smooth01(0.042f*hs, 0.095f*hs, std::fabs(dp))) * fl;
      best = std::max(best, w);
    }
    return best;
  };

  std::vector<uint32_t> tor_n(nt_v), lmb_n(nl_v);
  std::vector<V3> p_init, p_now;
  std::vector<float> w_node;
  p_init.reserve(nt_v + nl_v); p_now.reserve(nt_v + nl_v); w_node.reserve(nt_v + nl_v);
  const float inv_cw = 1.0f / 0.0028f;
  std::unordered_map<int64_t, std::vector<uint32_t>> shash;
  shash.reserve(2048u);

  const bool hj_t = (skin_tor->vertex_joint_id.size() == nt_v), hj_l = (skin_lmb->vertex_joint_id.size() == nl_v);
  for (size_t i = 0u; i < nt_v; ++i) {
    const V3 p{skin_tor->positions[i*3u], skin_tor->positions[i*3u+1u], skin_tor->positions[i*3u+2u]};
    const float w = eval_w(p, hj_t ? skin_tor->vertex_joint_id[i] : 0u);
    const uint32_t nid = static_cast<uint32_t>(p_now.size());
    tor_n[i] = nid; p_init.push_back(p); p_now.push_back(p); w_node.push_back(w);
    if (w > 1e-3f) shash[cell_key(static_cast<int>(std::floor(p.x*inv_cw)), static_cast<int>(std::floor(p.y*inv_cw)), static_cast<int>(std::floor(p.z*inv_cw)))].push_back(nid);
  }
  const float r2_w = 0.0022f * 0.0022f;
  for (size_t i = 0u; i < nl_v; ++i) {
    const V3 p{skin_lmb->positions[i*3u], skin_lmb->positions[i*3u+1u], skin_lmb->positions[i*3u+2u]};
    const float w = eval_w(p, hj_l ? skin_lmb->vertex_joint_id[i] : 14u);
    uint32_t merged = UINT32_MAX;
    if (w > 1e-3f) {
      const int cx = static_cast<int>(std::floor(p.x*inv_cw)), cy = static_cast<int>(std::floor(p.y*inv_cw)), cz = static_cast<int>(std::floor(p.z*inv_cw));
      float bd2 = r2_w;
      for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        const auto it = shash.find(cell_key(cx + dx, cy + dy, cz + dz));
        if (it == shash.end()) continue;
        for (uint32_t tn : it->second) { const V3 d = sub3(p_now[tn], p); const float d2 = dot3(d, d); if (d2 < bd2) { bd2 = d2; merged = tn; } }
      }
    }
    if (merged != UINT32_MAX) { lmb_n[i] = merged; w_node[merged] = std::max(w_node[merged], w); }
    else { lmb_n[i] = static_cast<uint32_t>(p_now.size()); p_init.push_back(p); p_now.push_back(p); w_node.push_back(w); }
  }

  const size_t nn = p_now.size();
  std::vector<uint64_t> edges;
  auto gather = [&](const ProceduralBoneMesh& m, const std::vector<uint32_t>& mp_i) {
    const size_t nv = mp_i.size();
    for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
      const uint32_t ia = m.indices[t], ib = m.indices[t+1u], ic = m.indices[t+2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t a = mp_i[ia], b = mp_i[ib], c = mp_i[ic];
      if (w_node[a] <= 1e-3f && w_node[b] <= 1e-3f && w_node[c] <= 1e-3f) continue;
      if (a != b) edges.push_back(edge_key(a, b));
      if (b != c) edges.push_back(edge_key(b, c));
      if (c != a) edges.push_back(edge_key(c, a));
    }
  };
  gather(*skin_tor, tor_n); gather(*skin_lmb, lmb_n);
  if (edges.empty()) return rep;
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  std::vector<uint32_t> deg(nn, 0u), off(nn + 1u, 0u);
  for (uint64_t ek : edges) { ++deg[static_cast<uint32_t>(ek >> 32u)]; ++deg[static_cast<uint32_t>(ek & 0xFFFFFFFFu)]; }
  for (size_t i = 0u; i < nn; ++i) off[i + 1u] = off[i] + deg[i];
  std::vector<uint32_t> adj(off[nn]), cur = off;
  for (uint64_t ek : edges) {
    const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    adj[cur[u]++] = v; adj[cur[v]++] = u;
  }
  for (int it = 0; it < 8; ++it) {
    const float lam = ((it & 1) == 0) ? 0.48f : -0.44f;
    std::vector<V3> nxt = p_now;
    bs::parallel_for_range(0u, nn, [&](size_t vb, size_t ve) {
      for (size_t u = vb; u < ve; ++u) {
        if (w_node[u] <= 1e-3f || off[u] >= off[u + 1u]) continue;
        V3 avg{}; float ws = 0.0f;
        for (uint32_t k = off[u]; k < off[u + 1u]; ++k) {
          const float w = 1.0f / (len3(sub3(p_now[adj[k]], p_now[u])) + 0.004f);
          avg = add3(avg, mul3(p_now[adj[k]], w)); ws += w;
        }
        if (ws > 1e-6f) nxt[u] = add3(p_now[u], mul3(sub3(mul3(avg, 1.0f / ws), p_now[u]), lam * w_node[u]));
      }
    }, 256u);
    p_now.swap(nxt);
  }
  auto wb = [&](ProceduralBoneMesh* m, ProceduralBoneMesh* sat, const std::vector<uint32_t>& mp_i) {
    const bool ssat = (sat != nullptr && sat->positions.size() == m->positions.size());
    for (size_t i = 0u; i < mp_i.size(); ++i) {
      const uint32_t nid = mp_i[i];
      if (w_node[nid] <= 1e-3f) continue;
      V3 d = sub3(p_now[nid], p_init[nid]);
      const float dl = len3(d), cap = 0.016f * hs * w_node[nid];
      if (dl > cap && dl > 1e-7f) d = mul3(d, cap / dl);
      if (dot3(d, d) > 1e-12f) {
        m->positions[i*3u] = p_init[nid].x + d.x; m->positions[i*3u+1u] = p_init[nid].y + d.y; m->positions[i*3u+2u] = p_init[nid].z + d.z;
        if (ssat) { sat->positions[i*3u] += d.x; sat->positions[i*3u+1u] += d.y; sat->positions[i*3u+2u] += d.z; }
        rep.max_disp_mm = std::max(rep.max_disp_mm, std::min(dl, cap) * 1000.0f);
      }
    }
  };
  wb(skin_tor, sat_tor, tor_n); wb(skin_lmb, sat_lmb, lmb_n);
  return rep;
}

/// Quantitative audit measuring dihedral crease sharpness across the anterior inguinal hip fold.
[[nodiscard]] inline HipCreaseSharpnessAudit audit_anterior_inguinal_crease_sharpness(
    const ProceduralSkeleton& skel, const SkeletonRig& rig,
    const std::array<std::array<float, 16>, kRigJointCount>& jmats, float floor_shift_y) {
  using namespace hip_crease_detail;
  HipCreaseSharpnessAudit aud{};
  const ProceduralBoneMesh *tor = nullptr, *lmb = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") tor = &p;
    else if (p.name == "Skin_IntegumentLimbs") lmb = &p;
  }
  if (!tor || !lmb) return aud;
  const float hs = std::clamp((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.355f, 0.72f, 1.35f);
  const auto& mp = jmats[0];
  const V3 pel_up = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 pel_fwd = norm3({mp[8], mp[9], mp[10]}, {0.0f, 0.0f, 1.0f});
  const V3 pel_left = norm3({mp[0], mp[1], mp[2]}, {1.0f, 0.0f, 0.0f});
  const V3 p_pel_w = xform_pt(mp, rig.joints[0].pivot[0], rig.joints[0].pivot[1], rig.joints[0].pivot[2], floor_shift_y);
  const V3 p_hl = xform_pt(mp, rig.joints[14].pivot[0], rig.joints[14].pivot[1], rig.joints[14].pivot[2], floor_shift_y);
  const V3 p_hr = xform_pt(mp, rig.joints[15].pivot[0], rig.joints[15].pivot[1], rig.joints[15].pivot[2], floor_shift_y);
  std::vector<float> angs;
  auto scan = [&](const ProceduralBoneMesh& m) {
    const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
    std::vector<V3> tn(nt);
    std::unordered_map<uint64_t, uint32_t> first;
    first.reserve(nt * 2u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t*3u], i1 = m.indices[t*3u+1u], i2 = m.indices[t*3u+2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 a{m.positions[i0*3u], m.positions[i0*3u+1u], m.positions[i0*3u+2u]};
      const V3 b{m.positions[i1*3u], m.positions[i1*3u+1u], m.positions[i1*3u+2u]};
      const V3 c{m.positions[i2*3u], m.positions[i2*3u+1u], m.positions[i2*3u+2u]};
      tn[t] = norm3(cross3(sub3(b, a), sub3(c, a)));
      const V3 ctr = mul3(add3(a, add3(b, c)), 1.0f / 3.0f);
      const float xl = dot3(sub3(ctr, p_pel_w), pel_left);
      if (std::fabs(xl) < 0.040f * hs || std::fabs(xl) > 0.165f * hs) continue;
      const V3 rel = sub3(ctr, (xl >= 0.0f) ? p_hl : p_hr);
      const float df = dot3(rel, pel_fwd), du = dot3(rel, pel_up);
      if (df < 0.045f * hs || df > 0.165f * hs || du < -0.055f * hs || du > 0.075f * hs) continue;
      for (uint64_t ek : {edge_key(i0, i1), edge_key(i1, i2), edge_key(i2, i0)}) {
        auto it = first.find(ek);
        if (it == first.end()) first.emplace(ek, static_cast<uint32_t>(t));
        else {
          const float deg = std::acos(std::clamp(dot3(tn[it->second], tn[t]), -1.0f, 1.0f)) * (180.0f / 3.14159265f);
          angs.push_back(deg);
          if (deg > 55.0f) ++aud.sharp_step_edges;
        }
      }
    }
  };
  scan(*tor); scan(*lmb);
  aud.edges_sampled = angs.size();
  if (!angs.empty()) {
    std::sort(angs.begin(), angs.end());
    aud.max_anterior_dihedral_deg = angs.back();
    aud.p95_anterior_dihedral_deg = angs[static_cast<size_t>(0.95f * static_cast<float>(angs.size() - 1u))];
  }
  return aud;
}

}  // namespace bs::anatomy
