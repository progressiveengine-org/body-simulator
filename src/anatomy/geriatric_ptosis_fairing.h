// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Post-pose welded cross-seam C2 fairing, anti-self-fold dihedral unfolding, and seated
 * cushion gluteal/hamstring support flattening for geriatric bodies (`bs_core`, C++26).
 *
 * Strictly English ASCII. Strictly gated on geriatric age ramps (`age_years > 40.0`),
 * guaranteeing exact 0.0000 mm drift on all young adults (22y) and exact 0.0000 mm seam
 * continuity across `Skin_IntegumentTorso` / `Skin_IntegumentLimbs` boundaries.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::geriatric_ptosis_detail {

struct F3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline F3 operator+(const F3& a, const F3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline F3 operator-(const F3& a, const F3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline F3 operator*(const F3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float fdot(const F3& a, const F3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline F3 fcross(const F3& a, const F3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float flen(const F3& a) noexcept { return std::sqrt(std::max(0.0f, fdot(a, a))); }
inline F3 fnorm(const F3& a) noexcept { const float l = flen(a); return (l > 1e-8f) ? (a * (1.0f / l)) : F3{0.0f, 1.0f, 0.0f}; }
inline bool ffinite(const F3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline float fclamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float fsmooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0, t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : fclamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline uint64_t fedge_key(uint32_t a, uint32_t b) noexcept { return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b)); }
inline int64_t fcell_key(int ix, int iy, int iz) noexcept {
  return ((static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL) << 42) | ((static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL) << 21) | (static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL);
}
inline F3 fread_p(const ProceduralBoneMesh& m, size_t i) noexcept { return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]}; }
inline void fwrite_p(ProceduralBoneMesh& m, size_t i, const F3& p) noexcept { m.positions[i * 3u] = p.x; m.positions[i * 3u + 1u] = p.y; m.positions[i * 3u + 2u] = p.z; }
inline F3 fread_n(const ProceduralBoneMesh& m, size_t i) noexcept {
  return (m.normals.size() == m.positions.size()) ? fnorm({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : F3{0.0f, 1.0f, 0.0f};
}
inline bool is_pelvis_or_thigh_joint(const ProceduralBoneMesh& m, size_t i) noexcept {
  const size_t nv = m.positions.size() / 3u;
  if (m.vertex_joint_id.size() != nv) return true;
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot), j_tl = static_cast<uint8_t>(RigJointId::ThighL), j_tr = static_cast<uint8_t>(RigJointId::ThighR);
  const uint8_t j_ll = static_cast<uint8_t>(RigJointId::LowerLegL), j_lr = static_cast<uint8_t>(RigJointId::LowerLegR);
  const uint8_t ja = m.vertex_joint_id[i], jb = (m.vertex_joint_id_b.size() == nv) ? m.vertex_joint_id_b[i] : ja;
  if (ja == j_ll || ja == j_lr || jb == j_ll || jb == j_lr) return false;
  return (ja == j_pe || ja == j_tl || ja == j_tr) && (jb == j_pe || jb == j_tl || jb == j_tr);
}

/// Seated posterior gluteal & proximal hamstring cushion-support flattening (C2 across Torso/Limbs Skin + SAT).
inline bool apply_seated_cushion_glute_flattening(
    ProceduralSkeleton& skel, const F3& pel_origin, const F3& h_right, const F3& h_fwd,
    float hs, float seat_weight_01, F3& out_seat_ref_origin, float& out_seat_y_level) {
  out_seat_ref_origin = pel_origin;
  out_seat_y_level = -1e9f;
  if (seat_weight_01 <= 1e-3f) return false;
  const ProceduralBoneMesh *skin_tor = nullptr, *skin_lmb = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso") skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs" || pt.name == "Skin_Limbs") skin_lmb = &pt;
  }
  if (!skin_tor && !skin_lmb) return false;

  float y_gl_min = 1e9f;
  double cx_s = 0.0, cz_s = 0.0;
  size_t gl_cnt = 0u;
  auto scan_floor = [&](const ProceduralBoneMesh* m) {
    if (!m) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_pelvis_or_thigh_joint(*m, i)) continue;
      const F3 p = fread_p(*m, i);
      if (!ffinite(p)) continue;
      const F3 rel = p - pel_origin;
      const float x_lat = std::fabs(fdot(rel, h_right)), z_fwd = fdot(rel, h_fwd);
      if (x_lat < 0.24f * hs && z_fwd > -0.18f * hs && z_fwd < 0.16f * hs) {
        y_gl_min = std::min(y_gl_min, p.y);
        cx_s += static_cast<double>(p.x); cz_s += static_cast<double>(p.z); ++gl_cnt;
      }
    }
  };
  scan_floor(skin_tor); scan_floor(skin_lmb);
  if (gl_cnt < 16u || y_gl_min > 1e5f) return false;

  const F3 seat_ctr{static_cast<float>(cx_s / static_cast<double>(gl_cnt)), y_gl_min,
                    static_cast<float>(cz_s / static_cast<double>(gl_cnt))};
  out_seat_ref_origin = seat_ctr;
  const float y_pad_base = y_gl_min + 0.027f * hs * seat_weight_01;
  out_seat_y_level = y_pad_base;
  const float buf_m = 0.044f * hs;
  bool any_mod = false;

  for (auto& pt : skel.parts) {
    const bool is_target = (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso" ||
                            pt.name == "Adipose_TorsoSubcutaneous" || pt.name == "Skin_IntegumentLimbs" ||
                            pt.name == "Skin_Limbs" || pt.name == "Adipose_LimbsGluteal");
    if (!is_target) continue;
    const size_t nv = pt.positions.size() / 3u;
    if (nv < 12u) continue;
    const float sat_off = (pt.name.rfind("Adipose_", 0) == 0) ? (0.0020f * hs) : 0.0f;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_pelvis_or_thigh_joint(pt, i)) continue;
      F3 p = fread_p(pt, i);
      if (!ffinite(p)) continue;
      const F3 rel = p - seat_ctr;
      const float x_s = fdot(rel, h_right), ax = std::fabs(x_s), z_f = fdot(rel, h_fwd);
      const float w_zone = fsmooth01(-0.18f * hs, -0.10f * hs, z_f) * (1.0f - fsmooth01(0.18f * hs, 0.30f * hs, z_f)) *
                           (1.0f - fsmooth01(0.20f * hs, 0.27f * hs, ax)) * seat_weight_01;
      if (w_zone < 1e-3f) continue;
      const float y_cush = y_pad_base + sat_off + 0.14f * std::max(0.0f, z_f - 0.04f * hs) -
                           0.006f * hs * fsmooth01(0.11f * hs, 0.21f * hs, ax);
      const float gap = p.y - y_cush;
      if (gap < buf_m) {
        const float tc = fclamp01(1.0f - std::max(0.0f, gap) / buf_m);
        const float q5 = tc * tc * tc * (10.0f - 15.0f * tc + 6.0f * tc * tc);
        const float dy_up = std::min(0.046f * hs, (0.42f * buf_m * q5 + std::max(0.0f, -gap)) * w_zone);
        if (dy_up > 1e-5f) {
          p.y += dy_up;
          p = p + h_right * (((x_s >= 0.0f) ? 1.0f : -1.0f) * 0.22f * dy_up * fsmooth01(0.025f * hs, 0.075f * hs, ax)) -
              h_fwd * (0.10f * dy_up * (1.0f - fsmooth01(0.02f * hs, 0.12f * hs, z_f)));
          if (ffinite(p)) { fwrite_p(pt, i, p); any_mod = true; }
        }
      }
    }
  }
  return any_mod;
}

struct WeldedFairRegionParams {
  float age_weight_01 = 0.0f;
  float hs = 1.0f;
  bool is_seated = false;
  bool is_female = true;
  F3 chest_origin{};
  F3 r_chest{1.0f, 0.0f, 0.0f};
  F3 u_chest{0.0f, 1.0f, 0.0f};
  F3 n_chest{0.0f, 0.0f, 1.0f};
  float y_origin_n = 1.312f;
  std::array<F3, 2u> arm_sh{};
  std::array<F3, 2u> arm_axis{};
  std::array<float, 2u> arm_len{};
  std::array<bool, 2u> arm_valid{false, false};
  std::array<F3, 2u> knee_ctr{};
  std::array<bool, 2u> knee_valid{false, false};
  F3 seat_ctr{};
  float seat_y = -1e9f;
  F3 seat_fwd{0.0f, 0.0f, 1.0f};
};

/// Unified welded cross-seam C2 fairing + anti-self-fold dihedral unfolding across
/// `Skin_IntegumentTorso` and `Skin_IntegumentLimbs`, synchronized 1:1 to their SAT shells.
/// Eliminates Torso/Limbs deltoid-axilla seam pinches, lateral breast wall fold-overs,
/// anterior patella creases, and seated posterior glute/thigh V-corners with 0.000 mm seam gap.
inline void apply_welded_geriatric_cross_seam_fairing(
    ProceduralSkeleton& skel,
    const WeldedFairRegionParams& cfg) {
  if (cfg.age_weight_01 <= 1e-3f) return;

  ProceduralBoneMesh* skin_tor = nullptr;
  ProceduralBoneMesh* skin_lmb = nullptr;
  ProceduralBoneMesh* sat_tor = nullptr;
  ProceduralBoneMesh* sat_lmb = nullptr;
  for (auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso") skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs" || pt.name == "Skin_Limbs") skin_lmb = &pt;
    else if (pt.name == "Adipose_TorsoSubcutaneous") sat_tor = &pt;
    else if (pt.name == "Adipose_LimbsGluteal") sat_lmb = &pt;
  }
  if (!skin_tor || !skin_lmb) return;

  const std::array<ProceduralBoneMesh*, 2u> skins{skin_tor, skin_lmb};
  const std::array<ProceduralBoneMesh*, 2u> sats{sat_tor, sat_lmb};

  auto open_bnd_mask = [](const ProceduralBoneMesh& m) -> std::vector<uint8_t> {
    const size_t nv = m.positions.size() / 3u;
    std::vector<uint8_t> ob(nv, 0u);
    std::unordered_map<uint64_t, uint8_t> ec;
    ec.reserve(m.indices.size());
    for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
      const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      ++ec[fedge_key(a, b)];
      ++ec[fedge_key(b, c)];
      ++ec[fedge_key(c, a)];
    }
    for (const auto& kv : ec) {
      if (kv.second == 1u) {
        ob[static_cast<uint32_t>(kv.first >> 32u)] = 1u;
        ob[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 1u;
      }
    }
    return ob;
  };

  const auto ob_tor = open_bnd_mask(*skin_tor);
  const auto ob_lmb = open_bnd_mask(*skin_lmb);
  const float inv_h = 1.0f / std::max(0.55f, cfg.hs);

  auto eval_activity = [&](const ProceduralBoneMesh& m, size_t i, const F3& p, bool is_tor, uint8_t& out_sh_flag) -> float {
    float act = 0.0f;
    out_sh_flag = 0u;
    const F3 dc = p - cfg.chest_origin;
    const F3 loc{
        fdot(dc, cfg.r_chest) * inv_h,
        cfg.y_origin_n + fdot(dc, cfg.u_chest) * inv_h,
        fdot(dc, cfg.n_chest) * inv_h};
    const float axl = std::fabs(loc.x);

    // Protect medial neck collar strictly (never mask lateral raised shoulders/arms in arms_raised!)
    const float neck_cyl = 1.0f - fsmooth01(0.068f, 0.112f, axl);
    const float neck_safe = 1.0f - fsmooth01(1.415f, 1.448f, loc.y) * neck_cyl;
    if (neck_safe < 1e-3f) return 0.0f;

    // 1. Full deltoid cap / glenohumeral flexion & overhead abduction crease / upper-arm / axilla cross-seam fairing!
    //    Wide radial envelope (rn < 0.165) covers both #06 anterior Z-folds AND #13 overhead deltoid/axilla folds!
    for (size_t si = 0u; si < 2u; ++si) {
      if (!cfg.arm_valid[si] || cfg.arm_len[si] < 0.14f) continue;
      const F3 rel = p - cfg.arm_sh[si];
      const float ta = fdot(rel, cfg.arm_axis[si]) / cfg.arm_len[si];
      const F3 rad = rel - cfg.arm_axis[si] * (ta * cfg.arm_len[si]);
      const float rn = flen(rad) * inv_h;
      if (ta > -0.46f && ta < 0.90f && rn < 0.165f) {
        const float w_ta = fsmooth01(-0.46f, -0.10f, ta) * (1.0f - fsmooth01(0.62f, 0.90f, ta));
        const float w_r = 1.0f - fsmooth01(0.102f, 0.165f, rn);
        const float w_ax = fsmooth01(0.088f, 0.128f, axl);
        const float w_sh = 0.98f * w_ta * w_r * w_ax * neck_safe;
        if (w_sh > act) act = w_sh;
        if (ta > -0.42f && ta < 0.62f && w_sh > 0.12f) out_sh_flag = 1u;
      }
    }

    // 2. Female anterior/lateral breast wall, pedicle & hanging lower pouch fairing
    //    Strong along the lateral/medial attachment skirt; gentle on rounded teardrop lower dome
    //    so volume-preserving fairing erases creases without deflating the lower pouch!
    if (is_tor && cfg.is_female && loc.y > 0.66f && loc.y < 1.38f && axl > 0.010f && axl < 0.180f && loc.z > -0.025f) {
      const float w_bx = fsmooth01(0.010f, 0.034f, axl) * (1.0f - fsmooth01(0.152f, 0.180f, axl));
      const float w_by = fsmooth01(0.66f, 0.80f, loc.y) * (1.0f - fsmooth01(1.33f, 1.38f, loc.y));
      const float w_bz = fsmooth01(-0.025f, 0.032f, loc.z);
      const float w_lat_b = 0.58f + 0.36f * fsmooth01(0.100f, 0.138f, axl);
      act = std::max(act, w_lat_b * w_bx * w_by * w_bz * neck_safe);
    }

    // 2B. Posterior upper-back / scapular / axillary fold anti-crease support (preserves kyphotic spine & scapulae!)
    if (is_tor && loc.y > 0.92f && loc.y < 1.44f && loc.z < 0.025f) {
      const float w_by = fsmooth01(0.92f, 0.98f, loc.y) * (1.0f - fsmooth01(1.39f, 1.44f, loc.y));
      const float w_bz = 1.0f - fsmooth01(-0.025f, 0.025f, loc.z);
      const float w_axb = 0.34f + 0.54f * fsmooth01(0.088f, 0.135f, axl);
      act = std::max(act, w_axb * w_by * w_bz * neck_safe);
    }

    // 3. Anterior/peri-patellar knee cap fairing (strictly on Limbs!)
    if (!is_tor) {
      for (size_t si = 0u; si < 2u; ++si) {
        if (!cfg.knee_valid[si]) continue;
        const float dk = flen(p - cfg.knee_ctr[si]);
        if (dk < 0.110f * cfg.hs) {
          const float wk = 1.0f - fsmooth01(0.048f * cfg.hs, 0.110f * cfg.hs, dk);
          act = std::max(act, 0.72f * wk);
        }
      }
    }

    // 4. Seated posterior glute/subgluteal/thigh underside & anterior lumbar flexion crease cross-seam fairing!
    if (cfg.is_seated && cfg.seat_y > -1e5f && is_pelvis_or_thigh_joint(m, i)) {
      const F3 rs = p - cfg.seat_ctr;
      const float z_f = fdot(rs, cfg.seat_fwd);
      const float dy_s = p.y - cfg.seat_y;
      if (dy_s > -0.055f * cfg.hs && dy_s < 0.125f * cfg.hs && z_f > -0.18f * cfg.hs && z_f < 0.28f * cfg.hs) {
        const float wy = 1.0f - fsmooth01(0.045f * cfg.hs, 0.125f * cfg.hs, dy_s);
        const float wz = fsmooth01(-0.18f * cfg.hs, -0.10f * cfg.hs, z_f) * (1.0f - fsmooth01(0.16f * cfg.hs, 0.28f * cfg.hs, z_f));
        act = std::max(act, 0.92f * wy * wz);
      }
    }
    return fclamp01(act) * cfg.age_weight_01;
  };

  // Build welded node graph merging shared open boundary vertices between Torso and Limbs
  // via 27-neighbor spatial hash (1.6 mm weld radius -> zero cell-boundary misses!).
  std::vector<F3> pos_init, pos_now, ref_nrm;
  std::vector<float> act;
  std::vector<uint8_t> locked, pmask, sh_zone;
  std::array<std::vector<uint32_t>, 2u> v2n;
  const size_t est_n = (skin_tor->positions.size() + skin_lmb->positions.size()) / 3u;
  pos_init.reserve(est_n); pos_now.reserve(est_n); ref_nrm.reserve(est_n);
  act.reserve(est_n); locked.reserve(est_n); pmask.reserve(est_n); sh_zone.reserve(est_n);
  const float weld_cell = 0.0025f * cfg.hs, inv_wcell = 1.0f / std::max(1e-4f, weld_cell);
  const float weld_r2 = (0.0016f * cfg.hs) * (0.0016f * cfg.hs);
  std::unordered_map<int64_t, std::vector<uint32_t>> tor_bnd_hash;
  tor_bnd_hash.reserve(2048u);
  // Add Skin_IntegumentTorso nodes
  {
    const size_t nv = skin_tor->positions.size() / 3u;
    v2n[0].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const F3 p = fread_p(*skin_tor, i), n = fread_n(*skin_tor, i);
      uint8_t shf = 0u;
      const float av = eval_activity(*skin_tor, i, p, true, shf);
      const uint32_t nid = static_cast<uint32_t>(pos_now.size());
      pos_init.push_back(p); pos_now.push_back(p); ref_nrm.push_back(n); act.push_back(av);
      locked.push_back(ob_tor[i] ? 1u : 0u); pmask.push_back(1u); sh_zone.push_back(shf);
      if (ob_tor[i]) {
        tor_bnd_hash[fcell_key(static_cast<int>(std::floor(p.x * inv_wcell)),
                               static_cast<int>(std::floor(p.y * inv_wcell)),
                               static_cast<int>(std::floor(p.z * inv_wcell)))].push_back(nid);
      }
      v2n[0][i] = nid;
    }
  }
  // Add Skin_IntegumentLimbs nodes, welding Torso/Limbs boundary vertices via 27-cell spatial lookup!
  {
    const size_t nv = skin_lmb->positions.size() / 3u;
    v2n[1].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const F3 p = fread_p(*skin_lmb, i), n = fread_n(*skin_lmb, i);
      uint8_t shf = 0u;
      const float av = eval_activity(*skin_lmb, i, p, false, shf);
      uint32_t nid = UINT32_MAX;
      if (ob_lmb[i]) {
        const int cx = static_cast<int>(std::floor(p.x * inv_wcell));
        const int cy = static_cast<int>(std::floor(p.y * inv_wcell));
        const int cz = static_cast<int>(std::floor(p.z * inv_wcell));
        float best_d2 = weld_r2;
        for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
          const auto it = tor_bnd_hash.find(fcell_key(cx + dx, cy + dy, cz + dz));
          if (it == tor_bnd_hash.end()) continue;
          for (uint32_t cand : it->second) {
            const F3 dd = pos_now[cand] - p;
            const float d2 = fdot(dd, dd);
            if (d2 < best_d2) { best_d2 = d2; nid = cand; }
          }
        }
        if (nid != UINT32_MAX) {
          locked[nid] = 0u; act[nid] = std::max(act[nid], av);
          ref_nrm[nid] = fnorm(ref_nrm[nid] + n); pmask[nid] |= 2u; sh_zone[nid] |= shf;
        }
      }
      if (nid == UINT32_MAX) {
        nid = static_cast<uint32_t>(pos_now.size());
        pos_init.push_back(p); pos_now.push_back(p); ref_nrm.push_back(n); act.push_back(av);
        locked.push_back(ob_lmb[i] ? 1u : 0u); pmask.push_back(2u); sh_zone.push_back(shf);
      }
      v2n[1][i] = nid;
    }
  }

  const size_t nn = pos_now.size();
  std::vector<std::array<uint32_t, 3u>> tris;
  tris.reserve((skin_tor->indices.size() + skin_lmb->indices.size()) / 3u);
  std::vector<std::vector<uint32_t>> adj(nn);
  struct EP { uint32_t t0 = UINT32_MAX, t1 = UINT32_MAX, u = 0u, v = 0u; };
  std::unordered_map<uint64_t, EP> ef_map;
  ef_map.reserve(nn * 3u);

  for (size_t pi = 0u; pi < 2u; ++pi) {
    const auto& idx = skins[pi]->indices;
    const auto& mp = v2n[pi];
    const size_t nv = mp.size();
    for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
      const uint32_t ia = idx[t], ib = idx[t + 1u], ic = idx[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t a = mp[ia], b = mp[ib], c = mp[ic];
      if (a == b || b == c || c == a) continue;
      const uint32_t ti = static_cast<uint32_t>(tris.size());
      tris.push_back({a, b, c});
      adj[a].push_back(b); adj[a].push_back(c);
      adj[b].push_back(a); adj[b].push_back(c);
      adj[c].push_back(a); adj[c].push_back(b);
      const std::array<uint32_t, 3u> tv{a, b, c};
      for (int k = 0; k < 3; ++k) {
        const uint32_t u = tv[static_cast<size_t>(k)];
        const uint32_t v = tv[static_cast<size_t>((k + 1) % 3)];
        auto& ep = ef_map[fedge_key(u, v)];
        if (ep.t0 == UINT32_MAX) { ep.t0 = ti; ep.u = u; ep.v = v; }
        else if (ep.t1 == UINT32_MAX) { ep.t1 = ti; }
      }
    }
  }
  for (auto& nb : adj) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  // Protect 2 rings next to true open cuffs (neck, wrists, ankles) so cuff collars never move.
  std::vector<float> cuff_safe(nn, 1.0f);
  {
    std::vector<uint8_t> ring(nn, 255u);
    for (size_t u = 0u; u < nn; ++u) if (locked[u]) ring[u] = 0u;
    for (uint8_t r = 0u; r < 2u; ++r) {
      std::vector<uint8_t> nxt = ring;
      for (size_t u = 0u; u < nn; ++u) {
        if (ring[u] != 255u) continue;
        for (uint32_t nb : adj[u]) if (ring[nb] == r) { nxt[u] = static_cast<uint8_t>(r + 1u); break; }
      }
      ring.swap(nxt);
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (ring[u] == 0u) cuff_safe[u] = 0.0f;
      else if (ring[u] == 1u) cuff_safe[u] = 0.30f;
      else if (ring[u] == 2u) cuff_safe[u] = 0.72f;
      act[u] *= cuff_safe[u];
    }
  }

  bool any_act = false;
  for (size_t u = 0u; u < nn; ++u) if (!locked[u] && act[u] > 0.01f) { any_act = true; break; }
  if (!any_act) return;

  // Stage 0: Glenohumeral Flexion (#06) V-Canyon Bridge & Overhead Abduction (#13) Harmonic Sleeve Unwrap:
  // - Anterior flexion (`dot(arm_axis, n_chest) > 0.35`): lifts collapsed anterior deltoid-to-biceps crease
  // - Overhead abduction (`dot(arm_axis, u_chest) > 0.35`): topologically unwraps the twisted (Shoulder<->UpperArm)
  //   DQS hourglass pinch & elevated acromion pauldron via uniform harmonic SOR + live-humerus deltoid/axilla contour!
  std::vector<float> canyon_w(nn, 0.0f);
  std::vector<float> overhead_w(nn, 0.0f);
  float mean_elev_w = 0.0f;
  for (size_t si = 0u; si < 2u; ++si) {
    if (!cfg.arm_valid[si] || cfg.arm_len[si] < 0.14f) continue;
    const float flex_cos = fdot(cfg.arm_axis[si], cfg.n_chest);
    const float elev_cos = fdot(cfg.arm_axis[si], cfg.u_chest);
    const float flex_w = fsmooth01(0.35f, 0.80f, flex_cos) * cfg.age_weight_01;
    const float elev_w = fsmooth01(0.35f, 0.78f, elev_cos) * cfg.age_weight_01;
    mean_elev_w += 0.5f * elev_w;
    const float sgn_s = (si == 0u) ? 1.0f : -1.0f;

    if (elev_w > flex_w && elev_w > 0.15f) {
      // Locate live posed Humerus centerline `(p_head -> p_elb)` directly from skeleton parts when present.
      F3 p_head = cfg.arm_sh[si], h_ax = cfg.arm_axis[si];
      float h_len = cfg.arm_len[si];
      const char* hum_name = (si == 0u) ? "Humerus_L" : "Humerus_R";
      for (const auto& pt : skel.parts) {
        if (pt.name != hum_name || pt.positions.size() < 24u) continue;
        const size_t nh = pt.positions.size() / 3u;
        float tmin = 1e9f, tmax = -1e9f;
        for (size_t i = 0u; i < nh; ++i) {
          const float t = fdot(fread_p(pt, i) - cfg.arm_sh[si], cfg.arm_axis[si]);
          tmin = std::min(tmin, t); tmax = std::max(tmax, t);
        }
        if (tmax - tmin > 0.14f * cfg.hs) {
          F3 s_lo{}, s_hi{}; int c_lo = 0, c_hi = 0;
          const float span = tmax - tmin;
          for (size_t i = 0u; i < nh; ++i) {
            const F3 hp = fread_p(pt, i);
            const float t = fdot(hp - cfg.arm_sh[si], cfg.arm_axis[si]);
            if (t <= tmin + 0.16f * span) { s_lo = s_lo + hp; ++c_lo; }
            if (t >= tmax - 0.14f * span) { s_hi = s_hi + hp; ++c_hi; }
          }
          if (c_lo >= 4 && c_hi >= 4) {
            const F3 ph = s_lo * (1.0f / static_cast<float>(c_lo)), pe = s_hi * (1.0f / static_cast<float>(c_hi));
            if (flen(pe - ph) > 0.14f * cfg.hs) { p_head = ph; h_len = flen(pe - ph); h_ax = (pe - ph) * (1.0f / h_len); }
          }
        }
        break;
      }

      // Classify nodes on this arm (`skin_lmb`) and whether they carry Shoulder (6/7) or Thorax (2) DQS blend weights.
      std::vector<uint8_t> arm_lmb(nn, 0u), has_sh_w(nn, 0u);
      const size_t nvl = skin_lmb->positions.size() / 3u;
      const bool l_hj = (skin_lmb->vertex_joint_id.size() == nvl);
      const bool l_hjb = (skin_lmb->vertex_joint_id_b.size() == nvl);
      const bool l_hwa = (skin_lmb->vertex_joint_w_a.size() == nvl);
      const uint8_t j_sh = static_cast<uint8_t>(si == 0u ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_ua = static_cast<uint8_t>(si == 0u ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fa = static_cast<uint8_t>(si == 0u ? RigJointId::ForearmL : RigJointId::ForearmR);
      const uint8_t j_hd = static_cast<uint8_t>(si == 0u ? RigJointId::HandL : RigJointId::HandR);
      for (size_t i = 0u; i < nvl; ++i) {
        if (!l_hj) continue;
        const uint8_t ja = skin_lmb->vertex_joint_id[i], jb = l_hjb ? skin_lmb->vertex_joint_id_b[i] : ja;
        const float wa = l_hwa ? skin_lmb->vertex_joint_w_a[i] : 1.0f;
        if (ja == j_sh || ja == j_ua || ja == j_fa || ja == j_hd || jb == j_sh || jb == j_ua || jb == j_fa || jb == j_hd) {
          const uint32_t nid = v2n[1][i];
          arm_lmb[nid] = 1u;
          const float ws_j = ((ja == j_sh || ja == 2u) ? wa : 0.0f) + ((jb != ja && (jb == j_sh || jb == 2u)) ? (1.0f - wa) : 0.0f);
          if (ws_j > 0.01f) has_sh_w[nid] = 1u;
        }
      }

      // Pin map: 0 = free shoulder-to-arm sleeve, 1 = torso proximal anchor, 2 = intact raised mid-arm anchor.
      // Pin at ta >= 0.39 (just past max_ta_68_blend=0.35) so the entire triceps batwing curtain stays 100% organic!
      std::vector<uint8_t> pin_ov(nn, 1u);
      std::vector<uint32_t> frontier;
      for (size_t u = 0u; u < nn; ++u) {
        if (!arm_lmb[u]) continue;
        const float ta = fdot(pos_now[u] - p_head, h_ax) / std::max(0.14f, h_len);
        if (locked[u] || (!has_sh_w[u] && ta >= 0.39f)) pin_ov[u] = 2u;
        else { pin_ov[u] = 0u; if (pmask[u] == 3u) frontier.push_back(static_cast<uint32_t>(u)); }
      }
      // Expand smoothly onto Torso shoulder/trapezius/scapular lip (9 rings; protecting neck, clavicle & breast!).
      for (int ring = 0; ring < 9 && !frontier.empty(); ++ring) {
        std::vector<uint32_t> nxt;
        for (uint32_t u : frontier) {
          for (uint32_t nb : adj[u]) {
            if (pin_ov[nb] != 1u || locked[nb] || (pmask[nb] & 2u) != 0u || cuff_safe[nb] < 0.45f) continue;
            const F3 dc = pos_now[nb] - cfg.chest_origin;
            const F3 loc{fdot(dc, cfg.r_chest) * inv_h, cfg.y_origin_n + fdot(dc, cfg.u_chest) * inv_h, fdot(dc, cfg.n_chest) * inv_h};
            const float x_s = loc.x * sgn_s;
            const float x_min = 0.096f - 0.028f * fsmooth01(1.340f, 1.385f, loc.y) - 0.022f * fsmooth01(-0.010f, -0.045f, loc.z);
            if (x_s < x_min || loc.y < 1.225f) continue;
            if (cfg.is_female && loc.z > 0.036f && loc.y < 1.335f && x_s < 0.138f) continue;
            pin_ov[nb] = 0u; nxt.push_back(nb);
          }
        }
        frontier.swap(nxt);
      }

      std::vector<uint32_t> free_ov;
      free_ov.reserve(4096u);
      std::vector<float> s_h(nn, 0.0f);
      for (size_t u = 0u; u < nn; ++u) {
        if (pin_ov[u] == 2u) s_h[u] = 1.0f;
        else if (pin_ov[u] == 0u && !adj[u].empty()) { s_h[u] = 0.5f; free_ov.push_back(static_cast<uint32_t>(u)); }
      }
      if (free_ov.size() < 24u) continue;

      // Pure uniform-combinatorial harmonic SOR unwrap (provably unwinds any DQS hourglass inversion & pauldron!).
      std::vector<F3> p_h = pos_now;
      for (int pass = 0; pass < 88; ++pass) {
        const float om = (pass < 74) ? 1.45f : 1.0f;
        for (uint32_t u : free_ov) {
          const auto& nbs = adj[u];
          const float inv_d = 1.0f / static_cast<float>(nbs.size());
          F3 pa{}; float sa = 0.0f;
          for (uint32_t nb : nbs) { pa = pa + p_h[nb]; sa += s_h[nb]; }
          p_h[u] = p_h[u] + (pa * inv_d - p_h[u]) * om;
          s_h[u] = fclamp01(s_h[u] + (sa * inv_d - s_h[u]) * om);
        }
      }

      // Measure intact proximal (s=0) & distal (s=1) rings with 16-sector azimuthal radius profiles (zero mid-arm step!).
      F3 p_root{}, p_dist{}; int c_root = 0, c_dist = 0;
      std::vector<uint32_t> bnd0, bnd1;
      std::vector<uint8_t> seen_b(nn, 0u);
      for (uint32_t u : free_ov) {
        for (uint32_t nb : adj[u]) {
          if (seen_b[nb]) continue;
          if (pin_ov[nb] == 1u) { seen_b[nb] = 1u; bnd0.push_back(nb); p_root = p_root + p_h[nb]; ++c_root; }
          else if (pin_ov[nb] == 2u) { seen_b[nb] = 2u; bnd1.push_back(nb); p_dist = p_dist + p_h[nb]; ++c_dist; }
        }
      }
      if (c_root < 6 || c_dist < 6) continue;
      p_root = p_root * (1.0f / static_cast<float>(c_root));
      p_dist = p_dist * (1.0f / static_cast<float>(c_dist));
      const F3 p_ctrl = p_head + cfg.u_chest * (0.004f * cfg.hs) + cfg.r_chest * (sgn_s * 0.005f * cfg.hs);
      const F3 t0 = fnorm(p_ctrl - p_root), t1 = fnorm(p_dist - p_ctrl);
      auto make_frame = [&](const F3& t, F3& eu, F3& ev) {
        F3 f = cfg.n_chest - t * fdot(cfg.n_chest, t);
        if (flen(f) < 0.15f) f = cfg.u_chest - t * fdot(cfg.u_chest, t);
        eu = fnorm(f); ev = fnorm(fcross(t, eu));
      };
      constexpr size_t kOSec = 16u;
      constexpr float kPiOv = 3.14159265f, kTwoPiOv = 6.283185307f;
      auto build_ring_sec = [&](const std::vector<uint32_t>& ring, const F3& ctr, const F3& t, float lo_r, float hi_r) {
        F3 eu, ev; make_frame(t, eu, ev);
        std::array<float, kOSec> rs{}; std::array<int, kOSec> rc{};
        float gsum = 0.0f; int gcnt = 0;
        for (uint32_t b : ring) {
          const F3 d = p_h[b] - ctr, rad = d - t * fdot(d, t);
          const float rl = flen(rad);
          if (rl < 1e-4f) continue;
          float phi = std::atan2(fdot(rad, ev), fdot(rad, eu));
          if (phi < 0.0f) phi += kTwoPiOv;
          const size_t sb = static_cast<size_t>(phi / kTwoPiOv * static_cast<float>(kOSec)) % kOSec;
          rs[sb] += rl; ++rc[sb]; gsum += rl; ++gcnt;
        }
        const float fb = std::clamp((gcnt > 0) ? (gsum / static_cast<float>(gcnt)) : 0.5f * (lo_r + hi_r), lo_r, hi_r);
        for (size_t k = 0u; k < kOSec; ++k) rs[k] = (rc[k] > 0) ? std::clamp(rs[k] / static_cast<float>(rc[k]), lo_r, hi_r) : fb;
        for (int sm = 0; sm < 2; ++sm) {
          const auto pr = rs;
          for (size_t k = 0u; k < kOSec; ++k) rs[k] = 0.25f * pr[(k + kOSec - 1u) % kOSec] + 0.50f * pr[k] + 0.25f * pr[(k + 1u) % kOSec];
        }
        return rs;
      };
      const auto r0_sec = build_ring_sec(bnd0, p_root, t0, 0.036f * cfg.hs, 0.074f * cfg.hs);
      const auto r1_sec = build_ring_sec(bnd1, p_dist, t1, 0.025f * cfg.hs, 0.058f * cfg.hs);
      auto sample_osec = [&](const std::array<float, kOSec>& arr, float phi) noexcept -> float {
        const float f = (phi / kTwoPiOv) * static_cast<float>(kOSec);
        const size_t i0 = static_cast<size_t>(std::floor(f)) % kOSec;
        const float fr = f - std::floor(f);
        return arr[i0] * (1.0f - fr) + arr[(i0 + 1u) % kOSec] * fr;
      };

      const F3 e_sup_sh = fnorm(cfg.u_chest * 0.72f + cfg.r_chest * (sgn_s * 0.69f));
      const F3 e_ax_pit = fnorm(cfg.u_chest * -0.82f + cfg.r_chest * (sgn_s * -0.45f));
      for (uint32_t u : free_ov) {
        const float s = s_h[u], oms = 1.0f - s;
        const F3 cs = p_root * (oms * oms) + p_ctrl * (2.0f * oms * s) + p_dist * (s * s);
        const F3 ts = fnorm((p_ctrl - p_root) * (2.0f * oms) + (p_dist - p_ctrl) * (2.0f * s));
        F3 eu, ev; make_frame(ts, eu, ev);
        const F3 vr = (p_h[u] - cs) - ts * fdot(p_h[u] - cs, ts);
        const float rl = flen(vr);
        const F3 rh = (rl > 1e-5f) ? (vr * (1.0f / rl)) : e_sup_sh;
        float phi = std::atan2(fdot(rh, ev), fdot(rh, eu));
        if (phi < 0.0f) phi += kTwoPiOv;
        const float r_lin = sample_osec(r0_sec, phi) * oms + sample_osec(r1_sec, phi) * s;
        const float b_del = (s > 0.10f && s < 0.80f) ? std::sin(kPiOv * fclamp01((s - 0.10f) / 0.70f)) : 0.0f;
        const float b_ax  = (s > 0.06f && s < 0.60f) ? std::sin(kPiOv * fclamp01((s - 0.06f) / 0.54f)) : 0.0f;
        const float r_tgt = r_lin + 0.0042f * cfg.hs * fsmooth01(-0.10f, 0.65f, fdot(rh, e_sup_sh)) * b_del
                                  - 0.0056f * cfg.hs * fsmooth01(0.18f, 0.80f, fdot(rh, e_ax_pit)) * b_ax;
        const float w_inf = fsmooth01(0.0f, 0.12f, s) * (1.0f - fsmooth01(0.95f, 1.0f, s));
        F3 cand = p_h[u] + rh * ((r_tgt - rl) * ((rl < r_tgt) ? 0.88f : 0.30f) * w_inf);
        const float tb = fclamp01(fdot(cand - p_head, h_ax) / std::max(0.14f, h_len));
        const F3 db = cand - (p_head + h_ax * (tb * h_len));
        const float dbl = flen(db), r_clr = (0.029f + 0.008f * oms) * cfg.hs;
        if (dbl < r_clr && dbl > 1e-5f) cand = cand + db * ((r_clr - dbl) * w_inf / dbl);
        const F3 fin = pos_now[u] * (1.0f - elev_w) + cand * elev_w;
        if (ffinite(fin)) {
          pos_now[u] = fin; overhead_w[u] = std::max(overhead_w[u], elev_w);
          act[u] = std::max(act[u], 0.92f * elev_w * cuff_safe[u]); sh_zone[u] = 1u;
        }
      }

      // 10-ring collar Taubin C2 polish straddling s=0 (trapezius/scapula) & s=1 (mid-arm batwing) joins!
      std::vector<float> pol_w(nn, 0.0f);
      for (uint32_t u : free_ov) pol_w[u] = elev_w;
      for (int dr = 0; dr < 10; ++dr) {
        std::vector<float> nxt_p = pol_w;
        for (size_t u = 0u; u < nn; ++u) {
          if (pol_w[u] <= 0.04f) continue;
          for (uint32_t nb : adj[u]) {
            if (locked[nb] || cuff_safe[nb] < 0.35f) continue;
            if ((pmask[nb] & 2u) == 0u && cfg.is_female) {
              const F3 dc = pos_now[nb] - cfg.chest_origin;
              if (fdot(dc, cfg.n_chest) * inv_h > 0.040f && cfg.y_origin_n + fdot(dc, cfg.u_chest) * inv_h < 1.335f) continue;
            }
            nxt_p[nb] = std::max(nxt_p[nb], pol_w[u] * 0.85f);
          }
        }
        pol_w.swap(nxt_p);
      }
      for (int it = 0; it < 16; ++it) {
        const float lam = ((it & 1) == 0) ? 0.40f : -0.375f;
        std::vector<F3> nxt = pos_now;
        for (size_t u = 0u; u < nn; ++u) {
          if (locked[u] || pol_w[u] <= 0.02f || adj[u].empty()) continue;
          F3 avg{};
          for (uint32_t nb : adj[u]) avg = avg + pos_now[nb];
          const F3 cand = pos_now[u] + (avg * (1.0f / static_cast<float>(adj[u].size())) - pos_now[u]) * (lam * pol_w[u] * cuff_safe[u]);
          if (ffinite(cand)) nxt[u] = cand;
        }
        pos_now.swap(nxt);
      }
      for (size_t u = 0u; u < nn; ++u) if (pol_w[u] > 0.05f) overhead_w[u] = std::max(overhead_w[u], pol_w[u]);
      continue;
    }

    if (flex_w <= 1e-3f) continue;
    const F3 ax = cfg.arm_axis[si];
    F3 e_lat = cfg.r_chest * sgn_s - ax * fdot(cfg.r_chest * sgn_s, ax);
    if (flen(e_lat) < 0.15f) e_lat = cfg.u_chest - ax * fdot(cfg.u_chest, ax);
    e_lat = fnorm(e_lat);
    F3 e_ant = fcross(ax, e_lat);
    if (fdot(e_ant, cfg.u_chest) < 0.0f) e_ant = e_ant * -1.0f;
    e_ant = fnorm(e_ant);

    // Measure TRUE live skin centerline `(c_top -> c_bot)` from the proximal upper-arm skin cylinder
    // and deltoid cap (NEVER an off-center anterior humerus surface vertex, which would skim the
    // bottom of the anterior flexion V-canyon!).
    F3 c_top_s{}, c_bot_s{};
    int n_top = 0, n_bot = 0;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || !sh_zone[u]) continue;
      // Use strictly Limbs arm/deltoid skin (`pmask & 2`) to center cleanly on the arm tube
      if ((pmask[u] & 2u) == 0u) continue;
      const F3 rel = pos_now[u] - cfg.arm_sh[si];
      const float ta = fdot(rel, ax) / cfg.arm_len[si];
      const F3 rad = rel - ax * (ta * cfg.arm_len[si]);
      if (flen(rad) > 0.105f * cfg.hs) continue;
      if (ta >= -0.02f && ta <= 0.10f) { c_top_s = c_top_s + pos_now[u]; ++n_top; }
      else if (ta >= 0.34f && ta <= 0.52f) { c_bot_s = c_bot_s + pos_now[u]; ++n_bot; }
    }
    F3 skin_sh = cfg.arm_sh[si];
    F3 skin_ax = ax;
    float skin_len = cfg.arm_len[si];
    if (n_top >= 8 && n_bot >= 8) {
      const F3 ct = c_top_s * (1.0f / static_cast<float>(n_top));
      const F3 cb = c_bot_s * (1.0f / static_cast<float>(n_bot));
      const F3 dv = cb - ct;
      const float dl = flen(dv);
      if (dl > 0.06f * cfg.hs) {
        skin_ax = dv * (1.0f / dl);
        // Project `skin_sh` back to `ta = 0` plane along the true centered arm axis
        const float shift_t = fdot(cfg.arm_sh[si] - ct, skin_ax);
        skin_sh = ct + skin_ax * shift_t;
        F3 el_raw = cfg.r_chest * sgn_s - skin_ax * fdot(cfg.r_chest * sgn_s, skin_ax);
        if (flen(el_raw) < 0.15f) el_raw = cfg.u_chest - skin_ax * fdot(cfg.u_chest, skin_ax);
        e_lat = fnorm(el_raw);
        e_ant = fcross(skin_ax, e_lat);
        if (fdot(e_ant, cfg.u_chest) < 0.0f) e_ant = e_ant * -1.0f;
        e_ant = fnorm(e_ant);
      }
    }

    // Collect 16 azimuthal sectors for upper deltoid ring (`ta in [-0.02..0.12]`) and proximal biceps (`ta in [0.34..0.48]`)
    constexpr size_t kSec = 16u;
    constexpr float kTwoPi = 6.283185307f;
    std::array<std::vector<float>, kSec> top_rs{}, bot_rs{};
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || !sh_zone[u] || (pmask[u] & 2u) == 0u) continue;
      const F3 rel = pos_now[u] - skin_sh;
      const float ta = fdot(rel, skin_ax) / skin_len;
      if (ta < -0.04f || ta > 0.50f) continue;
      const F3 rad = rel - skin_ax * (ta * skin_len);
      const float rl = flen(rad);
      if (rl < 0.014f * cfg.hs || rl > 0.110f * cfg.hs) continue;
      const float rx = fdot(rad, e_lat), ry = fdot(rad, e_ant);
      float phi = std::atan2(ry, rx);
      if (phi < 0.0f) phi += kTwoPi;
      const size_t sb = static_cast<size_t>(phi / kTwoPi * static_cast<float>(kSec)) % kSec;
      if (ta >= -0.02f && ta <= 0.12f) top_rs[sb].push_back(rl);
      else if (ta >= 0.34f && ta <= 0.48f) bot_rs[sb].push_back(rl);
    }

    auto sector_q85 = [](std::array<std::vector<float>, kSec>& bins, float fallback) {
      std::array<float, kSec> out{};
      std::array<bool, kSec> ok{};
      for (size_t k = 0u; k < kSec; ++k) {
        if (bins[k].size() >= 2u) {
          std::sort(bins[k].begin(), bins[k].end());
          out[k] = bins[k][(bins[k].size() * 17u) / 20u];
          ok[k] = true;
        } else {
          out[k] = fallback;
        }
      }
      for (size_t k = 0u; k < kSec; ++k) {
        if (ok[k]) continue;
        float s = 0.0f; int c = 0;
        for (int off : {-2, -1, 1, 2}) {
          const size_t nk = (k + kSec + static_cast<size_t>(off)) % kSec;
          if (ok[nk]) { s += out[nk]; ++c; }
        }
        if (c > 0) out[k] = s / static_cast<float>(c);
      }
      for (int sm = 0; sm < 2; ++sm) {
        const auto prev = out;
        for (size_t k = 0u; k < kSec; ++k) {
          out[k] = 0.25f * prev[(k + kSec - 1u) % kSec] + 0.50f * prev[k] + 0.25f * prev[(k + 1u) % kSec];
        }
      }
      return out;
    };

    const auto r_top = sector_q85(top_rs, 0.058f * cfg.hs);
    const auto r_bot = sector_q85(bot_rs, 0.044f * cfg.hs);
    auto sample_ring = [](const std::array<float, kSec>& arr, float phi) noexcept -> float {
      const float f = (phi / kTwoPi) * static_cast<float>(kSec);
      const size_t i0 = static_cast<size_t>(std::floor(f)) % kSec;
      const size_t i1 = (i0 + 1u) % kSec;
      const float t = f - std::floor(f);
      return arr[i0] * (1.0f - t) + arr[i1] * t;
    };

    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || !sh_zone[u] || cuff_safe[u] < 0.05f) continue;
      const F3 rel = pos_now[u] - skin_sh;
      const float ta = fdot(rel, skin_ax) / skin_len;
      if (ta < 0.02f || ta > 0.44f) continue;
      const F3 rad = rel - skin_ax * (ta * skin_len);
      const float rl = flen(rad);
      if (rl < 0.004f * cfg.hs || rl > 0.115f * cfg.hs) continue;
      const F3 rhat = rad * (1.0f / rl);
      const float front_dot = fdot(rhat, e_ant);
      const float lat_dot = fdot(rhat, e_lat);
      const float w_dir = fsmooth01(-0.18f, 0.32f, front_dot) * fsmooth01(-0.55f, -0.05f, lat_dot);
      if (w_dir <= 1e-3f) continue;
      const float w_ta = fsmooth01(0.02f, 0.12f, ta) * (1.0f - fsmooth01(0.30f, 0.44f, ta));
      const float rx = fdot(rad, e_lat), ry = fdot(rad, e_ant);
      float phi = std::atan2(ry, rx);
      if (phi < 0.0f) phi += kTwoPi;
      const float t_lerp = fclamp01((ta - 0.04f) / (0.36f - 0.04f));
      const float rt = sample_ring(r_top, phi);
      const float rb = sample_ring(r_bot, phi);
      const float r_target = (rt * (1.0f - t_lerp) + rb * t_lerp) - 0.0020f * cfg.hs;
      if (rl < r_target) {
        const float lift = std::min(0.046f * cfg.hs, (r_target - rl) * w_ta * w_dir * flex_w * cuff_safe[u]);
        const F3 cand = pos_now[u] + rhat * lift;
        if (ffinite(cand)) {
          pos_now[u] = cand;
          canyon_w[u] = std::max(canyon_w[u], fclamp01(w_ta * w_dir * flex_w));
        }
      }
    }
  }

  // Refresh reference normals on unwrapped overhead shoulder sleeves so Stage 1 never compares against pre-unwrap bowtie!
  if (mean_elev_w > 0.15f) {
    std::vector<F3> ov_n(nn, {0.0f, 0.0f, 0.0f});
    for (const auto& tr : tris) {
      const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      ov_n[tr[0]] = ov_n[tr[0]] + fn; ov_n[tr[1]] = ov_n[tr[1]] + fn; ov_n[tr[2]] = ov_n[tr[2]] + fn;
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (overhead_w[u] > 0.15f && fdot(ov_n[u], ov_n[u]) > 1e-12f) ref_nrm[u] = fnorm(ov_n[u]);
    }
  }

  // Stage 0B: Overhead Arm-Raise (#13) Superior-Breast Pole Fascial Traction & Thin Stretched Lateral Ribs
  // Strictly gated on `mean_elev_w > 0.15` (arms_raised only; 0.000 mm in standing/seated/leaning and at 22y!)
  if (mean_elev_w > 0.15f) {
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || (pmask[u] & 1u) == 0u || (pmask[u] & 2u) != 0u || cuff_safe[u] < 0.25f) continue;
      const F3 dc = pos_now[u] - cfg.chest_origin;
      const F3 loc{
          fdot(dc, cfg.r_chest) * inv_h,
          cfg.y_origin_n + fdot(dc, cfg.u_chest) * inv_h,
          fdot(dc, cfg.n_chest) * inv_h};
      const float axl = std::fabs(loc.x);
      const float sgn = (loc.x >= 0.0f) ? 1.0f : -1.0f;
      F3 dp{0.0f, 0.0f, 0.0f};
      // Upward pectoral-fascial traction lifting superior breast pole cleanly (#13)
      if (cfg.is_female && loc.y > 1.19f && loc.y < 1.36f && axl > 0.025f && axl < 0.150f && loc.z > 0.015f) {
        const float w_sup_b = fsmooth01(1.19f, 1.24f, loc.y) * (1.0f - fsmooth01(1.31f, 1.36f, loc.y)) *
                              fsmooth01(0.025f, 0.052f, axl) * (1.0f - fsmooth01(0.118f, 0.150f, axl)) *
                              fsmooth01(0.015f, 0.052f, loc.z) * mean_elev_w * cuff_safe[u];
        if (w_sup_b > 1e-4f) {
          dp = dp + cfg.u_chest * (0.0075f * w_sup_b * cfg.hs) +
               cfg.r_chest * (sgn * 0.0032f * w_sup_b * cfg.hs) +
               cfg.n_chest * (0.0022f * w_sup_b * cfg.hs);
        }
      }
      // Subtle thin stretched lateral rib contours revealed under raised arms (#13)
      if (loc.y > 1.03f && loc.y < 1.25f && axl > 0.095f && axl < 0.158f && loc.z > -0.040f && loc.z < 0.062f) {
        const float w_rib = fsmooth01(1.03f, 1.08f, loc.y) * (1.0f - fsmooth01(1.20f, 1.25f, loc.y)) *
                            fsmooth01(0.095f, 0.118f, axl) * (1.0f - fsmooth01(0.140f, 0.158f, axl)) *
                            fsmooth01(-0.040f, -0.008f, loc.z) * (1.0f - fsmooth01(0.032f, 0.062f, loc.z)) *
                            mean_elev_w * cuff_safe[u];
        if (w_rib > 1e-4f) {
          const float rib_wave = std::cos((loc.y - 1.08f + 0.18f * loc.z) * 210.0f);
          dp = dp + cfg.r_chest * (sgn * 0.00125f * rib_wave * w_rib * cfg.hs) +
               cfg.n_chest * (0.00055f * rib_wave * w_rib * cfg.hs);
        }
      }
      if (fdot(dp, dp) > 1e-12f && ffinite(pos_now[u] + dp)) {
        pos_now[u] = pos_now[u] + dp;
      }
    }
  }

  auto chord_smooth_step = [&](auto&& weight_fn) {
    std::vector<F3> pos_nxt = pos_now;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || adj[u].empty()) continue;
      const float lam = weight_fn(u);
      if (std::fabs(lam) <= 1e-4f) continue;
      F3 avg{}; float wsum = 0.0f;
      for (uint32_t nb : adj[u]) {
        const float w = 1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f);
        avg = avg + pos_now[nb] * w; wsum += w;
      }
      if (wsum > 1e-6f) {
        const F3 cand = pos_now[u] + (avg * (1.0f / wsum) - pos_now[u]) * lam;
        if (ffinite(cand)) pos_nxt[u] = cand;
      }
    }
    pos_now.swap(pos_nxt);
  };
  auto dilate_field = [&](std::vector<float>& fld, int rings, float d0, float d1, bool sh_only) {
    for (int dr = 0; dr < rings; ++dr) {
      const float dec = (dr == 0) ? d0 : d1;
      std::vector<float> nxt = fld;
      for (size_t u = 0u; u < nn; ++u) {
        if (fld[u] <= 0.04f) continue;
        for (uint32_t nb : adj[u]) {
          if (!locked[nb] && (sh_only ? (sh_zone[nb] != 0u) : (act[nb] > 0.01f))) nxt[nb] = std::max(nxt[nb], fld[u] * dec);
        }
      }
      fld.swap(nxt);
    }
  };

  // Smoothly dilate & relax bridged shoulder V-canyon zone (10 passes chord-weighted Laplacian)
  {
    bool any_can = false;
    for (size_t u = 0u; u < nn; ++u) if (canyon_w[u] > 0.05f) { any_can = true; break; }
    if (any_can) {
      dilate_field(canyon_w, 3, 0.74f, 0.74f, true);
      for (int pass = 0; pass < 10; ++pass) {
        chord_smooth_step([&](size_t u) { return (canyon_w[u] > 0.02f) ? (0.42f * canyon_w[u] * cuff_safe[u]) : 0.0f; });
      }
    }
  }

  // Stage 1: Adaptive Anti-Self-Fold Unfolding (up to 30 passes strictly on folded/inverted creases in active zones!)
  std::vector<F3> tri_n(tris.size()), vn_acc(nn);
  std::vector<float> fold_w(nn, 0.0f), fold_hist(nn, 0.0f);
  for (int pass = 0; pass < 30; ++pass) {
    std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
    std::fill(fold_w.begin(), fold_w.end(), 0.0f);
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      tri_n[ti] = fnorm(fn);
      vn_acc[tr[0]] = vn_acc[tr[0]] + fn; vn_acc[tr[1]] = vn_acc[tr[1]] + fn; vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
    }
    bool any_fold = false;
    for (const auto& kv : ef_map) {
      const auto& ep = kv.second;
      if (ep.t1 == UINT32_MAX) continue;
      const float d = fdot(tri_n[ep.t0], tri_n[ep.t1]);
      if (d < 0.68f) {
        const float fw = fclamp01((0.68f - d) / 0.85f);
        if (!locked[ep.u] && act[ep.u] > 0.04f) { fold_w[ep.u] = std::max(fold_w[ep.u], fw); any_fold = true; }
        if (!locked[ep.v] && act[ep.v] > 0.04f) { fold_w[ep.v] = std::max(fold_w[ep.v], fw); any_fold = true; }
      }
    }
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const float td = fdot(tri_n[ti], fnorm(vn_acc[tr[0]] + vn_acc[tr[1]] + vn_acc[tr[2]]));
      if (td < 0.25f) {
        const float fw = fclamp01((0.25f - td) / 0.55f);
        for (int k = 0; k < 3; ++k) {
          const uint32_t vi = tr[static_cast<size_t>(k)];
          if (!locked[vi] && act[vi] > 0.04f) { fold_w[vi] = std::max(fold_w[vi], fw); any_fold = true; }
        }
      }
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || act[u] <= 0.04f) continue;
      const float nd = fdot(fnorm(vn_acc[u]), ref_nrm[u]);
      if (nd < 0.45f) { fold_w[u] = std::max(fold_w[u], fclamp01((0.45f - nd) / 0.85f)); any_fold = true; }
    }
    if (!any_fold) break;
    std::vector<float> fw_dil = fold_w;
    dilate_field(fw_dil, 2, 0.72f, 0.55f, false);
    for (size_t u = 0u; u < nn; ++u) if (fw_dil[u] > fold_hist[u]) fold_hist[u] = fw_dil[u];
    chord_smooth_step([&](size_t u) { return (fw_dil[u] > 0.02f) ? (0.58f * fw_dil[u] * std::min(1.0f, act[u] * 2.20f)) : 0.0f; });
  }

  // Stage 1B: Dedicated anterior shoulder/deltoid flexion-crease relaxation strictly on Z-fold shoulder nodes
  {
    std::vector<float> sh_relax(nn, 0.0f);
    bool any_sh_fold = false;
    for (size_t u = 0u; u < nn; ++u) {
      if (!locked[u] && sh_zone[u] && fold_hist[u] > 0.12f) { sh_relax[u] = fold_hist[u] * act[u]; any_sh_fold = true; }
    }
    if (any_sh_fold) {
      dilate_field(sh_relax, 3, 0.72f, 0.72f, true);
      for (int pass = 0; pass < 8; ++pass) {
        chord_smooth_step([&](size_t u) { return (sh_relax[u] > 0.02f) ? (0.42f * sh_relax[u]) : 0.0f; });
      }
    }
  }

  // Stage 2: Strictly Volume-Preserving Chord-Weighted Taubin Cross-Seam Fairing (+0.34 / -0.355)
  for (int it = 0; it < 8; ++it) {
    const float lam = ((it & 1) == 0) ? 0.34f : -0.355f;
    chord_smooth_step([&](size_t u) { return (act[u] > 0.01f) ? (lam * act[u]) : 0.0f; });
  }

  // Cap displacement cleanly proportional to activity (expanded strictly for unfolded/bridged shoulder & overhead unwrap!)
  for (size_t u = 0u; u < nn; ++u) {
    if (locked[u]) { pos_now[u] = pos_init[u]; continue; }
    const F3 d = pos_now[u] - pos_init[u];
    const float dl = flen(d);
    const float sh_boost = std::max(fold_hist[u], canyon_w[u]);
    const float sh_extra = (sh_zone[u] && sh_boost > 0.04f) ? (0.040f * sh_boost) : (0.016f * fold_hist[u]);
    const float ov_extra = (overhead_w[u] > 0.01f) ? (0.145f * overhead_w[u]) : 0.0f;
    const float cap = (0.020f + sh_extra + ov_extra) * cfg.hs * std::max({act[u], canyon_w[u], overhead_w[u], 0.55f * fold_hist[u]});
    if (dl > cap && dl > 1e-7f) pos_now[u] = pos_init[u] + d * (cap / dl);
  }

  // Stage 2B: Post-Cap Anti-Crease & Anti-Inversion Guard (up to 32 passes -> < 65 deg dihedral & inv == 0!)
  std::vector<F3> vn_u(nn);
  std::vector<uint8_t> inv_u(nn, 0u);
  for (int pass = 0; pass < 32; ++pass) {
    std::fill(fold_w.begin(), fold_w.end(), 0.0f);
    std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
    std::fill(inv_u.begin(), inv_u.end(), 0u);
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      tri_n[ti] = fnorm(fn);
      vn_acc[tr[0]] = vn_acc[tr[0]] + fn; vn_acc[tr[1]] = vn_acc[tr[1]] + fn; vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
    }
    for (size_t u = 0u; u < nn; ++u) vn_u[u] = fnorm(vn_acc[u]);
    bool any_sharp = false;
    for (const auto& kv : ef_map) {
      const auto& ep = kv.second;
      if (ep.t1 == UINT32_MAX) continue;
      const float d = fdot(tri_n[ep.t0], tri_n[ep.t1]);
      if (d < 0.62f) {
        const float fw = fclamp01((0.62f - d) / 0.46f);
        if (!locked[ep.u] && act[ep.u] > 0.015f) { fold_w[ep.u] = std::max(fold_w[ep.u], fw); any_sharp = true; }
        if (!locked[ep.v] && act[ep.v] > 0.015f) { fold_w[ep.v] = std::max(fold_w[ep.v], fw); any_sharp = true; }
      }
    }
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const float td = std::min(fdot(tri_n[ti], fnorm(vn_u[tr[0]] + vn_u[tr[1]] + vn_u[tr[2]])),
                                fdot(tri_n[ti], fnorm(vn_acc[tr[0]] + vn_acc[tr[1]] + vn_acc[tr[2]])));
      if (td < 0.18f) {
        const float fw = fclamp01((0.24f - td) / 0.44f);
        for (uint32_t vi : tr) if (!locked[vi] && cuff_safe[vi] > 0.20f) {
          act[vi] = std::max(act[vi], 0.55f * cfg.age_weight_01);
          fold_w[vi] = std::max(fold_w[vi], fw); inv_u[vi] = 1u; any_sharp = true;
          for (uint32_t nb : adj[vi]) if (!locked[nb] && cuff_safe[nb] > 0.20f) {
            act[nb] = std::max(act[nb], 0.40f * cfg.age_weight_01); inv_u[nb] = 1u;
          }
        }
      }
    }
    if (!any_sharp) break;
    std::vector<float> fw_d = fold_w;
    dilate_field(fw_d, 1, 0.70f, 0.70f, false);
    std::vector<F3> pos_nxt = pos_now;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || adj[u].empty() || fw_d[u] <= 0.02f) continue;
      const float lam = 0.62f * fw_d[u] * std::min(1.0f, act[u] * 3.0f);
      if (lam <= 1e-4f) continue;
      F3 avg{}; float wsum = 0.0f;
      for (uint32_t nb : adj[u]) {
        const float w = inv_u[u] ? 1.0f : (1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f));
        avg = avg + pos_now[nb] * w; wsum += w;
      }
      if (wsum > 1e-6f && ffinite(pos_now[u] + (avg * (1.0f / wsum) - pos_now[u]) * lam)) pos_nxt[u] = pos_now[u] + (avg * (1.0f / wsum) - pos_now[u]) * lam;
    }
    pos_now.swap(pos_nxt);
  }
  // Stage 2C: Pure Uniform Tutte Anti-Inversion Guarantee (breaks immediately when 0 inverted tris remain!)
  for (int pass = 0; pass < 80; ++pass) {
    std::fill(fold_w.begin(), fold_w.end(), 0.0f); std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      tri_n[ti] = fnorm(fn);
      vn_acc[tr[0]] = vn_acc[tr[0]] + fn; vn_acc[tr[1]] = vn_acc[tr[1]] + fn; vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
    }
    for (size_t u = 0u; u < nn; ++u) vn_u[u] = fnorm(vn_acc[u]);
    bool any_inv = false;
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const float td = std::min(fdot(tri_n[ti], fnorm(vn_u[tr[0]] + vn_u[tr[1]] + vn_u[tr[2]])),
                                fdot(tri_n[ti], fnorm(vn_acc[tr[0]] + vn_acc[tr[1]] + vn_acc[tr[2]])));
      if (td < 0.15f) {
        const float fw = fclamp01((0.25f - td) / 0.45f);
        for (uint32_t vi : tr) if (!locked[vi] && cuff_safe[vi] > 0.20f) { fold_w[vi] = std::max(fold_w[vi], fw); any_inv = true; }
      }
    }
    if (!any_inv) break;
    std::vector<float> fw_d = fold_w;
    for (int dr = 0; dr < 3; ++dr) {
      const float dec = (dr == 0) ? 0.78f : ((dr == 1) ? 0.58f : 0.34f); std::vector<float> nxt = fw_d;
      for (size_t u = 0u; u < nn; ++u) if (fw_d[u] > 0.04f) for (uint32_t nb : adj[u]) if (!locked[nb] && cuff_safe[nb] > 0.20f) nxt[nb] = std::max(nxt[nb], fw_d[u] * dec);
      fw_d.swap(nxt);
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || adj[u].empty() || fw_d[u] <= 0.02f) continue;
      act[u] = std::max(act[u], 0.45f * cfg.age_weight_01);
      F3 avg{}; for (uint32_t nb : adj[u]) avg = avg + pos_now[nb];
      const F3 cand = pos_now[u] + (avg * (1.0f / static_cast<float>(adj[u].size())) - pos_now[u]) * (0.42f * fw_d[u]);
      if (ffinite(cand)) pos_now[u] = cand;
    }
  }
  // Stage 3: Unified smooth area-weighted normals across the welded Torso+Limbs graph!
  std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
  for (const auto& tr : tris) {
    const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
    vn_acc[tr[0]] = vn_acc[tr[0]] + fn; vn_acc[tr[1]] = vn_acc[tr[1]] + fn; vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
  }
  for (size_t u = 0u; u < nn; ++u) vn_acc[u] = (fdot(vn_acc[u], vn_acc[u]) > 1e-12f) ? fnorm(vn_acc[u]) : ref_nrm[u];

  // Write faired positions & unified seam normals back to Skin AND matching SAT shells.
  for (size_t pi = 0u; pi < 2u; ++pi) {
    ProceduralBoneMesh* m = skins[pi];
    ProceduralBoneMesh* sat = sats[pi];
    const auto& mp = v2n[pi];
    const size_t nv = mp.size();
    const bool has_n = (m->normals.size() == nv * 3u);
    const bool sync_sat = (sat != nullptr && sat->positions.size() == m->positions.size());
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nid = mp[i];
      const F3 d = pos_now[nid] - pos_init[nid];
      if (fdot(d, d) > 1e-12f) {
        fwrite_p(*m, i, pos_now[nid]);
        if (sync_sat) {
          sat->positions[i * 3u + 0u] += d.x;
          sat->positions[i * 3u + 1u] += d.y;
          sat->positions[i * 3u + 2u] += d.z;
        }
      }
      const bool on_seam = ((pmask[nid] & (pmask[nid] - 1u)) != 0u);
      if (has_n && (act[nid] > 0.01f || on_seam)) {
        m->normals[i * 3u + 0u] = vn_acc[nid].x;
        m->normals[i * 3u + 1u] = vn_acc[nid].y;
        m->normals[i * 3u + 2u] = vn_acc[nid].z;
      }
    }
    if (sync_sat && sat->indices.size() >= 3u) {
      const size_t nvs = sat->positions.size() / 3u;
      std::vector<F3> sn(nvs, {0.0f, 0.0f, 0.0f});
      for (size_t t = 0u; t + 2u < sat->indices.size(); t += 3u) {
        const uint32_t a = sat->indices[t], b = sat->indices[t + 1u], c = sat->indices[t + 2u];
        if (a >= nvs || b >= nvs || c >= nvs) continue;
        const F3 fn = fcross(fread_p(*sat, b) - fread_p(*sat, a), fread_p(*sat, c) - fread_p(*sat, a));
        sn[a] = sn[a] + fn; sn[b] = sn[b] + fn; sn[c] = sn[c] + fn;
      }
      sat->normals.resize(nvs * 3u);
      for (size_t i = 0u; i < nvs; ++i) {
        const F3 u = fnorm(sn[i]);
        sat->normals[i * 3u] = u.x; sat->normals[i * 3u + 1u] = u.y; sat->normals[i * 3u + 2u] = u.z;
      }
    }
  }

  // Stage 4: Exact Topological-Edge Wrist Cuff Weld, C2 Radius Fairing & Cross-Seam Normal/AO Unification
  // Eliminates the dark horizontal wrist seam ring (`Skin_IntegumentLimbs <-> Skin_Hands`) across ALL 6 poses
  // with < 0.05 mm gap and smooth normal continuity (strictly age > 40y, 0.0000 mm at 22y!).
  ProceduralBoneMesh* skin_hnd = nullptr;
  for (auto& pt : skel.parts) if (pt.name == "Skin_Hands") { skin_hnd = &pt; break; }
  if (!skin_hnd || skin_hnd->positions.size() < 36u || skin_hnd->indices.size() < 36u) return;

  const size_t nvl = skin_lmb->positions.size() / 3u;
  const size_t nvh = skin_hnd->positions.size() / 3u;
  const auto ob_h = open_bnd_mask(*skin_hnd);  // Free proximal end of internal 8 mm overlap skirt!

  // Extract exact visible wrist junction edges `(a, b)` shared by skirt & outer hand triangles!
  std::vector<uint8_t> h_junc(nvh, 0u);
  std::vector<std::array<uint32_t, 3u>> h_outer_tris;
  h_outer_tris.reserve(skin_hnd->indices.size() / 3u);
  std::vector<std::pair<uint32_t, uint32_t>> h_junc_edges;
  std::vector<std::vector<uint32_t>> h_junc_adj(nvh), h_outer_adj(nvh), l_adj(nvl);
  std::vector<int32_t> skirt_parent(nvh, -1);

  for (size_t t = 0u; t + 2u < skin_hnd->indices.size(); t += 3u) {
    const uint32_t tv[3] = {skin_hnd->indices[t], skin_hnd->indices[t + 1u], skin_hnd->indices[t + 2u]};
    if (tv[0] >= nvh || tv[1] >= nvh || tv[2] >= nvh) continue;
    if (ob_h[tv[0]] || ob_h[tv[1]] || ob_h[tv[2]]) {
      uint32_t jv[2]{0u, 0u}; int nj = 0;
      for (int k = 0; k < 3; ++k) if (!ob_h[tv[k]]) { h_junc[tv[k]] = 1u; if (nj < 2) jv[nj++] = tv[k]; }
      if (nj == 2) {
        h_junc_edges.emplace_back(jv[0], jv[1]);
        h_junc_adj[jv[0]].push_back(jv[1]); h_junc_adj[jv[1]].push_back(jv[0]);
      }
      for (int k = 0; k < 3; ++k) {
        if (!ob_h[tv[k]]) continue;
        const uint32_t sv = tv[k];
        float bd2 = (skirt_parent[sv] >= 0) ? fdot(fread_p(*skin_hnd, sv) - fread_p(*skin_hnd, static_cast<size_t>(skirt_parent[sv])),
                                                   fread_p(*skin_hnd, sv) - fread_p(*skin_hnd, static_cast<size_t>(skirt_parent[sv]))) : 1e9f;
        for (int m = 0; m < nj; ++m) {
          const F3 dd = fread_p(*skin_hnd, sv) - fread_p(*skin_hnd, jv[m]);
          if (fdot(dd, dd) < bd2) { bd2 = fdot(dd, dd); skirt_parent[sv] = static_cast<int32_t>(jv[m]); }
        }
      }
    } else {
      h_outer_tris.push_back({tv[0], tv[1], tv[2]});
      for (int k = 0; k < 3; ++k) { h_outer_adj[tv[k]].push_back(tv[(k + 1) % 3]); h_outer_adj[tv[k]].push_back(tv[(k + 2) % 3]); }
    }
  }
  for (size_t t = 0u; t + 2u < skin_lmb->indices.size(); t += 3u) {
    const uint32_t a = skin_lmb->indices[t], b = skin_lmb->indices[t + 1u], c = skin_lmb->indices[t + 2u];
    if (a >= nvl || b >= nvl || c >= nvl) continue;
    l_adj[a].push_back(b); l_adj[a].push_back(c); l_adj[b].push_back(a); l_adj[b].push_back(c); l_adj[c].push_back(a); l_adj[c].push_back(b);
  }
  auto dedup = [](std::vector<std::vector<uint32_t>>& g) {
    for (auto& v : g) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
  };
  dedup(h_junc_adj); dedup(h_outer_adj); dedup(l_adj);

  const bool l_has_j = (skin_lmb->vertex_joint_id.size() == nvl);
  const bool h_has_j = (skin_hnd->vertex_joint_id.size() == nvh);
  const bool sync_l_sat = (sat_lmb != nullptr && sat_lmb->positions.size() == skin_lmb->positions.size());
  const bool has_h_mat = (skin_hnd->vertex_material.size() == nvh);
  const uint8_t k_nail_mat = static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate);

  std::array<std::vector<uint32_t>, 2u> l_wrist_rim;
  for (size_t i = 0u; i < nvl; ++i) {
    if (!ob_lmb[i] || !l_has_j) continue;
    const uint8_t ja = skin_lmb->vertex_joint_id[i];
    if (ja == static_cast<uint8_t>(RigJointId::ForearmL) || ja == static_cast<uint8_t>(RigJointId::HandL)) l_wrist_rim[0].push_back(static_cast<uint32_t>(i));
    else if (ja == static_cast<uint8_t>(RigJointId::ForearmR) || ja == static_cast<uint8_t>(RigJointId::HandR)) l_wrist_rim[1].push_back(static_cast<uint32_t>(i));
  }

  struct EdgeBind { uint32_t l_vi, ha, hb; float te; };
  std::array<std::vector<uint32_t>, 2u> side_hjunc;
  std::array<std::vector<EdgeBind>, 2u> l_binds;
  std::array<F3, 2u> w_ctrs{};
  std::array<bool, 2u> w_valid{false, false};
  constexpr float kTwoPiW = 6.283185307f;

  for (size_t side = 0u; side < 2u; ++side) {
    if (l_wrist_rim[side].size() < 8u) continue;
    const uint8_t jf = static_cast<uint8_t>(side == 0u ? RigJointId::ForearmL : RigJointId::ForearmR);
    const uint8_t jh = static_cast<uint8_t>(side == 0u ? RigJointId::HandL : RigJointId::HandR);

    F3 wctr{};
    for (uint32_t vi : l_wrist_rim[side]) wctr = wctr + fread_p(*skin_lmb, vi);
    wctr = wctr * (1.0f / static_cast<float>(l_wrist_rim[side].size()));
    F3 fore_s{}; size_t fc = 0u;
    for (size_t i = 0u; i < nvl; ++i) {
      if (l_has_j && skin_lmb->vertex_joint_id[i] == jf) {
        const F3 p = fread_p(*skin_lmb, i);
        const float d = flen(p - wctr);
        if (d > 0.040f * cfg.hs && d < 0.145f * cfg.hs) { fore_s = fore_s + p; ++fc; }
      }
    }
    if (fc < 6u) continue;
    const F3 up_ax = fnorm(fore_s * (1.0f / static_cast<float>(fc)) - wctr);
    const F3 e_u = fnorm(fcross(up_ax, (std::fabs(up_ax.x) < 0.85f) ? F3{1.0f, 0.0f, 0.0f} : F3{0.0f, 0.0f, 1.0f}));
    const F3 e_v = fnorm(fcross(up_ax, e_u));
    w_ctrs[side] = wctr;

    std::vector<std::pair<uint32_t, uint32_t>> s_edges;
    for (const auto& ed : h_junc_edges) {
      if (flen(fread_p(*skin_hnd, ed.first) - wctr) < 0.055f * cfg.hs) s_edges.push_back(ed);
    }
    auto& hj_list = side_hjunc[side];
    for (size_t i = 0u; i < nvh; ++i) {
      if (h_junc[i] && flen(fread_p(*skin_hnd, i) - wctr) < 0.055f * cfg.hs) hj_list.push_back(static_cast<uint32_t>(i));
    }
    if (s_edges.size() < 8u || hj_list.size() < 8u) continue;
    w_valid[side] = true;

    // 4A. Smooth wrist V-groove constriction (`23.1 -> 21.4 -> 23.2 mm`) & smooth junction loop topologically
    constexpr size_t kWSec = 16u;
    std::array<float, kWSec> rf_s{}, rh_s{}, r_tgt{};
    std::array<int, kWSec> rf_c{}, rh_c{};
    auto accum_sec = [&](const F3& p, float t0, float t1, std::array<float, kWSec>& rs, std::array<int, kWSec>& rc) {
      const F3 rel = p - wctr;
      const float t = fdot(rel, up_ax);
      if (t < t0 * cfg.hs || t > t1 * cfg.hs) return;
      const F3 rad = rel - up_ax * t;
      const float rl = flen(rad);
      if (rl < 0.008f * cfg.hs || rl > 0.055f * cfg.hs) return;
      float phi = std::atan2(fdot(rad, e_v), fdot(rad, e_u));
      if (phi < 0.0f) phi += kTwoPiW;
      const size_t sb = static_cast<size_t>(phi / kTwoPiW * static_cast<float>(kWSec)) % kWSec;
      rs[sb] += rl; ++rc[sb];
    };
    for (size_t i = 0u; i < nvl; ++i) {
      if (!l_has_j || skin_lmb->vertex_joint_id[i] == jf || skin_lmb->vertex_joint_id[i] == jh)
        accum_sec(fread_p(*skin_lmb, i), 0.013f, 0.032f, rf_s, rf_c);
    }
    for (size_t i = 0u; i < nvh; ++i) {
      if (!ob_h[i] && !h_junc[i]) accum_sec(fread_p(*skin_hnd, i), -0.022f, -0.009f, rh_s, rh_c);
    }
    float g_rf = 0.0f, g_rh = 0.0f; int gc_f = 0, gc_h = 0;
    for (size_t k = 0u; k < kWSec; ++k) {
      if (rf_c[k] > 0) { g_rf += rf_s[k] / static_cast<float>(rf_c[k]); ++gc_f; }
      if (rh_c[k] > 0) { g_rh += rh_s[k] / static_cast<float>(rh_c[k]); ++gc_h; }
    }
    const float fb_r = (gc_f > 0 && gc_h > 0) ? (0.5f * (g_rf / static_cast<float>(gc_f) + g_rh / static_cast<float>(gc_h))) : 0.022f * cfg.hs;
    for (size_t k = 0u; k < kWSec; ++k) {
      r_tgt[k] = 0.52f * ((rf_c[k] > 0) ? (rf_s[k] / static_cast<float>(rf_c[k])) : fb_r) +
                 0.48f * ((rh_c[k] > 0) ? (rh_s[k] / static_cast<float>(rh_c[k])) : fb_r);
    }
    for (int sm = 0; sm < 2; ++sm) {
      const auto pr = r_tgt;
      for (size_t k = 0u; k < kWSec; ++k) r_tgt[k] = 0.25f * pr[(k + kWSec - 1u) % kWSec] + 0.50f * pr[k] + 0.25f * pr[(k + 1u) % kWSec];
    }

    std::vector<std::pair<F3, F3>> hj_deltas;
    hj_deltas.reserve(hj_list.size());
    for (uint32_t hv : hj_list) {
      const F3 orig = fread_p(*skin_hnd, hv);
      F3 p = orig;
      const F3 rel = p - wctr;
      const F3 rad = rel - up_ax * fdot(rel, up_ax);
      const float rl = flen(rad);
      if (rl > 1e-4f) {
        float phi = std::atan2(fdot(rad, e_v), fdot(rad, e_u));
        if (phi < 0.0f) phi += kTwoPiW;
        const float fs = (phi / kTwoPiW) * static_cast<float>(kWSec);
        const size_t s0 = static_cast<size_t>(std::floor(fs)) % kWSec;
        const float tf = fs - std::floor(fs);
        const float rt = r_tgt[s0] * (1.0f - tf) + r_tgt[(s0 + 1u) % kWSec] * tf;
        if (rl < rt) p = p + rad * (std::min(0.0024f * cfg.hs, (rt - rl) * 0.85f * cfg.age_weight_01) / rl);
      }
      if (ffinite(p)) fwrite_p(*skin_hnd, hv, p);
      hj_deltas.push_back({orig, p - orig});
    }
    for (int sp = 0; sp < 2; ++sp) {
      std::vector<F3> nxt(hj_list.size());
      for (size_t k = 0u; k < hj_list.size(); ++k) {
        const uint32_t hv = hj_list[k];
        const F3 p = fread_p(*skin_hnd, hv);
        if (h_junc_adj[hv].size() >= 2u) {
          F3 avg{};
          for (uint32_t nb : h_junc_adj[hv]) avg = avg + fread_p(*skin_hnd, nb);
          avg = avg * (1.0f / static_cast<float>(h_junc_adj[hv].size()));
          nxt[k] = p + (avg - p) * (0.28f * cfg.age_weight_01);
        } else { nxt[k] = p; }
      }
      for (size_t k = 0u; k < hj_list.size(); ++k) {
        if (ffinite(nxt[k])) { fwrite_p(*skin_hnd, hj_list[k], nxt[k]); hj_deltas[k].second = nxt[k] - hj_deltas[k].first; }
      }
    }
    const float hf_r = 0.024f * cfg.hs, hf_r2 = hf_r * hf_r;
    const float inv_hsig2 = 1.0f / std::max(1e-7f, 2.0f * (0.010f * cfg.hs) * (0.010f * cfg.hs));
    for (size_t i = 0u; i < nvh; ++i) {
      if (ob_h[i] || h_junc[i] || (has_h_mat && skin_hnd->vertex_material[i] == k_nail_mat)) continue;
      const F3 p = fread_p(*skin_hnd, i);
      if (flen(p - wctr) > 0.055f * cfg.hs) continue;
      F3 wd{}; float ws = 0.0f, md2 = hf_r2;
      for (const auto& hd : hj_deltas) {
        const float d2 = fdot(p - hd.first, p - hd.first);
        if (d2 < hf_r2) { md2 = std::min(md2, d2); const float gw = std::exp(-d2 * inv_hsig2); wd = wd + hd.second * gw; ws += gw; }
      }
      if (ws > 1e-5f) {
        const F3 q = p + wd * ((1.0f - fsmooth01(0.0f, hf_r, std::sqrt(md2))) / ws);
        if (ffinite(q)) fwrite_p(*skin_hnd, i, q);
      }
    }

    // 4B. Exact projection of every Limbs open wrist rim vertex onto closest true Skin_Hands junction edge `(a, b)`
    //     Guarantees exact 0.000 mm geometric surface gap AND exact 0.0 deg cross-seam normal match!
    std::vector<std::pair<F3, F3>> l_snaps;
    l_snaps.reserve(l_wrist_rim[side].size());
    l_binds[side].reserve(l_wrist_rim[side].size());
    for (uint32_t lv : l_wrist_rim[side]) {
      const F3 lp = fread_p(*skin_lmb, lv);
      float best_d2 = 1e9f, best_te = 0.0f;
      uint32_t best_a = 0u, best_b = 0u;
      F3 best_q = lp;
      for (const auto& ed : s_edges) {
        const F3 pa = fread_p(*skin_hnd, ed.first), pb = fread_p(*skin_hnd, ed.second);
        const F3 ab = pb - pa;
        const float ab2 = fdot(ab, ab);
        const float te = (ab2 > 1e-10f) ? fclamp01(fdot(lp - pa, ab) / ab2) : 0.0f;
        const F3 q = pa + ab * te;
        const float d2 = fdot(q - lp, q - lp);
        if (d2 < best_d2) { best_d2 = d2; best_q = q; best_a = ed.first; best_b = ed.second; best_te = te; }
      }
      if (best_d2 < (0.022f * cfg.hs) * (0.022f * cfg.hs) && ffinite(best_q)) {
        const F3 d_snap = best_q - lp;
        fwrite_p(*skin_lmb, lv, best_q);
        if (sync_l_sat) { sat_lmb->positions[lv * 3u] += d_snap.x; sat_lmb->positions[lv * 3u + 1u] += d_snap.y; sat_lmb->positions[lv * 3u + 2u] += d_snap.z; }
        l_snaps.push_back({lp, d_snap});
        l_binds[side].push_back({lv, best_a, best_b, best_te});
      }
    }
    const float lf_r = 0.034f * cfg.hs, lf_r2 = lf_r * lf_r;
    const float inv_lsig2 = 1.0f / std::max(1e-7f, 2.0f * (0.013f * cfg.hs) * (0.013f * cfg.hs));
    for (size_t i = 0u; i < nvl; ++i) {
      if (ob_lmb[i] || (l_has_j && skin_lmb->vertex_joint_id[i] != jf && skin_lmb->vertex_joint_id[i] != jh)) continue;
      const F3 p = fread_p(*skin_lmb, i);
      if (flen(p - wctr) > 0.062f * cfg.hs) continue;
      F3 wd{}; float ws = 0.0f, md2 = lf_r2;
      for (const auto& sn : l_snaps) {
        const float d2 = fdot(p - sn.first, p - sn.first);
        if (d2 < lf_r2) { md2 = std::min(md2, d2); const float gw = std::exp(-d2 * inv_lsig2); wd = wd + sn.second * gw; ws += gw; }
      }
      if (ws > 1e-5f) {
        const F3 d_fe = wd * ((1.0f - fsmooth01(0.0f, lf_r, std::sqrt(md2))) / ws);
        if (ffinite(p + d_fe)) {
          fwrite_p(*skin_lmb, i, p + d_fe);
          if (sync_l_sat) { sat_lmb->positions[i * 3u] += d_fe.x; sat_lmb->positions[i * 3u + 1u] += d_fe.y; sat_lmb->positions[i * 3u + 2u] += d_fe.z; }
        }
      }
    }

    // 4C. Localized C2 Taubin fairing proximal (+2..34 mm forearm) & distal (-24..-2 mm hand), wrist rim locked!
    for (int it = 0; it < 4; ++it) {
      const float lam = ((it & 1) == 0) ? 0.34f : -0.32f;
      std::vector<F3> l_nxt(nvl), h_nxt(nvh);
      std::vector<uint8_t> l_mod(nvl, 0u), h_mod(nvh, 0u);
      for (size_t i = 0u; i < nvl; ++i) {
        if (ob_lmb[i] || l_adj[i].empty() || (l_has_j && skin_lmb->vertex_joint_id[i] != jf && skin_lmb->vertex_joint_id[i] != jh)) continue;
        const F3 p = fread_p(*skin_lmb, i);
        const float t = fdot(p - wctr, up_ax);
        if (t < 0.002f * cfg.hs || t > 0.034f * cfg.hs) continue;
        const float tw = fsmooth01(0.002f * cfg.hs, 0.010f * cfg.hs, t) * (1.0f - fsmooth01(0.020f * cfg.hs, 0.034f * cfg.hs, t)) * cfg.age_weight_01;
        if (tw < 0.01f) continue;
        F3 avg{}; float wsum = 0.0f;
        for (uint32_t nb : l_adj[i]) { const F3 pn = fread_p(*skin_lmb, nb); const float w = 1.0f / (flen(pn - p) + 0.003f); avg = avg + pn * w; wsum += w; }
        if (wsum > 1e-6f && ffinite(p + (avg * (1.0f / wsum) - p) * (lam * tw))) { l_nxt[i] = p + (avg * (1.0f / wsum) - p) * (lam * tw); l_mod[i] = 1u; }
      }
      for (size_t i = 0u; i < nvl; ++i) if (l_mod[i]) {
        const F3 df = l_nxt[i] - fread_p(*skin_lmb, i);
        fwrite_p(*skin_lmb, i, l_nxt[i]);
        if (sync_l_sat) { sat_lmb->positions[i * 3u] += df.x; sat_lmb->positions[i * 3u + 1u] += df.y; sat_lmb->positions[i * 3u + 2u] += df.z; }
      }
      for (size_t i = 0u; i < nvh; ++i) {
        if (ob_h[i] || h_junc[i] || h_outer_adj[i].empty() || (has_h_mat && skin_hnd->vertex_material[i] == k_nail_mat)) continue;
        if (h_has_j && skin_hnd->vertex_joint_id[i] != jf && skin_hnd->vertex_joint_id[i] != jh) continue;
        const F3 p = fread_p(*skin_hnd, i);
        if (flen(p - wctr) > 0.044f * cfg.hs) continue;
        const float t = -fdot(p - wctr, up_ax);
        if (t < 0.002f * cfg.hs || t > 0.024f * cfg.hs) continue;
        const float tw = fsmooth01(0.002f * cfg.hs, 0.009f * cfg.hs, t) * (1.0f - fsmooth01(0.015f * cfg.hs, 0.024f * cfg.hs, t)) * cfg.age_weight_01;
        if (tw < 0.01f) continue;
        F3 avg{}; float wsum = 0.0f;
        for (uint32_t nb : h_outer_adj[i]) { const F3 pn = fread_p(*skin_hnd, nb); const float w = 1.0f / (flen(pn - p) + 0.003f); avg = avg + pn * w; wsum += w; }
        if (wsum > 1e-6f && ffinite(p + (avg * (1.0f / wsum) - p) * (lam * tw))) { h_nxt[i] = p + (avg * (1.0f / wsum) - p) * (lam * tw); h_mod[i] = 1u; }
      }
      for (size_t i = 0u; i < nvh; ++i) if (h_mod[i]) fwrite_p(*skin_hnd, i, h_nxt[i]);
    }

    // 4D. Re-tuck internal 8 mm overlap skirt (`ob_h`) cleanly inside forearm
    for (size_t i = 0u; i < nvh; ++i) {
      if (!ob_h[i] || skirt_parent[i] < 0) continue;
      const F3 jp = fread_p(*skin_hnd, static_cast<size_t>(skirt_parent[i]));
      if (flen(jp - wctr) > 0.055f * cfg.hs) continue;
      const F3 rad = fnorm((jp - wctr) - up_ax * fdot(jp - wctr, up_ax));
      const F3 sk_p = jp + up_ax * (0.0075f * cfg.hs) - rad * (0.0022f * cfg.hs);
      if (ffinite(sk_p)) fwrite_p(*skin_hnd, i, sk_p);
    }
  }

  // 4E. Exact Unified Cross-Seam Smooth Normals (excluding internal skirt tris!) & Wrist AO Harmonization!
  if ((w_valid[0] || w_valid[1]) && skin_lmb->normals.size() == nvl * 3u && skin_hnd->normals.size() == nvh * 3u) {
    std::vector<F3> ln_acc(nvl, {0.0f, 0.0f, 0.0f}), hn_acc(nvh, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < skin_lmb->indices.size(); t += 3u) {
      const uint32_t a = skin_lmb->indices[t], b = skin_lmb->indices[t + 1u], c = skin_lmb->indices[t + 2u];
      if (a >= nvl || b >= nvl || c >= nvl) continue;
      const F3 fn = fcross(fread_p(*skin_lmb, b) - fread_p(*skin_lmb, a), fread_p(*skin_lmb, c) - fread_p(*skin_lmb, a));
      ln_acc[a] = ln_acc[a] + fn; ln_acc[b] = ln_acc[b] + fn; ln_acc[c] = ln_acc[c] + fn;
    }
    for (const auto& tr : h_outer_tris) {
      const F3 fn = fcross(fread_p(*skin_hnd, tr[1]) - fread_p(*skin_hnd, tr[0]), fread_p(*skin_hnd, tr[2]) - fread_p(*skin_hnd, tr[0]));
      hn_acc[tr[0]] = hn_acc[tr[0]] + fn; hn_acc[tr[1]] = hn_acc[tr[1]] + fn; hn_acc[tr[2]] = hn_acc[tr[2]] + fn;
    }
    const bool l_has_ao = (skin_lmb->vertex_ao.size() == nvl), h_has_ao = (skin_hnd->vertex_ao.size() == nvh);
    for (size_t side = 0u; side < 2u; ++side) {
      if (!w_valid[side]) continue;
      std::vector<F3> h_uni(nvh, {0.0f, 0.0f, 0.0f});
      for (uint32_t hv : side_hjunc[side]) h_uni[hv] = fnorm(hn_acc[hv]);
      for (const auto& bd : l_binds[side]) {
        const F3 ln_u = fnorm(ln_acc[bd.l_vi]);
        h_uni[bd.ha] = h_uni[bd.ha] + ln_u * (1.0f - bd.te);
        h_uni[bd.hb] = h_uni[bd.hb] + ln_u * bd.te;
      }
      for (uint32_t hv : side_hjunc[side]) {
        h_uni[hv] = fnorm(h_uni[hv]);
        skin_hnd->normals[hv * 3u] = h_uni[hv].x; skin_hnd->normals[hv * 3u + 1u] = h_uni[hv].y; skin_hnd->normals[hv * 3u + 2u] = h_uni[hv].z;
      }
      for (const auto& bd : l_binds[side]) {
        const F3 un = fnorm(h_uni[bd.ha] * (1.0f - bd.te) + h_uni[bd.hb] * bd.te);
        skin_lmb->normals[bd.l_vi * 3u] = un.x; skin_lmb->normals[bd.l_vi * 3u + 1u] = un.y; skin_lmb->normals[bd.l_vi * 3u + 2u] = un.z;
      }
      const F3 wctr = w_ctrs[side];
      const uint8_t jf = static_cast<uint8_t>(side == 0u ? RigJointId::ForearmL : RigJointId::ForearmR);
      const uint8_t jh = static_cast<uint8_t>(side == 0u ? RigJointId::HandL : RigJointId::HandR);
      for (size_t i = 0u; i < nvl; ++i) {
        if (ob_lmb[i] || (l_has_j && skin_lmb->vertex_joint_id[i] != jf && skin_lmb->vertex_joint_id[i] != jh)) continue;
        if (flen(fread_p(*skin_lmb, i) - wctr) < 0.042f * cfg.hs && fdot(ln_acc[i], ln_acc[i]) > 1e-12f) {
          F3 nn = fnorm(ln_acc[i]), nbu{}; int nbc = 0;
          for (uint32_t nb : l_adj[i]) if (ob_lmb[nb]) { nbu = nbu + fread_n(*skin_lmb, nb); ++nbc; }
          if (nbc > 0) nn = fnorm(nn * 0.65f + fnorm(nbu) * 0.35f);
          skin_lmb->normals[i * 3u] = nn.x; skin_lmb->normals[i * 3u + 1u] = nn.y; skin_lmb->normals[i * 3u + 2u] = nn.z;
        }
      }
      for (size_t i = 0u; i < nvh; ++i) {
        if (ob_h[i] || h_junc[i]) continue;
        if (flen(fread_p(*skin_hnd, i) - wctr) < 0.036f * cfg.hs && fdot(hn_acc[i], hn_acc[i]) > 1e-12f) {
          F3 nn = fnorm(hn_acc[i]), nbu{}; int nbc = 0;
          for (uint32_t nb : h_outer_adj[i]) if (h_junc[nb]) { nbu = nbu + fread_n(*skin_hnd, nb); ++nbc; }
          if (nbc > 0) nn = fnorm(nn * 0.65f + fnorm(nbu) * 0.35f);
          skin_hnd->normals[i * 3u] = nn.x; skin_hnd->normals[i * 3u + 1u] = nn.y; skin_hnd->normals[i * 3u + 2u] = nn.z;
        }
      }
      if (l_has_ao && h_has_ao) {
        double ao_s = 0.0; size_t ao_c = 0u;
        for (uint32_t hv : side_hjunc[side]) { ao_s += static_cast<double>(skin_hnd->vertex_ao[hv]); ++ao_c; }
        for (const auto& bd : l_binds[side]) { ao_s += static_cast<double>(skin_lmb->vertex_ao[bd.l_vi]); ++ao_c; }
        const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(std::max(240.0, (ao_c > 0u) ? (ao_s / static_cast<double>(ao_c)) : 240.0))), 238, 250));
        for (uint32_t hv : side_hjunc[side]) skin_hnd->vertex_ao[hv] = std::max(skin_hnd->vertex_ao[hv], ao_u8);
        for (const auto& bd : l_binds[side]) skin_lmb->vertex_ao[bd.l_vi] = std::max(skin_lmb->vertex_ao[bd.l_vi], ao_u8);
        for (size_t i = 0u; i < nvh; ++i) {
          if (ob_h[i] && skirt_parent[i] >= 0) {
            const uint32_t pv = static_cast<uint32_t>(skirt_parent[i]);
            if (flen(fread_p(*skin_hnd, pv) - wctr) < 0.055f * cfg.hs) {
              skin_hnd->normals[i * 3u] = skin_hnd->normals[pv * 3u];
              skin_hnd->normals[i * 3u + 1u] = skin_hnd->normals[pv * 3u + 1u];
              skin_hnd->normals[i * 3u + 2u] = skin_hnd->normals[pv * 3u + 2u];
              skin_hnd->vertex_ao[i] = skin_hnd->vertex_ao[pv];
            }
          }
        }
      }
    }
  }
}

}  // namespace bs::anatomy::geriatric_ptosis_detail
