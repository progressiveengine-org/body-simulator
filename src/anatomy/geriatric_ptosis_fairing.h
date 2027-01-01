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

struct F3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline F3 operator+(const F3& a, const F3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline F3 operator-(const F3& a, const F3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline F3 operator*(const F3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float fdot(const F3& a, const F3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline F3 fcross(const F3& a, const F3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float flen(const F3& a) noexcept { return std::sqrt(std::max(0.0f, fdot(a, a))); }
inline F3 fnorm(const F3& a) noexcept {
  const float l = flen(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : F3{0.0f, 1.0f, 0.0f};
}
inline bool ffinite(const F3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline float fclamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float fsmooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : fclamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint64_t fedge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}

inline int64_t fcell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline F3 fread_p(const ProceduralBoneMesh& m, size_t i) noexcept {
  return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
}

inline void fwrite_p(ProceduralBoneMesh& m, size_t i, const F3& p) noexcept {
  m.positions[i * 3u] = p.x;
  m.positions[i * 3u + 1u] = p.y;
  m.positions[i * 3u + 2u] = p.z;
}

inline F3 fread_n(const ProceduralBoneMesh& m, size_t i) noexcept {
  return (m.normals.size() == m.positions.size())
             ? fnorm({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]})
             : F3{0.0f, 1.0f, 0.0f};
}

inline bool is_pelvis_or_thigh_joint(const ProceduralBoneMesh& m, size_t i) noexcept {
  const size_t nv = m.positions.size() / 3u;
  if (m.vertex_joint_id.size() != nv) return true;
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_tl = static_cast<uint8_t>(RigJointId::ThighL);
  const uint8_t j_tr = static_cast<uint8_t>(RigJointId::ThighR);
  const uint8_t ja = m.vertex_joint_id[i];
  const uint8_t jb = (m.vertex_joint_id_b.size() == nv) ? m.vertex_joint_id_b[i] : ja;
  const bool a_ok = (ja == j_pe || ja == j_tl || ja == j_tr);
  const bool b_ok = (jb == j_pe || jb == j_tl || jb == j_tr);
  // Exclude hands, forearms, shins, and feet completely
  const uint8_t j_ll = static_cast<uint8_t>(RigJointId::LowerLegL);
  const uint8_t j_lr = static_cast<uint8_t>(RigJointId::LowerLegR);
  if (ja == j_ll || ja == j_lr || jb == j_ll || jb == j_lr) return false;
  return a_ok && b_ok;
}

/// Seated posterior gluteal & proximal hamstring cushion-support flattening.
/// Evaluates the exact same C2 spatial field across Torso/Limbs Skin + SAT so the hip seam
/// stays 0.000 mm welded while the seated underside settles naturally onto a soft cushion.
inline bool apply_seated_cushion_glute_flattening(
    ProceduralSkeleton& skel,
    const F3& pel_origin,
    const F3& h_right,
    const F3& h_fwd,
    float hs,
    float seat_weight_01,
    F3& out_seat_ref_origin,
    float& out_seat_y_level) {
  out_seat_ref_origin = pel_origin;
  out_seat_y_level = -1e9f;
  if (seat_weight_01 <= 1e-3f) return false;

  const ProceduralBoneMesh* skin_tor = nullptr;
  const ProceduralBoneMesh* skin_lmb = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso") skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs" || pt.name == "Skin_Limbs") skin_lmb = &pt;
  }
  if (!skin_tor && !skin_lmb) return false;

  // Measure live seated gluteal floor (y_gl_min) & hip/thigh sagittal reference from posed skin.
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
      const float x_lat = std::fabs(fdot(rel, h_right));
      const float z_fwd = fdot(rel, h_fwd);
      if (x_lat < 0.24f * hs && z_fwd > -0.18f * hs && z_fwd < 0.16f * hs) {
        if (p.y < y_gl_min) y_gl_min = p.y;
        cx_s += static_cast<double>(p.x);
        cz_s += static_cast<double>(p.z);
        ++gl_cnt;
      }
    }
  };
  scan_floor(skin_tor);
  scan_floor(skin_lmb);
  if (gl_cnt < 16u || y_gl_min > 1e5f) return false;

  const F3 seat_ctr{
      static_cast<float>(cx_s / static_cast<double>(gl_cnt)),
      y_gl_min,
      static_cast<float>(cz_s / static_cast<double>(gl_cnt))};
  out_seat_ref_origin = seat_ctr;

  // Soft sofa-cushion contact level: gently compresses the sagging lower glute/subgluteal point
  // (~27 mm upward) into a smooth horizontal seat pad that transitions cleanly under the proximal
  // posterior hamstrings (eliminating the sharp hanging V-corner at the bottom-right glute edge!).
  const float y_pad_base = y_gl_min + 0.027f * hs * seat_weight_01;
  out_seat_y_level = y_pad_base;
  const float buf_m = 0.044f * hs;
  bool any_mod = false;

  for (auto& pt : skel.parts) {
    const bool is_target =
        (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso" ||
         pt.name == "Adipose_TorsoSubcutaneous" ||
         pt.name == "Skin_IntegumentLimbs" || pt.name == "Skin_Limbs" ||
         pt.name == "Adipose_LimbsGluteal");
    if (!is_target) continue;
    const size_t nv = pt.positions.size() / 3u;
    if (nv < 12u) continue;
    const bool is_sat = (pt.name.rfind("Adipose_", 0) == 0);
    const float sat_off = is_sat ? (0.0020f * hs) : 0.0f;

    for (size_t i = 0u; i < nv; ++i) {
      if (!is_pelvis_or_thigh_joint(pt, i)) continue;
      F3 p = fread_p(pt, i);
      if (!ffinite(p)) continue;
      const F3 rel = p - seat_ctr;
      const float x_s = fdot(rel, h_right);
      const float ax = std::fabs(x_s);
      const float z_f = fdot(rel, h_fwd);

      // Active across posterior glutes & proximal-to-mid posterior thighs, fading smoothly
      // before the popliteal fossa / knees (z_f ~ 0.24..0.33 m).
      const float w_z = fsmooth01(-0.18f * hs, -0.10f * hs, z_f) *
                        (1.0f - fsmooth01(0.18f * hs, 0.30f * hs, z_f));
      const float w_x = 1.0f - fsmooth01(0.20f * hs, 0.27f * hs, ax);
      const float w_zone = w_z * w_x * seat_weight_01;
      if (w_zone < 1e-3f) continue;

      // Cushion profile rises very gently under the flexed anterior-proximal thighs so the
      // glute-to-hamstring underside forms one continuous convex resting contour.
      const float dz_th = std::max(0.0f, z_f - 0.04f * hs);
      const float y_cush = y_pad_base + sat_off + 0.14f * dz_th - 0.006f * hs * fsmooth01(0.11f * hs, 0.21f * hs, ax);
      const float gap = p.y - y_cush;
      if (gap < buf_m) {
        const float tc = fclamp01(1.0f - std::max(0.0f, gap) / buf_m);
        // C2 quintic cushion transition (`t^3 * (10 - 15t + 6t^2)`) plus exact unilateral floor
        const float q5 = tc * tc * tc * (10.0f - 15.0f * tc + 6.0f * tc * tc);
        const float dy_up = std::min(0.046f * hs, (0.42f * buf_m * q5 + std::max(0.0f, -gap)) * w_zone);
        if (dy_up > 1e-5f) {
          p.y += dy_up;
          // Subtle volume-conserving lateral cushion splay (strictly zero at midline cleft!)
          const float sgn_x = (x_s >= 0.0f) ? 1.0f : -1.0f;
          const float mid_g = fsmooth01(0.025f * hs, 0.075f * hs, ax);
          p = p + h_right * (sgn_x * 0.22f * dy_up * mid_g);
          // Slight rearward cushion rounding on the posterior subgluteal transition
          const float w_post_c = (1.0f - fsmooth01(0.02f * hs, 0.12f * hs, z_f));
          p = p - h_fwd * (0.10f * dy_up * w_post_c);
          if (ffinite(p)) {
            fwrite_p(pt, i, p);
            any_mod = true;
          }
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

    // Protect upper neck collar strictly
    const float neck_safe = 1.0f - fsmooth01(1.415f, 1.448f, loc.y);
    if (neck_safe < 1e-3f) return 0.0f;

    // 1. Full deltoid cap / glenohumeral flexion crease / upper-arm / axilla cross-seam fairing!
    //    Wide radial envelope (rn < 0.155) covers deep anterior deltoid Z-fold overhangs in #06 lean!
    for (size_t si = 0u; si < 2u; ++si) {
      if (!cfg.arm_valid[si] || cfg.arm_len[si] < 0.14f) continue;
      const F3 rel = p - cfg.arm_sh[si];
      const float ta = fdot(rel, cfg.arm_axis[si]) / cfg.arm_len[si];
      const F3 rad = rel - cfg.arm_axis[si] * (ta * cfg.arm_len[si]);
      const float rn = flen(rad) * inv_h;
      if (ta > -0.42f && ta < 0.88f && rn < 0.155f) {
        const float w_ta = fsmooth01(-0.42f, -0.10f, ta) * (1.0f - fsmooth01(0.60f, 0.88f, ta));
        const float w_r = 1.0f - fsmooth01(0.098f, 0.155f, rn);
        const float w_ax = fsmooth01(0.102f, 0.142f, axl);
        const float w_sh = 0.96f * w_ta * w_r * w_ax * neck_safe;
        if (w_sh > act) act = w_sh;
        if (ta > -0.36f && ta < 0.56f && w_sh > 0.15f) out_sh_flag = 1u;
      }
    }

    // 2. Female anterior/lateral breast wall, pedicle & hanging lower pouch fairing
    //    Strong along the lateral/medial attachment skirt; gentle on rounded teardrop lower dome
    //    so volume-preserving fairing erases creases without deflating the lower pouch!
    if (is_tor && cfg.is_female && loc.y > 0.72f && loc.y < 1.38f && axl > 0.010f && axl < 0.180f && loc.z > -0.025f) {
      const float w_bx = fsmooth01(0.010f, 0.034f, axl) * (1.0f - fsmooth01(0.152f, 0.180f, axl));
      const float w_by = fsmooth01(0.72f, 0.84f, loc.y) * (1.0f - fsmooth01(1.33f, 1.38f, loc.y));
      const float w_bz = fsmooth01(-0.025f, 0.032f, loc.z);
      const float w_lat_b = 0.56f + 0.36f * fsmooth01(0.102f, 0.138f, axl);
      act = std::max(act, w_lat_b * w_bx * w_by * w_bz * neck_safe);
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

    // 4. Seated posterior glute / subgluteal / proximal-thigh underside cross-seam fairing!
    if (cfg.is_seated && cfg.seat_y > -1e5f && is_pelvis_or_thigh_joint(m, i)) {
      const F3 rs = p - cfg.seat_ctr;
      const float z_f = fdot(rs, cfg.seat_fwd);
      const float dy_s = p.y - cfg.seat_y;
      if (dy_s > -0.055f * cfg.hs && dy_s < 0.125f * cfg.hs && z_f > -0.18f * cfg.hs && z_f < 0.28f * cfg.hs) {
        const float wy = 1.0f - fsmooth01(0.045f * cfg.hs, 0.125f * cfg.hs, dy_s);
        const float wz = fsmooth01(-0.18f * cfg.hs, -0.10f * cfg.hs, z_f) *
                         (1.0f - fsmooth01(0.16f * cfg.hs, 0.28f * cfg.hs, z_f));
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
  pos_init.reserve(est_n);
  pos_now.reserve(est_n);
  ref_nrm.reserve(est_n);
  act.reserve(est_n);
  locked.reserve(est_n);
  pmask.reserve(est_n);
  sh_zone.reserve(est_n);

  const float weld_cell = 0.0025f * cfg.hs;
  const float inv_wcell = 1.0f / std::max(1e-4f, weld_cell);
  const float weld_r2 = (0.0016f * cfg.hs) * (0.0016f * cfg.hs);
  std::unordered_map<int64_t, std::vector<uint32_t>> tor_bnd_hash;
  tor_bnd_hash.reserve(2048u);

  // Add Skin_IntegumentTorso nodes
  {
    const size_t nv = skin_tor->positions.size() / 3u;
    v2n[0].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const F3 p = fread_p(*skin_tor, i);
      const F3 n = fread_n(*skin_tor, i);
      uint8_t shf = 0u;
      const float av = eval_activity(*skin_tor, i, p, true, shf);
      const uint32_t nid = static_cast<uint32_t>(pos_now.size());
      pos_init.push_back(p);
      pos_now.push_back(p);
      ref_nrm.push_back(n);
      act.push_back(av);
      locked.push_back(ob_tor[i] ? 1u : 0u);  // Unlocks if welded to Limbs below!
      pmask.push_back(1u);
      sh_zone.push_back(shf);
      if (ob_tor[i]) {
        const int ix = static_cast<int>(std::floor(p.x * inv_wcell));
        const int iy = static_cast<int>(std::floor(p.y * inv_wcell));
        const int iz = static_cast<int>(std::floor(p.z * inv_wcell));
        tor_bnd_hash[fcell_key(ix, iy, iz)].push_back(nid);
      }
      v2n[0][i] = nid;
    }
  }
  // Add Skin_IntegumentLimbs nodes, welding Torso/Limbs boundary vertices via 27-cell spatial lookup!
  {
    const size_t nv = skin_lmb->positions.size() / 3u;
    v2n[1].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const F3 p = fread_p(*skin_lmb, i);
      const F3 n = fread_n(*skin_lmb, i);
      uint8_t shf = 0u;
      const float av = eval_activity(*skin_lmb, i, p, false, shf);
      uint32_t nid = UINT32_MAX;
      if (ob_lmb[i]) {
        const int cx = static_cast<int>(std::floor(p.x * inv_wcell));
        const int cy = static_cast<int>(std::floor(p.y * inv_wcell));
        const int cz = static_cast<int>(std::floor(p.z * inv_wcell));
        float best_d2 = weld_r2;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const auto it = tor_bnd_hash.find(fcell_key(cx + dx, cy + dy, cz + dz));
              if (it == tor_bnd_hash.end()) continue;
              for (uint32_t cand : it->second) {
                const F3 dd = pos_now[cand] - p;
                const float d2 = fdot(dd, dd);
                if (d2 < best_d2) { best_d2 = d2; nid = cand; }
              }
            }
          }
        }
        if (nid != UINT32_MAX) {
          locked[nid] = 0u;  // Interior welded seam between Torso & Limbs: unlock for C2 fairing!
          act[nid] = std::max(act[nid], av);
          ref_nrm[nid] = fnorm(ref_nrm[nid] + n);
          pmask[nid] |= 2u;
          sh_zone[nid] |= shf;
        }
      }
      if (nid == UINT32_MAX) {
        nid = static_cast<uint32_t>(pos_now.size());
        pos_init.push_back(p);
        pos_now.push_back(p);
        ref_nrm.push_back(n);
        act.push_back(av);
        locked.push_back(ob_lmb[i] ? 1u : 0u);  // True open wrist/ankle cuffs stay strictly locked!
        pmask.push_back(2u);
        sh_zone.push_back(shf);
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

  // Stage 0: Anterior Glenohumeral Flexion V-Canyon Convex Bridge (strictly for flexed arms where
  // `dot(arm_axis, n_chest) > 0.35`, e.g. #06 forward-leaning vertical hanging arms!):
  // DQS/LBS bends the anterior deltoid-to-biceps junction inward by ~30 mm into a deep horizontal
  // V-canyon between the deltoid cap (ta ~ 0.00..0.10) and proximal biceps (ta ~ 0.34..0.44).
  // Measure live upper/lower azimuthal radial rings around each humerus axis and smoothly lift the
  // collapsed anterior canyon radially outward onto the C2 chord bridge, then relax across the seam!
  std::vector<float> canyon_w(nn, 0.0f);
  for (size_t si = 0u; si < 2u; ++si) {
    if (!cfg.arm_valid[si] || cfg.arm_len[si] < 0.14f) continue;
    const float flex_cos = fdot(cfg.arm_axis[si], cfg.n_chest);
    const float flex_w = fsmooth01(0.35f, 0.80f, flex_cos) * cfg.age_weight_01;
    if (flex_w <= 1e-3f) continue;

    const F3 ax = cfg.arm_axis[si];
    const float sgn_s = (si == 0u) ? 1.0f : -1.0f;
    F3 e_lat = cfg.r_chest * sgn_s - ax * fdot(cfg.r_chest * sgn_s, ax);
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
        e_lat = fnorm(cfg.r_chest * sgn_s - skin_ax * fdot(cfg.r_chest * sgn_s, skin_ax));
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
      if (ta < 0.02f || ta > 0.42f) continue;
      const F3 rad = rel - skin_ax * (ta * skin_len);
      const float rl = flen(rad);
      if (rl < 0.004f * cfg.hs || rl > 0.110f * cfg.hs) continue;
      const F3 rhat = rad * (1.0f / rl);
      const float front_dot = fdot(rhat, e_ant);
      const float lat_dot = fdot(rhat, e_lat);
      // Lift anterior + anterolateral shoulder flexion V-canyon (avoid pushing medial chest wall!)
      const float w_front = fsmooth01(-0.18f, 0.32f, front_dot) * fsmooth01(-0.55f, -0.05f, lat_dot);
      if (w_front <= 1e-3f) continue;
      const float w_ta = fsmooth01(0.02f, 0.12f, ta) * (1.0f - fsmooth01(0.30f, 0.42f, ta));
      const float rx = fdot(rad, e_lat), ry = fdot(rad, e_ant);
      float phi = std::atan2(ry, rx);
      if (phi < 0.0f) phi += kTwoPi;
      const float t_lerp = fclamp01((ta - 0.06f) / (0.36f - 0.06f));
      const float rt = sample_ring(r_top, phi);
      const float rb = sample_ring(r_bot, phi);
      // Smooth continuous anatomical bridge across anterior deltoid-to-biceps junction
      const float r_target = (rt * (1.0f - t_lerp) + rb * t_lerp) - 0.0020f * cfg.hs;
      if (rl < r_target) {
        const float lift = std::min(0.046f * cfg.hs, (r_target - rl) * w_ta * w_front * flex_w * cuff_safe[u]);
        const F3 cand = pos_now[u] + rhat * lift;
        if (ffinite(cand)) {
          pos_now[u] = cand;
          canyon_w[u] = std::max(canyon_w[u], fclamp01(w_ta * w_front * flex_w));
        }
      }
    }
  }

  // Smoothly dilate & relax bridged shoulder V-canyon zone (10 passes chord-weighted Laplacian)
  {
    bool any_can = false;
    for (size_t u = 0u; u < nn; ++u) if (canyon_w[u] > 0.05f) { any_can = true; break; }
    if (any_can) {
      for (int dr = 0; dr < 3; ++dr) {
        std::vector<float> nxt_c = canyon_w;
        for (size_t u = 0u; u < nn; ++u) {
          if (canyon_w[u] <= 0.04f) continue;
          for (uint32_t nb : adj[u]) {
            if (!locked[nb] && sh_zone[nb]) nxt_c[nb] = std::max(nxt_c[nb], canyon_w[u] * 0.74f);
          }
        }
        canyon_w.swap(nxt_c);
      }
      for (int pass = 0; pass < 10; ++pass) {
        std::vector<F3> pos_nxt = pos_now;
        for (size_t u = 0u; u < nn; ++u) {
          if (locked[u] || canyon_w[u] <= 0.02f || adj[u].empty()) continue;
          F3 avg{};
          float wsum = 0.0f;
          for (uint32_t nb : adj[u]) {
            const float w = 1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f);
            avg = avg + pos_now[nb] * w;
            wsum += w;
          }
          if (wsum > 1e-6f) {
            avg = avg * (1.0f / wsum);
            const F3 cand = pos_now[u] + (avg - pos_now[u]) * (0.42f * canyon_w[u] * cuff_safe[u]);
            if (ffinite(cand)) pos_nxt[u] = cand;
          }
        }
        pos_now.swap(pos_nxt);
      }
    }
  }

  // Stage 1: Adaptive Anti-Self-Fold Unfolding (up to 24 passes strictly on folded/inverted
  // creases in active zones, with 2-ring dilation to pull out deep 180-deg shoulder Z-folds!)
  std::vector<F3> tri_n(tris.size());
  std::vector<F3> vn_acc(nn);
  std::vector<float> fold_w(nn, 0.0f);
  std::vector<float> fold_hist(nn, 0.0f);
  for (int pass = 0; pass < 24; ++pass) {
    std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
    std::fill(fold_w.begin(), fold_w.end(), 0.0f);
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      tri_n[ti] = fnorm(fn);
      vn_acc[tr[0]] = vn_acc[tr[0]] + fn;
      vn_acc[tr[1]] = vn_acc[tr[1]] + fn;
      vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
    }
    bool any_fold = false;
    for (const auto& kv : ef_map) {
      const auto& ep = kv.second;
      if (ep.t1 == UINT32_MAX) continue;
      const float d = fdot(tri_n[ep.t0], tri_n[ep.t1]);
      if (d < 0.62f) {
        const float fw = fclamp01((0.62f - d) / 0.90f);
        if (!locked[ep.u] && act[ep.u] > 0.04f) { fold_w[ep.u] = std::max(fold_w[ep.u], fw); any_fold = true; }
        if (!locked[ep.v] && act[ep.v] > 0.04f) { fold_w[ep.v] = std::max(fold_w[ep.v], fw); any_fold = true; }
      }
    }
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const F3 avn = fnorm(vn_acc[tr[0]] + vn_acc[tr[1]] + vn_acc[tr[2]]);
      const float td = fdot(tri_n[ti], avn);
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
      const F3 vn = fnorm(vn_acc[u]);
      const float nd = fdot(vn, ref_nrm[u]);
      if (nd < 0.45f) {
        fold_w[u] = std::max(fold_w[u], fclamp01((0.45f - nd) / 0.85f));
        any_fold = true;
      }
    }
    if (!any_fold) break;
    // 2-ring dilation so deep overhanging Z-fold lips on 4x subdivided shoulders unfold coherently!
    std::vector<float> fw_dil = fold_w;
    for (int dr = 0; dr < 2; ++dr) {
      const float decay = (dr == 0) ? 0.72f : 0.55f;
      std::vector<float> fw_nxt = fw_dil;
      for (size_t u = 0u; u < nn; ++u) {
        if (fw_dil[u] <= 0.05f) continue;
        for (uint32_t nb : adj[u]) {
          if (!locked[nb] && act[nb] > 0.02f) fw_nxt[nb] = std::max(fw_nxt[nb], fw_dil[u] * decay);
        }
      }
      fw_dil.swap(fw_nxt);
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (fw_dil[u] > fold_hist[u]) fold_hist[u] = fw_dil[u];
    }
    std::vector<F3> pos_nxt = pos_now;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || fw_dil[u] <= 0.02f || adj[u].empty()) continue;
      F3 avg{};
      float wsum = 0.0f;
      for (uint32_t nb : adj[u]) {
        const float w = 1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f);
        avg = avg + pos_now[nb] * w;
        wsum += w;
      }
      if (wsum > 1e-6f) {
        avg = avg * (1.0f / wsum);
        const float lam = 0.58f * fw_dil[u] * std::min(1.0f, act[u] * 2.20f);
        const F3 cand = pos_now[u] + (avg - pos_now[u]) * lam;
        if (ffinite(cand)) pos_nxt[u] = cand;
      }
    }
    pos_now.swap(pos_nxt);
  }

  // Stage 1B: Dedicated anterior shoulder/deltoid flexion-crease relaxation strictly on
  // shoulder nodes that experienced Z-fold collapse (flattens overhanging shelf into C2 curve!)
  {
    std::vector<float> sh_relax(nn, 0.0f);
    bool any_sh_fold = false;
    for (size_t u = 0u; u < nn; ++u) {
      if (!locked[u] && sh_zone[u] && fold_hist[u] > 0.12f) {
        sh_relax[u] = fold_hist[u] * act[u];
        any_sh_fold = true;
      }
    }
    if (any_sh_fold) {
      for (int dr = 0; dr < 3; ++dr) {
        std::vector<float> nxt_r = sh_relax;
        for (size_t u = 0u; u < nn; ++u) {
          if (sh_relax[u] <= 0.04f) continue;
          for (uint32_t nb : adj[u]) {
            if (!locked[nb] && sh_zone[nb]) nxt_r[nb] = std::max(nxt_r[nb], sh_relax[u] * 0.72f);
          }
        }
        sh_relax.swap(nxt_r);
      }
      for (int pass = 0; pass < 8; ++pass) {
        std::vector<F3> pos_nxt = pos_now;
        for (size_t u = 0u; u < nn; ++u) {
          if (locked[u] || sh_relax[u] <= 0.02f || adj[u].empty()) continue;
          F3 avg{};
          float wsum = 0.0f;
          for (uint32_t nb : adj[u]) {
            const float w = 1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f);
            avg = avg + pos_now[nb] * w;
            wsum += w;
          }
          if (wsum > 1e-6f) {
            avg = avg * (1.0f / wsum);
            const F3 cand = pos_now[u] + (avg - pos_now[u]) * (0.42f * sh_relax[u]);
            if (ffinite(cand)) pos_nxt[u] = cand;
          }
        }
        pos_now.swap(pos_nxt);
      }
    }
  }

  // Stage 2: Strictly Volume-Preserving Chord-Weighted Taubin Cross-Seam Fairing (+0.34 / -0.355,
  // |mu| > lambda guarantees zero shrinkage of rounded teardrop breasts and deltoid caps!)
  for (int it = 0; it < 8; ++it) {
    const float lam = ((it & 1) == 0) ? 0.34f : -0.355f;
    std::vector<F3> pos_nxt = pos_now;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || act[u] <= 0.01f || adj[u].empty()) continue;
      F3 avg{};
      float wsum = 0.0f;
      for (uint32_t nb : adj[u]) {
        const float w = 1.0f / (flen(pos_now[nb] - pos_now[u]) + 0.004f);
        avg = avg + pos_now[nb] * w;
        wsum += w;
      }
      if (wsum > 1e-6f) {
        avg = avg * (1.0f / wsum);
        const F3 cand = pos_now[u] + (avg - pos_now[u]) * (lam * act[u]);
        if (ffinite(cand)) pos_nxt[u] = cand;
      }
    }
    pos_now.swap(pos_nxt);
  }

  // Cap displacement cleanly proportional to activity (expanded strictly for unfolded/bridged shoulder canyons!)
  for (size_t u = 0u; u < nn; ++u) {
    if (locked[u]) { pos_now[u] = pos_init[u]; continue; }
    const F3 d = pos_now[u] - pos_init[u];
    const float dl = flen(d);
    const float sh_boost = std::max(fold_hist[u], canyon_w[u]);
    const float sh_extra = (sh_zone[u] && sh_boost > 0.04f) ? (0.036f * sh_boost) : (0.008f * fold_hist[u]);
    const float cap = (0.020f + sh_extra) * cfg.hs * std::max(act[u], canyon_w[u]);
    if (dl > cap && dl > 1e-7f) pos_now[u] = pos_init[u] + d * (cap / dl);
  }

  // Stage 3: Unified smooth area-weighted normals across the welded Torso+Limbs graph!
  std::fill(vn_acc.begin(), vn_acc.end(), F3{0.0f, 0.0f, 0.0f});
  for (const auto& tr : tris) {
    const F3 fn = fcross(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
    vn_acc[tr[0]] = vn_acc[tr[0]] + fn;
    vn_acc[tr[1]] = vn_acc[tr[1]] + fn;
    vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
  }
  for (size_t u = 0u; u < nn; ++u) {
    vn_acc[u] = (fdot(vn_acc[u], vn_acc[u]) > 1e-12f) ? fnorm(vn_acc[u]) : ref_nrm[u];
  }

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
}

}  // namespace bs::anatomy::geriatric_ptosis_detail
