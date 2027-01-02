// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 1: Heart, Pericardium, 4 Valves, Coronaries, Conduction System & Great Vessels.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace viscera_detail;

namespace {

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

struct PreparedSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  int target_group = -1;  // 0=myo, 1=valves, 2=coronary, 3=vessels
  bool active = false;
};

/// Computes deterministic area-weighted smooth vertex normals (1T vs 8T bit-for-bit identical!).
std::vector<V3> compute_smooth_normals_det(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size();
  const size_t nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  if (nt >= 1200u) {
    std::vector<V3> face_cr(nt);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) face_cr[t] = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      nrm[a] = nrm[a] + face_cr[t]; nrm[bb] = nrm[bb] + face_cr[t]; nrm[c] = nrm[c] + face_cr[t];
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) nrm[i] = norm3(nrm[i]);
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      const V3 cr = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
      nrm[a] = nrm[a] + cr; nrm[bb] = nrm[bb] + cr; nrm[c] = nrm[c] + cr;
    }
    for (size_t i = 0u; i < nv; ++i) nrm[i] = norm3(nrm[i]);
  }
  return nrm;
}

void append_prepared_submesh(MeshAccum& dst, const PreparedSubmesh& sub) {
  const size_t nv = sub.pts.size();
  if (nv < 3u || sub.tris.size() < 3u) return;
  auto& m = dst.mesh;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.reserve(m.positions.size() + nv * 3u);
  m.normals.reserve(m.normals.size() + nv * 3u);
  m.vertex_ao.reserve(m.vertex_ao.size() + nv);
  m.vertex_material.reserve(m.vertex_material.size() + nv);
  m.vertex_joint_id.reserve(m.vertex_joint_id.size() + nv);
  m.vertex_joint_id_b.reserve(m.vertex_joint_id_b.size() + nv);
  m.vertex_joint_w_a.reserve(m.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    const V3& p = sub.pts[i];
    const V3& n = (i < sub.nrm.size()) ? sub.nrm[i] : V3{0.0f, 1.0f, 0.0f};
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
    m.vertex_ao.push_back((i < sub.ao.size()) ? sub.ao[i] : 220u);
    m.vertex_material.push_back((i < sub.mat.size()) ? sub.mat[i] : static_cast<uint8_t>(m.material));
    m.vertex_joint_id.push_back((i < sub.ja.size()) ? sub.ja[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 0.5f);
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
  }
}

void merge_mesh_accum(MeshAccum& dst, const MeshAccum& src) {
  const auto& sm = src.mesh;
  if (sm.positions.empty() || sm.indices.empty()) return;
  auto& dm = dst.mesh;
  const uint32_t base = static_cast<uint32_t>(dm.positions.size() / 3u);
  dm.positions.insert(dm.positions.end(), sm.positions.begin(), sm.positions.end());
  dm.normals.insert(dm.normals.end(), sm.normals.begin(), sm.normals.end());
  dm.vertex_ao.insert(dm.vertex_ao.end(), sm.vertex_ao.begin(), sm.vertex_ao.end());
  dm.vertex_material.insert(dm.vertex_material.end(), sm.vertex_material.begin(), sm.vertex_material.end());
  dm.vertex_joint_id.insert(dm.vertex_joint_id.end(), sm.vertex_joint_id.begin(), sm.vertex_joint_id.end());
  dm.vertex_joint_id_b.insert(dm.vertex_joint_id_b.end(), sm.vertex_joint_id_b.begin(), sm.vertex_joint_id_b.end());
  dm.vertex_joint_w_a.insert(dm.vertex_joint_w_a.end(), sm.vertex_joint_w_a.begin(), sm.vertex_joint_w_a.end());
  dm.indices.reserve(dm.indices.size() + sm.indices.size());
  for (uint32_t idx : sm.indices) dm.indices.push_back(base + idx);
}

/// Emits a watertight periodic closed fibrous annular ring torus (`kRing x kSeg` fixed morph=1 topology!).
void append_closed_annular_ring(
    MeshAccum& acc, const V3& ctr, const V3& axis_in, float major_rx, float major_ry,
    float tube_r, float saddle_amp, float senile_calc_w, bool posterior_mac_bias,
    BoneMaterialKind mat, uint8_t base_ao, uint8_t j_a, uint8_t j_b,
    const BoneSpatialHash* bone_hash, const V3& med_ctr) {
  constexpr int kRing = 24, kSeg = 8;
  const V3 ax = norm3(axis_in);
  const V3 u_ax = norm3(cross3((std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f}, ax));
  const V3 v_ax = norm3(cross3(ax, u_ax));
  const size_t nv = static_cast<size_t>(kRing * kSeg);
  PreparedSubmesh sub{};
  sub.pts.resize(nv); sub.mat.assign(nv, static_cast<uint8_t>(mat)); sub.ao.assign(nv, base_ao);
  sub.ja.assign(nv, j_a); sub.jb.assign(nv, j_b); sub.wa.assign(nv, 0.65f);
  for (int i = 0; i < kRing; ++i) {
    const float th = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kRing);
    const float ct = std::cos(th), st = std::sin(th);
    const V3 rad_dir = norm3(u_ax * ct + v_ax * st);
    const V3 ring_p = ctr + u_ax * (major_rx * ct) + v_ax * (major_ry * st) + ax * (saddle_amp * std::cos(2.0f * th));
    float calc_loc = 0.0f;
    if (senile_calc_w > 1e-4f) {
      calc_loc = senile_calc_w * (posterior_mac_bias ? smoothstep01(-0.20f, 0.65f, -st) : 1.0f) *
                 (0.55f + 0.45f * std::sin(th * 3.0f + 0.4f));
    }
    const float loc_r = tube_r * (1.0f + 0.24f * calc_loc);
    const uint8_t loc_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(base_ao + 18.0f * calc_loc)), 120, 255));
    for (int s = 0; s < kSeg; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSeg);
      V3 p = ring_p + (rad_dir * std::cos(ph) + ax * std::sin(ph)) * loc_r;
      if (bone_hash && !bone_hash->samples.empty()) {
        BoneSpatialHash::Sample bs{}; float bd = 0.0f;
        if (bone_hash->nearest(p, 0.020f, bs, bd) && bd < 0.014f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(p - bs.pos, push_dir);
          if (sd < 0.0030f) p = p + push_dir * std::min(0.010f, 0.0030f - sd);
        }
      }
      sub.pts[static_cast<size_t>(i * kSeg + s)] = p;
      sub.ao[static_cast<size_t>(i * kSeg + s)] = loc_ao;
    }
  }
  sub.tris.reserve(nv * 6u);
  for (int i = 0; i < kRing; ++i) {
    const int ni = (i + 1) % kRing;
    for (int s = 0; s < kSeg; ++s) {
      const int ns = (s + 1) % kSeg;
      const uint32_t a = static_cast<uint32_t>(i * kSeg + s), b = static_cast<uint32_t>(ni * kSeg + s);
      const uint32_t c = static_cast<uint32_t>(ni * kSeg + ns), d = static_cast<uint32_t>(i * kSeg + ns);
      sub.tris.insert(sub.tris.end(), {a, c, b, a, d, c});
    }
  }
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  append_prepared_submesh(acc, sub);
}
/// Builds the smooth double-walled Fibrous/Serous Pericardial Sac around the live heart point cloud.
void build_pericardial_sac(
    MeshAccum& acc, const std::vector<V3>& heart_pts, const V3& heart_ctr, const V3& apex_pt,
    PericardiumMode mode, const BoneSpatialHash* bone_hash, const V3& med_ctr) {
  if (mode == PericardiumMode::Off || heart_pts.size() < 40u) return;
  constexpr int kLat = 26, kLon = 36;
  std::vector<float> rad(static_cast<size_t>((kLat + 1) * kLon), 0.032f);
  float y_min_h = 1e9f;
  for (const auto& p : heart_pts) {
    y_min_h = std::min(y_min_h, p.y);
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    for (int dt = -1; dt <= 1; ++dt) {
      const int jt = std::clamp(it + dt, 0, kLat);
      for (int dp = -1; dp <= 1; ++dp) {
        const int jp = (ip + dp + kLon) % kLon;
        float& cell = rad[static_cast<size_t>(jt * kLon + jp)];
        cell = std::max(cell, r * ((dt == 0 && dp == 0) ? 1.0f : 0.94f));
      }
    }
  }
  for (int pass = 0; pass < 5; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 0; i <= kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon, jp = (j + 1) % kLon;
        float sum = rad[static_cast<size_t>(i * kLon + j)] * 2.0f + rad[static_cast<size_t>(i * kLon + jm)] + rad[static_cast<size_t>(i * kLon + jp)];
        float wt = 4.0f;
        if (i > 0) { sum += rad[static_cast<size_t>((i - 1) * kLon + j)]; wt += 1.0f; }
        if (i < kLat) { sum += rad[static_cast<size_t>((i + 1) * kLon + j)]; wt += 1.0f; }
        nxt[static_cast<size_t>(i * kLon + j)] = sum / wt;
      }
    }
    rad.swap(nxt);
  }
  for (const auto& p : heart_pts) {
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    rad[static_cast<size_t>(it * kLon + ip)] = std::max(rad[static_cast<size_t>(it * kLon + ip)], r + 0.0034f);
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 1; i < kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon, jp = (j + 1) % kLon;
        nxt[static_cast<size_t>(i * kLon + j)] =
            (rad[static_cast<size_t>(i * kLon + j)] * 2.0f + rad[static_cast<size_t>(i * kLon + jm)] +
             rad[static_cast<size_t>(i * kLon + jp)] + rad[static_cast<size_t>((i - 1) * kLon + j)] +
             rad[static_cast<size_t>((i + 1) * kLon + j)]) / 6.0f;
      }
    }
    rad.swap(nxt);
  }
  constexpr int kPLat = 28, kPLon = 48;
  const float thick_m = 0.0012f, diaph_floor = y_min_h - 0.0030f;
  const V3 ax_w = (mode == PericardiumMode::Windowed) ? norm3(V3{0.28f, -0.10f, 0.955f}) : V3{0.0f, 1.0f, 0.0f};
  const V3 ref_up = (mode == PericardiumMode::Windowed) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 ax_u = norm3(cross3(ref_up, ax_w));
  const V3 ax_v = norm3(cross3(ax_w, ax_u));
  auto sample_env_r = [&](const V3& dir) -> float {
    const float th = std::acos(std::clamp(dir.y, -1.0f, 1.0f));
    float ph = std::atan2(dir.z, dir.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const float ft = th / kPi * static_cast<float>(kLat), fp = ph / (2.0f * kPi) * static_cast<float>(kLon);
    const int t0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kLat - 1), t1 = t0 + 1;
    const float wt = std::clamp(ft - static_cast<float>(t0), 0.0f, 1.0f);
    const int p0 = ((static_cast<int>(std::floor(fp)) % kLon) + kLon) % kLon, p1 = (p0 + 1) % kLon;
    const float wp = fp - std::floor(fp);
    return (rad[static_cast<size_t>(t0 * kLon + p0)] * (1.0f - wp) + rad[static_cast<size_t>(t0 * kLon + p1)] * wp) * (1.0f - wt) +
           (rad[static_cast<size_t>(t1 * kLon + p0)] * (1.0f - wp) + rad[static_cast<size_t>(t1 * kLon + p1)] * wp) * wt;
  };

  // Ring range: skip polar cap `alpha < alpha_min` (either anterior surgical window OR superior great-vessel collar!)
  const float alpha_min = (mode == PericardiumMode::Windowed) ? 0.68f : 0.34f;
  const float alpha_max = kPi - 0.04f;
  const size_t grid_n = static_cast<size_t>((kPLat + 1) * kPLon);
  std::vector<V3> pts(grid_n * 2u);
  std::vector<uint8_t> ao_v(grid_n * 2u, 224u);

  bs::parallel_for(0u, static_cast<size_t>(kPLat + 1), [&](size_t i_u) {
    const int i = static_cast<int>(i_u);
    const float u_i = static_cast<float>(i) / static_cast<float>(kPLat);
    const float alpha = alpha_min + (alpha_max - alpha_min) * u_i;
    const float sa = std::sin(alpha), ca = std::cos(alpha);
    for (int j = 0; j < kPLon; ++j) {
      const float beta = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kPLon);
      // Slight horizontal oval shaping on the surgical window rim (wider left-right than tall!)
      const float oval_u = (mode == PericardiumMode::Windowed) ? (1.0f + 0.14f * (1.0f - u_i)) : 1.0f;
      const V3 dir = norm3(ax_w * ca + ax_u * (sa * std::cos(beta) * oval_u) + ax_v * (sa * std::sin(beta)));
      const float r_out = sample_env_r(dir) + 0.0014f;
      V3 p_out = heart_ctr + dir * r_out;
      if (p_out.y < diaph_floor) p_out.y = diaph_floor + (p_out.y - diaph_floor) * 0.18f;
      // Gently flare the surgical window rim slightly outward (+0.6 mm) like a retracted anatomical specimen!
      const float rim_flare = (mode == PericardiumMode::Windowed && i <= 2) ? (0.0007f * static_cast<float>(3 - i) / 3.0f) : 0.0f;
      p_out = p_out + dir * rim_flare;
      const V3 p_in = p_out - dir * thick_m;
      const size_t idx = static_cast<size_t>(i * kPLon + j);
      pts[idx] = p_out;
      pts[grid_n + idx] = p_in;
      ao_v[grid_n + idx] = 172u;
    }
  });
  // Enforce strict thoracic bone clearance (matching audit_cardiac_thoracic_clearance radius=25 mm, monotonic convergence!)
  // Smoothly diffuse any anterior sternocostal / posterior spinal impression across polar ring neighbors
  // so the surgical pericardial window rim stays a 100% silk-smooth oval with ZERO localized pinch notches!
  if (bone_hash && !bone_hash->samples.empty()) {
    std::vector<V3> orig_out(pts.begin(), pts.begin() + static_cast<ptrdiff_t>(grid_n));
    std::vector<V3> orig_wall(grid_n);
    for (size_t idx = 0; idx < grid_n; ++idx) orig_wall[idx] = pts[grid_n + idx] - pts[idx];
    constexpr float kPeriClr = 0.0028f;
    size_t total_moved = 0u;
    std::vector<size_t> active(grid_n);
    for (size_t idx = 0; idx < grid_n; ++idx) active[idx] = idx;
    std::vector<size_t> next_active;
    for (int pass = 0; pass < 6 && !active.empty(); ++pass) {
      next_active.clear();
      for (size_t idx : active) {
        V3& pout = pts[idx];
        V3& pin = pts[grid_n + idx];
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        bool mv = false;
        if (bone_hash->nearest(pout, 0.020f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pout - bs.pos, push_dir);
          if (sd < kPeriClr) {
            const V3 delta = push_dir * std::min(0.018f, kPeriClr - sd);
            pout = pout + delta; pin = pin + delta;
            ++total_moved; mv = true;
          }
        }
        if (bone_hash->nearest(pin, 0.020f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pin - bs.pos, push_dir);
          if (sd < kPeriClr) {
            pin = pin + push_dir * std::min(0.018f, kPeriClr - sd);
            ++total_moved; mv = true;
          }
        }
        if (mv) next_active.push_back(idx);
      }
      active.swap(next_active);
    }
    if (total_moved > 0u) {
      std::vector<V3> disp(grid_n);
      for (size_t idx = 0; idx < grid_n; ++idx) disp[idx] = pts[idx] - orig_out[idx];
      std::vector<V3> tmp(grid_n);
      for (int sm = 0; sm < 8; ++sm) {
        for (int i = 0; i <= kPLat; ++i) {
          for (int j = 0; j < kPLon; ++j) {
            const size_t idx = static_cast<size_t>(i * kPLon + j);
            const int jm = (j - 1 + kPLon) % kPLon;
            const int jp = (j + 1) % kPLon;
            V3 acc = disp[idx] * 2.0f + disp[static_cast<size_t>(i * kPLon + jm)] + disp[static_cast<size_t>(i * kPLon + jp)];
            float wt = 4.0f;
            if (i > 0) { acc = acc + disp[static_cast<size_t>((i - 1) * kPLon + j)]; wt += 1.0f; }
            if (i < kPLat) { acc = acc + disp[static_cast<size_t>((i + 1) * kPLon + j)]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[idx] = (len3(disp[idx]) > len3(avg)) ? (disp[idx] * 0.62f + avg * 0.38f) : avg;
          }
        }
        disp.swap(tmp);
      }
      for (size_t idx = 0; idx < grid_n; ++idx) {
        pts[idx] = orig_out[idx] + disp[idx];
        pts[grid_n + idx] = pts[idx] + orig_wall[idx];
      }
      // Final 3-pass active-set clearance guard so 0 vertices ever cross bone cortex after smoothing!
      std::vector<size_t> guard_act(grid_n);
      for (size_t idx = 0; idx < grid_n; ++idx) guard_act[idx] = idx;
      for (int pass = 0; pass < 3 && !guard_act.empty(); ++pass) {
        next_active.clear();
        for (size_t idx : guard_act) {
          bool mv = false;
          for (V3* ptr : {&pts[idx], &pts[grid_n + idx]}) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash->nearest(*ptr, 0.018f, bs, bd) && bd < 0.018f) {
              const V3 push_dir = norm3(med_ctr - bs.pos);
              const float sd = dot3(*ptr - bs.pos, push_dir);
              if (sd < kPeriClr) { *ptr = *ptr + push_dir * std::min(0.016f, kPeriClr - sd); mv = true; }
            }
          }
          if (mv) next_active.push_back(idx);
        }
        guard_act.swap(next_active);
      }
    }
  }

  std::vector<uint32_t> tris;
  auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) {
    if (!flip) {
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      tris.push_back(a); tris.push_back(d); tris.push_back(b);
    } else {
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  };
  const uint32_t g = static_cast<uint32_t>(grid_n);
  for (int i = 0; i < kPLat; ++i) {
    for (int j = 0; j < kPLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
      const uint32_t a = static_cast<uint32_t>(i * kPLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kPLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kPLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kPLon) + jn;
      emit_quad(a, b, c, d, false);
      emit_quad(g + a, g + b, g + c, g + d, true);
    }
  }
  // Stitch silky-smooth rolled thickness rim around the anterior surgical window (i = 0) and rear pole (i = kPLat)!
  for (int j = 0; j < kPLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
    emit_quad(static_cast<uint32_t>(j), jn, g + static_cast<uint32_t>(j), g + jn, true);
    const uint32_t b0 = static_cast<uint32_t>(kPLat * kPLon + j);
    const uint32_t b1 = static_cast<uint32_t>(kPLat * kPLon) + jn;
    emit_quad(b0, b1, g + b0, g + b1, false);
  }
  (void)apex_pt;

  const size_t nv = pts.size();
  PreparedSubmesh sub{};
  sub.pts = std::move(pts);
  sub.tris = std::move(tris);
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  sub.mat.assign(nv, static_cast<uint8_t>(BoneMaterialKind::PericardialMembrane));
  sub.ao = std::move(ao_v);
  sub.ja.assign(nv, static_cast<uint8_t>(RigJointId::Thorax));
  sub.jb.assign(nv, static_cast<uint8_t>(RigJointId::Thorax));
  sub.wa.assign(nv, 1.0f);
  append_prepared_submesh(acc, sub);
}

}  // namespace

CardiacOrganBuildResult attach_cardiac_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CardiacOrganOptions& opt) {
  CardiacOrganBuildResult res{};
  physiology::CardiacCycleInput ci{};
  ci.cardiac_phase_01 = opt.cardiac_phase_01;
  ci.respiration_phase_01 = opt.respiration_phase_01;
  ci.hemo = opt.hemo;
  res.cycle = physiology::evaluate_cardiac_cycle(genome, ci);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Remove any previously attached Wave-1 cardiac parts so repeated calls are cleanly idempotent!
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_cardiac_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  // Age-dependent geriatric annular sclerosis & LV stiffness driver (strictly 0.0 for age <= 65y, e.g. 22y Hannah!)
  const float senile_w = smoothstep01(65.0f, 92.0f, static_cast<float>(genome.age_years));
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_thoracic_clearance) bone_hash.build(skel);

  // First pass: collect Wave-1 atlas structures in exact deterministic atlas order, then evaluate in parallel!
  struct EvalStruct {
    const OrganAtlasStructure* src = nullptr;
    std::vector<V3> pts;
    std::vector<uint8_t> ao;
    V3 ctr{};
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::vector<const OrganAtlasStructure*> wave1;
  wave1.reserve(atlas->structures().size());
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HeartAndGreatVessels)) {
      wave1.push_back(&s);
    }
  }
  std::vector<EvalStruct> evals(wave1.size());
  std::unordered_map<std::string, size_t> by_name;
  by_name.reserve(wave1.size() * 2u);
  for (size_t si = 0u; si < wave1.size(); ++si) {
    evals[si].src = wave1[si];
    by_name[wave1[si]->name] = si;
  }

  // Measure reference F23/morphed heart center first so stature scaling pivots cleanly around the mediastinum!
  V3 raw_heart_ctr{0.025f, 0.345f, 0.040f};
  if (auto it = by_name.find("BiventricularMyocardium"); it != by_name.end()) {
    const auto& s = *wave1[it->second];
    if (s.num_verts > 0u) {
      V3 sum{};
      for (uint32_t i = 0u; i < s.num_verts; ++i) {
        sum.x += s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w;
        sum.y += s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w;
        sum.z += s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w;
      }
      raw_heart_ctr = sum * (1.0f / static_cast<float>(s.num_verts));
    }
  }
  // Exact rigid-invariant mediastinal anchor translation:
  // `ref_med` is the exact TPS reference mediastinum (`lerp(T5..T8, Sternum, 0.54)`) stored in `BORG0001`.
  // On `FullSkeleton206`, `tf.mediastinum_ctr == ref_med` -> 0.00 mm artificial shift (ZERO spinal crushing!).
  // On isolated `ThoracicCage`, `tf.mediastinum_ctr - ref_med` equals the exact local cage translation!
  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 target_anchor = raw_heart_ctr + anchor_shift;
  // Mild LV myocardial collagen stiffness damping for age >= 65 (0.0 impact for age <= 65y!)
  const float lv_stiff_compliance = 1.0f - 0.09f * senile_w;

  bs::parallel_for(0u, wave1.size(), [&](size_t si) {
    const auto& s = *wave1[si];
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    // Choose physiological cycle multiplier matching Wiggers cardiac mechanics
    float cyc_w = 0.0f;
    if (role == CardiacStructureRole::VentricularMyocardium ||
        role == CardiacStructureRole::PapillaryMuscle ||
        role == CardiacStructureRole::CoronaryArtery ||
        role == CardiacStructureRole::CoronaryVein ||
        (role == CardiacStructureRole::ChamberCavity && s.name.find("Ventricle") != std::string::npos)) {
      cyc_w = res.cycle.ventricular_contraction_01 * lv_stiff_compliance;
    } else if (role == CardiacStructureRole::AtrialWall ||
               (role == CardiacStructureRole::ChamberCavity && s.name.find("Atrium") != std::string::npos)) {
      cyc_w = res.cycle.atrial_contraction_01;
    } else if (role == CardiacStructureRole::SystemicGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatArtery) {
      cyc_w = res.cycle.great_vessel_pulse_01 * (1.0f - 0.14f * senile_w);
    } else if (role == CardiacStructureRole::SystemicGreatVein ||
               role == CardiacStructureRole::PulmonaryGreatVein) {
      cyc_w = res.cycle.atrial_contraction_01 * 0.45f;
    } else {
      cyc_w = res.cycle.ventricular_contraction_01 * lv_stiff_compliance;
    }

    EvalStruct& ev = evals[si];
    ev.pts.resize(s.num_verts);
    ev.ao = s.ao;
    V3 sum{};
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    for (uint32_t i = 0u; i < s.num_verts; ++i) {
      const size_t k = static_cast<size_t>(i) * 3u;
      V3 p{
          s.pos_female[k + 0u] + static_cast<float>(s.d_male[k + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 1u] + static_cast<float>(s.d_male[k + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 2u] + static_cast<float>(s.d_male[k + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 2u]) * s.scale_cycle * cyc_w,
      };
      // Scale cleanly around mediastinal anchor and apply full translation into live thorax frame!
      p = raw_heart_ctr + (p - raw_heart_ctr) * h_scale + anchor_shift;
      ev.pts[i] = p;
      sum = sum + p;
      bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
      bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    ev.bmin = bmin;
    ev.bmax = bmax;
    ev.ctr = sum * (1.0f / std::max(1.0f, static_cast<float>(s.num_verts)));
  });

  // Locate live heart centroid, apex, base, and chamber centers for valve opening & procedural complements
  V3 heart_ctr = target_anchor;
  V3 heart_apex = heart_ctr + V3{0.045f, -0.045f, 0.045f};
  V3 heart_base = heart_ctr + V3{-0.020f, 0.040f, -0.020f};
  if (auto it = by_name.find("BiventricularMyocardium"); it != by_name.end()) {
    const auto& myo = evals[it->second];
    heart_ctr = myo.ctr;
    float best_ap = -1e9f, best_bs = 1e9f;
    for (const auto& p : myo.pts) {
      const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
      if (sc > best_ap) { best_ap = sc; heart_apex = p; }
      if (sc < best_bs) { best_bs = sc; heart_base = p; }
    }
  }
  const V3 heart_axis = norm3(heart_apex - heart_base);

  // Apply live physiological 4-valve aperture opening kinematics!
  auto ctr_of = [&](const char* nm, const V3& fb) -> V3 {
    auto it = by_name.find(nm);
    return (it != by_name.end()) ? evals[it->second].ctr : fb;
  };
  const V3 ao_val_ctr = (ctr_of("AorticValve_AnteriorCusp", heart_base) +
                         ctr_of("AorticValve_LeftPosteriorCusp", heart_base) +
                         ctr_of("AorticValve_RightPosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 pu_val_ctr = (ctr_of("PulmonaryValve_LeftAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_RightAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_PosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 mi_val_ctr = (ctr_of("MitralValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("MitralValve_PosteriorLeaflet", heart_ctr)) * 0.5f;
  const V3 tr_val_ctr = (ctr_of("TricuspidValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_PosteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_SeptalLeaflet", heart_ctr)) * (1.0f / 3.0f);

  const V3 lv_cav_ctr = ctr_of("LeftVentricleCavity", heart_ctr + V3{0.020f, -0.008f, -0.004f});
  const V3 rv_cav_ctr = ctr_of("RightVentricleCavity", heart_ctr + V3{-0.018f, -0.004f, 0.008f});

  // Parallel 4-valve kinematics + age >= 65 mild aortic/mitral annular calcification & concentric LV stiffness!
  bs::parallel_for(0u, evals.size(), [&](size_t si) {
    auto& ev = evals[si];
    const auto role = static_cast<CardiacStructureRole>(ev.src->role_id);
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp) {
      const bool is_ao = (role == CardiacStructureRole::AorticValveCusp);
      const float raw_open = is_ao ? res.cycle.aortic_open_01 : res.cycle.pulmonary_open_01;
      // Mild senile aortic sclerosis (age >= 65) slightly limits peak cusp excursion (zero impact < 65y!)
      const float open = is_ao ? (raw_open * (1.0f - 0.14f * senile_w)) : raw_open;
      const V3 vctr = is_ao ? ao_val_ctr : pu_val_ctr;
      const V3 out_rad = norm3(ev.ctr - vctr);
      const V3 hinge = vctr + out_rad * 0.0085f;
      if (open > 0.01f) {
        const V3 flow_up = is_ao ? norm3(V3{-0.15f, 0.92f, 0.35f}) : norm3(V3{0.25f, 0.88f, -0.40f});
        const V3 rot_ax = norm3(cross3(out_rad, flow_up));
        const float ang = open * 38.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
      if (is_ao && senile_w > 1e-4f) {
        for (size_t i = 0u; i < ev.pts.size(); ++i) {
          const float r_hinge = len3(ev.pts[i] - vctr);
          const float base_w = smoothstep01(0.0055f * h_scale, 0.0105f * h_scale, r_hinge);
          if (base_w > 1e-3f) {
            const V3 rdir = norm3(ev.pts[i] - vctr);
            ev.pts[i] = ev.pts[i] + rdir * (0.00032f * senile_w * base_w * h_scale);
            ev.ao[i] = static_cast<uint8_t>(std::min<int>(255, static_cast<int>(ev.ao[i]) + static_cast<int>(std::lround(14.0f * senile_w * base_w))));
          }
        }
      }
    } else if (role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      const bool is_mi = (role == CardiacStructureRole::MitralValveLeaflet);
      const float raw_open = is_mi ? res.cycle.mitral_open_01 : res.cycle.tricuspid_open_01;
      const float open = is_mi ? (raw_open * (1.0f - 0.10f * senile_w)) : raw_open;
      const V3 vctr = is_mi ? mi_val_ctr : tr_val_ctr;
      const V3 out_rad = norm3(ev.ctr - vctr);
      const V3 hinge = vctr + out_rad * 0.012f;
      if (open > 0.01f) {
        const V3 rot_ax = norm3(cross3(heart_axis, out_rad));
        const float ang = open * 28.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
      if (is_mi && senile_w > 1e-4f) {
        const float post_bias = (ev.src->name.find("Posterior") != std::string::npos) ? 1.0f : 0.45f;
        for (size_t i = 0u; i < ev.pts.size(); ++i) {
          const float r_hinge = len3(ev.pts[i] - vctr);
          const float base_w = smoothstep01(0.0080f * h_scale, 0.0145f * h_scale, r_hinge) * post_bias;
          if (base_w > 1e-3f) {
            const V3 rdir = norm3(ev.pts[i] - vctr);
            ev.pts[i] = ev.pts[i] + rdir * (0.00038f * senile_w * base_w * h_scale);
            ev.ao[i] = static_cast<uint8_t>(std::min<int>(255, static_cast<int>(ev.ao[i]) + static_cast<int>(std::lround(16.0f * senile_w * base_w))));
          }
        }
      }
    } else if (role == CardiacStructureRole::VentricularMyocardium && senile_w > 1e-4f &&
               ev.src->name == "BiventricularMyocardium") {
      // Mild concentric senescent LV wall thickening (+0.70 mm along LV lateral/basal wall, 0.0 for age <= 65y!)
      const float mid_x = 0.5f * (lv_cav_ctr.x + rv_cav_ctr.x);
      for (auto& p : ev.pts) {
        const float lv_side = smoothstep01(mid_x - 0.006f, mid_x + 0.020f, p.x);
        if (lv_side > 1e-3f) {
          const V3 rdir = norm3(p - lv_cav_ctr);
          p = p + rdir * (0.00070f * senile_w * lv_side * h_scale);
        }
      }
    }
  });

  // Enforce live thoracic cortical clearance (Sternum, Costal Cartilages, Ribs 1-12, Spine) via balanced
  // parallel Pass-0 chunks + exact active-set Passes 1..7 (bit-for-bit identical 1T vs 8T!).
  if (opt.enforce_thoracic_clearance && !bone_hash.samples.empty()) {
    const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
    struct ClrChunk { size_t si, v0, v1; };
    std::vector<ClrChunk> chunks;
    std::vector<std::vector<V3>> wall_orig(evals.size());
    std::vector<uint8_t> is_vessel_v(evals.size(), 0u), is_wall_v(evals.size(), 0u);
    for (size_t si = 0u; si < evals.size(); ++si) {
      const auto role = static_cast<CardiacStructureRole>(evals[si].src->role_id);
      const bool iv = (role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::SystemicGreatVein ||
                       role == CardiacStructureRole::PulmonaryGreatArtery || role == CardiacStructureRole::PulmonaryGreatVein);
      const bool iw = (role == CardiacStructureRole::VentricularMyocardium || role == CardiacStructureRole::AtrialWall);
      is_vessel_v[si] = iv ? 1u : 0u;
      is_wall_v[si] = iw ? 1u : 0u;
      if (iw) wall_orig[si] = evals[si].pts;
      for (size_t v0 = 0u; v0 < evals[si].pts.size(); v0 += 512u) {
        chunks.push_back({si, v0, std::min(evals[si].pts.size(), v0 + 512u)});
      }
    }
    std::vector<std::vector<uint32_t>> chunk_moved(chunks.size());
    bs::parallel_for(0u, chunks.size(), [&](size_t ci) {
      const auto [si, v0, v1] = chunks[ci];
      const bool iv = (is_vessel_v[si] != 0u);
      const float clr_m = iv ? 0.0030f : 0.0028f;
      auto& pts = evals[si].pts;
      auto& mv = chunk_moved[ci];
      for (size_t vi = v0; vi < v1; ++vi) {
        BoneSpatialHash::Sample bs{}; float bd = 0.0f;
        if (bone_hash.nearest(pts[vi], 0.018f, bs, bd) && bd < 0.018f) {
          const V3 push_dir = iv ? bs.norm : norm3(med_ctr - bs.pos);
          const float sd = dot3(pts[vi] - bs.pos, push_dir);
          if (sd < clr_m) {
            pts[vi] = pts[vi] + push_dir * std::min(0.016f, clr_m - sd);
            mv.push_back(static_cast<uint32_t>(vi));
          }
        }
      }
    });
    std::vector<std::vector<uint32_t>> active_by_s(evals.size());
    std::vector<size_t> ev_pushes(evals.size(), 0u);
    for (size_t ci = 0u; ci < chunks.size(); ++ci) {
      const size_t si = chunks[ci].si;
      ev_pushes[si] += chunk_moved[ci].size();
      active_by_s[si].insert(active_by_s[si].end(), chunk_moved[ci].begin(), chunk_moved[ci].end());
    }
    bs::parallel_for(0u, evals.size(), [&](size_t si) {
      auto& ev = evals[si];
      auto& active = active_by_s[si];
      if (active.empty()) return;
      const bool iv = (is_vessel_v[si] != 0u), iw = (is_wall_v[si] != 0u);
      const float clr_m = iv ? 0.0030f : 0.0028f;
      std::vector<uint32_t> nxt_act;
      for (int pass = 1; pass < 8 && !active.empty(); ++pass) {
        nxt_act.clear();
        const float step_gain = (pass < 4) ? 1.0f : 0.70f;
        for (uint32_t vi : active) {
          V3& p = ev.pts[vi];
          BoneSpatialHash::Sample bs{}; float bd = 0.0f;
          if (bone_hash.nearest(p, 0.018f, bs, bd) && bd < 0.018f) {
            const V3 push_dir = iv ? bs.norm : norm3(med_ctr - bs.pos);
            const float sd = dot3(p - bs.pos, push_dir);
            if (sd < clr_m) {
              p = p + push_dir * std::min(0.016f, (clr_m - sd) * step_gain);
              ++ev_pushes[si];
              nxt_act.push_back(vi);
            }
          }
        }
        active.swap(nxt_act);
      }
      if (iw && !ev.src->indices.empty()) {
        const size_t nv_e = ev.pts.size();
        const auto& orig_pts = wall_orig[si];
        std::vector<V3> disp(nv_e);
        for (size_t i = 0; i < nv_e; ++i) disp[i] = ev.pts[i] - orig_pts[i];
        std::vector<std::vector<uint32_t>> adj(nv_e);
        for (size_t t = 0; t + 2u < ev.src->indices.size(); t += 3u) {
          const uint32_t a = ev.src->indices[t], b = ev.src->indices[t + 1u], c = ev.src->indices[t + 2u];
          if (a < nv_e && b < nv_e && c < nv_e) {
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
          }
        }
        std::vector<V3> tmp(nv_e);
        for (int sm = 0; sm < 6; ++sm) {
          for (size_t i = 0; i < nv_e; ++i) {
            V3 acc = disp[i] * 2.0f; float wt = 2.0f;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv_e; ++i) {
          ev.pts[i] = orig_pts[i] + disp[i];
          if (len3(disp[i]) > 1e-6f) {
            BoneSpatialHash::Sample bs{}; float bd = 0.0f;
            if (bone_hash.nearest(ev.pts[i], 0.016f, bs, bd) && bd < 0.016f) {
              const V3 push_dir = norm3(med_ctr - bs.pos);
              const float sd = dot3(ev.pts[i] - bs.pos, push_dir);
              if (sd < clr_m) ev.pts[i] = ev.pts[i] + push_dir * std::min(0.012f, clr_m - sd);
            }
          }
        }
      }
    });
    for (size_t c : ev_pushes) res.thoracic_clearance_pushes += c;
  }

  // Assemble clean logical organ mesh groups so users & viewers can toggle every layer independently!
  // Hounsfield Unit metadata reflects age >= 65 mild aortic/mitral annular calcification & LV myocardial stiffness (0 change < 65y!)
  MeshAccum acc_myo, acc_valves, acc_coronary, acc_vessels, acc_pericard, acc_conduct;
  acc_myo.init("FMA7088", "Organ_HeartMyocardium", BoneMaterialKind::CardiacMyocardium, 45.0f + 9.0f * senile_w);
  acc_valves.init("FMA7110", "Organ_HeartValves", BoneMaterialKind::CardiacValveLeaflet, 58.0f + 165.0f * senile_w);
  acc_coronary.init("FMA49893", "Organ_CoronaryVessels", BoneMaterialKind::SystemicArtery, 42.0f + 26.0f * senile_w);
  acc_vessels.init("FMA3734", "Organ_GreatVessels", BoneMaterialKind::SystemicArtery, 42.0f + 38.0f * senile_w);
  acc_pericard.init("FMA9869", "Organ_Pericardium", BoneMaterialKind::PericardialMembrane, 36.0f);
  acc_conduct.init("FMA9477", "Organ_CardiacConduction", BoneMaterialKind::CardiacConductionFiber, 40.0f);

  // Coronal 4-chamber cutaway plane (slices open anterior LV/RV/RA/LA walls cleanly, preserving septum & valves!)
  const V3 cut_norm = norm3(V3{0.24f, 0.14f, 0.96f});
  const float cut_d = dot3(heart_ctr + cut_norm * 0.004f, cut_norm);

  // Parallel Pass 4: Clip cutaway geometry, build beveled myocardial wall rim & compute smooth normals per structure!
  std::vector<PreparedSubmesh> prepared(evals.size());
  std::vector<PreparedSubmesh> prepared_rims(evals.size());
  std::vector<uint8_t> is_outer_wall(evals.size(), 0u);
  bs::parallel_for(0u, evals.size(), [&](size_t si) {
    const auto& ev = evals[si];
    const auto& s = *ev.src;
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    if (role == CardiacStructureRole::ChamberCavity && !(opt.include_internal_cavities || opt.coronal_cutaway)) {
      return;
    }
    if ((role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) &&
        (!opt.include_coronaries || opt.coronal_cutaway)) {
      return;
    }
    if ((role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
         role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) &&
        !opt.include_great_vessels) {
      return;
    }
    if ((role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
         role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet ||
         role == CardiacStructureRole::PapillaryMuscle) &&
        !opt.include_valves_and_chordae) {
      return;
    }

    if (role == CardiacStructureRole::VentricularMyocardium || role == CardiacStructureRole::AtrialWall) {
      is_outer_wall[si] = 1u;
    }

    // Exact analytical triangle-plane clipping for coronal 4-chamber cutaway (razor-straight surgical rim, ZERO sawtooth!)
    const bool is_coronary = (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein);
    const bool apply_cut = opt.coronal_cutaway &&
                           (role == CardiacStructureRole::VentricularMyocardium ||
                            role == CardiacStructureRole::AtrialWall ||
                            role == CardiacStructureRole::ChamberCavity ||
                            is_coronary);
    const float local_cut_d = is_coronary ? (cut_d - 0.003f) : cut_d;
    std::vector<V3> out_pts = ev.pts;
    std::vector<uint8_t> out_mat = s.mat_id;
    std::vector<uint8_t> out_ao = ev.ao;
    std::vector<uint8_t> out_ja = s.joint_id;
    std::vector<uint8_t> out_jb = s.joint_id_b;
    std::vector<float> out_wa(s.num_verts);
    for (uint32_t i = 0u; i < s.num_verts; ++i) out_wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    if (role == CardiacStructureRole::ChamberCavity) {
      for (auto& a : out_ao) a = static_cast<uint8_t>(std::max<int>(90, static_cast<int>(a) - 55));
    }

    std::vector<uint32_t> keep_tris;
    std::vector<std::pair<V3, V3>> myo_cut_edges;
    if (apply_cut) {
      keep_tris.reserve(s.indices.size());
      auto add_interp = [&](uint32_t u, uint32_t v, float t) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(out_pts.size());
        out_pts.push_back(lerp3(out_pts[u], out_pts[v], t));
        out_mat.push_back(out_mat[u]);
        out_ao.push_back(static_cast<uint8_t>(std::clamp(
            static_cast<int>(std::lround(out_ao[u] * (1.0f - t) + out_ao[v] * t)), 0, 255)));
        out_ja.push_back(out_ja[u]);
        out_jb.push_back(out_jb[u]);
        out_wa.push_back(out_wa[u] * (1.0f - t) + out_wa[v] * t);
        return nid;
      };
      const bool rec_rim = (role == CardiacStructureRole::VentricularMyocardium);
      for (size_t i = 0; i + 2u < s.indices.size(); i += 3u) {
        const uint32_t idx[3] = {s.indices[i], s.indices[i + 1u], s.indices[i + 2u]};
        const float sd[3] = {dot3(out_pts[idx[0]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[1]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[2]], cut_norm) - local_cut_d};
        uint32_t poly[4];
        int pn = 0;
        uint32_t ce[2]{}; int cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] <= 0.0f), in1 = (sd[ne] <= 0.0f);
          if (in0) poly[pn++] = idx[e];
          if (in0 != in1) {
            const float t = sd[e] / (sd[e] - sd[ne]);
            const uint32_t nid = add_interp(idx[e], idx[ne], std::clamp(t, 0.0f, 1.0f));
            poly[pn++] = nid;
            if (rec_rim && cn < 2) ce[cn++] = nid;
          }
        }
        if (pn >= 3) {
          keep_tris.push_back(poly[0]); keep_tris.push_back(poly[1]); keep_tris.push_back(poly[2]);
          if (pn == 4) {
            keep_tris.push_back(poly[0]); keep_tris.push_back(poly[2]); keep_tris.push_back(poly[3]);
          }
          if (rec_rim && cn == 2) {
            myo_cut_edges.push_back({out_pts[ce[0]], out_pts[ce[1]]});
          }
        }
      }
    }
    const std::vector<uint32_t>& use_tris = apply_cut ? keep_tris : s.indices;
    if (use_tris.size() < 3u) return;

    int group = 0;
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
        role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      group = 1;
    } else if (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) {
      group = 2;
    } else if (role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) {
      group = 3;
    }

    PreparedSubmesh& sub = prepared[si];
    sub.pts = std::move(out_pts);
    sub.tris = apply_cut ? std::move(keep_tris) : s.indices;
    sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
    sub.mat = std::move(out_mat);
    sub.ao = std::move(out_ao);
    sub.ja = std::move(out_ja);
    sub.jb = std::move(out_jb);
    sub.wa = std::move(out_wa);
    sub.target_group = group;
    sub.active = true;

    // Phase 4 v71 Thick Beveled Myocardial Wall Rim (10.5 mm LV [up to 11.9 mm at 90y] vs 4.2 mm RV!) along coronal cutaway!
    if (!myo_cut_edges.empty() && opt.coronal_cutaway) {
      const V3 mid_v = (lv_cav_ctr + rv_cav_ctr) * 0.5f;
      std::vector<V3> rp;
      std::vector<uint32_t> rt;
      std::vector<uint8_t> rm, rao, rja, rjb;
      std::vector<float> rwa;
      const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::CardiacMyocardium);
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);
      const uint8_t jth = static_cast<uint8_t>(RigJointId::Thorax);
      for (const auto& [pa, pb] : myo_cut_edges) {
        if (len3(pb - pa) < 0.0003f) continue;
        auto inset_pt = [&](const V3& p) -> V3 {
          const float lv_w = std::clamp((p.x - mid_v.x + 0.012f) / 0.028f, 0.0f, 1.0f);
          const float thick = 0.0042f + (0.0063f + 0.0014f * senile_w) * lv_w;
          const V3 cav = lerp3(rv_cav_ctr, lv_cav_ctr, lv_w);
          V3 to_in = cav - p;
          to_in = to_in - cut_norm * dot3(to_in, cut_norm);
          const float tl = len3(to_in);
          if (tl < 1e-4f) return p;
          return p + to_in * (std::min(thick, tl * 0.48f) / tl) - cut_norm * 0.0014f;
        };
        const V3 ia = inset_pt(pa), ib = inset_pt(pb);
        const uint32_t base = static_cast<uint32_t>(rp.size());
        rp.push_back(pa); rp.push_back(pb); rp.push_back(ia); rp.push_back(ib);
        rm.push_back(m_myo); rm.push_back(m_myo); rm.push_back(m_end); rm.push_back(m_end);
        rao.push_back(238u); rao.push_back(238u); rao.push_back(202u); rao.push_back(202u);
        for (int k = 0; k < 4; ++k) { rja.push_back(jth); rjb.push_back(jth); rwa.push_back(1.0f); }
        const V3 cr = cross3(pb - pa, ia - pa);
        if (dot3(cr, cut_norm) >= 0.0f) {
          rt.push_back(base + 0u); rt.push_back(base + 1u); rt.push_back(base + 3u);
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 2u);
        } else {
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 1u);
          rt.push_back(base + 0u); rt.push_back(base + 2u); rt.push_back(base + 3u);
        }
      }
      PreparedSubmesh& rsub = prepared_rims[si];
      rsub.pts = std::move(rp);
      rsub.tris = std::move(rt);
      rsub.nrm = compute_smooth_normals_det(rsub.pts, rsub.tris);
      rsub.mat = std::move(rm);
      rsub.ao = std::move(rao);
      rsub.ja = std::move(rja);
      rsub.jb = std::move(rjb);
      rsub.wa = std::move(rwa);
      rsub.target_group = 0;
      rsub.active = !rsub.tris.empty();
    }
  });

  // Deterministic sequential merge in exact atlas order (guarantees bit-for-bit identical 1T vs 8T output!)
  std::vector<V3> heart_outer_pts;
  MeshAccum* groups[4] = {&acc_myo, &acc_valves, &acc_coronary, &acc_vessels};
  for (size_t si = 0u; si < evals.size(); ++si) {
    if (is_outer_wall[si]) {
      heart_outer_pts.insert(heart_outer_pts.end(), evals[si].pts.begin(), evals[si].pts.end());
    }
    if (!prepared[si].active) continue;
    append_prepared_submesh(*groups[prepared[si].target_group], prepared[si]);
    if (prepared_rims[si].active) {
      append_prepared_submesh(acc_myo, prepared_rims[si]);
    }
    ++res.atlas_structures_built;
  }

  constexpr uint8_t jThorLo = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jThorUp = static_cast<uint8_t>(RigJointId::Thorax);

  // Phase 4 v71 Sculpted 3D Endocardial Trabeculae Carneae (LV & RV posterior walls) + Pectinate Muscles (RA)!
  if (opt.coronal_cutaway) {
    auto emit_endocardial_ridges = [&](const char* cav_nm, int n_ridges, float rad_m, bool comb_pattern) {
      auto itc = by_name.find(cav_nm);
      if (itc == by_name.end()) return;
      const auto& cav = evals[itc->second];
      std::vector<V3> post_pts;
      for (const auto& p : cav.pts) {
        if (dot3(p, cut_norm) < cut_d - 0.004f) post_pts.push_back(p);
      }
      if (post_pts.size() < 24u) return;
      V3 ctr = cav.ctr;
      float r_span = 0.0f;
      for (const auto& p : post_pts) r_span = std::max(r_span, len3(p - ctr));
      r_span = std::clamp(r_span, 0.014f, 0.042f);
      const V3 up{0.0f, 1.0f, 0.0f};
      const V3 side = norm3(cross3(up, cut_norm));
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);

      for (int k = 0; k < n_ridges; ++k) {
        const float fk = (static_cast<float>(k) + 0.5f) / static_cast<float>(n_ridges);
        // Pick two endpoints on the posterior cavity hemisphere to bridge with a curved muscular trabecula!
        const float ang0 = comb_pattern ? (-0.75f + 1.50f * fk) : (-1.15f + 2.30f * fk);
        const float ang1 = comb_pattern ? (ang0 + 0.08f) : (ang0 + ((k % 2 == 0) ? 0.65f : -0.60f));
        const V3 target_a = ctr + side * (std::sin(ang0) * r_span * 0.72f) + up * ((comb_pattern ? -0.42f : -0.58f) * r_span + (k % 3) * 0.004f) - cut_norm * (r_span * 0.46f);
        const V3 target_b = ctr + side * (std::sin(ang1) * r_span * 0.72f) + up * ((comb_pattern ?  0.42f :  0.52f) * r_span - (k % 2) * 0.005f) - cut_norm * (r_span * 0.42f);
        auto snap_post = [&](const V3& q) -> V3 {
          V3 best = post_pts[0]; float bd = 1e9f;
          for (const auto& p : post_pts) {
            const float d = len3(p - q);
            if (d < bd) { bd = d; best = p; }
          }
          return best + cut_norm * 0.0010f;
        };
        const V3 pa = snap_post(target_a), pb = snap_post(target_b);
        if (len3(pb - pa) < 0.008f) continue;
        const V3 pm = snap_post((pa + pb) * 0.5f + side * ((k % 2 == 0 ? 1.0f : -1.0f) * 0.0045f));
        constexpr int kSteps = 8;
        constexpr int kSegs = 6;
        std::vector<V3> tp;
        std::vector<uint32_t> tt;
        std::vector<uint8_t> tm, tao, tja, tjb;
        std::vector<float> twa;
        for (int i = 0; i <= kSteps; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSteps);
          const V3 p = pa * ((1.0f - u) * (1.0f - u)) + pm * (2.0f * (1.0f - u) * u) + pb * (u * u);
          const V3 tang = norm3((pm - pa) * (2.0f * (1.0f - u)) + (pb - pm) * (2.0f * u));
          const V3 u1 = norm3(cross3(tang, cut_norm));
          const V3 u2 = norm3(cross3(u1, tang));
          const float r_loc = rad_m * (0.72f + 0.45f * std::sin(u * kPi));
          for (int s = 0; s < kSegs; ++s) {
            const float phi = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
            tp.push_back(p + u1 * (std::cos(phi) * r_loc) + u2 * (std::sin(phi) * r_loc));
            tm.push_back(m_end); tao.push_back(218u);
            tja.push_back(jThorLo); tjb.push_back(jThorUp); twa.push_back(1.0f);
          }
        }
        for (int i = 0; i < kSteps; ++i) {
          for (int s = 0; s < kSegs; ++s) {
            const int ns = (s + 1) % kSegs;
            const uint32_t a = static_cast<uint32_t>(i * kSegs + s);
            const uint32_t b = static_cast<uint32_t>(i * kSegs + ns);
            const uint32_t c = static_cast<uint32_t>((i + 1) * kSegs + s);
            const uint32_t d = static_cast<uint32_t>((i + 1) * kSegs + ns);
            tt.push_back(a); tt.push_back(c); tt.push_back(b);
            tt.push_back(b); tt.push_back(c); tt.push_back(d);
          }
        }
        // Watertight start and end caps for every trabecular & pectinate ridge
        const uint32_t cap0 = static_cast<uint32_t>(tp.size());
        tp.push_back(pa); tm.push_back(m_end); tao.push_back(210u);
        tja.push_back(jThorLo); tjb.push_back(jThorUp); twa.push_back(1.0f);
        const uint32_t cap1 = static_cast<uint32_t>(tp.size());
        tp.push_back(pb); tm.push_back(m_end); tao.push_back(210u);
        tja.push_back(jThorLo); tjb.push_back(jThorUp); twa.push_back(1.0f);
        const uint32_t last_ring = static_cast<uint32_t>(kSteps * kSegs);
        for (int s = 0; s < kSegs; ++s) {
          const uint32_t ns = static_cast<uint32_t>((s + 1) % kSegs);
          tt.push_back(cap0); tt.push_back(static_cast<uint32_t>(s)); tt.push_back(ns);
          tt.push_back(cap1); tt.push_back(last_ring + ns); tt.push_back(last_ring + static_cast<uint32_t>(s));
        }
        acc_myo.append_submesh(tp, tt, tm, tao, tja, tjb, twa);
      }
    };
    emit_endocardial_ridges("LeftVentricleCavity",  9, 0.00175f, false);
    emit_endocardial_ridges("RightVentricleCavity", 7, 0.00145f, false);
    emit_endocardial_ridges("RightAtriumCavity",    7, 0.00110f, true);
  }

  // Parallel Pass 5: Build all 4 independent procedural complements simultaneously, then merge deterministically!
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
  const BoneSpatialHash* clr_hash = opt.enforce_thoracic_clearance ? &bone_hash : nullptr;
  MeshAccum proc_valves, proc_vessels, proc_pericard, proc_conduct;
  proc_valves.init("FMA7110", "Organ_HeartValves", BoneMaterialKind::CardiacValveLeaflet, acc_valves.mesh.hounsfield_units);
  proc_vessels.init("FMA3734", "Organ_GreatVessels", BoneMaterialKind::SystemicArtery, acc_vessels.mesh.hounsfield_units);
  proc_pericard.init("FMA9869", "Organ_Pericardium", BoneMaterialKind::PericardialMembrane, 36.0f);
  proc_conduct.init("FMA9477", "Organ_CardiacConduction", BoneMaterialKind::CardiacConductionFiber, 40.0f);
  std::array<size_t, 4> proc_counts{0u, 0u, 0u, 0u};

  bs::parallel_for(0u, 4u, [&](size_t task_i) {
    if (task_i == 0u && opt.include_valves_and_chordae) {
      // Procedural Complement 1A: Chordae Tendineae (TA2:4030) connecting live papillary tips -> valve margins!
      auto emit_chordae_fan = [&](const char* pap_nm, const char* leaf_nm, int num_cords) {
        auto itp = by_name.find(pap_nm), itl = by_name.find(leaf_nm);
        if (itp == by_name.end() || itl == by_name.end()) return;
        const auto& pap = evals[itp->second];
        const auto& leaf = evals[itl->second];
        if (pap.pts.empty() || leaf.pts.empty()) return;
        V3 tip = pap.ctr;
        float best_d = 1e9f;
        for (const auto& p : pap.pts) {
          const float d = len3(p - leaf.ctr);
          if (d < best_d) { best_d = d; tip = p; }
        }
        std::vector<std::pair<float, V3>> cands;
        cands.reserve(leaf.pts.size());
        for (const auto& p : leaf.pts) cands.push_back({len3(p - tip), p});
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<V3> targets;
        for (const auto& [d, p] : cands) {
          bool far_enough = true;
          for (const auto& prev : targets) if (len3(p - prev) < 0.0040f) { far_enough = false; break; }
          if (far_enough) {
            targets.push_back(p);
            if (static_cast<int>(targets.size()) >= num_cords) break;
          }
        }
        for (size_t k = 0u; static_cast<int>(targets.size()) < num_cords && k < cands.size(); ++k) {
          targets.push_back(cands[k].second);
        }
        for (const auto& dst : targets) {
          const V3 mid = lerp3(tip, dst, 0.52f) + norm3(cross3(dst - tip, V3{0.0f, 1.0f, 0.0f})) * 0.0008f;
          append_tube_polyline(proc_valves, {tip, mid, dst}, 0.00075f, 0.00048f, 6,
                               BoneMaterialKind::CardiacValveLeaflet, 240u, jThorLo, jThorUp, 0.6f);
        }
        ++proc_counts[0];
      };
      emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_AnteriorLeaflet", 5);
      emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_PosteriorLeaflet", 5);
      emit_chordae_fan("RV_AnteriorPapillary", "TricuspidValve_AnteriorLeaflet", 4);
      emit_chordae_fan("RV_PosteriorPapillary", "TricuspidValve_PosteriorLeaflet", 4);
      emit_chordae_fan("RV_SeptalPapillary", "TricuspidValve_SeptalLeaflet", 4);

      // Procedural Complement 1B: Watertight Cardiac Fibrous Skeleton Annuli (Aortic, Pulmonary, Mitral, Tricuspid)
      // Seals valve cusp hinges cleanly to aortic/pulmonary roots & myocardial base (fixed morph=1 topology!).
      const V3 ao_ax = norm3(V3{-0.15f, 0.92f, 0.35f});
      const V3 pu_ax = norm3(V3{0.25f, 0.88f, -0.40f});
      append_closed_annular_ring(proc_valves, ao_val_ctr, ao_ax, 0.0102f * h_scale, 0.0102f * h_scale,
                                 0.00145f * h_scale, 0.0009f * h_scale, senile_w, false,
                                 BoneMaterialKind::CardiacValveLeaflet, 232u, jThorLo, jThorUp, clr_hash, med_ctr);
      append_closed_annular_ring(proc_valves, pu_val_ctr, pu_ax, 0.0108f * h_scale, 0.0108f * h_scale,
                                 0.00135f * h_scale, 0.0007f * h_scale, 0.0f, false,
                                 BoneMaterialKind::CardiacValveLeaflet, 228u, jThorLo, jThorUp, clr_hash, med_ctr);
      append_closed_annular_ring(proc_valves, mi_val_ctr, heart_axis, 0.0142f * h_scale, 0.0124f * h_scale,
                                 0.00155f * h_scale, 0.0016f * h_scale, senile_w, true,
                                 BoneMaterialKind::CardiacValveLeaflet, 230u, jThorLo, jThorUp, clr_hash, med_ctr);
      append_closed_annular_ring(proc_valves, tr_val_ctr, heart_axis, 0.0156f * h_scale, 0.0140f * h_scale,
                                 0.00140f * h_scale, 0.0012f * h_scale, 0.0f, false,
                                 BoneMaterialKind::CardiacValveLeaflet, 226u, jThorLo, jThorUp, clr_hash, med_ctr);
      proc_counts[0] += 4u;
    } else if (task_i == 1u && opt.include_great_vessels) {
      // Procedural Complement 2A: Ligamentum Arteriosum (TA2:4183) bridging Aortic Arch <-> Left Pulmonary Artery!
      auto ita = by_name.find("ThoracicAorta"), itp = by_name.find("LeftPulmonaryArtery");
      if (ita != by_name.end() && itp != by_name.end()) {
        const auto& arch = evals[ita->second].pts;
        const auto& lpa = evals[itp->second].pts;
        V3 best_a{}, best_p{};
        float best_d = 1e9f;
        const size_t sa = std::max<size_t>(1u, arch.size() / 160u);
        const size_t sp = std::max<size_t>(1u, lpa.size() / 120u);
        for (size_t i = 0; i < arch.size(); i += sa) {
          if (arch[i].y < heart_ctr.y + 0.020f) continue;
          for (size_t j = 0; j < lpa.size(); j += sp) {
            const float d = len3(arch[i] - lpa[j]);
            if (d < best_d) { best_d = d; best_a = arch[i]; best_p = lpa[j]; }
          }
        }
        const V3 mid = lerp3(best_a, best_p, 0.5f);
        append_tube_polyline(proc_vessels, {best_a, mid, best_p}, 0.0020f, 0.0022f, 8,
                             BoneMaterialKind::FibrousLigament, 224u, jThorUp, jThorUp, 1.0f);
        ++proc_counts[1];
      }
      // Procedural Complement 2B: Watertight Aortic & Pulmonary Root Seam Collars sealing vessel ostia to valve annuli!
      const V3 ao_ax = norm3(V3{-0.15f, 0.92f, 0.35f});
      const V3 pu_ax = norm3(V3{0.25f, 0.88f, -0.40f});
      append_closed_annular_ring(proc_vessels, ao_val_ctr + ao_ax * (0.0022f * h_scale), ao_ax,
                                 0.0112f * h_scale, 0.0112f * h_scale, 0.00140f * h_scale, 0.0004f * h_scale,
                                 senile_w * 0.6f, false, BoneMaterialKind::SystemicArtery, 234u,
                                 jThorUp, jThorUp, clr_hash, med_ctr);
      append_closed_annular_ring(proc_vessels, pu_val_ctr + pu_ax * (0.0022f * h_scale), pu_ax,
                                 0.0118f * h_scale, 0.0118f * h_scale, 0.00135f * h_scale, 0.0003f * h_scale,
                                 0.0f, false, BoneMaterialKind::PulmonaryArtery, 230u,
                                 jThorUp, jThorUp, clr_hash, med_ctr);
      proc_counts[1] += 2u;
    } else if (task_i == 2u && opt.pericardium != PericardiumMode::Off && !heart_outer_pts.empty()) {
      // Procedural Complement 3: Fibrous & Serous Pericardial Sac (TA2:3947)
      build_pericardial_sac(proc_pericard, heart_outer_pts, heart_ctr, heart_apex, opt.pericardium, clr_hash, med_ctr);
      ++proc_counts[2];
    } else if (task_i == 3u && opt.include_conduction_system) {
      // Procedural Complement 4: Conformal Smooth Cardiac Electrical Conduction System (SA -> AV -> His -> Purkinje!)
      const V3 ra_ctr = ctr_of("RightAtriumWall", heart_ctr + V3{-0.032f, 0.018f, 0.005f});
      const V3 la_ctr = ctr_of("LeftAtriumWall", heart_ctr + V3{0.006f, 0.024f, -0.024f});
      const V3 svc_ctr = ctr_of("SuperiorVenaCava", ra_ctr + V3{-0.004f, 0.045f, -0.002f});
      const V3 lv_ctr = ctr_of("LeftVentricleCavity", heart_ctr + V3{0.022f, -0.010f, -0.002f});
      const V3 rv_ctr = ctr_of("RightVentricleCavity", heart_ctr + V3{-0.008f, -0.012f, 0.022f});

      std::vector<V3> endo_pts;
      for (const char* cname : {"LeftVentricleCavity", "RightVentricleCavity", "RightAtriumCavity", "LeftAtriumCavity"}) {
        if (auto it = by_name.find(cname); it != by_name.end()) {
          endo_pts.insert(endo_pts.end(), evals[it->second].pts.begin(), evals[it->second].pts.end());
        }
      }
      auto snap_endo = [&](const V3& q, float weight) -> V3 {
        if (endo_pts.empty()) return q;
        V3 best = q;
        float bd = 1e9f;
        for (const auto& ep : endo_pts) {
          const float d = len3(ep - q);
          if (d < bd) { bd = d; best = ep; }
        }
        return (bd < 0.024f) ? lerp3(q, best, weight) : q;
      };
      auto emit_smooth_tract = [&](const std::vector<V3>& ctrl, float r0, float r1, float snap_w) {
        if (ctrl.size() < 2u) return;
        std::vector<V3> smooth;
        constexpr int kSub = 6;
        for (size_t i = 0; i + 1u < ctrl.size(); ++i) {
          const V3 p0 = ctrl[(i > 0u) ? i - 1u : 0u];
          const V3 p1 = ctrl[i];
          const V3 p2 = ctrl[i + 1u];
          const V3 p3 = ctrl[(i + 2u < ctrl.size()) ? i + 2u : ctrl.size() - 1u];
          for (int s = 0; s < kSub; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(kSub);
            const float t2 = t * t, t3 = t2 * t;
            V3 pt = (p1 * 2.0f + (p2 - p0) * t +
                     (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                     (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
            if (snap_w > 0.01f) pt = snap_endo(pt, snap_w);
            smooth.push_back(pt);
          }
        }
        smooth.push_back((snap_w > 0.01f) ? snap_endo(ctrl.back(), snap_w) : ctrl.back());
        for (int p = 0; p < 2; ++p) {
          std::vector<V3> nxt = smooth;
          for (size_t i = 1u; i + 1u < smooth.size(); ++i) {
            nxt[i] = smooth[i - 1u] * 0.25f + smooth[i] * 0.50f + smooth[i + 1u] * 0.25f;
          }
          smooth.swap(nxt);
        }
        append_tube_polyline(proc_conduct, smooth, r0, r1, 7, BoneMaterialKind::CardiacConductionFiber,
                             244u, jThorLo, jThorUp, 0.55f);
      };

      const V3 sa_node = snap_endo(lerp3(ra_ctr, svc_ctr, 0.42f) + V3{-0.005f, 0.002f, 0.005f}, 0.75f);
      const V3 av_node = snap_endo(lerp3(tr_val_ctr, ra_ctr, 0.22f) + V3{0.004f, 0.004f, -0.005f}, 0.80f);
      const V3 iv_mid = (lv_ctr + rv_ctr) * 0.5f;
      const V3 his_mid = lerp3(av_node, iv_mid, 0.44f);
      const V3 his_bif = lerp3(his_mid, heart_apex, 0.22f);
      const V3 iv_apex = snap_endo(lerp3(his_bif, heart_apex, 0.66f), 0.72f);

      append_ellipsoid_node(proc_conduct, sa_node, {0.0032f, 0, 0}, {0, 0.0044f, 0}, {0, 0, 0.0028f},
                            BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.4f);
      append_ellipsoid_node(proc_conduct, av_node, {0.0028f, 0, 0}, {0, 0.0036f, 0}, {0, 0, 0.0024f},
                            BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.5f);

      emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{0.003f, 0.003f, 0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
      emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{-0.007f, 0.001f, -0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
      emit_smooth_tract({sa_node, lerp3(sa_node, la_ctr, 0.5f) + V3{0.0f, 0.008f, 0.0f}, la_ctr + V3{0.008f, 0.002f, 0.002f}}, 0.0011f, 0.0008f, 0.75f);
      emit_smooth_tract({av_node, his_mid, his_bif}, 0.0015f, 0.0013f, 0.45f);
      emit_smooth_tract({his_bif, lerp3(his_bif, rv_ctr, 0.45f) + V3{-0.004f, -0.010f, 0.004f},
                         lerp3(iv_apex, rv_ctr, 0.34f), rv_ctr + V3{-0.012f, -0.002f, 0.008f},
                         rv_ctr + V3{-0.014f, 0.016f, 0.002f}}, 0.0012f, 0.0007f, 0.85f);
      emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.010f, -0.008f, 0.003f},
                         iv_apex + V3{0.004f, 0.002f, 0.002f}, lv_ctr + V3{0.016f, -0.003f, 0.000f},
                         lv_ctr + V3{0.018f, 0.018f, -0.002f}}, 0.0013f, 0.0007f, 0.85f);
      emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.009f, -0.012f, -0.009f},
                         iv_apex + V3{0.003f, -0.002f, -0.006f}, lv_ctr + V3{0.014f, 0.010f, -0.010f}}, 0.0012f, 0.0007f, 0.85f);
      proc_counts[3] += 5u;
    }
  });
  merge_mesh_accum(acc_valves, proc_valves);
  merge_mesh_accum(acc_vessels, proc_vessels);
  merge_mesh_accum(acc_pericard, proc_pericard);
  merge_mesh_accum(acc_conduct, proc_conduct);
  for (size_t c : proc_counts) res.procedural_structures_built += c;

  // Push non-empty assembled organ meshes onto `skel`
  for (MeshAccum* acc : {&acc_myo, &acc_valves, &acc_coronary, &acc_vessels, &acc_pericard, &acc_conduct}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_cardiac_thoracic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_cardiac_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 0.35f, 0.03f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  std::vector<const ProceduralBoneMesh*> organ_parts;
  for (const auto& pt : skel.parts) {
    if (is_cardiac_organ_part(pt.name)) organ_parts.push_back(&pt);
  }
  std::vector<OrganThoracicClearanceReport> part_reps(organ_parts.size());
  bs::parallel_for(0u, organ_parts.size(), [&](size_t pi) {
    const auto& pt = *organ_parts[pi];
    auto& pr = part_reps[pi];
    const size_t nv = pt.positions.size() / 3u;
    const bool is_great_v = (pt.name == "Organ_GreatVessels");
    pr.total_organ_verts = nv;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.025f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const V3 ref_dir = is_great_v ? bs.norm : norm3(med_ctr - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") pr.min_sternal_clearance_mm = std::min(pr.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          pr.min_spine_clearance_mm = std::min(pr.min_spine_clearance_mm, sd * 1000.0f);
        }
        if (sd < -tol_m && bd < 0.012f) {
          ++pr.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > pr.max_penetration_mm) {
            pr.max_penetration_mm = pen_mm;
            pr.worst_organ_part = pt.name;
            pr.worst_bone_name = bname;
          }
        }
      }
    }
  });
  for (const auto& pr : part_reps) {
    rep.total_organ_verts += pr.total_organ_verts;
    rep.penetrating_verts += pr.penetrating_verts;
    rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, pr.min_sternal_clearance_mm);
    rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, pr.min_spine_clearance_mm);
    if (pr.max_penetration_mm > rep.max_penetration_mm) {
      rep.max_penetration_mm = pr.max_penetration_mm;
      rep.worst_organ_part = pr.worst_organ_part;
      rep.worst_bone_name = pr.worst_bone_name;
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_organ_validator] WARNING: %zu cardiac/vessel vertices penetrate thoracic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

CardiacTopologyAndCtrReport audit_cardiac_topology_and_ctr(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  CardiacTopologyAndCtrReport rep{};
  const ThoraxFrame tf = measure_live_thorax(skel);
  const ProceduralBoneMesh* myo = nullptr;
  const ProceduralBoneMesh* valves = nullptr;
  const ProceduralBoneMesh* vessels = nullptr;
  const ProceduralBoneMesh* cor = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_HeartMyocardium") myo = &pt;
    else if (pt.name == "Organ_HeartValves") valves = &pt;
    else if (pt.name == "Organ_GreatVessels") vessels = &pt;
    else if (pt.name == "Organ_CoronaryVessels") cor = &pt;
  }
  if (!myo || myo->positions.empty()) return rep;

  rep.valid = true;
  float h_xmin = 1e9f, h_xmax = -1e9f;
  V3 h_sum{}, h_apex{};
  float best_ap = -1e9f;
  const size_t nm = myo->positions.size() / 3u;
  for (size_t i = 0; i < nm; ++i) {
    const V3 p{myo->positions[i * 3u], myo->positions[i * 3u + 1u], myo->positions[i * 3u + 2u]};
    h_xmin = std::min(h_xmin, p.x);
    h_xmax = std::max(h_xmax, p.x);
    h_sum = h_sum + p;
    const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
    if (sc > best_ap) { best_ap = sc; h_apex = p; }
  }
  const V3 hc = h_sum * (1.0f / static_cast<float>(nm));
  rep.heart_centroid_m = {hc.x, hc.y, hc.z};
  rep.heart_apex_m = {h_apex.x, h_apex.y, h_apex.z};
  rep.heart_width_mm = (h_xmax - h_xmin) * 1000.0f;
  rep.inner_thorax_width_mm = tf.inner_width_m * 1000.0f;
  rep.cardiothoracic_ratio = rep.heart_width_mm / std::max(120.0f, rep.inner_thorax_width_mm);
  const float mid_x = tf.valid ? tf.sternum_ctr.x : 0.0f;
  rep.left_shift_fraction = std::clamp((h_xmax - mid_x) / std::max(0.04f, h_xmax - h_xmin), 0.0f, 1.0f);

  // Measure great-vessel-to-myocardium/valve minimum junction gaps (continuity check!)
  auto min_dist_mesh = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b, int filter_mat_a) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 400u), sb = std::max<size_t>(1u, nb / 400u);
    float best = 1e9f;
    for (size_t i = 0; i < na; i += sa) {
      if (filter_mat_a >= 0 && i < a->vertex_material.size() &&
          static_cast<int>(a->vertex_material[i]) != filter_mat_a) {
        continue;
      }
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]};
        best = std::min(best, len3(pa - pb));
      }
    }
    return best * 1000.0f;
  };
  if (vessels && valves) {
    rep.aorta_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::SystemicArtery));
    rep.pulmonary_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::PulmonaryArtery));
  }
  if (vessels) {
    rep.svc_to_ra_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicVein));
    rep.pulmonary_vein_to_la_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicArtery));
  }

  // Measure exact 95th-percentile coronary-to-myocardium distance using a full-resolution 6 mm spatial hash!
  if (cor && !cor->positions.empty()) {
    BoneSpatialHash epi_hash;
    epi_hash.cell = 0.006f;
    for (size_t j = 0; j < nm; ++j) {
      const V3 pm{myo->positions[j * 3u], myo->positions[j * 3u + 1u], myo->positions[j * 3u + 2u]};
      const V3 nn = (myo->normals.size() == nm * 3u)
                        ? V3{myo->normals[j * 3u], myo->normals[j * 3u + 1u], myo->normals[j * 3u + 2u]}
                        : V3{0, 1, 0};
      const uint32_t id = static_cast<uint32_t>(epi_hash.samples.size());
      epi_hash.samples.push_back({pm, nn, 0u});
      epi_hash.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(pm.x / epi_hash.cell)),
          static_cast<int>(std::floor(pm.y / epi_hash.cell)),
          static_cast<int>(std::floor(pm.z / epi_hash.cell)))].push_back(id);
    }
    const size_t nc = cor->positions.size() / 3u;
    const size_t sc = std::max<size_t>(1u, nc / 600u);
    std::vector<float> gaps;
    gaps.reserve(650u);
    for (size_t i = 0; i < nc; i += sc) {
      const V3 pc{cor->positions[i * 3u], cor->positions[i * 3u + 1u], cor->positions[i * 3u + 2u]};
      BoneSpatialHash::Sample es{};
      float d = 0.025f;
      (void)epi_hash.nearest(pc, 0.025f, es, d);
      gaps.push_back(d * 1000.0f);
    }
    if (!gaps.empty()) {
      std::sort(gaps.begin(), gaps.end());
      rep.coronary_p95_epicardial_gap_mm = gaps[(gaps.size() * 95u) / 100u];
    }
  }
  return rep;
}


}  // namespace bs::anatomy
