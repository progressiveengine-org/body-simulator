// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 8: Thoracic Duct, Right Lymphatic Duct, Cisterna Chyli & Regional Lymph Node Chains.
 * Watertight manifold single-pole bean lymph nodes & Bishop parallel-transport domed beaded ducts,
 * with deterministic multithreaded (`bs::parallel_for`) chain assembly, bone clearance & normals.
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

// ================================================================================================
// Phase 4 Wave 8: Complete Lymphatic System & Deep Pirogoff Venous Confluence
// ================================================================================================

namespace {

/// Deterministic double-precision area-weighted smooth vertex normals (1T == 8T; sub-mm safe).
std::vector<V3> compute_smooth_normals_lym(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size();
  const size_t nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 1.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  struct D3 { double x = 0.0, y = 0.0, z = 0.0; };
  std::vector<D3> acc(nv);
  auto face_cross = [&](uint32_t a, uint32_t b, uint32_t c) -> D3 {
    const double e1x = static_cast<double>(pts[b].x) - static_cast<double>(pts[a].x);
    const double e1y = static_cast<double>(pts[b].y) - static_cast<double>(pts[a].y);
    const double e1z = static_cast<double>(pts[b].z) - static_cast<double>(pts[a].z);
    const double e2x = static_cast<double>(pts[c].x) - static_cast<double>(pts[a].x);
    const double e2y = static_cast<double>(pts[c].y) - static_cast<double>(pts[a].y);
    const double e2z = static_cast<double>(pts[c].z) - static_cast<double>(pts[a].z);
    return {e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x};
  };
  if (nt >= 1200u) {
    std::vector<D3> fcr(nt);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) fcr[t] = face_cross(a, bb, c);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      for (uint32_t idx : {a, bb, c}) {
        acc[idx].x += fcr[t].x; acc[idx].y += fcr[t].y; acc[idx].z += fcr[t].z;
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
        nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)}
                             : V3{0.0f, 1.0f, 0.0f};
      }
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || bb >= nv || c >= nv) continue;
      const D3 cr = face_cross(a, bb, c);
      for (uint32_t idx : {a, bb, c}) {
        acc[idx].x += cr.x; acc[idx].y += cr.y; acc[idx].z += cr.z;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
      nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)}
                           : V3{0.0f, 1.0f, 0.0f};
    }
  }
  return nrm;
}

void recompute_mesh_normals_lym(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  if (nv < 3u || nt == 0u || m.normals.size() != m.positions.size()) return;
  std::vector<V3> pts(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) pts[i] = {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
  }, 256u);
  const std::vector<V3> nrm = compute_smooth_normals_lym(pts, m.indices);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      m.normals[i * 3u + 0u] = nrm[i].x;
      m.normals[i * 3u + 1u] = nrm[i].y;
      m.normals[i * 3u + 2u] = nrm[i].z;
    }
  }, 256u);
}

// Area-guarded sharp-crease fairing on raw decimated BP3D venous meshes (`deg == 0, inv == 0`).
void fair_atlas_creases_lym(std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size();
  const size_t nt = tris.size() / 3u;
  if (nv < 6u || nt < 4u) return;
  std::vector<std::vector<uint32_t>> adj(nv), vtri(nv);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
    vtri[a].push_back(static_cast<uint32_t>(t));
    vtri[b].push_back(static_cast<uint32_t>(t));
    vtri[c].push_back(static_cast<uint32_t>(t));
  }
  for (int pass = 0; pass < 20; ++pass) {
    const std::vector<V3> nrm = compute_smooth_normals_lym(pts, tris);
    std::vector<uint8_t> flag(nv, 0u);
    size_t bad = 0u;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      const float fl = len3(fn);
      if (fl < 1e-12f) continue;
      const V3 vn = nrm[a] + nrm[b] + nrm[c];
      if (dot3(fn, vn) < 0.12f * fl * len3(vn)) {
        flag[a] = flag[b] = flag[c] = 1u;
        ++bad;
      }
    }
    if (bad == 0u) break;
    std::vector<V3> nxt = pts;
    size_t moved = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!flag[i] || adj[i].empty()) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + pts[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      const V3 cand = lerp3(pts[i], avg, 0.48f);
      bool ok = true;
      for (uint32_t tid : vtri[i]) {
        const uint32_t a = tris[tid * 3u], b = tris[tid * 3u + 1u], c = tris[tid * 3u + 2u];
        const float old_a = len3(cross3(pts[b] - pts[a], pts[c] - pts[a]));
        const V3 pa = (a == i) ? cand : pts[a], pb = (b == i) ? cand : pts[b], pc = (c == i) ? cand : pts[c];
        const float new_a = len3(cross3(pb - pa, pc - pa));
        if (new_a < std::max(1.0e-11f, 0.10f * old_a)) { ok = false; break; }
      }
      if (ok) { nxt[i] = cand; ++moved; }
    }
    if (moved == 0u) break;
    pts.swap(nxt);
  }
}

void append_submesh_lym_det(
    MeshAccum& acc,
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v,
    const std::vector<uint8_t>& ao_v,
    const std::vector<uint8_t>& ja_v,
    const std::vector<uint8_t>& jb_v,
    const std::vector<float>& wa_v) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  auto& m = acc.mesh;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  const std::vector<V3> nrm = compute_smooth_normals_lym(pts, tris);

  m.positions.reserve(m.positions.size() + nv * 3u);
  m.normals.reserve(m.normals.size() + nv * 3u);
  m.vertex_ao.reserve(m.vertex_ao.size() + nv);
  m.vertex_material.reserve(m.vertex_material.size() + nv);
  m.vertex_joint_id.reserve(m.vertex_joint_id.size() + nv);
  m.vertex_joint_id_b.reserve(m.vertex_joint_id_b.size() + nv);
  m.vertex_joint_w_a.reserve(m.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    m.positions.push_back(pts[i].x);
    m.positions.push_back(pts[i].y);
    m.positions.push_back(pts[i].z);
    m.normals.push_back(nrm[i].x);
    m.normals.push_back(nrm[i].y);
    m.normals.push_back(nrm[i].z);
    m.vertex_ao.push_back((i < ao_v.size()) ? ao_v[i] : 228u);
    m.vertex_material.push_back((i < mat_v.size()) ? mat_v[i] : static_cast<uint8_t>(m.material));
    m.vertex_joint_id.push_back((i < ja_v.size()) ? ja_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_id_b.push_back((i < jb_v.size()) ? jb_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_w_a.push_back((i < wa_v.size()) ? wa_v[i] : 0.5f);
  }
  m.indices.reserve(m.indices.size() + tris.size());
  for (size_t i = 0u; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    m.indices.push_back(base + a);
    m.indices.push_back(base + b);
    m.indices.push_back(base + c);
  }
}

void merge_mesh_accum_lym(MeshAccum& dst, const MeshAccum& src) {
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

/// Smooth Catmull-Rom interpolation resampling a control polyline to `out_n` evenly spaced smooth points.
std::vector<V3> resample_catmull_rom(const std::vector<V3>& ctrl, int out_n) {
  if (ctrl.size() < 2u || out_n < 2) return ctrl;
  std::vector<V3> out;
  out.reserve(static_cast<size_t>(out_n));
  const int nseg = static_cast<int>(ctrl.size()) - 1;
  for (int i = 0; i < out_n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(out_n - 1) * static_cast<float>(nseg);
    const int s = std::clamp(static_cast<int>(std::floor(u)), 0, nseg - 1);
    const float t = u - static_cast<float>(s);
    const V3& p0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const V3& p1 = ctrl[static_cast<size_t>(s)];
    const V3& p2 = ctrl[static_cast<size_t>(s + 1)];
    const V3& p3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t, t3 = t2 * t;
    const V3 q =
        (p1 * 2.0f +
         (p2 - p0) * t +
         (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
         (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
    out.push_back(q);
  }
  return out;
}

/// Twist-free Bishop parallel-transport watertight domed variable-radius tube (open_edges == 0, inv == 0).
void append_watertight_lymph_tube(
    MeshAccum& acc,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_list,
    const std::vector<float>& ry_list,
    const std::vector<uint8_t>& ring_ao,
    int segs,
    BoneMaterialKind mat,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  const size_t np = spine.size();
  if (np < 2u || rx_list.size() != np || ry_list.size() != np || segs < 6) return;

  // Gentle 10-pass interior polyline smoothing + curvature-safe radius guard so tight arches NEVER invert (`inv == 0`)!
  std::vector<V3> sp_s = spine;
  for (int pass = 0; pass < 10; ++pass) {
    std::vector<V3> tmp = sp_s;
    for (size_t i = 1u; i + 1u < np; ++i) {
      const V3 t0 = norm3(sp_s[i] - sp_s[i - 1u]);
      const V3 t1 = norm3(sp_s[i + 1u] - sp_s[i]);
      if (dot3(t0, t1) < 0.985f) {
        tmp[i] = sp_s[i] * 0.50f + (sp_s[i - 1u] + sp_s[i + 1u]) * 0.25f;
      }
    }
    sp_s.swap(tmp);
  }
  std::vector<float> rx_s = rx_list, ry_s = ry_list;
  for (size_t i = 1u; i + 1u < np; ++i) {
    const float d0 = len3(sp_s[i] - sp_s[i - 1u]);
    const float d1 = len3(sp_s[i + 1u] - sp_s[i]);
    const float min_d = std::min(d0, d1);
    const float bend = 0.5f * len3(norm3(sp_s[i + 1u] - sp_s[i]) - norm3(sp_s[i] - sp_s[i - 1u]));
    if (bend > 0.015f && min_d > 1e-6f) {
      const float r_lim = 0.26f * min_d / bend;
      const float r_max = std::max(rx_s[i], ry_s[i]);
      if (r_max > r_lim) {
        const float sc = std::max(0.12f, r_lim / r_max);
        rx_s[i] *= sc;
        ry_s[i] *= sc;
      }
    }
  }
  for (int rp = 0; rp < 2; ++rp) {
    std::vector<float> rxt = rx_s, ryt = ry_s;
    for (size_t i = 1u; i + 1u < np; ++i) {
      rxt[i] = std::min(rx_s[i], 0.5f * rx_s[i] + 0.25f * (rx_s[i - 1u] + rx_s[i + 1u]));
      ryt[i] = std::min(ry_s[i], 0.5f * ry_s[i] + 0.25f * (ry_s[i - 1u] + ry_s[i + 1u]));
    }
    rx_s.swap(rxt);
    ry_s.swap(ryt);
  }

  std::vector<V3> u_fr(np), v_fr(np), t_fr(np);
  V3 prev_u{1.0f, 0.0f, 0.0f}, prev_t{};
  for (size_t i = 0u; i < np; ++i) {
    const V3 tang = (i == 0u) ? norm3(sp_s[1] - sp_s[0])
                              : ((i + 1u == np) ? norm3(sp_s[np - 1u] - sp_s[np - 2u])
                                                : norm3(sp_s[i + 1u] - sp_s[i - 1u]));
    V3 u;
    if (i == 0u) {
      const V3 ref = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
      u = norm3(ref - tang * dot3(ref, tang));
    } else {
      const V3 b = cross3(prev_t, tang);
      const float bl = len3(b);
      if (bl > 1e-6f) {
        const V3 ax = b * (1.0f / bl);
        const float ca = std::clamp(dot3(prev_t, tang), -1.0f, 1.0f);
        const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        u = prev_u * ca + cross3(ax, prev_u) * sa + ax * (dot3(ax, prev_u) * (1.0f - ca));
      } else {
        u = prev_u;
      }
      u = norm3(u - tang * dot3(u, tang));
    }
    prev_u = u;
    prev_t = tang;
    t_fr[i] = tang;
    u_fr[i] = u;
    v_fr[i] = norm3(cross3(tang, u));
  }

  const size_t total_r = np + 2u;
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(total_r * static_cast<size_t>(segs) + 2u);
  ao_v.reserve(total_r * static_cast<size_t>(segs) + 2u);

  const float r0_cap = 0.50f * (rx_s.front() + ry_s.front());
  const float r1_cap = 0.50f * (rx_s.back() + ry_s.back());
  const uint8_t ao_start = ring_ao.empty() ? 232u : ring_ao.front();
  const uint8_t ao_end = ring_ao.empty() ? 232u : ring_ao.back();

  auto emit_ring = [&](const V3& c, const V3& ua, const V3& va, float rxi, float ryi, uint8_t av) {
    for (int s = 0; s < segs; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(c + ua * (rxi * std::cos(ang)) + va * (ryi * std::sin(ang)));
      ao_v.push_back(av);
    }
  };
  emit_ring(sp_s.front() - t_fr.front() * (r0_cap * 0.45f), u_fr.front(), v_fr.front(),
            rx_s.front() * 0.68f, ry_s.front() * 0.68f, ao_start);
  for (size_t i = 0u; i < np; ++i) {
    const uint8_t av = (i < ring_ao.size()) ? ring_ao[i] : 234u;
    emit_ring(sp_s[i], u_fr[i], v_fr[i], rx_s[i], ry_s[i], av);
  }
  emit_ring(sp_s.back() + t_fr.back() * (r1_cap * 0.45f), u_fr.back(), v_fr.back(),
            rx_s.back() * 0.68f, ry_s.back() * 0.68f, ao_end);

  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(sp_s.front() - t_fr.front() * (r0_cap * 0.72f));
  ao_v.push_back(ao_start);
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(sp_s.back() + t_fr.back() * (r1_cap * 0.72f));
  ao_v.push_back(ao_end);

  for (size_t i = 0u; i + 1u < total_r; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
      tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((total_r - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    tris.push_back(c0); tris.push_back(sn); tris.push_back(static_cast<uint32_t>(s));
    tris.push_back(c1); tris.push_back(last_r + static_cast<uint32_t>(s)); tris.push_back(last_r + sn);
  }
  const size_t nv = pts.size();
  append_submesh_lym_det(acc, pts, tris,
                         std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                         ao_v,
                         std::vector<uint8_t>(nv, j_a),
                         std::vector<uint8_t>(nv, j_b),
                         std::vector<float>(nv, w_a));
}

/// Appends a watertight beaded/valved collecting lymphatic duct along a smooth spine with physiological
/// lymphangion valve constrictions every ~15 mm and subtle valve-ring AO shading.
void append_beaded_lymph_duct(
    MeshAccum& acc,
    const std::vector<V3>& ctrl,
    int sample_pts,
    float r0,
    float r1,
    float bead_amp,
    float num_valves,
    int segs,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  const auto sp = resample_catmull_rom(ctrl, sample_pts);
  const size_t np = sp.size();
  std::vector<float> rad(np);
  std::vector<uint8_t> rao(np, 234u);
  for (size_t i = 0; i < np; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, np - 1u));
    const float base_r = r0 + (r1 - r0) * t;
    const float wave = std::sin(2.0f * kPi * num_valves * t);
    const float valve = 1.0f + bead_amp * wave;
    rad[i] = std::max(0.00055f, base_r * valve);
    rao[i] = static_cast<uint8_t>(std::clamp(230.0f + 10.0f * wave, 212.0f, 242.0f));
  }
  append_watertight_lymph_tube(acc, sp, rad, rad, rao, segs,
                               BoneMaterialKind::LymphaticVessel, j_a, j_b, w_a);
}

/// Appends a watertight single-pole encapsulated kidney-bean-shaped regional lymph node with
/// smooth concave medial hilum and baked hilar crevice AO (open_edges == 0, deg == 0, inv == 0!).
void append_bean_lymph_node(
    MeshAccum& acc,
    const V3& ctr,
    const V3& long_axis,
    const V3& hilum_dir,
    float len_r,
    float wid_r,
    float thk_r,
    uint8_t j_a,
    uint8_t j_b,
    float w_a) {
  constexpr int kLat = 12, kLon = 16;
  const int n_int = kLat - 1;
  const V3 ey = norm3(long_axis);
  V3 ex = hilum_dir - ey * dot3(hilum_dir, ey);
  if (len3(ex) < 0.15f) ex = cross3(ey, V3{0.0f, 0.0f, 1.0f});
  ex = norm3(ex);
  const V3 ez = norm3(cross3(ex, ey));

  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(n_int * kLon + 2));
  ao_v.reserve(static_cast<size_t>(n_int * kLon + 2));

  // Single North Pole (+ey)
  const uint32_t p_north = 0u;
  pts.push_back(ctr + ey * len_r);
  ao_v.push_back(236u);

  for (int i = 1; i < kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      const float cph = std::cos(ph), sph = std::sin(ph);
      // Smooth kidney-bean medial hilum indentation along +ex + gentle convex cortex arch (-ex)
      const float hilum_dimple = (cph > 0.0f) ? (0.30f * std::pow(cph, 1.8f) * st * st) : 0.0f;
      const float bean_bend = -0.15f * (1.0f - ct * ct);
      const float lx = (st * cph * (1.0f - hilum_dimple) + bean_bend) * wid_r;
      const float ly = ct * len_r;
      const float lz = st * sph * thk_r;
      pts.push_back(ctr + ex * lx + ey * ly + ez * lz);
      ao_v.push_back(static_cast<uint8_t>(std::clamp(236.0f - 115.0f * hilum_dimple, 188.0f, 240.0f)));
    }
  }

  // Single South Pole (-ey)
  const uint32_t p_south = static_cast<uint32_t>(pts.size());
  pts.push_back(ctr - ey * len_r);
  ao_v.push_back(236u);

  const uint32_t r0 = 1u;
  for (int j = 0; j < kLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
    tris.push_back(p_north); tris.push_back(r0 + jn); tris.push_back(r0 + static_cast<uint32_t>(j));
  }
  for (int i = 0; i + 1 < n_int; ++i) {
    const uint32_t rA = 1u + static_cast<uint32_t>(i * kLon);
    const uint32_t rB = 1u + static_cast<uint32_t>((i + 1) * kLon);
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = rA + static_cast<uint32_t>(j), b = rA + jn;
      const uint32_t c = rB + static_cast<uint32_t>(j), d = rB + jn;
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  }
  const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * kLon);
  for (int j = 0; j < kLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
    tris.push_back(p_south); tris.push_back(r_last + static_cast<uint32_t>(j)); tris.push_back(r_last + jn);
  }

  const size_t nv = pts.size();
  append_submesh_lym_det(acc, pts, tris,
                         std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::LymphNode)),
                         ao_v,
                         std::vector<uint8_t>(nv, j_a),
                         std::vector<uint8_t>(nv, j_b),
                         std::vector<float>(nv, w_a));
}

bool is_lymph_clearance_bone(const std::string& nm) noexcept {
  if (is_thoracic_bone_part(nm) || is_pelvic_bone_part(nm)) return true;
  if (nm.rfind("Scapula_", 0) == 0 || nm.rfind("Humerus_", 0) == 0 ||
      nm.rfind("Femur_", 0) == 0) {
    return true;
  }
  return false;
}

// Parallel-extracted, deterministically binned whole-body lymphatic bone spatial hash.
void build_lymph_bone_hash_parallel(BoneSpatialHash& bh, const ProceduralSkeleton& skel) {
  bh.samples.clear();
  bh.bins.clear();
  const size_t nparts = skel.parts.size();
  std::vector<std::vector<BoneSpatialHash::Sample>> part_samples(nparts);

  bs::parallel_for(0u, nparts, [&](size_t pi) {
    const auto& pt = skel.parts[pi];
    if (!is_lymph_clearance_bone(pt.name) || pt.positions.empty()) return;
    const size_t nv = pt.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    auto& out = part_samples[pi];
    out.reserve((nv + step - 1u) / step);
    const bool has_nrm = (pt.normals.size() == nv * 3u);
    for (size_t i = 0u; i < nv; i += step) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = has_nrm
          ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
          : V3{0.0f, 0.0f, 1.0f};
      out.push_back({p, n, static_cast<uint16_t>(pi)});
    }
  });

  size_t total = 0u;
  for (const auto& ps : part_samples) total += ps.size();
  bh.samples.reserve(total);
  bh.bins.reserve(total / 4u + 64u);
  for (const auto& ps : part_samples) {
    for (const auto& s : ps) {
      const uint32_t id = static_cast<uint32_t>(bh.samples.size());
      bh.samples.push_back(s);
      bh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(s.pos.x / bh.cell)),
          static_cast<int>(std::floor(s.pos.y / bh.cell)),
          static_cast<int>(std::floor(s.pos.z / bh.cell)))].push_back(id);
    }
  }
}

}  // namespace

LymphaticOrganBuildResult attach_lymphatic_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticOrganOptions& opt) {
  LymphaticOrganBuildResult res{};
  physiology::LymphaticPhysiologyInput lin{};
  lin.map_mmhg = opt.map_mmhg;
  lin.central_venous_pressure_mmhg = opt.central_venous_pressure_mmhg;
  lin.prandial_state_01 = opt.prandial_state_01;
  lin.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  lin.exercise_mets = opt.exercise_mets;
  lin.immune_activation_01 = opt.immune_activation_01;
  res.physio = physiology::evaluate_lymphatic_physiology(genome, lin);

  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_lymphatic_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const float n_sc = res.physio.node_scale_3d * h_scale;
  const float td_r = std::clamp(res.physio.thoracic_duct_diameter_mm * 0.0005f, 0.0012f, 0.0024f);
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);
  constexpr uint8_t jLumb = static_cast<uint8_t>(RigJointId::Lumbar);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jShL  = static_cast<uint8_t>(RigJointId::ShoulderL);
  constexpr uint8_t jShR  = static_cast<uint8_t>(RigJointId::ShoulderR);
  constexpr uint8_t jThL  = static_cast<uint8_t>(RigJointId::ThighL);
  constexpr uint8_t jThR  = static_cast<uint8_t>(RigJointId::ThighR);

  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  auto vert_ant = [&](const char* nm, V3 fallback) -> V3 {
    V3 mn{}, mx{}, c{};
    if (part_bbox(nm, mn, mx, c)) return {c.x, c.y, mx.z + 0.0085f * h_scale};
    return fallback;
  };

  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  // 1. Load BP3D MRI Internal Jugular & Subclavian Veins (Pirogoff Venous Angles) in parallel!
  V3 va_left{0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};
  V3 va_right{-0.026f * h_scale, tf.mediastinum_ctr.y + 0.145f * h_scale, tf.mediastinum_ctr.z + 0.006f * h_scale};

  MeshAccum acc_vein;
  acc_vein.init("FMA4724", "Organ_LymphVenousConfluence", BoneMaterialKind::SystemicVein, 38.0f);

  const bool want_veins = (opt.view_mode != LymphaticViewMode::LymphaticOnly) && opt.include_venous_angles;
  if (atlas && atlas->is_loaded()) {
    std::vector<const OrganAtlasStructure*> vein_tasks;
    for (const auto& s : atlas->structures()) {
      if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LymphaticVascular)) continue;
      const auto role = static_cast<LymphaticStructureRole>(s.role_id);
      if (role != LymphaticStructureRole::InternalJugularVeins &&
          role != LymphaticStructureRole::SubclavianVeins) continue;
      vein_tasks.push_back(&s);
    }
    std::vector<std::vector<V3>> vein_pos(vein_tasks.size());
    bs::parallel_for(0u, vein_tasks.size(), [&](size_t ti) {
      const auto& s = *vein_tasks[ti];
      auto& pos = vein_pos[ti];
      pos.resize(s.num_verts);
      for (uint32_t i = 0; i < s.num_verts; ++i) {
        const float x = s.pos_female[i * 3u + 0u] +
                        static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
        const float y = s.pos_female[i * 3u + 1u] +
                        static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
        const float z = s.pos_female[i * 3u + 2u] +
                        static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                        static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
        pos[i] = V3{x, y, z} + atlas_shift;
      }
      fair_atlas_creases_lym(pos, s.indices);
    });

    const std::vector<V3>* ijv_ptr = nullptr;
    const std::vector<V3>* scv_ptr = nullptr;
    for (size_t ti = 0u; ti < vein_tasks.size(); ++ti) {
      const auto& s = *vein_tasks[ti];
      const auto role = static_cast<LymphaticStructureRole>(s.role_id);
      if (role == LymphaticStructureRole::InternalJugularVeins) ijv_ptr = &vein_pos[ti];
      else scv_ptr = &vein_pos[ti];
      if (want_veins) {
        std::vector<float> wa(s.num_verts, 1.0f);
        for (uint32_t i = 0; i < s.num_verts; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
        append_submesh_lym_det(acc_vein, vein_pos[ti], s.indices, s.mat_id, s.ao, s.joint_id, s.joint_id_b, wa);
        res.used_mri_atlas = true;
        ++res.atlas_structures_built;
        ++res.total_structures_built;
      }
    }

    // Parallel deterministic closest-pair search for Left (+X) & Right (-X) Pirogoff Venous Angles!
    if (ijv_ptr && scv_ptr && !ijv_ptr->empty() && !scv_ptr->empty()) {
      const auto& ijv_pts = *ijv_ptr;
      const auto& scv_pts = *scv_ptr;
      constexpr size_t kChunk = 64u;
      const size_t n_chunks = (ijv_pts.size() + kChunk - 1u) / kChunk;
      struct BestPair {
        float best_l = 1e9f, best_r = 1e9f;
        V3 vl{}, vr{};
        bool hl = false, hr = false;
      };
      std::vector<BestPair> bps(n_chunks);
      bs::parallel_for(0u, n_chunks, [&](size_t ci) {
        const size_t i0 = ci * kChunk;
        const size_t i1 = std::min(ijv_pts.size(), i0 + kChunk);
        BestPair bp{};
        for (size_t i = i0; i < i1; ++i) {
          const V3& a = ijv_pts[i];
          const bool a_pos = (a.x > 0.0f);
          for (const auto& b : scv_pts) {
            if (a_pos != (b.x > 0.0f)) continue;
            const float d = len3(a - b);
            if (a_pos && d < bp.best_l) { bp.best_l = d; bp.vl = (a + b) * 0.5f; bp.hl = true; }
            if (!a_pos && d < bp.best_r) { bp.best_r = d; bp.vr = (a + b) * 0.5f; bp.hr = true; }
          }
        }
        bps[ci] = bp;
      });
      float best_l = 1e9f, best_r = 1e9f;
      for (const auto& bp : bps) {
        if (bp.hl && bp.best_l < best_l) { best_l = bp.best_l; va_left = bp.vl; }
        if (bp.hr && bp.best_r < best_r) { best_r = bp.best_r; va_right = bp.vr; }
      }
    }
  }

  // 2. Gather live skeletal spine, pelvis, shoulder & femoral landmarks
  const V3 p_c3  = vert_ant("C3",  va_left + V3{-va_left.x, 0.105f * h_scale, -0.015f * h_scale});
  const V3 p_c7  = vert_ant("C7",  va_left + V3{-va_left.x, 0.022f * h_scale, -0.018f * h_scale});
  const V3 p_t2  = vert_ant("T2",  {0.0f, tf.mediastinum_ctr.y + 0.115f * h_scale, tf.mediastinum_ctr.z - 0.045f * h_scale});
  const V3 p_t5  = vert_ant("T5",  {0.0f, tf.mediastinum_ctr.y + 0.032f * h_scale, tf.mediastinum_ctr.z - 0.052f * h_scale});
  const V3 p_t8  = vert_ant("T8",  {0.0f, tf.mediastinum_ctr.y - 0.045f * h_scale, tf.mediastinum_ctr.z - 0.050f * h_scale});
  const V3 p_t12 = vert_ant("T12", {0.0f, tf.mediastinum_ctr.y - 0.145f * h_scale, tf.mediastinum_ctr.z - 0.040f * h_scale});
  const V3 p_l1  = vert_ant("L1",  {0.0f, p_t12.y - 0.032f * h_scale, p_t12.z + 0.004f * h_scale});
  const V3 p_l2  = vert_ant("L2",  {0.0f, p_l1.y - 0.034f * h_scale, p_l1.z + 0.005f * h_scale});
  const V3 p_l4  = vert_ant("L4",  {0.0f, p_l2.y - 0.068f * h_scale, p_l2.z + 0.006f * h_scale});

  V3 sac_mn{}, sac_mx{}, sac_c{}, sym_mn{}, sym_mx{}, sym_c{};
  const bool has_sac = part_bbox("Sacrum", sac_mn, sac_mx, sac_c);
  const bool has_sym = part_bbox("PubicSymphysisFibrocartilage", sym_mn, sym_mx, sym_c);
  const V3 pelv_mid = (has_sac && has_sym)
                          ? V3{0.5f * (sac_c.x + sym_c.x), 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_mx.z + sym_mn.z)}
                          : V3{0.0f, p_l4.y - 0.125f * h_scale, p_l4.z + 0.015f * h_scale};

  V3 hum_l_mn{}, hum_l_mx{}, hum_l_c{}, hum_r_mn{}, hum_r_mx{}, hum_r_c{};
  const bool has_hl = part_bbox("Humerus_L", hum_l_mn, hum_l_mx, hum_l_c);
  const bool has_hr = part_bbox("Humerus_R", hum_r_mn, hum_r_mx, hum_r_c);
  V3 fem_l_mn{}, fem_l_mx{}, fem_l_c{}, fem_r_mn{}, fem_r_mx{}, fem_r_c{};
  const bool has_fl = part_bbox("Femur_L", fem_l_mn, fem_l_mx, fem_l_c);
  const bool has_fr = part_bbox("Femur_R", fem_r_mn, fem_r_mx, fem_r_c);

  // Build spatial hash across thoracic, spinal, pelvic, shoulder & proximal limb bones in parallel!
  BoneSpatialHash lymph_bh;
  if (opt.enforce_bone_clearance) build_lymph_bone_hash_parallel(lymph_bh, skel);

  const bool full_body_chains = (opt.view_mode != LymphaticViewMode::ThoracicDuctFocus);

  // Precompute deterministic inter-chain drainage anchor points so ALL 17 ducts & node chains
  // can be synthesized independently in parallel via `bs::parallel_for`!
  const V3 cis_bot = p_l2 + V3{-0.005f * h_scale, -0.008f * h_scale, 0.006f * h_scale};
  const V3 cis_mid = (p_l1 + p_l2) * 0.5f + V3{-0.006f * h_scale, 0.0f, 0.007f * h_scale};
  const V3 cis_top = p_l1 + V3{-0.006f * h_scale, 0.015f * h_scale, 0.006f * h_scale};
  const V3 rd_root = va_right + V3{-0.006f * h_scale, -0.012f * h_scale, -0.006f * h_scale};
  const V3 lumb_bot_l = p_l4 + V3{ 0.016f * h_scale, 0.0f, 0.010f * h_scale};
  const V3 lumb_bot_r = p_l4 + V3{-0.016f * h_scale, 0.0f, 0.010f * h_scale};
  const V3 ext_iliac_l{ 0.068f * h_scale, pelv_mid.y + 0.012f * h_scale, pelv_mid.z + 0.034f * h_scale};
  const V3 ext_iliac_r{-0.068f * h_scale, pelv_mid.y + 0.012f * h_scale, pelv_mid.z + 0.034f * h_scale};

  // Fixed-order parallel builder slots:
  //   0: Cisterna Chyli
  //   1: Thoracic Duct
  //   2: Right Lymphatic Duct
  //   3..4: Bilateral Deep Cervical Chains (L, R)
  //   5..6: Bilateral Mediastinal/Hilar Chains (L, R)
  //   7: Subcarinal Nodes + Connecting Duct
  //   8..9: Bilateral Axillary Chains (L, R)               [full_body_chains]
  //   10..11: Bilateral Para-Aortic Lumbar Chains (L, R)   [full_body_chains]
  //   12: Superior Mesenteric & Celiac Cluster             [full_body_chains]
  //   13..14: Bilateral Iliac Chains (L, R)                [full_body_chains]
  //   15..16: Bilateral Inguinal Chains (L, R)             [full_body_chains]
  const size_t n_slots = full_body_chains ? 17u : 8u;
  std::vector<MeshAccum> slots(n_slots);
  std::vector<size_t> slot_nodes(n_slots, 0u);
  for (auto& sl : slots) {
    sl.init("FMA5031", "Organ_LymphaticSystem", BoneMaterialKind::LymphaticVessel, 18.0f);
  }

  auto build_node_chain = [&](MeshAccum& dst,
                              size_t& node_cnt,
                              const std::vector<V3>& pts,
                              const V3& hilum_dir,
                              float r_len, float r_wid, float r_thk,
                              float duct_r,
                              uint8_t ja, uint8_t jb, float wa,
                              const V3& drain_target) {
    if (pts.empty()) return;
    for (size_t i = 0u; i < pts.size(); ++i) {
      const V3 ax = (pts.size() > 1u)
                        ? ((i == 0u) ? (pts[1] - pts[0])
                                     : ((i + 1u == pts.size()) ? (pts[i] - pts[i - 1u]) : (pts[i + 1u] - pts[i - 1u])))
                        : V3{0.0f, 1.0f, 0.0f};
      append_bean_lymph_node(dst, pts[i], ax, hilum_dir,
                             r_len * n_sc, r_wid * n_sc, r_thk * n_sc, ja, jb, wa);
      ++node_cnt;
    }
    std::vector<V3> path = pts;
    path.push_back(drain_target);
    append_beaded_lymph_duct(dst, path, static_cast<int>(path.size() * 4u),
                             duct_r, duct_r * 1.12f, 0.13f, static_cast<float>(path.size()) * 1.8f,
                             8, ja, jb, wa);
  };

  bs::parallel_for(0u, n_slots, [&](size_t si) {
    MeshAccum& dst = slots[si];
    size_t& ncnt = slot_nodes[si];

    if (si == 0u) {
      // 2A. Cisterna Chyli (saccular beaded retroperitoneal ampulla at L1-L2)
      const auto sp = resample_catmull_rom({cis_bot, cis_mid, cis_top}, 18);
      std::vector<float> rx(sp.size()), ry(sp.size());
      std::vector<uint8_t> rao(sp.size(), 236u);
      for (size_t i = 0u; i < sp.size(); ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sp.size() - 1u);
        const float env = std::sin(kPi * std::clamp(t, 0.04f, 0.96f));
        const float chyle_sw = 1.0f + 0.16f * opt.prandial_state_01;
        const float wave = std::sin(6.0f * kPi * t);
        const float r = (td_r * 1.15f + 0.0044f * h_scale * std::pow(env, 0.85f) * chyle_sw) *
                        (1.0f + 0.08f * wave);
        rx[i] = r;
        ry[i] = r * 0.86f;
        rao[i] = static_cast<uint8_t>(std::clamp(234.0f + 8.0f * wave, 220.0f, 242.0f));
      }
      append_watertight_lymph_tube(dst, sp, rx, ry, rao, 14,
                                   BoneMaterialKind::LymphaticVessel, jLumb, jThor, 0.85f);
    } else if (si == 1u) {
      // 2B. Thoracic Duct (L1 -> T5 left crossover -> Left Pirogoff Venous Angle arch)
      const V3 arch_peak{va_left.x * 0.72f, va_left.y + 0.022f * h_scale, va_left.z - 0.010f * h_scale};
      const std::vector<V3> td_ctrl = {
          cis_top,
          p_t12 + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
          p_t8  + V3{-0.006f * h_scale, 0.0f, 0.005f * h_scale},
          p_t5  + V3{ 0.002f * h_scale, 0.0f, 0.005f * h_scale},
          p_t2  + V3{ 0.012f * h_scale, 0.0f, 0.005f * h_scale},
          {va_left.x * 0.56f, p_c7.y - 0.004f * h_scale, va_left.z - 0.016f * h_scale},
          arch_peak,
          va_left,
      };
      append_beaded_lymph_duct(dst, td_ctrl, 44, td_r * 1.18f, td_r * 1.05f, 0.15f, 16.0f, 10, jThor, jCerv, 0.72f);
    } else if (si == 2u) {
      // 2C. Right Lymphatic Duct (-> Right Pirogoff Venous Angle)
      append_beaded_lymph_duct(dst,
                               {rd_root, lerp3(rd_root, va_right, 0.5f) + V3{-0.002f, 0.002f, 0.0f}, va_right},
                               10, td_r * 0.85f, td_r * 0.92f, 0.14f, 3.0f, 8, jThor, jCerv, 0.65f);
    } else if (si == 3u || si == 4u) {
      // Chain 1: Bilateral Deep Cervical & Submandibular Chains (6/side = 12 nodes)
      const float sgn = (si == 3u) ? 1.0f : -1.0f;
      const V3 va = (sgn > 0.0f) ? va_left : va_right;
      std::vector<V3> c_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;
        const V3 top_p{sgn * 0.042f * h_scale, p_c3.y + 0.016f * h_scale, p_c3.z + 0.016f * h_scale};
        const V3 bot_p = va + V3{sgn * 0.008f * h_scale, 0.016f * h_scale, -0.002f * h_scale};
        V3 q = lerp3(top_p, bot_p, t);
        q.x += sgn * 0.004f * std::sin(kPi * t) * h_scale;
        c_nodes.push_back(q);
      }
      build_node_chain(dst, ncnt, c_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0068f, 0.0042f, 0.0034f,
                       td_r * 0.72f, jCerv, jThor, 0.85f, va);
    } else if (si == 5u || si == 6u) {
      // Chain 2: Bilateral Mediastinal & Pulmonary Hilar Chains (5/side = 10 nodes)
      const float sgn = (si == 5u) ? 1.0f : -1.0f;
      const V3 drain = (sgn > 0.0f) ? va_left : rd_root;
      std::vector<V3> m_nodes;
      for (int k = 0; k < 5; ++k) {
        const float t = static_cast<float>(k) / 4.0f;
        const V3 hilum{sgn * 0.036f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.034f * h_scale};
        const V3 sup_pt{sgn * 0.018f * h_scale, p_t2.y + 0.010f * h_scale, p_t2.z + 0.024f * h_scale};
        m_nodes.push_back(lerp3(hilum, sup_pt, t));
      }
      build_node_chain(dst, ncnt, m_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0066f, 0.0044f, 0.0034f,
                       td_r * 0.68f, jThor, jThor, 1.0f, drain);
    } else if (si == 7u) {
      // 2 Subcarinal lymph nodes nestled below tracheal bifurcation connected to Thoracic Duct
      const V3 sc_l{ 0.008f * h_scale, p_t5.y - 0.010f * h_scale, p_t5.z + 0.026f * h_scale};
      const V3 sc_r{-0.008f * h_scale, p_t5.y - 0.012f * h_scale, p_t5.z + 0.026f * h_scale};
      append_bean_lymph_node(dst, sc_l, {1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f},
                             0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
      append_bean_lymph_node(dst, sc_r, {-1.0f, 0.2f, 0.0f}, {0.0f, 0.0f, -1.0f},
                             0.0068f * n_sc, 0.0045f * n_sc, 0.0035f * n_sc, jThor, jThor, 1.0f);
      ncnt += 2u;
      append_beaded_lymph_duct(dst, {sc_r, sc_l, p_t5 + V3{0.002f * h_scale, 0.0f, 0.005f * h_scale}},
                               10, td_r * 0.62f, td_r * 0.72f, 0.12f, 3.0f, 8, jThor, jThor, 1.0f);
    } else if (si == 8u || si == 9u) {
      // Chain 3: Bilateral Axillary Clusters (6/side = 12 nodes)
      const float sgn = (si == 8u) ? 1.0f : -1.0f;
      const V3 va = (sgn > 0.0f) ? va_left : va_right;
      const uint8_t jSh = (sgn > 0.0f) ? jShL : jShR;
      const V3 h_top = (sgn > 0.0f && has_hl)
          ? V3{hum_l_mn.x - 0.010f * h_scale, hum_l_mx.y - 0.048f * h_scale, hum_l_c.z + 0.012f * h_scale}
          : ((sgn < 0.0f && has_hr)
                 ? V3{hum_r_mx.x + 0.010f * h_scale, hum_r_mx.y - 0.048f * h_scale, hum_r_c.z + 0.012f * h_scale}
                 : V3{sgn * 0.155f * h_scale, tf.mediastinum_ctr.y + 0.060f * h_scale, tf.mediastinum_ctr.z + 0.008f * h_scale});
      const V3 apical = lerp3(va, h_top, 0.48f) + V3{sgn * 0.010f * h_scale, 0.008f * h_scale, 0.012f * h_scale};
      std::vector<V3> ax_nodes = {
          h_top + V3{ 0.004f * sgn * h_scale, -0.040f * h_scale, 0.020f * h_scale},
          h_top + V3{ 0.006f * sgn * h_scale, -0.018f * h_scale, 0.002f * h_scale},
          h_top + V3{-0.004f * sgn * h_scale, -0.014f * h_scale, 0.016f * h_scale},
          h_top + V3{-0.012f * sgn * h_scale,  0.002f * h_scale, 0.014f * h_scale},
          lerp3(h_top, apical, 0.55f) + V3{0.0f, 0.0f, 0.006f * h_scale},
          apical,
      };
      build_node_chain(dst, ncnt, ax_nodes, V3{-sgn, 0.3f, 0.0f}, 0.0072f, 0.0046f, 0.0036f,
                       td_r * 0.72f, jSh, jThor, 0.65f, va);
    } else if (si == 10u || si == 11u) {
      // Chain 4: Bilateral Para-Aortic / Retroperitoneal Lumbar Chains (6/side = 12 nodes)
      const float sgn = (si == 10u) ? 1.0f : -1.0f;
      std::vector<V3> pa_nodes;
      for (int k = 0; k < 6; ++k) {
        const float t = static_cast<float>(k) / 5.0f;
        const V3 q = lerp3(p_l4, p_l1, t) + V3{sgn * (0.016f + 0.003f * std::sin(kPi * t)) * h_scale, 0.0f, 0.010f * h_scale};
        pa_nodes.push_back(q);
      }
      build_node_chain(dst, ncnt, pa_nodes, V3{-sgn, 0.0f, -0.4f}, 0.0070f, 0.0045f, 0.0036f,
                       td_r * 0.78f, jLumb, jPelv, 0.80f, cis_bot);
    } else if (si == 12u) {
      // Chain 5: Superior Mesenteric & Celiac Cluster (6 nodes -> Cisterna Chyli)
      std::vector<V3> mes_nodes = {
          p_l2 + V3{ 0.018f * h_scale, -0.022f * h_scale, 0.044f * h_scale},
          p_l2 + V3{-0.014f * h_scale, -0.016f * h_scale, 0.042f * h_scale},
          p_l2 + V3{ 0.010f * h_scale, -0.002f * h_scale, 0.036f * h_scale},
          p_l2 + V3{-0.008f * h_scale,  0.004f * h_scale, 0.034f * h_scale},
          p_l1 + V3{ 0.005f * h_scale, -0.006f * h_scale, 0.028f * h_scale},
          p_l1 + V3{-0.004f * h_scale,  0.002f * h_scale, 0.024f * h_scale},
      };
      build_node_chain(dst, ncnt, mes_nodes, V3{0.0f, 0.0f, -1.0f}, 0.0068f, 0.0045f, 0.0036f,
                       td_r * 0.82f, jLumb, jThor, 0.85f, cis_mid);
    } else if (si == 13u || si == 14u) {
      // Chain 6: Bilateral Common, External & Internal Iliac Chains (5/side = 10 nodes)
      const float sgn = (si == 13u) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? lumb_bot_l : lumb_bot_r;
      const V3 brim_ant = (sgn > 0.0f) ? ext_iliac_l : ext_iliac_r;
      const V3 brim_mid{sgn * 0.056f * h_scale, pelv_mid.y + 0.044f * h_scale, pelv_mid.z + 0.008f * h_scale};
      const V3 brim_sup{sgn * 0.034f * h_scale, (pelv_mid.y + p_l4.y) * 0.5f, p_l4.z + 0.008f * h_scale};
      std::vector<V3> il_nodes = {
          brim_ant,
          lerp3(brim_ant, brim_mid, 0.5f) + V3{sgn * 0.004f * h_scale, 0.0f, 0.004f * h_scale},
          brim_mid,
          lerp3(brim_mid, brim_sup, 0.55f),
          brim_sup,
      };
      build_node_chain(dst, ncnt, il_nodes, V3{-sgn, 0.0f, -0.3f}, 0.0070f, 0.0045f, 0.0035f,
                       td_r * 0.72f, jPelv, jLumb, 0.80f, target);
    } else if (si == 15u || si == 16u) {
      // Chain 7: Bilateral Superficial & Deep Inguinal Chains (5/side = 10 nodes -> External Iliac)
      const float sgn = (si == 15u) ? 1.0f : -1.0f;
      const V3 target = (sgn > 0.0f) ? ext_iliac_l : ext_iliac_r;
      const uint8_t jTh = (sgn > 0.0f) ? jThL : jThR;
      const V3 fem_top = (sgn > 0.0f && has_fl)
          ? V3{fem_l_c.x - 0.018f * h_scale, fem_l_mx.y - 0.030f * h_scale, fem_l_mx.z + 0.018f * h_scale}
          : ((sgn < 0.0f && has_fr)
                 ? V3{fem_r_c.x + 0.018f * h_scale, fem_r_mx.y - 0.030f * h_scale, fem_r_mx.z + 0.018f * h_scale}
                 : V3{sgn * 0.072f * h_scale, pelv_mid.y - 0.055f * h_scale, pelv_mid.z + 0.044f * h_scale});
      std::vector<V3> ing_nodes = {
          fem_top + V3{-sgn * 0.008f * h_scale, -0.052f * h_scale, 0.004f * h_scale},
          fem_top + V3{-sgn * 0.006f * h_scale, -0.026f * h_scale, 0.006f * h_scale},
          fem_top + V3{-sgn * 0.014f * h_scale, -0.006f * h_scale, 0.010f * h_scale},
          fem_top + V3{ sgn * 0.012f * h_scale,  0.002f * h_scale, 0.006f * h_scale},
          lerp3(fem_top, target, 0.55f) + V3{0.0f, 0.0f, 0.008f * h_scale},
      };
      build_node_chain(dst, ncnt, ing_nodes, V3{-sgn * 0.3f, 0.2f, -0.9f}, 0.0074f, 0.0048f, 0.0036f,
                       td_r * 0.68f, jPelv, jTh, 0.65f, target);
    }
  });

  // Deterministic index-ordered merge -> 1T == 8T bit-for-bit identical!
  MeshAccum acc_lymph;
  acc_lymph.init("FMA5031", "Organ_LymphaticSystem", BoneMaterialKind::LymphaticVessel, 18.0f);
  for (size_t si = 0u; si < n_slots; ++si) {
    merge_mesh_accum_lym(acc_lymph, slots[si]);
    res.lymph_nodes_built += slot_nodes[si];
  }
  const size_t n_proc = full_body_chains ? 10u : 5u;
  res.procedural_structures_built += n_proc;
  res.total_structures_built += n_proc;

  // 3. Coherent Parallel 4-Pass Whole-Body Bone Clearance Guard (rigid lymph nodes + edge-diffused ducts/veins!)
  auto push_clear_all_bones = [&](MeshAccum& acc) {
    if (!opt.enforce_bone_clearance || lymph_bh.samples.empty()) return;
    auto& m = acc.mesh;
    const size_t nv = m.positions.size() / 3u;
    const size_t nt = m.indices.size() / 3u;
    if (nv < 3u || nt == 0u) return;

    // Union-Find connected components + edge adjacency
    std::vector<uint32_t> parent(nv);
    for (size_t i = 0u; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
    auto find_root = [&](uint32_t x) {
      while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
      a = find_root(a); b = find_root(b);
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    };
    std::vector<uint32_t> deg(nv, 0u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      unite(a, b); unite(b, c);
      deg[a] += 2u; deg[b] += 2u; deg[c] += 2u;
    }
    std::vector<uint32_t> comp_id(nv);
    std::vector<V3> c_mn(nv, {1e9f, 1e9f, 1e9f}), c_mx(nv, {-1e9f, -1e9f, -1e9f});
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t r = find_root(static_cast<uint32_t>(i));
      comp_id[i] = r;
      const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
      c_mn[r].x = std::min(c_mn[r].x, x); c_mn[r].y = std::min(c_mn[r].y, y); c_mn[r].z = std::min(c_mn[r].z, z);
      c_mx[r].x = std::max(c_mx[r].x, x); c_mx[r].y = std::max(c_mx[r].y, y); c_mx[r].z = std::max(c_mx[r].z, z);
    }
    std::vector<uint8_t> is_small(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      if (comp_id[i] == i && len3(c_mx[i] - c_mn[i]) < 0.115f) is_small[i] = 1u;
    }

    std::vector<uint32_t> off(nv + 1u, 0u);
    for (size_t i = 0u; i < nv; ++i) off[i + 1u] = off[i] + deg[i];
    std::vector<uint32_t> adj(off[nv]);
    std::vector<uint32_t> cur = off;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      adj[cur[a]++] = b; adj[cur[a]++] = c;
      adj[cur[b]++] = a; adj[cur[b]++] = c;
      adj[cur[c]++] = a; adj[cur[c]++] = b;
    }

    constexpr size_t kChunk = 256u;
    const size_t n_chunks = (nv + kChunk - 1u) / kChunk;
    std::vector<V3> raw_disp(nv), disp(nv), disp_nxt(nv);
    std::vector<size_t> c_pushes(n_chunks, 0u);
    size_t moved = 0u;

    for (int pass = 0; pass < 4; ++pass) {
      bs::parallel_for(0u, n_chunks, [&](size_t ci) {
        const size_t i0 = ci * kChunk;
        const size_t i1 = std::min(nv, i0 + kChunk);
        size_t loc = 0u;
        for (size_t i = i0; i < i1; ++i) {
          const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
          BoneSpatialHash::Sample ns{};
          float d = 0.0f;
          if (lymph_bh.nearest(p, 0.0052f, ns, d)) {
            const float sgn_d = dot3(p - ns.pos, ns.norm);
            if (sgn_d < 0.0038f) {
              raw_disp[i] = ns.norm * (0.0046f - sgn_d);
            } else {
              V3 away = p - ns.pos;
              away = (len3(away) > 1e-5f) ? norm3(away) : ns.norm;
              raw_disp[i] = away * (0.0052f - d + 0.0004f);
            }
            ++loc;
          } else {
            raw_disp[i] = {0.0f, 0.0f, 0.0f};
          }
        }
        c_pushes[ci] = loc;
      });
      size_t pass_moved = 0u;
      for (size_t cp : c_pushes) pass_moved += cp;
      if (pass_moved == 0u) break;
      moved += pass_moved;

      std::vector<V3> c_dir_sum(nv, {0.0f, 0.0f, 0.0f});
      std::vector<float> c_max_mag(nv, 0.0f);
      bool has_large_push = false;
      for (size_t i = 0u; i < nv; ++i) {
        const float ml = len3(raw_disp[i]);
        if (ml <= 1e-7f) continue;
        const uint32_t r = comp_id[i];
        if (is_small[r]) {
          c_dir_sum[r] = c_dir_sum[r] + raw_disp[i];
          c_max_mag[r] = std::max(c_max_mag[r], ml);
        } else {
          has_large_push = true;
        }
      }
      for (size_t i = 0u; i < nv; ++i) {
        const uint32_t r = comp_id[i];
        if (is_small[r]) {
          disp[i] = (c_max_mag[r] > 1e-7f) ? (norm3(c_dir_sum[r]) * c_max_mag[r]) : V3{};
        } else {
          disp[i] = raw_disp[i];
        }
      }

      if (has_large_push) {
        // Convex harmonic diffusion (24 passes: fast, maximum-principle bounded, shifts duct cross-section coherently!)
        for (int dp = 0; dp < 24; ++dp) {
          bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              if (is_small[comp_id[i]]) { disp_nxt[i] = disp[i]; continue; }
              const uint32_t nb0 = off[i], nb1 = off[i + 1u];
              V3 sm = disp[i];
              if (nb1 > nb0) {
                V3 avg{};
                for (uint32_t k = nb0; k < nb1; ++k) avg = avg + disp[adj[k]];
                sm = disp[i] * 0.40f + (avg * (1.0f / static_cast<float>(nb1 - nb0))) * 0.60f;
              }
              const float rl = len3(raw_disp[i]);
              if (rl > 1e-7f) {
                const V3 rdir = raw_disp[i] * (1.0f / rl);
                const float proj = dot3(sm, rdir);
                if (proj < rl) sm = sm + rdir * (rl - proj);
              }
              disp_nxt[i] = sm;
            }
          }, 256u);
          disp.swap(disp_nxt);
        }
      }

      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          m.positions[i * 3u + 0u] += disp[i].x;
          m.positions[i * 3u + 1u] += disp[i].y;
          m.positions[i * 3u + 2u] += disp[i].z;
        }
      }, 256u);
    }
    res.clearance_pushes += moved;
    if (moved > 0u) recompute_mesh_normals_lym(m);
  };
  push_clear_all_bones(acc_lymph);
  if (!acc_vein.mesh.indices.empty()) {
    push_clear_all_bones(acc_vein);
    res.total_vertices_added += acc_vein.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_vein.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_vein.mesh));
    ++res.organ_mesh_parts_added;
  }
  if (!acc_lymph.mesh.indices.empty()) {
    res.total_vertices_added += acc_lymph.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_lymph.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_lymph.mesh));
    ++res.organ_mesh_parts_added;
  }
  return res;
}

OrganThoracicClearanceReport audit_lymphatic_bone_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  build_lymph_bone_hash_parallel(bh, skel);
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  std::vector<const ProceduralBoneMesh*> lymph_parts;
  for (const auto& pt : skel.parts) {
    if (is_lymphatic_organ_part(pt.name) && !pt.positions.empty()) lymph_parts.push_back(&pt);
  }
  for (const auto* pt : lymph_parts) {
    const size_t nv = pt->positions.size() / 3u;
    constexpr size_t kChunk = 256u;
    const size_t n_chunks = (nv + kChunk - 1u) / kChunk;
    struct ChunkRep {
      size_t pen_cnt = 0u;
      float max_mm = 0.0f;
      uint16_t worst_bone = UINT16_MAX;
    };
    std::vector<ChunkRep> creps(n_chunks);
    bs::parallel_for(0u, n_chunks, [&](size_t ci) {
      const size_t i0 = ci * kChunk;
      const size_t i1 = std::min(nv, i0 + kChunk);
      ChunkRep cr{};
      for (size_t i = i0; i < i1; ++i) {
        const V3 p{pt->positions[i * 3u], pt->positions[i * 3u + 1u], pt->positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (bh.nearest(p, 0.004f, ns, d)) {
          const float pen_m = -dot3(p - ns.pos, ns.norm);
          if (pen_m > tol_m && d < 0.0022f) {
            ++cr.pen_cnt;
            const float pen_mm = pen_m * 1000.0f;
            if (pen_mm > cr.max_mm) {
              cr.max_mm = pen_mm;
              cr.worst_bone = ns.part_idx;
            }
          }
        }
      }
      creps[ci] = cr;
    });
    rep.total_organ_verts += nv;
    for (const auto& cr : creps) {
      rep.penetrating_verts += cr.pen_cnt;
      if (cr.max_mm > rep.max_penetration_mm) {
        rep.max_penetration_mm = cr.max_mm;
        rep.worst_organ_part = pt->name;
        if (cr.worst_bone < skel.parts.size()) rep.worst_bone_name = skel.parts[cr.worst_bone].name;
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 8 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

LymphaticAnatomyReport audit_lymphatic_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  LymphaticAnatomyReport rep{};
  const ProceduralBoneMesh *lym = nullptr, *vn = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LymphaticSystem") lym = &pt;
    else if (pt.name == "Organ_LymphVenousConfluence") vn = &pt;
  }
  if (!lym || lym->positions.empty()) return rep;

  auto mat_vol = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  const uint8_t m_ves = static_cast<uint8_t>(BoneMaterialKind::LymphaticVessel);
  const uint8_t m_nod = static_cast<uint8_t>(BoneMaterialKind::LymphNode);
  rep.lymphatic_vessel_volume_cm3 = mat_vol(lym, m_ves);
  rep.lymph_node_volume_cm3 = mat_vol(lym, m_nod);

  float y_mid_mn = 1e9f, y_mid_mx = -1e9f;
  const size_t nv = lym->positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
    const float x = lym->positions[i * 3u];
    const float y = lym->positions[i * 3u + 1u];
    if (std::fabs(x) < 0.032f) {
      y_mid_mn = std::min(y_mid_mn, y);
      y_mid_mx = std::max(y_mid_mx, y);
    }
  }
  if (y_mid_mx > y_mid_mn) {
    rep.thoracic_duct_length_mm = (y_mid_mx - y_mid_mn) * 1000.0f;
    rep.cisterna_chyli_y_m = y_mid_mn + 0.06f;
  }

  if (vn && !vn->positions.empty()) {
    float best_l = 1e9f, best_r = 1e9f;
    const size_t nvn = vn->positions.size() / 3u;
    const size_t step_l = std::max<size_t>(1u, nv / 900u);
    const size_t step_v = std::max<size_t>(1u, nvn / 400u);
    for (size_t i = 0; i < nv; i += step_l) {
      if (i < lym->vertex_material.size() && lym->vertex_material[i] != m_ves) continue;
      const V3 a{lym->positions[i * 3u], lym->positions[i * 3u + 1u], lym->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nvn; j += step_v) {
        const V3 b{vn->positions[j * 3u], vn->positions[j * 3u + 1u], vn->positions[j * 3u + 2u]};
        if ((a.x > 0.0f) != (b.x > 0.0f)) continue;
        const float d = len3(a - b);
        if (a.x > 0.0f) best_l = std::min(best_l, d);
        else best_r = std::min(best_r, d);
      }
    }
    if (best_l < 1e8f) rep.thoracic_duct_to_left_venous_gap_mm = best_l * 1000.0f;
    if (best_r < 1e8f) rep.right_duct_to_right_venous_gap_mm = best_r * 1000.0f;
  }

  rep.regional_node_chains_present = (rep.lymph_node_volume_cm3 > 8.0f) ? 7u : 2u;
  (void)genome;
  rep.valid = (rep.lymphatic_vessel_volume_cm3 > 4.0f && rep.lymph_node_volume_cm3 > 4.0f &&
               rep.thoracic_duct_length_mm > 260.0f);
  return rep;
}

}  // namespace bs::anatomy
