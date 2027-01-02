// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Deterministic Live Surface-Triangle 3D CSR Spatial-Hash Collider (`bs_physics`, C++23).
 *
 * Provides exact closest-point-on-triangle collision with Baerentzen-Aanaes (2005)
 * angle-weighted pseudonormals, XPBD tangential Coulomb sliding friction, sub-segment
 * chord clearance, and skin-fitted interior core capsules for zero-penetration hair draping
 * over live posed `Skin_HeadFace`, `Skin_IntegumentTorso`, `Skin_IntegumentLimbs`,
 * `Clothing_*`, and `Auricle_*` exterior meshes.
 *
 * 100% deterministic under parallel execution (`1T == 8T` bit-exact).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"
#include "physics/hair_xpbd_solver.h"

namespace bs::physics {

/// Semantic exterior surface layer used for clearance & priority ordering.
enum class BodySurfaceRole : uint8_t {
  HeadFace = 0u,  // Skin_HeadFace, Head fallback, Auricle_*
  Torso = 1u,     // Skin_IntegumentTorso, Skin_Torso
  Limb = 2u,      // Skin_IntegumentLimbs, Skin_Limbs, Skin_Extremities
  Clothing = 3u,  // Clothing_BaseLayer, Clothing_OuterLayer, Clothing_LowerLayer
};

/// Single closest-triangle query result with exact outward normal and signed distance.
struct BodySurfaceHit {
  bool hit = false;
  std::array<float, 3> pt{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
  float signed_dist_m = 1e9f;
  float dist_m = 1e9f;
  BodySurfaceRole role = BodySurfaceRole::Torso;
};

/// Joint-bound analytical interior core capsule fitted directly inside live skin slices.
struct FittedBodyCapsule {
  std::array<float, 3> a_rest{0.0f, 0.0f, 0.0f};
  std::array<float, 3> b_rest{0.0f, 0.0f, 0.0f};
  float radius_m = 0.05f;
  float friction_01 = 0.36f;
  uint8_t joint_a = 2u;
  uint8_t joint_b = 2u;
};

namespace hair_mesh_detail {

struct MV3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  MV3 operator+(const MV3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  MV3 operator-(const MV3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  MV3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline MV3 mv3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> ma3(const MV3& v) noexcept { return {v.x, v.y, v.z}; }
inline float mdot(const MV3& a, const MV3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline MV3 mcross(const MV3& a, const MV3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float mlen2(const MV3& v) noexcept { return mdot(v, v); }
inline float mlen(const MV3& v) noexcept { return std::sqrt(std::max(0.0f, mdot(v, v))); }
inline bool mfinite(const MV3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline MV3 mnorm(const MV3& v, const MV3& fb) noexcept {
  const float l = mlen(v);
  if (l > 1e-7f && std::isfinite(l)) return v * (1.0f / l);
  const float lf = mlen(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : MV3{0.0f, 1.0f, 0.0f};
}
inline MV3 mrot3_mul(const std::array<float, 9>& r, const MV3& v) noexcept {
  return {r[0] * v.x + r[3] * v.y + r[6] * v.z,
          r[1] * v.x + r[4] * v.y + r[7] * v.z,
          r[2] * v.x + r[5] * v.y + r[8] * v.z};
}
inline MV3 mrot3_tmul(const std::array<float, 9>& r, const MV3& v) noexcept {
  return {r[0] * v.x + r[1] * v.y + r[2] * v.z,
          r[3] * v.x + r[4] * v.y + r[5] * v.z,
          r[6] * v.x + r[7] * v.y + r[8] * v.z};
}

struct VoronoiTriHit {
  MV3 q{};
  float u = 1.0f;
  float v = 0.0f;
  float w = 0.0f;
  float d2 = std::numeric_limits<float>::max();
};

/// Exact Christer Ericson Voronoi-region closest point on triangle (a, b, c) with barycentrics.
inline VoronoiTriHit closest_point_on_triangle(
    const MV3& p, const MV3& a, const MV3& b, const MV3& c) noexcept {
  const MV3 ab = b - a;
  const MV3 ac = c - a;
  const MV3 ap = p - a;
  const float d1 = mdot(ab, ap);
  const float d2 = mdot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return {a, 1.0f, 0.0f, 0.0f, mlen2(ap)};

  const MV3 bp = p - b;
  const float d3 = mdot(ab, bp);
  const float d4 = mdot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return {b, 0.0f, 1.0f, 0.0f, mlen2(bp)};

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    const MV3 q = a + ab * v;
    return {q, 1.0f - v, v, 0.0f, mlen2(p - q)};
  }

  const MV3 cp = p - c;
  const float d5 = mdot(ab, cp);
  const float d6 = mdot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return {c, 0.0f, 0.0f, 1.0f, mlen2(cp)};

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    const MV3 q = a + ac * w;
    return {q, 1.0f - w, 0.0f, w, mlen2(p - q)};
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    const MV3 q = b + (c - b) * w;
    return {q, 0.0f, 1.0f - w, w, mlen2(p - q)};
  }

  const float denom = 1.0f / std::max(1e-12f, va + vb + vc);
  const float v = vb * denom;
  const float w = vc * denom;
  const MV3 q = a + ab * v + ac * w;
  return {q, 1.0f - v - w, v, w, mlen2(p - q)};
}

/// Exact Moller-Trumbore front-face entry test for swept segment `p0 -> p0 + d` against `(a, b, c)`.
inline bool segment_enters_triangle(
    const MV3& p0, const MV3& d, const MV3& a, const MV3& b, const MV3& c, const MV3& fn,
    float& out_t, float& out_u, float& out_v, float& out_w) noexcept {
  if (mdot(d, fn) >= -1e-6f) return false;
  if (mdot(p0 - a, fn) < -0.0025f) return false;
  const MV3 e1 = b - a, e2 = c - a, h = mcross(d, e2);
  const float det = mdot(e1, h);
  if (std::fabs(det) < 1e-12f) return false;
  const float inv_det = 1.0f / det;
  const MV3 s = p0 - a;
  const float v = mdot(s, h) * inv_det;
  if (v < -1e-4f || v > 1.0001f) return false;
  const MV3 q = mcross(s, e1);
  const float w = mdot(d, q) * inv_det;
  if (w < -1e-4f || v + w > 1.0001f) return false;
  const float t = mdot(e2, q) * inv_det;
  if (t < -1e-4f || t > 1.0001f) return false;
  out_t = std::clamp(t, 0.0f, 1.0f);
  out_v = std::clamp(v, 0.0f, 1.0f);
  out_w = std::clamp(w, 0.0f, 1.0f - out_v);
  out_u = std::max(0.0f, 1.0f - out_v - out_w);
  return true;
}

/// Classifies exterior skin/auricle/clothing meshes eligible for live hair collision.
inline bool classify_exterior_body_part(
    const std::string& name, bool has_skin_head_face, BodySurfaceRole& out_role) noexcept {
  if (name == "Skin_HeadFace" || (!has_skin_head_face && name == "Head") ||
      (name.rfind("Auricle_", 0) == 0 && name != "Auricle_ElasticCartilage")) {
    out_role = BodySurfaceRole::HeadFace; return true;
  }
  if (name == "Skin_IntegumentTorso" || name == "Skin_Torso") { out_role = BodySurfaceRole::Torso; return true; }
  if (name == "Skin_IntegumentLimbs" || name == "Skin_Limbs" || name == "Skin_Extremities") {
    out_role = BodySurfaceRole::Limb; return true;
  }
  if (name == "Clothing_BaseLayer" || name == "Clothing_OuterLayer" || name == "Clothing_LowerLayer") {
    out_role = BodySurfaceRole::Clothing; return true;
  }
  return false;
}

}  // namespace hair_mesh_detail

/// Fast, 100% deterministic 3D CSR spatial-hash collider over live posed skin & clothing triangles.
class HairBodyMeshCollider {
 public:
  struct PoseSnapshot {
    std::vector<std::array<float, 3>> pos;
    std::vector<std::array<float, 3>> nrm;
    bool has_all_nrm = false;
  };

  void clear() noexcept {
    active_part_indices_.clear(); active_verts_.clear(); tri_refs_.clear(); tris_.clear();
    tri_spheres_.clear(); tri_boxes_.clear(); cell_offsets_.clear(); cell_tris_.clear();
    cell_roles_.clear(); cell_counts_.clear(); write_ptr_.clear(); computed_nrm_.clear();
    nx_ = ny_ = nz_ = 0;
    has_head_mesh_ = has_torso_or_cloth_mesh_ = has_body_bounds_ = has_head_bounds_ = false;
  }

  /// Extracts hair-reachable exterior mesh topology ONCE during animator initialization.
  void prepare_topology(
      const anatomy::ProceduralSkeleton& rest_skel,
      const std::array<float, 3>& head_center_rest,
      float max_hair_reach_m) {
    using namespace hair_mesh_detail;
    clear();

    bool has_skin_hf = false;
    for (const auto& p : rest_skel.parts) {
      if (p.name == "Skin_HeadFace" && p.indices.size() >= 3u && p.positions.size() >= 9u) {
        has_skin_hf = true;
        break;
      }
    }

    const MV3 hc = mv3(head_center_rest);
    const float reach_m = std::max(0.55f, max_hair_reach_m);
    const float reach_r2 = reach_m * reach_m;

    std::vector<int32_t> part_vmap;
    for (size_t pi = 0u; pi < rest_skel.parts.size(); ++pi) {
      const auto& part = rest_skel.parts[pi];
      BodySurfaceRole role = BodySurfaceRole::Torso;
      if (!classify_exterior_body_part(part.name, has_skin_hf, role)) continue;
      const size_t nv = part.positions.size() / 3u;
      const size_t nt = part.indices.size() / 3u;
      if (nv < 3u || nt == 0u) continue;

      const bool cull_dense_crown = (role == BodySurfaceRole::HeadFace && nt > 16000u);
      const float crown_y_cut = hc.y + 0.025f;
      part_vmap.assign(nv, -1);
      size_t added_tris = 0u;
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t ia = part.indices[t * 3u];
        const uint32_t ib = part.indices[t * 3u + 1u];
        const uint32_t ic = part.indices[t * 3u + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;

        const MV3 a{part.positions[ia * 3u], part.positions[ia * 3u + 1u], part.positions[ia * 3u + 2u]};
        const MV3 b{part.positions[ib * 3u], part.positions[ib * 3u + 1u], part.positions[ib * 3u + 2u]};
        const MV3 c{part.positions[ic * 3u], part.positions[ic * 3u + 1u], part.positions[ic * 3u + 2u]};
        if (!mfinite(a) || !mfinite(b) || !mfinite(c)) continue;
        if (mlen2(mcross(b - a, c - a)) <= 1e-18f) continue;

        if (cull_dense_crown) {
          // Upper cranium on 4x micro-displaced heads (>16k tris) is rigid & covered in O(1) by 72x48 head_r_grid_;
          // retain all lower-head, face, ear, jaw, nape & deforming neck triangles at full exact resolution!
          if (std::min({a.y, b.y, c.y}) > crown_y_cut) continue;
        } else if (role != BodySurfaceRole::HeadFace) {
          const float da2 = mlen2(a - hc);
          const float db2 = mlen2(b - hc);
          const float dc2 = mlen2(c - hc);
          if (std::min({da2, db2, dc2}) > reach_r2) continue;
        }

        auto map_v = [&](uint32_t vi) -> uint32_t {
          if (part_vmap[vi] < 0) {
            part_vmap[vi] = static_cast<int32_t>(active_verts_.size());
            active_verts_.push_back({static_cast<uint16_t>(pi), vi});
          }
          return static_cast<uint32_t>(part_vmap[vi]);
        };
        const uint32_t ca = map_v(ia);
        const uint32_t cb = map_v(ib);
        const uint32_t cc = map_v(ic);
        tri_refs_.push_back({ca, cb, cc, role});
        ++added_tris;
      }
      if (added_tris > 0u) {
        active_part_indices_.push_back(static_cast<uint16_t>(pi));
        if (role == BodySurfaceRole::HeadFace) has_head_mesh_ = true;
        else has_torso_or_cloth_mesh_ = true;
      }
    }
    tris_.resize(tri_refs_.size());
    tri_spheres_.resize(tri_refs_.size());
    tri_boxes_.resize(tri_refs_.size());
  }

  /// Extracts posed active vertex positions & normals from `posed_skel` in parallel (100% deterministic).
  void extract_snapshot(const anatomy::ProceduralSkeleton& posed_skel, PoseSnapshot& out) const {
    const size_t nv = active_verts_.size();
    out.pos.resize(nv);
    out.nrm.resize(nv);
    if (nv == 0u) {
      out.has_all_nrm = true;
      return;
    }
    bool all_nrm = true;
    for (uint16_t pi : active_part_indices_) {
      if (pi >= posed_skel.parts.size()) continue;
      const auto& part = posed_skel.parts[pi];
      const size_t pnv = part.positions.size() / 3u;
      if (pnv > 0u && part.normals.size() != pnv * 3u) {
        all_nrm = false;
        break;
      }
    }
    out.has_all_nrm = all_nrm;

    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        const auto& ref = active_verts_[i];
        if (ref.part_idx >= posed_skel.parts.size()) {
          out.pos[i] = {0.0f, 0.0f, 0.0f};
          out.nrm[i] = {0.0f, 1.0f, 0.0f};
          continue;
        }
        const auto& part = posed_skel.parts[ref.part_idx];
        const size_t pnv = part.positions.size() / 3u;
        if (ref.v_idx >= pnv) {
          out.pos[i] = {0.0f, 0.0f, 0.0f};
          out.nrm[i] = {0.0f, 1.0f, 0.0f};
          continue;
        }
        const size_t o = static_cast<size_t>(ref.v_idx) * 3u;
        out.pos[i] = {part.positions[o], part.positions[o + 1u], part.positions[o + 2u]};
        if (part.normals.size() == pnv * 3u) {
          out.nrm[i] = {part.normals[o], part.normals[o + 1u], part.normals[o + 2u]};
        } else {
          out.nrm[i] = {0.0f, 0.0f, 0.0f};
        }
      }
    }, 512u);
  }

  /// Computes maximum vertex displacement between two pose snapshots (deterministic sequential/parallel).
  [[nodiscard]] float max_snapshot_delta_m(const PoseSnapshot& a, const PoseSnapshot& b) const noexcept {
    const size_t n = std::min(a.pos.size(), b.pos.size());
    float max_d2 = 0.0f;
    for (size_t i = 0u; i < n; ++i) {
      const float dx = a.pos[i][0] - b.pos[i][0];
      const float dy = a.pos[i][1] - b.pos[i][1];
      const float dz = a.pos[i][2] - b.pos[i][2];
      max_d2 = std::max(max_d2, dx * dx + dy * dy + dz * dz);
    }
    return std::sqrt(max_d2);
  }

  /// Linearly blends two pose snapshots at `alpha` in `[0, 1]` for smooth sub-frame collision tracking.
  void lerp_snapshots(const PoseSnapshot& a, const PoseSnapshot& b, float alpha, PoseSnapshot& out) const {
    using namespace hair_mesh_detail;
    const size_t n = std::min(a.pos.size(), b.pos.size());
    out.pos.resize(n);
    out.nrm.resize(n);
    out.has_all_nrm = a.has_all_nrm && b.has_all_nrm;
    const float w0 = 1.0f - alpha;
    const float w1 = alpha;
    bs::parallel_for_range(0u, n, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        out.pos[i] = {a.pos[i][0] * w0 + b.pos[i][0] * w1,
                      a.pos[i][1] * w0 + b.pos[i][1] * w1,
                      a.pos[i][2] * w0 + b.pos[i][2] * w1};
        if (out.has_all_nrm) {
          const MV3 nm = mv3(a.nrm[i]) * w0 + mv3(b.nrm[i]) * w1;
          out.nrm[i] = ma3(mnorm(nm, mv3(b.nrm[i])));
        } else {
          out.nrm[i] = {0.0f, 0.0f, 0.0f};
        }
      }
    }, 512u);
  }

  /// Rebuilds the 3D CSR spatial-hash grid from a posed vertex snapshot (`1T == 8T` bit-exact).
  void rebuild_from_snapshot(const PoseSnapshot& snap, float target_cell_m = 0.015f) {
    using namespace hair_mesh_detail;
    const size_t nt = tri_refs_.size();
    const size_t nv = active_verts_.size();
    nx_ = ny_ = nz_ = 0;
    has_body_bounds_ = false;
    has_head_bounds_ = false;
    if (nt == 0u || snap.pos.size() < nv) return;

    // Fallback exact angle-weighted outward vertex normals when any part lacked normals.
    const std::array<float, 3>* nrm_src = snap.nrm.data();
    if (!snap.has_all_nrm) {
      computed_nrm_.assign(nv, {0.0f, 0.0f, 0.0f});
      for (size_t t = 0u; t < nt; ++t) {
        const auto& tr = tri_refs_[t];
        const MV3 a = mv3(snap.pos[tr.ca]);
        const MV3 b = mv3(snap.pos[tr.cb]);
        const MV3 c = mv3(snap.pos[tr.cc]);
        const MV3 fn = mnorm(mcross(b - a, c - a), {0.0f, 1.0f, 0.0f});
        const MV3 ab = mnorm(b - a, {1.0f, 0.0f, 0.0f});
        const MV3 ac = mnorm(c - a, {0.0f, 1.0f, 0.0f});
        const MV3 bc = mnorm(c - b, {0.0f, 0.0f, 1.0f});
        const float ang_a = std::acos(std::clamp(mdot(ab, ac), -1.0f, 1.0f));
        const float ang_b = std::acos(std::clamp(mdot(ab * -1.0f, bc), -1.0f, 1.0f));
        const float ang_c = std::max(0.0f, 3.14159265f - ang_a - ang_b);
        auto acc = [&](uint32_t idx, float ang) {
          computed_nrm_[idx][0] += fn.x * ang;
          computed_nrm_[idx][1] += fn.y * ang;
          computed_nrm_[idx][2] += fn.z * ang;
        };
        acc(tr.ca, ang_a);
        acc(tr.cb, ang_b);
        acc(tr.cc, ang_c);
      }
      for (size_t i = 0u; i < nv; ++i) {
        const MV3 sn = mv3(snap.nrm[i]);
        if (mlen2(sn) > 1e-4f) {
          computed_nrm_[i] = ma3(mnorm(sn, {0.0f, 1.0f, 0.0f}));
        } else {
          computed_nrm_[i] = ma3(mnorm(mv3(computed_nrm_[i]), {0.0f, 1.0f, 0.0f}));
        }
      }
      nrm_src = computed_nrm_.data();
    }

    // Step 1 (parallel): Build cache-friendly triangle geometry, 16-byte bounding spheres & tight AABBs.
    tris_.resize(nt);
    tri_spheres_.resize(nt);
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const auto& tr = tri_refs_[t];
        const MV3 a = mv3(snap.pos[tr.ca]);
        const MV3 b = mv3(snap.pos[tr.cb]);
        const MV3 c = mv3(snap.pos[tr.cc]);
        TriGeom g{};
        g.role = tr.role;
        g.valid = false;
        if (!mfinite(a) || !mfinite(b) || !mfinite(c)) {
          tris_[t] = g;
          tri_spheres_[t] = {0.0f, 0.0f, 0.0f, -1.0f, static_cast<uint8_t>(tr.role)};
          continue;
        }
        const MV3 cr = mcross(b - a, c - a);
        const float cr_l = mlen(cr);
        if (cr_l <= 1e-9f || !std::isfinite(cr_l)) {
          tris_[t] = g;
          tri_spheres_[t] = {0.0f, 0.0f, 0.0f, -1.0f, static_cast<uint8_t>(tr.role)};
          continue;
        }
        MV3 fn = cr * (1.0f / cr_l);
        const MV3 na = mnorm(mv3(nrm_src[tr.ca]), fn);
        const MV3 nb = mnorm(mv3(nrm_src[tr.cb]), fn);
        const MV3 nc = mnorm(mv3(nrm_src[tr.cc]), fn);
        if (mdot(fn, na + nb + nc) < -1e-4f) fn = fn * -1.0f;

        const MV3 ctr = (a + b + c) * (1.0f / 3.0f);
        const float rad = std::sqrt(std::max({mlen2(a - ctr), mlen2(b - ctr), mlen2(c - ctr)}));
        g.a = a; g.b = b; g.c = c;
        g.na = na; g.nb = nb; g.nc = nc; g.fn = fn;
        g.bmin = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        g.bmax = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        g.valid = true;
        tris_[t] = g;
        tri_spheres_[t] = {ctr.x, ctr.y, ctr.z, rad, static_cast<uint8_t>(tr.role)};
      }
    }, 256u);

    // Step 2 (deterministic sequential): Global AABB + non-head body AABB + head AABB.
    MV3 gmin{1e9f, 1e9f, 1e9f}, gmax{-1e9f, -1e9f, -1e9f};
    MV3 bm_min{1e9f, 1e9f, 1e9f}, bm_max{-1e9f, -1e9f, -1e9f};
    MV3 hm_min{1e9f, 1e9f, 1e9f}, hm_max{-1e9f, -1e9f, -1e9f};
    size_t valid_cnt = 0u;
    for (size_t t = 0u; t < nt; ++t) {
      const auto& g = tris_[t];
      if (!g.valid) continue;
      ++valid_cnt;
      gmin.x = std::min(gmin.x, g.bmin.x); gmax.x = std::max(gmax.x, g.bmax.x);
      gmin.y = std::min(gmin.y, g.bmin.y); gmax.y = std::max(gmax.y, g.bmax.y);
      gmin.z = std::min(gmin.z, g.bmin.z); gmax.z = std::max(gmax.z, g.bmax.z);
      if (g.role == BodySurfaceRole::HeadFace) {
        has_head_bounds_ = true;
        hm_min.x = std::min(hm_min.x, g.bmin.x); hm_max.x = std::max(hm_max.x, g.bmax.x);
        hm_min.y = std::min(hm_min.y, g.bmin.y); hm_max.y = std::max(hm_max.y, g.bmax.y);
        hm_min.z = std::min(hm_min.z, g.bmin.z); hm_max.z = std::max(hm_max.z, g.bmax.z);
      } else {
        has_body_bounds_ = true;
        bm_min.x = std::min(bm_min.x, g.bmin.x); bm_max.x = std::max(bm_max.x, g.bmax.x);
        bm_min.y = std::min(bm_min.y, g.bmin.y); bm_max.y = std::max(bm_max.y, g.bmax.y);
        bm_min.z = std::min(bm_min.z, g.bmin.z); bm_max.z = std::max(bm_max.z, g.bmax.z);
      }
    }
    if (valid_cnt == 0u) return;

    cell_size_ = std::max(0.010f, target_cell_m);
    const MV3 pad{cell_size_, cell_size_, cell_size_};
    bmin_ = gmin - pad; bmax_ = gmax + pad;
    body_bmin_ = bm_min - pad; body_bmax_ = bm_max + pad;
    head_bmin_ = hm_min - pad; head_bmax_ = hm_max + pad;

    const MV3 span = bmax_ - bmin_;
    const float max_span = std::max({span.x, span.y, span.z, 0.15f});
    if (max_span / cell_size_ > 124.0f) cell_size_ = max_span / 124.0f;
    inv_cell_ = 1.0f / cell_size_;

    nx_ = std::clamp(static_cast<int>(std::ceil(span.x * inv_cell_)), 1, 128);
    ny_ = std::clamp(static_cast<int>(std::ceil(span.y * inv_cell_)), 1, 128);
    nz_ = std::clamp(static_cast<int>(std::ceil(span.z * inv_cell_)), 1, 128);
    while (static_cast<size_t>(nx_) * static_cast<size_t>(ny_) * static_cast<size_t>(nz_) > 524288u) {
      cell_size_ *= 1.12f;
      inv_cell_ = 1.0f / cell_size_;
      nx_ = std::clamp(static_cast<int>(std::ceil(span.x * inv_cell_)), 1, 128);
      ny_ = std::clamp(static_cast<int>(std::ceil(span.y * inv_cell_)), 1, 128);
      nz_ = std::clamp(static_cast<int>(std::ceil(span.z * inv_cell_)), 1, 128);
    }

    // Step 3 (parallel): Tight AABB integer cell ranges per triangle.
    tri_boxes_.resize(nt);
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const auto& g = tris_[t];
        if (!g.valid) {
          tri_boxes_[t] = {1, 0, 1, 0, 1, 0};
          continue;
        }
        tri_boxes_[t] = {
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmin.x - bmin_.x) * inv_cell_)), 0, nx_ - 1)),
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmax.x - bmin_.x) * inv_cell_)), 0, nx_ - 1)),
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmin.y - bmin_.y) * inv_cell_)), 0, ny_ - 1)),
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmax.y - bmin_.y) * inv_cell_)), 0, ny_ - 1)),
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmin.z - bmin_.z) * inv_cell_)), 0, nz_ - 1)),
            static_cast<uint16_t>(std::clamp(static_cast<int>(std::floor((g.bmax.z - bmin_.z) * inv_cell_)), 0, nz_ - 1)),
        };
      }
    }, 256u);

    // Step 4 (deterministic ascending scatter): CSR offsets, role masks & flat triangle indices (`1T == 8T`).
    const size_t total_cells = static_cast<size_t>(nx_) * static_cast<size_t>(ny_) * static_cast<size_t>(nz_);
    cell_counts_.assign(total_cells, 0u);
    cell_roles_.assign(total_cells, 0u);
    const size_t stride_y = static_cast<size_t>(nx_);
    const size_t stride_z = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);

    for (size_t t = 0u; t < nt; ++t) {
      const auto& bx = tri_boxes_[t];
      if (bx.ix0 > bx.ix1) continue;
      const BodySurfaceRole rl = tris_[t].role;
      const uint8_t rbit = (rl == BodySurfaceRole::Clothing) ? 2u : ((rl == BodySurfaceRole::HeadFace) ? 4u : 1u);
      for (uint16_t iz = bx.iz0; iz <= bx.iz1; ++iz) {
        const size_t oz = static_cast<size_t>(iz) * stride_z;
        for (uint16_t iy = bx.iy0; iy <= bx.iy1; ++iy) {
          const size_t oy = oz + static_cast<size_t>(iy) * stride_y;
          for (uint16_t ix = bx.ix0; ix <= bx.ix1; ++ix) {
            const size_t ci = oy + static_cast<size_t>(ix);
            ++cell_counts_[ci];
            cell_roles_[ci] |= rbit;
          }
        }
      }
    }

    cell_offsets_.resize(total_cells + 1u);
    uint32_t running = 0u;
    for (size_t c = 0u; c < total_cells; ++c) {
      cell_offsets_[c] = running;
      running += cell_counts_[c];
    }
    cell_offsets_[total_cells] = running;

    cell_tris_.resize(running);
    write_ptr_.assign(cell_offsets_.begin(), cell_offsets_.begin() + static_cast<ptrdiff_t>(total_cells));
    for (size_t t = 0u; t < nt; ++t) {
      const auto& bx = tri_boxes_[t];
      if (bx.ix0 > bx.ix1) continue;
      const uint32_t tid = static_cast<uint32_t>(t);
      for (uint16_t iz = bx.iz0; iz <= bx.iz1; ++iz) {
        const size_t oz = static_cast<size_t>(iz) * stride_z;
        for (uint16_t iy = bx.iy0; iy <= bx.iy1; ++iy) {
          const size_t oy = oz + static_cast<size_t>(iy) * stride_y;
          for (uint16_t ix = bx.ix0; ix <= bx.ix1; ++ix) {
            cell_tris_[write_ptr_[oy + static_cast<size_t>(ix)]++] = tid;
          }
        }
      }
    }
  }

  /// Convenience single-shot build directly from a posed skeleton.
  void rebuild_from_skeleton(const anatomy::ProceduralSkeleton& posed_skel, float target_cell_m = 0.015f) {
    PoseSnapshot snap{};
    extract_snapshot(posed_skel, snap);
    rebuild_from_snapshot(snap, target_cell_m);
  }

  /// Queries closest skin/body, clothing, and optional head/neck surface hits with center-first cell AABB pruning.
  void query_closest_hits(
      const std::array<float, 3>& p_arr, bool include_head, BodySurfaceHit& out_body,
      BodySurfaceHit& out_cloth, BodySurfaceHit& out_head, float max_query_d_m = 0.0f) const noexcept {
    using namespace hair_mesh_detail;
    out_body = {}; out_cloth = {}; out_head = {};
    if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0 || tris_.empty()) return;

    const MV3 p = mv3(p_arr);
    if (p.x < bmin_.x || p.x > bmax_.x || p.y < bmin_.y || p.y > bmax_.y || p.z < bmin_.z || p.z > bmax_.z) return;
    if (include_head && (!has_head_bounds_ || p.x < head_bmin_.x || p.x > head_bmax_.x ||
                         p.y < head_bmin_.y || p.y > head_bmax_.y || p.z < head_bmin_.z || p.z > head_bmax_.z)) {
      include_head = false;
    }
    const bool in_body = has_body_bounds_ && (p.x >= body_bmin_.x && p.x <= body_bmax_.x &&
                                              p.y >= body_bmin_.y && p.y <= body_bmax_.y &&
                                              p.z >= body_bmin_.z && p.z <= body_bmax_.z);
    if (!include_head && !in_body) return;

    const int cx = std::clamp(static_cast<int>(std::floor((p.x - bmin_.x) * inv_cell_)), 0, nx_ - 1);
    const int cy = std::clamp(static_cast<int>(std::floor((p.y - bmin_.y) * inv_cell_)), 0, ny_ - 1);
    const int cz = std::clamp(static_cast<int>(std::floor((p.z - bmin_.z) * inv_cell_)), 0, nz_ - 1);
    const int ix0 = std::max(0, cx - 1), ix1 = std::min(nx_ - 1, cx + 1);
    const int iy0 = std::max(0, cy - 1), iy1 = std::min(ny_ - 1, cy + 1);
    const int iz0 = std::max(0, cz - 1), iz1 = std::min(nz_ - 1, cz + 1);

    const float max_d = (max_query_d_m > 1e-4f) ? std::min(cell_size_, max_query_d_m) : cell_size_;
    struct Track { float d2 = 0.0f, d = 0.0f; uint32_t tid = UINT32_MAX; VoronoiTriHit vh{}; BodySurfaceRole role = BodySurfaceRole::Torso; };
    Track tb{max_d * max_d, max_d, UINT32_MAX, {}, BodySurfaceRole::Torso};
    Track tc{max_d * max_d, max_d, UINT32_MAX, {}, BodySurfaceRole::Clothing};
    Track th{max_d * max_d, max_d, UINT32_MAX, {}, BodySurfaceRole::HeadFace};

    const size_t stride_y = static_cast<size_t>(nx_), stride_z = stride_y * static_cast<size_t>(ny_);
    const uint8_t want_mask = static_cast<uint8_t>((in_body ? 3u : 0u) | (include_head ? 4u : 0u));

    auto scan_cell = [&](size_t ci, float cell_d2) noexcept {
      const uint8_t rmask = cell_roles_[ci] & want_mask;
      if (rmask == 0u) return;
      const bool need_b = ((rmask & 1u) != 0u) && (cell_d2 < tb.d2);
      const bool need_c = ((rmask & 2u) != 0u) && (cell_d2 < tc.d2);
      const bool need_h = ((rmask & 4u) != 0u) && (cell_d2 < th.d2);
      if (!need_b && !need_c && !need_h) return;

      for (uint32_t k = cell_offsets_[ci], end = cell_offsets_[ci + 1u]; k < end; ++k) {
        const uint32_t tid = cell_tris_[k];
        const TriSphere& sp = tri_spheres_[tid];
        Track* dst = nullptr;
        if (sp.role == static_cast<uint8_t>(BodySurfaceRole::Clothing)) { if (!need_c) continue; dst = &tc; }
        else if (sp.role == static_cast<uint8_t>(BodySurfaceRole::HeadFace)) { if (!need_h) continue; dst = &th; }
        else { if (!need_b) continue; dst = &tb; }
        const float dx = p.x - sp.cx, dy = p.y - sp.cy, dz = p.z - sp.cz, lim = dst->d + sp.rad;
        if (dx * dx + dy * dy + dz * dz >= lim * lim) continue;
        const TriGeom& tr = tris_[tid];
        const VoronoiTriHit vh = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
        if (vh.d2 < dst->d2 - 1e-12f || (std::fabs(vh.d2 - dst->d2) <= 1e-12f && tid < dst->tid)) {
          dst->d2 = vh.d2; dst->d = std::sqrt(std::max(0.0f, vh.d2));
          dst->tid = tid; dst->vh = vh; dst->role = tr.role;
        }
      }
    };

    // Visit center cell first to tighten `tb/tc/th.d2` immediately before checking any neighbor cell!
    scan_cell(static_cast<size_t>(cz) * stride_z + static_cast<size_t>(cy) * stride_y + static_cast<size_t>(cx), 0.0f);
    for (int iz = iz0; iz <= iz1; ++iz) {
      const float z0 = bmin_.z + static_cast<float>(iz) * cell_size_;
      const float dz = (p.z < z0) ? (z0 - p.z) : ((p.z > z0 + cell_size_) ? (p.z - (z0 + cell_size_)) : 0.0f);
      const float dz2 = dz * dz;
      const size_t oz = static_cast<size_t>(iz) * stride_z;
      for (int iy = iy0; iy <= iy1; ++iy) {
        const float y0 = bmin_.y + static_cast<float>(iy) * cell_size_;
        const float dy = (p.y < y0) ? (y0 - p.y) : ((p.y > y0 + cell_size_) ? (p.y - (y0 + cell_size_)) : 0.0f);
        const float dyz2 = dz2 + dy * dy;
        const size_t oy = oz + static_cast<size_t>(iy) * stride_y;
        for (int ix = ix0; ix <= ix1; ++ix) {
          if (ix == cx && iy == cy && iz == cz) continue;
          const float x0 = bmin_.x + static_cast<float>(ix) * cell_size_;
          const float dx = (p.x < x0) ? (x0 - p.x) : ((p.x > x0 + cell_size_) ? (p.x - (x0 + cell_size_)) : 0.0f);
          scan_cell(oy + static_cast<size_t>(ix), dyz2 + dx * dx);
        }
      }
    }

    auto finalize = [&](const Track& tk, BodySurfaceHit& out) noexcept {
      if (tk.tid == UINT32_MAX) return;
      const TriGeom& tr = tris_[tk.tid];
      const MV3 diff = p - tk.vh.q;
      const MV3 n_sm = mnorm(tr.na * tk.vh.u + tr.nb * tk.vh.v + tr.nc * tk.vh.w, tr.fn);
      const bool interior = (tk.vh.u > 1e-4f && tk.vh.v > 1e-4f && tk.vh.w > 1e-4f);
      const float sd = interior ? mdot(diff, tr.fn) : mdot(diff, n_sm);
      MV3 n_out = (mdot(n_sm, tr.fn) > 0.15f) ? n_sm : tr.fn;
      if (sd > 0.0f && tk.d > 1e-6f) n_out = diff * (1.0f / tk.d);
      out = {true, ma3(tk.vh.q), ma3(n_out), sd, tk.d, tk.role};
    };
    finalize(tb, out_body); finalize(tc, out_cloth); finalize(th, out_head);
  }

  /// Deterministic continuous swept segment-vs-triangle entry query (`1T == 8T` bit-exact).
  bool query_swept_entry(
      const std::array<float, 3>& p0_arr, const std::array<float, 3>& p1_arr, bool include_head,
      float& out_t, std::array<float, 3>& out_q, std::array<float, 3>& out_n, BodySurfaceRole& out_role) const noexcept {
    using namespace hair_mesh_detail;
    if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0 || tris_.empty()) return false;
    const MV3 p0 = mv3(p0_arr), p1 = mv3(p1_arr), d = p1 - p0;
    const float d2 = mlen2(d);
    if (d2 < 1e-10f) return false;
    const float smin_x = std::min(p0.x, p1.x), smax_x = std::max(p0.x, p1.x);
    const float smin_y = std::min(p0.y, p1.y), smax_y = std::max(p0.y, p1.y);
    const float smin_z = std::min(p0.z, p1.z), smax_z = std::max(p0.z, p1.z);
    if (smax_x < bmin_.x || smin_x > bmax_.x || smax_y < bmin_.y || smin_y > bmax_.y ||
        smax_z < bmin_.z || smin_z > bmax_.z) return false;
    const int ix0 = std::clamp(static_cast<int>(std::floor((smin_x - bmin_.x) * inv_cell_)), 0, nx_ - 1);
    const int ix1 = std::clamp(static_cast<int>(std::floor((smax_x - bmin_.x) * inv_cell_)), 0, nx_ - 1);
    const int iy0 = std::clamp(static_cast<int>(std::floor((smin_y - bmin_.y) * inv_cell_)), 0, ny_ - 1);
    const int iy1 = std::clamp(static_cast<int>(std::floor((smax_y - bmin_.y) * inv_cell_)), 0, ny_ - 1);
    const int iz0 = std::clamp(static_cast<int>(std::floor((smin_z - bmin_.z) * inv_cell_)), 0, nz_ - 1);
    const int iz1 = std::clamp(static_cast<int>(std::floor((smax_z - bmin_.z) * inv_cell_)), 0, nz_ - 1);
    if ((ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 125) return false;

    const float inv_d2 = 1.0f / d2;
    const size_t stride_y = static_cast<size_t>(nx_), stride_z = stride_y * static_cast<size_t>(ny_);
    const uint8_t want_mask = static_cast<uint8_t>(3u | (include_head ? 4u : 0u));
    float best_t = 2.0f, bu = 1.0f, bv = 0.0f, bw = 0.0f;
    uint32_t best_tid = UINT32_MAX;

    for (int iz = iz0; iz <= iz1; ++iz) {
      const size_t oz = static_cast<size_t>(iz) * stride_z;
      for (int iy = iy0; iy <= iy1; ++iy) {
        const size_t oy = oz + static_cast<size_t>(iy) * stride_y;
        for (int ix = ix0; ix <= ix1; ++ix) {
          const size_t ci = oy + static_cast<size_t>(ix);
          if ((cell_roles_[ci] & want_mask) == 0u) continue;
          for (uint32_t k = cell_offsets_[ci], end = cell_offsets_[ci + 1u]; k < end; ++k) {
            const uint32_t tid = cell_tris_[k];
            const TriSphere& sp = tri_spheres_[tid];
            if (!include_head && sp.role == static_cast<uint8_t>(BodySurfaceRole::HeadFace)) continue;
            const MV3 sc{sp.cx, sp.cy, sp.cz};
            const float pr = std::clamp(mdot(sc - p0, d) * inv_d2, 0.0f, 1.0f), rl = sp.rad + 0.001f;
            if (mlen2(sc - (p0 + d * pr)) > rl * rl) continue;
            const TriGeom& tr = tris_[tid];
            float t_hit = 0.0f, u = 0.0f, v = 0.0f, w = 0.0f;
            if (segment_enters_triangle(p0, d, tr.a, tr.b, tr.c, tr.fn, t_hit, u, v, w)) {
              if (t_hit < best_t - 1e-6f || (std::fabs(t_hit - best_t) <= 1e-6f && tid < best_tid)) {
                best_t = t_hit; best_tid = tid; bu = u; bv = v; bw = w;
              }
            }
          }
        }
      }
    }
    if (best_tid == UINT32_MAX) return false;
    const TriGeom& tr = tris_[best_tid];
    const MV3 n_sm = mnorm(tr.na * bu + tr.nb * bv + tr.nc * bw, tr.fn);
    out_t = best_t; out_q = ma3(p0 + d * best_t);
    out_n = ma3((mdot(n_sm, tr.fn) > 0.15f) ? n_sm : tr.fn);
    out_role = tr.role;
    return true;
  }

  /// Catches fast-moving particles tunneling across neck/clavicle/shoulder/back triangles with gentle tangent glide.
  bool resolve_swept_motion(
      std::array<float, 3>& p_arr, const std::array<float, 3>& prev_p_arr, std::array<float, 3>* vel_arr,
      float head_clr_m, float body_clr_m, float cloth_clr_m, float fric_scale,
      std::array<float, 3>* out_q = nullptr, std::array<float, 3>* out_n = nullptr,
      float* out_contact_drag = nullptr) const noexcept {
    using namespace hair_mesh_detail;
    const MV3 prev_p = mv3(prev_p_arr), p = mv3(p_arr), d = p - prev_p;
    if (mlen2(d) <= 0.0022f * 0.0022f) return false;
    float t_hit = 0.0f;
    std::array<float, 3> q_arr{}, n_arr{};
    BodySurfaceRole role = BodySurfaceRole::Torso;
    if (!query_swept_entry(prev_p_arr, p_arr, head_clr_m > 0.0f, t_hit, q_arr, n_arr, role)) return false;
    const float clr = (role == BodySurfaceRole::Clothing) ? cloth_clr_m
                      : ((role == BodySurfaceRole::HeadFace) ? head_clr_m : body_clr_m);
    const float base_mu = (role == BodySurfaceRole::Clothing) ? 0.38f
                          : ((role == BodySurfaceRole::HeadFace) ? 0.26f : 0.32f);
    const float drag_v = (role == BodySurfaceRole::Clothing) ? 0.42f
                         : ((role == BodySurfaceRole::HeadFace) ? 0.32f : 0.38f);
    const MV3 q = mv3(q_arr), n = mv3(n_arr), rem = d * (1.0f - t_hit);
    const MV3 rem_t = rem - n * mdot(rem, n);
    const float mu = std::clamp(base_mu * fric_scale, 0.0f, 0.85f);
    p_arr = ma3(q + n * (clr + 0.00030f) + rem_t * std::clamp(1.0f - 0.50f * mu, 0.28f, 0.92f));
    if (vel_arr) {
      MV3 v = mv3(*vel_arr);
      const float vn = mdot(v, n);
      if (vn < 0.0f) v = v - n * vn;
      *vel_arr = ma3(v * (1.0f - 0.14f * mu));
    }
    if (out_q) *out_q = q_arr;
    if (out_n) *out_n = n_arr;
    if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, drag_v);
    return true;
  }

  /// Resolves point `p` strictly outside live skin, neck/head, and clothing triangles with Coulomb friction.
  bool resolve_point(
      std::array<float, 3>& p_arr, const std::array<float, 3>* prev_p_arr, std::array<float, 3>* vel_arr,
      float head_clr_m, float body_clr_m, float cloth_clr_m, float fric_scale, int max_passes,
      std::array<float, 3>* out_q = nullptr, std::array<float, 3>* out_n = nullptr,
      float* out_contact_drag = nullptr, bool head_penetrate_only = false,
      bool* out_near_surface = nullptr) const noexcept {
    using namespace hair_mesh_detail;
    if (nx_ <= 0 || tris_.empty()) return false;
    bool any_pushed = false;
    const bool want_head = (head_clr_m > 0.0f);
    const float q_lim = std::max({head_clr_m, body_clr_m, cloth_clr_m}) + 0.0085f;
    for (int pass = 0; pass < max_passes; ++pass) {
      BodySurfaceHit hb{}, hc{}, hh{};
      query_closest_hits(p_arr, want_head, hb, hc, hh, q_lim);
      if (out_near_surface && (hb.hit || hc.hit || hh.hit)) *out_near_surface = true;
      bool pass_pushed = false;
      auto apply_hit = [&](const BodySurfaceHit& h, float clr, float base_mu, float drag_v, bool pen_only) {
        if (!h.hit) return;
        const float eff_sd = (h.signed_dist_m <= 0.0f) ? h.signed_dist_m : h.dist_m;
        if ((pen_only && eff_sd >= 0.0005f) || eff_sd >= clr) return;
        // +0.25 mm hysteresis pad prevents floating-point re-triggering on the very next pass/micro-iteration!
        const float clr_push = clr + 0.00025f, pen = clr_push - eff_sd;
        const MV3 q = mv3(h.pt), n = mv3(h.normal);
        MV3 p = q + n * clr_push;
        if (prev_p_arr && vel_arr && pass == 0) {
          const float mu = std::clamp(base_mu * fric_scale, 0.0f, 0.85f);
          if (mu > 1e-4f && pen > 1e-7f) {
            const MV3 dp = p - mv3(*prev_p_arr), dp_t = dp - n * mdot(dp, n);
            const float tl = mlen(dp_t);
            if (tl > 1e-7f) {
              // Smooth regularized Coulomb slip avoids stick-slip popping along neck/clavicle/back.
              const float slip = std::min(0.86f, (mu * pen) / std::sqrt(tl * tl + 1.2e-7f));
              p = p - dp_t * slip;
              const float h_post = mdot(p - q, n);
              if (h_post < clr_push) p = p + n * (clr_push - h_post);
            }
          }
          MV3 v = mv3(*vel_arr);
          const float vn = mdot(v, n);
          if (vn < 0.0f) v = v - n * vn;
          *vel_arr = ma3(v * (1.0f - 0.12f * mu));
        }
        p_arr = ma3(p);
        if (out_q) *out_q = h.pt;
        if (out_n) *out_n = h.normal;
        if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, drag_v);
        pass_pushed = any_pushed = true;
      };
      // Priority order: Torso/Limb skin first, then Head/Neck skin, then overlying Clothing straps/garments.
      apply_hit(hb, body_clr_m, 0.32f, 0.38f, false);
      if (want_head) apply_hit(hh, head_clr_m, 0.26f, 0.32f, head_penetrate_only);
      apply_hit(hc, cloth_clr_m, 0.38f, 0.42f, false);
      if (!pass_pushed) break;
    }
    return any_pushed;
  }

  /// Clears curved shoulder/neck/trapezius/strap chord penetrations along segment `(p_prev, p_cur)`.
  bool resolve_segment_chord(
      const std::array<float, 3>& p_prev_arr, std::array<float, 3>& p_cur_arr,
      float head_clr_m, float body_clr_m, float cloth_clr_m,
      std::array<float, 3>* out_q = nullptr, std::array<float, 3>* out_n = nullptr,
      bool check_quarters = true) const noexcept {
    using namespace hair_mesh_detail;
    if (nx_ <= 0 || tris_.empty()) return false;
    const MV3 p0 = mv3(p_prev_arr);
    MV3 p1 = mv3(p_cur_arr);
    if (std::max(p0.x, p1.x) < bmin_.x || std::min(p0.x, p1.x) > bmax_.x ||
        std::max(p0.y, p1.y) < bmin_.y || std::min(p0.y, p1.y) > bmax_.y ||
        std::max(p0.z, p1.z) < bmin_.z || std::min(p0.z, p1.z) > bmax_.z) return false;
    const float seg_len = mlen(p1 - p0);
    if (seg_len < 1e-5f) return false;

    bool any_pushed = false;
    // Continuous segment-vs-triangle piercing guard prevents fast segments slicing through clavicle/neck ridges.
    float t_hit = 0.0f;
    std::array<float, 3> hq{}, hn{};
    BodySurfaceRole hrole = BodySurfaceRole::Torso;
    if (query_swept_entry(p_prev_arr, p_cur_arr, head_clr_m > 0.0f, t_hit, hq, hn, hrole)) {
      const float hclr = (hrole == BodySurfaceRole::Clothing) ? cloth_clr_m
                         : ((hrole == BodySurfaceRole::HeadFace) ? head_clr_m : body_clr_m);
      const MV3 n = mv3(hn), q = mv3(hq);
      const float d_end = mdot(p1 - q, n);
      if (d_end < hclr + 0.00025f) {
        const float lev = std::clamp(1.0f / std::max(t_hit, 0.38f), 1.0f, 2.15f);
        p1 = p1 + n * ((hclr + 0.00025f - d_end) * std::min(1.0f, 0.65f * lev));
        p_cur_arr = ma3(p1);
        if (out_q) *out_q = hq;
        if (out_n) *out_n = hn;
        any_pushed = true;
      }
    }

    const float ts_long[3] = {0.50f, 0.25f, 0.75f};
    const int n_t = ((check_quarters && seg_len > 0.014f) || seg_len > 0.020f) ? 3 : 1;
    for (int iter = 0; iter < 2; ++iter) {
      bool iter_pushed = false;
      for (int ti = 0; ti < n_t; ++ti) {
        const float t = ts_long[ti];
        const MV3 m_orig = p0 * (1.0f - t) + p1 * t;
        std::array<float, 3> m_cur = ma3(m_orig), mq{}, mn{};
        if (resolve_point(m_cur, nullptr, nullptr, head_clr_m, body_clr_m, cloth_clr_m, 1.0f, 1, &mq, &mn)) {
          // Damped geometric leverage eliminates outward snapping/popping on curved shoulder/clavicle chords.
          p1 = p1 + (mv3(m_cur) - m_orig) * std::min(2.25f, 1.0f / std::max(t, 0.38f));
          if (out_q) *out_q = mq;
          if (out_n) *out_n = mn;
          iter_pushed = any_pushed = true;
        }
      }
      if (!iter_pushed) break;
      p_cur_arr = ma3(p1);
      (void)resolve_point(p_cur_arr, nullptr, nullptr, head_clr_m, body_clr_m, cloth_clr_m, 1.0f, 1, out_q, out_n);
      p1 = mv3(p_cur_arr);
    }
    if (any_pushed) p_cur_arr = ma3(p1);
    return any_pushed;
  }

  /// Projects `p_cur` onto the exact circle intersecting sphere `(p_prev, L0)` and the tangent
  /// clearance plane at `p_cur` with outward normal `contact_n`, preserving exact segment length.
  static std::array<float, 3> slide_on_tangent_plane_inextensible(
      const std::array<float, 3>& p_prev_arr, const std::array<float, 3>& p_cur_arr, float L0,
      const std::array<float, 3>& contact_n_arr, const std::array<float, 3>& rest_fb_arr) noexcept {
    using namespace hair_mesh_detail;
    const MV3 p_prev = mv3(p_prev_arr), p_cur = mv3(p_cur_arr), fb = mv3(rest_fb_arr);
    const MV3 n = mnorm(mv3(contact_n_arr), {0.0f, 1.0f, 0.0f});
    const float h = mdot(p_prev - p_cur, n);
    if (h >= L0 * 0.995f || h <= -L0 * 0.98f) {
      const MV3 df = p_cur - p_prev;
      const float ld = mlen(df);
      return ma3((ld > 1e-7f) ? (p_prev + df * (L0 / ld)) : (p_prev + fb));
    }
    const MV3 c_plane = p_prev - n * h, tang_raw = p_cur - c_plane;
    const MV3 tang_proj = tang_raw - n * mdot(tang_raw, n);
    const float r_circ = std::sqrt(std::max(0.0f, L0 * L0 - h * h));
    const MV3 t_dir = mnorm(tang_proj, mnorm(fb - n * mdot(fb, n), {0.0f, -1.0f, 0.0f}));
    return ma3(c_plane + t_dir * r_circ);
  }

  /// Computes per-role minimum surface clearances accounting for fiber/ribbon thickness and root taper.
  static void compute_role_clearances(
      uint8_t sclass_u8, float free_u, float user_clr_m, float max_seg_rad_m, bool has_head_mesh,
      float& out_head_clr, float& out_body_clr, float& out_cloth_clr) noexcept {
    const float body_base = std::max(user_clr_m, 0.0042f) + max_seg_rad_m + 0.0005f;
    out_body_clr = out_cloth_clr = body_base;
    if (!has_head_mesh) { out_head_clr = 0.0f; return; }
    auto sm01 = [](float e0, float e1, float x) noexcept {
      const float t = std::clamp((x - e0) / std::max(1e-6f, e1 - e0), 0.0f, 1.0f);
      return t * t * (3.0f - 2.0f * t);
    };
    if (sclass_u8 == 0u) {  // RigidScalp
      out_head_clr = 0.0014f + max_seg_rad_m;
      out_body_clr = out_cloth_clr = std::max(user_clr_m, 0.0036f) + max_seg_rad_m + 0.0004f;
    } else if (sclass_u8 == 1u) {  // FaceWisp
      out_head_clr = 0.0018f + (0.0034f + max_seg_rad_m - 0.0018f) * sm01(0.0f, 0.35f, free_u);
    } else {  // PonytailTail / LooseWave
      const float w = sm01(0.0f, (sclass_u8 == 2u) ? 0.14f : 0.18f, free_u);
      const float root_c = std::max(user_clr_m, 0.0022f);
      out_head_clr = root_c + (body_base - root_c) * w;
    }
  }

  /// Fits strictly inset (`5..6 mm` inside live skin) interior core capsules from `Skin_IntegumentTorso`
  /// so deeply embedded hair particles always receive an unambiguous outward direction toward the true outer wall.
  static bool build_skin_fitted_interior_capsules(
      const anatomy::ProceduralSkeleton& rest_skel,
      const anatomy::SkeletonRig& rig,
      float hs,
      const std::array<float, 3>& neck_bot_arr,
      const std::array<float, 3>& neck_top_arr,
      std::vector<FittedBodyCapsule>& out_caps) {
    using namespace hair_mesh_detail;
    const anatomy::ProceduralBoneMesh* torso = nullptr;
    for (const auto& p : rest_skel.parts) {
      if ((p.name == "Skin_IntegumentTorso" || p.name == "Skin_Torso") && p.positions.size() >= 36u) {
        torso = &p;
        break;
      }
    }
    if (!torso) return false;

    const MV3 neck_bot = mv3(neck_bot_arr);
    const MV3 neck_top = mv3(neck_top_arr);
    const size_t nv = torso->positions.size() / 3u;

    auto measure_band = [&](float y0, float y1, float max_abs_x,
                            float& x_min, float& x_max, float& z_back, float& z_front) -> size_t {
      x_min = 1e9f; x_max = -1e9f; z_back = 1e9f; z_front = -1e9f;
      size_t cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = torso->positions[i * 3u];
        const float py = torso->positions[i * 3u + 1u];
        const float pz = torso->positions[i * 3u + 2u];
        if (py < y0 || py > y1 || std::fabs(px) > max_abs_x) continue;
        x_min = std::min(x_min, px); x_max = std::max(x_max, px);
        z_back = std::min(z_back, pz); z_front = std::max(z_front, pz);
        ++cnt;
      }
      return cnt;
    };

    // Collect torso + neck skin vertices so every fitted interior capsule is strictly clamped inside real skin.
    std::vector<MV3> skin_pts;
    skin_pts.reserve(nv + 2048u);
    for (size_t i = 0u; i < nv; ++i) {
      skin_pts.push_back({torso->positions[i * 3u], torso->positions[i * 3u + 1u], torso->positions[i * 3u + 2u]});
    }
    for (const auto& p : rest_skel.parts) {
      if (p.name != "Skin_HeadFace" && p.name != "Head") continue;
      const size_t hnv = p.positions.size() / 3u;
      for (size_t i = 0u; i < hnv; ++i) {
        const float py = p.positions[i * 3u + 1u];
        if (py <= neck_top.y + 0.04f * hs) {
          skin_pts.push_back({p.positions[i * 3u], py, p.positions[i * 3u + 2u]});
        }
      }
      break;
    }

    auto clamp_capsule_inside_skin = [&](const MV3& a, const MV3& b, float& r, float min_r, float inset_m) -> bool {
      const MV3 ab = b - a;
      const float ab2 = mlen2(ab);
      const float pad_bb = r + 0.02f;
      const float xlo = std::min(a.x, b.x) - pad_bb, xhi = std::max(a.x, b.x) + pad_bb;
      const float ylo = std::min(a.y, b.y) - pad_bb, yhi = std::max(a.y, b.y) + pad_bb;
      const float zlo = std::min(a.z, b.z) - pad_bb, zhi = std::max(a.z, b.z) + pad_bb;
      float min_d2 = 1e9f;
      for (const MV3& sp : skin_pts) {
        if (sp.x < xlo || sp.x > xhi || sp.y < ylo || sp.y > yhi || sp.z < zlo || sp.z > zhi) continue;
        const float t = (ab2 > 1e-8f) ? std::clamp(mdot(sp - a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
        const MV3 cl = a + ab * t;
        min_d2 = std::min(min_d2, mlen2(sp - cl));
      }
      if (min_d2 < 1e8f) {
        const float max_safe_r = std::sqrt(min_d2) - inset_m;
        if (max_safe_r < min_r) return false;
        r = std::min(r, max_safe_r);
      }
      return r >= min_r;
    };

    size_t added = 0u;
    // 1. Neck interior core capsule (Cervical -> Cranium, strictly 5 mm inset inside neck skin).
    {
      float x0, x1, zb, zf;
      if (measure_band(neck_bot.y, neck_top.y, 0.095f * hs, x0, x1, zb, zf) >= 8u && (zf - zb) > 0.045f * hs) {
        const float zc = 0.5f * (zb + zf);
        const MV3 a{0.5f * (x0 + x1), neck_bot.y, zc};
        const MV3 b{0.5f * (x0 + x1), neck_top.y, zc};
        float r = std::clamp(0.5f * std::min(zf - zb, x1 - x0) - 0.005f, 0.028f * hs, 0.068f * hs);
        if (clamp_capsule_inside_skin(a, b, r, 0.024f * hs, 0.005f)) {
          out_caps.push_back({ma3(a), ma3(b), r, 0.34f, 3u, 4u});
          ++added;
        }
      }
    }

    // 2. Five overlapping horizontal cervico-thoracic / trapezius / scapular / upper-mid back interior capsules.
    struct BandSpec { float dy_lo, dy_hi; uint8_t jid; };
    const BandSpec bands[5] = {
        {-0.032f,  0.018f, 3u},  // Cervico-thoracic base / upper trapezius slope
        {-0.088f, -0.020f, 2u},  // Upper trapezius & suprascapular ridge
        {-0.155f, -0.072f, 2u},  // Upper scapular / dorsal thorax
        {-0.235f, -0.140f, 2u},  // Mid-scapular / thoracic spine
        {-0.330f, -0.220f, 2u},  // Lower thoracic / infrascapular back
    };
    for (const auto& b : bands) {
      const float y0 = neck_bot.y + b.dy_lo * hs;
      const float y1 = neck_bot.y + b.dy_hi * hs;
      float x0, x1, zb, zf;
      if (measure_band(y0, y1, 0.24f * hs, x0, x1, zb, zf) < 12u) continue;
      if ((zf - zb) < 0.060f * hs) continue;  // Skip open single-sheet surfaces without front/back thickness.
      float cx0, cx1, czb, czf;
      if (measure_band(y0, y1, 0.11f * hs, cx0, cx1, czb, czf) >= 8u && (czf - czb) > 0.055f * hs) {
        zb = czb;
        zf = czf;
      }
      const float ea = std::max(0.030f * hs, 0.5f * (x1 - x0) - 0.008f);
      const float eb = std::max(0.030f * hs, 0.5f * (zf - zb) - 0.006f);
      float r = std::clamp(eb * 0.92f, 0.030f * hs, 0.135f * hs);
      float hx = 0.0f;
      if (ea > eb && r < eb) {
        const float hx_ell = std::sqrt(std::max(0.0f, (ea * ea - eb * eb) * (1.0f - (r * r) / (eb * eb))));
        hx = std::clamp(std::min(ea - r, hx_ell), 0.0f, 0.125f * hs);
      }
      const float xc = 0.5f * (x0 + x1);
      const float yc = 0.5f * (y0 + y1);
      const float zc = 0.5f * (zb + zf);
      const MV3 pa{xc - hx, yc, zc};
      const MV3 pb{xc + hx, yc, zc};
      if (clamp_capsule_inside_skin(pa, pb, r, 0.026f * hs, 0.005f)) {
        out_caps.push_back({ma3(pa), ma3(pb), r, 0.40f, b.jid, b.jid});
        ++added;
      }
    }

    // 3. Bilateral trapezius-to-shoulder interior capsules (inset 6 mm inside skin, spanning neck base to acromion).
    const MV3 sh_l = mv3(rig.joints[static_cast<size_t>(anatomy::RigJointId::UpperArmL)].pivot);
    const MV3 sh_r = mv3(rig.joints[static_cast<size_t>(anatomy::RigJointId::UpperArmR)].pivot);
    if (mlen(sh_l - sh_r) > 0.14f) {
      for (int side = 0; side < 2; ++side) {
        const float sgn = (side == 0) ? 1.0f : -1.0f;
        const MV3 sh = (side == 0) ? sh_l : sh_r;
        const uint8_t j_sh = (side == 0) ? 6u : 7u;
        const uint8_t j_arm = (side == 0) ? 8u : 9u;
        float zb = 1e9f, zf = -1e9f, y_top = -1e9f;
        size_t cnt = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          const float px = torso->positions[i * 3u];
          const float py = torso->positions[i * 3u + 1u];
          const float pz = torso->positions[i * 3u + 2u];
          if (px * sgn < 0.055f * hs || px * sgn > 0.21f * hs) continue;
          if (py < sh.y - 0.05f * hs || py > neck_bot.y + 0.03f * hs) continue;
          zb = std::min(zb, pz); zf = std::max(zf, pz); y_top = std::max(y_top, py);
          ++cnt;
        }
        if (cnt >= 10u && (zf - zb) > 0.055f * hs) {
          float r = std::clamp(0.5f * (zf - zb) - 0.008f, 0.028f * hs, 0.068f * hs);
          const float zc = 0.5f * (zb + zf);
          const MV3 p_med{sgn * 0.055f * hs, std::min(y_top - r - 0.006f, neck_bot.y - 0.018f * hs), zc};
          const MV3 p_lat{sh.x, sh.y, zc};
          if (clamp_capsule_inside_skin(p_med, p_lat, r, 0.024f * hs, 0.005f)) {
            out_caps.push_back({ma3(p_med), ma3(p_lat), r, 0.40f, j_sh, j_arm});
            ++added;
          }
          // 4. Anterior clavicle core capsule prevents forward bends/turns pushing locks inside collarbone hollows.
          float r_cl = std::clamp(r * 0.68f, 0.020f * hs, 0.044f * hs);
          const float z_cl = zc + 0.34f * (zf - zc);
          const MV3 cl_m{sgn * 0.044f * hs, neck_bot.y - 0.026f * hs, z_cl};
          const MV3 cl_l{sh.x * 0.86f, sh.y + 0.008f * hs, zc + 0.22f * (zf - zc)};
          if (clamp_capsule_inside_skin(cl_m, cl_l, r_cl, 0.018f * hs, 0.005f)) {
            out_caps.push_back({ma3(cl_m), ma3(cl_l), r_cl, 0.34f, j_sh, j_arm});
            ++added;
          }
        }
      }
    }
    return added > 0u;
  }

  [[nodiscard]] bool has_any_triangles() const noexcept { return !tri_refs_.empty(); }
  [[nodiscard]] bool has_head_mesh() const noexcept { return has_head_mesh_; }
  [[nodiscard]] bool has_torso_or_cloth() const noexcept { return has_torso_or_cloth_mesh_; }
  [[nodiscard]] size_t triangle_count() const noexcept { return tri_refs_.size(); }
  [[nodiscard]] size_t active_vertex_count() const noexcept { return active_verts_.size(); }

 private:
  struct ActiveVertRef {
    uint16_t part_idx = 0u;
    uint32_t v_idx = 0u;
  };
  struct TriRef {
    uint32_t ca = 0u;
    uint32_t cb = 0u;
    uint32_t cc = 0u;
    BodySurfaceRole role = BodySurfaceRole::Torso;
  };
  struct TriSphere {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f, rad = 0.0f;
    uint8_t role = 1u;
  };
  struct TriGeom {
    hair_mesh_detail::MV3 a{}, b{}, c{};
    hair_mesh_detail::MV3 na{}, nb{}, nc{}, fn{};
    hair_mesh_detail::MV3 bmin{}, bmax{};
    BodySurfaceRole role = BodySurfaceRole::Torso;
    bool valid = false;
  };
  struct TriCellBox {
    uint16_t ix0 = 1u, ix1 = 0u;
    uint16_t iy0 = 1u, iy1 = 0u;
    uint16_t iz0 = 1u, iz1 = 0u;
  };

  std::vector<uint16_t> active_part_indices_;
  std::vector<ActiveVertRef> active_verts_;
  std::vector<TriRef> tri_refs_;
  std::vector<TriGeom> tris_;
  std::vector<TriSphere> tri_spheres_;
  std::vector<TriCellBox> tri_boxes_;
  std::vector<uint32_t> cell_counts_;
  std::vector<uint32_t> cell_offsets_;
  std::vector<uint32_t> write_ptr_;
  std::vector<uint32_t> cell_tris_;
  std::vector<uint8_t> cell_roles_;
  std::vector<std::array<float, 3>> computed_nrm_;

  hair_mesh_detail::MV3 bmin_{}, bmax_{};
  hair_mesh_detail::MV3 body_bmin_{}, body_bmax_{};
  hair_mesh_detail::MV3 head_bmin_{}, head_bmax_{};
  float cell_size_ = 0.012f;
  float inv_cell_ = 1.0f / 0.012f;
  int nx_ = 0, ny_ = 0, nz_ = 0;
  bool has_head_mesh_ = false;
  bool has_torso_or_cloth_mesh_ = false;
  bool has_body_bounds_ = false;
  bool has_head_bounds_ = false;
};

/// Local-space anterior facial keep-out ellipsoid for smooth lateral cheek parting.
struct HairFaceKeepOutLocal {
  std::array<float, 3> ctr{0.0f, -0.020f, 0.050f};
  std::array<float, 3> rad{0.068f, 0.078f, 0.066f};
  float z_min = 0.012f;
};

/// Samples the rotated 72x48 spherical head heightfield along world direction `dir_unit`.
inline float query_head_radius_rotated(
    const HairHeadSphereShell& hs, const std::array<float, 3>& dir_unit) noexcept {
  using namespace hair_mesh_detail;
  constexpr float kPiL = 3.14159265358979323846f;
  if (!hs.r_grid || hs.n_phi <= 2 || hs.n_theta <= 2) return hs.min_radius_m;
  const MV3 dl = mrot3_tmul(hs.head_rot, mv3(dir_unit));
  const float ph = std::atan2(dl.x, dl.z);
  const float th = std::acos(std::clamp(dl.y, -1.0f, 1.0f));
  const float fp = (ph + kPiL) / (2.0f * kPiL) * static_cast<float>(hs.n_phi) - 0.5f;
  const float ft = th / kPiL * static_cast<float>(hs.n_theta) - 0.5f;
  const int ip0 = (static_cast<int>(std::floor(fp)) % hs.n_phi + hs.n_phi) % hs.n_phi;
  const int ip1 = (ip0 + 1) % hs.n_phi;
  const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, hs.n_theta - 1);
  const int it1 = std::clamp(it0 + 1, 0, hs.n_theta - 1);
  const float u = fp - std::floor(fp);
  const float v = std::clamp(ft - std::floor(ft), 0.0f, 1.0f);
  const float r0 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip0)] * (1.0f - u) +
                   hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip1)] * u;
  const float r1 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip0)] * (1.0f - u) +
                   hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip1)] * u;
  return r0 + (r1 - r0) * v;
}

inline void apply_curved_coulomb_friction(
    hair_mesh_detail::MV3& p, const hair_mesh_detail::MV3& prev_p, const hair_mesh_detail::MV3& anchor,
    const hair_mesh_detail::MV3& n_u, float r_lim, float pen, float mu) noexcept {
  using namespace hair_mesh_detail;
  if (mu <= 1e-4f || pen <= 1e-7f) return;
  const MV3 dp = p - prev_p;
  const MV3 dp_t = dp - n_u * mdot(dp, n_u);
  const float tl = mlen(dp_t);
  if (tl <= 1e-7f) return;
  const float slip = std::min(0.86f, (mu * pen) / std::sqrt(tl * tl + 1.2e-7f));
  p = p - dp_t * slip;
  const MV3 d2 = p - anchor;
  const float dist2 = mlen(d2);
  if (dist2 < r_lim) p = anchor + ((dist2 > 1e-6f) ? (d2 * (1.0f / dist2)) : n_u) * r_lim;
}

/// Smoothly parts locks laterally around eyes/nose/mouth/cheeks so hair never blinds the face.
inline bool project_point_outside_face(
    std::array<float, 3>& p_arr, std::array<float, 3>* vel_arr, const HairHeadSphereShell& hs,
    const HairFaceKeepOutLocal& fk, float side_sign, bool rest_near_face) noexcept {
  using namespace hair_mesh_detail;
  const MV3 hc = mv3(hs.center), ctr = mv3(fk.ctr), rad = mv3(fk.rad);
  const MV3 dl = mrot3_tmul(hs.head_rot, mv3(p_arr) - hc);
  if (dl.z <= fk.z_min) return false;
  const float sc = rest_near_face ? 0.78f : 1.0f;
  const float rx = std::max(0.015f, rad.x * sc);
  const float ry = std::max(0.015f, rad.y * sc);
  const float rz = std::max(0.015f, rad.z * sc);
  const float qx = (dl.x - ctr.x) / rx, qy = (dl.y - ctr.y) / ry, qz = (dl.z - ctr.z) / rz;
  if (qx * qx + qy * qy + qz * qz >= 1.0f) return false;

  const float sgn = (side_sign >= 0.0f) ? 1.0f : -1.0f;
  const float qz_t = std::min(qz, 0.88f) * 0.90f;
  float qy_t = qy;
  const float yz2 = qy_t * qy_t + qz_t * qz_t;
  float qx_t = 0.0f;
  if (yz2 < 0.94f) {
    qx_t = sgn * std::sqrt(std::max(0.06f, 1.02f - yz2));
  } else {
    qy_t *= std::sqrt(0.92f / std::max(1e-5f, yz2));
    qx_t = sgn * std::sqrt(0.10f);
  }
  const MV3 dl_out{ctr.x + qx_t * rx, ctr.y + qy_t * ry, ctr.z + qz_t * rz};
  p_arr = ma3(hc + mrot3_mul(hs.head_rot, dl_out));
  if (vel_arr) {
    const MV3 nw = mnorm(mrot3_mul(hs.head_rot, dl_out - dl), {sgn, 0.0f, 0.0f});
    MV3 v = mv3(*vel_arr);
    const float vn = mdot(v, nw);
    if (vn < 0.0f) v = v - nw * vn;
    *vel_arr = ma3(v * 0.88f);
  }
  return true;
}

/// Hybrid Tier-1 (facial keep-out + rotated head shell + interior capsules) + Tier-2 live triangle collision.
inline bool resolve_hybrid_hair_collisions(
    std::array<float, 3>& p_arr, const std::array<float, 3>* prev_p_arr, std::array<float, 3>* vel_arr,
    const HairCollisionRig& rig, const HairBodyMeshCollider* mesh, const HairFaceKeepOutLocal& fk,
    float clearance_m, float head_clr, float body_clr, float cloth_clr, float fric_scale, float side_sign,
    bool rest_near_face, int passes, std::array<float, 3>* out_q = nullptr, std::array<float, 3>* out_n = nullptr,
    float* out_contact_drag = nullptr, bool head_pen_only = false, bool* out_near_mesh = nullptr) noexcept {
  using namespace hair_mesh_detail;
  bool pushed = false;
  MV3 p = mv3(p_arr);
  const MV3 hc = mv3(rig.head.center);
  const bool mesh_head = (mesh && mesh->has_head_mesh());
  const bool mesh_body = (mesh && mesh->has_torso_or_cloth());
  const float head_shell_clr = mesh_head ? 0.0004f : clearance_m;
  const float cap_clr = mesh_body ? 0.0f : clearance_m;

  // Tier-0 Continuous Swept CCD: catch fast-moving nodes entering outer skin/clothing before deep tunneling.
  if (mesh && mesh->has_any_triangles() && prev_p_arr) {
    std::array<float, 3> sq{}, sn{};
    if (mesh->resolve_swept_motion(p_arr, *prev_p_arr, vel_arr, head_clr, body_clr, cloth_clr, fric_scale,
                                   &sq, &sn, out_contact_drag)) {
      p = mv3(p_arr);
      if (out_q) *out_q = sq;
      if (out_n) *out_n = sn;
      if (out_near_mesh) *out_near_mesh = true;
      pushed = true;
    }
  }

  for (int pass = 0; pass < passes; ++pass) {
    std::array<float, 3> pa = ma3(p);
    if (project_point_outside_face(pa, vel_arr, rig.head, fk, side_sign, rest_near_face)) {
      p = mv3(pa);
      if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, 0.30f);
      if (out_q) *out_q = pa;
      if (out_n) *out_n = ma3(mnorm(p - hc, {side_sign, 0.0f, 0.0f}));
      pushed = true;
    }
    if (p.y > hc.y - 0.135f) {
      const MV3 d = p - hc;
      const float r = mlen(d);
      if (r > 1e-5f) {
        const MV3 dir = d * (1.0f / r);
        const float r_lim = query_head_radius_rotated(rig.head, ma3(dir)) + head_shell_clr;
        if (r < r_lim) {
          const float pen = r_lim - r;
          p = hc + dir * r_lim;
          if (prev_p_arr && vel_arr) {
            apply_curved_coulomb_friction(p, mv3(*prev_p_arr), hc, dir, r_lim, pen, std::clamp(0.26f * fric_scale, 0.0f, 0.75f));
            MV3 v = mv3(*vel_arr);
            const float vn = mdot(v, dir);
            if (vn < 0.0f) *vel_arr = ma3(v - dir * vn);
          }
          if (out_q) *out_q = ma3(p);
          if (out_n) *out_n = ma3(dir);
          if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, 0.34f);
          pushed = true;
        }
      }
    }
    for (const auto& cap : rig.capsules) {
      const MV3 a = mv3(cap.a), b = mv3(cap.b), ab = b - a;
      const float ab2 = mdot(ab, ab);
      const float t = (ab2 > 1e-8f) ? std::clamp(mdot(p - a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
      const MV3 cl = a + ab * t, d = p - cl;
      const float dist = mlen(d), r_lim = cap.radius_m + cap_clr;
      if (dist < r_lim) {
        const float pen = r_lim - dist;
        const MV3 n = (dist > 1e-6f) ? (d * (1.0f / dist)) : MV3{0.0f, 1.0f, 0.0f};
        p = cl + n * r_lim;
        const float mu = std::clamp(cap.friction_01 * fric_scale, 0.0f, 0.88f);
        if (prev_p_arr && vel_arr) {
          apply_curved_coulomb_friction(p, mv3(*prev_p_arr), cl, n, r_lim, pen, mu * 0.85f);
          MV3 v = mv3(*vel_arr);
          const float vn = mdot(v, n);
          if (vn < 0.0f) *vel_arr = ma3(v - n * vn);
        }
        if (out_q) *out_q = ma3(p);
        if (out_n) *out_n = ma3(n);
        if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, std::clamp(cap.friction_01, 0.35f, 0.48f));
        pushed = true;
      }
    }
  }
  p_arr = ma3(p);
  if (mesh && mesh->has_any_triangles()) {
    std::array<float, 3> mq{}, mn{};
    if (mesh->resolve_point(p_arr, prev_p_arr, vel_arr, head_clr, body_clr, cloth_clr, fric_scale,
                            std::max(1, passes), &mq, &mn, out_contact_drag, head_pen_only, out_near_mesh)) {
      if (out_q) *out_q = mq;
      if (out_n) *out_n = mn;
      pushed = true;
    }
  }
  return pushed;
}

/// Coupled exact inextensibility + tangent-plane collider slide + mid-segment chord clearance.
inline void enforce_inextensible_hair_slide(
    const std::array<float, 3>& p_prev_arr, std::array<float, 3>& p_cur_arr, float L0,
    const HairCollisionRig& rig, const HairBodyMeshCollider* mesh, const HairFaceKeepOutLocal& fk,
    float clearance_m, float head_clr, float body_clr, float cloth_clr, float side_sign,
    bool rest_near_face, const std::array<float, 3>& rest_fb_arr, bool* io_prev_near = nullptr) noexcept {
  using namespace hair_mesh_detail;
  const bool has_mesh = (mesh && mesh->has_any_triangles());
  const bool prev_near = io_prev_near ? *io_prev_near : true;
  bool cur_near = false;
  bool hit_any = false;
  std::array<float, 3> last_n{0.0f, 1.0f, 0.0f};
  for (int micro = 0; micro < 3; ++micro) {
    if (micro == 0) {
      const MV3 p0 = mv3(p_prev_arr), diff = mv3(p_cur_arr) - p0;
      const float d = mlen(diff);
      p_cur_arr = ma3((d > 1e-7f) ? (p0 + diff * (L0 / d)) : (p0 + mv3(rest_fb_arr)));
    } else {
      p_cur_arr = HairBodyMeshCollider::slide_on_tangent_plane_inextensible(
          p_prev_arr, p_cur_arr, L0, last_n, rest_fb_arr);
    }
    std::array<float, 3> cq{}, cn{};
    const bool p_hit = resolve_hybrid_hair_collisions(
        p_cur_arr, nullptr, nullptr, rig, mesh, fk, clearance_m, head_clr, body_clr, cloth_clr,
        1.0f, side_sign, rest_near_face, 1, &cq, &cn, nullptr, false, &cur_near);
    bool m_hit = false;
    if (has_mesh && (p_hit || cur_near || prev_near || L0 > 0.022f)) {
      std::array<float, 3> mq{}, mn{};
      if (mesh->resolve_segment_chord(p_prev_arr, p_cur_arr, head_clr, body_clr, cloth_clr, &mq, &mn, false)) {
        cn = mn;
        m_hit = true;
        cur_near = true;
      }
    }
    if (!p_hit && !m_hit) {
      if (io_prev_near) *io_prev_near = cur_near;
      return;
    }
    hit_any = true;
    last_n = ma3(mnorm(mv3(cn), mv3(last_n)));
  }
  if (hit_any) {
    p_cur_arr = HairBodyMeshCollider::slide_on_tangent_plane_inextensible(
        p_prev_arr, p_cur_arr, L0, last_n, rest_fb_arr);
    (void)resolve_hybrid_hair_collisions(
        p_cur_arr, nullptr, nullptr, rig, mesh, fk, clearance_m, head_clr, body_clr, cloth_clr,
        1.0f, side_sign, rest_near_face, 2);
    if (has_mesh) {
      std::array<float, 3> mq{}, mn{};
      if (mesh->resolve_segment_chord(p_prev_arr, p_cur_arr, head_clr, body_clr, cloth_clr, &mq, &mn, true)) {
        const MV3 p0 = mv3(p_prev_arr), df = mv3(p_cur_arr) - p0;
        const float ld = mlen(df);
        if (ld > 1e-6f && std::fabs(ld - L0) > 0.003f * L0) {
          p_cur_arr = HairBodyMeshCollider::slide_on_tangent_plane_inextensible(
              p_prev_arr, p_cur_arr, L0, mn, rest_fb_arr);
        }
      }
    }
  }
  if (io_prev_near) *io_prev_near = true;
}

}  // namespace bs::physics
