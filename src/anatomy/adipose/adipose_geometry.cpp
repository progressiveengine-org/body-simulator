// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Part bounding-box indexing, vertex snapping, minimum inter-part distance, anterior-surface
 * queries, area-weighted mesh normals and sculpted anatomical crevice ambient occlusion.
 *
 * `PartBBox` itself is declared in `adipose_common.h` and shared with the structural pads.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// Part identity, minimum inter-part distance and vertex snapping.
// ---------------------------------------------------------------------------------------------
bool is_adipose_or_fascia_part(const std::string& nm) noexcept {
  return nm.rfind("Adipose_", 0) == 0 || nm.rfind("Fascia_", 0) == 0;
}

bool is_musculoskeletal_substrate(const ProceduralBoneMesh& pt) noexcept {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Vascular_", 0) == 0 ||
      pt.name.rfind("Nerves_", 0) == 0 || pt.name.rfind("Lymph_", 0) == 0 ||
      pt.name.rfind("Body_", 0) == 0 || pt.name.rfind("Adipose_", 0) == 0 ||
      pt.name.rfind("Fascia_", 0) == 0 || pt.name.rfind("DriveSim_", 0) == 0 ||
      pt.name.rfind("Surgery_", 0) == 0) {
    return false;
  }
  return pt.name.rfind("Muscles_", 0) == 0 || pt.name.rfind("Ligaments_", 0) == 0 ||
         pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::ArticularCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}


std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(skel.parts.size());
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    PartBBox b{};
    b.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      b.bmin.x = std::min(b.bmin.x, x); b.bmax.x = std::max(b.bmax.x, x);
      b.bmin.y = std::min(b.bmin.y, y); b.bmax.y = std::max(b.bmax.y, y);
      b.bmin.z = std::min(b.bmin.z, z); b.bmax.z = std::max(b.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    b.ctr = {static_cast<float>(sx / static_cast<double>(nv)),
             static_cast<float>(sy / static_cast<double>(nv)),
             static_cast<float>(sz / static_cast<double>(nv))};
    b.ok = true;
    pm.emplace(pt.name, b);
  }
  return pm;
}

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    const V3& target,
    float max_dist_m,
    V3& out_pt,
    V3* out_nrm = nullptr) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const bool has_n = (pt.normals.size() == nv * 3u);
  const size_t stride = std::max<size_t>(1u, nv / 5500u);
  float best2 = max_dist_m * max_dist_m;
  size_t best_i = 0u;
  bool hit = false;
  for (size_t i = 0; i < nv; i += stride) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const float d2 = dot3(v - target, v - target);
    if (d2 < best2) {
      best2 = d2;
      out_pt = v;
      best_i = i;
      hit = true;
    }
  }
  if (hit && out_nrm) {
    *out_nrm = has_n
                   ? norm3({pt.normals[best_i * 3u], pt.normals[best_i * 3u + 1u], pt.normals[best_i * 3u + 2u]})
                   : norm3(out_pt - target);
  }
  return hit;
}

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2200u);
  const size_t sb = std::max<size_t>(1u, nb / 2200u);
  float best2 = 1e9f;
  for (size_t i = 0; i < na; i += sa) {
    const float ax = a.positions[i * 3u], ay = a.positions[i * 3u + 1u], az = a.positions[i * 3u + 2u];
    for (size_t j = 0; j < nb; j += sb) {
      const float dx = ax - b.positions[j * 3u];
      const float dy = ay - b.positions[j * 3u + 1u];
      const float dz = az - b.positions[j * 3u + 2u];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return std::sqrt(best2) * 1000.0f;
}

// ---------------------------------------------------------------------------------------------
// Anterior-surface sampling, area-weighted normals and sculpted crevice ambient occlusion.
// ---------------------------------------------------------------------------------------------
float sample_pts_anterior_z(
    const std::vector<V3>& pts,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z,
    bool conservative_min = false) {
  if (pts.empty()) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  double wsum = 0.0;
  double zsum = 0.0;
  float min_z = 1e9f;
  int hits = 0;
  for (const auto& p : pts) {
    if (p.z < fallback_z - 0.075f) continue;
    const float dx = p.x - x_q;
    const float dy = p.y - y_q;
    const float d2 = dx * dx + dy * dy;
    if (d2 <= r2) {
      if (p.z < min_z) min_z = p.z;
      ++hits;
      const double w = 1.0 / (static_cast<double>(d2) + 1.2e-5);
      wsum += w;
      zsum += w * static_cast<double>(p.z);
    }
  }
  if (hits == 0) return fallback_z;
  const float avg_z = static_cast<float>(zsum / wsum);
  return conservative_min ? std::min(avg_z, min_z + 0.0015f) : avg_z;
}

float sample_mesh_anterior_z(
    const ProceduralBoneMesh& m,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z) {
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  double wsum = 0.0;
  double zsum = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u];
    const float y = m.positions[i * 3u + 1u];
    const float z = m.positions[i * 3u + 2u];
    if (z < fallback_z - 0.075f) continue;
    const float d2 = (x - x_q) * (x - x_q) + (y - y_q) * (y - y_q);
    if (d2 <= r2) {
      const double w = 1.0 / (d2 + 1.2e-5);
      wsum += w;
      zsum += w * static_cast<double>(z);
    }
  }
  return (wsum > 1e-6) ? static_cast<float>(zsum / wsum) : fallback_z;
}

std::vector<V3> compute_mesh_normals(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) {
  std::vector<V3> nrm(pts.size(), {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < idx.size(); t += 3u) {
    const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
    const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + fn;
    nrm[b] = nrm[b] + fn;
    nrm[c] = nrm[c] + fn;
  }
  for (auto& n : nrm) n = norm3(n);
  return nrm;
}

/// Computes sculpted curvature-based anatomical crevice ambient occlusion directly on a manifold!
/// Convex muscle bellies & fat domes glow cleanly (0.94..1.00); intermuscular clefts, deltopectoral
/// groove, umbilicus, inguinal V-fold, gluteal cleft & infragluteal fold shade richly (0.34..0.62)!
std::vector<uint8_t> bake_manifold_crevice_ao(
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& crease_tether,
    float crease_gain,
    float curv_gain) {
  const size_t nv = pts.size();
  std::vector<float> raw(nv, 0.92f);
  for (size_t i = 0; i < nv; ++i) {
    float concav = 0.0f;
    if (!adj[i].empty()) {
      V3 avg{0.0f, 0.0f, 0.0f};
      for (uint32_t nb : adj[i]) avg = avg + pts[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      // Positive dot(avg - p, n) means vertex sits INSIDE a concave anatomical valley/furrow!
      const float lap_n = dot3(avg - pts[i], nrms[i]);
      concav = std::clamp(lap_n * curv_gain, -0.14f, 0.52f);
    }
    const float cr = (i < crease_tether.size()) ? (static_cast<float>(crease_tether[i]) / 255.0f) : 0.0f;
    const float hemi = 0.88f + 0.12f * clamp01(0.5f + 0.5f * nrms[i].y);
    raw[i] = std::clamp((0.97f - concav - cr * crease_gain) * hemi, 0.30f, 1.00f);
  }
  // 2 smooth Laplacian passes on AO for velvety airbrushed anatomical shading
  for (int p = 0; p < 2; ++p) {
    std::vector<float> nxt = raw;
    for (size_t i = 0; i < nv; ++i) {
      if (adj[i].empty()) continue;
      float s = raw[i] * 2.0f;
      for (uint32_t nb : adj[i]) s += raw[nb];
      nxt[i] = s / static_cast<float>(adj[i].size() + 2u);
    }
    raw.swap(nxt);
  }
  std::vector<uint8_t> out(nv, 232u);
  for (size_t i = 0; i < nv; ++i) {
    out[i] = static_cast<uint8_t>(std::clamp(std::lround(raw[i] * 255.0f), 72L, 255L));
  }
  return out;
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
