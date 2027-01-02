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
#include "core/parallel_for.h"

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
  const size_t n_parts = skel.parts.size();
  std::vector<PartBBox> boxes(n_parts);
  bs::parallel_for(
      0u, n_parts,
      [&](size_t pi) {
        const auto& pt = skel.parts[pi];
        if (pt.positions.empty()) return;
        PartBBox b{};
        b.part_idx = pi;
        const size_t nv = pt.positions.size() / 3u;
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (size_t i = 0u; i < nv; ++i) {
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
        boxes[pi] = b;
      },
      1u);

  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(n_parts);
  for (size_t pi = 0u; pi < n_parts; ++pi) {
    if (boxes[pi].ok) {
      pm.emplace(skel.parts[pi].name, boxes[pi]);
    }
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
    V3* out_nrm) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const bool has_n = (pt.normals.size() == nv * 3u);
  const size_t stride = std::max<size_t>(1u, nv / 5500u);
  const size_t n_samp = (nv + stride - 1u) / stride;
  float best2 = max_dist_m * max_dist_m;
  size_t best_i = 0u;
  bool hit = false;

  if (n_samp < 2048u || bs::default_num_threads() <= 1u || bs::detail::g_in_parallel_region) {
    for (size_t i = 0u; i < nv; i += stride) {
      const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const float d2 = dot3(v - target, v - target);
      if (d2 < best2) {
        best2 = d2;
        out_pt = v;
        best_i = i;
        hit = true;
      }
    }
  } else {
    constexpr size_t kChunk = 1024u;
    const size_t n_chunks = (n_samp + kChunk - 1u) / kChunk;
    struct ChunkBest {
      float best2 = 0.0f;
      size_t best_i = 0u;
      V3 best_pt{};
      bool hit = false;
    };
    std::vector<ChunkBest> cands(n_chunks);
    const float max_d2 = best2;
    bs::parallel_for(
        0u, n_chunks,
        [&](size_t ci) {
          const size_t s0 = ci * kChunk;
          const size_t s1 = std::min(n_samp, s0 + kChunk);
          ChunkBest cb{};
          cb.best2 = max_d2;
          for (size_t s = s0; s < s1; ++s) {
            const size_t i = s * stride;
            const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
            const float d2 = dot3(v - target, v - target);
            if (d2 < cb.best2) {
              cb.best2 = d2;
              cb.best_pt = v;
              cb.best_i = i;
              cb.hit = true;
            }
          }
          cands[ci] = cb;
        },
        1u);
    for (const auto& cb : cands) {
      if (cb.hit && cb.best2 < best2) {
        best2 = cb.best2;
        out_pt = cb.best_pt;
        best_i = cb.best_i;
        hit = true;
      }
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
  const size_t count_a = (na + sa - 1u) / sa;
  const size_t count_b = (nb + sb - 1u) / sb;

  // Pack strided B vertices into contiguous L2-resident memory for tight unit-stride inner scans.
  std::vector<V3> b_pts(count_b);
  for (size_t jb = 0u; jb < count_b; ++jb) {
    const size_t j = jb * sb;
    b_pts[jb] = {b.positions[j * 3u], b.positions[j * 3u + 1u], b.positions[j * 3u + 2u]};
  }

  constexpr size_t kBlock = 64u;
  const size_t n_blocks = (count_a + kBlock - 1u) / kBlock;
  std::vector<float> block_best2(n_blocks, 1e9f);

  bs::parallel_for(
      0u, n_blocks,
      [&](size_t blk) {
        const size_t ia0 = blk * kBlock;
        const size_t ia1 = std::min(count_a, ia0 + kBlock);
        float loc_best2 = 1e9f;
        for (size_t ia = ia0; ia < ia1; ++ia) {
          const size_t i = ia * sa;
          const float ax = a.positions[i * 3u];
          const float ay = a.positions[i * 3u + 1u];
          const float az = a.positions[i * 3u + 2u];
          for (size_t jb = 0u; jb < count_b; ++jb) {
            const float dx = ax - b_pts[jb].x;
            const float dy = ay - b_pts[jb].y;
            const float dz = az - b_pts[jb].z;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < loc_best2) loc_best2 = d2;
          }
        }
        block_best2[blk] = loc_best2;
      },
      1u);

  float best2 = 1e9f;
  for (float v : block_best2) {
    if (v < best2) best2 = v;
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
    bool conservative_min) {
  const size_t n = pts.size();
  if (n == 0u) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  const float z_floor = fallback_z - 0.075f;
  double wsum = 0.0;
  double zsum = 0.0;
  float min_z = 1e9f;
  int hits = 0;

  if (n < 4096u || bs::default_num_threads() <= 1u || bs::detail::g_in_parallel_region) {
    for (const auto& p : pts) {
      if (p.z < z_floor) continue;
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
  } else {
    struct HitItem {
      float d2 = 0.0f;
      float z = 0.0f;
    };
    constexpr size_t kBlock = 2048u;
    const size_t nb = (n + kBlock - 1u) / kBlock;
    std::vector<std::vector<HitItem>> blk_hits(nb);
    bs::parallel_for(
        0u, nb,
        [&](size_t b) {
          const size_t i0 = b * kBlock;
          const size_t i1 = std::min(n, i0 + kBlock);
          auto& out = blk_hits[b];
          for (size_t i = i0; i < i1; ++i) {
            const auto& p = pts[i];
            if (p.z < z_floor) continue;
            const float dx = p.x - x_q;
            const float dy = p.y - y_q;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= r2) {
              out.push_back({d2, p.z});
            }
          }
        },
        1u);
    for (const auto& bh : blk_hits) {
      for (const auto& h : bh) {
        if (h.z < min_z) min_z = h.z;
        ++hits;
        const double w = 1.0 / (static_cast<double>(h.d2) + 1.2e-5);
        wsum += w;
        zsum += w * static_cast<double>(h.z);
      }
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
  const float z_floor = fallback_z - 0.075f;
  double wsum = 0.0;
  double zsum = 0.0;

  if (nv < 4096u || bs::default_num_threads() <= 1u || bs::detail::g_in_parallel_region) {
    for (size_t i = 0u; i < nv; ++i) {
      const float x = m.positions[i * 3u];
      const float y = m.positions[i * 3u + 1u];
      const float z = m.positions[i * 3u + 2u];
      if (z < z_floor) continue;
      const float d2 = (x - x_q) * (x - x_q) + (y - y_q) * (y - y_q);
      if (d2 <= r2) {
        const double w = 1.0 / (d2 + 1.2e-5);
        wsum += w;
        zsum += w * static_cast<double>(z);
      }
    }
  } else {
    struct HitItem {
      float d2 = 0.0f;
      float z = 0.0f;
    };
    constexpr size_t kBlock = 2048u;
    const size_t nb = (nv + kBlock - 1u) / kBlock;
    std::vector<std::vector<HitItem>> blk_hits(nb);
    bs::parallel_for(
        0u, nb,
        [&](size_t b) {
          const size_t i0 = b * kBlock;
          const size_t i1 = std::min(nv, i0 + kBlock);
          auto& out = blk_hits[b];
          for (size_t i = i0; i < i1; ++i) {
            const float x = m.positions[i * 3u];
            const float y = m.positions[i * 3u + 1u];
            const float z = m.positions[i * 3u + 2u];
            if (z < z_floor) continue;
            const float d2 = (x - x_q) * (x - x_q) + (y - y_q) * (y - y_q);
            if (d2 <= r2) {
              out.push_back({d2, z});
            }
          }
        },
        1u);
    for (const auto& bh : blk_hits) {
      for (const auto& h : bh) {
        const double w = 1.0 / (h.d2 + 1.2e-5);
        wsum += w;
        zsum += w * static_cast<double>(h.z);
      }
    }
  }

  return (wsum > 1e-6) ? static_cast<float>(zsum / wsum) : fallback_z;
}

std::vector<V3> compute_mesh_normals(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) {
  const size_t nv = pts.size();
  const size_t nt = idx.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  if (nt < 65536u || bs::default_num_threads() <= 1u || bs::detail::g_in_parallel_region) {
    for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
      const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      nrm[a] = nrm[a] + fn;
      nrm[b] = nrm[b] + fn;
      nrm[c] = nrm[c] + fn;
    }
    for (auto& n : nrm) n = norm3(n);
    return nrm;
  }

  std::vector<V3> face_n(nt);
  bs::parallel_for_range(
      0u, nt,
      [&](size_t b, size_t e) {
        for (size_t tri = b; tri < e; ++tri) {
          const size_t t = tri * 3u;
          const uint32_t a = idx[t];
          const uint32_t bb = idx[t + 1u];
          const uint32_t c = idx[t + 2u];
          face_n[tri] = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
        }
      },
      2048u);

  // Accumulate face normals in exact ascending triangle order for bit-exact 1T == 8T parity.
  for (size_t tri = 0u; tri < nt; ++tri) {
    const size_t t = tri * 3u;
    const uint32_t a = idx[t];
    const uint32_t bb = idx[t + 1u];
    const uint32_t c = idx[t + 2u];
    const V3& fn = face_n[tri];
    nrm[a] = nrm[a] + fn;
    nrm[bb] = nrm[bb] + fn;
    nrm[c] = nrm[c] + fn;
  }

  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          nrm[i] = norm3(nrm[i]);
        }
      },
      2048u);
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
  std::vector<float> nxt(nv);
  std::vector<uint8_t> out(nv, 232u);

  const bool use_mt = (nv >= 32768u && bs::default_num_threads() > 1u && !bs::detail::g_in_parallel_region);
  auto run_range = [&](auto&& fn) {
    if (use_mt) {
      bs::parallel_for_range(0u, nv, fn, 2048u);
    } else {
      fn(0u, nv);
    }
  };

  run_range([&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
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
  });

  // 2 smooth Laplacian passes on AO (second pass fuses uint8 quantization to avoid an extra barrier).
  run_range([&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (adj[i].empty()) {
        nxt[i] = raw[i];
        continue;
      }
      float s = raw[i] * 2.0f;
      for (uint32_t nb : adj[i]) s += raw[nb];
      nxt[i] = s / static_cast<float>(adj[i].size() + 2u);
    }
  });
  run_range([&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      float v = nxt[i];
      if (!adj[i].empty()) {
        float s = v * 2.0f;
        for (uint32_t nb : adj[i]) s += nxt[nb];
        v = s / static_cast<float>(adj[i].size() + 2u);
      }
      out[i] = static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 72L, 255L));
    }
  });
  return out;
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
