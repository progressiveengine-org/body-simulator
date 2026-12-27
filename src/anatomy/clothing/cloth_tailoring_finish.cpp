// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C3: Physical Tailored Garment Finishing Implementation.
 */
#include "anatomy/clothing/cloth_tailoring_finish.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bs::anatomy {

namespace {

bool is_textile_material(uint8_t m_raw) noexcept {
  const auto m = static_cast<BoneMaterialKind>(m_raw);
  return m == BoneMaterialKind::ClothLayer0Cotton ||
         m == BoneMaterialKind::ClothLayer0Heavy ||
         m == BoneMaterialKind::ClothLayer1Shirt ||
         m == BoneMaterialKind::ClothLayer1Knit ||
         m == BoneMaterialKind::ClothLayer2Trousers ||
         m == BoneMaterialKind::ClothLayer3Accent;
}

float hem_thickness_for_mat(uint8_t m_raw) noexcept {
  const auto m = static_cast<BoneMaterialKind>(m_raw);
  switch (m) {
    case BoneMaterialKind::ClothLayer0Heavy:    return 0.0028f;  // Heavy wool coat / parka / leather jacket
    case BoneMaterialKind::ClothLayer1Knit:     return 0.0026f;  // Chunky ribbed knit cardigan / sweater
    case BoneMaterialKind::ClothLayer2Trousers: return 0.0022f;  // Raw denim / canvas cargo hem
    case BoneMaterialKind::ClothLayer0Cotton:   return 0.0019f;  // Field jacket / hoodie
    case BoneMaterialKind::ClothLayer3Accent:   return 0.0021f;  // Apron / tactical vest / sash
    case BoneMaterialKind::ClothLayer1Shirt:
    default:                                    return 0.0015f;  // Cotton tee / scrub / tank / blouse
  }
}

void recompute_part_normals(ProceduralBoneMesh& part) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 3u || part.indices.size() < 3u) return;
  part.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t ia = part.indices[t];
    const uint32_t ib = part.indices[t + 1u];
    const uint32_t ic = part.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const float ax = part.positions[ia * 3u], ay = part.positions[ia * 3u + 1u], az = part.positions[ia * 3u + 2u];
    const float e1x = part.positions[ib * 3u] - ax, e1y = part.positions[ib * 3u + 1u] - ay, e1z = part.positions[ib * 3u + 2u] - az;
    const float e2x = part.positions[ic * 3u] - ax, e2y = part.positions[ic * 3u + 1u] - ay, e2z = part.positions[ic * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += nx;
      part.normals[idx * 3u + 1u] += ny;
      part.normals[idx * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-8f) {
      part.normals[i * 3u] = nx / l;
      part.normals[i * 3u + 1u] = ny / l;
      part.normals[i * 3u + 2u] = nz / l;
    } else {
      part.normals[i * 3u] = 0.0f;
      part.normals[i * 3u + 1u] = 1.0f;
      part.normals[i * 3u + 2u] = 0.0f;
    }
  }
}

}  // namespace

ClothTailoringFinishReport apply_cloth_tailoring_finish(
    ProceduralSkeleton& skel,
    const ClothTailoringFinishOptions& opt) {
  ClothTailoringFinishReport rep{};
  if (opt.outfit == CharacterOutfitPreset::None) return rep;

  for (auto& part : skel.parts) {
    if (part.name != "Clothing_BaseLayer" &&
        part.name != "Clothing_OuterLayer" &&
        part.name != "Clothing_LowerLayer") {
      continue;
    }

    const size_t nv0 = part.positions.size() / 3u;
    const size_t nt0 = part.indices.size() / 3u;
    if (nv0 < 12u || nt0 < 4u) continue;
    if (part.normals.size() != nv0 * 3u) recompute_part_normals(part);

    const bool has_ao = (part.vertex_ao.size() == nv0);
    const bool has_vm = (part.vertex_material.size() == nv0);
    const bool has_uv = (part.vertex_uv.size() == nv0 * 2u);
    const bool has_fb = (part.vertex_fiber_oct.size() == nv0 * 2u);
    const bool has_ja = (part.vertex_joint_id.size() == nv0);
    const bool has_jb = (part.vertex_joint_id_b.size() == nv0);
    const bool has_jw = (part.vertex_joint_w_a.size() == nv0);
    const uint8_t def_m = static_cast<uint8_t>(part.material);

    bool modified = false;

    // 1. Sculpt 3D raised flat-felled tailoring seams + subtle sinusoidal stitch puckering!
    if (opt.sculpt_tailoring_seams) {
      const bool is_lower = (part.name == "Clothing_LowerLayer");
      for (size_t i = 0u; i < nv0; ++i) {
        const uint8_t vm = has_vm ? part.vertex_material[i] : def_m;
        if (!is_textile_material(vm)) continue;
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float nx = part.normals[i * 3u];
        const float ny = part.normals[i * 3u + 1u];
        const float nz = part.normals[i * 3u + 2u];

        // Lateral torso side-seam & trouser outseam (`|nz| < 0.14`, `|nx| > 0.85`)
        float seam_w = 0.0f;
        if (std::fabs(nz) < 0.15f && std::fabs(nx) > 0.78f && std::fabs(px) > 0.055f) {
          seam_w = std::max(seam_w, 1.0f - std::fabs(nz) / 0.15f);
        }
        // Top shoulder seam on upper torso garments (`ny > 0.72` near `|nz| < 0.20`)
        if (!is_lower && ny > 0.72f && std::fabs(nz) < 0.22f && std::fabs(px) > 0.06f && std::fabs(px) < 0.21f) {
          seam_w = std::max(seam_w, (1.0f - std::fabs(nz) / 0.22f) * 0.90f);
        }
        // Anterior center-front placket stitch line (`|px| < 0.018` on front `nz > 0.65`)
        if (!is_lower && nz > 0.65f && std::fabs(px) < 0.018f) {
          seam_w = std::max(seam_w, (1.0f - std::fabs(px) / 0.018f) * 0.75f);
        }

        if (seam_w > 0.08f) {
          // Flat-felled double-turn ridge (+0.85 mm) with subtle 15 mm wavelength sewing-thread pucker!
          const float pucker = 0.5f + 0.5f * std::sin(py * 420.0f + px * 110.0f);
          const float ridge_m = seam_w * (0.00072f + 0.00032f * pucker);
          part.positions[i * 3u]      += nx * ridge_m;
          part.positions[i * 3u + 1u] += ny * ridge_m;
          part.positions[i * 3u + 2u] += nz * ridge_m;
          if (has_ao) {
            // Micro-groove shadow right along seam flank
            const int cur = static_cast<int>(part.vertex_ao[i]);
            part.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur - static_cast<int>(seam_w * 14.0f), 40, 255));
          }
          ++rep.seam_verts_sculpted;
          modified = true;
        }
      }
    }

    // 2. Watertight Finite Turned-Hem Bevel Extrusion on Open Textile Boundary Edges!
    if (opt.extrude_hem_thickness) {
      struct DirectedEdge {
        uint32_t u = 0u;
        uint32_t v = 0u;
        uint32_t count = 0u;
      };
      std::unordered_map<uint64_t, DirectedEdge> edge_counts;
      edge_counts.reserve(nt0 * 2u);

      auto add_edge = [&](uint32_t a, uint32_t b) {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
        auto it = edge_counts.find(key);
        if (it == edge_counts.end()) {
          edge_counts.emplace(key, DirectedEdge{a, b, 1u});
        } else {
          ++it->second.count;
        }
      };

      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t];
        const uint32_t b = part.indices[t + 1u];
        const uint32_t c = part.indices[t + 2u];
        if (a >= nv0 || b >= nv0 || c >= nv0) continue;
        const uint8_t vm = has_vm ? part.vertex_material[a] : def_m;
        if (!is_textile_material(vm)) continue;
        add_edge(a, b);
        add_edge(b, c);
        add_edge(c, a);
      }

      std::vector<std::pair<uint32_t, uint32_t>> boundary_edges;
      boundary_edges.reserve(edge_counts.size() / 8u);
      for (const auto& kv : edge_counts) {
        if (kv.second.count == 1u) boundary_edges.emplace_back(kv.second.u, kv.second.v);
      }

      if (!boundary_edges.empty()) {
        std::unordered_map<uint32_t, uint32_t> inner_twin;
        inner_twin.reserve(boundary_edges.size());

        auto get_inner = [&](uint32_t v) -> uint32_t {
          auto it = inner_twin.find(v);
          if (it != inner_twin.end()) return it->second;
          const uint32_t nv_new = static_cast<uint32_t>(part.positions.size() / 3u);
          inner_twin.emplace(v, nv_new);

          const uint8_t vm = has_vm ? part.vertex_material[v] : def_m;
          const float thick = hem_thickness_for_mat(vm) * std::clamp(opt.hem_thickness_scale, 0.4f, 2.0f);
          const float nx = part.normals[v * 3u];
          const float ny = part.normals[v * 3u + 1u];
          const float nz = part.normals[v * 3u + 2u];

          // Offset inward along `-normal` to form a crisp turned-back fabric hem bevel!
          part.positions.push_back(part.positions[v * 3u] - nx * thick);
          part.positions.push_back(part.positions[v * 3u + 1u] - ny * thick);
          part.positions.push_back(part.positions[v * 3u + 2u] - nz * thick);
          part.normals.push_back(-nx);
          part.normals.push_back(-ny);
          part.normals.push_back(-nz);

          if (has_ao) {
            const int inner_ao = std::clamp(static_cast<int>(part.vertex_ao[v]) - 36, 32, 220);
            part.vertex_ao.push_back(static_cast<uint8_t>(inner_ao));
          }
          if (has_vm) part.vertex_material.push_back(vm);
          if (has_uv) {
            part.vertex_uv.push_back(part.vertex_uv[v * 2u]);
            part.vertex_uv.push_back(part.vertex_uv[v * 2u + 1u]);
          }
          if (has_fb) {
            part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[v * 2u]);
            part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[v * 2u + 1u]);
          }
          if (has_ja) part.vertex_joint_id.push_back(part.vertex_joint_id[v]);
          if (has_jb) part.vertex_joint_id_b.push_back(part.vertex_joint_id_b[v]);
          if (has_jw) part.vertex_joint_w_a.push_back(part.vertex_joint_w_a[v]);
          return nv_new;
        };

        for (const auto& [u, v] : boundary_edges) {
          const uint32_t ui = get_inner(u);
          const uint32_t vi = get_inner(v);
          // Outward-facing edge rim quad closing the open garment hem
          part.indices.push_back(u);  part.indices.push_back(vi); part.indices.push_back(v);
          part.indices.push_back(u);  part.indices.push_back(ui); part.indices.push_back(vi);
          ++rep.hem_bevel_edges;
          rep.hem_bevel_tris_added += 2u;
        }
        modified = true;
      }
    }

    if (modified) {
      recompute_part_normals(part);
      ++rep.layers_finished;
    }
  }

  return rep;
}

}  // namespace bs::anatomy
