// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C3: Physical Tailored Garment Finishing Implementation.
 *
 * Implements:
 *   - Material-calibrated finite fabric hem thickness (1.0-3.2 mm across knits, wool, denim, cotton)
 *   - Asymmetric 3D raised flat-felled tailoring seams with needle-dimple micro-relief & puckering
 *   - Twin-needle parallel topstitch / overlock relief beads (4-8 mm from open hems & cuffs)
 *   - Rounded 3D folded/turned hem profile with inner rolled lip, crease shadow AO & organic waviness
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
  // Physical single-layer cloth thickness in meters (1.4-3.2 mm).
  const auto m = static_cast<BoneMaterialKind>(m_raw);
  switch (m) {
    case BoneMaterialKind::ClothLayer0Heavy:    return 0.0020f;  // Tailored ripstop shell / wool coat / parka hem
    case BoneMaterialKind::ClothLayer1Knit:     return 0.0024f;  // Chunky ribbed knit cardigan / sweater
    case BoneMaterialKind::ClothLayer2Trousers: return 0.0020f;  // Raw 14 oz denim / canvas cargo hem
    case BoneMaterialKind::ClothLayer3Accent:   return 0.0018f;  // Tactical vest / apron / sash
    case BoneMaterialKind::ClothLayer0Cotton:   return 0.0018f;  // Field jacket / hoodie
    case BoneMaterialKind::ClothLayer1Shirt:
    default:                                    return 0.0013f;  // Cotton tee / scrub / blouse
  }
}

/// Preserves the `ClothLayer1Knit` ribbing vertex-AO sentinel band `[179..193]` (0.705..0.755 * 255)
/// so micro-relief AO adjustments on knit garments never spuriously trigger or break 2x2 rib coloring.
uint8_t adjust_textile_ao(uint8_t cur_raw, int delta, bool is_knit) noexcept {
  if (delta == 0) return cur_raw;
  int v = std::clamp(static_cast<int>(cur_raw) + delta, 92, 248);
  if (is_knit) {
    if (cur_raw >= 179u && cur_raw <= 193u) {
      v = std::clamp(v, 179, 193);
    } else if (v >= 179 && v <= 193) {
      v = (delta < 0) ? 178 : 194;
    }
  }
  return static_cast<uint8_t>(v);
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
    const float e1x = part.positions[ib * 3u] - ax;
    const float e1y = part.positions[ib * 3u + 1u] - ay;
    const float e1z = part.positions[ib * 3u + 2u] - az;
    const float e2x = part.positions[ic * 3u] - ax;
    const float e2y = part.positions[ic * 3u + 1u] - ay;
    const float e2z = part.positions[ic * 3u + 2u] - az;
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
    const float nx = part.normals[i * 3u];
    const float ny = part.normals[i * 3u + 1u];
    const float nz = part.normals[i * 3u + 2u];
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

int64_t hash_cell_3d(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

}  // namespace

ClothTailoringFinishReport apply_cloth_tailoring_finish(
    ProceduralSkeleton& skel,
    const ClothTailoringFinishOptions& opt) {
  ClothTailoringFinishReport rep{};
  // Skip woven shirt seam puckering & duplicate open-hem extrusion on `HannahWhiteSwimsuit` and
  // `HannahWhitePanties` / `HannahWhiteUnderwear` (which construct tailored continuous rounded elastic
  // bindings & flat seams). On cotton-elastane underwear (`HannahWhitePanties` / `HannahWhiteUnderwear`),
  // apply a strictly non-extruding flat-elastic micro-topstitch dash polish when `emit_topstitch_relief`
  // is enabled, keeping `hem_bevel_tris_added == 0` and `seam_verts_sculpted == 0`.
  if (opt.outfit == CharacterOutfitPreset::None ||
      opt.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
      opt.outfit == CharacterOutfitPreset::HannahNavySwimsuit) {
    return rep;
  }
  if (opt.outfit == CharacterOutfitPreset::HannahWhitePanties ||
      opt.outfit == CharacterOutfitPreset::HannahWhiteUnderwear) {
    if (!opt.emit_topstitch_relief) return rep;
    for (auto& part : skel.parts) {
      if (part.name != "Clothing_BaseLayer" && part.name != "Clothing_LowerLayer") continue;
      const size_t nv0 = part.positions.size() / 3u;
      if (nv0 < 24u || part.vertex_ao.size() != nv0 || part.vertex_material.size() != nv0) continue;
      bool layer_touched = false;
      for (size_t i = 0u; i < nv0; ++i) {
        if (part.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) continue;
        // Modulate delicate lockstitch dash variation strictly inside existing flat-elastic coverstitch
        // channels (`ao` in [231..241], i.e. 0.906..0.945), preserving luminous white AO (>= 231) and
        // exact 0.000 mm vertex positions so hem curvature and skin clearance stay untouched.
        const int cur_ao = static_cast<int>(part.vertex_ao[i]);
        if (cur_ao < 231 || cur_ao > 241) continue;
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float pz = part.positions[i * 3u + 2u];
        const float s_dash = std::sin((px * 1.17f + py * 0.91f + pz * 1.07f) * 1800.0f);
        const int delta = (s_dash > 0.35f) ? 1 : ((s_dash < -0.45f) ? -1 : 0);
        if (delta != 0) {
          part.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur_ao + delta, 231, 248));
          ++rep.topstitch_relief_verts;
          layer_touched = true;
        }
      }
      if (layer_touched) ++rep.layers_finished;
    }
    return rep;
  }

  const float t_scale = std::clamp(opt.hem_thickness_scale, 0.4f, 2.0f);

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

    // 1. Sculpt 3D raised asymmetric flat-felled tailoring seams + stitch puckering & needle dimples.
    const bool suppress_center_placket =
        (opt.outfit == CharacterOutfitPreset::LukasCouncilCoat && part.name == "Clothing_BaseLayer") ||
        (opt.outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) ||
        (opt.outfit == CharacterOutfitPreset::KatjaTraumaScrubs) ||
        (opt.outfit == CharacterOutfitPreset::MeiLinUndergroundScrubs);
    bool seam_modified = false;
    if (opt.sculpt_tailoring_seams) {
      const bool is_lower = (part.name == "Clothing_LowerLayer");
      for (size_t i = 0u; i < nv0; ++i) {
        const uint8_t vm = has_vm ? part.vertex_material[i] : def_m;
        if (!is_textile_material(vm)) continue;
        const bool is_knit_v = (static_cast<BoneMaterialKind>(vm) == BoneMaterialKind::ClothLayer1Knit);
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float nx = part.normals[i * 3u];
        const float ny = part.normals[i * 3u + 1u];
        const float nz = part.normals[i * 3u + 2u];

        // Lateral torso side-seam & trouser outseam (`|nz| < 0.16`, `|nx| > 0.76`)
        float seam_w = 0.0f;
        float along_phase = 0.0f;
        if (std::fabs(nz) < 0.16f && std::fabs(nx) > 0.76f && std::fabs(px) > 0.055f) {
          const float w = 1.0f - std::fabs(nz) / 0.16f;
          if (w > seam_w) {
            seam_w = w;
            along_phase = py * 1280.0f + px * 310.0f;
          }
        }
        // Top shoulder seam on upper torso garments (`ny > 0.70` near `|nz| < 0.23`)
        if (!is_lower && ny > 0.70f && std::fabs(nz) < 0.23f && std::fabs(px) > 0.06f && std::fabs(px) < 0.21f) {
          const float w = (1.0f - std::fabs(nz) / 0.23f) * 0.90f;
          if (w > seam_w) {
            seam_w = w;
            along_phase = px * 1220.0f + py * 240.0f;
          }
        }
        // Anterior center-front placket stitch line ONLY on button-front woven shirts
        if (!is_lower && !is_knit_v && !suppress_center_placket && nz > 0.65f && std::fabs(px) < 0.018f) {
          const float w = (1.0f - std::fabs(px) / 0.018f) * 0.76f;
          if (w > seam_w) {
            seam_w = w;
            along_phase = py * 1260.0f + px * 360.0f;
          }
        }
        // Set-in sleeve armscye seam ridge (`|px| ~ 0.12..0.215`, anterior/lateral upper torso)
        if (!is_lower && ny > -0.28f && ny < 0.36f && nz > 0.15f &&
            std::fabs(px) > 0.125f && std::fabs(px) < 0.205f && std::fabs(nx) > 0.55f) {
          const float ax_dist = std::fabs(std::fabs(px) - 0.164f);
          if (ax_dist < 0.020f) {
            const float w = (1.0f - ax_dist / 0.020f) * 0.78f;
            if (w > seam_w) {
              seam_w = w;
              along_phase = py * 1240.0f + nz * 420.0f;
            }
          }
        }

        if (seam_w > 0.08f) {
          // 15 mm tension pucker + 4.9 mm lockstitch needle-dimple relief!
          const float pucker = 0.5f + 0.5f * std::sin(py * 420.0f + px * 110.0f);
          const float stitch_wave = std::sin(along_phase);
          const float needle_dimple = std::max(0.0f, -stitch_wave);
          const float thread_crest = std::max(0.0f, stitch_wave);
          // Asymmetric stepped flat-felled ridge (+0.78 mm base + stepped lap shelf + stitch relief)
          const float lap_t = std::clamp((seam_w - 0.05f) / 0.23f, 0.0f, 1.0f);
          const float lap_shelf = 0.00024f * (lap_t * lap_t * (3.0f - 2.0f * lap_t));
          const float ridge_m = seam_w * (0.00072f + 0.00030f * pucker + lap_shelf +
                                          0.00018f * thread_crest - 0.00016f * needle_dimple);
          part.positions[i * 3u]      += nx * ridge_m;
          part.positions[i * 3u + 1u] += ny * ridge_m;
          part.positions[i * 3u + 2u] += nz * ridge_m;
          if (has_ao) {
            const int ao_delta = static_cast<int>(std::lround(
                seam_w * (-18.0f - 14.0f * needle_dimple + 5.0f * thread_crest)));
            part.vertex_ao[i] = adjust_textile_ao(part.vertex_ao[i], ao_delta, is_knit_v);
          }
          ++rep.seam_verts_sculpted;
          if (needle_dimple > 0.25f || thread_crest > 0.35f) {
            ++rep.puckered_dimples_sculpted;
          }
          seam_modified = true;
          modified = true;
        }
      }
    }

    // 2. Collect open boundary edges on textile shell components BEFORE topstitch & hem extrusion.
    struct DirectedEdge {
      uint32_t u = 0u;
      uint32_t v = 0u;
      uint32_t opp = 0u;
      uint32_t count = 0u;
    };
    struct BoundaryEdgeRec {
      uint32_t u = 0u;
      uint32_t v = 0u;
      uint32_t opp = 0u;
    };
    struct BoundaryVertLink {
      uint32_t nb[2] = {0u, 0u};
      uint8_t cnt = 0u;
    };
    std::vector<BoundaryEdgeRec> boundary_edges;
    std::vector<BoundaryVertLink> bnd_links;

    if (opt.extrude_hem_thickness || opt.emit_topstitch_relief) {
      std::unordered_map<uint64_t, DirectedEdge> edge_counts;
      edge_counts.reserve(nt0 * 2u);

      auto add_edge = [&](uint32_t a, uint32_t b, uint32_t opp) {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
        auto it = edge_counts.find(key);
        if (it == edge_counts.end()) {
          edge_counts.emplace(key, DirectedEdge{a, b, opp, 1u});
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
        add_edge(a, b, c);
        add_edge(b, c, a);
        add_edge(c, a, b);
      }

      boundary_edges.reserve(edge_counts.size() / 8u);
      for (const auto& kv : edge_counts) {
        if (kv.second.count == 1u) {
          boundary_edges.push_back(BoundaryEdgeRec{kv.second.u, kv.second.v, kv.second.opp});
        }
      }

      if (!boundary_edges.empty()) {
        bnd_links.assign(nv0, {});
        for (const auto& be : boundary_edges) {
          auto link_uv = [&](uint32_t a, uint32_t b) {
            auto& bl = bnd_links[a];
            if (bl.cnt < 2u) bl.nb[bl.cnt++] = b;
          };
          link_uv(be.u, be.v);
          link_uv(be.v, be.u);
        }
      }
    }

    // 3. Automatic Twin-Needle Topstitch / Overlock Relief Beads (4-8 mm parallel to open hems & cuffs)
    //    plus delicate hem-stitch puckering & fold-crevice AO along finished boundaries!
    if (opt.emit_topstitch_relief && !boundary_edges.empty()) {
      // 3D spatial hash of boundary vertices for fast O(1) distance queries (12 mm cell grid).
      constexpr float kCell = 0.012f;
      constexpr float kInvCell = 1.0f / kCell;
      constexpr float kMaxSearch = 0.0105f;
      constexpr float kMaxSearch2 = kMaxSearch * kMaxSearch;
      std::unordered_map<int64_t, std::vector<uint32_t>> bcell;
      bcell.reserve(boundary_edges.size());
      float bmin_x = 1e9f, bmin_y = 1e9f, bmin_z = 1e9f;
      float bmax_x = -1e9f, bmax_y = -1e9f, bmax_z = -1e9f;
      std::vector<uint8_t> bnd_seen(nv0, 0u);

      for (const auto& be : boundary_edges) {
        for (uint32_t vi : {be.u, be.v}) {
          if (bnd_seen[vi]) continue;
          bnd_seen[vi] = 1u;
          const float px = part.positions[vi * 3u];
          const float py = part.positions[vi * 3u + 1u];
          const float pz = part.positions[vi * 3u + 2u];
          bmin_x = std::min(bmin_x, px - kMaxSearch);
          bmin_y = std::min(bmin_y, py - kMaxSearch);
          bmin_z = std::min(bmin_z, pz - kMaxSearch);
          bmax_x = std::max(bmax_x, px + kMaxSearch);
          bmax_y = std::max(bmax_y, py + kMaxSearch);
          bmax_z = std::max(bmax_z, pz + kMaxSearch);
          const int ix = static_cast<int>(std::floor(px * kInvCell));
          const int iy = static_cast<int>(std::floor(py * kInvCell));
          const int iz = static_cast<int>(std::floor(pz * kInvCell));
          bcell[hash_cell_3d(ix, iy, iz)].push_back(vi);
        }
      }

      bool topstitch_modified = false;
      for (size_t i = 0u; i < nv0; ++i) {
        if (bnd_seen[i]) continue;  // Boundary edge root belongs to rolled hem lip, not parallel topstitch.
        const uint8_t vm = has_vm ? part.vertex_material[i] : def_m;
        if (!is_textile_material(vm)) continue;
        const float px = part.positions[i * 3u];
        const float py = part.positions[i * 3u + 1u];
        const float pz = part.positions[i * 3u + 2u];
        if (px < bmin_x || px > bmax_x || py < bmin_y || py > bmax_y || pz < bmin_z || pz > bmax_z) {
          continue;
        }

        const int cx = static_cast<int>(std::floor(px * kInvCell));
        const int cy = static_cast<int>(std::floor(py * kInvCell));
        const int cz = static_cast<int>(std::floor(pz * kInvCell));
        uint32_t best_b = 0xFFFFFFFFu;
        float best_d2 = 1e9f;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const auto it = bcell.find(hash_cell_3d(cx + dx, cy + dy, cz + dz));
              if (it == bcell.end()) continue;
              for (uint32_t bv : it->second) {
                const float ddx = part.positions[bv * 3u] - px;
                const float ddy = part.positions[bv * 3u + 1u] - py;
                const float ddz = part.positions[bv * 3u + 2u] - pz;
                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 < best_d2) {
                  best_d2 = d2;
                  best_b = bv;
                }
              }
            }
          }
        }
        if (best_b == 0xFFFFFFFFu || best_d2 > kMaxSearch2) continue;

        // Refine distance to incident boundary edge segments for exact perpendicular spacing & arc phase.
        const auto& bl = bnd_links[best_b];
        float d_m = std::sqrt(best_d2);
        float s_m = px + py * 1.37f + pz * 0.83f;
        if (bl.cnt > 0u) {
          const float bx = part.positions[best_b * 3u];
          const float by = part.positions[best_b * 3u + 1u];
          const float bz = part.positions[best_b * 3u + 2u];
          float refined_d2 = best_d2;
          for (uint8_t k = 0u; k < bl.cnt; ++k) {
            const uint32_t nb = bl.nb[k];
            const float ax = part.positions[nb * 3u] - bx;
            const float ay = part.positions[nb * 3u + 1u] - by;
            const float az = part.positions[nb * 3u + 2u] - bz;
            const float al2 = ax * ax + ay * ay + az * az;
            if (al2 < 1e-10f) continue;
            const float dx = px - bx;
            const float dy = py - by;
            const float dz = pz - bz;
            const float t_proj = std::clamp((dx * ax + dy * ay + dz * az) / al2, 0.0f, 1.0f);
            const float qx = bx + ax * t_proj - px;
            const float qy = by + ay * t_proj - py;
            const float qz = bz + az * t_proj - pz;
            const float e2 = qx * qx + qy * qy + qz * qz;
            if (e2 < refined_d2) {
              refined_d2 = e2;
              d_m = std::sqrt(e2);
              const float al = std::sqrt(al2);
              s_m = (bx * ax + by * ay + bz * az) / al + t_proj * al + (dx * (-ay) + dy * ax + dz * 0.41f) * 320.0f;
            }
          }
        }

        const auto mat_k = static_cast<BoneMaterialKind>(vm);
        const bool is_knit_v = (mat_k == BoneMaterialKind::ClothLayer1Knit);
        const bool is_heavy_v = (mat_k == BoneMaterialKind::ClothLayer0Heavy ||
                                 mat_k == BoneMaterialKind::ClothLayer2Trousers);
        const float d1 = (is_heavy_v ? 0.0050f : (is_knit_v || mat_k == BoneMaterialKind::ClothLayer3Accent
                                                      ? 0.0044f
                                                      : 0.0038f)) * t_scale;
        const float d2 = (is_heavy_v ? 0.0072f : (is_knit_v || mat_k == BoneMaterialKind::ClothLayer3Accent
                                                      ? 0.0062f
                                                      : 0.0054f)) * t_scale;
        const float sig = 0.00062f * t_scale;
        const float bead_amp = (is_heavy_v ? 0.00032f : 0.00025f) * t_scale;

        const float g1 = std::exp(-0.5f * std::pow((d_m - d1) / sig, 2.0f));
        const float g2 = std::exp(-0.5f * std::pow((d_m - d2) / sig, 2.0f));
        const float bead = std::max(g1, g2);
        const float d_mid = 0.5f * (d1 + d2);
        const float inter_stitch = std::exp(-0.5f * std::pow((d_m - d_mid) / (0.00062f * t_scale), 2.0f));
        const float hem_shadow = std::exp(-0.5f * std::pow((d_m - 0.0017f * t_scale) / (0.0012f * t_scale), 2.0f));

        if (bead < 0.08f && inter_stitch < 0.12f && hem_shadow < 0.15f) continue;

        // Lockstitch thread dash along the seam/hems + needle puncture crater between dashes!
        const float dash = 0.5f + 0.5f * std::sin(s_m * 1160.0f + d_m * 220.0f);
        const float puncture = std::max(0.0f, 0.42f - dash * 1.15f);
        const float disp_m = bead * (bead_amp * 0.36f + bead_amp * 0.86f * dash - bead_amp * 0.52f * puncture) -
                             inter_stitch * (0.00013f * t_scale) -
                             hem_shadow * (0.00011f * t_scale);

        const float nx = part.normals[i * 3u];
        const float ny = part.normals[i * 3u + 1u];
        const float nz = part.normals[i * 3u + 2u];
        part.positions[i * 3u]      += nx * disp_m;
        part.positions[i * 3u + 1u] += ny * disp_m;
        part.positions[i * 3u + 2u] += nz * disp_m;

        if (has_ao) {
          const float ao_delta_f = bead * (-8.0f + 18.0f * dash - 22.0f * puncture) -
                                   inter_stitch * 12.0f - hem_shadow * 16.0f;
          part.vertex_ao[i] = adjust_textile_ao(part.vertex_ao[i],
                                                static_cast<int>(std::lround(ao_delta_f)), is_knit_v);
        }
        ++rep.topstitch_relief_verts;
        if (bead > 0.30f && puncture > 0.12f) {
          ++rep.puckered_dimples_sculpted;
        }
        topstitch_modified = true;
        modified = true;
      }
      if (topstitch_modified) {
        seam_modified = true;
      }
    }

    // Recompute smooth shell normals strictly BEFORE hem bevel/lip extrusion so 3D turned hems NEVER
    // average sideways/inward normals back onto front lapels, collars, or sleeve cuffs (zero dark rim bands!)
    if (seam_modified) {
      recompute_part_normals(part);
    }

    // 4. Watertight C1-Continuous Shared-Vertex Rounded 3D Folded/Turned Hem Extrusion!
    //    Shares smooth per-vertex outward rim normals & station vertices along every neckline,
    //    armhole, cuff & hem loop -> ZERO split flaps, ZERO sawtooth origami ruffles!
    if (opt.extrude_hem_thickness && !boundary_edges.empty()) {
      // Accumulate outward rim vectors strictly pointing away from each boundary triangle's interior.
      std::vector<std::array<float, 3>> v_rm(nv0, {0.0f, 0.0f, 0.0f});
      std::vector<uint8_t> is_bnd_v(nv0, 0u);
      for (const auto& be : boundary_edges) {
        const uint32_t u = be.u;
        const uint32_t v = be.v;
        const uint32_t opp = be.opp;
        is_bnd_v[u] = 1u;
        is_bnd_v[v] = 1u;
        const float ux = part.positions[u * 3u], uy = part.positions[u * 3u + 1u], uz = part.positions[u * 3u + 2u];
        const float vx = part.positions[v * 3u], vy = part.positions[v * 3u + 1u], vz = part.positions[v * 3u + 2u];
        const float ex = vx - ux, ey = vy - uy, ez = vz - uz;
        const float elen = std::sqrt(ex * ex + ey * ey + ez * ez);
        if (elen < 1e-7f) continue;
        const float nxm = 0.5f * (part.normals[u * 3u] + part.normals[v * 3u]);
        const float nym = 0.5f * (part.normals[u * 3u + 1u] + part.normals[v * 3u + 1u]);
        const float nzm = 0.5f * (part.normals[u * 3u + 2u] + part.normals[v * 3u + 2u]);
        float rmx = ey * nzm - ez * nym;
        float rmy = ez * nxm - ex * nzm;
        float rmz = ex * nym - ey * nxm;
        const float rl = std::sqrt(rmx * rmx + rmy * rmy + rmz * rmz);
        if (rl > 1e-7f) {
          rmx /= rl; rmy /= rl; rmz /= rl;
        } else {
          continue;
        }
        // Verify outward direction away from opposite interior triangle vertex `opp`
        if (opp < nv0) {
          const float ox = 0.5f * (ux + vx) - part.positions[opp * 3u];
          const float oy = 0.5f * (uy + vy) - part.positions[opp * 3u + 1u];
          const float oz = 0.5f * (uz + vz) - part.positions[opp * 3u + 2u];
          if (rmx * ox + rmy * oy + rmz * oz < 0.0f) {
            rmx = -rmx; rmy = -rmy; rmz = -rmz;
          }
        }
        v_rm[u][0] += rmx * elen; v_rm[u][1] += rmy * elen; v_rm[u][2] += rmz * elen;
        v_rm[v][0] += rmx * elen; v_rm[v][1] += rmy * elen; v_rm[v][2] += rmz * elen;
      }

      // Normalize, orthogonalize against shell normal, and smooth 2 passes along boundary chains!
      for (size_t i = 0u; i < nv0; ++i) {
        if (!is_bnd_v[i]) continue;
        const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
        const float d = v_rm[i][0] * nx + v_rm[i][1] * ny + v_rm[i][2] * nz;
        float rx = v_rm[i][0] - nx * d;
        float ry = v_rm[i][1] - ny * d;
        float rz = v_rm[i][2] - nz * d;
        const float l = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (l > 1e-7f) {
          v_rm[i] = {rx / l, ry / l, rz / l};
        } else {
          v_rm[i] = {nx, ny, nz};
        }
      }
      for (int sit = 0; sit < 2; ++sit) {
        auto nxt = v_rm;
        for (size_t i = 0u; i < nv0; ++i) {
          if (!is_bnd_v[i] || bnd_links[i].cnt < 2u) continue;
          const uint32_t n0 = bnd_links[i].nb[0], n1 = bnd_links[i].nb[1];
          float rx = 0.50f * v_rm[i][0] + 0.25f * (v_rm[n0][0] + v_rm[n1][0]);
          float ry = 0.50f * v_rm[i][1] + 0.25f * (v_rm[n0][1] + v_rm[n1][1]);
          float rz = 0.50f * v_rm[i][2] + 0.25f * (v_rm[n0][2] + v_rm[n1][2]);
          const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
          const float d = rx * nx + ry * ny + rz * nz;
          rx -= nx * d; ry -= ny * d; rz -= nz * d;
          const float l = std::sqrt(rx * rx + ry * ry + rz * rz);
          if (l > 1e-7f) nxt[i] = {rx / l, ry / l, rz / l};
        }
        v_rm.swap(nxt);
      }

      auto blend_nrm = [](float fx, float fy, float fz, float rx, float ry, float rz,
                          float wf, float wr, float out_n[3]) {
        float x = fx * wf + rx * wr;
        float y = fy * wf + ry * wr;
        float z = fz * wf + rz * wr;
        const float l = std::sqrt(x * x + y * y + z * z);
        if (l > 1e-7f) { x /= l; y /= l; z /= l; } else { x = fx; y = fy; z = fz; }
        out_n[0] = x; out_n[1] = y; out_n[2] = z;
      };

      auto push_hem_station = [&](uint32_t src_v, float out_d, float in_d,
                                  float rmx, float rmy, float rmz,
                                  float n_out0, float n_out1, float n_out2,
                                  int ao_drop) -> uint32_t {
        const uint32_t nv_new = static_cast<uint32_t>(part.positions.size() / 3u);
        const float snx = part.normals[src_v * 3u];
        const float sny = part.normals[src_v * 3u + 1u];
        const float snz = part.normals[src_v * 3u + 2u];
        part.positions.push_back(part.positions[src_v * 3u]     + rmx * out_d - snx * in_d);
        part.positions.push_back(part.positions[src_v * 3u + 1u] + rmy * out_d - sny * in_d);
        part.positions.push_back(part.positions[src_v * 3u + 2u] + rmz * out_d - snz * in_d);
        part.normals.push_back(n_out0);
        part.normals.push_back(n_out1);
        part.normals.push_back(n_out2);

        if (has_ao) {
          const int cur_ao = static_cast<int>(part.vertex_ao[src_v]);
          const int inner_ao = std::clamp(cur_ao - ao_drop, 42, 242);
          part.vertex_ao.push_back(static_cast<uint8_t>(inner_ao));
        }
        if (has_vm) part.vertex_material.push_back(part.vertex_material[src_v]);
        if (has_uv) {
          part.vertex_uv.push_back(part.vertex_uv[src_v * 2u]);
          part.vertex_uv.push_back(part.vertex_uv[src_v * 2u + 1u]);
        }
        if (has_fb) {
          part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[src_v * 2u]);
          part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[src_v * 2u + 1u]);
        }
        if (has_ja) part.vertex_joint_id.push_back(part.vertex_joint_id[src_v]);
        if (has_jb) part.vertex_joint_id_b.push_back(part.vertex_joint_id_b[src_v]);
        if (has_jw) part.vertex_joint_w_a.push_back(part.vertex_joint_w_a[src_v]);
        return nv_new;
      };

      const bool with_rolled_lip = opt.emit_rolled_hem_lip;
      constexpr int kStations = 5;
      constexpr float kOutF[kStations] = {0.00f, 0.08f, 0.02f, -0.16f, -0.54f};
      constexpr float kInF[kStations]  = {0.00f, 0.16f, 0.56f,  0.90f,  1.08f};
      constexpr float kWaveF[kStations] = {0.20f, 0.65f, 0.45f, 0.25f, 0.12f};
      constexpr int kAoDrop[kStations] = {-1, 4, 13, 26, 44};
      constexpr float kSkinF[kStations] = {0.88f, 0.36f, -0.20f, -0.84f, -0.96f};
      constexpr float kRimF[kStations]  = {0.48f, 0.93f,  0.98f,  0.54f, -0.14f};

      constexpr uint32_t kUnset = 0xFFFFFFFFu;
      std::vector<std::array<uint32_t, kStations>> v_hem(nv0, {kUnset, kUnset, kUnset, kUnset, kUnset});
      const int n_st = with_rolled_lip ? kStations : 2;
      auto ensure_hem_vert = [&](uint32_t vi) -> const std::array<uint32_t, kStations>& {
        if (v_hem[vi][0] != kUnset) return v_hem[vi];
        const uint8_t vm = has_vm ? part.vertex_material[vi] : def_m;
        const float tv = hem_thickness_for_mat(vm) * t_scale;
        const float fnx = part.normals[vi * 3u];
        const float fny = part.normals[vi * 3u + 1u];
        const float fnz = part.normals[vi * 3u + 2u];
        const float rmx = v_rm[vi][0], rmy = v_rm[vi][1], rmz = v_rm[vi][2];
        const float px = part.positions[vi * 3u], py = part.positions[vi * 3u + 1u], pz = part.positions[vi * 3u + 2u];
        const float wave = (std::sin((px + py * 1.13f + pz * 0.71f) * 520.0f) * 0.00008f +
                            std::cos((px * 0.83f - pz) * 360.0f) * 0.00005f) * t_scale;
        if (!with_rolled_lip) {
          float outer_n[3];
          blend_nrm(fnx, fny, fnz, rmx, rmy, rmz, 0.28f, 0.72f, outer_n);
          v_hem[vi][0] = push_hem_station(vi, 0.0f, 0.0f, rmx, rmy, rmz, outer_n[0], outer_n[1], outer_n[2], 8);
          v_hem[vi][1] = push_hem_station(vi, 0.0f, tv,   rmx, rmy, rmz, rmx, rmy, rmz, 26);
          rep.rolled_hem_lip_verts += 2u;
        } else {
          for (int k = 0; k < kStations; ++k) {
            float sn[3];
            blend_nrm(fnx, fny, fnz, rmx, rmy, rmz, kSkinF[k], kRimF[k], sn);
            v_hem[vi][k] = push_hem_station(
                vi, kOutF[k] * tv + wave * kWaveF[k], kInF[k] * tv,
                rmx, rmy, rmz, sn[0], sn[1], sn[2], kAoDrop[k]);
          }
          rep.rolled_hem_lip_verts += static_cast<size_t>(kStations);
        }
        return v_hem[vi];
      };

      for (const auto& be : boundary_edges) {
        const auto& hu = ensure_hem_vert(be.u);
        const auto& hv = ensure_hem_vert(be.v);
        for (int k = 0; k + 1 < n_st; ++k) {
          part.indices.push_back(hu[k]);     part.indices.push_back(hu[k + 1]); part.indices.push_back(hv[k]);
          part.indices.push_back(hu[k + 1]); part.indices.push_back(hv[k + 1]); part.indices.push_back(hv[k]);
        }
        ++rep.hem_bevel_edges;
        rep.hem_bevel_tris_added += static_cast<size_t>((n_st - 1) * 2);
        modified = true;
      }
    }

    if (modified) {
      ++rep.layers_finished;
    }
  }

  return rep;
}

}  // namespace bs::anatomy
