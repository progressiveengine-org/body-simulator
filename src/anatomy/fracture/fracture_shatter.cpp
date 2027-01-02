// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Deterministic multithreaded perturbed Voronoi shatter and fracture-fragment commit
 * with parallel enthesis binding (`bs::parallel_for`, 1T == 8T bit-exact).
 */
#include "anatomy/fracture/fracture_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace fracture_detail {

/// Antisymmetric 3D perturbed Voronoi fracture of `base` around `seeds`:
/// Adjacent cells share IDENTICAL jagged cleavage fields `f_ij(p) = -f_ji(p)` -> 100% interlocking jigsaw fit.
/// Each cell `i` is clipped independently in parallel with deterministic fragment and adjacency ordering.
std::vector<SolidFragment> voronoi_shatter_solid(
    const SolidFragment& base,
    const std::vector<Vec3f>& seeds,
    uint32_t seed_salt,
    float rough_amp_m,
    float cortical_wall_mm,
    std::vector<std::vector<uint32_t>>& out_adj) {
  const size_t k = seeds.size();
  std::vector<SolidFragment> cells(k);
  out_adj.assign(k, {});
  if (k == 0u || base.idx.empty()) return cells;

  bs::parallel_for(
      0u, k,
      [&](size_t i) {
        SolidFragment cur = base;
        BBox3 cur_bb = compute_mesh_bbox(cur.pos);
        std::vector<uint32_t> adj_i;
        adj_i.reserve(k);
        for (size_t j = 0; j < k; ++j) {
          if (i == j || cur.idx.empty()) continue;
          const Vec3f mid = (seeds[i] + seeds[j]) * 0.5f;
          const Vec3f sep = norm3(seeds[j] - seeds[i], {0.0f, 1.0f, 0.0f});

          // Exact mathematical AABB conservative skip: |cleavage_roughness| <= rough_amp_m.
          const Vec3f p_max{
              (sep.x >= 0.0f) ? cur_bb.mx.x : cur_bb.mn.x,
              (sep.y >= 0.0f) ? cur_bb.mx.y : cur_bb.mn.y,
              (sep.z >= 0.0f) ? cur_bb.mx.z : cur_bb.mn.z,
          };
          const float max_f = dot3(p_max - mid, sep) + rough_amp_m;
          if (max_f < -1e-5f) continue;

          const Vec3f p_min{
              (sep.x >= 0.0f) ? cur_bb.mn.x : cur_bb.mx.x,
              (sep.y >= 0.0f) ? cur_bb.mn.y : cur_bb.mx.y,
              (sep.z >= 0.0f) ? cur_bb.mn.z : cur_bb.mx.z,
          };
          const float min_f = dot3(p_min - mid, sep) - rough_amp_m;
          if (min_f > 1e-5f) {
            cur = SolidFragment{};
            break;
          }

          const uint32_t lo = static_cast<uint32_t>(std::min(i, j));
          const uint32_t hi = static_cast<uint32_t>(std::max(i, j));
          const uint32_t ph = hash_u32((lo * 73856093u) ^ (hi * 19349663u) ^ seed_salt);
          const float antisym = (i < j) ? 1.0f : -1.0f;
          auto field = [mid, sep, ph, antisym, rough_amp_m](Vec3f p) noexcept -> float {
            return dot3(p - mid, sep) + antisym * cleavage_roughness(p, ph, rough_amp_m);
          };
          const size_t before_nt = cur.idx.size() / 3u;
          SolidFragment next = clip_solid_by_field(cur, field, sep, true, cortical_wall_mm);
          const bool changed = (next.idx.size() / 3u != before_nt);
          if (changed && !next.idx.empty()) {
            adj_i.push_back(static_cast<uint32_t>(j));
          }
          cur = std::move(next);
          if (changed && !cur.pos.empty()) {
            cur_bb = compute_mesh_bbox(cur.pos);
          }
        }
        cells[i] = std::move(cur);
        out_adj[i] = std::move(adj_i);
      },
      1u);

  return cells;
}

std::vector<EnthesisAnchor> resolve_bone_enthesis_anchors(
    const ProceduralBoneMesh& bone, const BodyGenome& genome) {
  std::vector<EnthesisAnchor> out;
  ProceduralSkeleton tmp;
  tmp.parts.push_back(bone);
  const auto res = resolve_skeleton_entheses(tmp, genome);
  out.reserve(res.size());
  for (const auto& r : res) {
    if (r.surface_matched) {
      out.push_back({r.id, {r.center_m[0], r.center_m[1], r.center_m[2]}});
    }
  }
  return out;
}

/// Assigns each resolved enthesis on the intact bone to the exact fragment containing its 3D surface anchor.
/// Parallelized per anchor with exact AABB lower-bound pruning and deterministic insertion order (1T == 8T).
void bind_entheses_to_fragments(
    const std::vector<EnthesisAnchor>& anchors,
    const std::vector<SolidFragment>& rest_frags,
    std::vector<FractureFragmentInfo>& infos,
    size_t info_base_idx) {
  const size_t na = anchors.size();
  const size_t nf = rest_frags.size();
  if (na == 0u || nf == 0u) return;

  // Precompute per-fragment bounding boxes for exact lower-bound skipping
  std::vector<BBox3> frag_bb(nf);
  if (nf >= 4u) {
    bs::parallel_for(
        0u, nf,
        [&](size_t fi) {
          frag_bb[fi] = compute_mesh_bbox(rest_frags[fi].pos);
        },
        1u);
  } else {
    for (size_t fi = 0u; fi < nf; ++fi) {
      frag_bb[fi] = compute_mesh_bbox(rest_frags[fi].pos);
    }
  }

  std::vector<int32_t> best_frag(na, -1);
  auto find_for_anchor = [&](size_t ai) {
    const Vec3f p = anchors[ai].pos;
    size_t best_f = 0u;
    float best_d2 = 1e30f;
    for (size_t fi = 0; fi < nf; ++fi) {
      const auto& rf = rest_frags[fi];
      const size_t nv = rf.pos.size() / 3u;
      if (nv == 0u) continue;
      const BBox3& bb = frag_bb[fi];
      const float bx = (p.x < bb.mn.x) ? (bb.mn.x - p.x) : ((p.x > bb.mx.x) ? (p.x - bb.mx.x) : 0.0f);
      const float by = (p.y < bb.mn.y) ? (bb.mn.y - p.y) : ((p.y > bb.mx.y) ? (p.y - bb.mx.y) : 0.0f);
      const float bz = (p.z < bb.mn.z) ? (bb.mn.z - p.z) : ((p.z > bb.mx.z) ? (p.z - bb.mx.z) : 0.0f);
      if (bx * bx + by * by + bz * bz > best_d2) continue;

      for (size_t vi = 0; vi < nv; ++vi) {
        const float dx = rf.pos[vi * 3u + 0u] - p.x;
        const float dy = rf.pos[vi * 3u + 1u] - p.y;
        const float dz = rf.pos[vi * 3u + 2u] - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
          best_d2 = d2;
          best_f = fi;
        }
      }
    }
    if (best_d2 < 1e20f) {
      best_frag[ai] = static_cast<int32_t>(best_f);
    }
  };
  if (na >= 16u) {
    bs::parallel_for(0u, na, find_for_anchor, 4u);
  } else {
    for (size_t ai = 0u; ai < na; ++ai) find_for_anchor(ai);
  }

  for (size_t ai = 0u; ai < na; ++ai) {
    const int32_t bf = best_frag[ai];
    if (bf >= 0 && info_base_idx + static_cast<size_t>(bf) < infos.size()) {
      infos[info_base_idx + static_cast<size_t>(bf)].attached_enthesis_ids.push_back(anchors[ai].id);
    }
  }
}

void commit_fractured_bone(
    const ProceduralBoneMesh& orig_bone,
    const BodyGenome& genome,
    BoneMaterialKind core_material,
    float density_g_per_cm3,
    std::vector<FragmentPlan>& plans,
    std::vector<ProceduralBoneMesh>& out_parts,
    FractureReport& rep) {
  const auto anchors = resolve_bone_enthesis_anchors(orig_bone, genome);
  const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(orig_bone.name));

  // Filter out empty Voronoi cells and remap local adjacency IDs in deterministic index order
  std::vector<int32_t> valid_map(plans.size(), -1);
  std::vector<SolidFragment> valid_rest;
  std::vector<size_t> valid_indices;
  valid_rest.reserve(plans.size());
  valid_indices.reserve(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    if (plans[i].rest_solid.idx.size() >= 12u) {
      valid_map[i] = static_cast<int32_t>(valid_indices.size());
      valid_indices.push_back(i);
      valid_rest.push_back(plans[i].rest_solid);
    }
  }
  if (valid_indices.empty()) {
    out_parts.push_back(orig_bone);
    return;
  }

  const size_t n_valid = valid_indices.size();
  const size_t base_frag_id = rep.fragments.size();

  // Compute volume/centroid, rigid displacement, dual-zone mesh emission, and normals in parallel per fragment
  std::vector<std::vector<ProceduralBoneMesh>> frag_parts(n_valid);
  std::vector<FractureFragmentInfo> frag_infos(n_valid);
  std::vector<float> frag_disp_mm(n_valid, 0.0f);

  bs::parallel_for(
      0u, n_valid,
      [&](size_t k) {
        const auto& pl = plans[valid_indices[k]];
        float vol_cm3 = 0.0f, cap_mm2 = 0.0f;
        Vec3f rest_ctr{};
        compute_solid_volume_and_centroid(pl.rest_solid, vol_cm3, rest_ctr, cap_mm2);

        SolidFragment disp_solid = pl.rest_solid;
        transform_solid_fragment(disp_solid, rest_ctr, pl.translation, pl.rotation);
        emit_fragment_meshes(disp_solid, orig_bone.name, static_cast<uint32_t>(k),
                             core_material, orig_bone.hounsfield_units, frag_parts[k]);

        FractureFragmentInfo info;
        info.fragment_id = static_cast<uint32_t>(base_frag_id + k);
        info.parent_bone = orig_bone.name;
        info.role = pl.role;
        info.joint_id = jid;
        info.rest_centroid_m = {rest_ctr.x, rest_ctr.y, rest_ctr.z};
        info.displaced_centroid_m = {rest_ctr.x + pl.translation.x,
                                     rest_ctr.y + pl.translation.y,
                                     rest_ctr.z + pl.translation.z};
        info.translation_m = {pl.translation.x, pl.translation.y, pl.translation.z};
        info.rotation_rad = {pl.rotation.x, pl.rotation.y, pl.rotation.z};
        info.volume_cm3 = vol_cm3;
        info.estimated_mass_g = vol_cm3 * density_g_per_cm3;
        info.fracture_surface_area_mm2 = cap_mm2;
        for (uint32_t nb : pl.local_adj) {
          if (nb < valid_map.size() && valid_map[nb] >= 0) {
            info.adjacent_fragment_ids.push_back(
                static_cast<uint32_t>(base_frag_id + static_cast<size_t>(valid_map[nb])));
          }
        }
        frag_disp_mm[k] = len3(pl.translation) * 1000.0f;
        frag_infos[k] = std::move(info);
      },
      1u);

  // Deterministic sequential commit preserving exact fragment, mesh, and floating-point accumulation order
  for (size_t k = 0u; k < n_valid; ++k) {
    for (auto& pm : frag_parts[k]) {
      out_parts.push_back(std::move(pm));
    }
    rep.max_displacement_mm = std::max(rep.max_displacement_mm, frag_disp_mm[k]);
    rep.total_fracture_area_mm2 += frag_infos[k].fracture_surface_area_mm2;
    rep.fragments.push_back(std::move(frag_infos[k]));
  }

  bind_entheses_to_fragments(anchors, valid_rest, rep.fragments, base_frag_id);
  rep.affected_bone_count++;
}

}  // namespace fracture_detail

}  // namespace bs::anatomy
