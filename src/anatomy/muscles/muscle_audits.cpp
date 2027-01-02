// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `MuscleSystem` systemic validators: muscle-vs-bone cortical clearance, muscle-vs-muscle &
 * fascia interpenetration, bilateral L/R symmetry, whole-myology manifold topology, hard
 * attachment / levitation audit, plus the two systemic cortical and fascial contact resolvers.
 * Verbatim extraction from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace muscle_detail;  // NOLINT(google-build-using-namespace) - internal math primitives

namespace {

struct BoneCortexSample {
  Vec3 pos;
  Vec3 norm;
  uint16_t part_idx = 0u;
};

struct FlatGrid3D {
  float cell = 0.022f;
  float inv_cell = 1.0f / 0.022f;
  int ox = 0, oy = 0, oz = 0;
  int nx = 0, ny = 0, nz = 0;
  std::vector<uint32_t> offsets;
  std::vector<uint32_t> ids;

  void clear() {
    nx = ny = nz = 0;
    offsets.clear();
    ids.clear();
  }

  bool empty() const noexcept { return ids.empty(); }

  template <typename PosFn>
  void build_from(size_t count, float cell_m, PosFn&& get_pos) {
    clear();
    if (count == 0u) return;
    cell = std::max(1e-4f, cell_m);
    inv_cell = 1.0f / cell;
    int mnx = 1000000000, mny = 1000000000, mnz = 1000000000;
    int mxx = -1000000000, mxy = -1000000000, mxz = -1000000000;
    std::vector<int> ccoords(count * 3u);
    std::mutex mm_mtx;
    bs::parallel_for_range(
        0u, count,
        [&](size_t b, size_t e) {
          int lmnx = 1000000000, lmny = 1000000000, lmnz = 1000000000;
          int lmxx = -1000000000, lmxy = -1000000000, lmxz = -1000000000;
          for (size_t i = b; i < e; ++i) {
            const Vec3 p = get_pos(i);
            const int ix = static_cast<int>(std::floor(p.x * inv_cell));
            const int iy = static_cast<int>(std::floor(p.y * inv_cell));
            const int iz = static_cast<int>(std::floor(p.z * inv_cell));
            ccoords[i * 3u + 0u] = ix;
            ccoords[i * 3u + 1u] = iy;
            ccoords[i * 3u + 2u] = iz;
            if (ix < lmnx) lmnx = ix;
            if (ix > lmxx) lmxx = ix;
            if (iy < lmny) lmny = iy;
            if (iy > lmxy) lmxy = iy;
            if (iz < lmnz) lmnz = iz;
            if (iz > lmxz) lmxz = iz;
          }
          std::lock_guard<std::mutex> lk(mm_mtx);
          mnx = std::min(mnx, lmnx); mxx = std::max(mxx, lmxx);
          mny = std::min(mny, lmny); mxy = std::max(mxy, lmxy);
          mnz = std::min(mnz, lmnz); mxz = std::max(mxz, lmxz);
        },
        1024u);
    ox = mnx; oy = mny; oz = mnz;
    nx = std::clamp(mxx - mnx + 1, 1, 256);
    ny = std::clamp(mxy - mny + 1, 1, 384);
    nz = std::clamp(mxz - mnz + 1, 1, 256);
    const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    offsets.assign(ncells + 1u, 0u);
    std::vector<uint32_t> cell_idx(count);
    bs::parallel_for_range(
        0u, count,
        [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const int lx = std::clamp(ccoords[i * 3u + 0u] - ox, 0, nx - 1);
            const int ly = std::clamp(ccoords[i * 3u + 1u] - oy, 0, ny - 1);
            const int lz = std::clamp(ccoords[i * 3u + 2u] - oz, 0, nz - 1);
            cell_idx[i] = static_cast<uint32_t>((lz * ny + ly) * nx + lx);
          }
        },
        2048u);
    for (size_t i = 0u; i < count; ++i) ++offsets[static_cast<size_t>(cell_idx[i]) + 1u];
    for (size_t c = 0u; c < ncells; ++c) offsets[c + 1u] += offsets[c];
    std::vector<uint32_t> wp = offsets;
    ids.resize(count);
    for (size_t i = 0u; i < count; ++i) {
      ids[wp[cell_idx[i]]++] = static_cast<uint32_t>(i);
    }
  }
};

inline void build_vertex_adjacency_csr(
    size_t nv,
    const std::vector<uint32_t>& indices,
    std::vector<uint32_t>& adj_off,
    std::vector<uint32_t>& adj_nbr) {
  adj_off.assign(nv + 1u, 0u);
  for (size_t t = 0u; t + 2u < indices.size(); t += 3u) {
    const uint32_t a = indices[t], b = indices[t + 1u], c = indices[t + 2u];
    if (a < nv && b < nv && c < nv) {
      adj_off[a + 1u] += 2u;
      adj_off[b + 1u] += 2u;
      adj_off[c + 1u] += 2u;
    }
  }
  for (size_t i = 0u; i < nv; ++i) adj_off[i + 1u] += adj_off[i];
  adj_nbr.resize(adj_off[nv]);
  std::vector<uint32_t> wp = adj_off;
  for (size_t t = 0u; t + 2u < indices.size(); t += 3u) {
    const uint32_t a = indices[t], b = indices[t + 1u], c = indices[t + 2u];
    if (a < nv && b < nv && c < nv) {
      adj_nbr[wp[a]++] = b; adj_nbr[wp[a]++] = c;
      adj_nbr[wp[b]++] = a; adj_nbr[wp[b]++] = c;
      adj_nbr[wp[c]++] = a; adj_nbr[wp[c]++] = b;
    }
  }
}

struct BoneCortexHash {
  float cell = 0.022f;  // Matches 22 mm query radius so spatial lookup stays 3x3x3 (rad=1)
  std::vector<BoneCortexSample> samples;
  std::vector<std::string> part_names;
  FlatGrid3D grid;

  static bool is_bone_cortex_part(const std::string& n) noexcept {
    if (n.rfind("Muscles_", 0) == 0 || n.rfind("Ligaments_", 0) == 0 ||
        n.rfind("Nerves_", 0) == 0 || n.rfind("Vascular_", 0) == 0 ||
        n.rfind("Lymph_", 0) == 0 || n.rfind("Organ_", 0) == 0 ||
        n.rfind("Fascia_", 0) == 0 || n.rfind("Adipose_", 0) == 0 ||
        n.rfind("DriveSim_", 0) == 0 || n.rfind("Surgery_", 0) == 0) {
      return false;
    }
    if (n.find("Cartilage") != std::string::npos && n != "HyalineCostalCartilages20") return false;
    if (n.find("Meniscus") != std::string::npos || n.find("Labrum") != std::string::npos) return false;
    return true;
  }

  void build(const ProceduralSkeleton& skel) {
    samples.clear();
    part_names.clear();
    grid.clear();
    struct PartSlice {
      const ProceduralBoneMesh* part = nullptr;
      uint16_t pidx = 0u;
      size_t dst_off = 0u;
      size_t nv = 0u;
      size_t step = 1u;
    };
    std::vector<PartSlice> slices;
    slices.reserve(skel.parts.size());
    size_t est = 0u;
    for (const auto& p : skel.parts) {
      if (!is_bone_cortex_part(p.name)) continue;
      const size_t nv = p.positions.size() / 3u;
      if (nv == 0u || p.normals.size() != nv * 3u) continue;
      const uint16_t pidx = static_cast<uint16_t>(part_names.size());
      part_names.push_back(p.name);
      const size_t step = (nv > 8000u) ? 2u : 1u;
      const size_t cnt = (nv + step - 1u) / step;
      slices.push_back({&p, pidx, est, nv, step});
      est += cnt;
    }
    samples.resize(est);
    bs::parallel_for(
        0u, slices.size(),
        [&](size_t si) {
          const auto& sl = slices[si];
          const auto& p = *sl.part;
          size_t out_i = sl.dst_off;
          for (size_t i = 0u; i < sl.nv; i += sl.step) {
            const Vec3 vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
            const Vec3 vn = normalize({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]});
            samples[out_i++] = {vp, vn, sl.pidx};
          }
        },
        1u);
    grid.build_from(samples.size(), cell, [&](size_t i) { return samples[i].pos; });
  }

  bool nearest_aligned(const Vec3& q, const Vec3& q_nrm, float max_r,
                       bool require_same_hemi, BoneCortexSample& out_s, float& out_d) const {
    if (grid.empty()) return false;
    const int cx = static_cast<int>(std::floor(q.x * grid.inv_cell)) - grid.ox;
    const int cy = static_cast<int>(std::floor(q.y * grid.inv_cell)) - grid.oy;
    const int cz = static_cast<int>(std::floor(q.z * grid.inv_cell)) - grid.oz;
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r * grid.inv_cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;

    auto scan_box = [&](int r_lo, int r_hi) {
      const int x0 = std::max(0, cx - r_hi), x1 = std::min(grid.nx - 1, cx + r_hi);
      const int y0 = std::max(0, cy - r_hi), y1 = std::min(grid.ny - 1, cy + r_hi);
      const int z0 = std::max(0, cz - r_hi), z1 = std::min(grid.nz - 1, cz + r_hi);
      for (int iz = z0; iz <= z1; ++iz) {
        const int az = std::abs(iz - cz);
        const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(grid.ny);
        for (int iy = y0; iy <= y1; ++iy) {
          const int ayz = std::max(az, std::abs(iy - cy));
          const size_t yz_off = (z_off + static_cast<size_t>(iy)) * static_cast<size_t>(grid.nx);
          for (int ix = x0; ix <= x1; ++ix) {
            if (r_lo > 0 && std::max(ayz, std::abs(ix - cx)) < r_lo) continue;
            const size_t ci = yz_off + static_cast<size_t>(ix);
            const uint32_t beg = grid.offsets[ci];
            const uint32_t end = grid.offsets[ci + 1u];
            for (uint32_t k = beg; k < end; ++k) {
              const uint32_t sid = grid.ids[k];
              const auto& s = samples[sid];
              if (require_same_hemi && dot(q_nrm, s.norm) < 0.15f) continue;
              const Vec3 d = s.pos - q;
              const float d2 = dot(d, d);
              if (d2 < best_d2) { best_d2 = d2; best_i = sid; }
            }
          }
        }
      }
    };

    // Exact hierarchical shell scan: 3x3x3 core first; prune outer shells mathematically when `best_d2 <= cell^2`!
    scan_box(0, 1);
    if (rad > 1 && best_d2 > grid.cell * grid.cell) {
      const int eff_rad = std::min(rad, static_cast<int>(std::ceil(std::sqrt(best_d2) * grid.inv_cell)));
      if (eff_rad > 1) scan_box(2, eff_rad);
    }
    if (best_i == 0xFFFFFFFFu) return false;
    out_s = samples[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

bool is_eyeball_vertex(uint8_t vm) noexcept {
  return vm == static_cast<uint8_t>(BoneMaterialKind::ScleraCornea) ||
         vm == static_cast<uint8_t>(BoneMaterialKind::IrisBlue);
}

bool is_auditable_muscle_vertex(uint8_t vm) noexcept {
  // Audit striated muscle bellies [50..71], fatigued bellies, and deep fasciae/aponeuroses;
  // skip eyeballs (42/43) and pure collagen tendon entheses [72..99] inserting into bone periosteum.
  if (is_eyeball_vertex(vm)) return false;
  if (vm >= 50u && vm < 72u) return true;
  if (vm == static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly) ||
      vm == static_cast<uint8_t>(BoneMaterialKind::FatiguedStrainedMuscle) ||
      vm == static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)) {
    return true;
  }
  return false;
}

}  // namespace

MuscleBonePenetrationReport audit_muscle_bone_clearance(
    const ProceduralSkeleton& skel, float clearance_tol_mm, bool emit_stderr_warnings) {
  MuscleBonePenetrationReport rep{};
  BoneCortexHash bhash;
  bhash.build(skel);
  if (bhash.samples.empty()) return rep;

  const float tol_m = -std::max(0.0f, clearance_tol_mm) * 0.001f;
  std::vector<float> pen_depths_mm;

  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u || part.normals.size() != nv * 3u) continue;
    const bool has_vm = (part.vertex_material.size() == nv);

    // Connected-component labeling so localized 100%-piercing straps (e.g. Ischiocavernosus) never hide in global averages!
    std::vector<uint32_t> parent(nv);
    for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
    auto find_r = [&](uint32_t x) {
      while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a < nv && b < nv && c < nv) {
        const uint32_t ra = find_r(a), rb = find_r(b), rc = find_r(c);
        if (ra != rb) parent[rb] = ra;
        if (ra != rc) parent[rc] = ra;
      }
    }
    struct CompBoneStat { size_t total = 0u, pen = 0u; float max_mm = 0.0f; Vec3 ctr{}; };
    std::vector<uint32_t> root_to_cid(nv, 0u);
    std::vector<uint32_t> vert_cid(nv, 0u);
    uint32_t num_c = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t r = find_r(static_cast<uint32_t>(i));
      if (root_to_cid[r] == 0u) root_to_cid[r] = ++num_c;
      vert_cid[i] = root_to_cid[r];
    }
    std::vector<CompBoneStat> cstat(static_cast<size_t>(num_c) + 1u);
    std::vector<uint8_t> aud_mask(nv, 0u);
    std::vector<float> pen_mm(nv, 0.0f);
    std::vector<uint16_t> pen_bone(nv, 0u);
    bs::parallel_for_range(
        0u, nv,
        [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
            if (!is_auditable_muscle_vertex(vm)) continue;
            aud_mask[i] = 1u;
            const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
            const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
            BoneCortexSample bs{};
            float d = 0.0f;
            if (!bhash.nearest_aligned(vp, vn, 0.022f, false, bs, d)) continue;
            const float sd = dot(vp - bs.pos, bs.norm);
            if (sd < tol_m && sd > -0.020f) {
              pen_mm[i] = (tol_m - sd) * 1000.0f;
              pen_bone[i] = bs.part_idx;
            }
          }
        },
        256u);
    for (size_t i = 0u; i < nv; ++i) {
      if (!aud_mask[i]) continue;
      ++rep.total_belly_verts;
      const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      auto& cs = cstat[vert_cid[i]];
      ++cs.total;
      cs.ctr = cs.ctr + vp;
      const float depth_mm = pen_mm[i];
      if (depth_mm > 0.0f) {
        ++rep.penetrating_verts;
        ++cs.pen;
        cs.max_mm = std::max(cs.max_mm, depth_mm);
        pen_depths_mm.push_back(depth_mm);
        if (depth_mm > rep.max_penetration_mm) {
          rep.max_penetration_mm = depth_mm;
          rep.worst_muscle_part = part.name;
          rep.worst_bone_part = bhash.part_names[pen_bone[i]];
          rep.worst_pos_m = {vp.x, vp.y, vp.z};
        }
      }
    }
    for (uint32_t cid = 1u; cid <= num_c; ++cid) {
      const auto& cs = cstat[cid];
      if (cs.total < 24u) continue;
      const float pct = 100.0f * static_cast<float>(cs.pen) / static_cast<float>(cs.total);
      if (pct > rep.worst_component_pen_pct) rep.worst_component_pen_pct = pct;
      if (pct > 18.0f) {
        ++rep.flagged_components;
        if (emit_stderr_warnings) {
          const Vec3 c = cs.ctr * (1.0f / static_cast<float>(cs.total));
          std::fprintf(stderr,
                       "[bs_muscle_validator] WARNING: Localized bone piercing in %s "
                       "(verts=%zu/%zu = %.1f%%, max=%.1fmm, ctr=[%.3f,%.3f,%.3f]m)\n",
                       part.name.c_str(), cs.pen, cs.total, pct, cs.max_mm, c.x, c.y, c.z);
        }
      }
    }
  }
  if (!pen_depths_mm.empty()) {
    std::sort(pen_depths_mm.begin(), pen_depths_mm.end());
    const size_t p99_i = std::min(pen_depths_mm.size() - 1u, (pen_depths_mm.size() * 99u) / 100u);
    rep.p99_penetration_mm = pen_depths_mm[p99_i];
  }
  return rep;
}

size_t resolve_muscle_bone_penetrations(
    ProceduralSkeleton& skel, float min_clearance_mm, int iterations) {
  BoneCortexHash bhash;
  bhash.build(skel);
  if (bhash.samples.empty()) return 0u;

  const float min_c = std::clamp(min_clearance_mm, 0.4f, 6.0f) * 0.001f;
  size_t total_resolved = 0u;

  for (auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    const float part_min_c = (part.name == "Muscles_HeadNeck") ? std::min(min_c, 0.00045f) : min_c;
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u || part.indices.empty()) continue;
    if (part.normals.size() != nv * 3u) finalize_mesh_normals(part);
    const bool has_vm = (part.vertex_material.size() == nv);

    std::vector<uint32_t> adj_off, adj_nbr;
    build_vertex_adjacency_csr(nv, part.indices, adj_off, adj_nbr);

    for (int it = 0; it < std::max(1, iterations); ++it) {
      std::vector<Vec3> push(nv, {0.0f, 0.0f, 0.0f});
      std::atomic<size_t> iter_hits{0u};
      bs::parallel_for_range(
          0u, nv,
          [&](size_t b, size_t e) {
            size_t local_hits = 0u;
            for (size_t i = b; i < e; ++i) {
              const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
              if (!is_auditable_muscle_vertex(vm)) continue;
              const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
              const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
              BoneCortexSample bs{};
              float d = 0.0f;
              if (bhash.nearest_aligned(vp, vn, 0.022f, false, bs, d)) {
                const float sd = dot(vp - bs.pos, bs.norm);
                const float req_c = (dot(vn, bs.norm) > 0.10f) ? part_min_c : (0.55f * part_min_c);
                if (sd < req_c && sd > -0.020f) {
                  const float mag = std::min(0.016f, req_c - sd);
                  push[i] = bs.norm * mag;
                  ++local_hits;
                }
              }
            }
            if (local_hits > 0u) iter_hits.fetch_add(local_hits, std::memory_order_relaxed);
          },
          256u);
      const size_t hits = iter_hits.load(std::memory_order_relaxed);
      if (hits == 0u) break;
      total_resolved += hits;

      for (int sp = 0; sp < 2; ++sp) {
        std::vector<Vec3> next_p = push;
        bs::parallel_for_range(
            0u, nv,
            [&](size_t b, size_t e) {
              for (size_t i = b; i < e; ++i) {
                const uint32_t ab = adj_off[i], ae = adj_off[i + 1u];
                if (ab == ae) continue;
                Vec3 avg{};
                for (uint32_t k = ab; k < ae; ++k) avg = avg + push[adj_nbr[k]];
                avg = avg * (1.0f / static_cast<float>(ae - ab));
                const float m_self = length(push[i]);
                const float m_avg = length(avg);
                if (m_self > 1e-6f) {
                  const Vec3 blended = push[i] * 0.78f + avg * 0.22f;
                  const float mb = length(blended);
                  next_p[i] = (mb > 1e-6f && mb < m_self) ? (blended * (m_self / mb)) : blended;
                } else if (m_avg > 1e-5f) {
                  next_p[i] = avg * 0.45f;
                }
              }
            },
            512u);
        push = std::move(next_p);
      }

      bs::parallel_for_range(
          0u, nv,
          [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              if (length(push[i]) > 1e-6f) {
                part.positions[i * 3u + 0u] += push[i].x;
                part.positions[i * 3u + 1u] += push[i].y;
                part.positions[i * 3u + 2u] += push[i].z;
              }
            }
          },
          1024u);
      finalize_mesh_normals(part);
    }
  }
  return total_resolved;
}

namespace {

// Fast union-find connected-component labeling across all `Muscles_*` parts so every individual
// muscle/sheet gets a unique `comp_id` for systemic inter-muscle & fascia contact auditing!
struct MuscleCompVertex {
  Vec3 pos;
  Vec3 norm;
  uint32_t comp_id = 0u;
  uint16_t part_idx = 0u;
  uint32_t local_v = 0u;
  uint8_t vm = 50u;
};

struct MuscleContactHash {
  float cell = 0.014f;
  std::vector<MuscleCompVertex> verts;
  std::vector<uint32_t> fascia_vids;
  FlatGrid3D grid;
  FlatGrid3D fascia_grid;  // Fast dedicated flat 3D CSR index for DeepFasciaAponeurosis!
  size_t num_components = 0u;

  void build(const ProceduralSkeleton& skel,
             std::vector<std::vector<uint32_t>>& out_part_comp,
             bool include_tendons = false,
             bool include_eyeballs = false) {
    verts.clear();
    fascia_vids.clear();
    grid.clear();
    fascia_grid.clear();
    out_part_comp.assign(skel.parts.size(), {});
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);

    std::vector<size_t> m_parts;
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const auto& part = skel.parts[pi];
      if (part.name.rfind("Muscles_", 0) != 0) continue;
      const size_t nv = part.positions.size() / 3u;
      if (nv == 0u || part.normals.size() != nv * 3u) continue;
      m_parts.push_back(pi);
    }
    if (m_parts.empty()) {
      num_components = 0u;
      return;
    }

    struct LocalPartBuild {
      uint32_t local_comps = 0u;
      std::vector<uint32_t> comp_ids;
      std::vector<MuscleCompVertex> local_verts;
      std::vector<uint32_t> local_fascia;
    };
    std::vector<LocalPartBuild> builds(m_parts.size());

    bs::parallel_for(
        0u, m_parts.size(),
        [&](size_t mi) {
          const size_t pi = m_parts[mi];
          const auto& part = skel.parts[pi];
          const size_t nv = part.positions.size() / 3u;
          auto& lb = builds[mi];

          std::vector<uint32_t> parent(nv);
          for (size_t i = 0u; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
          auto find_r = [&](uint32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
          };
          auto unite = [&](uint32_t a, uint32_t b) {
            const uint32_t ra = find_r(a), rb = find_r(b);
            if (ra != rb) parent[rb] = ra;
          };
          for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
            const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
            if (a < nv && b < nv && c < nv) { unite(a, b); unite(b, c); }
          }

          std::vector<uint32_t> root_to_id(nv, 0u);
          lb.comp_ids.resize(nv, 0u);
          lb.local_verts.reserve(nv);
          uint32_t next_local = 0u;
          const bool has_vm = (part.vertex_material.size() == nv);
          const bool is_hip_part = (part.name == "Muscles_HipThigh");
          for (size_t i = 0u; i < nv; ++i) {
            const uint32_t r = find_r(static_cast<uint32_t>(i));
            if (root_to_id[r] == 0u) root_to_id[r] = ++next_local;
            const uint32_t cid = root_to_id[r];
            lb.comp_ids[i] = cid;

            const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
            if (is_eyeball_vertex(vm) && !include_eyeballs) continue;
            if (!include_tendons && !is_eyeball_vertex(vm) && !is_auditable_muscle_vertex(vm)) continue;
            const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
            const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
            const uint32_t lvid = static_cast<uint32_t>(lb.local_verts.size());
            lb.local_verts.push_back({vp, vn, cid, static_cast<uint16_t>(pi), static_cast<uint32_t>(i), vm});
            if (is_hip_part && vm == kFascia) lb.local_fascia.push_back(lvid);
          }
          lb.local_comps = next_local;
        },
        1u);

    std::vector<uint32_t> comp_off(m_parts.size(), 0u);
    std::vector<size_t> vert_off(m_parts.size(), 0u);
    std::vector<size_t> fasc_off(m_parts.size(), 0u);
    uint32_t tot_comps = 0u;
    size_t tot_verts = 0u, tot_fasc = 0u;
    for (size_t mi = 0u; mi < m_parts.size(); ++mi) {
      comp_off[mi] = tot_comps;
      vert_off[mi] = tot_verts;
      fasc_off[mi] = tot_fasc;
      tot_comps += builds[mi].local_comps;
      tot_verts += builds[mi].local_verts.size();
      tot_fasc += builds[mi].local_fascia.size();
    }
    num_components = static_cast<size_t>(tot_comps);
    verts.resize(tot_verts);
    fascia_vids.resize(tot_fasc);

    bs::parallel_for(
        0u, m_parts.size(),
        [&](size_t mi) {
          const size_t pi = m_parts[mi];
          const uint32_t coff = comp_off[mi];
          const size_t voff = vert_off[mi];
          const size_t foff = fasc_off[mi];
          auto& lb = builds[mi];
          for (uint32_t& c : lb.comp_ids) c += coff;
          out_part_comp[pi] = std::move(lb.comp_ids);
          for (size_t k = 0u; k < lb.local_verts.size(); ++k) {
            MuscleCompVertex mv = lb.local_verts[k];
            mv.comp_id += coff;
            verts[voff + k] = mv;
          }
          for (size_t k = 0u; k < lb.local_fascia.size(); ++k) {
            fascia_vids[foff + k] = static_cast<uint32_t>(voff) + lb.local_fascia[k];
          }
        },
        1u);

    grid.build_from(verts.size(), cell, [&](size_t i) { return verts[i].pos; });
    if (!fascia_vids.empty()) {
      fascia_grid.build_from(fascia_vids.size(), cell, [&](size_t i) { return verts[fascia_vids[i]].pos; });
    }
  }

  bool nearest_other_comp(const Vec3& q, uint32_t my_comp, float max_r,
                          MuscleCompVertex& out_v, float& out_d,
                          int filter_fascia = 0) const {
    const bool use_fascia = (filter_fascia == 1);
    const FlatGrid3D& g = use_fascia ? fascia_grid : grid;
    if (g.empty()) return false;
    const int cx = static_cast<int>(std::floor(q.x * g.inv_cell)) - g.ox;
    const int cy = static_cast<int>(std::floor(q.y * g.inv_cell)) - g.oy;
    const int cz = static_cast<int>(std::floor(q.z * g.inv_cell)) - g.oz;
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r * g.inv_cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);

    auto scan_box = [&](int r_lo, int r_hi) {
      const int x0 = std::max(0, cx - r_hi), x1 = std::min(g.nx - 1, cx + r_hi);
      const int y0 = std::max(0, cy - r_hi), y1 = std::min(g.ny - 1, cy + r_hi);
      const int z0 = std::max(0, cz - r_hi), z1 = std::min(g.nz - 1, cz + r_hi);
      for (int iz = z0; iz <= z1; ++iz) {
        const int az = std::abs(iz - cz);
        const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(g.ny);
        for (int iy = y0; iy <= y1; ++iy) {
          const int ayz = std::max(az, std::abs(iy - cy));
          const size_t yz_off = (z_off + static_cast<size_t>(iy)) * static_cast<size_t>(g.nx);
          for (int ix = x0; ix <= x1; ++ix) {
            if (r_lo > 0 && std::max(ayz, std::abs(ix - cx)) < r_lo) continue;
            const size_t ci = yz_off + static_cast<size_t>(ix);
            const uint32_t beg = g.offsets[ci];
            const uint32_t end = g.offsets[ci + 1u];
            for (uint32_t k = beg; k < end; ++k) {
              const uint32_t vid = use_fascia ? fascia_vids[g.ids[k]] : g.ids[k];
              const auto& cand = verts[vid];
              if (cand.comp_id == my_comp) continue;
              if (filter_fascia == -1 && cand.vm == kFascia) continue;
              const Vec3 d = cand.pos - q;
              const float d2 = dot(d, d);
              if (d2 < best_d2) { best_d2 = d2; best_i = vid; }
            }
          }
        }
      }
    };

    // Exact hierarchical shell scan: 3x3x3 core first; mathematically prune outer shells when `best_d2 <= cell^2`!
    scan_box(0, 1);
    if (rad > 1 && best_d2 > g.cell * g.cell) {
      const int eff_rad = std::min(rad, static_cast<int>(std::ceil(std::sqrt(best_d2) * g.inv_cell)));
      if (eff_rad > 1) scan_box(2, eff_rad);
    }
    if (best_i == 0xFFFFFFFFu) return false;
    out_v = verts[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

}  // namespace

MuscleMuscleContactReport audit_muscle_muscle_interpenetration(
    const ProceduralSkeleton& skel, float overlap_tol_mm, bool emit_stderr_warnings) {
  MuscleMuscleContactReport rep{};
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp);
  rep.distinct_components = mhash.num_components;
  if (mhash.verts.empty()) return rep;

  const float tol_m = -std::max(0.0f, overlap_tol_mm) * 0.001f;
  constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
  std::vector<float> depths_mm;
  struct CompStat { uint16_t part_idx = 0u; size_t total = 0u, hits = 0u; float max_mm = 0.0f; Vec3 ctr{}; };
  std::vector<CompStat> cstats(mhash.num_components + 1u);

  const size_t nmv = mhash.verts.size();
  std::vector<uint8_t> hit_kind(nmv, 0u);  // 0=none, 1=fascia pierce, 2=opposing overlap
  std::vector<float> hit_depth(nmv, 0.0f);
  bs::parallel_for_range(
      0u, nmv,
      [&](size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
          const auto& mv = mhash.verts[idx];
          bool hit = false;
          float depth_mm = 0.0f;
          // A) Same-facing fascia piercing check
          if (mv.vm != kFascia && skel.parts[mv.part_idx].name == "Muscles_HipThigh") {
            MuscleCompVertex f_other{};
            float fd = 0.0f;
            if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.011f, f_other, fd, /*filter_fascia=*/1)) {
              const float nd = dot(mv.norm, f_other.norm);
              const float sd = dot(mv.pos - f_other.pos, f_other.norm);
              const float tang_d = length((mv.pos - f_other.pos) - f_other.norm * sd);
              if (nd > 0.62f && sd > 0.0016f && sd < 0.012f && tang_d < 0.0055f) {
                hit = true;
                depth_mm = sd * 1000.0f;
                hit_kind[idx] = 1u;
                hit_depth[idx] = depth_mm;
              }
            }
          }
          // B) Opposing-face & oblique-strap volumetric interpenetration check
          if (!hit) {
            MuscleCompVertex other{};
            float d = 0.0f;
            if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.010f, other, d)) {
              const bool is_fine_zone = (skel.parts[mv.part_idx].name == "Muscles_HeadNeck") ||
                                        (skel.parts[mv.part_idx].name == "Muscles_HipThigh" &&
                                         mv.pos.y < 0.94f && std::fabs(mv.pos.x) < 0.14f);
              const float nd_cap = is_fine_zone ? +0.10f : -0.15f;
              if (dot(mv.norm, other.norm) <= nd_cap) {
                const float sd = dot(mv.pos - other.pos, other.norm);
                const float eff_tol = is_fine_zone ? std::min(tol_m, -0.0014f) : tol_m;
                if (sd < eff_tol && sd > -0.010f) {
                  hit_kind[idx] = 2u;
                  hit_depth[idx] = (eff_tol - sd) * 1000.0f;
                }
              }
            }
          }
        }
      },
      256u);

  for (size_t idx = 0u; idx < nmv; ++idx) {
    const auto& mv = mhash.verts[idx];
    ++rep.total_audited_verts;
    auto& cs = cstats[mv.comp_id];
    cs.part_idx = mv.part_idx;
    ++cs.total;
    cs.ctr = cs.ctr + mv.pos;
    if (hit_kind[idx] != 0u) {
      if (hit_kind[idx] == 1u) ++rep.fascia_pierce_verts;
      const float depth_mm = hit_depth[idx];
      ++rep.interpenetrating_verts;
      ++cs.hits;
      cs.max_mm = std::max(cs.max_mm, depth_mm);
      depths_mm.push_back(depth_mm);
      if (depth_mm > rep.max_interpenetration_mm) {
        rep.max_interpenetration_mm = depth_mm;
        rep.worst_muscle_part = skel.parts[mv.part_idx].name;
      }
    }
  }
  for (size_t cid = 1u; cid < cstats.size(); ++cid) {
    const auto& cs = cstats[cid];
    if (cs.total < 24u) continue;
    const float pct = 100.0f * static_cast<float>(cs.hits) / static_cast<float>(cs.total);
    if (pct > rep.worst_component_overlap_pct) rep.worst_component_overlap_pct = pct;
    if (pct > 30.0f) {
      ++rep.flagged_components;
      if (emit_stderr_warnings) {
        const Vec3 c = cs.ctr * (1.0f / static_cast<float>(cs.total));
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: High localized muscle/fascia overlap in %s "
                     "(verts=%zu/%zu = %.1f%%, max=%.1fmm, ctr=[%.3f,%.3f,%.3f]m)\n",
                     skel.parts[cs.part_idx].name.c_str(), cs.hits, cs.total, pct, cs.max_mm, c.x, c.y, c.z);
      }
    }
  }
  if (!depths_mm.empty()) {
    std::sort(depths_mm.begin(), depths_mm.end());
    const size_t p99_i = std::min(depths_mm.size() - 1u, (depths_mm.size() * 99u) / 100u);
    rep.p99_interpenetration_mm = depths_mm[p99_i];
  }
  return rep;
}

size_t resolve_muscle_muscle_contacts(
    ProceduralSkeleton& skel, float target_gap_mm, int iterations) {
  const float gap_m = std::clamp(target_gap_mm, 0.0f, 3.0f) * 0.001f;
  constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
  size_t total_resolved = 0u;

  for (int it = 0; it < std::max(1, iterations); ++it) {
    std::vector<std::vector<uint32_t>> part_comp;
    MuscleContactHash mhash;
    mhash.build(skel, part_comp);
    if (mhash.verts.empty()) break;

    std::vector<std::vector<Vec3>> pushes(skel.parts.size());
    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      if (skel.parts[pi].name.rfind("Muscles_", 0) == 0) {
        pushes[pi].assign(skel.parts[pi].positions.size() / 3u, {0.0f, 0.0f, 0.0f});
      }
    }

    const size_t nmv = mhash.verts.size();
    struct FasciaLiftRec { uint16_t part_idx = 0u; uint32_t local_v = 0u; Vec3 lift{}; float lift_len = 0.0f; };
    std::vector<FasciaLiftRec> fascia_lifts(nmv);
    std::atomic<size_t> iter_hits_a{0u};
    bs::parallel_for_range(
        0u, nmv,
        [&](size_t b, size_t e) {
          size_t local_hits = 0u;
          for (size_t idx = b; idx < e; ++idx) {
            const auto& mv = mhash.verts[idx];
            // 1) Same-facing fascia drape solver
            if (mv.vm != kFascia && skel.parts[mv.part_idx].name == "Muscles_HipThigh") {
              MuscleCompVertex f_other{};
              float fd = 0.0f;
              if (mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.012f, f_other, fd, /*filter_fascia=*/1)) {
                const float nd = dot(mv.norm, f_other.norm);
                const float sd = dot(mv.pos - f_other.pos, f_other.norm);
                const float tang_d = length((mv.pos - f_other.pos) - f_other.norm * sd);
                if (nd > 0.55f && sd > 0.0003f && sd < 0.014f && tang_d < 0.0068f) {
                  const float tuck_m = std::min(0.0110f, 0.85f * (sd + 0.0016f));
                  const float lift_f = std::min(0.0085f, 0.55f * (sd + 0.0016f));
                  pushes[mv.part_idx][mv.local_v] = f_other.norm * (-tuck_m);
                  fascia_lifts[idx] = {f_other.part_idx, f_other.local_v, f_other.norm * lift_f, lift_f};
                  ++local_hits;
                  continue;
                }
              }
            }
            // 2) Symmetric opposing-face & oblique-strap fascial-plane separation
            MuscleCompVertex other{};
            float d = 0.0f;
            if (!mhash.nearest_other_comp(mv.pos, mv.comp_id, 0.010f, other, d)) continue;
            const bool is_fine_zone = (skel.parts[mv.part_idx].name == "Muscles_HeadNeck") ||
                                      (skel.parts[mv.part_idx].name == "Muscles_HipThigh" &&
                                       mv.pos.y < 0.94f && std::fabs(mv.pos.x) < 0.14f);
            const float nd_cap = is_fine_zone ? +0.10f : -0.15f;
            if (dot(mv.norm, other.norm) > nd_cap) continue;
            const float sd = dot(mv.pos - other.pos, other.norm);
            if (sd < gap_m && sd > -0.010f) {
              const float mag = std::min(0.0055f, 0.55f * (gap_m - sd));
              pushes[mv.part_idx][mv.local_v] = other.norm * mag;
              ++local_hits;
            }
          }
          if (local_hits > 0u) iter_hits_a.fetch_add(local_hits, std::memory_order_relaxed);
        },
        256u);
    for (const auto& fl : fascia_lifts) {
      if (fl.lift_len > 0.0f && length(pushes[fl.part_idx][fl.local_v]) < fl.lift_len) {
        pushes[fl.part_idx][fl.local_v] = fl.lift;
      }
    }
    const size_t iter_hits = iter_hits_a.load(std::memory_order_relaxed);
    if (iter_hits == 0u) break;
    total_resolved += iter_hits;

    std::vector<size_t> active_parts;
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      if (!pushes[pi].empty()) active_parts.push_back(pi);
    }
    bs::parallel_for(
        0u, active_parts.size(),
        [&](size_t ai) {
          const size_t pi = active_parts[ai];
          auto& part = skel.parts[pi];
          const size_t nv = pushes[pi].size();
          std::vector<uint32_t> adj_off, adj_nbr;
          build_vertex_adjacency_csr(nv, part.indices, adj_off, adj_nbr);
          auto& pvec = pushes[pi];
          for (int sp = 0; sp < 2; ++sp) {
            std::vector<Vec3> next_p = pvec;
            for (size_t i = 0u; i < nv; ++i) {
              const uint32_t ab = adj_off[i], ae = adj_off[i + 1u];
              if (ab == ae) continue;
              Vec3 avg{};
              for (uint32_t k = ab; k < ae; ++k) avg = avg + pvec[adj_nbr[k]];
              avg = avg * (1.0f / static_cast<float>(ae - ab));
              const float m_self = length(pvec[i]);
              if (m_self > 1e-6f) {
                const Vec3 bl = pvec[i] * 0.78f + avg * 0.22f;
                const float mb = length(bl);
                next_p[i] = (mb > 1e-6f && mb < m_self) ? (bl * (m_self / mb)) : bl;
              } else {
                next_p[i] = avg * 0.45f;
              }
            }
            pvec = std::move(next_p);
          }
          bool mod = false;
          for (size_t i = 0u; i < nv; ++i) {
            if (length(pvec[i]) > 1e-6f) {
              part.positions[i * 3u + 0u] += pvec[i].x;
              part.positions[i * 3u + 1u] += pvec[i].y;
              part.positions[i * 3u + 2u] += pvec[i].z;
              mod = true;
            }
          }
          if (mod) finalize_mesh_normals(part);
        },
        1u);
  }
  return total_resolved;
}

BilateralSymmetryReport audit_bilateral_symmetry(
    const ProceduralSkeleton& skel, float max_asym_mm, bool emit_stderr_warnings) {
  BilateralSymmetryReport rep{};
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp, /*include_tendons=*/true);
  if (mhash.verts.empty()) return rep;

  // Estimate live geometric sagittal midlines & anatomical bounds for Face and Perineum!
  float head_mid_x = 0.0f, head_min_y = 1.48f, head_cz = 0.0f;
  float pelv_mid_x = 0.0f, pelv_min_y = 1e9f;
  bool has_pl = false, has_pr = false;
  float pl_med_x = 0.0f, pr_med_x = 0.0f;
  struct PartBound {
    bool valid = false;
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f, minz = 1e9f, maxz = -1e9f;
    float head_mid_x = 0.0f;
  };
  std::vector<PartBound> pbounds(skel.parts.size());
  bs::parallel_for(
      0u, skel.parts.size(),
      [&](size_t pi) {
        const auto& p = skel.parts[pi];
        if (p.name != "Head" && p.name != "Pelvis_L" && p.name != "Pelvis_R") return;
        if (p.positions.empty()) return;
        const size_t nv = p.positions.size() / 3u;
        PartBound pb{};
        pb.valid = true;
        for (size_t i = 0u; i < nv; ++i) {
          const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
          pb.minx = std::min(pb.minx, x); pb.maxx = std::max(pb.maxx, x);
          pb.miny = std::min(pb.miny, y); pb.maxy = std::max(pb.maxy, y);
          pb.minz = std::min(pb.minz, z); pb.maxz = std::max(pb.maxz, z);
        }
        if (p.name == "Head") {
          const float cz = 0.5f * (pb.minz + pb.maxz);
          float ominx = 1e9f, omaxx = -1e9f;
          for (size_t i = 0u; i < nv; ++i) {
            const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
            if (z > cz + 0.025f && y > pb.miny + 0.25f * (pb.maxy - pb.miny) && y < pb.miny + 0.55f * (pb.maxy - pb.miny)) {
              ominx = std::min(ominx, x);
              omaxx = std::max(omaxx, x);
            }
          }
          pb.head_mid_x = (ominx < omaxx) ? (0.5f * (ominx + omaxx)) : (0.5f * (pb.minx + pb.maxx));
        }
        pbounds[pi] = pb;
      },
      1u);
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    if (!pbounds[pi].valid) continue;
    const auto& p = skel.parts[pi];
    const auto& pb = pbounds[pi];
    if (p.name == "Head") {
      head_min_y = pb.miny;
      head_cz = 0.5f * (pb.minz + pb.maxz);
      head_mid_x = pb.head_mid_x;
    } else if (p.name == "Pelvis_L") {
      pl_med_x = pb.minx; pelv_min_y = std::min(pelv_min_y, pb.miny); has_pl = true;
    } else if (p.name == "Pelvis_R") {
      pr_med_x = pb.maxx; pelv_min_y = std::min(pelv_min_y, pb.miny); has_pr = true;
    }
  }
  if (has_pl && has_pr) pelv_mid_x = 0.5f * (pl_med_x + pr_med_x);

  struct CompBox {
    uint16_t part_idx = 0u;
    size_t n = 0u;
    Vec3 ctr{}, bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::vector<CompBox> cbox(mhash.num_components + 1u);
  for (const auto& mv : mhash.verts) {
    auto& cb = cbox[mv.comp_id];
    cb.part_idx = mv.part_idx;
    ++cb.n;
    cb.ctr = cb.ctr + mv.pos;
    cb.bmin.x = std::min(cb.bmin.x, mv.pos.x); cb.bmax.x = std::max(cb.bmax.x, mv.pos.x);
    cb.bmin.y = std::min(cb.bmin.y, mv.pos.y); cb.bmax.y = std::max(cb.bmax.y, mv.pos.y);
    cb.bmin.z = std::min(cb.bmin.z, mv.pos.z); cb.bmax.z = std::max(cb.bmax.z, mv.pos.z);
  }
  for (size_t cid = 1u; cid < cbox.size(); ++cid) {
    if (cbox[cid].n > 0u) cbox[cid].ctr = cbox[cid].ctr * (1.0f / static_cast<float>(cbox[cid].n));
  }
  // Refine `head_mid_x` to exact bilateral OrbicularisOculi (verts==814) symmetry center if present
  {
    float o_lx = 0.0f, o_rx = 0.0f;
    bool got_l = false, got_r = false;
    for (size_t cid = 1u; cid < cbox.size(); ++cid) {
      const auto& cb = cbox[cid];
      if (cb.n == 814u && skel.parts[cb.part_idx].name == "Muscles_HeadNeck") {
        if (cb.ctr.x > head_mid_x) { o_lx = cb.ctr.x; got_l = true; }
        else { o_rx = cb.ctr.x; got_r = true; }
      }
    }
    if (got_l && got_r) head_mid_x = 0.5f * (o_lx + o_rx);
  }

  // Parallel deterministic audit of anterior facial mimetic (`Muscles_HeadNeck`) and superficial/deep perineal pairs!
  if (pelv_min_y > 1e8f) pelv_min_y = 0.82f;
  struct SymCheckOut {
    bool active = false;
    bool violation = false;
    uint16_t part_idx = 0u;
    size_t n = 0u;
    float c_mm = 0.0f;
    float s_mm = 0.0f;
    Vec3 ctr{};
  };
  std::vector<SymCheckOut> sym_out(cbox.size());
  bs::parallel_for(
      1u, cbox.size(),
      [&](size_t cid) {
        const auto& cb = cbox[cid];
        if (cb.n < 36u) return;
        const std::string& rn = skel.parts[cb.part_idx].name;
        const bool is_face = (rn == "Muscles_HeadNeck" && cb.ctr.z > head_cz + 0.048f && cb.ctr.y > head_min_y + 0.008f);
        const bool is_peri = (rn == "Muscles_HipThigh" && cb.n >= 300u &&
                              cb.ctr.y >= pelv_min_y - 0.025f && cb.ctr.y <= pelv_min_y + 0.055f &&
                              std::fabs(cb.ctr.x - pelv_mid_x) < 0.075f && cb.ctr.z < 0.018f);
        if (!is_face && !is_peri) return;
        const float mid_x = is_face ? head_mid_x : pelv_mid_x;
        if (cb.ctr.x <= mid_x + 0.010f) return;  // Evaluate each L/R pair once from the +X (Left) side

        const Vec3 mirror_c{2.0f * mid_x - cb.ctr.x, cb.ctr.y, cb.ctr.z};
        const Vec3 sp_a = cb.bmax - cb.bmin;
        float best_d = 1e9f;
        float best_span_d = 0.0f;
        bool found = false;
        for (size_t oid = 1u; oid < cbox.size(); ++oid) {
          const auto& ob = cbox[oid];
          if (oid == cid || ob.n == 0u || ob.part_idx != cb.part_idx) continue;
          if (ob.n < cb.n / 2u || ob.n > cb.n * 2u) continue;
          if (ob.ctr.x >= mid_x - 0.004f) continue;
          const float cd = length(ob.ctr - mirror_c);
          if (cd < best_d) {
            best_d = cd;
            const Vec3 sp_b = ob.bmax - ob.bmin;
            best_span_d = std::max(std::fabs(sp_a.y - sp_b.y), std::fabs(sp_a.z - sp_b.z));
            found = true;
          }
        }
        auto& out = sym_out[cid];
        out.active = true;
        out.part_idx = cb.part_idx;
        out.n = cb.n;
        out.ctr = cb.ctr;
        out.c_mm = found ? (best_d * 1000.0f) : 99.0f;
        out.s_mm = found ? (best_span_d * 1000.0f) : 99.0f;
        out.violation = (out.c_mm > max_asym_mm || out.s_mm > max_asym_mm * 1.4f);
      },
      1u);

  for (size_t cid = 1u; cid < sym_out.size(); ++cid) {
    const auto& out = sym_out[cid];
    if (!out.active) continue;
    ++rep.audited_paired_components;
    rep.max_centroid_asym_mm = std::max(rep.max_centroid_asym_mm, out.c_mm);
    rep.max_span_asym_mm = std::max(rep.max_span_asym_mm, out.s_mm);
    if (out.violation) {
      ++rep.asymmetric_components;
      const std::string& rn = skel.parts[out.part_idx].name;
      rep.violations.push_back({rn, out.n, out.c_mm, out.s_mm, {out.ctr.x, out.ctr.y, out.ctr.z}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Bilateral asymmetry in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, centroid_asym=%.1fmm, span_asym=%.1fmm)\n",
                     rn.c_str(), out.n, out.ctr.x, out.ctr.y, out.ctr.z, out.c_mm, out.s_mm);
      }
    }
  }
  return rep;
}

MeshTopologyAuditReport audit_mesh_manifold_topology(
    const ProceduralSkeleton& skel, bool emit_stderr_warnings) {
  MeshTopologyAuditReport rep{};
  std::vector<size_t> m_parts;
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    if (skel.parts[pi].name.rfind("Muscles_", 0) == 0) m_parts.push_back(pi);
  }
  std::vector<MeshTopologyAuditReport> part_reps(m_parts.size());
  bs::parallel_for(
      0u, m_parts.size(),
      [&](size_t mi) {
        const auto& part = skel.parts[m_parts[mi]];
        auto& pr = part_reps[mi];
        pr.total_parts = 1u;
        const size_t nv = part.positions.size() / 3u;
        const size_t nt = part.indices.size() / 3u;
        pr.total_verts = nv;
        pr.total_tris = nt;

        const bool has_nrm = (part.normals.size() == nv * 3u);
        for (size_t i = 0u; i < nv; ++i) {
          const float x = part.positions[i * 3u], y = part.positions[i * 3u + 1u], z = part.positions[i * 3u + 2u];
          if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) ++pr.non_finite_verts;
          if (has_nrm) {
            const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!std::isfinite(nl) || nl < 0.85f || nl > 1.15f) ++pr.bad_normal_verts;
          }
        }
        std::vector<uint64_t> edges;
        edges.reserve(nt * 3u);
        auto ekey = [](uint32_t a, uint32_t b) noexcept -> uint64_t {
          if (a > b) std::swap(a, b);
          return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
        };
        for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
          const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) { ++pr.out_of_bounds_indices; continue; }
          if (a == b || b == c || a == c) { ++pr.degenerate_tris; continue; }
          const Vec3 pa{part.positions[a * 3u], part.positions[a * 3u + 1u], part.positions[a * 3u + 2u]};
          const Vec3 pb{part.positions[b * 3u], part.positions[b * 3u + 1u], part.positions[b * 3u + 2u]};
          const Vec3 pc{part.positions[c * 3u], part.positions[c * 3u + 1u], part.positions[c * 3u + 2u]};
          if (0.5f * length(cross(pb - pa, pc - pa)) < 1e-11f) ++pr.degenerate_tris;
          edges.push_back(ekey(a, b));
          edges.push_back(ekey(b, c));
          edges.push_back(ekey(c, a));
        }
        std::sort(edges.begin(), edges.end());
        size_t i = 0u;
        while (i < edges.size()) {
          size_t j = i + 1u;
          while (j < edges.size() && edges[j] == edges[i]) ++j;
          if (j - i > 2u) ++pr.non_manifold_edges;
          i = j;
        }
      },
      1u);

  for (const auto& pr : part_reps) {
    rep.total_parts += pr.total_parts;
    rep.total_verts += pr.total_verts;
    rep.total_tris += pr.total_tris;
    rep.non_finite_verts += pr.non_finite_verts;
    rep.out_of_bounds_indices += pr.out_of_bounds_indices;
    rep.bad_normal_verts += pr.bad_normal_verts;
    rep.degenerate_tris += pr.degenerate_tris;
    rep.non_manifold_edges += pr.non_manifold_edges;
  }
  if (emit_stderr_warnings && (rep.non_finite_verts > 0u || rep.out_of_bounds_indices > 0u || rep.bad_normal_verts > 0u)) {
    std::fprintf(stderr,
                 "[bs_muscle_validator] WARNING: Topology issue (non_finite=%zu, oob=%zu, bad_nrm=%zu, deg=%zu, non_manif=%zu)\n",
                 rep.non_finite_verts, rep.out_of_bounds_indices, rep.bad_normal_verts,
                 rep.degenerate_tris, rep.non_manifold_edges);
  }
  return rep;
}

MuscleAttachmentAuditReport audit_muscle_attachments(
    const ProceduralSkeleton& skel,
    float max_endpoint_gap_mm,
    float max_head_float_mm,
    bool emit_stderr_warnings) {
  MuscleAttachmentAuditReport rep{};
  BoneCortexHash bhash;
  bhash.build(skel);
  std::vector<std::vector<uint32_t>> part_comp;
  MuscleContactHash mhash;
  mhash.build(skel, part_comp, /*include_tendons=*/true, /*include_eyeballs=*/true);
  if (mhash.verts.empty()) return rep;

  struct CompAccum {
    uint16_t part_idx = 0u;
    bool is_eyeball = false;
    std::vector<uint32_t> v_indices;
  };
  const size_t n_comps = mhash.num_components;
  std::vector<uint32_t> comp_counts(n_comps + 1u, 0u);
  for (const auto& mv : mhash.verts) ++comp_counts[mv.comp_id];
  std::vector<CompAccum> comps(n_comps + 1u);
  for (size_t cid = 1u; cid <= n_comps; ++cid) {
    if (comp_counts[cid] > 0u) {
      comps[cid].v_indices.reserve(comp_counts[cid]);
      ++rep.total_components;
    }
  }
  for (uint32_t vid = 0u; vid < static_cast<uint32_t>(mhash.verts.size()); ++vid) {
    const auto& mv = mhash.verts[vid];
    auto& acc = comps[mv.comp_id];
    acc.part_idx = mv.part_idx;
    if (is_eyeball_vertex(mv.vm)) acc.is_eyeball = true;
    acc.v_indices.push_back(vid);
  }

  struct CompAttachResult {
    bool active = false;
    bool is_head = false;
    bool non_finite = false;
    bool failed = false;
    bool is_anterior_face = false;
    float min_orig_mm = 0.0f;
    float min_ins_mm = 0.0f;
    float p50_mm = 0.0f;
    Vec3 ctr{};
    size_t vcount = 0u;
    uint16_t part_idx = 0u;
  };
  std::vector<CompAttachResult> results(n_comps + 1u);

  bs::parallel_for(
      1u, n_comps + 1u,
      [&](size_t ci) {
        const uint32_t cid = static_cast<uint32_t>(ci);
        const auto& acc = comps[ci];
        if (acc.v_indices.size() < 12u || acc.is_eyeball) return;
        auto& out = results[ci];
        out.active = true;
        out.part_idx = acc.part_idx;
        out.vcount = acc.v_indices.size();
        const std::string& rname = skel.parts[acc.part_idx].name;
        out.is_head = (rname == "Muscles_HeadNeck");

        Vec3 ctr{}, bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
        bool has_non_finite = false;
        for (uint32_t vid : acc.v_indices) {
          const Vec3& p = mhash.verts[vid].pos;
          if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            has_non_finite = true;
            continue;
          }
          ctr = ctr + p;
          bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
          bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
          bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
        if (has_non_finite) {
          out.non_finite = true;
          out.failed = true;
          out.min_orig_mm = 999.0f;
          out.min_ins_mm = 999.0f;
          out.p50_mm = 999.0f;
          return;
        }
        ctr = ctr * (1.0f / static_cast<float>(acc.v_indices.size()));
        out.ctr = ctr;

        double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
        for (uint32_t vid : acc.v_indices) {
          const Vec3 d = mhash.verts[vid].pos - ctr;
          cxx += d.x * d.x; cxy += d.x * d.y; cxz += d.x * d.z;
          cyy += d.y * d.y; cyz += d.y * d.z; czz += d.z * d.z;
        }
        const Vec3 sp = bmax - bmin;
        Vec3 axis = (sp.y >= sp.x && sp.y >= sp.z) ? Vec3{0.0f, 1.0f, 0.0f}
                                                   : ((sp.x >= sp.z) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f});
        for (int it = 0; it < 5; ++it) {
          const Vec3 nxt{
              static_cast<float>(cxx * axis.x + cxy * axis.y + cxz * axis.z),
              static_cast<float>(cxy * axis.x + cyy * axis.y + cyz * axis.z),
              static_cast<float>(cxz * axis.x + cyz * axis.y + czz * axis.z),
          };
          if (length(nxt) > 1e-10f) axis = normalize(nxt);
        }

        float t_min = 1e9f, t_max = -1e9f;
        for (uint32_t vid : acc.v_indices) {
          const float t = dot(mhash.verts[vid].pos - ctr, axis);
          t_min = std::min(t_min, t);
          t_max = std::max(t_max, t);
        }
        const float t_span = std::max(1e-4f, t_max - t_min);

        float min_orig_mm = 1e6f;
        float min_ins_mm = 1e6f;
        std::vector<float> all_supp_mm;
        all_supp_mm.reserve(acc.v_indices.size());

        const size_t stride = (acc.v_indices.size() > 600u) ? (acc.v_indices.size() / 400u) : 1u;
        for (size_t idx = 0; idx < acc.v_indices.size(); ++idx) {
          const uint32_t vid = acc.v_indices[idx];
          const auto& mv = mhash.verts[vid];
          const float u = (dot(mv.pos - ctr, axis) - t_min) / t_span;
          const bool is_end = (u <= 0.14f || u >= 0.86f);
          if (!is_end && (idx % stride) != 0u) continue;

          float best_m = 0.055f;
          BoneCortexSample bs{};
          float db = 0.0f;
          if (bhash.nearest_aligned(mv.pos, mv.norm, best_m, false, bs, db)) {
            best_m = std::min(best_m, db);
          }
          MuscleCompVertex other{};
          float dm = 0.0f;
          if (mhash.nearest_other_comp(mv.pos, cid, best_m, other, dm)) {
            best_m = std::min(best_m, dm);
          }
          const float d_mm = best_m * 1000.0f;
          if (u <= 0.14f) min_orig_mm = std::min(min_orig_mm, d_mm);
          if (u >= 0.86f) min_ins_mm  = std::min(min_ins_mm,  d_mm);
          all_supp_mm.push_back(d_mm);
        }

        float p50_mm = 0.0f;
        if (!all_supp_mm.empty()) {
          std::sort(all_supp_mm.begin(), all_supp_mm.end());
          p50_mm = all_supp_mm[all_supp_mm.size() / 2u];
        }

        out.is_anterior_face = (out.is_head && ctr.z > 0.015f);
        out.min_orig_mm = min_orig_mm;
        out.min_ins_mm = min_ins_mm;
        out.p50_mm = p50_mm;
        const float eff_end_tol = (out.is_anterior_face || acc.v_indices.size() >= 80u)
                                      ? std::max(max_endpoint_gap_mm, 4.8f)
                                      : std::max(max_endpoint_gap_mm, 12.0f);
        const bool end_fail = (min_orig_mm > eff_end_tol || min_ins_mm > eff_end_tol);
        const bool head_float_fail = (out.is_anterior_face && p50_mm > max_head_float_mm);
        out.failed = (end_fail || head_float_fail);
      },
      1u);

  for (const auto& r : results) {
    if (!r.active) continue;
    const std::string& rname = skel.parts[r.part_idx].name;
    if (r.non_finite) {
      ++rep.detached_components;
      if (r.is_head) ++rep.head_detached_components;
      rep.max_origin_gap_mm = 999.0f;
      rep.max_insertion_gap_mm = 999.0f;
      if (r.is_head) rep.max_head_p95_float_mm = 999.0f;
      rep.violations.push_back({rname, r.vcount, 999.0f, 999.0f, 999.0f, {0.0f, 0.0f, 0.0f}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] ERROR: Non-finite (NaN/Inf) vertex in %s (verts=%zu)!\n",
                     rname.c_str(), r.vcount);
      }
      continue;
    }
    rep.max_origin_gap_mm = std::max(rep.max_origin_gap_mm, r.min_orig_mm);
    rep.max_insertion_gap_mm = std::max(rep.max_insertion_gap_mm, r.min_ins_mm);
    if (r.is_anterior_face) rep.max_head_p95_float_mm = std::max(rep.max_head_p95_float_mm, r.p50_mm);
    if (r.failed) {
      ++rep.detached_components;
      if (r.is_head) ++rep.head_detached_components;
      rep.violations.push_back({
          rname, r.vcount, r.min_orig_mm, r.min_ins_mm, r.p50_mm, {r.ctr.x, r.ctr.y, r.ctr.z},
      });
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Detached/levitating component in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, orig_gap=%.1fmm, ins_gap=%.1fmm, p50_float=%.1fmm)\n",
                     rname.c_str(), r.vcount, r.ctr.x, r.ctr.y, r.ctr.z,
                     r.min_orig_mm, r.min_ins_mm, r.p50_mm);
      }
    }
  }
  return rep;
}
}  // namespace bs::anatomy
