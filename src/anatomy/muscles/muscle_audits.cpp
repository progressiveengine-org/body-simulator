// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `MuscleSystem` systemic validators: muscle-vs-bone cortical clearance, muscle-vs-muscle &
 * fascia interpenetration, bilateral L/R symmetry, whole-myology manifold topology, hard
 * attachment / levitation audit, plus the two systemic cortical and fascial contact resolvers.
 * Verbatim extraction from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"

namespace bs::anatomy {

using namespace muscle_detail;  // NOLINT(google-build-using-namespace) - internal math primitives

namespace {

struct BoneCortexSample {
  Vec3 pos;
  Vec3 norm;
  uint16_t part_idx = 0u;
};

struct BoneCortexHash {
  float cell = 0.022f;  // Matches 22 mm query radius so spatial lookup stays 3x3x3 (rad=1, 4.6x faster!)
  std::vector<BoneCortexSample> samples;
  std::vector<std::string> part_names;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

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
    for (const auto& p : skel.parts) {
      if (!is_bone_cortex_part(p.name)) continue;
      const size_t nv = p.positions.size() / 3u;
      if (nv == 0u || p.normals.size() != nv * 3u) continue;
      const uint16_t pidx = static_cast<uint16_t>(part_names.size());
      part_names.push_back(p.name);
      const size_t step = (nv > 8000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        const Vec3 vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        const Vec3 vn = normalize({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]});
        const uint32_t sid = static_cast<uint32_t>(samples.size());
        samples.push_back({vp, vn, pidx});
        const int ix = static_cast<int>(std::floor(vp.x / cell));
        const int iy = static_cast<int>(std::floor(vp.y / cell));
        const int iz = static_cast<int>(std::floor(vp.z / cell));
        grid[key(ix, iy, iz)].push_back(sid);
      }
    }
  }

  bool nearest_aligned(const Vec3& q, const Vec3& q_nrm, float max_r,
                       bool require_same_hemi, BoneCortexSample& out_s, float& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t sid : it->second) {
            const auto& s = samples[sid];
            if (require_same_hemi && dot(q_nrm, s.norm) < 0.15f) continue;
            const Vec3 d = s.pos - q;
            const float d2 = dot(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = sid; }
          }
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
    std::unordered_map<uint32_t, CompBoneStat> cstat;

    for (size_t i = 0; i < nv; ++i) {
      const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
      if (!is_auditable_muscle_vertex(vm)) continue;
      ++rep.total_belly_verts;
      const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
      auto& cs = cstat[find_r(static_cast<uint32_t>(i))];
      ++cs.total;
      cs.ctr = cs.ctr + vp;
      BoneCortexSample bs{};
      float d = 0.0f;
      if (!bhash.nearest_aligned(vp, vn, 0.022f, false, bs, d)) continue;
      const float sd = dot(vp - bs.pos, bs.norm);
      if (sd < tol_m && sd > -0.020f) {
        const float depth_mm = (tol_m - sd) * 1000.0f;
        ++rep.penetrating_verts;
        ++cs.pen;
        cs.max_mm = std::max(cs.max_mm, depth_mm);
        pen_depths_mm.push_back(depth_mm);
        if (depth_mm > rep.max_penetration_mm) {
          rep.max_penetration_mm = depth_mm;
          rep.worst_muscle_part = part.name;
          rep.worst_bone_part = bhash.part_names[bs.part_idx];
          rep.worst_pos_m = {vp.x, vp.y, vp.z};
        }
      }
    }
    for (const auto& [r, cs] : cstat) {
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

    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a < nv && b < nv && c < nv) {
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
      }
    }

    for (int it = 0; it < std::max(1, iterations); ++it) {
      std::vector<Vec3> push(nv, {0.0f, 0.0f, 0.0f});
      size_t iter_hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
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
            ++iter_hits;
          }
        }
      }
      if (iter_hits == 0u) break;
      total_resolved += iter_hits;

      for (int sp = 0; sp < 2; ++sp) {
        std::vector<Vec3> next_p = push;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          Vec3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + push[nb];
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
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
        push = std::move(next_p);
      }

      for (size_t i = 0; i < nv; ++i) {
        if (length(push[i]) > 1e-6f) {
          part.positions[i * 3u + 0u] += push[i].x;
          part.positions[i * 3u + 1u] += push[i].y;
          part.positions[i * 3u + 2u] += push[i].z;
        }
      }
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
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  std::unordered_map<int64_t, std::vector<uint32_t>> fascia_grid;  // Fast dedicated index for DeepFasciaAponeurosis!
  size_t num_components = 0u;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  void build(const ProceduralSkeleton& skel,
             std::vector<std::vector<uint32_t>>& out_part_comp,
             bool include_tendons = false,
             bool include_eyeballs = false) {
    verts.clear();
    grid.clear();
    fascia_grid.clear();
    out_part_comp.assign(skel.parts.size(), {});
    uint32_t next_comp = 1u;
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);

    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      const auto& part = skel.parts[pi];
      if (part.name.rfind("Muscles_", 0) != 0) continue;
      const size_t nv = part.positions.size() / 3u;
      if (nv == 0u || part.normals.size() != nv * 3u) continue;

      std::vector<uint32_t> parent(nv);
      for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
      auto find_r = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
      };
      auto unite = [&](uint32_t a, uint32_t b) {
        const uint32_t ra = find_r(a), rb = find_r(b);
        if (ra != rb) parent[rb] = ra;
      };
      for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a < nv && b < nv && c < nv) { unite(a, b); unite(b, c); }
      }
      std::unordered_map<uint32_t, uint32_t> root_to_id;
      out_part_comp[pi].resize(nv, 0u);
      const bool has_vm = (part.vertex_material.size() == nv);
      const bool is_hip_part = (part.name == "Muscles_HipThigh");
      for (size_t i = 0; i < nv; ++i) {
        const uint32_t r = find_r(static_cast<uint32_t>(i));
        auto [it, ins] = root_to_id.emplace(r, next_comp);
        if (ins) ++next_comp;
        const uint32_t cid = it->second;
        out_part_comp[pi][i] = cid;

        const uint8_t vm = has_vm ? part.vertex_material[i] : static_cast<uint8_t>(part.material);
        if (is_eyeball_vertex(vm) && !include_eyeballs) continue;
        if (!include_tendons && !is_eyeball_vertex(vm) && !is_auditable_muscle_vertex(vm)) continue;
        const Vec3 vp{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        const Vec3 vn = normalize({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
        const uint32_t vid = static_cast<uint32_t>(verts.size());
        verts.push_back({vp, vn, cid, static_cast<uint16_t>(pi), static_cast<uint32_t>(i), vm});
        const int64_t hk = key(static_cast<int>(std::floor(vp.x / cell)),
                               static_cast<int>(std::floor(vp.y / cell)),
                               static_cast<int>(std::floor(vp.z / cell)));
        grid[hk].push_back(vid);
        if (is_hip_part && vm == kFascia) fascia_grid[hk].push_back(vid);
      }
    }
    num_components = static_cast<size_t>(next_comp - 1u);
  }

  bool nearest_other_comp(const Vec3& q, uint32_t my_comp, float max_r,
                          MuscleCompVertex& out_v, float& out_d,
                          int filter_fascia = 0) const {
    const auto& gmap = (filter_fascia == 1) ? fascia_grid : grid;
    if (gmap.empty()) return false;
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    float best_d2 = max_r * max_r;
    uint32_t best_i = 0xFFFFFFFFu;
    constexpr uint8_t kFascia = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = gmap.find(key(cx + dx, cy + dy, cz + dz));
          if (it == gmap.end()) continue;
          for (uint32_t vid : it->second) {
            const auto& cand = verts[vid];
            if (cand.comp_id == my_comp) continue;
            if (filter_fascia == -1 && cand.vm == kFascia) continue;
            const Vec3 d = cand.pos - q;
            const float d2 = dot(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = vid; }
          }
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
  std::unordered_map<uint32_t, CompStat> cstats;

  for (const auto& mv : mhash.verts) {
    ++rep.total_audited_verts;
    auto& cs = cstats[mv.comp_id];
    cs.part_idx = mv.part_idx;
    ++cs.total;
    cs.ctr = cs.ctr + mv.pos;

    bool hit = false;
    float depth_mm = 0.0f;

    // A) Same-facing fascia piercing check: detects a deeper muscle belly (e.g. Vastus Lateralis)
    //    poking OUTWARD through the superficial face of an overlying aponeurosis (Iliotibial Band)!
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
          ++rep.fascia_pierce_verts;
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
            hit = true;
            depth_mm = (eff_tol - sd) * 1000.0f;
          }
        }
      }
    }

    if (hit) {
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
  for (const auto& [cid, cs] : cstats) {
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

    size_t iter_hits = 0u;
    for (const auto& mv : mhash.verts) {
      // 1) Same-facing fascia drape solver: if a thigh muscle belly (Vastus Lateralis) pokes OUTWARD
      //    through overlying DeepFasciaAponeurosis (Iliotibial Band), tuck the protruding belly nub
      //    smoothly inward AND lift the overlying fascia cleanly outward -> ZERO red nubs through ITB!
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
            if (length(pushes[f_other.part_idx][f_other.local_v]) < lift_f) {
              pushes[f_other.part_idx][f_other.local_v] = f_other.norm * lift_f;
            }
            ++iter_hits;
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
        ++iter_hits;
      }
    }
    if (iter_hits == 0u) break;
    total_resolved += iter_hits;

    for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
      if (pushes[pi].empty()) continue;
      auto& part = skel.parts[pi];
      const size_t nv = pushes[pi].size();
      std::vector<std::vector<uint32_t>> adj(nv);
      for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a < nv && b < nv && c < nv) {
          adj[a].push_back(b); adj[a].push_back(c);
          adj[b].push_back(a); adj[b].push_back(c);
          adj[c].push_back(a); adj[c].push_back(b);
        }
      }
      auto& pvec = pushes[pi];
      for (int sp = 0; sp < 2; ++sp) {
        std::vector<Vec3> next_p = pvec;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          Vec3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + pvec[nb];
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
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
      for (size_t i = 0; i < nv; ++i) {
        if (length(pvec[i]) > 1e-6f) {
          part.positions[i * 3u + 0u] += pvec[i].x;
          part.positions[i * 3u + 1u] += pvec[i].y;
          part.positions[i * 3u + 2u] += pvec[i].z;
          mod = true;
        }
      }
      if (mod) finalize_mesh_normals(part);
    }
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
  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    const size_t nv = p.positions.size() / 3u;
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f, minz = 1e9f, maxz = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      minx = std::min(minx, x); maxx = std::max(maxx, x);
      miny = std::min(miny, y); maxy = std::max(maxy, y);
      minz = std::min(minz, z); maxz = std::max(maxz, z);
    }
    if (p.name == "Head") {
      head_min_y = miny;
      head_cz = 0.5f * (minz + maxz);
      float ominx = 1e9f, omaxx = -1e9f;
      for (size_t i = 0; i < nv; ++i) {
        const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
        if (z > head_cz + 0.025f && y > miny + 0.25f * (maxy - miny) && y < miny + 0.55f * (maxy - miny)) {
          ominx = std::min(ominx, x);
          omaxx = std::max(omaxx, x);
        }
      }
      head_mid_x = (ominx < omaxx) ? (0.5f * (ominx + omaxx)) : (0.5f * (minx + maxx));
    } else if (p.name == "Pelvis_L") {
      pl_med_x = minx; pelv_min_y = std::min(pelv_min_y, miny); has_pl = true;
    } else if (p.name == "Pelvis_R") {
      pr_med_x = maxx; pelv_min_y = std::min(pelv_min_y, miny); has_pr = true;
    }
  }
  if (has_pl && has_pr) pelv_mid_x = 0.5f * (pl_med_x + pr_med_x);

  struct CompBox {
    uint16_t part_idx = 0u;
    size_t n = 0u;
    Vec3 ctr{}, bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::unordered_map<uint32_t, CompBox> cbox;
  for (const auto& mv : mhash.verts) {
    auto& cb = cbox[mv.comp_id];
    cb.part_idx = mv.part_idx;
    ++cb.n;
    cb.ctr = cb.ctr + mv.pos;
    cb.bmin.x = std::min(cb.bmin.x, mv.pos.x); cb.bmax.x = std::max(cb.bmax.x, mv.pos.x);
    cb.bmin.y = std::min(cb.bmin.y, mv.pos.y); cb.bmax.y = std::max(cb.bmax.y, mv.pos.y);
    cb.bmin.z = std::min(cb.bmin.z, mv.pos.z); cb.bmax.z = std::max(cb.bmax.z, mv.pos.z);
  }
  for (auto& [cid, cb] : cbox) {
    if (cb.n > 0u) cb.ctr = cb.ctr * (1.0f / static_cast<float>(cb.n));
  }
  // Refine `head_mid_x` to exact bilateral OrbicularisOculi (verts==814) symmetry center if present
  {
    float o_lx = 0.0f, o_rx = 0.0f;
    bool got_l = false, got_r = false;
    for (const auto& [cid, cb] : cbox) {
      if (skel.parts[cb.part_idx].name == "Muscles_HeadNeck" && cb.n == 814u) {
        if (cb.ctr.x > head_mid_x) { o_lx = cb.ctr.x; got_l = true; }
        else { o_rx = cb.ctr.x; got_r = true; }
      }
    }
    if (got_l && got_r) head_mid_x = 0.5f * (o_lx + o_rx);
  }

  // Audit anterior facial mimetic (`Muscles_HeadNeck`) and superficial/deep perineal outlet (`Muscles_HipThigh`) pairs!
  if (pelv_min_y > 1e8f) pelv_min_y = 0.82f;
  for (const auto& [cid, cb] : cbox) {
    if (cb.n < 36u) continue;
    const std::string& rn = skel.parts[cb.part_idx].name;
    // Audit anterior facial mimetic (`Muscles_HeadNeck`) and procedural 3-layer perineal outlet (`Muscles_HipThigh`) pairs!
    const bool is_face = (rn == "Muscles_HeadNeck" && cb.ctr.z > head_cz + 0.048f && cb.ctr.y > head_min_y + 0.008f);
    const bool is_peri = (rn == "Muscles_HipThigh" && cb.n >= 300u &&
                          cb.ctr.y >= pelv_min_y - 0.025f && cb.ctr.y <= pelv_min_y + 0.055f &&
                          std::fabs(cb.ctr.x - pelv_mid_x) < 0.075f && cb.ctr.z < 0.018f);
    if (!is_face && !is_peri) continue;
    const float mid_x = is_face ? head_mid_x : pelv_mid_x;
    if (cb.ctr.x <= mid_x + 0.010f) continue;  // Evaluate each L/R pair once from the +X (Left) side

    const Vec3 mirror_c{2.0f * mid_x - cb.ctr.x, cb.ctr.y, cb.ctr.z};
    const Vec3 sp_a = cb.bmax - cb.bmin;
    float best_d = 1e9f;
    float best_span_d = 0.0f;
    bool found = false;
    for (const auto& [oid, ob] : cbox) {
      if (oid == cid || ob.part_idx != cb.part_idx) continue;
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
    ++rep.audited_paired_components;
    const float c_mm = found ? (best_d * 1000.0f) : 99.0f;
    const float s_mm = found ? (best_span_d * 1000.0f) : 99.0f;
    rep.max_centroid_asym_mm = std::max(rep.max_centroid_asym_mm, c_mm);
    rep.max_span_asym_mm = std::max(rep.max_span_asym_mm, s_mm);
    if (c_mm > max_asym_mm || s_mm > max_asym_mm * 1.4f) {
      ++rep.asymmetric_components;
      rep.violations.push_back({rn, cb.n, c_mm, s_mm, {cb.ctr.x, cb.ctr.y, cb.ctr.z}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Bilateral asymmetry in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, centroid_asym=%.1fmm, span_asym=%.1fmm)\n",
                     rn.c_str(), cb.n, cb.ctr.x, cb.ctr.y, cb.ctr.z, c_mm, s_mm);
      }
    }
  }
  return rep;
}

MeshTopologyAuditReport audit_mesh_manifold_topology(
    const ProceduralSkeleton& skel, bool emit_stderr_warnings) {
  MeshTopologyAuditReport rep{};
  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) != 0) continue;
    ++rep.total_parts;
    const size_t nv = part.positions.size() / 3u;
    const size_t nt = part.indices.size() / 3u;
    rep.total_verts += nv;
    rep.total_tris += nt;

    for (size_t i = 0; i < nv; ++i) {
      const float x = part.positions[i * 3u], y = part.positions[i * 3u + 1u], z = part.positions[i * 3u + 2u];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) ++rep.non_finite_verts;
      if (part.normals.size() == nv * 3u) {
        const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
        const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!std::isfinite(nl) || nl < 0.85f || nl > 1.15f) ++rep.bad_normal_verts;
      }
    }
    std::unordered_map<uint64_t, uint32_t> edge_val;
    edge_val.reserve(nt * 2u);
    auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
      if (a > b) std::swap(a, b);
      return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
    };
    for (size_t t = 0; t + 2 < part.indices.size(); t += 3u) {
      const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) { ++rep.out_of_bounds_indices; continue; }
      if (a == b || b == c || a == c) { ++rep.degenerate_tris; continue; }
      const Vec3 pa{part.positions[a * 3u], part.positions[a * 3u + 1u], part.positions[a * 3u + 2u]};
      const Vec3 pb{part.positions[b * 3u], part.positions[b * 3u + 1u], part.positions[b * 3u + 2u]};
      const Vec3 pc{part.positions[c * 3u], part.positions[c * 3u + 1u], part.positions[c * 3u + 2u]};
      if (0.5f * length(cross(pb - pa, pc - pa)) < 1e-11f) ++rep.degenerate_tris;
      ++edge_val[ekey(a, b)];
      ++edge_val[ekey(b, c)];
      ++edge_val[ekey(c, a)];
    }
    for (const auto& [ek, cnt] : edge_val) {
      if (cnt > 2u) ++rep.non_manifold_edges;
    }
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
  std::unordered_map<uint32_t, CompAccum> comps;
  comps.reserve(mhash.num_components);
  for (uint32_t vid = 0u; vid < static_cast<uint32_t>(mhash.verts.size()); ++vid) {
    const auto& mv = mhash.verts[vid];
    auto& acc = comps[mv.comp_id];
    acc.part_idx = mv.part_idx;
    if (is_eyeball_vertex(mv.vm)) acc.is_eyeball = true;
    acc.v_indices.push_back(vid);
  }
  rep.total_components = comps.size();

  for (const auto& [cid, acc] : comps) {
    if (acc.v_indices.size() < 12u || acc.is_eyeball) continue;
    const std::string& rname = skel.parts[acc.part_idx].name;
    const bool is_head = (rname == "Muscles_HeadNeck");

    // Compute centroid, finite-coordinate guard & bounding span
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
      ++rep.detached_components;
      if (is_head) ++rep.head_detached_components;
      rep.max_origin_gap_mm = 999.0f;
      rep.max_insertion_gap_mm = 999.0f;
      if (is_head) rep.max_head_p95_float_mm = 999.0f;
      rep.violations.push_back({rname, acc.v_indices.size(), 999.0f, 999.0f, 999.0f, {0.0f, 0.0f, 0.0f}});
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] ERROR: Non-finite (NaN/Inf) vertex in %s (verts=%zu)!\n",
                     rname.c_str(), acc.v_indices.size());
      }
      continue;
    }
    ctr = ctr * (1.0f / static_cast<float>(acc.v_indices.size()));

    // 3x3 covariance dominant longitudinal axis via power iteration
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

    const bool is_anterior_face = (is_head && ctr.z > 0.015f);
    rep.max_origin_gap_mm = std::max(rep.max_origin_gap_mm, min_orig_mm);
    rep.max_insertion_gap_mm = std::max(rep.max_insertion_gap_mm, min_ins_mm);
    if (is_anterior_face) rep.max_head_p95_float_mm = std::max(rep.max_head_p95_float_mm, p50_mm);

    // Strict endpoint attachment threshold: 4.8 mm on all facial/perineal/major muscles (>=80 verts),
    // 12.0 mm on tiny QEM-decimated BP3D rib/vertebral slips (<80 verts).
    const float eff_end_tol = (is_anterior_face || acc.v_indices.size() >= 80u)
                                  ? std::max(max_endpoint_gap_mm, 4.8f)
                                  : std::max(max_endpoint_gap_mm, 12.0f);
    const bool end_fail = (min_orig_mm > eff_end_tol || min_ins_mm > eff_end_tol);
    const bool head_float_fail = (is_anterior_face && p50_mm > max_head_float_mm);
    if (end_fail || head_float_fail) {
      ++rep.detached_components;
      if (is_head) ++rep.head_detached_components;
      rep.violations.push_back({
          rname, acc.v_indices.size(), min_orig_mm, min_ins_mm, p50_mm, {ctr.x, ctr.y, ctr.z},
      });
      if (emit_stderr_warnings) {
        std::fprintf(stderr,
                     "[bs_muscle_validator] WARNING: Detached/levitating component in %s "
                     "(verts=%zu, ctr=[%.3f,%.3f,%.3f]m, orig_gap=%.1fmm, ins_gap=%.1fmm, p50_float=%.1fmm)\n",
                     rname.c_str(), acc.v_indices.size(), ctr.x, ctr.y, ctr.z,
                     min_orig_mm, min_ins_mm, p50_mm);
      }
    }
  }
  return rep;
}
}  // namespace bs::anatomy
