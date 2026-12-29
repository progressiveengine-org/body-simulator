// SPDX-License-Identifier: AGPL-3.0-only
/**
 * SOTA Automated Clothing Surface Realism Validator (`bs_anatomy`, C++26).
 *
 * Audits draped multi-layer clothing shells (`Clothing_BaseLayer`, `Clothing_LowerLayer`,
 * `Clothing_OuterLayer`) for unphysical origami crumples, folded/inverted triangles,
 * extreme dihedral paper-fins, and single-vertex tent spikes so awful cloth artifacts
 * cannot silently slip into renders or CI builds.
 */
#include "anatomy/anatomy_realism_validator.h"
#include "anatomy/clothing/cloth_xpbd_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace bs::anatomy {

namespace {

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(dot3(a, a)); }

inline bool is_textile_mat(uint8_t m_raw) noexcept {
  const auto m = static_cast<BoneMaterialKind>(m_raw);
  return m == BoneMaterialKind::ClothLayer0Cotton ||
         m == BoneMaterialKind::ClothLayer0Heavy ||
         m == BoneMaterialKind::ClothLayer1Shirt ||
         m == BoneMaterialKind::ClothLayer1Knit ||
         m == BoneMaterialKind::ClothLayer2Trousers ||
         m == BoneMaterialKind::ClothLayer3Accent;
}

inline uint64_t make_edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

void push_cloth_issue(
    ClothingRealismReport& rep,
    RealismSeverity sev,
    const std::string& zone,
    const std::string& msg,
    float measured,
    float limit,
    const char* units,
    const V3& pos) {
  RealismIssue iss{};
  iss.kind = RealismIssueKind::ClothingSurfaceDefect;
  iss.severity = sev;
  iss.zone_name = zone;
  iss.message = msg;
  iss.measured_value = measured;
  iss.limit_value = limit;
  iss.units = units;
  iss.worst_pos_m = {pos.x, pos.y, pos.z};
  rep.issues.push_back(std::move(iss));
  if (sev == RealismSeverity::Error) {
    ++rep.error_count;
    rep.valid_clothing = false;
  } else if (sev == RealismSeverity::Warning) {
    ++rep.warning_count;
  }
}

}  // namespace

ClothingRealismReport audit_clothing_realism(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::string& context_label,
    bool emit_console_report) {
  ClothingRealismReport rep{};
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  // Minimum edge length isolating main draped cloth shell faces from 0.2-2.0 mm rolled hem bevels & buttons.
  const float min_shell_edge = 0.0028f * h_scale;
  constexpr float kRad2Deg = 57.2957795f;

  size_t total_shell_edges = 0u;
  size_t total_shell_faces = 0u;
  size_t total_crumple_65 = 0u;
  size_t total_extreme_110 = 0u;
  V3 worst_crumple_p{};
  V3 worst_spike_p{};
  V3 worst_inv_p{};
  float max_dih_deg = 0.0f;

  for (const auto& part : skel.parts) {
    if (part.name != "Clothing_BaseLayer" &&
        part.name != "Clothing_LowerLayer" &&
        part.name != "Clothing_OuterLayer") {
      continue;
    }
    const size_t nv = part.positions.size() / 3u;
    const size_t nt = part.indices.size() / 3u;
    if (nv < 12u || nt < 12u) continue;
    ++rep.layers_audited;

    std::vector<V3> pos(nv);
    for (size_t i = 0u; i < nv; ++i) {
      pos[i] = {part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      if (!std::isfinite(pos[i].x) || !std::isfinite(pos[i].y) || !std::isfinite(pos[i].z)) {
        ++rep.non_finite_verts;
      }
    }

    const bool has_vm = (part.vertex_material.size() == nv);
    const uint8_t def_m = static_cast<uint8_t>(part.material);
    const auto part_cls = cloth_xpbd_detail::classify_cloth_components(part, h_scale);

    // Filter strictly to single-sheet draped cloth shells (excludes watertight pockets, collars, lapels, buttons & cuffs).
    struct ShellTri {
      uint32_t a = 0u, b = 0u, c = 0u;
      V3 n{0.0f, 1.0f, 0.0f};
      V3 ctr{};
    };
    std::vector<ShellTri> stris;
    stris.reserve(nt);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = part.indices[t * 3u];
      const uint32_t b = part.indices[t * 3u + 1u];
      const uint32_t c = part.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (!part_cls.vert_is_shell[a] || !part_cls.vert_is_shell[b] || !part_cls.vert_is_shell[c]) continue;
      const uint8_t vm = has_vm ? part.vertex_material[a] : def_m;
      if (!is_textile_mat(vm)) continue;
      const V3 fn = cross3(pos[b] - pos[a], pos[c] - pos[a]);
      const float fl = len3(fn);
      if (fl < 1e-10f) continue;
      stris.push_back(ShellTri{a, b, c, fn * (1.0f / fl), (pos[a] + pos[b] + pos[c]) * (1.0f / 3.0f)});
    }
    if (stris.size() < 24u) continue;
    (void)min_shell_edge;

    // Build interior manifold edge map over main shell triangles
    struct EdgeRec {
      uint32_t t0 = 0xFFFFFFFFu;
      uint32_t t1 = 0xFFFFFFFFu;
      uint32_t u = 0u;
      uint32_t v = 0u;
      uint8_t cnt = 0u;
    };
    std::unordered_map<uint64_t, EdgeRec> emap;
    emap.reserve(stris.size() * 2u);
    std::vector<std::vector<uint32_t>> v_adj(nv);
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(stris.size()); ++ti) {
      const uint32_t tv[3] = {stris[ti].a, stris[ti].b, stris[ti].c};
      v_adj[tv[0]].push_back(tv[1]); v_adj[tv[0]].push_back(tv[2]);
      v_adj[tv[1]].push_back(tv[0]); v_adj[tv[1]].push_back(tv[2]);
      v_adj[tv[2]].push_back(tv[0]); v_adj[tv[2]].push_back(tv[1]);
      for (int e = 0; e < 3; ++e) {
        const uint32_t u = tv[e], v = tv[(e + 1) % 3];
        auto& er = emap[make_edge_key(u, v)];
        if (er.cnt == 0u) { er.t0 = ti; er.u = u; er.v = v; er.cnt = 1u; }
        else if (er.cnt == 1u) { er.t1 = ti; er.cnt = 2u; }
        else { er.cnt = 3u; }
      }
    }

    std::vector<uint8_t> is_bnd_v(nv, 0u);
    std::vector<V3> tri_nb_n(stris.size(), {0.0f, 0.0f, 0.0f});
    std::vector<uint8_t> tri_nb_cnt(stris.size(), 0u);
    size_t l_edges = 0u, l_c65 = 0u, l_c110 = 0u, l_inv = 0u;
    float l_spk = 0.0f, l_spk_maxe = 0.0f;
    V3 l_spk_p{};

    for (const auto& [ek, er] : emap) {
      (void)ek;
      if (er.cnt == 1u) {
        is_bnd_v[er.u] = 1u;
        is_bnd_v[er.v] = 1u;
        continue;
      }
      if (er.cnt != 2u) continue;
      ++total_shell_edges;
      ++l_edges;
      const V3& n0 = stris[er.t0].n;
      const V3& n1 = stris[er.t1].n;
      tri_nb_n[er.t0] = tri_nb_n[er.t0] + n1; ++tri_nb_cnt[er.t0];
      tri_nb_n[er.t1] = tri_nb_n[er.t1] + n0; ++tri_nb_cnt[er.t1];

      const float d = std::clamp(dot3(n0, n1), -1.0f, 1.0f);
      const float dih_deg = std::acos(d) * kRad2Deg;
      if (dih_deg > max_dih_deg) {
        max_dih_deg = dih_deg;
        worst_crumple_p = (pos[er.u] + pos[er.v]) * 0.5f;
      }
      if (dih_deg > 65.0f) {
        ++total_crumple_65; ++l_c65;
        if (dih_deg > 110.0f) { ++total_extreme_110; ++l_c110; }
      }
    }

    // Detect folded/inverted shell triangles whose normal flips opposite all interior adjacent faces!
    for (size_t ti = 0u; ti < stris.size(); ++ti) {
      if (tri_nb_cnt[ti] < 2u) continue;
      ++total_shell_faces;
      const float nl = len3(tri_nb_n[ti]);
      if (nl < 1e-6f) continue;
      const V3 avg_n = tri_nb_n[ti] * (1.0f / nl);
      if (dot3(stris[ti].n, avg_n) < -0.25f) {
        ++rep.inverted_triangles;
        ++l_inv;
        worst_inv_p = stris[ti].ctr;
      }
    }

    // Detect sharp single-vertex cloth tent-spikes on interior vertices (`deg >= 4`, non-boundary)
    for (size_t i = 0u; i < nv; ++i) {
      if (is_bnd_v[i] || v_adj[i].empty()) continue;
      std::sort(v_adj[i].begin(), v_adj[i].end());
      v_adj[i].erase(std::unique(v_adj[i].begin(), v_adj[i].end()), v_adj[i].end());
      if (v_adj[i].size() < 4u) continue;
      V3 avg{};
      float max_el = 0.0f;
      for (uint32_t nb : v_adj[i]) {
        avg = avg + pos[nb];
        max_el = std::max(max_el, len3(pos[nb] - pos[i]) * 1000.0f / h_scale);
      }
      avg = avg * (1.0f / static_cast<float>(v_adj[i].size()));
      const float spk_mm = len3(pos[i] - avg) * 1000.0f / h_scale;
      if (spk_mm > l_spk) { l_spk = spk_mm; l_spk_maxe = max_el; l_spk_p = pos[i]; }
      if (spk_mm > rep.max_cloth_spike_mm) {
        rep.max_cloth_spike_mm = spk_mm;
        worst_spike_p = pos[i];
      }
    }
    if (emit_console_report && l_edges > 0u) {
      std::printf("  [LAYER %s] tris=%zu dih>65=%.2f%% dih>110=%.2f%% inv=%zu spike=%.2fmm(maxE=%.1fmm)@[%.3f,%.3f,%.3f]\n",
                  part.name.c_str(), stris.size(),
                  100.0f * static_cast<float>(l_c65) / static_cast<float>(l_edges),
                  100.0f * static_cast<float>(l_c110) / static_cast<float>(l_edges),
                  l_inv, l_spk, l_spk_maxe, l_spk_p.x, l_spk_p.y, l_spk_p.z);
    }
  }

  rep.max_shell_dihedral_deg = max_dih_deg;
  rep.crumple_edge_pct = (total_shell_edges > 0u)
                             ? (100.0f * static_cast<float>(total_crumple_65) / static_cast<float>(total_shell_edges))
                             : 0.0f;
  rep.extreme_crumple_110_pct =
      (total_shell_edges > 0u)
          ? (100.0f * static_cast<float>(total_extreme_110) / static_cast<float>(total_shell_edges))
          : 0.0f;
  const float inv_pct = (total_shell_faces > 0u)
                            ? (100.0f * static_cast<float>(rep.inverted_triangles) / static_cast<float>(total_shell_faces))
                            : 0.0f;

  // Apply physical cloth realism gates
  if (rep.non_finite_verts > 0u) {
    push_cloth_issue(rep, RealismSeverity::Error, "Clothing",
                     "Non-finite NaN/Inf clothing shell vertices detected",
                     static_cast<float>(rep.non_finite_verts), 0.0f, "verts", {});
  }
  if (rep.crumple_edge_pct > 3.5f) {
    push_cloth_issue(rep, RealismSeverity::Error, "ClothingShell",
                     "Excessive sharp origami crumple folds (>65 deg interior cloth dihedral)",
                     rep.crumple_edge_pct, 3.5f, "%", worst_crumple_p);
  }
  if (rep.extreme_crumple_110_pct > 0.65f) {
    push_cloth_issue(rep, RealismSeverity::Error, "ClothingShell",
                     "Extreme paper-fin folded edges (>110 deg interior cloth dihedral)",
                     rep.extreme_crumple_110_pct, 0.65f, "%", worst_crumple_p);
  }
  if (rep.inverted_triangles > 18u && inv_pct > 0.35f) {
    push_cloth_issue(rep, RealismSeverity::Error, "ClothingShell",
                     "Inverted / self-folded cloth shell triangles detected",
                     inv_pct, 0.35f, "%", worst_inv_p);
  }
  if (rep.max_cloth_spike_mm > 9.5f) {
    push_cloth_issue(rep, RealismSeverity::Error, "ClothingShell",
                     "Unphysical single-vertex cloth tent-spike (>9.5 mm 1-ring Laplacian)",
                     rep.max_cloth_spike_mm, 9.5f, "mm", worst_spike_p);
  }

  float pen = 0.0f;
  pen += std::max(0.0f, rep.crumple_edge_pct - 1.5f) * 8.0f;
  pen += std::max(0.0f, rep.extreme_crumple_110_pct - 0.15f) * 24.0f;
  pen += std::max(0.0f, inv_pct - 0.10f) * 30.0f;
  pen += std::max(0.0f, rep.max_cloth_spike_mm - 6.0f) * 6.0f;
  if (rep.non_finite_verts > 0u) pen = 100.0f;
  rep.clothing_score_0_100 = std::clamp(100.0f - pen, 0.0f, 100.0f);

  if (emit_console_report && rep.layers_audited > 0u) {
    std::printf("[CLOTH REALISM %s] score=%.1f/100 %s layers=%zu dih>65=%.2f%% dih>110=%.2f%% maxDih=%.1fdeg inv=%zu spike=%.2fmm errs=%zu\n",
                context_label.c_str(), rep.clothing_score_0_100,
                rep.valid_clothing ? "PASS" : "FAIL",
                rep.layers_audited, rep.crumple_edge_pct, rep.extreme_crumple_110_pct,
                rep.max_shell_dihedral_deg, rep.inverted_triangles, rep.max_cloth_spike_mm,
                rep.error_count);
    for (const auto& iss : rep.issues) {
      std::printf("  [%s] %s: %s (%.2f > %.2f %s @ [%.3f,%.3f,%.3f])\n",
                  iss.severity == RealismSeverity::Error ? "ERR" : "WARN",
                  iss.zone_name.c_str(), iss.message.c_str(),
                  iss.measured_value, iss.limit_value, iss.units.c_str(),
                  iss.worst_pos_m[0], iss.worst_pos_m[1], iss.worst_pos_m[2]);
    }
  }
  return rep;
}

}  // namespace bs::anatomy
