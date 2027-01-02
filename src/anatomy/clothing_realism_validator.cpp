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
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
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

template <typename T, typename BlockFn, typename MergeFn>
T parallel_reduce_blocks(size_t n, size_t bsz, T init, BlockFn&& fn, MergeFn&& merge) {
  if (n == 0u) return init;
  const size_t nb = (n + bsz - 1u) / bsz;
  if (nb <= 1u || bs::default_num_threads() <= 1u) {
    fn(0u, n, init);
    return init;
  }
  std::vector<T> parts(nb, init);
  bs::parallel_for(0u, nb, [&](size_t bi) {
    fn(bi * bsz, std::min(n, (bi + 1u) * bsz), parts[bi]);
  }, 1u);
  for (const T& p : parts) merge(init, p);
  return init;
}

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
    rep.non_finite_verts += parallel_reduce_blocks(
        nv, 2048u, size_t{0u},
        [&](size_t beg, size_t end, size_t& nf) {
          for (size_t i = beg; i < end; ++i) {
            const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
            pos[i] = p;
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) ++nf;
          }
        },
        [](size_t& a, size_t b) { a += b; });

    const bool has_vm = (part.vertex_material.size() == nv);
    const uint8_t def_m = static_cast<uint8_t>(part.material);
    const auto part_cls = cloth_xpbd_detail::classify_cloth_components(part, h_scale);

    // Filter strictly to single-sheet draped cloth shells (excludes watertight pockets, collars, lapels, buttons & cuffs).
    struct ShellTri {
      uint32_t a = 0u, b = 0u, c = 0u;
      V3 n{0.0f, 1.0f, 0.0f};
      V3 ctr{};
    };
    std::vector<ShellTri> raw_tris(nt);
    std::vector<uint8_t> tri_ok(nt, 0u);
    bs::parallel_for_range(0u, nt, [&](size_t beg, size_t end) {
      for (size_t t = beg; t < end; ++t) {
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
        raw_tris[t] = ShellTri{a, b, c, fn * (1.0f / fl), (pos[a] + pos[b] + pos[c]) * (1.0f / 3.0f)};
        tri_ok[t] = 1u;
      }
    }, 1024u);

    std::vector<ShellTri> stris;
    stris.reserve(nt);
    for (size_t t = 0u; t < nt; ++t) {
      if (tri_ok[t]) stris.push_back(raw_tris[t]);
    }
    if (stris.size() < 24u) continue;
    (void)min_shell_edge;

    // Build sorted half-edges in parallel -> deterministic flat manifold edges + deduplicated CSR vertex adjacency.
    struct HalfEdge { uint64_t ek; uint32_t tri; };
    struct ManifoldEdge { uint32_t t0, t1, u, v; };
    const size_t nst = stris.size();
    std::vector<HalfEdge> hedges(nst * 3u);
    bs::parallel_for_range(0u, nst, [&](size_t beg, size_t end) {
      for (size_t ti = beg; ti < end; ++ti) {
        const auto& st = stris[ti];
        const uint32_t t32 = static_cast<uint32_t>(ti);
        hedges[ti * 3u + 0u] = {make_edge_key(st.a, st.b), t32};
        hedges[ti * 3u + 1u] = {make_edge_key(st.b, st.c), t32};
        hedges[ti * 3u + 2u] = {make_edge_key(st.c, st.a), t32};
      }
    }, 1024u);
    std::sort(hedges.begin(), hedges.end(), [](const HalfEdge& x, const HalfEdge& y) {
      return (x.ek != y.ek) ? (x.ek < y.ek) : (x.tri < y.tri);
    });

    std::vector<uint8_t> is_bnd_v(nv, 0u);
    std::vector<V3> tri_nb_n(nst, {0.0f, 0.0f, 0.0f});
    std::vector<uint8_t> tri_nb_cnt(nst, 0u);
    std::vector<ManifoldEdge> medges;
    medges.reserve(nst * 3u / 2u);
    std::vector<uint32_t> v_deg(nv + 1u, 0u);
    std::vector<uint64_t> uniq_ek;
    uniq_ek.reserve(nst * 3u / 2u);

    for (size_t i = 0u; i < hedges.size();) {
      size_t j = i + 1u;
      while (j < hedges.size() && hedges[j].ek == hedges[i].ek) ++j;
      const uint64_t ek = hedges[i].ek;
      const uint32_t u = static_cast<uint32_t>(ek >> 32u);
      const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
      uniq_ek.push_back(ek);
      ++v_deg[u + 1u];
      ++v_deg[v + 1u];
      const size_t cnt = j - i;
      if (cnt == 1u) {
        is_bnd_v[u] = 1u;
        is_bnd_v[v] = 1u;
      } else if (cnt == 2u) {
        const uint32_t t0 = hedges[i].tri, t1 = hedges[i + 1u].tri;
        medges.push_back({t0, t1, u, v});
        tri_nb_n[t0] = tri_nb_n[t0] + stris[t1].n; ++tri_nb_cnt[t0];
        tri_nb_n[t1] = tri_nb_n[t1] + stris[t0].n; ++tri_nb_cnt[t1];
      }
      i = j;
    }

    for (size_t i = 0u; i < nv; ++i) v_deg[i + 1u] += v_deg[i];
    std::vector<uint32_t> v_nbr(v_deg[nv]);
    std::vector<uint32_t> v_cur(v_deg.begin(), v_deg.begin() + static_cast<ptrdiff_t>(nv));
    for (uint64_t ek : uniq_ek) {
      const uint32_t u = static_cast<uint32_t>(ek >> 32u);
      const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
      v_nbr[v_cur[u]++] = v;
      v_nbr[v_cur[v]++] = u;
    }

    // Parallel interior dihedral fold scan with exact deterministic reduction
    struct DihAcc {
      size_t c65 = 0u, c110 = 0u;
      float max_dih = 0.0f;
      V3 worst_p{};
    };
    const size_t l_edges = medges.size();
    total_shell_edges += l_edges;
    const DihAcc dih_res = parallel_reduce_blocks(
        l_edges, 2048u, DihAcc{},
        [&](size_t beg, size_t end, DihAcc& acc) {
          for (size_t ei = beg; ei < end; ++ei) {
            const auto& me = medges[ei];
            const float d = std::clamp(dot3(stris[me.t0].n, stris[me.t1].n), -1.0f, 1.0f);
            const float dih_deg = std::acos(d) * kRad2Deg;
            if (dih_deg > acc.max_dih) {
              acc.max_dih = dih_deg;
              acc.worst_p = (pos[me.u] + pos[me.v]) * 0.5f;
            }
            if (dih_deg > 65.0f) {
              ++acc.c65;
              if (dih_deg > 110.0f) ++acc.c110;
            }
          }
        },
        [](DihAcc& a, const DihAcc& b) {
          a.c65 += b.c65;
          a.c110 += b.c110;
          if (b.max_dih > a.max_dih) { a.max_dih = b.max_dih; a.worst_p = b.worst_p; }
        });
    const size_t l_c65 = dih_res.c65, l_c110 = dih_res.c110;
    total_crumple_65 += l_c65;
    total_extreme_110 += l_c110;
    if (dih_res.max_dih > max_dih_deg) {
      max_dih_deg = dih_res.max_dih;
      worst_crumple_p = dih_res.worst_p;
    }

    // Parallel detection of folded/inverted shell triangles whose normal flips opposite all interior adjacent faces!
    struct InvAcc {
      size_t faces = 0u, inv = 0u;
      V3 last_p{};
    };
    const InvAcc inv_res = parallel_reduce_blocks(
        nst, 2048u, InvAcc{},
        [&](size_t beg, size_t end, InvAcc& acc) {
          for (size_t ti = beg; ti < end; ++ti) {
            if (tri_nb_cnt[ti] < 2u) continue;
            ++acc.faces;
            const float nl = len3(tri_nb_n[ti]);
            if (nl < 1e-6f) continue;
            const V3 avg_n = tri_nb_n[ti] * (1.0f / nl);
            if (dot3(stris[ti].n, avg_n) < -0.25f) {
              ++acc.inv;
              acc.last_p = stris[ti].ctr;
            }
          }
        },
        [](InvAcc& a, const InvAcc& b) {
          a.faces += b.faces;
          if (b.inv > 0u) { a.inv += b.inv; a.last_p = b.last_p; }
        });
    total_shell_faces += inv_res.faces;
    const size_t l_inv = inv_res.inv;
    if (l_inv > 0u) {
      rep.inverted_triangles += l_inv;
      worst_inv_p = inv_res.last_p;
    }

    // Parallel detection of sharp single-vertex cloth tent-spikes on interior vertices (`deg >= 4`, non-boundary)
    struct SpkAcc {
      float spk = 0.0f, maxe = 0.0f;
      V3 pos{};
    };
    const SpkAcc spk_res = parallel_reduce_blocks(
        nv, 1024u, SpkAcc{},
        [&](size_t beg, size_t end, SpkAcc& acc) {
          const float scale_mm = 1000.0f / h_scale;
          for (size_t i = beg; i < end; ++i) {
            if (is_bnd_v[i]) continue;
            const uint32_t nb0 = v_deg[i], nb1 = v_deg[i + 1u];
            const uint32_t deg = nb1 - nb0;
            if (deg < 4u) continue;
            V3 avg{};
            float max_el = 0.0f;
            for (uint32_t k = nb0; k < nb1; ++k) {
              const uint32_t nb = v_nbr[k];
              avg = avg + pos[nb];
              max_el = std::max(max_el, len3(pos[nb] - pos[i]) * scale_mm);
            }
            avg = avg * (1.0f / static_cast<float>(deg));
            const float spk_mm = len3(pos[i] - avg) * scale_mm;
            if (spk_mm > acc.spk) { acc.spk = spk_mm; acc.maxe = max_el; acc.pos = pos[i]; }
          }
        },
        [](SpkAcc& a, const SpkAcc& b) {
          if (b.spk > a.spk) a = b;
        });
    const float l_spk = spk_res.spk, l_spk_maxe = spk_res.maxe;
    const V3 l_spk_p = spk_res.pos;
    if (l_spk > rep.max_cloth_spike_mm) {
      rep.max_cloth_spike_mm = l_spk;
      worst_spike_p = l_spk_p;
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
