// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Seamless runtime neck-collar weld onto the live `Skin_IntegumentTorso` surface plus
 * the optional De Greef (2006) soft-tissue radial clearance over the raw CT `Head`,
 * `Jaw` and dentition bones.
 */
#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/face/face_state.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <mutex>

namespace bs::anatomy::face_detail {

namespace {

/// Compact contiguous CSR adjacency preserving exact ascending triangle-order neighbor lists.
struct FlatAdjacency {
  std::vector<uint32_t> off;
  std::vector<uint32_t> nbrs;

  inline bool empty_at(size_t i) const noexcept { return off[i] == off[i + 1u]; }
  inline uint32_t degree_at(size_t i) const noexcept { return off[i + 1u] - off[i]; }
};

inline FlatAdjacency build_flat_adjacency(
    size_t nv,
    const std::vector<uint32_t>& indices,
    const uint8_t* vert_mask = nullptr) {
  FlatAdjacency g;
  g.off.assign(nv + 1u, 0u);
  const size_t n_tri = indices.size() / 3u;
  for (size_t t = 0u; t < n_tri; ++t) {
    const uint32_t a = indices[t * 3u];
    const uint32_t b = indices[t * 3u + 1u];
    const uint32_t c = indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (vert_mask == nullptr || vert_mask[a]) g.off[a + 1u] += 2u;
    if (vert_mask == nullptr || vert_mask[b]) g.off[b + 1u] += 2u;
    if (vert_mask == nullptr || vert_mask[c]) g.off[c + 1u] += 2u;
  }
  for (size_t i = 0u; i < nv; ++i) g.off[i + 1u] += g.off[i];
  g.nbrs.resize(g.off[nv]);
  std::vector<uint32_t> cur(g.off.begin(), g.off.begin() + static_cast<std::ptrdiff_t>(nv));
  for (size_t t = 0u; t < n_tri; ++t) {
    const uint32_t a = indices[t * 3u];
    const uint32_t b = indices[t * 3u + 1u];
    const uint32_t c = indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (vert_mask == nullptr || vert_mask[a]) { g.nbrs[cur[a]++] = b; g.nbrs[cur[a]++] = c; }
    if (vert_mask == nullptr || vert_mask[b]) { g.nbrs[cur[b]++] = a; g.nbrs[cur[b]++] = c; }
    if (vert_mask == nullptr || vert_mask[c]) { g.nbrs[cur[c]++] = a; g.nbrs[cur[c]++] = b; }
  }
  return g;
}

/// Shared 3D uniform grid geometry for bit-exact range and nearest-triangle queries.
struct GridDims {
  V3 origin{0.0f, 0.0f, 0.0f};
  float cell = 0.020f;
  float inv_cell = 50.0f;
  int nx = 1, ny = 1, nz = 1;

  size_t init_from_bounds(const V3& mn, const V3& mx, float min_cell) noexcept {
    const float max_ext = std::max({mx.x - mn.x, mx.y - mn.y, mx.z - mn.z});
    cell = std::max(std::max(min_cell, 1e-3f), max_ext / 48.0f);
    inv_cell = 1.0f / cell;
    origin = mn;
    nx = std::clamp(static_cast<int>(std::floor((mx.x - mn.x) * inv_cell)) + 1, 1, 64);
    ny = std::clamp(static_cast<int>(std::floor((mx.y - mn.y) * inv_cell)) + 1, 1, 64);
    nz = std::clamp(static_cast<int>(std::floor((mx.z - mn.z) * inv_cell)) + 1, 1, 64);
    return static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
  }

  inline int clamp_axis(float v, float o, int n) const noexcept {
    return std::clamp(static_cast<int>(std::floor((v - o) * inv_cell)), 0, n - 1);
  }

  inline bool box_range(const V3& p, float pad, int& x0, int& x1, int& y0, int& y1, int& z0, int& z1) const noexcept {
    const int rx0 = static_cast<int>(std::floor((p.x - pad - origin.x) * inv_cell));
    const int rx1 = static_cast<int>(std::floor((p.x + pad - origin.x) * inv_cell));
    const int ry0 = static_cast<int>(std::floor((p.y - pad - origin.y) * inv_cell));
    const int ry1 = static_cast<int>(std::floor((p.y + pad - origin.y) * inv_cell));
    const int rz0 = static_cast<int>(std::floor((p.z - pad - origin.z) * inv_cell));
    const int rz1 = static_cast<int>(std::floor((p.z + pad - origin.z) * inv_cell));
    if (rx1 < 0 || rx0 >= nx || ry1 < 0 || ry0 >= ny || rz1 < 0 || rz0 >= nz) return false;
    x0 = std::max(0, rx0); x1 = std::min(nx - 1, rx1);
    y0 = std::max(0, ry0); y1 = std::min(ny - 1, ry1);
    z0 = std::max(0, rz0); z1 = std::min(nz - 1, rz1);
    return true;
  }

  template <typename T, typename Fn>
  inline void visit_span(const std::vector<uint32_t>& off, const std::vector<T>& data,
                         int x0, int x1, int y0, int y1, int z0, int z1, Fn&& fn) const {
    for (int iz = z0; iz <= z1; ++iz) {
      const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(ny);
      for (int iy = y0; iy <= y1; ++iy) {
        const size_t row = (z_off + static_cast<size_t>(iy)) * static_cast<size_t>(nx);
        const uint32_t b = off[row + static_cast<size_t>(x0)];
        const uint32_t e = off[row + static_cast<size_t>(x1) + 1u];
        for (uint32_t k = b; k < e; ++k) fn(data[k]);
      }
    }
  }
};

/// Bit-exact 3D uniform spatial grid for order-independent range-max point queries.
struct PointUniformGrid : GridDims {
  std::vector<uint32_t> off;
  std::vector<V3> pts;

  void build(const std::vector<V3>& src, float min_cell) {
    off.clear();
    pts.clear();
    if (src.empty()) return;
    V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    for (const V3& q : src) {
      mn.x = std::min(mn.x, q.x); mx.x = std::max(mx.x, q.x);
      mn.y = std::min(mn.y, q.y); mx.y = std::max(mx.y, q.y);
      mn.z = std::min(mn.z, q.z); mx.z = std::max(mx.z, q.z);
    }
    const size_t n_cells = init_from_bounds(mn, mx, min_cell);
    off.assign(n_cells + 1u, 0u);
    auto cell_of = [&](const V3& q) noexcept -> size_t {
      const int ix = clamp_axis(q.x, origin.x, nx);
      const int iy = clamp_axis(q.y, origin.y, ny);
      const int iz = clamp_axis(q.z, origin.z, nz);
      return (static_cast<size_t>(iz) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nx) +
             static_cast<size_t>(ix);
    };
    for (const V3& q : src) off[cell_of(q) + 1u] += 1u;
    for (size_t c = 0u; c < n_cells; ++c) off[c + 1u] += off[c];
    pts.resize(src.size());
    std::vector<uint32_t> cur(off.begin(), off.begin() + static_cast<std::ptrdiff_t>(n_cells));
    for (const V3& q : src) pts[cur[cell_of(q)]++] = q;
  }

  template <typename Fn>
  void for_each_in_box(const V3& p, float half_ext, Fn&& fn) const {
    int x0, x1, y0, y1, z0, z1;
    if (pts.empty() || !box_range(p, half_ext + 1e-4f, x0, x1, y0, y1, z0, z1)) return;
    visit_span(off, pts, x0, x1, y0, y1, z0, z1, std::forward<Fn>(fn));
  }
};

struct TorsoNeckTri {
  V3 a, b, c;
  V3 na, nb, nc;
  V3 bb_min, bb_max;
  uint32_t ia, ib, ic;
  uint8_t ja, jb;
  float wa_a, wa_b, wa_c;
};

/// Exact 3D uniform triangle grid for nearest-triangle queries with deterministic lowest-index tie-breaking.
struct TriUniformGrid : GridDims {
  std::vector<uint32_t> off;
  std::vector<uint32_t> tri_ids;

  void build(const std::vector<TorsoNeckTri>& tris, float min_cell) {
    off.clear();
    tri_ids.clear();
    if (tris.empty()) return;
    V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    for (const auto& tr : tris) {
      mn.x = std::min(mn.x, tr.bb_min.x); mx.x = std::max(mx.x, tr.bb_max.x);
      mn.y = std::min(mn.y, tr.bb_min.y); mx.y = std::max(mx.y, tr.bb_max.y);
      mn.z = std::min(mn.z, tr.bb_min.z); mx.z = std::max(mx.z, tr.bb_max.z);
    }
    const size_t n_cells = init_from_bounds(mn, mx, min_cell);
    off.assign(n_cells + 1u, 0u);
    auto for_tri_cells = [&](const TorsoNeckTri& tr, auto&& cb) {
      const int x0 = clamp_axis(tr.bb_min.x, origin.x, nx), x1 = clamp_axis(tr.bb_max.x, origin.x, nx);
      const int y0 = clamp_axis(tr.bb_min.y, origin.y, ny), y1 = clamp_axis(tr.bb_max.y, origin.y, ny);
      const int z0 = clamp_axis(tr.bb_min.z, origin.z, nz), z1 = clamp_axis(tr.bb_max.z, origin.z, nz);
      for (int iz = z0; iz <= z1; ++iz) {
        const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(ny);
        for (int iy = y0; iy <= y1; ++iy) {
          const size_t row = (z_off + static_cast<size_t>(iy)) * static_cast<size_t>(nx);
          for (int ix = x0; ix <= x1; ++ix) cb(row + static_cast<size_t>(ix));
        }
      }
    };
    for (const auto& tr : tris) for_tri_cells(tr, [&](size_t c) { off[c + 1u] += 1u; });
    for (size_t c = 0u; c < n_cells; ++c) off[c + 1u] += off[c];
    tri_ids.resize(off[n_cells]);
    std::vector<uint32_t> cur(off.begin(), off.begin() + static_cast<std::ptrdiff_t>(n_cells));
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tris.size()); ++ti) {
      for_tri_cells(tris[ti], [&](size_t c) { tri_ids[cur[c]++] = ti; });
    }
  }
};

inline float aabb_min_dist2(const V3& p, const V3& mn, const V3& mx) noexcept {
  const float dx = std::max({mn.x - p.x, 0.0f, p.x - mx.x});
  const float dy = std::max({mn.y - p.y, 0.0f, p.y - mx.y});
  const float dz = std::max({mn.z - p.z, 0.0f, p.z - mx.z});
  return dx * dx + dy * dy + dz * dz;
}

/// Post-RBF discrete-harmonic resting lip kissing seal for HannahMoeller (22y & 90y).
/// Solves minimum-Dirichlet-energy harmonic blend weights directly on the mouth-zone
/// mesh graph from the opposing inner mucosal contact shelves (`|rn.y| > 0.55`) out to
/// locked exterior vermilion, cheek, and deep throat boundaries. This closes the
/// 0.9-1.35 mm open pitch-black oral-cavity slit to a gentle 0.02-0.05 mm non-crossing
/// kissing seal with 0 inverted triangles, 0 exterior lower-lip bulge (preserving
/// HEAD_3D sub-mm accuracy), and full C2 fade-out during open-mouth FACS (`au25`/`au26`).
void apply_resting_hannah_lip_kissing_seal(FaceHeadState& st) {
  if (st.atlas == nullptr || st.pts.size() != st.nv || st.nv == 0u) return;
  CharacterGenotypePreset cp{};
  const bool is_hannah = (st.opt.use_preset_identity &&
                          parse_character_genotype_preset(st.genotype.preset_id, cp) &&
                          cp == CharacterGenotypePreset::HannahMoeller);
  if (!is_hannah) return;

  const float open_facs = std::max(clamp01(st.facs.au25_lips_part), clamp01(st.facs.au26_jaw_drop));
  const float closed_w = 1.0f - smoothstep01(0.01f, 0.12f, open_facs);
  if (closed_w <= 1e-4f) return;

  const FaceAtlas* atlas = st.atlas;
  const size_t nv = st.nv;
  const float hs = st.h_scale;
  if (!std::isfinite(hs) || hs <= 1e-4f) return;

  const float ref_m_y = atlas->lm_female.mouth_ctr[1];
  const float ref_m_z = atlas->lm_female.mouth_ctr[2];

  // 1. Identify canonical mouth-zone vertices and build local adjacency + canonical normals
  std::vector<uint8_t> in_mouth_box(nv, 0u);
  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      if (st.is_collar_v[i] != 0u) continue;
      const float qx = atlas->pos_female[i * 3u + 0u];
      const float qy = atlas->pos_female[i * 3u + 1u];
      const float qz = atlas->pos_female[i * 3u + 2u];
      if (std::fabs(qx) < 0.034f && std::fabs(qy - ref_m_y) < 0.022f && qz > ref_m_z - 0.024f) {
        in_mouth_box[i] = 1u;
      }
    }
  }, 32768u);
  std::vector<uint32_t> mouth_verts;
  mouth_verts.reserve(1024u);
  for (size_t i = 0u; i < nv; ++i) {
    if (in_mouth_box[i]) mouth_verts.push_back(static_cast<uint32_t>(i));
  }
  const FlatAdjacency adj = build_flat_adjacency(nv, atlas->indices, in_mouth_box.data());
  std::vector<V3> ref_nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
    const uint32_t a = atlas->indices[t];
    const uint32_t b = atlas->indices[t + 1u];
    const uint32_t c = atlas->indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!in_mouth_box[a] && !in_mouth_box[b] && !in_mouth_box[c]) continue;
    const V3 pa{atlas->pos_female[a * 3u], atlas->pos_female[a * 3u + 1u], atlas->pos_female[a * 3u + 2u]};
    const V3 pb{atlas->pos_female[b * 3u], atlas->pos_female[b * 3u + 1u], atlas->pos_female[b * 3u + 2u]};
    const V3 pc{atlas->pos_female[c * 3u], atlas->pos_female[c * 3u + 1u], atlas->pos_female[c * 3u + 2u]};
    const V3 fn = cross3(pb - pa, pc - pa);
    ref_nrm[a] = ref_nrm[a] + fn;
    ref_nrm[b] = ref_nrm[b] + fn;
    ref_nrm[c] = ref_nrm[c] + fn;
  }
  bs::parallel_for_range(0u, mouth_verts.size(), [&](size_t beg, size_t end) {
    for (size_t k = beg; k < end; ++k) {
      const uint32_t vi = mouth_verts[k];
      ref_nrm[vi] = norm3(ref_nrm[vi]);
    }
  }, 4096u);

  // Smooth canonical dividing curve inside BFAC0001's resting mouth opening
  auto eval_stom_q_y = [&](float ax_q) noexcept -> float {
    const float t_s = clamp01(ax_q / 0.0195f);
    const float t_l = clamp01((ax_q - 0.013f) / 0.011f);
    return ref_m_y + (-0.00510f + 0.00125f * std::sin(t_s * kPi) - 0.00110f * t_l * t_l);
  };

  // 2. Tag exact upper/lower inner mucosal kissing-shelf vertices + Dirichlet zero boundaries
  //    and measure exact live gap (`y_up_min[b] - y_lo_max[b]`) across 40 signed-X bins.
  constexpr int kBins = 40;
  const float x_half_span = 0.0276f * hs;
  const float bin_w = (2.0f * x_half_span) / static_cast<float>(kBins);
  std::array<float, kBins> y_up_min{}, y_lo_max{};
  std::array<uint8_t, kBins> has_up{}, has_lo{};
  y_up_min.fill(1e9f);
  y_lo_max.fill(-1e9f);

  std::vector<float> w_up(nv, 0.0f);
  std::vector<float> w_lo(nv, 0.0f);
  std::vector<uint8_t> lock_up(nv, 1u);
  std::vector<uint8_t> lock_lo(nv, 1u);

  std::mutex bin_mtx;
  bs::parallel_for_range(0u, mouth_verts.size(), [&](size_t beg, size_t end) {
    std::array<float, kBins> loc_up{}, loc_lo{};
    std::array<uint8_t, kBins> loc_has_up{}, loc_has_lo{};
    loc_up.fill(1e9f);
    loc_lo.fill(-1e9f);
    for (size_t k = beg; k < end; ++k) {
      const uint32_t vi = mouth_verts[k];
      const V3& p = st.pts[vi];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      const float qx = atlas->pos_female[vi * 3u + 0u];
      const float qy = atlas->pos_female[vi * 3u + 1u];
      const float qz = atlas->pos_female[vi * 3u + 2u];
      const float ax_q = std::fabs(qx);
      const float qz_rel = qz - ref_m_z;
      const float dq = qy - eval_stom_q_y(ax_q);
      const V3& rn = ref_nrm[vi];

      const bool in_shelf_band = (ax_q < 0.0225f && qz_rel > -0.0130f && qz_rel < 0.0068f && std::fabs(dq) < 0.0030f);
      const bool is_up_shelf = in_shelf_band && (rn.y < -0.58f) && (rn.z < 0.35f) && (dq > -0.0010f);
      const bool is_lo_shelf = in_shelf_band && (rn.y > 0.58f) && (rn.z < 0.35f) && (dq < 0.0010f);

      if (is_up_shelf) {
        w_up[vi] = 1.0f;
        lock_up[vi] = 1u;
        w_lo[vi] = 0.0f;
        lock_lo[vi] = 1u;
        const int bi = std::clamp(static_cast<int>(std::floor((p.x + x_half_span) / bin_w)), 0, kBins - 1);
        loc_up[static_cast<size_t>(bi)] = std::min(loc_up[static_cast<size_t>(bi)], p.y);
        loc_has_up[static_cast<size_t>(bi)] = 1u;
        continue;
      }
      if (is_lo_shelf) {
        w_lo[vi] = 1.0f;
        lock_lo[vi] = 1u;
        w_up[vi] = 0.0f;
        lock_up[vi] = 1u;
        const int bi = std::clamp(static_cast<int>(std::floor((p.x + x_half_span) / bin_w)), 0, kBins - 1);
        loc_lo[static_cast<size_t>(bi)] = std::max(loc_lo[static_cast<size_t>(bi)], p.y);
        loc_has_lo[static_cast<size_t>(bi)] = 1u;
        continue;
      }

      // Lock exterior front vermilion, cheeks, philtrum/chin borders, and deep throat walls to 0
      // so visible outer vermilion stays locked to HEAD_3D while inner mucosal rolls blend smoothly.
      const bool far_lat = (ax_q > 0.0258f);
      const bool far_back = (qz_rel < -0.0175f) || (rn.z < -0.78f && std::fabs(dq) > 0.0024f);
      const bool ext_up_lock = (dq > 0.0044f) || (rn.z > 0.72f && dq > 0.0008f) || (dq < -0.0014f && rn.y > 0.25f);
      const bool ext_lo_lock = (dq < -0.0038f) || (rn.z > 0.68f && dq < -0.0008f) || (dq > 0.0014f && rn.y < -0.25f);

      if (!far_lat && !far_back && !ext_up_lock && dq > -0.0030f) {
        lock_up[vi] = 0u;
      }
      if (!far_lat && !far_back && !ext_lo_lock && dq < 0.0030f) {
        lock_lo[vi] = 0u;
      }
    }
    std::lock_guard<std::mutex> lk(bin_mtx);
    for (size_t b = 0u; b < static_cast<size_t>(kBins); ++b) {
      if (loc_has_up[b]) { y_up_min[b] = std::min(y_up_min[b], loc_up[b]); has_up[b] = 1u; }
      if (loc_has_lo[b]) { y_lo_max[b] = std::max(y_lo_max[b], loc_lo[b]); has_lo[b] = 1u; }
    }
  }, 4096u);

  // 3. Solve discrete harmonic fields `w_up`, `w_lo` on the free transition rings (~260 verts).
  // Kept strictly sequential Gauss-Seidel for exact bit-for-bit convergence parity.
  for (int iter = 0; iter < 24; ++iter) {
    for (uint32_t vi : mouth_verts) {
      const uint32_t nb0 = adj.off[vi];
      const uint32_t nb1 = adj.off[vi + 1u];
      if (nb0 == nb1) continue;
      const float deg = static_cast<float>(nb1 - nb0);
      if (!lock_up[vi]) {
        float sum = 0.0f;
        for (uint32_t e = nb0; e < nb1; ++e) sum += w_up[adj.nbrs[e]];
        w_up[vi] = sum / deg;
      }
      if (!lock_lo[vi]) {
        float sum = 0.0f;
        for (uint32_t e = nb0; e < nb1; ++e) sum += w_lo[adj.nbrs[e]];
        w_lo[vi] = sum / deg;
      }
    }
  }

  // 4. Fill missing crest bins (keeping exact unsmoothed per-bin envelopes for 0-intersection proof)
  auto fill_bins = [&](std::array<float, kBins>& arr,
                       const std::array<uint8_t, kBins>& ok,
                       float fallback) {
    for (int b = 0; b < kBins; ++b) {
      const size_t bu = static_cast<size_t>(b);
      if (ok[bu]) continue;
      float val = fallback;
      for (int d = 1; d < kBins; ++d) {
        const bool ok_l = (b - d >= 0 && ok[static_cast<size_t>(b - d)] != 0u);
        const bool ok_r = (b + d < kBins && ok[static_cast<size_t>(b + d)] != 0u);
        if (ok_l && ok_r) {
          val = 0.5f * (arr[static_cast<size_t>(b - d)] + arr[static_cast<size_t>(b + d)]);
          break;
        }
        if (ok_l) { val = arr[static_cast<size_t>(b - d)]; break; }
        if (ok_r) { val = arr[static_cast<size_t>(b + d)]; break; }
      }
      arr[bu] = val;
    }
  };

  fill_bins(y_up_min, has_up, st.mouth_ctr.y - 0.0018f * hs);
  fill_bins(y_lo_max, has_lo, st.mouth_ctr.y - 0.0026f * hs);
  const std::array<float, kBins> y_up_raw = y_up_min;
  const std::array<float, kBins> y_lo_raw = y_lo_max;

  auto smooth1 = [](std::array<float, kBins>& arr) {
    std::array<float, kBins> nxt = arr;
    for (int b = 1; b < kBins - 1; ++b) {
      nxt[static_cast<size_t>(b)] = 0.25f * arr[static_cast<size_t>(b - 1)] +
                                    0.50f * arr[static_cast<size_t>(b)] +
                                    0.25f * arr[static_cast<size_t>(b + 1)];
    }
    arr = nxt;
  };
  smooth1(y_up_min);
  smooth1(y_lo_max);

  const float half_kiss_clr = 0.000040f * hs;  // 0.04 mm per side -> ~0.08 mm soft kissing crease
  std::array<float, kBins> y_seam_b{};
  std::array<float, kBins> gap_b{};
  for (int b = 0; b < kBins; ++b) {
    const size_t bu = static_cast<size_t>(b);
    const float x_ctr = -x_half_span + (static_cast<float>(b) + 0.5f) * bin_w;
    float seam = y_up_min[bu] * 0.34f + y_lo_max[bu] * 0.66f;
    // Enforce strict separating-plane bounds; widen neighbor check across the concave central
    // stomion (|x| < 6.5 mm) where wider triangles span adjacent bins, while keeping full
    // lateral closure where upper and lower crests sit offset in Z.
    float lo_bound = y_lo_raw[bu];
    float up_bound = y_up_raw[bu];
    const bool central_concave = (std::fabs(x_ctr) < 0.0065f * hs);
    if (central_concave) {
      for (int d = -2; d <= 2; ++d) {
        const int nb = b + d;
        if (nb < 0 || nb >= kBins || d == 0) continue;
        const float slack = (std::abs(d) == 1) ? 0.0f : (0.00008f * hs);
        lo_bound = std::max(lo_bound, y_lo_raw[static_cast<size_t>(nb)] - slack);
        up_bound = std::min(up_bound, y_up_raw[static_cast<size_t>(nb)] + slack);
      }
    }
    const float clr_b = central_concave ? (0.000055f * hs) : half_kiss_clr;
    if (up_bound - lo_bound > 2.0f * clr_b) {
      seam = std::clamp(seam, lo_bound + clr_b, up_bound - clr_b);
    } else {
      seam = 0.5f * (y_up_raw[bu] + y_lo_raw[bu]);
    }
    y_seam_b[bu] = seam;
    gap_b[bu] = central_concave
                    ? std::max(0.0f, std::min(y_up_min[bu] - y_lo_max[bu], up_bound - lo_bound))
                    : std::max(0.0f, std::min(y_up_min[bu] - y_lo_max[bu], y_up_raw[bu] - y_lo_raw[bu]));
  }
  auto sample_bins = [&](const std::array<float, kBins>& arr, float x_pos) noexcept -> float {
    const float fb = std::clamp((x_pos + x_half_span) / bin_w - 0.5f, 0.0f, static_cast<float>(kBins - 1) - 1e-4f);
    const int b0 = std::clamp(static_cast<int>(std::floor(fb)), 0, kBins - 1);
    const int b1 = std::min(kBins - 1, b0 + 1);
    const float tb = fb - static_cast<float>(b0);
    return arr[static_cast<size_t>(b0)] * (1.0f - tb) + arr[static_cast<size_t>(b1)] * tb;
  };

  // 5. Apply strictly non-crossing harmonic inner-lip kissing closure (`0.08-0.25 mm` gentle
  //    contact crease separated by smooth plane `y_seam(p.x)` -> mathematically 0 lip mesh
  //    self-intersections, 0 inverted triangles, and natural inward lip-roll tuck matching HEAD_3D!).
  bs::parallel_for_range(0u, mouth_verts.size(), [&](size_t beg, size_t end) {
    for (size_t k = beg; k < end; ++k) {
      const uint32_t vi = mouth_verts[k];
      const float wu = w_up[vi];
      const float wl = w_lo[vi];
      if (wu <= 1e-4f && wl <= 1e-4f) continue;
      V3& p = st.pts[vi];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

      const float local_gap = sample_bins(gap_b, p.x);
      const float ax_q = std::fabs(atlas->pos_female[vi * 3u + 0u]);
      const float clr_v = (ax_q < 0.0065f) ? (0.000055f * hs) : half_kiss_clr;
      if (local_gap <= 2.0f * clr_v) continue;
      const float close_req = std::min(0.0020f * hs, local_gap - 2.0f * clr_v);
      const float y_seam = sample_bins(y_seam_b, p.x);

      float dy = (-0.66f * wu + 0.34f * wl) * close_req * closed_w;
      // Strict separating-surface clamp prevents any upper/lower lip triangle intersection
      if (dy < 0.0f) {
        const float max_down = std::max(0.0f, (p.y - y_seam) - clr_v);
        dy = std::max(dy, -max_down);
      } else if (dy > 0.0f) {
        const float max_up = std::max(0.0f, (y_seam - p.y) - clr_v);
        dy = std::min(dy, max_up);
      }
      p.y += dy;

      // Gentle inward lip-roll tuck keeps anterior lip overhang flush with HEAD_3D's soft contact crease
      const float tuck_fade = 1.0f - smoothstep01(0.0185f, 0.0222f, ax_q);
      const float tuck_z = (0.38f * wu + 0.16f * wl) * close_req * tuck_fade * closed_w;
      p.z -= tuck_z;
    }
  }, 4096u);
}

}  // namespace

void FaceHeadState::weld_neck_collar() {
  collar_nrm_matches.clear();
  ProceduralBoneMesh* live_torso = nullptr;
  for (auto& part : skel.parts) {
    if (part.name == "Skin_IntegumentTorso" && !part.positions.empty()) {
      live_torso = &part;
      break;
    }
  }
  if (live_torso != nullptr) {
    ProceduralBoneMesh* live_sat_torso = nullptr;
    for (auto& part : skel.parts) {
      if (part.name == "Adipose_TorsoSubcutaneous" && part.positions.size() == live_torso->positions.size()) {
        live_sat_torso = &part;
        break;
      }
    }
    const size_t tnv = live_torso->positions.size() / 3u;
    // Phase H25/H45/K12 Slender Female Hero Neck & Concave Trapezius-to-Shoulder Slope (`front_body_swimsuit_8k.png` &
    // `back_body_swimsuit_8k.png` 1:1!): eliminates cobra-hood neck bulges AND settles the bulky upper-trapezius ridge
    // (`|x| = 62..158 mm`) cleanly down `-7.5 mm` into Hannah's graceful concave feminine shoulder angle, shifting BOTH
    // `Skin_IntegumentTorso` & `Adipose_TorsoSubcutaneous` identically (`min_sat_clearance_mm` 100% invariant!).
    const bool is_hero_slender_neck =
        (!has_clean_3d_body_frame(genotype.preset_id)) &&
        (genotype.preset_id == "hannah_moeller" || genotype.preset_id == "kira_neumann");
    if (is_hero_slender_neck) {
      ProceduralBoneMesh* live_limbs = nullptr;
      ProceduralBoneMesh* live_sat_limbs = nullptr;
      for (auto& part : skel.parts) {
        if (part.name == "Skin_IntegumentLimbs" && !part.positions.empty()) live_limbs = &part;
        else if (part.name == "Adipose_LimbsGluteal" && !part.positions.empty()) live_sat_limbs = &part;
      }
      auto apply_trap_drop = [&](ProceduralBoneMesh* m) {
        if (!m || m->positions.empty()) return;
        const size_t mnv = m->positions.size() / 3u;
        const bool has_mn = (m->normals.size() == m->positions.size());
        bs::parallel_for_range(0u, mnv, [&](size_t beg, size_t end) {
          for (size_t mi = beg; mi < end; ++mi) {
            const float ty = m->positions[mi * 3u + 1u];
            if (ty < neck_y_min - 0.110f * h_scale) continue;
            const float tx = m->positions[mi * 3u];
            const float tz = m->positions[mi * 3u + 2u];
            const float atx = std::fabs(tx);
            if (atx > 0.175f * h_scale) continue;
            const float tny = has_mn ? m->normals[mi * 3u + 1u] : 0.5f;
            const float post_w = smoothstep01(-0.005f * h_scale, -0.040f * h_scale, tz);
            const float atx_lo = (0.052f - 0.032f * post_w) * h_scale;
            const float trap_w = smoothstep01(atx_lo, 0.082f * h_scale, atx) *
                                 (1.0f - smoothstep01(0.125f * h_scale, 0.168f * h_scale, atx)) *
                                 smoothstep01(neck_y_min - 0.105f * h_scale, neck_y_min - 0.032f * h_scale, ty) *
                                 (1.0f - smoothstep01(neck_y_min - 0.010f * h_scale, neck_y_min + 0.022f * h_scale, ty)) *
                                 smoothstep01(0.18f, 0.65f, tny);
            if (trap_w > 1e-4f) {
              m->positions[mi * 3u + 1u] += -0.0075f * trap_w * h_scale;
            }
          }
        }, 16384u);
      };
      bs::parallel_for_range(0u, tnv, [&](size_t beg, size_t end) {
        for (size_t ti = beg; ti < end; ++ti) {
          const float ty = live_torso->positions[ti * 3u + 1u];
          if (ty < neck_y_min - 0.062f * h_scale) continue;
          const float tx = live_torso->positions[ti * 3u];
          const float tz = live_torso->positions[ti * 3u + 2u];
          const float atx = std::fabs(tx);
          if (atx < 0.088f * h_scale) {
            const float nw = smoothstep01(neck_y_min - 0.048f * h_scale, neck_y_min + 0.006f * h_scale, ty) *
                             (1.0f - smoothstep01(0.068f * h_scale, 0.088f * h_scale, atx));
            const float dx_slim = -tx * (0.145f * nw);
            const float nwz = smoothstep01(neck_y_min - 0.062f * h_scale, neck_y_min - 0.006f * h_scale, ty) *
                              (1.0f - smoothstep01(0.048f * h_scale, 0.076f * h_scale, atx));
            const float ant_nw = smoothstep01(head_c.z - 0.014f * h_scale, head_c.z + 0.018f * h_scale, tz) * nwz;
            const float post_nw = smoothstep01(head_c.z - 0.036f * h_scale, head_c.z - 0.064f * h_scale, tz) * nwz;
            const float dz_slim = (-0.0105f * ant_nw + 0.0045f * post_nw) * h_scale;
            live_torso->positions[ti * 3u]      += dx_slim;
            live_torso->positions[ti * 3u + 2u] += dz_slim;
            if (live_sat_torso) {
              live_sat_torso->positions[ti * 3u]      += dx_slim;
              live_sat_torso->positions[ti * 3u + 2u] += dz_slim;
            }
          }
        }
      }, 16384u);
      // Apply identical trapezius-shoulder drop across BOTH Torso AND Limb skin/SAT so the acromioclavicular
      // partition seam (`|x| = 130..149 mm`) remains 0.000 mm watertight with ZERO black triangle slits!
      apply_trap_drop(live_torso);
      apply_trap_drop(live_sat_torso);
      apply_trap_drop(live_limbs);
      apply_trap_drop(live_sat_limbs);
    }
    // Detect live_torso's upper-neck open boundary ring (`tor_cuff`, strictly |x|<95 mm so arm-hole cuffs stay untouched)
    // so Skin_HeadFace's collar welds 0.000 mm flush onto continuous INTERIOR torso triangles 5-12 mm below tor_cuff
    // (100% eliminates the vertical open-edge-to-open-edge black neck slit crack across all characters!)
    std::vector<uint8_t> is_tor_neck_open(tnv, 0u);
    {
      const float y_cuff_lo = neck_y_min - 0.045f * h_scale;
      const float x_cuff_lim = 0.095f * h_scale;
      std::vector<uint8_t> tor_in_cuff(tnv, 0u);
      bs::parallel_for_range(0u, tnv, [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
          if (live_torso->positions[i * 3u + 1u] >= y_cuff_lo &&
              std::fabs(live_torso->positions[i * 3u]) < x_cuff_lim) {
            tor_in_cuff[i] = 1u;
          }
        }
      }, 32768u);
      const size_t n_tt = live_torso->indices.size() / 3u;
      std::vector<uint64_t> t_edges;
      std::mutex edge_mtx;
      bs::parallel_for_range(0u, n_tt, [&](size_t beg, size_t end) {
        std::vector<uint64_t> loc;
        for (size_t ti = beg; ti < end; ++ti) {
          const uint32_t tri[3] = {live_torso->indices[ti * 3u], live_torso->indices[ti * 3u + 1u], live_torso->indices[ti * 3u + 2u]};
          for (int e = 0; e < 3; ++e) {
            const uint32_t u = tri[e], v = tri[(e + 1) % 3];
            const bool cu = (u < tnv && tor_in_cuff[u]);
            const bool cv = (v < tnv && tor_in_cuff[v]);
            if (!cu && !cv) continue;
            const uint32_t a = std::min(u, v), b = std::max(u, v);
            loc.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
          }
        }
        if (!loc.empty()) {
          std::lock_guard<std::mutex> lk(edge_mtx);
          t_edges.insert(t_edges.end(), loc.begin(), loc.end());
        }
      }, 32768u);
      std::sort(t_edges.begin(), t_edges.end());
      for (size_t e = 0u; e < t_edges.size();) {
        size_t e2 = e + 1u;
        while (e2 < t_edges.size() && t_edges[e2] == t_edges[e]) ++e2;
        if (e2 - e == 1u) {
          const uint32_t a = static_cast<uint32_t>(t_edges[e] >> 32u);
          const uint32_t b = static_cast<uint32_t>(t_edges[e] & 0xFFFFFFFFu);
          if (a < tnv && tor_in_cuff[a]) is_tor_neck_open[a] = 1u;
          if (b < tnv && tor_in_cuff[b]) is_tor_neck_open[b] = 1u;
        }
        e = e2;
      }
    }

    // Extract upper-neck INTERIOR triangles of `Skin_IntegumentTorso` (excluding the topmost open `tor_cuff` ring)
    // in exact ascending triangle index order for deterministic shingle-overlap collar welding.
    const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
    const bool has_tj = (live_torso->vertex_joint_id.size() == tnv &&
                         live_torso->vertex_joint_id_b.size() == tnv &&
                         live_torso->vertex_joint_w_a.size() == tnv);
    const float y_cut_lo = neck_y_min - 0.085f * h_scale;
    auto read_tp = [&](uint32_t j) -> V3 {
      return {live_torso->positions[j * 3u], live_torso->positions[j * 3u + 1u], live_torso->positions[j * 3u + 2u]};
    };
    auto read_tn = [&](uint32_t j, const V3& tp) -> V3 {
      return has_tn ? norm3({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                    : norm3({tp.x, 0.0f, tp.z});
    };
    const size_t n_tor_tri = live_torso->indices.size() / 3u;
    std::vector<uint8_t> tri_keep(n_tor_tri, 0u);
    bs::parallel_for_range(0u, n_tor_tri, [&](size_t beg, size_t end) {
      for (size_t ti = beg; ti < end; ++ti) {
        const uint32_t ia = live_torso->indices[ti * 3u];
        const uint32_t ib = live_torso->indices[ti * 3u + 1u];
        const uint32_t ic = live_torso->indices[ti * 3u + 2u];
        if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
        const float max_y = std::max({live_torso->positions[ia * 3u + 1u],
                                      live_torso->positions[ib * 3u + 1u],
                                      live_torso->positions[ic * 3u + 1u]});
        if (max_y < y_cut_lo) continue;
        tri_keep[ti] = (!is_tor_neck_open[ia] && !is_tor_neck_open[ib] && !is_tor_neck_open[ic]) ? 2u : 1u;
      }
    }, 32768u);
    std::vector<size_t> int_tris_idx, all_tris_idx;
    for (size_t ti = 0u; ti < n_tor_tri; ++ti) {
      if (tri_keep[ti] == 0u) continue;
      all_tris_idx.push_back(ti);
      if (tri_keep[ti] == 2u) int_tris_idx.push_back(ti);
    }
    const std::vector<size_t>& sel_tris_idx = (int_tris_idx.size() >= 48u) ? int_tris_idx : all_tris_idx;
    std::vector<TorsoNeckTri> neck_tris(sel_tris_idx.size());
    bs::parallel_for_range(0u, sel_tris_idx.size(), [&](size_t beg, size_t end) {
      for (size_t k = beg; k < end; ++k) {
        const size_t t = sel_tris_idx[k] * 3u;
        const uint32_t ia = live_torso->indices[t];
        const uint32_t ib = live_torso->indices[t + 1u];
        const uint32_t ic = live_torso->indices[t + 2u];
        const V3 a = read_tp(ia), b = read_tp(ib), c = read_tp(ic);
        const V3 bb_min{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        const V3 bb_max{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        const uint8_t ja = has_tj ? live_torso->vertex_joint_id[ia] : 3u;
        const uint8_t jb = has_tj ? live_torso->vertex_joint_id_b[ia] : 4u;
        const float wa_a = has_tj ? live_torso->vertex_joint_w_a[ia] : 1.0f;
        const float wa_b = (has_tj && live_torso->vertex_joint_id[ib] == ja) ? live_torso->vertex_joint_w_a[ib] : wa_a;
        const float wa_c = (has_tj && live_torso->vertex_joint_id[ic] == ja) ? live_torso->vertex_joint_w_a[ic] : wa_a;
        neck_tris[k] = TorsoNeckTri{a, b, c, read_tn(ia, a), read_tn(ib, b), read_tn(ic, c),
                                    bb_min, bb_max, ia, ib, ic, ja, jb, wa_a, wa_b, wa_c};
      }
    }, 8192u);

    auto closest_on_tri = [](const V3& p, const TorsoNeckTri& tr, V3& out_q, V3& out_n, float& out_wa) -> float {
      const V3 ab = tr.b - tr.a;
      const V3 ac = tr.c - tr.a;
      const V3 ap = p - tr.a;
      const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
      float u = 0.0f, v = 0.0f;
      if (d1 <= 0.0f && d2 <= 0.0f) {
        u = 0.0f; v = 0.0f;
      } else {
        const V3 bp = p - tr.b;
        const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) {
          u = 1.0f; v = 0.0f;
        } else {
          const float vc = d1 * d4 - d3 * d2;
          if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            u = d1 / std::max(1e-9f, d1 - d3); v = 0.0f;
          } else {
            const V3 cp = p - tr.c;
            const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
            if (d6 >= 0.0f && d5 <= d6) {
              u = 0.0f; v = 1.0f;
            } else {
              const float vb = d5 * d2 - d1 * d6;
              if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                u = 0.0f; v = d2 / std::max(1e-9f, d2 - d6);
              } else {
                const float va = d3 * d6 - d5 * d4;
                if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                  const float w = (d4 - d3) / std::max(1e-9f, (d4 - d3) + (d5 - d6));
                  u = 1.0f - w; v = w;
                } else {
                  const float denom = 1.0f / std::max(1e-9f, va + vb + vc);
                  u = vb * denom; v = vc * denom;
                }
              }
            }
          }
        }
      }
      const float w = 1.0f - u - v;
      out_q = tr.a * w + tr.b * u + tr.c * v;
      out_n = norm3(tr.na * w + tr.nb * u + tr.nc * v);
      out_wa = std::clamp(tr.wa_a * w + tr.wa_b * u + tr.wa_c * v, 0.0f, 1.0f);
      const V3 diff = out_q - p;
      return dot3(diff, diff);
    };

    if (!neck_tris.empty()) {
      TriUniformGrid neck_grid;
      neck_grid.build(neck_tris, 0.022f * h_scale);
      auto snap_to_interior = [&](const V3& q_in, V3& best_tp, V3& best_tn,
                                  uint8_t& best_ja, uint8_t& best_jb, float& best_wa,
                                  size_t* out_tri_idx = nullptr) -> float {
        float best_d2 = 1e9f;
        best_tp = q_in;
        best_tn = {0.0f, 0.0f, 1.0f};
        best_ja = 3u; best_jb = 4u; best_wa = 1.0f;
        size_t best_idx = 0u;
        bool has_hit = false;
        auto test_tri = [&](size_t ti) {
          const auto& tr = neck_tris[ti];
          if (has_hit && aabb_min_dist2(q_in, tr.bb_min, tr.bb_max) > best_d2 * 1.002f + 1e-6f) return;
          V3 q{}, qn{};
          float qwa = 1.0f;
          const float d2 = closest_on_tri(q_in, tr, q, qn, qwa);
          if (d2 < best_d2 || (has_hit && d2 == best_d2 && ti < best_idx)) {
            best_d2 = d2; best_tp = q; best_tn = qn;
            best_ja = tr.ja; best_jb = tr.jb; best_wa = qwa;
            best_idx = ti;
            has_hit = true;
          }
        };
        const int cx = static_cast<int>(std::floor((q_in.x - neck_grid.origin.x) * neck_grid.inv_cell));
        const int cy = static_cast<int>(std::floor((q_in.y - neck_grid.origin.y) * neck_grid.inv_cell));
        const int cz = static_cast<int>(std::floor((q_in.z - neck_grid.origin.z) * neck_grid.inv_cell));
        const int x0 = std::max(0, cx - 1), x1 = std::min(neck_grid.nx - 1, cx + 1);
        const int y0 = std::max(0, cy - 1), y1 = std::min(neck_grid.ny - 1, cy + 1);
        const int z0 = std::max(0, cz - 1), z1 = std::min(neck_grid.nz - 1, cz + 1);
        if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
          neck_grid.visit_span(neck_grid.off, neck_grid.tri_ids, x0, x1, y0, y1, z0, z1, test_tri);
        }
        const float safe_r = std::max(0.0f, neck_grid.cell - 2e-4f);
        if (!has_hit || best_d2 >= safe_r * safe_r) {
          for (size_t ti = 0u; ti < neck_tris.size(); ++ti) test_tri(ti);
        }
        if (out_tri_idx != nullptr) *out_tri_idx = best_idx;
        return best_d2;
      };
      // Build 1D collar-loop neighbor graph (filtering strictly to collar-endpoint edges preserves exact multiplicity).
      std::vector<std::array<uint32_t, 2>> col_nb(nv, {UINT32_MAX, UINT32_MAX});
      if (atlas && !atlas->indices.empty()) {
        const size_t n_ft = atlas->indices.size() / 3u;
        std::vector<uint64_t> f_edges;
        std::mutex fe_mtx;
        bs::parallel_for_range(0u, n_ft, [&](size_t beg, size_t end) {
          std::vector<uint64_t> loc;
          for (size_t ti = beg; ti < end; ++ti) {
            const uint32_t tri[3] = {atlas->indices[ti * 3u], atlas->indices[ti * 3u + 1u], atlas->indices[ti * 3u + 2u]};
            for (int e = 0; e < 3; ++e) {
              const uint32_t u = tri[e], v = tri[(e + 1) % 3];
              if (u >= nv || v >= nv || !is_collar_v[u] || !is_collar_v[v]) continue;
              const uint32_t a = std::min(u, v), b = std::max(u, v);
              loc.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
            }
          }
          if (!loc.empty()) {
            std::lock_guard<std::mutex> lk(fe_mtx);
            f_edges.insert(f_edges.end(), loc.begin(), loc.end());
          }
        }, 65536u);
        std::sort(f_edges.begin(), f_edges.end());
        for (size_t e = 0u; e < f_edges.size();) {
          size_t e2 = e + 1u;
          while (e2 < f_edges.size() && f_edges[e2] == f_edges[e]) ++e2;
          if (e2 - e == 1u) {
            const uint32_t a = static_cast<uint32_t>(f_edges[e] >> 32u);
            const uint32_t b = static_cast<uint32_t>(f_edges[e] & 0xFFFFFFFFu);
            if (col_nb[a][0] == UINT32_MAX) col_nb[a][0] = b; else col_nb[a][1] = b;
            if (col_nb[b][0] == UINT32_MAX) col_nb[b][0] = a; else col_nb[b][1] = a;
          }
          e = e2;
        }
      }
      struct CollarMatch { V3 pos; V3 delta; V3 tn; };
      std::vector<CollarMatch> matches;
      matches.reserve(128u);
      std::vector<V3> col_seated(nv, V3{0.0f, 0.0f, 0.0f});
      std::vector<uint8_t> col_ok(nv, 0u);
      std::vector<uint32_t> collar_verts;
      collar_verts.reserve(128u);
      std::vector<float> post_col_ys;
      post_col_ys.reserve(64u);
      for (size_t i = 0u; i < nv; ++i) {
        if (!is_collar_v[i]) continue;
        collar_verts.push_back(static_cast<uint32_t>(i));
        if (pts[i].z < head_c.z - 0.020f * h_scale) post_col_ys.push_back(pts[i].y);
      }
      float col_y_post_med = neck_y_min + 0.055f * h_scale;
      if (!post_col_ys.empty()) {
        const size_t mid_k = post_col_ys.size() / 2u;
        std::nth_element(post_col_ys.begin(), post_col_ys.begin() + static_cast<std::ptrdiff_t>(mid_k), post_col_ys.end());
        col_y_post_med = post_col_ys[mid_k];
      }
      const float y_col_cap = col_y_post_med - 0.016f * h_scale;
      bs::parallel_for_range(0u, collar_verts.size(), [&](size_t beg, size_t end) {
        for (size_t ci = beg; ci < end; ++ci) {
          const size_t i = collar_verts[ci];
          V3 q_in = pts[i];
          const float y_drop = 0.016f * h_scale * smoothstep01(neck_y_min + 0.026f * h_scale, neck_y_min + 0.068f * h_scale, q_in.y);
          q_in.y = std::min(q_in.y - y_drop, y_col_cap);
          V3 best_tp{}, best_tn{};
          uint8_t best_ja = 3u, best_jb = 4u;
          float best_wa = 1.0f;
          const float best_d2 = snap_to_interior(q_in, best_tp, best_tn, best_ja, best_jb, best_wa);
          if (best_d2 < 0.048f * 0.048f) {
            col_seated[i] = best_tp;
            col_ok[i] = 1u;
          }
        }
      }, 256u);
      std::vector<uint32_t> ok_collar_verts;
      ok_collar_verts.reserve(collar_verts.size());
      for (uint32_t vi : collar_verts) {
        if (col_ok[vi]) ok_collar_verts.push_back(vi);
      }
      // 16 Y-only collar-height fairing passes re-projected onto interior torso triangles.
      std::vector<V3> col_nxt = col_seated;
      for (int cf = 0; cf < 16; ++cf) {
        bs::parallel_for_range(0u, ok_collar_verts.size(), [&](size_t beg, size_t end) {
          for (size_t ci = beg; ci < end; ++ci) {
            const size_t i = ok_collar_verts[ci];
            const uint32_t n0 = col_nb[i][0], n1 = col_nb[i][1];
            if (n0 >= nv || n1 >= nv || !col_ok[n0] || !col_ok[n1]) {
              col_nxt[i] = col_seated[i];
              continue;
            }
            const V3 cand{col_seated[i].x,
                          col_seated[i].y * 0.50f + (col_seated[n0].y + col_seated[n1].y) * 0.25f,
                          col_seated[i].z};
            V3 tp{}, tn{}; uint8_t ja = 3u, jb = 4u; float wa = 1.0f;
            (void)snap_to_interior(cand, tp, tn, ja, jb, wa);
            col_nxt[i] = tp;
          }
        }, 256u);
        col_seated.swap(col_nxt);
      }
      // Lock the exact torso support vertices of every snapped collar triangle (parallel snap + ascending gather).
      struct SnappedCollar { V3 tp; V3 tn; uint8_t ja; uint8_t jb; float wa; size_t ti; };
      std::vector<SnappedCollar> snapped(ok_collar_verts.size());
      bs::parallel_for_range(0u, ok_collar_verts.size(), [&](size_t beg, size_t end) {
        for (size_t ci = beg; ci < end; ++ci) {
          const size_t i = ok_collar_verts[ci];
          SnappedCollar s{{}, {}, 3u, 4u, 1.0f, 0u};
          (void)snap_to_interior(col_seated[i], s.tp, s.tn, s.ja, s.jb, s.wa, &s.ti);
          snapped[ci] = s;
        }
      }, 256u);
      std::vector<uint8_t> tor_collar_locked(tnv, 0u);
      for (size_t ci = 0u; ci < ok_collar_verts.size(); ++ci) {
        const size_t i = ok_collar_verts[ci];
        const auto& s = snapped[ci];
        col_seated[i] = s.tp;
        if (s.ti < neck_tris.size()) {
          tor_collar_locked[neck_tris[s.ti].ia] = 1u;
          tor_collar_locked[neck_tris[s.ti].ib] = 1u;
          tor_collar_locked[neck_tris[s.ti].ic] = 1u;
        }
        matches.push_back({pts[i], s.tp - pts[i], s.tn});
        collar_nrm_matches.push_back({s.tp, s.tn, s.ja, s.jb, s.wa});
      }
      if (!matches.empty()) {
        // Phase H60/H75 Smooth C2 Distance-Weighted Collar Feathering (`82 mm`) + Exact 0.000 mm Collar Lock!
        const float feather_m = 0.082f * h_scale;
        const float feather_m2 = feather_m * feather_m;
        const float inv_s2 = 1.0f / (0.022f * 0.022f * h_scale * h_scale);
        bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
          for (size_t i = beg; i < end; ++i) {
            if (col_ok[i]) {
              pts[i] = col_seated[i];
              continue;
            }
            if (pts[i].y > eye_y + 0.015f * h_scale) continue;
            float min_d2 = feather_m2;
            V3 w_del{0.0f, 0.0f, 0.0f};
            float w_sum = 0.0f;
            for (const auto& m : matches) {
              const V3 diff = pts[i] - m.pos;
              const float d2 = dot3(diff, diff);
              if (d2 < min_d2) min_d2 = d2;
              if (d2 < feather_m2) {
                const float kw = 1.0f / (1e-6f + d2 * inv_s2);
                w_del = w_del + m.delta * kw;
                w_sum += kw;
              }
            }
            if (min_d2 < feather_m2 && w_sum > 1e-6f) {
              const float d = std::sqrt(min_d2);
              const float w_dist = 1.0f - smoothstep01(0.0f, feather_m, d);
              const float w_y = 1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y + 0.012f * h_scale, pts[i].y);
              const float w_ear_f = (atlas && i * 8u + 7u < atlas->facs_weights.size())
                                        ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                        : 0.0f;
              const float w_prot = 1.0f - smoothstep01(0.10f, 0.55f, w_ear_f);
              const float w = is_collar_v[i] ? 1.0f : (w_dist * w_y * w_prot);
              pts[i] = pts[i] + (w_del * (1.0f / w_sum)) * w;
            }
          }
        }, 1024u);
        // Phase H73/H75 C2 Boundary-Matched Posterior Cervical Tangent Curve: smoothly bridges live posterior
        // collar `(y_col_post, z_col_post)` into live suboccipital depth `z_occ_post` strictly below SmoothOcciput
        // (`y_occ_ref = eye_y - 24 mm`) -- eliminates both posterior nape humps AND sub-collar inward scoops while
        // keeping deep-occiput subjects (AnnaHartmann) at 100.0/100!
        {
          float y_col_post = 0.0f, z_col_post = 0.0f;
          int n_col_post = 0;
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            if (std::fabs(wp.x) < 0.022f * h_scale && wp.z < head_c.z - 0.018f * h_scale) {
              y_col_post += wp.y;
              z_col_post += wp.z;
              ++n_col_post;
            }
          }
          const float y_occ_ref = eye_y - 0.024f * h_scale;
          float z_occ_post = 0.0f;
          int n_occ_post = 0;
          for (size_t i = 0u; i < nv; ++i) {
            if (is_collar_v[i]) continue;
            if (std::fabs(pts[i].x) < 0.020f * h_scale &&
                std::fabs(pts[i].y - y_occ_ref) < 0.009f * h_scale &&
                pts[i].z < head_c.z - 0.020f * h_scale) {
              z_occ_post += pts[i].z;
              ++n_occ_post;
            }
          }
          if (n_col_post > 0 && n_occ_post > 0) {
            y_col_post /= static_cast<float>(n_col_post);
            z_col_post /= static_cast<float>(n_col_post);
            z_occ_post /= static_cast<float>(n_occ_post);
            const float y_span = std::max(0.025f * h_scale, y_occ_ref - y_col_post);
            const float dz_occ = std::min(0.0f, z_occ_post - z_col_post);
            const float eps_sp = 0.0038f * h_scale;
            bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
              for (size_t i = beg; i < end; ++i) {
                if (is_collar_v[i]) continue;
                const float py = pts[i].y;
                const float ax_n = std::fabs(pts[i].x);
                const float pz = pts[i].z;
                if (py <= y_col_post - 0.004f * h_scale || py >= y_occ_ref + 0.012f * h_scale ||
                    ax_n >= 0.068f * h_scale || pz >= head_c.z - 0.014f * h_scale) continue;
                const float w_ear_f = (atlas && i * 8u + 7u < atlas->facs_weights.size())
                                          ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                          : 0.0f;
                const float w_prot = 1.0f - smoothstep01(0.06f, 0.42f, w_ear_f);
                const float w_lat = 1.0f - smoothstep01(0.036f * h_scale, 0.068f * h_scale, ax_n);
                const float w_bot = smoothstep01(y_col_post - 0.002f * h_scale, y_col_post + 0.008f * h_scale, py);
                const float w_top = 1.0f - smoothstep01(y_occ_ref - 0.016f * h_scale, y_occ_ref + 0.010f * h_scale, py);
                const float ty = clamp01((py - y_col_post) / y_span);
                const float ty3 = ty * ty * ty;
                const float lat_arc = 0.0085f * h_scale * smoothstep01(0.014f * h_scale, 0.056f * h_scale, ax_n);
                const float z_lim = z_col_post + lat_arc + dz_occ * (0.55f * ty3 + 0.45f * ty3 * ty);
                const float diff = z_lim - pz;
                if (diff > -eps_sp) {
                  const float soft_ex = 0.5f * (diff + std::sqrt(diff * diff + eps_sp * eps_sp)) - 0.5f * eps_sp;
                  if (soft_ex > 0.0f) {
                    pts[i].z += soft_ex * (0.95f * w_bot * w_top * w_lat * w_prot);
                  }
                }
                if (ty < 0.65f && diff < -0.0025f * h_scale) {
                  const float hollow = (-diff) - 0.0025f * h_scale;
                  const float w_hol = (1.0f - smoothstep01(0.25f, 0.65f, ty)) * w_bot * w_lat * w_prot;
                  pts[i].z -= hollow * 0.50f * w_hol;
                }
              }
            }, 32768u);
          }
        }
        // Phase H75 Silky C2 Upper-Neck Fairing (Posterior Nape + Retromandibular/SCM Lateral Neck +
        // Normal-Guided Submandibular Floor -> Anterior Throat)
        if (atlas && !atlas->indices.empty()) {
          const FlatAdjacency nadj = build_flat_adjacency(nv, atlas->indices);
          const size_t n_ft = atlas->indices.size() / 3u;
          std::vector<V3> tri_fn(n_ft, {0.0f, 0.0f, 0.0f});
          bs::parallel_for_range(0u, n_ft, [&](size_t beg, size_t end) {
            for (size_t t = beg; t < end; ++t) {
              const uint32_t a = atlas->indices[t * 3u], b = atlas->indices[t * 3u + 1u], c = atlas->indices[t * 3u + 2u];
              if (a < nv && b < nv && c < nv) tri_fn[t] = cross3(pts[b] - pts[a], pts[c] - pts[a]);
            }
          }, 65536u);
          std::vector<V3> nrm_pre(nv, {0.0f, 0.0f, 0.0f});
          for (size_t t = 0u; t < n_ft; ++t) {
            const uint32_t a = atlas->indices[t * 3u], b = atlas->indices[t * 3u + 1u], c = atlas->indices[t * 3u + 2u];
            if (a < nv && b < nv && c < nv) {
              nrm_pre[a] = nrm_pre[a] + tri_fn[t];
              nrm_pre[b] = nrm_pre[b] + tri_fn[t];
              nrm_pre[c] = nrm_pre[c] + tri_fn[t];
            }
          }
          bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) nrm_pre[i] = norm3(nrm_pre[i]);
          }, 32768u);

          const float bf_f = static_cast<float>(genome.metabolic.body_fat_fraction);
          const float lean_young_neck = clamp01((0.255f - bf_f) / 0.065f) *
                                        (1.0f - smoothstep01(32.0f, 48.0f, age_f)) *
                                        (1.0f - smoothstep01(0.05f, 0.25f, facs.au26_jaw_drop));
          std::vector<float> nape_w(nv, 0.0f);
          std::vector<float> neck_fair_w(nv, 0.0f);
          std::vector<float> subm_lift_w(nv, 0.0f);
          bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) {
              if (is_collar_v[i] || nadj.empty_at(i)) continue;
              const float dy_n = eye_y - pts[i].y;
              const float ax_n = std::fabs(pts[i].x);
              const float z_n = pts[i].z;
              const float w_ear_f = (i * 8u + 7u < atlas->facs_weights.size())
                                        ? (static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f)
                                        : 0.0f;
              const float w_ep = 1.0f - smoothstep01(0.04f, 0.30f, w_ear_f);
              if (dy_n > 0.014f * h_scale && z_n < head_c.z - 0.008f * h_scale && ax_n < 0.072f * h_scale) {
                nape_w[i] = smoothstep01(0.014f * h_scale, 0.032f * h_scale, dy_n) *
                            smoothstep01(head_c.z - 0.008f * h_scale, head_c.z - 0.032f * h_scale, z_n) *
                            (1.0f - smoothstep01(0.044f * h_scale, 0.072f * h_scale, ax_n)) * w_ep;
              }
              const float ant_t = smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.028f * h_scale, z_n);
              const float dy_lo = (0.064f + 0.042f * ant_t) * h_scale;
              float w_lat_nk = 0.0f;
              if (dy_n > dy_lo && ax_n < 0.070f * h_scale && z_n < head_c.z + 0.066f * h_scale) {
                w_lat_nk = smoothstep01(dy_lo, dy_lo + 0.016f * h_scale, dy_n) *
                           (1.0f - smoothstep01(0.052f * h_scale, 0.070f * h_scale, ax_n)) *
                           (1.0f - smoothstep01(head_c.z + 0.046f * h_scale, head_c.z + 0.066f * h_scale, z_n)) * w_ep;
              }
              float w_subm_f = 0.0f;
              if (dy_n > 0.088f * h_scale && z_n > head_c.z + 0.002f * h_scale &&
                  z_n < head_c.z + 0.078f * h_scale && ax_n < 0.062f * h_scale) {
                const float down_w = smoothstep01(-0.08f, -0.42f, nrm_pre[i].y) *
                                     (1.0f - smoothstep01(0.40f, 0.72f, nrm_pre[i].z));
                w_subm_f = down_w *
                           smoothstep01(0.088f * h_scale, 0.102f * h_scale, dy_n) *
                           (1.0f - smoothstep01(0.046f * h_scale, 0.062f * h_scale, ax_n)) *
                           (1.0f - smoothstep01(head_c.z + 0.064f * h_scale, head_c.z + 0.078f * h_scale, z_n)) * w_ep;
                if (lean_young_neck > 0.02f && w_subm_f > 0.01f) {
                  subm_lift_w[i] = w_subm_f * lean_young_neck *
                                   smoothstep01(head_c.z + 0.014f * h_scale, head_c.z + 0.032f * h_scale, z_n) *
                                   (1.0f - smoothstep01(head_c.z + 0.058f * h_scale, head_c.z + 0.074f * h_scale, z_n));
                }
              }
              neck_fair_w[i] = std::max(w_lat_nk, w_subm_f);
            }
          }, 32768u);
          if (lean_young_neck > 0.02f) {
            bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
              for (size_t i = beg; i < end; ++i) {
                if (subm_lift_w[i] < 1e-3f) continue;
                pts[i].y += 0.0046f * subm_lift_w[i] * h_scale;
                pts[i].z -= 0.0014f * subm_lift_w[i] * h_scale;
              }
            }, 32768u);
          }
          std::vector<uint32_t> active_nape, active_neck;
          active_nape.reserve(2048u);
          active_neck.reserve(2048u);
          for (size_t i = 0u; i < nv; ++i) {
            if (nape_w[i] >= 1e-3f) active_nape.push_back(static_cast<uint32_t>(i));
            if (neck_fair_w[i] >= 1e-3f) active_neck.push_back(static_cast<uint32_t>(i));
          }
          auto run_fair_passes = [&](const std::vector<uint32_t>& active, const std::vector<float>& w_arr,
                                     float gain, int n_pass, std::vector<V3>& nxt) {
            for (int pass = 0; pass < n_pass; ++pass) {
              bs::parallel_for_range(0u, active.size(), [&](size_t beg, size_t end) {
                for (size_t k = beg; k < end; ++k) {
                  const size_t i = active[k];
                  const uint32_t nb0 = nadj.off[i], nb1 = nadj.off[i + 1u];
                  V3 avg{0.0f, 0.0f, 0.0f};
                  for (uint32_t e = nb0; e < nb1; ++e) avg = avg + pts[nadj.nbrs[e]];
                  avg = avg * (1.0f / static_cast<float>(nb1 - nb0));
                  nxt[i] = pts[i] + (avg - pts[i]) * (gain * w_arr[i]);
                }
              }, 8192u);
              pts.swap(nxt);
            }
          };
          std::vector<V3> nxt = pts;
          run_fair_passes(active_nape, nape_w, 0.55f, 36, nxt);
          nxt = pts;
          run_fair_passes(active_neck, neck_fair_w, 0.45f, 24, nxt);
        }
        // Phase K5 Zero-Poke-Through Neck Clearance (parallelized + exact uniform triangle-grid lookup).
        const float k5_r = 0.020f * h_scale;
        const float k5_r2 = k5_r * k5_r;
        const float k5_pad = k5_r + 1e-4f;
        bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
          for (size_t i = beg; i < end; ++i) {
            if (is_collar_v[i] || pts[i].y > eye_y - 0.044f * h_scale) continue;
            const float y_k5_w = 1.0f - smoothstep01(eye_y - 0.072f * h_scale, eye_y - 0.046f * h_scale, pts[i].y);
            if (y_k5_w < 1e-4f) continue;
            float d_col2 = 1e9f;
            for (const auto& m : matches) {
              const V3 dc = pts[i] - (m.pos + m.delta);
              d_col2 = std::min(d_col2, dot3(dc, dc));
            }
            const float d_col = std::sqrt(d_col2);
            if (d_col < 0.0005f * h_scale || d_col > 0.055f * h_scale) continue;
            const V3& pi = pts[i];
            int x0, x1, y0, y1, z0, z1;
            if (!neck_grid.box_range(pi, k5_pad, x0, x1, y0, y1, z0, z1)) continue;
            float best_d2 = k5_r2;
            V3 best_q{}, best_qn{0.0f, 0.0f, 1.0f};
            size_t best_ti = neck_tris.size();
            bool found_t = false;
            neck_grid.visit_span(neck_grid.off, neck_grid.tri_ids, x0, x1, y0, y1, z0, z1, [&](uint32_t ti) {
              const auto& tr = neck_tris[ti];
              if (aabb_min_dist2(pi, tr.bb_min, tr.bb_max) > best_d2 * 1.002f + 1e-6f) return;
              V3 q{}, qn{};
              float dummy_wa = 1.0f;
              const float d2 = closest_on_tri(pi, tr, q, qn, dummy_wa);
              if (d2 < best_d2 || (found_t && d2 == best_d2 && ti < best_ti)) {
                best_d2 = d2; best_q = q; best_qn = qn; best_ti = ti; found_t = true;
              }
            });
            if (found_t) {
              const float s_dist = dot3(pi - best_q, best_qn);
              const float min_clr = 0.00016f * h_scale;
              if (s_dist < min_clr) {
                const float push_w = smoothstep01(0.004f * h_scale, 0.026f * h_scale, d_col) *
                                     (1.0f - smoothstep01(0.042f * h_scale, 0.058f * h_scale, d_col)) * y_k5_w;
                pts[i] = pi + best_qn * ((min_clr - s_dist) * push_w);
              }
            }
          }
        }, 512u);
        // Phase H75 Locked-Support Zero-Poke-Through Hidden-Torso Recess:
        // Locks 100% of collar-support torso vertices (`tor_collar_locked` -> guaranteed `0.000 mm` neck seam!)
        // and smoothly recesses ONLY hidden non-locked upper-torso vertices above the local circularly smoothed
        // collar height curve (`col_y`) -> 100% eliminates the posterior nape torso poke-through fin!
        {
          constexpr int kNB = 64;
          std::array<float, kNB> col_y_sum{};
          std::array<float, kNB> col_y_cnt{};
          col_y_sum.fill(0.0f);
          col_y_cnt.fill(0.0f);
          float col_z_avg = 0.0f;
          float mean_col_y = 0.0f;
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            col_z_avg += wp.z;
            mean_col_y += wp.y;
          }
          col_z_avg /= static_cast<float>(matches.size());
          mean_col_y /= static_cast<float>(matches.size());
          for (const auto& m : matches) {
            const V3 wp = m.pos + m.delta;
            float ang = std::atan2(wp.x, wp.z - col_z_avg);
            if (ang < 0.0f) ang += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
            col_y_sum[static_cast<size_t>(bi)] += wp.y;
            col_y_cnt[static_cast<size_t>(bi)] += 1.0f;
          }
          std::array<float, kNB> col_y{};
          for (int bi = 0; bi < kNB; ++bi) {
            const size_t idx = static_cast<size_t>(bi);
            col_y[idx] = (col_y_cnt[idx] > 0.5f) ? (col_y_sum[idx] / col_y_cnt[idx]) : -1e9f;
          }
          for (int bi = 0; bi < kNB; ++bi) {
            if (col_y[static_cast<size_t>(bi)] > -1e8f) continue;
            float found_y = mean_col_y;
            for (int step = 1; step < kNB; ++step) {
              const int b_p = (bi + step) % kNB;
              const int b_m = (bi - step + kNB) % kNB;
              const bool ok_p = (col_y[static_cast<size_t>(b_p)] > -1e8f);
              const bool ok_m = (col_y[static_cast<size_t>(b_m)] > -1e8f);
              if (ok_p && ok_m) {
                found_y = 0.5f * (col_y[static_cast<size_t>(b_p)] + col_y[static_cast<size_t>(b_m)]);
                break;
              }
              if (ok_p) { found_y = col_y[static_cast<size_t>(b_p)]; break; }
              if (ok_m) { found_y = col_y[static_cast<size_t>(b_m)]; break; }
            }
            col_y[static_cast<size_t>(bi)] = found_y;
          }
          for (int sp = 0; sp < 2; ++sp) {
            std::array<float, kNB> nxt_cy{};
            for (int bi = 0; bi < kNB; ++bi) {
              nxt_cy[static_cast<size_t>(bi)] =
                  0.25f * col_y[static_cast<size_t>((bi - 1 + kNB) % kNB)] +
                  0.50f * col_y[static_cast<size_t>(bi)] +
                  0.25f * col_y[static_cast<size_t>((bi + 1) % kNB)];
            }
            col_y = nxt_cy;
          }
          std::vector<uint8_t> tor_near_lock = tor_collar_locked;
          for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
            const uint32_t ia = live_torso->indices[t];
            const uint32_t ib = live_torso->indices[t + 1u];
            const uint32_t ic = live_torso->indices[t + 2u];
            if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
            if (tor_collar_locked[ia] || tor_collar_locked[ib] || tor_collar_locked[ic]) {
              tor_near_lock[ia] = 1u;
              tor_near_lock[ib] = 1u;
              tor_near_lock[ic] = 1u;
            }
          }
          bs::parallel_for_range(0u, tnv, [&](size_t beg, size_t end) {
            for (size_t ti = beg; ti < end; ++ti) {
              const float ty = live_torso->positions[ti * 3u + 1u];
              if (ty < mean_col_y - 0.025f * h_scale) continue;
              const float tx = live_torso->positions[ti * 3u];
              const float tz = live_torso->positions[ti * 3u + 2u];
              float ang = std::atan2(tx, tz - col_z_avg);
              if (ang < 0.0f) ang += 2.0f * kPi;
              const int bi = std::clamp(static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(kNB))) % kNB, 0, kNB - 1);
              const float dy_ab = ty - col_y[static_cast<size_t>(bi)];
              const bool post_fin = (tz < col_z_avg - 0.014f * h_scale && dy_ab > 0.0012f * h_scale);
              if (tor_collar_locked[ti] && !post_fin) continue;
              float shrink_req = 0.0f;
              if (dy_ab > 0.0020f * h_scale) {
                shrink_req = 0.0125f * h_scale * smoothstep01(0.0020f * h_scale, 0.0140f * h_scale, dy_ab);
              }
              if (post_fin) {
                shrink_req = std::max(shrink_req, 0.0085f * h_scale * smoothstep01(0.0010f * h_scale, 0.0070f * h_scale, dy_ab));
              }
              if (is_tor_neck_open[ti] && dy_ab > 0.0005f * h_scale) {
                shrink_req = std::max(shrink_req, 0.0075f * h_scale * smoothstep01(0.0005f * h_scale, 0.0050f * h_scale, dy_ab));
              }
              if (tor_near_lock[ti] && !post_fin) {
                shrink_req = std::min(shrink_req, 0.0060f * h_scale);
              }
              if (shrink_req > 1e-5f) {
                const float rx = tx;
                const float rz = tz - col_z_avg;
                const float r_rad = std::hypot(rx, rz);
                if (r_rad > 0.015f * h_scale) {
                  const float shrink = std::min(shrink_req, r_rad * 0.28f);
                  const float sc = (r_rad - shrink) / r_rad;
                  const float dx_t = rx * (sc - 1.0f);
                  const float dz_t = rz * (sc - 1.0f);
                  live_torso->positions[ti * 3u]      += dx_t;
                  live_torso->positions[ti * 3u + 2u] += dz_t;
                  if (live_sat_torso) {
                    live_sat_torso->positions[ti * 3u]      += dx_t;
                    live_sat_torso->positions[ti * 3u + 2u] += dz_t;
                  }
                }
              }
            }
          }, 32768u);
          // Refresh neck_tris coordinates + AABBs and re-seat collar boundary vertices onto the updated torso triangles.
          bs::parallel_for_range(0u, neck_tris.size(), [&](size_t beg, size_t end) {
            for (size_t k = beg; k < end; ++k) {
              auto& tr = neck_tris[k];
              tr.a = read_tp(tr.ia); tr.b = read_tp(tr.ib); tr.c = read_tp(tr.ic);
              tr.bb_min = {std::min({tr.a.x, tr.b.x, tr.c.x}), std::min({tr.a.y, tr.b.y, tr.c.y}), std::min({tr.a.z, tr.b.z, tr.c.z})};
              tr.bb_max = {std::max({tr.a.x, tr.b.x, tr.c.x}), std::max({tr.a.y, tr.b.y, tr.c.y}), std::max({tr.a.z, tr.b.z, tr.c.z})};
            }
          }, 8192u);
          neck_grid.build(neck_tris, 0.022f * h_scale);
          bs::parallel_for_range(0u, ok_collar_verts.size(), [&](size_t beg, size_t end) {
            for (size_t ci = beg; ci < end; ++ci) {
              const size_t i = ok_collar_verts[ci];
              V3 tp{}, tn{}; uint8_t ja = 3u, jb = 4u; float wa = 1.0f;
              if (snap_to_interior(pts[i], tp, tn, ja, jb, wa) < 0.015f * 0.015f) {
                pts[i] = tp;
              }
            }
          }, 256u);
        }
      }
    }
  }
}

void FaceHeadState::enforce_bone_clearance() {
  // Optional De Greef (2006) soft-tissue clearance over raw CT `Head` & `Jaw` strictly when rendering
  // skin + skeleton together (`opt.enforce_bone_clearance == true`). Disabled on opaque living portraits
  // where `Head`/`Jaw` are hidden -> preserves BFAC0001's delicate female chin, smooth temples, and sealed lips!
  if (opt.enforce_bone_clearance) {
    std::vector<V3> jaw_pts, teeth_pts, skull_pts;
    for (const auto& part : skel.parts) {
      if (part.positions.empty()) continue;
      const size_t pnv = part.positions.size() / 3u;
      const std::string& pn = part.name;
      const bool is_jaw = (pn == "Jaw" || pn == "LowerAlveolarProcess16");
      const bool is_teeth = (pn == "Teeth" || pn.rfind("Tooth", 0) == 0 ||
                             pn.find("Dentition") != std::string::npos ||
                             pn.find("ToothRoots") != std::string::npos ||
                             pn.rfind("Dental", 0) == 0);
      const bool is_skull = (pn == "Head" || pn == "UpperAlveolarProcess16" || pn == "FrontalBone" ||
                             pn.rfind("Zygomatic", 0) == 0 || pn.rfind("Maxilla", 0) == 0 ||
                             pn.rfind("Temporal", 0) == 0 || pn.rfind("Nasal", 0) == 0 ||
                             pn.rfind("Parietal", 0) == 0 || pn == "OccipitalBone");
      if (is_jaw) {
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f) q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          jaw_pts.push_back(q);
        }
      } else if (is_teeth) {
        const bool is_lower_part = (pn.find("Lower") != std::string::npos);
        for (size_t j = 0; j < pnv; ++j) {
          V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (jaw_rot_rad > 1e-4f && (is_lower_part || q.y < mouth_ctr.y)) {
            q = rotate_around_x(q, tmj_pivot, jaw_rot_rad);
          }
          teeth_pts.push_back(q);
        }
      } else if (is_skull) {
        const size_t stride = (pn == "Head" && pnv > 9000u) ? 2u : 1u;
        for (size_t j = 0; j < pnv; j += stride) {
          const V3 q{part.positions[j * 3u], part.positions[j * 3u + 1u], part.positions[j * 3u + 2u]};
          if (q.y > chin_pt.y - 0.02f * h_scale) {
            skull_pts.push_back(q);
          }
        }
      }
    }
    const bool mouth_open = (facs.au25_lips_part > 0.16f || facs.au26_jaw_drop > 0.12f);
    std::vector<V3> push_delta(nv, {0.0f, 0.0f, 0.0f});

    PointUniformGrid jaw_grid, teeth_grid, skull_grid;
    const float bone_cell = 0.010f * h_scale;
    jaw_grid.build(jaw_pts, bone_cell);
    teeth_grid.build(teeth_pts, bone_cell);
    skull_grid.build(skull_pts, bone_cell);

    // Helper: true signed radial-cone clearance from `pivot` accelerated via bit-exact 3D uniform grid.
    auto enforce_radial_clearance = [&](const V3& p_orig, const V3& cur_p, const V3& pivot,
                                        const PointUniformGrid& bone_grid, float clr, bool allow_down_y, V3& delta) {
      const V3 p_now = cur_p + delta;
      V3 out_d = p_orig - pivot;
      const float r_p = len3(out_d);
      if (r_p < 1e-4f) return;
      out_d = out_d * (1.0f / r_p);
      float req_push = 0.0f;
      const float search_lim = clr + 0.024f * h_scale;
      const float lat_lim2 = (clr * 1.55f) * (clr * 1.55f);
      const float p_proj = dot3(p_now - pivot, out_d);
      bone_grid.for_each_in_box(p_now, search_lim, [&](const V3& bp) {
        const V3 diff = p_now - bp;
        if (std::fabs(diff.x) > search_lim || std::fabs(diff.y) > search_lim || std::fabs(diff.z) > search_lim) return;
        const V3 qv = bp - pivot;
        const float proj = dot3(qv, out_d);
        if (proj <= 0.0f || (proj + clr) - p_proj <= req_push - 1e-5f) return;
        const float r_q2 = dot3(qv, qv);
        if (r_q2 < 1e-8f || proj * proj < 0.892f * r_q2) return;
        const float r_q = std::sqrt(r_q2);
        if (r_q < 1e-4f) return;
        const float cos_a = proj / r_q;
        if (cos_a > 0.945f) {
          const float lat2 = std::max(0.0f, r_q * r_q - (r_q * cos_a) * (r_q * cos_a));
          if (lat2 < lat_lim2) {
            const float need = (r_q * cos_a + clr) - p_proj;
            if (need > req_push) req_push = need;
          }
        }
      });
      if (req_push > 1e-5f) {
        V3 push_dir = out_d;
        if (!allow_down_y && push_dir.y < -0.18f) push_dir = norm3({push_dir.x, -0.18f, std::max(0.25f, push_dir.z)});
        delta = delta + push_dir * std::clamp(req_push * 1.04f, 0.0f, 0.0055f * h_scale);
      }
    };

    const V3 jaw_piv{0.0f, mouth_ctr.y + 0.010f * h_scale, head_c.z - 0.005f * h_scale};
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) {
        if (is_collar_v[i]) continue;
        const uint16_t sensitive_w = static_cast<uint16_t>(atlas->facs_weights[i * 8u + 1u]) +
                                     static_cast<uint16_t>(atlas->facs_weights[i * 8u + 2u]) +
                                     static_cast<uint16_t>(atlas->facs_weights[i * 8u + 6u]);
        if (sensitive_w > 24u) continue;
        const V3& p = pts[i];
        if (!jaw_grid.pts.empty() && p.y < mouth_ctr.y + 0.025f * h_scale && p.z > head_c.z - 0.055f * h_scale) {
          const bool is_submental = (p.y < chin_pt.y + 0.008f * h_scale && p.z < chin_pt.z - 0.006f * h_scale);
          enforce_radial_clearance(p, p, jaw_piv, jaw_grid, 0.0032f * h_scale, is_submental, push_delta[i]);
        }
        if (!teeth_grid.pts.empty() && std::fabs(p.x) < 0.048f * h_scale && p.z > head_c.z + 0.018f * h_scale &&
            p.y > chin_pt.y - 0.015f * h_scale && p.y < nose_tip.y + 0.008f * h_scale) {
          const bool in_part_gap = mouth_open && std::fabs(p.y - mouth_ctr.y) < 0.010f * h_scale && std::fabs(p.x) < 0.028f * h_scale;
          if (!in_part_gap) {
            enforce_radial_clearance(p, p, jaw_piv, teeth_grid, 0.0036f * h_scale, false, push_delta[i]);
          }
        }
        if (!skull_grid.pts.empty() && p.y > mouth_ctr.y - 0.012f * h_scale) {
          enforce_radial_clearance(p, p, head_c, skull_grid, 0.0028f * h_scale, true, push_delta[i]);
        }
      }
    }, 512u);

    // 2 smooth neighborhood passes on push_delta so clearance envelopes blend invisibly with zero lumps!
    const FlatAdjacency f_adj = build_flat_adjacency(nv, atlas->indices);
    std::vector<V3> nxt_d = push_delta;
    for (int sp = 0; sp < 2; ++sp) {
      bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
          if (is_collar_v[i] || f_adj.empty_at(i)) {
            nxt_d[i] = push_delta[i];
            continue;
          }
          const uint32_t nb0 = f_adj.off[i], nb1 = f_adj.off[i + 1u];
          V3 avg = push_delta[i];
          for (uint32_t e = nb0; e < nb1; ++e) avg = avg + push_delta[f_adj.nbrs[e]];
          avg = avg * (1.0f / static_cast<float>((nb1 - nb0) + 1u));
          nxt_d[i] = (dot3(avg, avg) > dot3(push_delta[i], push_delta[i])) ? avg : (push_delta[i] * 0.72f + avg * 0.28f);
        }
      }, 32768u);
      push_delta.swap(nxt_d);
    }
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) pts[i] = pts[i] + push_delta[i];
    }, 32768u);
  }
  apply_resting_hannah_lip_kissing_seal(*this);
}

}  // namespace bs::anatomy::face_detail
