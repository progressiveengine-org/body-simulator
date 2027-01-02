// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: 8-Bin Surface Area Heuristic (SAH) Flat BVH Builder & Watertight Ray-Triangle Traversal.
 */
#include "core/parallel_for.h"
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_math_bvh.h"

#include <chrono>
#include <numeric>

namespace bs::render {

using namespace pt_detail;

namespace {

struct Aabb {
  V3 mn{1e30f, 1e30f, 1e30f};
  V3 mx{-1e30f, -1e30f, -1e30f};
  void grow(const V3& p) noexcept {
    mn = vmin3(mn, p);
    mx = vmax3(mx, p);
  }
  void grow(const Aabb& b) noexcept {
    mn = vmin3(mn, b.mn);
    mx = vmax3(mx, b.mx);
  }
  float half_area() const noexcept {
    const V3 e = mx - mn;
    if (e.x < 0.0f || e.y < 0.0f || e.z < 0.0f) return 0.0f;
    return e.x * e.y + e.y * e.z + e.z * e.x;
  }
};

struct PrimInfo {
  Aabb bounds{};
  V3 centroid{};
};

struct SahBin {
  Aabb bounds{};
  uint32_t count = 0u;
};

constexpr int kSahBins = 8;
constexpr int kMaxBvhDepth = 60;

struct alignas(64) SliceBins {
  SahBin bins[3][kSahBins]{};
};

struct alignas(64) SlicePartStats {
  uint32_t left_cnt = 0u;
  Aabb lnb{};
  Aabb lcb{};
  Aabb rnb{};
  Aabb rcb{};
};

struct SahSplitPlan {
  int axis = -1;
  float split = 0.0f;
};

inline SahSplitPlan eval_sah_bins(
    const SahBin (&bins)[3][kSahBins],
    const Aabb& nb,
    const Aabb& cb,
    uint32_t tri_count) noexcept {
  const float nb_area = nb.half_area();
  float best_cost = nb_area * static_cast<float>(tri_count);
  SahSplitPlan plan{};
  const float cmin_a[3] = {cb.mn.x, cb.mn.y, cb.mn.z};
  const float cmax_a[3] = {cb.mx.x, cb.mx.y, cb.mx.z};

  for (int axis = 0; axis < 3; ++axis) {
    const float span = cmax_a[axis] - cmin_a[axis];
    if (span < 1e-6f) continue;

    float left_area[kSahBins - 1]{};
    uint32_t left_cnt[kSahBins - 1]{};
    Aabb lbox{};
    uint32_t lsum = 0u;
    for (int i = 0; i < kSahBins - 1; ++i) {
      lsum += bins[axis][i].count;
      lbox.grow(bins[axis][i].bounds);
      left_cnt[i] = lsum;
      left_area[i] = lbox.half_area();
    }

    Aabb rbox{};
    uint32_t rsum = 0u;
    for (int i = kSahBins - 1; i >= 1; --i) {
      rsum += bins[axis][i].count;
      rbox.grow(bins[axis][i].bounds);
      const uint32_t lc = left_cnt[i - 1];
      if (lc == 0u || rsum == 0u) continue;
      const float cost = 0.5f * nb_area +
                         left_area[i - 1] * static_cast<float>(lc) +
                         rbox.half_area() * static_cast<float>(rsum);
      if (cost < best_cost) {
        best_cost = cost;
        plan.axis = axis;
        plan.split = cmin_a[axis] + span * (static_cast<float>(i) / static_cast<float>(kSahBins));
      }
    }
  }
  return plan;
}

inline void bin_range_fused(
    const std::vector<uint32_t>& tri_indices,
    const std::vector<PrimInfo>& prims,
    uint32_t beg,
    uint32_t end,
    const Aabb& cb,
    SahBin (&bins)[3][kSahBins]) noexcept {
  const float sx = cb.mx.x - cb.mn.x;
  const float sy = cb.mx.y - cb.mn.y;
  const float sz = cb.mx.z - cb.mn.z;
  const float scx = (sx >= 1e-6f) ? (static_cast<float>(kSahBins) / sx) : 0.0f;
  const float scy = (sy >= 1e-6f) ? (static_cast<float>(kSahBins) / sy) : 0.0f;
  const float scz = (sz >= 1e-6f) ? (static_cast<float>(kSahBins) / sz) : 0.0f;
  const float mx = cb.mn.x, my = cb.mn.y, mz = cb.mn.z;

  if (scx > 0.0f && scy > 0.0f && scz > 0.0f) {
    for (uint32_t i = beg; i < end; ++i) {
      const PrimInfo& p = prims[tri_indices[i]];
      const int bx = std::clamp(static_cast<int>((p.centroid.x - mx) * scx), 0, kSahBins - 1);
      bins[0][bx].bounds.grow(p.bounds);
      ++bins[0][bx].count;
      const int by = std::clamp(static_cast<int>((p.centroid.y - my) * scy), 0, kSahBins - 1);
      bins[1][by].bounds.grow(p.bounds);
      ++bins[1][by].count;
      const int bz = std::clamp(static_cast<int>((p.centroid.z - mz) * scz), 0, kSahBins - 1);
      bins[2][bz].bounds.grow(p.bounds);
      ++bins[2][bz].count;
    }
    return;
  }
  for (uint32_t i = beg; i < end; ++i) {
    const PrimInfo& p = prims[tri_indices[i]];
    if (scx > 0.0f) {
      const int bx = std::clamp(static_cast<int>((p.centroid.x - mx) * scx), 0, kSahBins - 1);
      bins[0][bx].bounds.grow(p.bounds);
      ++bins[0][bx].count;
    }
    if (scy > 0.0f) {
      const int by = std::clamp(static_cast<int>((p.centroid.y - my) * scy), 0, kSahBins - 1);
      bins[1][by].bounds.grow(p.bounds);
      ++bins[1][by].count;
    }
    if (scz > 0.0f) {
      const int bz = std::clamp(static_cast<int>((p.centroid.z - mz) * scz), 0, kSahBins - 1);
      bins[2][bz].bounds.grow(p.bounds);
      ++bins[2][bz].count;
    }
  }
}

// Single-node fused 3-axis 8-bin SAH split and in-place Hoare partition computing child bounds in one pass.
bool split_bvh_node_local(
    std::vector<uint32_t>& tri_indices,
    const std::vector<PrimInfo>& prims,
    uint32_t first,
    uint32_t count,
    const Aabb& nb,
    const Aabb& cb,
    int depth,
    uint32_t& out_left_count,
    Aabb& out_lnb,
    Aabb& out_lcb,
    Aabb& out_rnb,
    Aabb& out_rcb) noexcept {
  if (count <= 4u || depth >= kMaxBvhDepth) return false;

  SahBin bins[3][kSahBins]{};
  bin_range_fused(tri_indices, prims, first, first + count, cb, bins);
  const SahSplitPlan plan = eval_sah_bins(bins, nb, cb, count);
  if (plan.axis < 0) return false;

  out_lnb = {}; out_lcb = {};
  out_rnb = {}; out_rcb = {};
  uint32_t i = first;
  uint32_t j = first + count - 1u;
  while (i <= j) {
    const PrimInfo& p = prims[tri_indices[i]];
    const float cv = (plan.axis == 0) ? p.centroid.x : ((plan.axis == 1) ? p.centroid.y : p.centroid.z);
    if (cv < plan.split) {
      out_lnb.grow(p.bounds);
      out_lcb.grow(p.centroid);
      ++i;
    } else {
      out_rnb.grow(p.bounds);
      out_rcb.grow(p.centroid);
      std::swap(tri_indices[i], tri_indices[j]);
      if (j == 0u) break;
      --j;
    }
  }
  const uint32_t left_count = i - first;
  if (left_count == 0u || left_count == count) return false;
  out_left_count = left_count;
  return true;
}

// Deterministic parallel SAH binning + 2-pass count/scatter partition from `src_indices` into `dst_indices`
// (zero copy-back barrier via ping-pong buffers, zero per-node heap allocs when buffers are reused!).
bool split_bvh_node_parallel(
    const std::vector<uint32_t>& src_indices,
    std::vector<uint32_t>& dst_indices,
    const std::vector<PrimInfo>& prims,
    uint32_t first,
    uint32_t count,
    const Aabb& nb,
    const Aabb& cb,
    int depth,
    size_t n_threads,
    std::vector<SliceBins>& slice_bins,
    std::vector<SlicePartStats>& stats,
    std::vector<uint32_t>& left_off,
    std::vector<uint32_t>& right_off,
    uint32_t& out_left_count,
    Aabb& out_lnb,
    Aabb& out_lcb,
    Aabb& out_rnb,
    Aabb& out_rcb) {
  if (count <= 4u || depth >= kMaxBvhDepth) return false;

  const size_t n_slices = std::clamp<size_t>(count / 4096u, n_threads, std::min<size_t>(n_threads * 2u, 32u));
  slice_bins.assign(n_slices, SliceBins{});
  bs::parallel_for(0u, n_slices, [&](size_t s) {
    const uint32_t sb = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * s) / n_slices);
    const uint32_t se = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * (s + 1u)) / n_slices);
    bin_range_fused(src_indices, prims, sb, se, cb, slice_bins[s].bins);
  }, 1u);

  SahBin bins[3][kSahBins]{};
  for (size_t s = 0u; s < n_slices; ++s) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < kSahBins; ++b) {
        bins[a][b].bounds.grow(slice_bins[s].bins[a][b].bounds);
        bins[a][b].count += slice_bins[s].bins[a][b].count;
      }
    }
  }
  const SahSplitPlan plan = eval_sah_bins(bins, nb, cb, count);
  if (plan.axis < 0) return false;

  stats.assign(n_slices, SlicePartStats{});
  bs::parallel_for(0u, n_slices, [&](size_t s) {
    const uint32_t sb = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * s) / n_slices);
    const uint32_t se = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * (s + 1u)) / n_slices);
    auto& st = stats[s];
    for (uint32_t i = sb; i < se; ++i) {
      const PrimInfo& p = prims[src_indices[i]];
      const float cv = (plan.axis == 0) ? p.centroid.x : ((plan.axis == 1) ? p.centroid.y : p.centroid.z);
      if (cv < plan.split) {
        ++st.left_cnt;
        st.lnb.grow(p.bounds);
        st.lcb.grow(p.centroid);
      } else {
        st.rnb.grow(p.bounds);
        st.rcb.grow(p.centroid);
      }
    }
  }, 1u);

  left_off.resize(n_slices);
  right_off.resize(n_slices);
  uint32_t total_left = 0u;
  out_lnb = {}; out_lcb = {};
  out_rnb = {}; out_rcb = {};
  for (size_t s = 0u; s < n_slices; ++s) {
    left_off[s] = first + total_left;
    total_left += stats[s].left_cnt;
    out_lnb.grow(stats[s].lnb);
    out_lcb.grow(stats[s].lcb);
    out_rnb.grow(stats[s].rnb);
    out_rcb.grow(stats[s].rcb);
  }
  if (total_left == 0u || total_left == count) return false;

  uint32_t total_right = 0u;
  for (size_t s = 0u; s < n_slices; ++s) {
    const uint32_t sb = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * s) / n_slices);
    const uint32_t se = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * (s + 1u)) / n_slices);
    right_off[s] = first + total_left + total_right;
    total_right += (se - sb) - stats[s].left_cnt;
  }

  bs::parallel_for(0u, n_slices, [&](size_t s) {
    const uint32_t sb = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * s) / n_slices);
    const uint32_t se = first + static_cast<uint32_t>((static_cast<uint64_t>(count) * (s + 1u)) / n_slices);
    uint32_t lp = left_off[s];
    uint32_t rp = right_off[s];
    for (uint32_t i = sb; i < se; ++i) {
      const uint32_t ti = src_indices[i];
      const V3& c = prims[ti].centroid;
      const float cv = (plan.axis == 0) ? c.x : ((plan.axis == 1) ? c.y : c.z);
      if (cv < plan.split) dst_indices[lp++] = ti;
      else dst_indices[rp++] = ti;
    }
  }, 1u);

  out_left_count = total_left;
  return true;
}

void build_bvh_recursive(
    std::vector<PtBvhNode>& nodes,
    std::vector<uint32_t>& tri_indices,
    const std::vector<PrimInfo>& prims,
    uint32_t node_idx,
    const Aabb& nb,
    const Aabb& cb,
    int depth) {
  nodes[node_idx].bmin = {nb.mn.x, nb.mn.y, nb.mn.z};
  nodes[node_idx].bmax = {nb.mx.x, nb.mx.y, nb.mx.z};

  const uint32_t first = nodes[node_idx].left_first;
  const uint32_t count = nodes[node_idx].tri_count;
  uint32_t left_count = 0u;
  Aabb lnb{}, lcb{}, rnb{}, rcb{};
  if (!split_bvh_node_local(tri_indices, prims, first, count, nb, cb, depth, left_count, lnb, lcb, rnb, rcb)) {
    if (count > 1u) {
      std::sort(tri_indices.begin() + static_cast<std::ptrdiff_t>(first),
                tri_indices.begin() + static_cast<std::ptrdiff_t>(first + count));
    }
    return;
  }

  const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
  const uint32_t right_idx = left_idx + 1u;
  nodes.emplace_back();
  nodes.emplace_back();
  nodes[left_idx].left_first = first;
  nodes[left_idx].tri_count = left_count;
  nodes[right_idx].left_first = first + left_count;
  nodes[right_idx].tri_count = count - left_count;
  nodes[node_idx].left_first = left_idx;
  nodes[node_idx].tri_count = 0u;

  build_bvh_recursive(nodes, tri_indices, prims, left_idx, lnb, lcb, depth + 1);
  build_bvh_recursive(nodes, tri_indices, prims, right_idx, rnb, rcb, depth + 1);
}

void build_bvh_parallel(
    PtScene& sc,
    const std::vector<PrimInfo>& prims,
    const Aabb& root_nb,
    const Aabb& root_cb) {
  const size_t n_threads = bs::default_num_threads();
  const uint32_t total_prims = sc.nodes[0].tri_count;
  if (n_threads <= 1u || total_prims < 4096u) {
    build_bvh_recursive(sc.nodes, sc.tri_indices, prims, 0u, root_nb, root_cb, 0);
    return;
  }

  // Low-barrier hybrid top-down parallel BVH builder:
  //   1. Huge top-level nodes (>= 48K prims while frontier < 4) use ping-pong parallel binning + scatter (zero copy-back!).
  //   2. Medium frontier waves split all disjoint frontier nodes concurrently in 1 barrier per wave!
  //   3. Balanced frontier subtrees build in parallel in LPT (largest-first) order and stitch in parallel!
  struct FrontierItem {
    uint32_t node_idx = 0u;
    Aabb nb{};
    Aabb cb{};
    int depth = 0;
    bool in_scratch = false;
  };
  const size_t target_frontier = std::clamp<size_t>(n_threads * 4u, 16u, 64u);
  constexpr uint32_t kParNodeThresh = 65536u;
  constexpr uint32_t kMinSplitCount = 1024u;

  std::vector<uint32_t> scratch_indices;
  std::vector<SliceBins> slice_bins;
  std::vector<SlicePartStats> part_stats;
  std::vector<uint32_t> left_off, right_off;
  std::vector<FrontierItem> frontier;
  frontier.reserve(target_frontier + 8u);
  frontier.push_back({0u, root_nb, root_cb, 0, false});

  auto commit_split = [&](uint32_t parent_idx, uint32_t first, uint32_t count, uint32_t left_count,
                          const Aabb& pnb, uint32_t& out_left, uint32_t& out_right) {
    sc.nodes[parent_idx].bmin = {pnb.mn.x, pnb.mn.y, pnb.mn.z};
    sc.nodes[parent_idx].bmax = {pnb.mx.x, pnb.mx.y, pnb.mx.z};
    out_left = static_cast<uint32_t>(sc.nodes.size());
    out_right = out_left + 1u;
    sc.nodes.emplace_back();
    sc.nodes.emplace_back();
    sc.nodes[out_left].left_first = first;
    sc.nodes[out_left].tri_count = left_count;
    sc.nodes[out_right].left_first = first + left_count;
    sc.nodes[out_right].tri_count = count - left_count;
    sc.nodes[parent_idx].left_first = out_left;
    sc.nodes[parent_idx].tri_count = 0u;
  };

  while (frontier.size() < target_frontier) {
    size_t best_pos = frontier.size();
    uint32_t best_cnt = kMinSplitCount;
    for (size_t k = 0u; k < frontier.size(); ++k) {
      const uint32_t c = sc.nodes[frontier[k].node_idx].tri_count;
      if (c > best_cnt && frontier[k].depth < kMaxBvhDepth) {
        best_cnt = c;
        best_pos = k;
      }
    }
    if (best_pos == frontier.size()) break;

    if (best_cnt >= kParNodeThresh && frontier.size() < 4u) {
      if (scratch_indices.empty()) scratch_indices.resize(total_prims);
      const FrontierItem it = frontier[best_pos];
      const uint32_t first = sc.nodes[it.node_idx].left_first;
      const uint32_t count = sc.nodes[it.node_idx].tri_count;
      const auto& src_idx = it.in_scratch ? scratch_indices : sc.tri_indices;
      auto& dst_idx = it.in_scratch ? sc.tri_indices : scratch_indices;
      uint32_t left_count = 0u;
      Aabb lnb{}, lcb{}, rnb{}, rcb{};
      if (split_bvh_node_parallel(src_idx, dst_idx, prims, first, count, it.nb, it.cb, it.depth, n_threads,
                                  slice_bins, part_stats, left_off, right_off, left_count, lnb, lcb, rnb, rcb)) {
        uint32_t l_idx = 0u, r_idx = 0u;
        commit_split(it.node_idx, first, count, left_count, it.nb, l_idx, r_idx);
        frontier[best_pos] = {l_idx, lnb, lcb, it.depth + 1, !it.in_scratch};
        frontier.push_back({r_idx, rnb, rcb, it.depth + 1, !it.in_scratch});
      } else {
        if (it.in_scratch) {
          std::copy(scratch_indices.begin() + static_cast<std::ptrdiff_t>(first),
                    scratch_indices.begin() + static_cast<std::ptrdiff_t>(first + count),
                    sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first));
        }
        sc.nodes[it.node_idx].bmin = {it.nb.mn.x, it.nb.mn.y, it.nb.mn.z};
        sc.nodes[it.node_idx].bmax = {it.nb.mx.x, it.nb.mx.y, it.nb.mx.z};
        if (count > 1u) {
          std::sort(sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first),
                    sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first + count));
        }
        frontier.erase(frontier.begin() + static_cast<std::ptrdiff_t>(best_pos));
        if (frontier.empty()) break;
      }
      continue;
    }

    // Wave-parallel split across all remaining splittable frontier nodes (strictly disjoint index slices!)
    std::vector<size_t> wave;
    wave.reserve(frontier.size());
    for (size_t k = 0u; k < frontier.size(); ++k) {
      const uint32_t c = sc.nodes[frontier[k].node_idx].tri_count;
      if (c > kMinSplitCount && frontier[k].depth < kMaxBvhDepth) wave.push_back(k);
    }
    if (wave.empty()) break;
    std::sort(wave.begin(), wave.end(), [&](size_t a, size_t b) {
      const uint32_t ca = sc.nodes[frontier[a].node_idx].tri_count;
      const uint32_t cb_n = sc.nodes[frontier[b].node_idx].tri_count;
      return (ca != cb_n) ? (ca > cb_n) : (a < b);
    });
    const size_t budget = target_frontier - frontier.size();
    if (wave.size() > budget) wave.resize(budget);

    struct WaveOut {
      bool ok = false;
      uint32_t left_count = 0u;
      Aabb lnb{}, lcb{}, rnb{}, rcb{};
    };
    std::vector<WaveOut> wout(wave.size());
    bs::parallel_for(0u, wave.size(), [&](size_t wi) {
      const FrontierItem& it = frontier[wave[wi]];
      const uint32_t first = sc.nodes[it.node_idx].left_first;
      const uint32_t count = sc.nodes[it.node_idx].tri_count;
      if (it.in_scratch) {
        std::copy(scratch_indices.begin() + static_cast<std::ptrdiff_t>(first),
                  scratch_indices.begin() + static_cast<std::ptrdiff_t>(first + count),
                  sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first));
      }
      wout[wi].ok = split_bvh_node_local(sc.tri_indices, prims, first, count, it.nb, it.cb, it.depth,
                                         wout[wi].left_count, wout[wi].lnb, wout[wi].lcb, wout[wi].rnb, wout[wi].rcb);
    }, 1u);

    std::vector<size_t> dead_pos;
    for (size_t wi = 0u; wi < wave.size(); ++wi) {
      const size_t pos = wave[wi];
      const FrontierItem it = frontier[pos];
      if (wout[wi].ok) {
        const uint32_t first = sc.nodes[it.node_idx].left_first;
        const uint32_t count = sc.nodes[it.node_idx].tri_count;
        uint32_t l_idx = 0u, r_idx = 0u;
        commit_split(it.node_idx, first, count, wout[wi].left_count, it.nb, l_idx, r_idx);
        frontier[pos] = {l_idx, wout[wi].lnb, wout[wi].lcb, it.depth + 1, false};
        frontier.push_back({r_idx, wout[wi].rnb, wout[wi].rcb, it.depth + 1, false});
      } else {
        sc.nodes[it.node_idx].bmin = {it.nb.mn.x, it.nb.mn.y, it.nb.mn.z};
        sc.nodes[it.node_idx].bmax = {it.nb.mx.x, it.nb.mx.y, it.nb.mx.z};
        const uint32_t first = sc.nodes[it.node_idx].left_first;
        const uint32_t count = sc.nodes[it.node_idx].tri_count;
        if (count > 1u) {
          std::sort(sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first),
                    sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(first + count));
        }
        dead_pos.push_back(pos);
      }
    }
    if (!dead_pos.empty()) {
      std::sort(dead_pos.begin(), dead_pos.end(), std::greater<size_t>());
      for (size_t pos : dead_pos) frontier.erase(frontier.begin() + static_cast<std::ptrdiff_t>(pos));
      if (frontier.empty()) break;
    }
  }

  if (frontier.empty()) return;

  // Build each disjoint frontier subtree in parallel in LPT (largest-first) order for near-zero tail latency.
  std::vector<size_t> work_order(frontier.size());
  std::iota(work_order.begin(), work_order.end(), 0u);
  std::sort(work_order.begin(), work_order.end(), [&](size_t a, size_t b) {
    const uint32_t ca = sc.nodes[frontier[a].node_idx].tri_count;
    const uint32_t cb_n = sc.nodes[frontier[b].node_idx].tri_count;
    return (ca != cb_n) ? (ca > cb_n) : (a < b);
  });

  std::vector<std::vector<PtBvhNode>> sub_trees(frontier.size());
  bs::parallel_for(0u, work_order.size(), [&](size_t wi) {
    const size_t k = work_order[wi];
    auto& local_nodes = sub_trees[k];
    const FrontierItem& it = frontier[k];
    const PtBvhNode root_k = sc.nodes[it.node_idx];
    if (it.in_scratch) {
      std::copy(scratch_indices.begin() + static_cast<std::ptrdiff_t>(root_k.left_first),
                scratch_indices.begin() + static_cast<std::ptrdiff_t>(root_k.left_first + root_k.tri_count),
                sc.tri_indices.begin() + static_cast<std::ptrdiff_t>(root_k.left_first));
    }
    local_nodes.reserve(static_cast<size_t>(root_k.tri_count) + 64u);
    local_nodes.push_back(root_k);
    build_bvh_recursive(local_nodes, sc.tri_indices, prims, 0u, it.nb, it.cb, it.depth);
  }, 1u);

  // Deterministically compute exact stitched offsets & copy/patch all subtrees into `sc.nodes`.
  std::vector<uint32_t> dst_beg(frontier.size(), 0u);
  uint32_t cursor = static_cast<uint32_t>(sc.nodes.size());
  for (size_t k = 0u; k < frontier.size(); ++k) {
    dst_beg[k] = cursor;
    if (sub_trees[k].size() > 1u) {
      cursor += static_cast<uint32_t>(sub_trees[k].size() - 1u);
    }
  }
  sc.nodes.resize(cursor);
  auto stitch_one = [&](size_t k) {
    const uint32_t f_idx = frontier[k].node_idx;
    const auto& sub = sub_trees[k];
    if (sub.empty()) return;
    if (sub.size() == 1u) {
      sc.nodes[f_idx] = sub[0];
      return;
    }
    const uint32_t base = dst_beg[k] - 1u;
    PtBvhNode patched_root = sub[0];
    if (patched_root.tri_count == 0u) patched_root.left_first += base;
    sc.nodes[f_idx] = patched_root;
    PtBvhNode* dst = sc.nodes.data() + dst_beg[k];
    const size_t n_sub = sub.size();
    for (size_t m = 1u; m < n_sub; ++m) {
      PtBvhNode n = sub[m];
      if (n.tri_count == 0u) n.left_first += base;
      dst[m - 1u] = n;
    }
  };
  if (cursor >= 262144u) {
    bs::parallel_for(0u, frontier.size(), stitch_one, 1u);
  } else {
    for (size_t k = 0u; k < frontier.size(); ++k) stitch_one(k);
  }
}

inline float intersect_aabb_dist(const PtBvhNode& n, const Ray& r, float max_t) noexcept {
  const float tx1 = (n.bmin[0] - r.orig.x) * r.inv_dir.x;
  const float tx2 = (n.bmax[0] - r.orig.x) * r.inv_dir.x;
  float tmin = std::min(tx1, tx2);
  float tmax = std::max(tx1, tx2);

  const float ty1 = (n.bmin[1] - r.orig.y) * r.inv_dir.y;
  const float ty2 = (n.bmax[1] - r.orig.y) * r.inv_dir.y;
  tmin = std::max(tmin, std::min(ty1, ty2));
  tmax = std::min(tmax, std::max(ty1, ty2));

  const float tz1 = (n.bmin[2] - r.orig.z) * r.inv_dir.z;
  const float tz2 = (n.bmax[2] - r.orig.z) * r.inv_dir.z;
  tmin = std::max(tmin, std::min(tz1, tz2));
  tmax = std::min(tmax, std::max(tz1, tz2));

  if (tmax >= std::max(tmin, r.tmin) && tmin < max_t) {
    return std::max(tmin, r.tmin);
  }
  return 1e30f;
}

inline bool intersect_triangle_mt(
    const PtTriangle& tr,
    const Ray& r,
    float max_t,
    float& out_t,
    float& out_u,
    float& out_v) noexcept {
  const V3 p0 = to_v3(tr.p0);
  const V3 e1 = to_v3(tr.p1) - p0;
  const V3 e2 = to_v3(tr.p2) - p0;
  const V3 h = cross3(r.dir, e2);
  const float a = dot3(e1, h);
  if (std::fabs(a) < 1e-10f) return false;
  const float f = 1.0f / a;
  const V3 s = r.orig - p0;
  const float u = f * dot3(s, h);
  if (u < 0.0f || u > 1.0f) return false;
  const V3 q = cross3(s, e1);
  const float v = f * dot3(r.dir, q);
  if (v < 0.0f || u + v > 1.0f) return false;
  const float t = f * dot3(e2, q);
  if (t <= r.tmin || t >= max_t) return false;
  out_t = t;
  out_u = u;
  out_v = v;
  return true;
}

constexpr uint32_t kHairSegFlag = 0x80000000u;

/// Phase H3 Exact Analytical Ray vs Tapered Cylindrical Hair Fiber (`PtHairSeg`, Woop/Phantom cylinder):
/// Returns exact cylindrical surface hit `t`, axial parameter `s in [0..1]`, signed cross-section impact
/// parameter `h in [-1..+1]` (for Chiang 2016 azimuthal Fresnel/Snell optics!), smooth circular normal `n_cyl` & tangent!
inline bool intersect_hair_seg(
    const PtHairSeg& seg,
    const Ray& r,
    float max_t,
    float& out_t,
    float& out_s,
    float& out_h,
    V3& out_n,
    V3& out_tang) noexcept {
  const V3 p0 = to_v3(seg.p0);
  const V3 a = to_v3(seg.p1) - p0;
  const float len_sq = dot3(a, a);
  if (len_sq < 1e-12f) return false;
  const float inv_len = 1.0f / std::sqrt(len_sq);
  const V3 tang = a * inv_len;
  const float dd = dot3(r.dir, tang);
  const float a_q = 1.0f - dd * dd;
  if (a_q < 1e-6f) return false;

  const V3 w0 = r.orig - p0;
  const float w_dot_t = dot3(w0, tang);
  const V3 d_perp = r.dir - tang * dd;
  const V3 w_perp = w0 - tang * w_dot_t;
  const float t_mid = -dot3(w_perp, d_perp) / a_q;
  const float inv_sin = 1.0f / std::sqrt(a_q);
  const float r_max = std::max(seg.r0, seg.r1);
  if (t_mid + r_max * inv_sin <= r.tmin || t_mid - r_max * inv_sin >= max_t) return false;

  const float s_mid = (w_dot_t + t_mid * dd) * inv_len;
  if (s_mid < -0.025f || s_mid > 1.025f) return false;
  const float s_c = clamp01(s_mid);
  const float r_s = seg.r0 + s_c * (seg.r1 - seg.r0);
  const V3 q_perp = w_perp + d_perp * t_mid;
  const float dist2 = dot3(q_perp, q_perp);
  if (dist2 >= r_s * r_s) return false;

  const float dt = std::sqrt(std::max(0.0f, r_s * r_s - dist2)) * inv_sin;
  float t_hit = t_mid - dt;
  if (t_hit <= r.tmin) t_hit = t_mid + dt;
  if (t_hit <= r.tmin || t_hit >= max_t) return false;

  const float s_hit = clamp01((w_dot_t + t_hit * dd) * inv_len);
  const float r_hit = std::max(1e-6f, seg.r0 + s_hit * (seg.r1 - seg.r0));
  const V3 p_hit = r.orig + r.dir * t_hit;
  V3 rad_v = p_hit - (p0 + a * s_hit);
  rad_v = rad_v - tang * dot3(rad_v, tang);
  V3 n_cyl = (len3(rad_v) > 1e-8f) ? norm3(rad_v) : norm3(-d_perp);
  if (dot3(n_cyl, r.dir) > 0.0f) n_cyl = -n_cyl;

  const V3 side = cross3(tang, r.dir) * inv_sin;
  out_t = t_hit;
  out_s = s_hit;
  out_h = std::clamp(dot3(q_perp, side) / r_hit, -1.0f, 1.0f);
  out_n = n_cyl;
  out_tang = tang;
  return true;
}

PtScene build_pathtracer_scene_from_primitives(
    std::vector<PtTriangle> tris,
    std::vector<PtHairSeg> hair_segs) {
  const auto t0 = std::chrono::steady_clock::now();
  PtScene sc{};
  sc.tris = std::move(tris);
  sc.hair_segs = std::move(hair_segs);
  const size_t nt = sc.tris.size();
  const size_t nh = sc.hair_segs.size();
  const size_t np = nt + nh;
  if (np == 0u) return sc;

  sc.tri_indices.resize(np);
  std::vector<PrimInfo> prims(np);

  const size_t n_blk = std::clamp<size_t>(np / 4096u, 1u, std::max<size_t>(1u, bs::default_num_threads() * 4u));
  struct alignas(64) BlockBounds {
    Aabb nb{};
    Aabb cb{};
  };
  std::vector<BlockBounds> blk_bounds(n_blk);
  bs::parallel_for(0u, n_blk, [&](size_t bk) {
    const size_t beg = (np * bk) / n_blk;
    const size_t end = (np * (bk + 1u)) / n_blk;
    Aabb lnb{}, lcb{};
    for (size_t pi = beg; pi < end; ++pi) {
      sc.tri_indices[pi] = static_cast<uint32_t>(pi);
      Aabb box{};
      V3 cent{};
      if (pi < nt) {
        const auto& tr = sc.tris[pi];
        const V3 a = to_v3(tr.p0);
        const V3 b_p = to_v3(tr.p1);
        const V3 c = to_v3(tr.p2);
        cent = (a + b_p + c) * (1.0f / 3.0f);
        box.grow(a);
        box.grow(b_p);
        box.grow(c);
      } else {
        const auto& seg = sc.hair_segs[pi - nt];
        const V3 a = to_v3(seg.p0);
        const V3 b_p = to_v3(seg.p1);
        const float ra = seg.r0 + 1.5e-5f;
        const float rb = seg.r1 + 1.5e-5f;
        cent = (a + b_p) * 0.5f;
        box.grow(a - V3{ra, ra, ra});
        box.grow(a + V3{ra, ra, ra});
        box.grow(b_p - V3{rb, rb, rb});
        box.grow(b_p + V3{rb, rb, rb});
      }
      prims[pi] = {box, cent};
      lnb.grow(box);
      lcb.grow(cent);
    }
    blk_bounds[bk] = {lnb, lcb};
  }, 1u);

  Aabb root_nb{}, root_cb{};
  for (size_t bk = 0u; bk < n_blk; ++bk) {
    root_nb.grow(blk_bounds[bk].nb);
    root_cb.grow(blk_bounds[bk].cb);
  }
  sc.bmin = {root_nb.mn.x, root_nb.mn.y, root_nb.mn.z};
  sc.bmax = {root_nb.mx.x, root_nb.mx.y, root_nb.mx.z};

  sc.nodes.reserve(np + (np >> 2u) + 64u);
  PtBvhNode root{};
  root.left_first = 0u;
  root.tri_count = static_cast<uint32_t>(np);
  sc.nodes.push_back(root);
  build_bvh_parallel(sc, prims, root_nb, root_cb);

  // Tag native hair curve indices with `kHairSegFlag` after SAH partitioning so `build_bvh_recursive` stays branchless!
  if (nh > 0u) {
    const uint32_t nt32 = static_cast<uint32_t>(nt);
    bs::parallel_for_range(0u, sc.tri_indices.size(), [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (sc.tri_indices[i] >= nt32) {
          sc.tri_indices[i] = kHairSegFlag | (sc.tri_indices[i] - nt32);
        }
      }
    }, 4096u);
  }

  const auto t1 = std::chrono::steady_clock::now();
  sc.bvh_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return sc;
}

}  // namespace

PtScene build_pathtracer_scene_from_triangles(std::vector<PtTriangle> tris) {
  return build_pathtracer_scene_from_primitives(std::move(tris), {});
}

PtScene build_pathtracer_scene(
    const bs::anatomy::ProceduralSkeleton& skel,
    PtEnvPreset env_preset,
    float floor_y_m) {
  using M = bs::anatomy::BoneMaterialKind;
  const size_t n_parts = skel.parts.size();

  auto extract_hair_range = [](const bs::anatomy::ProceduralBoneMesh& p,
                               size_t hb, size_t he,
                               std::vector<PtHairSeg>& out) {
    out.reserve(he - hb);
    for (size_t hi = hb; hi < he; ++hi) {
      const auto& cs = p.hair_curves[hi];
      const V3 a = to_v3(cs.p0);
      const V3 b = to_v3(cs.p1);
      if (!is_finite3(a) || !is_finite3(b)) continue;
      if (len3(b - a) < 1e-6f) continue;
      PtHairSeg hs{};
      hs.p0 = cs.p0;
      hs.p1 = cs.p1;
      hs.r0 = std::max(1.5e-5f, cs.r0);
      hs.r1 = std::max(1.5e-5f, cs.r1);
      hs.ao0 = cs.ao0;
      hs.ao1 = cs.ao1;
      hs.mat_id = cs.mat_id;
      out.push_back(hs);
    }
  };

  auto extract_tri_range = [](const bs::anatomy::ProceduralBoneMesh& p,
                              bool use_native_curves,
                              size_t tb, size_t te,
                              std::vector<PtTriangle>& out) {
    const size_t nv = p.positions.size() / 3u;
    if (nv < 3u || te <= tb) return;
    const bool has_n = (p.normals.size() == nv * 3u);
    const bool has_ao = (p.vertex_ao.size() == nv);
    const bool has_vm = (p.vertex_material.size() == nv);
    const bool has_fib = (p.vertex_fiber_oct.size() == nv * 2u);
    const bool has_uv = (p.vertex_uv.size() == nv * 2u);
    const uint8_t def_m = static_cast<uint8_t>(p.material);
    out.reserve(use_native_curves ? std::min<size_t>(te - tb, static_cast<size_t>(p.hair_base_cap_tri_count) + 256u)
                                  : (te - tb));

    for (size_t tri_idx = tb; tri_idx < te; ++tri_idx) {
      const size_t t = tri_idx * 3u;
      const uint32_t ia = p.indices[t];
      const uint32_t ib = p.indices[t + 1u];
      const uint32_t ic = p.indices[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;

      const uint8_t mat_id = has_vm ? p.vertex_material[ia] : def_m;
      // Skip raster-only Eyelid Occlusion Shadow proxy shell (`EyeOcclusionShell = 199u`):
      // Monte Carlo path tracing computes TRUE physical eyelid occlusion naturally!
      if (mat_id == static_cast<uint8_t>(M::EyeOcclusionShell)) continue;
      // When Phase H3 native cylindrical hair curves are active on this part, replace coarse 3-sided strand prisms
      // while preserving the scalp follicular under-base cap & non-keratin accessories (elastic ponytail tie)!
      if (use_native_curves && tri_idx >= p.hair_base_cap_tri_count &&
          (mat_id == static_cast<uint8_t>(M::HairStrand) ||
           mat_id == static_cast<uint8_t>(M::HairStrandGray) ||
           mat_id == static_cast<uint8_t>(M::HairVellusPeachFuzz))) {
        continue;
      }

      const V3 a{p.positions[ia * 3u], p.positions[ia * 3u + 1u], p.positions[ia * 3u + 2u]};
      const V3 b{p.positions[ib * 3u], p.positions[ib * 3u + 1u], p.positions[ib * 3u + 2u]};
      const V3 c{p.positions[ic * 3u], p.positions[ic * 3u + 1u], p.positions[ic * 3u + 2u]};
      if (!is_finite3(a) || !is_finite3(b) || !is_finite3(c)) continue;
      const V3 cr = cross3(b - a, c - a);
      const float cl = len3(cr);
      if (cl < 1e-11f) continue;
      const V3 fn = cr * (1.0f / cl);

      PtTriangle tr{};
      tr.p0 = {a.x, a.y, a.z};
      tr.p1 = {b.x, b.y, b.z};
      tr.p2 = {c.x, c.y, c.z};
      tr.fn = {fn.x, fn.y, fn.z};
      auto read_n = [&](uint32_t idx) -> std::array<float, 3> {
        if (!has_n) return tr.fn;
        const V3 nn = norm3({p.normals[idx * 3u], p.normals[idx * 3u + 1u], p.normals[idx * 3u + 2u]});
        return {nn.x, nn.y, nn.z};
      };
      tr.n0 = read_n(ia);
      tr.n1 = read_n(ib);
      tr.n2 = read_n(ic);
      if (has_fib) {
        tr.f0 = bs::anatomy::decode_oct_fiber_i8(p.vertex_fiber_oct[ia * 2u], p.vertex_fiber_oct[ia * 2u + 1u]);
        tr.f1 = bs::anatomy::decode_oct_fiber_i8(p.vertex_fiber_oct[ib * 2u], p.vertex_fiber_oct[ib * 2u + 1u]);
        tr.f2 = bs::anatomy::decode_oct_fiber_i8(p.vertex_fiber_oct[ic * 2u], p.vertex_fiber_oct[ic * 2u + 1u]);
      } else {
        tr.f0 = tr.f1 = tr.f2 = {0.0f, 1.0f, 0.0f};
      }
      if (has_uv) {
        tr.uv0 = {p.vertex_uv[ia * 2u], p.vertex_uv[ia * 2u + 1u]};
        tr.uv1 = {p.vertex_uv[ib * 2u], p.vertex_uv[ib * 2u + 1u]};
        tr.uv2 = {p.vertex_uv[ic * 2u], p.vertex_uv[ic * 2u + 1u]};
      }
      tr.ao0 = has_ao ? (static_cast<float>(p.vertex_ao[ia]) / 255.0f) : 0.90f;
      tr.ao1 = has_ao ? (static_cast<float>(p.vertex_ao[ib]) / 255.0f) : 0.90f;
      tr.ao2 = has_ao ? (static_cast<float>(p.vertex_ao[ic]) / 255.0f) : 0.90f;
      tr.mat_id = mat_id;
      out.push_back(tr);
    }
  };

  // Assign deterministic output batch slots per part in exact `0..n_parts-1` order.
  // Large parts (>20K tris or >50K hair curves) split into multi-threaded chunk slots;
  // regular parts extract in parallel across `skel.parts`.
  const size_t n_chunks = std::clamp<size_t>(bs::default_num_threads() * 4u, 4u, 64u);
  constexpr size_t kLargeTriThresh = 20000u;
  constexpr size_t kLargeHairThresh = 50000u;

  struct PartSlot {
    size_t part_idx = 0u;
    size_t tri_slot_beg = 0u;
    size_t tri_slot_cnt = 0u;
    size_t hair_slot_beg = 0u;
    size_t hair_slot_cnt = 0u;
  };
  std::vector<PartSlot> small_parts;
  std::vector<PartSlot> large_parts;
  small_parts.reserve(n_parts);
  size_t total_tri_slots = 0u;
  size_t total_hair_slots = 0u;

  for (size_t pi = 0u; pi < n_parts; ++pi) {
    const auto& p = skel.parts[pi];
    const size_t p_tris = p.indices.size() / 3u;
    const size_t p_hairs = p.hair_curves.size();
    const bool big_tri = (p_tris > kLargeTriThresh);
    const bool big_hair = (p_hairs > kLargeHairThresh);
    PartSlot ps{};
    ps.part_idx = pi;
    ps.tri_slot_beg = total_tri_slots;
    ps.tri_slot_cnt = (p_tris == 0u) ? 0u : (big_tri ? n_chunks : 1u);
    ps.hair_slot_beg = total_hair_slots;
    ps.hair_slot_cnt = (p_hairs == 0u) ? 0u : (big_hair ? n_chunks : 1u);
    total_tri_slots += ps.tri_slot_cnt;
    total_hair_slots += ps.hair_slot_cnt;
    if (big_tri || big_hair) large_parts.push_back(ps);
    else if (ps.tri_slot_cnt > 0u || ps.hair_slot_cnt > 0u) small_parts.push_back(ps);
  }

  std::vector<std::vector<PtTriangle>> tri_batches(total_tri_slots);
  std::vector<std::vector<PtHairSeg>> hair_batches(total_hair_slots);

  if (!small_parts.empty()) {
    bs::parallel_for(0u, small_parts.size(), [&](size_t si) {
      const PartSlot& ps = small_parts[si];
      const auto& p = skel.parts[ps.part_idx];
      const bool use_native_curves = !p.hair_curves.empty();
      if (ps.hair_slot_cnt == 1u) {
        extract_hair_range(p, 0u, p.hair_curves.size(), hair_batches[ps.hair_slot_beg]);
      }
      if (ps.tri_slot_cnt == 1u) {
        extract_tri_range(p, use_native_curves, 0u, p.indices.size() / 3u, tri_batches[ps.tri_slot_beg]);
      }
    }, 1u);
  }

  for (const PartSlot& ps : large_parts) {
    const auto& p = skel.parts[ps.part_idx];
    const bool use_native_curves = !p.hair_curves.empty();
    if (ps.hair_slot_cnt > 1u) {
      const size_t nh = p.hair_curves.size();
      const size_t cnt = ps.hair_slot_cnt;
      bs::parallel_for(0u, cnt, [&](size_t ci) {
        const size_t hb = (nh * ci) / cnt;
        const size_t he = (nh * (ci + 1u)) / cnt;
        extract_hair_range(p, hb, he, hair_batches[ps.hair_slot_beg + ci]);
      }, 1u);
    } else if (ps.hair_slot_cnt == 1u) {
      extract_hair_range(p, 0u, p.hair_curves.size(), hair_batches[ps.hair_slot_beg]);
    }
    if (ps.tri_slot_cnt > 1u) {
      const size_t nt = p.indices.size() / 3u;
      const size_t cnt = ps.tri_slot_cnt;
      bs::parallel_for(0u, cnt, [&](size_t ci) {
        const size_t tb = (nt * ci) / cnt;
        const size_t te = (nt * (ci + 1u)) / cnt;
        extract_tri_range(p, use_native_curves, tb, te, tri_batches[ps.tri_slot_beg + ci]);
      }, 1u);
    } else if (ps.tri_slot_cnt == 1u) {
      extract_tri_range(p, use_native_curves, 0u, p.indices.size() / 3u, tri_batches[ps.tri_slot_beg]);
    }
  }

  std::vector<size_t> tri_off(total_tri_slots + 1u, 0u);
  for (size_t i = 0u; i < total_tri_slots; ++i) tri_off[i + 1u] = tri_off[i] + tri_batches[i].size();
  std::vector<size_t> hair_off(total_hair_slots + 1u, 0u);
  for (size_t i = 0u; i < total_hair_slots; ++i) hair_off[i + 1u] = hair_off[i] + hair_batches[i].size();

  const size_t total_tris = tri_off[total_tri_slots];
  const size_t total_hairs = hair_off[total_hair_slots];
  std::vector<PtTriangle> tris;
  tris.reserve(total_tris + (env_preset == PtEnvPreset::None ? 0u : 2200u));
  tris.resize(total_tris);
  std::vector<PtHairSeg> hair_segs(total_hairs);

  if (total_tri_slots > 0u) {
    bs::parallel_for(0u, total_tri_slots, [&](size_t i) {
      if (!tri_batches[i].empty()) {
        std::copy(tri_batches[i].begin(), tri_batches[i].end(),
                  tris.begin() + static_cast<std::ptrdiff_t>(tri_off[i]));
      }
    }, 1u);
  }
  if (total_hair_slots > 0u) {
    bs::parallel_for(0u, total_hair_slots, [&](size_t i) {
      if (!hair_batches[i].empty()) {
        std::copy(hair_batches[i].begin(), hair_batches[i].end(),
                  hair_segs.begin() + static_cast<std::ptrdiff_t>(hair_off[i]));
      }
    }, 1u);
  }

  if (env_preset != PtEnvPreset::None) {
    append_pt_environment_triangles(env_preset, floor_y_m, tris);
  }
  return build_pathtracer_scene_from_primitives(std::move(tris), std::move(hair_segs));
}

PtScene build_pathtracer_scene(const bs::anatomy::ProceduralSkeleton& skel) {
  return build_pathtracer_scene(skel, PtEnvPreset::None, skel.landmarks.standing_floor_y);
}

namespace pt_detail {

bool intersect_bvh(const PtScene& scene, const Ray& ray, HitInfo& out_hit, uint64_t& ray_counter) noexcept {
  ++ray_counter;
  out_hit.hit = false;
  if (scene.nodes.empty()) return false;

  uint32_t stack[64];
  float dist_stack[64];
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return false;

  float best_t = ray.tmax;
  float best_u = 0.0f, best_v = 0.0f;
  uint32_t best_tri = 0u;
  bool best_is_hair = false;
  V3 best_hn{}, best_ht{};
  bool any = false;

  auto pop_next = [&]() noexcept -> bool {
    while (sp > 0) {
      --sp;
      if (dist_stack[sp] < best_t) {
        cur = stack[sp];
        return true;
      }
    }
    return false;
  };

  for (;;) {
    const PtBvhNode& node = scene.nodes[cur];
    if (node.tri_count > 0u) {
      for (uint32_t i = 0u; i < node.tri_count; ++i) {
        const uint32_t raw_i = scene.tri_indices[node.left_first + i];
        if ((raw_i & kHairSegFlag) != 0u) {
          const uint32_t hi = raw_i & ~kHairSegFlag;
          float th = 0.0f, sh = 0.0f, hh = 0.0f;
          V3 hn{}, ht{};
          if (intersect_hair_seg(scene.hair_segs[hi], ray, best_t, th, sh, hh, hn, ht)) {
            best_t = th;
            best_u = hh;
            best_v = sh;
            best_tri = hi;
            best_is_hair = true;
            best_hn = hn;
            best_ht = ht;
            any = true;
          }
        } else {
          float th = 0.0f, u = 0.0f, v = 0.0f;
          if (intersect_triangle_mt(scene.tris[raw_i], ray, best_t, th, u, v)) {
            best_t = th;
            best_u = u;
            best_v = v;
            best_tri = raw_i;
            best_is_hair = false;
            any = true;
          }
        }
      }
      if (!pop_next()) break;
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, best_t);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, best_t);
      if (d0 < 1e29f && d1 < 1e29f) {
        if (d0 <= d1) {
          if (sp < 64) { stack[sp] = c1; dist_stack[sp] = d1; ++sp; }
          cur = c0;
        } else {
          if (sp < 64) { stack[sp] = c0; dist_stack[sp] = d0; ++sp; }
          cur = c1;
        }
      } else if (d0 < 1e29f) {
        cur = c0;
      } else if (d1 < 1e29f) {
        cur = c1;
      } else {
        if (!pop_next()) break;
      }
    }
  }

  if (!any) return false;

  if (best_is_hair) {
    const PtHairSeg& hs = scene.hair_segs[best_tri];
    out_hit.hit = true;
    out_hit.t = best_t;
    out_hit.tri_idx = kHairSegFlag | best_tri;
    out_hit.pos = ray.orig + ray.dir * best_t;
    out_hit.front_face = true;
    out_hit.n_geom = best_hn;
    out_hit.n_shade = best_hn;
    out_hit.fiber = best_ht;
    out_hit.u_uv = best_u;          // Exact signed fiber impact parameter `h in [-1..+1]` for Chiang 2016 BSDF!
    out_hit.v_uv = 2.0f + best_v;   // `>= 2.0f` flags native cylindrical hair fiber!
    out_hit.ao = hs.ao0 + (hs.ao1 - hs.ao0) * best_v;
    out_hit.mat_id = hs.mat_id;
    return true;
  }

  const PtTriangle& tr = scene.tris[best_tri];
  const float w = 1.0f - best_u - best_v;
  out_hit.hit = true;
  out_hit.t = best_t;
  out_hit.tri_idx = best_tri;
  out_hit.pos = ray.orig + ray.dir * best_t;

  const V3 ng = to_v3(tr.fn);
  out_hit.front_face = (dot3(ray.dir, ng) < 0.0f);
  out_hit.n_geom = out_hit.front_face ? ng : -ng;
  V3 ns = norm3(to_v3(tr.n0) * w + to_v3(tr.n1) * best_u + to_v3(tr.n2) * best_v);
  if (dot3(ns, out_hit.n_geom) < 0.0f) ns = -ns;
  out_hit.n_shade = ns;
  out_hit.fiber = norm3(to_v3(tr.f0) * w + to_v3(tr.f1) * best_u + to_v3(tr.f2) * best_v);
  out_hit.u_uv = tr.uv0[0] * w + tr.uv1[0] * best_u + tr.uv2[0] * best_v;
  out_hit.v_uv = tr.uv0[1] * w + tr.uv1[1] * best_u + tr.uv2[1] * best_v;
  out_hit.ao = tr.ao0 * w + tr.ao1 * best_u + tr.ao2 * best_v;
  out_hit.mat_id = tr.mat_id;
  return true;
}

/// Same-medium dermal SSS boundary probe: ignores internal bones, muscles, adipose, fascia & teeth
/// buried beneath living skin so Random-Walk SSS photons ALWAYS exit cleanly out the real `HumanSkin`/`LipMucosa` boundary!
bool intersect_bvh_sss_exit(
    const PtScene& scene,
    const Ray& ray,
    uint8_t sss_mat_id,
    HitInfo& out_hit,
    uint64_t& ray_counter) noexcept {
  ++ray_counter;
  out_hit.hit = false;
  if (scene.nodes.empty()) return false;

  const uint8_t kSkin = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HumanSkin);
  const uint8_t kLip  = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::LipMucosa);
  uint32_t stack[64];
  float dist_stack[64];
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return false;

  float best_t = ray.tmax;
  float best_u = 0.0f, best_v = 0.0f;
  uint32_t best_tri = 0u;
  bool any = false;

  auto pop_next = [&]() noexcept -> bool {
    while (sp > 0) {
      --sp;
      if (dist_stack[sp] < best_t) {
        cur = stack[sp];
        return true;
      }
    }
    return false;
  };

  for (;;) {
    const PtBvhNode& node = scene.nodes[cur];
    if (node.tri_count > 0u) {
      for (uint32_t i = 0u; i < node.tri_count; ++i) {
        const uint32_t raw_i = scene.tri_indices[node.left_first + i];
        if ((raw_i & kHairSegFlag) != 0u) continue;
        const uint8_t m = scene.tris[raw_i].mat_id;
        if (m != sss_mat_id && m != kSkin && m != kLip) continue;
        // True dermal SSS exit rays always traverse the skin boundary FROM INSIDE TO OUTSIDE (`dot(dir, fn) > 0`).
        // Skipping front-facing internal shingle overlaps (e.g. concealed Skin_IntegumentTorso under Skin_HeadFace
        // neck collar) lets Random-Walk SSS photons traverse head-neck overlap as one continuous volumetric medium!
        if (dot3(ray.dir, to_v3(scene.tris[raw_i].fn)) <= 0.0f) continue;
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[raw_i], ray, best_t, th, u, v)) {
          best_t = th;
          best_u = u;
          best_v = v;
          best_tri = raw_i;
          any = true;
        }
      }
      if (!pop_next()) break;
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, best_t);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, best_t);
      if (d0 < 1e29f && d1 < 1e29f) {
        if (d0 <= d1) {
          if (sp < 64) { stack[sp] = c1; dist_stack[sp] = d1; ++sp; }
          cur = c0;
        } else {
          if (sp < 64) { stack[sp] = c0; dist_stack[sp] = d0; ++sp; }
          cur = c1;
        }
      } else if (d0 < 1e29f) {
        cur = c0;
      } else if (d1 < 1e29f) {
        cur = c1;
      } else {
        if (!pop_next()) break;
      }
    }
  }

  if (!any) return false;

  const PtTriangle& tr = scene.tris[best_tri];
  const float w = 1.0f - best_u - best_v;
  out_hit.hit = true;
  out_hit.t = best_t;
  out_hit.tri_idx = best_tri;
  out_hit.pos = ray.orig + ray.dir * best_t;

  const V3 ng = to_v3(tr.fn);
  out_hit.front_face = (dot3(ray.dir, ng) < 0.0f);
  out_hit.n_geom = out_hit.front_face ? ng : -ng;
  V3 ns = norm3(to_v3(tr.n0) * w + to_v3(tr.n1) * best_u + to_v3(tr.n2) * best_v);
  if (dot3(ns, out_hit.n_geom) < 0.0f) ns = -ns;
  out_hit.n_shade = ns;
  out_hit.fiber = norm3(to_v3(tr.f0) * w + to_v3(tr.f1) * best_u + to_v3(tr.f2) * best_v);
  out_hit.u_uv = tr.uv0[0] * w + tr.uv1[0] * best_u + tr.uv2[0] * best_v;
  out_hit.v_uv = tr.uv0[1] * w + tr.uv1[1] * best_u + tr.uv2[1] * best_v;
  out_hit.ao = tr.ao0 * w + tr.ao1 * best_u + tr.ao2 * best_v;
  out_hit.mat_id = tr.mat_id;
  return true;
}

bool occluded_bvh(const PtScene& scene, const Ray& ray, uint64_t& ray_counter) noexcept {
  ++ray_counter;
  if (scene.nodes.empty()) return false;
  uint32_t stack[64];
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return false;

  for (;;) {
    const PtBvhNode& node = scene.nodes[cur];
    if (node.tri_count > 0u) {
      for (uint32_t i = 0u; i < node.tri_count; ++i) {
        const uint32_t raw_i = scene.tri_indices[node.left_first + i];
        if ((raw_i & kHairSegFlag) != 0u) {
          const PtHairSeg& hs = scene.hair_segs[raw_i & ~kHairSegFlag];
          if (hs.mat_id == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) continue;
          float th = 0.0f, sh = 0.0f, hh = 0.0f;
          V3 hn{}, ht{};
          if (intersect_hair_seg(hs, ray, ray.tmax, th, sh, hh, hn, ht)) return true;
          continue;
        }
        const uint8_t m = scene.tris[raw_i].mat_id;
        // Transparent refractive cornea/tear/lens shells, clear architectural glass (244) & 40-um vellus transmit shadow rays!
        if (m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearOpticalLens) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz) ||
            m == 244u) {
          continue;
        }
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[raw_i], ray, ray.tmax, th, u, v)) return true;
      }
      if (sp == 0) break;
      cur = stack[--sp];
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, ray.tmax);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, ray.tmax);
      if (d0 < 1e29f && d1 < 1e29f) {
        if (d0 <= d1) {
          if (sp < 64) stack[sp++] = c1;
          cur = c0;
        } else {
          if (sp < 64) stack[sp++] = c0;
          cur = c1;
        }
      } else if (d0 < 1e29f) {
        cur = c0;
      } else if (d1 < 1e29f) {
        cur = c1;
      } else {
        if (sp == 0) break;
        cur = stack[--sp];
      }
    }
  }
  return false;
}

V3 eval_shadow_transmittance_bvh(
    const PtScene& scene,
    const Ray& ray,
    const V3& hair_base_tint,
    uint64_t& ray_counter) noexcept {
  ++ray_counter;
  if (scene.nodes.empty()) return {1.0f, 1.0f, 1.0f};
  uint32_t stack[64];
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return {1.0f, 1.0f, 1.0f};

  using M = bs::anatomy::BoneMaterialKind;
  // Physical single-fiber Beer-Lambert shadow transmittance calibrated from character's melanin hair tint:
  // Blonde hair (~0.55..0.76 per strand) transmits lush warm golden radiance; dark espresso (~0.26..0.40) absorbs more!
  const V3 scalp_t{
      std::clamp(0.24f + 0.56f * std::sqrt(std::max(0.01f, hair_base_tint.x)), 0.24f, 0.80f),
      std::clamp(0.20f + 0.54f * std::sqrt(std::max(0.01f, hair_base_tint.y)), 0.20f, 0.76f),
      std::clamp(0.16f + 0.50f * std::sqrt(std::max(0.01f, hair_base_tint.z)), 0.16f, 0.68f),
  };
  const V3 brow_t{0.46f, 0.39f, 0.33f};
  const V3 lash_t{0.28f, 0.26f, 0.24f};

  V3 trans{1.0f, 1.0f, 1.0f};
  int hair_crossings = 0;

  for (;;) {
    const PtBvhNode& node = scene.nodes[cur];
    if (node.tri_count > 0u) {
      for (uint32_t i = 0u; i < node.tri_count; ++i) {
        const uint32_t raw_i = scene.tri_indices[node.left_first + i];
        if ((raw_i & kHairSegFlag) != 0u) {
          const PtHairSeg& hs = scene.hair_segs[raw_i & ~kHairSegFlag];
          if (hs.mat_id == static_cast<uint8_t>(M::HairVellusPeachFuzz)) continue;
          float th = 0.0f, sh = 0.0f, hh = 0.0f;
          V3 hn{}, ht{};
          if (intersect_hair_seg(hs, ray, ray.tmax, th, sh, hh, hn, ht)) {
            const float ao_mid = 0.5f * (hs.ao0 + hs.ao1);
            const V3& ft = (ao_mid <= 0.168f) ? lash_t : ((ao_mid <= 0.320f) ? brow_t : scalp_t);
            // Grazing edges of cylindrical fiber transmit even more light (`h^2`) than center core!
            const float edge_pass = 0.18f * (hh * hh);
            trans = {
                trans.x * std::min(0.95f, ft.x + edge_pass),
                trans.y * std::min(0.95f, ft.y + edge_pass),
                trans.z * std::min(0.95f, ft.z + edge_pass),
            };
            ++hair_crossings;
            if (hair_crossings >= 4 || std::max(trans.x, std::max(trans.y, trans.z)) < 0.05f) {
              return {0.0f, 0.0f, 0.0f};
            }
          }
          continue;
        }
        const uint8_t m = scene.tris[raw_i].mat_id;
        if (m == static_cast<uint8_t>(M::CorneaRefractiveDome) ||
            m == static_cast<uint8_t>(M::EyeTearMeniscus) ||
            m == static_cast<uint8_t>(M::TearDropletRefractive) ||
            m == static_cast<uint8_t>(M::GearOpticalLens) ||
            m == static_cast<uint8_t>(M::HairVellusPeachFuzz) ||
            m == 244u) {
          continue;
        }
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[raw_i], ray, ray.tmax, th, u, v)) {
          if (m == static_cast<uint8_t>(M::HairStrand) || m == static_cast<uint8_t>(M::HairStrandGray)) {
            const float ao_t = (scene.tris[raw_i].ao0 + scene.tris[raw_i].ao1 + scene.tris[raw_i].ao2) * (1.0f / 3.0f);
            const V3& ft = (ao_t <= 0.168f) ? lash_t : ((ao_t <= 0.320f) ? brow_t : scalp_t);
            trans = {trans.x * ft.x, trans.y * ft.y, trans.z * ft.z};
            ++hair_crossings;
            if (hair_crossings >= 4 || std::max(trans.x, std::max(trans.y, trans.z)) < 0.05f) {
              return {0.0f, 0.0f, 0.0f};
            }
            continue;
          }
          return {0.0f, 0.0f, 0.0f};
        }
      }
      if (sp == 0) break;
      cur = stack[--sp];
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, ray.tmax);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, ray.tmax);
      if (d0 < 1e29f && d1 < 1e29f) {
        if (d0 <= d1) {
          if (sp < 64) stack[sp++] = c1;
          cur = c0;
        } else {
          if (sp < 64) stack[sp++] = c0;
          cur = c1;
        }
      } else if (d0 < 1e29f) {
        cur = c0;
      } else if (d1 < 1e29f) {
        cur = c1;
      } else {
        if (sp == 0) break;
        cur = stack[--sp];
      }
    }
  }
  return trans;
}

}  // namespace pt_detail
}  // namespace bs::render
