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

struct SahBin {
  Aabb bounds{};
  uint32_t count = 0u;
};

// Single-node 8-bin SAH split and in-place Hoare partition.
// Returns true and outputs child indices `(out_left, out_right)` if split, false if leaf.
bool split_bvh_node(
    std::vector<PtBvhNode>& nodes,
    std::vector<uint32_t>& tri_indices,
    const std::vector<V3>& centroids,
    const std::vector<Aabb>& tri_aabbs,
    uint32_t node_idx,
    uint32_t& out_left,
    uint32_t& out_right) {
  PtBvhNode& node = nodes[node_idx];
  Aabb nb{};
  Aabb cb{};
  for (uint32_t i = 0u; i < node.tri_count; ++i) {
    const uint32_t ti = tri_indices[node.left_first + i];
    nb.grow(tri_aabbs[ti]);
    cb.grow(centroids[ti]);
  }
  node.bmin = {nb.mn.x, nb.mn.y, nb.mn.z};
  node.bmax = {nb.mx.x, nb.mx.y, nb.mx.z};

  if (node.tri_count <= 4u) return false;

  // 8-bin Surface Area Heuristic split search across all 3 axes
  constexpr int kBins = 8;
  float best_cost = nb.half_area() * static_cast<float>(node.tri_count);
  int best_axis = -1;
  float best_split = 0.0f;

  const float cmin_a[3] = {cb.mn.x, cb.mn.y, cb.mn.z};
  const float cmax_a[3] = {cb.mx.x, cb.mx.y, cb.mx.z};

  for (int axis = 0; axis < 3; ++axis) {
    const float span = cmax_a[axis] - cmin_a[axis];
    if (span < 1e-6f) continue;

    SahBin bins[kBins]{};
    const float scale = static_cast<float>(kBins) / span;
    for (uint32_t i = 0u; i < node.tri_count; ++i) {
      const uint32_t ti = tri_indices[node.left_first + i];
      const V3& c = centroids[ti];
      const float cv = (axis == 0) ? c.x : ((axis == 1) ? c.y : c.z);
      const int bi = std::clamp(static_cast<int>((cv - cmin_a[axis]) * scale), 0, kBins - 1);
      bins[bi].bounds.grow(tri_aabbs[ti]);
      ++bins[bi].count;
    }

    float left_area[kBins - 1]{};
    uint32_t left_cnt[kBins - 1]{};
    Aabb lbox{};
    uint32_t lsum = 0u;
    for (int i = 0; i < kBins - 1; ++i) {
      lsum += bins[i].count;
      lbox.grow(bins[i].bounds);
      left_cnt[i] = lsum;
      left_area[i] = lbox.half_area();
    }

    Aabb rbox{};
    uint32_t rsum = 0u;
    for (int i = kBins - 1; i >= 1; --i) {
      rsum += bins[i].count;
      rbox.grow(bins[i].bounds);
      const uint32_t lc = left_cnt[i - 1];
      if (lc == 0u || rsum == 0u) continue;
      const float cost = 0.5f * nb.half_area() +
                         left_area[i - 1] * static_cast<float>(lc) +
                         rbox.half_area() * static_cast<float>(rsum);
      if (cost < best_cost) {
        best_cost = cost;
        best_axis = axis;
        best_split = cmin_a[axis] + span * (static_cast<float>(i) / static_cast<float>(kBins));
      }
    }
  }

  if (best_axis < 0) return false;

  // In-place Hoare partition around SAH split plane
  uint32_t i = node.left_first;
  uint32_t j = node.left_first + node.tri_count - 1u;
  while (i <= j) {
    const V3& c = centroids[tri_indices[i]];
    const float cv = (best_axis == 0) ? c.x : ((best_axis == 1) ? c.y : c.z);
    if (cv < best_split) {
      ++i;
    } else {
      std::swap(tri_indices[i], tri_indices[j]);
      if (j == 0u) break;
      --j;
    }
  }
  const uint32_t left_count = i - node.left_first;
  if (left_count == 0u || left_count == node.tri_count) return false;

  const uint32_t first_orig = node.left_first;
  const uint32_t total_orig = node.tri_count;
  const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
  const uint32_t right_idx = left_idx + 1u;
  nodes.emplace_back();
  nodes.emplace_back();

  nodes[left_idx].left_first = first_orig;
  nodes[left_idx].tri_count = left_count;
  nodes[right_idx].left_first = i;
  nodes[right_idx].tri_count = total_orig - left_count;

  // Update parent after `emplace_back` (avoid invalidated reference!)
  nodes[node_idx].left_first = left_idx;
  nodes[node_idx].tri_count = 0u;
  out_left = left_idx;
  out_right = right_idx;
  return true;
}

void build_bvh_recursive(
    std::vector<PtBvhNode>& nodes,
    std::vector<uint32_t>& tri_indices,
    const std::vector<V3>& centroids,
    const std::vector<Aabb>& tri_aabbs,
    uint32_t node_idx) {
  uint32_t left_idx = 0u;
  uint32_t right_idx = 0u;
  if (!split_bvh_node(nodes, tri_indices, centroids, tri_aabbs, node_idx, left_idx, right_idx)) {
    return;
  }
  build_bvh_recursive(nodes, tri_indices, centroids, tri_aabbs, left_idx);
  build_bvh_recursive(nodes, tri_indices, centroids, tri_aabbs, right_idx);
}

void build_bvh_parallel(
    PtScene& sc,
    const std::vector<V3>& centroids,
    const std::vector<Aabb>& tri_aabbs) {
  const size_t n_threads = bs::default_num_threads();
  const uint32_t total_prims = sc.nodes[0].tri_count;
  if (n_threads <= 1u || total_prims < 4096u) {
    build_bvh_recursive(sc.nodes, sc.tri_indices, centroids, tri_aabbs, 0u);
    return;
  }

  // Top-down balanced frontier split: always split the largest subtree until we have
  // enough disjoint subtrees to saturate all worker threads cleanly.
  const size_t target_frontier = std::clamp<size_t>(n_threads * 8u, 16u, 64u);
  std::vector<uint32_t> frontier;
  frontier.reserve(target_frontier + 2u);
  frontier.push_back(0u);

  while (frontier.size() < target_frontier) {
    size_t best_pos = frontier.size();
    uint32_t best_cnt = 2048u;
    for (size_t k = 0u; k < frontier.size(); ++k) {
      const uint32_t c = sc.nodes[frontier[k]].tri_count;
      if (c > best_cnt) {
        best_cnt = c;
        best_pos = k;
      }
    }
    if (best_pos == frontier.size()) break;

    const uint32_t node_idx = frontier[best_pos];
    uint32_t left_idx = 0u;
    uint32_t right_idx = 0u;
    if (split_bvh_node(sc.nodes, sc.tri_indices, centroids, tri_aabbs, node_idx, left_idx, right_idx)) {
      frontier[best_pos] = left_idx;
      frontier.push_back(right_idx);
    } else {
      // Cannot split further (already finalized as leaf); remove from active frontier.
      frontier.erase(frontier.begin() + static_cast<std::ptrdiff_t>(best_pos));
      if (frontier.empty()) break;
    }
  }

  if (frontier.empty()) return;

  // Build each disjoint frontier subtree in parallel into its own local node buffer.
  // Every subtree owns a strictly disjoint slice of `sc.tri_indices`, so partitioning is race-free.
  std::vector<std::vector<PtBvhNode>> sub_trees(frontier.size());
  bs::parallel_for(0u, frontier.size(), [&](size_t k) {
    auto& local_nodes = sub_trees[k];
    const PtBvhNode root_k = sc.nodes[frontier[k]];
    local_nodes.reserve(static_cast<size_t>(root_k.tri_count) * 2u);
    local_nodes.push_back(root_k);
    build_bvh_recursive(local_nodes, sc.tri_indices, centroids, tri_aabbs, 0u);
  }, 1u);

  // Deterministically stitch local subtrees into `sc.nodes` preserving adjacent `(left, left+1)` child pairs.
  for (size_t k = 0u; k < frontier.size(); ++k) {
    const uint32_t f_idx = frontier[k];
    const auto& sub = sub_trees[k];
    if (sub.empty()) continue;
    if (sub.size() == 1u) {
      sc.nodes[f_idx] = sub[0];
      continue;
    }
    const uint32_t base = static_cast<uint32_t>(sc.nodes.size()) - 1u;
    PtBvhNode patched_root = sub[0];
    if (patched_root.tri_count == 0u) patched_root.left_first += base;
    sc.nodes[f_idx] = patched_root;
    for (size_t m = 1u; m < sub.size(); ++m) {
      PtBvhNode n = sub[m];
      if (n.tri_count == 0u) n.left_first += base;
      sc.nodes.push_back(n);
    }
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
  std::iota(sc.tri_indices.begin(), sc.tri_indices.end(), 0u);

  std::vector<V3> centroids(np);
  std::vector<Aabb> prim_aabbs(np);
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 a = to_v3(sc.tris[i].p0);
      const V3 b_p = to_v3(sc.tris[i].p1);
      const V3 c = to_v3(sc.tris[i].p2);
      centroids[i] = (a + b_p + c) * (1.0f / 3.0f);
      Aabb box{};
      box.grow(a);
      box.grow(b_p);
      box.grow(c);
      prim_aabbs[i] = box;
    }
  }, 2048u);
  bs::parallel_for_range(0u, nh, [&](size_t b, size_t e) {
    for (size_t j = b; j < e; ++j) {
      const auto& seg = sc.hair_segs[j];
      const V3 a = to_v3(seg.p0);
      const V3 b_p = to_v3(seg.p1);
      const float ra = seg.r0 + 1.5e-5f;
      const float rb = seg.r1 + 1.5e-5f;
      const size_t pi = nt + j;
      centroids[pi] = (a + b_p) * 0.5f;
      Aabb box{};
      box.grow(a - V3{ra, ra, ra});
      box.grow(a + V3{ra, ra, ra});
      box.grow(b_p - V3{rb, rb, rb});
      box.grow(b_p + V3{rb, rb, rb});
      prim_aabbs[pi] = box;
    }
  }, 2048u);
  Aabb glob{};
  for (size_t i = 0u; i < np; ++i) glob.grow(prim_aabbs[i]);
  sc.bmin = {glob.mn.x, glob.mn.y, glob.mn.z};
  sc.bmax = {glob.mx.x, glob.mx.y, glob.mx.z};

  sc.nodes.reserve(np * 2u);
  PtBvhNode root{};
  root.left_first = 0u;
  root.tri_count = static_cast<uint32_t>(np);
  sc.nodes.push_back(root);
  build_bvh_parallel(sc, centroids, prim_aabbs);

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
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return false;

  float best_t = ray.tmax;
  float best_u = 0.0f, best_v = 0.0f;
  uint32_t best_tri = 0u;
  bool best_is_hair = false;
  V3 best_hn{}, best_ht{};
  bool any = false;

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
      if (sp == 0) break;
      cur = stack[--sp];
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, best_t);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, best_t);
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
  int sp = 0;
  uint32_t cur = 0u;
  if (intersect_aabb_dist(scene.nodes[0], ray, ray.tmax) >= 1e29f) return false;

  float best_t = ray.tmax;
  float best_u = 0.0f, best_v = 0.0f;
  uint32_t best_tri = 0u;
  bool any = false;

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
      if (sp == 0) break;
      cur = stack[--sp];
    } else {
      const uint32_t c0 = node.left_first;
      const uint32_t c1 = c0 + 1u;
      const float d0 = intersect_aabb_dist(scene.nodes[c0], ray, best_t);
      const float d1 = intersect_aabb_dist(scene.nodes[c1], ray, best_t);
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
        if (sp < 64) stack[sp++] = c1;
        cur = c0;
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
        if (sp < 64) stack[sp++] = c1;
        cur = c0;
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
