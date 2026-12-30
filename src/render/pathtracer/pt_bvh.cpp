// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: 8-Bin Surface Area Heuristic (SAH) Flat BVH Builder & Watertight Ray-Triangle Traversal.
 */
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

void build_bvh_recursive(
    PtScene& sc,
    const std::vector<V3>& centroids,
    const std::vector<Aabb>& tri_aabbs,
    uint32_t node_idx) {
  PtBvhNode& node = sc.nodes[node_idx];
  Aabb nb{};
  Aabb cb{};
  for (uint32_t i = 0u; i < node.tri_count; ++i) {
    const uint32_t ti = sc.tri_indices[node.left_first + i];
    nb.grow(tri_aabbs[ti]);
    cb.grow(centroids[ti]);
  }
  node.bmin = {nb.mn.x, nb.mn.y, nb.mn.z};
  node.bmax = {nb.mx.x, nb.mx.y, nb.mx.z};

  if (node.tri_count <= 4u) return;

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
      const uint32_t ti = sc.tri_indices[node.left_first + i];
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

  if (best_axis < 0) return;

  // In-place Hoare partition around SAH split plane
  uint32_t i = node.left_first;
  uint32_t j = node.left_first + node.tri_count - 1u;
  while (i <= j) {
    const V3& c = centroids[sc.tri_indices[i]];
    const float cv = (best_axis == 0) ? c.x : ((best_axis == 1) ? c.y : c.z);
    if (cv < best_split) {
      ++i;
    } else {
      std::swap(sc.tri_indices[i], sc.tri_indices[j]);
      if (j == 0u) break;
      --j;
    }
  }
  const uint32_t left_count = i - node.left_first;
  if (left_count == 0u || left_count == node.tri_count) return;

  const uint32_t first_orig = node.left_first;
  const uint32_t total_orig = node.tri_count;
  const uint32_t left_idx = static_cast<uint32_t>(sc.nodes.size());
  const uint32_t right_idx = left_idx + 1u;
  sc.nodes.emplace_back();
  sc.nodes.emplace_back();

  sc.nodes[left_idx].left_first = first_orig;
  sc.nodes[left_idx].tri_count = left_count;
  sc.nodes[right_idx].left_first = i;
  sc.nodes[right_idx].tri_count = total_orig - left_count;

  // Update parent after `emplace_back` (avoid invalidated reference!)
  sc.nodes[node_idx].left_first = left_idx;
  sc.nodes[node_idx].tri_count = 0u;

  build_bvh_recursive(sc, centroids, tri_aabbs, left_idx);
  build_bvh_recursive(sc, centroids, tri_aabbs, right_idx);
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
  Aabb glob{};
  for (size_t i = 0u; i < nt; ++i) {
    const V3 a = to_v3(sc.tris[i].p0);
    const V3 b = to_v3(sc.tris[i].p1);
    const V3 c = to_v3(sc.tris[i].p2);
    centroids[i] = (a + b + c) * (1.0f / 3.0f);
    prim_aabbs[i].grow(a);
    prim_aabbs[i].grow(b);
    prim_aabbs[i].grow(c);
    glob.grow(prim_aabbs[i]);
  }
  for (size_t j = 0u; j < nh; ++j) {
    const auto& seg = sc.hair_segs[j];
    const V3 a = to_v3(seg.p0);
    const V3 b = to_v3(seg.p1);
    const float ra = seg.r0 + 1.5e-5f;
    const float rb = seg.r1 + 1.5e-5f;
    const size_t pi = nt + j;
    centroids[pi] = (a + b) * 0.5f;
    prim_aabbs[pi].grow(a - V3{ra, ra, ra});
    prim_aabbs[pi].grow(a + V3{ra, ra, ra});
    prim_aabbs[pi].grow(b - V3{rb, rb, rb});
    prim_aabbs[pi].grow(b + V3{rb, rb, rb});
    glob.grow(prim_aabbs[pi]);
  }
  sc.bmin = {glob.mn.x, glob.mn.y, glob.mn.z};
  sc.bmax = {glob.mx.x, glob.mx.y, glob.mx.z};

  sc.nodes.reserve(np * 2u);
  PtBvhNode root{};
  root.left_first = 0u;
  root.tri_count = static_cast<uint32_t>(np);
  sc.nodes.push_back(root);
  build_bvh_recursive(sc, centroids, prim_aabbs, 0u);

  // Tag native hair curve indices with `kHairSegFlag` after SAH partitioning so `build_bvh_recursive` stays branchless!
  for (uint32_t& idx : sc.tri_indices) {
    if (idx >= static_cast<uint32_t>(nt)) {
      idx = kHairSegFlag | (idx - static_cast<uint32_t>(nt));
    }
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
  std::vector<PtTriangle> tris;
  std::vector<PtHairSeg> hair_segs;
  size_t est_tris = 0u;
  size_t est_hair = 0u;
  for (const auto& p : skel.parts) {
    est_hair += p.hair_curves.size();
    est_tris += p.hair_curves.empty() ? (p.indices.size() / 3u) : static_cast<size_t>(p.hair_base_cap_tri_count + 256u);
  }
  tris.reserve(est_tris + (env_preset == PtEnvPreset::None ? 0u : 2200u));
  hair_segs.reserve(est_hair);

  using M = bs::anatomy::BoneMaterialKind;
  for (const auto& p : skel.parts) {
    const bool use_native_curves = !p.hair_curves.empty();
    if (use_native_curves) {
      for (const auto& cs : p.hair_curves) {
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
        hair_segs.push_back(hs);
      }
    }
    const size_t nv = p.positions.size() / 3u;
    if (nv < 3u || p.indices.size() < 3u) continue;
    const bool has_n = (p.normals.size() == nv * 3u);
    const bool has_ao = (p.vertex_ao.size() == nv);
    const bool has_vm = (p.vertex_material.size() == nv);
    const bool has_fib = (p.vertex_fiber_oct.size() == nv * 2u);
    const bool has_uv = (p.vertex_uv.size() == nv * 2u);
    const uint8_t def_m = static_cast<uint8_t>(p.material);

    for (size_t t = 0u; t + 2u < p.indices.size(); t += 3u) {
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
      if (use_native_curves && (t / 3u) >= p.hair_base_cap_tri_count &&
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
      tris.push_back(tr);
    }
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
        // Transparent refractive cornea/tear/lens shells & translucent 40-um vellus peach-fuzz transmit direct shadow rays!
        if (m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearOpticalLens) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) {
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
            m == static_cast<uint8_t>(M::HairVellusPeachFuzz)) {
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
