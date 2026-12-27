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

}  // namespace

PtScene build_pathtracer_scene_from_triangles(std::vector<PtTriangle> tris) {
  const auto t0 = std::chrono::steady_clock::now();
  PtScene sc{};
  sc.tris = std::move(tris);
  const size_t nt = sc.tris.size();
  if (nt == 0u) return sc;

  sc.tri_indices.resize(nt);
  std::iota(sc.tri_indices.begin(), sc.tri_indices.end(), 0u);

  std::vector<V3> centroids(nt);
  std::vector<Aabb> tri_aabbs(nt);
  Aabb glob{};
  for (size_t i = 0u; i < nt; ++i) {
    const V3 a = to_v3(sc.tris[i].p0);
    const V3 b = to_v3(sc.tris[i].p1);
    const V3 c = to_v3(sc.tris[i].p2);
    centroids[i] = (a + b + c) * (1.0f / 3.0f);
    tri_aabbs[i].grow(a);
    tri_aabbs[i].grow(b);
    tri_aabbs[i].grow(c);
    glob.grow(tri_aabbs[i]);
  }
  sc.bmin = {glob.mn.x, glob.mn.y, glob.mn.z};
  sc.bmax = {glob.mx.x, glob.mx.y, glob.mx.z};

  sc.nodes.reserve(nt * 2u);
  PtBvhNode root{};
  root.left_first = 0u;
  root.tri_count = static_cast<uint32_t>(nt);
  sc.nodes.push_back(root);
  build_bvh_recursive(sc, centroids, tri_aabbs, 0u);

  const auto t1 = std::chrono::steady_clock::now();
  sc.bvh_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return sc;
}

PtScene build_pathtracer_scene(
    const bs::anatomy::ProceduralSkeleton& skel,
    PtEnvPreset env_preset,
    float floor_y_m) {
  std::vector<PtTriangle> tris;
  size_t est_tris = 0u;
  for (const auto& p : skel.parts) est_tris += p.indices.size() / 3u;
  tris.reserve(est_tris + (env_preset == PtEnvPreset::None ? 0u : 2200u));

  for (const auto& p : skel.parts) {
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
      if (mat_id == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell)) continue;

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
  return build_pathtracer_scene_from_triangles(std::move(tris));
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
  bool any = false;

  for (;;) {
    const PtBvhNode& node = scene.nodes[cur];
    if (node.tri_count > 0u) {
      for (uint32_t i = 0u; i < node.tri_count; ++i) {
        const uint32_t ti = scene.tri_indices[node.left_first + i];
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[ti], ray, best_t, th, u, v)) {
          best_t = th;
          best_u = u;
          best_v = v;
          best_tri = ti;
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
        const uint32_t ti = scene.tri_indices[node.left_first + i];
        const uint8_t m = scene.tris[ti].mat_id;
        if (m != sss_mat_id && m != kSkin && m != kLip) continue;
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[ti], ray, best_t, th, u, v)) {
          best_t = th;
          best_u = u;
          best_v = v;
          best_tri = ti;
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
        const uint32_t ti = scene.tri_indices[node.left_first + i];
        const uint8_t m = scene.tris[ti].mat_id;
        // Transparent refractive cornea/tear/lens shells & translucent 40-um vellus peach-fuzz transmit direct shadow rays!
        if (m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearOpticalLens) ||
            m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) {
          continue;
        }
        float th = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(scene.tris[ti], ray, ray.tmax, th, u, v)) return true;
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

}  // namespace pt_detail
}  // namespace bs::render
