// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C1 Cloth XPBD Contact, Belt/Strap Compression, Boot-Top Stacking & Self-Collision Engine.
 */
#include "anatomy/clothing/cloth_xpbd_internal.h"
#include "core/parallel_for.h"

#include <atomic>
#include <utility>

namespace bs::anatomy::cloth_xpbd_detail {

namespace {

/// Exact Voronoi-region closest point on triangle (a, b, c) to query point p (Christer Ericson).
inline V3 closest_point_on_triangle(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a;
  const V3 ac = c - a;
  const V3 ap = p - a;
  const float d1 = dot3(ab, ap);
  const float d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;

  const V3 bp = p - b;
  const float d3 = dot3(ab, bp);
  const float d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    return a + ab * v;
  }

  const V3 cp = p - c;
  const float d5 = dot3(ab, cp);
  const float d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    return a + ac * w;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    return b + (c - b) * w;
  }

  const float denom = 1.0f / std::max(1e-12f, va + vb + vc);
  const float v = vb * denom;
  const float w = vc * denom;
  return a + ab * v + ac * w;
}

}  // namespace

void ClothContactGrid::clear() noexcept {
  tris.clear();
  cell_offsets.clear();
  cell_tris.clear();
  nx = ny = nz = 0;
}

void ClothContactGrid::append_mesh(const ProceduralBoneMesh& mesh, uint8_t layer_tag) {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv < 3u || mesh.indices.size() < 3u) return;
  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  const size_t nt = mesh.indices.size() / 3u;
  std::vector<ColliderTri> local_tris(nt);
  std::vector<uint8_t> valid(nt, 0u);
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t ia = mesh.indices[t * 3u];
      const uint32_t ib = mesh.indices[t * 3u + 1u];
      const uint32_t ic = mesh.indices[t * 3u + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const V3 a{mesh.positions[ia * 3u], mesh.positions[ia * 3u + 1u], mesh.positions[ia * 3u + 2u]};
      const V3 b_pt{mesh.positions[ib * 3u], mesh.positions[ib * 3u + 1u], mesh.positions[ib * 3u + 2u]};
      const V3 c{mesh.positions[ic * 3u], mesh.positions[ic * 3u + 1u], mesh.positions[ic * 3u + 2u]};
      const V3 fn = cross3(b_pt - a, c - a);
      const float fl = len3(fn);
      if (fl < 1e-9f) continue;
      const V3 ctr = (a + b_pt + c) * (1.0f / 3.0f);
      float r2 = 0.0f;
      r2 = std::max(r2, len2_3(a - ctr));
      r2 = std::max(r2, len2_3(b_pt - ctr));
      r2 = std::max(r2, len2_3(c - ctr));
      uint8_t reg = 0u;
      if (has_j) {
        const uint8_t ra = body_region_from_joint(mesh.vertex_joint_id[ia]);
        const uint8_t rb = body_region_from_joint(mesh.vertex_joint_id[ib]);
        const uint8_t rc = body_region_from_joint(mesh.vertex_joint_id[ic]);
        if (ra == rb || ra == rc) reg = ra;
        else if (rb == rc) reg = rb;
        else reg = std::max({ra, rb, rc});
      }
      local_tris[t] = {a, b_pt, c, ctr, fn * (1.0f / fl), layer_tag, reg, r2};
      valid[t] = 1u;
    }
  }, 1024u);

  tris.reserve(tris.size() + nt);
  for (size_t t = 0u; t < nt; ++t) {
    if (valid[t] != 0u) tris.push_back(local_tris[t]);
  }
}

namespace {

struct LayerQueryResult {
  bool found = false;
  float pen_m = 0.0f;
  V3 q{};
  V3 n{};
};

inline LayerQueryResult query_layer_contact(
    const std::vector<ColliderTri>& tris,
    const std::vector<uint32_t>& cell_offsets,
    const std::vector<uint32_t>& cell_tris,
    const V3& bmin,
    float inv_cell,
    int nx,
    int ny,
    int nz,
    float query_margin,
    const V3& p,
    const V3& cloth_n_hint,
    uint8_t target_layer,
    float clear_m,
    uint8_t cloth_region,
    float y_norm) noexcept {
  LayerQueryResult res{};
  if (tris.empty() || nx <= 0 || ny <= 0 || nz <= 0) return res;
  const int ix = static_cast<int>(std::floor((p.x - bmin.x) * inv_cell));
  const int iy = static_cast<int>(std::floor((p.y - bmin.y) * inv_cell));
  const int iz = static_cast<int>(std::floor((p.z - bmin.z) * inv_cell));
  if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return res;

  const size_t ci = (static_cast<size_t>(iz) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) *
                        static_cast<size_t>(nx) + static_cast<size_t>(ix);
  const uint32_t beg = cell_offsets[ci];
  const uint32_t end = cell_offsets[ci + 1u];
  if (beg >= end) return res;

  const float max_d2 = query_margin * query_margin;
  float best_d2 = max_d2;
  float best_ndot = 1.0f;
  V3 best_q{};
  V3 best_n{};

  for (uint32_t k = beg; k < end; ++k) {
    const ColliderTri& tr = tris[cell_tris[k]];
    if (tr.layer != target_layer) continue;
    if (!regions_compatible(cloth_region, tr.region, y_norm)) continue;
    // Smooth front-face alignment guard: feathers multi-layer contact smoothly across [0.16..0.56]
    // instead of a discontinuous binary 0/1 jump at 0.36 that ripped outer vests along flanks & armpits!
    const float ndot = dot3(cloth_n_hint, tr.n);
    const float min_ndot = (target_layer == 0u) ? 0.08f : 0.16f;
    if (ndot < min_ndot) continue;
    // Conservative AABB-sphere lower-bound pruning before Voronoi point-on-triangle distance
    const V3 dctr = p - tr.ctr;
    const float lb = len3(dctr) - std::sqrt(tr.aabb_r2) - clear_m;
    if (lb > 0.0f && lb * lb >= best_d2) continue;

    const V3 q = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
    const V3 diff = p - q;
    const float d2 = len2_3(diff);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_ndot = ndot;
      best_q = q;
      best_n = tr.n;
      res.found = true;
    }
  }
  if (!res.found) return res;

  // Smooth Baerentzen-Aanaes ridge pseudonormal when near/inside clearance to prevent edge-tie jitter
  V3 eff_n = best_n;
  if (dot3(p - best_q, best_n) < clear_m + 0.0012f) {
    const float tie_r = std::sqrt(std::max(0.0f, best_d2)) + 0.00025f;
    const float tie_d2 = tie_r * tie_r;
    const float min_ndot = (target_layer == 0u) ? 0.08f : 0.16f;
    V3 p_acc{};
    for (uint32_t k = beg; k < end; ++k) {
      const ColliderTri& tr = tris[cell_tris[k]];
      if (tr.layer != target_layer) continue;
      if (!regions_compatible(cloth_region, tr.region, y_norm)) continue;
      if (dot3(cloth_n_hint, tr.n) < min_ndot) continue;
      if (len2_3(p - tr.ctr) > 2.05f * (tie_d2 + tr.aabb_r2)) continue;
      const V3 q = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
      if (len2_3(p - q) <= tie_d2) p_acc = p_acc + tr.n;
    }
    if (len2_3(p_acc) > 1e-8f) eff_n = norm3(p_acc);
  }

  const float signed_h = dot3(p - best_q, eff_n);
  if (signed_h >= clear_m) {
    res.found = false;
    return res;
  }

  float pen = clear_m - signed_h;
  if (pen > query_margin * 1.25f) {
    res.found = false;
    return res;
  }
  if (target_layer > 0u) {
    pen *= smoothstep01(0.16f, 0.56f, best_ndot);
    if (pen < 1e-6f) {
      res.found = false;
      return res;
    }
  }
  res.pen_m = pen;
  res.q = best_q;
  res.n = eff_n;
  return res;
}

}  // namespace

void ClothContactGrid::finalize_grid(float cell_size_m, float query_margin_m) {
  cell_offsets.clear();
  cell_tris.clear();
  if (tris.empty()) return;

  cell_size = std::max(0.012f, cell_size_m);
  query_margin = std::max(0.006f, query_margin_m);

  bmin = {1e9f, 1e9f, 1e9f};
  bmax = {-1e9f, -1e9f, -1e9f};
  for (const auto& t : tris) {
    for (const V3& v : {t.a, t.b, t.c}) {
      bmin.x = std::min(bmin.x, v.x); bmax.x = std::max(bmax.x, v.x);
      bmin.y = std::min(bmin.y, v.y); bmax.y = std::max(bmax.y, v.y);
      bmin.z = std::min(bmin.z, v.z); bmax.z = std::max(bmax.z, v.z);
    }
  }
  const float pad = query_margin + cell_size * 0.5f;
  bmin = bmin - V3{pad, pad, pad};
  bmax = bmax + V3{pad, pad, pad};

  // Cap dense cell resolution safely for giant poses or multi-meter bounds
  const V3 span = bmax - bmin;
  const float max_span = std::max({span.x, span.y, span.z, 0.25f});
  if (max_span / cell_size > 110.0f) {
    cell_size = max_span / 110.0f;
  }
  inv_cell = 1.0f / cell_size;

  nx = std::clamp(static_cast<int>(std::ceil(span.x * inv_cell)), 1, 112);
  ny = std::clamp(static_cast<int>(std::ceil(span.y * inv_cell)), 1, 112);
  nz = std::clamp(static_cast<int>(std::ceil(span.z * inv_cell)), 1, 112);
  const size_t total_cells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);

  cell_offsets.assign(total_cells + 1u, 0u);

  struct TriCellBox { int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0; };
  const size_t n_tris = tris.size();
  std::vector<TriCellBox> boxes(n_tris);
  bs::parallel_for_range(0u, n_tris, [&](size_t b, size_t e) {
    for (size_t ti = b; ti < e; ++ti) {
      const ColliderTri& t = tris[ti];
      const float tminx = std::min({t.a.x, t.b.x, t.c.x}) - query_margin;
      const float tmaxx = std::max({t.a.x, t.b.x, t.c.x}) + query_margin;
      const float tminy = std::min({t.a.y, t.b.y, t.c.y}) - query_margin;
      const float tmaxy = std::max({t.a.y, t.b.y, t.c.y}) + query_margin;
      const float tminz = std::min({t.a.z, t.b.z, t.c.z}) - query_margin;
      const float tmaxz = std::max({t.a.z, t.b.z, t.c.z}) + query_margin;
      boxes[ti] = {
          std::clamp(static_cast<int>(std::floor((tminx - bmin.x) * inv_cell)), 0, nx - 1),
          std::clamp(static_cast<int>(std::floor((tmaxx - bmin.x) * inv_cell)), 0, nx - 1),
          std::clamp(static_cast<int>(std::floor((tminy - bmin.y) * inv_cell)), 0, ny - 1),
          std::clamp(static_cast<int>(std::floor((tmaxy - bmin.y) * inv_cell)), 0, ny - 1),
          std::clamp(static_cast<int>(std::floor((tminz - bmin.z) * inv_cell)), 0, nz - 1),
          std::clamp(static_cast<int>(std::floor((tmaxz - bmin.z) * inv_cell)), 0, nz - 1),
      };
    }
  }, 1024u);

  // Pass 1: count triangle references per cell deterministically
  for (size_t ti = 0u; ti < n_tris; ++ti) {
    const TriCellBox& bx = boxes[ti];
    for (int iz = bx.z0; iz <= bx.z1; ++iz) {
      const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(ny * nx);
      for (int iy = bx.y0; iy <= bx.y1; ++iy) {
        const size_t yz_off = z_off + static_cast<size_t>(iy * nx);
        for (int ix = bx.x0; ix <= bx.x1; ++ix) {
          ++cell_offsets[yz_off + static_cast<size_t>(ix) + 1u];
        }
      }
    }
  }

  // Exclusive prefix sum
  for (size_t c = 0u; c < total_cells; ++c) {
    cell_offsets[c + 1u] += cell_offsets[c];
  }

  cell_tris.resize(cell_offsets[total_cells]);
  std::vector<uint32_t> write_cursor = cell_offsets;

  // Pass 2: fill CSR triangle list in deterministic triangle index order
  for (uint32_t ti = 0u; ti < static_cast<uint32_t>(n_tris); ++ti) {
    const TriCellBox& bx = boxes[ti];
    for (int iz = bx.z0; iz <= bx.z1; ++iz) {
      const size_t z_off = static_cast<size_t>(iz) * static_cast<size_t>(ny * nx);
      for (int iy = bx.y0; iy <= bx.y1; ++iy) {
        const size_t yz_off = z_off + static_cast<size_t>(iy * nx);
        for (int ix = bx.x0; ix <= bx.x1; ++ix) {
          const size_t ci = yz_off + static_cast<size_t>(ix);
          cell_tris[write_cursor[ci]++] = ti;
        }
      }
    }
  }
}

namespace {

inline void apply_coulomb_tangent_friction(
    V3& p,
    const V3& p_prev,
    const V3& n,
    float push_m,
    float friction_mu,
    float static_ratio) noexcept {
  if (friction_mu <= 0.0f) return;
  const V3 step = p - p_prev;
  const V3 step_tan = step - n * dot3(step, n);
  const float tan_len = len3(step_tan);
  if (tan_len <= 1e-7f) return;

  const float mu_s = friction_mu * std::clamp(static_ratio, 1.0f, 2.0f);
  const float stick_thresh = mu_s * push_m;
  if (tan_len <= stick_thresh) {
    // Static stiction: grips sub-millimeter tangential creep (straps, collars, waistbands hold firm!)
    p = p - step_tan * 0.88f;
  } else {
    // C1-continuous Stribeck-Coulomb static-to-kinetic slip decay (no discontinuity at stick_thresh!)
    const float excess = tan_len - stick_thresh;
    const float stribeck = std::exp(-excess / std::max(1.0e-5f, stick_thresh * 0.75f));
    const float kin_limit = friction_mu * push_m * 1.15f;
    const float eff_resist = stick_thresh * 0.88f * stribeck + kin_limit * (1.0f - stribeck);
    const float damp = std::min(0.88f, eff_resist / tan_len);
    p = p - step_tan * damp;
  }
}

}  // namespace

bool ClothContactGrid::resolve_vertex_contact(
    V3& p,
    const V3& p_prev,
    const V3& cloth_n_hint,
    float min_clearance_m,
    float friction_mu,
    float& out_pen_m,
    float static_ratio,
    uint8_t cloth_region,
    float h_scale) const noexcept {
  out_pen_m = 0.0f;
  if (tris.empty() || nx <= 0 || ny <= 0 || nz <= 0) return false;

  const int ix = static_cast<int>(std::floor((p.x - bmin.x) * inv_cell));
  const int iy = static_cast<int>(std::floor((p.y - bmin.y) * inv_cell));
  const int iz = static_cast<int>(std::floor((p.z - bmin.z) * inv_cell));
  if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return false;

  const size_t ci = (static_cast<size_t>(iz) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) *
                        static_cast<size_t>(nx) + static_cast<size_t>(ix);
  const uint32_t beg = cell_offsets[ci];
  const uint32_t end = cell_offsets[ci + 1u];
  if (beg >= end) return false;

  const float y_norm = p.y / std::max(0.5f, h_scale);
  const float max_d2 = query_margin * query_margin;
  float best_d2 = max_d2;
  bool found = false;
  V3 best_q{};
  V3 best_n{};

  for (uint32_t k = beg; k < end; ++k) {
    const ColliderTri& tr = tris[cell_tris[k]];
    // Strictly resolve against live skin substrate (`layer 0`) with compatible anatomical region & front-facing normal!
    if (tr.layer != 0u) continue;
    if (!regions_compatible(cloth_region, tr.region, y_norm)) continue;
    if (dot3(cloth_n_hint, tr.n) < 0.14f) continue;
    const V3 dctr = p - tr.ctr;
    const float lb = len3(dctr) - std::sqrt(tr.aabb_r2) - min_clearance_m;
    if (lb > 0.0f && lb * lb >= best_d2) continue;

    const V3 q = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
    const V3 diff = p - q;
    const float d2 = len2_3(diff);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_q = q;
      best_n = tr.n;
      found = true;
    }
  }
  if (!found) return false;

  const float signed_h = dot3(p - best_q, best_n);
  if (signed_h >= min_clearance_m) return false;

  // Reject spurious huge jump if a vertex slipped past the back of a very thin feature
  const float pen = min_clearance_m - signed_h;
  if (pen > query_margin * 1.15f) return false;

  out_pen_m = pen;
  const float push = std::min(pen, 0.0085f);
  const V3 push_dir = norm3(best_n * 0.72f + cloth_n_hint * 0.28f);
  p = p + push_dir * push;
  apply_coulomb_tangent_friction(p, p_prev, push_dir, push, friction_mu, static_ratio);
  return true;
}

bool ClothContactGrid::resolve_multilayer_contact(
    V3& p,
    const V3& p_prev,
    const V3& cloth_n_hint,
    float min_clearance_m,
    float cloth_half_thickness_m,
    const std::array<float, 4>& layer_lofts,
    float friction_mu,
    float static_ratio,
    float& out_max_pen_m,
    uint8_t* out_hit_layers,
    uint8_t cloth_region,
    float h_scale) const noexcept {
  out_max_pen_m = 0.0f;
  if (out_hit_layers) *out_hit_layers = 0u;
  if (tris.empty() || nx <= 0 || ny <= 0 || nz <= 0) return false;

  const float y_norm = p.y / std::max(0.5f, h_scale);
  bool any_hit = false;
  uint8_t hit_mask = 0u;
  // Strict inner-to-outer sequential projection: Skin(0) -> BaseLayer(1) -> LowerLayer(2) -> Footwear(3).
  // Each active layer adds its own thickness-offset air-loft so outerwear rests naturally over inner knitwear.
  for (uint8_t layer = 0u; layer < 4u; ++layer) {
    const float layer_clear =
        min_clearance_m + cloth_half_thickness_m + std::max(0.0f, layer_lofts[layer]);
    const LayerQueryResult qr = query_layer_contact(
        tris, cell_offsets, cell_tris, bmin, inv_cell, nx, ny, nz, query_margin, p, cloth_n_hint,
        layer, layer_clear, cloth_region, y_norm);
    if (!qr.found) continue;

    out_max_pen_m = std::max(out_max_pen_m, qr.pen_m);
    // Smooth capped per-substep outward lift blended with garment normal (eliminates explosive 28 mm sideways spikes!)
    const float push = std::min(qr.pen_m, (layer == 0u) ? 0.010f : 0.0065f);
    const V3 push_dir = norm3(qr.n * 0.72f + cloth_n_hint * 0.28f);
    p = p + push_dir * push;
    apply_coulomb_tangent_friction(p, p_prev, push_dir, push, friction_mu, static_ratio);
    hit_mask |= static_cast<uint8_t>(1u << layer);
    any_hit = true;
  }
  if (out_hit_layers) *out_hit_layers = hit_mask;
  return any_hit;
}

float ClothContactGrid::measure_penetration_m(
    const V3& p,
    const V3& cloth_n_hint,
    float min_clearance_m,
    uint8_t cloth_region,
    float h_scale) const noexcept {
  const float y_norm = p.y / std::max(0.5f, h_scale);
  float worst = 0.0f;
  for (uint8_t layer = 0u; layer < 4u; ++layer) {
    const LayerQueryResult qr = query_layer_contact(
        tris, cell_offsets, cell_tris, bmin, inv_cell, nx, ny, nz, query_margin, p, cloth_n_hint,
        layer, min_clearance_m, cloth_region, y_norm);
    if (qr.found) worst = std::max(worst, qr.pen_m);
  }
  return worst;
}

float ClothContactGrid::measure_multilayer_penetration_m(
    const V3& p,
    const V3& cloth_n_hint,
    float min_clearance_m,
    float cloth_half_thickness_m,
    const std::array<float, 4>& layer_lofts,
    uint8_t cloth_region,
    float h_scale) const noexcept {
  const float y_norm = p.y / std::max(0.5f, h_scale);
  float worst = 0.0f;
  for (uint8_t layer = 0u; layer < 4u; ++layer) {
    const float layer_clear =
        min_clearance_m + cloth_half_thickness_m + std::max(0.0f, layer_lofts[layer]);
    const LayerQueryResult qr = query_layer_contact(
        tris, cell_offsets, cell_tris, bmin, inv_cell, nx, ny, nz, query_margin, p, cloth_n_hint,
        layer, layer_clear, cloth_region, y_norm);
    if (qr.found) worst = std::max(worst, qr.pen_m);
  }
  return worst;
}

void BeltStrapField::extract_from_skeleton(const ProceduralSkeleton& skel, float h_scale) {
  has_waist_belt = false;
  belt_radius.fill(0.0f);
  belt_bin_valid.fill(0u);
  strap_pts.clear();
  strap_nrms.clear();

  const ProceduralBoneMesh* props = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Clothing_Props" && !p.positions.empty()) {
      props = &p;
      break;
    }
  }
  if (!props) return;

  // Estimate live pelvis/waist height from pelvis joint vertices (`jid == 0`) on torso skin!
  V3 waist_ctr{0.0f, 0.995f * h_scale, 0.0f};
  {
    V3 acc{};
    size_t cnt = 0u;
    for (const auto& p : skel.parts) {
      if (p.name != "Skin_IntegumentTorso") continue;
      const size_t nv = p.positions.size() / 3u;
      const bool has_j = (p.vertex_joint_id.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (has_j && p.vertex_joint_id[i] != 0u && p.vertex_joint_id[i] != 1u) continue;
        acc = acc + V3{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        ++cnt;
      }
    }
    if (cnt >= 16u) waist_ctr = acc * (1.0f / static_cast<float>(cnt));
  }

  const size_t pnv = props->positions.size() / 3u;
  const bool has_vm = (props->vertex_material.size() == pnv);
  const bool has_n = (props->normals.size() == pnv * 3u);
  const bool has_j = (props->vertex_joint_id.size() == pnv);

  // 1. Detect circumferential waist belt ring from GearLeather prop vertices anchored near pelvis/lumbar!
  std::vector<V3> belt_verts;
  belt_verts.reserve(512u);
  V3 b_acc{};
  for (size_t i = 0u; i < pnv; ++i) {
    const uint8_t mat = has_vm ? props->vertex_material[i] : static_cast<uint8_t>(props->material);
    const uint8_t jid = has_j ? props->vertex_joint_id[i] : 2u;
    const V3 vp{props->positions[i * 3u], props->positions[i * 3u + 1u], props->positions[i * 3u + 2u]};
    const V3 vn = has_n ? norm3({props->normals[i * 3u], props->normals[i * 3u + 1u], props->normals[i * 3u + 2u]})
                        : V3{0.0f, 0.0f, 1.0f};
    if (mat == static_cast<uint8_t>(BoneMaterialKind::GearLeather) &&
        (jid == 0u || jid == 1u) && std::fabs(vp.y - waist_ctr.y) < 0.14f * h_scale) {
      belt_verts.push_back(vp);
      b_acc = b_acc + vp;
    } else if ((mat == static_cast<uint8_t>(BoneMaterialKind::GearLeather) ||
                mat == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) &&
               (jid == 2u || jid == 3u) && (i % 4u == 0u) && strap_pts.size() < 420u) {
      // Sample chest straps, harnesses, binocular lanyards & stethoscope tubing for subtle cloth indentation!
      strap_pts.push_back(vp);
      strap_nrms.push_back(vn);
    }
  }

  if (belt_verts.size() >= 64u) {
    belt_center = b_acc * (1.0f / static_cast<float>(belt_verts.size()));
    std::array<float, kBins> r_min{};
    r_min.fill(1e9f);
    for (const auto& vp : belt_verts) {
      if (std::fabs(vp.y - belt_center.y) > 0.045f * h_scale) continue;
      const float dx = vp.x - belt_center.x;
      const float dz = vp.z - belt_center.z;
      const float r = std::hypot(dx, dz);
      if (r < 0.06f * h_scale || r > 0.34f * h_scale) continue;
      const float ang = std::atan2(dx, dz);
      const int bi = std::clamp(static_cast<int>(((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kBins)), 0, kBins - 1);
      r_min[static_cast<size_t>(bi)] = std::min(r_min[static_cast<size_t>(bi)], r);
      belt_bin_valid[static_cast<size_t>(bi)] = 1u;
    }
    int valid_cnt = 0;
    for (int i = 0; i < kBins; ++i) {
      if (belt_bin_valid[static_cast<size_t>(i)]) {
        belt_radius[static_cast<size_t>(i)] = r_min[static_cast<size_t>(i)];
        ++valid_cnt;
      }
    }
    if (valid_cnt >= 16) {
      has_waist_belt = true;
      belt_half_h = 0.026f * h_scale;
      // Fill any missing bins cleanly by nearest valid neighbor interpolation
      for (int i = 0; i < kBins; ++i) {
        if (belt_bin_valid[static_cast<size_t>(i)]) continue;
        int prev = (i + kBins - 1) % kBins;
        int next = (i + 1) % kBins;
        for (int s = 0; s < kBins && !belt_bin_valid[static_cast<size_t>(prev)]; ++s) prev = (prev + kBins - 1) % kBins;
        for (int s = 0; s < kBins && !belt_bin_valid[static_cast<size_t>(next)]; ++s) next = (next + 1) % kBins;
        belt_radius[static_cast<size_t>(i)] = 0.5f * (belt_radius[static_cast<size_t>(prev)] +
                                                      belt_radius[static_cast<size_t>(next)]);
      }
    }
  }
}

bool BeltStrapField::apply_to_vertex(
    V3& p,
    const V3& n_hint,
    float h_scale,
    bool is_lower_garment,
    float& out_cinch_pin) const noexcept {
  out_cinch_pin = 0.0f;
  bool modified = false;

  if (has_waist_belt) {
    const float dy = std::fabs(p.y - belt_center.y);
    const float zone_h = belt_half_h * 1.45f;
    if (dy < zone_h) {
      const float dx = p.x - belt_center.x;
      const float dz = p.z - belt_center.z;
      const float r = std::hypot(dx, dz);
      if (r > 0.05f * h_scale && r < 0.36f * h_scale) {
        const float ang = std::atan2(dx, dz);
        const float fb = ((ang + kPi) / (2.0f * kPi)) * static_cast<float>(kBins);
        const int b0 = std::clamp(static_cast<int>(std::floor(fb)), 0, kBins - 1);
        const int b1 = (b0 + 1) % kBins;
        const float ft = clamp01(fb - std::floor(fb));
        const float rb = belt_radius[static_cast<size_t>(b0)] * (1.0f - ft) +
                         belt_radius[static_cast<size_t>(b1)] * ft;
        const float target_r = rb - (is_lower_garment ? 0.0022f : 0.0028f) * h_scale;
        const float w_band = 1.0f - smoothstep01(belt_half_h * 0.55f, zone_h, dy);
        if (r > target_r && w_band > 0.02f) {
          const float pull = std::min((r - target_r) * 0.65f * w_band, 0.0085f * h_scale);
          const float inv_r = 1.0f / r;
          p.x -= dx * inv_r * pull;
          p.z -= dz * inv_r * pull;
          out_cinch_pin = std::max(out_cinch_pin, 0.72f * w_band);
          modified = true;
        }
      }
    }
  }

  // Subtle inward compression directly under torso/chest straps (crossbody sling, harness, stethoscope)
  if (!is_lower_garment && !strap_pts.empty()) {
    const float r_eff = 0.0115f * h_scale;
    const float r_eff2 = r_eff * r_eff;
    for (size_t s = 0u; s < strap_pts.size(); ++s) {
      const V3 d = strap_pts[s] - p;
      const float d2 = len2_3(d);
      if (d2 < r_eff2 && d2 > 1e-10f) {
        // Strap lies just outside the garment along its normal
        const float dn = dot3(d, n_hint);
        if (dn > -0.002f * h_scale && dn < 0.0095f * h_scale) {
          const float w = 1.0f - std::sqrt(d2) / r_eff;
          p = p - n_hint * (0.0014f * h_scale * w);
          out_cinch_pin = std::max(out_cinch_pin, 0.28f * w);
          modified = true;
          break;
        }
      }
    }
  }

  return modified;
}

void BootCollarSpec::extract_from_skeleton(const ProceduralSkeleton& skel, float h_scale) {
  left = {};
  right = {};
  const ProceduralBoneMesh* boots = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Clothing_Footwear" && !p.positions.empty()) {
      boots = &p;
      break;
    }
  }
  if (!boots) return;

  const size_t nv = boots->positions.size() / 3u;
  const bool has_j = (boots->vertex_joint_id.size() == nv);
  std::vector<V3> pts_l, pts_r;
  pts_l.reserve(nv / 2u);
  pts_r.reserve(nv / 2u);

  for (size_t i = 0u; i < nv; ++i) {
    const V3 vp{boots->positions[i * 3u], boots->positions[i * 3u + 1u], boots->positions[i * 3u + 2u]};
    bool is_left = (vp.x >= 0.0f);
    if (has_j) {
      if (boots->vertex_joint_id[i] == 18u || boots->vertex_joint_id[i] == 16u) is_left = true;
      else if (boots->vertex_joint_id[i] == 19u || boots->vertex_joint_id[i] == 17u) is_left = false;
    }
    if (is_left) pts_l.push_back(vp);
    else pts_r.push_back(vp);
  }

  auto build_boot = [&](const std::vector<V3>& pts) -> SingleBoot {
    SingleBoot sb{};
    if (pts.size() < 24u) return sb;
    float ymin = 1e9f, ymax = -1e9f;
    for (const auto& q : pts) {
      ymin = std::min(ymin, q.y);
      ymax = std::max(ymax, q.y);
    }
    sb.bottom_y = ymin;
    sb.top_y = ymax;
    // Measure collar ring center and radius in the top 3.2 cm of the boot cuff
    V3 c_acc{};
    std::vector<V3> top_pts;
    for (const auto& q : pts) {
      if (q.y >= ymax - 0.032f * h_scale) {
        c_acc = c_acc + q;
        top_pts.push_back(q);
      }
    }
    if (top_pts.size() < 8u) return sb;
    sb.collar_ctr = c_acc * (1.0f / static_cast<float>(top_pts.size()));
    float r_max = 0.042f * h_scale;
    for (const auto& q : top_pts) {
      r_max = std::max(r_max, std::hypot(q.x - sb.collar_ctr.x, q.z - sb.collar_ctr.z));
    }
    sb.radius_xz = std::clamp(r_max, 0.042f * h_scale, 0.095f * h_scale);
    sb.valid = true;
    return sb;
  };

  left = build_boot(pts_l);
  right = build_boot(pts_r);
}

bool BootCollarSpec::apply_trouser_stacking(V3& p, uint8_t jid_a, float h_scale) const noexcept {
  const bool is_left = (jid_a == 14u || jid_a == 16u || jid_a == 18u)
                           ? true
                           : ((jid_a == 15u || jid_a == 17u || jid_a == 19u) ? false : (p.x >= 0.0f));
  const SingleBoot& sb = is_left ? left : right;
  if (!sb.valid) return false;

  const float dy = p.y - sb.top_y;
  if (dy > 0.068f * h_scale || dy < -0.095f * h_scale) return false;

  const float dx = p.x - sb.collar_ctr.x;
  const float dz = p.z - sb.collar_ctr.z;
  const float r = std::hypot(dx, dz);
  if (r < 1e-5f || r > sb.radius_xz + 0.085f * h_scale) return false;

  bool stacked = false;
  // 1. Prevent trouser hem from diving inside the leather boot shaft: lift softly onto the boot collar
  //    or flare outward around the boot cuff, creating real vertical compression for ankle stacking folds!
  const float cuff_clear = sb.radius_xz + 0.0045f * h_scale;
  if (dy < 0.008f * h_scale && r < cuff_clear) {
    const float inv_r = 1.0f / r;
    const float rad_push = (cuff_clear - r) * 0.72f;
    p.x += dx * inv_r * rad_push;
    p.z += dz * inv_r * rad_push;
    // Slight upward catch on the top lip of the boot collar so fabric piles above the boot!
    if (dy > -0.028f * h_scale) {
      p.y += (0.008f * h_scale - dy) * 0.35f;
    }
    stacked = true;
  }
  return stacked;
}

size_t resolve_cloth_self_collision(
    std::vector<V3>& p,
    const std::vector<V3>& p_rest,
    const std::vector<float>& inv_m,
    const std::vector<uint8_t>& active_mask,
    const std::unordered_map<uint64_t, uint32_t>& edge_lookup,
    float min_sep_m,
    float cell_h_m) {
  const size_t nv = p.size();
  if (nv < 4u || min_sep_m <= 1e-6f) return 0u;

  const float inv_h = 1.0f / std::max(0.003f, cell_h_m);
  const float min_sep2 = min_sep_m * min_sep_m;
  const float rest_excl2 = std::pow(std::max(0.011f, min_sep_m * 3.8f), 2.0f);

  // Build deterministic sorted CSR 3D spatial hash (100% hash-order independent, 3x3x3 cell coverage)
  struct CellVert {
    int64_t key = 0;
    uint32_t vi = 0u;
  };
  std::vector<CellVert> entries;
  entries.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    if (!active_mask[i] || inv_m[i] <= 0.0f) continue;
    const int ix = static_cast<int>(std::floor(p[i].x * inv_h));
    const int iy = static_cast<int>(std::floor(p[i].y * inv_h));
    const int iz = static_cast<int>(std::floor(p[i].z * inv_h));
    entries.push_back({grid_cell_key(ix, iy, iz), static_cast<uint32_t>(i)});
  }
  const size_t n_act = entries.size();
  if (n_act < 2u) return 0u;

  std::sort(entries.begin(), entries.end(), [](const CellVert& a, const CellVert& b) noexcept {
    return (a.key != b.key) ? (a.key < b.key) : (a.vi < b.vi);
  });

  std::vector<int64_t> cell_keys;
  std::vector<uint32_t> cell_offs;
  cell_keys.reserve(n_act / 2u + 1u);
  cell_offs.reserve(n_act / 2u + 2u);
  for (size_t k = 0u; k < n_act; ++k) {
    if (k == 0u || entries[k].key != entries[k - 1u].key) {
      cell_keys.push_back(entries[k].key);
      cell_offs.push_back(static_cast<uint32_t>(k));
    }
  }
  cell_offs.push_back(static_cast<uint32_t>(n_act));

  // Deterministic parallel Jacobi self-collision repulsion (read-only `p`, per-vertex write `dp[ia]` -> bit-exact!)
  std::vector<V3> dp(nv, {0.0f, 0.0f, 0.0f});
  std::vector<uint32_t> pair_hits(n_act, 0u);
  const float max_push = min_sep_m * 0.45f;

  bs::parallel_for_range(0u, n_act, [&](size_t b, size_t e) {
    for (size_t idx = b; idx < e; ++idx) {
      const uint32_t ia = entries[idx].vi;
      const V3 pa = p[ia];
      const float wa = inv_m[ia];
      const int ix = static_cast<int>(std::floor(pa.x * inv_h));
      const int iy = static_cast<int>(std::floor(pa.y * inv_h));
      const int iz = static_cast<int>(std::floor(pa.z * inv_h));
      V3 acc{};
      uint32_t local_pairs = 0u;
      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const int64_t nkey = grid_cell_key(ix + dx, iy + dy, iz + dz);
            const auto it = std::lower_bound(cell_keys.begin(), cell_keys.end(), nkey);
            if (it == cell_keys.end() || *it != nkey) continue;
            const size_t ci = static_cast<size_t>(it - cell_keys.begin());
            const uint32_t cb = cell_offs[ci];
            const uint32_t ce = std::min<uint32_t>(cell_offs[ci + 1u], cb + 20u);
            for (uint32_t c = cb; c < ce; ++c) {
              const uint32_t ib = entries[c].vi;
              if (ib == ia) continue;
              if (edge_lookup.count(edge_key(ia, ib)) > 0u) continue;
              if (len2_3(p_rest[ib] - p_rest[ia]) < rest_excl2) continue;
              const V3 d = p[ib] - pa;
              const float d2 = len2_3(d);
              if (d2 < min_sep2 && d2 > 1e-10f) {
                const float dist = std::sqrt(d2);
                const float wsum = wa + inv_m[ib];
                if (wsum <= 0.0f) continue;
                const float push = 0.22f * (min_sep_m - dist) * (wa / wsum);
                acc = acc - d * (push / dist);
                if (ia < ib) ++local_pairs;
              }
            }
          }
        }
      }
      const float al = len3(acc);
      if (al > max_push) acc = acc * (max_push / al);
      dp[ia] = acc;
      pair_hits[idx] = local_pairs;
    }
  }, 256u);

  bs::parallel_for_range(0u, n_act, [&](size_t b, size_t e) {
    for (size_t idx = b; idx < e; ++idx) {
      const uint32_t ia = entries[idx].vi;
      p[ia] = p[ia] + dp[ia];
    }
  }, 512u);

  size_t resolved = 0u;
  for (uint32_t h : pair_hits) resolved += static_cast<size_t>(h);
  return resolved;
}

}  // namespace bs::anatomy::cloth_xpbd_detail
