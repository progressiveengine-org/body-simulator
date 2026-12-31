// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "anatomy/surgery/soft_tissue_incision.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] soft_tissue_incision_test: %s\n", msg);
    std::exit(1);
  }
}

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline Vec3 read_pos(const bs::anatomy::ProceduralBoneMesh& m, uint32_t i) noexcept {
  const size_t o = static_cast<size_t>(i) * 3u;
  return {m.positions[o], m.positions[o + 1u], m.positions[o + 2u]};
}
inline Vec3 read_nrm(const bs::anatomy::ProceduralBoneMesh& m, uint32_t i) noexcept {
  const size_t o = static_cast<size_t>(i) * 3u;
  return {m.normals[o], m.normals[o + 1u], m.normals[o + 2u]};
}

/// Builds a closed, watertight, outward-wound capsule / limb skin mesh (meters, Y-up).
bs::anatomy::ProceduralBoneMesh make_closed_limb_capsule(
    Vec3 center,
    float radius_m,
    float cyl_half_len_m,
    uint32_t slices = 48u,
    uint32_t stacks = 44u) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:TestLimbSkin";
  m.name = "Skin_TestLimbCapsule";
  m.material = bs::anatomy::BoneMaterialKind::HumanSkin;
  m.hounsfield_units = 42.0f;

  // Pole + latitude rings (smooth hemispherical end caps + cylindrical shaft)
  auto add_vert = [&](Vec3 p, Vec3 n, float u, float v) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(m.positions.size() / 3u);
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
    m.vertex_ao.push_back(236u);
    m.vertex_material.push_back(static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HumanSkin));
    m.vertex_joint_id.push_back(7u);
    m.vertex_joint_id_b.push_back(8u);
    m.vertex_joint_w_a.push_back(0.75f);
    m.vertex_uv.insert(m.vertex_uv.end(), {u, v});
    const auto enc = bs::anatomy::encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    m.vertex_fiber_oct.insert(m.vertex_fiber_oct.end(), {enc[0], enc[1]});
    return id;
  };

  // Bottom pole (-Y)
  const uint32_t bot_pole = add_vert(
      {center.x, center.y - cyl_half_len_m - radius_m, center.z}, {0.0f, -1.0f, 0.0f}, 0.5f, 0.0f);

  std::vector<uint32_t> ring_starts;
  const uint32_t cap_rings = 6u;
  const uint32_t total_rings = cap_rings * 2u + stacks + 1u;
  ring_starts.reserve(total_rings);

  for (uint32_t r = 0u; r < total_rings; ++r) {
    float y_off = 0.0f;
    float rad = radius_m;
    float ny = 0.0f;
    float nrad = 1.0f;
    if (r < cap_rings) {
      const float phi = -0.5f * kPi + (static_cast<float>(r + 1u) / static_cast<float>(cap_rings + 1u)) * (0.5f * kPi);
      y_off = -cyl_half_len_m + radius_m * std::sin(phi);
      rad = radius_m * std::cos(phi);
      ny = std::sin(phi);
      nrad = std::cos(phi);
    } else if (r <= cap_rings + stacks) {
      const float t = static_cast<float>(r - cap_rings) / static_cast<float>(stacks);
      y_off = -cyl_half_len_m + (2.0f * cyl_half_len_m) * t;
      rad = radius_m;
      ny = 0.0f;
      nrad = 1.0f;
    } else {
      const uint32_t kr = r - (cap_rings + stacks);
      const float phi = (static_cast<float>(kr) / static_cast<float>(cap_rings + 1u)) * (0.5f * kPi);
      y_off = cyl_half_len_m + radius_m * std::sin(phi);
      rad = radius_m * std::cos(phi);
      ny = std::sin(phi);
      nrad = std::cos(phi);
    }

    const uint32_t start = static_cast<uint32_t>(m.positions.size() / 3u);
    ring_starts.push_back(start);
    const float v_uv = static_cast<float>(r + 1u) / static_cast<float>(total_rings + 1u);
    for (uint32_t s = 0u; s < slices; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(slices);
      const float ca = std::cos(ang);
      const float sa = std::sin(ang);
      const Vec3 p{center.x + rad * sa, center.y + y_off, center.z + rad * ca};
      const Vec3 n{nrad * sa, ny, nrad * ca};
      add_vert(p, n, static_cast<float>(s) / static_cast<float>(slices), v_uv);
    }
  }

  // Top pole (+Y)
  const uint32_t top_pole = add_vert(
      {center.x, center.y + cyl_half_len_m + radius_m, center.z}, {0.0f, 1.0f, 0.0f}, 0.5f, 1.0f);

  // Bottom cap fan (outward normal -Y)
  for (uint32_t s = 0u; s < slices; ++s) {
    const uint32_t s1 = (s + 1u) % slices;
    m.indices.insert(m.indices.end(), {bot_pole, ring_starts[0] + s1, ring_starts[0] + s});
  }
  // Lateral strips (outward normal radially away from axis: (sin a, 0, cos a))
  for (uint32_t r = 0u; r + 1u < total_rings; ++r) {
    const uint32_t r0 = ring_starts[r];
    const uint32_t r1 = ring_starts[r + 1u];
    for (uint32_t s = 0u; s < slices; ++s) {
      const uint32_t s1 = (s + 1u) % slices;
      // Check outward winding: at ang=0 (+Z), s->s1 is +X, r0->r1 is +Y, cross(+X, +Y) = +Z!
      m.indices.insert(m.indices.end(), {r0 + s, r0 + s1, r1 + s1});
      m.indices.insert(m.indices.end(), {r0 + s, r1 + s1, r1 + s});
    }
  }
  // Top cap fan (outward normal +Y)
  const uint32_t last_ring = ring_starts.back();
  for (uint32_t s = 0u; s < slices; ++s) {
    const uint32_t s1 = (s + 1u) % slices;
    m.indices.insert(m.indices.end(), {last_ring + s, last_ring + s1, top_pole});
  }

  return m;
}

/// Validates finite coordinates, unit normals, valid triangle indices, and attribute alignment.
void validate_mesh_basic(const bs::anatomy::ProceduralBoneMesh& m, const char* label) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  require(m.positions.size() == nv * 3u && nv > 0u, label);
  require(m.normals.size() == nv * 3u, label);
  require(m.indices.size() == nt * 3u && nt > 0u, label);
  if (!m.vertex_ao.empty()) require(m.vertex_ao.size() == nv, label);
  if (!m.vertex_material.empty()) require(m.vertex_material.size() == nv, label);
  if (!m.vertex_uv.empty()) require(m.vertex_uv.size() == nv * 2u, label);
  if (!m.vertex_fiber_oct.empty()) require(m.vertex_fiber_oct.size() == nv * 2u, label);
  if (!m.vertex_joint_id.empty()) require(m.vertex_joint_id.size() == nv, label);

  for (size_t i = 0u; i < nv; ++i) {
    const Vec3 p = read_pos(m, static_cast<uint32_t>(i));
    const Vec3 n = read_nrm(m, static_cast<uint32_t>(i));
    require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), "vertex position finite");
    require(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z), "vertex normal finite");
    const float nl = len3(n);
    require(nl > 0.98f && nl < 1.02f, "vertex normal unit length");
  }
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = m.indices[t * 3u + 0u];
    const uint32_t i1 = m.indices[t * 3u + 1u];
    const uint32_t i2 = m.indices[t * 3u + 2u];
    require(i0 < nv && i1 < nv && i2 < nv, "triangle index in bounds");
    require(i0 != i1 && i1 != i2 && i2 != i0, "triangle non-degenerate indices");
  }
}

/// Checks watertight 2-manifold edge pairing on the union of `split_skin_mesh` and `wound_interior_mesh`.
void verify_combined_watertight_manifold(
    const bs::anatomy::ProceduralBoneMesh& skin,
    const bs::anatomy::ProceduralBoneMesh& interior) {
  struct QKey {
    int64_t x, y, z;
    bool operator==(const QKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct QKeyHash {
    size_t operator()(const QKey& k) const noexcept {
      return static_cast<size_t>((k.x * 73856093LL) ^ (k.y * 19349663LL) ^ (k.z * 83492791LL));
    }
  };

  std::unordered_map<QKey, uint32_t, QKeyHash> weld_map;
  uint32_t next_id = 0u;
  auto weld_vert = [&](const Vec3& p) -> uint32_t {
    // 10 micrometer welding grid cleanly matches bitwise-stitched rim vertices
    const QKey k{
        static_cast<int64_t>(std::llround(static_cast<double>(p.x) * 100000.0)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.y) * 100000.0)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.z) * 100000.0)),
    };
    const auto it = weld_map.find(k);
    if (it != weld_map.end()) return it->second;
    const uint32_t id = next_id++;
    weld_map.emplace(k, id);
    return id;
  };

  std::unordered_map<uint64_t, int32_t> directed_edges;
  auto accum_mesh = [&](const bs::anatomy::ProceduralBoneMesh& m) {
    const size_t nv = m.positions.size() / 3u;
    std::vector<uint32_t> wids(nv);
    for (size_t i = 0u; i < nv; ++i) {
      wids[i] = weld_vert(read_pos(m, static_cast<uint32_t>(i)));
    }
    const size_t nt = m.indices.size() / 3u;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t v[3] = {
          wids[m.indices[t * 3u + 0u]],
          wids[m.indices[t * 3u + 1u]],
          wids[m.indices[t * 3u + 2u]],
      };
      if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;
      for (int e = 0; e < 3; ++e) {
        const uint64_t key = (static_cast<uint64_t>(v[e]) << 32u) | static_cast<uint64_t>(v[(e + 1) % 3]);
        directed_edges[key] += 1;
      }
    }
  };
  accum_mesh(skin);
  accum_mesh(interior);

  size_t open_half_edges = 0u;
  size_t non_manifold_edges = 0u;
  for (const auto& kv : directed_edges) {
    if (kv.second != 1) non_manifold_edges += 1u;
    const uint32_t a = static_cast<uint32_t>(kv.first >> 32u);
    const uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
    const uint64_t twin = (static_cast<uint64_t>(b) << 32u) | static_cast<uint64_t>(a);
    const auto tit = directed_edges.find(twin);
    if (tit == directed_edges.end() || tit->second != 1) {
      open_half_edges += 1u;
    }
  }
  std::printf("[watertight] welded_verts=%u directed_edges=%zu open_half_edges=%zu non_manifold=%zu\n",
              next_id, directed_edges.size(), open_half_edges, non_manifold_edges);
  require(open_half_edges == 0u, "combined split skin + wound interior must be watertight (0 open edges)");
  require(non_manifold_edges == 0u, "combined mesh must have 0 non-manifold edges");
}

/// Computes max 3D distance between matched Left and Right epidermal rim vertices (mm).
float measure_max_rim_separation_mm(const bs::anatomy::SoftTissueIncisionResult& r) {
  require(r.left_rim_vertices.size() == r.right_rim_vertices.size(), "rim chains equal size");
  float mx = 0.0f;
  for (size_t i = 0u; i < r.left_rim_vertices.size(); ++i) {
    const Vec3 pl{r.left_rim_vertices[i].position[0], r.left_rim_vertices[i].position[1],
                  r.left_rim_vertices[i].position[2]};
    const Vec3 pr{r.right_rim_vertices[i].position[0], r.right_rim_vertices[i].position[1],
                  r.right_rim_vertices[i].position[2]};
    mx = std::max(mx, len3(pl - pr) * 1000.0f);
  }
  return mx;
}

/// Builds a smooth polyline lying along a cylinder of radius `r` centered at `c` for a given angle `alpha_rad`
/// relative to the local Langer direction on the front (+Z) face.
std::vector<std::array<float, 3>> make_cylinder_cut_polyline(
    Vec3 center,
    float radius_m,
    float half_arc_len_m,
    const std::array<float, 3>& dir_tangent,
    int n_ctrl = 9) {
  // dir_tangent lies in XY plane at the front face (+Z) of the cylinder
  const float len_xy = std::sqrt(dir_tangent[0] * dir_tangent[0] + dir_tangent[1] * dir_tangent[1]);
  const float dx = (len_xy > 1e-6f) ? (dir_tangent[0] / len_xy) : 0.0f;
  const float dy = (len_xy > 1e-6f) ? (dir_tangent[1] / len_xy) : 1.0f;

  std::vector<std::array<float, 3>> poly;
  poly.reserve(static_cast<size_t>(n_ctrl));
  for (int i = 0; i < n_ctrl; ++i) {
    const float u = -1.0f + 2.0f * (static_cast<float>(i) / static_cast<float>(n_ctrl - 1));
    const float s = u * half_arc_len_m;
    const float theta = (s * dx) / radius_m;
    const float px = center.x + radius_m * std::sin(theta);
    const float pz = center.z + radius_m * std::cos(theta);
    const float py = center.y + s * dy;
    poly.push_back({px, py, pz});
  }
  return poly;
}

// ----------------------------------------------------------------------------
// Test 1: Langer-Line Anisotropy, Endpoint Tapering & Age Elastin Degradation
// ----------------------------------------------------------------------------
void test_langer_line_anisotropy() {
  std::printf("\n--- Test 1: Langer-Line Anisotropy & Age Elastin Degradation ---\n");
  const Vec3 forearm_ctr{0.23f, 0.96f, 0.0f};
  const float forearm_r = 0.044f;
  const auto limb_mesh = make_closed_limb_capsule(forearm_ctr, forearm_r, 0.12f, 56u, 52u);

  const std::array<float, 3> front_pt{forearm_ctr.x, forearm_ctr.y, forearm_ctr.z + forearm_r};
  const std::array<float, 3> front_n{0.0f, 0.0f, 1.0f};

  // Verify regional pre-tension hierarchy and age degradation 18 -> 95y
  const auto lt_young = bs::anatomy::evaluate_langer_tension(front_pt, front_n, bs::anatomy::AnatomicalCutRegion::Forearm, 22.0f);
  const auto lt_aged = bs::anatomy::evaluate_langer_tension(front_pt, front_n, bs::anatomy::AnatomicalCutRegion::Forearm, 88.0f);
  const auto lt_chest = bs::anatomy::evaluate_langer_tension({0.05f, 1.28f, 0.12f}, front_n, bs::anatomy::AnatomicalCutRegion::Chest, 25.0f);
  const auto lt_face = bs::anatomy::evaluate_langer_tension({0.04f, 1.62f, 0.09f}, front_n, bs::anatomy::AnatomicalCutRegion::Face, 25.0f);
  const auto lt_auto = bs::anatomy::evaluate_langer_tension(front_pt, front_n, bs::anatomy::AnatomicalCutRegion::GenericAuto, 25.0f);

  std::printf("[langer] forearm 22y=%.2f N/m, 88y=%.2f N/m, chest=%.2f N/m, face=%.2f N/m, auto=%s\n",
              lt_young.resting_tension_n_m, lt_aged.resting_tension_n_m,
              lt_chest.resting_tension_n_m, lt_face.resting_tension_n_m,
              bs::anatomy::anatomical_cut_region_name(lt_auto.resolved_region));
  require(lt_young.resting_tension_n_m > lt_aged.resting_tension_n_m * 1.45f,
          "resting dermal tension must decline substantially with age 22->88y");
  require(lt_chest.resting_tension_n_m > lt_face.resting_tension_n_m * 2.0f,
          "anterior chest pre-tension must exceed facial pre-tension");
  require(lt_auto.resolved_region == bs::anatomy::AnatomicalCutRegion::Forearm,
          "GenericAuto must infer Forearm at forearm coordinates");

  // Orthogonal direction in tangent plane (perpendicular to local Langer tangent)
  const Vec3 lt_v{lt_young.langer_tangent[0], lt_young.langer_tangent[1], lt_young.langer_tangent[2]};
  const Vec3 perp_v = cross3({0.0f, 0.0f, 1.0f}, lt_v);
  const std::array<float, 3> dir_par{lt_v.x, lt_v.y, lt_v.z};
  const std::array<float, 3> dir_perp{perp_v.x, perp_v.y, perp_v.z};

  bs::anatomy::SoftTissueIncisionSpec spec_par{};
  spec_par.polyline_world = make_cylinder_cut_polyline(forearm_ctr, forearm_r, 0.030f, dir_par);
  spec_par.region = bs::anatomy::AnatomicalCutRegion::Forearm;
  spec_par.max_depth_mm = 8.0f;
  spec_par.age_years = 28.0f;
  spec_par.station_count = 48u;

  bs::anatomy::SoftTissueIncisionSpec spec_perp = spec_par;
  spec_perp.polyline_world = make_cylinder_cut_polyline(forearm_ctr, forearm_r, 0.030f, dir_perp);

  const auto res_par = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_par);
  const auto res_perp = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_perp);

  require(res_par.valid && res_perp.valid, "both Langer test incisions must succeed");
  const float sep_par_mm = measure_max_rim_separation_mm(res_par);
  const float sep_perp_mm = measure_max_rim_separation_mm(res_perp);
  const float ratio_model = res_perp.max_gape_width_mm / std::max(1e-4f, res_par.max_gape_width_mm);
  const float ratio_mesh = sep_perp_mm / std::max(1e-4f, sep_par_mm);

  std::printf("[langer] parallel: angle=%.1f deg, model_gape=%.2f mm, mesh_sep=%.2f mm\n",
              res_par.mean_langer_angle_deg, res_par.max_gape_width_mm, sep_par_mm);
  std::printf("[langer] perp:     angle=%.1f deg, model_gape=%.2f mm, mesh_sep=%.2f mm\n",
              res_perp.mean_langer_angle_deg, res_perp.max_gape_width_mm, sep_perp_mm);
  std::printf("[langer] anisotropy ratio: model=%.2fx, mesh_3d=%.2fx\n", ratio_model, ratio_mesh);

  require(res_par.mean_langer_angle_deg < 10.0f, "parallel cut mean Langer angle < 10 deg");
  require(res_perp.mean_langer_angle_deg > 78.0f, "perpendicular cut mean Langer angle > 78 deg");
  require(ratio_model >= 2.2f, "perpendicular cut model gape must be >= 2.2x wider than parallel");
  require(ratio_mesh >= 2.0f, "perpendicular cut 3D rim separation must be >= 2.0x wider than parallel");

  // Verify smooth tapering to strictly 0 at both cut endpoints
  require(res_par.stations.front().total_gape_mm < 1e-4f && res_par.stations.back().total_gape_mm < 1e-4f,
          "parallel cut must taper to 0 at endpoints");
  require(res_perp.stations.front().total_gape_mm < 1e-4f && res_perp.stations.back().total_gape_mm < 1e-4f,
          "perpendicular cut must taper to 0 at endpoints");
  require(res_perp.left_rim_vertices.front().skin_vertex_index == res_perp.right_rim_vertices.front().skin_vertex_index,
          "start acute tip must be welded single vertex");
  require(res_perp.left_rim_vertices.back().skin_vertex_index == res_perp.right_rim_vertices.back().skin_vertex_index,
          "end acute tip must be welded single vertex");

  // Verify older adult (85y) has reduced elastic gaping vs young adult (22y)
  bs::anatomy::SoftTissueIncisionSpec spec_old = spec_perp;
  spec_old.age_years = 85.0f;
  const auto res_old = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_old);
  require(res_old.valid && res_old.max_gape_width_mm < res_perp.max_gape_width_mm * 0.72f,
          "aged 85y skin must exhibit reduced elastic retraction vs 28y adult");
}

// ----------------------------------------------------------------------------
// Test 2: Stratigraphy & Depth-Coupled Micro-Vascularity
// ----------------------------------------------------------------------------
void test_stratigraphy_and_vascularity() {
  std::printf("\n--- Test 2: Stratigraphy & Depth-Coupled Vascularity ---\n");
  const Vec3 forearm_ctr{0.23f, 0.96f, 0.0f};
  const float forearm_r = 0.044f;
  const auto limb_mesh = make_closed_limb_capsule(forearm_ctr, forearm_r, 0.12f, 52u, 48u);

  // Verify age & adiposity modulation on TissueStratigraphy
  const auto st_lean = bs::anatomy::evaluate_tissue_stratigraphy(bs::anatomy::AnatomicalCutRegion::Forearm, 25.0f, 0.6f);
  const auto st_obese = bs::anatomy::evaluate_tissue_stratigraphy(bs::anatomy::AnatomicalCutRegion::Forearm, 25.0f, 1.8f);
  const auto st_elder = bs::anatomy::evaluate_tissue_stratigraphy(bs::anatomy::AnatomicalCutRegion::Forearm, 85.0f, 1.0f);
  require(st_obese.subcutaneous_adipose_thickness_mm > st_lean.subcutaneous_adipose_thickness_mm * 2.5f,
          "adiposity factor must scale subcutaneous adipose layer");
  require(st_elder.reticular_dermis_thickness_mm < st_lean.reticular_dermis_thickness_mm * 0.80f,
          "aging must thin reticular dermis");

  const auto cut_poly = make_cylinder_cut_polyline(forearm_ctr, forearm_r, 0.032f, {1.0f, 0.0f, 0.0f});

  // 2A. 0.10 mm superficial epidermal scratch -> 0 bleeding sites, no adipose/muscle
  bs::anatomy::SoftTissueIncisionSpec spec_scratch{};
  spec_scratch.polyline_world = cut_poly;
  spec_scratch.region = bs::anatomy::AnatomicalCutRegion::Forearm;
  spec_scratch.max_depth_mm = 0.10f;
  const auto r_scratch = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_scratch);
  require(r_scratch.valid, "epidermal scratch must succeed");
  require(r_scratch.vessel_sites.empty(), "0.10 mm epidermal scratch must have 0 bleeding vessels");
  require(r_scratch.has_stratum(bs::anatomy::TissueStratumKind::Epidermis), "scratch exposes epidermis");
  require(!r_scratch.has_stratum(bs::anatomy::TissueStratumKind::SubcutaneousAdipose), "scratch must not expose adipose");
  require(!r_scratch.has_stratum(bs::anatomy::TissueStratumKind::SkeletalMuscle), "scratch must not expose muscle");
  float max_scratch_wet = 0.0f;
  for (float w : r_scratch.wetness_seed) max_scratch_wet = std::max(max_scratch_wet, w);
  require(max_scratch_wet == 0.0f, "avascular epidermal scratch must have zero blood wetness_seed");
  std::printf("[depth 0.10mm] vessels=%zu gape=%.3f mm\n", r_scratch.vessel_sites.size(), r_scratch.max_gape_width_mm);

  // 2B. 1.50 mm dermal cut -> capillaries > 0, dermis exposed, no muscle
  bs::anatomy::SoftTissueIncisionSpec spec_derm = spec_scratch;
  spec_derm.max_depth_mm = 1.50f;
  const auto r_derm = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_derm);
  require(r_derm.valid, "dermal cut must succeed");
  require(r_derm.capillary_count > 0u, "1.5 mm dermal cut must spawn capillaries");
  require(r_derm.venule_count == 0u && r_derm.arteriole_count == 0u, "1.5 mm dermal cut must not spawn venules/arterioles");
  require(r_derm.has_stratum(bs::anatomy::TissueStratumKind::PapillaryDermis) &&
              r_derm.has_stratum(bs::anatomy::TissueStratumKind::ReticularDermis),
          "1.5 mm cut must expose papillary and reticular dermis");
  require(!r_derm.has_stratum(bs::anatomy::TissueStratumKind::SkeletalMuscle), "1.5 mm cut must not expose muscle");
  float max_derm_ery = 0.0f;
  float max_derm_wet = 0.0f;
  for (float e : r_derm.periwound_erythema) max_derm_ery = std::max(max_derm_ery, e);
  for (float w : r_derm.wetness_seed) max_derm_wet = std::max(max_derm_wet, w);
  require(max_derm_ery > 0.25f && max_derm_wet > 0.35f, "dermal cut must generate periwound erythema and wetness seed");
  std::printf("[depth 1.50mm] cap=%u ven=%u art=%u gape=%.2f mm ery_max=%.2f wet_max=%.2f\n",
              r_derm.capillary_count, r_derm.venule_count, r_derm.arteriole_count,
              r_derm.max_gape_width_mm, max_derm_ery, max_derm_wet);

  // 2C. 14.0 mm deep surgical incision -> all major strata exposed + capillaries, venules & arterioles!
  bs::anatomy::SoftTissueIncisionSpec spec_deep = spec_scratch;
  spec_deep.max_depth_mm = 14.0f;
  const auto r_deep = bs::anatomy::apply_soft_tissue_incision(limb_mesh, spec_deep);
  require(r_deep.valid, "deep 14 mm surgical incision must succeed");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::Epidermis), "deep exposes Epidermis");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::PapillaryDermis), "deep exposes PapillaryDermis");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::ReticularDermis), "deep exposes ReticularDermis");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::SubcutaneousAdipose), "deep exposes SubcutaneousAdipose");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::SuperficialFascia), "deep exposes SuperficialFascia");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::DeepFascia), "deep exposes DeepFascia");
  require(r_deep.has_stratum(bs::anatomy::TissueStratumKind::SkeletalMuscle), "deep exposes SkeletalMuscle");
  require(r_deep.capillary_count > 0u && r_deep.venule_count > 0u && r_deep.arteriole_count > 0u,
          "14 mm deep incision must spawn capillaries, venules, and arterioles");

  for (const auto& site : r_deep.vessel_sites) {
    require(std::isfinite(site.position[0]) && std::isfinite(site.position[1]) && std::isfinite(site.position[2]),
            "vessel site position finite");
    const float nl = len3({site.normal[0], site.normal[1], site.normal[2]});
    require(nl > 0.98f && nl < 1.02f, "vessel site exit normal unit length");
    require(site.lumen_diameter_mm > 0.0f && site.depth_mm > 0.0f, "vessel lumen and depth positive");
  }
  std::printf("[depth 14.0mm] cap=%u ven=%u art=%u gape=%.2f mm area=%.1f mm2 vol=%.1f mm3\n",
              r_deep.capillary_count, r_deep.venule_count, r_deep.arteriole_count,
              r_deep.max_gape_width_mm, r_deep.wound_surface_area_mm2, r_deep.wound_volume_mm3);
}

// ----------------------------------------------------------------------------
// Test 3: Topological Integrity, Lumen Normals & Combined Watertightness
// ----------------------------------------------------------------------------
void test_topology_and_watertightness() {
  std::printf("\n--- Test 3: Topological Integrity & Watertightness ---\n");
  const Vec3 torso_ctr{0.0f, 1.02f, 0.0f};
  const float torso_r = 0.135f;
  const auto torso_mesh = make_closed_limb_capsule(torso_ctr, torso_r, 0.18f, 64u, 52u);

  // Vertical midline laparotomy on Abdomen (perpendicular to transverse abdominal Langer lines!)
  bs::anatomy::SoftTissueIncisionSpec spec{};
  spec.polyline_world = make_cylinder_cut_polyline(torso_ctr, torso_r, 0.045f, {0.0f, 1.0f, 0.0f});
  spec.region = bs::anatomy::AnatomicalCutRegion::Abdomen;
  spec.max_depth_mm = 15.0f;
  spec.station_count = 56u;

  const auto res = bs::anatomy::apply_soft_tissue_incision(torso_mesh, spec);
  require(res.valid, "abdominal midline incision must succeed");
  validate_mesh_basic(res.split_skin_mesh, "split_skin_mesh");
  validate_mesh_basic(res.wound_interior_mesh, "wound_interior_mesh");

  const size_t nv_skin = res.split_skin_mesh.positions.size() / 3u;
  const size_t nv_int = res.wound_interior_mesh.positions.size() / 3u;
  require(res.interior_vertex_tags.size() == nv_int, "interior_vertex_tags 1:1 with wound_interior_mesh");
  require(res.periwound_erythema.size() == nv_skin, "periwound_erythema 1:1 with split_skin_mesh");
  require(res.wetness_seed.size() == nv_skin, "wetness_seed 1:1 with split_skin_mesh");
  require(res.split_triangle_count > 6u, "cut must split multiple skin triangles");
  require(res.wound_surface_area_mm2 > 200.0f, "wound surface area strictly positive and realistic");
  require(res.wound_volume_mm3 > 500.0f, "wound cavity volume strictly positive and realistic");

  // Verify exact 0.000 mm epidermal seam stitch and non-zero lateral lip retraction
  float max_stitch_err_mm = 0.0f;
  float max_retract_mm = 0.0f;
  for (const auto& rv : res.left_rim_vertices) {
    const Vec3 ps = read_pos(res.split_skin_mesh, rv.skin_vertex_index);
    const Vec3 pi = read_pos(res.wound_interior_mesh, rv.interior_vertex_index);
    max_stitch_err_mm = std::max(max_stitch_err_mm, len3(ps - pi) * 1000.0f);
    max_retract_mm = std::max(max_retract_mm, rv.retraction_mm);
  }
  for (const auto& rv : res.right_rim_vertices) {
    const Vec3 ps = read_pos(res.split_skin_mesh, rv.skin_vertex_index);
    const Vec3 pi = read_pos(res.wound_interior_mesh, rv.interior_vertex_index);
    max_stitch_err_mm = std::max(max_stitch_err_mm, len3(ps - pi) * 1000.0f);
    max_retract_mm = std::max(max_retract_mm, rv.retraction_mm);
  }
  std::printf("[topology] split_tris=%u max_stitch_err=%.5f mm max_retraction=%.2f mm area=%.1f mm2 vol=%.1f mm3\n",
              res.split_triangle_count, max_stitch_err_mm, max_retract_mm,
              res.wound_surface_area_mm2, res.wound_volume_mm3);
  require(max_stitch_err_mm < 1e-4f, "epidermal rim stitch error must be < 0.0001 mm");
  require(max_retract_mm > 2.0f, "incision lips must retract visibly (> 2 mm)");

  // Verify wound bed floor normals face outward toward the opening (+Z on anterior abdomen)
  double floor_dot_sum = 0.0;
  size_t floor_cnt = 0u;
  for (size_t vi = 0u; vi < nv_int; ++vi) {
    const auto& tag = res.interior_vertex_tags[vi];
    if (tag.wall_side == 0 && tag.depth_fraction_01 > 0.5f) {
      const Vec3 n = read_nrm(res.wound_interior_mesh, static_cast<uint32_t>(vi));
      floor_dot_sum += static_cast<double>(n.z);
      ++floor_cnt;
    }
  }
  require(floor_cnt > 0u, "wound floor vertices must exist");
  const double mean_floor_nz = floor_dot_sum / static_cast<double>(floor_cnt);
  std::printf("[topology] wound floor mean normal.z = %.3f (count=%zu)\n", mean_floor_nz, floor_cnt);
  require(mean_floor_nz > 0.65, "wound floor normals must face out toward viewer/lumen (+Z)");

  // Full watertight 2-manifold edge pairing audit on (split_skin_mesh U wound_interior_mesh)
  verify_combined_watertight_manifold(res.split_skin_mesh, res.wound_interior_mesh);
}

// ----------------------------------------------------------------------------
// Test 4: Pose Stretch Strain & Surgical Suture Closure
// ----------------------------------------------------------------------------
void test_pose_stretch_and_closure() {
  std::printf("\n--- Test 4: Pose Stretch Strain & Surgical Closure ---\n");
  const Vec3 thigh_ctr{0.10f, 0.68f, 0.0f};
  const float thigh_r = 0.075f;
  const auto thigh_mesh = make_closed_limb_capsule(thigh_ctr, thigh_r, 0.16f, 52u, 48u);

  bs::anatomy::SoftTissueIncisionSpec base_spec{};
  base_spec.polyline_world = make_cylinder_cut_polyline(thigh_ctr, thigh_r, 0.035f, {1.0f, 0.0f, 0.0f});
  base_spec.region = bs::anatomy::AnatomicalCutRegion::AnteriorThigh;
  base_spec.max_depth_mm = 10.0f;

  bs::anatomy::SoftTissueIncisionSpec stretch_spec = base_spec;
  stretch_spec.pose_stretch_strain = 0.30f;

  bs::anatomy::SoftTissueIncisionSpec closed_spec = base_spec;
  closed_spec.closure_factor = 0.95f;

  const auto r_base = bs::anatomy::apply_soft_tissue_incision(thigh_mesh, base_spec);
  const auto r_stretch = bs::anatomy::apply_soft_tissue_incision(thigh_mesh, stretch_spec);
  const auto r_closed = bs::anatomy::apply_soft_tissue_incision(thigh_mesh, closed_spec);

  require(r_base.valid && r_stretch.valid && r_closed.valid, "pose/closure incisions must succeed");
  validate_mesh_basic(r_stretch.wound_interior_mesh, "stretched_interior");
  validate_mesh_basic(r_closed.wound_interior_mesh, "closed_interior");

  const float sep_base = measure_max_rim_separation_mm(r_base);
  const float sep_stretch = measure_max_rim_separation_mm(r_stretch);
  const float sep_closed = measure_max_rim_separation_mm(r_closed);

  std::printf("[pose/closure] base=%.2f mm (mesh %.2f mm) | stretch=+30%% -> %.2f mm (mesh %.2f mm) | closed=0.95 -> %.2f mm (mesh %.2f mm)\n",
              r_base.max_gape_width_mm, sep_base,
              r_stretch.max_gape_width_mm, sep_stretch,
              r_closed.max_gape_width_mm, sep_closed);

  require(r_stretch.max_gape_width_mm > r_base.max_gape_width_mm * 1.50f,
          "positive pose_stretch_strain must substantially widen gape");
  require(sep_stretch > sep_base * 1.40f, "3D rim separation must widen under pose stretch");
  require(r_closed.max_gape_width_mm < r_base.max_gape_width_mm * 0.08f,
          "closure_factor=0.95 must reduce gape by >92%");
  require(sep_closed < 1.2f, "closed incision 3D rim gap must be nearly closed (< 1.2 mm)");
  require(r_closed.wound_volume_mm3 < r_base.wound_volume_mm3 * 0.15f,
          "closed incision cavity volume must collapse sharply");
}

// ----------------------------------------------------------------------------
// Test 5: Bevel Angle Flap Undermining & Blunt Laceration Edge Irregularity
// ----------------------------------------------------------------------------
void test_bevel_and_laceration_irregularity() {
  std::printf("\n--- Test 5: Bevel Angle Undermining & Laceration Irregularity ---\n");
  const Vec3 forearm_ctr{0.23f, 0.96f, 0.0f};
  const float forearm_r = 0.044f;
  const auto limb_mesh = make_closed_limb_capsule(forearm_ctr, forearm_r, 0.12f, 56u, 52u);

  bs::anatomy::SoftTissueIncisionSpec scalpel_spec{};
  scalpel_spec.polyline_world = make_cylinder_cut_polyline(forearm_ctr, forearm_r, 0.032f, {1.0f, 0.0f, 0.0f});
  scalpel_spec.region = bs::anatomy::AnatomicalCutRegion::Forearm;
  scalpel_spec.max_depth_mm = 10.0f;
  scalpel_spec.bevel_angle_deg = 0.0f;
  scalpel_spec.edge_irregularity = 0.0f;

  bs::anatomy::SoftTissueIncisionSpec bevel_pos = scalpel_spec;
  bevel_pos.bevel_angle_deg = 35.0f;

  bs::anatomy::SoftTissueIncisionSpec bevel_neg = scalpel_spec;
  bevel_neg.bevel_angle_deg = -35.0f;

  bs::anatomy::SoftTissueIncisionSpec laceration = scalpel_spec;
  laceration.edge_irregularity = 0.85f;
  laceration.seed = 9001u;

  const auto r_scalp = bs::anatomy::apply_soft_tissue_incision(limb_mesh, scalpel_spec);
  const auto r_bpos = bs::anatomy::apply_soft_tissue_incision(limb_mesh, bevel_pos);
  const auto r_bneg = bs::anatomy::apply_soft_tissue_incision(limb_mesh, bevel_neg);
  const auto r_lac = bs::anatomy::apply_soft_tissue_incision(limb_mesh, laceration);

  require(r_scalp.valid && r_bpos.valid && r_bneg.valid && r_lac.valid, "bevel & laceration cuts must succeed");
  validate_mesh_basic(r_bpos.wound_interior_mesh, "bevel_pos_interior");
  validate_mesh_basic(r_lac.split_skin_mesh, "laceration_skin");
  verify_combined_watertight_manifold(r_bpos.split_skin_mesh, r_bpos.wound_interior_mesh);
  verify_combined_watertight_manifold(r_lac.split_skin_mesh, r_lac.wound_interior_mesh);

  // Measure actual 3D lateral shift of wound floor relative to epidermal midline (along station binormal)
  auto mean_floor_lateral_shift_mm = [](const bs::anatomy::SoftTissueIncisionResult& r) -> float {
    const auto& mid_st = r.stations[r.stations.size() / 2u];
    const Vec3 mid_p{mid_st.surface_pos[0], mid_st.surface_pos[1], mid_st.surface_pos[2]};
    const Vec3 mid_b{mid_st.binormal[0], mid_st.binormal[1], mid_st.binormal[2]};
    double sum = 0.0;
    size_t cnt = 0u;
    for (size_t vi = 0u; vi < r.interior_vertex_tags.size(); ++vi) {
      const auto& tag = r.interior_vertex_tags[vi];
      if (tag.wall_side == 0 && tag.depth_fraction_01 > 0.7f && tag.station_t > 0.3f && tag.station_t < 0.7f) {
        const Vec3 p = read_pos(r.wound_interior_mesh, static_cast<uint32_t>(vi));
        sum += static_cast<double>(dot3(p - mid_p, mid_b) * 1000.0f);
        ++cnt;
      }
    }
    return (cnt > 0u) ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
  };

  const float shift_0 = mean_floor_lateral_shift_mm(r_scalp);
  const float shift_pos = mean_floor_lateral_shift_mm(r_bpos);
  const float shift_neg = mean_floor_lateral_shift_mm(r_bneg);

  std::printf("[bevel] 0deg: uL=%.2f uR=%.2f floor_shift=%.2f mm\n",
              r_scalp.max_undermine_left_mm, r_scalp.max_undermine_right_mm, shift_0);
  std::printf("[bevel] +35deg: uL=%.2f uR=%.2f floor_shift=%.2f mm\n",
              r_bpos.max_undermine_left_mm, r_bpos.max_undermine_right_mm, shift_pos);
  std::printf("[bevel] -35deg: uL=%.2f uR=%.2f floor_shift=%.2f mm\n",
              r_bneg.max_undermine_left_mm, r_bneg.max_undermine_right_mm, shift_neg);
  std::printf("[laceration] scalpel_rms=%.4f mm vs laceration_rms=%.4f mm\n",
              r_scalp.rim_roughness_rms_mm, r_lac.rim_roughness_rms_mm);

  require(r_bpos.max_undermine_left_mm > 5.0f && r_bpos.max_undermine_right_mm == 0.0f,
          "+35 deg bevel must create >5 mm left undermining and 0 right undermining");
  require(r_bneg.max_undermine_right_mm > 5.0f && r_bneg.max_undermine_left_mm == 0.0f,
          "-35 deg bevel must create >5 mm right undermining and 0 left undermining");
  require(shift_pos > shift_0 + 4.5f, "+35 deg bevel must shift 3D wound bed toward +binormal");
  require(shift_neg < shift_0 - 4.5f, "-35 deg bevel must shift 3D wound bed toward -binormal");

  require(r_lac.rim_roughness_rms_mm > r_scalp.rim_roughness_rms_mm * 2.5f &&
              r_lac.rim_roughness_rms_mm > 0.12f,
          "blunt laceration edge_irregularity=0.85 must produce measurably rougher rim than clean scalpel");
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Soft-Tissue Incision & Langer Retraction Engine ===\n");
  test_langer_line_anisotropy();
  test_stratigraphy_and_vascularity();
  test_topology_and_watertightness();
  test_pose_stretch_and_closure();
  test_bevel_and_laceration_irregularity();
  std::printf("\n[PASS] All soft_tissue_incision_test checks passed!\n");
  return 0;
}
