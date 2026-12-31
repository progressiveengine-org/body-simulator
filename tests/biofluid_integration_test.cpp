// SPDX-License-Identifier: AGPL-3.0-only
/**
 * End-to-End Integration Test Suite for the Unified BioFluid Simulation Bridge
 * (`src/physics/biofluid_simulation_bridge.h/.cpp`).
 *
 * Verifies all 5 end-to-end multi-module pipelines using Release-active `require(...)`:
 *   0. Exact cross-module catalog <-> PBF rheology <-> optics <-> scene mesh converters.
 *   1. Soft-Tissue Incision -> Multi-Strata Vessels -> WoundHemostasisSolver -> BioFluidSolver
 *      blood wetting, downhill rivulets, floor puddle drip, contact transfer, compression,
 *      fibrin gelation viscosity/stringiness increase, and hemostasis slowdown.
 *   2. Multi-scale pinned sessile droplet beading (3 size bands, coalescence depletion zones,
 *      non-circular contact-line pinning, gravity slope hysteresis, 0.03 mm skin overlap,
 *      un-glazed dry inter-bead skin, finite unit outward normals).
 *   3. Whole-body internal cavity attachment (Bristol 1 discrete pellets vs Bristol 7 watery
 *      diarrhea slurry, standing vs supine gravity shift, zero wall poke-through, adult age clamp).
 *   4. (FULL edition only, `BS_EDITION_FULL == 1`) Sustained adult female arousal -> perineal
 *      13-subregion anatomy -> two-way wetness-coupled PerinealSoftTissueXpbdSolver (Stribeck
 *      friction mu < 0.15) -> thigh rivulet -> floor puddle drip -> finger contact viscoelastic
 *      filament draw -> lubrication transfer onto dry external object.
 *   5. (CENSORED edition, `BS_EDITION_FULL == 0`) Clean zero-warning disabled stubs and zero
 *      reproductive fluids/geometry anywhere in the pipeline.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "core/parallel_for.h"
#include "physics/biofluid_simulation_bridge.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
int g_checks = 0;

void require(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] biofluid_integration_test: %s\n", msg);
    std::exit(EXIT_FAILURE);
  }
}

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
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}

/// Validates finite coordinates, unit normals, and non-degenerate triangle indices on a bone mesh.
void validate_bone_mesh(const bs::anatomy::ProceduralBoneMesh& m, const char* label) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  require(nv > 0u && nt > 0u, label);
  require(m.positions.size() == nv * 3u, label);
  require(m.normals.size() == nv * 3u, label);
  require(m.indices.size() == nt * 3u, label);
  for (size_t i = 0u; i < nv; ++i) {
    const float px = m.positions[i * 3u];
    const float py = m.positions[i * 3u + 1u];
    const float pz = m.positions[i * 3u + 2u];
    const float nx = m.normals[i * 3u];
    const float ny = m.normals[i * 3u + 1u];
    const float nz = m.normals[i * 3u + 2u];
    require(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), "mesh vertex finite");
    require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "mesh normal finite");
    const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    require(nl > 0.95f && nl < 1.05f, "mesh normal unit length");
  }
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = m.indices[t * 3u];
    const uint32_t i1 = m.indices[t * 3u + 1u];
    const uint32_t i2 = m.indices[t * 3u + 2u];
    require(i0 < nv && i1 < nv && i2 < nv, "mesh triangle index in range");
    require(i0 != i1 && i1 != i2 && i2 != i0, "mesh triangle non-degenerate");
  }
}

/// Builds a closed watertight curved limb capsule mesh (meters, Y-up) for incision bleeding tests.
bs::anatomy::ProceduralBoneMesh make_limb_capsule_mesh(
    V3 center,
    float radius_m,
    float cyl_half_len_m,
    uint32_t slices = 48u,
    uint32_t stacks = 44u) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:SkinForearm";
  m.name = "Skin_LimbCapsule";
  m.material = bs::anatomy::BoneMaterialKind::HumanSkin;
  m.hounsfield_units = 42.0f;

  auto add_v = [&](V3 p, V3 n, float u, float v) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(m.positions.size() / 3u);
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
    m.vertex_ao.push_back(235u);
    m.vertex_material.push_back(static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HumanSkin));
    m.vertex_joint_id.push_back(7u);
    m.vertex_joint_id_b.push_back(8u);
    m.vertex_joint_w_a.push_back(0.75f);
    m.vertex_uv.insert(m.vertex_uv.end(), {u, v});
    const auto enc = bs::anatomy::encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    m.vertex_fiber_oct.insert(m.vertex_fiber_oct.end(), {enc[0], enc[1]});
    return id;
  };

  const uint32_t bot_pole = add_v(
      {center.x, center.y - cyl_half_len_m - radius_m, center.z}, {0.0f, -1.0f, 0.0f}, 0.5f, 0.0f);
  const uint32_t cap_rings = 6u;
  const uint32_t total_rings = cap_rings * 2u + stacks + 1u;
  std::vector<uint32_t> ring_starts;
  ring_starts.reserve(total_rings);

  for (uint32_t r = 0u; r < total_rings; ++r) {
    float y_off = 0.0f, rad = radius_m, ny = 0.0f, nrad = 1.0f;
    if (r < cap_rings) {
      const float phi = -0.5f * kPi + (static_cast<float>(r + 1u) / static_cast<float>(cap_rings + 1u)) * (0.5f * kPi);
      y_off = -cyl_half_len_m + radius_m * std::sin(phi);
      rad = radius_m * std::cos(phi);
      ny = std::sin(phi);
      nrad = std::cos(phi);
    } else if (r <= cap_rings + stacks) {
      const float t = static_cast<float>(r - cap_rings) / static_cast<float>(stacks);
      y_off = -cyl_half_len_m + (2.0f * cyl_half_len_m) * t;
    } else {
      const uint32_t kr = r - (cap_rings + stacks);
      const float phi = (static_cast<float>(kr) / static_cast<float>(cap_rings + 1u)) * (0.5f * kPi);
      y_off = cyl_half_len_m + radius_m * std::sin(phi);
      rad = radius_m * std::cos(phi);
      ny = std::sin(phi);
      nrad = std::cos(phi);
    }
    ring_starts.push_back(static_cast<uint32_t>(m.positions.size() / 3u));
    const float v_uv = static_cast<float>(r + 1u) / static_cast<float>(total_rings + 1u);
    for (uint32_t s = 0u; s < slices; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(slices);
      const float sa = std::sin(ang), ca = std::cos(ang);
      add_v({center.x + rad * sa, center.y + y_off, center.z + rad * ca},
            {nrad * sa, ny, nrad * ca},
            static_cast<float>(s) / static_cast<float>(slices), v_uv);
    }
  }
  const uint32_t top_pole = add_v(
      {center.x, center.y + cyl_half_len_m + radius_m, center.z}, {0.0f, 1.0f, 0.0f}, 0.5f, 1.0f);

  for (uint32_t s = 0u; s < slices; ++s) {
    const uint32_t s1 = (s + 1u) % slices;
    m.indices.insert(m.indices.end(), {bot_pole, ring_starts[0] + s1, ring_starts[0] + s});
  }
  for (uint32_t r = 0u; r + 1u < total_rings; ++r) {
    const uint32_t r0 = ring_starts[r], r1 = ring_starts[r + 1u];
    for (uint32_t s = 0u; s < slices; ++s) {
      const uint32_t s1 = (s + 1u) % slices;
      m.indices.insert(m.indices.end(), {r0 + s, r0 + s1, r1 + s1, r0 + s, r1 + s1, r1 + s});
    }
  }
  const uint32_t last_r = ring_starts.back();
  for (uint32_t s = 0u; s < slices; ++s) {
    const uint32_t s1 = (s + 1u) % slices;
    m.indices.insert(m.indices.end(), {last_r + s, last_r + s1, top_pole});
  }
  return m;
}

/// Builds a smooth inclined rectangular skin patch (tilted by `tilt_deg` from horizontal).
bs::anatomy::ProceduralBoneMesh make_inclined_skin_patch(
    const char* name,
    V3 center,
    float width_m,
    float length_m,
    float tilt_deg,
    int nx = 24,
    int ny = 24) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:SkinPatch";
  m.name = name;
  m.material = bs::anatomy::BoneMaterialKind::HumanSkin;
  m.hounsfield_units = 42.0f;

  const float rad = tilt_deg * (kPi / 180.0f);
  const float cs = std::cos(rad), sn = std::sin(rad);
  // Upward-forward tilted normal: (0, cos(tilt), sin(tilt)), downhill along (0, -sin(tilt), cos(tilt))
  const V3 nrm = norm3({0.0f, cs, sn});

  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny) - 0.5f;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx) - 0.5f;
      const float x = center.x + u * width_m;
      const float y = center.y + v * length_m * sn;
      const float z = center.z - v * length_m * cs;
      m.positions.insert(m.positions.end(), {x, y, z});
      m.normals.insert(m.normals.end(), {nrm.x, nrm.y, nrm.z});
      m.vertex_ao.push_back(240u);
      m.vertex_material.push_back(static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HumanSkin));
      m.vertex_uv.insert(m.vertex_uv.end(), {u + 0.5f, v + 0.5f});
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
      const uint32_t d = c + 1u;
      m.indices.insert(m.indices.end(), {a, b, d, a, d, c});
    }
  }
  return m;
}

/// Builds a closed ellipsoid organ mesh for synthetic whole-body cavity verification.
bs::anatomy::ProceduralBoneMesh make_ellipsoid_organ(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    V3 ctr,
    float rx,
    float ry,
    float rz,
    int n_lat = 20,
    int n_lon = 28) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:SyntheticOrgan";
  m.name = name;
  m.material = mat;
  m.hounsfield_units = 25.0f;

  m.positions.insert(m.positions.end(), {ctr.x, ctr.y + ry, ctr.z});
  m.normals.insert(m.normals.end(), {0.0f, 1.0f, 0.0f});
  for (int i = 1; i < n_lat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < n_lon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
      const float nx = st * std::cos(ph), ny = ct, nz = st * std::sin(ph);
      m.positions.insert(m.positions.end(), {ctr.x + rx * nx, ctr.y + ry * ny, ctr.z + rz * nz});
      const V3 nn = norm3({nx / rx, ny / ry, nz / rz});
      m.normals.insert(m.normals.end(), {nn.x, nn.y, nn.z});
    }
  }
  const uint32_t bot_id = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.insert(m.positions.end(), {ctr.x, ctr.y - ry, ctr.z});
  m.normals.insert(m.normals.end(), {0.0f, -1.0f, 0.0f});

  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    m.indices.insert(m.indices.end(), {0u, 1u + jn, 1u + static_cast<uint32_t>(j)});
  }
  for (int i = 0; i < n_lat - 2; ++i) {
    const uint32_t rA = 1u + static_cast<uint32_t>(i * n_lon);
    const uint32_t rB = 1u + static_cast<uint32_t>((i + 1) * n_lon);
    for (int j = 0; j < n_lon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
      m.indices.insert(m.indices.end(), {rA + static_cast<uint32_t>(j), rA + jn, rB + jn,
                                         rA + static_cast<uint32_t>(j), rB + jn, rB + static_cast<uint32_t>(j)});
    }
  }
  const uint32_t last_r = 1u + static_cast<uint32_t>((n_lat - 2) * n_lon);
  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    m.indices.insert(m.indices.end(), {bot_id, last_r + static_cast<uint32_t>(j), last_r + jn});
  }
  return m;
}

/// Builds a closed curved tubular organ mesh (stomach, intestines, vaginal canal).
bs::anatomy::ProceduralBoneMesh make_curved_tube_organ(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    const std::vector<V3>& spine,
    const std::vector<float>& radii,
    int n_segs = 22) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:SyntheticTube";
  m.name = name;
  m.material = mat;
  m.hounsfield_units = 24.0f;

  const size_t np = spine.size();
  std::vector<V3> pts;
  pts.reserve(np * static_cast<size_t>(n_segs) + 2u);
  V3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0u; i < np; ++i) {
    const V3 tang = (i == 0u) ? norm3(spine[1] - spine[0])
                              : ((i + 1u == np) ? norm3(spine[np - 1u] - spine[np - 2u])
                                                : norm3(spine[i + 1u] - spine[i - 1u]));
    V3 u = prev_u - tang * dot3(prev_u, tang);
    if (len3(u) < 0.2f) {
      const V3 ref = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
      u = cross3(ref, tang);
    }
    u = norm3(u);
    prev_u = u;
    const V3 v = norm3(cross3(tang, u));
    for (int s = 0; s < n_segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(n_segs);
      pts.push_back(spine[i] + (u * std::cos(a) + v * std::sin(a)) * radii[i]);
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.front() - norm3(spine[1] - spine[0]) * (radii.front() * 0.45f));
  const uint32_t c1 = static_cast<uint32_t>(pts.size());
  pts.push_back(spine.back() + norm3(spine[np - 1u] - spine[np - 2u]) * (radii.back() * 0.45f));

  for (const V3& p : pts) {
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {0.0f, 1.0f, 0.0f});
  }
  for (size_t i = 0u; i + 1u < np; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(n_segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(n_segs));
    for (int s = 0; s < n_segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % n_segs);
      m.indices.insert(m.indices.end(), {rA + static_cast<uint32_t>(s), rA + sn, rB + sn,
                                         rA + static_cast<uint32_t>(s), rB + sn, rB + static_cast<uint32_t>(s)});
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((np - 1u) * static_cast<size_t>(n_segs));
  for (int s = 0; s < n_segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % n_segs);
    m.indices.insert(m.indices.end(), {c0, sn, static_cast<uint32_t>(s),
                                       c1, last_r + static_cast<uint32_t>(s), last_r + sn});
  }
  return m;
}

bs::anatomy::ProceduralSkeleton make_synthetic_visceral_skeleton() {
  bs::anatomy::ProceduralSkeleton skel{};

  // Stomach (J-shaped)
  {
    std::vector<V3> sp;
    std::vector<float> rd;
    for (int i = 0; i < 28; ++i) {
      const float u = static_cast<float>(i) / 27.0f;
      const float ang = kPi * (0.04f + 0.78f * u);
      sp.push_back({0.005f + 0.075f * std::cos(ang), 0.285f - 0.110f * std::sin(ang), 0.015f + 0.020f * std::sin(kPi * u)});
      rd.push_back(0.016f + 0.021f * std::sin(kPi * std::clamp(0.08f + 0.84f * u, 0.0f, 1.0f)));
    }
    skel.parts.push_back(make_curved_tube_organ("Organ_Stomach", bs::anatomy::BoneMaterialKind::GiStomachWall, sp, rd, 24));
  }
  // Urinary bladder
  skel.parts.push_back(make_ellipsoid_organ(
      "Organ_UrinaryBladder", bs::anatomy::BoneMaterialKind::UrinaryBladderWall,
      {0.0f, -0.032f, 0.030f}, 0.045f, 0.041f, 0.043f, 20, 28));
  // Gallbladder
  skel.parts.push_back(make_ellipsoid_organ(
      "Organ_Gallbladder", bs::anatomy::BoneMaterialKind::GallbladderWall,
      {-0.055f, 0.220f, 0.040f}, 0.018f, 0.028f, 0.018f, 16, 22));
  // Colon (frame-shaped)
  {
    std::vector<V3> sp;
    std::vector<float> rd;
    for (int i = 0; i < 34; ++i) {
      const float u = static_cast<float>(i) / 33.0f;
      const float ang = kPi * (1.10f * u - 0.05f);
      sp.push_back({-0.095f * std::cos(ang), 0.040f + 0.135f * std::sin(ang), 0.015f + 0.022f * std::sin(kPi * u)});
      rd.push_back(0.024f * (1.0f + 0.06f * std::sin(u * 36.0f)));
    }
    skel.parts.push_back(make_curved_tube_organ("Organ_LargeIntestine", bs::anatomy::BoneMaterialKind::GiColonWall, sp, rd, 22));
  }
  // Small intestine
  {
    std::vector<V3> sp;
    std::vector<float> rd;
    for (int i = 0; i < 24; ++i) {
      const float u = static_cast<float>(i) / 23.0f;
      sp.push_back({0.050f * std::sin(u * 1.6f * kPi), 0.035f + 0.110f * u, 0.028f + 0.022f * std::cos(u * 1.6f * kPi)});
      rd.push_back(0.012f);
    }
    skel.parts.push_back(make_curved_tube_organ("Organ_SmallIntestine", bs::anatomy::BoneMaterialKind::GiSmallIntestine, sp, rd, 16));
  }
  // Nasal sinuses & oral cavity
  skel.parts.push_back(make_ellipsoid_organ(
      "Nasal_ParanasalSinuses", bs::anatomy::BoneMaterialKind::NasalOlfactoryEpithelium,
      {0.022f, 0.620f, 0.055f}, 0.014f, 0.016f, 0.016f, 14, 20));
  skel.parts.push_back(make_ellipsoid_organ(
      "Oral_Cavity", bs::anatomy::BoneMaterialKind::OralPalateGingiva,
      {0.0f, 0.560f, 0.048f}, 0.024f, 0.014f, 0.028f, 14, 20));

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  {
    std::vector<V3> sp;
    std::vector<float> rd;
    for (int i = 0; i < 18; ++i) {
      const float u = static_cast<float>(i) / 17.0f;
      sp.push_back({0.0f, -0.015f - 0.068f * u, -0.016f + 0.046f * u});
      rd.push_back(0.012f + 0.004f * std::sin(kPi * u));
    }
    skel.parts.push_back(make_curved_tube_organ("Organ_Vagina", bs::anatomy::BoneMaterialKind::ReproductiveMucosa, sp, rd, 20));
  }
#endif
  return skel;
}

// ----------------------------------------------------------------------------
// Test 0: Exact Cross-Module Converters
// ----------------------------------------------------------------------------
void test_0_cross_module_converters() {
  std::printf("\n[Test 0] Cross-module catalog <-> PBF rheology <-> optics <-> scene mesh converters...\n");
  using namespace bs;
  using namespace bs::physics;

  const auto kinds = all_biofluid_kinds();
  for (BioFluidKind k : kinds) {
    const uint32_t sid = biofluid_kind_to_species_id(k);
    const auto round = species_id_to_biofluid_kind(sid);
    require(round.has_value() && *round == k, "species_id round-trip must preserve exact BioFluidKind");

    const BioFluidMaterialProps props = evaluate_biofluid_material(k);
    const BioFluidRheology rheo = biofluid_material_to_pbf_rheology(props, sid);
    require(rheo.species_id == sid, "rheology species_id matches");
    require(std::isfinite(rheo.rest_density_kg_m3) && rheo.rest_density_kg_m3 >= 800.0f, "density finite & physical");
    require(rheo.viscosity_zero_pa_s >= rheo.viscosity_inf_pa_s, "Carreau mu0 >= mu_inf");
    require(rheo.surface_tension_n_m > 0.01f && rheo.surface_tension_n_m < 0.10f, "surface tension physical");

    const auto opt_k = biofluid_kind_to_optical_kind(k);
    const auto opt_p = biofluid_kind_to_optical_params(k);
    require(std::isfinite(opt_p.ior) && opt_p.ior >= 1.33f && opt_p.ior <= 1.45f, "optical IOR valid");
    (void)opt_k;
    (void)biofluid_kind_to_bone_material(k);
  }

  // Water must have zero filament elasticity; mucinous fluids must have positive spinnbarkeit & tau_E.
  const auto water_r = biofluid_material_to_pbf_rheology(
      evaluate_biofluid_material(BioFluidKind::Water), biofluid_kind_to_species_id(BioFluidKind::Water));
  const auto saliva_r = biofluid_material_to_pbf_rheology(
      evaluate_biofluid_material(BioFluidKind::Saliva), biofluid_kind_to_species_id(BioFluidKind::Saliva));
  require(water_r.extensional_relaxation_s == 0.0f && water_r.max_filament_length_m == 0.0f,
          "pure water must have zero extensional filament relaxation");
  require(saliva_r.extensional_relaxation_s > 0.05f && saliva_r.max_filament_length_m > 0.03f,
          "viscoelastic saliva must carry positive extensional relaxation & spinnbarkeit");

  std::printf("  verified %zu active fluid kinds across rheology, optics & material converters.\n", kinds.size());
}

// ----------------------------------------------------------------------------
// Test 1: End-to-End Incision -> Bleeding -> Flow -> Drip -> Clotting -> Transfer
// ----------------------------------------------------------------------------
void test_1_incision_bleeding_clotting_transfer() {
  std::printf("\n[Test 1] End-to-End Incision -> Bleeding -> Rivulets -> Floor Drip -> Transfer -> Clotting...\n");
  using namespace bs::anatomy;
  using namespace bs::physics;
  using namespace bs::physiology;

  const V3 limb_ctr{0.20f, 0.92f, 0.0f};
  const float limb_r = 0.048f;
  const auto limb_skin = make_limb_capsule_mesh(limb_ctr, limb_r, 0.14f, 52u, 48u);

  // Separate dry secondary object (e.g. gauze / examination tray surface) near limb.
  const auto dry_target = make_inclined_skin_patch("DrySecondarySurface", {0.40f, 0.92f, 0.05f}, 0.08f, 0.08f, 0.0f, 10, 10);

  // Transverse 12 mm deep forearm incision across the front (+Z) curvature.
  SoftTissueIncisionSpec ispec{};
  ispec.region = AnatomicalCutRegion::Forearm;
  ispec.max_depth_mm = 12.0f;
  ispec.age_years = 28.0f;
  ispec.station_count = 48u;
  ispec.incision_name = "ForearmDeepIncision";
  for (int i = 0; i < 9; ++i) {
    const float u = -1.0f + 2.0f * (static_cast<float>(i) / 8.0f);
    const float theta = (u * 0.030f) / limb_r;
    ispec.polyline_world.push_back({limb_ctr.x + limb_r * std::sin(theta),
                                    limb_ctr.y + 0.030f,
                                    limb_ctr.z + limb_r * std::cos(theta)});
  }

  WoundHemostasisConfig hcfg{};
  hcfg.heart_rate_bpm = 76.0f;
  hcfg.systolic_mmhg = 122.0f;
  hcfg.diastolic_mmhg = 76.0f;
  hcfg.max_substep_dt_s = 0.05f;

  auto session = BioFluidBodyPipeline::initialize_incision_session(
      limb_skin, ispec, hcfg, 0.0f, &dry_target, 1.25f);
  require(session.is_initialized(), "IncisionBleedingSession must initialize cleanly");

  const auto& inc = session.incision();
  require(inc.has_stratum(TissueStratumKind::Epidermis), "12 mm cut exposes epidermis");
  require(inc.has_stratum(TissueStratumKind::ReticularDermis), "12 mm cut exposes reticular dermis");
  require(inc.has_stratum(TissueStratumKind::SubcutaneousAdipose), "12 mm cut exposes subcutaneous adipose");
  require(inc.has_stratum(TissueStratumKind::SkeletalMuscle), "12 mm cut exposes skeletal muscle");
  require(inc.capillary_count > 0u && inc.venule_count > 0u && inc.arteriole_count > 0u,
          "12 mm deep incision must transect capillaries, venules, and arterioles");

  // Step active bleeding for 2.2 seconds at 50 Hz.
  IncisionSessionStepReport early_rep{};
  float early_flow_ml_s = 0.0f;
  float early_visc = 0.0f;
  float early_tau_e = 0.0f;
  for (int k = 0; k < 110; ++k) {
    early_rep = session.step(0.02f);
    if (k == 5) {
      early_flow_ml_s = early_rep.hemostasis_frame.coagulum.instantaneous_flow_ml_s;
      early_visc = early_rep.active_blood_viscosity_pa_s;
      early_tau_e = early_rep.active_blood_extensional_relaxation_s;
    }
  }

  require(early_flow_ml_s > 0.05f, "deep 12 mm incision must produce vigorous initial bleeding");
  require(early_rep.max_skin_wetness_01 > 0.45f, "blood must wet the incised skin margins");
  require(early_rep.floor_puddle_volume_ml > 0.01f, "dripping/spurting blood must form a floor puddle");

  // Verify blood ran downhill below the incision elevation (`limb_ctr.y + 0.030f`).
  const float cut_y = limb_ctr.y + 0.030f;
  const auto* skin_fld = session.fluid_solver().find_surface_field(IncisionBleedingSession::kSkinSurfaceId);
  require(skin_fld != nullptr, "skin surface wetness field exists");
  float min_wet_y = 1e9f;
  double wet_vol_below = 0.0;
  for (size_t i = 0u; i < skin_fld->volume_m3.size(); ++i) {
    if (skin_fld->wetness_01[i] > 0.05f) {
      const float vy = session.fluid_solver().surfaces()[0].positions[i][1];
      min_wet_y = std::min(min_wet_y, vy);
      if (vy < cut_y - 0.010f) wet_vol_below += static_cast<double>(skin_fld->volume_m3[i]);
    }
  }
  require(min_wet_y < cut_y - 0.025f && wet_vol_below > 1e-9,
          "blood thin film must stream downhill along curved limb skin");

  // Touch bloody skin with a dry contact probe -> pick up blood -> transfer to dry secondary surface!
  std::array<float, 3> wet_spot{limb_ctr.x, cut_y - 0.004f, limb_ctr.z + limb_r + 0.003f};
  // Pick the wettest vertex on the skin surface for deterministic contact.
  size_t wettest_v = 0u;
  float best_h = 0.0f;
  for (size_t i = 0u; i < skin_fld->thickness_m.size(); ++i) {
    if (skin_fld->thickness_m[i] > best_h) {
      best_h = skin_fld->thickness_m[i];
      wettest_v = i;
    }
  }
  wet_spot = session.fluid_solver().surfaces()[0].positions[wettest_v];
  session.set_probe_pose(wet_spot, 0.010f, 0.82f, true);
  IncisionSessionStepReport probe_rep{};
  for (int k = 0; k < 18; ++k) probe_rep = session.step(0.015f);
  const float probe_after_pickup = probe_rep.probe_carried_volume_ml;
  require(probe_after_pickup > 0.001f, "contact probe must pick up blood from wet bloody skin");

  // Move wet probe to dry secondary surface and deposit blood.
  for (int k = 1; k <= 16; ++k) {
    const float t = static_cast<float>(k) / 16.0f;
    session.set_probe_pose({wet_spot[0] + (0.40f - wet_spot[0]) * t,
                            wet_spot[1] + (0.923f - wet_spot[1]) * t,
                            wet_spot[2] + (0.05f - wet_spot[2]) * t},
                           0.010f, 0.82f, true);
    probe_rep = session.step(0.015f);
  }
  for (int k = 0; k < 18; ++k) probe_rep = session.step(0.015f);
  require(probe_rep.secondary_surface_volume_ml > 0.0005f,
          "blood-coated probe must transfer measurable blood volume onto dry secondary surface");

  // Verify scene export and wet-skin optical darkening/clearcoat coupling.
  const auto exported = session.export_scene_meshes();
  validate_bone_mesh(exported.split_skin_mesh, "exported split_skin_mesh valid");
  validate_bone_mesh(exported.wound_interior_mesh, "exported wound_interior_mesh valid");
  validate_bone_mesh(exported.fluid_mesh, "exported blood fluid_mesh valid");
  require(exported.skin_wetness_01.size() == exported.split_skin_mesh.positions.size() / 3u,
          "skin_wetness_01 matches split_skin_mesh vertex count");
  require(exported.skin_blood_stain_01.size() == exported.skin_wetness_01.size(),
          "skin_blood_stain_01 matches split_skin_mesh vertex count");

  bs::render::WetSkinMaterialState dry_mat{};
  const auto wet_mat = session.evaluate_skin_vertex_optics(wettest_v, dry_mat);
  require(wet_mat.clearcoat_weight > dry_mat.clearcoat_weight + 0.30f && wet_mat.roughness < dry_mat.roughness,
          "blood-wetted skin must exhibit glossy clearcoat boost and lower roughness");

  // Verify direct compression suppresses bleeding, then release and advance into fibrin clotting!
  const float flow_before_comp = session.hemostasis().coagulum_state().instantaneous_flow_ml_s;
  session.apply_compression(120.0f);
  const auto comp_rep = session.step(0.05f);
  require(comp_rep.hemostasis_frame.coagulum.instantaneous_flow_ml_s < flow_before_comp * 0.25f,
          "direct 120 mmHg compression must suppress active bleeding sharply");
  session.apply_compression(0.0f);

  // Advance coagulation cascade into Phase 3/4 (360 s total) using fast-forward hemostasis steps.
  session.set_max_fluid_dt_per_step_s(0.05f);
  IncisionSessionStepReport clot_rep{};
  for (int k = 0; k < 36; ++k) {
    clot_rep = session.step(10.0f);
  }
  const float clot_flow = clot_rep.hemostasis_frame.coagulum.instantaneous_flow_ml_s;
  const float clot_visc = clot_rep.active_blood_viscosity_pa_s;
  const float clot_tau_e = clot_rep.active_blood_extensional_relaxation_s;

  std::printf("  vessels=%zu (cap=%u ven=%u art=%u) | flow: %.3f -> %.4f mL/s | visc: %.3f -> %.2f Pa*s | "
              "tauE: %.3f -> %.3f s | puddle=%.3f mL | probe=%.4f mL -> target=%.4f mL\n",
              inc.vessel_sites.size(), inc.capillary_count, inc.venule_count, inc.arteriole_count,
              early_flow_ml_s, clot_flow, early_visc, clot_visc, early_tau_e, clot_tau_e,
              early_rep.floor_puddle_volume_ml, probe_after_pickup, probe_rep.secondary_surface_volume_ml);

  require(clot_visc > early_visc * 4.0f, "fibrin polymerization must sharply increase blood viscosity");
  require(clot_tau_e > early_tau_e * 2.0f, "fibrin clotting must increase extensional relaxation (stringiness)");
  require(clot_flow < early_flow_ml_s * 0.45f, "hemostasis cascade must substantially reduce bleeding flow");
}

// ----------------------------------------------------------------------------
// Test 2: Multi-Scale Pinned Sessile Droplet Beading
// ----------------------------------------------------------------------------
void test_2_multiscale_sessile_droplets() {
  std::printf("\n[Test 2] Multi-Scale Pinned Sessile Droplet Beading (3 bands, depletion, pinning, slope hysteresis)...\n");
  using namespace bs::physics;

  // Inclined 55-deg skin patch (0.14 x 0.14 m) so gravity slope hysteresis is physically pronounced.
  const auto skin_patch = make_inclined_skin_patch("Skin_ShoulderSlope", {0.0f, 1.30f, 0.0f}, 0.14f, 0.14f, 55.0f, 28, 28);

  SessileDropletConfig cfg{};
  cfg.fluid_kind = bs::BioFluidKind::Water;
  cfg.gravity_dir = {0.0f, -1.0f, 0.0f};
  cfg.target_large_count = 16u;
  cfg.target_medium_count = 64u;
  cfg.target_micro_count = 260u;
  cfg.large_depletion_radius_mult = 2.60f;
  cfg.skin_overlap_mm = 0.03f;
  cfg.pinning_lobe_strength_01 = 0.90f;
  cfg.slope_hysteresis_strength_01 = 1.0f;

  const auto res = BioFluidBodyPipeline::generate_sessile_droplet_beading(skin_patch, cfg);
  require(res.valid, "sessile droplet beading must succeed");
  validate_bone_mesh(res.droplet_mesh, "sessile droplet_mesh must be finite with unit outward normals");

  // Verify 3 distinct size tiers & photographic contact-angle ranges.
  uint32_t band_micro = 0u, band_med = 0u, band_large = 0u;
  uint32_t pinned_large_med = 0u, checked_gt1mm = 0u;
  uint32_t hyst_checked = 0u;
  for (const auto& d : res.droplets) {
    if (d.scale_tier == SessileDropletScaleTier::MicroDew) {
      require(d.diameter_mm >= 0.15f && d.diameter_mm <= 0.45f, "micro-dew diameter in 0.15..0.45 mm");
      ++band_micro;
    } else if (d.scale_tier == SessileDropletScaleTier::MediumDome) {
      require(d.diameter_mm >= 0.60f && d.diameter_mm <= 2.00f, "medium dome diameter in 0.60..2.00 mm");
      require(d.contact_angle_deg >= 65.0f && d.contact_angle_deg <= 88.0f, "medium dome static CA in 65..88 deg");
      ++band_med;
    } else {
      require(d.diameter_mm >= 2.50f && d.diameter_mm <= 4.80f, "large drop diameter in 2.50..4.80 mm");
      require(d.contact_angle_deg >= 45.0f && d.contact_angle_deg <= 65.0f, "large flattened CA in 45..65 deg");
      require(d.advancing_angle_deg > d.receding_angle_deg + 15.0f,
              "large drops on inclined slope must exhibit advancing (~90 deg) > receding (~50 deg) hysteresis");
      ++band_large;
      ++hyst_checked;
    }
    if (d.diameter_mm > 1.0f) {
      ++checked_gt1mm;
      if (d.contact_line_eccentricity > 1.03f) ++pinned_large_med;
    }
  }

  require(band_micro >= 100u && band_med >= 30u && band_large >= 8u,
          "all 3 droplet scale bands must be well populated");
  require(checked_gt1mm > 0u && pinned_large_med == checked_gt1mm,
          "every drop > 1 mm must exhibit non-circular pinned contact-line perimeter");
  require(hyst_checked == band_large, "gravity slope hysteresis verified on all large drops");

  // Verify strict coalescence depletion zones around every large coalesced drop!
  for (const auto& lg : res.droplets) {
    if (lg.scale_tier != SessileDropletScaleTier::LargeCoalesced) continue;
    const V3 cl{lg.center_m[0], lg.center_m[1], lg.center_m[2]};
    for (const auto& sm : res.droplets) {
      if (sm.scale_tier == SessileDropletScaleTier::LargeCoalesced) continue;
      const V3 cs{sm.center_m[0], sm.center_m[1], sm.center_m[2]};
      const float dist_mm = len3(cs - cl) * 1000.0f;
      require(dist_mm >= lg.depletion_radius_mm + 0.5f * sm.diameter_mm - 0.02f,
              "no micro/medium drop may intrude inside a large drop's coalescence depletion zone");
    }
  }
  require(res.culled_by_depletion_count > 0u, "depletion zones must actively cull nearby micro-dew candidates");
  require(res.dry_skin_fraction_01 > 0.40f && res.dry_skin_fraction_01 < 0.99f,
          "dry skin between sessile beads must remain un-glazed");

  // Verify inward 0.03 mm skin overlap exists below the skin plane for nested-dielectric matching.
  const V3 plane_n{skin_patch.normals[0], skin_patch.normals[1], skin_patch.normals[2]};
  const V3 plane_p{skin_patch.positions[0], skin_patch.positions[1], skin_patch.positions[2]};
  float min_signed_h_mm = 1e9f;
  const size_t dnv = res.droplet_mesh.positions.size() / 3u;
  for (size_t i = 0u; i < dnv; ++i) {
    const V3 vp{res.droplet_mesh.positions[i * 3u], res.droplet_mesh.positions[i * 3u + 1u], res.droplet_mesh.positions[i * 3u + 2u]};
    min_signed_h_mm = std::min(min_signed_h_mm, dot3(vp - plane_p, plane_n) * 1000.0f);
  }
  require(min_signed_h_mm <= -0.025f && min_signed_h_mm >= -0.040f,
          "droplet base must embed ~0.03 mm inward for nested-dielectric water-skin index match");

  std::printf("  counts: large=%u med=%u micro=%u (culled_depletion=%u) | dry_skin=%.1f%% | embed=%.4f mm | tris=%zu\n",
              res.large_count, res.medium_count, res.micro_count, res.culled_by_depletion_count,
              res.dry_skin_fraction_01 * 100.0f, min_signed_h_mm, res.droplet_mesh.indices.size() / 3u);
}

// ----------------------------------------------------------------------------
// Test 3: End-to-End Whole-Body Cavities (Bristol 1 vs 7 Diarrhea + Gravity Tilt)
// ----------------------------------------------------------------------------
void test_3_whole_body_cavities_and_gravity() {
  std::printf("\n[Test 3] End-to-End Whole-Body Cavities (Bristol 1 vs 7 Diarrhea + Gravity Tilt + Age Clamp)...\n");
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physics;
  using namespace bs::physiology;

  // Verify strict adult age clamp [18..95] inside `attach_whole_body_biofluids`.
  {
    auto sk_young = make_synthetic_visceral_skeleton();
    BodyGenome g_u18{};
    g_u18.age_years = 11.0;
    const auto rep_u18 = BioFluidBodyPipeline::attach_whole_body_biofluids(sk_young, g_u18);
    require(rep_u18.evaluated_age_years == 18.0f && rep_u18.physiology.evaluated_age_years == 18.0f,
            "age below 18y must clamp strictly to 18.0y");

    auto sk_old = make_synthetic_visceral_skeleton();
    BodyGenome g_o95{};
    g_o95.age_years = 128.0;
    const auto rep_o95 = BioFluidBodyPipeline::attach_whole_body_biofluids(sk_old, g_o95);
    require(rep_o95.evaluated_age_years == 95.0f && rep_o95.physiology.evaluated_age_years == 95.0f,
            "age above 95y must clamp strictly to 95.0y");
  }

  BodyGenome adult{};
  adult.age_years = 26.0;
  adult.sex = BiologicalSex::Female;

  // Case A: Standing + Bristol 1 (hard discrete pellets)
  auto sk_b1 = make_synthetic_visceral_skeleton();
  BioFluidPhysiologyInput in_b1{};
  in_b1.meal_postprandial_01 = 0.65f;
  in_b1.bladder_fill_01 = 0.55f;
  in_b1.rhinitis_severity_01 = 0.70f;
  in_b1.diarrhea_severity_01 = 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  in_b1.arousal_intensity_01 = 0.80f;
  in_b1.arousal_duration_s = 120.0f;
#endif
  WholeBodyBioFluidOptions opt_b1{};
  opt_b1.gravity_dir = {0.0f, -1.0f, 0.0f};
  opt_b1.bristol_override_1to7 = 1.0f;
  const auto rep_b1 = BioFluidBodyPipeline::attach_whole_body_biofluids(sk_b1, adult, in_b1, opt_b1);

  // Case B: Standing + Bristol 7 severe diarrhea (watery gravity-leveled slurry)
  auto sk_b7 = make_synthetic_visceral_skeleton();
  BioFluidPhysiologyInput in_b7 = in_b1;
  in_b7.diarrhea_severity_01 = 1.0f;
  WholeBodyBioFluidOptions opt_b7{};
  opt_b7.gravity_dir = {0.0f, -1.0f, 0.0f};
  const auto rep_b7 = BioFluidBodyPipeline::attach_whole_body_biofluids(sk_b7, adult, in_b7, opt_b7);

  // Case C: Supine gravity (0, 0, -1) -> fluid shifts posteriorly inside stomach & bladder!
  auto sk_sup = make_synthetic_visceral_skeleton();
  WholeBodyBioFluidOptions opt_sup = opt_b7;
  opt_sup.gravity_dir = {0.0f, 0.0f, -1.0f};
  const auto rep_sup = BioFluidBodyPipeline::attach_whole_body_biofluids(sk_sup, adult, in_b7, opt_sup);

  require(rep_b1.valid && rep_b7.valid && rep_sup.valid, "all whole-body cavity runs must be valid");
  require(rep_b1.cavity_audit.max_poke_mm <= 0.05f && rep_b7.cavity_audit.max_poke_mm <= 0.05f &&
              rep_sup.cavity_audit.max_poke_mm <= 0.05f,
          "zero wall poke-through (<= 0.05 mm) across all cavities and gravity orientations");
  require(rep_b1.cavity_audit.total_non_finite_verts == 0u && rep_b7.cavity_audit.total_non_finite_verts == 0u,
          "zero non-finite cavity vertices");

  // Verify Bristol 1 discrete pellets vs Bristol 7 watery leveled slurry!
  require(rep_b1.cavity_audit.gi_metrics.discrete_bolus_count >= 4u,
          "Bristol 1 must synthesize multiple discrete colonic pellets");
  require(rep_b7.cavity_audit.gi_metrics.discrete_bolus_count == 1u &&
              rep_b7.cavity_audit.gi_metrics.water_fraction_01 > 0.88f &&
              rep_b7.cavity_audit.gi_metrics.surface_levelness_01 > rep_b1.cavity_audit.gi_metrics.surface_levelness_01 + 0.35f,
          "Bristol 7 diarrhea must produce watery gravity-leveled slurry");
  require(rep_b7.colonic_material.zero_shear_viscosity_pa_s < rep_b1.colonic_material.zero_shear_viscosity_pa_s * 0.02f,
          "Bristol 7 colonic catalog viscosity must drop >50x vs Bristol 1");

  // Verify supine gravity shifts bladder centroid posteriorly (-Z) vs standing (-Y).
  auto find_cav = [](const CavityFluidAuditReport& r, CavityFluidKind k) -> const CavityFluidRecord* {
    for (const auto& c : r.cavities) if (c.kind == k) return &c;
    return nullptr;
  };
  const auto* bl_stand = find_cav(rep_b7.cavity_audit, CavityFluidKind::BladderUrine);
  const auto* bl_sup = find_cav(rep_sup.cavity_audit, CavityFluidKind::BladderUrine);
  const auto* st_stand = find_cav(rep_b7.cavity_audit, CavityFluidKind::GastricJuice);
  const auto* st_sup = find_cav(rep_sup.cavity_audit, CavityFluidKind::GastricJuice);
  require(bl_stand != nullptr && bl_sup != nullptr && st_stand != nullptr && st_sup != nullptr,
          "stomach and bladder fluid cavities must attach cleanly");
  require(bl_sup->centroid_m[2] < bl_stand->centroid_m[2] - 0.004f,
          "supine gravity (0,0,-1) must shift bladder urine centroid posteriorly");
  require(st_sup->centroid_m[2] < st_stand->centroid_m[2] - 0.003f,
          "supine gravity (0,0,-1) must shift gastric fluid centroid posteriorly");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(rep_b1.cavity_audit.has_vaginal_pool && rep_b1.cavity_audit.vaginal_pool_volume_ml > 0.1f,
          "FULL edition must attach BioFluid_VaginalPool cleanly");
#else
  for (const auto& p : sk_b1.parts) {
    require(p.name != "BioFluid_VaginalPool" && p.name != "BioFluid_UterineMenstrualPool",
            "CENSORED edition must NEVER emit reproductive cavity fluid meshes");
  }
#endif

  std::printf("  B1: pellets=%u H2O=%.2f level=%.2f poke=%.4f mm | B7: bolus=%u H2O=%.2f level=%.2f poke=%.4f mm | "
              "bladder Z stand=%.4f -> supine=%.4f m\n",
              rep_b1.cavity_audit.gi_metrics.discrete_bolus_count,
              rep_b1.cavity_audit.gi_metrics.water_fraction_01,
              rep_b1.cavity_audit.gi_metrics.surface_levelness_01,
              rep_b1.cavity_audit.max_poke_mm,
              rep_b7.cavity_audit.gi_metrics.discrete_bolus_count,
              rep_b7.cavity_audit.gi_metrics.water_fraction_01,
              rep_b7.cavity_audit.gi_metrics.surface_levelness_01,
              rep_b7.cavity_audit.max_poke_mm,
              bl_stand->centroid_m[2], bl_sup->centroid_m[2]);
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
// ----------------------------------------------------------------------------
// Test 4 (FULL Edition ONLY): Sustained Arousal -> Perineal XPBD -> Flow ->
//   Thigh Rivulet -> Floor Drip -> Viscoelastic Filament -> External Transfer
// ----------------------------------------------------------------------------
void test_4_perineal_arousal_xpbd_flow_filament_transfer() {
  std::printf("\n[Test 4][FULL] Sustained Arousal -> Perineal XPBD -> Thigh Rivulet -> Floor Drip -> Filament -> Transfer...\n");
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physics;

  BodyGenome genome{};
  genome.age_years = 24.0;
  genome.height_m = 1.74;
  genome.sex = BiologicalSex::Female;

  FemalePerinealOptions pspec{};
  pspec.age_years = 24.0f;
  pspec.stature_scale = 1.0f;
  pspec.arousal_01 = 0.0f;
  pspec.phenotype.labia_minora_protrusion_mm = 5.0;

  // Build medial inner-thigh surface directly below/lateral to left labia majora (sloping down toward knee)
  // and a separate dry external target object mesh.
  ProceduralBoneMesh thigh_mesh{};
  {
    thigh_mesh.fma_id = "FMA:SkinMedialThigh";
    thigh_mesh.name = "Skin_InnerThighL";
    thigh_mesh.material = BoneMaterialKind::HumanSkin;
    thigh_mesh.hounsfield_units = 42.0f;
    const int nx = 14, ny = 24;
    for (int j = 0; j <= ny; ++j) {
      const float v = static_cast<float>(j) / static_cast<float>(ny);  // 0=top near perineum, 1=lower thigh
      const float y = 0.798f - 0.30f * v;
      const float x_base = 0.022f + 0.036f * v;
      for (int i = 0; i <= nx; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(nx) - 0.5f;
        const float z = -0.008f + u * 0.080f;
        const float curve_x = x_base + 0.010f * (1.0f - std::cos(u * kPi));
        thigh_mesh.positions.insert(thigh_mesh.positions.end(), {curve_x, y, z});
        const V3 n = norm3({-0.88f, 0.45f, -0.10f * u});
        thigh_mesh.normals.insert(thigh_mesh.normals.end(), {n.x, n.y, n.z});
        thigh_mesh.vertex_uv.insert(thigh_mesh.vertex_uv.end(), {u + 0.5f, v});
        thigh_mesh.vertex_ao.push_back(232u);
        thigh_mesh.vertex_material.push_back(static_cast<uint8_t>(BoneMaterialKind::HumanSkin));
      }
    }
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
        const uint32_t b = a + 1u;
        const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
        const uint32_t d = c + 1u;
        thigh_mesh.indices.insert(thigh_mesh.indices.end(), {a, d, b, a, c, d});
      }
    }
  }

  const V3 ext_target_ctr{0.0f, 0.66f, 0.14f};
  const auto external_target = make_inclined_skin_patch(
      "ExternalDryTarget", ext_target_ctr, 0.08f, 0.08f, 0.0f, 10, 10);

  auto session = BioFluidBodyPipeline::initialize_perineal_session(
      genome, pspec, &thigh_mesh, &external_target, 0.0f);
  require(session.is_enabled() && session.is_initialized(), "FULL PerinealFluidSession must initialize");
  require(session.perineal_build().structures_built == 13u, "13 perineal subregions built");

  const std::array<float, 3> parked_probe{0.0f, 0.66f, 0.28f};

  // Phase A: Unaroused dry baseline (t = 0, arousal = 0).
  const auto base_rep = session.step(0.02f, 0.0f, 0.0f, 8.0f, parked_probe, false);
  require(base_rep.enabled, "step report enabled in FULL build");
  require(base_rep.effective_labia_friction_mu > 0.50f,
          "dry unaroused labia must start with high mucosal friction (> 0.50)");
  require(base_rep.secretion_rate_ml_min < 0.15f,
          "unaroused baseline secretion rate must remain low basal");

  // Phase B: Sustained high arousal ramp (arousal_duration_s: 5 -> 300 s, thigh abduction 28 deg).
  PerinealFluidStepReport aroused_rep{};
  for (int k = 1; k <= 64; ++k) {
    const float frac = static_cast<float>(k) / 64.0f;
    const float dur_s = 5.0f + 295.0f * frac;
    aroused_rep = session.step(0.025f, 0.96f, dur_s, 28.0f, parked_probe, false);
  }

  require(aroused_rep.secretion_rate_ml_min > base_rep.secretion_rate_ml_min * 15.0f &&
              aroused_rep.secretion_rate_ml_min > 2.0f,
          "sustained arousal must strongly elevate vestibular lubrication rate (> 2.0 mL/min)");
  require(aroused_rep.clitoral_glans_modulus_kpa > base_rep.clitoral_glans_modulus_kpa * 1.8f,
          "arousal vasocongestion must stiffen clitoral glans erectile tissue");
  require(aroused_rep.mean_labia_wetness_01 > 0.65f,
          "sustained secretion must coat labia minora and vestibule");
  require(aroused_rep.effective_labia_friction_mu < 0.15f,
          "two-way BioFluid wetness coupling must drop perineal XPBD friction below 0.15");
  require(aroused_rep.thigh_wet_volume_ml > 0.005f,
          "overflow secretion must stream onto medial inner thigh surface");
  require(aroused_rep.floor_puddle_volume_ml > 0.01f,
          "perineal drip must detach/fall onto floor plane forming a measurable floor puddle");

  // Verify thigh rivulet actually progressed downhill below upper thigh impact zone.
  const auto* thigh_fld = session.fluid_solver().find_surface_field(PerinealFluidSession::kThighSurfaceId);
  require(thigh_fld != nullptr, "thigh wetness field exists");
  float thigh_min_wet_y = 1e9f, thigh_max_wet_y = -1e9f;
  const auto& thigh_surf = session.fluid_solver().surfaces()[1];
  for (size_t i = 0u; i < thigh_fld->wetness_01.size(); ++i) {
    if (thigh_fld->wetness_01[i] > 0.02f) {
      const float py = thigh_surf.positions[i][1];
      thigh_min_wet_y = std::min(thigh_min_wet_y, py);
      thigh_max_wet_y = std::max(thigh_max_wet_y, py);
    }
  }
  require(thigh_max_wet_y - thigh_min_wet_y > 0.020f,
          "lubrication on inner thigh must spread/run downhill as a rivulet (> 20 mm vertical span)");

  // Phase C: Finger probe touches wet vulva -> picks up lubrication -> pulls away (spawns
  // viscoelastic mucin filament!) -> touches dry external object (transfers wet film!).
  const auto& lm = session.landmarks();
  const std::array<float, 3> touch_pt{
      lm.fourchette_pool_pos[0],
      lm.fourchette_pool_pos[1] - 0.001f,
      lm.fourchette_pool_pos[2] + 0.004f};

  PerinealFluidStepReport contact_rep{};
  for (int k = 0; k < 16; ++k) {
    contact_rep = session.step(0.015f, 0.96f, 305.0f, 30.0f, touch_pt, true);
  }
  const float probe_after_vulva = contact_rep.probe_carried_volume_ml;
  require(probe_after_vulva > 0.002f, "finger probe must pick up lubrication from wet vulva");

  // Pull finger steadily downward-anteriorly to stretch viscoelastic mucin filament(s).
  bool saw_active_filament = false;
  uint64_t total_fils_spawned = 0u;
  for (int k = 1; k <= 45; ++k) {
    const float d = static_cast<float>(k) * 0.0026f;  // up to ~11.7 cm pull-away
    const std::array<float, 3> pull_pos{touch_pt[0], touch_pt[1] - 0.65f * d, touch_pt[2] + 0.76f * d};
    contact_rep = session.step(0.015f, 0.96f, 306.0f, 30.0f, pull_pos, true);
    if (contact_rep.active_filament_count > 0u) saw_active_filament = true;
    total_fils_spawned = std::max(total_fils_spawned, contact_rep.total_filaments_spawned);
  }
  require(saw_active_filament && total_fils_spawned >= 1u,
          "pulling lubricated finger away from wet vulva must draw viscoelastic mucin filament(s)");

  // Move wet finger probe onto dry external target patch and transfer lubrication film!
  const std::array<float, 3> ext_touch{ext_target_ctr.x, ext_target_ctr.y + 0.003f, ext_target_ctr.z};
  for (int k = 0; k < 22; ++k) {
    contact_rep = session.step(0.015f, 0.96f, 310.0f, 30.0f, ext_touch, true);
  }
  require(contact_rep.external_target_volume_ml > 0.0005f,
          "lubricated finger probe must deposit wet film onto dry external target object");

  const auto exported = session.export_scene_meshes();
  require(exported.enabled, "exported perineal scene must be enabled in FULL build");
  validate_bone_mesh(exported.perineal_mesh, "exported deformed perineal_mesh valid");
  validate_bone_mesh(exported.fluid_mesh, "exported perineal fluid_mesh valid");
  require(exported.perineal_wetness_01.size() == exported.perineal_mesh.positions.size() / 3u,
          "perineal_wetness_01 aligns 1:1 with perineal_mesh vertices");

  std::printf("  rate: %.3f -> %.2f mL/min | labia wet=%.2f mu: %.3f -> %.3f | glansE: %.1f -> %.1f kPa | "
              "thigh=%.3f mL (span=%.1f mm) | puddle=%.3f mL | fils=%llu | probe=%.4f -> ext=%.4f mL\n",
              base_rep.secretion_rate_ml_min, aroused_rep.secretion_rate_ml_min,
              aroused_rep.mean_labia_wetness_01, base_rep.effective_labia_friction_mu,
              aroused_rep.effective_labia_friction_mu, base_rep.clitoral_glans_modulus_kpa,
              aroused_rep.clitoral_glans_modulus_kpa, aroused_rep.thigh_wet_volume_ml,
              (thigh_max_wet_y - thigh_min_wet_y) * 1000.0f, aroused_rep.floor_puddle_volume_ml,
              static_cast<unsigned long long>(total_fils_spawned),
              probe_after_vulva, contact_rep.external_target_volume_ml);
}
#else
// ----------------------------------------------------------------------------
// Test 5 (CENSORED Edition ONLY): Strict Edition Isolation & No-Op Stub Audit
// ----------------------------------------------------------------------------
void test_5_censored_edition_isolation() {
  std::printf("\n[Test 5][CENSORED] Verifying PerinealFluidSession disabled stub & zero reproductive fluids...\n");
  using namespace bs;
  using namespace bs::physics;

  require(kBioFluidKindCount == 22u, "CENSORED catalog must expose strictly 22 non-reproductive fluid kinds");
  for (BioFluidKind k : all_biofluid_kinds()) {
    require(!is_reproductive_biofluid(k), "no active BioFluidKind may be reproductive in CENSORED build");
  }
  require(!parse_biofluid_kind("vestibular_lubrication").has_value(),
          "CENSORED parser must reject reproductive fluid slugs");
  require(!parse_biofluid_kind("cervical_mucus").has_value(),
          "CENSORED parser must reject cervical_mucus slug");

  BodyGenome g{};
  g.age_years = 25.0;
  auto session = BioFluidBodyPipeline::initialize_perineal_session(g);
  require(!session.is_enabled() && !session.is_initialized(),
          "PerinealFluidSession must be strictly disabled in CENSORED build");
  const auto step_rep = session.step(0.02f, 1.0f, 300.0f, 30.0f, {0.0f, 0.8f, 0.0f}, true);
  require(!step_rep.enabled && step_rep.secretion_rate_ml_min == 0.0f && step_rep.floor_puddle_volume_ml == 0.0f,
          "CENSORED PerinealFluidSession::step must return clean disabled zero report");
  const auto exp = session.export_scene_meshes();
  require(!exp.enabled && exp.perineal_mesh.positions.empty() && exp.fluid_mesh.positions.empty(),
          "CENSORED PerinealFluidSession::export_scene_meshes must emit zero reproductive geometry");

  std::printf("  CENSORED edition isolation verified: 0 reproductive fluid kinds, 0 perineal geometry.\n");
}
#endif

}  // namespace

int main() {
  std::printf("=== Body Simulator End-to-End BioFluid Integration Test (threads=%zu, edition=%s) ===\n",
              bs::default_num_threads(),
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL"
#else
              "CENSORED"
#endif
  );

  test_0_cross_module_converters();
  test_1_incision_bleeding_clotting_transfer();
  test_2_multiscale_sessile_droplets();
  test_3_whole_body_cavities_and_gravity();

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  test_4_perineal_arousal_xpbd_flow_filament_transfer();
#else
  test_5_censored_edition_isolation();
#endif

  std::printf("\n[PASS] biofluid_integration_test completed cleanly (%d checks passed)!\n", g_checks);
  return 0;
}
