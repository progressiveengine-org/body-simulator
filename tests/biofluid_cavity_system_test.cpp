// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "anatomy/biofluid_cavity_system.h"
#include "core/parallel_for.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] biofluid_cavity_system_test: %s\n", msg);
    std::exit(1);
  }
}

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}

bs::anatomy::ProceduralBoneMesh make_ellipsoid_mesh(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    const V3& ctr,
    float rx,
    float ry,
    float rz,
    int n_lat = 24,
    int n_lon = 36) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:Synthetic";
  m.name = name;
  m.material = mat;
  m.hounsfield_units = 25.0f;

  // True closed pole-welded ellipsoid mesh
  const uint32_t top_id = 0u;
  m.positions.push_back(ctr.x);
  m.positions.push_back(ctr.y + ry);
  m.positions.push_back(ctr.z);
  m.normals.push_back(0.0f); m.normals.push_back(1.0f); m.normals.push_back(0.0f);

  for (int i = 1; i < n_lat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < n_lon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
      const float nx = st * std::cos(ph), ny = ct, nz = st * std::sin(ph);
      m.positions.push_back(ctr.x + rx * nx);
      m.positions.push_back(ctr.y + ry * ny);
      m.positions.push_back(ctr.z + rz * nz);
      const V3 nn = norm3({nx / rx, ny / ry, nz / rz});
      m.normals.push_back(nn.x); m.normals.push_back(nn.y); m.normals.push_back(nn.z);
    }
  }
  const uint32_t bot_id = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(ctr.x);
  m.positions.push_back(ctr.y - ry);
  m.positions.push_back(ctr.z);
  m.normals.push_back(0.0f); m.normals.push_back(-1.0f); m.normals.push_back(0.0f);

  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    m.indices.push_back(top_id);
    m.indices.push_back(1u + jn);
    m.indices.push_back(1u + static_cast<uint32_t>(j));
  }
  for (int i = 0; i < n_lat - 2; ++i) {
    const uint32_t rA = 1u + static_cast<uint32_t>(i * n_lon);
    const uint32_t rB = 1u + static_cast<uint32_t>((i + 1) * n_lon);
    for (int j = 0; j < n_lon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
      m.indices.push_back(rA + static_cast<uint32_t>(j));
      m.indices.push_back(rA + jn);
      m.indices.push_back(rB + jn);
      m.indices.push_back(rA + static_cast<uint32_t>(j));
      m.indices.push_back(rB + jn);
      m.indices.push_back(rB + static_cast<uint32_t>(j));
    }
  }
  const uint32_t last_r = 1u + static_cast<uint32_t>((n_lat - 2) * n_lon);
  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    m.indices.push_back(bot_id);
    m.indices.push_back(last_r + static_cast<uint32_t>(j));
    m.indices.push_back(last_r + jn);
  }
  return m;
}

bs::anatomy::ProceduralBoneMesh make_curved_tube_mesh(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    const std::vector<V3>& spine,
    const std::vector<float>& radii,
    int n_segs = 24) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:SyntheticTube";
  m.name = name;
  m.material = mat;
  m.hounsfield_units = 22.0f;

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
    m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
    m.normals.push_back(0.0f); m.normals.push_back(1.0f); m.normals.push_back(0.0f);
  }
  for (size_t i = 0u; i + 1u < np; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(n_segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(n_segs));
    for (int s = 0; s < n_segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % n_segs);
      m.indices.push_back(rA + static_cast<uint32_t>(s));
      m.indices.push_back(rA + sn);
      m.indices.push_back(rB + sn);
      m.indices.push_back(rA + static_cast<uint32_t>(s));
      m.indices.push_back(rB + sn);
      m.indices.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((np - 1u) * static_cast<size_t>(n_segs));
  for (int s = 0; s < n_segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % n_segs);
    m.indices.push_back(c0); m.indices.push_back(sn); m.indices.push_back(static_cast<uint32_t>(s));
    m.indices.push_back(c1); m.indices.push_back(last_r + static_cast<uint32_t>(s)); m.indices.push_back(last_r + sn);
  }
  return m;
}

bs::anatomy::ProceduralBoneMesh make_j_stomach_mesh() {
  // Anatomically curved J-shaped adult stomach (~500 mL outer shell, smooth lesser/greater curvature, zero fold)
  std::vector<V3> spine;
  std::vector<float> rad;
  constexpr int kN = 32;
  for (int i = 0; i < kN; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kN - 1);
    const float ang = kPi * (0.04f + 0.78f * u);
    const float x = 0.005f + 0.078f * std::cos(ang);
    const float y = 0.285f - 0.115f * std::sin(ang);
    const float z = 0.015f + 0.022f * std::sin(kPi * u);
    const float r = 0.016f + 0.022f * std::sin(kPi * std::clamp(0.08f + 0.84f * u, 0.0f, 1.0f));
    spine.push_back({x, y, z});
    rad.push_back(r);
  }
  return make_curved_tube_mesh("Organ_Stomach", bs::anatomy::BoneMaterialKind::GiStomachWall, spine, rad, 28);
}

bs::anatomy::ProceduralBoneMesh make_colon_mesh() {
  // Frame-shaped adult colon tube (ascending -> transverse -> descending -> sigmoid)
  std::vector<V3> spine;
  std::vector<float> rad;
  constexpr int kN = 36;
  for (int i = 0; i < kN; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kN - 1);
    const float ang = kPi * (1.10f * u - 0.05f);
    const float x = -0.095f * std::cos(ang);
    const float y = 0.040f + 0.135f * std::sin(ang);
    const float z = 0.015f + 0.024f * std::sin(kPi * u);
    const float haustra = 1.0f + 0.07f * std::sin(u * 38.0f);
    spine.push_back({x, y, z});
    rad.push_back(0.024f * haustra);
  }
  return make_curved_tube_mesh("Organ_LargeIntestine", bs::anatomy::BoneMaterialKind::GiColonWall, spine, rad, 24);
}

bs::anatomy::ProceduralBoneMesh make_small_intestine_mesh() {
  std::vector<V3> spine;
  std::vector<float> rad;
  constexpr int kN = 28;
  for (int i = 0; i < kN; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kN - 1);
    const float x = 0.052f * std::sin(u * 1.6f * kPi);
    const float y = 0.035f + 0.115f * u;
    const float z = 0.028f + 0.024f * std::cos(u * 1.6f * kPi);
    spine.push_back({x, y, z});
    rad.push_back(0.012f);
  }
  return make_curved_tube_mesh("Organ_SmallIntestine", bs::anatomy::BoneMaterialKind::GiSmallIntestine, spine, rad, 18);
}

bs::anatomy::ProceduralBoneMesh make_bilateral_sinus_mesh() {
  auto left_s = make_ellipsoid_mesh(
      "Nasal_ParanasalSinuses", bs::anatomy::BoneMaterialKind::NasalOlfactoryEpithelium,
      {0.024f, 0.620f, 0.055f}, 0.014f, 0.016f, 0.016f, 16, 24);
  auto right_s = make_ellipsoid_mesh(
      "Nasal_ParanasalSinuses", bs::anatomy::BoneMaterialKind::NasalOlfactoryEpithelium,
      {-0.024f, 0.620f, 0.055f}, 0.014f, 0.016f, 0.016f, 16, 24);
  const uint32_t base = static_cast<uint32_t>(left_s.positions.size() / 3u);
  left_s.positions.insert(left_s.positions.end(), right_s.positions.begin(), right_s.positions.end());
  left_s.normals.insert(left_s.normals.end(), right_s.normals.begin(), right_s.normals.end());
  for (uint32_t id : right_s.indices) left_s.indices.push_back(base + id);
  return left_s;
}

bs::anatomy::ProceduralBoneMesh make_vaginal_canal_mesh() {
  // Anatomical ~82 mm oblique pelvic canal: superior-posterior fornix -> inferior-anterior introitus
  std::vector<V3> spine;
  std::vector<float> rad;
  constexpr int kN = 18;
  for (int i = 0; i < kN; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(kN - 1);
    const float y = -0.015f - 0.068f * u;
    const float z = -0.016f + 0.046f * u;
    const float r = 0.012f + 0.004f * std::sin(kPi * u);
    spine.push_back({0.0f, y, z});
    rad.push_back(r);
  }
  return make_curved_tube_mesh("Organ_Vagina", bs::anatomy::BoneMaterialKind::ReproductiveMucosa, spine, rad, 22);
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Internal Cavity BioFluid Volumes & Gravity Menisci ===\n");
  std::printf("[biofluid_test] worker_threads=%zu edition=%s\n",
              bs::default_num_threads(),
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL"
#else
              "CENSORED"
#endif
  );

  // ---------------------------------------------------------------------------------------------
  // 1. Exact volume conservation (< 2.5% error), gravity centroid shift, concave meniscus rim &
  //    ZERO wall poke-through (<= 0.05 mm) for Stomach & Bladder across 25/50/75% fills and
  //    3 gravity orientations: Standing (0,-1,0), Leaning Forward (0,-0.7,-0.7), Supine (0,0,-1)!
  // ---------------------------------------------------------------------------------------------
  const auto stomach = make_j_stomach_mesh();
  const auto bladder = make_ellipsoid_mesh(
      "Organ_UrinaryBladder", bs::anatomy::BoneMaterialKind::UrinaryBladderWall,
      {0.0f, -0.032f, 0.030f}, 0.046f, 0.042f, 0.044f, 24, 36);

  struct GravCase {
    const char* label;
    std::array<float, 3> g;
  };
  const std::array<GravCase, 3> grav_cases = {{
      {"Standing",        {0.0f, -1.0f,  0.0f}},
      {"LeaningForward",  {0.0f, -0.7f, -0.7f}},
      {"Supine",          {0.0f,  0.0f, -1.0f}},
  }};
  const std::array<float, 3> fills = {0.25f, 0.50f, 0.75f};

  auto test_cavity_matrix = [&](const bs::anatomy::ProceduralBoneMesh& organ,
                                const char* tag,
                                float wall_m,
                                bool test_air_dome) {
    std::array<std::array<float, 3>, 3> centroids_50{};
    for (size_t gi = 0u; gi < grav_cases.size(); ++gi) {
      const auto& gc = grav_cases[gi];
      const V3 g_unit = norm3({gc.g[0], gc.g[1], gc.g[2]});
      float prev_vol = 0.0f;
      for (float fill : fills) {
        bs::anatomy::CavitySliceRequest req{};
        req.fill_fraction_01 = fill;
        req.wall_thickness_m = wall_m;
        req.gravity_dir = gc.g;
        req.meniscus_height_mm = 1.25f;
        req.capillary_length_mm = 2.71f;
        req.ripple_amplitude_mm = 0.16f;
        req.cap_radial_rings = 6;
        req.emit_complementary_air_dome = test_air_dome;
        req.audit_containment = true;
        req.output_name = tag;

        const auto sr = bs::anatomy::slice_cavity_fluid_mesh(organ, req);
        std::printf("  [%s | %s | fill=%.0f%%] lumen=%.2f mL target=%.2f mL actual=%.2f mL "
                    "err=%.3f%% men=%.2f mm poke=%.4f mm clr=%.2f mm\n",
                    tag, gc.label, fill * 100.0f, sr.inner_lumen_volume_ml,
                    sr.target_fluid_volume_ml, sr.actual_fluid_volume_ml,
                    sr.volume_error_pct, sr.meniscus_rim_height_mm,
                    sr.max_poke_mm, sr.min_wall_clearance_mm);

        require(sr.valid, "cavity slice must succeed");
        require(sr.non_finite_verts == 0u, "zero NaN/Inf vertices");
        require(sr.volume_error_pct < 2.0f, "volume conservation error must be < 2.0% (< 2.5% target)");
        require(sr.max_poke_mm <= 0.05f, "zero wall protrusion outside enclosing organ shell (<= 0.05 mm)");
        require(sr.meniscus_rim_height_mm >= 0.80f && sr.meniscus_rim_height_mm <= 1.80f,
                "concave capillary meniscus rim must be within 0.8..1.8 mm");
        // Verify geometric concavity: max vertex height along -gravity_dir exceeds free_surface_plane_h_m by ~meniscus rim!
        float max_h_mesh = -1e30f;
        const size_t fnv = sr.fluid_mesh.positions.size() / 3u;
        for (size_t vi = 0u; vi < fnv; ++vi) {
          const V3 vp{sr.fluid_mesh.positions[vi * 3u],
                      sr.fluid_mesh.positions[vi * 3u + 1u],
                      sr.fluid_mesh.positions[vi * 3u + 2u]};
          max_h_mesh = std::max(max_h_mesh, dot3(vp, g_unit * -1.0f));
        }
        const float actual_rim_climb_mm = (max_h_mesh - sr.free_surface_plane_h_m) * 1000.0f;
        require(actual_rim_climb_mm >= 0.75f && actual_rim_climb_mm <= 1.95f,
                "meniscus rim vertices must curve upward above interior free-surface plane");
        require(sr.actual_fluid_volume_ml > prev_vol, "fluid volume must increase monotonically with fill");
        prev_vol = sr.actual_fluid_volume_ml;

        // Verify fluid centroid shifts physically toward gravity-dependent wall!
        const V3 c_lum{sr.lumen_centroid_m[0], sr.lumen_centroid_m[1], sr.lumen_centroid_m[2]};
        const V3 c_fld{sr.fluid_centroid_m[0], sr.fluid_centroid_m[1], sr.fluid_centroid_m[2]};
        const float shift_along_g = dot3(c_fld - c_lum, g_unit);
        require(shift_along_g > 0.002f, "fluid centroid must shift strictly toward gravity-dependent wall");

        if (test_air_dome) {
          const V3 c_air{sr.air_centroid_m[0], sr.air_centroid_m[1], sr.air_centroid_m[2]};
          const float air_above_fluid = dot3(c_air - c_fld, g_unit * -1.0f);
          require(sr.air_bubble_volume_ml > 5.0f, "gastric air fundus bubble volume must be positive");
          require(air_above_fluid > 0.015f, "gastric air fundus bubble must float strictly above gastric juice");
          require(!sr.air_dome_mesh.indices.empty(), "complementary gastric air dome mesh must be emitted");
        }
        if (std::fabs(fill - 0.50f) < 0.01f) centroids_50[gi] = sr.fluid_centroid_m;
      }
    }
    // Compare 50% fill centroids across Standing vs LeaningForward vs Supine:
    // Standing pools lowest in Y; Supine pools farthest posteriorly (-Z); LeaningForward is intermediate in both!
    const float dy_stand_vs_supine = centroids_50[2][1] - centroids_50[0][1];
    const float dz_stand_vs_supine = centroids_50[0][2] - centroids_50[2][2];
    const float dz_lean_vs_stand = centroids_50[0][2] - centroids_50[1][2];
    std::printf("  [%s centroid shifts @50%%] dY(supine-stand)=+%.2f mm dZ(stand-supine)=+%.2f mm dZ(stand-lean)=+%.2f mm\n",
                tag, dy_stand_vs_supine * 1000.0f, dz_stand_vs_supine * 1000.0f, dz_lean_vs_stand * 1000.0f);
    require(dy_stand_vs_supine > 0.008f, "standing fluid centroid must lie lower in Y than supine");
    require(dz_stand_vs_supine > 0.008f, "supine fluid centroid must shift posteriorly (-Z) vs standing");
    require(dz_lean_vs_stand > 0.004f, "leaning-forward fluid centroid must shift toward -Z vs standing");
  };

  test_cavity_matrix(stomach, "BioFluid_Gastric", 0.0035f, true);
  test_cavity_matrix(bladder, "BioFluid_BladderUrine", 0.0032f, false);

  // ---------------------------------------------------------------------------------------------
  // 2. Bristol Stool Scale 1.0 vs 4.0 vs 7.0 (diarrhea) luminal geometry, fluidity & determinism!
  // ---------------------------------------------------------------------------------------------
  bs::BodyGenome genome{};
  genome.age_years = 28.0;
  genome.sex = bs::BiologicalSex::Female;

  auto run_bristol = [&](float b_scale) {
    bs::anatomy::ProceduralSkeleton sk{};
    sk.parts.push_back(make_colon_mesh());
    bs::anatomy::CavityFluidSpec sp{};
    sp.gravity_dir = {0.0f, -1.0f, 0.0f};
    sp.bristol_scale_1to7 = b_scale;
    sp.large_intestine_fill_01 = 0.55f;
    sp.peristalsis_phase_01 = 0.25f;
    bs::anatomy::CavityFluidOptions opt{};
    opt.include_gastric = false;
    opt.include_bladder = false;
    opt.include_gallbladder = false;
    opt.include_small_intestine = false;
    opt.include_oral_saliva = false;
    opt.include_nasal_mucus = false;
    opt.include_vascular_lymphatic_summary = false;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    opt.include_vaginal_pool = false;
#endif
    return bs::anatomy::attach_biofluid_cavities_to_skeleton(sk, genome, sp, opt);
  };

  const auto r_b1 = run_bristol(1.0f);
  const auto r_b4 = run_bristol(4.0f);
  const auto r_b7 = run_bristol(7.0f);
  const auto r_b7_repeat = run_bristol(7.0f);

  std::printf("  [Bristol 1.0] boluses=%u water=%.2f fluid=%.2f visc=%.1f Pa*s level=%.2f cont=%.2f vol=%.1f mL poke=%.4f mm\n",
              r_b1.gi_metrics.discrete_bolus_count, r_b1.gi_metrics.water_fraction_01,
              r_b1.gi_metrics.fluidity_index_01, r_b1.gi_metrics.viscosity_pa_s,
              r_b1.gi_metrics.surface_levelness_01, r_b1.gi_metrics.axial_continuity_01,
              r_b1.gi_metrics.colonic_content_volume_ml, r_b1.gi_metrics.max_poke_mm);
  std::printf("  [Bristol 4.0] boluses=%u water=%.2f fluid=%.2f visc=%.1f Pa*s level=%.2f cont=%.2f vol=%.1f mL poke=%.4f mm\n",
              r_b4.gi_metrics.discrete_bolus_count, r_b4.gi_metrics.water_fraction_01,
              r_b4.gi_metrics.fluidity_index_01, r_b4.gi_metrics.viscosity_pa_s,
              r_b4.gi_metrics.surface_levelness_01, r_b4.gi_metrics.axial_continuity_01,
              r_b4.gi_metrics.colonic_content_volume_ml, r_b4.gi_metrics.max_poke_mm);
  std::printf("  [Bristol 7.0] boluses=%u water=%.2f fluid=%.2f visc=%.3f Pa*s level=%.2f cont=%.2f vol=%.1f mL poke=%.4f mm\n",
              r_b7.gi_metrics.discrete_bolus_count, r_b7.gi_metrics.water_fraction_01,
              r_b7.gi_metrics.fluidity_index_01, r_b7.gi_metrics.viscosity_pa_s,
              r_b7.gi_metrics.surface_levelness_01, r_b7.gi_metrics.axial_continuity_01,
              r_b7.gi_metrics.colonic_content_volume_ml, r_b7.gi_metrics.max_poke_mm);

  require(r_b1.valid && r_b4.valid && r_b7.valid, "all Bristol GI builds must be valid");
  require(r_b1.gi_metrics.max_poke_mm <= 0.05f && r_b4.gi_metrics.max_poke_mm <= 0.05f &&
          r_b7.gi_metrics.max_poke_mm <= 0.05f, "GI luminal content must have zero wall poke-through");
  require(r_b1.gi_metrics.discrete_bolus_count >= 6u, "Bristol 1.0 must produce discrete separated pellets (>= 6)");
  require(r_b4.gi_metrics.discrete_bolus_count == 1u, "Bristol 4.0 must produce a single cohesive cylinder");
  require(r_b1.gi_metrics.axial_continuity_01 < 0.35f && r_b4.gi_metrics.axial_continuity_01 > 0.75f,
          "Bristol 4.0 axial continuity must strongly exceed Bristol 1.0");
  require(r_b1.gi_metrics.water_fraction_01 + 0.15f < r_b4.gi_metrics.water_fraction_01 &&
          r_b4.gi_metrics.water_fraction_01 + 0.15f < r_b7.gi_metrics.water_fraction_01,
          "Bristol water fraction must rise substantially 1 -> 4 -> 7");
  require(r_b1.gi_metrics.fluidity_index_01 < 0.15f &&
          r_b4.gi_metrics.fluidity_index_01 > 0.30f && r_b4.gi_metrics.fluidity_index_01 < 0.55f &&
          r_b7.gi_metrics.fluidity_index_01 > 0.90f,
          "Bristol fluidity index must separate 1.0 vs 4.0 vs 7.0 clearly");
  require(r_b1.gi_metrics.viscosity_pa_s > 500.0f && r_b7.gi_metrics.viscosity_pa_s < 1.0f,
          "Bristol viscosity must span hard solid (>500 Pa*s) to watery diarrhea (<1 Pa*s)");
  require(r_b7.gi_metrics.surface_levelness_01 > 0.70f &&
          r_b7.gi_metrics.surface_levelness_01 > r_b1.gi_metrics.surface_levelness_01 + 0.35f,
          "Bristol 7.0 watery slurry must exhibit strong gravity-leveled free surface vs Bristol 1.0 pellets");
  require(r_b7.total_vertices == r_b7_repeat.total_vertices &&
          std::fabs(r_b7.gi_metrics.colonic_content_volume_ml - r_b7_repeat.gi_metrics.colonic_content_volume_ml) < 1e-4f &&
          std::fabs(r_b7.gi_metrics.colonic_centroid_m[1] - r_b7_repeat.gi_metrics.colonic_centroid_m[1]) < 1e-6f,
          "Bristol luminal synthesis must be deterministic across repeated multi-threaded runs");

  // ---------------------------------------------------------------------------------------------
  // 3. Integrated whole-body assembly & edition guard verification across all cavity systems!
  // ---------------------------------------------------------------------------------------------
  bs::anatomy::ProceduralSkeleton full_sk{};
  full_sk.parts.push_back(stomach);
  full_sk.parts.push_back(bladder);
  full_sk.parts.push_back(make_ellipsoid_mesh(
      "Organ_Gallbladder", bs::anatomy::BoneMaterialKind::GallbladderWall,
      {-0.055f, 0.205f, 0.042f}, 0.018f, 0.032f, 0.018f, 18, 28));
  full_sk.parts.push_back(make_colon_mesh());
  full_sk.parts.push_back(make_small_intestine_mesh());
  full_sk.parts.push_back(make_bilateral_sinus_mesh());
  full_sk.parts.push_back(make_ellipsoid_mesh(
      "Oral_Cavity", bs::anatomy::BoneMaterialKind::OralPalateGingiva,
      {0.0f, 0.560f, 0.068f}, 0.024f, 0.015f, 0.028f, 18, 24));
  full_sk.parts.push_back(make_ellipsoid_mesh(
      "Vascular_Arteries", bs::anatomy::BoneMaterialKind::SystemicArtery,
      {0.0f, 0.220f, -0.020f}, 0.014f, 0.140f, 0.014f, 16, 20));
  full_sk.parts.push_back(make_ellipsoid_mesh(
      "Vascular_Veins", bs::anatomy::BoneMaterialKind::SystemicVein,
      {-0.024f, 0.220f, -0.018f}, 0.016f, 0.140f, 0.016f, 16, 20));
  full_sk.parts.push_back(make_ellipsoid_mesh(
      "Lymph_ThoracicDuctCentral", bs::anatomy::BoneMaterialKind::LymphaticVessel,
      {0.008f, 0.240f, -0.030f}, 0.006f, 0.110f, 0.006f, 14, 16));
  full_sk.parts.push_back(make_vaginal_canal_mesh());

  bs::anatomy::CavityFluidSpec sp_all{};
  sp_all.gravity_dir = {0.0f, -1.0f, 0.0f};
  sp_all.gastric_fill_01 = 0.45f;
  sp_all.gastric_ph = 2.2f;
  sp_all.bladder_fill_01 = 0.60f;
  sp_all.urine_osmolarity_mosm_kg = 720.0f;
  sp_all.gallbladder_fill_01 = 0.70f;
  sp_all.bristol_scale_1to7 = 4.0f;
  sp_all.rhinitis_01 = 0.65f;
  sp_all.oral_hydration_01 = 0.85f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  sp_all.arousal_01 = 0.65f;
  sp_all.menstrual_01 = 0.20f;
#endif

  bs::anatomy::CavityFluidOptions opt_all{};
  opt_all.emit_vascular_luminal_plugs = true;

  const auto rep_all = bs::anatomy::attach_biofluid_cavities_to_skeleton(full_sk, genome, sp_all, opt_all);
  const auto rep_audit = bs::anatomy::audit_biofluid_cavities(full_sk);

  std::printf("  [Integrated] layers=%zu verts=%zu tris=%zu total_fluid=%.1f mL max_poke=%.4f mm "
              "blood_lum=%.1f mL chyle_lum=%.1f mL\n",
              rep_all.total_biofluid_layers, rep_all.total_vertices, rep_all.total_triangles,
              rep_all.total_fluid_volume_ml, rep_all.max_poke_mm,
              rep_all.vascular_lymphatic.total_blood_lumen_volume_ml,
              rep_all.vascular_lymphatic.lymph_chyle_lumen_volume_ml);

  require(rep_all.valid && rep_audit.valid, "integrated biofluid attachment and audit must be valid");
  require(rep_all.total_non_finite_verts == 0u && rep_audit.total_non_finite_verts == 0u, "zero NaN vertices");
  require(rep_all.max_poke_mm <= 0.05f, "integrated max wall poke must be <= 0.05 mm");
  require(rep_all.worst_volume_error_pct < 2.5f, "integrated volume conservation error must be < 2.5%");
  require(rep_all.vascular_lymphatic.total_blood_lumen_volume_ml > 50.0f, "vascular luminal summary must report blood volume");
  require(rep_all.vascular_lymphatic.lymph_chyle_lumen_volume_ml > 1.0f, "lymphatic luminal summary must report chyle volume");
  require(rep_all.vascular_lymphatic.plugs_emitted, "optional vascular/lymphatic luminal plugs must be emitted");

  auto has_layer = [&](const char* nm) -> bool {
    for (const auto& p : full_sk.parts) {
      if (p.name == nm && !p.indices.empty()) return true;
    }
    return false;
  };
  require(has_layer("BioFluid_Gastric"), "BioFluid_Gastric layer required");
  require(has_layer("BioFluid_GastricAirBubble"), "BioFluid_GastricAirBubble layer required");
  require(has_layer("BioFluid_BladderUrine"), "BioFluid_BladderUrine layer required");
  require(has_layer("BioFluid_Bile"), "BioFluid_Bile layer required");
  require(has_layer("BioFluid_IntestinalContent"), "BioFluid_IntestinalContent layer required");
  require(has_layer("BioFluid_OralSaliva"), "BioFluid_OralSaliva layer required");
  require(has_layer("BioFluid_NasalMucus"), "BioFluid_NasalMucus layer required");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(has_layer("BioFluid_VaginalPool"), "FULL edition must emit BioFluid_VaginalPool");
  require(rep_all.has_vaginal_pool && rep_all.vaginal_pool_volume_ml > 1.0f, "FULL edition vaginal pool volume > 1 mL");
  require(rep_all.vestibular_overflow_drive_01 > 0.25f,
          "standing gravity must direct vaginal overflow cleanly toward vestibular introitus emitter");

  // Compare with supine gravity: fluid pools posteriorly in fornix -> introitus overflow drops to zero!
  sp_all.gravity_dir = {0.0f, 0.0f, -1.0f};
  const auto rep_sup = bs::anatomy::attach_biofluid_cavities_to_skeleton(full_sk, genome, sp_all, opt_all);
  std::printf("  [FULL VaginalPool] standing_overflow_drive=%.3f supine_overflow_drive=%.3f vol=%.2f mL\n",
              rep_all.vestibular_overflow_drive_01, rep_sup.vestibular_overflow_drive_01, rep_all.vaginal_pool_volume_ml);
  require(rep_sup.vestibular_overflow_drive_01 < 0.05f,
          "supine gravity must pool vaginal fluid in posterior fornix rather than overflowing introitus");
#else
  require(!has_layer("BioFluid_VaginalPool"), "CENSORED edition must NEVER emit BioFluid_VaginalPool");
  require(!has_layer("BioFluid_UterineMenstrualPool"), "CENSORED edition must NEVER emit BioFluid_UterineMenstrualPool");
#endif

  std::printf("[PASS] All Internal Cavity BioFluid Volumes, Gravity Menisci & Bristol GI checks passed!\n");
  return 0;
}
