// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "anatomy/skin_macro_follicle_sebum.h"
#include "core/parallel_for.h"

namespace {

using bs::anatomy::BodyVellusGeometryParams;
using bs::anatomy::BoneMaterialKind;
using bs::anatomy::DandruffSheddingInput;
using bs::anatomy::DandruffShoulderSurface;
using bs::anatomy::DandruffType;
using bs::anatomy::FlakeAttachmentState;
using bs::anatomy::HairFollicleKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::anatomy::SebumTransferProbe;
using bs::anatomy::SkinAnatomyRegion;
using bs::anatomy::SkinMacroBuildConfig;
using bs::anatomy::SkinMacroFollicleSebumSystem;
using bs::anatomy::audit_skin_macro_mesh;
using bs::anatomy::evaluate_regional_sebaceous_density_cm2;
using bs::anatomy::make_sebum_probe_from_biofluid_probe;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] skin_macro_follicle_sebum_test: %s\n", msg);
    std::exit(1);
  }
}

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
V3 make_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }

// Appends a clean, outward-facing planar skin patch to `mesh` and tags every vertex with `region`.
void append_skin_patch(
    ProceduralBoneMesh& mesh,
    std::vector<SkinAnatomyRegion>& regions,
    SkinAnatomyRegion region,
    uint8_t joint_id,
    const std::array<float, 3>& center,
    float width_x_m,
    float height_y_m,
    int nx,
    int ny) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  for (int j = 0; j <= ny; ++j) {
    const float v = (static_cast<float>(j) / static_cast<float>(ny)) - 0.5f;
    for (int i = 0; i <= nx; ++i) {
      const float u = (static_cast<float>(i) / static_cast<float>(nx)) - 0.5f;
      mesh.positions.push_back(center[0] + u * width_x_m);
      mesh.positions.push_back(center[1] + v * height_y_m);
      mesh.positions.push_back(center[2]);
      mesh.normals.push_back(0.0f);
      mesh.normals.push_back(0.0f);
      mesh.normals.push_back(1.0f);
      mesh.vertex_joint_id.push_back(joint_id);
      mesh.vertex_joint_id_b.push_back(joint_id);
      mesh.vertex_joint_w_a.push_back(1.0f);
      regions.push_back(region);
    }
  }
  const uint32_t stride = static_cast<uint32_t>(nx + 1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t v00 = base + static_cast<uint32_t>(j) * stride + static_cast<uint32_t>(i);
      const uint32_t v10 = v00 + 1u;
      const uint32_t v01 = v00 + stride;
      const uint32_t v11 = v01 + 1u;
      mesh.indices.push_back(v00);
      mesh.indices.push_back(v10);
      mesh.indices.push_back(v11);
      mesh.indices.push_back(v00);
      mesh.indices.push_back(v11);
      mesh.indices.push_back(v01);
    }
  }
}

// Appends a realistic upper cranial scalp dome (radius ~0.090 m, centered at y = 1.63 m).
void append_scalp_dome(
    ProceduralBoneMesh& mesh,
    std::vector<SkinAnatomyRegion>& regions,
    const std::array<float, 3>& center,
    float radius_m,
    int n_rings,
    int n_seg) {
  const uint32_t top_id = static_cast<uint32_t>(mesh.positions.size() / 3u);
  mesh.positions.push_back(center[0]);
  mesh.positions.push_back(center[1] + radius_m);
  mesh.positions.push_back(center[2]);
  mesh.normals.push_back(0.0f);
  mesh.normals.push_back(1.0f);
  mesh.normals.push_back(0.0f);
  mesh.vertex_joint_id.push_back(4u);
  mesh.vertex_joint_id_b.push_back(4u);
  mesh.vertex_joint_w_a.push_back(1.0f);
  regions.push_back(SkinAnatomyRegion::Scalp);

  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  for (int r = 1; r <= n_rings; ++r) {
    const float th = (0.46f * kPi * static_cast<float>(r)) / static_cast<float>(n_rings);
    const float st = std::sin(th);
    const float ct = std::cos(th);
    for (int s = 0; s < n_seg; ++s) {
      const float ph = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(n_seg);
      const float nx = st * std::cos(ph);
      const float ny = ct;
      const float nz = st * std::sin(ph);
      mesh.positions.push_back(center[0] + radius_m * nx);
      mesh.positions.push_back(center[1] + radius_m * ny);
      mesh.positions.push_back(center[2] + radius_m * nz);
      mesh.normals.push_back(nx);
      mesh.normals.push_back(ny);
      mesh.normals.push_back(nz);
      mesh.vertex_joint_id.push_back(4u);
      mesh.vertex_joint_id_b.push_back(4u);
      mesh.vertex_joint_w_a.push_back(1.0f);
      regions.push_back(SkinAnatomyRegion::Scalp);
    }
  }

  const uint32_t ns = static_cast<uint32_t>(n_seg);
  for (uint32_t s = 0u; s < ns; ++s) {
    const uint32_t sn = (s + 1u) % ns;
    mesh.indices.push_back(top_id);
    mesh.indices.push_back(base + sn);
    mesh.indices.push_back(base + s);
  }
  for (int r = 0; r < n_rings - 1; ++r) {
    const uint32_t rA = base + static_cast<uint32_t>(r) * ns;
    const uint32_t rB = base + static_cast<uint32_t>(r + 1) * ns;
    for (uint32_t s = 0u; s < ns; ++s) {
      const uint32_t sn = (s + 1u) % ns;
      mesh.indices.push_back(rA + s);
      mesh.indices.push_back(rA + sn);
      mesh.indices.push_back(rB + sn);
      mesh.indices.push_back(rA + s);
      mesh.indices.push_back(rB + sn);
      mesh.indices.push_back(rB + s);
    }
  }
}

void test_1_follicle_bulb_anatomy_and_3d_goosebumps() {
  std::printf("[Test 1] Hair follicle bulb sub-dermal anatomy & 3D piloerection (goosebumps)...\n");

  ProceduralBoneMesh skin{};
  skin.name = "Skin_MacroTestPatch";
  skin.material = BoneMaterialKind::HumanSkin;
  std::vector<SkinAnatomyRegion> regions;

  // Fine 0.8 mm forearm skin grid (so 1.2 mm goosebump papules are directly resolved in 3D vertices!)
  append_skin_patch(skin, regions, SkinAnatomyRegion::Forearm, 10u, {0.22f, 0.96f, 0.04f}, 0.024f, 0.024f, 30, 30);
  // Scalp patch for deep terminal bulbs + cheek & nose patches for shallow vellus bulbs & filaments.
  append_skin_patch(skin, regions, SkinAnatomyRegion::Scalp, 4u, {0.0f, 1.70f, -0.02f}, 0.030f, 0.030f, 10, 10);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Cheek, 4u, {0.05f, 1.56f, 0.08f}, 0.024f, 0.024f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Nose, 4u, {0.0f, 1.58f, 0.11f}, 0.016f, 0.016f, 6, 6);

  SkinMacroBuildConfig cfg{};
  cfg.age_years = 29.0f;
  cfg.sex = bs::BiologicalSex::Male;
  cfg.max_follicles = 320u;
  cfg.follicle_density_scale = 0.25f;
  cfg.include_terminal_follicles = true;
  cfg.include_vellus_follicles = true;
  cfg.enable_tzone_sebaceous_filaments = true;
  cfg.initial_piloerection_01 = 0.0f;

  SkinMacroFollicleSebumSystem sys;
  sys.initialize_on_skin_mesh(skin, regions, cfg);
  require(!sys.follicles().empty(), "follicles must be generated");

  size_t term_cnt = 0u;
  size_t vellus_cnt = 0u;
  size_t nose_plug_cnt = 0u;
  float min_term_depth_mm = 1e9f;
  float max_term_depth_mm = 0.0f;
  float max_vellus_depth_mm = 0.0f;

  for (const auto& f : sys.follicles()) {
    const V3 ost = make_v3(f.ostium_pos);
    const V3 bulb = make_v3(f.bulb_center);
    const V3 pap = make_v3(f.dermal_papilla_pos);
    const V3 nrm = make_v3(f.surface_normal);
    const float perp_depth_mm = dot3(sub3(ost, bulb), nrm) * 1000.0f;
    const float papilla_depth_mm = dot3(sub3(ost, pap), nrm) * 1000.0f;

    require(perp_depth_mm > 0.0f, "hair bulb must sit sub-dermally below ostium");
    require(papilla_depth_mm > perp_depth_mm, "dermal papilla must sit at base of hair bulb");
    require(f.ostium_diameter_mm >= 0.08f && f.ostium_diameter_mm <= 0.28f,
            "follicular ostium diameter in [0.08, 0.28] mm");

    if (f.kind == HairFollicleKind::Terminal) {
      ++term_cnt;
      min_term_depth_mm = std::min(min_term_depth_mm, perp_depth_mm);
      max_term_depth_mm = std::max(max_term_depth_mm, perp_depth_mm);
      require(perp_depth_mm >= 2.0f && perp_depth_mm <= 4.5f,
              "terminal hair bulb depth must lie within [2.0, 4.5] mm");
    } else if (f.kind == HairFollicleKind::Vellus) {
      ++vellus_cnt;
      max_vellus_depth_mm = std::max(max_vellus_depth_mm, perp_depth_mm);
      require(perp_depth_mm >= 0.38f && perp_depth_mm < 1.0f,
              "vellus hair bulb depth must be shallower (< 1.0 mm)");
    }
    if (f.region == SkinAnatomyRegion::Nose && f.sebaceous_filament_plug_01 > 0.20f) {
      ++nose_plug_cnt;
    }
  }
  require(term_cnt > 10u, "must have terminal follicles");
  require(vellus_cnt > 10u, "must have vellus follicles");
  require(nose_plug_cnt > 0u, "nose T-zone ostia should carry sebaceous filament micro-plugs");

  // Measure resting emergence angles directly from emitted HairCurveSegs at piloerection = 0.
  ProceduralBoneMesh skin_rest = skin;
  sys.set_piloerection(0.0f);
  sys.apply_piloerection_and_ostia_relief(skin_rest);
  const ProceduralBoneMesh strands_rest = sys.build_macro_vellus_and_follicle_strands({}, true, false);

  std::vector<float> rest_angles_deg;
  rest_angles_deg.reserve(sys.follicles().size());
  {
    size_t seg_cursor = 0u;
    for (const auto& f : sys.follicles()) {
      const size_t n_seg = (f.kind == HairFollicleKind::Vellus) ? 3u : 4u;
      require(seg_cursor < strands_rest.hair_curves.size(), "curve segment alignment at rest");
      const auto& seg0 = strands_rest.hair_curves[seg_cursor];
      const V3 dir = sub3(make_v3(seg0.p1), make_v3(seg0.p0));
      const float sin_a = std::clamp(dot3(dir, make_v3(f.surface_normal)) / std::max(1e-9f, len3(dir)), -1.0f, 1.0f);
      const float ang = std::asin(sin_a) * kRadToDeg;
      require(ang >= 24.5f && ang <= 36.0f, "resting shaft angle in ~25..35 deg");
      rest_angles_deg.push_back(ang);
      seg_cursor += n_seg;
    }
  }

  // Trigger piloerection reflex: 0 -> 1.
  ProceduralBoneMesh skin_goose = skin;
  sys.set_piloerection(1.0f);
  sys.apply_piloerection_and_ostia_relief(skin_goose);
  const ProceduralBoneMesh strands_erect = sys.build_macro_vellus_and_follicle_strands({}, true, false);

  // Verify 3D skin papule elevation (+0.30..0.85 mm) on forearm vertices hosting follicles.
  float max_papule_lift_mm = 0.0f;
  float min_host_lift_mm = 1e9f;
  size_t forearm_hosts = 0u;
  for (const auto& f : sys.follicles()) {
    if (f.region != SkinAnatomyRegion::Forearm) continue;
    ++forearm_hosts;
    const uint32_t vi = f.host_vertex;
    const V3 p_rest{skin_rest.positions[vi * 3u], skin_rest.positions[vi * 3u + 1u], skin_rest.positions[vi * 3u + 2u]};
    const V3 p_goos{skin_goose.positions[vi * 3u], skin_goose.positions[vi * 3u + 1u], skin_goose.positions[vi * 3u + 2u]};
    const V3 p_orig{skin.positions[vi * 3u], skin.positions[vi * 3u + 1u], skin.positions[vi * 3u + 2u]};
    const V3 n0 = make_v3(f.surface_normal);
    const float lift_above_orig_mm = dot3(sub3(p_goos, p_orig), n0) * 1000.0f;
    const float delta_vs_rest_mm = dot3(sub3(p_goos, p_rest), n0) * 1000.0f;
    max_papule_lift_mm = std::max(max_papule_lift_mm, lift_above_orig_mm);
    min_host_lift_mm = std::min(min_host_lift_mm, lift_above_orig_mm);
    require(delta_vs_rest_mm >= 0.30f && delta_vs_rest_mm <= 0.95f,
            "3D goosebump papule lift from piloerection 0->1 must lie in physiological range");
    require(f.active_papule_height_mm >= 0.30f && f.active_papule_height_mm <= 0.85f,
            "follicle active_papule_height_mm in [0.30, 0.85] mm");
  }
  require(forearm_hosts > 0u, "forearm patch must contain follicles");
  require(min_host_lift_mm >= 0.30f && max_papule_lift_mm <= 0.85f,
          "real 3D forearm skin papule elevation within [0.30, 0.85] mm");

  // Verify emerging shaft erection increases by >= +25 deg into ~65..78 deg!
  float min_angle_delta = 1e9f;
  float mean_angle_delta = 0.0f;
  {
    size_t seg_cursor = 0u;
    for (size_t fi = 0u; fi < sys.follicles().size(); ++fi) {
      const auto& f = sys.follicles()[fi];
      const size_t n_seg = (f.kind == HairFollicleKind::Vellus) ? 3u : 4u;
      const auto& seg0 = strands_erect.hair_curves[seg_cursor];
      const V3 dir = sub3(make_v3(seg0.p1), make_v3(seg0.p0));
      const float sin_a = std::clamp(dot3(dir, make_v3(f.surface_normal)) / std::max(1e-9f, len3(dir)), -1.0f, 1.0f);
      const float ang = std::asin(sin_a) * kRadToDeg;
      require(ang >= 65.0f && ang <= 78.5f, "erect shaft emergence angle in ~65..78 deg");
      const float delta = ang - rest_angles_deg[fi];
      min_angle_delta = std::min(min_angle_delta, delta);
      mean_angle_delta += delta;
      seg_cursor += n_seg;
    }
    mean_angle_delta /= static_cast<float>(sys.follicles().size());
  }
  require(min_angle_delta >= 25.0f, "piloerection must erect emerging hair shafts by >= +25 deg");

  // Verify Skin_HairFollicleBulbs, Skin_FollicularOstiaRelief, and deformed skin mesh integrity.
  const auto bulbs_mesh = sys.build_follicle_bulbs_mesh(true);
  const auto relief_mesh = sys.build_ostia_and_goosebump_relief_mesh();
  const auto bulbs_audit = audit_skin_macro_mesh(bulbs_mesh);
  const auto relief_audit = audit_skin_macro_mesh(relief_mesh);
  const auto goose_audit = audit_skin_macro_mesh(skin_goose);
  require(bulbs_mesh.name == "Skin_HairFollicleBulbs" && bulbs_audit.valid && bulbs_audit.triangle_count > 1000u,
          "Skin_HairFollicleBulbs mesh integrity");
  require(relief_mesh.name == "Skin_FollicularOstiaRelief" && relief_audit.valid && relief_audit.triangle_count > 100u,
          "Skin_FollicularOstiaRelief mesh integrity");
  require(goose_audit.valid, "piloerected skin mesh normals & positions integrity");

  std::printf("  PASS: term_depth=[%.2f..%.2f]mm vellus_max=%.2fmm papule_lift=[%.2f..%.2f]mm angle_delta=+%.1f deg bulbs_tris=%zu\n",
              min_term_depth_mm, max_term_depth_mm, max_vellus_depth_mm,
              min_host_lift_mm, max_papule_lift_mm, mean_angle_delta, bulbs_audit.triangle_count);
}

void test_2_physical_sebum_hydrophobicity_wicking_blotting_and_wash() {
  std::printf("[Test 2] Physical sebum secretion, regional gradient, hydrophobicity, wicking, blotting & wash...\n");

  // Verify regional gland density taxonomy directly.
  const float d_nose = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Nose, 0.5f);
  const float d_forehead = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Forehead, 0.5f);
  const float d_scalp = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Scalp, 0.5f);
  const float d_chest = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::UpperChest, 0.5f);
  const float d_cheek = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Cheek, 0.5f);
  const float d_forearm = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Forearm, 0.5f);
  const float d_palm = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Palm, 0.5f);
  const float d_sole = evaluate_regional_sebaceous_density_cm2(SkinAnatomyRegion::Sole, 0.5f);
  require(d_nose >= 450.0f && d_nose <= 900.0f, "nose density in 450..900");
  require(d_forehead >= 450.0f && d_forehead <= 900.0f, "forehead density in 450..900");
  require(d_scalp >= 400.0f && d_scalp <= 700.0f, "scalp density in 400..700");
  require(d_chest >= 200.0f && d_chest <= 400.0f, "chest density in 200..400");
  require(d_cheek >= 150.0f && d_cheek <= 300.0f, "cheek density in 150..300");
  require(d_forearm >= 40.0f && d_forearm <= 100.0f, "forearm density in 40..100");
  require(d_palm == 0.0f && d_sole == 0.0f, "palms and soles strictly 0 sebaceous glands");

  // Build multi-region patches separated in space so contact probes isolate forehead cleanly.
  ProceduralBoneMesh skin{};
  skin.name = "Skin_RegionalSebumTest";
  std::vector<SkinAnatomyRegion> regions;
  append_skin_patch(skin, regions, SkinAnatomyRegion::Forehead, 4u, {0.00f, 1.62f, 0.10f}, 0.050f, 0.040f, 12, 10);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Nose, 4u, {0.12f, 1.58f, 0.10f}, 0.030f, 0.030f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Scalp, 4u, {0.00f, 1.72f, -0.04f}, 0.060f, 0.060f, 10, 10);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Forearm, 10u, {0.30f, 0.96f, 0.04f}, 0.050f, 0.050f, 10, 10);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Palm, 12u, {0.42f, 0.80f, 0.04f}, 0.050f, 0.050f, 10, 10);

  SkinMacroBuildConfig cfg{};
  cfg.age_years = 26.0f;
  cfg.initial_hours_since_wash = 0.0f;
  cfg.max_follicles = 200u;

  SkinMacroFollicleSebumSystem sys;
  sys.initialize_on_skin_mesh(skin, regions, cfg);

  // Freshly washed baseline: low mass, matte roughness, hydrophilic ~54 deg water contact angle.
  const auto fh_0h = sys.summarize_sebum_region(SkinAnatomyRegion::Forehead);
  require(fh_0h.mean_mass_ug_cm2 < 1.0f, "initial washed forehead mass ~0 ug/cm^2");
  require(std::fabs(fh_0h.mean_contact_angle_deg - 54.0f) < 1.0f, "washed contact angle ~54 deg");
  require(fh_0h.mean_roughness >= 0.43f, "washed skin matte roughness ~0.44");

  bs::physics::BioFluidSurfaceMesh bf_surf{};
  sys.couple_hydrophobicity_to_biofluid_surface(bf_surf);
  const float washed_wettability = bf_surf.wettability_01;

  // Check rapid 3h rebound then full 24h replenishment.
  sys.fast_forward_sebum_hours(3.0f, 33.5f, 26.0f, 1.0f);
  const auto fh_3h = sys.summarize_sebum_region(SkinAnatomyRegion::Forehead);
  sys.fast_forward_sebum_hours(21.0f, 33.5f, 26.0f, 1.0f);

  const auto fh_24h = sys.summarize_sebum_region(SkinAnatomyRegion::Forehead);
  const auto nose_24h = sys.summarize_sebum_region(SkinAnatomyRegion::Nose);
  const auto arm_24h = sys.summarize_sebum_region(SkinAnatomyRegion::Forearm);
  const auto palm_24h = sys.summarize_sebum_region(SkinAnatomyRegion::Palm);

  require(fh_3h.mean_mass_ug_cm2 > fh_24h.mean_mass_ug_cm2 * 0.40f,
          "rapid initial 3h sebaceous rebound should exceed 40% of 24h level");
  require(fh_24h.mean_mass_ug_cm2 > 140.0f && nose_24h.mean_mass_ug_cm2 > 140.0f,
          "24h forehead and nose sebum must exceed 140 ug/cm^2");
  require(arm_24h.mean_mass_ug_cm2 > 5.0f && arm_24h.mean_mass_ug_cm2 < 45.0f,
          "24h forearm sebum must stay below 45 ug/cm^2");
  require(palm_24h.mean_mass_ug_cm2 == 0.0f && palm_24h.total_mass_ug == 0.0,
          "palm must strictly remain 0.0 ug/cm^2");
  require(nose_24h.mean_mass_ug_cm2 > fh_24h.mean_mass_ug_cm2 &&
              fh_24h.mean_mass_ug_cm2 > arm_24h.mean_mass_ug_cm2 &&
              arm_24h.mean_mass_ug_cm2 > palm_24h.mean_mass_ug_cm2,
          "strict T-zone >> forearm >> palm sebum gradient");

  // Physical film thickness SI check: mass / (915 * 0.1) in [0.15, 4.5] um & optical roughness drop.
  const float expected_fh_um = fh_24h.mean_mass_ug_cm2 / (sys.sebum_field().rho_sebum_kg_m3 * 0.1f);
  require(std::fabs(fh_24h.mean_thickness_um - expected_fh_um) < 0.02f, "SI film thickness = mass / rho");
  require(fh_24h.mean_thickness_um >= 1.5f && fh_24h.mean_thickness_um <= 4.5f, "24h forehead film thickness in um");
  require(fh_24h.mean_roughness < 0.21f, "oily forehead specular roughness drops toward 0.14..0.20");
  require(fh_24h.mean_contact_angle_deg >= 86.0f && fh_24h.mean_contact_angle_deg <= 94.0f,
          "24h oily forehead water contact angle rises from ~54 deg to ~88 deg");
  require(std::fabs(sys.sebum_field().vertices[0].ior - 1.47f) < 1e-4f, "sebum film IOR == 1.47");
  require(std::fabs(sys.sebum_field().vertices[0].fresnel_f0 - 0.0362f) < 0.001f, "sebum film F0 ~ 0.036");

  // Hydrophobicity coupling into BioFluidSolver lowers surface wettability for oily skin.
  sys.couple_hydrophobicity_to_biofluid_surface(bf_surf);
  require(bf_surf.wettability_01 < washed_wettability - 0.10f,
          "oily sebum film must reduce BioFluidSurfaceMesh wettability_01");

  // Verify age 60-95y attenuation and strict adult age clamping [18..95].
  SkinMacroFollicleSebumSystem sys_senior;
  sys_senior.initialize_on_skin_mesh(skin, regions, cfg);
  sys_senior.fast_forward_sebum_hours(24.0f, 33.5f, 88.0f, 1.0f);
  const auto fh_senior = sys_senior.summarize_sebum_region(SkinAnatomyRegion::Forehead);
  require(fh_senior.mean_mass_ug_cm2 < fh_24h.mean_mass_ug_cm2 * 0.55f,
          "geriatric 88y sebum output must be strongly attenuated vs 26y adult");

  SkinMacroFollicleSebumSystem sys_clamp_lo;
  sys_clamp_lo.initialize_on_skin_mesh(skin, regions, cfg);
  sys_clamp_lo.fast_forward_sebum_hours(24.0f, 33.5f, 5.0f, 1.0f);  // Must clamp to 18.0y!
  require(std::fabs(sys_clamp_lo.sebum_field().last_age_years - 18.0f) < 1e-4f, "age clamps to >= 18y");

  // Capillary hair-root sebum wicking over 0h -> 24h -> 72h unwashed.
  const auto g_24 = sys.compute_hair_root_greasiness(24.0f, 0.20f);
  sys.fast_forward_sebum_hours(48.0f, 33.5f, 26.0f, 1.0f);  // Now 72h total
  const auto g_72_straight = sys.compute_hair_root_greasiness(72.0f, 0.10f);
  const auto g_72_coily = sys.compute_hair_root_greasiness(72.0f, 0.90f);
  require(g_72_straight.greasiness_01 > g_24.greasiness_01 && g_24.greasiness_01 > 0.25f,
          "hair-root greasiness rises monotonically from 0 -> 24 -> 72h");
  require(g_72_straight.wicking_length_mm > 35.0f && g_72_straight.wicking_length_mm <= 60.0f,
          "72h capillary wicking reaches 35..60 mm along proximal scalp hair");
  require(g_72_straight.wicking_length_mm > g_72_coily.wicking_length_mm,
          "straight hair wicks scalp sebum further down shaft than tight coily hair");
  require(g_72_straight.evaluate_at_root_distance_mm(5.0f) > g_72_straight.evaluate_at_root_distance_mm(55.0f),
          "greasiness decays from proximal root to distal shaft");

  // Physical contact blotting / finger smudge mass conservation (< 1e-5 ug error!).
  bs::physics::BioFluidContactProbe bio_probe{};
  bio_probe.probe_id = 77u;
  bio_probe.position = {0.00f, 1.62f, 0.10f};  // Centered directly on forehead patch
  bio_probe.radius_m = 0.018f;
  SebumTransferProbe blot_probe = make_sebum_probe_from_biofluid_probe(bio_probe, 0.88f, 0.85f, 5000.0f);

  const double total_before_ug = sys.total_sebum_mass_ug() + blot_probe.oil_smudge_ug;
  const auto blot_rep = sys.apply_sebum_contact_probe(blot_probe);
  const double total_after_ug = sys.total_sebum_mass_ug() + blot_probe.oil_smudge_ug;
  const double global_err_ug = std::fabs(total_after_ug - total_before_ug);

  require(blot_rep.touched_vertices > 5u, "blotting probe must contact forehead vertices");
  require(blot_rep.removed_from_skin_ug > 100.0, "blotting probe must remove real lipid mass (ug)");
  require(blot_rep.conservation_error_ug < 1e-5 && global_err_ug < 1e-5,
          "blotting mass conservation error must be < 1e-5 ug");
  require(blot_probe.oil_smudge_ug == blot_rep.deposited_on_probe_ug,
          "probe oil_smudge_ug records exact deposited mass");
  require(blot_probe.blotting_translucency_01 > 0.30f,
          "blotting paper translucency increases with absorbed sebum");

  // Sebum film overlay mesh integrity.
  const auto film_mesh = sys.build_sebum_film_overlay_mesh();
  const auto film_audit = audit_skin_macro_mesh(film_mesh);
  require(film_mesh.name == "Skin_SebumFilmOverlay" && film_audit.valid && film_audit.triangle_count > 100u,
          "Skin_SebumFilmOverlay mesh integrity");

  // Soap / surfactant wash strips > 85% lipid mass, restoring matte roughness & hydrophilic contact angle.
  const auto wash_rep = sys.wash_skin_surface(0.92f);
  const auto fh_washed = sys.summarize_sebum_region(SkinAnatomyRegion::Forehead);
  require(wash_rep.removed_fraction_01 > 0.85f && wash_rep.removed_fraction_01 <= 0.96f,
          "soap wash must strip 85-95% of physical lipid mass");
  require(fh_washed.mean_mass_ug_cm2 < 18.0f, "washed forehead returns to low casual sebum");
  require(fh_washed.mean_roughness > 0.37f, "soap wash restores matte skin roughness");
  require(fh_washed.mean_contact_angle_deg < 62.0f, "soap wash restores hydrophilic water contact angle");

  std::printf("  PASS: 24h fh=%.1f nose=%.1f arm=%.1f palm=%.1f ug/cm2 theta=%.1f->%.1f deg blot=%.1f ug (err=%.2e) wash=%.1f%%\n",
              fh_24h.mean_mass_ug_cm2, nose_24h.mean_mass_ug_cm2, arm_24h.mean_mass_ug_cm2, palm_24h.mean_mass_ug_cm2,
              fh_0h.mean_contact_angle_deg, fh_24h.mean_contact_angle_deg,
              blot_rep.deposited_on_probe_ug, global_err_ug, wash_rep.removed_fraction_01 * 100.0f);
}

void test_3_dandruff_flakes_dry_vs_oily_and_shedding_physics() {
  std::printf("[Test 3] Dandruff flakes (dry pityriasis vs oily seborrheic) & aerodynamic shedding...\n");

  ProceduralBoneMesh scalp{};
  scalp.name = "Skin_ScalpDome";
  std::vector<SkinAnatomyRegion> regions;
  append_scalp_dome(scalp, regions, {0.0f, 1.63f, 0.0f}, 0.092f, 8, 24);

  SkinMacroBuildConfig dry_cfg{};
  dry_cfg.age_years = 34.0f;
  dry_cfg.max_follicles = 220u;
  dry_cfg.initial_hours_since_wash = 0.0f;
  dry_cfg.initial_dandruff = DandruffType::DryPityriasis;
  dry_cfg.dandruff_severity_01 = 0.75f;

  SkinMacroFollicleSebumSystem dry_sys;
  dry_sys.initialize_on_skin_mesh(scalp, regions, dry_cfg);

  SkinMacroBuildConfig oily_cfg = dry_cfg;
  oily_cfg.initial_hours_since_wash = 48.0f;
  oily_cfg.initial_dandruff = DandruffType::OilySeborrheic;
  oily_cfg.dandruff_severity_01 = 0.75f;

  SkinMacroFollicleSebumSystem oily_sys;
  oily_sys.initialize_on_skin_mesh(scalp, regions, oily_cfg);

  require(!dry_sys.dandruff_flakes().empty() && !oily_sys.dandruff_flakes().empty(),
          "both dry and oily dandruff systems must seed flakes");

  double dry_span_sum = 0.0;
  double dry_thick_sum = 0.0;
  double dry_blue_sum = 0.0;
  double dry_adh_sum = 0.0;
  for (const auto& fl : dry_sys.dandruff_flakes()) {
    require(fl.major_span_mm >= 0.25f && fl.major_span_mm <= 1.40f, "dry flake span in 0.25..1.40 mm");
    require(fl.thickness_um >= 15.0f && fl.thickness_um <= 60.0f, "dry flake thickness in 15..60 um");
    require(fl.albedo_rgb[0] > 0.90f && fl.albedo_rgb[1] > 0.88f && fl.albedo_rgb[2] > 0.84f,
            "dry pityriasis flakes have crisp white-ivory albedo");
    dry_span_sum += fl.major_span_mm;
    dry_thick_sum += fl.thickness_um;
    dry_blue_sum += fl.albedo_rgb[2];
    dry_adh_sum += fl.adhesion_strength_mps2;
  }

  double oily_span_sum = 0.0;
  double oily_thick_sum = 0.0;
  double oily_blue_sum = 0.0;
  double oily_red_minus_blue_sum = 0.0;
  double oily_adh_sum = 0.0;
  for (const auto& fl : oily_sys.dandruff_flakes()) {
    require(fl.major_span_mm >= 0.80f && fl.major_span_mm <= 2.60f, "oily flake span in 0.80..2.60 mm");
    require(fl.thickness_um >= 30.0f && fl.thickness_um <= 60.0f, "oily flake thickness in 30..60 um");
    oily_span_sum += fl.major_span_mm;
    oily_thick_sum += fl.thickness_um;
    oily_blue_sum += fl.albedo_rgb[2];
    oily_red_minus_blue_sum += (fl.albedo_rgb[0] - fl.albedo_rgb[2]);
    oily_adh_sum += fl.adhesion_strength_mps2;
  }

  const double n_dry = static_cast<double>(dry_sys.dandruff_flakes().size());
  const double n_oily = static_cast<double>(oily_sys.dandruff_flakes().size());
  require((oily_span_sum / n_oily) > (dry_span_sum / n_dry) * 1.45,
          "oily seborrheic flakes must be significantly larger than dry pityriasis flakes");
  require((oily_thick_sum / n_oily) > (dry_thick_sum / n_dry) * 1.35,
          "oily seborrheic flakes must be thicker than dry flakes");
  require((oily_blue_sum / n_oily) < (dry_blue_sum / n_dry) - 0.25 &&
              (oily_red_minus_blue_sum / n_oily) > 0.30,
          "oily seborrheic flakes must have warmer yellowish albedo vs white-ivory dry flakes");
  require((oily_adh_sum / n_oily) > (dry_adh_sum / n_dry) * 2.0,
          "oily seborrheic flakes must adhere more strongly than dry flakes");

  // Apply identical head-shake + light scratching impulse to both dry and oily scalps.
  DandruffShoulderSurface shoulder{};
  shoulder.center_m = {0.0f, 1.42f, 0.0f};
  shoulder.half_width_x_m = 0.24f;
  shoulder.half_depth_z_m = 0.12f;
  shoulder.neck_exclusion_radius_m = 0.052f;
  shoulder.floor_y_m = 0.0f;

  DandruffSheddingInput shake_dry{};
  shake_dry.head_accel_mps2 = {13.0f, 0.0f, 3.0f};
  shake_dry.scratch_or_brush_impulse_mps2 = 3.0f;
  shake_dry.scalp_sebum_ug_cm2 = dry_sys.summarize_sebum_region(SkinAnatomyRegion::Scalp).mean_mass_ug_cm2;

  DandruffSheddingInput shake_oily = shake_dry;
  shake_oily.scalp_sebum_ug_cm2 = oily_sys.summarize_sebum_region(SkinAnatomyRegion::Scalp).mean_mass_ug_cm2;

  // Step 1: 0.25 s head shake -> dry flakes detach and become airborne at low-Re settling speeds.
  const auto rep_dry_mid = dry_sys.step_dandruff_shedding(0.25f, shake_dry, shoulder);
  const auto rep_oily_mid = oily_sys.step_dandruff_shedding(0.25f, shake_oily, shoulder);

  require(rep_dry_mid.detached_this_step > 20u, "dry flakes must shed readily under head shake");
  require(rep_dry_mid.airborne_count > 10u, "shed dry flakes must be airborne during descent");
  require(rep_dry_mid.mean_airborne_speed_mps >= 0.08f && rep_dry_mid.max_airborne_speed_mps <= 0.65f,
          "low-Re aerodynamic drag must regulate airborne settling speed");
  const double dry_shed_frac =
      static_cast<double>(rep_dry_mid.airborne_count + rep_dry_mid.shoulder_resting_count) / n_dry;
  const double oily_shed_frac =
      static_cast<double>(rep_oily_mid.airborne_count + rep_oily_mid.shoulder_resting_count) / n_oily;
  require(dry_shed_frac > oily_shed_frac + 0.45,
          "oily seborrheic flakes must cling far more strongly than dry flakes under same impulse");

  // Step 2: 3.0 s calm air settling -> shed dry flakes land cleanly onto clothing shoulders/collar.
  DandruffSheddingInput calm{};
  calm.scalp_sebum_ug_cm2 = shake_dry.scalp_sebum_ug_cm2;
  const auto rep_dry_landed = dry_sys.step_dandruff_shedding(3.0f, calm, shoulder);
  require(rep_dry_landed.shoulder_resting_count > 20u, "shed dry flakes must land on shoulders/collar");

  size_t on_shoulder_deck = 0u;
  for (const auto& fl : dry_sys.dandruff_flakes()) {
    if (fl.state == FlakeAttachmentState::ShoulderResting) {
      require(len3(make_v3(fl.velocity)) < 1e-6f, "resting flakes must have zero velocity");
      if (fl.position[1] >= shoulder.center_m[1] - 0.10f) ++on_shoulder_deck;
    }
  }
  require(on_shoulder_deck > 15u, "majority of landed flakes should rest on the shoulder/collar deck");

  // Strong scratching impulse eventually dislodges sticky oily seborrheic flakes as well.
  DandruffSheddingInput heavy_scratch = shake_oily;
  heavy_scratch.scratch_or_brush_impulse_mps2 = 34.0f;
  const auto rep_oily_scratch = oily_sys.step_dandruff_shedding(0.25f, heavy_scratch, shoulder);
  require(rep_oily_scratch.detached_this_step > 5u,
          "vigorous mechanical scratching should dislodge strongly adhered oily flakes");

  // Export and audit 3D polygonal lamellar flake geometry.
  const auto dry_mesh = dry_sys.build_dandruff_flakes_mesh();
  const auto oily_mesh = oily_sys.build_dandruff_flakes_mesh();
  const auto dry_audit = audit_skin_macro_mesh(dry_mesh);
  const auto oily_audit = audit_skin_macro_mesh(oily_mesh);
  require(dry_mesh.name == "Skin_DandruffFlakes" && dry_audit.valid && dry_audit.triangle_count > 300u,
          "dry Skin_DandruffFlakes mesh integrity");
  require(oily_audit.valid && oily_audit.triangle_count > 300u, "oily Skin_DandruffFlakes mesh integrity");

  std::printf("  PASS: dry_span=%.2fmm oily_span=%.2fmm dry_shed=%.0f%% oily_shed=%.0f%% landed=%zu (deck=%zu) tris=%zu\n",
              dry_span_sum / n_dry, oily_span_sum / n_oily,
              dry_shed_frac * 100.0, oily_shed_frac * 100.0,
              rep_dry_landed.shoulder_resting_count, on_shoulder_deck, dry_audit.triangle_count);
}

struct ParitySnapshot {
  double total_sebum_ug = 0.0;
  double probe_smudge_ug = 0.0;
  size_t shoulder_flakes = 0u;
  size_t bulb_verts = 0u;
  size_t bulb_tris = 0u;
  size_t flake_verts = 0u;
  size_t flake_tris = 0u;
  size_t film_verts = 0u;
  size_t vellus_verts = 0u;
  size_t vellus_curves = 0u;
  std::vector<float> bulb_pos;
  std::vector<float> vellus_pos;
  std::vector<float> skin_pos;
};

ParitySnapshot run_full_pipeline_for_parity(uint32_t thread_count) {
  ProceduralBoneMesh skin{};
  skin.name = "Skin_FullBodyMacroTest";
  std::vector<SkinAnatomyRegion> regions;
  append_scalp_dome(skin, regions, {0.0f, 1.63f, 0.0f}, 0.090f, 6, 16);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Cheek, 4u, {0.055f, 1.56f, 0.075f}, 0.032f, 0.032f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::EarHelix, 4u, {0.088f, 1.58f, 0.00f}, 0.016f, 0.028f, 6, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Neck, 3u, {0.00f, 1.46f, 0.045f}, 0.040f, 0.035f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Shoulder, 6u, {0.16f, 1.41f, 0.00f}, 0.050f, 0.040f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Forearm, 10u, {0.25f, 0.96f, 0.03f}, 0.040f, 0.060f, 10, 12);
  append_skin_patch(skin, regions, SkinAnatomyRegion::LowerBack, 1u, {0.00f, 1.05f, -0.09f}, 0.060f, 0.050f, 8, 8);
  append_skin_patch(skin, regions, SkinAnatomyRegion::Palm, 12u, {0.28f, 0.78f, 0.03f}, 0.040f, 0.040f, 6, 6);

  SkinMacroBuildConfig cfg{};
  cfg.age_years = 31.0f;
  cfg.sex = bs::BiologicalSex::Female;
  cfg.max_follicles = 420u;
  cfg.follicle_density_scale = 0.65f;
  cfg.initial_hours_since_wash = 24.0f;
  cfg.initial_piloerection_01 = 0.85f;
  cfg.initial_dandruff = DandruffType::DryPityriasis;
  cfg.dandruff_severity_01 = 0.70f;

  SkinMacroFollicleSebumSystem sys;
  sys.set_thread_count(thread_count);
  sys.initialize_on_skin_mesh(skin, regions, cfg);

  // Verify zero follicles on glabrous palm, exact vellus root anchoring, and zero skin penetration!
  for (const auto& f : sys.follicles()) {
    require(f.region != SkinAnatomyRegion::Palm && f.region != SkinAnatomyRegion::Sole,
            "zero follicles allowed on glabrous palm/sole");
  }

  ProceduralBoneMesh displaced_skin = skin;
  sys.apply_piloerection_and_ostia_relief(displaced_skin);

  SebumTransferProbe probe{};
  probe.position = {0.055f, 1.56f, 0.075f};
  probe.contact_radius_m = 0.020f;
  const auto blot_rep = sys.apply_sebum_contact_probe(probe);
  require(blot_rep.conservation_error_ug < 1e-5, "parity run blotting conservation");

  DandruffShoulderSurface shoulder{};
  shoulder.center_m = {0.0f, 1.41f, 0.0f};
  DandruffSheddingInput shake{};
  shake.head_accel_mps2 = {14.0f, 0.0f, 2.5f};
  shake.scratch_or_brush_impulse_mps2 = 3.0f;
  (void)sys.step_dandruff_shedding(0.30f, shake, shoulder);
  const auto land_rep = sys.step_dandruff_shedding(2.60f, DandruffSheddingInput{}, shoulder);

  const auto bulbs = sys.build_follicle_bulbs_mesh(true);
  const auto flakes = sys.build_dandruff_flakes_mesh();
  const auto film = sys.build_sebum_film_overlay_mesh();
  const auto vellus = sys.build_macro_vellus_and_follicle_strands(BodyVellusGeometryParams{}, false, true);

  const auto a_bulbs = audit_skin_macro_mesh(bulbs);
  const auto a_flakes = audit_skin_macro_mesh(flakes);
  const auto a_film = audit_skin_macro_mesh(film);
  const auto a_vellus = audit_skin_macro_mesh(vellus);
  const auto a_skin = audit_skin_macro_mesh(displaced_skin);
  require(a_bulbs.valid && a_flakes.valid && a_film.valid && a_vellus.valid && a_skin.valid,
          "all 5 generated macro-skin meshes must pass full integrity audit");

  // Verify vellus peach-fuzz dimensions (18..38 um), exact ostium anchoring, and zero skin penetration!
  size_t seg_idx = 0u;
  size_t checked_vellus = 0u;
  for (const auto& f : sys.follicles()) {
    if (f.kind != HairFollicleKind::Vellus) continue;
    ++checked_vellus;
    require(seg_idx + 2u < vellus.hair_curves.size(), "vellus segment count matches follicle");
    const auto& seg0 = vellus.hair_curves[seg_idx];
    const float root_err_m = len3(sub3(make_v3(seg0.p0), make_v3(f.active_ostium_pos)));
    require(root_err_m < 1e-6f, "vellus strand root must anchor exactly to follicle ostium (zero floating)");
    const float diam_um = seg0.r0 * 2.0e6f;
    require(diam_um >= 17.9f && diam_um <= 38.1f, "vellus shaft diameter strictly in 18..38 um");
    require(seg0.mat_id == static_cast<uint8_t>(BoneMaterialKind::HairVellusPeachFuzz),
            "vellus strands use HairVellusPeachFuzz material");

    const V3 ost = make_v3(f.active_ostium_pos);
    const V3 nrm = make_v3(f.surface_normal);
    for (size_t s = 0u; s < 3u; ++s) {
      const auto& seg = vellus.hair_curves[seg_idx + s];
      const float h1 = dot3(sub3(make_v3(seg.p1), ost), nrm);
      require(h1 > 0.0f, "vellus strand must have zero inward skin penetration");
    }
    seg_idx += 3u;
  }
  require(checked_vellus > 50u, "must synthesize full-body vellus peach-fuzz strands across face/neck/limbs");

  ParitySnapshot snap{};
  snap.total_sebum_ug = sys.total_sebum_mass_ug();
  snap.probe_smudge_ug = probe.oil_smudge_ug;
  snap.shoulder_flakes = land_rep.shoulder_resting_count;
  snap.bulb_verts = a_bulbs.vertex_count;
  snap.bulb_tris = a_bulbs.triangle_count;
  snap.flake_verts = a_flakes.vertex_count;
  snap.flake_tris = a_flakes.triangle_count;
  snap.film_verts = a_film.vertex_count;
  snap.vellus_verts = a_vellus.vertex_count;
  snap.vellus_curves = a_vellus.hair_curve_count;
  snap.bulb_pos = bulbs.positions;
  snap.vellus_pos = vellus.positions;
  snap.skin_pos = displaced_skin.positions;
  return snap;
}

void test_4_macro_vellus_mesh_integrity_and_1t_vs_8t_parity() {
  std::printf("[Test 4] Macro full-body vellus peach-fuzz, mesh integrity & 1T vs 8T parity (hw=%zu)...\n",
              bs::default_num_threads());

  const ParitySnapshot s1 = run_full_pipeline_for_parity(1u);
  const ParitySnapshot s8 = run_full_pipeline_for_parity(8u);

  require(s1.bulb_verts == s8.bulb_verts && s1.bulb_tris == s8.bulb_tris, "1T vs 8T bulb mesh count parity");
  require(s1.flake_verts == s8.flake_verts && s1.flake_tris == s8.flake_tris, "1T vs 8T flake mesh count parity");
  require(s1.film_verts == s8.film_verts, "1T vs 8T sebum film vertex count parity");
  require(s1.vellus_verts == s8.vellus_verts && s1.vellus_curves == s8.vellus_curves,
          "1T vs 8T vellus mesh & curve count parity");
  require(s1.shoulder_flakes == s8.shoulder_flakes, "1T vs 8T dandruff landing count parity");
  require(std::fabs(s1.total_sebum_ug - s8.total_sebum_ug) <= 1e-11, "1T vs 8T sebum mass parity");
  require(std::fabs(s1.probe_smudge_ug - s8.probe_smudge_ug) <= 1e-11, "1T vs 8T probe smudge parity");

  auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "parity buffer size match");
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
      m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
  };
  const float d_bulbs = max_abs_diff(s1.bulb_pos, s8.bulb_pos);
  const float d_vellus = max_abs_diff(s1.vellus_pos, s8.vellus_pos);
  const float d_skin = max_abs_diff(s1.skin_pos, s8.skin_pos);
  require(d_bulbs <= 1e-6f && d_vellus <= 1e-6f && d_skin <= 1e-6f, "1T vs 8T vertex coordinate parity");

  std::printf("  PASS: bulbs=%zu tris flakes=%zu tris vellus=%zu curves max_diff=%.2e (1T==8T)\n",
              s8.bulb_tris, s8.flake_tris, s8.vellus_curves,
              std::max(d_bulbs, std::max(d_vellus, d_skin)));
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Macro Skin Follicle, Piloerection, Dandruff & Physical Sebum ===\n");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("  Edition: FULL (BS_EDITION_FULL=1)\n");
#else
  std::printf("  Edition: CENSORED (BS_EDITION_FULL=0)\n");
#endif
  test_1_follicle_bulb_anatomy_and_3d_goosebumps();
  test_2_physical_sebum_hydrophobicity_wicking_blotting_and_wash();
  test_3_dandruff_flakes_dry_vs_oily_and_shedding_physics();
  test_4_macro_vellus_mesh_integrity_and_1t_vs_8t_parity();
  std::printf("=== ALL TESTS PASSED ===\n");
  return 0;
}
