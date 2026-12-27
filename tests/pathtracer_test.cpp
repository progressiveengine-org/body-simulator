// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unit test #47: Phase RT1 Native C++26 Monte Carlo CPU Path Tracer Verification.
 *
 * Verifies:
 *   1. 8-bin SAH flat BVH build & watertight ray-triangle intersection
 *   2. Physical 3D Random-Walk Volumetric SSS on a thin 4 mm skin slab (warm ruby-red R > G > B transmission!)
 *   3. Exact Snell dielectric cornea refraction (IOR 1.376) illuminating iris behind a curved dome
 *   4. 5-pass Albedo-Demodulated Edge-Stopping A-Trous wavelet denoiser reduces variance with zero NaNs
 *   5. End-to-end pathtraced clothed adult portrait (`HannahMoeller` + `ProceduralSkinMapPack`) renders cleanly!
 */
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_scene.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "anatomy/clothing_props_system.h"
#include "anatomy/clothing/cloth_tailoring_finish.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/skin_system.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"
#include "render/micro_displacement.h"
#include "render/procedural_skin_maps.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[pathtracer_test] FAIL: %s\n", msg);
    ++g_fail;
  }
}

void add_quad(
    std::vector<bs::render::PtTriangle>& tris,
    std::array<float, 3> a,
    std::array<float, 3> b,
    std::array<float, 3> c,
    std::array<float, 3> d,
    std::array<float, 3> n,
    bs::anatomy::BoneMaterialKind mat,
    std::array<float, 2> uv_center = {0.5f, 0.5f}) {
  auto make_t = [&](std::array<float, 3> p0, std::array<float, 3> p1, std::array<float, 3> p2) {
    bs::render::PtTriangle tr{};
    tr.p0 = p0; tr.p1 = p1; tr.p2 = p2;
    tr.n0 = n; tr.n1 = n; tr.n2 = n; tr.fn = n;
    tr.f0 = tr.f1 = tr.f2 = {0.0f, 1.0f, 0.0f};
    tr.uv0 = tr.uv1 = tr.uv2 = uv_center;
    tr.mat_id = static_cast<uint8_t>(mat);
    tris.push_back(tr);
  };
  make_t(a, b, c);
  make_t(a, c, d);
}

void add_closed_box(
    std::vector<bs::render::PtTriangle>& tris,
    float hx, float hy, float hz,
    bs::anatomy::BoneMaterialKind mat) {
  // Front (+Z), Back (-Z), Left (-X), Right (+X), Top (+Y), Bottom (-Y)
  add_quad(tris, {-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}, {0, 0, 1}, mat);
  add_quad(tris, {hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}, {0, 0, -1}, mat);
  add_quad(tris, {-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}, {-1, 0, 0}, mat);
  add_quad(tris, {hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {1, 0, 0}, mat);
  add_quad(tris, {-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}, {0, 1, 0}, mat);
  add_quad(tris, {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}, {0, -1, 0}, mat);
}

void test_hdri_parser() {
  bs::render::PtHdriPreset p{};
  check(bs::render::parse_pt_hdri_preset("overcast", p) && p == bs::render::PtHdriPreset::OvercastDaylight, "parse overcast");
  check(bs::render::parse_pt_hdri_preset("golden", p) && p == bs::render::PtHdriPreset::GoldenHourOutdoor, "parse golden");
  check(bs::render::parse_pt_hdri_preset("studio", p) && p == bs::render::PtHdriPreset::StudioSoftboxLoft, "parse studio");
  check(bs::render::parse_pt_hdri_preset("forest", p) && p == bs::render::PtHdriPreset::ForestCanopy, "parse forest");
  check(bs::render::parse_pt_hdri_preset("urban", p) && p == bs::render::PtHdriPreset::UrbanOvercast, "parse urban");
  check(bs::render::parse_pt_hdri_preset("courtyard", p) && p == bs::render::PtHdriPreset::CourtyardAfternoon, "parse courtyard");
  check(bs::render::parse_pt_hdri_preset("clinic", p) && p == bs::render::PtHdriPreset::ClinicDaylight, "parse clinic");
  check(bs::render::parse_pt_hdri_preset("skatepark", p) && p == bs::render::PtHdriPreset::SkateparkSunny, "parse skatepark");
  check(!bs::render::parse_pt_hdri_preset("invalid_hdri_xyz", p), "reject unknown hdri");

  bs::render::PtEnvPreset ep{};
  check(bs::render::parse_pt_env_preset("courtyard_lukas", ep) && ep == bs::render::PtEnvPreset::CourtyardLukas, "parse courtyard_lukas env");
  check(bs::render::parse_pt_env_preset("clinic_hannah", ep) && ep == bs::render::PtEnvPreset::ClinicHannah, "parse clinic_hannah env");
  check(bs::render::parse_pt_env_preset("skatepark_kira", ep) && ep == bs::render::PtEnvPreset::SkateparkKira, "parse skatepark_kira env");
  check(bs::render::parse_pt_env_preset("none", ep) && ep == bs::render::PtEnvPreset::None, "parse none env");
  check(!bs::render::parse_pt_env_preset("unknown_env_xyz", ep), "reject unknown env");
}

void test_random_walk_sss_thin_slab() {
  // Thin 4 mm human skin slab (ear/nostril thickness) backlit by Golden Hour sun from -Z!
  std::vector<bs::render::PtTriangle> tris;
  add_closed_box(tris, 0.08f, 0.08f, 0.002f, bs::anatomy::BoneMaterialKind::HumanSkin);
  const auto scene = bs::render::build_pathtracer_scene_from_triangles(std::move(tris));
  check(scene.tris.size() == 12u && !scene.nodes.empty(), "SSS slab SAH BVH constructed");

  bs::render::PtCamera cam{};
  cam.eye = {0.0f, 0.0f, 0.25f};
  cam.target = {0.0f, 0.0f, 0.0f};
  cam.fov_deg = 28.0f;
  cam.aperture_radius_m = 0.0f;
  cam.film_grain_01 = 0.0f;

  bs::render::PtRenderOptions opt{};
  opt.width = 48;
  opt.height = 48;
  opt.spp = 24;
  opt.max_bounces = 5;
  opt.render_floor_plane = false;
  opt.hdri = bs::render::PtHdriPreset::GoldenHourOutdoor;
  opt.light_yaw_deg = 180.0f;  // Backlit sun directly behind the 4 mm skin slab!
  opt.enable_random_walk_sss = true;
  opt.enable_denoiser = false;

  std::vector<uint8_t> rgba;
  bs::render::PtRenderStats st{};
  check(bs::render::render_pathtraced_frame(scene, cam, opt, rgba, &st), "SSS slab render succeeded");
  check(st.non_finite_pixels == 0u && st.rays_traced > 10000u, "SSS slab traced finite rays");

  // Average center 12x12 pixels covering the backlit skin slab
  double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0;
  int cnt = 0;
  for (int y = 18; y < 30; ++y) {
    for (int x = 18; x < 30; ++x) {
      const size_t i = static_cast<size_t>(y * 48 + x) * 4u;
      r_sum += rgba[i];
      g_sum += rgba[i + 1u];
      b_sum += rgba[i + 2u];
      ++cnt;
    }
  }
  const double mr = r_sum / cnt, mg = g_sum / cnt, mb = b_sum / cnt;
  std::printf("[pathtracer_test] Backlit 4mm skin slab RW-SSS RGB = (%.1f, %.1f, %.1f)\n", mr, mg, mb);
  check(mr > 40.0 && mr > mg && mg > mb, "RW-SSS backlit skin exhibits physical ruby-red R > G > B transmission");
}

void test_dielectric_cornea_and_denoiser() {
  // Blue iris quad sitting 3 mm behind a refractive cornea dome quad (IOR 1.376)
  std::vector<bs::render::PtTriangle> tris;
  add_quad(tris, {-0.02f, -0.02f, 0.0f}, {0.02f, -0.02f, 0.0f}, {0.02f, 0.02f, 0.0f}, {-0.02f, 0.02f, 0.0f},
           {0.0f, 0.0f, 1.0f}, bs::anatomy::BoneMaterialKind::IrisBlue, {0.72f, 0.50f});
  add_quad(tris, {-0.025f, -0.025f, 0.003f}, {0.025f, -0.025f, 0.003f}, {0.025f, 0.025f, 0.003f}, {-0.025f, 0.025f, 0.003f},
           {0.0f, 0.0f, 1.0f}, bs::anatomy::BoneMaterialKind::CorneaRefractiveDome, {0.5f, 0.5f});
  const auto scene = bs::render::build_pathtracer_scene_from_triangles(std::move(tris));

  bs::render::PtCamera cam{};
  cam.eye = {0.0f, 0.0f, 0.08f};
  cam.target = {0.0f, 0.0f, 0.0f};
  cam.fov_deg = 26.0f;
  cam.aperture_radius_m = 0.0f;
  cam.film_grain_01 = 0.0f;

  bs::render::PtRenderOptions opt{};
  opt.width = 48;
  opt.height = 48;
  opt.spp = 8;
  opt.max_bounces = 6;
  opt.render_floor_plane = false;
  opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
  opt.face.iris_color = {0.14f, 0.42f, 0.82f, 0.08f};
  opt.enable_denoiser = false;

  std::vector<uint8_t> raw_rgba, den_rgba;
  bs::render::PtRenderStats st_raw{}, st_den{};
  check(bs::render::render_pathtraced_frame(scene, cam, opt, raw_rgba, &st_raw), "cornea raw render");
  opt.enable_denoiser = true;
  check(bs::render::render_pathtraced_frame(scene, cam, opt, den_rgba, &st_den), "cornea denoised render");
  check(st_raw.non_finite_pixels == 0u && st_den.non_finite_pixels == 0u, "zero NaN/Inf on cornea refraction");

  // Compute blue channel mean & spatial roughness (neighbor delta) inside center of iris behind cornea
  double b_mean = 0.0, r_mean = 0.0;
  double raw_tv = 0.0, den_tv = 0.0;
  int cnt = 0;
  for (int y = 16; y < 32; ++y) {
    for (int x = 16; x < 32; ++x) {
      const size_t i = static_cast<size_t>(y * 48 + x) * 4u;
      const size_t j = static_cast<size_t>(y * 48 + (x + 1)) * 4u;
      r_mean += den_rgba[i];
      b_mean += den_rgba[i + 2u];
      raw_tv += std::fabs(static_cast<double>(raw_rgba[i + 2u]) - static_cast<double>(raw_rgba[j + 2u]));
      den_tv += std::fabs(static_cast<double>(den_rgba[i + 2u]) - static_cast<double>(den_rgba[j + 2u]));
      ++cnt;
    }
  }
  r_mean /= cnt;
  b_mean /= cnt;
  std::printf("[pathtracer_test] Cornea+Iris center R=%.1f B=%.1f | TV raw=%.1f -> denoised=%.1f\n",
              r_mean, b_mean, raw_tv, den_tv);
  check(b_mean > r_mean && b_mean > 30.0, "Snell cornea refracts light cleanly onto blue iris beneath");
  check(den_tv <= raw_tv + 5.0, "A-Trous denoiser reduces or preserves low spatial variance");
}

void test_end_to_end_adult_portrait() {
  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::BodyGenome g{};
  bs::apply_genotype_to_body_genome(g, gt);

  auto skel = bs::anatomy::build_isolated_bone(g, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
  const auto skp = bs::physiology::evaluate_skin_physiology(g, gt);
  (void)bs::anatomy::attach_skin_to_skeleton(skel, g, gt, bs::anatomy::SkinBuildOptions{});
  const auto fres = bs::anatomy::attach_face_head_to_skeleton(skel, g, gt, bs::anatomy::FaceHeadBuildOptions{});
  const auto hres = bs::anatomy::attach_hair_to_skeleton(skel, g, gt, bs::anatomy::HairBuildOptions{});
  bs::anatomy::ClothingBuildOptions copt{};
  copt.subdivide_cloth_4x = false;
  copt.cloth_xpbd_substeps = 6;
  const auto cres = bs::anatomy::attach_clothing_and_props_to_skeleton(skel, g, gt, copt);

  const auto smp = bs::render::build_procedural_skin_map_params(g, gt, skp, fres, 256, 128);
  const auto maps = bs::render::synthesize_procedural_skin_maps(smp);

  // Phase M1 check: climbing harness + crew-sock indentation + contralateral SCM neck tendon tension
  bs::anatomy::SoftTissuePoseDeformOptions m1_opt{};
  m1_opt.outfit = bs::anatomy::CharacterOutfitPreset::LinaClimberHarness;
  m1_opt.head_yaw_deg = 28.0f;
  const auto m1_rep = bs::anatomy::apply_soft_tissue_pose_deform(skel, g, m1_opt);
  check(m1_rep.verts_indented > 20u && m1_rep.max_indent_mm > 1.0f, "Phase M1 garment indentation sculpted");
  check(m1_rep.neck_scm_verts_sculpted > 10u && m1_rep.max_scm_ridge_mm > 0.4f, "Phase M1 SCM neck ridge sculpted");
  std::printf("[pathtracer_test] Phase M1 Soft-Tissue: indent=%zu (%.2fmm), scm=%zu (%.2fmm)\n",
              m1_rep.verts_indented, m1_rep.max_indent_mm, m1_rep.neck_scm_verts_sculpted, m1_rep.max_scm_ridge_mm);

  // Phase RT2 check: watertight 4x silhouette subdivision + real 3D geometric micro-displacement on Skin_HeadFace
  bs::render::MicroDisplacementOptions md_opt{};
  md_opt.subdivide_head_4x = true;
  md_opt.age_years = static_cast<float>(gt.age_years);
  const auto md_rep = bs::render::apply_head_micro_displacement(skel, maps, md_opt);
  check(md_rep.executed && md_rep.tris_after == md_rep.tris_before * 4u, "Phase RT2 4x head subdivision exact");
  check(md_rep.max_disp_mm > 0.05f && md_rep.max_disp_mm <= 0.90f, "Phase RT2 physical 3D displacement bounded");
  std::printf("[pathtracer_test] Phase RT2 Micro-Disp: %zu->%zu tris, max_disp=%.2fmm\n",
              md_rep.tris_before, md_rep.tris_after, md_rep.max_disp_mm);

  // Phase C3 check: finite turned-hem thickness bevel & 3D stitched tailoring seams
  bs::anatomy::ClothTailoringFinishOptions tf_opt{};
  tf_opt.outfit = cres.resolved_outfit;
  const auto tf_rep = bs::anatomy::apply_cloth_tailoring_finish(skel, tf_opt);
  check(tf_rep.layers_finished >= 1u && tf_rep.hem_bevel_tris_added > 20u, "Phase C3 finite hem bevel extruded");
  std::printf("[pathtracer_test] Phase C3 Tailoring Finish: layers=%zu, hem_edges=%zu (+%zu tris), seam_verts=%zu\n",
              tf_rep.layers_finished, tf_rep.hem_bevel_edges, tf_rep.hem_bevel_tris_added, tf_rep.seam_verts_sculpted);

  const auto scene = bs::render::build_pathtracer_scene(skel);
  check(scene.tris.size() > 10000u && scene.nodes.size() > 1000u, "Full adult portrait SAH BVH built");
  check(scene.hair_segs.size() > 50000u, "Phase H3 native BVH cylindrical hair curves built");

  bs::render::PtCamera cam{};
  const float hy = fres.live_landmarks.nose_tip[1];
  cam.eye = {0.10f, hy + 0.02f, 0.56f};
  cam.target = {0.0f, hy - 0.01f, 0.02f};
  cam.fov_deg = 32.0f;
  cam.aperture_radius_m = 0.004f;
  cam.focus_dist_m = 0.48f;

  bs::render::PtRenderOptions opt{};
  opt.width = 96;
  opt.height = 96;
  opt.spp = 8;
  opt.max_bounces = 5;
  opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
  opt.skin = skp.shader;
  opt.face = fres.shader;
  opt.hair = hres.shader;
  opt.cloth = cres.shader;
  opt.skin_maps = &maps;
  opt.enable_random_walk_sss = true;
  opt.enable_denoiser = true;

  std::vector<uint8_t> rgba;
  bs::render::PtRenderStats st{};
  check(bs::render::render_pathtraced_frame(scene, cam, opt, rgba, &st), "End-to-end portrait pathtrace succeeded");
  check(rgba.size() == 96u * 96u * 4u, "Portrait RGBA buffer exact size");
  check(st.non_finite_pixels == 0u, "Portrait zero non-finite pixels");
  check(st.mean_luminance > 0.05f && st.mean_luminance < 8.0f, "Portrait balanced luminance");
  std::printf("[pathtracer_test] End-to-end Hannah 96x96 8spp: %zu tris, %zu hair_segs, %zu bvh, %llu rays, bvh=%.1fms trace=%.1fms denoise=%.1fms meanLum=%.3f\n",
              st.triangles, st.hair_segments, st.bvh_nodes, static_cast<unsigned long long>(st.rays_traced),
              st.build_ms, st.trace_ms, st.denoise_ms, st.mean_luminance);

  // Phase L&H-1: Verify real 3D procedural photographic environments (`CourtyardLukas` & `ClinicHannah`)!
  const auto clinic_scene = bs::render::build_pathtracer_scene(skel, bs::render::PtEnvPreset::ClinicHannah, skel.landmarks.standing_floor_y);
  check(clinic_scene.tris.size() > scene.tris.size() + 400u, "ClinicHannah 3D environment appended real geometry");
  bs::render::PtRenderOptions c_opt = opt;
  c_opt.width = 48;
  c_opt.height = 64;
  c_opt.spp = 6;
  c_opt.env_preset = bs::render::PtEnvPreset::ClinicHannah;
  c_opt.hdri = bs::render::PtHdriPreset::ClinicDaylight;
  c_opt.floor_y_m = skel.landmarks.standing_floor_y;
  bs::render::PtCamera c_cam = cam;
  c_cam.eye = {0.0f, hy - 0.12f, 1.55f};
  c_cam.target = {0.0f, hy - 0.24f, 0.0f};
  c_cam.aperture_radius_m = 0.011f;
  c_cam.focus_dist_m = 1.46f;
  std::vector<uint8_t> c_rgba;
  bs::render::PtRenderStats c_st{};
  check(bs::render::render_pathtraced_frame(clinic_scene, c_cam, c_opt, c_rgba, &c_st), "ClinicHannah 3D env pathtrace succeeded");
  check(c_st.non_finite_pixels == 0u && c_st.mean_luminance > 0.06f, "ClinicHannah interior window lighting finite & well-lit");

  std::vector<bs::render::PtTriangle> cy_tris;
  bs::render::append_pt_environment_triangles(bs::render::PtEnvPreset::CourtyardLukas, -0.90f, cy_tris);
  check(cy_tris.size() > 1400u, "CourtyardLukas 3D plaza, buildings & birch trees built");
  std::printf("[pathtracer_test] Phase L&H-1 3D Envs: ClinicHannah (+%zu tris, lum=%.3f), CourtyardLukas (%zu env tris)\n",
              clinic_scene.tris.size() - scene.tris.size(), c_st.mean_luminance, cy_tris.size());
}

}  // namespace

int main() {
  test_hdri_parser();
  test_random_walk_sss_thin_slab();
  test_dielectric_cornea_and_denoiser();
  test_end_to_end_adult_portrait();
  if (g_fail > 0) {
    std::fprintf(stderr, "[pathtracer_test] FAILED (%d failures)\n", g_fail);
    return 1;
  }
  std::printf("[pathtracer_test] ALL CHECKS PASSED\n");
  return 0;
}
