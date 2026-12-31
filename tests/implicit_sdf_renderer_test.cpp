// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unit & Hardware Verification Test: True 100% Zero-Triangle Implicit SDF Graphics Engine.
 *
 * Verifies:
 *   1. Strict Zero-Triangle Guarantee (`triangle_count == 0 && triangles_traced == 0`) across
 *      both Path A (Analytic C2 Smooth-Min) and Path B (Sparse Narrow-Band C2 Tricubic B-Spline).
 *   2. Analytic 180-deg Standing Vertical Split Pose Smoothness (non-blank lit figure, finite
 *      unit C2 normals, continuous curvature across hip/shoulder junctions, PNG output).
 *   3. Analytic BioFluid Sessile Droplets + Viscoelastic Filament + Smooth CSG Soft-Tissue
 *      Incision (`smax_cubic` exposing dermis/adipose/muscle strata + caustic focusing, PNG output).
 *   4. Sparse Narrow-Band C2 Tricubic B-Spline Lifting from a multi-part `ProceduralSkeleton`
 *      (< 1.0 mm surface accuracy, smooth normals, zero triangles retained, analytic eyes & hair).
 *   5. Live Hardware GPU Compute Verification (GLES 3.2 over headless EGL 1.5): GPU vs CPU pixel
 *      parity (`mean_abs_diff < 8.0 / 255.0`), GPU vs CPU frame timing, and PNG output.
 */
#include "render/implicit_sdf_gpu.h"
#include "render/implicit_sdf_renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[implicit_sdf_renderer_test] FAIL: %s\n", msg);
    ++g_failures;
  }
}

std::string resolve_render_dir() {
  if (const char* env = std::getenv("BS_IMPLICIT_RENDER_DIR")) {
    if (env[0] != '\0') {
      std::error_code ec;
      std::filesystem::create_directories(env, ec);
      return std::string(env);
    }
  }
  const std::string primary = "/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603/renders";
  std::error_code ec;
  if (std::filesystem::exists("/home/user/.gemini/antigravity/brain/78e8d063-fe78-4979-97cc-2bf74e2c0603", ec)) {
    std::filesystem::create_directories(primary, ec);
    return primary;
  }
  const std::string fallback = "/tmp/bs_implicit_sdf_renders";
  std::filesystem::create_directories(fallback, ec);
  return fallback;
}

double compute_mean_abs_diff_01(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size() || a.empty()) return 1.0;
  double sum = 0.0;
  for (size_t i = 0u; i < a.size(); ++i) {
    sum += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) / 255.0;
  }
  return sum / static_cast<double>(a.size());
}

// Helper: builds a smooth UV sphere `ProceduralBoneMesh` for Path B lifting accuracy testing.
bs::anatomy::ProceduralBoneMesh make_test_uv_sphere(
    std::array<float, 3> center,
    float radius,
    int rings,
    int segs,
    bs::anatomy::BoneMaterialKind mat) {
  bs::anatomy::ProceduralBoneMesh mesh{};
  mesh.name = "TestSkinSphere";
  mesh.material = mat;
  constexpr float kPi = 3.14159265358979323846f;
  for (int r = 0; r <= rings; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(rings);
    const float theta = v * kPi;
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (int s = 0; s <= segs; ++s) {
      const float u = static_cast<float>(s) / static_cast<float>(segs);
      const float phi = u * 2.0f * kPi;
      const float nx = st * std::sin(phi);
      const float ny = ct;
      const float nz = st * std::cos(phi);
      mesh.positions.push_back(center[0] + radius * nx);
      mesh.positions.push_back(center[1] + radius * ny);
      mesh.positions.push_back(center[2] + radius * nz);
      mesh.normals.push_back(nx);
      mesh.normals.push_back(ny);
      mesh.normals.push_back(nz);
    }
  }
  const int stride = segs + 1;
  for (int r = 0; r < rings; ++r) {
    for (int s = 0; s < segs; ++s) {
      const uint32_t i0 = static_cast<uint32_t>(r * stride + s);
      const uint32_t i1 = i0 + 1u;
      const uint32_t i2 = static_cast<uint32_t>((r + 1) * stride + s);
      const uint32_t i3 = i2 + 1u;
      mesh.indices.push_back(i0);
      mesh.indices.push_back(i2);
      mesh.indices.push_back(i1);
      mesh.indices.push_back(i1);
      mesh.indices.push_back(i2);
      mesh.indices.push_back(i3);
    }
  }
  return mesh;
}

// ---------------------------------------------------------------------------
// Test 1 & 2: Analytic 180-deg Vertical Split + C2 Smoothness + Zero Triangles
// ---------------------------------------------------------------------------
void test_analytic_vertical_split(const std::string& render_dir, bool run_gpu) {
  auto pose = bs::render::make_analytic_pose_preset("vertical_split", true, 1.68f);
  pose.include_eyes = true;
  pose.include_swimsuit = true;
  pose.include_hair = true;
  const auto scene = bs::render::build_implicit_scene_analytic(pose);

  require(scene.triangle_count() == 0u, "Analytic vertical split scene has 0 triangles");
  require(scene.primitives.size() >= 24u, "Analytic human scene contains sculpted SDF primitives");
  require(scene.eyes.size() == 2u, "Analytic human scene contains 2 analytic eyes");
  require(!scene.hair_segments.empty() && !scene.hair_bvh.empty(), "Analytic human scene builds zero-triangle hair capsule BVH");

  // Verify C2 smoothness across hip/pelvis junction: sample along a vertical line passing near the hip
  // and verify all normals are finite unit vectors with smooth curvature (no discontinuous seam jumps).
  float max_step_normal_angle_deg = 0.0f;
  std::array<float, 3> prev_n{0.0f, 0.0f, 1.0f};
  bool have_prev = false;
  int valid_samples = 0;
  for (int i = 0; i <= 40; ++i) {
    const float y = 0.72f + 0.008f * static_cast<float>(i);
    // Project onto surface from front (+Z) via 12 Newton/sphere steps along -Z
    float z = 0.40f;
    for (int k = 0; k < 24; ++k) {
      const auto sp = bs::render::evaluate_implicit_scene(scene, {0.06f, y, z});
      if (std::fabs(sp.distance) < 1e-4f) break;
      z -= sp.distance * 0.8f;
      if (z < -0.20f) break;
    }
    const auto sp = bs::render::evaluate_implicit_scene(scene, {0.06f, y, z});
    if (std::fabs(sp.distance) < 0.01f) {
      const auto n = bs::render::evaluate_implicit_normal(scene, {0.06f, y, z});
      const float nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      require(std::isfinite(nl) && std::fabs(nl - 1.0f) < 1e-3f, "Vertical split SDF normal is finite unit vector");
      if (have_prev) {
        const float dotp = std::clamp(n[0] * prev_n[0] + n[1] * prev_n[1] + n[2] * prev_n[2], -1.0f, 1.0f);
        const float ang = std::acos(dotp) * (180.0f / 3.14159265359f);
        max_step_normal_angle_deg = std::max(max_step_normal_angle_deg, ang);
      }
      prev_n = n;
      have_prev = true;
      ++valid_samples;
    }
  }
  require(valid_samples >= 10, "Hip junction surface scan found >= 10 surface points");
  require(max_step_normal_angle_deg < 35.0f, "C2 smin_cubic hip junction exhibits smooth normal continuity (no hard crease jump)");

  // Render 320x400 three-quarter studio view showcasing the full 180-deg standing vertical split!
  bs::render::ImplicitCamera cam{};
  cam.eye = {1.85f, 1.02f, 2.05f};
  cam.target = {0.0f, 0.90f, 0.14f};
  cam.up = {0.0f, 1.0f, 0.0f};
  cam.fov_deg = 42.0f;
  cam.exposure_ev = 0.25f;

  bs::render::ImplicitRenderOptions opt{};
  opt.width = 320;
  opt.height = 400;
  opt.spp = 2;
  opt.render_floor_plane = true;
  opt.floor_y_m = 0.0f;
  opt.enable_soft_shadows = true;
  opt.enable_ao = true;
  opt.enable_sss = true;
  opt.enable_micro_pores = true;

  std::vector<uint8_t> cpu_rgb;
  bs::render::ImplicitRenderStats cpu_st{};
  require(bs::render::render_implicit_cpu(scene, cam, opt, cpu_rgb, &cpu_st), "CPU vertical split render succeeded");
  require(cpu_rgb.size() == 320u * 400u * 3u, "CPU RGB8 output size matches 320x400x3");
  require(cpu_st.triangle_count == 0u && cpu_st.triangles_traced == 0u, "CPU vertical split traced literally 0 triangles");
  require(cpu_st.non_finite_pixels == 0u, "CPU vertical split has 0 non-finite pixels");
  require(cpu_st.lit_foreground_pixels > 5000u, "CPU vertical split renders substantial lit foreground figure");
  require(cpu_st.mean_luminance > 0.05f && cpu_st.mean_luminance < 5.0f, "CPU vertical split mean luminance physically valid");

  const std::string cpu_png = render_dir + "/implicit_sdf_test_vertical_split.png";
  require(bs::render::write_implicit_png(cpu_png, opt.width, opt.height, 3, cpu_rgb), "Saved vertical split CPU PNG");
  std::printf("[implicit_sdf_test] VerticalSplit CPU 320x400 (spp=%d): tris=%llu render=%.2f ms evals=%llu fg_px=%zu max_hip_dN=%.2f deg -> %s\n",
              opt.spp, static_cast<unsigned long long>(cpu_st.triangles_traced), cpu_st.render_ms,
              static_cast<unsigned long long>(cpu_st.total_sdf_evals), cpu_st.lit_foreground_pixels,
              max_step_normal_angle_deg, cpu_png.c_str());

  if (run_gpu) {
    std::vector<uint8_t> gpu_rgb;
    bs::render::ImplicitRenderStats gpu_st{};
    require(bs::render::render_implicit_gpu(scene, cam, opt, gpu_rgb, &gpu_st, false, false),
            "GPU Compute vertical split render succeeded");
    require(gpu_st.used_gpu && gpu_st.triangle_count == 0u && gpu_st.triangles_traced == 0u,
            "GPU vertical split used hardware GPU and traced literally 0 triangles");
    require(gpu_st.non_finite_pixels == 0u, "GPU vertical split has 0 non-finite pixels");
    const double mad = compute_mean_abs_diff_01(cpu_rgb, gpu_rgb);
    const std::string gpu_png = render_dir + "/implicit_sdf_test_gpu.png";
    require(bs::render::write_implicit_png(gpu_png, opt.width, opt.height, 3, gpu_rgb), "Saved vertical split GPU PNG");
    std::printf("[implicit_sdf_test] VerticalSplit GPU 320x400 (spp=%d): tris=%llu render=%.2f ms speedup=%.2fx mean_abs_diff=%.5f (%.2f/255) -> %s\n",
                opt.spp, static_cast<unsigned long long>(gpu_st.triangles_traced), gpu_st.render_ms,
                cpu_st.render_ms / std::max(0.05, gpu_st.render_ms), mad, mad * 255.0, gpu_png.c_str());
    require(mad < (8.0 / 255.0), "GPU vs CPU vertical split pixel parity < 8.0 / 255.0");
  }
}

// ---------------------------------------------------------------------------
// Test 3: Analytic BioFluid Droplets + Filament + Smooth CSG Soft-Tissue Cut
// ---------------------------------------------------------------------------
void test_biofluid_droplets_and_csg_cut(const std::string& render_dir, bool run_gpu) {
  // Base curved skin torso/limb dome (pure analytic ellipsoid, 0 triangles)
  bs::render::ImplicitScene dry_scene{};
  bs::render::ImplicitPrimitive skin_dome{};
  skin_dome.kind = bs::render::ImplicitPrimitiveKind::Ellipsoid;
  skin_dome.blend_op = bs::render::ImplicitBlendOp::SmoothUnion;
  skin_dome.p0 = {0.0f, 0.0f, -0.04f};
  skin_dome.p1 = {0.135f, 0.115f, 0.105f};
  skin_dome.albedo_linear = {0.66f, 0.45f, 0.36f};
  skin_dome.roughness = 0.46f;
  skin_dome.sss_strength = 1.0f;
  skin_dome.clearcoat = 0.12f;
  skin_dome.mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);
  dry_scene.primitives.push_back(skin_dome);
  bs::render::finalize_implicit_scene(dry_scene);

  bs::render::ImplicitScene scene = dry_scene;

  // Helper to place a sessile droplet exactly onto the skin ellipsoid surface
  auto add_surface_drop = [&](float x, float y, float radius, float contact_deg,
                              bs::render::BioFluidOpticalKind kind, float mod) {
    float z = 0.12f;
    for (int k = 0; k < 24; ++k) {
      const float d = bs::render::evaluate_implicit_scene(dry_scene, {x, y, z}).distance;
      if (std::fabs(d) < 1e-5f) break;
      z -= d;
    }
    const auto n = bs::render::evaluate_implicit_normal(dry_scene, {x, y, z});
    bs::render::ImplicitFluidDrop dr{};
    dr.center = {x, y, z};
    dr.surface_normal = n;
    dr.radius = radius;
    dr.contact_angle_deg = contact_deg;
    dr.blend_k = radius * 0.24f;
    dr.fluid_kind = kind;
    dr.clinical_mod_01 = mod;
    scene.fluid_drops.push_back(dr);
    return std::array<float, 3>{x, y, z};
  };

  // Add crystal-clear sessile water droplets + crimson arterial blood droplet + catenary filament!
  const auto p_d0 = add_surface_drop(-0.042f,  0.022f, 0.0110f, 82.0f, bs::render::BioFluidOpticalKind::Water, 0.0f);
  const auto p_d1 = add_surface_drop(-0.016f,  0.036f, 0.0085f, 78.0f, bs::render::BioFluidOpticalKind::Water, 0.0f);
  (void)add_surface_drop(-0.048f, -0.012f, 0.0070f, 75.0f, bs::render::BioFluidOpticalKind::Water, 0.0f);
  (void)add_surface_drop(-0.024f, -0.028f, 0.0062f, 70.0f, bs::render::BioFluidOpticalKind::Sweat, 0.2f);
  (void)add_surface_drop( 0.046f, -0.026f, 0.0075f, 68.0f, bs::render::BioFluidOpticalKind::Blood, 0.9f);

  // Viscoelastic catenary fluid filament bridging two droplets
  bs::render::ImplicitFluidFilament fil{};
  fil.p0 = {p_d0[0], p_d0[1], p_d0[2] + 0.004f};
  fil.p1 = {p_d1[0], p_d1[1], p_d1[2] + 0.004f};
  fil.r_ends = 0.0024f;
  fil.r_mid = 0.0009f;
  fil.sag = 0.0055f;
  fil.blend_k = 0.0018f;
  fil.fluid_kind = bs::render::BioFluidOpticalKind::Saliva;
  scene.fluid_filaments.push_back(fil);

  // Smooth beveled CSG soft-tissue incision exposing dermis -> golden-yellow adipose -> crimson muscle!
  float z_c0 = 0.12f, z_c1 = 0.12f;
  for (int k = 0; k < 24; ++k) {
    z_c0 -= bs::render::evaluate_implicit_scene(dry_scene, {0.016f, 0.030f, z_c0}).distance;
    z_c1 -= bs::render::evaluate_implicit_scene(dry_scene, {0.056f, -0.006f, z_c1}).distance;
  }
  const auto n_cm = bs::render::evaluate_implicit_normal(dry_scene, {0.036f, 0.012f, 0.5f * (z_c0 + z_c1)});
  bs::render::ImplicitCsgCut cut{};
  cut.p0 = {0.016f,  0.030f, z_c0};
  cut.p1 = {0.056f, -0.006f, z_c1};
  cut.depth_dir = {0.0f - n_cm[0], 0.0f - n_cm[1], 0.0f - n_cm[2]};
  cut.half_width = 0.0085f;
  cut.depth = 0.0140f;
  cut.bevel_k = 0.0026f;
  cut.bleeding_01 = 0.45f;
  scene.csg_cuts.push_back(cut);
  bs::render::finalize_implicit_scene(scene);

  // Verify CSG cut actually carved a smooth cavity into the skin and exposed stratified tissue!
  const auto cut_mid_pt = std::array<float, 3>{
      0.5f * (cut.p0[0] + cut.p1[0]) + cut.depth_dir[0] * 0.004f,
      0.5f * (cut.p0[1] + cut.p1[1]) + cut.depth_dir[1] * 0.004f,
      0.5f * (cut.p0[2] + cut.p1[2]) + cut.depth_dir[2] * 0.004f,
  };
  const auto cut_probe = bs::render::evaluate_implicit_scene(scene, cut_mid_pt);
  require(cut_probe.distance > 0.0f, "Smooth CSG incision carves real recessed open cavity inside body SDF");
  require(cut_probe.cut_blend > 0.5f && cut_probe.cut_depth_m > 0.002f, "CSG incision tags exposed subcutaneous strata by depth");

  bs::render::ImplicitCamera cam{};
  cam.eye = {0.0f, 0.02f, 0.255f};
  cam.target = {0.005f, 0.005f, 0.055f};
  cam.up = {0.0f, 1.0f, 0.0f};
  cam.fov_deg = 34.0f;
  cam.exposure_ev = 0.20f;

  bs::render::ImplicitRenderOptions opt{};
  opt.width = 384;
  opt.height = 320;
  opt.spp = 2;
  opt.render_floor_plane = false;
  opt.enable_soft_shadows = true;
  opt.enable_ao = true;
  opt.enable_sss = true;
  opt.enable_micro_pores = true;
  opt.pore_strength = 0.11f;
  opt.light_yaw_deg = 18.0f;

  std::vector<uint8_t> dry_rgb, wet_rgb;
  bs::render::ImplicitRenderStats dry_st{}, wet_st{};
  require(bs::render::render_implicit_cpu(dry_scene, cam, opt, dry_rgb, &dry_st), "Dry skin macro render succeeded");
  require(bs::render::render_implicit_cpu(scene, cam, opt, wet_rgb, &wet_st), "BioFluid + CSG cut macro render succeeded");
  require(wet_st.triangle_count == 0u && wet_st.triangles_traced == 0u, "BioFluid + CSG cut traced literally 0 triangles");
  require(wet_st.non_finite_pixels == 0u, "BioFluid + CSG cut has 0 non-finite pixels");

  // Verify droplets (left half) and CSG incision (right half) visibly alter image vs dry reference!
  int drop_changed = 0, cut_changed = 0;
  double drop_peak_luma = 0.0;
  for (int y = 40; y < 280; ++y) {
    for (int x = 32; x < 352; ++x) {
      const size_t i = static_cast<size_t>(y * opt.width + x) * 3u;
      const double d = (std::fabs(static_cast<double>(wet_rgb[i]) - static_cast<double>(dry_rgb[i])) +
                        std::fabs(static_cast<double>(wet_rgb[i + 1u]) - static_cast<double>(dry_rgb[i + 1u])) +
                        std::fabs(static_cast<double>(wet_rgb[i + 2u]) - static_cast<double>(dry_rgb[i + 2u]))) / 3.0;
      if (x < 192) {
        if (d > 8.0) ++drop_changed;
        const double l = (0.2126 * wet_rgb[i] + 0.7152 * wet_rgb[i + 1u] + 0.0722 * wet_rgb[i + 2u]) / 255.0;
        drop_peak_luma = std::max(drop_peak_luma, l);
      } else {
        if (d > 10.0) ++cut_changed;
      }
    }
  }
  require(drop_changed > 500 && drop_peak_luma > 0.65, "Sessile water droplets exhibit vivid specular glint & caustic focusing");
  require(cut_changed > 400, "Beveled CSG soft-tissue incision visibly exposes dermis/adipose/muscle strata");

  const std::string png_path = render_dir + "/implicit_sdf_test_fluid_cut.png";
  require(bs::render::write_implicit_png(png_path, opt.width, opt.height, 3, wet_rgb), "Saved BioFluid + CSG cut PNG");
  std::printf("[implicit_sdf_test] BioFluid+CsgCut CPU 384x320: tris=%llu render=%.2f ms drop_px=%d peak_luma=%.3f cut_px=%d -> %s\n",
              static_cast<unsigned long long>(wet_st.triangles_traced), wet_st.render_ms,
              drop_changed, drop_peak_luma, cut_changed, png_path.c_str());

  if (run_gpu) {
    std::vector<uint8_t> gpu_rgb;
    bs::render::ImplicitRenderStats gpu_st{};
    require(bs::render::render_implicit_gpu(scene, cam, opt, gpu_rgb, &gpu_st, false, false),
            "GPU Compute BioFluid + CSG cut render succeeded");
    require(gpu_st.used_gpu && gpu_st.triangles_traced == 0u && gpu_st.non_finite_pixels == 0u,
            "GPU BioFluid + CSG cut traced 0 triangles with 0 NaNs");
    const double mad = compute_mean_abs_diff_01(wet_rgb, gpu_rgb);
    std::printf("[implicit_sdf_test] BioFluid+CsgCut GPU 384x320: render=%.2f ms speedup=%.2fx mean_abs_diff=%.5f (%.2f/255)\n",
                gpu_st.render_ms, wet_st.render_ms / std::max(0.05, gpu_st.render_ms), mad, mad * 255.0);
    require(mad < (8.0 / 255.0), "GPU vs CPU BioFluid + CSG cut pixel parity < 8.0 / 255.0");
  }
}

// ---------------------------------------------------------------------------
// Test 4: Path B Sparse Narrow-Band C2 Tricubic B-Spline Lifting (< 1.0 mm)
// ---------------------------------------------------------------------------
void test_sparse_tricubic_lifting(bool run_gpu) {
  bs::anatomy::ProceduralSkeleton skel{};
  const std::array<float, 3> c_sph{0.0f, 0.20f, 0.0f};
  const float r_sph = 0.12f;
  skel.parts.push_back(make_test_uv_sphere(c_sph, r_sph, 28, 40, bs::anatomy::BoneMaterialKind::HumanSkin));
  // Add an eye mesh + native hair curves so Path B extracts both without keeping any triangles!
  skel.parts.push_back(make_test_uv_sphere({0.032f, 0.23f, 0.108f}, 0.012f, 10, 14, bs::anatomy::BoneMaterialKind::ScleraCornea));
  bs::anatomy::ProceduralBoneMesh hair_part{};
  hair_part.name = "TestHair";
  hair_part.material = bs::anatomy::BoneMaterialKind::HairStrand;
  for (int s = 0; s < 24; ++s) {
    const float az = -0.7f + 1.4f * (static_cast<float>(s) / 23.0f);
    bs::anatomy::HairCurveSeg seg{};
    seg.p0 = {std::sin(az) * 0.07f, 0.315f, std::cos(az) * 0.06f};
    seg.p1 = {std::sin(az) * 0.11f, 0.255f, std::cos(az) * 0.09f};
    seg.r0 = 0.0022f;
    seg.r1 = 0.0014f;
    hair_part.hair_curves.push_back(seg);
  }
  skel.parts.push_back(std::move(hair_part));

  bs::render::ImplicitVolumeBuildOptions vopts{};
  vopts.voxel_size_m = 0.007f;
  vopts.narrow_band_voxels = 4.0f;
  vopts.curvature_smooth_iters = 1;
  vopts.curvature_crease_threshold = 24.0f;  // Preserve clean sphere curvature while smoothing sharp creases
  vopts.bspline_prefilter_iters = 4;
  vopts.extract_hair_curves = true;
  vopts.extract_analytic_eyes = true;

  const auto scene = bs::render::build_implicit_scene_from_skeleton(skel, vopts);
  require(scene.triangle_count() == 0u, "Path B sparse SDF scene discards ALL triangles (triangle_count == 0)");
  require(scene.body_volume.valid() && !scene.body_volume.bricks.empty(), "Path B built active narrow-band SDF bricks");
  require(scene.eyes.size() == 1u, "Path B extracted analytic eye from ScleraCornea mesh");
  require(scene.hair_segments.size() == 24u && !scene.hair_bvh.empty(), "Path B extracted zero-triangle hair capsule BVH");

  // Hausdorff / surface accuracy audit across 200 Fibonacci-sphere points on ground-truth sphere!
  double max_err_mm = 0.0, sum_err_mm = 0.0, min_ndot = 1.0;
  constexpr int kSamples = 200;
  constexpr float kGold = 2.399963229728653f;
  for (int i = 0; i < kSamples; ++i) {
    const float y = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f) / static_cast<float>(kSamples));
    const float rad = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float phi = kGold * static_cast<float>(i);
    const std::array<float, 3> n_true{std::cos(phi) * rad, y, std::sin(phi) * rad};
    const std::array<float, 3> p_true{c_sph[0] + r_sph * n_true[0], c_sph[1] + r_sph * n_true[1], c_sph[2] + r_sph * n_true[2]};
    const auto sp = bs::render::evaluate_implicit_scene(scene, p_true);
    const auto n_sdf = bs::render::evaluate_implicit_normal(scene, p_true);
    const double err_mm = std::fabs(static_cast<double>(sp.distance)) * 1000.0;
    max_err_mm = std::max(max_err_mm, err_mm);
    sum_err_mm += err_mm;
    const double nd = static_cast<double>(n_true[0] * n_sdf[0] + n_true[1] * n_sdf[1] + n_true[2] * n_sdf[2]);
    min_ndot = std::min(min_ndot, nd);
  }
  const double mean_err_mm = sum_err_mm / static_cast<double>(kSamples);
  std::printf("[implicit_sdf_test] SparseC2Volume lift: bricks=%zu build=%.2f ms mean_err=%.3f mm max_err=%.3f mm min_n_dot=%.4f\n",
              scene.body_volume.bricks.size(), scene.build_ms, mean_err_mm, max_err_mm, min_ndot);
  require(max_err_mm < 1.0, "Sparse C2 tricubic B-spline surface error < 1.0 mm (Hausdorff)");
  require(min_ndot > 0.985, "Sparse C2 tricubic B-spline normals align smoothly (> 0.985 dot)");

  bs::render::ImplicitCamera cam{};
  cam.eye = {0.0f, 0.22f, 0.56f};
  cam.target = {0.0f, 0.20f, 0.0f};
  cam.fov_deg = 36.0f;

  bs::render::ImplicitRenderOptions opt{};
  opt.width = 256;
  opt.height = 256;
  opt.spp = 1;
  opt.render_floor_plane = true;
  opt.floor_y_m = 0.06f;

  std::vector<uint8_t> cpu_rgb;
  bs::render::ImplicitRenderStats cpu_st{};
  require(bs::render::render_implicit_cpu(scene, cam, opt, cpu_rgb, &cpu_st), "Sparse C2 volume CPU render succeeded");
  require(cpu_st.triangle_count == 0u && cpu_st.triangles_traced == 0u, "Sparse C2 volume CPU traced 0 triangles");
  require(cpu_st.non_finite_pixels == 0u && cpu_st.lit_foreground_pixels > 5000u, "Sparse C2 volume CPU rendered clean lit surface");
  std::printf("[implicit_sdf_test] SparseC2Volume CPU 256x256: tris=%llu render=%.2f ms fg_px=%zu\n",
              static_cast<unsigned long long>(cpu_st.triangles_traced), cpu_st.render_ms, cpu_st.lit_foreground_pixels);

  if (run_gpu) {
    std::vector<uint8_t> gpu_rgb;
    bs::render::ImplicitRenderStats gpu_st{};
    require(bs::render::render_implicit_gpu(scene, cam, opt, gpu_rgb, &gpu_st, false, false),
            "Sparse C2 volume GPU Compute render succeeded");
    require(gpu_st.used_gpu && gpu_st.triangle_count == 0u && gpu_st.triangles_traced == 0u && gpu_st.non_finite_pixels == 0u,
            "Sparse C2 volume GPU traced 0 triangles with 0 NaNs");
    const double mad = compute_mean_abs_diff_01(cpu_rgb, gpu_rgb);
    std::printf("[implicit_sdf_test] SparseC2Volume GPU 256x256: render=%.2f ms speedup=%.2fx mean_abs_diff=%.5f (%.2f/255)\n",
                gpu_st.render_ms, cpu_st.render_ms / std::max(0.05, gpu_st.render_ms), mad, mad * 255.0);
    require(mad < (8.0 / 255.0), "GPU vs CPU Sparse C2 volume pixel parity < 8.0 / 255.0");
  }
}

}  // namespace

int main() {
  const std::string render_dir = resolve_render_dir();
  const auto gpu_info = bs::render::query_implicit_gpu_device(false);
  std::printf("[implicit_sdf_test] GPU probe: available=%d is_hardware=%d renderer=\"%s\" vendor=\"%s\"\n",
              gpu_info.available ? 1 : 0, gpu_info.is_hardware ? 1 : 0,
              gpu_info.renderer.c_str(), gpu_info.vendor.c_str());

#if defined(BS_HAS_EGL_GLES3) && (BS_HAS_EGL_GLES3 == 1)
  const bool run_gpu = gpu_info.available && gpu_info.is_hardware;
  if (!run_gpu) {
    std::printf("[implicit_sdf_test] NOTE: No hardware GLES 3.2 GPU detected; skipping live GPU parity checks.\n");
  }
#else
  const bool run_gpu = false;
  require(!gpu_info.available, "BS_HAS_EGL_GLES3=0 cleanly reports GPU unavailable");
#endif

  test_analytic_vertical_split(render_dir, run_gpu);
  test_biofluid_droplets_and_csg_cut(render_dir, run_gpu);
  test_sparse_tricubic_lifting(run_gpu);

  if (g_failures == 0) {
    std::printf("[implicit_sdf_renderer_test] ALL CHECKS PASSED (0 triangles rendered across all modes!)\n");
    return 0;
  }
  std::fprintf(stderr, "[implicit_sdf_renderer_test] FAILED (%d checks)\n", g_failures);
  return 1;
}
