// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unit test: Hardware-Accelerated OpenGL ES 3.2 GPU Compute Path Tracer Verification.
 *
 * Verifies:
 *   1. Headless EGL 1.5 hardware GPU detection (`available && is_hardware`, skipping software renderers)
 *   2. Multi-material SAH BVH scene (HumanSkin sphere + native cylindrical PtHairSeg strands +
 *      Cloth + Metal boxes + floor plane + ProceduralSkinMapPack textures) at 256x256, 16 spp:
 *      - Zero NaN/Inf pixels (`non_finite_pixels == 0`)
 *      - Physically plausible luminance and warm skin chroma (`R > B`)
 *      - Native cylindrical hair strands visibly hit & shaded (verified vs hairless reference)
 *      - Cross-frame `skin_maps` texture caching on repeated `render_frame` calls
 *      - Direct GPU Compute vs multi-threaded CPU trace timing benchmark
 *   3. Backlit thin 4 mm HumanSkin slab exhibits physical volumetric RW-SSS (`R > G > B`)
 *   4. Snell dielectric cornea refraction illuminates blue iris beneath with zero NaNs
 */
#include "render/pathtracer/pt_gpu_compute.h"
#include "render/pathtracer/pt_scene.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[gpu_pathtracer_test] FAIL: %s\n", msg);
    ++g_fail;
  }
}

void add_quad_to_mesh(
    bs::anatomy::ProceduralBoneMesh& mesh,
    std::array<float, 3> a,
    std::array<float, 3> b,
    std::array<float, 3> c,
    std::array<float, 3> d,
    std::array<float, 3> n,
    std::array<float, 2> uv_val = {0.5f, 0.5f}) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const std::array<std::array<float, 3>, 4> pts = {a, b, c, d};
  for (const auto& p : pts) {
    mesh.positions.push_back(p[0]);
    mesh.positions.push_back(p[1]);
    mesh.positions.push_back(p[2]);
    mesh.normals.push_back(n[0]);
    mesh.normals.push_back(n[1]);
    mesh.normals.push_back(n[2]);
    mesh.vertex_uv.push_back(uv_val[0]);
    mesh.vertex_uv.push_back(uv_val[1]);
    mesh.vertex_ao.push_back(235u);
  }
  mesh.indices.push_back(base + 0u);
  mesh.indices.push_back(base + 1u);
  mesh.indices.push_back(base + 2u);
  mesh.indices.push_back(base + 0u);
  mesh.indices.push_back(base + 2u);
  mesh.indices.push_back(base + 3u);
}

bs::anatomy::ProceduralBoneMesh make_uv_sphere(
    std::array<float, 3> center,
    float radius,
    int rings,
    int segs,
    bs::anatomy::BoneMaterialKind mat) {
  bs::anatomy::ProceduralBoneMesh mesh{};
  mesh.name = "TestSphere";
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
      mesh.vertex_uv.push_back(0.25f + 0.50f * u);
      mesh.vertex_uv.push_back(0.25f + 0.50f * (1.0f - v));
      mesh.vertex_ao.push_back(232u);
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

bs::anatomy::ProceduralBoneMesh make_box_mesh(
    std::array<float, 3> center,
    std::array<float, 3> half_ext,
    bs::anatomy::BoneMaterialKind mat) {
  bs::anatomy::ProceduralBoneMesh mesh{};
  mesh.name = "TestBox";
  mesh.material = mat;
  const float x0 = center[0] - half_ext[0], x1 = center[0] + half_ext[0];
  const float y0 = center[1] - half_ext[1], y1 = center[1] + half_ext[1];
  const float z0 = center[2] - half_ext[2], z1 = center[2] + half_ext[2];
  add_quad_to_mesh(mesh, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, {0, 0, 1});
  add_quad_to_mesh(mesh, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, {0, 0, -1});
  add_quad_to_mesh(mesh, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, {-1, 0, 0});
  add_quad_to_mesh(mesh, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {1, 0, 0});
  add_quad_to_mesh(mesh, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, {0, 1, 0});
  add_quad_to_mesh(mesh, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, {0, -1, 0});
  return mesh;
}

bs::anatomy::ProceduralBoneMesh make_hair_crown_curves(std::array<float, 3> center, float radius) {
  bs::anatomy::ProceduralBoneMesh mesh{};
  mesh.name = "TestHairCurves";
  mesh.material = bs::anatomy::BoneMaterialKind::HairStrand;
  constexpr int kStrands = 64;
  constexpr int kSegsPerStrand = 8;
  constexpr float kPi = 3.14159265358979323846f;
  for (int s = 0; s < kStrands; ++s) {
    const float f = static_cast<float>(s) / static_cast<float>(kStrands - 1);
    const float az = -0.85f + 1.70f * f;
    const float z_off = 0.03f + 0.04f * std::cos(az * 1.4f);
    for (int k = 0; k < kSegsPerStrand; ++k) {
      const float t0 = static_cast<float>(k) / static_cast<float>(kSegsPerStrand);
      const float t1 = static_cast<float>(k + 1) / static_cast<float>(kSegsPerStrand);
      auto eval_pt = [&](float t) -> std::array<float, 3> {
        const float arc = (0.12f + 0.72f * t) * kPi * 0.5f;
        const float r_c = radius + 0.012f + 0.018f * t;
        const float x = center[0] + std::sin(az) * r_c * (0.45f + 0.65f * t);
        const float y = center[1] + std::cos(arc) * (radius + 0.032f) + 0.025f * (1.0f - t);
        const float z = center[2] + z_off + std::sin(t * 4.0f + f * 6.0f) * 0.008f;
        return {x, y, z};
      };
      bs::anatomy::HairCurveSeg seg{};
      seg.p0 = eval_pt(t0);
      seg.p1 = eval_pt(t1);
      seg.r0 = 0.0022f * (1.0f - 0.35f * t0);
      seg.r1 = 0.0022f * (1.0f - 0.35f * t1);
      seg.ao0 = 0.40f + 0.50f * t0;
      seg.ao1 = 0.40f + 0.50f * t1;
      seg.mat_id = static_cast<uint8_t>((s % 9 == 0) ? bs::anatomy::BoneMaterialKind::HairStrandGray
                                                     : bs::anatomy::BoneMaterialKind::HairStrand);
      mesh.hair_curves.push_back(seg);
    }
  }
  return mesh;
}

bs::render::ProceduralSkinMapPack make_test_skin_maps() {
  bs::render::ProceduralSkinMapPack maps{};
  maps.face_res = 64;
  maps.eye_res = 64;
  const size_t n4 = static_cast<size_t>(maps.face_res) * static_cast<size_t>(maps.face_res) * 4u;
  const size_t n1 = static_cast<size_t>(maps.face_res) * static_cast<size_t>(maps.face_res);
  maps.face_chromo_rgba.resize(n4);
  maps.face_micro_rgba.resize(n4);
  maps.face_pheo_u8.resize(n1, 134u);
  maps.eye_iris_sclera_rgba.resize(n4);
  for (int y = 0; y < maps.face_res; ++y) {
    for (int x = 0; x < maps.face_res; ++x) {
      const size_t idx = static_cast<size_t>(y * maps.face_res + x) * 4u;
      maps.face_chromo_rgba[idx + 0u] = 132u;
      maps.face_chromo_rgba[idx + 1u] = 128u;
      maps.face_chromo_rgba[idx + 2u] = 12u;
      maps.face_chromo_rgba[idx + 3u] = 0u;
      maps.face_micro_rgba[idx + 0u] = static_cast<uint8_t>(128 + ((x & 3) - 1) * 4);
      maps.face_micro_rgba[idx + 1u] = static_cast<uint8_t>(128 + ((y & 3) - 1) * 4);
      maps.face_micro_rgba[idx + 2u] = 220u;
      maps.face_micro_rgba[idx + 3u] = 140u;
      maps.eye_iris_sclera_rgba[idx + 0u] = 42u;
      maps.eye_iris_sclera_rgba[idx + 1u] = 110u;
      maps.eye_iris_sclera_rgba[idx + 2u] = 185u;
      maps.eye_iris_sclera_rgba[idx + 3u] = 235u;
    }
  }
  return maps;
}

void test_hardware_detection_and_multi_material_scene() {
  const auto info = bs::render::query_pt_gpu_device(false);
  std::printf("[gpu_pathtracer_test] GPU probe: available=%d is_hardware=%d renderer=\"%s\" vendor=\"%s\" version=\"%s\"\n",
              info.available ? 1 : 0,
              info.is_hardware ? 1 : 0,
              info.renderer.c_str(),
              info.vendor.c_str(),
              info.version.c_str());
  check(info.available && info.is_hardware, "Hardware GPU detected over headless EGL 1.5 + GLES 3.2");
  if (!info.available) return;

  bs::anatomy::ProceduralSkeleton skel_with_hair{};
  skel_with_hair.landmarks.standing_floor_y = 0.0f;
  skel_with_hair.parts.push_back(make_uv_sphere({0.0f, 0.24f, 0.0f}, 0.13f, 20, 28, bs::anatomy::BoneMaterialKind::HumanSkin));
  skel_with_hair.parts.push_back(make_box_mesh({0.23f, 0.11f, -0.04f}, {0.07f, 0.11f, 0.07f}, bs::anatomy::BoneMaterialKind::ClothLayer1Shirt));
  skel_with_hair.parts.push_back(make_box_mesh({-0.23f, 0.11f, -0.04f}, {0.06f, 0.11f, 0.06f}, bs::anatomy::BoneMaterialKind::GearMetalHardware));
  skel_with_hair.parts.push_back(make_hair_crown_curves({0.0f, 0.24f, 0.0f}, 0.13f));

  bs::anatomy::ProceduralSkeleton skel_no_hair = skel_with_hair;
  skel_no_hair.parts.pop_back();

  const auto scene = bs::render::build_pathtracer_scene(skel_with_hair);
  const auto scene_no_hair = bs::render::build_pathtracer_scene(skel_no_hair);
  check(scene.tris.size() > 500u && scene.hair_segs.size() == 512u && !scene.nodes.empty(),
        "Synthetic scene BVH built with triangles + native hair curves");

  const auto skin_maps = make_test_skin_maps();

  bs::render::PtCamera cam{};
  cam.eye = {0.0f, 0.28f, 0.92f};
  cam.target = {0.0f, 0.22f, 0.0f};
  cam.up = {0.0f, 1.0f, 0.0f};
  cam.fov_deg = 36.0f;
  cam.aperture_radius_m = 0.002f;
  cam.film_grain_01 = 0.0f;

  bs::render::PtRenderOptions opt{};
  opt.width = 256;
  opt.height = 256;
  opt.spp = 16;
  opt.max_bounces = 5;
  opt.render_floor_plane = true;
  opt.floor_y_m = 0.0f;
  opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
  opt.enable_random_walk_sss = true;
  opt.enable_denoiser = true;
  opt.hair.hair_color = {0.14f, 0.08f, 0.04f, 0.60f};
  opt.cloth.cloth_color1 = {0.18f, 0.42f, 0.56f, 0.40f};
  opt.skin_maps = &skin_maps;

  std::vector<uint8_t> gpu_rgba;
  std::vector<uint8_t> gpu_rgba_cached;
  std::vector<uint8_t> gpu_no_hair_rgba;
  std::vector<uint8_t> cpu_rgba;
  bs::render::PtRenderStats gpu_st{};
  bs::render::PtRenderStats gpu_cached_st{};
  bs::render::PtRenderStats gpu_nh_st{};
  bs::render::PtRenderStats cpu_st{};

  check(bs::render::render_pathtraced_frame_gpu(scene, cam, opt, gpu_rgba, &gpu_st, false),
        "GPU Compute render_frame succeeded (pass 1)");
  check(bs::render::render_pathtraced_frame_gpu(scene, cam, opt, gpu_rgba_cached, &gpu_cached_st, false),
        "GPU Compute render_frame succeeded (pass 2 cached skin_maps)");
  check(bs::render::render_pathtraced_frame_gpu(scene_no_hair, cam, opt, gpu_no_hair_rgba, &gpu_nh_st, false),
        "GPU Compute hairless reference render succeeded");
  check(bs::render::render_pathtraced_frame(scene, cam, opt, cpu_rgba, &cpu_st),
        "CPU reference render succeeded");

  check(gpu_rgba.size() == 256u * 256u * 4u, "GPU output buffer has expected RGBA8 size");
  check(gpu_st.non_finite_pixels == 0u && gpu_cached_st.non_finite_pixels == 0u, "GPU output has 0 non-finite pixels");
  check(gpu_st.rays_traced > 100000u, "GPU traced > 100k rays");
  check(gpu_st.mean_luminance > 0.05f && gpu_st.mean_luminance < 8.0f, "GPU mean luminance in physically plausible range");

  // Verify skin sphere center exhibits warm skin tone (R > B)
  double sk_r = 0.0, sk_g = 0.0, sk_b = 0.0;
  int sk_cnt = 0;
  for (int y = 112; y < 144; ++y) {
    for (int x = 112; x < 144; ++x) {
      const size_t i = static_cast<size_t>(y * 256 + x) * 4u;
      sk_r += gpu_rgba[i + 0u];
      sk_g += gpu_rgba[i + 1u];
      sk_b += gpu_rgba[i + 2u];
      ++sk_cnt;
    }
  }
  sk_r /= sk_cnt; sk_g /= sk_cnt; sk_b /= sk_cnt;

  // Verify hair strands visibly changed pixels in upper crown band vs hairless render
  double hair_diff_sum = 0.0;
  int hair_changed_px = 0;
  for (int y = 32; y < 120; ++y) {
    for (int x = 64; x < 192; ++x) {
      const size_t i = static_cast<size_t>(y * 256 + x) * 4u;
      const double dr = std::fabs(static_cast<double>(gpu_rgba[i + 0u]) - static_cast<double>(gpu_no_hair_rgba[i + 0u]));
      const double dg = std::fabs(static_cast<double>(gpu_rgba[i + 1u]) - static_cast<double>(gpu_no_hair_rgba[i + 1u]));
      const double db = std::fabs(static_cast<double>(gpu_rgba[i + 2u]) - static_cast<double>(gpu_no_hair_rgba[i + 2u]));
      const double d = (dr + dg + db) / 3.0;
      hair_diff_sum += d;
      if (d > 10.0) ++hair_changed_px;
    }
  }

  std::printf("[gpu_pathtracer_test] 256x256 @ 16 spp (%zu tris, %zu hair segs, %zu BVH nodes):\n",
              scene.tris.size(), scene.hair_segs.size(), scene.nodes.size());
  std::printf("  GPU trace_ms=%.2f ms (cached=%.2f ms) | CPU trace_ms=%.2f ms | speedup=%.2fx\n",
              gpu_st.trace_ms, gpu_cached_st.trace_ms, cpu_st.trace_ms,
              cpu_st.trace_ms / std::max(0.01, gpu_cached_st.trace_ms));
  std::printf("  GPU rays=%llu luma=%.3f non_finite=%zu | CPU rays=%llu luma=%.3f\n",
              static_cast<unsigned long long>(gpu_st.rays_traced), gpu_st.mean_luminance, gpu_st.non_finite_pixels,
              static_cast<unsigned long long>(cpu_st.rays_traced), cpu_st.mean_luminance);
  std::printf("  Skin center RGB=(%.1f, %.1f, %.1f) | Hair changed_px=%d (mean_delta=%.2f)\n",
              sk_r, sk_g, sk_b, hair_changed_px, hair_diff_sum / (88.0 * 128.0));

  check(sk_r > 40.0 && sk_r > sk_b, "GPU skin sphere renders warm flesh tone (R > B)");
  check(hair_changed_px > 200, "GPU native cylindrical hair curves visibly intersect & shade crown region");
  check(gpu_rgba == gpu_rgba_cached, "GPU deterministic cached skin_maps pass matches pass 1 bit-for-bit");
}

void test_gpu_backlit_sss_and_cornea() {
  // 1. Backlit 4 mm HumanSkin slab -> physical ruby-red R > G > B transmission
  bs::anatomy::ProceduralSkeleton skel_slab{};
  skel_slab.parts.push_back(make_box_mesh({0.0f, 0.0f, 0.0f}, {0.08f, 0.08f, 0.002f}, bs::anatomy::BoneMaterialKind::HumanSkin));
  const auto sc_slab = bs::render::build_pathtracer_scene(skel_slab);

  bs::render::PtCamera cam{};
  cam.eye = {0.0f, 0.0f, 0.25f};
  cam.target = {0.0f, 0.0f, 0.0f};
  cam.fov_deg = 28.0f;
  cam.aperture_radius_m = 0.0f;
  cam.film_grain_01 = 0.0f;

  bs::render::PtRenderOptions opt{};
  opt.width = 64;
  opt.height = 64;
  opt.spp = 24;
  opt.max_bounces = 5;
  opt.render_floor_plane = false;
  opt.hdri = bs::render::PtHdriPreset::GoldenHourOutdoor;
  opt.light_yaw_deg = 180.0f;
  opt.enable_random_walk_sss = true;
  opt.enable_denoiser = false;

  std::vector<uint8_t> rgba;
  bs::render::PtRenderStats st{};
  check(bs::render::render_pathtraced_frame_gpu(sc_slab, cam, opt, rgba, &st, false), "GPU backlit SSS slab render");
  check(st.non_finite_pixels == 0u, "GPU backlit SSS slab zero NaN/Inf");

  double mr = 0.0, mg = 0.0, mb = 0.0;
  int cnt = 0;
  for (int y = 24; y < 40; ++y) {
    for (int x = 24; x < 40; ++x) {
      const size_t i = static_cast<size_t>(y * 64 + x) * 4u;
      mr += rgba[i + 0u];
      mg += rgba[i + 1u];
      mb += rgba[i + 2u];
      ++cnt;
    }
  }
  mr /= cnt; mg /= cnt; mb /= cnt;
  std::printf("[gpu_pathtracer_test] GPU backlit 4mm skin RW-SSS RGB=(%.1f, %.1f, %.1f)\n", mr, mg, mb);
  check(mr > 35.0 && mr > mg && mg > mb, "GPU RW-SSS backlit skin exhibits R > G > B transmission");

  // 2. Cornea refraction onto blue iris behind dome
  bs::anatomy::ProceduralSkeleton skel_eye{};
  bs::anatomy::ProceduralBoneMesh iris{};
  iris.material = bs::anatomy::BoneMaterialKind::IrisBlue;
  add_quad_to_mesh(iris, {-0.02f, -0.02f, 0.0f}, {0.02f, -0.02f, 0.0f}, {0.02f, 0.02f, 0.0f}, {-0.02f, 0.02f, 0.0f},
                   {0.0f, 0.0f, 1.0f}, {0.72f, 0.50f});
  bs::anatomy::ProceduralBoneMesh cornea{};
  cornea.material = bs::anatomy::BoneMaterialKind::CorneaRefractiveDome;
  add_quad_to_mesh(cornea, {-0.025f, -0.025f, 0.003f}, {0.025f, -0.025f, 0.003f}, {0.025f, 0.025f, 0.003f},
                   {-0.025f, 0.025f, 0.003f}, {0.0f, 0.0f, 1.0f}, {0.5f, 0.5f});
  skel_eye.parts.push_back(std::move(iris));
  skel_eye.parts.push_back(std::move(cornea));
  const auto sc_eye = bs::render::build_pathtracer_scene(skel_eye);

  cam.eye = {0.0f, 0.0f, 0.08f};
  cam.fov_deg = 26.0f;
  opt.spp = 16;
  opt.light_yaw_deg = 28.0f;
  opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
  opt.face.iris_color = {0.14f, 0.42f, 0.82f, 0.08f};
  opt.enable_denoiser = true;

  std::vector<uint8_t> eye_rgba;
  bs::render::PtRenderStats eye_st{};
  check(bs::render::render_pathtraced_frame_gpu(sc_eye, cam, opt, eye_rgba, &eye_st, false), "GPU cornea+iris render");
  check(eye_st.non_finite_pixels == 0u, "GPU cornea+iris zero NaN/Inf");

  double er = 0.0, eb = 0.0;
  int ecnt = 0;
  for (int y = 20; y < 44; ++y) {
    for (int x = 20; x < 44; ++x) {
      const size_t i = static_cast<size_t>(y * 64 + x) * 4u;
      er += eye_rgba[i + 0u];
      eb += eye_rgba[i + 2u];
      ++ecnt;
    }
  }
  er /= ecnt; eb /= ecnt;
  std::printf("[gpu_pathtracer_test] GPU Cornea+Iris center R=%.1f B=%.1f\n", er, eb);
  check(eb > er && eb > 30.0, "GPU Snell cornea refracts cleanly onto blue iris beneath");
}

}  // namespace

int main() {
  const auto probe = bs::render::query_pt_gpu_device(false);
  if (!probe.available || !probe.is_hardware) {
    std::printf("[gpu_pathtracer_test] SKIPPED (no hardware GLES 3.2 GPU on host; renderer='%s')\n",
                probe.renderer.c_str());
    return 0;
  }
  test_hardware_detection_and_multi_material_scene();
  test_gpu_backlit_sss_and_cornea();
  if (g_fail == 0) {
    std::printf("[gpu_pathtracer_test] ALL CHECKS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "[gpu_pathtracer_test] FAILED (%d checks)\n", g_fail);
  return 1;
}
