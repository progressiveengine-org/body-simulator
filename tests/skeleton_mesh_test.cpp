// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace {

bool write_ppm(const std::string& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
  std::ofstream f(path, std::ios::out | std::ios::binary);
  if (!f) return false;
  f << "P6\n" << w << " " << h << "\n255\n";
  for (size_t i = 0; i < rgba.size(); i += 4u) {
    const char rgb[3] = {
        static_cast<char>(rgba[i]),
        static_cast<char>(rgba[i + 1]),
        static_cast<char>(rgba[i + 2]),
    };
    f.write(rgb, 3);
  }
  return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace bs;
  using namespace bs::anatomy;

  std::string export_dir;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--export-dir") == 0 && i + 1 < argc) {
      export_dir = argv[++i];
    }
  }

  // 1. Healthy 28yo Female (default Northern/Northeastern European adult baseline)
  BodyGenome female28{};
  female28.age_years = 28.0;
  female28.height_m = 1.68;
  female28.sex = BiologicalSex::Female;

  SkeletonBuildOptions opts{};
  if (export_dir.empty()) {
    // Fast voxel grid during routine unit tests
    opts.pelvis_voxel_mm = 4.2f;
    opts.vertebra_voxel_mm = 3.8f;
    opts.cranium_voxel_mm = 5.0f;
  } else {
    opts.pelvis_voxel_mm = 2.8f;
    opts.vertebra_voxel_mm = 2.6f;
    opts.cranium_voxel_mm = 3.6f;
  }

  const auto f_skel = build_procedural_skeleton(female28, opts);
  const auto f_ap = verify_skeleton_3d_apertures(f_skel);
  std::printf("Female 28y skeleton: %zu parts, %zu verts, %zu tris | apertures: inlet=%d obtL=%d obtR=%d iliac=%d ramus=%d canal=%d fm=%d rim=%d\n",
              f_skel.parts.size(), f_skel.total_vertices(), f_skel.total_triangles(),
              f_ap.pelvic_inlet_open, f_ap.left_obturator_open, f_ap.right_obturator_open,
              f_ap.iliac_wing_solid, f_ap.inferior_ramus_closed,
              f_ap.lumbar_canal_open, f_ap.foramen_magnum_open, f_ap.bone_rim_confirmed);

  if (f_skel.total_triangles() < 10000 || !f_ap.all_passed()) {
    std::fprintf(stderr, "FAIL: Female 28y procedural skeleton failed 3D topological aperture verification!\n");
    return 1;
  }

  // 2. Healthy 28yo Male (sexually dimorphic narrower subpubic angle, taller frame)
  BodyGenome male28{};
  male28.age_years = 28.0;
  male28.height_m = 1.80;
  male28.sex = BiologicalSex::Male;

  const auto m_skel = build_procedural_skeleton(male28, opts);
  const auto m_ap = verify_skeleton_3d_apertures(m_skel);
  std::printf("Male   28y skeleton: %zu parts, %zu verts, %zu tris | apertures: inlet=%d obtL=%d obtR=%d iliac=%d ramus=%d canal=%d fm=%d rim=%d\n",
              m_skel.parts.size(), m_skel.total_vertices(), m_skel.total_triangles(),
              m_ap.pelvic_inlet_open, m_ap.left_obturator_open, m_ap.right_obturator_open,
              m_ap.iliac_wing_solid, m_ap.inferior_ramus_closed,
              m_ap.lumbar_canal_open, m_ap.foramen_magnum_open, m_ap.bone_rim_confirmed);

  if (m_skel.total_triangles() < 10000 || !m_ap.all_passed()) {
    std::fprintf(stderr, "FAIL: Male 28y procedural skeleton failed 3D topological aperture verification!\n");
    return 1;
  }

  // 3. Synthetic Beer-Lambert Digital X-Ray Radiograph check:
  //    84yo osteopenic female MUST show strictly lower mean bone attenuation than healthy 28yo female!
  BodyGenome female84 = female28;
  female84.age_years = 84.0;
  female84.ecm.collagen_I_factor = 0.78;

  XRayViewConfig xcfg{};
  xcfg.width = export_dir.empty() ? 160u : 460u;
  xcfg.height = export_dir.empty() ? 220u : 640u;
  xcfg.region_min = {-0.23f, -0.26f, -0.18f};
  xcfg.region_max = { 0.23f,  0.84f,  0.18f};

  double att_f28 = 0.0, att_f84 = 0.0, att_m28 = 0.0;
  const auto xray_f28 = render_synthetic_skeleton_xray(female28, xcfg, &att_f28);
  const auto xray_f84 = render_synthetic_skeleton_xray(female84, xcfg, &att_f84);
  const auto xray_m28 = render_synthetic_skeleton_xray(male28, xcfg, &att_m28);

  std::printf("Synthetic X-Ray mean bone optical depth: F28=%.4f | M28=%.4f | F84(osteopenic)=%.4f\n",
              att_f28, att_m28, att_f84);
  if (!(att_f28 > 0.10 && att_m28 > 0.10 && att_f84 < att_f28 * 0.78)) {
    std::fprintf(stderr, "FAIL: Expected 84y osteopenic X-ray attenuation (%.4f) << 28y healthy (%.4f)\n",
                 att_f84, att_f28);
    return 1;
  }

  if (!export_dir.empty()) {
    export_skeleton_obj(f_skel, export_dir + "/skeleton_female_28y.obj");
    export_skeleton_obj(m_skel, export_dir + "/skeleton_male_28y.obj");
    write_ppm(export_dir + "/xray_female_28y_ap.ppm", xcfg.width, xcfg.height, xray_f28);
    write_ppm(export_dir + "/xray_male_28y_ap.ppm", xcfg.width, xcfg.height, xray_m28);
    write_ppm(export_dir + "/xray_female_84y_osteopenic_ap.ppm", xcfg.width, xcfg.height, xray_f84);

    // Also render close-up AP Pelvis X-Rays (Female vs Male dimorphism!) and Lateral Spine/Pelvis!
    XRayViewConfig pelvis_cfg{};
    pelvis_cfg.width = 480u;
    pelvis_cfg.height = 400u;
    pelvis_cfg.region_min = {-0.20f, -0.24f, -0.16f};
    pelvis_cfg.region_max = { 0.20f,  0.16f,  0.16f};
    write_ppm(export_dir + "/xray_pelvis_female_28y.ppm", pelvis_cfg.width, pelvis_cfg.height,
              render_synthetic_skeleton_xray(female28, pelvis_cfg));
    write_ppm(export_dir + "/xray_pelvis_male_28y.ppm", pelvis_cfg.width, pelvis_cfg.height,
              render_synthetic_skeleton_xray(male28, pelvis_cfg));

    XRayViewConfig lat_cfg = xcfg;
    lat_cfg.lateral_view = true;
    lat_cfg.width = 420u;
    lat_cfg.height = 640u;
    lat_cfg.region_min = {-0.22f, -0.26f, -0.22f};
    lat_cfg.region_max = { 0.22f,  0.84f,  0.22f};
    write_ppm(export_dir + "/xray_female_28y_lateral.ppm", lat_cfg.width, lat_cfg.height,
              render_synthetic_skeleton_xray(female28, lat_cfg));
  }

  std::printf("bs_skeleton_mesh_test PASSED.\n");
  return 0;
}
