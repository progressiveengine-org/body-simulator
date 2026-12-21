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

  // 1. Healthy 28yo Female (default Northern/Northeastern European adult baseline, 1.68 m)
  BodyGenome female28{};
  female28.age_years = 28.0;
  female28.height_m = 1.68;
  female28.sex = BiologicalSex::Female;

  SkeletonBuildOptions opts{};
  if (export_dir.empty()) {
    // Crisp fast voxel grid during routine unit tests (brick-skipped Marching Tetrahedra!)
    opts.pelvis_voxel_mm = 3.8f;
    opts.vertebra_voxel_mm = 3.6f;
    opts.ribcage_voxel_mm = 4.2f;
    opts.cranium_voxel_mm = 3.6f;
    opts.teeth_voxel_mm = 2.0f;
    opts.limb_voxel_mm = 4.2f;
    opts.extremity_voxel_mm = 2.4f;
  } else {
    // High-resolution solo hero showcase mesh (~1.05M tris, fits WebGPU 128 MiB storage buffer!)
    opts.pelvis_voxel_mm = 3.2f;
    opts.vertebra_voxel_mm = 3.2f;
    opts.ribcage_voxel_mm = 3.2f;
    opts.cranium_voxel_mm = 2.8f;
    opts.teeth_voxel_mm = 1.6f;
    opts.limb_voxel_mm = 4.1f;
    opts.extremity_voxel_mm = 2.1f;
  }

  const auto f_skel = build_procedural_skeleton(female28, opts);
  const auto f_ap = verify_skeleton_3d_apertures(f_skel);
  const float f_stature = f_skel.landmarks.cranial_vertex_y - f_skel.landmarks.standing_floor_y;
  std::printf(
      "Female 28y skeleton: %u bones + %u teeth | %zu parts, %zu verts, %zu tris | stature=%.3fm | "
      "checks: inlet=%d obtL=%d obtR=%d iliac=%d ramus=%d canal=%d fm=%d zyg=%d scap=%d rim=%d inv206=%d\n",
      f_skel.canonical_bones_synthesized, f_skel.teeth_synthesized,
      f_skel.parts.size(), f_skel.total_vertices(), f_skel.total_triangles(), f_stature,
      f_ap.pelvic_inlet_open, f_ap.left_obturator_open, f_ap.right_obturator_open,
      f_ap.iliac_wing_solid, f_ap.inferior_ramus_closed, f_ap.lumbar_canal_open,
      f_ap.foramen_magnum_open, f_ap.zygomatic_arch_open, f_ap.scapula_blade_solid,
      f_ap.bone_rim_confirmed, f_ap.full_206_bone_inventory);

  if (f_skel.total_triangles() < 50000 || !f_ap.all_passed() || f_stature < 1.55f || f_stature > 1.80f) {
    std::fprintf(stderr, "FAIL: Female 28y 206-bone procedural skeleton failed 3D verification!\n");
    return 1;
  }

  // 2. Healthy 28yo Male (sexually dimorphic broader shoulders, narrower subpubic arch, taller 1.80 m frame)
  BodyGenome male28{};
  male28.age_years = 28.0;
  male28.height_m = 1.80;
  male28.sex = BiologicalSex::Male;

  const auto m_skel = build_procedural_skeleton(male28, opts);
  const auto m_ap = verify_skeleton_3d_apertures(m_skel);
  const float m_stature = m_skel.landmarks.cranial_vertex_y - m_skel.landmarks.standing_floor_y;
  std::printf(
      "Male   28y skeleton: %u bones + %u teeth | %zu parts, %zu verts, %zu tris | stature=%.3fm | "
      "checks: inlet=%d obtL=%d obtR=%d iliac=%d ramus=%d canal=%d fm=%d zyg=%d scap=%d rim=%d inv206=%d\n",
      m_skel.canonical_bones_synthesized, m_skel.teeth_synthesized,
      m_skel.parts.size(), m_skel.total_vertices(), m_skel.total_triangles(), m_stature,
      m_ap.pelvic_inlet_open, m_ap.left_obturator_open, m_ap.right_obturator_open,
      m_ap.iliac_wing_solid, m_ap.inferior_ramus_closed, m_ap.lumbar_canal_open,
      m_ap.foramen_magnum_open, m_ap.zygomatic_arch_open, m_ap.scapula_blade_solid,
      m_ap.bone_rim_confirmed, m_ap.full_206_bone_inventory);

  if (m_skel.total_triangles() < 50000 || !m_ap.all_passed() || m_stature <= f_stature) {
    std::fprintf(stderr, "FAIL: Male 28y 206-bone procedural skeleton failed 3D verification!\n");
    return 1;
  }

  // 3. Synthetic Full-Body Beer-Lambert Digital X-Ray Radiograph check:
  //    84yo osteopenic female MUST show strictly lower mean bone attenuation than healthy 28yo female!
  BodyGenome female84 = female28;
  female84.age_years = 84.0;
  female84.ecm.collagen_I_factor = 0.78;

  XRayViewConfig xcfg{};
  xcfg.width = export_dir.empty() ? 160u : 480u;
  xcfg.height = export_dir.empty() ? 320u : 920u;
  xcfg.region_min = {-0.38f, -0.98f, -0.22f};
  xcfg.region_max = { 0.38f,  0.86f,  0.22f};

  double att_f28 = 0.0, att_f84 = 0.0, att_m28 = 0.0;
  const auto xray_f28 = render_synthetic_skeleton_xray(female28, xcfg, &att_f28);
  const auto xray_f84 = render_synthetic_skeleton_xray(female84, xcfg, &att_f84);
  const auto xray_m28 = render_synthetic_skeleton_xray(male28, xcfg, &att_m28);

  std::printf("Synthetic Full-Body X-Ray optical depth: F28=%.4f | M28=%.4f | F84(osteopenic)=%.4f\n",
              att_f28, att_m28, att_f84);
  if (!(att_f28 > 0.10 && att_m28 > 0.10 && att_f84 < att_f28 * 0.78)) {
    std::fprintf(stderr, "FAIL: Expected 84y osteopenic X-ray attenuation (%.4f) << 28y healthy (%.4f)\n",
                 att_f84, att_f28);
    return 1;
  }

  if (!export_dir.empty()) {
    export_skeleton_obj(f_skel, export_dir + "/skeleton_female_hero.obj");
    // Export ultra-fine isolated Right Os pubis (Pubic Bone) for single-bone showcase!
    export_skeleton_obj(build_isolated_bone(female28, BoneIsolationTarget::PubicBoneRight, 1.3f),
                        export_dir + "/isolated_pubic_bone_female.obj");
    // Balanced LOD1 meshes for side-by-side dual full-body WebGPU render (<110 MiB combined)
    SkeletonBuildOptions dual_opts{};
    dual_opts.pelvis_voxel_mm = 5.0f;
    dual_opts.vertebra_voxel_mm = 4.8f;
    dual_opts.ribcage_voxel_mm = 5.4f;
    dual_opts.cranium_voxel_mm = 4.6f;
    dual_opts.teeth_voxel_mm = 2.6f;
    dual_opts.limb_voxel_mm = 5.4f;
    dual_opts.extremity_voxel_mm = 3.4f;
    export_skeleton_obj(build_procedural_skeleton(female28, dual_opts), export_dir + "/skeleton_female_dual.obj");
    export_skeleton_obj(build_procedural_skeleton(male28, dual_opts), export_dir + "/skeleton_male_dual.obj");
    write_ppm(export_dir + "/xray_full_female_28y_ap.ppm", xcfg.width, xcfg.height, xray_f28);
    write_ppm(export_dir + "/xray_full_male_28y_ap.ppm", xcfg.width, xcfg.height, xray_m28);
    write_ppm(export_dir + "/xray_full_female_84y_osteopenic_ap.ppm", xcfg.width, xcfg.height, xray_f84);

    // Close-up Clinical AP Pelvis X-Rays (Female vs Male dimorphism!)
    XRayViewConfig pelvis_cfg{};
    pelvis_cfg.width = 480u;
    pelvis_cfg.height = 400u;
    pelvis_cfg.region_min = {-0.20f, -0.24f, -0.16f};
    pelvis_cfg.region_max = { 0.20f,  0.16f,  0.16f};
    write_ppm(export_dir + "/xray_pelvis_female_28y.ppm", pelvis_cfg.width, pelvis_cfg.height,
              render_synthetic_skeleton_xray(female28, pelvis_cfg));
    write_ppm(export_dir + "/xray_pelvis_male_28y.ppm", pelvis_cfg.width, pelvis_cfg.height,
              render_synthetic_skeleton_xray(male28, pelvis_cfg));

    // Close-up Right Hand AP X-Ray (showing all 27 articulated bones!)
    XRayViewConfig hand_cfg{};
    hand_cfg.width = 360u;
    hand_cfg.height = 440u;
    const auto& hc = f_skel.landmarks.hand_r_center;
    hand_cfg.region_min = {hc[0] - 0.11f, hc[1] - 0.14f, hc[2] - 0.10f};
    hand_cfg.region_max = {hc[0] + 0.11f, hc[1] + 0.13f, hc[2] + 0.10f};
    write_ppm(export_dir + "/xray_hand_27bones.ppm", hand_cfg.width, hand_cfg.height,
              render_synthetic_skeleton_xray(female28, hand_cfg));

    // Close-up Lateral Skull + 32 Teeth + C1/C2 Dens X-Ray!
    XRayViewConfig skull_cfg{};
    skull_cfg.lateral_view = true;
    skull_cfg.width = 420u;
    skull_cfg.height = 420u;
    skull_cfg.region_min = {-0.12f, 0.50f, -0.14f};
    skull_cfg.region_max = { 0.12f, 0.80f,  0.14f};
    write_ppm(export_dir + "/xray_skull_teeth_lateral.ppm", skull_cfg.width, skull_cfg.height,
              render_synthetic_skeleton_xray(female28, skull_cfg));

    // Full-Body Lateral Standing X-Ray!
    XRayViewConfig lat_cfg = xcfg;
    lat_cfg.lateral_view = true;
    lat_cfg.width = 420u;
    lat_cfg.height = 920u;
    lat_cfg.region_min = {-0.38f, -0.98f, -0.26f};
    lat_cfg.region_max = { 0.38f,  0.86f,  0.26f};
    write_ppm(export_dir + "/xray_full_female_28y_lateral.ppm", lat_cfg.width, lat_cfg.height,
              render_synthetic_skeleton_xray(female28, lat_cfg));
  }

  std::printf("bs_skeleton_mesh_test PASSED.\n");
  return 0;
}
