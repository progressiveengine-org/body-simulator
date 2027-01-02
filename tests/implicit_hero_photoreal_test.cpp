// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Multi-Layer 100% Zero-Triangle Hero Human Verification & Showcase Test.
 *
 * Builds the ACTUAL full-fidelity Hannah Weber Moeller (`HannahMoeller` + `HannahWhiteSwimsuit`
 * + CT SSM + RBF 3D face + Gullstrand eyes + 20,000+ physical hair curves + 2048px skin maps),
 * lifts her into 4 independent C2 tricubic B-spline SDF layers (`body_skin_sdf`,
 * `face_head_hd_sdf`, `hands_feet_hd_sdf`, strictly separate `garment_sdf`) + exact analytical
 * eyes + full-density zero-triangle hair capsule BVH, permanently discards ALL triangles, and:
 *   1. Asserts `triangle_count == 0` and `triangles_traced == 0` on every render.
 *   2. Verifies strict 3D and image-space separation between white swimsuit and skin.
 *   3. Renders two HD zero-triangle PNGs:
 *        - `zero_tri_hannah_portrait_hd.png` (480x600, 16 spp)
 *        - `zero_tri_hannah_fullbody_hd.png` (420x680, 12 spp)
 */
#include "render/implicit_hero_layers.h"
#include "render/implicit_hero_pathtracer.h"
#include "render/implicit_sdf_clothing_detail.h"
#include "render/implicit_sdf_renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/clothing/cloth_tailoring_finish.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/pupil_iris_dynamics.h"
#include "physiology/skin_physiology.h"
#include "render/micro_displacement.h"
#include "render/procedural_skin_maps.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[implicit_hero_photoreal_test] FAIL: %s\n", msg);
    ++g_failures;
  } else {
    std::printf("[implicit_hero_photoreal_test] PASS: %s\n", msg);
  }
}

struct HeroHannahAssets {
  bs::anatomy::ProceduralSkeleton skel{};
  bs::physiology::SkinShaderUniforms skin_u{};
  bs::anatomy::FaceEyeShaderUniforms face_u{};
  bs::anatomy::HairShaderUniforms hair_u{};
  bs::anatomy::ClothShaderUniforms cloth_u{};
  bs::render::ProceduralSkinMapPack skin_maps{};
  float pupil_ratio_01 = 0.27f;
  float age_years = 26.0f;
};

HeroHannahAssets build_real_hannah_white_swimsuit(int skin_map_res, int eye_map_res) {
  HeroHannahAssets out{};
  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::BodyGenome g{};
  bs::apply_genotype_to_body_genome(g, gt);
  out.age_years = static_cast<float>(g.age_years);

  // Register atlas search path if launched outside repo root
  const std::string repo_ssm = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  const std::string parent_ssm = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  const std::string parent2_ssm = "../../vault_staging/openskeleton/bs_osteology_ssm.bin";
  std::string ssm_path = repo_ssm;
  if (!std::filesystem::exists(ssm_path)) {
    if (std::filesystem::exists(parent_ssm)) ssm_path = parent_ssm;
    else if (std::filesystem::exists(parent2_ssm)) ssm_path = parent2_ssm;
  }
  bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);

  bs::anatomy::OsteologySsmModel ssm{};
  const bool has_ssm = ssm.load(ssm_path);
  const auto dim = bs::anatomy::derive_dimorphism_profile(g);
  out.skel = has_ssm
                 ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, dim, true, 0.0f)
                 : bs::anatomy::build_isolated_bone(g, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.0f);

  std::printf("[implicit_hero_photoreal_test] Skeleton built (ssm=%d, parts=%zu, tris=%zu)\n",
              has_ssm ? 1 : 0, out.skel.parts.size(), out.skel.total_triangles());

  // 0. Live Skeletal Muscles (all 481 muscles so Adipose & Skin conform to sculpted deltoids, chest & legs!)
  {
    const auto rig0 = bs::anatomy::extract_ct_skeleton_rig(out.skel);
    bs::anatomy::assign_skeleton_joint_ids(out.skel, rig0);
    bs::anatomy::MuscleBuildOptions m_opt{};
    m_opt.regions = bs::anatomy::MuscleRegionMask::All;
    (void)bs::anatomy::attach_muscles_to_skeleton(out.skel, g, m_opt);
  }

  // 1. Adipose & Fascia envelope
  {
    const auto rig0 = bs::anatomy::extract_ct_skeleton_rig(out.skel);
    bs::anatomy::assign_skeleton_joint_ids(out.skel, rig0);
    bs::anatomy::AdiposeFasciaOptions af_opt{};
    af_opt.view_mode = bs::anatomy::AdiposeFasciaViewMode::FullBody;
    (void)bs::anatomy::attach_adipose_fascia_to_skeleton(out.skel, g, af_opt);
  }

  // 2. Biological Skin
  bs::anatomy::SkinBuildOptions sk_opt{};
  sk_opt.view_mode = bs::anatomy::SkinViewMode::FullBody;
  const auto sk_rep = bs::anatomy::attach_skin_to_skeleton(out.skel, g, gt, sk_opt);
  out.skin_u = sk_rep.physio.shader;

  // 3. Stage 2 Head/Face (BFAC0001 + Hannah 3D RBF sculpt) & Gullstrand Eyes
  bs::anatomy::FaceHeadBuildOptions f_opt{};
  f_opt.include_head_skin = true;
  f_opt.include_gullstrand_eyes = true;
  f_opt.include_oral_cavity = false;
  f_opt.enforce_bone_clearance = false;  // Keep Hannah RBF cheekbones/chin/lips distortion-free
  {
    bs::physiology::PupilDynamicsInput pin{};
    pin.ambient_luminance_cd_m2 = 48.0f;  // Natural ~3.7 mm overcast studio photopic pupil (studio_render_integument.cpp:211)
    pin.override_luminance = true;
    const auto pdyn = bs::physiology::evaluate_pupil_iris_dynamics(g, pin);
    f_opt.pupil_dilation_01 = pdyn.left.relative_radius_01;
    f_opt.pupil_dilation_r_01 = pdyn.right.relative_radius_01;
    f_opt.pupil_furrow_relief_01 = pdyn.shader_pupil_state[2];
    f_opt.pupil_fundus_reflex_01 = pdyn.shader_pupil_state[3];
    out.pupil_ratio_01 = pdyn.left.relative_radius_01;
  }
  (void)bs::anatomy::make_character_facial_identity(bs::CharacterGenotypePreset::HannahMoeller, &f_opt.facs);
  f_opt.override_facs = true;
  f_opt.facs.gaze_yaw_deg = 0.0f;
  f_opt.facs.gaze_pitch_deg = 0.0f;
  f_opt.facs.vergence_dist_m = 1.35f;

  const auto f_rep = bs::anatomy::attach_face_head_to_skeleton(out.skel, g, gt, f_opt);
  out.face_u = f_rep.shader;

  // 4. Full physical hair (scalp + ponytail + eyebrows + eyelashes + vellus)
  bs::anatomy::HairBuildOptions h_opt{};
  h_opt.include_scalp = true;
  h_opt.include_eyebrows = true;
  h_opt.include_eyelashes = true;
  h_opt.include_beard = false;
  h_opt.include_vellus_peach_fuzz = false;
  h_opt.include_body_pubic_hair = false;
  const auto h_rep = bs::anatomy::attach_hair_to_skeleton(out.skel, g, gt, h_opt);
  out.hair_u = h_rep.shader;

  // 5. Fleshy hands & feet with keratin nails
  bs::anatomy::ExtremityBuildOptions e_opt{};
  e_opt.include_hands = true;
  e_opt.include_feet = true;
  (void)bs::anatomy::attach_extremities_to_skeleton(out.skel, g, e_opt);

  // 6. Crisp separate White One-Piece Swimsuit (`HannahWhiteSwimsuit`)
  bs::anatomy::ClothingBuildOptions c_opt{};
  c_opt.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
  c_opt.has_live_face_landmarks = f_rep.used_face_atlas;
  c_opt.live_face_landmarks = f_rep.live_landmarks;
  c_opt.enable_cloth_xpbd = true;
  c_opt.subdivide_cloth_4x = false;
  c_opt.cloth_xpbd_substeps = 18;
  const auto c_rep = bs::anatomy::attach_clothing_and_props_to_skeleton(out.skel, g, gt, c_opt);
  out.cloth_u = c_rep.shader;

  // 7. Standing swimsuit contact indentation & finite hem bevel tailoring
  {
    bs::anatomy::SoftTissuePoseDeformOptions m1_opt{};
    m1_opt.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
    m1_opt.apply_neck_scm_tension = false;
    (void)bs::anatomy::apply_soft_tissue_pose_deform(out.skel, g, m1_opt);

    bs::anatomy::ClothTailoringFinishOptions tf_opt{};
    tf_opt.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
    (void)bs::anatomy::apply_cloth_tailoring_finish(out.skel, tf_opt);
  }

  // 8. Synthesize real Hannah biophysical skin & optical iris/sclera maps + 4x head micro-displacement
  const auto smp = bs::render::build_procedural_skin_map_params(
      g, gt, sk_rep.physio, f_rep, skin_map_res, eye_map_res);
  out.skin_maps = bs::render::synthesize_procedural_skin_maps(smp);

  bs::render::MicroDisplacementOptions md_opt{};
  md_opt.subdivide_head_4x = true;
  md_opt.age_years = static_cast<float>(g.age_years);
  md_opt.elastosis_01 = smp.elastosis_01;
  (void)bs::render::apply_head_micro_displacement(out.skel, out.skin_maps, md_opt);

  // Strip enclosed internal bones/adipose before lifting (keeps strictly exterior anatomy + garment + eyes + hair)
  std::erase_if(out.skel.parts, [](const bs::anatomy::ProceduralBoneMesh& p) {
    return !(p.name.rfind("Skin_", 0) == 0 || p.name.rfind("Clothing_", 0) == 0 ||
             p.name.rfind("Gear_", 0) == 0 || p.name.rfind("Eyes_", 0) == 0 ||
             p.name.rfind("Hair_", 0) == 0 || p.name.rfind("Auricle_", 0) == 0);
  });

  std::printf("[implicit_hero_photoreal_test] Final Hannah parts=%zu, source_tris=%zu (all to be discarded!)\n",
              out.skel.parts.size(), out.skel.total_triangles());
  for (const auto& p : out.skel.parts) {
    std::printf("    part %-24s tris=%7zu hair_curves=%7zu mat=%u\n",
                p.name.c_str(), p.indices.size() / 3u, p.hair_curves.size(),
                static_cast<unsigned>(p.material));
  }
  return out;
}

void audit_skin_garment_separation_3d(const bs::render::ImplicitHeroScene& scene) {
  // Probe vertical midline front chest where swimsuit meets skin across U-scoop neckline!
  const float x_probe = 0.0f;
  const float y_lo = scene.garment_sdf.bmin()[1] + 0.04f;
  const float y_hi = scene.garment_sdf.bmax()[1] - 0.02f;
  const float z_front = scene.garment_sdf.bmax()[2] + 0.02f;
  const float z_mid = 0.5f * (scene.garment_sdf.bmin()[2] + scene.garment_sdf.bmax()[2]);

  int separated_hits = 0;
  int crisp_transitions = 0;
  float min_gap_mm = 1e6f;
  float max_gap_mm = 0.0f;

  // March rays from +Z toward chest at 24 vertical stations
  bs::render::ImplicitHeroLayerId prev_layer = bs::render::ImplicitHeroLayerId::None;
  for (int iy = 0; iy < 32; ++iy) {
    const float y = y_lo + (y_hi - y_lo) * (static_cast<float>(iy) / 31.0f);
    float z = z_front;
    bs::render::ImplicitHeroLayerId hit_layer = bs::render::ImplicitHeroLayerId::None;
    for (int step = 0; step < 120 && z > z_mid; ++step) {
      const std::array<float, 3> p{x_probe, y, z};
      const float ds = bs::render::eval_hero_skin_sdf(scene, p);
      const float dg = bs::render::eval_hero_garment_sdf(scene, p);
      const float dm = std::min(ds, dg);
      if (dm < 1.0e-4f) {
        if (dg <= ds) {
          hit_layer = bs::render::ImplicitHeroLayerId::Garment;
          // At garment outer surface, skin MUST sit strictly behind (ds > 0.0005 m)
          if (ds > 0.0005f) {
            ++separated_hits;
            const float gap_mm = ds * 1000.0f;
            min_gap_mm = std::min(min_gap_mm, gap_mm);
            max_gap_mm = std::max(max_gap_mm, gap_mm);
          }
        } else {
          hit_layer = bs::render::ImplicitHeroLayerId::BodySkin;
        }
        break;
      }
      z -= std::max(1.0e-4f, dm * 0.9f);
    }
    if (prev_layer != bs::render::ImplicitHeroLayerId::None &&
        hit_layer != bs::render::ImplicitHeroLayerId::None &&
        prev_layer != hit_layer) {
      ++crisp_transitions;
    }
    if (hit_layer != bs::render::ImplicitHeroLayerId::None) prev_layer = hit_layer;
  }

  std::printf("[implicit_hero_photoreal_test] 3D Skin-vs-Garment audit: separated_probes=%d, gap=[%.2f..%.2f]mm, neckline_transitions=%d\n",
              separated_hits, (separated_hits > 0) ? min_gap_mm : 0.0f, max_gap_mm, crisp_transitions);
  check(separated_hits >= 8, "Garment SDF is physically separated from Body Skin SDF (zero merge!)");
  check(min_gap_mm >= 0.6f, "Garment surface sits cleanly outside skin (>= 0.6 mm clearance)");
}

void audit_sharp_garment_boundary_image(
    const std::vector<uint8_t>& rgba, int width, int height, const char* tag) {
  // Scan center torso columns for sharp white-swimsuit vs peach-skin horizontal/vertical steps
  int sharp_edges = 0;
  float max_step = 0.0f;
  const int x0 = width / 4;
  const int x1 = (width * 3) / 4;
  const int y0 = height / 4;
  const int y1 = (height * 3) / 4;

  auto px_rgb = [&](int x, int y, float& r, float& g, float& b) {
    const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
    r = static_cast<float>(rgba[i]);
    g = static_cast<float>(rgba[i + 1u]);
    b = static_cast<float>(rgba[i + 2u]);
  };
  auto is_white_cloth = [](float r, float g, float b) {
    return r > 175.0f && g > 175.0f && b > 175.0f && std::fabs(r - b) < 22.0f;
  };
  auto is_peach_skin = [](float r, float g, float b) {
    return r > 90.0f && (r - b) > 20.0f && (r - g) > 10.0f;
  };

  for (int y = y0; y + 2 < y1; ++y) {
    for (int x = x0; x + 2 < x1; ++x) {
      float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
      float r2 = 0.0f, g2 = 0.0f, b2 = 0.0f;
      px_rgb(x, y, r0, g0, b0);
      px_rgb(x + 2, y, r2, g2, b2);
      if ((is_white_cloth(r0, g0, b0) && is_peach_skin(r2, g2, b2)) ||
          (is_peach_skin(r0, g0, b0) && is_white_cloth(r2, g2, b2))) {
        ++sharp_edges;
        max_step = std::max(max_step, std::fabs((r0 - b0) - (r2 - b2)));
      }
      px_rgb(x, y + 2, r2, g2, b2);
      if ((is_white_cloth(r0, g0, b0) && is_peach_skin(r2, g2, b2)) ||
          (is_peach_skin(r0, g0, b0) && is_white_cloth(r2, g2, b2))) {
        ++sharp_edges;
        max_step = std::max(max_step, std::fabs((r0 - b0) - (r2 - b2)));
      }
    }
  }
  std::printf("[implicit_hero_photoreal_test] Image boundary audit (%s): crisp_2px_skin_cloth_edges=%d, max_chroma_step=%.1f\n",
              tag, sharp_edges, max_step);
  check(sharp_edges >= 20, "Rendered image has crisp 2px white-swimsuit vs peach-skin boundary (zero smear!)");
}

void audit_analytic_separated_garment_and_shadows() {
  namespace sd = bs::render::sdf_detail;

  auto probe_surface_z = [](const bs::render::ImplicitScene& sc, float x, float y) -> std::array<float, 3> {
    float z = 0.30f;
    for (int k = 0; k < 96 && z > -0.15f; ++k) {
      const float d = bs::render::evaluate_implicit_scene(sc, {x, y, z}).distance;
      if (d < 1.0e-4f) break;
      z -= std::max(1.0e-4f, d * 0.85f);
    }
    return {x, y, z};
  };

  auto probe_strap_peak_mm = [&](const bs::render::ImplicitScene& sc, float x_cen, float y, bool& out_hit_cloth) -> float {
    out_hit_cloth = false;
    float best_sep_mm = 0.0f;
    for (int ix = -6; ix <= 6; ++ix) {
      const float x = x_cen + 0.0012f * static_cast<float>(ix);
      const auto p = probe_surface_z(sc, x, y);
      const auto sp = bs::render::evaluate_implicit_scene(sc, p);
      if (sd::is_garment_mat_id(sp.mat_id)) {
        const float sep_mm = sd::eval_analytic_body_only_sdf(sc, p) * 1000.0f;
        if (!out_hit_cloth || sep_mm > best_sep_mm) {
          out_hit_cloth = true;
          best_sep_mm = sep_mm;
        }
      }
    }
    return best_sep_mm;
  };

  // 1. Audit BOTH HannahWhiteSwimsuit and HannahWhiteUnderwear pure zero-triangle SDF scenes!
  const sd::AnalyticGarmentStyle styles[2] = {
      sd::AnalyticGarmentStyle::HannahWhiteSwimsuit,
      sd::AnalyticGarmentStyle::HannahWhiteUnderwear,
  };
  const char* style_names[2] = {"HannahWhiteSwimsuit", "HannahWhiteUnderwear"};

  for (int si = 0; si < 2; ++si) {
    auto pose = bs::render::make_analytic_pose_preset("standing", true, 1.69f);
    pose.include_swimsuit = true;
    pose.include_hair = true;
    pose.include_eyes = true;
    sd::TorsoRigFrame rig{};
    const auto sc = sd::build_analytic_scene_styled(pose, styles[si], &rig);
    check(sc.triangle_count() == 0u, "Analytic SDF garment scene stores ZERO triangles");

    const bool is_uw = (styles[si] == sd::AnalyticGarmentStyle::HannahWhiteUnderwear);
    const auto p_pel = probe_surface_z(sc, 0.0f, rig.pelvis.pos.y + 0.005f);
    const auto p_wst = probe_surface_z(sc, 0.0f, rig.lumbar.pos.y + 0.036f);
    const auto p_ch = probe_surface_z(sc, 0.0f, rig.thorax.pos.y + 0.058f);
    const auto p_bl = probe_surface_z(sc, -0.072f, rig.thorax.pos.y + 0.066f);
    const auto p_br = probe_surface_z(sc, 0.072f, rig.thorax.pos.y + 0.066f);
    const auto p_nk = probe_surface_z(sc, 0.0f, rig.thorax.pos.y + 0.140f);
    const auto p_th = probe_surface_z(sc, -0.075f, rig.pelvis.pos.y - 0.180f);

    const auto sp_pel = bs::render::evaluate_implicit_scene(sc, p_pel);
    const auto sp_wst = bs::render::evaluate_implicit_scene(sc, p_wst);
    const auto sp_ch = bs::render::evaluate_implicit_scene(sc, p_ch);
    const auto sp_bl = bs::render::evaluate_implicit_scene(sc, p_bl);
    const auto sp_br = bs::render::evaluate_implicit_scene(sc, p_br);
    const auto sp_nk = bs::render::evaluate_implicit_scene(sc, p_nk);
    const auto sp_th = bs::render::evaluate_implicit_scene(sc, p_th);

    const float sep_pel = sd::eval_analytic_body_only_sdf(sc, p_pel) * 1000.0f;
    const float sep_wst = sd::eval_analytic_body_only_sdf(sc, p_wst) * 1000.0f;
    const float sep_ch = sd::eval_analytic_body_only_sdf(sc, p_ch) * 1000.0f;
    const float sep_bl = sd::eval_analytic_body_only_sdf(sc, p_bl) * 1000.0f;
    const float sep_br = sd::eval_analytic_body_only_sdf(sc, p_br) * 1000.0f;
    bool hit_sl = false, hit_sr = false;
    const float sep_sl = probe_strap_peak_mm(sc, -0.077f, rig.thorax.pos.y + 0.162f, hit_sl);
    const float sep_sr = probe_strap_peak_mm(sc, 0.077f, rig.thorax.pos.y + 0.162f, hit_sr);

    // Exact analytical thin-shell equation audit on covered vs exposed stations
    sd::AnalyticGarmentConfig cfg{};
    cfg.style = styles[si];
    const auto sh_bl = sd::eval_analytic_garment_shell(cfg, rig, sd::v3_of(p_bl), 0.0020f);
    const auto sh_nk = sd::eval_analytic_garment_shell(cfg, rig, sd::v3_of(p_nk), 0.0020f);
    const auto sh_wst = sd::eval_analytic_garment_shell(cfg, rig, sd::v3_of(p_wst), 0.0020f);

    std::printf("[implicit_hero_photoreal_test] Analytic %s offsets(mm): pelvis=%.2f waist=%.2f(%s) chest=%.2f bust=[%.2f,%.2f] straps=[%.2f,%.2f] shell_off=%.2f\n",
                style_names[si], sep_pel, sep_wst, sd::is_garment_mat_id(sp_wst.mat_id) ? "CLOTH" : "SKIN",
                sep_ch, sep_bl, sep_br, sep_sl, sep_sr, sh_bl.cloth_offset_m * 1000.0f);

    check(sd::is_garment_mat_id(sp_pel.mat_id) && sep_pel >= 1.2f && sep_pel <= 4.0f,
          "Analytic garment pelvis stands strictly +1.2..+4.0 mm proud of body SDF (never fused)");
    check(sd::is_garment_mat_id(sp_bl.mat_id) && sd::is_garment_mat_id(sp_br.mat_id) &&
              sep_bl >= 1.2f && sep_bl <= 4.0f && sep_br >= 1.2f && sep_br <= 4.0f,
          "Analytic garment bust cups stand strictly +1.2..+4.0 mm proud of body SDF");
    check(hit_sl && hit_sr && sep_sl >= 1.2f && sep_sl <= 4.0f && sep_sr >= 1.2f && sep_sr <= 4.0f,
          "Analytic garment shoulder straps stand strictly +1.2..+4.0 mm proud of clavicle/shoulder skin");
    check(sd::is_body_skin_mat_id(sp_nk.mat_id) && sd::is_body_skin_mat_id(sp_th.mat_id),
          "Analytic neckline chest & lower thighs expose bare skin cleanly outside garment cutouts");
    check(sh_bl.d_garment < 0.0f && sh_nk.d_garment > 0.0f && sh_bl.cloth_offset_m >= 0.0016f && sh_bl.cloth_offset_m <= 0.0028f,
          "Exact analytical thin-shell garment equation separates covered vs neckline cutout cleanly");
    if (!is_uw) {
      check(sd::is_garment_mat_id(sp_wst.mat_id) && sep_wst >= 1.2f && sep_wst <= 4.0f,
            "One-piece swimsuit waist stands strictly +1.2..+4.0 mm proud of skin");
      check(sd::is_garment_mat_id(sp_ch.mat_id) && sep_ch >= 1.2f && sep_ch <= 4.0f,
            "One-piece swimsuit chest bridge stands strictly +1.2..+4.0 mm proud of skin");
    } else {
      check(sd::is_body_skin_mat_id(sp_wst.mat_id) && sh_wst.d_garment > 0.01f,
            "Two-piece HannahWhiteUnderwear cleanly exposes bare midriff skin between bralette and panties");
    }
  }

  // 2. Render crisp CPU zero-triangle close-ups (with garment vs bare body) to verify sharp steps & true 3D contact shadows!
  auto pose = bs::render::make_analytic_pose_preset("standing", true, 1.69f);
  pose.include_swimsuit = true;
  pose.include_hair = false;
  pose.include_eyes = false;
  sd::TorsoRigFrame rig{};
  const auto sc_cloth = sd::build_analytic_scene_styled(pose, sd::AnalyticGarmentStyle::HannahWhiteSwimsuit, &rig);
  auto pose_bare = pose;
  pose_bare.include_swimsuit = false;
  const auto sc_bare = sd::build_analytic_scene_styled(pose_bare, sd::AnalyticGarmentStyle::HannahWhiteSwimsuit, nullptr);

  auto audit_boundary_and_shadow = [&](const char* region_name, float tgt_y, float dist_m) {
    bs::render::ImplicitCamera cam{};
    cam.eye = {0.0f, tgt_y + 0.01f, dist_m};
    cam.target = {0.0f, tgt_y, 0.02f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 24.0f;
    bs::render::ImplicitRenderOptions opt{};
    opt.width = 160;
    opt.height = 160;
    opt.spp = 1;
    opt.enable_soft_shadows = true;
    opt.enable_ao = true;
    opt.enable_sss = true;
    opt.render_floor_plane = false;
    std::vector<uint8_t> rgba_cloth, rgba_bare;
    bs::render::ImplicitRenderStats st_c{}, st_b{};
    const bool ok_c = bs::render::render_implicit_cpu(sc_cloth, cam, opt, rgba_cloth, &st_c);
    const bool ok_b = bs::render::render_implicit_cpu(sc_bare, cam, opt, rgba_bare, &st_b);
    check(ok_c && ok_b && st_c.triangle_count == 0u && st_b.triangle_count == 0u,
          "Analytic boundary audit CPU renders succeeded with 0 triangles");

    auto px_rgb = [&](const std::vector<uint8_t>& img, int x, int y, float& r, float& g, float& b) {
      const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(opt.width) + static_cast<size_t>(x)) * 4u;
      r = static_cast<float>(img[idx]);
      g = static_cast<float>(img[idx + 1u]);
      b = static_cast<float>(img[idx + 2u]);
    };
    auto px_luma = [&](const std::vector<uint8_t>& img, int x, int y) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      px_rgb(img, x, y, r, g, b);
      return 0.2126f * r + 0.7152f * g + 0.0722f * b;
    };
    auto is_cloth = [](float r, float g, float b) {
      return r > 155.0f && g > 155.0f && b > 155.0f && std::fabs(r - b) < 18.0f;
    };
    auto is_skin = [](float r, float g, float b) {
      return r > 80.0f && (r - b) > 16.0f && (r - g) > 8.0f;
    };

    int crisp_steps = 0;
    int shadow_px = 0;
    double sum_drop = 0.0;
    float max_drop = 0.0f;
    for (int y = 6; y + 6 < opt.height; ++y) {
      for (int x = 6; x + 6 < opt.width; ++x) {
        float rc = 0.0f, gc = 0.0f, bc = 0.0f;
        px_rgb(rgba_cloth, x, y, rc, gc, bc);
        if (!is_skin(rc, gc, bc)) continue;
        // Check if this exposed skin pixel lies within 1..3 px of the separated white garment shell!
        bool near_cloth_2px = false;
        bool near_cloth_3px = false;
        for (int dy = -3; dy <= 3 && !near_cloth_2px; ++dy) {
          for (int dx = -3; dx <= 3; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float rn = 0.0f, gn = 0.0f, bn = 0.0f;
            px_rgb(rgba_cloth, x + dx, y + dy, rn, gn, bn);
            if (is_cloth(rn, gn, bn)) {
              near_cloth_3px = true;
              if (std::abs(dx) <= 2 && std::abs(dy) <= 2) {
                near_cloth_2px = true;
                break;
              }
            }
          }
        }
        if (near_cloth_2px) ++crisp_steps;
        if (near_cloth_3px) {
          // Exact curvature-free A/B contact shadow: same skin pixel with separated garment vs bare skin!
          const float drop = px_luma(rgba_bare, x, y) - px_luma(rgba_cloth, x, y);
          if (drop > 2.0f) {
            sum_drop += static_cast<double>(drop);
            max_drop = std::max(max_drop, drop);
            ++shadow_px;
          }
        }
      }
    }
    const double mean_drop = (shadow_px > 0) ? (sum_drop / static_cast<double>(shadow_px)) : 0.0;
    std::printf("[implicit_hero_photoreal_test] Analytic %s boundary & A/B contact-shadow audit: crisp_steps=%d, shadowed_skin_px=%d, mean_drop=%.1f, peak_drop=%.1f\n",
                region_name, crisp_steps, shadow_px, mean_drop, max_drop);
    check(crisp_steps >= 40, "Analytic garment-to-skin boundary has crisp 2px step transition");
    check(shadow_px >= 24 && mean_drop >= 6.0 && max_drop >= 14.0f,
          "Separated 3D garment casts measurable contact shadow onto adjacent skin (impossible if fused!)");
  };

  audit_boundary_and_shadow("neckline_straps", rig.thorax.pos.y + 0.145f, 0.78f);
  audit_boundary_and_shadow("leg_cut", rig.pelvis.pos.y - 0.045f, 0.92f);
}

}  // namespace

int main() {
  const char* env_out = std::getenv("BS_IMPLICIT_HERO_OUT_DIR");
  const std::string out_dir =
      (env_out != nullptr && env_out[0] != '\0')
          ? std::string(env_out)
          : std::string("bs_implicit_hero_renders");
  std::filesystem::create_directories(out_dir);

  // 0. Audit pure zero-triangle analytical separated garment shell, offsets (+1.2..+4.0 mm) & real contact shadows!
  audit_analytic_separated_garment_and_shadows();

  // 1. Construct REAL Hannah Weber Moeller (`HannahMoeller` + `HannahWhiteSwimsuit` + 2048px skin maps)
  HeroHannahAssets hannah = build_real_hannah_white_swimsuit(2048, 1024);

  // 2. Lift into 4 independent high-res C2 tricubic B-spline SDF layers + eyes + hair BVH (discard ALL tris!)
  bs::render::ImplicitHeroBuildOptions bopt{};
  bopt.body_voxel_mm = 1.6f;
  bopt.face_voxel_mm = 0.55f;
  bopt.hands_feet_voxel_mm = 0.75f;
  bopt.garment_voxel_mm = 0.85f;
  bopt.garment_shell_half_mm = 0.70f;
  bopt.narrow_band_voxels = 2.2f;
  bopt.bspline_prefilter_iters = 4;
  bopt.eye_pupil_radius_01 = hannah.pupil_ratio_01;
  bopt.eye_iris_color_linear = {hannah.face_u.iris_color[0], hannah.face_u.iris_color[1], hannah.face_u.iris_color[2]};

  const bs::render::ImplicitHeroScene hero_scene =
      bs::render::build_implicit_hero_scene(hannah.skel, bopt);

  // Discard source skeleton immediately to prove rendering touches ZERO triangles!
  hannah.skel.parts.clear();
  hannah.skel.parts.shrink_to_fit();

  std::printf("[implicit_hero_photoreal_test] Zero-Triangle Hero Scene built in %.1f ms (discarded %zu tris):\n"
              "    body_skin_bricks=%zu (%.2fmm), face_hd_bricks=%zu (%.2fmm), scalp_cap_bricks=%zu (%.2fmm),\n"
              "    hands_feet_grids=%zu, garment_bricks=%zu (%.2fmm), total_bricks=%zu, total_voxels=%zu\n"
              "    eyes=%zu, hair_segments=%zu, hair_bvh_nodes=%zu, triangle_count=%zu\n",
              hero_scene.build_ms, hero_scene.source_triangles_discarded,
              hero_scene.body_skin_sdf.brick_count(), hero_scene.body_skin_sdf.voxel_size * 1000.0f,
              hero_scene.face_head_hd_sdf.brick_count(), hero_scene.face_head_hd_sdf.voxel_size * 1000.0f,
              hero_scene.scalp_cap_sdf.brick_count(), hero_scene.scalp_cap_sdf.voxel_size * 1000.0f,
              hero_scene.hands_feet_hd_sdf.size(),
              hero_scene.garment_sdf.brick_count(), hero_scene.garment_sdf.voxel_size * 1000.0f,
              hero_scene.total_active_bricks(), hero_scene.total_active_voxels(),
              hero_scene.eyes.size(), hero_scene.hair_segments.size(), hero_scene.hair_bvh.size(),
              hero_scene.triangle_count());

  check(hero_scene.triangle_count() == 0u, "ImplicitHeroScene.triangle_count() == 0");
  check(hero_scene.body_skin_sdf.valid(), "Layer 1 body_skin_sdf valid");
  check(hero_scene.face_head_hd_sdf.valid(), "Layer 2 face_head_hd_sdf valid");
  check(hero_scene.garment_sdf.valid(), "Layer 3 separate garment_sdf valid");
  check(hero_scene.hands_feet_hd_sdf.size() >= 2u, "Layer 4 hands_feet_hd_sdf valid");
  check(hero_scene.eyes.size() == 2u, "Exact dual analytical Gullstrand eyes extracted");
  check(hero_scene.hair_segments.size() >= 10000u, "Full-density zero-triangle hair curves extracted (>= 10,000)");

  audit_skin_garment_separation_3d(hero_scene);

  // Shared photorealistic render options
  bs::render::ImplicitHeroRenderOptions ropt{};
  ropt.max_bounces = 5;
  ropt.enable_random_walk_sss = true;
  ropt.enable_denoiser = true;
  ropt.floor_y_m = hero_scene.floor_y_m;
  ropt.light_yaw_deg = 28.0f;
  ropt.age_years = hannah.age_years;
  ropt.hdri = bs::render::PtHdriPreset::ClinicDaylight;
  ropt.use_studio_cyclorama = true;
  ropt.skin = hannah.skin_u;
  ropt.face = hannah.face_u;
  ropt.hair = hannah.hair_u;
  ropt.cloth = hannah.cloth_u;
  ropt.skin_maps = &hannah.skin_maps;

  // -------------------------------------------------------------------------
  // Render 1: HD Zero-Triangle Portrait (`480x600`, `16 spp`) - Head, Shoulders & Bust
  // -------------------------------------------------------------------------
  {
    const float head_cx = 0.5f * (hero_scene.head_bmin[0] + hero_scene.head_bmax[0]);
    const float head_cz = 0.5f * (hero_scene.head_bmin[2] + hero_scene.head_bmax[2]);
    const float y_top = hero_scene.head_bmax[1] + 0.048f;
    const float y_bot = hero_scene.head_bmin[1] - 0.255f;  // Shows full U-scoop swimsuit straps & upper bust
    const float span_y = y_top - y_bot;
    const float tgt_y = 0.5f * (y_top + y_bot);

    bs::render::PtCamera cam{};
    cam.fov_deg = 22.0f;  // Flattering 85mm studio portrait telephoto perspective
    const float dist = (0.5f * span_y) / std::tan(cam.fov_deg * 0.5f * 3.14159265f / 180.0f);
    cam.target = {head_cx, tgt_y, head_cz + 0.02f};
    cam.eye = {head_cx, tgt_y + 0.012f, head_cz + 0.02f + dist};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.aperture_radius_m = 0.0022f;
    if (!hero_scene.eyes.empty()) {
      cam.focus_dist_m = std::max(0.25f, cam.eye[2] - (hero_scene.eyes[0].center[2] + hero_scene.eyes[0].sclera_radius));
    }
    cam.exposure_ev = 0.22f;
    cam.film_grain_01 = 0.0025f;
    cam.vignette_01 = 0.10f;

    ropt.width = 480;
    ropt.height = 600;
    ropt.spp = 16;
    ropt.render_floor_plane = false;

    std::vector<uint8_t> rgba;
    bs::render::ImplicitHeroRenderStats st{};
    const bool ok = bs::render::render_implicit_hero_pathtraced(hero_scene, cam, ropt, rgba, &st);
    check(ok, "Portrait HD zero-triangle render succeeded");
    check(st.triangle_count == 0u && st.triangles_traced == 0u, "Portrait strictly traces ZERO triangles");
    check(st.non_finite_pixels == 0u, "Portrait has zero NaN/Inf pixels");
    check(st.skin_pixels > 20000u && st.garment_pixels > 3000u && st.hair_pixels > 8000u && st.eye_pixels > 150u,
          "Portrait hits skin, separate garment, dense hair, and dual eyes");

    const std::string png_path = out_dir + "/zero_tri_hannah_portrait_hd.png";
    check(bs::render::write_implicit_hero_png(png_path, ropt.width, ropt.height, rgba),
          "Saved zero_tri_hannah_portrait_hd.png");
    audit_sharp_garment_boundary_image(rgba, ropt.width, ropt.height, "portrait");

    std::printf("[implicit_hero_photoreal_test] Portrait (%dx%d, %d spp): tris_traced=%llu, trace=%.1fms, denoise=%.1fms, "
                "luma=%.3f, skin=%zu, garment=%zu, hair=%zu, eye=%zu -> %s\n",
                ropt.width, ropt.height, ropt.spp,
                static_cast<unsigned long long>(st.triangles_traced), st.trace_ms, st.denoise_ms,
                st.mean_luminance, st.skin_pixels, st.garment_pixels, st.hair_pixels, st.eye_pixels,
                png_path.c_str());
  }

  // -------------------------------------------------------------------------
  // Render 2: HD Zero-Triangle Full Body (`420x680`, `12 spp`) - Standing Swimsuit
  // -------------------------------------------------------------------------
  {
    const float body_cx = 0.5f * (hero_scene.body_skin_sdf.bmin()[0] + hero_scene.body_skin_sdf.bmax()[0]);
    const float body_cz = 0.5f * (hero_scene.body_skin_sdf.bmin()[2] + hero_scene.body_skin_sdf.bmax()[2]);
    const float y_top = hero_scene.bmax[1] + 0.065f;
    const float y_bot = hero_scene.floor_y_m - 0.055f;
    const float span_y = y_top - y_bot;
    const float tgt_y = 0.5f * (y_top + y_bot);

    bs::render::PtCamera cam{};
    cam.fov_deg = 30.0f;
    const float dist = (0.5f * span_y) / std::tan(cam.fov_deg * 0.5f * 3.14159265f / 180.0f);
    cam.target = {body_cx, tgt_y, body_cz};
    cam.eye = {body_cx, tgt_y + 0.03f, body_cz + dist};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.aperture_radius_m = 0.0028f;
    cam.focus_dist_m = dist;
    cam.exposure_ev = 0.26f;
    cam.film_grain_01 = 0.0025f;
    cam.vignette_01 = 0.12f;

    ropt.width = 420;
    ropt.height = 680;
    ropt.spp = 12;
    ropt.render_floor_plane = true;

    std::vector<uint8_t> rgba;
    bs::render::ImplicitHeroRenderStats st{};
    const bool ok = bs::render::render_implicit_hero_pathtraced(hero_scene, cam, ropt, rgba, &st);
    check(ok, "Full-body HD zero-triangle render succeeded");
    check(st.triangle_count == 0u && st.triangles_traced == 0u, "Full-body strictly traces ZERO triangles");
    check(st.non_finite_pixels == 0u, "Full-body has zero NaN/Inf pixels");
    check(st.skin_pixels > 20000u && st.garment_pixels > 10000u && st.hair_pixels > 600u,
          "Full-body hits skin, separate white swimsuit, and dense hair");

    const std::string png_path = out_dir + "/zero_tri_hannah_fullbody_hd.png";
    check(bs::render::write_implicit_hero_png(png_path, ropt.width, ropt.height, rgba),
          "Saved zero_tri_hannah_fullbody_hd.png");
    audit_sharp_garment_boundary_image(rgba, ropt.width, ropt.height, "fullbody");

    std::printf("[implicit_hero_photoreal_test] FullBody (%dx%d, %d spp): tris_traced=%llu, trace=%.1fms, denoise=%.1fms, "
                "luma=%.3f, skin=%zu, garment=%zu, hair=%zu, eye=%zu -> %s\n",
                ropt.width, ropt.height, ropt.spp,
                static_cast<unsigned long long>(st.triangles_traced), st.trace_ms, st.denoise_ms,
                st.mean_luminance, st.skin_pixels, st.garment_pixels, st.hair_pixels, st.eye_pixels,
                png_path.c_str());
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "[implicit_hero_photoreal_test] FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("[implicit_hero_photoreal_test] ALL CHECKS PASSED (0 triangles stored, 0 triangles traced!)\n");
  return 0;
}
