// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Native C++26 GPU Photorealistic Osteology Studio Offline Renderer (`bs_studio_render`).
 *
 * Uses EGL 1.5 + OpenGL ES 3.2 (headless pbuffer/surfaceless context) + Progressive Engine's
 * cross-platform `fs::encodePng` to render any parametric adult skeleton or isolated bone
 * specimen at arbitrary resolutions (1080p, 4K, 8K) using the exact 4-pass studio PBR pipeline
 * (`2048px Soft PCF Shadows + MRT HDR + Dual-Scale SSAO + Optical Bloom + Single-Gamma AgX + FXAA`).
 *
 * Usage:
 *   ./bs_studio_render --target CraniumMandible --out skull_4k.png --width 1920 --height 1080 \
 *                      --preset studio --age 23 --sex female --yaw 22 --pitch 6 --dist 2.35
 */

#include "studio_render_common.h"

using namespace bs::studio_render_detail;

int main(int argc, char** argv) {
  EvalContext ctx{};
  auto& opts = ctx.opts;
  auto& assets = ctx.assets;
  // Aliases onto the parsed options (auto& keeps every const qualification).
  auto& target_name = opts.target_name; auto& ssm_path = opts.ssm_path; auto& width = opts.width;
  auto& height = opts.height; auto& age_years = opts.age_years; auto& is_male = opts.is_male;
  auto& side_by_side = opts.side_by_side; auto& quartet_mode = opts.quartet_mode;
  auto& xray_mode = opts.xray_mode; auto& character_slug = opts.character_slug;
  auto& sex_explicit = opts.sex_explicit; auto& age_explicit = opts.age_explicit;
  auto& gwas_profile_slug = opts.gwas_profile_slug;

  init_render_options(opts);
  if (!apply_cli_args(opts, argc, argv)) return 1;

  // 1. Evaluate live parametric adult skeleton(s) from 102-adult clinical CT SSM (or parametric fallback)
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  const auto target = (side_by_side || quartet_mode) ? bs::anatomy::BoneIsolationTarget::FullSkeleton206 : parse_target(target_name);
  if (quartet_mode) target_name = "Quartet_FullAndViscera_FM_206";
  else if (side_by_side) target_name = "SideBySide_FemaleMale_206";

  // Resolve optional curated HumanGenotype preset (12 adult Baunatal characters + Fitzpatrick I-VI)
  bs::HumanGenotype active_gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
  bool has_character_preset = false;
  if (!character_slug.empty()) {
    bs::CharacterGenotypePreset cp{};
    if (bs::parse_character_genotype_preset(character_slug, cp)) {
      active_gt = bs::make_character_genotype_preset(cp);
      has_character_preset = true;
      if (!sex_explicit) is_male = (active_gt.sex == bs::BiologicalSex::Male);
      if (!age_explicit) age_years = active_gt.age_years;
    }
  }
  if (!gwas_profile_slug.empty()) {
    if (bs::physiology::apply_gwas_risk_preset(gwas_profile_slug, active_gt)) {
      const auto prs = bs::physiology::evaluate_gwas_prs(active_gt);
      std::printf("[bs_studio_render] Stage 4.30 GWAS PRS profile '%s': cardioZ=%+.2f autoZ=%+.2f neuroZ=%+.2f pulmZ=%+.2f\n",
                  gwas_profile_slug.c_str(), prs.composite_cardiometabolic_z, prs.composite_autoimmune_z,
                  prs.composite_neurodegen_z, prs.composite_pulmonary_z);
    }
  }


  ctx.ssm = &ssm;
  ctx.has_ssm = has_ssm;
  ctx.target = target;
  ctx.active_gt = &active_gt;
  ctx.has_character_preset = has_character_preset;

  bs::anatomy::ProceduralSkeleton skel;
  std::vector<std::array<float, 3>> head_centers;
  build_lineup(ctx, skel, head_centers);

  MeshBuffers mb;
  if (!flatten_skeleton(skel, head_centers, opts, mb)) return 1;

  // Continuous-state dynamic hair & body animation sequence renderer (`--anim <clip>`)
  if (!opts.anim_clip.empty()) {
    return render_pathtraced_animation(ctx, skel, mb) ? 0 : 1;
  }

  // Phase RT1: Offline CPU Monte Carlo Path Tracer (zero EGL/GL dependency!)
  if (opts.pathtrace) {
    return render_pathtraced_output(opts, assets, skel, mb) ? 0 : 1;
  }

  GlSession gl = create_gl_context();
  if (gl.dpy == EGL_NO_DISPLAY || gl.ctx == EGL_NO_CONTEXT) return 1;
  const GlPrograms pr = create_gl_programs(xray_mode, ctx.opaque_living_skin_strip);
  const GlMesh mesh = create_gl_mesh(mb, opts, assets);
  const RenderTargets rt = create_render_targets(width, height, xray_mode, pr.p_sssss);
  const CameraState cam = create_camera(opts, mb);
  render_passes(opts, assets, pr, mesh, rt, cam, mb);

  if (!write_png_output(opts, rt, mb)) return 1;
  teardown_gl(gl);
  return 0;
}
