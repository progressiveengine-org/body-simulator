// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Continuous-State Dynamic Hair & Body Animation Sequence Renderer (`--anim <clip>`).
 *
 * Builds the character and high-resolution procedural skin/micro-displacement maps ONCE, then
 * integrates world-space Cosserat/XPBD/FTL hair dynamics smoothly across every animation frame
 * without resetting strand velocities, writing numbered PNG frames ready for `ffmpeg` encoding.
 */
#include "studio_render_common.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bs::studio_render_detail {

bool render_pathtraced_animation(
    const EvalContext& ctx,
    const bs::anatomy::ProceduralSkeleton& skel,
    const MeshBuffers& mb) {
  const auto& opts = ctx.opts;
  const auto& assets = ctx.assets;

  bs::physics::HairAnimClip clip = bs::physics::HairAnimClip::CombinedDemo;
  if (!bs::physics::parse_hair_anim_clip(opts.anim_clip, clip)) {
    std::fprintf(stderr,
                 "[bs_studio_render] Unknown --anim clip '%s' (supported: head_shake, head_nod, hair_flip, wind_gust, torso_turn, demo).\n",
                 opts.anim_clip.c_str());
    return false;
  }

  std::string out_dir = opts.anim_out_dir;
  if (out_dir.empty()) {
    const std::filesystem::path p(opts.out_png);
    out_dir = (p.parent_path() / (p.stem().string() + "_frames")).string();
    if (out_dir.empty()) out_dir = "anim_frames";
  }
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::fprintf(stderr, "[bs_studio_render] Failed to create animation output directory '%s': %s\n",
                 out_dir.c_str(), ec.message().c_str());
    return false;
  }

  const float sx = mb.bmax[0] - mb.bmin[0];
  const float sy = mb.bmax[1] - mb.bmin[1];
  const float sz = mb.bmax[2] - mb.bmin[2];
  const float max_dim = std::max({sx, sy, sz, 1e-4f});
  const float scale_s = 1.62f / max_dim;
  const float inv_s = 1.0f / scale_s;
  const std::array<float, 3> ctr{
      0.5f * (mb.bmin[0] + mb.bmax[0]),
      0.5f * (mb.bmin[1] + mb.bmax[1]),
      0.5f * (mb.bmin[2] + mb.bmax[2]),
  };

  bs::render::PtRenderOptions pt_opt{};
  pt_opt.width = opts.width;
  pt_opt.height = opts.height;
  pt_opt.spp = opts.pt_spp;
  pt_opt.max_bounces = opts.pt_bounces;
  pt_opt.enable_denoiser = !opts.pt_no_denoise;
  // Below 24 spp, random-walk SSS routes bounce-0 SkinSss specular paths (~8-15% hit rate) into the
  // un-denoised direct_spec AOV, producing persistent 2-4 px pale speckles on shoulders, neck, and upper back.
  // Routing full skin shading through the 5-pass edge-stopping A-Trous denoiser eliminates low-SPP speckles.
  const bool low_spp_anim = (pt_opt.enable_denoiser && pt_opt.spp < 24);
  pt_opt.enable_random_walk_sss = !opts.pt_no_sss && !low_spp_anim;
  pt_opt.render_floor_plane = opts.show_grid;
  pt_opt.floor_y_m = mb.bmin[1] - 0.002f * inv_s;
  pt_opt.light_yaw_deg = opts.light_yaw_deg;
  pt_opt.age_years = static_cast<float>(opts.age_years);
  pt_opt.skin = assets.active_skin_uniforms;
  pt_opt.face = assets.active_face_uniforms;
  pt_opt.hair = assets.active_hair_uniforms;
  pt_opt.cloth = assets.active_cloth_uniforms;
  pt_opt.oral = assets.active_oral_uniforms;
  (void)bs::render::parse_pt_env_preset(opts.pt_env, pt_opt.env_preset);

  if (opts.pt_hdri_explicit) {
    (void)bs::render::parse_pt_hdri_preset(opts.pt_hdri, pt_opt.hdri);
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::CourtyardLukas) {
    pt_opt.hdri = bs::render::PtHdriPreset::CourtyardAfternoon;
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::ClinicHannah) {
    pt_opt.hdri = bs::render::PtHdriPreset::ClinicDaylight;
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::SkateparkKira) {
    pt_opt.hdri = bs::render::PtHdriPreset::SkateparkSunny;
  } else {
    if (opts.preset_idx == 5) pt_opt.hdri = bs::render::PtHdriPreset::GoldenHourOutdoor;
    else if (opts.preset_idx == 0 || opts.preset_idx == 6) pt_opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
    else pt_opt.hdri = bs::render::PtHdriPreset::OvercastDaylight;
  }

  const int total_frames = std::max(2, opts.anim_frames);
  const float fps = std::max(6.0f, opts.anim_fps);
  const float dt_frame = 1.0f / fps;
  const float duration_s = static_cast<float>(total_frames - 1) * dt_frame;

  // Fast Hardware GPU EGL/GLES 3.2 4-Pass Studio PBR Animation Path (`--anim-gl`):
  // Uses real Intel Iris Xe / AMD / NVIDIA hardware rasterization + shadows + SSSSS + SSAO + Marschner hair!
  if (opts.anim_use_gl) {
    const bs::anatomy::SkeletonRig rig = ctx.has_anim_rig
                                             ? ctx.anim_rig
                                             : bs::anatomy::extract_ct_skeleton_rig(skel);
    const bs::BodyGenome genome = ctx.has_anim_rig ? ctx.anim_genome : ctx.g;
    bs::physics::HairDynamicAnimator animator;
    if (!animator.initialize(skel, rig, genome, opts.hair_phys)) {
      std::fprintf(stderr, "[bs_studio_render] Failed to initialize HairDynamicAnimator (GL mode).\n");
      return false;
    }

    GlSession gl = create_gl_context();
    if (gl.dpy == EGL_NO_DISPLAY || gl.ctx == EGL_NO_CONTEXT) return false;
    const GlPrograms pr = create_gl_programs(opts.xray_mode, /*exterior_fast=*/true);
    GlMesh mesh = create_gl_mesh(mb, opts, assets);
    const RenderTargets rt = create_render_targets(opts.width, opts.height, opts.xray_mode, pr.p_sssss);

    std::printf("[bs_studio_render] Starting GPU EGL/GLES 3.2 animation '%s' (%d frames @ %.1f fps = %.2fs, substeps=%d, guides=%zu, strands=%zu, %dx%d) -> %s\n",
                bs::physics::hair_anim_clip_name(clip), total_frames, fps, duration_s,
                opts.anim_substeps, animator.guide_count(), animator.total_strand_count(),
                opts.width, opts.height, out_dir.c_str());
    std::fflush(stdout);

    const auto t_anim0 = std::chrono::steady_clock::now();
    bs::anatomy::ProceduralSkeleton frame_skel;
    std::vector<uint8_t> rgba(static_cast<size_t>(opts.width) * static_cast<size_t>(opts.height) * 4u);
    const std::vector<std::array<float, 3>> fixed_heads =
        (mb.num_heads > 0) ? std::vector<std::array<float, 3>>{mb.head_ctr} : std::vector<std::array<float, 3>>{};
    const int preview_frame = total_frames / 2;

    for (int f = 0; f < total_frames; ++f) {
      const float t_curr = static_cast<float>(f) * dt_frame;
      const float t_prev = (f == 0) ? 0.0f : (static_cast<float>(f - 1) * dt_frame);
      const auto hst = animator.step_and_pose_frame(
          frame_skel, t_prev, t_curr, duration_s, clip, opts.hair_phys, opts.anim_substeps,
          /*rebuild_prism_mesh=*/true);

      const auto t_gl0 = std::chrono::steady_clock::now();
      MeshBuffers frame_mb;
      if (!flatten_skeleton(frame_skel, fixed_heads, opts, frame_mb)) {
        teardown_gl(gl);
        return false;
      }
      // Lock framing bounding box to canonical rest pose so camera never zooms/jitters during hair swing!
      frame_mb.bmin = mb.bmin;
      frame_mb.bmax = mb.bmax;
      frame_mb.head_ctr = mb.head_ctr;
      frame_mb.head_ctr2 = mb.head_ctr2;
      frame_mb.num_heads = mb.num_heads;
      update_gl_mesh_buffers(mesh, frame_mb);

      const float frac = static_cast<float>(f) / static_cast<float>(std::max(1, total_frames - 1));
      RenderOptions fopts = opts;
      fopts.yaw_deg = opts.yaw_deg + opts.anim_cam_orbit_deg * frac;
      const CameraState cam = create_camera(fopts, mb);
      render_passes(fopts, assets, pr, mesh, rt, cam, frame_mb);

      glBindFramebuffer(GL_FRAMEBUFFER, rt.out_fbo);
      glPixelStorei(GL_PACK_ALIGNMENT, 1);
      glReadPixels(0, 0, opts.width, opts.height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
      const auto t_gl1 = std::chrono::steady_clock::now();

      const auto png = fs::encodePng(rgba.data(), opts.width, opts.height, /*bottomUp=*/true, 4);
      if (png.empty()) {
        std::fprintf(stderr, "[bs_studio_render] PNG encode failed on GL animation frame %d.\n", f);
        teardown_gl(gl);
        return false;
      }

      std::ostringstream fn;
      fn << "frame_" << std::setw(4) << std::setfill('0') << f << ".png";
      const std::filesystem::path frame_path = std::filesystem::path(out_dir) / fn.str();
      std::ofstream ofs(frame_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
      ofs.close();

      if (f == preview_frame && !opts.out_png.empty()) {
        std::ofstream pofs(opts.out_png, std::ios::binary);
        pofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        pofs.close();
      }

      const double gl_ms = std::chrono::duration<double, std::milli>(t_gl1 - t_gl0).count();
      std::printf("[bs_studio_render] Anim-GL %03d/%03d t=%4.2fs | hair(sim=%4.0fms lag=%5.1f/%5.1fmm strain=%.2f%% push=%zu) | gpu_pbr=%4.0fms\n",
                  f + 1, total_frames, t_curr, hst.sim_ms, hst.mean_tip_lag_mm, hst.max_tip_lag_mm,
                  hst.max_length_strain_pct, hst.collision_pushes, gl_ms);
      std::fflush(stdout);
    }

    teardown_gl(gl);
    const auto t_anim1 = std::chrono::steady_clock::now();
    const double total_s = std::chrono::duration<double>(t_anim1 - t_anim0).count();
    std::printf("[bs_studio_render] Completed %d GPU-GL animation frames in %.2fs (%.2fs/frame) -> %s\n",
                total_frames, total_s, total_s / static_cast<double>(total_frames), out_dir.c_str());
    return true;
  }

  // Synthesize procedural skin/eye maps and apply 4x watertight head micro-displacement ONCE in canonical rest pose!
  bs::render::ProceduralSkinMapPack skin_maps{};
  bs::anatomy::ProceduralSkeleton anim_rest = skel;
  if (opts.has_skin_map_params && !opts.disable_skin_maps) {
    skin_maps = bs::render::synthesize_procedural_skin_maps(assets.active_skin_map_params);
    pt_opt.skin_maps = &skin_maps;
    bs::render::MicroDisplacementOptions md_opt{};
    md_opt.subdivide_head_4x = true;
    md_opt.age_years = static_cast<float>(opts.age_years);
    md_opt.elastosis_01 = assets.active_skin_map_params.elastosis_01;
    const auto md_rep = bs::render::apply_head_micro_displacement(anim_rest, skin_maps, md_opt);
    if (md_rep.executed) {
      std::printf("[bs_studio_render] Anim rest Phase RT2 Micro-Displacement: Skin_HeadFace %zu->%zu tris, max_disp=%.2fmm\n",
                  md_rep.tris_before, md_rep.tris_after, md_rep.max_disp_mm);
    }
  }

  const bs::anatomy::SkeletonRig rig = ctx.has_anim_rig
                                           ? ctx.anim_rig
                                           : bs::anatomy::extract_ct_skeleton_rig(anim_rest);
  const bs::BodyGenome genome = ctx.has_anim_rig ? ctx.anim_genome : ctx.g;
  // Refresh harmonic neck-collar LBS weights on 4x-subdivided Skin_HeadFace and sync Hair_Scalp under-cap
  // neck weights 1:1 with Skin_HeadFace so axial head rotation never shears the cap through the neck skin.
  bs::anatomy::assign_skeleton_joint_ids(anim_rest, rig);
  // At low animation SPP (< 24) and <= 1080p, 40-um facial vellus cylinders are sub-pixel Nyquist aliasers
  // that bypass A-Trous denoising via detail_edge and cause 1-px cheek/jawline confetti; strip them cleanly.
  if (low_spp_anim && std::max(opts.width, opts.height) <= 1080) {
    std::erase_if(anim_rest.parts, [](const bs::anatomy::ProceduralBoneMesh& p) {
      return p.name == "Hair_FacialVellus";
    });
  }

  bs::physics::HairDynamicAnimator animator;
  if (!animator.initialize(anim_rest, rig, genome, opts.hair_phys)) {
    std::fprintf(stderr, "[bs_studio_render] Failed to initialize HairDynamicAnimator.\n");
    return false;
  }

  // Optional persistent hardware GPU Compute Path Tracer engine (keeps EGL context, compute shader & skin maps cached!).
  bs::render::PtGpuComputeEngine gpu_pt;
  bool use_gpu_pt = false;
  if (opts.pt_use_gpu) {
    if (gpu_pt.initialize(opts.pt_gpu_allow_sw)) {
      use_gpu_pt = true;
      std::printf("[bs_studio_render] Anim GPU Compute Path Tracer active: %s (%s)\n",
                  gpu_pt.device_info().renderer.c_str(), gpu_pt.device_info().version.c_str());
    } else {
      std::printf("[bs_studio_render] Anim GPU Compute unavailable; falling back to multi-threaded CPU path tracer.\n");
    }
  }

  std::printf("[bs_studio_render] Starting %s dynamic animation '%s' (%d frames @ %.1f fps = %.2fs, substeps=%d, guides=%zu, strands=%zu, %dx%d %d spp) -> %s\n",
              use_gpu_pt ? "GPU-PT" : "CPU-PT",
              bs::physics::hair_anim_clip_name(clip), total_frames, fps, duration_s,
              opts.anim_substeps, animator.guide_count(), animator.total_strand_count(),
              opts.width, opts.height, opts.pt_spp, out_dir.c_str());
  std::fflush(stdout);

  const auto t_anim0 = std::chrono::steady_clock::now();
  bs::anatomy::ProceduralSkeleton frame_skel;
  std::vector<uint8_t> rgba;
  const int preview_frame = total_frames / 2;

  for (int f = 0; f < total_frames; ++f) {
    const float t_curr = static_cast<float>(f) * dt_frame;
    const float t_prev = (f == 0) ? 0.0f : (static_cast<float>(f - 1) * dt_frame);
    const auto hst = animator.step_and_pose_frame(
        frame_skel, t_prev, t_curr, duration_s, clip, opts.hair_phys, opts.anim_substeps);

    const float frac = static_cast<float>(f) / static_cast<float>(std::max(1, total_frames - 1));
    const float yaw = (opts.yaw_deg + opts.anim_cam_orbit_deg * frac) * kDeg2Rad;
    const float pitch = opts.pitch_deg * kDeg2Rad;
    const std::array<float, 3> tgt_norm{opts.cam_x_off, opts.cam_y_off, opts.cam_z_off};
    const std::array<float, 3> eye_norm{
        opts.cam_x_off + std::cos(pitch) * std::sin(yaw) * opts.dist,
        opts.cam_y_off + std::sin(pitch) * opts.dist,
        opts.cam_z_off + std::cos(pitch) * std::cos(yaw) * opts.dist,
    };

    bs::render::PtCamera pt_cam{};
    pt_cam.eye = {ctr[0] + eye_norm[0] * inv_s, ctr[1] + eye_norm[1] * inv_s, ctr[2] + eye_norm[2] * inv_s};
    pt_cam.target = {ctr[0] + tgt_norm[0] * inv_s, ctr[1] + tgt_norm[1] * inv_s, ctr[2] + tgt_norm[2] * inv_s};
    pt_cam.up = {0.0f, 1.0f, 0.0f};
    pt_cam.fov_deg = opts.fov_deg;
    pt_cam.aperture_radius_m = opts.pt_aperture_mm * 0.001f;
    pt_cam.exposure_ev = opts.pt_exposure;
    pt_cam.film_grain_01 = (opts.film_grain > 1e-4f) ? opts.film_grain : 0.002f;

    if (mb.num_heads > 0 && opts.dist < 3.4f) {
      const float fx = mb.head_ctr[0] - pt_cam.eye[0];
      const float fy = (mb.head_ctr[1] + 0.008f) - pt_cam.eye[1];
      const float fz = (mb.head_ctr[2] + 0.092f) - pt_cam.eye[2];
      const float dx = pt_cam.target[0] - pt_cam.eye[0];
      const float dy = pt_cam.target[1] - pt_cam.eye[1];
      const float dz = pt_cam.target[2] - pt_cam.eye[2];
      const float dl = std::max(1e-4f, std::sqrt(dx * dx + dy * dy + dz * dz));
      const float fd = (fx * dx + fy * dy + fz * dz) / dl;
      if (fd > 0.15f) pt_cam.focus_dist_m = fd;
    }

    const auto pt_scene = bs::render::build_pathtracer_scene(frame_skel, pt_opt.env_preset, pt_opt.floor_y_m);
    bs::render::PtRenderStats rstats{};
    bool frame_ok = false;
    if (use_gpu_pt) {
      frame_ok = gpu_pt.render_frame(pt_scene, pt_cam, pt_opt, rgba, &rstats);
      if (!frame_ok) {
        std::fprintf(stderr, "[bs_studio_render] GPU Compute frame %d failed; falling back to CPU.\n", f);
        use_gpu_pt = false;
      }
    }
    if (!frame_ok && !bs::render::render_pathtraced_frame(pt_scene, pt_cam, pt_opt, rgba, &rstats)) {
      std::fprintf(stderr, "[bs_studio_render] Path tracing failed on animation frame %d.\n", f);
      return false;
    }

    const auto png = fs::encodePng(rgba.data(), opts.width, opts.height, false, 4);
    if (png.empty()) {
      std::fprintf(stderr, "[bs_studio_render] PNG encode failed on animation frame %d.\n", f);
      return false;
    }

    std::ostringstream fn;
    fn << "frame_" << std::setw(4) << std::setfill('0') << f << ".png";
    const std::filesystem::path frame_path = std::filesystem::path(out_dir) / fn.str();
    std::ofstream ofs(frame_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    ofs.close();

    if (f == preview_frame && !opts.out_png.empty()) {
      std::ofstream pofs(opts.out_png, std::ios::binary);
      pofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
      pofs.close();
    }

    std::printf("[bs_studio_render] Anim %03d/%03d t=%4.2fs | hair(sim=%4.0fms lag=%5.1f/%5.1fmm strain=%.2f%% push=%zu) | bvh=%3.0fms trace=%4.0fms denoise=%2.0fms\n",
                f + 1, total_frames, t_curr, hst.sim_ms, hst.mean_tip_lag_mm, hst.max_tip_lag_mm,
                hst.max_length_strain_pct, hst.collision_pushes,
                rstats.build_ms, rstats.trace_ms, rstats.denoise_ms);
    std::fflush(stdout);
  }

  const auto t_anim1 = std::chrono::steady_clock::now();
  const double total_s = std::chrono::duration<double>(t_anim1 - t_anim0).count();
  std::printf("[bs_studio_render] Completed %d animation frames in %.2fs (%.2fs/frame) -> %s\n",
              total_frames, total_s, total_s / static_cast<double>(total_frames), out_dir.c_str());
  return true;
}

}  // namespace bs::studio_render_detail
