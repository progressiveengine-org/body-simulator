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

#pragma once

#include <EGL/egl.h>
#include <GLES3/gl32.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/anatomy_realism_validator.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/clothing/cloth_tailoring_finish.h"
#include "anatomy/clothing/cloth_xpbd_solver.h"
#include "anatomy/containment_audit.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/hair/hair_body_parametric.h"
#include "anatomy/histology_micro_system.h"
#include "anatomy/lacrimal_tear_system.h"
#include "anatomy/nasal_cavity_system.h"
#include "anatomy/oral_tongue_system.h"
#include "anatomy/pharynx_larynx_system.h"
#include "anatomy/ligament_system.h"
#include "anatomy/lymphatic_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/nervous_system.h"
#include "anatomy/skin_system.h"
#include "anatomy/skin_thin_shell_xpbd.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_surgery.h"
#include "core/appearance_controls.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/drivesim_cockpit_ik.h"
#include "physics/hair_dynamic_animator.h"
#include "physics/spine_and_contact_solver.h"
#include "physiology/gwas_prs_engine.h"
#include "physiology/neuro_sensory_engine.h"
#include "physiology/pupil_iris_dynamics.h"
#include "physiology/skin_physiology.h"
#include "physiology/systemic_disease_engine.h"
#include "platform/pngwrite.h"
#include "render/implicit_hero_pathtracer.h"
#include "render/micro_displacement.h"
#include "render/osteology_studio_pbr.h"
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_gpu_compute.h"
#include "render/pathtracer/pt_scene.h"
#include "render/procedural_skin_maps.h"
#include "scene/apartment_world.h"
#include "scene/gymnastics_and_wardrobe.h"

namespace bs::studio_render_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

using Mat4 = std::array<float, 16>;

// MRT colour attachment order shared by the scene and SSAO/SSGI framebuffers.
inline constexpr GLenum kMrtColorAttachments[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                                                    GL_COLOR_ATTACHMENT2};
inline constexpr GLenum kAoColorAttachments[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};

// One extra pathology layer requested on the command line.
struct ExtraLayerArg {
    bs::SkeletalPathologyKind kind = bs::SkeletalPathologyKind::Healthy;
    uint8_t fdi = 46u;
    bs::DentalRestorationMaterial rmat = bs::DentalRestorationMaterial::AutoDefault;
    bool bridge = false;
    bool endo = false;
};

// Every command-line option of the offline renderer (defaults match the CLI defaults).
struct RenderOptions {
  std::string target_name = "CraniumMandible";
  std::string out_png = "studio_render.png";
  std::string hide_part;
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  int width = 1280, height = 960;
  double age_years = 23.0;
  bool is_male = false;
  int preset_idx = 0;
  float yaw_deg = 22.0f, pitch_deg = 6.0f, dist = 2.25f, light_yaw_deg = 0.0f;
  float fov_deg = 36.0f, cam_y_off = 0.0f, cam_x_off = 0.0f, cam_z_off = 0.0f, sbs_gap_m = 0.045f;
  bool show_grid = true;
  bool side_by_side = false;
  bool quartet_mode = false;
  bool xray_mode = false;
  bool ortho_mode = false;
  float xray_kvp = 75.0f;
  float xray_dose = 1.0f;
  bs::SkeletalPathologyKind patho_kind = bs::SkeletalPathologyKind::Healthy;
  double patho_sev = 0.85;
  double patho_cobb = 38.0;
  bool patho_bilateral = false;
  uint8_t patho_fdi = 46u;
  bs::DentalRestorationMaterial patho_rmat = bs::DentalRestorationMaterial::AutoDefault;
  bool patho_bridge = false;
  bool patho_endo = false;
  std::vector<ExtraLayerArg> extra_pathos;
  bs::anatomy::BoneFractureSpec frac_spec{};
  bs::anatomy::BoneSurgerySpec surg_spec{};
  bs::anatomy::LigamentBuildOptions lig_opts{};
  bs::anatomy::MuscleBuildOptions mus_opts{};
  bool enable_nerves = false;
  std::string organs_mode = "none";
  float cardiac_phase_01 = 0.85f;
  float resp_phase_01 = 0.20f;
  float resp_effort_01 = 0.0f;
  float prandial_01 = 0.0f;
  float peristalsis_01 = 0.0f;
  float bladder_fill_01 = 0.35f;
  bool heart_only = false;
  bool anterior_thorax_cutaway = false;
  double fat_override = -1.0;
  double smmi_override = -1.0;
  std::string adipose_mode = "none";
  std::string skin_mode = "none";
  std::string face_mode = "auto";
  std::string hair_mode = "auto";
  std::string hairstyle_slug;
  float beard_override_01 = -1.0f;
  bs::physics::HairPhysicsParams hair_phys{};
  bool include_vellus = true;
  std::string extremities_mode = "auto";
  std::string outfit_mode = "none";
  std::string expression_name;
  float gaze_yaw_deg = 0.0f;
  float gaze_pitch_deg = 0.0f;
  bool gaze_camera = false;
  bool include_oral = true;
  std::string tongue_preset;
  bool tongue_cutaway = false;
  bool oral_only = false;
  bs::anatomy::TongueClinicalState tongue_clin{};
  std::string tear_preset;
  float tear_intensity_01 = -1.0f;
  float tear_time_s = 3.4f;
  bool lacrimal_anatomy = false;
  std::string ear_preset;
  float ear_flare_deg = -1.0f;
  float ear_lobe_attach = -1.0f;
  float ear_darwin_01 = -1.0f;
  float ear_franks_01 = -1.0f;
  bool ear_anatomy = false;
  std::string nasal_preset;
  float nasal_hump = -99.0f;
  float nasal_width = -99.0f;
  float nasal_tip_rot = -99.0f;
  float nasal_deviation_mm = -99.0f;
  float nasal_cycle_01 = -1.0f;
  float nasal_rhinitis_01 = -1.0f;
  bool nasal_anatomy = false;
  bool nasal_sagittal = false;
  bool larynx_anatomy = false;
  bool larynx_only = false;
  bool larynx_laryngoscopy = false;
  bool larynx_sagittal = false;
  std::string larynx_state = "breathing";
  std::string larynx_pathology = "healthy";
  float dof_strength = 0.0f;
  float film_grain = 0.0f;
  float blink_01 = 0.0f;
  float pupil_01 = -1.0f;
  bs::physiology::PupilDynamicsInput pupil_in{};
  bool pupil_explicit = false;
  std::string character_slug;
  bool sex_explicit = false;
  bool age_explicit = false;
  bs::physiology::SkinPhysiologyInput skin_phys_in{};
  bs::physiology::SystemicDiseaseStack active_disease_stack{};
  std::string histology_slug;
  float histology_contraction_01 = 0.25f;
  std::string gwas_profile_slug;
  bool has_skin_map_params = false;
  bool disable_skin_maps = false;
  int skin_map_res = 1536;
  bs::BodyPhenotypeParams pheno{};
  uint32_t pheno_override_mask = 0u;
  std::string pose_name;
  std::string vehicle_name = "compact";
  bool pose_collision_guard = true;
  float drivesim_steer_deg = 0.0f;
  float drivesim_shift_01 = 0.0f;
  float drivesim_brake_01 = 0.0f;
  float drivesim_clutch_01 = 0.0f;
  float drivesim_throttle_01 = 0.35f;
  float drivesim_anim_t = -1.0f;
  int drivesim_signal = 0;
  bool drivesim_props = true;
  // Phase RT1: Native C++26 Monte Carlo CPU Path Tracer options (`--pathtrace`)
  bool pathtrace = false;
  bool pt_no_denoise = false;
  bool pt_no_sss = false;
  bool pt_hdri_explicit = false;
  int pt_spp = 32;
  int pt_bounces = 6;
  float pt_aperture_mm = 3.5f;
  float pt_exposure = 0.15f;
  std::string pt_hdri = "overcast";
  std::string pt_env = "none";
  // Granular Appearance & Parametric Pubic/Body Hair Overrides (`--appearance-json`, `--appearance key=val`)
  std::string appearance_json_path;
  std::vector<std::string> appearance_kvs;
  // Continuous-State Dynamic Hair & Body Animation (`--anim`, `--anim-frames`, `--anim-fps`, `--anim-out-dir`)
  std::string anim_clip;
  std::string anim_out_dir;
  int anim_frames = 48;
  float anim_fps = 24.0f;
  int anim_substeps = 6;
  float anim_cam_orbit_deg = 0.0f;
  bool anim_use_gl = false;   // `--anim-gl`: hardware EGL/GLES 3.2 4-pass GPU Studio PBR animation (~15-30 FPS!)
  bool pt_use_gpu = false;    // `--gpu` / `--gpu-pt`: GLES 3.2 GPU Compute Path Tracer (auto fallback to CPU)
  bool pt_gpu_allow_sw = false;
  bool triangle_free = false; // `--triangle-free` / `--sdf-hero`: 100% zero-triangle implicit hero path tracer
};

// Shader uniform blocks produced by the anatomy builders and consumed by the shaders.
struct RenderAssets {
  bs::anatomy::OralTongueShaderUniforms active_oral_uniforms{};
  bs::physiology::SkinShaderUniforms active_skin_uniforms{};
  std::array<float, 4> active_disease_skin{0.0f, 0.0f, 0.0f, 0.0f};
  bs::anatomy::FaceEyeShaderUniforms active_face_uniforms{};
  bs::anatomy::HairShaderUniforms active_hair_uniforms{};
  bs::anatomy::ClothShaderUniforms active_cloth_uniforms{};
  bs::render::ProceduralSkinMapParams active_skin_map_params{};
};

// State shared by the successive scene-assembly stages of one rendered body.
struct EvalContext {
  RenderOptions opts{};
  RenderAssets assets{};
  bs::anatomy::OsteologySsmModel* ssm = nullptr;
  bool has_ssm = false;
  bs::anatomy::BoneIsolationTarget target = bs::anatomy::BoneIsolationTarget::CraniumMandible;
  const bs::HumanGenotype* active_gt = nullptr;
  bool has_character_preset = false;
  bs::BodyGenome g{};
  bs::HumanGenotype gt_inst{};
  bs::physiology::ClinicalPanel active_clin_panel{};
  bool has_clinical_disease = false;
  bs::physiology::SkinPhysiologyState active_skp{};
  bool opaque_living_skin_strip = false;
  bool mouth_open_live_strip = false;
  bs::anatomy::CharacterOutfitPreset active_outfit = bs::anatomy::CharacterOutfitPreset::None;
  bs::anatomy::SkeletonRig anim_rig{};
  bool has_anim_rig = false;
  bs::BodyGenome anim_genome{};
};

// Flattened triangle soup of one or more assembled bodies, ready for GPU upload.
struct MeshBuffers {
  std::vector<float> vpos, vnrm, vmat, vao, vfib, vuv;
  std::vector<uint32_t> idxs;
  std::vector<uint32_t> idxs_trans_occ, idxs_trans_tear, idxs_trans_cornea, idxs_trans_lens;
  std::vector<uint32_t> idxs_trans;
  std::array<float, 3> bmin{};
  std::array<float, 3> bmax{};
  std::array<float, 3> head_ctr{};
  std::array<float, 3> head_ctr2{};
  int num_heads = 0;
};

// EGL objects of the headless context.
struct GlSession {
  EGLDisplay dpy = EGL_NO_DISPLAY;
  EGLContext ctx = EGL_NO_CONTEXT;
  EGLSurface surf = EGL_NO_SURFACE;
};

// Linked studio shader programs.
struct GlPrograms {
  GLuint p_shadow = 0;
  GLuint p_bone = 0;
  GLuint p_bg = 0;
  GLuint p_floor = 0;
  GLuint p_ssao = 0;
  GLuint p_aob = 0;
  GLuint p_bext = 0;
  GLuint p_bblur = 0;
  GLuint p_post = 0;
  GLuint p_sssss = 0;
  GLuint p_trans = 0;
  GLuint p_xacc = 0;
  GLuint p_xpost = 0;
};

// Static geometry, upload buffers and GPU skin/eye textures.
struct GlMesh {
  GLuint mesh_vao = 0;
  GLuint quad_vao = 0;
  GLuint floor_vao = 0;
  GLuint vbo_pos = 0;
  GLuint vbo_nrm = 0;
  GLuint vbo_mat = 0;
  GLuint vbo_ao = 0;
  GLuint vbo_fib = 0;
  GLuint vbo_uv = 0;
  GLuint ibo = 0;
  GLuint ibo_trans = 0;
  GLuint tex_face_chromo = 0;
  GLuint tex_face_micro = 0;
  GLuint tex_eye = 0;
  int has_gpu_skin_maps = 0;
};

// The 4-pass render targets (shadow map, MRT HDR scene, SSAO/SSGI, bloom, output).
struct RenderTargets {
  int sh_size = 0;
  GLuint sh_fbo = 0;
  GLuint sh_depth = 0;
  GLuint sc_fbo = 0;
  GLuint sc_col = 0;
  GLuint sc_nrm = 0;
  GLuint sc_spec = 0;
  GLuint sc_dep = 0;
  bool hdr_ok = false;
  float hdr_enc = 0.0f;
  float hdr_dec = 0.0f;
  bool use_sssss = false;
  GLuint sss_fbo_a = 0;
  GLuint sss_fbo_b = 0;
  GLuint sss_tex_a = 0;
  GLuint sss_tex_b = 0;
  int ao_w = 0;
  int ao_h = 0;
  GLuint ao_fbo_a = 0;
  GLuint ao_fbo_b = 0;
  GLuint ao_tex_a = 0;
  GLuint ao_tex_b = 0;
  GLuint gi_tex_a = 0;
  GLuint gi_tex_b = 0;
  bool gi_ok = false;
  int bm_w = 0;
  int bm_h = 0;
  GLuint bm_fbo_a = 0;
  GLuint bm_fbo_b = 0;
  GLuint bm_tex_a = 0;
  GLuint bm_tex_b = 0;
  GLuint out_fbo = 0;
};

// Derived camera, key light and framing state of one frame.
struct CameraState {
  Mat4 model{};
  Mat4 view{};
  Mat4 proj{};
  Mat4 mvp{};
  Mat4 inv_proj{};
  Mat4 light_vp{};
  std::array<float, 3> cam_pos{};
  std::array<float, 3> key_dir{};
  std::array<float, 3> ctr{};
  float scale_s = 0.0f;
  float max_dim = 0.0f;
  float sh_half = 0.0f;
  float age_morph = 0.0f;
  float floor_y = 0.0f;
};

// ---------------------------------------------------------------------------
// Declarations: every helper is defined exactly once across the .cpp files.
// ---------------------------------------------------------------------------

Mat4 mat4_id();
Mat4 mat4_mul(const Mat4& a, const Mat4& b);
Mat4 mat4_scale_trans(float s, float tx, float ty, float tz);
Mat4 mat4_persp(float fovy, float aspect, float zn, float zf);
Mat4 mat4_ortho(float half_h, float aspect, float zn, float zf);
Mat4 mat4_look_at(std::array<float, 3> eye, std::array<float, 3> ctr, std::array<float, 3> up);
Mat4 mat4_invert(const Mat4& m);
GLuint compile_prog(const char* vs_src, const char* fs_src, const char* label);
GLuint make_tex(int w, int h, GLint int_fmt, GLenum fmt, GLenum type, GLint filter);
bs::anatomy::BoneIsolationTarget parse_target(const std::string& s);
bs::SkeletalPathologyKind parse_pathology(const std::string& s);
bs::DentalRestorationMaterial parse_restoration_mat(const std::string& s);
void init_render_options(RenderOptions& opts);
bool apply_cli_args(RenderOptions& opts, int argc, char** argv);
bs::anatomy::ProceduralSkeleton build_body(EvalContext& ctx, bool male_flag, double age_y,
                                           double h_m);
void eval_musculoskeletal(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_organs(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_clinical(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_adipose(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_skin(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_head(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_post_torso(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_pose(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void eval_containment(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& sk);
void append_skeleton_shifted(bs::anatomy::ProceduralSkeleton& skel,
                             std::vector<std::array<float, 3>>& head_centers,
                             const RenderOptions& opts,
                             const bs::anatomy::ProceduralSkeleton& src, float dx, float dy);
void build_lineup(EvalContext& ctx, bs::anatomy::ProceduralSkeleton& skel,
                  std::vector<std::array<float, 3>>& head_centers);
bool flatten_skeleton(const bs::anatomy::ProceduralSkeleton& skel,
                      const std::vector<std::array<float, 3>>& head_centers,
                      const RenderOptions& opts, MeshBuffers& mb);
GlSession create_gl_context();
GlPrograms create_gl_programs(bool xray_mode, bool exterior_fast = false);
GlMesh create_gl_mesh(const MeshBuffers& mb, const RenderOptions& opts,
                      const RenderAssets& assets);
void update_gl_mesh_buffers(GlMesh& mesh, const MeshBuffers& mb);
RenderTargets create_render_targets(int width, int height, bool xray_mode, GLuint p_sssss);
CameraState create_camera(const RenderOptions& opts, const MeshBuffers& mb);
void render_passes(const RenderOptions& opts, const RenderAssets& assets,
                   const GlPrograms& pr, const GlMesh& mesh, const RenderTargets& rt,
                   const CameraState& cam, const MeshBuffers& mb);
bool write_png_output(const RenderOptions& opts, const RenderTargets& rt,
                      const MeshBuffers& mb);
bool render_pathtraced_output(const RenderOptions& opts, const RenderAssets& assets,
                              const bs::anatomy::ProceduralSkeleton& skel,
                              const MeshBuffers& mb);
bool render_pathtraced_animation(const EvalContext& ctx,
                                 const bs::anatomy::ProceduralSkeleton& skel,
                                 const MeshBuffers& mb);
void teardown_gl(GlSession& gl);

}  // namespace bs::studio_render_detail
