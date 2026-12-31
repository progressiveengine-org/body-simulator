// SPDX-License-Identifier: AGPL-3.0-only
/** Camera framing, the shadow/PBR/SSAO/bloom/composite passes and the PNG read-back. */

#include "studio_render_common.h"

#include <cctype>
#include <string_view>

namespace bs::studio_render_detail {

namespace {

std::string normalize_preset_slug(std::string_view slug) {
  std::string s;
  s.reserve(slug.size());
  for (char c : slug) {
    s.push_back((c == '-' || c == ' ')
                    ? '_'
                    : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return s;
}

bool resolve_pt_env_preset(std::string_view slug, bs::render::PtEnvPreset& out) {
  if (bs::render::parse_pt_env_preset(slug, out)) return true;
  const std::string s = normalize_preset_slug(slug);
  if (s == "apartment" || s == "apartment_hannah" || s == "hannah_apartment" || s == "apt") {
    out = bs::render::PtEnvPreset::ApartmentHannah;
    return true;
  }
  return false;
}

bool resolve_pt_hdri_preset(std::string_view slug, bs::render::PtHdriPreset& out) {
  const std::string s = normalize_preset_slug(slug);
  if (bs::render::parse_pt_hdri_preset(s, out)) return true;
  if (s == "apartment" || s == "apartment_daylight" || s == "apartment_hannah") {
    out = bs::render::PtHdriPreset::ApartmentDaylight;
    return true;
  }
  return false;
}

void append_apartment_hannah_meshes(
    bs::anatomy::ProceduralSkeleton& dst_skel,
    float floor_y_m) {
  const auto apt_world = bs::scene::build_apartment_world();
  bs::scene::GymnasticsAndWardrobeSystem gym_wardrobe{};
  const auto gym_meshes = gym_wardrobe.build_all_scene_meshes(true);

  // Place subject in open LivingStudio gym floor (3.45 m, 1.45 m) facing +Z
  // with oak parquet floor surface aligned cleanly to subject's floor_y_m.
  constexpr float kAnchorX = 3.45f;
  constexpr float kAnchorZ = 1.45f;
  const float dx = -kAnchorX;
  const float dy = floor_y_m - bs::scene::kApartmentFloorSurfaceY;
  const float dz = -kAnchorZ;

  auto append_shifted = [&](const bs::anatomy::ProceduralBoneMesh& src) {
    if (src.positions.empty() || src.indices.empty()) return;
    bs::anatomy::ProceduralBoneMesh m = src;
    const size_t nv = m.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      m.positions[i * 3u] += dx;
      m.positions[i * 3u + 1u] += dy;
      m.positions[i * 3u + 2u] += dz;
    }
    dst_skel.parts.push_back(std::move(m));
  };

  for (const auto& m : apt_world.meshes) append_shifted(m);
  for (const auto& m : gym_meshes) append_shifted(m);
}

}  // namespace

CameraState create_camera(
    const RenderOptions& opts,
    const MeshBuffers& mb) {
  CameraState cam;
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& width = opts.width; auto& height = opts.height; auto& age_years = opts.age_years;
  auto& preset_idx = opts.preset_idx; auto& yaw_deg = opts.yaw_deg; auto& pitch_deg = opts.pitch_deg;
  auto& dist = opts.dist; auto& light_yaw_deg = opts.light_yaw_deg; auto& fov_deg = opts.fov_deg;
  auto& cam_y_off = opts.cam_y_off; auto& cam_x_off = opts.cam_x_off; auto& cam_z_off = opts.cam_z_off;
  auto& ortho_mode = opts.ortho_mode; auto& bmin = mb.bmin; auto& bmax = mb.bmax; auto& model = cam.model;
  auto& view = cam.view; auto& proj = cam.proj; auto& mvp = cam.mvp; auto& inv_proj = cam.inv_proj;
  auto& light_vp = cam.light_vp; auto& cam_pos = cam.cam_pos; auto& key_dir = cam.key_dir; auto& ctr = cam.ctr;
  auto& scale_s = cam.scale_s; auto& max_dim = cam.max_dim; auto& sh_half = cam.sh_half;
  auto& age_morph = cam.age_morph; auto& floor_y = cam.floor_y;

  // Camera & normalized model transform
  const float sx = bmax[0] - bmin[0], sy = bmax[1] - bmin[1], sz = bmax[2] - bmin[2];
  max_dim = std::max({sx, sy, sz, 1e-4f});
  scale_s = 1.62f / max_dim;
  ctr = {0.5f * (bmin[0] + bmax[0]), 0.5f * (bmin[1] + bmax[1]), 0.5f * (bmin[2] + bmax[2])};
  model = mat4_scale_trans(scale_s, -ctr[0] * scale_s, -ctr[1] * scale_s, -ctr[2] * scale_s);

  const float yaw = yaw_deg * kDeg2Rad, pitch = pitch_deg * kDeg2Rad;
  const std::array<float, 3> target_pt{cam_x_off, cam_y_off, cam_z_off};
  cam_pos = {
      cam_x_off + std::cos(pitch) * std::sin(yaw) * dist,
      cam_y_off + std::sin(pitch) * dist,
      cam_z_off + std::cos(pitch) * std::cos(yaw) * dist,
  };
  const float aspect = static_cast<float>(width) / static_cast<float>(height);
  view = mat4_look_at(cam_pos, target_pt, {0, 1, 0});
  proj = ortho_mode
      ? mat4_ortho(dist * std::tan(fov_deg * 0.5f * kDeg2Rad), aspect, 0.05f, 20.0f)
      : mat4_persp(fov_deg * kDeg2Rad, aspect, 0.05f, 20.0f);
  mvp = mat4_mul(proj, view);
  inv_proj = mat4_invert(proj);

  key_dir = bs::render::studio_key_light_dir(static_cast<bs::render::StudioLightPreset>(preset_idx), light_yaw_deg);
  // Stage 4.32 (v133) Camera-Fitted Portrait & Macro Shadow Frustum (up to 6.5x sharper shadow texels on portraits!)
  const float vis_half_h = dist * std::tan(fov_deg * 0.5f * kDeg2Rad);
  const float vis_half_max = vis_half_h * std::max(1.0f, aspect);
  sh_half = std::clamp(vis_half_max * 1.48f + 0.08f, 0.17f, 1.16f);
  const float focus_blend = std::clamp((1.12f - sh_half) / 0.30f, 0.0f, 1.0f);
  const std::array<float, 3> sh_ctr{
      target_pt[0] * focus_blend,
      target_pt[1] * focus_blend,
      target_pt[2] * focus_blend,
  };
  light_vp = mat4_mul(
      mat4_ortho(sh_half, 1.0f, 0.5f, 6.8f),
      mat4_look_at({sh_ctr[0] + key_dir[0] * 3.4f, sh_ctr[1] + key_dir[1] * 3.4f, sh_ctr[2] + key_dir[2] * 3.4f},
                   sh_ctr, {0, 1, 0}));
  age_morph = static_cast<float>((age_years - 28.0) / (82.0 - 28.0));
  floor_y = (bmin[1] - ctr[1]) * scale_s - 0.002f;
  return cam;
}

void render_passes(
    const RenderOptions& opts,
    const RenderAssets& assets,
    const GlPrograms& pr,
    const GlMesh& mesh,
    const RenderTargets& rt,
    const CameraState& cam,
    const MeshBuffers& mb) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& width = opts.width; auto& height = opts.height; auto& preset_idx = opts.preset_idx;
  auto& dist = opts.dist; auto& show_grid = opts.show_grid; auto& xray_mode = opts.xray_mode;
  auto& ortho_mode = opts.ortho_mode; auto& xray_kvp = opts.xray_kvp; auto& xray_dose = opts.xray_dose;
  auto& dof_strength = opts.dof_strength; auto& film_grain = opts.film_grain;
  auto& active_oral_uniforms = assets.active_oral_uniforms;
  auto& active_skin_uniforms = assets.active_skin_uniforms;
  auto& active_disease_skin = assets.active_disease_skin;
  auto& active_face_uniforms = assets.active_face_uniforms;
  auto& active_hair_uniforms = assets.active_hair_uniforms;
  auto& active_cloth_uniforms = assets.active_cloth_uniforms; auto& idxs = mb.idxs;
  auto& idxs_trans = mb.idxs_trans; auto& head_ctr = mb.head_ctr; auto& head_ctr2 = mb.head_ctr2;
  auto& num_heads = mb.num_heads; auto& p_shadow = pr.p_shadow; auto& p_bone = pr.p_bone; auto& p_bg = pr.p_bg;
  auto& p_floor = pr.p_floor; auto& p_ssao = pr.p_ssao; auto& p_aob = pr.p_aob; auto& p_bext = pr.p_bext;
  auto& p_bblur = pr.p_bblur; auto& p_post = pr.p_post; auto& p_sssss = pr.p_sssss; auto& p_trans = pr.p_trans;
  auto& p_xacc = pr.p_xacc; auto& p_xpost = pr.p_xpost; auto& mesh_vao = mesh.mesh_vao;
  auto& quad_vao = mesh.quad_vao; auto& floor_vao = mesh.floor_vao; auto& ibo = mesh.ibo;
  auto& ibo_trans = mesh.ibo_trans; auto& tex_face_chromo = mesh.tex_face_chromo;
  auto& tex_face_micro = mesh.tex_face_micro; auto& tex_eye = mesh.tex_eye;
  auto& has_gpu_skin_maps = mesh.has_gpu_skin_maps; auto& sh_size = rt.sh_size; auto& sh_fbo = rt.sh_fbo;
  auto& sh_depth = rt.sh_depth; auto& sc_fbo = rt.sc_fbo; auto& sc_col = rt.sc_col; auto& sc_nrm = rt.sc_nrm;
  auto& sc_spec = rt.sc_spec; auto& sc_dep = rt.sc_dep; auto& hdr_enc = rt.hdr_enc; auto& hdr_dec = rt.hdr_dec;
  auto& use_sssss = rt.use_sssss; auto& sss_fbo_a = rt.sss_fbo_a; auto& sss_fbo_b = rt.sss_fbo_b;
  auto& sss_tex_a = rt.sss_tex_a; auto& sss_tex_b = rt.sss_tex_b; auto& ao_w = rt.ao_w; auto& ao_h = rt.ao_h;
  auto& ao_fbo_a = rt.ao_fbo_a; auto& ao_fbo_b = rt.ao_fbo_b; auto& ao_tex_a = rt.ao_tex_a;
  auto& ao_tex_b = rt.ao_tex_b; auto& gi_tex_a = rt.gi_tex_a; auto& gi_tex_b = rt.gi_tex_b;
  auto& gi_ok = rt.gi_ok; auto& bm_w = rt.bm_w; auto& bm_h = rt.bm_h; auto& bm_fbo_a = rt.bm_fbo_a;
  auto& bm_fbo_b = rt.bm_fbo_b; auto& bm_tex_a = rt.bm_tex_a; auto& bm_tex_b = rt.bm_tex_b;
  auto& out_fbo = rt.out_fbo; auto& model = cam.model; auto& view = cam.view; auto& proj = cam.proj;
  auto& mvp = cam.mvp; auto& inv_proj = cam.inv_proj; auto& light_vp = cam.light_vp; auto& cam_pos = cam.cam_pos;
  auto& key_dir = cam.key_dir; auto& ctr = cam.ctr; auto& scale_s = cam.scale_s; auto& max_dim = cam.max_dim;
  auto& sh_half = cam.sh_half; auto& age_morph = cam.age_morph; auto& floor_y = cam.floor_y;

  if (xray_mode) {
    // 2-PASS PHYSICALLY-BASED BEER-LAMBERT X-RAY RADIOGRAPH PIPELINE:
    glBindFramebuffer(GL_FRAMEBUFFER, sc_fbo);
    const GLenum single_buf = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &single_buf);
    glViewport(0, 0, width, height);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFunc(GL_ONE, GL_ONE);
    glUseProgram(p_xacc);
    glUniformMatrix4fv(glGetUniformLocation(p_xacc, "uMvp"), 1, GL_FALSE, mvp.data());
    glUniformMatrix4fv(glGetUniformLocation(p_xacc, "uModel"), 1, GL_FALSE, model.data());
    glUniformMatrix4fv(glGetUniformLocation(p_xacc, "uView"), 1, GL_FALSE, view.data());
    glUniform1f(glGetUniformLocation(p_xacc, "uAgeMorph"), age_morph);
    glUniform1f(glGetUniformLocation(p_xacc, "uInvModelScale"), 1.0f / std::max(scale_s, 1e-4f));
    glBindVertexArray(mesh_vao);
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idxs.size()), GL_UNSIGNED_INT, nullptr);
    glDisable(GL_BLEND);

    glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
    glViewport(0, 0, width, height);
    glUseProgram(p_xpost);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sc_col);
    glUniform1i(glGetUniformLocation(p_xpost, "uAccTex"), 0);
    glUniform2f(glGetUniformLocation(p_xpost, "uInvRes"), 1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height));
    glUniform1f(glGetUniformLocation(p_xpost, "uKvp"), xray_kvp);
    glUniform1f(glGetUniformLocation(p_xpost, "uDose"), xray_dose);
    const float scale_comp = std::clamp(std::pow(0.45f / std::max(max_dim, 0.015f), 0.30f), 0.68f, 2.60f);
    glUniform1f(glGetUniformLocation(p_xpost, "uScaleComp"), scale_comp);
    glBindVertexArray(quad_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
  } else {
  // PASS 1: 2048x2048 Shadow Map
  glBindFramebuffer(GL_FRAMEBUFFER, sh_fbo);
  glViewport(0, 0, sh_size, sh_size);
  glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
  glEnable(GL_DEPTH_TEST); glDepthMask(GL_TRUE); glDisable(GL_BLEND); glDisable(GL_CULL_FACE);
  glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(1.35f, 1.8f);
  glClear(GL_DEPTH_BUFFER_BIT);
  glUseProgram(p_shadow);
  glUniformMatrix4fv(glGetUniformLocation(p_shadow, "uLightVP"), 1, GL_FALSE, light_vp.data());
  glUniformMatrix4fv(glGetUniformLocation(p_shadow, "uModel"), 1, GL_FALSE, model.data());
  glBindVertexArray(mesh_vao);
  glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idxs.size()), GL_UNSIGNED_INT, nullptr);
  glDisable(GL_POLYGON_OFFSET_FILL);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

  // PASS 2: Studio Backdrop + Shadow-Receiving Floor + MRT PBR (Diffuse+SSSMask, ViewNormal, SharpSpecular)
  glBindFramebuffer(GL_FRAMEBUFFER, sc_fbo);
  glDrawBuffers(3, kMrtColorAttachments);
  glViewport(0, 0, width, height);
  glClearColor(0, 0, 0, 0);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glDisable(GL_BLEND); glDisable(GL_CULL_FACE);
  glUseProgram(p_bg);
  glUniform1i(glGetUniformLocation(p_bg, "uLightPreset"), preset_idx);
  glUniform1f(glGetUniformLocation(p_bg, "uExposure"), 1.08f);
  glUniform1f(glGetUniformLocation(p_bg, "uHdrEncode"), hdr_enc);
  glBindVertexArray(quad_vao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glEnable(GL_DEPTH_TEST); glDepthMask(GL_TRUE);

  glEnable(GL_BLEND); glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ZERO);
  glUseProgram(p_floor);
  glUniformMatrix4fv(glGetUniformLocation(p_floor, "uMvp"), 1, GL_FALSE, mvp.data());
  glUniform1f(glGetUniformLocation(p_floor, "uFloorY"), floor_y);
  glUniformMatrix4fv(glGetUniformLocation(p_floor, "uView"), 1, GL_FALSE, view.data());
  glUniformMatrix4fv(glGetUniformLocation(p_floor, "uLightVP"), 1, GL_FALSE, light_vp.data());
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sh_depth);
  glUniform1i(glGetUniformLocation(p_floor, "uShadowMap"), 0);
  glUniform1i(glGetUniformLocation(p_floor, "uUseShadow"), 1);
  glUniform1f(glGetUniformLocation(p_floor, "uShadowTexel"), 1.0f / static_cast<float>(sh_size));
  glUniform1f(glGetUniformLocation(p_floor, "uShadowHalf"), sh_half);
  glUniform3fv(glGetUniformLocation(p_floor, "uCamPos"), 1, cam_pos.data());
  glUniform3fv(glGetUniformLocation(p_floor, "uKeyDir"), 1, key_dir.data());
  glUniform1i(glGetUniformLocation(p_floor, "uLightPreset"), preset_idx);
  glUniform1i(glGetUniformLocation(p_floor, "uShowGrid"), show_grid ? 1 : 0);
  glUniform1f(glGetUniformLocation(p_floor, "uExposure"), 1.08f);
  glUniform1f(glGetUniformLocation(p_floor, "uHdrEncode"), hdr_enc);
  glBindVertexArray(floor_vao);
  glDrawArrays(GL_TRIANGLES, 0, 6);
  glDisable(GL_BLEND);

  glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
  glUseProgram(p_bone);
  glUniformMatrix4fv(glGetUniformLocation(p_bone, "uMvp"), 1, GL_FALSE, mvp.data());
  glUniformMatrix4fv(glGetUniformLocation(p_bone, "uModel"), 1, GL_FALSE, model.data());
  glUniformMatrix4fv(glGetUniformLocation(p_bone, "uView"), 1, GL_FALSE, view.data());
  glUniformMatrix4fv(glGetUniformLocation(p_bone, "uLightVP"), 1, GL_FALSE, light_vp.data());
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sh_depth);
  glUniform1i(glGetUniformLocation(p_bone, "uShadowMap"), 0);
  if (has_gpu_skin_maps == 1) {
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, tex_face_chromo);
    glUniform1i(glGetUniformLocation(p_bone, "uFaceChromoTex"), 1);
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, tex_face_micro);
    glUniform1i(glGetUniformLocation(p_bone, "uFaceMicroTex"), 2);
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, tex_eye);
    glUniform1i(glGetUniformLocation(p_bone, "uEyeTex"), 3);
  }
  glUniform1i(glGetUniformLocation(p_bone, "uHasProcSkinMaps"), has_gpu_skin_maps);
  glUniform1i(glGetUniformLocation(p_bone, "uUseShadow"), 1);
  glUniform1f(glGetUniformLocation(p_bone, "uShadowTexel"), 1.0f / static_cast<float>(sh_size));
  glUniform1f(glGetUniformLocation(p_bone, "uShadowHalf"), sh_half);
  glUniform3fv(glGetUniformLocation(p_bone, "uKeyDir"), 1, key_dir.data());
  glUniform1i(glGetUniformLocation(p_bone, "uLightPreset"), preset_idx);
  glUniform1f(glGetUniformLocation(p_bone, "uExposure"), 1.08f);
  glUniform1f(glGetUniformLocation(p_bone, "uHdrEncode"), hdr_enc);
  glUniform1i(glGetUniformLocation(p_bone, "uDirectOut"), 0);
  glUniform1i(glGetUniformLocation(p_bone, "uSplitSss"), use_sssss ? 1 : 0);
  glUniform3fv(glGetUniformLocation(p_bone, "uCamPos"), 1, cam_pos.data());
  glUniform1f(glGetUniformLocation(p_bone, "uRelief"), 1.0f);
  glUniform1f(glGetUniformLocation(p_bone, "uAgeMorph"), age_morph);
  glUniform1i(glGetUniformLocation(p_bone, "uPathoKind"), 0);
  glUniform1f(glGetUniformLocation(p_bone, "uPathoSev"), 0.0f);
  glUniform1i(glGetUniformLocation(p_bone, "uHasCraniumSutures"), num_heads);
  glUniform3fv(glGetUniformLocation(p_bone, "uHeadCenter"), 1, head_ctr.data());
  glUniform3fv(glGetUniformLocation(p_bone, "uHeadCenter2"), 1, head_ctr2.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uSkinPigment"), 1, active_skin_uniforms.pigment.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uSkinSurface"), 1, active_skin_uniforms.surface.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uSkinFlags"), 1, active_skin_uniforms.flags.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uDiseaseSkin"), 1, active_disease_skin.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uIrisColor"), 1, active_face_uniforms.iris_color.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uIrisParams"), 1, active_face_uniforms.iris_params.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uPupilState"), 1, active_face_uniforms.pupil_state.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uFaceMarks"), 1, active_face_uniforms.face_marks.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uHairColor"), 1, active_hair_uniforms.hair_color.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uHairParams"), 1, active_hair_uniforms.hair_params.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uClothColor0"), 1, active_cloth_uniforms.cloth_color0.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uClothColor1"), 1, active_cloth_uniforms.cloth_color1.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uClothColor2"), 1, active_cloth_uniforms.cloth_color2.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uClothColor3"), 1, active_cloth_uniforms.cloth_color3.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uClothPattern"), 1, active_cloth_uniforms.cloth_pattern.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uOralParams"), 1, active_oral_uniforms.oral_params.data());
  glUniform4fv(glGetUniformLocation(p_bone, "uOralParams2"), 1, active_oral_uniforms.oral_params2.data());
  glBindVertexArray(mesh_vao);
  glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idxs.size()), GL_UNSIGNED_INT, nullptr);

  // PASS 2B: Jimenez (2015) 2-Pass Separable Screen-Space Subsurface Scattering (Diffuse Skin Only + Specular Recombine)
  glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glDisable(GL_CULL_FACE); glDisable(GL_BLEND);
  glBindVertexArray(quad_vao);
  GLuint final_hdr_tex = sc_col;
  if (use_sssss) {
    const float ortho_comp = ortho_mode ? std::max(0.25f, dist) : 1.0f;
    const float uv_per_m_x = 0.5f * proj[0] * scale_s * ortho_comp;
    const float uv_per_m_y = 0.5f * proj[5] * scale_s * ortho_comp;
    glViewport(0, 0, width, height);
    glUseProgram(p_sssss);
    glUniformMatrix4fv(glGetUniformLocation(p_sssss, "uInvProj"), 1, GL_FALSE, inv_proj.data());
    glUniform1f(glGetUniformLocation(p_sssss, "uModelScale"), scale_s);
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sc_spec); glUniform1i(glGetUniformLocation(p_sssss, "uSpecTex"), 1);
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, sc_dep);  glUniform1i(glGetUniformLocation(p_sssss, "uDepthTex"), 2);
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, sc_nrm);  glUniform1i(glGetUniformLocation(p_sssss, "uNormTex"), 3);

    // Horizontal diffusion pass: sc_col -> sss_tex_a
    glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_a);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sc_col); glUniform1i(glGetUniformLocation(p_sssss, "uDiffTex"), 0);
    glUniform2f(glGetUniformLocation(p_sssss, "uDir"), uv_per_m_x, 0.0f);
    glUniform1i(glGetUniformLocation(p_sssss, "uRecombine"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // Vertical diffusion + unblurred specular recombine: sss_tex_a + sc_spec -> sss_tex_b
    glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_b);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sss_tex_a); glUniform1i(glGetUniformLocation(p_sssss, "uDiffTex"), 0);
    glUniform2f(glGetUniformLocation(p_sssss, "uDir"), 0.0f, uv_per_m_y);
    glUniform1i(glGetUniformLocation(p_sssss, "uRecombine"), 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    final_hdr_tex = sss_tex_b;
  }

  // PASS 2T: True Physical Translucent / Transmission / Fresnel Over-Pass (Eyeglass Lenses, Cornea Dome, Tear Meniscus, Eyelid Shadow)
  if (!idxs_trans.empty() && p_trans != 0u) {
    GLuint trans_fbo = 0u;
    glGenFramebuffers(1, &trans_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, trans_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, final_hdr_tex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sc_dep, 0);
    const GLenum trans_buf = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &trans_buf);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
      glViewport(0, 0, width, height);
      glEnable(GL_DEPTH_TEST);
      glDepthMask(GL_FALSE);
      glDisable(GL_CULL_FACE);
      glEnable(GL_BLEND);
      glBlendEquation(GL_FUNC_ADD);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glUseProgram(p_trans);
      glUniformMatrix4fv(glGetUniformLocation(p_trans, "uMvp"), 1, GL_FALSE, mvp.data());
      glUniformMatrix4fv(glGetUniformLocation(p_trans, "uModel"), 1, GL_FALSE, model.data());
      glUniform3fv(glGetUniformLocation(p_trans, "uCamPos"), 1, cam_pos.data());
      glUniform3fv(glGetUniformLocation(p_trans, "uKeyDir"), 1, key_dir.data());
      glUniform1i(glGetUniformLocation(p_trans, "uLightPreset"), preset_idx);
      glUniform1f(glGetUniformLocation(p_trans, "uExposure"), 1.08f);
      glUniform1f(glGetUniformLocation(p_trans, "uHdrEncode"), hdr_enc);
      glBindVertexArray(mesh_vao);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_trans);
      glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(idxs_trans.size()), GL_UNSIGNED_INT, nullptr);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
      glDisable(GL_BLEND);
      glDisable(GL_DEPTH_TEST);
    }
    glDeleteFramebuffers(1, &trans_fbo);
    glBindVertexArray(quad_vao);
  }

  // PASS 3: Half-Res Dual-Scale SSAO + Directional Contact Shadows + Multi-Bounce SSGI + Separable Bilateral Blur
  const float r_micro = std::clamp(dist * 0.022f, 0.0065f, 0.085f);
  glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
  if (gi_ok) glDrawBuffers(2, kAoColorAttachments);
  glViewport(0, 0, ao_w, ao_h);
  glUseProgram(p_ssao);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sc_dep); glUniform1i(glGetUniformLocation(p_ssao, "uDepthTex"), 0);
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sc_nrm); glUniform1i(glGetUniformLocation(p_ssao, "uNormTex"), 1);
  glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, final_hdr_tex); glUniform1i(glGetUniformLocation(p_ssao, "uColorTex"), 2);
  glUniformMatrix4fv(glGetUniformLocation(p_ssao, "uProj"), 1, GL_FALSE, proj.data());
  glUniformMatrix4fv(glGetUniformLocation(p_ssao, "uInvProj"), 1, GL_FALSE, inv_proj.data());
  glUniform1f(glGetUniformLocation(p_ssao, "uRadiusMicro"), r_micro);
  glUniform1f(glGetUniformLocation(p_ssao, "uRadiusMacro"), r_micro * 3.1f);
  glUniform1f(glGetUniformLocation(p_ssao, "uStrength"), 1.05f);
  glUniform1i(glGetUniformLocation(p_ssao, "uUseSsgi"), gi_ok ? 1 : 0);
  glUniform1f(glGetUniformLocation(p_ssao, "uHdrDecode"), hdr_dec);
  // Stage 4.20: Transform world key light direction into right-handed view space for screen-space contact shadows!
  const float kdv_x = view[0] * key_dir[0] + view[4] * key_dir[1] + view[8]  * key_dir[2];
  const float kdv_y = view[1] * key_dir[0] + view[5] * key_dir[1] + view[9]  * key_dir[2];
  const float kdv_z = view[2] * key_dir[0] + view[6] * key_dir[1] + view[10] * key_dir[2];
  glUniform3f(glGetUniformLocation(p_ssao, "uKeyDirView"), kdv_x, kdv_y, kdv_z);
  glDrawArrays(GL_TRIANGLES, 0, 3);

  glUseProgram(p_aob);
  glUniform1i(glGetUniformLocation(p_aob, "uUseSsgi"), gi_ok ? 1 : 0);
  glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_b);
  if (gi_ok) glDrawBuffers(2, kAoColorAttachments);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, ao_tex_a); glUniform1i(glGetUniformLocation(p_aob, "uAoTex"), 0);
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, gi_tex_a); glUniform1i(glGetUniformLocation(p_aob, "uGiTex"), 1);
  glUniform2f(glGetUniformLocation(p_aob, "uDir"), 1.0f / static_cast<float>(ao_w), 0.0f);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
  if (gi_ok) glDrawBuffers(2, kAoColorAttachments);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, ao_tex_b); glUniform1i(glGetUniformLocation(p_aob, "uAoTex"), 0);
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, gi_tex_b); glUniform1i(glGetUniformLocation(p_aob, "uGiTex"), 1);
  glUniform2f(glGetUniformLocation(p_aob, "uDir"), 0.0f, 1.0f / static_cast<float>(ao_h));
  glDrawArrays(GL_TRIANGLES, 0, 3);

  // PASS 4A: Quarter-Res Optical Specular Bloom
  glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_a);
  glViewport(0, 0, bm_w, bm_h);
  glUseProgram(p_bext);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, final_hdr_tex); glUniform1i(glGetUniformLocation(p_bext, "uColorTex"), 0);
  glUniform1f(glGetUniformLocation(p_bext, "uHdrDecode"), hdr_dec);
  glDrawArrays(GL_TRIANGLES, 0, 3);

  glUseProgram(p_bblur);
  glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_b);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, bm_tex_a); glUniform1i(glGetUniformLocation(p_bblur, "uTex"), 0);
  glUniform2f(glGetUniformLocation(p_bblur, "uDir"), 1.0f / static_cast<float>(bm_w), 0.0f);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_a);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, bm_tex_b); glUniform1i(glGetUniformLocation(p_bblur, "uTex"), 0);
  glUniform2f(glGetUniformLocation(p_bblur, "uDir"), 0.0f, 1.0f / static_cast<float>(bm_h));
  glDrawArrays(GL_TRIANGLES, 0, 3);

  // PASS 4B: Final Composite (Multi-Bounce AO + Bloom + Optional Optical DoF Bokeh + AgX + FXAA + Film Grain) -> Output FBO -> PNG
  float focus_depth = dist;
  if (dof_strength > 0.005f && num_heads > 0 && dist < 1.25f) {
    // Anchor thin-lens optical focus plane strictly onto the anterior eye plane so irises & lashes stay razor-sharp!
    const float fx = (head_ctr[0] - ctr[0]) * scale_s;
    const float fy = (head_ctr[1] + 0.008f - ctr[1]) * scale_s;
    const float fz = (head_ctr[2] + 0.092f - ctr[2]) * scale_s;
    const float vz = view[2] * fx + view[6] * fy + view[10] * fz + view[14];
    if (vz < -0.05f) focus_depth = -vz;
  }
  glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
  glViewport(0, 0, width, height);
  glUseProgram(p_post);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, final_hdr_tex); glUniform1i(glGetUniformLocation(p_post, "uColorTex"), 0);
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, ao_tex_a); glUniform1i(glGetUniformLocation(p_post, "uAoTex"), 1);
  glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, bm_tex_a); glUniform1i(glGetUniformLocation(p_post, "uBloomTex"), 2);
  glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, sc_dep);   glUniform1i(glGetUniformLocation(p_post, "uDepthTex"), 3);
  glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, gi_tex_a); glUniform1i(glGetUniformLocation(p_post, "uGiTex"), 4);
  glUniform2f(glGetUniformLocation(p_post, "uInvRes"), 1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height));
  glUniform1f(glGetUniformLocation(p_post, "uHdrDecode"), hdr_dec);
  glUniform1i(glGetUniformLocation(p_post, "uUseSsao"), 1);
  glUniform1i(glGetUniformLocation(p_post, "uUseSsgi"), gi_ok ? 1 : 0);
  glUniform1f(glGetUniformLocation(p_post, "uSsgiStrength"), 0.48f);
  glUniform1f(glGetUniformLocation(p_post, "uBloomStrength"), 0.22f);
  glUniform1i(glGetUniformLocation(p_post, "uLightPreset"), preset_idx);
  glUniformMatrix4fv(glGetUniformLocation(p_post, "uInvProj"), 1, GL_FALSE, inv_proj.data());
  glUniform1f(glGetUniformLocation(p_post, "uDofStrength"), dof_strength);
  glUniform1f(glGetUniformLocation(p_post, "uFocusDepth"), focus_depth);
  glUniform1f(glGetUniformLocation(p_post, "uFilmGrain"), film_grain);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  }  // end studio PBR vs Beer-Lambert X-Ray
}

bool write_png_output(
    const RenderOptions& opts,
    const RenderTargets& rt,
    const MeshBuffers& mb) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& target_name = opts.target_name; auto& out_png = opts.out_png; auto& width = opts.width;
  auto& height = opts.height; auto& xray_mode = opts.xray_mode; auto& idxs = mb.idxs; auto& hdr_ok = rt.hdr_ok;

  glFinish();
  std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
  glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

  const auto png = fs::encodePng(rgba.data(), width, height, true, 6);
  if (png.empty()) {
    std::fprintf(stderr, "[bs_studio_render] Failed to encode PNG.\n");
    return false;
  }
  std::ofstream ofs(out_png, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  ofs.close();

  std::printf("[bs_studio_render] Rendered %s (%zu tris, %dx%d, HDR=%d, mode=%s) -> %s (%.1f KiB)\n",
              target_name.c_str(), idxs.size() / 3u, width, height, hdr_ok ? 1 : 0,
              xray_mode ? "xray" : "pbr",
              out_png.c_str(), static_cast<double>(png.size()) / 1024.0);
  return true;
}

bool render_pathtraced_output(
    const RenderOptions& opts,
    const RenderAssets& assets,
    const bs::anatomy::ProceduralSkeleton& skel,
    const MeshBuffers& mb) {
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

  const float yaw = opts.yaw_deg * kDeg2Rad;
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
  pt_cam.film_grain_01 = (opts.film_grain > 1e-4f) ? opts.film_grain : 0.003f;

  // Lock thin-lens optical focus strictly onto anterior eye plane across close-up AND 3/4 portraits!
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

  bs::render::PtRenderOptions pt_opt{};
  pt_opt.width = opts.width;
  pt_opt.height = opts.height;
  pt_opt.spp = opts.pt_spp;
  pt_opt.max_bounces = opts.pt_bounces;
  pt_opt.enable_denoiser = !opts.pt_no_denoise;
  pt_opt.enable_random_walk_sss = !opts.pt_no_sss;
  pt_opt.render_floor_plane = opts.show_grid;
  pt_opt.floor_y_m = mb.bmin[1] - 0.002f * inv_s;
  pt_opt.light_yaw_deg = opts.light_yaw_deg;
  pt_opt.age_years = static_cast<float>(opts.age_years);
  pt_opt.skin = assets.active_skin_uniforms;
  pt_opt.face = assets.active_face_uniforms;
  pt_opt.hair = assets.active_hair_uniforms;
  pt_opt.cloth = assets.active_cloth_uniforms;
  pt_opt.oral = assets.active_oral_uniforms;
  (void)resolve_pt_env_preset(opts.pt_env, pt_opt.env_preset);

  if (opts.pt_hdri_explicit) {
    (void)resolve_pt_hdri_preset(opts.pt_hdri, pt_opt.hdri);
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::CourtyardLukas) {
    pt_opt.hdri = bs::render::PtHdriPreset::CourtyardAfternoon;
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::ClinicHannah) {
    pt_opt.hdri = bs::render::PtHdriPreset::ClinicDaylight;
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::SkateparkKira) {
    pt_opt.hdri = bs::render::PtHdriPreset::SkateparkSunny;
  } else if (pt_opt.env_preset == bs::render::PtEnvPreset::ApartmentHannah) {
    pt_opt.hdri = bs::render::PtHdriPreset::ApartmentDaylight;
  } else {
    if (opts.preset_idx == 5) pt_opt.hdri = bs::render::PtHdriPreset::GoldenHourOutdoor;
    else if (opts.preset_idx == 0 || opts.preset_idx == 6) pt_opt.hdri = bs::render::PtHdriPreset::StudioSoftboxLoft;
    else pt_opt.hdri = bs::render::PtHdriPreset::OvercastDaylight;
  }

  bs::render::ProceduralSkinMapPack skin_maps{};
  bs::anatomy::ProceduralSkeleton pt_skel_copy;
  const bs::anatomy::ProceduralSkeleton* pt_skel_ptr = &skel;
  if (opts.has_skin_map_params && !opts.disable_skin_maps) {
    skin_maps = bs::render::synthesize_procedural_skin_maps(assets.active_skin_map_params);
    pt_opt.skin_maps = &skin_maps;
    // Phase RT2: Apply 4x watertight silhouette subdivision + real 3D micro-displacement on `Skin_HeadFace`!
    pt_skel_copy = skel;
    bs::render::MicroDisplacementOptions md_opt{};
    md_opt.subdivide_head_4x = true;
    md_opt.age_years = static_cast<float>(opts.age_years);
    md_opt.elastosis_01 = assets.active_skin_map_params.elastosis_01;
    const auto md_rep = bs::render::apply_head_micro_displacement(pt_skel_copy, skin_maps, md_opt);
    if (md_rep.executed) {
      std::printf("[bs_studio_render] Phase RT2 3D Micro-Displacement: Skin_HeadFace %zu->%zu tris, max_disp=%.2fmm\n",
                  md_rep.tris_before, md_rep.tris_after, md_rep.max_disp_mm);
      pt_skel_ptr = &pt_skel_copy;
    }
  }

  if (opts.triangle_free) {
    bs::render::ImplicitHeroBuildOptions hero_bopt{};
    hero_bopt.eye_pupil_radius_01 = std::clamp(assets.active_face_uniforms.pupil_state[0], 0.14f, 0.65f);
    hero_bopt.eye_iris_color_linear = {
        assets.active_face_uniforms.iris_color[0],
        assets.active_face_uniforms.iris_color[1],
        assets.active_face_uniforms.iris_color[2],
    };
    const bs::render::ImplicitHeroScene hero_scene =
        bs::render::build_implicit_hero_scene(*pt_skel_ptr, hero_bopt);

    bs::render::ImplicitHeroRenderOptions hero_opt{};
    hero_opt.width = opts.width;
    hero_opt.height = opts.height;
    hero_opt.spp = opts.pt_spp;
    hero_opt.max_bounces = opts.pt_bounces;
    hero_opt.enable_random_walk_sss = !opts.pt_no_sss;
    hero_opt.enable_denoiser = !opts.pt_no_denoise;
    hero_opt.render_floor_plane = opts.show_grid;
    hero_opt.floor_y_m = hero_scene.body_skin_sdf.valid() ? hero_scene.floor_y_m : pt_opt.floor_y_m;
    hero_opt.light_yaw_deg = opts.light_yaw_deg;
    hero_opt.age_years = static_cast<float>(opts.age_years);
    hero_opt.hdri = pt_opt.hdri;
    hero_opt.use_studio_cyclorama = true;
    hero_opt.skin = assets.active_skin_uniforms;
    hero_opt.face = assets.active_face_uniforms;
    hero_opt.hair = assets.active_hair_uniforms;
    hero_opt.cloth = assets.active_cloth_uniforms;
    hero_opt.oral = assets.active_oral_uniforms;
    hero_opt.skin_maps = pt_opt.skin_maps;

    std::vector<uint8_t> rgba;
    bs::render::ImplicitHeroRenderStats hstats{};
    if (!bs::render::render_implicit_hero_pathtraced(hero_scene, pt_cam, hero_opt, rgba, &hstats)) {
      std::fprintf(stderr, "[bs_studio_render] Zero-triangle implicit hero path tracing failed.\n");
      return false;
    }
    const auto png = fs::encodePng(rgba.data(), opts.width, opts.height, false, 6);
    if (png.empty()) {
      std::fprintf(stderr, "[bs_studio_render] Failed to encode zero-triangle PNG.\n");
      return false;
    }
    std::ofstream ofs(opts.out_png, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    ofs.close();

    std::printf("[bs_studio_render] Triangle-Free Hero Path-traced %s (tris=%zu, tris_traced=%llu, bricks=%zu, hair_segs=%zu, eyes=%zu, %dx%d, %d spp, build=%.0fms trace=%.0fms denoise=%.0fms) -> %s (%.1f KiB)\n",
                opts.target_name.c_str(), hstats.triangle_count,
                static_cast<unsigned long long>(hstats.triangles_traced),
                hstats.total_active_bricks, hstats.hair_segments, hstats.eyes_count,
                opts.width, opts.height, opts.pt_spp,
                hstats.build_ms, hstats.trace_ms, hstats.denoise_ms,
                opts.out_png.c_str(), static_cast<double>(png.size()) / 1024.0);
    return true;
  }

  if (pt_opt.env_preset == bs::render::PtEnvPreset::ApartmentHannah) {
    if (pt_skel_ptr != &pt_skel_copy) {
      pt_skel_copy = *pt_skel_ptr;
      pt_skel_ptr = &pt_skel_copy;
    }
    append_apartment_hannah_meshes(pt_skel_copy, pt_opt.floor_y_m);
    pt_opt.render_floor_plane = false;
  }

  const auto pt_scene = bs::render::build_pathtracer_scene(*pt_skel_ptr, pt_opt.env_preset, pt_opt.floor_y_m);
  std::vector<uint8_t> rgba;
  bs::render::PtRenderStats stats{};
  bool traced_on_gpu = false;
  if (opts.pt_use_gpu) {
    const auto ginfo = bs::render::query_pt_gpu_device(opts.pt_gpu_allow_sw);
    if (ginfo.available && (ginfo.is_hardware || opts.pt_gpu_allow_sw)) {
      std::printf("[bs_studio_render] GPU Compute Path Tracer: %s (%s)\n",
                  ginfo.renderer.c_str(), ginfo.version.c_str());
      traced_on_gpu = bs::render::render_pathtraced_frame_gpu(
          pt_scene, pt_cam, pt_opt, rgba, &stats, opts.pt_gpu_allow_sw);
      if (!traced_on_gpu) {
        std::fprintf(stderr, "[bs_studio_render] GPU Compute Path Tracer failed; falling back to multi-threaded CPU.\n");
      }
    } else {
      std::printf("[bs_studio_render] No hardware GLES 3.2 GPU detected; using multi-threaded CPU path tracer.\n");
    }
  }
  if (!traced_on_gpu) {
    if (!bs::render::render_pathtraced_frame(pt_scene, pt_cam, pt_opt, rgba, &stats)) {
      std::fprintf(stderr, "[bs_studio_render] CPU path tracing failed.\n");
      return false;
    }
  }

  // Path tracer writes top-down rows (`bottomUp = false`!)
  const auto png = fs::encodePng(rgba.data(), opts.width, opts.height, false, 6);
  if (png.empty()) {
    std::fprintf(stderr, "[bs_studio_render] Failed to encode path-traced PNG.\n");
    return false;
  }
  std::ofstream ofs(opts.out_png, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  ofs.close();

  std::printf("[bs_studio_render] %s Path-traced %s (%zu tris, %zu hair_segs, %zu bvh, %dx%d, %d spp, %llu rays, bvh=%.0fms trace=%.0fms denoise=%.0fms) -> %s (%.1f KiB)\n",
              traced_on_gpu ? "GPU" : "CPU",
              opts.target_name.c_str(), stats.triangles, stats.hair_segments, stats.bvh_nodes, opts.width, opts.height, opts.pt_spp,
              static_cast<unsigned long long>(stats.rays_traced), stats.build_ms, stats.trace_ms, stats.denoise_ms,
              opts.out_png.c_str(), static_cast<double>(png.size()) / 1024.0);
  return true;
}

void teardown_gl(GlSession& gl) {
  eglMakeCurrent(gl.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  eglDestroyContext(gl.dpy, gl.ctx);
  if (gl.surf != EGL_NO_SURFACE) eglDestroySurface(gl.dpy, gl.surf);
  eglTerminate(gl.dpy);
}

}  // namespace bs::studio_render_detail
