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
#include "anatomy/clothing_props_system.h"
#include "anatomy/containment_audit.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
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
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_surgery.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/drivesim_cockpit_ik.h"
#include "physics/spine_and_contact_solver.h"
#include "physiology/gwas_prs_engine.h"
#include "physiology/neuro_sensory_engine.h"
#include "physiology/pupil_iris_dynamics.h"
#include "physiology/skin_physiology.h"
#include "physiology/systemic_disease_engine.h"
#include "platform/pngwrite.h"
#include "render/osteology_studio_pbr.h"
#include "render/procedural_skin_maps.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

using Mat4 = std::array<float, 16>;

Mat4 mat4_id() {
  return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
}
Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
  Mat4 o{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      o[static_cast<size_t>(c * 4 + r)] =
          a[static_cast<size_t>(r)] * b[static_cast<size_t>(c * 4)] +
          a[static_cast<size_t>(4 + r)] * b[static_cast<size_t>(c * 4 + 1)] +
          a[static_cast<size_t>(8 + r)] * b[static_cast<size_t>(c * 4 + 2)] +
          a[static_cast<size_t>(12 + r)] * b[static_cast<size_t>(c * 4 + 3)];
    }
  }
  return o;
}
Mat4 mat4_scale_trans(float s, float tx, float ty, float tz) {
  return {s,0,0,0, 0,s,0,0, 0,0,s,0, tx,ty,tz,1};
}
Mat4 mat4_persp(float fovy, float aspect, float zn, float zf) {
  const float f = 1.0f / std::tan(fovy * 0.5f), nf = 1.0f / (zn - zf);
  return {f / aspect,0,0,0, 0,f,0,0, 0,0,(zf + zn) * nf,-1, 0,0,2 * zf * zn * nf,0};
}
Mat4 mat4_ortho(float half_h, float aspect, float zn, float zf) {
  const float half_w = half_h * aspect, nf = 1.0f / (zn - zf);
  return {1.0f / half_w,0,0,0, 0,1.0f / half_h,0,0, 0,0,2.0f * nf,0, 0,0,(zf + zn) * nf,1};
}
Mat4 mat4_look_at(std::array<float, 3> eye, std::array<float, 3> ctr, std::array<float, 3> up) {
  float zx = eye[0] - ctr[0], zy = eye[1] - ctr[1], zz = eye[2] - ctr[2];
  float l = std::sqrt(zx * zx + zy * zy + zz * zz);
  if (l < 1e-6f) l = 1.0f;
  zx /= l; zy /= l; zz /= l;
  float xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = std::sqrt(xx * xx + xy * xy + xz * xz);
  if (l < 1e-6f) l = 1.0f;
  xx /= l; xy /= l; xz /= l;
  const float yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return {
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
  };
}
Mat4 mat4_invert(const Mat4& m) {
  Mat4 o{};
  const float a00=m[0],a01=m[1],a02=m[2],a03=m[3], a10=m[4],a11=m[5],a12=m[6],a13=m[7];
  const float a20=m[8],a21=m[9],a22=m[10],a23=m[11], a30=m[12],a31=m[13],a32=m[14],a33=m[15];
  const float b00=a00*a11-a01*a10, b01=a00*a12-a02*a10, b02=a00*a13-a03*a10, b03=a01*a12-a02*a11;
  const float b04=a01*a13-a03*a11, b05=a02*a13-a03*a12, b06=a20*a31-a21*a30, b07=a20*a32-a22*a30;
  const float b08=a20*a33-a23*a30, b09=a21*a32-a22*a31, b10=a21*a33-a23*a31, b11=a22*a33-a23*a32;
  float det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
  if (std::fabs(det) < 1e-12f) return mat4_id();
  det = 1.0f / det;
  o[0]=(a11*b11-a12*b10+a13*b09)*det; o[1]=(a02*b10-a01*b11-a03*b09)*det;
  o[2]=(a31*b05-a32*b04+a33*b03)*det; o[3]=(a22*b04-a21*b05-a23*b03)*det;
  o[4]=(a12*b08-a10*b11-a13*b07)*det; o[5]=(a00*b11-a02*b08+a03*b07)*det;
  o[6]=(a32*b02-a30*b05-a33*b01)*det; o[7]=(a20*b05-a22*b02+a23*b01)*det;
  o[8]=(a10*b10-a11*b08+a13*b06)*det; o[9]=(a01*b08-a00*b10-a03*b06)*det;
  o[10]=(a30*b04-a31*b02+a33*b00)*det; o[11]=(a21*b02-a20*b04-a23*b00)*det;
  o[12]=(a11*b07-a10*b09-a12*b06)*det; o[13]=(a00*b09-a01*b07+a02*b06)*det;
  o[14]=(a31*b01-a30*b03-a32*b00)*det; o[15]=(a20*b03-a21*b01+a22*b00)*det;
  return o;
}

GLuint compile_prog(const char* vs_src, const char* fs_src, const char* label) {
  auto comp = [&](GLenum type, const char* src) -> GLuint {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char log[2048]{};
      glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
      std::fprintf(stderr, "[bs_studio_render] Shader compile error (%s, sh=%u, err=0x%x): %s\n",
                   label, sh, glGetError(), log);
      std::exit(2);
    }
    return sh;
  };
  GLuint p = glCreateProgram();
  GLuint vs = comp(GL_VERTEX_SHADER, vs_src);
  GLuint fs = comp(GL_FRAGMENT_SHADER, fs_src);
  glAttachShader(p, vs);
  glAttachShader(p, fs);
  glLinkProgram(p);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[2048];
    glGetProgramInfoLog(p, sizeof(log), nullptr, log);
    std::fprintf(stderr, "[bs_studio_render] Program link error (%s): %s\n", label, log);
    std::exit(2);
  }
  glDeleteShader(vs);
  glDeleteShader(fs);
  return p;
}

GLuint make_tex(int w, int h, GLint int_fmt, GLenum fmt, GLenum type, GLint filter) {
  GLuint t = 0;
  glGenTextures(1, &t);
  glBindTexture(GL_TEXTURE_2D, t);
  glTexImage2D(GL_TEXTURE_2D, 0, int_fmt, w, h, 0, fmt, type, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  return t;
}

bs::anatomy::BoneIsolationTarget parse_target(const std::string& s) {
  using T = bs::anatomy::BoneIsolationTarget;
  if (s == "FullSkeleton206") return T::FullSkeleton206;
  if (s == "CraniumMandible") return T::CraniumMandible;
  if (s == "Mandible") return T::Mandible;
  if (s == "Hyoid") return T::Hyoid;
  if (s == "PubicBoneRight") return T::PubicBoneRight;
  if (s == "IliumRight") return T::IliumRight;
  if (s == "IschiumRight") return T::IschiumRight;
  if (s == "PelvisSacrum") return T::PelvisSacrum;
  if (s == "SacrumCoccyx") return T::SacrumCoccyx;
  if (s == "Coccyx") return T::Coccyx;
  if (s == "AtlasC1") return T::AtlasC1;
  if (s == "AxisC2") return T::AxisC2;
  if (s == "CervicalSpineC1C7") return T::CervicalSpineC1C7;
  if (s == "ThoracicSpineT1T12") return T::ThoracicSpineT1T12;
  if (s == "LumbarVertebraL4") return T::LumbarVertebraL4;
  if (s == "VertebraL4Internal") return T::VertebraL4Internal;
  if (s == "Sternum") return T::Sternum;
  if (s == "ThoracicCage") return T::ThoracicCage;
  if (s == "ScapulaRight") return T::ScapulaRight;
  if (s == "ClavicleRight") return T::ClavicleRight;
  if (s == "HumerusRight") return T::HumerusRight;
  if (s == "RadiusRight") return T::RadiusRight;
  if (s == "UlnaRight") return T::UlnaRight;
  if (s == "ForearmRight") return T::ForearmRight;
  if (s == "HandRight27") return T::HandRight27;
  if (s == "TriquetrumRight") return T::TriquetrumRight;
  if (s == "FemurRight") return T::FemurRight;
  if (s == "FemurProximalTrabecular") return T::FemurProximalTrabecular;
  if (s == "FemurRightOsteosarcoma") return T::FemurRightOsteosarcoma;
  if (s == "KneeJointRight") return T::KneeJointRight;
  if (s == "PatellaRight") return T::PatellaRight;
  if (s == "TibiaRight") return T::TibiaRight;
  if (s == "FibulaRight") return T::FibulaRight;
  if (s == "LowerLegRight") return T::LowerLegRight;
  if (s == "FootRight26") return T::FootRight26;
  if (s == "MolarCariesSpecimen") return T::MolarCariesSpecimen;
  if (s == "TemporalPetrousMicroRight") return T::TemporalPetrousMicroRight;
  if (s == "CranialBaseCanals") return T::CranialBaseCanals;
  if (s == "AuditoryOssiclesRight") return T::AuditoryOssiclesRight;
  return T::CraniumMandible;
}

bs::SkeletalPathologyKind parse_pathology(const std::string& s) {
  using P = bs::SkeletalPathologyKind;
  if (s == "osteosarcoma_femur") return P::OsteosarcomaDistalFemur;
  if (s == "osteosarcoma_tibia") return P::OsteosarcomaProximalTibia;
  if (s == "myeloma") return P::MultipleMyelomaLytic;
  if (s == "osteoporosis") return P::OsteoporosisSevere;
  if (s == "scoliosis") return P::AdultScoliosis;
  if (s == "ankylosing" || s == "bamboo") return P::AnkylosingSpondylitis;
  if (s == "osteoarthritis" || s == "oa") return P::OsteoarthritisHipKnee;
  if (s == "pagets") return P::PagetsDiseaseTibia;
  if (s == "caries") return P::DentalCaries;
  if (s == "ewing") return P::EwingSarcomaDiaphysis;
  if (s == "osteochondroma") return P::OsteochondromaExostosis;
  if (s == "osteoma") return P::CranialOsteoma;
  if (s == "chondrosarcoma") return P::ChondrosarcomaPelvis;
  if (s == "plaque_calculus" || s == "tartar") return P::DentalPlaqueAndCalculus;
  if (s == "hypoplasia" || s == "fluorosis") return P::EnamelHypoplasiaFluorosis;
  if (s == "cervical_rib") return P::CervicalRibC7;
  if (s == "pectus_excavatum") return P::PectusExcavatum;
  if (s == "pectus_carinatum") return P::PectusCarinatum;
  if (s == "sacralization_l5" || s == "bertolotti") return P::LumbosacralTransitionalL5;
  if (s == "polydactyly") return P::PolydactylyHand;
  if (s == "radial_hypoplasia") return P::RadialLongitudinalHypoplasia;
  if (s == "hip_dysplasia" || s == "ddh") return P::DevelopmentalHipDysplasia;
  if (s == "hallux_valgus" || s == "bunion") return P::HalluxValgusDeformity;
  if (s == "deep_cavity_pus" || s == "abscess" || s == "pus") return P::DentalDeepCavityAndPus;
  if (s == "filling" || s == "filling_amalgam" || s == "filling_composite") return P::DentalRestorativeFilling;
  if (s == "crown" || s == "crown_ceramic" || s == "crown_gold" || s == "bridge" || s == "bridge_3unit") return P::DentalCrownAndBridge;
  if (s == "implant" || s == "dental_implant") return P::DentalImplantFixture;
  if (s == "attrition" || s == "bruxism" || s == "wear") return P::DentalAttritionBruxism;
  if (s == "smoker_stain" || s == "stain" || s == "tobacco") return P::DentalExtrinsicStaining;
  if (s == "missing_tooth" || s == "edentulism") return P::DentalToothLossEdentulism;
  return P::Healthy;
}

bs::DentalRestorationMaterial parse_restoration_mat(const std::string& s) {
  using M = bs::DentalRestorationMaterial;
  if (s == "amalgam" || s == "silver") return M::SilverAmalgam;
  if (s == "composite" || s == "resin") return M::CompositeResin;
  if (s == "ceramic" || s == "zirconia") return M::MonolithicZirconia;
  if (s == "gold") return M::GoldAlloy;
  return M::AutoDefault;
}

}  // namespace

int main(int argc, char** argv) {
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
  struct ExtraLayerArg {
    bs::SkeletalPathologyKind kind = bs::SkeletalPathologyKind::Healthy;
    uint8_t fdi = 46u;
    bs::DentalRestorationMaterial rmat = bs::DentalRestorationMaterial::AutoDefault;
    bool bridge = false;
    bool endo = false;
  };
  std::vector<ExtraLayerArg> extra_pathos;
  bs::anatomy::BoneFractureSpec frac_spec{};
  bs::anatomy::BoneSurgerySpec surg_spec{};
  bs::anatomy::LigamentBuildOptions lig_opts{};
  lig_opts.regions = bs::anatomy::LigamentRegionMask::None;
  bs::anatomy::MuscleBuildOptions mus_opts{};
  mus_opts.regions = bs::anatomy::MuscleRegionMask::None;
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
  bs::anatomy::OralTongueShaderUniforms active_oral_uniforms{};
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
  bs::physiology::SkinShaderUniforms active_skin_uniforms{};
  std::array<float, 4> active_disease_skin_uniforms{0.0f, 0.0f, 0.0f, 0.0f};
  bs::physiology::SystemicDiseaseStack active_disease_stack{};
  std::string histology_slug;
  float histology_contraction_01 = 0.25f;
  std::string gwas_profile_slug;
  bs::anatomy::FaceEyeShaderUniforms active_face_uniforms{};
  bs::anatomy::HairShaderUniforms active_hair_uniforms{};
  bs::anatomy::ClothShaderUniforms active_cloth_uniforms{};
  bs::render::ProceduralSkinMapParams active_skin_map_params{};
  bool has_skin_map_params = false;
  bool disable_skin_maps = false;
  int skin_map_res = 1536;
  bs::BodyPhenotypeParams pheno{};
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

  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--side-by-side") { side_by_side = true; continue; }
    if (k == "--quartet") { quartet_mode = true; continue; }
    if (k == "--xray") { xray_mode = true; continue; }
    if (k == "--ortho") { ortho_mode = true; continue; }
    if (k == "--bilateral") { patho_bilateral = true; continue; }
    if (k == "--bridge") { patho_bridge = true; continue; }
    if (k == "--endo") { patho_endo = true; continue; }
    if (k == "--fracture-left") { frac_spec.right_side = false; continue; }
    if (k == "--fracture-open") { frac_spec.closed_envelope = false; continue; }
    if (k == "--surgery-left") { surg_spec.right_side = false; continue; }
    if (k == "--surgery-no-hardware") { surg_spec.include_hardware = false; continue; }
    if (k == "--surgery-no-fracture") { surg_spec.pair_with_reduced_fracture = false; continue; }
    if (k == "--ligament-left") { lig_opts.right_side_injury = false; continue; }
    if (k == "--muscle-no-fascia") { mus_opts.include_fasciae = false; continue; }
    if (k == "--nerves") { enable_nerves = true; continue; }
    if (k == "--heart-only" || k == "--organs-only" || k == "--lungs-only") { heart_only = true; continue; }
    if (k == "--anterior-thorax-cutaway") { anterior_thorax_cutaway = true; continue; }
    if (k == "--no-collision-guard") { pose_collision_guard = false; continue; }
    if (k == "--no-cockpit-props") { drivesim_props = false; continue; }
    if (k == "--no-skin-maps") { disable_skin_maps = true; continue; }
    if (k == "--no-vellus") { include_vellus = false; continue; }
    if (k == "--gaze-camera") { gaze_camera = true; continue; }
    if (k == "--no-oral") { include_oral = false; continue; }
    if (k == "--tongue-cutaway") { tongue_cutaway = true; continue; }
    if (k == "--oral-only") { oral_only = true; continue; }
    if (k == "--lacrimal-anatomy") { lacrimal_anatomy = true; continue; }
    if (k == "--ear-anatomy") { ear_anatomy = true; continue; }
    if (k == "--nasal-anatomy") { nasal_anatomy = true; continue; }
    if (k == "--nasal-sagittal") { nasal_sagittal = true; nasal_anatomy = true; continue; }
    if (k == "--larynx-anatomy") { larynx_anatomy = true; continue; }
    if (k == "--larynx-only") { larynx_only = true; larynx_anatomy = true; continue; }
    if (k == "--larynx-laryngoscopy") { larynx_laryngoscopy = true; larynx_only = true; larynx_anatomy = true; continue; }
    if (k == "--larynx-sagittal") { larynx_sagittal = true; larynx_only = true; larynx_anatomy = true; continue; }
    if (i + 1 >= argc) break;
    const std::string v = argv[++i];
    if (k == "--target" || k == "--region") target_name = v;
    else if (k == "--organs") organs_mode = v;
    else if (k == "--cardiac-phase") cardiac_phase_01 = std::stof(v);
    else if (k == "--resp-phase") resp_phase_01 = std::stof(v);
    else if (k == "--resp-effort") resp_effort_01 = std::clamp(std::stof(v), 0.0f, 1.0f);
    else if (k == "--prandial") prandial_01 = std::clamp(std::stof(v), 0.0f, 1.0f);
    else if (k == "--peristalsis") peristalsis_01 = std::stof(v);
    else if (k == "--bladder-fill") bladder_fill_01 = std::clamp(std::stof(v), 0.0f, 1.15f);
    else if (k == "--out") out_png = v;
    else if (k == "--hide") hide_part = v;
    else if (k == "--ssm") ssm_path = v;
    else if (k == "--pathology") {
      patho_kind = parse_pathology(v);
      if (v == "filling_amalgam") patho_rmat = bs::DentalRestorationMaterial::SilverAmalgam;
      else if (v == "filling_composite") patho_rmat = bs::DentalRestorationMaterial::CompositeResin;
      else if (v == "crown_gold") patho_rmat = bs::DentalRestorationMaterial::GoldAlloy;
      else if (v == "crown_ceramic") patho_rmat = bs::DentalRestorationMaterial::MonolithicZirconia;
      else if (v == "bridge" || v == "bridge_3unit") patho_bridge = true;
    } else if (k == "--add-pathology") {
      // Optional format: "name[:fdi[:mat]]" e.g. "crown_gold:12" or "implant:21" or "filling_amalgam:46"
      std::string nm = v, fdi_s, mat_s;
      const size_t c1 = v.find(':');
      if (c1 != std::string::npos) {
        nm = v.substr(0, c1);
        const size_t c2 = v.find(':', c1 + 1);
        if (c2 != std::string::npos) {
          fdi_s = v.substr(c1 + 1, c2 - c1 - 1);
          mat_s = v.substr(c2 + 1);
        } else {
          fdi_s = v.substr(c1 + 1);
        }
      }
      const auto ep = parse_pathology(nm);
      if (ep != bs::SkeletalPathologyKind::Healthy) {
        ExtraLayerArg arg{};
        arg.kind = ep;
        arg.fdi = fdi_s.empty() ? patho_fdi : static_cast<uint8_t>(std::clamp(std::atoi(fdi_s.c_str()), 11, 48));
        arg.rmat = mat_s.empty() ? bs::DentalRestorationMaterial::AutoDefault : parse_restoration_mat(mat_s);
        if (nm == "filling_amalgam") arg.rmat = bs::DentalRestorationMaterial::SilverAmalgam;
        else if (nm == "filling_composite") arg.rmat = bs::DentalRestorationMaterial::CompositeResin;
        else if (nm == "crown_gold") arg.rmat = bs::DentalRestorationMaterial::GoldAlloy;
        else if (nm == "crown_ceramic") arg.rmat = bs::DentalRestorationMaterial::MonolithicZirconia;
        arg.bridge = (nm == "bridge" || nm == "bridge_3unit") ? true : patho_bridge;
        arg.endo = patho_endo;
        extra_pathos.push_back(arg);
      }
    } else if (k == "--restoration-mat") patho_rmat = parse_restoration_mat(v);
    else if (k == "--severity") patho_sev = std::clamp(std::atof(v.c_str()), 0.0, 1.0);
    else if (k == "--cobb") patho_cobb = std::clamp(std::atof(v.c_str()), 0.0, 65.0);
    else if (k == "--fdi") patho_fdi = static_cast<uint8_t>(std::clamp(std::atoi(v.c_str()), 11, 48));
    else if (k == "--width") width = std::clamp(std::atoi(v.c_str()), 128, 7680);
    else if (k == "--height") height = std::clamp(std::atoi(v.c_str()), 128, 4320);
    else if (k == "--age") { age_years = std::clamp(std::atof(v.c_str()), 18.0, 95.0); age_explicit = true; }
    else if (k == "--sex") { is_male = (v == "male" || v == "m" || v == "1"); sex_explicit = true; }
    else if (k == "--preset") {
      if (v == "warm" || v == "museum") preset_idx = 1;
      else if (v == "or" || v == "surgical") preset_idx = 2;
      else if (v == "bright" || v == "lab") preset_idx = 3;
      else if (v == "daylight" || v == "overcast" || v == "window") preset_idx = 4;
      else if (v == "golden" || v == "sunset") preset_idx = 5;
      else if (v == "loft" || v == "warehouse" || v == "industrial") preset_idx = 6;
      else preset_idx = 0;
    } else if (k == "--yaw" || k == "--az") yaw_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--pitch" || k == "--el") pitch_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--mode") {
      if (v == "xray") xray_mode = true;
    }
    else if (k == "--dist") dist = std::strtof(v.c_str(), nullptr);
    else if (k == "--fov") fov_deg = std::clamp(std::strtof(v.c_str(), nullptr), 18.0f, 65.0f);
    else if (k == "--cam-x") cam_x_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--cam-y") cam_y_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--cam-z") cam_z_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--kvp") xray_kvp = std::clamp(std::strtof(v.c_str(), nullptr), 35.0f, 140.0f);
    else if (k == "--dose") xray_dose = std::clamp(std::strtof(v.c_str(), nullptr), 0.1f, 8.0f);
    else if (k == "--gap") sbs_gap_m = std::strtof(v.c_str(), nullptr);
    else if (k == "--light-yaw") light_yaw_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--grid") show_grid = (v != "0" && v != "false");
    else if (k == "--fracture") {
      bs::anatomy::BoneFracturePattern fp{};
      if (bs::anatomy::parse_fracture_pattern(v, fp)) frac_spec.pattern = fp;
    } else if (k == "--fracture-disp") frac_spec.displacement_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--fracture-comm") frac_spec.comminution_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--fracture-level") frac_spec.level_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.18f, 0.82f);
    else if (k == "--fracture-seed") frac_spec.seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--surgery") {
      bs::anatomy::BoneSurgeryProcedure sp{};
      if (bs::anatomy::parse_surgery_procedure(v, sp)) surg_spec.procedure = sp;
    } else if (k == "--surgery-gap") surg_spec.reduction_gap_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 0.40f);
    else if (k == "--ligaments") {
      lig_opts.regions = bs::anatomy::parse_ligament_region_mask(v);
    } else if (k == "--ligament-tear") {
      lig_opts.injury = bs::anatomy::parse_ligament_injury_preset(v);
      if (lig_opts.regions == bs::anatomy::LigamentRegionMask::None &&
          lig_opts.injury != bs::anatomy::LigamentInjuryPreset::None) {
        lig_opts.regions = bs::anatomy::LigamentRegionMask::All;
      }
    } else if (k == "--muscles") {
      mus_opts.regions = bs::anatomy::parse_muscle_region_mask(v);
    } else if (k == "--muscle-preset") {
      mus_opts.preset = bs::anatomy::parse_muscle_activation_preset(v);
      if (mus_opts.regions == bs::anatomy::MuscleRegionMask::None) {
        mus_opts.regions = bs::anatomy::MuscleRegionMask::All;
      }
    } else if (k == "--smmi") {
      smmi_override = std::clamp(std::atof(v.c_str()), 4.5, 14.0);
    } else if (k == "--fat") {
      fat_override = std::clamp(std::atof(v.c_str()), 0.06, 0.50);
    } else if (k == "--adipose") {
      adipose_mode = v;
    } else if (k == "--skin") {
      skin_mode = v;
    } else if (k == "--skin-res") {
      skin_map_res = std::clamp(std::atoi(v.c_str()), 256, 4096);
    } else if (k == "--face") {
      face_mode = v;
    } else if (k == "--hair") {
      hair_mode = v;
    } else if (k == "--hairstyle") {
      hairstyle_slug = v;
    } else if (k == "--beard") {
      beard_override_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--hair-wind") {
      float wx = 0.0f, wy = 0.0f, wz = 0.0f;
      if (std::sscanf(v.c_str(), "%f,%f,%f", &wx, &wy, &wz) >= 1) {
        hair_phys.wind_mps = {std::clamp(wx, -25.0f, 25.0f), std::clamp(wy, -15.0f, 15.0f), std::clamp(wz, -25.0f, 25.0f)};
      }
    } else if (k == "--hair-wetness") {
      hair_phys.wetness_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--hair-turbulence") {
      hair_phys.turbulence_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--extremities" || k == "--hands-feet") {
      extremities_mode = v;
    } else if (k == "--outfit" || k == "--clothing") {
      outfit_mode = v;
    } else if (k == "--expression" || k == "--facs") {
      expression_name = v;
    } else if (k == "--tongue") {
      tongue_preset = v;
    } else if (k == "--tongue-coating") {
      tongue_clin.coating_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-geographic") {
      tongue_clin.geographic_tongue_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-atrophic") {
      tongue_clin.atrophic_glossitis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-fissured") {
      tongue_clin.fissured_tongue_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-cyanosis") {
      tongue_clin.cyanosis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-hydration") {
      tongue_clin.hydration_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-macroglossia") {
      tongue_clin.macroglossia_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tears" || k == "--crying") {
      tear_preset = v;
    } else if (k == "--tear-intensity") {
      tear_intensity_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tear-time") {
      tear_time_s = std::clamp(std::strtof(v.c_str(), nullptr), 0.2f, 12.0f);
    } else if (k == "--ear-preset") {
      ear_preset = v;
    } else if (k == "--ear-flare") {
      ear_flare_deg = std::clamp(std::strtof(v.c_str(), nullptr), 12.0f, 46.0f);
    } else if (k == "--ear-lobe-attach") {
      ear_lobe_attach = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--ear-darwin") {
      ear_darwin_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--ear-franks") {
      ear_franks_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--nasal-preset") {
      nasal_preset = v;
    } else if (k == "--nasal-hump") {
      nasal_hump = std::clamp(std::strtof(v.c_str(), nullptr), -1.0f, 1.0f);
    } else if (k == "--nasal-width") {
      nasal_width = std::clamp(std::strtof(v.c_str(), nullptr), -1.0f, 1.0f);
    } else if (k == "--nasal-tip-rot") {
      nasal_tip_rot = std::clamp(std::strtof(v.c_str(), nullptr), -18.0f, 18.0f);
    } else if (k == "--nasal-deviation") {
      nasal_deviation_mm = std::clamp(std::strtof(v.c_str(), nullptr), -4.5f, 4.5f);
    } else if (k == "--nasal-cycle") {
      nasal_cycle_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--nasal-rhinitis") {
      nasal_rhinitis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--larynx-state") {
      larynx_state = v;
      larynx_anatomy = true;
    } else if (k == "--larynx-pathology") {
      larynx_pathology = v;
      larynx_anatomy = true;
    } else if (k == "--gaze-yaw") {
      gaze_yaw_deg = std::clamp(std::strtof(v.c_str(), nullptr), -25.0f, 25.0f);
    } else if (k == "--gaze-pitch") {
      gaze_pitch_deg = std::clamp(std::strtof(v.c_str(), nullptr), -18.0f, 18.0f);
    } else if (k == "--dof") {
      dof_strength = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.5f);
    } else if (k == "--grain") {
      film_grain = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 0.05f);
    } else if (k == "--blink") {
      blink_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--pupil") {
      pupil_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.118f, 0.755f);
      pupil_in.override_rel_radius_l = pupil_01;
      pupil_in.override_rel_radius_r = pupil_01;
      pupil_explicit = true;
    } else if (k == "--pupil-mm") {
      const float dmm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_in.override_diameter_l_mm = dmm;
      pupil_in.override_diameter_r_mm = dmm;
      pupil_explicit = true;
    } else if (k == "--pupil-l-mm") {
      pupil_in.override_diameter_l_mm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_explicit = true;
    } else if (k == "--pupil-r-mm") {
      pupil_in.override_diameter_r_mm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_explicit = true;
    } else if (k == "--pupil-preset") {
      (void)bs::physiology::parse_pupil_clinical_preset(v, pupil_in.preset);
      pupil_explicit = true;
    } else if (k == "--luminance") {
      pupil_in.ambient_luminance_cd_m2 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0001f, 100000.0f);
      pupil_in.override_luminance = true;
      pupil_explicit = true;
    } else if (k == "--focus-dist") {
      pupil_in.focus_distance_m = std::clamp(std::strtof(v.c_str(), nullptr), 0.15f, 20.0f);
      pupil_explicit = true;
    } else if (k == "--coaxial-flash") {
      pupil_in.coaxial_flash_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
      pupil_explicit = true;
    } else if (k == "--character" || k == "--genotype") {
      character_slug = v;
    } else if (k == "--melanin") {
      skin_phys_in.melanin_override = std::clamp(std::strtof(v.c_str(), nullptr), 0.014f, 0.46f);
    } else if (k == "--freckles") {
      skin_phys_in.freckle_override = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--jaundice") {
      skin_phys_in.bilirubin_override_mg_dl = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 20.0f);
    } else if (k == "--cyanosis") {
      skin_phys_in.spo2_override_pct = std::clamp(std::strtof(v.c_str(), nullptr), 65.0f, 100.0f);
    } else if (k == "--hb") {
      skin_phys_in.hemoglobin_override_g_dl = std::clamp(std::strtof(v.c_str(), nullptr), 4.0f, 20.0f);
    } else if (k == "--gynoid") {
      pheno.gynoid_android_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
    } else if (k == "--waist-taper") {
      pheno.waist_taper_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
    } else if (k == "--glute-scale") {
      pheno.gluteal_projection_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.55);
    } else if (k == "--thigh-scale") {
      pheno.thigh_fullness_scale = std::clamp(std::atof(v.c_str()), 0.75, 1.35);
    } else if (k == "--breast-scale") {
      pheno.breast_volume_scale = std::clamp(std::atof(v.c_str()), 0.45, 2.00);
    } else if (k == "--breast-ptosis") {
      pheno.breast_ptosis_bias = std::clamp(std::atof(v.c_str()), -0.50, 1.50);
    } else if (k == "--breast-upper-pole") {
      pheno.breast_upper_pole_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
    } else if (k == "--mons") {
      pheno.mons_pubis_fullness = std::clamp(std::atof(v.c_str()), 0.45, 1.85);
    } else if (k == "--labia-majora") {
      pheno.labia_majora_fullness = std::clamp(std::atof(v.c_str()), 0.45, 1.85);
    } else if (k == "--labia-length") {
      pheno.labia_majora_length_mm = std::clamp(std::atof(v.c_str()), 70.0, 120.0);
    } else if (k == "--cleft-depth") {
      pheno.pudendal_cleft_depth = std::clamp(std::atof(v.c_str()), 0.40, 1.85);
    } else if (k == "--labia-minora") {
      pheno.labia_minora_protrusion_mm = std::clamp(std::atof(v.c_str()), -4.0, 24.0);
    } else if (k == "--labia-asym") {
      pheno.labia_minora_asymmetry = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
    } else if (k == "--clitoral-hood") {
      pheno.clitoral_hood_length_mm = std::clamp(std::atof(v.c_str()), 6.0, 32.0);
    } else if (k == "--perineal-body") {
      pheno.perineal_body_length_mm = std::clamp(std::atof(v.c_str()), 15.0, 50.0);
    } else if (k == "--male-length") {
      pheno.male_flaccid_length_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.45);
    } else if (k == "--male-girth") {
      pheno.male_flaccid_girth_scale = std::clamp(std::atof(v.c_str()), 0.75, 1.35);
    } else if (k == "--scrotal-scale") {
      pheno.scrotal_fullness_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.45);
    } else if (k == "--pose") pose_name = v;
    else if (k == "--disease") {
      // Stage 4.31 Comma-separated systemic disease specs: e.g. "sle:0.9,anemia:0.8" or "graves:0.95,cirrhosis:0.9"
      size_t pos = 0u;
      while (pos <= v.size()) {
        size_t comma = v.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? v.substr(pos) : v.substr(pos, comma - pos);
        if (!tok.empty()) {
          const size_t colon = tok.find(':');
          const std::string dname = (colon == std::string::npos) ? tok : tok.substr(0u, colon);
          const float dsev = (colon == std::string::npos)
                                 ? 0.85f
                                 : std::clamp(std::strtof(tok.substr(colon + 1u).c_str(), nullptr), 0.0f, 1.0f);
          bs::physiology::SystemicDiseaseKind dk{};
          if (bs::physiology::parse_systemic_disease_kind(dname, dk)) {
            (void)bs::physiology::add_systemic_disease(active_disease_stack, dk, dsev, 6.0f);
          }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
      }
    }
    else if (k == "--vehicle") vehicle_name = v;
    else if (k == "--histology") histology_slug = v;
    else if (k == "--sarcomere-contraction") histology_contraction_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--gwas-profile") gwas_profile_slug = v;
    else if (k == "--steer") drivesim_steer_deg = std::clamp(std::strtof(v.c_str(), nullptr), -540.0f, 540.0f);
    else if (k == "--shift") drivesim_shift_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--brake") drivesim_brake_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--clutch") drivesim_clutch_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--throttle") drivesim_throttle_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--drivesim-t") drivesim_anim_t = std::strtof(v.c_str(), nullptr);
    else if (k == "--signal") drivesim_signal = std::clamp(std::atoi(v.c_str()), -1, 1);
  }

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

  auto eval_one = [&](bool male_flag, double age_y, double h_m) {
    bs::BodyGenome g{};
    bs::HumanGenotype gt_inst = active_gt;
    if (has_character_preset) {
      if (sex_explicit) gt_inst.sex = male_flag ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
      if (age_explicit) gt_inst.age_years = age_y;
      bs::apply_genotype_to_body_genome(g, gt_inst);
    } else {
      gt_inst.sex = male_flag ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
      gt_inst.age_years = age_y;
      gt_inst.height_m = h_m;
      g.sex = gt_inst.sex;
      g.age_years = age_y;
      g.height_m = h_m;
      g.metabolic.skeletal_muscle_mass_index = male_flag ? 9.0 : 7.8;
      g.metabolic.body_fat_fraction = male_flag ? 0.16 : 0.21;
    }
    if (smmi_override > 0.0) {
      g.metabolic.skeletal_muscle_mass_index = smmi_override;
    }
    if (fat_override > 0.0) {
      g.metabolic.body_fat_fraction = fat_override;
    }
    g.phenotype = pheno;
    if (patho_kind != bs::SkeletalPathologyKind::Healthy) {
      g.skeletal_pathology.kind = patho_kind;
      g.skeletal_pathology.severity_01 = patho_sev;
      g.skeletal_pathology.cobb_angle_deg = patho_cobb;
      g.skeletal_pathology.bilateral = patho_bilateral;
      g.skeletal_pathology.caries_fdi_tooth = patho_fdi;
      g.skeletal_pathology.restoration_material = patho_rmat;
      g.skeletal_pathology.include_fixed_bridge = patho_bridge;
      g.skeletal_pathology.include_root_canal_endo = patho_endo;
    }
    for (const auto& ep : extra_pathos) {
      bs::SkeletalPathologySpec lay{};
      lay.kind = ep.kind;
      lay.severity_01 = patho_sev;
      lay.cobb_angle_deg = patho_cobb;
      lay.bilateral = patho_bilateral;
      lay.caries_fdi_tooth = ep.fdi;
      lay.restoration_material = ep.rmat;
      lay.include_fixed_bridge = ep.bridge;
      lay.include_root_canal_endo = ep.endo;
      (void)bs::add_pathology_layer(g, lay);
    }
    if (!histology_slug.empty()) {
      bs::anatomy::HistologyBuildOptions hopt{};
      (void)bs::anatomy::parse_histology_specimen_kind(histology_slug, hopt.kind);
      hopt.contraction_01 = histology_contraction_01;
      if (active_disease_stack.count > 0u) hopt.disease_stack = &active_disease_stack;
      const auto hres = bs::anatomy::build_histology_specimen(g, hopt);
      std::printf("[bs_studio_render] Stage 4.27 3D Histology Specimen (%s, span=%.1f um, layers=%zu, tris=%zu)\n",
                  bs::anatomy::histology_specimen_name(hres.kind), hres.biological_span_um,
                  hres.layers_built, hres.total_triangles);
      return hres.specimen;
    }
    const auto d = bs::anatomy::derive_dimorphism_profile(g);
    auto sk = has_ssm ? ssm.evaluate_region(target, g, d, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(g, target, 1.4f);
    if (frac_spec.pattern != bs::anatomy::BoneFracturePattern::None) {
      const auto rep = bs::anatomy::apply_bone_fracture(sk, g, frac_spec);
      std::printf("[bs_studio_render] Applied fracture %s (%s): %u fragments, max_disp=%.1f mm, area=%.0f mm^2, loss~%.0f mL, AIS=%d\n",
                  rep.ao_ota_code.c_str(), rep.classification_name.c_str(),
                  rep.fragment_count, rep.max_displacement_mm, rep.total_fracture_area_mm2,
                  rep.estimated_blood_loss_ml, rep.ais_severity);
    }
    if (surg_spec.procedure != bs::anatomy::BoneSurgeryProcedure::None) {
      const auto srep = bs::anatomy::apply_bone_surgery(sk, g, surg_spec);
      std::printf("[bs_studio_render] Applied surgery %s (%s): screws=%u, plates/mesh=%u, rods/nails=%u, cages/prosth=%u, resected=%u (%.1f cm^3), hw=%.1f g\n",
                  srep.cpt_code.c_str(), srep.procedure_name.c_str(),
                  srep.screws_placed, srep.plates_or_meshes_placed, srep.rods_or_nails_placed,
                  srep.cages_or_prostheses_placed, srep.bones_resected_or_removed,
                  srep.resected_bone_volume_cm3, srep.total_hardware_mass_g);
    }
    if (lig_opts.regions != bs::anatomy::LigamentRegionMask::None) {
      if (!hide_part.empty()) {
        std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& part) {
          size_t pos = 0;
          while (pos <= hide_part.size()) {
            const size_t comma = hide_part.find(',', pos);
            const std::string tok = (comma == std::string::npos) ? hide_part.substr(pos) : hide_part.substr(pos, comma - pos);
            if (!tok.empty() && tok == part.name) return true;
            if (comma == std::string::npos) break;
            pos = comma + 1u;
          }
          return false;
        });
      }
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      const auto lrep = bs::anatomy::attach_ligaments_to_skeleton(sk, g, lig_opts);
      std::printf("[bs_studio_render] Attached Stage 3.1 ligaments: %u structures (%u intact, %u injured), meshes=%zu, ecm=%.2f, relaxin=%.2f\n",
                  lrep.total_ligaments_built, lrep.intact_count, lrep.injured_count,
                  lrep.meshes.size(), lrep.ecm_stiffness_factor, lrep.relaxin_compliance_factor);
    }
    if (mus_opts.regions != bs::anatomy::MuscleRegionMask::None) {
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      const auto mrep = bs::anatomy::attach_muscles_to_skeleton(sk, g, mus_opts);
      std::printf("[bs_studio_render] Attached Stage 3.3 muscles: %u structures (%u active, %u fasciae), meshes=%zu, vol=%.0f cm^3, smmi_sc=%.2f, sarc=%.2f, bite=%.0f N\n",
                  mrep.total_muscles_built, mrep.active_muscle_count, mrep.aponeurosis_count,
                  mrep.meshes.size(), mrep.total_muscle_volume_cm3, mrep.smmi_hypertrophy_scale,
                  mrep.age_sarcopenia_factor, mrep.bilateral_jaw_bite_force_n);
    }
    if (enable_nerves) {
      const auto nrep = bs::anatomy::attach_nervous_system_to_skeleton(sk, g);
      std::printf("[bs_studio_render] Attached Phase 5B full nervous system (CN=%zu, Plexus=%zu, Auto=%zu, Ganglia=%zu): %zu tris, pushes=%zu\n",
                  nrep.cranial_nerve_trunks, nrep.spinal_plexus_trunks, nrep.autonomic_trunks,
                  nrep.ganglia_nodes_built, nrep.total_triangles_added, nrep.bone_clearance_pushes);
    }
    if (organs_mode != "none") {
      const bool want_heart = (organs_mode.rfind("heart", 0) == 0 ||
                               organs_mode.rfind("cardiopulmonary", 0) == 0 ||
                               organs_mode == "vascular_viscera" ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_lungs = (organs_mode.rfind("lung", 0) == 0 ||
                               organs_mode == "airway" ||
                               organs_mode == "endocrine_neck" ||
                               organs_mode.rfind("cardiopulmonary", 0) == 0 ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_hepato = (organs_mode.rfind("liver", 0) == 0 ||
                                organs_mode.rfind("hepato", 0) == 0 ||
                                organs_mode == "digestive" ||
                                organs_mode == "digestive_cutaway" ||
                                organs_mode == "gi_vascular" ||
                                organs_mode == "renal" ||
                                organs_mode == "renal_cutaway" ||
                                organs_mode == "renal_vascular" ||
                                organs_mode == "retroperitoneum" ||
                                organs_mode == "abdomen" ||
                                organs_mode == "vascular_viscera" ||
                                organs_mode == "lymph_viscera" ||
                                organs_mode == "viscera" ||
                                organs_mode == "all");
      const bool want_gi = (organs_mode.rfind("gi", 0) == 0 ||
                            organs_mode == "digestive" ||
                            organs_mode == "digestive_cutaway" ||
                            organs_mode == "pelvic_sagittal_insitu" ||
                            organs_mode == "pelvic_inlet_insitu" ||
                            organs_mode == "abdomen" ||
                            organs_mode == "viscera" ||
                            organs_mode == "all");
      const bool want_renal = (organs_mode.rfind("renal", 0) == 0 ||
                               organs_mode == "urinary" ||
                               organs_mode == "pelvic_organs" ||
                               organs_mode == "pelvic_sagittal_insitu" ||
                               organs_mode == "pelvic_inlet_insitu" ||
                               organs_mode == "retroperitoneum" ||
                               organs_mode == "abdomen" ||
                               organs_mode == "vascular_viscera" ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_cns = (organs_mode.rfind("cns", 0) == 0 ||
                             organs_mode == "brain" ||
                             organs_mode == "vascular_brain" ||
                             organs_mode == "vascular_viscera" ||
                             organs_mode == "nerves_cranial" ||
                             organs_mode == "nerves_viscera" ||
                             organs_mode == "viscera" ||
                             organs_mode == "all");
      const bool want_endo = (organs_mode.rfind("endocrine", 0) == 0 ||
                              organs_mode == "reproductive" ||
                              organs_mode == "pelvic_cutaway" ||
                              organs_mode == "pelvic_organs" ||
                              organs_mode == "pelvic_sagittal_insitu" ||
                              organs_mode == "pelvic_inlet_insitu" ||
                              organs_mode == "vascular_viscera" ||
                              organs_mode == "viscera" ||
                              organs_mode == "all");
      const bool want_lymph_legacy = (organs_mode == "lymph" || organs_mode == "lymph_only" ||
                                      organs_mode == "lymph_duct" ||
                                      organs_mode == "lymph_full" || organs_mode == "lymph_thorax_central" ||
                                      organs_mode == "lymph_vascular" || organs_mode == "lymph_viscera" ||
                                      organs_mode == "viscera" || organs_mode == "all");
      const bool want_lymph_5c = (organs_mode == "lymph_full" || organs_mode == "lymph_full_only" ||
                                  organs_mode == "lymph_head_neck" || organs_mode == "lymph_thorax_central" ||
                                  organs_mode == "lymph_abdomen_pelvis" || organs_mode == "lymph_upper_limb" ||
                                  organs_mode == "lymph_lower_limb" || organs_mode == "lymph_vascular" ||
                                  organs_mode == "lymph_viscera" || organs_mode == "all");
      const bool want_vasc = (organs_mode.rfind("vascular", 0) == 0 ||
                              organs_mode == "nerves_vascular" ||
                              organs_mode == "lymph_vascular" ||
                              organs_mode == "lymph_upper_limb" ||
                              organs_mode == "lymph_lower_limb" ||
                              organs_mode == "all");
      const bool want_nerves = (organs_mode.rfind("nerves", 0) == 0 ||
                                organs_mode == "all");
      float co_l_min = 5.4f;
      if (want_heart) {
        bs::anatomy::CardiacOrganOptions copt{};
        copt.cardiac_phase_01 = cardiac_phase_01;
        copt.respiration_phase_01 = resp_phase_01;
        if (organs_mode == "heart_window") {
          copt.pericardium = bs::anatomy::PericardiumMode::Windowed;
        } else if (organs_mode == "heart_pericardium") {
          copt.pericardium = bs::anatomy::PericardiumMode::Intact;
        } else if (organs_mode == "heart_cutaway") {
          copt.coronal_cutaway = true;
          copt.include_internal_cavities = true;
        } else if (organs_mode == "heart_conduction") {
          copt.coronal_cutaway = true;
          copt.include_internal_cavities = true;
          copt.include_conduction_system = true;
        }
        const auto crep = bs::anatomy::attach_cardiac_organs_to_skeleton(sk, g, copt);
        co_l_min = crep.cycle.cardiac_output_l_min;
        std::printf("[bs_studio_render] Attached Phase 4.1 cardiac organs (%s, phase=%.2f %s, HR=%.0f bpm, EF=%.1f%%): %zu structs, %zu tris, bone_pushes=%zu\n",
                    organs_mode.c_str(), cardiac_phase_01, crep.cycle.phase_name.c_str(),
                    crep.cycle.heart_rate_bpm, crep.cycle.ejection_fraction_pct,
                    crep.total_structures_built, crep.total_triangles_added, crep.thoracic_clearance_pushes);
      }
      if (want_lungs) {
        bs::anatomy::RespiratoryOrganOptions ropt{};
        ropt.respiration_phase_01 = resp_phase_01;
        ropt.breath_effort_01 = resp_effort_01;
        ropt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "lungs_cutaway" || organs_mode == "cardiopulmonary_cutaway") {
          ropt.lung_mode = bs::anatomy::LungViewMode::AnteriorCutaway;
        } else if (organs_mode == "lungs_right_cutaway" || organs_mode == "cardiopulmonary_right_cutaway") {
          ropt.lung_mode = bs::anatomy::LungViewMode::RightCutaway;
        } else if (organs_mode == "airway" || organs_mode == "endocrine_neck" || organs_mode == "nerves_viscera") {
          ropt.lung_mode = bs::anatomy::LungViewMode::AirwayOnly;
          if (organs_mode == "endocrine_neck") {
            ropt.include_diaphragm = false;
            ropt.include_bronchial_tree = false;
          } else if (organs_mode == "nerves_viscera") {
            ropt.include_diaphragm = true;
            ropt.include_bronchial_tree = false;
          }
        } else if (organs_mode == "lungs_pleura") {
          ropt.include_parietal_pleura = true;
        }
        const auto rrep = bs::anatomy::attach_respiratory_organs_to_skeleton(sk, g, ropt);
        std::printf("[bs_studio_render] Attached Phase 4.2 respiratory organs (%s, resp=%.2f %s, TLC=%.2fL, VT=%.0fmL, SaO2=%.1f%%): %zu structs, %zu tris, bone_pushes=%zu\n",
                    organs_mode.c_str(), resp_phase_01, rrep.cycle.phase_name.c_str(),
                    rrep.cycle.tlc_l, rrep.cycle.tidal_volume_ml, rrep.cycle.sao2_pct,
                    rrep.total_structures_built, rrep.total_triangles_added, rrep.thoracic_clearance_pushes);
      }
      if (want_hepato) {
        bs::anatomy::HepatobiliaryOrganOptions hopt{};
        hopt.prandial_state_01 = prandial_01;
        hopt.respiration_phase_01 = resp_phase_01;
        hopt.breath_effort_01 = resp_effort_01;
        hopt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "liver_cutaway" || organs_mode == "hepato_cutaway") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::LiverAnteriorCutaway;
        } else if (organs_mode == "liver_couinaud" || organs_mode == "hepato_couinaud") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::CouinaudSegments;
        } else if (organs_mode == "liver_vascular" || organs_mode == "hepato_vascular") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::VascularBiliaryOnly;
        } else if (organs_mode == "digestive_cutaway") {
          hopt.include_liver = false;
        } else if (organs_mode == "gi_vascular") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::VascularBiliaryOnly;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = false;
        } else if (organs_mode == "renal" || organs_mode == "renal_cutaway" || organs_mode == "renal_vascular") {
          hopt.abdominal_great_vessels_only = true;
          hopt.include_liver = false;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = false;
          hopt.include_spleen = false;
        } else if (organs_mode == "retroperitoneum") {
          hopt.include_liver = false;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = true;
          hopt.include_spleen = true;
          hopt.include_portal_hepatic_vessels = true;
        }
        const auto hrep = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk, g, hopt);
        std::printf("[bs_studio_render] Attached Phase 4.3 hepatobiliary/spleen organs (%s, prand=%.2f %s, SLV=%.0fmL, PV=%.0fmL/m, GBEF=%.0f%%): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), prandial_01, hrep.physio.metabolic_phase_name.c_str(),
                    hrep.physio.standard_liver_volume_ml, hrep.physio.portal_venous_flow_ml_min,
                    hrep.physio.gallbladder_ejection_fraction_pct,
                    hrep.total_structures_built, hrep.total_triangles_added, hrep.clearance_pushes);
      }
      if (want_gi) {
        bs::anatomy::GastrointestinalOrganOptions gopt{};
        gopt.prandial_state_01 = prandial_01;
        gopt.peristalsis_phase_01 = peristalsis_01;
        gopt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "gi_cutaway" || organs_mode == "digestive_cutaway") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::GastricDuodenalCutaway;
          if (organs_mode == "digestive_cutaway") gopt.include_gi_vessels = false;
        } else if (organs_mode == "gi_colon" ||
                   organs_mode == "pelvic_sagittal_insitu" ||
                   organs_mode == "pelvic_inlet_insitu") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::LowerGiColonFocus;
          gopt.include_mesentery = false;
          gopt.include_gi_vessels = (organs_mode == "gi_colon");
        } else if (organs_mode == "gi_vascular") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::MesentericVascularOnly;
        } else if (organs_mode == "gi_mesentery") {
          gopt.include_mesentery = true;
        }
        const auto grep = bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sk, g, gopt);
        std::printf("[bs_studio_render] Attached Phase 4.4 GI organs (%s, prand=%.2f %s, stomVol=%.0fmL, pH=%.2f, SMA=%.0fmL/m): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), prandial_01, grep.physio.digestive_phase_name.c_str(),
                    grep.physio.gastric_current_volume_ml, grep.physio.gastric_ph,
                    grep.physio.sma_blood_flow_ml_min,
                    grep.total_structures_built, grep.total_triangles_added, grep.clearance_pushes);
      }
      if (want_renal) {
        bs::anatomy::RenalOrganOptions rnopt{};
        rnopt.cardiac_output_l_min = co_l_min;
        rnopt.respiration_phase_01 = resp_phase_01;
        rnopt.breath_effort_01 = resp_effort_01;
        rnopt.bladder_fill_01 = bladder_fill_01;
        if (organs_mode == "renal_cutaway") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::RenalCoronalCutaway;
        } else if (organs_mode == "urinary" ||
                   organs_mode == "pelvic_sagittal_insitu" ||
                   organs_mode == "pelvic_inlet_insitu") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::UrinaryTractOnly;
          if (organs_mode != "urinary") rnopt.include_kidneys = false;
        } else if (organs_mode == "renal_vascular") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::RenalVascularCast;
        }
        const auto rnrep = bs::anatomy::attach_renal_organs_to_skeleton(sk, g, rnopt);
        std::printf("[bs_studio_render] Attached Phase 4.5 renal/urinary organs (%s, fill=%.2f, GFR=%.1f, RBF=%.0f, bladVol=%.0fmL): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), bladder_fill_01, rnrep.physio.gfr_ml_min_173m2,
                    rnrep.physio.renal_blood_flow_ml_min, rnrep.physio.bladder_volume_ml,
                    rnrep.total_structures_built, rnrep.total_triangles_added, rnrep.clearance_pushes);
      }
      if (want_cns) {
        bs::anatomy::CnsOrganOptions cnsopt{};
        cnsopt.cardiac_output_l_min = co_l_min;
        cnsopt.cardiac_phase_01 = cardiac_phase_01;
        if (organs_mode == "brain" || organs_mode == "vascular_brain" || organs_mode == "nerves_cranial") {
          cnsopt.include_spinal_cord = false;
          if (organs_mode == "vascular_brain" || organs_mode == "nerves_cranial") {
            cnsopt.view_mode = bs::anatomy::CnsViewMode::CerebralVascularCast;
          }
        } else if (organs_mode == "nerves_viscera") {
          cnsopt.include_cerebrum = false;
          cnsopt.include_deep_and_ventricles = false;
          cnsopt.include_circle_of_willis = false;
          cnsopt.include_cerebellum_brainstem = true;
          cnsopt.include_spinal_cord = true;
        } else if (organs_mode == "cns_sagittal") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::MidSagittalCutaway;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_deep") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::VentriclesAndDeepNuclei;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_vascular") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::CerebralVascularCast;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_dura") {
          cnsopt.include_tentorium_dura = true;
        }
        const auto cnsrep = bs::anatomy::attach_cns_organs_to_skeleton(sk, g, cnsopt);
        std::printf("[bs_studio_render] Attached Phase 4.6 CNS organs (%s, Vol=%.0fcm3, ICP=%.1f, CBF=%.0fmL/m, CSF=%.0fmL): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), cnsrep.physio.brain_volume_cm3, cnsrep.physio.icp_mmhg,
                    cnsrep.physio.total_cbf_ml_min, cnsrep.physio.csf_total_volume_ml,
                    cnsrep.total_structures_built, cnsrep.total_triangles_added, cnsrep.clearance_pushes);
      }
      if (want_endo) {
        bs::anatomy::EndocrineReproductiveOptions eopt{};
        if (organs_mode == "endocrine_only" || organs_mode == "endocrine_neck") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::EndocrineOnly;
        } else if (organs_mode == "reproductive" ||
                   organs_mode == "pelvic_organs" ||
                   organs_mode == "pelvic_inlet_insitu") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::ReproductiveOnly;
        } else if (organs_mode == "pelvic_cutaway" ||
                   organs_mode == "pelvic_sagittal_insitu") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::PelvicSagittalCutaway;
        }
        const auto erep = bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sk, g, eopt);
        std::printf("[bs_studio_render] Attached Phase 4.7 endocrine/repro organs (%s, Thyr=%.1fcm3, Thym=%.1fcm3 [%.0f%% lymph], Ut=%.1f, Pr=%.1f): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), erep.physio.thyroid_volume_cm3, erep.physio.thymus_volume_cm3,
                    erep.physio.thymus_lymphoid_fraction * 100.0f,
                    erep.physio.uterus_volume_cm3, erep.physio.prostate_volume_cm3,
                    erep.total_structures_built, erep.total_triangles_added, erep.clearance_pushes);
      }
      if (want_lymph_legacy) {
        bs::anatomy::LymphaticOrganOptions lopt{};
        lopt.prandial_state_01 = prandial_01;
        if (organs_mode == "lymph_only") {
          lopt.view_mode = bs::anatomy::LymphaticViewMode::LymphaticOnly;
        } else if (organs_mode == "lymph_duct") {
          lopt.view_mode = bs::anatomy::LymphaticViewMode::ThoracicDuctFocus;
        }
        const auto lrep = bs::anatomy::attach_lymphatic_organs_to_skeleton(sk, g, lopt);
        std::printf("[bs_studio_render] Attached Phase 4.8 lymphatic organs (%s, Flow=%.2fL/d, TD=%.0fmL/h, Nodes=%zu): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), lrep.physio.total_lymph_flow_l_day,
                    lrep.physio.thoracic_duct_flow_ml_hr, lrep.lymph_nodes_built,
                    lrep.total_structures_built, lrep.total_triangles_added, lrep.clearance_pushes);
      }
      if (want_vasc) {
        bs::anatomy::VascularBuildOptions vopt{};
        vopt.include_core_aorta_cava_trunks = !(want_heart && want_hepato && want_renal);
        if (organs_mode == "vascular_arteries") {
          vopt.view_mode = bs::anatomy::VascularViewMode::ArteriesOnly;
        } else if (organs_mode == "vascular_veins") {
          vopt.view_mode = bs::anatomy::VascularViewMode::VeinsOnly;
        } else if (organs_mode == "vascular_head_neck" || organs_mode == "vascular_brain") {
          vopt.view_mode = bs::anatomy::VascularViewMode::HeadNeckFocus;
        } else if (organs_mode == "vascular_limbs" ||
                   organs_mode == "lymph_upper_limb" ||
                   organs_mode == "lymph_lower_limb") {
          vopt.view_mode = bs::anatomy::VascularViewMode::LimbsFocus;
        }
        const auto vrep = bs::anatomy::attach_systemic_vascular_to_skeleton(sk, g, vopt);
        std::printf("[bs_studio_render] Attached Phase 5A systemic vascular tree (%s, CO=%.2fL/m, cfPWV=%.1fm/s, art=%zu, vein=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), vrep.physio.cardiac_output_l_min, vrep.physio.carotid_femoral_pwv_mps,
                    vrep.arterial_trunks_built, vrep.venous_trunks_built,
                    vrep.total_triangles_added, vrep.bone_clearance_pushes);
      }
      if (want_nerves) {
        bs::anatomy::NervousBuildOptions nopt{};
        if (organs_mode == "nerves_cranial") {
          nopt.view_mode = bs::anatomy::NervousViewMode::CranialHeadNeck;
        } else if (organs_mode == "nerves_plexus") {
          nopt.view_mode = bs::anatomy::NervousViewMode::BrachialUpperLimb;
        } else if (organs_mode == "nerves_autonomic") {
          nopt.view_mode = bs::anatomy::NervousViewMode::AutonomicThorax;
        } else if (organs_mode == "nerves_lumbosacral") {
          nopt.view_mode = bs::anatomy::NervousViewMode::LumbosacralLimb;
        }
        const auto nrep = bs::anatomy::attach_nervous_system_to_skeleton(sk, g, nopt);
        std::printf("[bs_studio_render] Attached Phase 5B nervous system (%s, MedNCV=%.1fm/s, HRV=%.1fms, CN=%zu, Plex=%zu, Auto=%zu, Gang=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), nrep.physio.median_motor_ncv_mps, nrep.physio.hrv_rmssd_ms,
                    nrep.cranial_nerve_trunks, nrep.spinal_plexus_trunks, nrep.autonomic_trunks,
                    nrep.ganglia_nodes_built, nrep.total_triangles_added, nrep.bone_clearance_pushes);
      }
      if (want_lymph_5c) {
        bs::anatomy::LymphaticSystemOptions l5opt{};
        l5opt.physio_in.prandial_state_01 = prandial_01;
        if (organs_mode == "lymph_head_neck") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::HeadNeckWaldeyer;
        } else if (organs_mode == "lymph_thorax_central") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::ThoracicCentral;
        } else if (organs_mode == "lymph_abdomen_pelvis") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::Abdominopelvic;
        } else if (organs_mode == "lymph_upper_limb") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::UpperLimbAxillary;
        } else if (organs_mode == "lymph_lower_limb") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::LowerLimbInguinal;
        }
        const auto l5rep = bs::anatomy::attach_lymphatic_system_to_skeleton(sk, g, l5opt);
        std::printf("[bs_studio_render] Attached Phase 5C full lymphatic system (%s, Flow=%.2fL/d, TD=%.0fmL/h, Layers=%zu, Nodes=%zu, MALT=%zu, Vessels=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), l5rep.physio.total_lymph_flow_l_day,
                    l5rep.physio.thoracic_duct_flow_ml_hr, l5rep.layers_built,
                    l5rep.lymph_nodes_built, l5rep.malt_structures_built, l5rep.collecting_vessels_built,
                    l5rep.total_triangles_added, l5rep.bone_clearance_pushes);
      }
      if (organs_mode == "cns_skull_cut") {
        // Surgical right cranial vault window (x < -0.004 on Head above supraorbital margin) + right vertebral lamina window!
        for (auto& part : sk.parts) {
          if (part.name == "Head") {
            float ymn = 1e9f, ymx = -1e9f;
            for (size_t i = 0; i + 2u < part.positions.size(); i += 3u) {
              ymn = std::min(ymn, part.positions[i + 1u]);
              ymx = std::max(ymx, part.positions[i + 1u]);
            }
            const float y_cut = ymn + 0.34f * (ymx - ymn);
            std::vector<uint32_t> keep;
            keep.reserve(part.indices.size());
            for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
              const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              const float yc = (part.positions[a * 3u + 1u] + part.positions[b * 3u + 1u] + part.positions[c * 3u + 1u]) / 3.0f;
              if (!(xc < -0.004f && yc > y_cut)) {
                keep.push_back(a); keep.push_back(b); keep.push_back(c);
              }
            }
            part.indices.swap(keep);
          } else if (part.name.size() >= 2u && (part.name[0] == 'C' || part.name[0] == 'T' || part.name[0] == 'L') &&
                     std::isdigit(static_cast<unsigned char>(part.name[1]))) {
            // Trim right posterior hemilamina (`x < -0.003` & posterior half) to showcase Spinal Cord in canal!
            float zmn = 1e9f, zmx = -1e9f;
            for (size_t i = 0; i + 2u < part.positions.size(); i += 3u) {
              zmn = std::min(zmn, part.positions[i + 2u]); zmx = std::max(zmx, part.positions[i + 2u]);
            }
            const float z_mid = zmn + 0.56f * (zmx - zmn);
            std::vector<uint32_t> keep;
            keep.reserve(part.indices.size());
            for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
              const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              const float zc = (part.positions[a * 3u + 2u] + part.positions[b * 3u + 2u] + part.positions[c * 3u + 2u]) / 3.0f;
              if (!(xc < -0.002f && zc < z_mid)) {
                keep.push_back(a); keep.push_back(b); keep.push_back(c);
              }
            }
            part.indices.swap(keep);
          }
        }
      }
      if (organs_mode == "pelvic_sagittal_insitu" || organs_mode == "pelvic_inlet_insitu") {
        // Isolate true pelvis + 3-compartment pelvic viscera (Bladder + Urethra + Reproductive + Rectum)
        // for crisp clinical pelvimetry audits without abdominal bowel or leg occlusion!
        const bool is_sag = (organs_mode == "pelvic_sagittal_insitu");
        std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& part) {
          const std::string& n = part.name;
          const bool keep_bone = (n == "Pelvis_L" || n == "Sacrum" || n == "CoccyxCo1ToCo4" ||
                                  n == "PubicSymphysisFibrocartilage" ||
                                  (!is_sag && n == "Pelvis_R"));
          const bool keep_org = (n == "Organ_UretersBladder" || n == "Organ_LargeIntestine" ||
                                 n == "Organ_ReproductiveFemale" || n == "Organ_ReproductiveMale");
          return !(keep_bone || keep_org);
        });
        for (auto& part : sk.parts) {
          const bool filter_mat_blad = (part.name == "Organ_UretersBladder");
          const bool filter_mat_rect = (part.name == "Organ_LargeIntestine");
          const bool clip_x = is_sag && (part.name == "Sacrum" || part.name == "CoccyxCo1ToCo4" ||
                                         part.name == "PubicSymphysisFibrocartilage" ||
                                         filter_mat_blad || filter_mat_rect);
          if (!filter_mat_blad && !filter_mat_rect && !clip_x) continue;
          std::vector<uint32_t> keep;
          keep.reserve(part.indices.size());
          for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
            const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
            if (filter_mat_blad && a < part.vertex_material.size()) {
              const uint8_t vm = part.vertex_material[a];
              if (vm != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::UrinaryBladderWall) &&
                  vm != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::UrethraMucosa)) {
                continue;
              }
            }
            if (filter_mat_rect && a < part.vertex_material.size()) {
              if (part.vertex_material[a] != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GiRectumWall)) {
                continue;
              }
            }
            if (clip_x) {
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              if (xc < -0.0008f) continue;
            }
            keep.push_back(a); keep.push_back(b); keep.push_back(c);
          }
          // For hemisected hollow viscera (UrinaryBladder, Urethra, Rectum) & midline bones (Sacrum/Symphysis),
          // append a dark inner-lining reversed copy so their interior cavities read clearly in mid-sagittal view!
          if (clip_x && !keep.empty()) {
            const size_t base_nv = part.positions.size() / 3u;
            const size_t base_nt = keep.size();
            part.positions.reserve(base_nv * 6u);
            for (size_t k = 0; k < base_nv * 3u; ++k) part.positions.push_back(part.positions[k]);
            if (part.normals.size() == base_nv * 3u) {
              part.normals.reserve(base_nv * 6u);
              for (size_t k = 0; k < base_nv * 3u; ++k) part.normals.push_back(-part.normals[k]);
            }
            if (part.vertex_material.size() == base_nv) {
              part.vertex_material.reserve(base_nv * 2u);
              const uint8_t inner_mat = (filter_mat_blad || filter_mat_rect)
                  ? static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ReproductiveMucosa)
                  : static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TrabecularArch);
              for (size_t k = 0; k < base_nv; ++k) {
                part.vertex_material.push_back((filter_mat_blad || filter_mat_rect) ? inner_mat : part.vertex_material[k]);
              }
            }
            if (part.vertex_ao.size() == base_nv) {
              part.vertex_ao.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_ao.push_back(static_cast<uint8_t>(part.vertex_ao[k] * 0.72f));
            }
            if (part.vertex_joint_id.size() == base_nv) {
              part.vertex_joint_id.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_id.push_back(part.vertex_joint_id[k]);
            }
            if (part.vertex_joint_id_b.size() == base_nv) {
              part.vertex_joint_id_b.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_id_b.push_back(part.vertex_joint_id_b[k]);
            }
            if (part.vertex_joint_w_a.size() == base_nv) {
              part.vertex_joint_w_a.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_w_a.push_back(part.vertex_joint_w_a[k]);
            }
            if (part.vertex_fiber_oct.size() == base_nv * 2u) {
              part.vertex_fiber_oct.reserve(base_nv * 4u);
              for (size_t k = 0; k < base_nv * 2u; ++k) part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[k]);
            }
            keep.reserve(base_nt * 2u);
            for (size_t i = 0; i + 2u < base_nt; i += 3u) {
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i]);
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i + 2u]);
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i + 1u]);
            }
          }
          part.indices.swap(keep);
        }
      }
    }
    // Stage 4.31 Evaluate live 55-disease systemic clinical panel & living-body visual phenotypes (if any diseases set)!
    bs::physiology::ClinicalPanel active_clin_panel{};
    const bool has_clinical_disease = (active_disease_stack.count > 0u);
    if (has_clinical_disease) {
      active_clin_panel = bs::physiology::evaluate_disease_panel(g, active_disease_stack);
      const auto& vis = active_clin_panel.visual;
      active_disease_skin_uniforms = {
          vis.psoriasis_plaque_01, vis.cushing_habitus_01,
          vis.addison_hyperpigment_01, vis.lower_limb_edema_01};
      if (pose_name.empty() && vis.parkinson_facies_01 > 0.35f) pose_name = "parkinson_stooped";
      std::printf("[bs_studio_render] Stage 4.31 Clinical Disease Visuals (%s): SLE=%.2f Pso=%.2f Jaund=%.2f Cyano=%.2f Pallor=%.2f Graves=%.2f Cush=%.2f Add=%.2f Park=%.2f Club=%.2f Edema=%.2f\n",
                  active_clin_panel.summary.c_str(), vis.sle_malar_rash_01, vis.psoriasis_plaque_01,
                  vis.jaundice_icterus_01, vis.cyanosis_01, vis.pallor_anemia_01,
                  vis.graves_exophthalmos_01, vis.cushing_habitus_01, vis.addison_hyperpigment_01,
                  vis.parkinson_facies_01, vis.digital_clubbing_01, vis.lower_limb_edema_01);
    }
    if (adipose_mode != "none") {
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      bs::anatomy::AdiposeFasciaOptions afopt{};
      if (has_clinical_disease) {
        afopt.cushing_habitus_01 = active_clin_panel.visual.cushing_habitus_01;
        afopt.lower_limb_edema_01 = active_clin_panel.visual.lower_limb_edema_01;
      }
      if (adipose_mode == "fascia" || adipose_mode == "deep_fascia") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::DeepFasciaOnly;
      } else if (adipose_mode == "hemisect" || adipose_mode == "dissection") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::HemisectedDissection;
      } else if (adipose_mode == "mammary_cutaway" || adipose_mode == "mammary") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::MammaryCutaway;
      } else if (adipose_mode == "facial" || adipose_mode == "face") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::FacialPadsFocus;
      } else if (adipose_mode == "structural" || adipose_mode == "visceral_pads") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::StructuralPadsOnly;
      } else if (adipose_mode == "perineal" || adipose_mode == "perineum") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::PerinealFocus;
      } else {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::FullBody;
      }
      const auto afrep = bs::anatomy::attach_adipose_fascia_to_skeleton(sk, g, afopt);
      std::printf("[bs_studio_render] Attached Phase 6A adipose/fascia (%s, BF=%.1f%%, SAT=%.1fkg, VAT=%.1fkg, Breast=%.0fcm3, Layers=%zu, Pads=%zu, Lobes=%zu, Cooper=%zu, Peri=%zu, LiveMus=%d): %zu tris\n",
                  adipose_mode.c_str(), afrep.physio.effective_body_fat_fraction * 100.0f,
                  afrep.physio.subcutaneous_fat_kg, afrep.physio.visceral_fat_kg,
                  afrep.physio.mammary_vol_cm3_side, afrep.layers_built,
                  afrep.specialized_pads_built, afrep.mammary_lobes_built,
                  afrep.cooper_ligaments_built, afrep.perineal_structures_built,
                  static_cast<int>(afrep.conformed_to_live_muscles),
                  afrep.total_triangles_added);
    }
    bs::physiology::SkinPhysiologyState active_skp{};
    if (skin_mode != "none") {
      bs::anatomy::SkinBuildOptions skopt{};
      if (skin_mode == "hemisect" || skin_mode == "dissection") {
        skopt.view_mode = bs::anatomy::SkinViewMode::HemisectedLayerDissection;
      } else if (skin_mode == "torso") {
        skopt.view_mode = bs::anatomy::SkinViewMode::TorsoFocus;
      } else {
        skopt.view_mode = bs::anatomy::SkinViewMode::FullBody;
      }
      skopt.physio_in = skin_phys_in;
      if (has_clinical_disease) {
        if (skopt.physio_in.bilirubin_override_mg_dl < 0.0f && active_clin_panel.bilirubin_mg_dl > 1.5f) {
          skopt.physio_in.bilirubin_override_mg_dl = active_clin_panel.bilirubin_mg_dl;
        }
        if (skopt.physio_in.hemoglobin_override_g_dl < 0.0f && active_clin_panel.visual.pallor_anemia_01 > 0.05f) {
          skopt.physio_in.hemoglobin_override_g_dl = active_clin_panel.hemoglobin_g_dl;
        }
        if (skopt.physio_in.spo2_override_pct < 0.0f && active_clin_panel.visual.cyanosis_01 > 0.05f) {
          skopt.physio_in.spo2_override_pct = std::clamp(96.0f - active_clin_panel.visual.cyanosis_01 * 24.0f, 68.0f, 96.0f);
        }
      }
      const auto skrep = bs::anatomy::attach_skin_to_skeleton(sk, g, gt_inst, skopt);
      if (g.age_years >= 62.0 || g.ecm.elastin_factor < 0.85) {
        // Phase G1 Physical XPBD Thin-Shell Cutaneous Draping & 4x Subdivision for geriatric/elastotic studio renders!
        bs::anatomy::SkinThinShellOptions ts_opt{};
        ts_opt.subdivide_4x = (g.age_years >= 74.0);
        ts_opt.substeps = (g.age_years >= 74.0) ? 20 : 14;
        if (pose_name == "geriatric_standing" || pose_name == "geriatric_90" ||
            pose_name == "geriatric_seated" || pose_name == "parkinson_stooped") {
          // Inverse-rotated world gravity in rest frame for ~23 deg forward thoracic kyphosis:
          // pendulous tissue hangs vertically downward off the forward-pitched ribcage!
          ts_opt.gravity_dir = {0.0f, -0.9205f, 0.3907f};
        }
        const auto ts_rep = bs::anatomy::simulate_skin_thin_shell_xpbd(sk, g, ts_opt);
        if (ts_rep.executed) {
          std::printf("[bs_studio_render] Phase G1 XPBD Thin-Shell Skin Draping (age=%.0fy, 4x=%d): tris=%zu, max=%.1fmm, asym=%.2fmm, sc=%zu\n",
                      g.age_years, static_cast<int>(ts_rep.subdivided), ts_rep.total_triangles,
                      ts_rep.max_drape_mm, ts_rep.lr_asymmetry_mm, ts_rep.self_collisions_resolved);
        }
      }
      active_skp = skrep.physio;
      active_skin_uniforms = skrep.physio.shader;
      if (has_clinical_disease) {
        const auto& vis = active_clin_panel.visual;
        active_skin_uniforms.pigment[3] = std::max(active_skin_uniforms.pigment[3], vis.jaundice_icterus_01);
        active_skin_uniforms.surface[2] = std::max(active_skin_uniforms.surface[2], vis.cyanosis_01);
        if (vis.pallor_anemia_01 > 0.05f) {
          active_skin_uniforms.pigment[2] = std::max(0.10f, active_skin_uniforms.pigment[2] * (1.0f - 0.62f * vis.pallor_anemia_01));
        }
      }
      std::printf("[bs_studio_render] Attached Phase 6B biological skin (%s, preset='%.*s', Fitz=%u, ITA=%.1f deg, mel=%.3f, freck=%.2f, jaund=%.2f, cyano=%.2f, BSA=%.2fm2): %zu tris\n",
                  skin_mode.c_str(), static_cast<int>(gt_inst.preset_id.size()), gt_inst.preset_id.data(),
                  static_cast<unsigned>(skrep.physio.genotype_pheno.fitzpatrick_type),
                  skrep.physio.genotype_pheno.ita_deg,
                  skrep.physio.shader.pigment[0], skrep.physio.shader.surface[0],
                  skrep.physio.shader.pigment[3], skrep.physio.shader.surface[2],
                  skrep.physio.body_surface_area_m2, skrep.total_triangles_added);
    } else {
      active_skp = bs::physiology::evaluate_skin_physiology(g, gt_inst, nullptr, skin_phys_in);
      active_skin_uniforms = active_skp.shader;
    }
    bool opaque_living_skin_strip = false;
    bool mouth_open_live_strip = false;
    const bool want_face = (face_mode == "full" || face_mode == "head" || face_mode == "eyes" ||
                            (face_mode == "auto" && skin_mode == "full"));
    if (want_face) {
      bs::anatomy::FaceHeadBuildOptions fopt{};
      fopt.include_head_skin = (face_mode != "eyes");
      fopt.include_gullstrand_eyes = (face_mode != "head");
      fopt.include_oral_cavity = (include_oral && fopt.include_head_skin);
      if (has_clinical_disease) {
        fopt.graves_exophthalmos_01 = active_clin_panel.visual.graves_exophthalmos_01;
        fopt.cushing_moon_face_01 = active_clin_panel.visual.cushing_habitus_01;
        fopt.parkinson_hypomimia_01 = active_clin_panel.visual.parkinson_facies_01;
      }
      // On opaque living full-skin portraits (Head & Jaw stripped), disable raw CT bone inflation so delicate
      // BFAC0001 cheekbones, chins, temples & sealed lips stay 100% distortion-free!
      fopt.enforce_bone_clearance = !(skin_mode == "full" && fopt.include_head_skin && !lacrimal_anatomy && !nasal_anatomy && !ear_anatomy);
      // Stage 4.11 SOTA Physiological Pupillometry & Wyatt (2000) Elastic Iris Biomechanics!
      bs::physiology::PupilDynamicsInput p_in = pupil_in;
      if (!pupil_explicit && !tear_preset.empty()) {
        if (tear_preset == "emotional" || tear_preset == "crying") p_in.sympathetic_arousal_01 = std::max(p_in.sympathetic_arousal_01, 0.35f);
        else if (tear_preset == "sobbing" || tear_preset == "weeping") p_in.sympathetic_arousal_01 = std::max(p_in.sympathetic_arousal_01, 0.55f);
      }
      const auto p_dyn = bs::physiology::evaluate_pupil_iris_dynamics(g, p_in);
      fopt.pupil_dilation_01 = p_dyn.left.relative_radius_01;
      fopt.pupil_dilation_r_01 = p_dyn.right.relative_radius_01;
      fopt.pupil_furrow_relief_01 = p_dyn.shader_pupil_state[2];
      fopt.pupil_fundus_reflex_01 = p_dyn.shader_pupil_state[3];
      // Stage 4.13 SOTA External Ear (Auricle / Pinna) Genetic & Clinical Biodiversity!
      if (!ear_preset.empty()) {
        (void)bs::anatomy::parse_auricle_biodiversity_preset(ear_preset, fopt.auricle.preset);
      }
      fopt.auricle.include_elastic_cartilage = ear_anatomy;
      if (ear_flare_deg >= 0.0f || ear_lobe_attach >= 0.0f || ear_darwin_01 >= 0.0f || ear_franks_01 >= 0.0f) {
        fopt.auricle.params_override = bs::anatomy::evaluate_auricle_biodiversity(g, gt_inst, fopt.auricle.preset);
        if (ear_flare_deg >= 0.0f) fopt.auricle.params_override.protrusion_angle_deg = ear_flare_deg;
        if (ear_lobe_attach >= 0.0f) fopt.auricle.params_override.earlobe_attachment_01 = ear_lobe_attach;
        if (ear_darwin_01 >= 0.0f) {
          fopt.auricle.params_override.darwin_tubercle_l_01 = ear_darwin_01;
          fopt.auricle.params_override.darwin_tubercle_r_01 = ear_darwin_01;
        }
        if (ear_franks_01 >= 0.0f) fopt.auricle.params_override.franks_sign_crease_01 = ear_franks_01;
        fopt.auricle.override_params = true;
      }
      // Stage 4.14 SOTA Nasal Cavity, Cartilages, Turbinates, Sinuses, Vibrissae & 14-Axis GWAS Biodiversity!
      if (!nasal_preset.empty()) {
        (void)bs::anatomy::parse_nasal_biodiversity_preset(nasal_preset, fopt.nasal.preset);
      }
      fopt.nasal.include_hyaline_cartilages = nasal_anatomy;
      fopt.nasal.include_mucosa_turbinates = nasal_anatomy;
      fopt.nasal.include_paranasal_sinuses = nasal_anatomy;
      fopt.nasal.sagittal_cutaway_mode = nasal_sagittal;
      if (!tear_preset.empty() && (tear_preset == "emotional" || tear_preset == "sobbing" || tear_preset == "crying")) {
        fopt.nasal.crying_tear_intensity_01 = (tear_intensity_01 >= 0.0f) ? tear_intensity_01 : 0.78f;
      }
      if (nasal_hump > -50.0f || nasal_width > -50.0f || nasal_tip_rot > -50.0f ||
          nasal_deviation_mm > -50.0f || nasal_cycle_01 >= 0.0f || nasal_rhinitis_01 >= 0.0f) {
        fopt.nasal.params_override = bs::anatomy::evaluate_nasal_biodiversity(
            g, gt_inst, fopt.nasal.preset, nullptr, fopt.nasal.crying_tear_intensity_01);
        if (nasal_hump > -50.0f) fopt.nasal.params_override.dorsal_profile = nasal_hump;
        if (nasal_width > -50.0f) fopt.nasal.params_override.alar_width = nasal_width;
        if (nasal_tip_rot > -50.0f) fopt.nasal.params_override.tip_rotation_deg = nasal_tip_rot;
        if (nasal_deviation_mm > -50.0f) fopt.nasal.params_override.septal_deviation_mm = nasal_deviation_mm;
        if (nasal_cycle_01 >= 0.0f) fopt.nasal.params_override.nasal_cycle_phase_01 = nasal_cycle_01;
        if (nasal_rhinitis_01 >= 0.0f) fopt.nasal.params_override.rhinitis_congestion_01 = nasal_rhinitis_01;
        fopt.nasal.override_params = true;
      }
      if (p_dyn.left.lid_ptosis_01 > 0.01f || p_dyn.right.lid_ptosis_01 > 0.01f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.blink_l = std::max(fopt.facs.blink_l, p_dyn.left.lid_ptosis_01);
        fopt.facs.blink_r = std::max(fopt.facs.blink_r, p_dyn.right.lid_ptosis_01);
      }
      if (!expression_name.empty()) {
        bs::anatomy::FacialExpressionFacs exf{};
        if (bs::anatomy::parse_facial_expression_preset(expression_name, exf)) {
          fopt.facs = exf;
          fopt.override_facs = true;
        }
      }
      float eff_gaze_yaw = gaze_yaw_deg;
      float eff_gaze_pitch = gaze_pitch_deg;
      if (gaze_camera) {
        float pose_head_yaw = 0.0f, pose_head_pitch = 0.0f;
        if (!pose_name.empty()) {
          std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe_tmp{};
          std::array<float, 3> pr_tmp{};
          if (bs::physics::fill_named_body_pose(pose_name, pe_tmp, pr_tmp)) {
            pose_head_yaw = pr_tmp[1] + pe_tmp[1][1] + pe_tmp[2][1] + pe_tmp[3][1] + pe_tmp[4][1];
            pose_head_pitch = -(pr_tmp[0] + pe_tmp[1][0] + pe_tmp[2][0] + pe_tmp[3][0] + pe_tmp[4][0]);
          }
        }
        eff_gaze_yaw = std::clamp(yaw_deg - pose_head_yaw, -22.0f, 22.0f);
        eff_gaze_pitch = std::clamp(pitch_deg - pose_head_pitch, -14.0f, 14.0f);
      }
      if (gaze_camera || std::fabs(eff_gaze_yaw) > 0.01f || std::fabs(eff_gaze_pitch) > 0.01f || blink_01 > 0.01f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.gaze_yaw_deg = eff_gaze_yaw;
        fopt.facs.gaze_pitch_deg = eff_gaze_pitch;
        fopt.facs.blink_l = std::max(fopt.facs.blink_l, blink_01);
        fopt.facs.blink_r = std::max(fopt.facs.blink_r, blink_01);
      }
      bs::anatomy::TongueArticulationParams t_art{};
      const bool has_tongue_preset = (!tongue_preset.empty() && tongue_preset != "off" &&
                                      bs::anatomy::parse_tongue_articulation_preset(tongue_preset, t_art));
      if (has_tongue_preset && t_art.jaw_open_01 > 0.05f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.au26_jaw_drop = std::max(fopt.facs.au26_jaw_drop, t_art.jaw_open_01);
        fopt.facs.au25_lips_part = std::max(fopt.facs.au25_lips_part, t_art.jaw_open_01 * 0.94f);
      }
      const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, g, gt_inst, fopt);
      if (g.age_years >= 68.0) {
        bs::anatomy::apply_geriatric_head_face_sculpt(sk, g, 1.0f);
      }
      active_face_uniforms = frep.shader;
      // Attach Stage 4.9 SOTA Anatomical Tongue, Muscular Hydrostat & Oral Cavity (replaces basic oral layer!)
      if (include_oral && (has_tongue_preset || fopt.include_oral_cavity)) {
        bs::anatomy::OralTongueBuildOptions oopt{};
        oopt.sagittal_cutaway_mode = tongue_cutaway;
        oopt.articulation = t_art;
        oopt.clinical = tongue_clin;
        oopt.include_intrinsic_muscles = (tongue_cutaway || oral_only);
        oopt.include_extrinsic_muscles = (tongue_cutaway || oral_only);
        oopt.has_live_mouth_ref = frep.used_face_atlas;
        oopt.mouth_ctr_ref = frep.live_landmarks.mouth_ctr;
        const float au26 = fopt.override_facs ? fopt.facs.au26_jaw_drop : 0.0f;
        oopt.jaw_rot_rad_ref = std::clamp(au26, 0.0f, 1.0f) * (15.5f * kDeg2Rad);
        if (frep.used_face_atlas && has_tongue_preset) {
          const float h_sc_tmj = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
          // Anchor TMJ pivot strictly relative to live BFAC0001 mouth_ctr (NOT shifted raw CT Jaw!)
          oopt.tmj_pivot_ref = {
              frep.live_landmarks.mouth_ctr[0],
              frep.live_landmarks.mouth_ctr[1] + 0.044f * h_sc_tmj,
              frep.live_landmarks.mouth_ctr[2] - 0.088f * h_sc_tmj,
          };
        }
        // Align CT dentition arches cleanly behind live BFAC0001 lips BEFORE jaw opening so living open-mouth views
        // (e.g. Hannah tongue protrusion) show perfectly seated pearly teeth with zero CT mandible projection!
        if (frep.used_face_atlas && has_tongue_preset) {
          float t_min_y = 1e9f, t_max_y = -1e9f, t_max_z = -1e9f, t_cx = 0.0f;
          size_t t_cnt = 0u;
          for (const auto& pt : sk.parts) {
            if (pt.name != "UpperDentition16" && pt.name != "LowerDentition16") continue;
            for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
              t_cx += pt.positions[i];
              t_min_y = std::min(t_min_y, pt.positions[i + 1u]);
              t_max_y = std::max(t_max_y, pt.positions[i + 1u]);
              t_max_z = std::max(t_max_z, pt.positions[i + 2u]);
              ++t_cnt;
            }
          }
          if (t_cnt > 20u) {
            const float h_sc = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
            const float dx_t = frep.live_landmarks.mouth_ctr[0] - (t_cx / static_cast<float>(t_cnt));
            const float dy_t = frep.live_landmarks.mouth_ctr[1] - 0.5f * (t_min_y + t_max_y);
            const float dz_t = (frep.live_landmarks.mouth_ctr[2] - 0.011f * h_sc) - t_max_z;
            for (auto& pt : sk.parts) {
              if (pt.name != "UpperDentition16" && pt.name != "LowerDentition16") continue;
              for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
                pt.positions[i] += dx_t;
                pt.positions[i + 1u] += dy_t;
                pt.positions[i + 2u] += dz_t;
              }
            }
          }
        }
        const auto orep = bs::anatomy::attach_oral_tongue_to_skeleton(sk, g, oopt);
        active_oral_uniforms = orep.shader;
        // Synchronously open live mandible (`Jaw`) & `LowerDentition16` around TMJ pivot when jaw_open_01 > 0!
        if (oopt.jaw_rot_rad_ref > 1e-4f) {
          const float pv_y = orep.landmarks.tmj_pivot[1], pv_z = orep.landmarks.tmj_pivot[2];
          const float cj = std::cos(oopt.jaw_rot_rad_ref), sj = std::sin(oopt.jaw_rot_rad_ref);
          for (auto& pt : sk.parts) {
            if (pt.name != "Jaw" && pt.name != "LowerDentition16") continue;
            for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
              const float dy = pt.positions[i + 1u] - pv_y;
              const float dz = pt.positions[i + 2u] - pv_z;
              pt.positions[i + 1u] = pv_y + dy * cj - dz * sj;
              pt.positions[i + 2u] = pv_z + dy * sj + dz * cj;
            }
            for (size_t i = 0; i + 2u < pt.normals.size(); i += 3u) {
              const float ny = pt.normals[i + 1u], nz = pt.normals[i + 2u];
              pt.normals[i + 1u] = ny * cj - nz * sj;
              pt.normals[i + 2u] = ny * sj + nz * cj;
            }
          }
        }
        std::printf("[bs_studio_render] Attached Stage 4.9 SOTA Tongue & Oral Cavity (preset='%s', vol=%.1fcm3, vall=%zu, fungi=%zu, mus=%zu): %zu layers, %zu tris\n",
                    tongue_preset.empty() ? "rest" : tongue_preset.c_str(),
                    orep.tongue_volume_cm3, orep.papillae_vallatae_count,
                    orep.papillae_fungiformes_count, orep.muscles_built,
                    orep.layers_built, orep.total_triangles_added);
      }
      if (!disable_skin_maps) {
        active_skin_map_params = bs::render::build_procedural_skin_map_params(
            g, gt_inst, active_skp, frep, skin_map_res, 512);
        if (beard_override_01 >= 0.0f) active_skin_map_params.beard_shadow_01 = beard_override_01;
        if (has_clinical_disease) {
          const auto& vis = active_clin_panel.visual;
          active_skin_map_params.jaundice_01 = std::max(active_skin_map_params.jaundice_01, vis.jaundice_icterus_01);
          active_skin_map_params.sle_malar_rash_01 = vis.sle_malar_rash_01;
          active_skin_map_params.cushing_plethora_01 = vis.cushing_habitus_01;
          active_skin_map_params.addison_bronze_01 = vis.addison_hyperpigment_01;
          active_skin_map_params.pallor_anemia_01 = vis.pallor_anemia_01;
          active_skin_map_params.psoriasis_01 = vis.psoriasis_plaque_01;
        }
        has_skin_map_params = true;
      }
      std::printf("[bs_studio_render] Attached Stage 2 Head/Face & Gullstrand Eyes (%s, expr='%s', iris=[%.2f,%.2f,%.2f], pupil=%.2f): %zu layers, %zu tris\n",
                  face_mode.c_str(), expression_name.empty() ? "resting" : expression_name.c_str(),
                  frep.shader.iris_color[0], frep.shader.iris_color[1], frep.shader.iris_color[2],
                  frep.shader.iris_params[0], frep.layers_built, frep.total_triangles_added);

      // Attach Stage 4.10 SOTA Lacrimal Apparatus & Physical Refractive Tears (welling lake, geodesic cheek trails & droplets!)
      if (!tear_preset.empty() || lacrimal_anatomy) {
        bs::anatomy::LacrimalBuildOptions lopt{};
        if (!tear_preset.empty()) (void)bs::anatomy::parse_tear_trigger_preset(tear_preset, lopt.trigger);
        lopt.intensity_01 = tear_intensity_01;
        lopt.tear_time_s = tear_time_s;
        lopt.include_anatomy_glands = lacrimal_anatomy;
        lopt.include_dynamic_tears = (!tear_preset.empty());
        lopt.has_live_face_landmarks = frep.used_face_atlas;
        lopt.live_face_landmarks = frep.live_landmarks;
        const auto lrep = bs::anatomy::attach_lacrimal_tears_to_skeleton(sk, g, lopt);
        // Couple crying vascular flush & tear-lake wetness seamlessly into face/skin PBR uniforms!
        active_skin_uniforms.flags[2] = std::max(active_skin_uniforms.flags[2], lrep.physio.periorbital_flush_01 * 0.52f);
        active_face_uniforms.iris_params[3] = std::clamp(
            0.30f + 0.70f * std::max(lrep.physio.welling_01, (lopt.trigger == bs::anatomy::TearTriggerKind::DryEyeSicca) ? 0.05f : 0.75f),
            0.05f, 1.0f);
        std::printf("[bs_studio_render] Attached Stage 4.10 SOTA Lacrimal/Tears (trigger='%s', flow=%.1fuL/m, men=%.2fmm, trails=%zu, drops=%zu, gap=%.2fmm): %zu layers, %zu tris\n",
                    tear_preset.empty() ? "anatomy" : tear_preset.c_str(),
                    lrep.physio.secretion_ul_per_min, lrep.physio.meniscus_height_mm,
                    lrep.trails_emitted, lrep.droplets_emitted, lrep.max_skin_gap_mm,
                    lrep.layers_built, lrep.total_triangles_added);
        // On isolated skeletal lacrimal anatomy renders (no head skin), open a clean surgical window on the right
        // anterior maxilla so BOTH intact left orbital gland/canaliculi AND full right 18 mm NLD are 100% visible!
        if (lacrimal_anatomy && !fopt.include_head_skin) {
          const float h_sc = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
          const float ey = 0.5f * (frep.live_landmarks.eye_l[1] + frep.live_landmarks.eye_r[1]);
          const float ez = 0.5f * (frep.live_landmarks.eye_l[2] + frep.live_landmarks.eye_r[2]);
          for (auto& pt : sk.parts) {
            if (pt.name != "Head") continue;
            std::vector<uint32_t> keep;
            keep.reserve(pt.indices.size());
            for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
              const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
              const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
              const float yc = (pt.positions[a * 3u + 1u] + pt.positions[b * 3u + 1u] + pt.positions[c * 3u + 1u]) / 3.0f;
              const float zc = (pt.positions[a * 3u + 2u] + pt.positions[b * 3u + 2u] + pt.positions[c * 3u + 2u]) / 3.0f;
              const bool in_nld_window = (xc < -0.005f * h_sc && xc > -0.044f * h_sc &&
                                          yc < ey - 0.003f * h_sc && yc > ey - 0.044f * h_sc &&
                                          zc > ez - 0.012f * h_sc);
              if (in_nld_window) continue;
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
            pt.indices.swap(keep);
          }
        }
      }

      const bool want_hair = (hair_mode == "full" || hair_mode == "scalp" || hair_mode == "brows" ||
                              (hair_mode == "auto" && fopt.include_head_skin));
      if (want_hair) {
        bs::anatomy::HairBuildOptions hopt{};
        hopt.include_scalp = (hair_mode != "brows");
        hopt.include_eyebrows = true;
        hopt.include_eyelashes = true;
        hopt.include_beard = (hair_mode != "brows");
        hopt.include_vellus_peach_fuzz = include_vellus && fopt.include_head_skin;
        hopt.include_body_pubic_hair = (outfit_mode == "none" || outfit_mode == "off");
        hopt.beard_override_01 = beard_override_01;
        hopt.physics = hair_phys;
        // Automatically rotate world gravity into head-local rest frame when a tilted body pose is active!
        if (!pose_name.empty()) {
          std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe_h{};
          std::array<float, 3> pr_h{};
          if (bs::physics::fill_named_body_pose(pose_name, pe_h, pr_h)) {
            const float head_pitch = (pr_h[0] + pe_h[1][0] + pe_h[2][0] + pe_h[3][0] + pe_h[4][0]) * kDeg2Rad;
            const float head_roll  = (pr_h[2] + pe_h[1][2] + pe_h[2][2] + pe_h[3][2] + pe_h[4][2]) * kDeg2Rad;
            // Inverse rotate world (0, -9.81, 0) into head rest space so hair drapes naturally with gravity!
            hopt.physics.gravity_mps2 = {
                -9.81f * std::sin(head_roll),
                -9.81f * std::cos(head_roll) * std::cos(head_pitch),
                 9.81f * std::sin(head_pitch),
            };
          }
        }
        if (!hairstyle_slug.empty()) {
          bs::anatomy::HairStylePreset hsp{};
          if (bs::anatomy::parse_hairstyle_preset(hairstyle_slug, hsp)) hopt.style = hsp;
        }
        const auto hrep = bs::anatomy::attach_hair_to_skeleton(sk, g, gt_inst, hopt);
        active_hair_uniforms = hrep.shader;
        std::printf("[bs_studio_render] Attached Stage 3/4.12 Physical Hair (%s, style=%u, scalp=%zu, brow=%zu, lash=%zu, beard=%zu, vellus=%zu, xpbd=%zu, strain=%.2f%%): %zu tris\n",
                    hair_mode.c_str(), static_cast<unsigned>(hrep.resolved_style),
                    hrep.scalp_strands, hrep.eyebrow_strands, hrep.eyelash_strands,
                    hrep.beard_strands, hrep.vellus_strands,
                    hrep.physics_report.strands_solved, hrep.physics_report.max_length_strain_pct,
                    hrep.total_triangles_added);
      }

      const bool want_ext = (extremities_mode == "full" || extremities_mode == "hands" || extremities_mode == "feet" ||
                             (extremities_mode == "auto" && skin_mode != "none" && skin_mode != "off"));
      if (want_ext) {
        bs::anatomy::ExtremityBuildOptions eopt{};
        eopt.include_hands = (extremities_mode != "feet");
        eopt.include_feet = (extremities_mode != "hands");
        if (has_clinical_disease) eopt.digital_clubbing_01 = active_clin_panel.visual.digital_clubbing_01;
        const auto erep = bs::anatomy::attach_extremities_to_skeleton(sk, g, eopt);
        std::printf("[bs_studio_render] Attached Stage 4A Fleshy Extremities (%s, nails=%zu): %zu layers, %zu tris\n",
                    extremities_mode.c_str(), erep.nail_vertices, erep.layers_built, erep.total_triangles_added);
        // Defer opaque full-skin internal-layer occlusion until AFTER `extract_ct_skeleton_rig` & posed kinematics!
        mouth_open_live_strip = has_tongue_preset ||
                                (fopt.override_facs && (fopt.facs.au26_jaw_drop > 0.22f || fopt.facs.au25_lips_part > 0.45f));
        if (!xray_mode && skin_mode == "full" && erep.layers_built > 0u &&
            !heart_only && !oral_only && !nasal_anatomy && !lacrimal_anatomy && !ear_anatomy) {
          opaque_living_skin_strip = true;
        }
      }

      if (outfit_mode != "none" && outfit_mode != "off") {
        bs::anatomy::ClothingBuildOptions copt{};
        bs::anatomy::CharacterOutfitPreset op{};
        if (bs::anatomy::parse_outfit_preset(outfit_mode, op)) copt.outfit = op;
        copt.has_live_face_landmarks = frep.used_face_atlas;
        copt.live_face_landmarks = frep.live_landmarks;
        const auto crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, g, gt_inst, copt);
        active_cloth_uniforms = crep.shader;
        std::printf("[bs_studio_render] Attached Stage 4B Clothing & Props (%s, preset=%u, props=%zu): %zu layers, %zu tris\n",
                    outfit_mode.c_str(), static_cast<unsigned>(crep.resolved_outfit),
                    crep.prop_primitives, crep.layers_built, crep.total_triangles_added);
      }
    } else if (nasal_anatomy) {
      // Standalone Stage 4.14 SOTA Internal Nasal Cavity, Hyaline Cartilages, Erectile Turbinates,
      // Kiesselbach's Plexus, `Regio olfactoria` + CN I & All 4 Paranasal Sinuses on skeletal cranium!
      bs::anatomy::NasalBuildOptions nopt{};
      if (!nasal_preset.empty()) (void)bs::anatomy::parse_nasal_biodiversity_preset(nasal_preset, nopt.preset);
      nopt.include_hyaline_cartilages = true;
      nopt.include_mucosa_turbinates = true;
      nopt.include_paranasal_sinuses = true;
      nopt.include_vibrissae = false;
      nopt.sagittal_cutaway_mode = nasal_sagittal;
      auto np = bs::anatomy::evaluate_nasal_biodiversity(g, gt_inst, nopt.preset);
      if (nasal_hump > -50.0f) np.dorsal_profile = nasal_hump;
      if (nasal_width > -50.0f) np.alar_width = nasal_width;
      if (nasal_tip_rot > -50.0f) np.tip_rotation_deg = nasal_tip_rot;
      if (nasal_deviation_mm > -50.0f) np.septal_deviation_mm = nasal_deviation_mm;
      if (nasal_cycle_01 >= 0.0f) np.nasal_cycle_phase_01 = nasal_cycle_01;
      if (nasal_rhinitis_01 >= 0.0f) np.rhinitis_congestion_01 = nasal_rhinitis_01;
      bs::anatomy::FaceAtlasLandmarks empty_lm{};
      empty_lm.nose_tip = {0.0f, 0.0f, 0.0f};
      const auto nrep = bs::anatomy::attach_nasal_cavity_to_skeleton(sk, g, gt_inst, empty_lm, np, nopt);
      if (nasal_sagittal) {
        // Hemisect right half (`x < -0.001 m`) of cranium & dentition so sagittal view exposes 100% of
        // nasal septum, Kiesselbach's plexus, erectile turbinates, Regio olfactoria CN I & all 4 sinuses!
        for (auto& pt : sk.parts) {
          if (pt.name.rfind("Nasal_", 0) == 0) continue;
          std::vector<uint32_t> keep;
          keep.reserve(pt.indices.size() / 2u);
          for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
            const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
            const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
            if (xc >= -0.001f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          pt.indices.swap(keep);
        }
      }
      std::printf("[bs_studio_render] Attached Standalone Stage 4.14 SOTA Nasal Anatomy (preset='%s', cart=%zu, muco=%zu, sinu=%zu, CN1=%zu, Kiessel=%zu)\n",
                  nasal_preset.empty() ? "auto" : nasal_preset.c_str(),
                  nrep.cartilage_triangles, nrep.mucosa_turbinate_triangles, nrep.sinus_triangles,
                  nrep.olfactory_filaments_count, nrep.kiesselbach_branches_count);
    } else if (larynx_anatomy) {
      // Standalone Stage 4.16 SOTA Pharynx, Larynx, Dynamic Vocal Folds (`Plicae vocales`) & Upper Trachea!
      bs::anatomy::PharynxLarynxBuildOptions lopt{};
      (void)bs::anatomy::parse_larynx_glottic_state(larynx_state, lopt.state);
      (void)bs::anatomy::parse_larynx_pathology_preset(larynx_pathology, lopt.clinical);
      lopt.posterior_laryngoscopy_cutaway = larynx_laryngoscopy;
      lopt.sagittal_cutaway_mode = larynx_sagittal;
      if (larynx_laryngoscopy) {
        lopt.include_naso_oropharynx = false;  // Unobstructed superior endoscopic laryngoscopy view straight down onto glottis!
      }
      const auto lrep = bs::anatomy::attach_pharynx_larynx_to_skeleton(sk, g, lopt);
      if (larynx_only) {
        std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
          return part.name.rfind("Pharynx_", 0) != 0 && part.name.rfind("Larynx_", 0) != 0 && part.name != "Hyoid";
        });
      }
      std::printf("[bs_studio_render] Attached Stage 4.16 SOTA Pharynx/Larynx (state='%s', patho='%s', F0=%.0fHz, area=%.0fmm2, epi=%.0fdeg, layers=%zu)\n",
                  larynx_state.c_str(), larynx_pathology.c_str(),
                  lrep.physio.fundamental_freq_hz, lrep.physio.glottic_area_mm2,
                  lrep.physio.epiglottis_tilt_deg, lrep.layers_built);
    } else if (!tongue_preset.empty() && tongue_preset != "off") {
      // Standalone isolated SOTA Tongue & Oral Cavity on skeletal/cranial targets (no skin/face needed!)
      bs::anatomy::OralTongueBuildOptions oopt{};
      (void)bs::anatomy::parse_tongue_articulation_preset(tongue_preset, oopt.articulation);
      oopt.sagittal_cutaway_mode = tongue_cutaway;
      oopt.clinical = tongue_clin;
      const auto orep = bs::anatomy::attach_oral_tongue_to_skeleton(sk, g, oopt);
      active_oral_uniforms = orep.shader;
      const float jaw_r = std::clamp(oopt.articulation.jaw_open_01, 0.0f, 1.0f) * (15.5f * kDeg2Rad);
      if (jaw_r > 1e-4f) {
        const float pv_y = orep.landmarks.tmj_pivot[1], pv_z = orep.landmarks.tmj_pivot[2];
        const float cj = std::cos(jaw_r), sj = std::sin(jaw_r);
        for (auto& pt : sk.parts) {
          if (pt.name != "Jaw" && pt.name != "LowerDentition16") continue;
          for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
            const float dy = pt.positions[i + 1u] - pv_y;
            const float dz = pt.positions[i + 2u] - pv_z;
            pt.positions[i + 1u] = pv_y + dy * cj - dz * sj;
            pt.positions[i + 2u] = pv_z + dy * sj + dz * cj;
          }
          for (size_t i = 0; i + 2u < pt.normals.size(); i += 3u) {
            const float ny = pt.normals[i + 1u], nz = pt.normals[i + 2u];
            pt.normals[i + 1u] = ny * cj - nz * sj;
            pt.normals[i + 2u] = ny * sj + nz * cj;
          }
        }
      }
      std::printf("[bs_studio_render] Attached Standalone Stage 4.9 SOTA Tongue (preset='%s', vol=%.1fcm3, mus=%zu): %zu layers, %zu tris\n",
                  tongue_preset.c_str(), orep.tongue_volume_cm3, orep.muscles_built,
                  orep.layers_built, orep.total_triangles_added);
    }
    if (oral_only) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name.rfind("Oral_", 0) != 0 && part.name != "Jaw" && part.name != "Hyoid" &&
               part.name != "UpperDentition16" && part.name != "LowerDentition16";
      });
      if (tongue_cutaway) {
        // Hemisect right half (`x < -0.001 m`) of Jaw, teeth & palate so sagittal lateral view exposes 100% of
        // M. genioglossus (on symphysis), M. hyoglossus (on Hyoid), all 4 intrinsic muscles, septum & palate rugae!
        for (auto& pt : sk.parts) {
          if (pt.name != "Jaw" && pt.name != "UpperDentition16" && pt.name != "LowerDentition16" &&
              pt.name != "Oral_PalateGingivaUvula") continue;
          std::vector<uint32_t> keep;
          keep.reserve(pt.indices.size() / 2u);
          for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
            const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
            const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
            if (xc >= -0.001f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          pt.indices.swap(keep);
        }
      }
    } else if (heart_only) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name.rfind("Organ_", 0) != 0 && part.name.rfind("Vascular_", 0) != 0 &&
               part.name.rfind("Nerves_", 0) != 0 && part.name.rfind("Lymph_", 0) != 0 &&
               part.name.rfind("Fascia_", 0) != 0 && part.name.rfind("Adipose_", 0) != 0;
      });
    } else if (anterior_thorax_cutaway) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name == "Sternum" || part.name == "CostalCartilages";
      });
      // Trim anterior half (z > +0.032 m) of Ribs 2-9 to open a surgical thoracic window onto the beating heart!
      for (auto& part : sk.parts) {
        if (part.name.rfind("Rib", 0) == 0 && part.name != "Rib1_L" && part.name != "Rib1_R" &&
            part.name != "Rib10_L" && part.name != "Rib10_R" && part.name != "Rib11_L" &&
            part.name != "Rib11_R" && part.name != "Rib12_L" && part.name != "Rib12_R") {
          std::vector<uint32_t> keep;
          keep.reserve(part.indices.size());
          for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
            const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
            const float zc = (part.positions[a * 3u + 2u] + part.positions[b * 3u + 2u] + part.positions[c * 3u + 2u]) / 3.0f;
            if (zc < 0.032f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          part.indices.swap(keep);
        }
      }
    }
    if (!pose_name.empty()) {
      const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, rig);
      if (pose_name == "drivesim" || pose_name == "drivesim_steer" || pose_name == "drivesim_shift") {
        const auto vpreset = bs::physics::parse_vehicle_preset(vehicle_name);
        const bs::physics::CockpitSpec cock = bs::physics::make_vehicle_cockpit_preset(vpreset);
        bs::physics::DriveSimControlInputs inp =
            (drivesim_anim_t >= 0.0f) ? bs::physics::evaluate_drivesim_animation_inputs(vpreset, drivesim_anim_t)
                                      : bs::physics::DriveSimControlInputs{};
        if (drivesim_anim_t < 0.0f) {
          inp.steer_angle_deg = drivesim_steer_deg;
          inp.shifting_blend_01 = (pose_name == "drivesim_shift") ? std::max(drivesim_shift_01, 1.0f) : drivesim_shift_01;
          inp.gear = bs::physics::GearSelector::Gear5;
          inp.sequential_pull = (inp.shifting_blend_01 > 0.5f) ? 1 : 0;
          inp.turn_signal = drivesim_signal;
          inp.clutch_01 = (drivesim_clutch_01 > 0.01f) ? drivesim_clutch_01 : ((inp.shifting_blend_01 > 0.5f) ? 0.85f : 0.0f);
          inp.brake_01 = drivesim_brake_01;
          inp.throttle_01 = (inp.shifting_blend_01 > 0.5f || inp.brake_01 > 0.1f) ? 0.0f : drivesim_throttle_01;
        }
        const auto dp = bs::physics::solve_drivesim_cockpit_pose(rig, cock, inp, pose_collision_guard);
        std::printf("[bs_studio_render] DriveSim '%s' (%s): steer=%.0f deg, shift=%.2f, palm_err=(%.1f,%.1f)mm, xover=%d, pen=%.2fmm\n",
                    vehicle_name.c_str(), pose_name.c_str(), inp.steer_angle_deg, inp.shifting_blend_01,
                    dp.left_palm_grip_err_mm, dp.right_palm_grip_err_mm,
                    static_cast<int>(dp.hand_over_hand_crossover_active),
                    dp.collision_report.max_penetration_after_mm);
        bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, dp.joint_euler_deg, dp.root_rot_deg, false, &g);
        bs::physics::apply_drivesim_hand_articulation_to_skeleton(sk, rig, dp, 0.0f);
        if (drivesim_props) {
          sk.parts.push_back(bs::physics::build_drivesim_cockpit_props_mesh(rig, cock, inp, 0.0f));
        }
      } else {
        std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
        std::array<float, 3> pr{};
        if (bs::physics::fill_named_body_pose(pose_name, pe, pr)) {
          if (pose_collision_guard) {
            const auto crep = bs::physics::solve_body_self_collisions(rig, pe, pr);
            std::printf("[bs_studio_render] Pose '%s' collision guard: pen %.1f -> %.2f mm (resolved=%u, cranium=%d, thigh=%d)\n",
                        pose_name.c_str(), crep.max_penetration_before_mm, crep.max_penetration_after_mm,
                        crep.contacts_resolved, static_cast<int>(crep.deflected_off_cranium),
                        static_cast<int>(crep.deflected_off_thigh_knee));
          }
          bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, pe, pr, true, &g);
        }
      }
    }
    if (skin_mode == "full" && !xray_mode && !heart_only && !oral_only && !nasal_anatomy && !lacrimal_anatomy && !ear_anatomy) {
      // Always run the Anatomical Containment Engine BEFORE stripping internal layers so raw bone/muscle/organ
      // poke-throughs are never silently swept under the rug!
      bs::anatomy::ContainmentAuditOptions ca_opt{};
      ca_opt.allow_open_oral_aperture = mouth_open_live_strip;
      ca_opt.emit_console_warnings = true;
      ca_opt.max_console_lines = 8u;
      ca_opt.context_label = !gt_inst.preset_id.empty() ? std::string(gt_inst.preset_id) : ("Body_" + pose_name);
      (void)bs::anatomy::audit_skin_containment(sk, ca_opt);
    }
    if (opaque_living_skin_strip) {
      // Strip completely enclosed internal skeleton, muscles, ligaments, adipose pads & fascia behind opaque living skin
      // AFTER posed kinematics finished (preserves exact CT joint pivots while guaranteeing ZERO poke-through at 18-95y!).
      std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& p) {
        if (p.name.rfind("Skin_", 0) == 0 || p.name.rfind("Clothing_", 0) == 0 ||
            p.name.rfind("Gear_", 0) == 0 || p.name.rfind("Eyes_", 0) == 0 ||
            p.name.rfind("Hair_", 0) == 0 || p.name.rfind("Oral_", 0) == 0 ||
            p.name.rfind("Lacrimal_", 0) == 0 || p.name.rfind("Auricle_", 0) == 0 ||
            p.name.rfind("Nasal_", 0) == 0 || p.name.rfind("Pharynx_", 0) == 0 ||
            p.name.rfind("Larynx_", 0) == 0) {
          return false;
        }
        if (mouth_open_live_strip && (p.name == "UpperDentition16" ||
                                      p.name == "LowerDentition16" || p.name == "PermanentDentition32")) {
          return false;
        }
        return true;
      });
    }
    return sk;
  };

  bs::anatomy::ProceduralSkeleton skel;
  std::vector<std::array<float, 3>> head_centers;

  auto append_skeleton_shifted = [&](const bs::anatomy::ProceduralSkeleton& src, float dx, float dy) {
    std::array<float, 3> hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    bool found_h = false;
    auto is_hidden = [&](const std::string& nm) -> bool {
      if (hide_part.empty()) return false;
      size_t pos = 0;
      while (pos <= hide_part.size()) {
        size_t comma = hide_part.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? hide_part.substr(pos) : hide_part.substr(pos, comma - pos);
        if (!tok.empty() && tok == nm) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1u;
      }
      return false;
    };
    for (auto p : src.parts) {
      if (is_hidden(p.name)) continue;
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        p.positions[i] += dx;
        p.positions[i + 1u] += dy;
        if (p.name == "Head" || p.name == "Skin_HeadFace") {
          hmn[0] = std::min(hmn[0], p.positions[i]);     hmx[0] = std::max(hmx[0], p.positions[i]);
          hmn[1] = std::min(hmn[1], p.positions[i + 1]); hmx[1] = std::max(hmx[1], p.positions[i + 1]);
          hmn[2] = std::min(hmn[2], p.positions[i + 2]); hmx[2] = std::max(hmx[2], p.positions[i + 2]);
          found_h = true;
        }
      }
      skel.parts.push_back(std::move(p));
    }
    if (found_h) {
      head_centers.push_back({0.5f * (hmn[0] + hmx[0]), 0.5f * (hmn[1] + hmx[1]), 0.5f * (hmn[2] + hmx[2])});
    }
  };

  if (quartet_mode) {
    // 4-figure side-by-side lineup: Female Full | Male Full | Female Skeleton+Organs | Male Skeleton+Organs
    auto skel_f = eval_one(false, age_years, 1.74);
    auto skel_m = eval_one(true, std::max(age_years, 25.0), 1.80);
    auto strip_muscles = [](bs::anatomy::ProceduralSkeleton s) {
      std::erase_if(s.parts, [](const bs::anatomy::ProceduralBoneMesh& p) {
        return p.name.rfind("Muscles_", 0) == 0;
      });
      return s;
    };
    auto skel_f_org = strip_muscles(skel_f);
    auto skel_m_org = strip_muscles(skel_m);
    auto bbox_x_y = [](const bs::anatomy::ProceduralSkeleton& s) {
      float mnx = 1e9f, mxx = -1e9f, mny = 1e9f;
      for (const auto& p : s.parts) {
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          mnx = std::min(mnx, p.positions[i]); mxx = std::max(mxx, p.positions[i]);
          mny = std::min(mny, p.positions[i + 1u]);
        }
      }
      return std::array<float, 3>{mnx, mxx, mny};
    };
    std::array<bs::anatomy::ProceduralSkeleton*, 4> lineup = {&skel_f, &skel_m, &skel_f_org, &skel_m_org};
    std::array<std::array<float, 3>, 4> bbs{};
    std::array<float, 4> dxs{};
    const float gap = std::max(0.08f, sbs_gap_m);
    float cur_x = 0.0f;
    for (size_t k = 0; k < 4u; ++k) {
      bbs[k] = bbox_x_y(*lineup[k]);
      dxs[k] = cur_x - bbs[k][0];
      cur_x += (bbs[k][1] - bbs[k][0]) + gap;
    }
    const float cx_all = 0.5f * ((bbs[0][0] + dxs[0]) + (bbs[3][1] + dxs[3]));
    for (size_t k = 0; k < 4u; ++k) {
      append_skeleton_shifted(*lineup[k], dxs[k] - cx_all, -bbs[k][2]);
    }
  } else if (side_by_side) {
    auto skel_f = eval_one(false, age_years, 1.74);
    auto skel_m = eval_one(true, std::max(age_years, 25.0), 1.80);
    auto bbox_x_y = [](const bs::anatomy::ProceduralSkeleton& s) {
      float mnx = 1e9f, mxx = -1e9f, mny = 1e9f;
      for (const auto& p : s.parts) {
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          mnx = std::min(mnx, p.positions[i]); mxx = std::max(mxx, p.positions[i]);
          mny = std::min(mny, p.positions[i + 1u]);
        }
      }
      return std::array<float, 3>{mnx, mxx, mny};
    };
    const auto bf = bbox_x_y(skel_f);
    const auto bm = bbox_x_y(skel_m);
    // Place Female on left (-X) and Male on right (+X) standing closely side-by-side on the exact same floor (y=0)!
    const float dx_f = -bf[1] - 0.5f * sbs_gap_m;
    const float dx_m = -bm[0] + 0.5f * sbs_gap_m;
    const float cx_pair = 0.5f * ((bf[0] + dx_f) + (bm[1] + dx_m));
    append_skeleton_shifted(skel_f, dx_f - cx_pair, -bf[2]);
    append_skeleton_shifted(skel_m, dx_m - cx_pair, -bm[2]);
  } else {
    auto s_one = eval_one(is_male, age_years, is_male ? 1.78 : 1.74);
    append_skeleton_shifted(s_one, 0.0f, 0.0f);
  }

  // Flatten vertex & index arrays, partitioning translucent optical shells (196/198/199/200) into Pass 2T!
  std::vector<float> vpos, vnrm, vmat, vao, vfib, vuv;
  std::vector<uint32_t> idxs;
  std::vector<uint32_t> idxs_trans_occ, idxs_trans_tear, idxs_trans_cornea, idxs_trans_lens;
  std::array<float, 3> bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  const std::array<float, 3> head_ctr  = !head_centers.empty() ? head_centers[0] : std::array<float, 3>{0, 0, 0};
  const std::array<float, 3> head_ctr2 = (head_centers.size() >= 2u) ? head_centers[1] : head_ctr;
  const int num_heads = static_cast<int>(std::min<size_t>(head_centers.size(), 2u));

  for (const auto& p : skel.parts) {
    const uint32_t nv = static_cast<uint32_t>(p.positions.size() / 3u);
    if (nv == 0u || p.indices.empty()) continue;
    const uint32_t vbase = static_cast<uint32_t>(vpos.size() / 3u);
    const bool has_ao = (p.vertex_ao.size() == nv);
    const bool has_vm = (p.vertex_material.size() == nv);
    const bool has_fib = (p.vertex_fiber_oct.size() == nv * 2u);
    const bool has_uv = (p.vertex_uv.size() == nv * 2u);
    const uint8_t def_m = static_cast<uint8_t>(p.material);
    for (uint32_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      bmin[0] = std::min(bmin[0], x); bmax[0] = std::max(bmax[0], x);
      bmin[1] = std::min(bmin[1], y); bmax[1] = std::max(bmax[1], y);
      bmin[2] = std::min(bmin[2], z); bmax[2] = std::max(bmax[2], z);
      vpos.push_back(x); vpos.push_back(y); vpos.push_back(z);
      vnrm.push_back(p.normals[i * 3u]); vnrm.push_back(p.normals[i * 3u + 1u]); vnrm.push_back(p.normals[i * 3u + 2u]);
      vmat.push_back(static_cast<float>(has_vm ? p.vertex_material[i] : def_m));
      vao.push_back(has_ao ? static_cast<float>(p.vertex_ao[i]) / 255.0f : 0.88f);
      vfib.push_back(has_fib ? (static_cast<float>(p.vertex_fiber_oct[i * 2u + 0u]) / 127.0f) : 0.0f);
      vfib.push_back(has_fib ? (static_cast<float>(p.vertex_fiber_oct[i * 2u + 1u]) / 127.0f) : 1.0f);
      vuv.push_back(has_uv ? p.vertex_uv[i * 2u + 0u] : 0.0f);
      vuv.push_back(has_uv ? p.vertex_uv[i * 2u + 1u] : 0.0f);
    }
    for (size_t ti = 0; ti + 2u < p.indices.size(); ti += 3u) {
      const uint32_t ia = p.indices[ti], ib = p.indices[ti + 1u], ic = p.indices[ti + 2u];
      const uint8_t tm = has_vm ? p.vertex_material[ia] : def_m;
      if (!xray_mode && (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearOpticalLens))) {
        auto& dst = (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell)) ? idxs_trans_occ
                  : (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
                     tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
                     tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) ? idxs_trans_tear
                  : (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome)) ? idxs_trans_cornea
                  : idxs_trans_lens;
        dst.push_back(vbase + ia); dst.push_back(vbase + ib); dst.push_back(vbase + ic);
      } else {
        idxs.push_back(vbase + ia); idxs.push_back(vbase + ib); idxs.push_back(vbase + ic);
      }
    }
  }
  std::vector<uint32_t> idxs_trans;
  idxs_trans.reserve(idxs_trans_occ.size() + idxs_trans_tear.size() + idxs_trans_cornea.size() + idxs_trans_lens.size());
  // Strict inner-to-outer optical sorting: 1) Eyelid occlusion shadow, 2) Tear meniscus, 3) Outer cornea, 4) Eyeglass lens
  idxs_trans.insert(idxs_trans.end(), idxs_trans_occ.begin(), idxs_trans_occ.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_tear.begin(), idxs_trans_tear.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_cornea.begin(), idxs_trans_cornea.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_lens.begin(), idxs_trans_lens.end());
  if (idxs.empty() && idxs_trans.empty()) {
    std::fprintf(stderr, "[bs_studio_render] No geometry to render for %s\n", target_name.c_str());
    return 1;
  }

  // 2. Initialize headless EGL 1.5 + OpenGL ES 3.2 context (surfaceless Mesa/GPU first, pbuffer fallback!)
  EGLDisplay dpy = EGL_NO_DISPLAY;
  using GetPlatformDisplayFn = EGLDisplay (*)(EGLenum, void*, const EGLAttrib*);
  auto get_plat_dpy = reinterpret_cast<GetPlatformDisplayFn>(eglGetProcAddress("eglGetPlatformDisplay"));
  constexpr EGLenum kPlatformSurfacelessMesa = 0x31DDu;
  constexpr EGLenum kPlatformDeviceExt = 0x313Fu;
  (void)kPlatformDeviceExt;
  if (get_plat_dpy) {
    dpy = get_plat_dpy(kPlatformSurfacelessMesa, EGL_DEFAULT_DISPLAY, nullptr);
  }
  if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) {
    dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) {
      std::fprintf(stderr, "[bs_studio_render] Failed to initialize EGL display.\n");
      return 1;
    }
  }
  eglBindAPI(EGL_OPENGL_ES_API);
  EGLConfig cfg = nullptr;
  EGLint ncfg = 0;
  const EGLint cfg_surfaceless[] = {
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
      EGL_NONE,
  };
  const EGLint cfg_pbuf[] = {
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
      EGL_NONE,
  };
  bool use_pbuffer = false;
  if (!eglChooseConfig(dpy, cfg_surfaceless, &cfg, 1, &ncfg) || ncfg < 1) {
    if (!eglChooseConfig(dpy, cfg_pbuf, &cfg, 1, &ncfg) || ncfg < 1) {
      std::fprintf(stderr, "[bs_studio_render] No compatible EGL GLES3 config.\n");
      return 1;
    }
    use_pbuffer = true;
  }
  const EGLint ctx_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
  EGLSurface surf = EGL_NO_SURFACE;
  bool ctx_current = false;
  if (ctx != EGL_NO_CONTEXT && !use_pbuffer) {
    ctx_current = (eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) == EGL_TRUE);
  }
  if (!ctx_current) {
    const EGLint pb_attr[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    surf = eglCreatePbufferSurface(dpy, cfg, pb_attr);
    if (ctx == EGL_NO_CONTEXT || surf == EGL_NO_SURFACE || !eglMakeCurrent(dpy, surf, surf, ctx)) {
      std::fprintf(stderr, "[bs_studio_render] Failed to make EGL GLES3 context current.\n");
      return 1;
    }
  }

  // 3. Compile shared C++26 studio shaders
  const auto sh = bs::render::studio_gles3_shaders();
  const GLuint p_shadow = compile_prog(sh.shadow_vs, sh.shadow_fs, "shadow");
  const GLuint p_bone   = compile_prog(sh.bone_vs, sh.bone_fs, "bone");
  const GLuint p_bg     = compile_prog(sh.quad_vs, sh.bg_fs, "bg");
  const GLuint p_floor  = compile_prog(sh.floor_vs, sh.floor_fs, "floor");
  const GLuint p_ssao   = compile_prog(sh.quad_vs, sh.ssao_fs, "ssao");
  const GLuint p_aob    = compile_prog(sh.quad_vs, sh.ssao_blur_fs, "ssao_blur");
  const GLuint p_bext   = compile_prog(sh.quad_vs, sh.bloom_extract_fs, "bloom_ext");
  const GLuint p_bblur  = compile_prog(sh.quad_vs, sh.bloom_blur_fs, "bloom_blur");
  const GLuint p_post   = compile_prog(sh.quad_vs, sh.post_fs, "post");
  const GLuint p_sssss  = (!xray_mode && sh.sssss_fs != nullptr)
                              ? compile_prog(sh.quad_vs, sh.sssss_fs, "sssss") : 0u;
  const GLuint p_trans  = (!xray_mode && sh.trans_fs != nullptr)
                              ? compile_prog(sh.bone_vs, sh.trans_fs, "trans") : 0u;
  const GLuint p_xacc   = xray_mode ? compile_prog(sh.xray_acc_vs, sh.xray_acc_fs, "xray_acc") : 0u;
  const GLuint p_xpost  = xray_mode ? compile_prog(sh.quad_vs, sh.xray_post_fs, "xray_post") : 0u;

  // Upload mesh VAO + floor quad + empty fullscreen VAO
  GLuint mesh_vao = 0, quad_vao = 0, floor_vao = 0;
  glGenVertexArrays(1, &mesh_vao);
  glGenVertexArrays(1, &quad_vao);
  glGenVertexArrays(1, &floor_vao);

  glBindVertexArray(mesh_vao);
  auto up_buf = [](GLuint loc, const std::vector<float>& arr, GLint comps) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(arr.size() * sizeof(float)), arr.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(loc);
    glVertexAttribPointer(loc, comps, GL_FLOAT, GL_FALSE, 0, nullptr);
  };
  up_buf(0, vpos, 3); up_buf(1, vnrm, 3); up_buf(2, vmat, 1); up_buf(3, vao, 1); up_buf(4, vfib, 2); up_buf(5, vuv, 2);
  GLuint ibo = 0, ibo_trans = 0;
  glGenBuffers(1, &ibo);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idxs.size() * sizeof(uint32_t)), idxs.data(), GL_STATIC_DRAW);
  glBindVertexArray(0);
  if (!idxs_trans.empty()) {
    glGenBuffers(1, &ibo_trans);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_trans);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idxs_trans.size() * sizeof(uint32_t)), idxs_trans.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  }

  glBindVertexArray(floor_vao);
  const float fverts[12] = {-5.5f,-5.5f, 5.5f,-5.5f, -5.5f,5.5f, 5.5f,-5.5f, 5.5f,5.5f, -5.5f,5.5f};
  GLuint fbo_v = 0;
  glGenBuffers(1, &fbo_v);
  glBindBuffer(GL_ARRAY_BUFFER, fbo_v);
  glBufferData(GL_ARRAY_BUFFER, sizeof(fverts), fverts, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
  glBindVertexArray(0);

  // Synthesize & upload Stage 4.5 (v114) 11-layer mipmapped procedural facial skin & optical eye GPU textures!
  GLuint tex_face_chromo = 0u, tex_face_micro = 0u, tex_eye = 0u;
  int has_gpu_skin_maps = 0;
  if (has_skin_map_params && !xray_mode) {
    const auto pack = bs::render::synthesize_procedural_skin_maps(active_skin_map_params);
    auto upload_mip_rgba = [](int res, const std::vector<uint8_t>& data) -> GLuint {
      GLuint t = 0u;
      glGenTextures(1, &t);
      glBindTexture(GL_TEXTURE_2D, t);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, res, res, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
      glGenerateMipmap(GL_TEXTURE_2D);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      glBindTexture(GL_TEXTURE_2D, 0);
      return t;
    };
    tex_face_chromo = upload_mip_rgba(pack.face_res, pack.face_chromo_rgba);
    tex_face_micro  = upload_mip_rgba(pack.face_res, pack.face_micro_rgba);
    tex_eye         = upload_mip_rgba(pack.eye_res, pack.eye_iris_sclera_rgba);
    has_gpu_skin_maps = 1;
    std::printf("[bs_studio_render] Synthesized 11-layer procedural skin (%dx%d) & optical eye (%dx%d) mipmapped maps\n",
                pack.face_res, pack.face_res, pack.eye_res, pack.eye_res);
  }

  // Build 4-pass render targets (Shadow 4096px for 2K/4K/8K, MRT HDR Scene, Half-Res SSAO, Quarter-Res Bloom, Output)
  // Prefer GL_DEPTH_COMPONENT32F (GL_FLOAT) over GL_DEPTH_COMPONENT24 to guarantee zero depth-unpack contour banding on Mesa llvmpipe!
  const int sh_size = (width >= 1400 || height >= 1400) ? 4096 : 2048;
  GLuint sh_fbo = 0;
  GLuint sh_depth = make_tex(sh_size, sh_size, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST);
  glGenFramebuffers(1, &sh_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, sh_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sh_depth, 0);
  const GLenum none_buf = GL_NONE;
  glDrawBuffers(1, &none_buf);
  bool sh_32f_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  if (!sh_32f_ok) {
    glDeleteTextures(1, &sh_depth);
    sh_depth = make_tex(sh_size, sh_size, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sh_depth, 0);
  }

  const GLint hdr_int = GL_RGBA16F;
  const GLenum hdr_typ = GL_HALF_FLOAT;
  GLuint sc_fbo = 0;
  GLuint sc_col  = make_tex(width, height, hdr_int, GL_RGBA, hdr_typ, GL_LINEAR);
  GLuint sc_nrm  = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST);
  GLuint sc_spec = make_tex(width, height, hdr_int, GL_RGBA, hdr_typ, GL_LINEAR);
  GLuint sc_dep  = make_tex(width, height, sh_32f_ok ? GL_DEPTH_COMPONENT32F : GL_DEPTH_COMPONENT24,
                            GL_DEPTH_COMPONENT, sh_32f_ok ? GL_FLOAT : GL_UNSIGNED_INT, GL_NEAREST);
  glGenFramebuffers(1, &sc_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, sc_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sc_col, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, sc_nrm, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sc_spec, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sc_dep, 0);
  const GLenum mrt_bufs[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2};
  glDrawBuffers(3, mrt_bufs);
  const bool hdr_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  const float hdr_enc = hdr_ok ? 1.0f : 0.25f;
  const float hdr_dec = hdr_ok ? 1.0f : 4.0f;
  if (!hdr_ok) {
    glDeleteTextures(1, &sc_col);
    glDeleteTextures(1, &sc_spec);
    sc_col  = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
    sc_spec = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sc_col, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sc_spec, 0);
  }
  const bool use_sssss = (!xray_mode && p_sssss != 0u &&
                          glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  GLuint sss_fbo_a = 0, sss_fbo_b = 0;
  GLuint sss_tex_a = 0, sss_tex_b = 0;
  if (use_sssss) {
    sss_tex_a = make_tex(width, height, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
    sss_tex_b = make_tex(width, height, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
    glGenFramebuffers(1, &sss_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_a);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sss_tex_a, 0);
    glGenFramebuffers(1, &sss_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_b);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sss_tex_b, 0);
  }
  const char* gl_ren = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  std::printf("[bs_studio_render] GL='%s' depth32f=%d hdr16f=%d sssss=%d\n",
              gl_ren ? gl_ren : "?", sh_32f_ok ? 1 : 0, hdr_ok ? 1 : 0, use_sssss ? 1 : 0);

  const int ao_w = std::max(1, width / 2), ao_h = std::max(1, height / 2);
  GLuint ao_fbo_a = 0, ao_fbo_b = 0;
  GLuint ao_tex_a = make_tex(ao_w, ao_h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
  GLuint ao_tex_b = make_tex(ao_w, ao_h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
  GLuint gi_tex_a = make_tex(ao_w, ao_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  GLuint gi_tex_b = make_tex(ao_w, ao_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  const GLenum ao_mrt[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
  glGenFramebuffers(1, &ao_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ao_tex_a, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, gi_tex_a, 0);
  glDrawBuffers(2, ao_mrt);
  bool gi_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  glGenFramebuffers(1, &ao_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_b);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ao_tex_b, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, gi_tex_b, 0);
  glDrawBuffers(2, ao_mrt);
  gi_ok = gi_ok && (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  if (!gi_ok) {
    const GLenum ao_one = GL_COLOR_ATTACHMENT0;
    glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
    glDrawBuffers(1, &ao_one);
    glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_b);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
    glDrawBuffers(1, &ao_one);
  }

  const int bm_w = std::max(1, width / 4), bm_h = std::max(1, height / 4);
  GLuint bm_fbo_a = 0, bm_fbo_b = 0;
  GLuint bm_tex_a = make_tex(bm_w, bm_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  GLuint bm_tex_b = make_tex(bm_w, bm_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  glGenFramebuffers(1, &bm_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_a);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bm_tex_a, 0);
  glGenFramebuffers(1, &bm_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_b);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bm_tex_b, 0);

  GLuint out_fbo = 0, out_tex = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST);
  glGenFramebuffers(1, &out_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out_tex, 0);

  // Camera & normalized model transform
  const float sx = bmax[0] - bmin[0], sy = bmax[1] - bmin[1], sz = bmax[2] - bmin[2];
  const float max_dim = std::max({sx, sy, sz, 1e-4f});
  const float scale_s = 1.62f / max_dim;
  const std::array<float, 3> ctr{0.5f * (bmin[0] + bmax[0]), 0.5f * (bmin[1] + bmax[1]), 0.5f * (bmin[2] + bmax[2])};
  const Mat4 model = mat4_scale_trans(scale_s, -ctr[0] * scale_s, -ctr[1] * scale_s, -ctr[2] * scale_s);

  const float yaw = yaw_deg * kDeg2Rad, pitch = pitch_deg * kDeg2Rad;
  const std::array<float, 3> target_pt{cam_x_off, cam_y_off, cam_z_off};
  const std::array<float, 3> cam_pos{
      cam_x_off + std::cos(pitch) * std::sin(yaw) * dist,
      cam_y_off + std::sin(pitch) * dist,
      cam_z_off + std::cos(pitch) * std::cos(yaw) * dist,
  };
  const float aspect = static_cast<float>(width) / static_cast<float>(height);
  const Mat4 view = mat4_look_at(cam_pos, target_pt, {0, 1, 0});
  const Mat4 proj = ortho_mode
      ? mat4_ortho(dist * std::tan(fov_deg * 0.5f * kDeg2Rad), aspect, 0.05f, 20.0f)
      : mat4_persp(fov_deg * kDeg2Rad, aspect, 0.05f, 20.0f);
  const Mat4 mvp = mat4_mul(proj, view);
  const Mat4 inv_proj = mat4_invert(proj);

  const auto key_dir = bs::render::studio_key_light_dir(static_cast<bs::render::StudioLightPreset>(preset_idx), light_yaw_deg);
  // Stage 4.32 (v133) Camera-Fitted Portrait & Macro Shadow Frustum (up to 6.5x sharper shadow texels on portraits!)
  const float vis_half_h = dist * std::tan(fov_deg * 0.5f * kDeg2Rad);
  const float vis_half_max = vis_half_h * std::max(1.0f, aspect);
  const float sh_half = std::clamp(vis_half_max * 1.48f + 0.08f, 0.17f, 1.16f);
  const float focus_blend = std::clamp((1.12f - sh_half) / 0.30f, 0.0f, 1.0f);
  const std::array<float, 3> sh_ctr{
      target_pt[0] * focus_blend,
      target_pt[1] * focus_blend,
      target_pt[2] * focus_blend,
  };
  const Mat4 light_vp = mat4_mul(
      mat4_ortho(sh_half, 1.0f, 0.5f, 6.8f),
      mat4_look_at({sh_ctr[0] + key_dir[0] * 3.4f, sh_ctr[1] + key_dir[1] * 3.4f, sh_ctr[2] + key_dir[2] * 3.4f},
                   sh_ctr, {0, 1, 0}));
  const float age_morph = static_cast<float>((age_years - 28.0) / (82.0 - 28.0));
  const float floor_y = (bmin[1] - ctr[1]) * scale_s - 0.002f;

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
  glDrawBuffers(3, mrt_bufs);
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
  glUniform4fv(glGetUniformLocation(p_bone, "uDiseaseSkin"), 1, active_disease_skin_uniforms.data());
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
  if (gi_ok) glDrawBuffers(2, ao_mrt);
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
  if (gi_ok) glDrawBuffers(2, ao_mrt);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, ao_tex_a); glUniform1i(glGetUniformLocation(p_aob, "uAoTex"), 0);
  glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, gi_tex_a); glUniform1i(glGetUniformLocation(p_aob, "uGiTex"), 1);
  glUniform2f(glGetUniformLocation(p_aob, "uDir"), 1.0f / static_cast<float>(ao_w), 0.0f);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
  if (gi_ok) glDrawBuffers(2, ao_mrt);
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

  glFinish();
  std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
  glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

  const auto png = fs::encodePng(rgba.data(), width, height, true, 6);
  if (png.empty()) {
    std::fprintf(stderr, "[bs_studio_render] Failed to encode PNG.\n");
    return 1;
  }
  std::ofstream ofs(out_png, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  ofs.close();

  std::printf("[bs_studio_render] Rendered %s (%zu tris, %dx%d, HDR=%d, mode=%s) -> %s (%.1f KiB)\n",
              target_name.c_str(), idxs.size() / 3u, width, height, hdr_ok ? 1 : 0,
              xray_mode ? "xray" : "pbr",
              out_png.c_str(), static_cast<double>(png.size()) / 1024.0);

  eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  eglDestroyContext(dpy, ctx);
  if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
  eglTerminate(dpy);
  return 0;
}
