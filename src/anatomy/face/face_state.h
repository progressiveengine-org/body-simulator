// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `FaceHeadState` carries every intermediate value of the Stage 2 craniofacial
 * pipeline so the identity morph, soft-tissue, mesh-assembly and prop modules can
 * live in separate translation units while preserving the original numerics.
 *
 * Member names deliberately mirror the original local variable names of
 * `attach_face_head_to_skeleton`, so every moved block stays verbatim.
 */
#pragma once

#include "anatomy/face/face_common.h"

namespace bs::anatomy::face_detail {

/// One welded collar vertex paired with its nearest live torso surface normal & rig skinning weights.
struct CollarNormalMatch {
  V3 pos;
  V3 nrm;
  uint8_t jid_a = 3u;
  uint8_t jid_b = 4u;
  float w_a = 1.0f;
};

struct FaceHeadState {
  ProceduralSkeleton& skel;
  const BodyGenome& genome;
  const HumanGenotype& genotype;
  const FaceHeadBuildOptions& opt;
  FaceHeadBuildResult res{};

  // Resolved identity, FACS state and live BFAC0001 atlas.
  FacialIdentityParams id{};
  FacialExpressionFacs facs{};
  const FaceAtlas* atlas = nullptr;

  // Anthropometric scaling and clinical craniofacial phenotype strengths.
  bool is_male = false;
  float age_f = 0.0f;
  float h_scale = 1.0f;
  float graves_s = 0.0f;
  float cush_m_s = 0.0f;
  float eye_dz = 0.0f;

  // Live anatomical landmarks, cranium center and temporomandibular pivot.
  V3 eye_l{};
  V3 eye_r{};
  V3 nose_tip{};
  V3 mouth_ctr{};
  V3 chin_pt{};
  V3 head_c{};
  V3 tmj_pivot{};
  float eye_y = 0.0f;
  float eye_x = 0.0f;
  float jaw_rot_rad = 0.0f;

  // Per-character craniofacial micro-asymmetry amplitudes.
  float asym_brow_y = 0.0f;
  float asym_mouth_y = 0.0f;
  float asym_nose_x = 0.0f;
  float asym_jaw_x = 0.0f;

  // Live morph-invariant BFAC0001 vertex positions plus neck-collar bookkeeping.
  size_t nv = 0u;
  std::vector<V3> pts;
  std::vector<uint8_t> is_collar_v;
  std::vector<V3> collar_rest_pts;
  float neck_y_min = 0.0f;
  float collar_fade_max = 0.0f;
  float collar_fade_max2 = 0.0f;
  std::vector<CollarNormalMatch> collar_nrm_matches;

  FaceHeadState(ProceduralSkeleton& s,
                const BodyGenome& g,
                const HumanGenotype& gt,
                const FaceHeadBuildOptions& o) noexcept
      : skel(s), genome(g), genotype(gt), opt(o) {}

  /// Resolves identity/FACS, GPU uniforms, live landmarks, vertex cloud and the
  /// neck-collar boundary. Returns false when the `BFAC0001` atlas is unavailable.
  [[nodiscard]] bool prepare();

  /// Applies the 20 identity axes, 14 FACS action units and the geriatric soft-tissue
  /// sculpt passes to every non-collar BFAC0001 vertex.
  void apply_identity_and_facs_morph();

  /// Welds the open neck collar flush onto the live `Skin_IntegumentTorso` surface.
  void weld_neck_collar();

  /// Pushes facial skin radially outward over the raw CT `Head` & `Jaw` bones.
  void enforce_bone_clearance();

  /// Builds and attaches `Skin_HeadFace`, auricle details and nasal cavity layers.
  void build_head_skin_layer();

  /// Builds and attaches the clean-room Gullstrand `Eyes_GullstrandGlobes` layer.
  void build_gullstrand_eyes_layer();

  /// Builds and attaches the optional internal `Oral_CavityGingivaTongue` layer.
  void build_oral_cavity_layer();
};

/// Sub-millimeter 1:1 Hannah Moeller (#07) craniofacial sculpt (morph=1, rig=1).
void apply_hannah_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_ear) noexcept;

/// Sub-millimeter 1:1 Kira Neumann (#29) craniofacial & Duchenne smile sculpt (morph=1, rig=1).
void apply_kira_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_lo,
    float w_lips,
    float w_ear,
    bool is_upper_lip) noexcept;

/// Sub-millimeter 1:1 Lukas Weber (#01) craniofacial sculpt (morph=1, rig=1).
void apply_lukas_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_corner,
    float w_ear,
    float au25_lips_part,
    float au26_jaw_drop) noexcept;

/// Sub-millimeter 1:1 Sabine Steinbach Sommer (#22) craniofacial & ear sculpt (morph=1, rig=1).
void apply_sabina_1to1_vertex_sculpt(
    const FaceHeadState& st,
    V3& p,
    float sx,
    float ax,
    float ant_mask,
    float w_head_zone,
    float w_lid_up,
    float w_lid_lo,
    float w_lips,
    float w_ear) noexcept;

}  // namespace bs::anatomy::face_detail
