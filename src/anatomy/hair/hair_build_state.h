// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `HairBuildState` carries every intermediate value of the Stage 3/4 physical hair
 * synthesis pipeline so the scalp, facial and body strand layers can live in separate
 * translation units while keeping the original computation order and numerics.
 *
 * Member names deliberately mirror the original local variable names of
 * `attach_hair_to_skeleton`, so every moved block stays verbatim.
 */
#pragma once

#include "anatomy/hair/hair_common.h"

namespace bs::anatomy::hair_detail {

struct HairBuildState {
  ProceduralSkeleton& skel;
  const BodyGenome& genome;
  const HumanGenotype& genotype;
  const HairBuildOptions& opt;
  HairBuildResult res{};

  // Phenotype, live `Skin_HeadFace` atlas and resolved hairstyle state.
  GenotypePhenotype gp{};
  const FaceAtlas* atlas = nullptr;
  const ProceduralBoneMesh* face = nullptr;
  size_t nv = 0u;
  HairStylePreset style = HairStylePreset::AutoFromCharacter;

  // Anthropometric, pigment and senescence scaling factors.
  float h_scale = 1.0f;
  bool is_male = false;
  float age_f = 0.0f;
  float ger_thin = 0.0f;
  float gray_frac = 0.0f;
  float shaft_scale = 1.0f;
  float dens_sc = 1.0f;
  float groom = 0.0f;

  // Live face positions/normals, cranium center, live scaled facial landmarks & bilateral auricle collider bounds.
  std::vector<V3> f_pos;
  std::vector<V3> f_nrm;
  V3 head_c{};
  V3 live_eye_l{};
  V3 live_eye_r{};
  V3 live_mouth_ctr{};
  V3 live_nose_tip{};
  float live_head_scale = 1.0f;
  float ear_min_y = 0.0f;
  float ear_max_y = 0.0f;
  float ear_z_post = 0.0f;
  float ear_z_ant = 0.0f;
  float ear_x_root = 0.0f;

  // Cranial collider plus the Stage 4.12 Cosserat/XPBD multi-body collision rig.
  HeadSurfaceCollider collider{};
  float hair_wet = 0.0f;
  physics::HairCollisionRig phys_rig{};
  bool run_xpbd_physics = false;

  HairBuildState(ProceduralSkeleton& s,
                 const BodyGenome& g,
                 const HumanGenotype& gt,
                 const HairBuildOptions& o) noexcept
      : skel(s), genome(g), genotype(gt), opt(o) {}

  /// Resolves the hairstyle, live face atlas, scaling factors and collision rigs.
  /// Returns false when the live `Skin_HeadFace` layer or `BFAC0001` atlas is unavailable.
  [[nodiscard]] bool prepare();

  /// Smooth bilateral auricle ear-tuck deflection zone so scalp strands sweep cleanly
  /// over/around the pinna without teleporting a ribbon through the concha or meatus.
  [[nodiscard]] V3 deflect_around_auricles(V3 q) const;

  /// Pigmented (`HairStrand`) vs silver-white (`HairStrandGray`) strand material picker.
  [[nodiscard]] uint8_t pick_strand_mat(uint32_t seed, const V3& root_p, bool is_beard);

  /// Cosserat/XPBD integration of one groomed spine with live collision response.
  void apply_xpbd_to_spine(std::vector<V3>& sp, uint32_t seed, float stiff_m);

  /// Stage 3 `Hair_Scalp`: follicular under-base shell plus layered 3D curved clumps.
  void build_scalp_layer();

  /// Gathered-style geometry (ponytail, chignon bun, top-knot, side braid).
  void build_scalp_gather_style(ProceduralBoneMesh& scalp_mesh,
                                const ScalpStyleConfig& cfg,
                                const V3& tie_pt);

  /// Soft face-framing temple wisps for pulled-back gathered styles.
  void build_scalp_temple_wisps(ProceduralBoneMesh& scalp_mesh, const ScalpStyleConfig& cfg);

  /// Stage 3 `Hair_Eyebrows`: bilateral directional superciliary arches.
  void build_eyebrows_layer();

  /// Stage 3 `Hair_Eyelashes`: curved upper and lower palpebral margin lashes.
  void build_eyelashes_layer();

  /// Stage 3 `Hair_FacialBeard`: androgenic stubble, mustache and trimmed beard.
  void build_beard_layer();

  /// Stage 4.12 `Hair_FacialVellus`: translucent facial peach-fuzz rim halo.
  void build_vellus_layer();

  /// Stage 4.25 `Hair_PubicAxillary`: pubic and axillary hair with age involution.
  void build_pubic_axillary_layer();
};

}  // namespace bs::anatomy::hair_detail
