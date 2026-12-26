// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.13 (v121) SOTA External Ear (Auricle / Pinna) Micro-Anatomy & Genetic Biodiversity
 * (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Grounded in peer-reviewed human ear genetics, anthropometry & clinical anatomy:
 *   - Adhikari et al. (2015, Nature Communications 6:7500) — GWAS of human outer ear morphology
 *     (`EDAR`, `TBX15`, `PRSS53`, `CART1/ALX1`, `LGR6`, `MRPS22` -> earlobe attachment/size,
 *     helix rolling, antihelix folding, tragus/antitragus & auriculocephalic protrusion).
 *   - Alexander et al. (2011, JPRAS) & Brucker et al. (2003, PRS) — normative adult pinna length
 *     (58-66 mm), width (31-36 mm), auriculocephalic flare (18-32 deg) & age lobule elongation (+0.22 mm/yr).
 *   - Frank (1973, NEJM) & Christoffersen et al. (2014, Circulation) — diagonal earlobe crease
 *     (Frank's sign `DELC`) coupled to adult age & `CoronaryArteryDisease`.
 *   - Yoshiura et al. (2006, Nature Genetics) — `ABCC11 rs17822931` wet amber vs dry flaky cerumen.
 *   - Gray's Anatomy (42nd Ed.) — `Cartilago auriculae` (helix, antihelix crura, scapha, concha,
 *     tragus, antitragus, incisura intertragica), bilateral asymmetry & senior male `tragi` hairs.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/face_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::anatomy {

/// Named external ear biodiversity & clinical presentation presets.
enum class AuricleBiodiversityPreset : uint8_t {
  AutoFromCharacter = 0u,
  CanonicalBalanced = 1u,  // Normative adult pinna (~62 mm, 22 deg flare, semi-free lobule)
  FreePendulousLobe = 2u,  // Distinct free-hanging pendulous earlobe w/ crisp otobasion notch
  AttachedLobule = 3u,     // EDAR/LGR6 smoothly cheek-attached earlobe + softer helix roll
  DarwinTubercle = 4u,     // Prominent posterosuperior cartilaginous `Tuberculum auriculae`
  ProminentFlare = 5u,     // Prominentia auriculae (~40 deg flare, shallow antihelix fold)
  PointedHelix = 6u,       // Tapered pointed superior helical apex (Stahl / elfin variation)
  CauliflowerEar = 7u,     // Chronic perichondrial hematoma fibrocartilage thickening (combat sports)
  FranksSignSenior = 8u,   // Mature 65-90y elongated lobule + deep diagonal Frank's crease + tragi hair
};

/// 16 orthogonal morphological, genetic & clinical external ear biodiversity axes.
struct AuricleBiodiversityParams {
  float ear_length_scale = 0.0f;          // [-1..+1] vertical height scale (~53..71 mm before age elongation)
  float ear_width_scale = 0.0f;           // [-1..+1] anteroposterior width (~28..39 mm)
  float protrusion_angle_deg = 22.0f;     // [12..46] deg auriculocephalic flare angle around preauricular hinge
  float earlobe_attachment_01 = 0.30f;    // [0..1] 0 = free pendulous drop, 1 = fully attached cheek-fused lobule
  float earlobe_size = 0.0f;              // [-1..+1] delicate narrow vs full pendulous lobule
  float helix_roll_01 = 0.62f;            // [0..1] 0 = flat/unfurled rim, 1 = thick tightly scrolled helical border
  float upper_helix_shape = 0.0f;         // [-1..+1] -1 = drooping/lop fold, 0 = round arch, +1 = pointed apex
  float darwin_tubercle_l_01 = 0.0f;      // [0..1] Left posterosuperior `Tuberculum auriculae` cartilaginous knob
  float darwin_tubercle_r_01 = 0.0f;      // [0..1] Right (often asymmetric/unilateral in adults!)
  float antihelix_prominence = 0.15f;     // [-1..+1] effaced/flat vs crisp Y-forked antihelical crura ridge
  float tragus_size = 0.0f;               // [-1..+1] compact vs prominent anterior tragus flap
  float antitragus_prominence = 0.0f;     // [-1..+1] subtle vs bold antitragus + deepened intertragic notch
  float concha_depth = 0.15f;             // [-1..+1] shallow vs deeply cupped `Cavum conchae` & meatus funnel
  float cauliflower_fibrosis_01 = 0.0f;   // [0..1] perichondrial hematoma fibrocartilage thickening & nodularity
  float franks_sign_crease_01 = 0.0f;     // [0..1] 45-deg diagonal earlobe crease (age + CAD coupled!)
  float cerumen_wet_01 = 0.88f;           // [0..1] ABCC11 rs17822931: 1 = wet honey-amber, 0 = dry pale-flaky
  float tragi_hair_density_01 = 0.0f;     // [0..1] coarse androgen/age-driven tragus & lower-helix terminal hairs
  float asymmetry_height_mm = 0.0f;       // [-3.5..+3.5] mm natural bilateral Left-vs-Right vertical offset
  float asymmetry_flare_deg = 0.0f;       // [-5.0..+5.0] deg natural bilateral Left-vs-Right protrusion offset
};

/// Measured physical morphometry of the sculpted bilateral external ears for quantitative auditing.
struct AuricleMorphometryReport {
  float left_length_mm = 0.0f;
  float right_length_mm = 0.0f;
  float left_width_mm = 0.0f;
  float right_width_mm = 0.0f;
  float left_protrusion_mm = 0.0f;
  float right_protrusion_mm = 0.0f;
  float bilateral_asymmetry_mm = 0.0f;
  size_t ear_vertices_sculpted = 0u;
  size_t tragi_strands_emitted = 0u;
  size_t cartilage_triangles_added = 0u;
  bool has_cartilage_layer = false;
  bool has_tragi_or_meatus = false;
  size_t non_finite_verts = 0u;
  bool valid = false;
};

struct AuricleBuildOptions {
  AuricleBiodiversityPreset preset = AuricleBiodiversityPreset::AutoFromCharacter;
  bool override_params = false;
  AuricleBiodiversityParams params_override{};
  bool include_elastic_cartilage = false;  // Adds `Auricle_ElasticCartilage` (`Cartilago auriculae`, dissection view)
  bool include_tragi_and_meatus = true;    // Adds `Auricle_TragiAndCanal` (meatus depth cuff, cerumen & senior tragi)
  const physiology::SystemicDiseaseStack* disease_stack = nullptr;
};

/// Parses a CLI/UI ear biodiversity preset slug:
/// `"auto"`, `"canonical"`, `"free_lobule"`, `"attached_lobule"`, `"darwin_tubercle"`,
/// `"prominent_flare"`, `"pointed_helix"`, `"cauliflower"`, `"franks_senior"`.
[[nodiscard]] bool parse_auricle_biodiversity_preset(
    std::string_view slug, AuricleBiodiversityPreset& out_preset) noexcept;

/// Derives genetically grounded adult auricular biodiversity parameters from `HumanGenotype`,
/// `BodyGenome`, optional `SystemicDiseaseStack` (CAD -> Frank's sign), and character preset!
[[nodiscard]] AuricleBiodiversityParams evaluate_auricle_biodiversity(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    AuricleBiodiversityPreset preset = AuricleBiodiversityPreset::AutoFromCharacter,
    const physiology::SystemicDiseaseStack* disease_stack = nullptr) noexcept;

/// Sculpts all 16 anatomical & genetic ear biodiversity axes directly onto the live `Skin_HeadFace`
/// auricular vertices (`morph=1, rig=1` preserved with 0 topology change!) and recomputes ear normals & cavity AO.
[[nodiscard]] AuricleMorphometryReport sculpt_auricle_biodiversity_on_face(
    ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    const BodyGenome& genome,
    const AuricleBiodiversityParams& params);

/// Attaches optional Stage 4.13 `Auricle_ElasticCartilage` (`Cartilago auriculae`) and/or
/// `Auricle_TragiAndCanal` (senior tragi hairs + auditory meatus cuff / ABCC11 cerumen) onto `skel`!
[[nodiscard]] AuricleMorphometryReport attach_auricle_details_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const AuricleBiodiversityParams& params,
    const AuricleBuildOptions& opt = {});

}  // namespace bs::anatomy
