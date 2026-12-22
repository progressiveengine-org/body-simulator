// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Complete Adult Human Musculoskeletal Enthesis & Bony Landmark Atlas (TA2).
 *
 * Defines 650+ canonical adult osteological attachment sites (muscle origins,
 * muscle insertions, ligament footprints, aponeurotic crests, joint capsules,
 * and osteofibrous tendon grooves) mapped across all 206 bones of the skeleton.
 *
 * Serves two coupled roles in Body Simulator:
 *   1. Phase 2 Osteology SOTA: Surface-projected, fixed-topology (`morph=1`)
 *      Wolff's-Law 3D cortical sculpting & Sharpey-fiber micro-roughness with
 *      age-dependent fibrocartilaginous enthesophyte remodeling.
 *   2. Phase 2->3 Foundation: Exact 3D world-space anchor coordinates, outward
 *      normals, footprint areas (mm^2), and peak physiological tensile loads (N)
 *      for future bone-fracture fragment tracking and Phase 3 muscles/ligaments.
 *
 * References:
 *   - Terminologia Anatomica, 2nd ed. (FIPAT / TA2, 2019)
 *   - Benjamin M et al., J Anat 2006 (Fibrocartilaginous vs Fibrous entheses)
 *   - Gray's Anatomy, 42nd ed. (Standring, 2020)
 *   - Henderson CY et al., Int J Osteoarchaeol 2016 (Coimbra enthesis scoring)
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class EnthesisAttachmentKind : uint8_t {
  MuscleOrigin = 0,
  MuscleInsertion = 1,
  Ligament = 2,
  AponeurosisFascia = 3,
  JointCapsule = 4,
  TendonGroove = 5,
};

enum class EnthesisHistology : uint8_t {
  Fibrocartilaginous = 0,  // 4-zone calcified fibrocartilage + tidemark (epiphyses/apophyses)
  FibrousPeriosteal = 1,   // Direct Sharpey-fiber cortical attachment (diaphyseal crests/lines)
  OsteofibrousGroove = 2,  // Smooth fibrocartilage-lined tendon pulley / sulcus
};

enum class EnthesisMorphology : uint8_t {
  Tuberosity = 0,         // Broad rough mound (deltoid, tibial, ischial, calcaneal)
  Tubercle = 1,           // Compact focused prominence (adductor, Gerdy, conoid, Lisfranc)
  Crest = 2,              // Sharp raised longitudinal ridge (linea aspera, iliac crest, tibial crest)
  Line = 3,               // Subtle linear periosteal seam (gluteal lines, soleal, temporal, nuchal)
  EpicondyleProcess = 4,  // Projecting bony lever (epicondyles, coracoid, trochanters, processes)
  Fossa = 5,              // Concave recessed attachment bed (iliac, trochanteric, spinous fossae)
  Sulcus = 6,             // Channel/groove for gliding tendon or retinacular tract
};

enum class EnthesisRegion : uint8_t {
  CraniumMandible = 0,
  CervicalSpine = 1,
  ThoracicSpine = 2,
  LumbarSpine = 3,
  SacrumCoccyx = 4,
  ThoracicCage = 5,
  ShoulderGirdle = 6,
  ArmForearm = 7,
  Hand = 8,
  Pelvis = 9,
  ThighLeg = 10,
  Foot = 11,
};

/// Canonical bone-normalized TA2 enthesis descriptor.
/// For paired bones (`side != 0`), `u_x` is anatomical medial-to-lateral (0=medial, 1=lateral),
/// `u_y` is inferior-to-superior (0=inf, 1=sup), `u_z` is posterior-to-anterior (0=post, 1=ant),
/// and `dir_x` / `axis_x` point laterally when positive (automatically mirrored on Left vs Right).
/// For midline bones (`side == 0`), `u_x = 0.5` is midsagittal (+X = Left, -X = Right).
struct EnthesisSiteSpec {
  uint16_t id = 0;
  std::string bone_name;
  std::string ta2_code;
  std::string latin_name;
  std::string english_name;
  std::string attached_structures;
  EnthesisRegion region = EnthesisRegion::ThighLeg;
  EnthesisAttachmentKind kind = EnthesisAttachmentKind::MuscleInsertion;
  EnthesisHistology histology = EnthesisHistology::FibrousPeriosteal;
  EnthesisMorphology morphology = EnthesisMorphology::Tuberosity;
  int8_t side = 0;  // 0 = Midline, +1 = Left, -1 = Right

  float u_x = 0.5f, u_y = 0.5f, u_z = 0.5f;
  float dir_x = 0.0f, dir_y = 0.0f, dir_z = 1.0f;
  float axis_x = 0.0f, axis_y = 0.0f, axis_z = 0.0f;
  float half_len_mm = 8.0f;
  float half_wid_mm = 6.0f;
  float relief_mm = 0.0f;         // + raised ridge/tuberosity, - concave fossa/sulcus, 0 roughness/anchor only
  float sharpey_roughness = 0.4f; // 0..1 cortical Sharpey-fiber ruggedness
  float footprint_area_mm2 = 120.0f;
  float peak_load_n = 350.0f;     // Peak physiological tensile force (N)
};

/// Surface-projected live 3D enthesis site resolved on an adult skeleton mesh.
struct ResolvedEnthesisSite {
  uint16_t id = 0;
  std::string bone_name;
  std::string ta2_code;
  std::string latin_name;
  std::string english_name;
  std::string attached_structures;
  EnthesisRegion region = EnthesisRegion::ThighLeg;
  EnthesisAttachmentKind kind = EnthesisAttachmentKind::MuscleInsertion;
  EnthesisHistology histology = EnthesisHistology::FibrousPeriosteal;
  EnthesisMorphology morphology = EnthesisMorphology::Tuberosity;
  int8_t side = 0;
  uint8_t joint_id = 0;

  std::array<float, 3> center_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 0.0f, 1.0f};
  std::array<float, 3> tangent{0.0f, 1.0f, 0.0f};
  float half_len_m = 0.008f;
  float half_wid_m = 0.006f;
  float footprint_area_mm2 = 120.0f;
  float peak_load_n = 350.0f;
  float effective_relief_mm = 0.0f;
  bool surface_matched = false;
};

/// Returns the complete deterministic canonical adult TA2 enthesis atlas (650+ sites).
[[nodiscard]] const std::vector<EnthesisSiteSpec>& canonical_enthesis_atlas();

/// Fast lookup of all canonical enthesis specifications attached to `bone_name`.
[[nodiscard]] const std::vector<const EnthesisSiteSpec*>& entheses_for_bone(std::string_view bone_name);

/// Applies Wolff's-Law fixed-topology (`morph=1`) 3D enthesis cortical relief,
/// Sharpey-fiber micro-roughness, and age-coupled fibrocartilaginous enthesophyte
/// remodeling to `bone` using the canonical TA2 atlas.
void sculpt_bone_entheses_from_atlas(ProceduralBoneMesh& bone, const BodyGenome& genome);

/// Projects every canonical TA2 enthesis site present in `skel` onto the exact
/// live 3D bone surface (normal-guided projection), returning world-space anchors
/// ready for visualization, fracture-fragment tracking, and Phase 3 muscles/ligaments.
[[nodiscard]] std::vector<ResolvedEnthesisSite> resolve_skeleton_entheses(
    const ProceduralSkeleton& skel, const BodyGenome& genome);

[[nodiscard]] const char* enthesis_kind_name(EnthesisAttachmentKind k) noexcept;
[[nodiscard]] const char* enthesis_histology_name(EnthesisHistology h) noexcept;
[[nodiscard]] const char* enthesis_morphology_name(EnthesisMorphology m) noexcept;
[[nodiscard]] const char* enthesis_region_name(EnthesisRegion r) noexcept;

}  // namespace bs::anatomy
