// SPDX-License-Identifier: AGPL-3.0-only
/**
 * C++26 Watertight 3D Bone Fracture & Fragment-Graph Engine (`BoneFractureEngine`).
 *
 * Implements physically grounded geometric bone fracturing for adult osteology:
 *   - Exact edge-interpolated half-space & antisymmetric 3D Voronoi comminution
 *     with jagged Haversian-grain cleavage surfaces (zero laser-flat artifacts).
 *   - Robust 2D ear-clipping cross-sectional fracture-face capping with dual-zone
 *     internal histology (cortical fracture wall + exposed cancellous trabeculae
 *     or medullary marrow cavity on every broken face).
 *   - 10 canonical AO/OTA, Young-Burgess/Tile, and AO-Spine fracture patterns,
 *     including catastrophic closed high-energy pelvic ring shatter ("watermelon
 *     drop", Tile C3 / Young-Burgess VS+LC3 across both innominate bones & sacrum).
 *   - `FractureFragmentGraph`: per-fragment volume/mass, exposed fracture surface
 *     area (mm^2), bleeding/AIS trauma estimate, neighbor adjacency, and exact
 *     binding to the 734-site TA2 `EnthesisAtlas` (ready for Phase 3 muscle pull
 *     and Stage 3 orthopedic ORIF plates/screws/rods reduction).
 */
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class BoneFracturePattern : uint8_t {
  None = 0,
  FemurMidshaftTransverse = 1,   // AO 32-A3: bending transverse diaphyseal fracture
  FemurMidshaftSpiral = 2,       // AO 32-A1: 240-deg torsional helicoidal spiral fracture
  FemurButterflyWedge = 3,       // AO 32-B2: 3-point bending fracture with triangular wedge shard
  FemurComminutedShatter = 4,    // AO 32-C3: high-energy 8-shard 3D Voronoi diaphyseal shatter
  PelvisWatermelonTileC = 5,     // AO 61-C3 / Tile C3: closed high-energy fall pelvic ring shatter
  TibiaFibulaShaftOblique = 6,   // AO 42-A2: coupled oblique tibial + fibular lower-leg fracture
  HumerusMidshaftSpiral = 7,     // AO 12-A1: Holstein-Lewis spiral humeral shaft fracture
  ClavicleMidshaftDisplaced = 8, // AO 15-2A: classic midshaft clavicle fracture (SCM vs arm pull)
  VertebraL1BurstCompression = 9,// AO Spine A4: axial-load L1 vertebral burst with retropulsion
  CraniumParietalDepressed = 10, // ICD-11 NA02.0: radial/concentric depressed parietal skull vault
};

struct BoneFractureSpec {
  BoneFracturePattern pattern = BoneFracturePattern::None;
  float displacement_01 = 0.65f;  // [0.0 = hairline undisplaced, 1.0 = severe closed displacement]
  float comminution_01 = 0.65f;   // [0.0..1.0] shard density / cleavage roughness intensity
  float level_01 = 0.50f;         // [0.15..0.85] longitudinal fracture level along shaft
  uint32_t seed = 42u;            // Deterministic Voronoi & cleavage grain seed
  bool right_side = true;         // Target side for unilateral limb/clavicle/skull fractures
  bool closed_envelope = true;    // Constrain shard excursions within anatomical periosteal/fascial envelope
};

/// Metadata & Phase-3 / ORIF coupling record for a single watertight bone fragment.
struct FractureFragmentInfo {
  uint32_t fragment_id = 0;
  std::string parent_bone;
  std::string role;                 // e.g., "Proximal Shaft", "Distal Shaft", "Butterfly Wedge", "Iliac Shard #2"
  uint8_t joint_id = 0;
  std::array<float, 3> rest_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> displaced_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> translation_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> rotation_rad{0.0f, 0.0f, 0.0f};
  float volume_cm3 = 0.0f;
  float estimated_mass_g = 0.0f;
  float fracture_surface_area_mm2 = 0.0f;
  std::vector<uint16_t> attached_enthesis_ids;   // Exact Stage-1 TA2 enthesis IDs riding on this fragment
  std::vector<uint32_t> adjacent_fragment_ids;   // Interlocking neighbor fragments across cleavage planes
};

/// Complete clinical & biomechanical report of a fractured skeleton state.
struct FractureReport {
  BoneFracturePattern pattern = BoneFracturePattern::None;
  std::string ao_ota_code;
  std::string classification_name;
  std::string recommended_fixation;
  uint32_t fragment_count = 0;
  uint32_t affected_bone_count = 0;
  float max_displacement_mm = 0.0f;
  float total_fracture_area_mm2 = 0.0f;
  float estimated_blood_loss_ml = 0.0f;
  int ais_severity = 0;  // Abbreviated Injury Scale (0 = none, 2 = moderate .. 5 = critical)
  std::vector<FractureFragmentInfo> fragments;
};

/// Applies a physically grounded, watertight 3D bone fracture directly to `skel`,
/// replacing targeted cortical bones with interlocking jagged fragments + exposed
/// cancellous/medullary fracture faces, and returning the full `FractureReport`.
[[nodiscard]] FractureReport apply_bone_fracture(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneFractureSpec& spec);

[[nodiscard]] const char* fracture_pattern_name(BoneFracturePattern p) noexcept;
[[nodiscard]] const char* fracture_pattern_cli_key(BoneFracturePattern p) noexcept;
[[nodiscard]] bool parse_fracture_pattern(const std::string& key, BoneFracturePattern& out) noexcept;

/// Watertight geometric osteotomy / bone-resection helper shared with Stage 3
/// (`BoneSurgeryAndHardwareEngine`): keeps the portion of `src` where `field(p) <= 0`
/// (`keep_neg == true`) or `field(p) >= 0` (`keep_neg == false`), sealing all cut loops
/// with dual-zone cortical-collar + spongy/marrow core meshes (or annular diploe walls
/// when `bridge_thin_shell_loops == true` for cranial vaults).
void clip_bone_mesh_by_field(
    const ProceduralBoneMesh& src,
    const std::function<float(std::array<float, 3>)>& field,
    std::array<float, 3> approx_grad_dir,
    bool keep_neg,
    BoneMaterialKind core_material,
    const std::string& name_suffix,
    std::vector<ProceduralBoneMesh>& out_parts,
    float cortical_wall_mm = 1.8f,
    bool bridge_thin_shell_loops = false,
    float* kept_volume_cm3_out = nullptr,
    float* cut_area_mm2_out = nullptr);

/// Computes signed closed-mesh volume in cm^3 for any watertight `ProceduralBoneMesh`.
[[nodiscard]] float compute_bone_mesh_volume_cm3(const ProceduralBoneMesh& src) noexcept;

}  // namespace bs::anatomy
