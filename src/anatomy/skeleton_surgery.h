// SPDX-License-Identifier: AGPL-3.0-only
/**
 * C++26 Bone Surgery, Osteotomy & Orthopedic Hardware Engine (`BoneSurgeryAndHardwareEngine`).
 *
 * Implements anatomically grounded adult orthopedic surgery, neurosurgical bone resection,
 * joint arthroplasty, surgical amputation, and internal fixation hardware directly conformed
 * to live CT SSM bone meshes via exact ray-triangle surface projection & medullary centerline
 * extraction:
 *   - 11 canonical surgical & ORIF procedures covering pelvis (Tile C3 "watermelon" repair),
 *     lumbar spine (pedicle screws, polyaxial tulips, CoCrMo rods, cross-link, radiolucent
 *     PEEK TLIF cage with Ti radiographic markers, decompressive laminectomy), cranium
 *     (frontoparietal craniotomy with burr holes + conformal perforated Ti cranioplasty mesh),
 *     long-bone ORIF (curved femoral & tibial IM nails with interlocking bolts, conformal 4.5 mm
 *     LCP plates, 1/3-tubular fibular plate, S-curved clavicle plate), Total Hip Arthroplasty
 *     (neck osteotomy + CoCrMo stem/head + PMMA bone cement + porous Ti acetabular cup),
 *     distal transfemoral amputation (+ optional osseointegrated OPRA Ti abutment), and
 *     anterolateral partial rib resection (+ optional MatrixRIB Ti splint).
 *   - Physically calibrated PBR metallic/polymer shaders & Beer-Lambert X-Ray radiopacity
 *     (Ti-6Al-4V ~4800 HU, CoCrMo ~10500 HU, radiolucent PEEK ~110 HU, BaSO4 PMMA ~1600 HU).
 *   - Direct integration with Stage 1 (734 TA2 entheses) and Stage 2 (`BoneFractureEngine`).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class BoneSurgeryProcedure : uint8_t {
  None = 0,
  PelvisTileCOrifReconstruction = 1, // CPT 27218: Tile C3 pelvis ORIF (symphyseal + brim + iliac plates + SI lag screws)
  SpineLumbarPedicleFusion = 2,      // CPT 22842+22630: Posterior pedicle screws/tulips/CoCrMo rods + PEEK TLIF cage
  SpineLumbarLaminectomy = 3,        // CPT 63047: Watertight posterior decompressive laminectomy & spinous resection
  CraniumCraniotomyAndTiMesh = 4,    // CPT 62146: Parietal craniotomy osteotomy + burr holes + perforated Ti mesh
  FemurIntramedullaryNail = 5,       // CPT 27506: Curved 11 mm cephalomedullary femoral IM nail + interlocking screws
  FemurLateralLcpPlate = 6,          // CPT 27507: Surface-conformal 12-hole 4.5 mm lateral femoral LCP plate + screws
  TibiaNailAndFibulaPlate = 7,       // CPT 27759: Suprapatellar tibial IM nail + 6-hole lateral fibular tubular plate
  ClavicleAnatomicalLcpPlate = 8,    // CPT 23515: Superior S-curved pre-contoured 3.5 mm clavicle LCP plate + screws
  TotalHipArthroplasty = 9,          // CPT 27130: 45-deg neck resection + CoCrMo stem/head + PMMA + Ti acetabular cup
  TransfemoralAmputationOpra = 10,   // CPT 27590: Distal-third transfemoral amputation + optional OPRA Ti implant
  RibPartialResection = 11,          // CPT 21600: Anterolateral partial 5th rib costectomy + optional Ti rib splint
};

struct BoneSurgerySpec {
  BoneSurgeryProcedure procedure = BoneSurgeryProcedure::None;
  bool right_side = true;                  // Target anatomical side for unilateral procedures
  bool include_hardware = true;            // False = bare bone resection/laminectomy/craniotomy/amputation stump only
  bool pair_with_reduced_fracture = true;  // For ORIF procedures, pair with hairline-reduced Stage 2 fracture
  float reduction_gap_01 = 0.07f;          // [0.0..0.40] residual hairline fracture gap under ORIF fixation
  uint32_t seed = 42u;                     // Deterministic seed for paired fractures
};

struct HardwareComponentInfo {
  std::string name;
  std::string category;  // "Plate", "Screw", "Rod", "Nail", "Cage", "Mesh", "Prosthesis", "Cement", "Osteotomy"
  std::string alloy;
  BoneMaterialKind material = BoneMaterialKind::TitaniumImplant;
  uint8_t joint_id = 0;
  float length_mm = 0.0f;
  float diameter_mm = 0.0f;
  float estimated_mass_g = 0.0f;
  std::array<float, 3> anchor_m{0.0f, 0.0f, 0.0f};
};

struct SurgeryReport {
  BoneSurgeryProcedure procedure = BoneSurgeryProcedure::None;
  std::string cpt_code;
  std::string procedure_name;
  std::string surgical_approach;
  std::string biomechanical_summary;
  uint32_t screws_placed = 0;
  uint32_t plates_or_meshes_placed = 0;
  uint32_t rods_or_nails_placed = 0;
  uint32_t cages_or_prostheses_placed = 0;
  uint32_t bones_resected_or_removed = 0;
  float resected_bone_volume_cm3 = 0.0f;
  float osteotomy_surface_area_mm2 = 0.0f;
  float total_hardware_mass_g = 0.0f;
  float estimated_or_time_min = 0.0f;
  float estimated_blood_loss_ml = 0.0f;
  uint32_t affected_enthesis_count = 0;
  std::vector<HardwareComponentInfo> components;
};

/// Applies a bone resection, osteotomy, arthroplasty, amputation, and/or orthopedic ORIF
/// hardware construct directly to `skel`, conforming plates, screws, nails, cages, and meshes
/// to the live CT SSM bone geometry and returning the complete clinical `SurgeryReport`.
[[nodiscard]] SurgeryReport apply_bone_surgery(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec);

[[nodiscard]] const char* surgery_procedure_name(BoneSurgeryProcedure p) noexcept;
[[nodiscard]] const char* surgery_procedure_cli_key(BoneSurgeryProcedure p) noexcept;
[[nodiscard]] bool parse_surgery_procedure(const std::string& key, BoneSurgeryProcedure& out) noexcept;

}  // namespace bs::anatomy
