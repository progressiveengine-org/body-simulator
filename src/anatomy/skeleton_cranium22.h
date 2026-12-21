// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Complete 22-Bone Clinical CT Skull Semantic Partitioning & Deep Cranial-Base Completion (`bs_anatomy`).
 *
 * Partitions the 102-adult clinical CT `Head` mesh (96,028 verts / 192,145 tris) along exact
 * peer-reviewed cranial sutures (Coronal, Sagittal, Lambdoid, Squamosal, Sphenofrontal,
 * Frontozygomatic, Frontonasal, Zygomaticomaxillary, Occipitomastoid) into all 21 individual
 * cranial & facial bones (+ Mandible = 22 skull bones), applies age-obliterating serrated suture
 * AO relief, and anatomically completes deep internal skull-base & paper-thin nasal bones
 * (Sphenoid with sella turcica & pterygoid plates, Ethmoid with crista galli & cribriform plate
 * per PMID:35543750, Vomer, Palatine L/R, Lacrimal L/R, Inferior Nasal Conchae L/R).
 */
#pragma once

#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class CranialBoneId : uint8_t {
  Frontal = 1u,
  ParietalL = 2u,
  ParietalR = 3u,
  TemporalL = 4u,
  TemporalR = 5u,
  Occipital = 6u,
  Sphenoid = 7u,
  Ethmoid = 8u,
  MaxillaL = 9u,
  MaxillaR = 10u,
  ZygomaticL = 11u,
  ZygomaticR = 12u,
  NasalL = 13u,
  NasalR = 14u,
  LacrimalL = 15u,
  LacrimalR = 16u,
  PalatineL = 17u,
  PalatineR = 18u,
  InferiorNasalConchaL = 19u,
  InferiorNasalConchaR = 20u,
  Vomer = 21u,
};

/// Applies crisp serrated cranial suture micro-AO grooves onto the CT `Head` mesh that
/// progressively obliterate (fuse) with adult aging (ages 20 -> 95).
void apply_cranial_suture_ao(ProceduralBoneMesh& ct_head, const BodyGenome& genome) noexcept;

/// Decomposes CT `Head` into all 21 individually named canonical cranial & facial bone meshes
/// (plus anatomically completed deep skull-base & internal nasal bones anchored to live CT landmarks).
[[nodiscard]] std::vector<ProceduralBoneMesh> decompose_ct_head_into_21_bones(
    const ProceduralBoneMesh& ct_head, const BodyGenome& genome);

/// Extracts a single high-resolution isolated cranial or facial bone (for the 206-bone atlas viewer).
/// Passing a consistent `mask_ref_head` guarantees 1-to-1 vertex topology across Female/Male/Age morphs.
[[nodiscard]] ProceduralBoneMesh extract_isolated_cranial_bone(
    const ProceduralBoneMesh& ct_head, BoneIsolationTarget target, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_head = nullptr);

}  // namespace bs::anatomy
