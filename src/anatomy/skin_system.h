// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 6B Live Substrate-Conformal Biological Skin Integument Synthesizer (`bs_anatomy`, C++26).
 *
 * Synthesizes 2 seamless, individually pickable, rigged & morphable `BoneMaterialKind::HumanSkin`
 * (`41u`) biological skin manifolds directly over the live underlying Subcutaneous Adipose (`SAT`),
 * Deep Fascia, Skeletal Muscle, and Skeleton meshes already attached to `ProceduralSkeleton`:
 *   1. `Skin_IntegumentTorso`  (Epidermis + Dermis over torso, breasts, clavicle, umbilicus, back,
 *                               gluteal fold, and anatomically elevated suprapubic mons pubis)
 *   2. `Skin_IntegumentLimbs`  (Epidermis + Dermis over shoulders/deltoids, arms, forearms, hips,
 *                               thighs, knees, and calves — unified smooth normals across joints!)
 *
 * ARCHITECTURAL GUARANTEES:
 *   - Regional Lee & Hwang (2002) epidermis+dermis thickness offset (`1.4-3.8 mm`, feathered smoothly
 *     at neck/wrist/ankle cuffs to `0.6 mm` for zero blunt steps).
 *   - Strict non-penetration over underlying SAT (`>= 0.55 mm` dermal clearance, `0` NaN/Inf vertices).
 *   - Exact `morph=1, rig=1` topological invariance across Female 23y, Male 25y & Aged 85y!
 *   - Automatically attaches Phase 6A adipose/fascia substrate first if absent on `skel`.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"

namespace bs::anatomy {

enum class SkinViewMode : uint8_t {
  FullBody = 0u,                  // Complete seamless biological skin over torso + all limbs
  HemisectedLayerDissection = 1u, // Left (+X) living HumanSkin | Right (-X) peeled back to SAT/Fascia/Muscles
  TorsoFocus = 2u,                // Torso skin shell only (useful for breast/abdomen/mons macro audits)
};

struct SkinBuildOptions {
  SkinViewMode view_mode = SkinViewMode::FullBody;
  bool include_torso_skin = true;
  bool include_limbs_skin = true;
  bool ensure_underlying_sat = true;  // Auto-attaches Phase 6A SAT if not already present on skel
  AdiposeFasciaOptions sat_options{};
  physiology::SkinPhysiologyInput physio_in{};
  const physiology::ClinicalPanel* disease_opt = nullptr;
};

struct SkinBuildResult {
  physiology::SkinPhysiologyState physio{};
  size_t layers_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  bool conformed_to_live_sat = false;
};

struct SkinAuditReport {
  bool valid = false;
  size_t skin_layer_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
  float min_sat_clearance_mm = 0.0f;
  float mean_back_thickness_mm = 0.0f;
  float mean_forearm_thickness_mm = 0.0f;
  float female_mons_peak_above_commissure_mm = 0.0f;
};

/// Attaches the Phase 6B live substrate-conformal Biological Skin layers (`Skin_IntegumentTorso`,
/// `Skin_IntegumentLimbs`) onto `skel`, preserving exact 1:1 `morph=1, rig=1` invariance!
[[nodiscard]] SkinBuildResult attach_skin_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const SkinBuildOptions& opt = {});

/// Audits Phase 6B biological skin finiteness, dermal clearance over SAT, regional thickness ratios,
/// and adult female suprapubic mons pubis elevation.
[[nodiscard]] SkinAuditReport audit_skin_anatomy(
    const ProceduralSkeleton& skel,
    bool is_male = false);

}  // namespace bs::anatomy
