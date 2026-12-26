// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 6A Live Substrate-Conformal Deep Fasciae, Subcutaneous Adipose (SAT), Mammary &
 * Specialized Regional Fat Pads Synthesizer (`bs_anatomy`).
 *
 * ARCHITECTURAL PRINCIPLE — LIVE SUBSTRATE CONFORMALITY:
 *   Every deep fascial sheath (`Fascia_DeepInvesting`) and subcutaneous adipose envelope
 *   (`Adipose_TorsoSubcutaneous`, `Adipose_LimbsGluteal`, `Adipose_MammaryCooper`) queries
 *   the LIVE underlying skeleton, ligament, muscle (`Muscles_*`), and organ (`Organ_*`) meshes
 *   already attached to `ProceduralSkeleton`. Consequently, ANY change to muscle hypertrophy
 *   (`SMMI`), muscle insertion refinement, ligament geometry, skeletal dimorphism, or body fat
 *   automatically propagates into the overlying fascia & adipose envelopes with zero static blobs
 *   and zero muscle/bone poke-through, while preserving exact `morph=1, rig=1` topology!
 *
 * Synthesizes 6 individually pickable anatomical layers (7 in FULL edition with external perineal/genital anatomy):
 *   1. `Fascia_DeepInvesting`         (Thoracolumbar, Rectus Sheath, Pectoral, Brachial/Antebrachial,
 *                                      Fascia Lata & Crural Investing Deep Fasciae)
 *   2. `Adipose_FacialPads`           (Buccal Fat Pads of Bichat, SOOF, Deep Medial Cheek, Temporal & Submental)
 *   3. `Adipose_TorsoSubcutaneous`    (Live-conformal Camper/Scarpa Torso SAT w/ Gynoid/Android dimorphism)
 *   4. `Adipose_MammaryCooper`        (Live retromammary bed, 16 Mammary Parenchyma lobes, 12 Cooper
 *                                      Suspensory Ligaments & dimorphic/age-involuting adipose envelope)
 *   5. `Adipose_StructuralVisceralPads`(Perirenal/Gerota, Greater Omentum, Epicardial, Retropubic Retzius,
 *                                      Ischioanal, Infrapatellar Hoffa, Kager Pre-Achilles & Plantar Heel Pads)
 *   6. `Adipose_LimbsGluteal`         (Live-conformal Gluteal/Trochanteric, Thigh, Calf, Upper Arm & Forearm SAT)
 *   7. `Adipose_PerinealGenital`      (FULL edition ONLY: clinical adult mons pubis, labia majora/minora,
 *                                      vestibule, clitoral complex, fourchette & Veale 2015 male external genitalia)
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/adipose_fascia_physiology.h"

namespace bs::anatomy {

enum class AdiposeFasciaViewMode : uint8_t {
  FullBody = 0u,            // All fascia + SAT + mammary + facial + visceral/structural (+ perineal in FULL)
  DeepFasciaOnly = 1u,      // Only translucent silvery-ivory deep investing fascial sheaths
  HemisectedDissection = 2u,// Left (+X) full SAT & Mammary; Right (-X) peeled back to Deep Fascia + exposed muscles!
  MammaryCutaway = 3u,      // Anterior window on Right mammary adipose revealing 16 Parenchyma lobes & Cooper ligaments
  FacialPadsFocus = 4u,     // Isolates Rohrich & Pessa facial fat compartments (Bichat, SOOF, DMCF, Temporal, Submental)
  StructuralPadsOnly = 5u,  // Isolates Perirenal, Omentum, Epicardial, Retzius, Ischioanal, Hoffa, Kager & Heel pads
  PerinealFocus = 6u,       // Torso + Limbs SAT + FULL-edition high-resolution external perineal/genital anatomy
};

struct AdiposeFasciaOptions {
  AdiposeFasciaViewMode view_mode = AdiposeFasciaViewMode::FullBody;
  bool include_deep_fascia = true;
  bool include_facial_pads = true;
  bool include_torso_sat = true;
  bool include_mammary_cooper = true;
  bool include_structural_visceral_pads = true;
  bool include_limbs_gluteal_sat = true;
  bool include_mammary_internal_lobes = true;
  bool include_perineal_genital = true;  // Active ONLY in BS_EDITION_FULL; ignored in CENSORED
  // Stage 4.31 Clinical disease 3D soft-tissue remodeling (0 = healthy baseline, strictly morph=1!)
  float cushing_habitus_01 = 0.0f;       // C7-T2 dorsocervical buffalo hump + truncal central adiposity
  float lower_limb_edema_01 = 0.0f;      // Bilateral ankle & distal pretibial pitting edema swelling
  physiology::AdiposeFasciaInput physio_in{};
};

struct AdiposeFasciaResult {
  physiology::AdiposeFasciaState physio{};
  size_t layers_built = 0u;
  size_t specialized_pads_built = 0u;
  size_t mammary_lobes_built = 0u;
  size_t cooper_ligaments_built = 0u;
  size_t perineal_structures_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  bool conformed_to_live_muscles = false;
  bool bridged_live_organs = false;
};

struct AdiposeFasciaAuditReport {
  bool valid = false;
  size_t fascia_layer_count = 0u;
  size_t adipose_layer_count = 0u;
  float torso_mean_outer_radius_mm = 0.0f;
  float upper_arm_mean_outer_radius_mm = 0.0f;
  float thigh_mean_outer_radius_mm = 0.0f;
  float mammary_anterior_projection_mm = 0.0f;
  float perineal_anterior_projection_mm = 0.0f;
  float hoffa_knee_gap_mm = 999.0f;
  float perirenal_kidney_gap_mm = 999.0f;
  float heel_calcaneus_gap_mm = 999.0f;
  size_t muscle_poke_through_verts = 0u;
  size_t bone_poke_through_verts = 0u;
};

/// Attaches the Phase 6A live substrate-conformal Deep Fascia & Adipose System (`Fascia_*`, `Adipose_*`)
/// onto `skel`, conforming dynamically to whatever bones, ligaments, muscles & organs are currently present.
/// Guarantees exact 1:1 `morph=1, rig=1` topology across adult sex, age, BMI, and SMMI variations!
[[nodiscard]] AdiposeFasciaResult attach_adipose_fascia_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const AdiposeFasciaOptions& opt = {});

/// Audits substrate conformality, muscle/bone clearance, mammary projection, and live organ pad anchoring.
[[nodiscard]] AdiposeFasciaAuditReport audit_adipose_fascia_anatomy(
    const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
