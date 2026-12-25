// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 5B Full-Body Peripheral, Cranial & Autonomic Nervous System (`bs_anatomy`).
 *
 * Synthesizes a complete, live CT-anchored, 2-bone LBS rigged (`morph=1, rig=1`) 3D adult
 * peripheral, cranial (CN I-XII) and autonomic nervous system spanning 5 individually pickable
 * anatomical layers:
 *   1. `Nerves_CranialCN1To12`        (CN I-XII, V1/V2/V3, Facial CN VII 5 branches, Vagus CN X + asymmetric RLN)
 *   2. `Nerves_CervicalBrachialPlexus`(C1-C4, Phrenic C3-C5 -> Diaphragm, 5-stage Brachial Plexus C5-T1 -> Hand digits)
 *   3. `Nerves_ThoracicAutonomic`     (T1-T12 VAN-triad intercostals, Bilateral Sympathetic Chains, Splanchnics, Pelvic Plexus)
 *   4. `Nerves_LumbosacralPelvic`     (NAVEL Femoral/Saphenous, Obturator, Sciatic -> Tibial/Fibular/Sural, Pudendal)
 *   5. `Nerves_AutonomicGanglia`      (Trigeminal, Cervical/Stellate, T1-S4 Paravertebral + Ganglion Impar, Celiac/Mesenteric & DRGs)
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/pns_electrophysiology.h"

namespace bs::anatomy {

enum class NervousViewMode : uint8_t {
  FullBody = 0u,         // Complete cranial, cervical/brachial, thoracic/autonomic, lumbosacral & ganglia
  CranialHeadNeck = 1u,  // Cranial nerves CN I-XII + cervical plexus + superior/middle/stellate ganglia
  BrachialUpperLimb = 2u,// Cervical/Brachial plexus + upper limb nerves (Median/Ulnar/Radial/Axillary/Musculocutaneous)
  AutonomicThorax = 3u,  // Sympathetic chains, ganglia, Vagus CN X, Phrenic, intercostals, splanchnic & pelvic plexuses
  LumbosacralLimb = 4u,  // Lumbar/Sacral plexuses, Femoral, Obturator, Sciatic, Tibial, Fibular, Sural & Pudendal
};

struct NervousBuildOptions {
  NervousViewMode view_mode = NervousViewMode::FullBody;
  bool include_cranial_nerves = true;
  bool include_cervical_brachial = true;
  bool include_thoracic_intercostals = true;
  bool include_autonomic_sympathetic = true;
  bool include_lumbosacral_pelvic = true;
  bool include_ganglia = true;
  bool enforce_bone_clearance = true;
  physiology::PnsPhysiologyInput pns{};
};

struct NervousBuildResult {
  physiology::PnsElectrophysiologyState physio{};
  size_t cranial_nerve_trunks = 0u;
  size_t spinal_plexus_trunks = 0u;
  size_t autonomic_trunks = 0u;
  size_t ganglia_nodes_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t bone_clearance_pushes = 0u;
  bool bridged_live_brainstem = false;
  bool bridged_live_spinal_cord = false;
  bool bridged_live_diaphragm = false;
  bool bridged_live_heart_vagus = false;
  bool bridged_live_pelvic_viscera = false;
};

/// Attaches the Phase 5B full-body cranial, peripheral & autonomic nervous system to `skel`.
/// Guarantees deterministic 1:1 `morph=1, rig=1` topology across all adult BodyGenomes (18-95 y).
[[nodiscard]] NervousBuildResult attach_nervous_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const NervousBuildOptions& opt = {});

/// Audits continuity between live Phase 4 organs / extremities and Phase 5B nervous system meshes.
struct NervousContinuityReport {
  float brainstem_cn_gap_mm = 999.0f;
  float phrenic_diaphragm_gap_mm = 999.0f;
  float vagus_heart_gap_mm = 999.0f;
  float pelvic_bladder_gap_mm = 999.0f;
  float median_hand_reach_gap_mm = 999.0f;
  float tibial_foot_reach_gap_mm = 999.0f;
  float sciatic_span_mm = 0.0f;
};

[[nodiscard]] NervousContinuityReport audit_nervous_continuity(
    const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
