// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Stage 4A (v113) Fleshy Articulated Adult Hands & Feet + 20 Keratin Nail Plates build options.
struct ExtremityBuildOptions {
  bool include_hands = true;
  bool include_feet = true;
  bool weld_to_limb_cuffs = true;       // Seamless 0.00 mm runtime weld onto live `Skin_IntegumentLimbs` wrists & ankles
  float relaxed_finger_curl_01 = 0.24f; // Subtle anatomical resting finger flexion (0=flat, 1=relaxed curl)
  float digital_clubbing_01 = 0.0f;     // Stage 4.31 Hippocratic drumstick fingertips + watch-glass nails (Lovibond >180)
  bool preserve_morph_topology = false; // Exact 1:1 morph=1 topology lock for WebGL2 export
};

struct ExtremityBuildResult {
  bool used_extremity_atlas = false;
  size_t layers_built = 0u;             // Up to 2 (`Skin_Hands`, `Skin_Feet`)
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t nail_vertices = 0u;
};

struct ExtremityAuditReport {
  bool valid = false;
  size_t hand_vertices = 0u;
  size_t foot_vertices = 0u;
  size_t nail_vertices = 0u;
  size_t non_finite_verts = 0u;
  float wrist_ankle_max_gap_mm = 0.0f;
};

/// Attaches seamless fleshy 5-finger adult hands (`Skin_Hands`, FMA9712) and 5-toe feet (`Skin_Feet`, FMA9664)
/// with 20 biological keratin nail plates (`NailKeratinPlate = 197u`) welded flush onto live `Skin_IntegumentLimbs`.
[[nodiscard]] ExtremityBuildResult attach_extremities_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const ExtremityBuildOptions& opt = {});

/// Audits Stage 4A hand & foot topology, finiteness, nail presence, and wrist/ankle cuff continuity.
[[nodiscard]] ExtremityAuditReport audit_extremity_anatomy(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
