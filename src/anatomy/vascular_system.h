// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 5A Complete Full-Body Systemic Arterial & Venous Vascular Tree Synthesizer (`bs_anatomy`).
 *
 * Synthesizes 140+ named, smooth C1 Catmull-Rom systemic arterial & deep/superficial venous trunks
 * anchored live to CT skeletal landmarks & Phase 4 visceral organ hila with 100% invariant
 * `morph=1, rig=1` topology (2-bone smooth LBS joint skinning across all 20 RigJointIds):
 *   - Head & Neck: Common/Internal/External Carotids (Carotid Sinus bulb, ICA petrous-cavernous
 *     S-siphon -> Circle of Willis, Superior Thyroid/Lingual/Facial/Maxillary/Superficial Temporal/
 *     Occipital), C6-C1 Vertebral -> Basilar, Dural Venous Sinuses (Superior Sagittal, Straight,
 *     Transverse, Sigmoid), Internal & External Jugular Veins -> Pirogoff Venous Angles.
 *   - Thorax & Mediastinum: Optional continuous Aortic Arch/Descending Aorta/SVC/IVC core (or
 *     seamless bridge to live Phase 4 MRI Great Vessels), Bilateral Internal Thoracic (Mammary),
 *     9 pairs Posterior Intercostals (Ribs 3-11) + Subcostal (Rib 12), Azygos/Hemiazygos/Accessory
 *     Hemiazygos venous network.
 *   - Abdominopelvic Visceral Bridges: Lumbar A/V (L1-L4), Median Sacral, Bilateral Gonadal A/V
 *     (true left-to-Left-Renal-Vein vs right-to-IVC asymmetry!), Internal Iliac visceral/parietal
 *     trunks (Superior Vesical, Uterine/Prostatic, Middle Rectal, Internal Pudendal, Obturator,
 *     Superior/Inferior Gluteal), Inferior Epigastric anastomosis.
 *   - Upper Limbs (Bilateral): Subclavian -> Thyrocervical -> Axillary -> Brachial (+ Profunda
 *     Brachii) -> Radial & Ulnar (+ Interosseous) -> Superficial/Deep Palmar Arches -> 5 Digital
 *     Arteries; Deep veins + Superficial Cephalic, Basilic, Median Cubital & Dorsal Hand Arch.
 *   - Lower Limbs (Bilateral): External Iliac -> Common Femoral -> Profunda Femoris (+ Circumflex
 *     Femoral & Perforating) & Superficial Femoral (Hunter's canal) -> Popliteal (+ Geniculars) ->
 *     Anterior Tibial (Dorsalis Pedis + Arcuate + Metatarsals), Posterior Tibial (Plantar Arch) &
 *     Fibular; Deep NAVEL veins + Great Saphenous, Small Saphenous & Dorsal Foot Venous Arch.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/systemic_hemodynamics.h"

namespace bs::anatomy {

enum class VascularViewMode : uint8_t {
  FullSystemic = 0u,    // Complete arterial + deep & superficial venous trees
  ArteriesOnly = 1u,    // Pure systemic arterial tree (crimson)
  VeinsOnly = 2u,       // Pure systemic deep/superficial venous tree & dural sinuses (indigo)
  HeadNeckFocus = 3u,   // Isolates head, neck, carotid-vertebral & dural venous sinuses
  LimbsFocus = 4u,      // Isolates upper & lower limb arterial + superficial/deep venous networks
};

struct VascularBuildOptions {
  VascularViewMode view_mode = VascularViewMode::FullSystemic;
  bool include_core_aorta_cava_trunks = true;  // False when Phase 4 Heart/Hepato/Renal MRI great vessels are already attached
  bool include_head_neck = true;
  bool include_dural_sinuses = true;
  bool include_thoracic_wall = true;
  bool include_abdominopelvic_bridges = true;
  bool include_upper_limbs = true;
  bool include_lower_limbs = true;
  bool include_superficial_veins = true;       // Cephalic, Basilic, Median Cubital, Great & Small Saphenous
  bool enforce_bone_clearance = true;
  bool emit_audit_warnings = false;
  physiology::SystemicHemodynamicsInput hemo{};
};

struct VascularBuildResult {
  size_t arterial_trunks_built = 0u;
  size_t venous_trunks_built = 0u;
  size_t total_vessels_built = 0u;
  size_t parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t bone_clearance_pushes = 0u;
  bool bridged_live_heart_vessels = false;
  bool bridged_live_brain_vessels = false;
  bool bridged_live_renal_vessels = false;
  bool bridged_live_pirogoff_veins = false;
  physiology::SystemicVascularState physio{};
};

struct VascularAnatomyReport {
  bool valid = false;
  size_t arterial_verts = 0u;
  size_t venous_verts = 0u;
  size_t bone_penetration_verts = 0u;
  float max_bone_penetration_mm = 0.0f;
  std::string worst_penetrated_bone;

  // Organ-hilum & vascular-tree continuity distances (mm)
  float carotid_to_brain_gap_mm = 0.0f;         // ICA/Vertebral -> Circle of Willis (< 12 mm when brain present)
  float thyroid_artery_gap_mm = 0.0f;           // Superior Thyroid -> Thyroid gland (< 15 mm when endocrine present)
  float arch_to_heart_gap_mm = 0.0f;            // Carotid/Subclavian/Azygos -> Organ_GreatVessels (< 10 mm)
  float jugular_to_pirogoff_gap_mm = 0.0f;      // IJV/SCV -> Organ_LymphVenousConfluence (< 10 mm)
  float pelvic_to_bladder_gap_mm = 0.0f;        // Internal Iliac Vesical -> Bladder (< 15 mm)
  float hand_digital_reach_gap_mm = 0.0f;       // Palmar digital arteries -> distal hand phalanges (< 22 mm)
  float foot_pedal_reach_gap_mm = 0.0f;         // Dorsalis Pedis / Plantar -> foot metatarsals (< 25 mm)
  float great_saphenous_span_mm = 0.0f;         // Ankle-to-groin vertical span (>= 600 mm in adult)
  bool left_gonadal_to_renal_asymmetry = false; // Left gonadal vein drains higher (L-renal) than right (IVC)
};

/// Attaches Phase 5A Full-Body Systemic Arterial & Venous Trees (`Vascular_Arteries`, `Vascular_Veins`)
/// directly onto `skel` with live CT landmark routing, Phase 4 organ-hilum bridging, bone clearance,
/// and exact `morph=1, rig=1` 2-bone LBS joint skinning.
[[nodiscard]] VascularBuildResult attach_systemic_vascular_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VascularBuildOptions& opt = {});

/// Audits systemic vascular bone clearance, organ-hilum continuity, extremity reach,
/// Great Saphenous length, and left/right gonadal venous asymmetry.
[[nodiscard]] VascularAnatomyReport audit_systemic_vascular_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float penetration_tol_mm = 2.0f);

}  // namespace bs::anatomy
