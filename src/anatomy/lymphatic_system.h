// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 5C Complete Full-Body Adult Lymphatic & Immune System Synthesizer (`bs_anatomy`).
 *
 * Synthesizes a complete, live CT- and organ-hilum-anchored, 2-bone LBS rigged (`morph=1, rig=1`)
 * 3D adult human lymphatic & MALT immune system spanning 6 individually pickable anatomical layers:
 *   1. `Lymph_HeadNeckWaldeyer`        (Waldeyer's Ring: Pharyngeal/Tubal/Palatine/Lingual tonsils,
 *                                       Pericranial collar, Robbins Neck Levels I-VII, Left Virchow
 *                                       supraclavicular sentinel node & bone-hugging scalp/facial collectors)
 *   2. `Lymph_ThoracicDuctCentral`     (Saccular Cisterna Chyli at L1-L2, Left/Right Lumbar & Intestinal
 *                                       Chyle Trunks, valved beaded Thoracic Duct w/ T5 left-crossover
 *                                       -> Left Pirogoff Venous Angle, Right Lymphatic Duct -> Right Pirogoff)
 *   3. `Lymph_MediastinalThoracic`     (IASLC Stations 2R/2L, 4R/4L, 5/6, 7 Subcarinal, 8/9, 10/11 Hilar,
 *                                       Parasternal/Internal Mammary 1st-6th ICS, Posterior Intercostals,
 *                                       Diaphragmatic phrenic nodes & Thymic efferent bridge)
 *   4. `Lymph_AbdominopelvicMesenteric`(Celiac/Hepatic/Perigastric/Splenic hilar, 3-Tier SMA Mesenteric
 *                                       Lacteal Arcade, Ileocecal/Appendiceal Peyer GALT, IMA/Paracolic,
 *                                       Para-Aortic/Interaortocaval/Precaval Renal & Gonadal chains,
 *                                       Common/External/Internal Iliac, Obturator & Presacral basins)
 *   5. `Lymph_UpperLimbAxillary`       (Bilateral Berg Levels I-III Axillary [Pectoral/Sorgius, Subscapular,
 *                                       Lateral, Central, Rotter's, Apical] -> Retroclavicular Subclavian
 *                                       Trunk, Deltopectoral/Mohrenheim, Epitrochlear & Basilic/Cephalic/
 *                                       Deep/Palmar-Digital Suami lymphosome collectors)
 *   6. `Lymph_LowerLimbInguinal`       (Bilateral Daseler 5-Zone Superficial Inguinal T-Cluster, Deep
 *                                       Inguinal + Node of Cloquet/Rosenmuller, Popliteal Fossa cluster,
 *                                       Anteromedial Great Saphenous, Posterolateral Small Saphenous,
 *                                       Deep Tibial/Fibular/Femoral & Dorsal/Plantar Pedal collectors)
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/lymphatic_physiology.h"

namespace bs::anatomy {

enum class LymphaticSystemViewMode : uint8_t {
  FullBody = 0u,          // All 6 anatomical layers across entire adult body
  HeadNeckWaldeyer = 1u,  // Waldeyer's ring, Robbins Levels I-VII, Virchow node & craniofacial collectors
  ThoracicCentral = 2u,   // Cisterna Chyli, Thoracic Duct, Right Lymphatic Duct & IASLC mediastinal/parasternal
  Abdominopelvic = 3u,    // Mesenteric chyle lacteal arcade, Peyer/GALT, Celiac/Splenic/Hepatic, Para-aortic & Iliac
  UpperLimbAxillary = 4u, // Axillary Berg Levels I-III, Rotter's, Deltopectoral, Epitrochlear & arm/hand collectors
  LowerLimbInguinal = 5u, // Daseler Superficial/Deep Inguinal, Cloquet's node, Popliteal & leg/foot collectors
};

struct LymphaticSystemOptions {
  LymphaticSystemViewMode view_mode = LymphaticSystemViewMode::FullBody;
  bool replace_wave8_placeholder = true;  // Replaces Phase 4.8 Organ_LymphaticSystem while keeping MRI Pirogoff veins
  bool include_waldeyer_malt = true;      // Waldeyer tonsillar ring + Peyer/appendiceal GALT
  bool include_chyle_lacteals = true;     // Milky-opalescent Cisterna Chyli & mesenteric lacteal arcade
  bool enforce_bone_clearance = true;
  physiology::LymphaticPhysiologyInput physio_in{};
};

struct LymphaticSystemResult {
  physiology::LymphaticPhysiologyState physio{};
  size_t collecting_vessels_built = 0u;
  size_t lymph_nodes_built = 0u;
  size_t malt_structures_built = 0u;
  size_t layers_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t bone_clearance_pushes = 0u;
  bool bridged_live_pirogoff_veins = false;
  bool bridged_live_lungs_hilum = false;
  bool bridged_live_spleen_liver = false;
  bool bridged_live_kidneys_pelvis = false;
};

struct LymphaticSystemContinuityReport {
  bool valid = false;
  float thoracic_duct_span_mm = 0.0f;
  float left_pirogoff_gap_mm = 999.0f;
  float right_pirogoff_gap_mm = 999.0f;
  float cisterna_chyli_span_mm = 0.0f;
  float hand_collector_reach_gap_mm = 999.0f;
  float foot_collector_reach_gap_mm = 999.0f;
  float lung_hilum_gap_mm = 999.0f;
  float spleen_hilum_gap_mm = 999.0f;
  float kidney_hilum_gap_mm = 999.0f;
  float bladder_pelvic_gap_mm = 999.0f;
  size_t lymph_layer_count = 0u;
  size_t bone_penetration_verts = 0u;
};

/// Attaches the Phase 5C full-body lymphatic & immune system (`Lymph_*`) directly onto `skel`.
/// Guarantees deterministic 1:1 `morph=1, rig=1` topology across all adult BodyGenomes (18-95 y).
[[nodiscard]] LymphaticSystemResult attach_lymphatic_system_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticSystemOptions& opt = {});

/// Audits Pirogoff venous angle junctions, Thoracic Duct span, extremity collector reach,
/// live Phase 4 organ hilar bridges, and whole-body cortical bone clearance.
[[nodiscard]] LymphaticSystemContinuityReport audit_lymphatic_system_continuity(
    const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
