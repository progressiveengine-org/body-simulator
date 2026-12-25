// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Visceral Organ Engine — Wave 1: Heart, Pericardium, 4 Valves, Coronaries & Great Vessels (`bs_anatomy`).
 *
 * Evaluates the clinical CT-registered MRI `OrganAtlas` (`BORG0001`) with live Wiggers cardiac cycle
 * mechanics, 4-valve aperture kinematics, procedural micro-anatomy (Fibrous/Serous Pericardial Sac,
 * Chordae Tendineae, Ligamentum Arteriosum, Cardiac Conduction System), optional 4-chamber coronal
 * cutaway slicing, automatic thoracic cage cortical clearance, and engine-level CTR & vessel-continuity audits.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/cardiac_mechanics.h"
#include "physiology/respiratory_mechanics.h"
#include "physiology/hepatobiliary_physiology.h"
#include "physiology/gi_physiology.h"
#include "physiology/renal_physiology.h"
#include "physiology/cns_physiology.h"
#include "physiology/endocrine_reproductive_physiology.h"
#include "physiology/lymphatic_physiology.h"

namespace bs::anatomy {

enum class PericardiumMode : uint8_t {
  Off = 0u,       // Exposed epicardium & coronary arterial/venous trees
  Windowed = 1u,  // Anterior surgical pericardial window revealing beating heart inside sac
  Intact = 2u,    // Closed fibrous/serous pericardial sac anchored to diaphragm & great vessel roots
};

struct CardiacOrganOptions {
  float cardiac_phase_01 = 0.85f;      // [0, 1): 0.85 = end-diastole relaxed, 0.34 = peak systole contracted
  float respiration_phase_01 = 0.25f;  // [0, 1): modulates heart rate RSA & physiological S2 split
  PericardiumMode pericardium = PericardiumMode::Off;
  bool include_great_vessels = true;
  bool include_coronaries = true;
  bool include_valves_and_chordae = true;
  bool include_internal_cavities = false;  // Exposed automatically when `coronal_cutaway = true`
  bool include_conduction_system = false;  // SA/AV nodes, internodal tracts, Bundle of His & Purkinje fibers
  bool coronal_cutaway = false;            // Opens anterior cardiac wall to inspect 4 chambers, valves & chordae
  bool enforce_thoracic_clearance = true;
  bool emit_audit_warnings = false;
  physiology::HemodynamicInput hemo{};
};

struct CardiacOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t thoracic_clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::CardiacCycleState cycle{};
};

struct OrganThoracicClearanceReport {
  size_t total_organ_verts = 0u;
  size_t penetrating_verts = 0u;
  float max_penetration_mm = 0.0f;
  float min_sternal_clearance_mm = 999.0f;
  float min_spine_clearance_mm = 999.0f;
  std::string worst_organ_part;
  std::string worst_bone_name;
};

struct CardiacTopologyAndCtrReport {
  bool valid = false;
  float heart_width_mm = 0.0f;
  float inner_thorax_width_mm = 0.0f;
  float cardiothoracic_ratio = 0.0f;       // Clinical adult normal: 0.40 .. 0.50
  float left_shift_fraction = 0.0f;        // Clinical adult normal: ~0.60 .. 0.78 to the left (+X) of midline
  std::array<float, 3> heart_centroid_m{};
  std::array<float, 3> heart_apex_m{};
  float aorta_to_valve_gap_mm = 0.0f;
  float pulmonary_to_valve_gap_mm = 0.0f;
  float svc_to_ra_gap_mm = 0.0f;
  float pulmonary_vein_to_la_gap_mm = 0.0f;
  float coronary_p95_epicardial_gap_mm = 0.0f;
};

/// Attaches Phase 4 Wave 1 Heart, Pericardium, 4 Valves, Chordae Tendineae, Coronary Trees,
/// Conduction System & Thoracic Great Vessels directly onto `skel` (`morph=1, rig=1`).
[[nodiscard]] CardiacOrganBuildResult attach_cardiac_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CardiacOrganOptions& opt = {});

/// Audits that zero cardiac/great-vessel vertices intrude into Sternum, Ribs 1-12, Costal Cartilages, or Spine.
[[nodiscard]] OrganThoracicClearanceReport audit_cardiac_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits clinical Cardiothoracic Ratio (CTR), mediastinal left-shift, great-vessel-to-chamber continuity,
/// and epicardial coronary adhesion.
[[nodiscard]] CardiacTopologyAndCtrReport audit_cardiac_topology_and_ctr(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 2: Respiratory System (5 Lung Lobes, Trachea w/ C-Rings, Larynx, 19-Segment
//                 Bronchial Tree, Asymmetric Thoracic Diaphragm, & Parietal Pleura)
// ================================================================================================

enum class LungViewMode : uint8_t {
  Intact = 0u,           // All 5 intact aerated lung lobes with crisp oblique & horizontal fissures
  AnteriorCutaway = 1u,  // Opens anterior right/left parenchyma revealing internal 19-segment bronchial tree
  RightCutaway = 2u,     // Opens anterior right lung while keeping intact left lung + cardiac notch
  AirwayOnly = 3u,       // Isolates larynx, C-ringed trachea, carina & complete 19-segment bronchial tree
};

struct RespiratoryOrganOptions {
  float respiration_phase_01 = 0.25f;  // [0, 1): 0.0 = end-expiratory FRC, 0.37 = peak inspiration
  float metabolic_mets = 1.2f;         // 1.0 (rest) .. 18.0 (peak aerobic exercise)
  float breath_effort_01 = 0.0f;       // 0.0 = quiet tidal breath, 1.0 = deep vital capacity maneuver
  float cardiac_output_l_min = 5.4f;   // Coupled pulmonary perfusion Q from Wave 1 cardiac state
  LungViewMode lung_mode = LungViewMode::Intact;
  bool include_larynx = true;
  bool include_bronchial_tree = true;
  bool include_diaphragm = true;
  bool include_parietal_pleura = false;
  bool enforce_thoracic_clearance = true;
  bool emit_audit_warnings = false;
};

struct RespiratoryOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t thoracic_clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::RespiratoryCycleState cycle{};
};

struct RespiratoryAnatomyReport {
  bool valid = false;
  float right_lung_volume_cm3 = 0.0f;
  float left_lung_volume_cm3 = 0.0f;
  float total_lung_volume_cm3 = 0.0f;
  float right_lung_fraction = 0.0f;          // Clinical normal: ~0.51 .. 0.58 (3 right lobes > 2 left lobes)
  float diaphragm_right_dome_y_m = 0.0f;
  float diaphragm_left_dome_y_m = 0.0f;
  float diaphragm_rl_delta_mm = 0.0f;        // Clinical normal: right dome higher than left (+8 .. +28 mm)
  float trachea_to_bronchi_gap_mm = 0.0f;    // Carina continuity (< 4 mm)
  float larynx_to_trachea_gap_mm = 0.0f;     // Cricotracheal junction continuity (< 6 mm)
  size_t heart_lung_overlap_verts = 0u;      // Cardiac impression clearance audit
};

/// Attaches Phase 4 Wave 2 Respiratory Organs (5 Lung Lobes, Larynx, C-Ringed Trachea, Carina,
/// 19-Segment Bronchial Tree, Asymmetric Thoracic Diaphragm, optional Parietal Pleura) onto `skel`.
[[nodiscard]] RespiratoryOrganBuildResult attach_respiratory_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RespiratoryOrganOptions& opt = {});

/// Audits that zero respiratory organ vertices intrude into Sternum, Ribs 1-12, Costal Cartilages, or Spine.
[[nodiscard]] OrganThoracicClearanceReport audit_respiratory_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits 5-lobe lung volumes, right>left asymmetry, diaphragm dome asymmetry, airway continuity,
/// and cardiac-impression clearance.
[[nodiscard]] RespiratoryAnatomyReport audit_respiratory_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 3: Hepatobiliary System (8 Couinaud Liver Segments, Falciform Ligament, Gallbladder,
//                 Extra-/Intrahepatic Biliary Tree, Portal Vein, 3 Hepatic Veins, Celiac/Hepatic/
//                 Splenic Arteries), Retroperitoneal Pancreas + Duct of Wirsung, and Spleen
// ================================================================================================

enum class HepatobiliaryViewMode : uint8_t {
  Intact = 0u,                // Full glossy liver + falciform ligament, gallbladder, pancreas, spleen & vessels
  LiverAnteriorCutaway = 1u,  // Opens anterior liver segments (IV/V/VIII) revealing intrahepatic portal triad & hepatic veins
  CouinaudSegments = 2u,      // Slightly separates all 8 Couinaud surgical territories (I-VIII) showcasing hepatic scissurae
  VascularBiliaryOnly = 3u,   // Isolates complete gallbladder, biliary tree, portal vein, hepatic veins, arteries & Wirsung duct
};

struct HepatobiliaryOrganOptions {
  float prandial_state_01 = 0.0f;       // 0.0 = fasting (gallbladder filled), 1.0 = peak postprandial CCK ejection
  float respiration_phase_01 = 0.20f;   // Synchronized with Wave 2 diaphragmatic craniocaudal excursion
  float breath_effort_01 = 0.0f;        // [0, 1] quiet tidal vs deep vital-capacity excursion
  float cardiac_output_l_min = 5.4f;    // Coupled CO from Wave 1 cardiac engine
  float portal_resistance_mult = 1.0f;  // 1.0 = healthy; >2.0 = cirrhotic portal hypertension (HABR active)
  HepatobiliaryViewMode view_mode = HepatobiliaryViewMode::Intact;
  bool include_liver = true;
  bool include_falciform_ligament = true;
  bool include_gallbladder_biliary = true;
  bool include_portal_hepatic_vessels = true;
  bool include_pancreas = true;
  bool include_spleen = true;
  bool abdominal_great_vessels_only = false;  // Isolates Abdominal Aorta & IVC for retroperitoneal/renal casts
  bool enforce_thoracoabdominal_clearance = true;
  bool emit_audit_warnings = false;
};

struct HepatobiliaryOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::HepatobiliaryState physio{};
};

struct HepatobiliaryAnatomyReport {
  bool valid = false;
  float liver_volume_cm3 = 0.0f;
  float gallbladder_volume_cm3 = 0.0f;
  float pancreas_volume_cm3 = 0.0f;
  float spleen_volume_cm3 = 0.0f;
  float liver_centroid_x_m = 0.0f;            // Clinical normal: right hypochondrium (X < -0.02 m)
  float spleen_centroid_x_m = 0.0f;           // Clinical normal: left hypochondrium (X > +0.05 m)
  float pancreas_span_x_mm = 0.0f;            // Crosses midline from right duodenal head to left splenic hilum
  float gallbladder_to_liver_gap_mm = 0.0f;   // Seated cleanly in cystic fossa (< 8 mm)
  float portal_to_liver_gap_mm = 0.0f;        // Porta hepatis continuity (< 6 mm)
  float bile_to_pancreas_gap_mm = 0.0f;       // Ampulla of Vater confluence (< 10 mm)
  size_t diaphragm_piercing_verts = 0u;       // Liver/Spleen vertices above live Thoracic Diaphragm underside (must be 0!)
};

/// Attaches Phase 4 Wave 3 Hepatobiliary System (8-Segment Liver, Falciform Ligament, Gallbladder,
/// Biliary Tree, Portal/Hepatic/Celiac Vessels), Pancreas + Duct of Wirsung, and Spleen onto `skel`.
[[nodiscard]] HepatobiliaryOrganBuildResult attach_hepatobiliary_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HepatobiliaryOrganOptions& opt = {});

/// Audits that zero hepatobiliary/pancreatic/splenic vertices intrude into Ribs 6-12, Costal Cartilages,
/// Sternum, or Thoracic/Lumbar Spine (T8-L5).
[[nodiscard]] OrganThoracicClearanceReport audit_hepatobiliary_thoracoabdominal_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits Liver/Gallbladder/Pancreas/Spleen volumes, laterality, porta hepatis & Ampulla of Vater continuity,
/// and sub-diaphragmatic dome clearance.
[[nodiscard]] HepatobiliaryAnatomyReport audit_hepatobiliary_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 4: Gastrointestinal Tract (Esophagus, Stomach w/ Internal Rugae, Duodenum C-Loop,
//                 Jejunum, Ileum, Cecum, Vermiform Appendix, Ascending/Transverse/Descending/
//                 Sigmoid Colon, Rectum, 3 Taeniae Coli, Mesentery & Mesenteric Vascular Arcades)
// ================================================================================================

enum class GastrointestinalViewMode : uint8_t {
  Intact = 0u,                  // Complete GI tract from cervical esophagus to pelvic rectum + 3 taeniae coli
  GastricDuodenalCutaway = 1u,  // Opens anterior stomach & duodenum revealing internal gastric rugae & Ampulla of Vater
  LowerGiColonFocus = 2u,       // Isolates cecum, appendix, colon, rectum, taeniae coli & transverse mesocolon
  MesentericVascularOnly = 3u,  // Isolates SMA, IMA, gastric, gastroepiploic, pancreaticoduodenal & colic vessels
};

struct GastrointestinalOrganOptions {
  float prandial_state_01 = 0.0f;       // 0.0 = fasting, 1.0 = full postprandial meal (distends stomach fundus/body!)
  float meal_volume_ml = -1.0f;         // <0 = auto from prandial_state_01
  float meal_fat_fraction_01 = 0.25f;   // [0, 1] dietary fat fraction (CCK/ileal brake)
  float time_since_meal_min = 35.0f;    // Postprandial elapsed minutes
  float peristalsis_phase_01 = 0.0f;    // [0, 1) live cyclic smooth-muscle peristalsis phase
  float vagal_tone_01 = 0.70f;          // Parasympathetic vs sympathetic autonomic drive
  float cardiac_output_l_min = 5.4f;    // Coupled CO from Wave 1 cardiac engine
  GastrointestinalViewMode view_mode = GastrointestinalViewMode::Intact;
  bool include_upper_gi = true;         // Esophagus, Stomach, Duodenum
  bool include_small_intestine = true;  // Jejunum + Ileum
  bool include_large_intestine = true;  // Cecum, Appendix, Ascending/Transverse/Descending/Sigmoid Colon, Rectum
  bool include_taeniae_coli = true;     // Taenia libera, Taenia mesocolica, Taenia omentalis
  bool include_mesentery = false;       // Visceral peritoneal mesentery fan & transverse mesocolon (opt-in!)
  bool include_gi_vessels = true;       // Gastric, pancreaticoduodenal, SMA & IMA arterial/venous arcades
  bool enforce_abdominopelvic_clearance = true;
  bool emit_audit_warnings = false;
};

struct GastrointestinalOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::GiPhysiologyState physio{};
};

struct GastrointestinalAnatomyReport {
  bool valid = false;
  float esophagus_volume_cm3 = 0.0f;
  float stomach_volume_cm3 = 0.0f;
  float duodenum_volume_cm3 = 0.0f;
  float small_intestine_volume_cm3 = 0.0f;
  float large_intestine_volume_cm3 = 0.0f;
  float rectum_volume_cm3 = 0.0f;
  float esophagus_to_stomach_gap_mm = 0.0f;      // Gastroesophageal cardia continuity (< 6 mm)
  float stomach_to_duodenum_gap_mm = 0.0f;       // Pyloric continuity (< 6 mm)
  float duodenum_to_small_bowel_gap_mm = 0.0f;   // Ligament of Treitz continuity (< 8 mm)
  float small_to_large_bowel_gap_mm = 0.0f;      // Ileocecal valve continuity (< 8 mm)
  float duodenum_to_pancreas_gap_mm = 0.0f;      // Pancreaticoduodenal C-loop hug (< 8 mm)
  float rectum_centroid_x_mm = 0.0f;             // Seated near pelvic midline (|x| < 25 mm)
  size_t diaphragm_piercing_verts = 0u;          // Stomach/Colon vertices piercing above live Diaphragm (must be 0!)
};

/// Attaches Phase 4 Wave 4 Gastrointestinal Tract (Esophagus, Stomach, Duodenum, Jejunum, Ileum,
/// Cecum, Appendix, Colon, Rectum, Taeniae Coli, optional Mesentery & Mesenteric Vessels) onto `skel`.
[[nodiscard]] GastrointestinalOrganBuildResult attach_gastrointestinal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const GastrointestinalOrganOptions& opt = {});

/// Audits that zero GI tract vertices intrude into Ribs, Sternum, Costal Cartilages, Spine (C2-L5),
/// Sacrum, Coccyx, Pelvis_L/R, or Pubic Symphysis.
[[nodiscard]] OrganThoracicClearanceReport audit_gastrointestinal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits GI regional volumes, full 5-junction luminal continuity chain, pancreaticoduodenal C-loop,
/// pelvic midline rectal seating, and sub-diaphragmatic clearance.
[[nodiscard]] GastrointestinalAnatomyReport audit_gastrointestinal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 5: Renal, Urinary & Adrenal System (Bilateral Kidneys w/ Coronal Cortex/Pyramids
//                 Cutaway, Adrenal Glands, Ureters w/ Built-In Renal Pelvis & Calyces, Distensible
//                 Urinary Bladder, Dimorphic Adult Urethra, Renal/Suprarenal & Common Iliac Vessels)
// ================================================================================================

enum class RenalViewMode : uint8_t {
  Intact = 0u,               // Intact retroperitoneal kidneys, adrenals, ureters, bladder, urethra & vessels
  RenalCoronalCutaway = 1u,  // Coronal half-section of both kidneys revealing cortex, Malpighi pyramids, Bertin columns & calyces
  UrinaryTractOnly = 2u,     // Isolates kidneys, ureters/pelvis/calyces, bladder & urethra (no vessels/adrenals)
  RenalVascularCast = 3u,    // Isolates renal arteries/veins, intrarenal segmental trees, suprarenal & common iliac vessels
};

struct RenalOrganOptions {
  float map_mmhg = 92.0f;               // Mean arterial pressure driving renal autoregulation & RAAS
  float cardiac_output_l_min = 5.4f;    // Coupled CO from Wave 1 cardiac engine
  float hydration_state_01 = 0.55f;     // [0, 1] hydration state driving ADH & urine osmolarity
  float bladder_fill_01 = 0.35f;        // [0, 1] live 3D superior-anterior bladder detrusor distension
  float respiration_phase_01 = 0.20f;   // Synchronized with Wave 2 diaphragmatic craniocaudal excursion
  float breath_effort_01 = 0.0f;        // [0, 1] quiet tidal vs deep vital capacity excursion
  float stress_sympathetic_01 = 0.15f;  // Sympathetic drive (renin, cortisol, renal arteriolar tone)
  RenalViewMode view_mode = RenalViewMode::Intact;
  bool include_kidneys = true;
  bool include_adrenals = true;
  bool include_ureters_bladder = true;  // Ureters w/ renal pelvis/calyces, Urinary Bladder & Urethra
  bool include_renal_vessels = true;    // Renal, intrarenal segmental, suprarenal & common iliac arteries/veins
  bool enforce_abdominopelvic_clearance = true;
  bool emit_audit_warnings = false;
};

struct RenalOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::RenalPhysiologyState physio{};
};

struct RenalAnatomyReport {
  bool valid = false;
  float left_kidney_volume_cm3 = 0.0f;
  float right_kidney_volume_cm3 = 0.0f;
  float adrenals_volume_cm3 = 0.0f;
  float bladder_volume_cm3 = 0.0f;
  float right_minus_left_kidney_y_mm = 0.0f;    // Clinical normal: Right kidney LOWER than Left (-32 .. -6 mm due to liver!)
  float kidney_to_adrenal_gap_mm = 0.0f;        // Suprarenal cap seating (< 6 mm)
  float kidney_to_ureter_gap_mm = 0.0f;         // Ureteropelvic junction & calyceal nesting (< 5 mm)
  float ureter_to_bladder_gap_mm = 0.0f;        // Ureterovesical trigone entry (< 8 mm)
  float bladder_to_urethra_gap_mm = 0.0f;       // Internal urethral orifice continuity (< 5 mm)
  float renal_vessel_to_great_vessel_gap_mm = 0.0f;  // Renal artery/vein <-> Abdominal Aorta/IVC continuity (< 8 mm)
  float bladder_anterior_to_rectum_mm = 0.0f;   // Bladder centroid Z - Rectum centroid Z (> +15 mm, strictly anterior!)
};

/// Attaches Phase 4 Wave 5 Renal, Urinary & Adrenal System (Kidneys, Adrenals, Ureters/Calices,
/// Urinary Bladder, Dimorphic Urethra, Renal/Suprarenal & Common Iliac Vessels) onto `skel`.
[[nodiscard]] RenalOrganBuildResult attach_renal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RenalOrganOptions& opt = {});

/// Audits that zero renal/urinary/adrenal vertices intrude into Ribs 11-12, T11-L5, Sacrum, Coccyx,
/// Pelvis_L/R, or Pubic Symphysis.
[[nodiscard]] OrganThoracicClearanceReport audit_renal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits bilateral kidney volumes, right-lower-than-left hepatic asymmetry, adrenal/ureter/bladder/urethra
/// and renal-vessel continuities, and retropubic anterior-to-rectum bladder seating.
[[nodiscard]] RenalAnatomyReport audit_renal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 6: Central Nervous System (Cerebral Hemispheres w/ Gyri/Sulci, Corpus Callosum,
//                 Cerebral White Matter & Internal Capsule, Ventricular System, Choroid Plexus,
//                 Thalamus/Hypothalamus, Basal Ganglia, Hippocampus/Amygdala, Bilateral Cerebellum
//                 w/ Mid-Sagittal Arbor Vitae, Brainstem, Pituitary/Pineal, Optic Apparatus,
//                 Circle of Willis, Bilateral Tentorium Cerebelli, & Full C1-L2 Spinal Cord +
//                 Conus Medullaris + Cauda Equina)
// ================================================================================================

enum class CnsViewMode : uint8_t {
  Intact = 0u,                  // Complete intact bilateral cerebrum, cerebellum, brainstem, vessels & spinal cord
  MidSagittalCutaway = 1u,      // Splits right hemisphere & right cerebellum to reveal Corpus Callosum, Ventricles, Thalamus & Arbor Vitae!
  VentriclesAndDeepNuclei = 2u, // Isolates CSF ventricles, choroid plexus, corpus callosum, basal ganglia, thalamus, limbic & brainstem
  CerebralVascularCast = 3u,    // Isolates Circle of Willis, Basilar/Vertebral/ACA/MCA/PCA arterial tree over brainstem & optic nerves
};

struct CnsOrganOptions {
  float map_mmhg = 92.0f;               // Mean arterial pressure driving Lassen CBF autoregulation
  float paco2_mmhg = 40.0f;             // Arterial CO2 tension (cerebrovascular reactivity)
  float cardiac_output_l_min = 5.4f;    // Coupled systemic cardiac output from Wave 1
  float cardiac_phase_01 = 0.25f;       // [0, 1) cardiac cycle phase driving CSF aqueduct pulsation
  float cognitive_load_01 = 0.25f;      // [0, 1] resting wakefulness vs cognitive activation
  float intracranial_mass_ml = 0.0f;    // Optional Monro-Kellie space-occupying mass volume (mL)
  CnsViewMode view_mode = CnsViewMode::Intact;
  bool include_cerebrum = true;
  bool include_deep_and_ventricles = true;
  bool include_cerebellum_brainstem = true;
  bool include_circle_of_willis = true;
  bool include_tentorium_dura = false;  // Optional fibrous Tentorium Cerebelli (opt-in so intact/sagittal stays crisp)
  bool include_spinal_cord = true;      // Procedural live C1-L2 Spinal Cord + Conus Medullaris + Filum Terminale + Cauda Equina
  bool enforce_endocranial_clearance = true;
  bool emit_audit_warnings = false;
};

struct CnsOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::CnsPhysiologyState physio{};
};

struct CnsAnatomyReport {
  bool valid = false;
  float cerebrum_volume_cm3 = 0.0f;
  float cerebellum_volume_cm3 = 0.0f;
  float brainstem_volume_cm3 = 0.0f;
  float ventricles_volume_cm3 = 0.0f;
  float spinal_cord_length_mm = 0.0f;
  float cerebrum_to_cerebellum_gap_mm = 0.0f;
  float cerebellum_to_brainstem_gap_mm = 0.0f;
  float brainstem_to_spinal_cord_gap_mm = 0.0f;  // Foramen magnum continuity (< 6 mm)
  float circle_of_willis_to_brainstem_gap_mm = 0.0f;
  float midline_symmetry_mm = 0.0f;              // |brain centroid X| (< 5 mm)
  size_t outer_skull_protruding_verts = 0u;      // Must be 0!
};

/// Attaches Phase 4 Wave 6 Central Nervous System (Brain, Ventricles, Deep Nuclei, Cerebellum,
/// Brainstem, Circle of Willis, Optional Tentorium, & Live C1-L2 Spinal Cord + Cauda Equina) onto `skel`.
[[nodiscard]] CnsOrganBuildResult attach_cns_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CnsOrganOptions& opt = {});

/// Audits that zero intracranial CNS vertices protrude outside the outer cranial table (`Head`)
/// and zero spinal cord vertices penetrate vertebral arches (`C1-L5`).
[[nodiscard]] OrganThoracicClearanceReport audit_cns_endocranial_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.5f,
    bool emit_stderr_warnings = false);

/// Audits bilateral brain volumes, midline symmetry, brainstem-to-spinal-cord foramen magnum continuity,
/// spinal cord conus medullaris length, and zero skull-table protrusion.
[[nodiscard]] CnsAnatomyReport audit_cns_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 7: Endocrine & Internal Reproductive Systems (Butterfly Thyroid Gland w/ Isthmus &
//                 Pyramidal Lobe, 4 Posterior Parathyroids, Inferior Thyroid Arteries, Age-Involuting
//                 Bilobed Thymus; plus FULL-edition Dimorphic Internal Pelvic Reproductive Organs:
//                 Female Anteverted Uterus/Cervix, Fallopian Tubes w/ Fimbriae & Almond Ovaries;
//                 Male Prostate w/ Berry BPH curve, Seminal Vesicles & Pelvic Vas Deferens)
// ================================================================================================

enum class EndocrineViewMode : uint8_t {
  Intact = 0u,                 // Full endocrine glands + (in FULL edition) internal dimorphic pelvic reproductive organs
  EndocrineOnly = 1u,          // Isolates Thyroid, 4 Parathyroids, Inferior Thyroid Arteries & Thymus
  ReproductiveOnly = 2u,       // Isolates internal pelvic reproductive anatomy (FULL edition; empty in CENSORED)
  PelvicSagittalCutaway = 3u,  // Mid-sagittal hemisection of Uterus/Endometrium or Prostate/Urethra
};

struct EndocrineReproductiveOptions {
  float menstrual_cycle_day = 14.0f;    // [1..28] pre-menopausal female HPG hormone cycle day
  float stress_cortisol_01 = 0.15f;     // [0..1] HPA axis stress drive
  float iodine_sufficiency_01 = 1.0f;   // [0..1] dietary iodine status (modulates thyroid volume)
  EndocrineViewMode view_mode = EndocrineViewMode::Intact;
  bool include_thyroid_parathyroids = true;
  bool include_thymus = true;
  bool include_reproductive = true;     // Honored in FULL edition; strictly disabled in CENSORED edition
  bool preserve_morph_topology = false; // True in exporter so Female/Male/Age82 share 100% fixed morph=1, rig=1 topology
  bool enforce_bone_clearance = true;
  bool emit_audit_warnings = false;
};

struct EndocrineReproductiveBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::EndocrineReproductiveState physio{};
};

struct EndocrineReproductiveAnatomyReport {
  bool valid = false;
  float thyroid_volume_cm3 = 0.0f;
  float thymus_volume_cm3 = 0.0f;
  float uterus_volume_cm3 = 0.0f;          // Female FULL edition
  float ovaries_volume_cm3 = 0.0f;         // Female FULL edition
  float prostate_volume_cm3 = 0.0f;        // Male FULL edition
  float seminal_vesicles_volume_cm3 = 0.0f;// Male FULL edition (pelvic SV + ampullae)
  float testes_volume_cm3 = 0.0f;          // Male FULL edition (bilateral testes + epididymides)
  float thyroid_midline_err_mm = 0.0f;     // |thyroid X| (< 5 mm)
  float thyroid_to_trachea_gap_mm = 0.0f;  // Tightly hugging trachea (< 6 mm when trachea present)
  float uterus_between_bladder_rectum_ok = 0.0f; // 1.0 if strictly posterior to bladder & anterior to rectum
  float prostate_inferior_to_bladder_ok = 0.0f;  // 1.0 if strictly seated below bladder neck
  // Clinical pelvimetric guards (anti-prolapse & true 3-compartment sagittal ordering!)
  float uterus_retropubic_clearance_mm = 0.0f;   // symphysis posterior Z - uterus anterior max Z (> +2 mm)
  float uterus_fundus_above_symphysis_mm = 0.0f; // uterus fundus max Y - symphysis superior Y (>= +40 mm)
  float uterus_posterior_to_bladder_mm = 0.0f;   // bladder centroid Z - uterus centroid Z (>= +10 mm)
  float uterus_anterior_to_rectum_mm = 0.0f;     // uterus centroid Z - rectum centroid Z (>= +18 mm)
  float prostate_retropubic_clearance_mm = 0.0f; // symphysis posterior Z - prostate anterior max Z (>= +6 mm)
};

/// Attaches Phase 4 Wave 7 Endocrine & Internal Reproductive Systems onto `skel`.
[[nodiscard]] EndocrineReproductiveBuildResult attach_endocrine_reproductive_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const EndocrineReproductiveOptions& opt = {});

/// Audits that zero Wave 7 endocrine/reproductive vertices penetrate cervical/thoracic spine,
/// sternum, ribs, sacrum, coccyx, pelvis, or pubic symphysis.
[[nodiscard]] OrganThoracicClearanceReport audit_endocrine_reproductive_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.5f,
    bool emit_stderr_warnings = false);

/// Audits Thyroid/Thymus volumes & age involution, tracheal hugging, and (in FULL edition)
/// dimorphic pelvic reproductive volumes, positioning, and menopausal/BPH trajectories.
[[nodiscard]] EndocrineReproductiveAnatomyReport audit_endocrine_reproductive_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

// ================================================================================================
// Phase 4 Wave 8: Complete Lymphatic System & Deep Pirogoff Venous Confluence
//                 (Cisterna Chyli at L1-L2, Beaded/Valved 42 cm Thoracic Duct arching into Left
//                 Venous Angle, Right Lymphatic Duct into Right Venous Angle, 74 Encapsulated
//                 Bean-Shaped Lymph Nodes across 7 Bilateral Regional Chains [Cervical, Axillary,
//                 Mediastinal/Hilar, Para-Aortic, Mesenteric, Iliac, Inguinal], & BP3D MRI
//                 Internal Jugular + Subclavian Venous Angle Confluence)
// ================================================================================================

enum class LymphaticViewMode : uint8_t {
  Intact = 0u,              // Complete lymphatic tree (Cisterna Chyli, Thoracic/Right Ducts, 7 node chains + Pirogoff veins)
  LymphaticOnly = 1u,       // Isolates pure beaded lymphatic vessels, Cisterna Chyli & 74 regional lymph nodes (no veins)
  ThoracicDuctFocus = 2u,   // Focuses Cisterna Chyli, Thoracic Duct, Right Lymphatic Duct, Mediastinal/Cervical chains & Pirogoff veins
};

struct LymphaticOrganOptions {
  float map_mmhg = 92.0f;
  float central_venous_pressure_mmhg = 4.0f;
  float prandial_state_01 = 0.0f;       // [0..1] fasting vs postprandial milky chyle surge
  float meal_fat_fraction_01 = 0.25f;
  float exercise_mets = 1.2f;
  float immune_activation_01 = 0.0f;    // [0..1] reactive regional nodal enlargement
  LymphaticViewMode view_mode = LymphaticViewMode::Intact;
  bool include_venous_angles = true;    // BP3D MRI Internal Jugular & Subclavian venous angles
  bool enforce_bone_clearance = true;
  bool emit_audit_warnings = false;
};

struct LymphaticOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t lymph_nodes_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::LymphaticPhysiologyState physio{};
};

struct LymphaticAnatomyReport {
  bool valid = false;
  float thoracic_duct_length_mm = 0.0f;            // Clinical adult normal: 360 - 460 mm
  float cisterna_chyli_y_m = 0.0f;                 // Retroperitoneal L1-L2 level
  float thoracic_duct_to_left_venous_gap_mm = 0.0f;// Direct drainage into Left Pirogoff Venous Angle (< 8 mm)
  float right_duct_to_right_venous_gap_mm = 0.0f;  // Direct drainage into Right Pirogoff Venous Angle (< 8 mm)
  float lymphatic_vessel_volume_cm3 = 0.0f;
  float lymph_node_volume_cm3 = 0.0f;
  size_t regional_node_chains_present = 0u;        // All 7 clinical chains
};

/// Attaches Phase 4 Wave 8 Complete Lymphatic System & Pirogoff Venous Angles onto `skel` (`morph=1, rig=1`).
[[nodiscard]] LymphaticOrganBuildResult attach_lymphatic_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LymphaticOrganOptions& opt = {});

/// Audits that zero Wave 8 lymphatic or venous-angle vertices penetrate ribs, sternum, clavicles,
/// scapulae, spine, pelvis, sacrum, humeri, or femora.
[[nodiscard]] OrganThoracicClearanceReport audit_lymphatic_bone_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.5f,
    bool emit_stderr_warnings = false);

/// Audits Thoracic Duct length, Cisterna Chyli L1-L2 seating, bilateral Pirogoff Venous Angle
/// drainage continuity, and all 7 regional lymph node chains.
[[nodiscard]] LymphaticAnatomyReport audit_lymphatic_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

}  // namespace bs::anatomy
