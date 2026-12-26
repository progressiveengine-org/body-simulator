// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.16 (v123) SOTA Pharynx, Larynx, Dynamic Vocal Folds (`Plicae vocales`) &
 * Upper Aerodigestive Continuum (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Connects Stage 4.14 (Nasal Cavity), Stage 4.9 (Oral Cavity & Tongue), and Phase 4.2
 * (Tracheobronchial Tree) into one anatomically continuous, physiologically active tract:
 *   - Titze (1989, JASA; 2000, Principles of Voice Production) — sexually dimorphic vocal
 *     fold length (17-21 mm M vs 11-14.5 mm F), modal & falsetto F0 biomechanics, cricothyroid
 *     elongation (+16-20%) & geriatric presbyphonia bowing (65-95y).
 *   - Gray's Anatomy (42nd Ed.) — nasopharynx (Torus tubarius, Eustachian orifices, adenoid),
 *     oropharynx (tonsillar pillars, Brodsky 0-4 palatine tonsils, valleculae), 9-cartilage
 *     laryngeal skeleton (dimorphic 90/120 deg thyroid / Adam's apple, signet cricoid,
 *     rotating arytenoids/corniculates, retroflexing elastic epiglottis), pearlescent true
 *     vocal ligaments, false vestibular folds, Morgagni ventricles & intrinsic laryngeal muscles.
 *   - Clinical pathology coupling: bilateral singer's nodules (anterior-middle 1/3 junction),
 *     GERD posterior laryngitis, COPD Reinke's edema, unilateral RLN vocal fold paralysis & OSA tonsils.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::anatomy {

/// 6 dynamic physiological states of the human glottis, arytenoids & epiglottis.
enum class LarynxGlotticState : uint8_t {
  QuietBreathing = 0u,        // Intermediate V-shaped respiratory glottis (~95 mm^2)
  DeepInspiration = 1u,       // Maximal PCA abduction, wide diamond glottis (~165 mm^2)
  PhonationModal = 2u,        // Adducted midline vibrating true vocal folds (~115 Hz M / ~215 Hz F)
  FalsettoHighPitch = 3u,     // Cricothyroid tilt elongating & thinning vocal ligaments (+18% length!)
  Whisper = 4u,               // Anterior membranous folds adducted + open posterior whisper triangle
  SwallowingProtective = 5u,  // Epiglottis retroflexed 76 deg over inlet + sphincteric fold seal (0 mm^2)
};

/// Clinical & age-coupled laryngopharyngeal pathology parameters.
struct LarynxClinicalParams {
  float vocal_nodules_01 = 0.0f;         // [0..1] bilateral singer's nodules at anterior-middle 1/3 junction
  float reinke_edema_01 = 0.0f;          // [0..1] diffuse bilateral polypoid fold swelling (COPD/smoking coupled)
  float laryngitis_gerd_01 = 0.0f;       // [0..1] posterior glottic / interarytenoid erythema (GERD coupled)
  float rln_paralysis_l_01 = 0.0f;       // [0..1] unilateral Left RLN palsy (Left fold fixed paramedian!)
  float tonsillar_hypertrophy_01 = 0.0f; // [0..1] Brodsky Grade 1-4 palatine tonsil enlargement (OSA coupled)
  float presbyphonia_bowing_01 = 0.0f;   // [0..1] geriatric (65-95y) vocalis atrophy & spindle glottic chink
};

/// Quantitative aerodynamic, acoustic & morphometric laryngeal telemetry.
struct LarynxPhysiologyState {
  float vocal_fold_length_mm = 15.0f;    // Membranous + cartilaginous fold length (11-22 mm)
  float thyroid_angle_deg = 120.0f;      // 90 deg sharp male Adam's apple vs 120 deg female arch
  float glottic_aperture_mm = 9.0f;      // Posterior inter-vocal-process abduction gap (mm)
  float glottic_area_mm2 = 90.0f;        // Open cross-sectional glottic airway area (mm^2)
  float epiglottis_tilt_deg = 14.0f;     // 14 deg upright breathing -> 76 deg swallowing seal
  float fundamental_freq_hz = 0.0f;      // Acoustic F0 during phonation (0 Hz when silent/breathing)
  float arytenoid_abduction_l_01 = 0.55f;
  float arytenoid_abduction_r_01 = 0.55f;
  uint8_t brodsky_tonsil_grade = 1u;     // 0..4 clinical Brodsky palatine tonsil grade
};

/// Quantitative geometric & validation audit report for Stage 4.16 meshes.
struct PharynxLarynxReport {
  LarynxPhysiologyState physio{};
  LarynxClinicalParams resolved_clinical{};
  size_t framework_triangles = 0u;       // Thyroid, cricoid, arytenoids, corniculates, epiglottis, tracheal rings
  size_t mucosa_tonsil_triangles = 0u;   // Nasopharynx/Torus tubarius/Eustachian, adenoid, palatine tonsils & pillars
  size_t vocal_fold_triangles = 0u;      // Pearlescent true vocal ligaments, false folds, nodules & edema
  size_t muscle_triangles = 0u;          // Intrinsic laryngeal muscles (PCA/LCA/CT/TA/IA) + pharyngeal constrictors
  size_t layers_built = 0u;
  size_t non_finite_verts = 0u;
  bool valid = false;
};

struct PharynxLarynxBuildOptions {
  LarynxGlotticState state = LarynxGlotticState::QuietBreathing;
  LarynxClinicalParams clinical{};
  bool include_naso_oropharynx = true;   // Torus tubarius, Eustachian orifices, adenoid, palatine tonsils & pillars
  bool include_cartilage_framework = true; // Dimorphic thyroid, cricoid, arytenoids, epiglottis & upper trachea
  bool include_vocal_folds = true;       // Pearlescent true vocal cords, false folds & pathology lesions
  bool include_intrinsic_muscles = true; // PCA, LCA, CT, vocalis/TA, interarytenoid & pharyngeal constrictors
  bool posterior_laryngoscopy_cutaway = false; // Clips posterior pharyngeal wall to give direct endoscopic view of glottis!
  bool sagittal_cutaway_mode = false;    // Clips right half (`x < 0`) for textbook sagittal midline anatomy view!
  const physiology::SystemicDiseaseStack* disease_stack = nullptr;
};

/// Parses a CLI/UI glottic state slug:
/// `"breathing"` / `"quiet"`, `"inspiration"` / `"abduct"`, `"phonation"` / `"modal"`,
/// `"falsetto"`, `"whisper"`, `"swallow"` / `"swallowing"`.
[[nodiscard]] bool parse_larynx_glottic_state(
    std::string_view slug, LarynxGlotticState& out_state) noexcept;

/// Parses a clinical pathology preset slug:
/// `"healthy"`, `"nodules"`, `"reinke_edema"`, `"gerd_laryngitis"`, `"rln_paralysis"`, `"osa_tonsils"`.
[[nodiscard]] bool parse_larynx_pathology_preset(
    std::string_view slug, LarynxClinicalParams& out_clin) noexcept;

/// Evaluates sexually dimorphic, age-coupled & disease-coupled laryngeal biomechanics & acoustics.
[[nodiscard]] LarynxPhysiologyState evaluate_larynx_physiology(
    const BodyGenome& genome,
    LarynxGlotticState state,
    const LarynxClinicalParams& clin,
    const physiology::SystemicDiseaseStack* disease_stack = nullptr,
    LarynxClinicalParams* out_resolved_clin = nullptr) noexcept;

/// Attaches Stage 4.16 `Pharynx_LarynxFramework`, `Pharynx_MucosaTonsils`, `Larynx_VocalFoldsGlottis`
/// and `Larynx_IntrinsicMuscles` anchored directly onto live `Hyoid` / `C3-C6` / `Head` on `skel`!
[[nodiscard]] PharynxLarynxReport attach_pharynx_larynx_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const PharynxLarynxBuildOptions& opt = {});

}  // namespace bs::anatomy
