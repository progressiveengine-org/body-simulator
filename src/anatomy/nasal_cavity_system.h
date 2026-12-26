// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.14 (v122) SOTA Nasal Cavity Micro-Anatomy, Hyaline Cartilages, Erectile Turbinates,
 * Paranasal Sinuses, Vestibule Vibrissae & 14-Axis GWAS External Nasal Biodiversity
 * (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Grounded in peer-reviewed human nasal genetics, rhinology, anthropometry & clinical anatomy:
 *   - Adhikari et al. (2016, Nature Communications 7:11616) — GWAS of human nose morphology
 *     (`DCHS2` tip rotation/columella, `RUNX2` bridge breadth, `GLI3` & `PAX1` alar wing breadth,
 *     `PAX3` nasion/radix projection, `EDAR` nasal base contour).
 *   - Farkas et al. (1986, Anthropometry of the Head and Face) — leptorrhine (<70), mesorrhine
 *     (70-85), and platyrrhine (>85) adult nasal index & Goode tip projection ratio (0.50-0.68).
 *   - Edelstein (1996, Laryngoscope) & Rohrich et al. (2004, PRS) — geriatric (65-95y) scroll
 *     ligament laxity causing nasal tip ptosis (-10..-15 deg), dorsal pseudo-hump & elongation.
 *   - Eccles (1996, Acta Otolaryngol; 2021) — 2-4 hr alternating autonomic physiological nasal
 *     cycle (reciprocal Left/Right cavernous erectile swelling of inferior/middle turbinates).
 *   - Gray's Anatomy (42nd Ed.) — hyaline septal/upper-lateral/major-minor alar cartilages,
 *     Kiesselbach's plexus (Little's area anterior septal epistaxis anastomoses), golden-ochre
 *     `Regio olfactoria` + CN I `Fila olfactoria` + olfactory bulbs, 4 paired paranasal sinuses
 *     (frontal, maxillary w/ semilunar ostium, ethmoidal cells, sphenoidal) & nasal `vibrissae`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/face_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::anatomy {

/// Named external nasal biodiversity & clinical rhinology presets.
enum class NasalBiodiversityPreset : uint8_t {
  AutoFromCharacter = 0u,
  CanonicalBalanced = 1u,      // Balanced mesorrhine-leptorrhine adult baseline (~52 mm length, ~34 mm alar width)
  AquilineDorsalHump = 2u,     // Prominent rhinion dorsal hump, high narrow bridge, refined downward-rotated tip
  ConcaveUpturned = 3u,        // Smooth concave ski-slope dorsum, positive nasolabial rotation (+11 deg), slim tip
  PlatyrrhineBroad = 4u,       // Broad flared alae, horizontal oval nostrils, softer lower radix & fuller tip
  BifidBulbousTip = 5u,        // Distinct interdomal vertical cleft between divergent lower lateral crura + full tip
  DeviatedSeptumRhinitis = 6u, // Clinical C-shaped +3.8 mm septal deviation + boggy rhinitis + Kiesselbach + sinus fluid
  GeriatricSeniorPtosis = 7u,  // 65-95y scroll-ligament tip ptosis (-12 deg), dorsal pseudo-hump & silver male vibrissae
};

/// 14 orthogonal external morphological & genetic nasal biodiversity axes + internal physiology state.
struct NasalBiodiversityParams {
  // 14 external morphological GWAS/anthropometric axes
  float nasal_length = 0.0f;           // [-1..+1] vertical nasion-to-subnasale length
  float bridge_height = 0.0f;          // [-1..+1] anterior osseocartilaginous dorsum height (`PAX3`)
  float radix_depth = 0.0f;            // [-1..+1] -1 = shallow high Greek root, +1 = deeply indented nasion
  float dorsal_profile = 0.0f;         // [-1..+1] -1 = concave upturned, 0 = straight, +1 = convex aquiline hump
  float bridge_width = 0.0f;           // [-1..+1] narrow vs broad bony nasal pyramid (`RUNX2`)
  float tip_projection = 0.0f;         // [-1..+1] Goode anterior tip projection
  float tip_rotation_deg = 0.0f;       // [-18..+18] deg nasolabial tip rotation (`DCHS2`, - = ptosis/droop, + = upturned)
  float tip_width_bulbous = 0.0f;      // [-1..+1] sculpted narrow tip vs full rounded bulbous tip
  float tip_bifidity_01 = 0.0f;        // [0..1] subtle vertical interdomal cleft between L/R alar cartilage domes
  float alar_width = 0.0f;             // [-1..+1] narrow leptorrhine vs broad platyrrhine interalar width (`GLI3/PAX1`)
  float alar_flare = 0.0f;             // [-1..+1] lateral convex flaring & nostril aperture arch
  float columella_show = 0.0f;         // [-1..+1] retracted vs visibly hanging inferior columella
  float septal_deviation_mm = 0.0f;    // [-4.5..+4.5] mm C/S-shaped anterior septal cartilage & dorsum shift
  float nostril_asymmetry_01 = 0.0f;   // [-1..+1] organic subtle left-vs-right alar/nostril height asymmetry

  // Internal rhinology, erectile cycle, clinical & vestibule physiology
  float nasal_cycle_phase_01 = 0.25f;  // [0..1] 2-4 hr ultradian cycle (0.0 = Left engorged, 0.5 = Right engorged)
  float rhinitis_congestion_01 = 0.0f; // [0..1] allergic/infectious bilateral erectile turbinate hypertrophy & hyperemia
  float sinus_fluid_level_01 = 0.0f;   // [0..1] maxillary/frontal sinusitis mucosal edema & air-fluid meniscus level
  float epistaxis_hyperemia_01 = 0.15f;// [0..1] Kiesselbach's plexus (Little's area) arterial engorgement
  float rhinorrhea_01 = 0.0f;          // [0..1] watery mucus sheen inside vestibule / philtrum (coupled to crying/rhinitis!)
  float vibrissae_density_01 = 0.22f;  // [0..1] coarse protective vestibule nostril hairs (increases in mature males)
  float vibrissae_gray_01 = 0.0f;      // [0..1] senescent IRF4 graying of nasal vestibule hairs
};

/// Computed internal physiological telemetry for auditing & UI readouts.
struct NasalPhysiologyState {
  float turbinate_swelling_l_01 = 0.25f;  // [0..1] Left inferior/middle cavernous erectile engorgement
  float turbinate_swelling_r_01 = 0.25f;  // [0..1] Right inferior/middle cavernous erectile engorgement
  float airway_resistance_l_pa_s_l = 0.24f;  // Clinical rhinomanometry Pa/(L/s)
  float airway_resistance_r_pa_s_l = 0.24f;
  float maxillary_sinus_vol_ml = 13.5f;   // Per side (normative adult ~11-16 mL)
  float frontal_sinus_vol_ml = 4.2f;      // Per side (~3-7 mL)
  float sphenoid_sinus_vol_ml = 3.8f;     // Per side (~2.5-6 mL)
  float olfactory_area_cm2 = 2.5f;        // Bilateral `Regio olfactoria` roof area per side
};

/// Quantitative geometric & clinical audit telemetry of sculpted external + internal nasal anatomy.
struct NasalMorphometryReport {
  float nasal_length_mm = 0.0f;
  float alar_width_mm = 0.0f;
  float tip_projection_mm = 0.0f;
  float nasal_index_pct = 0.0f;         // (alar_width / nasal_length) * 100 (<70 lepto, 70-85 meso, >85 platy)
  float dorsal_hump_mm = 0.0f;          // Rhinion deviation from nasion-to-tip chord (+ convex, - concave)
  float tip_rotation_deg = 0.0f;
  NasalPhysiologyState physio{};
  size_t nose_vertices_sculpted = 0u;
  size_t vibrissae_strands_emitted = 0u;
  size_t cartilage_triangles = 0u;
  size_t mucosa_turbinate_triangles = 0u;
  size_t sinus_triangles = 0u;
  size_t olfactory_filaments_count = 0u;
  size_t kiesselbach_branches_count = 0u;
  size_t sinus_pairs_built = 0u;
  size_t non_finite_verts = 0u;
  bool has_cartilage_layer = false;
  bool has_mucosa_layer = false;
  bool has_sinus_layer = false;
  bool has_vibrissae_layer = false;
  bool valid = false;
};

struct NasalBuildOptions {
  NasalBiodiversityPreset preset = NasalBiodiversityPreset::AutoFromCharacter;
  bool override_params = false;
  NasalBiodiversityParams params_override{};
  bool include_vibrissae = true;           // Subtle protective nostril vestibule hairs (+ optional rhinorrhea sheen)
  bool include_hyaline_cartilages = false; // `Nasal_HyalineCartilages` (septum, upper lateral, major/minor alar)
  bool include_mucosa_turbinates = false;  // `Nasal_MucosaAndTurbinates` (erectile conchae, Kiesselbach, Regio olfactoria + CN I)
  bool include_paranasal_sinuses = false;  // `Nasal_ParanasalSinuses` (frontal, maxillary + ostium/fluid, ethmoid, sphenoid)
  bool sagittal_cutaway_mode = false;      // Exposes medial septal/lateral turbinate wall cleanly by clipping right side
  float crying_tear_intensity_01 = 0.0f;   // Stage 4.10 nasolacrimal coupling -> watery rhinorrhea & alar erythema
  const physiology::SystemicDiseaseStack* disease_stack = nullptr;
};

/// Parses a CLI/UI nasal preset slug:
/// `"auto"`, `"canonical"`, `"aquiline_hump"`, `"concave_upturned"`, `"platyrrhine_broad"`,
/// `"bifid_bulbous"`, `"deviated_rhinitis"`, `"geriatric_ptosis"`.
[[nodiscard]] bool parse_nasal_biodiversity_preset(
    std::string_view slug, NasalBiodiversityPreset& out_preset) noexcept;

/// Evaluates genetically & clinically grounded 14-axis nasal biodiversity + internal rhinology physiology
/// from `BodyGenome`, `HumanGenotype` (`PAX3`/`EDAR`/`SLC24A5`/`IRF4`), `SystemicDiseaseStack` & crying intensity!
[[nodiscard]] NasalBiodiversityParams evaluate_nasal_biodiversity(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    NasalBiodiversityPreset preset = NasalBiodiversityPreset::AutoFromCharacter,
    const physiology::SystemicDiseaseStack* disease_stack = nullptr,
    float crying_tear_intensity_01 = 0.0f) noexcept;

/// Computes physiological nasal cycle engorgement, rhinomanometry airway resistance & paranasal sinus volumes.
[[nodiscard]] NasalPhysiologyState evaluate_nasal_physiology(
    const BodyGenome& genome,
    const NasalBiodiversityParams& params) noexcept;

/// Sculpts all 14 external nasal biodiversity axes directly onto live `Skin_HeadFace` (`morph=1, rig=1`,
/// zero topology change!), updates `live_landmarks.nose_tip`, and recomputes crisp nasal normals & nostril AO.
[[nodiscard]] NasalMorphometryReport sculpt_nasal_biodiversity_on_face(
    ProceduralBoneMesh& face_mesh,
    const FaceAtlas& atlas,
    const BodyGenome& genome,
    const NasalBiodiversityParams& params,
    FaceAtlasLandmarks& live_landmarks);

/// Attaches Stage 4.14 `Nasal_VestibuleVibrissae` and optional deep internal dissection layers
/// (`Nasal_HyalineCartilages`, `Nasal_MucosaAndTurbinates`, `Nasal_ParanasalSinuses`) anchored onto live `skel`!
[[nodiscard]] NasalMorphometryReport attach_nasal_cavity_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const FaceAtlasLandmarks& live_landmarks,
    const NasalBiodiversityParams& params,
    const NasalBuildOptions& opt = {});

}  // namespace bs::anatomy
