// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 2 (v111) Parametric Photorealistic Head, Face (SSM + FACS Action Units) &
 * Clean-Room Gullstrand Physical Eyeball System (`bs_anatomy`, C++26, adults 18-95y).
 *
 * Synthesizes 3 seamless, individually pickable, morph-invariant (`morph=1, rig=1`) craniofacial
 * meshes registered onto OpenSkeleton CT cranium + De Greef (2006) soft-tissue thicknesses:
 *   1. `Skin_HeadFace`         (High-res 1-level Catmull-Clark head, ears, eyelids, nostrils,
 *                               vermilion `LipMucosa`, and seamless neck collar welding 1:1
 *                               into `Skin_IntegumentTorso`!)
 *   2. `Eyes_GullstrandGlobes` (Bilateral clean-room Gullstrand 1911 optical eyeballs: convex
 *                               cornea dome [R=7.8 mm, IOR=1.376], recessed concave iris disc
 *                               [depth=3.1 mm], pupil aperture, scleral globe, caruncle & wet
 *                               lower-lid lacrimal tear meniscus!)
 *
 * Includes:
 *   - 20 orthogonal `FacialIdentityParams` morph axes (jaw width/angle, cheekbone height/width,
 *     nose bridge/width/length/tip, eye aperture/tilt/epicanthus/depth, brow ridge, lip fullness,
 *     ear scale, facial length/width, age malar descent & nasolabial depth).
 *   - 14 physical `FacialExpressionFacs` Action Units (`AU1/2/4/6/7/12L/12R/14/15/25/26`, blink,
 *     gaze yaw/pitch) driven by artist-painted MakeHuman CC0 facial weights (`BFAC0001`).
 *   - Curated facial identity + resting expression presets for all 12 adult Baunatal characters!
 *   - GPU iris & facial zone uniforms (`EyeIrisShaderUniforms`, `FaceSkinShaderUniforms`).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/auricle_ear_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/nasal_cavity_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

namespace bs::anatomy {

/// 20 orthogonal parametric craniofacial identity axes (0.0 = neutral adult baseline, [-1..+1]).
struct FacialIdentityParams {
  float face_width = 0.0f;           // Overall bizygomatic & cranial width
  float face_length = 0.0f;          // Vertical facial height (nasion-menton)
  float jaw_width = 0.0f;            // Bigonial mandibular width (+ = square/broad jaw)
  float jaw_angle = 0.0f;            // Mandibular angle sharpness & definition
  float chin_projection = 0.0f;      // Mental protuberance anterior-inferior projection
  float cheekbone_height = 0.0f;     // Zygomatic prominence elevation (high vs low)
  float cheekbone_width = 0.0f;      // Lateral malar prominence
  float brow_ridge = 0.0f;           // Supraorbital arch prominence
  float eye_size = 0.0f;             // Palpebral fissure aperture height/width
  float eye_tilt = 0.0f;             // Lateral canthal tilt (+ = almond/upward tilt)
  float eye_depth = 0.0f;            // Orbital recess (+ = deep-set eyes, e.g. Dr. Engelhardt)
  float epicanthus_fold = 0.0f;      // [0..1] medial epicanthic fold / almond contour (EDAR coupled)
  float nose_bridge_height = 0.0f;   // Nasion & dorsal nasal bridge prominence (PAX3 coupled)
  float nose_width = 0.0f;           // Alar base width
  float nose_length = 0.0f;          // Vertical nasal length
  float nose_tip_tilt = 0.0f;        // Nasolabial tip angle (+ = upturned, - = aquiline/down)
  float upper_lip_fullness = 0.0f;   // Superior vermilion cushion fullness
  float lower_lip_fullness = 0.0f;   // Inferior vermilion cushion fullness
  float mouth_width = 0.0f;          // Intercommissural oral width
  float ear_projection = 0.0f;       // Auricular lateral flare / size
};

/// 14 physical FACS Action Units + blink & gaze controls (0.0 = calm neutral).
struct FacialExpressionFacs {
  float au1_inner_brow_raise = 0.0f;  // [0..1] Frontalis pars medialis
  float au2_outer_brow_raise = 0.0f;  // [0..1] Frontalis pars lateralis
  float au4_brow_lowerer = 0.0f;      // [0..1] Corrugator supercilii / procerus (furrowed brow)
  float au6_cheek_raiser = 0.0f;      // [0..1] Orbicularis oculi pars orbitalis (Duchenne smile + crow's feet)
  float au7_lid_tightener = 0.0f;     // [0..1] Orbicularis oculi pars palpebralis (squint)
  float au12_smile_l = 0.0f;          // [0..1] Left zygomaticus major lip-corner pull
  float au12_smile_r = 0.0f;          // [0..1] Right zygomaticus major (asymmetric smirk when != L!)
  float au14_dimpler = 0.0f;          // [0..1] Buccinator corner tighten / subtle smirk
  float au15_frown = 0.0f;            // [0..1] Depressor anguli oris
  float au25_lips_part = 0.0f;        // [0..1] Gentle separation of upper/lower vermilion lips
  float au26_jaw_drop = 0.0f;         // [0..1] Mandible rotational opening (revealing 32 teeth!)
  float blink_l = 0.0f;               // [0..1] Left upper eyelid closure
  float blink_r = 0.0f;               // [0..1] Right upper eyelid closure
  float gaze_yaw_deg = 0.0f;          // [-25..+25] horizontal eye gaze (+ = anatomical Left)
  float gaze_pitch_deg = 0.0f;        // [-18..+18] vertical eye gaze (+ = up)
  float vergence_dist_m = 1.35f;      // Phase H4 binocular fixation distance in meters (0.68 m macro -> 2.63 deg/eye!)
};

/// GPU-ready clean-room Gullstrand physical iris & facial micro-detail shader uniforms.
struct FaceEyeShaderUniforms {
  // uIrisColor: (stroma_r, stroma_g, stroma_b, iris_melanin_01)
  std::array<float, 4> iris_color{0.16f, 0.42f, 0.68f, 0.06f};
  // uIrisParams: (pupil_radius_01, limbus_darkness, collarette_amber, tear_wetness_01)
  std::array<float, 4> iris_params{0.28f, 0.78f, 0.25f, 0.85f};
  // uPupilState: Stage 4.11 (pupil_r_left [0.118..0.755], pupil_r_right, furrow_relief_01, fundus_reflex_01)
  std::array<float, 4> pupil_state{0.28f, 0.28f, 0.35f, 0.0f};
  // uFaceMarks:  (eyebrow_scar_01, cheek_burn_scar_01, wrinkle_age_01, facial_smile_01)
  std::array<float, 4> face_marks{0.0f, 0.0f, 0.05f, 0.0f};
};

struct FaceHeadBuildOptions {
  bool include_head_skin = true;
  bool include_gullstrand_eyes = true;
  bool include_oral_cavity = false;  // Optional internal pink gingiva + sculpted tongue for open-mouth/smile FACS
  bool enforce_bone_clearance = true; // Pushes facial skin outward over raw CT Head/Jaw when rendering skin+bones together; disable on opaque living portraits!
  bool suppress_legacy_face_pads_and_eyes = true;  // Hides yellow Adipose_FacialPads & old Stage 3.3 eyeballs
  bool use_preset_identity = true;  // Auto-loads curated FacialIdentityParams for CharacterGenotypePreset
  FacialIdentityParams identity_override{};
  FacialExpressionFacs facs{};
  bool override_facs = false;       // When false, uses character's natural resting expression
  float pupil_dilation_01 = 0.28f;    // [0.118..0.755] Left (or bilateral) relative pupil radius (1.35..8.60 mm)
  float pupil_dilation_r_01 = -1.0f;  // <0 mirrors Left; >=0 sets independent Right pupil (clinical anisocoria!)
  float pupil_furrow_relief_01 = 0.45f;
  float pupil_fundus_reflex_01 = 0.0f;
  // Stage 4.31 Living-body clinical craniofacial phenotypes (0 = healthy baseline, strictly morph=1!)
  float graves_exophthalmos_01 = 0.0f;  // Bilateral ocular proptosis (+3.8 mm) + Dalrymple upper-lid retraction
  float cushing_moon_face_01 = 0.0f;    // Rounded buccal/malar cheek & submental moon-facies fullness
  float parkinson_hypomimia_01 = 0.0f;  // Masked expressionless facies (dampened smile/brow + wide stare)
  AuricleBuildOptions auricle{};      // Stage 4.13 SOTA external ear anatomy & GWAS genetic biodiversity!
  NasalBuildOptions nasal{};          // Stage 4.14 SOTA internal nasal cavity, sinuses, vibrissae & 14-axis biodiversity!
};

struct FaceHeadBuildResult {
  FaceEyeShaderUniforms shader{};
  FaceAtlasLandmarks live_landmarks{};
  AuricleBiodiversityParams resolved_auricle{};
  AuricleMorphometryReport auricle_report{};
  NasalBiodiversityParams resolved_nasal{};
  NasalMorphometryReport nasal_report{};
  size_t layers_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  bool used_face_atlas = false;
};

struct FaceHeadAuditReport {
  bool valid = false;
  size_t face_vertices = 0u;
  size_t eye_vertices = 0u;
  size_t non_finite_verts = 0u;
  float interpupillary_dist_mm = 0.0f;
  float min_eyelid_cornea_clearance_mm = 0.0f;
  float neck_seam_max_gap_mm = 0.0f;
};

/// Returns the curated craniofacial identity & resting expression for any of the 18 adult presets.
[[nodiscard]] FacialIdentityParams make_character_facial_identity(
    CharacterGenotypePreset preset, FacialExpressionFacs* out_resting_facs = nullptr) noexcept;

/// Parses a named FACS expression preset ("neutral", "smile", "duchenne", "smirk", "frown", "squint", "open_mouth").
[[nodiscard]] bool parse_facial_expression_preset(
    std::string_view name, FacialExpressionFacs& out_facs) noexcept;

/// Attaches Stage 2 `Skin_HeadFace` + clean-room `Eyes_GullstrandGlobes` onto `skel` (`morph=1, rig=1`).
[[nodiscard]] FaceHeadBuildResult attach_face_head_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const FaceHeadBuildOptions& opt = {});

/// Audits craniofacial mesh finiteness, IPD, eyelid-to-cornea clearance, and neck seam alignment.
[[nodiscard]] FaceHeadAuditReport audit_face_head_anatomy(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
