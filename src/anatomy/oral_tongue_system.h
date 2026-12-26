// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.9 (v118) Sub-Millimeter SOTA Anatomical Tongue, Muscular Hydrostat & Oral Cavity System
 * (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Grounded in Gray's Anatomy (42nd Ed.), Standring, Terminologia Anatomica 2 (TA2), Kier & Smith
 * (1985) constant-volume muscular hydrostat mechanics, and Stone et al. (2018) human tongue biomechanics.
 *
 * Registers 1:1 onto live CT skull (`Head` styloid processes & hard palate), live mandible (`Jaw`
 * posterior mental spines / genial tubercles & mylohyoid line), live `Hyoid` bone (body & greater
 * cornu), and live 32-tooth dental arches (`UpperDentition16` + `LowerDentition16`), generating 4
 * pickable, morph-invariant (`morph=1, rig=1`) oral anatomy layers:
 *   1. `Oral_TongueBody`             — High-res 48x64 muscular-hydrostat tongue body with apex,
 *                                      median lingual sulcus, V-shaped `sulcus terminalis` +
 *                                      `foramen caecum`, 9 sculpted 3D `papillae vallatae` with moats,
 *                                      bilateral `papillae foliatae` ridges, 48 anterior `papillae
 *                                      fungiformes`, pharyngeal `folliculi linguales`, ventral
 *                                      `frenulum linguae`, `plicae fimbriatae`, and UV coordinates
 *                                      for filiform micro-velvet & blue deep lingual veins!
 *   2. `Oral_TongueIntrinsicMuscles` — All 4 paired intrinsic muscular-hydrostat muscles
 *                                      (`M. longitudinalis superior`, `M. longitudinalis inferior`,
 *                                      `M. transversus linguae`, `M. verticalis linguae`) + central
 *                                      fibrous `Septum linguae` with exact 3D octahedral fiber tangents!
 *   3. `Oral_TongueExtrinsicMuscles` — All 4 paired extrinsic tongue muscles anchored to live CT
 *                                      osteology (`M. genioglossus` fan from mental spines,
 *                                      `M. hyoglossus` from live `Hyoid`, `M. styloglossus` from
 *                                      temporal styloid base, `M. palatoglossus` pillars) +
 *                                      `M. geniohyoideus` & `M. mylohyoideus` oral diaphragm sling!
 *   4. `Oral_PalateGingivaUvula`     — Live-tooth-registered scalloped maxillary & mandibular
 *                                      attached gingiva, hard palate vault with 5 pairs of 3D
 *                                      `rugae palatinae`, incisive papilla & palatine raphe, soft
 *                                      palate (`velum palatinum`), teardropped `uvula palatina`,
 *                                      bilateral tonsillar arches (`arcus palatoglossus/pharyngeus`),
 *                                      oral floor mucosa, sublingual caruncles & lobulated sublingual
 *                                      salivary glands (`SalivaryGlandParenchyma` 204)!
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

/// Constant-volume Kier & Smith (1985) muscular hydrostat tongue articulation controls.
struct TongueArticulationParams {
  float protrusion_01 = 0.0f;           // [-0.35..+1.0] anterior protrusion past lower incisors
  float tip_elevation_01 = 0.0f;        // [-1.0..+1.0] + elevates apex toward hard palate (shows frenulum/veins); - curls down
  float dorsum_arch_01 = 0.0f;          // [-1.0..+1.0] + velar dorsal arching (/k,g/); - anterior flattening
  float lateral_deviation_01 = 0.0f;    // [-1.0..+1.0] + anatomical Left sweep, - Right sweep (or CN XII palsy)
  float longitudinal_groove_01 = 0.0f;  // [0..1] central median troughing / tongue-rolling
  float jaw_open_01 = 0.0f;             // [0..1] synchronized mandibular opening (AU26 coupling)
};

/// Clinical lingual & oral mucosal state (hydration, coating, glossitis, fissuring, cyanosis, macroglossia).
struct TongueClinicalState {
  float hydration_01 = 0.86f;           // [0..1] salivary gloss & moisture (low -> xerostomia dry cracking)
  float coating_01 = 0.14f;             // [0..1] filiform dorsal white-ivory keratin coating
  float geographic_tongue_01 = 0.0f;    // [0..1] benign migratory glossitis (erythematous islands + pale serpentine rims)
  float atrophic_glossitis_01 = 0.0f;   // [0..1] iron/B12 deficiency glazed beefy-red depapillated dorsum
  float fissured_tongue_01 = 0.0f;      // [0..1] lingua plicata deep branching dorsal fissures
  float cyanosis_01 = 0.0f;             // [0..1] central hypoxemic blue-violet ventral/marginal cast
  float macroglossia_01 = 0.0f;         // [0..1] diffuse lingual enlargement + lateral dental scalloping
};

/// GPU-ready uniforms for dedicated Tongue & Oral Cavity PBR materials (`201..204`).
struct OralTongueShaderUniforms {
  // uOralParams: (coating_01, geographic_01, atrophic_01, hydration_01)
  std::array<float, 4> oral_params{0.14f, 0.0f, 0.0f, 0.86f};
  // uOralParams2: (fissured_01, cyanosis_01, macroglossia_01, active_01)
  std::array<float, 4> oral_params2{0.0f, 0.0f, 0.0f, 1.0f};
};

/// Live CT anatomical oral landmarks harvested directly from `ProceduralSkeleton`.
struct OralCavityLandmarks {
  std::array<float, 3> mouth_ctr{0.0f, 0.618f, 0.095f};
  std::array<float, 3> tmj_pivot{0.0f, 0.668f, 0.008f};
  std::array<float, 3> genial_tubercle{0.0f, 0.592f, 0.072f};  // Mandibular mental spine (M. genioglossus origin!)
  std::array<float, 3> hyoid_body{0.0f, 0.548f, 0.020f};       // Live Os hyoideum body
  std::array<float, 3> hyoid_cornu_l{0.021f, 0.556f, 0.002f};  // Left greater cornu (M. hyoglossus origin!)
  std::array<float, 3> hyoid_cornu_r{-0.021f, 0.556f, 0.002f}; // Right greater cornu
  std::array<float, 3> styloid_l{0.044f, 0.642f, -0.008f};     // Left temporal styloid process (M. styloglossus origin!)
  std::array<float, 3> styloid_r{-0.044f, 0.642f, -0.008f};    // Right temporal styloid process
  std::array<float, 3> upper_arch_ctr{0.0f, 0.628f, 0.045f};   // Maxillary dental arch center
  std::array<float, 3> lower_arch_ctr{0.0f, 0.610f, 0.043f};   // Mandibular dental arch center
  float upper_arch_rx = 0.0285f;
  float upper_arch_rz = 0.0320f;
  float lower_arch_rx = 0.0265f;
  float lower_arch_rz = 0.0300f;
  float hard_palate_y = 0.646f;
  bool found_live_jaw = false;
  bool found_live_hyoid = false;
  bool found_live_dentition = false;
};

struct OralTongueBuildOptions {
  bool include_tongue_body = true;
  bool include_intrinsic_muscles = true;
  bool include_extrinsic_muscles = true;
  bool include_palate_gingiva_uvula = true;
  bool sagittal_cutaway_mode = false;  // Exposes internal intrinsic/extrinsic hydrostat fibers cleanly on Right half (x < 0)
  TongueArticulationParams articulation{};
  TongueClinicalState clinical{};
  const physiology::SystemicDiseaseStack* disease_stack = nullptr;
  bool has_live_mouth_ref = false;
  std::array<float, 3> mouth_ctr_ref{0.0f, 0.618f, 0.095f};
  std::array<float, 3> tmj_pivot_ref{0.0f, 0.668f, 0.008f};
  float jaw_rot_rad_ref = 0.0f;  // Synchronized mandibular opening angle (rad)
};

struct OralTongueBuildResult {
  OralTongueShaderUniforms shader{};
  OralCavityLandmarks landmarks{};
  size_t layers_built = 0u;
  size_t papillae_vallatae_count = 0u;
  size_t papillae_fungiformes_count = 0u;
  size_t papillae_foliatae_ridges = 0u;
  size_t palatine_rugae_pairs = 0u;
  size_t muscles_built = 0u;
  float tongue_volume_cm3 = 0.0f;
  float tongue_length_mm = 0.0f;
  float tongue_max_width_mm = 0.0f;
  float genioglossus_anchor_err_mm = 0.0f;
  float hyoglossus_anchor_err_mm = 0.0f;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
};

struct OralTongueAuditReport {
  bool valid = false;
  size_t oral_layer_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
  float tongue_volume_cm3 = 0.0f;
  bool has_papillae_relief = false;
  bool has_frenulum = false;
  bool has_uvula = false;
  bool has_intrinsic_muscles = false;
  bool has_extrinsic_muscles = false;
};

/// Parses a named tongue articulation preset:
/// `"rest"`, `"open_neutral"`, `"protrude"`, `"tip_up"`, `"lateral_l"`, `"lateral_r"`, `"groove"`, `"cn12_palsy_l"`.
[[nodiscard]] bool parse_tongue_articulation_preset(
    std::string_view name, TongueArticulationParams& out_art) noexcept;

/// Evaluates clinical tongue state coupled with adult age & optional `SystemicDiseaseStack`
/// (auto-couples iron/B12 anemia -> atrophic glossitis, hypothyroidism -> macroglossia, COPD -> cyanosis, CKD -> xerostomia).
[[nodiscard]] TongueClinicalState evaluate_tongue_clinical_state(
    const BodyGenome& genome,
    const TongueClinicalState& base_clinical,
    const physiology::SystemicDiseaseStack* disease_stack = nullptr) noexcept;

/// Evaluates GPU shader uniforms from `TongueClinicalState`.
[[nodiscard]] OralTongueShaderUniforms evaluate_oral_tongue_shader_uniforms(
    const TongueClinicalState& clinical) noexcept;

/// Extracts exact live CT oral landmarks from `Jaw`, `Hyoid`, `Head`, `UpperDentition16` & `LowerDentition16`.
[[nodiscard]] OralCavityLandmarks extract_oral_cavity_landmarks(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt = {});

/// Attaches the full Stage 4.9 SOTA Tongue, Muscular Hydrostat & Oral Cavity system onto `skel` (`morph=1, rig=1`).
[[nodiscard]] OralTongueBuildResult attach_oral_tongue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt = {});

/// Audits finiteness, volume, anatomical landmarks, and layer integrity across all `Oral_*` meshes.
[[nodiscard]] OralTongueAuditReport audit_oral_tongue_anatomy(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
