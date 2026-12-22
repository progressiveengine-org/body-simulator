// SPDX-License-Identifier: AGPL-3.0-only
/**
 * C++26 Multi-Layer Dental Caries & Multi-Bone Micro-Osteology Engine (`bs_anatomy`).
 *
 * Extends Phase 2 osteology beyond the skull base to permanent adult dentition histology
 * (Dental Caries, ICD-11 DA08.0, ICDAS II 1-6) and internal/neurovascular micro-architecture
 * across other major adult bones:
 *   - High-Resolution Multi-Layer Mandibular First Molar Specimen (`MolarCariesSpecimen`, FDI 46):
 *       * 5-cusp enamel crown (`DentalEnamel`, 2650 HU), tubular dentin core (`DentalDentin`,
 *         1750 HU), bifurcated mesial & distal roots + coronal pulp chamber with pulp horns &
 *         curved root canals (`DentalPulp`, 35 HU; PMID:29422476, PMID:31485423), seated in a
 *         cross-sectioned mandibular alveolar socket with age-coupled crestal recession & inferior
 *         alveolar neurovascular canal (`Canalis mandibulae`, PMID:32893917).
 *       * Progressive ICDAS 1-6 carious demineralization cone (`CariesLesion`, 65 HU) flaring
 *         laterally at the Dentino-Enamel Junction (DEJ) toward the mesial pulp horn
 *         (PMID:38450159, PMID:29800639, PMID:31774207) plus periapical alveolar bone osteolysis
 *         (`OsteolyticLesion`) at advanced stages (ICDAS 5-6).
 *   - Proximal Femur Wolff's Law Trabeculae & Ward's Triangle (`FemurProximalTrabecular`):
 *       * Primary compressive trabecular columns (medial calcar -> superior femoral head),
 *         primary tensile arch (lateral cortex -> superior neck -> medial head), secondary
 *         compressive & trochanteric groups framing the triangular low-density **Ward's Triangle**
 *         (`Trigonum Wardi`, PMID:9807585, PMID:9854685, PMID:8250992) with age/osteoporosis
 *         Singh Index thinning, plus posterior diaphyseal `Foramen nutricium` nutrient artery.
 *   - Vertebral, Sacral & Mandibular Neurovascular Micro-Canals:
 *       * Cervical Spine (`C1-C7`): Bilateral vertebral arteries (`A. vertebralis`) coursing
 *         through `Foramina transversaria` (C6->C1) & looping over the C1 posterior arch, plus
 *         cervical spinal nerve roots exiting `Foramina intervertebralia`.
 *       * Lumbar Vertebra (`L4`): Cauda equina + exiting L4 spinal nerve roots + posterior
 *         vertebral body `Foramen basivertebrale` venous plexus.
 *       * Sacrum (`S1-S5` + Coccyx): Internal `Canalis sacralis` neural bundle, 4 pairs of
 *         `S1-S4` sacral nerve roots exiting pelvic/dorsal sacral foramina & `Hiatus sacralis`.
 *       * Mandible: Bilateral `Canalis mandibulae` inferior alveolar nerve entering `Foramen
 *         mandibulae` (lingula) and exiting `Foramen mentale`.
 */
#pragma once

#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct DentalMicroAuditReport {
  bool has_enamel_crown = false;
  bool has_dentin_core = false;
  bool has_pulp_and_root_canals = false;
  bool has_caries_lesion = false;
  bool has_periapical_osteolysis = false;
  bool has_alveolar_socket = false;
  bool has_inferior_alveolar_canal = false;
  uint32_t icdas_stage = 0u;
  float caries_depth_mm = 0.0f;

  [[nodiscard]] bool all_passed() const noexcept {
    return has_enamel_crown && has_dentin_core && has_pulp_and_root_canals &&
           has_alveolar_socket && has_inferior_alveolar_canal;
  }
};

struct FemurMicroAuditReport {
  bool has_proximal_cortex = false;
  bool has_medullary_canal = false;
  bool has_primary_compressive_trabs = false;
  bool has_primary_tensile_trabs = false;
  bool has_wards_triangle_void = false;
  bool has_nutrient_foramen_artery = false;
  int singh_index_grade = 6;  // 6 (young dense adult) .. 2 (severe elderly/osteoporotic trabecular loss)

  [[nodiscard]] bool all_passed() const noexcept {
    return has_proximal_cortex && has_medullary_canal && has_primary_compressive_trabs &&
           has_primary_tensile_trabs && has_wards_triangle_void && has_nutrient_foramen_artery;
  }
};

/// Builds a high-resolution multi-layer adult mandibular first molar (`FDI 46`) inside its
/// mandibular alveolar bone socket with progressive ICDAS 1-6 caries cavitation, DEJ lateral flare,
/// pulp chamber + 2 root canals, periapical osteolysis, and inferior alveolar neurovascular canal.
[[nodiscard]] ProceduralSkeleton build_molar_caries_specimen(const BodyGenome& genome);

/// Audits structural completeness of a synthesized multi-layer molar caries specimen.
[[nodiscard]] DentalMicroAuditReport audit_molar_caries_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept;

/// Builds a high-resolution proximal right femur showcasing Wolff's law primary compressive and
/// tensile trabecular arches, Ward's Triangle low-density void (age-modulated Singh Index),
/// endosteal medullary canal, and posterior diaphyseal `Foramen nutricium` nutrient artery.
[[nodiscard]] ProceduralSkeleton build_femur_proximal_trabecular(
    const ProceduralBoneMesh* ct_femur_r, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_femur = nullptr);

/// Audits structural completeness of a synthesized proximal femur trabecular micro-specimen.
[[nodiscard]] FemurMicroAuditReport audit_femur_trabecular_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept;

/// Appends bilateral vertebral arteries (`Foramina transversaria`, C6->C1) & spinal nerve roots
/// cleanly onto an isolated `CervicalSpineC1C7` skeleton.
void append_cervical_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome);

/// Appends cauda equina, exiting L4 spinal nerve roots, and posterior basivertebral venous foramen
/// cleanly onto an isolated `LumbarVertebraL4` skeleton.
void append_lumbar_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome);

/// Appends internal `Canalis sacralis`, 4 pairs of S1-S4 nerve roots exiting pelvic/dorsal sacral
/// foramina, and `Hiatus sacralis` caudal termination onto an isolated `SacrumCoccyx` skeleton.
void append_sacral_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome);

/// Appends bilateral `Canalis mandibulae` inferior alveolar neurovascular bundles (`Foramen mandibulae`
/// to `Foramen mentale`) cleanly onto an isolated `Mandible` skeleton.
void append_mandible_inferior_alveolar_canals(ProceduralSkeleton& skel, const BodyGenome& genome);

/// Builds a hemisected L4 lumbar vertebra cutaway specimen (`VertebraL4Internal`, `morph=1` via
/// canonical `mask_ref_l4`) exposing dense vertical compressive & horizontal tensile cancellous
/// trabecular struts (age/osteoporosis modulated), red spongiosa marrow core, Y-shaped
/// `Canalis basivertebralis` venous plexus, concentric lamellar intervertebral disc with central
/// `Nucleus pulposus`, and open vertebral canal with cauda equina & exiting L4 nerve roots.
[[nodiscard]] ProceduralSkeleton build_vertebra_l4_internal(
    const ProceduralBoneMesh* ct_l4, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_l4 = nullptr);

}  // namespace bs::anatomy
