// SPDX-License-Identifier: AGPL-3.0-only
/**
 * CT-Landmark-Anchored Complementary Skeletal Anatomy Synthesizer (`bs_anatomy`).
 *
 * Synthesizes fixed-topology, high-resolution parametric meshes anchored directly onto live
 * evaluated clinical CT bone landmarks (so every structure moves and morphs 1-to-1 with sex,
 * age, height, BMI, and PCA modes at 60 FPS):
 *   - 32 individual permanent adult multi-cusp teeth + embedded roots (`DentalEnamel`):
 *     Upper & Lower Central/Lateral Incisors, Canines, Premolars (bicuspid), and Molars (4-cusp),
 *     seated cleanly into live CT maxillary (`Head`) and mandibular (`Jaw`) alveolar arches.
 *   - 20 hyaline costal cartilages (`CostalCartilage`): Rib 1-7 sternocostal bars + Rib 8-10
 *     costal arch swept smoothly from live CT bony rib tips into CT lateral sternal facets.
 *   - 23 intervertebral fibrocartilage discs (`IntervertebralDisc`) bridging CT endplates C2..S1
 *     + pubic symphysis fibrocartilage pad bridging CT `Pelvis_L` & `Pelvis_R`.
 *   - U-shaped Hyoid bone anchored anterior to CT C3/C4 + 4-segment articulated Coccyx (`Co1-Co4`)
 *     anchored to the inferior apex of CT `Sacrum`.
 */
#pragma once

#include <unordered_map>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Builds 16 maxillary + 16 mandibular (or mandible-only) multi-cusp permanent tooth enamel crowns anchored to CT Head/Jaw.
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_teeth(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch);

/// Builds anatomically accurate permanent adult tooth roots (DentalDentin cementum/root cones,
/// bifurcated mesial/distal roots on molars, longest roots on canines, lingual alveolar tilt)
/// seated cleanly inside CT alveolar bone and revealed on Jaw dissection, Slice, or X-Ray!
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_tooth_roots(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch, bool lower_arch);

/// Paints smooth pearlescent hyaline articular cartilage (`BoneMaterialKind::ArticularCartilage`)
/// onto synovial joint surfaces (femoral head excluding fovea capitis, femoral condyles/trochlea,
/// humeral head/trochlea, tibial plateau/plafond, glenoid cavity, acetabular lunate, patellar facet)
/// using per-vertex `vertex_material` with age- and osteoarthritis-modulated cartilage thickness.
void paint_ct_articular_cartilage(ProceduralBoneMesh& bone, const BodyGenome& genome);

/// Builds all 20 hyaline costal cartilages (Rib1..10 L/R -> Sternum + costal arch) anchored to live CT thorax.
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_costal_cartilages(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome);

/// Builds all 23 intervertebral discs (C2/C3..L5/S1) anchored between live CT vertebral bodies.
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_intervertebral_discs(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome);

/// Builds the pubic symphysis fibrocartilage pad anchored between live CT Pelvis_L and Pelvis_R,
/// modeling progressive adult narrowing, osteophytic lipping, and senescent synostosis (18-95y).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_pubic_symphysis(
    const ProceduralBoneMesh& ct_pelvis_l, const ProceduralBoneMesh& ct_pelvis_r,
    const BodyGenome& genome);

/// Builds a 4-segment articulated Coccyx (Co1-Co4) anchored to the inferior apex of live CT Sacrum,
/// calibrated to Woon et al. (PMID:23192732) sex-dimorphic length and intercoccygeal angle.
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_coccyx(
    const ProceduralBoneMesh& ct_sacrum, const BodyGenome& genome);

/// Builds the U-shaped Hyoid bone (body + greater & lesser cornua) anchored anterior to CT C3/C4,
/// calibrated to 3D CT morphometry (PMID:25835334).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_hyoid(
    const ProceduralBoneMesh& ct_c3, const ProceduralBoneMesh& ct_c4,
    const BodyGenome& genome);

/// Builds an inward-facing endosteal cortical wall / hollow medullary canal inside a long bone
/// diaphysis (Femur, Tibia, Humerus, Radius, Ulna) with age-dependent cortical thinning (PMID:36177864).
[[nodiscard]] ProceduralBoneMesh build_long_bone_medullary_liner(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome);

}  // namespace bs::anatomy
