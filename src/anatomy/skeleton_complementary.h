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

/// Sculpts seamless anatomical maxillary & mandibular buccal root prominences (`Juga alveolaria`,
/// prominent `Jugum caninum`), interradicular depressions, and full cervical root-neck coverage
/// directly into live CT `Head` and `Jaw` meshes using exact `measure_ct_dental_arch()` coordinates
/// (zero mesh seams, zero X-Ray double-wall artifacts, 100% fixed-topology morph=1!).
void sculpt_ct_alveolar_arches(
    ProceduralBoneMesh* ct_head, ProceduralBoneMesh* ct_jaw, const BodyGenome& genome);

/// Builds the compact high-resolution scalloped alveolar crest & interdental bony septa
/// (`Alveoli dentales` + `Septa interalveolaria`) hugging all 16 tooth necks with physiological
/// age-coupled crestal recession (24 -> 86y) and flush sub-cortical tucking into live CT Head / Jaw.
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_alveolar_process(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_jaw,
    const BodyGenome& genome, bool upper_arch);

/// Sculpts physical Wolff's-Law bony landmarks, crests, foramina, and rough/sharp muscle entheses
/// smoothed away by ~1.2 mm clinical CT (Linea aspera, Anterior tibial crest, Tibial/Deltoid/Radial
/// tuberosities, Intertubercular groove, Ischial spine, ASIS/AIIS, Mental spines, Mental/Orbital
/// foramina, Alveolar juga, Sternal angle synchondrosis, and flared distal phalangeal ungual tufts).
void sculpt_ct_bony_landmarks_and_entheses(ProceduralBoneMesh& bone, const BodyGenome& genome);

/// Paints smooth pearlescent hyaline articular cartilage (`vertex_material` weight 100..200)
/// onto all major/medium synovial joint surfaces (Femur, Humerus, Radius, Ulna, Scapula, Clavicle,
/// Sternum, Tibia, Fibula, Talus, Calcaneus, Pelvis, Patella, Mandible TMJ, Metacarpals)
/// with age- and osteoarthritis-modulated cartilage thickness.
void paint_ct_articular_cartilage(ProceduralBoneMesh& bone, const BodyGenome& genome);

/// Builds the adult Xiphoid Process (Processus xiphoideus) anchored to the inferior xiphisternal
/// junction of CT Sternum, transitioning physiologically from hyaline cartilage (18-38y) to ossified bone (45-85y).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_xiphoid(
    const ProceduralBoneMesh& ct_sternum, const BodyGenome& genome);

/// Builds bilateral slender needle-like Temporal Styloid Processes (Processus styloideus, ~26-29 mm)
/// anchored beneath the petrous tympanic plate of CT Head (anteromedial to the mastoid processes).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_styloid_processes(
    const ProceduralBoneMesh& ct_head, const BodyGenome& genome, bool right_only = false);

/// Builds the 2 constant palmar Thumb MCP1 Sesamoid Bones for one hand (Ossa sesamoidea pollicis, radial & ulnar,
/// present in ~99.8% of adults) anchored to CT HandMeta1 / HandProxP1 (separate L/R parts for exact hand rigging!).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_thumb_sesamoids(
    const std::unordered_map<std::string, const ProceduralBoneMesh*>& ct_bones,
    const BodyGenome& genome, bool left_side);

/// Builds the adult Medial (C-shaped crescent) and Lateral (O/C-shaped ring) Fibrocartilage Knee Menisci
/// (Meniscus medialis FMA:44622 & Meniscus lateralis FMA:44623, PMID:38725543 & PMID:36687326) anchored flush
/// onto live CT tibial plateau condyles & cradled underneath the femoral condyles (fixed topology -> morph=1!).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_knee_menisci(
    const ProceduralBoneMesh& ct_femur, const ProceduralBoneMesh& ct_tibia,
    const BodyGenome& genome, bool left_side);

/// Builds the adult Fibrocartilaginous Glenoid Labrum (Labrum glenoidale, FMA:23251) anchored flush
/// around the live CT pear-shaped scapular glenoid rim, deepening the glenohumeral socket by ~50%
/// while cradling the humeral head cleanly (100% fixed closed-ring topology -> morph=1!).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_glenoid_labrum(
    const ProceduralBoneMesh& ct_scapula, const ProceduralBoneMesh* ct_humerus,
    const BodyGenome& genome, bool left_side);

/// Builds the adult Fibrocartilaginous Acetabular Labrum (Labrum acetabulare, FMA:43544) + inferior
/// Transverse Acetabular Ligament (Ligamentum transversum acetabuli) anchored flush around the live CT
/// pelvic acetabular rim, forming an anatomical suction-seal lip embracing the femoral head (morph=1!).
[[nodiscard]] ProceduralBoneMesh build_ct_anchored_acetabular_labrum(
    const ProceduralBoneMesh& ct_pelvis, const ProceduralBoneMesh* ct_femur,
    const BodyGenome& genome, bool left_side);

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

/// Quantitative biomechanical cross-sectional cortical geometry of a long bone diaphysis
/// (Ruff 2008; Auerbach & Ruff 2006, PMID:16470815; Jepsen et al. 2015, PMID:26067945; Seeman 2003).
struct LongBoneCorticalSection {
  float level_01 = 0.50f;                     // Fractional diaphyseal height (0=distal .. 1=proximal)
  float periosteal_diameter_ap_mm = 0.0f;     // Anteroposterior outer shaft diameter (mm)
  float periosteal_diameter_ml_mm = 0.0f;     // Mediolateral outer shaft diameter (mm)
  float medullary_diameter_mm = 0.0f;         // Mean inner endosteal canal diameter (mm)
  float mean_cortical_thickness_mm = 0.0f;    // Mean cortical wall thickness (mm)
  float total_area_ta_mm2 = 0.0f;             // Total subperiosteal cross-sectional area TA (mm^2)
  float cortical_area_ca_mm2 = 0.0f;          // Cortical bone area CA = TA - MA (mm^2)
  float percent_cortical_area = 0.0f;         // %CA = 100 * CA / TA (declines physiologically with age/osteoporosis)
  float second_moment_ix_mm4 = 0.0f;          // AP bending rigidity Ix (mm^4)
  float second_moment_iy_mm4 = 0.0f;          // ML bending rigidity Iy (mm^4)
  float polar_moment_j_mm4 = 0.0f;            // Polar second moment J = Ix + Iy (torsional/overall rigidity, mm^4)
  float section_modulus_zp_mm3 = 0.0f;        // Polar section modulus Zp (strength, mm^3)
  float estimated_bending_failure_nm = 0.0f;  // Estimated quasi-static cortical bending failure moment (N*m)
};

/// Computes quantitative Ruff/Jepsen cross-sectional cortical geometry & bending strength at `level_01`
/// directly on any evaluated CT long bone (`Femur`, `Tibia`, `Fibula`, `Humerus`, `Radius`, `Ulna`).
[[nodiscard]] LongBoneCorticalSection compute_long_bone_cortical_section(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome, float level_01 = 0.50f);

/// Builds an inward-facing endosteal cortical wall / hollow medullary canal inside a long bone
/// diaphysis (Femur, Tibia, Humerus, Radius, Ulna) with Ruff axial/directional cortical buttressing
/// and age/post-menopausal/osteoporosis endosteal expansion (PMID:36177864, PMID:16470815).
[[nodiscard]] ProceduralBoneMesh build_long_bone_medullary_liner(
    const ProceduralBoneMesh& long_bone, const BodyGenome& genome);

}  // namespace bs::anatomy
