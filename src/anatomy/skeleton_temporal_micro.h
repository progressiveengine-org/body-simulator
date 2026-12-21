// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Sub-Millimeter Petrous Temporal Pyramid & Endocranial Skull-Base Canals Engine (`bs_anatomy`).
 *
 * Bridges macroscopic 102-adult clinical CT osteology (OpenSkeleton, ~1-1.5 mm) with real
 * 125 um micro-sliced temporal bone neurovascular/labyrinthine anatomy (OpenEar, CC-BY-4.0,
 * Zenodo 1473724, Sieber et al. Scientific Data 2019) and peer-reviewed skull-base micro-morphometry:
 *   - Petrous Temporal Pyramid (`TemporalPetrousMicroRight`):
 *       * Anterior face: Eminentia arcuata (over superior semicircular canal, SCDS option PMID:33522990),
 *         Tegmen tympani (configurable thickness/dehiscence), Hiatus canalis facialis & greater
 *         superficial petrosal nerve (GSPN) + ganglion geniculi, Canalis caroticus & Foramen lacerum
 *         (PMID:31347511), Canalis musculotubarius, Impressio trigemini (Meckel's cave).
 *       * Petrous apex: Ossifying petrosphenoidal ligament of Gruber (`lig. petrosphenoidale`)
 *         roofing Dorello's canal transmitting CN VI (abducens) & inferior petrosal sinus
 *         (PMID:35095019, PMID:24294562, PMID:30975772).
 *       * Posterior face: Meatus acusticus internus (CN VII, CN VIII, n. intermedius), Fossa subarcuata,
 *         Apertura externa aquaeductus vestibuli & saccus endolymphaticus.
 *       * Dural venous sinuses & mastoid pneumatization: Sulcus sinus transversi -> Sulcus sinus sigmoidei
 *         with variable mastoid encroachment depth coupled to Pneumatic/Diploic/Sclerotic air-cell volume
 *         (PMID:8891487, PMID:25991486, PMID:37265889).
 *   - Complete Endocranial Skull Base (`CranialBaseCanals`, Basis cranii interna):
 *       * Anterior, Middle & Posterior Cranial Fossae cut open cleanly for top-down surgical inspection,
 *         with bilateral optic canals, superior orbital fissures, foramina rotundum/ovale/spinosum/
 *         lacerum/jugulare (PMID:35241388, PMID:31903352, PMID:36556942), hypoglossal canals
 *         (PMID:26288545), Gruber's ligaments & Dorello's canals, inner-ear labyrinths, carotid &
 *         middle meningeal arteries, and full Confluens sinuum (torcular Herophili) -> Transverse ->
 *         Sigmoid -> Superior/Inferior Petrosal dural venous sinus tree.
 */
#pragma once

#include <string>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct TemporalMicroAuditReport {
  bool has_petrous_bone = false;
  bool has_ossicular_chain = false;
  bool has_bony_labyrinth = false;
  bool has_facial_nerve_canal = false;
  bool has_carotid_canal = false;
  bool has_sigmoid_sinus_groove = false;
  bool has_gruber_dorello_complex = false;
  bool has_vestibular_aqueduct = false;
  bool has_mastoid_air_cells = false;
  bool has_trigeminal_meckel_cave = false;
  bool used_openear_125um_meshes = false;
  uint32_t total_micro_structures = 0u;

  [[nodiscard]] bool all_passed() const noexcept {
    return has_petrous_bone && has_ossicular_chain && has_bony_labyrinth &&
           has_facial_nerve_canal && has_carotid_canal && has_sigmoid_sinus_groove &&
           has_gruber_dorello_complex && has_vestibular_aqueduct &&
           has_mastoid_air_cells && has_trigeminal_meckel_cave;
  }
};

/// Synthesizes the complete 125 um micro-surgical right Petrous Temporal Pyramid (`Temporal_R`)
/// containing all 12 OpenEar micro-sliced neurovascular/labyrinth/ossicle structures (with C++26
/// anatomical fallbacks) plus petrous apex canals (Dorello/Gruber, Hiatus facialis, Meckel's cave,
/// Canalis musculotubarius, Aquaeductus vestibuli, and configurable mastoid air cells).
[[nodiscard]] ProceduralSkeleton build_temporal_petrous_micro(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_temporal_r,
    const BodyGenome& genome,
    const std::string& openear_dir = "vault_staging/openear/zeta");

/// Synthesizes the complete Endocranial Skull Base (`Basis cranii interna`) cutting CT `Head`
/// cleanly open above the supraorbital/occipital plane and populating all Anterior, Middle, and
/// Posterior Cranial Fossa foramina, canals, cranial nerves (CN I-XII), carotid & middle meningeal
/// arteries, Gruber/Dorello complexes, inner-ear labyrinths, and Torcular/Transverse/Sigmoid sinuses.
[[nodiscard]] ProceduralSkeleton build_cranial_base_canals(
    const ProceduralBoneMesh* ct_head, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_head = nullptr,
    const std::string& openear_dir = "vault_staging/openear/zeta");

/// Audits structural completeness of a synthesized petrous temporal micro-anatomy specimen.
[[nodiscard]] TemporalMicroAuditReport audit_temporal_micro_specimen(
    const ProceduralSkeleton& skel) noexcept;

}  // namespace bs::anatomy
