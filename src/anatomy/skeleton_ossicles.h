// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Complete 6-Bone Middle-Ear Auditory Ossicles Synthesizer & OpenEar 125 um Loader (`bs_anatomy`).
 *
 * Loads real 125 um micro-sliced human Malleus, Incus, and Stapes surface meshes from the
 * CC-BY-4.0 OpenEar library (Sieber et al., Scientific Data 2019, DOI:10.1038/sdata.2018.297,
 * Zenodo 1473724) when staged locally, registers them inside the left and right petrous temporal
 * tympanic cavities of the CT skull, and provides an anatomical C++26 procedural fallback so
 * all 6 ossicles are always available in every build environment.
 */
#pragma once

#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Synthesizes or loads all 6 bilateral middle-ear auditory ossicles (Malleus, Incus, Stapes L/R)
/// registered into the left and right tympanic cavities of the live CT `Head` mesh.
/// If `right_only` is true, returns only the 3 right-ear ossicles (for macro isolation).
[[nodiscard]] std::vector<ProceduralBoneMesh> build_auditory_ossicles_6(
    const ProceduralBoneMesh* ct_head, const BodyGenome& genome,
    bool right_only = false,
    const std::string& openear_dir = "vault_staging/openear/zeta");

}  // namespace bs::anatomy
