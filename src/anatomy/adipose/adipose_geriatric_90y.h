// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photo-calibrated continuous adult-to-geriatric (22 -> 95y) torso, limbs, bony-relief,
 * and sarcopenia surface remodeling engine (`bs_core`, C++26).
 *
 * Unifies clean-slate 3D-scan youth baselines (e.g., Hannah Moeller at t0 = 22y) and
 * canonical standing BENV0002 bodies under a single C2-smooth anatomical aging pipeline
 * calibrated 1:1 against clinical ~90-year-old female morphometry:
 *   - Exact 0.0000 mm youth delta for clean-slate baseline at age <= 25y
 *   - Exact 0.0000 mm cuff drift at wrist, ankle, and upper neck collar boundaries
 *   - Exact 0.0000 mm L/R bilateral symmetry via live symmetric body/limb centerlines
 *   - Upper-thorax fat loss, deep supra/infraclavicular fossae, sharp clavicles/acromion,
 *     thoracic kyphotic dorsal hump (T3-T8), winged medial scapulae, and spinous ridge
 *   - Sarcopenic deltoid/biceps/forearm wasting + posterior-medial triceps batwing pouch
 *   - Rectangular waist-to-hip shift, prominent ASIS/iliac crests, horizontally hooded
 *     umbilicus, and thin lax lower-abdominal crepe folds (non-obese sarcopenic profile)
 *   - Atrophic flattened glutes, trochanteric hollows, and double subgluteal banana folds
 *   - Wasted thighs with wide medial gap + medial skin curtain, bony prominent knees with
 *     cascading suprapatellar skin fold shelves, and thin straight calves with sharp tibial
 *     crest, cord-like Achilles tendon, and hollowed Kager triangles
 *   - Preserves the anterior female breast footprint so mammary ptosis physics layers cleanly
 */
#pragma once

#include <cstdint>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

namespace bs::anatomy {
namespace adipose_detail {

struct Geriatric90yBodyParams {
  float age_years = 22.0f;
  float st_scale = 1.0f;
  float effective_bf = 0.22f;
  float smmi = 7.6f;
  bool is_male = false;
  bool is_clean_slate_3d = false;
  bool has_explicit_bf_override = false;
};

struct Geriatric90yDeltaReport {
  float midlife_weight_01 = 0.0f;
  float geriatric_weight_01 = 0.0f;
  float senescent_weight_01 = 0.0f;
  float max_vertex_delta_mm = 0.0f;
  float max_cuff_delta_mm = 0.0f;
};

/// Evaluates continuous adult-to-geriatric torso, arm, hip, gluteal, thigh, knee, and calf
/// remodeling directly on top of `pts_sat` while locking wrist/ankle/neck cuffs (`cuff_w == 0`).
/// Also accumulates subtle anatomical crevice ambient occlusion into `extra_shadow`.
Geriatric90yDeltaReport apply_geriatric_90y_body_morph(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const EnvelopeAtlas& atlas,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    const std::vector<float>& cuff_w,
    const std::vector<std::vector<uint32_t>>& adj,
    const Geriatric90yBodyParams& params,
    std::vector<float>& extra_shadow);

/// Conforms `pts_fas` (`Fascia_DeepInvesting`) cleanly inside `pts_sat` by `min_clearance_m`
/// along `nrm_sat` so deep fascia never pokes through sarcopenic 90y limbs, glutes, or thorax.
/// Returns true if any vertex in `pts_fas` was adjusted.
bool conform_deep_fascia_inside_sat(
    std::vector<V3>& pts_fas,
    const std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& is_cuff,
    float min_clearance_m);

}  // namespace adipose_detail
}  // namespace bs::anatomy
