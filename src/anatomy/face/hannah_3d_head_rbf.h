// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Direct 3D-OBJ 2-tier bilaterally symmetric Wendland-C2 RBF head-surface refinement
 * for Hannah Moeller (#07) `Skin_HeadFace`.
 *
 * Fitted directly against the 308K `HEAD_3D` craniofacial reference scan (cross-checked
 * against the 35K `BODY_3D` full-body scan) over 150 canonical `BFAC0001` anchors
 * (84 coarse `R = 48 mm` + 66 fine `R = 24 mm`) with exact mirror symmetry
 * (`dx(-x) == -dx(x)`), strict zero-drift locks on the neck collar (`is_collar_v`) and
 * ear pinna (`w_ear >= 0.14`), spherical-tangent upper-eyelid drape around the Gullstrand
 * eyeball center, smooth supratarsal crease relief, Cupid's bow/philtrum micro-relief,
 * and continuous `youth_weight` aging compatibility.
 */
#pragma once

namespace bs::anatomy::face_detail {

struct FaceHeadState;

/// Applies the direct 3D-OBJ 2-tier Wendland-C2 RBF surface refinement to `st.pts`
/// for Hannah Moeller (#07), synchronizing live facial landmarks (`nose_tip`,
/// `mouth_ctr`, `chin_pt`).
///
/// @param st Live `FaceHeadState` after `apply_identity_and_facs_morph()` / hero sculpts.
/// @param youth_weight Continuous age factor in `[0.0, 1.0]`: `1.0` applies full 22y
///        likeness, whereas `0.0` (e.g. age 90) retains 80% skeletal/identity structure
///        while smoothly releasing youthful soft-tissue tension.
void apply_hannah_3d_head_rbf_refinement(
    FaceHeadState& st,
    float youth_weight = 1.0f);

}  // namespace bs::anatomy::face_detail
