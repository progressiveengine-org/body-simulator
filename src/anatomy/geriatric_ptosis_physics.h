// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Gravity-Driven Geriatric Regnault Grade-IV Pendulous Breast & Soft-Tissue Hang Physics (`bs_core`, C++26).
 *
 * Strictly topology-preserving (`morph=1, rig=1`) biomechanical stages:
 *   1. `apply_geriatric_grade4_standing_sculpt`:
 *      Smooth continuous age curve (`age_years` 25 -> 90; strictly 0.000 mm for `age_years <= 25`)
 *      sculpting Regnault Grade-IV pendulous teardrop breast morphology (deflated empty upper chest,
 *      narrow stretched skin pedicle with longitudinal tension creases, heavy dependent teardrop bulb,
 *      and 40-52 mm inframammary overhang) across ALL presets including clean-slate 3D-scan targets.
 *   2. `apply_geriatric_perineal_involution` (FULL edition only):
 *      Age-accurate geriatric mons pubis adipose atrophy and lax perineal contour matching clinical
 *      ~90y pelvic morphology while keeping CENSORED builds 100% excluded.
 *   3. `apply_geriatric_gravity_ptosis_pose_deform`:
 *      Measures the live posed thoracic chest frame `{r_chest, u_chest, n_chest}`, bilateral arm
 *      elevation, and anterior thigh/lap support directly from the posed geometry (zero pose-name
 *      dependencies) and solves world-gravity `{0, -1, 0}` soft-tissue equilibrium across standing,
 *      kyphotic stoop, deep forward lean, seated thigh-contact, overhead arm-raise, and supine poses.
 */
#pragma once

#include <array>
#include <cstddef>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Continuous age-to-Grade-IV ptosis severity curve in [0..1] (strictly 0.0f for age_years <= 25.0).
[[nodiscard]] float eval_geriatric_ptosis_factor(const BodyGenome& genome) noexcept;

/// Telemetry returned by the standing Regnault Grade-IV base sculpt pass.
struct GeriatricStandingSculptReport {
  bool applied = false;
  float ptosis_factor_01 = 0.0f;
  size_t torso_verts_sculpted = 0u;
  size_t fascia_verts_conformed = 0u;
  size_t perineal_verts_sculpted = 0u;
  float breast_hang_length_mm = 0.0f;
  float imf_overhang_depth_mm = 0.0f;
  float live_apex_x_m = 0.088f;
  float live_apex_y_m = 1.240f;
  float live_apex_z_m = 0.120f;
};

/// Applies continuous age 25 -> 90 Regnault Grade-IV pendulous teardrop base sculpt in place onto
/// standing `Adipose_TorsoSubcutaneous` and conforms `Fascia_DeepInvesting` inside with >= 2.2 mm
/// clearance. Strictly a no-op (0.000 mm drift) for `genome.age_years <= 25.0` or Male subjects.
[[nodiscard]] GeriatricStandingSculptReport apply_geriatric_grade4_standing_sculpt(
    ProceduralBoneMesh& torso_sat,
    ProceduralBoneMesh* deep_fascia,
    const BodyGenome& genome,
    float h_scale);

#if (defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)) || defined(BS_FULL_EDITION)
/// FULL-edition ONLY: applies age 25 -> 90 geriatric mons pubis fat atrophy, lax inguinal contour,
/// and synchronized perineal involution onto `Adipose_TorsoSubcutaneous` and `Adipose_PerinealGenital`.
/// Strictly a no-op (0.000 mm drift) for `genome.age_years <= 25.0` or Male subjects.
size_t apply_geriatric_perineal_involution(
    ProceduralBoneMesh& torso_sat,
    ProceduralBoneMesh* deep_fascia,
    ProceduralBoneMesh* perineal_sat,
    const BodyGenome& genome,
    float h_scale);
#endif

/// Telemetry returned by the live post-pose gravity pendulum & soft-body contact solver.
struct GeriatricPtosisPoseReport {
  bool applied = false;
  float ptosis_factor_01 = 0.0f;
  std::array<float, 3> chest_right{1.0f, 0.0f, 0.0f};   // +X anatomical Left (viewer-right)
  std::array<float, 3> chest_up{0.0f, 1.0f, 0.0f};      // +Y cranial axis
  std::array<float, 3> chest_normal{0.0f, 0.0f, 1.0f};  // +Z anterior sternal normal
  float grav_down_chest = 1.0f;         // dot(g_w, -u_chest)
  float grav_forward_chest = 0.0f;      // dot(g_w,  n_chest); + = forward lean, - = supine
  float grav_lateral_chest = 0.0f;      // dot(g_w,  r_chest); side-lying component
  float left_arm_elev_01 = 0.0f;        // [0..1] live detected left overhead arm elevation
  float right_arm_elev_01 = 0.0f;       // [0..1] live detected right overhead arm elevation
  size_t breast_verts_deformed = 0u;
  size_t contact_verts_flattened = 0u;
  size_t batwing_verts_deformed = 0u;
  size_t non_finite_verts = 0u;
  float max_chest_separation_mm = 0.0f; // Forward pendulum separation from chest wall (leaning forward)
  float max_lateral_splay_mm = 0.0f;    // Supine / seated lateral breast splay
  float max_arm_lift_mm = 0.0f;         // Overhead arm-elevation breast root lift
  float max_contact_flatten_mm = 0.0f;  // Seated thigh/abdomen soft-body contact flattening
  float max_batwing_drop_mm = 0.0f;     // Upper-arm triceps gravity drape
};

/// Solves live posed world-gravity `{0, -1, 0}` pendulous breast swing, supine lateral splay,
/// overhead arm-raise pectoral lift, seated thigh/lap soft-body contact flattening, and triceps
/// batwing / abdominal apron hang synchronously across Skin, SAT, and MammaryCooper (`morph=1, rig=1`).
/// Strictly a no-op (0.000 mm drift) for `genome.age_years <= 25.0`.
[[nodiscard]] GeriatricPtosisPoseReport apply_geriatric_gravity_ptosis_pose_deform(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissuePoseDeformOptions& opt = {});

}  // namespace bs::anatomy
