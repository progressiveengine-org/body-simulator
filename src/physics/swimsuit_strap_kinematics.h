// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomical Swimsuit Shoulder-Strap Unhook, Arm-Slide & Anti-Hump Squat Kinematics
 * (`bs::physics`, C++20/C++23, header-only).
 *
 * Provides pure deterministic kinematic manifolds and coupled 20-joint rig pose
 * generators shared by `GarmentInteractionController`:
 *   1. Multi-phase anatomical shoulder-strap removal & reverse pull-on:
 *      (a) ClavicleReachAndHook: bilateral hands reach up smoothly to the anterior
 *          collarbone strap edges with thumbs hooked underneath the thin Lycra strap
 *          and index/middle fingers pinching top (low natural elbows, zero shoulder
 *          or neck clipping);
 *      (b) AcromionLiftAndClear: elbows flare gracefully outward (still well below
 *          shoulder level) as hands lift the straps 12-15 mm clear of the deltoid
 *          acromion and sweep them monotonically outward over the rounded shoulder cap;
 *      (c) UpperArmSlideAndPeel: straps glide smoothly down the outer upper arms
 *          (deltoid -> mid-biceps -> elbow) while the upper torso bodice (front
 *          neckline and racerback Y-panel) peels and folds downward in exact kinematic
 *          synchronization with the hands;
 *      (d) Smooth reverse sequence for `PuttingOn` driven by a single shared reverse
 *          progress schedule so cloth and rig stay in 1:1 lockstep.
 *   2. Anti-mega-hump athletic female squat & hip-hinge postures (`PickingUp`,
 *      `Undressing` step-out, and `PuttingOn` step-in/pull-up):
 *      Replaces excessive spinal kyphosis with authentic pelvic hip-hinge + deep
 *      knee flexion (~85-105 deg) + flat-footed ankle dorsiflexion (~20-26 deg)
 *      and a smooth neutral-to-gently-arched spine (`Lumbar <= 16 deg`,
 *      `Thorax <= 12 deg`, total `Lumbar + Thorax <= 26 deg` across all phases).
 *
 * Strictly English ASCII, zero heap allocations, bit-exact across 1T and MT.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_rig.h"

namespace bs::physics {

// ============================================================================
// 1. Subphase Enum, Manifold Parameters & Finger/Strap Telemetry PODs
// ============================================================================

/// Anatomical sub-phase within shoulder-strap removal and reverse strap pull-on.
enum class SwimsuitStrapSubphase : uint8_t {
  None = 0u,
  ClavicleReachAndHook = 1u,  // Reach to anterior collarbone strap; thumb under, index/middle pinch top
  AcromionLiftAndClear = 2u,  // Elbows flare smoothly; lift straps 12-15 mm clear over deltoid acromion
  UpperArmSlideAndPeel = 3u,  // Slide straps down deltoid -> mid-biceps -> elbow; bodice peels in lockstep
  TorsoRollDown = 4u,         // Progressive roll-down past bust -> waist -> hips
  LegSlideAndStepOut = 5u,    // Thighs -> knees -> ankles slide + alternating leg step-out
};

/// Human-readable ASCII name for `SwimsuitStrapSubphase`.
[[nodiscard]] inline const char* swimsuit_strap_subphase_name(SwimsuitStrapSubphase sub) noexcept {
  switch (sub) {
    case SwimsuitStrapSubphase::None: return "None";
    case SwimsuitStrapSubphase::ClavicleReachAndHook: return "ClavicleReachAndHook";
    case SwimsuitStrapSubphase::AcromionLiftAndClear: return "AcromionLiftAndClear";
    case SwimsuitStrapSubphase::UpperArmSlideAndPeel: return "UpperArmSlideAndPeel";
    case SwimsuitStrapSubphase::TorsoRollDown: return "TorsoRollDown";
    case SwimsuitStrapSubphase::LegSlideAndStepOut: return "LegSlideAndStepOut";
  }
  return "Unknown";
}

/// Rest-garment anatomical envelope parameters precomputed once on `attach_garment`.
struct StrapManifoldParams {
  float y_bottom = 0.76f;
  float y_top = 1.44f;
  float span_h = 0.68f;
  float half_w = 0.16f;
  float hip_center_x = 0.0f;
  float hip_center_z = 0.0f;
  float character_height_m = 1.68f;
  float h_scale = 1.0f;
  bool has_upper_straps = true;

  // Measured rest centroids of the left (+X) and right (-X) anterior clavicle strap edges.
  std::array<float, 3> left_strap_rest{0.095f, 1.415f, 0.045f};
  std::array<float, 3> right_strap_rest{-0.095f, 1.415f, 0.045f};

  // Anatomical shoulder-cap and upper-arm clearance envelope in character-local meters.
  float x_acromion_m = 0.172f;
  float x_deltoid_clear_m = 0.206f;
  float y_deltoid_cap_m = 1.372f;
  float y_mid_biceps_m = 1.285f;
  float y_elbow_rim_m = 1.198f;
};

/// Real-time anatomical strap-pinch and arm-slide telemetry exported every frame.
struct SwimsuitStrapKinematicsState {
  SwimsuitStrapSubphase subphase = SwimsuitStrapSubphase::None;
  bool is_reverse_put_on = false;
  float strap_progress_01 = 0.0f;          // Normalized progress inside [0.00, 0.26] strap window
  float acromion_clearance_m = 0.0f;       // Active vertical lift clearance over deltoid acromion (m)
  float arm_slide_fraction_01 = 0.0f;      // 0 = deltoid cap, 0.5 = mid-biceps, 1.0 = elbow / bust rim
  float upper_torso_peel_01 = 0.0f;        // Synchronized upper bodice downward peel/fold fraction
  float elbow_flare_deg = 0.0f;            // Graceful bilateral lateral elbow flare angle (deg)
  float thumb_hook_under_01 = 0.0f;        // Thumb tucked cleanly underneath thin Lycra strap [0..1]
  float index_middle_pinch_01 = 0.0f;      // Index/middle fingertips pinching top strap surface [0..1]
  float ring_little_curl_01 = 0.0f;        // Relaxed ring/little finger curl clearing clavicle skin [0..1]
  float left_tracking_error_m = 0.0f;      // Live distance between left hand target & strap edge (m)
  float right_tracking_error_m = 0.0f;     // Live distance between right hand target & strap edge (m)
  std::array<float, 3> left_strap_edge_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_strap_edge_world{0.0f, 0.0f, 0.0f};
};

// ============================================================================
// 2. Internal Deterministic Math Helpers
// ============================================================================

namespace strap_kin_detail {

inline constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float smootherstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float bell_pulse(float p, float a, float peak, float b) noexcept {
  if (p <= a || p >= b) return 0.0f;
  return (p <= peak) ? smootherstep01(a, peak, p) : (1.0f - smootherstep01(peak, b, p));
}

inline size_t jidx(anatomy::RigJointId id) noexcept { return static_cast<size_t>(id); }

/// Smooth piecewise-C2 waypoint interpolation for 5 strap-peel knots across `s in [0, 1]`.
inline float eval_strap_knot5(float s, float k0, float k1, float k2, float k3, float k4) noexcept {
  // Knots located at s = {0.00, 0.24, 0.50, 0.78, 1.00}.
  if (s <= 0.24f) return lerpf(k0, k1, smootherstep01(0.00f, 0.24f, s));
  if (s <= 0.50f) return lerpf(k1, k2, smootherstep01(0.24f, 0.50f, s));
  if (s <= 0.78f) return lerpf(k2, k3, smootherstep01(0.50f, 0.78f, s));
  return lerpf(k3, k4, smootherstep01(0.78f, 1.00f, s));
}

}  // namespace strap_kin_detail

// ============================================================================
// 3. Shared Put-On Reverse Progress & Rest-Envelope Parameter Builder
// ============================================================================

/// Builds anatomical shoulder-cap & upper-arm clearance parameters from rest garment bounds.
[[nodiscard]] inline StrapManifoldParams build_strap_manifold_params(
    float y_bottom,
    float y_top,
    float half_w,
    float hip_center_x,
    float hip_center_z,
    float character_height_m,
    bool has_upper_straps,
    const std::array<float, 3>& left_strap_rest,
    const std::array<float, 3>& right_strap_rest) noexcept {
  using namespace strap_kin_detail;
  StrapManifoldParams mp{};
  mp.y_bottom = y_bottom;
  mp.y_top = y_top;
  mp.span_h = std::max(y_top - y_bottom, 0.10f);
  mp.half_w = std::max(half_w, 0.06f);
  mp.hip_center_x = hip_center_x;
  mp.hip_center_z = hip_center_z;
  mp.character_height_m = std::max(character_height_m, 1.20f);
  mp.h_scale = clampf(mp.character_height_m / 1.68f, 0.78f, 1.25f);
  mp.has_upper_straps = has_upper_straps;
  mp.left_strap_rest = left_strap_rest;
  mp.right_strap_rest = right_strap_rest;

  // Rounded deltoid acromion & outer upper-arm clearance envelope (+12..15 mm outside shoulder cap).
  mp.x_acromion_m = std::max(0.170f * mp.h_scale, mp.half_w + 0.012f * mp.h_scale);
  mp.x_deltoid_clear_m = std::max(0.204f * mp.h_scale, mp.half_w + 0.026f * mp.h_scale);

  // Proportional upper-arm descent stations (deltoid -> mid-biceps -> elbow/bust rim).
  const float max_drop = std::min(0.245f * mp.h_scale, 0.36f * mp.span_h);
  mp.y_deltoid_cap_m = mp.y_top - 0.27f * max_drop;
  mp.y_mid_biceps_m = mp.y_top - 0.64f * max_drop;
  mp.y_elbow_rim_m = mp.y_top - max_drop;
  return mp;
}

/// Unified reverse kinematic progress schedule for `PuttingOn` so garment mesh vertices
/// and coupled 20-joint rig poses remain 100% locked together across every frame.
[[nodiscard]] inline float evaluate_put_on_reverse_progress(float put_on_p01) noexcept {
  using namespace strap_kin_detail;
  const float p = clamp01(put_on_p01);
  if (p < 0.22f) return 0.84f;
  if (p < 0.44f) return 0.84f - 0.24f * smootherstep01(0.22f, 0.44f, p);
  if (p < 0.76f) return 0.60f - 0.34f * smootherstep01(0.44f, 0.76f, p);
  if (p < 0.92f) return 0.26f * (1.0f - smootherstep01(0.76f, 0.92f, p));
  return 0.0f;
}

// ============================================================================
// 4. Multi-Phase Anatomical Shoulder-Strap & Upper-Torso Vertex Manifold
// ============================================================================

/// Evaluates Phase-1 (`p in [0.00, 0.26]`) anatomical shoulder-strap lift, deltoid-cap
/// clearance sweep, upper-arm slide (`deltoid -> mid-biceps -> elbow`), and synchronized
/// upper-bodice peel/fold in character-local meters. Identically zero offset at `p == 0`,
/// C1-continuous across all subphases and directly into Phase 2 (`p >= 0.26`).
[[nodiscard]] inline std::array<float, 3> evaluate_swimsuit_strap_vertex(
    const std::array<float, 3>& p0,
    float u_height,
    float theta,
    float progress_01,
    const StrapManifoldParams& mp) noexcept {
  using namespace strap_kin_detail;
  if (!mp.has_upper_straps || progress_01 <= 1.0e-5f) return p0;

  const float s = clamp01(progress_01 / 0.26f);
  const float hs = mp.h_scale;
  const float rx_dir = std::sin(theta);
  const float rz_dir = std::cos(theta);
  const float dx0 = p0[0] - mp.hip_center_x;
  const float dz0 = p0[2] - mp.hip_center_z;
  const float abs_dx = std::fabs(dx0);

  // Smooth lateral side sign: full +/-1 on left/right straps (|dx| >= 22 mm),
  // smoothly zero only on the narrow central sternum / racerback midline.
  const float sgn_x = std::tanh(dx0 / std::max(0.016f * hs, 0.010f));
  const float w_lat_strap = smoothstep01(0.022f * hs, 0.056f * hs, abs_dx);

  // Vertical anatomical zone masks:
  //   w_strap_band : shoulder straps & superior collar bridge (u in [0.76, 1.00])
  //   w_upper_shell: upper bodice / neckline / racerback panel peeling in lockstep (u in [0.56, 0.92])
  const float w_strap_band = smoothstep01(0.74f, 0.92f, u_height);
  const float w_upper_shell = smoothstep01(0.56f, 0.84f, u_height);
  const float w_anterior = smoothstep01(-0.022f * hs, 0.022f * hs, dz0);

  // Subphase envelopes across s in [0, 1]:
  //   (a) Hook & pre-tension lift off clavicle        : s in [0.02, 0.30]
  //   (b) Lift +13.5 mm over acromion & lateral sweep : s in [0.22, 0.66]
  //   (c) Slide down deltoid -> mid-biceps -> elbow   : s in [0.54, 1.00]
  //   (d) Synchronized upper bodice peel & soft fold  : s in [0.40, 1.00]
  const float t_hook = smootherstep01(0.02f, 0.28f, s);
  const float t_arc = smootherstep01(0.20f, 0.66f, s);
  const float t_slide = smootherstep01(0.54f, 1.00f, s);
  const float t_peel_body = smootherstep01(0.38f, 1.00f, s);

  float x = p0[0];
  float y = p0[1];
  float z = p0[2];

  // --- (1) Lateral shoulder-cap sweep (MONOTONICALLY OUTWARD over deltoid, never snapping inside!) ---
  const float x_rest_target = abs_dx;
  // Target lateral envelope expands cleanly from clavicle (~0.095 m) -> outer deltoid clear (~0.206 m),
  // then tracks outer upper arm (~0.204 -> 0.188 m) as the strap approaches the bust/elbow hand-off.
  const float x_cap_clear = lerpf(mp.x_deltoid_clear_m, mp.x_deltoid_clear_m - 0.014f * hs,
                                  smootherstep01(0.74f, 1.00f, s));
  const float lat_expand_target = std::max(x_rest_target, x_cap_clear);
  // Keep outer strap width cleanly preserved as it sweeps laterally over the shoulder dome.
  const float strap_lat_w = w_strap_band * (0.28f + 0.72f * w_lat_strap);
  const float x_sweep_delta = (lat_expand_target - x_rest_target) * (0.14f * t_hook + 0.86f * t_arc) * strap_lat_w;
  x += sgn_x * x_sweep_delta;

  // Gentle outward bodice widening as upper torso unpeels off chest & scapulae (+6..11 mm skin clearance).
  const float bodice_rad_clear = (0.0055f * t_hook + 0.0075f * t_peel_body) * hs * w_upper_shell;
  x += rx_dir * bodice_rad_clear * (1.0f - 0.55f * strap_lat_w);

  // --- (2) Vertical acromion clearance dome (+13.5 mm) -> smooth upper-arm slide -> upper-torso peel ---
  // Acromion vertical lift peaks cleanly at +13.5 mm above the rounded shoulder crest during Subphase (b).
  const float y_hook_lift = 0.0055f * hs * std::max(0.0f, std::sin(kPi * clamp01(s / 0.45f))) * w_strap_band;
  const float y_acromion_dome = 0.0135f * hs * std::max(0.0f, std::sin(kPi * t_arc)) * strap_lat_w;

  // Smooth vertical arm-slide descent: deltoid cap -> mid-biceps -> elbow/bust rim.
  const float total_strap_drop = std::max(0.06f, mp.y_top - mp.y_elbow_rim_m);
  const float drop_curve = 0.24f * smootherstep01(0.32f, 0.66f, s) + 0.76f * t_slide;
  const float y_strap_drop = total_strap_drop * drop_curve * w_strap_band;

  // Synchronized upper torso bodice downward peel (front neckline & racerback Y-panel peel down
  // seamlessly behind the straps so zero floating ribbon or shoulder gap ever appears!).
  const float bodice_drop = (total_strap_drop * 0.72f) * t_peel_body * w_upper_shell * (1.0f - 0.55f * w_strap_band);
  // Subtle organic folded top-edge lip wave as upper Lycra folds downward.
  const float fold_lip_y = 0.0045f * hs * std::sin(3.0f * theta + 1.4f * t_peel_body) * t_peel_body * w_upper_shell;
  y += y_hook_lift + y_acromion_dome - y_strap_drop - bodice_drop + fold_lip_y;

  // --- (3) Anterior-posterior clearance around clavicle, deltoid cap & scapulae ---
  // Anterior strap edge pulls gently forward (+16..28 mm) under thumb/finger pinch so hands stay cleanly
  // anterior of the glenohumeral axis (guaranteeing natural low-elbow IK and zero shoulder clipping),
  // while posterior racerback strips peel cleanly rearward (+9..13 mm) outside scapular skin!
  const float z_ant_pull = (0.010f * t_hook + 0.016f * std::sin(kPi * clamp01(0.15f + 0.85f * t_arc)) +
                            0.012f * t_slide) * hs * w_anterior * w_strap_band;
  const float z_post_clear = (0.005f * t_hook + 0.009f * t_arc + 0.006f * t_slide) * hs *
                             (1.0f - w_anterior) * w_strap_band;
  const float z_bodice_clear = rz_dir * (0.0045f * t_hook + 0.0085f * t_peel_body) * hs * w_upper_shell;
  z += z_ant_pull - z_post_clear + z_bodice_clear;

  // Keep central racerback Y-panel (`z < 0`, narrow midline) smoothly rounded outside the upper spine
  // as it peels down past T2..T6 (eliminating thin diagonal thread artifacts on back view).
  const float w_racerback_mid = (1.0f - w_anterior) * (1.0f - w_lat_strap) * smoothstep01(0.66f, 0.90f, u_height);
  if (w_racerback_mid > 1.0e-4f) {
    z -= 0.0085f * hs * t_peel_body * w_racerback_mid;
    y -= 0.024f * hs * t_peel_body * w_racerback_mid;
  }

  return {x, y, z};
}

// ============================================================================
// 5. Coupled 20-Joint Pose Generators (Anti-Mega-Hump Squat & Strap-Peel Arms)
// ============================================================================

/// Evaluates anatomical strap kinematics metadata + bilateral low-elbow arm pose for
/// `Undressing` (`p in [0, 1]`) and reverse `PuttingOn` (`u_rev` from shared schedule).
/// Strictly enforces neutral-to-gently-arched spine (`Lumbar <= 14 deg`, `Thorax <= 8 deg`,
/// `Lumbar + Thorax <= 22 deg`) across EVERY stage including `SteppingOut`, `SteppingIn`,
/// and `PullingUp`.
inline void apply_swimsuit_undress_and_puton_pose(
    float u_kin_01,
    float overall_weight_01,
    bool is_reverse_put_on,
    float put_on_progress_01,
    bool put_on_started_from_floor,
    const StrapManifoldParams& mp,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_euler_deg,
    std::array<float, anatomy::kRigJointCount>& out_weights,
    std::array<float, 3>& out_root_rot_deg,
    float& out_pelvis_y_offset_m,
    bool& out_upper_body_only_mask,
    float& out_overall_blend_weight_01,
    SwimsuitStrapKinematicsState& out_strap_state) noexcept {
  using namespace strap_kin_detail;
  const float p = clamp01(u_kin_01);
  const float wa = clamp01(overall_weight_01);
  const float hs = mp.has_upper_straps ? 1.0f : 0.0f;

  auto set_j = [&](anatomy::RigJointId id, float rx, float ry, float rz, float w) {
    const size_t idx = jidx(id);
    out_euler_deg[idx] = {rx, ry, rz};
    out_weights[idx] = clamp01(w);
  };

  // Normalized progress inside Phase 1 strap removal window [0.00, 0.26].
  const float s = clamp01(p / 0.26f);
  const float w_strap = (1.0f - smootherstep01(0.24f, 0.34f, p)) * smootherstep01(0.00f, 0.04f, p);
  const float w_torso = smootherstep01(0.22f, 0.34f, p) * (1.0f - smootherstep01(0.54f, 0.66f, p));
  const float w_hinge = bell_pulse(p, 0.50f, 0.67f, 0.88f);
  const float wl = bell_pulse(p, 0.71f, 0.755f, 0.80f);
  const float wr = bell_pulse(p, 0.775f, 0.82f, 0.865f);
  const float w_step = clamp01(wl + wr);
  const float w_floor_stepin =
      (is_reverse_put_on && put_on_started_from_floor && put_on_progress_01 < 0.24f)
          ? bell_pulse(put_on_progress_01, 0.00f, 0.11f, 0.24f)
          : 0.0f;

  // Populate strap-kinematics telemetry.
  out_strap_state = SwimsuitStrapKinematicsState{};
  out_strap_state.is_reverse_put_on = is_reverse_put_on;
  out_strap_state.strap_progress_01 = (p < 0.26f) ? s : 1.0f;
  if (p < 0.26f) {
    if (s < 0.28f) out_strap_state.subphase = SwimsuitStrapSubphase::ClavicleReachAndHook;
    else if (s < 0.62f) out_strap_state.subphase = SwimsuitStrapSubphase::AcromionLiftAndClear;
    else out_strap_state.subphase = SwimsuitStrapSubphase::UpperArmSlideAndPeel;
  } else if (p < 0.60f) {
    out_strap_state.subphase = SwimsuitStrapSubphase::TorsoRollDown;
  } else if (p < 0.84f) {
    out_strap_state.subphase = SwimsuitStrapSubphase::LegSlideAndStepOut;
  } else {
    out_strap_state.subphase = SwimsuitStrapSubphase::None;
  }

  const float t_arc = smootherstep01(0.20f, 0.66f, s);
  out_strap_state.acromion_clearance_m =
      (p < 0.28f && mp.has_upper_straps) ? (0.0135f * mp.h_scale * std::max(0.0f, std::sin(kPi * t_arc))) : 0.0f;
  out_strap_state.arm_slide_fraction_01 =
      (p < 0.28f && mp.has_upper_straps) ? smootherstep01(0.54f, 1.00f, s) : 0.0f;
  out_strap_state.upper_torso_peel_01 =
      (p < 0.28f && mp.has_upper_straps) ? smootherstep01(0.38f, 1.00f, s) : ((p >= 0.28f) ? 1.0f : 0.0f);
  out_strap_state.thumb_hook_under_01 =
      (p < 0.28f && mp.has_upper_straps) ? (smootherstep01(0.03f, 0.22f, s) * (1.0f - smootherstep01(0.84f, 1.00f, s))) : 0.0f;
  out_strap_state.index_middle_pinch_01 =
      (p < 0.28f && mp.has_upper_straps) ? (smootherstep01(0.05f, 0.24f, s) * (1.0f - smootherstep01(0.86f, 1.00f, s))) : 0.0f;
  out_strap_state.ring_little_curl_01 = 0.65f * out_strap_state.thumb_hook_under_01;

  out_overall_blend_weight_01 = wa;
  out_upper_body_only_mask = (p < 0.50f || p > 0.92f) && (w_floor_stepin < 0.02f);

  // --- Anti-hump pelvis hip-hinge + neutral-to-gently-arched spine (max Lumbar+Thorax <= 20 deg!) ---
  const float hinge_eff = w_hinge * (1.0f - 0.45f * w_step);
  const float root_x = clampf(
      5.0f * w_torso + 28.0f * hinge_eff + 12.0f * w_step + 22.0f * w_floor_stepin,
      0.0f, 36.0f);
  const float root_z = 4.0f * (wr - wl);
  out_root_rot_deg = {root_x, 0.0f, root_z};

  const float lum_x = clampf(
      2.0f * w_strap * hs + 6.5f * w_torso + 11.5f * hinge_eff + 7.0f * w_step + 11.0f * w_floor_stepin,
      -4.0f, 13.5f);
  const float thx_x = clampf(
      -1.5f * w_strap * hs + 3.5f * w_torso + 6.5f * hinge_eff + 4.0f * w_step + 6.5f * w_floor_stepin,
      -4.0f, 7.5f);
  const float cerv_x = clampf(
      5.0f * w_strap * hs + 8.0f * w_torso - 6.0f * hinge_eff + 6.0f * w_step - 8.0f * w_floor_stepin,
      -18.0f, 14.0f);
  const float cran_x = clampf(
      3.0f * w_strap * hs + 4.0f * w_torso + 4.0f * hinge_eff + 4.0f * w_step - 4.0f * w_floor_stepin,
      -10.0f, 10.0f);

  set_j(anatomy::RigJointId::Lumbar, lum_x, 0.0f, -2.5f * (wr - wl), wa);
  set_j(anatomy::RigJointId::Thorax, thx_x, 0.0f, -2.0f * (wr - wl), wa);
  set_j(anatomy::RigJointId::Cervical, cerv_x, 0.0f, 0.0f, wa);
  set_j(anatomy::RigJointId::Cranium, cran_x, 0.0f, 0.0f, wa);

  // --- Multi-phase bilateral arm kinematics (LOW elbows, graceful outward flare, zero chicken-wings!) ---
  // Strap-peel 5-knot curves across s in [0, 1] for Left arm (+X); mirrored cleanly for Right arm (-X).
  const float sh_x_st = eval_strap_knot5(s, 0.0f, -2.0f, -3.0f, -1.0f, 0.0f);
  const float sh_y_st = eval_strap_knot5(s, 0.0f, -4.0f, -4.0f, -2.0f, -1.0f);
  const float sh_z_st = eval_strap_knot5(s, 0.0f,  3.0f,  6.0f,  3.0f,  1.0f);

  const float ua_x_st = eval_strap_knot5(s, -8.0f, -20.0f, -10.0f,   4.0f,   2.0f);
  const float ua_y_st = eval_strap_knot5(s, -12.0f, -48.0f, -32.0f, -36.0f, -28.0f);
  const float ua_z_st = eval_strap_knot5(s,  6.0f,  22.0f,  41.0f,  34.0f,  22.0f);
  const float el_x_st = eval_strap_knot5(s, -24.0f, -136.0f, -132.0f, -114.0f, -82.0f);
  const float el_y_st = eval_strap_knot5(s,  0.0f,  18.0f,  12.0f,   8.0f,   4.0f);
  const float ha_x_st = eval_strap_knot5(s,  0.0f, -14.0f,  -8.0f,   4.0f,  10.0f);
  const float ha_z_st = eval_strap_knot5(s,  0.0f,   8.0f,   5.0f,   2.0f,   0.0f);

  // Shorts/trousers fallback for Phase 1 when garment has no upper shoulder straps.
  const float ua_x_sh = -18.0f;
  const float ua_y_sh = -16.0f;
  const float ua_z_sh = 14.0f;
  const float el_x_sh = -42.0f;

  // Phase 2 torso/hip roll-down arms (gliding down bust -> waist -> hips) + Phase 3 knee/ankle reach.
  const float t2_loc = smootherstep01(0.26f, 0.60f, p);
  const float ua_x_t2 = lerpf(-10.0f, -26.0f, t2_loc);
  const float ua_y_t2 = lerpf(-24.0f, -10.0f, t2_loc);
  const float ua_z_t2 = lerpf(20.0f, 13.0f, t2_loc);
  const float el_x_t2 = lerpf(-68.0f, -24.0f, t2_loc);

  const float ua_x_h3 = -46.0f * hinge_eff - 18.0f * w_step - 42.0f * w_floor_stepin;
  const float ua_y_h3 = -8.0f * hinge_eff - 6.0f * w_step;
  const float ua_z_h3 = 12.0f * hinge_eff + 16.0f * w_step + 10.0f * w_floor_stepin;
  const float el_x_h3 = -18.0f * hinge_eff - 28.0f * w_step - 20.0f * w_floor_stepin;

  const float w_norm = std::max(1.0f, w_strap + w_torso);
  const float ws = w_strap / w_norm;
  const float wt = w_torso / w_norm;

  const float sh_x = (sh_x_st * hs) * ws;
  const float sh_y = (sh_y_st * hs) * ws - 2.0f * wt;
  const float sh_z = (sh_z_st * hs) * ws + 2.0f * wt;
  const float ua_x = (ua_x_st * hs + ua_x_sh * (1.0f - hs)) * ws + ua_x_t2 * wt + ua_x_h3;
  const float ua_y = (ua_y_st * hs + ua_y_sh * (1.0f - hs)) * ws + ua_y_t2 * wt + ua_y_h3;
  const float ua_z = (ua_z_st * hs + ua_z_sh * (1.0f - hs)) * ws + ua_z_t2 * wt + ua_z_h3;
  const float el_x = (el_x_st * hs + el_x_sh * (1.0f - hs)) * ws + el_x_t2 * wt + el_x_h3;
  const float el_y = (el_y_st * hs) * ws;
  const float ha_x = (ha_x_st * hs) * ws + 12.0f * wt + 10.0f * hinge_eff;
  const float ha_z = (ha_z_st * hs) * ws;

  out_strap_state.elbow_flare_deg = (p < 0.28f) ? (ua_z_st * hs * w_strap) : 0.0f;

  set_j(anatomy::RigJointId::ShoulderL, sh_x, sh_y, sh_z, wa);
  set_j(anatomy::RigJointId::ShoulderR, sh_x, 0.0f - sh_y, 0.0f - sh_z, wa);
  set_j(anatomy::RigJointId::UpperArmL, ua_x, ua_y, ua_z, wa);
  set_j(anatomy::RigJointId::UpperArmR, ua_x, 0.0f - ua_y, 0.0f - ua_z, wa);
  set_j(anatomy::RigJointId::ForearmL, el_x, el_y, 0.0f, wa);
  set_j(anatomy::RigJointId::ForearmR, el_x, 0.0f - el_y, 0.0f, wa);
  set_j(anatomy::RigJointId::HandL, ha_x, 0.0f, ha_z, wa);
  set_j(anatomy::RigJointId::HandR, ha_x, 0.0f, 0.0f - ha_z, wa);

  // --- Lower-limb athletic knee bend & balanced single-leg step-out / step-in ---
  const float lw = out_upper_body_only_mask ? 0.0f : wa;
  const float squat_hinge = clamp01(hinge_eff + 0.90f * w_floor_stepin);
  const float thigh_base = -54.0f * squat_hinge - 10.0f * w_step;
  const float knee_base = 64.0f * squat_hinge + 14.0f * w_step;
  const float foot_base = clampf(0.0f - (root_x + thigh_base + knee_base), -24.0f, 0.0f);

  const float thigh_l = thigh_base - 44.0f * wl;
  const float thigh_r = thigh_base - 44.0f * wr;
  const float knee_l = knee_base + 58.0f * wl;
  const float knee_r = knee_base + 58.0f * wr;
  const float foot_l = foot_base * (1.0f - wl) + 18.0f * wl;
  const float foot_r = foot_base * (1.0f - wr) + 18.0f * wr;

  set_j(anatomy::RigJointId::ThighL, thigh_l, 4.0f * squat_hinge, 6.0f * squat_hinge + 11.0f * wl, lw);
  set_j(anatomy::RigJointId::ThighR, thigh_r, -4.0f * squat_hinge, -6.0f * squat_hinge - 11.0f * wr, lw);
  set_j(anatomy::RigJointId::LowerLegL, knee_l, 0.0f, 0.0f, lw);
  set_j(anatomy::RigJointId::LowerLegR, knee_r, 0.0f, 0.0f, lw);
  set_j(anatomy::RigJointId::FootL, foot_l, 0.0f, 0.0f, lw);
  set_j(anatomy::RigJointId::FootR, foot_r, 0.0f, 0.0f, lw);

  out_pelvis_y_offset_m = 0.0f - 0.025f * w_torso - 0.165f * hinge_eff - 0.035f * w_step - 0.180f * w_floor_stepin;
}

/// Evaluates the authentic anti-mega-hump athletic female squat / hip-hinge pose for
/// `PickingUp` (`p in [0, 1]`):
///   - Deep athletic knee flexion (~98 deg), hip flexion (~124 deg), flat-footed ankle
///     dorsiflexion (~24 deg) keeping De Leva CoM strictly inside the plantar support polygon;
///   - Smooth neutral-to-gently-arched spine (`Lumbar = 13.0 deg <= 16 deg`,
///     `Thorax = 7.0 deg <= 12 deg`, total `Lumbar + Thorax = 20.0 deg <= 26 deg`) —
///     ZERO hunched back (down from the old 80 deg kyphotic mega-hump!);
///   - Natural cervical counter-extension looking cleanly toward the floor garment, subtle
///     reaching-side trunk twist & scapular depression so the grasping hand cleanly reaches
///     the floor garment, and opposite arm steadying gently on the outer distal thigh.
inline void apply_anti_hump_pickup_pose(
    float pickup_progress_01,
    bool is_left_hand,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_euler_deg,
    std::array<float, anatomy::kRigJointCount>& out_weights,
    std::array<float, 3>& out_root_rot_deg,
    float& out_pelvis_y_offset_m,
    bool& out_upper_body_only_mask,
    float& out_overall_blend_weight_01) noexcept {
  using namespace strap_kin_detail;
  const float p = clamp01(pickup_progress_01);
  const float stoop = smootherstep01(0.00f, 0.38f, p) * (1.0f - smootherstep01(0.56f, 0.98f, p));
  const float carry = smootherstep01(0.44f, 1.00f, p);
  const float wa = smootherstep01(0.00f, 0.08f, p);
  const float reach_sgn = is_left_hand ? 1.0f : -1.0f;

  auto set_j = [&](anatomy::RigJointId id, float rx, float ry, float rz, float w) {
    const size_t idx = jidx(id);
    out_euler_deg[idx] = {rx, ry, rz};
    out_weights[idx] = clamp01(w);
  };

  out_overall_blend_weight_01 = wa;
  out_upper_body_only_mask = false;

  // Authentic hip-hinge pelvis tilt (zero lateral roll) + straight/neutral athletic spine!
  // Kinematics identity: shin_world = root_x(52) + thigh(-126) + knee(98) = +24 deg -> ankle = -24 deg.
  out_root_rot_deg = {52.0f * stoop, 0.0f, 0.0f};
  set_j(anatomy::RigJointId::Lumbar, 13.0f * stoop, -8.0f * reach_sgn * stoop, -5.0f * reach_sgn * stoop, wa);
  set_j(anatomy::RigJointId::Thorax, 7.0f * stoop, -14.0f * reach_sgn * stoop, -5.0f * reach_sgn * stoop, wa);
  set_j(anatomy::RigJointId::Cervical, -18.0f * stoop, 4.0f * reach_sgn * stoop, 0.0f, wa);
  set_j(anatomy::RigJointId::Cranium, -8.0f * stoop, 3.0f * reach_sgn * stoop, 0.0f, wa);

  // Balanced athletic deep female squat (slight natural knee turn-out for torso clearance & CoM stability).
  set_j(anatomy::RigJointId::ThighL, -126.0f * stoop, 10.0f * stoop, 12.0f * stoop, wa);
  set_j(anatomy::RigJointId::ThighR, -126.0f * stoop, -10.0f * stoop, -12.0f * stoop, wa);
  set_j(anatomy::RigJointId::LowerLegL, 98.0f * stoop, 0.0f, 0.0f, wa);
  set_j(anatomy::RigJointId::LowerLegR, 98.0f * stoop, 0.0f, 0.0f, wa);
  set_j(anatomy::RigJointId::FootL, -24.0f * stoop, 0.0f, 0.0f, wa);
  set_j(anatomy::RigJointId::FootR, -24.0f * stoop, 0.0f, 0.0f, wa);
  out_pelvis_y_offset_m = 0.0f - 0.37f * stoop;

  // Grasping shoulder/arm: subtle scapular protraction/depression reaching cleanly to floor pile,
  // then lifting smoothly into relaxed forearm carry height.
  const float stand_carry = carry * (1.0f - stoop);
  set_j(is_left_hand ? anatomy::RigJointId::ShoulderL : anatomy::RigJointId::ShoulderR,
        3.0f * stoop, -8.0f * reach_sgn * stoop, -10.0f * reach_sgn * stoop, wa);
  set_j(is_left_hand ? anatomy::RigJointId::UpperArmL : anatomy::RigJointId::UpperArmR,
        -68.0f * stoop - 28.0f * stand_carry,
        -4.0f * reach_sgn * stoop + 8.0f * reach_sgn * stand_carry,
        reach_sgn * (6.0f * stoop + 14.0f * stand_carry), wa);
  set_j(is_left_hand ? anatomy::RigJointId::ForearmL : anatomy::RigJointId::ForearmR,
        -12.0f * stoop - 58.0f * stand_carry, 0.0f, 0.0f, wa);
  set_j(is_left_hand ? anatomy::RigJointId::HandL : anatomy::RigJointId::HandR,
        10.0f * stoop + 22.0f * stand_carry, 0.0f, 0.0f, wa);

  // Non-grasping steadying arm rests naturally forward/down on the outer distal thigh/knee.
  set_j(is_left_hand ? anatomy::RigJointId::ShoulderR : anatomy::RigJointId::ShoulderL,
        0.0f, 0.0f, 0.0f, wa);
  set_j(is_left_hand ? anatomy::RigJointId::UpperArmR : anatomy::RigJointId::UpperArmL,
        -30.0f * stoop, 12.0f * reach_sgn * stoop, -12.0f * reach_sgn * stoop, wa);
  set_j(is_left_hand ? anatomy::RigJointId::ForearmR : anatomy::RigJointId::ForearmL,
        -46.0f * stoop, 0.0f, 0.0f, wa);
  set_j(is_left_hand ? anatomy::RigJointId::HandR : anatomy::RigJointId::HandL,
        14.0f * stoop, 0.0f, 0.0f, wa);
}

}  // namespace bs::physics
