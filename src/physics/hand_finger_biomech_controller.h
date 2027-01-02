// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Biomechanically-Realistic 10-Finger Tendon Solver & Dual-Hand Multitasking Controller.
 *
 * Pure C++23 header-only anatomical solver in `bs::physics`:
 *   1. FDP / Landsmeer Oblique Retinacular Ligament Coupling:
 *      In free air (`external_tip_contact_01 == 0`), strictly enforces
 *      `theta_DIP = clamp(0.67 * theta_PIP, 0, 78 deg)`. Passive DIP deflection emerges
 *      ONLY proportionally to `external_tip_contact_01`.
 *   2. Intrinsic vs Extrinsic Muscle Balance (`muscle_balance in [-1, +1]`):
 *      - `0.0`: Power Curl (MCP ~82 deg, PIP ~100 deg, DIP ~67 deg).
 *      - `+1.0`: Extrinsic Hook (FDS/FDP: MCP ~12 deg [8..18], PIP ~105 deg, coupled DIP).
 *      - `-1.0`: Intrinsic Plus (lumbricals/interossei: MCP ~88 deg, PIP/DIP ~0..6 deg).
 *   3. Inter-Finger Tendon Enslaving (juncturae tendinum + shared FDP belly):
 *      - Thumb (CMC 3-DoF saddle + MCP + IP) and Index retain >=95% independence.
 *      - Ring->Middle ~0.22, Ring->Little ~0.30, Middle->Ring ~0.24, Little->Ring ~0.26.
 *      - Apley/juncturae cap prevents Ring straightening past ~38 deg gap when BOTH
 *        Middle & Little are tightly flexed (>0.75).
 *      - MCP collateral ligaments attenuate finger spread by `cos(mcp_rad)`.
 *   4. Wrist/Forearm Coupling + Dual-Hand 3D Two-Bone IK & Pin/Hold Multitasking.
 *
 * Compiles identically with zero warnings under both BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace bs::physics {

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
inline constexpr bool kHandBiomechEditionFull = true;
#else
inline constexpr bool kHandBiomechEditionFull = false;
#endif

inline constexpr int kHandCount = 2;
inline constexpr int kFingersPerHand = 5;
inline constexpr int kTotalFingerCount = 10;

enum class HandSide : uint8_t { Left = 0u, Right = 1u };
enum class FingerDigit : uint8_t { Thumb = 0u, Index = 1u, Middle = 2u, Ring = 3u, Little = 4u };
enum class HandGripPreset : uint8_t {
  Relaxed = 0u, PowerFist = 1u, PrecisionPinch = 2u,
  IndexPoint = 3u, FlatTabletop = 4u, HookCarry = 5u,
  PalmBrace = 6u, CylinderGrip = 7u, DelicateTraction = 8u,
};

struct FingerControlInput {
  float curl_01 = 0.0f;                  // [0..1] flexion drive
  float muscle_balance = 0.0f;           // [-1 Intrinsic Plus .. 0 Power .. +1 Extrinsic Hook]
  float spread_s11 = 0.0f;               // [-1..+1] abduction/adduction (Thumb: CMC opposition/abd)
  float external_tip_contact_01 = 0.0f;  // [0..1] surface normal reaction enabling passive DIP delta
  float contact_dip_delta_deg = 0.0f;    // [-30..+25 deg] passive DIP/IP deflection under contact
};

struct WristForearmControl {
  float flexion_deg = 0.0f;     // [-68..+72 deg] (+ palmar flexion, - dorsal extension)
  float deviation_deg = 0.0f;   // [-20..+32 deg] (- radial, + ulnar)
  float pronation_deg = 0.0f;   // [-80..+85 deg] (- supination, + pronation)
  float tenodesis_gain = 0.10f; // [0..0.25] passive wrist-extension finger tenodesis coupling
};

struct SolvedFingerPose {
  FingerDigit digit = FingerDigit::Index;
  bool is_thumb = false;
  float cmc_opposition_deg = 0.0f;       // Thumb CMC [0..62 deg]
  float cmc_abduction_deg = 0.0f;        // Thumb CMC [0..48 deg]
  float cmc_pronation_deg = 0.0f;        // Thumb CMC coupled rotation [0..42 deg]
  float mcp_flex_deg = 0.0f;             // Thumb [0..58], Digits 2..5 [0..92]
  float pip_flex_deg = 0.0f;             // Digits 2..5 [0..108]
  float dip_flex_deg = 0.0f;             // Digits 2..5: free air == clamp(0.67*PIP, 0, 78)
  float ip_flex_deg = 0.0f;              // Thumb IP [0..74] (+ passive contact)
  float mcp_spread_deg = 0.0f;           // Collateral-attenuated MCP abduction/adduction
  float effective_curl_01 = 0.0f;
  float effective_balance = 0.0f;
  float enslaved_curl_delta = 0.0f;
  float collateral_spread_scale = 1.0f;
  float dip_coupled_deg = 0.0f;
  float dip_contact_offset_deg = 0.0f;
  bool apley_ring_cap_active = false;
};

struct HandPinState {
  bool pinned = false;
  bool manual_reach_active = false;
  std::array<float, 3> pin_world_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> pin_hand_rot{0.0f, 0.0f, 0.0f};  // [flex, dev, pron] deg
  std::array<float, 3> target_world_pos{0.0f, 0.0f, 0.0f};
  float elbow_swivel_deg = 0.0f;                        // [-75..+75 deg]
  std::array<FingerControlInput, kFingersPerHand> pinned_fingers{};
};

struct ArmIkSolution {
  bool active = false;
  bool clamped_to_max_reach = false;
  std::array<float, 3> upper_euler_deg{0.0f, 0.0f, 0.0f};
  float elbow_flex_deg = 0.0f;  // [6..144 deg] (rig X = -elbow_flex_deg)
  std::array<float, 3> elbow_world_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> wrist_world_pos{0.0f, 0.0f, 0.0f};
  float reach_error_mm = 0.0f;
  float forearm_pronation_deg = 0.0f;
  std::array<float, 3> wrist_euler_deg{0.0f, 0.0f, 0.0f};
  bool wrist_clamped = false;
};

struct WristForearmIkResult {
  WristForearmControl wrist{};
  float forearm_pron_euler_y_deg = 0.0f;           // Progressive radioulnar e[j_el][1]
  std::array<float, 3> wrist_euler_xyz_deg{0.0f, 0.0f, 0.0f};  // Skin_Hands e[j_wr] = [dev, res_tw, -sgn*flex]
  float residual_wrist_twist_deg = 0.0f;           // Strictly bounded in [-12..+12] deg
  bool clamped = false;
};

struct ArmKinematicsInput {
  std::array<float, 3> shoulder_world_pos{0.0f, 1.38f, 0.0f};
  float upper_arm_len_m = 0.305f;
  float forearm_len_m = 0.255f;
  std::array<float, 3> character_forward{0.0f, 0.0f, 1.0f};
  std::array<float, 3> character_right{1.0f, 0.0f, 0.0f};
};

struct DualArmKinematicsContext {
  ArmKinematicsInput left{
      {0.175f, 1.38f, 0.0f}, 0.305f, 0.255f, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
  ArmKinematicsInput right{
      {-0.175f, 1.38f, 0.0f}, 0.305f, 0.255f, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
};

struct SolvedHandPose {
  HandSide side = HandSide::Left;
  std::array<SolvedFingerPose, kFingersPerHand> fingers{};
  WristForearmControl wrist{};
  ArmIkSolution arm_ik{};
  bool pinned = false;
  bool apley_ring_extension_capped = false;
  float max_fdp_free_air_err_deg = 0.0f;
  float forearm_pron_euler_y_deg = 0.0f;
  std::array<float, 3> wrist_euler_xyz_deg{0.0f, 0.0f, 0.0f};
  bool wrist_rom_clamped = false;
  float max_interfinger_overlap_deg = 0.0f;
};

struct SolvedDualHandState {
  std::array<SolvedHandPose, kHandCount> hands{};

  [[nodiscard]] const SolvedFingerPose& finger(int global_idx) const noexcept {
    const int idx = std::clamp(global_idx, 0, kTotalFingerCount - 1);
    return hands[static_cast<size_t>(idx / kFingersPerHand)]
        .fingers[static_cast<size_t>(idx % kFingersPerHand)];
  }
};

namespace hand_biomech_detail {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;

inline constexpr float kFdpDipPerPipRatio = 0.67f;
inline constexpr float kDipFreeAirMaxDeg = 78.0f;
inline constexpr float kDipContactMinDeg = -18.0f;
inline constexpr float kDipContactMaxDeg = 85.0f;

inline constexpr float kPowerMcpMaxDeg = 82.0f;
inline constexpr float kPowerPipMaxDeg = 100.0f;
inline constexpr float kExtrinsicHookMcpMaxDeg = 12.0f;
inline constexpr float kExtrinsicHookPipMaxDeg = 105.0f;
inline constexpr float kIntrinsicPlusMcpMaxDeg = 88.0f;
inline constexpr float kIntrinsicPlusPipMaxDeg = 4.0f;

inline constexpr float kThumbCmcOppMaxDeg = 62.0f;
inline constexpr float kThumbCmcAbdMaxDeg = 48.0f;
inline constexpr float kThumbCmcPronRatio = 0.68f;
inline constexpr float kThumbCmcPronMaxDeg = 42.0f;
inline constexpr float kThumbMcpPowerMaxDeg = 48.0f;
inline constexpr float kThumbMcpIntrinsicMaxDeg = 58.0f;
inline constexpr float kThumbMcpHookMaxDeg = 12.0f;
inline constexpr float kThumbIpPowerMaxDeg = 64.0f;
inline constexpr float kThumbIpHookMaxDeg = 74.0f;
inline constexpr float kThumbIpIntrinsicMaxDeg = 4.0f;

inline constexpr float kApleyNeighborThreshold = 0.75f;
inline constexpr float kApleyMaxRingGapDeg = 38.0f;

inline constexpr float kWristFlexMinDeg = -68.0f, kWristFlexMaxDeg = 72.0f;
inline constexpr float kWristDevMinDeg = -20.0f, kWristDevMaxDeg = 32.0f;
inline constexpr float kForearmPronMinDeg = -80.0f, kForearmPronMaxDeg = 85.0f;
inline constexpr float kWristResidualTwistMaxDeg = 12.0f;
inline constexpr float kElbowSwivelMinDeg = -75.0f, kElbowSwivelMaxDeg = 75.0f;

inline constexpr std::array<float, 4> kMaxDigitSpreadDeg{22.0f, 12.0f, 15.0f, 24.0f};
inline constexpr std::array<float, 4> kBaseDigitFanDeg{10.5f, 2.5f, -5.0f, -13.5f};
inline constexpr std::array<float, 4> kUlnarTenodesisCascade{0.84f, 0.98f, 1.12f, 1.26f};

// Inter-finger flexor enslaving matrix [dst][src] (juncturae tendinum + shared FDP belly).
inline constexpr std::array<std::array<float, kFingersPerHand>, kFingersPerHand>
    kFlexEnslavingMatrix{{
        {0.00f, 0.02f, 0.00f, 0.00f, 0.00f},  // Thumb  (>=98% independent)
        {0.01f, 0.00f, 0.03f, 0.01f, 0.00f},  // Index  (>=95% independent)
        {0.00f, 0.05f, 0.00f, 0.22f, 0.06f},  // Middle (pulled 0.22 by Ring)
        {0.00f, 0.02f, 0.24f, 0.00f, 0.26f},  // Ring   (pulled 0.24 by Mid, 0.26 by Little)
        {0.00f, 0.00f, 0.05f, 0.30f, 0.00f},  // Little (pulled 0.30 by Ring)
    }};

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  constexpr V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  constexpr V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  constexpr V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

[[nodiscard]] inline float finite_or(float v, float fb = 0.0f) noexcept {
  return std::isfinite(v) ? v : fb;
}
[[nodiscard]] inline float clamp_f(float v, float lo, float hi) noexcept {
  return std::clamp(finite_or(v, lo), lo, hi);
}
[[nodiscard]] inline float clamp01(float v) noexcept { return clamp_f(v, 0.0f, 1.0f); }
[[nodiscard]] inline float lerp_f(float a, float b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] inline V3 to_v3(const std::array<float, 3>& a) noexcept {
  return {finite_or(a[0]), finite_or(a[1]), finite_or(a[2])};
}
[[nodiscard]] inline std::array<float, 3> from_v3(const V3& v) noexcept {
  return {finite_or(v.x), finite_or(v.y), finite_or(v.z)};
}
[[nodiscard]] inline float dot3(const V3& a, const V3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float len3(const V3& a) noexcept {
  return std::sqrt(std::max(0.0f, dot3(a, a)));
}
[[nodiscard]] inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fb;
}
[[nodiscard]] inline V3 rotate_vec_axis(const V3& v, const V3& u, float rad) noexcept {
  const float c = std::cos(rad), s = std::sin(rad);
  return v * c + cross3(u, v) * s + u * (dot3(u, v) * (1.0f - c));
}

[[nodiscard]] inline std::array<float, 3> basis_to_euler_xyz_deg(
    const V3& c0, const V3& c1, const V3& c2) noexcept {
  const float ry = std::asin(std::clamp(-c0.z, -1.0f, 1.0f));
  const float cy = std::cos(ry);
  const float rx = (std::fabs(cy) > 1e-4f) ? std::atan2(c1.z, c2.z) : std::atan2(-c2.y, c1.y);
  const float rz = (std::fabs(cy) > 1e-4f) ? std::atan2(c0.y, c0.x) : 0.0f;
  return {rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg};
}

inline void damp_spring_step(
    float& cur, float& vel, float target, float dt, float smooth_time) noexcept {
  const float safe_dt = clamp_f(dt, 0.0001f, 0.1f);
  const float omega = 2.0f / std::max(0.015f, smooth_time);
  const float x = omega * safe_dt;
  const float exp_f = 1.0f / (1.0f + x + 0.48f * x * x + 0.235f * x * x * x);
  const float ch = cur - target;
  const float tmp = (vel + omega * ch) * safe_dt;
  cur = finite_or(target + (ch + tmp) * exp_f, target);
  vel = finite_or((vel - omega * tmp) * exp_f, 0.0f);
}

[[nodiscard]] inline FingerControlInput sanitize_finger(const FingerControlInput& in) noexcept {
  return {
      clamp01(in.curl_01),
      clamp_f(in.muscle_balance, -1.0f, 1.0f),
      clamp_f(in.spread_s11, -1.0f, 1.0f),
      clamp01(in.external_tip_contact_01),
      clamp_f(in.contact_dip_delta_deg, -30.0f, 25.0f),
  };
}

[[nodiscard]] inline float smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] inline WristForearmControl sanitize_wrist(
    const WristForearmControl& in, bool* out_clamped = nullptr) noexcept {
  const float raw_fl = finite_or(in.flexion_deg, 0.0f);
  const float raw_dv = finite_or(in.deviation_deg, 0.0f);
  const float raw_pr = finite_or(in.pronation_deg, 0.0f);
  float fl = clamp_f(raw_fl, kWristFlexMinDeg, kWristFlexMaxDeg);
  float dv = clamp_f(raw_dv, kWristDevMinDeg, kWristDevMaxDeg);
  const float pr = clamp_f(raw_pr, kForearmPronMinDeg, kForearmPronMaxDeg);
  bool clamped = (std::fabs(fl - raw_fl) > 1e-3f) ||
                 (std::fabs(dv - raw_dv) > 1e-3f) ||
                 (std::fabs(pr - raw_pr) > 1e-3f);
  // Coupled Kapandji dart-thrower elliptical ROM envelope (tightens cleanly at extreme pronation/supination).
  const float pron_atten = 1.0f - 0.16f * smooth01(60.0f, 85.0f, std::fabs(pr));
  const float fl_lim = ((fl >= 0.0f) ? kWristFlexMaxDeg : std::fabs(kWristFlexMinDeg)) * pron_atten;
  const float dv_lim = ((dv >= 0.0f) ? kWristDevMaxDeg : std::fabs(kWristDevMinDeg)) * pron_atten;
  const float nf = fl / std::max(1.0f, fl_lim);
  const float nd = dv / std::max(1.0f, dv_lim);
  const float r2 = nf * nf + nd * nd;
  if (r2 > 1.0f) {
    const float inv_r = 1.0f / std::sqrt(r2);
    fl *= inv_r;
    dv *= inv_r;
    clamped = true;
  }
  if (out_clamped) *out_clamped = clamped;
  return {fl, dv, pr, clamp_f(in.tenodesis_gain, 0.0f, 0.25f)};
}

/// Extracts exact signed axial twist (deg) around +Y from an orthonormal 3x3 basis `(c0, c1, c2)`
/// via Shepperd quaternion swing-twist decomposition (zero Euler gimbal-lock flips!).
[[nodiscard]] inline float extract_basis_twist_y_deg(
    const V3& c0, const V3& c1, const V3& c2) noexcept {
  const float m00 = c0.x, m10 = c0.y, m20 = c0.z;
  const float m01 = c1.x, m11 = c1.y, m21 = c1.z;
  const float m02 = c2.x, m12 = c2.y, m22 = c2.z;
  const float tr = m00 + m11 + m22;
  float qw = 1.0f, qy = 0.0f;
  if (tr > 0.0f) {
    const float s = std::sqrt(tr + 1.0f) * 2.0f;
    qw = 0.25f * s; qy = (m02 - m20) / s;
  } else if (m00 > m11 && m00 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22)) * 2.0f;
    qw = (m21 - m12) / s; qy = (m01 + m10) / s;
  } else if (m11 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22)) * 2.0f;
    qw = (m02 - m20) / s; qy = 0.25f * s;
  } else {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11)) * 2.0f;
    qw = (m10 - m01) / s; qy = (m12 + m21) / s;
  }
  return 2.0f * std::atan2(qy, qw) * kRad2Deg;
}

}  // namespace hand_biomech_detail

/// Smooth C2 progressive forearm pronation/supination roll distribution along the distal 60% of the
/// forearm (`t = 0` elbow -> `t = 1` wrist cuff), matching our wrist-to-forearm skinning curve.
[[nodiscard]] inline float evaluate_progressive_forearm_twist_01(float t_elbow_to_wrist_01) noexcept {
  if (t_elbow_to_wrist_01 <= 0.36001f) return 0.0f;
  if (t_elbow_to_wrist_01 >= 0.95999f) return 1.0f;
  const float u = hand_biomech_detail::clamp01((t_elbow_to_wrist_01 - 0.36f) / 0.60f);
  return u * u * u * (10.0f - 15.0f * u + 6.0f * u * u);
}

/// Clamps any anatomical `(flexion, deviation, pronation)` control strictly inside Kapandji's
/// coupled elliptical physiological wrist & radioulnar ROM envelope.
[[nodiscard]] inline WristForearmControl clamp_wrist_forearm_physiological(
    const WristForearmControl& in, bool* out_clamped = nullptr) noexcept {
  return hand_biomech_detail::sanitize_wrist(in, out_clamped);
}

/// Solves forearm pronation/supination + radiocarpal wrist flexion/deviation from a desired 3D palm
/// normal and distal finger direction using true quaternion swing-twist decomposition and strict
/// Kapandji physiological ROM clamping so hands can NEVER twist backwards or hyper-pronate.
[[nodiscard]] inline WristForearmIkResult solve_wrist_forearm_ik_clamped(
    HandSide side,
    const std::array<float, 3>& forearm_distal_dir_w,
    const std::array<float, 3>& forearm_dorsal_ref_w,
    const std::array<float, 3>& desired_palm_normal_w,
    const std::array<float, 3>& desired_finger_dir_w,
    float tenodesis_gain = 0.10f) noexcept {
  using namespace hand_biomech_detail;
  WristForearmIkResult res{};
  const float sgn = (side == HandSide::Left) ? 1.0f : -1.0f;

  // Orthonormal neutral forearm frame matching `Skin_Hands` rest axes:
  //   c0 = +X (sgn * dorsal), c1 = +Y (proximal = -forearm_distal), c2 = +Z (radial/thumb).
  const V3 f_c1 = norm3(to_v3(forearm_distal_dir_w) * -1.0f, {0.0f, 1.0f, 0.0f});
  V3 f_dors = to_v3(forearm_dorsal_ref_w);
  f_dors = f_dors - f_c1 * dot3(f_dors, f_c1);
  if (len3(f_dors) < 1e-4f) f_dors = cross3(f_c1, V3{0.0f, 0.0f, 1.0f});
  if (len3(f_dors) < 1e-4f) f_dors = cross3(f_c1, V3{1.0f, 0.0f, 0.0f});
  const V3 f_c0 = norm3(f_dors) * sgn;
  const V3 f_c2 = norm3(cross3(f_c0, f_c1));

  // Orthonormal desired hand frame in the identical Skin_Hands convention:
  //   h_c0 = -sgn * palm_normal (dorsal * sgn), h_c1 = -finger_dir (proximal), h_c2 = cross(h_c0, h_c1).
  const V3 h_c1 = norm3(to_v3(desired_finger_dir_w) * -1.0f, f_c1);
  V3 h_palm = to_v3(desired_palm_normal_w);
  h_palm = h_palm - h_c1 * dot3(h_palm, h_c1);
  if (len3(h_palm) < 1e-4f) h_palm = f_c0 * -sgn;
  const V3 h_c0 = norm3(h_palm) * -sgn;
  const V3 h_c2 = norm3(cross3(h_c0, h_c1));

  // Relative rotation `R_rel = F^T * H` mapping neutral hand into desired hand in forearm-local coords.
  auto to_fore = [&](const V3& w) noexcept -> V3 {
    return {dot3(f_c0, w), dot3(f_c1, w), dot3(f_c2, w)};
  };
  const V3 r0 = to_fore(h_c0), r1 = to_fore(h_c1), r2 = to_fore(h_c2);

  // True quaternion swing-twist axial roll around forearm +Y:
  //   `pron_deg = -sgn * raw_ry_deg` (+ pronation, - supination).
  const float raw_ry_deg = extract_basis_twist_y_deg(r0, r1, r2);
  const float raw_pron_deg = -sgn * raw_ry_deg;
  // Transfer 88% of axial twist smoothly onto progressive radioulnar forearm pronation/supination,
  // clamping strictly inside [-80 supination .. +85 pronation] so hands NEVER flip backwards!
  const float target_fore_pron = raw_pron_deg * 0.88f;
  const float fore_pron_deg = clamp_f(target_fore_pron, kForearmPronMinDeg, kForearmPronMaxDeg);
  bool any_clamped = (std::fabs(fore_pron_deg - target_fore_pron) > 0.25f) ||
                     (raw_pron_deg < kForearmPronMinDeg - 2.0f) ||
                     (raw_pron_deg > kForearmPronMaxDeg + 2.0f);

  // Remove applied forearm pronation (`R_swing = R_y(-fore_ry) * R_rel`) to extract pure wrist flexion & deviation.
  const float fore_ry_deg = -sgn * fore_pron_deg;
  const V3 y_ax{0.0f, 1.0f, 0.0f};
  const V3 s0 = rotate_vec_axis(r0, y_ax, -fore_ry_deg * kDeg2Rad);
  const V3 s1 = rotate_vec_axis(r1, y_ax, -fore_ry_deg * kDeg2Rad);
  const V3 s2 = rotate_vec_axis(r2, y_ax, -fore_ry_deg * kDeg2Rad);
  const auto sw_e = basis_to_euler_xyz_deg(s0, s1, s2);

  // In Skin_Hands local convention: sw_e[0] = deviation (+ulnar/-radial), sw_e[1] = residual twist,
  // -sgn * sw_e[2] = flexion (+palmar/-dorsal).
  const float raw_res_tw = sw_e[1];
  const float res_tw = clamp_f(raw_res_tw, -kWristResidualTwistMaxDeg, kWristResidualTwistMaxDeg);
  if (std::fabs(res_tw - raw_res_tw) > 0.25f) any_clamped = true;

  bool rom_clamped = false;
  WristForearmControl w_raw{};
  w_raw.flexion_deg = -sgn * sw_e[2];
  w_raw.deviation_deg = sw_e[0];
  w_raw.pronation_deg = fore_pron_deg;
  w_raw.tenodesis_gain = tenodesis_gain;
  res.wrist = sanitize_wrist(w_raw, &rom_clamped);
  res.forearm_pron_euler_y_deg = -sgn * res.wrist.pronation_deg;
  res.residual_wrist_twist_deg = res_tw;
  res.wrist_euler_xyz_deg = {res.wrist.deviation_deg, res_tw, -sgn * res.wrist.flexion_deg};
  res.clamped = any_clamped || rom_clamped;
  return res;
}

[[nodiscard]] inline std::array<FingerControlInput, kFingersPerHand> make_hand_grip_preset(
    HandGripPreset preset) noexcept {
  switch (preset) {
    case HandGripPreset::PowerFist:
      return {{{0.86f, 0.05f, 0.82f, 0, 0}, {1.0f, 0, 0, 0, 0}, {1.0f, 0, 0, 0, 0},
               {1.0f, 0, 0, 0, 0}, {1.0f, 0, 0, 0, 0}}};
    case HandGripPreset::PrecisionPinch:
      return {{{0.54f, -0.15f, 0.94f, 0.25f, -4.0f}, {0.60f, 0.08f, -0.12f, 0.25f, -3.0f},
               {0.36f, 0, 0.06f, 0, 0}, {0.46f, 0, -0.04f, 0, 0}, {0.56f, 0, -0.10f, 0, 0}}};
    case HandGripPreset::IndexPoint:
      return {{{0.66f, 0, 0.72f, 0, 0}, {0.0f, 0, 0.04f, 0, 0},
               {0.96f, 0, 0, 0, 0}, {0.98f, 0, 0, 0, 0}, {0.98f, 0, 0, 0, 0}}};
    case HandGripPreset::FlatTabletop:
      return {{{0.48f, -0.85f, 0.42f, 0, 0}, {0.95f, -1.0f, 0, 0, 0},
               {0.95f, -1.0f, 0, 0, 0}, {0.95f, -1.0f, 0, 0, 0}, {0.95f, -1.0f, 0, 0, 0}}};
    case HandGripPreset::HookCarry:
      return {{{0.26f, 0.50f, 0.30f, 0, 0}, {0.96f, 1.0f, 0, 0, 0},
               {0.96f, 1.0f, 0, 0, 0}, {0.96f, 1.0f, 0, 0, 0}, {0.96f, 1.0f, 0, 0, 0}}};
    case HandGripPreset::PalmBrace:
      // Open thigh/surface bracing posture: relaxed palm arch, subtle radial-ulnar cascade, flat opposed thumb.
      return {{{0.16f, -0.25f, 0.28f, 0.20f, -4.0f}, {0.14f, -0.35f, 0.14f, 0.20f, -3.0f},
               {0.18f, -0.35f, 0.04f, 0.20f, -3.0f}, {0.22f, -0.30f, -0.06f, 0.20f, -3.0f},
               {0.26f, -0.25f, -0.14f, 0.20f, -3.0f}}};
    case HandGripPreset::CylinderGrip:
      // Ergonomic cylindrical bar/ankle/wheel grasp with progressive ulnar cascade & strong thumb opposition.
      return {{{0.62f, 0.05f, 0.84f, 0.30f, -3.0f}, {0.66f, 0.12f, 0.08f, 0.30f, -2.0f},
               {0.74f, 0.10f, 0.00f, 0.30f, -2.0f}, {0.80f, 0.08f, -0.06f, 0.30f, -2.0f},
               {0.84f, 0.08f, -0.12f, 0.30f, -2.0f}}};
    case HandGripPreset::DelicateTraction:
      // Delicate V-spread thumb+index precision hold while middle/ring/little curl softly out of the sightline.
      return {{{0.28f, -0.18f, 0.52f, 0.20f, -3.0f}, {0.22f, -0.20f, 0.36f, 0.20f, -2.0f},
               {0.68f, 0.08f, -0.06f, 0, 0}, {0.78f, 0.05f, -0.08f, 0, 0},
               {0.84f, 0.05f, -0.12f, 0, 0}}};
    case HandGripPreset::Relaxed:
    default:
      return {{{0.14f, 0, 0.12f, 0, 0}, {0.16f, 0, 0.08f, 0, 0},
               {0.22f, 0, 0, 0, 0}, {0.28f, 0, -0.05f, 0, 0}, {0.34f, 0, -0.10f, 0, 0}}};
  }
}

[[nodiscard]] inline constexpr std::string_view hand_grip_preset_name(
    HandGripPreset preset) noexcept {
  switch (preset) {
    case HandGripPreset::Relaxed: return "Relaxed";
    case HandGripPreset::PowerFist: return "PowerFist";
    case HandGripPreset::PrecisionPinch: return "PrecisionPinch";
    case HandGripPreset::IndexPoint: return "IndexPoint";
    case HandGripPreset::FlatTabletop: return "FlatTabletop";
    case HandGripPreset::HookCarry: return "HookCarry";
    case HandGripPreset::PalmBrace: return "PalmBrace";
    case HandGripPreset::CylinderGrip: return "CylinderGrip";
    case HandGripPreset::DelicateTraction: return "DelicateTraction";
  }
  return "Relaxed";
}

/// Analytical 2-bone arm IK (`Shoulder -> Elbow -> Wrist`) with swivel pole orbit.
[[nodiscard]] inline ArmIkSolution solve_arm_two_bone_ik(
    HandSide side, const ArmKinematicsInput& arm,
    const std::array<float, 3>& target_world_pos, float elbow_swivel_deg = 0.0f) noexcept {
  using namespace hand_biomech_detail;
  ArmIkSolution out{};
  out.active = true;

  const float sgn = (side == HandSide::Left) ? 1.0f : -1.0f;
  const V3 p_sh = to_v3(arm.shoulder_world_pos);
  const V3 p_tgt = to_v3(target_world_pos);
  const float L1 = clamp_f(arm.upper_arm_len_m, 0.14f, 0.48f);
  const float L2 = clamp_f(arm.forearm_len_m, 0.12f, 0.44f);
  const float swivel_rad = clamp_f(elbow_swivel_deg, kElbowSwivelMinDeg, kElbowSwivelMaxDeg) * kDeg2Rad;

  const V3 to_t = p_tgt - p_sh;
  float dist = len3(to_t);
  const float max_r = (L1 + L2) * 0.992f;
  const float min_r = std::fabs(L1 - L2) + 0.045f;
  if (dist > max_r) { dist = max_r; out.clamped_to_max_reach = true; }
  else if (dist < min_r) dist = min_r;
  const V3 t_dir = norm3(to_t, {0.0f, -1.0f, 0.0f});

  const V3 ch_fwd = norm3(to_v3(arm.character_forward), {0.0f, 0.0f, 1.0f});
  const V3 ch_rgt = norm3(to_v3(arm.character_right), {1.0f, 0.0f, 0.0f});
  const V3 base_pole = norm3(ch_rgt * (sgn * 0.56f) + V3{0.0f, -0.68f, 0.0f} - ch_fwd * 0.48f);
  const V3 swiv = rotate_vec_axis(base_pole, t_dir, sgn * swivel_rad);
  V3 bend_n = swiv - t_dir * dot3(swiv, t_dir);
  if (len3(bend_n) < 1e-4f) bend_n = cross3(t_dir, V3{0.0f, 0.0f, 1.0f});
  if (len3(bend_n) < 1e-4f) bend_n = cross3(t_dir, V3{1.0f, 0.0f, 0.0f});
  bend_n = norm3(bend_n);

  const float cos_a = std::clamp((L1 * L1 + dist * dist - L2 * L2) / (2.0f * L1 * dist), -1.0f, 1.0f);
  const float sin_a = std::sqrt(std::max(0.0f, 1.0f - cos_a * cos_a));
  const V3 u_des = norm3(t_dir * cos_a + bend_n * sin_a);
  const V3 p_el = p_sh + u_des * L1;
  const V3 p_wr = p_sh + t_dir * dist;
  const V3 v_des = norm3(p_wr - p_el);
  const float beta_deg = std::clamp(std::acos(std::clamp(dot3(u_des, v_des), -1.0f, 1.0f)) * kRad2Deg, 6.0f, 144.0f);

  V3 x_des = cross3(u_des, v_des) * -1.0f;
  if (len3(x_des) < 1e-4f) x_des = cross3(u_des, bend_n) * -1.0f;
  const V3 y_des = u_des * -1.0f;
  x_des = norm3(x_des - y_des * dot3(x_des, y_des));
  const V3 z_des = norm3(cross3(x_des, y_des));

  out.upper_euler_deg = basis_to_euler_xyz_deg(x_des, y_des, z_des);
  // Enforce physiological humeral internal/external axial rotation bounds to prevent backward shoulder snap.
  const float hum_lo = (side == HandSide::Left) ? -70.0f : -85.0f;
  const float hum_hi = (side == HandSide::Left) ? 85.0f : 70.0f;
  out.upper_euler_deg[1] = clamp_f(out.upper_euler_deg[1], hum_lo, hum_hi);
  out.elbow_flex_deg = beta_deg;
  out.elbow_world_pos = from_v3(p_el);
  out.wrist_world_pos = from_v3(p_wr);
  out.reach_error_mm = len3(p_wr - p_tgt) * 1000.0f;
  return out;
}

/// Combined 2-bone arm IK + physiological clamped forearm pronation & radiocarpal wrist orientation solver.
[[nodiscard]] inline ArmIkSolution solve_arm_and_wrist_ik(
    HandSide side, const ArmKinematicsInput& arm,
    const std::array<float, 3>& target_world_pos,
    const std::array<float, 3>& desired_palm_normal_w,
    const std::array<float, 3>& desired_finger_dir_w,
    float elbow_swivel_deg = 0.0f) noexcept {
  using namespace hand_biomech_detail;
  ArmIkSolution out = solve_arm_two_bone_ik(side, arm, target_world_pos, elbow_swivel_deg);
  const float sgn = (side == HandSide::Left) ? 1.0f : -1.0f;
  const V3 p_el = to_v3(out.elbow_world_pos);
  const V3 p_wr = to_v3(out.wrist_world_pos);
  const V3 f_dist = norm3(p_wr - p_el, {0.0f, -1.0f, 0.0f});
  const V3 ch_rgt = norm3(to_v3(arm.character_right), {1.0f, 0.0f, 0.0f});
  const auto wr_ik = solve_wrist_forearm_ik_clamped(
      side, from_v3(f_dist), from_v3(ch_rgt * sgn), desired_palm_normal_w, desired_finger_dir_w);
  out.forearm_pronation_deg = wr_ik.wrist.pronation_deg;
  out.wrist_euler_deg = wr_ik.wrist_euler_xyz_deg;
  out.wrist_clamped = wr_ik.clamped;
  return out;
}

/// Solves all 5 digits on one hand under strict human tendon biomechanics.
[[nodiscard]] inline SolvedHandPose solve_single_hand_biomech(
    HandSide side,
    const std::array<FingerControlInput, kFingersPerHand>& raw_inputs,
    const WristForearmControl& raw_wrist) noexcept {
  using namespace hand_biomech_detail;
  SolvedHandPose out{};
  out.side = side;
  const float sgn = (side == HandSide::Left) ? 1.0f : -1.0f;
  bool wrist_clamped = false;
  out.wrist = sanitize_wrist(raw_wrist, &wrist_clamped);
  out.wrist_rom_clamped = wrist_clamped;
  out.forearm_pron_euler_y_deg = -sgn * out.wrist.pronation_deg;
  out.wrist_euler_xyz_deg = {out.wrist.deviation_deg, 0.0f, -sgn * out.wrist.flexion_deg};

  std::array<FingerControlInput, kFingersPerHand> inp{};
  for (int i = 0; i < kFingersPerHand; ++i) {
    inp[static_cast<size_t>(i)] = sanitize_finger(raw_inputs[static_cast<size_t>(i)]);
  }
  const float tenodesis_bias = (-out.wrist.flexion_deg / 68.0f) * out.wrist.tenodesis_gain;

  // Step 1: Inter-finger flexor enslaving (juncturae tendinum + shared FDP belly) + ulnar tenodesis cascade.
  std::array<float, kFingersPerHand> c_eff{}, b_eff{}, enslave_delta{};
  for (int i = 0; i < kFingersPerHand; ++i) {
    const auto ui = static_cast<size_t>(i);
    const float ci = inp[ui].curl_01;
    float pull = 0.0f, pull_bal_sum = 0.0f;
    for (int j = 0; j < kFingersPerHand; ++j) {
      if (i == j) continue;
      const auto uj = static_cast<size_t>(j);
      const float w = kFlexEnslavingMatrix[ui][uj];
      if (w <= 0.0f) continue;
      const float contrib = w * std::max(0.0f, inp[uj].curl_01 - ci);
      pull += contrib;
      pull_bal_sum += contrib * inp[uj].muscle_balance;
    }
    const float teno_scale = (i == 0) ? 0.0f : kUlnarTenodesisCascade[static_cast<size_t>(i - 1)];
    const float base_c = (i == 0) ? ci : clamp01(ci + tenodesis_bias * teno_scale * (1.0f - 0.5f * ci));
    const float ec = clamp01(base_c + pull);
    c_eff[ui] = ec;
    enslave_delta[ui] = std::max(0.0f, ec - base_c);
    b_eff[ui] = (pull > 1e-4f && ec > 1e-4f)
                    ? clamp_f(lerp_f(inp[ui].muscle_balance, pull_bal_sum / pull,
                                     std::clamp(pull / ec, 0.0f, 0.75f)), -1.0f, 1.0f)
                    : inp[ui].muscle_balance;
  }

  // Step 2: Thumb (0) — 3-DoF CMC saddle (with Kapandji conical ROM guard) + MCP + IP.
  {
    SolvedFingerPose& th = out.fingers[0];
    th.digit = FingerDigit::Thumb;
    th.is_thumb = true;
    const float c = c_eff[0], b = b_eff[0], sp = inp[0].spread_s11;
    const float opp_base = 34.0f * c;
    float cmc_opp = std::clamp(
        (sp >= 0.0f) ? lerp_f(opp_base, kThumbCmcOppMaxDeg, sp) : (opp_base * (1.0f + sp)),
        0.0f, kThumbCmcOppMaxDeg);
    const float abd_base = 12.0f + 26.0f * c;
    float cmc_abd = std::clamp(
        (sp >= 0.0f) ? lerp_f(abd_base, kThumbCmcAbdMaxDeg, sp) : lerp_f(abd_base, 4.0f, -sp),
        0.0f, kThumbCmcAbdMaxDeg);
    // Kapandji CMC saddle elliptical cone prevents hyper-opposition + hyper-abduction web collapse.
    const float opp_n = cmc_opp / kThumbCmcOppMaxDeg;
    const float abd_n = (cmc_abd - 24.0f) / 26.0f;
    const float cmc_r2 = opp_n * opp_n + abd_n * abd_n;
    if (cmc_r2 > 1.15f) {
      const float sc = std::sqrt(1.15f / cmc_r2);
      cmc_opp *= sc;
      cmc_abd = std::clamp(24.0f + (cmc_abd - 24.0f) * sc, 4.0f, kThumbCmcAbdMaxDeg);
    }
    th.cmc_opposition_deg = cmc_opp;
    th.cmc_abduction_deg = cmc_abd;
    th.cmc_pronation_deg = std::clamp(th.cmc_opposition_deg * kThumbCmcPronRatio, 0.0f, kThumbCmcPronMaxDeg);
    const float mcp_max = (b >= 0.0f) ? lerp_f(kThumbMcpPowerMaxDeg, kThumbMcpHookMaxDeg, b)
                                      : lerp_f(kThumbMcpPowerMaxDeg, kThumbMcpIntrinsicMaxDeg, -b);
    const float ip_max = (b >= 0.0f) ? lerp_f(kThumbIpPowerMaxDeg, kThumbIpHookMaxDeg, b)
                                     : lerp_f(kThumbIpPowerMaxDeg, kThumbIpIntrinsicMaxDeg, -b);
    th.mcp_flex_deg = std::clamp(c * mcp_max, 0.0f, kThumbMcpIntrinsicMaxDeg);
    const float ip_free = std::clamp(c * ip_max, 0.0f, kThumbIpHookMaxDeg);
    const float contact = inp[0].external_tip_contact_01;
    th.ip_flex_deg = (contact <= 0.0f)
                         ? ip_free
                         : std::clamp(ip_free + inp[0].contact_dip_delta_deg * contact, -24.0f, 82.0f);
    th.dip_coupled_deg = ip_free;
    th.dip_contact_offset_deg = th.ip_flex_deg - ip_free;
    th.effective_curl_01 = c;
    th.effective_balance = b;
    th.enslaved_curl_delta = enslave_delta[0];
  }

  // Step 3: Digits 2..5 (Index..Little) — Intrinsic Plus <-> Power Curl <-> Extrinsic Hook.
  for (int f = 1; f < kFingersPerHand; ++f) {
    const auto uf = static_cast<size_t>(f);
    SolvedFingerPose& fp = out.fingers[uf];
    fp.digit = static_cast<FingerDigit>(f);
    const float c = c_eff[uf], b = b_eff[uf];
    const float mcp_max = (b >= 0.0f) ? lerp_f(kPowerMcpMaxDeg, kExtrinsicHookMcpMaxDeg, b)
                                      : lerp_f(kPowerMcpMaxDeg, kIntrinsicPlusMcpMaxDeg, -b);
    const float pip_max = (b >= 0.0f) ? lerp_f(kPowerPipMaxDeg, kExtrinsicHookPipMaxDeg, b)
                                      : lerp_f(kPowerPipMaxDeg, kIntrinsicPlusPipMaxDeg, -b);
    fp.mcp_flex_deg = std::clamp(c * mcp_max, 0.0f, 92.0f);
    fp.pip_flex_deg = std::clamp(c * pip_max, 0.0f, 108.0f);
    fp.effective_curl_01 = c;
    fp.effective_balance = b;
    fp.enslaved_curl_delta = enslave_delta[uf];
  }

  // Step 4: Apley / Juncturae Tendinum Ring Extension Cap when BOTH Middle & Little > 0.75.
  const float min_ml_curl = std::min(inp[2].curl_01, inp[4].curl_01);
  if (min_ml_curl > kApleyNeighborThreshold) {
    const float ring_mcp_floor = std::max(
        0.0f, std::min(out.fingers[2].mcp_flex_deg, out.fingers[4].mcp_flex_deg) - kApleyMaxRingGapDeg);
    const float ring_pip_floor = std::max(
        0.0f, std::min(out.fingers[2].pip_flex_deg, out.fingers[4].pip_flex_deg) - kApleyMaxRingGapDeg);
    SolvedFingerPose& ring = out.fingers[3];
    if (ring.mcp_flex_deg < ring_mcp_floor || ring.pip_flex_deg < ring_pip_floor) {
      ring.mcp_flex_deg = std::max(ring.mcp_flex_deg, ring_mcp_floor);
      ring.pip_flex_deg = std::max(ring.pip_flex_deg, ring_pip_floor);
      ring.effective_curl_01 = std::max(ring.effective_curl_01, min_ml_curl - 0.35f);
      ring.apley_ring_cap_active = true;
      out.apley_ring_extension_capped = true;
    }
  }

  // Step 5: Strict FDP / Landsmeer DIP coupling + MCP collateral ligament spread attenuation.
  float max_free_err = 0.0f;
  for (int f = 1; f < kFingersPerHand; ++f) {
    const auto uf = static_cast<size_t>(f);
    SolvedFingerPose& fp = out.fingers[uf];
    const float dip_coupled = std::clamp(kFdpDipPerPipRatio * fp.pip_flex_deg, 0.0f, kDipFreeAirMaxDeg);
    const float contact = inp[uf].external_tip_contact_01;
    if (contact <= 0.0f) {
      fp.dip_flex_deg = dip_coupled;
      fp.dip_contact_offset_deg = 0.0f;
      max_free_err = std::max(max_free_err, std::fabs(fp.dip_flex_deg - dip_coupled));
    } else {
      fp.dip_flex_deg = std::clamp(
          dip_coupled + inp[uf].contact_dip_delta_deg * contact, kDipContactMinDeg, kDipContactMaxDeg);
      fp.dip_contact_offset_deg = fp.dip_flex_deg - dip_coupled;
    }
    fp.dip_coupled_deg = dip_coupled;
    const float collat = std::max(0.0f, std::cos(std::clamp(fp.mcp_flex_deg, 0.0f, 90.0f) * kDeg2Rad));
    fp.collateral_spread_scale = collat;
    fp.mcp_spread_deg = inp[uf].spread_s11 * kMaxDigitSpreadDeg[static_cast<size_t>(f - 1)] * collat;
  }
  // Step 6: Inter-finger splay anti-collision guard (prevents adjacent digits 2..5 from crossing under adduction).
  constexpr float kMinInterDigitSepDeg = 3.5f;
  float max_ov = 0.0f;
  for (int pass = 0; pass < 16; ++pass) {
    for (int f = 1; f < kFingersPerHand - 1; ++f) {
      const auto ua = static_cast<size_t>(f), ub = static_cast<size_t>(f + 1);
      const float fan_a = kBaseDigitFanDeg[static_cast<size_t>(f - 1)] + out.fingers[ua].mcp_spread_deg;
      const float fan_b = kBaseDigitFanDeg[static_cast<size_t>(f)] + out.fingers[ub].mcp_spread_deg;
      const float gap = fan_a - fan_b;
      if (gap < kMinInterDigitSepDeg) {
        const float fix = 0.5f * (kMinInterDigitSepDeg - gap);
        out.fingers[ua].mcp_spread_deg += fix;
        out.fingers[ub].mcp_spread_deg -= fix;
      }
    }
  }
  for (int f = 1; f < kFingersPerHand - 1; ++f) {
    const float fan_a = kBaseDigitFanDeg[static_cast<size_t>(f - 1)] + out.fingers[static_cast<size_t>(f)].mcp_spread_deg;
    const float fan_b = kBaseDigitFanDeg[static_cast<size_t>(f)] + out.fingers[static_cast<size_t>(f + 1)].mcp_spread_deg;
    max_ov = std::max(max_ov, std::max(0.0f, kMinInterDigitSepDeg - (fan_a - fan_b)));
  }
  out.max_interfinger_overlap_deg = max_ov;
  out.max_fdp_free_air_err_deg = max_free_err;
  return out;
}

/// Stateful 10-finger & dual-hand multitasking biomechanical controller.
class HandFingerBiomechController {
 public:
  HandFingerBiomechController() noexcept { reset_all(); }

  void reset_all() noexcept {
    const auto relaxed = make_hand_grip_preset(HandGripPreset::Relaxed);
    for (int s = 0; s < kHandCount; ++s) {
      const auto us = static_cast<size_t>(s);
      target_fingers_[us] = cur_fingers_[us] = relaxed;
      vel_curl_[us].fill(0.0f); vel_bal_[us].fill(0.0f); vel_spread_[us].fill(0.0f);
      vel_contact_[us].fill(0.0f); vel_dip_delta_[us].fill(0.0f);
      target_wrist_[us] = cur_wrist_[us] = WristForearmControl{};
      vel_wrist_[us].fill(0.0f);
      pin_state_[us] = HandPinState{};
    }
  }

  void set_finger_input(int idx, const FingerControlInput& in, bool respect_pin = true) noexcept {
    if (idx < 0 || idx >= kTotalFingerCount) return;
    const auto s = static_cast<size_t>(idx / kFingersPerHand);
    const auto f = static_cast<size_t>(idx % kFingersPerHand);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s][f] = hand_biomech_detail::sanitize_finger(in);
  }

  void set_finger_curl(int idx, float curl_01, bool respect_pin = true) noexcept {
    if (idx < 0 || idx >= kTotalFingerCount) return;
    const auto s = static_cast<size_t>(idx / kFingersPerHand);
    const auto f = static_cast<size_t>(idx % kFingersPerHand);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s][f].curl_01 = hand_biomech_detail::clamp01(curl_01);
  }

  void set_finger_balance(int idx, float balance, bool respect_pin = true) noexcept {
    if (idx < 0 || idx >= kTotalFingerCount) return;
    const auto s = static_cast<size_t>(idx / kFingersPerHand);
    const auto f = static_cast<size_t>(idx % kFingersPerHand);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s][f].muscle_balance = hand_biomech_detail::clamp_f(balance, -1.0f, 1.0f);
  }

  void set_finger_spread(int idx, float spread_s11, bool respect_pin = true) noexcept {
    if (idx < 0 || idx >= kTotalFingerCount) return;
    const auto s = static_cast<size_t>(idx / kFingersPerHand);
    const auto f = static_cast<size_t>(idx % kFingersPerHand);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s][f].spread_s11 = hand_biomech_detail::clamp_f(spread_s11, -1.0f, 1.0f);
  }

  void set_finger_contact(
      int idx, float contact_01, float dip_delta_deg, bool respect_pin = true) noexcept {
    if (idx < 0 || idx >= kTotalFingerCount) return;
    const auto s = static_cast<size_t>(idx / kFingersPerHand);
    const auto f = static_cast<size_t>(idx % kFingersPerHand);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s][f].external_tip_contact_01 = hand_biomech_detail::clamp01(contact_01);
    target_fingers_[s][f].contact_dip_delta_deg =
        hand_biomech_detail::clamp_f(dip_delta_deg, -30.0f, 25.0f);
  }

  void apply_grip_preset(HandSide side, HandGripPreset preset, bool respect_pin = true) noexcept {
    const auto s = static_cast<size_t>(side);
    if (respect_pin && pin_state_[s].pinned) return;
    target_fingers_[s] = make_hand_grip_preset(preset);
  }

  void set_wrist_forearm(
      HandSide side, float flex_deg, float dev_deg, float pron_deg, bool respect_pin = true) noexcept {
    const auto s = static_cast<size_t>(side);
    if (respect_pin && pin_state_[s].pinned) return;
    WristForearmControl w = target_wrist_[s];
    w.flexion_deg = flex_deg; w.deviation_deg = dev_deg; w.pronation_deg = pron_deg;
    target_wrist_[s] = hand_biomech_detail::sanitize_wrist(w);
  }

  /// Sets target wrist & forearm orientation from world-space palm normal & finger direction,
  /// automatically enforcing quaternion swing-twist pronation split & Kapandji elliptical ROM limits.
  WristForearmIkResult set_wrist_from_world_orientation(
      HandSide side,
      const std::array<float, 3>& forearm_distal_dir_w,
      const std::array<float, 3>& forearm_dorsal_ref_w,
      const std::array<float, 3>& desired_palm_normal_w,
      const std::array<float, 3>& desired_finger_dir_w,
      bool respect_pin = true) noexcept {
    const auto s = static_cast<size_t>(side);
    const auto ik = solve_wrist_forearm_ik_clamped(
        side, forearm_distal_dir_w, forearm_dorsal_ref_w,
        desired_palm_normal_w, desired_finger_dir_w, target_wrist_[s].tenodesis_gain);
    if (!(respect_pin && pin_state_[s].pinned)) {
      target_wrist_[s] = ik.wrist;
    }
    return ik;
  }

  void set_tenodesis_gain(HandSide side, float gain) noexcept {
    const auto s = static_cast<size_t>(side);
    target_wrist_[s].tenodesis_gain = cur_wrist_[s].tenodesis_gain =
        hand_biomech_detail::clamp_f(gain, 0.0f, 0.25f);
  }

  void set_hand_target(
      HandSide side, const std::array<float, 3>& world_pos,
      float elbow_swivel_deg, bool respect_pin = true) noexcept {
    const auto s = static_cast<size_t>(side);
    if (respect_pin && pin_state_[s].pinned) return;
    pin_state_[s].manual_reach_active = true;
    pin_state_[s].target_world_pos = {
        hand_biomech_detail::finite_or(world_pos[0]),
        hand_biomech_detail::finite_or(world_pos[1]),
        hand_biomech_detail::finite_or(world_pos[2]),
    };
    pin_state_[s].elbow_swivel_deg = hand_biomech_detail::clamp_f(
        elbow_swivel_deg, hand_biomech_detail::kElbowSwivelMinDeg, hand_biomech_detail::kElbowSwivelMaxDeg);
  }

  void release_hand_reach(HandSide side) noexcept {
    const auto s = static_cast<size_t>(side);
    pin_state_[s].pinned = false;
    pin_state_[s].manual_reach_active = false;
  }

  void pin_hand(HandSide side, const std::array<float, 3>& world_pos) noexcept {
    const auto s = static_cast<size_t>(side);
    HandPinState& ps = pin_state_[s];
    ps.pinned = true;
    ps.manual_reach_active = true;
    ps.pin_world_pos = ps.target_world_pos = {
        hand_biomech_detail::finite_or(world_pos[0]),
        hand_biomech_detail::finite_or(world_pos[1]),
        hand_biomech_detail::finite_or(world_pos[2]),
    };
    ps.pin_hand_rot = {
        target_wrist_[s].flexion_deg, target_wrist_[s].deviation_deg, target_wrist_[s].pronation_deg};
    cur_wrist_[s] = target_wrist_[s];
    ps.pinned_fingers = cur_fingers_[s] = target_fingers_[s];
  }

  void unpin_hand(HandSide side) noexcept {
    const auto s = static_cast<size_t>(side);
    HandPinState& ps = pin_state_[s];
    if (!ps.pinned) return;
    ps.pinned = false;
    target_fingers_[s] = cur_fingers_[s] = ps.pinned_fingers;
    target_wrist_[s].flexion_deg = ps.pin_hand_rot[0];
    target_wrist_[s].deviation_deg = ps.pin_hand_rot[1];
    target_wrist_[s].pronation_deg = ps.pin_hand_rot[2];
    cur_wrist_[s] = target_wrist_[s];
  }

  bool toggle_pin(HandSide side, const std::array<float, 3>& world_pos) noexcept {
    const auto s = static_cast<size_t>(side);
    if (pin_state_[s].pinned) { unpin_hand(side); return false; }
    pin_hand(side, world_pos);
    return true;
  }

  void snap_to_targets() noexcept {
    for (int s = 0; s < kHandCount; ++s) {
      const auto us = static_cast<size_t>(s);
      if (pin_state_[us].pinned) continue;
      cur_fingers_[us] = target_fingers_[us];
      cur_wrist_[us] = target_wrist_[us];
      vel_curl_[us].fill(0.0f); vel_bal_[us].fill(0.0f); vel_spread_[us].fill(0.0f);
      vel_contact_[us].fill(0.0f); vel_dip_delta_[us].fill(0.0f); vel_wrist_[us].fill(0.0f);
    }
  }

  [[nodiscard]] SolvedDualHandState step(
      float dt_sec, const DualArmKinematicsContext& ctx = DualArmKinematicsContext{},
      float smooth_time_sec = 0.045f) noexcept {
    using namespace hand_biomech_detail;
    for (int s = 0; s < kHandCount; ++s) {
      const auto us = static_cast<size_t>(s);
      if (pin_state_[us].pinned) continue;
      for (int f = 0; f < kFingersPerHand; ++f) {
        const auto uf = static_cast<size_t>(f);
        auto& cf = cur_fingers_[us][uf];
        const auto& tf = target_fingers_[us][uf];
        damp_spring_step(cf.curl_01, vel_curl_[us][uf], tf.curl_01, dt_sec, smooth_time_sec);
        damp_spring_step(cf.muscle_balance, vel_bal_[us][uf], tf.muscle_balance, dt_sec, smooth_time_sec);
        damp_spring_step(cf.spread_s11, vel_spread_[us][uf], tf.spread_s11, dt_sec, smooth_time_sec);
        damp_spring_step(cf.external_tip_contact_01, vel_contact_[us][uf], tf.external_tip_contact_01, dt_sec, smooth_time_sec);
        damp_spring_step(cf.contact_dip_delta_deg, vel_dip_delta_[us][uf], tf.contact_dip_delta_deg, dt_sec, smooth_time_sec);
        cf = sanitize_finger(cf);
      }
      damp_spring_step(cur_wrist_[us].flexion_deg, vel_wrist_[us][0], target_wrist_[us].flexion_deg, dt_sec, smooth_time_sec);
      damp_spring_step(cur_wrist_[us].deviation_deg, vel_wrist_[us][1], target_wrist_[us].deviation_deg, dt_sec, smooth_time_sec);
      damp_spring_step(cur_wrist_[us].pronation_deg, vel_wrist_[us][2], target_wrist_[us].pronation_deg, dt_sec, smooth_time_sec);
      cur_wrist_[us].tenodesis_gain = target_wrist_[us].tenodesis_gain;
      cur_wrist_[us] = sanitize_wrist(cur_wrist_[us]);
    }
    return solve(ctx);
  }

  [[nodiscard]] SolvedDualHandState solve(
      const DualArmKinematicsContext& ctx = DualArmKinematicsContext{}) const noexcept {
    SolvedDualHandState dual{};
    for (int s = 0; s < kHandCount; ++s) {
      const auto us = static_cast<size_t>(s);
      const HandSide side = (s == 0) ? HandSide::Left : HandSide::Right;
      const HandPinState& ps = pin_state_[us];
      const auto& active_fingers = ps.pinned ? ps.pinned_fingers : cur_fingers_[us];
      WristForearmControl active_wrist = cur_wrist_[us];
      if (ps.pinned) {
        active_wrist.flexion_deg = ps.pin_hand_rot[0];
        active_wrist.deviation_deg = ps.pin_hand_rot[1];
        active_wrist.pronation_deg = ps.pin_hand_rot[2];
      }
      SolvedHandPose hp = solve_single_hand_biomech(side, active_fingers, active_wrist);
      hp.pinned = ps.pinned;
      if (ps.pinned || ps.manual_reach_active) {
        hp.arm_ik = solve_arm_two_bone_ik(
            side, (s == 0) ? ctx.left : ctx.right,
            ps.pinned ? ps.pin_world_pos : ps.target_world_pos, ps.elbow_swivel_deg);
      }
      dual.hands[us] = hp;
    }
    return dual;
  }

  [[nodiscard]] const HandPinState& pin_state(HandSide side) const noexcept {
    return pin_state_[static_cast<size_t>(side)];
  }
  [[nodiscard]] const FingerControlInput& target_finger(int idx) const noexcept {
    const int c = std::clamp(idx, 0, kTotalFingerCount - 1);
    return target_fingers_[static_cast<size_t>(c / kFingersPerHand)][static_cast<size_t>(c % kFingersPerHand)];
  }
  [[nodiscard]] const WristForearmControl& target_wrist(HandSide side) const noexcept {
    return target_wrist_[static_cast<size_t>(side)];
  }

 private:
  std::array<std::array<FingerControlInput, kFingersPerHand>, kHandCount> target_fingers_{};
  std::array<std::array<FingerControlInput, kFingersPerHand>, kHandCount> cur_fingers_{};
  std::array<std::array<float, kFingersPerHand>, kHandCount> vel_curl_{}, vel_bal_{}, vel_spread_{}, vel_contact_{}, vel_dip_delta_{};
  std::array<WristForearmControl, kHandCount> target_wrist_{}, cur_wrist_{};
  std::array<std::array<float, 3>, kHandCount> vel_wrist_{};
  std::array<HandPinState, kHandCount> pin_state_{};
};

}  // namespace bs::physics
