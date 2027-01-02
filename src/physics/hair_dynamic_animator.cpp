// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Continuous-State Dynamic Hair Physics Animator (`bs_physics`, C++23).
 */
#include "physics/hair_dynamic_animator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>

#include "core/parallel_for.h"
#include "physics/spine_and_contact_solver.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& v) noexcept { return std::sqrt(std::max(0.0f, dot3(v, v))); }
inline V3 safe_norm3(const V3& v, const V3& fb) noexcept {
  const float l = len3(v);
  if (l > 1e-6f && std::isfinite(l)) return v * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-6f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, -1.0f, 0.0f};
}
inline float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline V3 xform_pt(const std::array<float, 16>& m, const V3& p) noexcept {
  return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
          m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
          m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
inline V3 xform_dir(const std::array<float, 16>& m, const V3& v) noexcept {
  return {m[0] * v.x + m[4] * v.y + m[8] * v.z,
          m[1] * v.x + m[5] * v.y + m[9] * v.z,
          m[2] * v.x + m[6] * v.y + m[10] * v.z};
}
inline std::array<float, 9> extract_rot3(const std::array<float, 16>& m) noexcept {
  return {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
}
inline V3 clamp_cone_dir(const V3& d_cur, const V3& d_ref, float max_rad) noexcept {
  const float c = std::clamp(dot3(d_cur, d_ref), -1.0f, 1.0f);
  const float c_lim = std::cos(max_rad);
  if (c >= c_lim) return d_cur;
  const V3 perp = d_cur - d_ref * c;
  const float pl = len3(perp);
  const V3 alt = (std::fabs(d_ref.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 t_u = (pl > 1e-6f) ? (perp * (1.0f / pl)) : safe_norm3(cross3(d_ref, alt), V3{1.0f, 0.0f, 0.0f});
  return safe_norm3(d_ref * c_lim + t_u * std::sin(max_rad), d_ref);
}

/// Applies the minimal rotation mapping unit `d0_u` onto `d1_u` to vector `v` (Cosserat transport).
inline V3 rotate_minimal_from_to(const V3& d0_u, const V3& d1_u, const V3& v) noexcept {
  const float c = std::clamp(dot3(d0_u, d1_u), -1.0f, 1.0f);
  if (c > 0.99995f) return v;
  if (c < -0.9995f) {
    const V3 alt = (std::fabs(d0_u.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    const V3 ax = safe_norm3(cross3(d0_u, alt), V3{1.0f, 0.0f, 0.0f});
    return ax * (2.0f * dot3(ax, v)) - v;
  }
  const V3 q_raw = cross3(d0_u, d1_u);
  const float qw_raw = 1.0f + c;
  const float q_len = std::sqrt(std::max(1e-12f, dot3(q_raw, q_raw) + qw_raw * qw_raw));
  const V3 qv = q_raw * (1.0f / q_len);
  const float qw = qw_raw / q_len;
  const V3 t = cross3(qv, v) * 2.0f;
  return v + t * qw + cross3(qv, t);
}

struct ScalarKey { float u; float val; };

template <size_t N>
float eval_keys(float u, const std::array<ScalarKey, N>& keys) noexcept {
  if (u <= keys[0].u) return keys[0].val;
  if (u >= keys[N - 1u].u) return keys[N - 1u].val;
  for (size_t i = 0u; i + 1u < N; ++i) {
    if (u <= keys[i + 1u].u) {
      return keys[i].val + (keys[i + 1u].val - keys[i].val) * smoothstep01(keys[i].u, keys[i + 1u].u, u);
    }
  }
  return keys[N - 1u].val;
}

inline HairAnimPoseSample lerp_pose(const HairAnimPoseSample& a, const HairAnimPoseSample& b, float t) noexcept {
  HairAnimPoseSample out{};
  for (size_t j = 0u; j < anatomy::kRigJointCount; ++j) {
    for (int k = 0; k < 3; ++k) {
      out.joint_euler_deg[j][k] = a.joint_euler_deg[j][k] + (b.joint_euler_deg[j][k] - a.joint_euler_deg[j][k]) * t;
    }
  }
  for (int k = 0; k < 3; ++k) {
    out.root_rot_deg[k] = a.root_rot_deg[k] + (b.root_rot_deg[k] - a.root_rot_deg[k]) * t;
    out.extra_wind_mps[k] = a.extra_wind_mps[k] + (b.extra_wind_mps[k] - a.extra_wind_mps[k]) * t;
  }
  return out;
}

template <typename VecT>
V3 sample_polyline_at_u(const VecT& pts, const std::vector<float>& u_arr, size_t start_idx, float u) noexcept {
  const size_t n = pts.size();
  if (n == 0u) return {};
  const size_t s0 = std::min(start_idx, n - 1u);
  auto get = [&](size_t idx) noexcept -> V3 {
    if constexpr (std::is_same_v<typename VecT::value_type, V3>) return pts[idx];
    else return to_v3(pts[idx]);
  };
  if (n <= s0 + 1u || u <= u_arr[s0]) return get(s0);
  if (u >= u_arr.back()) return get(n - 1u);
  for (size_t i = s0; i + 1u < n; ++i) {
    if (u <= u_arr[i + 1u]) {
      const float f = clamp01((u - u_arr[i]) / std::max(1e-6f, u_arr[i + 1u] - u_arr[i]));
      return get(i) * (1.0f - f) + get(i + 1u) * f;
    }
  }
  return get(n - 1u);
}

template <size_t N>
V3 sample_bins_at_u(const std::array<V3, N>& arr, float u) noexcept {
  const float fu = clamp01(u) * static_cast<float>(N - 1u);
  const size_t i0 = std::min<size_t>(N - 2u, static_cast<size_t>(fu));
  const float f = clamp01(fu - static_cast<float>(i0));
  return arr[i0] * (1.0f - f) + arr[i0 + 1u] * f;
}

inline V3 eval_coherent_wind(const V3& p, const V3& w_base, float turb_01, float t_sub) noexcept {
  const float ws = len3(w_base);
  if (ws < 1e-4f) return {};
  const float gust = 0.88f + 0.16f * std::sin(t_sub * 2.1f + p.y * 2.8f + p.x * 2.2f);
  const float amp = 0.14f * ws * clamp01(turb_01);
  return w_base * gust + V3{std::sin(p.y * 4.5f + p.z * 3.2f + t_sub * 2.5f),
                            0.32f * std::cos(p.x * 4.0f - t_sub * 2.0f),
                            std::cos(p.y * 4.2f + p.x * 3.6f - t_sub * 2.3f)} * amp;
}

inline V3 clamp_wisp_deflection(const V3& p, const V3& rest_p, float cap_m) noexcept {
  if (cap_m <= 1e-4f) return p;
  const V3 dr = p - rest_p;
  const float dl = len3(dr);
  if (dl <= cap_m * 0.70f) return p;
  const float cr = cap_m * (0.70f + 0.30f * std::tanh(((dl / cap_m) - 0.70f) / 0.30f));
  return rest_p + dr * (cr / dl);
}

}  // namespace

bool parse_hair_anim_clip(std::string_view token, HairAnimClip& out_clip) noexcept {
  std::string s;
  s.reserve(token.size());
  for (char c : token) s.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (s == "head_shake" || s == "shake" || s == "head_turn" || s == "turn") { out_clip = HairAnimClip::HeadShake; return true; }
  if (s == "head_nod" || s == "nod") { out_clip = HairAnimClip::HeadNod; return true; }
  if (s == "hair_flip" || s == "flip" || s == "toss") { out_clip = HairAnimClip::HairFlip; return true; }
  if (s == "wind_gust" || s == "wind" || s == "gust") { out_clip = HairAnimClip::WindGust; return true; }
  if (s == "torso_turn" || s == "body_turn" || s == "spin") { out_clip = HairAnimClip::TorsoTurn; return true; }
  if (s == "demo" || s == "combined" || s == "combined_demo" || s == "showcase") { out_clip = HairAnimClip::CombinedDemo; return true; }
  return false;
}

const char* hair_anim_clip_name(HairAnimClip clip) noexcept {
  switch (clip) {
    case HairAnimClip::HeadShake: return "head_shake";
    case HairAnimClip::HeadNod: return "head_nod";
    case HairAnimClip::HairFlip: return "hair_flip";
    case HairAnimClip::WindGust: return "wind_gust";
    case HairAnimClip::TorsoTurn: return "torso_turn";
    case HairAnimClip::CombinedDemo: return "demo";
  }
  return "demo";
}

HairAnimPoseSample evaluate_hair_anim_pose(HairAnimClip clip, float time_s, float duration_s) noexcept {
  HairAnimPoseSample out{};
  const float u = clamp01(time_s / std::max(0.25f, duration_s));
  out.joint_euler_deg[2][0] += std::sin(time_s * 1.8f) * 0.65f;  // Subtle living breathing motion

  float head_yaw = 0.0f, head_pitch = 0.0f, head_roll = 0.0f;
  float torso_yaw = 0.0f, torso_pitch = 0.0f, torso_roll = 0.0f;

  switch (clip) {
    case HairAnimClip::HeadShake: {
      static constexpr std::array<ScalarKey, 7> kY{{{0.0f, 0.0f}, {0.10f, 4.0f}, {0.30f, 34.0f}, {0.55f, -36.0f}, {0.78f, 22.0f}, {0.91f, -3.0f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 7> kR{{{0.0f, 0.0f}, {0.10f, -1.0f}, {0.30f, -6.0f}, {0.55f, 6.0f}, {0.78f, -4.0f}, {0.91f, 0.8f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 5> kP{{{0.0f, 0.0f}, {0.28f, 2.5f}, {0.55f, -3.0f}, {0.78f, 1.5f}, {1.0f, 0.0f}}};
      head_yaw = eval_keys(u, kY); head_roll = eval_keys(u, kR); head_pitch = eval_keys(u, kP);
      torso_yaw = head_yaw * 0.23f; torso_roll = head_roll * 0.20f;
      break;
    }
    case HairAnimClip::HeadNod: {
      static constexpr std::array<ScalarKey, 7> kP{{{0.0f, 0.0f}, {0.16f, 22.0f}, {0.38f, -16.0f}, {0.60f, 18.0f}, {0.80f, -8.0f}, {0.92f, 2.0f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 5> kY{{{0.0f, 0.0f}, {0.30f, 8.0f}, {0.64f, -10.0f}, {0.88f, 2.0f}, {1.0f, 0.0f}}};
      head_pitch = eval_keys(u, kP); head_yaw = eval_keys(u, kY);
      torso_pitch = head_pitch * 0.26f; torso_yaw = head_yaw * 0.20f;
      break;
    }
    case HairAnimClip::HairFlip: {
      static constexpr std::array<ScalarKey, 7> kP{{{0.0f, 0.0f}, {0.20f, 22.0f}, {0.38f, 16.0f}, {0.58f, -16.0f}, {0.76f, -6.0f}, {0.90f, 2.0f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 7> kY{{{0.0f, 0.0f}, {0.20f, -22.0f}, {0.36f, -28.0f}, {0.58f, 40.0f}, {0.78f, 14.0f}, {0.91f, -2.0f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 7> kR{{{0.0f, 0.0f}, {0.20f, 8.0f}, {0.38f, 12.0f}, {0.58f, -12.0f}, {0.78f, -4.0f}, {0.91f, 1.0f}, {1.0f, 0.0f}}};
      head_pitch = eval_keys(u, kP); head_yaw = eval_keys(u, kY); head_roll = eval_keys(u, kR);
      torso_pitch = head_pitch * 0.28f; torso_yaw = head_yaw * 0.24f; torso_roll = head_roll * 0.22f;
      break;
    }
    case HairAnimClip::WindGust: {
      static constexpr std::array<ScalarKey, 6> kW{{{0.0f, 0.0f}, {0.16f, 1.2f}, {0.42f, 4.6f}, {0.66f, 3.4f}, {0.86f, 1.6f}, {1.0f, 0.6f}}};
      static constexpr std::array<ScalarKey, 5> kY{{{0.0f, 0.0f}, {0.30f, -12.0f}, {0.65f, 14.0f}, {0.88f, -3.0f}, {1.0f, 0.0f}}};
      const float w = eval_keys(u, kW);
      out.extra_wind_mps = {w * 0.90f, w * 0.08f, w * (-0.42f)};
      head_yaw = eval_keys(u, kY); head_roll = -head_yaw * 0.16f; torso_yaw = head_yaw * 0.22f;
      break;
    }
    case HairAnimClip::TorsoTurn: {
      static constexpr std::array<ScalarKey, 6> kB{{{0.0f, 0.0f}, {0.26f, -34.0f}, {0.58f, 36.0f}, {0.82f, -10.0f}, {0.93f, 2.0f}, {1.0f, 0.0f}}};
      static constexpr std::array<ScalarKey, 6> kH{{{0.0f, 0.0f}, {0.22f, -20.0f}, {0.54f, 24.0f}, {0.78f, -8.0f}, {0.91f, 1.5f}, {1.0f, 0.0f}}};
      const float by = eval_keys(u, kB);
      out.root_rot_deg[1] = by * 0.45f; torso_yaw = by * 0.55f;
      head_yaw = eval_keys(u, kH); head_roll = -head_yaw * 0.15f;
      out.joint_euler_deg[8][0] = by * 0.16f; out.joint_euler_deg[9][0] = -by * 0.16f;
      break;
    }
    case HairAnimClip::CombinedDemo: {
      // Calm, natural human showcase (designed for 3.5..4.0 s, smooth ~45..58 deg/s turns):
      //   u 0.00..0.25: Unhurried 3/4 right turn (+25 deg head yaw, +4.5 deg torso follow, -4 deg roll)
      //   u 0.25..0.69: Calm counter-turn left (-26 deg head yaw, -4.5 deg torso follow, +4 deg roll)
      //   u 0.69..0.91: Smooth return to center + soft nod (+5.5 deg) + subtle 0.78 m/s breeze (zero updraft)
      //   u 0.91..1.00: Calm upright hold so heavy ponytail pendulum inertia glides smoothly to rest
      static constexpr std::array<ScalarKey, 7> kY{{{0.00f, 0.0f}, {0.24f, 25.0f}, {0.27f, 24.5f}, {0.68f, -26.0f}, {0.70f, -25.5f}, {0.91f, 0.0f}, {1.00f, 0.0f}}};
      static constexpr std::array<ScalarKey, 7> kR{{{0.00f, 0.0f}, {0.24f, -4.0f}, {0.27f, -3.6f}, {0.68f, 4.0f}, {0.70f, 3.6f}, {0.91f, 0.0f}, {1.00f, 0.0f}}};
      static constexpr std::array<ScalarKey, 6> kP{{{0.00f, 0.0f}, {0.26f, 1.5f}, {0.68f, -0.5f}, {0.80f, 5.5f}, {0.92f, 0.0f}, {1.00f, 0.0f}}};
      static constexpr std::array<ScalarKey, 7> kTY{{{0.00f, 0.0f}, {0.25f, 4.5f}, {0.27f, 4.2f}, {0.69f, -4.5f}, {0.71f, -4.2f}, {0.91f, 0.0f}, {1.00f, 0.0f}}};
      static constexpr std::array<ScalarKey, 5> kTP{{{0.00f, 0.0f}, {0.68f, 0.0f}, {0.80f, 1.4f}, {0.92f, 0.0f}, {1.00f, 0.0f}}};
      head_yaw = eval_keys(u, kY); head_roll = eval_keys(u, kR); head_pitch = eval_keys(u, kP);
      torso_yaw = eval_keys(u, kTY); torso_pitch = eval_keys(u, kTP); torso_roll = head_roll * 0.22f;
      const float gust = smoothstep01(0.66f, 0.76f, u) * (1.0f - 0.94f * smoothstep01(0.84f, 0.95f, u));
      out.extra_wind_mps = {0.70f * gust, 0.0f, -0.34f * gust};  // Soft 0.78 m/s studio breeze (zero updraft)
      break;
    }
  }

  // Distribute thoracolumbar and cervical/cranial ROM physiologically (White & Panjabi 1990).
  out.joint_euler_deg[1][0] += torso_pitch * 0.35f; out.joint_euler_deg[1][1] += torso_yaw * 0.32f; out.joint_euler_deg[1][2] += torso_roll * 0.35f;
  out.joint_euler_deg[2][0] += torso_pitch * 0.65f; out.joint_euler_deg[2][1] += torso_yaw * 0.68f; out.joint_euler_deg[2][2] += torso_roll * 0.65f;
  out.joint_euler_deg[3][0] += head_pitch * 0.45f;  out.joint_euler_deg[3][1] += head_yaw * 0.46f;  out.joint_euler_deg[3][2] += head_roll * 0.52f;
  out.joint_euler_deg[4][0] += head_pitch * 0.55f;  out.joint_euler_deg[4][1] += head_yaw * 0.54f;  out.joint_euler_deg[4][2] += head_roll * 0.48f;
  out.joint_euler_deg[6][1] += -torso_yaw * 0.14f;  out.joint_euler_deg[7][1] += -torso_yaw * 0.14f;
  out.joint_euler_deg[8][2] += -torso_roll * 0.18f; out.joint_euler_deg[9][2] += -torso_roll * 0.18f;
  return out;
}

void HairDynamicAnimator::build_head_and_body_colliders(const anatomy::ProceduralSkeleton& rest_skel) {
  h_scale_ = static_cast<float>(std::clamp(genome_.height_m / 1.72, 0.78, 1.25));
  const float hs = h_scale_;
  const float bmi = static_cast<float>(std::clamp(
      18.0 + (genome_.metabolic.body_fat_fraction - 0.14) * 38.0 +
          (genome_.metabolic.skeletal_muscle_mass_index - 7.5) * 0.9, 16.5, 36.0));
  const float soft_sc = std::clamp(0.92f + (bmi - 20.0f) * 0.015f, 0.86f, 1.22f);

  V3 h_min{1e9f, 1e9f, 1e9f}, h_max{-1e9f, -1e9f, -1e9f};
  bool found_head = false;
  for (const auto& p : rest_skel.parts) {
    if (p.name != "Skin_HeadFace" && p.name != "Head") continue;
    for (size_t i = 0u; i + 2u < p.positions.size(); i += 3u) {
      h_min.x = std::min(h_min.x, p.positions[i]);     h_max.x = std::max(h_max.x, p.positions[i]);
      h_min.y = std::min(h_min.y, p.positions[i + 1]); h_max.y = std::max(h_max.y, p.positions[i + 1]);
      h_min.z = std::min(h_min.z, p.positions[i + 2]); h_max.z = std::max(h_max.z, p.positions[i + 2]);
      found_head = true;
    }
    if (p.name == "Skin_HeadFace") break;
  }
  if (found_head) {
    head_center_rest_ = {0.5f * (h_min.x + h_max.x), h_min.y + 0.56f * (h_max.y - h_min.y),
                         0.5f * (h_min.z + h_max.z) + 0.004f * hs};
  } else {
    const auto& cr = rig_.joints[static_cast<size_t>(anatomy::RigJointId::Cranium)].pivot;
    head_center_rest_ = {cr[0], cr[1] + 0.068f * hs, cr[2] + 0.014f * hs};
  }

  head_min_radius_m_ = 0.074f * hs;
  head_r_grid_.assign(static_cast<size_t>(kHeadPhi * kHeadTheta), head_min_radius_m_);
  const V3 hc = to_v3(head_center_rest_);
  for (const auto& p : rest_skel.parts) {
    if (p.name != "Skin_HeadFace" && p.name != "Head" && p.name.rfind("Auricle_", 0) != 0) continue;
    for (size_t i = 0u; i + 2u < p.positions.size(); i += 3u) {
      const V3 vp{p.positions[i], p.positions[i + 1u], p.positions[i + 2u]};
      if (vp.y < hc.y - 0.130f * hs) continue;
      const V3 d = vp - hc;
      const float r = len3(d);
      if (r < 0.035f || r > 0.165f * hs) continue;
      const V3 dir = d * (1.0f / r);
      const int ip = std::clamp(static_cast<int>((std::atan2(dir.x, dir.z) + kPi) / (2.0f * kPi) * static_cast<float>(kHeadPhi)), 0, kHeadPhi - 1);
      const int it = std::clamp(static_cast<int>(std::acos(std::clamp(dir.y, -1.0f, 1.0f)) / kPi * static_cast<float>(kHeadTheta)), 0, kHeadTheta - 1);
      float& cell = head_r_grid_[static_cast<size_t>(it * kHeadPhi + ip)];
      cell = std::max(cell, r + 0.0018f);
    }
  }
  std::vector<float> sm = head_r_grid_;
  for (int it = 0; it < kHeadTheta; ++it) {
    for (int ip = 0; ip < kHeadPhi; ++ip) {
      float mx = head_r_grid_[static_cast<size_t>(it * kHeadPhi + ip)];
      for (int dt = -1; dt <= 1; ++dt) {
        const int jt = std::clamp(it + dt, 0, kHeadTheta - 1);
        for (int dp = -1; dp <= 1; ++dp) {
          mx = std::max(mx, head_r_grid_[static_cast<size_t>(jt * kHeadPhi + (ip + dp + kHeadPhi) % kHeadPhi)] * 0.985f);
        }
      }
      sm[static_cast<size_t>(it * kHeadPhi + ip)] = mx;
    }
  }
  head_r_grid_ = std::move(sm);

  // Anterior facial keep-out envelope (eyes/nose/cheeks/lips) for lateral cheek parting.
  facial_keepout_.center_local = {0.0f, -0.020f * hs, 0.050f * hs};
  facial_keepout_.radii_m = {0.068f * hs, 0.078f * hs, 0.066f * hs};
  facial_keepout_.z_min_local = 0.012f * hs;

  bound_capsules_.clear();
  const auto jpt = [&](anatomy::RigJointId id) -> V3 { return to_v3(rig_.joints[static_cast<size_t>(id)].pivot); };
  const V3 p_th = jpt(anatomy::RigJointId::Thorax), p_cv = jpt(anatomy::RigJointId::Cervical);
  const V3 p_cr = jpt(anatomy::RigJointId::Cranium);
  const V3 p_sl = jpt(anatomy::RigJointId::ShoulderL), p_sr = jpt(anatomy::RigJointId::ShoulderR);
  const V3 p_al = jpt(anatomy::RigJointId::UpperArmL), p_ar = jpt(anatomy::RigJointId::UpperArmR);
  const V3 p_fl = jpt(anatomy::RigJointId::ForearmL), p_fr = jpt(anatomy::RigJointId::ForearmR);
  const bool valid_rig = (len3(p_cr - p_th) > 0.08f && len3(p_al - p_ar) > 0.14f);

  const V3 neck_bot = valid_rig ? (p_cv + V3{0.0f, -0.020f * hs, 0.008f * hs}) : (hc + V3{0.0f, -0.175f * hs, -0.010f * hs});
  const V3 neck_top = valid_rig ? (p_cr + V3{0.0f, -0.018f * hs, 0.006f * hs}) : (hc + V3{0.0f, -0.075f * hs, -0.006f * hs});
  const V3 sh_l = valid_rig ? p_al : (neck_bot + V3{0.175f * hs, -0.040f * hs, -0.010f * hs});
  const V3 sh_r = valid_rig ? p_ar : (neck_bot + V3{-0.175f * hs, -0.040f * hs, -0.010f * hs});
  const V3 cl_l = valid_rig ? p_sl : (neck_bot + V3{0.050f * hs, -0.022f * hs, 0.016f * hs});
  const V3 cl_r = valid_rig ? p_sr : (neck_bot + V3{-0.050f * hs, -0.022f * hs, 0.016f * hs});
  const V3 el_l = valid_rig ? p_fl : (sh_l + V3{0.020f * hs, -0.28f * hs, 0.0f});
  const V3 el_r = valid_rig ? p_fr : (sh_r + V3{-0.020f * hs, -0.28f * hs, 0.0f});

  // Neck, bilateral trapezius-neck bridges, shoulders, anterior clavicle collars, upper arms/deltoids, chest & upper back.
  bound_capsules_.push_back({to_a3(neck_bot), to_a3(neck_top), 0.055f * hs * soft_sc, 0.36f, 3u, 4u});
  const V3 neck_mid = neck_bot * 0.58f + neck_top * 0.42f;
  bound_capsules_.push_back({to_a3(neck_mid + V3{0.014f * hs, 0.0f, -0.004f * hs}), to_a3(cl_l + V3{0.0f, 0.006f * hs, -0.006f * hs}), 0.044f * hs * soft_sc, 0.42f, 3u, 6u});
  bound_capsules_.push_back({to_a3(neck_mid + V3{-0.014f * hs, 0.0f, -0.004f * hs}), to_a3(cl_r + V3{0.0f, 0.006f * hs, -0.006f * hs}), 0.044f * hs * soft_sc, 0.42f, 3u, 7u});
  bound_capsules_.push_back({to_a3(neck_bot + V3{-0.044f * hs, -0.016f * hs, -0.016f * hs}), to_a3(neck_bot + V3{0.044f * hs, -0.016f * hs, -0.016f * hs}), 0.050f * hs * soft_sc, 0.44f, 2u, 3u});
  bound_capsules_.push_back({to_a3(cl_l), to_a3(sh_l), 0.058f * hs * soft_sc, 0.44f, 6u, 8u});
  bound_capsules_.push_back({to_a3(cl_r), to_a3(sh_r), 0.058f * hs * soft_sc, 0.44f, 7u, 9u});
  bound_capsules_.push_back({to_a3(cl_l + V3{0.0f, -0.008f * hs, 0.020f * hs}), to_a3(sh_l + V3{0.0f, -0.010f * hs, 0.016f * hs}), 0.044f * hs * soft_sc, 0.40f, 6u, 8u});
  bound_capsules_.push_back({to_a3(cl_r + V3{0.0f, -0.008f * hs, 0.020f * hs}), to_a3(sh_r + V3{0.0f, -0.010f * hs, 0.016f * hs}), 0.044f * hs * soft_sc, 0.40f, 7u, 9u});
  bound_capsules_.push_back({to_a3(sh_l), to_a3(sh_l * 0.45f + el_l * 0.55f), 0.049f * hs * soft_sc, 0.42f, 8u, 8u});
  bound_capsules_.push_back({to_a3(sh_r), to_a3(sh_r * 0.45f + el_r * 0.55f), 0.049f * hs * soft_sc, 0.42f, 9u, 9u});

  const float ty_top = neck_bot.y - 0.068f * hs, ty_mid = neck_bot.y - 0.195f * hs, tz = neck_bot.z - 0.008f * hs;
  bound_capsules_.push_back({{-0.068f * hs, ty_top, tz + 0.014f * hs}, {0.068f * hs, ty_top, tz + 0.014f * hs}, 0.088f * hs * soft_sc, 0.44f, 2u, 2u});
  bound_capsules_.push_back({{-0.062f * hs, ty_mid, tz + 0.006f * hs}, {0.062f * hs, ty_mid, tz + 0.006f * hs}, 0.098f * hs * soft_sc, 0.44f, 2u, 2u});
  bound_capsules_.push_back({{-0.066f * hs, ty_top - 0.025f * hs, tz - 0.040f * hs}, {0.066f * hs, ty_top - 0.025f * hs, tz - 0.040f * hs}, 0.074f * hs * soft_sc, 0.46f, 2u, 2u});
}

void HairDynamicAnimator::refit_interior_capsules_for_mesh(const anatomy::ProceduralSkeleton& rest_skel) {
  const float hs = h_scale_;
  const auto jpt = [&](anatomy::RigJointId id) -> V3 { return to_v3(rig_.joints[static_cast<size_t>(id)].pivot); };
  const V3 hc = to_v3(head_center_rest_);
  const V3 p_th = jpt(anatomy::RigJointId::Thorax), p_cv = jpt(anatomy::RigJointId::Cervical), p_cr = jpt(anatomy::RigJointId::Cranium);
  const V3 p_al = jpt(anatomy::RigJointId::UpperArmL), p_ar = jpt(anatomy::RigJointId::UpperArmR);
  const V3 p_fl = jpt(anatomy::RigJointId::ForearmL), p_fr = jpt(anatomy::RigJointId::ForearmR);
  const bool valid_rig = (len3(p_cr - p_th) > 0.08f && len3(p_al - p_ar) > 0.14f);
  const V3 neck_bot = valid_rig ? (p_cv + V3{0.0f, -0.020f * hs, 0.008f * hs}) : (hc + V3{0.0f, -0.175f * hs, -0.010f * hs});
  const V3 neck_top = valid_rig ? (p_cr + V3{0.0f, -0.018f * hs, 0.006f * hs}) : (hc + V3{0.0f, -0.075f * hs, -0.006f * hs});

  std::vector<FittedBodyCapsule> fitted;
  if (!HairBodyMeshCollider::build_skin_fitted_interior_capsules(rest_skel, rig_, hs, to_a3(neck_bot), to_a3(neck_top), fitted)) {
    return;
  }
  bound_capsules_.clear();
  for (const auto& fc : fitted) {
    bound_capsules_.push_back({fc.a_rest, fc.b_rest, fc.radius_m, fc.friction_01, fc.joint_a, fc.joint_b});
  }
  if (valid_rig) {
    // Slightly inset upper-arm & neck-trapezius interior core capsules so limbs/shoulders always eject outward cleanly.
    const V3 p_sl = jpt(anatomy::RigJointId::ShoulderL), p_sr = jpt(anatomy::RigJointId::ShoulderR);
    const V3 neck_mid = neck_bot * 0.60f + neck_top * 0.40f;
    bound_capsules_.push_back({to_a3(neck_mid), to_a3(p_sl), 0.030f * hs, 0.40f, 3u, 6u});
    bound_capsules_.push_back({to_a3(neck_mid), to_a3(p_sr), 0.030f * hs, 0.40f, 3u, 7u});
    bound_capsules_.push_back({to_a3(p_al), to_a3(p_al * 0.45f + p_fl * 0.55f), 0.036f * hs, 0.38f, 8u, 8u});
    bound_capsules_.push_back({to_a3(p_ar), to_a3(p_ar * 0.45f + p_fr * 0.55f), 0.036f * hs, 0.38f, 9u, 9u});
  }
}

void HairDynamicAnimator::update_world_rig_for_mats(
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& joint_mats,
    HairCollisionRig& out_rig) const {
  const auto& mh = joint_mats[static_cast<size_t>(anatomy::RigJointId::Cranium)];
  out_rig.head.center = to_a3(xform_pt(mh, to_v3(head_center_rest_)));
  out_rig.head.min_radius_m = head_min_radius_m_;
  out_rig.head.n_phi = kHeadPhi;
  out_rig.head.n_theta = kHeadTheta;
  out_rig.head.r_grid = head_r_grid_.data();
  out_rig.head.head_rot = extract_rot3(mh);
  out_rig.has_tie_ring = false;

  out_rig.capsules.resize(bound_capsules_.size());
  for (size_t i = 0u; i < bound_capsules_.size(); ++i) {
    const auto& bc = bound_capsules_[i];
    const auto& ma = joint_mats[std::min<size_t>(bc.joint_a, anatomy::kRigJointCount - 1u)];
    const auto& mb = joint_mats[std::min<size_t>(bc.joint_b, anatomy::kRigJointCount - 1u)];
    out_rig.capsules[i] = {to_a3(xform_pt(ma, to_v3(bc.a_rest))), to_a3(xform_pt(mb, to_v3(bc.b_rest))),
                           bc.radius_m, bc.friction_01};
  }
}

void HairDynamicAnimator::build_guide_clump_graph() {
  const size_t ng = guide_states_.size();
  if (ng < 2u) return;

  struct GFeat { V3 root, free_root, mid, tip, dir0; float free_len = 0.1f, side_sign = 1.0f; StrandClass sclass = StrandClass::LooseWave; };
  std::vector<GFeat> feat(ng);
  for (size_t g = 0u; g < ng; ++g) {
    const auto& sr = strands_[guide_strand_indices_[g]];
    const size_t n = sr.rest_pts.size();
    const size_t p0 = std::min<size_t>(sr.pin_count > 0u ? (sr.pin_count - 1u) : 0u, n - 1u);
    feat[g] = {to_v3(sr.rest_pts.front()), to_v3(sr.rest_pts[p0]), to_v3(sr.rest_pts[p0 + (n - 1u - p0) / 2u]),
               to_v3(sr.rest_pts.back()),
               safe_norm3(to_v3(sr.rest_pts[std::min(p0 + 1u, n - 1u)]) - to_v3(sr.rest_pts[p0]), V3{0.0f, -1.0f, 0.0f}),
               std::max(0.01f, sr.free_len_m), sr.side_sign, sr.sclass};
  }

  const V3 hc = to_v3(head_center_rest_);
  const float hs = h_scale_;
  bs::parallel_for(0u, ng, [&](size_t g) {
    auto& gm = guide_meta_[g];
    const auto& sr_g = strands_[gm.strand_idx];
    const auto& fg = feat[g];
    const bool is_tail = (fg.sclass == StrandClass::PonytailTail);
    const size_t k_max = is_tail ? 6u : 4u;
    const float max_mid_d2 = ((is_tail ? 0.088f : 0.068f) * hs) * ((is_tail ? 0.088f : 0.068f) * hs);

    std::array<float, 6> best_d2{}; best_d2.fill(1e30f);
    std::array<uint32_t, 6> best_h{}; best_h.fill(UINT32_MAX);
    for (size_t h = 0u; h < ng; ++h) {
      if (h == g || feat[h].sclass != fg.sclass) continue;
      const auto& fh = feat[h];
      if (!is_tail) {
        if (dot3(fg.dir0, fh.dir0) < 0.30f) continue;
        if (fg.side_sign != fh.side_sign && fg.root.z > hc.z - 0.018f * hs) continue;
        const float lr = fg.free_len / fh.free_len;
        if (lr < 0.55f || lr > 1.82f) continue;
      }
      const V3 dm = fg.mid - fh.mid;
      const float dm2 = dot3(dm, dm);
      if (dm2 > max_mid_d2) continue;
      const V3 dr = is_tail ? (fg.free_root - fh.free_root) : (fg.root - fh.root);
      const V3 dt = fg.tip - fh.tip;
      const float d2 = is_tail ? (0.70f * dot3(dr, dr) + 1.80f * dm2 + 1.30f * dot3(dt, dt))
                               : (1.60f * dot3(dr, dr) + 1.50f * dm2 + 0.90f * dot3(dt, dt));
      if (d2 < best_d2[k_max - 1u]) {
        size_t ins = k_max - 1u;
        while (ins > 0u && (d2 < best_d2[ins - 1u] || (d2 == best_d2[ins - 1u] && static_cast<uint32_t>(h) < best_h[ins - 1u]))) {
          best_d2[ins] = best_d2[ins - 1u]; best_h[ins] = best_h[ins - 1u]; --ins;
        }
        best_d2[ins] = d2; best_h[ins] = static_cast<uint32_t>(h);
      }
    }

    gm.neighbors.clear();
    float w_sum = 0.0f;
    for (size_t k = 0u; k < k_max && best_h[k] != UINT32_MAX; ++k) {
      const uint32_t nb = best_h[k];
      const auto& sr_nb = strands_[guide_meta_[nb].strand_idx];
      const size_t ng_pts = sr_g.rest_pts.size(), nb_pts = sr_nb.rest_pts.size();
      GuideNeighbor gn{};
      gn.nb_guide = nb;
      gn.weight = 1.0f / (std::sqrt(best_d2[k]) + 0.012f * hs);
      w_sum += gn.weight;
      gn.nb_node.resize(ng_pts, 0u);
      gn.rest_dist.resize(ng_pts, 0.002f);
      for (size_t i = 0u; i < ng_pts; ++i) {
        const float ui = sr_g.free_u[i];
        size_t best_ib = std::min<size_t>(sr_nb.pin_count, nb_pts - 1u);
        float best_du = 1e9f;
        for (size_t ib = best_ib; ib < nb_pts; ++ib) {
          const float du = std::fabs(sr_nb.free_u[ib] - ui);
          if (du < best_du) { best_du = du; best_ib = ib; }
        }
        gn.nb_node[i] = static_cast<uint16_t>(best_ib);
        gn.rest_dist[i] = std::max(0.0015f, len3(to_v3(sr_nb.rest_pts[best_ib]) - to_v3(sr_g.rest_pts[i])));
      }
      gm.neighbors.push_back(std::move(gn));
    }
    if (w_sum > 1e-6f) {
      for (auto& gn : gm.neighbors) gn.weight *= (1.0f / w_sum);
    }
  }, 16u);
}

bool HairDynamicAnimator::initialize(
    const anatomy::ProceduralSkeleton& rest_skel,
    const anatomy::SkeletonRig& rig,
    const BodyGenome& genome,
    const HairPhysicsParams& base_params) {
  initialized_ = false; settled_first_frame_ = false; has_prev_mesh_snap_ = false;
  rest_skel_ = rest_skel; rig_ = rig; genome_ = genome; base_params_ = base_params;
  has_scalp_part_ = false; has_tie_ring_ = false; has_ponytail_bundle_ = false;
  mesh_collider_.clear();
  strands_.clear(); guide_strand_indices_.clear(); guide_states_.clear(); guide_meta_.clear();
  num_ponytail_guides_ = 0u; num_wisp_guides_ = 0u; num_loose_guides_ = 0u;
  num_child_strands_ = 0u; num_rigid_strands_ = 0u;

  build_head_and_body_colliders(rest_skel_);
  for (size_t pi = 0u; pi < rest_skel_.parts.size(); ++pi) {
    if (rest_skel_.parts[pi].name == "Hair_Scalp") { scalp_part_idx_ = pi; has_scalp_part_ = true; break; }
  }
  if (!has_scalp_part_) { initialized_ = true; return true; }

  const auto& scalp = rest_skel_.parts[scalp_part_idx_];
  const size_t nv = scalp.positions.size() / 3u;
  if (scalp.vertex_material.size() == nv) {
    V3 tie_sum{}; size_t tie_cnt = 0u;
    const uint8_t kTieMat = static_cast<uint8_t>(anatomy::BoneMaterialKind::GearLeather);
    for (size_t i = 0u; i < nv; ++i) {
      if (scalp.vertex_material[i] == kTieMat) {
        tie_sum = tie_sum + V3{scalp.positions[i * 3u], scalp.positions[i * 3u + 1u], scalp.positions[i * 3u + 2u]};
        ++tie_cnt;
      }
    }
    if (tie_cnt >= 16u) { has_tie_ring_ = true; tie_center_rest_ = to_a3(tie_sum * (1.0f / static_cast<float>(tie_cnt))); }
  }

  const V3 hc = to_v3(head_center_rest_), tc = to_v3(tie_center_rest_);
  const float hs = h_scale_;
  const HairFaceKeepOutLocal fk{facial_keepout_.center_local, facial_keepout_.radii_m, facial_keepout_.z_min_local};

  // Reconstruct contiguous polylines in O(N) and classify scalp-bound / wisp / ponytail / loose strands.
  float max_hair_reach_m = 0.55f * hs;
  const auto& curves = scalp.hair_curves;
  for (size_t s = 0u; s < curves.size();) {
    size_t e = s + 1u;
    while (e < curves.size() && curves[e].mat_id == curves[e - 1u].mat_id &&
           dot3(to_v3(curves[e].p0) - to_v3(curves[e - 1u].p1), to_v3(curves[e].p0) - to_v3(curves[e - 1u].p1)) <= 1e-8f) {
      ++e;
    }

    StrandRec rec{};
    rec.seg_start = s; rec.seg_count = e - s;
    const size_t n_pts = rec.seg_count + 1u;
    rec.rest_pts.resize(n_pts); rec.seg_len.resize(rec.seg_count);
    rec.arc_u.resize(n_pts, 0.0f); rec.free_u.resize(n_pts, 0.0f);
    rec.rest_pts[0] = curves[s].p0;
    float total_len = 0.0f, max_rad = 0.0001f;
    for (size_t k = 0u; k < rec.seg_count; ++k) {
      rec.rest_pts[k + 1u] = curves[s + k].p1;
      max_rad = std::max(max_rad, std::max(curves[s + k].r0, curves[s + k].r1));
      max_hair_reach_m = std::max(max_hair_reach_m, len3(to_v3(rec.rest_pts[k + 1u]) - hc) + 0.24f);
      const float sl = std::max(1e-5f, len3(to_v3(rec.rest_pts[k + 1u]) - to_v3(rec.rest_pts[k])));
      rec.seg_len[k] = sl; total_len += sl; rec.arc_u[k + 1u] = total_len;
    }
    rec.total_len_m = total_len;
    rec.max_seg_radius_m = std::clamp(max_rad, 0.00005f, 0.0020f);
    const float inv_len = 1.0f / std::max(1e-5f, total_len);
    for (float& u : rec.arc_u) u = clamp01(u * inv_len);

    const V3 p_root = to_v3(rec.rest_pts.front()), p_mid = to_v3(rec.rest_pts[n_pts / 2u]), p_tip = to_v3(rec.rest_pts.back());
    const float x_ref = (p_mid.x - hc.x) * 0.65f + (p_root.x - hc.x) * 0.35f;
    rec.side_sign = (std::fabs(x_ref) > 1e-4f) ? ((x_ref >= 0.0f) ? 1.0f : -1.0f) : (((strands_.size() & 1u) == 0u) ? 1.0f : -1.0f);

    for (size_t k = 2u; k < n_pts; ++k) {
      const V3 dl = to_v3(rec.rest_pts[k]) - hc;
      if (dl.z > fk.z_min) {
        const float qx = (dl.x - fk.ctr[0]) / fk.rad[0], qy = (dl.y - fk.ctr[1]) / fk.rad[1], qz = (dl.z - fk.ctr[2]) / fk.rad[2];
        if (qx * qx + qy * qy + qz * qz < 0.94f) { rec.rest_near_face = true; break; }
      }
    }

    StrandClass sc = StrandClass::RigidScalp;
    uint16_t pin_cnt = static_cast<uint16_t>(std::min<size_t>(n_pts, 65535u));
    float max_defl = 0.0f;
    if (rec.seg_count >= 3u && total_len >= 0.036f * hs) {
      if (has_tie_ring_) {
        const float d_rt = len3(p_root - tc), d_tt = len3(p_tip - tc);
        size_t k_tie = 0u; float min_dt = 1e9f;
        for (size_t k = 0u; k < n_pts; ++k) {
          const float dk = len3(to_v3(rec.rest_pts[k]) - tc);
          if (dk < min_dt) { min_dt = dk; k_tie = k; }
        }
        const float dist_after = len3(p_tip - to_v3(rec.rest_pts[k_tie]));
        if (d_rt < 0.044f * hs && d_tt > d_rt + 0.045f * hs && total_len >= 0.068f * hs) {
          sc = StrandClass::PonytailTail; pin_cnt = 1u;  // Pivots smoothly around tie exit tangent!
        } else if (d_rt >= 0.044f * hs && min_dt < 0.040f * hs && k_tie + 2u < n_pts && dist_after > 0.045f * hs) {
          sc = StrandClass::PonytailTail;
          pin_cnt = static_cast<uint16_t>(std::min<size_t>(k_tie + 1u, n_pts - 2u));  // Proximal scalp-to-tie bound!
        } else {
          const bool to_tie = (d_tt < d_rt - 0.004f * hs) || (min_dt < 0.044f * hs) ||
                              (dot3(safe_norm3(p_tip - p_root, V3{0.0f, -1.0f, 0.0f}),
                                    safe_norm3(tc - p_root, V3{0.0f, 0.0f, -1.0f})) > 0.38f && p_tip.y > hc.y - 0.065f * hs);
          if (!to_tie) {
            if (total_len < 0.115f * hs) { sc = StrandClass::FaceWisp; pin_cnt = 2u; max_defl = std::clamp(total_len * 0.24f, 0.012f * hs, 0.022f * hs); }
            else { sc = StrandClass::LooseWave; pin_cnt = 2u; }
          }
        }
      } else if (total_len < 0.088f * hs) {
        sc = StrandClass::FaceWisp; pin_cnt = 2u; max_defl = std::clamp(total_len * 0.24f, 0.012f * hs, 0.022f * hs);
      } else {
        sc = StrandClass::LooseWave; pin_cnt = 2u;
      }
    }

    rec.sclass = sc; rec.pin_count = pin_cnt;
    rec.is_dynamic = (sc != StrandClass::RigidScalp) && (pin_cnt < n_pts);
    rec.is_ponytail_tail = (sc == StrandClass::PonytailTail);
    rec.max_deflection_m = max_defl;
    const size_t pin_last = std::min<size_t>(pin_cnt > 0u ? (pin_cnt - 1u) : 0u, n_pts - 1u);
    rec.pin_u = rec.arc_u[pin_last];
    rec.free_len_m = std::max(1e-4f, total_len * (1.0f - rec.pin_u));
    const float inv_fs = 1.0f / std::max(1e-5f, 1.0f - rec.pin_u);
    for (size_t k = 0u; k < n_pts; ++k) rec.free_u[k] = (k <= pin_last) ? 0.0f : clamp01((rec.arc_u[k] - rec.pin_u) * inv_fs);
    strands_.push_back(std::move(rec));
    s = e;
  }

  mesh_collider_.prepare_topology(rest_skel_, head_center_rest_, max_hair_reach_m);
  if (mesh_collider_.has_torso_or_cloth()) {
    refit_interior_capsules_for_mesh(rest_skel_);
  }

  // Stratified guide selection guaranteeing representation for ponytail tails, loose waves, and wisps.
  std::vector<size_t> tail_idx, loose_idx, wisp_idx;
  for (size_t i = 0u; i < strands_.size(); ++i) {
    if (!strands_[i].is_dynamic) { ++num_rigid_strands_; continue; }
    if (strands_[i].sclass == StrandClass::PonytailTail) tail_idx.push_back(i);
    else if (strands_[i].sclass == StrandClass::FaceWisp) wisp_idx.push_back(i);
    else loose_idx.push_back(i);
  }
  constexpr size_t kMaxGuides = 1024u;
  const size_t n_dyn = tail_idx.size() + loose_idx.size() + wisp_idx.size();
  size_t g_tail = tail_idx.size(), g_loose = loose_idx.size(), g_wisp = wisp_idx.size();
  if (n_dyn > kMaxGuides) {
    g_wisp = std::min<size_t>(wisp_idx.size(), std::min<size_t>(160u, std::max<size_t>(wisp_idx.empty() ? 0u : 48u, (wisp_idx.size() * kMaxGuides) / n_dyn)));
    const size_t rem = kMaxGuides - g_wisp, bt = tail_idx.size() + loose_idx.size();
    if (bt > 0u) {
      g_tail = std::min(tail_idx.size(), (tail_idx.size() * rem + bt - 1u) / bt);
      g_loose = std::min(loose_idx.size(), rem - g_tail);
      if (g_tail + g_loose < rem && g_tail < tail_idx.size()) g_tail = std::min(tail_idx.size(), rem - g_loose);
    }
  }

  auto push_guides = [&](const std::vector<size_t>& bucket, size_t take) {
    for (size_t k = 0u; k < take; ++k) {
      const size_t si = bucket[(take == bucket.size()) ? k : ((k * bucket.size()) / take)];
      auto& sr = strands_[si];
      sr.guide_idx = static_cast<int32_t>(guide_strand_indices_.size());
      guide_strand_indices_.push_back(si);
      const float sm = (sr.sclass == StrandClass::PonytailTail) ? 0.96f : ((sr.sclass == StrandClass::FaceWisp) ? 1.15f : 1.00f);
      guide_states_.push_back(init_hair_strand_state(sr.rest_pts, static_cast<uint32_t>((si + 1u) * 2654435761u), sm, sr.pin_count >= 2u));
      GuideSimMeta gm{si, sr.sclass, sr.pin_count, sr.free_len_m, sr.side_sign, sr.max_deflection_m, sr.max_seg_radius_m,
                      sr.rest_near_face, std::vector<float>(sr.rest_pts.size(), 1.0f), sr.free_u, {}};
      for (size_t i = 0u; i < sr.rest_pts.size(); ++i) {
        if (i < sr.pin_count) gm.inv_m[i] = 0.0f;
        else {
          const float u = sr.free_u[i];
          // Heavy mid-to-lower distributed mass profile (~110 g thick ponytail belly vs tapered distal tips).
          const float m = (sr.sclass == StrandClass::PonytailTail)
                              ? (0.85f + 0.55f * std::sin(std::min(1.0f, u * 1.15f) * kPi))
                              : (0.72f + 0.38f * (1.0f - 0.52f * u));
          gm.inv_m[i] = 1.0f / std::max(0.45f, m);
        }
      }
      guide_meta_.push_back(std::move(gm));
      if (sr.sclass == StrandClass::PonytailTail) ++num_ponytail_guides_;
      else if (sr.sclass == StrandClass::FaceWisp) ++num_wisp_guides_;
      else ++num_loose_guides_;
    }
  };
  const size_t g_tot = g_tail + g_loose + g_wisp;
  guide_strand_indices_.reserve(g_tot); guide_states_.reserve(g_tot); guide_meta_.reserve(g_tot);
  push_guides(tail_idx, g_tail); push_guides(loose_idx, g_loose); push_guides(wisp_idx, g_wisp);

  has_ponytail_bundle_ = (num_ponytail_guides_ >= 2u);
  build_guide_clump_graph();

  // Bind every non-guide dynamic child strand to its 3 closest same-class guides in parallel.
  const size_t n_guides = guide_states_.size();
  struct GBind { V3 r, m, t; StrandClass sc; };
  std::vector<GBind> gf(n_guides);
  for (size_t g = 0u; g < n_guides; ++g) {
    const auto& sr = strands_[guide_strand_indices_[g]];
    gf[g] = {to_v3(sr.rest_pts.front()), to_v3(sr.rest_pts[sr.rest_pts.size() / 2u]), to_v3(sr.rest_pts.back()), sr.sclass};
  }
  std::vector<size_t> children;
  children.reserve(n_dyn > n_guides ? (n_dyn - n_guides) : 0u);
  for (size_t i = 0u; i < strands_.size(); ++i) if (strands_[i].is_dynamic && strands_[i].guide_idx < 0) children.push_back(i);
  num_child_strands_ = children.size();
  if (!children.empty() && n_guides > 0u) {
    bs::parallel_for(0u, children.size(), [&](size_t ci) {
      auto& sr = strands_[children[ci]];
      const V3 rc = to_v3(sr.rest_pts.front()), mc = to_v3(sr.rest_pts[sr.rest_pts.size() / 2u]), tc_p = to_v3(sr.rest_pts.back());
      std::array<float, 3> bd2{1e30f, 1e30f, 1e30f}; std::array<uint32_t, 3> bg{0u, 0u, 0u};
      for (size_t g = 0u; g < n_guides; ++g) {
        if (gf[g].sc != sr.sclass) continue;
        const V3 dr = rc - gf[g].r, dm = mc - gf[g].m, dt = tc_p - gf[g].t;
        const float d2 = 2.0f * dot3(dr, dr) + 1.4f * dot3(dm, dm) + 0.65f * dot3(dt, dt);
        if (d2 < bd2[2]) {
          if (d2 < bd2[0]) { bd2[2] = bd2[1]; bg[2] = bg[1]; bd2[1] = bd2[0]; bg[1] = bg[0]; bd2[0] = d2; bg[0] = static_cast<uint32_t>(g); }
          else if (d2 < bd2[1]) { bd2[2] = bd2[1]; bg[2] = bg[1]; bd2[1] = d2; bg[1] = static_cast<uint32_t>(g); }
          else { bd2[2] = d2; bg[2] = static_cast<uint32_t>(g); }
        }
      }
      uint8_t cnt = 0u; float wsum = 0.0f; std::array<float, 3> w{0.0f, 0.0f, 0.0f};
      for (int k = 0; k < 3; ++k) if (bd2[k] < 1e20f) { w[k] = 1.0f / (std::sqrt(bd2[k]) + 0.008f * hs); wsum += w[k]; ++cnt; }
      sr.bind_count = (cnt == 0u) ? 1u : cnt;
      if (cnt == 0u) { sr.bind_guides[0] = 0u; sr.bind_weights[0] = 1.0f; }
      else for (uint8_t k = 0u; k < cnt; ++k) { sr.bind_guides[k] = bg[k]; sr.bind_weights[k] = w[k] / std::max(1e-6f, wsum); }
    }, 64u);
  }
  initialized_ = true;
  return true;
}

void HairDynamicAnimator::solve_guides_substep(
    const std::array<float, 16>& m_head, const HairCollisionRig& live_rig, const HairBodyMeshCollider* live_mesh,
    const HairPhysicsParams& params, float sub_dt, float t_sub, bool calm_settle,
    size_t& out_pushes, float& out_max_strain_pct) {
  out_pushes = 0u; out_max_strain_pct = 0.0f;
  const size_t ng = guide_states_.size();
  if (ng == 0u) return;

  const float dt = std::clamp(sub_dt, 0.0015f, 0.020f);
  const float inv_dt = 1.0f / dt;
  const float wet = clamp01(params.wetness_01);
  const float stiff_u = std::clamp(params.stiffness_01, 0.15f, 1.0f);
  const float curl_u = std::clamp(params.curl_retention_01 * (1.0f - 0.45f * wet), 0.15f, 1.0f);
  const V3 grav_w = to_v3(params.gravity_mps2) * (1.0f + 0.40f * wet);
  const V3 wind_base = calm_settle ? V3{} : to_v3(params.wind_mps);
  const float fric_sc = 0.95f + 0.30f * wet;
  const HairFaceKeepOutLocal fk{facial_keepout_.center_local, facial_keepout_.radii_m, facial_keepout_.z_min_local};

  std::vector<std::vector<V3>> prev_pos(ng), snap_pos(ng), snap_vel(ng), rest_seg_w(ng), rest_dir_w(ng);

  // Step 1: Anchor update, full gravitational dominance, mass-weighted aerodynamic coupling & symmetric Cosserat bend.
  bs::parallel_for(0u, ng, [&](size_t g) {
    const auto& gm = guide_meta_[g];
    const auto& sr = strands_[gm.strand_idx];
    auto& st = guide_states_[g];
    const size_t n = sr.rest_pts.size();
    prev_pos[g].resize(n);
    rest_seg_w[g].resize(n > 1u ? (n - 1u) : 0u);
    rest_dir_w[g].resize(n > 1u ? (n - 1u) : 0u);

    for (size_t i = 0u; i < n; ++i) {
      prev_pos[g][i] = to_v3(st.pos[i]);
      st.rest_pos[i] = to_a3(xform_pt(m_head, to_v3(sr.rest_pts[i])));
    }
    for (size_t i = 0u; i + 1u < n; ++i) {
      rest_seg_w[g][i] = to_v3(st.rest_pos[i + 1u]) - to_v3(st.rest_pos[i]);
      rest_dir_w[g][i] = safe_norm3(rest_seg_w[g][i], V3{0.0f, -1.0f, 0.0f});
    }

    const size_t p_end = std::min<size_t>(gm.pin_count, n);
    for (size_t i = 0u; i < p_end; ++i) {
      V3 vp = (to_v3(st.rest_pos[i]) - prev_pos[g][i]) * inv_dt;
      const float vs = len3(vp);
      if (vs > 2.2f) vp = vp * (2.2f / vs);
      st.pos[i] = st.rest_pos[i];
      st.vel[i] = to_a3(vp);
    }

    // Heavy gravitational dominance + decoupled wind-per-mass coupling + velvety anisotropic viscous damping.
    for (size_t i = p_end; i < n; ++i) {
      const float s = gm.free_u[i];
      V3 p = to_v3(st.pos[i]), v = to_v3(st.vel[i]);
      const V3 t_hat = safe_norm3(p - to_v3(st.pos[i - 1u]), rest_dir_w[g][i - 1u]);
      const V3 v_par = t_hat * dot3(v, t_hat);
      const V3 v_perp = v - v_par;

      float k_dp = 1.6f, k_dpar = 0.6f, c_wp = 0.6f, c_wpar = 0.16f, g_mult = 1.0f;
      if (gm.sclass == StrandClass::PonytailTail) {
        // Dense ~115 g ponytail: heavy gravitational dominance, calm viscous air damping & low wind lift.
        k_dp = (1.42f + 0.62f * s) * (1.0f - 0.15f * wet);
        k_dpar = 0.62f + 0.25f * s;
        c_wp = (0.35f + 0.24f * s) * (1.0f - 0.25f * wet);
        c_wpar = 0.10f;
        g_mult = 0.85f + 0.22f * smoothstep01(0.08f, 0.36f, s);  // Pure ~1.07g heavy downward hang!
      } else if (gm.sclass == StrandClass::FaceWisp) {
        k_dp = 4.80f + 1.80f * s; k_dpar = 1.90f; c_wp = 1.35f + 0.50f * s; c_wpar = 0.40f; g_mult = 0.60f;
      } else {
        k_dp = (1.95f + 0.95f * s) * (1.0f - 0.15f * wet);
        k_dpar = 0.75f + 0.30f * s;
        c_wp = (0.70f + 0.40f * s) * (1.0f - 0.25f * wet);
        c_wpar = 0.18f;
        g_mult = 0.76f + 0.32f * smoothstep01(0.08f, 0.38f, s);
      }
      const float k_dp_eff = k_dp * (1.0f + 0.55f * len3(v_perp));
      v = v_perp * std::exp(-k_dp_eff * dt) + v_par * std::exp(-k_dpar * dt);
      const V3 v_air = eval_coherent_wind(p, wind_base, params.turbulence_01, t_sub);
      if (len3(v_air) > 1e-4f) {
        const V3 vr = v_air - v;
        const V3 vr_par = t_hat * dot3(vr, t_hat);
        v = v + ((vr - vr_par) * c_wp + vr_par * c_wpar) * dt;
      }
      v = v + grav_w * ((calm_settle ? (0.45f * g_mult) : g_mult) * dt);
      p = p + v * dt;

      // Soft root/crown/tie rest-shape memory: smooth C2 elastic-exit arch over first 5..7 cm, then pure heavy weight!
      const V3 rest_tgt = to_v3(st.rest_pos[i]);
      if (gm.sclass == StrandClass::PonytailTail) {
        const float d_tie_m = s * gm.free_len_m;
        const float u_ex = clamp01(d_tie_m / 0.068f);
        const float q_ex = 1.0f - u_ex * u_ex * u_ex * (u_ex * (u_ex * 6.0f - 15.0f) + 10.0f);
        const float omega_r = (16.0f * q_ex + 2.4f * std::exp(-s / 0.13f) + 0.05f) * (0.72f + 0.40f * stiff_u);
        p = p + (rest_tgt - p) * std::clamp(1.0f - std::exp(-omega_r * dt), 0.0f, 0.26f);
      } else if (gm.sclass == StrandClass::FaceWisp) {
        const float omega_w = (26.0f * std::exp(-s / 0.55f) + 9.0f) * (0.75f + 0.40f * stiff_u);
        p = p + (rest_tgt - p) * std::clamp(1.0f - std::exp(-omega_w * dt), 0.03f, 0.48f);
        p = clamp_wisp_deflection(p, rest_tgt, gm.max_deflection_m * smoothstep01(0.0f, 0.35f, s));
      } else {
        const float omega_cr = (36.0f * std::exp(-s / 0.22f) + 1.0f) * (0.68f + 0.50f * stiff_u);
        p = p + (rest_tgt - p) * std::clamp(1.0f - std::exp(-omega_cr * dt), 0.0f, 0.42f);
      }
      st.pos[i] = to_a3(p); st.vel[i] = to_a3(v);
    }

    // Energy-conserving symmetric 3-node Cosserat rest-curvature bending with progressive C1 elastic-exit taper.
    const float sc_fac = (0.55f + 0.65f * stiff_u) * (0.62f + 0.48f * curl_u) * st.stiffness_mult;
    for (int b_it = 0; b_it < 2; ++b_it) {
      if (p_end < n && p_end >= 1u) {
        const V3 tgt0 = to_v3(st.pos[p_end - 1u]) + rest_seg_w[g][p_end - 1u];
        const float om0 = (gm.sclass == StrandClass::PonytailTail) ? (32.0f * sc_fac) : (28.0f * sc_fac);
        const float k0 = std::clamp(1.0f - std::exp(-om0 * dt), 0.008f, 0.34f);
        st.pos[p_end] = to_a3(to_v3(st.pos[p_end]) + (tgt0 - to_v3(st.pos[p_end])) * k0);
      }
      for (size_t i = std::max<size_t>(2u, p_end + 1u); i < n; ++i) {
        const float s = gm.free_u[i];
        const float d_tie_m = s * gm.free_len_m;
        const float w0 = gm.inv_m[i - 2u], w1 = gm.inv_m[i - 1u], w2 = gm.inv_m[i];
        const float w_tot = w0 + 4.0f * w1 + w2;
        if (w_tot <= 1e-6f) continue;
        V3 p0 = to_v3(st.pos[i - 2u]), p1 = to_v3(st.pos[i - 1u]), p2 = to_v3(st.pos[i]);
        const V3 t0_cur = safe_norm3(p1 - p0, rest_dir_w[g][i - 2u]);
        const V3 cos_seg = rotate_minimal_from_to(rest_dir_w[g][i - 2u], t0_cur, rest_seg_w[g][i - 1u]);
        const V3 err = (p2 - p1) - cos_seg;
        const float om_b = (gm.sclass == StrandClass::PonytailTail)
                               ? ((1.5f + 26.0f * std::exp(-d_tie_m / 0.022f) + 5.5f * std::exp(-s / 0.16f)) * sc_fac)
                               : ((9.5f + 42.0f * std::exp(-s / 0.26f)) * sc_fac);
        const float kb = std::clamp(1.0f - std::exp(-om_b * dt), 0.010f, 0.38f);
        const V3 corr = err * (kb / w_tot);
        if (w0 > 0.0f) st.pos[i - 2u] = to_a3(p0 - corr * w0);
        if (w1 > 0.0f) st.pos[i - 1u] = to_a3(p1 + corr * (2.0f * w1));
        if (w2 > 0.0f) st.pos[i] = to_a3(p2 - corr * w2);
      }
    }
  }, 16u);

  const bool use_bundle = clump_cohesion_enabled_ && has_ponytail_bundle_ && (num_ponytail_guides_ >= 2u);
  auto reduce_bundle_bins = [&](auto&& getter) -> std::array<V3, kBundleBins> {
    std::array<V3, kBundleBins> acc{};
    for (size_t g = 0u; g < ng; ++g) {
      const auto& gm = guide_meta_[g];
      if (gm.sclass != StrandClass::PonytailTail) continue;
      const auto& seq = getter(g);
      const size_t p0 = std::min<size_t>(gm.pin_count > 0u ? (gm.pin_count - 1u) : 0u, seq.size() - 1u);
      for (size_t b = 0u; b < kBundleBins; ++b) {
        acc[b] = acc[b] + sample_polyline_at_u(seq, gm.free_u, p0, static_cast<float>(b) / static_cast<float>(kBundleBins - 1u));
      }
    }
    const float inv_pg = 1.0f / static_cast<float>(num_ponytail_guides_);
    for (auto& v : acc) v = v * inv_pg;
    return acc;
  };

  // Step 2 & 3: Passive ponytail bundle mean-delta cohesion + Jacobi K-nearest clump cohesion (bit-exact 1T == 8T).
  std::array<V3, kBundleBins> b_delta{};
  if (use_bundle) {
    const auto b_live = reduce_bundle_bins([&](size_t g) -> const auto& { return guide_states_[g].pos; });
    const auto b_rest = reduce_bundle_bins([&](size_t g) -> const auto& { return guide_states_[g].rest_pos; });
    for (size_t b = 0u; b < kBundleBins; ++b) b_delta[b] = b_live[b] - b_rest[b];
  }

  if (clump_cohesion_enabled_ && ng >= 2u) {
    bs::parallel_for(0u, ng, [&](size_t g) {
      const auto& st = guide_states_[g];
      snap_pos[g].resize(st.pos.size());
      for (size_t i = 0u; i < st.pos.size(); ++i) snap_pos[g][i] = to_v3(st.pos[i]);
    }, 32u);
    bs::parallel_for(0u, ng, [&](size_t g) {
      const auto& gm = guide_meta_[g];
      auto& st = guide_states_[g];
      const size_t n = st.pos.size(), p_end = std::min<size_t>(gm.pin_count, n);
      for (size_t i = p_end; i < n; ++i) {
        const float s = gm.free_u[i];
        V3 p_i = snap_pos[g][i];
        const V3 delta_g = p_i - to_v3(st.rest_pos[i]);
        if (!gm.neighbors.empty()) {
          V3 sum_d{}, band{}; float sum_w = 0.0f;
          for (const auto& nb : gm.neighbors) {
            const uint32_t jg = nb.nb_guide; const size_t ib = nb.nb_node[i];
            const V3 p_nb = snap_pos[jg][ib], diff = p_nb - p_i;
            const float d = len3(diff), d_rest = nb.rest_dist[i];
            const float exc = std::max(0.0f, d - d_rest * 1.25f);
            const float w = nb.weight / (1.0f + (exc / 0.050f) * (exc / 0.050f));
            sum_d = sum_d + (p_nb - to_v3(guide_states_[jg].rest_pos[ib])) * w; sum_w += w;
            const float d_hi = d_rest * (1.14f + 0.16f * s), d_lo = d_rest * 0.68f;
            if (d > d_hi && d > 1e-6f) band = band + diff * (((d - d_hi) / d) * w);
            else if (d < d_lo && d > 1e-6f) band = band - diff * (((d_lo - d) / d) * (0.35f * w));
          }
          if (sum_w > 1e-5f) {
            const float oc = (gm.sclass == StrandClass::PonytailTail) ? (38.0f * (1.0f - 0.25f * s))
                             : ((gm.sclass == StrandClass::FaceWisp) ? (28.0f * (1.0f - 0.22f * s)) : (36.0f * (1.0f - 0.30f * s)));
            const float kc = std::clamp(1.0f - std::exp(-oc * (1.0f + 0.25f * wet) * dt), 0.0f, 0.38f);
            const float inv_w = 1.0f / sum_w;
            p_i = p_i + (sum_d * inv_w - delta_g) * kc + band * (0.35f * kc * inv_w);
          }
        }
        if (use_bundle && gm.sclass == StrandClass::PonytailTail) {
          const V3 bd = sample_bins_at_u(b_delta, s);
          p_i = p_i + (bd - delta_g) * std::clamp(1.0f - std::exp(-(28.0f * (1.0f - 0.24f * s)) * dt), 0.0f, 0.32f);
        }
        st.pos[i] = to_a3(p_i);
      }
    }, 16u);
  }

  // Step 4: Bidirectional XPBD inextensibility + Top-down FTL + Facial keep-out + Coulomb capsule slide.
  std::vector<size_t> strand_pushes(ng, 0u);
  std::vector<float> strand_strain(ng, 0.0f);
  bs::parallel_for(0u, ng, [&](size_t g) {
    const auto& gm = guide_meta_[g];
    auto& st = guide_states_[g];
    const size_t n = st.pos.size(), p_end = std::min<size_t>(gm.pin_count, n);
    size_t loc_pushes = 0u;
    std::vector<V3> ftl_corr(n, V3{}), coll_push(n, V3{});
    std::vector<float> node_cdrag(n, 0.0f);

    for (size_t i = n - 1u; i >= p_end && i >= 1u; --i) {
      const float w0 = gm.inv_m[i - 1u], w1 = gm.inv_m[i], ws = w0 + w1;
      if (ws <= 1e-6f) continue;
      const V3 p0 = to_v3(st.pos[i - 1u]), p1 = to_v3(st.pos[i]), diff = p1 - p0;
      const float d = len3(diff);
      if (d > 1e-7f) {
        const V3 nd = diff * ((d - st.seg_len[i - 1u]) / d);
        st.pos[i - 1u] = to_a3(p0 + nd * (w0 / ws));
        st.pos[i] = to_a3(p1 - nd * (w1 / ws));
      }
    }
    for (int iter = 0; iter < 2; ++iter) {
      const HairBodyMeshCollider* iter_mesh = (iter == 1) ? live_mesh : nullptr;
      for (size_t i = 0u; i < p_end; ++i) st.pos[i] = st.rest_pos[i];
      bool prev_near = true;
      for (size_t i = p_end; i < n; ++i) {
        const V3 p_prev = to_v3(st.pos[i - 1u]);
        V3 p_cur = to_v3(st.pos[i]), v_cur = to_v3(st.vel[i]);
        const V3 p_before = p_cur, diff = p_cur - p_prev;
        const float L0 = st.seg_len[i - 1u], d = len3(diff);
        p_cur = (d > 1e-7f) ? (p_prev + diff * (L0 / d)) : (p_prev + rest_seg_w[g][i - 1u]);
        // Smooth C2 quintic elastic-exit curvature cone over first ~7.5 cm past ponytail tie (zero post-tie hinge kink!).
        const float d_tie_cur = gm.free_u[i] * gm.free_len_m;
        if (gm.sclass == StrandClass::PonytailTail && d_tie_cur <= 0.075f) {
          const V3 d_cur = safe_norm3(p_cur - p_prev, rest_dir_w[g][i - 1u]);
          V3 d_ref = rest_dir_w[g][i - 1u];
          if (i > p_end && i >= 2u) {
            const V3 t_prev = safe_norm3(p_prev - to_v3(st.pos[i - 2u]), rest_dir_w[g][i - 2u]);
            d_ref = safe_norm3(rotate_minimal_from_to(rest_dir_w[g][i - 2u], t_prev, rest_dir_w[g][i - 1u]), d_ref);
          }
          const float u_c = clamp01(d_tie_cur / 0.075f);
          const float q_c = u_c * u_c * u_c * (u_c * (u_c * 6.0f - 15.0f) + 10.0f);
          const float max_ang = (i == p_end) ? 0.14f : (0.15f + 0.30f * q_c);
          p_cur = p_prev + clamp_cone_dir(d_cur, d_ref, max_ang) * L0;
        }
        const V3 p_pre_coll = p_cur;
        float h_clr = 0.0f, b_clr = params.strand_clearance_m, c_clr = params.strand_clearance_m;
        HairBodyMeshCollider::compute_role_clearances(
            static_cast<uint8_t>(gm.sclass), gm.free_u[i], params.strand_clearance_m, gm.max_seg_radius_m,
            iter_mesh && iter_mesh->has_head_mesh(), h_clr, b_clr, c_clr);
        if (gm.sclass == StrandClass::PonytailTail) {
          b_clr = std::max(b_clr, 0.0044f);
          c_clr = std::max(c_clr, 0.0039f);
        }
        float cdrag = 0.0f;
        bool cur_near = false;
        std::array<float, 3> pc_a = to_a3(p_cur), pv_a = to_a3(prev_pos[g][i]), vc_a = to_a3(v_cur);
        bool hit = resolve_hybrid_hair_collisions(
            pc_a, &pv_a, &vc_a, live_rig, iter_mesh, fk, params.strand_clearance_m,
            h_clr, b_clr, c_clr, fric_sc, gm.side_sign, gm.rest_near_face, 1, nullptr, nullptr, &cdrag, false, &cur_near);
        if (!hit && iter_mesh && iter_mesh->has_any_triangles() && (cur_near || prev_near || L0 > 0.022f)) {
          if (iter_mesh->resolve_segment_chord(to_a3(p_prev), pc_a, h_clr, b_clr, c_clr, nullptr, nullptr, false)) {
            cdrag = std::max(cdrag, 0.34f);
            hit = true;
            cur_near = true;
          }
        }
        if (hit) {
          ++loc_pushes;
          node_cdrag[i] = std::max(node_cdrag[i], cdrag);
          enforce_inextensible_hair_slide(
              to_a3(p_prev), pc_a, L0, live_rig, iter_mesh, fk, params.strand_clearance_m,
              h_clr, b_clr, c_clr, gm.side_sign, gm.rest_near_face, to_a3(rest_seg_w[g][i - 1u]), &prev_near);
          p_cur = to_v3(pc_a); v_cur = to_v3(vc_a);
          coll_push[i] = coll_push[i] + (p_cur - p_pre_coll);
        } else {
          prev_near = cur_near;
          p_cur = to_v3(pc_a); v_cur = to_v3(vc_a);
        }
        if (iter == 0) ftl_corr[i] = p_pre_coll - p_before;
        st.pos[i] = to_a3(p_cur); st.vel[i] = to_a3(v_cur);
      }
    }

    // Inelastic collision depenetration (zero bounce-kick!), heavy internal damping & Rayleigh cuticle friction.
    const float c_int = (gm.sclass == StrandClass::FaceWisp) ? 2.80f
                        : ((gm.sclass == StrandClass::PonytailTail) ? 0.78f : 0.94f);
    const float retain = calm_settle ? 0.35f : std::exp(-c_int * dt);
    const float v_cap = (gm.sclass == StrandClass::PonytailTail) ? 1.75f
                        : ((gm.sclass == StrandClass::FaceWisp) ? 1.40f : 2.25f);
    float max_str = 0.0f;
    for (size_t i = p_end; i < n; ++i) {
      V3 p_cur = to_v3(st.pos[i]);
      if (!std::isfinite(p_cur.x) || !std::isfinite(p_cur.y) || !std::isfinite(p_cur.z)) { p_cur = to_v3(st.rest_pos[i]); st.pos[i] = st.rest_pos[i]; }
      V3 vn = (p_cur - prev_pos[g][i]) * inv_dt;
      if (i + 1u < n) vn = vn - ftl_corr[i + 1u] * (0.22f * inv_dt);
      // Inelastic e=0 contact: kill spurious outward capsule-depenetration bounce without inward suction!
      const float c_len = len3(coll_push[i]);
      if (c_len > 1e-6f) {
        const V3 n_c = coll_push[i] * (1.0f / c_len);
        const float v_n = dot3(vn, n_c);
        if (v_n > 0.0f) vn = vn - n_c * (v_n - std::min(v_n * 0.20f, 0.16f));
      }
      const float slide_retain = (node_cdrag[i] > 0.0f) ? std::exp(-(28.0f * node_cdrag[i]) * dt) : 1.0f;
      vn = vn * (retain * slide_retain);
      const float vm = len3(vn);
      if (!std::isfinite(vm)) vn = {};
      else if (vm > v_cap) vn = vn * (v_cap / vm);
      st.vel[i] = to_a3(vn);
    }
    // DT-invariant symmetric Rayleigh strain-rate damping (dissipates snappy whip while keeping heavy pendulum swing!).
    if (!calm_settle) {
      const float om_ray = (gm.sclass == StrandClass::PonytailTail) ? 25.0f : 16.0f;
      const float k_ray = std::clamp(1.0f - std::exp(-om_ray * dt), 0.0f, 0.28f);
      for (int r_it = 0; r_it < 2; ++r_it) {
        for (size_t i = p_end; i < n; ++i) {
          const float w0 = gm.inv_m[i - 1u], w1 = gm.inv_m[i], ws = w0 + w1;
          if (ws <= 1e-6f) continue;
          const V3 t_seg = safe_norm3(to_v3(st.pos[i]) - to_v3(st.pos[i - 1u]), rest_dir_w[g][i - 1u]);
          const V3 dv = to_v3(st.vel[i]) - to_v3(st.vel[i - 1u]);
          const V3 dv_perp = dv - t_seg * dot3(dv, t_seg);
          if (w0 > 0.0f) st.vel[i - 1u] = to_a3(to_v3(st.vel[i - 1u]) + dv_perp * (k_ray * (w0 / ws)));
          st.vel[i] = to_a3(to_v3(st.vel[i]) - dv_perp * (k_ray * (w1 / ws)));
        }
      }
    }
    for (size_t i = 0u; i + 1u < n; ++i) {
      const float d = len3(to_v3(st.pos[i + 1u]) - to_v3(st.pos[i]));
      max_str = std::max(max_str, std::fabs(d - st.seg_len[i]) / std::max(1e-5f, st.seg_len[i]) * 100.0f);
    }
    strand_pushes[g] = loc_pushes; strand_strain[g] = max_str;
  }, 16u);

  // Step 5: Post-FTL Jacobi inter-strand sliding velocity friction (coherent silky lock momentum).
  if (clump_cohesion_enabled_ && !calm_settle && ng >= 2u) {
    bs::parallel_for(0u, ng, [&](size_t g) {
      const auto& st = guide_states_[g];
      snap_vel[g].resize(st.vel.size());
      for (size_t i = 0u; i < st.vel.size(); ++i) snap_vel[g][i] = to_v3(st.vel[i]);
    }, 32u);
    const std::array<V3, kBundleBins> post_bv = use_bundle ? reduce_bundle_bins([&](size_t g) -> const auto& { return snap_vel[g]; })
                                                           : std::array<V3, kBundleBins>{};
    bs::parallel_for(0u, ng, [&](size_t g) {
      const auto& gm = guide_meta_[g];
      auto& st = guide_states_[g];
      const size_t n = st.vel.size(), p_end = std::min<size_t>(gm.pin_count, n);
      for (size_t i = p_end; i < n; ++i) {
        const float s = gm.free_u[i];
        V3 vi = snap_vel[g][i];
        if (!gm.neighbors.empty()) {
          V3 v_sum{}; float w_sum = 0.0f;
          const V3 pi = to_v3(st.pos[i]);
          for (const auto& nb : gm.neighbors) {
            const uint32_t jg = nb.nb_guide; const size_t ib = nb.nb_node[i];
            const float exc = std::max(0.0f, len3(to_v3(guide_states_[jg].pos[ib]) - pi) - nb.rest_dist[i] * 1.30f);
            const float w = nb.weight / (1.0f + (exc / 0.050f) * (exc / 0.050f));
            v_sum = v_sum + snap_vel[jg][ib] * w; w_sum += w;
          }
          if (w_sum > 1e-5f) {
            const float ov = (gm.sclass == StrandClass::PonytailTail) ? (44.0f * (1.0f - 0.25f * s)) : (38.0f * (1.0f - 0.28f * s));
            vi = vi + (v_sum * (1.0f / w_sum) - vi) * std::clamp(1.0f - std::exp(-ov * dt), 0.0f, 0.42f);
          }
        }
        if (use_bundle && gm.sclass == StrandClass::PonytailTail) {
          vi = vi + (sample_bins_at_u(post_bv, s) - vi) * std::clamp(1.0f - std::exp(-(30.0f * (1.0f - 0.24f * s)) * dt), 0.0f, 0.34f);
        }
        st.vel[i] = to_a3(vi);
      }
    }, 16u);
  }

  for (size_t g = 0u; g < ng; ++g) {
    out_pushes += strand_pushes[g];
    out_max_strain_pct = std::max(out_max_strain_pct, strand_strain[g]);
  }
}

void HairDynamicAnimator::write_live_curves_to_skeleton(
    anatomy::ProceduralSkeleton& out_skel, const std::array<float, 16>& m_head, const HairCollisionRig& live_rig,
    const HairBodyMeshCollider* live_mesh, float clearance_m, bool rebuild_prism_mesh,
    float& out_mean_lag_mm, float& out_max_lag_mm, float& out_max_scalp_drift_mm, float& out_mean_clump_spread_mm) const {
  out_mean_lag_mm = 0.0f; out_max_lag_mm = 0.0f; out_max_scalp_drift_mm = 0.0f; out_mean_clump_spread_mm = 0.0f;
  if (!has_scalp_part_ || scalp_part_idx_ >= out_skel.parts.size()) return;
  auto& scalp = out_skel.parts[scalp_part_idx_];
  auto& curves = scalp.hair_curves;
  if (curves.empty()) return;

  const size_t n_guides = guide_states_.size();
  std::vector<std::vector<V3>> guide_deltas(n_guides);
  double lag_sum = 0.0, spread_sum = 0.0;
  size_t spread_cnt = 0u;
  for (size_t g = 0u; g < n_guides; ++g) {
    const auto& gm = guide_meta_[g];
    const auto& sr = strands_[gm.strand_idx];
    const auto& st = guide_states_[g];
    const size_t n = sr.rest_pts.size();
    guide_deltas[g].resize(n);
    for (size_t j = 0u; j < n; ++j) {
      guide_deltas[g][j] = to_v3(st.pos[j]) - xform_pt(m_head, to_v3(sr.rest_pts[j]));
      if (j < gm.pin_count) out_max_scalp_drift_mm = std::max(out_max_scalp_drift_mm, len3(guide_deltas[g][j]) * 1000.0f);
    }
    const float tip_lag = len3(guide_deltas[g].back()) * 1000.0f;
    lag_sum += static_cast<double>(tip_lag);
    out_max_lag_mm = std::max(out_max_lag_mm, tip_lag);
    if (!gm.neighbors.empty() && n > 1u) {
      const V3 tip_g = to_v3(st.pos.back());
      const size_t last = n - 1u;
      for (const auto& nb : gm.neighbors) {
        const float d_now = len3(to_v3(guide_states_[nb.nb_guide].pos[nb.nb_node[last]]) - tip_g);
        spread_sum += static_cast<double>(std::fabs(d_now - nb.rest_dist[last]) * 1000.0f);
        ++spread_cnt;
      }
    }
  }
  if (n_guides > 0u) out_mean_lag_mm = static_cast<float>(lag_sum / static_cast<double>(n_guides));
  if (spread_cnt > 0u) out_mean_clump_spread_mm = static_cast<float>(spread_sum / static_cast<double>(spread_cnt));

  const HairFaceKeepOutLocal fk{facial_keepout_.center_local, facial_keepout_.radii_m, facial_keepout_.z_min_local};
  const bool has_mesh = (live_mesh && live_mesh->has_any_triangles());
  const bool has_head_mesh = (live_mesh && live_mesh->has_head_mesh());
  const float nape_y_lim = live_rig.head.center[1] - 0.030f * h_scale_;
  bs::parallel_for(0u, strands_.size(), [&](size_t si) {
    const auto& sr = strands_[si];
    if (sr.seg_start + sr.seg_count > curves.size()) return;
    const size_t n = sr.rest_pts.size();
    if (!sr.is_dynamic) {
      V3 p_prev = xform_pt(m_head, to_v3(sr.rest_pts[0]));
      float rh_clr = 0.0f, rb_clr = clearance_m, rc_clr = clearance_m;
      if (has_mesh) {
        HairBodyMeshCollider::compute_role_clearances(0u, 0.0f, clearance_m, sr.max_seg_radius_m, has_head_mesh, rh_clr, rb_clr, rc_clr);
      }
      for (size_t k = 0u; k < sr.seg_count; ++k) {
        V3 p_next = xform_pt(m_head, to_v3(sr.rest_pts[k + 1u]));
        if (has_mesh) {
          const float eff_h = (p_next.y < nape_y_lim) ? rh_clr : 0.0f;
          std::array<float, 3> pn_a = to_a3(p_next);
          (void)live_mesh->resolve_point(pn_a, nullptr, nullptr, eff_h, rb_clr, rc_clr, 1.0f, 2, nullptr, nullptr, nullptr, true);
          (void)live_mesh->resolve_segment_chord(to_a3(p_prev), pn_a, 0.0f, rb_clr, rc_clr);
          p_next = to_v3(pn_a);
        }
        curves[sr.seg_start + k].p0 = to_a3(p_prev);
        curves[sr.seg_start + k].p1 = to_a3(p_next);
        p_prev = p_next;
      }
      return;
    }
    if (sr.guide_idx >= 0) {
      const auto& pos = guide_states_[static_cast<size_t>(sr.guide_idx)].pos;
      for (size_t k = 0u; k < sr.seg_count; ++k) {
        curves[sr.seg_start + k].p0 = pos[k];
        curves[sr.seg_start + k].p1 = pos[k + 1u];
      }
      return;
    }

    std::vector<V3> pts(n);
    const size_t p_end = std::min<size_t>(sr.pin_count, n);
    for (size_t j = 0u; j < p_end; ++j) pts[j] = xform_pt(m_head, to_v3(sr.rest_pts[j]));
    for (size_t j = p_end; j < n; ++j) {
      const V3 rigid_p = xform_pt(m_head, to_v3(sr.rest_pts[j]));
      const float u = sr.free_u[j];
      V3 delta{};
      for (uint8_t b = 0u; b < sr.bind_count; ++b) {
        const uint32_t gi = sr.bind_guides[b];
        const auto& gsr = strands_[guide_strand_indices_[gi]];
        const size_t gs0 = std::min<size_t>(gsr.pin_count > 0u ? (gsr.pin_count - 1u) : 0u, gsr.free_u.size() - 1u);
        delta = delta + sample_polyline_at_u(guide_deltas[gi], gsr.free_u, gs0, u) * sr.bind_weights[b];
      }
      const float exit_u = (sr.sclass == StrandClass::PonytailTail) ? 0.18f : 0.12f;
      V3 p = rigid_p + delta * smoothstep01(0.0f, exit_u, u);
      if (sr.sclass == StrandClass::FaceWisp) p = clamp_wisp_deflection(p, rigid_p, sr.max_deflection_m * smoothstep01(0.0f, 0.35f, u));
      pts[j] = p;
    }
    bool prev_near_c = true;
    for (size_t j = p_end; j < n; ++j) {
      float h_clr = 0.0f, b_clr = clearance_m, c_clr = clearance_m;
      HairBodyMeshCollider::compute_role_clearances(
          static_cast<uint8_t>(sr.sclass), sr.free_u[j], clearance_m, sr.max_seg_radius_m,
          has_head_mesh, h_clr, b_clr, c_clr);
      if (sr.sclass == StrandClass::PonytailTail) {
        b_clr = std::max(b_clr, 0.0044f);
        c_clr = std::max(c_clr, 0.0039f);
      }
      std::array<float, 3> pj_a = to_a3(pts[j]);
      enforce_inextensible_hair_slide(
          to_a3(pts[j - 1u]), pj_a, sr.seg_len[j - 1u], live_rig, live_mesh, fk, clearance_m,
          h_clr, b_clr, c_clr, sr.side_sign, sr.rest_near_face,
          to_a3(xform_dir(m_head, to_v3(sr.rest_pts[j]) - to_v3(sr.rest_pts[j - 1u]))), &prev_near_c);
      if (has_mesh && live_mesh->resolve_segment_chord(to_a3(pts[j - 1u]), pj_a, h_clr, b_clr, c_clr, nullptr, nullptr, true)) {
        const V3 d_fix = to_v3(pj_a) - pts[j - 1u];
        const float l_fix = len3(d_fix);
        if (l_fix > 1e-6f) pj_a = to_a3(pts[j - 1u] + d_fix * (sr.seg_len[j - 1u] / l_fix));
      }
      pts[j] = to_v3(pj_a);
    }
    for (size_t k = 0u; k < sr.seg_count; ++k) {
      curves[sr.seg_start + k].p0 = to_a3(pts[k]);
      curves[sr.seg_start + k].p1 = to_a3(pts[k + 1u]);
    }
  }, 64u);

  if (!rebuild_prism_mesh) return;

  // Rebuild live 3-sided strand ribbons for OpenGL ES 3.2 GPU animation preserving base cap + elastic tie.
  const size_t cap_tris = std::min<size_t>(scalp.hair_base_cap_tri_count, scalp.indices.size() / 3u);
  const size_t old_nv = scalp.positions.size() / 3u;
  const bool old_vm = (scalp.vertex_material.size() == old_nv), old_ao = (scalp.vertex_ao.size() == old_nv);
  const bool old_fib = (scalp.vertex_fiber_oct.size() == old_nv * 2u), old_uv = (scalp.vertex_uv.size() == old_nv * 2u);
  const uint8_t kHairA = static_cast<uint8_t>(anatomy::BoneMaterialKind::HairStrand);
  const uint8_t kHairG = static_cast<uint8_t>(anatomy::BoneMaterialKind::HairStrandGray);
  const uint8_t kHairV = static_cast<uint8_t>(anatomy::BoneMaterialKind::HairVellusPeachFuzz);
  std::vector<uint32_t> keep_tris; keep_tris.reserve(cap_tris * 3u + 1024u);
  for (size_t t = 0u; t + 2u < scalp.indices.size(); t += 3u) {
    const uint32_t ia = scalp.indices[t], ib = scalp.indices[t + 1u], ic = scalp.indices[t + 2u];
    if (ia >= old_nv || ib >= old_nv || ic >= old_nv) continue;
    const uint8_t vm = old_vm ? scalp.vertex_material[ia] : static_cast<uint8_t>(scalp.material);
    if ((t / 3u) < cap_tris || (vm != kHairA && vm != kHairG && vm != kHairV)) { keep_tris.push_back(ia); keep_tris.push_back(ib); keep_tris.push_back(ic); }
  }
  std::vector<uint32_t> remap(old_nv, UINT32_MAX);
  anatomy::ProceduralBoneMesh rebuilt{};
  rebuilt.fma_id = scalp.fma_id; rebuilt.name = scalp.name; rebuilt.material = scalp.material;
  rebuilt.hounsfield_units = scalp.hounsfield_units; rebuilt.represented_bone_count = scalp.represented_bone_count;
  rebuilt.hair_base_cap_tri_count = static_cast<uint32_t>(keep_tris.size() / 3u);
  for (uint32_t oi : keep_tris) {
    if (remap[oi] == UINT32_MAX) {
      remap[oi] = static_cast<uint32_t>(rebuilt.positions.size() / 3u);
      for (size_t c = 0u; c < 3u; ++c) { rebuilt.positions.push_back(scalp.positions[oi * 3u + c]); rebuilt.normals.push_back(scalp.normals[oi * 3u + c]); }
      rebuilt.vertex_ao.push_back(old_ao ? scalp.vertex_ao[oi] : 220u);
      rebuilt.vertex_material.push_back(old_vm ? scalp.vertex_material[oi] : static_cast<uint8_t>(scalp.material));
      rebuilt.vertex_fiber_oct.push_back(old_fib ? scalp.vertex_fiber_oct[oi * 2u] : int8_t{0});
      rebuilt.vertex_fiber_oct.push_back(old_fib ? scalp.vertex_fiber_oct[oi * 2u + 1u] : int8_t{127});
      rebuilt.vertex_uv.push_back(old_uv ? scalp.vertex_uv[oi * 2u] : 0.0f);
      rebuilt.vertex_uv.push_back(old_uv ? scalp.vertex_uv[oi * 2u + 1u] : 0.0f);
    }
    rebuilt.indices.push_back(remap[oi]);
  }
  const size_t base_v = rebuilt.positions.size() / 3u, base_i = rebuilt.indices.size(), ns = strands_.size();
  std::vector<size_t> s_voff(ns, 0u), s_ioff(ns, 0u);
  size_t add_v = 0u, add_i = 0u;
  for (size_t si = 0u; si < ns; ++si) {
    const size_t segs = strands_[si].seg_count;
    if (segs == 0u || strands_[si].seg_start + segs > curves.size()) continue;
    s_voff[si] = base_v + add_v; s_ioff[si] = base_i + add_i; add_v += (segs + 1u) * 3u; add_i += segs * 18u;
  }
  rebuilt.positions.resize((base_v + add_v) * 3u); rebuilt.normals.resize((base_v + add_v) * 3u);
  rebuilt.vertex_ao.resize(base_v + add_v); rebuilt.vertex_material.resize(base_v + add_v);
  rebuilt.vertex_fiber_oct.resize((base_v + add_v) * 2u); rebuilt.vertex_uv.resize((base_v + add_v) * 2u, 0.0f);
  rebuilt.indices.resize(base_i + add_i);
  constexpr float kCos[3] = {1.0f, -0.5f, -0.5f}, kSin[3] = {0.0f, 0.8660254f, -0.8660254f};
  bs::parallel_for(0u, ns, [&](size_t si) {
    const auto& sr = strands_[si]; const size_t segs = sr.seg_count;
    if (segs == 0u || sr.seg_start + segs > curves.size()) return;
    const size_t n = segs + 1u, v0 = s_voff[si], i0 = s_ioff[si];
    const uint8_t mat_id = curves[sr.seg_start].mat_id;
    V3 prev_e1{1.0f, 0.0f, 0.0f};
    for (size_t k = 0u; k < n; ++k) {
      const auto& seg_c = curves[sr.seg_start + (k < segs ? k : (segs - 1u))];
      const V3 p = (k < segs) ? to_v3(seg_c.p0) : to_v3(seg_c.p1);
      const float r_raw = (k < segs) ? seg_c.r0 : seg_c.r1, uv_v = static_cast<float>(k) / static_cast<float>(segs);
      const float rad = std::clamp(r_raw * 6.4f, 0.00010f, 0.00056f) * (1.0f - 0.52f * smoothstep01(0.70f, 1.0f, uv_v));
      const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(std::lround(((k < segs) ? seg_c.ao0 : seg_c.ao1) * 255.0f), 0L, 255L));
      const V3 t_raw = (k == 0u) ? (to_v3(curves[sr.seg_start].p1) - to_v3(curves[sr.seg_start].p0))
                                 : ((k == segs) ? (to_v3(seg_c.p1) - to_v3(seg_c.p0)) : (to_v3(seg_c.p1) - to_v3(curves[sr.seg_start + k - 1u].p0)));
      const V3 tang = safe_norm3(t_raw, V3{0.0f, -1.0f, 0.0f});
      V3 e1 = prev_e1 - tang * dot3(prev_e1, tang);
      if (len3(e1) < 1e-4f) { const V3 ref = (std::fabs(tang.x) < 0.8f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f}; e1 = ref - tang * dot3(ref, tang); }
      e1 = safe_norm3(e1, V3{1.0f, 0.0f, 0.0f}); prev_e1 = e1;
      const V3 e2 = cross3(tang, e1);
      const auto fo = anatomy::encode_oct_fiber_i8(tang.x, tang.y, tang.z);
      for (size_t c = 0u; c < 3u; ++c) {
        const size_t vi = v0 + k * 3u + c;
        const V3 nrm = e1 * kCos[c] + e2 * kSin[c], vp = p + nrm * rad;
        rebuilt.positions[vi * 3u] = vp.x; rebuilt.positions[vi * 3u + 1u] = vp.y; rebuilt.positions[vi * 3u + 2u] = vp.z;
        rebuilt.normals[vi * 3u] = nrm.x;  rebuilt.normals[vi * 3u + 1u] = nrm.y;  rebuilt.normals[vi * 3u + 2u] = nrm.z;
        rebuilt.vertex_ao[vi] = ao_u8; rebuilt.vertex_material[vi] = mat_id;
        rebuilt.vertex_fiber_oct[vi * 2u] = fo[0]; rebuilt.vertex_fiber_oct[vi * 2u + 1u] = fo[1];
        rebuilt.vertex_uv[vi * 2u] = static_cast<float>(c) * 0.3333f; rebuilt.vertex_uv[vi * 2u + 1u] = uv_v;
      }
    }
    for (size_t k = 0u; k < segs; ++k) {
      const uint32_t r0 = static_cast<uint32_t>(v0 + k * 3u), r1 = static_cast<uint32_t>(v0 + (k + 1u) * 3u);
      size_t ok = i0 + k * 18u;
      for (uint32_t c = 0u; c < 3u; ++c) {
        const uint32_t cn = (c + 1u) % 3u;
        rebuilt.indices[ok++] = r0 + c; rebuilt.indices[ok++] = r0 + cn; rebuilt.indices[ok++] = r1 + cn;
        rebuilt.indices[ok++] = r0 + c; rebuilt.indices[ok++] = r1 + cn; rebuilt.indices[ok++] = r1 + c;
      }
    }
  }, 64u);
  rebuilt.hair_curves = std::move(scalp.hair_curves);
  scalp = std::move(rebuilt);
}

HairDynamicFrameStats HairDynamicAnimator::step_and_pose_custom(
    anatomy::ProceduralSkeleton& out_skel, const HairAnimPoseSample& pose_prev, const HairAnimPoseSample& pose_curr,
    float frame_dt_s, float sim_time_s, const HairPhysicsParams& user_params,
    int substeps_per_frame, bool rebuild_prism_mesh) {
  const auto t0 = std::chrono::steady_clock::now();
  HairDynamicFrameStats stats{};
  stats.guide_strands = guide_states_.size();
  stats.child_strands = num_child_strands_;
  stats.rigid_strands = num_rigid_strands_;
  if (!initialized_) return stats;

  const int n_sub = std::clamp(substeps_per_frame, 1, 16);
  const float fdt = std::clamp(frame_dt_s, 0.004f, 0.10f);
  const float sub_dt = std::clamp(fdt / static_cast<float>(n_sub), 0.002f, 0.015f);

  std::array<std::array<float, 16>, anatomy::kRigJointCount> joint_mats{};
  Spine24Solution spine_sol{};
  HairCollisionRig live_rig{};
  const bool has_mesh = mesh_collider_.has_any_triangles();
  const HairBodyMeshCollider* mesh_ptr = has_mesh ? &mesh_collider_ : nullptr;
  auto pose_eq = [](const HairAnimPoseSample& a, const HairAnimPoseSample& b) noexcept {
    for (size_t j = 0u; j < anatomy::kRigJointCount; ++j)
      for (int k = 0; k < 3; ++k)
        if (std::fabs(a.joint_euler_deg[j][k] - b.joint_euler_deg[j][k]) > 1e-4f) return false;
    for (int k = 0; k < 3; ++k)
      if (std::fabs(a.root_rot_deg[k] - b.root_rot_deg[k]) > 1e-4f) return false;
    return true;
  };
  bool posed_at_curr = false;

  if (!guide_states_.empty()) {
    HairPhysicsParams p_sub = user_params;
    p_sub.enable_physics = true;
    p_sub.gravity_mps2 = {0.0f, -9.81f, 0.0f};
    p_sub.substeps = 1;
    p_sub.dt_s = sub_dt;

    if (!settled_first_frame_) {
      out_skel = rest_skel_;
      apply_posed_kinematics_to_skeleton(
          out_skel, rig_, pose_prev.joint_euler_deg, pose_prev.root_rot_deg, /*snap_to_floor=*/false, &genome_);
      if (has_mesh) {
        mesh_collider_.extract_snapshot(out_skel, prev_mesh_snap_);
        mesh_collider_.rebuild_from_snapshot(prev_mesh_snap_);
        has_prev_mesh_snap_ = true;
        last_pose_curr_ = pose_prev;
      }
      compute_full_rig_and_spine_matrices(
          rig_, pose_prev.joint_euler_deg, pose_prev.root_rot_deg, {0.0f, 0.0f, 0.0f}, joint_mats, spine_sol, &genome_);
      update_world_rig_for_mats(joint_mats, live_rig);
      const auto& mh0 = joint_mats[static_cast<size_t>(anatomy::RigJointId::Cranium)];
      bs::parallel_for(0u, guide_states_.size(), [&](size_t g) {
        const auto& sr = strands_[guide_strand_indices_[g]];
        auto& st = guide_states_[g];
        for (size_t j = 0u; j < sr.rest_pts.size(); ++j) {
          const auto wp = to_a3(xform_pt(mh0, to_v3(sr.rest_pts[j])));
          st.rest_pos[j] = wp; st.pos[j] = wp; st.vel[j] = {0.0f, 0.0f, 0.0f};
        }
      }, 32u);
      for (int s_init = 0; s_init < 8; ++s_init) {
        size_t pi = 0u; float si = 0.0f;
        solve_guides_substep(mh0, live_rig, mesh_ptr, p_sub, 0.006f, 0.0f, /*calm_settle=*/true, pi, si);
      }
      for (auto& st : guide_states_) std::fill(st.vel.begin(), st.vel.end(), std::array<float, 3>{0.0f, 0.0f, 0.0f});
      settled_first_frame_ = true;
      posed_at_curr = pose_eq(pose_prev, pose_curr);
      if (posed_at_curr && has_mesh) curr_mesh_snap_ = prev_mesh_snap_;
    }

    if (!posed_at_curr) {
      out_skel = rest_skel_;
      apply_posed_kinematics_to_skeleton(
          out_skel, rig_, pose_curr.joint_euler_deg, pose_curr.root_rot_deg, /*snap_to_floor=*/false, &genome_);
      if (has_mesh) mesh_collider_.extract_snapshot(out_skel, curr_mesh_snap_);
      posed_at_curr = true;
    }

    const bool can_lerp_snap = has_mesh && has_prev_mesh_snap_ && pose_eq(pose_prev, last_pose_curr_) && (n_sub >= 2);
    const float snap_delta_m =
        can_lerp_snap ? mesh_collider_.max_snapshot_delta_m(prev_mesh_snap_, curr_mesh_snap_) : 0.0f;
    const bool use_sub_snap = can_lerp_snap && (snap_delta_m > 0.0015f);
    const bool synced_without_lerp = !has_mesh || pose_eq(pose_prev, pose_curr) || (can_lerp_snap && !use_sub_snap);
    if (has_mesh && !use_sub_snap) {
      mesh_collider_.rebuild_from_snapshot(curr_mesh_snap_);
    }

    for (int sub = 0; sub < n_sub; ++sub) {
      const float alpha = static_cast<float>(sub + 1) / static_cast<float>(n_sub);
      const bool last_sub = (sub + 1 == n_sub);
      if (use_sub_snap) {
        if (last_sub) {
          mesh_collider_.rebuild_from_snapshot(curr_mesh_snap_);
        } else {
          mesh_collider_.lerp_snapshots(prev_mesh_snap_, curr_mesh_snap_, alpha, mid_mesh_snap_);
          mesh_collider_.rebuild_from_snapshot(mid_mesh_snap_);
        }
      }
      const HairBodyMeshCollider* sub_mesh = (use_sub_snap || synced_without_lerp || last_sub) ? mesh_ptr : nullptr;
      const HairAnimPoseSample p_int = lerp_pose(pose_prev, pose_curr, alpha);
      compute_full_rig_and_spine_matrices(
          rig_, p_int.joint_euler_deg, p_int.root_rot_deg, {0.0f, 0.0f, 0.0f}, joint_mats, spine_sol, &genome_);
      update_world_rig_for_mats(joint_mats, live_rig);
      const auto& mh = joint_mats[static_cast<size_t>(anatomy::RigJointId::Cranium)];
      p_sub.wind_mps = {user_params.wind_mps[0] + p_int.extra_wind_mps[0],
                        user_params.wind_mps[1] + p_int.extra_wind_mps[1],
                        user_params.wind_mps[2] + p_int.extra_wind_mps[2]};
      size_t sp = 0u; float ss = 0.0f;
      solve_guides_substep(mh, live_rig, sub_mesh, p_sub, sub_dt, sim_time_s + static_cast<float>(sub) * sub_dt, false, sp, ss);
      stats.collision_pushes += sp;
      stats.max_length_strain_pct = std::max(stats.max_length_strain_pct, ss);
    }
  } else {
    out_skel = rest_skel_;
    apply_posed_kinematics_to_skeleton(
        out_skel, rig_, pose_curr.joint_euler_deg, pose_curr.root_rot_deg, /*snap_to_floor=*/false, &genome_);
    if (has_mesh) {
      mesh_collider_.extract_snapshot(out_skel, curr_mesh_snap_);
      mesh_collider_.rebuild_from_snapshot(curr_mesh_snap_);
    }
    compute_full_rig_and_spine_matrices(
        rig_, pose_curr.joint_euler_deg, pose_curr.root_rot_deg, {0.0f, 0.0f, 0.0f}, joint_mats, spine_sol, &genome_);
    update_world_rig_for_mats(joint_mats, live_rig);
  }
  if (has_mesh) {
    prev_mesh_snap_ = curr_mesh_snap_;
    last_pose_curr_ = pose_curr;
    has_prev_mesh_snap_ = true;
  }

  write_live_curves_to_skeleton(
      out_skel, joint_mats[static_cast<size_t>(anatomy::RigJointId::Cranium)], live_rig, mesh_ptr,
      user_params.strand_clearance_m, rebuild_prism_mesh,
      stats.mean_tip_lag_mm, stats.max_tip_lag_mm, stats.max_scalp_bound_drift_mm, stats.mean_clump_spread_mm);

  stats.sim_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return stats;
}

HairDynamicFrameStats HairDynamicAnimator::step_and_pose_frame(
    anatomy::ProceduralSkeleton& out_skel, float t_prev_s, float t_curr_s, float duration_s,
    HairAnimClip clip, const HairPhysicsParams& user_params, int substeps_per_frame, bool rebuild_prism_mesh) {
  return step_and_pose_custom(
      out_skel, evaluate_hair_anim_pose(clip, t_prev_s, duration_s),
      evaluate_hair_anim_pose(clip, t_curr_s, duration_s), std::max(1e-3f, t_curr_s - t_prev_s),
      t_prev_s, user_params, substeps_per_frame, rebuild_prism_mesh);
}

}  // namespace bs::physics
