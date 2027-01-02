// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/geriatric_90y_poses.h"
#include "physics/spine_and_contact_solver.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace bs::physics {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kRad2Deg = 180.0f / kPi;

// Column-major 3x3 rotation matrix matching `mat4_euler_xyz` in `spine_and_contact_solver.cpp`
// (entry index = col * 3 + row, composition order Rz * Ry * Rx).
using Mat3 = std::array<float, 9>;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

Mat3 mat3_id() noexcept {
  return {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
}

Mat3 mat3_mul(const Mat3& a, const Mat3& b) noexcept {
  Mat3 out{};
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      float sum = 0.0f;
      for (int k = 0; k < 3; ++k) {
        sum += a[static_cast<size_t>(k * 3 + r)] * b[static_cast<size_t>(c * 3 + k)];
      }
      out[static_cast<size_t>(c * 3 + r)] = sum;
    }
  }
  return out;
}

Mat3 mat3_euler_xyz(float rx_deg, float ry_deg, float rz_deg) noexcept {
  const float x = rx_deg * kDeg2Rad;
  const float y = ry_deg * kDeg2Rad;
  const float z = rz_deg * kDeg2Rad;
  const float cx = std::cos(x);
  const float sx = std::sin(x);
  const float cy = std::cos(y);
  const float sy = std::sin(y);
  const float cz = std::cos(z);
  const float sz = std::sin(z);

  Mat3 mx = mat3_id();
  mx[4] = cx;
  mx[5] = sx;
  mx[7] = -sx;
  mx[8] = cx;

  Mat3 my = mat3_id();
  my[0] = cy;
  my[2] = -sy;
  my[6] = sy;
  my[8] = cy;

  Mat3 mz = mat3_id();
  mz[0] = cz;
  mz[1] = sz;
  mz[3] = -sz;
  mz[4] = cz;

  return mat3_mul(mz, mat3_mul(my, mx));
}

Vec3 mat3_xform(const Mat3& m, const Vec3& v) noexcept {
  return {
      m[0] * v.x + m[3] * v.y + m[6] * v.z,
      m[1] * v.x + m[4] * v.y + m[7] * v.z,
      m[2] * v.x + m[5] * v.y + m[8] * v.z,
  };
}

Vec3 mat3_xform_transpose(const Mat3& m, const Vec3& v) noexcept {
  return {
      m[0] * v.x + m[1] * v.y + m[2] * v.z,
      m[3] * v.x + m[4] * v.y + m[5] * v.z,
      m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

Vec3 norm_vec3(const Vec3& v, const Vec3& fallback) noexcept {
  const float len = std::sqrt(std::max(0.0f, v.x * v.x + v.y * v.y + v.z * v.z));
  if (len <= 1e-8f) return fallback;
  const float inv = 1.0f / len;
  return {v.x * inv, v.y * inv, v.z * inv};
}

float smoothstep01(float edge0, float edge1, float x) noexcept {
  const float t = std::clamp((x - edge0) / std::max(1e-5f, edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

void clear_pose(
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_e,
    std::array<float, 3>& out_root) noexcept {
  for (auto& j : out_e) {
    j = {0.0f, 0.0f, 0.0f};
  }
  out_root = {0.0f, 0.0f, 0.0f};
}

// White & Panjabi (1990) thoracolumbar segmental weights (L5..L1 = 0..4, T12..T1 = 5..16),
// identical to `solve_distributed_spine_24` in `spine_and_contact_solver.cpp`.
constexpr std::array<float, 17> kThoracolumbarFlexW = {
    0.135f, 0.115f, 0.095f, 0.085f, 0.075f,
    0.068f, 0.060f, 0.050f, 0.042f, 0.038f, 0.036f, 0.035f,
    0.034f, 0.033f, 0.033f, 0.033f, 0.033f,
};

constexpr std::array<float, 17> kThoracolumbarTwistW = {
    0.020f, 0.025f, 0.030f, 0.035f, 0.040f,
    0.045f, 0.055f, 0.072f, 0.085f, 0.090f, 0.092f, 0.090f,
    0.085f, 0.075f, 0.065f, 0.055f, 0.041f,
};

constexpr std::array<float, 17> kThoracolumbarBendW = {
    0.055f, 0.075f, 0.085f, 0.085f, 0.080f,
    0.065f, 0.062f, 0.056f, 0.052f, 0.050f, 0.050f, 0.050f,
    0.050f, 0.048f, 0.047f, 0.045f, 0.045f,
};

}  // namespace

bool is_geriatric_90y_pose_name(std::string_view preset_name) noexcept {
  return preset_name == "geriatric_90_standing_front" ||
         preset_name == "geriatric_90_standing" ||
         preset_name == "geriatric_90" ||
         preset_name == "geriatric_standing" ||
         preset_name == "senescent_standing" ||
         preset_name == "geriatric_90_standing_side" ||
         preset_name == "geriatric_standing_side" ||
         preset_name == "geriatric_90_stooped" ||
         preset_name == "geriatric_90_standing_back" ||
         preset_name == "geriatric_standing_back" ||
         preset_name == "geriatric_90_leaning_forward" ||
         preset_name == "geriatric_leaning_forward" ||
         preset_name == "geriatric_90_lean_forward" ||
         preset_name == "geriatric_90_forward_bend" ||
         preset_name == "geriatric_90_arms_raised" ||
         preset_name == "geriatric_arms_raised" ||
         preset_name == "geriatric_90_overhead" ||
         preset_name == "geriatric_90_standing_arms_up" ||
         preset_name == "geriatric_90_seated" ||
         preset_name == "geriatric_90_seated_front" ||
         preset_name == "geriatric_90_seated_side" ||
         preset_name == "geriatric_90_seated_profile_left" ||
         preset_name == "geriatric_seated" ||
         preset_name == "senescent_seated" ||
         preset_name == "geriatric_90_supine" ||
         preset_name == "geriatric_supine" ||
         preset_name == "senescent_supine";
}

bool fill_geriatric_90y_body_pose(
    std::string_view preset_name,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_joint_euler_deg,
    std::array<float, 3>& out_root_rot_deg) noexcept {
  // 1. Standing Front (#04/#05/#12): pronounced thoracic kyphosis + lumbar flattening,
  //    forward-protracted rounded shoulders exposing clavicular hollows, compensatory cervical
  //    lordosis for horizontal gaze, guarded elbow flexion, natural arm abduction clearing flanks,
  //    13.5-14.5 deg genu flexum, flat feet turned out ~10 deg in a stable geriatric stance.
  if (preset_name == "geriatric_90_standing_front" ||
      preset_name == "geriatric_90_standing" ||
      preset_name == "geriatric_90" ||
      preset_name == "geriatric_standing" ||
      preset_name == "senescent_standing") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = { -7.5f,   1.0f,   1.2f};
    out_joint_euler_deg[1]  = { 10.0f,  -0.6f,  -1.0f};  // Lumbar flattening
    out_joint_euler_deg[2]  = { 35.5f,   1.2f,  -1.6f};  // Marked senile thoracic kyphosis (T6 world ~ +25.5 deg)
    out_joint_euler_deg[3]  = {-12.0f,  -0.8f,   0.8f};  // Forward-thrust compensatory cervical lordosis
    out_joint_euler_deg[4]  = {-22.0f,   1.2f,   0.8f};  // Horizontal forward eye gaze (~ +2.5 deg)
    out_joint_euler_deg[6]  = {  5.0f, -15.5f,  -6.5f};  // Forward-protracted, drooped L shoulder (#04/#12)
    out_joint_euler_deg[7]  = {  5.5f,  16.0f,   6.8f};  // Forward-protracted, drooped R shoulder (#04/#12)
    out_joint_euler_deg[8]  = {-33.5f,   5.5f,  15.0f};  // Counter-pitched vertical L arm, clean flank clearance
    out_joint_euler_deg[9]  = {-32.0f,  -6.0f, -16.0f};  // Counter-pitched vertical R arm, clean flank clearance
    out_joint_euler_deg[10] = {-14.0f,   0.0f,   0.0f};  // Mild guarded L elbow flexion
    out_joint_euler_deg[11] = {-16.0f,   0.0f,   0.0f};  // Mild guarded R elbow flexion
    out_joint_euler_deg[12] = { -4.0f,   0.0f,  -4.0f};
    out_joint_euler_deg[13] = { -5.0f,   0.0f,   4.0f};
    out_joint_euler_deg[14] = { -6.5f,   9.5f,   6.2f};  // Mild hip semi-flexion + external rotation + stance width
    out_joint_euler_deg[15] = { -6.0f, -10.5f,  -6.6f};
    out_joint_euler_deg[16] = { 13.5f,   0.0f,   0.0f};  // Genu flexum (13.5 deg)
    out_joint_euler_deg[17] = { 14.5f,   0.0f,   0.0f};  // Genu flexum (14.5 deg)
    out_joint_euler_deg[18] = {  0.5f,   2.0f,   0.0f};  // Flat sole + natural toe-out
    out_joint_euler_deg[19] = { -0.5f,  -2.0f,   0.0f};
    return true;
  }

  // 2. Standing Side (#01): iconic stooped 90y senile hyperkyphotic lateral silhouette (~53 deg effective
  //    thoracolumbar arch, T6 chest pitch ~ +53 deg -> free vertical breast detachment with 3-5 cm air gap!,
  //    marked forward head carriage with occiput level with dorsal hump, dead-vertical hanging arms anterior
  //    to pelvis/thighs, and authentic 21-23 deg constant senile knee flexion).
  if (preset_name == "geriatric_90_standing_side" ||
      preset_name == "geriatric_standing_side" ||
      preset_name == "geriatric_90_stooped") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = {  9.5f,   0.0f,   0.8f};  // Compensatory anterior trunk tilt at pelvis (#01)
    out_joint_euler_deg[1]  = { 14.5f,   0.0f,  -0.8f};  // Flattened/rounded lumbar spine
    out_joint_euler_deg[2]  = { 46.5f,   0.8f,  -1.2f};  // Severe senile thoracic hyperkyphosis (~53 deg eff, T6 ~ +53 deg)
    out_joint_euler_deg[3]  = {-14.5f,   0.0f,   0.5f};  // Strong forward-thrust neck
    out_joint_euler_deg[4]  = {-17.5f,   0.0f,   0.5f};  // Natural forward-downward gaze (~ +26 deg)
    out_joint_euler_deg[6]  = { -9.5f, -18.5f,  -7.0f};  // Heavily rounded forward L shoulder + scapular pitch share
    out_joint_euler_deg[7]  = { -9.5f,  18.5f,   7.0f};  // Heavily rounded forward R shoulder + scapular pitch share
    out_joint_euler_deg[8]  = {-47.0f,   6.5f,   9.5f};  // Dead-vertical hanging L humerus anterior to pelvis/thigh
    out_joint_euler_deg[9]  = {-44.0f,  -6.5f,  -9.5f};  // Dead-vertical hanging R humerus anterior to pelvis/thigh
    out_joint_euler_deg[10] = {-17.0f,   0.0f,   0.0f};  // Relaxed L elbow flexion (#01)
    out_joint_euler_deg[11] = {-21.0f,   0.0f,   0.0f};  // Relaxed R elbow flexion (#01)
    out_joint_euler_deg[12] = { -6.0f,   0.0f,  -4.0f};
    out_joint_euler_deg[13] = { -6.0f,   0.0f,   4.0f};
    out_joint_euler_deg[14] = {-21.0f,   7.0f,   4.0f};  // Authentic 21-23 deg hip semi-flexion (#01)
    out_joint_euler_deg[15] = {-23.0f,  -8.0f,  -4.0f};  // Subtle natural asymmetric stride
    out_joint_euler_deg[16] = { 21.5f,   0.0f,   0.0f};  // Authentic 21.5 deg senile genu flexum (#01)
    out_joint_euler_deg[17] = { 23.0f,   0.0f,   0.0f};  // Authentic 23.0 deg senile genu flexum (#01)
    out_joint_euler_deg[18] = {-10.0f,   2.0f,   0.0f};  // Dorsiflexed flat sole contact on floor
    out_joint_euler_deg[19] = { -9.5f,  -2.0f,   0.0f};
    return true;
  }

  // 3. Standing Back (#16): full posterior kyphotic view with pronounced rounded upper thoracic hump
  //    (~46 deg effective arch), mild authentic geriatric coronal scoliosis, protracted scapulae,
  //    arms hanging subtly forward and gently abducted, 15-17 deg knee flexion, turned-out feet.
  if (preset_name == "geriatric_90_standing_back" ||
      preset_name == "geriatric_standing_back") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = { -3.0f,   0.0f,   1.5f};
    out_joint_euler_deg[1]  = { 12.0f,  -1.0f,  -1.5f};
    out_joint_euler_deg[2]  = { 41.0f,   1.8f,  -2.6f};  // Pronounced thoracic kyphotic arch + subtle scoliosis (#16)
    out_joint_euler_deg[3]  = {-10.5f,  -2.0f,   1.2f};
    out_joint_euler_deg[4]  = {-18.0f,  -3.0f,   1.0f};  // Head pitched down and turned right
    out_joint_euler_deg[6]  = {  5.0f, -15.5f,  -6.0f};  // Protracted L scapula
    out_joint_euler_deg[7]  = {  5.0f,  16.0f,   6.0f};  // Protracted R scapula
    out_joint_euler_deg[8]  = {-38.0f,   4.5f,  10.0f};  // Hanging L arm subtly forward/abducted
    out_joint_euler_deg[9]  = {-40.0f,  -5.5f, -12.0f};  // Hanging R arm slightly wider as in #16
    out_joint_euler_deg[10] = {-15.0f,   0.0f,   0.0f};
    out_joint_euler_deg[11] = {-13.0f,   0.0f,   0.0f};
    out_joint_euler_deg[14] = {-10.5f,  11.0f,   4.8f};
    out_joint_euler_deg[15] = {-11.5f, -12.5f,  -5.2f};
    out_joint_euler_deg[16] = { 15.5f,   0.0f,   0.0f};  // Authentic 15.5-16.5 deg senile knee flex (#16)
    out_joint_euler_deg[17] = { 16.5f,   0.0f,   0.0f};
    out_joint_euler_deg[18] = { -2.0f,   3.5f,   0.0f};
    out_joint_euler_deg[19] = { -2.0f,  -4.0f,   0.0f};
    return true;
  }

  // 4. Leaning Forward (#06): 51 deg forward trunk hinge at hips + hyperkyphotic upper thorax
  //    (T6 chest pitch ~ +75 deg -> chest-local gravity ~96.5% anterior +Z so pendulous breasts
  //    hang dead vertically perpendicular to the horizontal chest wall!), vertical straight arms.
  if (preset_name == "geriatric_90_leaning_forward" ||
      preset_name == "geriatric_leaning_forward" ||
      preset_name == "geriatric_90_lean_forward" ||
      preset_name == "geriatric_90_forward_bend") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = { 35.0f,   0.0f,   0.6f};  // Deep forward pelvic hip hinge (#06)
    out_joint_euler_deg[1]  = { 12.5f,   0.0f,  -0.5f};  // Lumbar flexion
    out_joint_euler_deg[2]  = { 36.0f,   0.8f,  -0.8f};  // Hyperkyphotic upper thorax (T6 world ~ +69.8 deg)
    out_joint_euler_deg[3]  = {-25.0f,   0.0f,   0.5f};  // Cervical extension lifting head off chest
    out_joint_euler_deg[4]  = {-22.5f,   0.0f,   0.5f};  // Forward-down gaze (#06)
    out_joint_euler_deg[6]  = {-15.0f, -12.0f,  -4.2f};  // Scapulohumeral anterior flexion share + protraction (L)
    out_joint_euler_deg[7]  = {-15.0f,  12.0f,   4.2f};  // Scapulohumeral anterior flexion share + protraction (R)
    out_joint_euler_deg[8]  = {-59.5f,   7.5f,   9.2f};  // Dead-vertical gravity-hanging L arm (zero glenohumeral fold!)
    out_joint_euler_deg[9]  = {-57.5f,  -7.5f,  -9.2f};  // Dead-vertical gravity-hanging R arm (zero glenohumeral fold!)
    out_joint_euler_deg[10] = { -7.5f,   0.0f,   0.0f};  // Nearly straight hanging L elbow (#06)
    out_joint_euler_deg[11] = { -9.5f,   0.0f,   0.0f};  // Nearly straight hanging R elbow (#06)
    out_joint_euler_deg[14] = {-44.5f,   8.2f,   5.5f};  // 44.5 deg hip flexion keeping legs grounded (#06)
    out_joint_euler_deg[15] = {-44.5f,  -8.2f,  -5.5f};
    out_joint_euler_deg[16] = { 14.5f,   0.0f,   0.0f};  // Stabilizing knee flexion
    out_joint_euler_deg[17] = { 14.5f,   0.0f,   0.0f};
    out_joint_euler_deg[18] = { -4.0f,   2.0f,   0.0f};  // Flat sole contact
    out_joint_euler_deg[19] = { -4.0f,  -2.0f,   0.0f};
    return true;
  }

  // 5. Arms Raised Overhead (#13/#20): bilateral 149-153 deg coronal/scapular overhead elevation
  //    using physiological 2:1 scapulohumeral rhythm (+27 deg clavicle/scapula upward rotation +
  //    125 deg glenohumeral abduction + external rotation) in a wide cranium-clearing V (68 mm
  //    clearance) with lightly flexed elbows exposing axillae, triceps batwings, and lifted chest.
  if (preset_name == "geriatric_90_arms_raised" ||
      preset_name == "geriatric_arms_raised" ||
      preset_name == "geriatric_90_overhead" ||
      preset_name == "geriatric_90_standing_arms_up") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = { -5.0f,   0.0f,   0.8f};
    out_joint_euler_deg[1]  = {  6.0f,   0.0f,  -0.6f};
    out_joint_euler_deg[2]  = { 25.0f,   0.8f,  -1.0f};  // Residual structural kyphosis (~27 deg effective)
    out_joint_euler_deg[3]  = { -7.0f,   0.0f,   0.5f};
    out_joint_euler_deg[4]  = {-13.0f,   0.0f,   0.5f};  // Level forward gaze (~ +3.8 deg)
    out_joint_euler_deg[6]  = {  4.0f,   4.0f,  27.0f};  // Physiological 2:1 scapular upward rotation (~27 deg, clears 26-deg guard)
    out_joint_euler_deg[7]  = {  4.0f,  -4.0f, -27.0f};
    out_joint_euler_deg[8]  = {  8.0f,  28.0f, 125.0f};  // Wide coronal overhead V (~149 deg thorax / ~152 deg world, clearing cranium)
    out_joint_euler_deg[9]  = {  8.0f, -28.0f, -125.0f};
    out_joint_euler_deg[10] = {-26.0f,  10.0f,   0.0f};  // Lightly flexed overhead L elbow
    out_joint_euler_deg[11] = {-28.0f, -10.0f,   0.0f};  // Lightly flexed overhead R elbow
    out_joint_euler_deg[12] = { -6.0f,   0.0f,   6.0f};
    out_joint_euler_deg[13] = { -6.0f,   0.0f,  -6.0f};
    out_joint_euler_deg[14] = { -6.0f,   9.0f,   5.5f};
    out_joint_euler_deg[15] = { -6.0f,  -9.5f,  -5.5f};
    out_joint_euler_deg[16] = { 11.5f,   0.0f,   0.0f};
    out_joint_euler_deg[17] = { 11.5f,   0.0f,   0.0f};
    out_joint_euler_deg[18] = {  0.0f,   2.0f,   0.0f};
    out_joint_euler_deg[19] = {  0.0f,  -2.0f,   0.0f};
    return true;
  }

  // 6. Seated on Sofa Edge (#00/#11/#15/#19): 92.5-93.5 deg hip flexion (soft-cushion slightly
  //    elevated thighs bringing lap squarely under the pendulous breasts), 99-101 deg knee flexion,
  //    wide seated thigh spread (#00), ~45.5 deg effective kyphotic slumped upper back compressing
  //    the abdomen, forward-protracted shoulders, hands resting beside outer thighs with zero clipping.
  if (preset_name == "geriatric_90_seated" ||
      preset_name == "geriatric_90_seated_front" ||
      preset_name == "geriatric_90_seated_side" ||
      preset_name == "geriatric_90_seated_profile_left" ||
      preset_name == "geriatric_seated" ||
      preset_name == "senescent_seated") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = { -9.5f,   0.0f,   1.0f};  // Posterior pelvic slump on soft sofa cushion (#00/#11)
    out_joint_euler_deg[1]  = { 12.5f,   0.0f,  -0.8f};  // Slouched lumbar rounding compressing abdomen
    out_joint_euler_deg[2]  = { 33.5f,   1.0f,  -1.2f};  // Marked kyphotic seated upper back (~40.3 deg effective)
    out_joint_euler_deg[3]  = {-10.0f,   0.0f,   0.5f};  // Forward-protracted seated neck
    out_joint_euler_deg[4]  = {-18.0f,   0.0f,   0.5f};  // Horizontal seated gaze (~ +3 deg)
    out_joint_euler_deg[6]  = {  4.0f, -12.0f,  -5.0f};  // Protracted, slumped seated L shoulder
    out_joint_euler_deg[7]  = {  4.0f,  12.5f,   5.0f};  // Protracted, slumped seated R shoulder
    out_joint_euler_deg[8]  = { -7.0f,   9.5f,  21.5f};  // Upper arms clearing lateral torso/thighs cleanly
    out_joint_euler_deg[9]  = { -5.0f,  -9.5f, -22.5f};
    out_joint_euler_deg[10] = {-56.0f,   0.0f,   0.0f};  // Forearms reaching down onto sofa cushion beside outer thighs
    out_joint_euler_deg[11] = {-60.0f,   0.0f,   0.0f};
    out_joint_euler_deg[12] = {-12.0f,   0.0f,   6.0f};  // Palms resting beside outer thighs
    out_joint_euler_deg[13] = {-10.0f,   0.0f,  -6.0f};
    out_joint_euler_deg[14] = {-91.0f,  16.5f,   9.5f};  // 91 deg hip flexion + wide natural lap spread (#00)
    out_joint_euler_deg[15] = {-92.0f, -17.0f, -10.0f};
    out_joint_euler_deg[16] = { 97.5f,   0.0f,   0.0f};  // Vertical shins (97.5 deg knee flexion)
    out_joint_euler_deg[17] = { 99.5f,   0.0f,   0.0f};
    out_joint_euler_deg[18] = {  2.5f,   3.0f,   0.0f};  // Flat soles on floor
    out_joint_euler_deg[19] = {  1.5f,  -3.0f,   0.0f};
    return true;
  }

  // 7. Supine Reclining on Sofa (#08): root pitched back -82 deg, mild structural thoracic kyphosis,
  //    +17.5 deg pillow head flexion, 12 deg soft knee flexion, left arm bent loosely over upper
  //    abdomen/lower chest and right arm relaxed beside flank so world gravity redirects soft
  //    tissues posteriorly/laterally (chest-local gravity z ~ -0.942).
  if (preset_name == "geriatric_90_supine" ||
      preset_name == "geriatric_supine" ||
      preset_name == "senescent_supine") {
    clear_pose(out_joint_euler_deg, out_root_rot_deg);
    out_root_rot_deg        = {-82.0f,   0.0f,   0.0f};  // Supine reclining on sofa
    out_joint_euler_deg[1]  = {  4.0f,   0.0f,   0.0f};  // Relaxed lumbar contact against cushion
    out_joint_euler_deg[2]  = { 12.0f,   0.0f,   0.0f};  // Mild fixed geriatric thoracic curvature
    out_joint_euler_deg[3]  = {  8.0f,   4.0f,   0.0f};  // Sofa-armrest pillow head flexion (~ +17.5 deg eff.)
    out_joint_euler_deg[4]  = { 12.0f,   6.0f,   0.0f};
    out_joint_euler_deg[6]  = {  4.0f,  -4.0f,  -2.0f};
    out_joint_euler_deg[7]  = {  4.0f,   4.0f,   2.0f};
    out_joint_euler_deg[8]  = {  8.0f, -36.0f,  20.0f};  // L elbow resting on sofa, forearm over upper abdomen
    out_joint_euler_deg[9]  = { 12.0f, -10.0f, -20.0f};  // R arm resting loosely beside sofa backrest/flank
    out_joint_euler_deg[10] = {-78.0f,   0.0f,   0.0f};  // L hand resting softly over upper abdomen/lower chest
    out_joint_euler_deg[11] = {-38.0f,   0.0f,   0.0f};
    out_joint_euler_deg[12] = {-10.0f,   0.0f,  -6.0f};
    out_joint_euler_deg[13] = { -6.0f,   0.0f,   4.0f};
    out_joint_euler_deg[14] = { -7.0f,   4.0f,   5.5f};  // Soft extended legs with mild abduction
    out_joint_euler_deg[15] = { -6.0f,  -4.0f,  -5.5f};
    out_joint_euler_deg[16] = { 12.0f,   0.0f,   0.0f};  // Mild 12 deg relaxed knee flexion
    out_joint_euler_deg[17] = { 12.0f,   0.0f,   0.0f};
    out_joint_euler_deg[18] = { 18.0f,   2.0f,   0.0f};  // Relaxed supine plantarflexion
    out_joint_euler_deg[19] = { 18.0f,  -2.0f,   0.0f};
    return true;
  }

  return false;
}

GeriatricPoseGravityFrame compute_chest_gravity_from_pose(
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    float age_years,
    float body_height_m) noexcept {
  GeriatricPoseGravityFrame out{};

  const float clamped_age = std::clamp(age_years, 18.0f, 95.0f);
  const float age_rom_scale = 1.0f - 0.14f * std::clamp((clamped_age - 50.0f) / 45.0f, 0.0f, 1.0f);
  const float clamped_height = std::clamp(body_height_m, 1.35f, 2.15f);

  const Mat3 r_root = mat3_euler_xyz(
      root_rot_deg[0] + joint_euler_deg[0][0],
      root_rot_deg[1] + joint_euler_deg[0][1],
      root_rot_deg[2] + joint_euler_deg[0][2]);

  const float tot_flex = joint_euler_deg[1][0] + joint_euler_deg[2][0];
  const float tot_twist = joint_euler_deg[1][1] + joint_euler_deg[2][1];
  const float tot_bend = joint_euler_deg[1][2] + joint_euler_deg[2][2];
  out.thoracolumbar_kyphosis_deg = tot_flex * age_rom_scale;

  // Integrate exact 3x3 thoracolumbar spine chain up to T6 (index 11),
  // mirroring `solve_distributed_spine_24` in `spine_and_contact_solver.cpp`.
  Mat3 r_t6 = r_root;
  for (size_t k = 0u; k <= 11u; ++k) {
    const float rx = tot_flex * kThoracolumbarFlexW[k] * age_rom_scale;
    float ry = tot_twist * kThoracolumbarTwistW[k] * age_rom_scale;
    const float rz = tot_bend * kThoracolumbarBendW[k] * age_rom_scale;
    if (k >= 5u) {
      ry -= rz * 0.08f;
    }
    r_t6 = mat3_mul(r_t6, mat3_euler_xyz(rx, ry, rz));
  }

  const Vec3 g_world{0.0f, -1.0f, 0.0f};
  const Vec3 g_chest = norm_vec3(mat3_xform_transpose(r_t6, g_world), g_world);
  const Vec3 g_pelvis = norm_vec3(mat3_xform_transpose(r_root, g_world), g_world);
  out.chest_local_gravity_dir = {g_chest.x, g_chest.y, g_chest.z};
  out.pelvis_local_gravity_dir = {g_pelvis.x, g_pelvis.y, g_pelvis.z};

  const Vec3 chest_up = mat3_xform(r_t6, {0.0f, 1.0f, 0.0f});
  out.chest_sagittal_tilt_deg = std::atan2(chest_up.z, chest_up.y) * kRad2Deg;

  // Evaluate anatomical arm elevation relative to upper thorax (T2), reproducing the 2:1
  // scapulohumeral rhythm adjustment from `compute_full_rig_and_spine_matrices`.
  std::array<std::array<float, 3>, anatomy::kRigJointCount> e_eff = joint_euler_deg;
  for (int side = 0; side < 2; ++side) {
    const size_t j_sh = (side == 0) ? 6u : 7u;
    const size_t j_ua = (side == 0) ? 8u : 9u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const float flex_elev = std::max(0.0f, -e_eff[j_ua][0]);
    const float abd_elev = std::max(0.0f, sgn * e_eff[j_ua][2]);
    const float elev = std::max(flex_elev, abd_elev);
    if (elev > 85.0f && std::fabs(e_eff[j_sh][2]) < 26.0f && std::fabs(e_eff[j_sh][0]) < 16.0f) {
      const float excess = elev - 60.0f;
      const float share_z = std::clamp(excess * 0.30f, 0.0f, 34.0f);
      const float share_x = (flex_elev > abd_elev) ? std::clamp(excess * 0.28f, 0.0f, 32.0f) : 0.0f;
      e_eff[j_sh][0] -= share_x;
      e_eff[j_sh][2] += sgn * share_z;
      e_eff[j_ua][0] += share_x;
      if (abd_elev >= flex_elev) {
        e_eff[j_ua][2] -= sgn * share_z;
      }
      if (std::fabs(e_eff[j_ua][1]) < 12.0f) {
        e_eff[j_ua][1] += sgn * std::clamp(excess * 0.18f, 0.0f, 18.0f);
      }
    }
    const Mat3 r_arm_local = mat3_mul(
        mat3_euler_xyz(e_eff[j_sh][0], e_eff[j_sh][1], e_eff[j_sh][2]),
        mat3_euler_xyz(e_eff[j_ua][0], e_eff[j_ua][1], e_eff[j_ua][2]));
    const Vec3 arm_dir = mat3_xform(r_arm_local, {0.0f, -1.0f, 0.0f});
    const float elev_deg = std::acos(std::clamp(-arm_dir.y, -1.0f, 1.0f)) * kRad2Deg;
    if (side == 0) {
      out.left_arm_elevation_deg = elev_deg;
    } else {
      out.right_arm_elevation_deg = elev_deg;
    }
  }

  const float mean_arm_elev = 0.5f * (out.left_arm_elevation_deg + out.right_arm_elevation_deg);
  out.arm_overhead_lift_01 = smoothstep01(78.0f, 145.0f, mean_arm_elev);

  const float left_hip_flex = std::max(0.0f, -joint_euler_deg[14][0]);
  const float right_hip_flex = std::max(0.0f, -joint_euler_deg[15][0]);
  out.mean_hip_flex_deg = 0.5f * (left_hip_flex + right_hip_flex);

  const float mean_knee_flex = 0.5f * (std::max(0.0f, joint_euler_deg[16][0]) +
                                       std::max(0.0f, joint_euler_deg[17][0]));
  out.is_supine = (out.chest_sagittal_tilt_deg < -45.0f) || (g_chest.z < -0.65f);
  out.is_seated = (!out.is_supine) && (out.mean_hip_flex_deg >= 62.0f) && (mean_knee_flex >= 62.0f);
  out.is_leaning_forward = (!out.is_supine) && (!out.is_seated) && (out.chest_sagittal_tilt_deg >= 46.0f);

  // Supine posterior/lateral soft-tissue splay driver [0..1] from posterior chest-local gravity (-Z).
  out.supine_lateral_splay_01 = smoothstep01(0.35f, 0.88f, -g_chest.z);

  // Seated anterior thigh-top contact plane in rest-torso coordinates (hip pivot ~0.5115 * H plus
  // anterior thigh radius ~0.0435 * H -> lap plane ~0.555 * H when thighs sit horizontal at ~85 deg).
  if (out.is_seated) {
    const float seat_w = smoothstep01(60.0f, 84.0f, out.mean_hip_flex_deg);
    const float thigh_pitch_adjust = std::clamp((out.mean_hip_flex_deg - 85.0f) * 0.0012f, -0.020f, 0.020f);
    out.seated_thigh_contact_y_frac = seat_w * (0.555f + thigh_pitch_adjust);
    out.seated_thigh_contact_y_m = out.seated_thigh_contact_y_frac * clamped_height;
  }

  return out;
}

GeriatricPoseGravityFrame describe_geriatric_pose_gravity(
    std::string_view pose_name,
    float age_years,
    float body_height_m) noexcept {
  if (pose_name.empty()) {
    return GeriatricPoseGravityFrame{};
  }
  std::array<std::array<float, 3>, anatomy::kRigJointCount> euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  if (fill_geriatric_90y_body_pose(pose_name, euler_deg, root_rot_deg)) {
    return compute_chest_gravity_from_pose(euler_deg, root_rot_deg, age_years, body_height_m);
  }
  if (fill_named_body_pose(std::string(pose_name), euler_deg, root_rot_deg)) {
    return compute_chest_gravity_from_pose(euler_deg, root_rot_deg, age_years, body_height_m);
  }
  return GeriatricPoseGravityFrame{};
}

}  // namespace bs::physics
