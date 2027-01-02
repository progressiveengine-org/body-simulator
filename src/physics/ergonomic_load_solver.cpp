// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/ergonomic_load_solver.h"
#include "anatomy/skeleton_pathology.h"

#include <algorithm>
#include <cmath>

namespace bs::physics {

namespace {

constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
constexpr double kGravityStd = 9.80665;

struct Vec3 {
  double x = 0.0, y = 0.0, z = 0.0;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm(const Vec3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

struct Mat3 {
  double m[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
};

Mat3 mul(const Mat3& a, const Mat3& b) {
  Mat3 o{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      o.m[r * 3 + c] = a.m[r * 3 + 0] * b.m[0 * 3 + c] +
                       a.m[r * 3 + 1] * b.m[1 * 3 + c] +
                       a.m[r * 3 + 2] * b.m[2 * 3 + c];
    }
  }
  return o;
}

Vec3 mul(const Mat3& a, const Vec3& v) {
  return {
      a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
      a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
      a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z,
  };
}

Vec3 mul_t(const Mat3& a, const Vec3& v) {
  return {
      a.m[0] * v.x + a.m[3] * v.y + a.m[6] * v.z,
      a.m[1] * v.x + a.m[4] * v.y + a.m[7] * v.z,
      a.m[2] * v.x + a.m[5] * v.y + a.m[8] * v.z,
  };
}

double smoothstep_d(double e0, double e1, double x) noexcept {
  const double d = e1 - e0;
  const double t = (std::fabs(d) < 1e-9) ? ((x >= e1) ? 1.0 : 0.0) : std::clamp((x - e0) / d, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

Mat3 euler_xyz_deg(const std::array<float, 3>& deg) {
  const double x = static_cast<double>(deg[0]) * kDeg2Rad;
  const double y = static_cast<double>(deg[1]) * kDeg2Rad;
  const double z = static_cast<double>(deg[2]) * kDeg2Rad;
  const double cx = std::cos(x), sx = std::sin(x);
  const double cy = std::cos(y), sy = std::sin(y);
  const double cz = std::cos(z), sz = std::sin(z);
  // R = Rz * Ry * Rx (matching GPU viewer mat4EulerXYZ!)
  Mat3 r{};
  r.m[0] = cy * cz;  r.m[1] = sx * sy * cz - cx * sz;  r.m[2] = cx * sy * cz + sx * sz;
  r.m[3] = cy * sz;  r.m[4] = sx * sy * sz + cx * cz;  r.m[5] = cx * sy * sz - sx * cz;
  r.m[6] = -sy;      r.m[7] = sx * cy;                 r.m[8] = cx * cy;
  return r;
}

/// Estimates adult body mass (kg) from height, sex, body fat fraction, and skeletal muscle index.
double estimate_body_mass_kg(const BodyGenome& g) noexcept {
  const double base_bmi = (g.sex == BiologicalSex::Male) ? 23.2 : 21.6;
  const double fat_delta = (g.metabolic.body_fat_fraction - ((g.sex == BiologicalSex::Male) ? 0.16 : 0.22)) * 28.0;
  const double musc_delta = (g.metabolic.skeletal_muscle_mass_index - ((g.sex == BiologicalSex::Male) ? 9.0 : 7.4)) * 1.4;
  const double bmi = std::clamp(base_bmi + fat_delta + musc_delta, 13.5, 52.0);
  return bmi * g.height_m * g.height_m;
}

/// Age-, sex-, & senile-osteoporosis-calibrated vertebral endplate axial fracture tolerance in kgf
/// (Brinckmann et al. 1989; Mosekilde 1989; Riggs & Melton 1995).
double compute_vertebral_fracture_limit_kgf(const BodyGenome& g) noexcept {
  const bool is_male = (g.sex == BiologicalSex::Male);
  const double base_n = is_male ? 7400.0 : 6100.0;
  const double frame = std::clamp(g.skeletal_frame_scale * (g.height_m / 1.70), 0.78, 1.32);
  // Peak BMD ~23-30y; linear postmenopausal loss + accelerated senescent trabecular thinning after 65y (70-95y).
  const double age_loss = std::clamp((g.age_years - 32.0) / 58.0, 0.0, 1.1);
  const double sex_loss_rate = is_male ? 0.42 : 0.56;
  const double ger_w = smoothstep_d(65.0, 92.0, g.age_years);
  const double senile_trab = 1.0 - (is_male ? 0.18 : 0.26) * ger_w;
  const double ref_smi = is_male ? 9.0 : 7.4;
  const double frail_fac = 1.0 - ger_w * std::clamp((ref_smi - g.metabolic.skeletal_muscle_mass_index) / ref_smi, 0.0, 0.45) * 0.16;
  const double ecm_fac = std::clamp(g.ecm.collagen_I_factor, 0.25, 1.35);
  const double limit_n = base_n * frame * (1.0 - sex_loss_rate * age_loss) * senile_trab * frail_fac * ecm_fac;
  return std::max(125.0, limit_n / kGravityStd);
}

}  // namespace

std::vector<ExternalPayload> make_load_preset(
    LoadAttachmentPreset preset, double total_mass_kg,
    const std::array<float, 3>& dynamic_accel_mps2) {
  std::vector<ExternalPayload> out;
  const double m = std::max(0.0, total_mass_kg);
  if (preset == LoadAttachmentPreset::None || m <= 1e-6) return out;

  switch (preset) {
    case LoadAttachmentPreset::RightHandBag:
      out.push_back({anatomy::RigJointId::HandR, m, {0.0f, -0.09f, 0.02f}, dynamic_accel_mps2});
      break;
    case LoadAttachmentPreset::LeftHandBag:
      out.push_back({anatomy::RigJointId::HandL, m, {0.0f, -0.09f, 0.02f}, dynamic_accel_mps2});
      break;
    case LoadAttachmentPreset::TwoHandFrontBox:
      out.push_back({anatomy::RigJointId::HandL, 0.5 * m, {0.0f, -0.04f, 0.14f}, dynamic_accel_mps2});
      out.push_back({anatomy::RigJointId::HandR, 0.5 * m, {0.0f, -0.04f, 0.14f}, dynamic_accel_mps2});
      break;
    case LoadAttachmentPreset::BackpackThorax:
      out.push_back({anatomy::RigJointId::Thorax, m, {0.0f, 0.08f, -0.17f}, dynamic_accel_mps2});
      break;
    case LoadAttachmentPreset::RightShoulderStrap:
      out.push_back({anatomy::RigJointId::ShoulderR, m, {-0.10f, -0.02f, -0.02f}, dynamic_accel_mps2});
      break;
    case LoadAttachmentPreset::OverheadBarbell:
      out.push_back({anatomy::RigJointId::HandL, 0.5 * m, {0.0f, 0.05f, 0.0f}, dynamic_accel_mps2});
      out.push_back({anatomy::RigJointId::HandR, 0.5 * m, {0.0f, 0.05f, 0.0f}, dynamic_accel_mps2});
      break;
    default:
      break;
  }
  return out;
}

WholeBodyLoadReport evaluate_body_loads(
    const BodyGenome& genome, const anatomy::SkeletonRig& rest_rig,
    const RigPoseDegrees& pose_deg, const std::vector<ExternalPayload>& payloads,
    double gravity_mps2) noexcept {
  WholeBodyLoadReport rep{};
  const auto patho = anatomy::compute_pathology_biomech_impact(genome);
  rep.body_mass_kg = estimate_body_mass_kg(genome);
  const double base_vert_kgf = compute_vertebral_fracture_limit_kgf(genome);
  rep.vertebral_fracture_limit_kgf = std::max(85.0, base_vert_kgf * patho.l5_s1_strength_factor);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const double ger_w = smoothstep_d(65.0, 92.0, genome.age_years);
  const double age_bmd = 1.0 - (is_male ? 0.42 : 0.56) * std::clamp((genome.age_years - 32.0) / 58.0, 0.0, 1.1);
  const double senile_fem = 1.0 - (is_male ? 0.16 : 0.24) * ger_w;
  const double senile_tib = 1.0 - (is_male ? 0.12 : 0.18) * ger_w;
  const double base_fem_kgf = std::max(115.0, ((is_male ? 7200.0 : 5900.0) * (genome.height_m / 1.70) * age_bmd *
                                               senile_fem * std::clamp(genome.ecm.collagen_I_factor, 0.25, 1.35)) / kGravityStd);
  rep.femur_fracture_limit_kgf = std::max(55.0, base_fem_kgf * patho.femur_strength_factor);
  rep.tibia_fracture_limit_kgf = std::max(55.0, base_fem_kgf * (0.92 * (senile_tib / std::max(0.5, senile_fem))) *
                                                patho.tibia_strength_factor);
  rep.mirels_score = patho.mirels_score;

  // de Leva (1996) / Dumas (2007) anatomical segment mass fractions summing strictly to 1.000!
  static constexpr double kSegMassFrac[anatomy::kRigJointCount] = {
      0.132,  // 0 PelvisRoot
      0.118,  // 1 Lumbar / abdomen
      0.186,  // 2 Thorax
      0.018,  // 3 Cervical
      0.054,  // 4 Cranium
      0.010,  // 5 Mandible
      0.015,  // 6 ShoulderL
      0.015,  // 7 ShoulderR
      0.027,  // 8 UpperArmL
      0.027,  // 9 UpperArmR
      0.016,  // 10 ForearmL
      0.016,  // 11 ForearmR
      0.006,  // 12 HandL
      0.006,  // 13 HandR
      0.118,  // 14 ThighL
      0.118,  // 15 ThighR
      0.045,  // 16 LowerLegL
      0.045,  // 17 LowerLegR
      0.014,  // 18 FootL
      0.014,  // 19 FootR
  };

  // Approximate physiological anatomical joint contact area (m^2) and internal muscle lever arm (m)
  static constexpr double kJointAreaM2[anatomy::kRigJointCount] = {
      0.0018, 0.00155, 0.00125, 0.00055, 0.00045, 0.00025,
      0.00060, 0.00060, 0.00085, 0.00085, 0.00065, 0.00065, 0.00045, 0.00045,
      0.00160, 0.00160, 0.00145, 0.00145, 0.00110, 0.00110,
  };
  static constexpr double kMuscleLeverM[anatomy::kRigJointCount] = {
      0.065, 0.058, 0.055, 0.042, 0.038, 0.035,
      0.045, 0.045, 0.036, 0.036, 0.042, 0.042, 0.028, 0.028,
      0.062, 0.062, 0.048, 0.048, 0.052, 0.052,
  };
  static constexpr double kSafeForceLimitN[anatomy::kRigJointCount] = {
      4200.0, 3400.0, 2800.0, 950.0, 650.0, 500.0,
      1400.0, 1400.0, 1600.0, 1600.0, 1200.0, 1200.0, 750.0, 750.0,
      3600.0, 3600.0, 3200.0, 3200.0, 2800.0, 2800.0,
  };

  // 1. Forward Kinematics: world joint pivots & orientations
  std::array<Vec3, anatomy::kRigJointCount> p_world{};
  std::array<Mat3, anatomy::kRigJointCount> r_world{};
  std::array<Vec3, anatomy::kRigJointCount> rest_p{};
  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) {
    rest_p[i] = {rest_rig.joints[i].pivot[0], rest_rig.joints[i].pivot[1], rest_rig.joints[i].pivot[2]};
  }
  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) {
    const int par = rest_rig.joints[i].parent;
    const Mat3 r_loc = euler_xyz_deg(pose_deg[i]);
    if (par < 0) {
      r_world[i] = r_loc;
      p_world[i] = rest_p[i];
    } else {
      const Vec3 off = rest_p[i] - rest_p[static_cast<size_t>(par)];
      r_world[i] = mul(r_world[static_cast<size_t>(par)], r_loc);
      p_world[i] = p_world[static_cast<size_t>(par)] + mul(r_world[static_cast<size_t>(par)], off);
    }
  }

  // Approximate segment centers of mass halfway toward primary child (or local distal offset on end effectors)
  static constexpr int kPrimaryChild[anatomy::kRigJointCount] = {
      1, 2, 3, 4, -1, -1, 8, 9, 10, 11, 12, 13, -1, -1, 16, 17, 18, 19, -1, -1,
  };
  static constexpr std::array<double, 3> kTerminalComOff[anatomy::kRigJointCount] = {
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0.08, 0.01}, {0, -0.04, 0.04},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, -0.07, 0.0}, {0, -0.07, 0.0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, -0.04, 0.06}, {0, -0.04, 0.06},
  };

  std::array<Vec3, anatomy::kRigJointCount> seg_com{};
  std::array<double, anatomy::kRigJointCount> seg_mass{};
  Vec3 total_m_pos{};
  double total_m = 0.0;
  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) {
    seg_mass[i] = rep.body_mass_kg * kSegMassFrac[i];
    const int ch = kPrimaryChild[i];
    if (ch >= 0) {
      seg_com[i] = (p_world[i] + p_world[static_cast<size_t>(ch)]) * 0.5;
    } else {
      const Vec3 lo{kTerminalComOff[i][0], kTerminalComOff[i][1], kTerminalComOff[i][2]};
      seg_com[i] = p_world[i] + mul(r_world[i], lo);
    }
    total_m_pos = total_m_pos + seg_com[i] * seg_mass[i];
    total_m += seg_mass[i];
  }

  // 2. Accumulate gravity + external payload forces/moments on every segment
  const Vec3 g_vec{0.0, -gravity_mps2, 0.0};
  std::array<Vec3, anatomy::kRigJointCount> seg_force{};
  std::array<Vec3, anatomy::kRigJointCount> seg_moment_at_joint{};

  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) {
    const Vec3 f = g_vec * seg_mass[i];
    seg_force[i] = f;
    seg_moment_at_joint[i] = cross(seg_com[i] - p_world[i], f);
  }

  for (const auto& pl : payloads) {
    if (pl.mass_kg <= 0.0) continue;
    const size_t j = static_cast<size_t>(pl.joint);
    if (j >= anatomy::kRigJointCount) continue;
    rep.external_mass_kg += pl.mass_kg;
    const Vec3 off_w = mul(r_world[j], Vec3{pl.local_offset_m[0], pl.local_offset_m[1], pl.local_offset_m[2]});
    const Vec3 p_app = p_world[j] + off_w;
    // Apparent force = m * (g - a_dynamic): handles both 1-G gravity AND 0-G inertial forces!
    const Vec3 f_ext = (g_vec - Vec3{pl.accel_mps2[0], pl.accel_mps2[1], pl.accel_mps2[2]}) * pl.mass_kg;
    seg_force[j] = seg_force[j] + f_ext;
    seg_moment_at_joint[j] = seg_moment_at_joint[j] + cross(p_app - p_world[j], f_ext);
    total_m_pos = total_m_pos + p_app * pl.mass_kg;
    total_m += pl.mass_kg;
  }

  const Vec3 com_w = total_m_pos * (1.0 / std::max(total_m, 1e-6));
  rep.com_world_m = {static_cast<float>(com_w.x), static_cast<float>(com_w.y), static_cast<float>(com_w.z)};

  // 3. Upper-body Recursive Newton-Euler (distal -> proximal into Lumbar L5/S1 & PelvisRoot!)
  //    Indices 1..13 form the entire upper body (Hands -> Forearms -> UpperArms -> Shoulders -> Head -> Thorax -> Lumbar)
  std::array<Vec3, anatomy::kRigJointCount> net_f = seg_force;
  std::array<Vec3, anatomy::kRigJointCount> net_m = seg_moment_at_joint;
  for (int i = 13; i >= 1; --i) {
    const int par = rest_rig.joints[static_cast<size_t>(i)].parent;
    if (par < 0) continue;
    const Vec3 arm = p_world[static_cast<size_t>(i)] - p_world[static_cast<size_t>(par)];
    net_f[static_cast<size_t>(par)] = net_f[static_cast<size_t>(par)] + net_f[static_cast<size_t>(i)];
    net_m[static_cast<size_t>(par)] = net_m[static_cast<size_t>(par)] +
                                      net_m[static_cast<size_t>(i)] +
                                      cross(arm, net_f[static_cast<size_t>(i)]);
  }

  // 4. Posture classification (standing vs squat vs seated) + lower-body ground-up inverse dynamics (Feet -> Knees -> Hips!)
  const double pelvis_pitch_deg = static_cast<double>(pose_deg[0][0]);
  const double lumbar_flex_deg = static_cast<double>(pose_deg[1][0]);
  const double thorax_flex_deg = static_cast<double>(pose_deg[2][0]);
  const double mean_hip_flex_deg =
      0.5 * (std::max(0.0, -static_cast<double>(pose_deg[14][0])) + std::max(0.0, -static_cast<double>(pose_deg[15][0])));
  const double mean_knee_flex_deg =
      0.5 * (std::max(0.0, static_cast<double>(pose_deg[16][0])) + std::max(0.0, static_cast<double>(pose_deg[17][0])));
  const double mean_ankle_dorsi_deg =
      0.5 * (std::max(0.0, -static_cast<double>(pose_deg[18][0])) + std::max(0.0, -static_cast<double>(pose_deg[19][0])));
  // Unsupported seated posture: flexed hips & knees with upright/slumped pelvis and vertical shins (distinct from squats).
  const double seat_support_01 = smoothstep_d(58.0, 82.0, mean_hip_flex_deg) *
                                 smoothstep_d(58.0, 82.0, mean_knee_flex_deg) *
                                 (1.0 - smoothstep_d(4.0, 16.0, pelvis_pitch_deg)) *
                                 (1.0 - smoothstep_d(7.0, 16.0, mean_ankle_dorsi_deg));
  const double foot_load_frac = 1.0 - 0.76 * seat_support_01;

  const Vec3 foot_l = p_world[static_cast<size_t>(anatomy::RigJointId::FootL)];
  const Vec3 foot_r = p_world[static_cast<size_t>(anatomy::RigJointId::FootR)];
  const Vec3 bos_mid = (foot_l + foot_r) * 0.5;
  const double stance_w = std::max(0.10, std::fabs(foot_l.x - foot_r.x));
  // CoM lateral shift distributes ground reaction force smoothly across Left and Right feet!
  const double frac_l = std::clamp(0.5 + (com_w.x - bos_mid.x) / stance_w, 0.05, 0.95);
  const double frac_r = 1.0 - frac_l;
  rep.left_foot_share_pct = frac_l * 100.0;
  rep.right_foot_share_pct = frac_r * 100.0;
  rep.com_balance_err_mm = std::hypot(com_w.x - bos_mid.x, com_w.z - bos_mid.z) * 1000.0;

  // Total vertical/3D downward load supported by ground (plus chair ischial support when seated).
  Vec3 total_down{};
  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) total_down = total_down + seg_force[i];
  const Vec3 grf_total = total_down * -1.0;
  rep.total_ground_force_n = norm(grf_total);

  // Propagate plantar ground reaction upward through Foot -> LowerLeg (Knee) -> Thigh (Hip) on both sides.
  const std::array<std::array<uint32_t, 3>, 2> leg_chains = {{{18u, 16u, 14u}, {19u, 17u, 15u}}};
  const std::array<double, 2> leg_frac = {frac_l, frac_r};
  for (int side = 0; side < 2; ++side) {
    Vec3 f_up = grf_total * (leg_frac[side] * foot_load_frac);
    Vec3 p_prev = p_world[leg_chains[side][0]] + Vec3{0.0, -0.04, 0.03};
    Vec3 m_up{};
    for (int k = 0; k < 3; ++k) {
      const uint32_t j = leg_chains[side][k];
      // Joint reaction balances plantar ground reaction minus distal segment weights below it.
      f_up = f_up + seg_force[j];
      m_up = m_up + cross(p_prev - p_world[j], f_up);
      net_f[j] = f_up;
      net_m[j] = m_up;
      p_prev = p_world[j];
    }
  }

  // 5. Compute muscle-amplified joint compression, shear, patellofemoral/acetabular/disc pressure,
  //    and age-/pathology-calibrated stress ratios [0..2].
  const double grav_norm = std::clamp(gravity_mps2 / kGravityStd, 0.0, 2.0);
  const double kyph_eff_deg = std::max(0.0, thorax_flex_deg + 0.5 * std::max(0.0, lumbar_flex_deg));
  const double trunk_flex_deg = std::max(0.0, pelvis_pitch_deg + lumbar_flex_deg + 0.5 * thorax_flex_deg);
  // Geriatric kyphotic anterior wedge stress concentration reduces effective vertebral axial tolerance (Bruno et al. 2012).
  const double kyph_wedge_fac = 1.0 - 0.18 * ger_w * smoothstep_d(22.0, 52.0, kyph_eff_deg);
  const double eff_vert_lim_kgf = std::max(75.0, rep.vertebral_fracture_limit_kgf * kyph_wedge_fac);
  // Age-calibrated safety factors tighten from 0.62/0.55 (young adult) to 0.46/0.44 at age 90 (lower microdamage toughness).
  const double sf_vert = 0.62 - 0.16 * ger_w;
  const double sf_long = 0.55 - 0.11 * ger_w;
  const bool bilateral_long_bone =
      (ger_w > 0.05) || genome.skeletal_pathology.bilateral ||
      (patho.kind == SkeletalPathologyKind::OsteoporosisSevere) ||
      (patho.kind == SkeletalPathologyKind::MultipleMyelomaLytic);

  for (uint32_t i = 0; i < anatomy::kRigJointCount; ++i) {
    auto& jm = rep.joints[i];
    jm.joint = static_cast<anatomy::RigJointId>(i);
    const Vec3 f = net_f[i];
    const Vec3 t = net_m[i];
    const double f_mag = norm(f);
    const double t_mag = norm(t);

    // Local joint frame decomposition (+Y longitudinal axis, +X mediolateral flexion axis, +Z anterior).
    const Vec3 f_loc = mul_t(r_world[i], f);
    const Vec3 t_loc = mul_t(r_world[i], t);
    double f_ax = std::fabs(f_loc.y);
    double f_sh = std::hypot(f_loc.x, f_loc.z);
    double f_comp = f_ax + t_mag / kMuscleLeverM[i];
    double pressure_mpa = (f_comp / kJointAreaM2[i]) * 1e-6;

    if (i == static_cast<uint32_t>(anatomy::RigJointId::Lumbar)) {
      // L5/S1 anatomical sacral endplate slope (~30 deg upright, flattening with sitting/retroversion) +
      // directional erector spinae / quadratus lumborum / oblique abdominal muscle model (Chaffin / McGill / Potvin).
      const double ss_deg = std::clamp(
          30.0 - 0.42 * std::max(0.0, -pelvis_pitch_deg) - 6.0 * seat_support_01 - 4.0 * ger_w +
              0.20 * std::max(0.0, pelvis_pitch_deg),
          14.0, 42.0);
      const double ss = ss_deg * static_cast<double>(kDeg2Rad);
      const double c_ss = std::cos(ss);
      const double s_ss = std::sin(ss);
      const double f_disc_comp = std::fabs(f_loc.y * c_ss + f_loc.z * s_ss);
      const double f_ap_grav = f_loc.z * c_ss - f_loc.y * s_ss;  // Positive = anterior L5-on-S1 shear

      // Flexion-dependent erector spinae lever arm (6.0 cm upright -> 4.9 cm in deep stoop/kyphosis).
      const double lum_kyph_01 = std::clamp(std::max(0.0, lumbar_flex_deg + 0.35 * thorax_flex_deg) / 45.0, 0.0, 1.0);
      const double r_es = 0.060 - 0.011 * lum_kyph_01;
      const double iap_relief = 0.08 * smoothstep_d(22.0, 125.0, std::fabs(t_loc.x));
      const double f_es = (std::fabs(t_loc.x) * (1.0 - iap_relief)) / r_es;
      const double f_lat = std::fabs(t_loc.z) / 0.065;
      const double f_rot = std::fabs(t_loc.y) / 0.075;
      const double f_coact = 0.10 * (f_es + f_lat + f_rot) + 45.0 * grav_norm;

      // Erector spinae posterior line of action (~11 deg upright -> 3 deg in deep flexion-relaxation) partly
      // relieves anterior shear when active; passive ligament loading at >38 deg bend raises anterior shear.
      const double es_shear_ang = (11.0 - 8.0 * smoothstep_d(20.0, 48.0, trunk_flex_deg)) * static_cast<double>(kDeg2Rad);
      const double f_es_post_shear = (t_loc.x >= 0.0) ? (f_es * std::sin(es_shear_ang)) : (-f_es * std::sin(es_shear_ang));
      const double f_lig_ant_shear = 0.12 * f_es * smoothstep_d(35.0, 75.0, trunk_flex_deg);
      const double f_ap_net = f_ap_grav - f_es_post_shear + f_lig_ant_shear;
      const double f_ml_net = f_loc.x + 0.45 * f_rot;

      f_comp = f_disc_comp + f_es * std::cos(es_shear_ang) + f_lat + f_rot + f_coact;
      f_sh = std::hypot(f_ap_net, f_ml_net);
      pressure_mpa = (f_comp / kJointAreaM2[i]) * 1e-6;
    } else if (i == static_cast<uint32_t>(anatomy::RigJointId::ThighL) ||
               i == static_cast<uint32_t>(anatomy::RigJointId::ThighR)) {
      // Bergmann / Pauwels hip acetabular contact force: gluteus medius abductor + gluteus maximus extensor +
      // deep-flexion capsular co-contraction across standing, asymmetric carry, bends, and deep squats.
      const double hip_f_deg = std::clamp(-static_cast<double>(pose_deg[i][0]), 0.0, 135.0);
      const double r_ext = 0.064 - 0.010 * smoothstep_d(45.0, 110.0, hip_f_deg);
      const double f_ext = std::fabs(t_loc.x) / r_ext;
      const double f_abd = std::fabs(t_loc.z) / 0.056;
      const double f_rot = std::fabs(t_loc.y) / 0.044;
      const double wb = 1.0 - 0.85 * seat_support_01;
      const double f_hip_coact = f_ax * wb * (0.14 + 0.14 * smoothstep_d(35.0, 100.0, hip_f_deg));
      f_comp = f_ax + f_ext + f_abd + f_rot + f_hip_coact;
      pressure_mpa = (f_comp / kJointAreaM2[i]) * 1e-6;
    } else if (i == static_cast<uint32_t>(anatomy::RigJointId::LowerLegL) ||
               i == static_cast<uint32_t>(anatomy::RigJointId::LowerLegR)) {
      // Reilly & Martens / Escamilla / Krevolin knee model: flexion-dependent quadriceps lever arm,
      // patellofemoral joint reaction force (PFJRF = 2 * F_quad * sin(theta/2)), and tibiofemoral co-contraction.
      const double knee_f_deg = std::clamp(static_cast<double>(pose_deg[i][0]), 0.0, 145.0);
      const double knee_f_rad = knee_f_deg * static_cast<double>(kDeg2Rad);
      const double r_quad = 0.048 - 0.012 * smoothstep_d(35.0, 115.0, knee_f_deg);
      const double f_quad = std::fabs(t_loc.x) / r_quad;
      const double f_col = std::hypot(t_loc.y, t_loc.z) / 0.044;
      const double pf_sin = std::sin(std::clamp(0.5 * knee_f_rad, 0.0, 58.0 * static_cast<double>(kDeg2Rad)));
      const double f_pf = 2.0 * f_quad * pf_sin;
      const double f_tf = f_ax + f_quad * (0.85 + 0.15 * std::cos(knee_f_rad)) + f_col + 0.16 * f_quad;
      f_comp = f_tf + 0.55 * f_pf;
      // Peak knee articular pressure across tibiofemoral plateau and patellofemoral trochlea (Besier et al. 2005).
      const double pf_area_m2 = 0.00026 + 0.00026 * smoothstep_d(20.0, 95.0, knee_f_deg);
      const double tf_mpa = (f_tf / kJointAreaM2[i]) * 1e-6;
      const double pf_mpa = (f_pf / pf_area_m2) * 1e-6;
      pressure_mpa = std::max(tf_mpa, pf_mpa);
    }

    jm.reaction_force_n = f_mag;
    jm.compression_n = f_comp;
    jm.shear_n = f_sh;
    jm.torque_nm = t_mag;
    jm.pressure_mpa = pressure_mpa;

    // Age- & pathology-scaled safe limit across spine and weight-bearing diseased / osteoporotic long bones!
    double lim_n = kSafeForceLimitN[i];
    if (i == static_cast<uint32_t>(anatomy::RigJointId::Lumbar)) {
      lim_n = std::min(3400.0, eff_vert_lim_kgf * kGravityStd * sf_vert);
    } else if (i == static_cast<uint32_t>(anatomy::RigJointId::Thorax)) {
      lim_n = std::min(lim_n * patho.l5_s1_strength_factor, eff_vert_lim_kgf * kGravityStd * (sf_vert * 0.90));
    } else if (i == static_cast<uint32_t>(anatomy::RigJointId::ThighR) ||
               (i == static_cast<uint32_t>(anatomy::RigJointId::ThighL) && bilateral_long_bone)) {
      lim_n = std::min(lim_n, rep.femur_fracture_limit_kgf * kGravityStd * sf_long);
    } else if (i == static_cast<uint32_t>(anatomy::RigJointId::LowerLegR) ||
               (i == static_cast<uint32_t>(anatomy::RigJointId::LowerLegL) && bilateral_long_bone)) {
      lim_n = std::min(lim_n, rep.tibia_fracture_limit_kgf * kGravityStd * sf_long);
    }
    jm.stress_ratio_01 = std::clamp(f_comp / std::max(lim_n, 160.0), 0.0, 2.0);
  }

  // Evaluate peak pathologic & geriatric 90y osteoporotic fracture risk across femur/tibia/spine.
  const auto& lum = rep.joints[static_cast<size_t>(anatomy::RigJointId::Lumbar)];
  const double fem_r_kgf = rep.joints[static_cast<size_t>(anatomy::RigJointId::ThighR)].compression_n / kGravityStd;
  const double fem_l_kgf = rep.joints[static_cast<size_t>(anatomy::RigJointId::ThighL)].compression_n / kGravityStd;
  const double tib_r_kgf = rep.joints[static_cast<size_t>(anatomy::RigJointId::LowerLegR)].compression_n / kGravityStd;
  const double tib_l_kgf = rep.joints[static_cast<size_t>(anatomy::RigJointId::LowerLegL)].compression_n / kGravityStd;
  const double vert_c_r = (lum.compression_n / kGravityStd) / eff_vert_lim_kgf;
  const double vert_s_r = (lum.shear_n / kGravityStd) / std::max(24.0, eff_vert_lim_kgf * 0.28);
  const double vert_comb_r = std::hypot(vert_c_r, vert_s_r);
  double peak_patho = 0.0;
  if (patho.affects_right_femur) {
    peak_patho = std::max(peak_patho, (fem_r_kgf / std::max(45.0, rep.femur_fracture_limit_kgf)) * 1.85);
  }
  if (patho.affects_right_tibia) {
    peak_patho = std::max(peak_patho, (tib_r_kgf / std::max(45.0, rep.tibia_fracture_limit_kgf)) * 1.85);
  }
  if (patho.affects_spine) {
    peak_patho = std::max(peak_patho, vert_comb_r);
  }
  // Systemic senescent osteoporotic fracture risk active smoothly for geriatric adults (68..95y, peak at 90y).
  const double senile_risk_w = smoothstep_d(68.0, 86.0, genome.age_years);
  if (senile_risk_w > 0.0) {
    const double hip_peak_r = std::max(fem_l_kgf, fem_r_kgf) / std::max(45.0, rep.femur_fracture_limit_kgf);
    const double tib_peak_r = std::max(tib_l_kgf, tib_r_kgf) / std::max(45.0, rep.tibia_fracture_limit_kgf);
    peak_patho = std::max({peak_patho,
                           senile_risk_w * vert_comb_r * 1.15,
                           senile_risk_w * hip_peak_r * 1.25,
                           senile_risk_w * tib_peak_r * 1.10});
  }
  rep.pathologic_fracture_risk_01 = std::clamp(peak_patho, 0.0, 2.5);
  rep.pathologic_fracture_imminent = (rep.mirels_score >= 9 || rep.pathologic_fracture_risk_01 >= 0.72);

  // Highlight L5/S1 Lumbar summary metrics
  rep.l5_s1_compression_n = lum.compression_n;
  rep.l5_s1_compression_kgf = lum.compression_n / kGravityStd;
  rep.l5_s1_shear_kgf = lum.shear_n / kGravityStd;
  // Nachemson (1966) / Wilke (1999) intradiscal pressure factor (~1.35x standing, rising in unsupported sitting,
  // deep flexion, and senescent nucleus pulposus desiccation).
  const double idp_fac = 1.35 + 0.26 * seat_support_01 + 0.18 * smoothstep_d(25.0, 65.0, trunk_flex_deg) +
                         0.12 * smoothstep_d(45.0, 88.0, genome.age_years);
  rep.l5_s1_disc_pressure_mpa = lum.pressure_mpa * idp_fac;
  rep.niosh_ratio = rep.l5_s1_compression_n / 3400.0;

  // Miner-Palmgren S-N disc fatigue life (years under 1,000 daily lifting/carrying cycles, Brinckmann exponent m=6)
  const double stress_frac = rep.l5_s1_compression_kgf / std::max(eff_vert_lim_kgf, 120.0);
  if (stress_frac > 0.12) {
    const double n_fail = std::pow(0.85 / stress_frac, 6.0) * 5000.0;
    rep.estimated_disc_wear_years = std::clamp(n_fail / (1000.0 * 250.0), 0.05, 80.0);
  } else {
    rep.estimated_disc_wear_years = 80.0;
  }

  // Multi-objective biomechanical injury, muscle-strength & stability cost J(q)
  const double c_comp = std::pow(rep.l5_s1_compression_n / 2000.0, 2.0);
  const double eff_shear_lim_n = std::min(500.0, eff_vert_lim_kgf * kGravityStd * 0.24);
  const double c_shear = std::pow(lum.shear_n / std::max(180.0, eff_shear_lim_n), 2.0);
  const double c_bal = std::pow(rep.com_balance_err_mm / 35.0, 2.0);
  // Sex- & age-calibrated adult maximal isometric shoulder (deltoid) & elbow (biceps) torque limits (N*m)
  const double age_musc = 1.0 - 0.34 * std::clamp((genome.age_years - 35.0) / 55.0, 0.0, 1.0);
  const double max_sh_nm = (is_male ? 78.0 : 54.0) * age_musc;
  const double max_el_nm = (is_male ? 72.0 : 48.0) * age_musc;
  double c_effort = 0.0;
  for (uint32_t i = 1; i < anatomy::kRigJointCount; ++i) {
    c_effort += std::pow(rep.joints[i].stress_ratio_01, 2.0) * 0.22;
  }
  // Strong physiological muscle-torque penalty so heavy loads (e.g., 30-50 kg) pull arms straight down
  // close to the midline/between widened thighs rather than floating impossibly abducted to the side!
  for (uint32_t j_sh : {8u, 9u}) {
    const double r_sh = rep.joints[j_sh].torque_nm / std::max(18.0, max_sh_nm);
    c_effort += 1.65 * r_sh * r_sh + ((r_sh > 1.0) ? (5.0 * (r_sh - 1.0) * (r_sh - 1.0)) : 0.0);
  }
  for (uint32_t j_el : {10u, 11u}) {
    const double r_el = rep.joints[j_el].torque_nm / std::max(15.0, max_el_nm);
    c_effort += 1.45 * r_el * r_el + ((r_el > 1.0) ? (5.0 * (r_el - 1.0) * (r_el - 1.0)) : 0.0);
  }
  rep.objective_cost = 2.4 * c_comp + 1.8 * c_shear + 2.2 * c_bal + c_effort;
  return rep;
}

PostureOptimizationResult optimize_ergonomic_posture(
    const BodyGenome& genome, const anatomy::SkeletonRig& rest_rig,
    const RigPoseDegrees& initial_pose_deg, const std::vector<ExternalPayload>& payloads,
    double gravity_mps2, uint32_t max_iterations) noexcept {
  PostureOptimizationResult res{};
  res.before = evaluate_body_loads(genome, rest_rig, initial_pose_deg, payloads, gravity_mps2);
  res.optimized_pose_deg = initial_pose_deg;
  res.after = res.before;

  // Active ergonomic DoFs: Lumbar/Thorax (flex/lat-bend/twist), Shoulders (flex/rotY/adduct-to-midline &
  // contralateral counterbalance abduction), Elbows (straight-arm hang under heavy loads or tight tuck),
  // Hips (wide straddle stance up to 28 deg so heavy 50 kg loads hang cleanly between/in front of legs!).
  struct Dof {
    uint32_t j;
    uint32_t ax;
    float lo;
    float hi;
    int sym_j;       // -1 if independent, >=0 for symmetric bilateral DOF
    float sym_sign;
  };
  static constexpr Dof kDofs[] = {
      {1u, 0u, -14.0f,  32.0f, -1,  1.0f},  // Lumbar flexion/extension
      {1u, 2u, -18.0f,  18.0f, -1,  1.0f},  // Lumbar lateral counterbalance tilt (White & Panjabi ROM ~18 deg)
      {1u, 1u, -14.0f,  14.0f, -1,  1.0f},  // Lumbar axial twist
      {2u, 0u, -12.0f,  22.0f, -1,  1.0f},  // Thorax flexion/extension
      {2u, 2u, -18.0f,  18.0f, -1,  1.0f},  // Thorax lateral counterbalance
      {8u, 0u, -55.0f,  25.0f, -1,  1.0f},  // Left shoulder flex/tuck/hang
      {8u, 1u, -35.0f,  35.0f, -1,  1.0f},  // Left shoulder internal/external rotation (brings hand medially!)
      {8u, 2u, -22.0f,  48.0f, -1,  1.0f},  // Left shoulder adduction toward midline (-22) to counterbalance (+48)
      {9u, 0u, -55.0f,  25.0f, -1,  1.0f},  // Right shoulder flex/tuck/hang
      {9u, 1u, -35.0f,  35.0f, -1,  1.0f},  // Right shoulder internal/external rotation
      {9u, 2u, -48.0f,  22.0f, -1,  1.0f},  // Right shoulder counterbalance (-48) to midline adduction (+22)
      {10u, 0u, -98.0f,  0.0f, -1,  1.0f},  // Left elbow flexion/straightening
      {11u, 0u, -98.0f,  0.0f, -1,  1.0f},  // Right elbow flexion/straightening
      {14u, 2u,  -2.0f, 28.0f, 15, -1.0f},  // Bilateral wide straddle stance (opens space between legs for heavy load!)
      {14u, 0u, -28.0f,  0.0f, 15,  1.0f},  // Bilateral hip athletic knee-bend depth
      {16u, 0u,   0.0f, 38.0f, 17,  1.0f},  // Bilateral knee flex for heavy load lowering
  };

  // Respect pathology- & age-constrained ROM (e.g., rigid Ankylosing Spondylitis or geriatric 90y stiffness)!
  const auto patho = anatomy::compute_pathology_biomech_impact(genome);
  const float age_rom = static_cast<float>(1.0 - 0.22 * smoothstep_d(55.0, 92.0, genome.age_years));
  const float sp_rom = static_cast<float>(patho.spinal_rom_factor) * age_rom;
  const float hip_rom = static_cast<float>(patho.hip_knee_rom_factor) * age_rom;

  auto run_search = [&](RigPoseDegrees seed, WholeBodyLoadReport& out_rep, uint32_t& out_iters) -> RigPoseDegrees {
    out_rep = evaluate_body_loads(genome, rest_rig, seed, payloads, gravity_mps2);
    double best_cost = out_rep.objective_cost;
    float step = 8.0f;
    for (uint32_t it = 0; it < max_iterations && step >= 0.35f; ++it) {
      bool improved = false;
      for (const auto& d : kDofs) {
        const float rom_scale =
            (d.j == 1u || d.j == 2u) ? sp_rom : ((d.j == 14u || d.j == 15u || d.j == 16u || d.j == 17u) ? hip_rom : 1.0f);
        const float lo_eff = d.lo * rom_scale;
        const float hi_eff = d.hi * rom_scale;
        const float orig = seed[d.j][d.ax];
        const float orig_sym = (d.sym_j >= 0) ? seed[static_cast<size_t>(d.sym_j)][d.ax] : 0.0f;
        for (float sgn : {-1.0f, 1.0f}) {
          const float cand_val = std::clamp(orig + sgn * step, lo_eff, hi_eff);
          if (std::fabs(cand_val - orig) < 1e-4f) continue;
          seed[d.j][d.ax] = cand_val;
          if (d.sym_j >= 0) seed[static_cast<size_t>(d.sym_j)][d.ax] = cand_val * d.sym_sign;

          const auto ev = evaluate_body_loads(genome, rest_rig, seed, payloads, gravity_mps2);
          if (ev.objective_cost + 1e-6 < best_cost) {
            best_cost = ev.objective_cost;
            out_rep = ev;
            improved = true;
            break;
          } else {
            seed[d.j][d.ax] = orig;
            if (d.sym_j >= 0) seed[static_cast<size_t>(d.sym_j)][d.ax] = orig_sym;
          }
        }
      }
      out_iters = it + 1u;
      if (!improved) step *= 0.5f;
    }
    return seed;
  };

  uint32_t iters_a = 0u;
  WholeBodyLoadReport rep_a{};
  RigPoseDegrees pose_a = run_search(initial_pose_deg, rep_a, iters_a);
  res.optimized_pose_deg = pose_a;
  res.after = rep_a;
  res.iterations = iters_a;

  // Multi-start warm seed for heavy hand loads (>= 18 kg): tests wide-straddle midline-drop straight-arm carry
  // (e.g., 50 kg bag hangs straight down between/in front of widened legs directly over CoM, avoiding local minima!)
  double r_hand_m = 0.0, l_hand_m = 0.0;
  for (const auto& pl : payloads) {
    if (pl.joint == anatomy::RigJointId::HandR) r_hand_m += pl.mass_kg;
    if (pl.joint == anatomy::RigJointId::HandL) l_hand_m += pl.mass_kg;
  }
  if (r_hand_m + l_hand_m >= 18.0) {
    RigPoseDegrees heavy_seed{};
    heavy_seed[14] = {-10.0f * hip_rom, 12.0f * hip_rom, 22.0f * hip_rom};
    heavy_seed[15] = {-10.0f * hip_rom, -12.0f * hip_rom, -22.0f * hip_rom};
    heavy_seed[16] = {18.0f * hip_rom, 0.0f, 0.0f};
    heavy_seed[17] = {18.0f * hip_rom, 0.0f, 0.0f};
    if (r_hand_m >= 15.0 && l_hand_m < 5.0) {
      // Heavy right-hand load: straighten right arm & pull medially in front of/between widened legs, counterbalance left!
      heavy_seed[1] = {4.0f * sp_rom, 0.0f, 10.0f * sp_rom};
      heavy_seed[2] = {3.0f * sp_rom, 0.0f, 8.0f * sp_rom};
      heavy_seed[9] = {-12.0f, 18.0f, 16.0f};   // Right arm hangs straight down & adducted toward midline!
      heavy_seed[11] = {-4.0f, 0.0f, 0.0f};     // Straight elbow spares biceps!
      heavy_seed[8] = {4.0f, -10.0f, 34.0f};    // Free left arm swings outward as counterbalance!
    } else if (l_hand_m >= 15.0 && r_hand_m < 5.0) {
      heavy_seed[1] = {4.0f * sp_rom, 0.0f, -10.0f * sp_rom};
      heavy_seed[2] = {3.0f * sp_rom, 0.0f, -8.0f * sp_rom};
      heavy_seed[8] = {-12.0f, -18.0f, -16.0f};
      heavy_seed[10] = {-4.0f, 0.0f, 0.0f};
      heavy_seed[9] = {4.0f, 10.0f, -34.0f};
    } else {
      // Heavy two-handed load (e.g., 50 kg box/kettlebell): straight-arm straddle hang directly between/in front of legs!
      heavy_seed[1] = {6.0f * sp_rom, 0.0f, 0.0f};
      heavy_seed[8] = {-14.0f, -16.0f, -12.0f};
      heavy_seed[9] = {-14.0f, 16.0f, 12.0f};
      heavy_seed[10] = {-8.0f, 0.0f, 0.0f};
      heavy_seed[11] = {-8.0f, 0.0f, 0.0f};
    }
    uint32_t iters_b = 0u;
    WholeBodyLoadReport rep_b{};
    RigPoseDegrees pose_b = run_search(heavy_seed, rep_b, iters_b);
    if (rep_b.objective_cost + 1e-6 < res.after.objective_cost) {
      res.optimized_pose_deg = pose_b;
      res.after = rep_b;
      res.iterations += iters_b;
    }
  }

  return res;
}

}  // namespace bs::physics
