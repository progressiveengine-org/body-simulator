// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Physical XPBD Linen Duvet Blanket-Covering Simulation & Supine Bedroom Pose (`bs::physics`, C++23).
 * Real anisotropic XPBD quilted Scandinavian goose-down duvet (~1.60x2.05 m, 18..28 mm 5x6 box-baffle
 * loft, rounded perimeter piping, 12.5 cm turned-over crisp white linen top cuff, localized 70-90 mm
 * Gaussian hand-pinch gather creases, watertight manifold shells) coupled via relaxed tucked-elbow
 * 2-bone+DLS arm IK & 5-digit cuff grasp to Hannah's supine bedroom pose.
 * Strictly English ASCII only. Compiles identically in BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "anatomy/clothing/cloth_tailoring_finish.h"
#include "anatomy/clothing/cloth_xpbd_solver.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/soft_tissue_biomechanics.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "core/body_params.h"
#include "physics/gymnastic_grip_ik.h"
#include "physics/spine_and_contact_solver.h"
#include "scene/apartment_world.h"

namespace bs::physics {

struct BedroomBedSpec {
  float mattress_min_x = 0.24f, mattress_max_x = 2.24f, mattress_min_z = 5.20f, mattress_max_z = 6.80f;
  float mattress_bot_y = 0.30f, mattress_top_y = bs::scene::kBedMattressHeightM;
  float frame_bot_y = 0.15f, floor_y = 0.014f, headboard_front_x = 0.282f;
  float body_center_z = 6.00f, pelvis_world_x = 1.24f;
};

struct BlanketCoverConfig {
  int nx = 61, nz = 51;                      // 60x50 cells = exact 10x10 cells per 6x5 quilted baffle
  int baffle_count_x = 6, baffle_count_z = 5;// 5x6 Scandinavian Kassettendecke box-stitch grid
  float length_m = 2.05f, width_m = 1.60f;   // Standard German Bettdecke 1:1 metric scale
  float areal_density_kg_m2 = 0.46f;         // Woven linen cover + plush goose-down fill
  float quilt_base_thick_m = 0.0175f, quilt_puff_amp_m = 0.0100f;  // 17.5..27.5 mm plush goose-down loft
  float cuff_fold_len_m = 0.105f, cuff_fold_thick_m = 0.0062f;     // 10.5 cm flat + 1.5 cm front roll -> ~12.4 cm draped white cuff
  float pinch_radius_m = 0.082f, pinch_amp_m = 0.0054f;            // 82 mm Gaussian hand-pinch gather folds
  float skin_clearance_m = 0.0040f, mattress_clearance_m = 0.0035f;
  int substeps_per_frame = 12, solver_iters = 7;
  float alpha_warp = 1.6e-5f, alpha_weft = 2.0e-5f, alpha_shear = 3.2e-2f, alpha_bend = 1.1e-1f;
  float damping = 0.014f, friction_mu = 0.34f, max_strain = 0.025f;
  float cuff_u_tag = 0.90f, body_u_tag = 0.46f, seam_u_tag = 0.24f;  // Crisp white cuff + warm oatmeal body + flax seams
};

struct SupineBedPoseResult {
  anatomy::ProceduralSkeleton posed_world_skel{};
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{-89.2f, 0.0f, 0.0f};
  std::array<float, 3> grip_left_world_m{1.34f, 0.68f, 5.80f}, grip_right_world_m{1.34f, 0.68f, 6.20f};
  std::array<float, 3> palm_left_world_m{1.34f, 0.67f, 5.80f}, palm_right_world_m{1.34f, 0.67f, 6.20f};
  std::array<float, 3> left_elbow_world_m{1.06f, 0.59f, 5.77f}, right_elbow_world_m{1.06f, 0.59f, 6.23f};
  std::array<float, 3> eye_mid_world_m{0.58f, 0.74f, 6.00f}, head_center_world_m{0.56f, 0.66f, 6.00f};
  std::array<float, 3> clavicle_world_m{0.80f, 0.65f, 6.00f}, knee_mid_world_m{1.65f, 0.69f, 6.00f};
  float left_wrist_err_mm = 0.0f, right_wrist_err_mm = 0.0f, left_elbow_y_m = 0.58f, right_elbow_y_m = 0.58f;
  float left_elbow_lat_m = 0.23f, right_elbow_lat_m = 0.23f;
  float head_yaw_deg = 0.0f, max_wrist_dev_deg = 0.0f, hand_vert_span_cm = 0.0f;
  float world_tx = 0.0f, world_ty = 0.0f, world_tz = 0.0f;
};

struct BlanketCoverAudit {
  float cover_u = 0.0f, cuff_center_x_m = 0.0f, cuff_center_y_m = 0.0f, duvet_width_m = 0.0f, duvet_length_m = 0.0f;
  float max_body_tent_relief_m = 0.0f, min_side_edge_y_m = 0.0f, min_skin_clearance_mm = 100.0f;
  float left_grip_err_mm = 0.0f, right_grip_err_mm = 0.0f, max_edge_strain_pct = 0.0f;
  float left_hand_cuff_dist_mm = 0.0f, right_hand_cuff_dist_mm = 0.0f;
  float min_baffle_thick_mm = 0.0f, max_baffle_thick_mm = 0.0f, mean_baffle_thick_mm = 0.0f;
  float cuff_fold_width_cm = 0.0f;
  float waist_dip_cm = 0.0f, inter_leg_dip_cm = 0.0f, lateral_mattress_h_cm = 0.0f, foot_slope_drop_cm = 0.0f;
  size_t skin_poke_count = 0u, hand_poke_count = 0u, mattress_poke_count = 0u;
  size_t open_edges = 0u, non_manifold_edges = 0u;
  size_t non_finite_count = 0u, pillow_poke_count = 0u, hair_below_bed_count = 0u;
};

namespace blanket_detail {

using drivesim_detail::Basis3; using drivesim_detail::Mat4; using drivesim_detail::V3;
using drivesim_detail::cross3; using drivesim_detail::dot3; using drivesim_detail::kDeg2Rad;
using drivesim_detail::kPi; using drivesim_detail::len3; using drivesim_detail::lerp3;
using drivesim_detail::norm3; using drivesim_detail::rotate_pt_axis; using drivesim_detail::rotate_vec_axis;
using gym_grip_detail::apply_basis; using gym_grip_detail::basis_mul_transpose;
using gym_grip_detail::basis_to_euler_xyz_deg; using gym_grip_detail::build_skin_hand_basis;
using gym_grip_detail::clamp01; using gym_grip_detail::inv_rigid_dir; using gym_grip_detail::inv_rigid_pt;
using gym_grip_detail::nullspace_3x4; using gym_grip_detail::skin_hand_rest_basis;
using gym_grip_detail::smoothstep01; using gym_grip_detail::solve_dls_3x4;
using gym_grip_detail::solve_two_bone_arm_local; using gym_grip_detail::xform_dir; using gym_grip_detail::xform_pt;
using A3 = std::array<float, 3>;

inline float sanf(float v, float lo, float hi, float def) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : def; }
inline V3 to_v3(const A3& a) noexcept { return {a[0], a[1], a[2]}; }
inline A3 to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 get_v3(const std::vector<float>& b, size_t i) noexcept { return {b[i * 3u], b[i * 3u + 1u], b[i * 3u + 2u]}; }
inline void put_v3(std::vector<float>& b, size_t i, const V3& v) noexcept { b[i * 3u] = v.x; b[i * 3u + 1u] = v.y; b[i * 3u + 2u] = v.z; }
inline bool v_fin(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline V3 canon_to_bed_pt(const V3& p, float tx, float ty, float tz) noexcept { return {tx + p.z, ty + p.y, tz - p.x}; }
inline V3 canon_to_bed_dir(const V3& d) noexcept { return {d.z, d.y, -d.x}; }
inline int64_t cell_key(int ix, int iy, int iz) noexcept {
  return (static_cast<int64_t>(ix + 2048) << 24) | (static_cast<int64_t>(iy + 2048) << 12) | static_cast<int64_t>(iz + 2048);
}
inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32) | static_cast<uint64_t>(std::max(a, b));
}

inline V3 closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(1e-12f, d1 - d3));
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(1e-12f, d2 - d6));
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    return b + (c - b) * ((d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)));
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  return a + ab * (vb * inv) + ac * (vc * inv);
}

inline anatomy::SkeletonRig ensure_valid_rig(
    const anatomy::SkeletonRig& in_rig, const anatomy::ProceduralSkeleton& rest_skel, const BodyGenome& genome) noexcept {
  anatomy::SkeletonRig rig = in_rig;
  if (rig.joints[4].pivot[1] - rig.joints[0].pivot[1] >= 0.25f) return rig;
  static constexpr std::array<A3, anatomy::kRigJointCount> kRef{{
      {0.000f,0.926f,0.009f}, {-0.001f,0.992f,-0.013f}, {-0.002f,1.143f,-0.078f}, {-0.004f,1.407f,-0.003f},
      {-0.003f,1.509f,-0.004f}, {-0.004f,1.526f,0.033f}, {0.016f,1.354f,0.060f}, {-0.020f,1.354f,0.060f},
      {0.170f,1.341f,-0.037f}, {-0.169f,1.342f,-0.042f}, {0.188f,1.058f,-0.010f}, {-0.194f,1.056f,-0.018f},
      {0.204f,0.814f,0.074f}, {-0.213f,0.816f,0.052f}, {0.086f,0.877f,0.026f}, {-0.086f,0.875f,0.028f},
      {0.064f,0.470f,-0.003f}, {-0.063f,0.470f,-0.002f}, {0.065f,0.090f,-0.046f}, {-0.065f,0.091f,-0.042f},
  }};
  float min_y = 1e9f;
  for (const auto& p : rest_skel.parts)
    for (size_t i = 0u; i + 2u < p.positions.size(); i += 3u) min_y = std::min(min_y, p.positions[i + 1u]);
  const float fy = (min_y < 1e6f) ? min_y : rest_skel.landmarks.standing_floor_y;
  const float hs = std::clamp(static_cast<float>(genome.height_m) / 1.69f, 0.72f, 1.35f);
  for (size_t j = 0u; j < anatomy::kRigJointCount; ++j)
    rig.joints[j].pivot = {kRef[j][0] * hs, fy + kRef[j][1] * hs, kRef[j][2] * hs};
  return rig;
}

struct RestHandInfo {
  bool valid = false;
  float y_cuff = 0.86f, h_len = 0.16f, x_in = 0.16f, x_out = 0.21f, z_mid = 0.078f, thumb_z = 0.096f;
  V3 palm_grip{0.16f, 0.76f, 0.078f};
};

inline RestHandInfo inspect_rest_hand(const anatomy::ProceduralSkeleton& skel, int side) noexcept {
  RestHandInfo h{}; const float sgn = (side == 0) ? 1.0f : -1.0f;
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_Hands" || p.positions.size() < 96u) continue;
    float yh = -1e9f, yl = 1e9f, xi = 1e9f, xo = -1e9f, zl = 1e9f, zh = -1e9f; size_t cnt = 0u;
    for (size_t i = 0u; i < p.positions.size() / 3u; ++i) {
      const V3 v = get_v3(p.positions, i); if (v.x * sgn <= 0.05f) continue;
      yh = std::max(yh, v.y); yl = std::min(yl, v.y); xi = std::min(xi, v.x * sgn); xo = std::max(xo, v.x * sgn);
      zl = std::min(zl, v.z); zh = std::max(zh, v.z); ++cnt;
    }
    if (cnt >= 32u) {
      h.valid = true; h.y_cuff = yh; h.h_len = std::max(0.11f, yh - yl); h.x_in = sgn * xi; h.x_out = sgn * xo;
      h.z_mid = 0.5f * (zl + zh); h.thumb_z = zl + 0.68f * (zh - zl);
      h.palm_grip = {sgn * (xi + 0.25f * (xo - xi)), yh - 0.55f * h.h_len, h.z_mid};
    }
    break;
  }
  return h;
}

}  // namespace blanket_detail

// Live 3D body-surface spatial-hash + elevation collider (strict zero skin poke-through)
class LiveBodySurfaceCollider {
 public:
  struct Tri { blanket_detail::V3 a{}, b{}, c{}, n{}, lo{}, hi{}; };

  void build(const anatomy::ProceduralSkeleton& hannah_world, const BedroomBedSpec& bed,
             const blanket_detail::V3& grip_l, const blanket_detail::V3& grip_r) {
    using namespace blanket_detail;
    bed_ = bed; tris_.clear(); hash_.clear();
    hand_l_pts_.clear(); hand_r_pts_.clear();
    gx0_ = bed.mattress_min_x - 0.06f; gx1_ = bed.mattress_max_x + 0.10f;
    gz0_ = bed.mattress_min_z - 0.06f; gz1_ = bed.mattress_max_z + 0.06f;
    nx2_ = static_cast<int>(std::ceil((gx1_ - gx0_) / cell2_)) + 1;
    nz2_ = static_cast<int>(std::ceil((gz1_ - gz0_) / cell2_)) + 1;
    y_top_.assign(static_cast<size_t>(nx2_ * nz2_), -1e9f); y_bot_.assign(static_cast<size_t>(nx2_ * nz2_), 1e9f);
    hand_bot_y_.assign(static_cast<size_t>(nx2_ * nz2_), 1e9f);
    auto near_gl = [&](const V3& p) noexcept { return dot3(p - grip_l, p - grip_l) < 0.145f * 0.145f; };
    auto near_gr = [&](const V3& p) noexcept { return dot3(p - grip_r, p - grip_r) < 0.145f * 0.145f; };
    auto near_wrist = [&](const V3& p) noexcept {
      return dot3(p - grip_l, p - grip_l) < 0.105f * 0.105f || dot3(p - grip_r, p - grip_r) < 0.105f * 0.105f;
    };
    for (const auto& part : hannah_world.parts) {
      const bool ok_n = (part.name.rfind("Skin_", 0) == 0 || part.name.rfind("Clothing_", 0) == 0 ||
                         part.name.rfind("Auricle_", 0) == 0 || part.name.rfind("Nasal_", 0) == 0);
      if (!ok_n || part.positions.size() < 9u || part.indices.size() < 3u) continue;
      const bool is_h = (part.name == "Skin_Hands");
      const bool is_limb = (part.name == "Skin_IntegumentLimbs");
      const size_t nv = part.positions.size() / 3u;
      if (is_h) {
        for (size_t vi = 0u; vi < nv; ++vi) {
          const V3 hv = get_v3(part.positions, vi);
          if (!v_fin(hv)) continue;
          const bool nl = near_gl(hv), nr = near_gr(hv);
          if (!nl && !nr) continue;
          const float dl2 = dot3(hv - grip_l, hv - grip_l), dr2 = dot3(hv - grip_r, hv - grip_r);
          if (dl2 <= dr2) hand_l_pts_.push_back(hv); else hand_r_pts_.push_back(hv);
          const int ix = static_cast<int>(std::lround((hv.x - gx0_) / cell2_));
          const int iz = static_cast<int>(std::lround((hv.z - gz0_) / cell2_));
          if (ix >= 0 && ix < nx2_ && iz >= 0 && iz < nz2_) {
            const size_t id = static_cast<size_t>(iz * nx2_ + ix);
            hand_bot_y_[id] = std::min(hand_bot_y_[id], hv.y);
          }
        }
        continue;  // Hands rest on TOP of the duvet cuff; exclude from under-duvet collider
      }
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t ia = part.indices[t], ib = part.indices[t + 1u], ic = part.indices[t + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;
        const V3 a = get_v3(part.positions, ia), b = get_v3(part.positions, ib), c = get_v3(part.positions, ic);
        const V3 cen = (a + b + c) * (1.0f / 3.0f);
        if (!v_fin(a) || !v_fin(b) || !v_fin(c) || (is_limb && near_wrist(cen))) continue;
        const V3 cr = cross3(b - a, c - a); if (dot3(cr, cr) < 1e-12f) continue;
        Tri tr{a, b, c, norm3(cr),
               {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})},
               {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})}};
        const uint32_t tid = static_cast<uint32_t>(tris_.size()); tris_.push_back(tr);
        for (int ix = static_cast<int>(std::floor(tr.lo.x / hcell_)); ix <= static_cast<int>(std::floor(tr.hi.x / hcell_)); ++ix)
          for (int iy = static_cast<int>(std::floor(tr.lo.y / hcell_)); iy <= static_cast<int>(std::floor(tr.hi.y / hcell_)); ++iy)
            for (int iz = static_cast<int>(std::floor(tr.lo.z / hcell_)); iz <= static_cast<int>(std::floor(tr.hi.z / hcell_)); ++iz)
              hash_[cell_key(ix, iy, iz)].push_back(tid);
        const int gx0 = std::clamp(static_cast<int>(std::floor((tr.lo.x - gx0_) / cell2_)), 0, nx2_ - 1);
        const int gx1 = std::clamp(static_cast<int>(std::ceil((tr.hi.x - gx0_) / cell2_)), 0, nx2_ - 1);
        const int gz0 = std::clamp(static_cast<int>(std::floor((tr.lo.z - gz0_) / cell2_)), 0, nz2_ - 1);
        const int gz1 = std::clamp(static_cast<int>(std::ceil((tr.hi.z - gz0_) / cell2_)), 0, nz2_ - 1);
        for (int gx = gx0; gx <= gx1; ++gx)
          for (int gz = gz0; gz <= gz1; ++gz) {
            const size_t id = static_cast<size_t>(gz * nx2_ + gx);
            y_top_[id] = std::max(y_top_[id], tr.hi.y); y_bot_[id] = std::min(y_bot_[id], tr.lo.y);
          }
      }
    }
    hand_bot_dil_ = hand_bot_y_;
    for (int gz = 2; gz + 2 < nz2_; ++gz)
      for (int gx = 2; gx + 2 < nx2_; ++gx) {
        float mn = hand_bot_y_[static_cast<size_t>(gz * nx2_ + gx)];
        for (int dz = -2; dz <= 2; ++dz)
          for (int dx = -2; dx <= 2; ++dx) {
            if (dx * dx + dz * dz > 5) continue;
            mn = std::min(mn, hand_bot_y_[static_cast<size_t>((gz + dz) * nx2_ + gx + dx)]);
          }
        hand_bot_dil_[static_cast<size_t>(gz * nx2_ + gx)] = mn;
      }
    y_top_dil_ = y_top_;
    for (int gz = 2; gz + 2 < nz2_; ++gz)
      for (int gx = 2; gx + 2 < nx2_; ++gx) {
        float mx = y_top_[static_cast<size_t>(gz * nx2_ + gx)];
        for (int dz = -1; dz <= 1; ++dz)
          for (int dx = -1; dx <= 1; ++dx) {
            const float r = std::hypot(static_cast<float>(dx), static_cast<float>(dz));
            if (r > 1.45f) continue;
            const float v = y_top_[static_cast<size_t>((gz + dz) * nx2_ + gx + dx)];
            if (v > bed_.mattress_top_y + 0.005f) mx = std::max(mx, v - 0.015f * r);
          }
        if (mx > bed_.mattress_top_y + 0.005f) y_top_dil_[static_cast<size_t>(gz * nx2_ + gx)] = mx;
      }
  }

  [[nodiscard]] float sample_top_y(float x, float z, bool dilated = true) const noexcept {
    if (nx2_ <= 1 || nz2_ <= 1) return -1e9f;
    const float fx = (x - gx0_) / cell2_, fz = (z - gz0_) / cell2_;
    if (fx < 0.0f || fz < 0.0f || fx >= static_cast<float>(nx2_ - 1) || fz >= static_cast<float>(nz2_ - 1)) return -1e9f;
    const int ix = static_cast<int>(fx), iz = static_cast<int>(fz);
    const float tx = fx - static_cast<float>(ix), tz = fz - static_cast<float>(iz);
    const auto& a = dilated ? y_top_dil_ : y_top_;
    const float v00 = a[static_cast<size_t>(iz * nx2_ + ix)], v10 = a[static_cast<size_t>(iz * nx2_ + ix + 1)];
    const float v01 = a[static_cast<size_t>((iz + 1) * nx2_ + ix)], v11 = a[static_cast<size_t>((iz + 1) * nx2_ + ix + 1)];
    if (std::max({v00, v10, v01, v11}) < -1e6f) return -1e9f;
    auto fxv = [&](float v) noexcept { return (v < -1e6f) ? bed_.mattress_top_y : v; };
    return (fxv(v00) * (1.0f - tx) + fxv(v10) * tx) * (1.0f - tz) + (fxv(v01) * (1.0f - tx) + fxv(v11) * tx) * tz;
  }

  [[nodiscard]] float sample_bot_y(float x, float z) const noexcept {
    if (nx2_ <= 1 || nz2_ <= 1) return 1e9f;
    const int ix = std::clamp(static_cast<int>(std::lround((x - gx0_) / cell2_)), 0, nx2_ - 1);
    const int iz = std::clamp(static_cast<int>(std::lround((z - gz0_) / cell2_)), 0, nz2_ - 1);
    return y_bot_[static_cast<size_t>(iz * nx2_ + ix)];
  }

  [[nodiscard]] float sample_hand_bot_y(float x, float z) const noexcept {
    if (nx2_ <= 1 || nz2_ <= 1) return 1e9f;
    const int ix = static_cast<int>(std::lround((x - gx0_) / cell2_));
    const int iz = static_cast<int>(std::lround((z - gz0_) / cell2_));
    if (ix < 0 || ix >= nx2_ || iz < 0 || iz >= nz2_) return 1e9f;
    return hand_bot_dil_[static_cast<size_t>(iz * nx2_ + ix)];
  }

  [[nodiscard]] bool is_inside_mattress(const blanket_detail::V3& p) const noexcept {
    using namespace blanket_detail;
    constexpr float kB = 0.028f;
    const V3 q{std::clamp(p.x, bed_.mattress_min_x + kB, bed_.mattress_max_x - kB),
               std::clamp(p.y, bed_.frame_bot_y + kB, bed_.mattress_top_y - kB),
               std::clamp(p.z, bed_.mattress_min_z + kB, bed_.mattress_max_z - kB)};
    return len3(p - q) < (kB - 0.0005f);
  }

  [[nodiscard]] bool is_inside_pillow(const blanket_detail::V3& p) const noexcept {
    if (p.x > 0.840f || p.x < 0.25f || p.y < bed_.mattress_top_y - 0.005f || p.y > 0.94f ||
        p.z < 5.20f || p.z > 6.80f) return false;
    struct PillEll { float cx, cy, cz, rx, ry, rz; };
    static constexpr std::array<PillEll, 5> kPills{{
        {0.42f, 0.682f, 5.60f, 0.175f, 0.205f, 0.350f},
        {0.42f, 0.682f, 6.40f, 0.175f, 0.205f, 0.350f},
        {0.60f, 0.700f, 5.66f, 0.155f, 0.195f, 0.230f},
        {0.60f, 0.700f, 6.34f, 0.155f, 0.195f, 0.230f},
        {0.74f, 0.638f, 6.00f, 0.088f, 0.112f, 0.280f},
    }};
    for (const auto& pe : kPills) {
      const float dx = (p.x - pe.cx) / pe.rx, dy = (p.y - pe.cy) / pe.ry, dz = (p.z - pe.cz) / pe.rz;
      if (dx * dx + dy * dy + dz * dz < 0.96f) return true;
    }
    return false;
  }

  [[nodiscard]] const std::vector<blanket_detail::V3>& hand_l_pts() const noexcept { return hand_l_pts_; }
  [[nodiscard]] const std::vector<blanket_detail::V3>& hand_r_pts() const noexcept { return hand_r_pts_; }

  bool find_closest_tri(const blanket_detail::V3& p, float rad,
                        blanket_detail::V3& out_cp, blanket_detail::V3& out_n, float& out_d2) const noexcept {
    using namespace blanket_detail;
    const int cx = static_cast<int>(std::floor(p.x / hcell_)), cy = static_cast<int>(std::floor(p.y / hcell_)), cz = static_cast<int>(std::floor(p.z / hcell_));
    out_d2 = rad * rad; bool hit = false;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = hash_.find(cell_key(cx + dx, cy + dy, cz + dz));
          if (it == hash_.end()) continue;
          for (uint32_t tid : it->second) {
            const Tri& tr = tris_[tid];
            if (p.x < tr.lo.x - rad || p.x > tr.hi.x + rad || p.y < tr.lo.y - rad || p.y > tr.hi.y + rad || p.z < tr.lo.z - rad || p.z > tr.hi.z + rad) continue;
            const V3 cp = closest_pt_tri(p, tr.a, tr.b, tr.c); const float d2 = dot3(p - cp, p - cp);
            if (d2 < out_d2) { out_d2 = d2; out_cp = cp; out_n = tr.n; hit = true; }
          }
        }
    return hit;
  }

  bool resolve_point(blanket_detail::V3& p, float skin_clear, float mat_clear, bool use_dilated = true) const noexcept {
    using namespace blanket_detail;
    bool hit = false;
    if (p.y < bed_.floor_y + mat_clear + 0.012f) { p.y = bed_.floor_y + mat_clear + 0.012f; hit = true; }
    if (p.x < bed_.headboard_front_x + mat_clear + 0.015f) { p.x = bed_.headboard_front_x + mat_clear + 0.015f; hit = true; }
    if (p.y > bed_.mattress_top_y + 0.008f && p.z > 5.20f && p.z < 6.80f && p.x < 0.844f) { p.x = 0.844f; hit = true; }
    constexpr float kB = 0.028f;
    const V3 q{std::clamp(p.x, bed_.mattress_min_x + kB, bed_.mattress_max_x - kB),
               std::clamp(p.y, bed_.frame_bot_y + kB, bed_.mattress_top_y - kB),
               std::clamp(p.z, bed_.mattress_min_z + kB, bed_.mattress_max_z - kB)};
    const V3 dq = p - q; const float dql = len3(dq), rad = kB + mat_clear;
    if (dql < rad) { p = (dql > 1e-6f) ? (q + dq * (rad / dql)) : V3{p.x, bed_.mattress_top_y + mat_clear, p.z}; hit = true; }
    const float yt = sample_top_y(p.x, p.z, use_dilated);
    if (yt > bed_.mattress_top_y + 0.004f && p.y < yt + skin_clear) { p.y = yt + skin_clear; hit = true; }
    V3 cp{}, cn{}; float d2 = 0.0f;
    const float search_r = std::max(skin_clear, 0.014f);
    if (find_closest_tri(p, search_r, cp, cn, d2)) {
      V3 dir = p - cp; const float dl = len3(dir);
      const bool inside = (dl < 0.012f && dot3(dir, cn) < -0.15f * dl);
      if (dl < skin_clear || inside) {
        dir = (dl > 1e-6f && !inside && dot3(dir, cn) > -0.10f * dl) ? (dir * (1.0f / dl)) : cn;
        if (dir.y < 0.08f) dir = norm3({dir.x, 0.25f, dir.z});
        p = cp + dir * (skin_clear + 0.0008f); hit = true;
      }
    }
    const float yt2 = sample_top_y(p.x, p.z, false);
    if (yt2 > bed_.mattress_top_y + 0.004f && p.y < yt2 + skin_clear) { p.y = yt2 + skin_clear; hit = true; }
    return hit;
  }

  [[nodiscard]] float query_clearance_m(const blanket_detail::V3& p, float search_r = 0.045f) const noexcept {
    using namespace blanket_detail;
    const float yt = sample_top_y(p.x, p.z, false), yb = sample_bot_y(p.x, p.z);
    if (yt > bed_.mattress_top_y + 0.005f && p.y < yt - 0.0005f && p.y > yb - 0.010f) return p.y - yt;
    V3 cp{}, cn{}; float d2 = 0.0f;
    if (!find_closest_tri(p, search_r, cp, cn, d2)) return search_r;
    const float d = std::sqrt(d2);
    return (d < 0.008f && dot3(p - cp, cn) < -0.25f * d) ? -d : d;
  }

 private:
  BedroomBedSpec bed_{}; std::vector<Tri> tris_; std::unordered_map<int64_t, std::vector<uint32_t>> hash_;
  float hcell_ = 0.045f, gx0_ = 0.18f, gx1_ = 2.34f, gz0_ = 5.14f, gz1_ = 6.86f, cell2_ = 0.010f;
  int nx2_ = 0, nz2_ = 0; std::vector<float> y_top_, y_top_dil_, y_bot_, hand_bot_y_, hand_bot_dil_;
  std::vector<blanket_detail::V3> hand_l_pts_, hand_r_pts_;
};

// Static duvet swap, soft pillow indentation, and supine hair bed-drape helpers
inline size_t strip_static_bedroom_duvet_and_throw(anatomy::ProceduralBoneMesh& bedroom_mesh) {
  const size_t nv = bedroom_mesh.positions.size() / 3u;
  if (nv == 0u || bedroom_mesh.vertex_material.size() != nv || bedroom_mesh.vertex_uv.size() != nv * 2u) return 0u;
  auto is_duv = [&](uint32_t vi) noexcept -> bool {
    const float x = bedroom_mesh.positions[vi * 3u], y = bedroom_mesh.positions[vi * 3u + 1u], z = bedroom_mesh.positions[vi * 3u + 2u];
    if (x < 0.62f || x > 2.46f || z < 5.02f || z > 6.98f || y < 0.20f || y > 0.72f) return false;
    const uint8_t m = bedroom_mesh.vertex_material[vi]; const float u = bedroom_mesh.vertex_uv[vi * 2u];
    return (m == bs::scene::apartment_mat::kLinenFabric && (std::fabs(u - 0.84f) < 0.006f || std::fabs(u - 0.90f) < 0.006f)) ||
           (m == bs::scene::apartment_mat::kWovenRugTowel && std::fabs(u - 0.78f) < 0.006f);
  };
  std::vector<uint32_t> kept; kept.reserve(bedroom_mesh.indices.size()); size_t removed = 0u;
  for (size_t t = 0u; t + 2u < bedroom_mesh.indices.size(); t += 3u) {
    const uint32_t a = bedroom_mesh.indices[t], b = bedroom_mesh.indices[t + 1u], c = bedroom_mesh.indices[t + 2u];
    if (a < nv && b < nv && c < nv && is_duv(a) && is_duv(b) && is_duv(c)) { ++removed; continue; }
    kept.insert(kept.end(), {a, b, c});
  }
  bedroom_mesh.indices = std::move(kept);
  return removed;
}

inline size_t apply_soft_pillow_indentation(
    anatomy::ProceduralBoneMesh& bedroom_mesh, const anatomy::ProceduralSkeleton& hannah_world,
    const BedroomBedSpec& bed, const std::array<float, 3>& head_center_w) {
  using namespace blanket_detail;
  const size_t nv = bedroom_mesh.positions.size() / 3u;
  if (nv == 0u || bedroom_mesh.vertex_material.size() != nv || bedroom_mesh.vertex_uv.size() != nv * 2u) return 0u;
  LiveBodySurfaceCollider body_col{};
  body_col.build(hannah_world, bed, {-99.0f, -99.0f, -99.0f}, {-99.0f, -99.0f, -99.0f});
  std::vector<uint8_t> touched(nv, 0u); size_t indented = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (bedroom_mesh.vertex_material[i] != bs::scene::apartment_mat::kLinenFabric) continue;
    const float u = bedroom_mesh.vertex_uv[i * 2u];
    if (std::fabs(u - 0.88f) >= 0.008f && std::fabs(u - 0.46f) >= 0.008f &&
        std::fabs(u - 0.66f) >= 0.008f && std::fabs(u - 0.24f) >= 0.008f) continue;
    const V3 vp = get_v3(bedroom_mesh.positions, i); float y = vp.y;
    if (vp.x < 0.26f || vp.x > 0.94f || vp.z < 5.18f || vp.z > 6.82f || y < bed.mattress_top_y - 0.02f || y > 0.96f) continue;
    float y_cap = 1e9f;
    for (float ox : {0.0f, -0.028f, 0.028f})
      for (float oz : {0.0f, -0.028f, 0.028f}) {
        const float yb = body_col.sample_bot_y(vp.x + ox, vp.z + oz);
        if (yb < 1e6f) y_cap = std::min(y_cap, std::max(bed.mattress_top_y + 0.004f, yb - 0.006f));
      }
    const float r_hd = std::hypot((vp.x - head_center_w[0]) * 1.10f, (vp.z - head_center_w[2]) * 1.18f);
    if (y_cap < 1e6f && y > y_cap) { y = y_cap; touched[i] = 1u; ++indented; }
    else if (r_hd > 0.11f && r_hd < 0.26f && y > bed.mattress_top_y + 0.03f && vp.x > 0.34f) {
      y += 0.007f * std::sin(clamp01((r_hd - 0.11f) / 0.15f) * kPi); touched[i] = 1u;
    }
    bedroom_mesh.positions[i * 3u + 1u] = y;
  }
  if (indented > 0u && bedroom_mesh.normals.size() == nv * 3u) {
    std::vector<V3> acc(nv, V3{0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < bedroom_mesh.indices.size(); t += 3u) {
      const uint32_t a = bedroom_mesh.indices[t], b = bedroom_mesh.indices[t + 1u], c = bedroom_mesh.indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv || (!touched[a] && !touched[b] && !touched[c])) continue;
      const V3 pa = get_v3(bedroom_mesh.positions, a), cr = cross3(get_v3(bedroom_mesh.positions, b) - pa, get_v3(bedroom_mesh.positions, c) - pa);
      acc[a] = acc[a] + cr; acc[b] = acc[b] + cr; acc[c] = acc[c] + cr;
    }
    for (size_t i = 0u; i < nv; ++i)
      if (touched[i] && dot3(acc[i], acc[i]) >= 1e-12f) put_v3(bedroom_mesh.normals, i, norm3(acc[i]));
  }
  return indented;
}

inline size_t clamp_supine_hair_onto_pillow_and_bed(
    anatomy::ProceduralSkeleton& hannah_world, const BedroomBedSpec& bed, const std::array<float, 3>& head_center_w) {
  using namespace blanket_detail;
  const float x_safe = bed.headboard_front_x + 0.016f;
  auto clamp_pt = [&](A3& p) noexcept -> bool {
    bool chg = false;
    if (p[0] < x_safe) { p[0] = x_safe; chg = true; }
    const float wp = (1.0f - smoothstep01(0.68f, 0.86f, p[0])) *
                     (1.0f - smoothstep01(0.32f, 0.72f, std::fabs(p[2] - bed.body_center_z)));
    const float hol = 0.026f * (1.0f - smoothstep01(0.06f, 0.16f, std::hypot(p[0] - head_center_w[0], p[2] - head_center_w[2])));
    const float ys = bed.mattress_top_y + 0.006f + wp * (0.052f - hol);
    if (p[1] < ys) { p[1] = ys; chg = true; }
    return chg;
  };
  size_t clamped = 0u;
  for (auto& part : hannah_world.parts) {
    if (part.name.rfind("Hair_", 0) != 0) continue;
    for (size_t i = 0u; i < part.positions.size() / 3u; ++i) {
      A3 p = to_a3(get_v3(part.positions, i));
      if (clamp_pt(p)) { put_v3(part.positions, i, to_v3(p)); ++clamped; }
    }
    for (auto& seg : part.hair_curves) { if (clamp_pt(seg.p0)) ++clamped; if (clamp_pt(seg.p1)) ++clamped; }
  }
  return clamped;
}

// Supine bedroom recline pose + relaxed tucked-elbow 2-bone/DLS arm IK + 5-digit cuff grasp
inline SupineBedPoseResult pose_hannah_supine_in_bed(
    const anatomy::ProceduralSkeleton& rest_skel, const anatomy::SkeletonRig& in_rig,
    const BodyGenome& genome, float cover_u, const BedroomBedSpec& bed = BedroomBedSpec{},
    bool run_swimsuit_xpbd = false,
    anatomy::CharacterOutfitPreset outfit = anatomy::CharacterOutfitPreset::HannahWhiteUnderwear) {
  using namespace blanket_detail;
  SupineBedPoseResult out{};
  const auto rig = ensure_valid_rig(in_rig, rest_skel, genome);
  const float u = sanf(cover_u, 0.0f, 1.0f, 0.0f), s = smoothstep01(0.0f, 1.0f, u);
  const float crunch = 1.0f - smoothstep01(0.0f, 0.78f, u);
  std::array<A3, anatomy::kRigJointCount> e{}; for (auto& v : e) v = {0.0f, 0.0f, 0.0f};
  const A3 root_rot{-90.0f, 0.0f, 0.0f};
  e[1] = {0.4f + 5.2f * crunch, 0.0f, 0.0f};    e[2] = {-1.8f + 6.4f * crunch, 0.0f, 0.0f};
  e[3] = {5.2f + 1.8f * crunch, 2.5f + 0.9f * s, -1.0f}; e[4] = {3.8f + 1.2f * crunch, 3.3f + 1.0f * s, -1.4f};
  e[6] = {-4.2f * crunch, 6.2f * crunch, 1.5f}; e[7] = {-4.2f * crunch, -6.2f * crunch, -1.5f};
  e[14] = {-12.5f, 6.2f, 5.5f}; e[15] = {-9.5f, -6.8f, -5.8f};
  e[16] = {22.5f, 0.0f, 0.0f};  e[17] = {17.0f, 0.0f, 0.0f};
  e[18] = {24.0f, 6.0f, 4.5f};  e[19] = {27.0f, -7.0f, -5.0f};

  std::array<Mat4, anatomy::kRigJointCount> mats{}; Spine24Solution sp{};
  auto eval_fk = [&]() { compute_full_rig_and_spine_matrices(rig, e, root_rot, {0.0f, 0.0f, 0.0f}, mats, sp, &genome); };
  eval_fk();

  const V3 p_pelv_c = xform_pt(mats[0], to_v3(rig.joints[0].pivot));
  const V3 p_sh_l = xform_pt(mats[6], to_v3(rig.joints[8].pivot)), p_sh_r = xform_pt(mats[7], to_v3(rig.joints[9].pivot));
  const V3 p_sh_mid = (p_sh_l + p_sh_r) * 0.5f;
  const V3 p_kn_mid = (xform_pt(mats[16], to_v3(rig.joints[16].pivot)) + xform_pt(mats[17], to_v3(rig.joints[17].pivot))) * 0.5f;
  const float l_up = len3(to_v3(rig.joints[10].pivot) - to_v3(rig.joints[8].pivot));
  const float l_lo = len3(to_v3(rig.joints[12].pivot) - to_v3(rig.joints[10].pivot));
  const float arm_reach = l_up + l_lo, min_reach = std::max(0.15f, std::fabs(l_up - l_lo) + 0.075f);
  const float z_start = std::min(p_pelv_c.z + 0.78f * (p_kn_mid.z - p_pelv_c.z), std::min(p_sh_l.z, p_sh_r.z) + arm_reach * 0.965f);
  const float z_grip = z_start + ((p_sh_mid.z + 0.172f) - z_start) * s;
  float min_sup_y = 1e9f, chest_mid_y = -1e9f;
  std::array<float, 2> side_ant_y{-1e9f, -1e9f};
  const float half_gx = 0.168f;  // Natural relaxed hand span over outer thighs -> softly holding white cuff on upper chest
  for (const auto& part : rest_skel.parts) {
    const bool is_ft = (part.name == "Skin_Feet");
    if (!is_ft && part.name != "Skin_IntegumentTorso" && part.name != "Skin_IntegumentLimbs") continue;
    const size_t nv = part.positions.size() / 3u; const bool has_j = (part.vertex_joint_id.size() == nv);
    for (size_t i = 0u; i < nv; i += 2u) {
      const uint8_t jid = has_j ? std::min<uint8_t>(part.vertex_joint_id[i], 19u) : 0u;
      if (jid >= 6u && jid <= 13u) continue;
      const V3 wp = xform_pt(mats[jid], get_v3(part.positions, i));
      min_sup_y = std::min(min_sup_y, wp.y);
      if (is_ft || wp.z < z_grip - 0.055f || wp.z > z_grip + 0.075f) continue;
      if (std::fabs(wp.x) < 0.145f) chest_mid_y = std::max(chest_mid_y, wp.y);
      if (wp.x > 0.060f && wp.x < half_gx + 0.065f) side_ant_y[0] = std::max(side_ant_y[0], wp.y);
      if (wp.x < -0.060f && wp.x > -(half_gx + 0.065f)) side_ant_y[1] = std::max(side_ant_y[1], wp.y);
    }
  }
  const float tx = bed.pelvis_world_x - p_pelv_c.z;
  const float ty = (min_sup_y < 1e6f) ? (bed.mattress_top_y - min_sup_y) : (bed.mattress_top_y + 0.10f);
  const float tz = bed.body_center_z + p_pelv_c.x, y_mat_c = bed.mattress_top_y - ty;
  chest_mid_y = std::max(chest_mid_y, y_mat_c + 0.165f);
  std::array<float, 2> y_grip_s{};
  for (int side = 0; side < 2; ++side) {
    const float loc_y = std::max(side_ant_y[static_cast<size_t>(side)], y_mat_c + 0.155f);
    const float blend_y = std::max(loc_y, 0.72f * loc_y + 0.28f * chest_mid_y);
    y_grip_s[static_cast<size_t>(side)] = std::clamp(blend_y + 0.028f + 0.003f * s, y_mat_c + 0.188f, y_mat_c + 0.266f);
  }
  std::array<RestHandInfo, 2> rh{inspect_rest_hand(rest_skel, 0), inspect_rest_hand(rest_skel, 1)};
  std::array<V3, 2> grip_c{V3{half_gx, y_grip_s[0], z_grip}, V3{-half_gx, y_grip_s[1], z_grip}}, tgt_wr_c{}, palm_rest_use{};

  for (int side = 0; side < 2; ++side) {
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const size_t j_par = (side == 0) ? 6u : 7u, j_sh = (side == 0) ? 8u : 9u, j_el = (side == 0) ? 10u : 11u, j_wr = (side == 0) ? 12u : 13u;
    const V3 p_sh = to_v3(rig.joints[j_sh].pivot), p_el = to_v3(rig.joints[j_el].pivot), p_wr = to_v3(rig.joints[j_wr].pivot);
    V3 v_wp = rh[static_cast<size_t>(side)].valid ? (rh[static_cast<size_t>(side)].palm_grip - p_wr) : V3{-sgn * 0.015f, -0.062f, 0.0f};
    if (len3(v_wp) > 0.090f) v_wp = {-sgn * 0.015f, -0.062f, 0.0f};
    palm_rest_use[static_cast<size_t>(side)] = p_wr + v_wp;

    const float loc_y = std::max(side_ant_y[static_cast<size_t>(side)], y_mat_c + 0.140f);
    eval_fk();
    const V3 sh_w = xform_pt(mats[j_par], p_sh);
    // Relaxed elbow-on-mattress DLS IK + flat open palm-down fingers sweeping smoothly across white cuff!
    const V3 pole_c = norm3({sgn * 0.66f, -0.72f, 0.22f});
    const V3 des_dist = norm3(lerp3({-sgn * 0.18f, -0.06f, 0.98f}, {-sgn * 0.70f, -0.14f, 0.70f}, s));
    const V3 palm_raw{-sgn * 0.12f, -0.99f, 0.04f};
    const V3 palm_n = norm3(palm_raw - des_dist * dot3(palm_raw, des_dist));
    const Basis3 r_hand = basis_mul_transpose(build_skin_hand_basis(sgn, norm3(cross3(palm_n, des_dist) * sgn), palm_n), skin_hand_rest_basis(sgn));
    V3 tgt_w = grip_c[static_cast<size_t>(side)] - apply_basis(r_hand, v_wp);
    tgt_w.y = std::max(tgt_w.y, loc_y + 0.022f);
    const float dw = len3(tgt_w - sh_w);
    if (dw > arm_reach * 0.94f || dw < min_reach) tgt_w = sh_w + norm3(tgt_w - sh_w) * std::clamp(dw, min_reach, arm_reach * 0.94f);
    grip_c[static_cast<size_t>(side)] = tgt_w + apply_basis(r_hand, v_wp);
    tgt_wr_c[static_cast<size_t>(side)] = tgt_w;
    const auto ik0 = solve_two_bone_arm_local(p_sh, p_el, p_wr, inv_rigid_pt(mats[j_par], tgt_w),
                                              inv_rigid_dir(mats[j_par], pole_c), 10.0f, 136.0f);
    e[j_sh] = ik0.upper_euler_deg; e[j_el] = ik0.lower_euler_deg;
    auto run_dls = [&](int iters) {
      constexpr float kEps = 0.25f;
      const float el_fl = y_mat_c + 0.036f;   // Natural elbow joint center resting genuinely down on mattress
      const float el_min_lat = 0.214f;      // Ribcage-outside guard
      const float des_el_x = sgn * (0.254f + 0.010f * (1.0f - s));
      const float des_el_y = y_mat_c + 0.046f;
      for (int it = 0; it < iters; ++it) {
        eval_fk();
        const V3 cur_wr = xform_pt(mats[j_wr], p_wr), cur_el = xform_pt(mats[j_el], p_el), err = tgt_w - cur_wr;
        float* dofs[4] = {&e[j_sh][0], &e[j_sh][1], &e[j_sh][2], &e[j_el][0]};
        std::array<V3, 4> jmat{}, del_p{};
        for (int d = 0; d < 4; ++d) {
          const float orig = *dofs[d]; *dofs[d] = orig + kEps; eval_fk();
          jmat[static_cast<size_t>(d)] = (xform_pt(mats[j_wr], p_wr) - cur_wr) * (1.0f / kEps);
          del_p[static_cast<size_t>(d)] = (xform_pt(mats[j_el], p_el) - cur_el) * (1.0f / kEps);
          *dofs[d] = orig;
        }
        const auto dq = solve_dls_3x4(jmat, err, 2e-7), ns = nullspace_3x4(jmat);
        const V3 dp_ns = del_p[0] * ns[0] + del_p[1] * ns[1] + del_p[2] * ns[2] + del_p[3] * ns[3];
        float nstep = 0.0f;
        const float cur_lat = cur_el.x * sgn;
        if (cur_lat < el_min_lat && std::fabs(dp_ns.x) > 1e-4f) {
          nstep = std::clamp(((el_min_lat - cur_lat) / (dp_ns.x * sgn)) * 0.65f, -5.0f, 5.0f);
        } else if (cur_el.y < el_fl && std::fabs(dp_ns.y) > 1e-4f) {
          const float ns_up = std::clamp(((el_fl - cur_el.y) / dp_ns.y) * 0.55f, -5.0f, 5.0f);
          nstep = ((cur_el.x + dp_ns.x * ns_up) * sgn >= el_min_lat - 0.004f) ? ns_up : 0.0f;
        } else {
          const V3 el_err{(des_el_x - cur_el.x) * 1.45f, (des_el_y - cur_el.y) * 2.15f,
                          std::max(0.0f, (sh_w.z + 0.07f) - cur_el.z) * 1.05f};
          const float dn2 = dot3(dp_ns, dp_ns);
          if (dn2 > 1e-6f) nstep = std::clamp((dot3(el_err, dp_ns) / dn2) * 0.48f, -4.5f, 4.5f);
          if ((cur_el.x + dp_ns.x * nstep) * sgn < el_min_lat) nstep = 0.0f;
          if (cur_el.y + dp_ns.y * nstep < el_fl && std::fabs(dp_ns.y) > 1e-4f) {
            const float ns_up = std::clamp(((el_fl - cur_el.y) / dp_ns.y) * 0.50f, -4.0f, 4.0f);
            nstep = ((cur_el.x + dp_ns.x * ns_up) * sgn >= el_min_lat - 0.004f) ? ns_up : 0.0f;
          }
        }
        for (int d = 0; d < 4; ++d) *dofs[d] += dq[static_cast<size_t>(d)] + ns[static_cast<size_t>(d)] * nstep;
        e[j_sh][0] = std::clamp(e[j_sh][0], -155.0f, 55.0f); e[j_sh][1] = std::clamp(e[j_sh][1], -85.0f, 85.0f);
        e[j_sh][2] = std::clamp(e[j_sh][2], -150.0f, 150.0f); e[j_el][0] = std::clamp(e[j_el][0], -138.0f, -6.0f);
        if (len3(err) < 0.00035f && cur_el.y >= el_fl - 0.004f && cur_lat >= el_min_lat &&
            std::fabs(cur_el.y - des_el_y) < 0.012f && it >= 10) break;
      }
    };
    run_dls(36); eval_fk();
    const auto wr0 = basis_to_euler_xyz_deg(inv_rigid_dir(mats[j_el], r_hand.c0), inv_rigid_dir(mats[j_el], r_hand.c1), inv_rigid_dir(mats[j_el], r_hand.c2));
    const float ext_f = std::clamp(std::cos(e[j_el][0] * kDeg2Rad), 0.15f, 1.0f);
    e[j_el][1] = std::clamp(wr0[1] * 0.45f * ext_f, -24.0f, 24.0f);
    run_dls(12); eval_fk();
    const auto wr = basis_to_euler_xyz_deg(inv_rigid_dir(mats[j_el], r_hand.c0), inv_rigid_dir(mats[j_el], r_hand.c1), inv_rigid_dir(mats[j_el], r_hand.c2));
    e[j_wr] = {std::clamp(wr[0], -36.0f, 36.0f), std::clamp(wr[1], -80.0f, 80.0f), std::clamp(wr[2], -68.0f, 68.0f)};
  }

  eval_fk(); out.posed_world_skel = rest_skel; out.joint_euler_deg = e; out.root_rot_deg = root_rot;
  anatomy::SoftTissueBiomechanicsState sb{};
  sb.gravity_dir = {0.0f, -0.02f, -1.0f}; sb.head_yaw_deg = e[3][1] + e[4][1]; sb.head_pitch_deg = e[3][0] + e[4][0];
  sb.left_elbow_flex_deg = std::fabs(e[10][0]); sb.right_elbow_flex_deg = std::fabs(e[11][0]);
  sb.left_hip_flex_deg = std::fabs(e[14][0]); sb.right_hip_flex_deg = std::fabs(e[15][0]);
  sb.left_knee_flex_deg = std::fabs(e[16][0]); sb.right_knee_flex_deg = std::fabs(e[17][0]);
  sb.outfit = outfit; sb.enable_garment_contact = false;
  (void)anatomy::apply_living_soft_tissue_biomechanics(out.posed_world_skel, genome, sb);
  apply_posed_kinematics_to_skeleton(out.posed_world_skel, rig, e, root_rot, /*snap_to_floor=*/false, &genome);

  const anatomy::ProceduralBoneMesh* rsh = nullptr; anatomy::ProceduralBoneMesh* lsh = nullptr;
  for (const auto& p : rest_skel.parts) if (p.name == "Skin_Hands") { rsh = &p; break; }
  for (auto& p : out.posed_world_skel.parts) if (p.name == "Skin_Hands") { lsh = &p; break; }
  if (rsh && lsh && rsh->positions.size() == lsh->positions.size()) {
    const size_t nv = lsh->positions.size() / 3u; const bool has_n = (lsh->normals.size() == nv * 3u);
    for (int side = 0; side < 2; ++side) {
      const auto& hi = rh[static_cast<size_t>(side)]; if (!hi.valid) continue;
      const float sgn = (side == 0) ? 1.0f : -1.0f, xm = 0.5f * (hi.x_in + hi.x_out);
      const Mat4& mw = mats[side == 0 ? 12u : 13u];
      const V3 c_ax = norm3(xform_dir(mw, {0.0f, 0.0f, -sgn})), t_ax = norm3(xform_dir(mw, {0.0f, -0.82f, sgn * 0.57f}));
      const V3 p_mcp = xform_pt(mw, {xm, hi.y_cuff - 0.52f * hi.h_len, hi.z_mid});
      const V3 p_pip = xform_pt(mw, {xm, hi.y_cuff - 0.72f * hi.h_len, hi.z_mid});
      const V3 p_th  = xform_pt(mw, {xm, hi.y_cuff - 0.34f * hi.h_len, hi.thumb_z});
      for (size_t i = 0u; i < nv; ++i) {
        const V3 rp = get_v3(rsh->positions, i); const float dy = hi.y_cuff - rp.y;
        if (rp.x * sgn <= 0.05f || dy < 0.020f) continue;
        V3 pt = get_v3(lsh->positions, i), nm = has_n ? get_v3(lsh->normals, i) : V3{0.0f, 1.0f, 0.0f};
        if (rp.z > hi.thumb_z + 0.001f && dy >= 0.24f * hi.h_len && dy <= 0.70f * hi.h_len) {
          const float ang = 6.0f * smoothstep01(0.24f * hi.h_len, 0.42f * hi.h_len, dy) * kDeg2Rad;
          pt = rotate_pt_axis(pt, p_th, t_ax, ang); if (has_n) nm = rotate_vec_axis(nm, t_ax, ang);
        } else if (dy >= 0.46f * hi.h_len) {
          const float a1 = 8.0f * smoothstep01(0.46f * hi.h_len, 0.62f * hi.h_len, dy) * kDeg2Rad;
          const float a2 = 6.0f * smoothstep01(0.68f * hi.h_len, 0.86f * hi.h_len, dy) * kDeg2Rad;
          pt = rotate_pt_axis(rotate_pt_axis(pt, p_mcp, c_ax, a1), p_pip, c_ax, a2);
          if (has_n) nm = rotate_vec_axis(rotate_vec_axis(nm, c_ax, a1), c_ax, a2);
        }
        put_v3(lsh->positions, i, pt); if (has_n) put_v3(lsh->normals, i, norm3(nm));
      }
    }
  }

  anatomy::SoftTissuePoseDeformOptions pd{}; pd.head_yaw_deg = e[3][1] + e[4][1]; pd.head_pitch_deg = e[3][0] + e[4][0];
  (void)anatomy::apply_soft_tissue_pose_deform(out.posed_world_skel, genome, pd);
  if (run_swimsuit_xpbd) {
    anatomy::ClothXpbdOptions copt{}; copt.enable_xpbd_draping = true; copt.subdivide_cloth_4x = false;
    copt.post_pose_live_mode = true; copt.substeps = 12; copt.constraint_iters = 2; copt.outfit = outfit;
    (void)anatomy::simulate_outfit_cloth_xpbd(out.posed_world_skel, genome, copt);
    anatomy::ClothTailoringFinishOptions tf{}; tf.outfit = outfit;
    (void)anatomy::apply_cloth_tailoring_finish(out.posed_world_skel, tf);
  }

  for (auto& part : out.posed_world_skel.parts) {
    for (size_t i = 0u; i < part.positions.size() / 3u; ++i) put_v3(part.positions, i, canon_to_bed_pt(get_v3(part.positions, i), tx, ty, tz));
    for (size_t i = 0u; i < part.normals.size() / 3u; ++i) put_v3(part.normals, i, canon_to_bed_dir(get_v3(part.normals, i)));
    for (size_t i = 0u; i + 1u < part.vertex_fiber_oct.size(); i += 2u) {
      const auto fi = anatomy::decode_oct_fiber_i8(part.vertex_fiber_oct[i], part.vertex_fiber_oct[i + 1u]);
      const auto enc = anatomy::encode_oct_fiber_i8(fi[2], fi[1], -fi[0]);
      part.vertex_fiber_oct[i] = enc[0]; part.vertex_fiber_oct[i + 1u] = enc[1];
    }
    for (auto& seg : part.hair_curves) {
      seg.p0 = to_a3(canon_to_bed_pt(to_v3(seg.p0), tx, ty, tz));
      seg.p1 = to_a3(canon_to_bed_pt(to_v3(seg.p1), tx, ty, tz));
    }
  }
  out.left_wrist_err_mm = len3(xform_pt(mats[12], to_v3(rig.joints[12].pivot)) - tgt_wr_c[0]) * 1000.0f;
  out.right_wrist_err_mm = len3(xform_pt(mats[13], to_v3(rig.joints[13].pivot)) - tgt_wr_c[1]) * 1000.0f;
  const V3 el_l_w = canon_to_bed_pt(xform_pt(mats[10], to_v3(rig.joints[10].pivot)), tx, ty, tz);
  const V3 el_r_w = canon_to_bed_pt(xform_pt(mats[11], to_v3(rig.joints[11].pivot)), tx, ty, tz);
  out.left_elbow_world_m = to_a3(el_l_w); out.right_elbow_world_m = to_a3(el_r_w);
  out.left_elbow_y_m = el_l_w.y; out.right_elbow_y_m = el_r_w.y;
  out.left_elbow_lat_m = std::fabs(el_l_w.z - bed.body_center_z);
  out.right_elbow_lat_m = std::fabs(el_r_w.z - bed.body_center_z);
  out.head_yaw_deg = e[3][1] + e[4][1];
  out.max_wrist_dev_deg = std::max(std::fabs(e[12][0]), std::fabs(e[13][0]));

  V3 gl_w = canon_to_bed_pt(xform_pt(mats[12], palm_rest_use[0]), tx, ty, tz);
  V3 gr_w = canon_to_bed_pt(xform_pt(mats[13], palm_rest_use[1]), tx, ty, tz);
  V3 pl_pin = gl_w + V3{0.008f, -0.0110f, 0.0f}, pr_pin = gr_w + V3{0.008f, -0.0110f, 0.0f};
  if (rsh && lsh && rsh->positions.size() == lsh->positions.size()) {
    const size_t nv = lsh->positions.size() / 3u;
    float h_lo = 1e9f, h_hi = -1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      const float wy = lsh->positions[i * 3u + 1u];
      h_lo = std::min(h_lo, wy); h_hi = std::max(h_hi, wy);
    }
    if (h_hi > h_lo) out.hand_vert_span_cm = (h_hi - h_lo) * 100.0f;
    for (int side = 0; side < 2; ++side) {
      const auto& hi = rh[static_cast<size_t>(side)]; if (!hi.valid) continue;
      const float sgn = (side == 0) ? 1.0f : -1.0f;
      V3 sum{0.0f, 0.0f, 0.0f}; float min_y = 1e9f; size_t cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        const V3 rp = get_v3(rsh->positions, i); const float dy = hi.y_cuff - rp.y;
        if (rp.x * sgn <= 0.05f || dy < 0.36f * hi.h_len || dy > 0.94f * hi.h_len) continue;
        const V3 wp = get_v3(lsh->positions, i);
        min_y = std::min(min_y, wp.y);
        if (dy >= 0.40f * hi.h_len && dy <= 0.62f * hi.h_len) { sum = sum + wp; ++cnt; }
      }
      if (cnt > 0u) {
        const V3 ctr = sum * (1.0f / static_cast<float>(cnt));
        const float tgt_pin_z = bed.body_center_z + ((side == 0) ? -0.164f : 0.164f);
        const float pin_z = std::clamp(tgt_pin_z, ctr.z - 0.024f, ctr.z + 0.024f);
        const V3 contact{ctr.x, min_y, ctr.z};
        const V3 pin{ctr.x, std::max(bed.mattress_top_y + 0.048f, min_y - 0.0020f), pin_z};
        if (side == 0) { gl_w = contact; pl_pin = pin; }
        else { gr_w = contact; pr_pin = pin; }
      }
    }
  }
  out.grip_left_world_m = to_a3(gl_w); out.grip_right_world_m = to_a3(gr_w);
  out.palm_left_world_m = to_a3(pl_pin); out.palm_right_world_m = to_a3(pr_pin);
  const V3 c1 = to_v3(rig.joints[4].pivot);
  out.head_center_world_m = to_a3(canon_to_bed_pt(xform_pt(mats[4], {c1.x, c1.y + 0.088f, c1.z + 0.015f}), tx, ty, tz));
  out.eye_mid_world_m = to_a3(canon_to_bed_pt(xform_pt(mats[4], {c1.x, c1.y + 0.095f, c1.z + 0.092f}), tx, ty, tz));
  out.clavicle_world_m = to_a3(canon_to_bed_pt(p_sh_mid, tx, ty, tz));
  out.knee_mid_world_m = to_a3(canon_to_bed_pt(p_kn_mid, tx, ty, tz));
  out.world_tx = tx; out.world_ty = ty; out.world_tz = tz;
  (void)clamp_supine_hair_onto_pillow_and_bed(out.posed_world_skel, bed, out.head_center_world_m);
  return out;
}

// Real Anisotropic XPBD Quilted Scandinavian Goose-Down Duvet Simulation Engine
class BlanketCoverXpbdSim {
 public:
  struct DistC { uint32_t i = 0u, j = 0u; float rl = 0.0f, alpha = 1e-5f; bool struc = true; };
  struct BaffleSample { float thick_m = 0.022f, dome = 0.0f, seam_f = 0.0f, corner_f = 0.0f, crease_m = 0.0f, et = 1.0f; };

  void initialize(const BlanketCoverConfig& cfg, const BedroomBedSpec& bed, const SupineBedPoseResult& pose_u0) {
    using namespace blanket_detail;
    cfg_ = cfg; cfg_.nx = std::clamp(cfg.nx, 16, 96); cfg_.nz = std::clamp(cfg.nz, 16, 96);
    cfg_.baffle_count_x = std::clamp(cfg.baffle_count_x, 3, 10);
    cfg_.baffle_count_z = std::clamp(cfg.baffle_count_z, 3, 10);
    bed_ = bed;
    const int nx = cfg_.nx, nz = cfg_.nz; const size_t n = static_cast<size_t>(nx * nz);
    pos_.resize(n); prev_.resize(n); vel_.assign(n, V3{0.0f, 0.0f, 0.0f});
    thick_.resize(n); lra_l_.resize(n); lra_r_.resize(n);
    const float dx = cfg_.length_m / static_cast<float>(nx - 1), dz = cfg_.width_m / static_cast<float>(nz - 1);
    inv_m_.assign(n, 1.0f / std::max(1e-4f, cfg_.areal_density_kg_m2 * dx * dz));

    // Rest cuff span = live palm width + 1.2 cm gentle curved chest arc (0% tensile overstretch & 0% arch buckle!)
    const float palm_w = std::fabs(pose_u0.palm_right_world_m[2] - pose_u0.palm_left_world_m[2]);
    const int span_cells = std::clamp(static_cast<int>(std::ceil((std::max(palm_w, 0.320f) + 0.012f) / std::max(1e-4f, dz))), 6, nz - 6);
    grip_l_iz_ = std::clamp((nz - 1 - span_cells) / 2, 2, nz / 2 - 2);
    grip_r_iz_ = std::clamp(grip_l_iz_ + span_cells, nz / 2 + 2, nz - 3);

    for (int ix = 0; ix < nx; ++ix) {
      const float fu = static_cast<float>(ix) / static_cast<float>(nx - 1);
      for (int iz = 0; iz < nz; ++iz) {
        const float fv = static_cast<float>(iz) / static_cast<float>(nz - 1);
        thick_[idx(ix, iz)] = eval_baffle(fu, fv).thick_m;
        lra_l_[idx(ix, iz)] = std::hypot(static_cast<float>(ix) * dx, static_cast<float>(iz - grip_l_iz_) * dz);
        lra_r_[idx(ix, iz)] = std::hypot(static_cast<float>(ix) * dx, static_cast<float>(iz - grip_r_iz_) * dz);
      }
    }
    max_bot_t_ = 0.38f * (cfg_.quilt_base_thick_m + cfg_.quilt_puff_amp_m) + 0.0022f;

    constraints_.clear(); constraints_.reserve(n * 6u);
    auto add_c = [&](int x0, int z0, int x1, int z1, float a, bool st) {
      constraints_.push_back({static_cast<uint32_t>(idx(x0, z0)), static_cast<uint32_t>(idx(x1, z1)),
                              std::hypot(static_cast<float>(x1 - x0) * dx, static_cast<float>(z1 - z0) * dz), a, st});
    };
    for (int ix = 0; ix < nx; ++ix)
      for (int iz = 0; iz < nz; ++iz) {
        if (ix + 1 < nx) add_c(ix, iz, ix + 1, iz, cfg_.alpha_warp, true);
        if (iz + 1 < nz) add_c(ix, iz, ix, iz + 1, cfg_.alpha_weft, true);
        if (ix + 1 < nx && iz + 1 < nz) add_c(ix, iz, ix + 1, iz + 1, cfg_.alpha_shear, false);
        if (ix + 1 < nx && iz > 0) add_c(ix, iz, ix + 1, iz - 1, cfg_.alpha_shear, false);
        if (ix + 2 < nx) add_c(ix, iz, ix + 2, iz, cfg_.alpha_bend, false);
        if (iz + 2 < nz) add_c(ix, iz, ix, iz + 2, cfg_.alpha_bend, false);
      }

    // Exact 1:1 arc-length initial drape over body & foot overhang (0% initial compression, zero spring pop)
    const V3 gl0 = to_v3(pose_u0.palm_left_world_m), gr0 = to_v3(pose_u0.palm_right_world_m);
    const V3 hl0 = to_v3(pose_u0.grip_left_world_m), hr0 = to_v3(pose_u0.grip_right_world_m);
    collider_.build(pose_u0.posed_world_skel, bed_, hl0, hr0);
    const float x_cuff = 0.5f * (gl0.x + gr0.x), x_foot = bed_.mattress_max_x + 0.024f;
    const float mid_clr = max_bot_t_ + cfg_.skin_clearance_m, mat_clr = max_bot_t_ + cfg_.mattress_clearance_m;
    const float y_floor = bed_.floor_y + mat_clr + 0.015f;
    auto surf_y = [&](float x, float z) noexcept {
      float y = bed_.mattress_top_y + mat_clr;
      const float yt = collider_.sample_top_y(x, z, true);
      if (yt > bed_.mattress_top_y + 0.004f) y = std::max(y, yt + mid_clr + 0.002f);
      return y;
    };
    for (int iz = 0; iz < nz; ++iz) {
      const float z0 = bed_.body_center_z + (static_cast<float>(iz) / static_cast<float>(nz - 1) - 0.5f) * cfg_.width_m;
      V3 cur = (iz == grip_l_iz_) ? gl0 : ((iz == grip_r_iz_) ? gr0 : V3{x_cuff, surf_y(x_cuff, z0), z0});
      if (iz != grip_l_iz_ && iz != grip_r_iz_) (void)collider_.resolve_point(cur, mid_clr, mat_clr);
      pos_[idx(0, iz)] = cur; prev_[idx(0, iz)] = cur;
      for (int ix = 1; ix < nx; ++ix) {
        if (cur.x < x_foot) {
          const float yn = surf_y(std::min(x_foot, cur.x + dx), z0);
          const float nx_pos = cur.x + dx / std::hypot(1.0f, (yn - cur.y) / std::max(1e-4f, dx));
          if (nx_pos <= x_foot) cur = {nx_pos, surf_y(nx_pos, z0), z0};
          else cur = {x_foot + 0.006f, std::max(y_floor, bed_.mattress_top_y + mat_clr - std::max(0.0f, dx - (x_foot - cur.x))), z0};
        } else if (cur.y > y_floor + 0.002f) {
          const float ny = cur.y - dx;
          cur = (ny >= y_floor) ? V3{x_foot + 0.006f, ny, z0} : V3{x_foot + 0.006f + (y_floor - ny), y_floor, z0};
        } else {
          cur = {cur.x + dx, y_floor, z0};
        }
        (void)collider_.resolve_point(cur, mid_clr, mat_clr);
        pos_[idx(ix, iz)] = cur; prev_[idx(ix, iz)] = cur;
      }
    }
    // Smooth lateral upper envelope before initial settle (prevents 700% weft cliff slingshot off thigh sides!)
    for (int p = 0; p < 10; ++p)
      for (int ix = 0; ix < nx; ++ix)
        for (int iz = 1; iz + 1 < nz; ++iz) {
          if (ix == 0 && (iz == grip_l_iz_ || iz == grip_r_iz_)) continue;
          const float y_env = std::max(pos_[idx(ix, iz - 1)].y, pos_[idx(ix, iz + 1)].y) - 0.64f * dz;
          if (pos_[idx(ix, iz)].y < y_env) pos_[idx(ix, iz)].y = y_env;
          prev_[idx(ix, iz)] = pos_[idx(ix, iz)];
        }
    last_gl_ = gl0; last_gr_ = gr0; last_hand_l_ = hl0; last_hand_r_ = hr0; initialized_ = true;
    step_toward_pose(pose_u0, 0.0f, 1.0f / 10.0f, 60);
    std::fill(vel_.begin(), vel_.end(), V3{0.0f, 0.0f, 0.0f});
  }

  void step_toward_pose(const SupineBedPoseResult& pose, float cover_u,
                        float frame_dt_s = 1.0f / 30.0f, int substeps_ov = 0) {
    using namespace blanket_detail;
    if (!initialized_) return;
    const float prev_u = last_u_;
    last_u_ = sanf(cover_u, 0.0f, 1.0f, last_u_);
    const float du = std::fabs(last_u_ - prev_u);
    const V3 tgt_l = to_v3(pose.palm_left_world_m), tgt_r = to_v3(pose.palm_right_world_m);
    const V3 hl = to_v3(pose.grip_left_world_m), hr = to_v3(pose.grip_right_world_m);
    const V3 beg_l = last_gl_, beg_r = last_gr_;
    const float pull_d = std::max(len3(tgt_l - beg_l), len3(tgt_r - beg_r));
    const int chunks = (du > 0.06f) ? std::clamp(static_cast<int>(std::ceil(du / 0.05f)), 2, 8) : 1;
    const int subs = (substeps_ov > 0) ? substeps_ov
        : std::clamp(std::max({cfg_.substeps_per_frame * chunks, static_cast<int>(std::ceil(pull_d / 0.005f))}), 8, 64);
    const int settle_subs = (substeps_ov > 0) ? 0 : ((last_u_ >= 0.90f || du >= 0.14f) ? 36 : 20);
    const int tot_subs = subs + settle_subs;
    const float step_span_s = sanf(frame_dt_s, 0.002f, 0.12f, 1.0f / 30.0f) * static_cast<float>(chunks);
    const float dt = std::clamp(step_span_s / static_cast<float>(subs), 1.0f / 420.0f, 1.0f / 150.0f);
    const float inv_dt2 = 1.0f / (dt * dt);

    collider_.build(pose.posed_world_skel, bed_, hl, hr);
    const float mat_clr = max_bot_t_ + cfg_.mattress_clearance_m;
    const size_t n = pos_.size(), pin_l = idx(0, grip_l_iz_), pin_r = idx(0, grip_r_iz_);
    auto clr_k = [&](size_t k) noexcept { return 0.36f * thick_[k] + cfg_.skin_clearance_m; };

    for (int sub = 0; sub < tot_subs; ++sub) {
      const bool settling = (sub >= subs) || (substeps_ov > 0);
      const float frac = (sub >= subs) ? 1.0f : (static_cast<float>(sub + 1) / static_cast<float>(subs));
      const V3 gl = lerp3(beg_l, tgt_l, frac), gr = lerp3(beg_r, tgt_r, frac);
      const float grav_y = settling ? -11.8f : -9.81f;
      const float air_k = settling ? 6.2f : std::clamp(cfg_.damping * 230.0f, 1.8f, 6.0f);
      const float damp = std::exp(-air_k * dt);
      for (size_t k = 0u; k < n; ++k) {
        prev_[k] = pos_[k];
        vel_[k] = {vel_[k].x * damp, vel_[k].y * damp + grav_y * dt, vel_[k].z * damp};
        pos_[k] = pos_[k] + vel_[k] * dt;
      }
      pos_[pin_l] = gl; pos_[pin_r] = gr;
      for (size_t k = 0u; k < n; ++k) {
        if (k == pin_l || k == pin_r) continue;
        const V3 dl = pos_[k] - gl; const float ll = len3(dl), ml = lra_l_[k] * 1.024f;
        if (ll > ml && ll > 1e-6f) pos_[k] = gl + dl * (ml / ll);
        const V3 dr = pos_[k] - gr; const float lr = len3(dr), mr = lra_r_[k] * 1.024f;
        if (lr > mr && lr > 1e-6f) pos_[k] = gr + dr * (mr / lr);
      }
      for (int it = 0; it < cfg_.solver_iters; ++it) {
        const bool rev = ((it & 1) != 0); const size_t nc = constraints_.size();
        for (size_t ci = 0u; ci < nc; ++ci) {
          const auto& c = constraints_[rev ? (nc - 1u - ci) : ci];
          const float wi = (c.i == pin_l || c.i == pin_r) ? 0.0f : inv_m_[c.i];
          const float wj = (c.j == pin_l || c.j == pin_r) ? 0.0f : inv_m_[c.j];
          const float ws = wi + wj; if (ws < 1e-12f) continue;
          const V3 d = pos_[c.j] - pos_[c.i]; const float len = len3(d); if (len < 1e-7f) continue;
          const float err = len - c.rl;
          float corr = err / (ws + c.alpha * inv_dt2);
          if (c.struc && err > c.rl * cfg_.max_strain) corr = (len - c.rl * (1.0f + cfg_.max_strain * 0.80f)) / ws;
          const V3 dp = d * (corr / len);
          if (wi > 0.0f) pos_[c.i] = pos_[c.i] + dp * wi;
          if (wj > 0.0f) pos_[c.j] = pos_[c.j] - dp * wj;
        }
        for (size_t k = 0u; k < n; ++k) {
          if (k == pin_l) { pos_[k] = gl; continue; }
          if (k == pin_r) { pos_[k] = gr; continue; }
          const V3 pre = pos_[k]; const float ck = clr_k(k);
          if (collider_.resolve_point(pos_[k], ck, mat_clr)) {
            const V3 disp = pos_[k] - prev_[k], cn = norm3(pos_[k] - pre);
            pos_[k] = pos_[k] - (disp - cn * dot3(disp, cn)) * (cfg_.friction_mu * 0.30f);
            (void)collider_.resolve_point(pos_[k], ck, mat_clr);
          }
        }
      }
      const float inv_dt = 1.0f / dt;
      for (size_t k = 0u; k < n; ++k) {
        V3 v = (pos_[k] - prev_[k]) * inv_dt; const float vl = len3(v);
        if (vl > 2.4f) v = v * (2.4f / vl);
        vel_[k] = v_fin(v) ? v : V3{0.0f, 0.0f, 0.0f};
      }
    }

    // Contact-aware symmetric-XZ yarn-lock strain limiter (zero free-air ratchet, guaranteed < 2.2% woven strain!)
    const size_t nc = constraints_.size();
    std::vector<uint8_t> hit_prev(n, 0u);
    for (int pass = 0; pass < 160; ++pass) {
      const bool rev = ((pass & 1) != 0); bool any_over = false;
      for (size_t ci = 0u; ci < nc; ++ci) {
        const auto& c = constraints_[rev ? (nc - 1u - ci) : ci];
        if (!c.struc) continue;
        const bool pi = (c.i == pin_l || c.i == pin_r), pj = (c.j == pin_l || c.j == pin_r);
        const float wi = pi ? 0.0f : 1.0f, wj = pj ? 0.0f : 1.0f;
        const float ws = wi + wj; if (ws < 1e-6f) continue;
        const V3 d = pos_[c.j] - pos_[c.i]; const float len = len3(d), lim = c.rl * (1.0f + cfg_.max_strain * 0.74f);
        if (len > lim && len > 1e-7f) {
          any_over = true;
          const V3 dp = d * ((len - lim) / (len * ws));
          if (wi > 0.0f && wj > 0.0f) {
            pos_[c.i].x += dp.x * wi; pos_[c.i].z += dp.z * wi;
            pos_[c.j].x -= dp.x * wj; pos_[c.j].z -= dp.z * wj;
            const bool bi = (hit_prev[c.i] != 0u && dp.y < 0.0f), bj = (hit_prev[c.j] != 0u && dp.y > 0.0f);
            if (pass >= 80) {
              if (dp.y >= 0.0f) pos_[c.i].y += dp.y * ws; else pos_[c.j].y -= dp.y * ws;
            } else if (bi && !bj) pos_[c.j].y -= dp.y * ws;
            else if (bj && !bi) pos_[c.i].y += dp.y * ws;
            else { pos_[c.i].y += dp.y * wi; pos_[c.j].y -= dp.y * wj; }
          } else if (wi > 0.0f) {
            pos_[c.i].x += dp.x * wi; pos_[c.i].z += dp.z * wi;
            pos_[c.i].y += (hit_prev[c.i] != 0u && dp.y < 0.0f) ? 0.0f : (dp.y * wi);
          } else if (wj > 0.0f) {
            pos_[c.j].x -= dp.x * wj; pos_[c.j].z -= dp.z * wj;
            pos_[c.j].y -= (hit_prev[c.j] != 0u && dp.y > 0.0f) ? 0.0f : (dp.y * wj);
          }
        }
      }
      for (size_t k = 0u; k < n; ++k) {
        if (k == pin_l) { pos_[k] = tgt_l; hit_prev[k] = 1u; }
        else if (k == pin_r) { pos_[k] = tgt_r; hit_prev[k] = 1u; }
        else hit_prev[k] = collider_.resolve_point(pos_[k], clr_k(k), mat_clr) ? 1u : 0u;
      }
      if (!any_over && pass >= 2) break;
    }
    last_gl_ = tgt_l; last_gr_ = tgt_r; last_hand_l_ = hl; last_hand_r_ = hr;
  }

  [[nodiscard]] anatomy::ProceduralBoneMesh extract_blanket_mesh(BlanketCoverAudit* out_audit = nullptr) const {
    return build_duvet_mesh(out_audit);
  }

  [[nodiscard]] anatomy::ProceduralBoneMesh build_duvet_mesh(BlanketCoverAudit* out_audit = nullptr) const {
    using namespace blanket_detail;
    anatomy::ProceduralBoneMesh mesh{};
    mesh.fma_id = "PHYS:LINEN_DUVET"; mesh.name = "Clothing_LinenDuvetXPBD";
    mesh.material = anatomy::BoneMaterialKind::ClothLayer0Cotton; mesh.hounsfield_units = 115.0f;
    if (!initialized_) return mesh;
    const int nx = cfg_.nx, nz = cfg_.nz; const size_t n = static_cast<size_t>(nx * nz);
    const float dx = cfg_.length_m / static_cast<float>(nx - 1);
    std::vector<V3> nrm(n, V3{0.0f, 1.0f, 0.0f}), t_len(n, V3{1.0f, 0.0f, 0.0f}), t_wid(n, V3{0.0f, 0.0f, 1.0f});
    std::vector<float> curv_ao(n, 236.0f);
    for (int ix = 0; ix < nx; ++ix) {
      const int x0 = std::max(0, ix - 1), x1 = std::min(nx - 1, ix + 1);
      for (int iz = 0; iz < nz; ++iz) {
        const int z0 = std::max(0, iz - 1), z1 = std::min(nz - 1, iz + 1);
        const size_t k = idx(ix, iz);
        const V3 tl = norm3(pos_[idx(x1, iz)] - pos_[idx(x0, iz)]);
        const V3 tw = norm3(pos_[idx(ix, z1)] - pos_[idx(ix, z0)]);
        V3 nn = norm3(cross3(tw, tl));
        if (ix <= 5 && nn.y < 0.45f) nn = norm3({nn.x * 0.55f, std::max(0.65f, nn.y + 0.45f), nn.z * 0.55f});
        t_len[k] = tl; t_wid[k] = tw; nrm[k] = nn;
        const V3 avg = (pos_[idx(x0, iz)] + pos_[idx(x1, iz)] + pos_[idx(ix, z0)] + pos_[idx(ix, z1)]) * 0.25f;
        curv_ao[k] = std::clamp(238.0f + dot3(pos_[k] - avg, nrm[k]) * 2100.0f, 198.0f, 248.0f);
      }
    }

    auto build_perim = [](int gx, int gz) {
      std::vector<std::pair<int, int>> per; per.reserve(static_cast<size_t>(2 * (gx + gz - 2)));
      for (int iz = 0; iz < gz - 1; ++iz) per.push_back({0, iz});
      for (int ix = 0; ix < gx - 1; ++ix) per.push_back({ix, gz - 1});
      for (int iz = gz - 1; iz > 0; --iz) per.push_back({gx - 1, iz});
      for (int ix = gx - 1; ix > 0; --ix) per.push_back({ix, 0});
      return per;
    };
    auto eval_pinch = [&](const V3& p, const V3& tl, const V3& tw) noexcept -> std::pair<float, float> {
      const float sig = std::clamp(cfg_.pinch_radius_m, 0.070f, 0.090f), inv_2s2 = 0.5f / (sig * sig);
      float g_sum = 0.0f, comp = 0.0f;
      const std::array<V3, 2> hs{last_hand_l_, last_hand_r_};
      const std::array<float, 2> ph0{0.35f, 1.42f}, ph1{1.18f, 2.65f};
      for (int s = 0; s < 2; ++s) {
        const V3 d = p - hs[static_cast<size_t>(s)];
        const float du = dot3(d, tl), dv = dot3(d, tw), r = std::hypot(du, dv);
        if (r > sig * 3.1f) continue;
        comp = std::max(comp, std::exp(-0.5f * (r * r) / (0.036f * 0.036f)));
        const float env = std::exp(-r * r * inv_2s2) * smoothstep01(0.022f, 0.046f, r);
        const float dir_w = 0.36f + 0.64f * smoothstep01(-0.015f, 0.055f, du);
        const float th = std::atan2(dv, du);
        const float fan = 0.58f * std::sin(5.0f * th + ph0[static_cast<size_t>(s)]) +
                          0.42f * std::sin(9.0f * th + ph1[static_cast<size_t>(s)] + 13.0f * r);
        g_sum += cfg_.pinch_amp_m * env * dir_w * fan;
      }
      return {g_sum, comp};
    };

    // Shell A: Plush 5x6 box-stitch quilted goose-down duvet (18..28 mm loft + 3-ring rounded perimeter piping)
    std::vector<V3> top_a(n), bot_a(n);
    std::vector<float> u_top_a(n), v_top_a(n), u_bot_a(n);
    std::vector<uint8_t> ao_top_a(n), ao_bot_a(n);
    const float cuff_len_m = std::clamp(cfg_.cuff_fold_len_m, 0.10f, 0.14f);
    for (int ix = 0; ix < nx; ++ix) {
      const float fu = static_cast<float>(ix) / static_cast<float>(nx - 1), arc_x = static_cast<float>(ix) * dx;
      const float cuff_taper = 0.78f + 0.22f * smoothstep01(0.0f, cuff_len_m, arc_x);
      for (int iz = 0; iz < nz; ++iz) {
        const float fv = static_cast<float>(iz) / static_cast<float>(nz - 1);
        const size_t k = idx(ix, iz);
        const BaffleSample bf = eval_baffle(fu, fv);
        const auto [gather_m, comp] = eval_pinch(pos_[k], t_len[k], t_wid[k]);
        const float comp_use = (arc_x < cuff_len_m + 0.055f) ? comp : 0.0f;
        const float t_eff = bf.thick_m * cuff_taper * (1.0f - 0.38f * comp_use);
        const float t_des = std::clamp(t_eff + bf.crease_m * cuff_taper + 0.58f * gather_m,
                                       (arc_x > cuff_len_m + 0.025f) ? 0.0162f : 0.0090f, 0.0288f);
        const float ht_bot = 0.38f * t_eff;
        V3 pb = pos_[k] - nrm[k] * ht_bot;
        (void)collider_.resolve_point(pb, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
        V3 pt = pb + nrm[k] * t_des;
        (void)collider_.resolve_point(pt, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
        // Keep top/bottom coupled at exact physical baffle thickness even on vertical skirts/drapery folds
        const V3 sep_v = pt - pb;
        const float sep_l = len3(sep_v);
        if (sep_l > t_des + 0.0015f && sep_l > 1e-6f) {
          pb = pt - sep_v * (t_des / sep_l);
          (void)collider_.resolve_point(pb, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
          if (len3(pt - pb) > t_des + 0.0020f) {
            pt = pb + norm3(pt - pb) * t_des;
            (void)collider_.resolve_point(pt, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
          }
        }
        const float hby = (arc_x < cuff_len_m + 0.065f) ? collider_.sample_hand_bot_y(pt.x, pt.z) : 1e9f;
        if (hby < 1e6f && pt.y > hby - 0.0056f) {
          pt.y = std::min(pt.y, std::max(pb.y + 0.0050f, hby - 0.0056f));
          (void)collider_.resolve_point(pt, cfg_.skin_clearance_m, cfg_.mattress_clearance_m, /*use_dilated=*/false);
        }
        top_a[k] = pt; bot_a[k] = pb;
        const float sf_w = clamp01(0.70f * bf.seam_f + 0.30f * bf.corner_f);
        u_top_a[k] = cfg_.body_u_tag + (cfg_.seam_u_tag - cfg_.body_u_tag) * sf_w;
        v_top_a[k] = fu;
        u_bot_a[k] = cfg_.body_u_tag - 0.08f;  // Tonal warm flax underside (strictly < 0.56 -> zero pink)
        const float g_ao = std::clamp(gather_m * 3200.0f, -20.0f, 10.0f);
        const float ao_t = curv_ao[k] - 56.0f * bf.seam_f - 22.0f * bf.corner_f + 12.0f * bf.dome + g_ao;
        ao_top_a[k] = static_cast<uint8_t>(std::lround(std::clamp(ao_t, 152.0f, 248.0f)));
        ao_bot_a[k] = static_cast<uint8_t>(std::lround(std::clamp(curv_ao[k] - 20.0f, 160.0f, 232.0f)));
      }
    }

    // Shell B: Turned-Over Crisp White Scandinavian Linen Top Cuff Fold (12.5 cm reveal, closed watertight shell!)
    constexpr int kCuffRows = 11;
    const size_t n_cuff = static_cast<size_t>(kCuffRows * nz);
    const float fx_max = std::clamp(cuff_len_m / std::max(1e-4f, dx), 1.5f, static_cast<float>(nx - 2));
    std::vector<V3> top_b(n_cuff), bot_b(n_cuff), nrm_b(n_cuff);
    std::vector<float> u_top_b(n_cuff, cfg_.cuff_u_tag), v_top_b(n_cuff, 0.0f), u_bot_b(n_cuff, cfg_.cuff_u_tag);
    std::vector<uint8_t> ao_top_b(n_cuff, 244u), ao_bot_b(n_cuff, 212u);
    auto b_idx = [&](int cr, int iz) noexcept -> size_t { return static_cast<size_t>(cr * nz + iz); };
    for (int cr = 0; cr < kCuffRows; ++cr) {
      const float sc = static_cast<float>(cr) / static_cast<float>(kCuffRows - 1);
      const float fx = sc * fx_max;
      const int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 2), ix1 = ix0 + 1;
      const float ft = std::clamp(fx - static_cast<float>(ix0), 0.0f, 1.0f);
      const float front_wrap = 0.0168f * (1.0f - sc) * (1.0f - sc);
      for (int iz = 0; iz < nz; ++iz) {
        const float fv = static_cast<float>(iz) / static_cast<float>(nz - 1);
        const size_t k0 = idx(ix0, iz), k1 = idx(ix1, iz), kb = b_idx(cr, iz);
        const V3 a_top = lerp3(top_a[k0], top_a[k1], ft);
        const V3 nb = norm3(lerp3(nrm[k0], nrm[k1], ft));
        const V3 tl = norm3(lerp3(t_len[k0], t_len[k1], ft));
        const V3 tw = norm3(lerp3(t_wid[k0], t_wid[k1], ft));
        const float side_out = (iz == 0) ? -0.0022f : ((iz == nz - 1) ? 0.0022f : 0.0f);
        const V3 base_p = a_top - tl * front_wrap + tw * side_out;
        const auto [gather_m, comp] = eval_pinch(base_p, tl, tw);
        const float wave = 0.0015f * std::sin(fv * 7.0f * kPi + 0.4f) * std::sin(sc * kPi);
        const float c_th = cfg_.cuff_fold_thick_m * (0.86f + 0.14f * std::sin(sc * kPi)) * (1.0f - 0.36f * comp);
        V3 pb = base_p + nb * 0.0012f;
        V3 pt = pb + nb * std::max(0.0024f, c_th + 0.52f * gather_m + wave);
        (void)collider_.resolve_point(pb, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
        (void)collider_.resolve_point(pt, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
        // Exact cone-weighted hand-underside plush yield (zero grid dilation -> snug ~2.0 mm palm contact & 0 hand pokes!)
        float h_cap = 1e9f;
        auto tighten_hcap = [&](const std::vector<V3>& hpts) {
          for (const V3& hp : hpts) {
            const float r2 = (pt.x - hp.x) * (pt.x - hp.x) + (pt.z - hp.z) * (pt.z - hp.z);
            if (r2 < 0.032f * 0.032f) {
              const float r = std::sqrt(r2);
              h_cap = std::min(h_cap, hp.y + 0.30f * std::max(0.0f, r - 0.009f));
            }
          }
        };
        tighten_hcap(collider_.hand_l_pts());
        tighten_hcap(collider_.hand_r_pts());
        if (h_cap < 1e6f) {
          if (pt.y < h_cap - 0.0024f && pt.y > h_cap - 0.0180f) {
            const float lift = std::min(0.0075f, (h_cap - 0.0018f) - pt.y);
            pt.y += lift;
          }
          if (pt.y > h_cap - 0.0020f) {
            const float tgt_top = h_cap - 0.0020f;
            const float shift = pt.y - tgt_top;
            pt.y = tgt_top;
            pb.y = std::min(pb.y, tgt_top - 0.0020f);
            if (shift > 0.0f) {
              (void)collider_.resolve_point(pb, cfg_.skin_clearance_m, cfg_.mattress_clearance_m, /*use_dilated=*/false);
              (void)collider_.resolve_point(pt, cfg_.skin_clearance_m, cfg_.mattress_clearance_m, /*use_dilated=*/false);
            }
          }
        }
        if (pt.y < pb.y + 0.0016f) pb.y = pt.y - 0.0016f;
        (void)collider_.resolve_point(pb, cfg_.skin_clearance_m, cfg_.mattress_clearance_m, /*use_dilated=*/(h_cap >= 1e6f));
        top_b[kb] = pt; bot_b[kb] = pb; nrm_b[kb] = nb; v_top_b[kb] = sc;
        const float g_ao = std::clamp(gather_m * 4200.0f, -26.0f, 8.0f);
        const float hem_ao = (cr == kCuffRows - 1) ? -14.0f : ((cr == 0) ? 4.0f : 0.0f);
        ao_top_b[kb] = static_cast<uint8_t>(std::lround(std::clamp(242.0f + g_ao + hem_ao, 178.0f, 248.0f)));
        ao_bot_b[kb] = static_cast<uint8_t>(std::lround(std::clamp(206.0f + 0.5f * g_ao, 172.0f, 224.0f)));
      }
    }
    // Exact 2-pass barycentric triangle yield: eliminates any residual 1..4 vertex hand-through-cuff poke!
    auto yield_cuff_tris = [&](const std::vector<V3>& hpts) {
      auto bary_y = [](const V3& p, const V3& a, const V3& b, const V3& c, float& out_y) noexcept -> bool {
        const float v0x = b.x - a.x, v0z = b.z - a.z, v1x = c.x - a.x, v1z = c.z - a.z;
        const float det = v0x * v1z - v1x * v0z;
        if (std::fabs(det) < 1e-10f) return false;
        const float px = p.x - a.x, pz = p.z - a.z, inv = 1.0f / det;
        const float bu = (px * v1z - v1x * pz) * inv, bv = (v0x * pz - px * v0z) * inv;
        if (bu < -0.015f || bv < -0.015f || bu + bv > 1.015f) return false;
        out_y = a.y + (b.y - a.y) * bu + (c.y - a.y) * bv;
        return true;
      };
      for (int pass = 0; pass < 24; ++pass) {
        bool any_hit = false;
        for (const V3& hp : hpts) {
          for (int cr = 0; cr + 1 < kCuffRows; ++cr)
            for (int iz = 0; iz + 1 < nz; ++iz) {
              const size_t ia = b_idx(cr, iz), ib = b_idx(cr + 1, iz), ic = b_idx(cr + 1, iz + 1), id = b_idx(cr, iz + 1);
              auto chk_tri = [&](size_t i0, size_t i1, size_t i2) {
                float ty_t = -1e9f;
                if (!bary_y(hp, top_b[i0], top_b[i1], top_b[i2], ty_t)) return;
                if (ty_t <= hp.y) return;
                any_hit = true;
                const float pen = (ty_t - (hp.y - 0.0008f)) * 1.15f;
                for (size_t vi : {i0, i1, i2}) {
                  top_b[vi].y -= pen;
                  bot_b[vi].y = std::min(bot_b[vi].y, top_b[vi].y - 0.0014f);
                  (void)collider_.resolve_point(bot_b[vi], 0.0020f, cfg_.mattress_clearance_m, false);
                  (void)collider_.resolve_point(top_b[vi], 0.0024f, cfg_.mattress_clearance_m, false);
                }
              };
              chk_tri(ia, id, ic);
              chk_tri(ia, ic, ib);
            }
        }
        if (!any_hit) break;
      }
    };
    yield_cuff_tris(collider_.hand_l_pts());
    yield_cuff_tris(collider_.hand_r_pts());

    // Emit closed watertight manifold shell with 3-ring rounded rolled-piping perimeter
    const auto per_a = build_perim(nx, nz), per_b = build_perim(kCuffRows, nz);
    const size_t total_v = (2u * n + 3u * per_a.size()) + (2u * n_cuff + 3u * per_b.size());
    mesh.positions.reserve(total_v * 3u); mesh.normals.reserve(total_v * 3u);
    mesh.vertex_material.reserve(total_v); mesh.vertex_uv.reserve(total_v * 2u); mesh.vertex_ao.reserve(total_v);
    mesh.indices.reserve(static_cast<size_t>((nx - 1) * (nz - 1) * 12 + (kCuffRows - 1) * (nz - 1) * 12) +
                         (per_a.size() + per_b.size()) * 24u);

    auto push_v = [&](const V3& p, const V3& wn, float u, float v, uint8_t ao) -> uint32_t {
      const uint32_t id = static_cast<uint32_t>(mesh.positions.size() / 3u);
      mesh.positions.insert(mesh.positions.end(), {p.x, p.y, p.z});
      mesh.normals.insert(mesh.normals.end(), {wn.x, wn.y, wn.z});
      mesh.vertex_material.push_back(bs::scene::apartment_mat::kLinenFabric);
      mesh.vertex_uv.insert(mesh.vertex_uv.end(), {u, v});
      mesh.vertex_ao.push_back(ao);
      return id;
    };
    auto append_shell = [&](int gx, int gz, const std::vector<V3>& tp, const std::vector<V3>& bp,
                            const std::vector<V3>& ns, const std::vector<float>& ut, const std::vector<float>& vt,
                            const std::vector<float>& ub, const std::vector<uint8_t>& aot,
                            const std::vector<uint8_t>& aob, const std::vector<std::pair<int, int>>& per,
                            float pipe_u, float welt_m) -> size_t {
      const size_t v0 = mesh.positions.size() / 3u, gn = static_cast<size_t>(gx * gz), np = per.size();
      auto gi = [&](int r, int c) noexcept -> size_t { return static_cast<size_t>(r * gz + c); };
      for (size_t k = 0u; k < gn; ++k) (void)push_v(tp[k], ns[k], ut[k], vt[k], aot[k]);
      for (size_t k = 0u; k < gn; ++k) (void)push_v(bp[k], ns[k] * -1.0f, ub[k], vt[k], aob[k]);
      std::vector<uint32_t> r1(np), r2(np), r3(np);
      for (size_t pi = 0u; pi < np; ++pi) {
        const auto [ix, iz] = per[pi]; const size_t k = gi(ix, iz);
        const int ix_in = (ix == 0) ? 1 : ((ix == gx - 1) ? gx - 2 : ix);
        const int iz_in = (iz == 0) ? 1 : ((iz == gz - 1) ? gz - 2 : iz);
        const V3 mid = (tp[k] + bp[k]) * 0.5f, mid_in = (tp[gi(ix_in, iz_in)] + bp[gi(ix_in, iz_in)]) * 0.5f;
        const V3 eo = norm3(mid - mid_in), up_n = ns[k];
        const float ht = std::max(0.0025f, 0.5f * len3(tp[k] - bp[k]));
        auto mk = [&](float c_out, float c_up, float extra, uint8_t ao_r, float u_r) -> uint32_t {
          V3 q = mid + eo * (ht * c_out + extra) + up_n * (ht * c_up);
          const float hby = collider_.sample_hand_bot_y(q.x, q.z);
          if (hby < 1e6f && q.y > hby - 0.0014f) q.y = std::max(bp[k].y, hby - 0.0014f);
          (void)collider_.resolve_point(q, cfg_.skin_clearance_m, cfg_.mattress_clearance_m);
          return push_v(q, norm3(eo * c_out + up_n * c_up), u_r, 0.5f, ao_r);
        };
        r1[pi] = mk(0.76f, 0.62f, 0.0f, 232u, ut[k]);
        r2[pi] = mk(1.00f, 0.00f, welt_m, 218u, pipe_u);  // Sewn perimeter piping cord welt
        r3[pi] = mk(0.76f, -0.62f, 0.0f, 206u, ub[k]);
      }
      const uint32_t base = static_cast<uint32_t>(v0), off = static_cast<uint32_t>(gn);
      for (int ix = 0; ix + 1 < gx; ++ix)
        for (int iz = 0; iz + 1 < gz; ++iz) {
          const uint32_t a = base + static_cast<uint32_t>(gi(ix, iz));
          const uint32_t b = base + static_cast<uint32_t>(gi(ix + 1, iz));
          const uint32_t c = base + static_cast<uint32_t>(gi(ix + 1, iz + 1));
          const uint32_t d = base + static_cast<uint32_t>(gi(ix, iz + 1));
          mesh.indices.insert(mesh.indices.end(), {a, d, c, a, c, b, off + a, off + c, off + d, off + a, off + b, off + c});
        }
      for (size_t pi = 0u; pi < np; ++pi) {
        const size_t pn = (pi + 1u) % np;
        const uint32_t t0 = base + static_cast<uint32_t>(gi(per[pi].first, per[pi].second));
        const uint32_t t1 = base + static_cast<uint32_t>(gi(per[pn].first, per[pn].second));
        const uint32_t b0 = off + t0, b1 = off + t1;
        auto band = [&](uint32_t u0, uint32_t u1, uint32_t l0, uint32_t l1) {
          mesh.indices.insert(mesh.indices.end(), {u0, l0, l1, u0, l1, u1});
        };
        band(t0, t1, r1[pi], r1[pn]);
        band(r1[pi], r1[pn], r2[pi], r2[pn]);
        band(r2[pi], r2[pn], r3[pi], r3[pn]);
        band(r3[pi], r3[pn], b0, b1);
      }
      return v0;
    };

    (void)append_shell(nx, nz, top_a, bot_a, nrm, u_top_a, v_top_a, u_bot_a, ao_top_a, ao_bot_a, per_a, cfg_.seam_u_tag, 0.0022f);
    const size_t v_cuff0 = append_shell(kCuffRows, nz, top_b, bot_b, nrm_b, u_top_b, v_top_b, u_bot_b, ao_top_b, ao_bot_b, per_b, cfg_.cuff_u_tag, 0.0014f);

    const size_t nv_tot = mesh.positions.size() / 3u;
    std::vector<V3> nacc(nv_tot, V3{0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < mesh.indices.size(); t += 3u) {
      const uint32_t ia = mesh.indices[t], ib = mesh.indices[t + 1u], ic = mesh.indices[t + 2u];
      const V3 a = get_v3(mesh.positions, ia), cr = cross3(get_v3(mesh.positions, ib) - a, get_v3(mesh.positions, ic) - a);
      nacc[ia] = nacc[ia] + cr; nacc[ib] = nacc[ib] + cr; nacc[ic] = nacc[ic] + cr;
    }
    for (size_t v = 0u; v < nv_tot; ++v) put_v3(mesh.normals, v, norm3(nacc[v]));
    if (out_audit != nullptr) *out_audit = audit_duvet_mesh(mesh, v_cuff0, kCuffRows);
    return mesh;
  }

  [[nodiscard]] BlanketCoverAudit audit_duvet_mesh(
      const anatomy::ProceduralBoneMesh& mesh, size_t v_cuff0 = 0u, int cuff_rows = 11) const {
    using namespace blanket_detail;
    BlanketCoverAudit a{}; a.cover_u = last_u_; a.duvet_width_m = cfg_.width_m; a.duvet_length_m = cfg_.length_m;
    if (!initialized_) return a;
    const int nx = cfg_.nx, nz = cfg_.nz; const size_t n = static_cast<size_t>(nx * nz);
    const V3& cm = pos_[idx(0, nz / 2)]; a.cuff_center_x_m = cm.x; a.cuff_center_y_m = cm.y;
    a.left_grip_err_mm = len3(pos_[idx(0, grip_l_iz_)] - last_gl_) * 1000.0f;
    a.right_grip_err_mm = len3(pos_[idx(0, grip_r_iz_)] - last_gr_) * 1000.0f;
    float max_yb = bed_.mattress_top_y, min_ey = 1e9f;
    for (int ix = 0; ix < nx; ++ix)
      for (int iz = 0; iz < nz; ++iz) {
        const V3& p = pos_[idx(ix, iz)];
        if (std::fabs(p.z - bed_.body_center_z) < 0.28f && p.x > 0.65f && p.x < 2.15f)
          max_yb = std::max(max_yb, p.y + 0.62f * thick_[idx(ix, iz)]);
        if (iz == 0 || iz == nz - 1 || ix == nx - 1) min_ey = std::min(min_ey, p.y);
      }
    a.max_body_tent_relief_m = std::max(0.0f, max_yb - bed_.mattress_top_y);
    a.min_side_edge_y_m = (min_ey < 1e6f) ? min_ey : bed_.mattress_top_y;
    float ms = 0.0f;
    for (const auto& c : constraints_)
      if (c.struc && c.rl > 1e-6f) ms = std::max(ms, std::max(0.0f, (len3(pos_[c.j] - pos_[c.i]) - c.rl) / c.rl));
    a.max_edge_strain_pct = ms * 100.0f;

    const size_t nv = mesh.positions.size() / 3u;
    if (nv >= 2u * n) {
      float mn_t = 1e9f, mx_t = 0.0f, sum_t = 0.0f; size_t cnt_t = 0u;
      for (int ix = std::max(7, nx / 8); ix + 3 < nx; ++ix)
        for (int iz = 3; iz + 3 < nz; ++iz) {
          const size_t k = idx(ix, iz);
          const float th_mm = len3(get_v3(mesh.positions, k) - get_v3(mesh.positions, n + k)) * 1000.0f;
          mn_t = std::min(mn_t, th_mm); mx_t = std::max(mx_t, th_mm); sum_t += th_mm; ++cnt_t;
        }
      if (cnt_t > 0u) {
        a.min_baffle_thick_mm = mn_t; a.max_baffle_thick_mm = mx_t;
        a.mean_baffle_thick_mm = sum_t / static_cast<float>(cnt_t);
      }
      // Quantify gravitational body conformance: waist hollow, inter-leg valley, lateral mattress fall & shin slope
      float bust_pk = -1e9f, waist_lo = 1e9f, thigh_pk = -1e9f, shin_lo = 1e9f;
      float lat_sum = 0.0f, leg_dip_sum = 0.0f; size_t lat_cnt = 0u, leg_slices = 0u;
      for (size_t k = 0u; k < n; ++k) {
        const V3 p = get_v3(mesh.positions, k);
        const float h = p.y - bed_.mattress_top_y, az = std::fabs(p.z - bed_.body_center_z);
        if (p.x >= 0.90f && p.x <= 1.07f && az < 0.14f) bust_pk = std::max(bust_pk, h);
        if (p.x >= 1.12f && p.x <= 1.28f && az < 0.12f) waist_lo = std::min(waist_lo, h);
        if (p.x >= 1.44f && p.x <= 1.72f && az < 0.18f) thigh_pk = std::max(thigh_pk, h);
        if (p.x >= 1.88f && p.x <= 2.08f && az < 0.16f) shin_lo = std::min(shin_lo, h);
        if (p.x >= 1.12f && p.x <= 1.76f && az >= 0.34f && az <= 0.48f) { lat_sum += h; ++lat_cnt; }
      }
      for (float xs = 1.48f; xs <= 1.74f; xs += 0.04f) {
        float lpk = -1e9f, rpk = -1e9f, mid = 1e9f;
        for (size_t k = 0u; k < n; ++k) {
          const V3 p = get_v3(mesh.positions, k);
          if (std::fabs(p.x - xs) > 0.025f) continue;
          const float h = p.y - bed_.mattress_top_y, dz = p.z - bed_.body_center_z;
          if (dz < -0.055f && dz > -0.175f) lpk = std::max(lpk, h);
          else if (dz > 0.055f && dz < 0.175f) rpk = std::max(rpk, h);
          else if (std::fabs(dz) < 0.038f) mid = std::min(mid, h);
        }
        if (lpk > 0.05f && rpk > 0.05f && mid < 1e5f) { leg_dip_sum += (0.5f * (lpk + rpk) - mid); ++leg_slices; }
      }
      if (bust_pk > 0.05f && thigh_pk > 0.05f && waist_lo < 1e5f)
        a.waist_dip_cm = std::max(0.0f, (0.5f * (bust_pk + thigh_pk) - waist_lo) * 100.0f);
      if (leg_slices > 0u) a.inter_leg_dip_cm = (leg_dip_sum / static_cast<float>(leg_slices)) * 100.0f;
      if (lat_cnt > 0u) a.lateral_mattress_h_cm = (lat_sum / static_cast<float>(lat_cnt)) * 100.0f;
      if (thigh_pk > 0.05f && shin_lo < 1e5f) a.foot_slope_drop_cm = std::max(0.0f, (thigh_pk - shin_lo) * 100.0f);
    }
    const size_t n_cuff = static_cast<size_t>(cuff_rows * nz);
    if (v_cuff0 > 0u && v_cuff0 + n_cuff <= nv && cuff_rows >= 2) {
      float arc_sum = 0.0f; size_t arc_cnt = 0u;
      for (int iz = nz / 4; iz <= (3 * nz) / 4; ++iz) {
        float arc = 0.0f;
        for (int cr = 0; cr + 1 < cuff_rows; ++cr) {
          const V3 p0 = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>(cr * nz + iz));
          const V3 p1 = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>((cr + 1) * nz + iz));
          arc += len3(p1 - p0);
        }
        arc_sum += arc; ++arc_cnt;
      }
      if (arc_cnt > 0u) a.cuff_fold_width_cm = (arc_sum / static_cast<float>(arc_cnt)) * 100.0f;

      // Exact point-to-triangle hand-to-duvet-cuff surface distance (zero grid-discretization bias!)
      auto min_hand_cuff_mm = [&](const std::vector<V3>& hpts) -> float {
        if (hpts.empty()) return 0.0f;
        float best_d2 = 1e9f;
        for (int cr = 0; cr + 1 < cuff_rows; ++cr)
          for (int iz = 0; iz + 1 < nz; ++iz) {
            const size_t ia = v_cuff0 + static_cast<size_t>(cr * nz + iz);
            const size_t ib = v_cuff0 + static_cast<size_t>((cr + 1) * nz + iz);
            const size_t ic = v_cuff0 + static_cast<size_t>((cr + 1) * nz + iz + 1);
            const size_t id = v_cuff0 + static_cast<size_t>(cr * nz + iz + 1);
            const V3 pa = get_v3(mesh.positions, ia), pb = get_v3(mesh.positions, ib);
            const V3 pc = get_v3(mesh.positions, ic), pd = get_v3(mesh.positions, id);
            const float xlo = std::min({pa.x, pb.x, pc.x, pd.x}) - 0.04f, xhi = std::max({pa.x, pb.x, pc.x, pd.x}) + 0.04f;
            const float zlo = std::min({pa.z, pb.z, pc.z, pd.z}) - 0.04f, zhi = std::max({pa.z, pb.z, pc.z, pd.z}) + 0.04f;
            for (const V3& hp : hpts) {
              if (hp.x < xlo || hp.x > xhi || hp.z < zlo || hp.z > zhi) continue;
              const V3 q1 = closest_pt_tri(hp, pa, pd, pc), q2 = closest_pt_tri(hp, pa, pc, pb);
              best_d2 = std::min({best_d2, dot3(hp - q1, hp - q1), dot3(hp - q2, hp - q2)});
            }
          }
        return (best_d2 < 1e8f) ? (std::sqrt(best_d2) * 1000.0f) : 999.0f;
      };
      a.left_hand_cuff_dist_mm = min_hand_cuff_mm(collider_.hand_l_pts());
      a.right_hand_cuff_dist_mm = min_hand_cuff_mm(collider_.hand_r_pts());
    }

    // Check every exported duvet+cuff vertex against skin, mattress, pillows, and NaN/Inf
    float min_c = 1.0f;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p = get_v3(mesh.positions, i);
      if (!v_fin(p)) { ++a.non_finite_count; continue; }
      const float clr = collider_.query_clearance_m(p, 0.045f);
      min_c = std::min(min_c, clr); if (clr < 0.0f) ++a.skin_poke_count;
      if (collider_.is_inside_mattress(p)) ++a.mattress_poke_count;
      if (collider_.is_inside_pillow(p)) ++a.pillow_poke_count;
    }
    a.min_skin_clearance_mm = min_c * 1000.0f;

    // Verify ZERO hand-through-duvet poke-through using exact barycentric cuff-top triangle height under each hand vertex
    auto audit_hand_poke = [&](const std::vector<V3>& hpts) {
      if (hpts.empty() || v_cuff0 == 0u || cuff_rows < 2) return;
      auto eval_tri_y = [](const V3& p, const V3& a, const V3& b, const V3& c, float& out_y) noexcept -> bool {
        const float v0x = b.x - a.x, v0z = b.z - a.z, v1x = c.x - a.x, v1z = c.z - a.z;
        const float det = v0x * v1z - v1x * v0z;
        if (std::fabs(det) < 1e-10f) return false;
        const float px = p.x - a.x, pz = p.z - a.z, inv = 1.0f / det;
        const float u = (px * v1z - v1x * pz) * inv, v = (v0x * pz - px * v0z) * inv;
        if (u < -0.01f || v < -0.01f || u + v > 1.01f) return false;
        out_y = a.y + (b.y - a.y) * u + (c.y - a.y) * v;
        return true;
      };
      for (const V3& hp : hpts) {
        float top_y = -1e9f;
        for (int cr = 0; cr + 1 < cuff_rows; ++cr)
          for (int iz = 0; iz + 1 < nz; ++iz) {
            const V3 pa = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>(cr * nz + iz));
            const V3 pb = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>((cr + 1) * nz + iz));
            const V3 pc = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>((cr + 1) * nz + iz + 1));
            const V3 pd = get_v3(mesh.positions, v_cuff0 + static_cast<size_t>(cr * nz + iz + 1));
            if (hp.x < std::min({pa.x, pb.x, pc.x, pd.x}) - 0.002f || hp.x > std::max({pa.x, pb.x, pc.x, pd.x}) + 0.002f ||
                hp.z < std::min({pa.z, pb.z, pc.z, pd.z}) - 0.002f || hp.z > std::max({pa.z, pb.z, pc.z, pd.z}) + 0.002f) continue;
            float ty_tri = -1e9f;
            if (eval_tri_y(hp, pa, pd, pc, ty_tri)) top_y = std::max(top_y, ty_tri);
            if (eval_tri_y(hp, pa, pc, pb, ty_tri)) top_y = std::max(top_y, ty_tri);
          }
        if (top_y > -1e6f && hp.y < top_y - 0.0015f) ++a.hand_poke_count;
      }
    };
    audit_hand_poke(collider_.hand_l_pts());
    audit_hand_poke(collider_.hand_r_pts());

    std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(mesh.indices.size());
    for (size_t t = 0u; t + 2u < mesh.indices.size(); t += 3u) {
      const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1u], i2 = mesh.indices[t + 2u];
      ++ec[edge_key(i0, i1)]; ++ec[edge_key(i1, i2)]; ++ec[edge_key(i2, i0)];
    }
    for (const auto& kv : ec) { if (kv.second == 1u) ++a.open_edges; else if (kv.second > 2u) ++a.non_manifold_edges; }
    return a;
  }

 private:
  [[nodiscard]] BaffleSample eval_baffle(float fu, float fv) const noexcept {
    using namespace blanket_detail;
    BaffleSample s{};
    const float bu = fu * static_cast<float>(cfg_.baffle_count_x);
    const float bv = fv * static_cast<float>(cfg_.baffle_count_z);
    const float su = std::fabs(std::sin(bu * kPi)), sv = std::fabs(std::sin(bv * kPi));
    s.dome = std::pow(su * sv, 0.35f);
    const float seam_u = std::exp(-std::pow(su / 0.135f, 2.0f));
    const float seam_v = std::exp(-std::pow(sv / 0.135f, 2.0f));
    s.seam_f = std::max(seam_u, seam_v);
    s.corner_f = seam_u * seam_v;
    s.et = smoothstep01(0.0f, 0.032f, std::min({fu, 1.0f - fu, fv, 1.0f - fv}));
    const float asym = 1.0f + 0.055f * std::sin(std::floor(bu) * 2.3f + std::floor(bv) * 3.7f);
    const float puck_x = seam_u * (1.0f - 0.5f * seam_v) *
                         (0.65f * std::sin(bv * 10.0f * kPi + 0.7f * std::floor(bu + 0.5f)) +
                          0.35f * std::sin(bv * 18.0f * kPi + 1.9f));
    const float puck_z = seam_v * (1.0f - 0.5f * seam_u) *
                         (0.65f * std::sin(bu * 10.0f * kPi + 1.3f * std::floor(bv + 0.5f)) +
                          0.35f * std::sin(bu * 18.0f * kPi + 2.4f));
    s.crease_m = 0.00135f * (puck_x + puck_z) * s.et;
    const float raw = cfg_.quilt_base_thick_m + cfg_.quilt_puff_amp_m * s.dome * asym - 0.0006f * s.corner_f * s.et;
    s.thick_m = std::clamp(raw, 0.0180f, 0.0278f) * (0.92f + 0.08f * s.et);
    return s;
  }

  [[nodiscard]] size_t idx(int ix, int iz) const noexcept { return static_cast<size_t>(ix * cfg_.nz + iz); }
  BlanketCoverConfig cfg_{}; BedroomBedSpec bed_{}; LiveBodySurfaceCollider collider_{};
  std::vector<blanket_detail::V3> pos_, prev_, vel_;
  std::vector<float> inv_m_, thick_, lra_l_, lra_r_;
  std::vector<DistC> constraints_;
  blanket_detail::V3 last_gl_{1.34f, 0.67f, 5.80f}, last_gr_{1.34f, 0.67f, 6.20f};
  blanket_detail::V3 last_hand_l_{1.34f, 0.68f, 5.80f}, last_hand_r_{1.34f, 0.68f, 6.20f};
  float max_bot_t_ = 0.0128f, last_u_ = 0.0f;
  int grip_l_iz_ = 18, grip_r_iz_ = 31;
  bool initialized_ = false;
};

}  // namespace bs::physics
