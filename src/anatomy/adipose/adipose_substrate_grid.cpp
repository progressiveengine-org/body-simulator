// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 12 mm 3D spatial-hash grid indexing 100% of the live underlying muscles, ligaments, bones and
 * organs. Provides the normal-guided cylindrical probes and anterior-surface queries that make
 * every fascia and adipose envelope conform to whatever substrate is currently attached.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// Live substrate spatial-hash grid: spatial keys, joint masks and grid construction.
// ---------------------------------------------------------------------------------------------
int64_t LiveSubstrateGrid::cell_key(int ix, int iy, int iz) noexcept {
  return (static_cast<int64_t>(ix) * 73856093LL) ^
         (static_cast<int64_t>(iy) * 19349663LL) ^
         (static_cast<int64_t>(iz) * 83492791LL);
}

uint32_t LiveSubstrateGrid::region_joint_mask(uint8_t part_region) noexcept {
  auto b = [](RigJointId j) -> uint32_t { return 1u << static_cast<uint8_t>(j); };
  switch (part_region) {
    case 1u:  // Left Arm
      return b(RigJointId::ShoulderL) | b(RigJointId::UpperArmL) | b(RigJointId::ForearmL) | b(RigJointId::HandL);
    case 2u:  // Right Arm
      return b(RigJointId::ShoulderR) | b(RigJointId::UpperArmR) | b(RigJointId::ForearmR) | b(RigJointId::HandR);
    case 3u:  // Left Leg
      return b(RigJointId::PelvisRoot) | b(RigJointId::ThighL) | b(RigJointId::LowerLegL) | b(RigJointId::FootL);
    case 4u:  // Right Leg
      return b(RigJointId::PelvisRoot) | b(RigJointId::ThighR) | b(RigJointId::LowerLegR) | b(RigJointId::FootR);
    default:  // Torso / Neck-Base / Pelvis / Gluteal Core
      return b(RigJointId::PelvisRoot) | b(RigJointId::Lumbar) | b(RigJointId::Thorax) |
             b(RigJointId::Cervical) | b(RigJointId::ShoulderL) | b(RigJointId::ShoulderR) |
             b(RigJointId::ThighL) | b(RigJointId::ThighR);
  }
}

// ---------------------------------------------------------------------------------------------
// Build the 12 mm substrate grid from every live muscle, ligament, bone and organ part.
// ---------------------------------------------------------------------------------------------
void LiveSubstrateGrid::build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc) {
  samples.clear();
  grid.clear();
  head_samples.clear();
  bowel_pts.clear();
  h_scale = h_sc;
  samples.reserve(240000u);
  grid.reserve(65536u);

  const float sh_y = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[1] +
                             rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[1]);

  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_SmallIntestine" || pt.name == "Organ_LargeIntestine") {
      const size_t nv = pt.positions.size() / 3u;
      const size_t st = std::max<size_t>(1u, nv / 4800u);
      for (size_t i = 0; i < nv; i += st) {
        bowel_pts.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
      }
      continue;
    }
    if (!is_musculoskeletal_substrate(pt)) continue;
    const bool is_mus = (pt.name.rfind("Muscles_", 0) == 0);
    if (is_mus) has_live_muscles = true;
    const size_t nv = pt.positions.size() / 3u;
    const bool has_j = (pt.vertex_joint_id.size() == nv);
    const bool has_n = (pt.normals.size() == nv * 3u);
    const uint8_t def_j = static_cast<uint8_t>(classify_bone_joint(pt.name));
    // Full resolution (`stride = 1`) on ALL muscles so zero hypertrophied peaks are ever missed!
    const size_t stride = is_mus ? 1u : std::max<size_t>(1u, nv / 4500u);

    for (size_t i = 0; i < nv; i += stride) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                         : V3{0.0f, 0.0f, 1.0f};
      const uint8_t jid = has_j ? pt.vertex_joint_id[i] : def_j;
      const Sample s{p, n, jid, static_cast<uint8_t>(is_mus ? 1u : 0u)};

      const bool is_head_joint = (jid == static_cast<uint8_t>(RigJointId::Cranium) ||
                                  jid == static_cast<uint8_t>(RigJointId::Mandible));
      if (is_head_joint || (pt.name == "Muscles_HeadNeck" && p.y > sh_y + 0.055f * h_sc)) {
        head_samples.push_back(s);
        // Keep lower/mid cervical muscles in the body grid too so the mid-neck cuff wraps live SCM/trapezius!
        if (is_head_joint || p.y > sh_y + 0.125f * h_sc) continue;
      }
      const uint32_t sid = static_cast<uint32_t>(samples.size());
      samples.push_back(s);
      const int ix = static_cast<int>(std::floor(p.x / kCell));
      const int iy = static_cast<int>(std::floor(p.y / kCell));
      const int iz = static_cast<int>(std::floor(p.z / kCell));
      grid[cell_key(ix, iy, iz)].push_back(sid);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Normal-guided shrink-wrapping, retromammary anchoring, omental draping & facial projection.
// ---------------------------------------------------------------------------------------------
/// Normal-guided cylindrical directional probe from reference manifold vertex `p_ref` along `n_ref`.
/// Returns the signed distance `out_s` (in meters, along `n_ref`) to the LIVE outermost underlying
/// muscle/bone surface within a tight `cyl_r` lateral tube!
bool LiveSubstrateGrid::probe_live_surface(
    const V3& p_ref,
    const V3& n_ref,
    uint8_t part_region,
    float cyl_r,
    float s_min,
    float s_max,
    float& out_s) const {
  const uint32_t jmask = region_joint_mask(part_region);
  const float cyl_r2 = cyl_r * cyl_r;
  // Sample 4 stepped centers along the ray `[s_min..s_max]` so we cover the whole cylinder cheaply!
  float best_s = -1e9f;
  bool hit = false;

  const int n_steps = 9;
  std::array<int64_t, 96> visited_keys{};
  size_t n_vis = 0u;
  int prev_cx = std::numeric_limits<int>::min();
  int prev_cy = std::numeric_limits<int>::min();
  int prev_cz = std::numeric_limits<int>::min();

  for (int st = 0; st < n_steps; ++st) {
    const float frac = static_cast<float>(st) / static_cast<float>(n_steps - 1);
    const float sc = s_min + (s_max - s_min) * frac;
    const V3 pc = p_ref + n_ref * sc;
    const int cx = static_cast<int>(std::floor(pc.x / kCell));
    const int cy = static_cast<int>(std::floor(pc.y / kCell));
    const int cz = static_cast<int>(std::floor(pc.z / kCell));
    if (cx == prev_cx && cy == prev_cy && cz == prev_cz) continue;
    prev_cx = cx; prev_cy = cy; prev_cz = cz;

    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const int64_t ck = cell_key(cx + dx, cy + dy, cz + dz);
          bool seen = false;
          for (size_t vk = 0; vk < n_vis; ++vk) {
            if (visited_keys[vk] == ck) { seen = true; break; }
          }
          if (seen) continue;
          if (n_vis < visited_keys.size()) visited_keys[n_vis++] = ck;

          const auto it = grid.find(ck);
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            const auto& sm = samples[idx];
            if (sm.jid >= 20u || ((jmask >> sm.jid) & 1u) == 0u) continue;
            // Guard medial thighs so Left leg never grabs Right thigh vertices across x = 0!
            if (part_region == 3u && sm.p.x < -0.002f) continue;
            if (part_region == 4u && sm.p.x >  0.002f) continue;
            // Reject strictly opposing back-facing surfaces (prevents lateral chest ray from
            // grabbing the medial inner face of biceps/triceps across the empty armpit gap!)
            if (dot3(sm.n, n_ref) < -0.15f) continue;
            // Guard lateral ribcage/axilla: Torso vertices below the shoulder cap NEVER pull toward
            // Shoulder/Arm muscles across the axillary gap!
            if (part_region == 0u &&
                (sm.jid == static_cast<uint8_t>(RigJointId::ShoulderL) ||
                 sm.jid == static_cast<uint8_t>(RigJointId::ShoulderR)) &&
                p_ref.y < 1.32f * h_scale && sm.p.y < 1.31f * h_scale) {
              continue;
            }
            // Guard perineal midline arch (`|x| < 52mm, y < 0.865`) so it NEVER explodes downward
            // into medial ThighL/ThighR adductor muscles!
            if (part_region == 0u &&
                std::fabs(p_ref.x) < 0.052f * h_scale && p_ref.y < 0.865f * h_scale &&
                (sm.jid == static_cast<uint8_t>(RigJointId::ThighL) ||
                 sm.jid == static_cast<uint8_t>(RigJointId::ThighR)) &&
                std::fabs(sm.p.x) > 0.022f * h_scale) {
              continue;
            }
            const V3 d = sm.p - p_ref;
            const float along = dot3(d, n_ref);
            if (along < s_min || along > s_max) continue;
            const V3 perp = d - n_ref * along;
            const float r2 = dot3(perp, perp);
            if (r2 > cyl_r2) continue;
            // Gentle quadratic penalty for lateral offset so exact-on-ray bellies dominate over grazing edges
            const float eff_s = along - 0.14f * (r2 / std::max(1e-6f, cyl_r));
            if (eff_s > best_s) {
              best_s = eff_s;
              hit = true;
            }
          }
        }
      }
    }
  }
  if (hit) out_s = best_s;
  return hit;
}

/// Queries anterior (+Z) live chest surface (Pectoralis Major + Ribcage) for retromammary anchoring!
float LiveSubstrateGrid::sample_anterior_chest_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
  const float r2 = radius_xy * radius_xy;
  float max_z = -1e9f;
  bool hit = false;
  const int cx = static_cast<int>(std::floor(x_q / kCell));
  const int cy = static_cast<int>(std::floor(y_q / kCell));
  const int cz0 = static_cast<int>(std::floor((fallback_z - 0.055f) / kCell));
  const int cz1 = static_cast<int>(std::floor((fallback_z + 0.075f) / kCell));
  const int r_cells = std::max(1, static_cast<int>(std::ceil(radius_xy / kCell)));
  for (int dx = -r_cells; dx <= r_cells; ++dx) {
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      for (int iz = cz0; iz <= cz1; ++iz) {
        const auto it = grid.find(cell_key(cx + dx, cy + dy, iz));
        if (it == grid.end()) continue;
        for (uint32_t idx : it->second) {
          const auto& s = samples[idx];
          if (s.jid != static_cast<uint8_t>(RigJointId::Thorax) &&
              s.jid != static_cast<uint8_t>(RigJointId::ShoulderL) &&
              s.jid != static_cast<uint8_t>(RigJointId::ShoulderR)) {
            continue;
          }
          const float ex = s.p.x - x_q;
          const float ey = s.p.y - y_q;
          if (ex * ex + ey * ey <= r2 && s.p.z > fallback_z - 0.065f) {
            if (s.p.z > max_z) { max_z = s.p.z; hit = true; }
          }
        }
      }
    }
  }
  return hit ? max_z : fallback_z;
}

/// Queries anterior (+Z) live bowel surface (Small & Large Intestine) for Greater Omentum draping!
float LiveSubstrateGrid::sample_anterior_bowel_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
  const float r2 = radius_xy * radius_xy;
  float max_z = -1e9f;
  bool hit = false;
  for (const auto& p : bowel_pts) {
    const float dx = p.x - x_q;
    const float dy = p.y - y_q;
    if (dx * dx + dy * dy <= r2) {
      if (p.z > max_z) { max_z = p.z; hit = true; }
    }
  }
  return hit ? max_z : fallback_z;
}

/// Projects a facial point radially onto the OUTER live skull+facial-muscle surface within an 8.2 mm
/// ray cylinder using inverse-distance weighting over the outer 4.5 mm shell so Rohrich & Pessa
/// facial fat compartments curve flush around the zygoma and temporal fossa with ZERO floating edges!
V3 LiveSubstrateGrid::project_onto_head_surface(const V3& ref_c, const V3& target_p, float offset_m) const {
  const V3 ray = norm3(target_p - ref_c);
  constexpr float kTightR2 = 0.0082f * 0.0082f;
  float best_outer = -1e9f;
  float fallback_d2 = 1e9f;
  float fallback_along = 0.0f;
  bool hit = false;
  for (const auto& s : head_samples) {
    const V3 d = s.p - ref_c;
    const float along = dot3(d, ray);
    if (along <= 0.025f) continue;
    const V3 perp = d - ray * along;
    const float pd2 = dot3(perp, perp);
    if (pd2 <= kTightR2) {
      if (along > best_outer) { best_outer = along; hit = true; }
    }
    if (pd2 < fallback_d2) {
      fallback_d2 = pd2;
      fallback_along = along;
    }
  }
  if (hit) {
    double wsum = 0.0;
    double asum = 0.0;
    for (const auto& s : head_samples) {
      const V3 d = s.p - ref_c;
      const float along = dot3(d, ray);
      if (along < best_outer - 0.0045f || along > best_outer + 0.0005f) continue;
      const V3 perp = d - ray * along;
      const float pd2 = dot3(perp, perp);
      if (pd2 <= kTightR2) {
        const double w = 1.0 / (static_cast<double>(pd2) + 1.5e-5);
        wsum += w;
        asum += w * static_cast<double>(along);
      }
    }
    const float avg = (wsum > 1e-8) ? static_cast<float>(asum / wsum) : best_outer;
    return ref_c + ray * (avg + offset_m);
  }
  if (fallback_d2 < 0.022f * 0.022f) return ref_c + ray * (fallback_along + offset_m);
  return target_p;
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
