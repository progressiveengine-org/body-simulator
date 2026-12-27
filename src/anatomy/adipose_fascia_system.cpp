// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/adipose_fascia_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a * (1.0f - t) + b * t; }
inline float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float denom = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

bool is_adipose_or_fascia_part(const std::string& nm) noexcept {
  return nm.rfind("Adipose_", 0) == 0 || nm.rfind("Fascia_", 0) == 0;
}

bool is_musculoskeletal_substrate(const ProceduralBoneMesh& pt) noexcept {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Vascular_", 0) == 0 ||
      pt.name.rfind("Nerves_", 0) == 0 || pt.name.rfind("Lymph_", 0) == 0 ||
      pt.name.rfind("Body_", 0) == 0 || pt.name.rfind("Adipose_", 0) == 0 ||
      pt.name.rfind("Fascia_", 0) == 0 || pt.name.rfind("DriveSim_", 0) == 0 ||
      pt.name.rfind("Surgery_", 0) == 0) {
    return false;
  }
  return pt.name.rfind("Muscles_", 0) == 0 || pt.name.rfind("Ligaments_", 0) == 0 ||
         pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::ArticularCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}

struct PartBBox {
  size_t part_idx = 0u;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  V3 ctr{};
  bool ok = false;
};

std::unordered_map<std::string, PartBBox> index_all_parts(const ProceduralSkeleton& skel) {
  std::unordered_map<std::string, PartBBox> pm;
  pm.reserve(skel.parts.size());
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) continue;
    PartBBox b{};
    b.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      b.bmin.x = std::min(b.bmin.x, x); b.bmax.x = std::max(b.bmax.x, x);
      b.bmin.y = std::min(b.bmin.y, y); b.bmax.y = std::max(b.bmax.y, y);
      b.bmin.z = std::min(b.bmin.z, z); b.bmax.z = std::max(b.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    b.ctr = {static_cast<float>(sx / static_cast<double>(nv)),
             static_cast<float>(sy / static_cast<double>(nv)),
             static_cast<float>(sz / static_cast<double>(nv))};
    b.ok = true;
    pm.emplace(pt.name, b);
  }
  return pm;
}

bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, PartBBox>& pm,
    const std::string& name,
    const V3& target,
    float max_dist_m,
    V3& out_pt,
    V3* out_nrm = nullptr) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const bool has_n = (pt.normals.size() == nv * 3u);
  const size_t stride = std::max<size_t>(1u, nv / 5500u);
  float best2 = max_dist_m * max_dist_m;
  size_t best_i = 0u;
  bool hit = false;
  for (size_t i = 0; i < nv; i += stride) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const float d2 = dot3(v - target, v - target);
    if (d2 < best2) {
      best2 = d2;
      out_pt = v;
      best_i = i;
      hit = true;
    }
  }
  if (hit && out_nrm) {
    *out_nrm = has_n
                   ? norm3({pt.normals[best_i * 3u], pt.normals[best_i * 3u + 1u], pt.normals[best_i * 3u + 2u]})
                   : norm3(out_pt - target);
  }
  return hit;
}

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2200u);
  const size_t sb = std::max<size_t>(1u, nb / 2200u);
  float best2 = 1e9f;
  for (size_t i = 0; i < na; i += sa) {
    const float ax = a.positions[i * 3u], ay = a.positions[i * 3u + 1u], az = a.positions[i * 3u + 2u];
    for (size_t j = 0; j < nb; j += sb) {
      const float dx = ax - b.positions[j * 3u];
      const float dy = ay - b.positions[j * 3u + 1u];
      const float dz = az - b.positions[j * 3u + 2u];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best2) best2 = d2;
    }
  }
  return std::sqrt(best2) * 1000.0f;
}

/// Fast 12 mm 3D Spatial-Hash Grid indexing 100% of LIVE underlying muscles, ligaments, bones & organs!
/// Enables millisecond-scale normal-guided shrink-wrapping of the seamless MRI body manifold onto
/// live underlying musculoskeletal geometry so ANY muscle edit, ligament refinement, or SMMI
/// hypertrophy automatically propagates 1:1 into Fascia_DeepInvesting & Subcutaneous Adipose!
struct LiveSubstrateGrid {
  static constexpr float kCell = 0.014f;  // 14 mm voxel buckets

  struct Sample {
    V3 p;
    V3 n;
    uint8_t jid = 0u;
    uint8_t is_muscle = 0u;
  };

  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;
  std::vector<Sample> head_samples;
  std::vector<V3> bowel_pts;
  float h_scale = 1.0f;
  bool has_live_muscles = false;

  static int64_t cell_key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  static uint32_t region_joint_mask(uint8_t part_region) noexcept {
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

  void build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc) {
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

  /// Normal-guided cylindrical directional probe from reference manifold vertex `p_ref` along `n_ref`.
  /// Returns the signed distance `out_s` (in meters, along `n_ref`) to the LIVE outermost underlying
  /// muscle/bone surface within a tight `cyl_r` lateral tube!
  bool probe_live_surface(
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
  float sample_anterior_chest_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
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
  float sample_anterior_bowel_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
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
  V3 project_onto_head_surface(const V3& ref_c, const V3& target_p, float offset_m) const {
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
};

float sample_pts_anterior_z(
    const std::vector<V3>& pts,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z,
    bool conservative_min = false) {
  if (pts.empty()) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  double wsum = 0.0;
  double zsum = 0.0;
  float min_z = 1e9f;
  int hits = 0;
  for (const auto& p : pts) {
    if (p.z < fallback_z - 0.075f) continue;
    const float dx = p.x - x_q;
    const float dy = p.y - y_q;
    const float d2 = dx * dx + dy * dy;
    if (d2 <= r2) {
      if (p.z < min_z) min_z = p.z;
      ++hits;
      const double w = 1.0 / (static_cast<double>(d2) + 1.2e-5);
      wsum += w;
      zsum += w * static_cast<double>(p.z);
    }
  }
  if (hits == 0) return fallback_z;
  const float avg_z = static_cast<float>(zsum / wsum);
  return conservative_min ? std::min(avg_z, min_z + 0.0015f) : avg_z;
}

float sample_mesh_anterior_z(
    const ProceduralBoneMesh& m,
    float x_q,
    float y_q,
    float radius_xy,
    float fallback_z) {
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return fallback_z;
  const float r2 = radius_xy * radius_xy;
  double wsum = 0.0;
  double zsum = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u];
    const float y = m.positions[i * 3u + 1u];
    const float z = m.positions[i * 3u + 2u];
    if (z < fallback_z - 0.075f) continue;
    const float d2 = (x - x_q) * (x - x_q) + (y - y_q) * (y - y_q);
    if (d2 <= r2) {
      const double w = 1.0 / (d2 + 1.2e-5);
      wsum += w;
      zsum += w * static_cast<double>(z);
    }
  }
  return (wsum > 1e-6) ? static_cast<float>(zsum / wsum) : fallback_z;
}

std::vector<V3> compute_mesh_normals(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) {
  std::vector<V3> nrm(pts.size(), {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < idx.size(); t += 3u) {
    const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
    const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + fn;
    nrm[b] = nrm[b] + fn;
    nrm[c] = nrm[c] + fn;
  }
  for (auto& n : nrm) n = norm3(n);
  return nrm;
}

/// Computes sculpted curvature-based anatomical crevice ambient occlusion directly on a manifold!
/// Convex muscle bellies & fat domes glow cleanly (0.94..1.00); intermuscular clefts, deltopectoral
/// groove, umbilicus, inguinal V-fold, gluteal cleft & infragluteal fold shade richly (0.34..0.62)!
std::vector<uint8_t> bake_manifold_crevice_ao(
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& crease_tether,
    float crease_gain,
    float curv_gain) {
  const size_t nv = pts.size();
  std::vector<float> raw(nv, 0.92f);
  for (size_t i = 0; i < nv; ++i) {
    float concav = 0.0f;
    if (!adj[i].empty()) {
      V3 avg{0.0f, 0.0f, 0.0f};
      for (uint32_t nb : adj[i]) avg = avg + pts[nb];
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      // Positive dot(avg - p, n) means vertex sits INSIDE a concave anatomical valley/furrow!
      const float lap_n = dot3(avg - pts[i], nrms[i]);
      concav = std::clamp(lap_n * curv_gain, -0.14f, 0.52f);
    }
    const float cr = (i < crease_tether.size()) ? (static_cast<float>(crease_tether[i]) / 255.0f) : 0.0f;
    const float hemi = 0.88f + 0.12f * clamp01(0.5f + 0.5f * nrms[i].y);
    raw[i] = std::clamp((0.97f - concav - cr * crease_gain) * hemi, 0.30f, 1.00f);
  }
  // 2 smooth Laplacian passes on AO for velvety airbrushed anatomical shading
  for (int p = 0; p < 2; ++p) {
    std::vector<float> nxt = raw;
    for (size_t i = 0; i < nv; ++i) {
      if (adj[i].empty()) continue;
      float s = raw[i] * 2.0f;
      for (uint32_t nb : adj[i]) s += raw[nb];
      nxt[i] = s / static_cast<float>(adj[i].size() + 2u);
    }
    raw.swap(nxt);
  }
  std::vector<uint8_t> out(nv, 232u);
  for (size_t i = 0; i < nv; ++i) {
    out[i] = static_cast<uint8_t>(std::clamp(std::lround(raw[i] * 255.0f), 72L, 255L));
  }
  return out;
}

struct TissueMeshAccum {
  ProceduralBoneMesh mesh{};

  void init(const char* fma_id, const char* name, BoneMaterialKind mat, float hu) {
    mesh = {};
    mesh.fma_id = fma_id;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
  }

  /// Appends a smooth sculpted organic pad with verified outward CCW winding & 2-bone LBS!
  void append_sculpted_pad(
      const V3& ctr,
      const V3& ax_u,
      const V3& ax_v,
      float ru,
      float rv,
      float rw,
      int n_lat,
      int n_lon,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat,
      float wedge_taper = 0.0f,
      float concave_back = 0.0f,
      float lobule_amp = 0.05f,
      float z_clamp_min = -1e9f,
      float z_clamp_max = 1e9f,
      uint8_t base_ao = 232u) {
    const V3 eu = norm3(ax_u);
    V3 ev = ax_v - eu * dot3(ax_v, eu);
    if (len3(ev) < 0.1f) ev = cross3(eu, (std::fabs(eu.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
    ev = norm3(ev);
    const V3 ew = norm3(cross3(eu, ev));

    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat);
    const auto f_oct = encode_oct_fiber_i8(ev.x, ev.y, ev.z);

    std::vector<V3> pts;
    std::vector<uint8_t> aos;
    pts.reserve(static_cast<size_t>(n_lat + 1) * static_cast<size_t>(n_lon));
    aos.reserve(pts.capacity());
    for (int i = 0; i <= n_lat; ++i) {
      const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
      const float st = std::sin(th);
      const float ct = std::cos(th);
      for (int j = 0; j < n_lon; ++j) {
        const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
        const float cph = std::cos(ph);
        const float sph = std::sin(ph);
        const float lob_wave = std::sin(3.0f * ph + 0.6f) * std::sin(2.0f * th) +
                               0.45f * std::cos(5.0f * ph - 1.1f) * st;
        const float lob = 1.0f + lobule_amp * lob_wave;
        const float wedge = 1.0f - wedge_taper * clamp01(ct * 0.5f + 0.5f);
        float lu = st * cph * ru * wedge * lob;
        float lv = ct * rv * lob;
        float lw = st * sph * rw * wedge * lob;
        if (concave_back > 0.0f && sph < 0.0f) {
          lw *= (1.0f - concave_back * st * st);
          lw += concave_back * 0.25f * rw * st * st;
        }
        V3 wp = ctr + eu * lu + ev * lv + ew * lw;
        wp.z = std::clamp(wp.z, z_clamp_min, z_clamp_max);
        pts.push_back(wp);
        const int ao_v = std::clamp(static_cast<int>(base_ao) + static_cast<int>(std::lround(lob_wave * 18.0f)), 135, 252);
        aos.push_back(static_cast<uint8_t>(ao_v));
      }
    }

    const size_t nv = pts.size();
    std::vector<V3> nrms(nv, {0.0f, 0.0f, 0.0f});
    std::vector<uint32_t> tris;
    tris.reserve(static_cast<size_t>(n_lat * n_lon * 6));
    for (int i = 0; i < n_lat; ++i) {
      for (int j = 0; j < n_lon; ++j) {
        const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
        const uint32_t a = static_cast<uint32_t>(i * n_lon + j);
        const uint32_t b = static_cast<uint32_t>(i * n_lon) + jn;
        const uint32_t c = static_cast<uint32_t>((i + 1) * n_lon + j);
        const uint32_t d = static_cast<uint32_t>((i + 1) * n_lon) + jn;
        const uint32_t tri_pair[6] = {a, d, c, a, b, d};
        for (int t = 0; t < 2; ++t) {
          const uint32_t t0 = tri_pair[t * 3 + 0];
          const uint32_t t1 = tri_pair[t * 3 + 1];
          const uint32_t t2 = tri_pair[t * 3 + 2];
          const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
          nrms[t0] = nrms[t0] + fn;
          nrms[t1] = nrms[t1] + fn;
          nrms[t2] = nrms[t2] + fn;
          tris.push_back(v_base + t0);
          tris.push_back(v_base + t1);
          tris.push_back(v_base + t2);
        }
      }
    }

    for (size_t i = 0; i < nv; ++i) {
      const V3 vn = norm3(nrms[i]);
      mesh.positions.push_back(pts[i].x); mesh.positions.push_back(pts[i].y); mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(vn.x);       mesh.normals.push_back(vn.y);       mesh.normals.push_back(vn.z);
      mesh.vertex_ao.push_back(aos[i]);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
    mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
  }

  /// Appends a contoured Rohrich & Pessa (2007) skull/muscle-conformal facial fat compartment
  /// with superellipse polygonal tiling (`shape_pow = 2.0` oval .. `3.4` interlocking tile),
  /// crescent/teardrop modulation, and crisp recessed retaining-ligament septal rim AO!
  void append_facial_compartment(
      const LiveSubstrateGrid& grid,
      const V3& ref_c,
      const V3& ctr_hint,
      const V3& ax_u,
      const V3& ax_v,
      float ru,
      float rv,
      float max_thick_m,
      float base_offset_m,
      float crescent_bend,
      float teardrop_taper,
      uint8_t ja,
      uint8_t jb,
      float wa,
      float shape_pow = 2.6f,
      BoneMaterialKind mat_kind = BoneMaterialKind::SubcutaneousAdipose) {
    constexpr int kR = 7;
    constexpr int kS = 24;
    const V3 eu = norm3(ax_u);
    V3 ev = ax_v - eu * dot3(ax_v, eu);
    if (len3(ev) < 0.1f) ev = cross3(eu, {0.0f, 1.0f, 0.0f});
    ev = norm3(ev);

    const size_t n_layer = static_cast<size_t>((kR + 1) * kS);
    std::vector<V3> pts(n_layer * 2u);
    std::vector<uint8_t> aos(n_layer * 2u, 236u);
    std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});

    for (int ir = 0; ir <= kR; ++ir) {
      const float u = static_cast<float>(ir) / static_cast<float>(kR);
      // Softly feathered organic anatomical fat tile tapering smoothly into retaining-ligament septa!
      const float pillow = std::pow(std::max(0.0f, std::cos(u * 0.5f * kPi)), 0.72f);
      const uint8_t rim_ao = static_cast<uint8_t>(std::clamp(
          std::lround((0.97f - 0.30f * std::pow(u, 2.4f)) * 255.0f), 155L, 250L));
      for (int is = 0; is < kS; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kS);
        const float cph = std::cos(ph);
        const float sph = std::sin(ph);
        // Superellipse radius `(|cos|^p + |sin|^p)^(-1/p)` -> soft rounded interlocking anatomical tiles!
        const float se = std::pow(
            std::pow(std::fabs(cph), shape_pow) + std::pow(std::fabs(sph), shape_pow) + 1e-6f,
            -1.0f / shape_pow);
        const float org = 1.0f + 0.03f * std::sin(2.0f * ph + 0.7f);
        const float taper = 1.0f + teardrop_taper * sph;
        const float lu = cph * se * ru * u * taper * org;
        const float lv = sph * se * rv * u * org + crescent_bend * (cph * cph * u * u) * rv;
        const V3 q = ctr_hint + eu * lu + ev * lv;
        const V3 surf = grid.project_onto_head_surface(ref_c, q, base_offset_m);
        const V3 out_n = norm3(surf - ref_c);
        const float lob = 1.0f + 0.05f * std::sin(3.0f * ph) * std::sin(u * kPi);
        const float thick = max_thick_m * pillow * lob;
        const size_t idx = static_cast<size_t>(ir * kS + is);
        pts[idx] = surf + out_n * thick;
        pts[n_layer + idx] = (ir == kR) ? pts[idx] : (surf - out_n * 0.0005f);
        aos[idx] = rim_ao;
        aos[n_layer + idx] = 175u;
      }
    }

    for (int pass = 0; pass < 3; ++pass) {
      std::vector<V3> s_out = pts;
      for (int ir = 1; ir <= kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const int ism = (is - 1 + kS) % kS;
          const int isp = (is + 1) % kS;
          const size_t i0 = static_cast<size_t>(ir * kS + is);
          if (ir < kR) {
            const V3 avg = (pts[static_cast<size_t>((ir - 1) * kS + is)] +
                            pts[static_cast<size_t>((ir + 1) * kS + is)] +
                            pts[static_cast<size_t>(ir * kS + ism)] +
                            pts[static_cast<size_t>(ir * kS + isp)]) * 0.25f;
            s_out[i0] = lerp3(pts[i0], avg, 0.36f);
            const V3 avg_b = (pts[n_layer + static_cast<size_t>((ir - 1) * kS + is)] +
                              pts[n_layer + static_cast<size_t>((ir + 1) * kS + is)] +
                              pts[n_layer + static_cast<size_t>(ir * kS + ism)] +
                              pts[n_layer + static_cast<size_t>(ir * kS + isp)]) * 0.25f;
            s_out[n_layer + i0] = lerp3(pts[n_layer + i0], avg_b, 0.36f);
          } else {
            // Smooth perimeter ring along its own loop so borders NEVER kink out over zygomatic/nasal edges!
            const V3 avg_p = (pts[static_cast<size_t>(ir * kS + ism)] +
                              pts[static_cast<size_t>(ir * kS + isp)] +
                              pts[static_cast<size_t>((ir - 1) * kS + is)]) * (1.0f / 3.0f);
            const V3 sm_p = lerp3(pts[i0], avg_p, 0.42f);
            s_out[i0] = sm_p;
            s_out[n_layer + i0] = sm_p;
          }
        }
      }
      pts.swap(s_out);
    }

    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat_kind);
    const auto f_oct = encode_oct_fiber_i8(ev.x, ev.y, ev.z);
    const bool flip_w = dot3(cross3(eu, ev), ctr_hint - ref_c) < 0.0f;

    std::vector<uint32_t> tris;
    tris.reserve(static_cast<size_t>(kR * kS * 12));
    auto emit_sheet = [&](size_t off, bool flip_face) {
      for (int ir = 0; ir < kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const int isn = (is + 1) % kS;
          const uint32_t a = static_cast<uint32_t>(off + static_cast<size_t>(ir * kS + is));
          const uint32_t b = static_cast<uint32_t>(off + static_cast<size_t>(ir * kS + isn));
          const uint32_t c = static_cast<uint32_t>(off + static_cast<size_t>((ir + 1) * kS + is));
          const uint32_t d = static_cast<uint32_t>(off + static_cast<size_t>((ir + 1) * kS + isn));
          const uint32_t q1[6] = {a, d, b, a, c, d};
          const uint32_t q2[6] = {a, b, d, a, d, c};
          const uint32_t* qt = flip_face ? q2 : q1;
          for (int t = 0; t < 2; ++t) {
            const uint32_t t0 = qt[t * 3 + 0], t1 = qt[t * 3 + 1], t2 = qt[t * 3 + 2];
            const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
            nrms[t0] = nrms[t0] + fn;
            nrms[t1] = nrms[t1] + fn;
            nrms[t2] = nrms[t2] + fn;
            tris.push_back(v_base + t0);
            tris.push_back(v_base + t1);
            tris.push_back(v_base + t2);
          }
        }
      }
    };
    emit_sheet(0u, flip_w);
    emit_sheet(n_layer, !flip_w);

    for (size_t i = 0; i < pts.size(); ++i) {
      const V3 vn = (len3(nrms[i]) > 1e-8f) ? norm3(nrms[i]) : norm3(pts[i] - ref_c);
      mesh.positions.push_back(pts[i].x); mesh.positions.push_back(pts[i].y); mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(vn.x);       mesh.normals.push_back(vn.y);       mesh.normals.push_back(vn.z);
      mesh.vertex_ao.push_back(aos[i]);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
    mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
  }

  /// Appends a smooth curved fibrous Cooper retinaculum / lactiferous duct / epicardial fat cord!
  void append_curved_tube(
      const V3& p0,
      const V3& p1,
      const V3& p2,
      float r0,
      float r1,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat = BoneMaterialKind::DeepFasciaAponeurosis,
      float ampulla_bulge = 0.0f) {
    constexpr int kSamp = 10;
    constexpr int kSegs = 7;
    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat);
    std::vector<V3> sp(kSamp);
    for (int i = 0; i < kSamp; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kSamp - 1);
      const float om = 1.0f - t;
      sp[static_cast<size_t>(i)] = p0 * (om * om) + p1 * (2.0f * om * t) + p2 * (t * t);
    }
    for (int i = 0; i < kSamp; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kSamp - 1);
      const V3 tang = (i == 0) ? norm3(sp[1] - sp[0])
                               : ((i == kSamp - 1) ? norm3(sp[kSamp - 1] - sp[kSamp - 2])
                                                   : norm3(sp[static_cast<size_t>(i + 1)] - sp[static_cast<size_t>(i - 1)]));
      V3 e1 = cross3(tang, (std::fabs(tang.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
      e1 = norm3(e1);
      const V3 e2 = norm3(cross3(tang, e1));
      // Optional dilated lactiferous sinus (ampulla) bulge at t ~ 0.78!
      const float amp = ampulla_bulge * std::exp(-std::pow((t - 0.78f) / 0.14f, 2.0f));
      const float r = (r0 + (r1 - r0) * t) * (1.0f + amp);
      const auto f_oct = encode_oct_fiber_i8(tang.x, tang.y, tang.z);
      for (int s = 0; s < kSegs; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSegs);
        const V3 dir = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
        const V3 vp = sp[static_cast<size_t>(i)] + dir * r;
        mesh.positions.push_back(vp.x); mesh.positions.push_back(vp.y); mesh.positions.push_back(vp.z);
        mesh.normals.push_back(dir.x);  mesh.normals.push_back(dir.y);  mesh.normals.push_back(dir.z);
        mesh.vertex_ao.push_back(228u);
        mesh.vertex_material.push_back(mat_u8);
        mesh.vertex_joint_id.push_back(ja);
        mesh.vertex_joint_id_b.push_back(jb);
        mesh.vertex_joint_w_a.push_back(wa);
        mesh.vertex_fiber_oct.push_back(f_oct[0]);
        mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
    }
    for (int i = 0; i < kSamp - 1; ++i) {
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
        const uint32_t a = v_base + static_cast<uint32_t>(i * kSegs + s);
        const uint32_t b = v_base + static_cast<uint32_t>(i * kSegs) + sn;
        const uint32_t c = v_base + static_cast<uint32_t>((i + 1) * kSegs + s);
        const uint32_t d = v_base + static_cast<uint32_t>((i + 1) * kSegs) + sn;
        mesh.indices.push_back(a); mesh.indices.push_back(c); mesh.indices.push_back(d);
        mesh.indices.push_back(a); mesh.indices.push_back(d); mesh.indices.push_back(b);
      }
    }
  }
};

/// Evaluates peer-reviewed regional ultrasound/MRI subcutaneous adipose thickness (in meters)
/// on the seamless body manifold from `sat_region_id` + anatomical position + bony/crease masks!
float eval_manifold_sat_thickness_m(
    const V3& p,
    const V3& n,
    uint8_t sat_id,
    float lm_thin,
    float cr_tether,
    const physiology::RegionalSatThicknessMm& sat,
    float effective_bf,
    bool is_male,
    float h_sc) {
  float t_mm = sat.anterior_abdomen_mm;
  switch (sat_id) {
    case 0u:  // Anterior Chest
      t_mm = sat.anterior_chest_mm * 1.04f;
      break;
    case 1u:  // Anterior Abdomen (Camper thicker infra-umbilically!)
      t_mm = sat.anterior_abdomen_mm * (0.94f + 0.24f * smoothstep01(1.10f * h_sc, 0.94f * h_sc, p.y));
      break;
    case 2u:  // Suprailiac Flank (sculpted female hourglass waist taper vs male flank!)
      t_mm = sat.suprailiac_flank_mm * (is_male ? 1.02f : (0.84f + 0.26f * smoothstep01(1.06f * h_sc, 0.95f * h_sc, p.y)));
      break;
    case 3u:  // Posterior Upper Back & Scapular
      t_mm = sat.posterior_upper_back_mm * (0.94f + 0.16f * smoothstep01(1.36f * h_sc, 1.02f * h_sc, p.y));
      break;
    case 4u:  // Gluteal Cheeks (plush bilateral gluteal fat cushions, deeply split along cleft!)
      t_mm = sat.gluteal_mm * (0.96f + 0.16f * smoothstep01(0.02f, 0.08f, std::fabs(p.x)));
      break;
    case 5u:  // Trochanteric Hip (gynoid lateral hip contour)
      t_mm = sat.trochanteric_hip_mm * 1.04f;
      break;
    case 6u:  // Anterior Thigh
      t_mm = sat.anterior_thigh_mm * (0.72f + 0.34f * smoothstep01(0.50f * h_sc, 0.78f * h_sc, p.y));
      break;
    case 7u:  // Posterior Thigh
      t_mm = sat.posterior_thigh_mm * (0.76f + 0.30f * smoothstep01(0.50f * h_sc, 0.78f * h_sc, p.y));
      break;
    case 8u:  // Calf (thicker posteriorly over gastrocnemius, very thin anteriorly over tibial shin!)
      t_mm = sat.calf_mm * (0.52f + 0.54f * clamp01(-n.z * 0.5f + 0.5f));
      break;
    case 9u:  // Upper Arm (classic triceps skinfold thicker posteriorly than biceps anteriorly!)
      t_mm = sat.posterior_triceps_mm * (0.58f + 0.46f * clamp01(-n.z * 0.5f + 0.5f));
      break;
    case 10u:  // Forearm (tapers cleanly toward wrist retinaculum!)
      t_mm = sat.forearm_mm * (0.48f + 0.52f * smoothstep01(0.84f * h_sc, 1.05f * h_sc, p.y));
      break;
    default:  // Neck / Clavicular Base
      t_mm = sat.submental_neck_mm * 0.72f;
      break;
  }

  // BF-adaptive bony-landmark & Lockwood retinacular thinning: razor-crisp on athletic lean bodies,
  // softens naturally over ribs/flanks/back as adult adiposity increases!
  const float bf_soft = clamp01((effective_bf - 0.16f) / 0.24f);
  const float lm_k = (0.76f - 0.18f * bf_soft) * lm_thin;
  const float cr_k = (0.68f - 0.14f * bf_soft) * cr_tether;
  t_mm = t_mm * (1.0f - lm_k) + (2.0f + 1.8f * bf_soft) * lm_k;
  t_mm = t_mm * (1.0f - cr_k) + (1.5f + 1.2f * bf_soft) * cr_k;
  // Subtle medial inner-thigh guard so left & right SAT cushions stay cleanly separated at x = 0!
  if ((sat_id == 6u || sat_id == 7u || sat_id == 8u) && std::fabs(p.x) < 0.036f * h_sc) {
    const float med_w = 1.0f - smoothstep01(0.008f * h_sc, 0.036f * h_sc, std::fabs(p.x));
    t_mm *= (1.0f - 0.52f * med_w);
  }
  return std::clamp(t_mm * 0.001f, 0.0014f, 0.056f);
}

/// Optional surgical mammary cutaway oval window (ONLY active in `MammaryCutaway` mode `a09`!)
struct MammaryCutWindow {
  bool active = false;
  float cx = 0.0f;
  float cy = 0.0f;
  float rx = 0.06f;
  float ry = 0.06f;
};

/// Emits a clean subset of triangles from a unified seamless manifold while copying exact vertex positions
/// AND unified smooth normals -> ZERO visible seam across `Adipose_TorsoSubcutaneous` / `Adipose_LimbsGluteal`!
/// In `hemisect_left_only` dissection mode, straddling triangles are sliced EXACTLY on the sagittal plane
/// `x == 0.0f` and (when `pts_fas_for_bevel` is supplied) bridged cleanly down to Deep Investing Fascia
/// with a razor-straight beveled subcutaneous fat cross-section wall!
/// In `MammaryCutaway` mode (`cut_win.active`), cleanly carves a beveled surgical window over the right
/// breast directly out of the unified SAT manifold to reveal the live 3D glandular lobes & Cooper webs!
void emit_unified_manifold_subset(
    const EnvelopeAtlas& atlas,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& ja_clean,
    const std::vector<uint8_t>& jb_clean,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    const std::vector<uint8_t>& aos,
    BoneMaterialKind mat,
    int region_filter,  // -1 = all, 0 = torso only, 1 = limbs only
    bool hemisect_left_only,
    TissueMeshAccum& acc,
    const std::vector<V3>* pts_fas_for_bevel = nullptr,
    const MammaryCutWindow* cut_win = nullptr) {
  const size_t nv = pts.size();
  const size_t nt = atlas.indices.size() / 3u;
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);

  std::vector<int32_t> remap(nv, -1);
  std::vector<uint32_t> local_tris;
  local_tris.reserve(nt * 3u);

  auto get_base_v = [&](uint32_t vi) -> uint32_t {
    if (remap[vi] < 0) {
      const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      remap[vi] = static_cast<int32_t>(new_i);
      acc.mesh.positions.push_back(pts[vi].x);
      acc.mesh.positions.push_back(pts[vi].y);
      acc.mesh.positions.push_back(pts[vi].z);
      acc.mesh.normals.push_back(nrms[vi].x);
      acc.mesh.normals.push_back(nrms[vi].y);
      acc.mesh.normals.push_back(nrms[vi].z);
      acc.mesh.vertex_ao.push_back(aos[vi]);
      acc.mesh.vertex_material.push_back(mat_u8);
      acc.mesh.vertex_joint_id.push_back(ja_clean[vi]);
      acc.mesh.vertex_joint_id_b.push_back(jb_clean[vi]);
      acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[vi]) / 255.0f);
      acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[vi * 2u + 0u]);
      acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[vi * 2u + 1u]);
    }
    return static_cast<uint32_t>(remap[vi]);
  };

  struct CutPointInfo {
    uint32_t out_idx = 0u;
    V3 p_sat{};
    V3 p_fas{};
    uint32_t src_pos_v = 0u;
  };
  std::unordered_map<uint64_t, CutPointInfo> cut_map;
  auto get_cut_v = [&](uint32_t u, uint32_t v) -> const CutPointInfo& {
    uint32_t a_k = u, b_k = v;
    if (a_k > b_k) std::swap(a_k, b_k);
    const uint64_t key = (static_cast<uint64_t>(a_k) << 32u) | static_cast<uint64_t>(b_k);
    auto it = cut_map.find(key);
    if (it != cut_map.end()) return it->second;

    const float xa = pts[a_k].x;
    const float xb = pts[b_k].x;
    const float denom = xa - xb;
    const float t = (std::fabs(denom) > 1e-8f) ? clamp01(xa / denom) : 0.5f;
    V3 ps = lerp3(pts[a_k], pts[b_k], t);
    ps.x = 0.0f;
    V3 pf = ps;
    if (pts_fas_for_bevel != nullptr) {
      pf = lerp3((*pts_fas_for_bevel)[a_k], (*pts_fas_for_bevel)[b_k], t);
      pf.x = 0.0f;
    }
    const V3 nn = norm3(lerp3(nrms[a_k], nrms[b_k], t));
    const uint8_t ao_i = static_cast<uint8_t>(std::clamp(
        std::lround(static_cast<float>(aos[a_k]) * (1.0f - t) + static_cast<float>(aos[b_k]) * t), 72L, 255L));
    const uint32_t pos_v = (xa >= xb) ? a_k : b_k;
    const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    acc.mesh.positions.push_back(ps.x);
    acc.mesh.positions.push_back(ps.y);
    acc.mesh.positions.push_back(ps.z);
    acc.mesh.normals.push_back(nn.x);
    acc.mesh.normals.push_back(nn.y);
    acc.mesh.normals.push_back(nn.z);
    acc.mesh.vertex_ao.push_back(ao_i);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(ja_clean[pos_v]);
    acc.mesh.vertex_joint_id_b.push_back(jb_clean[pos_v]);
    acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[pos_v]) / 255.0f);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 0u]);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 1u]);
    return cut_map.emplace(key, CutPointInfo{new_i, ps, pf, pos_v}).first->second;
  };

  struct BevelSeg {
    V3 s0, s1, f0, f1;
    uint32_t v0, v1;
  };
  std::vector<BevelSeg> bevel_segs;

  const bool use_cut_win = (cut_win != nullptr && cut_win->active && !hemisect_left_only);
  // Signed smooth oval cutaway field (`phi_w < 0` = inside surgical window, `phi_w >= 0` = kept breast skin!)
  // Enables razor-smooth exact-ellipse triangle slicing with ZERO sawtooth edges around the `a09` cutaway!
  auto eval_win_phi = [&](const V3& p) -> float {
    if (!use_cut_win || p.z < 0.005f) return 1.0f;
    const float dx = (p.x - cut_win->cx) / std::max(1e-4f, cut_win->rx * 0.68f);
    const float dy = (p.y - cut_win->cy) / std::max(1e-4f, cut_win->ry * 0.68f);
    return (dx * dx + dy * dy) - 1.0f;
  };
  std::unordered_map<uint64_t, CutPointInfo> win_cut_map;
  std::vector<BevelSeg> win_bevel_segs;
  auto get_win_cut_v = [&](uint32_t u, uint32_t v) -> const CutPointInfo& {
    uint32_t a_k = u, b_k = v;
    if (a_k > b_k) std::swap(a_k, b_k);
    const uint64_t key = (static_cast<uint64_t>(a_k) << 32u) | static_cast<uint64_t>(b_k);
    auto it = win_cut_map.find(key);
    if (it != win_cut_map.end()) return it->second;

    const float pa = eval_win_phi(pts[a_k]);
    const float pb = eval_win_phi(pts[b_k]);
    const float denom = pa - pb;
    const float t = (std::fabs(denom) > 1e-8f) ? clamp01(pa / denom) : 0.5f;
    const V3 ps = lerp3(pts[a_k], pts[b_k], t);
    const V3 pf = (pts_fas_for_bevel != nullptr) ? lerp3((*pts_fas_for_bevel)[a_k], (*pts_fas_for_bevel)[b_k], t) : ps;
    const V3 nn = norm3(lerp3(nrms[a_k], nrms[b_k], t));
    const uint8_t ao_i = static_cast<uint8_t>(std::clamp(
        std::lround(static_cast<float>(aos[a_k]) * (1.0f - t) + static_cast<float>(aos[b_k]) * t), 72L, 255L));
    const uint32_t pos_v = (pa >= pb) ? a_k : b_k;
    const uint32_t new_i = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    acc.mesh.positions.push_back(ps.x); acc.mesh.positions.push_back(ps.y); acc.mesh.positions.push_back(ps.z);
    acc.mesh.normals.push_back(nn.x);   acc.mesh.normals.push_back(nn.y);   acc.mesh.normals.push_back(nn.z);
    acc.mesh.vertex_ao.push_back(ao_i);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(ja_clean[pos_v]);
    acc.mesh.vertex_joint_id_b.push_back(jb_clean[pos_v]);
    acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[pos_v]) / 255.0f);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 0u]);
    acc.mesh.vertex_fiber_oct.push_back(atlas.fiber_oct[pos_v * 2u + 1u]);
    return win_cut_map.emplace(key, CutPointInfo{new_i, ps, pf, pos_v}).first->second;
  };

  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = atlas.indices[t * 3u + 0u];
    const uint32_t b = atlas.indices[t * 3u + 1u];
    const uint32_t c = atlas.indices[t * 3u + 2u];
    if (region_filter >= 0) {
      const int torso_votes = (pr_clean[a] == 0u ? 1 : 0) +
                              (pr_clean[b] == 0u ? 1 : 0) +
                              (pr_clean[c] == 0u ? 1 : 0);
      const bool is_torso_tri = (torso_votes >= 2);
      if (region_filter == 0 && !is_torso_tri) continue;
      if (region_filter == 1 && is_torso_tri) continue;
    }
    if (use_cut_win) {
      const bool ka = (eval_win_phi(pts[a]) >= 0.0f);
      const bool kb = (eval_win_phi(pts[b]) >= 0.0f);
      const bool kc = (eval_win_phi(pts[c]) >= 0.0f);
      const int kcnt = (ka ? 1 : 0) + (kb ? 1 : 0) + (kc ? 1 : 0);
      if (kcnt == 0) continue;
      if (kcnt == 3) {
        local_tris.push_back(get_base_v(a));
        local_tris.push_back(get_base_v(b));
        local_tris.push_back(get_base_v(c));
      } else if (kcnt == 1) {
        uint32_t v0 = a, v1 = b, v2 = c;
        if (kb) { v0 = b; v1 = c; v2 = a; }
        else if (kc) { v0 = c; v1 = a; v2 = b; }
        const auto& m01 = get_win_cut_v(v0, v1);
        const auto& m02 = get_win_cut_v(v0, v2);
        local_tris.push_back(get_base_v(v0));
        local_tris.push_back(m01.out_idx);
        local_tris.push_back(m02.out_idx);
        if (pts_fas_for_bevel != nullptr) {
          win_bevel_segs.push_back({m01.p_sat, m02.p_sat, m01.p_fas, m02.p_fas, m01.src_pos_v, m02.src_pos_v});
        }
      } else {
        uint32_t v0 = a, v1 = b, v2 = c;
        if (!ka) { v0 = b; v1 = c; v2 = a; }
        else if (!kb) { v0 = c; v1 = a; v2 = b; }
        const auto& m12 = get_win_cut_v(v1, v2);
        const auto& m20 = get_win_cut_v(v2, v0);
        const uint32_t ov0 = get_base_v(v0);
        const uint32_t ov1 = get_base_v(v1);
        local_tris.push_back(ov0); local_tris.push_back(ov1);         local_tris.push_back(m12.out_idx);
        local_tris.push_back(ov0); local_tris.push_back(m12.out_idx); local_tris.push_back(m20.out_idx);
        if (pts_fas_for_bevel != nullptr) {
          win_bevel_segs.push_back({m12.p_sat, m20.p_sat, m12.p_fas, m20.p_fas, m12.src_pos_v, m20.src_pos_v});
        }
      }
      continue;
    }
    if (!hemisect_left_only) {
      local_tris.push_back(get_base_v(a));
      local_tris.push_back(get_base_v(b));
      local_tris.push_back(get_base_v(c));
      continue;
    }

    const bool ka = (pts[a].x >= 0.0f);
    const bool kb = (pts[b].x >= 0.0f);
    const bool kc = (pts[c].x >= 0.0f);
    const int kcnt = (ka ? 1 : 0) + (kb ? 1 : 0) + (kc ? 1 : 0);
    if (kcnt == 0) continue;
    if (kcnt == 3) {
      local_tris.push_back(get_base_v(a));
      local_tris.push_back(get_base_v(b));
      local_tris.push_back(get_base_v(c));
    } else if (kcnt == 1) {
      uint32_t v0 = a, v1 = b, v2 = c;
      if (kb) { v0 = b; v1 = c; v2 = a; }
      else if (kc) { v0 = c; v1 = a; v2 = b; }
      const auto& m01 = get_cut_v(v0, v1);
      const auto& m02 = get_cut_v(v0, v2);
      local_tris.push_back(get_base_v(v0));
      local_tris.push_back(m01.out_idx);
      local_tris.push_back(m02.out_idx);
      if (pts_fas_for_bevel != nullptr) {
        bevel_segs.push_back({m01.p_sat, m02.p_sat, m01.p_fas, m02.p_fas, m01.src_pos_v, m02.src_pos_v});
      }
    } else {  // kcnt == 2
      uint32_t v0 = a, v1 = b, v2 = c;
      if (!ka) { v0 = b; v1 = c; v2 = a; }
      else if (!kb) { v0 = c; v1 = a; v2 = b; }
      const auto& m12 = get_cut_v(v1, v2);
      const auto& m20 = get_cut_v(v2, v0);
      const uint32_t ov0 = get_base_v(v0);
      const uint32_t ov1 = get_base_v(v1);
      local_tris.push_back(ov0); local_tris.push_back(ov1);         local_tris.push_back(m12.out_idx);
      local_tris.push_back(ov0); local_tris.push_back(m12.out_idx); local_tris.push_back(m20.out_idx);
      if (pts_fas_for_bevel != nullptr) {
        bevel_segs.push_back({m12.p_sat, m20.p_sat, m12.p_fas, m20.p_fas, m12.src_pos_v, m20.src_pos_v});
      }
    }
  }
  acc.mesh.indices.insert(acc.mesh.indices.end(), local_tris.begin(), local_tris.end());

  // Emit razor-smooth oval beveled surgical cutaway stroma wall in MammaryCutaway mode!
  if (use_cut_win && pts_fas_for_bevel != nullptr && !win_bevel_segs.empty()) {
    const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    for (const auto& seg : win_bevel_segs) {
      if (len3(seg.s1 - seg.s0) < 1e-5f || len3(seg.s0 - seg.f0) < 0.0004f) continue;
      const V3 mid = (seg.s0 + seg.s1) * 0.5f;
      const V3 wn = norm3(V3{cut_win->cx - mid.x, cut_win->cy - mid.y, 0.28f});
      const uint32_t vb = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      const V3 quad[4] = {seg.s0, seg.s1, seg.f1, seg.f0};
      const uint32_t src_v[4] = {seg.v0, seg.v1, seg.v1, seg.v0};
      const uint8_t q_ao[4] = {228u, 228u, 148u, 148u};
      for (int q = 0; q < 4; ++q) {
        acc.mesh.positions.push_back(quad[q].x); acc.mesh.positions.push_back(quad[q].y); acc.mesh.positions.push_back(quad[q].z);
        acc.mesh.normals.push_back(wn.x);       acc.mesh.normals.push_back(wn.y);       acc.mesh.normals.push_back(wn.z);
        acc.mesh.vertex_ao.push_back(q_ao[q]);
        acc.mesh.vertex_material.push_back(mat_u8);
        acc.mesh.vertex_joint_id.push_back(ja_clean[src_v[q]]);
        acc.mesh.vertex_joint_id_b.push_back(jb_clean[src_v[q]]);
        acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[src_v[q]]) / 255.0f);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[0]); acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      const V3 fn = cross3(seg.s1 - seg.s0, seg.f0 - seg.s0);
      if (dot3(fn, wn) >= 0.0f) {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 1u); acc.mesh.indices.push_back(vb + 2u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 3u);
      } else {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 1u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 3u); acc.mesh.indices.push_back(vb + 2u);
      }
    }
  }

  // Emit razor-straight sagittal cross-section bevel wall bridging SAT (`x == 0`) down to Deep Fascia!
  if (hemisect_left_only && pts_fas_for_bevel != nullptr && !bevel_segs.empty()) {
    const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
    for (const auto& seg : bevel_segs) {
      if (len3(seg.s1 - seg.s0) < 1e-5f || len3(seg.s0 - seg.f0) < 0.0004f) continue;
      const V3 fn = cross3(seg.s1 - seg.s0, seg.f0 - seg.s0);
      const V3 wall_n = (len3(fn) > 1e-9f) ? ((fn.x < 0.0f) ? norm3(fn) : norm3(fn * -1.0f)) : V3{-1.0f, 0.0f, 0.0f};
      const uint32_t vb = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      const V3 quad[4] = {seg.s0, seg.s1, seg.f1, seg.f0};
      const uint32_t src_v[4] = {seg.v0, seg.v1, seg.v1, seg.v0};
      const uint8_t q_ao[4] = {232u, 232u, 152u, 152u};
      for (int q = 0; q < 4; ++q) {
        acc.mesh.positions.push_back(quad[q].x);
        acc.mesh.positions.push_back(quad[q].y);
        acc.mesh.positions.push_back(quad[q].z);
        acc.mesh.normals.push_back(wall_n.x);
        acc.mesh.normals.push_back(wall_n.y);
        acc.mesh.normals.push_back(wall_n.z);
        acc.mesh.vertex_ao.push_back(q_ao[q]);
        acc.mesh.vertex_material.push_back(mat_u8);
        acc.mesh.vertex_joint_id.push_back(ja_clean[src_v[q]]);
        acc.mesh.vertex_joint_id_b.push_back(jb_clean[src_v[q]]);
        acc.mesh.vertex_joint_w_a.push_back(static_cast<float>(atlas.joint_w_a[src_v[q]]) / 255.0f);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[0]);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      const bool flip = dot3(fn, wall_n) < 0.0f;
      if (!flip) {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 1u); acc.mesh.indices.push_back(vb + 2u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 3u);
      } else {
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 2u); acc.mesh.indices.push_back(vb + 1u);
        acc.mesh.indices.push_back(vb + 0u); acc.mesh.indices.push_back(vb + 3u); acc.mesh.indices.push_back(vb + 2u);
      }
    }
  }
}

/// Clean procedural fallback envelope used ONLY if `bs_envelope_atlas.bin` is absent on disk.
void build_fallback_body_shells(
    const LiveSubstrateGrid& grid,
    const SkeletonRig& rig,
    const physiology::RegionalSatThicknessMm& sat,
    float fas_thick,
    float h_sc,
    bool do_fas,
    bool do_tor,
    bool do_lmb,
    bool m_hemi,
    TissueMeshAccum& acc_fas,
    TissueMeshAccum& acc_tor,
    TissueMeshAccum& acc_lmb) {
  auto emit_tube = [&](const V3& p0, const V3& p1, float r_base, float sat_m, uint8_t part_reg,
                       uint8_t j0, uint8_t j1, TissueMeshAccum& sat_acc, bool skip_sat) {
    constexpr int kV = 24, kT = 28;
    const V3 ax = norm3(p1 - p0);
    V3 e1 = V3{0.0f, 0.0f, 1.0f} - ax * ax.z;
    if (len3(e1) < 0.15f) e1 = V3{1.0f, 0.0f, 0.0f} - ax * ax.x;
    e1 = norm3(e1);
    const V3 e2 = norm3(cross3(ax, e1));
    std::vector<V3> pf(kV * kT), ps(kV * kT);
    for (int iv = 0; iv < kV; ++iv) {
      const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
      const V3 c = lerp3(p0, p1, vf);
      for (int it = 0; it < kT; ++it) {
        const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(kT);
        const V3 n = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
        const V3 pr = c + n * r_base;
        float s_hit = 0.0f;
        const bool ok = grid.probe_live_surface(pr, n, part_reg, 0.018f * h_sc, -r_base * 0.85f, 0.06f * h_sc, s_hit);
        const float r_f = ok ? std::max(r_base * 0.45f, r_base + s_hit + 0.002f + fas_thick) : (r_base + fas_thick);
        pf[static_cast<size_t>(iv * kT + it)] = c + n * r_f;
        ps[static_cast<size_t>(iv * kT + it)] = c + n * (r_f + sat_m);
      }
    }
    auto emit_arr = [&](TissueMeshAccum& dst, const std::vector<V3>& pts, BoneMaterialKind mat, bool hemi) {
      const uint32_t vb = static_cast<uint32_t>(dst.mesh.positions.size() / 3u);
      const uint8_t mu = static_cast<uint8_t>(mat);
      const auto fo = encode_oct_fiber_i8(ax.x, ax.y, ax.z);
      for (int iv = 0; iv < kV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);
        for (int it = 0; it < kT; ++it) {
          const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(kT);
          const V3 n = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
          const V3& p = pts[static_cast<size_t>(iv * kT + it)];
          dst.mesh.positions.push_back(p.x); dst.mesh.positions.push_back(p.y); dst.mesh.positions.push_back(p.z);
          dst.mesh.normals.push_back(n.x);   dst.mesh.normals.push_back(n.y);   dst.mesh.normals.push_back(n.z);
          dst.mesh.vertex_ao.push_back(228u);
          dst.mesh.vertex_material.push_back(mu);
          dst.mesh.vertex_joint_id.push_back(j0);
          dst.mesh.vertex_joint_id_b.push_back(j1);
          dst.mesh.vertex_joint_w_a.push_back(1.0f - vf);
          dst.mesh.vertex_fiber_oct.push_back(fo[0]); dst.mesh.vertex_fiber_oct.push_back(fo[1]);
        }
      }
      for (int iv = 0; iv + 1 < kV; ++iv) {
        for (int it = 0; it < kT; ++it) {
          const int itn = (it + 1) % kT;
          const uint32_t a = vb + static_cast<uint32_t>(iv * kT + it);
          const uint32_t b = vb + static_cast<uint32_t>(iv * kT + itn);
          const uint32_t c = vb + static_cast<uint32_t>((iv + 1) * kT + it);
          const uint32_t d = vb + static_cast<uint32_t>((iv + 1) * kT + itn);
          if (hemi && pts[static_cast<size_t>(iv * kT + it)].x < -0.002f) continue;
          dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(b); dst.mesh.indices.push_back(d);
          dst.mesh.indices.push_back(a); dst.mesh.indices.push_back(d); dst.mesh.indices.push_back(c);
        }
      }
    };
    if (do_fas) emit_arr(acc_fas, pf, BoneMaterialKind::DeepFasciaAponeurosis, false);
    if (!skip_sat) emit_arr(sat_acc, ps, BoneMaterialKind::SubcutaneousAdipose, (part_reg == 0u) && m_hemi);
  };
  auto jp = [&](RigJointId j) -> V3 {
    const auto& p = rig.joints[static_cast<size_t>(j)].pivot;
    return {p[0], p[1], p[2]};
  };
  if (do_fas || do_tor) {
    emit_tube(jp(RigJointId::PelvisRoot) + V3{0.0f, -0.15f * h_sc, 0.0f},
              jp(RigJointId::Cervical) + V3{0.0f, 0.05f * h_sc, 0.0f}, 0.165f * h_sc, sat.anterior_abdomen_mm * 0.001f, 0u,
              static_cast<uint8_t>(RigJointId::PelvisRoot), static_cast<uint8_t>(RigJointId::Thorax),
              acc_tor, !do_tor);
  }
  if (do_fas || do_lmb) {
    emit_tube(jp(RigJointId::UpperArmL), jp(RigJointId::HandL), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 1u,
              static_cast<uint8_t>(RigJointId::UpperArmL), static_cast<uint8_t>(RigJointId::ForearmL), acc_lmb, !do_lmb);
    emit_tube(jp(RigJointId::UpperArmR), jp(RigJointId::HandR), 0.055f * h_sc, sat.posterior_triceps_mm * 0.001f, 2u,
              static_cast<uint8_t>(RigJointId::UpperArmR), static_cast<uint8_t>(RigJointId::ForearmR), acc_lmb, !do_lmb || m_hemi);
    emit_tube(jp(RigJointId::ThighL), jp(RigJointId::FootL), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 3u,
              static_cast<uint8_t>(RigJointId::ThighL), static_cast<uint8_t>(RigJointId::LowerLegL), acc_lmb, !do_lmb);
    emit_tube(jp(RigJointId::ThighR), jp(RigJointId::FootR), 0.082f * h_sc, sat.anterior_thigh_mm * 0.001f, 4u,
              static_cast<uint8_t>(RigJointId::ThighR), static_cast<uint8_t>(RigJointId::LowerLegR), acc_lmb, !do_lmb || m_hemi);
  }
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Emits a smooth `n_u x n_v` parametric surface grid with mathematically verified outward CCW winding
/// (against explicit per-vertex outward reference vectors `out_refs`), smooth area-weighted normals,
/// organic baked AO, and fixed topology (`morph=1, rig=1` invariance across sex/age/BF/phenotypes!).
void append_verified_grid_surface(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts,
    const std::vector<V3>& out_refs,
    const std::vector<uint8_t>& aos,
    int n_u,
    int n_v,
    bool wrap_v,
    BoneMaterialKind mat,
    uint8_t j_a,
    uint8_t j_b,
    float w_a,
    const V3& fiber_dir,
    bool is_collapsed) {
  const size_t nv = static_cast<size_t>(n_u * n_v);
  if (pts.size() != nv || out_refs.size() != nv || aos.size() != nv) return;
  const int v_quads = wrap_v ? n_v : (n_v - 1);
  if (n_u < 2 || v_quads < 1) return;

  // Auto-detect winding consistency against `out_refs` when active (guaranteed outward CCW under GL_CULL_FACE!)
  double winding_dot = 0.0;
  if (!is_collapsed) {
    for (int iu = 0; iu + 1 < n_u; ++iu) {
      for (int iv = 0; iv < v_quads; ++iv) {
        const int ivn = (iv + 1) % n_v;
        const size_t a = static_cast<size_t>(iu * n_v + iv);
        const size_t b = static_cast<size_t>(iu * n_v + ivn);
        const size_t c = static_cast<size_t>((iu + 1) * n_v + iv);
        const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
        const V3 ravg = out_refs[a] + out_refs[b] + out_refs[c];
        winding_dot += static_cast<double>(dot3(fn, ravg));
      }
    }
  }
  const bool flip_w = (!is_collapsed && winding_dot < 0.0);

  std::vector<V3> nrms(nv, {0.0f, 0.0f, 0.0f});
  std::vector<uint32_t> tris;
  tris.reserve(static_cast<size_t>((n_u - 1) * v_quads * 6));
  const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);

  for (int iu = 0; iu + 1 < n_u; ++iu) {
    for (int iv = 0; iv < v_quads; ++iv) {
      const int ivn = (iv + 1) % n_v;
      const uint32_t a = static_cast<uint32_t>(iu * n_v + iv);
      const uint32_t b = static_cast<uint32_t>(iu * n_v + ivn);
      const uint32_t c = static_cast<uint32_t>((iu + 1) * n_v + iv);
      const uint32_t d = static_cast<uint32_t>((iu + 1) * n_v + ivn);
      const uint32_t q_fwd[6] = {a, b, d, a, d, c};
      const uint32_t q_rev[6] = {a, d, b, a, c, d};
      const uint32_t* qt = flip_w ? q_rev : q_fwd;
      for (int t = 0; t < 2; ++t) {
        const uint32_t t0 = qt[t * 3 + 0], t1 = qt[t * 3 + 1], t2 = qt[t * 3 + 2];
        const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
        nrms[t0] = nrms[t0] + fn;
        nrms[t1] = nrms[t1] + fn;
        nrms[t2] = nrms[t2] + fn;
        tris.push_back(v_base + t0);
        tris.push_back(v_base + t1);
        tris.push_back(v_base + t2);
      }
    }
  }

  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  for (size_t i = 0; i < nv; ++i) {
    const V3 vn = (len3(nrms[i]) > 1e-9f) ? norm3(nrms[i]) : norm3(out_refs[i]);
    acc.mesh.positions.push_back(pts[i].x); acc.mesh.positions.push_back(pts[i].y); acc.mesh.positions.push_back(pts[i].z);
    acc.mesh.normals.push_back(vn.x);       acc.mesh.normals.push_back(vn.y);       acc.mesh.normals.push_back(vn.z);
    acc.mesh.vertex_ao.push_back(aos[i]);
    acc.mesh.vertex_material.push_back(mat_u8);
    acc.mesh.vertex_joint_id.push_back(j_a);
    acc.mesh.vertex_joint_id_b.push_back(j_b);
    acc.mesh.vertex_joint_w_a.push_back(w_a);
    acc.mesh.vertex_fiber_oct.push_back(f_oct[0]);
    acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
  }
  acc.mesh.indices.insert(acc.mesh.indices.end(), tris.begin(), tris.end());
}

/// Synthesizes high-resolution (`~1.2-1.8 mm`) FULL-edition adult external perineal & genital anatomy
/// (`Adipose_PerinealGenital`, `FMA20462`), dynamically anchored to the LIVE sculpted `pts_sat_intact`
/// perineal arch & anterior pubic surface with exact `morph=1, rig=1` invariance across sex/age/BF/phenotypes!
/// Clinical references (strictly adults 18-95y):
///   - Female: Lloyd 2005 (BJOG, n=50), Kreklau 2018 (BJOG, n=657), PMC12941697 (2026 labia minora meta-analysis)
///   - Male:   Veale et al. 2015 (BJU Int, n=15,521)
size_t build_adult_perineal_genital_layer(
    TissueMeshAccum& acc,
    const std::vector<V3>& pts_sat_intact,
    const std::vector<uint8_t>& pr_clean,
    const V3& sym_c,
    const V3& pelv_c,
    bool is_male,
    float age_y,
    float st_scale,
    const BodyPhenotypeParams& ph,
    uint8_t j_pe) {
  size_t structs_built = 0u;
  const V3 collapse_ctr = pelv_c;
  const size_t n_sat = pts_sat_intact.size();
  const bool has_pr = (pr_clean.size() == n_sat);

  // Query live standing perineal arch & anterior pubic contour STRICTLY from torso/pelvis (`pr_clean == 0`)
  // so medial thigh vertices (`pr_clean == 3/4`) NEVER pull the vulva or scrotum downward between the thighs!
  auto sample_arch_y = [&](float z_q, float fallback_y) -> float {
    float min_y = 1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 0u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.022f * st_scale) continue;
      if (p.y > sym_c.y + 0.005f * st_scale || p.y < sym_c.y - 0.085f * st_scale) continue;
      if (std::fabs(p.z - z_q) > 0.016f * st_scale) continue;
      if (p.y < min_y) { min_y = p.y; hit = true; }
    }
    return hit ? std::max(min_y, sym_c.y - 0.072f * st_scale) : fallback_y;
  };
  auto sample_pubic_z = [&](float y_q, float fallback_z) -> float {
    float max_z = -1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 0u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.024f * st_scale) continue;
      if (std::fabs(p.y - y_q) > 0.014f * st_scale) continue;
      if (p.z < 0.010f * st_scale) continue;
      if (p.z > max_z) { max_z = p.z; hit = true; }
    }
    return hit ? max_z : fallback_z;
  };
  auto sample_medial_thigh_z = [&](float y_lo, float y_hi, float fallback_z) -> float {
    float max_z = -1e9f;
    bool hit = false;
    for (size_t i = 0; i < n_sat; ++i) {
      if (has_pr && pr_clean[i] != 3u && pr_clean[i] != 4u) continue;
      const auto& p = pts_sat_intact[i];
      if (std::fabs(p.x) > 0.022f * st_scale) continue;
      if (p.y < y_lo || p.y > y_hi) continue;
      if (p.z > max_z) { max_z = p.z; hit = true; }
    }
    return hit ? max_z : fallback_z;
  };

  // ----------------------------------------------------------------------------------------------
  // PART A: FEMALE EXTERNAL VULVAR COMPLEX (Active when !is_male; collapsed inside pelv_c on male)
  //   1. Paired sculpted Labia Majora inner adipose cushions framing the midline rima pudendi
  //   2. Moist Vulvar Vestibule & Vaginal Introitus Rim bridging toward Organ_ReproductiveFemale
  //   3. Paired undulating asymmetric Labia Minora (PMC12941697 mean 53.2 mm + Kreklau age involution)
  //   4. Clitoral Prepuce / Hood + Glans Clitoridis (~5.5 mm, Lloyd 2005) + Bilateral Frenulum
  //   5. Posterior Fourchette & Perineal Body Bridge (~31 mm, Lloyd 2005)
  // ----------------------------------------------------------------------------------------------
  {
    const bool f_col = is_male;
    const float mons_f = std::clamp(static_cast<float>(ph.mons_pubis_fullness), 0.45f, 1.85f);
    const float maj_f  = std::clamp(static_cast<float>(ph.labia_majora_fullness), 0.45f, 1.85f);
    const float ap_sc  = std::clamp(static_cast<float>(ph.labia_majora_length_mm) / 93.0f, 0.75f, 1.30f);
    const float clf_d  = std::clamp(static_cast<float>(ph.pudendal_cleft_depth), 0.40f, 1.85f);
    const float min_pm = std::clamp(static_cast<float>(ph.labia_minora_protrusion_mm), -4.0f, 24.0f) * 0.001f * st_scale;
    const float min_as = std::clamp(static_cast<float>(ph.labia_minora_asymmetry), -1.0f, 1.0f);
    const float clit_s = std::clamp(static_cast<float>(ph.clitoral_hood_length_mm) / 18.0f, 0.45f, 1.75f);
    // Postmenopausal/geriatric (65-95y) hormonal involution: flattened mons, elongated lax corrugated labia majora,
    // and resorbed/thinned labia minora calibrated to clinical geriatric pelvic morphology!
    const float ger_p = smoothstep01(64.0f, 92.0f, age_y);
    const float age_inv = (1.0f - 0.24f * clamp01((age_y - 25.0f) / 60.0f)) * (1.0f - 0.34f * ger_p);

    // Live anterior-to-inferior-to-posterior sagittal curve P_arch(u) anchored cleanly along the TRUE
    // anatomical female vulvar arch: anterior labial commissure at lower base of mons (`y_nadir + 3.8 cm`),
    // sweeping smoothly under the inferior pubic arch (`y_nadir ~ 0.785 m`) to posterior fourchette (`z = -3.4 cm`)!
    const float y_nadir_live = sample_arch_y(0.0f, sym_c.y - 0.056f * st_scale);
    const float y_comm_live  = y_nadir_live + 0.038f * st_scale;
    const float z_comm_live  = sample_pubic_z(y_comm_live, sym_c.z + 0.018f * st_scale);
    const float z_ant = std::clamp(z_comm_live - 0.001f * st_scale + 0.003f * (mons_f - 1.0f) * st_scale,
                                   0.048f * st_scale, 0.145f * st_scale);
    const float z_mid = 0.008f * st_scale;
    const float z_pos = -0.034f * ap_sc * st_scale;

    constexpr int kArchN = 32;
    std::array<V3, kArchN> arch_p{};
    std::array<V3, kArchN> arch_n{};
    std::array<V3, kArchN> arch_t{};
    for (int k = 0; k < kArchN; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kArchN - 1);
      // Elliptical polar sweep strictly along the lower anterior-to-inferior vulvar curve (NEVER high up on mons!)
      const float phi = u * (0.86f * kPi);
      const float cph = std::cos(phi);
      const float sph = std::sin(phi);
      const float rx_z = (cph >= 0.0f) ? std::max(0.022f * st_scale, z_ant - z_mid)
                                       : std::max(0.022f * st_scale, z_mid - z_pos);
      const float ry_a = (cph >= 0.0f) ? (0.038f * st_scale) : (0.018f * st_scale);
      float z_k = z_mid + cph * rx_z;
      float y_k = (y_nadir_live + ry_a) - sph * ry_a;
      if (u < 0.40f) {
        const float z_surf = sample_pubic_z(y_k, z_k);
        const float snap_w = 1.0f - smoothstep01(0.26f, 0.40f, u);
        z_k = z_k + (z_surf - z_k) * (0.85f * snap_w);
      } else {
        const float y_surf = sample_arch_y(z_k, y_nadir_live);
        const float post_lift = 0.009f * st_scale * smoothstep01(0.76f, 1.0f, u);
        y_k = std::min(y_k, y_surf) + post_lift;
      }
      arch_p[static_cast<size_t>(k)] = {0.0f, y_k, z_k};
    }
    // 4 light smoothing passes on sampled arch curve so tangent & outward normal stay silky C2 continuous!
    for (int sp = 0; sp < 4; ++sp) {
      auto nxt = arch_p;
      for (int k = 1; k + 1 < kArchN; ++k) {
        nxt[static_cast<size_t>(k)] = arch_p[static_cast<size_t>(k - 1)] * 0.25f +
                                      arch_p[static_cast<size_t>(k)] * 0.50f +
                                      arch_p[static_cast<size_t>(k + 1)] * 0.25f;
      }
      arch_p = nxt;
    }
    for (int k = 0; k < kArchN; ++k) {
      const V3 t_raw = (k == 0) ? (arch_p[1] - arch_p[0])
                                : ((k == kArchN - 1) ? (arch_p[kArchN - 1] - arch_p[kArchN - 2])
                                                     : (arch_p[static_cast<size_t>(k + 1)] - arch_p[static_cast<size_t>(k - 1)]));
      arch_t[static_cast<size_t>(k)] = norm3(t_raw);
      // Tangent sweeps down lower pubic curve -> inferior arch -> fourchette: `cross(T, (1,0,0))` points OUTWARD!
      V3 n_out = norm3(cross3(arch_t[static_cast<size_t>(k)], V3{1.0f, 0.0f, 0.0f}));
      if (n_out.y > 0.15f) n_out = norm3(V3{0.0f, -0.60f, std::max(0.25f, n_out.z)});
      arch_n[static_cast<size_t>(k)] = n_out;
    }

    auto eval_arch = [&](float u, V3& p_out, V3& n_out, V3& t_out) {
      const float uf = clamp01(u) * static_cast<float>(kArchN - 1);
      const int i0 = std::clamp(static_cast<int>(std::floor(uf)), 0, kArchN - 2);
      const float f = uf - static_cast<float>(i0);
      p_out = lerp3(arch_p[static_cast<size_t>(i0)], arch_p[static_cast<size_t>(i0 + 1)], f);
      n_out = norm3(lerp3(arch_n[static_cast<size_t>(i0)], arch_n[static_cast<size_t>(i0 + 1)], f));
      t_out = norm3(lerp3(arch_t[static_cast<size_t>(i0)], arch_t[static_cast<size_t>(i0 + 1)], f));
    };

    // A1. Sleek Flush Inner Labia Majora Lip Margins (`2 x [26 x 18]`, SubcutaneousAdipose)
    //     Tucked seamlessly flush into the continuous `pts_sat` vulvar groove (ZERO glued-on outer walnut rim!)
    //     while delivering high-resolution (`1.2 mm`) medial lip geometry framing the central rima pudendi cleft!
    const float cleft_half_gap = std::clamp((0.0018f - 0.0004f * (maj_f - 1.0f)) * st_scale,
                                            0.0010f * st_scale, 0.0028f * st_scale);
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      constexpr int kU = 26, kV = 18;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 228u);
      for (int iu = 0; iu < kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU - 1);
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float s_u = std::max(0.0f, std::sin(kPi * clamp01(u)));
        const float env = std::pow(s_u, 0.62f);
        // Smooth taper into anterior commissure (`u -> 0`) and posterior perineum (`u -> 1`) with ZERO step!
        const float ant_tuck = -0.0032f * (1.0f - smoothstep01(0.0f, 0.22f, u)) * st_scale;
        const float post_tuck = -0.0028f * smoothstep01(0.80f, 1.0f, u) * st_scale;
        const float rx = (0.0080f + 0.0030f * maj_f) * (1.0f - 0.24f * ger_p) * (0.12f + 0.88f * env) * st_scale;
        const float rn = (0.0032f + 0.0026f * maj_f) * (1.0f - 0.28f * ger_p) * (0.10f + 0.90f * env) * st_scale;
        const float x_ctr = s * (cleft_half_gap + rx * 0.90f);
        const float n_lift = (-0.0046f + 0.0016f * maj_f) * env * st_scale + ant_tuck + post_tuck;
        const V3 c_ring = pa + V3{x_ctr, -0.0055f * ger_p * env * st_scale, 0.0f} + na * n_lift;
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_a);  // +1 = lateral (+s), -1 = medial (toward rima pudendi)
          const float sph = std::sin(ph_a);  // +1 = outward (+na), -1 = tucked deep into body SAT
          // Deeply feather lateral margin back INSIDE `pts_sat` so ZERO raised walnut step or shadow ring forms!
          const float lat_tuck = (cph > 0.0f) ? (1.0f - 0.56f * cph * cph) : 1.0f;
          const float deep_flat = (sph < 0.0f) ? 0.55f : 1.0f;
          const float lx = s * cph * rx * (cph > 0.0f ? 1.28f : 0.94f);
          const float ln = sph * rn * lat_tuck * deep_flat - ((cph > 0.12f) ? (0.0058f * (cph - 0.12f) * st_scale) : 0.0f);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{lx, ln, 0.0f} * 0.015f;
            refs[idx] = V3{s * cph, sph, 0.0f};
            aos[idx] = 200u;
          } else {
            V3 wp = c_ring + V3{lx, 0.0f, 0.0f} + na * ln;
            if (s > 0.0f && wp.x < 0.0007f * st_scale) wp.x = 0.0007f * st_scale;
            if (s < 0.0f && wp.x > -0.0007f * st_scale) wp.x = -0.0007f * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - c_ring);
            const float med_ao = clamp01(-cph) * (0.42f + 0.14f * clamp01(clf_d * 0.7f));
            const float crown_l = 0.96f - med_ao - 0.10f * clamp01(-sph);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(crown_l * 255.0f), 92L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A2. Moist Vulvar Vestibule & Vaginal Introitus Trough (`20 x 16`, ReproductiveMucosa)
    {
      constexpr int kU = 20, kV = 16;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 175u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float u = 0.24f + 0.64f * uf;
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float w_env = std::pow(std::max(0.0f, std::sin(kPi * uf)), 0.75f);
        const float half_w = (0.0092f + 0.0018f * maj_f) * w_env * st_scale;
        const float intro_recess = 0.0052f * st_scale * std::exp(-std::pow((uf - 0.64f) / 0.20f, 2.0f));
        const float ureth_dimple = 0.0018f * st_scale * std::exp(-std::pow((uf - 0.30f) / 0.06f, 2.0f));
        for (int iv = 0; iv < kV; ++iv) {
          const float vf = (static_cast<float>(iv) / static_cast<float>(kV - 1)) * 2.0f - 1.0f;
          const float x_loc = vf * half_w;
          const float mid_bowl = (1.0f - vf * vf);
          const float n_off = (-0.0022f - 0.0018f * clf_d) * st_scale - (intro_recess + ureth_dimple) * mid_bowl +
                              0.0022f * (vf * vf) * st_scale;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{vf * 0.0003f, uf * 0.0003f, 0.0f};
            refs[idx] = {0.0f, -1.0f, 0.0f};
            aos[idx] = 160u;
          } else {
            pts[idx] = pa + V3{x_loc, 0.0f, 0.0f} + na * n_off;
            refs[idx] = na;
            const float depth_ao = 0.78f - 0.34f * mid_bowl * std::exp(-std::pow((uf - 0.64f) / 0.24f, 2.0f))
                                   - 0.14f * mid_bowl * std::exp(-std::pow((uf - 0.30f) / 0.07f, 2.0f));
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(depth_ao * 255.0f), 84L, 220L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, false,
                                   BoneMaterialKind::ReproductiveMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A3. Paired Undulating Asymmetric Labia Minora (`2 x [30 x 16]`, LipMucosa)
    //     Grounded in PMC12941697 (2026: mean length 53.2 mm, width 18.3 mm) & Kreklau (2018, n=657)!
    //     Gracefully tucked inside the rima pudendi when protrusion <= 0 (`a17`/`a18`), and clearly
    //     protruding as scalloped asymmetric petals below the inferior arch when protrusion > 0 (`a19`)!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const float side_asym = std::clamp(1.0f + s * 0.34f * min_as, 0.60f, 1.45f);
      constexpr int kU = 30, kV = 16;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 215u);
      const float maj_crown_ref = (0.0014f + 0.0014f * maj_f) * st_scale;
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float u = 0.30f + 0.56f * uf;  // Sweeps inferiorly from clitoral frenulum -> posterior fourchette!
        V3 pa{}, na{}, ta{};
        eval_arch(u, pa, na, ta);
        const float base_env = (0.04f + 0.96f * std::pow(std::max(0.0f, std::sin(kPi * uf)), 0.72f)) * (1.12f - 0.32f * uf);
        const float scallop = 1.0f + 0.09f * std::sin(uf * 5.0f * kPi + s * 0.7f) +
                              0.045f * std::cos(uf * 9.0f * kPi - s * 1.1f);
        // When min_pm <= 0: tucked cleanly inside closed rima pudendi (ZERO dangling protrusion in anterior view);
        // when min_pm > 0 (e.g. +12..+20 mm): emerges visibly beyond majora as sculpted scalloped petals!
        const float eff_out = (min_pm > 0.0f)
                                  ? (maj_crown_ref + min_pm)
                                  : std::max(0.0005f * st_scale, maj_crown_ref * 0.45f + min_pm * 0.35f);
        const float target_out = std::max(0.0005f * st_scale, eff_out * side_asym * age_inv) * base_env * scallop;
        const float root_d = -0.0038f * st_scale;
        const float half_h = 0.5f * (target_out - root_d);
        const float mid_n = 0.5f * (target_out + root_d);
        const float x_base = s * (0.0032f + 0.0022f * std::sin(kPi * uf)) * st_scale;
        const float lat_wave = (0.0008f + 0.0015f * clamp01(min_pm / (0.016f * st_scale))) *
                               std::sin(uf * 4.5f * kPi + s * 1.15f) * std::sin(kPi * uf) * st_scale;
        const float half_thick = (0.00150f + 0.00050f * clamp01(min_pm / (0.015f * st_scale))) *
                                 (0.55f + 0.45f * std::sin(kPi * uf)) * st_scale;
        const V3 c_mid = pa + V3{x_base, 0.0f, 0.0f} + na * mid_n;

        for (int iv = 0; iv < kV; ++iv) {
          const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_a);
          const float sph = std::sin(ph_a);
          const float free_01 = clamp01(0.5f * (sph + 1.0f));
          const float th_taper = 1.0f - 0.34f * free_01 * free_01;
          const float lx = cph * half_thick * th_taper + lat_wave * free_01 * free_01;
          const float ln = sph * half_h;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (f_col) {
            pts[idx] = collapse_ctr + V3{s * 0.0002f, ln * 0.01f, 0.0f};
            refs[idx] = V3{cph, sph, 0.0f};
            aos[idx] = 200u;
          } else {
            V3 wp = c_mid + V3{lx, 0.0f, 0.0f} + na * ln;
            if (s > 0.0f && wp.x < 0.0003f * st_scale) wp.x = 0.0003f * st_scale;
            if (s < 0.0f && wp.x > -0.0003f * st_scale) wp.x = -0.0003f * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - c_mid);
            const float ao_f = 0.64f + 0.32f * free_01 - 0.08f * clamp01(-cph * s);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 112L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
      if (!f_col) ++structs_built;
    }

    // A4. Clitoral Prepuce / Hood (`16 x 14`, LipMucosa) + Glans Clitoridis (`10 x 12`, ~5.5 mm, ReproductiveMucosa)
    {
      V3 p_cl{}, n_cl{}, t_cl{};
      eval_arch(0.28f, p_cl, n_cl, t_cl);
      const float hood_out = (0.0018f + 0.0020f * maj_f) * st_scale;

      // Glans Clitoridis (~5.5 mm width per Lloyd 2005!)
      {
        const V3 gl_c = p_cl + n_cl * (hood_out - 0.0010f * st_scale);
        const float gl_sc = f_col ? 0.03f : (0.92f + 0.14f * clit_s);
        acc.append_sculpted_pad(
            f_col ? collapse_ctr : gl_c,
            {1.0f, 0.0f, 0.0f}, t_cl,
            0.0028f * gl_sc * st_scale, 0.0035f * gl_sc * st_scale, 0.0028f * gl_sc * st_scale,
            8, 12, j_pe, j_pe, 1.0f, BoneMaterialKind::ReproductiveMucosa, 0.16f, 0.0f, 0.04f, -1e9f, 1e9f, 232u);
        if (!f_col) ++structs_built;
      }

      // Clitoral Hood (Preputium Clitoridis — arched mucocutaneous cowl over dorsal/anterior glans!)
      {
        constexpr int kU = 16, kV = 14;
        std::vector<V3> pts(static_cast<size_t>(kU * kV));
        std::vector<V3> refs(static_cast<size_t>(kU * kV));
        std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 218u);
        const float u0 = std::max(0.16f, 0.29f - 0.085f * clit_s);
        const float u1 = 0.32f;
        for (int iu = 0; iu < kU; ++iu) {
          const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
          const float u = u0 + (u1 - u0) * uf;
          V3 pa{}, na{}, ta{};
          eval_arch(u, pa, na, ta);
          // Inverted U-arch widening gracefully as it sweeps posteriorly toward bilateral labia minora roots!
          const float r_arch = (0.0032f + 0.0030f * uf) * (0.85f + 0.15f * clit_s) * st_scale;
          const float thick = (0.0018f * (1.0f - 0.28f * uf)) * st_scale;
          const V3 c_arch = pa + na * (hood_out - 0.0014f * st_scale);
          for (int iv = 0; iv < kV; ++iv) {
            const float vf = static_cast<float>(iv) / static_cast<float>(kV - 1);  // [0..1] across U-cowl
            const float ang = -0.78f * kPi + vf * 1.56f * kPi;  // sweeps from right base -> dorsal crest -> left base!
            const float lx = std::sin(ang) * r_arch;
            const float ln = std::cos(ang) * (r_arch * 0.65f + thick);
            const size_t idx = static_cast<size_t>(iu * kV + iv);
            if (f_col) {
              pts[idx] = collapse_ctr + V3{lx, ln, 0.0f} * 0.02f;
              refs[idx] = na;
              aos[idx] = 200u;
            } else {
              pts[idx] = c_arch + V3{lx, 0.0f, 0.0f} + na * ln;
              refs[idx] = norm3(V3{std::sin(ang), 0.0f, 0.0f} + na * std::max(0.25f, std::cos(ang)));
              const float edge_sh = 0.88f - 0.18f * std::pow(std::fabs(vf * 2.0f - 1.0f), 1.6f);
              aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(edge_sh * 255.0f), 128L, 240L));
            }
          }
        }
        append_verified_grid_surface(acc, pts, refs, aos, kU, kV, false,
                                     BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, 0.0f, -1.0f}, f_col);
        if (!f_col) ++structs_built;
      }

      // A5. Posterior Fourchette Crescent Bridge (`12 x 10`, LipMucosa) linking left/right labia minora posteriorly!
      {
        constexpr int kU = 12, kV = 10;
        std::vector<V3> pts(static_cast<size_t>(kU * kV));
        std::vector<V3> refs(static_cast<size_t>(kU * kV));
        std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 196u);
        const float pbody_sc = std::clamp(static_cast<float>(ph.perineal_body_length_mm) / 31.0f, 0.50f, 1.60f);
        const float u_fourch = std::clamp(0.86f - 0.06f * (pbody_sc - 1.0f), 0.78f, 0.92f);
        V3 pf{}, nf{}, tf{};
        eval_arch(u_fourch, pf, nf, tf);
        for (int iu = 0; iu < kU; ++iu) {
          const float uf = (static_cast<float>(iu) / static_cast<float>(kU - 1)) * 2.0f - 1.0f;  // [-1..+1] L-R
          const float lx = uf * 0.0068f * st_scale;
          const float bow = (1.0f - uf * uf) * 0.0022f * st_scale;
          const V3 pc = pf + V3{lx, 0.0f, 0.0f} + tf * bow + nf * (0.0018f * st_scale);
          for (int iv = 0; iv < kV; ++iv) {
            const float ph_a = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
            const float r_tube = (0.0015f + 0.0005f * (1.0f - uf * uf)) * st_scale;
            const V3 off = tf * (std::cos(ph_a) * r_tube) + nf * (std::sin(ph_a) * r_tube);
            const size_t idx = static_cast<size_t>(iu * kV + iv);
            if (f_col) {
              pts[idx] = collapse_ctr + off * 0.02f;
              refs[idx] = norm3(off);
              aos[idx] = 180u;
            } else {
              pts[idx] = pc + off;
              refs[idx] = norm3(off);
              aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.76f + 0.14f * std::sin(ph_a)) * 255.0f), 120L, 230L));
            }
          }
        }
        append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                     BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {1.0f, 0.0f, 0.0f}, f_col);
        if (!f_col) ++structs_built;
      }
    }
  }

  // ----------------------------------------------------------------------------------------------
  // PART B: MALE EXTERNAL GENITAL COMPLEX (Active when is_male; collapsed inside pelv_c on female)
  //   Grounded in Veale et al. (2015, BJU Int, n=15,521): flaccid length 9.16 cm, girth 9.31 cm
  //   (diameter 2.96 cm), plus anatomically asymmetric bi-lobed scrotum (Left 6.5 mm lower) w/
  //   midline raphe scroti — dynamically anchored to live male pubic SAT & clear of medial thighs!
  // ----------------------------------------------------------------------------------------------
  {
    const bool m_col = !is_male;
    const float len_sc = std::clamp(static_cast<float>(ph.male_flaccid_length_scale), 0.65f, 1.45f);
    const float gir_sc = std::clamp(static_cast<float>(ph.male_flaccid_girth_scale), 0.75f, 1.35f);
    const float scr_sc = std::clamp(static_cast<float>(ph.scrotal_fullness_scale), 0.65f, 1.45f);

    const float y_root = sym_c.y - 0.028f * st_scale;
    const float z_pub  = sample_pubic_z(y_root, sym_c.z + 0.032f * st_scale);
    const float z_thg  = sample_medial_thigh_z(y_root - 0.105f * st_scale, y_root - 0.025f * st_scale, z_pub - 0.022f * st_scale);

    // Scrotal sac geometry: suspended strictly INFERIOR and POSTERIOR to the penile shaft root
    // (beginning cleanly at the penoscrotal junction `y_root - 2.0 cm` and hanging naturally down
    // across the perineal crotch to `y_root - 9.2 cm` -> ZERO collar lump around the upper shaft
    // and complete seamless coverage of the perineal bridge!)
    const float scr_h = 0.072f * scr_sc * st_scale;
    const float scr_w = 0.0285f * scr_sc * st_scale;
    const float scr_d = 0.0235f * scr_sc * st_scale;
    const float scr_y_top = y_root - 0.020f * st_scale;
    const float scr_y_ctr = scr_y_top - 0.50f * scr_h;
    const float z_scr_bed = sample_pubic_z(scr_y_ctr, z_pub - 0.022f * st_scale);
    const float scr_z_ctr = std::max(z_scr_bed + 0.004f * st_scale, z_thg + scr_d * 0.56f);
    const float scr_z_ant = scr_z_ctr + scr_d;

    // B1. Bi-Lobed Asymmetric Scrotal Sac w/ Midline Raphe Scroti (`24 x 28`, SubcutaneousAdipose)
    {
      constexpr int kU = 24, kV = 28;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 218u);
      const V3 sc_ctr{0.0f, scr_y_ctr, scr_z_ctr};
      for (int iu = 0; iu < kU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0 = penoscrotal neck -> 1 = inferior pole
        const float th = kPi * (0.04f + 0.92f * u);
        const float st = std::sin(th);
        const float ct = std::cos(th);
        // Authentic pear-shaped pendulous suspension: slender penoscrotal neck (0.62x) -> full bi-lobed fundus (1.06x)!
        const float pear = 0.62f + 0.44f * smoothstep01(0.18f, 0.72f, u);
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);  // X axis (+1 Left, -1 Right)
          const float sph = std::sin(ph_v);  // Z axis (+1 Anterior, -1 Posterior)
          // Authentic scrotal asymmetry: Left testis/hemiscrotum sits ~6.0 mm lower than Right!
          const float left_w = smoothstep01(-0.15f, 0.55f, cph);
          const float left_drop = -0.0060f * scr_sc * st_scale * left_w * smoothstep01(0.25f, 0.90f, u);
          // Midline raphe scroti vertical groove separating Left & Right hemiscrota!
          const float raphe_w = std::exp(-std::pow(cph / 0.22f, 2.0f)) * smoothstep01(0.20f, 0.85f, u);
          const float rugae = 1.0f + 0.022f * std::sin(u * 14.0f * kPi + 0.6f * cph) * st;
          const float lx = st * cph * scr_w * pear * rugae;
          const float ly = ct * (0.50f * scr_h) + left_drop + 0.0032f * raphe_w * st_scale;
          const float lz = st * sph * scr_d * pear * (1.0f - 0.14f * raphe_w) * rugae;
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + V3{lx, ly, lz} * 0.015f;
            refs[idx] = norm3({cph * st, ct, sph * st});
            aos[idx] = 200u;
          } else {
            V3 wp = sc_ctr + V3{lx, ly, lz};
            // Keep superior-posterior neck seated cleanly against pubic/perineal SAT
            if (u < 0.26f && sph < 0.15f) wp.z -= 0.008f * (1.0f - u / 0.26f) * st_scale;
            pts[idx] = wp;
            refs[idx] = norm3(wp - sc_ctr);
            const float ao_f = 0.90f - 0.28f * raphe_w - 0.16f * clamp01(-sph) - 0.14f * smoothstep01(0.0f, 0.28f, 1.0f - u);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 108L, 240L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }

    // B2 & B3. Flaccid Corpus Penis Shaft (`24 x 24`, SubcutaneousAdipose) + Rounded Acorn Glans Penis (`18 x 24`, LipMucosa)
    //          Veale 2015 clinical flaccid mean: L = 9.16 cm * len_sc, R = 1.48 cm * gir_sc!
    //          Relaxed standing gravity drape curving softly downward (~74 deg) clearly IN FRONT of the scrotum!
    const float pen_len = 0.0916f * len_sc * st_scale;
    const float pen_r   = 0.0148f * gir_sc * st_scale;
    const float shaft_front_z = std::max(z_pub + 0.018f * st_scale, scr_z_ant + pen_r * 0.62f);
    const V3 p0{0.0f, y_root + 0.002f * st_scale, z_pub - 0.015f * st_scale};  // Embedded inside suprapubic root
    const V3 p1{0.0f, y_root - 0.012f * st_scale, z_pub + 0.018f * st_scale};  // Natural suspensory ligament exit
    const V3 p2{0.0f, y_root - 0.54f * pen_len,   shaft_front_z};              // Relaxed gravity drape in front of scrotum
    const V3 p3{0.0f, y_root - 0.96f * pen_len,   shaft_front_z - pen_r * 0.20f};  // Dependent apex hanging cleanly downward!

    auto eval_penis_bezier = [&](float t, V3& pt, V3& tang) {
      const float om = 1.0f - t;
      pt = p0 * (om * om * om) + p1 * (3.0f * om * om * t) + p2 * (3.0f * om * t * t) + p3 * (t * t * t);
      const V3 d = (p1 - p0) * (3.0f * om * om) + (p2 - p1) * (6.0f * om * t) + (p3 - p2) * (3.0f * t * t);
      tang = norm3(d);
    };

    // B2. Corpus Penis Shaft (`t in [0.00 .. 0.76]`)
    {
      constexpr int kU = 24, kV = 24;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 228u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);
        const float t = uf * 0.76f;
        V3 pc{}, ta{};
        eval_penis_bezier(t, pc, ta);
        const V3 ex{1.0f, 0.0f, 0.0f};
        const V3 ed = norm3(cross3(ta, ex));  // Dorsal/anterior (+Z) outward unit normal!
        // Smooth cylindrical shaft with slight root flare & soft pre-coronal neck taper
        const float r_prof = pen_r * (1.05f - 0.08f * smoothstep01(0.0f, 0.28f, uf) - 0.07f * smoothstep01(0.84f, 1.0f, uf));
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);  // lateral (+X/-X)
          const float sph = std::sin(ph_v);  // +1 = dorsal/anterior, -1 = ventral/urethral
          const float rx = r_prof * 0.97f;
          const float rd = r_prof * (sph < 0.0f ? 1.04f : 0.96f);
          const V3 off = ex * (cph * rx) + ed * (sph * rd);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + off * 0.015f;
            refs[idx] = norm3(off);
            aos[idx] = 200u;
          } else {
            pts[idx] = pc + off;
            refs[idx] = norm3(off);
            const float root_ao = 0.22f * (1.0f - smoothstep01(0.0f, 0.22f, uf));
            const float neck_ao = 0.16f * smoothstep01(0.88f, 1.0f, uf);
            const float vent_ao = 0.14f * clamp01(-sph);
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.95f - root_ao - neck_ao - vent_ao) * 255.0f), 112L, 246L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }

    // B3. Glans Penis & Soft Oblique Corona Glandis (`t in [0.75 .. 1.00]`, rounded anatomical acorn dome!)
    {
      constexpr int kU = 18, kV = 24;
      std::vector<V3> pts(static_cast<size_t>(kU * kV));
      std::vector<V3> refs(static_cast<size_t>(kU * kV));
      std::vector<uint8_t> aos(static_cast<size_t>(kU * kV), 220u);
      for (int iu = 0; iu < kU; ++iu) {
        const float uf = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0 = coronal sulcus -> 1 = rounded apex
        for (int iv = 0; iv < kV; ++iv) {
          const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
          const float cph = std::cos(ph_v);
          const float sph = std::sin(ph_v);  // +1 dorsal, -1 ventral frenulum
          // Smooth oblique anatomical corona (dorsal rim slightly proximal to ventral frenular rim)
          const float t_start = 0.745f - 0.022f * sph;
          const float t = t_start + (1.0f - t_start) * uf;
          V3 pc{}, ta{};
          eval_penis_bezier(t, pc, ta);
          const V3 ex{1.0f, 0.0f, 0.0f};
          const V3 ed = norm3(cross3(ta, ex));
          // Soft organic coronal ridge (+8% gentle swell) + rounded blunt anatomical acorn dome (pow 0.44, ZERO cone tip!)
          const float corona_swell = 1.0f + (0.075f + 0.030f * clamp01(sph)) * std::exp(-std::pow((uf - 0.22f) / 0.20f, 2.0f));
          const float neck_join = 0.91f + 0.11f * smoothstep01(0.0f, 0.22f, uf);
          const float dome = (uf < 0.22f)
                                 ? neck_join
                                 : std::pow(std::max(0.012f, std::cos((uf - 0.22f) / 0.78f * 0.5f * kPi)), 0.44f);
          const float rx = pen_r * 0.96f * corona_swell * dome;
          const float rd = pen_r * 1.02f * corona_swell * dome;
          const V3 off = ex * (cph * rx) + ed * (sph * rd);
          const size_t idx = static_cast<size_t>(iu * kV + iv);
          if (m_col) {
            pts[idx] = collapse_ctr + off * 0.015f;
            refs[idx] = norm3(off + ta * (0.3f * uf));
            aos[idx] = 200u;
          } else {
            pts[idx] = pc + off;
            refs[idx] = norm3(off + ta * (0.55f * uf * uf * pen_r));
            const float sulc_ao = 0.24f * (1.0f - smoothstep01(0.0f, 0.18f, uf));
            const float meat_ao = 0.30f * smoothstep01(0.92f, 1.0f, uf) * std::exp(-std::pow(cph / 0.26f, 2.0f));
            aos[idx] = static_cast<uint8_t>(std::clamp(std::lround((0.92f - sulc_ao - meat_ao) * 255.0f), 100L, 240L));
          }
        }
      }
      append_verified_grid_surface(acc, pts, refs, aos, kU, kV, true,
                                   BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      if (!m_col) ++structs_built;
    }
  }

  return structs_built;
}
#endif

}  // namespace

AdiposeFasciaResult attach_adipose_fascia_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const AdiposeFasciaOptions& opt) {
  AdiposeFasciaResult res{};
  res.physio = physiology::evaluate_adipose_fascia_physiology(genome, opt.physio_in);

  // Idempotent clean-up of any previous Phase 6A layers
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_adipose_or_fascia_part(p.name); }),
      skel.parts.end());

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));

  // Build FULL-RESOLUTION 3D Spatial-Hash Live Musculoskeletal & Organ Substrate Grid!
  LiveSubstrateGrid grid;
  grid.build(skel, rig, h_sc);
  res.conformed_to_live_muscles = grid.has_live_muscles;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };

  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_md = static_cast<uint8_t>(RigJointId::Mandible);

  const PartBBox* bb_head  = get_bb("Head");
  const PartBBox* bb_jaw   = get_bb("Jaw");
  const PartBBox* bb_stern = get_bb("Sternum");
  const PartBBox* bb_sac   = get_bb("Sacrum");
  const PartBBox* bb_sym   = get_bb("PubicSymphysisFibrocartilage");
  const PartBBox* bb_t5    = get_bb("T5");
  const PartBBox* bb_t12   = get_bb("T12");
  const PartBBox* bb_l3    = get_bb("L3");

  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 1.620f * h_sc, 0.010f * h_sc};
  const V3 jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmax.z}
                                : V3{0.0f, 1.390f * h_sc, 0.068f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmax.z}
                                : V3{0.0f, 1.230f * h_sc, 0.085f * h_sc};
  const V3 sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, 0.935f * h_sc, -0.065f * h_sc};
  const V3 sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, 0.875f * h_sc,  0.064f * h_sc};
  const V3 pelv_c{0.0f, 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};

  const float t12_y = bb_t12 ? bb_t12->ctr.y : (1.145f * h_sc);
  const float l3_y  = bb_l3  ? bb_l3->ctr.y  : (1.055f * h_sc);
  (void)bb_t5;

  const bool m_full  = (opt.view_mode == AdiposeFasciaViewMode::FullBody);
  const bool m_hemi  = (opt.view_mode == AdiposeFasciaViewMode::HemisectedDissection);
  const bool m_mcut  = (opt.view_mode == AdiposeFasciaViewMode::MammaryCutaway);
  const bool m_peri  = (opt.view_mode == AdiposeFasciaViewMode::PerinealFocus);
  const bool do_fas  = opt.include_deep_fascia &&
                       (m_full || m_hemi || m_peri || opt.view_mode == AdiposeFasciaViewMode::DeepFasciaOnly);
  const bool do_fac  = opt.include_facial_pads &&
                       (m_full || m_hemi || opt.view_mode == AdiposeFasciaViewMode::FacialPadsFocus);
  const bool do_tor  = opt.include_torso_sat && (m_full || m_hemi || m_mcut || m_peri);
  const bool do_mam  = opt.include_mammary_cooper && (m_full || m_hemi || m_mcut);
  const bool do_str  = opt.include_structural_visceral_pads &&
                       (m_full || opt.view_mode == AdiposeFasciaViewMode::StructuralPadsOnly);
  const bool do_lmb  = opt.include_limbs_gluteal_sat && (m_full || m_hemi || m_mcut || m_peri);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const bool do_per  = opt.include_perineal_genital && (m_full || m_peri);
#endif

  const float fas_thick = res.physio.deep_fascia_thickness_mm * 0.001f;
  const auto& sat = res.physio.sat_mm;

  TissueMeshAccum acc_fas, acc_fac, acc_tor, acc_mam, acc_str, acc_lmb;
  acc_fas.init("FMA20394", "Fascia_DeepInvesting",          BoneMaterialKind::DeepFasciaAponeurosis, 58.0f);
  acc_fac.init("FMA59763", "Adipose_FacialPads",            BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_tor.init("FMA77663", "Adipose_TorsoSubcutaneous",     BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_mam.init("FMA9601",  "Adipose_MammaryCooper",         BoneMaterialKind::SubcutaneousAdipose,  -75.0f);
  acc_str.init("FMA14069", "Adipose_StructuralVisceralPads",BoneMaterialKind::VisceralAdipose,      -88.0f);
  acc_lmb.init("FMA77664", "Adipose_LimbsGluteal",          BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  TissueMeshAccum acc_per;
  acc_per.init("FMA20462", "Adipose_PerinealGenital",       BoneMaterialKind::SubcutaneousAdipose,  -82.0f);
#endif

  // Precompute physiological mammary contour parameters once so BOTH the unified SAT manifold
  // AND `Adipose_MammaryCooper` (internal 16-lobe acinar glandular tree + 12 webbed Cooper
  // ligaments!) share exact live anatomical coordinates with ZERO seams and ZERO poke-through!
  const float vol_m3 = res.physio.mammary_vol_cm3_side * 1e-6f;
  const float mam_rx = is_male ? (0.018f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.48f) * 0.94f, 0.056f * h_sc, 0.094f * h_sc);
  const float mam_ry = is_male ? (0.016f * h_sc) : (mam_rx * 1.06f);
  const float mam_proj = is_male ? (0.0f) : std::clamp(std::cbrt(vol_m3 * 1.48f) * 0.68f, 0.032f * h_sc, 0.072f * h_sc);
  const float ptosis_m = is_male ? 0.0f : (res.physio.mammary_ptosis_mm * 0.001f);
  const float gland_sc = std::clamp(0.46f + 0.54f * (res.physio.mammary_fibroglandular_frac / 0.62f), 0.36f, 1.04f);
  // Clinical Avsar (2010) / Westreich (1997) fallback nipple position (y ~ 124 cm @ 1.74 m female,
  // 4th-5th intercostal space); overridden dynamically from live sculpted `pts_sat_intact` below!
  float mam_y_ctr = is_male ? (1.305f * h_sc) : (1.242f * h_sc - ptosis_m * 0.36f);
  float mam_x_off = (is_male ? 0.092f : 0.088f) * h_sc;
  bool used_standing_benv2 = false;

  // Authentic Mallucci & Branford (2012) 45/55 Gravity-Draped Breast Elevation Field (C2 continuous,
  // tapering seamlessly to 0 at chest wall -> ZERO glued-on oval seam, ZERO Tail-of-Spence horns,
  // ZERO high-BF slits, ZERO male chest Z-fighting!)
  auto eval_45_55_offset = [&](float u_norm, float cph, float sph) -> float {
    if (is_male || u_norm >= 1.0f) return 0.0f;
    const float u = clamp01(u_norm);
    const float c = std::cos(u * 0.5f * kPi);
    const float smooth_edge = (1.0f - smoothstep01(0.72f, 1.0f, u));
    const float lower_full = 1.0f + 0.28f * clamp01(-sph) * std::sin(u * kPi);
    const float upper_slope = 1.0f - 0.24f * clamp01(sph) * std::pow(u, 0.78f);
    const float lat_full = 1.0f + 0.07f * cph * std::sin(u * kPi);
    const float base_h = (0.42f * std::pow(std::max(0.0f, c), 1.15f) + 0.58f * c * c) * (0.35f + 0.65f * smooth_edge);
    return mam_proj * std::max(0.0f, base_h * lower_full * upper_slope * lat_full);
  };

  // Preserve intact seamless sculpted `pts_sat` (& sanitized topological `pr_clean` in FULL edition)
  // so `Adipose_MammaryCooper` and `Adipose_PerinealGenital` anchor strictly onto the live torso surface!
  std::vector<V3> pts_sat_intact;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::vector<uint8_t> pr_clean_saved;
#endif

  // ================================================================================================
  // 1 & 2. SEAMLESS STANDING WHOLE-BODY MANIFOLD (`BENV0002` / `BENV0001`)
  //    Layer A: `Fascia_DeepInvesting` — tightly shrink-wrapped to 100% of LIVE Muscles_*, Ligaments_*
  //             & Bones via 3D spatial-hash probing + geodesic Lipschitz upper envelope.
  //    Layer B: `Adipose_TorsoSubcutaneous` + `Adipose_LimbsGluteal` — ANSUR II (Gordon 2014) +
  //             Avsar (2010)/Westreich (1997) + Storchle (2018) viscoelastic standing SAT coupled live
  //             to underlying muscle hypertrophy (`SMMI`), with fat-depth low-pass relief filtering,
  //             hard Storchle non-penetration floor, and 3-ring feathered wrist/ankle/neck cuffs!
  // ================================================================================================
  if (do_fas || do_tor || do_lmb) {
    if (const auto* atlas = EnvelopeAtlas::global(); atlas && atlas->is_loaded()) {
      const size_t nv = static_cast<size_t>(atlas->num_verts_);
      const bool has_v2 = atlas->has_adiposity_basis();
      used_standing_benv2 = has_v2;
      const float w_sex = is_male ? 1.0f : 0.0f;
      const float w_age = clamp01((age_y - atlas->ref_age_young) /
                                  std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
      const float ref_h = atlas->ref_female_height_m +
                          (atlas->ref_male_height_m - atlas->ref_female_height_m) * w_sex;
      const float st_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.20f, ref_h), 0.78f, 1.28f);
      const float bf = clamp01(res.physio.effective_body_fat_fraction);

      // 1A. Evaluate standing anthropometric target `p_anthro(sex, age, bf)` AND lean substrate
      //     reference `p_ref` (close to live muscles for high-accuracy 3D spatial-hash probing!).
      std::vector<V3> p_ref(nv);
      std::vector<V3> p_anthro(nv);
      const float sm = w_sex * atlas->scale_male;
      const float sa_eff = w_age * atlas->scale_age * (is_male ? 0.42f : 1.0f);

      const float bf_lean  = is_male ? 0.10f : 0.14f;
      const float bf_mid   = is_male ? 0.16f : 0.22f;
      const float bf_heavy = is_male ? 0.28f : 0.34f;
      const float w_lean = (bf < bf_mid)
                               ? std::clamp((bf_mid - bf) / std::max(0.01f, bf_mid - bf_lean), 0.0f, 1.35f)
                               : 0.0f;
      const float w_heavy = (bf > bf_mid)
                                ? std::clamp((bf - bf_mid) / std::max(0.01f, bf_heavy - bf_mid), 0.0f, 1.45f)
                                : 0.0f;
      const auto* dl_ptr = is_male ? &atlas->d_lean_m : &atlas->d_lean_f;
      const auto* dh_ptr = is_male ? &atlas->d_heavy_m : &atlas->d_heavy_f;
      const float sl_sc = is_male ? atlas->scale_lean_m : atlas->scale_lean_f;
      const float sh_sc = is_male ? atlas->scale_heavy_m : atlas->scale_heavy_f;

      for (size_t i = 0; i < nv; ++i) {
        const float mx = atlas->pos_female[i * 3u + 0u] + static_cast<float>(atlas->d_male[i * 3u + 0u]) * sm
                         + static_cast<float>(atlas->d_age[i * 3u + 0u]) * sa_eff;
        const float my = atlas->pos_female[i * 3u + 1u] + static_cast<float>(atlas->d_male[i * 3u + 1u]) * sm
                         + static_cast<float>(atlas->d_age[i * 3u + 1u]) * sa_eff;
        const float mz = atlas->pos_female[i * 3u + 2u] + static_cast<float>(atlas->d_male[i * 3u + 2u]) * sm
                         + static_cast<float>(atlas->d_age[i * 3u + 2u]) * sa_eff;
        if (has_v2) {
          const float dlx = static_cast<float>((*dl_ptr)[i * 3u + 0u]) * sl_sc;
          const float dly = static_cast<float>((*dl_ptr)[i * 3u + 1u]) * sl_sc;
          const float dlz = static_cast<float>((*dl_ptr)[i * 3u + 2u]) * sl_sc;
          const float dhx = static_cast<float>((*dh_ptr)[i * 3u + 0u]) * sh_sc;
          const float dhy = static_cast<float>((*dh_ptr)[i * 3u + 1u]) * sh_sc;
          const float dhz = static_cast<float>((*dh_ptr)[i * 3u + 2u]) * sh_sc;
          p_ref[i] = {(mx + dlx) * st_scale, (my + dly) * st_scale, (mz + dlz) * st_scale};
          p_anthro[i] = {(mx + dlx * w_lean + dhx * w_heavy) * st_scale,
                         (my + dly * w_lean + dhy * w_heavy) * st_scale,
                         (mz + dlz * w_lean + dhz * w_heavy) * st_scale};
        } else {
          p_ref[i] = {mx * st_scale, my * st_scale, mz * st_scale};
          p_anthro[i] = p_ref[i];
        }
      }

      // Build manifold adjacency + cuff boundary ring distances (0=cuff border, 1..3=feathered collar)
      std::vector<std::vector<uint32_t>> adj(nv);
      std::unordered_map<uint64_t, int> ecnt;
      ecnt.reserve(atlas->indices.size());
      auto ek = [](uint32_t u, uint32_t v) -> uint64_t {
        if (u > v) std::swap(u, v);
        return (static_cast<uint64_t>(u) << 32u) | static_cast<uint64_t>(v);
      };
      for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
        const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
        ecnt[ek(a, b)]++; ecnt[ek(b, c)]++; ecnt[ek(c, a)]++;
      }
      std::vector<uint8_t> is_cuff(nv, 0u);
      std::vector<uint8_t> cuff_ring(nv, 255u);
      for (const auto& [k, c] : ecnt) {
        if (c == 1) {
          const uint32_t u = static_cast<uint32_t>(k >> 32u);
          const uint32_t v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
          is_cuff[u] = 1u; is_cuff[v] = 1u;
          cuff_ring[u] = 0u; cuff_ring[v] = 0u;
        }
      }
      for (uint8_t r = 0u; r < 4u; ++r) {
        std::vector<uint8_t> nxt_r = cuff_ring;
        for (size_t i = 0; i < nv; ++i) {
          if (cuff_ring[i] != 255u) continue;
          for (uint32_t nb : adj[i]) {
            if (cuff_ring[nb] == r) { nxt_r[i] = static_cast<uint8_t>(r + 1u); break; }
          }
        }
        cuff_ring.swap(nxt_r);
      }

      // Exact Topological Connected-Component Leg & Joint Sanitizer (`pr_clean`, `ja_clean`, `jb_clean`):
      // Left leg (2,082 verts) and Right leg (2,082 verts) are 100% disjoint connected components across
      // ALL (pr==3 || pr==4) vertices! Sanitizing BOTH part_region AND joint_id_a/b per connected leg
      // eliminates 100% of misclassified medial thigh/knee vertices (64 per side!) -> ZERO cross-leg
      // webbed triangles in abducted/walking/running/squatting poses AND ZERO standing thigh fins!
      std::vector<uint8_t> pr_clean = atlas->part_region;
      {
        std::vector<uint8_t> vis(nv, 0u);
        std::vector<uint32_t> q;
        q.reserve(2560u);
        for (size_t i = 0; i < nv; ++i) {
          if (vis[i] || (pr_clean[i] != 3u && pr_clean[i] != 4u)) continue;
          q.clear();
          q.push_back(static_cast<uint32_t>(i));
          vis[i] = 1u;
          double sx_comp = 0.0;
          for (size_t head = 0; head < q.size(); ++head) {
            const uint32_t u = q[head];
            sx_comp += static_cast<double>(p_anthro[u].x);
            for (uint32_t nb : adj[u]) {
              if (!vis[nb] && (pr_clean[nb] == 3u || pr_clean[nb] == 4u)) {
                vis[nb] = 1u;
                q.push_back(nb);
              }
            }
          }
          const uint8_t side_pr = (q.size() < 16u) ? 0u : ((sx_comp >= 0.0) ? 3u : 4u);
          for (uint32_t u : q) pr_clean[u] = side_pr;
        }
      }
      std::vector<uint8_t> ja_clean = atlas->joint_id_a;
      std::vector<uint8_t> jb_clean = atlas->joint_id_b;
      {
        const uint8_t j_pe_u = static_cast<uint8_t>(RigJointId::PelvisRoot);
        const uint8_t j_tl = static_cast<uint8_t>(RigJointId::ThighL);
        const uint8_t j_tr = static_cast<uint8_t>(RigJointId::ThighR);
        const uint8_t j_ll = static_cast<uint8_t>(RigJointId::LowerLegL);
        const uint8_t j_lr = static_cast<uint8_t>(RigJointId::LowerLegR);
        const uint8_t j_fl = static_cast<uint8_t>(RigJointId::FootL);
        const uint8_t j_fr = static_cast<uint8_t>(RigJointId::FootR);
        auto fix_to_L = [&](uint8_t j) -> uint8_t {
          if (j == j_tr) return j_tl;
          if (j == j_lr) return j_ll;
          if (j == j_fr) return j_fl;
          return j;
        };
        auto fix_to_R = [&](uint8_t j) -> uint8_t {
          if (j == j_tl) return j_tr;
          if (j == j_ll) return j_lr;
          if (j == j_fl) return j_fr;
          return j;
        };
        for (size_t i = 0; i < nv; ++i) {
          if (pr_clean[i] == 3u) {
            ja_clean[i] = fix_to_L(ja_clean[i]);
            jb_clean[i] = fix_to_L(jb_clean[i]);
          } else if (pr_clean[i] == 4u) {
            ja_clean[i] = fix_to_R(ja_clean[i]);
            jb_clean[i] = fix_to_R(jb_clean[i]);
          } else if (pr_clean[i] == 0u && std::fabs(p_anthro[i].x) < 0.015f * st_scale && p_anthro[i].y < 0.85f * st_scale) {
            if (ja_clean[i] == j_tl || ja_clean[i] == j_tr) ja_clean[i] = j_pe_u;
            if (jb_clean[i] == j_tl || jb_clean[i] == j_tr) jb_clean[i] = j_pe_u;
          }
        }
      }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      pr_clean_saved = pr_clean;
#endif

      auto n_ref = compute_mesh_normals(p_ref, atlas->indices);
      if (!has_v2) {
        // Legacy BENV0001 only: remove supine MRI-table lateral hip/gluteal indentation folds
        std::vector<uint8_t> is_fold(nv, 0u);
        for (size_t i = 0; i < nv; ++i) {
          const uint8_t pr = atlas->part_region[i];
          if ((pr == 0u || pr == 3u || pr == 4u) &&
              p_ref[i].y > 0.68f * st_scale && p_ref[i].y < 1.15f * st_scale &&
              std::fabs(p_ref[i].x) > 0.055f * st_scale) {
            const float sx = (p_ref[i].x >= 0.0f) ? 1.0f : -1.0f;
            const V3 rad = norm3({p_ref[i].x, 0.0f, p_ref[i].z + 0.030f * st_scale});
            if (dot3(n_ref[i], rad) < 0.22f || n_ref[i].x * sx < -0.08f) {
              is_fold[i] = 1u;
            }
          }
        }
        for (int grow = 0; grow < 3; ++grow) {
          std::vector<uint8_t> nxt_f = is_fold;
          for (size_t i = 0; i < nv; ++i) {
            if (is_fold[i]) continue;
            for (uint32_t nb : adj[i]) {
              if (is_fold[nb]) { nxt_f[i] = 1u; break; }
            }
          }
          is_fold.swap(nxt_f);
        }
        for (int p = 0; p < 36; ++p) {
          std::vector<V3> nxt = p_ref;
          for (size_t i = 0; i < nv; ++i) {
            if (!is_fold[i] || is_cuff[i] || adj[i].empty()) continue;
            V3 avg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : adj[i]) avg = avg + p_ref[nb];
            avg = avg * (1.0f / static_cast<float>(adj[i].size()));
            nxt[i] = lerp3(p_ref[i], avg, 0.70f);
          }
          p_ref.swap(nxt);
        }
        n_ref = compute_mesh_normals(p_ref, atlas->indices);
      }

      // Build smooth, guaranteed-outward radial probe normals `n_probe` across torso, legs, AND arms
      // (with horizontal radial normal enforcement on wrist/ankle cuffs so cuff rings NEVER generate shark-fins!)
      std::vector<V3> n_probe = n_ref;
      for (int p = 0; p < 6; ++p) {
        std::vector<V3> nxt = n_probe;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          const uint8_t pr = atlas->part_region[i];
          if ((pr == 1u || pr == 2u) && p >= 3) continue;
          V3 s = n_probe[i] * 2.0f;
          for (uint32_t nb : adj[i]) {
            if ((atlas->part_region[nb] == 1u || atlas->part_region[nb] == 2u) != (pr == 1u || pr == 2u)) continue;
            s = s + n_probe[nb];
          }
          nxt[i] = norm3(s);
        }
        n_probe.swap(nxt);
      }
      for (size_t i = 0; i < nv; ++i) {
        const uint8_t pr = pr_clean[i];
        // Legacy BENV0001 supine-MRI lateral-hip fold normal correction ONLY!
        // MUST NOT run on standing BENV0002 where natural lumbar lordosis reaches z = -3.8 cm
        // (adding +3.0 cm twisted posterior lumbar normals sideways, causing horizontal waist tears!).
        if (!has_v2 && (pr == 0u || pr == 3u || pr == 4u) &&
            p_ref[i].y > 0.68f * st_scale && p_ref[i].y < 1.15f * st_scale &&
            std::fabs(p_ref[i].x) > 0.055f * st_scale) {
          const V3 rad = norm3({p_ref[i].x, 0.0f, p_ref[i].z + 0.030f * st_scale});
          if (dot3(n_probe[i], rad) < 0.55f) {
            n_probe[i] = norm3(lerp3(n_probe[i], rad, 0.82f));
          }
        }
        // Divergence-free posterior-trunk normal regularization on concave lumbar lordosis & spinal furrow:
        // Prevents parallel-offset swallowtail caustics (horizontal waist crease at y~1.05m & vertical spinal
        // slit) when offsetting outward by 6-8 cm onto live posterior trunk erector/latissimus muscles!
        if (has_v2 && pr == 0u && p_ref[i].z < -0.015f * st_scale &&
            p_ref[i].y > 0.82f * st_scale && p_ref[i].y < 1.50f * st_scale) {
          n_probe[i].y *= 0.18f;
          if (p_ref[i].x > 0.004f * st_scale && n_probe[i].x < 0.0f) n_probe[i].x = 0.0f;
          if (p_ref[i].x < -0.004f * st_scale && n_probe[i].x > 0.0f) n_probe[i].x = 0.0f;
          if (len3(n_probe[i]) > 1e-5f) n_probe[i] = norm3(n_probe[i]);
        }
        // Sanitize open wrist/ankle/neck cuff boundary normals so they stay purely radial (NEVER vertical -Y!)
        if (is_cuff[i] && (pr == 1u || pr == 2u || pr == 3u || pr == 4u)) {
          V3 horiz{n_probe[i].x, 0.0f, n_probe[i].z};
          if (len3(horiz) > 0.15f) {
            n_probe[i] = norm3(horiz);
          }
        }
      }

      // 1B. LIVE 3D SPATIAL-HASH SHRINK-WRAP onto ALL live underlying Muscles_*, Ligaments_* & Bones!
      //     Adaptive lateral probe tube (`6.8 mm` on slender forearms/wrists, `8.5 mm` lower legs,
      //     `11-15 mm` upper arms/thighs/torso) prevents forearm/ankle over-inflation while capturing
      //     100% of SMMI=11.4 hypertrophy and deep standing lumbar back musculature (`s_out = 9.0 cm`)!
      std::vector<float> s_raw(nv, 0.0f);
      std::vector<uint8_t> has_hit(nv, 0u);
      for (size_t i = 0; i < nv; ++i) {
        float sh = 0.0f;
        const uint8_t pr = pr_clean[i];
        float cyl_r = 0.0150f * st_scale;
        if (pr == 1u || pr == 2u) {
          cyl_r = (p_ref[i].y < 1.08f * st_scale) ? (0.0068f * st_scale) : (0.0110f * st_scale);
        } else if (pr == 3u || pr == 4u) {
          cyl_r = (p_ref[i].y < 0.45f * st_scale) ? (0.0085f * st_scale) : (0.0130f * st_scale);
        }
        float s_in = (pr == 0u) ? (-0.062f * st_scale) : ((pr == 3u || pr == 4u) ? (-0.048f * st_scale) : (-0.032f * st_scale));
        float s_out = (pr == 0u) ? ((n_probe[i].z < -0.25f) ? (0.090f * st_scale) : (0.062f * st_scale))
                                 : ((pr == 3u || pr == 4u) ? (0.052f * st_scale) : (0.046f * st_scale));
        // Protect the ENTIRE anterior-inferior pubic-perineal arch on BOTH Male and Female so downward
        // `-Y` probes NEVER hit upper medial thigh muscles and drag the crotch 8 cm downward!
        const bool is_perineal_mid = (pr == 0u && std::fabs(p_ref[i].x) < 0.060f * st_scale &&
                                      p_ref[i].y < 0.855f * st_scale &&
                                      p_ref[i].z < 0.088f * st_scale);
        if (is_cuff[i]) {
          s_in = -0.022f * st_scale;
          s_out = 0.014f * st_scale;
        } else if (is_perineal_mid) {
          s_in = is_male ? (-0.012f * st_scale) : (-0.008f * st_scale);
          s_out = is_male ? (0.012f * st_scale) : (0.008f * st_scale);
        } else if (pr == 1u || pr == 2u) {
          const float side_s = (pr == 1u) ? 1.0f : -1.0f;
          if (n_probe[i].x * side_s < -0.20f && p_ref[i].y > 1.14f * st_scale && p_ref[i].y < 1.33f * st_scale) {
            s_out = 0.012f * st_scale;
          }
        } else if (pr == 0u && std::fabs(p_ref[i].x) > 0.115f * st_scale &&
                   p_ref[i].y > 1.14f * st_scale && p_ref[i].y < 1.34f * st_scale &&
                   n_probe[i].x * (p_ref[i].x >= 0.0f ? 1.0f : -1.0f) > 0.35f) {
          s_out = 0.026f * st_scale;
        }
        if (grid.probe_live_surface(p_ref[i], n_probe[i], pr, cyl_r, s_in, s_out, sh)) {
          s_raw[i] = std::max(sh, s_in);
          has_hit[i] = 1u;
        }
      }

      // Converged harmonic diffusion across ANY non-hit pocket (breaks early once 100% of vertices are resolved ->
      // ZERO un-shrunk `s_sub = 0.0` islands anywhere on lateral hips or deep axillary vault!)
      std::vector<float> s_sub = s_raw;
      for (int p = 0; p < 28; ++p) {
        std::vector<float> nxt = s_sub;
        std::vector<uint8_t> nhit = has_hit;
        size_t missing = 0u;
        for (size_t i = 0; i < nv; ++i) {
          if (has_hit[i] || adj[i].empty()) continue;
          ++missing;
          float sum = 0.0f;
          int cnt = 0;
          for (uint32_t nb : adj[i]) {
            if (has_hit[nb]) { sum += s_sub[nb]; ++cnt; }
          }
          if (cnt > 0) {
            nxt[i] = sum / static_cast<float>(cnt);
            nhit[i] = 1u;
          }
        }
        s_sub.swap(nxt);
        has_hit.swap(nhit);
        if (missing == 0u) break;
      }

      // 5 gentle outlier-spike suppression passes on `s_sub` (eliminates isolated grazing jump spikes on
      // male pectoralis/clavicle/axilla/scapula BEFORE geodesic propagation while preserving muscle bellies!)
      for (int p = 0; p < 5; ++p) {
        std::vector<float> nxt = s_sub;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          float avg = 0.0f;
          for (uint32_t nb : adj[i]) avg += s_sub[nb];
          avg /= static_cast<float>(adj[i].size());
          const float diff = s_sub[i] - avg;
          const float cap = 0.0055f * st_scale;
          if (std::fabs(diff) > cap) {
            nxt[i] = avg + std::clamp(diff, -cap, cap);
          }
        }
        s_sub.swap(nxt);
      }

      // Geodesic Upper-Envelope Lipschitz Slope Propagation (`s_sub[i] >= s_sub[nb] - slope * edge_len`):
      // Prevents torn gluteal/thigh cliffs without inflating slender distal forearms/wrists or hiding
      // trunk muscle contraction on low-SMMI subjects!
      const int lip_passes = has_v2 ? 9 : 16;
      for (int p = 0; p < lip_passes; ++p) {
        std::vector<float> nxt = s_sub;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty() || is_cuff[i]) continue;
          const uint8_t pr = pr_clean[i];
          const uint8_t sid = atlas->sat_region_id[i];
          const bool is_perineal_mid = (pr == 0u && std::fabs(p_ref[i].x) < 0.060f * st_scale &&
                                        p_ref[i].y < 0.855f * st_scale && p_ref[i].z < 0.088f * st_scale);
          if (is_perineal_mid) continue;
          const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
          float max_slope = 0.48f + 0.38f * cr;
          if (sid == 10u || sid == 8u || cuff_ring[i] <= 3u) max_slope = 0.96f;
          float best = s_sub[i];
          for (uint32_t nb : adj[i]) {
            const uint8_t pr_nb = pr_clean[nb];
            // Never propagate across the separate arm/torso axillary fold boundary
            if ((pr == 1u || pr == 2u) != (pr_nb == 1u || pr_nb == 2u)) continue;
            const float el = len3(p_ref[i] - p_ref[nb]);
            best = std::max(best, s_sub[nb] - max_slope * el);
          }
          nxt[i] = best;
        }
        s_sub.swap(nxt);
      }

      // 1C. DEEP INVESTING FASCIA (`Fascia_DeepInvesting`):
      //     Tightly hugs EVERY live muscle belly (+1.8 mm clearance + fascial thickness; thin 1.5 mm
      //     tendon retinaculum on distal forearms/wrists & cuffs!) while preserving crisp grooves!
      const float min_fas_clear = 0.0018f * st_scale + fas_thick;
      std::vector<float> v_fas_clear(nv, min_fas_clear);
      for (size_t i = 0; i < nv; ++i) {
        const uint8_t sid = atlas->sat_region_id[i];
        const bool is_lat_deltoid = (p_ref[i].y > 1.24f * st_scale && std::fabs(p_ref[i].x) > 0.165f * st_scale);
        if (sid == 10u || cuff_ring[i] <= 2u || is_lat_deltoid) {
          v_fas_clear[i] = 0.0008f * st_scale + fas_thick * 0.50f;
        }
      }
      std::vector<float> s_fas(nv);
      for (size_t i = 0; i < nv; ++i) {
        s_fas[i] = s_sub[i] + v_fas_clear[i];
      }
      for (int p = 0; p < 8; ++p) {
        std::vector<float> nxt = s_fas;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          float avg = 0.0f;
          for (uint32_t nb : adj[i]) avg += s_fas[nb];
          avg /= static_cast<float>(adj[i].size());
          const float blended = 0.34f * s_fas[i] + 0.66f * avg;
          nxt[i] = std::max(blended, s_sub[i] + v_fas_clear[i]);
        }
        s_fas.swap(nxt);
      }
      std::vector<V3> pts_fas(nv);
      for (size_t i = 0; i < nv; ++i) {
        pts_fas[i] = p_ref[i] + n_probe[i] * s_fas[i];
      }
      // 2 cycles of damped Taubin polish (+0.30 / -0.26 — unconditionally stable on fine areola stars!)
      // strictly respecting live muscle floor + gentle tangential XZ smoothing on open cuff loops!
      for (int cyc = 0; cyc < 2; ++cyc) {
        for (float lam : {0.30f, -0.26f}) {
          std::vector<V3> nxt = pts_fas;
          for (size_t i = 0; i < nv; ++i) {
            if (adj[i].empty()) continue;
            if (is_cuff[i]) {
              if (lam > 0.0f) {
                V3 avg{0.0f, 0.0f, 0.0f};
                int cnt = 0;
                for (uint32_t nb : adj[i]) {
                  if (is_cuff[nb]) { avg = avg + pts_fas[nb]; ++cnt; }
                }
                if (cnt > 0) {
                  avg = avg * (1.0f / static_cast<float>(cnt));
                  nxt[i] = {lerp3(pts_fas[i], avg, 0.35f).x, pts_fas[i].y, lerp3(pts_fas[i], avg, 0.35f).z};
                }
              }
              continue;
            }
            V3 avg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : adj[i]) avg = avg + pts_fas[nb];
            avg = avg * (1.0f / static_cast<float>(adj[i].size()));
            V3 cand = pts_fas[i] + (avg - pts_fas[i]) * lam;
            const float sc = dot3(cand - p_ref[i], n_probe[i]);
            cand = (sc >= s_sub[i] + v_fas_clear[i]) ? cand : (cand + n_probe[i] * (s_sub[i] + v_fas_clear[i] - sc));
            // Keep Deep Investing Fascia strictly on its own side of x = 0 without pushing laterally into
            // medial Gracilis/Adductor muscles (`>= 1.6 mm` keeps full muscle coverage AND prevents thigh crossing!)
            if (pr_clean[i] == 3u && cand.x <  0.0016f * st_scale) cand.x =  0.0016f * st_scale;
            if (pr_clean[i] == 4u && cand.x > -0.0016f * st_scale) cand.x = -0.0016f * st_scale;
            nxt[i] = cand;
          }
          pts_fas.swap(nxt);
        }
      }
      const auto nrm_fas = compute_mesh_normals(pts_fas, atlas->indices);
      const auto ao_fas = bake_manifold_crevice_ao(pts_fas, nrm_fas, adj, atlas->crease_tether, 0.28f, 92.0f);

      if (do_fas) {
        emit_unified_manifold_subset(
            *atlas, pr_clean, ja_clean, jb_clean, pts_fas, nrm_fas, ao_fas,
            BoneMaterialKind::DeepFasciaAponeurosis, -1, false, acc_fas);
      }

      // 1D. SUBCUTANEOUS ADIPOSE (`Adipose_TorsoSubcutaneous` + `Adipose_LimbsGluteal`):
      //     In BENV0002 mode: starts directly from standing ANSUR II + Avsar/Westreich `p_anthro`,
      //     couples LIVE underlying muscle hypertrophy/atrophy (`pts_fas` delta) through a fat-depth
      //     viscoelastic low-pass filter, enforces hard Storchle (2018) minimum clearance over `pts_fas`
      //     (ZERO muscle/bone poke-through!), feathers wrist/ankle/neck cuffs smoothly to 1.0 mm, and
      //     auto-locks `Adipose_MammaryCooper` + `a09` cutaway onto the live standing breast apex!
      if (do_tor || do_lmb) {
        std::vector<V3> pts_sat(nv);
        std::vector<float> imf_shadow(nv, 0.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
        std::vector<float> perineal_shadow(nv, 0.0f);
#endif

        if (has_v2) {
          auto n_anthro = compute_mesh_normals(p_anthro, atlas->indices);
          // Match divergence-free posterior-trunk direction on `n_anthro` so lumbar/spinal SAT displacement
          // NEVER develops horizontal waist or vertical midline swallowtail folds!
          for (size_t i = 0; i < nv; ++i) {
            if (pr_clean[i] == 0u && p_anthro[i].z < -0.015f * st_scale &&
                p_anthro[i].y > 0.82f * st_scale && p_anthro[i].y < 1.50f * st_scale) {
              n_anthro[i].y *= 0.18f;
              if (p_anthro[i].x > 0.004f * st_scale && n_anthro[i].x < 0.0f) n_anthro[i].x = 0.0f;
              if (p_anthro[i].x < -0.004f * st_scale && n_anthro[i].x > 0.0f) n_anthro[i].x = 0.0f;
              if (len3(n_anthro[i]) > 1e-5f) n_anthro[i] = norm3(n_anthro[i]);
            }
          }
          // Decompose live musculoskeletal displacement relative to lean reference (plus regional
          // skin+lean-SAT baseline offset so average-SMMI adults sit at exact ANSUR II girths!)
          // into macro girth change (`s_macro`) vs fine muscular relief (`s_detail`), with full
          // unclipped 1:1 volume coupling + mass-conservation lean-mass SAT scaling at constant BF%!
          std::vector<float> s_fas_rel(nv, 0.0f);
          std::vector<float> t_anthro(nv, 0.004f);
          const float smmi_cur = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.2, 14.5));
          const float smmi_ref = is_male ? 9.2f : 7.6f;
          // At constant BF%, fat mass scales with lean mass (`m_fat = m_lean * BF/(1-BF)`),
          // producing a subtle physical volume shift proportional to `(smmi/smmi_ref)^0.30 - 1` (0 at baseline!).
          const float smmi_mass_shift_m = (std::pow(smmi_cur / smmi_ref, 0.30f) - 1.0f) * (0.018f + 0.045f * bf) * st_scale;
          for (size_t i = 0; i < nv; ++i) {
            const uint8_t sid = atlas->sat_region_id[i];
            float lean_neutral = 0.0088f * st_scale;
            if (sid == 10u || sid == 11u) lean_neutral = 0.0012f * st_scale;
            else if (sid == 8u || sid == 9u) lean_neutral = 0.0042f * st_scale;
            else if (sid == 4u || sid == 5u) lean_neutral = (is_male ? 0.0135f : 0.0110f) * st_scale;
            s_fas_rel[i] = std::clamp(dot3(pts_fas[i] - p_ref[i], n_anthro[i]) + lean_neutral,
                                      -0.060f * st_scale, 0.068f * st_scale);
            t_anthro[i] = std::max(0.0012f, dot3(p_anthro[i] - pts_fas[i], n_anthro[i]));
          }
          std::vector<float> s_macro = s_fas_rel;
          const int macro_passes = static_cast<int>(std::clamp(std::lround(7.0f + bf * 20.0f), 7L, 16L));
          for (int p = 0; p < macro_passes; ++p) {
            std::vector<float> nxt = s_macro;
            for (size_t i = 0; i < nv; ++i) {
              if (adj[i].empty()) continue;
              float sum = s_macro[i] * 2.0f;
              for (uint32_t nb : adj[i]) sum += s_macro[nb];
              nxt[i] = sum / static_cast<float>(adj[i].size() + 2u);
            }
            s_macro.swap(nxt);
          }

          // Per-vertex minimum clinical Storchle (2018) clearance floor (`>= 0.9 mm` at cuffs,
          // `1.0 mm` distal wrist, `2.6 mm` proximal elbow/forearm, `4.0 mm` posterior lumbar/back +
          // convex-only 1-ring chord sagitta guard -> ZERO lumbar or elbow fascia poke-through while
          // preserving razor-crisp concave spinal/gluteal/inframammary creases!).
          std::vector<float> min_clear(nv, 0.0020f);
          const float liped_l = std::clamp(opt.physio_in.lipedema_severity_01, 0.0f, 1.0f);
          const auto& ph = genome.phenotype;
          const float eff_cup_delta = std::clamp(static_cast<float>(ph.breast_volume_scale) * opt.physio_in.bra_cup_scale, 0.45f, 2.20f) - 1.0f;
          const float gyn_and = std::clamp(static_cast<float>(ph.gynoid_android_bias), -1.0f, 1.0f);
          const float waist_tap = std::clamp(static_cast<float>(ph.waist_taper_bias), -1.0f, 1.0f);
          const float glute_sc = std::clamp(static_cast<float>(ph.gluteal_projection_scale), 0.65f, 1.55f) - 1.0f;
          const float thigh_sc = std::clamp(static_cast<float>(ph.thigh_fullness_scale), 0.75f, 1.35f) - 1.0f;
          const float b_ptos_b = std::clamp(static_cast<float>(ph.breast_ptosis_bias), -0.50f, 1.50f);
          const float b_up_b   = std::clamp(static_cast<float>(ph.breast_upper_pole_bias), -1.0f, 1.0f);

          for (size_t i = 0; i < nv; ++i) {
            const uint8_t pr = pr_clean[i];
            const uint8_t sid = atlas->sat_region_id[i];
            const float lm = static_cast<float>(atlas->landmark_thin[i]) / 255.0f;
            float cuff_f = 1.0f;
            if (cuff_ring[i] == 0u) cuff_f = 0.0f;
            else if (cuff_ring[i] == 1u) cuff_f = 0.28f;
            else if (cuff_ring[i] == 2u) cuff_f = 0.64f;
            else if (cuff_ring[i] == 3u) cuff_f = 0.90f;

            const bool is_lat_deltoid = (p_anthro[i].y > 1.24f * st_scale && std::fabs(p_anthro[i].x) > 0.165f * st_scale);
            const bool is_post_trunk = (pr == 0u && p_anthro[i].z < -0.015f * st_scale &&
                                        p_anthro[i].y > 0.86f * st_scale && p_anthro[i].y < 1.50f * st_scale);
            const bool is_male_groin = (is_male && (pr == 0u || pr == 3u || pr == 4u) &&
                                        std::fabs(p_anthro[i].x) < 0.068f * st_scale &&
                                        p_anthro[i].y > 0.72f * st_scale &&
                                        p_anthro[i].y < sym_c.y + 0.025f * st_scale &&
                                        p_anthro[i].z > -0.030f * st_scale);
            const bool is_fem_groin = (!is_male && (pr == 3u || pr == 4u) &&
                                       std::fabs(p_anthro[i].x) < 0.068f * st_scale &&
                                       p_anthro[i].y > 0.72f * st_scale &&
                                       p_anthro[i].y < 0.85f * st_scale &&
                                       p_anthro[i].z > -0.045f * st_scale);
            float floor_m = 0.0024f;
            if (sid == 10u) {
              // Slender 1.0 mm wrist cuff smoothly rising to 2.6 mm around the high-curvature elbow olecranon!
              const float elb_w = smoothstep01(0.90f * st_scale, 0.99f * st_scale, p_anthro[i].y);
              floor_m = 0.0010f + 0.0016f * elb_w;
            } else if (is_post_trunk) {
              floor_m = 0.0052f;
            } else if (is_male_groin) {
              floor_m = 0.0058f;
            } else if (is_fem_groin) {
              floor_m = 0.0048f;
            } else if (is_lat_deltoid) {
              floor_m = 0.0020f;
            } else if (sid == 8u || sid == 11u) {
              floor_m = 0.0016f;
            } else if (sid == 3u) {
              floor_m = 0.0040f;
            }
            floor_m *= (0.90f + 0.58f * clamp01((bf - 0.12f) / 0.24f));
            const float lm_atten = (is_post_trunk || is_male_groin) ? 0.16f : 0.42f;
            floor_m = floor_m * (1.0f - lm_atten * lm) + ((is_post_trunk || is_male_groin) ? 0.0034f : 0.0011f) * (lm_atten * lm);
            // Convex-only 1-ring chord sagitta guard (covers convex fascial peaks on back/elbow without filling concave grooves!)
            if (!adj[i].empty() && cuff_ring[i] > 1u) {
              float avg_dn = 0.0f;
              for (uint32_t nb : adj[i]) avg_dn += dot3(pts_fas[nb] - pts_fas[i], n_anthro[i]);
              avg_dn /= static_cast<float>(adj[i].size());
              if (avg_dn < -0.0002f) {
                floor_m += std::clamp(-0.62f * avg_dn, 0.0f, 0.0026f);
              }
            }
            if (cuff_ring[i] <= 1u) floor_m = std::min(floor_m, 0.0009f);
            min_clear[i] = floor_m;

            // Smooth C2 female breast weight mask (ZERO rectangular step shelves under the breast!)
            const float bw_y = smoothstep01(1.04f * st_scale, 1.16f * st_scale, p_anthro[i].y) *
                               (1.0f - smoothstep01(1.30f * st_scale, 1.40f * st_scale, p_anthro[i].y));
            const float bw_x = smoothstep01(0.005f * st_scale, 0.042f * st_scale, std::fabs(p_anthro[i].x)) *
                               (1.0f - smoothstep01(0.145f * st_scale, 0.205f * st_scale, std::fabs(p_anthro[i].x)));
            const float bw_z = smoothstep01(0.002f * st_scale, 0.055f * st_scale, p_anthro[i].z);
            const float breast_w = (!is_male && pr == 0u) ? (bw_y * bw_x * bw_z) : 0.0f;

            // Smooth lateral deltoid taper so natural shoulder contour stays slender (no double-counting
            // when live deltoid muscle already protrudes slightly wider than lean reference!)
            const float delt_w = smoothstep01(1.22f * st_scale, 1.32f * st_scale, p_anthro[i].y) *
                                 smoothstep01(0.155f * st_scale, 0.205f * st_scale, std::fabs(p_anthro[i].x));

            const float s_mac = s_macro[i];
            const float s_det = s_fas_rel[i] - s_mac;
            const float det_atten = grid.has_live_muscles
                                        ? (std::exp(-t_anthro[i] / 0.0115f) * (0.36f * (1.0f - 0.92f * breast_w)))
                                        : 0.0f;
            const float out_gain = (1.00f - 0.45f * breast_w) * (1.00f - 0.42f * delt_w);
            const float base_in = (sid == 10u) ? 0.45f : 1.00f;
            const float in_gain = grid.has_live_muscles ? (base_in * (1.0f - 0.94f * breast_w)) : 0.0f;
            const float mass_w = (sid == 10u || sid == 11u) ? 0.15f : (1.00f - 0.85f * breast_w);
            float live_shift = ((s_mac >= 0.0f) ? (s_mac * out_gain) : (s_mac * in_gain))
                               + s_det * det_atten + smmi_mass_shift_m * mass_w * (1.0f - 0.60f * lm);

            if (liped_l > 0.01f && (pr == 3u || pr == 4u || sid == 5u)) {
              live_shift += 0.016f * liped_l * st_scale * smoothstep01(0.14f * st_scale, 0.28f * st_scale, p_anthro[i].y);
            }

            // Parametric Adult Somatotype & Mammary Biodiversity Morphs (exact 0.0 at neutral baseline!)
            if (std::fabs(waist_tap) > 0.01f && pr == 0u) {
              const float wy = std::exp(-std::pow((p_anthro[i].y - 1.085f * st_scale) / (0.068f * st_scale), 2.0f));
              const float lat_w = 0.45f + 0.55f * smoothstep01(0.035f * st_scale, 0.105f * st_scale, std::fabs(p_anthro[i].x));
              live_shift += (-0.018f * waist_tap) * wy * lat_w * st_scale;
            }
            if (std::fabs(gyn_and) > 0.01f) {
              const float hip_band = std::exp(-std::pow((p_anthro[i].y - 0.875f * st_scale) / (0.110f * st_scale), 2.0f));
              const float abd_band = std::exp(-std::pow((p_anthro[i].y - 1.080f * st_scale) / (0.105f * st_scale), 2.0f)) *
                                     smoothstep01(-0.02f * st_scale, 0.05f * st_scale, p_anthro[i].z);
              if (pr == 0u || pr == 3u || pr == 4u) {
                live_shift += (-0.014f * gyn_and * hip_band + 0.013f * gyn_and * abd_band) * st_scale;
              }
            }
            if (std::fabs(glute_sc) > 0.01f && (pr == 0u || pr == 3u || pr == 4u)) {
              const float gl_y = smoothstep01(0.75f * st_scale, 0.83f * st_scale, p_anthro[i].y) *
                                 (1.0f - smoothstep01(0.95f * st_scale, 1.04f * st_scale, p_anthro[i].y));
              const float gl_z = smoothstep01(-0.025f * st_scale, -0.075f * st_scale, p_anthro[i].z);
              const float gl_x = smoothstep01(0.010f * st_scale, 0.048f * st_scale, std::fabs(p_anthro[i].x));
              live_shift += (0.032f * glute_sc) * gl_y * gl_z * gl_x * st_scale;
            }
            if (std::fabs(thigh_sc) > 0.01f && (pr == 3u || pr == 4u)) {
              const float th_y = smoothstep01(0.50f * st_scale, 0.64f * st_scale, p_anthro[i].y) *
                                 (1.0f - smoothstep01(0.82f * st_scale, 0.90f * st_scale, p_anthro[i].y));
              live_shift += (0.018f * thigh_sc) * th_y * st_scale;
            }
            if (breast_w > 0.01f) {
              if (std::fabs(eff_cup_delta) > 0.02f) {
                live_shift += eff_cup_delta * 0.026f * st_scale * breast_w;
              }
              if (std::fabs(b_up_b) > 0.02f) {
                const float up_w = smoothstep01(1.22f * st_scale, 1.31f * st_scale, p_anthro[i].y);
                live_shift += (0.010f * up_w - 0.004f * (1.0f - up_w)) * b_up_b * breast_w * st_scale;
              }
            }

            V3 cand = p_anthro[i] + n_anthro[i] * live_shift;
            if (breast_w > 0.01f) {
              if (std::fabs(b_ptos_b) > 0.02f) {
                cand.y -= 0.018f * b_ptos_b * breast_w * st_scale;
              }
              // Stage 4.18 Mid-Adult Cooper's Ligament Gravitational Relaxation (26 -> 64y, strictly 0 at 23y!):
              // Smoothly couples physiological `mammary_ptosis_mm` into upper-pole Mallucci 45:55 slope
              // and gentle caudal/lateral settle before geriatric Grade III ptosis engages at >64y.
              const float mid_sag_m = std::max(0.0f, (res.physio.mammary_ptosis_mm - 5.5f) * 0.001f) *
                                      (1.0f - smoothstep01(64.0f, 80.0f, age_y));
              if (mid_sag_m > 0.0005f) {
                const float yn_b = p_anthro[i].y / std::max(0.5f, st_scale);
                const float up_p = smoothstep01(1.22f, 1.33f, yn_b);
                const float lo_p = 1.0f - smoothstep01(1.17f, 1.26f, yn_b);
                const float sgn_x = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
                cand = cand + n_anthro[i] * (-0.28f * mid_sag_m * up_p * breast_w);
                cand.y -= mid_sag_m * (0.36f + 0.56f * lo_p) * breast_w;
                cand.x += sgn_x * mid_sag_m * 0.10f * lo_p * breast_w;
              }
            }
            // Stage 4.18 Sculptural Surface Fat-Compartment & Retinacula Micro-Landmarks (strictly morph=1, C2):
            // (a) Posterior Superior Iliac Spine "Dimples of Venus", (b) Suprasternal Notch & Deltopectoral Groove,
            // (c) Athletic Linea Alba & Linea Semilunaris relief on lean adults (`bf < 0.22`).
            if (pr == 0u) {
              const float yn_l = p_anthro[i].y / std::max(0.5f, st_scale);
              const float axn_l = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
              const float zn_l = p_anthro[i].z / std::max(0.5f, st_scale);
              const float lean_vis = 1.0f - smoothstep01(0.14f, 0.25f, bf);
              float lm_disp = 0.0f;
              // (a) Bilateral lumbar Dimples of Venus (`PSIS` retinacula tethers, `yn ~ 0.965, axn ~ 0.044`)
              if (yn_l > 0.92f && yn_l < 1.01f && zn_l < -0.045f && axn_l > 0.015f && axn_l < 0.085f) {
                const float dx_v = (axn_l - 0.044f) / 0.016f;
                const float dy_v = (yn_l - 0.965f) / 0.018f;
                const float d_ven = std::exp(-(dx_v * dx_v + dy_v * dy_v));
                lm_disp -= (is_male ? 0.0014f : 0.0024f) * d_ven * (1.0f - 0.55f * smoothstep01(0.26f, 0.42f, bf));
              }
              // (b) Suprasternal (jugular) notch & Mohrenheim deltopectoral groove on anterior upper thorax
              if (yn_l > 1.33f && yn_l < 1.46f && zn_l > 0.025f) {
                const float jug_w = std::exp(-std::pow((yn_l - 1.430f) / 0.018f, 2.0f)) *
                                    std::exp(-std::pow(axn_l / 0.024f, 2.0f));
                const float dp_w = std::exp(-std::pow((yn_l - 1.372f) / 0.028f, 2.0f)) *
                                   std::exp(-std::pow((axn_l - 0.118f) / 0.022f, 2.0f));
                lm_disp -= (0.0022f * jug_w + 0.0018f * dp_w) * (0.45f + 0.55f * lean_vis);
              }
              // (c) Subtle Linea Alba & Linea Semilunaris athletic contour on lean abdomen (`bf < 0.24`)
              if (lean_vis > 0.02f && yn_l > 0.98f && yn_l < 1.22f && zn_l > 0.045f && axn_l < 0.115f) {
                const float y_env = smoothstep01(0.98f, 1.04f, yn_l) * (1.0f - smoothstep01(1.16f, 1.22f, yn_l));
                const float alba = std::exp(-std::pow(axn_l / 0.014f, 2.0f));
                const float semi = std::exp(-std::pow((axn_l - 0.062f) / 0.016f, 2.0f));
                lm_disp -= (0.0016f * alba + 0.0013f * semi) * y_env * lean_vis;
              }
              if (std::fabs(lm_disp) > 1e-6f) {
                cand = cand + n_anthro[i] * (lm_disp * st_scale);
              }
            }
            // Stage 4.25 Clinical Geriatric SOTA 2.0 (64 -> 95y) Sarcopenic Bony/Tendon Relief & Gravitational Ptosis:
            // Strictly 0.0 for all adults <= 64y (preserves all young/mid-adult ANSUR II & Baunatal baselines 100%!).
            // Grounded in clinical ~90y geriatric anatomical morphometry:
            //   1. True 3D sarcopenic bony/tendon relief: clavicles + supra/infraclavicular fossae, ribs 3-8 & costal
            //      arch, epigastric hollow, dorsal scapular spines/borders, midline C7-L5 spinous ridge, iliac crests/ASIS,
            //      trochanteric hollows, anterior tibial crest & cord-like Achilles tendon w/ hollowed Kager's triangle!
            //   2. Regnault Grade III mammary involution (upper-pole concavity, -54 mm lower-pole descent, inferolateral
            //      drift, radial crepe & senile flattened NAC!)
            //   3. Axillary/subscapular wing folds, deep triceps batwing sleeve (-38 mm), asymmetric multi-tier abdominal
            //      & suprapubic apron rolls, Cuenca II-III gluteal flattening/descent (-36 mm), medial thigh drape &
            //      concentric semilunar suprapatellar knee rolls!
            const float ger_a = smoothstep01(64.0f, 92.0f, age_y);
            if (ger_a > 0.005f) {
              const float yn = p_anthro[i].y / std::max(0.5f, st_scale);
              const float axn = std::fabs(p_anthro[i].x) / std::max(0.5f, st_scale);
              const float zn = p_anthro[i].z / std::max(0.5f, st_scale);
              const float sgn_x = (p_anthro[i].x >= 0.0f) ? 1.0f : -1.0f;
              float ger_rad = 0.0f;
              float ger_dx = 0.0f;
              float ger_dy = 0.0f;
              float ger_dz = 0.0f;

              // 1A. Anterior thoracic skeletal relief: proud S-curve clavicles, deep supra/infraclavicular fossae,
              //     ribs 3-8 washboard arches, costal margins & sunken epigastric hollow!
              if (pr == 0u && zn > 0.0f) {
                if (yn > 1.26f && yn < 1.48f) {
                  const float clav_y = 1.408f + 0.014f * std::sin(clamp01(axn / 0.14f) * kPi);
                  const float clav_ridge = std::exp(-std::pow((yn - clav_y) / 0.011f, 2.0f)) *
                                           smoothstep01(0.016f, 0.036f, axn) * (1.0f - smoothstep01(0.145f, 0.185f, axn));
                  const float supra_fossa = std::exp(-std::pow((yn - (clav_y + 0.022f)) / 0.015f, 2.0f)) *
                                            smoothstep01(0.022f, 0.048f, axn) * (1.0f - smoothstep01(0.115f, 0.155f, axn));
                  const float infra_fossa = std::exp(-std::pow((yn - (clav_y - 0.034f)) / 0.026f, 2.0f)) *
                                            smoothstep01(0.020f, 0.052f, axn) * (1.0f - smoothstep01(0.130f, 0.175f, axn));
                  const float ant_w = smoothstep01(0.01f, 0.055f, zn);
                  ger_rad += (0.0026f * clav_ridge - 0.0065f * supra_fossa - 0.0085f * infra_fossa) * ant_w * ger_a;
                }
                // Ribs 3-8 lateral/anterior arches & central xiphoid/epigastric hollow (`yn in [1.06..1.30]`)
                if (yn > 1.05f && yn < 1.31f) {
                  const float rib_env = smoothstep01(1.06f, 1.12f, yn) * (1.0f - smoothstep01(1.25f, 1.30f, yn)) *
                                        smoothstep01(0.025f, 0.065f, axn) * (1.0f - breast_w * 0.72f);
                  const float rib_wave = std::cos((yn - 1.11f + 0.22f * axn) * 235.0f);
                  const float epig_h = std::exp(-std::pow((yn - 1.165f) / 0.034f, 2.0f)) *
                                       std::exp(-std::pow(axn / 0.046f, 2.0f)) * smoothstep01(0.03f, 0.08f, zn);
                  ger_rad += (0.0018f * rib_wave * rib_env - 0.0062f * epig_h) * ger_a;
                }
                // Sharp ASIS / iliac crest skeletal shelf above hollowed lateral subcostal waist (`yn ~ 0.94..1.08`)
                if (yn > 0.90f && yn < 1.10f && axn > 0.085f) {
                  const float waist_h = std::exp(-std::pow((yn - 1.035f) / 0.036f, 2.0f)) * smoothstep01(0.095f, 0.135f, axn);
                  const float asis_r  = std::exp(-std::pow((yn - 0.948f) / 0.018f, 2.0f)) *
                                        std::exp(-std::pow((axn - 0.122f) / 0.024f, 2.0f)) * smoothstep01(0.01f, 0.06f, zn);
                  ger_rad += (0.0025f * asis_r - 0.0085f * waist_h) * ger_a;
                }
              }

              // 1B. Dorsal trunk skeletal relief: midline C7-L5 spinous ridge, interscapular hollow,
              //     protruding scapular spines/medial/inferior borders & subscapular wing drape!
              if (pr == 0u && zn < -0.015f) {
                const float post_w = smoothstep01(-0.015f, -0.060f, zn);
                if (yn > 0.96f && yn < 1.46f) {
                  const float spinous = std::exp(-std::pow(axn / 0.012f, 2.0f)) *
                                        smoothstep01(0.98f, 1.05f, yn) * (1.0f - smoothstep01(1.42f, 1.46f, yn));
                  const float intersc = std::exp(-std::pow((axn - 0.034f) / 0.022f, 2.0f)) *
                                        smoothstep01(1.20f, 1.28f, yn) * (1.0f - smoothstep01(1.38f, 1.44f, yn));
                  const float scap_b  = std::exp(-std::pow((axn - 0.088f) / 0.026f, 2.0f)) *
                                        std::exp(-std::pow((yn - 1.305f) / 0.052f, 2.0f));
                  ger_rad += (0.0024f * spinous - 0.0068f * intersc + 0.0032f * scap_b) * post_w * ger_a;
                }
                // Hanging oblique axillary / subscapular dorsal skin wing folds (`yn ~ 1.12..1.25`)
                if (yn > 1.09f && yn < 1.26f && axn > 0.08f) {
                  const float wing_w = smoothstep01(1.10f, 1.15f, yn) * (1.0f - smoothstep01(1.21f, 1.26f, yn)) *
                                       smoothstep01(0.085f, 0.135f, axn);
                  const float wing_f = std::sin((yn - 1.12f - 0.18f * axn) * 95.0f) * 0.0046f;
                  ger_rad += wing_f * wing_w * post_w * ger_a;
                  ger_dy  -= 0.015f * wing_w * post_w * ger_a;
                }
              }

              // 1C. Peripheral limb sarcopenia + sharp anterior tibial crest & Achilles/Kager's triangle relief!
              if (sid == 8u || sid == 9u || sid == 10u || sid == 11u) {
                ger_rad -= 0.0068f * ger_a;
              }
              if ((pr == 3u || pr == 4u) && yn > 0.06f && yn < 0.46f) {
                const float shin_env = smoothstep01(0.08f, 0.14f, yn) * (1.0f - smoothstep01(0.40f, 0.46f, yn));
                const float tib_crest = smoothstep01(0.45f, 0.88f, n_anthro[i].z) * shin_env;
                const float ach_env = smoothstep01(0.06f, 0.10f, yn) * (1.0f - smoothstep01(0.20f, 0.26f, yn));
                const float ach_cord = smoothstep01(0.55f, 0.90f, -n_anthro[i].z) * ach_env;
                const float kager_h = (1.0f - std::fabs(n_anthro[i].z)) * smoothstep01(0.35f, 0.85f, std::fabs(n_anthro[i].x)) * ach_env;
                ger_rad += (0.0022f * tib_crest + 0.0020f * ach_cord - 0.0045f * kager_h) * ger_a;
              }

              // 2. Regnault Grade III female mammary involution, pendulous drop (-54 mm) & radial drape crepe
              if (breast_w > 0.01f) {
                const float up_pole = smoothstep01(1.21f, 1.33f, yn);
                const float lo_pole = 1.0f - smoothstep01(1.16f, 1.26f, yn);
                const float rad_cr  = std::sin(axn * 190.0f + yn * 45.0f) * 0.0014f * (0.45f + 0.55f * up_pole);
                ger_rad += (-0.021f * up_pole - 0.011f * lo_pole + rad_cr) * breast_w * ger_a;
                ger_dy  -= (0.054f * (0.32f + 0.68f * lo_pole)) * breast_w * ger_a;
                ger_dx  += sgn_x * 0.0095f * lo_pole * breast_w * ger_a;
                // Flatten anterior senile nipple/areola papilla projection as breast involutes
                const float nac_w = std::exp(-std::pow((axn - 0.095f) / 0.024f, 2.0f)) *
                                    std::exp(-std::pow((yn - 1.235f) / 0.026f, 2.0f)) * smoothstep01(0.45f, 0.88f, n_anthro[i].z);
                ger_rad -= 0.0042f * nac_w * ger_a;
              }

              // 3. Deep posterior triceps brachial "batwing" skin sleeve drape (-38 mm inferior hang!)
              if ((pr == 1u || pr == 2u) && yn > 1.01f && yn < 1.31f) {
                const float tr_w = smoothstep01(1.01f, 1.09f, yn) * (1.0f - smoothstep01(1.22f, 1.31f, yn)) *
                                   smoothstep01(0.05f, 0.62f, -n_anthro[i].z);
                const float tr_cr = std::sin(axn * 210.0f) * 0.0018f;
                ger_rad += tr_cr * tr_w * ger_a;
                ger_dy  -= 0.036f * tr_w * ger_a;
                ger_dz  -= 0.016f * tr_w * ger_a;
              }

              // 4. Asymmetric multi-tier transverse abdominal rolls & hanging infraumbilical/suprapubic apron + mons flattening
              if (pr == 0u && yn > 0.79f && yn < 1.17f && zn > 0.012f) {
                const float abd_w = smoothstep01(0.84f, 0.92f, yn) * (1.0f - smoothstep01(1.09f, 1.16f, yn)) *
                                    smoothstep01(0.018f, 0.068f, zn) * (1.0f - smoothstep01(0.115f, 0.168f, axn));
                const float roll = (std::sin((yn - 0.89f) * 78.0f + 0.35f * std::sin(axn * 18.0f)) * 0.0048f +
                                    std::sin((yn - 0.91f) * 142.0f) * 0.0020f);
                ger_rad += roll * abd_w * ger_a;
                ger_dy  -= 0.024f * abd_w * smoothstep01(1.07f, 0.88f, yn) * ger_a;
                if (!is_male && yn < 0.89f && axn < 0.072f) {
                  const float mons_w = (1.0f - smoothstep01(0.835f, 0.89f, yn)) * (1.0f - smoothstep01(0.035f, 0.072f, axn));
                  ger_rad -= 0.0098f * mons_w * ger_a;
                }
              }

              // 5. Cuenca Grade II-III gluteal atrophy, trochanteric lateral hollows & caudal infragluteal descent (-34 mm)
              if ((pr == 0u || pr == 3u || pr == 4u) && yn > 0.72f && yn < 1.01f) {
                if (zn < -0.022f) {
                  const float gl_w = smoothstep01(0.73f, 0.82f, yn) * (1.0f - smoothstep01(0.94f, 1.01f, yn)) *
                                     smoothstep01(-0.022f, -0.072f, zn);
                  const float ig_fold = std::sin((yn - 0.765f) * 135.0f) * 0.0034f * (1.0f - smoothstep01(0.81f, 0.87f, yn));
                  ger_rad += (-0.017f * smoothstep01(0.81f, 0.93f, yn) + ig_fold) * gl_w * ger_a;
                  ger_dy  -= 0.034f * gl_w * ger_a;
                }
                // Deepened lateral greater-trochanteric hollows (`yn ~ 0.84..0.93, axn > 0.14`)
                const float troch_w = std::exp(-std::pow((yn - 0.885f) / 0.036f, 2.0f)) *
                                      smoothstep01(0.135f, 0.175f, axn) * smoothstep01(0.45f, 0.85f, std::fabs(n_anthro[i].x));
                ger_rad -= 0.0062f * troch_w * ger_a;
              }

              // 6. Concentric semilunar suprapatellar knee rolls, medial thigh elastotic curtain & popliteal laxity
              if (pr == 3u || pr == 4u) {
                if (yn > 0.455f && yn < 0.580f && zn > 0.008f) {
                  const float kp_w = smoothstep01(0.455f, 0.490f, yn) * (1.0f - smoothstep01(0.540f, 0.580f, yn)) *
                                     smoothstep01(0.008f, 0.048f, zn);
                  const float k_rolls = std::sin((yn - 0.478f) * 148.0f) * 0.0046f +
                                        std::sin((yn - 0.485f) * 265.0f) * 0.0014f;
                  ger_rad += k_rolls * kp_w * ger_a;
                  ger_dy  -= 0.0115f * kp_w * ger_a;
                }
                if (yn > 0.55f && yn < 0.80f && axn < 0.098f) {
                  const float mt_w = smoothstep01(0.55f, 0.61f, yn) * (1.0f - smoothstep01(0.74f, 0.80f, yn)) *
                                     (1.0f - smoothstep01(0.042f, 0.098f, axn));
                  ger_rad -= 0.0038f * mt_w * ger_a;
                  ger_dy  -= 0.0165f * mt_w * ger_a;
                }
              }

              cand = cand + n_anthro[i] * (ger_rad * st_scale);
              cand.x += ger_dx * st_scale;
              cand.y += ger_dy * st_scale;
              cand.z += ger_dz * st_scale;
            }
            // Stage 4.31 Clinical Disease 3D Soft-Tissue Remodeling (Cushing buffalo hump/central trunk & pitting edema!)
            const float cush_s = clamp01(opt.cushing_habitus_01);
            if (cush_s > 0.02f) {
              const float yn = cand.y / std::max(0.5f, st_scale);
              const float axn = std::fabs(cand.x) / std::max(0.5f, st_scale);
              // Dorsocervical fat pad ("buffalo hump") centered over C7-T2 (`yn ~ 1.40, posterior`)
              if (pr == 0u && yn > 1.32f && yn < 1.49f && n_anthro[i].z < -0.25f) {
                const float hump = std::exp(-std::pow((yn - 1.405f) / 0.042f, 2.0f)) *
                                   std::exp(-std::pow(axn / 0.068f, 2.0f)) *
                                   smoothstep01(0.25f, 0.80f, -n_anthro[i].z);
                cand = cand + n_anthro[i] * (0.0185f * hump * cush_s * st_scale);
              }
              // Central truncal/abdominal adiposity with thin-limb contrast
              if (pr == 0u && yn > 0.86f && yn < 1.18f) {
                const float trunc_w = std::exp(-std::pow((yn - 1.01f) / 0.095f, 2.0f)) *
                                      (1.0f - smoothstep01(0.12f, 0.19f, axn)) *
                                      smoothstep01(-0.15f, 0.65f, n_anthro[i].z);
                cand = cand + n_anthro[i] * (0.0155f * trunc_w * cush_s * st_scale);
              }
            }
            const float edem_s = clamp01(opt.lower_limb_edema_01);
            if (edem_s > 0.02f && (pr == 3u || pr == 4u)) {
              const float yn = cand.y / std::max(0.5f, st_scale);
              if (yn > 0.06f && yn < 0.42f) {
                // Symmetrical bilateral ankle & pretibial pitting edema smoothing away malleolar contours
                const float ed_w = smoothstep01(0.06f, 0.11f, yn) * (1.0f - smoothstep01(0.26f, 0.42f, yn));
                cand = cand + n_anthro[i] * (0.0095f * ed_w * edem_s * st_scale);
              }
            }
            if (cuff_f < 0.999f) {
              const V3 cuff_tgt = pts_fas[i] + n_anthro[i] * floor_m;
              cand = lerp3(cuff_tgt, cand, cuff_f);
            }
            // Hard Storchle non-penetration floor along guaranteed-outward `n_anthro` (ZERO inward flips!)
            const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
            if (d_fas < floor_m) {
              cand = cand + n_anthro[i] * (floor_m - d_fas);
            }
            // Keep medial legs cleanly separated across x = 0 (`>= 0.5 mm` upper thigh -> `>= 2.6 mm` knee)
            // without ever pushing SAT laterally inside `pts_fas` or medial Gracilis muscles!
            const float leg_min_x = (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, cand.y))) * st_scale;
            if (pr == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
            if (pr == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
            pts_sat[i] = cand;
          }

          // Pure-positive organic Laplacian polish (ZERO negative-Taubin star puckering around male nipples,
          // clavicles, anterior axillae, deltoid shelves & scapulae!) strictly respecting `pts_fas + min_clear`!
          const int n_relax = static_cast<int>(std::clamp(std::lround(5.0f + (bf - 0.14f) * 16.0f), 5L, 9L));
          for (int p = 0; p < n_relax; ++p) {
            std::vector<V3> nxt = pts_sat;
            for (size_t i = 0; i < nv; ++i) {
              if (is_cuff[i] || adj[i].empty()) continue;
              const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
              const float lam = (0.24f + 0.08f * clamp01((bf - 0.14f) / 0.22f)) * (1.0f - 0.68f * cr);
              V3 avg{0.0f, 0.0f, 0.0f};
              for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
              avg = avg * (1.0f / static_cast<float>(adj[i].size()));
              V3 cand = pts_sat[i] + (avg - pts_sat[i]) * lam;
              const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
              if (d_fas < min_clear[i]) cand = cand + n_anthro[i] * (min_clear[i] - d_fas);
              const float leg_min_x = (0.0005f + 0.0022f * (1.0f - smoothstep01(0.55f * st_scale, 0.72f * st_scale, cand.y))) * st_scale;
              if (pr_clean[i] == 3u && cand.x <  leg_min_x) cand.x =  leg_min_x;
              if (pr_clean[i] == 4u && cand.x > -leg_min_x) cand.x = -leg_min_x;
              nxt[i] = cand;
            }
            pts_sat.swap(nxt);
          }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          // Seamless Macroscopic Adult Perineal SAT Relief (FULL edition ONLY; 100% excluded in CENSORED!):
          // Broad silky Gaussian Mons Pubis cushion seamlessly blending into the lower abdomen + recessed
          // anterior-inferior vulvar cradle so the high-resolution (`1.5 mm`) paired Labia Majora pillows
          // and central vertical Rima Pudendi cleft emerge cleanly and organically without horizontal shelves!
          if (opt.include_perineal_genital) {
            const float mons_f = std::clamp(static_cast<float>(ph.mons_pubis_fullness), 0.45f, 1.85f);
            const float maj_f  = std::clamp(static_cast<float>(ph.labia_majora_fullness), 0.45f, 1.85f);
            const float ap_sc  = std::clamp(static_cast<float>(ph.labia_majora_length_mm) / 93.0f, 0.75f, 1.30f);
            const float clf_d  = std::clamp(static_cast<float>(ph.pudendal_cleft_depth), 0.40f, 1.85f);
            float y_crotch = 1e9f;
            for (size_t i = 0; i < nv; ++i) {
              if (pr_clean[i] != 0u) continue;
              if (std::fabs(pts_sat[i].x) < 0.020f * st_scale && pts_sat[i].y < sym_c.y &&
                  pts_sat[i].y > sym_c.y - 0.085f * st_scale && std::fabs(pts_sat[i].z) < 0.030f * st_scale) {
                y_crotch = std::min(y_crotch, pts_sat[i].y);
              }
            }
            if (y_crotch > 1e5f) y_crotch = sym_c.y - 0.058f * st_scale;

            std::vector<uint8_t> in_peri_zone(nv, 0u);
            for (size_t i = 0; i < nv; ++i) {
              if (pr_clean[i] != 0u) continue;
              const V3& p = pts_sat[i];
              const float ax = std::fabs(p.x);
              if (p.y > y_crotch + 0.220f * st_scale || p.y < y_crotch - 0.030f * st_scale || ax > 0.130f * st_scale) {
                continue;
              }
              in_peri_zone[i] = 1u;
              if (!is_male) {
                const float y_rel = (p.y - y_crotch) / st_scale;  // 0.00 at perineal nadir .. 0.22 at lower hypogastrium
                // 1) Anatomically elevated suprapubic Mons Pubis (Mound of Venus) dome:
                //    Peak sits cleanly over the anterior-superior pubic symphysis (`y_rel = 0.098 m`, ~6 cm
                //    ABOVE the anterior labial commissure at `y_rel = 0.038 m`!), feathering smoothly upward
                //    into the hypogastrium and curving gently down toward the vulvar commissure!
                const float sig_x = (0.048f + 0.26f * clamp01(y_rel / 0.15f)) * st_scale;
                const float dy_m = y_rel - 0.098f;
                const float sig_y = (dy_m >= 0.0f) ? 0.056f : 0.040f;
                const float mons_y = std::exp(-std::pow(dy_m / sig_y, 2.0f));
                const float mons_x = std::exp(-std::pow(ax / sig_x, 2.0f));
                const float mons_z = smoothstep01(0.018f * st_scale, 0.060f * st_scale, p.z);
                const float mons_w = mons_y * mons_x * mons_z;
                const float ger_mons_inv = 1.0f - 0.55f * smoothstep01(64.0f, 92.0f, age_y);
                const float mons_disp = (0.0046f * mons_f + 0.0098f * (mons_f - 0.88f)) * mons_w * ger_mons_inv * st_scale;

                // 2) Seamless Continuous Outer Labia Majora Fullness in `pts_sat` (NO glued-on walnut step!)
                const float maj_z = smoothstep01(-0.042f * ap_sc * st_scale, -0.015f * ap_sc * st_scale, p.z) *
                                    (1.0f - smoothstep01(0.088f * st_scale, 0.135f * st_scale, p.z));
                const float maj_y = std::exp(-std::pow(std::max(0.0f, y_rel - 0.012f) / 0.036f, 2.0f));
                const float maj_x = std::exp(-std::pow((ax - 0.021f * st_scale) / (0.017f * st_scale), 2.0f));
                const float maj_w = maj_z * maj_y * maj_x;
                const float maj_disp = (0.0026f * maj_f + 0.0072f * (maj_f - 0.85f)) * maj_w * st_scale;

                // 3) Seamless Lower-Anterior-to-Inferior Vertical Rima Pudendi Cleft (`y_rel <= 0.056`)
                //    Parts the continuous lower pubic triangle cleanly into two soft convex labia majora!
                const float clf_z = smoothstep01(-0.040f * ap_sc * st_scale, -0.018f * ap_sc * st_scale, p.z);
                const float clf_y = 1.0f - smoothstep01(0.030f, 0.056f, y_rel);
                const float clf_x = std::exp(-std::pow(ax / (0.0125f * st_scale), 2.0f));
                const float clf_w = clf_z * clf_y * clf_x;
                const float clf_disp = -(0.0052f + 0.0044f * clf_d) * clf_w * st_scale;

                V3 cand = p + n_anthro[i] * (mons_disp + maj_disp + clf_disp);
                const float loc_floor = (clf_w > 0.20f) ? 0.0012f : min_clear[i];
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < loc_floor) cand = cand + n_anthro[i] * (loc_floor - d_fas);
                pts_sat[i] = cand;
                perineal_shadow[i] = std::clamp(0.36f * clamp01(clf_d * 0.72f) * clf_w, 0.0f, 0.40f);
              } else {
                // Male smooth suprapubic mons fat pad + guaranteed groin fascia coverage beneath scrotum!
                const float y_rel = (p.y - y_crotch) / st_scale;
                const float mons_y = std::exp(-std::pow((y_rel - 0.062f) / 0.048f, 2.0f));
                const float mons_x = std::exp(-std::pow(ax / (0.056f * st_scale), 2.0f));
                const float mons_z = smoothstep01(0.030f * st_scale, 0.068f * st_scale, p.z);
                const float mons_disp = 0.0070f * (mons_f - 1.0f) * mons_y * mons_x * mons_z * st_scale;
                V3 cand = p + n_anthro[i] * mons_disp;
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < min_clear[i]) cand = cand + n_anthro[i] * (min_clear[i] - d_fas);
                pts_sat[i] = cand;
              }
            }
            // 4 smooth localized relaxation passes across the pubic-inguinal zone (softens sharp donor
            // inguinocrural fold pinches while preserving the crisp midline rima pudendi cleft!)
            for (int ps = 0; ps < 4; ++ps) {
              std::vector<V3> nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (!in_peri_zone[i] || is_cuff[i] || adj[i].empty()) continue;
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                const float keep_cr = 1.0f - 0.72f * clamp01(perineal_shadow[i] * 2.5f);
                V3 cand = lerp3(pts_sat[i], avg, 0.42f * keep_cr);
                const float loc_floor = (perineal_shadow[i] > 0.12f) ? 0.0012f : min_clear[i];
                const float d_fas = dot3(cand - pts_fas[i], n_anthro[i]);
                if (d_fas < loc_floor) cand = cand + n_anthro[i] * (loc_floor - d_fas);
                nxt[i] = cand;
              }
              pts_sat.swap(nxt);
            }
          }
#endif

          // Dynamically detect LIVE standing breast apex `(mam_x_off, mam_y_ctr)` from `pts_sat`!
          // Guarantees `Adipose_MammaryCooper` & `a09` cutaway sit dead-center inside the real 45/55 breast!
          if (!is_male) {
            float best_z = -1e9f;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u) continue;
              if (pts_sat[i].x > 0.042f * st_scale && pts_sat[i].x < 0.150f * st_scale &&
                  pts_sat[i].y > 1.14f * st_scale && pts_sat[i].y < 1.33f * st_scale &&
                  pts_sat[i].z > best_z) {
                best_z = pts_sat[i].z;
              }
            }
            double sx = 0.0, sy = 0.0;
            int cnt = 0;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u) continue;
              if (pts_sat[i].x > 0.042f * st_scale && pts_sat[i].x < 0.150f * st_scale &&
                  pts_sat[i].y > 1.14f * st_scale && pts_sat[i].y < 1.33f * st_scale &&
                  pts_sat[i].z >= best_z - 0.0045f * st_scale) {
                sx += pts_sat[i].x;
                sy += pts_sat[i].y;
                ++cnt;
              }
            }
            if (cnt > 0) {
              mam_x_off = static_cast<float>(sx / static_cast<double>(cnt));
              mam_y_ctr = static_cast<float>(sy / static_cast<double>(cnt));
            }
            // Subtle inframammary crease ambient shadow directly below live breast apex
            const float imf_y_est = mam_y_ctr - 0.072f * st_scale;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u || pts_sat[i].z < 0.02f) continue;
              const float ax = std::fabs(pts_sat[i].x);
              const float dx = (ax - mam_x_off) / (0.068f * st_scale);
              const float dy = (pts_sat[i].y - imf_y_est) / (0.016f * st_scale);
              if (std::fabs(dx) < 1.35f && std::fabs(dy) < 2.2f) {
                imf_shadow[i] = 0.24f * std::exp(-(dx * dx * 0.65f + dy * dy));
              }
            }
          }
        } else {
          // Legacy BENV0001 fallback path
          std::vector<float> sat_thick(nv, 0.005f);
          for (size_t i = 0; i < nv; ++i) {
            const float lm = static_cast<float>(atlas->landmark_thin[i]) / 255.0f;
            const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
            float t = eval_manifold_sat_thickness_m(
                pts_fas[i], nrm_fas[i], atlas->sat_region_id[i], lm, cr, sat,
                res.physio.effective_body_fat_fraction, is_male, st_scale);
            if (is_cuff[i]) t = std::min(t, 0.0020f);
            if (atlas->part_region[i] == 0u && std::fabs(p_ref[i].x) < 0.048f * st_scale && p_ref[i].y < 0.855f * st_scale) {
              t = std::min(t, 0.0045f);
            }
            sat_thick[i] = t;
          }
          for (int p = 0; p < 4; ++p) {
            std::vector<float> nxt = sat_thick;
            for (size_t i = 0; i < nv; ++i) {
              if (adj[i].empty()) continue;
              float sum = sat_thick[i] * 2.0f;
              for (uint32_t nb : adj[i]) sum += sat_thick[nb];
              const float avg = sum / static_cast<float>(adj[i].size() + 2u);
              nxt[i] = is_cuff[i] ? std::min(avg, 0.0020f) : avg;
            }
            sat_thick.swap(nxt);
          }
          for (size_t i = 0; i < nv; ++i) {
            pts_sat[i] = pts_fas[i] + nrm_fas[i] * sat_thick[i];
          }
          const int n_relax = static_cast<int>(std::clamp(std::lround(2.0f + (bf - 0.14f) * 20.0f), 2L, 6L));
          for (int p = 0; p < n_relax; ++p) {
            for (int step = 0; step < 2; ++step) {
              std::vector<V3> nxt = pts_sat;
              for (size_t i = 0; i < nv; ++i) {
                if (is_cuff[i] || adj[i].empty()) continue;
                const float cr = static_cast<float>(atlas->crease_tether[i]) / 255.0f;
                const float base_l = (0.33f + 0.10f * clamp01((bf - 0.14f) / 0.22f)) * (1.0f - 0.72f * cr);
                const float lam = (step == 0) ? base_l : (-base_l * 1.035f);
                V3 avg{0.0f, 0.0f, 0.0f};
                for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                V3 cand = pts_sat[i] + (avg - pts_sat[i]) * lam;
                const float d_fas = dot3(cand - pts_fas[i], nrm_fas[i]);
                if (d_fas < 0.0010f) cand = cand + nrm_fas[i] * (0.0010f - d_fas);
                if (atlas->part_region[i] == 3u && cand.x < 0.0025f) cand.x = 0.0025f;
                if (atlas->part_region[i] == 4u && cand.x > -0.0025f) cand.x = -0.0025f;
                nxt[i] = cand;
              }
              pts_sat.swap(nxt);
            }
          }
          if (!is_male && do_mam && mam_proj > 0.001f) {
            std::vector<float> b_mask(nv, 0.0f);
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_region[i] != 0u || pts_sat[i].z < -0.01f || nrm_fas[i].z < 0.18f) continue;
              const float s = (pts_sat[i].x >= 0.0f) ? 1.0f : -1.0f;
              const float cx = s * mam_x_off;
              const float dx = (pts_sat[i].x - cx) * s;
              const float dy = pts_sat[i].y - mam_y_ctr;
              const float rx_eff = mam_rx * (1.0f + ((dx > 0.0f && dy > 0.0f) ? 0.14f : 0.0f));
              const float ry_eff = mam_ry * ((dy > 0.0f) ? 1.18f : 0.90f);
              const float nx = dx / std::max(1e-4f, rx_eff);
              const float ny = dy / std::max(1e-4f, ry_eff);
              const float u_n = std::sqrt(nx * nx + ny * ny);
              if (u_n < 1.08f) {
                const float cph = (u_n > 1e-4f) ? (nx / u_n) : 0.0f;
                const float sph = (u_n > 1e-4f) ? (ny / u_n) : 0.0f;
                const float h_m = eval_45_55_offset(u_n, cph, sph);
                const float fwd_w = smoothstep01(0.18f, 0.55f, nrm_fas[i].z);
                pts_sat[i].x += s * h_m * 0.10f;
                pts_sat[i].y += -h_m * (0.20f + 0.16f * clamp01(ptosis_m / 0.025f));
                pts_sat[i].z += h_m * fwd_w;
                b_mask[i] = clamp01(h_m / std::max(1e-4f, mam_proj));
                if (sph < -0.35f && u_n > 0.66f && u_n < 1.06f) {
                  imf_shadow[i] = 0.34f * smoothstep01(0.66f, 0.88f, u_n) * (1.0f - smoothstep01(0.90f, 1.06f, u_n)) * clamp01(-sph);
                }
              }
            }
            for (int bp = 0; bp < 2; ++bp) {
              for (float lam : {0.34f, -0.35f}) {
                std::vector<V3> nxt = pts_sat;
                for (size_t i = 0; i < nv; ++i) {
                  if (b_mask[i] < 0.01f || is_cuff[i] || adj[i].empty()) continue;
                  V3 avg{0.0f, 0.0f, 0.0f};
                  for (uint32_t nb : adj[i]) avg = avg + pts_sat[nb];
                  avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                  nxt[i] = pts_sat[i] + (avg - pts_sat[i]) * (lam * (0.45f + 0.55f * b_mask[i]));
                }
                pts_sat.swap(nxt);
              }
            }
          }
        }
        // Snapshot the intact sculpted outer SAT surface for exact zero-poke-through mammary lobe clamping!
        pts_sat_intact = pts_sat;

        // Compute UNIFIED smooth normals & sculpted crevice AO over the ENTIRE seamless body manifold FIRST,
        // then partition triangles cleanly into Torso vs Limbs -> ZERO visible seam across shoulders/hips!
        const auto nrm_sat = compute_mesh_normals(pts_sat, atlas->indices);
        auto ao_sat = bake_manifold_crevice_ao(pts_sat, nrm_sat, adj, atlas->crease_tether, 0.30f, 68.0f);
        for (size_t i = 0; i < nv; ++i) {
          float extra_sh = imf_shadow[i];
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          extra_sh += perineal_shadow[i];
#endif
          if (extra_sh > 0.01f) {
            const float cur = static_cast<float>(ao_sat[i]) / 255.0f;
            ao_sat[i] = static_cast<uint8_t>(std::clamp(std::lround((cur - extra_sh) * 255.0f), 74L, 255L));
          }
        }

        // In MammaryCutaway (`a09`), carve a razor-smooth oval surgical window centered directly on the
        // LIVE detected RIGHT breast apex (`-mam_x_off`, `mam_y_ctr`)!
        MammaryCutWindow cut_win{};
        if (m_mcut && !is_male && do_mam) {
          cut_win.active = true;
          cut_win.cx = -mam_x_off;
          cut_win.cy = mam_y_ctr;
          cut_win.rx = mam_rx * 0.96f;
          cut_win.ry = mam_ry * 0.96f;
        }

        if (do_tor) {
          emit_unified_manifold_subset(
              *atlas, pr_clean, ja_clean, jb_clean, pts_sat, nrm_sat, ao_sat,
              BoneMaterialKind::SubcutaneousAdipose, 0, m_hemi, acc_tor,
              (m_hemi || cut_win.active) ? &pts_fas : nullptr,
              cut_win.active ? &cut_win : nullptr);
        }
        if (do_lmb) {
          emit_unified_manifold_subset(
              *atlas, pr_clean, ja_clean, jb_clean, pts_sat, nrm_sat, ao_sat,
              BoneMaterialKind::SubcutaneousAdipose, 1, m_hemi, acc_lmb,
              m_hemi ? &pts_fas : nullptr, nullptr);
        }
      }
    } else {
      build_fallback_body_shells(grid, rig, sat, fas_thick, h_sc, do_fas, do_tor, do_lmb, m_hemi, acc_fas, acc_tor, acc_lmb);
    }
  }

  // ================================================================================================
  // 3. `Adipose_MammaryCooper` — Packed Compound Tubuloalveolar Glandular Tree
  //    (16 Multi-Acinar Lobes × 4 Berries = 64 Clusters/side) + Subareolar Hub + Tortuous
  //    Lactiferous Ducts w/ Dilated Ampullae + 12 Webbed Cooper Suspensory Retinacula!
  //    Strictly clamped directly against the LIVE sculpted `pts_sat_intact` (-8.5mm female, -11mm male)
  //    -> MATHEMATICALLY ZERO poke-through on ANY intact breast while lushly exposed inside `a09` cutaway!
  // ================================================================================================
  if (do_mam) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      if (m_hemi && si == 1) continue;
      const bool is_cut_side = (m_mcut && si == 1 && !is_male);

      const float cx = s * mam_x_off;
      const float fallback_z = stern_top.z + 0.012f * h_sc;
      const float center_chest_z = grid.sample_anterior_chest_z(cx, mam_y_ctr, 0.040f * h_sc, fallback_z) + fas_thick + 0.0015f;

      auto eval_base_sat_z = [&](float px, float py) -> float {
        const float ch_z = grid.sample_anterior_chest_z(px, py, 0.032f * h_sc, center_chest_z - 0.002f) + fas_thick + 0.0012f;
        if (!acc_fas.mesh.positions.empty()) {
          return std::max(ch_z, sample_mesh_anterior_z(acc_fas.mesh, px, py, 0.022f * h_sc, ch_z));
        }
        return ch_z;
      };

      auto eval_dome_world_z = [&](float px, float py) -> float {
        const float nx = (px - cx) * s / std::max(1e-4f, mam_rx);
        const float ny = (py - mam_y_ctr) / std::max(1e-4f, mam_ry);
        const float u_n = std::min(1.0f, std::sqrt(nx * nx + ny * ny));
        const float cph = (u_n > 1e-4f) ? (nx / u_n) : 0.0f;
        const float sph = (u_n > 1e-4f) ? (ny / u_n) : 0.0f;
        const float analytic_z = eval_base_sat_z(px, py) + sat.anterior_chest_mm * 0.00085f + eval_45_55_offset(u_n, cph, sph);
        if (!pts_sat_intact.empty()) {
          // Tight conservative live standing outer breast Z -> mathematically guarantees ZERO lateral lobe poke-through!
          const float live_sat_z = sample_pts_anterior_z(pts_sat_intact, px, py, 0.014f * h_sc, analytic_z, !is_cut_side);
          return used_standing_benv2 ? live_sat_z : std::min(analytic_z, live_sat_z);
        }
        return analytic_z;
      };

      // 3B. PACKED Compound Tubuloalveolar Glandular Tree (16 Lobes × 4 overlapping acinar berries = 64 clusters/breast!)
      //     + Branching Lactiferous Ducts w/ Dilated Ampullae + Sculpted Subareolar Hub + 12 Webbed Cooper Ligaments!
      if (opt.include_mammary_internal_lobes) {
        const float y_gland_ctr = used_standing_benv2
                                      ? mam_y_ctr
                                      : (mam_y_ctr - (!is_male ? (0.011f * h_sc + ptosis_m * 0.34f) : 0.0f));
        const float apex_x = cx + ((!is_male && !used_standing_benv2) ? s * 0.004f * h_sc : 0.0f);
        const float apex_y = y_gland_ctr - ((!is_male && !used_standing_benv2) ? (0.004f * h_sc) : 0.0f);
        // Safe clearance inside intact breast (`-12.5 mm` female, `-12.5 mm` male); lush `-4.6 mm` in open cutaway!
        const float cover_margin = is_male ? 0.0125f : (is_cut_side ? 0.0046f : 0.0125f);
        const float apex_z_max = eval_dome_world_z(apex_x, apex_y) - cover_margin;
        const V3 apex_hub{apex_x, apex_y, apex_z_max};

        // Central subareolar lactiferous collecting hub / nipple papilla core (exact morph=1 topology across F & M!)
        {
          const float hub_sc = is_male ? 0.12f : 0.92f;
          const float z_lo = eval_base_sat_z(apex_x, apex_y) - (is_male ? 0.014f : 0.002f);
          const float z_hi = apex_z_max - (is_cut_side ? 0.0f : 0.0025f);
          acc_mam.append_sculpted_pad(
              {apex_hub.x, apex_hub.y, std::min(z_hi, apex_hub.z - 0.0015f * h_sc)}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
              0.0080f * hub_sc * h_sc, 0.0080f * hub_sc * h_sc, 0.0040f * hub_sc * h_sc, 6, 10, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.10f, 0.0f, 0.06f,
              std::min(z_lo, z_hi), z_hi, 224u);
        }

        // 16 Radial Compound Lobes tightly seated inside the lower-central fullness of the 45/55 breast dome!
        constexpr int kLobes = 16;
        for (int l = 0; l < kLobes; ++l) {
          const float ph = 2.0f * kPi * static_cast<float>(l) / static_cast<float>(kLobes) + 0.14f;
          const float r_ring = (l % 2 == 0) ? 0.24f : 0.38f;
          const float lx = cx + s * std::cos(ph) * mam_rx * r_ring * gland_sc;
          const float ly = y_gland_ctr + std::sin(ph) * mam_ry * r_ring * gland_sc * (std::sin(ph) > 0.0f ? 0.86f : 0.96f);
          const float loc_base = eval_base_sat_z(lx, ly);
          const float loc_dome = eval_dome_world_z(lx, ly);
          const float lz_max = loc_dome - cover_margin;
          const float lz_min = std::min(lz_max - 0.002f, loc_base - (is_male ? 0.014f : 0.0020f));
          const float lz = std::clamp(loc_base + (loc_dome - loc_base) * 0.38f, lz_min, lz_max);
          const V3 lobe_c{lx, ly, lz};
          const V3 to_hub = norm3(apex_hub - lobe_c);
          const V3 side_ax = norm3(cross3(to_hub, V3{0.0f, 0.0f, 1.0f}));

          // Primary lobe core
          const float lr = (is_male ? 0.0012f : (0.0112f * gland_sc)) * h_sc;
          const float lw = (is_male ? 0.0009f : (0.0084f * gland_sc)) * h_sc;
          const float lthick = (is_male ? 0.0007f : std::min(0.0058f * gland_sc * h_sc, std::max(0.0020f, (lz_max - lz_min) * 0.46f)));
          acc_mam.append_sculpted_pad(
              lobe_c, side_ax, to_hub, lw, lr, lthick, 6, 8, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.24f, 0.0f, 0.16f, std::min(lz_min, lz_max), lz_max, 234u);

          // 3 packed secondary alveolar grape-clusters flanking each lobe (exact morph=1 topology across F & M!)
          {
            constexpr std::array<std::array<float, 3>, 3> kSubOff{{{+0.68f, -0.32f, -0.08f}, {-0.66f, -0.28f, -0.10f}, {+0.04f, -0.76f, -0.16f}}};
            for (const auto& so : kSubOff) {
              const V3 sc = lobe_c + side_ax * (so[0] * lw) + to_hub * (so[1] * lr) + V3{0.0f, 0.0f, so[2] * lthick};
              const float sd = eval_dome_world_z(sc.x, sc.y) - cover_margin;
              const float sb = std::min(sd - 0.002f, eval_base_sat_z(sc.x, sc.y) - (is_male ? 0.014f : 0.002f));
              const V3 sc_c{sc.x, sc.y, std::clamp(sc.z, sb, sd)};
              acc_mam.append_sculpted_pad(
                  sc_c, side_ax, to_hub, lw * 0.72f, lr * 0.64f, lthick * 0.78f, 5, 7, j_th, j_th, 1.0f,
                  BoneMaterialKind::MammaryParenchyma, 0.16f, 0.0f, 0.14f, sb, sd, 222u);
            }
          }

          // Tortuous Lactiferous Duct + Dilated Subareolar Lactiferous Sinus (Ampulla!) draining into apex hub!
          const V3 duct_mid = lerp3(lobe_c, apex_hub, 0.50f) + side_ax * (((l % 2 == 0) ? 0.0022f : -0.0022f) * h_sc);
          const V3 duct_mid_c{duct_mid.x, duct_mid.y,
                              std::min(duct_mid.z, eval_dome_world_z(duct_mid.x, duct_mid.y) - cover_margin)};
          acc_mam.append_curved_tube(
              lobe_c, duct_mid_c, apex_hub,
              (is_male ? 0.00025f : 0.00115f) * h_sc,
              (is_male ? 0.00025f : 0.00088f) * h_sc,
              j_th, j_th, 1.0f, BoneMaterialKind::MammaryParenchyma, is_male ? 0.0f : 0.65f);
          ++res.mammary_lobes_built;
        }

        // 12 Curved Fibrous Cooper's Suspensory Retinacula (+ bifurcated interlobular septa!)
        constexpr int kCooper = 12;
        for (int c_idx = 0; c_idx < kCooper; ++c_idx) {
          const float ph = 2.0f * kPi * static_cast<float>(c_idx) / static_cast<float>(kCooper) + 0.26f;
          const float px0 = cx + s * std::cos(ph) * mam_rx * 0.56f;
          const float py0 = y_gland_ctr + std::sin(ph) * mam_ry * 0.54f;
          const float px1 = cx + s * std::cos(ph) * mam_rx * 0.28f;
          const float py1 = y_gland_ctr + std::sin(ph) * mam_ry * 0.28f;
          const float z0 = std::min(eval_base_sat_z(px0, py0) + 0.0005f,
                                    eval_dome_world_z(px0, py0) - cover_margin - 0.0010f);
          const float z1 = eval_dome_world_z(px1, py1) - cover_margin - 0.0010f;
          const float mx = 0.5f * (px0 + px1), my = 0.5f * (py0 + py1) + 0.003f * h_sc;
          const float zm = std::min(0.5f * (z0 + z1) + 0.0020f * h_sc,
                                    eval_dome_world_z(mx, my) - cover_margin - 0.0010f);
          acc_mam.append_curved_tube(
              {px0, py0, z0}, {mx, my, zm}, {px1, py1, z1},
              (is_male ? 0.00025f : 0.00115f) * h_sc,
              (is_male ? 0.00020f : 0.00080f) * h_sc,
              j_th, j_th, 1.0f, BoneMaterialKind::DeepFasciaAponeurosis);
          {
            const float ph2 = ph + 0.24f;
            const float bx1 = cx + s * std::cos(ph2) * mam_rx * 0.42f;
            const float by1 = y_gland_ctr + std::sin(ph2) * mam_ry * 0.40f;
            const float bz1 = eval_dome_world_z(bx1, by1) - cover_margin - 0.0010f;
            const float bmx = 0.5f * (mx + bx1), bmy = 0.5f * (my + by1);
            const float bmz = std::min(0.5f * (zm + bz1), eval_dome_world_z(bmx, bmy) - cover_margin - 0.0010f);
            acc_mam.append_curved_tube(
                {mx, my, zm}, {bmx, bmy, bmz}, {bx1, by1, bz1},
                (is_male ? 0.00020f : 0.00080f) * h_sc,
                (is_male ? 0.00018f : 0.00060f) * h_sc,
                j_th, j_th, 1.0f, BoneMaterialKind::DeepFasciaAponeurosis);
          }
          ++res.cooper_ligaments_built;
        }
      }
      ++res.specialized_pads_built;
    }
  }

  // ================================================================================================
  // 4. `Adipose_FacialPads` — True 12-Compartment Rohrich & Pessa (2007) / Gierloff (2012)
  //    Continuous Interlocking Superficial + Deep Facial Fat Mosaic (24 smoothly feathered
  //    compartments hugging the live skull & mimetic muscles with crisp 2 mm septal boundaries!)
  // ================================================================================================
  if (do_fac) {
    const float f_sc = std::clamp(sat.facial_malar_mm / 4.8f, 0.72f, 1.35f) * h_sc;
    const float bich_sc = std::cbrt(res.physio.buccal_bichat_vol_cm3_side / 9.8f) * h_sc;
    const V3 head_proj_ref = head_c + V3{0.0f, -0.012f * h_sc, -0.014f * h_sc};
    const V3 jaw_proj_ref  = jaw_c  + V3{0.0f,  0.008f * h_sc, -0.024f * h_sc};

    // 4A. Midline Central Forehead Compartment (broad confluent anatomical shield down to glabella!)
    acc_fac.append_facial_compartment(
        grid, head_proj_ref,
        head_c + V3{0.0f, 0.042f * h_sc, 0.072f * h_sc},
        {1.0f, 0.0f, 0.0f}, {0.0f, 0.94f, -0.34f},
        0.032f * h_sc, 0.037f * h_sc, 0.0020f * f_sc, 0.0003f, 0.0f, -0.06f,
        j_cr, j_cr, 1.0f, 3.8f);
    ++res.specialized_pads_built;

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      if (m_hemi && si == 1) continue;

      // 4B. Middle Forehead Compartment (broad confluent tile bridging Central Forehead -> temporal crest!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.042f * h_sc, 0.040f * h_sc, 0.056f * h_sc},
          {s * 0.72f, 0.04f, -0.69f}, {0.05f * s, 0.94f, -0.32f},
          0.036f * h_sc, 0.036f * h_sc, 0.0020f * f_sc, 0.0003f, -0.04f, 0.0f,
          j_cr, j_cr, 1.0f, 3.8f);

      // 4C. ROOF (Retro-Orbicularis Oculi Brow Fat — sleek crescent hugging full superior orbital rim!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.032f * h_sc, 0.015f * h_sc, 0.068f * h_sc},
          {s * 0.88f, 0.12f, -0.46f}, {-0.08f * s, 0.97f, 0.22f},
          0.029f * h_sc, 0.0085f * h_sc, 0.0022f * f_sc, 0.0003f, -0.26f, 0.0f,
          j_cr, j_cr, 1.0f, 2.8f);

      // 4D. SOOF (Sub-Orbicularis Oculi Fat — curved infraorbital crescent along full lower orbital rim!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.033f * h_sc, -0.022f * h_sc, 0.066f * h_sc},
          {s * 0.86f, -0.10f, -0.50f}, {0.10f * s, 0.96f, 0.24f},
          0.028f * f_sc, 0.0105f * f_sc, 0.0023f * f_sc, 0.0003f, 0.24f, 0.0f,
          j_cr, j_cr, 1.0f, 2.8f);

      // 4E. Nasolabial Fat Compartment (broad oblique anatomical fold flanking nasal ala -> oral commissure!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.025f * h_sc, -0.045f * h_sc, 0.065f * h_sc},
          {s * 0.84f, -0.42f, -0.34f}, {s * 0.42f, 0.88f, 0.22f},
          0.0165f * f_sc, 0.0300f * f_sc, 0.0024f * f_sc, 0.0002f, 0.0f, -0.16f,
          j_cr, j_md, 0.85f, 3.2f);

      // 4F. Medial Cheek / Malar Superficial Fat Compartment (interlocks flush from infraorbital -> nasolabial -> zygoma!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.041f * h_sc, -0.038f * h_sc, 0.056f * h_sc},
          {s * 0.70f, -0.14f, -0.70f}, {0.12f * s, 0.97f, 0.20f},
          0.030f * f_sc, 0.028f * f_sc, 0.0025f * f_sc, 0.0003f, 0.0f, 0.06f,
          j_cr, j_md, 0.82f, 3.8f);

      // 4G. Middle Cheek Fat Compartment (broad continuous cheek plate bridging malar -> jowl -> masseter!)
      acc_fac.append_facial_compartment(
          grid, jaw_proj_ref,
          head_c + V3{s * 0.054f * h_sc, -0.046f * h_sc, 0.030f * h_sc},
          {s * 0.34f, -0.08f, -0.93f}, {0.06f * s, 0.99f, 0.10f},
          0.031f * f_sc, 0.034f * f_sc, 0.0023f * f_sc, 0.0003f, 0.0f, -0.04f,
          j_cr, j_md, 0.70f, 3.8f);

      // 4H. Lateral Temporal-Cheek Fat Compartment (broad continuous vertical mosaic from temple -> preauricular!)
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.062f * h_sc, 0.004f * h_sc, 0.018f * h_sc},
          {s * 0.20f, 0.0f, 0.98f}, {0.0f, 1.0f, 0.0f},
          0.038f * f_sc, 0.060f * f_sc, 0.0020f * f_sc, 0.0002f, 0.0f, -0.06f,
          j_cr, j_cr, 1.0f, 3.8f);

      // 4I. Deep Medial Cheek Fat (DMCF) — flush sub-malar maxillary cushion!
      acc_fac.append_facial_compartment(
          grid, head_proj_ref,
          head_c + V3{s * 0.031f * h_sc, -0.036f * h_sc, 0.058f * h_sc},
          {s * 0.80f, -0.20f, -0.56f}, {0.16f * s, 0.94f, 0.28f},
          0.017f * f_sc, 0.016f * f_sc, 0.0017f * f_sc, -0.0004f, 0.0f, 0.0f,
          j_cr, j_cr, 1.0f, 3.0f);

      // 4J. Deep Buccal Fat Pad of Bichat — recessed cleanly inside the buccal hollow!
      acc_fac.append_facial_compartment(
          grid, jaw_proj_ref,
          jaw_c + V3{s * 0.044f * h_sc, 0.012f * h_sc, 0.016f * h_sc},
          {s * 0.34f, 0.0f, 0.94f}, {0.10f * s, 0.98f, 0.14f},
          0.0165f * bich_sc, 0.0195f * bich_sc, 0.0024f * bich_sc, -0.0014f, 0.0f, -0.10f,
          j_cr, j_md, 0.65f, 2.8f, BoneMaterialKind::VisceralAdipose);

      // 4K. Superior & Inferior Jowl Compartment (broad interlocking plate along mandibular border!)
      acc_fac.append_facial_compartment(
          grid, jaw_proj_ref,
          jaw_c + V3{s * 0.036f * h_sc, -0.006f * h_sc, 0.028f * h_sc},
          {s * 0.65f, -0.14f, -0.74f}, {0.10f * s, 0.98f, 0.14f},
          0.0290f * f_sc, 0.0235f * f_sc, 0.0023f * f_sc, 0.0003f, 0.0f, -0.05f,
          j_md, j_md, 1.0f, 3.8f);

      res.specialized_pads_built += 10u;
    }

    // 4L. Pre-Mental Chin Cushion + Submental Fat Pad beneath mandibular symphysis!
    const float sub_sc = std::clamp(sat.submental_neck_mm / 4.2f, 0.68f, 1.52f) * h_sc;
    acc_fac.append_facial_compartment(
        grid, jaw_proj_ref,
        jaw_c + V3{0.0f, -0.012f * h_sc, 0.048f * h_sc},
        {1.0f, 0.0f, 0.0f}, {0.0f, 0.94f, 0.34f},
        0.029f * h_sc, 0.018f * h_sc, 0.0022f * f_sc, 0.0003f, 0.0f, 0.0f,
        j_md, j_md, 1.0f, 3.6f);
    acc_fac.append_facial_compartment(
        grid, jaw_c + V3{0.0f, 0.024f * h_sc, -0.006f * h_sc},
        jaw_c + V3{0.0f, -0.026f * h_sc, 0.016f * h_sc},
        {1.0f, 0.0f, 0.0f}, {0.0f, 0.34f, 0.94f},
        0.034f * sub_sc, 0.021f * sub_sc, 0.0027f * sub_sc, 0.0003f, 0.0f, -0.10f,
        j_md, j_cv, 0.72f, 3.6f);
    res.specialized_pads_built += 2u;
  }

  // ================================================================================================
  // 5. `Adipose_StructuralVisceralPads` (`VisceralAdipose = 184u`):
  //    C-Shaped Perirenal/Gerota Capsules, Fenestrated Multi-Lobulated Greater Omentum Apron,
  //    Y-Branching Epicardial Coronary Sulcus Fat (LAD + RCA + Apex), Retzius & Ischioanal Pads,
  //    Multi-Lobulated Hoffa + Ligamentum Mucosum + Suprapatellar/Prefemoral Knee Pads,
  //    Kager Pre-Achilles + Cupped Heel Pad + 5-Head Metatarsal Plantar Shock Cushion!
  // ================================================================================================
  if (do_str) {
    const float vat_sc = std::clamp(res.physio.perirenal_fat_mm / 8.0f, 0.62f, 1.82f) * h_sc;
    const float hof_sc = std::cbrt(res.physio.hoffa_pad_vol_cm3_side / 23.0f) * h_sc;
    const float heel_sc = (sat.plantar_heel_pad_mm / 17.5f) * h_sc;

    // 5A. Bilateral C-Shaped Multi-Lobulated Perirenal / Pararenal Fat Capsules (Gerota's Bed)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      V3 kid_c{s * 0.052f * h_sc, lerp3(V3{0.0f, t12_y, 0.0f}, V3{0.0f, l3_y, 0.0f}, 0.45f).y + (si == 0 ? 0.008f : -0.008f) * h_sc,
               pelv_c.z - 0.012f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Kidneys", kid_c, 0.068f * h_sc, sn)) {
        kid_c = sn + V3{s * 0.008f * h_sc, 0.0f, -0.011f * h_sc};
        res.bridged_live_organs = true;
      }
      // Posterior-lateral main Gerota cushion cupping kidney cortex
      acc_str.append_sculpted_pad(kid_c, {s, 0.0f, 0.28f}, {0.0f, 1.0f, 0.0f},
                                  0.025f * vat_sc, 0.052f * vat_sc, 0.017f * vat_sc,
                                  10, 14, j_lu, j_th, 0.78f, BoneMaterialKind::VisceralAdipose, 0.10f, 0.42f, 0.12f);
      // Superior & inferior perirenal polar cushions wrapping upper/lower renal poles!
      acc_str.append_sculpted_pad(kid_c + V3{-s * 0.006f * h_sc, +0.044f * vat_sc, 0.006f * h_sc},
                                  {s, 0.25f, 0.2f}, {0.0f, 1.0f, 0.2f},
                                  0.018f * vat_sc, 0.018f * vat_sc, 0.014f * vat_sc,
                                  7, 10, j_lu, j_th, 0.65f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.30f, 0.11f);
      acc_str.append_sculpted_pad(kid_c + V3{-s * 0.004f * h_sc, -0.046f * vat_sc, 0.008f * h_sc},
                                  {s, -0.25f, 0.2f}, {0.0f, 1.0f, 0.2f},
                                  0.020f * vat_sc, 0.021f * vat_sc, 0.015f * vat_sc,
                                  7, 10, j_lu, j_pe, 0.82f, BoneMaterialKind::VisceralAdipose, 0.15f, 0.28f, 0.11f);
      ++res.specialized_pads_built;
    }

    // 5B. High-Res Draped Multi-Lobulated Greater Omentum Apron (48x36 continuous scalloped epiploic
    //     fabric with organic gastroepiploic vascular arcade ridges & soft peritoneal dimples — ZERO square holes!)
    {
      const PartBBox* bb_si = get_bb("Organ_SmallIntestine");
      const float y_top = bb_si ? (bb_si->bmax.y - 0.004f * h_sc) : (t12_y - 0.068f * h_sc);
      const float y_bot = bb_si ? (bb_si->bmin.y + 0.028f * h_sc) : (l3_y - 0.080f * h_sc);
      const float x_half = bb_si ? std::min(0.090f * h_sc, (bb_si->bmax.x - bb_si->bmin.x) * 0.49f) : (0.078f * h_sc);
      const float base_fb_z = bb_si ? (bb_si->bmax.z + 0.004f * h_sc) : (stern_bot.z + 0.004f * h_sc);
      if (bb_si) res.bridged_live_organs = true;

      constexpr int kOU = 48;
      constexpr int kOV = 36;
      const size_t n_sheet = static_cast<size_t>(kOU * kOV);
      const uint32_t v_base = static_cast<uint32_t>(acc_str.mesh.positions.size() / 3u);
      const uint8_t mat_va = static_cast<uint8_t>(BoneMaterialKind::VisceralAdipose);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
      const float om_thick = std::clamp(res.physio.omental_thickness_mm * 0.00058f, 0.0034f, 0.0098f);

      std::vector<V3> pts(n_sheet * 2u);
      std::vector<uint8_t> aos(n_sheet * 2u, 226u);
      std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});

      for (int iv = 0; iv < kOV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kOV - 1);
        for (int iu = 0; iu < kOU; ++iu) {
          const float uf = (static_cast<float>(iu) / static_cast<float>(kOU - 1)) * 2.0f - 1.0f;
          const float top_round = 0.86f + 0.14f * smoothstep01(0.0f, 0.24f, vf);
          const float bot_round = 1.0f - 0.16f * vf * vf;
          const float side_wave = 1.0f + 0.04f * std::sin(vf * 4.5f * kPi + uf);
          const float px = uf * x_half * top_round * bot_round * side_wave;
          const float y_top_curved = y_top - 0.015f * h_sc * (uf * uf);
          // Deep organic multi-lobed scalloped lower epiploic fringe built directly into the continuous apron!
          const float scallop = (0.0110f * std::sin(uf * 3.5f * kPi + 0.35f) +
                                 0.0062f * std::cos(uf * 6.5f * kPi - 0.80f) +
                                 0.0032f * std::sin(uf * 11.0f * kPi)) * h_sc * (1.0f - 0.45f * uf * uf) * std::pow(vf, 1.6f);
          const float arch_bot = 0.020f * h_sc * (uf * uf);
          const float py = y_top_curved * (1.0f - vf) + (y_bot + arch_bot + scallop) * vf;
          const float bowel_z = grid.sample_anterior_bowel_z(px, py, 0.036f * h_sc, base_fb_z - 0.012f * h_sc * uf * uf);
          // Organic meandering gastroepiploic vascular arcades + plump fatty epiploic lobules + recessed lacy valleys!
          const float arcade = 0.5f + 0.5f * std::cos(uf * 4.5f * kPi + 0.85f * std::sin(vf * 2.8f * kPi));
          const float lob_mac = 0.5f + 0.5f * std::sin(uf * 7.5f * kPi + 0.6f * vf) * std::cos(vf * 6.5f * kPi - 0.5f * uf);
          const float lob_fin = 0.5f + 0.5f * std::sin(uf * 15.0f * kPi - vf * 5.0f) * std::cos(vf * 13.0f * kPi + uf * 4.0f);
          const float drape_wave = 0.0022f * std::sin(uf * 2.5f * kPi + 0.8f * vf) * std::sin(vf * kPi) * h_sc;
          const float pz_back = bowel_z + 0.0028f * h_sc + drape_wave;
          const float edge_t = smoothstep01(0.0f, 0.14f, 1.0f - std::fabs(uf)) *
                               smoothstep01(0.0f, 0.14f, 1.0f - vf) *
                               smoothstep01(0.0f, 0.10f, vf);
          const float relief = 0.42f + 0.58f * (0.48f * arcade + 0.34f * lob_mac + 0.18f * lob_fin);
          const float pz_front = pz_back + om_thick * (0.18f + 0.82f * edge_t) * relief;
          const size_t idx = static_cast<size_t>(iv * kOU + iu);
          pts[idx] = {px, py, pz_front};
          pts[n_sheet + idx] = {px, py, pz_back};
          const float ao_v = 0.64f + 0.34f * relief;
          aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_v * 255.0f), 140L, 250L));
          aos[n_sheet + idx] = 172u;
        }
      }

      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>((kOU - 1) * (kOV - 1) * 12));
      auto emit_apron = [&](size_t off, bool back_face) {
        for (int iv = 0; iv + 1 < kOV; ++iv) {
          for (int iu = 0; iu + 1 < kOU; ++iu) {
            const uint32_t a = static_cast<uint32_t>(off + static_cast<size_t>(iv * kOU + iu));
            const uint32_t b = static_cast<uint32_t>(off + static_cast<size_t>(iv * kOU + iu + 1));
            const uint32_t c = static_cast<uint32_t>(off + static_cast<size_t>((iv + 1) * kOU + iu));
            const uint32_t d = static_cast<uint32_t>(off + static_cast<size_t>((iv + 1) * kOU + iu + 1));
            const uint32_t q_ant[6] = {a, c, d, a, d, b};
            const uint32_t q_pos[6] = {a, d, c, a, b, d};
            const uint32_t* qt = back_face ? q_pos : q_ant;
            for (int t = 0; t < 2; ++t) {
              const uint32_t t0 = qt[t * 3 + 0], t1 = qt[t * 3 + 1], t2 = qt[t * 3 + 2];
              const V3 fn = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
              nrms[t0] = nrms[t0] + fn; nrms[t1] = nrms[t1] + fn; nrms[t2] = nrms[t2] + fn;
              tris.push_back(v_base + t0); tris.push_back(v_base + t1); tris.push_back(v_base + t2);
            }
          }
        }
      };
      emit_apron(0u, false);
      emit_apron(n_sheet, true);
      for (size_t i = 0; i < pts.size(); ++i) {
        const V3 vn = (len3(nrms[i]) > 1e-8f) ? norm3(nrms[i]) : V3{0.0f, 0.0f, (i < n_sheet ? 1.0f : -1.0f)};
        acc_str.mesh.positions.push_back(pts[i].x); acc_str.mesh.positions.push_back(pts[i].y); acc_str.mesh.positions.push_back(pts[i].z);
        acc_str.mesh.normals.push_back(vn.x);       acc_str.mesh.normals.push_back(vn.y);       acc_str.mesh.normals.push_back(vn.z);
        acc_str.mesh.vertex_ao.push_back(aos[i]);
        acc_str.mesh.vertex_material.push_back(mat_va);
        acc_str.mesh.vertex_joint_id.push_back(j_lu);
        acc_str.mesh.vertex_joint_id_b.push_back(j_pe);
        acc_str.mesh.vertex_joint_w_a.push_back(0.72f);
        acc_str.mesh.vertex_fiber_oct.push_back(f_oct[0]); acc_str.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      acc_str.mesh.indices.insert(acc_str.mesh.indices.end(), tris.begin(), tris.end());
      ++res.specialized_pads_built;
    }

    // 5C. Sleek Y-Branching Epicardial Coronary Sulcus Fat Ribbons (LAD + Diagonal + Right AV Sulcus!)
    {
      const PartBBox* bb_ht = get_bb("Organ_Heart");
      const V3 hc = bb_ht ? bb_ht->ctr : V3{+0.024f * h_sc, lerp3(stern_bot, stern_top, 0.36f).y, stern_bot.z - 0.024f * h_sc};
      auto snap_heart = [&](const V3& q) -> V3 {
        V3 sn{}, hn{};
        if (snap_to_part_vertex(skel, pm, "Organ_Heart", q, 0.060f * h_sc, sn, &hn)) {
          res.bridged_live_organs = true;
          return sn + hn * (0.0012f * h_sc);
        }
        return q;
      };
      const float ep_r = std::clamp(res.physio.epicardial_fat_mm * 0.00072f, 0.0022f, 0.0062f);
      // 1) Anterior Interventricular (LAD) Sulcus ribbon tapering smoothly to apex
      const V3 lad0 = snap_heart(hc + V3{+0.004f * h_sc, +0.036f * h_sc, +0.032f * h_sc});
      const V3 lad1 = snap_heart(hc + V3{+0.022f * h_sc, +0.006f * h_sc, +0.038f * h_sc});
      const V3 lad2 = snap_heart(hc + V3{+0.040f * h_sc, -0.026f * h_sc, +0.030f * h_sc});
      acc_str.append_curved_tube(lad0, lad1, lad2, ep_r * 1.10f, ep_r * 0.45f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
      // 2) First Diagonal branch sulcus ribbon
      const V3 diag_end = snap_heart(hc + V3{+0.044f * h_sc, -0.004f * h_sc, +0.024f * h_sc});
      acc_str.append_curved_tube(lad1, lerp3(lad1, diag_end, 0.5f), diag_end, ep_r * 0.72f, ep_r * 0.32f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
      // 3) Right Coronary (Atrioventricular) Sulcus ribbon
      const V3 rca0 = snap_heart(hc + V3{-0.006f * h_sc, +0.034f * h_sc, +0.032f * h_sc});
      const V3 rca1 = snap_heart(hc + V3{-0.026f * h_sc, +0.004f * h_sc, +0.032f * h_sc});
      const V3 rca2 = snap_heart(hc + V3{-0.018f * h_sc, -0.028f * h_sc, +0.026f * h_sc});
      acc_str.append_curved_tube(rca0, rca1, rca2, ep_r * 1.15f, ep_r * 0.52f, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose);
      ++res.specialized_pads_built;
    }

    // 5D. Retropubic Space of Retzius + Bilateral Pyramidal Ischioanal Fossa Cushions
    {
      const V3 retz_c = sym_c + V3{0.0f, 0.012f * h_sc, -0.014f * h_sc};
      acc_str.append_sculpted_pad(retz_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.2f},
                                  0.026f * h_sc, 0.017f * h_sc, 0.0085f * vat_sc,
                                  7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.24f, 0.09f);
      ++res.specialized_pads_built;
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 isch_c{s * 0.034f * h_sc, sym_c.y - 0.022f * h_sc, pelv_c.z - 0.016f * h_sc};
        acc_str.append_sculpted_pad(isch_c, {s, 0.0f, 0.2f}, {0.0f, 1.0f, 0.0f},
                                    0.017f * h_sc, 0.023f * h_sc, 0.020f * h_sc,
                                    7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.28f, 0.16f, 0.10f);
        ++res.specialized_pads_built;
      }
    }

    // 5E. Complete Bilateral Knee (Hoffa + Alar Wings + Ligamentum Mucosum + Suprapatellar + Prefemoral)
    //     & Foot (Kager Pre-Achilles + Cupped Calcaneal Heel + 5-Head Metatarsal Plantar Shock Pad)!
    for (int si = 0; si < 2; ++si) {
      const bool is_left = (si == 0);
      const char* suf = is_left ? "_L" : "_R";
      const uint8_t j_thg = static_cast<uint8_t>(is_left ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>(is_left ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>(is_left ? RigJointId::FootL     : RigJointId::FootR);
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      // 1) Multi-Lobulated Pyramidal Hoffa Infrapatellar Fat Pad + Alar Folds + Ligamentum Mucosum
      const PartBBox* bb_pat = get_bb(std::string("Patella") + suf);
      const V3 hoffa_c = bb_pat
                             ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.008f * h_sc, bb_pat->bmin.z - 0.007f * h_sc}
                             : (p_kn + V3{0.0f, -0.016f * h_sc, 0.032f * h_sc});
      acc_str.append_sculpted_pad(hoffa_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, -0.94f},
                                  0.024f * hof_sc, 0.017f * hof_sc, 0.012f * hof_sc,
                                  9, 12, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.44f, 0.30f, 0.11f);
      for (int w = -1; w <= 1; w += 2) {
        const V3 wing_c = hoffa_c + V3{static_cast<float>(w) * 0.015f * hof_sc, 0.003f * h_sc, -0.004f * h_sc};
        acc_str.append_sculpted_pad(wing_c, {static_cast<float>(w) * 0.7f, 0.7f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                    0.010f * hof_sc, 0.009f * hof_sc, 0.006f * hof_sc,
                                    6, 8, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.35f, 0.25f, 0.08f);
      }
      // Ligamentum mucosum (infrapatellar synovial plica) extending posteriorly into femoral intercondylar notch!
      acc_str.append_curved_tube(
          hoffa_c + V3{0.0f, 0.003f * h_sc, -0.008f * h_sc},
          hoffa_c + V3{0.0f, 0.010f * h_sc, -0.022f * h_sc},
          p_kn + V3{0.0f, 0.008f * h_sc, -0.004f * h_sc},
          0.0032f * h_sc, 0.0018f * h_sc, j_leg, j_thg, 0.65f, BoneMaterialKind::VisceralAdipose);
      // Quadriceps (Suprapatellar) + Prefemoral Fat Pads above superior patellar pole!
      const V3 supra_c = bb_pat
                             ? V3{bb_pat->ctr.x, bb_pat->bmax.y + 0.010f * h_sc, bb_pat->bmin.z - 0.002f * h_sc}
                             : (p_kn + V3{0.0f, 0.036f * h_sc, 0.028f * h_sc});
      acc_str.append_sculpted_pad(supra_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.15f},
                                  0.016f * h_sc, 0.011f * h_sc, 0.0065f * h_sc,
                                  6, 9, j_thg, j_leg, 0.65f, BoneMaterialKind::VisceralAdipose, 0.35f, 0.22f, 0.09f);
      acc_str.append_sculpted_pad(supra_c + V3{0.0f, 0.006f * h_sc, -0.013f * h_sc}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.10f},
                                  0.018f * h_sc, 0.014f * h_sc, 0.0065f * h_sc,
                                  6, 9, j_thg, j_thg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.30f, 0.26f, 0.09f);

      // 2) Kager's Pre-Achilles Triangular Fat Pad directly above calcaneus & anterior to Achilles!
      const PartBBox* bb_cal = get_bb(std::string("Cal") + suf);
      const V3 kager_c = bb_cal
                             ? V3{bb_cal->ctr.x, bb_cal->bmax.y + 0.022f * h_sc, bb_cal->bmin.z + 0.014f * h_sc}
                             : (p_ak + V3{0.0f, 0.020f * h_sc, -0.028f * h_sc});
      acc_str.append_sculpted_pad(kager_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.15f},
                                  0.013f * h_sc, 0.024f * h_sc, 0.0135f * h_sc,
                                  7, 10, j_leg, j_ft, 0.65f, BoneMaterialKind::VisceralAdipose, 0.44f, 0.20f, 0.09f);

      // 3) Cupped Chambered Calcaneal Plantar Heel Cushion cradling posterior calcaneal tuberosity!
      const float cal_hw = bb_cal ? std::clamp((bb_cal->bmax.x - bb_cal->bmin.x) * 0.49f, 0.014f * h_sc, 0.022f * h_sc)
                                  : (0.018f * h_sc);
      const float cal_hl = bb_cal ? std::clamp((bb_cal->bmax.z - bb_cal->bmin.z) * 0.34f, 0.018f * h_sc, 0.026f * h_sc)
                                  : (0.022f * h_sc);
      const V3 heel_c = bb_cal
                            ? V3{bb_cal->ctr.x, bb_cal->bmin.y - 0.0040f * heel_sc, bb_cal->bmin.z + cal_hl * 0.72f}
                            : (p_ak + V3{0.0f, -0.064f * h_sc, -0.024f * h_sc});
      acc_str.append_sculpted_pad(heel_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                  cal_hw, cal_hl, 0.0085f * heel_sc,
                                  8, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.14f, 0.44f, 0.06f);

      // 4) 5-Head Metatarsal Plantar Ball-of-Foot Shock Pad beneath live FootMeta1..5 distal heads!
      const PartBBox* bb_m1 = get_bb(std::string("FootMeta1") + suf);
      const PartBBox* bb_m5 = get_bb(std::string("FootMeta5") + suf);
      if (bb_m1 && bb_m5) {
        const V3 ball_c{0.5f * (bb_m1->ctr.x + bb_m5->ctr.x),
                        std::min(bb_m1->bmin.y, bb_m5->bmin.y) - 0.0032f * h_sc,
                        0.5f * (bb_m1->bmax.z + bb_m5->bmax.z) - 0.008f * h_sc};
        const float ball_w = std::clamp(std::fabs(bb_m1->ctr.x - bb_m5->ctr.x) * 0.62f, 0.024f * h_sc, 0.044f * h_sc);
        acc_str.append_sculpted_pad(ball_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                    ball_w, 0.017f * h_sc, 0.0058f * heel_sc,
                                    7, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.10f, 0.36f, 0.07f);
      }
      res.specialized_pads_built += 5u;
    }
  }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // ================================================================================================
  // 6. `Adipose_PerinealGenital` (`FMA20462`, 7th Layer — FULL EDITION ONLY, morph=1, rig=1!):
  //    High-detail clinical adult external perineal & genital adipose-mucosal structures dynamically
  //    anchored to live `pts_sat_intact` (Lloyd 2005, Kreklau 2018, Veale 2015, PMC12941697).
  // ================================================================================================
  if (do_per) {
    res.perineal_structures_built = build_adult_perineal_genital_layer(
        acc_per, pts_sat_intact, pr_clean_saved, sym_c, pelv_c, is_male, age_y, h_sc, genome.phenotype, j_pe);
  }
  std::array<TissueMeshAccum*, 7> layers{&acc_fas, &acc_fac, &acc_tor, &acc_mam, &acc_str, &acc_lmb, &acc_per};
#else
  std::array<TissueMeshAccum*, 6> layers{&acc_fas, &acc_fac, &acc_tor, &acc_mam, &acc_str, &acc_lmb};
#endif
  for (auto* acc : layers) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(acc->mesh));
  }
  return res;
}

AdiposeFasciaAuditReport audit_adipose_fascia_anatomy(const ProceduralSkeleton& skel) {
  AdiposeFasciaAuditReport rep{};
  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);

  auto find_part = [&](const char* nm) -> const ProceduralBoneMesh* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &skel.parts[it->second.part_idx] : nullptr;
  };

  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    if (pt.name.rfind("Fascia_", 0) == 0) ++rep.fascia_layer_count;
    if (pt.name.rfind("Adipose_", 0) == 0) ++rep.adipose_layer_count;
  }

  if (const auto* tor = find_part("Adipose_TorsoSubcutaneous")) {
    const size_t nv = tor->positions.size() / 3u;
    double sr = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = tor->positions[i * 3u];
      const float z = tor->positions[i * 3u + 2u];
      sr += std::sqrt(x * x + z * z);
    }
    if (nv > 0u) rep.torso_mean_outer_radius_mm = static_cast<float>((sr / static_cast<double>(nv)) * 1000.0);
  }

  if (const auto* lmb = find_part("Adipose_LimbsGluteal")) {
    const uint8_t j_arm_l = static_cast<uint8_t>(RigJointId::UpperArmL);
    const uint8_t j_thg_l = static_cast<uint8_t>(RigJointId::ThighL);
    const V3 p_sh{rig.joints[j_arm_l].pivot[0], rig.joints[j_arm_l].pivot[1], rig.joints[j_arm_l].pivot[2]};
    const V3 p_el{rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[0],
                  rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[1],
                  rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[2]};
    const V3 p_hp{rig.joints[j_thg_l].pivot[0], rig.joints[j_thg_l].pivot[1], rig.joints[j_thg_l].pivot[2]};
    const V3 p_kn{rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[0],
                  rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[1],
                  rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[2]};
    const V3 arm_ax = norm3(p_el - p_sh);
    const V3 thg_ax = norm3(p_kn - p_hp);
    const float arm_len = std::max(0.15f, len3(p_el - p_sh));
    const float thg_len = std::max(0.20f, len3(p_kn - p_hp));

    double sr_arm = 0.0, sr_thg = 0.0;
    size_t n_arm = 0u, n_thg = 0u;
    const size_t nv = lmb->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (i >= lmb->vertex_joint_id.size()) break;
      const uint8_t j = lmb->vertex_joint_id[i];
      const V3 p{lmb->positions[i * 3u], lmb->positions[i * 3u + 1u], lmb->positions[i * 3u + 2u]};
      if (j == j_arm_l) {
        const float t = dot3(p - p_sh, arm_ax);
        if (t > 0.15f * arm_len && t < 0.85f * arm_len) {
          const V3 d = (p - p_sh) - arm_ax * t;
          sr_arm += len3(d);
          ++n_arm;
        }
      } else if (j == j_thg_l) {
        const float t = dot3(p - p_hp, thg_ax);
        if (t > 0.15f * thg_len && t < 0.85f * thg_len) {
          const V3 d = (p - p_hp) - thg_ax * t;
          sr_thg += len3(d);
          ++n_thg;
        }
      }
    }
    if (n_arm > 0u) rep.upper_arm_mean_outer_radius_mm = static_cast<float>((sr_arm / static_cast<double>(n_arm)) * 1000.0);
    if (n_thg > 0u) rep.thigh_mean_outer_radius_mm = static_cast<float>((sr_thg / static_cast<double>(n_thg)) * 1000.0);
  }

  if (const auto* mam = find_part("Adipose_MammaryCooper")) {
    float zmin = 1e9f, zmax = -1e9f;
    const size_t nv = mam->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float z = mam->positions[i * 3u + 2u];
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
    }
    if (zmax > zmin) rep.mammary_anterior_projection_mm = (zmax - zmin) * 1000.0f;
  }

  if (const auto* per = find_part("Adipose_PerinealGenital")) {
    float zmin = 1e9f, zmax = -1e9f;
    const size_t nv = per->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float z = per->positions[i * 3u + 2u];
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
    }
    if (zmax > zmin) rep.perineal_anterior_projection_mm = (zmax - zmin) * 1000.0f;
  }

  if (const auto* str = find_part("Adipose_StructuralVisceralPads")) {
    if (const auto* pat = find_part("Patella_L")) {
      rep.hoffa_knee_gap_mm = min_dist_between_parts_mm(*str, *pat);
    }
    if (const auto* kid = find_part("Organ_Kidneys")) {
      rep.perirenal_kidney_gap_mm = min_dist_between_parts_mm(*str, *kid);
    }
    if (const auto* cal = find_part("Cal_L")) {
      rep.heel_calcaneus_gap_mm = min_dist_between_parts_mm(*str, *cal);
    }
  }

  rep.valid = (rep.fascia_layer_count >= 1u && rep.adipose_layer_count >= 1u &&
               rep.torso_mean_outer_radius_mm >= 90.0f);
  return rep;
}

}  // namespace bs::anatomy
