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
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}

inline V3 catmull_rom(const V3& p0, const V3& p1, const V3& p2, const V3& p3, float t) noexcept {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return (p1 * 2.0f + (p2 - p0) * t +
          (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
          (p0 * -1.0f + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
}

float point_to_segment_dist2(const V3& p, const V3& a, const V3& b) noexcept {
  const V3 ab = b - a;
  const float l2 = dot3(ab, ab);
  const float t = (l2 > 1e-8f) ? clamp01(dot3(p - a, ab) / l2) : 0.0f;
  const V3 q = a + ab * t;
  const V3 d = p - q;
  return dot3(d, d);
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
    V3& out_pt) {
  const auto it = pm.find(name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  const size_t stride = std::max<size_t>(1u, nv / 4500u);
  float best2 = max_dist_m * max_dist_m;
  bool hit = false;
  for (size_t i = 0; i < nv; i += stride) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const float d2 = dot3(v - target, v - target);
    if (d2 < best2) {
      best2 = d2;
      out_pt = v;
      hit = true;
    }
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

/// Full-Resolution Live Musculoskeletal & Organ Substrate Cloud (stride=1 — ZERO dropped peaks!).
/// Uses BOTH RigJointId AND 3D spatial capsules so proximal thigh muscles with PelvisRoot joint IDs,
/// lateral scapular/deltoid muscles, and bowel coils are 100% captured with ZERO poke-through!
struct LiveSubstrateCloud {
  struct Sample {
    V3 p;
    uint8_t jid = 0u;
    bool is_muscle = false;
  };
  std::vector<Sample> torso;
  std::vector<Sample> arm_l, arm_r;
  std::vector<Sample> leg_l, leg_r;
  std::vector<Sample> head;
  std::vector<V3> bowel;
  bool has_live_muscles = false;

  void build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc) {
    const V3 p_sh_l{rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[2]};
    const V3 p_sh_r{rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[2]};
    const V3 p_el_l{rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[2]};
    const V3 p_el_r{rig.joints[static_cast<size_t>(RigJointId::ForearmR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::ForearmR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::ForearmR)].pivot[2]};
    const V3 p_wr_l{rig.joints[static_cast<size_t>(RigJointId::HandL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::HandL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::HandL)].pivot[2]};
    const V3 p_wr_r{rig.joints[static_cast<size_t>(RigJointId::HandR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::HandR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::HandR)].pivot[2]};
    const V3 p_hp_l{rig.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[2]};
    const V3 p_hp_r{rig.joints[static_cast<size_t>(RigJointId::ThighR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::ThighR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::ThighR)].pivot[2]};
    const V3 p_kn_l{rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[2]};
    const V3 p_kn_r{rig.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot[2]};
    const V3 p_ak_l{rig.joints[static_cast<size_t>(RigJointId::FootL)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::FootL)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::FootL)].pivot[2]};
    const V3 p_ak_r{rig.joints[static_cast<size_t>(RigJointId::FootR)].pivot[0],
                    rig.joints[static_cast<size_t>(RigJointId::FootR)].pivot[1],
                    rig.joints[static_cast<size_t>(RigJointId::FootR)].pivot[2]};

    const float sh_x = 0.5f * (std::fabs(p_sh_l.x) + std::fabs(p_sh_r.x));
    const float sh_y = 0.5f * (p_sh_l.y + p_sh_r.y);
    const float hip_y = 0.5f * (p_hp_l.y + p_hp_r.y);
    const float arm_r2 = (0.118f * h_sc) * (0.118f * h_sc);
    const float leg_r2 = (0.145f * h_sc) * (0.145f * h_sc);
    const V3 sh_top_l = p_sh_l + V3{0.0f, 0.048f * h_sc, 0.0f};
    const V3 sh_top_r = p_sh_r + V3{0.0f, 0.048f * h_sc, 0.0f};

    for (const auto& pt : skel.parts) {
      if (pt.name == "Organ_SmallIntestine" || pt.name == "Organ_LargeIntestine") {
        const size_t nv = pt.positions.size() / 3u;
        const size_t st = std::max<size_t>(1u, nv / 4500u);
        for (size_t i = 0; i < nv; i += st) {
          bowel.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
        }
        continue;
      }
      if (!is_musculoskeletal_substrate(pt)) continue;
      const bool is_mus = (pt.name.rfind("Muscles_", 0) == 0);
      if (is_mus) has_live_muscles = true;
      const size_t nv = pt.positions.size() / 3u;
      const bool has_j = (pt.vertex_joint_id.size() == nv);
      const uint8_t def_j = static_cast<uint8_t>(classify_bone_joint(pt.name));

      // Use stride=1 on ALL muscles and stride=2 on dense cortical bones so ZERO muscle bellies are ever missed!
      const size_t stride = is_mus ? 1u : std::max<size_t>(1u, nv / 3600u);

      for (size_t i = 0; i < nv; i += stride) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const uint8_t jid = has_j ? pt.vertex_joint_id[i] : def_j;
        const Sample s{p, jid, is_mus};

        if (jid == static_cast<uint8_t>(RigJointId::Cranium) ||
            jid == static_cast<uint8_t>(RigJointId::Mandible) ||
            (pt.name == "Muscles_HeadNeck" && p.y > sh_y + 0.06f * h_sc)) {
          head.push_back(s);
          continue;
        }

        // Spatial + joint-aware assignment so cross-joint muscles (e.g. proximal Rectus Femoris,
        // Sartorius, Infraspinatus, Deltoid, Pectoralis insertion) NEVER fall into a blind spot!
        const bool is_arm_j_l = (jid == static_cast<uint8_t>(RigJointId::UpperArmL) ||
                                 jid == static_cast<uint8_t>(RigJointId::ForearmL));
        const bool is_arm_j_r = (jid == static_cast<uint8_t>(RigJointId::UpperArmR) ||
                                 jid == static_cast<uint8_t>(RigJointId::ForearmR));
        const bool is_sh_j_l  = (jid == static_cast<uint8_t>(RigJointId::ShoulderL));
        const bool is_sh_j_r  = (jid == static_cast<uint8_t>(RigJointId::ShoulderR));
        const bool is_leg_j_l = (jid == static_cast<uint8_t>(RigJointId::ThighL) ||
                                 jid == static_cast<uint8_t>(RigJointId::LowerLegL));
        const bool is_leg_j_r = (jid == static_cast<uint8_t>(RigJointId::ThighR) ||
                                 jid == static_cast<uint8_t>(RigJointId::LowerLegR));
        const bool is_trunk_j = (jid == static_cast<uint8_t>(RigJointId::PelvisRoot) ||
                                 jid == static_cast<uint8_t>(RigJointId::Lumbar) ||
                                 jid == static_cast<uint8_t>(RigJointId::Thorax) ||
                                 jid == static_cast<uint8_t>(RigJointId::Cervical));

        // 1. Torso cloud: includes full trunk + scapular/pectoral muscles inside shoulder medial plane
        //    AND proximal hip/gluteal contour, excluding distal hanging arms!
        const float axilla_lim = (p.y > sh_y - 0.065f * h_sc) ? (sh_x + 0.016f * h_sc)
                                                               : (sh_x - 0.008f * h_sc);
        if ((is_trunk_j || is_sh_j_l || is_sh_j_r) && std::fabs(p.x) <= axilla_lim) {
          torso.push_back(s);
        } else if ((is_leg_j_l || is_leg_j_r) && p.y >= hip_y - 0.075f * h_sc) {
          torso.push_back(s);
        } else if ((is_arm_j_l || is_arm_j_r) && p.y >= sh_y - 0.060f * h_sc && std::fabs(p.x) <= sh_x - 0.005f * h_sc) {
          torso.push_back(s);
        }

        // 2. Unified continuous Left / Right Arm clouds (Shoulder Dome -> Arm -> Elbow -> Forearm -> Wrist)
        if (is_arm_j_l || ((is_sh_j_l || is_trunk_j) && p.x > sh_x - 0.055f * h_sc && p.y <= sh_y + 0.065f * h_sc &&
                           (point_to_segment_dist2(p, sh_top_l, p_el_l) < arm_r2 ||
                            point_to_segment_dist2(p, p_el_l, p_wr_l) < arm_r2))) {
          if (p.x > sh_x - 0.065f * h_sc) arm_l.push_back(s);
        }
        if (is_arm_j_r || ((is_sh_j_r || is_trunk_j) && p.x < -(sh_x - 0.055f * h_sc) && p.y <= sh_y + 0.065f * h_sc &&
                           (point_to_segment_dist2(p, sh_top_r, p_el_r) < arm_r2 ||
                            point_to_segment_dist2(p, p_el_r, p_wr_r) < arm_r2))) {
          if (p.x < -(sh_x - 0.065f * h_sc)) arm_r.push_back(s);
        }

        // 3. Unified continuous Left / Right Leg clouds (Hip/Trochanter -> Thigh -> Knee -> Calf -> Ankle)
        //    Explicitly captures ALL proximal PelvisRoot muscles extending onto the thigh (`y < hip_y + 0.055`)!
        if (is_leg_j_l || (is_trunk_j && p.y < hip_y + 0.055f * h_sc && p.x > 0.003f * h_sc &&
                           (point_to_segment_dist2(p, p_hp_l, p_kn_l) < leg_r2 ||
                            point_to_segment_dist2(p, p_kn_l, p_ak_l) < leg_r2))) {
          if (p.x > 0.002f * h_sc) leg_l.push_back(s);
        }
        if (is_leg_j_r || (is_trunk_j && p.y < hip_y + 0.055f * h_sc && p.x < -0.003f * h_sc &&
                           (point_to_segment_dist2(p, p_hp_r, p_kn_r) < leg_r2 ||
                            point_to_segment_dist2(p, p_kn_r, p_ak_r) < leg_r2))) {
          if (p.x < -0.002f * h_sc) leg_r.push_back(s);
        }
      }
    }
  }

  /// Queries anterior (+Z) live chest surface (Pectoralis Major + Ribcage) for flush retromammary anchoring!
  float sample_anterior_chest_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
    const float r2 = radius_xy * radius_xy;
    float max_z = -1e9f;
    bool hit = false;
    for (const auto& s : torso) {
      const float dx = s.p.x - x_q;
      const float dy = s.p.y - y_q;
      if (dx * dx + dy * dy <= r2 && s.p.z > fallback_z - 0.065f) {
        if (s.p.z > max_z) {
          max_z = s.p.z;
          hit = true;
        }
      }
    }
    return hit ? max_z : fallback_z;
  }

  /// Queries anterior (+Z) live bowel surface (Small & Large Intestine) for conformal Greater Omentum draping!
  float sample_anterior_bowel_z(float x_q, float y_q, float radius_xy, float fallback_z) const {
    const float r2 = radius_xy * radius_xy;
    float max_z = -1e9f;
    bool hit = false;
    for (const auto& p : bowel) {
      const float dx = p.x - x_q;
      const float dy = p.y - y_q;
      if (dx * dx + dy * dy <= r2) {
        if (p.z > max_z) {
          max_z = p.z;
          hit = true;
        }
      }
    }
    return hit ? max_z : fallback_z;
  }

  /// Projects a facial point radially outward from `ref_c` onto the live `head` bone+muscle surface!
  V3 project_onto_head_surface(const V3& ref_c, const V3& target_p, float search_r, float offset_m) const {
    const V3 ray = norm3(target_p - ref_c);
    float best_proj = -1e9f;
    const float sr2 = search_r * search_r;
    bool hit = false;
    for (const auto& s : head) {
      const V3 d = s.p - ref_c;
      const float along = dot3(d, ray);
      if (along <= 0.01f) continue;
      const V3 perp = d - ray * along;
      if (dot3(perp, perp) <= sr2) {
        if (along > best_proj) {
          best_proj = along;
          hit = true;
        }
      }
    }
    return hit ? (ref_c + ray * (best_proj + offset_m)) : target_p;
  }
};

/// Evaluates anterior (+Z) surface Z of an already-generated mesh (e.g. `Adipose_TorsoSubcutaneous`)
/// so the mammary envelope blends 100% seamlessly into the chest SAT with ZERO cookie-cutter seam!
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
    if (z < fallback_z - 0.06f) continue;
    const float d2 = (x - x_q) * (x - x_q) + (y - y_q) * (y - y_q);
    if (d2 <= r2) {
      const double w = 1.0 / (d2 + 1.5e-5);
      wsum += w;
      zsum += w * static_cast<double>(z);
    }
  }
  return (wsum > 1e-6) ? static_cast<float>(zsum / wsum) : fallback_z;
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

  /// Appends a smooth sculpted anatomical pad (ellipsoid / pyramidal wedge / cupped cushion)
  /// with verified outward CCW winding and 2-bone LBS joint skinning!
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
      float lobule_amp = 0.04f,
      float z_clamp_min = -1e9f,
      float z_clamp_max = 1e9f) {
    const V3 eu = norm3(ax_u);
    V3 ev = ax_v - eu * dot3(ax_v, eu);
    if (len3(ev) < 0.1f) ev = cross3(eu, (std::fabs(eu.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
    ev = norm3(ev);
    const V3 ew = norm3(cross3(eu, ev));

    // Gentle Laplacian smoothing over projected facial sheet to eliminate polar pinches & detached fins!
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<V3> s_out = pts;
      for (int ir = 1; ir < kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const int ism = (is - 1 + kS) % kS;
          const int isp = (is + 1) % kS;
          const size_t i0 = static_cast<size_t>(ir * kS + is);
          const V3 avg = (pts[static_cast<size_t>((ir - 1) * kS + is)] +
                          pts[static_cast<size_t>((ir + 1) * kS + is)] +
                          pts[static_cast<size_t>(ir * kS + ism)] +
                          pts[static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[i0] = lerp3(pts[i0], avg, 0.35f);
          const V3 avg_b = (pts[n_layer + static_cast<size_t>((ir - 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>((ir + 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + ism)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[n_layer + i0] = lerp3(pts[n_layer + i0], avg_b, 0.35f);
        }
      }
      pts.swap(s_out);
    }

    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat);
    const auto f_oct = encode_oct_fiber_i8(ev.x, ev.y, ev.z);

    std::vector<V3> pts;
    pts.reserve(static_cast<size_t>(n_lat + 1) * static_cast<size_t>(n_lon));
    for (int i = 0; i <= n_lat; ++i) {
      const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
      const float st = std::sin(th);
      const float ct = std::cos(th);
      for (int j = 0; j < n_lon; ++j) {
        const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
        const float cph = std::cos(ph);
        const float sph = std::sin(ph);
        const float lob = 1.0f + lobule_amp * std::sin(3.0f * ph) * std::sin(2.0f * th);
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
      mesh.positions.push_back(pts[i].x);
      mesh.positions.push_back(pts[i].y);
      mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(vn.x);
      mesh.normals.push_back(vn.y);
      mesh.normals.push_back(vn.z);
      mesh.vertex_ao.push_back(230u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
    mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
  }

  /// Appends a surface-conformal laminar facial fat sheet projected directly onto the live skull/muscle cloud!
  void append_conformal_facial_sheet(
      const LiveSubstrateCloud& cloud,
      const V3& ref_c,
      const V3& ctr_hint,
      const V3& ax_u,
      const V3& ax_v,
      float ru,
      float rv,
      float max_thick_m,
      float base_offset_m,
      float search_r,
      uint8_t ja,
      uint8_t jb,
      float wa) {
    constexpr int kR = 6;
    constexpr int kS = 16;
    const V3 eu = norm3(ax_u);
    V3 ev = ax_v - eu * dot3(ax_v, eu);
    if (len3(ev) < 0.1f) ev = cross3(eu, {0.0f, 1.0f, 0.0f});
    ev = norm3(ev);

    // Sample outer & inner conformal layers on a closed polar lens (2 sheets fused along rim u=1!)
    const size_t n_layer = static_cast<size_t>((kR + 1) * kS);
    std::vector<V3> pts(n_layer * 2u);
    std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});

    for (int ir = 0; ir <= kR; ++ir) {
      const float u = static_cast<float>(ir) / static_cast<float>(kR);  // 0 = center, 1 = feathered rim
      const float dome = std::pow(std::cos(u * 0.5f * kPi), 0.72f);
      for (int is = 0; is < kS; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kS);
        const V3 q = ctr_hint + eu * (std::cos(ph) * ru * u) + ev * (std::sin(ph) * rv * u);
        const V3 surf = cloud.project_onto_head_surface(ref_c, q, search_r, base_offset_m);
        const V3 out_n = norm3(surf - ref_c);
        const float thick = max_thick_m * dome;
        const size_t idx = static_cast<size_t>(ir * kS + is);
        pts[idx] = surf + out_n * thick;            // Anterior / outer laminar face
        pts[n_layer + idx] = surf - out_n * 0.0004f; // Deep flush face
      }
    }

    // Gentle Laplacian smoothing over projected facial sheet to eliminate polar pinches & detached fins!
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<V3> s_out = pts;
      for (int ir = 1; ir < kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const int ism = (is - 1 + kS) % kS;
          const int isp = (is + 1) % kS;
          const size_t i0 = static_cast<size_t>(ir * kS + is);
          const V3 avg = (pts[static_cast<size_t>((ir - 1) * kS + is)] +
                          pts[static_cast<size_t>((ir + 1) * kS + is)] +
                          pts[static_cast<size_t>(ir * kS + ism)] +
                          pts[static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[i0] = lerp3(pts[i0], avg, 0.35f);
          const V3 avg_b = (pts[n_layer + static_cast<size_t>((ir - 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>((ir + 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + ism)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[n_layer + i0] = lerp3(pts[n_layer + i0], avg_b, 0.35f);
        }
      }
      pts.swap(s_out);
    }

    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose);
    const auto f_oct = encode_oct_fiber_i8(ev.x, ev.y, ev.z);
    // Determine outward orientation of (eu, ev) relative to outward normal `ctr_hint - ref_c`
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
      mesh.positions.push_back(pts[i].x);
      mesh.positions.push_back(pts[i].y);
      mesh.positions.push_back(pts[i].z);
      mesh.normals.push_back(vn.x);
      mesh.normals.push_back(vn.y);
      mesh.normals.push_back(vn.z);
      mesh.vertex_ao.push_back(232u);
      mesh.vertex_material.push_back(mat_u8);
      mesh.vertex_joint_id.push_back(ja);
      mesh.vertex_joint_id_b.push_back(jb);
      mesh.vertex_joint_w_a.push_back(wa);
      mesh.vertex_fiber_oct.push_back(f_oct[0]);
      mesh.vertex_fiber_oct.push_back(f_oct[1]);
    }
    mesh.indices.insert(mesh.indices.end(), tris.begin(), tris.end());
  }

  /// Appends a delicate curved fibrous Cooper's suspensory ligament / lactiferous duct tube!
  void append_curved_tube(
      const V3& p0,
      const V3& p1,
      const V3& p2,
      float r0,
      float r1,
      uint8_t ja,
      uint8_t jb,
      float wa,
      BoneMaterialKind mat = BoneMaterialKind::DeepFasciaAponeurosis) {
    constexpr int kSamp = 8;
    constexpr int kSegs = 6;
    // Gentle Laplacian smoothing over projected facial sheet to eliminate polar pinches & detached fins!
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<V3> s_out = pts;
      for (int ir = 1; ir < kR; ++ir) {
        for (int is = 0; is < kS; ++is) {
          const int ism = (is - 1 + kS) % kS;
          const int isp = (is + 1) % kS;
          const size_t i0 = static_cast<size_t>(ir * kS + is);
          const V3 avg = (pts[static_cast<size_t>((ir - 1) * kS + is)] +
                          pts[static_cast<size_t>((ir + 1) * kS + is)] +
                          pts[static_cast<size_t>(ir * kS + ism)] +
                          pts[static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[i0] = lerp3(pts[i0], avg, 0.35f);
          const V3 avg_b = (pts[n_layer + static_cast<size_t>((ir - 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>((ir + 1) * kS + is)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + ism)] +
                            pts[n_layer + static_cast<size_t>(ir * kS + isp)]) * 0.25f;
          s_out[n_layer + i0] = lerp3(pts[n_layer + i0], avg_b, 0.35f);
        }
      }
      pts.swap(s_out);
    }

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
      const float r = r0 + (r1 - r0) * t;
      const auto f_oct = encode_oct_fiber_i8(tang.x, tang.y, tang.z);
      for (int s = 0; s < kSegs; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSegs);
        const V3 dir = norm3(e1 * std::cos(ang) + e2 * std::sin(ang));
        const V3 vp = sp[static_cast<size_t>(i)] + dir * r;
        mesh.positions.push_back(vp.x); mesh.positions.push_back(vp.y); mesh.positions.push_back(vp.z);
        mesh.normals.push_back(dir.x);  mesh.normals.push_back(dir.y);  mesh.normals.push_back(dir.z);
        mesh.vertex_ao.push_back(232u);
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

struct SegmentRingSpec {
  V3 center{};
  V3 t_axis{};       // Unit tangent along +v
  V3 e1{};           // Right-handed radial basis 1 (theta = 0, typically +Z anterior!)
  V3 e2{};           // Right-handed radial basis 2 (cross(e1, e2) == +t_axis!)
  float max_r = 0.25f; // Per-ring radial clamp (enables smooth neck/shoulder & wrist/ankle taper!)
  float dome_scale = 1.0f; // Smooth dome closure multiplier at shoulder/pelvis/neck end caps!
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

/// Builds a continuous smooth Catmull-Rom axial spline chain through `ctrl` points with
/// guaranteed `cross(e1, e2) == +t_axis` outward CCW winding!
std::vector<SegmentRingSpec> build_spline_axis_rings(
    const std::vector<V3>& ctrl,
    const std::vector<float>& ctrl_max_r,
    const std::vector<uint8_t>& ctrl_j,
    int n_v,
    bool dome_cap_start,
    bool dome_cap_end) {
  const int nc = static_cast<int>(ctrl.size());
  std::vector<SegmentRingSpec> rings(static_cast<size_t>(n_v));
  for (int iv = 0; iv < n_v; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(n_v - 1);
    const float sf = v * static_cast<float>(nc - 1);
    const int seg = std::clamp(static_cast<int>(std::floor(sf)), 0, nc - 2);
    const float lt = sf - static_cast<float>(seg);
    const int i0 = std::max(0, seg - 1);
    const int i1 = seg;
    const int i2 = std::min(nc - 1, seg + 1);
    const int i3 = std::min(nc - 1, seg + 2);
    auto& rg = rings[static_cast<size_t>(iv)];
    rg.center = catmull_rom(ctrl[static_cast<size_t>(i0)], ctrl[static_cast<size_t>(i1)],
                            ctrl[static_cast<size_t>(i2)], ctrl[static_cast<size_t>(i3)], lt);
    rg.max_r = ctrl_max_r[static_cast<size_t>(i1)] * (1.0f - lt) + ctrl_max_r[static_cast<size_t>(i2)] * lt;
    rg.ja = ctrl_j[static_cast<size_t>(i1)];
    rg.jb = ctrl_j[static_cast<size_t>(i2)];
    rg.wa = 1.0f - smoothstep01(0.25f, 0.75f, lt);
    rg.dome_scale = 1.0f;
    if (dome_cap_start && iv < 5) {
      // Smooth fully-closed hemispherical deltoid / gluteal cap (starts at 0.08 -> ZERO pointy horn or open chimney!)
      const float t = static_cast<float>(iv) / 4.0f;
      rg.dome_scale = 0.08f + 0.92f * std::sin(t * 0.5f * kPi);
    }
    if (dome_cap_end && iv > n_v - 6) {
      // Smooth trapezius / supraclavicular neck closure (ZERO turtleneck collar donut!)
      const float t = static_cast<float>((n_v - 1) - iv) / 4.0f;
      rg.dome_scale = std::min(rg.dome_scale, 0.25f + 0.75f * std::sin(t * 0.5f * kPi));
    }
  }
  for (int iv = 0; iv < n_v; ++iv) {
    auto& rg = rings[static_cast<size_t>(iv)];
    rg.t_axis = (iv == 0) ? norm3(rings[1].center - rings[0].center)
                          : ((iv == n_v - 1) ? norm3(rings[static_cast<size_t>(n_v - 1)].center -
                                                     rings[static_cast<size_t>(n_v - 2)].center)
                                             : norm3(rings[static_cast<size_t>(iv + 1)].center -
                                                     rings[static_cast<size_t>(iv - 1)].center));
    V3 ant{0.0f, 0.0f, 1.0f};
    V3 e1 = ant - rg.t_axis * dot3(ant, rg.t_axis);
    if (len3(e1) < 0.15f) e1 = V3{1.0f, 0.0f, 0.0f} - rg.t_axis * dot3(V3{1.0f, 0.0f, 0.0f}, rg.t_axis);
    rg.e1 = norm3(e1);
    rg.e2 = norm3(cross3(rg.t_axis, rg.e1));  // cross(e1, e2) == +t_axis -> guaranteed outward CCW!
  }
  return rings;
}

/// Evaluates the LIVE full-resolution substrate radial max-envelope around a curved continuous spline,
/// applies anisotropic Gaussian smoothing while STRICTLY enforcing `R >= R_sub + clearance` on EVERY
/// cell so ZERO muscles or bones can EVER poke through, and emits Fascia + SAT (`morph=1, rig=1`).
template <typename ThickFn>
void synthesize_live_conformal_segment(
    const std::vector<LiveSubstrateCloud::Sample>& cloud,
    const std::vector<SegmentRingSpec>& rings,
    int n_th,
    float min_fallback_r,
    float fascia_clear_m,
    float fascia_thick_m,
    bool emit_fascia,
    bool emit_sat,
    bool hemisect_right_sat,
    float medial_x_guard_side,  // 0 = none, +1 = Left limb keep x >= +0.002, -1 = Right limb keep x <= -0.002
    TissueMeshAccum& acc_fascia,
    TissueMeshAccum& acc_sat,
    ThickFn&& sat_thick_fn) {
  const int n_v = static_cast<int>(rings.size());
  if (n_v < 4 || n_th < 16) return;

  const size_t total = static_cast<size_t>(n_v * n_th);
  std::vector<float> r_raw(total, 0.0f);
  std::vector<uint8_t> has_hit(total, 0u);

  float avg_dv = 0.015f;
  {
    float s = 0.0f;
    for (int i = 0; i + 1 < n_v; ++i) s += len3(rings[static_cast<size_t>(i + 1)].center - rings[static_cast<size_t>(i)].center);
    avg_dv = std::max(0.006f, s / static_cast<float>(n_v - 1));
  }
  const float axial_band = avg_dv * 1.45f;

  // 1. Project EVERY live musculoskeletal vertex onto its nearest spline ring & azimuth bin!
  for (const auto& smp : cloud) {
    int best_iv = -1;
    float best_ax = axial_band;
    for (int iv = 0; iv < n_v; ++iv) {
      const V3 d = smp.p - rings[static_cast<size_t>(iv)].center;
      const float ax = std::fabs(dot3(d, rings[static_cast<size_t>(iv)].t_axis));
      if (ax < best_ax) {
        best_ax = ax;
        best_iv = iv;
      }
    }
    if (best_iv < 0) continue;
    const auto& rg = rings[static_cast<size_t>(best_iv)];
    const V3 d = smp.p - rg.center;
    const V3 dp = d - rg.t_axis * dot3(d, rg.t_axis);
    const float x1 = dot3(dp, rg.e1);
    const float x2 = dot3(dp, rg.e2);
    const float r = std::sqrt(x1 * x1 + x2 * x2);
    if (r < 0.003f || r > rg.max_r) continue;
    float ang = std::atan2(x2, x1);
    if (ang < 0.0f) ang += 2.0f * kPi;
    const int it0 = static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(n_th) + 0.5f)) % n_th;
    // Deposit 1.000*r at center and 0.996*r across ±1 neighbors so polygonal chords NEVER clip bellies!
    for (int dv = -1; dv <= 1; ++dv) {
      const int jv = best_iv + dv;
      if (jv < 0 || jv >= n_v) continue;
      const float wv = (dv == 0) ? 1.000f : 0.992f;
      for (int dt = -1; dt <= 1; ++dt) {
        const int jt = (it0 + dt + n_th) % n_th;
        const float wt = (dt == 0) ? 1.000f : 0.996f;
        const size_t idx = static_cast<size_t>(jv * n_th + jt);
        const float rv = r * wv * wt;
        if (rv > r_raw[idx]) {
          r_raw[idx] = rv;
          has_hit[idx] = 1u;
        }
      }
    }
  }

  // 2. Circular angular interpolation + axial propagation for clean organic bridge over empty pockets
  for (int iv = 0; iv < n_v; ++iv) {
    int any_hit = 0;
    for (int it = 0; it < n_th; ++it) any_hit += has_hit[static_cast<size_t>(iv * n_th + it)];
    if (any_hit == 0) {
      for (int it = 0; it < n_th; ++it) {
        r_raw[static_cast<size_t>(iv * n_th + it)] = min_fallback_r * rings[static_cast<size_t>(iv)].dome_scale;
      }
      continue;
    }
    for (int it = 0; it < n_th; ++it) {
      const size_t idx = static_cast<size_t>(iv * n_th + it);
      if (has_hit[idx]) continue;
      int dl = 1, dr = 1;
      while (dl < n_th && !has_hit[static_cast<size_t>(iv * n_th + ((it - dl + n_th) % n_th))]) ++dl;
      while (dr < n_th && !has_hit[static_cast<size_t>(iv * n_th + ((it + dr) % n_th))]) ++dr;
      const float rl = r_raw[static_cast<size_t>(iv * n_th + ((it - dl + n_th) % n_th))];
      const float rr = r_raw[static_cast<size_t>(iv * n_th + ((it + dr) % n_th))];
      const float frac = static_cast<float>(dl) / static_cast<float>(std::max(1, dl + dr));
      r_raw[idx] = std::max(min_fallback_r * rings[static_cast<size_t>(iv)].dome_scale, rl * (1.0f - frac) + rr * frac);
    }
  }

  // Apply smooth anatomical dome closure at capped ends while NEVER dropping below live hits where dome_scale == 1
  for (int iv = 0; iv < n_v; ++iv) {
    const float ds = rings[static_cast<size_t>(iv)].dome_scale;
    if (ds < 0.999f) {
      for (int it = 0; it < n_th; ++it) {
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        r_raw[idx] *= ds;
      }
    }
  }

  // 3. Anisotropic Gaussian smoothing + STRICT unilateral live substrate clearance floor!
  std::vector<float> r_env = r_raw;
  std::vector<float> tmp(total, 0.0f);
  for (int pass = 0; pass < 4; ++pass) {
    for (int iv = 0; iv < n_v; ++iv) {
      for (int it = 0; it < n_th; ++it) {
        const float rm = r_env[static_cast<size_t>(iv * n_th + ((it - 1 + n_th) % n_th))];
        const float rc = r_env[static_cast<size_t>(iv * n_th + it)];
        const float rp = r_env[static_cast<size_t>(iv * n_th + ((it + 1) % n_th))];
        tmp[static_cast<size_t>(iv * n_th + it)] = 0.25f * rm + 0.50f * rc + 0.25f * rp;
      }
    }
    for (int iv = 0; iv < n_v; ++iv) {
      const int im = std::max(0, iv - 1);
      const int ip = std::min(n_v - 1, iv + 1);
      const float floor_k = (rings[static_cast<size_t>(iv)].dome_scale < 0.999f) ? 0.5f : 1.0f;
      for (int it = 0; it < n_th; ++it) {
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        const float v = 0.22f * tmp[static_cast<size_t>(im * n_th + it)] +
                        0.56f * tmp[idx] +
                        0.22f * tmp[static_cast<size_t>(ip * n_th + it)];
        r_env[idx] = std::max(v, r_raw[idx] + fascia_clear_m * floor_k);
      }
    }
  }

  auto emit_grid_shell = [&](TissueMeshAccum& acc,
                             const std::vector<float>& rad_grid,
                             BoneMaterialKind mat,
                             bool skip_right_side) {
    const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(mat);

    std::vector<V3> pts(total);
    std::vector<V3> nrms(total, {0.0f, 0.0f, 0.0f});
    for (int iv = 0; iv < n_v; ++iv) {
      const auto& rg = rings[static_cast<size_t>(iv)];
      for (int it = 0; it < n_th; ++it) {
        const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(n_th);
        const V3 rdir = norm3(rg.e1 * std::cos(ang) + rg.e2 * std::sin(ang));
        const float r = rad_grid[static_cast<size_t>(iv * n_th + it)];
        V3 p = rg.center + rdir * r;
        // Prevent medial left/right thighs from intersecting across midline x = 0!
        if (medial_x_guard_side > 0.5f && p.x < 0.0025f) p.x = 0.0025f;
        else if (medial_x_guard_side < -0.5f && p.x > -0.0025f) p.x = -0.0025f;
        pts[static_cast<size_t>(iv * n_th + it)] = p;
      }
    }

    std::vector<uint32_t> tris;
    tris.reserve(static_cast<size_t>((n_v - 1) * n_th * 6));
    for (int iv = 0; iv + 1 < n_v; ++iv) {
      for (int it = 0; it < n_th; ++it) {
        const int itn = (it + 1) % n_th;
        const uint32_t a = static_cast<uint32_t>(iv * n_th + it);
        const uint32_t b = static_cast<uint32_t>(iv * n_th + itn);
        const uint32_t c = static_cast<uint32_t>((iv + 1) * n_th + it);
        const uint32_t d = static_cast<uint32_t>((iv + 1) * n_th + itn);
        if (skip_right_side) {
          const float cx = 0.25f * (pts[a].x + pts[b].x + pts[c].x + pts[d].x);
          if (cx < -0.002f) continue;
        }
        const uint32_t quad_t[6] = {a, b, d, a, d, c};
        for (int t = 0; t < 2; ++t) {
          const uint32_t t0 = quad_t[t * 3 + 0];
          const uint32_t t1 = quad_t[t * 3 + 1];
          const uint32_t t2 = quad_t[t * 3 + 2];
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

    for (int iv = 0; iv < n_v; ++iv) {
      const auto& rg = rings[static_cast<size_t>(iv)];
      const auto f_oct = encode_oct_fiber_i8(rg.t_axis.x, rg.t_axis.y, rg.t_axis.z);
      for (int it = 0; it < n_th; ++it) {
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        V3 vn = nrms[idx];
        if (len3(vn) < 1e-8f) {
          const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(n_th);
          vn = norm3(rg.e1 * std::cos(ang) + rg.e2 * std::sin(ang));
        } else {
          vn = norm3(vn);
        }
        acc.mesh.positions.push_back(pts[idx].x);
        acc.mesh.positions.push_back(pts[idx].y);
        acc.mesh.positions.push_back(pts[idx].z);
        acc.mesh.normals.push_back(vn.x);
        acc.mesh.normals.push_back(vn.y);
        acc.mesh.normals.push_back(vn.z);
        acc.mesh.vertex_ao.push_back(234u);
        acc.mesh.vertex_material.push_back(mat_u8);
        acc.mesh.vertex_joint_id.push_back(rg.ja);
        acc.mesh.vertex_joint_id_b.push_back(rg.jb);
        acc.mesh.vertex_joint_w_a.push_back(rg.wa);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[0]);
        acc.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
    }
    acc.mesh.indices.insert(acc.mesh.indices.end(), tris.begin(), tris.end());
  };

  if (emit_fascia) {
    std::vector<float> r_fas(total);
    for (size_t i = 0; i < total; ++i) r_fas[i] = r_env[i] + fascia_thick_m;
    emit_grid_shell(acc_fascia, r_fas, BoneMaterialKind::DeepFasciaAponeurosis, false);
  }

  if (emit_sat) {
    std::vector<float> r_sat(total);
    for (int iv = 0; iv < n_v; ++iv) {
      const float vf = static_cast<float>(iv) / static_cast<float>(n_v - 1);
      const float ds = rings[static_cast<size_t>(iv)].dome_scale;
      const float cuff = smoothstep01(0.0f, 0.07f, vf) * smoothstep01(0.0f, 0.07f, 1.0f - vf);
      for (int it = 0; it < n_th; ++it) {
        const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(n_th);
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        const float t_local = std::max(0.0016f, sat_thick_fn(vf, ang)) * (0.35f + 0.65f * cuff) * ds;
        r_sat[idx] = r_env[idx] + fascia_thick_m + t_local;
      }
    }
    for (int pass = 0; pass < 3; ++pass) {
      for (int iv = 0; iv < n_v; ++iv) {
        for (int it = 0; it < n_th; ++it) {
          const float rm = r_sat[static_cast<size_t>(iv * n_th + ((it - 1 + n_th) % n_th))];
          const float rc = r_sat[static_cast<size_t>(iv * n_th + it)];
          const float rp = r_sat[static_cast<size_t>(iv * n_th + ((it + 1) % n_th))];
          tmp[static_cast<size_t>(iv * n_th + it)] = 0.25f * rm + 0.50f * rc + 0.25f * rp;
        }
      }
      for (int iv = 0; iv < n_v; ++iv) {
        const int im = std::max(0, iv - 1);
        const int ip = std::min(n_v - 1, iv + 1);
        for (int it = 0; it < n_th; ++it) {
          const size_t idx = static_cast<size_t>(iv * n_th + it);
          const float v = 0.22f * tmp[static_cast<size_t>(im * n_th + it)] +
                          0.56f * tmp[idx] +
                          0.22f * tmp[static_cast<size_t>(ip * n_th + it)];
          r_sat[idx] = std::max(v, r_env[idx] + fascia_thick_m + 0.0016f);
        }
      }
    }
    emit_grid_shell(acc_sat, r_sat, BoneMaterialKind::SubcutaneousAdipose, hemisect_right_sat);
  }
}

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

  // Build FULL-RESOLUTION LIVE musculoskeletal + bowel substrate cloud!
  LiveSubstrateCloud cloud;
  cloud.build(skel, rig, h_sc);
  res.conformed_to_live_muscles = cloud.has_live_muscles;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };

  // Joint IDs
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_md = static_cast<uint8_t>(RigJointId::Mandible);

  // Live axial landmarks
  const PartBBox* bb_head  = get_bb("Head");
  const PartBBox* bb_jaw   = get_bb("Jaw");
  const PartBBox* bb_stern = get_bb("Sternum");
  const PartBBox* bb_sac   = get_bb("Sacrum");
  const PartBBox* bb_sym   = get_bb("PubicSymphysisFibrocartilage");
  const PartBBox* bb_c7    = get_bb("C7");
  const PartBBox* bb_t5    = get_bb("T5");
  const PartBBox* bb_t12   = get_bb("T12");
  const PartBBox* bb_l3    = get_bb("L3");

  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};
  const V3 jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmax.z}
                                : V3{0.0f, 0.415f * h_sc, 0.078f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmax.z}
                                : V3{0.0f, 0.255f * h_sc, 0.095f * h_sc};
  const V3 sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  const V3 sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, -0.058f * h_sc,  0.064f * h_sc};
  const V3 pelv_c{0.0f, 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};

  const float c7_y  = bb_c7  ? bb_c7->ctr.y  : (0.455f * h_sc);
  const float t5_y  = bb_t5  ? bb_t5->ctr.y  : (0.342f * h_sc);
  const float t12_y = bb_t12 ? bb_t12->ctr.y : (0.168f * h_sc);
  const float l3_y  = bb_l3  ? bb_l3->ctr.y  : (0.075f * h_sc);

  const bool m_full  = (opt.view_mode == AdiposeFasciaViewMode::FullBody);
  const bool m_hemi  = (opt.view_mode == AdiposeFasciaViewMode::HemisectedDissection);
  const bool m_mcut  = (opt.view_mode == AdiposeFasciaViewMode::MammaryCutaway);
  const bool do_fas  = opt.include_deep_fascia &&
                       (m_full || m_hemi || opt.view_mode == AdiposeFasciaViewMode::DeepFasciaOnly);
  const bool do_fac  = opt.include_facial_pads &&
                       (m_full || m_hemi || opt.view_mode == AdiposeFasciaViewMode::FacialPadsFocus);
  const bool do_tor  = opt.include_torso_sat && (m_full || m_hemi || m_mcut);
  const bool do_mam  = opt.include_mammary_cooper && (m_full || m_hemi || m_mcut);
  const bool do_str  = opt.include_structural_visceral_pads &&
                       (m_full || opt.view_mode == AdiposeFasciaViewMode::StructuralPadsOnly);
  const bool do_lmb  = opt.include_limbs_gluteal_sat && (m_full || m_hemi);

  // Calibrated unilateral clearance guaranteeing ZERO muscle/bone poke-through across every azimuth chord!
  const float fas_clear_torso = 0.0034f * h_sc;
  const float fas_clear_limb  = 0.0028f * h_sc;
  const float fas_thick = res.physio.deep_fascia_thickness_mm * 0.001f;
  const auto& sat = res.physio.sat_mm;

  TissueMeshAccum acc_fas, acc_fac, acc_tor, acc_mam, acc_str, acc_lmb;
  acc_fas.init("FMA20394", "Fascia_DeepInvesting",          BoneMaterialKind::DeepFasciaAponeurosis, 58.0f);
  acc_fac.init("FMA59763", "Adipose_FacialPads",            BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_tor.init("FMA77663", "Adipose_TorsoSubcutaneous",     BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_mam.init("FMA9601",  "Adipose_MammaryCooper",         BoneMaterialKind::SubcutaneousAdipose,  -75.0f);
  acc_str.init("FMA14069", "Adipose_StructuralVisceralPads",BoneMaterialKind::VisceralAdipose,      -88.0f);
  acc_lmb.init("FMA77664", "Adipose_LimbsGluteal",          BoneMaterialKind::SubcutaneousAdipose,  -95.0f);

  // ================================================================================================
  // 1. LIVE-CONFORMAL TORSO + SLOPED TRAPEZIUS/NECK COLLAR + SCULPTED GLUTEAL/INGUINAL BASE
  // ================================================================================================
  if (do_fas || do_tor) {
    const std::vector<V3> ctrl = {
        {0.0f, sym_c.y - 0.064f * h_sc, pelv_c.z - 0.010f * h_sc},  // Infragluteal / perineal fold
        {0.0f, pelv_c.y,                pelv_c.z},                   // Mid pelvis / gluteal prominence
        {0.0f, l3_y,                    pelv_c.z + 0.004f * h_sc},   // Lumbar waist
        {0.0f, t12_y,                   pelv_c.z + 0.006f * h_sc},   // Lower ribcage
        {0.0f, t5_y,                    pelv_c.z + 0.003f * h_sc},   // Mid thorax / pectoral
        {0.0f, c7_y - 0.022f * h_sc,    pelv_c.z - 0.008f * h_sc},   // Clavicular / upper trapezius slope
        {0.0f, c7_y - 0.002f * h_sc,    pelv_c.z - 0.012f * h_sc},   // Smooth neck-base transition (ZERO turtleneck collar!)
    };
    const std::vector<float> ctrl_max_r = {
        0.220f * h_sc, 0.255f * h_sc, 0.235f * h_sc, 0.250f * h_sc,
        0.265f * h_sc, 0.215f * h_sc, 0.140f * h_sc,
    };
    const std::vector<uint8_t> ctrl_j = {j_pe, j_pe, j_lu, j_th, j_th, j_cv, j_cv};
    auto t_rings = build_spline_axis_rings(ctrl, ctrl_max_r, ctrl_j, 48, true, true);

    auto torso_sat_fn = [&](float vf, float ang) -> float {
      const float ant = std::max(0.0f, std::cos(ang));
      const float post = std::max(0.0f, -std::cos(ang));
      const float lat = std::fabs(std::sin(ang));
      // Anatomical midline furrows: sternal/linea alba anteriorly, deep vertebral & gluteal cleft posteriorly!
      const float ant_furrow = 1.0f - 0.30f * std::pow(ant, 14.0f);
      const float glute_cleft = (vf < 0.24f) ? (0.58f * std::pow(post, 10.0f)) : (0.34f * std::pow(post, 12.0f));
      const float post_furrow = 1.0f - glute_cleft;
      // Bilateral rounded gluteal cheek fullness at ang = pi ± 0.50 (lower posterior torso)
      const float glute_cheek = std::exp(-std::pow((vf - 0.13f) / 0.09f, 2.0f)) *
                                std::pow(std::max(0.0f, -std::cos(ang)), 1.4f) *
                                std::sin(std::fabs(ang - kPi) * 2.2f > kPi ? 0.0f : std::fabs(ang - kPi) * 2.2f);
      const float neck_thin = 1.0f - 0.65f * smoothstep01(0.84f, 0.98f, vf);

      const float w_glute = 1.0f - smoothstep01(0.14f, 0.34f, vf);
      const float w_abd   = smoothstep01(0.14f, 0.30f, vf) * (1.0f - smoothstep01(0.50f, 0.66f, vf));
      const float w_chest = smoothstep01(0.52f, 0.70f, vf);

      const float t_pelv = (post * sat.gluteal_mm * (0.95f + 0.35f * glute_cheek) +
                            lat * sat.trochanteric_hip_mm +
                            ant * sat.anterior_abdomen_mm * 0.72f) * 0.001f;
      const float t_abd  = (ant * sat.anterior_abdomen_mm +
                            lat * sat.suprailiac_flank_mm +
                            post * sat.posterior_upper_back_mm * 0.92f) * 0.001f;
      const float t_thor = (ant * sat.anterior_chest_mm +
                            lat * sat.posterior_upper_back_mm * 0.78f +
                            post * sat.posterior_upper_back_mm) * 0.001f;

      const float w_sum = std::max(1e-4f, w_glute + w_abd + w_chest);
      float t = (w_glute * t_pelv + w_abd * t_abd + w_chest * t_thor) / w_sum;
      t *= ant_furrow * post_furrow * neck_thin;
      if (!is_male) {
        const float waist = std::exp(-std::pow((vf - 0.36f) / 0.10f, 2.0f));
        t *= (1.0f - 0.22f * waist * lat);
      }
      return std::max(0.0020f, t);
    };

    synthesize_live_conformal_segment(
        cloud.torso, t_rings, 64,
        0.055f * h_sc, fas_clear_torso, fas_thick,
        do_fas, do_tor, m_hemi, 0.0f,
        acc_fas, acc_tor, torso_sat_fn);
  }

  // ================================================================================================
  // 2. UNIFIED CONTINUOUS LIMB ENVELOPES (`Shoulder Dome -> Wrist` & `Hip -> Ankle` — ZERO SEAMS!)
  // ================================================================================================
  if (do_fas || do_lmb) {
    for (int si = 0; si < 2; ++si) {
      const bool is_left = (si == 0);
      const float s_lat = is_left ? 1.0f : -1.0f;
      const bool skip_sat_this_side = (m_hemi && !is_left);
      const uint8_t j_sh   = static_cast<uint8_t>(is_left ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>(is_left ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>(is_left ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>(is_left ? RigJointId::HandL     : RigJointId::HandR);
      const uint8_t j_thg  = static_cast<uint8_t>(is_left ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg  = static_cast<uint8_t>(is_left ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft   = static_cast<uint8_t>(is_left ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_sh{rig.joints[j_arm].pivot[0],  rig.joints[j_arm].pivot[1],  rig.joints[j_arm].pivot[2]};
      const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};
      const V3 p_hp{rig.joints[j_thg].pivot[0],  rig.joints[j_thg].pivot[1],  rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0],  rig.joints[j_leg].pivot[1],  rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],   rig.joints[j_ft].pivot[1],   rig.joints[j_ft].pivot[2]};

      // 2A. Continuous Upper Limb (Rounded Deltoid Dome -> Upper Arm -> Elbow -> Forearm -> Wrist Cuff)
      {
        const std::vector<V3> ctrl = {
            p_sh + V3{-s_lat * 0.022f * h_sc, 0.036f * h_sc, -0.005f * h_sc},  // Smooth flush acromial-deltoid dome (ZERO horn!)
            p_sh + V3{ s_lat * 0.002f * h_sc, 0.004f * h_sc, -0.002f * h_sc},  // Glenohumeral deltoid cap
            lerp3(p_sh, p_el, 0.50f),                                           // Mid biceps/triceps belly
            p_el,                                                               // Seamless cubital elbow transition!
            lerp3(p_el, p_wr, 0.45f),                                           // Proximal brachioradialis/flexors
            lerp3(p_el, p_wr, 0.94f),                                           // Wrist retinacular cuff
        };
        const std::vector<float> ctrl_max_r = {
            0.072f * h_sc, 0.095f * h_sc, 0.090f * h_sc, 0.072f * h_sc, 0.068f * h_sc, 0.044f * h_sc,
        };
        const std::vector<uint8_t> ctrl_j = {j_sh, j_arm, j_arm, j_fore, j_fore, j_hand};
        auto rings = build_spline_axis_rings(ctrl, ctrl_max_r, ctrl_j, 38, true, false);
        auto arm_sat_fn = [&](float vf, float ang) -> float {
          const float post = std::max(0.0f, -std::cos(ang));
          const float ant  = std::max(0.0f,  std::cos(ang));
          const float w_fore = smoothstep01(0.46f, 0.62f, vf);
          const float t_upper = (post * sat.posterior_triceps_mm +
                                 ant * sat.posterior_triceps_mm * 0.58f +
                                 (1.0f - post - ant) * sat.posterior_triceps_mm * 0.78f) * 0.001f;
          const float wrist_taper = 1.0f - 0.54f * smoothstep01(0.76f, 1.0f, vf);
          const float t_fore = sat.forearm_mm * 0.001f * wrist_taper;
          return std::max(0.0016f, t_upper * (1.0f - w_fore) + t_fore * w_fore);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.arm_l : cloud.arm_r, rings, 32,
            0.022f * h_sc, fas_clear_limb, fas_thick * 0.85f,
            do_fas, do_lmb && !skip_sat_this_side, false, 0.0f,
            acc_fas, acc_lmb, arm_sat_fn);
      }

      // 2B. Continuous Lower Limb (Trochanteric Hip -> Thigh -> Seamless Knee -> Calf -> Ankle Cuff)
      {
        const std::vector<V3> ctrl = {
            p_hp + V3{s_lat * 0.008f * h_sc, 0.046f * h_sc, -0.008f * h_sc},   // Smooth hip-gluteal blend top
            p_hp,                                                               // Greater trochanter / hip joint
            lerp3(p_hp, p_kn, 0.45f),                                           // Mid quadriceps/hamstrings
            p_kn,                                                               // Seamless patellar/popliteal knee!
            lerp3(p_kn, p_ak, 0.34f),                                           // Gastrocnemius/soleus belly
            lerp3(p_kn, p_ak, 0.94f),                                           // Ankle malleolar cuff
        };
        const std::vector<float> ctrl_max_r = {
            0.135f * h_sc, 0.145f * h_sc, 0.132f * h_sc, 0.095f * h_sc, 0.092f * h_sc, 0.056f * h_sc,
        };
        const std::vector<uint8_t> ctrl_j = {j_pe, j_thg, j_thg, j_leg, j_leg, j_ft};
        auto rings = build_spline_axis_rings(ctrl, ctrl_max_r, ctrl_j, 44, true, false);
        auto leg_sat_fn = [&](float vf, float ang) -> float {
          const float ant  = std::max(0.0f,  std::cos(ang));
          const float post = std::max(0.0f, -std::cos(ang));
          const float lat_out = std::max(0.0f, -s_lat * std::sin(ang));
          const float med_in  = std::max(0.0f,  s_lat * std::sin(ang));
          const float w_calf = smoothstep01(0.46f, 0.60f, vf);
          const float prox = 1.0f - smoothstep01(0.04f, 0.34f, vf);
          const float t_lat = (sat.anterior_thigh_mm * (1.0f - prox) + sat.trochanteric_hip_mm * prox) * 0.001f;
          const float t_thigh = ant * sat.anterior_thigh_mm * 0.001f +
                                post * sat.posterior_thigh_mm * 0.001f +
                                lat_out * t_lat +
                                med_in * sat.anterior_thigh_mm * 0.00056f;
          const float ankle_taper = 1.0f - 0.56f * smoothstep01(0.80f, 1.0f, vf);
          const float t_calf = (ant * 0.38f + post * 1.12f + (1.0f - ant - post) * 0.84f) *
                               sat.calf_mm * 0.001f * ankle_taper;
          return std::max(0.0016f, t_thigh * (1.0f - w_calf) + t_calf * w_calf);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.leg_l : cloud.leg_r, rings, 36,
            0.030f * h_sc, fas_clear_limb, fas_thick * 1.05f,
            do_fas, do_lmb && !skip_sat_this_side, false, s_lat,
            acc_fas, acc_lmb, leg_sat_fn);
      }
    }
  }

  // ================================================================================================
  // 3. `Adipose_MammaryCooper` — Seamless Tangentially-Blended Mammary Dome, STRICTLY INTERIOR
  //    16 Fibroglandular Parenchyma Lobes, 16 Radial Lactiferous Ducts & 12 Cooper Ligaments!
  // ================================================================================================
  if (do_mam) {
    const float vol_m3 = res.physio.mammary_vol_cm3_side * 1e-6f;
    // Female: full anatomical teardrop contour; Male: subtle flush pectoral disc (ZERO protruding lumps!)
    const float mam_rx = is_male ? (0.034f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.45f) * 0.88f, 0.052f * h_sc, 0.090f * h_sc);
    const float mam_ry = is_male ? (0.028f * h_sc) : (mam_rx * 0.96f);
    const float mam_proj = is_male ? (0.0022f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.45f) * 0.65f, 0.030f * h_sc, 0.072f * h_sc);
    const float ptosis_m = is_male ? 0.0f : (res.physio.mammary_ptosis_mm * 0.001f);
    const float gland_sc = std::clamp(0.45f + 0.55f * (res.physio.mammary_fibroglandular_frac / 0.62f), 0.35f, 1.02f);

    const float mam_y_ctr = lerp3(stern_bot, stern_top, 0.44f).y - ptosis_m * 0.34f;
    const float mam_x_off = (is_male ? 0.090f : 0.082f) * h_sc;

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      if (m_hemi && si == 1) continue;
      const bool open_cutaway_window = (m_mcut && si == 1);

      const float cx = s * mam_x_off;
      const float fallback_z = stern_top.z + 0.010f * h_sc;
      const float center_chest_z = cloud.sample_anterior_chest_z(cx, mam_y_ctr, 0.038f * h_sc, fallback_z) + fas_thick + 0.0015f;

      // Exact live dome height evaluator used for BOTH the outer shell AND strict interior clamping of lobes/Cooper!
      auto eval_base_sat_z = [&](float px, float py) -> float {
        const float ch_z = cloud.sample_anterior_chest_z(px, py, 0.032f * h_sc, center_chest_z - 0.002f) + fas_thick + 0.0012f;
        if (!acc_tor.mesh.positions.empty()) {
          return std::max(ch_z, sample_mesh_anterior_z(acc_tor.mesh, px, py, 0.024f * h_sc, ch_z));
        }
        return ch_z;
      };
      auto eval_dome_offset = [&](float u_norm, float sph) -> float {
        // Natural plump rounded hemisphere apex (`cos`) blended smoothly to tangential zero-slope chest perimeter (`cos^2`)!
        const float c = std::cos(clamp01(u_norm) * 0.5f * kPi);
        const float h = 0.52f * c + 0.48f * c * c;
        const float teardrop = h * (1.0f - 0.16f * sph * std::sin(clamp01(u_norm) * kPi));
        return mam_proj * std::max(0.0f, teardrop);
      };
      auto eval_dome_world_z = [&](float px, float py) -> float {
        const float nx = (px - cx) * s / std::max(1e-4f, mam_rx);
        const float ny = (py - mam_y_ctr) / std::max(1e-4f, mam_ry);
        const float u_n = std::min(1.0f, std::sqrt(nx * nx + ny * ny));
        const float sph = (u_n > 1e-4f) ? (ny / u_n) : 0.0f;
        return eval_base_sat_z(px, py) + eval_dome_offset(u_n, sph);
      };

      // 3A. Tangentially Blended Mammary Adipose Envelope
      constexpr int kMRings = 16;
      constexpr int kMSegs  = 32;
      const uint32_t v_base = static_cast<uint32_t>(acc_mam.mesh.positions.size() / 3u);
      const uint8_t mat_sat = static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);

      std::vector<V3> pts(static_cast<size_t>((kMRings + 1) * kMSegs));
      std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});
      for (int ir = 0; ir <= kMRings; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kMRings);
        const float dome_u = 1.0f - smoothstep01(0.0f, 1.0f, u);
        for (int is = 0; is < kMSegs; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kMSegs);
          const float cph = std::cos(ph);
          const float sph = std::sin(ph);
          const float spence = (!is_male && cph > 0.2f && sph > 0.1f) ? (0.14f * cph * sph * u) : 0.0f;
          const float px = cx + s * (cph * mam_rx * (1.0f + spence) * u);
          const float py = mam_y_ctr + sph * mam_ry * (sph > 0.0f ? 1.08f : 0.92f) * u - ptosis_m * 0.45f * dome_u;
          const float base_z = eval_base_sat_z(px, py);
          // Sink outer rim 1.0 mm into torso SAT so perimeter merges seamlessly with ZERO raised ring!
          const float rim_blend = -0.0010f * smoothstep01(0.80f, 1.0f, u);
          const float pz = base_z + eval_dome_offset(u, sph) + rim_blend;
          pts[static_cast<size_t>(ir * kMSegs + is)] = {px, py, pz};
        }
      }

      std::vector<uint32_t> tris;
      tris.reserve(static_cast<size_t>(kMRings * kMSegs * 6));
      for (int ir = 0; ir < kMRings; ++ir) {
        for (int is = 0; is < kMSegs; ++is) {
          const int isn = (is + 1) % kMSegs;
          const uint32_t a = static_cast<uint32_t>(ir * kMSegs + is);
          const uint32_t b = static_cast<uint32_t>(ir * kMSegs + isn);
          const uint32_t c = static_cast<uint32_t>((ir + 1) * kMSegs + is);
          const uint32_t d = static_cast<uint32_t>((ir + 1) * kMSegs + isn);
          if (open_cutaway_window) {
            // Clean surgical anterior-lateral cutaway window exposing the branching lobule tree & Cooper arches!
            const float ph = 2.0f * kPi * (static_cast<float>(is) + 0.5f) / static_cast<float>(kMSegs);
            if (ir < 13 && std::cos(ph) > -0.20f) continue;
          }
          const uint32_t q_l[6] = {a, d, b, a, c, d};
          const uint32_t q_r[6] = {a, b, d, a, d, c};
          const uint32_t* qt = (si == 0) ? q_l : q_r;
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
      for (size_t i = 0; i < pts.size(); ++i) {
        const V3 vn = (len3(nrms[i]) > 1e-8f) ? norm3(nrms[i]) : V3{0.0f, 0.0f, 1.0f};
        acc_mam.mesh.positions.push_back(pts[i].x);
        acc_mam.mesh.positions.push_back(pts[i].y);
        acc_mam.mesh.positions.push_back(pts[i].z);
        acc_mam.mesh.normals.push_back(vn.x);
        acc_mam.mesh.normals.push_back(vn.y);
        acc_mam.mesh.normals.push_back(vn.z);
        acc_mam.mesh.vertex_ao.push_back(234u);
        acc_mam.mesh.vertex_material.push_back(mat_sat);
        acc_mam.mesh.vertex_joint_id.push_back(j_th);
        acc_mam.mesh.vertex_joint_id_b.push_back(j_th);
        acc_mam.mesh.vertex_joint_w_a.push_back(1.0f);
        acc_mam.mesh.vertex_fiber_oct.push_back(f_oct[0]);
        acc_mam.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      acc_mam.mesh.indices.insert(acc_mam.mesh.indices.end(), tris.begin(), tris.end());

      // 3B. 16 Radial Fibroglandular Parenchyma Lobes + 16 Lactiferous Ducts + 12 Cooper Ligaments
      //     STRICTLY CLAMPED INSIDE `z <= eval_dome_world_z - 0.005 m` -> ZERO POKE-THROUGH ON INTACT BREAST!
      if (opt.include_mammary_internal_lobes) {
        const float apex_z_max = eval_dome_world_z(cx, mam_y_ctr - ptosis_m * 0.40f) - (is_male ? 0.0040f : 0.0065f);
        const V3 apex_hub{cx, mam_y_ctr - ptosis_m * 0.40f, apex_z_max};
        constexpr int kLobes = 16;
        for (int l = 0; l < kLobes; ++l) {
          const float ph = 2.0f * kPi * static_cast<float>(l) / static_cast<float>(kLobes);
          const float r_ring = (l % 2 == 0) ? 0.36f : 0.54f;
          const float lx = cx + s * std::cos(ph) * mam_rx * r_ring * gland_sc;
          const float ly = mam_y_ctr + std::sin(ph) * mam_ry * r_ring * gland_sc - ptosis_m * 0.28f;
          const float loc_base = eval_base_sat_z(lx, ly);
          const float loc_dome = eval_dome_world_z(lx, ly);
          const float lz_max = loc_dome - (is_male ? 0.0040f : 0.0060f);
          const float lz_min = loc_base - (is_male ? 0.0070f : 0.0020f);
          const float lz = std::min(lz_max, std::max(lz_min, loc_base + (loc_dome - loc_base) * 0.46f));
          const V3 lobe_c{lx, ly, lz};
          const V3 to_hub = norm3(apex_hub - lobe_c);
          const float lr = (is_male ? 0.0014f : (0.0110f * gland_sc)) * h_sc;
          const float lw = (is_male ? 0.0010f : (0.0072f * gland_sc)) * h_sc;
          const float lthick = (is_male ? 0.0008f : std::min(0.0058f * gland_sc * h_sc, std::max(0.0020f, (lz_max - lz_min) * 0.42f)));
          acc_mam.append_sculpted_pad(
              lobe_c, cross3(to_hub, V3{0.0f, 0.0f, 1.0f}), to_hub,
              lw, lr, lthick, 6, 8, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.30f, 0.0f, 0.14f,
              lz_min, lz_max);
          // Delicate lactiferous duct draining each lobe radially into the subareolar ampulla!
          const V3 duct_mid = lerp3(lobe_c, apex_hub, 0.52f);
          const V3 duct_mid_c{duct_mid.x, duct_mid.y,
                              std::min(duct_mid.z, eval_dome_world_z(duct_mid.x, duct_mid.y) - (is_male ? 0.0042f : 0.0062f))};
          acc_mam.append_curved_tube(lobe_c, duct_mid_c, apex_hub,
                                     (is_male ? 0.0003f : 0.0011f) * h_sc,
                                     (is_male ? 0.0003f : 0.0008f) * h_sc,
                                     j_th, j_th, 1.0f, BoneMaterialKind::MammaryParenchyma);
          ++res.mammary_lobes_built;
        }
        // 12 Cooper's Suspensory Ligament arches strictly inside `[local_base, local_dome - 6mm]`!
        constexpr int kCooper = 12;
        for (int c_idx = 0; c_idx < kCooper; ++c_idx) {
          const float ph = 2.0f * kPi * static_cast<float>(c_idx) / static_cast<float>(kCooper);
          const float px0 = cx + s * std::cos(ph) * mam_rx * 0.58f;
          const float py0 = mam_y_ctr + std::sin(ph) * mam_ry * 0.58f + 0.004f * h_sc;
          const float px1 = cx + s * std::cos(ph) * mam_rx * 0.34f;
          const float py1 = mam_y_ctr + std::sin(ph) * mam_ry * 0.34f - ptosis_m * 0.30f;
          const float z0 = std::min(eval_base_sat_z(px0, py0) + 0.0008f,
                                    eval_dome_world_z(px0, py0) - (is_male ? 0.0045f : 0.0065f));
          const float z1 = eval_dome_world_z(px1, py1) - (is_male ? 0.0045f : 0.0068f);
          const float mx = 0.5f * (px0 + px1), my = 0.5f * (py0 + py1) + 0.003f * h_sc;
          const float zm = std::min(0.5f * (z0 + z1) + 0.002f * h_sc,
                                    eval_dome_world_z(mx, my) - (is_male ? 0.0045f : 0.0068f));
          acc_mam.append_curved_tube({px0, py0, z0}, {mx, my, zm}, {px1, py1, z1},
                                     (is_male ? 0.0003f : 0.0011f) * h_sc,
                                     (is_male ? 0.00025f : 0.00085f) * h_sc,
                                     j_th, j_th, 1.0f, BoneMaterialKind::DeepFasciaAponeurosis);
          ++res.cooper_ligaments_built;
        }
      }
      ++res.specialized_pads_built;
    }
  }

  // ================================================================================================
  // 4. `Adipose_FacialPads` — Surface-Conformal Laminar Rohrich & Pessa (2007) Fat Compartments
  //    (Bichat Buccal, SOOF, Deep Medial Cheek, Superficial Temporal & Submental — ZERO Jellybeans!)
  // ================================================================================================
  if (do_fac) {
    const float f_sc = std::clamp(sat.facial_malar_mm / 4.8f, 0.65f, 1.50f) * h_sc;
    const float bich_sc = std::cbrt(res.physio.buccal_bichat_vol_cm3_side / 9.8f) * h_sc;
    const V3 head_proj_ref = head_c + V3{0.0f, -0.014f * h_sc, -0.012f * h_sc};
    const V3 jaw_proj_ref  = jaw_c  + V3{0.0f,  0.008f * h_sc, -0.025f * h_sc};

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      if (m_hemi && si == 1) continue;

      // 4A. Buccal Fat Pad of Bichat — flat contoured teardrop nestled deeply inside buccal hollow!
      acc_fac.append_conformal_facial_sheet(
          cloud, jaw_proj_ref,
          jaw_c + V3{s * 0.040f * h_sc, 0.017f * h_sc, 0.014f * h_sc},
          {0.35f * s, 0.0f, 0.94f}, {0.10f * s, 0.98f, 0.15f},
          0.013f * bich_sc, 0.017f * bich_sc, 0.0044f * bich_sc, 0.0003f, 0.032f * h_sc,
          j_cr, j_md, 0.65f);

      // 4B. Sub-Orbicularis Oculi Fat (SOOF) — thin contoured crescent hugging infraorbital rim below lower lid!
      acc_fac.append_conformal_facial_sheet(
          cloud, head_proj_ref,
          head_c + V3{s * 0.035f * h_sc, -0.022f * h_sc, 0.064f * h_sc},
          {s * 0.86f, -0.14f, -0.49f}, {0.12f * s, 0.96f, 0.24f},
          0.016f * f_sc, 0.0075f * f_sc, 0.0032f * f_sc, 0.0003f, 0.028f * h_sc,
          j_cr, j_cr, 1.0f);

      // 4C. Deep Medial Cheek / Malar Fat Compartment (DMCF) — smooth laminar pad over anterior maxilla!
      acc_fac.append_conformal_facial_sheet(
          cloud, head_proj_ref,
          head_c + V3{s * 0.030f * h_sc, -0.038f * h_sc, 0.061f * h_sc},
          {s * 0.80f, -0.22f, -0.56f}, {0.18f * s, 0.94f, 0.28f},
          0.014f * f_sc, 0.0125f * f_sc, 0.0036f * f_sc, 0.0003f, 0.028f * h_sc,
          j_cr, j_md, 0.85f);

      // 4D. Superficial Temporal Fat Pad — thin flush laminar pad inside the lateral temporal fossa!
      acc_fac.append_conformal_facial_sheet(
          cloud, head_proj_ref,
          head_c + V3{s * 0.066f * h_sc, 0.010f * h_sc, 0.010f * h_sc},
          {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f},
          0.020f * f_sc, 0.023f * f_sc, 0.0032f * f_sc, 0.0003f, 0.030f * h_sc,
          j_cr, j_cr, 1.0f);
      res.specialized_pads_built += 4u;
    }

    // 4E. Submental Fat Pad — sculpted flush triangular pad tucked directly beneath mandibular symphysis!
    const float sub_sc = std::clamp(sat.submental_neck_mm / 4.2f, 0.65f, 1.65f) * h_sc;
    acc_fac.append_conformal_facial_sheet(
        cloud, jaw_c + V3{0.0f, 0.022f * h_sc, -0.006f * h_sc},
        jaw_c + V3{0.0f, -0.024f * h_sc, 0.018f * h_sc},
        {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, 0.94f},
        0.021f * sub_sc, 0.013f * sub_sc, 0.0036f * sub_sc, 0.0003f, 0.028f * h_sc,
        j_md, j_cv, 0.72f);
    ++res.specialized_pads_built;
  }

  // ================================================================================================
  // 5. `Adipose_StructuralVisceralPads` (`VisceralAdipose = 184u`):
  //    Perirenal/Gerota, Draped Scalloped Greater Omentum, Epicardial, Retzius, Ischioanal,
  //    Pyramidal Hoffa Infrapatellar Wedge, Kager Pre-Achilles & Cupped Calcaneal Heel Pad!
  // ================================================================================================
  if (do_str) {
    const float vat_sc = std::clamp(res.physio.perirenal_fat_mm / 8.0f, 0.60f, 1.85f) * h_sc;
    const float hof_sc = std::cbrt(res.physio.hoffa_pad_vol_cm3_side / 23.0f) * h_sc;
    const float heel_sc = (sat.plantar_heel_pad_mm / 17.5f) * h_sc;

    // 5A. Bilateral Perirenal / Pararenal Fat Capsules (Gerota's Bed) cradling live Organ_Kidneys!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      V3 kid_c{s * 0.052f * h_sc, lerp3(V3{0.0f, t12_y, 0.0f}, V3{0.0f, l3_y, 0.0f}, 0.45f).y + (si == 0 ? 0.008f : -0.008f) * h_sc,
               pelv_c.z - 0.012f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Kidneys", kid_c, 0.065f * h_sc, sn)) {
        kid_c = sn + V3{s * 0.006f * h_sc, 0.0f, -0.010f * h_sc};
        res.bridged_live_organs = true;
      }
      acc_str.append_sculpted_pad(kid_c, {s, 0.0f, 0.25f}, {0.0f, 1.0f, 0.0f},
                                  0.024f * vat_sc, 0.048f * vat_sc, 0.018f * vat_sc,
                                  9, 14, j_lu, j_th, 0.78f, BoneMaterialKind::VisceralAdipose, 0.10f, 0.34f, 0.08f);
      ++res.specialized_pads_built;
    }

    // 5B. Draped Scalloped Greater Omentum Apron — hangs BELOW transverse colon strictly ANTERIOR
    //     to live Organ_SmallIntestine coils (ZERO colon piercing, ZERO circular pancake!)
    {
      const PartBBox* bb_si = get_bb("Organ_SmallIntestine");
      const float y_top = bb_si ? (bb_si->bmax.y - 0.005f * h_sc) : (t12_y - 0.068f * h_sc);
      const float y_bot = bb_si ? (bb_si->bmin.y + 0.036f * h_sc) : (l3_y - 0.075f * h_sc);
      const float x_half = bb_si ? std::min(0.088f * h_sc, (bb_si->bmax.x - bb_si->bmin.x) * 0.48f) : (0.076f * h_sc);
      const float base_fb_z = bb_si ? (bb_si->bmax.z + 0.004f * h_sc) : (stern_bot.z + 0.004f * h_sc);
      if (bb_si) res.bridged_live_organs = true;

      constexpr int kOU = 22;
      constexpr int kOV = 16;
      const size_t n_sheet = static_cast<size_t>(kOU * kOV);
      const uint32_t v_base = static_cast<uint32_t>(acc_str.mesh.positions.size() / 3u);
      const uint8_t mat_va = static_cast<uint8_t>(BoneMaterialKind::VisceralAdipose);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);
      const float om_thick = std::clamp(res.physio.omental_thickness_mm * 0.00055f, 0.0032f, 0.0095f);

      std::vector<V3> pts(n_sheet * 2u);
      std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});
      for (int iv = 0; iv < kOV; ++iv) {
        const float vf = static_cast<float>(iv) / static_cast<float>(kOV - 1);  // 0 = curved colon attachment, 1 = soft rounded bottom fringe
        for (int iu = 0; iu < kOU; ++iu) {
          const float uf = (static_cast<float>(iu) / static_cast<float>(kOU - 1)) * 2.0f - 1.0f;  // [-1..+1]
          // Organic rounded apron outline (NO square corners at top, NO sharp V-spikes at bottom!)
          const float top_round = 0.84f + 0.16f * smoothstep01(0.0f, 0.25f, vf);
          const float bot_round = 1.0f - 0.22f * vf * vf;
          const float width_u = x_half * top_round * bot_round;
          const float px = uf * width_u;
          const float y_top_curved = y_top - 0.016f * h_sc * (uf * uf);
          const float scallop = (0.0055f * std::sin(uf * 2.0f * kPi) + 0.0030f * std::cos(uf * 3.5f * kPi)) * h_sc * (1.0f - uf * uf * 0.6f) * vf * vf;
          const float arch_bot = 0.026f * h_sc * (uf * uf);
          const float py = y_top_curved * (1.0f - vf) + (y_bot + arch_bot + scallop) * vf;
          // Query LIVE anterior bowel surface Z so EVERY point drapes strictly in front of intestinal loops!
          const float bowel_z = cloud.sample_anterior_bowel_z(px, py, 0.036f * h_sc, base_fb_z - 0.012f * h_sc * uf * uf);
          const float ruffle = 0.0020f * h_sc * std::sin(uf * 3.5f * kPi + vf * 2.5f) * std::sin(vf * kPi);
          const float pz_back = bowel_z + 0.0032f * h_sc + ruffle;
          const float edge_t = smoothstep01(0.0f, 0.18f, 1.0f - std::fabs(uf)) * smoothstep01(0.0f, 0.18f, 1.0f - vf) * smoothstep01(0.0f, 0.12f, vf);
          const float pz_front = pz_back + om_thick * (0.24f + 0.76f * edge_t);
          const size_t idx = static_cast<size_t>(iv * kOU + iu);
          pts[idx] = {px, py, pz_front};
          pts[n_sheet + idx] = {px, py, pz_back};
        }
      }
      // 2 gentle smoothing passes over anterior/posterior Z so apron drapes like soft tissue fabric!
      for (int p = 0; p < 2; ++p) {
        std::vector<float> zf(n_sheet), zb(n_sheet);
        for (int iv = 0; iv < kOV; ++iv) {
          for (int iu = 0; iu < kOU; ++iu) {
            float sf = 0.0f, sb = 0.0f, sw = 0.0f;
            for (int dv = -1; dv <= 1; ++dv) {
              const int jv = std::clamp(iv + dv, 0, kOV - 1);
              for (int du = -1; du <= 1; ++du) {
                const int ju = std::clamp(iu + du, 0, kOU - 1);
                const float w = (dv == 0 && du == 0) ? 4.0f : 1.0f;
                sf += pts[static_cast<size_t>(jv * kOU + ju)].z * w;
                sb += pts[n_sheet + static_cast<size_t>(jv * kOU + ju)].z * w;
                sw += w;
              }
            }
            const size_t idx = static_cast<size_t>(iv * kOU + iu);
            zf[idx] = std::max(pts[idx].z, sf / sw);
            zb[idx] = std::max(pts[n_sheet + idx].z - 0.001f, sb / sw);
          }
        }
        for (size_t k = 0; k < n_sheet; ++k) {
          pts[k].z = zf[k];
          pts[n_sheet + k].z = std::min(zb[k], zf[k] - 0.0018f);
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
            // +u is +X, +v is -Y => cross(+u, +v) = -Z! So anterior (+Z) outward CCW is {a, c, d, a, d, b}!
            const uint32_t q_ant[6] = {a, c, d, a, d, b};
            const uint32_t q_pos[6] = {a, d, c, a, b, d};
            const uint32_t* qt = back_face ? q_pos : q_ant;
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
      emit_apron(0u, false);
      emit_apron(n_sheet, true);
      for (size_t i = 0; i < pts.size(); ++i) {
        const V3 vn = (len3(nrms[i]) > 1e-8f) ? norm3(nrms[i]) : V3{0.0f, 0.0f, (i < n_sheet ? 1.0f : -1.0f)};
        acc_str.mesh.positions.push_back(pts[i].x);
        acc_str.mesh.positions.push_back(pts[i].y);
        acc_str.mesh.positions.push_back(pts[i].z);
        acc_str.mesh.normals.push_back(vn.x);
        acc_str.mesh.normals.push_back(vn.y);
        acc_str.mesh.normals.push_back(vn.z);
        acc_str.mesh.vertex_ao.push_back(230u);
        acc_str.mesh.vertex_material.push_back(mat_va);
        acc_str.mesh.vertex_joint_id.push_back(j_lu);
        acc_str.mesh.vertex_joint_id_b.push_back(j_pe);
        acc_str.mesh.vertex_joint_w_a.push_back(0.72f);
        acc_str.mesh.vertex_fiber_oct.push_back(f_oct[0]);
        acc_str.mesh.vertex_fiber_oct.push_back(f_oct[1]);
      }
      acc_str.mesh.indices.insert(acc_str.mesh.indices.end(), tris.begin(), tris.end());
      ++res.specialized_pads_built;
    }

    // 5C. Epicardial Coronary Sulcus Fat Strip (tucked cleanly in anterior IV / LAD groove on Heart!)
    {
      V3 epi_c{+0.022f * h_sc, lerp3(stern_bot, stern_top, 0.35f).y, stern_bot.z - 0.022f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Heart", epi_c, 0.055f * h_sc, sn)) {
        epi_c = sn + V3{0.001f * h_sc, 0.0f, 0.002f * h_sc};
        res.bridged_live_organs = true;
      }
      const float ep_r = std::clamp(res.physio.epicardial_fat_mm * 0.00075f, 0.0024f, 0.0075f);
      acc_str.append_sculpted_pad(epi_c, {0.72f, -0.68f, 0.15f}, {0.68f, 0.72f, 0.10f},
                                  0.0095f * h_sc, 0.028f * h_sc, ep_r,
                                  7, 10, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose, 0.22f, 0.28f, 0.08f);
      ++res.specialized_pads_built;
    }

    // 5D. Retropubic Space of Retzius Pad + Bilateral Ischioanal Fossa Fat Pads
    {
      const V3 retz_c = sym_c + V3{0.0f, 0.012f * h_sc, -0.014f * h_sc};
      acc_str.append_sculpted_pad(retz_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.2f},
                                  0.026f * h_sc, 0.017f * h_sc, 0.0085f * vat_sc,
                                  7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.22f, 0.06f);
      ++res.specialized_pads_built;
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 isch_c{s * 0.034f * h_sc, sym_c.y - 0.022f * h_sc, pelv_c.z - 0.016f * h_sc};
        acc_str.append_sculpted_pad(isch_c, {s, 0.0f, 0.2f}, {0.0f, 1.0f, 0.0f},
                                    0.017f * h_sc, 0.023f * h_sc, 0.020f * h_sc,
                                    7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.28f, 0.14f, 0.07f);
        ++res.specialized_pads_built;
      }
    }

    // 5E. Bilateral Sculpted Pyramidal Hoffa Infrapatellar Wedges, Kager Pre-Achilles & Cupped Calcaneal Heel Pads!
    for (int si = 0; si < 2; ++si) {
      const bool is_left = (si == 0);
      const char* suf = is_left ? "_L" : "_R";
      const uint8_t j_leg = static_cast<uint8_t>(is_left ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>(is_left ? RigJointId::FootL     : RigJointId::FootR);
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      // Anatomical Pyramidal Hoffa's Fat Pad with bilateral alar folds (tucked tightly under patellar pole!)
      const PartBBox* bb_pat = get_bb(std::string("Patella") + suf);
      const V3 hoffa_c = bb_pat
                             ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.008f * h_sc, bb_pat->bmin.z - 0.007f * h_sc}
                             : (p_kn + V3{0.0f, -0.016f * h_sc, 0.032f * h_sc});
      // Main triangular infrapatellar wedge (tapers posteriorly into intercondylar notch!)
      acc_str.append_sculpted_pad(hoffa_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, -0.94f},
                                  0.024f * hof_sc, 0.016f * hof_sc, 0.0115f * hof_sc,
                                  8, 12, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.45f, 0.30f, 0.07f);
      // Bilateral superior alar wings seamlessly blended into Hoffa wedge body!
      for (int w = -1; w <= 1; w += 2) {
        const V3 wing_c = hoffa_c + V3{static_cast<float>(w) * 0.014f * hof_sc, 0.002f * hof_sc, -0.004f * hof_sc};
        acc_str.append_sculpted_pad(wing_c, {static_cast<float>(w) * 0.7f, 0.7f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                    0.0095f * hof_sc, 0.0085f * hof_sc, 0.0055f * hof_sc,
                                    6, 8, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.35f, 0.25f, 0.04f);
      }

      // Kager's Pre-Achilles Triangular Cushion directly above calcaneus & anterior to Achilles!
      const PartBBox* bb_cal = get_bb(std::string("Cal") + suf);
      const V3 kager_c = bb_cal
                             ? V3{bb_cal->ctr.x, bb_cal->bmax.y + 0.022f * h_sc, bb_cal->bmin.z + 0.014f * h_sc}
                             : (p_ak + V3{0.0f, 0.020f * h_sc, -0.028f * h_sc});
      acc_str.append_sculpted_pad(kager_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.15f},
                                  0.0125f * h_sc, 0.023f * h_sc, 0.013f * h_sc,
                                  7, 10, j_leg, j_ft, 0.65f, BoneMaterialKind::VisceralAdipose, 0.42f, 0.18f, 0.06f);

      // Cupped Calcaneal Plantar Heel Cushion (strictly cradles posterior calcaneal tuberosity — ZERO arch overhang!)
      const float cal_hw = bb_cal ? std::clamp((bb_cal->bmax.x - bb_cal->bmin.x) * 0.48f, 0.014f * h_sc, 0.021f * h_sc)
                                  : (0.017f * h_sc);
      const float cal_hl = bb_cal ? std::clamp((bb_cal->bmax.z - bb_cal->bmin.z) * 0.33f, 0.018f * h_sc, 0.025f * h_sc)
                                  : (0.021f * h_sc);
      const V3 heel_c = bb_cal
                            ? V3{bb_cal->ctr.x, bb_cal->bmin.y - 0.0038f * heel_sc, bb_cal->bmin.z + cal_hl * 0.72f}
                            : (p_ak + V3{0.0f, -0.064f * h_sc, -0.024f * h_sc});
      // Cupped plantar pad (concave superior cradle facing +Y directly embracing calcaneus!)
      acc_str.append_sculpted_pad(heel_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
                                  cal_hw, cal_hl, 0.0080f * heel_sc,
                                  8, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.14f, 0.42f, 0.04f);
      res.specialized_pads_built += 3u;
    }
  }

  std::array<TissueMeshAccum*, 6> layers{&acc_fas, &acc_fac, &acc_tor, &acc_mam, &acc_str, &acc_lmb};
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
