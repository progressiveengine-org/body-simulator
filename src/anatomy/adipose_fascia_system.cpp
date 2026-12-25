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
  const size_t stride = std::max<size_t>(1u, nv / 3200u);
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

/// Partitioned Live Musculoskeletal Substrate Cloud.
/// Separates Torso, Upper Arms, Forearms, Thighs, Lower Legs & Head strictly by RigJointId + spatial
/// gates so arm vertices NEVER pollute the torso envelope and thighs NEVER bleed across x=0!
struct LiveSubstrateCloud {
  struct Sample {
    V3 p;
    uint8_t jid = 0u;
    bool is_muscle = false;
  };
  std::vector<Sample> torso;
  std::vector<Sample> arm_l, arm_r;
  std::vector<Sample> fore_l, fore_r;
  std::vector<Sample> thigh_l, thigh_r;
  std::vector<Sample> leg_l, leg_r;
  std::vector<Sample> head;
  bool has_live_muscles = false;

  void build(const ProceduralSkeleton& skel, const SkeletonRig& rig, float h_sc) {
    const float sh_x = 0.5f * (std::fabs(rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[0]) +
                               std::fabs(rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[0]));
    const float torso_max_x = std::max(0.145f * h_sc, sh_x - 0.014f * h_sc);
    const float hip_y = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[1] +
                                rig.joints[static_cast<size_t>(RigJointId::ThighR)].pivot[1]);
    const float kn_y  = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[1] +
                                rig.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot[1]);
    const float sh_y  = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot[1] +
                                rig.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot[1]);
    const float el_y  = 0.5f * (rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[1] +
                                rig.joints[static_cast<size_t>(RigJointId::ForearmR)].pivot[1]);

    for (const auto& pt : skel.parts) {
      if (!is_musculoskeletal_substrate(pt)) continue;
      const bool is_mus = (pt.name.rfind("Muscles_", 0) == 0);
      if (is_mus) has_live_muscles = true;
      const size_t nv = pt.positions.size() / 3u;
      const bool has_j = (pt.vertex_joint_id.size() == nv);
      const uint8_t def_j = static_cast<uint8_t>(classify_bone_joint(pt.name));
      const size_t stride = std::max<size_t>(1u, nv / 3800u);

      for (size_t i = 0; i < nv; i += stride) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const uint8_t jid = has_j ? pt.vertex_joint_id[i] : def_j;
        const Sample s{p, jid, is_mus};

        if (jid == static_cast<uint8_t>(RigJointId::Cranium) ||
            jid == static_cast<uint8_t>(RigJointId::Mandible)) {
          head.push_back(s);
          continue;
        }
        if (jid == static_cast<uint8_t>(RigJointId::PelvisRoot) ||
            jid == static_cast<uint8_t>(RigJointId::Lumbar) ||
            jid == static_cast<uint8_t>(RigJointId::Thorax) ||
            jid == static_cast<uint8_t>(RigJointId::Cervical)) {
          if (std::fabs(p.x) <= torso_max_x + 0.020f * h_sc) {
            torso.push_back(s);
          }
          // Upper gluteal & hip pelvis muscles also inform proximal thigh wrap cleanly on same side
          if (p.y <= hip_y + 0.050f * h_sc && p.y >= hip_y - 0.100f * h_sc) {
            if (p.x > 0.015f * h_sc) thigh_l.push_back(s);
            else if (p.x < -0.015f * h_sc) thigh_r.push_back(s);
          }
        } else if (jid == static_cast<uint8_t>(RigJointId::ShoulderL)) {
          if (p.x <= torso_max_x + 0.010f * h_sc) torso.push_back(s);
          if (p.x >= sh_x - 0.045f * h_sc && p.y <= sh_y + 0.050f * h_sc) arm_l.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::ShoulderR)) {
          if (p.x >= -(torso_max_x + 0.010f * h_sc)) torso.push_back(s);
          if (p.x <= -(sh_x - 0.045f * h_sc) && p.y <= sh_y + 0.050f * h_sc) arm_r.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::UpperArmL)) {
          if (p.x > torso_max_x - 0.012f * h_sc) arm_l.push_back(s);
          if (p.y < el_y + 0.055f * h_sc) fore_l.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::UpperArmR)) {
          if (p.x < -(torso_max_x - 0.012f * h_sc)) arm_r.push_back(s);
          if (p.y < el_y + 0.055f * h_sc) fore_r.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::ForearmL)) {
          fore_l.push_back(s);
          if (p.y > el_y - 0.045f * h_sc) arm_l.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::ForearmR)) {
          fore_r.push_back(s);
          if (p.y > el_y - 0.045f * h_sc) arm_r.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::ThighL)) {
          if (p.x > 0.008f * h_sc) thigh_l.push_back(s);
          if (p.y > hip_y - 0.070f * h_sc && std::fabs(p.x) <= torso_max_x + 0.030f * h_sc) torso.push_back(s);
          if (p.y < kn_y + 0.055f * h_sc) leg_l.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::ThighR)) {
          if (p.x < -0.008f * h_sc) thigh_r.push_back(s);
          if (p.y > hip_y - 0.070f * h_sc && std::fabs(p.x) <= torso_max_x + 0.030f * h_sc) torso.push_back(s);
          if (p.y < kn_y + 0.055f * h_sc) leg_r.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::LowerLegL)) {
          leg_l.push_back(s);
          if (p.y > kn_y - 0.050f * h_sc) thigh_l.push_back(s);
        } else if (jid == static_cast<uint8_t>(RigJointId::LowerLegR)) {
          leg_r.push_back(s);
          if (p.y > kn_y - 0.050f * h_sc) thigh_r.push_back(s);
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
      if (dx * dx + dy * dy <= r2 && s.p.z > fallback_z - 0.06f) {
        if (s.p.z > max_z) {
          max_z = s.p.z;
          hit = true;
        }
      }
    }
    return hit ? max_z : fallback_z;
  }
};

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

  /// Appends a smooth sculpted anatomical pad (ellipsoid with optional concavity/lobule sculpting)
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
      float lobule_amp = 0.04f) {
    const V3 eu = norm3(ax_u);
    V3 ev = ax_v - eu * dot3(ax_v, eu);
    if (len3(ev) < 0.1f) ev = cross3(eu, (std::fabs(eu.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
    ev = norm3(ev);
    const V3 ew = norm3(cross3(eu, ev));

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
        pts.push_back(ctr + eu * lu + ev * lv + ew * lw);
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

  /// Appends a delicate curved fibrous Cooper's suspensory ligament ribbon / cord inside the breast!
  void append_cooper_band(
      const V3& p_pect,
      const V3& p_mid,
      const V3& p_derm,
      float r0,
      float r1,
      uint8_t ja,
      uint8_t jb,
      float wa) {
    constexpr int kSamp = 8;
    constexpr int kSegs = 6;
    const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
    std::vector<V3> sp(kSamp);
    for (int i = 0; i < kSamp; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kSamp - 1);
      const float om = 1.0f - t;
      sp[static_cast<size_t>(i)] = p_pect * (om * om) + p_mid * (2.0f * om * t) + p_derm * (t * t);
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
  V3 t_axis{};  // Unit tangent along +v
  V3 e1{};      // Right-handed radial basis 1 (theta = 0, typically +Z anterior!)
  V3 e2{};      // Right-handed radial basis 2 (theta = pi/2, cross(e1, e2) == +t_axis!)
  uint8_t ja = 0u;
  uint8_t jb = 0u;
  float wa = 1.0f;
};

/// Evaluates the LIVE substrate radial max-envelope `R_sub[iv * n_th + it]` around a curved anatomical
/// axis, applies anisotropic Gaussian smoothing while strictly enforcing `R >= R_sub + clearance` so
/// NO underlying muscle or bone can EVER poke through, and optionally emits BOTH a Deep Investing
/// Fascia sleeve AND an overlying Subcutaneous Adipose shell (`morph=1, rig=1` fixed topology!).
template <typename ThickFn>
void synthesize_live_conformal_segment(
    const std::vector<LiveSubstrateCloud::Sample>& cloud,
    const std::vector<SegmentRingSpec>& rings,
    int n_th,
    float min_fallback_r,
    float max_clamp_r,
    float fascia_clear_m,
    float fascia_thick_m,
    bool emit_fascia,
    bool emit_sat,
    bool hemisect_right_sat,
    TissueMeshAccum& acc_fascia,
    TissueMeshAccum& acc_sat,
    ThickFn&& sat_thick_fn) {
  const int n_v = static_cast<int>(rings.size());
  if (n_v < 3 || n_th < 12) return;

  const size_t total = static_cast<size_t>(n_v * n_th);
  std::vector<float> r_raw(total, 0.0f);
  std::vector<uint8_t> has_hit(total, 0u);

  // Measure mean axial spacing so each substrate point deposits smoothly across its local axial band
  float avg_dv = 0.015f;
  {
    float s = 0.0f;
    for (int i = 0; i + 1 < n_v; ++i) s += len3(rings[static_cast<size_t>(i + 1)].center - rings[static_cast<size_t>(i)].center);
    avg_dv = std::max(0.008f, s / static_cast<float>(n_v - 1));
  }
  const float axial_band = avg_dv * 1.15f;

  // 1. Project every LIVE musculoskeletal substrate vertex onto the nearest axial ring & azimuth sector!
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
    if (r < 0.004f || r > max_clamp_r) continue;
    float ang = std::atan2(x2, x1);
    if (ang < 0.0f) ang += 2.0f * kPi;
    const int it0 = static_cast<int>(std::floor(ang / (2.0f * kPi) * static_cast<float>(n_th))) % n_th;
    // Deposit max radial envelope across 3 neighboring azimuth bins & 2 axial neighbors to prevent pinholes
    for (int dv = -1; dv <= 1; ++dv) {
      const int jv = best_iv + dv;
      if (jv < 0 || jv >= n_v) continue;
      const float wv = (dv == 0) ? 1.0f : 0.94f;
      for (int dt = -1; dt <= 1; ++dt) {
        const int jt = (it0 + dt + n_th) % n_th;
        const float wt = (dt == 0) ? 1.0f : 0.96f;
        const size_t idx = static_cast<size_t>(jv * n_th + jt);
        const float rv = r * wv * wt;
        if (rv > r_raw[idx]) {
          r_raw[idx] = rv;
          has_hit[idx] = 1u;
        }
      }
    }
  }

  // 2. Circular angular interpolation to bridge any sparse inter-muscular gaps cleanly
  for (int iv = 0; iv < n_v; ++iv) {
    int any_hit = 0;
    for (int it = 0; it < n_th; ++it) any_hit += has_hit[static_cast<size_t>(iv * n_th + it)];
    if (any_hit == 0) {
      for (int it = 0; it < n_th; ++it) r_raw[static_cast<size_t>(iv * n_th + it)] = min_fallback_r;
      continue;
    }
    for (int it = 0; it < n_th; ++it) {
      const size_t idx = static_cast<size_t>(iv * n_th + it);
      if (has_hit[idx]) continue;
      // Search nearest hit clockwise & counter-clockwise
      int dl = 1, dr = 1;
      while (dl < n_th && !has_hit[static_cast<size_t>(iv * n_th + ((it - dl + n_th) % n_th))]) ++dl;
      while (dr < n_th && !has_hit[static_cast<size_t>(iv * n_th + ((it + dr) % n_th))]) ++dr;
      const float rl = r_raw[static_cast<size_t>(iv * n_th + ((it - dl + n_th) % n_th))];
      const float rr = r_raw[static_cast<size_t>(iv * n_th + ((it + dr) % n_th))];
      const float frac = static_cast<float>(dl) / static_cast<float>(std::max(1, dl + dr));
      r_raw[idx] = std::max(min_fallback_r, rl * (1.0f - frac) + rr * frac);
    }
  }

  // 3. Anisotropic Gaussian smoothing + strict LIVE substrate non-penetration floor!
  std::vector<float> r_env = r_raw;
  std::vector<float> tmp(total, 0.0f);
  for (int pass = 0; pass < 4; ++pass) {
    // Smooth angularly (wrapping 0..2pi)
    for (int iv = 0; iv < n_v; ++iv) {
      for (int it = 0; it < n_th; ++it) {
        const float rm = r_env[static_cast<size_t>(iv * n_th + ((it - 1 + n_th) % n_th))];
        const float rc = r_env[static_cast<size_t>(iv * n_th + it)];
        const float rp = r_env[static_cast<size_t>(iv * n_th + ((it + 1) % n_th))];
        tmp[static_cast<size_t>(iv * n_th + it)] = 0.25f * rm + 0.50f * rc + 0.25f * rp;
      }
    }
    // Smooth axially
    for (int iv = 0; iv < n_v; ++iv) {
      const int im = std::max(0, iv - 1);
      const int ip = std::min(n_v - 1, iv + 1);
      for (int it = 0; it < n_th; ++it) {
        const float v = 0.22f * tmp[static_cast<size_t>(im * n_th + it)] +
                        0.56f * tmp[static_cast<size_t>(iv * n_th + it)] +
                        0.22f * tmp[static_cast<size_t>(ip * n_th + it)];
        // Strict unilateral contact floor: NEVER dip inside live underlying muscle or bone!
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        r_env[idx] = std::max(v, r_raw[idx] + fascia_clear_m);
      }
    }
  }

  // Helper to emit a watertight smooth cylindrical/conformal surface given per-(iv,it) radii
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
        pts[static_cast<size_t>(iv * n_th + it)] = rg.center + rdir * r;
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
          if (cx < -0.002f) continue;  // Peel back Patient Right (-X) in HemisectedDissection mode!
        }
        // Verified outward CCW winding: cross(b - a, c - a) = cross(+dtheta, +dv) = +OUTWARD!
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
      // Smooth anatomical cuff taper at top & bottom boundaries so SAT blends seamlessly onto fascia!
      const float cuff = smoothstep01(0.0f, 0.08f, vf) * smoothstep01(0.0f, 0.08f, 1.0f - vf);
      for (int it = 0; it < n_th; ++it) {
        const float ang = 2.0f * kPi * static_cast<float>(it) / static_cast<float>(n_th);
        const size_t idx = static_cast<size_t>(iv * n_th + it);
        const float t_local = std::max(0.0012f, sat_thick_fn(vf, ang)) * (0.28f + 0.72f * cuff);
        r_sat[idx] = r_env[idx] + fascia_thick_m + t_local;
      }
    }
    // 2 gentle smoothing passes over the outer SAT contour (preserving unilateral clearance over fascia!)
    for (int pass = 0; pass < 2; ++pass) {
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
          r_sat[idx] = std::max(v, r_env[idx] + fascia_thick_m + 0.0010f);
        }
      }
    }
    emit_grid_shell(acc_sat, r_sat, BoneMaterialKind::SubcutaneousAdipose, hemisect_right_sat);
  }
}

/// Builds a right-handed axial ring chain between `p_start` and `p_end` with e1 pointing anteriorly (+Z)
/// and `cross(e1, e2) == +t_axis` for guaranteed outward CCW winding!
std::vector<SegmentRingSpec> build_linear_axis_rings(
    const V3& p_start,
    const V3& p_end,
    int n_v,
    uint8_t j_prox,
    uint8_t j_mid,
    uint8_t j_dist) {
  std::vector<SegmentRingSpec> rings(static_cast<size_t>(n_v));
  const V3 t_ax = norm3(p_end - p_start);
  V3 ant{0.0f, 0.0f, 1.0f};
  V3 e1 = ant - t_ax * dot3(ant, t_ax);
  if (len3(e1) < 0.15f) e1 = V3{1.0f, 0.0f, 0.0f} - t_ax * dot3(V3{1.0f, 0.0f, 0.0f}, t_ax);
  e1 = norm3(e1);
  // Choose e2 = cross(t_ax, e1) so cross(e1, e2) = cross(e1, cross(t_ax, e1)) = +t_ax!
  const V3 e2 = norm3(cross3(t_ax, e1));

  for (int iv = 0; iv < n_v; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(n_v - 1);
    auto& rg = rings[static_cast<size_t>(iv)];
    rg.center = lerp3(p_start, p_end, v);
    rg.t_axis = t_ax;
    rg.e1 = e1;
    rg.e2 = e2;
    if (v < 0.25f) {
      rg.ja = j_prox; rg.jb = j_mid; rg.wa = 1.0f - v * 4.0f;
    } else if (v > 0.78f) {
      rg.ja = j_mid; rg.jb = j_dist; rg.wa = 1.0f - (v - 0.78f) / 0.22f;
    } else {
      rg.ja = j_mid; rg.jb = j_mid; rg.wa = 1.0f;
    }
  }
  return rings;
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

  // Build LIVE partitioned musculoskeletal substrate cloud (bones + ligaments + LIVE muscles!)
  LiveSubstrateCloud cloud;
  cloud.build(skel, rig, h_sc);
  res.conformed_to_live_muscles = cloud.has_live_muscles;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };
  auto hug_surface = [&](const std::string& part_nm, const V3& ref_c, const V3& q, float extra_m) -> V3 {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, part_nm, q, 0.065f * h_sc, sn)) {
      const V3 out_d = norm3(sn - ref_c);
      return sn + out_d * (extra_m * h_sc);
    }
    return q;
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

  // View-mode flags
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

  const float fas_clear = 0.0014f * h_sc;
  const float fas_thick = res.physio.deep_fascia_thickness_mm * 0.001f;
  const auto& sat = res.physio.sat_mm;

  // 6 individually pickable Phase 6A anatomical layers
  TissueMeshAccum acc_fas, acc_fac, acc_tor, acc_mam, acc_str, acc_lmb;
  acc_fas.init("FMA20394", "Fascia_DeepInvesting",          BoneMaterialKind::DeepFasciaAponeurosis, 58.0f);
  acc_fac.init("FMA59763", "Adipose_FacialPads",            BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_tor.init("FMA77663", "Adipose_TorsoSubcutaneous",     BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_mam.init("FMA9601",  "Adipose_MammaryCooper",         BoneMaterialKind::SubcutaneousAdipose,  -75.0f);
  acc_str.init("FMA14069", "Adipose_StructuralVisceralPads",BoneMaterialKind::VisceralAdipose,      -88.0f);
  acc_lmb.init("FMA77664", "Adipose_LimbsGluteal",          BoneMaterialKind::SubcutaneousAdipose,  -95.0f);

  // ================================================================================================
  // 1. LIVE-CONFORMAL TORSO & GLUTEAL-PELVIC INVESTING DEEP FASCIA + SUBCUTANEOUS ADIPOSE (SAT)
  // ================================================================================================
  if (do_fas || do_tor) {
    constexpr int kTorsoV = 34;
    constexpr int kTorsoTh = 44;
    const V3 p0{0.0f, sym_c.y - 0.055f * h_sc, pelv_c.z - 0.008f * h_sc};  // Pelvic floor / gluteal fold
    const V3 p1{0.0f, l3_y,                    pelv_c.z + 0.004f * h_sc};  // Lumbar waist
    const V3 p2{0.0f, t12_y,                   pelv_c.z + 0.006f * h_sc};  // Lower thorax
    const V3 p3{0.0f, t5_y,                    pelv_c.z + 0.004f * h_sc};  // Mid thorax
    const V3 p4{0.0f, c7_y - 0.012f * h_sc,    pelv_c.z - 0.010f * h_sc};  // Clavicular / thoracic inlet

    std::vector<SegmentRingSpec> t_rings(kTorsoV);
    for (int iv = 0; iv < kTorsoV; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(kTorsoV - 1);
      const float sf = v * 4.0f;
      const V3 ctrl[5] = {p0, p1, p2, p3, p4};
      const int seg = std::clamp(static_cast<int>(std::floor(sf)), 0, 3);
      const float lt = sf - static_cast<float>(seg);
      const int i0 = std::max(0, seg - 1), i1 = seg, i2 = seg + 1, i3 = std::min(4, seg + 2);
      t_rings[static_cast<size_t>(iv)].center = catmull_rom(ctrl[i0], ctrl[i1], ctrl[i2], ctrl[i3], lt);
    }
    for (int iv = 0; iv < kTorsoV; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(kTorsoV - 1);
      auto& rg = t_rings[static_cast<size_t>(iv)];
      rg.t_axis = (iv == 0) ? norm3(t_rings[1].center - t_rings[0].center)
                            : ((iv == kTorsoV - 1) ? norm3(t_rings[kTorsoV - 1].center - t_rings[kTorsoV - 2].center)
                                                   : norm3(t_rings[static_cast<size_t>(iv + 1)].center - t_rings[static_cast<size_t>(iv - 1)].center));
      V3 e1 = V3{0.0f, 0.0f, 1.0f} - rg.t_axis * rg.t_axis.z;  // theta = 0 is ANTERIOR (+Z)!
      rg.e1 = norm3(e1);
      rg.e2 = norm3(cross3(rg.t_axis, rg.e1));  // cross(e1, e2) == +t_axis (+Y superior) -> theta=pi/2 is -X (Right), 3pi/2 is +X (Left)!
      if (v < 0.28f) {
        rg.ja = j_pe; rg.jb = j_lu; rg.wa = 1.0f - smoothstep01(0.16f, 0.28f, v);
      } else if (v < 0.56f) {
        rg.ja = j_lu; rg.jb = j_th; rg.wa = 1.0f - smoothstep01(0.42f, 0.56f, v);
      } else if (v < 0.88f) {
        rg.ja = j_th; rg.jb = j_cv; rg.wa = 1.0f - smoothstep01(0.80f, 0.88f, v);
      } else {
        rg.ja = j_th; rg.jb = j_cv; rg.wa = 0.25f;
      }
    }

    auto torso_sat_fn = [&](float vf, float ang) -> float {
      // ang = 0 -> Anterior (+Z), ang = pi -> Posterior (-Z), ang = ±pi/2 -> Lateral flanks (±X)
      const float ant = std::max(0.0f, std::cos(ang));
      const float post = std::max(0.0f, -std::cos(ang));
      const float lat = std::fabs(std::sin(ang));
      // Anatomical midline furrows (linea alba / sternal groove anteriorly, vertebral groove & gluteal cleft posteriorly!)
      const float ant_furrow = 1.0f - 0.34f * std::pow(ant, 14.0f);
      const float post_furrow = 1.0f - (vf < 0.22f ? 0.52f : 0.36f) * std::pow(post, 12.0f);

      // Regional anatomical SAT thickness smoothly blended vertically (Pelvis/Gluteal -> Abdomen/Flank -> Thorax/Upper Back)
      const float w_glute = 1.0f - smoothstep01(0.14f, 0.36f, vf);
      const float w_abd   = smoothstep01(0.14f, 0.32f, vf) * (1.0f - smoothstep01(0.52f, 0.68f, vf));
      const float w_chest = smoothstep01(0.54f, 0.72f, vf);

      // Gynoid gluteal/trochanteric fullness (high in female, sleeker in male)
      const float t_pelv = (post * sat.gluteal_mm + lat * sat.trochanteric_hip_mm + ant * sat.anterior_abdomen_mm * 0.72f) * 0.001f;
      const float t_abd  = (ant * sat.anterior_abdomen_mm + lat * sat.suprailiac_flank_mm + post * sat.posterior_upper_back_mm * 0.92f) * 0.001f;
      const float t_thor = (ant * sat.anterior_chest_mm + lat * sat.posterior_upper_back_mm * 0.78f + post * sat.posterior_upper_back_mm) * 0.001f;

      const float w_sum = std::max(1e-4f, w_glute + w_abd + w_chest);
      float t = (w_glute * t_pelv + w_abd * t_abd + w_chest * t_thor) / w_sum;
      t *= ant_furrow * post_furrow;
      // Subtle athletic waist taper at lumbar zone (v ~ 0.36) in female
      if (!is_male) {
        const float waist = std::exp(-std::pow((vf - 0.37f) / 0.11f, 2.0f));
        t *= (1.0f - 0.20f * waist * lat);
      }
      return std::max(0.0020f, t);
    };

    synthesize_live_conformal_segment(
        cloud.torso, t_rings, kTorsoTh,
        0.095f * h_sc, 0.255f * h_sc,
        fas_clear, fas_thick,
        do_fas, do_tor, m_hemi,
        acc_fas, acc_tor, torso_sat_fn);
  }

  // ================================================================================================
  // 2. LIVE-CONFORMAL UPPER & LOWER LIMBS INVESTING DEEP FASCIA + SUBCUTANEOUS ADIPOSE (`Adipose_LimbsGluteal`)
  // ================================================================================================
  if (do_fas || do_lmb) {
    for (int si = 0; si < 2; ++si) {
      const bool is_left = (si == 0);
      const bool skip_sat_this_side = (m_hemi && !is_left);  // Peel Right side (-X) in HemisectedDissection!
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

      // 2A. Upper Arm (Deltoid -> Brachial Fascia & Triceps/Biceps SAT!)
      {
        const V3 ax_top = p_sh + V3{0.0f, 0.022f * h_sc, 0.0f};
        const V3 ax_bot = lerp3(p_sh, p_el, 0.96f);
        auto rings = build_linear_axis_rings(ax_top, ax_bot, 18, j_sh, j_arm, j_fore);
        auto arm_sat_fn = [&](float vf, float ang) -> float {
          const float post = std::max(0.0f, -std::cos(ang));  // Posterior triceps holds thickest upper-arm SAT!
          const float ant  = std::max(0.0f,  std::cos(ang));
          const float t_tri = sat.posterior_triceps_mm * 0.001f;
          const float t_bic = sat.posterior_triceps_mm * 0.00058f;
          const float elbow_thin = 1.0f - 0.42f * smoothstep01(0.75f, 1.0f, vf);
          return std::max(0.0018f, (post * t_tri + ant * t_bic + (1.0f - post - ant) * t_tri * 0.78f) * elbow_thin);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.arm_l : cloud.arm_r, rings, 24,
            0.032f * h_sc, 0.088f * h_sc,
            fas_clear, fas_thick * 0.85f,
            do_fas, do_lmb && !skip_sat_this_side, false,
            acc_fas, acc_lmb, arm_sat_fn);
      }

      // 2B. Forearm (Antebrachial Fascia & Forearm SAT tapering cleanly to wrist retinaculum!)
      {
        const V3 f_top = lerp3(p_el, p_sh, 0.06f);
        const V3 f_bot = lerp3(p_el, p_wr, 0.94f);
        auto rings = build_linear_axis_rings(f_top, f_bot, 16, j_arm, j_fore, j_hand);
        auto fore_sat_fn = [&](float vf, float ang) -> float {
          (void)ang;
          const float wrist_taper = 1.0f - 0.52f * smoothstep01(0.65f, 1.0f, vf);
          return std::max(0.0014f, sat.forearm_mm * 0.001f * wrist_taper);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.fore_l : cloud.fore_r, rings, 22,
            0.022f * h_sc, 0.068f * h_sc,
            fas_clear, fas_thick * 0.80f,
            do_fas, do_lmb && !skip_sat_this_side, false,
            acc_fas, acc_lmb, fore_sat_fn);
      }

      // 2C. Thigh (Fascia Lata & Gynoid/Android Femoral-Trochanteric SAT!)
      {
        const V3 th_top = p_hp + V3{0.0f, 0.028f * h_sc, 0.0f};
        const V3 th_bot = lerp3(p_hp, p_kn, 0.96f);
        auto rings = build_linear_axis_rings(th_top, th_bot, 22, j_pe, j_thg, j_leg);
        const float s_lat = is_left ? 1.0f : -1.0f;
        auto thigh_sat_fn = [&](float vf, float ang) -> float {
          const float ant  = std::max(0.0f,  std::cos(ang));
          const float post = std::max(0.0f, -std::cos(ang));
          // e2 = cross(t_down, +Z) = -X; so lateral (+X on left, -X on right) is -s_lat * sin(ang)!
          const float lat_out = std::max(0.0f, -s_lat * std::sin(ang));
          const float med_in  = std::max(0.0f,  s_lat * std::sin(ang));
          const float prox = 1.0f - smoothstep01(0.08f, 0.55f, vf);
          const float knee_taper = 1.0f - 0.48f * smoothstep01(0.76f, 1.0f, vf);
          // Prevent medial thighs from intersecting across midline x=0 while preserving rich lateral/posterior gynoid contour!
          const float t_lat = (sat.anterior_thigh_mm * (1.0f - prox) + sat.trochanteric_hip_mm * prox) * 0.001f;
          const float t_ant = sat.anterior_thigh_mm * 0.001f;
          const float t_pos = sat.posterior_thigh_mm * 0.001f;
          const float t_med = sat.anterior_thigh_mm * 0.00058f;
          return std::max(0.0020f, (ant * t_ant + post * t_pos + lat_out * t_lat + med_in * t_med) * knee_taper);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.thigh_l : cloud.thigh_r, rings, 28,
            0.048f * h_sc, 0.130f * h_sc,
            fas_clear, fas_thick * 1.10f,
            do_fas, do_lmb && !skip_sat_this_side, false,
            acc_fas, acc_lmb, thigh_sat_fn);
      }

      // 2D. Lower Leg (Crural Fascia & Calf SAT — thin over anterior tibial shin crest, plush over posterior gastroc!)
      {
        const V3 lg_top = lerp3(p_kn, p_hp, 0.06f);
        const V3 lg_bot = lerp3(p_kn, p_ak, 0.94f);
        auto rings = build_linear_axis_rings(lg_top, lg_bot, 20, j_thg, j_leg, j_ft);
        auto leg_sat_fn = [&](float vf, float ang) -> float {
          const float ant  = std::max(0.0f,  std::cos(ang));
          const float post = std::max(0.0f, -std::cos(ang));
          const float ankle_taper = 1.0f - 0.54f * smoothstep01(0.72f, 1.0f, vf);
          // Thin tibial subcutaneous shin crest (~2.5 mm) vs plump posterior/lateral calf!
          const float t_calf = sat.calf_mm * 0.001f;
          const float t = (ant * 0.36f + post * 1.12f + (1.0f - ant - post) * 0.84f) * t_calf * ankle_taper;
          return std::max(0.0015f, t);
        };
        synthesize_live_conformal_segment(
            is_left ? cloud.leg_l : cloud.leg_r, rings, 24,
            0.030f * h_sc, 0.095f * h_sc,
            fas_clear, fas_thick * 0.95f,
            do_fas, do_lmb && !skip_sat_this_side, false,
            acc_fas, acc_lmb, leg_sat_fn);
      }
    }
  }

  // ================================================================================================
  // 3. `Adipose_MammaryCooper` — LIVE Retromammary Anchored Mammary Gland, 16 Parenchyma Lobes &
  //    12 Cooper's Suspensory Ligaments (`morph=1, rig=1`, sex- & age-dimorphic!)
  // ================================================================================================
  if (do_mam) {
    // Derive exact geometric envelope radii from physiological volume (`mammary_vol_cm3_side`)
    const float vol_m3 = res.physio.mammary_vol_cm3_side * 1e-6f;
    // Hemispheroid volume ~ (2/3) * pi * rx * ry * proj => solve smooth anatomical proportions!
    const float mam_rx = is_male ? (0.044f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.45f) * 0.86f, 0.050f * h_sc, 0.088f * h_sc);
    const float mam_ry = is_male ? (0.038f * h_sc) : (mam_rx * 0.96f);
    const float mam_proj = is_male ? (0.0085f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.45f) * 0.66f, 0.030f * h_sc, 0.072f * h_sc);
    const float ptosis_m = res.physio.mammary_ptosis_mm * 0.001f;
    const float gland_sc = std::clamp(0.45f + 0.55f * (res.physio.mammary_fibroglandular_frac / 0.62f), 0.35f, 1.05f);

    const float mam_y_ctr = lerp3(stern_bot, stern_top, 0.44f).y - ptosis_m * 0.38f;
    const float mam_x_off = (is_male ? 0.092f : 0.082f) * h_sc;

    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 = Left, -1 = Right
      const bool skip_whole_side = (m_hemi && si == 1);
      if (skip_whole_side) continue;
      const bool open_cutaway_window = (m_mcut && si == 1);  // Open surgical window on Right breast in MammaryCutaway!

      const float cx = s * mam_x_off;
      const float fallback_z = stern_top.z + 0.006f * h_sc;
      const float base_z = cloud.sample_anterior_chest_z(cx, mam_y_ctr, 0.040f * h_sc, fallback_z) + fas_thick + 0.0015f;

      // 3A. Teardrop Mammary Adipose Envelope sampled LIVE onto anterior Pectoralis Major / Ribcage surface!
      constexpr int kMRings = 14;
      constexpr int kMSegs  = 28;
      const uint32_t v_base = static_cast<uint32_t>(acc_mam.mesh.positions.size() / 3u);
      const uint8_t mat_sat = static_cast<uint8_t>(BoneMaterialKind::SubcutaneousAdipose);
      const auto f_oct = encode_oct_fiber_i8(0.0f, 1.0f, 0.0f);

      std::vector<V3> pts(static_cast<size_t>((kMRings + 1) * kMSegs));
      std::vector<V3> nrms(pts.size(), {0.0f, 0.0f, 0.0f});
      for (int ir = 0; ir <= kMRings; ++ir) {
        const float u = static_cast<float>(ir) / static_cast<float>(kMRings);  // 0 = apex, 1 = chest wall perimeter
        const float rad_u = std::sin(u * 0.5f * kPi);
        const float dome_u = std::cos(u * 0.5f * kPi);
        for (int is = 0; is < kMSegs; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kMSegs);
          const float cph = std::cos(ph);  // +1 = lateral, -1 = medial
          const float sph = std::sin(ph);  // +1 = superior, -1 = inferior
          // Authentic teardrop mammary silhouette: gentle upper-pole slope, full lower pole + Tail of Spence!
          const float spence = (cph > 0.2f && sph > 0.1f) ? (0.14f * cph * sph * rad_u) : 0.0f;
          const float px = cx + s * (cph * mam_rx * (1.0f + spence) * rad_u);
          const float py = mam_y_ctr + sph * mam_ry * (sph > 0.0f ? 1.08f : 0.92f) * rad_u - ptosis_m * 0.55f * dome_u;
          // Query LIVE underlying anterior chest Z at EVERY perimeter/interior point so retromammary plane is 100% flush!
          const float local_chest_z = cloud.sample_anterior_chest_z(px, py, 0.032f * h_sc, base_z - 0.002f) + fas_thick + 0.0012f;
          // Full lower-pole fullness (55/45 anatomical ratio) + crisp inframammary crease!
          const float teardrop_z = std::pow(std::max(0.0f, dome_u), 0.78f) * (1.0f - 0.14f * sph * rad_u);
          const float pz = local_chest_z + mam_proj * teardrop_z;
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
            // Open lateral-anterior quadrant window (is in upper-lateral/anterior sector, ir < 11) to expose lobes & Cooper!
            const float ph = 2.0f * kPi * (static_cast<float>(is) + 0.5f) / static_cast<float>(kMSegs);
            if (ir < 11 && std::cos(ph) > -0.15f) continue;
          }
          // Outward winding (+Z anterior normal): for Left (s=+1), +dph goes CCW around +Z while +du goes outward -> flip by side!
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

      // 3B. 16 Radial Fibroglandular Mammary Parenchyma Lobes (`MammaryParenchyma = 185u`) +
      //     12 Arched Cooper's Suspensory Ligaments (`DeepFasciaAponeurosis = 38u`) inside envelope!
      if (opt.include_mammary_internal_lobes) {
        const V3 apex_hub{cx, mam_y_ctr - ptosis_m * 0.45f, base_z + mam_proj * 0.72f};
        constexpr int kLobes = 16;
        for (int l = 0; l < kLobes; ++l) {
          const float ph = 2.0f * kPi * static_cast<float>(l) / static_cast<float>(kLobes);
          const float r_ring = (l % 2 == 0) ? 0.48f : 0.66f;
          const float lx = cx + s * std::cos(ph) * mam_rx * r_ring * gland_sc;
          const float ly = mam_y_ctr + std::sin(ph) * mam_ry * r_ring * gland_sc - ptosis_m * 0.30f;
          const float lz = base_z + mam_proj * (0.28f + 0.18f * (1.0f - r_ring));
          const V3 lobe_c{lx, ly, lz};
          const V3 to_hub = norm3(apex_hub - lobe_c);
          const float lr = (is_male ? 0.0028f : (0.0095f * gland_sc)) * h_sc;
          const float lw = (is_male ? 0.0018f : (0.0062f * gland_sc)) * h_sc;
          acc_mam.append_sculpted_pad(
              lobe_c, cross3(to_hub, V3{0.0f, 0.0f, 1.0f}), to_hub,
              lw, lr, lw * 0.75f, 6, 8, j_th, j_th, 1.0f,
              BoneMaterialKind::MammaryParenchyma, 0.25f, 0.0f, 0.12f);
          ++res.mammary_lobes_built;
        }
        // 12 Cooper's Suspensory Ligament arches connecting Pectoralis fascia -> subdermal roof!
        constexpr int kCooper = 12;
        for (int c_idx = 0; c_idx < kCooper; ++c_idx) {
          const float ph = 2.0f * kPi * static_cast<float>(c_idx) / static_cast<float>(kCooper);
          const V3 p_pec{cx + s * std::cos(ph) * mam_rx * 0.68f,
                         mam_y_ctr + std::sin(ph) * mam_ry * 0.72f + 0.008f * h_sc,
                         base_z + 0.001f};
          const V3 p_der{cx + s * std::cos(ph) * mam_rx * 0.44f,
                         mam_y_ctr + std::sin(ph) * mam_ry * 0.42f - ptosis_m * 0.35f,
                         base_z + mam_proj * 0.80f};
          const V3 p_mid = lerp3(p_pec, p_der, 0.50f) + V3{0.0f, 0.005f * h_sc, 0.004f * h_sc};
          acc_mam.append_cooper_band(p_pec, p_mid, p_der,
                                     (is_male ? 0.0005f : 0.0012f) * h_sc,
                                     (is_male ? 0.0004f : 0.0009f) * h_sc,
                                     j_th, j_th, 1.0f);
          ++res.cooper_ligaments_built;
        }
      }
      ++res.specialized_pads_built;
    }
  }

  // ================================================================================================
  // 4. `Adipose_FacialPads` — Rohrich & Pessa (2007) Facial Fat Compartments:
  //    Bichat Buccal Fat Pads, SOOF, Deep Medial Cheek (DMCF), Temporal & Submental Pads
  // ================================================================================================
  if (do_fac) {
    const float f_sc = std::clamp(sat.facial_malar_mm / 4.8f, 0.60f, 1.65f) * h_sc;
    const float bich_sc = std::cbrt(res.physio.buccal_bichat_vol_cm3_side / 9.8f) * h_sc;
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      if (m_hemi && si == 1) continue;

      // 4A. Buccal Fat Pad of Bichat (deep biconvex encapsulated pad between buccinator & masseter!)
      const V3 bich_c = hug_surface("Jaw", jaw_c, jaw_c + V3{s * 0.044f * h_sc, 0.018f * h_sc, 0.012f * h_sc}, 0.007f);
      acc_fac.append_sculpted_pad(bich_c, {s, 0.0f, 0.3f}, {0.1f * s, 1.0f, 0.2f},
                                  0.0135f * bich_sc, 0.0185f * bich_sc, 0.0125f * bich_sc,
                                  8, 12, j_cr, j_md, 0.65f, BoneMaterialKind::SubcutaneousAdipose, 0.18f, 0.15f, 0.06f);
      // Bichat temporal extension curving up behind zygomatic arch
      const V3 bich_t = hug_surface("Head", head_c, head_c + V3{s * 0.056f * h_sc, -0.022f * h_sc, 0.016f * h_sc}, 0.005f);
      acc_fac.append_sculpted_pad(bich_t, {s, 0.0f, 0.2f}, {0.0f, 1.0f, 0.1f},
                                  0.0075f * bich_sc, 0.0145f * bich_sc, 0.0085f * bich_sc,
                                  7, 10, j_cr, j_cr, 1.0f, BoneMaterialKind::SubcutaneousAdipose, 0.22f, 0.10f, 0.05f);

      // 4B. Sub-Orbicularis Oculi Fat (SOOF) + Deep Medial Cheek / Malar Fat Pad (DMCF)
      const V3 soof_c = hug_surface("Head", head_c, head_c + V3{s * 0.036f * h_sc, -0.016f * h_sc, 0.064f * h_sc}, 0.005f);
      acc_fac.append_sculpted_pad(soof_c, {s * 0.85f, -0.15f, -0.50f}, {0.15f * s, 0.95f, 0.25f},
                                  0.0165f * f_sc, 0.0095f * f_sc, 0.0058f * f_sc,
                                  7, 12, j_cr, j_cr, 1.0f, BoneMaterialKind::SubcutaneousAdipose, 0.12f, 0.28f, 0.05f);

      const V3 dmcf_c = hug_surface("Head", head_c, head_c + V3{s * 0.028f * h_sc, -0.036f * h_sc, 0.062f * h_sc}, 0.0055f);
      acc_fac.append_sculpted_pad(dmcf_c, {s * 0.80f, -0.25f, -0.55f}, {0.20f * s, 0.92f, 0.30f},
                                  0.0155f * f_sc, 0.0135f * f_sc, 0.0068f * f_sc,
                                  7, 12, j_cr, j_md, 0.85f, BoneMaterialKind::SubcutaneousAdipose, 0.14f, 0.22f, 0.05f);

      // 4C. Superficial Temporal Fat Pad nestled cleanly inside temporal fossa
      const V3 temp_c = hug_surface("Head", head_c, head_c + V3{s * 0.064f * h_sc, 0.014f * h_sc, 0.012f * h_sc}, 0.0045f);
      acc_fac.append_sculpted_pad(temp_c, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f},
                                  0.020f * f_sc, 0.022f * f_sc, 0.0055f * f_sc,
                                  7, 12, j_cr, j_cr, 1.0f, BoneMaterialKind::SubcutaneousAdipose, 0.10f, 0.20f, 0.04f);
      res.specialized_pads_built += 4u;
    }
    // 4D. Midline Submental / Pre-Jowl Fat Pad beneath chin symphysis
    const V3 subm_c = hug_surface("Jaw", jaw_c, jaw_c + V3{0.0f, -0.024f * h_sc, 0.022f * h_sc}, 0.0055f);
    const float sub_sc = std::clamp(sat.submental_neck_mm / 4.2f, 0.65f, 1.85f) * h_sc;
    acc_fac.append_sculpted_pad(subm_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, 0.94f},
                                0.024f * sub_sc, 0.014f * sub_sc, 0.0068f * sub_sc,
                                7, 12, j_md, j_cv, 0.72f, BoneMaterialKind::SubcutaneousAdipose, 0.12f, 0.22f, 0.05f);
    ++res.specialized_pads_built;
  }

  // ================================================================================================
  // 5. `Adipose_StructuralVisceralPads` (`VisceralAdipose = 184u`) — Perirenal/Gerota, Greater
  //    Omentum, Epicardial Sulcal Fat, Retzius, Ischioanal, Hoffa, Kager & Plantar Heel Pads!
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

    // 5B. Greater Omentum (draped anterior lobulated visceral apron over GI tract!)
    {
      V3 om_top{0.0f, t12_y - 0.036f * h_sc, stern_bot.z - 0.004f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_SmallIntestine", om_top + V3{0.0f, -0.040f * h_sc, 0.020f * h_sc}, 0.075f * h_sc, sn)) {
        om_top.z = std::max(om_top.z, sn.z + 0.010f * h_sc);
        res.bridged_live_organs = true;
      }
      const V3 om_c = om_top + V3{0.0f, -0.056f * h_sc, 0.004f * h_sc};
      acc_str.append_sculpted_pad(om_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.06f},
                                  0.082f * h_sc, 0.068f * h_sc, std::clamp(res.physio.omental_thickness_mm * 0.00075f, 0.004f, 0.018f),
                                  10, 16, j_lu, j_pe, 0.72f, BoneMaterialKind::VisceralAdipose, 0.16f, 0.26f, 0.11f);
      ++res.specialized_pads_built;
    }

    // 5C. Epicardial Coronary Sulcus Fat Strip (tucked on anterior-inferior heart wall!)
    {
      V3 epi_c{+0.022f * h_sc, lerp3(stern_bot, stern_top, 0.35f).y, stern_bot.z - 0.022f * h_sc};
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, "Organ_Heart", epi_c, 0.055f * h_sc, sn)) {
        epi_c = sn + V3{0.002f * h_sc, 0.0f, 0.003f * h_sc};
        res.bridged_live_organs = true;
      }
      const float ep_r = std::clamp(res.physio.epicardial_fat_mm * 0.00085f, 0.0028f, 0.009f);
      acc_str.append_sculpted_pad(epi_c, {0.72f, -0.68f, 0.15f}, {0.68f, 0.72f, 0.10f},
                                  0.011f * h_sc, 0.032f * h_sc, ep_r,
                                  7, 10, j_th, j_th, 1.0f, BoneMaterialKind::VisceralAdipose, 0.18f, 0.22f, 0.09f);
      ++res.specialized_pads_built;
    }

    // 5D. Retropubic Space of Retzius Pad + Bilateral Ischioanal Fossa Fat Pads
    {
      const V3 retz_c = sym_c + V3{0.0f, 0.012f * h_sc, -0.014f * h_sc};
      acc_str.append_sculpted_pad(retz_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.2f},
                                  0.028f * h_sc, 0.018f * h_sc, 0.009f * vat_sc,
                                  7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.15f, 0.18f, 0.06f);
      ++res.specialized_pads_built;
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 isch_c{s * 0.034f * h_sc, sym_c.y - 0.022f * h_sc, pelv_c.z - 0.016f * h_sc};
        acc_str.append_sculpted_pad(isch_c, {s, 0.0f, 0.2f}, {0.0f, 1.0f, 0.0f},
                                    0.018f * h_sc, 0.024f * h_sc, 0.022f * h_sc,
                                    7, 10, j_pe, j_pe, 1.0f, BoneMaterialKind::VisceralAdipose, 0.25f, 0.12f, 0.07f);
        ++res.specialized_pads_built;
      }
    }

    // 5E. Bilateral Infrapatellar Fat Pads of Hoffa, Kager's Pre-Achilles & Plantar Calcaneal Heel Pads!
    for (int si = 0; si < 2; ++si) {
      const bool is_left = (si == 0);
      const char* suf = is_left ? "_L" : "_R";
      const uint8_t j_leg = static_cast<uint8_t>(is_left ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>(is_left ? RigJointId::FootL     : RigJointId::FootR);
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      // Infrapatellar Fat Pad of Hoffa (tucked cleanly below inferior patellar pole & anterior to tibial plateau!)
      const PartBBox* bb_pat = get_bb(std::string("Patella") + suf);
      const V3 hoffa_c = bb_pat
                             ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.010f * h_sc, bb_pat->bmin.z - 0.002f * h_sc}
                             : (p_kn + V3{0.0f, -0.018f * h_sc, 0.036f * h_sc});
      acc_str.append_sculpted_pad(hoffa_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.2f},
                                  0.022f * hof_sc, 0.014f * hof_sc, 0.013f * hof_sc,
                                  8, 12, j_leg, j_leg, 1.0f, BoneMaterialKind::VisceralAdipose, 0.28f, 0.26f, 0.07f);

      // Kager's Pre-Achilles Fat Pad (triangular cushion directly anterior to Achilles above calcaneus!)
      const PartBBox* bb_cal = get_bb(std::string("Cal") + suf);
      const V3 kager_c = bb_cal
                             ? V3{bb_cal->ctr.x, bb_cal->bmax.y + 0.024f * h_sc, bb_cal->bmin.z + 0.014f * h_sc}
                             : (p_ak + V3{0.0f, 0.020f * h_sc, -0.028f * h_sc});
      acc_str.append_sculpted_pad(kager_c, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, -0.15f},
                                  0.013f * h_sc, 0.024f * h_sc, 0.014f * h_sc,
                                  7, 10, j_leg, j_ft, 0.65f, BoneMaterialKind::VisceralAdipose, 0.40f, 0.15f, 0.06f);

      // Plantar Calcaneal Heel Cushion Pad (~17.5 mm shock-absorbing fibrous-adipose dome under calcaneus!)
      const V3 heel_c = bb_cal
                            ? V3{bb_cal->ctr.x, bb_cal->bmin.y - 0.0085f * heel_sc, bb_cal->ctr.z - 0.004f * h_sc}
                            : (p_ak + V3{0.0f, -0.068f * h_sc, -0.018f * h_sc});
      acc_str.append_sculpted_pad(heel_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                  0.026f * h_sc, 0.032f * h_sc, 0.0095f * heel_sc,
                                  8, 12, j_ft, j_ft, 1.0f, BoneMaterialKind::VisceralAdipose, 0.08f, 0.18f, 0.05f);
      res.specialized_pads_built += 3u;
    }
  }

  // Finalize & attach all non-empty Phase 6A layers onto `skel`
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

  // 1. Torso mean outer horizontal radius (tracks underlying trunk muscles + body fat!)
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

  // 2. Left upper-arm & left thigh mean radial extents (proves SMMI hypertrophy propagates dynamically!)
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

  // 3. Mammary anterior Z projection span (Female >> Male dimorphism verification!)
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

  // 4. Live organ & joint structural fat pad bridges (Hoffa -> Patella, Perirenal -> Kidneys, Heel -> Calcaneus)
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
