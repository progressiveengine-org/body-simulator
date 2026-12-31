// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "physics/hair_dynamic_animator.h"
#include "physics/spine_and_contact_solver.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] hair_dynamic_animator_test: %s\n", msg);
    std::exit(1);
  }
}

float dist3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  const float dx = a[0] - b[0];
  const float dy = a[1] - b[1];
  const float dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bs::anatomy::SkeletonRig make_synthetic_rig() {
  bs::anatomy::SkeletonRig rig{};
  for (uint32_t i = 0u; i < bs::anatomy::kRigJointCount; ++i) {
    rig.joints[i].id = static_cast<bs::anatomy::RigJointId>(i);
    rig.joints[i].parent = -1;
  }
  auto set_j = [&](bs::anatomy::RigJointId id, int parent, float x, float y, float z) {
    auto& j = rig.joints[static_cast<size_t>(id)];
    j.parent = parent;
    j.pivot = {x, y, z};
  };
  set_j(bs::anatomy::RigJointId::PelvisRoot, -1, 0.0f, 0.94f, 0.0f);
  set_j(bs::anatomy::RigJointId::Lumbar, 0, 0.0f, 1.06f, -0.02f);
  set_j(bs::anatomy::RigJointId::Thorax, 1, 0.0f, 1.24f, -0.02f);
  set_j(bs::anatomy::RigJointId::Cervical, 2, 0.0f, 1.44f, -0.01f);
  set_j(bs::anatomy::RigJointId::Cranium, 3, 0.0f, 1.54f, 0.00f);
  set_j(bs::anatomy::RigJointId::Mandible, 4, 0.0f, 1.55f, 0.02f);
  set_j(bs::anatomy::RigJointId::ShoulderL, 2, 0.05f, 1.41f, 0.01f);
  set_j(bs::anatomy::RigJointId::ShoulderR, 2, -0.05f, 1.41f, 0.01f);
  set_j(bs::anatomy::RigJointId::UpperArmL, 6, 0.17f, 1.39f, -0.01f);
  set_j(bs::anatomy::RigJointId::UpperArmR, 7, -0.17f, 1.39f, -0.01f);
  set_j(bs::anatomy::RigJointId::ForearmL, 8, 0.19f, 1.11f, -0.01f);
  set_j(bs::anatomy::RigJointId::ForearmR, 9, -0.19f, 1.11f, -0.01f);
  return rig;
}

bs::anatomy::ProceduralBoneMesh make_head_shell(float hcx, float hcy, float hcz, float hr) {
  bs::anatomy::ProceduralBoneMesh head{};
  head.name = "Skin_HeadFace";
  for (int it = 0; it <= 12; ++it) {
    const float th = kPi * static_cast<float>(it) / 12.0f;
    for (int ip = 0; ip < 24; ++ip) {
      const float ph = 2.0f * kPi * static_cast<float>(ip) / 24.0f;
      const float nx = std::sin(th) * std::sin(ph);
      const float ny = std::cos(th);
      const float nz = std::sin(th) * std::cos(ph);
      head.positions.push_back(hcx + nx * hr);
      head.positions.push_back(hcy + ny * hr);
      head.positions.push_back(hcz + nz * hr);
      head.normals.push_back(nx);
      head.normals.push_back(ny);
      head.normals.push_back(nz);
      head.vertex_joint_id.push_back(4u);
    }
  }
  return head;
}

void append_polyline_curve(
    bs::anatomy::ProceduralBoneMesh& scalp,
    const std::vector<std::array<float, 3>>& pts,
    float r_root,
    float r_tip) {
  const size_t segs = pts.size() > 1u ? (pts.size() - 1u) : 0u;
  for (size_t k = 0u; k < segs; ++k) {
    bs::anatomy::HairCurveSeg seg{};
    const float u0 = static_cast<float>(k) / static_cast<float>(segs);
    const float u1 = static_cast<float>(k + 1u) / static_cast<float>(segs);
    seg.p0 = pts[k];
    seg.p1 = pts[k + 1u];
    seg.r0 = r_root + (r_tip - r_root) * u0;
    seg.r1 = r_root + (r_tip - r_root) * u1;
    seg.ao0 = 0.45f + 0.35f * u0;
    seg.ao1 = 0.45f + 0.35f * u1;
    seg.mat_id = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairStrand);
    seg.joint_a = 4u;
    seg.joint_b = 4u;
    seg.joint_wa = 1.0f;
    scalp.hair_curves.push_back(seg);
  }
}

/// Synthetic Kira-like long loose waves (36 cm locks parted cleanly around cheeks and shoulders).
bs::anatomy::ProceduralSkeleton make_loose_waves_skeleton() {
  bs::anatomy::ProceduralSkeleton skel{};
  const float hcx = 0.0f, hcy = 1.61f, hcz = 0.01f, hr = 0.088f;
  skel.parts.push_back(make_head_shell(hcx, hcy, hcz, hr));

  bs::anatomy::ProceduralBoneMesh scalp{};
  scalp.name = "Hair_Scalp";
  scalp.material = bs::anatomy::BoneMaterialKind::HairStrand;
  constexpr int kStrands = 64;
  constexpr int kSegs = 16;
  constexpr float kSegLen = 0.0225f;
  for (int s = 0; s < kStrands; ++s) {
    // Part around the face: cover left cheek, back, right cheek (leave anterior +/-28 deg open for face).
    const float frac = static_cast<float>(s) / static_cast<float>(kStrands);
    const float ang = (28.0f + frac * 304.0f) * (kPi / 180.0f);
    const float sx = std::sin(ang);
    const float sz = std::cos(ang);
    const float rx = sx * (hr + 0.010f);
    const float rz = sz * (hr + 0.010f);
    const float ry = hcy + 0.036f;
    std::vector<std::array<float, 3>> pts(kSegs + 1);
    for (int k = 0; k <= kSegs; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kSegs);
      const float flare = 0.018f * u + 0.005f * std::sin(u * 2.5f * kPi);
      pts[static_cast<size_t>(k)] = {
          hcx + rx + sx * flare,
          ry - static_cast<float>(k) * kSegLen,
          hcz + rz + sz * flare,
      };
    }
    append_polyline_curve(scalp, pts, 0.000062f, 0.000044f);
  }
  skel.parts.push_back(std::move(scalp));
  return skel;
}

struct PonytailMeta {
  size_t scalp_bound_seg_begin = 0u;
  size_t scalp_bound_seg_end = 0u;
  size_t cont_prox_seg_begin = 0u;
  size_t cont_prox_seg_count = 0u;
  size_t tail_first_seg = 0u;
  size_t tail_segs = 16u;
  size_t wisp_first_seg = 0u;
  size_t wisp_segs = 8u;
  size_t wisp_count = 0u;
};

/// Synthetic Hannah-like high ponytail: GearLeather tie ring, scalp-to-tie strands,
/// continuous through-tie strands, 30 cm cascading ponytail bundle, and 6.5 cm temple wisps.
bs::anatomy::ProceduralSkeleton make_ponytail_skeleton(PonytailMeta& out_meta) {
  bs::anatomy::ProceduralSkeleton skel{};
  const float hcx = 0.0f, hcy = 1.61f, hcz = 0.01f, hr = 0.088f;
  skel.parts.push_back(make_head_shell(hcx, hcy, hcz, hr));

  bs::anatomy::ProceduralBoneMesh scalp{};
  scalp.name = "Hair_Scalp";
  scalp.material = bs::anatomy::BoneMaterialKind::HairStrand;

  // Elastic tie ring positioned at upper occiput (behind & above head center).
  const std::array<float, 3> tc{hcx, hcy + 0.056f, hcz - 0.086f};
  for (int i = 0; i < 32; ++i) {
    const float a = 2.0f * kPi * static_cast<float>(i) / 32.0f;
    scalp.positions.push_back(tc[0] + std::cos(a) * 0.016f);
    scalp.positions.push_back(tc[1] + std::sin(a) * 0.016f);
    scalp.positions.push_back(tc[2]);
    scalp.normals.push_back(std::cos(a));
    scalp.normals.push_back(std::sin(a));
    scalp.normals.push_back(-1.0f);
    scalp.vertex_material.push_back(static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearLeather));
    scalp.vertex_joint_id.push_back(4u);
  }

  // 1. Pulled-back scalp-to-tie strands (including shortened crown strands stopping 45 mm short of tie!).
  out_meta.scalp_bound_seg_begin = scalp.hair_curves.size();
  for (int i = 0; i < 24; ++i) {
    const float frac = static_cast<float>(i) / 23.0f;
    const float x_off = -0.055f + 0.110f * frac;
    const float end_t = (i % 3 == 0) ? 0.72f : 0.98f;
    std::vector<std::array<float, 3>> pts(7);
    for (int k = 0; k <= 6; ++k) {
      const float u = (static_cast<float>(k) / 6.0f) * end_t;
      const float px = x_off * (1.0f - u) + tc[0] * u;
      const float py = (hcy + 0.070f) * (1.0f - u) + tc[1] * u + 0.018f * std::sin(u * kPi);
      const float pz = (hcz + 0.068f) * (1.0f - u) + tc[2] * u;
      const float dx = px - hcx, dy = py - hcy, dz = pz - hcz;
      const float rl = std::max(1e-4f, std::sqrt(dx * dx + dy * dy + dz * dz));
      const float target_r = hr + 0.004f + 0.004f * u;
      pts[static_cast<size_t>(k)] = {hcx + dx / rl * target_r, hcy + dy / rl * target_r, hcz + dz / rl * target_r};
    }
    append_polyline_curve(scalp, pts, 0.000048f, 0.000040f);
  }
  out_meta.scalp_bound_seg_end = scalp.hair_curves.size();

  // 2. Continuous scalp-through-tie ponytail strands (nodes 0..5 scalp-bound -> node 5 at tie -> nodes 6..18 free tail!).
  out_meta.cont_prox_seg_begin = scalp.hair_curves.size();
  out_meta.cont_prox_seg_count = 5u;
  for (int i = 0; i < 6; ++i) {
    const float ang = static_cast<float>(i) * (2.0f * kPi / 6.0f);
    std::vector<std::array<float, 3>> pts;
    pts.reserve(19u);
    for (int k = 0; k <= 5; ++k) {
      const float u = static_cast<float>(k) / 5.0f;
      const float px = std::cos(ang) * 0.045f * (1.0f - u) + (tc[0] + std::cos(ang) * 0.008f) * u;
      const float py = (hcy + 0.082f) * (1.0f - u) + (tc[1] + std::sin(ang) * 0.008f) * u;
      const float pz = (hcz + 0.032f) * (1.0f - u) + tc[2] * u;
      pts.push_back({px, py, pz});
    }
    for (int k = 1; k <= 13; ++k) {
      const float u = static_cast<float>(k) / 13.0f;
      const float arch = 0.024f * std::sin(std::min(1.0f, u * 1.3f) * kPi);
      pts.push_back({
          tc[0] + std::cos(ang) * (0.008f + 0.012f * std::sin(u * kPi)),
          tc[1] + std::sin(ang) * 0.008f - 0.27f * u + arch,
          tc[2] - 0.045f * std::pow(u, 0.55f) - 0.018f * u,
      });
    }
    append_polyline_curve(scalp, pts, 0.000054f, 0.000038f);
  }

  // 3. Split cascading ponytail tail bundle (36 strands, 30 cm long emerging from tie ring).
  out_meta.tail_first_seg = scalp.hair_curves.size();
  out_meta.tail_segs = 16u;
  for (int i = 0; i < 36; ++i) {
    const float ang = static_cast<float>(i) * (2.0f * kPi / 36.0f);
    const float ring_r = (i < 12) ? 0.005f : 0.013f;
    std::vector<std::array<float, 3>> pts(out_meta.tail_segs + 1u);
    for (size_t k = 0u; k <= out_meta.tail_segs; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(out_meta.tail_segs);
      const float arch = 0.032f * std::sin(std::min(1.0f, u * 1.3f) * kPi) * (1.0f - 0.45f * u);
      const float belly = std::sin(u * kPi * 0.85f);
      const float wave = 0.008f * std::sin(u * 1.6f * kPi) * u;
      pts[k] = {
          tc[0] + std::cos(ang) * (ring_r + 0.018f * belly) + wave,
          tc[1] + std::sin(ang) * ring_r - 0.30f * u + arch,
          tc[2] - 0.056f * std::pow(u, 0.48f) - 0.014f * u + std::sin(ang) * 0.012f * belly,
      };
    }
    append_polyline_curve(scalp, pts, 0.000054f, 0.000036f);
  }

  // 4. Delicate 6.5 cm face-framing temple/ear wisps hanging downward beside the cheekbones.
  out_meta.wisp_first_seg = scalp.hair_curves.size();
  out_meta.wisp_segs = 8u;
  out_meta.wisp_count = 8u;
  for (int i = 0; i < 8; ++i) {
    const float side = (i < 4) ? 1.0f : -1.0f;
    const float sub = static_cast<float>(i % 4) * 0.003f;
    std::vector<std::array<float, 3>> pts(out_meta.wisp_segs + 1u);
    for (size_t k = 0u; k <= out_meta.wisp_segs; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(out_meta.wisp_segs);
      pts[k] = {
          hcx + side * (hr + 0.005f + 0.005f * std::sin(u * kPi)),
          hcy + 0.012f - 0.065f * u,
          hcz + 0.016f + sub + 0.004f * u,
      };
    }
    append_polyline_curve(scalp, pts, 0.000028f, 0.000020f);
  }

  skel.parts.push_back(std::move(scalp));
  return skel;
}

struct TriV3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  TriV3 operator+(const TriV3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  TriV3 operator-(const TriV3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  TriV3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float tv_dot(const TriV3& a, const TriV3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
TriV3 tv_cross(const TriV3& a, const TriV3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float tv_len(const TriV3& v) noexcept { return std::sqrt(std::max(0.0f, tv_dot(v, v))); }
TriV3 tv_norm(const TriV3& v) noexcept {
  const float l = tv_len(v);
  return (l > 1e-7f) ? (v * (1.0f / l)) : TriV3{0.0f, 0.0f, -1.0f};
}

void compute_mesh_smooth_normals(bs::anatomy::ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t ia = m.indices[t], ib = m.indices[t + 1u], ic = m.indices[t + 2u];
    const TriV3 a{m.positions[ia * 3u], m.positions[ia * 3u + 1u], m.positions[ia * 3u + 2u]};
    const TriV3 b{m.positions[ib * 3u], m.positions[ib * 3u + 1u], m.positions[ib * 3u + 2u]};
    const TriV3 c{m.positions[ic * 3u], m.positions[ic * 3u + 1u], m.positions[ic * 3u + 2u]};
    const TriV3 fn = tv_cross(b - a, c - a);
    for (uint32_t idx : {ia, ib, ic}) {
      m.normals[idx * 3u] += fn.x;
      m.normals[idx * 3u + 1u] += fn.y;
      m.normals[idx * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const TriV3 n = tv_norm({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u] = n.x;
    m.normals[i * 3u + 1u] = n.y;
    m.normals[i * 3u + 2u] = n.z;
  }
}

/// Independent brute-force exact Voronoi closest-point signed distance against a triangulated mesh.
float exact_signed_distance_to_mesh(const std::array<float, 3>& p_arr, const bs::anatomy::ProceduralBoneMesh& m) noexcept {
  const TriV3 p{p_arr[0], p_arr[1], p_arr[2]};
  const size_t nv = m.positions.size() / 3u;
  float best_d2 = 1e30f;
  float best_sd = 1e9f;
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t ia = m.indices[t], ib = m.indices[t + 1u], ic = m.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const TriV3 a{m.positions[ia * 3u], m.positions[ia * 3u + 1u], m.positions[ia * 3u + 2u]};
    const TriV3 b{m.positions[ib * 3u], m.positions[ib * 3u + 1u], m.positions[ib * 3u + 2u]};
    const TriV3 c{m.positions[ic * 3u], m.positions[ic * 3u + 1u], m.positions[ic * 3u + 2u]};
    const TriV3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = tv_dot(ab, ap), d2 = tv_dot(ac, ap);
    TriV3 q{};
    float u = 1.0f, v = 0.0f, w = 0.0f;
    if (d1 <= 0.0f && d2 <= 0.0f) {
      q = a;
    } else {
      const TriV3 bp = p - b;
      const float d3 = tv_dot(ab, bp), d4 = tv_dot(ac, bp);
      if (d3 >= 0.0f && d4 <= d3) {
        q = b; u = 0.0f; v = 1.0f;
      } else {
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
          v = d1 / std::max(1e-12f, d1 - d3);
          u = 1.0f - v;
          q = a + ab * v;
        } else {
          const TriV3 cp = p - c;
          const float d5 = tv_dot(ab, cp), d6 = tv_dot(ac, cp);
          if (d6 >= 0.0f && d5 <= d6) {
            q = c; u = 0.0f; w = 1.0f;
          } else {
            const float vb = d5 * d2 - d1 * d6;
            if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
              w = d2 / std::max(1e-12f, d2 - d6);
              u = 1.0f - w;
              q = a + ac * w;
            } else {
              const float va = d3 * d6 - d5 * d4;
              if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
                u = 0.0f; v = 1.0f - w;
                q = b + (c - b) * w;
              } else {
                const float den = 1.0f / std::max(1e-12f, va + vb + vc);
                v = vb * den; w = vc * den; u = 1.0f - v - w;
                q = a + ab * v + ac * w;
              }
            }
          }
        }
      }
    }
    const TriV3 diff = p - q;
    const float dist2 = tv_dot(diff, diff);
    if (dist2 < best_d2) {
      best_d2 = dist2;
      const TriV3 na{m.normals[ia * 3u], m.normals[ia * 3u + 1u], m.normals[ia * 3u + 2u]};
      const TriV3 nb{m.normals[ib * 3u], m.normals[ib * 3u + 1u], m.normals[ib * 3u + 2u]};
      const TriV3 nc{m.normals[ic * 3u], m.normals[ic * 3u + 1u], m.normals[ic * 3u + 2u]};
      const TriV3 fn = tv_norm(tv_cross(ab, ac));
      const TriV3 ns = tv_norm(na * u + nb * v + nc * w);
      const TriV3 nuse = (u > 1e-4f && v > 1e-4f && w > 1e-4f) ? fn : ns;
      best_sd = tv_dot(diff, nuse);
    }
  }
  return best_sd;
}

/// Real triangulated Hannah-like head + neck + trapezius + shoulder + upper-back torso + racerback swimsuit
/// paired with high ponytail + rigid occipital/nape strands for strict zero-penetration testing.
bs::anatomy::ProceduralSkeleton make_real_body_ponytail_skeleton(size_t& out_tail_seg_begin, size_t& out_tail_segs) {
  bs::anatomy::ProceduralSkeleton skel{};
  const float hcx = 0.0f, hcy = 1.61f, hcz = 0.01f, hr = 0.088f;

  // 1. Triangulated watertight Skin_HeadFace with lower neck LBS transition (Cranium -> Cervical).
  {
    bs::anatomy::ProceduralBoneMesh head{};
    head.name = "Skin_HeadFace";
    constexpr int kR = 16, kS = 24;
    for (int r = 0; r <= kR; ++r) {
      const float th = kPi * static_cast<float>(r) / static_cast<float>(kR);
      for (int s = 0; s < kS; ++s) {
        const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float px = hcx + std::sin(th) * std::sin(ph) * hr;
        const float py = hcy + std::cos(th) * (hr * 1.12f);
        const float pz = hcz + std::sin(th) * std::cos(ph) * (hr * 1.04f);
        head.positions.insert(head.positions.end(), {px, py, pz});
        head.vertex_joint_id.push_back(4u);
        head.vertex_joint_id_b.push_back(3u);
        head.vertex_joint_w_a.push_back(py < 1.535f ? 0.55f : 1.0f);
      }
    }
    for (int r = 0; r < kR; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a = static_cast<uint32_t>(r * kS + s), b = static_cast<uint32_t>(r * kS + sn);
        const uint32_t c = static_cast<uint32_t>((r + 1) * kS + s), d = static_cast<uint32_t>((r + 1) * kS + sn);
        if (r > 0) head.indices.insert(head.indices.end(), {a, c, b});
        if (r + 1 < kR) head.indices.insert(head.indices.end(), {b, c, d});
      }
    }
    compute_mesh_smooth_normals(head);
    skel.parts.push_back(std::move(head));
  }

  // 2. Watertight closed Skin_IntegumentTorso (neck base, posterior trapezius slope, shoulders & scapular back
  //    extending 40 mm further back than the legacy analytical capsules!).
  bs::anatomy::ProceduralBoneMesh torso{};
  torso.name = "Skin_IntegumentTorso";
  {
    struct Slice { float y, rx, z_back, z_front; uint8_t ja, jb; float wa; };
    const std::vector<Slice> slices = {
        {1.515f, 0.056f, -0.068f, 0.050f, 3u, 4u, 0.72f},
        {1.475f, 0.060f, -0.074f, 0.054f, 3u, 2u, 0.85f},
        {1.435f, 0.088f, -0.094f, 0.066f, 3u, 2u, 0.50f},
        {1.395f, 0.145f, -0.116f, 0.082f, 2u, 3u, 0.78f},
        {1.355f, 0.185f, -0.128f, 0.094f, 2u, 2u, 1.00f},
        {1.300f, 0.172f, -0.134f, 0.104f, 2u, 2u, 1.00f},
        {1.235f, 0.150f, -0.130f, 0.108f, 2u, 2u, 1.00f},
        {1.165f, 0.134f, -0.118f, 0.098f, 2u, 1u, 0.80f},
        {1.095f, 0.126f, -0.108f, 0.090f, 1u, 2u, 0.60f},
    };
    constexpr int kS = 32;
    const size_t nr = slices.size();
    for (const auto& sl : slices) {
      const float zc = 0.5f * (sl.z_front + sl.z_back);
      const float rz = 0.5f * (sl.z_front - sl.z_back);
      for (int s = 0; s < kS; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        torso.positions.insert(torso.positions.end(), {std::sin(ang) * sl.rx, sl.y, zc + std::cos(ang) * rz});
        torso.vertex_joint_id.push_back(sl.ja);
        torso.vertex_joint_id_b.push_back(sl.jb);
        torso.vertex_joint_w_a.push_back(sl.wa);
      }
    }
    const uint32_t top_c = static_cast<uint32_t>(torso.positions.size() / 3u);
    torso.positions.insert(torso.positions.end(), {0.0f, slices.front().y, 0.5f * (slices.front().z_front + slices.front().z_back)});
    torso.vertex_joint_id.push_back(slices.front().ja);
    torso.vertex_joint_id_b.push_back(slices.front().jb);
    torso.vertex_joint_w_a.push_back(slices.front().wa);
    const uint32_t bot_c = static_cast<uint32_t>(torso.positions.size() / 3u);
    torso.positions.insert(torso.positions.end(), {0.0f, slices.back().y, 0.5f * (slices.back().z_front + slices.back().z_back)});
    torso.vertex_joint_id.push_back(slices.back().ja);
    torso.vertex_joint_id_b.push_back(slices.back().jb);
    torso.vertex_joint_w_a.push_back(slices.back().wa);
    for (size_t r = 0u; r + 1u < nr; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a = static_cast<uint32_t>(r * kS + s), b = static_cast<uint32_t>(r * kS + sn);
        const uint32_t c = static_cast<uint32_t>((r + 1u) * kS + s), d = static_cast<uint32_t>((r + 1u) * kS + sn);
        torso.indices.insert(torso.indices.end(), {a, c, b, b, c, d});
      }
    }
    for (int s = 0; s < kS; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
      torso.indices.insert(torso.indices.end(), {top_c, static_cast<uint32_t>(s), sn});
      const uint32_t br = static_cast<uint32_t>((nr - 1u) * kS);
      torso.indices.insert(torso.indices.end(), {bot_c, br + sn, br + static_cast<uint32_t>(s)});
    }
    compute_mesh_smooth_normals(torso);
  }

  // 3. Overlying Clothing_BaseLayer (racerback swimsuit shell 2.5 mm outside Skin_IntegumentTorso).
  bs::anatomy::ProceduralBoneMesh cloth = torso;
  cloth.name = "Clothing_BaseLayer";
  for (size_t i = 0u; i < cloth.positions.size(); ++i) cloth.positions[i] += cloth.normals[i] * 0.0025f;
  skel.parts.push_back(std::move(torso));
  skel.parts.push_back(std::move(cloth));

  // 4. Hair_Scalp: elastic tie ring + rigid occipital/nape hairline strands + 48 cascading ponytail strands.
  bs::anatomy::ProceduralBoneMesh scalp{};
  scalp.name = "Hair_Scalp";
  scalp.material = bs::anatomy::BoneMaterialKind::HairStrand;
  const std::array<float, 3> tc{hcx, hcy + 0.056f, hcz - 0.086f};
  for (int i = 0; i < 32; ++i) {
    const float a = 2.0f * kPi * static_cast<float>(i) / 32.0f;
    scalp.positions.insert(scalp.positions.end(), {tc[0] + std::cos(a) * 0.016f, tc[1] + std::sin(a) * 0.016f, tc[2]});
    scalp.normals.insert(scalp.normals.end(), {std::cos(a), std::sin(a), -1.0f});
    scalp.vertex_material.push_back(static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearLeather));
    scalp.vertex_joint_id.push_back(4u);
  }
  // Rigid short occipital/nape strands near posterior neck boundary to verify zero neck-twist clipping.
  for (int i = 0; i < 16; ++i) {
    const float x_off = -0.036f + 0.072f * (static_cast<float>(i) / 15.0f);
    std::vector<std::array<float, 3>> pts(4u);
    for (size_t k = 0u; k < 4u; ++k) {
      const float u = static_cast<float>(k) / 3.0f;
      pts[k] = {x_off, 1.525f - 0.030f * u, -0.074f - 0.002f * u};
    }
    append_polyline_curve(scalp, pts, 0.000042f, 0.000028f);
  }
  out_tail_seg_begin = scalp.hair_curves.size();
  out_tail_segs = 16u;
  for (int i = 0; i < 48; ++i) {
    const float ang = static_cast<float>(i) * (2.0f * kPi / 48.0f);
    const float ring_r = (i < 16) ? 0.005f : 0.014f;
    std::vector<std::array<float, 3>> pts(out_tail_segs + 1u);
    for (size_t k = 0u; k <= out_tail_segs; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(out_tail_segs);
      const float arch = 0.028f * std::sin(std::min(1.0f, u * 1.3f) * kPi) * (1.0f - 0.45f * u);
      const float belly = std::sin(u * kPi * 0.85f);
      pts[k] = {tc[0] + std::cos(ang) * (ring_r + 0.018f * belly),
                tc[1] + std::sin(ang) * ring_r - 0.31f * u + arch,
                tc[2] - 0.052f * std::pow(u, 0.48f) - 0.012f * u + std::sin(ang) * 0.012f * belly};
    }
    append_polyline_curve(scalp, pts, 0.000054f, 0.000036f);
  }
  skel.parts.push_back(std::move(scalp));
  return skel;
}

uint64_t fnv1a_float(uint64_t h, float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  if (bits == 0x80000000u) bits = 0u;  // Normalize -0.0f
  for (int i = 0; i < 4; ++i) {
    h ^= static_cast<uint64_t>((bits >> (i * 8)) & 0xFFu);
    h *= 1099511628211ull;
  }
  return h;
}

/// Runs a deterministic multi-frame ponytail + waves parity workload and returns bit-exact FNV-1a hash + sample tip.
uint64_t run_parity_workload(std::array<float, 3>& out_tip) {
  const auto rig = make_synthetic_rig();
  PonytailMeta pmeta{};
  const auto rest = make_ponytail_skeleton(pmeta);
  bs::BodyGenome genome{};
  genome.sex = bs::BiologicalSex::Female;
  genome.age_years = 24.0;
  genome.height_m = 1.70;

  bs::physics::HairDynamicAnimator anim;
  require(anim.initialize(rest, rig, genome), "parity init");

  bs::anatomy::ProceduralSkeleton frame;
  bs::physics::HairPhysicsParams hp{};
  constexpr int kFrames = 24;
  constexpr float kDur = 3.0f;
  constexpr float kDt = 1.0f / 24.0f;
  for (int f = 0; f < kFrames; ++f) {
    const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) * kDt;
    const float t1 = static_cast<float>(f) * kDt;
    (void)anim.step_and_pose_frame(frame, t0, t1, kDur, bs::physics::HairAnimClip::CombinedDemo, hp, 6, false);
  }

  uint64_t h = 14695981039346656037ull;
  const auto& curves = frame.parts[1].hair_curves;
  for (const auto& c : curves) {
    h = fnv1a_float(h, c.p0[0]);
    h = fnv1a_float(h, c.p0[1]);
    h = fnv1a_float(h, c.p0[2]);
    h = fnv1a_float(h, c.p1[0]);
    h = fnv1a_float(h, c.p1[1]);
    h = fnv1a_float(h, c.p1[2]);
  }
  out_tip = curves[pmeta.tail_first_seg + pmeta.tail_segs - 1u].p1;

  // Also hash live triangle-mesh collider workload to guarantee 1T == 8T parity with CSR spatial-hash active!
  size_t tbeg = 0u, tsegs = 16u;
  const auto body_rest = make_real_body_ponytail_skeleton(tbeg, tsegs);
  bs::physics::HairDynamicAnimator anim_mesh;
  require(anim_mesh.initialize(body_rest, rig, genome), "parity mesh init");
  for (int f = 0; f < 16; ++f) {
    const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) * kDt;
    const float t1 = static_cast<float>(f) * kDt;
    (void)anim_mesh.step_and_pose_frame(frame, t0, t1, 2.5f, bs::physics::HairAnimClip::HeadShake, hp, 6, false);
  }
  for (const auto& c : frame.parts[3].hair_curves) {
    h = fnv1a_float(h, c.p0[0]); h = fnv1a_float(h, c.p0[1]); h = fnv1a_float(h, c.p0[2]);
    h = fnv1a_float(h, c.p1[0]); h = fnv1a_float(h, c.p1[1]); h = fnv1a_float(h, c.p1[2]);
  }
  return h;
}

#if defined(__unix__) || defined(__APPLE__)
bool run_parity_child(const char* exe_path, const char* num_threads_str, uint64_t& out_hash, std::array<float, 3>& out_tip) {
  int pipefd[2]{-1, -1};
  if (pipe(pipefd) != 0) return false;
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    return false;
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    close(pipefd[1]);
    setenv("BS_NUM_THREADS", num_threads_str, 1);
    char arg0[] = "hair_dynamic_animator_test";
    char arg1[] = "--parity-worker";
    char* argv_c[] = {arg0, arg1, nullptr};
    execv(exe_path, argv_c);
    _exit(127);
  }
  close(pipefd[1]);
  std::string buf;
  char tmp[256];
  for (;;) {
    const ssize_t n = read(pipefd[0], tmp, sizeof(tmp));
    if (n <= 0) break;
    buf.append(tmp, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return false;
  unsigned long long parsed_h = 0ull;
  float tx = 0.0f, ty = 0.0f, tz = 0.0f;
  if (std::sscanf(buf.c_str(), "PARITY %llx %f %f %f", &parsed_h, &tx, &ty, &tz) != 4) return false;
  out_hash = static_cast<uint64_t>(parsed_h);
  out_tip = {tx, ty, tz};
  return true;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--parity-worker") == 0) {
    std::array<float, 3> tip{};
    const uint64_t h = run_parity_workload(tip);
    std::printf("PARITY %016llx %.9f %.9f %.9f\n",
                static_cast<unsigned long long>(h), tip[0], tip[1], tip[2]);
    return 0;
  }

  std::printf("=== Body Simulator Unit Test: Studio-Grade Dynamic Hair Animator ===\n");

  // 0. 1T vs 8T multi-threaded bit-exact parity (spawned before worker pool initializes).
#if defined(__unix__) || defined(__APPLE__)
  if (argc >= 1 && argv[0] && argv[0][0] != '\0') {
    uint64_t h1 = 0ull, h8 = 0ull;
    std::array<float, 3> t1{}, t8{};
    const bool ok1 = run_parity_child(argv[0], "1", h1, t1);
    const bool ok8 = run_parity_child(argv[0], "8", h8, t8);
    require(ok1 && ok8, "1T vs 8T parity subprocess execution");
    const float diff_mm = dist3(t1, t8) * 1000.0f;
    std::printf("[parity] 1T=%016llx | 8T=%016llx | tip_diff=%.6f mm\n",
                static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h8), diff_mm);
    require(h1 == h8 && diff_mm < 1e-4f, "exact 1T vs 8T multi-threaded bit-parity");
  }
#endif

  // 1. All clip tokens parse and evaluate finite smooth C2 trajectories.
  const char* clips[] = {"head_shake", "head_nod", "hair_flip", "wind_gust", "torso_turn", "demo"};
  for (const char* tok : clips) {
    bs::physics::HairAnimClip c{};
    require(bs::physics::parse_hair_anim_clip(tok, c), "clip token parse");
    for (int i = 0; i <= 30; ++i) {
      const auto p = bs::physics::evaluate_hair_anim_pose(c, static_cast<float>(i) * 0.1f, 3.0f);
      for (const auto& e : p.joint_euler_deg) {
        require(std::isfinite(e[0]) && std::isfinite(e[1]) && std::isfinite(e[2]), "finite joint euler");
      }
      require(std::isfinite(p.extra_wind_mps[0]) && std::isfinite(p.extra_wind_mps[1]) &&
                  std::isfinite(p.extra_wind_mps[2]),
              "finite wind");
    }
  }

  const auto rig = make_synthetic_rig();
  bs::BodyGenome genome{};
  genome.sex = bs::BiologicalSex::Female;
  genome.age_years = 24.0;
  genome.height_m = 1.70;
  bs::physics::HairPhysicsParams hp{};

  // 2. Full 3.0 s `demo` on Hannah-like Ponytail: heavy-mass bounded lag (55..115 mm), calm tip velocity
  //    (<= 0.75 m/s, zero whip), zero torso/neck penetration (< 0.5 mm), scalp-to-tie adherence (< 3 mm),
  //    delicate wisp deflection bound (<= 24 mm), inextensibility (< 0.5%), zero NaNs, and GL prism rebuild.
  {
    PonytailMeta pmeta{};
    const auto rest = make_ponytail_skeleton(pmeta);
    bs::physics::HairDynamicAnimator anim;
    require(anim.initialize(rest, rig, genome, hp), "ponytail initialize");
    require(anim.ponytail_guide_count() == 42u, "36 split + 6 continuous ponytail guides");
    require(anim.wisp_guide_count() == 8u, "8 face-framing wisp guides");

    bs::anatomy::ProceduralSkeleton frame;
    float peak_tail_lag_mm = 0.0f;
    float peak_tail_vel_mps = 0.0f;
    float max_torso_pen_mm = 0.0f;
    float max_scalp_drift_mm = 0.0f;
    float max_wisp_lag_mm = 0.0f;
    float max_strain_pct = 0.0f;

    // Reference neck & upper-torso anatomical collider capsules matching HairDynamicAnimator.
    const float hs = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.78, 1.25));
    const float bmi = static_cast<float>(std::clamp(
        18.0 + (genome.metabolic.body_fat_fraction - 0.14) * 38.0 +
            (genome.metabolic.skeletal_muscle_mass_index - 7.5) * 0.9, 16.5, 36.0));
    const float soft_sc = std::clamp(0.92f + (bmi - 20.0f) * 0.015f, 0.86f, 1.22f);
    const auto& p_cv = rig.joints[static_cast<size_t>(bs::anatomy::RigJointId::Cervical)].pivot;
    const auto& p_cr = rig.joints[static_cast<size_t>(bs::anatomy::RigJointId::Cranium)].pivot;
    const std::array<float, 3> neck_bot{p_cv[0], p_cv[1] - 0.020f * hs, p_cv[2] + 0.008f * hs};
    const std::array<float, 3> neck_top{p_cr[0], p_cr[1] - 0.018f * hs, p_cr[2] + 0.006f * hs};
    const float ty_top = neck_bot[1] - 0.068f * hs;
    const float ty_mid = neck_bot[1] - 0.195f * hs;
    const float tz = neck_bot[2] - 0.008f * hs;
    struct RefCap { std::array<float, 3> a, b; float r; uint8_t ja, jb; };
    const std::array<RefCap, 4> torso_caps{{
        {neck_bot, neck_top, 0.054f * hs * soft_sc, 3u, 4u},
        {{-0.068f * hs, ty_top, tz + 0.014f * hs}, {0.068f * hs, ty_top, tz + 0.014f * hs}, 0.088f * hs * soft_sc, 2u, 2u},
        {{-0.062f * hs, ty_mid, tz + 0.006f * hs}, {0.062f * hs, ty_mid, tz + 0.006f * hs}, 0.098f * hs * soft_sc, 2u, 2u},
        {{-0.066f * hs, ty_top - 0.025f * hs, tz - 0.040f * hs}, {0.066f * hs, ty_top - 0.025f * hs, tz - 0.040f * hs}, 0.074f * hs * soft_sc, 2u, 2u},
    }};
    auto xf_pt = [](const std::array<float, 16>& m, const std::array<float, 3>& p) -> std::array<float, 3> {
      return {m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
              m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
              m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]};
    };

    constexpr int kFrames = 72;
    constexpr float kFps = 24.0f;
    constexpr float kDur = static_cast<float>(kFrames - 1) / kFps;
    for (int f = 0; f < kFrames; ++f) {
      const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) / kFps;
      const float t1 = static_cast<float>(f) / kFps;
      const bool do_gl = (f == 18 || f == 44 || f == 71);
      const auto st = anim.step_and_pose_frame(
          frame, t0, t1, kDur, bs::physics::HairAnimClip::CombinedDemo, hp, 6, do_gl);
      max_strain_pct = std::max(max_strain_pct, st.max_length_strain_pct);
      max_scalp_drift_mm = std::max(max_scalp_drift_mm, st.max_scalp_bound_drift_mm);
      peak_tail_lag_mm = std::max(peak_tail_lag_mm, st.max_tip_lag_mm);

      // Verify scalp-to-tie segments & continuous proximal segments strictly adhere (< 3 mm) and calm heavy-mass speed.
      const auto& curves = frame.parts[1].hair_curves;
      const auto& gstates = anim.guide_states();
      for (size_t g = 0u; g < gstates.size(); ++g) {
        const float tip_lag = dist3(gstates[g].pos.back(), gstates[g].rest_pos.back()) * 1000.0f;
        if (g >= anim.ponytail_guide_count()) {
          max_wisp_lag_mm = std::max(max_wisp_lag_mm, tip_lag);
        } else {
          const auto& v = gstates[g].vel.back();
          peak_tail_vel_mps = std::max(peak_tail_vel_mps, std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        }
      }
      // Verify zero penetration into posed neck & upper-torso anatomical collider capsules.
      const auto pose_cur = bs::physics::evaluate_hair_anim_pose(bs::physics::HairAnimClip::CombinedDemo, t1, kDur);
      std::array<std::array<float, 16>, bs::anatomy::kRigJointCount> jmats{};
      bs::physics::Spine24Solution sp_sol{};
      bs::physics::compute_full_rig_and_spine_matrices(
          rig, pose_cur.joint_euler_deg, pose_cur.root_rot_deg, {0.0f, 0.0f, 0.0f}, jmats, sp_sol, &genome);
      for (const auto& cap : torso_caps) {
        const auto a = xf_pt(jmats[cap.ja], cap.a);
        const auto b = xf_pt(jmats[cap.jb], cap.b);
        const float abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
        const float ab2 = abx * abx + aby * aby + abz * abz;
        for (const auto& seg : curves) {
          const float px = seg.p1[0], py = seg.p1[1], pz = seg.p1[2];
          const float t = (ab2 > 1e-8f)
                              ? std::clamp(((px - a[0]) * abx + (py - a[1]) * aby + (pz - a[2]) * abz) / ab2, 0.0f, 1.0f)
                              : 0.0f;
          const float cx = a[0] + abx * t, cy = a[1] + aby * t, cz = a[2] + abz * t;
          const float d = std::sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy) + (pz - cz) * (pz - cz));
          if (d < cap.r) max_torso_pen_mm = std::max(max_torso_pen_mm, (cap.r - d) * 1000.0f);
        }
      }
      for (const auto& seg : curves) {
        require(std::isfinite(seg.p0[0]) && std::isfinite(seg.p0[1]) && std::isfinite(seg.p0[2]), "finite ponytail p0");
        require(std::isfinite(seg.p1[0]) && std::isfinite(seg.p1[1]) && std::isfinite(seg.p1[2]), "finite ponytail p1");
      }
      if (do_gl) {
        require(!frame.parts[1].positions.empty() && !frame.parts[1].indices.empty(), "GL prism mesh rebuilt");
        for (float v : frame.parts[1].positions) require(std::isfinite(v), "finite GL prism vertex");
      }
    }
    std::printf("[ponytail demo] peak_lag=%.1f mm | peak_v=%.2f m/s | torso_pen=%.3f mm | wisp_max=%.1f mm | scalp_drift=%.3f mm | strain=%.3f%%\n",
                peak_tail_lag_mm, peak_tail_vel_mps, max_torso_pen_mm, max_wisp_lag_mm, max_scalp_drift_mm, max_strain_pct);
    require(peak_tail_lag_mm >= 55.0f && peak_tail_lag_mm <= 115.0f, "ponytail peak lag within heavy-mass sweet spot 55..115 mm");
    require(peak_tail_vel_mps <= 0.75f, "ponytail heavy-mass tip speed <= 0.75 m/s (calm, zero whip)");
    require(max_torso_pen_mm < 0.5f, "ponytail zero torso/neck capsule penetration (< 0.5 mm)");
    require(max_wisp_lag_mm <= 24.0f, "face-framing wisp deflection <= 24 mm");
    require(max_scalp_drift_mm < 3.0f, "scalp-to-tie bound drift < 3 mm");
    require(max_strain_pct < 0.5f, "ponytail inextensibility strain < 0.5%");
  }

  // 3. Full 3.0 s `demo` on Kira-like Loose Waves: realistic bounded lag (50..220 mm), zero explosion,
  //    inextensibility (< 0.5%), and facial keep-out clarity.
  {
    const auto rest = make_loose_waves_skeleton();
    bs::physics::HairDynamicAnimator anim;
    require(anim.initialize(rest, rig, genome, hp), "loose waves initialize");
    require(anim.loose_guide_count() == 64u, "64 loose wave guides");

    bs::anatomy::ProceduralSkeleton frame;
    float peak_wave_lag_mm = 0.0f;
    float max_strain_pct = 0.0f;
    size_t face_blind_nodes = 0u;
    constexpr int kFrames = 72;
    constexpr float kFps = 24.0f;
    constexpr float kDur = static_cast<float>(kFrames - 1) / kFps;
    for (int f = 0; f < kFrames; ++f) {
      const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) / kFps;
      const float t1 = static_cast<float>(f) / kFps;
      const auto st = anim.step_and_pose_frame(
          frame, t0, t1, kDur, bs::physics::HairAnimClip::CombinedDemo, hp, 6, false);
      peak_wave_lag_mm = std::max(peak_wave_lag_mm, st.max_tip_lag_mm);
      max_strain_pct = std::max(max_strain_pct, st.max_length_strain_pct);
      for (const auto& seg : frame.parts[1].hair_curves) {
        require(std::isfinite(seg.p0[0]) && std::isfinite(seg.p1[2]), "finite loose wave curve");
      }
      // Check anterior facial eye/nose corridor clarity in true posed head-local coordinates.
      const auto pose_cur = bs::physics::evaluate_hair_anim_pose(bs::physics::HairAnimClip::CombinedDemo, t1, kDur);
      std::array<std::array<float, 16>, bs::anatomy::kRigJointCount> jmats{};
      bs::physics::Spine24Solution sp_sol{};
      bs::physics::compute_full_rig_and_spine_matrices(
          rig, pose_cur.joint_euler_deg, pose_cur.root_rot_deg, {0.0f, 0.0f, 0.0f}, jmats, sp_sol, &genome);
      const auto& mh = jmats[static_cast<size_t>(bs::anatomy::RigJointId::Cranium)];
      const std::array<float, 3> hc_rest{0.0f, 1.61f, 0.01f};
      const std::array<float, 3> hc_w{
          mh[0] * hc_rest[0] + mh[4] * hc_rest[1] + mh[8] * hc_rest[2] + mh[12],
          mh[1] * hc_rest[0] + mh[5] * hc_rest[1] + mh[9] * hc_rest[2] + mh[13],
          mh[2] * hc_rest[0] + mh[6] * hc_rest[1] + mh[10] * hc_rest[2] + mh[14],
      };
      for (const auto& g : anim.guide_states()) {
        for (size_t j = 2u; j < g.pos.size(); ++j) {
          const float wx = g.pos[j][0] - hc_w[0];
          const float wy = g.pos[j][1] - hc_w[1];
          const float wz = g.pos[j][2] - hc_w[2];
          // R_head^T * (p - hc_w): +X left cheek, +Y up, +Z straight out of nose/eyes.
          const float lx = mh[0] * wx + mh[1] * wy + mh[2] * wz;
          const float ly = mh[4] * wx + mh[5] * wy + mh[6] * wz;
          const float lz = mh[8] * wx + mh[9] * wy + mh[10] * wz;
          if (std::fabs(lx) < 0.032f && ly > -0.045f && ly < 0.035f && lz > 0.065f && lz < 0.105f) {
            ++face_blind_nodes;
          }
        }
      }
    }
    std::printf("[loose waves demo] peak_lag=%.1f mm | strain=%.3f%% | face_core_hits=%zu\n",
                peak_wave_lag_mm, max_strain_pct, face_blind_nodes);
    require(peak_wave_lag_mm >= 50.0f && peak_wave_lag_mm <= 220.0f, "loose waves peak lag within 50..220 mm");
    require(max_strain_pct < 0.5f, "loose waves inextensibility strain < 0.5%");
    require(face_blind_nodes == 0u, "facial keep-out keeps eye/nose corridor clear during demo turns");
  }

  // 4. Post-stop inertia carry (>= 20 mm) & S-wave tip-lags-midshaft phase delay!
  {
    PonytailMeta pmeta{};
    const auto rest = make_ponytail_skeleton(pmeta);
    bs::physics::HairDynamicAnimator anim;
    require(anim.initialize(rest, rig, genome, hp), "inertia/S-wave init");

    bs::anatomy::ProceduralSkeleton frame;
    bs::physics::HairAnimPoseSample prev_p{};
    constexpr float kDt = 1.0f / 24.0f;

    // Rapid turn 0 -> +52 deg over 0.25 s (frames 0..5), then abrupt STOP held for 0.50 s (frames 6..17).
    float peak_mid_x_t = 0.0f;
    float peak_tip_x_t = 0.0f;
    float max_mid_dev = -1.0f;
    float max_tip_dev = -1.0f;
    std::array<float, 3> tip_at_stop{};
    float max_post_stop_carry_mm = 0.0f;
    float max_strain_pct = 0.0f;

    for (int f = 0; f < 18; ++f) {
      bs::physics::HairAnimPoseSample curr_p{};
      const float yaw = (f < 6) ? (52.0f * static_cast<float>(f + 1) / 6.0f) : 52.0f;
      curr_p.joint_euler_deg[3][1] = yaw * 0.45f;
      curr_p.joint_euler_deg[4][1] = yaw * 0.55f;
      const auto st = anim.step_and_pose_custom(frame, prev_p, curr_p, kDt, static_cast<float>(f) * kDt, hp, 6);
      max_strain_pct = std::max(max_strain_pct, st.max_length_strain_pct);
      prev_p = curr_p;

      // Measure mean ponytail midshaft vs tip lateral lag relative to rotated rest frame.
      const auto& gs = anim.guide_states();
      double mid_dev_sum = 0.0;
      double tip_dev_sum = 0.0;
      const size_t n_tail = anim.ponytail_guide_count();
      for (size_t g = 0u; g < n_tail; ++g) {
        const size_t n = gs[g].pos.size();
        const size_t mid_i = n / 2u;
        mid_dev_sum += static_cast<double>(dist3(gs[g].pos[mid_i], gs[g].rest_pos[mid_i]));
        tip_dev_sum += static_cast<double>(dist3(gs[g].pos.back(), gs[g].rest_pos.back()));
      }
      const float mean_mid = static_cast<float>(mid_dev_sum / static_cast<double>(n_tail)) * 1000.0f;
      const float mean_tip = static_cast<float>(tip_dev_sum / static_cast<double>(n_tail)) * 1000.0f;
      const float t_now = static_cast<float>(f + 1) * kDt;
      if (mean_mid > max_mid_dev) {
        max_mid_dev = mean_mid;
        peak_mid_x_t = t_now;
      }
      if (mean_tip > max_tip_dev) {
        max_tip_dev = mean_tip;
        peak_tip_x_t = t_now;
      }

      const auto& tip_now = gs[6].pos.back();
      if (f == 5) {
        tip_at_stop = tip_now;
      } else if (f > 5) {
        max_post_stop_carry_mm = std::max(max_post_stop_carry_mm, dist3(tip_now, tip_at_stop) * 1000.0f);
      }
    }
    std::printf("[inertia/S-wave] post_stop_carry=%.1f mm | peak_mid=%.1f mm @ %.3fs | peak_tip=%.1f mm @ %.3fs | strain=%.3f%%\n",
                max_post_stop_carry_mm, max_mid_dev, peak_mid_x_t, max_tip_dev, peak_tip_x_t, max_strain_pct);
    require(max_post_stop_carry_mm >= 20.0f, "post-stop inertia carry >= 20 mm");
    require(peak_tip_x_t > peak_mid_x_t, "S-wave tip-lags-midshaft phase delay");
    require(max_strain_pct < 0.5f, "rapid turn inextensibility strain < 0.5%");
  }

  // 5. Intra-clump neighbor coherence A/B test: cohesion ON must yield significantly tighter
  //    neighbor tip spacing & velocity correlation than cohesion OFF!
  {
    const auto rest = make_loose_waves_skeleton();
    auto run_cohesion_case = [&](bool enable_coh, float& out_spread_mm, float& out_vel_diff_mps) {
      bs::physics::HairDynamicAnimator anim;
      anim.set_clump_cohesion_enabled(enable_coh);
      require(anim.initialize(rest, rig, genome, hp), "cohesion test init");

      bs::anatomy::ProceduralSkeleton frame;
      bs::physics::HairPhysicsParams p_ab = hp;
      p_ab.wind_mps = {2.4f, 0.2f, -0.8f};
      p_ab.turbulence_01 = 0.45f;

      // Inject controlled per-guide velocity perturbations midway to measure clump restoring coherence!
      constexpr int kFrames = 24;
      constexpr float kDt = 1.0f / 24.0f;
      double spread_acc = 0.0;
      double vel_diff_acc = 0.0;
      int samples = 0;

      for (int f = 0; f < kFrames; ++f) {
        const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) * kDt;
        const float t1 = static_cast<float>(f) * kDt;
        // Alternate wind burst direction on every other frame to excite differential lock scatter.
        p_ab.wind_mps[0] = (f < 12) ? 2.8f : -2.6f;
        const auto st = anim.step_and_pose_frame(
            frame, t0, t1, 2.0f, bs::physics::HairAnimClip::HeadShake, p_ab, 6, false);
        if (f >= 8) {
          spread_acc += static_cast<double>(st.mean_clump_spread_mm);
          const auto& gs = anim.guide_states();
          double vd_sum = 0.0;
          size_t vd_cnt = 0u;
          for (size_t g = 0u; g + 1u < gs.size(); ++g) {
            if (dist3(gs[g].rest_pos.front(), gs[g + 1u].rest_pos.front()) < 0.030f) {
              vd_sum += static_cast<double>(dist3(gs[g].vel.back(), gs[g + 1u].vel.back()));
              ++vd_cnt;
            }
          }
          if (vd_cnt > 0u) vel_diff_acc += vd_sum / static_cast<double>(vd_cnt);
          ++samples;
        }
      }
      out_spread_mm = static_cast<float>(spread_acc / static_cast<double>(std::max(1, samples)));
      out_vel_diff_mps = static_cast<float>(vel_diff_acc / static_cast<double>(std::max(1, samples)));
    };

    float spread_on = 0.0f, vdiff_on = 0.0f;
    float spread_off = 0.0f, vdiff_off = 0.0f;
    run_cohesion_case(true, spread_on, vdiff_on);
    run_cohesion_case(false, spread_off, vdiff_off);
    std::printf("[clump cohesion A/B] ON: spread=%.2f mm, vdiff=%.4f m/s | OFF: spread=%.2f mm, vdiff=%.4f m/s\n",
                spread_on, vdiff_on, spread_off, vdiff_off);
    require(spread_on < spread_off * 0.85f, "clump cohesion significantly tightens neighbor spacing");
    require(vdiff_on < vdiff_off * 0.85f, "clump cohesion significantly tightens neighbor tip velocity correlation");
  }

  // 6. Strict real posed triangle-mesh zero-penetration test across ALL 60 frames of `head_shake`
  //    (real watertight Skin_HeadFace + Skin_IntegumentTorso neck/trapezius/shoulders/back +
  //    Clothing_BaseLayer racerback swimsuit + smooth C1 elastic-exit curvature + +/-45 deg nape check).
  {
    size_t tail_seg_begin = 0u, tail_segs = 16u;
    const auto rest = make_real_body_ponytail_skeleton(tail_seg_begin, tail_segs);
    bs::BodyGenome h_genome = genome;
    h_genome.age_years = 22.0;
    h_genome.height_m = 1.68;

    bs::physics::HairDynamicAnimator anim;
    require(anim.initialize(rest, rig, h_genome, hp), "real-body ponytail init");
    require(anim.ponytail_guide_count() == 48u, "48 ponytail guides with real body mesh");

    bs::anatomy::ProceduralSkeleton frame;
    constexpr int kFrames = 60;
    constexpr float kFps = 24.0f;
    constexpr float kDur = static_cast<float>(kFrames - 1) / kFps;

    size_t torso_pen_verts = 0u, torso_pen_mids = 0u;
    size_t cloth_pen_verts = 0u, cloth_pen_mids = 0u;
    size_t neck_pen_verts = 0u;
    float max_torso_pen_mm = 0.0f, max_cloth_pen_mm = 0.0f, max_neck_pen_mm = 0.0f;
    float min_torso_clr_mm = 1e9f, min_cloth_clr_mm = 1e9f;
    float max_exit_kink_deg = 0.0f;
    float peak_lag_mm = 0.0f, peak_vel_mps = 0.0f, max_strain_pct = 0.0f;

    for (int f = 0; f < kFrames; ++f) {
      const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) / kFps;
      const float t1 = static_cast<float>(f) / kFps;
      const bool do_gl = (f == 21 || f == 35 || f == 50);
      const auto st = anim.step_and_pose_frame(
          frame, t0, t1, kDur, bs::physics::HairAnimClip::HeadShake, hp, 6, do_gl);
      peak_lag_mm = std::max(peak_lag_mm, st.max_tip_lag_mm);
      max_strain_pct = std::max(max_strain_pct, st.max_length_strain_pct);

      const auto& f_head = frame.parts[0];
      const auto& f_torso = frame.parts[1];
      const auto& f_cloth = frame.parts[2];
      const auto& curves = frame.parts[3].hair_curves;

      for (const auto& g : anim.guide_states()) {
        const auto& v = g.vel.back();
        peak_vel_mps = std::max(peak_vel_mps, std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        if (g.pos.size() >= 2u && g.rest_pos.size() >= 2u) {
          const TriV3 d_live = tv_norm({g.pos[1][0] - g.pos[0][0], g.pos[1][1] - g.pos[0][1], g.pos[1][2] - g.pos[0][2]});
          const TriV3 d_rest = tv_norm({g.rest_pos[1][0] - g.rest_pos[0][0], g.rest_pos[1][1] - g.rest_pos[0][1], g.rest_pos[1][2] - g.rest_pos[0][2]});
          const float ang_deg = std::acos(std::clamp(tv_dot(d_live, d_rest), -1.0f, 1.0f)) * (180.0f / kPi);
          max_exit_kink_deg = std::max(max_exit_kink_deg, ang_deg);
        }
      }

      // Independent exact Voronoi triangle audit on every segment endpoint & sub-segment midpoint (0.25, 0.50, 0.75).
      for (size_t ci = 0u; ci < curves.size(); ++ci) {
        const auto& seg = curves[ci];
        const bool is_tail = (ci >= tail_seg_begin);
        const std::array<float, 3> p0 = seg.p0, p1 = seg.p1;
        require(std::isfinite(p0[0]) && std::isfinite(p1[2]), "finite real-body hair curve");

        const float sd_t1 = exact_signed_distance_to_mesh(p1, f_torso);
        if (sd_t1 < 0.0f) { ++torso_pen_verts; max_torso_pen_mm = std::max(max_torso_pen_mm, -sd_t1 * 1000.0f); }
        if (is_tail) min_torso_clr_mm = std::min(min_torso_clr_mm, sd_t1 * 1000.0f);

        const float sd_c1 = exact_signed_distance_to_mesh(p1, f_cloth);
        if (sd_c1 < 0.0f) { ++cloth_pen_verts; max_cloth_pen_mm = std::max(max_cloth_pen_mm, -sd_c1 * 1000.0f); }
        if (is_tail) min_cloth_clr_mm = std::min(min_cloth_clr_mm, sd_c1 * 1000.0f);

        if (p1[1] < 1.56f) {
          const float sd_n1 = exact_signed_distance_to_mesh(p1, f_head);
          if (sd_n1 < 0.0f) { ++neck_pen_verts; max_neck_pen_mm = std::max(max_neck_pen_mm, -sd_n1 * 1000.0f); }
        }

        const float mids[3] = {0.25f, 0.50f, 0.75f};
        for (float tm : mids) {
          const std::array<float, 3> pm{p0[0] + (p1[0] - p0[0]) * tm,
                                        p0[1] + (p1[1] - p0[1]) * tm,
                                        p0[2] + (p1[2] - p0[2]) * tm};
          const float sd_tm = exact_signed_distance_to_mesh(pm, f_torso);
          if (sd_tm < 0.0f) { ++torso_pen_mids; max_torso_pen_mm = std::max(max_torso_pen_mm, -sd_tm * 1000.0f); }
          const float sd_cm = exact_signed_distance_to_mesh(pm, f_cloth);
          if (sd_cm < 0.0f) { ++cloth_pen_mids; max_cloth_pen_mm = std::max(max_cloth_pen_mm, -sd_cm * 1000.0f); }
        }
      }
      if (do_gl) {
        require(!frame.parts[3].positions.empty() && !frame.parts[3].indices.empty(), "real-body GL prism rebuilt");
      }
    }

    // Also test extreme +/-45 deg head twist specifically for nape & ponytail-base neck clearance.
    for (float twist_deg : {45.0f, -45.0f}) {
      bs::physics::HairAnimPoseSample p0{}, p1{};
      p1.joint_euler_deg[3][1] = twist_deg * 0.46f;
      p1.joint_euler_deg[4][1] = twist_deg * 0.54f;
      (void)anim.step_and_pose_custom(frame, p0, p1, 1.0f / 24.0f, 2.6f, hp, 6, false);
      const auto& f_head = frame.parts[0];
      const auto& f_torso = frame.parts[1];
      const auto& f_cloth = frame.parts[2];
      for (const auto& seg : frame.parts[3].hair_curves) {
        const float sd_t = exact_signed_distance_to_mesh(seg.p1, f_torso);
        if (sd_t < 0.0f) { ++torso_pen_verts; max_torso_pen_mm = std::max(max_torso_pen_mm, -sd_t * 1000.0f); }
        const float sd_c = exact_signed_distance_to_mesh(seg.p1, f_cloth);
        if (sd_c < 0.0f) { ++cloth_pen_verts; max_cloth_pen_mm = std::max(max_cloth_pen_mm, -sd_c * 1000.0f); }
        if (seg.p1[1] < 1.56f) {
          const float sd_n = exact_signed_distance_to_mesh(seg.p1, f_head);
          if (sd_n < 0.0f) { ++neck_pen_verts; max_neck_pen_mm = std::max(max_neck_pen_mm, -sd_n * 1000.0f); }
        }
      }
    }

    std::printf(
        "[real-body head_shake 60f] torso_pen=%zu/%zu (%.3f mm, min_clr=%.2f mm) | "
        "cloth_pen=%zu/%zu (%.3f mm, min_clr=%.2f mm) | neck_pen=%zu (%.3f mm) | "
        "exit_kink=%.1f deg | peak_lag=%.1f mm | peak_v=%.2f m/s | strain=%.3f%%\n",
        torso_pen_verts, torso_pen_mids, max_torso_pen_mm, min_torso_clr_mm,
        cloth_pen_verts, cloth_pen_mids, max_cloth_pen_mm, min_cloth_clr_mm,
        neck_pen_verts, max_neck_pen_mm, max_exit_kink_deg, peak_lag_mm, peak_vel_mps, max_strain_pct);

    require(torso_pen_verts == 0u && torso_pen_mids == 0u && max_torso_pen_mm == 0.0f,
            "ZERO vertex & midpoint penetration against real posed Skin_IntegumentTorso across all 60 frames");
    require(cloth_pen_verts == 0u && cloth_pen_mids == 0u && max_cloth_pen_mm == 0.0f,
            "ZERO vertex & midpoint penetration against real posed Clothing_BaseLayer across all 60 frames");
    require(neck_pen_verts == 0u && max_neck_pen_mm == 0.0f,
            "ZERO nape/ponytail penetration into posed Skin_HeadFace neck across head_shake and +/-45 deg twist");
    require(min_cloth_clr_mm >= 3.5f && min_torso_clr_mm >= 4.0f,
            "Ponytail maintains >= 3.5 mm clearance above swimsuit and >= 4.0 mm above skin surface");
    require(max_exit_kink_deg <= 18.0f, "Smooth C1 elastic-exit curvature (<= 18 deg at hairband exit)");
    require(peak_lag_mm >= 45.0f && peak_lag_mm <= 125.0f, "Heavy-mass ponytail pendulum lag preserved on head_shake");
    require(peak_vel_mps <= 1.50f, "Head-shake coherent ponytail speed bounded (zero chaotic whip)");
    require(max_strain_pct < 0.5f, "Real-body draped ponytail inextensibility strain < 0.5%");

    // Verify CombinedDemo heavy-mass pendulum sweet spot & zero triangle penetration on the same real body mesh.
    bs::physics::HairDynamicAnimator anim_demo;
    require(anim_demo.initialize(rest, rig, h_genome, hp), "real-body demo init");
    float demo_lag_mm = 0.0f, demo_vel_mps = 0.0f, demo_max_pen_mm = 0.0f;
    size_t demo_pen_cnt = 0u;
    constexpr int kDemoFrames = 72;
    constexpr float kDemoDur = static_cast<float>(kDemoFrames - 1) / kFps;
    for (int f = 0; f < kDemoFrames; ++f) {
      const float t0 = (f == 0) ? 0.0f : static_cast<float>(f - 1) / kFps;
      const float t1 = static_cast<float>(f) / kFps;
      const auto st = anim_demo.step_and_pose_frame(
          frame, t0, t1, kDemoDur, bs::physics::HairAnimClip::CombinedDemo, hp, 6, false);
      demo_lag_mm = std::max(demo_lag_mm, st.max_tip_lag_mm);
      for (const auto& g : anim_demo.guide_states()) {
        const auto& v = g.vel.back();
        demo_vel_mps = std::max(demo_vel_mps, std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
      }
      const auto& f_torso = frame.parts[1];
      const auto& f_cloth = frame.parts[2];
      for (const auto& seg : frame.parts[3].hair_curves) {
        const float sdt = exact_signed_distance_to_mesh(seg.p1, f_torso);
        const float sdc = exact_signed_distance_to_mesh(seg.p1, f_cloth);
        if (sdt < 0.0f) { ++demo_pen_cnt; demo_max_pen_mm = std::max(demo_max_pen_mm, -sdt * 1000.0f); }
        if (sdc < 0.0f) { ++demo_pen_cnt; demo_max_pen_mm = std::max(demo_max_pen_mm, -sdc * 1000.0f); }
      }
    }
    std::printf("[real-body demo 72f] pen=%zu (%.3f mm) | peak_lag=%.1f mm | peak_v=%.2f m/s\n",
                demo_pen_cnt, demo_max_pen_mm, demo_lag_mm, demo_vel_mps);
    require(demo_pen_cnt == 0u && demo_max_pen_mm == 0.0f, "ZERO triangle penetration on real-body CombinedDemo");
    require(demo_lag_mm >= 45.0f && demo_lag_mm <= 95.0f, "Real-body demo peak lag in heavy-mass sweet spot");
    require(demo_vel_mps <= 0.65f, "Real-body demo calm tip velocity <= 0.65 m/s");
  }

  std::printf("[PASS] All Studio-Grade Dynamic Hair Animator checks passed!\n");
  return 0;
}
