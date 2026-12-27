// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Reusable oral-cavity mesh emitters: fascicle tubes, papillae and volume integrals.
 *
 * Verbatim slice of `src/anatomy/oral_tongue_system.cpp` (muscle fascicle tubes, sculpted papillae, closed-mesh volume).
 */
#include "anatomy/oral_tongue/oral_tongue_common.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace oral_detail {

/// Emits a smooth tapered 3D muscular fascicle tube with Bishop parallel transport & octahedral fiber tangents!
void emit_muscle_fascicle_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float rx_m,
    float ry_m,
    int sides,
    uint8_t mat_u8,
    uint8_t jid_a,
    uint8_t jid_b,
    float w_a,
    float end_taper,
    bool tendinous_ends){
  const size_t n = spine.size();
  if (n < 2u || sides < 4) return;

  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = norm3(d);
  }
  V3 ref_up = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i_base = dst.indices.size();

  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float belly = std::max(0.0f, std::sin(t * kPi));
    const float sc = end_taper + (1.0f - end_taper) * std::pow(belly, 0.55f);
    const uint8_t vmat = (tendinous_ends && (t < 0.14f || t > 0.86f))
                             ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon)
                             : mat_u8;
    const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(158 + 70.0f * belly), 120, 238));
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * rx_m * sc) + e2 * (sa * ry_m * sc);
      const V3 nrm = norm3(e1 * (ca / std::max(1e-4f, rx_m)) + e2 * (sa / std::max(1e-4f, ry_m)));
      push_oral_vert(dst, p, nrm, vmat, ao, jid_a, jid_b, w_a, tangs[i], static_cast<float>(s) / static_cast<float>(sides), t);
    }
  }
  // End caps for watertight solid muscle fibers
  const uint32_t cap0 = push_oral_vert(
      dst, spine[0], tangs[0] * -1.0f,
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[0], 0.5f, 0.0f);
  const uint32_t cap1 = push_oral_vert(
      dst, spine[n - 1u], tangs[n - 1u],
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[n - 1u], 0.5f, 1.0f);

  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t r0 = v_base + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = v_base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r1 + static_cast<uint32_t>(s), r1 + sn);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r1 + sn, r0 + sn);
    }
  }
  const uint32_t r_end = v_base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    push_tri(dst, cap0, v_base + sn, v_base + static_cast<uint32_t>(s));
    push_tri(dst, cap1, r_end + static_cast<uint32_t>(s), r_end + sn);
  }
  recompute_smooth_normals(dst, v_base, i_base);
}

/// Emits one sculpted 3D papilla dome + optional moat (`vallum` for circumvallate papillae!) directly on a surface frame.
void emit_papilla_dome(
    ProceduralBoneMesh& dst,
    const V3& base_p,
    const V3& surf_n,
    const V3& tang_u,
    float radius_m,
    float height_m,
    bool with_vallum_moat,
    uint8_t mat_u8,
    uint8_t ao_top,
    uint8_t jid_a,
    uint8_t jid_b,
    float w_a,
    float uv_u,
    float uv_v) {
  const V3 n = norm3(surf_n);
  const V3 e1 = norm3(tang_u - n * dot3(tang_u, n));
  const V3 e2 = norm3(cross3(n, e1));

  constexpr int kSeg = 10;
  constexpr int kRings = 4;  // 0..1 dome, +optional 2 moat/rim rings
  const int total_rings = with_vallum_moat ? (kRings + 2) : kRings;

  const uint32_t apex_v = push_oral_vert(
      dst, base_p + n * height_m, n, mat_u8, ao_top, jid_a, jid_b, w_a, n, uv_u, uv_v);
  std::vector<uint32_t> r_starts;
  r_starts.reserve(static_cast<size_t>(total_rings));

  for (int r = 1; r <= total_rings; ++r) {
    float rr = 0.0f;
    float hh = 0.0f;
    uint8_t r_ao = ao_top;
    if (r <= kRings) {
      const float fr = static_cast<float>(r) / static_cast<float>(kRings);
      // Slight mushroom-shaped top overhang (`papilla` dome) tapering into moat base!
      rr = radius_m * (0.28f + 0.72f * std::sin(fr * 0.5f * kPi));
      hh = height_m * std::cos(fr * 0.5f * kPi) - (with_vallum_moat && r == kRings ? height_m * 0.32f : 0.0f);
      r_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_top) - r * (with_vallum_moat ? 18 : 10), 115, 245));
    } else if (r == kRings + 1) {
      // Recessed circumvallate circular trench (`vallum` moat)
      rr = radius_m * 1.24f;
      hh = -height_m * 0.35f;
      r_ao = 112u;
    } else {
      // Raised outer annular vallum rim
      rr = radius_m * 1.56f;
      hh = height_m * 0.24f;
      r_ao = static_cast<uint8_t>(std::min(238, static_cast<int>(ao_top) - 6));
    }
    const uint32_t r0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    r_starts.push_back(r0);
    for (int s = 0; s < kSeg; ++s) {
      const float ph = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kSeg);
      const V3 rad = e1 * std::cos(ph) + e2 * std::sin(ph);
      const V3 p = base_p + rad * rr + n * hh;
      const V3 vn = norm3(n * 0.65f + rad * 0.35f);
      push_oral_vert(dst, p, vn, mat_u8, r_ao, jid_a, jid_b, w_a, n, uv_u, uv_v);
    }
  }
  const size_t i_base = dst.indices.size();
  for (int s = 0; s < kSeg; ++s) {
    push_tri(dst, apex_v, r_starts[0] + static_cast<uint32_t>(s), r_starts[0] + static_cast<uint32_t>((s + 1) % kSeg));
  }
  for (int r = 0; r + 1 < total_rings; ++r) {
    const uint32_t ra = r_starts[static_cast<size_t>(r)];
    const uint32_t rb = r_starts[static_cast<size_t>(r + 1)];
    for (int s = 0; s < kSeg; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSeg);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + static_cast<uint32_t>(s), rb + sn);
      push_tri(dst, ra + static_cast<uint32_t>(s), rb + sn, ra + sn);
    }
  }
  recompute_smooth_normals(dst, apex_v, i_base);
}

/// Computes exact signed closed-surface volume in cm^3 for a range of triangles using the divergence theorem.
float compute_mesh_volume_cm3(const ProceduralBoneMesh& m, size_t start_tri_idx, size_t end_tri_idx) noexcept {
  double vol_m3 = 0.0;
  const size_t nv = m.positions.size() / 3u;
  for (size_t ti = start_tri_idx; ti + 2u < end_tri_idx && ti + 2u < m.indices.size(); ti += 3u) {
    const uint32_t ia = m.indices[ti], ib = m.indices[ti + 1u], ic = m.indices[ti + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const double ax = m.positions[ia * 3u], ay = m.positions[ia * 3u + 1u], az = m.positions[ia * 3u + 2u];
    const double bx = m.positions[ib * 3u], by = m.positions[ib * 3u + 1u], bz = m.positions[ib * 3u + 2u];
    const double cx = m.positions[ic * 3u], cy = m.positions[ic * 3u + 1u], cz = m.positions[ic * 3u + 2u];
    const double cross_x = by * cz - bz * cy;
    const double cross_y = bz * cx - bx * cz;
    const double cross_z = bx * cy - by * cx;
    vol_m3 += (ax * cross_x + ay * cross_y + az * cross_z) / 6.0;
  }
  return static_cast<float>(std::fabs(vol_m3) * 1.0e6);
}

}  // namespace oral_detail

}  // namespace bs::anatomy
