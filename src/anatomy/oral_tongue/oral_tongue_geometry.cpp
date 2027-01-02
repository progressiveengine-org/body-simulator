// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Reusable oral-cavity mesh emitters: watertight Bishop-transport fascicle tubes,
 * sculpted circumvallate/fungiform papillae domes, and parallel closed-mesh volume integrals.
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
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace oral_detail {

namespace {

/// Deterministic parallel smooth normal rebuild (1T == 8T bit-exact).
void recompute_smooth_normals_det(ProceduralBoneMesh& m, size_t start_v, size_t start_i) {
  const size_t nv = m.positions.size() / 3u;
  if (start_v >= nv || start_i + 2u >= m.indices.size()) return;
  const size_t nv_sub = nv - start_v;
  const size_t nt_sub = (m.indices.size() - start_i) / 3u;
  std::vector<V3> acc(nv_sub, {0.0f, 0.0f, 0.0f});

  if (nt_sub >= 1024u) {
    std::vector<V3> fnorm(nt_sub, {0.0f, 0.0f, 0.0f});
    bs::parallel_for_range(
        0u, nt_sub,
        [&](size_t b, size_t e) {
          for (size_t t = b; t < e; ++t) {
            const size_t ti = start_i + t * 3u;
            const uint32_t a = m.indices[ti];
            const uint32_t bb = m.indices[ti + 1u];
            const uint32_t c = m.indices[ti + 2u];
            if (a < start_v || bb < start_v || c < start_v || a >= nv || bb >= nv || c >= nv) continue;
            const V3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
            const V3 pb{m.positions[bb * 3u], m.positions[bb * 3u + 1u], m.positions[bb * 3u + 2u]};
            const V3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
            fnorm[t] = cross3(pb - pa, pc - pa);
          }
        },
        256u);
    for (size_t t = 0u; t < nt_sub; ++t) {
      const size_t ti = start_i + t * 3u;
      const uint32_t a = m.indices[ti];
      const uint32_t bb = m.indices[ti + 1u];
      const uint32_t c = m.indices[ti + 2u];
      if (a < start_v || bb < start_v || c < start_v || a >= nv || bb >= nv || c >= nv) continue;
      acc[a - start_v] = acc[a - start_v] + fnorm[t];
      acc[bb - start_v] = acc[bb - start_v] + fnorm[t];
      acc[c - start_v] = acc[c - start_v] + fnorm[t];
    }
    bs::parallel_for_range(
        0u, nv_sub,
        [&](size_t b, size_t e) {
          for (size_t k = b; k < e; ++k) {
            if (len3(acc[k]) > 1e-10f) {
              const V3 nn = norm3(acc[k]);
              const size_t i = start_v + k;
              m.normals[i * 3u] = nn.x;
              m.normals[i * 3u + 1u] = nn.y;
              m.normals[i * 3u + 2u] = nn.z;
            }
          }
        },
        256u);
  } else {
    recompute_smooth_normals(m, start_v, start_i);
  }
}

}  // namespace

/// Emits a watertight tapered 3D muscular fascicle tube with twist-free Bishop parallel transport,
/// domed convex end caps (open_edges == 0, inv == 0) and octahedral fiber tangents.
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
    bool tendinous_ends) {
  const size_t n = spine.size();
  if (n < 2u || sides < 4) return;
  const float rx_safe = std::max(1e-4f, rx_m);
  const float ry_safe = std::max(1e-4f, ry_m);
  const float taper_safe = std::clamp(end_taper, 0.12f, 1.0f);

  std::vector<V3> tangs(n);
  for (size_t i = 0; i < n; ++i) {
    const V3 d = (i == 0u) ? (spine[1] - spine[0])
                           : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    tangs[i] = (len3(d) > 1e-7f) ? norm3(d) : ((i > 0u) ? tangs[i - 1u] : V3{0.0f, 1.0f, 0.0f});
  }

  // Twist-free Rodrigues Bishop parallel transport with right-handed frame: cross(e1, e2) == +tangs[i].
  V3 ref_up = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tangs[0], ref_up));
  V3 e2 = norm3(cross3(tangs[0], e1));

  const uint32_t v_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t i_base = dst.indices.size();

  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      const V3 b = cross3(tangs[i - 1u], tangs[i]);
      const float bl = len3(b);
      if (bl > 1e-6f) {
        const V3 ax = b * (1.0f / bl);
        const float ca = std::clamp(dot3(tangs[i - 1u], tangs[i]), -1.0f, 1.0f);
        const float sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        e1 = e1 * ca + cross3(ax, e1) * sa + ax * (dot3(ax, e1) * (1.0f - ca));
      }
      V3 e1p = e1 - tangs[i] * dot3(e1, tangs[i]);
      if (len3(e1p) > 1e-5f) {
        e1 = norm3(e1p);
        e2 = norm3(cross3(tangs[i], e1));
      }
    }
    const float t = static_cast<float>(i) / static_cast<float>(n - 1u);
    const float belly = std::max(0.0f, std::sin(t * kPi));
    const float sc = taper_safe + (1.0f - taper_safe) * std::pow(belly, 0.55f);
    const uint8_t vmat = (tendinous_ends && (t < 0.14f || t > 0.86f))
                             ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon)
                             : mat_u8;
    const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(158 + 70.0f * belly), 120, 238));
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * rx_safe * sc) + e2 * (sa * ry_safe * sc);
      const V3 nrm = norm3(e1 * (ca / rx_safe) + e2 * (sa / ry_safe));
      push_oral_vert(dst, p, nrm, vmat, ao, jid_a, jid_b, w_a, tangs[i],
                     static_cast<float>(s) / static_cast<float>(sides), t);
    }
  }

  // Smooth convex domed end caps for watertight solid fibers (open_edges == 0, inv == 0).
  const float r_end_cap = std::min(rx_safe, ry_safe) * taper_safe;
  const float seg0 = len3(spine[1] - spine[0]);
  const float seg1 = len3(spine[n - 1u] - spine[n - 2u]);
  const float dome0 = std::max(1.2e-4f, std::min(0.45f * r_end_cap, 0.35f * std::max(seg0, 3.5e-4f)));
  const float dome1 = std::max(1.2e-4f, std::min(0.45f * r_end_cap, 0.35f * std::max(seg1, 3.5e-4f)));

  const uint32_t cap0 = push_oral_vert(
      dst, spine[0] - tangs[0] * dome0, tangs[0] * -1.0f,
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[0], 0.5f, 0.0f);
  const uint32_t cap1 = push_oral_vert(
      dst, spine[n - 1u] + tangs[n - 1u] * dome1, tangs[n - 1u],
      tendinous_ends ? static_cast<uint8_t>(BoneMaterialKind::DenseTendon) : mat_u8,
      152u, jid_a, jid_b, w_a, tangs[n - 1u], 0.5f, 1.0f);

  // Outward CCW tube wall quads matching cross(e1, e2) == +tangs.
  for (size_t i = 0; i + 1u < n; ++i) {
    const uint32_t r0 = v_base + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = v_base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r0 + sn, r1 + sn);
      push_tri(dst, r0 + static_cast<uint32_t>(s), r1 + sn, r1 + static_cast<uint32_t>(s));
    }
  }
  const uint32_t r_end = v_base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    push_tri(dst, cap0, v_base + sn, v_base + static_cast<uint32_t>(s));
    push_tri(dst, cap1, r_end + static_cast<uint32_t>(s), r_end + sn);
  }
  recompute_smooth_normals_det(dst, v_base, i_base);
}

/// Emits one watertight sculpted 3D papilla dome + optional annular vallum moat & outer wall
/// (open_edges == 0, inv == 0) directly on a local surface frame.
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
  const float rad_safe = std::max(1.2e-4f, radius_m);
  const float ht_safe = std::max(0.8e-4f, height_m);
  const V3 n = norm3(surf_n);
  V3 tu = tang_u - n * dot3(tang_u, n);
  if (len3(tu) < 1e-5f) {
    const V3 fb = (std::fabs(n.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    tu = fb - n * dot3(fb, n);
  }
  const V3 e1 = norm3(tu);
  const V3 e2 = norm3(cross3(n, e1));

  // Circumvallate papillae use 12 radial segments and a full 7-ring profile:
  // flat-crowned dome -> slight waist -> deep circular vallum trench -> raised outer annular rim -> seated skirt.
  // Fungiform / lymphoid domes use 10 radial segments and a 4-ring smooth mushroom contour.
  const int kSeg = with_vallum_moat ? 12 : 10;
  const int total_rings = with_vallum_moat ? 7 : 4;

  const float apex_h = with_vallum_moat ? (ht_safe * 0.94f) : ht_safe;
  const uint32_t apex_v = push_oral_vert(
      dst, base_p + n * apex_h, n, mat_u8, ao_top, jid_a, jid_b, w_a, n, uv_u, uv_v);
  std::vector<uint32_t> r_starts;
  r_starts.reserve(static_cast<size_t>(total_rings));

  for (int r = 1; r <= total_rings; ++r) {
    float rr = 0.0f;
    float hh = 0.0f;
    uint8_t r_ao = ao_top;
    if (with_vallum_moat) {
      switch (r) {
        case 1:  // Broad gently convex flattened circumvallate crown plateau
          rr = rad_safe * 0.50f;
          hh = ht_safe * 0.98f;
          r_ao = ao_top;
          break;
        case 2:  // Rounded upper crown margin overhanging moat
          rr = rad_safe * 0.94f;
          hh = ht_safe * 0.72f;
          r_ao = static_cast<uint8_t>(std::max(125, static_cast<int>(ao_top) - 10));
          break;
        case 3:  // Slightly tapered inner dome waist descending toward trench
          rr = rad_safe * 0.90f;
          hh = ht_safe * 0.16f;
          r_ao = static_cast<uint8_t>(std::max(115, static_cast<int>(ao_top) - 34));
          break;
        case 4:  // Inner wall of recessed circular vallum moat (von Ebner gland trench)
          rr = rad_safe * 1.04f;
          hh = -ht_safe * 0.34f;
          r_ao = 108u;
          break;
        case 5:  // Outer floor of circular vallum moat
          rr = rad_safe * 1.24f;
          hh = -ht_safe * 0.36f;
          r_ao = 104u;
          break;
        case 6:  // Raised outer annular vallum rim crest
          rr = rad_safe * 1.54f;
          hh = ht_safe * 0.26f;
          r_ao = static_cast<uint8_t>(std::min(240, static_cast<int>(ao_top) - 6));
          break;
        default: // Smooth outer mucosal skirt seating seamlessly into dorsal mucosa
          rr = rad_safe * 1.82f;
          hh = -ht_safe * 0.20f;
          r_ao = static_cast<uint8_t>(std::max(130, static_cast<int>(ao_top) - 22));
          break;
      }
    } else {
      switch (r) {
        case 1:
          rr = rad_safe * 0.46f;
          hh = ht_safe * 0.93f;
          r_ao = ao_top;
          break;
        case 2:
          rr = rad_safe * 0.86f;
          hh = ht_safe * 0.64f;
          r_ao = static_cast<uint8_t>(std::max(125, static_cast<int>(ao_top) - 10));
          break;
        case 3:
          rr = rad_safe * 1.00f;
          hh = ht_safe * 0.24f;
          r_ao = static_cast<uint8_t>(std::max(120, static_cast<int>(ao_top) - 24));
          break;
        default:
          rr = rad_safe * 0.94f;
          hh = -ht_safe * 0.14f;
          r_ao = static_cast<uint8_t>(std::max(115, static_cast<int>(ao_top) - 38));
          break;
      }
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

  // Watertight underside closure pole below moat/skirt floor (zero open edges, zero self-intersection).
  const float base_drop = with_vallum_moat ? (ht_safe * 0.56f) : (ht_safe * 0.30f);
  const uint32_t base_v = push_oral_vert(
      dst, base_p - n * base_drop, n * -1.0f, mat_u8,
      static_cast<uint8_t>(std::max(104, static_cast<int>(ao_top) - 42)),
      jid_a, jid_b, w_a, n, uv_u, uv_v);

  const size_t i_base = dst.indices.size();
  for (int s = 0; s < kSeg; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kSeg);
    push_tri(dst, apex_v, r_starts[0] + static_cast<uint32_t>(s), r_starts[0] + sn);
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
  const uint32_t r_last = r_starts.back();
  for (int s = 0; s < kSeg; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kSeg);
    push_tri(dst, base_v, r_last + sn, r_last + static_cast<uint32_t>(s));
  }
  recompute_smooth_normals_det(dst, apex_v, i_base);
}

/// Computes exact signed closed-surface volume in cm^3 for a range of triangles using the divergence theorem.
/// Uses fixed-block parallel reduction for 1T == 8T bit-exact parity.
float compute_mesh_volume_cm3(const ProceduralBoneMesh& m, size_t start_tri_idx, size_t end_tri_idx) noexcept {
  const size_t nv = m.positions.size() / 3u;
  const size_t hi = std::min(end_tri_idx, m.indices.size());
  if (start_tri_idx + 2u >= hi || nv == 0u) return 0.0f;
  const size_t nt = (hi - start_tri_idx) / 3u;

  auto tri_vol = [&](size_t t) noexcept -> double {
    const size_t ti = start_tri_idx + t * 3u;
    const uint32_t ia = m.indices[ti], ib = m.indices[ti + 1u], ic = m.indices[ti + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) return 0.0;
    const double ax = m.positions[ia * 3u], ay = m.positions[ia * 3u + 1u], az = m.positions[ia * 3u + 2u];
    const double bx = m.positions[ib * 3u], by = m.positions[ib * 3u + 1u], bz = m.positions[ib * 3u + 2u];
    const double cx = m.positions[ic * 3u], cy = m.positions[ic * 3u + 1u], cz = m.positions[ic * 3u + 2u];
    const double cross_x = by * cz - bz * cy;
    const double cross_y = bz * cx - bx * cz;
    const double cross_z = bx * cy - by * cx;
    return (ax * cross_x + ay * cross_y + az * cross_z) / 6.0;
  };

  double vol_m3 = 0.0;
  if (nt >= 4096u) {
    constexpr size_t kBlock = 1024u;
    const size_t n_blocks = (nt + kBlock - 1u) / kBlock;
    std::vector<double> partial(n_blocks, 0.0);
    bs::parallel_for(
        0u, n_blocks,
        [&](size_t bi) {
          const size_t t0 = bi * kBlock;
          const size_t t1 = std::min(nt, t0 + kBlock);
          double s = 0.0;
          for (size_t t = t0; t < t1; ++t) s += tri_vol(t);
          partial[bi] = s;
        },
        1u);
    for (size_t bi = 0u; bi < n_blocks; ++bi) vol_m3 += partial[bi];
  } else {
    for (size_t t = 0u; t < nt; ++t) vol_m3 += tri_vol(t);
  }
  return static_cast<float>(std::fabs(vol_m3) * 1.0e6);
}

}  // namespace oral_detail

}  // namespace bs::anatomy
