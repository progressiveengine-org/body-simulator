// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Low-level 3D clothing & hardware geometry primitives (boxes, tubes, cylinders, sheets, eyewear, boots, belts).
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

// ============================================================================================
// Stage 4.17 Outward-Wound 3D Builders for Collars, Lapels, Hoods, Cuffs, Pockets, Boots & Props
// ============================================================================================

void push_vert(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01) {
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat);
  dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 60L, 252L)));
  dst.vertex_joint_id.push_back(joint_id);
  dst.vertex_joint_id_b.push_back(joint_id);
  dst.vertex_joint_w_a.push_back(1.0f);
}

void emit_box(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& ax_x,
    const V3& ax_y,
    const V3& ax_z,
    const V3& half_ext,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01) {
  const V3 ux = norm3(ax_x), uy = norm3(ax_y), uz = norm3(ax_z);
  const std::array<std::array<float, 3>, 6> f_nrm{{
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
  }};
  const std::array<std::array<std::array<float, 3>, 4>, 6> f_pts{{
      {{{1, -1, -1}, {1, 1, -1}, {1, 1, 1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}, {-1, -1, -1}}},
      {{{-1, 1, -1}, {-1, 1, 1}, {1, 1, 1}, {1, 1, -1}}},
      {{{-1, -1, 1}, {-1, -1, -1}, {1, -1, -1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}},
      {{{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}},
  }};
  for (size_t fi = 0; fi < 6u; ++fi) {
    const V3 n = ux * f_nrm[fi][0] + uy * f_nrm[fi][1] + uz * f_nrm[fi][2];
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t ci = 0; ci < 4u; ++ci) {
      const V3 p = ctr + ux * (f_pts[fi][ci][0] * half_ext.x) +
                   uy * (f_pts[fi][ci][1] * half_ext.y) +
                   uz * (f_pts[fi][ci][2] * half_ext.z);
      push_vert(dst, p, n, mat, joint_id, ao_01);
    }
    dst.indices.push_back(vb); dst.indices.push_back(vb + 1u); dst.indices.push_back(vb + 2u);
    dst.indices.push_back(vb); dst.indices.push_back(vb + 2u); dst.indices.push_back(vb + 3u);
  }
}

/// Strictly outward CCW elliptical tube sweep (fixes inside-out backface winding!).
void emit_tube_var(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01,
    bool cap_ends) {
  const size_t n = spine.size();
  if (n < 2u || sides < 3 || rx_v.size() != n || ry_v.size() != n) return;
  std::vector<V3> tang(n);
  for (size_t i = 0; i < n; ++i) {
    if (closed_loop) {
      tang[i] = norm3(spine[(i + 1u) % n] - spine[(i + n - 1u) % n]);
    } else {
      tang[i] = norm3((i == 0u) ? (spine[1] - spine[0])
                                : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u])));
    }
  }
  // Right-handed frame `(e1, e2, tang)` where `e1 x e2 = +tang` and `e2 x tang = +e1` (outward!).
  V3 ref = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tang[0], ref));
  V3 e2 = norm3(cross3(tang[0], e1));

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 p1 = e1 - tang[i] * dot3(e1, tang[i]);
      if (len3(p1) > 1e-5f) {
        e1 = norm3(p1);
        e2 = norm3(cross3(tang[i], e1));
      }
    }
    const float rx = std::max(1e-5f, rx_v[i]);
    const float ry = std::max(1e-5f, ry_v[i]);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * rx) + e2 * (sa * ry);
      const V3 nrm = norm3(e1 * (ca / rx) + e2 * (sa / ry));
      push_vert(dst, p, nrm, mat, joint_id, ao_01);
    }
  }
  const size_t segs = closed_loop ? n : (n - 1u);
  for (size_t i = 0; i < segs; ++i) {
    const uint32_t r0 = vb + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = vb + static_cast<uint32_t>(((i + 1u) % n) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      // Outward CCW: `(r0+s -> r0+sn)` is `+e2`, `(r0+s -> r1+sn)` is `+e2 + tang`, `e2 x tang = +e1`!
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r0 + sn);
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r1 + static_cast<uint32_t>(s));
    }
  }
  if (cap_ends && !closed_loop) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, spine.front(), tang.front() * -1.0f, mat, joint_id, ao_01 * 0.90f);
    const uint32_t c1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, spine.back(), tang.back(), mat, joint_id, ao_01 * 0.92f);
    const uint32_t rl = vb + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      dst.indices.push_back(c0); dst.indices.push_back(vb + sn); dst.indices.push_back(vb + static_cast<uint32_t>(s));
      dst.indices.push_back(c1); dst.indices.push_back(rl + static_cast<uint32_t>(s)); dst.indices.push_back(rl + sn);
    }
  }
}

void emit_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float radius_x,
    float radius_y,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01,
    bool cap_ends) {
  std::vector<float> rx(spine.size(), radius_x);
  std::vector<float> ry(spine.size(), radius_y);
  emit_tube_var(dst, spine, rx, ry, sides, closed_loop, mat, joint_id, ao_01, cap_ends);
}

void emit_cylinder(
    ProceduralBoneMesh& dst,
    const V3& p0,
    const V3& p1,
    float r0,
    float r1,
    int sides,
    bool cap_ends,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01) {
  const V3 ax = norm3(p1 - p0);
  V3 ref = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 e1 = norm3(cross3(ax, ref));
  const V3 e2 = norm3(cross3(ax, e1));
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int s = 0; s < sides; ++s) {
    const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
    const V3 rad = e1 * std::cos(ang) + e2 * std::sin(ang);
    push_vert(dst, p0 + rad * r0, rad, mat, joint_id, ao_01);
    push_vert(dst, p1 + rad * r1, rad, mat, joint_id, ao_01);
  }
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    const uint32_t a0 = vb + static_cast<uint32_t>(s * 2);
    const uint32_t a1 = a0 + 1u;
    const uint32_t b0 = vb + sn * 2u;
    const uint32_t b1 = b0 + 1u;
    dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
    dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
  }
  if (cap_ends) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p0 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c0);
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>((s + 1) % sides));
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>(s));
    }
    const uint32_t c1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p1, ax, mat, joint_id, ao_01);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p1 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r1, ax, mat, joint_id, ao_01);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c1);
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>(s));
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>((s + 1) % sides));
    }
  }
}

/// Emits a solid double-walled thick cloth grid `(nu+1) x (nv+1)` with stitched outer/inner shells & edge walls.
/// Grid convention: increasing `u` (col) goes `+T_u`, increasing `v` (row) goes `+T_v`, where `T_u x T_v` points OUTWARD!
void emit_thick_cloth_sheet(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    int nu,
    int nv,
    float thick_m,
    uint8_t mat,
    uint8_t joint_id,
    float ao_outer,
    float ao_inner,
    bool wrap_u) {
  const int cols = nu + 1;
  const int rows = nv + 1;
  if (static_cast<int>(pts.size()) != cols * rows || static_cast<int>(nrms.size()) != cols * rows) return;
  // Derive smooth geometric surface normals directly from grid tangents `T_u x T_v` so folded 180-deg
  // collars and bunched hoodie folds never invert or self-intersect across the top fold crease!
  std::vector<V3> g_nrm(pts.size());
  for (int r = 0; r < rows; ++r) {
    const int r0 = std::max(0, r - 1), r1 = std::min(nv, r + 1);
    for (int c = 0; c < cols; ++c) {
      const int c0 = wrap_u ? ((c + nu - 1) % nu) : std::max(0, c - 1);
      const int c1 = wrap_u ? ((c + 1) % nu) : std::min(nu, c + 1);
      const V3 tu = pts[static_cast<size_t>(r * cols + c1)] - pts[static_cast<size_t>(r * cols + c0)];
      const V3 tv = pts[static_cast<size_t>(r1 * cols + c)] - pts[static_cast<size_t>(r0 * cols + c)];
      const V3 cr = cross3(tu, tv);
      const size_t k = static_cast<size_t>(r * cols + c);
      g_nrm[k] = (len3(cr) > 1e-9f) ? norm3(cr) : norm3(nrms[k]);
    }
  }
  const float ht = 0.5f * thick_m;
  const uint32_t vo = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] + n * ht, n, mat, joint_id, ao_outer);
    }
  }
  const uint32_t vi = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] - n * ht, n * -1.0f, mat, joint_id, ao_inner);
    }
  }
  // Outer front face (CCW: a0 -> a1 -> b1, a0 -> b1 -> b0 => T_u x T_v = +N!)
  // Inner back face (reversed => -N!)
  for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nu; ++c) {
      const uint32_t a0 = static_cast<uint32_t>(r * cols + c);
      const uint32_t a1 = a0 + 1u;
      const uint32_t b0 = a0 + static_cast<uint32_t>(cols);
      const uint32_t b1 = b0 + 1u;
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + a1); dst.indices.push_back(vo + b1);
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + b1); dst.indices.push_back(vo + b0);

      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b1); dst.indices.push_back(vi + a1);
      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b0); dst.indices.push_back(vi + b1);
    }
  }
  auto stitch_strip = [&](const std::vector<uint32_t>& idx_line, bool flip) {
    for (size_t i = 0; i + 1u < idx_line.size(); ++i) {
      const uint32_t o0 = vo + idx_line[i], o1 = vo + idx_line[i + 1u];
      const uint32_t i0 = vi + idx_line[i], i1 = vi + idx_line[i + 1u];
      if (!flip) {
        dst.indices.push_back(o0); dst.indices.push_back(i0); dst.indices.push_back(i1);
        dst.indices.push_back(o0); dst.indices.push_back(i1); dst.indices.push_back(o1);
      } else {
        dst.indices.push_back(o0); dst.indices.push_back(i1); dst.indices.push_back(i0);
        dst.indices.push_back(o0); dst.indices.push_back(o1); dst.indices.push_back(i1);
      }
    }
  };
  // Top & bottom hem edges
  std::vector<uint32_t> top_e(static_cast<size_t>(cols)), bot_e(static_cast<size_t>(cols));
  for (int c = 0; c < cols; ++c) {
    bot_e[static_cast<size_t>(c)] = static_cast<uint32_t>(c);
    top_e[static_cast<size_t>(c)] = static_cast<uint32_t>(nv * cols + c);
  }
  stitch_strip(bot_e, false);
  stitch_strip(top_e, true);
  if (!wrap_u) {
    std::vector<uint32_t> left_e(static_cast<size_t>(rows)), right_e(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      left_e[static_cast<size_t>(r)] = static_cast<uint32_t>(r * cols);
      right_e[static_cast<size_t>(r)] = static_cast<uint32_t>(r * cols + nu);
    }
    stitch_strip(left_e, true);
    stitch_strip(right_e, false);
  }
}

/// Emits a sculpted eyeglasses assembly (tortoiseshell OR thin wire rims + optical lenses + bridge + temple arms)
/// locked accurately onto live `eye_l`, `eye_r`, and `nose_tip` landmarks!
void emit_eyeglasses(
    ProceduralBoneMesh& dst,
    const V3& eye_l,
    const V3& eye_r,
    float h_scale,
    bool tortoiseshell_thick,
    bool include_neck_cord) {
  const float r_lens = (tortoiseshell_thick ? 0.0205f : 0.0195f) * h_scale;
  const float r_rim = (tortoiseshell_thick ? 0.0023f : 0.0010f) * h_scale;
  const uint8_t frame_mat = tortoiseshell_thick
                                ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                                : static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float z_plane = 0.5f * (eye_l.z + eye_r.z) + 0.0294f * h_scale;
  const float ey = 0.5f * (eye_l.y + eye_r.y) - 0.0008f * h_scale;
  const float ex = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));

  for (float sx : {1.0f, -1.0f}) {
    const V3 ctr{sx * ex, ey, z_plane};
    std::vector<V3> ring;
    constexpr int kSeg = 24;
    ring.reserve(kSeg);
    for (int i = 0; i < kSeg; ++i) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
      const float rx = r_lens * 1.12f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.88f : 0.94f);
      const float dz = -0.0022f * h_scale * std::pow(std::cos(a), 2.0f);
      ring.push_back({ctr.x + std::cos(a) * rx, ctr.y + std::sin(a) * ry, ctr.z + dz});
    }
    emit_tube(dst, ring, r_rim, r_rim * 0.85f, 8, true, frame_mat, 4u, 0.88f);

    // True curved optical meniscus eyeglass lens (`GearOpticalLens` 196, rendered transparently in Pass 2T)
    {
      constexpr int kLR = 3;
      const uint32_t l_ctr = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float rx = r_lens * 1.05f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.82f : 0.88f);
      const float bulge = 0.0024f * h_scale;
      push_vert(dst, {ctr.x, ctr.y, ctr.z + bulge}, {0.0f, 0.0f, 1.0f},
                static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.98f);
      for (int ir = 1; ir <= kLR; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kLR);
        for (int i = 0; i < kSeg; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float dz = bulge * (1.0f - fr * fr) - 0.0020f * h_scale * fr * fr * ca * ca;
          const V3 p{ctr.x + ca * rx * fr, ctr.y + sa * ry * fr, ctr.z + dz};
          const V3 nl = norm3({ca * 0.14f * fr, sa * 0.14f * fr, 1.0f});
          push_vert(dst, p, nl, static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
      }
      for (int i = 0; i < kSeg; ++i) {
        dst.indices.push_back(l_ctr);
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>(i));
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>((i + 1) % kSeg));
      }
      for (int ir = 0; ir + 1 < kLR; ++ir) {
        const uint32_t r0 = l_ctr + 1u + static_cast<uint32_t>(ir * kSeg);
        const uint32_t r1 = r0 + static_cast<uint32_t>(kSeg);
        for (int i = 0; i < kSeg; ++i) {
          const uint32_t sn = static_cast<uint32_t>((i + 1) % kSeg);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + sn);
        }
      }
    }

    // Lateral endpiece hinge lug + smooth 6-point anatomically-bent temple arm & ear-hook tip (ZERO ear clip!)
    const V3 lug_c{ctr.x + sx * (r_lens * 1.13f), ey + 0.0032f * h_scale, z_plane - 0.0022f * h_scale};
    emit_box(dst, lug_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.0032f * h_scale, r_rim * 1.25f, 0.0022f * h_scale},
             static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 4u, 0.90f);
    const V3 t0{ctr.x + sx * (r_lens * 1.15f), ey + 0.0032f * h_scale, z_plane - 0.0025f * h_scale};
    const V3 t1{sx * 0.073f * h_scale, ey + 0.0080f * h_scale, z_plane - 0.036f * h_scale};
    const V3 t2{sx * 0.075f * h_scale, ey + 0.0135f * h_scale, z_plane - 0.076f * h_scale};
    const V3 t3{sx * 0.074f * h_scale, ey + 0.0165f * h_scale, z_plane - 0.104f * h_scale};
    const V3 t4{sx * 0.073f * h_scale, ey + 0.0040f * h_scale, z_plane - 0.120f * h_scale};
    const V3 t5{sx * 0.071f * h_scale, ey - 0.0145f * h_scale, z_plane - 0.128f * h_scale};
    emit_tube(dst, {t0, t1, t2, t3, t4, t5}, r_rim * 0.80f, r_rim * 1.05f, 6, false, frame_mat, 4u, 0.84f, true);

    // Delicate gooseneck metal nose-pad arm + contoured translucent nose pad resting on lateral nasal bridge!
    const V3 pad_root{ctr.x - sx * (r_lens * 0.96f), ey - 0.0010f * h_scale, z_plane - 0.0012f * h_scale};
    const V3 pad_mid{ctr.x - sx * (r_lens * 1.02f), ey - 0.0042f * h_scale, z_plane - 0.0072f * h_scale};
    const V3 pad_ctr{sx * 0.0092f * h_scale, ey - 0.0048f * h_scale, z_plane - 0.0102f * h_scale};
    emit_tube(dst, {pad_root, pad_mid, pad_ctr}, 0.00055f * h_scale, 0.00055f * h_scale, 5, false,
              static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 4u, 0.84f, true);
    emit_box(dst, pad_ctr, {0.72f, 0.0f, -sx * 0.69f}, {0.0f, 1.0f, 0.0f}, {sx * 0.69f, 0.0f, 0.72f},
             {0.0014f * h_scale, 0.0048f * h_scale, 0.0026f * h_scale},
             static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.90f);

    if (include_neck_cord) {
      std::vector<V3> cord;
      cord.push_back(t3);
      cord.push_back({sx * 0.068f * h_scale, ey - 0.065f * h_scale, z_plane - 0.090f * h_scale});
      cord.push_back({sx * 0.058f * h_scale, ey - 0.135f * h_scale, z_plane - 0.072f * h_scale});
      emit_tube(dst, cord, 0.0011f * h_scale, 0.0011f * h_scale, 5, false,
                static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
    }
  }

  std::vector<V3> bridge;
  for (int i = 0; i <= 8; ++i) {
    const float u = static_cast<float>(i) / 8.0f;
    const float x = (-ex + r_lens * 1.05f) + u * (2.0f * (ex - r_lens * 1.05f));
    const float arch = std::sin(u * kPi) * 0.0042f * h_scale;
    bridge.push_back({x, ey + 0.0025f * h_scale + arch, z_plane + 0.0015f * h_scale});
  }
  emit_tube(dst, bridge, r_rim * 0.9f, r_rim * 0.9f, 6, false, frame_mat, 4u, 0.88f);
}


void emit_sculpted_boots(
    ProceduralBoneMesh& dst,
    const ProceduralSkeleton& skel,
    float h_scale,
    uint8_t upper_mat) {
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Feet" && !p.positions.empty()) { feet = &p; break; }
  }
  const uint8_t sole_mat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t eye_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_foot = (side == 0) ? 18u : 19u;
    V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
    if (feet) {
      const size_t fnv = feet->positions.size() / 3u;
      for (size_t i = 0; i < fnv; ++i) {
        const float x = feet->positions[i * 3u];
        if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
        fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
        fmin.y = std::min(fmin.y, feet->positions[i * 3u + 1u]); fmax.y = std::max(fmax.y, feet->positions[i * 3u + 1u]);
        fmin.z = std::min(fmin.z, feet->positions[i * 3u + 2u]); fmax.z = std::max(fmax.z, feet->positions[i * 3u + 2u]);
      }
    }
    if (fmin.x > 1e8f) {
      fmin = {sx > 0 ? 0.055f * h_scale : -0.145f * h_scale, 0.0f, -0.065f * h_scale};
      fmax = {sx > 0 ? 0.145f * h_scale : -0.055f * h_scale, 0.105f * h_scale, 0.175f * h_scale};
    }
    const float cx = 0.5f * (fmin.x + fmax.x);
    const float rx = std::max(0.049f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.0085f * h_scale);
    const float z0 = fmin.z - 0.011f * h_scale;
    const float z1 = fmax.z + 0.016f * h_scale;
    const float y_ground = std::max(0.0f, fmin.y - 0.004f * h_scale);
    const float y_sole = y_ground + 0.022f * h_scale;
    const float y_toe_top = std::max(y_sole + 0.036f * h_scale, fmin.y + 0.058f * h_scale);
    const float y_cuff = std::max(0.156f * h_scale, fmax.y + 0.036f * h_scale);

    // Helper: contoured anatomical foot planform (`s in [0..kS)` around perimeter) — rounded toe, curved arch waist, snug heel!
    constexpr int kS = 28;
    auto eval_boot_ring = [&](float y, float z_front, float z_back, float rx_scale, float toe_round,
                              float ao_v, uint8_t mat_v) {
      const float zc = 0.5f * (z_front + z_back);
      const float rz = std::max(0.042f * h_scale, 0.5f * (z_front - z_back));
      for (int s = 0; s < kS; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float ca = std::cos(ang), sa = std::sin(ang);
        // Subtle arch-waist narrowing near midfoot (`sa ~ -0.1`) & rounded almond toebox at front (`sa > 0.4`)!
        const float waist = 1.0f - 0.12f * std::exp(-std::pow((sa + 0.08f) / 0.34f, 2.0f));
        const float toe_taper = 1.0f - toe_round * smoothstep01(0.42f, 1.0f, sa);
        const float heel_taper = 1.0f - 0.16f * smoothstep01(0.45f, 1.0f, -sa);
        const float rxl = rx * rx_scale * waist * toe_taper * heel_taper;
        const float px = cx + ca * rxl;
        const float pz = zc + sa * rz;
        const V3 nrm = norm3({ca / std::max(rxl, 1e-4f), 0.10f, sa / std::max(rz, 1e-4f)});
        push_vert(dst, {px, y, pz}, nrm, mat_v, j_foot, ao_v);
      }
    };

    // 1. Contoured Dark Rubber Lugged Outsole (3 vertical rings + bottom sole cap + welt rim)
    {
      const uint32_t sb = static_cast<uint32_t>(dst.positions.size() / 3u);
      eval_boot_ring(y_ground, z1 + 0.002f * h_scale, z0 - 0.002f * h_scale, 1.04f, 0.24f, 0.42f, sole_mat);
      eval_boot_ring(y_ground + 0.011f * h_scale, z1 + 0.003f * h_scale, z0 - 0.002f * h_scale, 1.06f, 0.24f, 0.46f, sole_mat);
      eval_boot_ring(y_sole, z1, z0, 1.03f, 0.24f, 0.52f, sole_mat);
      for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < kS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
          const uint32_t a0 = sb + static_cast<uint32_t>(r * kS + s);
          const uint32_t a1 = sb + static_cast<uint32_t>(r * kS) + sn;
          const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
          const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
          dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
          dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
        }
      }
      // Flat bottom tread cap
      const uint32_t ctr_b = static_cast<uint32_t>(dst.positions.size() / 3u);
      push_vert(dst, {cx, y_ground, 0.5f * (z0 + z1)}, {0, -1, 0}, sole_mat, j_foot, 0.36f);
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        dst.indices.push_back(ctr_b); dst.indices.push_back(sb + sn); dst.indices.push_back(sb + static_cast<uint32_t>(s));
      }
    }

    // 2. Full Continuous Contoured Leather Boot Upper (v = 0..1: rounded toebox -> instep vamp -> ankle shaft!)
    //    Keeps full forefoot length `z1` well past `y_toe_top` so ZERO dorsal toe skin can ever poke out!
    constexpr int kR = 12;
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (int r = 0; r <= kR; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kR);
      const float y = y_sole + (y_cuff - y_sole) * v;
      // Generous forefoot toebox up to `v = 0.32`, sweeping smoothly over the dorsal instep `v = 0.32..0.72` into ankle shaft
      // (eliminates dorsal foot/arch skin poke-through on boots across all builds and contrapposto poses!).
      const float vamp_t = smoothstep01(0.32f, 0.72f, v);
      const float z_ankle_f = z0 + 0.132f * h_scale;
      const float z_f = z1 - (z1 - z_ankle_f) * vamp_t;
      const float z_b = z0 + 0.008f * h_scale * smoothstep01(0.15f, 0.85f, v);
      const float rxs = 1.045f - 0.13f * smoothstep01(0.42f, 0.92f, v);
      const float toe_r = 0.24f * (1.0f - vamp_t) + 0.08f * vamp_t;
      const float ao_v = 0.74f + 0.16f * v;
      eval_boot_ring(y, z_f, z_b, rxs, toe_r, ao_v, upper_mat);
    }
    for (int r = 0; r < kR; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a0 = vb + static_cast<uint32_t>(r * kS + s);
        const uint32_t a1 = vb + static_cast<uint32_t>(r * kS) + sn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }

    // 3. Sculpted Dome Toe-Cap Bridge + Padded Leather Ankle Collar + 5 Criss-Cross Boot Laces & Brass Eyelets!
    const float y_mid_vamp = 0.5f * (y_sole + y_toe_top);
    const V3 toe_p0{cx, y_mid_vamp + 0.014f * h_scale, z0 + 0.142f * h_scale};
    const V3 toe_p1{cx, y_sole + 0.024f * h_scale, z1 - 0.010f * h_scale};
    emit_cylinder(dst, toe_p0, toe_p1, rx * 0.94f, rx * 0.68f, 18, true, upper_mat, j_foot, 0.86f);
    // Padded collar ring around boot top (`y_cuff`)
    {
      const float z_cf = z0 + 0.118f * h_scale;
      const float z_cb = z0 + 0.010f * h_scale;
      const float zcc = 0.5f * (z_cf + z_cb);
      const float rzc = std::max(0.044f * h_scale, 0.5f * (z_cf - z_cb));
      std::vector<V3> collar;
      for (int s = 0; s < 20; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / 20.0f;
        collar.push_back({cx + std::cos(a) * (rx * 0.87f), y_cuff, zcc + std::sin(a) * (rzc + 0.002f * h_scale)});
      }
      emit_tube(dst, collar, 0.0065f * h_scale, 0.0090f * h_scale, 8, true, sole_mat, j_foot, 0.78f);
    }
    // 5 pairs of criss-cross boot laces & metallic eyelets ascending the instep/tongue
    for (int li = 0; li < 5; ++li) {
      const float t = static_cast<float>(li) / 4.0f;
      const float ly = (y_toe_top + 0.004f * h_scale) + t * (y_cuff - y_toe_top - 0.018f * h_scale);
      const float lz = (z0 + 0.168f * h_scale) - t * 0.046f * h_scale;
      const float lw = rx * (0.44f - 0.06f * t);
      emit_cylinder(dst, {cx - lw, ly, lz}, {cx + lw, ly + 0.006f * h_scale, lz - 0.003f * h_scale},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, true, sole_mat, j_foot, 0.65f);
      for (float es : {-1.0f, 1.0f}) {
        const V3 ep{cx + es * lw, ly, lz};
        emit_cylinder(dst, ep - V3{0, 0, 0.002f * h_scale}, ep + V3{0, 0, 0.003f * h_scale},
                      0.0028f * h_scale, 0.0028f * h_scale, 8, true, eye_mat, j_foot, 0.94f);
      }
    }
  }
}

/// Emits a sculpted leather utility belt + brushed metallic buckle wrapped strictly OUTSIDE the live built
/// garment mesh(es) at `y_belt_h` (NEVER clips or Z-fights inside jackets, scrubs or trousers!).
void emit_waist_belt_over_garments(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh* ref_a,
    const ProceduralBoneMesh* ref_b,
    float h_scale,
    float y_belt_h,
    float extra_clr_m,
    bool cartridge_loops,
    bool emit_buckle,
    float belt_ao) {
  const float y_b = y_belt_h * h_scale;
  constexpr int kS = 40;
  const bool is_slim_canvas = (belt_ao > 0.945f);
  std::array<float, kS> r_bin{};
  r_bin.fill((is_slim_canvas ? 0.078f : 0.115f) * h_scale);
  std::array<float, kS> r_skin{};
  r_skin.fill(0.075f * h_scale);
  float z_ctr = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    if (std::fabs(sub.pos[i].y - y_b) < 0.030f * h_scale) {
      z_ctr += sub.pos[i].z;
      ++z_cnt;
    }
  }
  if (z_cnt > 0u) z_ctr /= static_cast<float>(z_cnt);

  const float scan_dy = (is_slim_canvas ? 0.012f : 0.036f) * h_scale;
  const float sub_pad = is_slim_canvas ? 0.0020f : 0.0080f;  // Flush woven canvas waistband fit vs heavy leather over-coat!
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u || std::fabs(sub.pos[i].y - y_b) > scan_dy) continue;
    const float dx = sub.pos[i].x;
    const float dz = sub.pos[i].z - z_ctr;
    const float rr = std::hypot(dx, dz);
    const float a = std::atan2(dx, dz);
    const int bi = (static_cast<int>(std::floor((a + kPi) / (2.0f * kPi) * static_cast<float>(kS))) % kS + kS) % kS;
    r_skin[static_cast<size_t>(bi)] = std::max(r_skin[static_cast<size_t>(bi)], rr);
    r_bin[static_cast<size_t>(bi)] = std::max(r_bin[static_cast<size_t>(bi)], rr + sub_pad * h_scale);
  }
  auto scan_mesh = [&](const ProceduralBoneMesh* m) {
    if (!m) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float px = m->positions[i * 3u];
      const float py = m->positions[i * 3u + 1u];
      const float pz = m->positions[i * 3u + 2u];
      if (std::fabs(py - y_b) > scan_dy) continue;
      if (std::fabs(px) > (is_slim_canvas ? 0.168f : 0.23f) * h_scale) continue;  // Exclude hanging forearms & wide hip bulge!
      const float dx = px;
      const float dz = pz - z_ctr;
      const float r = std::hypot(dx, dz);
      const float a = std::atan2(dx, dz);
      const int bi = (static_cast<int>(std::floor((a + kPi) / (2.0f * kPi) * static_cast<float>(kS))) % kS + kS) % kS;
      // Phase K12 Hard Slim-Belt Cap: never let stray folded pocket/trim vertices push slim canvas belt off denim waistband!
      const float r_lim = is_slim_canvas ? (r_skin[static_cast<size_t>(bi)] + 0.0110f * h_scale) : 10.0f;
      r_bin[static_cast<size_t>(bi)] = std::max(r_bin[static_cast<size_t>(bi)], std::min(r, r_lim));
    }
  };
  scan_mesh(ref_a);
  if (!is_slim_canvas) scan_mesh(ref_b);

  for (int p = 0; p < 3; ++p) {
    auto nxt = r_bin;
    for (int i = 0; i < kS; ++i) {
      nxt[static_cast<size_t>(i)] = 0.5f * r_bin[static_cast<size_t>(i)] +
                                    0.25f * r_bin[static_cast<size_t>((i + kS - 1) % kS)] +
                                    0.25f * r_bin[static_cast<size_t>((i + 1) % kS)];
    }
    r_bin = nxt;
  }

  std::vector<V3> ring;
  ring.reserve(kS);
  for (int i = 0; i < kS; ++i) {
    const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
    const float rr = r_bin[static_cast<size_t>(i)] + extra_clr_m * h_scale;
    ring.push_back({std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr});
  }
  const float belt_rad = (is_slim_canvas ? 0.0028f : 0.0052f) * h_scale;
  const float belt_h   = (is_slim_canvas ? 0.0155f : 0.020f) * h_scale;
  emit_tube(dst, ring, belt_rad, belt_h, 8, true,
            static_cast<uint8_t>(BoneMaterialKind::GearLeather), is_slim_canvas ? 0u : 1u, belt_ao);

  if (emit_buckle) {
    const float r_front = r_bin[kS / 2] + (extra_clr_m + 0.0052f) * h_scale;
    emit_box(dst, {0.0f, y_b, z_ctr + r_front}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.025f * h_scale, 0.022f * h_scale, 0.0048f * h_scale},
             static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.92f);
  }

  if (cartridge_loops) {
    for (int i = 0; i < kS; i += 2) {
      const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
      if (std::fabs(a) < 0.25f || std::fabs(a) > 1.85f) continue;
      const float rr = r_bin[static_cast<size_t>(i)] + (extra_clr_m + 0.0095f) * h_scale;
      const V3 cp{std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr};
      emit_cylinder(dst, cp - V3{0, 0.017f * h_scale, 0}, cp + V3{0, 0.023f * h_scale, 0},
                    0.0050f * h_scale, 0.0044f * h_scale, 8, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.92f);
    }
  }
}


}  // namespace bs::anatomy::clothing_detail
