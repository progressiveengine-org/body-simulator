// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Low-level 3D clothing & hardware geometry primitives (boxes, tubes, cylinders, sheets, eyewear, boots, belts).
 */
#include "anatomy/clothing/clothing_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy::clothing_detail {

namespace {

/// Deterministic parallel vertex normal recomputation over a vertex/index subrange of `dst` (bit-exact 1T == 8T).
void recompute_submesh_normals_parallel(
    ProceduralBoneMesh& dst, size_t v_beg, size_t v_end, size_t idx_beg, size_t idx_end) {
  if (v_end <= v_beg || idx_end < idx_beg + 3u) return;
  const size_t nv_sub = v_end - v_beg, nt_sub = (idx_end - idx_beg) / 3u;
  if (nv_sub < 3u || nt_sub == 0u) return;
  std::vector<V3> tri_fn(nt_sub);
  bs::parallel_for_range(0u, nt_sub, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const size_t ib = idx_beg + t * 3u;
      const uint32_t a = dst.indices[ib], bi = dst.indices[ib + 1u], c = dst.indices[ib + 2u];
      const V3 pa{dst.positions[a * 3u], dst.positions[a * 3u + 1u], dst.positions[a * 3u + 2u]};
      const V3 pb{dst.positions[bi * 3u], dst.positions[bi * 3u + 1u], dst.positions[bi * 3u + 2u]};
      const V3 pc{dst.positions[c * 3u], dst.positions[c * 3u + 1u], dst.positions[c * 3u + 2u]};
      tri_fn[t] = cross3(pb - pa, pc - pa);
    }
  }, 256u);
  std::vector<V3> acc(nv_sub, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt_sub; ++t) {
    const size_t ib = idx_beg + t * 3u;
    const V3 fn = tri_fn[t];
    for (size_t k = 0u; k < 3u; ++k) {
      const uint32_t vi = dst.indices[ib + k];
      if (vi >= v_beg && vi < v_end) acc[vi - v_beg] = acc[vi - v_beg] + fn;
    }
  }
  bs::parallel_for_range(0u, nv_sub, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (len3(acc[i]) > 1e-8f) {
        const V3 nn = norm3(acc[i]);
        const size_t gi = (v_beg + i) * 3u;
        dst.normals[gi] = nn.x; dst.normals[gi + 1u] = nn.y; dst.normals[gi + 2u] = nn.z;
      }
    }
  }, 256u);
}

/// Wang et al. (2008) double-reflection Rotation-Minimizing Frame (RMF) transport step.
inline V3 rmf_transport_e1(const V3& xi, const V3& xj, const V3& ti, const V3& tj, const V3& ri) noexcept {
  const V3 v1 = xj - xi;
  const float c1 = dot3(v1, v1);
  V3 rL = ri, tL = ti;
  if (c1 > 1e-12f) {
    rL = ri - v1 * (2.0f * dot3(v1, ri) / c1);
    tL = ti - v1 * (2.0f * dot3(v1, ti) / c1);
  }
  const V3 v2 = tj - tL;
  const float c2 = dot3(v2, v2);
  V3 rj = ((c2 > 1e-12f) ? (rL - v2 * (2.0f * dot3(v2, rL) / c2)) : rL);
  rj = rj - tj * dot3(rj, tj);
  if (len3(rj) < 1e-5f) rj = cross3(tj, (std::fabs(tj.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
  return norm3(rj);
}

/// Rotation-minimizing elliptical tube builder with optional initial normal alignment (`align_e1`),
/// closed-loop holonomy twist closure, and pinch-free 1-ring rounded dome end caps.
void emit_tube_var_rmf(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01,
    bool cap_ends,
    const V3* align_e1) {
  const size_t n_raw = spine.size();
  if (n_raw < 2u || sides < 3 || rx_v.size() != n_raw || ry_v.size() != n_raw) return;

  // Deduplicate coincident consecutive points to prevent zero-length tangents & inverted quads.
  std::vector<V3> sp;
  std::vector<float> rx_c, ry_c;
  sp.reserve(n_raw);
  rx_c.reserve(n_raw);
  ry_c.reserve(n_raw);
  for (size_t i = 0u; i < n_raw; ++i) {
    if (!sp.empty() && len3(spine[i] - sp.back()) <= 1e-6f) continue;
    sp.push_back(spine[i]);
    rx_c.push_back(std::max(1e-5f, rx_v[i]));
    ry_c.push_back(std::max(1e-5f, ry_v[i]));
  }
  if (closed_loop && sp.size() >= 2u && len3(sp.back() - sp.front()) <= 1e-6f) {
    sp.pop_back();
    rx_c.pop_back();
    ry_c.pop_back();
  }
  const size_t n = sp.size();
  if (n < 2u || (closed_loop && n < 3u)) return;

  std::vector<V3> tang(n);
  std::vector<float> s_arc(n, 0.0f);
  for (size_t i = 1u; i < n; ++i) s_arc[i] = s_arc[i - 1u] + len3(sp[i] - sp[i - 1u]);
  const float total_arc = s_arc.back() + (closed_loop ? len3(sp.front() - sp.back()) : 0.0f);

  for (size_t i = 0u; i < n; ++i) {
    V3 d{};
    if (closed_loop) {
      d = sp[(i + 1u) % n] - sp[(i + n - 1u) % n];
      if (len3(d) <= 1e-7f) d = sp[(i + 1u) % n] - sp[i];
    } else if (i == 0u) {
      d = sp[1] - sp[0];
    } else if (i + 1u == n) {
      d = sp[n - 1u] - sp[n - 2u];
    } else {
      d = sp[i + 1u] - sp[i - 1u];
      if (len3(d) <= 1e-7f) d = sp[i + 1u] - sp[i];
    }
    tang[i] = norm3(d);
  }

  // Right-handed RMF `(e1, e2, tang)` where `e1 x e2 = +tang` and `e2 x tang = +e1` (outward).
  std::vector<V3> e1_arr(n), e2_arr(n);
  const V3 ref = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 r0{};
  if (align_e1 != nullptr) {
    const V3 proj = *align_e1 - tang[0] * dot3(*align_e1, tang[0]);
    r0 = (len3(proj) > 1e-5f) ? norm3(proj) : norm3(cross3(tang[0], ref));
  } else {
    r0 = norm3(cross3(tang[0], ref));
  }
  e1_arr[0] = r0;
  e2_arr[0] = norm3(cross3(tang[0], r0));

  for (size_t i = 1u; i < n; ++i) {
    e1_arr[i] = rmf_transport_e1(sp[i - 1u], sp[i], tang[i - 1u], tang[i], e1_arr[i - 1u]);
    e2_arr[i] = norm3(cross3(tang[i], e1_arr[i]));
  }

  // Distribute closed-loop holonomy twist smoothly along arc length -> zero seam twist or pinch.
  if (closed_loop && total_arc > 1e-7f) {
    const V3 r_wrap = rmf_transport_e1(sp[n - 1u], sp[0], tang[n - 1u], tang[0], e1_arr[n - 1u]);
    const float theta = std::atan2(dot3(r_wrap, e2_arr[0]), dot3(r_wrap, e1_arr[0]));
    if (std::fabs(theta) > 1e-5f) {
      for (size_t i = 1u; i < n; ++i) {
        const float phi = -theta * (s_arc[i] / total_arc);
        const float cs = std::cos(phi), sn = std::sin(phi);
        e1_arr[i] = norm3(e1_arr[i] * cs + e2_arr[i] * sn);
        e2_arr[i] = norm3(cross3(tang[i], e1_arr[i]));
      }
    }
  }

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < n; ++i) {
    const float rx = rx_c[i], ry = ry_c[i];
    const V3& e1 = e1_arr[i];
    const V3& e2 = e2_arr[i];
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = sp[i] + e1 * (ca * rx) + e2 * (sa * ry);
      const V3 nrm = norm3(e1 * (ca / rx) + e2 * (sa / ry));
      push_vert(dst, p, nrm, mat, joint_id, ao_01);
    }
  }

  const size_t segs = closed_loop ? n : (n - 1u);
  for (size_t i = 0u; i < segs; ++i) {
    const uint32_t r0_v = vb + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1_v = vb + static_cast<uint32_t>(((i + 1u) % n) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      dst.indices.push_back(r0_v + static_cast<uint32_t>(s));
      dst.indices.push_back(r0_v + sn);
      dst.indices.push_back(r1_v + sn);
      dst.indices.push_back(r0_v + static_cast<uint32_t>(s));
      dst.indices.push_back(r1_v + sn);
      dst.indices.push_back(r1_v + static_cast<uint32_t>(s));
    }
  }

  // Watertight pinch-free 1-ring beveled dome caps (smooth radial->axial normal transition, zero pole stars).
  if (cap_ends && !closed_loop) {
    auto emit_dome_cap = [&](size_t end_i, uint32_t rim_base, const V3& dir_out, float seg_len, float ao_k, bool is_start) {
      const float rcap = std::max(1e-5f, std::min({rx_c[end_i], ry_c[end_i], 0.35f * seg_len}));
      const uint32_t bv = static_cast<uint32_t>(dst.positions.size() / 3u);
      for (int s = 0; s < sides; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
        const float ca = std::cos(ang), sa = std::sin(ang);
        const V3 rn = norm3(e1_arr[end_i] * (ca / rx_c[end_i]) + e2_arr[end_i] * (sa / ry_c[end_i]));
        const V3 p = sp[end_i] + e1_arr[end_i] * (ca * rx_c[end_i] * 0.62f) +
                     e2_arr[end_i] * (sa * ry_c[end_i] * 0.62f) + dir_out * (rcap * 0.34f);
        push_vert(dst, p, norm3(rn * 0.64f + dir_out * 0.77f), mat, joint_id, ao_01 * (ao_k + 0.03f));
      }
      const uint32_t cv = static_cast<uint32_t>(dst.positions.size() / 3u);
      push_vert(dst, sp[end_i] + dir_out * (rcap * 0.54f), dir_out, mat, joint_id, ao_01 * ao_k);
      for (int s = 0; s < sides; ++s) {
        const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % sides);
        if (is_start) {
          dst.indices.push_back(rim_base + su); dst.indices.push_back(bv + su); dst.indices.push_back(bv + sn);
          dst.indices.push_back(rim_base + su); dst.indices.push_back(bv + sn); dst.indices.push_back(rim_base + sn);
          dst.indices.push_back(cv); dst.indices.push_back(bv + sn); dst.indices.push_back(bv + su);
        } else {
          dst.indices.push_back(rim_base + su); dst.indices.push_back(rim_base + sn); dst.indices.push_back(bv + sn);
          dst.indices.push_back(rim_base + su); dst.indices.push_back(bv + sn); dst.indices.push_back(bv + su);
          dst.indices.push_back(cv); dst.indices.push_back(bv + su); dst.indices.push_back(bv + sn);
        }
      }
    };
    emit_dome_cap(0u, vb, tang.front() * -1.0f, len3(sp[1] - sp[0]), 0.90f, true);
    emit_dome_cap(n - 1u, vb + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides)),
                  tang.back(), len3(sp[n - 1u] - sp[n - 2u]), 0.92f, false);
  }
}

}  // namespace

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

/// Strictly outward CCW rotation-minimizing elliptical tube sweep (zero twist, zero pinched poles).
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
  emit_tube_var_rmf(dst, spine, rx_v, ry_v, sides, closed_loop, mat, joint_id, ao_01, cap_ends, nullptr);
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
  const float seg_len = len3(p1 - p0);
  if (seg_len < 1e-7f || sides < 3) return;
  r0 = std::max(1e-5f, r0);
  r1 = std::max(1e-5f, r1);
  const V3 ax = (p1 - p0) * (1.0f / seg_len);
  V3 ref = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 e1 = norm3(cross3(ax, ref));
  const V3 e2 = norm3(cross3(ax, e1));
  const float slope = (r0 - r1) / seg_len;
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int s = 0; s < sides; ++s) {
    const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
    const V3 rad = e1 * std::cos(ang) + e2 * std::sin(ang);
    const V3 side_n = norm3(rad + ax * slope);
    push_vert(dst, p0 + rad * r0, side_n, mat, joint_id, ao_01);
    push_vert(dst, p1 + rad * r1, side_n, mat, joint_id, ao_01);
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
  // Derive smooth geometric surface normals in parallel directly from grid tangents `T_u x T_v`
  // so folded 180-deg collars and bunched hoodie folds never invert or self-intersect across folds.
  const size_t n_pts = pts.size();
  std::vector<V3> g_nrm(n_pts);
  bs::parallel_for_range(
      0u, static_cast<size_t>(rows),
      [&](size_t r_beg, size_t r_end) {
        for (size_t ru = r_beg; ru < r_end; ++ru) {
          const int r = static_cast<int>(ru);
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
      },
      16u);
  // Single deterministic curvature-aware normal fairing pass removes fold micro-kinks while keeping sharp 180-deg creases intact.
  {
    std::vector<V3> sm_n(n_pts);
    bs::parallel_for_range(
        0u, static_cast<size_t>(rows),
        [&](size_t r_beg, size_t r_end) {
          for (size_t ru = r_beg; ru < r_end; ++ru) {
            const int r = static_cast<int>(ru);
            for (int c = 0; c < cols; ++c) {
              const size_t k = static_cast<size_t>(r * cols + c);
              const V3 n0 = g_nrm[k];
              V3 acc = n0 * 2.0f;
              auto blend = [&](int nr, int nc) {
                const V3& nb = g_nrm[static_cast<size_t>(nr * cols + nc)];
                if (dot3(n0, nb) > 0.35f) acc = acc + nb;
              };
              if (r > 0) blend(r - 1, c);
              if (r < nv) blend(r + 1, c);
              if (c > 0) blend(r, c - 1);
              else if (wrap_u) blend(r, nu - 1);
              if (c < nu) blend(r, c + 1);
              else if (wrap_u) blend(r, 1);
              sm_n[k] = norm3(acc);
            }
          }
        },
        16u);
    g_nrm.swap(sm_n);
  }
  const float ht = 0.5f * std::max(0.0002f, thick_m);
  const int emit_cols = wrap_u ? nu : cols;
  const uint32_t vo = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < emit_cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] + n * ht, n, mat, joint_id, ao_outer);
    }
  }
  const uint32_t vi = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < emit_cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] - n * ht, n * -1.0f, mat, joint_id, ao_inner);
    }
  }
  // Outer front face (CCW: a0 -> a1 -> b1, a0 -> b1 -> b0 => T_u x T_v = +N!)
  // Inner back face (reversed => -N!); wraps cleanly onto column 0 when `wrap_u == true` (0 open seam edges!).
  for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nu; ++c) {
      const int c_nxt = wrap_u ? ((c + 1) % nu) : (c + 1);
      const uint32_t a0 = static_cast<uint32_t>(r * emit_cols + c);
      const uint32_t a1 = static_cast<uint32_t>(r * emit_cols + c_nxt);
      const uint32_t b0 = static_cast<uint32_t>((r + 1) * emit_cols + c);
      const uint32_t b1 = static_cast<uint32_t>((r + 1) * emit_cols + c_nxt);
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + a1); dst.indices.push_back(vo + b1);
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + b1); dst.indices.push_back(vo + b0);

      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b1); dst.indices.push_back(vi + a1);
      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b0); dst.indices.push_back(vi + b1);
    }
  }

  // Watertight 1-ring rounded textile bevel along every open perimeter edge: eliminates the
  // zero-length `+N -> -N` normal interpolation singularity and removes boxy clay slab edges.
  struct EdgePt {
    uint32_t k_grid = 0u;
    uint32_t k_vert = 0u;
    V3 e_out{};
  };
  const float ao_mid = 0.5f * (ao_outer + ao_inner);
  auto stitch_bevel_loop = [&](const std::vector<EdgePt>& loop) {
    const size_t m = loop.size();
    if (m < 2u) return;
    const uint32_t vm = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t i = 0u; i < m; ++i) {
      const uint32_t kg = loop[i].k_grid;
      const V3& n = g_nrm[kg];
      V3 eo = loop[i].e_out - n * dot3(loop[i].e_out, n);
      eo = (len3(eo) > 1e-6f) ? norm3(eo) : n;
      push_vert(dst, pts[kg] + eo * (0.42f * ht), eo, mat, joint_id, ao_mid);
    }
    for (size_t i = 0u; i < m; ++i) {
      const size_t j = (i + 1u) % m;
      const uint32_t o0 = vo + loop[i].k_vert, o1 = vo + loop[j].k_vert;
      const uint32_t m0 = vm + static_cast<uint32_t>(i), m1 = vm + static_cast<uint32_t>(j);
      const uint32_t i0 = vi + loop[i].k_vert, i1 = vi + loop[j].k_vert;
      dst.indices.push_back(o0); dst.indices.push_back(m0); dst.indices.push_back(m1);
      dst.indices.push_back(o0); dst.indices.push_back(m1); dst.indices.push_back(o1);
      dst.indices.push_back(m0); dst.indices.push_back(i0); dst.indices.push_back(i1);
      dst.indices.push_back(m0); dst.indices.push_back(i1); dst.indices.push_back(m1);
    }
  };
  auto dir_u = [&](int r, int c) -> V3 {
    const int c0 = wrap_u ? ((c + nu - 1) % nu) : std::max(0, c - 1);
    const int c1 = wrap_u ? ((c + 1) % nu) : std::min(nu, c + 1);
    return norm3(pts[static_cast<size_t>(r * cols + c1)] - pts[static_cast<size_t>(r * cols + c0)]);
  };
  auto dir_v = [&](int r, int c) -> V3 {
    const int r0 = std::max(0, r - 1), r1 = std::min(nv, r + 1);
    return norm3(pts[static_cast<size_t>(r1 * cols + c)] - pts[static_cast<size_t>(r0 * cols + c)]);
  };

  if (wrap_u) {
    std::vector<EdgePt> bot_loop, top_loop;
    bot_loop.reserve(static_cast<size_t>(nu));
    top_loop.reserve(static_cast<size_t>(nu));
    for (int c = 0; c < nu; ++c) {
      bot_loop.push_back({static_cast<uint32_t>(c), static_cast<uint32_t>(c), dir_v(0, c) * -1.0f});
    }
    for (int c = nu - 1; c >= 0; --c) {
      top_loop.push_back({static_cast<uint32_t>(nv * cols + c), static_cast<uint32_t>(nv * emit_cols + c), dir_v(nv, c)});
    }
    stitch_bevel_loop(bot_loop);
    stitch_bevel_loop(top_loop);
  } else {
    std::vector<EdgePt> perim;
    perim.reserve(static_cast<size_t>(2 * (nu + nv)));
    // Continuous CCW boundary perimeter: bottom (+u) -> right (+v) -> top (-u) -> left (-v).
    for (int c = 0; c < nu; ++c) {
      const uint32_t k = static_cast<uint32_t>(c);
      const V3 eo = (c == 0) ? norm3(dir_v(0, 0) * -1.0f - dir_u(0, 0)) : (dir_v(0, c) * -1.0f);
      perim.push_back({k, k, eo});
    }
    for (int r = 0; r < nv; ++r) {
      const uint32_t k = static_cast<uint32_t>(r * cols + nu);
      const V3 eo = (r == 0) ? norm3(dir_u(0, nu) - dir_v(0, nu)) : dir_u(r, nu);
      perim.push_back({k, k, eo});
    }
    for (int c = nu; c > 0; --c) {
      const uint32_t k = static_cast<uint32_t>(nv * cols + c);
      const V3 eo = (c == nu) ? norm3(dir_v(nv, nu) + dir_u(nv, nu)) : dir_v(nv, c);
      perim.push_back({k, k, eo});
    }
    for (int r = nv; r > 0; --r) {
      const uint32_t k = static_cast<uint32_t>(r * cols);
      const V3 eo = (r == nv) ? norm3(dir_u(nv, 0) * -1.0f + dir_v(nv, 0)) : (dir_u(r, 0) * -1.0f);
      perim.push_back({k, k, eo});
    }
    stitch_bevel_loop(perim);
  }
}

// ============================================================================================
// Atelier-Grade 3D Fasteners, Zippers, Flat-Felled Seams & Tied Drawstring Knot Primitives
// ============================================================================================

/// Emits a sculpted 4-hole dished horn/metal button with concave rim lip, recessed thread pits,
/// and real crossed 3D X-stitches seated through the holes (or 2-hole / tack button when `four_hole=false`).
void emit_sculpted_dish_button(
    ProceduralBoneMesh& dst,
    const V3& center,
    const V3& axis_out,
    const V3& up_hint,
    float radius_m,
    uint8_t btn_mat,
    uint8_t thread_mat,
    uint8_t joint_id,
    float ao_01,
    bool four_hole) {
  const float r = std::max(0.0015f, radius_m);
  const V3 az = norm3(axis_out);
  V3 ref = up_hint;
  if (std::fabs(dot3(az, ref)) > 0.92f || len3(ref) < 1e-5f) {
    ref = (std::fabs(az.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  }
  const V3 ux = norm3(cross3(ref, az));  // In-plane tangent (right-handed: ux x uy = az)
  const V3 uy = norm3(cross3(az, ux));

  // 1. Sculpted stepped rim skirt + concave dished body
  emit_cylinder(dst, center - az * (0.08f * r), center + az * (0.14f * r),
                r * 0.84f, r * 0.98f, 14, true, btn_mat, joint_id, ao_01 * 0.82f);
  // Raised outer rim lip ring
  {
    std::vector<V3> rim;
    constexpr int kS = 14;
    rim.reserve(kS);
    const float r_rim = r * 0.88f;
    const float r_tube = r * 0.15f;
    for (int s = 0; s < kS; ++s) {
      const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
      rim.push_back(center + az * (0.14f * r) + ux * (std::cos(a) * r_rim) + uy * (std::sin(a) * r_rim));
    }
    emit_tube(dst, rim, r_tube, r_tube, 7, true, btn_mat, joint_id, ao_01);
  }
  // Inner dished basin (slightly recessed rim wall + central floor)
  emit_cylinder(dst, center + az * (0.12f * r), center + az * (0.23f * r),
                r * 0.80f, r * 0.68f, 14, true, btn_mat, joint_id, ao_01 * 0.94f);
  emit_cylinder(dst, center + az * (0.16f * r), center + az * (0.20f * r),
                r * 0.56f, r * 0.52f, 12, true, btn_mat, joint_id, ao_01 * 0.76f);

  // 2. Recessed thread holes + real crossed 3D thread X-stitches
  const float hole_off = four_hole ? (0.24f * r) : (0.22f * r);
  const float hole_z = 0.205f * r;
  const float hole_r = 0.115f * r;
  const float thr_r = 0.090f * r;

  auto emit_hole_pit = [&](const V3& hc) {
    emit_cylinder(dst, hc + az * (hole_z - 0.04f * r), hc + az * (hole_z + 0.02f * r),
                  hole_r, hole_r * 0.90f, 7, true, btn_mat, joint_id, 0.18f);
  };

  if (four_hole) {
    const V3 h00 = center - ux * hole_off - uy * hole_off;
    const V3 h10 = center + ux * hole_off - uy * hole_off;
    const V3 h11 = center + ux * hole_off + uy * hole_off;
    const V3 h01 = center - ux * hole_off + uy * hole_off;
    emit_hole_pit(h00);
    emit_hole_pit(h10);
    emit_hole_pit(h11);
    emit_hole_pit(h01);

    // Diagonal X-stitch 1: h00 <-> h11 (sits over center cross)
    // Diagonal X-stitch 2: h01 <-> h10 (sits neatly underneath at slightly lower arch)
    auto emit_cross_thread = [&](const V3& a, const V3& b, float arch_lift) {
      const V3 p0 = a + az * (hole_z - 0.02f * r);
      const V3 p1 = a * 0.72f + b * 0.28f + az * (hole_z + arch_lift * 0.85f);
      const V3 p2 = (a + b) * 0.50f + az * (hole_z + arch_lift);
      const V3 p3 = a * 0.28f + b * 0.72f + az * (hole_z + arch_lift * 0.85f);
      const V3 p4 = b + az * (hole_z - 0.02f * r);
      emit_tube(dst, {p0, p1, p2, p3, p4}, thr_r, thr_r * 0.92f, 7, false,
                thread_mat, joint_id, 0.90f, true);
    };
    emit_cross_thread(h01, h10, 0.085f * r);
    emit_cross_thread(h00, h11, 0.145f * r);
  } else {
    // 2-hole jeans tack / snap button: twin side pits + crisp central stitch bar + domed shank cap
    const V3 hl = center - ux * (0.30f * r);
    const V3 hr = center + ux * (0.30f * r);
    emit_hole_pit(hl);
    emit_hole_pit(hr);
    const V3 p0 = hl + az * (hole_z - 0.01f * r);
    const V3 p1 = center + az * (hole_z + 0.11f * r);
    const V3 p2 = hr + az * (hole_z - 0.01f * r);
    emit_tube(dst, {p0, p1, p2}, thr_r, thr_r * 0.92f, 7, false, thread_mat, joint_id, 0.92f, true);
    // Center raised embossed rivet boss
    emit_cylinder(dst, center + az * (0.16f * r), center + az * (0.30f * r),
                  r * 0.24f, r * 0.18f, 10, true, btn_mat, joint_id,
                  (btn_mat == static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware)) ? 0.86f : ao_01 * 0.92f);
  }
}

/// Emits a tailored keyhole buttonhole with recessed dark keyhole interior, raised cloth welt lips,
/// and radial overcast 3D thread bar-tack stitches wrapping around both the slit and round eye.
void emit_overcast_keyhole_buttonhole(
    ProceduralBoneMesh& dst,
    const V3& center,
    const V3& along_dir,
    const V3& normal_out,
    const V3& up_dir,
    float half_len_m,
    float slit_half_w_m,
    uint8_t cloth_mat,
    uint8_t thread_mat,
    uint8_t joint_id,
    float ao_01) {
  const float hl = std::max(0.0025f, half_len_m);
  const float hw = std::max(0.0005f, slit_half_w_m);
  const V3 nz = norm3(normal_out);
  const V3 ax = norm3(along_dir);
  V3 ay = up_dir - ax * dot3(up_dir, ax) - nz * dot3(up_dir, nz);
  if (len3(ay) < 1e-5f) {
    ay = cross3(nz, ax);
  } else {
    ay = norm3(ay);
  }
  // Ensure right-handed `(ax, ay, nz)` for emit_box
  if (dot3(cross3(ax, ay), nz) < 0.0f) {
    ay = ay * -1.0f;
  }

  const V3 eye_c = center - ax * (hl * 0.54f);
  const float eye_r = hw * 1.72f;

  // 1. Dark recessed keyhole slit & round eye cavity
  emit_box(dst, center + ax * (hl * 0.45f) + nz * (0.00010f), ax, ay, nz,
           {hl * 0.70f, hw * 0.78f, 0.00032f}, cloth_mat, joint_id, 0.22f);
  emit_cylinder(dst, eye_c - nz * (0.00030f), eye_c + nz * (0.00024f),
                eye_r * 0.94f, eye_r * 0.94f, 12, true, cloth_mat, joint_id, 0.20f);

  // 2. Raised thin flat cloth welt lips flanking the slit (e1 aligned along outward normal `nz`)
  for (float sgn : {-1.0f, 1.0f}) {
    std::vector<V3> lip;
    lip.reserve(4u);
    for (int k = 0; k < 4; ++k) {
      const float u = static_cast<float>(k) / 3.0f;
      const V3 pos = eye_c + ax * (hl * 0.42f + hl * 1.42f * u) + ay * (sgn * hw * 1.18f) + nz * (0.00045f);
      lip.push_back(pos);
    }
    const std::vector<float> rx_lip(lip.size(), hw * 0.44f);
    const std::vector<float> ry_lip(lip.size(), hw * 0.88f);
    emit_tube_var_rmf(dst, lip, rx_lip, ry_lip, 6, false, cloth_mat, joint_id, ao_01 * 0.96f, true, &nz);
  }

  // 3. Radial overcast thread bar-tack stitches around the slit
  const int n_slit_tacks = static_cast<int>(std::clamp(std::round(hl * 1500.0f), 7.0f, 13.0f));
  const float thr_r = std::max(0.00026f, hw * 0.34f);
  for (int i = 0; i < n_slit_tacks; ++i) {
    const float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(n_slit_tacks);
    const float s_along = hl * (0.04f + 0.98f * u);
    const V3 base = center + ax * (s_along - hl * 0.12f);
    const V3 p_top = base + ay * (hw * 1.55f) + nz * (0.00072f);
    const V3 p_mid = base + nz * (0.00128f);
    const V3 p_bot = base - ay * (hw * 1.55f) + nz * (0.00072f);
    emit_tube(dst, {p_top, p_mid, p_bot}, thr_r, thr_r * 0.90f, 5, false,
              thread_mat, joint_id, 0.92f, true);
  }

  // 4. Radial overcast thread bar-tacks fanning around the round keyhole eye
  const int n_eye_tacks = 10;
  for (int i = 0; i < n_eye_tacks; ++i) {
    const float frac = (static_cast<float>(i) + 0.5f) / static_cast<float>(n_eye_tacks);
    const float ang = kPi * (0.62f + 0.76f * frac);  // Back semicircle around medial eye
    const V3 rad = ax * std::cos(ang) + ay * std::sin(ang);
    const V3 p_in = eye_c + rad * (eye_r * 0.42f) + nz * (0.00070f);
    const V3 p_arch = eye_c + rad * (eye_r * 0.78f) + nz * (0.00125f);
    const V3 p_out = eye_c + rad * (eye_r * 1.18f) + nz * (0.00048f);
    emit_tube(dst, {p_in, p_arch, p_out}, thr_r * 0.96f, thr_r * 0.88f, 5, false,
              thread_mat, joint_id, 0.90f, true);
  }

  // 5. Lateral end bartack cluster
  const V3 end_c = center + ax * (hl * (1.12f - 0.12f)) + nz * (0.00065f);
  emit_box(dst, end_c, ax, ay, nz, {0.00072f, hw * 1.25f, 0.00038f},
           thread_mat, joint_id, 0.88f);
}

/// Emits a realistic metal/Vislon zipper assembly along a 3D placket spine:
/// woven tape edges, dark interlocking rail shadow, alternating staggered sculpted metal teeth,
/// beveled slider body and articulated hanging pull tab.
void emit_metal_zipper_assembly(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const V3& normal_out,
    float tooth_pitch_m,
    uint8_t tape_mat,
    uint8_t metal_mat,
    uint8_t joint_id,
    float ao_01) {
  const size_t n = spine.size();
  if (n < 2u) return;
  const V3 nz = norm3(normal_out);
  std::vector<float> s_arr(n, 0.0f);
  for (size_t i = 1u; i < n; ++i) {
    s_arr[i] = s_arr[i - 1u] + len3(spine[i] - spine[i - 1u]);
  }
  const float total_len = s_arr.back();
  if (total_len < 0.006f) return;

  auto sample_spine = [&](float s, V3& out_p, V3& out_t) {
    s = std::clamp(s, 0.0f, total_len);
    size_t seg = 0u;
    while (seg + 2u < n && s_arr[seg + 1u] < s) ++seg;
    const float l_seg = std::max(1e-7f, s_arr[seg + 1u] - s_arr[seg]);
    const float u = std::clamp((s - s_arr[seg]) / l_seg, 0.0f, 1.0f);
    out_p = spine[seg] * (1.0f - u) + spine[seg + 1u] * u;
    out_t = norm3(spine[seg + 1u] - spine[seg]);
  };

  // 1. Woven zipper tape edges flanking the interlocking center rail
  const float pitch = std::max(0.0014f, tooth_pitch_m);
  const float scale_p = pitch / 0.0024f;
  const float tape_off = 0.0025f * scale_p;
  for (float side : {-1.0f, 1.0f}) {
    std::vector<V3> tape_line(n);
    for (size_t i = 0; i < n; ++i) {
      const V3 tb = (i == 0u) ? (spine[1] - spine[0])
                              : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
      const V3 lat = norm3(cross3(nz, tb));
      tape_line[i] = spine[i] + lat * (side * tape_off) - nz * 0.00018f;
    }
    const std::vector<float> rx_t(n, 0.00048f);
    const std::vector<float> ry_t(n, 0.00140f * scale_p);
    emit_tube_var_rmf(dst, tape_line, rx_t, ry_t, 6, false, tape_mat, joint_id, 0.84f, true, &nz);
  }

  // 2. Dark central rail seam shadow cord
  {
    std::vector<V3> rail(n);
    for (size_t i = 0; i < n; ++i) rail[i] = spine[i] + nz * 0.00032f;
    const std::vector<float> rx_r(n, 0.00038f);
    const std::vector<float> ry_r(n, 0.00062f * scale_p);
    emit_tube_var_rmf(dst, rail, rx_r, ry_r, 5, false, metal_mat, joint_id, 0.24f, true, &nz);
  }

  // 3. Individual alternating staggered interlocking metal teeth along the zipper track
  const int n_teeth = std::clamp(static_cast<int>(std::floor(total_len / pitch)), 6, 160);
  const float ds = total_len / static_cast<float>(n_teeth);
  const bool is_hero_metal = (metal_mat == static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
  for (int ti = 0; ti < n_teeth; ++ti) {
    const float s = (static_cast<float>(ti) + 0.5f) * ds;
    V3 tc{};
    V3 tang{};
    sample_spine(s, tc, tang);
    const V3 lat = norm3(cross3(nz, tang));  // lat x nz = +tang
    const float side = ((ti & 1) == 0) ? 1.0f : -1.0f;
    const float out_stagger = ((ti & 1) == 0) ? 0.00078f : 0.00056f;
    const float tooth_w = 0.00110f * scale_p;
    const float x_half = 0.50f * tooth_w;
    const float z_half = ds * 0.38f;
    const V3 tooth_c = tc + lat * (side * (0.32f * tooth_w)) + nz * out_stagger;
    const float tooth_ao = is_hero_metal
                               ? (((ti & 1) == 0) ? 0.86f : 0.59f)
                               : (ao_01 * (((ti & 1) == 0) ? 0.92f : 0.74f));
    // Sculpted interlocking tooth body + bright top crown bead
    emit_box(dst, tooth_c, lat, nz, tang,
             {x_half, 0.00046f, z_half}, metal_mat, joint_id, tooth_ao);
    emit_box(dst, tooth_c + nz * 0.00040f, lat, nz, tang,
             {x_half * 0.64f, 0.00020f, z_half * 0.68f}, metal_mat, joint_id,
             is_hero_metal ? (((ti & 1) == 0) ? 0.93f : 0.66f) : std::min(0.96f, ao_01 * 1.02f));
  }

  // 4. Sculpted slider body + articulated hanging pull tab at the top stop
  const float s_slider = std::clamp(total_len - 0.015f, total_len * 0.72f, total_len);
  V3 sl_pos{};
  V3 sl_tang{};
  sample_spine(s_slider, sl_pos, sl_tang);
  const V3 sl_lat = norm3(cross3(nz, sl_tang));  // sl_lat x nz = +sl_tang
  const float sl_ao = is_hero_metal ? std::clamp(ao_01, 0.78f, 0.92f) : 0.90f;
  const float sl_sc = scale_p;

  // Wide trapezoidal slider carriage
  emit_box(dst, sl_pos + nz * (0.00115f * sl_sc) - sl_tang * (0.0028f * sl_sc), sl_lat, nz, sl_tang,
           {0.0024f * sl_sc, 0.00110f * sl_sc, 0.0034f * sl_sc}, metal_mat, joint_id, sl_ao * 0.94f);
  // Raised slider bridge / crown
  emit_box(dst, sl_pos + nz * (0.00225f * sl_sc) + sl_tang * (0.0010f * sl_sc), sl_lat, nz, sl_tang,
           {0.0017f * sl_sc, 0.00085f * sl_sc, 0.0024f * sl_sc}, metal_mat, joint_id, sl_ao * 1.02f);
  // Pull-tab hinge lug cylinder (sits on lower face of slider)
  const V3 lug_c = sl_pos + nz * (0.00255f * sl_sc) - sl_tang * (0.0036f * sl_sc);
  emit_cylinder(dst, lug_c - sl_lat * (0.0014f * sl_sc), lug_c + sl_lat * (0.0014f * sl_sc),
                0.00095f * sl_sc, 0.00095f * sl_sc, 8, true, metal_mat, joint_id, sl_ao);

  // Hanging pull tab descending along `-sl_tang` (gravity) and projecting outward along `+nz`
  {
    const V3 p_hinge0 = lug_c + sl_tang * (0.0014f * sl_sc) + nz * (0.0003f * sl_sc);
    const V3 p_hinge1 = lug_c - sl_tang * (0.0014f * sl_sc) + nz * (0.0003f * sl_sc);
    const V3 p_mid    = lug_c - sl_tang * (0.0054f * sl_sc) + nz * (0.0011f * sl_sc);
    const V3 p_mid2   = lug_c - sl_tang * (0.0092f * sl_sc) + nz * (0.0018f * sl_sc);
    const V3 p_tip    = lug_c - sl_tang * (0.0060f * sl_sc) + nz * (0.0024f * sl_sc);
    const V3 p_under  = lug_c - sl_tang * (0.0018f * sl_sc) + nz * (0.0020f * sl_sc);
    const float pr = 0.00090f * sl_sc;
    // Flat perforated hanging pull-paddle loop
    emit_tube(dst, {p_hinge0, p_mid, p_mid2, p_tip, p_under, p_hinge1},
              pr, pr * 0.64f, 6, false, metal_mat, joint_id, sl_ao * 0.90f, true);
    // Solid grip paddle tongue hanging below the loop opening
    const V3 grip_c = lug_c - sl_tang * (0.0112f * sl_sc) + nz * (0.00185f * sl_sc);
    emit_box(dst, grip_c, sl_lat, nz, sl_tang,
             {0.00125f * sl_sc, 0.00042f * sl_sc, 0.00195f * sl_sc}, metal_mat, joint_id, sl_ao * 0.96f);
  }
}

/// Emits a 3D asymmetric stepped flat-felled lapped seam with twin parallel raised stitch-thread
/// beads and periodic sewing-pucker relief along any 3D garment polyline.
void emit_flat_felled_seam_beads(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const V3& normal_out,
    float half_width_m,
    uint8_t cloth_mat,
    uint8_t thread_mat,
    uint8_t joint_id,
    float ao_outer) {
  const size_t n = spine.size();
  if (n < 2u) return;
  const V3 nz = norm3(normal_out);
  const float hw = std::max(0.0012f, half_width_m);

  std::vector<V3> lap_sp, bead_a, bead_b, groove_sp;
  std::vector<float> r_lap(n), t_lap(n), r_thr(n), t_thr(n), r_grv(n), t_grv(n);
  lap_sp.reserve(n);
  bead_a.reserve(n);
  bead_b.reserve(n);
  groove_sp.reserve(n);

  float s_acc = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) s_acc += len3(spine[i] - spine[i - 1u]);
    const V3 tb = (i == 0u) ? (spine[1] - spine[0])
                            : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u]));
    const V3 tang = norm3(tb);
    const V3 lat_raw = cross3(nz, tang);
    const V3 lat = (len3(lat_raw) > 1e-5f) ? norm3(lat_raw) : norm3(cross3(V3{0.0f, 1.0f, 0.0f}, tang));
    // Periodic lockstitch pucker (~4.2 mm pitch)
    const float pucker = 0.5f + 0.5f * std::sin(s_acc * 1480.0f);
    const float crest = 0.72f + 0.36f * pucker;

    // Anti-plasticine thin flat-felled lap fold (0.42-0.58 mm loft along `nz`, wide along `lat`) + crisp contact shadow groove!
    lap_sp.push_back(spine[i] + lat * (hw * 0.26f) + nz * (0.00034f + 0.00018f * pucker));
    groove_sp.push_back(spine[i] - lat * (hw * 0.88f) - nz * 0.00014f);
    bead_a.push_back(spine[i] - lat * (hw * 0.44f) + nz * (0.00048f + 0.00011f * pucker));
    bead_b.push_back(spine[i] + lat * (hw * 0.76f) + nz * (0.00050f + 0.00011f * pucker));
    // `t_*` = outward normal thickness (`e1 ~ nz`), `r_*` = lateral width (`e2 ~ lat`)!
    t_lap[i] = 0.00044f * (0.88f + 0.24f * pucker);
    r_lap[i] = hw * 0.66f;
    t_thr[i] = 0.00030f * crest;
    r_thr[i] = 0.00036f * crest;
    t_grv[i] = 0.00024f;
    r_grv[i] = hw * 0.22f;
  }

  emit_tube_var_rmf(dst, groove_sp, t_grv, r_grv, 5, false, cloth_mat, joint_id, ao_outer * 0.52f, true, &nz);
  emit_tube_var_rmf(dst, lap_sp, t_lap, r_lap, 6, false, cloth_mat, joint_id, ao_outer * 0.96f, true, &nz);
  emit_tube_var_rmf(dst, bead_a, t_thr, r_thr, 5, false, thread_mat, joint_id, 0.92f, true, &nz);
  emit_tube_var_rmf(dst, bead_b, t_thr, r_thr, 5, false, thread_mat, joint_id, 0.92f, true, &nz);
}

/// Emits a realistic tied drawstring overhand/barrel knot with optional tied bow loops,
/// trailing braided cord tails, and crimped metal/plastic aglets with dome end tips.
void emit_tied_drawstring_knot_and_aglet(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& cord_spine,
    const V3& pull_dir,
    const V3& side_dir,
    const V3& normal_out,
    float cord_radius_m,
    uint8_t cord_mat,
    uint8_t aglet_mat,
    uint8_t joint_id,
    bool with_bow_loops) {
  if (cord_spine.empty()) return;
  const float cr = std::max(0.0006f, cord_radius_m);
  const V3 kp = cord_spine.back();
  const V3 p_dn = norm3(pull_dir);
  const V3 nz = norm3(normal_out);
  V3 sx = side_dir - p_dn * dot3(side_dir, p_dn) - nz * dot3(side_dir, nz);
  sx = (len3(sx) > 1e-5f) ? norm3(sx) : norm3(cross3(p_dn, nz));
  const V3 nz_p = norm3(cross3(sx, p_dn));  // Right-handed `(sx, p_dn, nz_p)`

  // 1. Tightly wrapped overhand/barrel knot helix + pinched dark inner core
  {
    constexpr int kTurnsSeg = 18;
    std::vector<V3> helix;
    helix.reserve(kTurnsSeg + 1);
    const float coil_r = cr * 1.42f;
    const float knot_h = cr * 4.1f;
    for (int k = 0; k <= kTurnsSeg; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(kTurnsSeg);
      const float ang = t * 2.25f * 2.0f * kPi + 0.4f;
      const float dz = (t - 0.5f) * knot_h;
      helix.push_back(kp + p_dn * dz + sx * (std::cos(ang) * coil_r) + nz_p * (std::sin(ang) * coil_r));
    }
    emit_tube(dst, helix, cr * 0.90f, cr * 0.90f, 7, false, cord_mat, joint_id, 0.86f, true);
    // Core shadow cylinder inside knot wrap for deep crease contact shading
    emit_cylinder(dst, kp - p_dn * (cr * 1.9f), kp + p_dn * (cr * 1.9f),
                  cr * 1.30f, cr * 1.22f, 8, true, cord_mat, joint_id, 0.60f);
    // Gathered entry collar where cord enters knot
    emit_cylinder(dst, kp - p_dn * (cr * 2.9f), kp - p_dn * (cr * 1.5f),
                  cr * 0.96f, cr * 1.36f, 8, true, cord_mat, joint_id, 0.80f);
  }

  // 2. Optional twin tied bow ear loops (hoodie/lace bow; each ear stays strictly on its own side `sgn`)
  if (with_bow_loops) {
    for (float sgn : {-1.0f, 1.0f}) {
      constexpr int kBowN = 12;
      std::vector<V3> loop;
      loop.reserve(kBowN + 1);
      for (int k = 0; k <= kBowN; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kBowN);
        const float ang = u * 2.0f * kPi;
        const float lobe = 0.5f - 0.5f * std::cos(ang);       // 0 at ends, 1 at outer bow ear
        const float out_x = sgn * cr * (1.15f + 8.20f * lobe);
        const float droop = -cr * (2.40f * lobe);              // gentle gravity droop of ear
        const float arch  = cr * (1.75f * std::sin(ang) + 0.45f * lobe);
        loop.push_back(kp + sx * out_x + p_dn * droop + nz_p * arch);
      }
      emit_tube(dst, loop, cr * 0.86f, cr * 0.68f, 7, false, cord_mat, joint_id, 0.88f, true);
    }
  }

  // 3. Twin hanging braided tails ending in crimped metal/plastic aglets
  const float tail_len = (with_bow_loops ? cr * 16.5f : cr * 22.0f);
  for (float sgn : {-1.0f, 1.0f}) {
    constexpr int kTailN = 6;
    std::vector<V3> tail;
    tail.reserve(kTailN + 1);
    for (int k = 0; k <= kTailN; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kTailN);
      const float sway = std::sin(u * 2.0f * kPi + (sgn > 0.0f ? 0.3f : 1.1f)) * (cr * 0.85f) * u;
      const float lat_x = sgn * (cr * (1.15f + 2.35f * u)) + sway;
      const float down_y = -(cr * 1.2f + tail_len * u);
      const float z_off = cr * 0.55f * std::sin(u * kPi) + cr * 0.15f;
      tail.push_back(kp + sx * lat_x + p_dn * down_y + nz_p * z_off);
    }
    emit_tube(dst, tail, cr * 0.88f, cr * 0.88f, 6, false, cord_mat, joint_id, 0.86f, true);

    // Crimped aglet sleeve at tail end
    const V3 end_p = tail.back();
    const V3 t_end = norm3(end_p - tail[tail.size() - 2u]);
    const V3 ag0 = end_p - t_end * (cr * 2.2f);
    const V3 ag1 = end_p + t_end * (cr * 4.8f);
    emit_cylinder(dst, ag0, ag1, cr * 1.24f, cr * 1.02f, 10, true, aglet_mat, joint_id, 0.90f);
    // Twin crimped compression ring ridges around aglet barrel
    for (float frac : {0.28f, 0.68f}) {
      const V3 rc = ag0 + (ag1 - ag0) * frac;
      const V3 r0 = rc - t_end * (cr * 0.32f);
      const V3 r1 = rc + t_end * (cr * 0.32f);
      emit_cylinder(dst, r0, r1, cr * 1.36f, cr * 1.36f, 10, true, aglet_mat, joint_id,
                    (frac < 0.5f) ? 0.80f : 0.94f);
    }
    // Polished rounded blunt end tip
    emit_cylinder(dst, ag1 - t_end * (cr * 0.10f), ag1 + t_end * (cr * 1.15f),
                  cr * 0.98f, cr * 0.42f, 10, true, aglet_mat, joint_id, 0.94f);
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
      // Flat bottom tread cap (outward CCW downward normal `-Y`)
      const uint32_t ctr_b = static_cast<uint32_t>(dst.positions.size() / 3u);
      push_vert(dst, {cx, y_ground, 0.5f * (z0 + z1)}, {0, -1, 0}, sole_mat, j_foot, 0.36f);
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        dst.indices.push_back(ctr_b); dst.indices.push_back(sb + static_cast<uint32_t>(s)); dst.indices.push_back(sb + sn);
      }
    }

    // 2. Full Continuous Contoured Leather Boot Upper (v = 0..1: rounded toebox -> instep vamp -> ankle shaft!)
    //    Keeps full forefoot length `z1` well past `y_toe_top` so ZERO dorsal toe skin can ever poke out!
    constexpr int kR = 12;
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    const size_t ib_upper = dst.indices.size();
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
    recompute_submesh_normals_parallel(
        dst, static_cast<size_t>(vb), dst.positions.size() / 3u, ib_upper, dst.indices.size());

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
    // 5 pairs of true criss-cross X-boot laces, metallic brass eyelets & tied boot-lace bow knot!
    for (int li = 0; li < 5; ++li) {
      const float t = static_cast<float>(li) / 4.0f;
      const float ly = (y_toe_top + 0.004f * h_scale) + t * (y_cuff - y_toe_top - 0.018f * h_scale);
      const float lz = (z0 + 0.168f * h_scale) - t * 0.046f * h_scale;
      const float lw = rx * (0.44f - 0.06f * t);
      // Crossed X-lace pair across the instep tongue
      emit_cylinder(dst, {cx - lw, ly, lz + 0.0012f * h_scale},
                    {cx + lw, ly + 0.0055f * h_scale, lz - 0.0025f * h_scale},
                    0.0018f * h_scale, 0.0018f * h_scale, 6, true, sole_mat, j_foot, 0.65f);
      emit_cylinder(dst, {cx + lw, ly, lz + 0.0020f * h_scale},
                    {cx - lw, ly + 0.0055f * h_scale, lz - 0.0032f * h_scale},
                    0.0018f * h_scale, 0.0018f * h_scale, 6, true, sole_mat, j_foot, 0.74f);
      for (float es : {-1.0f, 1.0f}) {
        const V3 ep{cx + es * lw, ly, lz};
        // Brass eyelet flange + dark hollow center hole
        emit_cylinder(dst, ep - V3{0, 0, 0.0022f * h_scale}, ep + V3{0, 0, 0.0028f * h_scale},
                      0.0032f * h_scale, 0.0030f * h_scale, 8, true, eye_mat, j_foot, 0.94f);
        emit_cylinder(dst, ep - V3{0, 0, 0.0005f * h_scale}, ep + V3{0, 0, 0.0034f * h_scale},
                      0.0012f * h_scale, 0.0012f * h_scale, 6, true, sole_mat, j_foot, 0.20f);
      }
    }
    // Tied boot-lace overhand knot + compact bow loops & twin crimped metal aglets at top eyelet!
    {
      const float ly_top = y_cuff - 0.016f * h_scale;
      const float lz_top = z0 + 0.122f * h_scale;
      const float lw_top = rx * 0.38f;
      const std::vector<V3> lace_end = {
          {cx - lw_top, ly_top + 0.004f * h_scale, lz_top},
          {cx - lw_top * 0.35f, ly_top + 0.008f * h_scale, lz_top + 0.004f * h_scale},
          {cx, ly_top + 0.008f * h_scale, lz_top + 0.006f * h_scale},
      };
      emit_tied_drawstring_knot_and_aglet(
          dst, lace_end, {0.0f, -1.0f, 0.10f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.35f, 0.94f},
          0.0022f * h_scale, sole_mat, eye_mat, j_foot, true);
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
  const float belt_rad = (is_slim_canvas ? 0.0022f : 0.0044f) * h_scale;
  const float belt_h   = (is_slim_canvas ? 0.0155f : 0.0195f) * h_scale;
  const uint8_t belt_jid = is_slim_canvas ? 0u : 1u;
  emit_tube(dst, ring, belt_rad, belt_h, 8, true,
            static_cast<uint8_t>(BoneMaterialKind::GearLeather), belt_jid, belt_ao);

  // Tailored twin edge-stitch piping & central stitch groove running around the leather waist belt
  {
    std::vector<V3> top_st, bot_st;
    top_st.reserve(kS);
    bot_st.reserve(kS);
    const float edge_r = (is_slim_canvas ? 0.00072f : 0.00095f) * h_scale;
    for (int i = 0; i < kS; ++i) {
      const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
      const float rr = r_bin[static_cast<size_t>(i)] + extra_clr_m * h_scale + belt_rad * 0.78f;
      const float sx = std::sin(a), sz = std::cos(a);
      top_st.push_back({sx * rr, y_b + belt_h * 0.64f, z_ctr + sz * rr});
      bot_st.push_back({sx * rr, y_b - belt_h * 0.64f, z_ctr + sz * rr});
    }
    emit_tube(dst, top_st, edge_r, edge_r * 0.85f, 5, true,
              static_cast<uint8_t>(BoneMaterialKind::GearLeather), belt_jid, std::min(0.95f, belt_ao + 0.06f));
    emit_tube(dst, bot_st, edge_r, edge_r * 0.85f, 5, true,
              static_cast<uint8_t>(BoneMaterialKind::GearLeather), belt_jid, std::min(0.95f, belt_ao + 0.06f));
  }

  if (emit_buckle) {
    const float r_front = r_bin[kS / 2] + (extra_clr_m + 0.0052f) * h_scale;
    const V3 bc{0.0f, y_b, z_ctr + r_front};
    const uint8_t m_hw = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
    // Open-frame rectangular brushed-metal belt buckle (4 sculpted frame bars + center prong bar!)
    const float bw = 0.025f * h_scale;
    const float bh = 0.022f * h_scale;
    const float bar_t = 0.0032f * h_scale;
    const float bar_z = 0.0038f * h_scale;
    // Top & bottom horizontal frame rails
    emit_box(dst, bc + V3{0.0f, bh, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {bw, bar_t, bar_z}, m_hw, 1u, 0.92f);
    emit_box(dst, bc + V3{0.0f, -bh, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {bw, bar_t, bar_z}, m_hw, 1u, 0.88f);
    // Left & right vertical frame rails
    emit_box(dst, bc + V3{-bw + bar_t, 0.0f, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {bar_t, bh + bar_t, bar_z}, m_hw, 1u, 0.90f);
    emit_box(dst, bc + V3{bw - bar_t, 0.0f, 0.0f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {bar_t, bh + bar_t, bar_z}, m_hw, 1u, 0.90f);
    // Center vertical buckle prong bar + beveled keeper tongue
    emit_box(dst, bc + V3{-bw * 0.18f, 0.0f, bar_z * 0.40f}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {bar_t * 0.85f, bh, bar_t * 0.80f}, m_hw, 1u, 0.95f);
    // Keepers loop flanking belt front
    for (float sx : {-1.0f, 1.0f}) {
      const float ka = sx * 0.34f;
      const float kr = r_bin[static_cast<size_t>(kS / 2 + static_cast<int>(sx * 6))] +
                       (extra_clr_m + 0.0038f) * h_scale;
      const V3 kc{std::sin(ka) * kr, y_b, z_ctr + std::cos(ka) * kr};
      emit_box(dst, kc, {std::cos(ka), 0.0f, -std::sin(ka)}, {0, 1, 0}, {std::sin(ka), 0.0f, std::cos(ka)},
               {0.0034f * h_scale, belt_h * 0.98f, 0.0028f * h_scale},
               static_cast<uint8_t>(BoneMaterialKind::GearLeather), belt_jid, belt_ao * 0.94f);
    }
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
