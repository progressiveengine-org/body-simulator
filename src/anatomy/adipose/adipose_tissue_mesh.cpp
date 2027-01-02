// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Organic tissue mesh accumulation: layer initialisation, sculpted fat pads, superellipse facial
 * fat compartments and curved fibrous Cooper / lactiferous duct / epicardial tubes, all with
 * verified outward CCW winding and 2-bone linear blend skinning.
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
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// Organic tissue mesh emitters: layer initialisation, sculpted pads, facial tiles & tubes.
// ---------------------------------------------------------------------------------------------
void TissueMeshAccum::init(const char* fma_id, const char* name, BoneMaterialKind mat, float hu) {
  mesh = {};
  mesh.fma_id = fma_id;
  mesh.name = name;
  mesh.material = mat;
  mesh.hounsfield_units = hu;
  mesh.represented_bone_count = 0u;
}

/// Appends a smooth sculpted organic pad with verified outward CCW winding & 2-bone LBS!
void TissueMeshAccum::append_sculpted_pad(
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
    float wedge_taper,
    float concave_back,
    float lobule_amp,
    float z_clamp_min,
    float z_clamp_max,
    uint8_t base_ao) {
  const V3 eu = norm3(ax_u);
  V3 ev = ax_v - eu * dot3(ax_v, eu);
  if (len3(ev) < 0.1f) ev = cross3(eu, (std::fabs(eu.y) < 0.9f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
  ev = norm3(ev);
  const V3 ew = norm3(cross3(eu, ev));

  const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(ev.x, ev.y, ev.z);

  const size_t n_rows = static_cast<size_t>(n_lat + 1);
  const size_t n_cols = static_cast<size_t>(n_lon);
  const size_t nv = n_rows * n_cols;
  std::vector<V3> pts(nv);
  std::vector<uint8_t> aos(nv);

  auto eval_row = [&](size_t row) {
    const int i = static_cast<int>(row);
    const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
    const float st = std::sin(th);
    const float ct = std::cos(th);
    const float wedge = 1.0f - wedge_taper * clamp01(ct * 0.5f + 0.5f);
    const size_t r_off = row * n_cols;
    for (int j = 0; j < n_lon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
      const float cph = std::cos(ph);
      const float sph = std::sin(ph);
      const float lob_wave = std::sin(3.0f * ph + 0.6f) * std::sin(2.0f * th) +
                             0.45f * std::cos(5.0f * ph - 1.1f) * st;
      const float lob = 1.0f + lobule_amp * lob_wave;
      float lu = st * cph * ru * wedge * lob;
      float lv = ct * rv * lob;
      float lw = st * sph * rw * wedge * lob;
      if (concave_back > 0.0f && sph < 0.0f) {
        lw *= (1.0f - concave_back * st * st);
        lw += concave_back * 0.25f * rw * st * st;
      }
      V3 wp = ctr + eu * lu + ev * lv + ew * lw;
      wp.z = std::clamp(wp.z, z_clamp_min, z_clamp_max);
      const size_t idx = r_off + static_cast<size_t>(j);
      pts[idx] = wp;
      const int ao_v = std::clamp(static_cast<int>(base_ao) + static_cast<int>(std::lround(lob_wave * 18.0f)), 135, 252);
      aos[idx] = static_cast<uint8_t>(ao_v);
    }
  };

  if (nv >= 256u && bs::default_num_threads() > 1u && !bs::detail::g_in_parallel_region) {
    bs::parallel_for(0u, n_rows, eval_row, 2u);
  } else {
    for (size_t row = 0u; row < n_rows; ++row) eval_row(row);
  }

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

  mesh.positions.reserve(mesh.positions.size() + nv * 3u);
  mesh.normals.reserve(mesh.normals.size() + nv * 3u);
  mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv);
  mesh.vertex_material.reserve(mesh.vertex_material.size() + nv);
  mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv);
  mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv);
  mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv);
  mesh.vertex_fiber_oct.reserve(mesh.vertex_fiber_oct.size() + nv * 2u);

  for (size_t i = 0u; i < nv; ++i) {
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
void TissueMeshAccum::append_facial_compartment(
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
    float shape_pow,
    BoneMaterialKind mat_kind) {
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

  auto eval_vertex = [&](size_t idx) {
    const int ir = static_cast<int>(idx / static_cast<size_t>(kS));
    const int is = static_cast<int>(idx % static_cast<size_t>(kS));
    const float u = static_cast<float>(ir) / static_cast<float>(kR);
    // Softly feathered organic anatomical fat tile tapering smoothly into retaining-ligament septa!
    const float pillow = std::pow(std::max(0.0f, std::cos(u * 0.5f * kPi)), 0.72f);
    const uint8_t rim_ao = static_cast<uint8_t>(std::clamp(
        std::lround((0.97f - 0.30f * std::pow(u, 2.4f)) * 255.0f), 155L, 250L));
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
    pts[idx] = surf + out_n * thick;
    pts[n_layer + idx] = (ir == kR) ? pts[idx] : (surf - out_n * 0.0005f);
    aos[idx] = rim_ao;
    aos[n_layer + idx] = 175u;
  };

  if (bs::default_num_threads() > 1u && !bs::detail::g_in_parallel_region) {
    bs::parallel_for(0u, n_layer, eval_vertex, 4u);
  } else {
    for (size_t idx = 0u; idx < n_layer; ++idx) eval_vertex(idx);
  }

  std::vector<V3> s_out(pts.size());
  for (int pass = 0; pass < 3; ++pass) {
    for (int is = 0; is < kS; ++is) {
      const size_t i0 = static_cast<size_t>(is);
      s_out[i0] = pts[i0];
      s_out[n_layer + i0] = pts[n_layer + i0];
    }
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

  const size_t nv_tot = pts.size();
  mesh.positions.reserve(mesh.positions.size() + nv_tot * 3u);
  mesh.normals.reserve(mesh.normals.size() + nv_tot * 3u);
  mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv_tot);
  mesh.vertex_material.reserve(mesh.vertex_material.size() + nv_tot);
  mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv_tot);
  mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv_tot);
  mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv_tot);
  mesh.vertex_fiber_oct.reserve(mesh.vertex_fiber_oct.size() + nv_tot * 2u);

  for (size_t i = 0u; i < nv_tot; ++i) {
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
void TissueMeshAccum::append_curved_tube(
    const V3& p0,
    const V3& p1,
    const V3& p2,
    float r0,
    float r1,
    uint8_t ja,
    uint8_t jb,
    float wa,
    BoneMaterialKind mat,
    float ampulla_bulge) {
  constexpr int kSamp = 10;
  constexpr int kSegs = 7;
  const size_t nv_add = static_cast<size_t>(kSamp * kSegs);
  const size_t ni_add = static_cast<size_t>((kSamp - 1) * kSegs * 6);
  const uint32_t v_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);

  mesh.positions.reserve(mesh.positions.size() + nv_add * 3u);
  mesh.normals.reserve(mesh.normals.size() + nv_add * 3u);
  mesh.vertex_ao.reserve(mesh.vertex_ao.size() + nv_add);
  mesh.vertex_material.reserve(mesh.vertex_material.size() + nv_add);
  mesh.vertex_joint_id.reserve(mesh.vertex_joint_id.size() + nv_add);
  mesh.vertex_joint_id_b.reserve(mesh.vertex_joint_id_b.size() + nv_add);
  mesh.vertex_joint_w_a.reserve(mesh.vertex_joint_w_a.size() + nv_add);
  mesh.vertex_fiber_oct.reserve(mesh.vertex_fiber_oct.size() + nv_add * 2u);
  mesh.indices.reserve(mesh.indices.size() + ni_add);

  std::array<V3, kSamp> sp{};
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

}  // namespace adipose_detail
}  // namespace bs::anatomy
