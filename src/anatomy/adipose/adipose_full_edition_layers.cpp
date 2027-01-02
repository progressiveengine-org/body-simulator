// SPDX-License-Identifier: AGPL-3.0-only
/**
 * FULL-edition layer builders, compiled only when `BS_EDITION_FULL == 1`:
 *   - `append_verified_grid_surface`: `n_u x n_v` parametric surface grid with explicitly
 *     checked outward CCW winding, smooth area-weighted normals and organic baked AO.
 *   - `build_adult_perineal_genital_layer`: high-resolution external perineal & genital
 *     anatomy (`Adipose_PerinealGenital`, `FMA20462`) dynamically anchored to the LIVE
 *     sculpted `pts_sat_intact` perineal arch, strictly adults 18-95y.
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
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "core/parallel_for.h"
#endif

namespace bs::anatomy {
namespace adipose_detail {

// ---------------------------------------------------------------------------------------------
// FULL edition only (`BS_EDITION_FULL == 1`): verified parametric grid surfaces and the
// high-resolution clinical adult external perineal & genital adipose-mucosal anatomy.
// ---------------------------------------------------------------------------------------------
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

  const bool use_par = (nv >= 4096u);
  // Auto-detect winding consistency against `out_refs` when active (deterministic row-parallel reduction).
  double winding_dot = 0.0;
  if (!is_collapsed) {
    const size_t n_u_quads = static_cast<size_t>(n_u - 1);
    std::vector<double> row_dots(n_u_quads, 0.0);
    auto eval_rows = [&](size_t b, size_t e) {
      for (size_t iu_s = b; iu_s < e; ++iu_s) {
        const int iu = static_cast<int>(iu_s);
        double row_sum = 0.0;
        for (int iv = 0; iv < v_quads; ++iv) {
          const int ivn = (iv + 1) % n_v;
          const size_t a = static_cast<size_t>(iu * n_v + iv);
          const size_t bb = static_cast<size_t>(iu * n_v + ivn);
          const size_t c = static_cast<size_t>((iu + 1) * n_v + iv);
          const V3 fn = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
          const V3 ravg = out_refs[a] + out_refs[bb] + out_refs[c];
          row_sum += static_cast<double>(dot3(fn, ravg));
        }
        row_dots[iu_s] = row_sum;
      }
    };
    if (use_par) {
      bs::parallel_for_range(0u, n_u_quads, eval_rows, 16u);
    } else {
      eval_rows(0u, n_u_quads);
    }
    for (double rd : row_dots) winding_dot += rd;
  }
  const bool flip_w = (!is_collapsed && winding_dot < 0.0);

  const size_t n_u_quads = static_cast<size_t>(n_u - 1);
  const size_t nq = n_u_quads * static_cast<size_t>(v_quads);
  const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
  const size_t i_base = acc.mesh.indices.size();

  // Pass 1: Face cross-product computation and triangle index emission.
  std::vector<V3> fcr(nq * 2u);
  acc.mesh.indices.resize(i_base + nq * 6u);
  auto build_quads = [&](size_t b, size_t e) {
    for (size_t iu_s = b; iu_s < e; ++iu_s) {
      const int iu = static_cast<int>(iu_s);
      for (int iv = 0; iv < v_quads; ++iv) {
        const int ivn = (iv + 1) % n_v;
        const uint32_t a = static_cast<uint32_t>(iu * n_v + iv);
        const uint32_t bb = static_cast<uint32_t>(iu * n_v + ivn);
        const uint32_t c = static_cast<uint32_t>((iu + 1) * n_v + iv);
        const uint32_t d = static_cast<uint32_t>((iu + 1) * n_v + ivn);
        const uint32_t q_fwd[6] = {a, bb, d, a, d, c};
        const uint32_t q_rev[6] = {a, d, bb, a, c, d};
        const uint32_t* qt = flip_w ? q_rev : q_fwd;
        const size_t q = iu_s * static_cast<size_t>(v_quads) + static_cast<size_t>(iv);
        for (int t = 0; t < 2; ++t) {
          const uint32_t t0 = qt[t * 3 + 0];
          const uint32_t t1 = qt[t * 3 + 1];
          const uint32_t t2 = qt[t * 3 + 2];
          fcr[q * 2u + static_cast<size_t>(t)] = cross3(pts[t1] - pts[t0], pts[t2] - pts[t0]);
          acc.mesh.indices[i_base + q * 6u + static_cast<size_t>(t * 3 + 0)] = v_base + t0;
          acc.mesh.indices[i_base + q * 6u + static_cast<size_t>(t * 3 + 1)] = v_base + t1;
          acc.mesh.indices[i_base + q * 6u + static_cast<size_t>(t * 3 + 2)] = v_base + t2;
        }
      }
    }
  };
  if (use_par) {
    bs::parallel_for_range(0u, n_u_quads, build_quads, 16u);
  } else {
    build_quads(0u, n_u_quads);
  }

  // Pass 2: Deterministic per-vertex normal gather (exact ascending quad order -> 0-ULP 1T == 8T)
  // and direct scatter of vertex positions, normals, AO, skinning, and fiber tangent attributes.
  const uint8_t mat_u8 = static_cast<uint8_t>(mat);
  const auto f_oct = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  const size_t total_v = static_cast<size_t>(v_base) + nv;
  acc.mesh.positions.resize(total_v * 3u);
  acc.mesh.normals.resize(total_v * 3u);
  acc.mesh.vertex_ao.resize(total_v);
  acc.mesh.vertex_material.resize(total_v);
  acc.mesh.vertex_joint_id.resize(total_v);
  acc.mesh.vertex_joint_id_b.resize(total_v);
  acc.mesh.vertex_joint_w_a.resize(total_v);
  acc.mesh.vertex_fiber_oct.resize(total_v * 2u);

  auto gather_verts = [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const int iu = static_cast<int>(i) / n_v;
      const int iv = static_cast<int>(i) % n_v;
      const uint32_t vi_u32 = static_cast<uint32_t>(i);

      int qu_list[2];
      int n_qu = 0;
      if (iu > 0) qu_list[n_qu++] = iu - 1;
      if (iu + 1 < n_u) qu_list[n_qu++] = iu;

      int qv_list[2];
      int n_qv = 0;
      if (!wrap_v) {
        if (iv > 0) qv_list[n_qv++] = iv - 1;
        if (iv < v_quads) qv_list[n_qv++] = iv;
      } else if (n_v == 1) {
        qv_list[n_qv++] = 0;
      } else if (iv == 0) {
        qv_list[n_qv++] = 0;
        qv_list[n_qv++] = n_v - 1;
      } else {
        qv_list[n_qv++] = iv - 1;
        qv_list[n_qv++] = iv;
      }

      V3 acc_n{0.0f, 0.0f, 0.0f};
      for (int ui = 0; ui < n_qu; ++ui) {
        const int qu = qu_list[ui];
        for (int vi_q = 0; vi_q < n_qv; ++vi_q) {
          const int qv = qv_list[vi_q];
          const int ivn = (qv + 1) % n_v;
          const uint32_t a = static_cast<uint32_t>(qu * n_v + qv);
          const uint32_t bb = static_cast<uint32_t>(qu * n_v + ivn);
          const uint32_t c = static_cast<uint32_t>((qu + 1) * n_v + qv);
          const uint32_t d = static_cast<uint32_t>((qu + 1) * n_v + ivn);
          const uint32_t q_fwd[6] = {a, bb, d, a, d, c};
          const uint32_t q_rev[6] = {a, d, bb, a, c, d};
          const uint32_t* qt = flip_w ? q_rev : q_fwd;
          const size_t q = static_cast<size_t>(qu) * static_cast<size_t>(v_quads) + static_cast<size_t>(qv);
          for (int t = 0; t < 2; ++t) {
            const V3& fn = fcr[q * 2u + static_cast<size_t>(t)];
            if (qt[t * 3 + 0] == vi_u32) acc_n = acc_n + fn;
            if (qt[t * 3 + 1] == vi_u32) acc_n = acc_n + fn;
            if (qt[t * 3 + 2] == vi_u32) acc_n = acc_n + fn;
          }
        }
      }

      const V3 vn = (len3(acc_n) > 1e-9f) ? norm3(acc_n) : norm3(out_refs[i]);
      const size_t dst = static_cast<size_t>(v_base) + i;
      acc.mesh.positions[dst * 3u + 0u] = pts[i].x;
      acc.mesh.positions[dst * 3u + 1u] = pts[i].y;
      acc.mesh.positions[dst * 3u + 2u] = pts[i].z;
      acc.mesh.normals[dst * 3u + 0u] = vn.x;
      acc.mesh.normals[dst * 3u + 1u] = vn.y;
      acc.mesh.normals[dst * 3u + 2u] = vn.z;
      acc.mesh.vertex_ao[dst] = aos[i];
      acc.mesh.vertex_material[dst] = mat_u8;
      acc.mesh.vertex_joint_id[dst] = j_a;
      acc.mesh.vertex_joint_id_b[dst] = j_b;
      acc.mesh.vertex_joint_w_a[dst] = w_a;
      acc.mesh.vertex_fiber_oct[dst * 2u + 0u] = f_oct[0];
      acc.mesh.vertex_fiber_oct[dst * 2u + 1u] = f_oct[1];
    }
  };
  if (use_par) {
    bs::parallel_for_range(0u, nv, gather_verts, 1024u);
  } else {
    gather_verts(0u, nv);
  }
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

  // Precompute male anchor query bands upfront so all 3 live anterior-contour max-Z scans
  // AND the flat XYZ SAT packing fuse into ONE single parallel pass over `n_sat` (1T == 8T bit-exact).
  const float len_sc = std::clamp(static_cast<float>(ph.male_flaccid_length_scale), 0.65f, 1.45f);
  const float gir_sc = std::clamp(static_cast<float>(ph.male_flaccid_girth_scale), 0.75f, 1.35f);
  const float scr_sc = std::clamp(static_cast<float>(ph.scrotal_fullness_scale), 0.65f, 1.45f);
  const float y_root = sym_c.y - 0.028f * st_scale;
  const float scr_h = 0.072f * scr_sc * st_scale;
  const float scr_w = 0.0285f * scr_sc * st_scale;
  const float scr_d = 0.0235f * scr_sc * st_scale;
  const float scr_y_top = y_root - 0.020f * st_scale;
  const float scr_y_ctr = scr_y_top - 0.50f * scr_h;

  std::vector<float> sat_flat(n_sat * 3u);
  float z_pub = sym_c.z + 0.032f * st_scale;
  float z_thg = z_pub - 0.022f * st_scale;
  float z_scr_bed = z_pub - 0.022f * st_scale;
  {
    constexpr size_t kBlock = 2048u;
    const size_t n_blocks = (n_sat > 0u) ? ((n_sat + kBlock - 1u) / kBlock) : 0u;
    struct BlockMax3 {
      float pub_z = -1e9f, thg_z = -1e9f, bed_z = -1e9f;
      uint8_t pub_h = 0u, thg_h = 0u, bed_h = 0u;
    };
    std::vector<BlockMax3> bmax(n_blocks);
    const float x_pub_lim = 0.024f * st_scale;
    const float y_pub_lim = 0.014f * st_scale;
    const float z_pub_min = 0.010f * st_scale;
    const float x_thg_lim = 0.022f * st_scale;
    const float y_thg_lo = y_root - 0.105f * st_scale;
    const float y_thg_hi = y_root - 0.025f * st_scale;

    auto scan_pack = [&](size_t bb, size_t ee) {
      for (size_t bi = bb; bi < ee; ++bi) {
        const size_t i0 = bi * kBlock;
        const size_t i1 = std::min(n_sat, i0 + kBlock);
        BlockMax3 bm{};
        for (size_t i = i0; i < i1; ++i) {
          const V3& p = pts_sat_intact[i];
          sat_flat[i * 3u + 0u] = p.x;
          sat_flat[i * 3u + 1u] = p.y;
          sat_flat[i * 3u + 2u] = p.z;
          const uint8_t pr = has_pr ? pr_clean[i] : 0u;
          const float ax = std::fabs(p.x);
          if ((!has_pr || pr == 0u) && ax <= x_pub_lim && p.z >= z_pub_min) {
            if (std::fabs(p.y - y_root) <= y_pub_lim && (!bm.pub_h || p.z > bm.pub_z)) {
              bm.pub_z = p.z; bm.pub_h = 1u;
            }
            if (std::fabs(p.y - scr_y_ctr) <= y_pub_lim && (!bm.bed_h || p.z > bm.bed_z)) {
              bm.bed_z = p.z; bm.bed_h = 1u;
            }
          }
          if ((!has_pr || pr == 3u || pr == 4u) && ax <= x_thg_lim && p.y >= y_thg_lo && p.y <= y_thg_hi) {
            if (!bm.thg_h || p.z > bm.thg_z) {
              bm.thg_z = p.z; bm.thg_h = 1u;
            }
          }
        }
        bmax[bi] = bm;
      }
    };
    if (n_sat >= 4096u) {
      bs::parallel_for_range(0u, n_blocks, scan_pack, 1u);
    } else if (n_blocks > 0u) {
      scan_pack(0u, n_blocks);
    }
    bool pub_h = false, thg_h = false, bed_h = false;
    float pub_z = -1e9f, thg_z = -1e9f, bed_z = -1e9f;
    for (const auto& bm : bmax) {
      if (bm.pub_h && (!pub_h || bm.pub_z > pub_z)) { pub_z = bm.pub_z; pub_h = true; }
      if (bm.thg_h && (!thg_h || bm.thg_z > thg_z)) { thg_z = bm.thg_z; thg_h = true; }
      if (bm.bed_h && (!bed_h || bm.bed_z > bed_z)) { bed_z = bm.bed_z; bed_h = true; }
    }
    if (pub_h) z_pub = pub_z;
    z_thg = thg_h ? thg_z : (z_pub - 0.022f * st_scale);
    z_scr_bed = bed_h ? bed_z : (z_pub - 0.022f * st_scale);
  }

  // ----------------------------------------------------------------------------------------------
  // PART A: FEMALE EXTERNAL PELVIC & PERINEAL SOFT-TISSUE COMPLEX
  // ----------------------------------------------------------------------------------------------
  {
    PerinealPelvicAnchors anchors{};
    anchors.symphysis_center = {sym_c.x, sym_c.y, sym_c.z};
    anchors.pelvis_center = {pelv_c.x, pelv_c.y, pelv_c.z};
    anchors.collapse_center = {collapse_ctr.x, collapse_ctr.y, collapse_ctr.z};
    anchors.sat_positions_xyz = sat_flat.empty() ? nullptr : sat_flat.data();
    anchors.sat_vertex_count = n_sat;
    anchors.sat_part_regions = has_pr ? pr_clean.data() : nullptr;

    FemalePerinealOptions fopt{};
    fopt.age_years = age_y;
    fopt.stature_scale = st_scale;
    fopt.phenotype = ph;
    fopt.pelvis_joint_id = j_pe;
    fopt.collapse_to_homologue = is_male;

    const FemalePerinealBuildResult fb = build_female_external_perineal_anatomy(fopt, anchors);
    const size_t nv_f = fb.mesh.positions.size() / 3u;
    if (nv_f > 0u && !fb.mesh.indices.empty()) {
      const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      acc.mesh.positions.insert(acc.mesh.positions.end(), fb.mesh.positions.begin(), fb.mesh.positions.end());
      acc.mesh.normals.insert(acc.mesh.normals.end(), fb.mesh.normals.begin(), fb.mesh.normals.end());
      acc.mesh.vertex_ao.insert(acc.mesh.vertex_ao.end(), fb.mesh.vertex_ao.begin(), fb.mesh.vertex_ao.end());
      acc.mesh.vertex_material.insert(acc.mesh.vertex_material.end(), fb.mesh.vertex_material.begin(), fb.mesh.vertex_material.end());
      acc.mesh.vertex_joint_id.insert(acc.mesh.vertex_joint_id.end(), fb.mesh.vertex_joint_id.begin(), fb.mesh.vertex_joint_id.end());
      acc.mesh.vertex_joint_id_b.insert(acc.mesh.vertex_joint_id_b.end(), fb.mesh.vertex_joint_id_b.begin(), fb.mesh.vertex_joint_id_b.end());
      acc.mesh.vertex_joint_w_a.insert(acc.mesh.vertex_joint_w_a.end(), fb.mesh.vertex_joint_w_a.begin(), fb.mesh.vertex_joint_w_a.end());
      acc.mesh.vertex_fiber_oct.insert(acc.mesh.vertex_fiber_oct.end(), fb.mesh.vertex_fiber_oct.begin(), fb.mesh.vertex_fiber_oct.end());
      if (fb.mesh.vertex_uv.size() == nv_f * 2u) {
        if (acc.mesh.vertex_uv.size() < static_cast<size_t>(v_base) * 2u) {
          const size_t pad_v = static_cast<size_t>(v_base) - acc.mesh.vertex_uv.size() / 2u;
          acc.mesh.vertex_uv.reserve(acc.mesh.vertex_uv.size() + (pad_v + nv_f) * 2u);
          for (size_t pv = 0u; pv < pad_v; ++pv) { acc.mesh.vertex_uv.push_back(0.110f); acc.mesh.vertex_uv.push_back(0.684f); }
        }
        acc.mesh.vertex_uv.insert(acc.mesh.vertex_uv.end(), fb.mesh.vertex_uv.begin(), fb.mesh.vertex_uv.end());
      }
      const size_t i_base = acc.mesh.indices.size();
      const size_t ni_f = fb.mesh.indices.size();
      acc.mesh.indices.resize(i_base + ni_f);
      auto offset_idx = [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) acc.mesh.indices[i_base + k] = v_base + fb.mesh.indices[k];
      };
      if (ni_f >= 16384u) {
        bs::parallel_for_range(0u, ni_f, offset_idx, 4096u);
      } else {
        offset_idx(0u, ni_f);
      }
      structs_built += fb.structures_built;
    }
  }

  // ----------------------------------------------------------------------------------------------
  // PART B: MALE EXTERNAL GENITAL COMPLEX (3 independent surface grids built in 1 parallel barrier)
  // ----------------------------------------------------------------------------------------------
  {
    const bool m_col = !is_male;
    const float scr_z_ctr = std::max(z_scr_bed + 0.004f * st_scale, z_thg + scr_d * 0.56f);
    const float scr_z_ant = scr_z_ctr + scr_d;

    const float pen_len = 0.0916f * len_sc * st_scale;
    const float pen_r   = 0.0148f * gir_sc * st_scale;
    const float shaft_front_z = std::max(z_pub + 0.018f * st_scale, scr_z_ant + pen_r * 0.62f);
    const V3 p0{0.0f, y_root + 0.002f * st_scale, z_pub - 0.015f * st_scale};
    const V3 p1{0.0f, y_root - 0.012f * st_scale, z_pub + 0.018f * st_scale};
    const V3 p2{0.0f, y_root - 0.54f * pen_len,   shaft_front_z};
    const V3 p3{0.0f, y_root - 0.96f * pen_len,   shaft_front_z - pen_r * 0.20f};

    auto eval_penis_bezier = [&](float t, V3& pt, V3& tang) {
      const float om = 1.0f - t;
      pt = p0 * (om * om * om) + p1 * (3.0f * om * om * t) + p2 * (3.0f * om * t * t) + p3 * (t * t * t);
      const V3 d = (p1 - p0) * (3.0f * om * om) + (p2 - p1) * (6.0f * om * t) + (p3 - p2) * (3.0f * t * t);
      tang = norm3(d);
    };

    const V3 sc_ctr{0.0f, scr_y_ctr, scr_z_ctr};
    std::array<TissueMeshAccum, 3> male_slots{};
    bs::parallel_for(0u, 3u, [&](size_t part_idx) {
      if (part_idx == 0u) {
        constexpr int kU1 = 24, kV1 = 28;
        constexpr size_t kN1 = static_cast<size_t>(kU1 * kV1);
        std::vector<V3> pts(kN1), refs(kN1);
        std::vector<uint8_t> aos(kN1, 218u);
        for (int iu = 0; iu < kU1; ++iu) {
          const float u = static_cast<float>(iu) / static_cast<float>(kU1 - 1);
          const float th = kPi * (0.04f + 0.92f * u);
          const float st = std::sin(th);
          const float ct = std::cos(th);
          const float pear = 0.62f + 0.44f * smoothstep01(0.18f, 0.72f, u);
          for (int iv = 0; iv < kV1; ++iv) {
            const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV1);
            const float cph = std::cos(ph_v);
            const float sph = std::sin(ph_v);
            const float left_w = smoothstep01(-0.15f, 0.55f, cph);
            const float left_drop = -0.0060f * scr_sc * st_scale * left_w * smoothstep01(0.25f, 0.90f, u);
            const float raphe_w = std::exp(-std::pow(cph / 0.22f, 2.0f)) * smoothstep01(0.20f, 0.85f, u);
            const float rugae = 1.0f + 0.022f * std::sin(u * 14.0f * kPi + 0.6f * cph) * st;
            const float lx = st * cph * scr_w * pear * rugae;
            const float ly = ct * (0.50f * scr_h) + left_drop + 0.0032f * raphe_w * st_scale;
            const float lz = st * sph * scr_d * pear * (1.0f - 0.14f * raphe_w) * rugae;
            const size_t idx = static_cast<size_t>(iu * kV1 + iv);
            if (m_col) {
              pts[idx] = collapse_ctr + V3{lx, ly, lz} * 0.015f;
              refs[idx] = norm3({cph * st, ct, sph * st});
              aos[idx] = 200u;
            } else {
              V3 wp = sc_ctr + V3{lx, ly, lz};
              if (u < 0.26f && sph < 0.15f) wp.z -= 0.008f * (1.0f - u / 0.26f) * st_scale;
              pts[idx] = wp;
              refs[idx] = norm3(wp - sc_ctr);
              const float ao_f = 0.90f - 0.28f * raphe_w - 0.16f * clamp01(-sph) - 0.14f * smoothstep01(0.0f, 0.28f, 1.0f - u);
              aos[idx] = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 108L, 240L));
            }
          }
        }
        append_verified_grid_surface(male_slots[0], pts, refs, aos, kU1, kV1, true,
                                     BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      } else if (part_idx == 1u) {
        constexpr int kU2 = 24, kV2 = 24;
        constexpr size_t kN2 = static_cast<size_t>(kU2 * kV2);
        std::vector<V3> pts(kN2), refs(kN2);
        std::vector<uint8_t> aos(kN2, 228u);
        for (int iu = 0; iu < kU2; ++iu) {
          const float uf = static_cast<float>(iu) / static_cast<float>(kU2 - 1);
          const float t = uf * 0.76f;
          V3 pc{}, ta{};
          eval_penis_bezier(t, pc, ta);
          const V3 ex{1.0f, 0.0f, 0.0f};
          const V3 ed = norm3(cross3(ta, ex));
          const float r_prof = pen_r * (1.05f - 0.08f * smoothstep01(0.0f, 0.28f, uf) - 0.07f * smoothstep01(0.84f, 1.0f, uf));
          for (int iv = 0; iv < kV2; ++iv) {
            const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV2);
            const float cph = std::cos(ph_v);
            const float sph = std::sin(ph_v);
            const float rx = r_prof * 0.97f;
            const float rd = r_prof * (sph < 0.0f ? 1.04f : 0.96f);
            const V3 off = ex * (cph * rx) + ed * (sph * rd);
            const size_t idx = static_cast<size_t>(iu * kV2 + iv);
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
        append_verified_grid_surface(male_slots[1], pts, refs, aos, kU2, kV2, true,
                                     BoneMaterialKind::SubcutaneousAdipose, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      } else {
        constexpr int kU3 = 18, kV3 = 24;
        constexpr size_t kN3 = static_cast<size_t>(kU3 * kV3);
        std::vector<V3> pts(kN3), refs(kN3);
        std::vector<uint8_t> aos(kN3, 220u);
        for (int iu = 0; iu < kU3; ++iu) {
          const float uf = static_cast<float>(iu) / static_cast<float>(kU3 - 1);
          for (int iv = 0; iv < kV3; ++iv) {
            const float ph_v = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV3);
            const float cph = std::cos(ph_v);
            const float sph = std::sin(ph_v);
            const float t_start = 0.745f - 0.022f * sph;
            const float t = t_start + (1.0f - t_start) * uf;
            V3 pc{}, ta{};
            eval_penis_bezier(t, pc, ta);
            const V3 ex{1.0f, 0.0f, 0.0f};
            const V3 ed = norm3(cross3(ta, ex));
            const float corona_swell = 1.0f + (0.075f + 0.030f * clamp01(sph)) * std::exp(-std::pow((uf - 0.22f) / 0.20f, 2.0f));
            const float neck_join = 0.91f + 0.11f * smoothstep01(0.0f, 0.22f, uf);
            const float dome = (uf < 0.22f)
                                   ? neck_join
                                   : std::pow(std::max(0.012f, std::cos((uf - 0.22f) / 0.78f * 0.5f * kPi)), 0.44f);
            const float rx = pen_r * 0.96f * corona_swell * dome;
            const float rd = pen_r * 1.02f * corona_swell * dome;
            const V3 off = ex * (cph * rx) + ed * (sph * rd);
            const size_t idx = static_cast<size_t>(iu * kV3 + iv);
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
        append_verified_grid_surface(male_slots[2], pts, refs, aos, kU3, kV3, true,
                                     BoneMaterialKind::LipMucosa, j_pe, j_pe, 1.0f, {0.0f, -1.0f, 0.0f}, m_col);
      }
    }, 1u);

    for (size_t s = 0u; s < 3u; ++s) {
      const auto& sm = male_slots[s].mesh;
      if (sm.positions.empty() || sm.indices.empty()) continue;
      const uint32_t v_base = static_cast<uint32_t>(acc.mesh.positions.size() / 3u);
      acc.mesh.positions.insert(acc.mesh.positions.end(), sm.positions.begin(), sm.positions.end());
      acc.mesh.normals.insert(acc.mesh.normals.end(), sm.normals.begin(), sm.normals.end());
      acc.mesh.vertex_ao.insert(acc.mesh.vertex_ao.end(), sm.vertex_ao.begin(), sm.vertex_ao.end());
      acc.mesh.vertex_material.insert(acc.mesh.vertex_material.end(), sm.vertex_material.begin(), sm.vertex_material.end());
      acc.mesh.vertex_joint_id.insert(acc.mesh.vertex_joint_id.end(), sm.vertex_joint_id.begin(), sm.vertex_joint_id.end());
      acc.mesh.vertex_joint_id_b.insert(acc.mesh.vertex_joint_id_b.end(), sm.vertex_joint_id_b.begin(), sm.vertex_joint_id_b.end());
      acc.mesh.vertex_joint_w_a.insert(acc.mesh.vertex_joint_w_a.end(), sm.vertex_joint_w_a.begin(), sm.vertex_joint_w_a.end());
      acc.mesh.vertex_fiber_oct.insert(acc.mesh.vertex_fiber_oct.end(), sm.vertex_fiber_oct.begin(), sm.vertex_fiber_oct.end());
      acc.mesh.indices.reserve(acc.mesh.indices.size() + sm.indices.size());
      for (uint32_t idx : sm.indices) acc.mesh.indices.push_back(v_base + idx);
      if (!m_col) ++structs_built;
    }
  }

  // Keep perineal vertex_uv synchronized 1:1 with vertex count so Skin_IntegumentPerineal samples live torso skin pores!
  if (!acc.mesh.vertex_uv.empty()) {
    const size_t nv_tot = acc.mesh.positions.size() / 3u;
    const size_t nv_cur = acc.mesh.vertex_uv.size() / 2u;
    if (nv_cur < nv_tot) {
      acc.mesh.vertex_uv.reserve(nv_tot * 2u);
      for (size_t i = nv_cur; i < nv_tot; ++i) {
        acc.mesh.vertex_uv.push_back(0.110f);
        acc.mesh.vertex_uv.push_back(0.684f);
      }
    }
  }

  return structs_built;
}
#endif

}  // namespace adipose_detail
}  // namespace bs::anatomy
