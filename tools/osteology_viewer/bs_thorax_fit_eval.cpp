// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-Speed Headless C++26 Thorax Blueprint Silhouette & 3D-QA Evaluator (`bs_thorax_fit_eval`).
 *
 * Loads the 102-adult CT SSM and digitized 256x256 reference masks (`wiki_sternum`, `wiki_cart`,
 * `gray112_cart`) once into memory, caches the immutable CT ribs (Rib1..12) and thoracic spine
 * (T1..T12), and evaluates candidate `ThoraxBlueprintParams` vectors streamed on stdin in ~10 ms
 * per iteration — enabling hundreds of automated silhouette-IoU, Chamfer-mm, and strict 3D-QA
 * optimization evaluations in seconds.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_complementary.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/thorax_reference_blueprint.h"
#include "core/body_params.h"

namespace {

constexpr int kGridN = 256;
constexpr float kXMin = -1.15f, kXMax = 1.15f;
constexpr float kYMin = -1.10f, kYMax = 1.20f;

struct RefMasks {
  std::vector<uint8_t> wiki_st;
  std::vector<uint8_t> wiki_cc;
  std::vector<uint8_t> gray_cc;
  std::vector<float> dt_wiki_st;  // Exact Euclidean distance (in pixels) to mask boundary
  std::vector<float> dt_wiki_cc;
  std::vector<float> dt_gray_cc;
};

// Exact 2D Squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher O(N^2)!)
std::vector<float> compute_boundary_edt(const std::vector<uint8_t>& mask, int N) {
  constexpr float kInf = 1e12f;
  std::vector<float> f(static_cast<size_t>(N * N), kInf);
  for (int y = 0; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      if (!mask[static_cast<size_t>(y * N + x)]) continue;
      const bool interior = (x > 0 && x + 1 < N && y > 0 && y + 1 < N &&
                             mask[static_cast<size_t>((y - 1) * N + x)] &&
                             mask[static_cast<size_t>((y + 1) * N + x)] &&
                             mask[static_cast<size_t>(y * N + x - 1)] &&
                             mask[static_cast<size_t>(y * N + x + 1)]);
      if (!interior) f[static_cast<size_t>(y * N + x)] = 0.0f;
    }
  }
  auto dt1d = [](const float* src, float* dst, int n) {
    std::vector<int> v(static_cast<size_t>(n));
    std::vector<float> z(static_cast<size_t>(n + 1));
    int k = 0;
    v[0] = 0;
    z[0] = -1e18f;
    z[1] = 1e18f;
    for (int q = 1; q < n; ++q) {
      float s = 0.0f;
      while (true) {
        const int vk = v[static_cast<size_t>(k)];
        s = ((src[q] + static_cast<float>(q * q)) - (src[vk] + static_cast<float>(vk * vk))) /
            static_cast<float>(2 * (q - vk));
        if (s <= z[static_cast<size_t>(k)]) {
          --k;
          if (k < 0) { k = 0; break; }
        } else {
          break;
        }
      }
      ++k;
      v[static_cast<size_t>(k)] = q;
      z[static_cast<size_t>(k)] = s;
      z[static_cast<size_t>(k + 1)] = 1e18f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
      while (z[static_cast<size_t>(k + 1)] < static_cast<float>(q)) ++k;
      const float d = static_cast<float>(q - v[static_cast<size_t>(k)]);
      dst[q] = d * d + src[v[static_cast<size_t>(k)]];
    }
  };
  std::vector<float> tmp(static_cast<size_t>(N * N));
  std::vector<float> col_in(static_cast<size_t>(N)), col_out(static_cast<size_t>(N));
  for (int x = 0; x < N; ++x) {
    for (int y = 0; y < N; ++y) col_in[static_cast<size_t>(y)] = f[static_cast<size_t>(y * N + x)];
    dt1d(col_in.data(), col_out.data(), N);
    for (int y = 0; y < N; ++y) tmp[static_cast<size_t>(y * N + x)] = col_out[static_cast<size_t>(y)];
  }
  std::vector<float> out(static_cast<size_t>(N * N));
  for (int y = 0; y < N; ++y) {
    dt1d(&tmp[static_cast<size_t>(y * N)], &out[static_cast<size_t>(y * N)], N);
  }
  for (float& v : out) v = std::sqrt(std::max(0.0f, v));
  return out;
}

void rasterize_mesh_ortho(
    const bs::anatomy::ProceduralBoneMesh& m,
    float cx, float y_xiph, float l_st,
    std::vector<uint8_t>& mask, int N) {
  const float sx = static_cast<float>(N) / (kXMax - kXMin);
  const float sy = static_cast<float>(N) / (kYMax - kYMin);
  const size_t nv = m.positions.size() / 3u;
  auto proj = [&](uint32_t vi, float& px, float& py) {
    const float xn = (m.positions[vi * 3u + 0u] - cx) / l_st;
    const float yn = (m.positions[vi * 3u + 1u] - y_xiph) / l_st;
    px = (xn - kXMin) * sx;
    py = (kYMax - yn) * sy;
  };
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    float x0, y0, x1, y1, x2, y2;
    proj(i0, x0, y0); proj(i1, x1, y1); proj(i2, x2, y2);
    const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (std::fabs(area) < 1e-4f) continue;
    const float inv_a = 1.0f / area;
    const int minx = std::clamp(static_cast<int>(std::floor(std::min({x0, x1, x2}))), 0, N - 1);
    const int maxx = std::clamp(static_cast<int>(std::ceil(std::max({x0, x1, x2}))), 0, N - 1);
    const int miny = std::clamp(static_cast<int>(std::floor(std::min({y0, y1, y2}))), 0, N - 1);
    const int maxy = std::clamp(static_cast<int>(std::ceil(std::max({y0, y1, y2}))), 0, N - 1);
    for (int py = miny; py <= maxy; ++py) {
      const float cy_p = static_cast<float>(py) + 0.5f;
      for (int px = minx; px <= maxx; ++px) {
        if (mask[static_cast<size_t>(py * N + px)]) continue;
        const float cx_p = static_cast<float>(px) + 0.5f;
        const float w0 = ((x1 - cx_p) * (y2 - cy_p) - (x2 - cx_p) * (y1 - cy_p)) * inv_a;
        const float w1 = ((x2 - cx_p) * (y0 - cy_p) - (x0 - cx_p) * (y2 - cy_p)) * inv_a;
        const float w2 = 1.0f - w0 - w1;
        if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
          mask[static_cast<size_t>(py * N + px)] = 1u;
        }
      }
    }
  }
}

struct MaskMetrics {
  float iou = 0.0f;
  float chamfer_mm = 99.0f;
};

MaskMetrics score_masks(
    const std::vector<uint8_t>& pred,
    const std::vector<uint8_t>& ref,
    const std::vector<float>& dt_ref,
    int N, int row_start, float px_to_mm) {
  int inter = 0, uni = 0;
  double sum_p2r = 0.0;
  int cnt_p = 0;
  for (int y = row_start; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      const size_t idx = static_cast<size_t>(y * N + x);
      const bool p = pred[idx] != 0u;
      const bool r = ref[idx] != 0u;
      if (p && r) ++inter;
      if (p || r) ++uni;
      if (p) {
        const bool interior = (x > 0 && x + 1 < N && y > row_start && y + 1 < N &&
                               pred[static_cast<size_t>((y - 1) * N + x)] &&
                               pred[static_cast<size_t>((y + 1) * N + x)] &&
                               pred[static_cast<size_t>(y * N + x - 1)] &&
                               pred[static_cast<size_t>(y * N + x + 1)]);
        if (!interior) {
          sum_p2r += static_cast<double>(dt_ref[idx]);
          ++cnt_p;
        }
      }
    }
  }
  const float iou = (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
  if (cnt_p == 0) return {iou, 99.0f};
  // Compute bidirectional chamfer using fast EDT of pred!
  const auto dt_pred = compute_boundary_edt(pred, N);
  double sum_r2p = 0.0;
  int cnt_r = 0;
  for (int y = row_start; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      const size_t idx = static_cast<size_t>(y * N + x);
      if (ref[idx] && dt_ref[idx] < 0.1f) {
        sum_r2p += static_cast<double>(dt_pred[idx]);
        ++cnt_r;
      }
    }
  }
  const double m1 = sum_p2r / static_cast<double>(cnt_p);
  const double m2 = (cnt_r > 0) ? (sum_r2p / static_cast<double>(cnt_r)) : m1;
  return {iou, static_cast<float>(0.5 * (m1 + m2)) * px_to_mm};
}

struct CachedThorax {
  bs::BodyGenome genome{};
  bs::anatomy::OsteologyDimorphismProfile dim{};
  bs::anatomy::ProceduralSkeleton base_skel;
  int sternum_idx = -1;
  float piv_x = 0.0f, piv_y = 0.0f, piv_z = 0.0f;
  float cz = 1.0f, sz = 0.0f, cy = 1.0f, sy = 0.0f;
  float st_dx = 0.0f, st_dy = 0.0f, st_dz = 0.0f;
  float rib10_ant_miny_l = 0.0f, rib10_ant_miny_r = 0.0f;
  std::unordered_map<std::string, const bs::anatomy::ProceduralBoneMesh*> base_map;
};

void apply_thorax_align(
    bs::anatomy::ProceduralBoneMesh& m, const CachedThorax& ct) {
  const size_t nv = m.positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    float x = m.positions[i * 3u + 0u];
    float y = m.positions[i * 3u + 1u];
    float z = m.positions[i * 3u + 2u];
    // rotate_mesh_z around (piv_x, piv_y)
    const float dxz = x - ct.piv_x, dyz = y - ct.piv_y;
    x = ct.piv_x + dxz * ct.cz - dyz * ct.sz;
    y = ct.piv_y + dxz * ct.sz + dyz * ct.cz;
    // rotate_mesh_y around (piv_x, piv_z)
    const float dxy = x - ct.piv_x, dzy = z - ct.piv_z;
    x = ct.piv_x + dxy * ct.cy + dzy * ct.sy;
    z = ct.piv_z - dxy * ct.sy + dzy * ct.cy;
    m.positions[i * 3u + 0u] = x + ct.st_dx;
    m.positions[i * 3u + 1u] = y + ct.st_dy;
    m.positions[i * 3u + 2u] = z + ct.st_dz;
  }
}

struct EvalResult {
  float st_iou = 0, st_ch = 0;
  float w_iou = 0, w_ch = 0;
  float g_iou = 0, g_ch = 0;
  float wl_iou = 0, wl_ch = 0;
  float gl_iou = 0, gl_ch = 0;
  float xiph_clear_mm = 0.0f;
  float infrasternal_deg = 0.0f;
  float st_protrude_excess_mm = 0.0f;  // <= 0 means PASS (C1..6<=+0.50, C7<=+1.00)
  float rib10_down_hang_mm = 0.0f;
  float interchondral_gap_mm = 0.0f;
};

EvalResult evaluate_cached(
    const bs::anatomy::OsteologySsmModel& ssm, const CachedThorax& ct, const RefMasks& ref) {
  using namespace bs::anatomy;
  ProceduralBoneMesh st = ssm.evaluate_bone(ct.sternum_idx, ct.genome, ct.dim, 0u, false);
  apply_thorax_align(st, ct);

  std::unordered_map<std::string, const ProceduralBoneMesh*> bmap = ct.base_map;
  bmap["Sternum"] = &st;

  const ProceduralBoneMesh xp = build_ct_anchored_xiphoid(st, ct.genome);
  const ProceduralBoneMesh cc = build_ct_anchored_costal_cartilages(bmap, ct.genome);

  // Measure canonical sternal frame (100% identical to eval_thorax_blueprint.py)
  float st_minx = 1e9f, st_maxx = -1e9f, st_miny = 1e9f, st_maxy = -1e9f;
  double st_zsum = 0.0;
  const size_t snv = st.positions.size() / 3u;
  for (size_t i = 0; i < snv; ++i) {
    const float x = st.positions[i * 3u], y = st.positions[i * 3u + 1u], z = st.positions[i * 3u + 2u];
    st_minx = std::min(st_minx, x); st_maxx = std::max(st_maxx, x);
    st_miny = std::min(st_miny, y); st_maxy = std::max(st_maxy, y);
    st_zsum += static_cast<double>(z);
  }
  const float st_zmean = (snv > 0u) ? static_cast<float>(st_zsum / static_cast<double>(snv)) : 0.0f;
  const float cx = 0.5f * (st_minx + st_maxx);
  float y_jug = -1e9f;
  for (size_t i = 0; i < snv; ++i) {
    if (std::fabs(st.positions[i * 3u] - cx) < 0.012f) y_jug = std::max(y_jug, st.positions[i * 3u + 1u]);
  }
  if (y_jug < st_miny) y_jug = st_maxy;
  const float l_st = std::max(0.08f, y_jug - st_miny);
  const float st_h = std::max(0.08f, st_maxy - st_miny);
  const float px_to_mm = ((kXMax - kXMin) * l_st * 1000.0f) / static_cast<float>(kGridN);

  std::vector<uint8_t> mod_st(static_cast<size_t>(kGridN * kGridN), 0u);
  std::vector<uint8_t> mod_cc(static_cast<size_t>(kGridN * kGridN), 0u);
  rasterize_mesh_ortho(st, cx, st_miny, l_st, mod_st, kGridN);
  rasterize_mesh_ortho(xp, cx, st_miny, l_st, mod_st, kGridN);
  rasterize_mesh_ortho(cc, cx, st_miny, l_st, mod_cc, kGridN);

  const int row_lower = std::clamp(static_cast<int>(std::lround((kYMax - 0.18f) / (kYMax - kYMin) * kGridN)), 0, kGridN - 1);
  const auto m_st = score_masks(mod_st, ref.wiki_st, ref.dt_wiki_st, kGridN, 0, px_to_mm);
  const auto m_w  = score_masks(mod_cc, ref.wiki_cc, ref.dt_wiki_cc, kGridN, 0, px_to_mm);
  const auto m_g  = score_masks(mod_cc, ref.gray_cc, ref.dt_gray_cc, kGridN, 0, px_to_mm);
  const auto m_wl = score_masks(mod_cc, ref.wiki_cc, ref.dt_wiki_cc, kGridN, row_lower, px_to_mm);
  const auto m_gl = score_masks(mod_cc, ref.gray_cc, ref.dt_gray_cc, kGridN, row_lower, px_to_mm);

  EvalResult res{};
  res.st_iou = m_st.iou; res.st_ch = m_st.chamfer_mm;
  res.w_iou  = m_w.iou;  res.w_ch  = m_w.chamfer_mm;
  res.g_iou  = m_g.iou;  res.g_ch  = m_g.chamfer_mm;
  res.wl_iou = m_wl.iou; res.wl_ch = m_wl.chamfer_mm;
  res.gl_iou = m_gl.iou; res.gl_ch = m_gl.chamfer_mm;

  // Exact bar vertex offsets per side (4504 verts/side, 9008 total, matching kCartBarSegs)
  static constexpr size_t kBarOff[13] = {
      0u, 302u, 604u, 946u, 1328u, 1750u, 2292u, 2954u, 3456u, 3878u, 4220u, 4362u, 4504u
  };
  const size_t cc_nv = cc.positions.size() / 3u;

  // 3D QA Gate G5-B (identical to validate_thorax_qa.py): free XiphoidProcess (y < st_miny - 2 mm)
  float min_d2 = 1e9f;
  for (size_t ix = 0; ix < xp.positions.size(); ix += 3u) {
    if (xp.positions[ix + 1u] >= st_miny - 0.002f) continue;
    const float xx = xp.positions[ix], xy = xp.positions[ix + 1u], xz = xp.positions[ix + 2u];
    for (size_t ic = 0; ic < cc.positions.size(); ic += 3u) {
      const float dx = xx - cc.positions[ic], dy = xy - cc.positions[ic + 1u], dz = xz - cc.positions[ic + 2u];
      if (std::fabs(dx) > 0.03f || std::fabs(dy) > 0.03f) continue;
      min_d2 = std::min(min_d2, dx * dx + dy * dy + dz * dz);
    }
  }
  res.xiph_clear_mm = std::sqrt(min_d2) * 1000.0f;

  // 3D QA Gate G6 (identical to validate_thorax_qa.py measure_infrasternal_angle)
  const float apex_y = st_miny + 0.048f * st_h;
  float ang_sum = 0.0f;
  int ang_sides = 0;
  for (float sgn : {1.0f, -1.0f}) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int cnt = 0;
    for (int bx_mm = 18; bx_mm < 78; bx_mm += 4) {
      const float bx = static_cast<float>(bx_mm) * 0.001f;
      float min_y_bin = 1e9f;
      for (size_t i = 0; i < cc_nv; ++i) {
        const float px = cc.positions[i * 3u], py = cc.positions[i * 3u + 1u], pz = cc.positions[i * 3u + 2u];
        if (pz <= st_zmean - 0.030f) continue;
        const float lx = sgn * (px - cx);
        if (lx <= 0.0f || py >= apex_y + 0.005f) continue;
        if (std::fabs(lx - bx) < 0.003f) min_y_bin = std::min(min_y_bin, py);
      }
      if (min_y_bin < 1e8f) {
        const double xd = static_cast<double>(bx_mm);
        const double yd = static_cast<double>(min_y_bin * 1000.0f);
        sx += xd; sy += yd; sxx += xd * xd; sxy += xd * yd; ++cnt;
      }
    }
    if (cnt >= 4) {
      const double den = cnt * sxx - sx * sx;
      const double slope = (den > 1e-9) ? ((cnt * sxy - sx * sy) / den) : -1.0;
      ang_sum += static_cast<float>(std::atan2(1.0, -slope) * (180.0 / 3.14159265358979323846));
      ++ang_sides;
    }
  }
  res.infrasternal_deg = (ang_sides == 2) ? ang_sum : 0.0f;

  // 3D QA Gate G3-B (identical to validate_thorax_qa.py): C1..6 <= +0.50mm, C7 <= +1.00mm
  const auto& bp = active_thorax_blueprint_params();
  float max_prot_excess = -99.0f;
  if (cc_nv == 9008u) {
    for (int ri = 0; ri < 7; ++ri) {
      const float ty = st_miny + bp.notch_uy[static_cast<size_t>(ri)] * st_h;
      const float slap_lim = (ri == 6) ? 1.0f : 0.5f;
      for (int si = 0; si < 2; ++si) {
        const float sgn = (si == 0) ? 1.0f : -1.0f;
        float edge_x = (sgn > 0.0f) ? -1e9f : 1e9f;
        for (size_t i = 0; i < snv; ++i) {
          if (std::fabs(st.positions[i * 3u + 1u] - ty) <= 0.0055f) {
            const float x = st.positions[i * 3u];
            edge_x = (sgn > 0.0f) ? std::max(edge_x, x) : std::min(edge_x, x);
          }
        }
        float st_zmax = -1e9f;
        for (size_t i = 0; i < snv; ++i) {
          if (std::fabs(st.positions[i * 3u + 1u] - ty) <= 0.010f &&
              sgn * (edge_x - st.positions[i * 3u]) <= 0.008f) {
            st_zmax = std::max(st_zmax, st.positions[i * 3u + 2u]);
          }
        }
        const size_t v0 = static_cast<size_t>(si) * 4504u + kBarOff[ri];
        const size_t v1 = static_cast<size_t>(si) * 4504u + kBarOff[ri + 1];
        float c_zmax = -1e9f;
        for (size_t vi = v0; vi < v1; ++vi) {
          if (sgn * (cc.positions[vi * 3u] - edge_x) <= 0.008f) {
            c_zmax = std::max(c_zmax, cc.positions[vi * 3u + 2u]);
          }
        }
        if (c_zmax > -1e8f && st_zmax > -1e8f) {
          const float prot_mm = (c_zmax - st_zmax) * 1000.0f;
          max_prot_excess = std::max(max_prot_excess, prot_mm - slap_lim);
        }
      }
    }
  }
  res.st_protrude_excess_mm = max_prot_excess;

  // 3D QA Gate G4-C (exact C10 bar only vs Rib10 anterior cap, <= +1.50 mm!)
  float worst_down_mm = -99.0f;
  if (cc_nv == 9008u) {
    for (int si = 0; si < 2; ++si) {
      const size_t v0 = static_cast<size_t>(si) * 4504u + kBarOff[9];
      const size_t v1 = static_cast<size_t>(si) * 4504u + kBarOff[10];
      float c10_miny = 1e9f;
      for (size_t vi = v0; vi < v1; ++vi) c10_miny = std::min(c10_miny, cc.positions[vi * 3u + 1u]);
      const float r10_miny = (si == 0) ? ct.rib10_ant_miny_l : ct.rib10_ant_miny_r;
      worst_down_mm = std::max(worst_down_mm, (r10_miny - c10_miny) * 1000.0f);
    }
  }
  res.rib10_down_hang_mm = worst_down_mm;

  // 3D QA Gate G4-A (interchondral fusion C6-7, C7-8, C8-9, C9-10 pairwise min dist <= 0.80 mm!)
  float worst_ic_mm = 0.0f;
  if (cc_nv == 9008u) {
    for (int si = 0; si < 2; ++si) {
      for (int pair_b : {5, 6, 7, 8}) {
        const size_t a0 = static_cast<size_t>(si) * 4504u + kBarOff[pair_b];
        const size_t a1 = static_cast<size_t>(si) * 4504u + kBarOff[pair_b + 1];
        const size_t b0 = static_cast<size_t>(si) * 4504u + kBarOff[pair_b + 1];
        const size_t b1 = static_cast<size_t>(si) * 4504u + kBarOff[pair_b + 2];
        float md2 = 1e9f;
        for (size_t ia = a0; ia < a1; ++ia) {
          const float ax = cc.positions[ia * 3u], ay = cc.positions[ia * 3u + 1u], az = cc.positions[ia * 3u + 2u];
          for (size_t ib = b0; ib < b1; ++ib) {
            const float dx = ax - cc.positions[ib * 3u];
            if (std::fabs(dx) > 0.015f) continue;
            const float dy = ay - cc.positions[ib * 3u + 1u];
            if (std::fabs(dy) > 0.015f) continue;
            const float dz = az - cc.positions[ib * 3u + 2u];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < md2) md2 = d2;
          }
        }
        worst_ic_mm = std::max(worst_ic_mm, std::sqrt(md2) * 1000.0f);
      }
    }
  }
  res.interchondral_gap_mm = worst_ic_mm;

  return res;
}

}  // namespace

int main(int argc, char** argv) {
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  std::string masks_bin = "/tmp/thorax_masks_256.bin";
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--ssm") ssm_path = v;
    else if (k == "--masks-bin") masks_bin = v;
  }

  // Load 3x256x256 uint8 binary masks generated by Python from `thorax_reference_masks_512.npz`
  RefMasks ref{};
  const size_t plane = static_cast<size_t>(kGridN * kGridN);
  std::ifstream mf(masks_bin, std::ios::binary);
  if (!mf) {
    std::fprintf(stderr, "[bs_thorax_fit_eval] Failed to open %s\n", masks_bin.c_str());
    return 1;
  }
  ref.wiki_st.resize(plane);
  ref.wiki_cc.resize(plane);
  ref.gray_cc.resize(plane);
  mf.read(reinterpret_cast<char*>(ref.wiki_st.data()), static_cast<std::streamsize>(plane));
  mf.read(reinterpret_cast<char*>(ref.wiki_cc.data()), static_cast<std::streamsize>(plane));
  mf.read(reinterpret_cast<char*>(ref.gray_cc.data()), static_cast<std::streamsize>(plane));
  ref.dt_wiki_st = compute_boundary_edt(ref.wiki_st, kGridN);
  ref.dt_wiki_cc = compute_boundary_edt(ref.wiki_cc, kGridN);
  ref.dt_gray_cc = compute_boundary_edt(ref.gray_cc, kGridN);

  bs::anatomy::OsteologySsmModel ssm;
  if (!ssm.load(ssm_path)) {
    std::fprintf(stderr, "[bs_thorax_fit_eval] Failed to load SSM %s\n", ssm_path.c_str());
    return 1;
  }

  auto build_cached = [&](bs::BiologicalSex sex, double h_m) {
    CachedThorax ct{};
    ct.genome.sex = sex;
    ct.genome.age_years = 28.0;
    ct.genome.height_m = h_m;
    ct.dim = bs::anatomy::derive_dimorphism_profile(ct.genome);
    bs::anatomy::active_thorax_blueprint_params() = bs::anatomy::ThoraxBlueprintParams{};
    ct.base_skel = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::ThoracicCage, ct.genome, ct.dim, true, 0.0f);
    ct.sternum_idx = ssm.find_bone("Sternum");
    // Reconstruct exact align_thoracic_cage_level() roll/yaw from world Rib2..Rib10 so Sternum matches ThoracicCage bit-for-bit!
    double sum_dx = 0.0, sum_dy = 0.0, sum_dz = 0.0, piv_x = 0.0, piv_y = 0.0, piv_z = 0.0;
    int pairs = 0;
    auto box_center = [](const bs::anatomy::ProceduralBoneMesh& m) -> std::array<float, 3> {
      float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
      for (size_t i = 0; i + 2 < m.positions.size(); i += 3u) {
        for (int a = 0; a < 3; ++a) { mn[a] = std::min(mn[a], m.positions[i + a]); mx[a] = std::max(mx[a], m.positions[i + a]); }
      }
      return {0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2])};
    };
    for (int r = 2; r <= 10; ++r) {
      const int il = ssm.find_bone("Rib" + std::to_string(r) + "_L");
      const int ir = ssm.find_bone("Rib" + std::to_string(r) + "_R");
      if (il < 0 || ir < 0) continue;
      const auto cl = box_center(ssm.evaluate_bone(il, ct.genome, ct.dim, 0u, false));
      const auto cr = box_center(ssm.evaluate_bone(ir, ct.genome, ct.dim, 0u, false));
      sum_dx += cl[0] - cr[0]; sum_dy += cl[1] - cr[1]; sum_dz += cl[2] - cr[2];
      piv_x += 0.5 * (cl[0] + cr[0]); piv_y += 0.5 * (cl[1] + cr[1]); piv_z += 0.5 * (cl[2] + cr[2]);
      ++pairs;
    }
    if (pairs >= 4 && sum_dx >= 0.15) {
      ct.piv_x = static_cast<float>(piv_x / pairs);
      ct.piv_y = static_cast<float>(piv_y / pairs);
      ct.piv_z = static_cast<float>(piv_z / pairs);
      const float roll_z = std::clamp(static_cast<float>(-std::atan2(sum_dy, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
      const float yaw_y  = std::clamp(static_cast<float>( std::atan2(sum_dz, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
      ct.cz = std::cos(roll_z); ct.sz = std::sin(roll_z);
      ct.cy = std::cos(yaw_y);  ct.sy = std::sin(yaw_y);
    }
    if (ct.sternum_idx >= 0) {
      auto st_world = ssm.evaluate_bone(ct.sternum_idx, ct.genome, ct.dim, 0u, false);
      apply_thorax_align(st_world, ct);
      for (const auto& p : ct.base_skel.parts) {
        if (p.name == "Sternum" && p.positions.size() == st_world.positions.size() && !p.positions.empty()) {
          ct.st_dx = p.positions[0] - st_world.positions[0];
          ct.st_dy = p.positions[1] - st_world.positions[1];
          ct.st_dz = p.positions[2] - st_world.positions[2];
          break;
        }
      }
    }
    for (const auto& p : ct.base_skel.parts) {
      if (p.name != "Sternum" && p.name != "XiphoidProcess" && p.name != "HyalineCostalCartilages20") {
        ct.base_map.emplace(p.name, &p);
      }
    }
    auto rib10_cap_miny = [&](const char* rname) -> float {
      auto it = ct.base_map.find(rname);
      if (it == ct.base_map.end() || !it->second) return 0.0f;
      static constexpr uint32_t kCapVids[18] = {
          20, 21, 32, 185, 212, 316, 334, 474, 519, 520, 711, 821, 859, 861, 869, 870, 919, 1297
      };
      const auto& pos = it->second->positions;
      const size_t nv = pos.size() / 3u;
      float mn = 1e9f;
      for (uint32_t vid : kCapVids) {
        if (vid < nv) mn = std::min(mn, pos[vid * 3u + 1u]);
      }
      return (mn < 1e8f) ? mn : 0.0f;
    };
    ct.rib10_ant_miny_l = rib10_cap_miny("Rib10_L");
    ct.rib10_ant_miny_r = rib10_cap_miny("Rib10_R");
    return ct;
  };

  const CachedThorax ct_f = build_cached(bs::BiologicalSex::Female, 1.65);
  const CachedThorax ct_m = build_cached(bs::BiologicalSex::Male, 1.78);

  std::printf("READY\n");
  std::fflush(stdout);

  // Interactive stdin loop: each line carries 44 whitespace-separated floats (or "DEFAULT") -> prints JSON metrics!
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line == "QUIT") break;
    auto& bp = bs::anatomy::active_thorax_blueprint_params();
    bp = bs::anatomy::ThoraxBlueprintParams{};
    if (line != "DEFAULT") {
      std::istringstream iss(line);
      std::vector<float> v;
      float x = 0.0f;
      while (iss >> x) v.push_back(x);
      if (v.size() >= 44u) {
        size_t k = 0u;
        bp.sternum_profile_blend = v[k++];
        bp.sternum_width_scale   = v[k++];
        bp.xiphoid_len_frac      = v[k++];
        bp.xiphoid_w_scale       = v[k++];
        for (int i = 0; i < 7; ++i) bp.notch_uy[static_cast<size_t>(i)]  = v[k++];
        for (int i = 2; i < 7; ++i) bp.end_dir_y[static_cast<size_t>(i)] = v[k++];
        for (int i = 4; i < 7; ++i) bp.l2_frac[static_cast<size_t>(i)]   = v[k++];
        bp.c5_bow_y          = v[k++];
        bp.c6_bow_x          = v[k++];
        bp.c6_bow_y          = v[k++];
        bp.c7_bow_x          = v[k++];
        bp.c7_bow_y          = v[k++];
        bp.c6_c7_flange_max  = v[k++];
        bp.c5_c6_bridge_gain = v[k++];
        bp.upper_h_scale     = v[k++];
        bp.lower_h_scale     = v[k++];
        for (int i = 0; i < 3; ++i) bp.false_s_meet[static_cast<size_t>(i)] = v[k++];
        for (int i = 0; i < 3; ++i) bp.false_s_end[static_cast<size_t>(i)]  = v[k++];
        for (int i = 0; i < 3; ++i) bp.false_rho_h[static_cast<size_t>(i)]  = v[k++];
        bp.false_h_join      = v[k++];
        bp.arch_medial_pull  = v[k++];
        bp.arch_wing_fill    = v[k++];
        bp.arch_inf_flange_max = v[k++];
        bp.arch_sex_w_gain   = v[k++];
        bp.arch_y_offset     = v[k++];
        bp.c7_mid_h_swell    = v[k++];
      }
    }
    const EvalResult rf = evaluate_cached(ssm, ct_f, ref);
    const EvalResult rm = evaluate_cached(ssm, ct_m, ref);
    std::printf(
        "{\"f\":{\"st_iou\":%.4f,\"st_ch\":%.2f,\"w_iou\":%.4f,\"w_ch\":%.2f,\"g_iou\":%.4f,\"g_ch\":%.2f,"
        "\"wl_iou\":%.4f,\"wl_ch\":%.2f,\"gl_iou\":%.4f,\"gl_ch\":%.2f,\"xiph\":%.2f,\"infra\":%.2f,\"prot\":%.2f,\"r10\":%.2f,\"ic\":%.2f},"
        "\"m\":{\"st_iou\":%.4f,\"st_ch\":%.2f,\"w_iou\":%.4f,\"w_ch\":%.2f,\"g_iou\":%.4f,\"g_ch\":%.2f,"
        "\"wl_iou\":%.4f,\"wl_ch\":%.2f,\"gl_iou\":%.4f,\"gl_ch\":%.2f,\"xiph\":%.2f,\"infra\":%.2f,\"prot\":%.2f,\"r10\":%.2f,\"ic\":%.2f}}\n",
        rf.st_iou, rf.st_ch, rf.w_iou, rf.w_ch, rf.g_iou, rf.g_ch, rf.wl_iou, rf.wl_ch, rf.gl_iou, rf.gl_ch,
        rf.xiph_clear_mm, rf.infrasternal_deg, rf.st_protrude_excess_mm, rf.rib10_down_hang_mm, rf.interchondral_gap_mm,
        rm.st_iou, rm.st_ch, rm.w_iou, rm.w_ch, rm.g_iou, rm.g_ch, rm.wl_iou, rm.wl_ch, rm.gl_iou, rm.gl_ch,
        rm.xiph_clear_mm, rm.infrasternal_deg, rm.st_protrude_excess_mm, rm.rib10_down_hang_mm, rm.interchondral_gap_mm);
    std::fflush(stdout);
  }
  return 0;
}
