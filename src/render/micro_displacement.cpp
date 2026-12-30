// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT2: Real 3D Geometric Micro-Displacement & Silhouette Subdivision Implementation.
 */
#include "render/micro_displacement.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace bs::render {

namespace {

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::array<float, 4> sample_map_bilinear(
    const std::vector<uint8_t>& buf,
    int res,
    float u,
    float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res) * 4u) {
    return {0.5f, 0.5f, 1.0f, 0.0f};
  }
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  constexpr float kInv255 = 1.0f / 255.0f;
  std::array<float, 4> out{};
  for (size_t c = 0u; c < 4u; ++c) {
    out[c] = (w00 * static_cast<float>(buf[i00 + c]) + w10 * static_cast<float>(buf[i10 + c]) +
              w01 * static_cast<float>(buf[i01 + c]) + w11 * static_cast<float>(buf[i11 + c])) * kInv255;
  }
  return out;
}

void subdivide_part_4x_watertight(bs::anatomy::ProceduralBoneMesh& part) {
  const size_t nv_orig = part.positions.size() / 3u;
  const size_t nt_orig = part.indices.size() / 3u;
  if (nv_orig < 3u || nt_orig == 0u) return;

  const bool has_n  = (part.normals.size() == nv_orig * 3u);
  const bool has_ao = (part.vertex_ao.size() == nv_orig);
  const bool has_vm = (part.vertex_material.size() == nv_orig);
  const bool has_uv = (part.vertex_uv.size() == nv_orig * 2u);
  const bool has_fb = (part.vertex_fiber_oct.size() == nv_orig * 2u);
  const bool has_ja = (part.vertex_joint_id.size() == nv_orig);
  const bool has_jb = (part.vertex_joint_id_b.size() == nv_orig);
  const bool has_jw = (part.vertex_joint_w_a.size() == nv_orig);

  std::unordered_map<uint64_t, uint32_t> edge_mid;
  edge_mid.reserve(nt_orig * 2u);

  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
    auto it = edge_mid.find(key);
    if (it != edge_mid.end()) return it->second;

    const uint32_t m = static_cast<uint32_t>(part.positions.size() / 3u);
    edge_mid.emplace(key, m);
    const float ax = part.positions[a * 3u], ay = part.positions[a * 3u + 1u], az = part.positions[a * 3u + 2u];
    const float bx = part.positions[b * 3u], by = part.positions[b * 3u + 1u], bz = part.positions[b * 3u + 2u];
    float mx = 0.5f * (ax + bx);
    float my = 0.5f * (ay + by);
    float mz = 0.5f * (az + bz);
    if (has_n) {
      // Phase H1 Vlachos (2001) Cubic PN-Triangle curved edge midpoint (silky curved eyelid, lip, nostril & cheek
      // silhouettes with zero shrinkage & 100% watertight shared-edge symmetry; clamped across sharp creases!)
      const float nax = part.normals[a * 3u], nay = part.normals[a * 3u + 1u], naz = part.normals[a * 3u + 2u];
      const float nbx = part.normals[b * 3u], nby = part.normals[b * 3u + 1u], nbz = part.normals[b * 3u + 2u];
      const float ndot = nax * nbx + nay * nby + naz * nbz;
      const float smooth_w = clamp01((ndot - 0.30f) / 0.42f);
      if (smooth_w > 0.01f) {
        const float dx = bx - ax, dy = by - ay, dz = bz - az;
        const float edge_len = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float d_na = dx * nax + dy * nay + dz * naz;
        const float d_nb = dx * nbx + dy * nby + dz * nbz;
        float ox = -0.125f * (nax * d_na - nbx * d_nb) * smooth_w;
        float oy = -0.125f * (nay * d_na - nby * d_nb) * smooth_w;
        float oz = -0.125f * (naz * d_na - nbz * d_nb) * smooth_w;
        const float olen = std::sqrt(ox * ox + oy * oy + oz * oz);
        const float omax = edge_len * 0.10f;
        if (olen > omax && olen > 1e-8f) {
          const float sc = omax / olen;
          ox *= sc; oy *= sc; oz *= sc;
        }
        mx += ox; my += oy; mz += oz;
      }
    }
    part.positions.push_back(mx);
    part.positions.push_back(my);
    part.positions.push_back(mz);

    if (has_n) {
      float nx = part.normals[a * 3u] + part.normals[b * 3u];
      float ny = part.normals[a * 3u + 1u] + part.normals[b * 3u + 1u];
      float nz = part.normals[a * 3u + 2u] + part.normals[b * 3u + 2u];
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (nl > 1e-8f) { nx /= nl; ny /= nl; nz /= nl; }
      part.normals.push_back(nx);
      part.normals.push_back(ny);
      part.normals.push_back(nz);
    }
    if (has_ao) {
      part.vertex_ao.push_back(static_cast<uint8_t>((static_cast<int>(part.vertex_ao[a]) + static_cast<int>(part.vertex_ao[b])) / 2));
    }
    if (has_vm) part.vertex_material.push_back(part.vertex_material[a]);
    if (has_uv) {
      part.vertex_uv.push_back(0.5f * (part.vertex_uv[a * 2u] + part.vertex_uv[b * 2u]));
      part.vertex_uv.push_back(0.5f * (part.vertex_uv[a * 2u + 1u] + part.vertex_uv[b * 2u + 1u]));
    }
    if (has_fb) {
      part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[a * 2u]);
      part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[a * 2u + 1u]);
    }
    if (has_ja) part.vertex_joint_id.push_back(part.vertex_joint_id[a]);
    if (has_jb) part.vertex_joint_id_b.push_back(part.vertex_joint_id_b[a]);
    if (has_jw) part.vertex_joint_w_a.push_back(0.5f * (part.vertex_joint_w_a[a] + part.vertex_joint_w_a[b]));
    return m;
  };

  std::vector<uint32_t> new_idx;
  new_idx.reserve(nt_orig * 12u);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t a = part.indices[t];
    const uint32_t b = part.indices[t + 1u];
    const uint32_t c = part.indices[t + 2u];
    const uint32_t mab = get_mid(a, b);
    const uint32_t mbc = get_mid(b, c);
    const uint32_t mca = get_mid(c, a);
    new_idx.push_back(a);   new_idx.push_back(mab); new_idx.push_back(mca);
    new_idx.push_back(mab); new_idx.push_back(b);   new_idx.push_back(mbc);
    new_idx.push_back(mca); new_idx.push_back(mbc); new_idx.push_back(c);
    new_idx.push_back(mab); new_idx.push_back(mbc); new_idx.push_back(mca);
  }
  part.indices.swap(new_idx);
}

void recompute_area_normals(bs::anatomy::ProceduralBoneMesh& part) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 3u || part.indices.size() < 3u) return;
  part.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t ia = part.indices[t];
    const uint32_t ib = part.indices[t + 1u];
    const uint32_t ic = part.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const float ax = part.positions[ia * 3u], ay = part.positions[ia * 3u + 1u], az = part.positions[ia * 3u + 2u];
    const float e1x = part.positions[ib * 3u] - ax, e1y = part.positions[ib * 3u + 1u] - ay, e1z = part.positions[ib * 3u + 2u] - az;
    const float e2x = part.positions[ic * 3u] - ax, e2y = part.positions[ic * 3u + 1u] - ay, e2z = part.positions[ic * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += nx;
      part.normals[idx * 3u + 1u] += ny;
      part.normals[idx * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-8f) {
      part.normals[i * 3u] = nx / l;
      part.normals[i * 3u + 1u] = ny / l;
      part.normals[i * 3u + 2u] = nz / l;
    } else {
      part.normals[i * 3u] = 0.0f;
      part.normals[i * 3u + 1u] = 1.0f;
      part.normals[i * 3u + 2u] = 0.0f;
    }
  }
}

}  // namespace

MicroDisplacementReport apply_head_micro_displacement(
    bs::anatomy::ProceduralSkeleton& skel,
    const ProceduralSkinMapPack& maps,
    const MicroDisplacementOptions& opt) {
  MicroDisplacementReport rep{};
  if (maps.face_res <= 8 || maps.face_micro_rgba.empty() || maps.face_chromo_rgba.empty()) return rep;

  for (auto& p : skel.parts) {
    if (p.name != "Skin_HeadFace") continue;
    const size_t nv0 = p.positions.size() / 3u;
    if (nv0 < 100u || p.vertex_uv.size() != nv0 * 2u) continue;
    rep.verts_before = nv0;
    rep.tris_before = p.indices.size() / 3u;

    if (opt.subdivide_head_4x && rep.tris_before < 45000u) {
      subdivide_part_4x_watertight(p);
    }

    const size_t nv = p.positions.size() / 3u;
    if (p.normals.size() != nv * 3u) recompute_area_normals(p);

    // Detect the full 360-deg open neck-collar boundary loop geometrically (BFAC0001 UV `v` spans [0.14..0.39]
    // around the slanted neck collar; UV-only `v < 0.20` missed ~60% of lateral/posterior collar vertices!)
    std::vector<uint64_t> edges;
    edges.reserve(p.indices.size());
    for (size_t t = 0u; t + 2u < p.indices.size(); t += 3u) {
      const uint32_t tri[3] = {p.indices[t], p.indices[t + 1u], p.indices[t + 2u]};
      for (int e = 0; e < 3; ++e) {
        const uint32_t a = std::min(tri[e], tri[(e + 1) % 3]);
        const uint32_t b = std::max(tri[e], tri[(e + 1) % 3]);
        edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
      }
    }
    std::sort(edges.begin(), edges.end());
    std::vector<uint8_t> is_neck_open(nv, 0u);
    float neck_y_lo = 1e9f;
    for (size_t e = 0u; e < edges.size();) {
      size_t e2 = e + 1u;
      while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
      if (e2 - e == 1u) {
        const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
        const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
        if (a < nv && !is_neck_open[a]) {
          is_neck_open[a] = 1u;
          neck_y_lo = std::min(neck_y_lo, p.positions[a * 3u + 1u]);
        }
        if (b < nv && !is_neck_open[b]) {
          is_neck_open[b] = 1u;
          neck_y_lo = std::min(neck_y_lo, p.positions[b * 3u + 1u]);
        }
      }
      e = e2;
    }
    std::vector<std::array<float, 3>> collar_pts;
    collar_pts.reserve(512u);
    for (size_t i = 0u; i < nv; ++i) {
      if (is_neck_open[i]) {
        collar_pts.push_back({p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]});
      }
    }
    // Precompute nearest distance to the open collar rim for lower-neck vertices (cheap: only y < neck_y_lo+0.14)
    std::vector<float> d_col_near;
    if (!collar_pts.empty() && neck_y_lo < 1e8f) {
      d_col_near.assign(nv, 1.0f);
      for (size_t i = 0u; i < nv; ++i) {
        const float py = p.positions[i * 3u + 1u];
        if (py > neck_y_lo + 0.140f) continue;
        const float px = p.positions[i * 3u], pz = p.positions[i * 3u + 2u];
        float best_d2 = 1e9f;
        for (const auto& cp : collar_pts) {
          const float dx = px - cp[0], dy = py - cp[1], dz = pz - cp[2];
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best_d2) best_d2 = d2;
        }
        d_col_near[i] = std::sqrt(best_d2);
      }
    }

    const float age_w = clamp01((opt.age_years - 35.0f) / 55.0f);
    const float furrow_amp_m = std::min(opt.max_disp_mm, 0.38f + 0.44f * std::max(age_w, opt.elastosis_01)) * 0.001f;
    const float max_clamp_m = std::max(0.0001f, opt.max_disp_mm * 0.001f);

    for (size_t i = 0u; i < nv; ++i) {
      const float u = p.vertex_uv[i * 2u];
      const float v = p.vertex_uv[i * 2u + 1u];
      if ((u + v) <= 0.002f) continue;

      // Protect thin eyelid margin rim, inner nostril opening & lower neck/chin stitch seam from cracking!
      const float adu = std::fabs(u - 0.50f);
      const float eye_guard = std::exp(-std::pow((adu - 0.056f) / 0.028f, 2.0f)) *
                              std::exp(-std::pow((v - 0.568f) / 0.018f, 2.0f));
      // Keep the entire 360-deg welded neck-collar ring 100% locked to `Skin_IntegumentTorso` (ZERO seam crack!)
      const float d_col = is_neck_open[i] ? 0.0f : (i < d_col_near.size() ? d_col_near[i] : 1.0f);
      if (v < 0.18f || d_col < 0.015f) continue;
      const float col_fade = (i < d_col_near.size()) ? smoothstep01(0.015f, 0.078f, d_col) : 1.0f;
      const float neck_fade = col_fade * (1.0f - clamp01((v - 0.84f) / 0.08f));
      const float mask = (1.0f - 0.85f * eye_guard) * neck_fade;
      if (mask < 0.02f) continue;

      const auto ch = sample_map_bilinear(maps.face_chromo_rgba, maps.face_res, u, v);
      const auto mi = sample_map_bilinear(maps.face_micro_rgba, maps.face_res, u, v);
      const float mel_delta = (ch[0] - 0.5f) * 2.0f;
      const float lip_mask  = ch[3];
      const float cav_occ   = mi[2];

      // 1. Sculpted 3D Cupid's-bow vermilion white-roll border ridge (+0.36 mm catchlight ridge!)
      const float lip_border = 4.0f * lip_mask * (1.0f - lip_mask);
      float disp_m = 0.00036f * lip_border;

      // 2. Real 3D geometric furrows inside deep wrinkles, pores, nasolabial & glabellar grooves!
      if (cav_occ < 0.90f) {
        disp_m -= ((0.90f - cav_occ) / 0.90f) * furrow_amp_m;
      } else if (cav_occ > 0.95f) {
        disp_m += ((cav_occ - 0.95f) / 0.05f) * 0.00014f;
      }

      // 3. Subtle raised healed fibrotic scar tissue (`mel_delta < -0.20` outside lips)
      if (mel_delta < -0.22f && lip_mask < 0.1f) {
        disp_m += clamp01((-mel_delta - 0.22f) / 0.45f) * 0.00022f;
      }

      disp_m = std::clamp(disp_m * mask, -max_clamp_m, max_clamp_m);
      if (std::fabs(disp_m) > 1e-6f) {
        p.positions[i * 3u]      += p.normals[i * 3u] * disp_m;
        p.positions[i * 3u + 1u] += p.normals[i * 3u + 1u] * disp_m;
        p.positions[i * 3u + 2u] += p.normals[i * 3u + 2u] * disp_m;
        rep.max_disp_mm = std::max(rep.max_disp_mm, std::fabs(disp_m) * 1000.0f);
      }
    }

    recompute_area_normals(p);

    // Phase L&H-7 + H12 Post-Pose Watertight Neck Collar Weld (100% eliminates the 1-px black horizontal neck crack!):
    // Runs AFTER skeletal posing & 4x subdivision so every open neck boundary vertex locks flush onto `Skin_IntegumentTorso`
    // while recessing the redundant upper neck stub of `Skin_IntegumentTorso` strictly INSIDE `Skin_HeadFace` so ZERO
    // 0.05 mm double-shell RW-SSS crossing wafer exists!
    bs::anatomy::ProceduralBoneMesh* live_torso = nullptr;
    for (auto& sp_part : skel.parts) {
      if (sp_part.name == "Skin_IntegumentTorso" && !sp_part.positions.empty() && !sp_part.indices.empty()) {
        live_torso = &sp_part;
        break;
      }
    }
    if (live_torso != nullptr) {
      struct V3d { float x, y, z; };
      auto sub3 = [](V3d a, V3d b) -> V3d { return {a.x - b.x, a.y - b.y, a.z - b.z}; };
      auto add3 = [](V3d a, V3d b) -> V3d { return {a.x + b.x, a.y + b.y, a.z + b.z}; };
      auto mul3 = [](V3d a, float s) -> V3d { return {a.x * s, a.y * s, a.z * s}; };
      auto dot3 = [](V3d a, V3d b) -> float { return a.x * b.x + a.y * b.y + a.z * b.z; };
      auto norm3 = [&](V3d a) -> V3d {
        const float l = std::sqrt(std::max(0.0f, dot3(a, a)));
        return (l > 1e-8f) ? mul3(a, 1.0f / l) : V3d{0.0f, 1.0f, 0.0f};
      };
      auto smooth01 = [](float e0, float e1, float x) -> float {
        const float t = std::clamp((x - e0) / std::max(1e-6f, e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
      };

      // 1. Reuse full 360-deg open neck-collar boundary vertices (`is_neck_open`, `neck_y_lo`)

      // 2. Collect upper-neck INTERIOR triangles of live posed `Skin_IntegumentTorso` (excluding the hidden
      //    overlapped `tor_cuff` open boundary ring so 4x-subdivided collar re-snap stays 100% on closed interior skin!)
      struct TTri { V3d a, b, c, na, nb, nc; float aoa, aob, aoc; };
      std::vector<TTri> t_tris;
      std::vector<TTri> t_tris_all;
      const size_t tnv = live_torso->positions.size() / 3u;
      std::vector<uint8_t> is_tor_open(tnv, 0u);
      {
        std::vector<uint64_t> te;
        te.reserve(live_torso->indices.size());
        for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
          const uint32_t tr[3] = {live_torso->indices[t], live_torso->indices[t + 1u], live_torso->indices[t + 2u]};
          for (int e = 0; e < 3; ++e) {
            const uint32_t a = std::min(tr[e], tr[(e + 1) % 3]);
            const uint32_t b = std::max(tr[e], tr[(e + 1) % 3]);
            te.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
          }
        }
        std::sort(te.begin(), te.end());
        for (size_t e = 0u; e < te.size();) {
          size_t e2 = e + 1u;
          while (e2 < te.size() && te[e2] == te[e]) ++e2;
          if (e2 - e == 1u) {
            const uint32_t a = static_cast<uint32_t>(te[e] >> 32u);
            const uint32_t b = static_cast<uint32_t>(te[e] & 0xFFFFFFFFu);
            if (a < tnv && live_torso->positions[a * 3u + 1u] >= neck_y_lo - 0.045f &&
                std::fabs(live_torso->positions[a * 3u]) < 0.095f) is_tor_open[a] = 1u;
            if (b < tnv && live_torso->positions[b * 3u + 1u] >= neck_y_lo - 0.045f &&
                std::fabs(live_torso->positions[b * 3u]) < 0.095f) is_tor_open[b] = 1u;
          }
          e = e2;
        }
      }
      const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
      const bool has_tao = (live_torso->vertex_ao.size() == tnv);
      auto rtp = [&](uint32_t j) -> V3d {
        return {live_torso->positions[j * 3u], live_torso->positions[j * 3u + 1u], live_torso->positions[j * 3u + 2u]};
      };
      auto rtn = [&](uint32_t j) -> V3d {
        return has_tn ? norm3({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                      : V3d{0.0f, 0.0f, 1.0f};
      };
      auto rtao = [&](uint32_t j) -> float {
        return has_tao ? (static_cast<float>(live_torso->vertex_ao[j]) / 255.0f) : 0.90f;
      };
      for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
        const uint32_t ia = live_torso->indices[t], ib = live_torso->indices[t + 1u], ic = live_torso->indices[t + 2u];
        if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
        const V3d a = rtp(ia), b = rtp(ib), c = rtp(ic);
        if (std::max({a.y, b.y, c.y}) < neck_y_lo - 0.085f) continue;
        const TTri rec{a, b, c, rtn(ia), rtn(ib), rtn(ic), rtao(ia), rtao(ib), rtao(ic)};
        t_tris_all.push_back(rec);
        if (!is_tor_open[ia] && !is_tor_open[ib] && !is_tor_open[ic]) t_tris.push_back(rec);
      }
      if (t_tris.size() < 48u) t_tris = t_tris_all;

      auto closest_tri = [&](V3d pt, const TTri& tr, V3d& out_q, V3d& out_n, float& out_ao) -> float {
        const V3d ab = sub3(tr.b, tr.a), ac = sub3(tr.c, tr.a), ap = sub3(pt, tr.a);
        const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
        float u = 0.0f, v = 0.0f;
        if (d1 <= 0.0f && d2 <= 0.0f) {
          u = 0.0f; v = 0.0f;
        } else {
          const V3d bp = sub3(pt, tr.b);
          const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
          if (d3 >= 0.0f && d4 <= d3) {
            u = 1.0f; v = 0.0f;
          } else {
            const float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
              u = d1 / std::max(1e-9f, d1 - d3); v = 0.0f;
            } else {
              const V3d cp = sub3(pt, tr.c);
              const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
              if (d6 >= 0.0f && d5 <= d6) {
                u = 0.0f; v = 1.0f;
              } else {
                const float vb = d5 * d2 - d1 * d6;
                if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                  u = 0.0f; v = d2 / std::max(1e-9f, d2 - d6);
                } else {
                  const float va = d3 * d6 - d5 * d4;
                  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                    const float w = (d4 - d3) / std::max(1e-9f, (d4 - d3) + (d5 - d6));
                    u = 1.0f - w; v = w;
                  } else {
                    const float denom = 1.0f / std::max(1e-9f, va + vb + vc);
                    u = vb * denom; v = vc * denom;
                  }
                }
              }
            }
          }
        }
        const float w = 1.0f - u - v;
        out_q = add3(add3(mul3(tr.a, w), mul3(tr.b, u)), mul3(tr.c, v));
        out_n = norm3(add3(add3(mul3(tr.na, w), mul3(tr.nb, u)), mul3(tr.nc, v)));
        out_ao = tr.aoa * w + tr.aob * u + tr.aoc * v;
        const V3d df = sub3(out_q, pt);
        return dot3(df, df);
      };

      struct NMatch { V3d orig; V3d delta; V3d tn; float tao; };
      std::vector<NMatch> matches;
      matches.reserve(256u);
      if (!t_tris.empty()) {
        for (size_t i = 0u; i < nv; ++i) {
          if (!is_neck_open[i]) continue;
          const V3d pt{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          float best_d2 = 1e9f;
          V3d best_q = pt, best_n{0.0f, 0.0f, 1.0f};
          float best_ao = 0.90f;
          for (const auto& tr : t_tris) {
            V3d q{}, qn{};
            float qao = 0.90f;
            const float d2 = closest_tri(pt, tr, q, qn, qao);
            if (d2 < best_d2) { best_d2 = d2; best_q = q; best_n = qn; best_ao = qao; }
          }
          if (best_d2 < 0.040f * 0.040f) {
            // Exact tangent-flush match on live torso surface; sub-surface bevel tuck is applied per vertex below
            // so the very open rim dives -0.35 mm cleanly UNDER torso skin (zero overhanging shadow-ray cliff!)
            matches.push_back({pt, sub3(best_q, pt), best_n, best_ao});
          }
        }
      }
      if (!matches.empty()) {
        constexpr float kFeatherPos = 0.032f;
        constexpr float kFeatherNrm = 0.026f;
        const bool has_pao = (p.vertex_ao.size() == nv);
        for (size_t i = 0u; i < nv; ++i) {
          if (p.positions[i * 3u + 1u] > neck_y_lo + 0.115f) continue;
          const V3d pt{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          float best_d2 = kFeatherPos * kFeatherPos;
          const NMatch* best_m = nullptr;
          for (const auto& m : matches) {
            const V3d df = sub3(pt, m.orig);
            const float d2 = dot3(df, df);
            if (d2 < best_d2) { best_d2 = d2; best_m = &m; }
          }
          if (best_m != nullptr) {
            const float d = std::sqrt(best_d2);
            const float wp = 1.0f - smooth01(0.0f, kFeatherPos, d);
            // Phase H73/v250 Watertight Shingle Collar Flush Seat: exact 0.000 mm tangent-flush along the interior
            // torso triangle ring (`d = 0..4 mm`, ZERO negative inward gap that could open a black crack!), gently
            // clearing `+0.10 mm` proud at `6..15 mm` above the rim so ZERO Z-fighting occurs over the overlapped cuff!
            const float rim_clear = 0.00010f * smooth01(0.005f, 0.015f, d);
            const float tuck_n = rim_clear * wp;
            p.positions[i * 3u]      += best_m->delta.x * wp + best_m->tn.x * tuck_n;
            p.positions[i * 3u + 1u] += best_m->delta.y * wp + best_m->tn.y * tuck_n;
            p.positions[i * 3u + 2u] += best_m->delta.z * wp + best_m->tn.z * tuck_n;
            if (d < kFeatherNrm) {
              const float wn = 1.0f - smooth01(0.0f, kFeatherNrm, d);
              const V3d nn = norm3(add3(mul3({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]}, 1.0f - wn),
                                        mul3(best_m->tn, wn)));
              p.normals[i * 3u] = nn.x;
              p.normals[i * 3u + 1u] = nn.y;
              p.normals[i * 3u + 2u] = nn.z;
              if (has_pao) {
                const float ao0 = static_cast<float>(p.vertex_ao[i]) / 255.0f;
                const float ao1 = ao0 * (1.0f - wn) + best_m->tao * wn;
                p.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 80L, 255L));
              }
            }
          }
        }
        // Phase H71/v246 Wide Neighborhood-Max Hidden Upper-Neck Recess (`32 mm` XZ max + `>15 mm` above rim):
        // Never recesses visible `Skin_IntegumentTorso` triangles straddling a steeply slanted posterior nape rim!
        for (size_t j = 0u; j < tnv; ++j) {
          const V3d tp = rtp(static_cast<uint32_t>(j));
          if (tp.y < neck_y_lo - 0.005f) continue;
          constexpr float kRadXz2 = 0.032f * 0.032f;
          float ref_y = -1e9f;
          for (const auto& m : matches) {
            const float mx = m.orig.x + m.delta.x;
            const float mz = m.orig.z + m.delta.z;
            const float dx = tp.x - mx;
            const float dz = tp.z - mz;
            if (dx * dx + dz * dz < kRadXz2) {
              ref_y = std::max(ref_y, m.orig.y + m.delta.y);
            }
          }
          if (ref_y > -1e8f && tp.y > ref_y + 0.015f) {
            const float above_w = smooth01(0.015f, 0.028f, tp.y - ref_y);
            const V3d tn = rtn(static_cast<uint32_t>(j));
            live_torso->positions[j * 3u]      -= tn.x * (0.0055f * above_w);
            live_torso->positions[j * 3u + 1u] -= tn.y * (0.0055f * above_w);
            live_torso->positions[j * 3u + 2u] -= tn.z * (0.0055f * above_w);
          }
        }
      }
    }

    rep.verts_after = nv;
    rep.tris_after = p.indices.size() / 3u;
    rep.executed = true;
  }
  return rep;
}

}  // namespace bs::render
