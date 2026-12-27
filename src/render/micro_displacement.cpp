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
    part.positions.push_back(0.5f * (part.positions[a * 3u] + part.positions[b * 3u]));
    part.positions.push_back(0.5f * (part.positions[a * 3u + 1u] + part.positions[b * 3u + 1u]));
    part.positions.push_back(0.5f * (part.positions[a * 3u + 2u] + part.positions[b * 3u + 2u]));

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
      if (v < 0.145f) {
        // Gently tuck the lowest subdivided neck boundary ring slightly downward & inward into `Skin_IntegumentTorso`
        // so 4x head subdivision NEVER opens a dark hairline seam under the chin/neck!
        const float rim_t = 1.0f - clamp01((v - 0.04f) / 0.105f);
        p.positions[i * 3u + 1u] -= 0.0022f * rim_t;
        p.positions[i * 3u]      -= p.normals[i * 3u] * (0.00045f * rim_t);
        p.positions[i * 3u + 2u] -= p.normals[i * 3u + 2u] * (0.00045f * rim_t);
        continue;
      }
      const float neck_fade = clamp01((v - 0.19f) / 0.08f) * (1.0f - clamp01((v - 0.84f) / 0.08f));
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
    rep.verts_after = nv;
    rep.tris_after = p.indices.size() / 3u;
    rep.executed = true;
  }
  return rep;
}

}  // namespace bs::render
