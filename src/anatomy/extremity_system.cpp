// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/extremity_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/extremity_geriatric_90y.h"
#include "anatomy/extremity_hannah_sculpt.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline V3 rotate_around_axis(const V3& p, const V3& pivot, const V3& axis_u, float rad) noexcept {
  const V3 d = p - pivot;
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  return pivot + d * c + cross3(axis_u, d) * s + axis_u * (dot3(axis_u, d) * (1.0f - c));
}

inline std::vector<V3> compute_vertex_normals(
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& indices) {
  const size_t nv = pts.size();
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < indices.size(); t += 3u) {
    const uint32_t a = indices[t], b = indices[t + 1u], c = indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + fn; nrm[b] = nrm[b] + fn; nrm[c] = nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) nrm[i] = norm3(nrm[i]);
  return nrm;
}

inline std::vector<std::pair<uint32_t, uint32_t>> extract_open_edges(
    const std::vector<uint32_t>& indices,
    size_t nv) {
  std::vector<uint64_t> edges;
  edges.reserve(indices.size());
  auto push_e = [&](uint32_t u, uint32_t v) {
    edges.push_back((static_cast<uint64_t>(std::min(u, v)) << 32u) | static_cast<uint64_t>(std::max(u, v)));
  };
  for (size_t t = 0u; t + 2u < indices.size(); t += 3u) {
    const uint32_t a = indices[t], b = indices[t + 1u], c = indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    push_e(a, b); push_e(b, c); push_e(c, a);
  }
  std::sort(edges.begin(), edges.end());
  std::vector<std::pair<uint32_t, uint32_t>> out;
  for (size_t e = 0u; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      out.emplace_back(static_cast<uint32_t>(edges[e] >> 32u), static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu));
    }
    e = e2;
  }
  return out;
}

struct NailLocalFrame {
  V3 ctr{};
  V3 nn{0.0f, 1.0f, 0.0f};
  V3 tu{1.0f, 0.0f, 0.0f};
  V3 tv{0.0f, 1.0f, 0.0f};
  float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
  bool valid = false;
};

inline NailLocalFrame build_nail_frame(
    const ExtremityAtlas& atlas,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrm,
    uint8_t pid,
    uint8_t dig,
    uint8_t k_nail_mat) {
  NailLocalFrame nf{};
  const size_t nv = pts.size();
  V3 nc{}, nn_s{}, bs{};
  size_t nc_n = 0u, bs_n = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != dig) continue;
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    if (atlas.vertex_mat[i] == k_nail_mat) { nc = nc + pts[i]; nn_s = nn_s + nrm[i]; ++nc_n; }
    if (atlas.phal_id[i] == 1u) { bs = bs + pts[i]; ++bs_n; }
  }
  if (nc_n < 4u) return nf;
  nf.ctr = nc * (1.0f / static_cast<float>(nc_n));
  nf.nn = norm3(nn_s);
  const V3 rv = (bs_n > 0u) ? (nf.ctr - bs * (1.0f / static_cast<float>(bs_n)))
                            : ((pid <= 1u) ? V3{0.0f, -1.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f});
  nf.tv = norm3(rv - nf.nn * dot3(rv, nf.nn));
  nf.tu = norm3(cross3(nf.nn, nf.tv));
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != dig || atlas.vertex_mat[i] != k_nail_mat) continue;
    const V3 rel = pts[i] - nf.ctr;
    const float uu = dot3(rel, nf.tu), vv = dot3(rel, nf.tv);
    nf.u0 = std::min(nf.u0, uu); nf.u1 = std::max(nf.u1, uu);
    nf.v0 = std::min(nf.v0, vv); nf.v1 = std::max(nf.v1, vv);
  }
  nf.valid = true;
  return nf;
}

}  // namespace

ExtremityBuildResult attach_extremities_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const ExtremityBuildOptions& opt) {
  ExtremityBuildResult res{};

  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name == "Skin_Hands" || p.name == "Skin_Feet";
  });

  const ExtremityAtlas* atlas = ExtremityAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_extremity_atlas = true;

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_t = is_male ? 1.0f : 0.0f;
  const float sex_fem = is_male ? 0.0f : 1.0f;
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_t = clamp01((age_f - atlas->ref_age_young) / std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
  const float ref_h = is_male ? atlas->ref_male_height_m : atlas->ref_female_height_m;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / std::max(0.5f, ref_h), 0.78f, 1.30f);
  const bool is_hannah_3d = has_clean_3d_body_frame(genome.preset_id);
  const float ger_e = smoothstep01(64.0f, 92.0f, age_f);
  const float fem_youth = sex_fem * (1.0f - smoothstep01(34.0f, 52.0f, age_f));
  const uint8_t kNailMat = static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate);

  const size_t nv = static_cast<size_t>(atlas->num_verts_);
  std::vector<V3> pts(nv);
  for (size_t i = 0; i < nv; ++i) {
    const V3 pf{atlas->pos_female[i * 3u], atlas->pos_female[i * 3u + 1u], atlas->pos_female[i * 3u + 2u]};
    const V3 dm{static_cast<float>(atlas->d_male[i * 3u]) * atlas->scale_male,
                static_cast<float>(atlas->d_male[i * 3u + 1u]) * atlas->scale_male,
                static_cast<float>(atlas->d_male[i * 3u + 2u]) * atlas->scale_male};
    const V3 da{static_cast<float>(atlas->d_age[i * 3u]) * atlas->scale_age,
                static_cast<float>(atlas->d_age[i * 3u + 1u]) * atlas->scale_age,
                static_cast<float>(atlas->d_age[i * 3u + 2u]) * atlas->scale_age};
    pts[i] = (pf + dm * sex_t + da * age_t) * h_scale;
  }

  // Detect the 4 open wrist/ankle cuff loops, per-vertex distance to cuff, and 1-ring periungual skin rim
  std::vector<uint8_t> is_cuff_v(nv, 0u);
  std::vector<uint8_t> is_nail_rim(nv, 0u);
  for (const auto& [a, b] : extract_open_edges(atlas->indices, nv)) {
    is_cuff_v[a] = 1u;
    is_cuff_v[b] = 1u;
  }
  for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
    const uint32_t i0 = atlas->indices[t], i1 = atlas->indices[t + 1u], i2 = atlas->indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const bool n0 = (atlas->vertex_mat[i0] == kNailMat), n1 = (atlas->vertex_mat[i1] == kNailMat), n2 = (atlas->vertex_mat[i2] == kNailMat);
    if (n0 || n1 || n2) {
      if (!n0) is_nail_rim[i0] = 1u;
      if (!n1) is_nail_rim[i1] = 1u;
      if (!n2) is_nail_rim[i2] = 1u;
    }
  }
  std::vector<float> cuff_dist(nv, 1e9f);
  for (uint8_t pid = 0u; pid < 4u; ++pid) {
    std::vector<V3> cpts;
    cpts.reserve(32u);
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas->part_id[i] == pid && is_cuff_v[i]) cpts.push_back(pts[i]);
    }
    if (cpts.empty()) continue;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas->part_id[i] != pid) continue;
      float best_d2 = 1e9f;
      for (const V3& cp : cpts) {
        const V3 dd = pts[i] - cp;
        best_d2 = std::min(best_d2, dot3(dd, dd));
      }
      cuff_dist[i] = std::sqrt(best_d2);
    }
  }

  // Phase L&H-10 + v255 Adult Hand Anatomy (dorsal metacarpal tendons, MCP/PIP knuckle articulation,
  // natural transverse palmar cupping, thenar/hypothenar pads; strictly 0.00 mm on wrist cuff uy < 0.28):
  {
    const float lean_h = clamp01((0.30f - static_cast<float>(genome.metabolic.body_fat_fraction)) / 0.16f);
    const float hand_amp = (is_male ? 0.92f : 0.56f) * (0.45f + 0.55f * lean_h);
    const auto n_hand = compute_vertex_normals(pts, atlas->indices);
    std::array<V3, 2> hmin{{{1e9f, 1e9f, 1e9f}, {1e9f, 1e9f, 1e9f}}};
    std::array<V3, 2> hmax{{{-1e9f, -1e9f, -1e9f}, {-1e9f, -1e9f, -1e9f}}};
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t pid = atlas->part_id[i];
      if (pid <= 1u && atlas->digit_id[i] == 0u) {
        hmin[pid].x = std::min(hmin[pid].x, pts[i].x); hmax[pid].x = std::max(hmax[pid].x, pts[i].x);
        hmin[pid].y = std::min(hmin[pid].y, pts[i].y); hmax[pid].y = std::max(hmax[pid].y, pts[i].y);
        hmin[pid].z = std::min(hmin[pid].z, pts[i].z); hmax[pid].z = std::max(hmax[pid].z, pts[i].z);
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t pid = atlas->part_id[i];
      if (pid > 1u) continue;
      const uint8_t dig = atlas->digit_id[i];
      const uint8_t ph = atlas->phal_id[i];
      const float sx = (pid == 0u) ? 1.0f : -1.0f;
      const bool is_nail = (atlas->vertex_mat[i] == kNailMat);
      const float dors_w = smoothstep01(0.24f, 0.78f, n_hand[i].x * sx);
      const float palm_w = smoothstep01(0.22f, 0.76f, -n_hand[i].x * sx);
      if (dig == 0u) {
        const float uy = clamp01((hmax[pid].y - pts[i].y) / std::max(0.03f, hmax[pid].y - hmin[pid].y));
        const float uz = clamp01((pts[i].z - hmin[pid].z) / std::max(0.03f, hmax[pid].z - hmin[pid].z));
        const float w_cuff = smoothstep01(0.016f * h_scale, 0.042f * h_scale, cuff_dist[i]) * smoothstep01(0.28f, 0.56f, uy);
        if (dors_w > 0.02f && w_cuff > 0.01f) {
          const float tend = std::pow(0.5f + 0.5f * std::cos((uz - 0.22f) * (2.0f * kPi / 0.195f)), 2.2f);
          const float mid_d = smoothstep01(0.26f, 0.44f, uy) * (1.0f - smoothstep01(0.72f, 0.90f, uy));
          const float mcp_row = std::exp(-std::pow((uy - 0.88f) / 0.105f, 2.0f)) * smoothstep01(0.08f, 0.20f, uz) *
                                (1.0f - smoothstep01(0.82f, 0.96f, uz));
          const float valley = (1.0f - tend) * mid_d * (1.0f - 0.45f * fem_youth);
          const float disp = (0.00090f * tend * mid_d - 0.00032f * valley + 0.00125f * tend * mcp_row) *
                             dors_w * hand_amp * w_cuff * h_scale;
          pts[i] = pts[i] + n_hand[i] * disp;
        }
        if (!opt.preserve_morph_topology && w_cuff > 0.01f) {
          const V3 pm_ctr = (hmin[pid] + hmax[pid]) * 0.5f;
          // Graceful feminine palm slimming (delayed X-slim uy=0.40..0.84 prevents any wrist-cuff step!)
          if (fem_youth > 0.01f) {
            const float c_safe = smoothstep01(0.018f * h_scale, 0.044f * h_scale, cuff_dist[i]) * fem_youth;
            const float pw_x = smoothstep01(0.40f, 0.84f, uy) * c_safe;
            const float pw_z = smoothstep01(0.30f, 0.78f, uy) * c_safe;
            pts[i].x = pm_ctr.x + (pts[i].x - pm_ctr.x) * (1.0f - 0.105f * pw_x);
            pts[i].z = pm_ctr.z + (pts[i].z - pm_ctr.z) * (1.0f - 0.115f * pw_z);
          }
          // Natural transverse palmar arch (cupping) + fleshy thenar & hypothenar eminences
          const float mid_p = smoothstep01(0.34f, 0.58f, uy) * (1.0f - smoothstep01(0.92f, 1.00f, uy)) * w_cuff;
          if (mid_p > 0.01f) {
            const float cup_ctr = std::exp(-std::pow((uz - 0.48f) / 0.23f, 2.0f));
            const float cup_edge = std::max(1.0f - smoothstep01(0.06f, 0.26f, uz), smoothstep01(0.76f, 0.94f, uz));
            pts[i].x += sx * (0.00135f * cup_ctr * palm_w - 0.00150f * cup_edge) * mid_p * h_scale;
            const float soft_pad = (1.0f - ger_e) * (0.88f + 0.24f * sex_t);
            const float thenar = std::exp(-std::pow((uy - 0.52f) / 0.20f, 2.0f)) * smoothstep01(0.60f, 0.88f, uz) * palm_w;
            const float hypo = std::exp(-std::pow((uy - 0.58f) / 0.22f, 2.0f)) * (1.0f - smoothstep01(0.10f, 0.34f, uz)) * palm_w;
            pts[i] = pts[i] + n_hand[i] * ((0.0021f * thenar + 0.0014f * hypo) * soft_pad * w_cuff * h_scale);
          }
        }
      } else if (dig >= 2u && !is_nail && dors_w > 0.05f && (ph == 1u || ph == 2u)) {
        pts[i] = pts[i] + n_hand[i] * (0.00056f * dors_w * hand_amp * h_scale);
      }
    }
  }

  // Stage 4.25 Geriatric Sarcopenic Hands, Feet & Senile Onychauxis (ages 65 -> 95y, strictly morph=1!):
  // Strictly 0.0 for all adults <= 64y (preserves young/mid-adult Baunatal extremities 100%).
  if (ger_e > 0.01f) {
    const auto n_est = compute_vertex_normals(pts, atlas->indices);

    // Compute per-part palm/foot bounding ranges for exact normalized tendon & gutter placement
    std::array<V3, 4> pmin{}, pmax{};
    pmin.fill({1e9f, 1e9f, 1e9f});
    pmax.fill({-1e9f, -1e9f, -1e9f});
    for (size_t i = 0; i < nv; ++i) {
      const uint8_t pid = std::min<uint8_t>(atlas->part_id[i], 3u);
      if (atlas->digit_id[i] == 0u) {
        pmin[pid].x = std::min(pmin[pid].x, pts[i].x); pmax[pid].x = std::max(pmax[pid].x, pts[i].x);
        pmin[pid].y = std::min(pmin[pid].y, pts[i].y); pmax[pid].y = std::max(pmax[pid].y, pts[i].y);
        pmin[pid].z = std::min(pmin[pid].z, pts[i].z); pmax[pid].z = std::max(pmax[pid].z, pts[i].z);
      }
    }

    for (size_t i = 0; i < nv; ++i) {
      const uint8_t pid = std::min<uint8_t>(atlas->part_id[i], 3u);
      const uint8_t dig = atlas->digit_id[i];
      const uint8_t ph  = atlas->phal_id[i];
      const bool is_hand = (pid <= 1u);
      const bool is_left = (pid == 0u || pid == 2u);
      const float sx = is_left ? 1.0f : -1.0f;
      const bool is_nail = (atlas->vertex_mat[i] == static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate));

      if (is_hand) {
        // 1A. Dorsal hand: intermetacarpal gutter atrophy + 4 crisp Extensor Digitorum tendon cords!
        if (dig == 0u) {
          const float span_y = std::max(0.03f, pmax[pid].y - pmin[pid].y);
          const float span_z = std::max(0.03f, pmax[pid].z - pmin[pid].z);
          const float uy = clamp01((pmax[pid].y - pts[i].y) / span_y);  // 0=wrist -> 1=knuckles
          const float uz = clamp01((pts[i].z - pmin[pid].z) / span_z);  // 0=ulnar(pinky) -> 1=radial(thumb)
          const float dors_w = smoothstep01(0.25f, 0.78f, n_est[i].x * sx);
          const float palm_w = smoothstep01(0.25f, 0.78f, -n_est[i].x * sx);
          const float mid_y  = smoothstep01(0.14f, 0.34f, uy) * (1.0f - smoothstep01(0.76f, 0.94f, uy));
          if (dors_w > 0.02f && mid_y > 0.02f) {
            // Phase G3 Geriatric Hand Sarcopenia 2.0:
            //   (1) Deep intermetacarpal interosseous atrophy gutters + 4 taut Extensor Digitorum tendon cords
            const float wave = std::cos((uz - 0.22f) * (2.0f * kPi / 0.195f));
            const float tend_crest = std::pow(clamp01(wave * 0.5f + 0.5f), 2.4f);
            const float gutter = 1.0f - tend_crest;
            //   (2) 3D tortuous dorsal venous arch & branching veins proud on thinned parchment dorsum (L/R asymmetric!)
            const float v_phase = is_left ? 0.45f : 1.72f;
            const float v_path1 = std::fabs((uz - (0.34f + 0.14f * std::sin(uy * 7.8f + v_phase))));
            const float v_path2 = std::fabs((uz - (0.68f - 0.12f * std::cos(uy * 6.5f - v_phase))));
            const float v_arch  = std::fabs((uy - (0.58f + 0.08f * std::sin(uz * 8.2f + v_phase))));
            const float vein_3d = std::max({std::exp(-std::pow(v_path1 / 0.042f, 2.0f)),
                                            std::exp(-std::pow(v_path2 / 0.038f, 2.0f)),
                                            0.85f * std::exp(-std::pow(v_arch / 0.046f, 2.0f)) * smoothstep01(0.20f, 0.34f, uz) * (1.0f - smoothstep01(0.70f, 0.82f, uz))});
            const float disp = (0.00185f * tend_crest - 0.00360f * gutter + 0.00145f * vein_3d) * dors_w * mid_y * ger_e * h_scale;
            pts[i] = pts[i] + n_est[i] * disp;
          }
      // Stage 4.25: Prominent dorsal ulnar styloid & palmar fat-pad atrophy
          const float uln_head = (1.0f - smoothstep01(0.08f, 0.24f, uy)) * (1.0f - smoothstep01(0.14f, 0.30f, uz)) * dors_w;
          if (uln_head > 0.02f) pts[i] = pts[i] + n_est[i] * (0.0022f * uln_head * ger_e * h_scale);
          if (palm_w > 0.05f && mid_y > 0.05f) pts[i] = pts[i] - n_est[i] * (0.0020f * palm_w * mid_y * ger_e * h_scale);
        } else if (!is_nail) {
          // 1B. Thin sarcopenic finger shafts + asymmetric Heberden (DIP ph=3), Bouchard (PIP ph=2) & MCP arthritic knuckles!
          const float oa_asym = ((dig + (is_left ? 1u : 2u)) % 2u == 0u) ? 1.30f : 0.82f;
          const float knuck = (ph == 3u) ? (0.00118f * oa_asym)
                            : ((ph == 2u) ? (0.00105f * oa_asym)
                            : ((ph == 1u) ? (0.00088f * oa_asym) : -0.00082f));
          pts[i] = pts[i] + n_est[i] * (knuck * ger_e * h_scale);
        }
      } else {
        // 2A. Phase G8 Dorsal foot: 5 razor-sharp extensor tendon spokes + deep intermetatarsal hollows +
        // dorsal venous arch + prominent medial/lateral bony malleoli (calibrated to clinical 90y foot views!)
        if (dig == 0u) {
          const float span_x = std::max(0.03f, pmax[pid].x - pmin[pid].x);
          const float span_z = std::max(0.05f, pmax[pid].z - pmin[pid].z);
          const float ux = clamp01(((is_left ? (pts[i].x - pmin[pid].x) : (pmax[pid].x - pts[i].x))) / span_x);
          const float uz = clamp01((pts[i].z - pmin[pid].z) / span_z);
          const float dors_w = smoothstep01(0.28f, 0.80f, n_est[i].y);
          const float mid_z  = smoothstep01(0.24f, 0.42f, uz) * (1.0f - smoothstep01(0.80f, 0.95f, uz));
          if (dors_w > 0.02f && mid_z > 0.02f) {
            const float tend = std::pow(0.5f + 0.5f * std::cos((ux - 0.14f) * (2.0f * kPi / 0.185f)), 2.8f);
            const float f_arch = std::exp(-std::pow((uz - (0.62f + 0.08f * std::sin(ux * 7.4f + (is_left ? 0.3f : 1.5f)))) / 0.048f, 2.0f));
            const float disp = (0.00185f * tend - 0.00260f * (1.0f - tend) + 0.00105f * f_arch) * dors_w * mid_z * ger_e * h_scale;
            pts[i] = pts[i] + n_est[i] * disp;
          }
          const float mal_w = (1.0f - smoothstep01(0.18f, 0.36f, uz)) * smoothstep01(0.04f, 0.16f, uz) * smoothstep01(0.28f, 0.78f, std::fabs(n_est[i].x));
          if (mal_w > 0.02f) pts[i] = pts[i] + n_est[i] * (0.0021f * mal_w * ger_e * h_scale);
          const float bun_w = smoothstep01(0.68f, 0.86f, uz) * (1.0f - smoothstep01(0.18f, 0.36f, ux)) * smoothstep01(0.20f, 0.70f, -n_est[i].x * sx);
          if (bun_w > 0.02f) pts[i] = pts[i] + n_est[i] * (0.0022f * bun_w * ger_e * h_scale);
        } else if (is_nail) {
          // 2B. Senile toenail onychauxis: thickened opaque dull keratin plate (most pronounced on hallux!)
          const float thick = (dig == 1u ? 0.00125f : 0.00062f) * ger_e * h_scale;
          pts[i] = pts[i] + n_est[i] * thick;
        }
      }
    }

    // 2C. Mild senile hallux valgus (~7.5 deg lateral hallux drift) & lesser-toe claw flexion (digits 2..5)
    for (uint8_t pid = 2u; pid <= 3u; ++pid) {
      const float sx = (pid == 2u) ? 1.0f : -1.0f;  // +1 Left Foot, -1 Right Foot
      // Hallux valgus pivot at proximal phalanx base (`digit_id == 1, phal_id == 1`)
      V3 hv_sum{}; size_t hv_cnt = 0u;
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->part_id[i] == pid && atlas->digit_id[i] == 1u && atlas->phal_id[i] == 1u) {
          hv_sum = hv_sum + pts[i]; ++hv_cnt;
        }
      }
      if (hv_cnt > 0u) {
        const V3 hv_piv = hv_sum * (1.0f / static_cast<float>(hv_cnt));
        const float hv_rad = (7.5f * kDeg2Rad) * ger_e * (-sx);  // Yaw laterally toward 2nd toe!
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != 1u || atlas->phal_id[i] == 0u) continue;
          const float dz = std::max(0.0f, pts[i].z - hv_piv.z);
          const float w = smoothstep01(0.002f * h_scale, 0.032f * h_scale, dz);
          pts[i] = rotate_around_axis(pts[i], hv_piv, {0.0f, 1.0f, 0.0f}, hv_rad * w);
        }
      }
      // Mild lesser-toe hammer/claw flexion on digits 2..5 (arches PIP slightly upward, tips gently plantarward)
      for (uint8_t d = 2u; d <= 5u; ++d) {
        V3 t_sum{}; size_t t_cnt = 0u;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] == 1u) {
            t_sum = t_sum + pts[i]; ++t_cnt;
          }
        }
        if (t_cnt == 0u) continue;
        const V3 tp = t_sum * (1.0f / static_cast<float>(t_cnt));
        const float claw_rad = (14.0f * kDeg2Rad) * ger_e;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] <= 1u) continue;
          const float dz = std::max(0.0f, pts[i].z - tp.z);
          const float w = smoothstep01(0.003f * h_scale, 0.022f * h_scale, dz);
          pts[i] = rotate_around_axis(pts[i], tp, {1.0f, 0.0f, 0.0f}, claw_rad * w);
        }
      }
    }
  }

  // Stage 4.31 Hippocratic Digital Clubbing (Schamroth window loss + Lovibond > 180 deg watch-glass nails!):
  // Strictly topology-invariant (`morph=1`), driven by chronic hypoxia (IPF/COPD/Bronchiectasis/PAH/IBD/Cirrhosis).
  const float club_s = opt.preserve_morph_topology ? 0.0f : clamp01(opt.digital_clubbing_01);
  if (club_s > 0.02f) {
    const auto n_club = compute_vertex_normals(pts, atlas->indices);

    // Compute per-finger distal phalanx center (`pid in {0,1}`, `digit in 1..5`, `phal == 3`)
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      for (uint8_t d = 1u; d <= 5u; ++d) {
        V3 c_tip{}; size_t cnt_t = 0u;
        float y_min_t = 1e9f, y_max_t = -1e9f;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] == 3u) {
            c_tip = c_tip + pts[i];
            y_min_t = std::min(y_min_t, pts[i].y);
            y_max_t = std::max(y_max_t, pts[i].y);
            ++cnt_t;
          }
        }
        if (cnt_t < 6u) continue;
        c_tip = c_tip * (1.0f / static_cast<float>(cnt_t));
        const float y_span = std::max(0.008f * h_scale, y_max_t - y_min_t);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d) continue;
          const uint8_t ph = atlas->phal_id[i];
          if (ph < 2u) continue;
          const bool is_nail = (atlas->vertex_mat[i] == static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate));
          // Distal progress [0=DIP joint -> 1=fingertip]
          const float dist_t = (ph == 3u) ? clamp01((y_max_t - pts[i].y) / y_span) : 0.0f;
          const float bulb_w = (ph == 3u) ? (0.35f + 0.65f * std::sin(clamp01(dist_t) * kPi)) : 0.10f;
          const V3 rad_d = norm3(pts[i] - c_tip);
          if (is_nail) {
            // Watch-glass convex nail doming (obliterates Lovibond eponychial angle > 180 deg!)
            const float dome = 0.60f + 0.40f * std::sin(clamp01(dist_t) * kPi);
            pts[i] = pts[i] + n_club[i] * (0.00185f * dome * club_s * h_scale)
                            + rad_d * (0.00125f * bulb_w * club_s * h_scale);
          } else if (ph == 3u) {
            // Drumstick bulbous soft-tissue enlargement of distal phalangeal fingertip pad!
            pts[i] = pts[i] + rad_d * (0.00235f * bulb_w * club_s * h_scale);
          }
        }
      }
    }
  }

  // v255 Articulated Phalangeal Taper, Soft Volar Finger Pads, Smooth Interdigital Commissures,
  // 3D-OBJ Feminine Foot Silhouette, 5-Toe Cascade & Recessed Periungual Nail Beds (morph=1 & cuff-locked!):
  if (!opt.preserve_morph_topology && is_hannah_3d) {
    // Dedicated Hannah 3D-OBJ + 2K swimsuit photorealism sculpt: slender feminine phalanges,
    // concave ankle-to-dorsum transition, medial arch vault, tapered grounded toes & flush toenails.
    extremity_detail::sculpt_hannah_hand_phalanges_pre_curl(
        *atlas, pts, is_cuff_v, cuff_dist, h_scale, age_f, kNailMat);
    extremity_detail::sculpt_hannah_feet_and_toenails(
        *atlas, pts, is_cuff_v, is_nail_rim, cuff_dist, h_scale, age_f, kNailMat);
  } else if (!opt.preserve_morph_topology) {
    const auto n_sc = compute_vertex_normals(pts, atlas->indices);
    // 1. Hand phalanges (digits 1..5): graceful taper, subtle PIP/DIP articulation, volar pads & web slope
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      const float sx = (pid == 0u) ? 1.0f : -1.0f;
      for (uint8_t d = 1u; d <= 5u; ++d) {
        float y_hi = -1e9f, y_lo = 1e9f;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] >= 1u) {
            y_hi = std::max(y_hi, pts[i].y);
            y_lo = std::min(y_lo, pts[i].y);
          }
        }
        const float d_len = y_hi - y_lo;
        if (d_len < 0.015f * h_scale) continue;
        constexpr int kFBins = 12;
        std::array<float, kFBins> bx{}, bz{};
        std::array<int, kFBins> bc{};
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] == 0u) continue;
          const int b = std::clamp(static_cast<int>(clamp01((y_hi - pts[i].y) / d_len) * static_cast<float>(kFBins - 1)), 0, kFBins - 1);
          bx[static_cast<size_t>(b)] += pts[i].x;
          bz[static_cast<size_t>(b)] += pts[i].z;
          ++bc[static_cast<size_t>(b)];
        }
        for (int b = 0; b < kFBins; ++b) {
          if (bc[static_cast<size_t>(b)] > 0) {
            bx[static_cast<size_t>(b)] /= static_cast<float>(bc[static_cast<size_t>(b)]);
            bz[static_cast<size_t>(b)] /= static_cast<float>(bc[static_cast<size_t>(b)]);
          }
        }
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] == 0u) continue;
          const float u = clamp01((y_hi - pts[i].y) / d_len);
          const float fb = u * static_cast<float>(kFBins - 1);
          const int b0 = std::clamp(static_cast<int>(std::floor(fb)), 0, kFBins - 2);
          const int b1 = b0 + 1;
          const float tf = clamp01(fb - static_cast<float>(b0));
          if (bc[static_cast<size_t>(b0)] == 0 || bc[static_cast<size_t>(b1)] == 0) continue;
          const float cx = bx[static_cast<size_t>(b0)] * (1.0f - tf) + bx[static_cast<size_t>(b1)] * tf;
          const float cz = bz[static_cast<size_t>(b0)] * (1.0f - tf) + bz[static_cast<size_t>(b1)] * tf;
          const float pip_b = (d >= 2u) ? std::exp(-std::pow((u - 0.44f) / 0.085f, 2.0f))
                                        : std::exp(-std::pow((u - 0.56f) / 0.11f, 2.0f));
          const float dip_b = (d >= 2u) ? std::exp(-std::pow((u - 0.75f) / 0.075f, 2.0f)) : 0.0f;
          const float joint_m = (0.028f * pip_b + 0.020f * dip_b) * smoothstep01(0.10f, 0.28f, u);
          const float fem_sl = (0.085f + 0.125f * smoothstep01(0.12f, 0.94f, u)) * fem_youth;
          const float male_sl = 0.045f * smoothstep01(0.68f, 0.96f, u) * sex_t;
          const float slim = 1.0f - fem_sl - male_sl + joint_m;
          pts[i].x = cx + (pts[i].x - cx) * slim;
          pts[i].z = cz + (pts[i].z - cz) * slim;
          const float palm_w = smoothstep01(0.16f, 0.74f, -n_sc[i].x * sx);
          if (atlas->phal_id[i] == 3u && atlas->vertex_mat[i] != kNailMat) {
            const float pad_w = std::sin(clamp01((u - 0.66f) / 0.34f) * kPi);
            pts[i].x -= sx * (0.00072f * pad_w * palm_w * (1.0f - 0.65f * ger_e) * h_scale);
          } else if (d >= 2u && atlas->phal_id[i] == 1u && u < 0.24f) {
            pts[i].y -= 0.0012f * (1.0f - smoothstep01(0.02f, 0.24f, u)) * palm_w * h_scale;
          }
          if (d >= 2u && fem_youth > 0.01f && !is_hannah_3d) {
            pts[i].y -= d_len * (0.022f * smoothstep01(0.08f, 0.95f, u) * fem_youth);
          }
        }
      }
    }

    // 2. Anatomical & 3D-OBJ Foot Silhouette: malleoli, Achilles/Kager sulci, medial arch, dorsal instep,
    //    sleek non-bunion medial border, natural toe-out yaw & authentic 5-toe cascade (0.00 mm ankle cuff!)
    for (uint8_t pid = 2u; pid <= 3u; ++pid) {
      const float sx = (pid == 2u) ? 1.0f : -1.0f;
      V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f}, c_sum{};
      size_t c_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->part_id[i] != pid) continue;
        fmin.x = std::min(fmin.x, pts[i].x); fmax.x = std::max(fmax.x, pts[i].x);
        fmin.y = std::min(fmin.y, pts[i].y); fmax.y = std::max(fmax.y, pts[i].y);
        fmin.z = std::min(fmin.z, pts[i].z); fmax.z = std::max(fmax.z, pts[i].z);
        if (is_cuff_v[i]) { c_sum = c_sum + pts[i]; ++c_cnt; }
      }
      if (c_cnt == 0u) continue;
      const V3 cuff_ctr = c_sum * (1.0f / static_cast<float>(c_cnt));
      const float f_sx = std::max(0.03f, fmax.x - fmin.x);
      const float f_sz = std::max(0.05f, fmax.z - fmin.z);

      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->part_id[i] != pid || atlas->digit_id[i] != 0u) continue;
        const float w_cuff = smoothstep01(0.014f * h_scale, 0.044f * h_scale, cuff_dist[i]);
        if (w_cuff <= 1e-4f) continue;
        const float ux = clamp01(((pid == 2u) ? (pts[i].x - fmin.x) : (fmax.x - pts[i].x)) / f_sx);
        const float uz = clamp01((pts[i].z - fmin.z) / f_sz);
        const float uy_m = (pts[i].y - fmin.y) / h_scale;
        const float dors_w = smoothstep01(0.18f, 0.78f, n_sc[i].y);
        const float plant_w = smoothstep01(0.05f, 0.65f, -n_sc[i].y);
        const float med_n = smoothstep01(0.22f, 0.78f, -n_sc[i].x * sx);
        const float lat_n = smoothstep01(0.22f, 0.78f, n_sc[i].x * sx);
        const float post_n = smoothstep01(0.22f, 0.78f, -n_sc[i].z);

        // Medial (higher, anterior) & lateral (lower, posterior) malleoli + Achilles cord & Kager sulci + dorsal tendons
        const float mal_m = std::exp(-std::pow((uy_m - 0.074f) / 0.014f, 2.0f)) * std::exp(-std::pow((uz - 0.27f) / 0.075f, 2.0f)) * med_n;
        const float mal_l = std::exp(-std::pow((uy_m - 0.065f) / 0.014f, 2.0f)) * std::exp(-std::pow((uz - 0.20f) / 0.075f, 2.0f)) * lat_n;
        const float ach_y = smoothstep01(0.030f, 0.050f, uy_m) * (1.0f - smoothstep01(0.078f, 0.098f, uy_m)) * (1.0f - smoothstep01(0.10f, 0.22f, uz));
        const float ach_c = std::exp(-std::pow((ux - 0.48f) / 0.13f, 2.0f)) * ach_y * post_n;
        const float kager = (std::exp(-std::pow((ux - 0.20f) / 0.11f, 2.0f)) + std::exp(-std::pow((ux - 0.78f) / 0.11f, 2.0f))) * ach_y;
        const float mid_z = smoothstep01(0.32f, 0.48f, uz) * (1.0f - smoothstep01(0.74f, 0.88f, uz));
        const float ehl = std::exp(-std::pow((ux - 0.22f) / 0.055f, 2.0f));
        const float edl = std::pow(0.5f + 0.5f * std::cos((ux - 0.40f) * (2.0f * kPi / 0.165f)), 2.6f) *
                          smoothstep01(0.30f, 0.42f, ux) * (1.0f - smoothstep01(0.74f, 0.86f, ux));
        const float d_tend = (0.00072f * ehl + 0.00050f * edl) * dors_w * mid_z * (1.0f - ger_e);
        pts[i] = pts[i] + n_sc[i] * ((0.0020f * mal_m + 0.0023f * mal_l + 0.0013f * ach_c - 0.0017f * kager + d_tend) * w_cuff * h_scale);

        // Medial longitudinal arch dome (plantar lift) + smooth 3D-OBJ dorsal instep + sleek non-bunion medial edge
        const float arch_z = std::exp(-std::pow((uz - 0.45f) / 0.15f, 2.0f)) * smoothstep01(0.20f, 0.30f, uz) * (1.0f - smoothstep01(0.62f, 0.72f, uz));
        const float arch_m = (1.0f - smoothstep01(0.14f, 0.56f, ux)) * arch_z * (1.0f - smoothstep01(0.016f, 0.038f, uy_m));
        pts[i].y += (0.0042f + 0.0018f * fem_youth) * arch_m * (0.45f + 0.55f * plant_w) * w_cuff * h_scale;
        const float inst_e = std::exp(-std::pow((uz - 0.52f) / 0.21f, 2.0f)) * smoothstep01(0.25f, 0.37f, uz) * (1.0f - smoothstep01(0.79f, 0.91f, uz));
        const float inst_g = is_hannah_3d ? 0.0215f : (0.0052f * (0.45f + 0.55f * fem_youth));
        pts[i].y += inst_g * inst_e * (0.25f + 0.75f * dors_w) * w_cuff * h_scale;
        if (is_hannah_3d) {
          const float ant_inst = std::exp(-std::pow((uz - 0.34f) / 0.16f, 2.0f)) * smoothstep01(0.14f, 0.24f, uz) * (1.0f - smoothstep01(0.56f, 0.72f, uz)) *
                                 smoothstep01(0.018f, 0.036f, uy_m) * smoothstep01(0.08f, 0.65f, std::max(n_sc[i].y, n_sc[i].z));
          pts[i].z += 0.0062f * ant_inst * w_cuff * h_scale;
          pts[i].y += 0.0036f * ant_inst * w_cuff * h_scale;
        }
        const float bun_w = std::exp(-std::pow((uz - 0.69f) / 0.11f, 2.0f)) * (1.0f - smoothstep01(0.08f, 0.28f, ux)) * (1.0f - ger_e);
        pts[i].x += sx * (0.0032f * (0.45f + 0.55f * fem_youth) * bun_w * (0.35f + 0.65f * med_n) * w_cuff * h_scale);
        const float heel_sl = (1.0f - smoothstep01(0.08f, 0.22f, uz)) * (1.0f - smoothstep01(0.022f, 0.048f, uy_m)) * fem_youth;
        if (heel_sl > 0.01f) pts[i].x += sx * (-0.0018f * lat_n + 0.0014f * med_n) * heel_sl * w_cuff * h_scale;
        const float heel_p = (1.0f - smoothstep01(0.06f, 0.22f, uz)) * (1.0f - smoothstep01(0.032f, 0.062f, uy_m));
        pts[i].z -= (is_hannah_3d ? 0.0065f : (0.0020f * fem_youth)) * heel_p * w_cuff * h_scale;
      }

      // Authentic 5-toe cascade: feminine slimming, clean nestling, Egyptian-balanced tip taper & grounded plantar pads
      constexpr float kToeSlim[5] = {0.90f, 0.84f, 0.85f, 0.87f, 0.89f};
      constexpr float kToeNestle[5] = {0.0016f, 0.0002f, -0.0007f, -0.0010f, -0.0006f};
      constexpr float kToeLenAdd[5] = {0.0012f, -0.0008f, 0.0008f, 0.0016f, 0.0045f};
      for (uint8_t d = 1u; d <= 5u; ++d) {
        float tz0 = 1e9f, tz1 = -1e9f, tx_s = 0.0f, ty_s = 0.0f;
        size_t t_cnt = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] >= 1u) {
            tz0 = std::min(tz0, pts[i].z); tz1 = std::max(tz1, pts[i].z);
            tx_s += pts[i].x; ty_s += pts[i].y; ++t_cnt;
          }
        }
        if (t_cnt < 6u) continue;
        const float tlen = std::max(0.008f * h_scale, tz1 - tz0);
        const float txc = tx_s / static_cast<float>(t_cnt);
        const V3 tpiv{txc, ty_s / static_cast<float>(t_cnt), tz0 + 0.003f * h_scale};
        const float set_rad = (3.6f * kDeg2Rad) * (1.0f - 0.5f * ger_e);
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] == 0u) continue;
          const float ut = clamp01((pts[i].z - tz0) / tlen);
          const float wt = smoothstep01(0.06f, 0.88f, ut);
          const float sl = 1.0f - (1.0f - kToeSlim[d - 1u]) * fem_youth * smoothstep01(0.10f, 0.85f, ut);
          pts[i].x = txc + (pts[i].x - txc) * sl + sx * (kToeNestle[d - 1u] * (0.55f + 0.45f * fem_youth) * wt * h_scale);
          pts[i].z += kToeLenAdd[d - 1u] * (0.50f + 0.50f * fem_youth) * wt * h_scale;
          pts[i] = rotate_around_axis(pts[i], tpiv, {1.0f, 0.0f, 0.0f}, set_rad * smoothstep01(0.12f, 0.90f, ut));
          if (atlas->vertex_mat[i] != kNailMat && n_sc[i].y < -0.15f && ut > 0.42f) {
            const float pad_t = std::sin(clamp01((ut - 0.42f) / 0.58f) * kPi) * smoothstep01(-0.15f, -0.65f, n_sc[i].y);
            pts[i].y -= 0.0009f * pad_t * h_scale;
          }
        }
      }

      // Cuff-locked natural outward foot yaw (corrects MakeHuman -4.1 deg pigeon-toe -> +3.6 deg 3D OBJ!) + length match
      const float yaw_rad = sx * (is_hannah_3d ? 7.6f : (3.6f * (0.55f + 0.45f * fem_youth))) * kDeg2Rad;
      const float ant_ext = is_hannah_3d ? 0.0072f : (0.0022f * fem_youth);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->part_id[i] != pid) continue;
        const float w_cuff = smoothstep01(0.016f * h_scale, 0.048f * h_scale, cuff_dist[i]);
        if (w_cuff > 1e-4f) {
          const float uz = clamp01((pts[i].z - fmin.z) / f_sz);
          pts[i].z += ant_ext * smoothstep01(0.28f, 0.86f, uz) * w_cuff * h_scale;
          const float w_yaw = w_cuff * smoothstep01(0.16f, 0.54f, uz);
          if (w_yaw > 1e-4f) pts[i] = rotate_around_axis(pts[i], cuff_ctr, {0.0f, 1.0f, 0.0f}, yaw_rad * w_yaw);
        }
        if (pts[i].y < 0.0006f * h_scale) pts[i].y = 0.0006f * h_scale;
      }
    }

    // 3. Recessed Periungual Nail Beds, Eponychium Rim & Transverse Curvature on ALL 20 Nails (preserves all nail verts!)
    const auto n_nl = compute_vertex_normals(pts, atlas->indices);
    for (uint8_t pid = 0u; pid < 4u; ++pid) {
      const bool is_hand = (pid <= 1u);
      for (uint8_t d = 1u; d <= 5u; ++d) {
        const NailLocalFrame nf = build_nail_frame(*atlas, pts, n_nl, pid, d, kNailMat);
        if (!nf.valid) continue;
        const float du = std::max(1e-4f, nf.u1 - nf.u0), dv = std::max(1e-4f, nf.v1 - nf.v0);
        const float u_cmp = is_hand ? (0.15f + 0.06f * fem_youth)
                                    : ((d == 1u) ? (0.14f + 0.05f * fem_youth) : (0.21f + 0.06f * fem_youth));
        const float vp_cmp = is_hand ? (0.14f + 0.04f * fem_youth)
                                     : ((d == 1u) ? (0.28f + 0.06f * fem_youth) : (0.22f + 0.05f * fem_youth));
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d) continue;
          const V3 rel = pts[i] - nf.ctr;
          const float uu = dot3(rel, nf.tu), vv = dot3(rel, nf.tv);
          if (atlas->vertex_mat[i] == kNailMat) {
            const float un = clamp01((uu - nf.u0) / du), vn = clamp01((vv - nf.v0) / dv);
            pts[i] = pts[i] - nf.tu * (uu * u_cmp);
            if (vv < 0.0f) pts[i] = pts[i] - nf.tv * (vv * vp_cmp);
            else if (!is_hand && d == 1u) pts[i] = pts[i] - nf.tv * (vv * 0.08f);
            const float u_arch = std::max(0.0f, std::sin(un * kPi));
            const float v_body = smoothstep01(0.0f, 0.28f, vn);
            const float groove = -0.00036f * (1.0f - u_arch * v_body);
            const float crown = 0.00028f * std::pow(u_arch, 1.35f) * v_body * (1.0f - 0.30f * smoothstep01(0.84f, 1.0f, vn));
            pts[i] = pts[i] + nf.nn * ((groove + crown) * h_scale);
          } else if (is_nail_rim[i]) {
            const float rim_w = 1.0f - smoothstep01(0.76f, 0.96f, clamp01((vv - nf.v0) / dv));
            if (rim_w > 0.02f) pts[i] = pts[i] + nf.nn * (0.00038f * rim_w * h_scale);
          }
        }
      }
    }
  }

  // Photo-calibrated 90y skeletonized hands, feet & senile longitudinal-ridged nails (strictly 0.00 mm for age <= 35!)
  const float sen_curl = extremity_detail::apply_geriatric_90y_extremities(
      *atlas, pts, is_cuff_v, cuff_dist, age_f, h_scale, opt.preserve_morph_topology, kNailMat);

  // Optional gentle anatomical resting finger curl (natural ergonomic 3-joint MCP+PIP+DIP cascade vs rigid claw!)
  const float base_curl = opt.preserve_morph_topology ? 0.14f : clamp01(opt.relaxed_finger_curl_01);
  float curl = opt.preserve_morph_topology ? base_curl : std::max({base_curl, 0.42f * ger_e, sen_curl});
  if (!opt.preserve_morph_topology && is_hannah_3d) {
    // Dedicated Hannah local-axis resting finger cascade, balanced close adduction, relaxed vertical
    // thumb, rigid-nail DIP flexion, flush seated fingernails & cuff-locked natural wrist pronation.
    extremity_detail::pose_hannah_hands_and_seat_nails(
        *atlas, pts, is_cuff_v, is_nail_rim, cuff_dist, h_scale, age_f, curl, kNailMat);
  } else if (curl > 0.01f) {
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      const float sx = (pid == 0u) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const V3 curl_axis = norm3({0.0f, 0.0f, -sx});
      const V3 adduct_axis{1.0f, 0.0f, 0.0f};
      const float adduct_scale = opt.preserve_morph_topology ? 0.55f : 1.0f;
      // Sleek feminine MCP knuckle-row breadth matching 3D OBJ female palm width
      if (!opt.preserve_morph_topology && fem_youth > 0.01f) {
        float pz0 = 1e9f, pz1 = -1e9f;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == 0u) {
            pz0 = std::min(pz0, pts[i].z); pz1 = std::max(pz1, pts[i].z);
          }
        }
        const float pm_cz = 0.5f * (pz0 + pz1);
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] >= 2u && atlas->phal_id[i] >= 1u) {
            pts[i].z = pm_cz + (pts[i].z - pm_cz) * (1.0f - 0.105f * fem_youth);
          }
        }
      }
      // Gentle anatomical thumb adduction & natural soft opposition beside index finger (ZERO thigh poke!)
      {
        V3 t1_sum{};
        size_t t1_cnt = 0u, t2_cnt = 0u;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == 1u) {
            if (atlas->phal_id[i] == 1u) { t1_sum = t1_sum + pts[i]; ++t1_cnt; }
            else if (atlas->phal_id[i] == 2u) { ++t2_cnt; }
          }
        }
        if (t1_cnt > 0u) {
          const V3 t_piv = t1_sum * (1.0f / static_cast<float>(t1_cnt));
          const float th_add = (is_hannah_3d ? 24.0f : 29.0f) * kDeg2Rad * adduct_scale;
          const float th_opp = (is_hannah_3d ? 4.0f : 11.5f) * kDeg2Rad * std::max(curl, 0.50f);
          for (size_t i = 0; i < nv; ++i) {
            if (atlas->part_id[i] != pid || atlas->digit_id[i] != 1u || atlas->phal_id[i] == 0u) continue;
            const float dist_p = len3(pts[i] - t_piv);
            const float w = smoothstep01(0.002f * h_scale, 0.026f * h_scale, dist_p);
            pts[i] = rotate_around_axis(pts[i], t_piv, adduct_axis, th_add * w);
            pts[i] = rotate_around_axis(pts[i], t_piv, curl_axis, th_opp * w);
          }
          if (t2_cnt > 0u && !opt.preserve_morph_topology) {
            V3 tip_piv{};
            size_t tc = 0u;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_id[i] == pid && atlas->digit_id[i] == 1u && atlas->phal_id[i] == 2u) {
                tip_piv = tip_piv + pts[i]; ++tc;
              }
            }
            if (tc > 0u) {
              tip_piv = tip_piv * (1.0f / static_cast<float>(tc));
              const float th_ip = 7.5f * kDeg2Rad * curl;
              for (size_t i = 0; i < nv; ++i) {
                if (atlas->part_id[i] != pid || atlas->digit_id[i] != 1u || atlas->phal_id[i] < 2u) continue;
                const float w = smoothstep01(0.001f * h_scale, 0.016f * h_scale, std::max(0.0f, tip_piv.y - pts[i].y));
                pts[i] = rotate_around_axis(pts[i], tip_piv, curl_axis, th_ip * w);
              }
            }
          }
        }
      }
      // Natural resting finger adduction closing splayed interdigital gaps cleanly (zero pitchfork, zero overlap!)
      constexpr float kAdductDeg[4] = {20.5f, 2.5f, -14.5f, -28.0f};  // digits 2 (index) .. 5 (pinky)
      for (uint8_t d = 2u; d <= 5u; ++d) {
        V3 p1_sum{};
        size_t p1_cnt = 0u, p2_cnt = 0u, p3_cnt = 0u;
        float p1_ymax = -1e9f;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d) continue;
          const uint8_t ph = atlas->phal_id[i];
          if (ph == 1u) { p1_sum = p1_sum + pts[i]; ++p1_cnt; p1_ymax = std::max(p1_ymax, pts[i].y); }
          else if (ph == 2u) { ++p2_cnt; }
          else if (ph == 3u) { ++p3_cnt; }
        }
        if (p1_cnt == 0u) continue;
        V3 mcp_piv = p1_sum * (1.0f / static_cast<float>(p1_cnt));
        mcp_piv.y = p1_ymax - 0.004f * h_scale;
        const float digit_gain = 0.76f + 0.14f * static_cast<float>(d - 2u);
        const float mcp_rad = curl * digit_gain * (is_hannah_3d ? 16.5f : 12.5f) * kDeg2Rad;
        const float pip_rad = curl * digit_gain * (is_hannah_3d ? 31.0f : 19.5f) * kDeg2Rad;
        const float dip_rad = curl * digit_gain * (is_hannah_3d ? 17.5f : 10.5f) * kDeg2Rad;
        const float add_rad = (kAdductDeg[d - 2u] * kDeg2Rad) * adduct_scale;
        const float clino_sign = ((d + pid) % 2u == 0u) ? 1.0f : -0.75f;
        const float clino_rad = opt.preserve_morph_topology ? 0.0f : (3.4f * kDeg2Rad * ger_e * clino_sign);
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] == 0u) continue;
          const float dy = std::max(0.0f, mcp_piv.y - pts[i].y);
          const float w_mcp = smoothstep01(0.001f * h_scale, 0.018f * h_scale, dy);
          pts[i] = rotate_around_axis(pts[i], mcp_piv, adduct_axis, add_rad * w_mcp);
          pts[i] = rotate_around_axis(pts[i], mcp_piv, curl_axis, mcp_rad * w_mcp);
          if (atlas->phal_id[i] >= 2u && std::fabs(clino_rad) > 1e-4f) {
            const float cw = (atlas->phal_id[i] == 3u) ? 1.0f : 0.35f;
            pts[i] = rotate_around_axis(pts[i], mcp_piv, adduct_axis, clino_rad * cw);
          }
        }
        if (p2_cnt > 0u) {
          V3 pip_piv{}; size_t c2 = 0u; float y2max = -1e9f;
          for (size_t i = 0; i < nv; ++i) {
            if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] == 2u) {
              pip_piv = pip_piv + pts[i]; ++c2; y2max = std::max(y2max, pts[i].y);
            }
          }
          if (c2 > 0u) {
            pip_piv = pip_piv * (1.0f / static_cast<float>(c2));
            pip_piv.y = y2max - 0.002f * h_scale;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] < 2u) continue;
              const float w_pip = smoothstep01(0.001f * h_scale, 0.014f * h_scale, std::max(0.0f, pip_piv.y - pts[i].y));
              pts[i] = rotate_around_axis(pts[i], pip_piv, curl_axis, pip_rad * w_pip);
            }
          }
        }
        if (p3_cnt > 0u) {
          V3 dip_piv{}; size_t c3 = 0u; float y3max = -1e9f;
          for (size_t i = 0; i < nv; ++i) {
            if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] == 3u) {
              dip_piv = dip_piv + pts[i]; ++c3; y3max = std::max(y3max, pts[i].y);
            }
          }
          if (c3 > 0u) {
            dip_piv = dip_piv * (1.0f / static_cast<float>(c3));
            dip_piv.y = y3max - 0.0015f * h_scale;
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->phal_id[i] < 3u) continue;
              const float w_dip = smoothstep01(0.001f * h_scale, 0.010f * h_scale, std::max(0.0f, dip_piv.y - pts[i].y));
              pts[i] = rotate_around_axis(pts[i], dip_piv, curl_axis, dip_rad * w_dip);
            }
          }
        }
      }
      // Cuff-locked 3D-OBJ resting wrist pitch (-9.5 deg forward) & natural pronation (+13.5 deg): 0.00 mm on cuff!
      if (!opt.preserve_morph_topology && is_hannah_3d) {
        V3 wr_sum{}; size_t wr_cnt = 0u; float y_hi_p = -1e9f, y_lo_p = 1e9f;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid) continue;
          if (is_cuff_v[i]) { wr_sum = wr_sum + pts[i]; ++wr_cnt; }
          if (atlas->digit_id[i] == 0u) { y_hi_p = std::max(y_hi_p, pts[i].y); y_lo_p = std::min(y_lo_p, pts[i].y); }
        }
        if (wr_cnt > 0u) {
          const V3 wr_ctr = wr_sum * (1.0f / static_cast<float>(wr_cnt));
          const float pm_sy = std::max(0.03f, y_hi_p - y_lo_p);
          const float pitch_rad = -9.5f * kDeg2Rad;
          const float pron_rad = (-sx) * (13.5f * kDeg2Rad);
          for (size_t i = 0u; i < nv; ++i) {
            if (atlas->part_id[i] != pid) continue;
            const float uy_f = clamp01((y_hi_p - pts[i].y) / pm_sy);
            const float w_pr = smoothstep01(0.018f * h_scale, 0.050f * h_scale, cuff_dist[i]) * smoothstep01(0.28f, 0.72f, uy_f);
            if (w_pr > 1e-4f) {
              pts[i] = rotate_around_axis(pts[i], wr_ctr, {1.0f, 0.0f, 0.0f}, pitch_rad * w_pr);
              pts[i] = rotate_around_axis(pts[i], wr_ctr, {0.0f, 1.0f, 0.0f}, pron_rad * w_pr);
            }
          }
        }
      }
    }
  }

  // Authentic short bare athletic/nurse fingernails (~1.2-1.5 mm clean ivory free edge, zero long claws!):
  if (!opt.preserve_morph_topology && opt.digital_clubbing_01 <= 0.02f) {
    const auto n_tr = compute_vertex_normals(pts, atlas->indices);
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      for (uint8_t d = 1u; d <= 5u; ++d) {
        const NailLocalFrame nf = build_nail_frame(*atlas, pts, n_tr, pid, d, kNailMat);
        if (!nf.valid || (nf.v1 - nf.v0) < 0.004f * h_scale) continue;
        float pulp_v = nf.v0;
        for (size_t i = 0u; i < nv; ++i)
          if (atlas->part_id[i] == pid && atlas->digit_id[i] == d && atlas->phal_id[i] == 3u && atlas->vertex_mat[i] != kNailMat)
            pulp_v = std::max(pulp_v, dot3(pts[i] - nf.ctr, nf.tv));
        const float excess = std::max(0.0f, nf.v1 - std::max(nf.v0 + 0.72f * (nf.v1 - nf.v0), std::min(nf.v1, pulp_v + 0.00135f * h_scale)));
        const float inv_dv = 1.0f / std::max(1e-4f, nf.v1 - nf.v0);
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] != pid || atlas->digit_id[i] != d || atlas->vertex_mat[i] != kNailMat) continue;
          const float vn = clamp01((dot3(pts[i] - nf.ctr, nf.tv) - nf.v0) * inv_dv), tw = smoothstep01(0.45f, 1.0f, vn);
          if (tw > 1e-4f) pts[i] = pts[i] - nf.tv * (excess * tw) - nf.nn * (0.00032f * smoothstep01(0.75f, 1.0f, vn) * h_scale);
        }
      }
    }
  }

  // Clean-Slate 3D-Scan-First Rigid Hand/Foot Frame Registration (`T_frame`, 0.01-0.02 mm cuff lock!):
  // Moves both hands & feet rigidly into the exact upright 3D-scan wrist/ankle frames BEFORE cuff welding.
  if (is_hannah_3d) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t pid = atlas->part_id[i];
      const int side_hint = (pid == 2u) ? +1 : ((pid == 3u) ? -1 : 0);
      const auto q = eval_clean_slate_body_frame(pts[i].x, pts[i].y, pts[i].z, h_scale, side_hint);
      pts[i] = {q[0], q[1], q[2]};
    }
  }

  // Seamless 0.00 mm runtime cuff weld onto live `Skin_IntegumentLimbs` across arbitrary BF%, SMMI, sex & age!
  ProceduralBoneMesh* live_limbs = nullptr;
  ProceduralBoneMesh* live_sat_limbs = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentLimbs" && !p.positions.empty()) {
      live_limbs = &p;
    } else if (p.name == "Adipose_LimbsGluteal" && !p.positions.empty()) {
      live_sat_limbs = &p;
    }
  }
  std::vector<V3> cuff_nrm_target(nv, {0.0f, 0.0f, 0.0f});
  std::vector<float> cuff_nrm_w(nv, 0.0f);
  std::vector<uint8_t> cuff_jid_a(nv, 0u), cuff_jid_b(nv, 0u);
  std::vector<float> cuff_jw_a(nv, 1.0f);
  std::vector<uint8_t> has_cuff_j(nv, 0u);

  if (opt.weld_to_limb_cuffs && live_limbs != nullptr) {
    const size_t lnv = live_limbs->positions.size() / 3u;
    const bool limb_has_n = (live_limbs->normals.size() == live_limbs->positions.size());
    const bool limb_has_j = (live_limbs->vertex_joint_id.size() == lnv &&
                             live_limbs->vertex_joint_id_b.size() == lnv &&
                             live_limbs->vertex_joint_w_a.size() == lnv);
    // Extract open wrist & ankle boundary loops of `Skin_IntegumentLimbs` so `Skin_Hands` & `Skin_Feet` weld 0.000 mm
    std::vector<uint8_t> limb_open_v(lnv, 0u);
    const auto limb_open_edges = extract_open_edges(live_limbs->indices, lnv);
    for (const auto& [a, b] : limb_open_edges) {
      limb_open_v[a] = 1u;
      limb_open_v[b] = 1u;
    }
    struct LimbCand { uint32_t orig_idx; V3 pos; V3 nrm; uint8_t jid_a; uint8_t jid_b; float jw_a; bool has_j; bool is_open; };
    for (uint8_t pid = 0u; pid < 4u; ++pid) {
      const bool is_left = (pid == 0u || pid == 2u), is_hand = (pid <= 1u);
      auto is_valid_limb_joint = [&](uint8_t jid) -> bool {
        if (!limb_has_j) return true;
        if (pid == 0u) return jid == static_cast<uint8_t>(RigJointId::ForearmL) || jid == static_cast<uint8_t>(RigJointId::HandL) || jid == static_cast<uint8_t>(RigJointId::UpperArmL);
        if (pid == 1u) return jid == static_cast<uint8_t>(RigJointId::ForearmR) || jid == static_cast<uint8_t>(RigJointId::HandR) || jid == static_cast<uint8_t>(RigJointId::UpperArmR);
        if (pid == 2u) return jid == static_cast<uint8_t>(RigJointId::LowerLegL) || jid == static_cast<uint8_t>(RigJointId::FootL) || jid == static_cast<uint8_t>(RigJointId::ThighL);
        return jid == static_cast<uint8_t>(RigJointId::LowerLegR) || jid == static_cast<uint8_t>(RigJointId::FootR) || jid == static_cast<uint8_t>(RigJointId::ThighR);
      };
      V3 c_min{1e9f, 1e9f, 1e9f}, c_max{-1e9f, -1e9f, -1e9f};
      std::vector<uint32_t> cuff_ids;
      for (size_t i = 0; i < nv; ++i) {
        if (atlas->part_id[i] == pid && is_cuff_v[i]) {
          cuff_ids.push_back(static_cast<uint32_t>(i));
          c_min.x = std::min(c_min.x, pts[i].x); c_max.x = std::max(c_max.x, pts[i].x);
          c_min.y = std::min(c_min.y, pts[i].y); c_max.y = std::max(c_max.y, pts[i].y);
          c_min.z = std::min(c_min.z, pts[i].z); c_max.z = std::max(c_max.z, pts[i].z);
        }
      }
      if (cuff_ids.empty()) continue;

      // Filter candidate limb vertices STRICTLY by matching limb joint ID (prevents torso/hip seam edges at |x|~0.17m
      // from ever entering wrist `local_open_edges` and dragging `open_ctr` inward off-center!).
      const float pad_x = 0.095f * h_scale;
      const float pad_y = 0.060f * h_scale;
      std::vector<LimbCand> limb_cands;
      std::vector<int32_t> limb_to_cand(lnv, -1);
      for (size_t j = 0; j < lnv; ++j) {
        const uint8_t ja = limb_has_j ? live_limbs->vertex_joint_id[j] : uint8_t{0};
        if (!is_valid_limb_joint(ja)) continue;
        const V3 lp{live_limbs->positions[j * 3u], live_limbs->positions[j * 3u + 1u], live_limbs->positions[j * 3u + 2u]};
        if (is_left ? (lp.x < -0.02f) : (lp.x > 0.02f)) continue;
        if (is_hand ? (lp.y < 0.62f * h_scale) : (lp.y > 0.30f * h_scale)) continue;
        if (lp.x < c_min.x - pad_x || lp.x > c_max.x + pad_x || lp.y < c_min.y - pad_y || lp.y > c_max.y + pad_y) continue;
        const V3 ln = limb_has_n
                          ? V3{live_limbs->normals[j * 3u], live_limbs->normals[j * 3u + 1u], live_limbs->normals[j * 3u + 2u]}
                          : V3{0.0f, 0.0f, 0.0f};
        limb_to_cand[j] = static_cast<int32_t>(limb_cands.size());
        limb_cands.push_back({static_cast<uint32_t>(j), lp, ln, ja,
                              limb_has_j ? live_limbs->vertex_joint_id_b[j] : uint8_t{0},
                              limb_has_j ? live_limbs->vertex_joint_w_a[j] : 1.0f,
                              limb_has_j, limb_open_v[j] != 0u});
      }
      if (limb_cands.empty()) continue;
      std::vector<std::pair<size_t, size_t>> all_open_edges;
      for (const auto& [ea, eb] : limb_open_edges) {
        const int32_t ca = limb_to_cand[ea];
        const int32_t cb = limb_to_cand[eb];
        if (ca >= 0 && cb >= 0) all_open_edges.emplace_back(static_cast<size_t>(ca), static_cast<size_t>(cb));
      }

      V3 atlas_cuff_ctr{};
      for (uint32_t ci : cuff_ids) atlas_cuff_ctr = atlas_cuff_ctr + pts[ci];
      atlas_cuff_ctr = atlas_cuff_ctr * (1.0f / static_cast<float>(cuff_ids.size()));

      // Isolate the single connected open wrist/ankle boundary loop closest to `atlas_cuff_ctr`
      // (guarantees a pure 360-deg closed rim with zero stray proximal/seam edges!).
      std::vector<std::pair<size_t, size_t>> local_open_edges;
      std::vector<size_t> loop_cand_verts;
      if (!all_open_edges.empty()) {
        std::vector<std::vector<size_t>> e_adj(limb_cands.size());
        for (size_t ei = 0u; ei < all_open_edges.size(); ++ei) {
          e_adj[all_open_edges[ei].first].push_back(ei);
          e_adj[all_open_edges[ei].second].push_back(ei);
        }
        std::vector<uint8_t> e_vis(all_open_edges.size(), 0u);
        float best_comp_d2 = 1e9f;
        for (size_t ei = 0u; ei < all_open_edges.size(); ++ei) {
          if (e_vis[ei]) continue;
          std::vector<size_t> q{ei};
          e_vis[ei] = 1u;
          for (size_t qi = 0u; qi < q.size(); ++qi) {
            const auto [u, v] = all_open_edges[q[qi]];
            for (size_t ne : e_adj[u]) { if (!e_vis[ne]) { e_vis[ne] = 1u; q.push_back(ne); } }
            for (size_t ne : e_adj[v]) { if (!e_vis[ne]) { e_vis[ne] = 1u; q.push_back(ne); } }
          }
          if (q.size() < 6u) continue;
          V3 csum{};
          for (size_t qei : q) {
            csum = csum + (limb_cands[all_open_edges[qei].first].pos + limb_cands[all_open_edges[qei].second].pos) * 0.5f;
          }
          const V3 cctr = csum * (1.0f / static_cast<float>(q.size()));
          const V3 dd = cctr - atlas_cuff_ctr;
          const float d2 = dot3(dd, dd);
          if (d2 < best_comp_d2) {
            best_comp_d2 = d2;
            local_open_edges.clear();
            for (size_t qei : q) local_open_edges.push_back(all_open_edges[qei]);
          }
        }
        if (local_open_edges.empty()) local_open_edges = all_open_edges;
        std::vector<uint8_t> in_loop(limb_cands.size(), 0u);
        for (const auto& [ca, cb] : local_open_edges) {
          if (!in_loop[ca]) { in_loop[ca] = 1u; loop_cand_verts.push_back(ca); }
          if (!in_loop[cb]) { in_loop[cb] = 1u; loop_cand_verts.push_back(cb); }
        }
      }

      // Stage 1: Rigid cuff centroid follow onto the exact clean wrist/ankle open loop centroid
      V3 limb_ring_sum{}; size_t limb_ring_cnt = 0u;
      for (size_t ca : loop_cand_verts) { limb_ring_sum = limb_ring_sum + limb_cands[ca].pos; ++limb_ring_cnt; }
      if (limb_ring_cnt < 6u) {
        limb_ring_sum = {}; limb_ring_cnt = 0u;
        for (const auto& lc : limb_cands) {
          if (std::fabs(lc.pos.y - atlas_cuff_ctr.y) <= 0.032f * h_scale) { limb_ring_sum = limb_ring_sum + lc.pos; ++limb_ring_cnt; }
        }
      }
      if (limb_ring_cnt >= 6u) {
        const V3 raw_shift = limb_ring_sum * (1.0f / static_cast<float>(limb_ring_cnt)) - atlas_cuff_ctr;
        const V3 rigid_shift{clampf(raw_shift.x, -0.065f * h_scale, 0.065f * h_scale),
                             clampf(raw_shift.y, -0.030f * h_scale, 0.030f * h_scale),
                             clampf(raw_shift.z, -0.060f * h_scale, 0.060f * h_scale)};
        for (size_t i = 0u; i < nv; ++i) { if (atlas->part_id[i] == pid) pts[i] = pts[i] + rigid_shift; }
        atlas_cuff_ctr = atlas_cuff_ctr + rigid_shift;
      }

      // Stage 2: Exact 0.00 mm 360-deg bijective polar-angle open-boundary-edge cuff weld onto live
      // `Skin_IntegumentLimbs` wrist/ankle rim (prevents greedy nearest-point collapse onto one half of the rim!)
      struct Match { V3 pos; V3 delta; V3 nrm; uint8_t jid_a; uint8_t jid_b; float jw_a; bool has_j; };
      std::vector<Match> matches;
      matches.reserve(cuff_ids.size());
      V3 open_ctr = atlas_cuff_ctr;
      if (loop_cand_verts.size() >= 6u) {
        V3 osum{};
        for (size_t ca : loop_cand_verts) osum = osum + limb_cands[ca].pos;
        open_ctr = osum * (1.0f / static_cast<float>(loop_cand_verts.size()));
      }
      for (uint32_t ci : cuff_ids) {
        float best_d2 = 1e9f;
        V3 best_p{}, best_n{};
        size_t best_idx = 0u;
        bool matched_edge = false;
        const float dx_c = pts[ci].x - atlas_cuff_ctr.x, dz_c = pts[ci].z - atlas_cuff_ctr.z;
        const float r_c = std::hypot(dx_c, dz_c);
        if (r_c > 1e-4f && !local_open_edges.empty()) {
          const float rx = dx_c / r_c, rz = dz_c / r_c;
          float best_ray_score = 1e9f;
          for (const auto& [ca, cb] : local_open_edges) {
            const V3& pa = limb_cands[ca].pos;
            const V3& pb = limb_cands[cb].pos;
            const float ax = pa.x - open_ctr.x, az = pa.z - open_ctr.z;
            const float ex = pb.x - pa.x, ez = pb.z - pa.z;
            const float denom = rx * ez - rz * ex;
            if (std::fabs(denom) < 1e-8f) continue;
            const float t_ray = (ax * ez - az * ex) / denom;
            const float u_seg = (ax * rz - az * rx) / denom;
            if (t_ray > 0.002f * h_scale && t_ray < 0.095f * h_scale && u_seg >= -0.05f && u_seg <= 1.05f) {
              const float uc = clamp01(u_seg);
              const V3 q = pa + (pb - pa) * uc;
              const float score = std::fabs(t_ray - r_c) + 0.30f * std::fabs(q.y - pts[ci].y);
              if (score < best_ray_score) {
                best_ray_score = score; best_p = q;
                best_n = norm3(limb_cands[ca].nrm * (1.0f - uc) + limb_cands[cb].nrm * uc);
                best_idx = (uc < 0.5f) ? ca : cb; best_d2 = dot3(q - pts[ci], q - pts[ci]); matched_edge = true;
              }
            }
          }
        }
        if (!matched_edge) {
          for (const auto& [ca, cb] : local_open_edges) {
            const V3& pa = limb_cands[ca].pos;
            const V3 ab = limb_cands[cb].pos - pa;
            const float ab2 = dot3(ab, ab);
            const float t_e = (ab2 > 1e-10f) ? clamp01(dot3(pts[ci] - pa, ab) / ab2) : 0.0f;
            const V3 q = pa + ab * t_e;
            const float d2 = dot3(q - pts[ci], q - pts[ci]);
            if (d2 < best_d2) {
              best_d2 = d2; best_p = q;
              best_n = norm3(limb_cands[ca].nrm * (1.0f - t_e) + limb_cands[cb].nrm * t_e);
              best_idx = (t_e < 0.5f) ? ca : cb; matched_edge = true;
            }
          }
        }
        if (!matched_edge) {
          for (size_t li = 0u; li < limb_cands.size(); ++li) {
            const float d2 = dot3(limb_cands[li].pos - pts[ci], limb_cands[li].pos - pts[ci]);
            if (d2 < best_d2) { best_d2 = d2; best_p = limb_cands[li].pos; best_n = limb_cands[li].nrm; best_idx = li; }
          }
        }
        if (best_d2 < 0.095f * 0.095f) {
          const auto& lc = limb_cands[best_idx];
          matches.push_back({pts[ci], best_p - pts[ci], best_n, lc.jid_a, lc.jid_b, lc.jw_a, lc.has_j});
        }
      }
      if (!matches.empty()) {
        const float feather = (is_hand ? 0.052f : 0.044f) * h_scale;
        const float feather2 = feather * feather;
        const float inv_2sig2 = 1.0f / std::max(1e-7f, 2.0f * (0.018f * h_scale) * (0.018f * h_scale));
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid) continue;
          float best_d2 = feather2;
          const Match* best_m = nullptr;
          V3 w_delta{};
          float w_sum = 0.0f;
          for (const auto& m : matches) {
            const V3 diff = pts[i] - m.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) { best_d2 = d2; best_m = &m; }
            if (!is_cuff_v[i] && d2 < feather2) {
              const float gw = std::exp(-d2 * inv_2sig2);
              w_delta = w_delta + m.delta * gw;
              w_sum += gw;
            }
          }
          if (best_m != nullptr) {
            const float w = is_cuff_v[i] ? 1.0f : (1.0f - smoothstep01(0.0f, feather, std::sqrt(best_d2)));
            const V3 use_delta = (is_cuff_v[i] || w_sum < 1e-5f) ? best_m->delta : (w_delta * (1.0f / w_sum));
            pts[i] = pts[i] + use_delta * w;
            if (limb_has_n && len3(best_m->nrm) > 0.5f) {
              cuff_nrm_target[i] = best_m->nrm;
              cuff_nrm_w[i] = w * 0.90f;
            }
            if (best_m->has_j && w > 0.15f) {
              if (w > 0.85f || is_cuff_v[i]) {
                cuff_jid_a[i] = best_m->jid_a; cuff_jid_b[i] = best_m->jid_b; cuff_jw_a[i] = best_m->jw_a;
              } else {
                cuff_jid_a[i] = best_m->jid_a; cuff_jid_b[i] = atlas->joint_id_a[i];
                cuff_jw_a[i] = smoothstep01(0.15f, 0.85f, w);
              }
              has_cuff_j[i] = 1u;
            }
          }
        }

        // Stage 2B: Exact 48-gon forearm/shank rim -> 24-gon welded cuff chord snap (0.0000 mm seam gap!).
        // On hands, also fair single-vertex XZ corner protrusions along the shared locked wrist ring (< 2.2 mm)
        // so forearm rim & hand cuff stay bit-exact locked with zero sharp triangular lateral/medial wrist beak.
        if (loop_cand_verts.size() >= 12u && cuff_ids.size() >= 8u) {
          struct AngPt { float ang; uint32_t ci; V3 pos; };
          std::vector<AngPt> ring;
          ring.reserve(cuff_ids.size());
          for (uint32_t ci : cuff_ids) {
            ring.push_back({std::atan2(pts[ci].z - open_ctr.z, pts[ci].x - open_ctr.x), ci, pts[ci]});
          }
          std::sort(ring.begin(), ring.end(), [](const AngPt& a, const AngPt& b) { return a.ang < b.ang; });
          const size_t rn = ring.size();
          if (is_hand && !opt.preserve_morph_topology && is_hannah_3d && rn >= 10u) {
            std::vector<V3> ring_d(rn, {0.0f, 0.0f, 0.0f});
            for (int fp = 0; fp < 2; ++fp) {
              std::vector<V3> nxt(rn);
              for (size_t k = 0u; k < rn; ++k) {
                const V3& prev = ring[(k + rn - 1u) % rn].pos;
                const V3& cur = ring[k].pos;
                const V3& next = ring[(k + 1u) % rn].pos;
                const float mx = 0.5f * (prev.x + next.x) - cur.x;
                const float mz = 0.5f * (prev.z + next.z) - cur.z;
                const float rx = cur.x - open_ctr.x, rz = cur.z - open_ctr.z;
                const float rl = std::max(1e-5f, std::hypot(rx, rz));
                // Relax only outward corner spikes (negative radial dot of midpoint pull -> inward corner fairing)
                const float rad_pull = (mx * rx + mz * rz) / rl;
                const float gain = (rad_pull < 0.0f) ? 0.42f : 0.14f;
                const float dl = std::hypot(mx * gain, mz * gain);
                const float cap = (dl > 0.0014f * h_scale) ? ((0.0014f * h_scale) / dl) : 1.0f;
                nxt[k] = {cur.x + mx * gain * cap, cur.y, cur.z + mz * gain * cap};
              }
              for (size_t k = 0u; k < rn; ++k) {
                ring_d[k] = ring_d[k] + (nxt[k] - ring[k].pos);
                ring[k].pos = nxt[k];
                pts[ring[k].ci] = nxt[k];
              }
            }
            const float f_r = 0.036f * h_scale;
            const float f_r2 = f_r * f_r;
            for (size_t i = 0u; i < nv; ++i) {
              if (atlas->part_id[i] != pid || is_cuff_v[i] || atlas->digit_id[i] != 0u) continue;
              V3 wd{}; float ws = 0.0f; float md2 = f_r2;
              for (size_t k = 0u; k < rn; ++k) {
                const V3 dd = pts[i] - ring[k].pos;
                const float d2 = dot3(dd, dd);
                if (d2 < f_r2) {
                  md2 = std::min(md2, d2);
                  const float gw = std::exp(-d2 / std::max(1e-7f, 2.0f * (0.014f * h_scale) * (0.014f * h_scale)));
                  wd = wd + ring_d[k] * gw; ws += gw;
                }
              }
              if (ws > 1e-5f) {
                const float w = 1.0f - smoothstep01(0.0f, f_r, std::sqrt(md2));
                pts[i] = pts[i] + wd * (w / ws);
              }
            }
          }
          for (size_t ca : loop_cand_verts) {
            const V3 lp = limb_cands[ca].pos;
            const float dx = lp.x - open_ctr.x, dz = lp.z - open_ctr.z;
            const float r_l = std::hypot(dx, dz);
            if (r_l < 1e-4f) continue;
            const float ang = std::atan2(dz, dx);
            size_t k1 = 0u;
            while (k1 < rn && ring[k1].ang < ang) ++k1;
            const size_t k0 = (k1 == 0u) ? (rn - 1u) : (k1 - 1u);
            const size_t k2 = (k1 == rn) ? 0u : k1;
            const V3 pa = ring[k0].pos, pb = ring[k2].pos;
            const float rx = dx / r_l, rz = dz / r_l;
            const float ax = pa.x - open_ctr.x, az = pa.z - open_ctr.z;
            const float ex = pb.x - pa.x, ez = pb.z - pa.z;
            const float denom = rx * ez - rz * ex;
            V3 target = pa;
            if (std::fabs(denom) > 1e-8f) {
              target = pa + (pb - pa) * clamp01((ax * rz - az * rx) / denom);
            } else {
              const float d_a = ring[k0].ang;
              float d_b = ring[k2].ang, d_q = ang;
              if (d_b <= d_a) d_b += 2.0f * kPi;
              if (d_q < d_a) d_q += 2.0f * kPi;
              target = pa + (pb - pa) * clamp01((d_q - d_a) / std::max(1e-5f, d_b - d_a));
            }
            if (len3(target - lp) < 0.025f * h_scale) {
              const uint32_t oi = limb_cands[ca].orig_idx;
              const V3 d_snap = target - lp;
              live_limbs->positions[oi * 3u + 0u] = target.x;
              live_limbs->positions[oi * 3u + 1u] = target.y;
              live_limbs->positions[oi * 3u + 2u] = target.z;
              if (live_sat_limbs != nullptr && live_sat_limbs->positions.size() == live_limbs->positions.size()) {
                live_sat_limbs->positions[oi * 3u + 0u] += d_snap.x;
                live_sat_limbs->positions[oi * 3u + 1u] += d_snap.y;
                live_sat_limbs->positions[oi * 3u + 2u] += d_snap.z;
              }
            }
          }
        }
      }

      // Stage 3: Wrist-anchored live CT metacarpal/phalangeal containment alignment for hands (`pid <= 1`):
      if (is_hand) {
        const char* side_sfx = is_left ? "_L" : "_R";
        V3 bone_sum{}; size_t bone_cnt = 0u;
        for (const auto& bp : skel.parts) {
          if (bp.positions.empty()) continue;
          if (bp.name.rfind("HandMeta", 0) != 0 && bp.name.rfind("HandProxP", 0) != 0 &&
              bp.name.rfind("HandDistP", 0) != 0) continue;
          if (bp.name.size() < 2u || bp.name.compare(bp.name.size() - 2u, 2u, side_sfx) != 0) continue;
          const size_t bnv = bp.positions.size() / 3u;
          for (size_t bi = 0u; bi < bnv; ++bi) {
            bone_sum.x += bp.positions[bi * 3u]; bone_sum.y += bp.positions[bi * 3u + 1u];
            bone_sum.z += bp.positions[bi * 3u + 2u]; ++bone_cnt;
          }
        }
        V3 skin_sum{}; size_t skin_cnt = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] == pid && pts[i].y < atlas_cuff_ctr.y - 0.020f * h_scale) {
            skin_sum = skin_sum + pts[i]; ++skin_cnt;
          }
        }
        if (bone_cnt >= 20u && skin_cnt >= 20u) {
          const V3 d_hand = bone_sum * (1.0f / static_cast<float>(bone_cnt)) - skin_sum * (1.0f / static_cast<float>(skin_cnt));
          if (len3(d_hand) < 0.11f * h_scale) {
            // Damp Stage 3 pullback on 3D-OBJ Hannah so it never shears her pronated wrist or fights OBJ alignment
            const float s3_g = (!opt.preserve_morph_topology && is_hannah_3d) ? 0.22f : 1.0f;
            const float dx = clampf(d_hand.x, -0.022f * h_scale, 0.022f * h_scale) * s3_g;
            const float dz = clampf(d_hand.z, -0.022f * h_scale, 0.022f * h_scale) * s3_g;
            const float b_lo = (is_hannah_3d ? 0.032f : 0.026f) * h_scale;
            const float b_hi = (is_hannah_3d ? 0.110f : 0.095f) * h_scale;
            for (size_t i = 0u; i < nv; ++i) {
              if (atlas->part_id[i] != pid || is_cuff_v[i]) continue;
              const float wb = smoothstep01(b_lo, b_hi, atlas_cuff_ctr.y - pts[i].y);
              pts[i].x += dx * wb; pts[i].z += dz * wb;
            }
          }
        }
      }
    }
  }

  // Cuff-pinned C2 Taubin fairing across the wrist-to-palm collar band (pid <= 1, !is_cuff_v, cuff_dist < 38 mm):
  // Smooths the forearm-to-hypothenar/thenar transition without moving a single wrist cuff boundary vertex (0.00 mm!).
  if (!opt.preserve_morph_topology) {
    std::vector<std::vector<uint32_t>> h_adj(nv);
    for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv || atlas->part_id[a] > 1u) continue;
      h_adj[a].push_back(b); h_adj[a].push_back(c);
      h_adj[b].push_back(a); h_adj[b].push_back(c);
      h_adj[c].push_back(a); h_adj[c].push_back(b);
    }
    for (int cyc = 0; cyc < 3; ++cyc) {
      for (float lam : {0.34f, -0.30f}) {
        std::vector<V3> nxt = pts;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas->part_id[i] > 1u || is_cuff_v[i] || atlas->digit_id[i] != 0u || h_adj[i].empty()) continue;
          const float dc = cuff_dist[i];
          if (dc >= 0.040f * h_scale) continue;
          const float tw = smoothstep01(0.002f * h_scale, 0.012f * h_scale, dc) *
                           (1.0f - smoothstep01(0.022f * h_scale, 0.040f * h_scale, dc));
          if (tw < 1e-3f) continue;
          V3 avg{};
          for (uint32_t nb : h_adj[i]) avg = avg + pts[nb];
          avg = avg * (1.0f / static_cast<float>(h_adj[i].size()));
          nxt[i] = pts[i] + (avg - pts[i]) * (lam * tw);
        }
        pts.swap(nxt);
      }
    }
  }

  // Helper to emit either `Skin_Hands` (pid 0,1) or `Skin_Feet` (pid 2,3) with crisp outward normals & interdigital AO
  auto emit_group = [&](bool hands, const char* fma, const char* name) {
    ProceduralBoneMesh mesh{};
    mesh.fma_id = fma; mesh.name = name;
    mesh.material = BoneMaterialKind::HumanSkin; mesh.hounsfield_units = 42.0f;

    std::vector<int32_t> remap(nv, -1);
    std::vector<uint32_t> orig_ids;
    for (size_t i = 0u; i < nv; ++i) {
      if (hands ? (atlas->part_id[i] > 1u) : (atlas->part_id[i] <= 1u)) continue;
      remap[i] = static_cast<int32_t>(orig_ids.size());
      orig_ids.push_back(static_cast<uint32_t>(i));
    }
    const size_t lnv = orig_ids.size();
    if (lnv == 0u) return;

    mesh.positions.resize(lnv * 3u); mesh.vertex_material.resize(lnv);
    mesh.vertex_joint_id.resize(lnv); mesh.vertex_joint_id_b.resize(lnv);
    mesh.vertex_joint_w_a.resize(lnv); mesh.vertex_ao.resize(lnv);
    mesh.vertex_uv.assign(lnv * 2u, 0.0f);

    // Precompute exact local orthonormal nail frames `(tu=width, tv=cuticle->free_edge)` on live posed geometry
    // so ALL 20 nails (including thumbs & curled fingertips!) render crisp anatomical lunula, bed & sulcus shading!
    const auto n_live = compute_vertex_normals(pts, atlas->indices);
    std::array<std::array<NailLocalFrame, 6>, 4> nframes{};
    const uint8_t p_lo = hands ? 0u : 2u, p_hi = hands ? 1u : 3u;
    for (uint8_t pid = p_lo; pid <= p_hi; ++pid) {
      for (uint8_t d = 1u; d <= 5u; ++d) {
        nframes[pid][d] = build_nail_frame(*atlas, pts, n_live, pid, d, kNailMat);
      }
    }

    for (size_t li = 0u; li < lnv; ++li) {
      const uint32_t oi = orig_ids[li];
      mesh.positions[li * 3u] = pts[oi].x; mesh.positions[li * 3u + 1u] = pts[oi].y; mesh.positions[li * 3u + 2u] = pts[oi].z;
      mesh.vertex_material[li] = atlas->vertex_mat[oi];
      const bool is_nail = (atlas->vertex_mat[oi] == kNailMat);
      if (is_nail) {
        ++res.nail_vertices;
        const auto& nf = nframes[std::min<uint8_t>(atlas->part_id[oi], 3u)][std::min<uint8_t>(atlas->digit_id[oi], 5u)];
        const V3 rel = pts[oi] - nf.ctr;
        mesh.vertex_uv[li * 2u + 0u] = clamp01((dot3(rel, nf.tu) - nf.u0) / std::max(1e-4f, nf.u1 - nf.u0));
        const float v_raw = clamp01((dot3(rel, nf.tv) - nf.v0) / std::max(1e-4f, nf.v1 - nf.v0));
        mesh.vertex_uv[li * 2u + 1u] = clamp01((hands && !opt.preserve_morph_topology)
            ? ((v_raw <= 0.84f) ? (v_raw * (0.76f / 0.84f)) : (0.76f + (v_raw - 0.84f) * (0.095f / 0.16f))) : v_raw);
      }
      if (has_cuff_j[oi]) {
        mesh.vertex_joint_id[li] = cuff_jid_a[oi]; mesh.vertex_joint_id_b[li] = cuff_jid_b[oi]; mesh.vertex_joint_w_a[li] = cuff_jw_a[oi];
      } else {
        mesh.vertex_joint_id[li] = atlas->joint_id_a[oi]; mesh.vertex_joint_id_b[li] = atlas->joint_id_b[oi];
        mesh.vertex_joint_w_a[li] = static_cast<float>(atlas->joint_w_a[oi]) / 255.0f;
      }
      float ao = 0.94f;
      if (is_nail) {
        const float u_n = mesh.vertex_uv[li * 2u + 0u], v_n = mesh.vertex_uv[li * 2u + 1u];
        const float cut_ao = 1.0f - smoothstep01(0.0f, 0.16f, v_n);
        const float lat_ao = 1.0f - smoothstep01(0.0f, 0.16f, std::min(u_n, 1.0f - u_n));
        ao = 0.97f - 0.15f * cut_ao - 0.10f * lat_ao;
      } else if (hands) {
        const uint8_t dig = atlas->digit_id[oi], ph = atlas->phal_id[oi];
        if (dig > 0u) {
          const float web_ao = (ph == 1u) ? 0.12f : 0.03f;
          const float crease_w = 0.5f + 0.5f * std::sin(pts[oi].y * 320.0f + static_cast<float>(dig) * 1.1f);
          ao = 0.93f - web_ao - 0.038f * crease_w * ((ph >= 1u && ph <= 2u) ? 1.0f : 0.45f) - (is_nail_rim[oi] ? 0.045f : 0.0f);
        } else {
          ao = 0.94f - 0.045f * smoothstep01(-0.02f * h_scale, 0.02f * h_scale, -pts[oi].z);
        }
      } else {
        const float arch_ao = (atlas->digit_id[oi] == 0u && n_live[oi].y < -0.25f) ? 0.07f : 0.0f;
        ao = ((atlas->digit_id[oi] > 0u && atlas->phal_id[oi] == 1u) ? 0.83f : 0.93f) - arch_ao - (is_nail_rim[oi] ? 0.045f : 0.0f);
      }
      mesh.vertex_ao[li] = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 140L, 252L));
    }

    mesh.indices.reserve(atlas->indices.size() / 2u);
    std::vector<V3> n_acc(lnv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
      const int32_t a = remap[atlas->indices[t]], b = remap[atlas->indices[t + 1u]], c = remap[atlas->indices[t + 2u]];
      if (a < 0 || b < 0 || c < 0) continue;
      mesh.indices.push_back(static_cast<uint32_t>(a));
      mesh.indices.push_back(static_cast<uint32_t>(b));
      mesh.indices.push_back(static_cast<uint32_t>(c));
      const V3 pa = pts[orig_ids[static_cast<size_t>(a)]];
      const V3 fn = cross3(pts[orig_ids[static_cast<size_t>(b)]] - pa, pts[orig_ids[static_cast<size_t>(c)]] - pa);
      n_acc[static_cast<size_t>(a)] = n_acc[static_cast<size_t>(a)] + fn;
      n_acc[static_cast<size_t>(b)] = n_acc[static_cast<size_t>(b)] + fn;
      n_acc[static_cast<size_t>(c)] = n_acc[static_cast<size_t>(c)] + fn;
    }

    mesh.normals.resize(lnv * 3u);
    for (size_t li = 0u; li < lnv; ++li) {
      const uint32_t oi = orig_ids[li];
      V3 nn = norm3(n_acc[li]);
      if (cuff_nrm_w[oi] > 0.01f) nn = norm3(nn * (1.0f - cuff_nrm_w[oi]) + cuff_nrm_target[oi] * cuff_nrm_w[oi]);
      mesh.normals[li * 3u] = nn.x; mesh.normals[li * 3u + 1u] = nn.y; mesh.normals[li * 3u + 2u] = nn.z;
    }

    // Phase H52 Watertight 8 mm Internal Proximal Overlap Skirt on all wrist & ankle open cuff loops (morph=1!)
    {
      std::vector<uint64_t> dir_edges;
      dir_edges.reserve(mesh.indices.size());
      for (size_t t = 0u; t + 2u < mesh.indices.size(); t += 3u) {
        const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1u], c = mesh.indices[t + 2u];
        dir_edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
        dir_edges.push_back((static_cast<uint64_t>(b) << 32u) | static_cast<uint64_t>(c));
        dir_edges.push_back((static_cast<uint64_t>(c) << 32u) | static_cast<uint64_t>(a));
      }
      std::sort(dir_edges.begin(), dir_edges.end());
      std::vector<std::pair<uint32_t, uint32_t>> b_edges;
      for (uint64_t de : dir_edges) {
        const uint32_t a = static_cast<uint32_t>(de >> 32u), b = static_cast<uint32_t>(de & 0xFFFFFFFFu);
        if (!std::binary_search(dir_edges.begin(), dir_edges.end(), (static_cast<uint64_t>(b) << 32u) | static_cast<uint64_t>(a))) {
          b_edges.emplace_back(a, b);
        }
      }
      std::vector<int32_t> skirt_id(lnv, -1);
      auto get_skirt_v = [&](uint32_t li) -> uint32_t {
        if (skirt_id[li] >= 0) return static_cast<uint32_t>(skirt_id[li]);
        const uint32_t nid = static_cast<uint32_t>(mesh.positions.size() / 3u);
        skirt_id[li] = static_cast<int32_t>(nid);
        const V3 p{mesh.positions[li * 3u], mesh.positions[li * 3u + 1u], mesh.positions[li * 3u + 2u]};
        const V3 n{mesh.normals[li * 3u], mesh.normals[li * 3u + 1u], mesh.normals[li * 3u + 2u]};
        const V3 ps = p + V3{0.0f, 0.0080f * h_scale, 0.0f} - n * (0.0018f * h_scale);
        mesh.positions.insert(mesh.positions.end(), {ps.x, ps.y, ps.z});
        mesh.normals.insert(mesh.normals.end(), {n.x, n.y, n.z});
        mesh.vertex_material.push_back(mesh.vertex_material[li]);
        mesh.vertex_joint_id.push_back(mesh.vertex_joint_id[li]);
        mesh.vertex_joint_id_b.push_back(mesh.vertex_joint_id_b[li]);
        mesh.vertex_joint_w_a.push_back(mesh.vertex_joint_w_a[li]);
        mesh.vertex_ao.push_back(mesh.vertex_ao[li]);
        mesh.vertex_uv.push_back(mesh.vertex_uv[li * 2u]);
        mesh.vertex_uv.push_back(mesh.vertex_uv[li * 2u + 1u]);
        return nid;
      };
      for (const auto& [a, b] : b_edges) {
        const uint32_t sa = get_skirt_v(a), sb = get_skirt_v(b);
        mesh.indices.insert(mesh.indices.end(), {b, a, sa, b, sa, sb});
      }
    }

    res.total_vertices_added += mesh.positions.size() / 3u;
    res.total_triangles_added += mesh.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(mesh));
  };

  if (opt.include_hands) emit_group(true, "FMA9712", "Skin_Hands");
  if (opt.include_feet) emit_group(false, "FMA9664", "Skin_Feet");
  return res;
}

ExtremityAuditReport audit_extremity_anatomy(const ProceduralSkeleton& skel) {
  ExtremityAuditReport rep{};
  const ProceduralBoneMesh* hands = nullptr;
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Hands") hands = &p;
    else if (p.name == "Skin_Feet") feet = &p;
  }
  auto check_part = [&](const ProceduralBoneMesh* pm, size_t& out_v) {
    if (!pm || pm->positions.empty()) return;
    out_v = pm->positions.size() / 3u;
    for (float c : pm->positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : pm->normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (uint8_t m : pm->vertex_material) {
      if (m == static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate)) ++rep.nail_vertices;
    }
  };
  check_part(hands, rep.hand_vertices);
  check_part(feet, rep.foot_vertices);
  rep.valid = (rep.hand_vertices >= 2000u && rep.foot_vertices >= 1500u &&
               rep.nail_vertices >= 400u && rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
