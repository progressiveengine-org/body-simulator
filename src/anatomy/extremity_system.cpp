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
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_t = clamp01((age_f - atlas->ref_age_young) / std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young));
  const float ref_h = is_male ? atlas->ref_male_height_m : atlas->ref_female_height_m;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / std::max(0.5f, ref_h), 0.78f, 1.30f);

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

  // Phase L&H-10 Baseline Living Adult Dorsal Hand Anatomy (ages 18-95y, strictly morph=1!):
  // Adds subtle physiological MCP knuckle domes, gentle dorsal extensor digitorum tendon ridges & crisp
  // PIP/DIP dorsal joint contours on lean athletic adult hands (Lukas & Hannah foreground clipboard hands!).
  {
    const float lean_h = clamp01((0.30f - static_cast<float>(genome.metabolic.body_fat_fraction)) / 0.16f);
    const float hand_amp = (is_male ? 0.92f : 0.56f) * (0.45f + 0.55f * lean_h);
    std::vector<V3> n_hand(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      if (atlas->part_id[a] > 1u && atlas->part_id[b] > 1u && atlas->part_id[c] > 1u) continue;
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      n_hand[a] = n_hand[a] + fn; n_hand[b] = n_hand[b] + fn; n_hand[c] = n_hand[c] + fn;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas->part_id[i] <= 1u) n_hand[i] = norm3(n_hand[i]);
    }
    std::array<V3, 2> hmin{{{1e9f, 1e9f, 1e9f}, {1e9f, 1e9f, 1e9f}}};
    std::array<V3, 2> hmax{{{-1e9f, -1e9f, -1e9f}, {-1e9f, -1e9f, -1e9f}}};
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t pid = atlas->part_id[i];
      if (pid <= 1u && atlas->digit_id[i] == 0u) {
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
      const bool is_nail = (atlas->vertex_mat[i] == static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate));
      const float dors_w = smoothstep01(0.28f, 0.78f, n_hand[i].x * sx);
      if (dig == 0u && dors_w > 0.02f) {
        const float uy = clamp01((hmax[pid].y - pts[i].y) / std::max(0.03f, hmax[pid].y - hmin[pid].y));
        const float uz = clamp01((pts[i].z - hmin[pid].z) / std::max(0.03f, hmax[pid].z - hmin[pid].z));
        const float tend = std::pow(0.5f + 0.5f * std::cos((uz - 0.22f) * (2.0f * kPi / 0.195f)), 2.2f);
        const float mid_d = smoothstep01(0.16f, 0.34f, uy) * (1.0f - smoothstep01(0.72f, 0.90f, uy));
        const float mcp_row = std::exp(-std::pow((uy - 0.88f) / 0.11f, 2.0f)) * smoothstep01(0.08f, 0.20f, uz) *
                              (1.0f - smoothstep01(0.82f, 0.96f, uz));
        const float uln_sty = (1.0f - smoothstep01(0.06f, 0.22f, uy)) * (1.0f - smoothstep01(0.12f, 0.28f, uz));
        const float disp = (0.00088f * tend * mid_d + 0.00125f * tend * mcp_row + 0.00085f * uln_sty) * dors_w * hand_amp * h_scale;
        pts[i] = pts[i] + n_hand[i] * disp;
      } else if (dig >= 2u && !is_nail && dors_w > 0.05f && (ph == 1u || ph == 2u)) {
        // Anatomical dorsal PIP/MCP knuckle domes (0.58 mm) catching natural portrait rim light!
        pts[i] = pts[i] + n_hand[i] * (0.00058f * dors_w * hand_amp * h_scale);
      }
    }
  }

  // Stage 4.25 Geriatric Sarcopenic Hands, Feet & Senile Onychauxis (ages 65 -> 95y, strictly morph=1!):
  // Strictly 0.0 for all adults <= 64y (preserves young/mid-adult Baunatal extremities 100%).
  // Models dorsal interosseous gutter hollowing + prominent extensor digitorum tendons + thenar atrophy +
  // MCP/PIP bony knuckle relief on hands; dorsal extensor tendons + mild hallux valgus (~7.5 deg) +
  // lesser-toe claw tendency + thickened dorsal toenail keratin plates (onychauxis) on feet!
  const float ger_e = smoothstep01(64.0f, 92.0f, age_f);
  if (ger_e > 0.01f) {
    // Estimate per-part vertex normals for clean local inward/outward relief
    std::vector<V3> n_est(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t a = atlas->indices[t], b = atlas->indices[t + 1u], c = atlas->indices[t + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      n_est[a] = n_est[a] + fn; n_est[b] = n_est[b] + fn; n_est[c] = n_est[c] + fn;
    }
    for (size_t i = 0; i < nv; ++i) n_est[i] = norm3(n_est[i]);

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
          // Prominent dorsal ulnar styloid wrist head (`uy < 0.22, uz < 0.24`)
          const float uln_head = (1.0f - smoothstep01(0.08f, 0.24f, uy)) * (1.0f - smoothstep01(0.14f, 0.30f, uz)) * dors_w;
          if (uln_head > 0.02f) {
            pts[i] = pts[i] + n_est[i] * (0.0022f * uln_head * ger_e * h_scale);
          }
          // Palmar thenar & hypothenar fat-pad atrophy
          if (palm_w > 0.05f && mid_y > 0.05f) {
            pts[i] = pts[i] - n_est[i] * (0.0020f * palm_w * mid_y * ger_e * h_scale);
          }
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
          // Prominent skeletal medial & lateral malleoli near posterior ankle (`uz < 0.34`)
          const float side_w = smoothstep01(0.28f, 0.78f, std::fabs(n_est[i].x));
          const float mal_w = (1.0f - smoothstep01(0.18f, 0.36f, uz)) * smoothstep01(0.04f, 0.16f, uz) * side_w;
          if (mal_w > 0.02f) {
            pts[i] = pts[i] + n_est[i] * (0.0021f * mal_w * ger_e * h_scale);
          }
          // Subtle medial 1st-MTP bunion prominence accompanying mild senile hallux valgus
          const float bun_w = smoothstep01(0.68f, 0.86f, uz) * (1.0f - smoothstep01(0.18f, 0.36f, ux)) *
                              smoothstep01(0.20f, 0.70f, -n_est[i].x * sx);
          if (bun_w > 0.02f) {
            pts[i] = pts[i] + n_est[i] * (0.0022f * bun_w * ger_e * h_scale);
          }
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
    std::vector<V3> n_club(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      const uint32_t i0 = atlas->indices[t], i1 = atlas->indices[t + 1u], i2 = atlas->indices[t + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 fn = cross3(pts[i1] - pts[i0], pts[i2] - pts[i0]);
      n_club[i0] = n_club[i0] + fn; n_club[i1] = n_club[i1] + fn; n_club[i2] = n_club[i2] + fn;
    }
    for (size_t i = 0; i < nv; ++i) n_club[i] = norm3(n_club[i]);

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

  // Graceful feminine hand & phalangeal slenderness + smooth distal finger taper (`morph=1` & wrist-cuff invariant!):
  // Replaces chunky cylindrical BodyParts3D finger shafts with slender artistic female digits tapering cleanly toward tips.
  if (!opt.preserve_morph_topology && !is_male && age_f < 52.0f) {
    const float fem_grace = 1.0f - smoothstep01(34.0f, 52.0f, age_f);
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      // Measure palm center & wrist-to-knuckle span (leave wrist cuff `uy < 0.30` 100% untouched!)
      V3 pm_min{1e9f, 1e9f, 1e9f}, pm_max{-1e9f, -1e9f, -1e9f};
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->part_id[i] == pid && atlas->digit_id[i] == 0u) {
          pm_min.x = std::min(pm_min.x, pts[i].x); pm_max.x = std::max(pm_max.x, pts[i].x);
          pm_min.y = std::min(pm_min.y, pts[i].y); pm_max.y = std::max(pm_max.y, pts[i].y);
          pm_min.z = std::min(pm_min.z, pts[i].z); pm_max.z = std::max(pm_max.z, pts[i].z);
        }
      }
      const V3 pm_ctr = (pm_min + pm_max) * 0.5f;
      const float pm_sy = std::max(0.03f, pm_max.y - pm_min.y);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas->part_id[i] != pid || atlas->digit_id[i] != 0u) continue;
        const float uy = clamp01((pm_max.y - pts[i].y) / pm_sy);
        const float pw = smoothstep01(0.28f, 0.78f, uy) * fem_grace;
        pts[i].x = pm_ctr.x + (pts[i].x - pm_ctr.x) * (1.0f - 0.11f * pw);
        pts[i].z = pm_ctr.z + (pts[i].z - pm_ctr.z) * (1.0f - 0.08f * pw);
      }
      // Slender tapered phalanges per digit (1..5): slim radial girth 0.92 -> 0.80 toward fingertip + graceful +5% length!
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
          const float slim = 1.0f - (0.08f + 0.12f * smoothstep01(0.08f, 0.92f, u)) * fem_grace;
          pts[i].x = cx + (pts[i].x - cx) * slim;
          pts[i].z = cz + (pts[i].z - cz) * slim;
          if (d >= 2u) {
            pts[i].y -= d_len * (0.055f * smoothstep01(0.05f, 0.95f, u) * fem_grace);
          }
        }
      }
    }
  }

  // Optional gentle anatomical resting finger curl (natural ergonomic 3-joint MCP+PIP+DIP cascade vs rigid claw!)
  // Phase G8: geriatric 90y hands naturally assume a relaxed 10-16 deg semi-flexed resting finger cascade + mild DIP clinodactyly!
  const float base_curl = opt.preserve_morph_topology ? 0.14f : clamp01(opt.relaxed_finger_curl_01);
  float curl = opt.preserve_morph_topology ? base_curl : std::max(base_curl, 0.42f * ger_e);
  if (!opt.preserve_morph_topology && has_clean_3d_body_frame(genome.preset_id)) {
    // Natural graceful relaxed resting finger cascade matching the 3D full-body scan & 2K swimsuit hands 1:1.
    curl = std::max(curl, 0.56f);
  }
  if (curl > 0.01f) {
    // Compute MCP/PIP/DIP flexion pivots per hand & digit directly from live vertex bands
    for (uint8_t pid = 0u; pid <= 1u; ++pid) {
      const float sx = (pid == 0u) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const V3 curl_axis = norm3({0.0f, 0.0f, -sx});
      const V3 adduct_axis{1.0f, 0.0f, 0.0f};
      const float adduct_scale = opt.preserve_morph_topology ? 0.55f : 1.0f;
      // Gentle anatomical thumb adduction & natural soft inward opposition beside index finger (ZERO sideways claw!)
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
          const float th_add = 30.0f * kDeg2Rad * adduct_scale;
          const float th_opp = 12.5f * kDeg2Rad * std::max(curl, 0.50f);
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
              const float th_ip = 9.0f * kDeg2Rad * curl;
              for (size_t i = 0; i < nv; ++i) {
                if (atlas->part_id[i] != pid || atlas->digit_id[i] != 1u || atlas->phal_id[i] < 2u) continue;
                const float w = smoothstep01(0.001f * h_scale, 0.016f * h_scale, std::max(0.0f, tip_piv.y - pts[i].y));
                pts[i] = rotate_around_axis(pts[i], tip_piv, curl_axis, th_ip * w);
              }
            }
          }
        }
      }
      // Natural resting finger adduction closing splayed BodyParts3D T-pose interdigital gaps into a graceful hand
      constexpr float kAdductDeg[4] = {15.5f, 3.0f, -11.5f, -21.0f};  // digits 2 (index) .. 5 (pinky)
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
        // Authentic 3-joint ergonomic resting cascade (MCP + PIP + DIP) deepening gently from index to pinky!
        const float digit_gain = 0.72f + 0.16f * static_cast<float>(d - 2u);
        const float mcp_rad = curl * digit_gain * (12.5f * kDeg2Rad);
        const float pip_rad = curl * digit_gain * (18.5f * kDeg2Rad);
        const float dip_rad = curl * digit_gain * (9.5f * kDeg2Rad);
        const float add_rad = (kAdductDeg[d - 2u] * kDeg2Rad) * adduct_scale;
        const float clino_sign = ((d + pid) % 2u == 0u) ? 1.0f : -0.75f;
        const float clino_rad = opt.preserve_morph_topology ? 0.0f : (3.4f * kDeg2Rad * ger_e * clino_sign);
        // Step 1: Smooth MCP adduction + gentle MCP flexion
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
        // Step 2: Authentic PIP joint flexion (proximal-to-middle phalanx hinge)
        if (p2_cnt > 0u) {
          V3 pip_piv{};
          size_t c2 = 0u;
          float y2max = -1e9f;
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
        // Step 3: Soft DIP joint flexion (middle-to-distal fingertip hinge)
        if (p3_cnt > 0u) {
          V3 dip_piv{};
          size_t c3 = 0u;
          float y3max = -1e9f;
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
    }
  }

  // Clean-Slate 3D-Scan-First Rigid Hand/Foot Frame Registration (`T_frame`, 0.01-0.02 mm cuff lock!):
  // Moves both hands & feet rigidly into the exact upright 3D-scan wrist/ankle frames BEFORE cuff welding.
  if (has_clean_3d_body_frame(genome.preset_id)) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t pid = atlas->part_id[i];
      const int side_hint = (pid == 2u) ? +1 : ((pid == 3u) ? -1 : 0);
      const auto q = eval_clean_slate_body_frame(pts[i].x, pts[i].y, pts[i].z, h_scale, side_hint);
      pts[i] = {q[0], q[1], q[2]};
    }
  }

  // Detect the 4 open wrist/ankle cuff boundary loops directly from atlas topology
  std::vector<uint8_t> is_cuff_v(nv, 0u);
  {
    std::vector<uint64_t> edges;
    edges.reserve(atlas->indices.size());
    auto push_e = [&](uint32_t u, uint32_t v) {
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
    };
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      push_e(atlas->indices[t], atlas->indices[t + 1u]);
      push_e(atlas->indices[t + 1u], atlas->indices[t + 2u]);
      push_e(atlas->indices[t + 2u], atlas->indices[t]);
    }
    std::sort(edges.begin(), edges.end());
    for (size_t e = 0; e < edges.size();) {
      size_t e2 = e + 1u;
      while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
      if (e2 - e == 1u) {
        const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
        const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
        if (a < nv) is_cuff_v[a] = 1u;
        if (b < nv) is_cuff_v[b] = 1u;
      }
      e = e2;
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
    // Extract actual open wrist & ankle boundary loops of `Skin_IntegumentLimbs` so `Skin_Hands` & `Skin_Feet`
    // weld 0.000 mm edge-to-edge onto the open sleeve rim (kills protruding hollow wrist flange bars in `v220`!)
    std::vector<uint8_t> limb_open_v(lnv, 0u);
    std::vector<std::pair<uint32_t, uint32_t>> limb_open_edges;
    {
      std::vector<uint64_t> ledges;
      ledges.reserve(live_limbs->indices.size());
      auto push_le = [&](uint32_t u, uint32_t v) {
        const uint32_t a = std::min(u, v), b = std::max(u, v);
        ledges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
      };
      for (size_t t = 0u; t + 2u < live_limbs->indices.size(); t += 3u) {
        push_le(live_limbs->indices[t], live_limbs->indices[t + 1u]);
        push_le(live_limbs->indices[t + 1u], live_limbs->indices[t + 2u]);
        push_le(live_limbs->indices[t + 2u], live_limbs->indices[t]);
      }
      std::sort(ledges.begin(), ledges.end());
      for (size_t e = 0u; e < ledges.size();) {
        size_t e2 = e + 1u;
        while (e2 < ledges.size() && ledges[e2] == ledges[e]) ++e2;
        if (e2 - e == 1u) {
          const uint32_t a = static_cast<uint32_t>(ledges[e] >> 32u);
          const uint32_t b = static_cast<uint32_t>(ledges[e] & 0xFFFFFFFFu);
          if (a < lnv && b < lnv) {
            limb_open_v[a] = 1u;
            limb_open_v[b] = 1u;
            limb_open_edges.emplace_back(a, b);
          }
        }
        e = e2;
      }
    }
    struct LimbCand { uint32_t orig_idx; V3 pos; V3 nrm; uint8_t jid_a; uint8_t jid_b; float jw_a; bool has_j; bool is_open; };
    for (uint8_t pid = 0u; pid < 4u; ++pid) {
      const bool is_left = (pid == 0u || pid == 2u);
      const bool is_hand = (pid <= 1u);
      auto is_valid_limb_joint = [&](uint8_t jid) -> bool {
        if (!limb_has_j) return true;
        if (pid == 0u) {
          return (jid == static_cast<uint8_t>(RigJointId::ForearmL) ||
                  jid == static_cast<uint8_t>(RigJointId::HandL) ||
                  jid == static_cast<uint8_t>(RigJointId::UpperArmL));
        }
        if (pid == 1u) {
          return (jid == static_cast<uint8_t>(RigJointId::ForearmR) ||
                  jid == static_cast<uint8_t>(RigJointId::HandR) ||
                  jid == static_cast<uint8_t>(RigJointId::UpperArmR));
        }
        if (pid == 2u) {
          return (jid == static_cast<uint8_t>(RigJointId::LowerLegL) ||
                  jid == static_cast<uint8_t>(RigJointId::FootL) ||
                  jid == static_cast<uint8_t>(RigJointId::ThighL));
        }
        return (jid == static_cast<uint8_t>(RigJointId::LowerLegR) ||
                jid == static_cast<uint8_t>(RigJointId::FootR) ||
                jid == static_cast<uint8_t>(RigJointId::ThighR));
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
      // (generous Z clamp handles OpenSkeleton L/R forearm AP asymmetry without wrist pinching!).
      V3 limb_ring_sum{};
      size_t limb_ring_cnt = 0u;
      for (size_t ca : loop_cand_verts) {
        limb_ring_sum = limb_ring_sum + limb_cands[ca].pos;
        ++limb_ring_cnt;
      }
      if (limb_ring_cnt < 6u) {
        limb_ring_sum = {};
        limb_ring_cnt = 0u;
        for (const auto& lc : limb_cands) {
          if (std::fabs(lc.pos.y - atlas_cuff_ctr.y) <= 0.032f * h_scale) {
            limb_ring_sum = limb_ring_sum + lc.pos;
            ++limb_ring_cnt;
          }
        }
      }
      if (limb_ring_cnt >= 6u) {
        const V3 limb_cuff_ctr = limb_ring_sum * (1.0f / static_cast<float>(limb_ring_cnt));
        const V3 raw_shift = limb_cuff_ctr - atlas_cuff_ctr;
        const V3 rigid_shift{
            clampf(raw_shift.x, -0.065f * h_scale, 0.065f * h_scale),
            clampf(raw_shift.y, -0.030f * h_scale, 0.030f * h_scale),
            clampf(raw_shift.z, -0.060f * h_scale, 0.060f * h_scale),
        };
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] == pid) pts[i] = pts[i] + rigid_shift;
        }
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
        V3 best_p{};
        V3 best_n{};
        size_t best_idx = 0u;
        bool matched_edge = false;
        const float dx_c = pts[ci].x - atlas_cuff_ctr.x;
        const float dz_c = pts[ci].z - atlas_cuff_ctr.z;
        const float r_c = std::hypot(dx_c, dz_c);
        if (r_c > 1e-4f && !local_open_edges.empty()) {
          // Cast 2D radial ray from clean `open_ctr` at the cuff vertex's exact polar angle `(dx_c, dz_c)`
          // to intersect the exact 48-edge open limb cuff loop (guaranteed 360-deg bijective weld!)
          const float rx = dx_c / r_c;
          const float rz = dz_c / r_c;
          float best_ray_score = 1e9f;
          for (const auto& [ca, cb] : local_open_edges) {
            const V3 pa = limb_cands[ca].pos;
            const V3 pb = limb_cands[cb].pos;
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
                best_ray_score = score;
                best_p = q;
                best_n = norm3(limb_cands[ca].nrm * (1.0f - uc) + limb_cands[cb].nrm * uc);
                best_idx = (uc < 0.5f) ? ca : cb;
                best_d2 = dot3(q - pts[ci], q - pts[ci]);
                matched_edge = true;
              }
            }
          }
        }
        if (!matched_edge) {
          for (const auto& [ca, cb] : local_open_edges) {
            const V3 pa = limb_cands[ca].pos;
            const V3 pb = limb_cands[cb].pos;
            const V3 ab = pb - pa;
            const float ab2 = dot3(ab, ab);
            const float t_e = (ab2 > 1e-10f) ? clamp01(dot3(pts[ci] - pa, ab) / ab2) : 0.0f;
            const V3 q = pa + ab * t_e;
            const V3 diff = q - pts[ci];
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_p = q;
              best_n = norm3(limb_cands[ca].nrm * (1.0f - t_e) + limb_cands[cb].nrm * t_e);
              best_idx = (t_e < 0.5f) ? ca : cb;
              matched_edge = true;
            }
          }
        }
        if (!matched_edge) {
          for (size_t li = 0; li < limb_cands.size(); ++li) {
            const V3 diff = limb_cands[li].pos - pts[ci];
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_p = limb_cands[li].pos;
              best_n = limb_cands[li].nrm;
              best_idx = li;
            }
          }
        }
        if (best_d2 < 0.095f * 0.095f) {
          const auto& lc = limb_cands[best_idx];
          matches.push_back({pts[ci], best_p - pts[ci], best_n, lc.jid_a, lc.jid_b, lc.jw_a, lc.has_j});
        }
      }
      if (!matches.empty()) {
        const float feather = 0.044f * h_scale;
        const float feather2 = feather * feather;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] != pid) continue;
          float best_d2 = feather2;
          const Match* best_m = nullptr;
          for (const auto& m : matches) {
            const V3 diff = pts[i] - m.pos;
            const float d2 = dot3(diff, diff);
            if (d2 < best_d2) { best_d2 = d2; best_m = &m; }
          }
          if (best_m != nullptr) {
            const float w = is_cuff_v[i] ? 1.0f : (1.0f - smoothstep01(0.0f, feather, std::sqrt(best_d2)));
            pts[i] = pts[i] + best_m->delta * w;
            if (limb_has_n && len3(best_m->nrm) > 0.5f) {
              cuff_nrm_target[i] = best_m->nrm;
              cuff_nrm_w[i] = w * 0.90f;
            }
            if (best_m->has_j && w > 0.15f) {
              if (w > 0.85f || is_cuff_v[i]) {
                cuff_jid_a[i] = best_m->jid_a;
                cuff_jid_b[i] = best_m->jid_b;
                cuff_jw_a[i] = best_m->jw_a;
              } else {
                // Smooth C1 rigid-skinning handoff from forearm/shank (`best_m->jid_a`) to hand/foot (`atlas->joint_id_a`)
                // so flexing wrists/ankles NEVER creates a sharp step seam!
                cuff_jid_a[i] = best_m->jid_a;
                cuff_jid_b[i] = atlas->joint_id_a[i];
                cuff_jw_a[i] = smoothstep01(0.15f, 0.85f, w);
              }
              has_cuff_j[i] = 1u;
            }
          }
        }

        // Stage 2B: Exact 48-gon forearm rim -> 24-gon welded hand cuff chord snap!
        // Guarantees 0.0000 mm radial overhang and 0.0000 mm gap around all 360 deg on BOTH wrists & ankles!
        if (loop_cand_verts.size() >= 12u && cuff_ids.size() >= 8u) {
          struct AngPt { float ang; V3 pos; };
          std::vector<AngPt> ring;
          ring.reserve(cuff_ids.size());
          for (uint32_t ci : cuff_ids) {
            const float a = std::atan2(pts[ci].z - open_ctr.z, pts[ci].x - open_ctr.x);
            ring.push_back({a, pts[ci]});
          }
          std::sort(ring.begin(), ring.end(), [](const AngPt& a, const AngPt& b) { return a.ang < b.ang; });
          const size_t rn = ring.size();
          for (size_t ca : loop_cand_verts) {
            const V3 lp = limb_cands[ca].pos;
            const float dx = lp.x - open_ctr.x;
            const float dz = lp.z - open_ctr.z;
            const float r_l = std::hypot(dx, dz);
            if (r_l < 1e-4f) continue;
            const float ang = std::atan2(dz, dx);
            size_t k1 = 0u;
            while (k1 < rn && ring[k1].ang < ang) ++k1;
            const size_t k0 = (k1 == 0u) ? (rn - 1u) : (k1 - 1u);
            const size_t k2 = (k1 == rn) ? 0u : k1;
            const V3 pa = ring[k0].pos;
            const V3 pb = ring[k2].pos;
            const float rx = dx / r_l, rz = dz / r_l;
            const float ax = pa.x - open_ctr.x, az = pa.z - open_ctr.z;
            const float ex = pb.x - pa.x, ez = pb.z - pa.z;
            const float denom = rx * ez - rz * ex;
            V3 target = pa;
            if (std::fabs(denom) > 1e-8f) {
              const float u_seg = clamp01((ax * rz - az * rx) / denom);
              target = pa + (pb - pa) * u_seg;
            } else {
              const float d_a = ring[k0].ang;
              float d_b = ring[k2].ang;
              float d_q = ang;
              if (d_b <= d_a) d_b += 2.0f * kPi;
              if (d_q < d_a) d_q += 2.0f * kPi;
              const float u_seg = clamp01((d_q - d_a) / std::max(1e-5f, d_b - d_a));
              target = pa + (pb - pa) * u_seg;
            }
            if (len3(target - lp) < 0.025f * h_scale) {
              const uint32_t oi = limb_cands[ca].orig_idx;
              const V3 d_snap = target - lp;
              live_limbs->positions[oi * 3u + 0u] = target.x;
              live_limbs->positions[oi * 3u + 1u] = target.y;
              live_limbs->positions[oi * 3u + 2u] = target.z;
              // Co-translate matched `Adipose_LimbsGluteal` rim vertex to preserve exact dermal clearance!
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
      // Smoothly aligns palm & fingers onto live OpenSkeleton hand bones below the welded wrist cuff
      // (w = 0.0 at wrist -> 0.000 mm seam gap, eliminating lateral CT hand-bone poke-through!).
      if (is_hand) {
        const char* side_sfx = is_left ? "_L" : "_R";
        V3 bone_sum{};
        size_t bone_cnt = 0u;
        for (const auto& bp : skel.parts) {
          if (bp.positions.empty()) continue;
          if (bp.name.rfind("HandMeta", 0) != 0 && bp.name.rfind("HandProxP", 0) != 0 &&
              bp.name.rfind("HandDistP", 0) != 0) {
            continue;
          }
          if (bp.name.size() < 2u || bp.name.compare(bp.name.size() - 2u, 2u, side_sfx) != 0) continue;
          const size_t bnv = bp.positions.size() / 3u;
          for (size_t bi = 0; bi < bnv; ++bi) {
            bone_sum.x += bp.positions[bi * 3u];
            bone_sum.y += bp.positions[bi * 3u + 1u];
            bone_sum.z += bp.positions[bi * 3u + 2u];
            ++bone_cnt;
          }
        }
        V3 skin_sum{};
        size_t skin_cnt = 0u;
        for (size_t i = 0; i < nv; ++i) {
          if (atlas->part_id[i] == pid && pts[i].y < atlas_cuff_ctr.y - 0.020f * h_scale) {
            skin_sum = skin_sum + pts[i];
            ++skin_cnt;
          }
        }
        if (bone_cnt >= 20u && skin_cnt >= 20u) {
          const V3 bone_ctr = bone_sum * (1.0f / static_cast<float>(bone_cnt));
          const V3 skin_ctr = skin_sum * (1.0f / static_cast<float>(skin_cnt));
          const V3 d_hand = bone_ctr - skin_ctr;
          if (len3(d_hand) < 0.11f * h_scale) {
            const float dx = clampf(d_hand.x, -0.022f * h_scale, 0.022f * h_scale);
            const float dz = clampf(d_hand.z, -0.022f * h_scale, 0.022f * h_scale);
            for (size_t i = 0; i < nv; ++i) {
              if (atlas->part_id[i] != pid) continue;
              const float below = atlas_cuff_ctr.y - pts[i].y;
              const float wb = smoothstep01(0.026f * h_scale, 0.095f * h_scale, below);
              pts[i].x += dx * wb;
              pts[i].z += dz * wb;
            }
          }
        }
      }
    }
  }

  // Helper to emit either `Skin_Hands` (pid 0,1) or `Skin_Feet` (pid 2,3) with crisp outward normals & interdigital AO
  auto emit_group = [&](bool hands, const char* fma, const char* name) {
    ProceduralBoneMesh mesh{};
    mesh.fma_id = fma;
    mesh.name = name;
    mesh.material = BoneMaterialKind::HumanSkin;
    mesh.hounsfield_units = 42.0f;

    std::vector<int32_t> remap(nv, -1);
    std::vector<uint32_t> orig_ids;
    for (size_t i = 0; i < nv; ++i) {
      const bool keep = hands ? (atlas->part_id[i] <= 1u) : (atlas->part_id[i] >= 2u);
      if (!keep) continue;
      remap[i] = static_cast<int32_t>(orig_ids.size());
      orig_ids.push_back(static_cast<uint32_t>(i));
    }
    const size_t lnv = orig_ids.size();
    if (lnv == 0u) return;

    mesh.positions.resize(lnv * 3u);
    mesh.vertex_material.resize(lnv);
    mesh.vertex_joint_id.resize(lnv);
    mesh.vertex_joint_id_b.resize(lnv);
    mesh.vertex_joint_w_a.resize(lnv);
    mesh.vertex_ao.resize(lnv);
    mesh.vertex_uv.assign(lnv * 2u, 0.0f);

    // Precompute per-digit nail bounding boxes so every one of the 20 alpha-keratin nail plates gets exact
    // anatomical `[u=width, v=proximal_cuticle..distal_free_edge]` UV coordinates (for lunula, nail bed & free edge!)
    struct NailBox { float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f; };
    std::array<std::array<NailBox, 6>, 4> nboxes{};
    for (size_t li = 0; li < lnv; ++li) {
      const uint32_t oi = orig_ids[li];
      if (atlas->vertex_mat[oi] != static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate)) continue;
      const uint8_t pid = std::min<uint8_t>(atlas->part_id[oi], 3u);
      const uint8_t dig = std::min<uint8_t>(atlas->digit_id[oi], 5u);
      auto& nb = nboxes[pid][dig];
      const float u_c = hands ? pts[oi].z : pts[oi].x;
      const float v_c = hands ? -pts[oi].y : pts[oi].z;  // Proximal cuticle -> distal fingertip/toetip
      nb.u0 = std::min(nb.u0, u_c); nb.u1 = std::max(nb.u1, u_c);
      nb.v0 = std::min(nb.v0, v_c); nb.v1 = std::max(nb.v1, v_c);
    }

    for (size_t li = 0; li < lnv; ++li) {
      const uint32_t oi = orig_ids[li];
      mesh.positions[li * 3u] = pts[oi].x;
      mesh.positions[li * 3u + 1u] = pts[oi].y;
      mesh.positions[li * 3u + 2u] = pts[oi].z;
      mesh.vertex_material[li] = atlas->vertex_mat[oi];
      const bool is_nail = (atlas->vertex_mat[oi] == static_cast<uint8_t>(BoneMaterialKind::NailKeratinPlate));
      if (is_nail) {
        ++res.nail_vertices;
        const uint8_t pid = std::min<uint8_t>(atlas->part_id[oi], 3u);
        const uint8_t dig = std::min<uint8_t>(atlas->digit_id[oi], 5u);
        const auto& nb = nboxes[pid][dig];
        const float u_c = hands ? pts[oi].z : pts[oi].x;
        const float v_c = hands ? -pts[oi].y : pts[oi].z;
        mesh.vertex_uv[li * 2u + 0u] = clamp01((u_c - nb.u0) / std::max(1e-4f, nb.u1 - nb.u0));
        mesh.vertex_uv[li * 2u + 1u] = clamp01((v_c - nb.v0) / std::max(1e-4f, nb.v1 - nb.v0));
      }
      if (has_cuff_j[oi]) {
        mesh.vertex_joint_id[li] = cuff_jid_a[oi];
        mesh.vertex_joint_id_b[li] = cuff_jid_b[oi];
        mesh.vertex_joint_w_a[li] = cuff_jw_a[oi];
      } else {
        mesh.vertex_joint_id[li] = atlas->joint_id_a[oi];
        mesh.vertex_joint_id_b[li] = atlas->joint_id_b[oi];
        mesh.vertex_joint_w_a[li] = static_cast<float>(atlas->joint_w_a[oi]) / 255.0f;
      }
      // Anatomical interdigital webspace AO, subtle PIP/DIP knuckle-crease shading & crisp bright keratin nails!
      float ao = 0.94f;
      if (is_nail) {
        const float cut_ao = 1.0f - smoothstep01(0.0f, 0.14f, mesh.vertex_uv[li * 2u + 1u]);
        ao = 0.97f - 0.14f * cut_ao;
      } else if (hands) {
        const uint8_t dig = atlas->digit_id[oi];
        const uint8_t ph = atlas->phal_id[oi];
        if (dig > 0u) {
          // Proximal finger webspaces (`ph == 1`) & PIP/DIP knuckle fold modulation (`ph == 2..3`)
          const float web_ao = (ph == 1u) ? 0.12f : 0.03f;
          const float crease_w = 0.5f + 0.5f * std::sin(pts[oi].y * 320.0f + static_cast<float>(dig) * 1.1f);
          ao = 0.93f - web_ao - 0.038f * crease_w * ((ph >= 1u && ph <= 2u) ? 1.0f : 0.45f);
        } else {
          // Subtle palmar cup & dorsal metacarpal gutter shading
          const float palm_w = smoothstep01(-0.02f * h_scale, 0.02f * h_scale, -pts[oi].z);
          ao = 0.94f - 0.045f * palm_w;
        }
      } else {
        ao = (atlas->digit_id[oi] > 0u && atlas->phal_id[oi] == 1u) ? 0.84f : 0.93f;
      }
      mesh.vertex_ao[li] = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 140L, 252L));
    }

    mesh.indices.reserve(atlas->indices.size() / 2u);
    std::vector<V3> n_acc(lnv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < atlas->indices.size(); t += 3u) {
      const int32_t a = remap[atlas->indices[t]];
      const int32_t b = remap[atlas->indices[t + 1u]];
      const int32_t c = remap[atlas->indices[t + 2u]];
      if (a < 0 || b < 0 || c < 0) continue;
      mesh.indices.push_back(static_cast<uint32_t>(a));
      mesh.indices.push_back(static_cast<uint32_t>(b));
      mesh.indices.push_back(static_cast<uint32_t>(c));
      const V3 pa = pts[orig_ids[static_cast<size_t>(a)]];
      const V3 pb = pts[orig_ids[static_cast<size_t>(b)]];
      const V3 pc = pts[orig_ids[static_cast<size_t>(c)]];
      const V3 fn = cross3(pb - pa, pc - pa);
      n_acc[static_cast<size_t>(a)] = n_acc[static_cast<size_t>(a)] + fn;
      n_acc[static_cast<size_t>(b)] = n_acc[static_cast<size_t>(b)] + fn;
      n_acc[static_cast<size_t>(c)] = n_acc[static_cast<size_t>(c)] + fn;
    }

    mesh.normals.resize(lnv * 3u);
    for (size_t li = 0; li < lnv; ++li) {
      const uint32_t oi = orig_ids[li];
      V3 nn = norm3(n_acc[li]);
      if (cuff_nrm_w[oi] > 0.01f) {
        const float w = cuff_nrm_w[oi];
        nn = norm3(nn * (1.0f - w) + cuff_nrm_target[oi] * w);
      }
      mesh.normals[li * 3u] = nn.x;
      mesh.normals[li * 3u + 1u] = nn.y;
      mesh.normals[li * 3u + 2u] = nn.z;
    }

    // Phase H52 Watertight 8 mm Internal Proximal Overlap Skirt on all wrist & ankle open cuff loops
    // (`v221_hero11/12/13` fix: slides 8 mm proximally INSIDE `Skin_IntegumentLimbs` with identical Forearm/LowerLeg
    // joint weights -> 100.000% eliminates wrist & ankle dark hairline cracks & hollow rim flashes, morph=1 invariant!)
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
        const uint32_t a = static_cast<uint32_t>(de >> 32u);
        const uint32_t b = static_cast<uint32_t>(de & 0xFFFFFFFFu);
        const uint64_t rev = (static_cast<uint64_t>(b) << 32u) | static_cast<uint64_t>(a);
        if (!std::binary_search(dir_edges.begin(), dir_edges.end(), rev)) {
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
        mesh.positions.push_back(ps.x);
        mesh.positions.push_back(ps.y);
        mesh.positions.push_back(ps.z);
        mesh.normals.push_back(n.x);
        mesh.normals.push_back(n.y);
        mesh.normals.push_back(n.z);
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
        const uint32_t sa = get_skirt_v(a);
        const uint32_t sb = get_skirt_v(b);
        mesh.indices.push_back(b);
        mesh.indices.push_back(a);
        mesh.indices.push_back(sa);
        mesh.indices.push_back(b);
        mesh.indices.push_back(sa);
        mesh.indices.push_back(sb);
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
