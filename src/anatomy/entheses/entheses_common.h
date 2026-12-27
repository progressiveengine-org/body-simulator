// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared TA2 enthesis atlas builder and bone-surface projection kernel.
 *
 * `AtlasBuilder` appends canonical attachment sites in strict declaration order.
 * The atlas is emitted by two translation units - `entheses_atlas_axial.cpp`
 * (sections 1-6: cranium through pelvis) and `entheses_atlas_limb.cpp`
 * (sections 7-9: thigh/leg, hand, foot) - so both stay far below the 1,000-line
 * budget while every resulting site id stays bit-identical to the monolith.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace entheses_detail {

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

using EK = EnthesisAttachmentKind;
using EH = EnthesisHistology;
using EM = EnthesisMorphology;
using ER = EnthesisRegion;

struct AtlasBuilder {
  std::vector<EnthesisSiteSpec> sites;

  void add_single(
      std::string bone, std::string ta2, std::string latin, std::string eng, std::string attached,
      ER reg, EK kind, EH hist, EM morph, int8_t side,
      float ux, float uy, float uz,
      float dx, float dy, float dz,
      float ax, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    EnthesisSiteSpec s;
    s.id = static_cast<uint16_t>(sites.size());
    s.bone_name = std::move(bone);
    s.ta2_code = std::move(ta2);
    s.latin_name = std::move(latin);
    s.english_name = std::move(eng);
    s.attached_structures = std::move(attached);
    s.region = reg;
    s.kind = kind;
    s.histology = hist;
    s.morphology = morph;
    s.side = side;
    s.u_x = ux; s.u_y = uy; s.u_z = uz;
    s.dir_x = dx; s.dir_y = dy; s.dir_z = dz;
    s.axis_x = ax; s.axis_y = ay; s.axis_z = az;
    s.half_len_mm = half_len_mm;
    s.half_wid_mm = half_wid_mm;
    s.relief_mm = relief_mm;
    s.sharpey_roughness = sharpey;
    s.footprint_area_mm2 = area_mm2;
    s.peak_load_n = load_n;
    sites.push_back(std::move(s));
  }

  // Paired separate bones: "<base>_L" (side +1) and "<base>_R" (side -1)
  void add_paired(
      const char* bone_base, const char* ta2, const char* latin, const char* eng, const char* attached,
      ER reg, EK kind, EH hist, EM morph,
      float ux_med_to_lat, float uy, float uz,
      float dx_lat, float dy, float dz,
      float ax_lat, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    for (int si = 0; si < 2; ++si) {
      const bool left = (si == 0);
      const std::string bname = std::string(bone_base) + (left ? "_L" : "_R");
      const std::string ename = std::string(eng) + (left ? " (L)" : " (R)");
      add_single(bname, ta2, latin, ename, attached, reg, kind, hist, morph,
                 left ? int8_t{1} : int8_t{-1},
                 ux_med_to_lat, uy, uz, dx_lat, dy, dz, ax_lat, ay, az,
                 half_len_mm, half_wid_mm, relief_mm, sharpey, area_mm2, load_n);
    }
  }

  // Paired bilateral landmarks on a SINGLE midline bone (e.g., Head, Jaw, Sternum, Sacrum, C1..L5).
  // `ux_lat_offset` in [0..0.5]: Left -> 0.5 + ux_lat_offset (+X), Right -> 0.5 - ux_lat_offset (-X).
  void add_mid_bilat(
      const char* bone, const char* ta2, const char* latin, const char* eng, const char* attached,
      ER reg, EK kind, EH hist, EM morph,
      float ux_lat_offset, float uy, float uz,
      float dx_lat, float dy, float dz,
      float ax_lat, float ay, float az,
      float half_len_mm, float half_wid_mm, float relief_mm,
      float sharpey, float area_mm2, float load_n) {
    for (int si = 0; si < 2; ++si) {
      const bool left = (si == 0);
      const float sgn = left ? 1.0f : -1.0f;
      const std::string ename = std::string(eng) + (left ? " (L)" : " (R)");
      add_single(bone, ta2, latin, ename, attached, reg, kind, hist, morph,
                 0,
                 std::clamp(0.5f + sgn * ux_lat_offset, 0.02f, 0.98f), uy, uz,
                 sgn * dx_lat, dy, dz, sgn * ax_lat, ay, az,
                 half_len_mm, half_wid_mm, relief_mm, sharpey, area_mm2, load_n);
    }
  }
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }

inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }

inline Vec3f norm3(Vec3f a, Vec3f fallback = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fallback;
}

inline float sstep(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / std::max(1e-7f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Deterministic multi-frequency spatial hash noise for authentic Sharpey-fiber cortical grain
inline float sharpey_grain(float x, float y, float z) noexcept {
  const float f1 = std::sin(x * 410.0f + y * 290.0f + z * 370.0f) *
                   std::cos(y * 530.0f - z * 310.0f + x * 190.0f);
  const float f2 = std::sin(x * 890.0f - y * 760.0f + z * 640.0f);
  const float f3 = std::cos(x * 1420.0f + y * 1180.0f - z * 1310.0f);
  return 0.55f * f1 + 0.30f * f2 + 0.15f * f3;  // [-1..1]
}

struct BoneBBox {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

std::vector<EnthesisSiteSpec> build_canonical_enthesis_atlas();

void append_atlas_axial_sites(AtlasBuilder& b);

void append_atlas_limb_sites(AtlasBuilder& b);

}  // namespace entheses_detail

}  // namespace bs::anatomy
