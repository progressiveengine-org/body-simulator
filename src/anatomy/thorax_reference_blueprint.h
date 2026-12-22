// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Digitized Multi-Atlas Thorax Reference Blueprint & Parameterized Geometry Config (`bs_anatomy`).
 *
 * Canonical shape profiles extracted directly by `tools/osteology_viewer/scan_thorax_reference.py`
 * from:
 *   1. Wikipedia anterior human skeleton vector diagram (`Human_skeleton_front_ru.svg`, exact cubic
 *      Bezier `<path>` contours for Manubrium, Corpus sterni, Xiphoid process, C1..C4 bars, and
 *      monolithic C5..C10 costal-arch wings), and
 *   2. Gray's Anatomy Fig. 112 & Fig. 115 anterior thorax / sternum reference plates.
 *
 * All profiles are dimensionless fractions of sternal length `L_st = Y(jugular) - Y(xiphisternal)`,
 * guaranteeing exact scale, sex, and age invariance (`morph=1`).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace bs::anatomy {

/// 49-station coronal half-width profile of Sternum (Manubrium + Corpus sterni) for `uy` in [0.0 .. 1.0]
/// (0.0 = xiphisternal junction, 0.696 = Angle of Louis, 1.0 = suprasternal jugular notch),
/// in fractions of sternal length `L_st`, digitized directly from Wikipedia SVG + Gray's Fig. 115.
inline constexpr std::array<float, 49> kBlueprintSternumHalfW = {
    0.0558f, 0.0782f, 0.0802f, 0.0836f, 0.0848f, 0.0807f, 0.0831f, 0.1061f,
    0.1061f, 0.1094f, 0.1172f, 0.1056f, 0.0978f, 0.0970f, 0.1052f, 0.1234f,
    0.1174f, 0.1178f, 0.1204f, 0.1218f, 0.1133f, 0.1061f, 0.1049f, 0.1128f,
    0.1243f, 0.1234f, 0.1214f, 0.1216f, 0.1271f, 0.1379f, 0.1419f, 0.1256f,
    0.1220f, 0.1240f, 0.1335f, 0.1475f, 0.1591f, 0.1752f, 0.1904f, 0.1974f,
    0.1936f, 0.1899f, 0.1907f, 0.1954f, 0.1970f, 0.1869f, 0.1727f, 0.1578f,
    0.1387f,
};

/// 17-station coronal half-width profile of Processus xiphoideus for `u` in [0.0 = distal tip .. 1.0 = root],
/// digitized directly from Wikipedia SVG + Gray's Fig. 115 (canonical length = 0.2508 * L_st).
inline constexpr std::array<float, 17> kBlueprintXiphoidHalfW = {
    0.0080f, 0.0260f, 0.0324f, 0.0357f, 0.0384f, 0.0414f, 0.0446f, 0.0480f,
    0.0512f, 0.0542f, 0.0566f, 0.0580f, 0.0534f, 0.0420f, 0.0380f, 0.0440f,
    0.0558f,
};

/// 17-station dual-atlas consensus (Wikipedia SVG + Gray's Fig. 112) medial costal-arch inner edge
/// `x_medial_norm(y_norm)` for `y_norm` in [0.00, -0.05, -0.10, ..., -0.80] (in fractions of `L_st`).
inline constexpr std::array<float, 17> kBlueprintArchMedialX = {
    0.064f, 0.082f, 0.115f, 0.155f, 0.196f, 0.236f, 0.275f, 0.314f,
    0.352f, 0.389f, 0.425f, 0.460f, 0.494f, 0.528f, 0.562f, 0.596f,
    0.630f,
};

[[nodiscard]] inline float sample_blueprint_sternum_half_w(float uy) noexcept {
  const float u = std::clamp(uy, 0.0f, 1.0f) * static_cast<float>(kBlueprintSternumHalfW.size() - 1u);
  const size_t i0 = static_cast<size_t>(std::floor(u));
  const size_t i1 = std::min(i0 + 1u, kBlueprintSternumHalfW.size() - 1u);
  const float a = u - static_cast<float>(i0);
  return kBlueprintSternumHalfW[i0] * (1.0f - a) + kBlueprintSternumHalfW[i1] * a;
}

[[nodiscard]] inline float sample_blueprint_xiphoid_half_w(float u_tip_to_root) noexcept {
  const float u = std::clamp(u_tip_to_root, 0.0f, 1.0f) * static_cast<float>(kBlueprintXiphoidHalfW.size() - 1u);
  const size_t i0 = static_cast<size_t>(std::floor(u));
  const size_t i1 = std::min(i0 + 1u, kBlueprintXiphoidHalfW.size() - 1u);
  const float a = u - static_cast<float>(i0);
  return kBlueprintXiphoidHalfW[i0] * (1.0f - a) + kBlueprintXiphoidHalfW[i1] * a;
}

[[nodiscard]] inline float sample_blueprint_arch_medial_x(float y_norm) noexcept {
  // y_norm <= 0 below xiphisternal junction; extrapolate smoothly below -0.80
  const float d = std::max(0.0f, -y_norm);
  if (d >= 0.80f) {
    return kBlueprintArchMedialX.back() + (d - 0.80f) * 0.68f;
  }
  const float f = (d / 0.80f) * static_cast<float>(kBlueprintArchMedialX.size() - 1u);
  const size_t i0 = static_cast<size_t>(std::floor(f));
  const size_t i1 = std::min(i0 + 1u, kBlueprintArchMedialX.size() - 1u);
  const float a = f - static_cast<float>(i0);
  return kBlueprintArchMedialX[i0] * (1.0f - a) + kBlueprintArchMedialX[i1] * a;
}

/// Complete 44-parameter thoracic cage shape descriptor optimized directly against the digitized
/// Wikipedia SVG + Gray's Fig. 112/115 blueprints while strictly respecting all 52 3D QA gates.
struct ThoraxBlueprintParams {
  // 1. Sternum & Xiphoid blueprint projection (4 params)
  float sternum_profile_blend = 1.000000f;  // 0 = v28 baseline, 1 = full digitized blueprint silhouette
  float sternum_width_scale   = 1.120000f;
  float xiphoid_len_frac      = 0.256400f;
  float xiphoid_w_scale       = 0.984000f;

  // 2. Sternocostal notch heights uy[0..6] for C1..C7 (7 params)
  std::array<float, 7> notch_uy = {
      0.845000f, 0.685550f, 0.510250f, 0.329750f, 0.215500f, 0.141000f, 0.047040f
  };

  // 3. True cartilage sternal approach tangent Y & L2 sweep fractions C2..C7 (8 params: C3..C7 endY + C5..C7 L2)
  std::array<float, 7> end_dir_y = {
      0.000000f, 0.040000f, 0.192950f, 0.141000f, 0.540000f, 0.544000f, 0.640000f
  };
  std::array<float, 7> l2_frac = {
      0.300000f, 0.320000f, 0.340000f, 0.360000f, 0.550000f, 0.400000f, 0.440000f
  };
  std::array<float, 7> term_h = {1.12f, 1.00f, 0.96f, 0.96f, 0.98f, 1.02f, 1.04f};

  // 4. Mid/Lower arch curve bows & C5-C6 / C6-C7 interchondral web (9 params)
  float c5_bow_y          = -0.010000f;  // Superior/inferior shift on C5 p2.y (m)
  float c6_bow_x          =  0.002250f;  // Medial/lateral shift on C6 p2.x (m)
  float c6_bow_y          = -0.015000f;  // Superior/inferior shift on C6 p2.y (m)
  float c7_bow_x          =  0.019500f;  // Medial/lateral control-point shift on C7 p2.x (m)
  float c7_bow_y          =  0.000000f;  // Superior/inferior shift on C7 p2.y (m)
  float c6_c7_flange_max  =  0.009200f;  // Max opposing flange width on C6-C7 synchondrosis (m)
  float c5_c6_bridge_gain =  0.527000f;  // Gain on C5-C6 interchondral bridge
  float upper_h_scale     =  1.050000f;  // Ribbon height scale on true upper cartilages C1..C4 (medial/mid)
  float lower_h_scale     =  1.022500f;  // Ribbon height scale on lower arch cartilages C5..C7 (medial/mid)

  // 5. False vertebrochondral costal-margin wing C8..C10 (10 optimized params)
  std::array<float, 3> false_s_meet = {0.360000f, 0.420000f, 0.306000f};
  std::array<float, 3> false_s_end  = {0.880000f, 0.900000f, 0.665000f};
  std::array<float, 3> false_rho_h  = {0.760000f, 0.740000f, 0.460000f};
  float false_h_join                = 1.110000f;
  float crotch_flange_scale         = 1.00f;

  // 6. Blueprint-driven monolithic medial arch shaping (6 params)
  float arch_medial_pull    =  0.120000f; // 0..0.55: pulls C7 medial curve gently toward scanned arch edge
  float arch_wing_fill      =  0.746000f; // 0..1.00: subtle C2 free-border margin taper (zero child overlap!)
  float arch_inf_flange_max =  0.008700f; // Max free-border margin flange (m, capped <= 10.5 mm for crisp 3D)
  float arch_sex_w_gain     = -0.057500f; // Natural male subcostal arch scale
  float arch_y_offset       =  0.004000f; // Vertical phase offset for digitized medial arch lookup (in L_st)
  float c7_mid_h_swell      =  1.850000f; // Sculpted medial-arch anatomical ribbon breadth on C7 (before C8 attaches!)
};

inline ThoraxBlueprintParams& active_thorax_blueprint_params() noexcept {
  static ThoraxBlueprintParams params{};
  return params;
}

}  // namespace bs::anatomy
