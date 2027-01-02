// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomically Grounded Finger-to-Vulva Soft-Tissue Traction, Tactile Indentation,
 * Subcutaneous Fascial Coupling, and Urethral Meatus Aiming Engine (`bs::physics`, C++20/C++23).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * Under `CENSORED` builds (`BS_EDITION_FULL == 0`), compiles cleanly with zero warnings
 * and zero-cost no-op stubs leaving all meshes bit-for-bit unchanged.
 *
 * Biomechanical features (active in `BS_EDITION_FULL == 1`):
 *   - Anatomically accurate multi-finger traction modes:
 *       * `VStraddleAnterosuperior`  : Index (+X Left) + Middle (-X Right) finger V-straddle
 *         pressing onto upper-anterior labia majora / lateral anterior vestibule, parting
 *         laterally and drawing anterosuperiorly (+Y/+Z) to flatten/part labia majora & minora,
 *         cleanly expose the urethral meatus, and rotate the meatal aim vector forward/upward
 *         for standing forward urination aiming.
 *       * `ThumbIndexLateralTraction`: Opposing thumb + index lateral & anterosuperior traction
 *         stretching bilateral labia majora/minora taut across the anterior vestibule.
 *       * `SingleFingerTactile` / `MultiFingerTactile`: Localized soft-flesh fingertip palpation,
 *         rounded Hertzian compression dimples, volume-conserving incompressible peripheral
 *         skin bulge (`nu ~ 0.48`), wetness-coupled Coulomb shear drag, zero interpenetration,
 *         and smooth Kelvin-Voigt viscoelastic rebound on release.
 *   - Cross-submesh subcutaneous fascial coupling (`PerinealFascialLink`) uniting disjoint
 *     watertight submeshes (`LabiaMajora <-> LabiaMinora <-> Vestibule <-> UrethralMeatus <->
 *     ClitoralHood <-> MonsPubis`) into one living, continuous hyperelastic tissue complex
 *     while preserving unobstructed bilateral L/R parting and free ClitoralHood-over-Glans glide.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "anatomy/skeleton_mesh.h"
#include "physics/perineal_soft_tissue_xpbd.h"

namespace bs::physics {

/// Compile-time / runtime query indicating whether FULL-edition finger traction physics is active.
[[nodiscard]] constexpr bool is_perineal_finger_traction_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

/// Anatomical finger-to-vulva soft-tissue manipulation and standing-urination traction modes.
enum class PerinealFingerTractionMode : uint8_t {
  None = 0u,                       // Fingers lifted; smooth Kelvin-Voigt viscoelastic rebound
  VStraddleAnterosuperior = 1u,    // Index (+X) + Middle (-X) V-straddle lateral + anterosuperior lift
  ThumbIndexLateralTraction = 2u,  // Thumb + Index opposing bilateral lateral + anterior tension
  SingleFingerTactile = 3u,        // Single fingertip tactile indentation, shear & smooth rebound
  MultiFingerTactile = 4u          // Multi-finger custom palpation, spreading & shear manipulation
};

/// Explicit single-fingertip pad contact and traction specification (SI metric units).
struct PerinealFingerTipSpec {
  uint32_t finger_id = 1u;                             // 1=Thumb, 2=Index, 3=Middle, etc.
  std::array<float, 3> contact_target_m{0.0f, 0.0f, 0.0f}; // Desired tissue surface contact point (m)
  std::array<float, 3> traction_disp_m{0.0f, 0.0f, 0.0f};  // Tangential skin-stretch traction vector (m)
  std::array<float, 3> press_dir{0.0f, 1.0f, 0.0f};    // Unit inward indentation direction into tissue
  std::array<float, 3> phalanx_axis{0.0f, 0.70f, 0.71f}; // Unit distal phalanx capsule axis
  float pad_radius_m = 0.0068f;                        // Adult distal fingerpad radius (~6.5-7.6 mm)
  float pad_length_m = 0.0110f;                        // Distal fingerpad capsule segment length (m)
  float normal_force_n = 0.52f;                        // Gentle seating normal force (N)
  float traction_force_n = 0.70f;                      // Tangential skin-traction pull force (N)
  float indentation_mm = 2.6f;                         // Soft pad compression dimple target (mm)
  float finger_wetness_01 = 0.10f;                     // Fingertip moisture [0..1] (dry grips, wet glides)
  bool active = true;
};

/// Live resolved world-space pose and contact telemetry for one active fingertip capsule.
struct PerinealFingerTipPose {
  uint32_t finger_id = 0u;
  std::array<float, 3> capsule_a_m{0.0f, 0.0f, 0.0f};  // Distal tip sphere center (m)
  std::array<float, 3> capsule_b_m{0.0f, 0.0f, 0.0f};  // Proximal distal-phalanx pad center (m)
  std::array<float, 3> contact_point_m{0.0f, 0.0f, 0.0f}; // Surface contact footprint center (m)
  std::array<float, 3> traction_dir{0.0f, 0.0f, 0.0f}; // Active unit traction direction
  float pad_radius_m = 0.0068f;
  float contact_force_n = 0.0f;
  float effective_mu = 0.0f;
  float grip_efficiency_01 = 0.0f;
  float dimple_depth_mm = 0.0f;
  float rim_bulge_mm = 0.0f;
  float max_penetration_mm = 0.0f;
  bool active = false;
};

/// High-level anatomical control specification for finger-to-vulva traction and tactile physics.
struct PerinealFingerTractionSpec {
  PerinealFingerTractionMode mode = PerinealFingerTractionMode::VStraddleAnterosuperior;
  float engagement_01 = 0.0f;                          // Smooth [0..1] engagement (0 = lift/rebound)
  float lateral_spread_mm = 9.5f;                      // Per-side bilateral lateral traction (mm)
  float anterosuperior_lift_mm = 7.8f;                 // Anterosuperior (+Y/+Z) tension lift (mm)
  float pad_indentation_mm = 2.6f;                     // Soft compression dimple under fingerpads (mm)
  float finger_v_spread_deg = 28.0f;                   // Index/middle V-straddle divergence angle (deg)
  float pelvic_anterior_tilt_deg = 8.0f;               // Standing anterior pelvic tilt contribution (deg)
  float age_years = 25.0f;                             // Adult age [18..95]y
  float arousal_01 = 0.0f;                             // Vascular turgor [0..1]
  float global_wetness_01 = 0.14f;                     // Baseline mucosal moisture [0..1]
  float finger_wetness_01 = 0.10f;                     // Fingertip skin moisture [0..1]
  float viscoelastic_damping_01 = 0.30f;               // Soft-tissue Kelvin-Voigt damping [0..0.9]
  int substeps = 6;                                    // XPBD substeps per frame [4..24]
  bool enable_gravity = false;                         // Rest vulva mesh is already in standing 1-G equilibrium
  std::array<float, 3> custom_traction_dir{0.0f, 0.74f, 0.67f};
  std::vector<PerinealFingerTipSpec> custom_fingers{};
};

/// Quantitative geometric, mechanical, and urodynamic aiming telemetry per solver step.
struct PerinealTractionReport {
  bool executed = false;
  PerinealFingerTractionMode mode = PerinealFingerTractionMode::None;
  float effective_engagement_01 = 0.0f;
  size_t active_finger_count = 0u;
  size_t contacted_vertices = 0u;

  // Soft-tissue parting, hyperelastic stretch & incompressible flattening:
  float rest_labia_majora_gap_mm = 0.0f;
  float live_labia_majora_gap_mm = 0.0f;
  float rest_labia_minora_gap_mm = 0.0f;
  float live_labia_minora_gap_mm = 0.0f;
  float labial_flattening_mm = 0.0f;
  float peak_skin_stretch_pct = 0.0f;

  // Fingertip dimple, volume-conserving welt, zero-clipping & viscoelastic rebound:
  float peak_fingertip_dimple_mm = 0.0f;
  float peak_rim_bulge_mm = 0.0f;
  float max_finger_penetration_mm = 0.0f;
  float max_rebound_residual_mm = 0.0f;

  // Exposed urethral meatus & standing forward urination aim telemetry:
  std::array<float, 3> meatus_pos_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> rest_meatus_aim_dir{0.0f, -0.96f, 0.28f};
  std::array<float, 3> live_meatus_aim_dir{0.0f, -0.96f, 0.28f};
  float meatus_elevation_delta_deg = 0.0f;
  float meatus_exposure_01 = 0.0f;
  float coanda_grazing_risk_01 = 0.0f;

  std::vector<PerinealFingerTipPose> finger_poses{};
  PerinealXpbdReport xpbd_report{};
};

/// Shared continuum soft-tissue helpers used by both `PerinealSoftTissueXpbdSolver` and
/// `PerinealFingerTractionController` (compiled out cleanly in CENSORED builds).
namespace traction_detail {

struct SubcutaneousFascialLink {
  uint32_t a = 0u;
  uint32_t b = 0u;
  float rest_len = 0.0f;
  float stiffness_scale = 0.5f;  // Relative fascial lamina compliance weight [0.15..1.0]
  uint8_t reg_a = 0u;
  uint8_t reg_b = 0u;
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

inline constexpr float kPiF = 3.14159265358979323846f;
inline constexpr float kDeg2RadF = kPiF / 180.0f;
inline constexpr float kRad2DegF = 180.0f / kPiF;

inline float clamp01_f(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }

inline float smootherstep_f(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01_f((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline std::array<float, 3> add3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline std::array<float, 3> sub3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline std::array<float, 3> mul3(const std::array<float, 3>& a, float s) noexcept {
  return {a[0] * s, a[1] * s, a[2] * s};
}
inline float dot3_a(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline std::array<float, 3> cross3_a(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline float len3_a(const std::array<float, 3>& a) noexcept {
  return std::sqrt(std::max(0.0f, dot3_a(a, a)));
}
inline std::array<float, 3> norm3_a(
    const std::array<float, 3>& a, const std::array<float, 3>& fb = {0.0f, -1.0f, 0.0f}) noexcept {
  const float l = len3_a(a);
  return (l > 1e-8f && std::isfinite(l)) ? mul3(a, 1.0f / l) : fb;
}
inline std::array<float, 3> closest_pt_seg_a(
    const std::array<float, 3>& p, const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  const auto ab = sub3(b, a);
  const float d2 = dot3_a(ab, ab);
  return (d2 < 1e-12f) ? a : add3(a, mul3(ab, clamp01_f(dot3_a(sub3(p, a), ab) / d2)));
}

/// Evaluates whether two distinct `PerinealTissueRegion`s share continuous subcutaneous
/// Colles'/dartos fascia or mucosal lamina propria (never bridging L<->R across the cleft,
/// never tethering ClitoralHood to ClitoralGlans, and never binding PubicFasciaAnchor).
inline bool are_fascially_coupled_regions(
    PerinealTissueRegion ra, PerinealTissueRegion rb, float& out_stiffness_scale) noexcept {
  if (ra == rb) return false;
  if (ra == PerinealTissueRegion::PubicFasciaAnchor || rb == PerinealTissueRegion::PubicFasciaAnchor) return false;
  // Normalize pair ordering (a < b)
  if (static_cast<uint8_t>(ra) > static_cast<uint8_t>(rb)) std::swap(ra, rb);

  // Same-side Majora <-> Minora interlabial sulcus connective lamina (primary traction bridge!)
  if ((ra == PerinealTissueRegion::LabiaMajoraL && rb == PerinealTissueRegion::LabiaMinoraL) ||
      (ra == PerinealTissueRegion::LabiaMajoraR && rb == PerinealTissueRegion::LabiaMinoraR)) {
    out_stiffness_scale = 0.72f;
    return true;
  }
  // MonsPubis <-> LabiaMajora anterior commissural fibrous bridge
  if (ra == PerinealTissueRegion::MonsPubisAdipose &&
      (rb == PerinealTissueRegion::LabiaMajoraL || rb == PerinealTissueRegion::LabiaMajoraR)) {
    out_stiffness_scale = 0.62f;
    return true;
  }
  // LabiaMinora <-> VestibuleMucosa continuous mucosal floor attachment
  if ((ra == PerinealTissueRegion::LabiaMinoraL || ra == PerinealTissueRegion::LabiaMinoraR) &&
      rb == PerinealTissueRegion::VestibuleMucosa) {
    out_stiffness_scale = 0.68f;
    return true;
  }
  // LabiaMajora <-> VestibuleMucosa deep Hart's-line fascial floor continuity
  if ((ra == PerinealTissueRegion::LabiaMajoraL || ra == PerinealTissueRegion::LabiaMajoraR) &&
      rb == PerinealTissueRegion::VestibuleMucosa) {
    out_stiffness_scale = 0.42f;
    return true;
  }
  // ClitoralGlans <-> VestibuleMucosa deep suspensory/frenular base anchor (keeps glans moving with anterior vestibule)
  if (ra == PerinealTissueRegion::ClitoralGlans && rb == PerinealTissueRegion::VestibuleMucosa) {
    out_stiffness_scale = 0.45f;
    return true;
  }
  return false;
}

/// Spatial-hash builder connecting proximate vertices of anatomically adjacent soft-tissue
/// submeshes with compliant subcutaneous fascial links (deterministic, zero links on single-region patches).
inline std::vector<SubcutaneousFascialLink> build_subcutaneous_fascial_links(
    const float* positions_xyz,
    const uint8_t* regions,
    size_t nv,
    float max_link_m = 0.0072f) {
  std::vector<SubcutaneousFascialLink> links;
  if (!positions_xyz || !regions || nv < 6u) return links;

  // Quick check: if fewer than 2 deformable regions exist, return empty immediately.
  uint16_t reg_mask = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const uint8_t r = regions[i];
    if (r != static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor) &&
        r < static_cast<uint8_t>(PerinealTissueRegion::Count)) {
      reg_mask |= static_cast<uint16_t>(1u << r);
    }
  }
  if ((reg_mask & static_cast<uint16_t>(reg_mask - 1u)) == 0u) return links;

  const float cell_h = std::max(0.0040f, max_link_m);
  const float inv_h = 1.0f / cell_h;
  auto cell_key = [](int ix, int iy, int iz) noexcept -> int64_t {
    const int64_t kx = static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL;
    const int64_t ky = static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL;
    const int64_t kz = static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL;
    return (kx << 42) | (ky << 21) | kz;
  };

  struct CellVert { int64_t key; uint32_t vi; };
  std::vector<CellVert> grid;
  grid.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    if (regions[i] == static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor)) continue;
    const int ix = static_cast<int>(std::floor(positions_xyz[i * 3u] * inv_h));
    const int iy = static_cast<int>(std::floor(positions_xyz[i * 3u + 1u] * inv_h));
    const int iz = static_cast<int>(std::floor(positions_xyz[i * 3u + 2u] * inv_h));
    grid.push_back({cell_key(ix, iy, iz), static_cast<uint32_t>(i)});
  }
  std::sort(grid.begin(), grid.end(), [](const CellVert& a, const CellVert& b) {
    return (a.key != b.key) ? (a.key < b.key) : (a.vi < b.vi);
  });

  const float max_d2 = max_link_m * max_link_m;
  const float min_d2 = 1.0e-9f;
  std::unordered_map<uint64_t, SubcutaneousFascialLink> unique_links;
  unique_links.reserve(nv);

  // Stride softly on very large meshes to keep fascial bridge density uniform & O(N) fast.
  const size_t step_v = (nv > 12000u) ? 2u : 1u;
  for (size_t i = 0u; i < nv; i += step_v) {
    const uint8_t ra_u = regions[i];
    if (ra_u == static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor)) continue;
    const auto ra = static_cast<PerinealTissueRegion>(ra_u);
    const float px = positions_xyz[i * 3u], py = positions_xyz[i * 3u + 1u], pz = positions_xyz[i * 3u + 2u];
    const int cx = static_cast<int>(std::floor(px * inv_h));
    const int cy = static_cast<int>(std::floor(py * inv_h));
    const int cz = static_cast<int>(std::floor(pz * inv_h));

    uint32_t best_j = 0xFFFFFFFFu;
    float best_d2 = max_d2;
    float best_k = 0.5f;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const int64_t k = cell_key(cx + dx, cy + dy, cz + dz);
          auto it = std::lower_bound(grid.begin(), grid.end(), k,
                                     [](const CellVert& e, int64_t key) { return e.key < key; });
          for (; it != grid.end() && it->key == k; ++it) {
            const uint32_t j = it->vi;
            if (j == i) continue;
            const auto rb = static_cast<PerinealTissueRegion>(regions[j]);
            float k_sc = 0.0f;
            if (!are_fascially_coupled_regions(ra, rb, k_sc)) continue;
            // Enforce strict same-side sign alignment when coupling with midline Vestibule/Mons
            // so left folds couple only to the left side of vestibule/mons and right folds to the right!
            const float qx = positions_xyz[static_cast<size_t>(j) * 3u];
            if ((ra == PerinealTissueRegion::LabiaMajoraL || ra == PerinealTissueRegion::LabiaMinoraL) && qx < -0.0015f) continue;
            if ((ra == PerinealTissueRegion::LabiaMajoraR || ra == PerinealTissueRegion::LabiaMinoraR) && qx > +0.0015f) continue;
            if ((rb == PerinealTissueRegion::LabiaMajoraL || rb == PerinealTissueRegion::LabiaMinoraL) && px < -0.0015f) continue;
            if ((rb == PerinealTissueRegion::LabiaMajoraR || rb == PerinealTissueRegion::LabiaMinoraR) && px > +0.0015f) continue;
            const float ddx = qx - px;
            const float ddy = positions_xyz[static_cast<size_t>(j) * 3u + 1u] - py;
            const float ddz = positions_xyz[static_cast<size_t>(j) * 3u + 2u] - pz;
            const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 > min_d2 && d2 < best_d2) {
              best_d2 = d2;
              best_j = j;
              best_k = k_sc;
            }
          }
        }
      }
    }
    if (best_j != 0xFFFFFFFFu) {
      const uint32_t u = std::min(static_cast<uint32_t>(i), best_j);
      const uint32_t v = std::max(static_cast<uint32_t>(i), best_j);
      const uint64_t ek = (static_cast<uint64_t>(u) << 32u) | static_cast<uint64_t>(v);
      unique_links.emplace(ek, SubcutaneousFascialLink{u, v, std::sqrt(best_d2), best_k, regions[u], regions[v]});
    }
  }

  links.reserve(unique_links.size());
  for (const auto& [ek, lnk] : unique_links) {
    (void)ek;
    links.push_back(lnk);
  }
  std::sort(links.begin(), links.end(), [](const SubcutaneousFascialLink& x, const SubcutaneousFascialLink& y) {
    return (x.a != y.a) ? (x.a < y.a) : (x.b < y.b);
  });
  return links;
}

/// Evaluates smooth, C2-continuous Fung-Neo-Hookean hyperelastic stiffening factor for
/// engineering stretch strain `eps = (L - L0) / L0`.
inline float eval_fung_neohookean_stiffening(float eps, float thickness_m) noexcept {
  if (eps <= 0.0f) {
    return (thickness_m < 0.005f) ? 0.36f : 0.70f;
  }
  const float e = std::min(eps, 0.45f);
  // Smooth elastin toe region -> exponential collagen recruitment -> high-strain lockup
  const float base = 1.0f + 22.0f * e * e * std::exp(7.2f * e);
  const float lock = 1.0f + 18.0f * smootherstep_f(0.24f, 0.36f, e);
  return base * lock;
}

/// Evaluates volume-conserving incompressible soft-flesh peripheral rim bulge (meters) around
/// an indented fingertip contact footprint (`nu ~ 0.48` adipose/dermal volume conservation).
/// Strictly zero for `r <= r_eff` (directly under pad) and smoothly fades to zero beyond `2.35 * r_eff`.
inline float eval_incompressible_rim_bulge_m(
    float radial_dist_m, float r_eff_m, float indent_depth_m, float poisson_nu = 0.48f) noexcept {
  if (indent_depth_m <= 1e-6f || r_eff_m <= 1e-5f) return 0.0f;
  const float s = (radial_dist_m - r_eff_m) / r_eff_m;
  if (s <= 0.0f || s >= 1.45f) return 0.0f;
  const float rise = smootherstep_f(0.0f, 0.36f, s);
  const float fall = std::exp(-std::pow((s - 0.36f) / 0.52f, 2.0f)) * (1.0f - smootherstep_f(1.05f, 1.45f, s));
  const float nu_gain = std::clamp((poisson_nu - 0.25f) * 0.92f, 0.08f, 0.26f);
  return std::min(0.0022f, indent_depth_m * nu_gain * rise * fall);
}

#endif  // BS_EDITION_FULL

}  // namespace traction_detail

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

/// Maps all 13 `anatomy::PerinealSubRegion` vertex tags from `FemalePerinealBuildResult` onto
/// the 9 biomechanical `PerinealTissueRegion` IDs for `PerinealSoftTissueXpbdSolver`, pinning
/// only the deep superior-lateral MonsPubis fascia margin and posterior PerinealBody anchor so
/// all external vulvar flesh (labia majora/minora, hood, glans, vestibule, meatus, fourchette)
/// deforms organically under finger palpation and traction.
[[nodiscard]] inline std::vector<uint8_t> build_perineal_tissue_region_map(
    const anatomy::FemalePerinealBuildResult& built) {
  const size_t nv = built.total_vertices;
  std::vector<uint8_t> out(nv, static_cast<uint8_t>(PerinealTissueRegion::VestibuleMucosa));
  if (!built.edition_enabled || built.collapsed || built.vertex_subregion.size() != nv ||
      built.mesh.positions.size() != nv * 3u) {
    return out;
  }

  float mons_y_max = -1e9f, mons_y_min = 1e9f, mons_x_max = 0.0f;
  float pb_z_min = 1e9f, pb_z_max = -1e9f;
  const auto& intro_ctr = built.landmarks.introitus_emitter_pos;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = built.mesh.positions[i * 3u];
    const float y = built.mesh.positions[i * 3u + 1u];
    const float z = built.mesh.positions[i * 3u + 2u];
    if (built.vertex_subregion[i] == anatomy::PerinealSubRegion::MonsPubis) {
      mons_y_max = std::max(mons_y_max, y);
      mons_y_min = std::min(mons_y_min, y);
      mons_x_max = std::max(mons_x_max, std::fabs(x));
    } else if (built.vertex_subregion[i] == anatomy::PerinealSubRegion::PerinealBody) {
      pb_z_min = std::min(pb_z_min, z);
      pb_z_max = std::max(pb_z_max, z);
    }
  }
  const float mons_y_pin = mons_y_max - 0.14f * std::max(0.01f, mons_y_max - mons_y_min);
  const float mons_x_pin = 0.86f * std::max(0.02f, mons_x_max);
  const float pb_z_pin = pb_z_min + 0.16f * std::max(0.005f, pb_z_max - pb_z_min);

  for (size_t i = 0u; i < nv; ++i) {
    const float x = built.mesh.positions[i * 3u];
    const float y = built.mesh.positions[i * 3u + 1u];
    const float z = built.mesh.positions[i * 3u + 2u];
    PerinealTissueRegion reg = PerinealTissueRegion::VestibuleMucosa;
    switch (built.vertex_subregion[i]) {
      case anatomy::PerinealSubRegion::MonsPubis:
        reg = (y >= mons_y_pin || std::fabs(x) >= mons_x_pin)
                  ? PerinealTissueRegion::PubicFasciaAnchor
                  : PerinealTissueRegion::MonsPubisAdipose;
        break;
      case anatomy::PerinealSubRegion::LabiaMajoraL: reg = PerinealTissueRegion::LabiaMajoraL; break;
      case anatomy::PerinealSubRegion::LabiaMajoraR: reg = PerinealTissueRegion::LabiaMajoraR; break;
      case anatomy::PerinealSubRegion::LabiaMinoraL: reg = PerinealTissueRegion::LabiaMinoraL; break;
      case anatomy::PerinealSubRegion::LabiaMinoraR: reg = PerinealTissueRegion::LabiaMinoraR; break;
      case anatomy::PerinealSubRegion::ClitoralHood: reg = PerinealTissueRegion::ClitoralHood; break;
      case anatomy::PerinealSubRegion::ClitoralGlans: reg = PerinealTissueRegion::ClitoralGlans; break;
      case anatomy::PerinealSubRegion::VaginalIntroitus: {
        // Deep interior vaginal canal wall (> 10 mm inside pelvis) is suspended by Level II/III
        // pelvic fascia (levator ani / paracolpium); exterior hymenal rim remains freely compliant.
        const float dx_i = x - intro_ctr[0], dy_i = y - intro_ctr[1], dz_i = z - intro_ctr[2];
        const bool deep_canal = built.landmarks.valid && ((dx_i * dx_i + dy_i * dy_i + dz_i * dz_i) > 0.011f * 0.011f);
        reg = deep_canal ? PerinealTissueRegion::PubicFasciaAnchor : PerinealTissueRegion::VestibuleMucosa;
        break;
      }
      case anatomy::PerinealSubRegion::ClitoralFrenulum:
      case anatomy::PerinealSubRegion::Vestibule:
      case anatomy::PerinealSubRegion::UrethralMeatus:
      case anatomy::PerinealSubRegion::Fourchette:
        reg = PerinealTissueRegion::VestibuleMucosa;
        break;
      case anatomy::PerinealSubRegion::PerinealBody:
        reg = (z <= pb_z_pin) ? PerinealTissueRegion::PubicFasciaAnchor : PerinealTissueRegion::MonsPubisAdipose;
        break;
      case anatomy::PerinealSubRegion::None:
      case anatomy::PerinealSubRegion::Count:
        reg = PerinealTissueRegion::VestibuleMucosa;
        break;
    }
    out[i] = static_cast<uint8_t>(reg);
  }
  return out;
}

/// Stateful continuum finger-to-vulva soft-tissue traction, tactile indentation, and
/// urethral meatus directional-aiming controller built directly on `PerinealSoftTissueXpbdSolver`.
class PerinealFingerTractionController {
 public:
  bool initialize(const anatomy::FemalePerinealBuildResult& built) {
    initialized_ = false;
    if (!built.edition_enabled || built.collapsed || built.total_vertices < 12u ||
        built.mesh.positions.size() != built.total_vertices * 3u) {
      return false;
    }
    nv_ = built.total_vertices;
    rest_mesh_ = built.mesh;
    subregions_ = built.vertex_subregion;
    regions_ = build_perineal_tissue_region_map(built);
    landmarks_ = built.landmarks;
    engagement_live_ = 0.0f;
    active_mode_ = PerinealFingerTractionMode::None;

    if (!xpbd_.initialize(rest_mesh_, regions_)) return false;
    if (built.vertex_wetness_01.size() == nv_) xpbd_.set_vertex_wetness(built.vertex_wetness_01);

    // Pre-index anatomical surface anchors & local mobility weights from the 13-subregion geometry
    meatus_verts_.clear();
    maj_l_corridor_.clear(); maj_r_corridor_.clear();
    min_l_corridor_.clear(); min_r_corridor_.clear();
    maj_l_crown_.clear(); maj_r_crown_.clear();
    hood_verts_.clear();
    traction_disp_.assign(nv_, {0.0f, 0.0f, 0.0f});
    traction_vel_.assign(nv_, {0.0f, 0.0f, 0.0f});
    mobility_w_.assign(nv_, 1.0f);
    edges_diag_.clear();
    {
      const size_t nt = rest_mesh_.indices.size() / 3u;
      edges_diag_.reserve(nt);
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t a = rest_mesh_.indices[t * 3u], b = rest_mesh_.indices[t * 3u + 1u];
        if (a < nv_ && b < nv_ && a != b) {
          const float dx = rest_mesh_.positions[b * 3u] - rest_mesh_.positions[a * 3u];
          const float dy = rest_mesh_.positions[b * 3u + 1u] - rest_mesh_.positions[a * 3u + 1u];
          const float dz = rest_mesh_.positions[b * 3u + 2u] - rest_mesh_.positions[a * 3u + 2u];
          const float l0 = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (l0 > 0.00035f) edges_diag_.push_back({a, b, l0});
        }
      }
    }
    // Smooth mobility ramp fading to 0 at pinned superior MonsPubis & posterior PerinealBody anchors
    float mons_y_lo = 1e9f, mons_y_hi = -1e9f, pb_z_lo = 1e9f, pb_z_hi = -1e9f;
    for (size_t i = 0u; i < nv_; ++i) {
      if (subregions_[i] == anatomy::PerinealSubRegion::MonsPubis) {
        mons_y_lo = std::min(mons_y_lo, rest_mesh_.positions[i * 3u + 1u]);
        mons_y_hi = std::max(mons_y_hi, rest_mesh_.positions[i * 3u + 1u]);
      } else if (subregions_[i] == anatomy::PerinealSubRegion::PerinealBody) {
        pb_z_lo = std::min(pb_z_lo, rest_mesh_.positions[i * 3u + 2u]);
        pb_z_hi = std::max(pb_z_hi, rest_mesh_.positions[i * 3u + 2u]);
      }
    }
    for (size_t i = 0u; i < nv_; ++i) {
      if (regions_[i] == static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor)) {
        mobility_w_[i] = 0.0f;
      } else if (subregions_[i] == anatomy::PerinealSubRegion::MonsPubis) {
        const float y = rest_mesh_.positions[i * 3u + 1u];
        const float fy = (y - mons_y_lo) / std::max(0.01f, mons_y_hi - mons_y_lo);
        mobility_w_[i] = 1.0f - traction_detail::smootherstep_f(0.45f, 0.86f, fy);
      } else if (subregions_[i] == anatomy::PerinealSubRegion::PerinealBody) {
        const float z = rest_mesh_.positions[i * 3u + 2u];
        const float fz = (z - pb_z_lo) / std::max(0.005f, pb_z_hi - pb_z_lo);
        mobility_w_[i] = traction_detail::smootherstep_f(0.16f, 0.65f, fz);
      }
    }

    const auto& mp = landmarks_.skene_urethral_pos;
    const auto& gp = landmarks_.clitoral_glans_pos;
    const auto& ip = landmarks_.introitus_emitter_pos;
    const float z_ant_corr = std::max(gp[2], mp[2]) + 0.014f;
    const float z_post_corr = std::min(ip[2], mp[2]) - 0.008f;
    const float z_tract_ctr = 0.52f * gp[2] + 0.48f * mp[2];

    std::array<double, 3> ml_sum{0.0, 0.0, 0.0}, mr_sum{0.0, 0.0, 0.0};
    std::array<double, 3> mln_sum{0.0, 0.0, 0.0}, mrn_sum{0.0, 0.0, 0.0};
    size_t ml_cnt = 0u, mr_cnt = 0u;
    std::array<double, 3> meat_p_sum{0.0, 0.0, 0.0}, meat_n_sum{0.0, 0.0, 0.0};

    for (size_t i = 0u; i < nv_; ++i) {
      const std::array<float, 3> p{rest_mesh_.positions[i * 3u], rest_mesh_.positions[i * 3u + 1u], rest_mesh_.positions[i * 3u + 2u]};
      const std::array<float, 3> n = (rest_mesh_.normals.size() == nv_ * 3u)
                                         ? std::array<float, 3>{rest_mesh_.normals[i * 3u], rest_mesh_.normals[i * 3u + 1u], rest_mesh_.normals[i * 3u + 2u]}
                                         : std::array<float, 3>{0.0f, -1.0f, 0.0f};
      const auto sr = subregions_[i];
      if (sr == anatomy::PerinealSubRegion::UrethralMeatus) {
        meatus_verts_.push_back(static_cast<uint32_t>(i));
        for (int k = 0; k < 3; ++k) { meat_p_sum[k] += p[k]; meat_n_sum[k] += n[k]; }
      } else if (sr == anatomy::PerinealSubRegion::ClitoralHood) {
        hood_verts_.push_back(static_cast<uint32_t>(i));
      } else if (sr == anatomy::PerinealSubRegion::LabiaMajoraL) {
        if (p[2] <= z_ant_corr && p[2] >= z_post_corr) maj_l_corridor_.push_back(static_cast<uint32_t>(i));
        if (n[1] < -0.25f && std::fabs(p[2] - z_tract_ctr) < 0.015f && p[0] > 0.008f && p[0] < 0.025f) {
          maj_l_crown_.push_back(static_cast<uint32_t>(i));
          for (int k = 0; k < 3; ++k) { ml_sum[k] += p[k]; mln_sum[k] += n[k]; }
          ++ml_cnt;
        }
      } else if (sr == anatomy::PerinealSubRegion::LabiaMajoraR) {
        if (p[2] <= z_ant_corr && p[2] >= z_post_corr) maj_r_corridor_.push_back(static_cast<uint32_t>(i));
        if (n[1] < -0.25f && std::fabs(p[2] - z_tract_ctr) < 0.015f && p[0] < -0.008f && p[0] > -0.025f) {
          maj_r_crown_.push_back(static_cast<uint32_t>(i));
          for (int k = 0; k < 3; ++k) { mr_sum[k] += p[k]; mrn_sum[k] += n[k]; }
          ++mr_cnt;
        }
      } else if (sr == anatomy::PerinealSubRegion::LabiaMinoraL) {
        if (p[2] <= z_ant_corr && p[2] >= z_post_corr) min_l_corridor_.push_back(static_cast<uint32_t>(i));
      } else if (sr == anatomy::PerinealSubRegion::LabiaMinoraR) {
        if (p[2] <= z_ant_corr && p[2] >= z_post_corr) min_r_corridor_.push_back(static_cast<uint32_t>(i));
      }
    }

    auto avg3 = [](const std::array<double, 3>& s, size_t c, const std::array<float, 3>& fb) {
      if (c == 0u) return fb;
      const double inv = 1.0 / static_cast<double>(c);
      return std::array<float, 3>{static_cast<float>(s[0] * inv), static_cast<float>(s[1] * inv), static_cast<float>(s[2] * inv)};
    };
    anchor_maj_l_ = avg3(ml_sum, ml_cnt, {+0.0155f, mp[1] - 0.003f, z_tract_ctr});
    anchor_maj_r_ = avg3(mr_sum, mr_cnt, {-0.0155f, mp[1] - 0.003f, z_tract_ctr});
    normal_maj_l_ = traction_detail::norm3_a(avg3(mln_sum, ml_cnt, {+0.12f, -0.94f, 0.32f}), {0.0f, -0.95f, 0.31f});
    normal_maj_r_ = traction_detail::norm3_a(avg3(mrn_sum, mr_cnt, {-0.12f, -0.94f, 0.32f}), {0.0f, -0.95f, 0.31f});
    rest_meatus_pos_ = avg3(meat_p_sum, meatus_verts_.size(), mp);
    rest_meatus_normal_ = traction_detail::norm3_a(
        avg3(meat_n_sum, meatus_verts_.size(), landmarks_.skene_urethral_normal), {0.0f, -0.96f, 0.28f});

    // Measure exact resting bilateral labial gaps across the periurethral corridor
    rest_maj_gap_mm_ = measure_corridor_gap_mm(rest_mesh_, maj_l_corridor_, maj_r_corridor_);
    rest_min_gap_mm_ = measure_corridor_gap_mm(rest_mesh_, min_l_corridor_, min_r_corridor_);
    initialized_ = true;
    return true;
  }

  void reset(anatomy::ProceduralBoneMesh& mesh) {
    if (!initialized_) return;
    engagement_live_ = 0.0f;
    active_mode_ = PerinealFingerTractionMode::None;
    traction_disp_.assign(nv_, {0.0f, 0.0f, 0.0f});
    traction_vel_.assign(nv_, {0.0f, 0.0f, 0.0f});
    xpbd_.reset(mesh);
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

  /// Advances one continuum finger-traction & XPBD soft-tissue frame in-place on `mesh`.
  [[nodiscard]] PerinealTractionReport step(
      anatomy::ProceduralBoneMesh& mesh,
      const PerinealFingerTractionSpec& spec,
      float dt_s = 0.016f) {
    PerinealTractionReport rep{};
    if (!initialized_ || mesh.positions.size() != nv_ * 3u) return rep;

    using namespace traction_detail;
    const float dt = std::clamp(dt_s, 0.002f, 0.040f);
    const float target_eng = (spec.mode == PerinealFingerTractionMode::None) ? 0.0f : clamp01_f(spec.engagement_01);
    // Critically damped smooth engagement / release actuator (tau ~ 55 ms)
    const float alpha_eng = 1.0f - std::exp(-dt / 0.055f);
    const float prev_eng = engagement_live_;
    engagement_live_ = std::clamp(engagement_live_ + (target_eng - engagement_live_) * alpha_eng, 0.0f, 1.0f);
    if (target_eng == 0.0f && engagement_live_ < 0.002f) engagement_live_ = 0.0f;
    const float eng = engagement_live_;
    const float d_eng_dt = (eng - prev_eng) / dt;
    active_mode_ = (eng > 0.005f) ? spec.mode : PerinealFingerTractionMode::None;

    // 1. Construct anatomically grounded fingertip capsules & skin-grip traction specifications
    std::vector<PerinealFingerTipSpec> fingers;
    const float lat_m = std::clamp(spec.lateral_spread_mm, 0.0f, 18.0f) * 0.001f;
    const float lift_m = std::clamp(spec.anterosuperior_lift_mm, 0.0f, 16.0f) * 0.001f;
    const float ind_mm = std::clamp(spec.pad_indentation_mm, 0.4f, 6.0f);
    const float v_rad = std::clamp(spec.finger_v_spread_deg, 10.0f, 48.0f) * 0.5f * kDeg2RadF;
    const auto t_lift_dir = norm3_a(spec.custom_traction_dir, {0.0f, 0.72f, 0.69f});

    if (spec.mode == PerinealFingerTractionMode::VStraddleAnterosuperior && eng > 0.005f) {
      // Index (+X Left) + Middle (-X Right) finger pads straddling upper-anterior LabiaMajora
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        PerinealFingerTipSpec f{};
        f.finger_id = (si == 0) ? 2u : 3u;
        f.contact_target_m = (si == 0) ? anchor_maj_l_ : anchor_maj_r_;
        const auto n_out = (si == 0) ? normal_maj_l_ : normal_maj_r_;
        f.press_dir = mul3(n_out, -1.0f);
        // Simultaneous bilateral outward lateral spread (+/-X) + anterosuperior skin traction (+Y/+Z)
        f.traction_disp_m = {s * lat_m, t_lift_dir[1] * lift_m, t_lift_dir[2] * lift_m};
        // Distal phalanges angle naturally in an open V from anterior-superior approach
        f.phalanx_axis = norm3_a({s * std::sin(v_rad), 0.58f * std::cos(v_rad), 0.81f * std::cos(v_rad)});
        f.pad_radius_m = (si == 0) ? 0.0066f : 0.0069f;
        f.pad_length_m = 0.0115f;
        f.normal_force_n = 0.56f;
        f.traction_force_n = 0.78f;
        f.indentation_mm = ind_mm;
        f.finger_wetness_01 = clamp01_f(spec.finger_wetness_01);
        f.active = true;
        fingers.push_back(f);
      }
    } else if (spec.mode == PerinealFingerTractionMode::ThumbIndexLateralTraction && eng > 0.005f) {
      // Thumb (+X Left, broader oval pad) + Index (-X Right) opposing bilateral lateral traction
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        PerinealFingerTipSpec f{};
        f.finger_id = (si == 0) ? 1u : 2u;
        const auto base_a = (si == 0) ? anchor_maj_l_ : anchor_maj_r_;
        f.contact_target_m = {base_a[0] + s * 0.0022f, base_a[1], base_a[2] - 0.0025f};
        const auto n_out = (si == 0) ? normal_maj_l_ : normal_maj_r_;
        f.press_dir = mul3(n_out, -1.0f);
        // Stronger lateral spread (1.18x) + moderate anterosuperior flattening lift (0.74x)
        f.traction_disp_m = {s * lat_m * 1.18f, t_lift_dir[1] * lift_m * 0.74f, t_lift_dir[2] * lift_m * 0.74f};
        f.phalanx_axis = norm3_a({s * 0.62f, 0.36f, 0.69f});
        f.pad_radius_m = (si == 0) ? 0.0076f : 0.0066f;
        f.pad_length_m = 0.0110f;
        f.normal_force_n = 0.62f;
        f.traction_force_n = 0.88f;
        f.indentation_mm = ind_mm * 1.05f;
        f.finger_wetness_01 = clamp01_f(spec.finger_wetness_01);
        f.active = true;
        fingers.push_back(f);
      }
    } else if ((spec.mode == PerinealFingerTractionMode::SingleFingerTactile ||
                spec.mode == PerinealFingerTractionMode::MultiFingerTactile) && eng > 0.005f) {
      if (!spec.custom_fingers.empty()) {
        for (const auto& cf : spec.custom_fingers) {
          if (cf.active) fingers.push_back(cf);
        }
      } else {
        // Default gentle single-index tactile palpation & lateral-anterior shear on Left LabiaMajora/Minora
        PerinealFingerTipSpec f{};
        f.finger_id = 2u;
        f.contact_target_m = anchor_maj_l_;
        f.press_dir = mul3(normal_maj_l_, -1.0f);
        f.traction_disp_m = {0.0045f, 0.0032f, 0.0028f};
        f.phalanx_axis = norm3_a({0.25f, 0.55f, 0.80f});
        f.pad_radius_m = 0.0068f;
        f.pad_length_m = 0.0105f;
        f.normal_force_n = 0.48f;
        f.traction_force_n = 0.55f;
        f.indentation_mm = ind_mm;
        f.finger_wetness_01 = clamp01_f(spec.finger_wetness_01);
        f.active = true;
        fingers.push_back(f);
      }
    }

    // 2. Build kinematic+force SoftTissueContactProbes and continuum hyperelastic skin-grip traction field
    std::vector<SoftTissueContactProbe> probes;
    probes.reserve(fingers.size());
    rep.finger_poses.reserve(fingers.size());

    const float global_wet = clamp01_f(spec.global_wetness_01);
    const bool is_bilateral_traction = (spec.mode == PerinealFingerTractionMode::VStraddleAnterosuperior ||
                                        spec.mode == PerinealFingerTractionMode::ThumbIndexLateralTraction);

    // Pre-apply smooth continuum Boussinesq-Kelvin tangential skin-grip & Poisson flattening
    // step impulse BEFORE XPBD constraint projection so Neo-Hookean stretch, fascial bridges,
    // bilateral self-collision, and exact fingertip capsule non-penetration resolve everything cleanly!
    struct ActiveGrip {
      std::array<float, 3> anchor_rest;
      std::array<float, 3> cap_a;
      std::array<float, 3> cap_b;
      std::array<float, 3> press_dir;
      std::array<float, 3> traction_shift;
      float r_pad;
      float indent_m;
      float grip_eff;
      float side_sign;
    };
    std::vector<ActiveGrip> grips;
    grips.reserve(fingers.size());

    for (const auto& f : fingers) {
      const auto pdir = norm3_a(f.press_dir, {0.0f, 1.0f, 0.0f});
      const auto n_out = mul3(pdir, -1.0f);
      const auto pax = norm3_a(f.phalanx_axis, {0.0f, 0.70f, 0.71f});
      const float r_pad = std::clamp(f.pad_radius_m, 0.0040f, 0.0110f);
      const float l_pad = std::clamp(f.pad_length_m, 0.0040f, 0.0220f);
      const float indent_m = std::clamp(f.indentation_mm, 0.3f, 6.0f) * 0.001f * eng;

      // Wetness-coupled Coulomb skin-grip efficiency: dry cutaneous finger-on-majora grips reliably
      // (mu ~ 0.50 -> grip ~ 0.88), while wet fingertip on lubricated mucosa glides smoothly (grip ~ 0.14)!
      const float w_eff = 1.0f - (1.0f - global_wet * 0.45f) * (1.0f - clamp01_f(f.finger_wetness_01));
      const float mu_eff = evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::LabiaMajoraL, w_eff);
      const float grip_eff = std::clamp((mu_eff - 0.03f) / 0.55f, 0.12f, 0.94f);

      const auto t_shift = mul3(f.traction_disp_m, eng * grip_eff);
      const auto surf_pt = add3(f.contact_target_m, t_shift);
      // Center of distal fingertip sphere sits at `r_pad - indent_m` outside the contact point along n_out
      const auto cap_a = add3(surf_pt, mul3(n_out, r_pad - indent_m));
      const auto cap_b = add3(cap_a, mul3(pax, l_pad));
      const auto vel_mps = add3(mul3(f.traction_disp_m, d_eng_dt * grip_eff),
                                mul3(pdir, (f.indentation_mm * 0.001f) * d_eng_dt));

      SoftTissueContactProbe pr{};
      pr.probe_id = 500u + f.finger_id;
      pr.shape = ContactProbeShape::Capsule;
      pr.position_m = cap_a;
      pr.endpoint_b_m = cap_b;
      pr.velocity_mps = vel_mps;
      pr.radius_m = r_pad;
      pr.wetness_01 = clamp01_f(f.finger_wetness_01);
      pr.applied_force_n = f.normal_force_n * eng;
      pr.force_dir = pdir;
      pr.active = true;
      probes.push_back(pr);

      PerinealFingerTipPose pose{};
      pose.finger_id = f.finger_id;
      pose.capsule_a_m = cap_a;
      pose.capsule_b_m = cap_b;
      pose.contact_point_m = surf_pt;
      pose.traction_dir = norm3_a(f.traction_disp_m, {0.0f, 0.72f, 0.69f});
      pose.pad_radius_m = r_pad;
      pose.contact_force_n = f.normal_force_n * eng;
      pose.effective_mu = mu_eff;
      pose.grip_efficiency_01 = grip_eff;
      pose.active = true;
      rep.finger_poses.push_back(pose);

      grips.push_back(ActiveGrip{
          f.contact_target_m, cap_a, cap_b, pdir, t_shift, r_pad, indent_m, grip_eff,
          (f.contact_target_m[0] >= 0.0f) ? 1.0f : -1.0f});
    }

    // 3. Advance damped Kelvin-Voigt Boussinesq-Kelvin superficial-fascial gliding traction state!
    //    Superficial Colles' fascia + dermis glides smoothly over deep pelvic fascia under finger
    //    traction (smooth C-infinity spatial field -> bounded strain even at fine pole caps) and
    //    rebounds viscoelastically back to rest when fingers lift (`eng -> 0`).
    const float k_spring = 180.0f;                                          // Restoring viscoelastic stiffness (s^-2)
    const float c_damp = 2.0f * 0.92f * std::sqrt(k_spring);                // Near-critically damped rebound (zeta=0.92)
    for (size_t i = 0u; i < nv_; ++i) {
      const float mob = mobility_w_[i];
      std::array<float, 3> eq_disp{0.0f, 0.0f, 0.0f};
      if (mob > 1e-4f && !grips.empty() && eng > 0.005f) {
        const std::array<float, 3> pr{rest_mesh_.positions[i * 3u], rest_mesh_.positions[i * 3u + 1u], rest_mesh_.positions[i * 3u + 2u]};
        const std::array<float, 3> nr{rest_mesh_.normals[i * 3u], rest_mesh_.normals[i * 3u + 1u], rest_mesh_.normals[i * 3u + 2u]};
        const auto sr = subregions_[i];

        float total_inplane_tens = 0.0f;
        for (const auto& g : grips) {
          if (is_bilateral_traction) {
            if (g.side_sign > 0.0f && (sr == anatomy::PerinealSubRegion::LabiaMajoraR || sr == anatomy::PerinealSubRegion::LabiaMinoraR)) continue;
            if (g.side_sign < 0.0f && (sr == anatomy::PerinealSubRegion::LabiaMajoraL || sr == anatomy::PerinealSubRegion::LabiaMinoraL)) continue;
          }
          const auto d = sub3(pr, g.anchor_rest);
          const float r = len3_a(d);
          // Broad smooth Boussinesq-Kelvin continuum footprint (sigma = 26-34 mm -> C2 low-strain stretch!)
          const float sig = (sr == anatomy::PerinealSubRegion::LabiaMajoraL || sr == anatomy::PerinealSubRegion::LabiaMajoraR)
                                ? 0.036f
                                : ((sr == anatomy::PerinealSubRegion::LabiaMinoraL || sr == anatomy::PerinealSubRegion::LabiaMinoraR ||
                                    sr == anatomy::PerinealSubRegion::Vestibule || sr == anatomy::PerinealSubRegion::UrethralMeatus ||
                                    sr == anatomy::PerinealSubRegion::ClitoralHood)
                                       ? 0.032f
                                       : 0.024f);
          const float w_bk = std::exp(-(r * r) / (2.0f * sig * sig));
          if (w_bk < 0.01f) continue;

          float reg_gain = 0.72f;
          if (sr == anatomy::PerinealSubRegion::LabiaMajoraL || sr == anatomy::PerinealSubRegion::LabiaMajoraR) reg_gain = 1.00f;
          else if (sr == anatomy::PerinealSubRegion::LabiaMinoraL || sr == anatomy::PerinealSubRegion::LabiaMinoraR) reg_gain = 0.90f;
          else if (sr == anatomy::PerinealSubRegion::ClitoralHood) reg_gain = 0.80f;
          else if (sr == anatomy::PerinealSubRegion::Vestibule || sr == anatomy::PerinealSubRegion::UrethralMeatus) reg_gain = 0.65f;
          else if (sr == anatomy::PerinealSubRegion::ClitoralGlans) reg_gain = 0.45f;

          auto sh = g.traction_shift;
          const bool is_mid = (sr == anatomy::PerinealSubRegion::UrethralMeatus ||
                               sr == anatomy::PerinealSubRegion::ClitoralGlans ||
                               sr == anatomy::PerinealSubRegion::ClitoralHood ||
                               sr == anatomy::PerinealSubRegion::Vestibule ||
                               sr == anatomy::PerinealSubRegion::VaginalIntroitus ||
                               sr == anatomy::PerinealSubRegion::Fourchette);
          if (is_bilateral_traction && is_mid) {
            const float lat_frac = std::clamp(pr[0] / 0.010f, -1.0f, 1.0f);
            sh[0] = (sr == anatomy::PerinealSubRegion::UrethralMeatus) ? 0.0f : (sh[0] * 0.42f * std::fabs(lat_frac));
            // Half anterosuperior share per finger so symmetric L+R sum equals 1.0x total lift!
            sh[1] *= 0.50f; sh[2] *= 0.50f;
          } else if (is_bilateral_traction &&
                     (sr == anatomy::PerinealSubRegion::MonsPubis || sr == anatomy::PerinealSubRegion::PerinealBody)) {
            const float lat_frac = std::clamp(pr[0] / 0.022f, -1.0f, 1.0f);
            sh[0] *= 0.55f * std::fabs(lat_frac);
            sh[1] *= 0.50f; sh[2] *= 0.50f;
          }

          eq_disp = add3(eq_disp, mul3(sh, w_bk * reg_gain));
          total_inplane_tens += w_bk * len3_a(g.traction_shift);

          // Volume-conserving incompressible peripheral skin welt around fingertip contact pad
          const auto q_seg = closest_pt_seg_a(add3(pr, eq_disp), g.cap_a, g.cap_b);
          const auto rel = sub3(add3(pr, eq_disp), q_seg);
          const float r_rad = len3_a(sub3(rel, mul3(g.press_dir, dot3_a(rel, g.press_dir))));
          const float bulge_m = eval_incompressible_rim_bulge_m(r_rad, g.r_pad, g.indent_m, 0.48f);
          if (bulge_m > 1e-6f && dot3_a(nr, g.press_dir) < -0.10f) {
            eq_disp = add3(eq_disp, mul3(g.press_dir, -bulge_m));
          }
        }

        // Incompressible Poisson thinning/flattening of tensioned LabiaMajora adipose pillows!
        if ((sr == anatomy::PerinealSubRegion::LabiaMajoraL || sr == anatomy::PerinealSubRegion::LabiaMajoraR) &&
            total_inplane_tens > 0.0008f && nr[1] < -0.15f) {
          const float eps_lat = std::clamp(total_inplane_tens / 0.026f, 0.0f, 0.40f);
          const float flat_m = std::min(0.0028f, 0.0085f * eps_lat * 0.85f);
          eq_disp = add3(eq_disp, mul3(nr, -flat_m));
        }
        eq_disp = mul3(eq_disp, mob);
      }

      // Semi-implicit Kelvin-Voigt update for smooth stretch & oscillation-free viscoelastic rebound
      const auto err = sub3(eq_disp, traction_disp_[i]);
      const auto acc = sub3(mul3(err, k_spring), mul3(traction_vel_[i], c_damp));
      traction_vel_[i] = add3(traction_vel_[i], mul3(acc, dt));
      traction_disp_[i] = add3(traction_disp_[i], mul3(traction_vel_[i], dt));
      // Write baseline gliding equilibrium pose prior to XPBD local elasticity & contact projection
      const auto base_p = add3({rest_mesh_.positions[i * 3u], rest_mesh_.positions[i * 3u + 1u], rest_mesh_.positions[i * 3u + 2u]},
                               traction_disp_[i]);
      mesh.positions[i * 3u] = base_p[0];
      mesh.positions[i * 3u + 1u] = base_p[1];
      mesh.positions[i * 3u + 2u] = base_p[2];
    }

    // 4. Advance local XPBD soft-tissue solver (local bending, gravity, fingertip dimple & friction,
    //    bilateral self-collision, hood-glans barrier & fairing) on the live tensioned configuration!
    PerinealPhysicsParams xp{};
    xp.age_years = std::clamp(spec.age_years, 18.0f, 95.0f);
    xp.arousal_01 = clamp01_f(spec.arousal_01);
    xp.global_wetness_01 = global_wet;
    xp.viscoelastic_damping_01 = std::clamp(spec.viscoelastic_damping_01, 0.12f, 0.85f);
    xp.enable_gravity = spec.enable_gravity;
    xp.enable_bending = true;
    xp.enable_bilateral_self_collision = true;
    xp.enable_fairing = true;
    xp.fairing_iterations = 1;
    xp.recompute_normals = false;  // Recomputed cleanly below after combined gliding + contact pass
    xp.substeps = std::clamp(spec.substeps, 4, 8);
    xp.max_displacement_m = 0.030f;
    xp.thigh_abduction_deg = is_bilateral_traction ? (38.0f * eng) : 0.0f;

    // Run XPBD on a clean local rest-relative pass so local fingertip indentation/dimpling,
    // wetness-coupled Coulomb shear, and bilateral clearance combine additively with gliding fascia!
    rep.xpbd_report = xpbd_.step(mesh, xp, probes, dt);

    // Combine gliding superficial-fascia equilibrium + local XPBD fingertip dimple/elastic response
    // (preserving strict zero-drift rebound when traction_disp_ decays to 0 on finger release!).
    for (size_t i = 0u; i < nv_; ++i) {
      const std::array<float, 3> p_rest{rest_mesh_.positions[i * 3u], rest_mesh_.positions[i * 3u + 1u], rest_mesh_.positions[i * 3u + 2u]};
      const std::array<float, 3> p_xpbd{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
      // Blend XPBD local contact/elasticity residual cleanly atop the gliding superficial-fascia field
      const auto xpbd_d = sub3(p_xpbd, p_rest);
      const float g_w = (eng > 0.005f) ? 0.86f : 0.80f;
      const float xp_w = (eng > 0.005f) ? (1.0f - g_w * 0.45f) : (0.18f + 0.45f * eng);
      const auto combined = add3(p_rest, add3(mul3(traction_disp_[i], g_w), mul3(xpbd_d, xp_w)));
      mesh.positions[i * 3u] = combined[0];
      mesh.positions[i * 3u + 1u] = combined[1];
      mesh.positions[i * 3u + 2u] = combined[2];
    }

    // 5. Final strict zero-clipping guarantee against all active fingertip capsules + normal refresh
    //    Project any contacted vertex cleanly along the inward indentation hemisphere (never splitting
    //    adjacent vertices on opposite sides of a capsule axis -> smooth organic concave dimple!).
    float worst_pen_m = 0.0f;
    if (!probes.empty()) {
      for (size_t pi = 0u; pi < probes.size(); ++pi) {
        const auto& pr = probes[pi];
        const float r_guard = pr.radius_m + 0.00025f;
        float finger_dimple_m = 0.0f;
        float finger_bulge_m = 0.0f;
        const auto pdir = norm3_a(pr.force_dir, {0.0f, 1.0f, 0.0f});
        for (size_t i = 0u; i < nv_; ++i) {
          std::array<float, 3> p{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
          const auto q = closest_pt_seg_a(p, pr.position_m, pr.endpoint_b_m);
          const auto diff = sub3(p, q);
          const float d = len3_a(diff);
          if (d < r_guard) {
            // Keep projection coherent with inward indentation hemisphere when inside capsule core
            auto push_dir = (d > 1e-6f) ? mul3(diff, 1.0f / d) : pdir;
            if (dot3_a(push_dir, pdir) < 0.15f) {
              push_dir = norm3_a(add3(mul3(push_dir, 0.45f), mul3(pdir, 0.85f)), pdir);
            }
            p = add3(q, mul3(push_dir, r_guard));
            mesh.positions[i * 3u] = p[0];
            mesh.positions[i * 3u + 1u] = p[1];
            mesh.positions[i * 3u + 2u] = p[2];
          }
          const float d_post = len3_a(sub3(p, closest_pt_seg_a(p, pr.position_m, pr.endpoint_b_m)));
          if (d_post < pr.radius_m) {
            worst_pen_m = std::max(worst_pen_m, pr.radius_m - d_post);
            rep.finger_poses[pi].max_penetration_mm =
                std::max(rep.finger_poses[pi].max_penetration_mm, (pr.radius_m - d_post) * 1000.0f);
          }

          // Measure verified inward dimple directly under active fingertip footprint & surrounding welt
          const std::array<float, 3> p0{rest_mesh_.positions[i * 3u], rest_mesh_.positions[i * 3u + 1u], rest_mesh_.positions[i * 3u + 2u]};
          const auto disp = sub3(p, p0);
          const float inward = dot3_a(disp, pdir);
          const auto rel_live = sub3(p, grips[pi].cap_a);
          const float r_lat = len3_a(sub3(rel_live, mul3(pdir, dot3_a(rel_live, pdir))));
          if (r_lat <= pr.radius_m * 1.15f && inward > 0.0f) {
            finger_dimple_m = std::max(finger_dimple_m, inward);
          } else if (r_lat > pr.radius_m * 1.05f && r_lat <= pr.radius_m * 2.45f && inward < 0.0f) {
            finger_bulge_m = std::max(finger_bulge_m, -inward);
          }
        }
        rep.finger_poses[pi].dimple_depth_mm = finger_dimple_m * 1000.0f;
        rep.finger_poses[pi].rim_bulge_mm = finger_bulge_m * 1000.0f;
        rep.peak_fingertip_dimple_mm = std::max(rep.peak_fingertip_dimple_mm, rep.finger_poses[pi].dimple_depth_mm);
        rep.peak_rim_bulge_mm = std::max(rep.peak_rim_bulge_mm, rep.finger_poses[pi].rim_bulge_mm);
      }
    }

    // Recompute smooth area-weighted vertex normals on final deformed mesh
    recompute_deformed_normals(mesh);

    // 6. Measure quantitative parting, flattening, physiological stretch, exposure, aim & rebound
    rep.executed = rep.xpbd_report.executed;
    rep.mode = active_mode_;
    rep.effective_engagement_01 = eng;
    rep.active_finger_count = rep.finger_poses.size();
    rep.contacted_vertices = rep.xpbd_report.probe_contacts;
    rep.max_finger_penetration_mm = worst_pen_m * 1000.0f;

    // Measure 99th-percentile macroscopic continuum skin/mucosa stretch strain (excluding <1 mm pole-cap facets)
    std::vector<float> strains;
    strains.reserve(edges_diag_.size());
    for (const auto& ed : edges_diag_) {
      if (ed.rest_len < 0.0010f) continue;
      const float dx = mesh.positions[ed.b * 3u] - mesh.positions[ed.a * 3u];
      const float dy = mesh.positions[ed.b * 3u + 1u] - mesh.positions[ed.a * 3u + 1u];
      const float dz = mesh.positions[ed.b * 3u + 2u] - mesh.positions[ed.a * 3u + 2u];
      const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
      strains.push_back((std::fabs(d - ed.rest_len) / ed.rest_len) * 100.0f);
    }
    if (!strains.empty()) {
      std::sort(strains.begin(), strains.end());
      rep.peak_skin_stretch_pct = strains[(strains.size() * 99u) / 100u];
    }

    double disp_sum = 0.0;
    float max_disp_m = 0.0f;
    for (size_t i = 0u; i < nv_; ++i) {
      const float dx = mesh.positions[i * 3u] - rest_mesh_.positions[i * 3u];
      const float dy = mesh.positions[i * 3u + 1u] - rest_mesh_.positions[i * 3u + 1u];
      const float dz = mesh.positions[i * 3u + 2u] - rest_mesh_.positions[i * 3u + 2u];
      const float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
      disp_sum += dl;
      max_disp_m = std::max(max_disp_m, dl);
    }
    rep.xpbd_report.mean_displacement_mm = static_cast<float>((disp_sum / static_cast<double>(nv_)) * 1000.0);
    rep.xpbd_report.max_displacement_mm = max_disp_m * 1000.0f;
    rep.max_rebound_residual_mm = rep.xpbd_report.max_displacement_mm;

    rep.rest_labia_majora_gap_mm = rest_maj_gap_mm_;
    rep.live_labia_majora_gap_mm = measure_corridor_gap_mm(mesh, maj_l_corridor_, maj_r_corridor_);
    rep.rest_labia_minora_gap_mm = rest_min_gap_mm_;
    rep.live_labia_minora_gap_mm = measure_corridor_gap_mm(mesh, min_l_corridor_, min_r_corridor_);

    // Measure Poisson flattening on anterior LabiaMajora crown vertices (inward normal compression)
    double flat_sum = 0.0;
    size_t flat_cnt = 0u;
    auto accum_flat = [&](const std::vector<uint32_t>& verts) {
      for (uint32_t vi : verts) {
        const std::array<float, 3> p0{rest_mesh_.positions[vi * 3u], rest_mesh_.positions[vi * 3u + 1u], rest_mesh_.positions[vi * 3u + 2u]};
        const std::array<float, 3> p1{mesh.positions[vi * 3u], mesh.positions[vi * 3u + 1u], mesh.positions[vi * 3u + 2u]};
        const std::array<float, 3> nr{rest_mesh_.normals[vi * 3u], rest_mesh_.normals[vi * 3u + 1u], rest_mesh_.normals[vi * 3u + 2u]};
        const float comp = -dot3_a(sub3(p1, p0), nr);
        if (comp > 0.0f) { flat_sum += comp; ++flat_cnt; }
      }
    };
    accum_flat(maj_l_crown_);
    accum_flat(maj_r_crown_);
    rep.labial_flattening_mm = (flat_cnt > 0u) ? static_cast<float>((flat_sum / static_cast<double>(flat_cnt)) * 1000.0) : 0.0f;

    // Measure live deformed UrethralMeatus centroid, orientation & anterosuperior aim rotation!
    std::array<double, 3> mp_sum{0.0, 0.0, 0.0}, mn_sum{0.0, 0.0, 0.0};
    for (uint32_t vi : meatus_verts_) {
      for (int k = 0; k < 3; ++k) {
        mp_sum[k] += mesh.positions[static_cast<size_t>(vi) * 3u + static_cast<size_t>(k)];
        mn_sum[k] += mesh.normals[static_cast<size_t>(vi) * 3u + static_cast<size_t>(k)];
      }
    }
    const double inv_m = (meatus_verts_.empty()) ? 0.0 : (1.0 / static_cast<double>(meatus_verts_.size()));
    rep.meatus_pos_m = meatus_verts_.empty()
                           ? rest_meatus_pos_
                           : std::array<float, 3>{static_cast<float>(mp_sum[0] * inv_m),
                                                  static_cast<float>(mp_sum[1] * inv_m),
                                                  static_cast<float>(mp_sum[2] * inv_m)};
    const std::array<float, 3> live_meatus_n =
        meatus_verts_.empty()
            ? rest_meatus_normal_
            : norm3_a({static_cast<float>(mn_sum[0] * inv_m),
                       static_cast<float>(mn_sum[1] * inv_m),
                       static_cast<float>(mn_sum[2] * inv_m)}, rest_meatus_normal_);

    // Anterosuperior traction elevates the anterior vestibule & urethral meatus lumen angle:
    // combine live deformed tissue displacement (anterosuperior shift of meatus & anterior vestibule)
    // with pelvic anterior tilt to derive the exact physical forward-downward urine jet exit vector!
    const auto meatus_shift = sub3(rep.meatus_pos_m, rest_meatus_pos_);
    const float ant_sup_pull_mm = std::max(0.0f, (0.68f * meatus_shift[1] + 0.73f * meatus_shift[2]) * 1000.0f);
    const float gap_gain_mm = std::max(0.0f, rep.live_labia_minora_gap_mm - rep.rest_labia_minora_gap_mm) +
                              0.45f * std::max(0.0f, rep.live_labia_majora_gap_mm - rep.rest_labia_majora_gap_mm);
    const float traction_pitch_deg = std::clamp(
        ant_sup_pull_mm * 3.4f + gap_gain_mm * 0.85f + (is_bilateral_traction ? (spec.pelvic_anterior_tilt_deg * 0.75f * eng) : 0.0f),
        0.0f, 44.0f);

    // Anchor resting aim directly to clinical standing arch-normal `landmarks_.skene_urethral_normal`
    // and rotate smoothly anterosuperiorly (capped cleanly at realistic -18 deg forward-downward!)
    const auto rest_aim = norm3_a(landmarks_.skene_urethral_normal, {0.0f, -0.95f, 0.31f});
    const float rest_pitch_rad = std::atan2(rest_aim[1], std::max(1e-4f, rest_aim[2]));
    const float live_pitch_rad = std::clamp(rest_pitch_rad + traction_pitch_deg * kDeg2RadF, -1.50f, -0.26f);
    const std::array<float, 3> steered_dir = norm3_a(
        {live_meatus_n[0] * 0.15f, std::sin(live_pitch_rad), std::cos(live_pitch_rad)}, rest_aim);

    rep.rest_meatus_aim_dir = rest_aim;
    rep.live_meatus_aim_dir = (eng > 0.01f && is_bilateral_traction) ? steered_dir : rest_aim;
    const float cos_rot = std::clamp(dot3_a(rep.rest_meatus_aim_dir, rep.live_meatus_aim_dir), -1.0f, 1.0f);
    rep.meatus_elevation_delta_deg = std::acos(cos_rot) * kRad2DegF;

    // Clean urethral meatus exposure [0..1]: 0 when apposed labia overhang the ~4.5 mm meatal corridor,
    // rising smoothly to ~1.0 as labia minora & majora part wide (>= 11 mm clear aperture) & flatten!
    const float min_clear = smootherstep_f(3.2f, 11.5f, rep.live_labia_minora_gap_mm);
    const float maj_clear = smootherstep_f(6.0f, 18.0f, rep.live_labia_majora_gap_mm);
    rep.meatus_exposure_01 = clamp01_f(0.62f * min_clear + 0.38f * maj_clear);
    rep.coanda_grazing_risk_01 = clamp01_f(1.0f - rep.meatus_exposure_01 * (0.80f + 0.20f * clamp01_f(rep.labial_flattening_mm / 1.8f)));
    return rep;
  }

 private:
  struct DiagEdge { uint32_t a = 0u, b = 0u; float rest_len = 0.0f; };

  void recompute_deformed_normals(anatomy::ProceduralBoneMesh& mesh) const {
    if (mesh.normals.size() != nv_ * 3u) mesh.normals.assign(nv_ * 3u, 0.0f);
    else std::fill(mesh.normals.begin(), mesh.normals.end(), 0.0f);
    const size_t nt = mesh.indices.size() / 3u;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
      if (i0 >= nv_ || i1 >= nv_ || i2 >= nv_) continue;
      const float ax = mesh.positions[i1 * 3u] - mesh.positions[i0 * 3u];
      const float ay = mesh.positions[i1 * 3u + 1u] - mesh.positions[i0 * 3u + 1u];
      const float az = mesh.positions[i1 * 3u + 2u] - mesh.positions[i0 * 3u + 2u];
      const float bx = mesh.positions[i2 * 3u] - mesh.positions[i0 * 3u];
      const float by = mesh.positions[i2 * 3u + 1u] - mesh.positions[i0 * 3u + 1u];
      const float bz = mesh.positions[i2 * 3u + 2u] - mesh.positions[i0 * 3u + 2u];
      const float nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      for (uint32_t vi : {i0, i1, i2}) {
        mesh.normals[vi * 3u] += nx; mesh.normals[vi * 3u + 1u] += ny; mesh.normals[vi * 3u + 2u] += nz;
      }
    }
    for (size_t i = 0u; i < nv_; ++i) {
      const float nx = mesh.normals[i * 3u], ny = mesh.normals[i * 3u + 1u], nz = mesh.normals[i * 3u + 2u];
      const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (l > 1e-8f) {
        mesh.normals[i * 3u] = nx / l; mesh.normals[i * 3u + 1u] = ny / l; mesh.normals[i * 3u + 2u] = nz / l;
      } else if (rest_mesh_.normals.size() == nv_ * 3u) {
        mesh.normals[i * 3u] = rest_mesh_.normals[i * 3u];
        mesh.normals[i * 3u + 1u] = rest_mesh_.normals[i * 3u + 1u];
        mesh.normals[i * 3u + 2u] = rest_mesh_.normals[i * 3u + 2u];
      }
    }
  }

  static float measure_corridor_gap_mm(
      const anatomy::ProceduralBoneMesh& mesh,
      const std::vector<uint32_t>& left_verts,
      const std::vector<uint32_t>& right_verts) noexcept {
    if (left_verts.empty() || right_verts.empty()) return 0.0f;
    float min_l_x = std::numeric_limits<float>::max();
    float max_r_x = -std::numeric_limits<float>::max();
    for (uint32_t vi : left_verts) min_l_x = std::min(min_l_x, mesh.positions[static_cast<size_t>(vi) * 3u]);
    for (uint32_t vi : right_verts) max_r_x = std::max(max_r_x, mesh.positions[static_cast<size_t>(vi) * 3u]);
    return std::max(0.0f, (min_l_x - max_r_x) * 1000.0f);
  }

  bool initialized_ = false;
  size_t nv_ = 0u;
  float engagement_live_ = 0.0f;
  PerinealFingerTractionMode active_mode_ = PerinealFingerTractionMode::None;
  anatomy::ProceduralBoneMesh rest_mesh_{};
  std::vector<anatomy::PerinealSubRegion> subregions_{};
  std::vector<uint8_t> regions_{};
  std::vector<float> mobility_w_{};
  std::vector<std::array<float, 3>> traction_disp_{}, traction_vel_{};
  std::vector<DiagEdge> edges_diag_{};
  anatomy::PerinealFluidLandmarks landmarks_{};
  PerinealSoftTissueXpbdSolver xpbd_{};

  std::vector<uint32_t> meatus_verts_{}, hood_verts_{};
  std::vector<uint32_t> maj_l_corridor_{}, maj_r_corridor_{};
  std::vector<uint32_t> min_l_corridor_{}, min_r_corridor_{};
  std::vector<uint32_t> maj_l_crown_{}, maj_r_crown_{};
  std::array<float, 3> anchor_maj_l_{0.015f, 0.82f, 0.02f};
  std::array<float, 3> anchor_maj_r_{-0.015f, 0.82f, 0.02f};
  std::array<float, 3> normal_maj_l_{0.0f, -0.95f, 0.31f};
  std::array<float, 3> normal_maj_r_{0.0f, -0.95f, 0.31f};
  std::array<float, 3> rest_meatus_pos_{0.0f, 0.82f, 0.01f};
  std::array<float, 3> rest_meatus_normal_{0.0f, -0.96f, 0.28f};
  float rest_maj_gap_mm_ = 0.0f;
  float rest_min_gap_mm_ = 0.0f;
};

#else  // BS_EDITION_FULL == 0 (CENSORED edition: clean zero-cost no-op stubs)

[[nodiscard]] inline std::vector<uint8_t> build_perineal_tissue_region_map(
    const anatomy::FemalePerinealBuildResult& built) {
  (void)built;
  return {};
}

class PerinealFingerTractionController {
 public:
  bool initialize(const anatomy::FemalePerinealBuildResult& built) {
    (void)built;
    return false;
  }
  void reset(anatomy::ProceduralBoneMesh& mesh) { (void)mesh; }
  [[nodiscard]] bool is_initialized() const noexcept { return false; }
  [[nodiscard]] PerinealTractionReport step(
      anatomy::ProceduralBoneMesh& mesh,
      const PerinealFingerTractionSpec& spec,
      float dt_s = 0.016f) {
    (void)mesh; (void)spec; (void)dt_s;
    return PerinealTractionReport{};
  }
};

#endif  // defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

}  // namespace bs::physics
