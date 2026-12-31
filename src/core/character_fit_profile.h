// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified Photo-to-Model Character Fit Profile Schema & C2 Wendland RBF Evaluator
 * (`bs_core`, C++26, strictly adults 18.0-95.0 years).
 *
 * Bridges offline multi-backend character estimation (`tools/photo_to_model`:
 * algorithmic CV, VLM semantic extraction, and 3D monocular/photogrammetry mesh fitting)
 * into Body Simulator's deterministic C++26 engine primitives:
 *   - `bs::BodyGenome` (`src/core/body_params.h`)
 *   - `bs::HumanGenotype` & `bs::HumanSnpPanel` (`src/core/human_genotype.h`)
 *   - 20-axis craniofacial identity (`FacialIdentityEstimate` <-> `FacialIdentityParams`)
 *   - Hair, iris, skin & grooming controls (`AppearanceControlsSpec`)
 *   - Compact C2 Wendland RBF surface residual fields (`SurfaceResidualField`) compatible
 *     with `CleanSlateRbfAnchor4D` and `adapt_internal_anatomy_to_skin_shell()`
 *     (0.000 mm outer-skin drift while internal SAT, muscles, and viscera adapt smoothly).
 *
 * All profiles strictly enforce adult-only invariants (`age_years in [18.0, 95.0]`) and
 * active compile-time edition clothing rules across both FULL and CENSORED builds.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/appearance_controls.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "core/invariants.h"

namespace bs {

inline constexpr uint32_t kCharacterFitProfileSchemaVersion = 1u;
inline constexpr size_t kMaxHeadRbfAnchors = 256u;
inline constexpr size_t kMaxBodyRbfAnchors = 512u;

/// Bitmask of estimation backends that contributed to a CharacterFitProfile.
enum class FitBackendMask : uint8_t {
  None = 0u,
  AlgorithmicCV = 1u << 0u,
  VLM = 1u << 1u,
  Mesh3D = 1u << 2u,
};

[[nodiscard]] constexpr FitBackendMask operator|(FitBackendMask a, FitBackendMask b) noexcept {
  return static_cast<FitBackendMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

[[nodiscard]] constexpr FitBackendMask operator&(FitBackendMask a, FitBackendMask b) noexcept {
  return static_cast<FitBackendMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

[[nodiscard]] constexpr bool has_fit_backend(FitBackendMask mask, FitBackendMask flag) noexcept {
  return static_cast<uint8_t>(mask & flag) != 0u;
}

/// Adult body-hair grooming presentation style (evaluated strictly on adults 18-95y).
enum class BodyHairStylePreset : uint8_t {
  NaturalAdult = 0u,
  Trimmed = 1u,
  Sparse = 2u,
  ShavedSmooth = 3u,
};

/// Anatomical region tag for sparse C2 RBF surface residual anchors.
enum class ResidualRegionKind : uint8_t {
  HeadFace = 0u,
  Trunk = 1u,
  UpperLimb = 2u,
  LowerLimb = 3u,
};

/// 20 orthogonal craniofacial identity axes mirroring `bs::anatomy::FacialIdentityParams`.
/// All values are dimensionless offsets in [-1.0, +1.0], except `epicanthus_fold` in [0.0, 1.0].
struct FacialIdentityEstimate {
  float face_width = 0.0f;
  float face_length = 0.0f;
  float jaw_width = 0.0f;
  float jaw_angle = 0.0f;
  float chin_projection = 0.0f;
  float cheekbone_height = 0.0f;
  float cheekbone_width = 0.0f;
  float brow_ridge = 0.0f;
  float eye_size = 0.0f;
  float eye_tilt = 0.0f;
  float eye_depth = 0.0f;
  float epicanthus_fold = 0.0f;
  float nose_bridge_height = 0.0f;
  float nose_width = 0.0f;
  float nose_length = 0.0f;
  float nose_tip_tilt = 0.0f;
  float upper_lip_fullness = 0.0f;
  float lower_lip_fullness = 0.0f;
  float mouth_width = 0.0f;
  float ear_projection = 0.0f;
};

/// Unified photo-fitted appearance, pigmentation, hair, iris, ear, and nasal controls.
/// Maps cleanly onto `bs::AppearanceControlsSpec` (`src/core/appearance_controls.h`) via
/// `apply_fit_profile_to_appearance_controls()`.
struct FitAppearanceEstimate {
  // Hair morphology and color
  std::string hairstyle_slug = "auto";
  HairCurlClass hair_curl = HairCurlClass::Type1B;
  float hair_eumelanin_01 = 0.28f;                  // [0.02, 0.98]
  float hair_pheomelanin_01 = 0.14f;                // [0.00, 0.95]
  float hair_graying_01 = 0.0f;                     // [0.00, 1.00]
  std::array<float, 3> hair_root_rgb_srgb{0.38f, 0.29f, 0.18f};
  std::array<float, 3> hair_tip_rgb_srgb{0.46f, 0.36f, 0.23f};
  float hair_root_to_tip_lightness_delta = 0.0f;    // [-35.0, +35.0] CIELAB L* tip minus root
  float eyebrow_density_01 = 0.65f;                 // [0.00, 1.00]
  float beard_grooming_01 = 0.0f;                   // [0.00, 1.00] (adult male facial hair)
  BodyHairStylePreset body_hair_style = BodyHairStylePreset::NaturalAdult;

  // Iris optics
  IrisColorPreset iris_color = IrisColorPreset::Blue;
  float iris_stromal_melanin_01 = 0.06f;            // [0.01, 1.00]
  std::array<float, 3> iris_rgb_srgb{0.34f, 0.45f, 0.56f};

  // Skin phototype and cutaneous chromophores (Del Bino & Bernerd 2013)
  float skin_ita_deg = 52.0f;                       // [-55.0, +68.0] deg
  uint8_t fitzpatrick_type = 2u;                    // 1..6 (Fitzpatrick I-VI)
  float skin_eumelanin_01 = 0.055f;                 // [0.010, 0.450]
  float skin_pheomelanin_01 = 0.045f;               // [0.010, 0.200]
  float freckle_expression_01 = 0.15f;              // [0.00, 1.00]
  float uv_tan_01 = 0.12f;                          // [0.00, 1.00]
  float eyebrow_scar_01 = 0.0f;                     // [0.00, 1.00]
  float cheek_burn_scar_01 = 0.0f;                  // [0.00, 1.00]

  // Auricular and nasal biodiversity controls (mirroring studio_render_cli overrides)
  float ear_flare_deg = 24.0f;                      // [12.0, 46.0] deg
  float nasal_hump = 0.0f;                          // [-1.0, +1.0]
  float nasal_width = 0.0f;                         // [-1.0, +1.0]
  float nasal_tip_rot_deg = 0.0f;                   // [-18.0, +18.0] deg
};

/// Single compact C2 Wendland RBF control-point delta in canonical Body Simulator meters.
/// Mirrors `bs::anatomy::CleanSlateRbfAnchor4D` so 4D air-gap separation (`ca`) prevents
/// axilla and medial-thigh cross-talk when evaluated across skin, SAT, and internal cavities.
struct RbfControlPointDelta {
  float cx = 0.0f;
  float cy = 0.0f;
  float cz = 0.0f;
  float ca = 0.0f;                 // Optional 4th air-gap separation coordinate (meters)
  float wx = 0.0f;                 // Solved RBF displacement weight X (meters)
  float wy = 0.0f;                 // Solved RBF displacement weight Y (meters)
  float wz = 0.0f;                 // Solved RBF displacement weight Z (meters)
  float support_radius_m = 0.065f; // Compact Wendland-C2 support radius (> 0.005 m)
  ResidualRegionKind region = ResidualRegionKind::HeadFace;
};

namespace character_fit_detail {

/// Compactly supported Wendland C2 radial kernel: phi(q) = (1 - q)^4 * (4q + 1) for q in [0, 1).
[[nodiscard]] inline float wendland_c2_kernel(float r, float inv_radius) noexcept {
  const float q = r * inv_radius;
  if (q >= 1.0f || q < 0.0f) return 0.0f;
  const float u = 1.0f - q;
  const float u2 = u * u;
  return u2 * u2 * (4.0f * q + 1.0f);
}

[[nodiscard]] inline bool is_unit_rgb(const std::array<float, 3>& rgb) noexcept {
  for (float c : rgb) {
    if (!std::isfinite(c) || c < 0.0f || c > 1.0f) return false;
  }
  return true;
}

[[nodiscard]] inline bool is_unit_prob(float v) noexcept {
  return std::isfinite(v) && v >= 0.0f && v <= 1.0f;
}

[[nodiscard]] inline bool is_signed_unit(float v) noexcept {
  return std::isfinite(v) && v >= -1.0f && v <= 1.0f;
}

}  // namespace character_fit_detail

/// Portable sparse C2 Wendland RBF surface residual table for head or full-body conformance.
struct SurfaceResidualField {
  bool enabled = false;
  bool bilateral_symmetric = true;
  float default_support_radius_m = 0.065f;
  float max_displacement_mm = 25.0f;
  float rms_fit_error_mm = 0.0f;
  std::vector<RbfControlPointDelta> anchors{};

  /// Evaluates smooth C2 displacement `{dx, dy, dz}` (meters) at canonical point `pos_m`.
  /// Compatible with outer skin (`depth_attenuation = 1.0`) and attenuated internal cavities.
  [[nodiscard]] inline std::array<float, 3> evaluate_c2_delta(
      const std::array<float, 3>& pos_m,
      float air_gap_a = 0.0f,
      float depth_attenuation = 1.0f) const noexcept {
    if (!enabled || anchors.empty() || depth_attenuation <= 1e-5f) {
      return {0.0f, 0.0f, 0.0f};
    }
    const float px = bilateral_symmetric ? std::fabs(pos_m[0]) : pos_m[0];
    const float sgn_x = (bilateral_symmetric && pos_m[0] < 0.0f) ? -1.0f : 1.0f;
    const float py = pos_m[1];
    const float pz = pos_m[2];

    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;
    for (const auto& a : anchors) {
      const float r_sup = (a.support_radius_m > 1e-4f) ? a.support_radius_m : default_support_radius_m;
      const float inv_r = 1.0f / std::max(1e-4f, r_sup);
      const float d0 = px - a.cx;
      const float d1 = py - a.cy;
      const float d2 = pz - a.cz;
      const float d3 = air_gap_a - a.ca;
      const float r2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      if (r2 >= r_sup * r_sup) continue;
      const float w = character_fit_detail::wendland_c2_kernel(std::sqrt(r2), inv_r);
      dx += w * a.wx;
      dy += w * a.wy;
      dz += w * a.wz;

      // Mirror positive-X anchor smoothly across sagittal plane for bilateral C2 continuity.
      if (bilateral_symmetric && a.cx > 1e-4f) {
        const float dm0 = px + a.cx;
        const float rm2 = dm0 * dm0 + d1 * d1 + d2 * d2 + d3 * d3;
        if (rm2 < r_sup * r_sup) {
          const float wm = character_fit_detail::wendland_c2_kernel(std::sqrt(rm2), inv_r);
          dx -= wm * a.wx;
          dy += wm * a.wy;
          dz += wm * a.wz;
        }
      }
    }

    dx *= sgn_x * depth_attenuation;
    dy *= depth_attenuation;
    dz *= depth_attenuation;

    const float cap_m = std::max(0.0f, max_displacement_mm) * 0.001f * depth_attenuation;
    const float mag = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (cap_m > 1e-6f && mag > cap_m) {
      const float sc = cap_m / mag;
      dx *= sc;
      dy *= sc;
      dz *= sc;
    }
    return {dx, dy, dz};
  }
};

/// Per-domain posterior confidence vector in [0.0, 1.0].
struct CharacterFitConfidence {
  float demographics = 0.0f;
  float skin_chromophores = 0.0f;
  float iris_appearance = 0.0f;
  float hair_appearance = 0.0f;
  float craniofacial_geometry = 0.0f;
  float body_anthropometry = 0.0f;
  float head_surface_rbf = 0.0f;
  float body_surface_rbf = 0.0f;
  float overall = 0.0f;
};

/// Provenance metadata recording active backends, model versions, and privacy-safe hashes.
struct CharacterFitProvenance {
  FitBackendMask active_backends = FitBackendMask::None;
  std::string pipeline_version = "0.1.0";
  std::string cv_backend_tag{};
  std::string vlm_provider_tag{};
  std::string mesh3d_generator_tag{};
  std::string face_image_sha256{};
  std::string body_image_sha256{};
  std::string head_mesh_sha256{};
  std::string body_mesh_sha256{};
  bool adult_age_verified = false;
  uint32_t fusion_conflict_count = 0u;
};

/// Complete fused character fit profile ready to instantiate an adult Body Simulator instance.
struct CharacterFitProfile {
  uint32_t schema_version = kCharacterFitProfileSchemaVersion;
  std::string profile_id = "fitted_adult_01";
  std::string display_label = "Fitted Adult Profile";

  // Core adult demographics and macro body composition (strictly ages 18.0-95.0)
  double age_years = 23.0;
  double height_m = 1.74;
  BiologicalSex sex = BiologicalSex::Female;
  AncestryCluster ancestry = AncestryCluster::NorthernNortheasternEuropean;
  double skeletal_frame_scale = 1.0;          // [0.75, 1.35]
  double body_fat_fraction = 0.20;            // [0.03, 0.65]
  double skeletal_muscle_mass_index = 7.8;    // [4.5, 14.0] kg/m^2

  // Parametric soft-tissue somatotype overrides
  BodyPhenotypeParams phenotype{};

  // Estimated HIrisPlex-S & structural diploid SNP panel + cutaneous markings
  HumanSnpPanel estimated_snps{};
  CutaneousHistorySpec markings{};

  // Craniofacial morph identity & photo-fitted appearance estimate
  FacialIdentityEstimate facial_identity{};
  FitAppearanceEstimate appearance{};

  // Optional compact C2 Wendland RBF surface residual fields (0.000 mm skin drift w/ organ adapter)
  SurfaceResidualField head_surface_rbf{};
  SurfaceResidualField body_surface_rbf{};

  // Posterior confidence and audit provenance
  CharacterFitConfidence confidence{};
  CharacterFitProvenance provenance{};
};

/// Validates all adult-only invariants (18.0-95.0y), physiological ranges, SNP bounds,
/// and C2 RBF integrity on a CharacterFitProfile. Returns empty string_view when valid.
[[nodiscard]] inline std::string_view validate_character_fit_profile(
    const CharacterFitProfile& p) noexcept {
  using namespace character_fit_detail;

  if (p.schema_version != kCharacterFitProfileSchemaVersion) {
    return "Rejected: unsupported CharacterFitProfile schema_version.";
  }
  if (!std::isfinite(p.age_years) || !is_valid_adult_age(p.age_years)) {
    return "Rejected: age_years must be finite within adult bounds [18.0, 95.0].";
  }
  if (!std::isfinite(p.height_m) || p.height_m < 1.30 || p.height_m > 2.35) {
    return "Rejected: height_m must be finite within adult bounds [1.30, 2.35] m.";
  }
  if (!std::isfinite(p.skeletal_frame_scale) || p.skeletal_frame_scale < 0.75 || p.skeletal_frame_scale > 1.35) {
    return "Rejected: skeletal_frame_scale must lie within [0.75, 1.35].";
  }
  if (!std::isfinite(p.body_fat_fraction) || p.body_fat_fraction < 0.03 || p.body_fat_fraction > 0.65) {
    return "Rejected: body_fat_fraction must lie within [0.03, 0.65].";
  }
  if (!std::isfinite(p.skeletal_muscle_mass_index) ||
      p.skeletal_muscle_mass_index < 4.5 || p.skeletal_muscle_mass_index > 14.0) {
    return "Rejected: skeletal_muscle_mass_index must lie within [4.5, 14.0] kg/m^2.";
  }

  // Validate BodyPhenotypeParams somatotype ranges
  const auto& ph = p.phenotype;
  if (!std::isfinite(ph.gynoid_android_bias) || ph.gynoid_android_bias < -1.0 || ph.gynoid_android_bias > 1.0 ||
      !std::isfinite(ph.waist_taper_bias) || ph.waist_taper_bias < -1.0 || ph.waist_taper_bias > 1.0 ||
      !std::isfinite(ph.gluteal_projection_scale) || ph.gluteal_projection_scale < 0.65 || ph.gluteal_projection_scale > 1.55 ||
      !std::isfinite(ph.thigh_fullness_scale) || ph.thigh_fullness_scale < 0.75 || ph.thigh_fullness_scale > 1.35 ||
      !std::isfinite(ph.breast_volume_scale) || ph.breast_volume_scale < 0.45 || ph.breast_volume_scale > 2.00 ||
      !std::isfinite(ph.breast_ptosis_bias) || ph.breast_ptosis_bias < -0.50 || ph.breast_ptosis_bias > 1.50 ||
      !std::isfinite(ph.breast_upper_pole_bias) || ph.breast_upper_pole_bias < -1.0 || ph.breast_upper_pole_bias > 1.0) {
    return "Rejected: BodyPhenotypeParams contains out-of-range or non-finite values.";
  }

  // Validate core diploid SNP allele dosages (0, 1, or 2)
  const auto& s = p.estimated_snps;
  const uint8_t snps[] = {
      s.rs12913832_herc2_g,  s.rs1426654_slc24a5_a, s.rs16891982_slc45a2_g, s.rs1805007_mc1r_t,
      s.rs1805008_mc1r_t,    s.rs12203592_irf4_t,   s.rs12821256_kitlg_c,   s.rs1042602_tyr_a,
      s.rs1800407_oca2_t,    s.rs12896399_slc24a4_t, s.rs3827760_edar_g,    s.rs11803731_tchh_t,
      s.rs17646946_prss53_a, s.rs4864809_pax3_a,    s.rs1815739_actn3_c,    s.rs9939609_fto_a,
      s.rs1229984_adh1b_t,
  };
  for (uint8_t a : snps) {
    if (a > 2u) {
      return "Rejected: estimated_snps diploid allele dosage must be 0, 1, or 2.";
    }
  }

  // Validate appearance & chromophore bounds
  const auto& ap = p.appearance;
  if (ap.fitzpatrick_type < 1u || ap.fitzpatrick_type > 6u) {
    return "Rejected: appearance.fitzpatrick_type must lie within [1, 6].";
  }
  if (!std::isfinite(ap.skin_ita_deg) || ap.skin_ita_deg < -60.0f || ap.skin_ita_deg > 72.0f ||
      !std::isfinite(ap.skin_eumelanin_01) || ap.skin_eumelanin_01 < 0.005f || ap.skin_eumelanin_01 > 0.50f ||
      !std::isfinite(ap.skin_pheomelanin_01) || ap.skin_pheomelanin_01 < 0.0f || ap.skin_pheomelanin_01 > 0.30f ||
      !std::isfinite(ap.iris_stromal_melanin_01) || ap.iris_stromal_melanin_01 < 0.01f || ap.iris_stromal_melanin_01 > 1.0f ||
      !std::isfinite(ap.hair_eumelanin_01) || ap.hair_eumelanin_01 < 0.01f || ap.hair_eumelanin_01 > 1.0f ||
      !std::isfinite(ap.hair_pheomelanin_01) || ap.hair_pheomelanin_01 < 0.0f || ap.hair_pheomelanin_01 > 1.0f ||
      !is_unit_prob(ap.hair_graying_01) || !is_unit_prob(ap.eyebrow_density_01) ||
      !is_unit_prob(ap.beard_grooming_01) || !is_unit_prob(ap.freckle_expression_01) ||
      !is_unit_prob(ap.uv_tan_01) || !is_unit_prob(ap.eyebrow_scar_01) || !is_unit_prob(ap.cheek_burn_scar_01) ||
      !is_unit_rgb(ap.hair_root_rgb_srgb) || !is_unit_rgb(ap.hair_tip_rgb_srgb) || !is_unit_rgb(ap.iris_rgb_srgb) ||
      !std::isfinite(ap.ear_flare_deg) || ap.ear_flare_deg < 12.0f || ap.ear_flare_deg > 46.0f ||
      !is_signed_unit(ap.nasal_hump) || !is_signed_unit(ap.nasal_width) ||
      !std::isfinite(ap.nasal_tip_rot_deg) || ap.nasal_tip_rot_deg < -18.0f || ap.nasal_tip_rot_deg > 18.0f) {
    return "Rejected: FitAppearanceEstimate contains out-of-range or non-finite values.";
  }

  // Validate 20 craniofacial identity axes
  const auto& fi = p.facial_identity;
  const float signed_axes[] = {
      fi.face_width, fi.face_length, fi.jaw_width, fi.jaw_angle, fi.chin_projection,
      fi.cheekbone_height, fi.cheekbone_width, fi.brow_ridge, fi.eye_size, fi.eye_tilt,
      fi.eye_depth, fi.nose_bridge_height, fi.nose_width, fi.nose_length, fi.nose_tip_tilt,
      fi.upper_lip_fullness, fi.lower_lip_fullness, fi.mouth_width, fi.ear_projection,
  };
  for (float v : signed_axes) {
    if (!is_signed_unit(v)) {
      return "Rejected: facial_identity axis must lie within [-1.0, +1.0].";
    }
  }
  if (!is_unit_prob(fi.epicanthus_fold)) {
    return "Rejected: facial_identity.epicanthus_fold must lie within [0.0, 1.0].";
  }

  // Validate confidence vector
  const auto& cf = p.confidence;
  const float confs[] = {
      cf.demographics, cf.skin_chromophores, cf.iris_appearance, cf.hair_appearance,
      cf.craniofacial_geometry, cf.body_anthropometry, cf.head_surface_rbf, cf.body_surface_rbf, cf.overall,
  };
  for (float c : confs) {
    if (!is_unit_prob(c)) {
      return "Rejected: confidence values must lie within [0.0, 1.0].";
    }
  }

  // Validate sparse C2 RBF tables
  auto check_field = [](const SurfaceResidualField& f, size_t max_n) noexcept -> std::string_view {
    if (f.anchors.size() > max_n) {
      return "Rejected: SurfaceResidualField anchor count exceeds safety cap.";
    }
    if (!std::isfinite(f.default_support_radius_m) || f.default_support_radius_m < 0.005f ||
        !std::isfinite(f.max_displacement_mm) || f.max_displacement_mm < 0.0f || f.max_displacement_mm > 120.0f ||
        !std::isfinite(f.rms_fit_error_mm) || f.rms_fit_error_mm < 0.0f) {
      return "Rejected: SurfaceResidualField metadata is out of range or non-finite.";
    }
    for (const auto& a : f.anchors) {
      if (!std::isfinite(a.cx) || !std::isfinite(a.cy) || !std::isfinite(a.cz) || !std::isfinite(a.ca) ||
          !std::isfinite(a.wx) || !std::isfinite(a.wy) || !std::isfinite(a.wz) ||
          !std::isfinite(a.support_radius_m) || a.support_radius_m < 0.005f || a.support_radius_m > 1.0f) {
        return "Rejected: RbfControlPointDelta contains non-finite coordinates or invalid support radius.";
      }
    }
    return {};
  };
  if (const auto err = check_field(p.head_surface_rbf, kMaxHeadRbfAnchors); !err.empty()) return err;
  if (const auto err = check_field(p.body_surface_rbf, kMaxBodyRbfAnchors); !err.empty()) return err;

  return {};
}

/// Applies a validated CharacterFitProfile onto a `BodyGenome`, preserving edition clothing rules.
[[nodiscard]] inline bool apply_fit_profile_to_body_genome(
    BodyGenome& genome,
    const CharacterFitProfile& profile) noexcept {
  if (!validate_character_fit_profile(profile).empty()) {
    return false;
  }
  genome.age_years = profile.age_years;
  genome.height_m = profile.height_m;
  genome.sex = profile.sex;
  genome.ancestry = profile.ancestry;
  genome.skeletal_frame_scale = std::clamp(profile.skeletal_frame_scale, 0.80, 1.25);
  genome.skin_melanin_fraction = std::clamp(static_cast<double>(profile.appearance.skin_eumelanin_01), 0.01, 0.43);
  genome.iris_color = profile.appearance.iris_color;
  genome.iris_stromal_melanin = std::clamp(static_cast<double>(profile.appearance.iris_stromal_melanin_01), 0.01, 1.0);
  genome.hair_curl = profile.appearance.hair_curl;
  genome.metabolic.body_fat_fraction = std::clamp(profile.body_fat_fraction, 0.03, 0.65);
  genome.metabolic.skeletal_muscle_mass_index = std::clamp(profile.skeletal_muscle_mass_index, 4.5, 14.0);
  genome.phenotype = profile.phenotype;
  genome.preset_id = profile.profile_id;
  if (genome.sex == BiologicalSex::Male) {
    genome.physiology.pregnancy_weeks = 0.0;
    genome.physiology.menstrual_cycle_day = 0.0;
  }
  genome.clothing = enforce_edition_clothing(genome.clothing);
  return true;
}

/// Applies a validated CharacterFitProfile onto a `HumanGenotype` (preserving adult invariants).
[[nodiscard]] inline bool apply_fit_profile_to_human_genotype(
    HumanGenotype& gt,
    const CharacterFitProfile& profile) noexcept {
  if (!validate_character_fit_profile(profile).empty()) {
    return false;
  }
  gt.age_years = profile.age_years;
  gt.height_m = profile.height_m;
  gt.sex = profile.sex;
  gt.ancestry = profile.ancestry;
  gt.snps = profile.estimated_snps;
  gt.markings = profile.markings;
  gt.markings.uv_tan_01 = profile.appearance.uv_tan_01;
  gt.markings.freckle_expression_01 = profile.appearance.freckle_expression_01;
  gt.markings.eyebrow_scar_01 = profile.appearance.eyebrow_scar_01;
  gt.markings.cheek_burn_scar_01 = profile.appearance.cheek_burn_scar_01;
  gt.beard_grooming_01 = (profile.sex == BiologicalSex::Male) ? profile.appearance.beard_grooming_01 : 0.0f;

  // Derive standardized polygenic z-scores relative to adult sex baselines.
  const double base_h = (profile.sex == BiologicalSex::Male) ? 1.78 : 1.65;
  const double base_smmi = (profile.sex == BiologicalSex::Male) ? 9.2 : 7.2;
  const double base_bf = (profile.sex == BiologicalSex::Male) ? 0.16 : 0.23;
  gt.polygenic_height_z = std::clamp(static_cast<float>((profile.height_m - base_h) / 0.068), -2.5f, 2.5f);
  gt.polygenic_muscle_z = std::clamp(static_cast<float>((profile.skeletal_muscle_mass_index - base_smmi) / 1.1), -2.5f, 2.5f);
  gt.polygenic_adiposity_z = std::clamp(static_cast<float>((profile.body_fat_fraction - base_bf) / 0.065), -2.5f, 2.5f);
  gt.polygenic_frame_z = std::clamp(static_cast<float>((profile.skeletal_frame_scale - 1.0) / 0.08), -2.5f, 2.5f);
  return true;
}

/// Maps a validated CharacterFitProfile onto `bs::AppearanceControlsSpec` (`core/appearance_controls.h`),
/// honoring active compile-time edition rules (strictly header-only, zero extra link dependencies).
[[nodiscard]] inline bool apply_fit_profile_to_appearance_controls(
    AppearanceControlsSpec& out,
    const CharacterFitProfile& profile) noexcept {
  if (!validate_character_fit_profile(profile).empty()) {
    return false;
  }
  const auto& ap = profile.appearance;
  const auto& fi = profile.facial_identity;

  // Scalp hair morphology & sun-bleach tip gradient
  out.scalp_hair.curl_class = ap.hair_curl;
  out.scalp_hair.tip_sun_bleach_01 = std::clamp(ap.hair_root_to_tip_lightness_delta / 25.0f, 0.0f, 1.0f);

  // Skin micro-appearance (ephelides, solar tan, healed scars)
  out.skin_micro.freckle_density_01 = std::clamp(ap.freckle_expression_01, 0.0f, 1.0f);
  out.skin_micro.tan_intensity_01 = std::clamp(ap.uv_tan_01, 0.0f, 1.0f);
  out.skin_micro.scar_intensity_01 = std::clamp(std::max(ap.eyebrow_scar_01, ap.cheek_burn_scar_01), 0.0f, 1.0f);

  // Eyebrows & regional adult body-hair grooming
  out.body_hair.eyebrows.density_01 = std::clamp(ap.eyebrow_density_01, 0.0f, 1.0f);
  switch (ap.body_hair_style) {
    case BodyHairStylePreset::NaturalAdult:
      out.body_hair.axillary.shaved_01 = 0.0f;
      out.pubic_hair.shape_preset = PubicHairShapePreset::NaturalTriangle;
      break;
    case BodyHairStylePreset::Trimmed:
      out.body_hair.axillary.shaved_01 = 0.25f;
      out.body_hair.axillary.trim_length_mm = 8.0f;
      out.pubic_hair.shape_preset = PubicHairShapePreset::TrimmedNeat;
      break;
    case BodyHairStylePreset::Sparse:
      out.body_hair.axillary.density_01 = std::min(out.body_hair.axillary.density_01, 0.28f);
      out.pubic_hair.shape_preset = PubicHairShapePreset::SparseSenescent;
      break;
    case BodyHairStylePreset::ShavedSmooth:
      out.body_hair.axillary.shaved_01 = 1.0f;
      out.pubic_hair.shape_preset = PubicHairShapePreset::BareShaved;
      break;
  }

  // Craniofacial micro-sculpt controls
  out.face_micro.canthal_tilt_deg = std::clamp(2.0f + fi.eye_tilt * 6.0f, -8.0f, 10.0f);
  out.face_micro.upper_lip_fullness = std::clamp(0.50f + 0.40f * fi.upper_lip_fullness, 0.0f, 1.0f);
  out.face_micro.lower_lip_fullness = std::clamp(0.55f + 0.40f * fi.lower_lip_fullness, 0.0f, 1.0f);
  out.face_micro.ear_protrusion_deg = std::clamp(ap.ear_flare_deg - 24.0f, -10.0f, 20.0f);
  out.face_micro.cheekbone_prominence = std::clamp(0.50f + 0.40f * fi.cheekbone_width, 0.0f, 1.0f);
  out.face_micro.jaw_width_scale = std::clamp(1.0f + 0.22f * fi.jaw_width, 0.75f, 1.25f);
  out.face_micro.chin_projection_mm = std::clamp(fi.chin_projection * 10.0f, -12.0f, 12.0f);

  // Enforce compile-time CENSORED edition policy inline (keeps header 100% self-contained)
  if (is_censored_edition()) {
    out.pubic_hair.density_01 = 0.0f;
    out.pubic_hair.abundance_01 = 0.0f;
    out.pubic_hair.length_mm = 0.0f;
    out.pubic_hair.custom_mask_active = false;
    out.pubic_hair.shape_preset = PubicHairShapePreset::BareShaved;
  }
  return true;
}

}  // namespace bs
