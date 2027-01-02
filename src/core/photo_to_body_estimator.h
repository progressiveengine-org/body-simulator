// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photo-to-Body & Photo-to-Face Multi-Backend Auto-Model Estimator
 * (`bs_core`, header-only, zero external dependencies, C++20/C++26, strictly adults 18.0-95.0y).
 *
 * Composes three estimation backends via inverse-variance weighted Bayesian fusion with
 * conflict-aware variance inflation and auditable per-parameter provenance:
 *   (a) Algorithmic 2D Landmark / Silhouette / Colorimetry Estimator:
 *       68-pt iBUG landmarks or key anthropometric ratios + optional full-body silhouette ratios
 *       + skin/hair/iris sRGB samples -> CIELAB/ITA, Fitzpatrick I-VI, HIrisPlex-S SNPs,
 *       BodyGenome, HumanGenotype, FacialIdentityEstimate, and AppearanceControlsSpec.
 *   (b) VLM Structured Descriptor Adapter:
 *       parses/ingests structured semantic assessments (age, sex, ancestry, somatotype, face
 *       shape, skin/eye/hair tone, brow/lip/breast grades, scalp/body/pubic hair styling) with
 *       hard adult-only rejection (age < 18.0 or is_adult == false fails immediately).
 *   (c) 3D Scan / Reference Mesh Anchor Fitter:
 *       ingests 3D vertex clouds or Wavefront OBJ text (`HEAD_3D` / `BODY_3D`) + optional 3D
 *       landmark anchors -> stature, craniofacial proportions, Ramanujan chest/waist/hip
 *       circumferences, bilateral L/R symmetry RMS (mm), parametric residual RMS (mm), and
 *       sparse C2 Wendland RBF control anchors.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/appearance_controls.h"
#include "core/body_params.h"
#include "core/character_fit_profile.h"
#include "core/human_genotype.h"
#include "core/invariants.h"

namespace bs {

// ================================================================================================
// 1. Bayesian Inverse-Variance Fusion & Provenance Types
// ================================================================================================

enum class EstimationBackend : uint8_t {
  Prior = 0u,
  AlgorithmicCV = 1u,
  VlmSemantic = 2u,
  Mesh3DScan = 3u,
  FusedMulti = 4u,
};

[[nodiscard]] inline std::string_view estimation_backend_name(EstimationBackend b) noexcept {
  switch (b) {
    case EstimationBackend::Prior:         return "prior";
    case EstimationBackend::AlgorithmicCV: return "algorithmic_cv";
    case EstimationBackend::VlmSemantic:   return "vlm_semantic";
    case EstimationBackend::Mesh3DScan:    return "mesh_3d_scan";
    case EstimationBackend::FusedMulti:    return "fused_multi";
  }
  return "prior";
}

struct MeasurementSample {
  double value = 0.0, sigma = 1.0, confidence_01 = 0.0;
  EstimationBackend source = EstimationBackend::Prior;
  bool present = false;
};

struct FusedScalar {
  double mean = 0.0, posterior_sigma = 1.0, confidence_01 = 0.0, conflict_z = 0.0;
  double weight_prior = 1.0, weight_cv = 0.0, weight_vlm = 0.0, weight_mesh3d = 0.0;
  EstimationBackend dominant_source = EstimationBackend::Prior;
  FitBackendMask contributing_mask = FitBackendMask::None;
};

struct ParameterProvenanceEntry {
  std::string name{}, unit{};
  FusedScalar fused{};
  double prior_value = 0.0, cv_value = 0.0, vlm_value = 0.0, mesh3d_value = 0.0;
  bool has_cv = false, has_vlm = false, has_mesh3d = false;
};

// ================================================================================================
// 2. Backend Input & Output Schemas (Algorithmic 2D, VLM Descriptor, 3D Scan / OBJ)
// ================================================================================================

struct FacialKeyRatios2D {
  bool has_ratios = false;
  float ipd_px = 0.0f, bizygomatic_to_ipd = 0.0f, bigonial_to_bizygomatic = 0.0f;
  float face_height_to_bizygomatic = 0.0f, nose_length_to_ipd = 0.0f, nose_width_to_ipd = 0.0f;
  float philtrum_to_ipd = 0.0f, upper_lip_to_ipd = 0.0f, lower_lip_to_ipd = 0.0f;
  float mouth_width_to_ipd = 0.0f, canthal_tilt_deg = 2.0f, brow_arch_to_ipd = 0.0f;
  float chin_projection_ratio = 0.0f, landmark_quality_01 = 0.85f;
};

struct BodySilhouetteRatios2D {
  bool has_silhouette = false;
  float height_hint_m = 0.0f, shoulder_to_hip_ratio = 0.0f, waist_to_hip_ratio = 0.0f;
  float waist_to_height_ratio = 0.0f, shoulder_to_height_ratio = 0.0f, leg_to_height_ratio = 0.0f;
  float thigh_to_hip_ratio = 0.0f, bust_projection_to_chest_depth = 0.0f;
  float glute_projection_to_hip_depth = 0.0f, upper_arm_to_height_ratio = 0.0f;
  float silhouette_quality_01 = 0.80f;
};

struct ColorimetrySamples2D {
  bool has_skin_rgb = false, has_hair_rgb = false, has_hair_tip_rgb = false, has_iris_rgb = false;
  std::array<float, 3> skin_srgb{0.82f, 0.67f, 0.58f};      // [0,1] or auto-scaled [0,255]
  std::array<float, 3> hair_root_srgb{0.35f, 0.26f, 0.17f};
  std::array<float, 3> hair_tip_srgb{0.42f, 0.32f, 0.21f};
  std::array<float, 3> iris_srgb{0.32f, 0.45f, 0.58f};
  float freckle_contrast_01 = -1.0f, skin_specular_oiliness_01 = -1.0f;
  float wrinkle_energy_01 = -1.0f, white_balance_confidence_01 = 0.80f;
};

struct Algorithmic2DObservation {
  bool enabled = false;
  std::string backend_tag = "bs_algorithmic_cv_2d";
  bool has_landmarks_68 = false;
  std::array<std::array<float, 2>, 68> landmarks_68{};
  FacialKeyRatios2D facial_ratios{};
  BodySilhouetteRatios2D body_silhouette{};
  ColorimetrySamples2D colorimetry{};
};

/// Structured visual-language assessment (`< 0.0f` on numeric fields = unset).
struct VlmStructuredDescriptor {
  bool enabled = false;
  std::string model_tag = "vlm_structured_adapter";
  bool is_adult = true;               // Must be true; false triggers hard rejection
  float age_years = -1.0f;            // If >= 0 must lie in [18.0, 95.0]
  float age_sigma_years = 4.5f;
  std::string sex_slug{};
  float sex_confidence_01 = 0.0f;
  std::string ancestry_slug{};
  float ancestry_confidence_01 = 0.0f;

  // Body somatotype & morph grades
  std::string somatotype{};
  float height_m = -1.0f, height_sigma_m = 0.06f;
  float body_fat_pct = -1.0f, body_fat_sigma_pct = 4.5f;
  float muscularity_01 = -1.0f, frame_width_01 = -1.0f;
  float waist_definition_01 = -1.0f, glute_prominence_01 = -1.0f;
  float breast_volume_grade = -1.0f, breast_ptosis_grade = -1.0f, breast_upper_pole_01 = -1.0f;

  // Face, pigment & hair descriptors
  std::string face_shape{}, skin_tone{}, eye_color{}, hair_color{}, hair_style{};
  float hair_length_cm = -1.0f;
  std::string hair_curl_slug{}, hairline_shape_slug{};
  float brow_arch_01 = -1.0f, brow_thickness_01 = -1.0f, lip_fullness_01 = -1.0f;
  float cheekbone_prominence_01 = -1.0f, freckle_intensity_01 = -1.0f;
  float skin_aging_01 = -1.0f, skin_oiliness_01 = -1.0f, beard_grooming_01 = -1.0f;

  // Adult body & pubic hair styling (FULL edition active; neutralized in CENSORED)
  std::string pubic_hair_style{};
  float pubic_density_01 = -1.0f, pubic_abundance_01 = -1.0f, pubic_coarseness_um = -1.0f;
  float pubic_curl_tightness_01 = -1.0f, pubic_length_mm = -1.0f;
  float pubic_superior_extent_01 = -1.0f, pubic_lateral_width_01 = -1.0f;
  float pubic_edge_feathering_01 = -1.0f, axillary_shaved_01 = -1.0f;
  float overall_confidence_01 = 0.72f;
};

struct HeadLandmarks3D {
  bool valid = false;
  std::array<float, 3> eye_left{}, eye_right{}, nasion{}, nose_tip{}, subnasale{};
  std::array<float, 3> mouth_left{}, mouth_right{}, chin_menton{};
  std::array<float, 3> gonion_left{}, gonion_right{}, zygion_left{}, zygion_right{};
  std::array<float, 3> vertex_crown{}, occiput{};
};

struct BodyLandmarks3D {
  bool valid = false;
  std::array<float, 3> vertex_top{}, sole_bottom{}, acromion_left{}, acromion_right{};
  std::array<float, 3> hip_left{}, hip_right{}, waist_front{}, waist_back{};
  std::array<float, 3> bust_apex{}, glute_apex{}, crotch_perineum{};
};

struct Mesh3DScanObservation {
  bool enabled = false;
  std::string mesh_tag = "bs_mesh3d_fitter";
  std::vector<std::array<float, 3>> head_vertices_m{};
  std::vector<std::array<float, 3>> body_vertices_m{};
  HeadLandmarks3D head_landmarks{};
  BodyLandmarks3D body_landmarks{};
  float scan_unit_scale = 1.0f;    // Multiplier to meters (1.0=m, 0.001=mm)
  float scan_noise_mm = 1.5f;
  float scan_confidence_01 = 0.92f;
};

struct Mesh3DFitMetrics {
  bool has_head_3d = false, has_body_3d = false;
  size_t head_vertex_count = 0u, body_vertex_count = 0u;
  float measured_height_m = 0.0f, biacromial_width_mm = 0.0f;
  float chest_circumference_mm = 0.0f, waist_circumference_mm = 0.0f, hip_circumference_mm = 0.0f;
  float waist_to_hip_ratio = 0.0f, shoulder_to_hip_ratio = 0.0f, leg_to_height_ratio = 0.0f;
  float bust_projection_mm = 0.0f, glute_projection_mm = 0.0f;
  float ipd_mm = 0.0f, bizygomatic_width_mm = 0.0f, bigonial_width_mm = 0.0f;
  float cranial_length_mm = 0.0f, cranial_width_mm = 0.0f, cephalic_index = 0.0f;
  float facial_height_mm = 0.0f, nose_length_mm = 0.0f, nose_width_mm = 0.0f;
  float nose_projection_mm = 0.0f, chin_projection_mm = 0.0f;
  float head_symmetry_rms_mm = 0.0f, body_symmetry_rms_mm = 0.0f;
  float head_residual_rms_mm = 0.0f, body_residual_rms_mm = 0.0f, total_residual_rms_mm = 0.0f;
};

struct PhotoToBodyInput {
  std::string profile_id = "auto_fitted_adult";
  std::string display_label = "Auto-Fitted Adult";
  bool has_sex_hint = false;
  BiologicalSex sex_hint = BiologicalSex::Female;
  double age_hint_years = -1.0;  // < 0 unset; >= 0 must be in [18.0, 95.0]
  double height_hint_m = -1.0;
  Algorithmic2DObservation cv_2d{};
  VlmStructuredDescriptor vlm{};
  Mesh3DScanObservation mesh_3d{};
};

struct PhotoToBodyResult {
  bool ok = false;
  std::string error_message{};
  BodyGenome genome{};
  HumanGenotype genotype{};
  AppearanceControlsSpec appearance{};
  CharacterFitProfile fit_profile{};
  Mesh3DFitMetrics mesh_metrics{};
  FitBackendMask active_backends = FitBackendMask::None;
  uint32_t conflict_count = 0u;
  double overall_confidence_01 = 0.0;
  double residual_rms_mm = 0.0;
  std::vector<ParameterProvenanceEntry> provenance{};
};

// ================================================================================================
// 3. Internal Math, Colorimetry, Bayesian Fusion, Enum & Minimal JSON Helpers
// ================================================================================================

namespace photo_estimator_detail {

inline constexpr double kPi = 3.14159265358979323846;
inline double clampd(double v, double lo, double hi) noexcept { return std::clamp(v, lo, hi); }
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01f(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    out.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline float dist2d(const std::array<float, 2>& a, const std::array<float, 2>& b) noexcept {
  return std::hypot(a[0] - b[0], a[1] - b[1]);
}

inline float dist3d(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline float ramanujan_circumference_mm(float width_m, float depth_m) noexcept {
  const double a = std::max(0.005, 0.5 * static_cast<double>(width_m));
  const double b = std::max(0.005, 0.5 * static_cast<double>(depth_m));
  const double h = ((a - b) * (a - b)) / ((a + b) * (a + b));
  return static_cast<float>(kPi * (a + b) * (1.0 + (3.0 * h) / (10.0 + std::sqrt(std::max(1e-9, 4.0 - 3.0 * h)))) * 1000.0);
}

inline std::array<float, 3> normalize_srgb01(const std::array<float, 3>& rgb) noexcept {
  const float sc = (std::max({rgb[0], rgb[1], rgb[2]}) > 1.01f) ? (1.0f / 255.0f) : 1.0f;
  return {clamp01f(rgb[0] * sc), clamp01f(rgb[1] * sc), clamp01f(rgb[2] * sc)};
}

inline double srgb_to_lin(double c) noexcept {
  c = clampd(c, 0.0, 1.0);
  return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

inline std::array<double, 3> srgb01_to_cielab(const std::array<float, 3>& srgb) noexcept {
  const double r = srgb_to_lin(srgb[0]), g = srgb_to_lin(srgb[1]), b = srgb_to_lin(srgb[2]);
  auto f = [](double t) noexcept { return (t > 0.008856451679) ? std::cbrt(t) : (7.787037037 * t + 16.0 / 116.0); };
  const double fx = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047);
  const double fy = f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
  const double fz = f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883);
  return {116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)};
}

inline std::array<double, 3> srgb01_to_hsv(const std::array<float, 3>& c) noexcept {
  const double r = c[0], g = c[1], b = c[2];
  const double mx = std::max({r, g, b}), mn = std::min({r, g, b}), d = mx - mn;
  double h = 0.0;
  if (d > 1e-6) {
    if (mx == r) h = 60.0 * std::fmod(((g - b) / d) + 6.0, 6.0);
    else if (mx == g) h = 60.0 * (((b - r) / d) + 2.0);
    else h = 60.0 * (((r - g) / d) + 4.0);
  }
  return {h, (mx > 1e-6) ? (d / mx) : 0.0, mx};
}

inline uint8_t fitzpatrick_from_ita(double ita) noexcept {
  return (ita > 55.0) ? 1u : (ita > 41.0) ? 2u : (ita > 28.0) ? 3u : (ita > 10.0) ? 4u : (ita > -30.0) ? 5u : 6u;
}

inline FusedScalar fuse_scalar_bayesian(
    double prior_mean, double prior_sigma,
    const MeasurementSample& cv, const MeasurementSample& vlm, const MeasurementSample& m3d,
    double lo_clamp, double hi_clamp, uint32_t& conflict_counter) noexcept {
  FusedScalar out{};
  const double tau0 = 1.0 / (std::max(1e-5, prior_sigma) * std::max(1e-5, prior_sigma));
  auto eff_tau = [](const MeasurementSample& m) noexcept -> double {
    if (!m.present || !std::isfinite(m.value) || !std::isfinite(m.sigma) || !std::isfinite(m.confidence_01)) return 0.0;
    const double c = clampd(m.confidence_01, 0.0, 1.0);
    const double s = std::max(1e-5, m.sigma);
    return (c > 1e-4) ? (c / (s * s)) : 0.0;
  };
  const double t_cv = eff_tau(cv), t_vlm = eff_tau(vlm), t_3d = eff_tau(m3d);
  const double t_obs = t_cv + t_vlm + t_3d, t_tot = tau0 + t_obs;
  double wsum = tau0 * prior_mean;
  if (t_cv > 0.0)  { wsum += t_cv * cv.value;   out.contributing_mask = out.contributing_mask | FitBackendMask::AlgorithmicCV; }
  if (t_vlm > 0.0) { wsum += t_vlm * vlm.value; out.contributing_mask = out.contributing_mask | FitBackendMask::VLM; }
  if (t_3d > 0.0)  { wsum += t_3d * m3d.value;  out.contributing_mask = out.contributing_mask | FitBackendMask::Mesh3D; }

  out.mean = clampd(wsum / std::max(1e-12, t_tot), lo_clamp, hi_clamp);
  out.weight_prior = tau0 / t_tot;
  out.weight_cv = t_cv / t_tot;
  out.weight_vlm = t_vlm / t_tot;
  out.weight_mesh3d = t_3d / t_tot;

  const MeasurementSample* act[3] = {t_cv > 0.0 ? &cv : nullptr, t_vlm > 0.0 ? &vlm : nullptr, t_3d > 0.0 ? &m3d : nullptr};
  double max_z = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      if (act[i] && act[j]) {
        const double z = std::fabs(act[i]->value - act[j]->value) /
                         std::max(1e-5, std::hypot(act[i]->sigma, act[j]->sigma));
        if (z > max_z) max_z = z;
      }
    }
  }
  out.conflict_z = max_z;
  const double inflate = (max_z > 2.0) ? (1.0 + 0.15 * (max_z - 2.0) * (max_z - 2.0)) : 1.0;
  if (max_z > 2.5) ++conflict_counter;
  out.posterior_sigma = std::sqrt(inflate / std::max(1e-12, t_tot));

  const int strong = (out.weight_cv >= 0.25 ? 1 : 0) + (out.weight_vlm >= 0.25 ? 1 : 0) + (out.weight_mesh3d >= 0.25 ? 1 : 0);
  if (t_obs <= 1e-12) out.dominant_source = EstimationBackend::Prior;
  else if (strong >= 2) out.dominant_source = EstimationBackend::FusedMulti;
  else if (t_3d >= t_cv && t_3d >= t_vlm) out.dominant_source = EstimationBackend::Mesh3DScan;
  else if (t_cv >= t_vlm) out.dominant_source = EstimationBackend::AlgorithmicCV;
  else out.dominant_source = EstimationBackend::VlmSemantic;

  const double raw_c = (t_obs > 0.0) ? (1.0 - std::exp(-0.65 * (t_obs / tau0))) : 0.0;
  out.confidence_01 = clampd(raw_c * ((max_z > 2.0) ? std::exp(-0.12 * (max_z - 2.0)) : 1.0), 0.0, 0.995);
  return out;
}

inline bool parse_ancestry_slug(std::string_view slug, AncestryCluster& out) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s.empty()) return false;
  if ((s.find("north") != std::string::npos && s.find("euro") != std::string::npos) || s == "nordic" || s == "scandinavian") { out = AncestryCluster::NorthernNortheasternEuropean; return true; }
  if (s.find("central") != std::string::npos || s.find("west") != std::string::npos) { out = AncestryCluster::CentralWesternEuropean; return true; }
  if (s.find("mediter") != std::string::npos || s.find("south_euro") != std::string::npos) { out = AncestryCluster::SouthernMediterranean; return true; }
  if (s.find("east_euro") != std::string::npos || s.find("slavic") != std::string::npos) { out = AncestryCluster::EasternEuropean; return true; }
  if (s.find("sub_saharan") != std::string::npos || s == "african") { out = AncestryCluster::SubSaharanAfrican; return true; }
  if (s.find("mena") != std::string::npos || s.find("middle_east") != std::string::npos || s.find("north_afric") != std::string::npos) { out = AncestryCluster::NorthAfricanMiddleEastern; return true; }
  if (s.find("southeast_asian") != std::string::npos) { out = AncestryCluster::SoutheastAsian; return true; }
  if (s.find("south_asian") != std::string::npos || s == "indian") { out = AncestryCluster::SouthAsian; return true; }
  if (s.find("east_asian") != std::string::npos) { out = AncestryCluster::EastAsian; return true; }
  if (s.find("america") != std::string::npos) { out = AncestryCluster::IndigenousAmericas; return true; }
  if (s.find("oceania") != std::string::npos || s.find("polynesian") != std::string::npos) { out = AncestryCluster::IndigenousOceania; return true; }
  if (s.find("circumpolar") != std::string::npos || s.find("arctic") != std::string::npos) { out = AncestryCluster::IndigenousCircumpolar; return true; }
  if (s.find("admix") != std::string::npos || s == "mixed") { out = AncestryCluster::CustomAdmixed; return true; }
  return false;
}

inline bool parse_iris_slug(std::string_view slug, IrisColorPreset& out, float& mel) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "blue" || s == "light_blue" || s == "ice_blue") { out = IrisColorPreset::Blue; mel = 0.055f; return true; }
  if (s == "grey_blue" || s == "gray_blue" || s == "grey" || s == "gray") { out = IrisColorPreset::GreyBlue; mel = 0.095f; return true; }
  if (s == "green" || s == "emerald") { out = IrisColorPreset::Green; mel = 0.22f; return true; }
  if (s == "hazel") { out = IrisColorPreset::Hazel; mel = 0.38f; return true; }
  if (s == "amber" || s == "gold") { out = IrisColorPreset::Amber; mel = 0.48f; return true; }
  if (s == "light_brown" || s == "brown") { out = IrisColorPreset::LightBrown; mel = 0.65f; return true; }
  if (s == "dark_brown" || s == "black" || s == "deep_brown") { out = IrisColorPreset::DarkBrown; mel = 0.88f; return true; }
  if (s.find("heterochrom") != std::string::npos) { out = IrisColorPreset::CustomHeterochromia; mel = 0.25f; return true; }
  return false;
}

inline bool parse_curl_slug_inline(std::string_view slug, HairCurlClass& out) noexcept {
  std::string s = to_lower_slug(slug);
  if (s.starts_with("type_")) s.erase(0u, 5u);
  else if (s.starts_with("type")) s.erase(0u, 4u);
  if (s.size() == 2u && s[0] >= '1' && s[0] <= '4' && s[1] >= 'a' && s[1] <= 'c') {
    out = static_cast<HairCurlClass>((s[0] - '1') * 3 + (s[1] - 'a')); return true;
  }
  if (s == "straight") { out = HairCurlClass::Type1B; return true; }
  if (s == "wavy")     { out = HairCurlClass::Type2B; return true; }
  if (s == "curly")    { out = HairCurlClass::Type3B; return true; }
  if (s == "coily" || s == "kinky") { out = HairCurlClass::Type4B; return true; }
  return false;
}

inline bool parse_hairline_slug_inline(std::string_view slug, HairlineShape& out) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "oval") { out = HairlineShape::Oval; return true; }
  if (s == "straight") { out = HairlineShape::Straight; return true; }
  if (s == "widows_peak" || s == "widowspeak") { out = HairlineShape::WidowsPeak; return true; }
  if (s == "receded_m" || s == "receded" || s == "m_shaped") { out = HairlineShape::RecededM; return true; }
  return false;
}

inline bool parse_pubic_slug_inline(std::string_view slug, PubicHairShapePreset& out) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "natural_triangle" || s == "natural" || s == "triangle") { out = PubicHairShapePreset::NaturalTriangle; return true; }
  if (s == "full_natural_extended" || s == "full_natural" || s == "extended" || s == "diamond") { out = PubicHairShapePreset::FullNaturalExtended; return true; }
  if (s == "trimmed_neat" || s == "trimmed" || s == "neat") { out = PubicHairShapePreset::TrimmedNeat; return true; }
  if (s == "landing_strip" || s == "strip") { out = PubicHairShapePreset::LandingStrip; return true; }
  if (s == "inverted_triangle" || s == "bikini_v") { out = PubicHairShapePreset::InvertedTriangle; return true; }
  if (s == "brazilian_minimal" || s == "brazilian" || s == "minimal") { out = PubicHairShapePreset::BrazilianMinimal; return true; }
  if (s == "bare_shaved" || s == "bare" || s == "shaved" || s == "none") { out = PubicHairShapePreset::BareShaved; return true; }
  if (s == "sparse_senescent" || s == "senescent" || s == "sparse") { out = PubicHairShapePreset::SparseSenescent; return true; }
  if (s == "custom_painted_mask" || s == "custom" || s == "custom_mask") { out = PubicHairShapePreset::CustomPaintedMask; return true; }
  return false;
}

inline std::string_view pubic_slug_inline(PubicHairShapePreset p) noexcept {
  static constexpr std::string_view kN[9] = {
      "natural_triangle", "full_natural_extended", "trimmed_neat", "landing_strip",
      "inverted_triangle", "brazilian_minimal", "bare_shaved", "sparse_senescent", "custom_painted_mask"};
  const size_t i = static_cast<size_t>(p);
  return (i < 9u) ? kN[i] : kN[0];
}

inline std::string_view iris_slug_inline(IrisColorPreset p) noexcept {
  static constexpr std::string_view kN[8] = {
      "blue", "grey_blue", "green", "hazel", "amber", "light_brown", "dark_brown", "custom_heterochromia"};
  const size_t i = static_cast<size_t>(p);
  return (i < 8u) ? kN[i] : kN[0];
}

class MiniJsonReader {
 public:
  explicit MiniJsonReader(std::string_view src) noexcept : sv_(src) {}
  void skip_ws() noexcept { while (pos_ < sv_.size() && (sv_[pos_] == ' ' || sv_[pos_] == '\t' || sv_[pos_] == '\r' || sv_[pos_] == '\n')) ++pos_; }
  [[nodiscard]] bool at_end() noexcept { skip_ws(); return pos_ == sv_.size(); }
  [[nodiscard]] char peek() noexcept { skip_ws(); return (pos_ < sv_.size()) ? sv_[pos_] : '\0'; }
  [[nodiscard]] bool consume(char e) noexcept { skip_ws(); if (pos_ >= sv_.size() || sv_[pos_] != e) return false; ++pos_; return true; }

  [[nodiscard]] bool parse_string(std::string& out) {
    if (!consume('"')) return false;
    out.clear();
    while (pos_ < sv_.size()) {
      const char ch = sv_[pos_++];
      if (ch == '"') return true;
      if (static_cast<unsigned char>(ch) < 0x20u) return false;
      if (ch == '\\') {
        if (pos_ >= sv_.size()) return false;
        const char e = sv_[pos_++];
        out.push_back(e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : e);
      } else out.push_back(ch);
    }
    return false;
  }

  [[nodiscard]] bool parse_bool(bool& out) noexcept {
    skip_ws();
    if (sv_.substr(pos_).starts_with("true"))  { pos_ += 4u; out = true;  return true; }
    if (sv_.substr(pos_).starts_with("false")) { pos_ += 5u; out = false; return true; }
    return false;
  }

  [[nodiscard]] bool parse_double(double& out) noexcept {
    skip_ws();
    const size_t start = pos_;
    if (pos_ < sv_.size() && (sv_[pos_] == '-' || sv_[pos_] == '+')) ++pos_;
    bool dig = false;
    while (pos_ < sv_.size() && std::isdigit(static_cast<unsigned char>(sv_[pos_]))) { dig = true; ++pos_; }
    if (pos_ < sv_.size() && sv_[pos_] == '.') { ++pos_; while (pos_ < sv_.size() && std::isdigit(static_cast<unsigned char>(sv_[pos_]))) { dig = true; ++pos_; } }
    if (!dig) return false;
    if (pos_ < sv_.size() && (sv_[pos_] == 'e' || sv_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < sv_.size() && (sv_[pos_] == '-' || sv_[pos_] == '+')) ++pos_;
      bool ed = false;
      while (pos_ < sv_.size() && std::isdigit(static_cast<unsigned char>(sv_[pos_]))) { ed = true; ++pos_; }
      if (!ed) return false;
    }
    std::istringstream iss(std::string(sv_.substr(start, pos_ - start)));
    iss.imbue(std::locale::classic());
    double v = 0.0;
    if (!(iss >> v) || !std::isfinite(v)) return false;
    out = v;
    return true;
  }

  [[nodiscard]] bool parse_float(float& out) noexcept { double d = 0.0; if (!parse_double(d)) return false; out = static_cast<float>(d); return std::isfinite(out); }

  [[nodiscard]] bool parse_float3(std::array<float, 3>& out) noexcept {
    std::array<float, 3> t{};
    if (!consume('[') || !parse_float(t[0]) || !consume(',') || !parse_float(t[1]) || !consume(',') || !parse_float(t[2]) || !consume(']')) return false;
    out = t;
    return true;
  }

  [[nodiscard]] bool skip_value(int depth = 0) {
    if (depth > 20) return false;
    const char c = peek();
    if (c == '\0') return false;
    if (c == '"') { std::string d; return parse_string(d); }
    if (c == 't' || c == 'f') { bool b = false; return parse_bool(b); }
    if (c == 'n') { if (sv_.substr(pos_).starts_with("null")) { pos_ += 4u; return true; } return false; }
    if (c == '{') return parse_object([&](std::string_view) { return skip_value(depth + 1); });
    if (c == '[') {
      ++pos_;
      if (peek() == ']') { ++pos_; return true; }
      while (true) { if (!skip_value(depth + 1)) return false; if (peek() == ',') { ++pos_; continue; } return consume(']'); }
    }
    double d = 0.0;
    return parse_double(d);
  }

  template <typename Fn>
  [[nodiscard]] bool parse_object(Fn&& on_field) {
    if (!consume('{')) return false;
    if (peek() == '}') { ++pos_; return true; }
    std::string key;
    while (true) {
      if (!parse_string(key) || !consume(':') || !on_field(std::string_view{key})) return false;
      if (peek() == ',') { ++pos_; continue; }
      return consume('}');
    }
  }

 private:
  std::string_view sv_;
  size_t pos_ = 0u;
};

inline void append_json_escaped(std::string& out, std::string_view sv) {
  out.push_back('"');
  for (char c : sv) {
    if (c == '"') out.append("\\\"");
    else if (c == '\\') out.append("\\\\");
    else if (c == '\n') out.append("\\n");
    else if (static_cast<unsigned char>(c) >= 0x20u && static_cast<unsigned char>(c) <= 0x7Eu) out.push_back(c);
  }
  out.push_back('"');
}

inline void append_json_num(std::string& out, double v, int prec = 4) {
  if (!std::isfinite(v)) { out.append("0"); return; }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(prec) << v;
  std::string s = oss.str();
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  out.append((s == "-0" || s.empty()) ? "0" : s);
}

// ================================================================================================
// 4. Per-Backend Solvers: (a) Algorithmic 2D CV, (b) VLM Semantic, (c) 3D Scan / Mesh Fitter
// ================================================================================================

struct BackendEstimateVector {
  MeasurementSample age_years{}, height_m{}, frame_scale{}, body_fat_frac{}, smmi{};
  MeasurementSample waist_taper{}, gynoid_android{}, glute_proj{}, thigh_full{};
  MeasurementSample breast_vol{}, breast_ptosis{}, breast_upper{};
  MeasurementSample skin_ita_deg{}, skin_eumelanin{}, skin_pheomelanin{}, freckle_01{};
  MeasurementSample skin_oiliness_01{}, wrinkle_scale{}, iris_melanin{};
  MeasurementSample hair_eumelanin{}, hair_pheomelanin{}, hair_graying{}, hair_length_cm{}, tip_bleach_01{};
  MeasurementSample brow_arch_01{}, brow_thickness_01{}, beard_01{};
  MeasurementSample face_width{}, face_length{}, jaw_width{}, chin_proj{}, cheek_width{};
  MeasurementSample nose_length{}, nose_width{}, upper_lip{}, lower_lip{}, mouth_width{}, canthal_tilt_deg{};
  bool has_sex = false, has_ancestry = false, has_iris_preset = false, has_hair_curl = false, has_hairline = false;
  BiologicalSex sex = BiologicalSex::Female;
  AncestryCluster ancestry = AncestryCluster::NorthernNortheasternEuropean;
  IrisColorPreset iris_preset = IrisColorPreset::Blue;
  HairCurlClass hair_curl = HairCurlClass::Type1B;
  HairlineShape hairline = HairlineShape::Oval;
};

inline MeasurementSample make_obs(double val, double sig, double conf, EstimationBackend src) noexcept {
  const double c = clampd(conf, 0.0, 1.0);
  return {val, std::max(1e-5, sig), c, src, std::isfinite(val) && c > 1e-4};
}

inline FacialKeyRatios2D extract_ratios_from_68_landmarks(
    const std::array<std::array<float, 2>, 68>& lm, float quality_01) noexcept {
  FacialKeyRatios2D r{};
  std::array<float, 2> er{0.0f, 0.0f}, el{0.0f, 0.0f};
  for (size_t i = 36u; i < 42u; ++i) { er[0] += lm[i][0]; er[1] += lm[i][1]; }
  for (size_t i = 42u; i < 48u; ++i) { el[0] += lm[i][0]; el[1] += lm[i][1]; }
  er[0] /= 6.0f; er[1] /= 6.0f; el[0] /= 6.0f; el[1] /= 6.0f;
  const float ipd = dist2d(er, el);
  if (!std::isfinite(ipd) || ipd < 4.0f) return r;

  const float bizyg = dist2d(lm[0], lm[16]);
  const float tilt_r = std::atan2(lm[39][1] - lm[36][1], std::max(1e-3f, std::fabs(lm[39][0] - lm[36][0]))) * static_cast<float>(180.0 / kPi);
  const float tilt_l = std::atan2(lm[42][1] - lm[45][1], std::max(1e-3f, std::fabs(lm[45][0] - lm[42][0]))) * static_cast<float>(180.0 / kPi);
  const float arch = 0.5f * ((0.5f * (lm[17][1] + lm[21][1]) - lm[19][1]) + (0.5f * (lm[22][1] + lm[26][1]) - lm[24][1]));

  r.has_ratios = true;
  r.ipd_px = ipd;
  r.bizygomatic_to_ipd = bizyg / ipd;
  r.bigonial_to_bizygomatic = dist2d(lm[4], lm[12]) / std::max(1.0f, bizyg);
  r.face_height_to_bizygomatic = dist2d(lm[27], lm[8]) / std::max(1.0f, bizyg);
  r.nose_length_to_ipd = dist2d(lm[27], lm[33]) / ipd;
  r.nose_width_to_ipd = dist2d(lm[31], lm[35]) / ipd;
  r.philtrum_to_ipd = dist2d(lm[33], lm[51]) / ipd;
  r.upper_lip_to_ipd = dist2d(lm[51], lm[62]) / ipd;
  r.lower_lip_to_ipd = dist2d(lm[66], lm[57]) / ipd;
  r.mouth_width_to_ipd = dist2d(lm[48], lm[54]) / ipd;
  r.canthal_tilt_deg = clampf(0.5f * (tilt_r + tilt_l), -8.0f, 10.0f);
  r.brow_arch_to_ipd = clampf(arch / ipd, 0.0f, 0.35f);
  r.landmark_quality_01 = clamp01f(quality_01);
  return r;
}

inline BackendEstimateVector run_algorithmic_cv_backend(const Algorithmic2DObservation& obs, bool is_male) noexcept {
  BackendEstimateVector ev{};
  if (!obs.enabled) return ev;
  constexpr EstimationBackend kSrc = EstimationBackend::AlgorithmicCV;

  FacialKeyRatios2D fr = obs.has_landmarks_68
                             ? extract_ratios_from_68_landmarks(obs.landmarks_68, obs.facial_ratios.landmark_quality_01)
                             : obs.facial_ratios;
  if (fr.has_ratios) {
    const double q = clampd(fr.landmark_quality_01, 0.15, 1.0), isq = 1.0 / std::sqrt(q);
    if (fr.bizygomatic_to_ipd > 1.2f && fr.bizygomatic_to_ipd < 3.4f) {
      const double fw = clampd((fr.bizygomatic_to_ipd - (is_male ? 2.22 : 2.12)) / 0.24, -1.0, 1.0);
      ev.face_width = make_obs(fw, 0.22 * isq, 0.82 * q, kSrc);
      ev.cheek_width = make_obs(fw * 0.85, 0.28 * isq, 0.72 * q, kSrc);
    }
    if (fr.bigonial_to_bizygomatic > 0.45f && fr.bigonial_to_bizygomatic < 1.05f) ev.jaw_width = make_obs(clampd((fr.bigonial_to_bizygomatic - (is_male ? 0.78 : 0.72)) / 0.085, -1.0, 1.0), 0.20 * isq, 0.84 * q, kSrc);
    if (fr.face_height_to_bizygomatic > 0.60f && fr.face_height_to_bizygomatic < 1.25f) ev.face_length = make_obs(clampd((fr.face_height_to_bizygomatic - 0.88) / 0.10, -1.0, 1.0), 0.22 * isq, 0.80 * q, kSrc);
    if (fr.nose_length_to_ipd > 0.40f && fr.nose_length_to_ipd < 1.30f) ev.nose_length = make_obs(clampd((fr.nose_length_to_ipd - 0.78) / 0.14, -1.0, 1.0), 0.22 * isq, 0.80 * q, kSrc);
    if (fr.nose_width_to_ipd > 0.25f && fr.nose_width_to_ipd < 1.05f) ev.nose_width = make_obs(clampd((fr.nose_width_to_ipd - 0.55) / 0.12, -1.0, 1.0), 0.22 * isq, 0.80 * q, kSrc);
    if (fr.upper_lip_to_ipd > 0.03f && fr.upper_lip_to_ipd < 0.35f) ev.upper_lip = make_obs(clampd((fr.upper_lip_to_ipd - 0.125) / 0.055, -1.0, 1.0), 0.25 * isq, 0.78 * q, kSrc);
    if (fr.lower_lip_to_ipd > 0.04f && fr.lower_lip_to_ipd < 0.42f) ev.lower_lip = make_obs(clampd((fr.lower_lip_to_ipd - 0.165) / 0.065, -1.0, 1.0), 0.25 * isq, 0.78 * q, kSrc);
    if (fr.mouth_width_to_ipd > 0.45f && fr.mouth_width_to_ipd < 1.25f) ev.mouth_width = make_obs(clampd((fr.mouth_width_to_ipd - 0.80) / 0.12, -1.0, 1.0), 0.22 * isq, 0.80 * q, kSrc);
    if (std::isfinite(fr.canthal_tilt_deg)) ev.canthal_tilt_deg = make_obs(clampd(fr.canthal_tilt_deg, -8.0, 10.0), 1.6 * isq, 0.82 * q, kSrc);
    if (fr.brow_arch_to_ipd > 0.0f) ev.brow_arch_01 = make_obs(clampd(fr.brow_arch_to_ipd / 0.22, 0.0, 1.0), 0.16 * isq, 0.72 * q, kSrc);
    if (std::fabs(fr.chin_projection_ratio) > 1e-4f) ev.chin_proj = make_obs(clampd(fr.chin_projection_ratio * 2.5, -1.0, 1.0), 0.28 * isq, 0.70 * q, kSrc);
  }

  const auto& b2 = obs.body_silhouette;
  if (b2.has_silhouette) {
    const double q = clampd(b2.silhouette_quality_01, 0.15, 1.0), isq = 1.0 / std::sqrt(q);
    if (b2.height_hint_m >= 1.35f && b2.height_hint_m <= 2.30f) ev.height_m = make_obs(b2.height_hint_m, 0.032 * isq, 0.78 * q, kSrc);
    if (b2.shoulder_to_height_ratio > 0.14f && b2.shoulder_to_height_ratio < 0.34f) ev.frame_scale = make_obs(clampd(b2.shoulder_to_height_ratio / (is_male ? 0.235 : 0.215), 0.80, 1.25), 0.048 * isq, 0.82 * q, kSrc);
    if (b2.waist_to_height_ratio > 0.30f && b2.waist_to_height_ratio < 0.78f) ev.body_fat_frac = make_obs(clampd((is_male ? 0.155 : 0.225) + (b2.waist_to_height_ratio - 0.455) * 1.18, 0.06, 0.55), 0.038 * isq, 0.80 * q, kSrc);
    if (b2.waist_to_hip_ratio > 0.55f && b2.waist_to_hip_ratio < 1.15f) {
      const double rw = is_male ? 0.86 : 0.73;
      ev.waist_taper = make_obs(clampd((rw - b2.waist_to_hip_ratio) / 0.11, -1.0, 1.0), 0.22 * isq, 0.82 * q, kSrc);
      ev.gynoid_android = make_obs(clampd((b2.waist_to_hip_ratio - rw) / 0.13, -1.0, 1.0), 0.26 * isq, 0.76 * q, kSrc);
    } else if (b2.shoulder_to_hip_ratio > 0.75f && b2.shoulder_to_hip_ratio < 1.65f) {
      ev.gynoid_android = make_obs(clampd((b2.shoulder_to_hip_ratio - (is_male ? 1.24 : 1.04)) / 0.18, -1.0, 1.0), 0.28 * isq, 0.72 * q, kSrc);
    }
    if (b2.thigh_to_hip_ratio > 0.30f && b2.thigh_to_hip_ratio < 0.72f) ev.thigh_full = make_obs(clampd(1.0 + (b2.thigh_to_hip_ratio - 0.48) * 2.1, 0.75, 1.35), 0.10 * isq, 0.74 * q, kSrc);
    if (b2.glute_projection_to_hip_depth > 0.08f && b2.glute_projection_to_hip_depth < 0.55f) ev.glute_proj = make_obs(clampd(1.0 + (b2.glute_projection_to_hip_depth - 0.25) * 2.6, 0.65, 1.55), 0.12 * isq, 0.78 * q, kSrc);
    if (!is_male && b2.bust_projection_to_chest_depth > 0.04f && b2.bust_projection_to_chest_depth < 0.65f) ev.breast_vol = make_obs(clampd(0.45 + b2.bust_projection_to_chest_depth * 2.6, 0.45, 2.00), 0.16 * isq, 0.76 * q, kSrc);
    if (b2.upper_arm_to_height_ratio > 0.032f && b2.upper_arm_to_height_ratio < 0.12f) ev.smmi = make_obs(clampd((is_male ? 9.2 : 7.4) + (b2.upper_arm_to_height_ratio - (is_male ? 0.068 : 0.056)) * 95.0, 5.0, 13.5), 0.85 * isq, 0.70 * q, kSrc);
  }

  const auto& col = obs.colorimetry;
  const double wb = clampd(col.white_balance_confidence_01, 0.20, 1.0), iwb = 1.0 / std::sqrt(wb);
  if (col.has_skin_rgb) {
    const auto lab = srgb01_to_cielab(normalize_srgb01(col.skin_srgb));
    const double ita = clampd(std::atan2(lab[0] - 50.0, std::max(0.5, lab[2])) * (180.0 / kPi), -55.0, 68.0);
    const double mel = clampd(0.018 + 0.375 * std::pow(clampd((66.0 - ita) / 121.0, 0.0, 1.0), 1.65), 0.012, 0.430);
    const double pheo = clampd(0.022 + 0.0055 * std::max(0.0, lab[1] - 6.0) * (1.0 - mel * 1.4), 0.012, 0.180);
    ev.skin_ita_deg = make_obs(ita, 5.5 * iwb, 0.88 * wb, kSrc);
    ev.skin_eumelanin = make_obs(mel, 0.028 * iwb, 0.88 * wb, kSrc);
    ev.skin_pheomelanin = make_obs(pheo, 0.022 * iwb, 0.78 * wb, kSrc);
  }
  if (col.has_iris_rgb) {
    const auto hsv = srgb01_to_hsv(normalize_srgb01(col.iris_srgb));
    const double h = hsv[0], s = hsv[1], v = hsv[2];
    IrisColorPreset p = IrisColorPreset::Blue;
    double m = 0.08;
    if (h >= 175.0 && h <= 255.0 && v > 0.22) { p = (s < 0.28) ? IrisColorPreset::GreyBlue : IrisColorPreset::Blue; m = (s < 0.28) ? 0.095 : 0.055; }
    else if (h >= 75.0 && h < 175.0 && v > 0.20) { p = IrisColorPreset::Green; m = 0.22; }
    else if (h >= 38.0 && h < 75.0 && v > 0.24) { p = (s > 0.45 && v > 0.42) ? IrisColorPreset::Amber : IrisColorPreset::Hazel; m = (p == IrisColorPreset::Amber) ? 0.46 : 0.36; }
    else { p = (v > 0.32) ? IrisColorPreset::LightBrown : IrisColorPreset::DarkBrown; m = clampd(0.92 - 0.85 * v, 0.55, 0.94); }
    ev.has_iris_preset = true; ev.iris_preset = p;
    ev.iris_melanin = make_obs(m, 0.08 * iwb, 0.86 * wb, kSrc);
  }
  if (col.has_hair_rgb) {
    const auto lr = srgb01_to_cielab(normalize_srgb01(col.hair_root_srgb));
    const double chroma = std::hypot(lr[1], lr[2]);
    const double gray = clampd(((lr[0] - 48.0) / 36.0) * (1.0 - chroma / 14.0), 0.0, 1.0);
    const double eu = clampd(std::pow(clampd((86.0 - lr[0]) / 78.0, 0.0, 1.0), 1.35) * (1.0 - 0.65 * gray), 0.03, 0.97);
    const double ph = clampd(((lr[1] * 1.4 + lr[2] * 0.55) / 42.0) * (1.0 - 0.55 * eu) * (1.0 - gray), 0.0, 0.92);
    ev.hair_eumelanin = make_obs(eu, 0.09 * iwb, 0.86 * wb, kSrc);
    ev.hair_pheomelanin = make_obs(ph, 0.11 * iwb, 0.80 * wb, kSrc);
    if (gray > 0.15) ev.hair_graying = make_obs(gray, 0.14 * iwb, 0.78 * wb, kSrc);
    if (col.has_hair_tip_rgb) {
      const auto lt = srgb01_to_cielab(normalize_srgb01(col.hair_tip_srgb));
      ev.tip_bleach_01 = make_obs(clampd((lt[0] - lr[0]) / 24.0, 0.0, 1.0), 0.14 * iwb, 0.76 * wb, kSrc);
    }
  }
  if (col.freckle_contrast_01 >= 0.0f) ev.freckle_01 = make_obs(clamp01f(col.freckle_contrast_01), 0.12 * iwb, 0.82 * wb, kSrc);
  if (col.skin_specular_oiliness_01 >= 0.0f) ev.skin_oiliness_01 = make_obs(clamp01f(col.skin_specular_oiliness_01), 0.14 * iwb, 0.76 * wb, kSrc);
  if (col.wrinkle_energy_01 >= 0.0f) {
    const double w = clamp01f(col.wrinkle_energy_01);
    ev.wrinkle_scale = make_obs(clampd(0.55 + 1.25 * w, 0.2, 2.0), 0.18, 0.74, kSrc);
    ev.age_years = make_obs(clampd(21.0 + 62.0 * w, 18.0, 92.0), 9.5, 0.55, kSrc);
  }
  return ev;
}

inline BackendEstimateVector run_vlm_semantic_backend(const VlmStructuredDescriptor& vlm, bool is_male) noexcept {
  BackendEstimateVector ev{};
  if (!vlm.enabled) return ev;
  constexpr EstimationBackend kSrc = EstimationBackend::VlmSemantic;
  const double c = clampd(vlm.overall_confidence_01, 0.15, 0.95), isc = 1.0 / std::sqrt(c);

  if (vlm.age_years >= 18.0f && vlm.age_years <= 95.0f)
    ev.age_years = make_obs(vlm.age_years, std::max(1.5, static_cast<double>(vlm.age_sigma_years)), 0.82 * c, kSrc);
  if (!vlm.sex_slug.empty()) {
    const std::string ss = to_lower_slug(vlm.sex_slug);
    if (ss == "male" || ss == "m") { ev.has_sex = true; ev.sex = BiologicalSex::Male; }
    else if (ss == "female" || ss == "f") { ev.has_sex = true; ev.sex = BiologicalSex::Female; }
  }
  if (parse_ancestry_slug(vlm.ancestry_slug, ev.ancestry)) ev.has_ancestry = true;
  if (vlm.height_m >= 1.35f && vlm.height_m <= 2.30f)
    ev.height_m = make_obs(vlm.height_m, std::max(0.02, static_cast<double>(vlm.height_sigma_m)), 0.65 * c, kSrc);
  if (vlm.body_fat_pct >= 4.0f && vlm.body_fat_pct <= 62.0f)
    ev.body_fat_frac = make_obs(vlm.body_fat_pct * 0.01, std::max(0.02, vlm.body_fat_sigma_pct * 0.01), 0.72 * c, kSrc);

  const std::string som = to_lower_slug(vlm.somatotype);
  if (!som.empty()) {
    const double bbf = is_male ? 0.16 : 0.22, bsm = is_male ? 9.2 : 7.4;
    if (som.find("ectomorph") != std::string::npos || som == "slender" || som == "slim") {
      if (!ev.body_fat_frac.present) ev.body_fat_frac = make_obs(bbf - 0.045, 0.048 * isc, 0.58 * c, kSrc);
      ev.frame_scale = make_obs(0.92, 0.065 * isc, 0.60 * c, kSrc);
      ev.smmi = make_obs(bsm - 0.7, 1.0 * isc, 0.55 * c, kSrc);
    } else if (som.find("mesomorph") != std::string::npos || som == "athletic" || som == "muscular") {
      if (!ev.body_fat_frac.present) ev.body_fat_frac = make_obs(bbf - 0.025, 0.045 * isc, 0.60 * c, kSrc);
      ev.frame_scale = make_obs(1.06, 0.065 * isc, 0.60 * c, kSrc);
      ev.smmi = make_obs(bsm + 1.15, 0.95 * isc, 0.68 * c, kSrc);
    } else if (som.find("endomorph") != std::string::npos || som == "full_figured" || som == "heavy") {
      if (!ev.body_fat_frac.present) ev.body_fat_frac = make_obs(bbf + 0.11, 0.055 * isc, 0.62 * c, kSrc);
      ev.frame_scale = make_obs(1.08, 0.070 * isc, 0.58 * c, kSrc);
    } else if (som == "hourglass") {
      ev.waist_taper = make_obs(0.58, 0.25 * isc, 0.72 * c, kSrc);
      ev.gynoid_android = make_obs(-0.25, 0.28 * isc, 0.64 * c, kSrc);
    } else if (som == "pear" || som == "gynoid" || som == "curvy") {
      ev.gynoid_android = make_obs(-0.55, 0.25 * isc, 0.70 * c, kSrc);
      ev.thigh_full = make_obs(1.14, 0.11 * isc, 0.64 * c, kSrc);
      ev.glute_proj = make_obs(1.18, 0.13 * isc, 0.66 * c, kSrc);
    } else if (som == "apple" || som == "android") {
      ev.gynoid_android = make_obs(0.52, 0.26 * isc, 0.68 * c, kSrc);
      ev.waist_taper = make_obs(-0.42, 0.26 * isc, 0.66 * c, kSrc);
    }
  }
  if (vlm.muscularity_01 >= 0.0f) ev.smmi = make_obs(clampd((is_male ? 9.2 : 7.4) + (clamp01f(vlm.muscularity_01) - 0.45) * 4.4, 5.2, 13.6), 0.75 * isc, 0.76 * c, kSrc);
  if (vlm.frame_width_01 >= 0.0f) ev.frame_scale = make_obs(clampd(0.84 + 0.36 * clamp01f(vlm.frame_width_01), 0.80, 1.25), 0.055 * isc, 0.74 * c, kSrc);
  if (vlm.waist_definition_01 >= 0.0f) ev.waist_taper = make_obs(clampd(-0.70 + 1.55 * clamp01f(vlm.waist_definition_01), -1.0, 1.0), 0.24 * isc, 0.74 * c, kSrc);
  if (vlm.glute_prominence_01 >= 0.0f) ev.glute_proj = make_obs(clampd(0.72 + 0.74 * clamp01f(vlm.glute_prominence_01), 0.65, 1.55), 0.13 * isc, 0.74 * c, kSrc);
  if (!is_male) {
    if (vlm.breast_volume_grade >= 0.0f) ev.breast_vol = make_obs(clampd(0.50 + 1.35 * clamp01f(vlm.breast_volume_grade), 0.45, 2.00), 0.16 * isc, 0.76 * c, kSrc);
    if (vlm.breast_ptosis_grade >= 0.0f) ev.breast_ptosis = make_obs(clampd(-0.25 + 0.55 * clampf(vlm.breast_ptosis_grade, 0.0f, 3.0f), -0.50, 1.50), 0.22 * isc, 0.74 * c, kSrc);
    if (vlm.breast_upper_pole_01 >= 0.0f) ev.breast_upper = make_obs(clampd(-0.85 + 1.70 * clamp01f(vlm.breast_upper_pole_01), -1.0, 1.0), 0.26 * isc, 0.72 * c, kSrc);
  }

  const std::string fs = to_lower_slug(vlm.face_shape);
  if (fs == "round") { ev.face_width = make_obs(0.45, 0.30 * isc, 0.65 * c, kSrc); ev.face_length = make_obs(-0.35, 0.30 * isc, 0.65 * c, kSrc); }
  else if (fs == "square") { ev.face_width = make_obs(0.32, 0.30 * isc, 0.65 * c, kSrc); ev.jaw_width = make_obs(0.58, 0.26 * isc, 0.72 * c, kSrc); }
  else if (fs == "heart" || fs == "triangular") { ev.cheek_width = make_obs(0.40, 0.30 * isc, 0.65 * c, kSrc); ev.jaw_width = make_obs(-0.48, 0.28 * isc, 0.70 * c, kSrc); }
  else if (fs == "diamond") { ev.cheek_width = make_obs(0.55, 0.28 * isc, 0.70 * c, kSrc); ev.jaw_width = make_obs(-0.32, 0.30 * isc, 0.65 * c, kSrc); }
  else if (fs == "oblong" || fs == "long") { ev.face_length = make_obs(0.52, 0.28 * isc, 0.70 * c, kSrc); ev.face_width = make_obs(-0.25, 0.30 * isc, 0.64 * c, kSrc); }
  else if (fs == "oval") { ev.face_width = make_obs(0.0, 0.30 * isc, 0.62 * c, kSrc); ev.jaw_width = make_obs(-0.08, 0.30 * isc, 0.62 * c, kSrc); }

  struct ToneEntry { std::string_view slug; double ita; };
  static constexpr ToneEntry kTones[] = {
      {"very_fair", 60.0}, {"porcelain", 60.0}, {"fitzpatrick_1", 60.0},
      {"fair", 48.0}, {"light", 48.0}, {"fitzpatrick_2", 48.0},
      {"light_medium", 34.0}, {"fitzpatrick_3", 34.0},
      {"medium", 20.0}, {"olive", 20.0}, {"tan", 20.0}, {"fitzpatrick_4", 20.0},
      {"brown", -8.0}, {"dark_brown", -8.0}, {"fitzpatrick_5", -8.0},
      {"deep_brown", -40.0}, {"deep", -40.0}, {"fitzpatrick_6", -40.0}};
  const std::string sk = to_lower_slug(vlm.skin_tone);
  for (const auto& t : kTones) {
    if (sk == t.slug) {
      const double mel = clampd(0.018 + 0.375 * std::pow(clampd((66.0 - t.ita) / 121.0, 0.0, 1.0), 1.65), 0.012, 0.430);
      ev.skin_ita_deg = make_obs(t.ita, 9.0 * isc, 0.72 * c, kSrc);
      ev.skin_eumelanin = make_obs(mel, 0.045 * isc, 0.72 * c, kSrc);
      break;
    }
  }
  float iris_mel = 0.08f;
  if (parse_iris_slug(vlm.eye_color, ev.iris_preset, iris_mel)) {
    ev.has_iris_preset = true;
    ev.iris_melanin = make_obs(iris_mel, 0.12 * isc, 0.74 * c, kSrc);
  }
  struct HairColEntry { std::string_view slug; double eu; double ph; double gr; };
  static constexpr HairColEntry kHairCols[] = {
      {"platinum", 0.06, 0.08, -1.0}, {"blonde", 0.16, 0.22, -1.0}, {"blond", 0.16, 0.22, -1.0},
      {"strawberry_blonde", 0.18, 0.56, -1.0}, {"ginger", 0.20, 0.85, -1.0}, {"red", 0.20, 0.85, -1.0},
      {"copper", 0.20, 0.85, -1.0}, {"auburn", 0.44, 0.65, -1.0}, {"light_brown", 0.36, 0.20, -1.0},
      {"dark_blonde", 0.36, 0.20, -1.0}, {"chestnut", 0.58, 0.20, -1.0}, {"brown", 0.58, 0.20, -1.0},
      {"dark_brown", 0.78, 0.08, -1.0}, {"black", 0.94, 0.02, -1.0}, {"jet_black", 0.94, 0.02, -1.0},
      {"silver_gray", 0.25, 0.05, 0.72}, {"gray", 0.25, 0.05, 0.72}, {"grey", 0.25, 0.05, 0.72}, {"white", 0.08, 0.02, 0.96}};
  const std::string hc = to_lower_slug(vlm.hair_color);
  for (const auto& h : kHairCols) {
    if (hc == h.slug) {
      ev.hair_eumelanin = make_obs(h.eu, 0.14 * isc, 0.74 * c, kSrc);
      ev.hair_pheomelanin = make_obs(h.ph, 0.16 * isc, 0.70 * c, kSrc);
      if (h.gr >= 0.0) ev.hair_graying = make_obs(h.gr, 0.15 * isc, 0.78 * c, kSrc);
      break;
    }
  }
  if (vlm.hair_length_cm >= 0.5f && vlm.hair_length_cm <= 90.0f) ev.hair_length_cm = make_obs(vlm.hair_length_cm, 5.5 * isc, 0.78 * c, kSrc);
  if (parse_curl_slug_inline(vlm.hair_curl_slug, ev.hair_curl)) ev.has_hair_curl = true;
  if (parse_hairline_slug_inline(vlm.hairline_shape_slug, ev.hairline)) ev.has_hairline = true;
  if (vlm.brow_arch_01 >= 0.0f) ev.brow_arch_01 = make_obs(clamp01f(vlm.brow_arch_01), 0.18 * isc, 0.72 * c, kSrc);
  if (vlm.brow_thickness_01 >= 0.0f) ev.brow_thickness_01 = make_obs(clamp01f(vlm.brow_thickness_01), 0.18 * isc, 0.72 * c, kSrc);
  if (vlm.lip_fullness_01 >= 0.0f) {
    const double lf = clampd((clamp01f(vlm.lip_fullness_01) - 0.50) * 2.0, -1.0, 1.0);
    ev.upper_lip = make_obs(lf * 0.92, 0.28 * isc, 0.70 * c, kSrc);
    ev.lower_lip = make_obs(lf, 0.28 * isc, 0.70 * c, kSrc);
  }
  if (vlm.cheekbone_prominence_01 >= 0.0f) ev.cheek_width = make_obs(clampd((clamp01f(vlm.cheekbone_prominence_01) - 0.50) * 2.0, -1.0, 1.0), 0.28 * isc, 0.70 * c, kSrc);
  if (vlm.freckle_intensity_01 >= 0.0f) ev.freckle_01 = make_obs(clamp01f(vlm.freckle_intensity_01), 0.16 * isc, 0.74 * c, kSrc);
  if (vlm.skin_aging_01 >= 0.0f) ev.wrinkle_scale = make_obs(clampd(0.45 + 1.35 * clamp01f(vlm.skin_aging_01), 0.2, 2.0), 0.22 * isc, 0.72 * c, kSrc);
  if (vlm.skin_oiliness_01 >= 0.0f) ev.skin_oiliness_01 = make_obs(clamp01f(vlm.skin_oiliness_01), 0.18 * isc, 0.68 * c, kSrc);
  if (vlm.beard_grooming_01 >= 0.0f) ev.beard_01 = make_obs(clamp01f(vlm.beard_grooming_01), 0.15 * isc, 0.78 * c, kSrc);
  return ev;
}

inline float compute_cloud_symmetry_rms_mm(
    const std::vector<std::array<float, 3>>& verts, float sc, float x_mid, float y_min, float y_max) noexcept {
  if (verts.size() < 16u || y_max <= y_min + 1e-4f) return 0.0f;
  constexpr size_t kB = 24u;
  std::array<float, kB> ml{}, mr{}, zl{}, zr{};
  std::array<int, kB> cl{}, cr{};
  const float inv = static_cast<float>(kB) / (y_max - y_min);
  for (const auto& v : verts) {
    const size_t b = static_cast<size_t>(std::clamp(static_cast<int>((v[1] * sc - y_min) * inv), 0, static_cast<int>(kB - 1u)));
    const float dx = v[0] * sc - x_mid, z = v[2] * sc;
    if (std::fabs(dx) < 0.002f) continue;  // Exclude sagittal midline vertices from L/R split
    if (dx > 0.0f) { if (cl[b] == 0 || dx > ml[b]) ml[b] = dx; zl[b] += z; ++cl[b]; }
    else { if (cr[b] == 0 || -dx > mr[b]) mr[b] = -dx; zr[b] += z; ++cr[b]; }
  }
  double sq = 0.0; int n = 0;
  for (size_t b = 0u; b < kB; ++b) {
    if (cl[b] > 0 && cr[b] > 0) {
      const double dx_mm = static_cast<double>(ml[b] - mr[b]) * 1000.0;
      const double dz_mm = static_cast<double>(zl[b] / cl[b] - zr[b] / cr[b]) * 1000.0;
      sq += dx_mm * dx_mm + dz_mm * dz_mm; ++n;
    }
  }
  return (n > 0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(n))) : 0.0f;
}

inline bool slice_extent_3d(
    const std::vector<std::array<float, 3>>& verts, float sc, float y0, float y1, float xcap,
    float& out_w, float& out_d, float& out_z0, float& out_z1) noexcept {
  float xa = 1e9f, xb = -1e9f, za = 1e9f, zb = -1e9f;
  size_t cnt = 0u;
  for (const auto& v : verts) {
    const float y = v[1] * sc;
    if (y < y0 || y > y1) continue;
    const float x = v[0] * sc;
    if (xcap > 0.0f && std::fabs(x) > xcap) continue;
    const float z = v[2] * sc;
    xa = std::min(xa, x); xb = std::max(xb, x); za = std::min(za, z); zb = std::max(zb, z);
    ++cnt;
  }
  if (cnt < 4u) return false;
  out_w = std::max(0.0f, xb - xa); out_d = std::max(0.0f, zb - za); out_z0 = za; out_z1 = zb;
  return true;
}

inline BackendEstimateVector run_mesh3d_fitter_backend(
    const Mesh3DScanObservation& obs, bool is_male, Mesh3DFitMetrics& m) noexcept {
  BackendEstimateVector ev{};
  m = Mesh3DFitMetrics{};
  if (!obs.enabled) return ev;
  constexpr EstimationBackend kSrc = EstimationBackend::Mesh3DScan;
  const float sc = (obs.scan_unit_scale > 1e-6f && std::isfinite(obs.scan_unit_scale)) ? obs.scan_unit_scale : 1.0f;
  const double conf = clampd(obs.scan_confidence_01, 0.25, 0.99), nf = clampd(obs.scan_noise_mm / 1.5, 0.5, 4.0);

  m.body_vertex_count = obs.body_vertices_m.size();
  if (!obs.body_vertices_m.empty() || obs.body_landmarks.valid) {
    m.has_body_3d = true;
    if (!obs.body_vertices_m.empty()) {
      float y0 = 1e9f, y1 = -1e9f, xs = 0.0f;
      for (const auto& v : obs.body_vertices_m) { y0 = std::min(y0, v[1] * sc); y1 = std::max(y1, v[1] * sc); xs += v[0] * sc; }
      m.measured_height_m = std::max(0.0f, y1 - y0);
      m.body_symmetry_rms_mm = compute_cloud_symmetry_rms_mm(obs.body_vertices_m, sc, xs / static_cast<float>(obs.body_vertices_m.size()), y0, y1);
      const float h = m.measured_height_m;
      if (h >= 1.30f && h <= 2.35f) {
        float w = 0.0f, d = 0.0f, z0 = 0.0f, z1 = 0.0f, cz1 = 0.0f, wz0 = 0.0f, hz0 = 0.0f, bw = 1e9f, bh = 0.0f, bhw = 0.0f;
        if (slice_extent_3d(obs.body_vertices_m, sc, y0 + 0.795f * h, y0 + 0.835f * h, 0.0f, w, d, z0, z1)) m.biacromial_width_mm = w * 1000.0f;
        if (slice_extent_3d(obs.body_vertices_m, sc, y0 + 0.695f * h, y0 + 0.735f * h, 0.24f, w, d, z0, z1)) { m.chest_circumference_mm = ramanujan_circumference_mm(w, d); cz1 = z1; }
        if (slice_extent_3d(obs.body_vertices_m, sc, y0 + 0.640f * h, y0 + 0.675f * h, 0.22f, w, d, z0, z1) && cz1 > z1) m.bust_projection_mm = (cz1 - z1) * 1000.0f;
        for (int k = 0; k < 5; ++k) {
          const float fw = 0.575f + 0.013f * static_cast<float>(k), fh = 0.485f + 0.013f * static_cast<float>(k);
          if (slice_extent_3d(obs.body_vertices_m, sc, y0 + (fw - 0.012f) * h, y0 + (fw + 0.012f) * h, 0.22f, w, d, z0, z1)) {
            const float c = ramanujan_circumference_mm(w, d); if (c < bw) { bw = c; wz0 = z0; }
          }
          if (slice_extent_3d(obs.body_vertices_m, sc, y0 + (fh - 0.012f) * h, y0 + (fh + 0.012f) * h, 0.26f, w, d, z0, z1)) {
            const float c = ramanujan_circumference_mm(w, d); if (c > bh) { bh = c; bhw = w * 1000.0f; hz0 = z0; }
          }
        }
        if (bw < 1e8f) m.waist_circumference_mm = bw;
        if (bh > 10.0f) {
          m.hip_circumference_mm = bh;
          if (bhw > 10.0f && m.biacromial_width_mm > 10.0f) m.shoulder_to_hip_ratio = m.biacromial_width_mm / bhw;
          if (wz0 > hz0) m.glute_projection_mm = (wz0 - hz0) * 1000.0f;
        }
      }
    }
    if (obs.body_landmarks.valid) {
      const auto& bl = obs.body_landmarks;
      const float lh = (bl.vertex_top[1] - bl.sole_bottom[1]) * sc;
      if (lh >= 1.30f && lh <= 2.35f) m.measured_height_m = lh;
      const float bi = dist3d(bl.acromion_left, bl.acromion_right) * sc * 1000.0f, hw = dist3d(bl.hip_left, bl.hip_right) * sc * 1000.0f;
      if (bi > 200.0f) m.biacromial_width_mm = bi;
      if (bi > 200.0f && hw > 200.0f) m.shoulder_to_hip_ratio = bi / hw;
      const float cr = (bl.crotch_perineum[1] - bl.sole_bottom[1]) * sc;
      if (m.measured_height_m > 1.0f && cr > 0.45f) m.leg_to_height_ratio = cr / m.measured_height_m;
    }
    if (m.waist_circumference_mm > 200.0f && m.hip_circumference_mm > 300.0f) m.waist_to_hip_ratio = m.waist_circumference_mm / m.hip_circumference_mm;
    if (m.measured_height_m >= 1.35f && m.measured_height_m <= 2.30f) {
      ev.height_m = make_obs(m.measured_height_m, 0.006 * nf, 0.96 * conf, kSrc);
      if (m.biacromial_width_mm > 240.0f)
        ev.frame_scale = make_obs(clampd(m.biacromial_width_mm / ((is_male ? 0.235 : 0.214) * m.measured_height_m * 1000.0), 0.80, 1.25), 0.025 * nf, 0.92 * conf, kSrc);
      if (m.waist_circumference_mm > 450.0f)
        ev.body_fat_frac = make_obs(clampd((is_male ? 0.155 : 0.225) + ((m.waist_circumference_mm * 0.001 / m.measured_height_m) - 0.455) * 1.15, 0.06, 0.55), 0.024 * nf, 0.90 * conf, kSrc);
    }
    if (m.waist_to_hip_ratio > 0.55f && m.waist_to_hip_ratio < 1.15f) {
      const double rw = is_male ? 0.86 : 0.73;
      ev.waist_taper = make_obs(clampd((rw - m.waist_to_hip_ratio) / 0.11, -1.0, 1.0), 0.14 * nf, 0.92 * conf, kSrc);
      ev.gynoid_android = make_obs(clampd((m.waist_to_hip_ratio - rw) / 0.13, -1.0, 1.0), 0.16 * nf, 0.90 * conf, kSrc);
    }
    if (m.glute_projection_mm > 5.0f) ev.glute_proj = make_obs(clampd(1.0 + (m.glute_projection_mm - 48.0) / 72.0, 0.65, 1.55), 0.08 * nf, 0.88 * conf, kSrc);
    if (!is_male && m.bust_projection_mm > 5.0f) ev.breast_vol = make_obs(clampd(0.55 + (m.bust_projection_mm / 58.0) * 0.65, 0.45, 2.00), 0.10 * nf, 0.88 * conf, kSrc);
  }

  m.head_vertex_count = obs.head_vertices_m.size();
  if (!obs.head_vertices_m.empty() || obs.head_landmarks.valid) {
    m.has_head_3d = true;
    if (!obs.head_vertices_m.empty()) {
      float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, z0 = 1e9f, z1 = -1e9f, xs = 0.0f;
      for (const auto& v : obs.head_vertices_m) {
        const float x = v[0] * sc, y = v[1] * sc, z = v[2] * sc;
        x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); z0 = std::min(z0, z); z1 = std::max(z1, z); xs += x;
      }
      m.cranial_width_mm = (x1 - x0) * 1000.0f;
      m.cranial_length_mm = (z1 - z0) * 1000.0f;
      if (m.cranial_length_mm > 80.0f) m.cephalic_index = 100.0f * m.cranial_width_mm / m.cranial_length_mm;
      m.head_symmetry_rms_mm = compute_cloud_symmetry_rms_mm(obs.head_vertices_m, sc, xs / static_cast<float>(obs.head_vertices_m.size()), y0, y1);
    }
    if (obs.head_landmarks.valid) {
      const auto& hl = obs.head_landmarks;
      m.ipd_mm = dist3d(hl.eye_left, hl.eye_right) * sc * 1000.0f;
      m.bizygomatic_width_mm = dist3d(hl.zygion_left, hl.zygion_right) * sc * 1000.0f;
      m.bigonial_width_mm = dist3d(hl.gonion_left, hl.gonion_right) * sc * 1000.0f;
      m.facial_height_mm = dist3d(hl.nasion, hl.chin_menton) * sc * 1000.0f;
      m.nose_length_mm = dist3d(hl.nasion, hl.subnasale) * sc * 1000.0f;
      m.nose_projection_mm = std::fabs((hl.nose_tip[2] - hl.subnasale[2]) * sc * 1000.0f);
      m.chin_projection_mm = (hl.chin_menton[2] - hl.subnasale[2]) * sc * 1000.0f;
      const float mw = dist3d(hl.mouth_left, hl.mouth_right) * sc * 1000.0f;
      if (m.bizygomatic_width_mm > 80.0f) ev.face_width = make_obs(clampd((m.bizygomatic_width_mm - (is_male ? 142.0 : 134.0)) / 14.0, -1.0, 1.0), 0.12 * nf, 0.94 * conf, kSrc);
      if (m.bigonial_width_mm > 60.0f) ev.jaw_width = make_obs(clampd((m.bigonial_width_mm - (is_male ? 108.0 : 96.0)) / 12.0, -1.0, 1.0), 0.12 * nf, 0.94 * conf, kSrc);
      if (m.facial_height_mm > 70.0f) ev.face_length = make_obs(clampd((m.facial_height_mm - (is_male ? 122.0 : 114.0)) / 14.0, -1.0, 1.0), 0.12 * nf, 0.92 * conf, kSrc);
      if (m.nose_length_mm > 25.0f) ev.nose_length = make_obs(clampd((m.nose_length_mm - 51.0) / 8.0, -1.0, 1.0), 0.14 * nf, 0.92 * conf, kSrc);
      if (mw > 25.0f) ev.mouth_width = make_obs(clampd((mw - 51.0) / 7.5, -1.0, 1.0), 0.14 * nf, 0.90 * conf, kSrc);
      ev.chin_proj = make_obs(clampd((m.chin_projection_mm + 4.0) / 12.0, -1.0, 1.0), 0.15 * nf, 0.90 * conf, kSrc);
    }
  }
  return ev;
}

inline HumanSnpPanel infer_snps_from_phenotype(
    double ita, double s_ph, double i_mel, double h_eu, double h_ph, double freck,
    HairCurlClass curl, AncestryCluster anc, double smmi, double bf, bool is_male) noexcept {
  HumanSnpPanel s{};
  s.rs12913832_herc2_g = (i_mel < 0.14) ? 2u : ((i_mel < 0.42) ? 1u : 0u);
  s.rs1800407_oca2_t = (i_mel >= 0.15 && i_mel <= 0.44) ? 1u : 0u;
  s.rs1426654_slc24a5_a = (ita > 18.0) ? 2u : ((ita > -18.0) ? 1u : 0u);
  s.rs16891982_slc45a2_g = (ita > 36.0) ? 2u : ((ita > 12.0) ? 1u : 0u);
  s.rs1805007_mc1r_t = (h_ph > 0.62) ? 2u : ((h_ph > 0.34 || s_ph > 0.085) ? 1u : 0u);
  s.rs1805008_mc1r_t = (h_ph > 0.72 || freck > 0.65) ? 1u : 0u;
  s.rs12203592_irf4_t = (freck > 0.55) ? 2u : ((freck > 0.20) ? 1u : 0u);
  s.rs12821256_kitlg_c = (h_eu < 0.22) ? 2u : ((h_eu < 0.42) ? 1u : 0u);
  s.rs1042602_tyr_a = (ita > 42.0) ? 2u : ((ita > 22.0) ? 1u : 0u);
  s.rs12896399_slc24a4_t = (i_mel < 0.25 && h_eu < 0.35) ? 2u : 1u;
  const bool ea = (anc == AncestryCluster::EastAsian || anc == AncestryCluster::SoutheastAsian ||
                   anc == AncestryCluster::IndigenousAmericas || anc == AncestryCluster::IndigenousCircumpolar);
  s.rs3827760_edar_g = ea ? 2u : 0u;
  const uint8_t ci = static_cast<uint8_t>(curl);
  s.rs11803731_tchh_t = (ci <= 2u) ? 0u : ((ci <= 5u) ? 1u : 2u);
  s.rs17646946_prss53_a = (ci >= 6u) ? 2u : ((ci >= 3u) ? 1u : 0u);
  s.rs4864809_pax3_a = (ita > 25.0) ? 1u : 0u;
  s.rs1815739_actn3_c = (smmi > (is_male ? 10.0 : 8.2)) ? 2u : ((smmi < (is_male ? 8.4 : 6.6)) ? 0u : 1u);
  s.rs9939609_fto_a = (bf > (is_male ? 0.245 : 0.305)) ? 2u : ((bf > (is_male ? 0.195 : 0.255)) ? 1u : 0u);
  s.rs1229984_adh1b_t = ea ? 1u : 0u;
  return s;
}

inline void enforce_censored_inline(BodyGenome& genome, AppearanceControlsSpec& ap) noexcept {
  if (!is_censored_edition()) return;
  if (genome.clothing == ClothingPreset::Unclothed) genome.clothing = ClothingPreset::UnderwearOnly;
  if (genome.garment_presentation == GarmentPresentationMode::Unclothed) genome.garment_presentation = GarmentPresentationMode::ClothedVisible;
  auto& p = ap.pubic_hair;
  p.shape_preset = PubicHairShapePreset::BareShaved;
  p.density_01 = p.abundance_01 = p.length_mm = p.superior_extent_01 = p.lateral_width_01 = 0.0f;
  p.labial_inferior_extent_01 = p.center_offset_x_mm = p.vertical_offset_mm = p.melanin_shift = 0.0f;
  p.edge_feathering_01 = p.inguinal_thigh_spread_01 = p.perianal_posterior_extent_01 = p.stubble_regrowth_01 = 0.0f;
  p.graying_01 = -1.0f; p.custom_mask.fill(0u); p.custom_mask_active = false;
  ap.mammary_detail = {34.0f, 0.0f, 10.0f, 2.0f, 0.0f};
}

template <typename T> struct JsonFloatBind { std::string_view key; float T::*ptr; };
template <typename T> struct JsonStrBind { std::string_view key; std::string T::*ptr; };

template <typename T, size_t N>
inline bool match_float_bind(MiniJsonReader& r, std::string_view k, T& obj, const JsonFloatBind<T> (&tbl)[N], bool& hit) noexcept {
  for (const auto& b : tbl) if (k == b.key) { hit = true; return r.parse_float(obj.*(b.ptr)); }
  hit = false; return true;
}

template <typename T, size_t N>
inline bool match_str_bind(MiniJsonReader& r, std::string_view k, T& obj, const JsonStrBind<T> (&tbl)[N], bool& hit) {
  for (const auto& b : tbl) if (k == b.key) { hit = true; return r.parse_string(obj.*(b.ptr)); }
  hit = false; return true;
}

}  // namespace photo_estimator_detail

// ================================================================================================
// 5. Public Parsers: OBJ Vertex Cloud, VLM Descriptor JSON & Algorithmic Observation JSON
// ================================================================================================

[[nodiscard]] inline bool parse_obj_vertex_cloud(
    std::string_view obj_text, std::vector<std::array<float, 3>>& out_verts, float unit_scale = 1.0f) {
  out_verts.clear();
  if (!std::isfinite(unit_scale) || unit_scale <= 0.0f) return false;
  for (size_t pos = 0u; pos < obj_text.size();) {
    const size_t eol = std::min(obj_text.size(), obj_text.find('\n', pos));
    const std::string_view ln = obj_text.substr(pos, eol - pos);
    pos = (eol < obj_text.size()) ? (eol + 1u) : obj_text.size();
    if (ln.size() >= 6u && ln[0] == 'v' && (ln[1] == ' ' || ln[1] == '\t')) {
      std::istringstream iss(std::string(ln.substr(2u)));
      iss.imbue(std::locale::classic());
      float x = 0.0f, y = 0.0f, z = 0.0f;
      if ((iss >> x >> y >> z) && std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
        out_verts.push_back({x * unit_scale, y * unit_scale, z * unit_scale});
      }
    }
  }
  return !out_verts.empty();
}

[[nodiscard]] inline bool parse_vlm_descriptor_json(
    std::string_view json, VlmStructuredDescriptor& out, std::string* err = nullptr) {
  using namespace photo_estimator_detail;
  static constexpr JsonFloatBind<VlmStructuredDescriptor> kFloats[] = {
      {"age_years", &VlmStructuredDescriptor::age_years}, {"age", &VlmStructuredDescriptor::age_years},
      {"age_sigma_years", &VlmStructuredDescriptor::age_sigma_years}, {"sex_confidence_01", &VlmStructuredDescriptor::sex_confidence_01},
      {"ancestry_confidence_01", &VlmStructuredDescriptor::ancestry_confidence_01}, {"height_m", &VlmStructuredDescriptor::height_m},
      {"height_sigma_m", &VlmStructuredDescriptor::height_sigma_m}, {"body_fat_pct", &VlmStructuredDescriptor::body_fat_pct},
      {"body_fat_sigma_pct", &VlmStructuredDescriptor::body_fat_sigma_pct}, {"muscularity_01", &VlmStructuredDescriptor::muscularity_01},
      {"frame_width_01", &VlmStructuredDescriptor::frame_width_01}, {"waist_definition_01", &VlmStructuredDescriptor::waist_definition_01},
      {"glute_prominence_01", &VlmStructuredDescriptor::glute_prominence_01}, {"breast_volume_grade", &VlmStructuredDescriptor::breast_volume_grade},
      {"breast_ptosis_grade", &VlmStructuredDescriptor::breast_ptosis_grade}, {"breast_upper_pole_01", &VlmStructuredDescriptor::breast_upper_pole_01},
      {"hair_length_cm", &VlmStructuredDescriptor::hair_length_cm}, {"brow_arch_01", &VlmStructuredDescriptor::brow_arch_01},
      {"brow_thickness_01", &VlmStructuredDescriptor::brow_thickness_01}, {"lip_fullness_01", &VlmStructuredDescriptor::lip_fullness_01},
      {"cheekbone_prominence_01", &VlmStructuredDescriptor::cheekbone_prominence_01}, {"freckle_intensity_01", &VlmStructuredDescriptor::freckle_intensity_01},
      {"skin_aging_01", &VlmStructuredDescriptor::skin_aging_01}, {"skin_oiliness_01", &VlmStructuredDescriptor::skin_oiliness_01},
      {"beard_grooming_01", &VlmStructuredDescriptor::beard_grooming_01}, {"pubic_density_01", &VlmStructuredDescriptor::pubic_density_01},
      {"pubic_abundance_01", &VlmStructuredDescriptor::pubic_abundance_01}, {"pubic_coarseness_um", &VlmStructuredDescriptor::pubic_coarseness_um},
      {"pubic_curl_tightness_01", &VlmStructuredDescriptor::pubic_curl_tightness_01}, {"pubic_length_mm", &VlmStructuredDescriptor::pubic_length_mm},
      {"pubic_superior_extent_01", &VlmStructuredDescriptor::pubic_superior_extent_01}, {"pubic_lateral_width_01", &VlmStructuredDescriptor::pubic_lateral_width_01},
      {"pubic_edge_feathering_01", &VlmStructuredDescriptor::pubic_edge_feathering_01}, {"axillary_shaved_01", &VlmStructuredDescriptor::axillary_shaved_01},
      {"overall_confidence_01", &VlmStructuredDescriptor::overall_confidence_01}, {"confidence", &VlmStructuredDescriptor::overall_confidence_01}};
  static constexpr JsonStrBind<VlmStructuredDescriptor> kStrs[] = {
      {"model_tag", &VlmStructuredDescriptor::model_tag}, {"model", &VlmStructuredDescriptor::model_tag},
      {"sex", &VlmStructuredDescriptor::sex_slug}, {"sex_slug", &VlmStructuredDescriptor::sex_slug},
      {"ancestry", &VlmStructuredDescriptor::ancestry_slug}, {"ancestry_slug", &VlmStructuredDescriptor::ancestry_slug},
      {"somatotype", &VlmStructuredDescriptor::somatotype}, {"face_shape", &VlmStructuredDescriptor::face_shape},
      {"skin_tone", &VlmStructuredDescriptor::skin_tone}, {"eye_color", &VlmStructuredDescriptor::eye_color},
      {"hair_color", &VlmStructuredDescriptor::hair_color}, {"hair_style", &VlmStructuredDescriptor::hair_style},
      {"hair_curl", &VlmStructuredDescriptor::hair_curl_slug}, {"hair_curl_slug", &VlmStructuredDescriptor::hair_curl_slug},
      {"hairline_shape", &VlmStructuredDescriptor::hairline_shape_slug}, {"hairline_shape_slug", &VlmStructuredDescriptor::hairline_shape_slug},
      {"pubic_hair_style", &VlmStructuredDescriptor::pubic_hair_style}};

  VlmStructuredDescriptor tmp = out;
  tmp.enabled = true;
  MiniJsonReader r(json);
  auto on_k = [&](auto&& self, std::string_view k) -> bool {
    if (k == "is_adult") return r.parse_bool(tmp.is_adult);
    bool hit = false;
    if (!match_float_bind(r, k, tmp, kFloats, hit)) return false;
    if (hit) return true;
    if (!match_str_bind(r, k, tmp, kStrs, hit)) return false;
    if (hit) return true;
    if ((k == "demographics" || k == "body" || k == "face" || k == "hair" || k == "pubic_hair") && r.peek() == '{') {
      return r.parse_object([&](std::string_view nk) { return self(self, nk); });
    }
    return r.skip_value();
  };
  if (!r.parse_object([&](std::string_view k) { return on_k(on_k, k); }) || !r.at_end()) {
    if (err) *err = "Rejected: malformed VLM descriptor JSON.";
    return false;
  }
  if (!tmp.is_adult || (tmp.age_years >= 0.0f && !is_valid_adult_age(tmp.age_years))) {
    if (err) *err = "Rejected: VLM descriptor violates adult-only invariant (age must be in [18.0, 95.0]).";
    return false;
  }
  out = std::move(tmp);
  return true;
}

[[nodiscard]] inline bool parse_algorithmic_observation_json(
    std::string_view json, Algorithmic2DObservation& out, std::string* err = nullptr) {
  using namespace photo_estimator_detail;
  static constexpr JsonFloatBind<FacialKeyRatios2D> kFaceF[] = {
      {"ipd_px", &FacialKeyRatios2D::ipd_px}, {"bizygomatic_to_ipd", &FacialKeyRatios2D::bizygomatic_to_ipd},
      {"bigonial_to_bizygomatic", &FacialKeyRatios2D::bigonial_to_bizygomatic}, {"face_height_to_bizygomatic", &FacialKeyRatios2D::face_height_to_bizygomatic},
      {"nose_length_to_ipd", &FacialKeyRatios2D::nose_length_to_ipd}, {"nose_width_to_ipd", &FacialKeyRatios2D::nose_width_to_ipd},
      {"philtrum_to_ipd", &FacialKeyRatios2D::philtrum_to_ipd}, {"upper_lip_to_ipd", &FacialKeyRatios2D::upper_lip_to_ipd},
      {"lower_lip_to_ipd", &FacialKeyRatios2D::lower_lip_to_ipd}, {"mouth_width_to_ipd", &FacialKeyRatios2D::mouth_width_to_ipd},
      {"canthal_tilt_deg", &FacialKeyRatios2D::canthal_tilt_deg}, {"brow_arch_to_ipd", &FacialKeyRatios2D::brow_arch_to_ipd},
      {"chin_projection_ratio", &FacialKeyRatios2D::chin_projection_ratio}, {"landmark_quality_01", &FacialKeyRatios2D::landmark_quality_01}};
  static constexpr JsonFloatBind<BodySilhouetteRatios2D> kBodyF[] = {
      {"height_hint_m", &BodySilhouetteRatios2D::height_hint_m}, {"shoulder_to_hip_ratio", &BodySilhouetteRatios2D::shoulder_to_hip_ratio},
      {"waist_to_hip_ratio", &BodySilhouetteRatios2D::waist_to_hip_ratio}, {"waist_to_height_ratio", &BodySilhouetteRatios2D::waist_to_height_ratio},
      {"shoulder_to_height_ratio", &BodySilhouetteRatios2D::shoulder_to_height_ratio}, {"leg_to_height_ratio", &BodySilhouetteRatios2D::leg_to_height_ratio},
      {"thigh_to_hip_ratio", &BodySilhouetteRatios2D::thigh_to_hip_ratio}, {"bust_projection_to_chest_depth", &BodySilhouetteRatios2D::bust_projection_to_chest_depth},
      {"glute_projection_to_hip_depth", &BodySilhouetteRatios2D::glute_projection_to_hip_depth}, {"upper_arm_to_height_ratio", &BodySilhouetteRatios2D::upper_arm_to_height_ratio},
      {"silhouette_quality_01", &BodySilhouetteRatios2D::silhouette_quality_01}};
  static constexpr JsonFloatBind<ColorimetrySamples2D> kColF[] = {
      {"freckle_contrast_01", &ColorimetrySamples2D::freckle_contrast_01},
      {"skin_specular_oiliness_01", &ColorimetrySamples2D::skin_specular_oiliness_01},
      {"wrinkle_energy_01", &ColorimetrySamples2D::wrinkle_energy_01},
      {"white_balance_confidence_01", &ColorimetrySamples2D::white_balance_confidence_01}};

  Algorithmic2DObservation tmp = out;
  tmp.enabled = true;
  MiniJsonReader r(json);
  const bool ok = r.parse_object([&](std::string_view sect) -> bool {
    if (sect == "source_tool" || sect == "backend_tag") return r.parse_string(tmp.backend_tag);
    if (sect == "facial_ratios" && r.peek() == '{') {
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "has_ratios") return r.parse_bool(tmp.facial_ratios.has_ratios);
        bool hit = false;
        const bool res = match_float_bind(r, k, tmp.facial_ratios, kFaceF, hit);
        return hit ? res : r.skip_value();
      });
    }
    if (sect == "body_silhouette" && r.peek() == '{') {
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "has_silhouette") return r.parse_bool(tmp.body_silhouette.has_silhouette);
        bool hit = false;
        const bool res = match_float_bind(r, k, tmp.body_silhouette, kBodyF, hit);
        return hit ? res : r.skip_value();
      });
    }
    if (sect == "colorimetry" && r.peek() == '{') {
      auto& c = tmp.colorimetry;
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "has_skin_rgb") return r.parse_bool(c.has_skin_rgb);
        if (k == "skin_srgb") return r.parse_float3(c.skin_srgb);
        if (k == "has_hair_rgb") return r.parse_bool(c.has_hair_rgb);
        if (k == "hair_root_srgb") return r.parse_float3(c.hair_root_srgb);
        if (k == "has_hair_tip_rgb") return r.parse_bool(c.has_hair_tip_rgb);
        if (k == "hair_tip_srgb") return r.parse_float3(c.hair_tip_srgb);
        if (k == "has_iris_rgb") return r.parse_bool(c.has_iris_rgb);
        if (k == "iris_srgb") return r.parse_float3(c.iris_srgb);
        bool hit = false;
        const bool res = match_float_bind(r, k, c, kColF, hit);
        return hit ? res : r.skip_value();
      });
    }
    return r.skip_value();
  });
  if (!ok || !r.at_end()) { if (err) *err = "Rejected: malformed algorithmic 2D observation JSON."; return false; }
  out = std::move(tmp);
  return true;
}

// ================================================================================================
// 6. Main Multi-Backend Inverse-Variance Bayesian Photo-to-Body Estimator & JSON Report
// ================================================================================================

[[nodiscard]] inline PhotoToBodyResult estimate_photo_to_body(const PhotoToBodyInput& input) {
  using namespace photo_estimator_detail;
  PhotoToBodyResult res{};

  if (input.age_hint_years >= 0.0 && (!std::isfinite(input.age_hint_years) || !is_valid_adult_age(input.age_hint_years))) {
    res.error_message = "Rejected: age_hint_years must be finite within adult bounds [18.0, 95.0].";
    return res;
  }
  if (input.vlm.enabled && (!input.vlm.is_adult ||
      (input.vlm.age_years >= 0.0f && (!std::isfinite(input.vlm.age_years) || !is_valid_adult_age(input.vlm.age_years))))) {
    res.error_message = "Rejected: VLM descriptor failed adult-only invariant [18.0, 95.0].";
    return res;
  }

  BiologicalSex sex = input.has_sex_hint ? input.sex_hint : BiologicalSex::Female;
  if (!input.has_sex_hint && input.vlm.enabled && !input.vlm.sex_slug.empty()) {
    const std::string ss = to_lower_slug(input.vlm.sex_slug);
    if (ss == "male" || ss == "m") sex = BiologicalSex::Male;
    else if (ss == "female" || ss == "f") sex = BiologicalSex::Female;
  }
  const bool is_male = (sex == BiologicalSex::Male);

  const BackendEstimateVector cv_ev = run_algorithmic_cv_backend(input.cv_2d, is_male);
  const BackendEstimateVector vlm_ev = run_vlm_semantic_backend(input.vlm, is_male);
  const BackendEstimateVector m3d_ev = run_mesh3d_fitter_backend(input.mesh_3d, is_male, res.mesh_metrics);

  if (input.cv_2d.enabled)   res.active_backends = res.active_backends | FitBackendMask::AlgorithmicCV;
  if (input.vlm.enabled)     res.active_backends = res.active_backends | FitBackendMask::VLM;
  if (input.mesh_3d.enabled) res.active_backends = res.active_backends | FitBackendMask::Mesh3D;

  res.provenance.reserve(32u);
  auto fuse = [&](const char* name, const char* unit, double pmu, double psig,
                  const MeasurementSample& cv, const MeasurementSample& vlm, const MeasurementSample& m3d,
                  double lo, double hi) -> FusedScalar {
    const FusedScalar f = fuse_scalar_bayesian(pmu, psig, cv, vlm, m3d, lo, hi, res.conflict_count);
    res.provenance.push_back({name, unit, f, pmu, cv.value, vlm.value, m3d.value,
                              cv.present && cv.confidence_01 > 1e-4, vlm.present && vlm.confidence_01 > 1e-4,
                              m3d.present && m3d.confidence_01 > 1e-4});
    return f;
  };

  const double p_age = (input.age_hint_years >= 18.0) ? input.age_hint_years : 26.0;
  const double p_h = (input.height_hint_m >= 1.35 && input.height_hint_m <= 2.30) ? input.height_hint_m : (is_male ? 1.78 : 1.66);
  const auto f_age    = fuse("age_years", "years", p_age, (input.age_hint_years >= 18.0) ? 1.5 : 14.0, cv_ev.age_years, vlm_ev.age_years, m3d_ev.age_years, 18.0, 95.0);
  const auto f_height = fuse("height_m", "m", p_h, (input.height_hint_m >= 1.35) ? 0.015 : 0.085, cv_ev.height_m, vlm_ev.height_m, m3d_ev.height_m, 1.35, 2.30);
  const auto f_frame  = fuse("skeletal_frame_scale", "ratio", 1.0, 0.09, cv_ev.frame_scale, vlm_ev.frame_scale, m3d_ev.frame_scale, 0.80, 1.25);
  const auto f_bf     = fuse("body_fat_fraction", "fraction", is_male ? 0.165 : 0.225, 0.085, cv_ev.body_fat_frac, vlm_ev.body_fat_frac, m3d_ev.body_fat_frac, 0.05, 0.58);
  const auto f_smmi   = fuse("skeletal_muscle_mass_index", "kg/m^2", is_male ? 9.2 : 7.4, 1.3, cv_ev.smmi, vlm_ev.smmi, m3d_ev.smmi, 4.8, 13.8);
  const auto f_waist  = fuse("waist_taper_bias", "z", 0.0, 0.45, cv_ev.waist_taper, vlm_ev.waist_taper, m3d_ev.waist_taper, -1.0, 1.0);
  const auto f_gyn    = fuse("gynoid_android_bias", "z", 0.0, 0.45, cv_ev.gynoid_android, vlm_ev.gynoid_android, m3d_ev.gynoid_android, -1.0, 1.0);
  const auto f_glute  = fuse("gluteal_projection_scale", "ratio", 1.0, 0.20, cv_ev.glute_proj, vlm_ev.glute_proj, m3d_ev.glute_proj, 0.65, 1.55);
  const auto f_thigh  = fuse("thigh_fullness_scale", "ratio", 1.0, 0.16, cv_ev.thigh_full, vlm_ev.thigh_full, m3d_ev.thigh_full, 0.75, 1.35);
  const auto f_bvol   = fuse("breast_volume_scale", "ratio", 1.0, 0.30, cv_ev.breast_vol, vlm_ev.breast_vol, m3d_ev.breast_vol, 0.45, 2.00);
  const auto f_bptos  = fuse("breast_ptosis_bias", "grade", 0.0, 0.40, cv_ev.breast_ptosis, vlm_ev.breast_ptosis, m3d_ev.breast_ptosis, -0.50, 1.50);
  const auto f_bup    = fuse("breast_upper_pole_bias", "z", 0.0, 0.45, cv_ev.breast_upper, vlm_ev.breast_upper, m3d_ev.breast_upper, -1.0, 1.0);
  const auto f_ita    = fuse("skin_ita_deg", "deg", 46.0, 22.0, cv_ev.skin_ita_deg, vlm_ev.skin_ita_deg, m3d_ev.skin_ita_deg, -55.0, 68.0);
  const auto f_smel   = fuse("skin_eumelanin_01", "fraction", 0.065, 0.10, cv_ev.skin_eumelanin, vlm_ev.skin_eumelanin, m3d_ev.skin_eumelanin, 0.012, 0.430);
  const auto f_spheo  = fuse("skin_pheomelanin_01", "fraction", 0.045, 0.05, cv_ev.skin_pheomelanin, vlm_ev.skin_pheomelanin, m3d_ev.skin_pheomelanin, 0.010, 0.200);
  const auto f_freck  = fuse("freckle_density_01", "0..1", 0.12, 0.28, cv_ev.freckle_01, vlm_ev.freckle_01, m3d_ev.freckle_01, 0.0, 1.0);
  const auto f_oil    = fuse("skin_oiliness_sheen_01", "0..1", 0.28, 0.25, cv_ev.skin_oiliness_01, vlm_ev.skin_oiliness_01, m3d_ev.skin_oiliness_01, 0.0, 1.0);
  const auto f_wrink  = fuse("wrinkle_depth_scale", "scale", 0.55 + 1.15 * clampd((f_age.mean - 25.0) / 63.0, 0.0, 1.0), 0.35, cv_ev.wrinkle_scale, vlm_ev.wrinkle_scale, m3d_ev.wrinkle_scale, 0.2, 2.0);
  const auto f_imel   = fuse("iris_stromal_melanin_01", "0..1", 0.25, 0.32, cv_ev.iris_melanin, vlm_ev.iris_melanin, m3d_ev.iris_melanin, 0.01, 1.0);
  const auto f_heu    = fuse("hair_eumelanin_01", "0..1", 0.42, 0.30, cv_ev.hair_eumelanin, vlm_ev.hair_eumelanin, m3d_ev.hair_eumelanin, 0.02, 0.98);
  const auto f_hph    = fuse("hair_pheomelanin_01", "0..1", 0.16, 0.25, cv_ev.hair_pheomelanin, vlm_ev.hair_pheomelanin, m3d_ev.hair_pheomelanin, 0.0, 0.95);
  const auto f_hgray  = fuse("hair_graying_01", "0..1", clampd((f_age.mean - 38.0) / 48.0, 0.0, 0.95), 0.30, cv_ev.hair_graying, vlm_ev.hair_graying, m3d_ev.hair_graying, 0.0, 1.0);
  const auto f_hlen   = fuse("scalp_hair_length_cm", "cm", is_male ? 11.0 : 34.0, 18.0, cv_ev.hair_length_cm, vlm_ev.hair_length_cm, m3d_ev.hair_length_cm, 0.5, 90.0);
  const auto f_fw     = fuse("face_width", "z", 0.0, 0.45, cv_ev.face_width, vlm_ev.face_width, m3d_ev.face_width, -1.0, 1.0);
  const auto f_fl     = fuse("face_length", "z", 0.0, 0.45, cv_ev.face_length, vlm_ev.face_length, m3d_ev.face_length, -1.0, 1.0);
  const auto f_jw     = fuse("jaw_width", "z", 0.0, 0.45, cv_ev.jaw_width, vlm_ev.jaw_width, m3d_ev.jaw_width, -1.0, 1.0);
  const auto f_chin   = fuse("chin_projection", "z", 0.0, 0.45, cv_ev.chin_proj, vlm_ev.chin_proj, m3d_ev.chin_proj, -1.0, 1.0);
  const auto f_cheek  = fuse("cheekbone_width", "z", 0.0, 0.45, cv_ev.cheek_width, vlm_ev.cheek_width, m3d_ev.cheek_width, -1.0, 1.0);
  const auto f_nosel  = fuse("nose_length", "z", 0.0, 0.45, cv_ev.nose_length, vlm_ev.nose_length, m3d_ev.nose_length, -1.0, 1.0);
  const auto f_nosew  = fuse("nose_width", "z", 0.0, 0.45, cv_ev.nose_width, vlm_ev.nose_width, m3d_ev.nose_width, -1.0, 1.0);
  const auto f_ulip   = fuse("upper_lip_fullness", "z", 0.0, 0.45, cv_ev.upper_lip, vlm_ev.upper_lip, m3d_ev.upper_lip, -1.0, 1.0);
  const auto f_llip   = fuse("lower_lip_fullness", "z", 0.0, 0.45, cv_ev.lower_lip, vlm_ev.lower_lip, m3d_ev.lower_lip, -1.0, 1.0);
  const auto f_mouthw = fuse("mouth_width", "z", 0.0, 0.45, cv_ev.mouth_width, vlm_ev.mouth_width, m3d_ev.mouth_width, -1.0, 1.0);
  const auto f_tilt   = fuse("canthal_tilt_deg", "deg", is_male ? 1.0 : 3.0, 3.0, cv_ev.canthal_tilt_deg, vlm_ev.canthal_tilt_deg, m3d_ev.canthal_tilt_deg, -8.0, 10.0);
  const auto f_barch  = fuse("eyebrow_arch_01", "0..1", is_male ? 0.35 : 0.56, 0.25, cv_ev.brow_arch_01, vlm_ev.brow_arch_01, m3d_ev.brow_arch_01, 0.0, 1.0);
  const auto f_bthk   = fuse("eyebrow_thickness_01", "0..1", is_male ? 0.64 : 0.48, 0.25, cv_ev.brow_thickness_01, vlm_ev.brow_thickness_01, m3d_ev.brow_thickness_01, 0.0, 1.0);

  const AncestryCluster anc = vlm_ev.has_ancestry
                                  ? vlm_ev.ancestry
                                  : (f_ita.mean < -15.0 ? AncestryCluster::SubSaharanAfrican
                                                        : f_ita.mean < 18.0 ? AncestryCluster::SouthAsian
                                                        : f_ita.mean < 34.0 ? AncestryCluster::SouthernMediterranean
                                                                            : AncestryCluster::NorthernNortheasternEuropean);
  IrisColorPreset iris_p = IrisColorPreset::Blue;
  if (cv_ev.has_iris_preset && (!vlm_ev.has_iris_preset || f_imel.weight_cv >= f_imel.weight_vlm)) iris_p = cv_ev.iris_preset;
  else if (vlm_ev.has_iris_preset) iris_p = vlm_ev.iris_preset;
  else iris_p = (f_imel.mean < 0.08) ? IrisColorPreset::Blue : (f_imel.mean < 0.14) ? IrisColorPreset::GreyBlue
              : (f_imel.mean < 0.30) ? IrisColorPreset::Green : (f_imel.mean < 0.46) ? IrisColorPreset::Hazel
              : (f_imel.mean < 0.72) ? IrisColorPreset::LightBrown : IrisColorPreset::DarkBrown;
  const HairCurlClass curl = vlm_ev.has_hair_curl ? vlm_ev.hair_curl
                             : ((anc == AncestryCluster::SubSaharanAfrican) ? HairCurlClass::Type4A : HairCurlClass::Type1B);
  const HairlineShape hline = vlm_ev.has_hairline ? vlm_ev.hairline
                              : ((is_male && f_age.mean >= 40.0) ? HairlineShape::RecededM
                                                                 : (is_male ? HairlineShape::Straight : HairlineShape::Oval));

  auto& fp = res.fit_profile;
  fp.schema_version = kCharacterFitProfileSchemaVersion;
  fp.profile_id = input.profile_id.empty() ? "auto_fitted_adult" : input.profile_id;
  fp.display_label = input.display_label.empty() ? "Auto-Fitted Adult" : input.display_label;
  fp.age_years = f_age.mean; fp.height_m = f_height.mean; fp.sex = sex; fp.ancestry = anc;
  fp.skeletal_frame_scale = f_frame.mean; fp.body_fat_fraction = f_bf.mean; fp.skeletal_muscle_mass_index = f_smmi.mean;
  fp.phenotype.waist_taper_bias = f_waist.mean; fp.phenotype.gynoid_android_bias = f_gyn.mean;
  fp.phenotype.gluteal_projection_scale = f_glute.mean; fp.phenotype.thigh_fullness_scale = f_thigh.mean;
  fp.phenotype.breast_volume_scale = is_male ? 1.0 : f_bvol.mean;
  fp.phenotype.breast_ptosis_bias = is_male ? 0.0 : f_bptos.mean;
  fp.phenotype.breast_upper_pole_bias = is_male ? 0.0 : f_bup.mean;

  fp.estimated_snps = infer_snps_from_phenotype(f_ita.mean, f_spheo.mean, f_imel.mean, f_heu.mean, f_hph.mean, f_freck.mean, curl, anc, f_smmi.mean, f_bf.mean, is_male);
  fp.markings.freckle_expression_01 = static_cast<float>(f_freck.mean);
  fp.markings.uv_tan_01 = clamp01f(static_cast<float>((48.0 - f_ita.mean) / 55.0) * 0.45f);

  fp.facial_identity.face_width = static_cast<float>(f_fw.mean); fp.facial_identity.face_length = static_cast<float>(f_fl.mean);
  fp.facial_identity.jaw_width = static_cast<float>(f_jw.mean); fp.facial_identity.chin_projection = static_cast<float>(f_chin.mean);
  fp.facial_identity.cheekbone_width = static_cast<float>(f_cheek.mean); fp.facial_identity.nose_length = static_cast<float>(f_nosel.mean);
  fp.facial_identity.nose_width = static_cast<float>(f_nosew.mean); fp.facial_identity.upper_lip_fullness = static_cast<float>(f_ulip.mean);
  fp.facial_identity.lower_lip_fullness = static_cast<float>(f_llip.mean); fp.facial_identity.mouth_width = static_cast<float>(f_mouthw.mean);
  fp.facial_identity.eye_tilt = clampf(static_cast<float>((f_tilt.mean - 2.0) / 6.0), -1.0f, 1.0f);

  fp.appearance.hairstyle_slug = input.vlm.hair_style.empty() ? "auto" : input.vlm.hair_style;
  fp.appearance.hair_curl = curl; fp.appearance.hair_eumelanin_01 = static_cast<float>(f_heu.mean);
  fp.appearance.hair_pheomelanin_01 = static_cast<float>(f_hph.mean); fp.appearance.hair_graying_01 = static_cast<float>(f_hgray.mean);
  if (input.cv_2d.enabled && input.cv_2d.colorimetry.has_hair_rgb) {
    fp.appearance.hair_root_rgb_srgb = normalize_srgb01(input.cv_2d.colorimetry.hair_root_srgb);
    fp.appearance.hair_tip_rgb_srgb = input.cv_2d.colorimetry.has_hair_tip_rgb ? normalize_srgb01(input.cv_2d.colorimetry.hair_tip_srgb) : fp.appearance.hair_root_rgb_srgb;
  }
  if (input.cv_2d.enabled && input.cv_2d.colorimetry.has_iris_rgb) fp.appearance.iris_rgb_srgb = normalize_srgb01(input.cv_2d.colorimetry.iris_srgb);
  fp.appearance.iris_color = iris_p; fp.appearance.iris_stromal_melanin_01 = static_cast<float>(f_imel.mean);
  fp.appearance.skin_ita_deg = static_cast<float>(f_ita.mean); fp.appearance.fitzpatrick_type = fitzpatrick_from_ita(f_ita.mean);
  fp.appearance.skin_eumelanin_01 = static_cast<float>(f_smel.mean); fp.appearance.skin_pheomelanin_01 = static_cast<float>(f_spheo.mean);
  fp.appearance.freckle_expression_01 = static_cast<float>(f_freck.mean); fp.appearance.uv_tan_01 = fp.markings.uv_tan_01;
  fp.appearance.eyebrow_density_01 = clamp01f(static_cast<float>(0.35 + 0.55 * f_bthk.mean));
  fp.appearance.beard_grooming_01 = is_male ? clamp01f(static_cast<float>(vlm_ev.beard_01.present ? vlm_ev.beard_01.value : 0.0)) : 0.0f;

  // Parametric residual RMS (mm) & sparse C2 Wendland RBF control anchors for 3D scans
  double sq_h = 0.0, sq_b = 0.0;
  int nh = 0, nb = 0;
  if (res.mesh_metrics.has_body_3d && res.mesh_metrics.measured_height_m > 1.0f) {
    const double dh = (res.mesh_metrics.measured_height_m - fp.height_m) * 1000.0;
    sq_b += dh * dh; ++nb;
    if (res.mesh_metrics.biacromial_width_mm > 200.0f) {
      const double pred = (is_male ? 0.235 : 0.214) * fp.height_m * 1000.0 * fp.skeletal_frame_scale;
      const double db = res.mesh_metrics.biacromial_width_mm - pred;
      sq_b += db * db; ++nb;
      if (std::fabs(db) > 1.5) {
        fp.body_surface_rbf.enabled = true;
        fp.body_surface_rbf.anchors.push_back({static_cast<float>(pred * 0.0005), static_cast<float>(0.815 * fp.height_m), 0.0f, 0.0f, static_cast<float>(db * 0.0005), 0.0f, 0.0f, 0.095f, ResidualRegionKind::Trunk});
      }
    }
    if (res.mesh_metrics.waist_circumference_mm > 400.0f) {
      const double pred_wc = (0.455 + (fp.body_fat_fraction - (is_male ? 0.155 : 0.225)) / 1.15) * fp.height_m * 1000.0;
      const double dwr = (res.mesh_metrics.waist_circumference_mm - pred_wc) / (2.0 * kPi);
      sq_b += dwr * dwr; ++nb;
      if (std::fabs(dwr) > 1.5) {
        fp.body_surface_rbf.enabled = true;
        fp.body_surface_rbf.anchors.push_back({0.11f, static_cast<float>(0.60 * fp.height_m), 0.0f, 0.0f, static_cast<float>(dwr * 0.001), 0.0f, static_cast<float>(dwr * 0.0007), 0.105f, ResidualRegionKind::Trunk});
      }
    }
    res.mesh_metrics.body_residual_rms_mm = (nb > 0) ? static_cast<float>(std::sqrt(sq_b / nb)) : 0.0f;
    fp.body_surface_rbf.rms_fit_error_mm = res.mesh_metrics.body_residual_rms_mm;
  }
  if (res.mesh_metrics.has_head_3d && res.mesh_metrics.bizygomatic_width_mm > 80.0f) {
    const double dbz = 0.5 * (res.mesh_metrics.bizygomatic_width_mm - ((is_male ? 142.0 : 134.0) + 14.0 * fp.facial_identity.face_width));
    sq_h += dbz * dbz; ++nh;
    if (res.mesh_metrics.bigonial_width_mm > 60.0f) {
      const double pred_bg = (is_male ? 108.0 : 96.0) + 12.0 * fp.facial_identity.jaw_width;
      const double dbg = 0.5 * (res.mesh_metrics.bigonial_width_mm - pred_bg);
      sq_h += dbg * dbg; ++nh;
      if (std::fabs(dbg) > 1.5) {
        fp.head_surface_rbf.enabled = true;
        fp.head_surface_rbf.anchors.push_back({static_cast<float>(pred_bg * 0.0005), -0.082f, 0.015f, 0.0f, static_cast<float>(dbg * 0.001), 0.0f, 0.0f, 0.045f, ResidualRegionKind::HeadFace});
      }
    }
    if (res.mesh_metrics.facial_height_mm > 70.0f) {
      const double dfh = res.mesh_metrics.facial_height_mm - ((is_male ? 122.0 : 114.0) + 14.0 * fp.facial_identity.face_length);
      sq_h += dfh * dfh; ++nh;
    }
    res.mesh_metrics.head_residual_rms_mm = (nh > 0) ? static_cast<float>(std::sqrt(sq_h / nh)) : 0.0f;
    fp.head_surface_rbf.rms_fit_error_mm = res.mesh_metrics.head_residual_rms_mm;
  }
  res.mesh_metrics.total_residual_rms_mm = (nh + nb > 0) ? static_cast<float>(std::sqrt((sq_h + sq_b) / static_cast<double>(nh + nb))) : 0.0f;
  res.residual_rms_mm = res.mesh_metrics.total_residual_rms_mm;

  double csum = 0.0; size_t cn = 0u;
  for (const auto& e : res.provenance) if (e.fused.contributing_mask != FitBackendMask::None) { csum += e.fused.confidence_01; ++cn; }
  res.overall_confidence_01 = (cn > 0u) ? clampd(csum / static_cast<double>(cn), 0.0, 0.995) : 0.0;
  fp.confidence = {static_cast<float>(0.5 * (f_age.confidence_01 + f_height.confidence_01)), static_cast<float>(f_smel.confidence_01),
                   static_cast<float>(f_imel.confidence_01), static_cast<float>(f_heu.confidence_01),
                   static_cast<float>(0.5 * (f_fw.confidence_01 + f_jw.confidence_01)), static_cast<float>(0.5 * (f_bf.confidence_01 + f_frame.confidence_01)),
                   res.mesh_metrics.has_head_3d ? clamp01f(input.mesh_3d.scan_confidence_01) : 0.0f,
                   res.mesh_metrics.has_body_3d ? clamp01f(input.mesh_3d.scan_confidence_01) : 0.0f, static_cast<float>(res.overall_confidence_01)};
  fp.provenance.active_backends = res.active_backends;
  fp.provenance.pipeline_version = "1.0.0";
  fp.provenance.cv_backend_tag = input.cv_2d.enabled ? input.cv_2d.backend_tag : "";
  fp.provenance.vlm_provider_tag = input.vlm.enabled ? input.vlm.model_tag : "";
  fp.provenance.mesh3d_generator_tag = input.mesh_3d.enabled ? input.mesh_3d.mesh_tag : "";
  fp.provenance.adult_age_verified = is_valid_adult_age(fp.age_years);
  fp.provenance.fusion_conflict_count = res.conflict_count;

  res.genome.age_years = fp.age_years; res.genome.height_m = fp.height_m; res.genome.sex = fp.sex; res.genome.ancestry = fp.ancestry;
  res.genome.skeletal_frame_scale = clampd(fp.skeletal_frame_scale, 0.80, 1.25);
  res.genome.skin_melanin_fraction = clampd(fp.appearance.skin_eumelanin_01, 0.01, 0.43);
  res.genome.iris_color = fp.appearance.iris_color;
  res.genome.iris_stromal_melanin = clampd(fp.appearance.iris_stromal_melanin_01, 0.01, 1.0);
  res.genome.hair_curl = fp.appearance.hair_curl;
  res.genome.metabolic.body_fat_fraction = clampd(fp.body_fat_fraction, 0.03, 0.65);
  res.genome.metabolic.skeletal_muscle_mass_index = clampd(fp.skeletal_muscle_mass_index, 4.5, 14.0);
  res.genome.phenotype = fp.phenotype; res.genome.preset_id = fp.profile_id;
  if (is_male) { res.genome.physiology.pregnancy_weeks = 0.0; res.genome.physiology.menstrual_cycle_day = 0.0; }

  (void)apply_fit_profile_to_human_genotype(res.genotype, fp);
  (void)apply_fit_profile_to_appearance_controls(res.appearance, fp);

  auto& ap = res.appearance;
  ap.scalp_hair.length_cm = static_cast<float>(f_hlen.mean); ap.scalp_hair.hairline_shape = hline;
  ap.scalp_hair.graying_override_01 = static_cast<float>(f_hgray.mean);
  if (cv_ev.tip_bleach_01.present) ap.scalp_hair.tip_sun_bleach_01 = clamp01f(static_cast<float>(cv_ev.tip_bleach_01.value));
  ap.body_hair.eyebrows.arch_height_01 = static_cast<float>(f_barch.mean); ap.body_hair.eyebrows.thickness_01 = static_cast<float>(f_bthk.mean);
  ap.skin_micro.skin_oiliness_sheen_01 = static_cast<float>(f_oil.mean); ap.skin_micro.wrinkle_depth_scale = static_cast<float>(f_wrink.mean);
  ap.skin_micro.photoaging_elastosis_01 = clamp01f(static_cast<float>((f_wrink.mean - 0.55) / 1.35));
  ap.face_micro.canthal_tilt_deg = static_cast<float>(f_tilt.mean);

  if (input.vlm.enabled) {
    if (input.vlm.axillary_shaved_01 >= 0.0f) ap.body_hair.axillary.shaved_01 = clamp01f(input.vlm.axillary_shaved_01);
    PubicHairShapePreset ph_p = ap.pubic_hair.shape_preset;
    if (!input.vlm.pubic_hair_style.empty() && parse_pubic_slug_inline(input.vlm.pubic_hair_style, ph_p)) apply_pubic_hair_preset_defaults(ap.pubic_hair, ph_p);
    if (input.vlm.pubic_density_01 >= 0.0f) ap.pubic_hair.density_01 = clamp01f(input.vlm.pubic_density_01);
    if (input.vlm.pubic_abundance_01 >= 0.0f) ap.pubic_hair.abundance_01 = clamp01f(input.vlm.pubic_abundance_01);
    if (input.vlm.pubic_coarseness_um >= 50.0f) ap.pubic_hair.coarseness_um = clampf(input.vlm.pubic_coarseness_um, 50.0f, 140.0f);
    if (input.vlm.pubic_curl_tightness_01 >= 0.0f) ap.pubic_hair.curl_tightness_01 = clamp01f(input.vlm.pubic_curl_tightness_01);
    if (input.vlm.pubic_length_mm >= 0.0f) ap.pubic_hair.length_mm = clampf(input.vlm.pubic_length_mm, 0.0f, 75.0f);
    if (input.vlm.pubic_superior_extent_01 >= 0.0f) ap.pubic_hair.superior_extent_01 = clamp01f(input.vlm.pubic_superior_extent_01);
    if (input.vlm.pubic_lateral_width_01 >= 0.0f) ap.pubic_hair.lateral_width_01 = clamp01f(input.vlm.pubic_lateral_width_01);
    if (input.vlm.pubic_edge_feathering_01 >= 0.0f) ap.pubic_hair.edge_feathering_01 = clamp01f(input.vlm.pubic_edge_feathering_01);
  }
  enforce_censored_inline(res.genome, res.appearance);
  const std::string_view verr = validate_character_fit_profile(fp);
  if (!verr.empty()) { res.error_message = std::string(verr); return res; }
  res.ok = true;
  return res;
}

[[nodiscard]] inline std::string serialize_photo_to_body_report_json(const PhotoToBodyResult& res) {
  using namespace photo_estimator_detail;
  std::string out;
  out.reserve(4096u);
  auto kn = [&](std::string_view k, double v, int p = 4) { out.append(", \""); out.append(k); out.append("\": "); append_json_num(out, v, p); };
  auto ks = [&](std::string_view k, std::string_view v) { out.append(", \""); out.append(k); out.append("\": "); append_json_escaped(out, v); };
  out.append("{\n  \"ok\": "); out.append(res.ok ? "true" : "false");
  ks("error_message", res.error_message); ks("profile_id", res.fit_profile.profile_id);
  ks("edition", is_full_edition() ? "FULL" : "CENSORED");
  out.append(",\n  \"active_backends\": [");
  bool fb = true;
  auto pb = [&](FitBackendMask fl, const char* s) { if (has_fit_backend(res.active_backends, fl)) { if (!fb) out.append(", "); append_json_escaped(out, s); fb = false; } };
  pb(FitBackendMask::AlgorithmicCV, "algorithmic_cv"); pb(FitBackendMask::VLM, "vlm_semantic"); pb(FitBackendMask::Mesh3D, "mesh_3d_scan");
  out.append("]");
  kn("overall_confidence_01", res.overall_confidence_01, 4);
  out.append(", \"conflict_count\": "); out.append(std::to_string(res.conflict_count));
  kn("residual_rms_mm", res.residual_rms_mm, 3);
  out.append(",\n  \"summary\": {\"sex\": "); append_json_escaped(out, res.genome.sex == BiologicalSex::Male ? "male" : "female");
  kn("age_years", res.genome.age_years, 2); kn("height_m", res.genome.height_m, 4);
  kn("skeletal_frame_scale", res.genome.skeletal_frame_scale, 4); kn("body_fat_fraction", res.genome.metabolic.body_fat_fraction, 4);
  kn("skeletal_muscle_mass_index", res.genome.metabolic.skeletal_muscle_mass_index, 3);
  out.append(", \"fitzpatrick_type\": "); out.append(std::to_string(res.fit_profile.appearance.fitzpatrick_type));
  kn("skin_ita_deg", res.fit_profile.appearance.skin_ita_deg, 2); ks("iris_color", iris_slug_inline(res.genome.iris_color));
  ks("pubic_hair_preset", pubic_slug_inline(res.appearance.pubic_hair.shape_preset));
  kn("pubic_density_01", res.appearance.pubic_hair.density_01, 3); kn("scalp_length_cm", res.appearance.scalp_hair.length_cm, 2);
  const auto& m = res.mesh_metrics;
  out.append("},\n  \"mesh_3d_metrics\": {\"has_head_3d\": "); out.append(m.has_head_3d ? "true" : "false");
  out.append(", \"has_body_3d\": "); out.append(m.has_body_3d ? "true" : "false");
  kn("measured_height_m", m.measured_height_m, 4); kn("biacromial_width_mm", m.biacromial_width_mm, 2);
  kn("chest_circumference_mm", m.chest_circumference_mm, 2); kn("waist_circumference_mm", m.waist_circumference_mm, 2);
  kn("hip_circumference_mm", m.hip_circumference_mm, 2); kn("head_symmetry_rms_mm", m.head_symmetry_rms_mm, 3);
  kn("body_symmetry_rms_mm", m.body_symmetry_rms_mm, 3); kn("head_residual_rms_mm", m.head_residual_rms_mm, 3);
  kn("body_residual_rms_mm", m.body_residual_rms_mm, 3); kn("total_residual_rms_mm", m.total_residual_rms_mm, 3);
  out.append("},\n  \"provenance\": [\n");
  for (size_t i = 0u; i < res.provenance.size(); ++i) {
    const auto& e = res.provenance[i];
    out.append("    {\"name\": "); append_json_escaped(out, e.name); ks("unit", e.unit);
    kn("mean", e.fused.mean, 4); kn("sigma", e.fused.posterior_sigma, 4);
    kn("confidence", e.fused.confidence_01, 3); kn("conflict_z", e.fused.conflict_z, 3);
    ks("dominant_source", estimation_backend_name(e.fused.dominant_source));
    out.append(", \"weights\": {\"prior\": "); append_json_num(out, e.fused.weight_prior, 3);
    kn("cv", e.fused.weight_cv, 3); kn("vlm", e.fused.weight_vlm, 3); kn("mesh3d", e.fused.weight_mesh3d, 3);
    out.append(i + 1u < res.provenance.size() ? "}},\n" : "}}\n");
  }
  out.append("  ]\n}\n");
  return out;
}

}  // namespace bs
