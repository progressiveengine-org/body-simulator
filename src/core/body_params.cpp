// SPDX-License-Identifier: AGPL-3.0-only
#include "core/body_params.h"

#include <cmath>

namespace bs {

ClothingPreset enforce_edition_clothing(ClothingPreset requested) noexcept {
  if (is_censored_edition() && requested == ClothingPreset::Unclothed) {
    return ClothingPreset::UnderwearOnly;
  }
  return requested;
}

std::string_view validate_body_genome(const BodyGenome& g) noexcept {
  const AdultBodyConstraints base{
      .age_years = g.age_years,
      .height_m = g.height_m,
      .sex = g.sex,
  };
  if (const auto err = validate_adult_constraints(base); !err.empty()) {
    return err;
  }
  if (!std::isfinite(g.skeletal_frame_scale) || g.skeletal_frame_scale < 0.75 || g.skeletal_frame_scale > 1.35) {
    return "Rejected: skeletal_frame_scale must be finite within [0.75, 1.35].";
  }
  if (!std::isfinite(g.skin_melanin_fraction) || g.skin_melanin_fraction < 0.005 || g.skin_melanin_fraction > 0.50) {
    return "Rejected: skin_melanin_fraction must lie within [0.005, 0.50].";
  }
  if (!std::isfinite(g.metabolic.body_fat_fraction) ||
      g.metabolic.body_fat_fraction < 0.02 || g.metabolic.body_fat_fraction > 0.70) {
    return "Rejected: body_fat_fraction must lie within [0.02, 0.70].";
  }
  if (!std::isfinite(g.metabolic.min_dermal_barrier_mm) || g.metabolic.min_dermal_barrier_mm < 0.5) {
    return "Rejected: min_dermal_barrier_mm must be >= 0.5 mm to guarantee non-collapse bone-SDF contact.";
  }
  if (!std::isfinite(g.ecm.collagen_I_factor) || g.ecm.collagen_I_factor <= 0.0 ||
      !std::isfinite(g.ecm.collagen_III_factor) || g.ecm.collagen_III_factor <= 0.0 ||
      !std::isfinite(g.ecm.fibrillin_1_factor) || g.ecm.fibrillin_1_factor <= 0.0 ||
      !std::isfinite(g.ecm.elastin_factor) || g.ecm.elastin_factor <= 0.0) {
    return "Rejected: ECM protein factors must be strictly positive finite numbers.";
  }
  if (g.sex == BiologicalSex::Male && g.physiology.pregnancy_weeks > 0.0) {
    return "Rejected: pregnancy_weeks must be 0.0 for BiologicalSex::Male.";
  }
  if (!std::isfinite(g.physiology.pregnancy_weeks) ||
      g.physiology.pregnancy_weeks < 0.0 || g.physiology.pregnancy_weeks > 42.0) {
    return "Rejected: pregnancy_weeks must lie within [0.0, 42.0].";
  }
  if (is_censored_edition() && g.clothing == ClothingPreset::Unclothed) {
    return "Rejected: ClothingPreset::Unclothed is forbidden in BS_EDITION=CENSORED builds.";
  }
  return {};
}

}  // namespace bs
