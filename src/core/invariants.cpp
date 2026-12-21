// SPDX-License-Identifier: AGPL-3.0-only
#include "core/invariants.h"

#include <cmath>

namespace bs {

std::string_view validate_adult_constraints(const AdultBodyConstraints& c) noexcept {
  if (!std::isfinite(c.age_years)) {
    return "Age must be a finite number within [18.0, 95.0] years.";
  }
  if (c.age_years < kMinAdultAgeYears) {
    return "Rejected: age is below the hard 18.0-year minimum adult invariant.";
  }
  if (c.age_years > kMaxAdultAgeYears) {
    return "Rejected: age exceeds the hard 95.0-year maximum supported adult invariant.";
  }
  if (!std::isfinite(c.height_m) || c.height_m < 1.20 || c.height_m > 2.30) {
    return "Rejected: adult height must be finite and within plausible adult bounds [1.20, 2.30] m.";
  }
  return {};
}

bool is_undergarment_removal_allowed(bool censored_build) noexcept {
  // In CENSORED builds underwear cannot be removed even by API calls.
  return !censored_build;
}

std::string_view edition_name(Edition edition) noexcept {
  return edition == Edition::Full ? "FULL" : "CENSORED";
}

std::string_view adult_only_notice() noexcept {
  return "Body Simulator is strictly restricted to adult human anatomy (ages 18-95). "
         "Pediatric models and child-generation tools are excluded from all editions.";
}

std::string_view synthetic_likeness_disclaimer() noexcept {
  return "All simulated bodies are purely procedural, statistical, and anatomical models. "
         "Any resemblance to real persons, living or deceased, is purely coincidental.";
}

}  // namespace bs
