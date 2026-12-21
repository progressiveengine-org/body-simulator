// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <string_view>

namespace bs {

/// Hard biological and edition invariants for Body Simulator.
///
/// All generations of human bodies are strictly bounded to adult ages [18.0, 95.0].
/// Pediatric proportions, child models, and any tooling intended to generate minors
/// are forbidden across every edition (both CENSORED and FULL).

constexpr double kMinAdultAgeYears = 18.0;
constexpr double kMaxAdultAgeYears = 95.0;

enum class BiologicalSex : uint8_t {
  Male = 0,
  Female = 1,
};

enum class Edition : uint8_t {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  Full = 0,
  Censored = 1,
#else
  Censored = 0,
  Full = 1,
#endif
};

constexpr Edition kActiveEdition =
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    Edition::Full;
#else
    Edition::Censored;
#endif

struct AdultBodyConstraints {
  double age_years = 30.0;
  double height_m = 1.72;
  BiologicalSex sex = BiologicalSex::Female;
};

/// Returns true iff `age_years` lies within [kMinAdultAgeYears, kMaxAdultAgeYears].
[[nodiscard]] constexpr bool is_valid_adult_age(double age_years) noexcept {
  return age_years >= kMinAdultAgeYears && age_years <= kMaxAdultAgeYears;
}

/// Returns true iff the active build includes uncensored anatomical/garment capabilities.
[[nodiscard]] constexpr bool is_full_edition() noexcept {
  return kActiveEdition == Edition::Full;
}

/// Returns true iff the active build enforces the structurally censored (non-removable underwear) model.
[[nodiscard]] constexpr bool is_censored_edition() noexcept {
  return kActiveEdition == Edition::Censored;
}

/// Validates all adult-only invariants; returns empty string on success, or error reason.
[[nodiscard]] std::string_view validate_adult_constraints(const AdultBodyConstraints& c) noexcept;

/// Validates whether a requested garment/undergarment state is allowed under the active edition.
[[nodiscard]] bool is_undergarment_removal_allowed(bool censored_build) noexcept;

/// Returns human-readable edition identifier ("FULL" or "CENSORED").
[[nodiscard]] std::string_view edition_name(Edition edition) noexcept;

/// Returns canonical minimum-age legal notice in English.
[[nodiscard]] std::string_view adult_only_notice() noexcept;

/// Returns canonical synthetic-model / coincidental-likeness disclaimer in English.
[[nodiscard]] std::string_view synthetic_likeness_disclaimer() noexcept;

}  // namespace bs
