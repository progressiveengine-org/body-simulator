// SPDX-License-Identifier: AGPL-3.0-only
#include "core/invariants.h"

#include <cassert>
#include <iostream>
#include <limits>

int main() {
  // 1. Adult age range boundaries (18.0 to 95.0 inclusive).
  assert(!bs::is_valid_adult_age(0.0));
  assert(!bs::is_valid_adult_age(17.9999));
  assert(bs::is_valid_adult_age(18.0));
  assert(bs::is_valid_adult_age(30.5));
  assert(bs::is_valid_adult_age(95.0));
  assert(!bs::is_valid_adult_age(95.0001));
  assert(!bs::is_valid_adult_age(std::numeric_limits<double>::quiet_NaN()));
  assert(!bs::is_valid_adult_age(std::numeric_limits<double>::infinity()));

  // 2. Constraint validation rejects pediatric and out-of-range ages.
  bs::AdultBodyConstraints minor_cfg{.age_years = 12.0, .height_m = 1.45};
  assert(!bs::validate_adult_constraints(minor_cfg).empty());

  bs::AdultBodyConstraints senior_cfg{.age_years = 88.0, .height_m = 1.64, .sex = bs::BiologicalSex::Female};
  assert(bs::validate_adult_constraints(senior_cfg).empty());

  bs::AdultBodyConstraints default_cfg{};
  assert(bs::validate_adult_constraints(default_cfg).empty());

  // 3. Censored edition structurally forbids undergarment removal.
  assert(!bs::is_undergarment_removal_allowed(true));
  assert(bs::is_undergarment_removal_allowed(false));

  // 4. Compile-time edition consistency & required legal notices.
  assert(bs::is_full_edition() != bs::is_censored_edition());
  assert(!bs::adult_only_notice().empty());
  assert(bs::synthetic_likeness_disclaimer().find("coincidental") != std::string_view::npos);
  std::cout << "Edition: " << bs::edition_name(bs::kActiveEdition) << "\n";
  std::cout << "Invariants test passed.\n";
  return 0;
}
