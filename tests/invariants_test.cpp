// SPDX-License-Identifier: AGPL-3.0-only
#include "core/invariants.h"

#include <cstdlib>
#include <iostream>
#include <limits>

#define BS_REQUIRE(cond)                                                            \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "FAIL (" << __FILE__ << ":" << __LINE__ << "): " #cond << "\n"; \
      return 1;                                                                     \
    }                                                                               \
  } while (false)

int main() {
  // 1. Adult age range boundaries (18.0 to 95.0 inclusive).
  BS_REQUIRE(!bs::is_valid_adult_age(0.0));
  BS_REQUIRE(!bs::is_valid_adult_age(17.9999));
  BS_REQUIRE(bs::is_valid_adult_age(18.0));
  BS_REQUIRE(bs::is_valid_adult_age(30.5));
  BS_REQUIRE(bs::is_valid_adult_age(95.0));
  BS_REQUIRE(!bs::is_valid_adult_age(95.0001));
  BS_REQUIRE(!bs::is_valid_adult_age(std::numeric_limits<double>::quiet_NaN()));
  BS_REQUIRE(!bs::is_valid_adult_age(std::numeric_limits<double>::infinity()));

  // 2. Constraint validation rejects pediatric and out-of-range ages.
  bs::AdultBodyConstraints minor_cfg{.age_years = 12.0, .height_m = 1.45};
  BS_REQUIRE(!bs::validate_adult_constraints(minor_cfg).empty());

  bs::AdultBodyConstraints senior_cfg{.age_years = 88.0, .height_m = 1.64, .sex = bs::BiologicalSex::Female};
  BS_REQUIRE(bs::validate_adult_constraints(senior_cfg).empty());

  bs::AdultBodyConstraints default_cfg{};
  BS_REQUIRE(bs::validate_adult_constraints(default_cfg).empty());

  // 3. Censored edition structurally forbids undergarment removal.
  BS_REQUIRE(!bs::is_undergarment_removal_allowed(true));
  BS_REQUIRE(bs::is_undergarment_removal_allowed(false));

  // 4. Compile-time edition consistency & required legal notices.
  BS_REQUIRE(bs::is_full_edition() != bs::is_censored_edition());
  BS_REQUIRE(!bs::adult_only_notice().empty());
  BS_REQUIRE(bs::synthetic_likeness_disclaimer().find("coincidental") != std::string_view::npos);
  std::cout << "Edition: " << bs::edition_name(bs::kActiveEdition) << "\n";
  std::cout << "Invariants test passed.\n";
  return 0;
}
