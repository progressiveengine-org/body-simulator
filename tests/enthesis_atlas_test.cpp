// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_entheses.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "anatomy/skeleton_ssm.h"

#define BS_CHECK(cond)                                                                      \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  // 1. Canonical TA2 atlas completeness & metadata invariants
  const auto& atlas = canonical_enthesis_atlas();
  std::printf("[enthesis_test] Canonical adult TA2 enthesis count: %zu\n", atlas.size());
  BS_CHECK(atlas.size() >= 600u);

  std::array<size_t, 12> reg_counts{};
  std::unordered_map<std::string, int> paired_balance;
  std::unordered_set<std::string> unique_bones;

  for (size_t i = 0; i < atlas.size(); ++i) {
    const auto& s = atlas[i];
    BS_CHECK(s.id == i);
    BS_CHECK(!s.bone_name.empty());
    BS_CHECK(!s.ta2_code.empty());
    BS_CHECK(!s.latin_name.empty());
    BS_CHECK(!s.english_name.empty());
    BS_CHECK(!s.attached_structures.empty());
    BS_CHECK(s.u_x >= 0.0f && s.u_x <= 1.0f);
    BS_CHECK(s.u_y >= 0.0f && s.u_y <= 1.0f);
    BS_CHECK(s.u_z >= 0.0f && s.u_z <= 1.0f);
    BS_CHECK(s.half_len_mm > 0.0f && s.half_wid_mm > 0.0f);
    BS_CHECK(s.footprint_area_mm2 > 10.0f && s.footprint_area_mm2 < 10000.0f);
    BS_CHECK(s.peak_load_n >= 15.0f && s.peak_load_n <= 8000.0f);
    BS_CHECK(static_cast<size_t>(s.region) < reg_counts.size());
    reg_counts[static_cast<size_t>(s.region)]++;
    unique_bones.insert(s.bone_name);

    if (s.side != 0) {
      BS_CHECK(s.bone_name.size() >= 3u);
      const std::string suffix = s.bone_name.substr(s.bone_name.size() - 2u);
      BS_CHECK((s.side == 1 && suffix == "_L") || (s.side == -1 && suffix == "_R"));
      const std::string key = s.ta2_code + "|" + s.bone_name.substr(0, s.bone_name.size() - 2u);
      paired_balance[key] += s.side;
    }
  }

  for (size_t r = 0; r < reg_counts.size(); ++r) {
    std::printf("[enthesis_test]   Region %-20s: %3zu sites\n",
                enthesis_region_name(static_cast<EnthesisRegion>(r)), reg_counts[r]);
    BS_CHECK(reg_counts[r] >= 12u);
  }
  BS_CHECK(unique_bones.size() >= 140u);

  // Every paired enthesis must have exact Left (+1) and Right (-1) balance = 0
  for (const auto& [k, bal] : paired_balance) {
    if (bal != 0) {
      std::fprintf(stderr, "Unbalanced L/R enthesis pair: %s (bal=%d)\n", k.c_str(), bal);
      return 1;
    }
  }

  // Fast per-bone lookup verification
  BS_CHECK(entheses_for_bone("Femur_R").size() >= 20u);
  BS_CHECK(entheses_for_bone("Pelvis_L").size() >= 20u);
  BS_CHECK(entheses_for_bone("Scapula_R").size() >= 18u);
  BS_CHECK(entheses_for_bone("Cal_L").size() >= 8u);
  BS_CHECK(entheses_for_bone("NonExistentBone").empty());

  // 2. Real CT SSM verification (when vault_staging SSM binary is available)
  const std::filesystem::path ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (std::filesystem::exists(ssm_path)) {
    OsteologySsmModel ssm;
    std::string err;
    BS_CHECK(ssm.load(ssm_path.string(), &err));

    BodyGenome f28{};
    f28.age_years = 28.0; f28.height_m = 1.65; f28.sex = BiologicalSex::Female;
    BodyGenome m28{};
    m28.age_years = 28.0; m28.height_m = 1.78; m28.sex = BiologicalSex::Male;
    BodyGenome f82 = f28;
    f82.age_years = 82.0;

    const auto df = derive_dimorphism_profile(f28);
    const auto dm = derive_dimorphism_profile(m28);
    const auto d82 = derive_dimorphism_profile(f82);

    // Fixed-topology (morph=1) invariant check across Female 28y, Male 28y, and Age 82y
    for (const char* bname : {"Scapula_R", "Clavicula_R", "Humerus_R", "Pelvis_R", "Femur_R", "Tibia_R", "Cal_R"}) {
      const int bi = ssm.find_bone(bname);
      BS_CHECK(bi >= 0);
      const auto bf = ssm.evaluate_bone(bi, f28, df, 0u, false);
      const auto bm = ssm.evaluate_bone(bi, m28, dm, 0u, false);
      const auto ba = ssm.evaluate_bone(bi, f82, d82, 0u, false);
      BS_CHECK(bf.positions.size() == bm.positions.size());
      BS_CHECK(bf.positions.size() == ba.positions.size());
      BS_CHECK(bf.indices.size() == bm.indices.size());
      BS_CHECK(bf.indices.size() == ba.indices.size());
      for (float v : bf.positions) BS_CHECK(std::isfinite(v));
      for (float n : bf.normals) BS_CHECK(std::isfinite(n));
    }

    // Resolve EVERY canonical enthesis on the full 206-bone adult CT skeleton!
    const auto skel_f = ssm.evaluate_full_skeleton(f28, df, true, 0.0f);
    const auto skel_m = ssm.evaluate_full_skeleton(m28, dm, true, 0.0f);
    const auto skel_a = ssm.evaluate_full_skeleton(f82, d82, true, 0.0f);
    const auto res_f = resolve_skeleton_entheses(skel_f, f28);
    const auto res_m = resolve_skeleton_entheses(skel_m, m28);
    const auto res_a = resolve_skeleton_entheses(skel_a, f82);

    std::printf("[enthesis_test] Resolved on FullSkeleton206: %zu / %zu sites matched!\n",
                res_f.size(), atlas.size());
    if (res_f.size() != atlas.size()) {
      std::unordered_set<std::string> skel_names;
      for (const auto& p : skel_f.parts) skel_names.insert(p.name);
      for (const auto& s : atlas) {
        if (skel_names.find(s.bone_name) == skel_names.end()) {
          std::fprintf(stderr, "MISSING BONE IN SKELETON: '%s' (site %s)\n",
                       s.bone_name.c_str(), s.english_name.c_str());
        }
      }
      return 1;
    }
    BS_CHECK(res_m.size() == atlas.size());
    BS_CHECK(res_a.size() == atlas.size());

    // Check Wolff's Law scaling (Male > Female) & age-related calcific enthesophyte (Achilles 82y > 28y)
    float achilles_f28 = 0.0f, achilles_m28 = 0.0f, achilles_f82 = 0.0f;
    for (size_t i = 0; i < res_f.size(); ++i) {
      BS_CHECK(res_f[i].surface_matched);
      BS_CHECK(std::isfinite(res_f[i].center_m[0]) && std::isfinite(res_f[i].center_m[1]) &&
               std::isfinite(res_f[i].center_m[2]));
      const float nl = std::sqrt(res_f[i].normal[0] * res_f[i].normal[0] +
                                 res_f[i].normal[1] * res_f[i].normal[1] +
                                 res_f[i].normal[2] * res_f[i].normal[2]);
      BS_CHECK(nl > 0.95f && nl < 1.05f);
      if (res_f[i].ta2_code == "TA2:1447" && res_f[i].side == -1) {
        achilles_f28 = res_f[i].effective_relief_mm;
        achilles_m28 = res_m[i].effective_relief_mm;
        achilles_f82 = res_a[i].effective_relief_mm;
      }
    }
    std::printf("[enthesis_test] Achilles calcaneal relief: F28=%.2f mm, M28=%.2f mm, F82=%.2f mm (enthesophyte)\n",
                achilles_f28, achilles_m28, achilles_f82);
    BS_CHECK(achilles_m28 > achilles_f28);
    BS_CHECK(achilles_f82 > achilles_f28);
  }

  std::printf("bs_enthesis_atlas_test PASSED (%zu canonical TA2 enthesis sites across %zu bones).\n",
              atlas.size(), unique_bones.size());
  return 0;
}
