// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Reference CT skeleton stage: 102-adult SSM load, three reference adults,
 * per-region rigid rigs, and spatial hash grids (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

/// Loads the 102-adult CT statistical shape model and evaluates the three
/// reference adult skeletons (F23, M25, F85) with their spatial hash grids.
bool Builder::load_reference_skeletons() {
  // 1. Load OpenSkeleton 102-adult CT SSM & evaluate 3 reference adult skeletons (F23, M25, F85)
  bs::anatomy::OsteologySsmModel ssm;
  if (!ssm.load(ssm_path.string())) {
    std::fprintf(stderr, "[myology_builder] Failed to load CT SSM: %s\n", ssm_path.c_str());
    return false;
  }
  bs::BodyGenome gf23{}; gf23.sex = bs::BiologicalSex::Female; gf23.age_years = 23.0; gf23.height_m = 1.74;
  bs::BodyGenome gm25{}; gm25.sex = bs::BiologicalSex::Male;   gm25.age_years = 25.0; gm25.height_m = 1.78;
  bs::BodyGenome gf85{}; gf85.sex = bs::BiologicalSex::Female; gf85.age_years = 85.0; gf85.height_m = 1.74;

  const auto df23 = bs::anatomy::derive_dimorphism_profile(gf23);
  const auto dm25 = bs::anatomy::derive_dimorphism_profile(gm25);
  const auto df85 = bs::anatomy::derive_dimorphism_profile(gf85);

  auto sk_f23 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gf23, df23, true, 0.0f);
  auto sk_m25 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gm25, dm25, true, 0.0f);
  auto sk_f85 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gf85, df85, true, 0.0f);
  rig_f23 = bs::anatomy::extract_ct_skeleton_rig(sk_f23);
  rig_m25 = bs::anatomy::extract_ct_skeleton_rig(sk_m25);
  rig_f85 = bs::anatomy::extract_ct_skeleton_rig(sk_f85);
  bs::anatomy::assign_skeleton_joint_ids(sk_f23, rig_f23);

  auto index_skel_pts = [](const bs::anatomy::ProceduralSkeleton& sk) {
    std::unordered_map<std::string, std::vector<D3>> out;
    for (const auto& p : sk.parts) {
      auto& dst = out[p.name];
      const size_t nv = p.positions.size() / 3u;
      dst.reserve(dst.size() + nv);
      for (size_t i = 0; i < nv; ++i) {
        dst.push_back({p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]});
      }
    }
    return out;
  };
  os_f23 = index_skel_pts(sk_f23);
  os_m25 = index_skel_pts(sk_m25);
  os_f85 = index_skel_pts(sk_f85);

  hash_f23.build(sk_f23);
  hash_m25.build(sk_m25);
  hash_f85.build(sk_f85);
  std::printf("[myology_builder] Evaluated 3 CT skeletons (F23=%zu parts, M25=%zu, F85=%zu; hash=%zu verts)\n",
              sk_f23.parts.size(), sk_m25.parts.size(), sk_f85.parts.size(), hash_f23.verts.size());

  return true;
}

}  // namespace bs::myology_builder_detail
