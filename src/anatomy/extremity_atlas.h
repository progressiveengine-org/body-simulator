// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

/// Binary loader for the high-resolution adult hands & feet surface atlas (`BEXT0001`, Stage 4 / v113).
/// Stores MakeHuman CC0 1.0 bilateral 5-finger hands + 5-toe feet (20 biological keratin nail plates)
/// registered onto OpenSkeleton & BENV0002 wrist/ankle cuffs across F23 / M25 / F85 morphs.
class ExtremityAtlas {
 public:
  [[nodiscard]] bool load(const std::string& path);
  [[nodiscard]] bool is_loaded() const noexcept { return num_verts_ > 0u && !indices.empty(); }
  [[nodiscard]] const std::string& attribution() const noexcept { return attribution_; }

  uint32_t num_verts_ = 0u;
  uint32_t num_tris_ = 0u;
  float ref_female_height_m = 1.74f;
  float ref_male_height_m = 1.78f;
  float ref_age_young = 23.0f;
  float ref_age_old = 85.0f;
  float scale_male = 0.0f;
  float scale_age = 0.0f;

  std::vector<float> pos_female;     // 3 * num_verts
  std::vector<int16_t> d_male;       // 3 * num_verts
  std::vector<int16_t> d_age;        // 3 * num_verts
  std::vector<uint8_t> part_id;      // 0=HandL, 1=HandR, 2=FootL, 3=FootR
  std::vector<uint8_t> digit_id;     // 0=palm/foot, 1..5=thumb/hallux..pinky
  std::vector<uint8_t> phal_id;      // 0=base, 1=prox, 2=mid, 3=dist
  std::vector<uint8_t> joint_id_a;   // RigJointId primary
  std::vector<uint8_t> joint_id_b;   // RigJointId secondary
  std::vector<uint8_t> joint_w_a;    // 0..255 weight of primary joint
  std::vector<uint8_t> vertex_mat;   // 41=HumanSkin, 197=NailKeratinPlate
  std::vector<uint32_t> indices;     // 3 * num_tris

  static void register_search_dir_from_file(const std::string& sibling_file_path);
  [[nodiscard]] static const ExtremityAtlas* global();

 private:
  std::string attribution_;
};

}  // namespace bs::anatomy
