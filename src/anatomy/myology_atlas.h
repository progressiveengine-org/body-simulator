// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clinical Whole-Body MRI Myology Atlas Loader (`BMYO0001`).
 *
 * Loads non-rigidly CT-registered adult skeletal muscles, tendons, and deep fasciae
 * derived from BodyParts3D 4.0 (BodyParts3D, (c) The Database Center for Life Science
 * licensed under CC Attribution 4.0 International) registered via regional bone-anchored
 * 3D Thin-Plate Splines onto our 102-adult OpenSkeleton clinical CT statistical shape model.
 *
 * Every structure maintains strict `morph=1, rig=1` topological invariance across adult sex
 * (`Female 23y <-> Male 25y`), age (`23y <-> 85y` sarcopenia + aged skeletal posture),
 * SMMI hypertrophy, and Hill 3-element constant-volume radial contraction bulging.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

struct MyologyAtlasStructure {
  std::string fj_id;
  std::string fma_id;
  std::string name;
  uint8_t region_id = 1u;  // 0=HeadNeck, 1=TrunkCore, 2=UpperLimb, 3=HipThigh, 4=LowerLeg
  int8_t side = 0;         // +1=Left (+X), -1=Right (-X), 0=Midline
  uint8_t is_aponeurosis = 0u;
  uint8_t pad_ = 0u;

  float scale_male = 0.0f;
  float scale_age = 0.0f;
  float scale_bulge = 0.0f;
  float volume_cm3_f = 0.0f;
  float pcsa_cm2_f = 0.0f;
  float rest_length_mm = 0.0f;

  uint32_t num_verts = 0u;
  uint32_t num_tris = 0u;

  std::vector<float> pos_female;       // num_verts * 3 (Female 23y 1.74m baseline meters)
  std::vector<int16_t> d_male;         // num_verts * 3 (quantized: delta = d_male * scale_male)
  std::vector<int16_t> d_age;          // num_verts * 3 (quantized: delta = d_age * scale_age)
  std::vector<int16_t> d_bulge;        // num_verts * 3 (quantized outward belly bulge vector)
  std::vector<uint8_t> mat_id;         // num_verts (BoneMaterialKind: muscle/tendon/fascia MTJ)
  std::vector<uint8_t> ao;             // num_verts (baked crevice + hemisphere AO)
  std::vector<uint8_t> joint_id;       // num_verts (primary RigJointId 0..19)
  std::vector<uint8_t> joint_id_b;     // num_verts (secondary RigJointId 0..19 for smooth 2-bone LBS)
  std::vector<uint8_t> joint_w_a;      // num_verts (primary blend weight [0..255] -> [0.0..1.0])
  std::vector<int8_t> fiber_oct;       // num_verts * 2 (octahedral 3D anatomical muscle fiber tangent, v3+)
  std::vector<uint32_t> indices;       // num_tris * 3
};

class MyologyAtlas {
 public:
  bool load(const std::string& path);
  [[nodiscard]] bool is_loaded() const noexcept { return !structures_.empty(); }
  [[nodiscard]] const std::vector<MyologyAtlasStructure>& structures() const noexcept { return structures_; }
  [[nodiscard]] const std::string& attribution() const noexcept { return attribution_; }

  float ref_female_height_m = 1.74f;
  float ref_male_height_m = 1.78f;
  float ref_age_young = 23.0f;
  float ref_age_old = 85.0f;

  /// Hints a directory (e.g. sibling of `bs_osteology_ssm.bin`) where `bs_myology_atlas.bin` may reside.
  static void register_search_dir_from_file(const std::string& sibling_file_path);

  /// Returns process-wide loaded `MyologyAtlas` (or nullptr when binary is absent -> procedural fallback).
  [[nodiscard]] static const MyologyAtlas* global();

 private:
  std::string attribution_;
  std::vector<MyologyAtlasStructure> structures_;
};

}  // namespace bs::anatomy
