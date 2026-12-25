// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clinical Whole-Body MRI Surface Envelope Atlas Loader (`BENV0001`).
 *
 * Loads the single-manifold seamless adult whole-body MRI surface registered from
 * BodyParts3D 4.0 (`FJ2810.obj`, FMA7163, BodyParts3D (c) The Database Center for
 * Life Science licensed under CC Attribution 4.0 International) onto our 102-adult
 * OpenSkeleton clinical CT statistical shape model (`Female 23y`, `Male 25y`, `Aged 85y`).
 *
 * Used by Phase 6A (`adipose_fascia_system`) as the zero-seam topological substrate
 * for live musculoskeletal 3D spatial-hash shrink-wrapping (`Fascia_DeepInvesting`)
 * and regional ultrasound/MRI subcutaneous adipose synthesis (`Adipose_TorsoSubcutaneous`,
 * `Adipose_LimbsGluteal`), preserving exact `morph=1, rig=1` invariance across sex, age,
 * body fat, and skeletal muscle hypertrophy (`SMMI`).
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

class EnvelopeAtlas {
 public:
  bool load(const std::string& path);
  [[nodiscard]] bool is_loaded() const noexcept { return num_verts_ > 0u && num_tris_ > 0u; }
  [[nodiscard]] const std::string& attribution() const noexcept { return attribution_; }

  float ref_female_height_m = 1.74f;
  float ref_male_height_m = 1.78f;
  float ref_age_young = 23.0f;
  float ref_age_old = 85.0f;

  uint32_t num_verts_ = 0u;
  uint32_t num_tris_ = 0u;
  float scale_male = 0.0f;
  float scale_age = 0.0f;

  std::vector<float> pos_female;       // num_verts * 3 (F23 1.74m floor-grounded meters)
  std::vector<int16_t> d_male;         // num_verts * 3 (quantized M25 delta)
  std::vector<int16_t> d_age;          // num_verts * 3 (quantized F85 delta)
  std::vector<uint8_t> joint_id_a;     // num_verts (primary RigJointId 0..19)
  std::vector<uint8_t> joint_id_b;     // num_verts (secondary RigJointId 0..19)
  std::vector<uint8_t> joint_w_a;      // num_verts (primary LBS blend weight [0..255])
  std::vector<uint8_t> part_region;    // num_verts (0=Torso/Pelvis, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR)
  std::vector<uint8_t> sat_region_id;  // num_verts (0..11 regional MRI SAT depot)
  std::vector<uint8_t> landmark_thin;  // num_verts ([0..255] subcutaneous bone-thinning mask)
  std::vector<uint8_t> crease_tether;  // num_verts ([0..255] Lockwood retinacular crease tether)
  std::vector<int8_t> fiber_oct;       // num_verts * 2 (octahedral Langer/fascial collagen tangent)
  std::vector<uint32_t> indices;       // num_tris * 3

  static void register_search_dir_from_file(const std::string& sibling_file_path);
  [[nodiscard]] static const EnvelopeAtlas* global();

 private:
  std::string attribution_;
};

}  // namespace bs::anatomy
