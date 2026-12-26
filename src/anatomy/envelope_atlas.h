// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standing Living-Human Whole-Body Surface Envelope Atlas Loader (`BENV0001` / `BENV0002`).
 *
 * Loads the single-manifold seamless adult standing body surface (`BENV0002`: MakeHuman CC0 1.0
 * Universal adult standing base & morph targets calibrated to ANSUR II [Gordon 2014, n=6,068],
 * Avsar 2010 / Westreich 1997 / Mallucci 2012 standing breast morphometry, and Storchle 2018
 * [PMC6214952] regional ultrasound SAT thickness) registered onto our OpenSkeleton clinical CT
 * statistical shape model (`Female 23y`, `Male 25y`, `Aged 85y`, plus standing adiposity basis).
 *
 * Used by Phase 6A (`adipose_fascia_system`) as the zero-seam topological substrate for
 * live musculoskeletal 3D spatial-hash shrink-wrapping (`Fascia_DeepInvesting`) and viscoelastic
 * standing subcutaneous adipose synthesis (`Adipose_TorsoSubcutaneous`, `Adipose_LimbsGluteal`),
 * preserving exact `morph=1, rig=1` invariance across sex, age, body fat, and `SMMI`.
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
  [[nodiscard]] bool has_adiposity_basis() const noexcept {
    return is_loaded() && d_lean_f.size() == static_cast<size_t>(num_verts_) * 3u &&
           d_heavy_f.size() == static_cast<size_t>(num_verts_) * 3u &&
           d_lean_m.size() == static_cast<size_t>(num_verts_) * 3u &&
           d_heavy_m.size() == static_cast<size_t>(num_verts_) * 3u;
  }
  [[nodiscard]] const std::string& attribution() const noexcept { return attribution_; }

  float ref_female_height_m = 1.74f;
  float ref_male_height_m = 1.78f;
  float ref_age_young = 23.0f;
  float ref_age_old = 85.0f;

  uint32_t num_verts_ = 0u;
  uint32_t num_tris_ = 0u;
  float scale_male = 0.0f;
  float scale_age = 0.0f;
  float scale_lean_f = 0.0f;
  float scale_heavy_f = 0.0f;
  float scale_lean_m = 0.0f;
  float scale_heavy_m = 0.0f;

  std::vector<float> pos_female;       // num_verts * 3 (F23 mid BF=22% 1.74m floor-grounded meters)
  std::vector<int16_t> d_male;         // num_verts * 3 (quantized M25 mid BF=16% - F23 mid delta)
  std::vector<int16_t> d_age;          // num_verts * 3 (quantized F85 mid - F23 mid delta)
  std::vector<int16_t> d_lean_f;       // num_verts * 3 (BENV0002: F23 BF=14% - F23 mid)
  std::vector<int16_t> d_heavy_f;      // num_verts * 3 (BENV0002: F23 BF=34% - F23 mid)
  std::vector<int16_t> d_lean_m;       // num_verts * 3 (BENV0002: M25 BF=10% - M25 mid)
  std::vector<int16_t> d_heavy_m;      // num_verts * 3 (BENV0002: M25 BF=28% - M25 mid)
  std::vector<uint8_t> joint_id_a;     // num_verts (primary RigJointId 0..19)
  std::vector<uint8_t> joint_id_b;     // num_verts (secondary RigJointId 0..19)
  std::vector<uint8_t> joint_w_a;      // num_verts (primary LBS blend weight [0..255])
  std::vector<uint8_t> part_region;    // num_verts (0=Torso/Pelvis, 1=ArmL, 2=ArmR, 3=LegL, 4=LegR)
  std::vector<uint8_t> sat_region_id;  // num_verts (0..11 regional MRI/US SAT depot)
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
