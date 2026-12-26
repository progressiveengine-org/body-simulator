// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-Resolution Parametric Craniofacial Surface Atlas Loader (`BFAC0001`, Stage 2 / v111).
 *
 * Loads the seamless 1-level Catmull-Clark subdivided adult Head, Face, Ears, Eyelids, Lips &
 * Neck manifold (`vault_staging/bodyparts3d/bs_face_atlas.bin`) registered onto OpenSkeleton CT
 * across Female 23y, Male 25y, and Aged 85y, together with artist-painted FACS region weights,
 * vermilion `LipMucosa` boundaries, Gullstrand orbital eye centers, and 4 follicle emitter masks
 * (`scalp`, `brow`, `lash`, `beard`) for Stage 3 (`pe_hair`).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

struct FaceAtlasLandmarks {
  std::array<float, 3> eye_l{0.031f, 1.624f, 0.044f};
  std::array<float, 3> eye_r{-0.031f, 1.624f, 0.044f};
  std::array<float, 3> nose_tip{0.0f, 1.592f, 0.088f};
  std::array<float, 3> mouth_ctr{0.0f, 1.556f, 0.068f};
  std::array<float, 3> chin_pt{0.0f, 1.515f, 0.056f};
};

class FaceAtlas {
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

  FaceAtlasLandmarks lm_female{};
  FaceAtlasLandmarks lm_male{};
  FaceAtlasLandmarks lm_aged{};

  std::vector<float> pos_female;     // nv * 3 (F23 1.74m floor-grounded meters)
  std::vector<int16_t> d_male;       // nv * 3 (quantized M25 - F23)
  std::vector<int16_t> d_age;        // nv * 3 (quantized F85 - F23)
  std::vector<float> uv;             // nv * 2 (frontal-cylindrical face UV [0..1])
  std::vector<uint8_t> joint_id_a;   // nv (RigJointId: 2=Thorax, 3=Neck, 4=Head)
  std::vector<uint8_t> joint_id_b;   // nv
  std::vector<uint8_t> joint_w_a;    // nv ([0..255] primary LBS weight)
  std::vector<uint8_t> vertex_mat;   // nv (41=HumanSkin, 44=LipMucosa)
  std::vector<uint8_t> facs_weights; // nv * 8: [jaw, lid_up, lid_lo, brow, cheek, lip_corner, lips, ear]
  std::vector<uint8_t> follicles;    // nv * 4: [scalp, brow, lash, beard] for Stage 3 pe_hair
  std::vector<uint32_t> indices;     // nt * 3

  static void register_search_dir_from_file(const std::string& sibling_file_path);
  [[nodiscard]] static const FaceAtlas* global();

 private:
  std::string attribution_;
};

}  // namespace bs::anatomy
