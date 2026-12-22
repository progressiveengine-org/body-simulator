// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 32-Tooth Anatomical Dental Atlas Loader (`BDNT0001`).
 *
 * Loads Loop-refined permanent adult tooth enamel crowns (DentalEnamel) and full 1/2/3-furcated
 * cementum/dentin roots (DentalDentin) derived from BodyParts3D / Anatomography 4.3 (© DBCLS,
 * Mitsuhashi et al. 2009, DOI:10.1093/nar/gkn613, CC-BY-SA 2.1 JP) + 4 anatomically morphed
 * third molars (FDI 18, 28, 38, 48) in clinical Angle Class I occlusion.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

struct DentalAtlasTooth {
  uint8_t fdi = 0u;
  uint8_t is_upper = 0u;
  uint8_t ti_1to8 = 1u;
  int8_t side = 1;  // +1 = Left (+X), -1 = Right (-X)

  std::array<float, 3> cej_ctr{0.0f, 0.0f, 0.0f};
  std::array<float, 3> lab_dir{0.0f, 0.0f, 1.0f};
  float md_half = 0.0035f;
  float bl_half = 0.0035f;
  float crown_h = 0.0085f;
  float root_h = 0.0120f;

  std::vector<float> crown_pos;
  std::vector<uint8_t> crown_ao;
  std::vector<uint8_t> crown_u;  // 0 = CEJ .. 255 = incisal / cusp tip
  std::vector<uint32_t> crown_idx;

  std::vector<float> root_pos;
  std::vector<uint8_t> root_ao;
  std::vector<uint32_t> root_idx;
};

class DentalAtlas {
 public:
  bool load(const std::string& path);
  [[nodiscard]] bool is_loaded() const noexcept { return teeth_.size() == 32u; }
  [[nodiscard]] const std::vector<DentalAtlasTooth>& teeth() const noexcept { return teeth_; }
  [[nodiscard]] const DentalAtlasTooth* find_by_fdi(uint8_t fdi) const noexcept;

  // Canonical ensemble landmarks in meters (+X=Left, +Y=Up, +Z=Front)
  float arch_cx = 0.0f;
  float upper_cej_y = 0.0f;
  float lower_cej_y = 0.0f;
  float occl_mid_y = 0.0f;
  float upper_front_z = 0.0f;
  float lower_front_z = 0.0f;
  float arch_half_w_u = 0.025f;
  float arch_half_w_l = 0.024f;

  /// Hints a directory (e.g. sibling of `bs_osteology_ssm.bin`) where `bs_dental_atlas.bin` resides.
  static void register_search_dir_from_file(const std::string& sibling_file_path);

  /// Returns process-wide loaded `DentalAtlas` (or nullptr when binary is absent -> procedural fallback).
  [[nodiscard]] static const DentalAtlas* global();

 private:
  std::vector<DentalAtlasTooth> teeth_;
};

}  // namespace bs::anatomy
