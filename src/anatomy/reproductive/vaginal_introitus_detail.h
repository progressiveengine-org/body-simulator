// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-resolution micro-anatomical adult (18-95y) female vulvar vestibule,
 * apposed H-shaped/crescentic vaginal introitus, asymmetric hymenal carunculae
 * myrtiformes, anterior urethral carina, fossa navicularis, and deep curved
 * recessed rugated vaginal canal collar (`bs_anatomy`).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * Under `CENSORED` builds (`BS_EDITION_FULL == 0`), resolves to a clean zero-geometry,
 * zero-warning no-op stub.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/reproductive/female_external_perineal_anatomy.h"

namespace bs::anatomy {

/// Lightweight arch-curve snapshot passed from `female_external_perineal_anatomy.cpp`.
struct IntroitusArchFrame {
  static constexpr int kN = 64;
  std::array<std::array<float, 3>, kN> p{};
  std::array<std::array<float, 3>, kN> n{};
  std::array<std::array<float, 3>, kN> t{};
  std::array<float, kN> s_arc{};
  float total_arc_m = 0.0f;
};

/// Parameter bundle driving the coupled Vestibule + VaginalIntroitus micro-anatomy.
struct VaginalIntroitusDetailParams {
  float age_years = 23.0f;          // Strictly clamped to [18.0, 95.0]
  float stature_scale = 1.0f;       // [0.75, 1.30]
  float parity_mod = 0.0f;          // [0.0, 1.0]
  float arousal_01 = 0.0f;          // [0.0, 1.0]
  float arousal_eff = 0.0f;         // Age-modulated vascular engorgement [0.0, 1.0]
  float labial_parting_01 = 0.0f;   // [0.0, 1.0]
  float thigh_abduction_01 = 0.0f;  // [0.0, 1.0]
  float maj_f = 1.0f;               // Labia majora fullness factor
  float clf_d = 1.0f;               // Pudendal cleft depth factor
  float u_glans = 0.28f;
  float u_meatus = 0.44f;
  float u_introitus = 0.60f;
  float u_fourchette = 0.78f;
  uint8_t pelvis_joint_id = 0u;
  bool collapse_to_homologue = false;
  std::array<float, 3> collapse_center{0.0f, 0.905f, 0.0f};
  std::array<float, 3> vag_align_offset{0.0f, 0.0f, 0.0f};
  bool has_vagina_target = false;
  std::array<float, 3> vagina_target_pos{0.0f, 0.0f, 0.0f};
};

/// Raw watertight submesh data emitted for one anatomical sub-region (`Vestibule` or `VaginalIntroitus`).
struct IntroitusSubmeshOutput {
  std::vector<std::array<float, 3>> pts;
  std::vector<std::array<float, 3>> out_refs;
  std::vector<uint8_t> aos;
  std::vector<uint8_t> mats;
  std::vector<std::array<float, 3>> rgbs;
  std::vector<float> wets;
  std::vector<std::array<float, 2>> uvs;
  std::vector<uint32_t> tris;
  std::array<float, 3> fiber_dir{0.0f, -1.0f, 0.0f};
  BoneMaterialKind primary_material = BoneMaterialKind::ReproductiveMucosa;
};

/// Complete coupled output for the upgraded `Vestibule` and `VaginalIntroitus` sub-regions.
struct VaginalIntroitusDetailResult {
  bool valid = false;
  IntroitusSubmeshOutput vestibule{};
  IntroitusSubmeshOutput introitus{};

  // Exact exported landmarks & clinical measurements:
  std::array<float, 3> introitus_center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> introitus_normal{0.0f, -1.0f, 0.0f};
  std::array<float, 3> bartholin_l_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bartholin_r_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> fourchette_pool_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> fourchette_pool_normal{0.0f, -1.0f, 0.0f};

  float slit_width_mm = 0.0f;
  float slit_height_mm = 0.0f;
  float canal_recess_depth_mm = 0.0f;
  float canal_rugae_amplitude_mm = 0.0f;
  float hymenal_carunculae_relief_mm = 0.0f;
  float hymenal_lr_asymmetry_mm = 0.0f;
  float urethral_carina_height_mm = 0.0f;
  float fossa_navicularis_depth_mm = 0.0f;
};

/// Synthesizes the coupled high-resolution watertight `Vestibule` (perforated around the introitus
/// with anterior urethral carina & posterior fossa navicularis) and `VaginalIntroitus` (collapsed
/// H-shaped/crescentic apposed slit at rest, asymmetric hymenal carunculae myrtiformes, and deep
/// 35-40 mm curved posterior-superior canal collar with 3D transverse mucosal rugae).
/// Returns a neutral empty stub when `BS_EDITION_FULL == 0`.
[[nodiscard]] VaginalIntroitusDetailResult build_vaginal_introitus_detail(
    const IntroitusArchFrame& arch,
    const VaginalIntroitusDetailParams& params);

}  // namespace bs::anatomy
