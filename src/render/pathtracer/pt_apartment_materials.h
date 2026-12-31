// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Interior Architectural Material Suite (`240..254`) for the CPU Monte Carlo Path Tracer.
 *
 * Shared material ID contract with `apartment_world` and `gymnastics_and_wardrobe`, disjoint from both
 * `BoneMaterialKind` (`0..210`) and legacy exterior/clinic `pt_env_mat` (`220..239`).
 *
 * Eliminates blotchy low-res camouflage wood, dark striped blind noise on shower glass, and flat
 * matte plastics by synthesizing physically calibrated Scandinavian architectural shaders:
 *   - 240: Wide-plank staggered Scandinavian oak parquet (`0.18 m x 1.50 m`, 2 mm beveled V-grooves)
 *   - 241: Warm gallery greige-white fine eggshell architectural plaster
 *   - 242: Honed warm dove-grey `60 x 60 cm` bathroom limestone tiles with recessed beveled grout
 *   - 243: Glossy warm-white `7.5 x 22 cm` staggered subway ceramic tiles with recessed mortar grout
 *   - 244: Optically clear frameless architectural glass (`IOR 1.52`, crisp Fresnel, clean transmission)
 *   - 245: Crisp silvered architectural mirror (`metallic 0.96`, `roughness 0.012`)
 *   - 246: Woven Scandinavian oatmeal/ivory/blush linen and boucle upholstery textile
 *   - 247: Looped-pile woven wool/jute rug and ribbed cotton terry bath towel
 *   - 248: Sanitary glazed white ceramic porcelain (`roughness 0.08`, crisp clearcoat)
 *   - 249: Brushed stainless steel, polished chrome, and satin brass architectural fixtures
 *   - 250: Matte powder-coated charcoal metal, curtain rods, induction cooktop glass, and TV screen
 *   - 251: Warm 2700K emissive practical lighting (linen shades, vanity mirror halo, under-cabinet LEDs)
 *   - 252: Fine continuous-grain turned Scandinavian oak/beech furniture and gymnastics wood
 *   - 253: Rich deep-emerald Monstera/Ficus botanical foliage with leaf venation and waxy cuticle
 *   - 254: Matte pebbled gymnastics mat vinyl and soft blush-rose anti-burst rubber
 */
#pragma once

#include <cstdint>

#include "render/pathtracer/pt_math_bvh.h"

namespace bs::render {

/// Reserved path-tracer interior architectural material IDs (`240..254`).
namespace pt_apt_mat {
inline constexpr uint8_t kMinAptMat          = 240u;
inline constexpr uint8_t kOakParquetFloor    = 240u;
inline constexpr uint8_t kWallPlasterFine    = 241u;
inline constexpr uint8_t kLimestoneTile      = 242u;
inline constexpr uint8_t kSubwayWallTile     = 243u;
inline constexpr uint8_t kClearArchGlass     = 244u;
inline constexpr uint8_t kSilveredMirror     = 245u;
inline constexpr uint8_t kLinenFabric        = 246u;
inline constexpr uint8_t kWovenRugTowel      = 247u;
inline constexpr uint8_t kGlazedPorcelain    = 248u;
inline constexpr uint8_t kBrushedChromeBrass = 249u;
inline constexpr uint8_t kDarkAnodizedMetal  = 250u;
inline constexpr uint8_t kWarmPracticalLamp  = 251u;
inline constexpr uint8_t kTurnedOakWood      = 252u;
inline constexpr uint8_t kBotanicalLeaf      = 253u;
inline constexpr uint8_t kPebbledGymVinyl    = 254u;
inline constexpr uint8_t kMaxAptMat          = 254u;

[[nodiscard]] inline constexpr bool is_apartment_mat(uint8_t mat_id) noexcept {
  return mat_id >= kMinAptMat && mat_id <= kMaxAptMat;
}
}  // namespace pt_apt_mat

namespace pt_detail {

/// Evaluates physically based procedural PBR surface properties for apartment IDs (`240..254`).
[[nodiscard]] SurfaceProps eval_pt_apartment_material(
    const HitInfo& hit,
    const V3& wo = {0.0f, 0.0f, 1.0f}) noexcept;

/// Evaluates direct Fresnel + GGX specular for frameless architectural clear glass (`244`).
[[nodiscard]] V3 eval_pt_arch_glass_direct(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    const V3& wi) noexcept;

/// Samples thin-sheet dual-interface Fresnel reflection / clean transmission for `kClearArchGlass` (`244`).
[[nodiscard]] bool sample_pt_arch_glass_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight,
    bool& out_is_specular) noexcept;

/// Samples optically sharp silvered mirror reflection (`roughness < 0.035`, bypassing VNDF clamp).
[[nodiscard]] bool sample_pt_mirror_scatter(
    const SurfaceProps& sp,
    const HitInfo& hit,
    const V3& wo,
    Rng& rng,
    V3& out_wi,
    V3& out_weight) noexcept;

}  // namespace pt_detail

}  // namespace bs::render
