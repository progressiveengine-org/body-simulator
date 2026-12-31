// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified BioFluid Optical BRDF/BSDF & Wet-Skin Clearcoat Shader Evaluator
 * (`bs_render`, C++23/26 + GLSL ES 3.20).
 *
 * Self-contained physical optics module shared across:
 *   1. CPU Path Tracer (`src/render/pathtracer/pt_materials.cpp`),
 *   2. GLES 3.2 GPU Compute Path Tracer (`src/render/pathtracer/pt_gpu_compute.cpp`), and
 *   3. Studio PBR Real-Time Shaders (`src/render/studio_pbr/`).
 *
 * Physical models implemented:
 *   - Exact unpolarized dielectric Fresnel reflectance F(cos_theta_i, ior) + two-medium TIR,
 *   - Exact Beer-Lambert spectral extinction transmittance T(d) = exp(-(sigma_a + sigma_s) * d),
 *   - Normalized Henyey-Greenstein Mie/Rayleigh scattering phase function P_HG(cos_theta, g),
 *   - Energy-conserving surface BSDF (R + T_ballistic + S_mie <= 1.0 across all angles & fluids),
 *   - Wet-skin optical coupling (Lekner-Dorf internal-reflection porous darkening, GGX roughness
 *     drop, dielectric clearcoat boost, and two-pass Beer-Lambert/Mie fluid coating tinting),
 *   - Ready-to-embed GLSL ES 3.20 helper shader source (`biofluid_glsl_eval_snippet()`).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace bs::render {

/// Physical optical category for biological fluids and secretions.
enum class BioFluidOpticalKind : uint8_t {
  Water = 0u,          // Pure physiological water / reference saline (IOR 1.333)
  Tears = 1u,          // Precorneal aqueous-mucin-lipid tear film (IOR 1.337)
  Sweat = 2u,          // Eccrine sweat; clinical_mod_01 shifts watery -> sebum-mixed
  Urine = 3u,          // clinical_mod_01: 0.0 dilute straw (100 mOsm/kg) -> 1.0 amber (1200 mOsm/kg)
  Csf = 4u,            // Cerebrospinal fluid; 0.0 crystal-clear -> 1.0 turbid xanthochromic
  SynovialFluid = 5u,  // Hyaluronate joint fluid; 0.0 clear straw -> 1.0 inflammatory turbid
  SerousFluid = 6u,    // Pleural/peritoneal transudate (0.0) -> cloudy exudate (1.0)
  Saliva = 7u,         // Seromucous oral saliva; 0.0 clear -> 1.0 aerated mucoid
  NasalMucus = 8u,     // 0.0 clear watery rhinorrhea -> 1.0 turbid yellow-green mucopurulent
  BronchialMucus = 9u, // 0.0 clear mucoid -> 1.0 thick yellow-green purulent sputum
  Blood = 10u,         // 0.0 dark burgundy venous (SpO2 70%) -> 1.0 bright crimson arterial (SpO2 99%)
  Plasma = 11u,        // 0.0 pale straw plasma -> 1.0 icteric/lipemic turbid serum
  LymphChyle = 12u,    // 0.0 clear pale amber fasting lymph -> 1.0 opaque milky-white chyle
  Bile = 13u,          // 0.0 golden-yellow hepatic bile -> 1.0 dark olive-emerald gallbladder bile
  GastricJuice = 14u,  // 0.0 clear fasting acid-mucin -> 1.0 cloudy bilious gastric fluid
  Sebum = 15u,         // Cutaneous sebaceous lipid film (IOR 1.410)
  GiContent = 16u,     // 0.0 watery pale-brown Bristol 7 -> 1.0 dense dark-brown Bristol 1-4 slurry
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  CervicalMucus = 32u,         // Egg-white stretchy translucent mucin (IOR 1.348) -> thick luteal
  VestibularLubrication = 33u, // Crystal-clear silky fluid (IOR 1.342, rough 0.012) + subtle opalescence
  PreEjaculate = 34u,          // Crystal-clear silky bulbourethral mucoid secretion (IOR 1.344)
  SeminalFluid = 35u,          // Opalescent pearl-white translucent Mie scattering (g = 0.72)
  MenstrualFluid = 36u,        // Deep crimson-burgundy viscous blood + endometrial mucin (IOR 1.392)
#endif
};

/// Clean POD physical optical parameters for a biological fluid volume or surface film.
struct BioFluidOpticalParams {
  float ior = 1.333f;                                      // Refractive index (1.333 .. 1.412)
  float roughness = 0.008f;                                // GGX microfacet surface roughness [0.005..0.50]
  std::array<float, 3> sigma_a_rgb{0.35f, 0.06f, 0.015f};  // Beer-Lambert absorption coeff (m^-1), linear RGB
  std::array<float, 3> sigma_s_rgb{0.001f, 0.002f, 0.004f}; // Mie/Rayleigh scattering coeff (m^-1), linear RGB
  float g_hg = 0.05f;                                      // Henyey-Greenstein phase anisotropy in (-0.95, 0.95)
  float turbidity_01 = 0.0f;                               // Particulate opacity / turbidity [0..1]
  float meniscus_wet_darkening_01 = 0.24f;                 // Porous substrate TIR darkening depth [0..1]
  float film_thickness_mm = 0.15f;                         // Characteristic thin-film / meniscus thickness (mm)
  std::array<float, 3> scatter_tint_rgb{0.94f, 0.98f, 1.0f}; // Bulk scattered light tint (linear RGB)
  float clearcoat_boost_01 = 0.96f;                        // Wet-film dielectric clearcoat weight target [0..1]
};

/// Inputs to `evaluate_biofluid_surface_bsdf(...)`.
struct BioFluidBsdfInput {
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};              // Unit surface normal N
  std::array<float, 3> view_dir{0.0f, 1.0f, 0.0f};            // Unit outgoing view direction V
  std::array<float, 3> light_dir{0.0f, 1.0f, 0.0f};           // Unit incoming light direction L
  std::array<float, 3> env_reflect_radiance{1.0f, 1.0f, 1.0f}; // Reflected environment radiance
  std::array<float, 3> background_radiance{1.0f, 1.0f, 1.0f};  // Transmitted background radiance
  std::array<float, 3> light_radiance{1.0f, 1.0f, 1.0f};       // Direct light radiance for Mie/GGX
  float path_length_m = -1.0f;  // Optical path length (m); < 0 derives from film_thickness_mm / cos_t
};

/// Result of `evaluate_biofluid_surface_bsdf(...)`.
struct BioFluidSurfaceEval {
  float fresnel_r = 0.0f;                                       // Exact dielectric Fresnel R in [0, 1]
  std::array<float, 3> specular_reflectance{0.0f, 0.0f, 0.0f};  // Specular reflected radiance (F * env_rad)
  std::array<float, 3> direct_specular_rgb{0.0f, 0.0f, 0.0f};   // Direct GGX NEE highlight (D * G_vis * F * ndl * L)
  std::array<float, 3> transmitted_rgb{0.0f, 0.0f, 0.0f};       // Ballistic Beer-Lambert transmitted radiance
  std::array<float, 3> mie_scatter_rgb{0.0f, 0.0f, 0.0f};       // Bulk Mie single/multi-scatter radiance
  std::array<float, 3> total_radiance{0.0f, 0.0f, 0.0f};        // specular_reflectance + transmitted_rgb + mie_scatter_rgb
  std::array<float, 3> total_energy_rgb{0.0f, 0.0f, 0.0f};      // Directional energy budget R + T + S <= 1.0 per RGB
  float ggx_brdf_scalar = 0.0f;                                 // Scalar microfacet GGX lobe D * G_vis * F_micro
  float hg_phase = 0.0f;                                        // Henyey-Greenstein phase P_HG(cos_scatter, g)
};

/// Dry or wet skin/mucosa material channels coupled with `SurfaceWetnessField`.
struct WetSkinMaterialState {
  std::array<float, 3> albedo_linear{0.58f, 0.40f, 0.32f};  // Linear diffuse skin/mucosa albedo
  float roughness = 0.42f;                                  // Base surface roughness [0.005..1.0]
  float clearcoat_weight = 0.06f;                           // Dielectric clearcoat weight [0..1]
  float clearcoat_roughness = 0.24f;                        // Clearcoat microfacet roughness [0.005..1.0]
  float ior = 1.40f;                                        // Effective top-layer dielectric IOR
  float subsurface_weight = 1.0f;                           // Subsurface scattering visibility [0..1]
};

/// Returns physically calibrated optical parameters for any fluid kind and clinical modulator [0..1].
[[nodiscard]] BioFluidOpticalParams make_biofluid_optical_params(
    BioFluidOpticalKind kind,
    float clinical_mod_01 = 0.0f) noexcept;

/// Returns a pure-ASCII snake_case identifier for the fluid kind.
[[nodiscard]] const char* biofluid_optical_kind_name(BioFluidOpticalKind kind) noexcept;

/// Returns the static list and count of all fluid kinds active in the current build edition.
[[nodiscard]] size_t biofluid_optical_kind_list(const BioFluidOpticalKind*& out_kinds) noexcept;

/// Exact unpolarized dielectric Fresnel reflectance F(cos_theta_i, ior) for air (n=1) -> fluid (n=ior).
[[nodiscard]] float evaluate_biofluid_fresnel(float cos_theta_i, float ior) noexcept;

/// Exact unpolarized dielectric Fresnel reflectance between arbitrary media eta_i -> eta_t (handles TIR).
[[nodiscard]] float evaluate_biofluid_fresnel_interface(
    float cos_theta_i,
    float eta_i,
    float eta_t) noexcept;

/// Exact Beer-Lambert spectral extinction transmittance T(d) = exp(-(sigma_a + sigma_s) * d) in [0..1].
[[nodiscard]] std::array<float, 3> evaluate_beer_lambert_transmittance(
    const BioFluidOpticalParams& p,
    float path_length_m) noexcept;

/// Exact normalized Henyey-Greenstein scattering phase function P_HG(cos_theta, g).
[[nodiscard]] float evaluate_henyey_greenstein_phase(float cos_theta, float g) noexcept;

/// Evaluates combined Fresnel reflection, GGX direct specular, Beer-Lambert ballistic transmission,
/// and Mie bulk single/multiple scattering with strict energy conservation (R + T + S <= 1.0).
[[nodiscard]] BioFluidSurfaceEval evaluate_biofluid_surface_bsdf(
    const BioFluidOpticalParams& params,
    const BioFluidBsdfInput& in) noexcept;

/// Applies physically grounded wet-skin optical coupling to a dry skin or mucosa surface:
///   - Lekner-Dorf porous internal-reflection darkening (`albedo *= mix(1.0, 0.72..0.88, film)`),
///   - Surface roughness reduction (`rough -> mix(rough, fluid.roughness, coverage)`),
///   - High-gloss dielectric clearcoat boost (`coat -> max(coat, coverage * 0.96)`),
///   - Two-pass Beer-Lambert & Mie coating tinting for colored/turbid fluids.
[[nodiscard]] WetSkinMaterialState apply_wet_film_to_skin_material(
    const WetSkinMaterialState& dry_skin,
    const BioFluidOpticalParams& fluid,
    float coverage_01,
    float film_thickness_mm = -1.0f,
    float skin_porosity_01 = 0.75f) noexcept;

/// Returns ready-to-embed GLSL ES 3.20 (and ES 3.00 compatible) helper source defining
/// `BioFluidOptics`, `evalBioFluidFresnel`, `evalBioFluidFresnelInterface`,
/// `evalBioFluidTransmittance`, `evalBioFluidHenyeyGreenstein`, `evalBioFluidSurfaceBsdf`,
/// `applyWetFilmToSkin`, and `applyWetFilmToSkinFull`.
[[nodiscard]] const char* biofluid_glsl_eval_snippet() noexcept;

}  // namespace bs::render
