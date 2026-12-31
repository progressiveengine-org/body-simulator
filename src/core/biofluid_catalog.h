// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified Adult Biological Fluid Material Catalog (`bs_core`, C++23/C++26, ages 18-95y).
 *
 * Provides physically calibrated continuum mechanics (Carreau-Yasuda non-Newtonian shear-thinning
 * viscosity, density), interfacial wetting (surface tension, stratum corneum contact angle,
 * adhesion, cohesion), viscoelastic mucin filament mechanics (spinnbarkeit stretch-to-break
 * length, storage elastic modulus, evaporation), chemical composition (pH, water/particulate
 * fractions), and spectral optical transport (IOR, Beer-Lambert absorption sigma_a, Mie
 * scattering sigma_s, Henyey-Greenstein anisotropy g, linear RGB tint) across all adult human
 * biological fluids.
 *
 * Peer-reviewed biophysical references:
 *   - Cho & Kensey (1991, Biorheology): Carreau adult whole-blood shear-thinning parameters.
 *   - Baskurt, Hardeman, Rampling & Meiselman (2007): Hemorheology & hematocrit viscosity scaling.
 *   - Prahl (1999) / Bosschaart et al. (2014, Lasers Med Sci): Oxy/deoxy-hemoglobin optical spectra.
 *   - Tiffany (1991) / Bron et al. (2017, TFOS DEWS II): Tear film viscosity, surface tension & IOR.
 *   - Stokes & Davies (2007, Biorheology): Human whole saliva viscoelasticity & spinnbarkeit.
 *   - Lai et al. (2009, Adv Drug Deliv Rev): Airway, gastric & cervical mucus microrheology.
 *   - Woolley et al. (2014) / Penn et al. (2018): Human stool water fraction & viscosity across
 *     Bristol Stool Form Scale 1-7.
 *   - Levin (2003, Int J Impot Res) / Bachmann & Nevadunsky (2000): Adult mucosal transudate,
 *     estrogen/menopause modulation & viscoelastic lubrication rheology (FULL edition only).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace bs {

/// Canonical catalog of adult human biological fluids.
/// Reproductive and genital secretions are strictly compiled only when BS_EDITION_FULL == 1.
enum class BioFluidKind : uint8_t {
  Water = 0u,
  Saliva = 1u,
  TearFilm = 2u,
  EccrineSweat = 3u,
  Sebum = 4u,
  BloodArterial = 5u,
  BloodVenous = 6u,
  Plasma = 7u,
  LymphClear = 8u,
  ChyleMilky = 9u,
  Urine = 10u,
  GastricJuice = 11u,
  Bile = 12u,
  PancreaticJuice = 13u,
  NasalMucusWatery = 14u,
  NasalMucusThick = 15u,
  BronchialSputum = 16u,
  SynovialFluid = 17u,
  CerebrospinalFluid = 18u,
  ChymeFluid = 19u,
  FecalSlurryDiarrhea = 20u,
  SerousExudate = 21u,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  CervicalMucus = 22u,
  VestibularLubrication = 23u,
  PreEjaculate = 24u,
  SeminalFluid = 25u,
  MenstrualFluid = 26u,
#endif
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
inline constexpr size_t kBioFluidKindCount = 27u;
#else
inline constexpr size_t kBioFluidKindCount = 22u;
#endif

/// Complete continuum rheology, interfacial, viscoelastic, optical, and chemical properties
/// of an evaluated adult biological fluid.
struct BioFluidMaterialProps {
  BioFluidKind kind = BioFluidKind::Water;

  // Continuum density and Carreau-Yasuda shear-thinning rheology:
  //   mu(gamma_dot) = mu_inf + (mu_0 - mu_inf) * (1 + (lambda * gamma_dot)^a)^((n - 1) / a)
  float density_kg_m3 = 998.0f;             // Mass density (kg/m^3)
  float zero_shear_viscosity_pa_s = 0.00089f; // mu_0: low-shear plateau viscosity (Pa*s)
  float inf_shear_viscosity_pa_s = 0.00089f;  // mu_inf: high-shear asymptotic viscosity (Pa*s)
  float carreau_relaxation_s = 0.0f;        // lambda: characteristic relaxation time (s)
  float power_law_index_n = 1.0f;           // n: 1.0 = Newtonian; 0.35-0.65 = shear-thinning
  float yasuda_exponent_a = 2.0f;           // a: transition curvature (2.0 = standard Carreau)

  // Interfacial wetting & surface mechanics
  float surface_tension_n_m = 0.0720f;      // Air-liquid surface tension sigma (N/m)
  float skin_contact_angle_deg = 70.0f;     // Equilibrium sessile contact angle on adult skin (deg)
  float adhesion_01 = 0.25f;                // [0, 1] epithelial/dermal wall adhesion factor
  float cohesion_01 = 0.48f;                // [0, 1] internal bulk droplet cohesion factor

  // Viscoelastic mucin filament stretch & evaporative behavior
  float spinnbarkeit_m = 0.003f;            // Filament stretch-to-break length (m)
  float elastic_modulus_pa = 0.0f;          // Linear viscoelastic storage modulus G' (Pa)
  float evaporation_rate_01 = 0.88f;        // [0, 1] relative surface evaporative drying rate

  // Spectral refractive & Beer-Lambert / Mie volumetric optical transport
  float ior = 1.333f;                       // Refractive index [1.333, 1.410]
  std::array<float, 3> absorption_sigma_a_rgb{0.45f, 0.06f, 0.02f};   // Beer-Lambert sigma_a (1/m)
  std::array<float, 3> scattering_sigma_s_rgb{0.002f, 0.003f, 0.005f};// Mie turbidity sigma_s (1/m)
  float scattering_anisotropy_g = 0.90f;    // Henyey-Greenstein phase asymmetry g in [-1, 1]
  std::array<float, 3> base_tint_rgb{0.96f, 0.98f, 1.00f};            // Linear RGB surface/bulk tint

  // Acid-base & compositional fractions
  float pH = 7.00f;                         // Physiological pH
  float water_fraction_01 = 1.00f;          // [0, 1] water mass fraction
  float solid_particulate_01 = 0.00f;       // [0, 1] cellular, lipid, or solid particulate fraction
};

/// Live physiological state modulators driving dynamic material properties across fluids.
struct BioFluidStateMod {
  float urine_osmolarity_mosm_kg = 580.0f;  // [50, 1200] mOsm/kg (50=dilute clear .. 1200=dark amber)
  float blood_spo2_01 = 0.98f;              // [0.35, 1.00] systemic arterial O2 saturation (venous uses Fick delta)
  float hematocrit_01 = 0.42f;              // [0.15, 0.68] RBC volume fraction modulating blood viscosity & optics
  float chyle_opacity_01 = 0.18f;           // [0, 1] fasting amber lymph (0) -> postprandial milky chyle (1)
  float gastric_ph = 1.80f;                 // [1.2, 5.5] fasting HCl (~1.7) -> postprandial buffered (~3.8)
  float bristol_scale_1to7 = 3.8f;          // [1.0, 7.0] Bristol Stool Form Scale (1=hard dry .. 7=watery diarrhea)
  float rhinitis_purulence_01 = 0.0f;       // [0, 1] clear serous mucus (0) -> yellow-green MPO mucopurulent (1)
  float hydration_01 = 0.60f;               // [0, 1] systemic hydration (0=dehydrated .. 1=well-hydrated)
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float arousal_01 = 0.0f;                  // [0, 1] autonomic arousal level modulating lubrication rheology
  float menstrual_phase_01 = 0.50f;         // [0, 1] cycle phase (0.08=menses, 0.50=ovulatory peak, 0.90=luteal)
  float estrogen_status_01 = 0.85f;         // [0, 1] adult estradiol trophic index (0.15 postmenopausal .. 1.0 peak)
#endif
};

/// Evaluates physically calibrated material, rheological, and optical properties for `kind`
/// modulated by live physiological state `mod`. Out-of-range kinds cleanly fall back to Water.
[[nodiscard]] BioFluidMaterialProps evaluate_biofluid_material(
    BioFluidKind kind,
    const BioFluidStateMod& mod = {}) noexcept;

/// Evaluates Carreau-Yasuda dynamic viscosity mu(shear_rate_s) in Pa*s.
/// Strictly monotonically non-increasing with shear_rate_s >= 0 (strictly decreasing when n < 1 and mu_0 > mu_inf).
[[nodiscard]] float evaluate_carreau_viscosity_pa_s(
    const BioFluidMaterialProps& mat,
    float shear_rate_s) noexcept;

/// Returns canonical lowercase ASCII snake_case slug for `kind` (falls back to `"water"` if out-of-range).
[[nodiscard]] std::string_view biofluid_kind_name(BioFluidKind kind) noexcept;

/// Parses a case-insensitive ASCII slug or common clinical alias into a `BioFluidKind`.
/// Reproductive fluid slugs are recognized only when BS_EDITION_FULL == 1.
[[nodiscard]] std::optional<BioFluidKind> parse_biofluid_kind(std::string_view slug) noexcept;

/// Two-argument convenience overload matching repository parser conventions.
[[nodiscard]] bool parse_biofluid_kind(std::string_view slug, BioFluidKind& out) noexcept;

/// Returns true iff `kind` is a reproductive/genital biofluid (always false when BS_EDITION_FULL == 0).
[[nodiscard]] constexpr bool is_reproductive_biofluid(BioFluidKind kind) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return kind == BioFluidKind::CervicalMucus ||
         kind == BioFluidKind::VestibularLubrication ||
         kind == BioFluidKind::PreEjaculate ||
         kind == BioFluidKind::SeminalFluid ||
         kind == BioFluidKind::MenstrualFluid;
#else
  (void)kind;
  return false;
#endif
}

/// Returns a compile-time array of all active `BioFluidKind` enumerators for the current edition.
[[nodiscard]] constexpr std::array<BioFluidKind, kBioFluidKindCount> all_biofluid_kinds() noexcept {
  return {
      BioFluidKind::Water,
      BioFluidKind::Saliva,
      BioFluidKind::TearFilm,
      BioFluidKind::EccrineSweat,
      BioFluidKind::Sebum,
      BioFluidKind::BloodArterial,
      BioFluidKind::BloodVenous,
      BioFluidKind::Plasma,
      BioFluidKind::LymphClear,
      BioFluidKind::ChyleMilky,
      BioFluidKind::Urine,
      BioFluidKind::GastricJuice,
      BioFluidKind::Bile,
      BioFluidKind::PancreaticJuice,
      BioFluidKind::NasalMucusWatery,
      BioFluidKind::NasalMucusThick,
      BioFluidKind::BronchialSputum,
      BioFluidKind::SynovialFluid,
      BioFluidKind::CerebrospinalFluid,
      BioFluidKind::ChymeFluid,
      BioFluidKind::FecalSlurryDiarrhea,
      BioFluidKind::SerousExudate,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      BioFluidKind::CervicalMucus,
      BioFluidKind::VestibularLubrication,
      BioFluidKind::PreEjaculate,
      BioFluidKind::SeminalFluid,
      BioFluidKind::MenstrualFluid,
#endif
  };
}

}  // namespace bs
