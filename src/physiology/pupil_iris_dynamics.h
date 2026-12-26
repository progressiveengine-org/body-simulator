// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.11 (v119) SOTA Physiological Pupillometry, Elastic Iris Stroma Biomechanics,
 * Bilateral Anisocoria, Dynamic PLR/Hippus & Choroidal Fundus Optics (`bs_physiology`, C++26, adults 18-95y).
 *
 * Grounded in peer-reviewed ophthalmology & visual optics:
 *   - Watson & Yellott (2012, Journal of Vision 12(10):12) — unified adult light-adapted pupil diameter
 *     formula D_U(L, a, y, e) spanning 1e-4 .. 1e5 cd/m^2, field area, binocularity & adult age 18-95y.
 *   - Winn et al. (1994, IOVS) — adult senile miosis attenuation across 18-95y (scotopic ~7.8 mm -> ~4.4 mm).
 *   - Wyatt (2000, Vision Research 40:2167) — incompressible constant-area radial iris meshwork elasticity:
 *       u_area(r; r_p) = (r^2 - r_p^2) / (1 - r_p^2),
 *       r_rest(r; r_p) = sqrt(r_0^2 + (1 - r_0^2) * u_area(r; r_p))
 *     preserving stromal annulus area so the collarette, Fuchs crypts & radial trabeculae accordion-compress
 *     toward the limbus in mydriasis (up to 8.5 mm) and stretch smoothly in pinpoint miosis (down to 1.4 mm),
 *     driving concentric Schwalbe contraction furrows & scalloped pupillary ruff width dynamically!
 *   - Bergamin & Kardon (2003) / Fan & Yao (2011) — asymmetric Pupillary Light Reflex (PLR) dynamics
 *     (latency ~210-250 ms, brisk sphincter constriction tau_c ~0.14 s, slower sympathetic redilation
 *     tau_d ~0.65 s, plus spontaneous autonomic pupillary hippus ~0.45 Hz).
 *   - Kasthurirangan & Glasser (2005) — near-response accommodative miosis with presbyopic roll-off.
 *   - Clinical neuro-ophthalmology & pharmacology: opioid pinpoint miosis, atropine M3 mydriasis,
 *     sympathetic adrenaline surge, Horner oculosympathetic anisocoria (+ mild upper-lid ptosis),
 *     and CN III oculomotor palsy blown pupil (+ ipsilateral levator ptosis).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "core/body_params.h"

namespace bs::physiology {

/// Clinical, environmental & neuro-ophthalmological pupil presets.
enum class PupilClinicalPreset : uint8_t {
  NormalPhotopic = 0u,        // Standard studio / bright indoor (~120 cd/m^2 -> ~3.3 mm young, ~2.6 mm 85y)
  BrightSunlight = 1u,        // Direct daylight (~6000 cd/m^2 -> ~2.0-2.2 mm brisk photopic miosis)
  DimIndoor = 2u,             // Dim evening room (~5 cd/m^2 -> ~5.2 mm young, ~3.6 mm 85y)
  DarkScotopic = 3u,          // Darkroom / night vision (~0.005 cd/m^2 -> ~7.5-8.1 mm young, ~4.5 mm 85y)
  AdrenalineFightFlight = 4u, // Sympathetic surge (fear/pain/adrenaline -> ~6.8-7.5 mm mydriasis in normal light)
  NearReading = 5u,           // Near accommodation triad (0.28 m focus -> accommodative miosis ~2.4-2.8 mm)
  OpioidPinpoint = 6u,        // Edinger-Westphal parasympathetic drive -> ~1.45-1.75 mm extreme pinpoint miosis
  AtropineMydriasis = 7u,     // Muscarinic M3 blockade -> ~8.0-8.5 mm fixed pharmacologic mydriasis
  HornerLeft = 8u,            // Left oculosympathetic palsy: Left miotic (~2.2 mm) vs Right (~4.8 mm) + L mild ptosis
  Cn3PalsyRight = 9u,         // Right CN III parasympathetic palsy: Right blown (~7.8 mm) vs Left (~3.1 mm) + R ptosis
};

/// Input stimulus & physiological context for bilateral pupil & iris biomechanics evaluation.
struct PupilDynamicsInput {
  PupilClinicalPreset preset = PupilClinicalPreset::NormalPhotopic;
  bool override_luminance = false;
  float ambient_luminance_cd_m2 = 120.0f;  // [1e-4 .. 1e5] cd/m^2 adapting luminance
  float field_area_deg2 = 3000.0f;         // [10 .. 10000] deg^2 (~60 deg diameter visual field)
  float focus_distance_m = 2.0f;           // [0.15 .. 20.0] m viewing distance (accommodative near reflex)
  float sympathetic_arousal_01 = 0.0f;     // [0..1] stress, fear, emotional weeping, cognitive load, pain
  float coaxial_flash_01 = 0.0f;           // [0..1] coaxial camera flash / ophthalmoscope -> choroidal fundus reflex
  float time_s = 0.0f;                     // [s] phase clock for spontaneous autonomic pupillary hippus (~0.45 Hz)
  bool enable_hippus = false;              // True enables physiological ~0.45 Hz micro-oscillation (+-0.11 mm)
  bool physiologic_anisocoria = false;     // Benign ~0.40 mm bilateral difference (~20% healthy adults)
  float override_diameter_l_mm = -1.0f;    // > 0 directly sets Left pupil diameter [1.35..8.60] mm
  float override_diameter_r_mm = -1.0f;    // > 0 directly sets Right pupil diameter [1.35..8.60] mm
  float override_rel_radius_l = -1.0f;     // > 0 directly sets Left relative limbal radius [0.118..0.755]
  float override_rel_radius_r = -1.0f;     // > 0 directly sets Right relative limbal radius [0.118..0.755]
};

/// Single-eye clinical pupillometry & Wyatt (2000) incompressible iris biomechanics metrics.
struct PupilEyeMetrics {
  float diameter_mm = 3.20f;               // [1.35 .. 8.60] mm physical optical pupil diameter
  float limbus_diameter_mm = 11.40f;       // [10.8 .. 12.2] mm adult white-to-white corneal diameter
  float relative_radius_01 = 0.281f;       // [0.118 .. 0.755] r_p = diameter_mm / limbus_diameter_mm
  float collarette_radius_01 = 0.440f;     // Live collarette radius under Wyatt constant-area deformation
  float radial_compression_ratio = 1.00f;  // (1 - r_0) / (1 - r_p): <1 stretched (miosis), >1 compressed (mydriasis)
  float contraction_furrow_01 = 0.12f;     // [0..1] Schwalbe concentric ciliary fold depth (peaks in mydriasis)
  float ruff_visibility_01 = 0.85f;        // [0..1] Ectropion uveae pigmented collar fullness (peaks in miosis)
  float sphincter_tone_01 = 0.45f;         // [0..1] M. sphincter pupillae parasympathetic tone (CN III)
  float dilatator_tone_01 = 0.30f;         // [0..1] M. dilatator pupillae sympathetic tone (cervical chain)
  float lid_ptosis_01 = 0.0f;              // [0..1] Associated ipsilateral upper-lid droop (Horner / CN III palsy)
};

/// Full bilateral pupillometry, autonomic reflex parameters & GPU shader uniform state.
struct PupilDynamicsState {
  PupilClinicalPreset preset = PupilClinicalPreset::NormalPhotopic;
  PupilEyeMetrics left{};
  PupilEyeMetrics right{};
  float anisocoria_mm = 0.0f;              // |D_L - D_R| in mm (> 0.5 mm clinically notable)
  float effective_luminance_cd_m2 = 120.0f;
  float senile_miosis_factor_01 = 0.0f;    // [0..1] age-related reduction in scotopic max aperture (18 -> 95y)
  float accommodative_delta_mm = 0.0f;     // Near-triad constriction offset (mm)
  float hippus_delta_mm = 0.0f;            // Instantaneous autonomic hippus micro-oscillation (mm)
  float plr_latency_ms = 225.0f;           // Neuro-synaptic PLR latency (~205-265 ms, slower with age)
  float constriction_tau_s = 0.14f;        // Fast sphincter constriction time constant (s)
  float redilation_tau_s = 0.65f;          // Slower sympathetic dilatator recovery time constant (s)
  float fundus_reflex_01 = 0.0f;           // [0..1] Coaxial deep-ruby choroidal fundus retroreflection strength
  // GPU uniform `uPupilState`: (pupil_r_left, pupil_r_right, furrow_relief_01, fundus_reflex_01)
  std::array<float, 4> shader_pupil_state{0.281f, 0.281f, 0.35f, 0.0f};
};

/// Real-time temporal state for dynamic Pupillary Light Reflex (PLR) step simulation.
struct PupilPlrStepState {
  float current_l_mm = 3.30f;
  float current_r_mm = 3.30f;
  float time_s = 0.0f;
};

/// Canonical reference pupil relative radius (`r_0 = 0.28`, ~3.2 mm) used by baked iris stroma textures.
inline constexpr float kCanonicalIrisRefPupilR = 0.28f;
/// Canonical reference collarette relative radius at `r_0 = 0.28`.
inline constexpr float kCanonicalCollaretteRefR = 0.44f;

/// Parses CLI/UI clinical pupil preset slug:
/// `"studio"`, `"photopic"`, `"sunlight"`, `"bright"`, `"dim"`, `"scotopic"`, `"dark"`,
/// `"adrenaline"`, `"near"`, `"pinpoint"`, `"opioid"`, `"atropine"`, `"mydriasis"`,
/// `"horner_l"`, `"horner"`, `"cn3_r"`, `"blown_r"`.
[[nodiscard]] bool parse_pupil_clinical_preset(std::string_view slug, PupilClinicalPreset& out_preset) noexcept;

/// Watson & Yellott (2012) unified adult light-adapted steady-state pupil diameter (mm)
/// for luminance `L` (cd/m^2), field area `a` (deg^2), adult age `y` [18..95], binocular (`e = 1.0`).
[[nodiscard]] float watson_yellott_pupil_diameter_mm(
    float luminance_cd_m2,
    float field_area_deg2,
    float age_years,
    bool binocular = true) noexcept;

/// Wyatt (2000) incompressible constant-area radial iris homeomorphism:
/// maps live normalized radius `r_live in [r_pupil, 1.0]` back to canonical texture radius `r_rest in [r_ref, 1.0]`.
[[nodiscard]] float wyatt_rest_radius_from_live(
    float r_live,
    float r_pupil,
    float r_ref = kCanonicalIrisRefPupilR) noexcept;

/// Exact analytical inverse of `wyatt_rest_radius_from_live`:
/// maps a canonical iris landmark `r_rest in [r_ref, 1.0]` (e.g. collarette 0.44) to its live radius at `r_pupil`.
[[nodiscard]] float wyatt_live_radius_from_rest(
    float r_rest,
    float r_pupil,
    float r_ref = kCanonicalIrisRefPupilR) noexcept;

/// Evaluates full bilateral SOTA pupillometry, Wyatt (2000) elastic iris biomechanics & GPU uniforms.
[[nodiscard]] PupilDynamicsState evaluate_pupil_iris_dynamics(
    const BodyGenome& genome,
    const PupilDynamicsInput& input = {}) noexcept;

/// Advances dynamic asymmetric PLR constriction/redilation + autonomic hippus by `dt_s` toward target stimulus.
[[nodiscard]] PupilDynamicsState step_pupil_light_reflex(
    PupilPlrStepState& step_state,
    const BodyGenome& genome,
    const PupilDynamicsInput& target_input,
    float dt_s) noexcept;

}  // namespace bs::physiology
