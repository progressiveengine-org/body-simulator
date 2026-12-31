// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Parametric Adult Pubic/Body Hair & Granular Appearance Controls Schema
 * (`bs_core`, C++26, strictly adults 18.0-95.0 years).
 *
 * Provides the authoritative, ABI-consistent data model, physiological adult
 * defaults, bounds validation, compile-time edition enforcement, interactive
 * 2D mouse-brush spatial density mask engine, and zero-dependency JSON/CLI
 * serializer for user-adjustable body, facial, scalp, skin, nail, and
 * FULL-edition perineal/mammary appearance controls.
 *
 * Coordinate convention for the 16x16 pubic hair spatial mask (`custom_mask`):
 *   - `u_norm in [-1.0, +1.0]`: lateral axis across mons pubis & inguinal borders
 *     (`0.0` = anatomical midline, `-1.0` = right border `-80 mm`,
 *      `+1.0` = left border `+80 mm`).
 *   - `v_norm in [0.0, 1.0]`: inferior-to-superior axis along mons pubis
 *     (`0.0` = inferior perineal/posterior-labial margin,
 *      `1.0` = superior suprapubic/infra-umbilical margin; span `160 mm`).
 *   - Interactive canvas brush coordinates `(u_01, v_01)` map linearly via
 *     `u_norm = 2.0f * u_01 - 1.0f` and `v_norm = v_01`.
 *
 * Edition policy:
 *   - Struct layouts are strictly ABI-identical across `BS_EDITION_CENSORED`
 *     and `BS_EDITION_FULL`.
 *   - `PubicHairSpec` and bare `MammaryDetailSpec` prominence are FULL-edition
 *     active; in `BS_EDITION_CENSORED`, `enforce_edition_appearance_controls`
 *     neutralizes them cleanly while preserving valid struct invariants.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/body_params.h"
#include "core/human_genotype.h"

namespace bs {

/// Spatial shape / grooming presets for adult pubic hair (FULL edition active).
enum class PubicHairShapePreset : uint8_t {
  NaturalTriangle = 0u,
  FullNaturalExtended = 1u,
  TrimmedNeat = 2u,
  LandingStrip = 3u,
  InvertedTriangle = 4u,
  BrazilianMinimal = 5u,
  BareShaved = 6u,
  SparseSenescent = 7u,
  CustomPaintedMask = 8u,
};

/// Frontal scalp hairline silhouette morphology.
enum class HairlineShape : uint8_t {
  Oval = 0u,
  Straight = 1u,
  WidowsPeak = 2u,
  RecededM = 3u,
};

/// Free-edge nail plate contour shape.
enum class NailShape : uint8_t {
  Natural = 0u,
  Square = 1u,
  Oval = 2u,
  Almond = 3u,
};

/// Parametric adult pubic hair specification (strictly FULL edition active;
/// neutralized in `BS_EDITION_CENSORED` by `enforce_edition_appearance_controls`).
struct PubicHairSpec {
  static constexpr size_t kPubicMaskDim = 16u;
  static constexpr size_t kPubicMaskCellCount = kPubicMaskDim * kPubicMaskDim;
  static constexpr float kPubicHalfSpanXMm = 80.0f;
  static constexpr float kPubicSpanYMm = 160.0f;

  PubicHairShapePreset shape_preset = PubicHairShapePreset::NaturalTriangle;

  // Follicular density, volume, shaft mechanics & length
  float density_01 = 0.72f;         // [0.0, 1.0] follicular density per cm^2
  float abundance_01 = 0.68f;       // [0.0, 1.0] overall volume/fullness/bushiness multiplier
  float coarseness_um = 92.0f;      // [50.0, 140.0] um terminal shaft thickness & wiry stiffness
  float curl_tightness_01 = 0.68f;  // [0.0, 1.0] wavy to tightly coiled terminal curl
  float length_mm = 34.0f;          // [0.0, 75.0] mm (0 shaved, 3-8 trimmed, 28-48 natural)

  // Anatomical placement & extent controls
  float superior_extent_01 = 0.55f;        // [0.0, 1.0] height up mons pubis toward linea alba / umbilicus
  float lateral_width_01 = 0.55f;          // [0.0, 1.0] narrow strip -> natural triangle -> inguinal/inner-thigh
  float labial_inferior_extent_01 = 0.60f; // [0.0, 1.0] extension along outer labia majora / perineal border
  float center_offset_x_mm = 0.0f;         // [-15.0, +15.0] mm subtle natural L/R asymmetry (+ = anatomical left)
  float vertical_offset_mm = 0.0f;         // [-20.0, +20.0] mm placement shift on mons pubis (+ = superior)

  // Pigmentation & follicular senescence
  float graying_01 = -1.0f;         // [0.0, 1.0], or -1.0 = auto-follow age/genotype
  float melanin_shift = 0.0f;       // [-0.5, +0.5] darker (+)/lighter (-) relative to scalp hair

  // Interactive 2D mouse-painted spatial density map (`(u in [-1,1], v in [0,1])`)
  std::array<uint8_t, kPubicMaskDim * kPubicMaskDim> custom_mask{};
  bool custom_mask_active = false;
};

/// Generic regional body-hair patch controls (limbs, trunk, lumbar).
struct BodyHairZoneSpec {
  float density_01 = 0.25f;      // [0.0, 1.0] follicular density
  float length_mm = 10.0f;       // [0.0, 60.0] mm shaft length
  float coarseness_um = 65.0f;   // [25.0, 130.0] um terminal/intermediate shaft diameter
  float coverage_01 = 0.50f;     // [0.0, 1.0] anatomical zone spread/coverage
};

/// Axillary (underarm) hair controls with shaving and explicit trim support.
struct AxillaryHairSpec {
  float density_01 = 0.55f;      // [0.0, 1.0] follicular density
  float length_mm = 22.0f;       // [0.0, 65.0] mm unshaved terminal length
  float coarseness_um = 82.0f;   // [35.0, 135.0] um shaft diameter
  float coverage_01 = 0.65f;     // [0.0, 1.0] axillary fossa coverage
  float shaved_01 = 0.0f;        // [0.0, 1.0] 0 = unshaved, 1 = clean-shaven
  float trim_length_mm = -1.0f;  // -1.0 = untrimmed, or [0.0, 65.0] mm explicit trim cap
};

/// Bilateral superciliary eyebrow controls.
struct EyebrowAppearanceSpec {
  float thickness_01 = 0.50f;     // [0.0, 1.0] vertical brow band thickness
  float arch_height_01 = 0.50f;   // [0.0, 1.0] superciliary arch height
  float density_01 = 0.72f;       // [0.0, 1.0] strand density
  float glabella_fill_01 = 0.12f; // [0.0, 1.0] inter-brow medial fill
  float tail_length_01 = 0.65f;   // [0.0, 1.0] lateral supraorbital tail extent
};

/// Upper and lower palpebral eyelash controls.
struct EyelashAppearanceSpec {
  float upper_length_mm = 9.5f;   // [3.0, 18.0] mm upper lash length
  float lower_length_mm = 5.2f;   // [1.5, 11.0] mm lower lash length
  float curl_01 = 0.55f;          // [0.0, 1.0] upward curl intensity
  float density_01 = 0.72f;       // [0.0, 1.0] lash row fullness
};

/// Independent regional body, axillary, eyebrow, eyelash, and facial vellus hair controls.
struct RegionalBodyHairSpec {
  AxillaryHairSpec axillary{};
  BodyHairZoneSpec forearms_hands{0.25f, 9.0f, 52.0f, 0.55f};
  BodyHairZoneSpec lower_legs_thighs{0.30f, 11.0f, 58.0f, 0.60f};
  BodyHairZoneSpec chest_abdomen{0.05f, 4.0f, 40.0f, 0.15f};
  BodyHairZoneSpec back_lumbar{0.04f, 4.0f, 38.0f, 0.15f};
  EyebrowAppearanceSpec eyebrows{};
  EyelashAppearanceSpec eyelashes{};
  float facial_vellus_01 = 0.35f; // [0.0, 1.0] fine translucent peach-fuzz intensity
};

/// Granular scalp hair geometry, parting, hairline, and coloration controls.
struct ScalpHairAppearanceSpec {
  float length_cm = 32.0f;                              // [0.5, 90.0] cm
  float density_01 = 0.75f;                             // [0.0, 1.0]
  float coarseness_um = 72.0f;                          // [45.0, 115.0] um
  HairCurlClass curl_class = HairCurlClass::Type1B;
  float wave_amplitude_01 = 0.25f;                      // [0.0, 1.0]
  float volume_loft_01 = 0.50f;                         // [0.0, 1.0]
  float part_position = 0.0f;                           // [-1.0, +1.0] (-1 right, 0 center, +1 left)
  float hairline_height_mm = 0.0f;                      // [-15.0, +20.0] mm
  HairlineShape hairline_shape = HairlineShape::Oval;
  float frizz_flyaways_01 = 0.18f;                      // [0.0, 1.0]
  float tip_sun_bleach_01 = 0.12f;                      // [0.0, 1.0]
  float dye_blend_01 = 0.0f;                            // [0.0, 1.0]
  std::array<float, 3> dye_rgb{0.25f, 0.16f, 0.10f};    // [0.0, 1.0] per channel
};

/// Micro-scale cutaneous pigmentation, vascularity, relief, and aging controls.
struct SkinMicroAppearanceSpec {
  float freckle_density_01 = 0.12f;      // [0.0, 1.0]
  float freckle_spread_body_01 = 0.10f;  // [0.0, 1.0]
  float mole_nevus_density_01 = 0.15f;   // [0.0, 1.0]
  float vein_visibility_01 = 0.22f;      // [0.0, 1.0]
  float skin_oiliness_sheen_01 = 0.28f;  // [0.0, 1.0]
  float stretch_marks_01 = 0.05f;        // [0.0, 1.0]
  float cellulite_01 = 0.12f;            // [0.0, 1.0]
  float tan_intensity_01 = 0.12f;        // [0.0, 1.0]
  float wrinkle_depth_scale = 1.0f;      // [0.2, 2.0]
  float pore_size_scale = 1.0f;          // [0.5, 1.8]
  float scar_intensity_01 = 0.0f;        // [0.0, 1.0]
};

/// Fingernail and toenail length, silhouette, and cosmetic polish controls.
struct NailAppearanceSpec {
  float fingernail_length_mm = 2.0f;                      // [0.0, 18.0] mm
  float toenail_length_mm = 1.0f;                         // [0.0, 6.0] mm
  NailShape nail_shape = NailShape::Natural;
  float polish_opacity_01 = 0.0f;                         // [0.0, 1.0]
  std::array<float, 3> polish_rgb{0.78f, 0.22f, 0.28f};   // [0.0, 1.0] per channel
};

/// Areolar and nipple micro-anatomy controls (FULL edition active for bare detail;
/// neutralized in `BS_EDITION_CENSORED` by `enforce_edition_appearance_controls`).
struct MammaryDetailSpec {
  float areola_diameter_mm = 38.0f;       // [18.0, 68.0] mm
  float areola_pigment_01 = 0.35f;        // [0.0, 1.0]
  float nipple_diameter_mm = 11.0f;       // [6.0, 18.0] mm
  float nipple_projection_mm = 6.5f;      // [2.0, 16.0] mm
  float montgomery_tubercles_01 = 0.30f;  // [0.0, 1.0]
};

/// Granular craniofacial, auricular, lip, clavicular, and umbilical micro-sculpt controls.
struct FaceMicroSculptSpec {
  float canthal_tilt_deg = 2.0f;        // [-8.0, +10.0] deg
  float eyelid_crease_depth_01 = 0.55f; // [0.0, 1.0]
  float upper_lip_fullness = 0.50f;     // [0.0, 1.0]
  float lower_lip_fullness = 0.55f;     // [0.0, 1.0]
  float ear_size_scale = 1.0f;          // [0.75, 1.30]
  float ear_protrusion_deg = 0.0f;      // [-10.0, +20.0] deg
  float earlobe_attached_01 = 0.30f;    // [0.0, 1.0]
  float cheekbone_prominence = 0.50f;   // [0.0, 1.0]
  float jaw_width_scale = 1.0f;         // [0.75, 1.25]
  float chin_projection_mm = 0.0f;      // [-12.0, +12.0] mm
  float dimple_depth_01 = 0.0f;         // [0.0, 1.0]
  float clavicle_definition_01 = 0.45f; // [0.0, 1.0]
  float navel_depth_01 = 0.55f;         // [0.0, 1.0]
};

/// Complete user-adjustable parametric appearance specification for one adult human instance.
struct AppearanceControlsSpec {
  PubicHairSpec pubic_hair{};
  RegionalBodyHairSpec body_hair{};
  ScalpHairAppearanceSpec scalp_hair{};
  SkinMicroAppearanceSpec skin_micro{};
  NailAppearanceSpec nails{};
  MammaryDetailSpec mammary_detail{};
  FaceMicroSculptSpec face_micro{};
};

// ================================================================================================
// Spatial Pubic Hair Preset & Interactive Mouse-Brush Mask Engine
// ================================================================================================

/// Analytically stamps a `PubicHairShapePreset` silhouette into `spec.custom_mask` (16x16)
/// using `spec`'s current extent parameters so the user can interactively refine it with mouse strokes.
void stamp_pubic_hair_preset_mask(PubicHairSpec& spec, PubicHairShapePreset preset) noexcept;

/// Clears `spec.custom_mask` to zero and disables `spec.custom_mask_active`.
void clear_pubic_custom_mask(PubicHairSpec& spec) noexcept;

/// Applies one smooth Gaussian paint or erase brush stroke at normalized UI coordinates
/// `(u_01 in [0,1], v_01 in [0,1])` with brush radius `radius_01` and opacity `strength_01`.
/// If `spec.custom_mask_active` is false, first stamps `spec.shape_preset` into `custom_mask`.
void apply_pubic_mask_brush_stroke(
    PubicHairSpec& spec,
    float u_01,
    float v_01,
    float radius_01,
    float strength_01,
    bool erase_mode) noexcept;

/// Smoothly samples the spatial pubic-hair shape mask in `[0.0, 1.0]` at normalized anatomical
/// coordinates `(u_norm in [-1,1], v_norm in [0,1])`, applying `center_offset_x_mm` and
/// `vertical_offset_mm`, and using smooth bilinear interpolation on `custom_mask` when active.
[[nodiscard]] float sample_pubic_hair_mask(
    const PubicHairSpec& spec,
    float u_norm,
    float v_norm) noexcept;

/// Edition-guarded effective follicle density sampler in `[0.0, 1.0]` for 3D strand emission.
/// Always returns `0.0f` in `BS_EDITION_CENSORED` builds; in `BS_EDITION_FULL`, combines
/// `sample_pubic_hair_mask` with `density_01`, `abundance_01`, and `length_mm > 0`.
[[nodiscard]] float sample_pubic_hair_effective_density(
    const PubicHairSpec& spec,
    float u_norm,
    float v_norm) noexcept;

/// Resolves effective pubic hair graying fraction `[0.0, 1.0]`, evaluating age + IRF4
/// senescence when `spec.graying_01 < 0.0f` (auto-follow sentinel `-1.0`).
[[nodiscard]] float resolve_pubic_hair_graying_01(
    const PubicHairSpec& spec,
    const HumanGenotype& gt) noexcept;

/// Resolves effective axillary hair length (mm) accounting for `trim_length_mm` and `shaved_01`.
[[nodiscard]] float resolve_effective_axillary_length_mm(const AxillaryHairSpec& ax) noexcept;

// ================================================================================================
// Physiological Defaults, Validation & Compile-Time Edition Enforcement
// ================================================================================================

/// Synthesizes realistic adult (18-95y) appearance defaults coupled to age, sex, ancestry,
/// HIrisPlex-S/EDAR/TCHH/IRF4 genotype, and body genome, then enforces active edition rules.
[[nodiscard]] AppearanceControlsSpec make_default_appearance_controls(
    const BodyGenome& genome,
    const HumanGenotype& gt) noexcept;

/// Validates every parameter for finiteness and clinical/physiological bounds.
/// Returns empty `std::string_view` when valid, or an English ASCII diagnostic otherwise.
[[nodiscard]] std::string_view validate_appearance_controls(
    const AppearanceControlsSpec& spec) noexcept;

/// Enforces compile-time edition rules (`BS_EDITION_CENSORED` vs `BS_EDITION_FULL`).
/// In `BS_EDITION_CENSORED`, zeroes/neutralizes `pubic_hair` and bare `mammary_detail`
/// while preserving ABI consistency and valid parameter invariants.
void enforce_edition_appearance_controls(AppearanceControlsSpec& spec) noexcept;

/// Returns true iff `spec` satisfies active compile-time edition constraints.
[[nodiscard]] bool is_edition_compliant_appearance_controls(
    const AppearanceControlsSpec& spec) noexcept;

// ================================================================================================
// Enum Slug Converters, Hex Mask Codec & Zero-Dependency JSON / CLI Serialization
// ================================================================================================

[[nodiscard]] std::string_view pubic_hair_preset_name(PubicHairShapePreset preset) noexcept;
[[nodiscard]] bool parse_pubic_hair_preset(std::string_view slug, PubicHairShapePreset& out) noexcept;

[[nodiscard]] std::string_view hairline_shape_name(HairlineShape shape) noexcept;
[[nodiscard]] bool parse_hairline_shape(std::string_view slug, HairlineShape& out) noexcept;

[[nodiscard]] std::string_view nail_shape_name(NailShape shape) noexcept;
[[nodiscard]] bool parse_nail_shape(std::string_view slug, NailShape& out) noexcept;

[[nodiscard]] std::string_view hair_curl_class_name(HairCurlClass curl) noexcept;
[[nodiscard]] bool parse_hair_curl_class(std::string_view slug, HairCurlClass& out) noexcept;

/// Encodes the 256-byte `custom_mask` into a compact 512-char lowercase hex string.
[[nodiscard]] std::string encode_pubic_mask_hex(
    const std::array<uint8_t, PubicHairSpec::kPubicMaskCellCount>& mask);

/// Decodes a 512-char hex string into `out_mask` (returns false on invalid length or non-hex chars).
[[nodiscard]] bool decode_pubic_mask_hex(
    std::string_view hex,
    std::array<uint8_t, PubicHairSpec::kPubicMaskCellCount>& out_mask) noexcept;

/// Serializes all sliders, enums, and hex-encoded 256-byte `custom_mask` to clean JSON.
[[nodiscard]] std::string serialize_appearance_controls_json(const AppearanceControlsSpec& spec);

/// Parses JSON produced by `serialize_appearance_controls_json` (or partial override objects)
/// into `out`. Returns false without modifying `out` on syntax, type, enum, or hex errors.
[[nodiscard]] bool parse_appearance_controls_json(
    std::string_view json,
    AppearanceControlsSpec& out);

/// Applies one CLI key-value override (e.g. `key="pubic.length_mm"`, `value="12.0"` or
/// `key="scalp.hairline_shape"`, `value="receded_m"`). Returns false if unknown or invalid.
[[nodiscard]] bool apply_appearance_cli_kv(
    AppearanceControlsSpec& spec,
    std::string_view key,
    std::string_view value) noexcept;

/// Convenience wrapper splitting `"key=value"` (strips optional leading `"--appearance-"`).
[[nodiscard]] bool apply_appearance_cli_arg(
    AppearanceControlsSpec& spec,
    std::string_view arg) noexcept;

}  // namespace bs
