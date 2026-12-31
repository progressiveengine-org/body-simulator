// SPDX-License-Identifier: AGPL-3.0-only
#include "core/appearance_controls.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

#define BS_REQUIRE(cond)                                                            \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "FAIL (" << __FILE__ << ":" << __LINE__ << "): " #cond << "\n"; \
      return 1;                                                                     \
    }                                                                               \
  } while (false)

namespace {

bool near_f(float a, float b, float eps = 1e-3f) noexcept {
  return std::fabs(a - b) <= eps;
}

}  // namespace

int main() {
  // 1. Default-constructed AppearanceControlsSpec validates cleanly with documented defaults.
  {
    bs::AppearanceControlsSpec base{};
    BS_REQUIRE(bs::validate_appearance_controls(base).empty());
    BS_REQUIRE(base.pubic_hair.shape_preset == bs::PubicHairShapePreset::NaturalTriangle);
    BS_REQUIRE(near_f(base.pubic_hair.coarseness_um, 92.0f));
    BS_REQUIRE(near_f(base.pubic_hair.curl_tightness_01, 0.68f));
    BS_REQUIRE(near_f(base.pubic_hair.length_mm, 34.0f));
    BS_REQUIRE(near_f(base.pubic_hair.graying_01, -1.0f));
    BS_REQUIRE(!base.pubic_hair.custom_mask_active);
    BS_REQUIRE(bs::PubicHairSpec::kPubicMaskDim == 16u);
    BS_REQUIRE(base.pubic_hair.custom_mask.size() == 256u);
  }

  // 2. Physiological defaults across ages 22y vs 90y and Female (Hannah) vs Male (Lukas).
  {
    bs::HumanGenotype gt_h22 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    bs::BodyGenome g_h22{};
    bs::apply_genotype_to_body_genome(g_h22, gt_h22);

    bs::HumanGenotype gt_h90 = gt_h22;
    gt_h90.age_years = 90.0;
    bs::BodyGenome g_h90 = g_h22;
    g_h90.age_years = 90.0;

    bs::HumanGenotype gt_l22 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::LukasWeber);
    bs::BodyGenome g_l22{};
    bs::apply_genotype_to_body_genome(g_l22, gt_l22);

    bs::HumanGenotype gt_l75 = gt_l22;
    gt_l75.age_years = 75.0;
    bs::BodyGenome g_l75 = g_l22;
    g_l75.age_years = 75.0;

    const auto a_h22 = bs::make_default_appearance_controls(g_h22, gt_h22);
    const auto a_h90 = bs::make_default_appearance_controls(g_h90, gt_h90);
    const auto a_l22 = bs::make_default_appearance_controls(g_l22, gt_l22);
    const auto a_l75 = bs::make_default_appearance_controls(g_l75, gt_l75);

    BS_REQUIRE(bs::validate_appearance_controls(a_h22).empty());
    BS_REQUIRE(bs::validate_appearance_controls(a_h90).empty());
    BS_REQUIRE(bs::validate_appearance_controls(a_l22).empty());
    BS_REQUIRE(bs::validate_appearance_controls(a_l75).empty());
    BS_REQUIRE(bs::is_edition_compliant_appearance_controls(a_h22));
    BS_REQUIRE(bs::is_edition_compliant_appearance_controls(a_h90));
    BS_REQUIRE(bs::is_edition_compliant_appearance_controls(a_l22));

    // Age 22 vs 90 involution (edition-independent systems)
    BS_REQUIRE(a_h90.body_hair.axillary.density_01 < a_h22.body_hair.axillary.density_01 * 0.35f);
    BS_REQUIRE(a_h90.body_hair.axillary.length_mm < a_h22.body_hair.axillary.length_mm);
    BS_REQUIRE(a_h90.body_hair.eyebrows.tail_length_01 < a_h22.body_hair.eyebrows.tail_length_01);
    BS_REQUIRE(a_h90.body_hair.eyelashes.upper_length_mm < a_h22.body_hair.eyelashes.upper_length_mm);
    BS_REQUIRE(a_h90.scalp_hair.density_01 < a_h22.scalp_hair.density_01);
    BS_REQUIRE(a_h90.skin_micro.wrinkle_depth_scale > a_h22.skin_micro.wrinkle_depth_scale + 0.8f);
    BS_REQUIRE(a_h90.skin_micro.vein_visibility_01 > a_h22.skin_micro.vein_visibility_01);
    BS_REQUIRE(a_h90.skin_micro.skin_oiliness_sheen_01 < a_h22.skin_micro.skin_oiliness_sheen_01);
    BS_REQUIRE(a_h90.face_micro.ear_size_scale > a_h22.face_micro.ear_size_scale);

    // Male (Lukas) vs Female (Hannah) terminal distribution & craniofacial dimorphism
    BS_REQUIRE(a_l22.body_hair.axillary.density_01 > a_h22.body_hair.axillary.density_01);
    BS_REQUIRE(a_l22.body_hair.chest_abdomen.density_01 > a_h22.body_hair.chest_abdomen.density_01 * 5.0f);
    BS_REQUIRE(a_l22.body_hair.forearms_hands.density_01 > a_h22.body_hair.forearms_hands.density_01 * 2.0f);
    BS_REQUIRE(a_l22.body_hair.lower_legs_thighs.density_01 > a_h22.body_hair.lower_legs_thighs.density_01 * 2.0f);
    BS_REQUIRE(a_l22.body_hair.eyebrows.thickness_01 > a_h22.body_hair.eyebrows.thickness_01);
    BS_REQUIRE(a_l22.body_hair.eyebrows.arch_height_01 < a_h22.body_hair.eyebrows.arch_height_01);
    BS_REQUIRE(a_l22.scalp_hair.length_cm < a_h22.scalp_hair.length_cm);
    BS_REQUIRE(a_l22.face_micro.jaw_width_scale > a_h22.face_micro.jaw_width_scale);
    BS_REQUIRE(a_l75.scalp_hair.hairline_shape == bs::HairlineShape::RecededM);
    BS_REQUIRE(a_l75.scalp_hair.hairline_height_mm > a_l22.scalp_hair.hairline_height_mm + 4.0f);

    // Auto-follow pubic graying resolver works cleanly for any age
    bs::PubicHairSpec auto_gray{};
    auto_gray.graying_01 = -1.0f;
    BS_REQUIRE(bs::resolve_pubic_hair_graying_01(auto_gray, gt_h22) < 0.05f);
    BS_REQUIRE(bs::resolve_pubic_hair_graying_01(auto_gray, gt_h90) > 0.90f);
    auto_gray.graying_01 = 0.37f;
    BS_REQUIRE(near_f(bs::resolve_pubic_hair_graying_01(auto_gray, gt_h90), 0.37f));

    // Axillary trim & shave length resolution
    bs::AxillaryHairSpec ax{};
    ax.length_mm = 30.0f;
    ax.trim_length_mm = -1.0f;
    ax.shaved_01 = 0.0f;
    BS_REQUIRE(near_f(bs::resolve_effective_axillary_length_mm(ax), 30.0f));
    ax.trim_length_mm = 8.0f;
    BS_REQUIRE(near_f(bs::resolve_effective_axillary_length_mm(ax), 8.0f));
    ax.shaved_01 = 0.75f;
    BS_REQUIRE(near_f(bs::resolve_effective_axillary_length_mm(ax), 2.0f));

    if (bs::is_full_edition()) {
      // FULL edition: active realistic pubic hair aging (22y vs 90y) & sex dimorphism (M vs F)
      BS_REQUIRE(a_h22.pubic_hair.shape_preset == bs::PubicHairShapePreset::NaturalTriangle);
      BS_REQUIRE(a_h90.pubic_hair.shape_preset == bs::PubicHairShapePreset::SparseSenescent);
      BS_REQUIRE(a_l22.pubic_hair.shape_preset == bs::PubicHairShapePreset::FullNaturalExtended);
      BS_REQUIRE(a_h90.pubic_hair.density_01 < a_h22.pubic_hair.density_01 * 0.35f);
      BS_REQUIRE(a_h90.pubic_hair.abundance_01 < a_h22.pubic_hair.abundance_01 * 0.35f);
      BS_REQUIRE(a_h90.pubic_hair.coarseness_um < a_h22.pubic_hair.coarseness_um);
      BS_REQUIRE(a_h90.pubic_hair.length_mm < a_h22.pubic_hair.length_mm);
      BS_REQUIRE(a_h90.pubic_hair.graying_01 > 0.85f);
      BS_REQUIRE(a_h22.pubic_hair.graying_01 < 0.05f);
      BS_REQUIRE(a_l22.pubic_hair.superior_extent_01 > a_h22.pubic_hair.superior_extent_01);
      BS_REQUIRE(a_l22.pubic_hair.density_01 > a_h22.pubic_hair.density_01);
      BS_REQUIRE(a_h22.mammary_detail.areola_diameter_mm > a_l22.mammary_detail.areola_diameter_mm + 8.0f);
    } else {
      // CENSORED edition: defaults are strictly neutralized
      BS_REQUIRE(a_h22.pubic_hair.shape_preset == bs::PubicHairShapePreset::BareShaved);
      BS_REQUIRE(a_h22.pubic_hair.density_01 == 0.0f);
      BS_REQUIRE(a_h22.pubic_hair.length_mm == 0.0f);
      BS_REQUIRE(a_l22.pubic_hair.density_01 == 0.0f);
      BS_REQUIRE(a_h22.mammary_detail.areola_pigment_01 == 0.0f);
      BS_REQUIRE(a_h22.mammary_detail.montgomery_tubercles_01 == 0.0f);
    }
  }

  // 3. Analytical preset SDF silhouettes & anatomical placement offsets.
  {
    bs::PubicHairSpec nat{};
    nat.shape_preset = bs::PubicHairShapePreset::NaturalTriangle;
    BS_REQUIRE(bs::sample_pubic_hair_mask(nat, 0.0f, 0.48f) > 0.90f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(nat, 0.0f, 0.86f) < 0.05f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(nat, 0.85f, 0.50f) < 0.05f);

    bs::PubicHairSpec ext = nat;
    ext.shape_preset = bs::PubicHairShapePreset::FullNaturalExtended;
    ext.superior_extent_01 = 0.78f;
    ext.lateral_width_01 = 0.72f;
    BS_REQUIRE(bs::sample_pubic_hair_mask(ext, 0.0f, 0.84f) > 0.70f);

    bs::PubicHairSpec strip = nat;
    strip.shape_preset = bs::PubicHairShapePreset::LandingStrip;
    BS_REQUIRE(bs::sample_pubic_hair_mask(strip, 0.0f, 0.48f) > 0.90f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(strip, 0.35f, 0.48f) < 0.02f);

    // Lateral placement shift moves the LandingStrip peak cleanly in +u_norm
    strip.center_offset_x_mm = 15.0f;  // +15/80 = +0.1875 u_norm
    BS_REQUIRE(bs::sample_pubic_hair_mask(strip, 0.1875f, 0.48f) > 0.90f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(strip, -0.1875f, 0.48f) < 0.05f);

    // Vertical placement shift lifts upper boundary superiorly
    bs::PubicHairSpec vshift = nat;
    const float base_top = bs::sample_pubic_hair_mask(vshift, 0.0f, 0.78f);
    vshift.vertical_offset_mm = 20.0f;
    const float lifted_top = bs::sample_pubic_hair_mask(vshift, 0.0f, 0.78f);
    BS_REQUIRE(lifted_top > base_top + 0.5f);

    bs::PubicHairSpec braz = nat;
    braz.shape_preset = bs::PubicHairShapePreset::BrazilianMinimal;
    BS_REQUIRE(bs::sample_pubic_hair_mask(braz, 0.0f, 0.44f) > 0.80f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(braz, 0.0f, 0.70f) < 0.05f);

    bs::PubicHairSpec sen = nat;
    sen.shape_preset = bs::PubicHairShapePreset::SparseSenescent;
    const float sen_center = bs::sample_pubic_hair_mask(sen, 0.0f, 0.45f);
    BS_REQUIRE(sen_center > 0.15f && sen_center < 0.55f);

    bs::PubicHairSpec bare = nat;
    bare.shape_preset = bs::PubicHairShapePreset::BareShaved;
    BS_REQUIRE(bs::sample_pubic_hair_mask(bare, 0.0f, 0.48f) == 0.0f);
  }

  // 4. Preset mask stamping & interactive Gaussian brush painting/erasing.
  {
    bs::PubicHairSpec spec{};
    bs::stamp_pubic_hair_preset_mask(spec, bs::PubicHairShapePreset::BareShaved);
    BS_REQUIRE(spec.custom_mask_active);
    BS_REQUIRE(bs::sample_pubic_hair_mask(spec, 0.0f, 0.50f) == 0.0f);

    // Paint a smooth Gaussian patch at center (u_01=0.5 -> u_norm=0.0, v_01=0.5 -> v_norm=0.5)
    bs::apply_pubic_mask_brush_stroke(spec, 0.5f, 0.5f, 0.22f, 1.0f, false);
    BS_REQUIRE(spec.shape_preset == bs::PubicHairShapePreset::CustomPaintedMask);
    BS_REQUIRE(spec.custom_mask_active);
    const float painted_center = bs::sample_pubic_hair_mask(spec, 0.0f, 0.50f);
    const float painted_far = bs::sample_pubic_hair_mask(spec, 0.92f, 0.92f);
    BS_REQUIRE(painted_center > 0.85f);
    BS_REQUIRE(painted_far < 0.01f);

    // Erase the painted center smoothly
    bs::apply_pubic_mask_brush_stroke(spec, 0.5f, 0.5f, 0.22f, 1.0f, true);
    bs::apply_pubic_mask_brush_stroke(spec, 0.5f, 0.5f, 0.22f, 1.0f, true);
    BS_REQUIRE(bs::sample_pubic_hair_mask(spec, 0.0f, 0.50f) < 0.05f);

    // Auto-stamp behavior: erasing directly on an unbaked NaturalTriangle preserves surrounding silhouette
    bs::PubicHairSpec carve{};
    carve.shape_preset = bs::PubicHairShapePreset::NaturalTriangle;
    BS_REQUIRE(!carve.custom_mask_active);
    bs::apply_pubic_mask_brush_stroke(carve, 0.5f, 0.45f, 0.14f, 1.0f, true);
    bs::apply_pubic_mask_brush_stroke(carve, 0.5f, 0.45f, 0.14f, 1.0f, true);
    BS_REQUIRE(carve.custom_mask_active);
    BS_REQUIRE(carve.shape_preset == bs::PubicHairShapePreset::CustomPaintedMask);
    BS_REQUIRE(bs::sample_pubic_hair_mask(carve, 0.0f, 0.45f) < 0.15f);
    BS_REQUIRE(bs::sample_pubic_hair_mask(carve, 0.22f, 0.62f) > 0.50f);

    // NaN / zero-radius strokes must be safe no-ops
    const auto snapshot = carve.custom_mask;
    bs::apply_pubic_mask_brush_stroke(carve, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.2f, 1.0f, false);
    bs::apply_pubic_mask_brush_stroke(carve, 0.5f, 0.5f, 0.0f, 1.0f, false);
    BS_REQUIRE(carve.custom_mask == snapshot);

    bs::clear_pubic_custom_mask(carve);
    BS_REQUIRE(!carve.custom_mask_active);
    BS_REQUIRE(carve.custom_mask[120u] == 0u);
  }

  // 5. JSON serialization & deserialization lossless round-trip + error safety.
  {
    bs::AppearanceControlsSpec src{};
    src.pubic_hair.shape_preset = bs::PubicHairShapePreset::InvertedTriangle;
    src.pubic_hair.density_01 = 0.61f;
    src.pubic_hair.abundance_01 = 0.54f;
    src.pubic_hair.coarseness_um = 104.5f;
    src.pubic_hair.curl_tightness_01 = 0.81f;
    src.pubic_hair.length_mm = 19.25f;
    src.pubic_hair.superior_extent_01 = 0.42f;
    src.pubic_hair.lateral_width_01 = 0.63f;
    src.pubic_hair.labial_inferior_extent_01 = 0.35f;
    src.pubic_hair.center_offset_x_mm = -4.5f;
    src.pubic_hair.vertical_offset_mm = 6.25f;
    src.pubic_hair.graying_01 = 0.22f;
    src.pubic_hair.melanin_shift = 0.18f;
    bs::stamp_pubic_hair_preset_mask(src.pubic_hair, bs::PubicHairShapePreset::InvertedTriangle);
    bs::apply_pubic_mask_brush_stroke(src.pubic_hair, 0.42f, 0.58f, 0.18f, 0.75f, false);

    src.body_hair.axillary = {0.44f, 14.5f, 78.0f, 0.51f, 0.25f, 6.0f};
    src.body_hair.forearms_hands = {0.33f, 12.0f, 61.5f, 0.64f};
    src.body_hair.lower_legs_thighs = {0.48f, 15.5f, 70.0f, 0.72f};
    src.body_hair.chest_abdomen = {0.29f, 18.0f, 84.0f, 0.41f};
    src.body_hair.back_lumbar = {0.11f, 9.5f, 55.0f, 0.22f};
    src.body_hair.eyebrows = {0.62f, 0.41f, 0.83f, 0.19f, 0.77f};
    src.body_hair.eyelashes = {11.5f, 6.1f, 0.74f, 0.85f};
    src.body_hair.facial_vellus_01 = 0.46f;

    src.scalp_hair.length_cm = 48.5f;
    src.scalp_hair.density_01 = 0.88f;
    src.scalp_hair.coarseness_um = 83.0f;
    src.scalp_hair.curl_class = bs::HairCurlClass::Type3B;
    src.scalp_hair.wave_amplitude_01 = 0.71f;
    src.scalp_hair.volume_loft_01 = 0.69f;
    src.scalp_hair.part_position = -0.35f;
    src.scalp_hair.hairline_height_mm = 4.5f;
    src.scalp_hair.hairline_shape = bs::HairlineShape::WidowsPeak;
    src.scalp_hair.frizz_flyaways_01 = 0.31f;
    src.scalp_hair.tip_sun_bleach_01 = 0.27f;
    src.scalp_hair.dye_blend_01 = 0.65f;
    src.scalp_hair.dye_rgb = {0.62f, 0.18f, 0.12f};

    src.skin_micro = {0.41f, 0.33f, 0.24f, 0.37f, 0.29f, 0.14f, 0.21f, 0.36f, 1.28f, 1.12f, 0.19f};
    src.nails = {8.5f, 2.5f, bs::NailShape::Almond, 0.82f, {0.55f, 0.08f, 0.14f}};
    src.mammary_detail = {44.0f, 0.48f, 12.5f, 8.25f, 0.42f};
    src.face_micro = {3.5f, 0.68f, 0.61f, 0.67f, 1.08f, 4.5f, 0.45f, 0.66f, 0.94f, -2.5f, 0.35f, 0.72f, 0.61f};

    BS_REQUIRE(bs::validate_appearance_controls(src).empty());

    const std::string json = bs::serialize_appearance_controls_json(src);
    BS_REQUIRE(!json.empty());

    bs::AppearanceControlsSpec dst{};
    BS_REQUIRE(bs::parse_appearance_controls_json(json, dst));
    BS_REQUIRE(bs::validate_appearance_controls(dst).empty());

    // Verify exact round-trip across every section & all 256 mask cells
    BS_REQUIRE(dst.pubic_hair.shape_preset == src.pubic_hair.shape_preset);
    BS_REQUIRE(near_f(dst.pubic_hair.density_01, src.pubic_hair.density_01));
    BS_REQUIRE(near_f(dst.pubic_hair.abundance_01, src.pubic_hair.abundance_01));
    BS_REQUIRE(near_f(dst.pubic_hair.coarseness_um, src.pubic_hair.coarseness_um));
    BS_REQUIRE(near_f(dst.pubic_hair.curl_tightness_01, src.pubic_hair.curl_tightness_01));
    BS_REQUIRE(near_f(dst.pubic_hair.length_mm, src.pubic_hair.length_mm));
    BS_REQUIRE(near_f(dst.pubic_hair.center_offset_x_mm, src.pubic_hair.center_offset_x_mm));
    BS_REQUIRE(near_f(dst.pubic_hair.vertical_offset_mm, src.pubic_hair.vertical_offset_mm));
    BS_REQUIRE(near_f(dst.pubic_hair.graying_01, src.pubic_hair.graying_01));
    BS_REQUIRE(near_f(dst.pubic_hair.melanin_shift, src.pubic_hair.melanin_shift));
    BS_REQUIRE(dst.pubic_hair.custom_mask_active == src.pubic_hair.custom_mask_active);
    BS_REQUIRE(dst.pubic_hair.custom_mask == src.pubic_hair.custom_mask);

    BS_REQUIRE(near_f(dst.body_hair.axillary.trim_length_mm, 6.0f));
    BS_REQUIRE(near_f(dst.body_hair.chest_abdomen.coarseness_um, 84.0f));
    BS_REQUIRE(near_f(dst.body_hair.eyebrows.tail_length_01, 0.77f));
    BS_REQUIRE(near_f(dst.body_hair.eyelashes.upper_length_mm, 11.5f));
    BS_REQUIRE(near_f(dst.body_hair.facial_vellus_01, 0.46f));

    BS_REQUIRE(dst.scalp_hair.curl_class == bs::HairCurlClass::Type3B);
    BS_REQUIRE(dst.scalp_hair.hairline_shape == bs::HairlineShape::WidowsPeak);
    BS_REQUIRE(near_f(dst.scalp_hair.dye_rgb[0], 0.62f));
    BS_REQUIRE(near_f(dst.skin_micro.wrinkle_depth_scale, 1.28f));
    BS_REQUIRE(dst.nails.nail_shape == bs::NailShape::Almond);
    BS_REQUIRE(near_f(dst.nails.polish_rgb[2], 0.14f));
    BS_REQUIRE(near_f(dst.mammary_detail.areola_diameter_mm, 44.0f));
    BS_REQUIRE(near_f(dst.face_micro.chin_projection_mm, -2.5f));
    BS_REQUIRE(near_f(dst.face_micro.clavicle_definition_01, 0.72f));

    // Partial JSON override updates only specified keys and ignores unknown future keys
    BS_REQUIRE(bs::parse_appearance_controls_json(
        R"({"nails": {"nail_shape": "square", "fingernail_length_mm": 5.0}, "future_block": [1, 2, true]})",
        dst));
    BS_REQUIRE(dst.nails.nail_shape == bs::NailShape::Square);
    BS_REQUIRE(near_f(dst.nails.fingernail_length_mm, 5.0f));
    BS_REQUIRE(near_f(dst.scalp_hair.length_cm, 48.5f));

    // Malformed JSON, unknown enum, and truncated hex must fail without mutating dst
    const auto saved_len = dst.nails.fingernail_length_mm;
    BS_REQUIRE(!bs::parse_appearance_controls_json("{bad json", dst));
    BS_REQUIRE(!bs::parse_appearance_controls_json(R"({"pubic_hair": {"shape_preset": "invalid_style"}})", dst));
    BS_REQUIRE(!bs::parse_appearance_controls_json(R"({"pubic_hair": {"custom_mask_hex": "deadbeef"}})", dst));
    BS_REQUIRE(!bs::parse_appearance_controls_json(R"({"nails": {"fingernail_length_mm": 12.0}} trailing)", dst));
    BS_REQUIRE(near_f(dst.nails.fingernail_length_mm, saved_len));
  }

  // 6. CLI key-value override support.
  {
    bs::AppearanceControlsSpec cli{};
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "--appearance-pubic.preset=landing_strip"));
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "--appearance-pubic.length_mm=14.5"));
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "body.axillary.shaved=0.8"));
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "scalp.curl_class=2c"));
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "nails.polish_rgb=0.8,0.1,0.2"));
    BS_REQUIRE(bs::apply_appearance_cli_arg(cli, "face.canthal_tilt_deg=+4.5"));
    BS_REQUIRE(cli.pubic_hair.shape_preset == bs::PubicHairShapePreset::LandingStrip);
    BS_REQUIRE(near_f(cli.pubic_hair.length_mm, 14.5f));
    BS_REQUIRE(near_f(cli.body_hair.axillary.shaved_01, 0.8f));
    BS_REQUIRE(cli.scalp_hair.curl_class == bs::HairCurlClass::Type2C);
    BS_REQUIRE(near_f(cli.nails.polish_rgb[0], 0.8f) && near_f(cli.nails.polish_rgb[2], 0.2f));
    BS_REQUIRE(near_f(cli.face_micro.canthal_tilt_deg, 4.5f));
    BS_REQUIRE(!bs::apply_appearance_cli_arg(cli, "unknown.key=1.0"));
    BS_REQUIRE(!bs::apply_appearance_cli_arg(cli, "pubic.length_mm=not_a_number"));
  }

  // 7. Validation rejection of out-of-range, invalid sentinel, invalid enum, and NaN/Inf values.
  {
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    auto check_rejected = [](auto mutate) -> bool {
      bs::AppearanceControlsSpec s{};
      mutate(s);
      return !bs::validate_appearance_controls(s).empty();
    };

    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.density_01 = 1.05f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.density_01 = kNaN; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.coarseness_um = 40.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.length_mm = 80.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.center_offset_x_mm = -16.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.vertical_offset_mm = 25.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.graying_01 = -0.5f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.melanin_shift = 0.75f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.pubic_hair.shape_preset = static_cast<bs::PubicHairShapePreset>(99u); }));

    BS_REQUIRE(check_rejected([&](auto& s) { s.body_hair.axillary.trim_length_mm = -0.25f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.body_hair.forearms_hands.coarseness_um = 150.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.body_hair.eyelashes.upper_length_mm = 25.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.body_hair.facial_vellus_01 = kInf; }));

    BS_REQUIRE(check_rejected([&](auto& s) { s.scalp_hair.length_cm = 0.1f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.scalp_hair.dye_rgb[1] = 1.2f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.scalp_hair.hairline_shape = static_cast<bs::HairlineShape>(12u); }));

    BS_REQUIRE(check_rejected([&](auto& s) { s.skin_micro.wrinkle_depth_scale = 2.5f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.skin_micro.pore_size_scale = 0.2f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.nails.fingernail_length_mm = 22.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.nails.toenail_length_mm = -1.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.mammary_detail.areola_diameter_mm = 10.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.mammary_detail.nipple_projection_mm = kNaN; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.face_micro.canthal_tilt_deg = 15.0f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.face_micro.ear_size_scale = 0.5f; }));
    BS_REQUIRE(check_rejected([&](auto& s) { s.face_micro.chin_projection_mm = -20.0f; }));
  }

  // 8. Edition enforcement guard verification (BS_EDITION_CENSORED vs BS_EDITION_FULL).
  {
    bs::AppearanceControlsSpec ed{};
    ed.pubic_hair.shape_preset = bs::PubicHairShapePreset::FullNaturalExtended;
    ed.pubic_hair.density_01 = 0.85f;
    ed.pubic_hair.abundance_01 = 0.80f;
    ed.pubic_hair.length_mm = 40.0f;
    bs::stamp_pubic_hair_preset_mask(ed.pubic_hair, bs::PubicHairShapePreset::FullNaturalExtended);
    ed.mammary_detail.areola_pigment_01 = 0.55f;
    ed.mammary_detail.nipple_projection_mm = 9.0f;
    ed.mammary_detail.montgomery_tubercles_01 = 0.45f;

    if (bs::is_censored_edition()) {
      BS_REQUIRE(!bs::is_edition_compliant_appearance_controls(ed));
      BS_REQUIRE(bs::sample_pubic_hair_effective_density(ed.pubic_hair, 0.0f, 0.50f) == 0.0f);

      bs::enforce_edition_appearance_controls(ed);
      BS_REQUIRE(bs::validate_appearance_controls(ed).empty());
      BS_REQUIRE(bs::is_edition_compliant_appearance_controls(ed));
      BS_REQUIRE(ed.pubic_hair.shape_preset == bs::PubicHairShapePreset::BareShaved);
      BS_REQUIRE(ed.pubic_hair.density_01 == 0.0f);
      BS_REQUIRE(ed.pubic_hair.abundance_01 == 0.0f);
      BS_REQUIRE(ed.pubic_hair.length_mm == 0.0f);
      BS_REQUIRE(!ed.pubic_hair.custom_mask_active);
      BS_REQUIRE(bs::sample_pubic_hair_mask(ed.pubic_hair, 0.0f, 0.50f) == 0.0f);
      BS_REQUIRE(ed.mammary_detail.areola_pigment_01 == 0.0f);
      BS_REQUIRE(ed.mammary_detail.montgomery_tubercles_01 == 0.0f);
      BS_REQUIRE(near_f(ed.mammary_detail.nipple_projection_mm, 2.0f));
    } else {
      BS_REQUIRE(bs::is_edition_compliant_appearance_controls(ed));
      BS_REQUIRE(bs::sample_pubic_hair_effective_density(ed.pubic_hair, 0.0f, 0.50f) > 0.50f);

      bs::enforce_edition_appearance_controls(ed);
      BS_REQUIRE(bs::validate_appearance_controls(ed).empty());
      BS_REQUIRE(ed.pubic_hair.density_01 == 0.85f);
      BS_REQUIRE(ed.pubic_hair.length_mm == 40.0f);
      BS_REQUIRE(ed.pubic_hair.custom_mask_active);
      BS_REQUIRE(near_f(ed.mammary_detail.nipple_projection_mm, 9.0f));
    }
  }

  std::cout << "Parametric pubic/body hair & granular appearance controls tests PASSED.\n";
  return 0;
}
