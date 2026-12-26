// SPDX-License-Identifier: AGPL-3.0-only
#include "core/body_params.h"

#include <algorithm>
#include <cmath>

namespace bs {

ClothingPreset enforce_edition_clothing(ClothingPreset requested) noexcept {
  if (is_censored_edition() && requested == ClothingPreset::Unclothed) {
    return ClothingPreset::UnderwearOnly;
  }
  return requested;
}

double resolve_garment_layer_opacity(
    GarmentPresentationMode mode, double requested_opacity, bool is_base_underwear) noexcept {
  if (is_censored_edition() && is_base_underwear) {
    return 1.0;
  }
  if (mode == GarmentPresentationMode::Unclothed) {
    return 0.0;
  }
  if (mode == GarmentPresentationMode::ClothedPhysicsHidden) {
    return std::clamp(requested_opacity, 0.0, 0.35);
  }
  return std::clamp(requested_opacity, 0.0, 1.0);
}

GarmentStyleSpec make_footwear_style(FootwearPreset preset) noexcept {
  GarmentStyleSpec spec{};
  spec.footwear = preset;
  spec.footwear_left = preset;
  spec.footwear_right = preset;
  switch (preset) {
    case FootwearPreset::Barefoot:
      spec.sole_stack_height_mm = 0.0;
      spec.heel_to_toe_drop_mm = 0.0;
      spec.ankle_collar_height_mm = 0.0;
      break;
    case FootwearPreset::SocksOnly:
      spec.sole_stack_height_mm = 2.0;
      spec.heel_to_toe_drop_mm = 0.0;
      spec.ankle_collar_height_mm = 90.0;
      break;
    case FootwearPreset::EverydaySneakers:
      spec.sole_stack_height_mm = 24.0;
      spec.heel_to_toe_drop_mm = 8.0;
      spec.ankle_collar_height_mm = 45.0;
      break;
    case FootwearPreset::LaceUpBoots:
      spec.sole_stack_height_mm = 32.0;
      spec.heel_to_toe_drop_mm = 14.0;
      spec.ankle_collar_height_mm = 155.0;
      break;
    case FootwearPreset::ClinicalSlipOn:
      spec.sole_stack_height_mm = 22.0;
      spec.heel_to_toe_drop_mm = 6.0;
      spec.ankle_collar_height_mm = 30.0;
      break;
    case FootwearPreset::CustomFootwear:
      spec.sole_stack_height_mm = 20.0;
      spec.heel_to_toe_drop_mm = 6.0;
      spec.ankle_collar_height_mm = 50.0;
      break;
  }
  return spec;
}

FootwearPreset resolve_effective_footwear(const BodyGenome& genome, bool is_left_foot) noexcept {
  const bool has_outerwear =
      (genome.clothing != ClothingPreset::Unclothed && genome.clothing != ClothingPreset::UnderwearOnly);
  if (!has_outerwear && genome.garment_style.auto_remove_footwear_with_outerwear) {
    return FootwearPreset::Barefoot;
  }
  return is_left_foot ? genome.garment_style.footwear_left : genome.garment_style.footwear_right;
}

bool add_pathology_layer(BodyGenome& genome, const SkeletalPathologySpec& layer) noexcept {
  if (genome.pathology_layer_count >= static_cast<uint8_t>(kMaxPathologyLayers)) return false;
  genome.pathology_layers[genome.pathology_layer_count++] = layer;
  return true;
}

std::string_view validate_pathology_spec(const SkeletalPathologySpec& sp) noexcept {
  if (!std::isfinite(sp.severity_01) || sp.severity_01 < 0.0 || sp.severity_01 > 1.0) {
    return "Rejected: skeletal_pathology.severity_01 must lie within [0.0, 1.0].";
  }
  if (!std::isfinite(sp.cobb_angle_deg) || sp.cobb_angle_deg < 0.0 || sp.cobb_angle_deg > 65.0) {
    return "Rejected: skeletal_pathology.cobb_angle_deg must lie within [0.0, 65.0] deg.";
  }
  if (sp.caries_icdas_stage > 6u) {
    return "Rejected: skeletal_pathology.caries_icdas_stage must lie within [0, 6] (ICDAS II scale).";
  }
  if (sp.calculus_grade_0to3 > 3u) {
    return "Rejected: skeletal_pathology.calculus_grade_0to3 must lie within [0, 3] (Greene-Vermillion CI-S).";
  }
  if (!std::isfinite(sp.plaque_index_01) || sp.plaque_index_01 < 0.0 || sp.plaque_index_01 > 1.0) {
    return "Rejected: skeletal_pathology.plaque_index_01 must lie within [0.0, 1.0].";
  }
  if (!std::isfinite(sp.periodontal_bone_loss_01) ||
      sp.periodontal_bone_loss_01 < 0.0 || sp.periodontal_bone_loss_01 > 1.0) {
    return "Rejected: skeletal_pathology.periodontal_bone_loss_01 must lie within [0.0, 1.0].";
  }
  const uint8_t fdi = sp.caries_fdi_tooth;
  const uint8_t quad = static_cast<uint8_t>(fdi / 10u);
  const uint8_t pos = static_cast<uint8_t>(fdi % 10u);
  if (quad < 1u || quad > 4u || pos < 1u || pos > 8u) {
    return "Rejected: skeletal_pathology.caries_fdi_tooth must be a valid adult permanent FDI tooth (11-18, 21-28, 31-38, 41-48).";
  }
  return {};
}

std::string_view validate_body_genome(const BodyGenome& g) noexcept {
  const AdultBodyConstraints base{
      .age_years = g.age_years,
      .height_m = g.height_m,
      .sex = g.sex,
  };
  if (const auto err = validate_adult_constraints(base); !err.empty()) {
    return err;
  }
  if (!std::isfinite(g.skeletal_frame_scale) || g.skeletal_frame_scale < 0.75 || g.skeletal_frame_scale > 1.35) {
    return "Rejected: skeletal_frame_scale must be finite within [0.75, 1.35].";
  }
  if (!std::isfinite(g.skin_melanin_fraction) || g.skin_melanin_fraction < 0.005 || g.skin_melanin_fraction > 0.50) {
    return "Rejected: skin_melanin_fraction must lie within [0.005, 0.50].";
  }
  if (!std::isfinite(g.metabolic.body_fat_fraction) ||
      g.metabolic.body_fat_fraction < 0.02 || g.metabolic.body_fat_fraction > 0.70) {
    return "Rejected: body_fat_fraction must lie within [0.02, 0.70].";
  }
  if (!std::isfinite(g.metabolic.min_dermal_barrier_mm) || g.metabolic.min_dermal_barrier_mm < 0.5) {
    return "Rejected: min_dermal_barrier_mm must be >= 0.5 mm to guarantee non-collapse bone-SDF contact.";
  }
  if (!std::isfinite(g.ecm.collagen_I_factor) || g.ecm.collagen_I_factor <= 0.0 ||
      !std::isfinite(g.ecm.collagen_III_factor) || g.ecm.collagen_III_factor <= 0.0 ||
      !std::isfinite(g.ecm.fibrillin_1_factor) || g.ecm.fibrillin_1_factor <= 0.0 ||
      !std::isfinite(g.ecm.elastin_factor) || g.ecm.elastin_factor <= 0.0) {
    return "Rejected: ECM protein factors must be strictly positive finite numbers.";
  }
  if (g.sex == BiologicalSex::Male && g.physiology.pregnancy_weeks > 0.0) {
    return "Rejected: pregnancy_weeks must be 0.0 for BiologicalSex::Male.";
  }
  if (!std::isfinite(g.physiology.pregnancy_weeks) ||
      g.physiology.pregnancy_weeks < 0.0 || g.physiology.pregnancy_weeks > 42.0) {
    return "Rejected: pregnancy_weeks must lie within [0.0, 42.0].";
  }
  if (is_censored_edition() &&
      (g.clothing == ClothingPreset::Unclothed ||
       g.garment_presentation == GarmentPresentationMode::Unclothed)) {
    return "Rejected: Unclothed clothing/presentation mode is forbidden in BS_EDITION=CENSORED builds.";
  }
  if (g.clothing == ClothingPreset::Unclothed &&
      g.garment_presentation != GarmentPresentationMode::Unclothed) {
    return "Rejected: Clothed presentation mode requires a non-Unclothed ClothingPreset.";
  }
  if (!std::isfinite(g.garment_visual_opacity) ||
      g.garment_visual_opacity < 0.0 || g.garment_visual_opacity > 1.0) {
    return "Rejected: garment_visual_opacity must lie within [0.0, 1.0].";
  }
  if (is_censored_edition() && g.clothing == ClothingPreset::UnderwearOnly &&
      g.garment_presentation == GarmentPresentationMode::ClothedPhysicsHidden) {
    return "Rejected: Base underwear cannot be hidden in BS_EDITION=CENSORED builds.";
  }
  if (!std::isfinite(g.garment_style.sole_stack_height_mm) ||
      g.garment_style.sole_stack_height_mm < 0.0 || g.garment_style.sole_stack_height_mm > 150.0) {
    return "Rejected: sole_stack_height_mm must lie within [0.0, 150.0] mm.";
  }
  if (!std::isfinite(g.garment_style.toe_box_width_factor) ||
      g.garment_style.toe_box_width_factor < 0.6 || g.garment_style.toe_box_width_factor > 1.5) {
    return "Rejected: toe_box_width_factor must lie within [0.6, 1.5].";
  }
  if (const auto err = validate_pathology_spec(g.skeletal_pathology); !err.empty()) {
    return err;
  }
  if (g.pathology_layer_count > static_cast<uint8_t>(kMaxPathologyLayers)) {
    return "Rejected: pathology_layer_count exceeds kMaxPathologyLayers (8).";
  }
  for (uint8_t i = 0u; i < g.pathology_layer_count; ++i) {
    if (const auto err = validate_pathology_spec(g.pathology_layers[i]); !err.empty()) {
      return err;
    }
  }
  if (!std::isfinite(g.temporal_micro.mastoid_air_cell_volume_cm3) ||
      g.temporal_micro.mastoid_air_cell_volume_cm3 < 1.0 || g.temporal_micro.mastoid_air_cell_volume_cm3 > 22.0) {
    return "Rejected: temporal_micro.mastoid_air_cell_volume_cm3 must lie within [1.0, 22.0] cm^3.";
  }
  if (!std::isfinite(g.temporal_micro.sigmoid_sinus_depth_mm) ||
      g.temporal_micro.sigmoid_sinus_depth_mm < 4.5 || g.temporal_micro.sigmoid_sinus_depth_mm > 16.0) {
    return "Rejected: temporal_micro.sigmoid_sinus_depth_mm must lie within [4.5, 16.0] mm.";
  }
  if (!std::isfinite(g.temporal_micro.gruber_ligament_ossification_01) ||
      g.temporal_micro.gruber_ligament_ossification_01 < 0.0 || g.temporal_micro.gruber_ligament_ossification_01 > 1.0) {
    return "Rejected: temporal_micro.gruber_ligament_ossification_01 must lie within [0.0, 1.0].";
  }
  if (!std::isfinite(g.temporal_micro.tegmen_tympani_thickness_mm) ||
      g.temporal_micro.tegmen_tympani_thickness_mm < 0.15 || g.temporal_micro.tegmen_tympani_thickness_mm > 2.8) {
    return "Rejected: temporal_micro.tegmen_tympani_thickness_mm must lie within [0.15, 2.8] mm.";
  }
  const auto& ph = g.phenotype;
  if (!std::isfinite(ph.gynoid_android_bias) || ph.gynoid_android_bias < -1.0 || ph.gynoid_android_bias > 1.0 ||
      !std::isfinite(ph.waist_taper_bias) || ph.waist_taper_bias < -1.0 || ph.waist_taper_bias > 1.0 ||
      !std::isfinite(ph.gluteal_projection_scale) || ph.gluteal_projection_scale < 0.65 || ph.gluteal_projection_scale > 1.55 ||
      !std::isfinite(ph.thigh_fullness_scale) || ph.thigh_fullness_scale < 0.75 || ph.thigh_fullness_scale > 1.35 ||
      !std::isfinite(ph.breast_volume_scale) || ph.breast_volume_scale < 0.45 || ph.breast_volume_scale > 2.00 ||
      !std::isfinite(ph.breast_ptosis_bias) || ph.breast_ptosis_bias < -0.50 || ph.breast_ptosis_bias > 1.50 ||
      !std::isfinite(ph.breast_upper_pole_bias) || ph.breast_upper_pole_bias < -1.0 || ph.breast_upper_pole_bias > 1.0 ||
      !std::isfinite(ph.mons_pubis_fullness) || ph.mons_pubis_fullness < 0.45 || ph.mons_pubis_fullness > 1.85 ||
      !std::isfinite(ph.labia_majora_fullness) || ph.labia_majora_fullness < 0.45 || ph.labia_majora_fullness > 1.85 ||
      !std::isfinite(ph.labia_majora_length_mm) || ph.labia_majora_length_mm < 70.0 || ph.labia_majora_length_mm > 120.0 ||
      !std::isfinite(ph.pudendal_cleft_depth) || ph.pudendal_cleft_depth < 0.40 || ph.pudendal_cleft_depth > 1.85 ||
      !std::isfinite(ph.labia_minora_protrusion_mm) || ph.labia_minora_protrusion_mm < -4.0 || ph.labia_minora_protrusion_mm > 24.0 ||
      !std::isfinite(ph.labia_minora_asymmetry) || ph.labia_minora_asymmetry < -1.0 || ph.labia_minora_asymmetry > 1.0 ||
      !std::isfinite(ph.clitoral_hood_length_mm) || ph.clitoral_hood_length_mm < 6.0 || ph.clitoral_hood_length_mm > 32.0 ||
      !std::isfinite(ph.perineal_body_length_mm) || ph.perineal_body_length_mm < 15.0 || ph.perineal_body_length_mm > 50.0 ||
      !std::isfinite(ph.male_flaccid_length_scale) || ph.male_flaccid_length_scale < 0.65 || ph.male_flaccid_length_scale > 1.45 ||
      !std::isfinite(ph.male_flaccid_girth_scale) || ph.male_flaccid_girth_scale < 0.75 || ph.male_flaccid_girth_scale > 1.35 ||
      !std::isfinite(ph.scrotal_fullness_scale) || ph.scrotal_fullness_scale < 0.65 || ph.scrotal_fullness_scale > 1.45) {
    return "Rejected: phenotype biodiversity parameter out of clinical adult reference bounds.";
  }
  return {};
}

}  // namespace bs
