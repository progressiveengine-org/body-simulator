// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_spec.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy {

SkeletonMorphometry synthesize_skeleton_metrics(const BodyGenome& g) noexcept {
  SkeletonMorphometry s{};
  const double h_scale = std::clamp(g.height_m / 1.72, 0.70, 1.35);
  const double frame = std::clamp(g.skeletal_frame_scale, 0.75, 1.35);
  const double age = std::clamp(g.age_years, kMinAdultAgeYears, kMaxAdultAgeYears);

  // Segmental long-bone baseline scaling (calibrated against adult anthropometric ratios;
  // refined per ancestry & CT datasets in Phase 2).
  const double marfan_elongation = g.ecm.fibrillin_1_factor < 0.75 ? (1.0 + (0.75 - g.ecm.fibrillin_1_factor) * 0.14) : 1.0;
  s.femur_length_mm = 452.0 * h_scale * marfan_elongation;
  s.tibia_length_mm = 372.0 * h_scale * marfan_elongation;
  s.humerus_length_mm = 322.0 * h_scale * marfan_elongation;

  // Age-related cortical thinning (ages 18-95) coupled with Collagen I integrity.
  const double age_over_40 = std::max(0.0, age - 40.0);
  const double sex_loss_rate = (g.sex == BiologicalSex::Female) ? 0.0062 : 0.0042;
  const double age_cortical_factor = std::max(0.45, 1.0 - age_over_40 * sex_loss_rate);
  s.cortical_bone_thickness_factor = std::clamp(age_cortical_factor * std::sqrt(std::max(0.25, g.ecm.collagen_I_factor)), 0.30, 1.30);

  // Sexually dimorphic pelvic aperture & foramen synthesis.
  if (g.sex == BiologicalSex::Female) {
    s.pelvis.obstetric_conjugate_mm = 116.0 * h_scale * frame;
    s.pelvis.transverse_inlet_mm = 134.0 * h_scale * frame;
    s.pelvis.bispinous_midpelvis_mm = 106.0 * h_scale * frame;
    s.pelvis.outlet_transverse_mm = 112.0 * h_scale * frame;
    s.pelvis.subpubic_angle_deg = 90.0;
    s.pelvis.obturator_foramen_height_mm = 48.0 * h_scale;
    s.pelvis.obturator_foramen_width_mm = 35.0 * h_scale;
  } else {
    s.pelvis.obstetric_conjugate_mm = 104.0 * h_scale * frame;
    s.pelvis.transverse_inlet_mm = 122.0 * h_scale * frame;
    s.pelvis.bispinous_midpelvis_mm = 90.0 * h_scale * frame;
    s.pelvis.outlet_transverse_mm = 88.0 * h_scale * frame;
    s.pelvis.subpubic_angle_deg = 70.0;
    s.pelvis.obturator_foramen_height_mm = 53.0 * h_scale;
    s.pelvis.obturator_foramen_width_mm = 34.0 * h_scale;
  }

  // Cranial and vertebral foramina scaling + age-related disc narrowing.
  const double skull_scale = 0.92 + 0.08 * h_scale;
  s.axial.foramen_magnum_ap_mm = (g.sex == BiologicalSex::Male ? 35.4 : 33.6) * skull_scale;
  s.axial.foramen_magnum_transverse_mm = (g.sex == BiologicalSex::Male ? 30.2 : 28.8) * skull_scale;
  s.axial.lumbar_canal_ap_mm = 16.5 * skull_scale;
  s.axial.lumbar_pedicle_width_l4_mm = (g.sex == BiologicalSex::Male ? 12.2 : 10.9) * h_scale * frame;
  s.axial.vertebral_disc_height_factor = std::clamp(1.0 - std::max(0.0, age - 30.0) * 0.0038, 0.65, 1.12);

  // Verified Wave 2 pedal ray & pregnancy relaxin coupling (PMC12879524).
  if (g.sex == BiologicalSex::Male) {
    s.foot.first_ray_angle_deg = 8.64;
  } else {
    s.foot.first_ray_angle_deg = (g.physiology.parity_count >= 1.0) ? 10.44 : 8.74;
  }
  const double preg_frac = std::clamp(g.physiology.pregnancy_weeks / 40.0, 0.0, 1.0);
  s.foot.ligament_relaxin_multiplier = 1.0 + 9.0 * preg_frac;  // Up to 10-fold relaxin surge (PMC12879524)
  s.foot.arch_height_drop_mm = 10.0 * preg_frac;               // Up to 1 cm talus drop (PMC12879524)

  return s;
}

bool validate_skeleton_topology(const SkeletonMorphometry& s) noexcept {
  const auto pos = [](double v) { return std::isfinite(v) && v > 0.0; };
  return s.bone_count == kCanonicalAdultBoneCount &&
         pos(s.femur_length_mm) && pos(s.tibia_length_mm) && pos(s.humerus_length_mm) &&
         pos(s.cortical_bone_thickness_factor) &&
         pos(s.pelvis.obstetric_conjugate_mm) && pos(s.pelvis.transverse_inlet_mm) &&
         pos(s.pelvis.bispinous_midpelvis_mm) && pos(s.pelvis.outlet_transverse_mm) &&
         s.pelvis.subpubic_angle_deg >= 45.0 && s.pelvis.subpubic_angle_deg <= 130.0 &&
         pos(s.pelvis.obturator_foramen_height_mm) && pos(s.pelvis.obturator_foramen_width_mm) &&
         pos(s.axial.foramen_magnum_ap_mm) && pos(s.axial.foramen_magnum_transverse_mm) &&
         pos(s.axial.lumbar_canal_ap_mm) && pos(s.axial.lumbar_pedicle_width_l4_mm) &&
         pos(s.axial.vertebral_disc_height_factor) &&
         pos(s.foot.first_ray_angle_deg) && s.foot.ligament_relaxin_multiplier >= 1.0;
}

}  // namespace bs::anatomy
