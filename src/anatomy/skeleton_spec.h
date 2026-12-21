// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>

#include "core/body_params.h"

namespace bs::anatomy {

/// Canonical count of standard adult human bones (excluding optional sesamoid/sutural variants).
constexpr uint32_t kCanonicalAdultBoneCount = 206;
constexpr uint32_t kCanonicalAdultPermanentTeeth = 32;

/// Parametric pelvic aperture & foramen specification (Phase 2 topologically exact pelvis).
struct PelvicApertureSpec {
  double obstetric_conjugate_mm = 115.0;     // Anteroposterior pelvic inlet diameter
  double transverse_inlet_mm = 132.0;        // Maximum mediolateral pelvic inlet width
  double bispinous_midpelvis_mm = 105.0;     // Interspinous diameter
  double outlet_transverse_mm = 110.0;       // Bi-ischial tuberosity diameter
  double subpubic_angle_deg = 85.0;          // Dimorphic: ~65-75 deg male, ~85-100 deg female
  double obturator_foramen_height_mm = 50.0; // Strictly positive topological aperture
  double obturator_foramen_width_mm = 34.0;
};

/// Parametric cranial foramen & vertebral canal invariants.
struct AxialForamenSpec {
  double foramen_magnum_ap_mm = 34.5;
  double foramen_magnum_transverse_mm = 29.5;
  double lumbar_canal_ap_mm = 16.5;
  double lumbar_pedicle_width_l4_mm = 11.5;
  double vertebral_disc_height_factor = 1.0;  // Reduced by age/wear; expanded slightly in 0-G
};

/// Adult foot ray & arch metrics calibrated from verified Wave 2 literature (PMC12879524).
struct PedalRaySpec {
  double first_ray_angle_deg = 8.74;          // Verified: 8.64 M, 8.74 nulliparous F, 10.44 parous F
  double arch_height_drop_mm = 0.0;           // Up to ~10 mm (1 cm) talus drop during pregnancy
  double ligament_relaxin_multiplier = 1.0;   // Up to 10x surge during late pregnancy
};

/// Synthesized morphometric summary for the Phase 2 procedural adult skeleton generator.
struct SkeletonMorphometry {
  uint32_t bone_count = kCanonicalAdultBoneCount;
  double femur_length_mm = 450.0;
  double tibia_length_mm = 370.0;
  double humerus_length_mm = 320.0;
  double cortical_bone_thickness_factor = 1.0;  // Modulated by age (18-95) and ECM collagen I
  PelvicApertureSpec pelvis{};
  AxialForamenSpec axial{};
  PedalRaySpec foot{};
};

/// Synthesizes topologically valid adult skeletal morphometry from a validated BodyGenome.
[[nodiscard]] SkeletonMorphometry synthesize_skeleton_metrics(const BodyGenome& genome) noexcept;

/// Verifies strict positivity and non-collapse topological invariants across all apertures & bones.
[[nodiscard]] bool validate_skeleton_topology(const SkeletonMorphometry& skel) noexcept;

}  // namespace bs::anatomy
