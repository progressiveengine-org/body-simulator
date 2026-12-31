// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Full-Length Hair Strand Mechanics & Longitudinal Profile Engine (`bs_anatomy`, C++26, adults 18-95y).
 *
 * Unifies root -> mid-shaft -> distal-tip geometry and optical modulation across every scalp
 * hairstyle, length (0.02..0.85 m), curl taxonomy (HairCurlClass::Type1A..Type4C), and adult
 * aging stage (18..95y):
 *   - Multi-scale C-infinity wave & 3D helical coil synthesis with gravitational root-tension damping
 *   - Progressive clump -> sub-clump (s = 0.45..0.75) -> feathered wisp/flyaway (s = 0.75..1.0) breakup
 *   - Authentic crown-to-nape stepped layering & point-cut tip feathering (zero blunt sawtooth walls)
 *   - Biological root-to-tip shaft taper (1.0 -> 0.88..0.95 -> 0.16..0.32), distal cuticle porosity
 *     roughness rise, follicular root melanin depth, UV tip photo-oxidation & micro split-end forks
 *   - Adaptive centripetal Catmull-Rom polyline resampling + 0.000 mm head/neck/clavicle/shoulder clearance
 */
#pragma once

#include <cstdint>
#include <vector>

#include "anatomy/hair/hair_common.h"

namespace bs::anatomy::hair_detail {

/// Physically calibrated full-length strand mechanics & longitudinal optical specification.
struct FullLengthHairSpec {
  // Silhouette length, layering & distal tip finish
  float target_length_m = 0.24f;              // [0.02..0.85] m effective full strand arc length
  float layering_01 = 0.38f;                  // [0..1] stepped crown-to-nape length layering
  float tip_feathering_01 = 0.45f;            // [0..1] per-strand razor/point-cut distal length stagger
  float split_end_fraction_01 = 0.06f;        // [0..1] fraction of weathered strands with distal micro-split fork

  // Biological curl taxonomy & multi-scale wave/coil kinematics
  HairCurlClass curl_class = HairCurlClass::Type1B;
  float wave_amplitude_scale = 1.0f;          // [0..2.5] wave/coil lateral radius multiplier
  float wave_frequency_scale = 1.0f;          // [0.25..2.5] spatial wave/coil frequency multiplier
  float curl_phase_coherence_01 = 0.78f;      // [0..1] phase-locking coherence among strands in one clump

  // Hierarchical lock cohesion, progressive breakup & gravitational drape
  float clump_root_tightness_01 = 0.82f;      // [0..1] lock cohesion near scalp follicle / elastic tie
  float clump_tip_breakup_01 = 0.62f;         // [0..1] progressive split into sub-clumps and distal wisps
  float frizz_flyaway_01 = 0.16f;             // [0..1] outer-envelope micro flyaway and halo dispersion
  float gravity_sag_01 = 0.65f;               // [0..1] gravitational catenary droop & proximal curl weight-damping

  // Longitudinal keratin shaft taper & optical weathering (root -> mid-shaft -> distal tip)
  float root_diameter_um = 72.0f;             // [42..112] um follicular bulb shaft diameter (EDAR + age)
  float tip_taper_ratio = 0.24f;              // [0.14..0.40] distal tip radius / root radius (root=1.0, mid=0.88..0.95)
  float root_melanin_boost_01 = 0.22f;        // [0..1] deeper fresh follicular root pigmentation (s < 0.25)
  float tip_sun_bleach_01 = 0.20f;            // [0..1] natural UV photo-oxidation lightening toward distal tips
  float porosity_tip_roughness_boost_01 = 0.18f;  // [0..1] distal cuticle scale wear & longitudinal roughness rise
};

/// Evaluated longitudinal geometry, cohesion, and optical sample at normalized arc-length `s_01 in [0, 1]`.
struct FullLengthStrandSample {
  float lateral_disp_u_m = 0.0f;         // Primary orthogonal wave/helix/sub-clump/wisp offset (m)
  float lateral_disp_v_m = 0.0f;         // Secondary orthogonal wave/helix/sub-clump/wisp offset (m)
  float axial_foreshorten_m = 0.0f;      // Subtle wave/coil axial contraction hint along spine tangent (m)
  float length_scale = 1.0f;             // Effective per-strand length multiplier from layering + feathering
  float radius_mult = 1.0f;              // Root-to-tip shaft radius multiplier r_mult(s)
  float clump_cohesion_01 = 1.0f;        // [0..1] remaining lock cohesion at arc-length s
  float subclump_split_01 = 0.0f;        // [0..1] progressive sub-clump split envelope (s = 0.45..0.75)
  float wisp_breakup_01 = 0.0f;          // [0..1] distal feathered wisp & flyaway envelope (s = 0.75..1.0)
  float cuticle_roughness_delta = 0.0f;  // Longitudinal roughness increase from distal cuticle porosity
  float melanin_scale = 1.0f;            // Longitudinal melanin factor (>1 darker root, <1 sun-bleached tip)
  float ao_mult = 1.0f;                  // Longitudinal ambient-occlusion multiplier for shader/curve emission
  float split_fork_offset_u_m = 0.0f;    // Distal micro-split secondary fork offset along U (m)
  float split_fork_offset_v_m = 0.0f;    // Distal micro-split secondary fork offset along V (m)
  bool has_split_end = false;            // True if strand develops a distal trichoptilosis fork
};

/// Lightweight cranial + neck + clavicle + shoulder + upper-thorax collision bundle for full-length refinement.
struct FullLengthColliderInfo {
  const HeadSurfaceCollider* head_collider = nullptr;
  const physics::HairCollisionRig* body_rig = nullptr;
  float clearance_m = 0.0018f;  // Minimum radial skin/skull/shoulder clearance (m)
  float h_scale = 1.0f;         // Anthropometric height scale (height_m / 1.74f)
};

/// Convenience builder binding live `HeadSurfaceCollider` and `HairCollisionRig` for one-line wiring.
[[nodiscard]] inline FullLengthColliderInfo make_full_length_collider_info(
    const HeadSurfaceCollider& head_collider,
    const physics::HairCollisionRig& body_rig,
    float h_scale,
    float clearance_m = 0.0018f) noexcept {
  FullLengthColliderInfo info{};
  info.head_collider = &head_collider;
  info.body_rig = &body_rig;
  info.h_scale = clampf(h_scale, 0.75f, 1.35f);
  info.clearance_m = clampf(clearance_m, 0.0004f, 0.015f);
  return info;
}

/// Maps any curated `HairStylePreset`, genetic `GenotypePhenotype` (`HairCurlClass`, shaft diameter,
/// graying/melanin), and adult `age_years` (18-95y) to a physically calibrated `FullLengthHairSpec`.
[[nodiscard]] FullLengthHairSpec make_full_length_hair_spec(
    HairStylePreset style,
    const GenotypePhenotype& gp,
    float age_years) noexcept;

/// Evaluates deterministic crown-to-nape layered + point-cut feathered length multiplier for one strand.
[[nodiscard]] float evaluate_strand_length_scale(
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01,
    float crown_to_nape_01 = 0.5f) noexcept;

/// Evaluates C-infinity wave/helix displacement, clump-to-subclump-to-wisp decoherence, per-strand
/// length variation, root-to-tip shaft radius taper, optical modulation, and distal micro-split fork
/// at normalized arc-length `s_01 in [0, 1]`.
[[nodiscard]] FullLengthStrandSample evaluate_full_length_strand_sample(
    const FullLengthHairSpec& spec,
    float s_01,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01) noexcept;

/// Recommends adaptive polyline segment count from strand arc length & curl class (zero wave faceting).
[[nodiscard]] int recommended_strand_segments(
    const FullLengthHairSpec& spec,
    float arc_length_m) noexcept;

/// Projects one 3D point cleanly outside the cranial shell and all neck/clavicle/shoulder/thorax capsules.
[[nodiscard]] V3 project_point_outside_full_length_colliders(
    const V3& p,
    const FullLengthColliderInfo& colliders,
    float extra_clearance_m = 0.0f) noexcept;

/// Resamples a guide/ribbon spine smoothly with adaptive resolution by length & curl class, applies the
/// full-length wave/coil, progressive clump breakup, length feathering and gravity sag profile, and
/// projects all interior/distal nodes + chord midpoints outside skull/neck/clavicle/shoulder colliders
/// (0.000 mm clipping; root follicle `pts[0]` stays anchored).
void refine_strand_polyline_full_length(
    std::vector<V3>& pts,
    const FullLengthColliderInfo& colliders,
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01 = 0.35f,
    float crown_to_nape_01 = 0.5f,
    bool preserve_endpoints = false);

/// Extracts the distal 15% micro-split fork branch polyline when `has_split_end` is active for a refined strand.
/// Returns empty vector when the strand has no split end or `refined_pts.size() < 4`.
[[nodiscard]] std::vector<V3> build_split_end_fork_polyline(
    const std::vector<V3>& refined_pts,
    const FullLengthColliderInfo& colliders,
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01 = 0.5f);

}  // namespace bs::anatomy::hair_detail
