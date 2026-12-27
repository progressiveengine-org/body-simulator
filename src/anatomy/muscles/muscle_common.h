// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared internal infrastructure for the Phase 3.3 `MuscleSystem` translation units
 * (`src/anatomy/muscles/`): vector math, live-CT bone indexing primitives, the muscle loft
 * specification, and `MuscleBuildContext`, which owns every per-build scalar, the five
 * canonical regional meshes, and the assembly entry points implemented across the
 * per-region atlas and procedural fallback files.
 *
 * NOTE: `bs::anatomy::muscle_detail` intentionally mirrors the historical anonymous namespace of
 * `muscle_system.cpp`. Do NOT include `anatomy/skeleton_sdf_math.h` in the same translation
 * unit as this header (it declares a different `bs::anatomy::muscle_detail::Vec3`/`kPi` pair).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscle_system.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy::muscle_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;
struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& a) noexcept { return std::sqrt(std::max(0.0f, dot(a, a))); }
inline Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
inline float sin_pi01(float u) noexcept { return std::max(0.0f, std::sin(kPi * std::clamp(u, 0.0f, 1.0f))); }

struct BoneIndex {
  const ProceduralBoneMesh* mesh = nullptr;
  Vec3 bmin{1e9f, 1e9f, 1e9f};
  Vec3 bmax{-1e9f, -1e9f, -1e9f};
  Vec3 center{};
  Vec3 span{1e-4f, 1e-4f, 1e-4f};
  float side = 0.0f;  // +1 Left (_L), -1 Right (_R), 0 Midline
  uint8_t joint_id = 0u;
};

struct AnchorPoint {
  Vec3 pos{};
  Vec3 normal{0.0f, 0.0f, 1.0f};
  uint8_t joint_id = 0u;
  bool valid = false;
};

struct MuscleLoftSpec {
  float width_origin_mm = 16.0f;
  float width_belly_mm = 30.0f;
  float width_insert_mm = 10.0f;
  float thick_belly_mm = 16.0f;
  float u_peak = 0.45f;           // Longitudinal peak of muscle belly [0.15..0.85]
  float t_tendon_prox = 0.09f;    // Proximal MTJ transition u (DenseTendon -> SkeletalMuscleBelly)
  float t_tendon_dist = 0.86f;    // Distal MTJ transition u (SkeletalMuscleBelly -> DenseTendon)
  float bow_out_mm = 3.0f;        // Subtle anatomical fullness (kept tight so muscles NEVER float!)
  float flat_inner = 0.46f;       // Bone-facing flattening factor (hugs underlying bone/fascia cleanly!)
  float fascicle_amp = 0.036f;    // Longitudinal myofibril fluting relief
  int fascicle_count = 6;
  bool is_aponeurosis = false;    // True -> DeepFasciaAponeurosis flat sheet
  bool prox_is_aponeurosis = false;
  bool rectus_inscriptions = false;  // Sculpted 3-band tendinous intersections on Rectus Abdominis!
  bool has_via1 = false;
  Vec3 via1{};
  bool has_via2 = false;
  Vec3 via2{};
  std::array<const BoneIndex*, 4> avoid{};
  int belly_joint_override = -1;  // Optional RigJointId override for muscle belly rings (0.10 < u < 0.90)
};
// ---------------------------------------------------------------------------------------------
// Geometry / mesh kernels defined in `muscle_geometry.cpp`.
// ---------------------------------------------------------------------------------------------

/// Bounding box / centroid / laterality / joint cache for one live CT bone mesh.
BoneIndex index_bone(const ProceduralBoneMesh& m);

/// Nearest-vertex cortical projection of a world point with outward-normal agreement bias.
AnchorPoint project_world_to_bone(
    const BoneIndex* bi, const Vec3& target, Vec3 pref_n, float tuck_mm = 1.2f);

/// Normal-guided projection of normalized bone-local `(u_lat_or_x, u_y, u_z)` onto the live CT surface.
AnchorPoint resolve_bone_anchor(
    const BoneIndex* bi, float u_lat_or_x, float u_y, float u_z,
    Vec3 pref_n, float tuck_mm = 1.2f);

/// Bone-hugging world via-point offset outward from the live cortex along `pref_n`.
Vec3 bone_hug_via(
    const BoneIndex* bi, float u_lat_or_x, float u_y, float u_z,
    Vec3 pref_n, float offset_mm);

/// Smoothly deflects a 3D point outside a bone surface if it penetrates closer than `min_clear_m`.
Vec3 deflect_from_bone(const Vec3& q, const BoneIndex* bi, float min_clear_m);

/// Area-weighted vertex normal recomputation for one procedural part.
void finalize_mesh_normals(ProceduralBoneMesh& m);

/// Flips the winding of `[idx_begin, end)` when the enclosed signed volume is negative.
void ensure_positive_signed_volume(ProceduralBoneMesh& dst, size_t idx_begin, const Vec3& ctr);

/// Smooth interpolating spline through `p0`, optional `via1`/`via2`, and `p1`.
Vec3 eval_guide_curve(const Vec3& p0, const Vec3& p1, const MuscleLoftSpec& sp, float u) noexcept;

/// Appends one watertight fixed-topology sculpted muscle belly + tendons; returns MTU length (m).
float append_muscle_belly(
    ProceduralBoneMesh& dst,
    const AnchorPoint& a0, const AnchorPoint& a1,
    Vec3 out_hint,
    const MuscleLoftSpec& sp,
    float radial_scale,
    float bulge_ratio,
    BoneMaterialKind belly_mat);

/// ASCII-only lower-casing used by the clinical myology atlas name matching.
std::string to_lower_ascii(std::string_view s);

/// Appends a closed watertight curved sheet muscle / aponeurosis from a `(nu x nv)` grid.
void append_curved_sheet(
    ProceduralBoneMesh& dst,
    int nu, int nv,
    const std::vector<Vec3>& pts,
    const std::vector<Vec3>& nrms,
    const std::vector<float>& thick_m,
    const std::vector<uint8_t>& mat_ids,
    const std::vector<uint8_t>& jids,
    float inner_frac = 0.25f,
    const std::vector<uint8_t>* jids_b = nullptr,
    const std::vector<float>* weights_a = nullptr,
    bool closed_u = false);

/// Whole-build state shared by every regional atlas / procedural synthesis routine.
struct MuscleBuildContext {
  MuscleBuildContext(
      const ProceduralSkeleton& skeleton, const BodyGenome& body_genome,
      const MuscleBuildOptions& build_opts)
      : skel(skeleton), genome(body_genome), opts(build_opts) {}

  const ProceduralSkeleton& skel;
  const BodyGenome& genome;
  const MuscleBuildOptions& opts;
  MuscleAssemblyResult res{};
  std::unordered_map<std::string, BoneIndex> bones;

  // Adult morphometry, sarcopenia and BodyGenome SMMI scaling (identical for every region).
  float age_y = 25.0f;
  float sarcopenia_csa = 1.0f;
  float sarcopenia_qual = 1.0f;
  bool is_male = true;
  float smmi_area_ratio = 1.0f;
  float smmi_rad_scale = 1.0f;
  float h_scale = 1.0f;
  float sex_rad = 1.0f;
  float global_rad_scale = 1.0f;
  float specific_tension_ncm2 = 33.0f;
  float ecm_col1 = 1.0f;

  // Clinical myology atlas stature / sex / age registration factors.
  float w_sex = 0.0f;
  float w_age = 0.0f;
  float st_scale = 1.0f;
  float floor_y = 0.0f;

  // The five canonical `morph=1` regional meshes written by the atlas and procedural paths.
  std::array<ProceduralBoneMesh, 5> rmeshes{};

  /// Indexes every live skeleton part and derives all morphometric scale factors.
  void initialize();

  [[nodiscard]] const BoneIndex* get_b(const std::string& nm) const {
    const auto it = bones.find(nm);
    return (it != bones.end()) ? &it->second : nullptr;
  }
  [[nodiscard]] const BoneIndex* get_b_fb(const std::string& primary, const std::string& fallback) const {
    if (const auto* p = get_b(primary)) return p;
    return get_b(fallback);
  }

  static ProceduralBoneMesh make_region_mesh(const char* fma, const char* nm) {
    ProceduralBoneMesh m;
    m.fma_id = fma;
    m.name = nm;
    m.material = BoneMaterialKind::SkeletalMuscleBelly;
    m.hounsfield_units = 55.0f;
    m.represented_bone_count = 0u;
    return m;
  }

  static Vec3 side_out(float s, Vec3 v) { return {v.x * s, v.y, v.z}; }

  /// Preset / global-override activation and fatigue fractions for one muscle.
  std::pair<float, float> resolve_preset_activation(
      std::string_view mname, MuscleRegionMask reg, bool is_apo) {
    if (is_apo) return {0.0f, 0.0f};
    float act = 0.06f;
    float fat = 0.0f;
    switch (opts.preset) {
      case MuscleActivationPreset::Relaxed:
        act = 0.06f;
        break;
      case MuscleActivationPreset::BicepCurlFlex:
        if (mname.find("Biceps") != std::string_view::npos || mname.find("Brachialis") != std::string_view::npos ||
            mname.find("Brachioradialis") != std::string_view::npos || mname.find("ForearmFlexor") != std::string_view::npos) {
          act = 0.94f;
        } else if (mname.find("Deltoid") != std::string_view::npos || mname.find("Pectoralis") != std::string_view::npos) {
          act = 0.34f;
        } else {
          act = 0.08f;
        }
        break;
      case MuscleActivationPreset::JawClenchBite:
        if (mname.find("Masseter") != std::string_view::npos || mname.find("Temporalis") != std::string_view::npos) {
          act = 0.96f;
        } else if (reg == MuscleRegionMask::HeadNeck) {
          act = 0.28f;
        } else {
          act = 0.06f;
        }
        break;
      case MuscleActivationPreset::AthleticFullFlex:
        act = 0.88f;
        break;
      case MuscleActivationPreset::RunningStride:
        if (reg == MuscleRegionMask::HipThigh || reg == MuscleRegionMask::LowerLeg) act = 0.84f;
        else if (reg == MuscleRegionMask::TrunkCore) act = 0.42f;
        else act = 0.25f;
        break;
      case MuscleActivationPreset::FatiguedStrain:
        act = 0.72f;
        fat = 0.68f;
        break;
    }
    if (opts.global_activation_override >= 0.0f) act = std::clamp(opts.global_activation_override, 0.0f, 1.0f);
    if (opts.global_fatigue_override >= 0.0f) fat = std::clamp(opts.global_fatigue_override, 0.0f, 1.0f);
    return {act, fat};
  }

  /// Appends one procedural muscle belly and registers its full Hill MTU diagnostics.
  void add_muscle(ProceduralBoneMesh& dst,
                  const std::string& name, const char* ta2, const char* latin,
                  const std::string& orig_bone, const std::string& ins_bone,
                  const AnchorPoint& a0, const AnchorPoint& a1,
                  Vec3 out_hint,
                  const MuscleLoftSpec& sp,
                  MuscleRegionMask region,
                  float base_pcsa_cm2, float pennation_deg, float slow_frac) {
    if (!a0.valid || !a1.valid) return;
    if (sp.is_aponeurosis && !opts.include_fasciae) return;

    const auto [act, fat] = resolve_preset_activation(name, region, sp.is_aponeurosis);
    const float l_eff = sp.is_aponeurosis
                            ? 1.0f
                            : std::clamp(opts.strain_probe_l_norm - 0.22f * act, 0.62f, 1.55f);
    const float bulge = sp.is_aponeurosis ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.26f);

    const BoneMaterialKind b_mat =
        sp.is_aponeurosis
            ? BoneMaterialKind::DeepFasciaAponeurosis
            : ((fat >= 0.55f) ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);

    const float len_m = append_muscle_belly(dst, a0, a1, out_hint, sp, global_rad_scale, bulge, b_mat);

    MuscleMechanicalState st{};
    st.name = name;
    st.ta2_code = ta2;
    st.latin_name = latin;
    st.bone_origin = orig_bone;
    st.bone_insertion = ins_bone;
    st.region = region;
    st.primary_material = b_mat;
    st.is_aponeurosis = sp.is_aponeurosis;
    st.rest_mtu_length_mm = len_m * 1000.0f;
    const float belly_frac = sp.is_aponeurosis ? 0.0f : std::clamp(sp.t_tendon_dist - sp.t_tendon_prox, 0.25f, 0.85f);
    st.optimal_fiber_length_mm = std::max(12.0f, st.rest_mtu_length_mm * belly_frac * 0.72f);
    st.tendon_slack_length_mm = std::max(6.0f, st.rest_mtu_length_mm * (1.0f - belly_frac * 0.68f));
    st.pennation_angle_deg = pennation_deg;
    st.pcsa_cm2 = base_pcsa_cm2 * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.16f : 0.94f) * (h_scale * h_scale);
    st.slow_twitch_fraction = slow_frac;
    st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
    st.activation = act;
    st.norm_fiber_length = opts.strain_probe_l_norm;
    st.norm_fiber_velocity = opts.velocity_probe_norm;
    st.compartment_fatigued = fat;
    st.compartment_active = std::min(act, 1.0f - fat);
    st.compartment_resting = std::max(0.0f, 1.0f - st.compartment_fatigued - st.compartment_active);
    st.belly_bulge_ratio = bulge;
    const float vol_cm3 = st.is_aponeurosis ? 0.0f : (st.pcsa_cm2 * (st.optimal_fiber_length_mm * 0.1f));
    st.belly_mass_kg = std::max(0.025f, vol_cm3 * 0.00106f);
    st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;

    st.total_tendon_force_n = evaluate_hill_muscle_force_n(
        st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
        &st.active_force_n, &st.passive_force_n);

    if (name.find("Masseter") != std::string::npos || name.find("Temporalis") != std::string_view::npos) {
      res.bilateral_jaw_bite_force_n += st.total_tendon_force_n * 0.62f;
    }

    res.total_muscle_volume_cm3 += vol_cm3;
    ++res.total_muscles_built;
    if (sp.is_aponeurosis) ++res.aponeurosis_count;
    else ++res.active_muscle_count;
    res.states.push_back(std::move(st));
  }

  /// Registers Hill MTU / fatigue diagnostics for a sculpted sheet or aponeurosis complement.
  void record_sheet_state(const std::string& name, const char* ta2, const char* latin,
                          MuscleRegionMask reg, bool is_apo, float rest_mm,
                          float base_pcsa_cm2, float pen_deg) {
    const auto [act, fat] = resolve_preset_activation(name, reg, is_apo);
    const float l_eff = is_apo ? 1.0f : std::clamp(opts.strain_probe_l_norm - 0.22f * act, 0.62f, 1.55f);
    const float bulge = is_apo ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.26f);
    MuscleMechanicalState st{};
    st.name = name; st.ta2_code = ta2; st.latin_name = latin; st.region = reg;
    st.is_aponeurosis = is_apo;
    st.primary_material = is_apo ? BoneMaterialKind::DeepFasciaAponeurosis
                                 : ((fat >= 0.55f) ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);
    st.rest_mtu_length_mm = rest_mm;
    st.optimal_fiber_length_mm = std::max(14.0f, rest_mm * 0.55f);
    st.tendon_slack_length_mm = std::max(6.0f, rest_mm * 0.45f);
    st.pennation_angle_deg = pen_deg;
    st.pcsa_cm2 = base_pcsa_cm2 * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.18f : 0.96f) * (st_scale * st_scale);
    st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
    st.activation = act; st.norm_fiber_length = opts.strain_probe_l_norm; st.norm_fiber_velocity = opts.velocity_probe_norm;
    st.compartment_fatigued = fat; st.compartment_active = std::min(act, 1.0f - fat);
    st.compartment_resting = std::max(0.0f, 1.0f - fat - st.compartment_active);
    st.belly_bulge_ratio = bulge;
    const float vol_cm3 = is_apo ? 0.0f : (st.pcsa_cm2 * st.optimal_fiber_length_mm * 0.1f);
    st.belly_mass_kg = std::max(0.02f, vol_cm3 * 0.00106f);
    st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;
    st.total_tendon_force_n = evaluate_hill_muscle_force_n(
        st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
        &st.active_force_n, &st.passive_force_n);
    if (name.find("Masseter") != std::string::npos || name.find("Temporalis") != std::string::npos) {
      res.bilateral_jaw_bite_force_n += st.total_tendon_force_n * 0.62f;
    }
    res.total_muscle_volume_cm3 += vol_cm3;
    ++res.total_muscles_built;
    if (is_apo) ++res.aponeurosis_count;
    else ++res.active_muscle_count;
    res.states.push_back(std::move(st));
  }

  /// Runs the clinical myology atlas (`BMYO0001`) path; returns false when no atlas is loaded.
  bool build_atlas_bp3d();

  // Region-exact atlas complements (one translation unit per anatomical region).
  void build_atlas_facial_complex();
  void build_atlas_trunk_core();
  void build_atlas_hand_digits();
  void build_atlas_patella_tendon();
  void build_atlas_perineum();
  void build_atlas_extensor_retinacula();

  // Procedural closed-form fallbacks used when the clinical atlas is unavailable.
  void build_procedural_head_neck();
  void build_procedural_trunk_core();
  void build_procedural_upper_limb();
  void build_procedural_hip_thigh();
  void build_procedural_lower_leg();
};

}  // namespace bs::anatomy::muscle_detail
