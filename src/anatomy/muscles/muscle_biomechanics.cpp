// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `MuscleSystem` biomechanics and assembly driver: Hill 3-element muscle-tendon-unit force,
 * Xia & Frey Law (2008) 3-compartment fatigue, the activation-stiffened Kelvin-Voigt belly
 * jiggle oscillator, the `MuscleBuildContext` morphometry initializer, the BMYO0001 clinical
 * atlas core loop, the public assembly entry point, the `attach_muscles_to_skeleton`
 * convenience wrapper, and the CLI/UI token parsers.
 */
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

#include "anatomy/muscles/muscle_common.h"

namespace bs::anatomy {

float evaluate_hill_muscle_force_n(
    const MuscleMechanicalState& st,
    float norm_fiber_length,
    float norm_fiber_velocity,
    float activation,
    float ecm_collagen_factor,
    float* out_active_n,
    float* out_passive_n) noexcept {
  const float a = std::clamp(activation, 0.0f, 1.0f);
  const float l = std::clamp(norm_fiber_length, 0.45f, 1.75f);
  const float v = std::clamp(norm_fiber_velocity, -1.0f, 1.2f);
  const float fatigue_cap = std::clamp(1.0f - st.compartment_fatigued, 0.05f, 1.0f);
  const float f_max = std::max(0.0f, st.max_isometric_force_n);

  const float dl = (l - 1.0f) / 0.44f;
  const float f_l = std::exp(-dl * dl);

  float f_v = 1.0f;
  if (v < 0.0f) {
    constexpr float kHillA = 0.25f;
    f_v = std::max(0.0f, (1.0f + v) / std::max(1e-4f, 1.0f - v / kHillA));
  } else if (v > 0.0f) {
    constexpr float kEccMax = 1.40f;
    constexpr float kEccScale = 0.16f;
    f_v = 1.0f + (kEccMax - 1.0f) * (v / (v + kEccScale));
  }

  float f_pe = 0.0f;
  if (l > 1.0f) {
    const float strain = l - 1.0f;
    const float k_pe = 4.2f;
    const float ecm = std::clamp(ecm_collagen_factor, 0.30f, 1.80f);
    f_pe = ecm * (std::exp(k_pe * strain / 0.60f) - 1.0f) / (std::exp(k_pe) - 1.0f);
    f_pe = std::min(f_pe, 2.5f);
  }

  const float cos_pen = std::cos(std::clamp(st.pennation_angle_deg, 0.0f, 55.0f) * muscle_detail::kDeg2Rad);
  const float active_n = st.is_aponeurosis ? 0.0f : (f_max * fatigue_cap * a * f_l * f_v * cos_pen);
  const float passive_n = f_max * f_pe * cos_pen;

  if (out_active_n) *out_active_n = active_n;
  if (out_passive_n) *out_passive_n = passive_n;
  return std::max(0.0f, active_n + passive_n);
}

void step_muscle_fatigue(MuscleMechanicalState& st, float target_load, float dt_s) noexcept {
  if (dt_s <= 0.0f || st.is_aponeurosis) return;
  const float tl = std::clamp(target_load, 0.0f, 1.0f);
  const float slow = std::clamp(st.slow_twitch_fraction, 0.10f, 0.90f);
  const float k_f = 0.014f * (1.85f - 1.25f * slow);
  const float k_r = 0.0042f * (0.75f + 0.65f * slow);
  const float k_ld = 10.0f;

  const int substeps = std::max(1, static_cast<int>(std::ceil(dt_s / 0.05f)));
  const float h = dt_s / static_cast<float>(substeps);

  float mr = std::clamp(st.compartment_resting, 0.0f, 1.0f);
  float ma = std::clamp(st.compartment_active, 0.0f, 1.0f);
  float mf = std::clamp(st.compartment_fatigued, 0.0f, 1.0f);

  for (int i = 0; i < substeps; ++i) {
    float c_t = 0.0f;
    if (ma < tl) {
      c_t = (mr > (tl - ma)) ? (k_ld * (tl - ma)) : (k_ld * mr);
    } else {
      c_t = k_ld * (tl - ma);
    }
    const float dmr = -c_t + k_r * mf;
    const float dma = c_t - k_f * ma;
    const float dmf = k_f * ma - k_r * mf;

    mr = std::clamp(mr + dmr * h, 0.0f, 1.0f);
    ma = std::clamp(ma + dma * h, 0.0f, 1.0f);
    mf = std::clamp(mf + dmf * h, 0.0f, 1.0f);
    const float sum = std::max(mr + ma + mf, 1e-6f);
    mr /= sum; ma /= sum; mf /= sum;
  }

  st.compartment_resting = mr;
  st.compartment_active = ma;
  st.compartment_fatigued = mf;
}

void step_muscle_jiggle_dynamics(
    MuscleMechanicalState& st, float transverse_accel_mps2, float dt_s) noexcept {
  if (dt_s <= 0.0f || st.is_aponeurosis) return;
  const float mass = std::max(0.025f, st.belly_mass_kg);
  const float act = std::clamp(st.activation, 0.0f, 1.0f);
  const float k_eff = std::max(60.0f, st.jiggle_stiffness_npm) * (1.0f + 6.5f * act);
  const float zeta = 0.24f + 0.52f * act;
  const float c_eff = 2.0f * zeta * std::sqrt(k_eff * mass);

  const int substeps = std::max(1, static_cast<int>(std::ceil(dt_s / 0.0025f)));
  const float h = dt_s / static_cast<float>(substeps);
  float x = st.jiggle_disp_m;
  float v = st.jiggle_vel_mps;

  for (int i = 0; i < substeps; ++i) {
    const float a_tissue = (-k_eff * x - c_eff * v) / mass - transverse_accel_mps2;
    v += a_tissue * h;
    x += v * h;
    x = std::clamp(x, -0.018f, 0.018f);
  }
  st.jiggle_disp_m = x;
  st.jiggle_vel_mps = v;
}
namespace muscle_detail {

void MuscleBuildContext::initialize() {
  bones.reserve(skel.parts.size());
  for (const auto& p : skel.parts) {
    if (!p.positions.empty()) bones.emplace(p.name, index_bone(p));
  }

  age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_over_35 = std::clamp((age_y - 35.0f) / 55.0f, 0.0f, 1.0f);
  sarcopenia_csa = 1.0f - 0.34f * std::pow(age_over_35, 1.25f);
  sarcopenia_qual = 1.0f - 0.22f * std::pow(age_over_35, 1.20f);
  res.age_sarcopenia_factor = sarcopenia_csa * sarcopenia_qual;

  is_male = (genome.sex == BiologicalSex::Male);
  const float base_smmi = is_male ? 8.8f : 7.6f;
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.2, 14.5));
  smmi_area_ratio = std::clamp(smmi / base_smmi, 0.48f, 1.75f);
  smmi_rad_scale = std::sqrt(smmi_area_ratio * sarcopenia_csa);
  res.smmi_hypertrophy_scale = smmi_rad_scale;

  h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.80, 1.25));
  sex_rad = is_male ? 1.09f : 0.98f;
  global_rad_scale = std::clamp(h_scale * sex_rad * smmi_rad_scale, 0.60f, 1.48f);
  specific_tension_ncm2 = 33.0f * sarcopenia_qual;
  ecm_col1 = static_cast<float>(std::clamp(genome.ecm.collagen_I_factor, 0.30, 1.80));
}

bool MuscleBuildContext::build_atlas_bp3d() {
  const auto* atlas = MyologyAtlas::global();
  if (!atlas || !atlas->is_loaded()) return false;

  w_sex = is_male ? 1.0f : 0.0f;
  w_age = std::clamp((age_y - atlas->ref_age_young) /
                                     std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
                                 0.0f, 1.0f);
  // Live CT stature scaling: BMYO0001 vertices are registered directly onto floor-grounded
  // OpenSkeleton CT targets (F23=1.74m, M25=1.78m, F85=1.74m, floor_y=0.0m), so scaling by
  // `genome.height_m / ref_h` yields exact 1.0000 alignment on all reference adults!
  const float ref_h = atlas->ref_female_height_m +
                      (atlas->ref_male_height_m - atlas->ref_female_height_m) * w_sex;
  st_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.20f, ref_h), 0.78f, 1.28f);
  floor_y = 0.0f;

  // 5 canonical regional meshes (strict morph=1 fixed topology!)
  struct RegDef { MuscleRegionMask mask; const char* fma; const char* name; };
  const std::array<RegDef, 5> rdefs{{
      {MuscleRegionMask::HeadNeck,  "FMA:71287", "Muscles_HeadNeck"},
      {MuscleRegionMask::TrunkCore, "FMA:71288", "Muscles_TrunkCore"},
      {MuscleRegionMask::UpperLimb, "FMA:71294", "Muscles_UpperLimb"},
      {MuscleRegionMask::HipThigh,  "FMA:71299", "Muscles_HipThigh"},
      {MuscleRegionMask::LowerLeg,  "FMA:71300", "Muscles_LowerLeg"},
  }};
  for (size_t r = 0; r < 5u; ++r) {
    rmeshes[r] = make_region_mesh(rdefs[r].fma, rdefs[r].name);
  }

  auto resolve_atlas_activation = [&](const std::string& nm_l, MuscleRegionMask reg, bool is_apo) -> std::pair<float, float> {
    if (is_apo) return {0.0f, 0.0f};
    float act = 0.06f;
    float fat = 0.0f;
    switch (opts.preset) {
      case MuscleActivationPreset::Relaxed: act = 0.06f; break;
      case MuscleActivationPreset::BicepCurlFlex:
        if (nm_l.find("biceps brachii") != std::string::npos || nm_l.find("brachialis") != std::string::npos ||
            nm_l.find("brachioradialis") != std::string::npos || nm_l.find("coracobrachialis") != std::string::npos ||
            nm_l.find("flexor carpi") != std::string::npos || nm_l.find("flexor digitorum") != std::string::npos ||
            nm_l.find("pronator") != std::string::npos) {
          act = 0.96f;
        } else if (nm_l.find("deltoid") != std::string::npos || nm_l.find("pectoralis") != std::string::npos ||
                   nm_l.find("trapezius") != std::string::npos || nm_l.find("triceps") != std::string::npos) {
          act = 0.52f;
        } else {
          act = 0.12f;
        }
        break;
      case MuscleActivationPreset::JawClenchBite:
        if (nm_l.find("masseter") != std::string::npos || nm_l.find("temporalis") != std::string::npos) act = 0.96f;
        else if (reg == MuscleRegionMask::HeadNeck) act = 0.28f;
        else act = 0.06f;
        break;
      case MuscleActivationPreset::AthleticFullFlex: act = 0.92f; break;
      case MuscleActivationPreset::RunningStride:
        if (nm_l.find("rectus femoris") != std::string::npos || nm_l.find("vastus") != std::string::npos ||
            nm_l.find("gluteus maximus") != std::string::npos || nm_l.find("gluteus medius") != std::string::npos ||
            nm_l.find("gastrocnemius") != std::string::npos || nm_l.find("soleus") != std::string::npos ||
            nm_l.find("tibialis anterior") != std::string::npos || nm_l.find("biceps femoris") != std::string::npos ||
            nm_l.find("semitendinosus") != std::string::npos) {
          act = 0.94f;
        } else if (reg == MuscleRegionMask::HipThigh || reg == MuscleRegionMask::LowerLeg) {
          act = 0.68f;
        } else if (nm_l.find("deltoid") != std::string::npos || nm_l.find("biceps brachii") != std::string::npos ||
                   nm_l.find("rectus abdominis") != std::string::npos || nm_l.find("external oblique") != std::string::npos) {
          act = 0.62f;
        } else if (reg == MuscleRegionMask::TrunkCore) {
          act = 0.44f;
        } else {
          act = 0.22f;
        }
        break;
      case MuscleActivationPreset::FatiguedStrain: act = 0.72f; fat = 0.68f; break;
    }
    if (opts.global_activation_override >= 0.0f) act = std::clamp(opts.global_activation_override, 0.0f, 1.0f);
    if (opts.global_fatigue_override >= 0.0f) fat = std::clamp(opts.global_fatigue_override, 0.0f, 1.0f);
    return {act, fat};
  };

  // Calibrated physiological SMMI radial hypertrophy/atrophy gain (0.0 at baseline SMMI;
  // visibly expands muscle bellies & overlying aponeuroses for athletic/bodybuilder SMMI!)
  const float smmi_bulge_k = (smmi_rad_scale >= 1.0f)
                                 ? std::clamp((smmi_rad_scale - 1.0f) * 7.6f, 0.0f, 2.75f)
                                 : std::clamp((smmi_rad_scale - 1.0f) * 3.8f, -0.82f, 0.0f);
  for (const auto& s : atlas->structures()) {
    const size_t rid = std::min<size_t>(s.region_id, 4u);
    if (!has_muscle_region(opts.regions, rdefs[rid].mask)) continue;
    // Superseded by high-resolution sex-dimorphic 3-layer TA2 Perineum (`COMPLEMENT 3B`)
    if (s.fj_id == "FJ2543" || s.fj_id == "FJ2548") continue;
    // Superseded by separate bone-conformal Dorsal/Palmar Interossei & Lumbricals (`COMPLEMENT 2B`)
    if (s.fj_id == "FJ1509" || s.fj_id == "FJ1509M" ||
        s.fj_id == "FJ1510" || s.fj_id == "FJ1510M" ||
        s.fj_id == "FJ1511" || s.fj_id == "FJ1511M") continue;
    const bool is_apo = (s.is_aponeurosis != 0u);
    if (is_apo && !opts.include_fasciae) continue;

    const std::string nl = to_lower_ascii(s.name);
    const auto [act, fat] = resolve_atlas_activation(nl, rdefs[rid].mask, is_apo);
    const float l_eff = is_apo ? 1.0f : std::clamp(opts.strain_probe_l_norm - 0.24f * act, 0.60f, 1.55f);
    const float bulge = is_apo ? 1.0f : std::clamp(1.0f / std::sqrt(std::max(0.55f, l_eff)), 0.86f, 1.29f);
    // Physiological Hill constant-volume belly bulging on actively contracting prime movers (calibrated <= 8 mm radial).
    const float act_bulge = is_apo ? 0.0f : (0.36f * std::pow(std::clamp((act - 0.12f) / 0.84f, 0.0f, 1.0f), 1.15f));
    const float bulge_k = is_apo ? std::clamp(smmi_bulge_k * 0.65f, -0.40f, 1.40f)
                                 : std::clamp(smmi_bulge_k + (bulge - 1.0f) * 1.15f + act_bulge, -0.82f, 2.75f);

    auto& dst = rmeshes[rid];
    const uint32_t vbase = static_cast<uint32_t>(dst.positions.size() / 3u);
    const size_t nv = static_cast<size_t>(s.num_verts);
    dst.positions.reserve(dst.positions.size() + nv * 3u);
    dst.vertex_ao.reserve(dst.vertex_ao.size() + nv);
    dst.vertex_joint_id.reserve(dst.vertex_joint_id.size() + nv);
    dst.vertex_joint_id_b.reserve(dst.vertex_joint_id_b.size() + nv);
    dst.vertex_joint_w_a.reserve(dst.vertex_joint_w_a.size() + nv);
    dst.vertex_material.reserve(dst.vertex_material.size() + nv);
    dst.vertex_fiber_oct.reserve(dst.vertex_fiber_oct.size() + nv * 2u);
    const bool has_v3_fiber = (s.fiber_oct.size() == nv * 2u);

    const float sm = w_sex * s.scale_male;
    const float sa = w_age * s.scale_age;
    const float sb = bulge_k * s.scale_bulge;
    const bool fatigued = (!is_apo && fat >= 0.55f);
    // Deepen inter-muscle AO crevice contrast slightly on strongly tensed prime movers so contraction reads crisply!
    const float tense_ao_c = (!is_apo && act > 0.55f) ? std::clamp((act - 0.55f) / 0.40f, 0.0f, 1.0f) : 0.0f;

    const bool has_v2_lbs = (s.joint_id_b.size() == nv && s.joint_w_a.size() == nv);
    // Retract supine-MRI cadaver posterior/lateral deltoid, scapular & outer-arm sag on females (`FJ1513` -156.6 mm,
    // `FJ1520` -161.0 mm, `FJ1507` -146.4 mm, `FJ1500` -144.5 mm, `FJ1467` |x|=232.8 mm, `FJ1487` |x|=228.2 mm):
    const bool is_fem_deltoid_post = (!is_male && (s.fj_id == "FJ1513" || s.fj_id == "FJ1513M"));
    const bool is_fem_deltoid_lat  = (!is_male && (s.fj_id == "FJ1467" || s.fj_id == "FJ1467M"));
    const bool is_fem_post_sh      = (!is_male && (s.fj_id == "FJ1508" || s.fj_id == "FJ1508M" ||
                                                   s.fj_id == "FJ1477" || s.fj_id == "FJ1477M" ||
                                                   s.fj_id == "FJ1479" || s.fj_id == "FJ1479M"));
    const bool is_fem_post_scap    = (!is_male && (s.fj_id == "FJ1520" || s.fj_id == "FJ1520M" ||
                                                   s.fj_id == "FJ1507" || s.fj_id == "FJ1507M" ||
                                                   s.fj_id == "FJ1500" || s.fj_id == "FJ1500M" ||
                                                   s.fj_id == "FJ1536" || s.fj_id == "FJ1536M" ||
                                                   s.fj_id == "FJ1554" || s.fj_id == "FJ1554M"));
    const bool is_fem_lat_arm      = (!is_male && (s.fj_id == "FJ1477" || s.fj_id == "FJ1477M" ||
                                                   s.fj_id == "FJ1487" || s.fj_id == "FJ1487M" ||
                                                   s.fj_id == "FJ1490" || s.fj_id == "FJ1490M" ||
                                                   s.fj_id == "FJ1486" || s.fj_id == "FJ1486M"));
    for (size_t i = 0; i < nv; ++i) {
      float px = (s.pos_female[i * 3u + 0u] + sm * static_cast<float>(s.d_male[i * 3u + 0u]) +
                  sa * static_cast<float>(s.d_age[i * 3u + 0u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 0u])) * st_scale;
      const float py = (s.pos_female[i * 3u + 1u] + sm * static_cast<float>(s.d_male[i * 3u + 1u]) +
                        sa * static_cast<float>(s.d_age[i * 3u + 1u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 1u])) * st_scale + floor_y;
      float pz = (s.pos_female[i * 3u + 2u] + sm * static_cast<float>(s.d_male[i * 3u + 2u]) +
                  sa * static_cast<float>(s.d_age[i * 3u + 2u]) + sb * static_cast<float>(s.d_bulge[i * 3u + 2u])) * st_scale;
      if (is_fem_deltoid_post) {
        const float z_lim = -0.106f * st_scale;
        if (pz < z_lim) pz = z_lim + (pz - z_lim) * 0.28f;
        const float ax = std::fabs(px);
        const float x_lim = 0.186f * st_scale;
        if (ax > x_lim) px = (px >= 0.0f ? 1.0f : -1.0f) * (x_lim + (ax - x_lim) * 0.55f);
      } else if (is_fem_deltoid_lat) {
        const float ax = std::fabs(px);
        const float x_lim = 0.190f * st_scale;
        if (ax > x_lim) px = (px >= 0.0f ? 1.0f : -1.0f) * (x_lim + (ax - x_lim) * 0.52f);
      } else if (is_fem_post_sh) {
        const float z_lim = -0.114f * st_scale;
        if (pz < z_lim) pz = z_lim + (pz - z_lim) * 0.45f;
      } else if (is_fem_post_scap) {
        const float z_lim = -0.118f * st_scale;
        if (pz < z_lim) pz = z_lim + (pz - z_lim) * 0.32f;
      }
      if (is_fem_lat_arm) {
        const float ax = std::fabs(px);
        const float x_lim = 0.194f * st_scale;
        if (ax > x_lim) px = (px >= 0.0f ? 1.0f : -1.0f) * (x_lim + (ax - x_lim) * 0.52f);
      }
      dst.positions.push_back(px);
      dst.positions.push_back(py);
      dst.positions.push_back(pz);
      uint8_t ao_v = s.ao[i];
      if (tense_ao_c > 0.01f) {
        const float a01 = static_cast<float>(ao_v) / 255.0f;
        const float a_boost = std::clamp(0.5f + (a01 - 0.5f) * (1.0f + 0.42f * tense_ao_c) + 0.03f * tense_ao_c, 0.34f, 1.0f);
        ao_v = static_cast<uint8_t>(std::lround(a_boost * 255.0f));
      }
      dst.vertex_ao.push_back(ao_v);
      dst.vertex_joint_id.push_back(s.joint_id[i]);
      dst.vertex_joint_id_b.push_back(has_v2_lbs ? s.joint_id_b[i] : s.joint_id[i]);
      dst.vertex_joint_w_a.push_back(has_v2_lbs ? (static_cast<float>(s.joint_w_a[i]) / 255.0f) : 1.0f);
      uint8_t vm = s.mat_id[i];
      if (fatigued && vm >= 50u && vm < 74u) {
        vm = static_cast<uint8_t>(BoneMaterialKind::FatiguedStrainedMuscle);
      }
      dst.vertex_material.push_back(vm);
      dst.vertex_fiber_oct.push_back(has_v3_fiber ? s.fiber_oct[i * 2u + 0u] : int8_t{0});
      dst.vertex_fiber_oct.push_back(has_v3_fiber ? s.fiber_oct[i * 2u + 1u] : int8_t{127});
    }
    dst.indices.reserve(dst.indices.size() + s.indices.size());
    for (uint32_t idx : s.indices) dst.indices.push_back(vbase + idx);

    // Populate full Hill 3-element MTU & Xia-Frey-Law diagnostics for every clinical MRI muscle
    MuscleMechanicalState st{};
    st.name = s.name;
    st.ta2_code = s.fma_id;
    st.latin_name = s.name;
    st.region = rdefs[rid].mask;
    st.primary_material = is_apo ? BoneMaterialKind::DeepFasciaAponeurosis
                                 : (fatigued ? BoneMaterialKind::FatiguedStrainedMuscle : BoneMaterialKind::SkeletalMuscleBelly);
    st.is_aponeurosis = is_apo;
    st.rest_mtu_length_mm = s.rest_length_mm * st_scale;
    st.optimal_fiber_length_mm = std::max(12.0f, st.rest_mtu_length_mm * 0.52f);
    st.tendon_slack_length_mm = std::max(6.0f, st.rest_mtu_length_mm * 0.48f);
    st.pennation_angle_deg = 12.0f;
    st.pcsa_cm2 = s.pcsa_cm2_f * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.18f : 1.00f) * (st_scale * st_scale);
    st.slow_twitch_fraction = (rid == 1u || rid == 4u) ? 0.62f : 0.48f;
    st.max_isometric_force_n = st.pcsa_cm2 * specific_tension_ncm2;
    st.activation = act;
    st.norm_fiber_length = opts.strain_probe_l_norm;
    st.norm_fiber_velocity = opts.velocity_probe_norm;
    st.compartment_fatigued = fat;
    st.compartment_active = std::min(act, 1.0f - fat);
    st.compartment_resting = std::max(0.0f, 1.0f - st.compartment_fatigued - st.compartment_active);
    st.belly_bulge_ratio = bulge;
    const float vol_cm3 = is_apo ? 0.0f : (s.volume_cm3_f * smmi_area_ratio * sarcopenia_csa * (is_male ? 1.24f : 1.00f) * (st_scale * st_scale * st_scale));
    st.belly_mass_kg = std::max(0.015f, vol_cm3 * 0.00106f);
    st.jiggle_stiffness_npm = 260.0f + 16.0f * st.pcsa_cm2;
    st.total_tendon_force_n = evaluate_hill_muscle_force_n(
        st, st.norm_fiber_length, st.norm_fiber_velocity, st.activation, ecm_col1,
        &st.active_force_n, &st.passive_force_n);
    res.total_muscle_volume_cm3 += vol_cm3;
    ++res.total_muscles_built;
    if (is_apo) ++res.aponeurosis_count;
    else ++res.active_muscle_count;
    res.states.push_back(std::move(st));
  }

  // =================================================================================================
  // Sculpted anatomical complements for the groups omitted by BodyParts3D 4.0 (one region per file)
  // =================================================================================================
  build_atlas_facial_complex();
  build_atlas_trunk_core();
  build_atlas_hand_digits();
  build_atlas_patella_tendon();
  build_atlas_perineum();
  build_atlas_extensor_retinacula();

  for (size_t r = 0; r < 5u; ++r) {
    if (!has_muscle_region(opts.regions, rdefs[r].mask)) continue;
    finalize_mesh_normals(rmeshes[r]);
    if (!rmeshes[r].indices.empty()) res.meshes.push_back(std::move(rmeshes[r]));
  }
  return true;
}

}  // namespace muscle_detail

MuscleAssemblyResult build_skeleton_muscles_and_fasciae(
    const ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts) {
  muscle_detail::MuscleBuildContext ctx(skel, genome, opts);
  ctx.initialize();
  if (ctx.build_atlas_bp3d()) return std::move(ctx.res);

  // =================================================================================================
  // Closed-form procedural fallback path (no `BMYO0001` clinical atlas payload available)
  // =================================================================================================
  ctx.build_procedural_head_neck();
  ctx.build_procedural_trunk_core();
  ctx.build_procedural_upper_limb();
  ctx.build_procedural_hip_thigh();
  ctx.build_procedural_lower_leg();
  return std::move(ctx.res);
}

MuscleAssemblyResult attach_muscles_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts) {
  auto res = build_skeleton_muscles_and_fasciae(skel, genome, opts);
  const size_t start_idx = skel.parts.size();
  for (auto& m : res.meshes) {
    skel.parts.push_back(m);
  }
  // Systemic anatomical clearance stack: 1) Muscle-vs-Bone cortex -> 2) Muscle-vs-Muscle & Fascia drape -> 3) Final Bone guard!
  (void)resolve_muscle_bone_penetrations(skel, 1.4f, 3);
  (void)resolve_muscle_muscle_contacts(skel, 0.4f, 2);
  (void)resolve_muscle_bone_penetrations(skel, 1.2f, 1);
  // Hard engine validators (emit hard stderr warnings on levitation or bilateral facial/perineal asymmetry!)
  (void)audit_muscle_attachments(skel, 4.5f, 7.5f, true);
  (void)audit_bilateral_symmetry(skel, 5.0f, true);
  for (size_t i = 0; i < res.meshes.size() && (start_idx + i) < skel.parts.size(); ++i) {
    res.meshes[i] = skel.parts[start_idx + i];
  }
  return res;
}

MuscleRegionMask parse_muscle_region_mask(std::string_view token) noexcept {
  const std::string t = muscle_detail::to_lower_ascii(token);
  if (t.empty() || t == "all" || t == "full" || t == "on" || t == "1") return MuscleRegionMask::All;
  if (t == "none" || t == "off" || t == "0") return MuscleRegionMask::None;
  MuscleRegionMask mask = MuscleRegionMask::None;
  if (t.find("head") != std::string::npos || t.find("neck") != std::string::npos || t.find("jaw") != std::string::npos) {
    mask = mask | MuscleRegionMask::HeadNeck;
  }
  if (t.find("trunk") != std::string::npos || t.find("core") != std::string::npos || t.find("chest") != std::string::npos ||
      t.find("back") != std::string::npos || t.find("thorax") != std::string::npos) {
    mask = mask | MuscleRegionMask::TrunkCore;
  }
  if (t.find("upper") != std::string::npos || t.find("arm") != std::string::npos || t.find("shoulder") != std::string::npos) {
    mask = mask | MuscleRegionMask::UpperLimb;
  }
  if (t.find("hip") != std::string::npos || t.find("thigh") != std::string::npos || t.find("pelvis") != std::string::npos ||
      t.find("quad") != std::string::npos || t.find("glut") != std::string::npos) {
    mask = mask | MuscleRegionMask::HipThigh;
  }
  if (t.find("lower") != std::string::npos || t.find("leg") != std::string::npos || t.find("calf") != std::string::npos ||
      t.find("foot") != std::string::npos || t.find("achilles") != std::string::npos) {
    mask = mask | MuscleRegionMask::LowerLeg;
  }
  return (mask == MuscleRegionMask::None) ? MuscleRegionMask::All : mask;
}

MuscleActivationPreset parse_muscle_activation_preset(std::string_view token) noexcept {
  const std::string t = muscle_detail::to_lower_ascii(token);
  if (t == "bicep" || t == "bicep_flex" || t == "bicep_curl" || t == "curl") return MuscleActivationPreset::BicepCurlFlex;
  if (t == "jaw" || t == "jaw_clench" || t == "bite" || t == "clench") return MuscleActivationPreset::JawClenchBite;
  if (t == "athletic" || t == "flex" || t == "full_flex") return MuscleActivationPreset::AthleticFullFlex;
  if (t == "run" || t == "running" || t == "stride" || t == "sprint") return MuscleActivationPreset::RunningStride;
  if (t == "fatigue" || t == "fatigued" || t == "strain") return MuscleActivationPreset::FatiguedStrain;
  return MuscleActivationPreset::Relaxed;
}
}  // namespace bs::anatomy
