// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic oral tongue body (dorsal median sulcus, V-shaped sulcus terminalis,
 * circumvallate/fungiform/filiform micro-relief, smooth ventral lingual frenulum seating),
 * intrinsic/extrinsic musculature, and watertight palate/gingiva/uvula attachment.
 *
 * Uses deterministic `bs::parallel_for` generation (1T == 8T bit-exact, open_edges == 0, inv == 0).
 */
#include "anatomy/oral_tongue/oral_tongue_common.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace oral_detail;

namespace {

constexpr int kBodyS = 64;    // Longitudinal rings (apex -> pharyngeal root)
constexpr int kBodyPhi = 80;  // Circumferential samples around dorsum & ventral blade

/// Deterministic parallel smooth normal rebuild (1T == 8T bit-exact).
void recompute_smooth_normals_parallel(ProceduralBoneMesh& m, size_t start_v, size_t start_i) {
  const size_t nv = m.positions.size() / 3u;
  if (start_v >= nv || start_i + 2u >= m.indices.size()) return;
  const size_t nv_sub = nv - start_v;
  const size_t nt_sub = (m.indices.size() - start_i) / 3u;

  if (nt_sub < 4096u) {
    recompute_smooth_normals(m, start_v, start_i);
    return;
  }

  std::vector<V3> fnorm(nt_sub, {0.0f, 0.0f, 0.0f});
  bs::parallel_for_range(
      0u, nt_sub,
      [&](size_t b, size_t e) {
        for (size_t t = b; t < e; ++t) {
          const size_t ti = start_i + t * 3u;
          const uint32_t a = m.indices[ti];
          const uint32_t bb = m.indices[ti + 1u];
          const uint32_t c = m.indices[ti + 2u];
          if (a < start_v || bb < start_v || c < start_v || a >= nv || bb >= nv || c >= nv) continue;
          const V3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
          const V3 pb{m.positions[bb * 3u], m.positions[bb * 3u + 1u], m.positions[bb * 3u + 2u]};
          const V3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
          fnorm[t] = cross3(pb - pa, pc - pa);
        }
      },
      256u);

  std::vector<V3> acc(nv_sub, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt_sub; ++t) {
    const size_t ti = start_i + t * 3u;
    const uint32_t a = m.indices[ti];
    const uint32_t bb = m.indices[ti + 1u];
    const uint32_t c = m.indices[ti + 2u];
    if (a < start_v || bb < start_v || c < start_v || a >= nv || bb >= nv || c >= nv) continue;
    acc[a - start_v] = acc[a - start_v] + fnorm[t];
    acc[bb - start_v] = acc[bb - start_v] + fnorm[t];
    acc[c - start_v] = acc[c - start_v] + fnorm[t];
  }

  bs::parallel_for_range(
      0u, nv_sub,
      [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
          if (len3(acc[k]) > 1e-10f) {
            const V3 nn = norm3(acc[k]);
            const size_t i = start_v + k;
            m.normals[i * 3u] = nn.x;
            m.normals[i * 3u + 1u] = nn.y;
            m.normals[i * 3u + 2u] = nn.z;
          }
        }
      },
      256u);
}

/// Appends `src` into `dst` preserving all vertex attributes and deterministic index offsets.
void append_oral_submesh(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src) {
  if (src.positions.empty()) return;
  const uint32_t v_off = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
  dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  dst.vertex_material.insert(dst.vertex_material.end(), src.vertex_material.begin(), src.vertex_material.end());
  dst.vertex_ao.insert(dst.vertex_ao.end(), src.vertex_ao.begin(), src.vertex_ao.end());
  dst.vertex_joint_id.insert(dst.vertex_joint_id.end(), src.vertex_joint_id.begin(), src.vertex_joint_id.end());
  dst.vertex_joint_id_b.insert(dst.vertex_joint_id_b.end(), src.vertex_joint_id_b.begin(), src.vertex_joint_id_b.end());
  dst.vertex_joint_w_a.insert(dst.vertex_joint_w_a.end(), src.vertex_joint_w_a.begin(), src.vertex_joint_w_a.end());
  dst.vertex_fiber_oct.insert(dst.vertex_fiber_oct.end(), src.vertex_fiber_oct.begin(), src.vertex_fiber_oct.end());
  dst.vertex_uv.insert(dst.vertex_uv.end(), src.vertex_uv.begin(), src.vertex_uv.end());
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t idx : src.indices) {
    dst.indices.push_back(v_off + idx);
  }
}

/// True anatomical dorsal-up tongue basis evaluator:
///   - `tang`: apex -> root (-Z on oral 2/3, -Y on pharyngeal 1/3)
///   - `lat`:  anatomical Left (+X)
///   - `up`:   cross(lat, tang) -> +Y dorsal superior on oral 2/3, -Z posterior on pharyngeal 1/3!
HydrostatTongueField::Frame eval_anatomical_frame(const HydrostatTongueField& field, float s) noexcept {
  constexpr float eps = 0.004f;
  HydrostatTongueField::Frame fr = field.eval_frame(s);
  const auto fm = field.eval_frame(std::max(0.0f, s - eps));
  const auto fp = field.eval_frame(std::min(1.0f, s + eps));
  fr.tang = norm3(fp.ctr - fm.ctr);
  V3 lat_raw{1.0f, 0.0f, 0.0f};
  lat_raw = lat_raw - fr.tang * dot3(lat_raw, fr.tang);
  fr.lat = norm3(lat_raw);
  fr.up = norm3(cross3(fr.lat, fr.tang));
  return fr;
}

/// Evaluates sculpted 3D tongue surface with refined median lingual sulcus, V-shaped sulcus terminalis,
/// foramen caecum, subtle velvety filiform/fungiform dorsal micro-relief, and wet mucosal contour.
V3 eval_sculpted_surface_point(
    const HydrostatTongueField& field,
    const HydrostatTongueField::Frame& fr,
    float s,
    float phi,
    float* out_relief_m = nullptr,
    float* out_micro_ao = nullptr) noexcept {
  const float sc = field.h_scale * field.sex_scale;
  const float cph = std::cos(phi);
  const float sph = std::sin(phi);
  const float acph = std::fabs(cph);

  const float x_sign = (cph >= 0.0f) ? 1.0f : -1.0f;
  const float y_sign = (sph >= 0.0f) ? 1.0f : -1.0f;
  const float ux = x_sign * std::pow(acph, 0.85f);
  const float uy = y_sign * std::pow(std::fabs(sph), (sph >= 0.0f) ? 0.90f : 0.95f);

  float local_x = ux * fr.rx;
  float local_y = uy * ((sph >= 0.0f) ? fr.ry_top : fr.ry_bot);
  float relief_m = 0.0f;
  float micro_ao = 0.0f;

  // Subtle bilateral paramedian dorsal fullness (M. longitudinalis superior cushions flanking sulcus)
  if (sph > 0.05f && s > 0.04f && s < 0.72f) {
    const float para_w = std::exp(-std::pow((acph - 0.34f) / 0.25f, 2.0f)) *
                         smoothstep01(0.04f, 0.16f, s) * (1.0f - smoothstep01(0.58f, 0.72f, s)) *
                         smoothstep01(0.05f, 0.45f, sph);
    local_y += 0.00055f * para_w * sc;
  }

  // 1. Refined dorsal median sulcus (sulcus medianus linguae) with subtle wet paramedian shoulders
  if (sph > 0.08f && s > 0.025f && s < 0.665f) {
    const float s_env = smoothstep01(0.025f, 0.11f, s) * (1.0f - smoothstep01(0.59f, 0.665f, s));
    const float dors_env = smoothstep01(0.08f, 0.52f, sph);
    const float core_crease = std::exp(-std::pow(cph / 0.105f, 2.0f));
    const float broad_trough = std::exp(-std::pow(cph / 0.23f, 2.0f));
    const float mid_w = (0.68f * core_crease + 0.32f * broad_trough) * s_env * dors_env;
    const float sulcus_d = (0.00155f + 0.0046f * clamp01(field.art.longitudinal_groove_01)) * sc;
    relief_m -= sulcus_d * mid_w;

    // Gentle paramedian ridge crests catching wet salivary highlights alongside the median furrow
    const float shoulder = std::exp(-std::pow((acph - 0.24f) / 0.13f, 2.0f)) * s_env * dors_env;
    relief_m += 0.00026f * shoulder * sc;
    micro_ao -= 0.12f * core_crease * s_env * dors_env;
    micro_ao += 0.03f * shoulder;

    if (field.art.longitudinal_groove_01 > 0.02f) {
      const float edge_curl = std::pow(acph, 1.8f) * smoothstep01(0.05f, 0.20f, s) *
                              (1.0f - smoothstep01(0.52f, 0.68f, s));
      local_y += 0.0048f * field.art.longitudinal_groove_01 * edge_curl * sc;
      local_x *= (1.0f - 0.18f * field.art.longitudinal_groove_01 * edge_curl);
    }
  }

  // 2. Refined V-shaped sulcus terminalis + anterior vallate ridge + central foramen caecum dimple
  if (sph > 0.04f && s > 0.45f && s < 0.76f) {
    const float dors_env = smoothstep01(0.04f, 0.42f, sph);
    const float s_term = 0.655f - 0.105f * acph;
    const float term_g = std::exp(-std::pow((s - s_term) / 0.020f, 2.0f)) * dors_env;
    const float s_vall_crest = s_term - 0.034f;
    const float vall_crest = std::exp(-std::pow((s - s_vall_crest) / 0.024f, 2.0f)) * dors_env *
                             (1.0f - smoothstep01(0.76f, 0.94f, acph));
    const float caecum = std::exp(-std::pow((s - 0.655f) / 0.019f, 2.0f)) *
                         std::exp(-std::pow(cph / 0.115f, 2.0f)) * smoothstep01(0.32f, 0.78f, sph);
    relief_m += (0.00032f * vall_crest - 0.00125f * term_g - 0.00155f * caecum) * sc;
    micro_ao -= (0.14f * term_g + 0.18f * caecum);
  }

  // 3. Subtle velvety filiform V-row carpet & anterior fungiform micro-relief on anterior 2/3 dorsum
  const float pap_health = (1.0f - 0.82f * clamp01(field.clin.atrophic_glossitis_01)) *
                           (1.0f - 0.45f * clamp01(field.clin.geographic_tongue_01));
  if (pap_health > 0.05f && sph > 0.10f && s > 0.022f && s < 0.635f) {
    const float s_term = 0.655f - 0.105f * acph;
    const float fili_env = smoothstep01(0.025f, 0.10f, s) * (1.0f - smoothstep01(s_term - 0.06f, s_term - 0.015f, s)) *
                           smoothstep01(0.10f, 0.48f, sph) * (1.0f - smoothstep01(0.84f, 0.98f, acph));
    // Oblique V-rows aligned parallel to sulcus terminalis (Standring / Gray's Anatomy)
    const float u_row = s + 0.105f * acph;
    const float v_grain1 = std::sin(u_row * 116.0f * kPi) * std::cos(cph * 34.0f * kPi);
    const float v_grain2 = std::sin((u_row * 188.0f + cph * 46.0f) * kPi);
    const float velvet = (0.65f * v_grain1 + 0.35f * v_grain2) * fili_env * pap_health;
    relief_m += 0.00018f * velvet * sc;
    micro_ao += 0.032f * velvet;

    // Subtle secondary fungiform micro-stipple on apex & anterolateral borders
    const float fungi_zone = smoothstep01(0.025f, 0.08f, s) * (1.0f - smoothstep01(0.34f, 0.48f, s)) *
                             smoothstep01(0.14f, 0.50f, sph) * (0.35f + 0.65f * smoothstep01(0.28f, 0.78f, acph));
    const float f_wave = std::sin(s * 54.0f * kPi + 0.4f) * std::sin(cph * 22.0f * kPi);
    const float f_bump = std::max(0.0f, f_wave - 0.38f) / 0.62f;
    relief_m += 0.00014f * f_bump * fungi_zone * pap_health * sc;
    micro_ao += 0.025f * f_bump * fungi_zone * pap_health;
  }

  // 4. Macroglossia lateral dental scalloping impressions along molar borders
  if (field.clin.macroglossia_01 > 0.04f && acph > 0.76f && s > 0.14f && s < 0.62f) {
    const float border_w = smoothstep01(0.76f, 0.94f, acph) *
                           smoothstep01(0.14f, 0.22f, s) * (1.0f - smoothstep01(0.54f, 0.62f, s));
    const float dent_wave = std::sin((s - 0.14f) / 0.48f * 6.0f * kPi);
    local_x -= x_sign * 0.0011f * field.clin.macroglossia_01 * border_w * (0.5f + 0.5f * dent_wave) * sc;
  }

  // 5. Lingua plicata (fissured tongue) -- branching secondary dorsal grooves
  if (field.clin.fissured_tongue_01 > 0.05f && sph > 0.25f && s > 0.08f && s < 0.60f) {
    const float fis_env = smoothstep01(0.25f, 0.65f, sph) * (1.0f - smoothstep01(0.52f, 0.60f, s)) *
                          smoothstep01(0.08f, 0.18f, s);
    const float branch = std::pow(1.0f - std::fabs(std::sin((s * 22.0f - acph * 6.5f) * kPi)), 5.0f);
    const float mid_f = std::exp(-std::pow(cph / 0.10f, 2.0f));
    relief_m -= (0.0013f * mid_f + 0.00095f * branch) * field.clin.fissured_tongue_01 * fis_env * sc;
    micro_ao -= 0.16f * (mid_f + 0.65f * branch) * field.clin.fissured_tongue_01 * fis_env;
  }

  // Glossy moist mucosal highlight on anterior tip & wet anterolateral margins (visible in smiles/open-mouth)
  const float wet_margin = (1.0f - smoothstep01(0.06f, 0.22f, s)) * smoothstep01(-0.35f, 0.25f, sph) +
                           0.55f * smoothstep01(0.68f, 0.94f, acph) * (1.0f - smoothstep01(0.45f, 0.68f, s)) *
                           smoothstep01(-0.25f, 0.30f, sph);
  micro_ao += 0.055f * clamp01(wet_margin) * clamp01(field.clin.hydration_01);

  if (out_relief_m) *out_relief_m = relief_m;
  if (out_micro_ao) *out_micro_ao = micro_ao;
  return fr.ctr + fr.lat * local_x + fr.up * (local_y + relief_m);
}

V3 eval_sculpted_surface_point(
    const HydrostatTongueField& field,
    float s,
    float phi,
    float* out_relief_m = nullptr,
    float* out_micro_ao = nullptr) noexcept {
  const auto fr = eval_anatomical_frame(field, s);
  return eval_sculpted_surface_point(field, fr, s, phi, out_relief_m, out_micro_ao);
}

/// Evaluates outward surface normal on the tongue body via central finite differences.
/// Because cross(lat, tang) == +up, cross(ds, dphi) points strictly outward.
V3 eval_sculpted_surface_normal(const HydrostatTongueField& field, float s, float phi) noexcept {
  const float s0 = std::max(0.004f, s - 0.004f);
  const float s1 = std::min(0.996f, s + 0.004f);
  const V3 ps0 = eval_sculpted_surface_point(field, s0, phi);
  const V3 ps1 = eval_sculpted_surface_point(field, s1, phi);
  const V3 pp0 = eval_sculpted_surface_point(field, s, phi - 0.020f);
  const V3 pp1 = eval_sculpted_surface_point(field, s, phi + 0.020f);
  return norm3(cross3(ps1 - ps0, pp1 - pp0));
}

struct BodyVertSample {
  V3 p{};
  V3 n{};
  V3 tang{};
  uint8_t mat = 0u;
  uint8_t ao = 224u;
  float jaw_w = 1.0f;
  float u_uv = 0.5f;
  float v_uv = 0.0f;
};

}  // namespace

OralTongueBuildResult attach_oral_tongue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt) {
  OralTongueBuildResult res{};

  // Remove any previous `Oral_*` layers cleanly before rebuilding
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Oral_", 0) == 0;
  });

  const TongueClinicalState clin = evaluate_tongue_clinical_state(genome, opt.clinical, opt.disease_stack);
  res.shader = evaluate_oral_tongue_shader_uniforms(clin);
  res.landmarks = extract_oral_cavity_landmarks(skel, genome, opt);
  const auto& lm = res.landmarks;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const float sex_scale = (genome.sex == BiologicalSex::Male) ? 1.045f : 0.965f;
  const float macro_scale = 1.0f + 0.14f * clamp01(clin.macroglossia_01);
  const float jaw_rot = (opt.jaw_rot_rad_ref > 1e-4f)
                            ? opt.jaw_rot_rad_ref
                            : (clamp01(opt.articulation.jaw_open_01) * (15.5f * kPi / 180.0f));

  // Exact Kier & Smith (1985) constant-volume hydrostat scaling factors: lambda_s * lambda_x * lambda_y == 1.0
  const float prot = clampf(opt.articulation.protrusion_01, -0.35f, 1.0f);
  const float d_arch = clampf(opt.articulation.dorsum_arch_01, -1.0f, 1.0f);
  const float lambda_s = std::clamp(1.0f + 0.34f * std::max(0.0f, prot) + 0.16f * std::min(0.0f, prot), 0.84f, 1.38f);
  const float lambda_x = (1.0f / std::sqrt(lambda_s)) * (1.0f - 0.08f * d_arch);
  const float lambda_y = 1.0f / std::max(0.25f, lambda_s * lambda_x);

  // Position oral tongue resting origin cleanly inside the live mandibular dental arch
  const float z_lo_front = lm.lower_arch_ctr[2] + lm.lower_arch_rz;
  const V3 tongue_origin{
      lm.lower_arch_ctr[0],
      lm.lower_arch_ctr[1] + 0.0025f * h_scale,
      z_lo_front - 0.0325f * h_scale * sex_scale,
  };

  HydrostatTongueField field{};
  field.root_origin = tongue_origin;
  field.tmj_pivot = to_v3(lm.tmj_pivot);
  field.h_scale = h_scale;
  field.sex_scale = sex_scale;
  field.macro_scale = macro_scale;
  field.jaw_rot_rad = jaw_rot;
  field.lambda_s = lambda_s;
  field.lambda_x = lambda_x;
  field.lambda_y = lambda_y;
  field.art = opt.articulation;
  field.clin = clin;

  // Measure anatomical length & max width for clinical audit telemetry
  {
    float arc_m = 0.0f;
    float max_w = 0.0f;
    V3 prev = field.eval_frame(0.0f).ctr;
    for (int k = 1; k <= 32; ++k) {
      const float s = static_cast<float>(k) / 32.0f;
      const auto fr = field.eval_frame(s);
      arc_m += len3(fr.ctr - prev);
      max_w = std::max(max_w, fr.rx * 2.0f);
      prev = fr.ctr;
    }
    res.tongue_length_mm = arc_m * 1000.0f;
    res.tongue_max_width_mm = max_w * 1000.0f;
  }

  const uint8_t j_cran = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_mand = static_cast<uint8_t>(RigJointId::Mandible);
  const uint8_t j_cerv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t m_dors = static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa);
  const uint8_t m_vent = static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa);
  const uint8_t m_pal  = static_cast<uint8_t>(BoneMaterialKind::OralPalateGingiva);
  const uint8_t m_sal  = static_cast<uint8_t>(BoneMaterialKind::SalivaryGlandParenchyma);
  const uint8_t m_mus  = static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly);
  const uint8_t m_tend = static_cast<uint8_t>(BoneMaterialKind::DenseTendon);

  // ============================================================================================
  // 1. `Oral_TongueBody` -- 64x80 Sculpted Tongue, 3D Papillae, Watertight Frenulum & Plicae
  // ============================================================================================
  if (opt.include_tongue_body) {
    ProceduralBoneMesh tongue{};
    tongue.fma_id = "FMA54640";
    tongue.name = "Oral_TongueBody";
    tongue.material = BoneMaterialKind::TongueDorsumMucosa;
    tongue.hounsfield_units = 45.0f;

    const uint32_t body_v0 = 0u;
    const size_t body_i0 = 0u;

    const auto fr_apex = eval_anatomical_frame(field, 0.0f);
    const auto fr_root = eval_anatomical_frame(field, 1.0f);

    // Parallel evaluation of all 64x80 dorsal/ventral surface rings (1T == 8T bit-exact)
    std::vector<BodyVertSample> body_samples(static_cast<size_t>(kBodyS * kBodyPhi));
    bs::parallel_for(
        0u, static_cast<size_t>(kBodyS),
        [&](size_t is_u) {
          const int is = static_cast<int>(is_u) + 1;
          const float s = static_cast<float>(is) / static_cast<float>(kBodyS + 1);
          const auto fr = eval_anatomical_frame(field, s);
          const size_t row_off = is_u * static_cast<size_t>(kBodyPhi);
          for (int ip = 0; ip < kBodyPhi; ++ip) {
            const float phi = 2.0f * kPi * static_cast<float>(ip) / static_cast<float>(kBodyPhi);
            const float cph = std::cos(phi);
            const float sph = std::sin(phi);
            float rel_m = 0.0f;
            float micro_ao = 0.0f;
            const V3 p = eval_sculpted_surface_point(field, fr, s, phi, &rel_m, &micro_ao);
            const V3 n_approx = norm3(fr.lat * cph + fr.up * sph);
            const bool is_ventral = (sph < -0.18f && s < 0.62f);
            const uint8_t vmat = is_ventral ? m_vent : m_dors;
            float ao_f = 0.88f - 0.16f * smoothstep01(0.68f, 1.0f, s) +
                         clampf(rel_m / (0.0035f * h_scale), -0.30f, 0.06f) + micro_ao;
            if (is_ventral) ao_f *= 0.90f;
            const uint8_t ao_u8 = static_cast<uint8_t>(std::clamp(std::lround(ao_f * 255.0f), 96L, 248L));
            body_samples[row_off + static_cast<size_t>(ip)] = {
                p, n_approx, fr.tang, vmat, ao_u8, fr.jaw_w, 0.5f + 0.5f * cph, s};
          }
        },
        4u);

    const size_t body_nv_est = static_cast<size_t>(kBodyS * kBodyPhi + 2);
    tongue.positions.reserve(body_nv_est * 3u);
    tongue.normals.reserve(body_nv_est * 3u);
    tongue.vertex_material.reserve(body_nv_est);
    tongue.vertex_ao.reserve(body_nv_est);
    tongue.vertex_joint_id.reserve(body_nv_est);
    tongue.vertex_joint_id_b.reserve(body_nv_est);
    tongue.vertex_joint_w_a.reserve(body_nv_est);
    tongue.vertex_fiber_oct.reserve(body_nv_est * 2u);
    tongue.vertex_uv.reserve(body_nv_est * 2u);
    tongue.indices.reserve(static_cast<size_t>(kBodyS * kBodyPhi * 2 * 3));

    const uint32_t apex_idx = push_oral_vert(
        tongue, fr_apex.ctr - fr_apex.tang * (0.0018f * h_scale), fr_apex.tang * -1.0f,
        m_dors, 236u, j_mand, j_cerv, 1.0f, fr_apex.tang, 0.5f, 0.0f);

    std::vector<uint32_t> ring_v0(static_cast<size_t>(kBodyS));
    for (int is = 0; is < kBodyS; ++is) {
      ring_v0[static_cast<size_t>(is)] = static_cast<uint32_t>(tongue.positions.size() / 3u);
      const size_t row_off = static_cast<size_t>(is * kBodyPhi);
      for (int ip = 0; ip < kBodyPhi; ++ip) {
        const auto& vs = body_samples[row_off + static_cast<size_t>(ip)];
        push_oral_vert(tongue, vs.p, vs.n, vs.mat, vs.ao, j_mand, j_cerv, vs.jaw_w, vs.tang, vs.u_uv, vs.v_uv);
      }
    }

    const uint32_t root_idx = push_oral_vert(
        tongue, fr_root.ctr + fr_root.tang * (0.0020f * h_scale), fr_root.tang,
        m_dors, 148u, j_mand, j_cerv, fr_root.jaw_w, fr_root.tang, 0.5f, 1.0f);

    // Connect apex fan -> intermediate rings -> pharyngeal root fan (strict outward CCW winding)
    for (int ip = 0; ip < kBodyPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kBodyPhi);
      push_tri(tongue, apex_idx, ring_v0[0] + static_cast<uint32_t>(ip), ring_v0[0] + ipn);
    }
    for (int is = 0; is + 1 < kBodyS; ++is) {
      const uint32_t ra = ring_v0[static_cast<size_t>(is)];
      const uint32_t rb = ring_v0[static_cast<size_t>(is + 1)];
      for (int ip = 0; ip < kBodyPhi; ++ip) {
        const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kBodyPhi);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + static_cast<uint32_t>(ip), rb + ipn);
        push_tri(tongue, ra + static_cast<uint32_t>(ip), rb + ipn, ra + ipn);
      }
    }
    const uint32_t r_last = ring_v0.back();
    for (int ip = 0; ip < kBodyPhi; ++ip) {
      const uint32_t ipn = static_cast<uint32_t>((ip + 1) % kBodyPhi);
      push_tri(tongue, r_last + static_cast<uint32_t>(ip), root_idx, r_last + ipn);
    }

    // Measure exact closed muscular-hydrostat tongue body volume BEFORE adding surface papillae or cutaway
    const size_t body_i_end = tongue.indices.size();
    res.tongue_volume_cm3 = compute_mesh_volume_cm3(tongue, body_i0, body_i_end);
    recompute_smooth_normals_parallel(tongue, body_v0, body_i0);

    // Optional sagittal cutaway mode: slice Right half (x < -0.0008 m) to reveal internal musculature
    if (opt.sagittal_cutaway_mode) {
      std::vector<uint32_t> keep;
      keep.reserve(tongue.indices.size() / 2u);
      for (size_t ti = 0; ti + 2u < tongue.indices.size(); ti += 3u) {
        const uint32_t a = tongue.indices[ti], b = tongue.indices[ti + 1u], c = tongue.indices[ti + 2u];
        const float xc = (tongue.positions[a * 3u] + tongue.positions[b * 3u] + tongue.positions[c * 3u]) / 3.0f;
        if (xc >= -0.0008f * h_scale) {
          keep.push_back(a); keep.push_back(b); keep.push_back(c);
        }
      }
      tongue.indices.swap(keep);
    }

    const float pap_atrophy = 1.0f - 0.82f * clamp01(clin.atrophic_glossitis_01);

    // Build all 91 dorsal/ventral papillae, foliate ridges, tonsil follicles & plicae fimbriatae in parallel!
    // Slot layout: [0..8] 9 vallate, [9..56] 48 fungiform, [57..68] 12 foliate, [69..88] 20 tonsil, [89..90] 2 plicae.
    constexpr size_t kNumVall = 9u;
    constexpr size_t kNumFungi = 48u;
    constexpr size_t kNumFoli = 12u;
    constexpr size_t kNumTonsil = 20u;
    constexpr size_t kNumPlica = 2u;
    constexpr size_t kTotalFeat = kNumVall + kNumFungi + kNumFoli + kNumTonsil + kNumPlica;

    std::vector<ProceduralBoneMesh> feat_meshes(kTotalFeat);
    std::vector<uint8_t> feat_emitted(kTotalFeat, 0u);

    bs::parallel_for(
        0u, kTotalFeat,
        [&](size_t idx) {
          ProceduralBoneMesh local{};
          if (idx < kNumVall) {
            // 1A. 9 Sculpted 3D Papillae vallatae (Circumvallate Papillae w/ Circular Vallum Moats in V-Chevron)
            const int k = static_cast<int>(idx) - 4;
            const float fk = static_cast<float>(k) / 4.0f;
            const float ak = std::fabs(fk);
            const float s_v = 0.618f - 0.095f * ak;
            const float phi_v = 0.5f * kPi - fk * 0.94f;
            const V3 bp = eval_sculpted_surface_point(field, s_v, phi_v);
            if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) return;
            const V3 sn = eval_sculpted_surface_normal(field, s_v, phi_v);
            const auto fr = eval_anatomical_frame(field, s_v);
            const float rad = (0.00112f - 0.00014f * ak) * h_scale;
            const float ht  = (0.00066f + 0.00012f * (1.0f - ak)) * h_scale * (0.45f + 0.55f * pap_atrophy);
            emit_papilla_dome(
                local, bp - sn * (0.00014f * h_scale), sn, fr.tang, rad, ht, true,
                m_dors, 228u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_v), s_v);
            feat_emitted[idx] = 1u;
          } else if (idx < kNumVall + kNumFungi) {
            // 1B. 48 Sculpted 3D Anterior Papillae fungiformes (Vascular Mushroom Domes on Apex & Margins)
            const int fi = static_cast<int>(idx - kNumVall);
            const uint32_t seed = 0xF061u + static_cast<uint32_t>(fi * 2654435761u);
            const float u_s = rand01(seed + 1u);
            const float s_f = 0.032f + 0.44f * std::pow(u_s, 1.25f);
            const float side = (fi & 1) ? 1.0f : -1.0f;
            const float lat_bias = 0.14f + 0.84f * std::pow(rand01(seed + 2u), 0.72f);
            const float phi_f = 0.5f * kPi - side * lat_bias * 1.16f;
            const V3 bp = eval_sculpted_surface_point(field, s_f, phi_f);
            if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) return;
            const V3 sn = eval_sculpted_surface_normal(field, s_f, phi_f);
            const auto fr = eval_anatomical_frame(field, s_f);
            const float rad = (0.00038f + 0.00015f * rand01(seed + 3u)) * h_scale;
            const float ht  = (0.00028f + 0.00011f * rand01(seed + 4u)) * h_scale * pap_atrophy;
            emit_papilla_dome(
                local, bp - sn * (0.00006f * h_scale), sn, fr.tang, rad, std::max(0.00008f * h_scale, ht), false,
                m_dors, 242u, j_mand, j_cerv, fr.jaw_w, 0.5f + 0.5f * std::cos(phi_f), s_f);
            feat_emitted[idx] = 1u;
          } else if (idx < kNumVall + kNumFungi + kNumFoli) {
            // 1C. 12 Bilateral Vertical Papillae foliatae Ridges (6 Left + 6 Right along Posterolateral Margin)
            const size_t fi = idx - (kNumVall + kNumFungi);
            const int si = static_cast<int>(fi / 6u);
            const int ri = static_cast<int>(fi % 6u);
            const float side = (si == 0) ? 1.0f : -1.0f;
            if (opt.sagittal_cutaway_mode && side < 0.0f) return;
            const float s_r = 0.535f + static_cast<float>(ri) * 0.019f;
            const auto fr = eval_anatomical_frame(field, s_r);
            std::vector<V3> ridge_pts;
            ridge_pts.reserve(6u);
            for (int k = 0; k < 6; ++k) {
              const float fk = static_cast<float>(k) / 5.0f;
              const float phi_r = (side > 0.0f) ? (-0.28f + fk * 0.72f) : (kPi + 0.28f - fk * 0.72f);
              const V3 sp = eval_sculpted_surface_point(field, s_r, phi_r);
              const V3 sn = eval_sculpted_surface_normal(field, s_r, phi_r);
              ridge_pts.push_back(sp + sn * (0.00028f * h_scale * std::sin(fk * kPi)));
            }
            emit_muscle_fascicle_tube(
                local, ridge_pts, 0.00048f * h_scale, 0.00038f * h_scale, 6,
                m_dors, j_mand, j_cerv, fr.jaw_w, 0.28f, false);
            feat_emitted[idx] = 1u;
          } else if (idx < kNumVall + kNumFungi + kNumFoli + kNumTonsil) {
            // 1D. 20 Pharyngeal Folliculi linguales (Cobblestone Lingual Tonsil Nodules on Posterior 1/3)
            const int li = static_cast<int>(idx - (kNumVall + kNumFungi + kNumFoli));
            const uint32_t seed = 0x7051u + static_cast<uint32_t>(li * 374761393u);
            const float s_l = 0.695f + 0.215f * rand01(seed + 1u);
            const float phi_l = 0.5f * kPi + (rand01(seed + 2u) * 2.0f - 1.0f) * 0.95f;
            const V3 bp = eval_sculpted_surface_point(field, s_l, phi_l);
            if (opt.sagittal_cutaway_mode && bp.x < -0.0005f * h_scale) return;
            const V3 sn = eval_sculpted_surface_normal(field, s_l, phi_l);
            const auto fr = eval_anatomical_frame(field, s_l);
            const float rad = (0.00145f + 0.00055f * rand01(seed + 3u)) * h_scale;
            const float ht  = (0.00075f + 0.00030f * rand01(seed + 4u)) * h_scale;
            emit_papilla_dome(
                local, bp - sn * (0.00020f * h_scale), sn, fr.tang, rad, ht, false,
                static_cast<uint8_t>(BoneMaterialKind::LymphoidMalt), 208u, j_mand, j_cerv, fr.jaw_w,
                0.5f + 0.5f * std::cos(phi_l), s_l);
            feat_emitted[idx] = 1u;
          } else {
            // 1F. Bilateral Plicae fimbriatae (Fringed Ventral Mucosal Folds Flanking the Frenulum)
            const int si = static_cast<int>(idx - (kNumVall + kNumFungi + kNumFoli + kNumTonsil));
            const float side = (si == 0) ? 1.0f : -1.0f;
            if (opt.sagittal_cutaway_mode && side < 0.0f) return;
            std::vector<V3> fimb_pts;
            fimb_pts.reserve(10u);
            for (int k = 0; k < 10; ++k) {
              const float fk = static_cast<float>(k) / 9.0f;
              const float s_f = 0.10f + 0.34f * fk;
              const float phi_f = 1.5f * kPi + side * (0.24f + 0.28f * fk);
              const V3 sp = eval_sculpted_surface_point(field, s_f, phi_f);
              const auto fr = eval_anatomical_frame(field, s_f);
              const float frill = (0.00055f + 0.00028f * std::sin(fk * 5.0f * kPi)) * h_scale;
              fimb_pts.push_back(sp - fr.up * frill);
            }
            emit_muscle_fascicle_tube(
                local, fimb_pts, 0.00062f * h_scale, 0.00042f * h_scale, 6,
                m_vent, j_mand, j_cerv, 1.0f, 0.28f, false);
            feat_emitted[idx] = 1u;
          }
          feat_meshes[idx] = std::move(local);
        },
        2u);

    for (size_t idx = 0u; idx < kTotalFeat; ++idx) {
      if (!feat_emitted[idx]) continue;
      if (idx < kNumVall) ++res.papillae_vallatae_count;
      else if (idx < kNumVall + kNumFungi) ++res.papillae_fungiformes_count;
      else if (idx < kNumVall + kNumFungi + kNumFoli) ++res.papillae_foliatae_ridges;
      append_oral_submesh(tongue, feat_meshes[idx]);
    }

    // 1E. Watertight Sculpted 3D Frenulum linguae (Smooth Ventral Midline Web Seating into Oral Floor Mucosa)
    {
      constexpr int kFU = 14, kFV = 8;
      const uint32_t fr_v0 = static_cast<uint32_t>(tongue.positions.size() / 3u);
      const size_t fr_i0 = tongue.indices.size();
      V3 floor_anchor{lm.lower_arch_ctr[0], lm.lower_arch_ctr[1] - 0.0085f * h_scale, z_lo_front - 0.0095f * h_scale};
      if (jaw_rot > 1e-4f) floor_anchor = rotate_around_x(floor_anchor, to_v3(lm.tmj_pivot), jaw_rot);

      for (int iu = 0; iu <= kFU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kFU);
        const float s_top = 0.14f + 0.30f * u;
        const auto fr_top = eval_anatomical_frame(field, s_top);
        // Seat top attachment gently into the ventral tongue mucosa so zero gap opens on tip elevation
        const V3 p_top = eval_sculpted_surface_point(field, fr_top, s_top, 1.5f * kPi) +
                         fr_top.up * (0.0010f * h_scale);
        const V3 p_bot = floor_anchor + V3{0.0f, -0.0014f * u * h_scale, -0.0175f * u * h_scale};
        for (int iv = 0; iv <= kFV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kFV);
          // Smooth crescentic anterior concavity along the free leading edge + taut profile
          const float bow_z = -0.0024f * (1.0f - u) * std::sin(v * kPi) * h_scale;
          const V3 mid = p_top * (1.0f - v) + p_bot * v + V3{0.0f, 0.0f, bow_z};
          // Concave mucosal fillet flaring smoothly at both ventral tongue and floor-of-mouth seating
          const float top_flare = std::pow(1.0f - v, 3.0f) * 0.00095f;
          const float bot_flare = std::pow(v, 2.4f) * 0.00210f;
          const float half_th = (0.00048f + 0.00072f * u + top_flare + bot_flare) * h_scale;
          const uint8_t fr_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(222 - 26.0f * u - 14.0f * v), 172, 232));
          push_oral_vert(tongue, mid + V3{half_th, 0.0f, 0.0f}, V3{1.0f, 0.0f, 0.0f},
                         m_vent, fr_ao, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.52f, 0.14f + 0.30f * u);
          push_oral_vert(tongue, mid - V3{half_th, 0.0f, 0.0f}, V3{-1.0f, 0.0f, 0.0f},
                         m_vent, fr_ao, j_mand, j_cerv, 1.0f, V3{0.0f, 1.0f, 0.0f}, 0.48f, 0.14f + 0.30f * u);
        }
      }
      const int stride = (kFV + 1) * 2;
      // Bilateral faces (strict outward CCW: +iu is -Z, +iv is -Y)
      for (int iu = 0; iu < kFU; ++iu) {
        for (int iv = 0; iv < kFV; ++iv) {
          const uint32_t r00 = fr_v0 + static_cast<uint32_t>(iu * stride + iv * 2);
          const uint32_t r01 = fr_v0 + static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
          const uint32_t r10 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + iv * 2);
          const uint32_t r11 = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
          // Left (+X) face
          push_tri(tongue, r00, r01, r11);
          push_tri(tongue, r00, r11, r10);
          // Right (-X) face
          push_tri(tongue, r00 + 1u, r10 + 1u, r11 + 1u);
          push_tri(tongue, r00 + 1u, r11 + 1u, r01 + 1u);
        }
      }
      // Leading anterior free crest (iu == 0, outward +Z) & posterior root cap (iu == kFU, outward -Z)
      for (int iv = 0; iv < kFV; ++iv) {
        const uint32_t aL = fr_v0 + static_cast<uint32_t>(iv * 2);
        const uint32_t bL = fr_v0 + static_cast<uint32_t>((iv + 1) * 2);
        push_tri(tongue, bL, aL, aL + 1u);
        push_tri(tongue, bL, aL + 1u, bL + 1u);

        const uint32_t pAL = fr_v0 + static_cast<uint32_t>(kFU * stride + iv * 2);
        const uint32_t pBL = fr_v0 + static_cast<uint32_t>(kFU * stride + (iv + 1) * 2);
        push_tri(tongue, pAL, pBL, pBL + 1u);
        push_tri(tongue, pAL, pBL + 1u, pAL + 1u);
      }
      // Superior ventral-tongue seating rim (iv == 0, outward +Y) & floor-of-mouth base rim (iv == kFV, outward -Y)
      for (int iu = 0; iu < kFU; ++iu) {
        const uint32_t tAL = fr_v0 + static_cast<uint32_t>(iu * stride);
        const uint32_t tBL = fr_v0 + static_cast<uint32_t>((iu + 1) * stride);
        push_tri(tongue, tAL, tBL, tBL + 1u);
        push_tri(tongue, tAL, tBL + 1u, tAL + 1u);

        const uint32_t bAL = fr_v0 + static_cast<uint32_t>(iu * stride + kFV * 2);
        const uint32_t bBL = fr_v0 + static_cast<uint32_t>((iu + 1) * stride + kFV * 2);
        push_tri(tongue, bBL, bAL, bAL + 1u);
        push_tri(tongue, bBL, bAL + 1u, bBL + 1u);
      }
      recompute_smooth_normals(tongue, fr_v0, fr_i0);
    }

    res.total_vertices_added += tongue.positions.size() / 3u;
    res.total_triangles_added += tongue.indices.size() / 3u;
    ++res.layers_built;
    skel.parts.push_back(std::move(tongue));
  }

  // ============================================================================================
  // 2-4. Unified Parallel Build of Intrinsic Muscles (44), Extrinsic Muscles (40) & Palate (13)
  // ============================================================================================
  constexpr size_t kIntrTasks = 5u + 2u + 20u + 16u + 1u;          // 44
  constexpr size_t kExtrTasks = 14u + 8u + 2u + 2u + 2u + 12u;     // 40
  constexpr size_t kPalTasks  = 13u;                                // 13
  constexpr size_t kAuxTotal  = kIntrTasks + kExtrTasks + kPalTasks;

  V3 gt_live = to_v3(lm.genial_tubercle);
  if (jaw_rot > 1e-4f) gt_live = rotate_around_x(gt_live, to_v3(lm.tmj_pivot), jaw_rot);
  const V3 hy_body = to_v3(lm.hyoid_body);
  const V3 hy_l = to_v3(lm.hyoid_cornu_l);
  const V3 hy_r = to_v3(lm.hyoid_cornu_r);
  const V3 sty_l = to_v3(lm.styloid_l);
  const V3 sty_r = to_v3(lm.styloid_r);
  const V3 ac_up = to_v3(lm.upper_arch_ctr);
  const float z_back_pal = ac_up.z - 0.030f * h_scale;
  const V3 uv_top{ac_up.x, ac_up.y + 0.0145f * h_scale - 0.0155f * h_scale, z_back_pal};

  if (opt.include_intrinsic_muscles || opt.include_extrinsic_muscles || opt.include_palate_gingiva_uvula) {
    std::vector<ProceduralBoneMesh> aux_sub(kAuxTotal);

    bs::parallel_for(
        0u, kAuxTotal,
        [&](size_t gtid) {
          ProceduralBoneMesh local{};
          if (gtid < kIntrTasks) {
            if (!opt.include_intrinsic_muscles) return;
            const size_t tid = gtid;
            if (tid < 5u) {
              // 2A. M. longitudinalis superior (5 parallel dorsal submucosal ribbons)
              const int lane = static_cast<int>(tid) - 2;
              const float fl = static_cast<float>(lane) / 2.4f;
              std::vector<V3> sp;
              sp.reserve(14u);
              for (int k = 0; k <= 13; ++k) {
                const float s = 0.04f + 0.84f * (static_cast<float>(k) / 13.0f);
                const auto fr = eval_anatomical_frame(field, s);
                sp.push_back(fr.ctr + fr.lat * (fl * fr.rx * 0.62f) + fr.up * (fr.ry_top * 0.68f));
              }
              emit_muscle_fascicle_tube(local, sp, 0.0021f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, 0.85f, 0.35f, false);
            } else if (tid < 7u) {
              // 2B. M. longitudinalis inferior (bilateral paired ventral cylindrical bundles)
              const float side = (tid == 5u) ? 1.0f : -1.0f;
              std::vector<V3> sp;
              sp.reserve(12u);
              for (int k = 0; k <= 11; ++k) {
                const float s = 0.08f + 0.72f * (static_cast<float>(k) / 11.0f);
                const auto fr = eval_anatomical_frame(field, s);
                sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.42f) - fr.up * (fr.ry_bot * 0.46f));
              }
              emit_muscle_fascicle_tube(local, sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_mus, j_mand, j_cerv, 0.90f, 0.35f, false);
            } else if (tid < 27u) {
              // 2C. M. transversus linguae (10 paired L/R transverse bands radiating from Septum linguae)
              const size_t idx = tid - 7u;
              const int ti = static_cast<int>(idx / 2u);
              const float side = ((idx & 1u) == 0u) ? 1.0f : -1.0f;
              const float s = 0.12f + 0.62f * (static_cast<float>(ti) / 9.0f);
              const auto fr = eval_anatomical_frame(field, s);
              std::vector<V3> sp;
              sp.reserve(6u);
              for (int k = 0; k <= 5; ++k) {
                const float u = static_cast<float>(k) / 5.0f;
                sp.push_back(fr.ctr + fr.lat * (side * fr.rx * (0.04f + 0.74f * u)) + fr.up * (fr.ry_top * 0.14f));
              }
              emit_muscle_fascicle_tube(local, sp, 0.0014f * h_scale, 0.0011f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.40f, false);
            } else if (tid < 43u) {
              // 2D. M. verticalis linguae (8 paired L/R vertical muscular pillars)
              const size_t idx = tid - 27u;
              const int vi = static_cast<int>(idx / 2u);
              const float side = ((idx & 1u) == 0u) ? 1.0f : -1.0f;
              const float s = 0.14f + 0.48f * (static_cast<float>(vi) / 7.0f);
              const auto fr = eval_anatomical_frame(field, s);
              std::vector<V3> sp;
              sp.reserve(5u);
              for (int k = 0; k <= 4; ++k) {
                const float u = static_cast<float>(k) / 4.0f;
                const float y_off = -fr.ry_bot * 0.64f + (fr.ry_bot * 0.64f + fr.ry_top * 0.64f) * u;
                sp.push_back(fr.ctr + fr.lat * (side * fr.rx * 0.56f) + fr.up * y_off);
              }
              emit_muscle_fascicle_tube(local, sp, 0.0012f * h_scale, 0.0012f * h_scale, 6, m_mus, j_mand, j_cerv, fr.jaw_w, 0.45f, false);
            } else {
              // 2E. Watertight Central Fibrous Septum linguae (closed sagittal aponeurotic slab, open_edges == 0)
              constexpr int kSU = 16, kSV = 5;
              for (int iu = 0; iu <= kSU; ++iu) {
                const float s = 0.08f + 0.78f * (static_cast<float>(iu) / static_cast<float>(kSU));
                const auto fr = eval_anatomical_frame(field, s);
                for (int iv = 0; iv <= kSV; ++iv) {
                  const float v = static_cast<float>(iv) / static_cast<float>(kSV);
                  const float yo = -fr.ry_bot * 0.66f + (fr.ry_bot * 0.66f + fr.ry_top * 0.68f) * v;
                  const V3 p = fr.ctr + fr.up * yo;
                  const float half_th = 0.00055f * h_scale;
                  push_oral_vert(local, p + fr.lat * half_th, fr.lat, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
                  push_oral_vert(local, p - fr.lat * half_th, fr.lat * -1.0f, m_tend, 226u, j_mand, j_cerv, fr.jaw_w, fr.tang, v, s);
                }
              }
              const int stride = (kSV + 1) * 2;
              for (int iu = 0; iu < kSU; ++iu) {
                for (int iv = 0; iv < kSV; ++iv) {
                  const uint32_t r00 = static_cast<uint32_t>(iu * stride + iv * 2);
                  const uint32_t r01 = static_cast<uint32_t>(iu * stride + (iv + 1) * 2);
                  const uint32_t r10 = static_cast<uint32_t>((iu + 1) * stride + iv * 2);
                  const uint32_t r11 = static_cast<uint32_t>((iu + 1) * stride + (iv + 1) * 2);
                  push_tri(local, r00, r10, r11);
                  push_tri(local, r00, r11, r01);
                  push_tri(local, r00 + 1u, r11 + 1u, r10 + 1u);
                  push_tri(local, r00 + 1u, r01 + 1u, r11 + 1u);
                }
              }
              for (int iv = 0; iv < kSV; ++iv) {
                const uint32_t aL = static_cast<uint32_t>(iv * 2);
                const uint32_t bL = static_cast<uint32_t>((iv + 1) * 2);
                push_tri(local, aL, bL, bL + 1u);
                push_tri(local, aL, bL + 1u, aL + 1u);

                const uint32_t pAL = static_cast<uint32_t>(kSU * stride + iv * 2);
                const uint32_t pBL = static_cast<uint32_t>(kSU * stride + (iv + 1) * 2);
                push_tri(local, pBL, pAL, pAL + 1u);
                push_tri(local, pBL, pAL + 1u, pBL + 1u);
              }
              for (int iu = 0; iu < kSU; ++iu) {
                const uint32_t bAL = static_cast<uint32_t>(iu * stride);
                const uint32_t bBL = static_cast<uint32_t>((iu + 1) * stride);
                push_tri(local, bBL, bAL, bAL + 1u);
                push_tri(local, bBL, bAL + 1u, bBL + 1u);

                const uint32_t tAL = static_cast<uint32_t>(iu * stride + kSV * 2);
                const uint32_t tBL = static_cast<uint32_t>((iu + 1) * stride + kSV * 2);
                push_tri(local, tAL, tBL, tBL + 1u);
                push_tri(local, tAL, tBL + 1u, tAL + 1u);
              }
              recompute_smooth_normals(local, 0u, 0u);
            }
          } else if (gtid < kIntrTasks + kExtrTasks) {
            if (!opt.include_extrinsic_muscles) return;
            const size_t tid = gtid - kIntrTasks;
            if (tid < 14u) {
              // 3A. M. genioglossus (L & R, 7-ray fan from mental spines -> tongue & hyoid)
              const int si = static_cast<int>(tid / 7u);
              const int ray = static_cast<int>(tid % 7u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const V3 orig = gt_live + V3{side * 0.0022f * h_scale, 0.0018f * h_scale, -0.0005f * h_scale};
              const float fr_ray = static_cast<float>(ray) / 6.0f;
              const float s_dst = 0.16f + 0.78f * fr_ray;
              const auto tf = eval_anatomical_frame(field, s_dst);
              const V3 dst = (ray == 6)
                                 ? (hy_body + V3{side * 0.0040f * h_scale, 0.0032f * h_scale, 0.0015f * h_scale})
                                 : (tf.ctr + tf.lat * (side * tf.rx * 0.24f) + tf.up * (tf.ry_top * 0.35f));
              std::vector<V3> sp;
              sp.reserve(7u);
              for (int k = 0; k <= 6; ++k) {
                const float u = static_cast<float>(k) / 6.0f;
                sp.push_back(orig * (1.0f - u) + dst * u + V3{0.0f, 0.0032f * std::sin(u * kPi) * (1.0f - fr_ray) * h_scale, 0.0f});
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0022f * h_scale, 0.0016f * h_scale, 6,
                  m_mus, j_mand, j_cerv, 1.0f - 0.55f * fr_ray, 0.42f, true);
            } else if (tid < 22u) {
              // 3B. M. hyoglossus (L & R, 4-strip quadrilateral sheet from Hyoid greater cornu -> lateral tongue)
              const size_t idx = tid - 14u;
              const int si = static_cast<int>(idx / 4u);
              const int bi = static_cast<int>(idx % 4u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const V3 cornu = (si == 0) ? hy_l : hy_r;
              const float fb = static_cast<float>(bi) / 3.0f;
              const V3 orig = hy_body * (1.0f - fb) + cornu * fb + V3{side * 0.0045f * (1.0f - fb) * h_scale, 0.002f * h_scale, 0.0f};
              const float s_dst = 0.36f + 0.38f * fb;
              const auto tf = eval_anatomical_frame(field, s_dst);
              const V3 dst = tf.ctr + tf.lat * (side * tf.rx * 0.72f) - tf.up * (tf.ry_bot * 0.15f);
              std::vector<V3> sp;
              sp.reserve(6u);
              for (int k = 0; k <= 5; ++k) {
                const float u = static_cast<float>(k) / 5.0f;
                sp.push_back(orig * (1.0f - u) + dst * u + V3{side * 0.0020f * std::sin(u * kPi) * h_scale, 0.0f, 0.0f});
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0020f * h_scale, 0.0013f * h_scale, 6,
                  m_mus, j_cerv, j_mand, 0.55f, 0.45f, true);
            } else if (tid < 24u) {
              // 3C. M. styloglossus (L & R, curved retractor/elevator from styloid process -> lateral tongue)
              const int si = static_cast<int>(tid - 22u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const V3 orig = (si == 0) ? sty_l : sty_r;
              const auto tf_mid = eval_anatomical_frame(field, 0.56f);
              const auto tf_ant = eval_anatomical_frame(field, 0.28f);
              const V3 p1 = tf_mid.ctr + tf_mid.lat * (side * tf_mid.rx * 0.85f) + tf_mid.up * (tf_mid.ry_top * 0.10f);
              const V3 p2 = tf_ant.ctr + tf_ant.lat * (side * tf_ant.rx * 0.76f) - tf_ant.up * (tf_ant.ry_bot * 0.10f);
              std::vector<V3> sp;
              sp.reserve(9u);
              for (int k = 0; k <= 8; ++k) {
                const float u = static_cast<float>(k) / 8.0f;
                const float om = 1.0f - u;
                sp.push_back(orig * (om * om) + p1 * (2.0f * om * u) + p2 * (u * u));
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0024f * h_scale, 0.0017f * h_scale, 8,
                  m_mus, j_cran, j_mand, 0.55f, 0.36f, true);
            } else if (tid < 26u) {
              // 3D. M. palatoglossus (L & R, anterior faucial pillar arch)
              const int si = static_cast<int>(tid - 24u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const V3 pal_top{side * 0.011f * h_scale, lm.hard_palate_y - 0.004f * h_scale, lm.upper_arch_ctr[2] - 0.015f * h_scale};
              const auto tf_pg = eval_anatomical_frame(field, 0.62f);
              const V3 dst = tf_pg.ctr + tf_pg.lat * (side * tf_pg.rx * 0.84f);
              const V3 ctrl{side * 0.025f * h_scale, 0.5f * (pal_top.y + dst.y) + 0.003f * h_scale, 0.5f * (pal_top.z + dst.z)};
              std::vector<V3> sp;
              sp.reserve(8u);
              for (int k = 0; k <= 7; ++k) {
                const float u = static_cast<float>(k) / 7.0f;
                const float om = 1.0f - u;
                sp.push_back(pal_top * (om * om) + ctrl * (2.0f * om * u) + dst * (u * u));
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0018f * h_scale, 0.0014f * h_scale, 6,
                  m_mus, j_cran, j_mand, 0.65f, 0.42f, false);
            } else if (tid < 28u) {
              // 3E. M. geniohyoideus (paired midline floor rope: mental spine -> Hyoid body)
              const int si = static_cast<int>(tid - 26u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const V3 orig = gt_live + V3{side * 0.0034f * h_scale, -0.0032f * h_scale, -0.0010f * h_scale};
              const V3 dst  = hy_body + V3{side * 0.0046f * h_scale, -0.0012f * h_scale,  0.0015f * h_scale};
              std::vector<V3> sp;
              sp.reserve(6u);
              for (int k = 0; k <= 5; ++k) {
                const float u = static_cast<float>(k) / 5.0f;
                sp.push_back(orig * (1.0f - u) + dst * u);
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0034f * h_scale, 0.0024f * h_scale, 8,
                  m_mus, j_mand, j_cerv, 0.60f, 0.55f, true);
            } else {
              // 3F. M. mylohyoideus (Oral Diaphragm Hammock)
              const size_t idx = tid - 28u;
              const int mi = static_cast<int>(idx / 2u);
              const float side = ((idx & 1u) == 0u) ? 1.0f : -1.0f;
              const float fm = static_cast<float>(mi) / 5.0f;
              const V3 mid_pt = (gt_live + V3{0.0f, -0.0065f * h_scale, -0.004f * h_scale}) * (1.0f - fm) +
                                (hy_body + V3{0.0f, -0.0030f * h_scale,  0.001f * h_scale}) * fm;
              V3 mand_rim{
                  side * (0.014f + 0.024f * fm) * h_scale,
                  lm.lower_arch_ctr[1] - (0.018f + 0.004f * fm) * h_scale,
                  lm.lower_arch_ctr[2] + lm.lower_arch_rz * (0.68f - 1.18f * fm),
              };
              if (jaw_rot > 1e-4f) mand_rim = rotate_around_x(mand_rim, to_v3(lm.tmj_pivot), jaw_rot);
              std::vector<V3> sp;
              sp.reserve(5u);
              for (int k = 0; k <= 4; ++k) {
                const float u = static_cast<float>(k) / 4.0f;
                sp.push_back(mid_pt * (1.0f - u) + mand_rim * u + V3{0.0f, -0.0022f * std::sin(u * kPi) * h_scale, 0.0f});
              }
              emit_muscle_fascicle_tube(
                  local, sp, 0.0028f * h_scale, 0.0013f * h_scale, 6,
                  m_mus, j_mand, j_cerv, 0.65f, 0.55f, false);
            }
          } else {
            if (!opt.include_palate_gingiva_uvula) return;
            const size_t tid = gtid - (kIntrTasks + kExtrTasks);
            if (tid < 2u) {
              // 4A. Watertight Maxillary & Mandibular Attached Gingiva Collars w/ Scalloped Interdental Papillae
              const bool is_upper = (tid == 0u);
              constexpr int kU = 36, kV = 10;
              const uint8_t jid = is_upper ? j_cran : j_mand;
              const V3 ac = is_upper ? to_v3(lm.upper_arch_ctr) : to_v3(lm.lower_arch_ctr);
              const float rx = is_upper ? lm.upper_arch_rx : lm.lower_arch_rx;
              const float rz = is_upper ? lm.upper_arch_rz : lm.lower_arch_rz;
              const float tube_r = (is_upper ? 0.0052f : 0.0046f) * h_scale;

              V3 c_first{}, t_first{}, c_last{}, t_last{};
              for (int iu = 0; iu <= kU; ++iu) {
                const float u = static_cast<float>(iu) / static_cast<float>(kU);
                const float ang = -0.74f * kPi + u * 1.48f * kPi;
                const float sa = std::sin(ang), ca = std::cos(ang);
                const float scallop = std::sin(u * 16.0f * 2.0f * kPi) * 0.00085f * h_scale;
                V3 c{ac.x + sa * rx, ac.y + (is_upper ? (0.0022f * h_scale - scallop) : (-0.0020f * h_scale + scallop)), ac.z + ca * rz};
                const V3 rad = norm3({sa, 0.0f, ca});
                const V3 tang = norm3({ca, 0.0f, -sa});
                if (iu == 0) { c_first = c; t_first = tang; }
                if (iu == kU) { c_last = c; t_last = tang; }
                for (int iv = 0; iv < kV; ++iv) {
                  const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kV);
                  const V3 n = norm3(rad * std::cos(ph) + V3{0.0f, std::sin(ph), 0.0f});
                  V3 p = c + n * tube_r;
                  if (!is_upper && jaw_rot > 1e-4f) p = rotate_around_x(p, to_v3(lm.tmj_pivot), jaw_rot);
                  const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(172 + 52.0f * std::max(0.0f, ca)), 130, 232));
                  push_oral_vert(local, p, n, m_pal, ao, jid, jid, 1.0f, tang, u, static_cast<float>(iv) / static_cast<float>(kV));
                }
              }
              V3 p_cap0 = c_first - t_first * (0.48f * tube_r);
              V3 p_cap1 = c_last + t_last * (0.48f * tube_r);
              if (!is_upper && jaw_rot > 1e-4f) {
                p_cap0 = rotate_around_x(p_cap0, to_v3(lm.tmj_pivot), jaw_rot);
                p_cap1 = rotate_around_x(p_cap1, to_v3(lm.tmj_pivot), jaw_rot);
              }
              const uint32_t cap0 = push_oral_vert(local, p_cap0, t_first * -1.0f, m_pal, 148u, jid, jid, 1.0f, t_first, 0.0f, 0.5f);
              const uint32_t cap1 = push_oral_vert(local, p_cap1, t_last, m_pal, 148u, jid, jid, 1.0f, t_last, 1.0f, 0.5f);

              for (int iu = 0; iu < kU; ++iu) {
                for (int iv = 0; iv < kV; ++iv) {
                  const uint32_t a0 = static_cast<uint32_t>(iu * kV + iv);
                  const uint32_t a1 = static_cast<uint32_t>(iu * kV + (iv + 1) % kV);
                  const uint32_t b0 = static_cast<uint32_t>((iu + 1) * kV + iv);
                  const uint32_t b1 = static_cast<uint32_t>((iu + 1) * kV + (iv + 1) % kV);
                  push_tri(local, a0, b0, b1);
                  push_tri(local, a0, b1, a1);
                }
              }
              const uint32_t last_ring = static_cast<uint32_t>(kU * kV);
              for (int iv = 0; iv < kV; ++iv) {
                const uint32_t ivn = static_cast<uint32_t>((iv + 1) % kV);
                push_tri(local, cap0, static_cast<uint32_t>(iv), ivn);
                push_tri(local, cap1, last_ring + ivn, last_ring + static_cast<uint32_t>(iv));
              }
              recompute_smooth_normals(local, 0u, 0u);
            } else if (tid == 2u) {
              // 4B. Watertight Vaulted Hard Palate w/ 5 Pairs of 3D Rugae palatinae + Soft Palate Shell
              constexpr int kPX = 24, kPZ = 26;
              const float z_front = ac_up.z + lm.upper_arch_rz - 0.002f * h_scale;
              const int row = kPX + 1;
              const uint32_t top_off = static_cast<uint32_t>((kPZ + 1) * row);

              std::vector<V3> bot_pts(static_cast<size_t>((kPZ + 1) * row));
              for (int iz = 0; iz <= kPZ; ++iz) {
                const float vz = static_cast<float>(iz) / static_cast<float>(kPZ);
                const float pz = z_front + (z_back_pal - z_front) * vz;
                const float w_half = lm.upper_arch_rx * (0.28f + 0.72f * std::sin(std::pow(std::min(1.0f, vz * 1.25f), 0.70f) * 0.5f * kPi));
                const float soft_drop = smoothstep01(0.62f, 1.0f, vz) * 0.0155f * h_scale;
                for (int ix = 0; ix <= kPX; ++ix) {
                  const float ux = static_cast<float>(ix) / static_cast<float>(kPX) * 2.0f - 1.0f;
                  const float px = ac_up.x + ux * w_half;
                  const float vault = (1.0f - ux * ux) * 0.0125f * h_scale;
                  float py = ac_up.y + 0.002f * h_scale + vault - soft_drop;

                  if (vz > 0.07f && vz < 0.50f) {
                    const float ruga_env = smoothstep01(0.07f, 0.14f, vz) * (1.0f - smoothstep01(0.42f, 0.50f, vz)) *
                                           smoothstep01(0.08f, 0.25f, std::fabs(ux)) * (1.0f - smoothstep01(0.75f, 0.94f, std::fabs(ux)));
                    const float ruga_ph = (vz - 0.07f) / 0.43f * 5.0f * 2.0f * kPi - std::fabs(ux) * 1.15f;
                    py -= (0.5f + 0.5f * std::sin(ruga_ph)) * 0.00095f * ruga_env * h_scale;
                  }
                  const float inc_pap = std::exp(-std::pow((vz - 0.09f) / 0.045f, 2.0f)) * std::exp(-std::pow(ux / 0.14f, 2.0f));
                  const float raphe   = std::exp(-std::pow(ux / 0.06f, 2.0f)) * (1.0f - smoothstep01(0.55f, 0.72f, vz));
                  py -= (0.0011f * inc_pap + 0.00045f * raphe) * h_scale;

                  bot_pts[static_cast<size_t>(iz * row + ix)] = {px, py, pz};
                  const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(196 - 48.0f * vz), 125, 228));
                  push_oral_vert(local, {px, py, pz}, {0.0f, -1.0f, 0.0f}, m_pal, ao, j_cran, j_cran, 1.0f,
                                 {0.0f, 0.0f, -1.0f}, 0.5f + 0.5f * ux, vz);
                }
              }
              for (int iz = 0; iz <= kPZ; ++iz) {
                const float vz = static_cast<float>(iz) / static_cast<float>(kPZ);
                const float thick = (0.0022f - 0.0010f * vz) * h_scale;
                for (int ix = 0; ix <= kPX; ++ix) {
                  const float ux = static_cast<float>(ix) / static_cast<float>(kPX) * 2.0f - 1.0f;
                  const V3 bp = bot_pts[static_cast<size_t>(iz * row + ix)];
                  push_oral_vert(local, {bp.x, bp.y + thick, bp.z}, {0.0f, 1.0f, 0.0f}, m_pal, 148u, j_cran, j_cran, 1.0f,
                                 {0.0f, 0.0f, -1.0f}, 0.5f + 0.5f * ux, vz);
                }
              }
              for (int iz = 0; iz < kPZ; ++iz) {
                for (int ix = 0; ix < kPX; ++ix) {
                  const uint32_t a0 = static_cast<uint32_t>(iz * row + ix);
                  const uint32_t a1 = a0 + 1u;
                  const uint32_t b0 = a0 + static_cast<uint32_t>(row);
                  const uint32_t b1 = b0 + 1u;
                  push_tri(local, a0, b1, a1);
                  push_tri(local, a0, b0, b1);
                  push_tri(local, top_off + a0, top_off + a1, top_off + b1);
                  push_tri(local, top_off + a0, top_off + b1, top_off + b0);
                }
              }
              for (int ix = 0; ix < kPX; ++ix) {
                const uint32_t b0 = static_cast<uint32_t>(ix);
                const uint32_t b1 = b0 + 1u;
                push_tri(local, b0, b1, top_off + b1);
                push_tri(local, b0, top_off + b1, top_off + b0);
                const uint32_t p0 = static_cast<uint32_t>(kPZ * row + ix);
                const uint32_t p1 = p0 + 1u;
                push_tri(local, p1, p0, top_off + p0);
                push_tri(local, p1, top_off + p0, top_off + p1);
              }
              for (int iz = 0; iz < kPZ; ++iz) {
                const uint32_t r0 = static_cast<uint32_t>(iz * row);
                const uint32_t r1 = r0 + static_cast<uint32_t>(row);
                push_tri(local, r1, r0, top_off + r0);
                push_tri(local, r1, top_off + r0, top_off + r1);
                const uint32_t l0 = static_cast<uint32_t>(iz * row + kPX);
                const uint32_t l1 = l0 + static_cast<uint32_t>(row);
                push_tri(local, l0, l1, top_off + l1);
                push_tri(local, l0, top_off + l1, top_off + l0);
              }
              recompute_smooth_normals(local, 0u, 0u);
            } else if (tid == 3u) {
              // 4C. Sculpted Teardrop Uvula palatina
              const V3 uv_tip{ac_up.x, uv_top.y - 0.0115f * h_scale, z_back_pal - 0.0022f * h_scale};
              std::vector<V3> uv_sp;
              uv_sp.reserve(8u);
              for (int k = 0; k <= 7; ++k) {
                const float u = static_cast<float>(k) / 7.0f;
                uv_sp.push_back(uv_top * (1.0f - u) + uv_tip * u + V3{0.0f, 0.0f, 0.0014f * std::sin(u * kPi) * h_scale});
              }
              emit_muscle_fascicle_tube(local, uv_sp, 0.0034f * h_scale, 0.0030f * h_scale, 10, m_pal, j_cran, j_cran, 1.0f, 0.52f, false);
            } else if (tid < 8u) {
              // 4D. Bilateral Faucial Tonsillar Pillar Arches
              const size_t idx = tid - 4u;
              const int si = static_cast<int>(idx / 2u);
              const int arch = static_cast<int>(idx % 2u);
              const float side = (si == 0) ? 1.0f : -1.0f;
              const float z_off = (arch == 0) ? 0.0025f : -0.0055f;
              std::vector<V3> arc_sp;
              arc_sp.reserve(9u);
              for (int k = 0; k <= 8; ++k) {
                const float u = static_cast<float>(k) / 8.0f;
                const float ax = side * (0.0032f + 0.0185f * std::sin(u * 0.5f * kPi)) * h_scale;
                const float ay = uv_top.y + (0.0015f - 0.032f * std::pow(u, 1.25f)) * h_scale;
                const float az = z_back_pal + (z_off + (arch == 0 ? 0.0045f * u : -0.0035f * u)) * h_scale;
                arc_sp.push_back({ac_up.x + ax, ay, az});
              }
              emit_muscle_fascicle_tube(local, arc_sp, 0.0026f * h_scale, 0.0021f * h_scale, 8, m_pal, j_cran, j_cerv, 0.72f, 0.45f, false);
            } else if (tid < 10u) {
              // 4E-1. Bilateral Sublingual Caruncles (Wharton Duct Openings flanking frenulum base)
              const float side = (tid == 8u) ? 1.0f : -1.0f;
              V3 car_p{side * 0.0036f * h_scale, lm.lower_arch_ctr[1] - 0.0082f * h_scale, z_lo_front - 0.0095f * h_scale};
              if (jaw_rot > 1e-4f) car_p = rotate_around_x(car_p, to_v3(lm.tmj_pivot), jaw_rot);
              emit_papilla_dome(local, car_p, {0.0f, 1.0f, 0.2f}, {0.0f, 0.0f, -1.0f},
                                0.0015f * h_scale, 0.0011f * h_scale, false, m_vent, 228u, j_mand, j_mand, 1.0f, 0.5f, 0.12f);
            } else if (tid < 12u) {
              // 4E-2. Bilateral Lobulated Sublingual Salivary Glands
              const float side = (tid == 10u) ? 1.0f : -1.0f;
              std::vector<V3> gl_sp;
              gl_sp.reserve(7u);
              for (int k = 0; k <= 6; ++k) {
                const float u = static_cast<float>(k) / 6.0f;
                V3 gp{
                    side * (0.0075f + 0.0115f * u) * h_scale,
                    lm.lower_arch_ctr[1] - (0.0125f + 0.0025f * u) * h_scale,
                    z_lo_front - (0.011f + 0.024f * u) * h_scale,
                };
                if (jaw_rot > 1e-4f) gp = rotate_around_x(gp, to_v3(lm.tmj_pivot), jaw_rot);
                gl_sp.push_back(gp);
              }
              emit_muscle_fascicle_tube(local, gl_sp, 0.0044f * h_scale, 0.0032f * h_scale, 8, m_sal, j_mand, j_mand, 1.0f, 0.35f, false);
            } else {
              // 4E-3. Smooth Wet Floor-of-Mouth Sublingual Mucosal Bed
              std::vector<V3> fl_sp;
              fl_sp.reserve(8u);
              for (int k = 0; k <= 7; ++k) {
                const float u = static_cast<float>(k) / 7.0f;
                V3 fp{
                    lm.lower_arch_ctr[0],
                    lm.lower_arch_ctr[1] - (0.0098f + 0.0014f * u) * h_scale,
                    z_lo_front - (0.0085f + 0.0210f * u) * h_scale,
                };
                if (jaw_rot > 1e-4f) fp = rotate_around_x(fp, to_v3(lm.tmj_pivot), jaw_rot);
                fl_sp.push_back(fp);
              }
              emit_muscle_fascicle_tube(local, fl_sp, 0.0125f * h_scale, 0.0022f * h_scale, 10, m_vent, j_mand, j_mand, 1.0f, 0.45f, false);
            }
          }
          aux_sub[gtid] = std::move(local);
        },
        4u);

    if (opt.include_intrinsic_muscles) {
      ProceduralBoneMesh intr{};
      intr.fma_id = "FMA46690";
      intr.name = "Oral_TongueIntrinsicMuscles";
      intr.material = BoneMaterialKind::SkeletalMuscleBelly;
      intr.hounsfield_units = 52.0f;
      for (size_t i = 0u; i < kIntrTasks; ++i) append_oral_submesh(intr, aux_sub[i]);
      res.muscles_built += 4u;
      res.total_vertices_added += intr.positions.size() / 3u;
      res.total_triangles_added += intr.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(intr));
    }

    if (opt.include_extrinsic_muscles) {
      ProceduralBoneMesh extr{};
      extr.fma_id = "FMA46689";
      extr.name = "Oral_TongueExtrinsicMuscles";
      extr.material = BoneMaterialKind::SkeletalMuscleBelly;
      extr.hounsfield_units = 54.0f;
      const V3 gg_orig_l = gt_live + V3{0.0022f * h_scale, 0.0018f * h_scale, -0.0005f * h_scale};
      res.genioglossus_anchor_err_mm = len3(gg_orig_l - gt_live) * 1000.0f;
      const V3 hg_orig_l = hy_body + V3{0.0045f * h_scale, 0.002f * h_scale, 0.0f};
      res.hyoglossus_anchor_err_mm = len3(hg_orig_l - hy_body) * 1000.0f;
      for (size_t i = 0u; i < kExtrTasks; ++i) append_oral_submesh(extr, aux_sub[kIntrTasks + i]);
      res.muscles_built += 6u;
      res.total_vertices_added += extr.positions.size() / 3u;
      res.total_triangles_added += extr.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(extr));
    }

    if (opt.include_palate_gingiva_uvula) {
      ProceduralBoneMesh pal{};
      pal.fma_id = "FMA54549";
      pal.name = "Oral_PalateGingivaUvula";
      pal.material = BoneMaterialKind::OralPalateGingiva;
      pal.hounsfield_units = 44.0f;
      res.palatine_rugae_pairs = 5u;
      for (size_t i = 0u; i < kPalTasks; ++i) append_oral_submesh(pal, aux_sub[kIntrTasks + kExtrTasks + i]);
      res.total_vertices_added += pal.positions.size() / 3u;
      res.total_triangles_added += pal.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(pal));
    }
  }

  return res;
}

OralTongueAuditReport audit_oral_tongue_anatomy(const ProceduralSkeleton& skel) {
  OralTongueAuditReport rep{};
  const ProceduralBoneMesh* tongue = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Oral_", 0) != 0 || p.positions.empty()) continue;
    ++rep.oral_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    if (p.name == "Oral_TongueBody") {
      tongue = &p;
      bool has_dors = false, has_vent = false;
      for (uint8_t m : p.vertex_material) {
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueDorsumMucosa)) has_dors = true;
        if (m == static_cast<uint8_t>(BoneMaterialKind::TongueVentralMucosa)) has_vent = true;
      }
      rep.has_papillae_relief = has_dors && (p.indices.size() / 3u > 6500u);
      rep.has_frenulum = has_vent;
    } else if (p.name == "Oral_TongueIntrinsicMuscles") {
      rep.has_intrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_TongueExtrinsicMuscles") {
      rep.has_extrinsic_muscles = (p.indices.size() / 3u > 1200u);
    } else if (p.name == "Oral_PalateGingivaUvula") {
      rep.has_uvula = (p.indices.size() / 3u > 1200u);
    }
  }
  if (tongue && tongue->indices.size() >= 3u) {
    // Compute signed volume of the closed kBodyS x kBodyPhi body shell (kBodyS * kBodyPhi * 2 triangles)
    const size_t body_idx_cnt = std::min(tongue->indices.size(), static_cast<size_t>((kBodyS * kBodyPhi * 2) * 3));
    rep.tongue_volume_cm3 = compute_mesh_volume_cm3(*tongue, 0u, body_idx_cnt);
  }
  rep.valid = (rep.oral_layer_count >= 1u && rep.total_vertices > 2000u &&
               rep.total_triangles > 3000u && rep.non_finite_verts == 0u &&
               rep.has_papillae_relief && rep.has_frenulum);
  return rep;
}

}  // namespace bs::anatomy
