// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Tongue articulation presets, clinical coupling, shader uniforms and CT landmarks.
 *
 * Verbatim slice of `src/anatomy/oral_tongue_system.cpp` (articulation presets, clinical coupling, shader uniforms, live CT oral landmarks).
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

namespace bs::anatomy {

using namespace oral_detail;

bool parse_tongue_articulation_preset(std::string_view name, TongueArticulationParams& out_art) noexcept {
  const std::string s = lower_slug(name);
  out_art = TongueArticulationParams{};
  if (s == "rest" || s == "neutral" || s == "closed") {
    return true;
  }
  if (s == "open_neutral" || s == "open") {
    out_art.jaw_open_01 = 0.78f;
    out_art.protrusion_01 = 0.12f;
    out_art.dorsum_arch_01 = -0.18f;
    return true;
  }
  if (s == "protrude" || s == "stick_out" || s == "ahh" || s == "clinical") {
    out_art.jaw_open_01 = 0.85f;
    out_art.protrusion_01 = 0.92f;
    out_art.tip_elevation_01 = -0.12f;
    out_art.dorsum_arch_01 = -0.22f;
    return true;
  }
  if (s == "tip_up" || s == "frenulum" || s == "ventral" || s == "elevate") {
    out_art.jaw_open_01 = 0.90f;
    out_art.protrusion_01 = 0.25f;
    out_art.tip_elevation_01 = 0.92f;
    out_art.dorsum_arch_01 = -0.15f;
    return true;
  }
  if (s == "lateral_l" || s == "left" || s == "cn12_palsy_l") {
    out_art.jaw_open_01 = 0.82f;
    out_art.protrusion_01 = 0.78f;
    out_art.lateral_deviation_01 = 0.76f;
    return true;
  }
  if (s == "lateral_r" || s == "right" || s == "cn12_palsy_r") {
    out_art.jaw_open_01 = 0.82f;
    out_art.protrusion_01 = 0.78f;
    out_art.lateral_deviation_01 = -0.76f;
    return true;
  }
  if (s == "groove" || s == "roll" || s == "trough") {
    out_art.jaw_open_01 = 0.84f;
    out_art.protrusion_01 = 0.72f;
    out_art.longitudinal_groove_01 = 0.92f;
    return true;
  }
  if (s == "velar" || s == "arch" || s == "swallow") {
    out_art.jaw_open_01 = 0.55f;
    out_art.protrusion_01 = -0.12f;
    out_art.dorsum_arch_01 = 0.85f;
    return true;
  }
  return false;
}

TongueClinicalState evaluate_tongue_clinical_state(
    const BodyGenome& genome,
    const TongueClinicalState& base_clinical,
    const physiology::SystemicDiseaseStack* disease_stack) noexcept {
  TongueClinicalState c = base_clinical;
  const float age_f = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_01 = smoothstep01(45.0f, 90.0f, age_f);

  // Subtle physiologic aging: mild lingual fissuring increase & slight salivary hydration reduction in 70-95y
  c.fissured_tongue_01 = clamp01(std::max(c.fissured_tongue_01, 0.24f * age_01));
  c.hydration_01 = clamp01(c.hydration_01 - 0.14f * age_01);

  if (disease_stack != nullptr) {
    auto sev_of = [&](physiology::SystemicDiseaseKind k) -> float {
      for (size_t i = 0; i < disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
        if (disease_stack->items[i].kind == k) return clamp01(disease_stack->items[i].severity_01);
      }
      return 0.0f;
    };
    const float anemia = std::max(sev_of(physiology::SystemicDiseaseKind::IronDeficiencyAnemia),
                                  sev_of(physiology::SystemicDiseaseKind::VitaminB12FolateAnemia));
    const float copd = sev_of(physiology::SystemicDiseaseKind::Copd);
    const float pe   = sev_of(physiology::SystemicDiseaseKind::PulmonaryEmbolismDvt);
    const float ckd  = sev_of(physiology::SystemicDiseaseKind::ChronicKidneyDisease);
    const float hypo = sev_of(physiology::SystemicDiseaseKind::Hypothyroidism);
    const float osa  = sev_of(physiology::SystemicDiseaseKind::ObstructiveSleepApnea);

    if (anemia > 0.05f) {
      // Iron/B12 deficiency -> classic Hunter's smooth glazed atrophic glossitis (depapillated dorsum!)
      c.atrophic_glossitis_01 = clamp01(std::max(c.atrophic_glossitis_01, anemia * 0.88f));
      c.coating_01 *= (1.0f - 0.70f * anemia);
    }
    if (copd > 0.05f || pe > 0.05f) {
      // Central hypoxemia -> bluish-violet ventral/marginal lingual cyanosis!
      c.cyanosis_01 = clamp01(std::max(c.cyanosis_01, std::max(copd * 0.72f, pe * 0.65f)));
    }
    if (ckd > 0.05f) {
      // Uremic xerostomia & thick furred dorsal tongue coating
      c.hydration_01 = clamp01(c.hydration_01 - 0.38f * ckd);
      c.coating_01 = clamp01(std::max(c.coating_01, 0.28f + 0.56f * ckd));
    }
    if (hypo > 0.05f || osa > 0.05f) {
      // Myxedematous hypothyroidism / OSA -> macroglossia with lateral dental scalloping!
      c.macroglossia_01 = clamp01(std::max(c.macroglossia_01, std::max(hypo * 0.82f, osa * 0.45f)));
    }
  }
  c.coating_01 = clamp01(c.coating_01 + (1.0f - c.hydration_01) * 0.22f);
  return c;
}

OralTongueShaderUniforms evaluate_oral_tongue_shader_uniforms(const TongueClinicalState& clinical) noexcept {
  OralTongueShaderUniforms u{};
  u.oral_params = {
      clamp01(clinical.coating_01),
      clamp01(clinical.geographic_tongue_01),
      clamp01(clinical.atrophic_glossitis_01),
      clamp01(clinical.hydration_01),
  };
  u.oral_params2 = {
      clamp01(clinical.fissured_tongue_01),
      clamp01(clinical.cyanosis_01),
      clamp01(clinical.macroglossia_01),
      1.0f,
  };
  return u;
}

OralCavityLandmarks extract_oral_cavity_landmarks(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const OralTongueBuildOptions& opt) {
  OralCavityLandmarks lm{};
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  const ProceduralBoneMesh* jaw = nullptr;
  const ProceduralBoneMesh* hyoid = nullptr;
  const ProceduralBoneMesh* up_teeth = nullptr;
  const ProceduralBoneMesh* lo_teeth = nullptr;
  const ProceduralBoneMesh* head = nullptr;

  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    if (p.name == "Jaw") jaw = &p;
    else if (p.name == "Hyoid") hyoid = &p;
    else if (p.name == "UpperDentition16") up_teeth = &p;
    else if (p.name == "LowerDentition16") lo_teeth = &p;
    else if (p.name == "Head") head = &p;
  }

  auto bbox_of = [](const ProceduralBoneMesh& m, V3& mn, V3& mx) {
    mn = {1e9f, 1e9f, 1e9f};
    mx = {-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < m.positions.size(); i += 3u) {
      mn.x = std::min(mn.x, m.positions[i]);      mx.x = std::max(mx.x, m.positions[i]);
      mn.y = std::min(mn.y, m.positions[i + 1u]); mx.y = std::max(mx.y, m.positions[i + 1u]);
      mn.z = std::min(mn.z, m.positions[i + 2u]); mx.z = std::max(mx.z, m.positions[i + 2u]);
    }
  };

  // Start from live facial mouth reference if provided, else derive from live cranium/jaw.
  // Never trust an unset zero-vector `tmj_pivot_ref` — always anchor TMJ on live `Jaw` condyle when unset!
  const bool has_valid_tmj_ref = opt.has_live_mouth_ref && (len3(to_v3(opt.tmj_pivot_ref)) > 0.05f);
  V3 m_ctr = opt.has_live_mouth_ref ? to_v3(opt.mouth_ctr_ref) : V3{0.0f, 0.618f * h_scale, 0.095f * h_scale};
  V3 tmj = has_valid_tmj_ref ? to_v3(opt.tmj_pivot_ref) : V3{0.0f, 0.668f * h_scale, 0.008f * h_scale};

  if (up_teeth && lo_teeth) {
    V3 umn, umx, lmn, lmx;
    bbox_of(*up_teeth, umn, umx);
    bbox_of(*lo_teeth, lmn, lmx);
    lm.found_live_dentition = true;
    lm.upper_arch_rx = std::clamp(0.5f * (umx.x - umn.x) * 0.94f, 0.020f * h_scale, 0.036f * h_scale);
    lm.upper_arch_rz = std::clamp((umx.z - umn.z) * 0.92f, 0.022f * h_scale, 0.042f * h_scale);
    lm.upper_arch_ctr = {0.5f * (umn.x + umx.x), 0.5f * (umn.y + umx.y) + 0.0045f * h_scale, umn.z + 0.003f * h_scale};

    lm.lower_arch_rx = std::clamp(0.5f * (lmx.x - lmn.x) * 0.94f, 0.018f * h_scale, 0.034f * h_scale);
    lm.lower_arch_rz = std::clamp((lmx.z - lmn.z) * 0.92f, 0.020f * h_scale, 0.040f * h_scale);
    lm.lower_arch_ctr = {0.5f * (lmn.x + lmx.x), 0.5f * (lmn.y + lmx.y) - 0.0040f * h_scale, lmn.z + 0.003f * h_scale};

    if (!opt.has_live_mouth_ref) {
      m_ctr = {0.5f * (lmn.x + lmx.x), 0.5f * (umn.y + lmx.y), std::max(umx.z, lmx.z) + 0.009f * h_scale};
    }
    lm.hard_palate_y = umx.y + 0.0095f * h_scale;
  } else {
    lm.upper_arch_ctr = {m_ctr.x, m_ctr.y + 0.009f * h_scale, m_ctr.z - 0.046f * h_scale};
    lm.lower_arch_ctr = {m_ctr.x, m_ctr.y - 0.009f * h_scale, m_ctr.z - 0.047f * h_scale};
    lm.upper_arch_rx = 0.0275f * h_scale;
    lm.upper_arch_rz = 0.0315f * h_scale;
    lm.lower_arch_rx = 0.0255f * h_scale;
    lm.lower_arch_rz = 0.0295f * h_scale;
    lm.hard_palate_y = m_ctr.y + 0.022f * h_scale;
  }

  if (jaw) {
    V3 jmn, jmx;
    bbox_of(*jaw, jmn, jmx);
    lm.found_live_jaw = true;
    if (!has_valid_tmj_ref) {
      tmj = {0.5f * (jmn.x + jmx.x), jmx.y - 0.006f * h_scale, jmn.z + 0.010f * h_scale};
    }
    // Locate exact posterior symphyseal mental spines (spinae mentales — M. genioglossus origin!)
    float best_z = 1e9f;
    V3 best_gt{0.0f, jmn.y + 0.014f * h_scale, jmx.z - 0.012f * h_scale};
    bool found_gt = false;
    for (size_t i = 0; i + 2u < jaw->positions.size(); i += 3u) {
      const float vx = jaw->positions[i];
      const float vy = jaw->positions[i + 1u];
      const float vz = jaw->positions[i + 2u];
      if (std::fabs(vx) < 0.009f * h_scale && vy > jmn.y + 0.006f * h_scale && vy < jmn.y + 0.026f * h_scale &&
          vz > jmx.z - 0.026f * h_scale) {
        if (vz < best_z) {
          best_z = vz;
          best_gt = {0.0f, vy, vz};
          found_gt = true;
        }
      }
    }
    if (found_gt) {
      lm.genial_tubercle = to_arr3(best_gt);
    } else {
      lm.genial_tubercle = {0.0f, jmn.y + 0.014f * h_scale, jmx.z - 0.012f * h_scale};
    }
  } else {
    lm.genial_tubercle = {m_ctr.x, m_ctr.y - 0.026f * h_scale, m_ctr.z - 0.024f * h_scale};
  }

  if (hyoid) {
    V3 hmn, hmx;
    bbox_of(*hyoid, hmn, hmx);
    lm.found_live_hyoid = true;
    lm.hyoid_body = {0.5f * (hmn.x + hmx.x), 0.5f * (hmn.y + hmx.y), hmx.z - 0.004f * h_scale};
    lm.hyoid_cornu_l = {hmx.x - 0.002f * h_scale, hmx.y - 0.003f * h_scale, hmn.z + 0.006f * h_scale};
    lm.hyoid_cornu_r = {hmn.x + 0.002f * h_scale, hmx.y - 0.003f * h_scale, hmn.z + 0.006f * h_scale};
  } else {
    lm.hyoid_body = {m_ctr.x, m_ctr.y - 0.068f * h_scale, m_ctr.z - 0.072f * h_scale};
    lm.hyoid_cornu_l = {m_ctr.x + 0.021f * h_scale, m_ctr.y - 0.060f * h_scale, m_ctr.z - 0.090f * h_scale};
    lm.hyoid_cornu_r = {m_ctr.x - 0.021f * h_scale, m_ctr.y - 0.060f * h_scale, m_ctr.z - 0.090f * h_scale};
  }

  // Bilateral temporal styloid processes (inferior petrous base, ~14 mm medial/inferior to TMJ)
  float sty_x = 0.041f * h_scale;
  float sty_y = tmj.y - 0.018f * h_scale;
  float sty_z = tmj.z - 0.010f * h_scale;
  if (head) {
    V3 hmn, hmx;
    bbox_of(*head, hmn, hmx);
    sty_x = std::clamp(0.28f * (hmx.x - hmn.x), 0.036f * h_scale, 0.048f * h_scale);
  }
  lm.styloid_l = {sty_x, sty_y, sty_z};
  lm.styloid_r = {-sty_x, sty_y, sty_z};
  lm.mouth_ctr = to_arr3(m_ctr);
  lm.tmj_pivot = to_arr3(tmj);
  return lm;
}

}  // namespace bs::anatomy
