// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <tuple>
#include <utility>

#include "anatomy/anatomy_realism_validator.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"
#include "render/hannah_skin_detail.h"
#include "render/micro_displacement.h"
#include "render/procedural_skin_maps.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

bs::anatomy::ProceduralBoneMesh* find_part(bs::anatomy::ProceduralSkeleton& sk, const char* nm) {
  for (auto& pt : sk.parts) {
    if (pt.name == nm) return &pt;
  }
  return nullptr;
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const char* kEditionTag = "FULL";
#else
  const char* kEditionTag = "CENSORED";
#endif
  std::printf("=== Body Simulator SOTA Anatomical Realism Validator & Adversarial Defect Gate (%s) ===\n",
              kEditionTag);

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) {
    bs::anatomy::EnvelopeAtlas::register_search_dir_from_file(ssm_path);
    bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);
    bs::anatomy::ExtremityAtlas::register_search_dir_from_file(ssm_path);
  }

  const bs::anatomy::FaceAtlas* fa = bs::anatomy::FaceAtlas::global();
  expect(fa != nullptr && fa->is_loaded(), "BFAC0001 face atlas must load cleanly");
  if (!fa || !fa->is_loaded()) return 1;

  auto build_full_subject = [&](bs::CharacterGenotypePreset preset, bool neutral_expr = true) {
    const bs::HumanGenotype gt = bs::make_character_genotype_preset(preset);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);

    bs::anatomy::FaceHeadBuildOptions fhopt{};
    if (neutral_expr) {
      fhopt.override_facs = true;
      (void)bs::anatomy::parse_facial_expression_preset("neutral", fhopt.facs);
    }
    const auto fh_res = bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);

    bs::anatomy::ExtremityBuildOptions eopt{};
    (void)bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);
    return std::tuple{std::move(sk), bg, fh_res};
  };

  // 1. Positive Realism Verification across Hero Cast + Geriatric Adult (MUST PASS 100%!)
  const std::pair<bs::CharacterGenotypePreset, const char*> kSubjects[] = {
      {bs::CharacterGenotypePreset::HannahMoeller, "HannahMoeller"},
      {bs::CharacterGenotypePreset::LukasWeber, "LukasWeber"},
      {bs::CharacterGenotypePreset::KiraNeumann, "KiraNeumann"},
      {bs::CharacterGenotypePreset::SabineSova2, "SabineSova2"},
      {bs::CharacterGenotypePreset::AnnaHartmann, "AnnaHartmann"},
  };

  bs::anatomy::ProceduralSkeleton sk_hannah_clean{};
  bs::BodyGenome bg_hannah{};
  bs::anatomy::FaceHeadBuildResult fh_hannah_clean{};

  for (const auto& [preset, label] : kSubjects) {
    auto [sk, bg, fh_res] = build_full_subject(preset, true);
    bs::anatomy::AnatomyRealismOptions ropt{};
    ropt.emit_console_report = true;
    ropt.context_label = label;
    const auto rep = bs::anatomy::audit_anatomy_realism(sk, bg, ropt);
    expect(rep.audited_face && rep.audited_seams, "Validator must audit both face and multi-mesh seams");
    expect(rep.valid_realism, "Hero subject must pass SOTA anatomical realism validation with zero errors");
    expect(rep.realism_score_0_100 >= 85.0f, "Hero subject composite realism score must be >= 85/100");
    if (preset == bs::CharacterGenotypePreset::HannahMoeller) {
      sk_hannah_clean = std::move(sk);
      bg_hannah = bg;
      fh_hannah_clean = fh_res;
    }
  }

  // 2. Adversarial Defect Injection Gate (MUST CATCH EVERY SINGLE HISTORICAL v222-v224 HORROR!)
  const auto* eyes_h = find_part(sk_hannah_clean, "Eyes_GullstrandGlobes");
  float eye_y = 1.56f, head_cz = -0.02f;
  if (eyes_h && !eyes_h->positions.empty()) {
    double sy = 0.0, sz = 0.0;
    size_t c = 0u;
    const size_t env = eyes_h->positions.size() / 3u;
    for (size_t i = 0u; i < env; ++i) {
      if (i < eyes_h->vertex_material.size() &&
          eyes_h->vertex_material[i] == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::IrisBlue)) {
        sy += eyes_h->positions[i * 3u + 1u];
        sz += eyes_h->positions[i * 3u + 2u];
        ++c;
      }
    }
    if (c > 0u) {
      eye_y = static_cast<float>(sy / static_cast<double>(c));
      head_cz = static_cast<float>(sz / static_cast<double>(c)) - 0.072f;
    }
  }

  // 2A. Inject "Rollercoaster Cheek" (5.5 mm inward scoop + 3.5 mm outward ridge along cheek!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    expect(face != nullptr, "Skin_HeadFace must exist");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        float& px = face->positions[i * 3u];
        float& py = face->positions[i * 3u + 1u];
        float& pz = face->positions[i * 3u + 2u];
        const float dy = eye_y - py;
        const float dz = pz - head_cz;
        const float r = std::hypot(px, dz);
        if (r < 1e-4f) continue;
        const float th_deg = std::atan2(std::fabs(px), dz) * (180.0f / 3.14159265f);
        const float scoop = std::exp(-std::pow((th_deg - 38.0f) / 6.5f, 2.0f)) *
                            std::exp(-std::pow((dy - 0.044f) / 0.011f, 2.0f));
        const float ridge = std::exp(-std::pow((th_deg - 53.0f) / 6.0f, 2.0f)) *
                            std::exp(-std::pow((dy - 0.044f) / 0.011f, 2.0f));
        const float dr = -0.0062f * scoop + 0.0038f * ridge;
        px += (px / r) * dr;
        pz += (dz / r) * dr;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedCheekRollercoaster";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2A Cheek Rollercoaster] valid=%d dip=%.2fmm d2=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.cheek_local_dip_mm, rep.cheek_wave_d2_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject rollercoaster cheek scoop/ridge anomaly!");
    }
  }

  // 2B. Inject Horizontal Chin Pancake Shelf (replicates v224 Lukas +16.6 mm chin squash bug!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        float& py = face->positions[i * 3u + 1u];
        const float pz = face->positions[i * 3u + 2u];
        const float dy = eye_y - py;
        const float w = smoothstep01(0.088f, 0.104f, dy) * (1.0f - smoothstep01(0.135f, 0.165f, dy)) *
                        smoothstep01(head_cz - 0.005f, head_cz + 0.015f, pz);
        py += 0.0165f * w;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedChinPancakeShelf";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2B Chin Pancake Shelf] valid=%d jawDih=%.1fdeg jawDip=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.jaw_chin_max_dihedral_deg, rep.jaw_shelf_dip_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject horizontal chin pancake shelf!");
    }
  }

  // 2C. Inject Conical Alien Occiput (+36 mm posterior cranial elongation, replicates v223!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        float& pz = face->positions[i * 3u + 2u];
        const float w = smoothstep01(head_cz - 0.010f, head_cz - 0.090f, pz);
        pz -= 0.050f * w;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedAlienOcciput";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2C Alien Cone Occiput] valid=%d AP=%.1fmm CI=%.1f errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.cranial_ap_depth_mm, rep.cephalic_index, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject elongated conical alien occiput!");
    }
  }

  // 2D. Inject Pre-Auricular Vertical Cliff Wall (replicates v223 ear cliff!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = face->positions[i * 3u];
        float& pz = face->positions[i * 3u + 2u];
        const float w = smoothstep01(head_cz - 0.010f, head_cz + 0.002f, pz) * smoothstep01(0.048f, 0.058f, std::fabs(px));
        pz += 0.010f * w;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedPreAuricularCliff";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2D Pre-Auricular Cliff] valid=%d chDih=%.1fdeg chD2=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.cheek_max_dihedral_deg, rep.cheek_wave_d2_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject pre-auricular vertical cliff step!");
    }
  }

  // 2E. Inject Right-Wrist Forearm Cuff Overhang (11 mm lateral shift, replicates v224 wrist bug!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* hands = find_part(sk_bad, "Skin_Hands");
    if (hands) {
      const size_t nv = hands->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        if (hands->positions[i * 3u] < -0.05f) {
          hands->positions[i * 3u] += 0.012f;  // Shift right hand 12 mm inward exposing forearm rim!
        }
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.check_polar_waves = false;
      ropt.check_smooth_creases = false;
      ropt.check_surface_tortuosity = false;
      ropt.check_anthropometry = false;
      ropt.context_label = "InjectedRightWristGap";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2E Right-Wrist Overhang] valid=%d wrR=%.2fmm wrL=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.wrist_r_max_gap_mm, rep.wrist_l_max_gap_mm, rep.error_count);
      expect(!rep.valid_realism && rep.wrist_r_max_gap_mm > 9.0f,
             "Validator MUST catch bidirectional overhanging right-wrist cuff gap!");
    }
  }

  // 2F. Inject Horizontal Mouth-Level Cheek Trench (-5.0 mm horizontal groove at dy=+64 mm across cheeks!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        float& px = face->positions[i * 3u];
        const float py = face->positions[i * 3u + 1u];
        float& pz = face->positions[i * 3u + 2u];
        const float dy = eye_y - py;
        const float dz = pz - head_cz;
        const float r = std::hypot(px, dz);
        if (r < 1e-4f) continue;
        const float th_deg = std::atan2(std::fabs(px), dz) * (180.0f / 3.14159265f);
        const float trench = std::exp(-std::pow((dy - 0.062f) / 0.0048f, 2.0f)) *
                             smoothstep01(28.0f, 36.0f, th_deg) * (1.0f - smoothstep01(56.0f, 64.0f, th_deg));
        const float dr = -0.0052f * trench;
        px += (px / r) * dr;
        pz += (dz / r) * dr;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedHorizontalCheekTrench";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2F Horizontal Cheek Trench] valid=%d vdip=%.2fmm vd2=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.cheek_vert_dip_mm, rep.cheek_vert_d2_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject horizontal rollercoaster trench across cheeks!");
    }
  }

  // 2G. Inject Crushed Saddle-Nose Bridge Crater (-9.5 mm at dy=+20 mm along midline nasal dorsum!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* face = find_part(sk_bad, "Skin_HeadFace");
    if (face) {
      const size_t nv = face->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = face->positions[i * 3u];
        const float py = face->positions[i * 3u + 1u];
        float& pz = face->positions[i * 3u + 2u];
        if (pz < head_cz + 0.03f) continue;
        const float dy = eye_y - py;
        const float crater = std::exp(-std::pow((dy - 0.020f) / 0.0045f, 2.0f)) *
                             std::exp(-std::pow(px / 0.011f, 2.0f));
        pz -= 0.0095f * crater;
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedSaddleNoseCrater";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2G Saddle-Nose Crater] valid=%d nasDip=%.2fmm nasD2=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.nasal_dorsum_dip_mm, rep.nasal_dorsum_d2_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject crushed saddle-nose craters along nasal dorsum!");
    }
  }

  // 2H. Inject Unilateral Right-Thigh Spike & Asymmetry (+18 mm lateral bulge at mid-thigh!)
  {
    auto sk_bad = sk_hannah_clean;
    auto* limbs = find_part(sk_bad, "Skin_IntegumentLimbs");
    if (limbs) {
      const size_t nv = limbs->positions.size() / 3u;
      const float y_th = 0.65f * static_cast<float>(bg_hannah.height_m / 1.74);
      for (size_t i = 0u; i < nv; ++i) {
        float& px = limbs->positions[i * 3u];
        const float py = limbs->positions[i * 3u + 1u];
        if (px < -0.02f && std::fabs(py - y_th) < 0.022f) {
          px -= 0.018f * std::exp(-std::pow((py - y_th) / 0.008f, 2.0f));
        }
      }
      bs::anatomy::AnatomyRealismOptions ropt{};
      ropt.context_label = "InjectedThighAsymmetry";
      const auto rep = bs::anatomy::audit_anatomy_realism(sk_bad, bg_hannah, ropt);
      std::printf("[ADVERSARIAL 2H Thigh Spike/Asymmetry] valid=%d asym=%.2fmm spk=%.2fmm errs=%zu\n",
                  static_cast<int>(rep.valid_realism), rep.body_limb_asym_mm, rep.body_max_spike_mm, rep.error_count);
      expect(!rep.valid_realism, "Validator MUST reject unilateral thigh spikes and limb asymmetry!");
    }
  }

  // 2I. Clothing Surface Realism Audit (Positive Dressed Hannah Vest + Adversarial Origami Paper-Fin Injection!)
  {
    const bs::HumanGenotype gt_h = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    auto sk_dressed = sk_hannah_clean;
    bs::anatomy::ClothingBuildOptions copt{};
    copt.enable_cloth_xpbd = true;
    copt.subdivide_cloth_4x = false;
    copt.cloth_xpbd_substeps = 12;
    (void)bs::anatomy::attach_clothing_and_props_to_skeleton(sk_dressed, bg_hannah, gt_h, copt);

    const auto crep_clean = bs::anatomy::audit_clothing_realism(sk_dressed, bg_hannah, "HannahDressedClean", true);
    expect(crep_clean.layers_audited >= 3u && crep_clean.valid_clothing,
           "Clean dressed Hannah scrubs + navy vest MUST pass automated clothing realism audit!");

    // Inject jagged +/-14 mm alternating origami paper-fins across Hannah's outer navy vest back!
    auto sk_crumpled = sk_dressed;
    if (auto* outer = find_part(sk_crumpled, "Clothing_OuterLayer")) {
      const size_t nv = outer->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = outer->positions[i * 3u];
        const float py = outer->positions[i * 3u + 1u];
        float& pz = outer->positions[i * 3u + 2u];
        if (pz < -0.02f && py > 1.02f && py < 1.38f && std::fabs(px) < 0.16f) {
          const float sgn = ((i & 1u) == 0u) ? 1.0f : -1.0f;
          pz += sgn * 0.015f;
        }
      }
      const auto crep_bad = bs::anatomy::audit_clothing_realism(sk_crumpled, bg_hannah, "InjectedClothOrigamiCrumple", true);
      expect(!crep_bad.valid_clothing,
             "Clothing realism validator MUST reject jagged origami crumples & inverted triangles on garments!");
    }
  }

  // 3. Bare 22y Female Torso Micro-Displacement & NAC Elevation/UV Gate (FULL vs CENSORED Editions)
  {
    const bs::HumanGenotype gt_h22 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    auto sk_bare_md = sk_hannah_clean;
    const float hs_h = std::clamp(static_cast<float>(bg_hannah.height_m) / 1.74f, 0.72f, 1.32f);

    const auto* tor_pre = find_part(sk_bare_md, "Skin_IntegumentTorso");
    expect(tor_pre != nullptr, "Bare 22y Hannah Skin_IntegumentTorso must exist before micro-displacement");
    size_t nv_pre = 0u;
    size_t nt_pre = 0u;
    float pre_max_z_l = -1e9f;
    float pre_max_z_r = -1e9f;
    if (tor_pre) {
      nv_pre = tor_pre->positions.size() / 3u;
      nt_pre = tor_pre->indices.size() / 3u;
      for (size_t i = 0u; i < nv_pre; ++i) {
        const float px = tor_pre->positions[i * 3u + 0u];
        const float py = tor_pre->positions[i * 3u + 1u];
        const float pz = tor_pre->positions[i * 3u + 2u];
        if (py > 1.14f * hs_h && py < 1.32f * hs_h && std::fabs(px) > 0.040f * hs_h && std::fabs(px) < 0.155f * hs_h) {
          if (px > 0.0f) pre_max_z_l = std::max(pre_max_z_l, pz);
          else pre_max_z_r = std::max(pre_max_z_r, pz);
        }
      }
    }

    const auto skin_phys = bs::physiology::evaluate_skin_physiology(bg_hannah, {});
    const auto smp = bs::render::build_procedural_skin_map_params(
        bg_hannah, gt_h22, skin_phys, fh_hannah_clean, 256, 128);
    const auto maps = bs::render::synthesize_procedural_skin_maps(smp);

    bs::render::MicroDisplacementOptions md_opt{};
    md_opt.subdivide_head_4x = false;
    md_opt.age_years = static_cast<float>(bg_hannah.age_years);
    const auto md_rep = bs::render::apply_head_micro_displacement(sk_bare_md, maps, md_opt);
    expect(md_rep.executed, "apply_head_micro_displacement must execute cleanly on bare 22y female subject");

    const auto* tor_post = find_part(sk_bare_md, "Skin_IntegumentTorso");
    expect(tor_post != nullptr, "Bare 22y Hannah Skin_IntegumentTorso must exist after micro-displacement");
    size_t nv_post = 0u;
    size_t nt_post = 0u;
    size_t nac_uv_l = 0u;
    size_t nac_uv_r = 0u;
    size_t valid_uv_cnt = 0u;
    size_t non_finite_cnt = 0u;
    float post_max_z_l = -1e9f;
    float post_max_z_r = -1e9f;
    float tip_max_z_l = -1e9f;
    float tip_max_z_r = -1e9f;
    double rim_sum_z_l = 0.0, rim_sum_z_r = 0.0;
    size_t rim_cnt_l = 0u, rim_cnt_r = 0u;

    if (tor_post) {
      nv_post = tor_post->positions.size() / 3u;
      nt_post = tor_post->indices.size() / 3u;
      expect(tor_post->normals.size() == nv_post * 3u && tor_post->vertex_uv.size() == nv_post * 2u,
             "Post micro-displacement torso must carry 1:1 normals and vertex UVs");
      for (size_t i = 0u; i < nv_post; ++i) {
        const float px = tor_post->positions[i * 3u + 0u];
        const float py = tor_post->positions[i * 3u + 1u];
        const float pz = tor_post->positions[i * 3u + 2u];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
          ++non_finite_cnt;
          continue;
        }
        if (i * 3u + 2u < tor_post->normals.size()) {
          if (!std::isfinite(tor_post->normals[i * 3u + 0u]) ||
              !std::isfinite(tor_post->normals[i * 3u + 1u]) ||
              !std::isfinite(tor_post->normals[i * 3u + 2u])) {
            ++non_finite_cnt;
          }
        }
        if (py > 1.14f * hs_h && py < 1.32f * hs_h && std::fabs(px) > 0.040f * hs_h && std::fabs(px) < 0.155f * hs_h) {
          if (px > 0.0f) post_max_z_l = std::max(post_max_z_l, pz);
          else post_max_z_r = std::max(post_max_z_r, pz);
        }
        if (i * 2u + 1u < tor_post->vertex_uv.size()) {
          const float u = tor_post->vertex_uv[i * 2u + 0u];
          const float v = tor_post->vertex_uv[i * 2u + 1u];
          if (std::isfinite(u) && std::isfinite(v) && u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
            ++valid_uv_cnt;
            if (bs::render::hannah_skin_detail::is_nac_uv(u, v)) {
              const float xm = ((u - bs::render::hannah_skin_detail::kNacUvCenterU) /
                                bs::render::hannah_skin_detail::kNacUvHalf) *
                               bs::render::hannah_skin_detail::kNacPatchRadiusMm;
              const float ym = ((v - bs::render::hannah_skin_detail::kNacUvCenterV) /
                                bs::render::hannah_skin_detail::kNacUvHalf) *
                               bs::render::hannah_skin_detail::kNacPatchRadiusMm;
              const float r_mm = std::hypot(xm, ym);
              if (px > 0.0f) {
                ++nac_uv_l;
                if (r_mm <= 4.5f) tip_max_z_l = std::max(tip_max_z_l, pz);
                else if (r_mm >= 20.0f && r_mm <= 28.0f) { rim_sum_z_l += pz; ++rim_cnt_l; }
              } else {
                ++nac_uv_r;
                if (r_mm <= 4.5f) tip_max_z_r = std::max(tip_max_z_r, pz);
                else if (r_mm >= 20.0f && r_mm <= 28.0f) { rim_sum_z_r += pz; ++rim_cnt_r; }
              }
            }
          } else {
            ++non_finite_cnt;
          }
        }
      }
    }

    const float elev_l_mm = (post_max_z_l - pre_max_z_l) * 1000.0f;
    const float elev_r_mm = (post_max_z_r - pre_max_z_r) * 1000.0f;
    const float tip_rel_l_mm = (rim_cnt_l > 0u && tip_max_z_l > -1e5f)
                                   ? (tip_max_z_l - static_cast<float>(rim_sum_z_l / static_cast<double>(rim_cnt_l))) * 1000.0f
                                   : 0.0f;
    const float tip_rel_r_mm = (rim_cnt_r > 0u && tip_max_z_r > -1e5f)
                                   ? (tip_max_z_r - static_cast<float>(rim_sum_z_r / static_cast<double>(rim_cnt_r))) * 1000.0f
                                   : 0.0f;

    std::printf("[MICRO-DISP %s] Torso verts=%zu->%zu tris=%zu->%zu | validUV=%zu nacUV(L/R)=%zu/%zu | "
                "apexElev(L/R)=%+.2f/%+.2fmm tipRelief=%+.2f/%+.2fmm bad=%zu\n",
                kEditionTag, nv_pre, nv_post, nt_pre, nt_post, valid_uv_cnt, nac_uv_l, nac_uv_r,
                elev_l_mm, elev_r_mm, tip_rel_l_mm, tip_rel_r_mm, non_finite_cnt);

    expect(non_finite_cnt == 0u && valid_uv_cnt == nv_post,
           "Post micro-displacement torso must have 100% finite positions, normals, and [0..1] UVs");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    expect(nv_post > nv_pre && nt_post > nt_pre,
           "FULL edition micro-displacement must locally subdivide bare 22y female NAC geometry");
    expect(nac_uv_l >= 24u && nac_uv_r >= 24u,
           "FULL edition micro-displacement must populate bilateral NAC UV islands on bare 22y female torso");
    expect(elev_l_mm >= 1.8f && elev_l_mm <= 12.0f && elev_r_mm >= 1.8f && elev_r_mm <= 12.0f,
           "FULL edition bare 22y female NAC must add non-zero realistic anterior elevation (1.8..12.0 mm)");
    expect(tip_rel_l_mm >= 1.5f && tip_rel_r_mm >= 1.5f,
           "FULL edition bare 22y female NAC papilla tip must project cleanly above peripheral areolar rim");
#else
    expect(nac_uv_l == 0u && nac_uv_r == 0u && nt_post == nt_pre &&
               std::fabs(elev_l_mm) < 0.05f && std::fabs(elev_r_mm) < 0.05f,
           "CENSORED edition micro-displacement must leave zero NAC UVs, zero NAC subdivision tris, and zero NAC elevation");
#endif

    bs::anatomy::AnatomyRealismOptions ropt_md{};
    ropt_md.context_label = "Hannah22yBarePostMicroDisp";
    ropt_md.emit_console_report = true;
    const auto rep_md = bs::anatomy::audit_anatomy_realism(sk_bare_md, bg_hannah, ropt_md);
    std::printf("[REALISM POST-MICRO-DISP %s] valid=%d score=%.1f/100 errs=%zu\n",
                kEditionTag, static_cast<int>(rep_md.valid_realism), rep_md.realism_score_0_100, rep_md.error_count);
    expect(rep_md.valid_realism && rep_md.realism_score_0_100 >= 85.0f,
           "Post micro-displacement bare 22y Hannah MUST pass all anatomical realism invariants cleanly");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All SOTA anatomical realism positive & adversarial defect gates PASSED (%s)!\n",
                kEditionTag);
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
