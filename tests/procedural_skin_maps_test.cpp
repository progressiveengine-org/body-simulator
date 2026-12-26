// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "anatomy/face_head_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"
#include "render/procedural_skin_maps.h"

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fails;
  }
}

uint8_t sample_ch(const std::vector<uint8_t>& rgba, int res, float u, float v, int ch) {
  const int x = std::clamp(static_cast<int>(std::lround(u * static_cast<float>(res - 1))), 0, res - 1);
  const int y = std::clamp(static_cast<int>(std::lround(v * static_cast<float>(res - 1))), 0, res - 1);
  return rgba[(static_cast<size_t>(y * res + x)) * 4u + static_cast<size_t>(ch)];
}

double region_mean(const std::vector<uint8_t>& rgba, int res, float u0, float u1, float v0, float v1, int ch) {
  const int x0 = std::clamp(static_cast<int>(std::floor(u0 * static_cast<float>(res))), 0, res - 1);
  const int x1 = std::clamp(static_cast<int>(std::ceil(u1 * static_cast<float>(res))), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(std::floor(v0 * static_cast<float>(res))), 0, res - 1);
  const int y1 = std::clamp(static_cast<int>(std::ceil(v1 * static_cast<float>(res))), 0, res - 1);
  double sum = 0.0;
  size_t cnt = 0u;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      sum += static_cast<double>(rgba[(static_cast<size_t>(y * res + x)) * 4u + static_cast<size_t>(ch)]) / 255.0;
      ++cnt;
    }
  }
  return cnt > 0u ? (sum / static_cast<double>(cnt)) : 0.0;
}

double region_std(const std::vector<uint8_t>& rgba, int res, float u0, float u1, float v0, float v1, int ch) {
  const double mu = region_mean(rgba, res, u0, u1, v0, v1, ch);
  const int x0 = std::clamp(static_cast<int>(std::floor(u0 * static_cast<float>(res))), 0, res - 1);
  const int x1 = std::clamp(static_cast<int>(std::ceil(u1 * static_cast<float>(res))), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(std::floor(v0 * static_cast<float>(res))), 0, res - 1);
  const int y1 = std::clamp(static_cast<int>(std::ceil(v1 * static_cast<float>(res))), 0, res - 1);
  double acc = 0.0;
  size_t cnt = 0u;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const double d = static_cast<double>(rgba[(static_cast<size_t>(y * res + x)) * 4u + static_cast<size_t>(ch)]) / 255.0 - mu;
      acc += d * d;
      ++cnt;
    }
  }
  return cnt > 0u ? std::sqrt(acc / static_cast<double>(cnt)) : 0.0;
}

bs::render::ProceduralSkinMapPack build_for_preset(
    bs::CharacterGenotypePreset preset, int face_res = 512, int eye_res = 256, float bilirubin = -1.0f) {
  bs::BodyGenome g{};
  const auto gt = bs::make_character_genotype_preset(preset);
  bs::apply_genotype_to_body_genome(g, gt);
  bs::physiology::SkinPhysiologyInput in{};
  if (bilirubin >= 0.0f) in.bilirubin_override_mg_dl = bilirubin;
  const auto skp = bs::physiology::evaluate_skin_physiology(g, gt, nullptr, in);
  bs::anatomy::FaceHeadBuildResult fr{};
  const auto gp = bs::evaluate_human_genotype(gt);
  fr.shader.iris_color = {gp.iris_rgb_linear[0], gp.iris_rgb_linear[1], gp.iris_rgb_linear[2], gp.iris_melanin_01};
  fr.shader.iris_params = {0.28f, 0.78f, 0.45f, 0.88f};
  fr.shader.face_marks = {gt.markings.eyebrow_scar_01, gt.markings.cheek_burn_scar_01,
                          std::clamp((static_cast<float>(g.age_years) - 24.0f) / 56.0f, 0.0f, 1.0f), 0.25f};
  const auto params = bs::render::build_procedural_skin_map_params(g, gt, skp, fr, face_res, eye_res);
  return bs::render::synthesize_procedural_skin_maps(params);
}

}  // namespace

int main() {
  // 1. Hannah Moeller (22F, Fitz II, freckles, clean female skin, green-hazel eyes)
  const auto hannah = build_for_preset(bs::CharacterGenotypePreset::HannahMoeller, 512, 256);
  check(hannah.face_res == 512 && hannah.eye_res == 256, "Hannah map dimensions exact");
  check(hannah.face_chromo_rgba.size() == 512u * 512u * 4u, "Hannah chromo buffer byte size");
  check(hannah.face_micro_rgba.size() == 512u * 512u * 4u, "Hannah micro buffer byte size");
  check(hannah.eye_iris_sclera_rgba.size() == 256u * 256u * 4u, "Hannah eye buffer byte size");

  // 2. Smooth 1536/512px Cupid's-bow vermilion lip mask centered at (0.50, 0.365) & 0 outside on cheeks/forehead!
  const double lip_ctr = region_mean(hannah.face_chromo_rgba, 512, 0.485f, 0.515f, 0.352f, 0.378f, 3);
  const double lip_out = region_mean(hannah.face_chromo_rgba, 512, 0.460f, 0.540f, 0.700f, 0.760f, 3);
  check(lip_ctr > 0.78, "Vermilion lip mask strongly active inside lips");
  check(lip_out < 0.01, "Vermilion lip mask cleanly zero on forehead");

  // 3. Zonal Sebaceous Pores & Micro-Cavity Specular Occlusion: nose/T-zone must have stronger micro-relief & sebum than eyelids!
  const double nose_sebum = region_mean(hannah.face_micro_rgba, 512, 0.480f, 0.520f, 0.460f, 0.495f, 3);
  const double cheek_sebum = region_mean(hannah.face_micro_rgba, 512, 0.585f, 0.625f, 0.450f, 0.500f, 3);
  const double nose_grad_std = region_std(hannah.face_micro_rgba, 512, 0.475f, 0.525f, 0.455f, 0.505f, 0);
  const double nose_occ = region_mean(hannah.face_micro_rgba, 512, 0.475f, 0.525f, 0.455f, 0.505f, 2);
  check(nose_sebum > cheek_sebum + 0.08, "T-zone nasal sebum exceeds lateral cheek");
  check(nose_grad_std > 0.04, "Non-trivial pore + cristae cutis Sobel micro-normal relief on nose");
  check(nose_occ < 0.94 && nose_occ > 0.40, "Micro-cavity specular occlusion active inside nasal pores/sulci");

  // 4. Male 5-o'clock beard follicular shadow (Kemal Keller) vs clean female chin (Hannah Moeller)!
  const auto kemal = build_for_preset(bs::CharacterGenotypePreset::KemalKeller, 512, 256);
  const double chin_foll_hannah = region_mean(hannah.face_chromo_rgba, 512, 0.470f, 0.530f, 0.220f, 0.300f, 2);
  const double chin_foll_kemal = region_mean(kemal.face_chromo_rgba, 512, 0.470f, 0.530f, 0.220f, 0.300f, 2);
  check(chin_foll_kemal > chin_foll_hannah + 0.12, "Male beard shadow significantly darker on chin/jaw than female");

  // 5. Maxim Walter diagonal left eyebrow scar (pale fibrotic core at u~0.552, v~0.658) & Nico Becker right cheek burn!
  const auto maxim = build_for_preset(bs::CharacterGenotypePreset::MaximWalter, 512, 256);
  const double brow_mel_maxim = static_cast<double>(sample_ch(maxim.face_chromo_rgba, 512, 0.552f, 0.658f, 0)) / 255.0;
  const double brow_mel_hannah = static_cast<double>(sample_ch(hannah.face_chromo_rgba, 512, 0.552f, 0.658f, 0)) / 255.0;
  check(brow_mel_maxim < brow_mel_hannah - 0.08, "Maxim healed fibrotic eyebrow scar shows hypopigmented core");

  const auto nico = build_for_preset(bs::CharacterGenotypePreset::NicoBecker, 512, 256);
  const double burn_hb_nico = region_mean(nico.face_chromo_rgba, 512, 0.408f, 0.444f, 0.476f, 0.508f, 1);
  const double burn_hb_maxim = region_mean(maxim.face_chromo_rgba, 512, 0.408f, 0.444f, 0.476f, 0.508f, 1);
  check(burn_hb_nico > burn_hb_maxim + 0.03, "Nico cheek electrical arc-burn plaque shows elevated vascular rim");

  // 6. Optical Eye Texture: dark black pupil center, colored fibrous iris, off-white sclera, upper-lid shadow & jaundice!
  const double pup_luma = (static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.50f, 0.50f, 0)) +
                           static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.50f, 0.50f, 1)) +
                           static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.50f, 0.50f, 2))) / (3.0 * 255.0);
  const double scl_luma = (static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.88f, 0.50f, 0)) +
                           static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.88f, 0.50f, 1)) +
                           static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.88f, 0.50f, 2))) / (3.0 * 255.0);
  const double lid_top = static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.50f, 0.82f, 3)) / 255.0;
  const double lid_bot = static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.50f, 0.25f, 3)) / 255.0;
  check(pup_luma < 0.05, "Optical eye pupil core is deep velvety black");
  check(scl_luma > 0.62, "Optical eye peripheral sclera is bright off-white");
  check(lid_top < lid_bot - 0.30, "Optical eye alpha channel encodes physical upper-eyelid shadow gradient");

  // 7. Clinical Jaundice hyperbilirubinemia shifts sclera strongly yellow (blue channel drops sharply!)
  const auto jaund = build_for_preset(bs::CharacterGenotypePreset::HannahMoeller, 256, 256, 12.0f);
  const double scl_b_norm = static_cast<double>(sample_ch(hannah.eye_iris_sclera_rgba, 256, 0.88f, 0.50f, 2)) / 255.0;
  const double scl_b_icter = static_cast<double>(sample_ch(jaund.eye_iris_sclera_rgba, 256, 0.88f, 0.50f, 2)) / 255.0;
  check(scl_b_icter < scl_b_norm - 0.25, "Clinical hyperbilirubinemia causes strong yellow scleral icterus");

  // 12. Oral stomion shadow sits strictly INSIDE the mouth (`u=0.50, v=0.349`), NEVER leaking as a horizontal
  //     slit across the lateral cheeks outside the oral commissures (`u=0.560, v=0.352`)!
  const double stom_in = static_cast<double>(sample_ch(hannah.face_chromo_rgba, 512, 0.500f, 0.349f, 2)) / 255.0;
  const double stom_out = static_cast<double>(sample_ch(hannah.face_chromo_rgba, 512, 0.560f, 0.352f, 2)) / 255.0;
  check(stom_in > 0.30 && stom_out < 0.22,
        "Oral stomion parting crease stays inside lips with zero cheek horizontal slit bleed");

  if (g_fails == 0) {
    std::printf("PASS: procedural_skin_maps_test (all 12 biophysical skin & optical eye checks passed)\n");
    return 0;
  }
  std::fprintf(stderr, "procedural_skin_maps_test: %d failures\n", g_fails);
  return 1;
}
