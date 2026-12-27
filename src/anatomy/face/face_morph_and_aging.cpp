// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Curated facial identity presets, FACS expression preset parser and the craniofacial
 * morph engine: 20 orthogonal identity axes, 14 physical action units, live gaze/lid
 * coupling, clinical phenotypes and the full geriatric soft-tissue aging sculpt.
 */
#include "anatomy/face/face_state.h"

namespace bs::anatomy {

using namespace face_detail;

FacialIdentityParams make_character_facial_identity(
    CharacterGenotypePreset preset, FacialExpressionFacs* out_resting_facs) noexcept {
  FacialIdentityParams id{};
  FacialExpressionFacs facs{};

  switch (preset) {
    case CharacterGenotypePreset::CanonicalFemale23:
      id.face_width = -0.10f;
      id.jaw_width = -0.15f;
      id.cheekbone_height = 0.15f;
      id.eye_size = 0.12f;
      id.upper_lip_fullness = 0.12f;
      id.lower_lip_fullness = 0.14f;
      break;

    case CharacterGenotypePreset::LukasWeber:
      // Photo-calibrated Reference Photo 1 proportions: athletic balanced Nordic oval-angular face,
      // calm deep-set expressive blue-grey eyes (`eye_size +0.34`, strong brow ridge & orbital depth),
      // crisp straight nasal dorsum, natural compact mouth width (`+0.14`, NOT wide flat slit!) & subtle closed smile!
      id.face_width = 0.02f;
      id.face_length = -0.14f;
      id.jaw_width = 0.18f;
      id.jaw_angle = 0.24f;
      id.chin_projection = 0.28f;
      id.cheekbone_height = 0.44f;
      id.cheekbone_width = 0.16f;
      id.brow_ridge = 0.58f;
      id.eye_depth = 0.54f;
      id.eye_size = 0.34f;
      id.eye_tilt = 0.06f;
      id.nose_bridge_height = 0.52f;
      id.nose_width = -0.34f;
      id.nose_length = 0.00f;
      id.nose_tip_tilt = 0.08f;
      id.mouth_width = 0.14f;
      id.upper_lip_fullness = 0.22f;
      id.lower_lip_fullness = 0.30f;
      id.ear_projection = -0.42f;
      facs.au4_brow_lowerer = 0.04f;
      facs.au7_lid_tightener = 0.00f;
      facs.au12_smile_l = 0.22f;
      facs.au12_smile_r = 0.24f;
      facs.au6_cheek_raiser = 0.04f;
      break;

    case CharacterGenotypePreset::ArtjomReichert:
      id.face_width = 0.24f;
      id.jaw_width = 0.56f;
      id.jaw_angle = 0.58f;
      id.chin_projection = 0.34f;
      id.cheekbone_width = 0.20f;
      id.brow_ridge = 0.38f;
      id.eye_depth = 0.26f;
      id.nose_width = 0.18f;
      facs.au4_brow_lowerer = 0.10f;
      break;

    case CharacterGenotypePreset::KemalKeller:
      id.face_width = 0.32f;
      id.jaw_width = 0.50f;
      id.jaw_angle = 0.38f;
      id.cheekbone_width = 0.30f;
      id.brow_ridge = 0.28f;
      id.nose_bridge_height = 0.36f;
      id.nose_width = 0.34f;
      id.nose_length = 0.16f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      // Warm broad Duchenne smile matching char_03_kemal_keller.jpg (sealed resting lips — zero CT mandible poke-through!)
      facs.au6_cheek_raiser = 0.52f;
      facs.au12_smile_l = 0.68f;
      facs.au12_smile_r = 0.68f;
      facs.au25_lips_part = 0.10f;
      facs.au26_jaw_drop = 0.03f;
      break;

    case CharacterGenotypePreset::MarekSchaefer:
      id.face_width = -0.18f;
      id.face_length = 0.06f;
      id.jaw_width = -0.16f;
      id.cheekbone_height = 0.22f;
      id.nose_tip_tilt = 0.18f;
      id.eye_size = 0.18f;
      facs.au12_smile_l = 0.26f;
      facs.au12_smile_r = 0.30f;
      facs.au6_cheek_raiser = 0.22f;
      facs.au14_dimpler = 0.42f;
      break;

    case CharacterGenotypePreset::AnnaHartmann:
      id.face_width = 0.14f;
      id.cheekbone_height = 0.24f;
      id.cheekbone_width = 0.26f;
      id.jaw_width = 0.06f;
      id.nose_bridge_height = 0.14f;
      id.upper_lip_fullness = -0.10f;
      id.lower_lip_fullness = -0.05f;
      // Warm gentle maternal Duchenne smile matching char_05_anna_hartmann.jpg
      facs.au6_cheek_raiser = 0.48f;
      facs.au12_smile_l = 0.50f;
      facs.au12_smile_r = 0.52f;
      break;

    case CharacterGenotypePreset::TimurEckhardt:
      id.face_width = 0.16f;
      id.cheekbone_height = 0.56f;
      id.cheekbone_width = 0.46f;
      id.jaw_width = 0.04f;
      id.eye_tilt = 0.38f;
      id.epicanthus_fold = 0.62f;
      id.nose_bridge_height = -0.18f;
      id.nose_width = 0.20f;
      id.upper_lip_fullness = 0.14f;
      facs.au6_cheek_raiser = 0.28f;
      facs.au12_smile_l = 0.28f;
      facs.au12_smile_r = 0.42f;
      break;

    case CharacterGenotypePreset::HannahMoeller:
      // Phase H10 0.3 mm 1:1 Blueprint Calibration (verified on bit-exact 3D shaded mesh over 5mm REF 2K grid):
      // clean balanced base driving Phase H10 C2 cheek/jaw/chin/lip/eye/nose/ear sculpt with zero morph conflicts!
      id.face_width = 0.00f;
      id.face_length = 0.00f;
      id.jaw_width = 0.00f;
      id.jaw_angle = 0.00f;
      id.chin_projection = 0.14f;
      id.cheekbone_height = 0.00f;
      id.cheekbone_width = 0.00f;
      id.eye_depth = 0.16f;
      id.eye_size = 0.10f;
      id.eye_tilt = 0.08f;
      id.nose_bridge_height = 0.32f;
      id.nose_width = -0.04f;
      id.nose_length = 0.46f;
      id.nose_tip_tilt = 0.10f;
      id.mouth_width = 0.00f;
      id.upper_lip_fullness = 0.00f;
      id.lower_lip_fullness = 0.00f;
      id.ear_projection = -0.18f;
      // Serene composed calm horizontal resting clinic expression matching Ref Photos 2, 3 & 2K transparent head scan
      facs.au1_inner_brow_raise = 0.00f;
      facs.au2_outer_brow_raise = 0.00f;
      facs.au4_brow_lowerer = 0.00f;
      facs.au6_cheek_raiser = 0.00f;
      facs.au12_smile_l = 0.00f;
      facs.au12_smile_r = 0.00f;
      break;

    case CharacterGenotypePreset::HeinrichEngelhardt:
      id.face_length = 0.28f;
      id.face_width = -0.06f;
      id.jaw_width = 0.24f;
      id.jaw_angle = 0.38f;
      id.chin_projection = 0.28f;
      id.brow_ridge = 0.48f;
      id.eye_depth = 0.64f;
      id.eye_size = -0.16f;
      id.nose_bridge_height = 0.40f;
      id.nose_length = 0.30f;
      id.upper_lip_fullness = -0.24f;
      id.lower_lip_fullness = -0.18f;
      id.ear_projection = 0.18f;
      // Serious experienced pathologist resting brow matching char_08_heinrich_engelhardt.jpg
      facs.au4_brow_lowerer = 0.30f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::JonasSchilling:
      id.face_length = 0.22f;
      id.face_width = -0.24f;
      id.jaw_width = -0.20f;
      id.cheekbone_height = 0.18f;
      id.nose_length = 0.14f;
      facs.au6_cheek_raiser = 0.24f;
      facs.au12_smile_l = 0.32f;
      facs.au12_smile_r = 0.32f;
      break;

    case CharacterGenotypePreset::MaximWalter:
      id.face_width = -0.06f;
      id.jaw_width = 0.26f;
      id.jaw_angle = 0.52f;
      id.cheekbone_height = 0.38f;
      id.brow_ridge = 0.40f;
      id.eye_depth = 0.40f;
      id.nose_bridge_height = 0.24f;
      facs.au4_brow_lowerer = 0.22f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::NicoBecker:
      id.face_length = 0.14f;
      id.face_width = -0.22f;
      id.jaw_width = -0.14f;
      id.jaw_angle = 0.34f;
      id.cheekbone_height = 0.38f;
      id.cheekbone_width = 0.18f;
      id.eye_depth = 0.32f;
      id.nose_bridge_height = 0.26f;
      // Characteristic asymmetric smirk matching char_11_nico_becker.jpg
      facs.au12_smile_l = 0.08f;
      facs.au12_smile_r = 0.38f;
      facs.au14_dimpler = 0.26f;
      break;

    case CharacterGenotypePreset::LeonDietrich:
      id.face_width = 0.02f;
      id.face_length = 0.06f;
      id.jaw_width = 0.24f;
      id.jaw_angle = 0.38f;
      id.cheekbone_height = 0.32f;
      id.brow_ridge = 0.26f;
      id.eye_depth = 0.28f;
      id.nose_bridge_height = 0.18f;
      facs.au4_brow_lowerer = 0.12f;
      facs.au7_lid_tightener = 0.22f;
      break;

    case CharacterGenotypePreset::FitzpatrickTypeI:
    case CharacterGenotypePreset::FitzpatrickTypeIII:
    case CharacterGenotypePreset::FitzpatrickTypeIV:
    case CharacterGenotypePreset::FitzpatrickTypeV:
      break;

    case CharacterGenotypePreset::FitzpatrickTypeVI:
      id.cheekbone_width = 0.24f;
      id.nose_bridge_height = -0.22f;
      id.nose_width = 0.44f;
      id.upper_lip_fullness = 0.42f;
      id.lower_lip_fullness = 0.48f;
      id.jaw_width = 0.18f;
      break;

    case CharacterGenotypePreset::KatjaLindemann:
      id.face_width = -0.08f;
      id.cheekbone_height = 0.28f;
      id.cheekbone_width = 0.14f;
      id.jaw_width = -0.16f;
      id.chin_projection = 0.10f;
      id.eye_size = 0.18f;
      id.upper_lip_fullness = 0.16f;
      id.lower_lip_fullness = 0.22f;
      facs.au6_cheek_raiser = 0.18f;
      facs.au12_smile_l = 0.26f;
      facs.au12_smile_r = 0.24f;
      break;

    case CharacterGenotypePreset::HannesVogt:
      id.face_width = 0.26f;
      id.jaw_width = 0.44f;
      id.jaw_angle = 0.50f;
      id.brow_ridge = 0.48f;
      id.eye_depth = 0.42f;
      id.nose_width = 0.24f;
      id.cheekbone_width = 0.22f;
      facs.au4_brow_lowerer = 0.16f;
      facs.au7_lid_tightener = 0.18f;
      break;

    case CharacterGenotypePreset::MalikOeztuerk:
      id.face_length = 0.12f;
      id.face_width = -0.14f;
      id.jaw_width = 0.08f;
      id.jaw_angle = 0.30f;
      id.cheekbone_height = 0.28f;
      id.brow_ridge = 0.24f;
      id.nose_bridge_height = 0.36f;
      id.nose_length = 0.18f;
      id.upper_lip_fullness = 0.20f;
      id.lower_lip_fullness = 0.24f;
      break;

    case CharacterGenotypePreset::OlafKramer:
      id.face_width = 0.42f;
      id.jaw_width = 0.64f;
      id.jaw_angle = 0.68f;
      id.chin_projection = 0.36f;
      id.brow_ridge = 0.60f;
      id.eye_depth = 0.52f;
      id.cheekbone_width = 0.40f;
      id.nose_width = 0.34f;
      facs.au7_lid_tightener = 0.24f;
      facs.au12_smile_l = 0.22f;
      facs.au12_smile_r = 0.14f;
      break;

    case CharacterGenotypePreset::SabineSova2:
      id.face_width = -0.06f;
      id.jaw_width = -0.22f;
      id.cheekbone_height = 0.32f;
      id.cheekbone_width = 0.20f;
      id.eye_size = 0.22f;
      id.nose_width = -0.16f;
      id.nose_tip_tilt = 0.24f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      facs.au6_cheek_raiser = 0.20f;
      facs.au12_smile_l = 0.28f;
      facs.au12_smile_r = 0.28f;
      break;

    case CharacterGenotypePreset::JensSova1:
      id.face_length = 0.14f;
      id.face_width = -0.16f;
      id.jaw_width = 0.12f;
      id.jaw_angle = 0.32f;
      id.cheekbone_height = 0.22f;
      id.nose_bridge_height = 0.22f;
      id.nose_width = -0.12f;
      break;
    case CharacterGenotypePreset::IngaRichter:
      id.face_length = 0.14f;
      id.face_width = -0.12f;
      id.jaw_width = 0.20f;
      id.jaw_angle = 0.34f;
      id.cheekbone_width = 0.38f;
      id.cheekbone_height = 0.34f;
      id.brow_ridge = 0.14f;
      id.nose_bridge_height = 0.22f;
      id.nose_width = -0.18f;
      id.upper_lip_fullness = -0.18f;
      id.lower_lip_fullness = -0.14f;
      facs.au4_brow_lowerer = 0.16f;
      break;
    case CharacterGenotypePreset::ViktorKowalski:
      id.face_width = 0.44f;
      id.jaw_width = 0.48f;
      id.cheekbone_width = 0.42f;
      id.brow_ridge = 0.46f;
      id.nose_width = 0.38f;
      id.nose_bridge_height = 0.16f;
      id.chin_projection = 0.32f;
      facs.au6_cheek_raiser = 0.18f;
      facs.au12_smile_l = 0.12f;
      facs.au12_smile_r = 0.12f;
      break;
    case CharacterGenotypePreset::MartaVogel:
      id.face_width = 0.08f;
      id.cheekbone_width = 0.28f;
      id.cheekbone_height = 0.26f;
      id.nose_tip_tilt = 0.14f;
      id.upper_lip_fullness = 0.14f;
      id.lower_lip_fullness = 0.16f;
      facs.au6_cheek_raiser = 0.22f;
      facs.au12_smile_l = 0.20f;
      facs.au12_smile_r = 0.20f;
      break;
    case CharacterGenotypePreset::DamirKovac:
      id.face_length = 0.22f;
      id.face_width = -0.06f;
      id.jaw_width = 0.32f;
      id.jaw_angle = 0.44f;
      id.cheekbone_width = 0.46f;
      id.brow_ridge = 0.48f;
      id.nose_bridge_height = 0.42f;
      id.nose_length = 0.18f;
      id.chin_projection = 0.34f;
      facs.au4_brow_lowerer = 0.22f;
      break;
    case CharacterGenotypePreset::MeiLinChen:
      id.face_width = 0.10f;
      id.face_length = -0.10f;
      id.jaw_width = -0.18f;
      id.cheekbone_width = 0.42f;
      id.cheekbone_height = 0.46f;
      id.epicanthus_fold = 0.86f;
      id.eye_tilt = 0.26f;
      id.nose_bridge_height = -0.34f;
      id.nose_width = 0.14f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.20f;
      break;
    case CharacterGenotypePreset::KarlHeinzBrenner:
      id.face_length = 0.18f;
      id.face_width = -0.14f;
      id.jaw_width = 0.18f;
      id.cheekbone_width = 0.36f;
      id.brow_ridge = 0.44f;
      id.eye_depth = 0.36f;
      id.nose_length = 0.22f;
      id.nose_bridge_height = 0.26f;
      id.upper_lip_fullness = -0.28f;
      id.lower_lip_fullness = -0.22f;
      facs.au4_brow_lowerer = 0.20f;
      break;
    case CharacterGenotypePreset::KlaraBergmann:
      id.face_length = -0.06f;
      id.face_width = -0.14f;
      id.jaw_width = -0.26f;
      id.cheekbone_height = 0.26f;
      id.eye_size = 0.24f;
      id.nose_width = -0.22f;
      id.nose_tip_tilt = 0.16f;
      id.upper_lip_fullness = 0.26f;
      id.lower_lip_fullness = 0.28f;
      break;
    case CharacterGenotypePreset::FriedrichVonLichtenberg:
      id.face_length = 0.30f;
      id.face_width = -0.24f;
      id.jaw_width = 0.16f;
      id.jaw_angle = 0.38f;
      id.cheekbone_width = 0.50f;
      id.cheekbone_height = 0.36f;
      id.brow_ridge = 0.42f;
      id.eye_depth = 0.34f;
      id.nose_bridge_height = 0.52f;
      id.nose_length = 0.24f;
      id.nose_width = -0.20f;
      id.chin_projection = 0.36f;
      facs.au4_brow_lowerer = 0.18f;
      break;
    case CharacterGenotypePreset::LinaBerger:
      id.face_length = -0.04f;
      id.face_width = -0.06f;
      id.jaw_width = -0.14f;
      id.cheekbone_width = 0.24f;
      id.cheekbone_height = 0.28f;
      id.eye_size = 0.20f;
      id.nose_width = -0.14f;
      id.nose_tip_tilt = 0.12f;
      id.upper_lip_fullness = 0.18f;
      id.lower_lip_fullness = 0.22f;
      facs.au12_smile_l = 0.22f;
      facs.au12_smile_r = 0.24f;
      facs.au6_cheek_raiser = 0.18f;
      break;
    case CharacterGenotypePreset::KiraNeumann:
      // Phase K1 1:1 Kira Neumann (`kira_port_grid.png` + `kira_face_grid.png` calibrated):
      // Heart-oval 21y European face, compact +105.5 mm chin, high athletic cheekbones, perky nose tip,
      // almond smiling eyes & radiant open-mouth Duchenne smile revealing crisp upper incisors!
      id.face_length = -0.14f;
      id.face_width = -0.10f;
      id.jaw_width = -0.24f;
      id.chin_projection = 0.14f;
      id.cheekbone_width = 0.24f;
      id.cheekbone_height = 0.36f;
      id.eye_size = 0.24f;
      id.eye_tilt = 0.14f;
      id.nose_width = -0.18f;
      id.nose_length = -0.10f;
      id.nose_tip_tilt = 0.22f;
      id.upper_lip_fullness = 0.16f;
      id.lower_lip_fullness = 0.28f;
      id.mouth_width = 0.26f;
      facs.au6_cheek_raiser = 0.56f;
      facs.au12_smile_l = 0.72f;
      facs.au12_smile_r = 0.76f;
      facs.au25_lips_part = 0.42f;
      facs.au26_jaw_drop = 0.16f;
      break;
  }

  // Stage 4.38 Biological Facial Micro-Asymmetry (2-4% natural human L/R resting variation on all 26 NPCs):
  // Subtle deterministic asymmetry in resting smile corners & brow carriage breaks uncanny CG mirror symmetry!
  const uint32_t pid = static_cast<uint32_t>(preset);
  if (pid >= static_cast<uint32_t>(CharacterGenotypePreset::LukasWeber) &&
      pid <= static_cast<uint32_t>(CharacterGenotypePreset::KiraNeumann)) {
    const float h1 = static_cast<float>((pid * 2654435761u) & 0xFFu) / 255.0f - 0.5f;
    const float h2 = static_cast<float>(((pid * 2246822519u) >> 8u) & 0xFFu) / 255.0f - 0.5f;
    const float smile_asym = h1 * 0.055f;
    facs.au12_smile_l = clamp01(facs.au12_smile_l + std::max(0.0f, smile_asym));
    facs.au12_smile_r = clamp01(facs.au12_smile_r + std::max(0.0f, -smile_asym));
    facs.au6_cheek_raiser = clamp01(facs.au6_cheek_raiser + std::fabs(h2) * 0.045f);
  }

  if (out_resting_facs != nullptr) {
    *out_resting_facs = facs;
  }
  return id;
}

bool parse_facial_expression_preset(std::string_view name, FacialExpressionFacs& out_facs) noexcept {
  out_facs = {};
  const std::string s = to_lower_slug(name);
  if (s == "neutral" || s == "calm") return true;
  if (s == "smile") {
    out_facs.au6_cheek_raiser = 0.35f;
    out_facs.au12_smile_l = 0.52f;
    out_facs.au12_smile_r = 0.52f;
    return true;
  }
  if (s == "duchenne" || s == "laugh") {
    out_facs.au6_cheek_raiser = 0.72f;
    out_facs.au12_smile_l = 0.85f;
    out_facs.au12_smile_r = 0.85f;
    out_facs.au25_lips_part = 0.48f;
    out_facs.au26_jaw_drop = 0.22f;
    return true;
  }
  if (s == "smirk") {
    out_facs.au12_smile_l = 0.08f;
    out_facs.au12_smile_r = 0.58f;
    out_facs.au14_dimpler = 0.35f;
    out_facs.au7_lid_tightener = 0.15f;
    return true;
  }
  if (s == "frown" || s == "stern") {
    out_facs.au4_brow_lowerer = 0.78f;
    out_facs.au7_lid_tightener = 0.32f;
    out_facs.au15_frown = 0.50f;
    return true;
  }
  if (s == "squint") {
    out_facs.au6_cheek_raiser = 0.45f;
    out_facs.au7_lid_tightener = 0.72f;
    out_facs.au4_brow_lowerer = 0.35f;
    return true;
  }
  if (s == "open_mouth" || s == "surprise") {
    out_facs.au1_inner_brow_raise = 0.65f;
    out_facs.au2_outer_brow_raise = 0.55f;
    out_facs.au25_lips_part = 0.80f;
    out_facs.au26_jaw_drop = 0.68f;
    return true;
  }
  return false;
}

}  // namespace bs::anatomy

namespace bs::anatomy::face_detail {

void FaceHeadState::apply_identity_and_facs_morph() {
  CharacterGenotypePreset cur_preset{};
  const bool parsed_preset = parse_character_genotype_preset(genotype.preset_id, cur_preset);
  const bool is_hannah_1to1 = (parsed_preset && cur_preset == CharacterGenotypePreset::HannahMoeller &&
                               opt.use_preset_identity);
  const bool is_kira_1to1   = (parsed_preset && cur_preset == CharacterGenotypePreset::KiraNeumann &&
                               opt.use_preset_identity);
  for (size_t i = 0; i < nv; ++i) {
    V3 p = pts[i];
    if (is_collar_v[i]) continue;
    float w_head_zone = 1.0f;
    if (p.y < eye_y - 0.020f * h_scale && !collar_rest_pts.empty()) {
      float best_c2 = collar_fade_max2;
      for (const auto& cp : collar_rest_pts) {
        const V3 diff = p - cp;
        const float d2 = dot3(diff, diff);
        if (d2 < best_c2) best_c2 = d2;
      }
      if (best_c2 < collar_fade_max2) {
        w_head_zone = smoothstep01(0.008f * h_scale, collar_fade_max, std::sqrt(best_c2));
      }
    }
    if (w_head_zone < 1e-4f) {
      pts[i] = p;
      continue;
    }

    const float w_jaw    = static_cast<float>(atlas->facs_weights[i * 8u + 0u]) / 255.0f;
    const float w_lid_up = static_cast<float>(atlas->facs_weights[i * 8u + 1u]) / 255.0f;
    const float w_lid_lo = static_cast<float>(atlas->facs_weights[i * 8u + 2u]) / 255.0f;
    const float w_brow   = static_cast<float>(atlas->facs_weights[i * 8u + 3u]) / 255.0f;
    const float w_cheek  = static_cast<float>(atlas->facs_weights[i * 8u + 4u]) / 255.0f;
    const float w_corner = static_cast<float>(atlas->facs_weights[i * 8u + 5u]) / 255.0f;
    const float w_lips   = static_cast<float>(atlas->facs_weights[i * 8u + 6u]) / 255.0f;
    const float w_ear    = static_cast<float>(atlas->facs_weights[i * 8u + 7u]) / 255.0f;

    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    const float ax = std::fabs(p.x);
    const float ant_mask = smoothstep01(head_c.z - 0.015f * h_scale, head_c.z + 0.045f * h_scale, p.z);

    // --- PART 1: 20 ORTHOGONAL CRANIOFACIAL IDENTITY AXES ---
    p.x *= (1.0f + 0.055f * clampf(id.face_width, -1.0f, 1.0f) * w_head_zone);
    const float fl_clamped = clampf(id.face_length, -1.0f, 1.0f);
    p.y += 0.010f * fl_clamped * w_head_zone * ((p.y - eye_y) / (0.11f * h_scale));
    // Targeted lower-third chin/mandible shortening when `face_length < 0` (fixes elongated chin while keeping forehead & eyes tall!)
    if (fl_clamped < -0.02f && p.y < nose_tip.y + 0.008f * h_scale) {
      const float lo_third = (1.0f - smoothstep01(chin_pt.y - 0.015f * h_scale, nose_tip.y + 0.008f * h_scale, p.y));
      p.y += (-fl_clamped) * 0.0255f * lo_third * w_head_zone * h_scale;
    }

    // Jaw width, mandibular angle & chin projection
    if (w_jaw > 0.02f) {
      const float jaw_lat = smoothstep01(0.022f * h_scale, 0.055f * h_scale, ax);
      const float chin_w = std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f)) *
                           (1.0f - smoothstep01(chin_pt.y, mouth_ctr.y - 0.005f * h_scale, p.y));
      p.x += sx * 0.0085f * clampf(id.jaw_width, -1.0f, 1.0f) * w_jaw * jaw_lat * h_scale;
      p.y -= 0.0045f * clampf(id.jaw_angle, -1.0f, 1.0f) * w_jaw * jaw_lat * h_scale;
      p.z += 0.0070f * clampf(id.chin_projection, -1.0f, 1.0f) * w_jaw * chin_w * h_scale;
    }

    // Zygomatic cheekbones (height + lateral prominence) & youthful anterior malar cheek cushion
    const float zyg_w = std::exp(-std::pow((ax - 0.052f * h_scale) / (0.024f * h_scale), 2.0f)) *
                        std::exp(-std::pow((p.y - (eye_y - 0.022f * h_scale)) / (0.022f * h_scale), 2.0f)) * ant_mask;
    if (zyg_w > 0.01f) {
      p.y += 0.0050f * clampf(id.cheekbone_height, -1.0f, 1.0f) * zyg_w * h_scale;
      p.x += sx * 0.0065f * clampf(id.cheekbone_width, -1.0f, 1.0f) * zyg_w * h_scale;
      p.z += 0.0050f * (0.6f * clampf(id.cheekbone_width, -1.0f, 1.0f) + 0.4f * clampf(id.cheekbone_height, -1.0f, 1.0f)) * zyg_w * h_scale;
    }
    if (genome.sex == BiologicalSex::Female && age_f < 42.0f && ant_mask > 0.25f && !is_hannah_1to1) {
      const float malar_pad = std::exp(-std::pow((ax - 0.034f * h_scale) / (0.019f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (eye_y - 0.025f * h_scale)) / (0.015f * h_scale), 2.0f)) *
                              (1.0f - clamp01((age_f - 26.0f) / 16.0f));
      p.z += 0.00125f * malar_pad * ant_mask * h_scale;
    }

    // Phase L&H-4.8 / L&H-5 Lean Youthful Facial Plane & V-Jaw Sculpting (crisp buccal hollow, slender lower
    // mandibular taper & sharp submental chin-to-neck underside tuck for lean 18-36y adults!)
    {
      const float bf_f = static_cast<float>(genome.metabolic.body_fat_fraction);
      const float lean_f = clamp01((0.255f - bf_f) / 0.080f) * (1.0f - clamp01((age_f - 32.0f) / 28.0f)) * w_head_zone;
      if (lean_f > 0.04f) {
        if (!is_hannah_1to1) {
          // Broad, silky sub-zygomatic buccal plane & balanced feminine mandibular oval
          const float buc_w = std::exp(-std::pow((ax - 0.046f * h_scale) / (0.030f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (mouth_ctr.y + 0.010f * h_scale)) / (0.032f * h_scale), 2.0f)) * ant_mask;
          const float low_jaw_w = (1.0f - smoothstep01(chin_pt.y - 0.008f * h_scale, mouth_ctr.y + 0.018f * h_scale, p.y)) *
                                  smoothstep01(0.016f * h_scale, 0.056f * h_scale, ax) * ant_mask;
          const float sex_slender = (genome.sex == BiologicalSex::Female) ? 0.58f : 0.48f;
          const float buc_scale = (genome.sex == BiologicalSex::Female) ? 0.0011f : 0.0010f;
          p.x -= sx * (buc_scale * buc_w + 0.0046f * low_jaw_w * sex_slender) * lean_f * h_scale;
          p.z -= (0.0007f * buc_w + 0.0011f * low_jaw_w * (genome.sex == BiologicalSex::Female ? 0.62f : 0.36f)) * lean_f * h_scale;
          if (genome.sex == BiologicalSex::Female && p.y > eye_y + 0.012f * h_scale) {
            const float dome_y = smoothstep01(eye_y + 0.028f * h_scale, eye_y + 0.105f * h_scale, p.y);
            p.y -= 0.0040f * dome_y * lean_f * h_scale;
            if (ax > 0.036f * h_scale) {
              const float temp_y = smoothstep01(eye_y + 0.012f * h_scale, eye_y + 0.054f * h_scale, p.y) *
                                   (1.0f - smoothstep01(eye_y + 0.095f * h_scale, eye_y + 0.125f * h_scale, p.y));
              const float temp_x = smoothstep01(0.036f * h_scale, 0.072f * h_scale, ax);
              p.x -= sx * 0.0038f * temp_y * temp_x * lean_f * h_scale;
            }
          }
          if (genome.sex == BiologicalSex::Female && p.y < mouth_ctr.y - 0.004f * h_scale &&
              p.y > chin_pt.y - 0.036f * h_scale) {
            const float sublab_y = (1.0f - smoothstep01(chin_pt.y + 0.004f * h_scale, mouth_ctr.y - 0.004f * h_scale, p.y)) *
                                   smoothstep01(chin_pt.y - 0.036f * h_scale, chin_pt.y - 0.006f * h_scale, p.y);
            const float chin_lat = 1.0f - smoothstep01(0.028f * h_scale, 0.068f * h_scale, ax);
            p.y += 0.0061f * sublab_y * chin_lat * lean_f * h_scale;
            const float chin_corner = std::exp(-std::pow((p.y - (chin_pt.y + 0.006f * h_scale)) / (0.013f * h_scale), 2.0f)) *
                                      smoothstep01(0.012f * h_scale, 0.026f * h_scale, ax) *
                                      (1.0f - smoothstep01(0.036f * h_scale, 0.054f * h_scale, ax)) * ant_mask;
            p.x -= sx * 0.0018f * chin_corner * lean_f * h_scale;
          }
        }
        // Crisp submental chin-to-neck underside tuck (carves real jawline shadow above neck without folding chin!)
        const float sub_y_hi = is_hannah_1to1 ? (chin_pt.y + 0.010f * h_scale) : (chin_pt.y + 0.014f * h_scale);
        if (p.y < sub_y_hi && p.y > chin_pt.y - 0.036f * h_scale && p.z > head_c.z) {
          const float sub_w = (1.0f - smoothstep01(0.016f * h_scale, (is_hannah_1to1 ? 0.058f : 0.062f) * h_scale, ax)) *
                              smoothstep01(chin_pt.y - 0.036f * h_scale, chin_pt.y - (is_hannah_1to1 ? 0.010f : 0.008f) * h_scale, p.y) *
                              (1.0f - smoothstep01(chin_pt.y + (is_hannah_1to1 ? -0.002f : 0.002f) * h_scale, sub_y_hi, p.y));
          p.y += (is_hannah_1to1 ? 0.0042f : 0.0068f) * lean_f * sub_w * h_scale;
          p.z -= (is_hannah_1to1 ? 0.0058f : 0.0068f) * lean_f * sub_w * h_scale;
        }
        // Graceful slender female cervical neck taper (`genome.sex == Female`, matches 96 mm REF neck width!)
        // Fades strictly to 0.0 BEFORE `neck_y_min + 20 mm` so head-to-torso neck seam stays 100% watertight!
        if (genome.sex == BiologicalSex::Female && p.y < chin_pt.y - 0.012f * h_scale && p.y > neck_y_min + 0.020f * h_scale) {
          const float nk_y = smoothstep01(neck_y_min + 0.020f * h_scale, neck_y_min + 0.056f * h_scale, p.y) *
                             (1.0f - smoothstep01(chin_pt.y - 0.028f * h_scale, chin_pt.y - 0.012f * h_scale, p.y));
          const float nk_lat = smoothstep01(0.022f * h_scale, 0.056f * h_scale, ax);
          p.x -= sx * (is_hannah_1to1 ? 0.0055f : 0.0068f) * lean_f * nk_y * nk_lat * h_scale;
        }
      }
    }

    // Brow ridge & orbital depth
    if (w_brow > 0.02f) {
      p.z += 0.0045f * clampf(id.brow_ridge, -1.0f, 1.0f) * w_brow * h_scale;
    }
    const float orb_w = std::exp(-std::pow((ax - eye_x) / (0.024f * h_scale), 2.0f)) *
                        std::exp(-std::pow((p.y - eye_y) / (0.018f * h_scale), 2.0f)) * ant_mask;
    if (orb_w > 0.01f) {
      p.z += eye_dz * orb_w;
      // Eye size & lateral canthal tilt + EDAR epicanthic fold
      const float lat_eye = smoothstep01(eye_x - 0.004f * h_scale, eye_x + 0.016f * h_scale, ax);
      const float med_eye = (1.0f - smoothstep01(eye_x - 0.018f * h_scale, eye_x - 0.003f * h_scale, ax)) *
                            smoothstep01(0.006f * h_scale, 0.016f * h_scale, ax);
      p.y += 0.0026f * clampf(id.eye_tilt, -1.0f, 1.0f) * lat_eye * (w_lid_up + w_lid_lo) * h_scale;
      // Bright open gently arched vertical palpebral aperture (compensates BFAC0001 male upper-lid low rest bias
      // so Lukas gets Ref 1's warm open expressive eyes & exposes the upper corneal dome for crisp sky catchlights!)
      const float eye_ctr_w = std::exp(-std::pow((ax - eye_x) / (0.0115f * h_scale), 2.0f));
      const float male_lid_open = (genome.sex == BiologicalSex::Male && id.eye_size > 0.15f)
                                      ? (0.0024f * eye_ctr_w * w_lid_up * clamp01((id.eye_size - 0.15f) / 0.30f))
                                      : 0.0f;
      const float lo_open_scale = (genome.sex == BiologicalSex::Female && id.eye_size > 0.0f) ? 0.50f : 1.0f;
      p.y += ((0.0044f + 0.0012f * eye_ctr_w) * clampf(id.eye_size, -1.0f, 1.0f) * (w_lid_up - w_lid_lo * lo_open_scale) + male_lid_open) * h_scale;
      // Subtle almond lateral taper + Phase H8 Crisp Outer & Inner Canthal Framing (`eyebrow_original_crop_2k.png`!):
      // Converges outer upper/lower lids into an acute gently upturned almond corner & tucks medial upper lid cleanly
      // over the lacrimal lake (eliminates rounded D-shaped outer corner & overly exposed bulbous inner canthus!)
      p.x += sx * 0.00045f * clampf(id.eye_size, -1.0f, 1.0f) * lat_eye * (w_lid_up + w_lid_lo) * h_scale;
      if (genome.sex == BiologicalSex::Female && age_f < 52.0f) {
        const float lat_canth = smoothstep01(eye_x + 0.0065f * h_scale, eye_x + 0.0155f * h_scale, ax);
        const float med_canth = (1.0f - smoothstep01(eye_x - 0.0155f * h_scale, eye_x - 0.0065f * h_scale, ax)) *
                                smoothstep01(0.0075f * h_scale, 0.0155f * h_scale, ax);
        p.y += (-0.00072f * lat_canth * w_lid_up + 0.00078f * lat_canth * w_lid_lo - 0.00058f * med_canth * w_lid_up) * h_scale;
        p.z += (0.00045f * med_canth * w_lid_up) * h_scale;
      }
      if (id.epicanthus_fold > 0.01f) {
        const float ef = clamp01(id.epicanthus_fold);
        p.y -= 0.0020f * ef * w_lid_up * med_eye * h_scale;
        p.z += 0.0016f * ef * w_lid_up * med_eye * h_scale;
      }
      // Phase L&H-10/H5/H8 Physical 3D Periorbital Relief: crisp youthful female double-fold supratarsal crease
      // (`-3.15 mm` narrow curved fold + `+1.90 mm` soft orbital roof overhang -> clean visible pretarsal lid strip!)
      // vs deeper male orbital socket (`-4.6 mm`)!
      const float lid_x_env = std::exp(-std::pow((ax - eye_x) / ((is_hannah_1to1 ? 0.0158f : 0.0168f) * h_scale), 2.0f));
      const float base_crease_y = (genome.sex == BiologicalSex::Male) ? 0.0074f : 0.0055f;
      const float crease_y = eye_y + (base_crease_y + (genome.sex == BiologicalSex::Male ? 0.0016f : 0.0013f) * std::sin(clamp01((ax - (eye_x - 0.012f * h_scale)) / (0.024f * h_scale)) * kPi)) * h_scale;
      const float sulc_sig = (genome.sex == BiologicalSex::Male) ? 0.0020f : 0.00145f;
      const float sulc_w = std::exp(-std::pow((p.y - crease_y) / (sulc_sig * h_scale), 2.0f)) * lid_x_env * (1.0f - 0.65f * clamp01(id.epicanthus_fold));
      const float med_sock = std::exp(-std::pow((ax - (eye_x - 0.011f * h_scale)) / (0.0095f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (eye_y + 0.0065f * h_scale)) / (0.0065f * h_scale), 2.0f));
      const float roof_off = (genome.sex == BiologicalSex::Male) ? 0.0042f : 0.0034f;
      const float roof_w = std::exp(-std::pow((p.y - (crease_y + roof_off * h_scale)) / (0.0030f * h_scale), 2.0f)) * lid_x_env * (0.55f + 0.45f * lat_eye);
      const float sulc_d = (genome.sex == BiologicalSex::Male) ? -0.00460f : (is_hannah_1to1 ? -0.00305f : -0.00315f);
      const float sock_d = (genome.sex == BiologicalSex::Male) ? -0.00240f : (is_hannah_1to1 ? -0.00105f : -0.00120f);
      const float roof_d = (genome.sex == BiologicalSex::Male) ? 0.00240f : (is_hannah_1to1 ? 0.00185f : 0.00190f);
      p.z += (sulc_d * sulc_w + sock_d * med_sock + roof_d * roof_w) * ant_mask * h_scale;
      // Phase H4/H10 Living Lower Eyelid Orbicularis Oculi Pretarsal Roll + Gentle Medial Tear-Trough:
      const float oo_roll = std::exp(-std::pow((ax - eye_x) / ((is_hannah_1to1 ? 0.0155f : 0.0145f) * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (eye_y - 0.0080f * h_scale)) / ((is_hannah_1to1 ? 0.0038f : 0.0032f) * h_scale), 2.0f)) *
                            (1.0f - 0.55f * clamp01((age_f - 45.0f) / 35.0f));
      const float tt_med = is_hannah_1to1
                               ? (std::exp(-std::pow((ax - (eye_x - 0.005f * h_scale)) / (0.0140f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((p.y - (eye_y - 0.0155f * h_scale)) / (0.0050f * h_scale), 2.0f)) *
                                  (1.0f - clamp01(w_lid_lo * 1.4f)))
                               : 0.0f;
      p.z += ((is_hannah_1to1 ? 0.00075f : 0.00085f) * oo_roll - 0.00055f * tt_med) * ant_mask * h_scale;
      if (genome.sex == BiologicalSex::Female && age_f < 48.0f && !is_hannah_1to1) {
        const float lo_almond = eye_ctr_w * w_lid_lo * (1.0f - 0.40f * lat_eye);
        p.y += 0.00055f * lo_almond * h_scale;
      }
    }

    // Nasal bridge, alar width, length, tip tilt & crisp 3D alar-facial groove + bony dorsal ridge highlight!
    const float nose_br = std::exp(-std::pow(ax / (0.015f * h_scale), 2.0f)) *
                          smoothstep01(nose_tip.y - 0.008f * h_scale, eye_y + 0.004f * h_scale, p.y) *
                          (1.0f - smoothstep01(eye_y + 0.004f * h_scale, eye_y + 0.020f * h_scale, p.y)) * ant_mask;
    const float nose_al = std::exp(-std::pow((p.y - nose_tip.y) / (0.016f * h_scale), 2.0f)) *
                          std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f)) * ant_mask;
    if (nose_br > 0.01f || nose_al > 0.01f) {
      const float nw_c = clampf(id.nose_width, -1.0f, 1.0f);
      p.z += 0.0052f * clampf(id.nose_bridge_height, -1.0f, 1.0f) * nose_br * h_scale;
      // Refine BOTH bony nasal bridge sidewall width AND alar nostril width (eliminates boxy straight tube nose!)
      p.x += sx * 0.0028f * nw_c * nose_br * smoothstep01(0.002f * h_scale, 0.012f * h_scale, ax) * h_scale;
      p.x += sx * 0.0052f * nw_c * nose_al * smoothstep01(0.003f * h_scale, 0.014f * h_scale, ax) * h_scale;
      p.y -= 0.0062f * clampf(id.nose_length, -1.0f, 1.0f) * nose_al * h_scale;
      p.y += 0.0038f * clampf(id.nose_tip_tilt, -1.0f, 1.0f) * nose_al * (1.0f - smoothstep01(0.006f * h_scale, 0.016f * h_scale, ax)) * h_scale;
      // Crisp anatomical alar-facial sulcus at true 34 mm alar border (`ax = 16.8 mm`), subtle concave nasion
      // transition between eyes & twin lower-lateral tip cartilage highlight domes (1:1 8K Hannah!)
      const float alar_groove = std::exp(-std::pow((ax - 0.0168f * h_scale) / (0.0030f * h_scale), 2.0f)) *
                                std::exp(-std::pow((p.y - (nose_tip.y + 0.0005f * h_scale)) / (0.0062f * h_scale), 2.0f));
      const float nasion_dip = std::exp(-std::pow(ax / (0.0085f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (eye_y + 0.0015f * h_scale)) / (0.0052f * h_scale), 2.0f));
      const float dorsal_crest = std::exp(-std::pow(ax / (0.0044f * h_scale), 2.0f)) * nose_br * (1.0f - 0.70f * nasion_dip);
      const float tip_dome = std::exp(-std::pow((ax - 0.0038f * h_scale) / (0.0036f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (nose_tip.y + 0.0015f * h_scale)) / (0.0045f * h_scale), 2.0f));
      // Phase H4/H5/H8/H13 Smooth Spherical Nasal Tip Lobule, Projecting Columella & Strictly Downward Nostril Arches!
      // Keep `nost_3d` strictly on the inferior nostril openings (`y = nose_tip.y - 7.8 mm`, gated `< nose_tip.y - 4.4 mm`)
      // so the anterior nasal tip lobule stays 100% plump, smooth & convex (eliminates twin supratip dents on 8K audit!)
      const float nost_gate = 1.0f - smoothstep01(nose_tip.y - 0.0056f * h_scale, nose_tip.y - 0.0034f * h_scale, p.y);
      const float nost_3d = std::exp(-std::pow((ax - 0.0088f * h_scale) / (0.0036f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (nose_tip.y - 0.0076f * h_scale)) / (0.0030f * h_scale), 2.0f)) *
                            nost_gate;
      const float tip_lobule = std::exp(-std::pow(ax / (0.0072f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (nose_tip.y - 0.0006f * h_scale)) / (0.0052f * h_scale), 2.0f));
      const float alar_arch = std::exp(-std::pow((ax - 0.0148f * h_scale) / (0.0038f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (nose_tip.y - 0.0020f * h_scale)) / (0.0048f * h_scale), 2.0f));
      const float columella = std::exp(-std::pow(ax / (0.0032f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (nose_tip.y - 0.0068f * h_scale)) / (0.0038f * h_scale), 2.0f));
      p.z += (-0.00225f * alar_groove - 0.00110f * nasion_dip + 0.00155f * dorsal_crest + 0.00085f * tip_dome +
              0.00115f * tip_lobule - 0.00285f * nost_3d + 0.00135f * alar_arch + 0.00160f * columella) * ant_mask * h_scale;
      p.y += (0.00085f * nost_3d - 0.00095f * columella) * ant_mask * h_scale;
      p.x += sx * (0.00105f * alar_arch - 0.00085f * dorsal_crest * smoothstep01(0.002f * h_scale, 0.009f * h_scale, ax)) * ant_mask * h_scale;
    }

    // Upper/lower lip fullness, sculpted philtrum dimple + Cupid's bow + mentolabial sulcus & mouth width
    // (Hannah 1:1 sculpt applies clean non-overlapping lip/philtrum/nasolabial relief in Phase H10 directly below!)
    if (w_lips > 0.02f && !is_hannah_1to1) {
      const float is_up_lip = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.004f * h_scale, p.y);
      const float is_lo_lip = 1.0f - is_up_lip;
      // Subtle sculpted Cupid's bow peaks & delicate central tubercle (horizontal serene resting mouth, zero V-dip!)
      const float bow_peak = std::exp(-std::pow((ax - 0.0062f * h_scale) / (0.0042f * h_scale), 2.0f));
      const float bow_dip  = std::exp(-std::pow(ax / (0.0036f * h_scale), 2.0f));
      const float lat_lip_taper = smoothstep01(0.015f * h_scale, 0.028f * h_scale, ax);
      // Phase H4/H8 Delicate Natural Female Upper Lip Contour + Clean Lateral Corner Taper!
      const float fine_up = (genome.sex == BiologicalSex::Female && id.upper_lip_fullness <= 0.15f) ? -0.00075f : 0.0f;
      p.z += (0.0034f * clampf(id.upper_lip_fullness, -1.0f, 1.0f) + 0.00092f * bow_peak + fine_up * 0.60f - 0.00065f * lat_lip_taper) * w_lips * is_up_lip * h_scale;
      p.y += (0.0018f * clampf(id.upper_lip_fullness, -1.0f, 1.0f) + 0.00098f * bow_peak - 0.00032f * bow_dip + fine_up) * w_lips * is_up_lip * h_scale;
      p.z += (0.0036f * clampf(id.lower_lip_fullness, -1.0f, 1.0f) + 0.00080f * std::exp(-std::pow(ax / (0.014f * h_scale), 2.0f)) - 0.00060f * lat_lip_taper) * w_lips * is_lo_lip * h_scale;
      p.y -= (0.0020f * clampf(id.lower_lip_fullness, -1.0f, 1.0f) * (1.0f - 0.30f * lat_lip_taper)) * w_lips * is_lo_lip * h_scale;
      p.x += sx * 0.0128f * clampf(id.mouth_width, -1.0f, 1.0f) * w_lips * smoothstep01(0.004f * h_scale, 0.024f * h_scale, ax) * h_scale;
      // Gentle resting closed-lip horizontal stomion contact seal when mouth is closed (eliminates V-shaped center dip!)
      if (facs.au25_lips_part < 0.02f && facs.au26_jaw_drop < 0.02f) {
        const float near_stom = std::exp(-std::pow((p.y - mouth_ctr.y) / (0.0064f * h_scale), 2.0f)) *
                                (1.0f - smoothstep01(0.025f * h_scale, 0.040f * h_scale, ax));
        p.y += (mouth_ctr.y - p.y) * 0.56f * near_stom * w_lips;
      }
      // Subtle 1:1 vertical oral seat for slender adult female proportions (`v187` 10mm grid: moves mouth `-2.4 mm`
      // from `+60 mm` down onto exact REF `+65 mm` without shifting chin menton at `+104 mm`!)
      if (genome.sex == BiologicalSex::Female && age_f < 50.0f) {
        p.y -= 0.0024f * clamp01(w_lips + 0.55f * w_corner) * h_scale;
      }
    }
    // Anatomical 3D philtrum dimple & twin columns (between subnasale and Cupid's bow) + mentolabial chin crease!
    if (ant_mask > 0.30f && ax < 0.024f * h_scale && !is_hannah_1to1) {
      const float phil_y = std::exp(-std::pow((p.y - (mouth_ctr.y + 0.0135f * h_scale)) / (0.0065f * h_scale), 2.0f));
      if (phil_y > 0.02f) {
        const float phil_dimple = std::exp(-std::pow(ax / (0.0036f * h_scale), 2.0f));
        const float phil_cols   = std::exp(-std::pow((ax - 0.0058f * h_scale) / (0.0028f * h_scale), 2.0f));
        p.z += (0.00078f * phil_cols - 0.00086f * phil_dimple) * phil_y * ant_mask * h_scale;
      }
      const float ml_y = std::exp(-std::pow((p.y - (mouth_ctr.y - 0.0155f * h_scale)) / (0.0052f * h_scale), 2.0f));
      if (ml_y > 0.02f) {
        const float ml_x = std::exp(-std::pow(ax / (0.016f * h_scale), 2.0f));
        p.z -= 0.00145f * ml_y * ml_x * ant_mask * h_scale;
      }
    }
    // Phase H4 Subtle Youthful Nasolabial Plane Transition (cheek fat pad gently meeting upper-lip plane!)
    if (ant_mask > 0.35f && ax > 0.014f * h_scale && ax < 0.044f * h_scale && !is_hannah_1to1 &&
        p.y > mouth_ctr.y - 0.006f * h_scale && p.y < nose_tip.y + 0.004f * h_scale) {
      const float nl_t = clamp01((nose_tip.y - p.y) / std::max(0.015f * h_scale, nose_tip.y - mouth_ctr.y));
      const float nl_x_ref = (0.0185f + 0.0145f * nl_t) * h_scale;
      const float nl_line = std::exp(-std::pow((ax - nl_x_ref) / (0.0042f * h_scale), 2.0f)) * std::sin(nl_t * kPi);
      const float nl_cheek = std::exp(-std::pow((ax - (nl_x_ref + 0.0065f * h_scale)) / (0.0075f * h_scale), 2.0f)) * std::sin(nl_t * kPi);
      p.z += (-0.00068f * nl_line + 0.00052f * nl_cheek) * ant_mask * h_scale;
    }
    // Phase H2 Graceful Adult Cervical SCM Tendon Relief + Suprasternal (Jugular) Notch above collarbone!
    if (p.y < chin_pt.y - 0.026f * h_scale && p.y > neck_y_min + 0.018f * h_scale &&
        p.z > head_c.z - 0.006f * h_scale && ax < 0.062f * h_scale) {
      const float scm_v = smoothstep01(neck_y_min + 0.018f * h_scale, neck_y_min + 0.040f * h_scale, p.y) *
                          (1.0f - smoothstep01(chin_pt.y - 0.044f * h_scale, chin_pt.y - 0.026f * h_scale, p.y)) * w_head_zone;
      const float y_frac = clamp01((p.y - neck_y_min) / std::max(0.03f * h_scale, chin_pt.y - neck_y_min));
      // Sternocleidomastoid tendons converge diagonally in a graceful V toward the medial clavicles!
      const float scm_x_ref = (0.011f + 0.034f * y_frac) * h_scale;
      const float scm_ridge = std::exp(-std::pow((ax - scm_x_ref) / (0.0075f * h_scale), 2.0f));
      const float jug_notch = std::exp(-std::pow(ax / (0.0115f * h_scale), 2.0f)) *
                              (1.0f - smoothstep01(0.18f, 0.56f, y_frac));
      const float scm_amp = (1.0f - 0.45f * clamp01((age_f - 55.0f) / 35.0f)) * ant_mask;
      p.z += (0.00145f * scm_ridge - 0.00220f * jug_notch) * scm_v * scm_amp * h_scale;
    }
    // Crisp recessed 3D oral commissure dimples at mouth corners (gives closed lips authentic sculptural corner shadow!)
    if (w_corner > 0.04f && ant_mask > 0.30f && !is_hannah_1to1) {
      const float comm_d = std::exp(-std::pow((p.y - mouth_ctr.y) / (0.0044f * h_scale), 2.0f)) *
                           smoothstep01(0.018f * h_scale, 0.025f * h_scale, ax) *
                           (1.0f - smoothstep01(0.032f * h_scale, 0.042f * h_scale, ax));
      p.z -= 0.00205f * comm_d * w_corner * ant_mask * h_scale;
    }

    // Bilateral auricular projection & 1:1 millimeter-calibrated ear height (`v186_ear_position_audit.png`!):
    // Legacy `+9.5..+14.5 mm` w_ear lift pushed ears +6..+12 mm too high and sheared the upper helix into a dark fold!
    // Gentle `+1.5 mm` seat locks helix top to `y=-5 mm` and earlobe to `y=+45 mm` (nasal base) 1:1 with 2K ref!
    if (w_ear > 0.02f) {
      const float ear_tuck = (genome.sex == BiologicalSex::Female) ? 0.0014f : 0.0018f;
      p.x += sx * (0.0055f * clampf(id.ear_projection, -1.0f, 1.0f) - ear_tuck) * w_ear * h_scale;
      p.y += 0.0015f * w_ear * (1.0f - clamp01((age_f - 30.0f) / 40.0f)) * h_scale;
      // Phase H4/H7 Sculpted Auricular Pinna Relief: crisp rolled outer helix rim + recessed concha bowl shadow!
      const float ear_dy = (p.y - (eye_y - 0.020f * h_scale)) / (0.025f * h_scale);
      const float ear_dz = (p.z - (head_c.z - 0.022f * h_scale)) / (0.015f * h_scale);
      const float ear_r = std::hypot(ear_dy, ear_dz);
      const float helix_rim = std::exp(-std::pow((ear_r - 0.96f) / 0.22f, 2.0f)) * smoothstep01(-0.8f, 0.3f, ear_dy);
      const float concha_dip = std::exp(-std::pow(ear_r / 0.46f, 2.0f));
      p.x += sx * (0.00135f * helix_rim - 0.00185f * concha_dip) * w_ear * h_scale;
    }

    // Phase H10 Sub-Millimeter 1:1 Hannah Craniofacial Sculpt (bit-exact C++ 3D-shaded verified over 5mm REF 2K grid:
    // ZERO chin fold / ZERO gingiva poke-through / ZERO jaw pinch! Full youthful malar cheek apples, soft oval jaw,
    // exact +110.5 mm rounded chin, asymmetric nasolabial cheek roll, 29.5x10.5 mm almond eyes, 51.7 mm lips on exact
    // +72.0 mm straight stomion with forward plump lower-lip cushion, sculpted philtrum, mentolabial sulcus & 1:1 ears!)
    if (is_hannah_1to1) {
      const float dy_eye = eye_y - p.y;  // positive downward from eye line (meters)
      const float jaw_z_env = smoothstep01(head_c.z - 0.035f * h_scale, head_c.z + 0.020f * h_scale, p.z);
      const float chin_z_env = smoothstep01(head_c.z + 0.010f * h_scale, head_c.z + 0.048f * h_scale, p.z);

      // 1. Phase H14 1:1 REF Silhouette (IPD-aligned Truth Audit!):
      //    Slender European long-oval face: trims bulbous upper-mid cheek/zygoma/temples (-4.8 mm/side), restores soft
      //    adult mandibular jaw corners (-3.6 mm vs over-carved -8.6 mm), rounds chin (-2.6 mm vs sharp V-pinch -7.4 mm),
      //    and slims lateral neck cleanly!
      const float malar_apple = std::exp(-std::pow((ax - 0.036f * h_scale) / (0.021f * h_scale), 2.0f)) *
                                std::exp(-std::pow((dy_eye - 0.026f * h_scale) / (0.018f * h_scale), 2.0f)) *
                                ant_mask * (1.0f - w_ear);
      const float sub_malar = std::exp(-std::pow((ax - 0.046f * h_scale) / (0.021f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_eye - 0.060f * h_scale) / (0.020f * h_scale), 2.0f)) *
                              ant_mask * (1.0f - w_ear);
      p.z += (0.0034f * malar_apple - 0.0012f * sub_malar) * h_scale;

      // Trim wide lateral temple/zygoma/mid-cheek contour (`dy = -32..+46 mm`) inward -4.8 mm to match REF long-oval!
      const float zyg_slim = smoothstep01(-0.042f * h_scale, -0.015f * h_scale, dy_eye) *
                             (1.0f - smoothstep01(0.040f * h_scale, 0.066f * h_scale, dy_eye)) *
                             smoothstep01(0.042f * h_scale, 0.064f * h_scale, ax) *
                             jaw_z_env * (1.0f - w_ear) * w_head_zone;
      p.x -= sx * 0.0048f * zyg_slim * h_scale;

      // Soft natural adult mandibular jaw contour (preserves gentle gonial corner at lip level; zero triangle pinch!)
      const float jaw_soft = smoothstep01(0.048f * h_scale, 0.082f * h_scale, dy_eye) *
                             (1.0f - smoothstep01(0.114f * h_scale, 0.146f * h_scale, dy_eye)) *
                             smoothstep01(0.020f * h_scale, 0.052f * h_scale, ax) *
                             jaw_z_env * (1.0f - w_ear) * w_head_zone;
      p.x -= sx * 0.0038f * jaw_soft * h_scale;
      const float chin_seat = smoothstep01(0.084f * h_scale, 0.106f * h_scale, dy_eye) *
                              (1.0f - smoothstep01(0.128f * h_scale, 0.150f * h_scale, dy_eye)) *
                              chin_z_env * w_head_zone;
      // Exact +108.5 mm calm rounded feminine oval chin (no sharp elfin V-point!)
      const float chin_v_round = std::exp(-std::pow(ax / (0.024f * h_scale), 2.0f));
      const float chin_side_pad = std::exp(-std::pow((ax - 0.018f * h_scale) / (0.011f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((dy_eye - 0.102f * h_scale) / (0.011f * h_scale), 2.0f)) * ant_mask;
      p.y += (0.0062f - 0.0008f * chin_v_round) * chin_seat * h_scale;
      p.x -= sx * 0.0026f * chin_seat * smoothstep01(0.012f * h_scale, 0.038f * h_scale, ax) * h_scale;
      p.x += sx * 0.0018f * chin_side_pad * h_scale;
      // Slender feminine lateral neck taper + subtle anterior sternocleidomastoid sculpting (`dy > 118 mm`)
      const float neck_slim = smoothstep01(0.114f * h_scale, 0.140f * h_scale, dy_eye) *
                              smoothstep01(0.022f * h_scale, 0.050f * h_scale, ax) * (1.0f - w_head_zone * 0.30f);
      p.x -= sx * 0.0054f * neck_slim * h_scale;

      // 2. Natural Subtle Asymmetric Nasolabial Cheek Roll & Smile-Line (`ax = 19.5 mm @ +44 -> 35.5 mm @ +72`)!
      const float nl_y_env = smoothstep01(0.042f * h_scale, 0.052f * h_scale, dy_eye) *
                             (1.0f - smoothstep01(0.070f * h_scale, 0.082f * h_scale, dy_eye)) * ant_mask;
      if (nl_y_env > 0.01f && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
        const float nl_t = clamp01((dy_eye - 0.044f * h_scale) / (0.032f * h_scale));
        const float nl_x_ref = (0.0195f + 0.0160f * std::pow(nl_t, 0.80f)) * h_scale;
        const float nl_asym = (sx > 0.0f) ? 1.30f : 0.85f;
        const float nl_groove = std::exp(-std::pow((ax - nl_x_ref) / (0.0036f * h_scale), 2.0f)) * nl_y_env * nl_asym;
        const float nl_pad = std::exp(-std::pow((ax - (nl_x_ref + 0.0068f * h_scale)) / (0.0082f * h_scale), 2.0f)) * nl_y_env;
        p.z += (-0.00110f * nl_groove + 0.00105f * nl_pad) * h_scale;
      }

      // 3. Phase H14 Expressive Wide Almond Eyes (+2.4 mm horizontal fissure width & crisp acute inner canthus V!)
      const float lid_mask = clamp01(w_lid_up + w_lid_lo);
      const float med_pull = std::exp(-std::pow((ax - (eye_x - 0.012f * h_scale)) / (0.0088f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - eye_y) / (0.012f * h_scale), 2.0f)) * ant_mask;
      const float lat_pull = std::exp(-std::pow((ax - (eye_x + 0.013f * h_scale)) / (0.0095f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - eye_y) / (0.012f * h_scale), 2.0f)) * ant_mask;
      p.x -= sx * 0.0044f * med_pull * (0.45f + 0.55f * lid_mask) * h_scale;
      p.y -= 0.00085f * med_pull * lid_mask * h_scale;  // Crisp gently downturned medial canthus lacrimal V!
      p.x += sx * 0.0024f * lat_pull * (0.45f + 0.55f * lid_mask) * h_scale;
      const float up_arch = std::exp(-std::pow((ax - (eye_x - 0.0005f * h_scale)) / (0.0110f * h_scale), 2.0f));
      p.y += (0.00195f * up_arch * w_lid_up + 0.00060f * up_arch * w_lid_lo) * h_scale;
      // Phase H13 Anatomical Lateral Canthus Upper-Over-Lower Lid Overlap (`eyebrow+rheum_8k.jpg` Panel 2!):
      const float lat_over = smoothstep01(eye_x + 0.007f * h_scale, eye_x + 0.0145f * h_scale, ax) *
                             std::exp(-std::pow((p.y - eye_y) / (0.0075f * h_scale), 2.0f)) * ant_mask;
      p.z += (0.00095f * w_lid_up - 0.00045f * w_lid_lo) * lat_over * h_scale;
      p.y -= 0.00040f * w_lid_up * lat_over * h_scale;

      // 4. Phase H14 Exact Wide 55.5 mm Composed Horizontal Lips (`v190` Truth Audit: widens narrow 43 mm pout +6.4 mm/side!)
      //    + sleeker vertical lip height, crisp straight horizontal stomion & subtle rounded chin cushion!
      const float m_block = std::exp(-std::pow((dy_eye - 0.074f * h_scale) / (0.022f * h_scale), 2.0f)) *
                            (1.0f - smoothstep01(0.036f * h_scale, 0.060f * h_scale, ax)) * ant_mask;
      p.y += 0.0053f * m_block * h_scale;
      const float m_y_live = eye_y - 0.069f * h_scale;
      const float m_w_env = std::exp(-std::pow((p.y - m_y_live) / (0.014f * h_scale), 2.0f)) *
                            smoothstep01(0.004f * h_scale, 0.022f * h_scale, ax) *
                            (1.0f - smoothstep01(0.034f * h_scale, 0.054f * h_scale, ax)) * ant_mask;
      p.x += sx * 0.0036f * m_w_env * h_scale;
      if (facs.au25_lips_part < 0.02f && facs.au26_jaw_drop < 0.02f && w_lips > 0.02f) {
        const float stom_seal = std::exp(-std::pow((p.y - m_y_live) / (0.0042f * h_scale), 2.0f)) *
                                (1.0f - smoothstep01(0.024f * h_scale, 0.038f * h_scale, ax)) * ant_mask * w_lips;
        p.y += (m_y_live - p.y) * 0.36f * stom_seal;
        // Gently slim tall upper & lower vermilion cushions to match sleek wide composed REF lips!
        const float up_slim = smoothstep01(m_y_live + 0.0015f * h_scale, m_y_live + 0.0078f * h_scale, p.y) *
                              (1.0f - smoothstep01(m_y_live + 0.0110f * h_scale, m_y_live + 0.0170f * h_scale, p.y)) *
                              ant_mask * w_lips;
        const float lo_slim = smoothstep01(m_y_live - 0.0020f * h_scale, m_y_live - 0.0095f * h_scale, p.y) *
                              (1.0f - smoothstep01(m_y_live - 0.0120f * h_scale, m_y_live - 0.0185f * h_scale, p.y)) *
                              ant_mask * w_lips;
        p.y += (-0.00135f * up_slim + 0.00110f * lo_slim) * h_scale;
      }
      if (ant_mask > 0.25f && ax < 0.048f * h_scale && p.y < eye_y - 0.048f * h_scale) {
        const float up_lip_3d = std::exp(-std::pow((p.y - (m_y_live + 0.0036f * h_scale)) / (0.0030f * h_scale), 2.0f)) *
                                std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
        const float lo_lip_3d = std::exp(-std::pow((p.y - (m_y_live - 0.0044f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                                std::exp(-std::pow(ax / (0.0195f * h_scale), 2.0f)) * ant_mask;
        const float lo_cleft  = std::exp(-std::pow((p.y - (m_y_live - 0.0046f * h_scale)) / (0.0038f * h_scale), 2.0f)) *
                                std::exp(-std::pow(ax / (0.0024f * h_scale), 2.0f)) * ant_mask;
        const float bow_col   = std::exp(-std::pow((p.y - (m_y_live + 0.0118f * h_scale)) / (0.0062f * h_scale), 2.0f)) * ant_mask;
        const float phil_cols = (std::exp(-std::pow((ax - 0.0052f * h_scale) / (0.0023f * h_scale), 2.0f)) -
                                 0.95f * std::exp(-std::pow(ax / (0.0030f * h_scale), 2.0f))) * bow_col;
        const float comm_pkt  = std::exp(-std::pow((p.y - m_y_live) / (0.0036f * h_scale), 2.0f)) *
                                std::exp(-std::pow((ax - 0.0305f * h_scale) / (0.0046f * h_scale), 2.0f)) * ant_mask;
        const float mentolab  = std::exp(-std::pow((p.y - (m_y_live - 0.0135f * h_scale)) / (0.0044f * h_scale), 2.0f)) *
                                std::exp(-std::pow(ax / (0.0165f * h_scale), 2.0f)) * ant_mask;
        const float chin_pad  = std::exp(-std::pow((p.y - (m_y_live - 0.0235f * h_scale)) / (0.0085f * h_scale), 2.0f)) *
                                std::exp(-std::pow(ax / (0.0175f * h_scale), 2.0f)) * ant_mask;
        p.z += (0.00075f * up_lip_3d + 0.00340f * lo_lip_3d - 0.00034f * lo_cleft + 0.00110f * phil_cols -
                0.00235f * comm_pkt - 0.00175f * mentolab + 0.00180f * chin_pad) * h_scale;
      }

      // 5. Phase H14 Sculpted Slender Nasal Bridge, Plump Projecting Tip Dome & Soft Alae (+3.8 mm lift -> exact REF!)
      const float nose_lift_h = std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.018f * h_scale), 2.0f)) *
                                (1.0f - smoothstep01(0.016f * h_scale, 0.034f * h_scale, ax)) * ant_mask;
      p.y += 0.0038f * nose_lift_h * h_scale;
      const float bridge_slim = std::exp(-std::pow((ax - 0.0082f * h_scale) / (0.0048f * h_scale), 2.0f)) *
                                smoothstep01(0.008f * h_scale, 0.018f * h_scale, dy_eye) *
                                (1.0f - smoothstep01(0.030f * h_scale, 0.040f * h_scale, dy_eye)) * ant_mask;
      p.x -= sx * 0.00135f * bridge_slim * h_scale;
      const float nose_proj = std::exp(-std::pow(ax / (0.0115f * h_scale), 2.0f)) *
                              smoothstep01(nose_tip.y - 0.010f * h_scale, eye_y + 0.002f * h_scale, p.y) *
                              (1.0f - smoothstep01(eye_y + 0.002f * h_scale, eye_y + 0.016f * h_scale, p.y)) * ant_mask;
      const float tip_bulb  = std::exp(-std::pow(ax / (0.0078f * h_scale), 2.0f)) *
                              std::exp(-std::pow((dy_eye - 0.038f * h_scale) / (0.0068f * h_scale), 2.0f)) * ant_mask;
      p.z += (0.0032f * nose_proj + 0.00165f * tip_bulb) * h_scale;
      const float alar_w_fix = std::exp(-std::pow((ax - 0.0155f * h_scale) / (0.0055f * h_scale), 2.0f)) *
                               std::exp(-std::pow((dy_eye - 0.044f * h_scale) / (0.0075f * h_scale), 2.0f)) * ant_mask;
      p.x += sx * 0.0028f * alar_w_fix * h_scale;

      // 6. Exact 1:1 Ear Seat tucked cleanly with slender cranium (`-3.8 mm` X tuck matching REF silhouette!) & Forehead Dome
      if (w_ear > 0.02f) {
        const float ear_lo = (1.0f - smoothstep01(eye_y - 0.048f * h_scale, eye_y - 0.012f * h_scale, p.y)) * w_ear;
        p.y -= (0.0020f * w_ear + 0.0034f * ear_lo) * h_scale;
        p.x -= sx * (0.0038f * w_ear + 0.0014f * ear_lo) * h_scale;
      }
      const float fore_top = smoothstep01(eye_y + 0.020f * h_scale, eye_y + 0.085f * h_scale, p.y);
      p.y += 0.0046f * fore_top * w_head_zone * h_scale;
    }

    // Phase K1 Sub-Millimeter 1:1 Kira Neumann Craniofacial & Duchenne Smile Sculpt
    // (`kira_port_grid.png` + `kira_face_grid.png` calibrated: heart-oval cheekbone contour, compact +105.5 mm
    // soft-rounded chin, perky button nasal tip, joyous Duchenne orbicularis eye crinkle & wide clean upper-tooth smile!)
    if (is_kira_1to1) {
      const float dy_eye = eye_y - p.y;
      const float jaw_z_env = smoothstep01(head_c.z - 0.032f * h_scale, head_c.z + 0.022f * h_scale, p.z);
      const float chin_z_env = smoothstep01(head_c.z + 0.012f * h_scale, head_c.z + 0.048f * h_scale, p.z);

      // 1. High sunlit athletic malar cheek apples & tapering heart-oval jawline with compact chin (`+105.5 mm`)
      const float k_malar = std::exp(-std::pow((ax - 0.040f * h_scale) / (0.020f * h_scale), 2.0f)) *
                            std::exp(-std::pow((dy_eye - 0.025f * h_scale) / (0.017f * h_scale), 2.0f)) *
                            ant_mask * (1.0f - w_ear);
      p.z += 0.0036f * k_malar * h_scale;
      p.y += 0.0020f * k_malar * h_scale;
      const float k_jaw = smoothstep01(0.050f * h_scale, 0.080f * h_scale, dy_eye) *
                          (1.0f - smoothstep01(0.112f * h_scale, 0.142f * h_scale, dy_eye)) *
                          smoothstep01(0.018f * h_scale, 0.052f * h_scale, ax) *
                          jaw_z_env * (1.0f - w_ear) * w_head_zone;
      p.x -= sx * 0.0046f * k_jaw * h_scale;
      const float k_chin = smoothstep01(0.082f * h_scale, 0.104f * h_scale, dy_eye) *
                           (1.0f - smoothstep01(0.124f * h_scale, 0.146f * h_scale, dy_eye)) *
                           chin_z_env * w_head_zone;
      p.y += 0.0054f * k_chin * h_scale;
      p.z += 0.0016f * k_chin * std::exp(-std::pow(ax / (0.018f * h_scale), 2.0f)) * h_scale;

      // 2. Perky refined nose bridge & slightly upturned rounded button tip
      const float k_tip = std::exp(-std::pow(ax / (0.0085f * h_scale), 2.0f)) *
                          std::exp(-std::pow((dy_eye - 0.038f * h_scale) / (0.0072f * h_scale), 2.0f)) * ant_mask;
      p.y += 0.0022f * k_tip * h_scale;
      p.z += 0.0014f * k_tip * h_scale;

      // 3. Expressive Duchenne smiling eyes (lifted lower-lid orbicularis cushion hugging lower iris limbus!)
      const float k_oo = std::exp(-std::pow((ax - eye_x) / (0.0165f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0075f * h_scale)) / (0.0042f * h_scale), 2.0f)) * ant_mask;
      p.z += 0.00135f * k_oo * h_scale;
      p.y += 0.00105f * k_oo * (0.40f + 0.60f * w_lid_lo) * h_scale;

      // 4. Clean open Duchenne smile aperture framing upper central/lateral incisors & canines (~7.8 mm clear arch!)
      if ((facs.au25_lips_part > 0.18f || facs.au26_jaw_drop > 0.08f) && w_lips > 0.02f) {
        const float is_up_k = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.003f * h_scale, p.y);
        const float smile_w = clamp01(facs.au25_lips_part);
        const float tooth_arch = 1.0f - smoothstep01(0.018f * h_scale, 0.032f * h_scale, ax);
        p.y += (0.0026f * is_up_k - 0.0022f * (1.0f - is_up_k)) * tooth_arch * smile_w * w_lips * h_scale;
        p.z += (0.0012f * is_up_k + 0.0008f * (1.0f - is_up_k)) * tooth_arch * smile_w * w_lips * h_scale;
      }
    }

    // Subtle organic unilateral micro-asymmetry (eliminates synthetic mirror-twin uncanny valley!)
    if (w_brow > 0.02f) {
      p.y += sx * asym_brow_y * w_brow;
    }
    if (w_corner > 0.02f || w_lips > 0.02f) {
      p.y += sx * asym_mouth_y * clamp01(w_corner * 0.85f + w_lips * 0.25f);
    }
    if (nose_br > 0.02f || nose_al > 0.02f) {
      p.x += asym_nose_x * clamp01(nose_br * 0.65f + nose_al * 0.85f);
    }
    if (w_jaw > 0.05f) {
      p.x += asym_jaw_x * w_jaw * smoothstep01(0.015f * h_scale, 0.055f * h_scale, ax);
    }

    // --- PART 2: 14 PHYSICAL FACS ACTION UNITS ---
    // AU1/AU2 (Brow raise) & AU4 (Brow lowerer / glabellar furrow)
    if (w_brow > 0.01f) {
      const float med_b = 1.0f - smoothstep01(0.016f * h_scale, 0.036f * h_scale, ax);
      const float lat_b = 1.0f - med_b;
      p.y += (0.0052f * clamp01(facs.au1_inner_brow_raise) * med_b +
              0.0050f * clamp01(facs.au2_outer_brow_raise) * lat_b -
              0.0038f * clamp01(facs.au4_brow_lowerer) * (0.45f + 0.55f * med_b)) * w_brow * h_scale;
      p.x -= sx * 0.0024f * clamp01(facs.au4_brow_lowerer) * med_b * w_brow * h_scale;
    }

    // AU6 (Cheek raiser — Duchenne smile + lower lid lift) & AU7 (Lid tightener)
    if (w_cheek > 0.01f || w_lid_lo > 0.01f) {
      const float au6 = clamp01(facs.au6_cheek_raiser);
      const float au7 = clamp01(facs.au7_lid_tightener);
      p.y += (0.0046f * au6 * w_cheek + (0.0026f * au6 + 0.0022f * au7) * w_lid_lo) * h_scale;
      p.z += (0.0030f * au6 * w_cheek) * h_scale;
      p.y -= (0.0018f * au7 * w_lid_up) * h_scale;
    }

    // Independent Left/Right Blink + Calm Natural Resting Upper-Eyelid Iris Kiss:
    // Gently curves the superior eyelid forward & slightly down to kiss the top ~10-12% of the iris limbal ring
    // (eliminates startled white-sclera-above-iris doll stare while preserving wide horizontal almond openness!)
    const float blink_s = (sx >= 0.0f) ? clamp01(facs.blink_l) : clamp01(facs.blink_r);
    if (w_lid_up > 0.01f || w_lid_lo > 0.01f) {
      const float rest_drape = (1.0f - clamp01(graves_s * 1.4f)) * (1.0f - clamp01(blink_s * 1.2f));
      if (rest_drape > 0.01f) {
        // Natural relaxed upper-lid drape + snug lateral-canthus lid wrap on males (eliminates exposed white outer
        // sclera triangles on Lukas while keeping his upper cornea open to sky catchlights!)
        const float lid_drop_m = (genome.sex == BiologicalSex::Male) ? 0.00025f : (is_hannah_1to1 ? 0.00042f : 0.00050f);
        const float lat_wrap = smoothstep01(eye_x + 0.004f * h_scale, eye_x + 0.016f * h_scale, ax);
        if (w_lid_up > 0.01f) {
          p.y -= (lid_drop_m + (genome.sex == BiologicalSex::Male ? 0.00040f : (is_hannah_1to1 ? 0.00035f : 0.00018f)) * lat_wrap) * rest_drape * w_lid_up * h_scale;
          p.z += (0.00062f + 0.00055f * lat_wrap) * rest_drape * w_lid_up * h_scale;
        }
        if (w_lid_lo > 0.01f) {
          p.y += ((is_hannah_1to1 ? 0.00085f : 0.00042f) + (genome.sex == BiologicalSex::Male ? 0.00075f : (is_hannah_1to1 ? 0.00030f : 0.00020f)) * lat_wrap) * rest_drape * w_lid_lo * h_scale;
          p.z += (0.00026f + 0.00055f * lat_wrap) * rest_drape * w_lid_lo * h_scale;
        }
      }
      if (blink_s > 0.01f && w_lid_up > 0.01f) {
        p.y -= 0.0092f * blink_s * w_lid_up * h_scale;
        p.z += 0.0016f * std::sin(blink_s * kPi) * w_lid_up * h_scale;
      }
    }
    // Stage 4.31 Graves' Ophthalmopathy Dalrymple Upper-Eyelid Retraction & Lid-Lag Stare!
    if (graves_s > 0.02f && (w_lid_up > 0.01f || w_lid_lo > 0.01f)) {
      p.y += 0.0028f * graves_s * w_lid_up * h_scale;
      p.z += 0.0014f * graves_s * w_lid_up * h_scale;
      p.y -= 0.0007f * graves_s * w_lid_lo * h_scale;
      p.z += 0.0010f * graves_s * w_lid_lo * h_scale;
    }
    // Stage 4.31 Cushing's Syndrome Moon Facies (bilateral buccal/malar fullness + submental pad rounding!)
    if (cush_m_s > 0.02f && ant_mask > 0.10f) {
      const float moon_ch = std::exp(-std::pow((ax - 0.048f * h_scale) / (0.026f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (mouth_ctr.y + 0.012f * h_scale)) / (0.032f * h_scale), 2.0f));
      const float moon_sub = (1.0f - smoothstep01(0.018f * h_scale, 0.068f * h_scale, ax)) *
                             std::exp(-std::pow((p.y - (chin_pt.y - 0.014f * h_scale)) / (0.024f * h_scale), 2.0f));
      p.x += sx * 0.0072f * moon_ch * cush_m_s * w_head_zone * h_scale;
      p.z += (0.0046f * moon_ch + 0.0048f * moon_sub) * cush_m_s * ant_mask * w_head_zone * h_scale;
      p.y -= 0.0052f * moon_sub * cush_m_s * w_head_zone * h_scale;
    }

    // AU12 L/R (Zygomaticus major smile / asymmetric smirk), AU14 (Dimpler), AU15 (Frown)
    if (w_corner > 0.01f || w_lips > 0.01f) {
      const float sm_s = (sx >= 0.0f) ? clamp01(facs.au12_smile_l) : clamp01(facs.au12_smile_r);
      const float lat_m = smoothstep01(0.010f * h_scale, 0.028f * h_scale, ax);
      const float w_pull = clamp01(w_corner * 0.85f + w_lips * 0.45f * lat_m);
      p.y += (0.0068f * sm_s - 0.0052f * clamp01(facs.au15_frown)) * w_pull * h_scale;
      p.x += sx * (0.0058f * sm_s + 0.0028f * clamp01(facs.au14_dimpler)) * w_pull * h_scale;
      p.z -= (0.0042f * sm_s + 0.0024f * clamp01(facs.au14_dimpler)) * w_pull * h_scale;
    }

    // AU25 (Lips part) & AU26 (Mandibular rotational jaw drop!) — clean smooth anatomical oval opening,
    // while preserving BFAC0001's natural sealed closed-lip geometry (ZERO inverted-triangle lip crack!)
    if ((facs.au25_lips_part > 0.01f || facs.au26_jaw_drop > 0.05f) && w_lips > 0.01f) {
      const float is_up = smoothstep01(mouth_ctr.y - 0.002f * h_scale, mouth_ctr.y + 0.003f * h_scale, p.y);
      const float p25 = clamp01(facs.au25_lips_part);
      const float p26 = clamp01(facs.au26_jaw_drop);
      p.y += (0.0062f * p25 * is_up - (0.0058f * p25 + 0.0185f * p26 * (1.0f - w_jaw * 0.45f)) * (1.0f - is_up)) * w_lips * h_scale;
      p.z -= (0.0042f * p26 * (1.0f - is_up) + 0.0014f * p25 * is_up) * w_lips * h_scale;
      p.x -= sx * 0.0028f * p26 * smoothstep01(0.010f * h_scale, 0.026f * h_scale, ax) * w_lips * h_scale;
    }
    if (jaw_rot_rad > 1e-4f && w_jaw > 0.01f) {
      p = rotate_around_x(p, tmj_pivot, jaw_rot_rad * w_jaw);
    }

    // --- PART 3 (v116 + Stage 4.19): Real 3D Geometric Macro-Fold, Duchenne Cheek Pillow & Dimple Displacement ---
    // Sculpt real 3D shadow-casting nasolabial folds, Duchenne smile cheek cushions, buccinator dimples,
    // tear troughs, age upper-eyelid dermatochalasis hooding, and submental/jowl laxity!
    const float age_fold = clamp01((age_f - 34.0f) / 52.0f);
    const float smile_avg = 0.5f * (clamp01(facs.au12_smile_l) + clamp01(facs.au12_smile_r));
    const float cheek_l_s = clamp01(facs.au6_cheek_raiser) * 0.65f + smile_avg * 0.45f;
    if ((age_fold > 0.04f || smile_avg > 0.10f || facs.au14_dimpler > 0.06f) && ant_mask > 0.20f) {
      // 3a. 3D Nasolabial sulcus crease + superior malar overhang ridge sweeping from alar wing past mouth corner!
      if (p.y > mouth_ctr.y - 0.014f * h_scale && p.y < nose_tip.y + 0.010f * h_scale && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
        const float nl_x = (0.0195f + clamp01((nose_tip.y - p.y) / (0.044f * h_scale)) * 0.0165f) * h_scale;
        const float dx_nl = ax - nl_x;
        const float nl_amp = (0.0012f * age_fold + 0.0014f * smile_avg) * ant_mask * h_scale;
        const float groove = std::exp(-std::pow(dx_nl / (0.0038f * h_scale), 2.0f));
        const float ridge  = std::exp(-std::pow((dx_nl - 0.0068f * h_scale) / (0.0065f * h_scale), 2.0f));
        p.z += (ridge * 0.90f - groove * 1.20f) * nl_amp;
        p.y -= ridge * 0.45f * age_fold * nl_amp;
      }
      // 3a2. Stage 4.19 Dynamic Duchenne Cheek Apple Elevation (`AU6 + AU12`) & Zygomaticus Cheek Dimple (`AU14`)!
      if (cheek_l_s > 0.12f && ax > 0.018f * h_scale && ax < 0.064f * h_scale &&
          p.y > mouth_ctr.y + 0.006f * h_scale && p.y < eye_y - 0.006f * h_scale) {
        const float ch_x = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.016f * h_scale), 2.0f));
        const float ch_y = std::exp(-std::pow((p.y - (nose_tip.y - 0.002f * h_scale)) / (0.015f * h_scale), 2.0f));
        const float ch_w = ch_x * ch_y * ant_mask * cheek_l_s;
        p.z += 0.0020f * ch_w * h_scale;
        p.y += 0.0024f * ch_w * h_scale;
      }
      if (facs.au14_dimpler > 0.08f && ax > 0.024f * h_scale && ax < 0.056f * h_scale &&
          std::fabs(p.y - (mouth_ctr.y + 0.003f * h_scale)) < 0.016f * h_scale) {
        const float dm_s = (sx >= 0.0f) ? clamp01(facs.au12_smile_l + 0.45f) : clamp01(facs.au12_smile_r + 0.45f);
        const float dm_w = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.0065f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (mouth_ctr.y + 0.003f * h_scale)) / (0.0068f * h_scale), 2.0f)) *
                           ant_mask * clamp01(facs.au14_dimpler) * dm_s;
        p.z -= 0.0018f * dm_w * h_scale;
      }
      // 3b. Infraorbital tear-trough hollow & upper-eyelid age dermatochalasis hooding (50-95y)
      // Gentle anatomical amplitude so geriatric lower-lid skin stays smooth without dark under-eye chasms!
      if (age_fold > 0.15f && ax > 0.012f * h_scale && ax < 0.056f * h_scale) {
        const float tt = std::exp(-std::pow((ax - 0.028f * h_scale) / (0.015f * h_scale), 2.0f)) *
                         std::exp(-std::pow((p.y - (eye_y - 0.0175f * h_scale)) / (0.0065f * h_scale), 2.0f)) *
                         (1.0f - clamp01(w_lid_lo * 1.4f));
        p.z -= tt * 0.00075f * age_fold * ant_mask * h_scale;
        const float hood = std::exp(-std::pow((ax - eye_x) / (0.017f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (eye_y + 0.0105f * h_scale)) / (0.0045f * h_scale), 2.0f));
        p.y -= hood * 0.0012f * age_fold * h_scale;
        p.z += hood * 0.0008f * age_fold * h_scale;
      }
      // 3c. Mandibular jowl & marionette line laxity (55-95y)
      if (age_fold > 0.30f && w_jaw > 0.15f && p.y < mouth_ctr.y - 0.004f * h_scale && ax > 0.022f * h_scale && ax < 0.068f * h_scale) {
        const float jowl = std::exp(-std::pow((ax - 0.042f * h_scale) / (0.016f * h_scale), 2.0f)) *
                           std::exp(-std::pow((p.y - (chin_pt.y + 0.008f * h_scale)) / (0.016f * h_scale), 2.0f));
        const float j_str = smoothstep01(0.30f, 1.0f, age_fold) * h_scale;
        p.y -= jowl * 0.0028f * j_str * w_head_zone;
        p.z += jowl * 0.0016f * j_str * w_head_zone;
      }
      // 3d. Stage 4.25 + Phase G6 Geriatric (64-95y) Craniofacial Skeletal Resorption & Deep Cutaneous Drapery:
      //     temporal/buccal hollowing, Shaw & Kahn orbital/alveolar resorption, deep nasolabial overhang,
      //     cheek accordion drapery folds, pre-jowl notch + heavy asymmetric jowls, 3D glabellar "11" + radix
      //     + crow's-feet fan, perioral barcode pleats + lengthened philtrum + downturned commissures,
      //     pronounced upper-lid blepharochalasis hooding & bold 3D platysmal bands + cervical rings!
      const float ger_f = smoothstep01(64.0f, 92.0f, age_f);
      if (ger_f > 0.02f) {
        // Non-mirror biological aging asymmetry (Left brow/lid lower, Right jowl/nasolabial/marionette deeper!)
        const float ger_lr_lid = (sx >= 0.0f) ? 1.16f : 0.88f;
        const float ger_lr_jaw = (sx >= 0.0f) ? 0.90f : 1.15f;

        // Sunken lateral temporal fossa above zygomatic arch (skeletonizes orbital rim & temple)
        const float temp_h = std::exp(-std::pow((ax - 0.064f * h_scale) / (0.015f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (eye_y + 0.022f * h_scale)) / (0.019f * h_scale), 2.0f)) *
                             smoothstep01(head_c.z - 0.005f * h_scale, head_c.z + 0.048f * h_scale, p.z);
        p.x -= sx * 0.0050f * temp_h * ger_f * h_scale;
        // Sharp prominent zygomatic arch & superolateral bony orbital rim above hollowed cheek
        const float zyg_r = std::exp(-std::pow((ax - 0.056f * h_scale) / (0.013f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (eye_y - 0.016f * h_scale)) / (0.0085f * h_scale), 2.0f)) * ant_mask;
        p.z += 0.0016f * zyg_r * ger_f * h_scale;
        // Submalar buccal fat-pad atrophy (hollows mid-cheek beneath zygomatic arch in 80-95y)
        const float buc_h = std::exp(-std::pow((ax - 0.050f * h_scale) / (0.017f * h_scale), 2.0f)) *
                            std::exp(-std::pow((p.y - (mouth_ctr.y + 0.012f * h_scale)) / (0.017f * h_scale), 2.0f)) * ant_mask;
        p.x -= sx * 0.0048f * buc_h * ger_f * h_scale;
        p.z -= 0.0032f * buc_h * ger_f * h_scale;

        // Phase G6 Deepened 3D Nasolabial Fold Overhang & Vertical-Oblique Cheek Accordion Drapery (Mendelson/Ristow)
        if (p.y > chin_pt.y + 0.006f * h_scale && p.y < eye_y - 0.010f * h_scale && ax > 0.014f * h_scale && ax < 0.068f * h_scale) {
          const float nl_x = (0.0195f + clamp01((nose_tip.y - p.y) / (0.044f * h_scale)) * 0.0175f) * h_scale;
          const float dx_nl = ax - nl_x;
          const float nl_env = smoothstep01(mouth_ctr.y - 0.016f * h_scale, mouth_ctr.y + 0.002f * h_scale, p.y) *
                               (1.0f - smoothstep01(nose_tip.y - 0.002f * h_scale, nose_tip.y + 0.012f * h_scale, p.y)) * ant_mask;
          const float nl_gr = std::exp(-std::pow(dx_nl / (0.0034f * h_scale), 2.0f));
          const float nl_ov = std::exp(-std::pow((dx_nl - 0.0072f * h_scale) / (0.0072f * h_scale), 2.0f));
          p.z += (nl_ov * 0.0024f - nl_gr * 0.0028f) * nl_env * ger_f * ger_lr_jaw * h_scale;
          p.y -= nl_ov * 0.0022f * nl_env * ger_f * ger_lr_jaw * h_scale;
          // Secondary & tertiary oblique-vertical cheek drapery accordion pleats behind nasolabial fold
          const float ch_acc_env = smoothstep01(0.030f * h_scale, 0.042f * h_scale, ax) *
                                   (1.0f - smoothstep01(0.058f * h_scale, 0.068f * h_scale, ax)) *
                                   smoothstep01(chin_pt.y + 0.012f * h_scale, mouth_ctr.y - 0.004f * h_scale, p.y) *
                                   (1.0f - smoothstep01(eye_y - 0.022f * h_scale, eye_y - 0.010f * h_scale, p.y)) * ant_mask;
          const float acc_phase = ((ax - 0.034f * h_scale) + 0.24f * (nose_tip.y - p.y)) / (0.0062f * h_scale) * kPi;
          p.z += 0.00145f * std::sin(acc_phase) * ch_acc_env * ger_f * h_scale;
        }

        // Phase G6 Deepened Marionette Sulcus + Pre-Jowl Concave Notch + Heavy Asymmetric Mandibular Jowl Pouch!
        if (p.y < mouth_ctr.y + 0.004f * h_scale && p.y > chin_pt.y - 0.018f * h_scale && ax > 0.016f * h_scale && ax < 0.068f * h_scale) {
          const float mar_x = (0.0265f + clamp01((mouth_ctr.y - p.y) / (0.042f * h_scale)) * 0.0068f) * h_scale;
          const float mar_g = std::exp(-std::pow((ax - mar_x) / (0.0036f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0042f * mar_g * ger_f * ger_lr_jaw * h_scale;
          // Pre-jowl mandibular concavity right anterior to the drooping jowl (`ax ~ 31 mm`)
          const float pj_notch = std::exp(-std::pow((ax - 0.031f * h_scale) / (0.0075f * h_scale), 2.0f)) *
                                 std::exp(-std::pow((p.y - (chin_pt.y + 0.005f * h_scale)) / (0.010f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0024f * pj_notch * ger_f * h_scale;
          // Heavy overhanging jowl pouch breaking the youthful straight mandibular border (`ax ~ 44 mm`)
          const float jowl_p = std::exp(-std::pow((ax - 0.044f * h_scale) / (0.015f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (chin_pt.y + 0.006f * h_scale)) / (0.016f * h_scale), 2.0f)) * w_head_zone;
          p.y -= 0.0046f * jowl_p * ger_f * ger_lr_jaw * h_scale;
          p.z += 0.0026f * jowl_p * ger_f * ger_lr_jaw * h_scale;
          p.x += sx * 0.0020f * jowl_p * ger_f * ger_lr_jaw * h_scale;
        }

        // Stage 4.39 + Phase G6 3D Transverse Forehead Furrows, Glabellar "11" & Horizontal Nasal Radix Crease!
        if (p.y > eye_y + 0.006f * h_scale && p.y < eye_y + 0.068f * h_scale && ax < 0.058f * h_scale) {
          const float fh_env = smoothstep01(eye_y + 0.022f * h_scale, eye_y + 0.032f * h_scale, p.y) *
                               (1.0f - smoothstep01(eye_y + 0.056f * h_scale, eye_y + 0.068f * h_scale, p.y)) *
                               (1.0f - smoothstep01(0.038f * h_scale, 0.058f * h_scale, ax)) * ant_mask;
          const float fh_wave = std::sin((p.y - (eye_y + 0.028f * h_scale)) / (0.0044f * h_scale) * kPi);
          p.z += 0.00145f * fh_wave * fh_env * ger_f * h_scale;
          // Twin vertical glabellar "11" frown creases between brows (`ax ~ 5.5 mm`, `y ~ eye_y + 18 mm`)
          const float glab_g = std::exp(-std::pow((ax - 0.0055f * h_scale) / (0.0024f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - (eye_y + 0.019f * h_scale)) / (0.0095f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0015f * glab_g * ger_f * h_scale;
          // Transverse procerus / nasal-root radix crease across nasal bridge (`y ~ eye_y + 7 mm`)
          const float rad_g = std::exp(-std::pow(ax / (0.011f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (eye_y + 0.007f * h_scale)) / (0.0024f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.0013f * rad_g * ger_f * h_scale;
        }

        // Pronounced asymmetric upper-lid blepharochalasis hooding + 3D lateral crow's-feet fan + infraorbital festoon!
        if (p.y > eye_y + 0.003f * h_scale && p.y < eye_y + 0.026f * h_scale && ax > 0.016f * h_scale && ax < 0.060f * h_scale) {
          const float lat_droop = std::exp(-std::pow((ax - 0.039f * h_scale) / (0.016f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((p.y - (eye_y + 0.0115f * h_scale)) / (0.0065f * h_scale), 2.0f)) * ant_mask;
          p.y -= 0.0046f * lat_droop * ger_f * ger_lr_lid * h_scale;
          p.z += 0.0022f * lat_droop * ger_f * ger_lr_lid * h_scale;
        }
        // Radiating 3D lateral canthal crow's-feet fan (`ax ~ 46..62 mm`, `y ~ eye_y ± 14 mm`)
        if (ax > 0.042f * h_scale && ax < 0.064f * h_scale && std::fabs(p.y - eye_y) < 0.016f * h_scale) {
          const float cf_dx = ax - 0.044f * h_scale;
          const float cf_dy = p.y - eye_y;
          const float cf_ang = std::atan2(cf_dy, std::max(0.003f * h_scale, cf_dx + 0.006f * h_scale));
          const float cf_env = std::exp(-std::pow((ax - 0.051f * h_scale) / (0.0095f * h_scale), 2.0f)) *
                               std::exp(-std::pow(cf_dy / (0.011f * h_scale), 2.0f)) * ant_mask;
          p.z -= 0.00135f * std::pow(clamp01(0.5f + 0.5f * std::cos(cf_ang * 7.0f)), 2.5f) * cf_env * ger_f * h_scale;
        }

        // Phase G2/G6 Shaw & Kahn (2007/2011) Craniofacial Skeletal Resorption:
        //   (1) Superomedial orbital hollowing (deepens bony eye socket & enophthalmos!)
        const float sup_med_orb = std::exp(-std::pow((ax - 0.018f * h_scale) / (0.011f * h_scale), 2.0f)) *
                                  std::exp(-std::pow((p.y - (eye_y + 0.013f * h_scale)) / (0.006f * h_scale), 2.0f)) *
                                  (1.0f - clamp01(w_lid_up * 1.4f)) * ant_mask;
        p.z -= 0.0028f * sup_med_orb * ger_f * h_scale;
        //   (2) Maxillary & mandibular alveolar height loss (-3.0 mm lower-third vertical shortening)
        if (p.y < nose_tip.y - 0.008f * h_scale && p.y > chin_pt.y - 0.010f * h_scale && ax < 0.058f * h_scale) {
          const float alv_w = smoothstep01(chin_pt.y - 0.006f * h_scale, chin_pt.y + 0.022f * h_scale, p.y) *
                              (1.0f - smoothstep01(mouth_ctr.y + 0.008f * h_scale, nose_tip.y - 0.008f * h_scale, p.y)) *
                              (1.0f - smoothstep01(0.036f * h_scale, 0.058f * h_scale, ax)) * ant_mask;
          p.y += 0.0028f * alv_w * ger_f * ger_lr_jaw * h_scale;
          p.z -= 0.0024f * alv_w * ger_f * h_scale;
        }
        //   (3) Deepened mentolabial crease beneath lower lip & cobblestone bony chin pad
        const float mento_w = std::exp(-std::pow(ax / (0.025f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (mouth_ctr.y - 0.016f * h_scale)) / (0.0044f * h_scale), 2.0f)) * ant_mask;
        p.z -= 0.0025f * mento_w * ger_f * h_scale;
        //   (4) Infraorbital tear-trough hollow + soft herniated malar bag/festoon (`y ~ eye_y - 14..24 mm`)
        if (p.y < eye_y - 0.008f * h_scale && p.y > eye_y - 0.030f * h_scale && ax > 0.014f * h_scale && ax < 0.054f * h_scale) {
          const float bag_w = std::exp(-std::pow((ax - 0.031f * h_scale) / (0.014f * h_scale), 2.0f)) *
                              std::exp(-std::pow((p.y - (eye_y - 0.0145f * h_scale)) / (0.0052f * h_scale), 2.0f)) *
                              (1.0f - clamp01(w_lid_lo * 1.15f)) * ant_mask;
          const float tr_g = std::exp(-std::pow((ax - 0.027f * h_scale) / (0.015f * h_scale), 2.0f)) *
                             std::exp(-std::pow((p.y - (eye_y - 0.0205f * h_scale)) / (0.0045f * h_scale), 2.0f)) * ant_mask;
          p.z += (0.0021f * bag_w - 0.0019f * tr_g) * ger_f * ger_lr_lid * h_scale;
          p.y -= 0.0014f * bag_w * ger_f * ger_lr_lid * h_scale;
        }
        //   (5) Phase G6 Perioral senile aging: lengthened upper philtrum, radial 3D "barcode" pleats,
        //       thinned inward-rolled vermilion & downturned oral commissures!
        if (p.y > mouth_ctr.y - 0.018f * h_scale && p.y < nose_tip.y - 0.004f * h_scale && ax < 0.038f * h_scale) {
          const float up_lip_env = smoothstep01(mouth_ctr.y + 0.001f * h_scale, mouth_ctr.y + 0.006f * h_scale, p.y) *
                                   (1.0f - smoothstep01(nose_tip.y - 0.010f * h_scale, nose_tip.y - 0.004f * h_scale, p.y)) *
                                   (1.0f - smoothstep01(0.022f * h_scale, 0.036f * h_scale, ax)) * ant_mask;
          // Lengthened vertical philtrum + subtle 3D vertical accordion pleats
          p.y -= 0.0022f * up_lip_env * ger_f * h_scale;
          p.z += 0.00065f * std::cos(p.x / (0.0024f * h_scale) * kPi) * up_lip_env * ger_f * h_scale;
          // Downturned oral commissures (`ax ~ 22..32 mm`, `y ~ mouth_ctr.y`)
          const float comm_w = std::exp(-std::pow((ax - 0.025f * h_scale) / (0.0065f * h_scale), 2.0f)) *
                               std::exp(-std::pow((p.y - mouth_ctr.y) / (0.0060f * h_scale), 2.0f)) * ant_mask;
          p.y -= 0.0024f * comm_w * ger_f * ger_lr_jaw * h_scale;
          p.z -= 0.0016f * comm_w * ger_f * h_scale;
        }
        // Senile vermilion thinning & inward retrusion
        if (w_lips > 0.08f) {
          p.z -= 0.0033f * w_lips * ger_f * h_scale;
        }
      }
    }
    // 3d2. Stage 4.25 + Phase G6 True 3D Anterior Neck Platysmal Bands, Submental "Turkey-Neck" Wattle
    //      & Horizontal Cervical "Necklace" Rings (65-95y):
    const float ger_nk = smoothstep01(64.0f, 92.0f, age_f);
    if (ger_nk > 0.02f && p.y < chin_pt.y + 0.006f * h_scale && p.y > neck_y_min + 0.005f * h_scale &&
        p.z > head_c.z + 0.002f * h_scale && ax < 0.060f * h_scale) {
      const float nk_v = smoothstep01(neck_y_min + 0.005f * h_scale, neck_y_min + 0.024f * h_scale, p.y) *
                         (1.0f - smoothstep01(chin_pt.y - 0.014f * h_scale, chin_pt.y + 0.006f * h_scale, p.y));
      const float nk_z = smoothstep01(head_c.z + 0.002f * h_scale, head_c.z + 0.030f * h_scale, p.z);
      const float nk_asym = (sx >= 0.0f) ? 1.12f : 0.92f;
      const float cord1 = std::exp(-std::pow((ax - 0.0112f * h_scale) / (0.0038f * h_scale), 2.0f));
      const float cord2 = std::exp(-std::pow((ax - 0.0265f * h_scale) / (0.0044f * h_scale), 2.0f));
      const float trench = std::exp(-std::pow(ax / (0.0058f * h_scale), 2.0f)) +
                           0.80f * std::exp(-std::pow((ax - 0.0188f * h_scale) / (0.0036f * h_scale), 2.0f));
      const float band_z = (0.0044f * cord1 * nk_asym + 0.0032f * cord2 - 0.0024f * trench) * nk_v * nk_z * ger_nk * h_scale;
      // Transverse horizontal cervical "necklace" folds crossing the anterior neck
      const float nk_ring = std::sin((p.y - neck_y_min) / (0.0082f * h_scale) * kPi) * 0.0014f * nk_v * nk_z * ger_nk * h_scale;
      // Soft submental "turkey-neck" wattle droop under chin midline (`ax < 28 mm`, upper cervical band)
      const float sub_w = (1.0f - smoothstep01(0.008f * h_scale, 0.030f * h_scale, ax)) *
                          smoothstep01(chin_pt.y - 0.052f * h_scale, chin_pt.y - 0.008f * h_scale, p.y) * nk_v * nk_z;
      p.z += band_z + nk_ring + 0.0052f * sub_w * ger_nk * h_scale;
      p.y -= 0.0074f * sub_w * ger_nk * h_scale;
    }
    // 3e. Clinical adult auricular elongation (+0.22 mm/yr after 35y -> elongated pendulous earlobe in 75-95y!)
    if (w_ear > 0.05f && age_fold > 0.08f && p.y < eye_y - 0.006f * h_scale) {
      const float lobe_w = smoothstep01(eye_y - 0.006f * h_scale, eye_y - 0.036f * h_scale, p.y);
      const float ger_ear = smoothstep01(68.0f, 92.0f, age_f);
      p.y -= (0.0065f * age_fold + 0.0032f * ger_ear) * lobe_w * w_ear * h_scale;
    }

    // Phase F6 Exact 1:1 Anthropometric Midface/Nose & Compact Philtrum Calibration (bypassed for `is_hannah_1to1`,
    // which uses its own bit-exact non-overlapping Phase H10 C2 sculpt with zero double-lift or chin fold!)
    if (!is_hannah_1to1) {
      const float bf_f = static_cast<float>(genome.metabolic.body_fat_fraction);
      const float lean_p = clamp01((0.255f - bf_f) / 0.080f) * (1.0f - clamp01((age_f - 32.0f) / 28.0f)) * w_head_zone;
      if (lean_p > 0.04f && p.y < eye_y - 0.006f * h_scale && p.y > chin_pt.y - 0.022f * h_scale && ant_mask > 0.12f) {
        const float nose_lift_m  = (genome.sex == BiologicalSex::Male) ? 0.0046f : 0.0058f;
        const float mouth_lift_m = (genome.sex == BiologicalSex::Male) ? 0.0108f : 0.0138f;
        // Piecewise C1 vertical lift profile with a FLAT RIGID PLATEAU across `[mouth_ctr.y - 14mm .. mouth_ctr.y + 14mm]`
        // so upper & lower lips lift together identically -> ZERO black parting crack on Lukas's or Hannah's closed mouth!
        float v_lift = 0.0f;
        const float lip_hi_y = std::min(nose_tip.y - 0.003f * h_scale, mouth_ctr.y + 0.013f * h_scale);
        const float lip_lo_y = std::max(chin_pt.y + 0.008f * h_scale, mouth_ctr.y - 0.014f * h_scale);
        if (p.y >= nose_tip.y) {
          const float t_un = 1.0f - smoothstep01(nose_tip.y, eye_y - 0.006f * h_scale, p.y);
          v_lift = nose_lift_m * t_un;
        } else if (p.y >= lip_hi_y) {
          const float t_nm = smoothstep01(lip_hi_y, nose_tip.y, p.y);
          v_lift = mouth_lift_m * (1.0f - t_nm) + nose_lift_m * t_nm;
        } else if (p.y >= lip_lo_y) {
          v_lift = mouth_lift_m;
        } else {
          const float t_mc = smoothstep01(chin_pt.y - 0.012f * h_scale, lip_lo_y, p.y);
          v_lift = mouth_lift_m * t_mc;
        }
        const float lat_env = 1.0f - smoothstep01(0.048f * h_scale, 0.088f * h_scale, ax);
        const float lip_lock = clamp01(w_lips + w_corner * 0.85f);
        const float lift_eff = v_lift * std::max(lip_lock, lat_env * 0.94f);
        p.y += lift_eff * lean_p * ant_mask * h_scale;
      }
    }

    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      p = pts[i];
    }
    pts[i] = p;
  }

  // Synchronize live `nose_tip`, `mouth_ctr` & `chin_pt` landmarks with Phase F6 / H10+H12 proportions!
  if (is_hannah_1to1) {
    nose_tip.y += 0.0038f * h_scale;
    mouth_ctr.y += 0.0053f * h_scale;
    chin_pt.y += 0.0056f * h_scale;
    res.live_landmarks.nose_tip = to_arr(nose_tip);
    res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
    res.live_landmarks.chin_pt = to_arr(chin_pt);
  } else {
    const float bf_f = static_cast<float>(genome.metabolic.body_fat_fraction);
    const float lean_sync = clamp01((0.255f - bf_f) / 0.080f) * (1.0f - clamp01((age_f - 32.0f) / 28.0f));
    if (lean_sync > 0.04f) {
      const float nose_lift_m  = (genome.sex == BiologicalSex::Male) ? 0.0046f : 0.0058f;
      const float mouth_lift_m = (genome.sex == BiologicalSex::Male) ? 0.0108f : 0.0138f;
      nose_tip.y += nose_lift_m * lean_sync * h_scale;
      mouth_ctr.y += mouth_lift_m * lean_sync * h_scale;
      if (genome.sex == BiologicalSex::Female) {
        chin_pt.y += 0.0042f * lean_sync * h_scale;
        res.live_landmarks.chin_pt = to_arr(chin_pt);
      }
      res.live_landmarks.nose_tip = to_arr(nose_tip);
      res.live_landmarks.mouth_ctr = to_arr(mouth_ctr);
    }
  }
}

}  // namespace bs::anatomy::face_detail
