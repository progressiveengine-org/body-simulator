// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <vector>

#include "anatomy/face_head_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"

namespace bs::render {

/// Input parameters driving 100% deterministic, zero-scan biophysical facial skin & optical eye map synthesis.
struct ProceduralSkinMapParams {
  int face_res = 1536;          // Square UV resolution for `Skin_HeadFace` (1536x1536 -> ~0.18 mm/texel across face!)
  int eye_res = 512;            // Square polar/planar UV resolution for `Eyes_GullstrandGlobes` iris + sclera
  uint32_t seed = 0x51A42030u;  // Deterministic per-character seed for asymmetric freckles, moles, capillaries & crypts
  bool is_male = false;
  bool is_hannah_1to1 = false;  // Enables lighting-invariant 8K biophysical pigment & ephelides/nevus profile!
  bool is_kira_1to1 = false;    // Enables Kira Neumann (#29) 8K freckles, chromophores & olive-amber-hazel iris!
  bool is_lukas_1to1 = false;   // Enables Lukas Weber (#01) 8K freckles, cheek mole, chromophores & arctic steel-blue iris!
  bool is_sabine_1to1 = false;  // Enables Sabine Sova-2 (#22) 8K porcelain skin, 520 copper freckles & Nordic blue-grey iris!
  float age_years = 23.0f;
  float melanin_01 = 0.08f;     // Epidermal eumelanin fraction (0.015..0.46)
  float pheomelanin_01 = 0.04f; // Epidermal pheomelanin fraction
  float freckle_01 = 0.25f;     // MC1R / IRF4 ephelides density
  float sebum_01 = 0.45f;       // T-zone sebum oiliness
  float elastosis_01 = 0.05f;   // Age / solar elastosis micro-rhomboid & wrinkle depth
  float beard_shadow_01 = 0.0f; // Male androgenic subdermal 5-o'clock follicular shadow density
  float hair_graying_01 = 0.0f; // IRF4 graying fraction for hairline/brow shadow tone
  float eyebrow_scar_01 = 0.0f; // Maxim Walter diagonal left eyebrow healed fibrotic scar
  float cheek_burn_01 = 0.0f;   // Nico Becker right malar healed arc-burn plaque
  float epicanthus_01 = 0.0f;   // EDAR medial upper-eyelid fold crease adjustment
  float smile_01 = 0.0f;        // FACS AU6/AU12 dynamic crow's-feet & nasolabial crease boost
  float frown_01 = 0.0f;        // FACS AU4 dynamic glabellar "11" furrow boost
  float jaundice_01 = 0.0f;     // Clinical hyperbilirubinemia scleral + cutaneous icterus
  float franks_sign_01 = 0.0f;  // Stage 4.13 Frank's sign 45-deg diagonal earlobe crease (age + CAD)
  float cerumen_wet_01 = 0.88f; // Stage 4.13 ABCC11 rs17822931 wet amber vs dry flaky cerumen
  float nasal_bifid_01 = 0.0f;  // Stage 4.14 subtle vertical interdomal nasal-tip cleft shadow
  float nasal_erythema_01 = 0.0f; // Stage 4.14 rhinitis / crying alar rim hyperemia & nostril sheen
  // Stage 4.31 Living-body 55-disease facial cutaneous phenotypes (all 0 = healthy baseline!)
  float sle_malar_rash_01 = 0.0f;  // Butterfly malar erythema across cheeks + nasal bridge (sparing nasolabial folds!)
  float cushing_plethora_01 = 0.0f;// Diffuse rosy-crimson facial hypercortisolic plethora
  float addison_bronze_01 = 0.0f;  // ACTH/MSH diffuse bronze melanin + lip mucosal melanosis
  float pallor_anemia_01 = 0.0f;   // Reduced dermal hemoglobin & pale lips
  float psoriasis_01 = 0.0f;       // Frontal/temporal hairline erythematous scaly plaques
  float iris_melanin_01 = 0.12f;
  float iris_rgb[3] = {0.14f, 0.42f, 0.72f};
  float pupil_radius_01 = 0.28f;
};

/// Synthesized multi-channel GPU textures (RGBA8 interleaved, tightly packed, ready for `glTexImage2D` + mipmaps).
struct ProceduralSkinMapPack {
  int face_res = 0;
  int eye_res = 0;

  // `face_chromo_rgba`:
  //   R = Local epidermal melanin modulation (0.5 = neutral; >0.5 darker freckles/moles/lentigines/crease; <0.5 pale scar/white-roll)
  //   G = Local dermal hemoglobin / capillary perfusion (malar blush, nasal-tip warmth, alar telangiectasia, lip vascularity)
  //   B = Local follicular shadow & micro-cavity occlusion (5-o'clock beard dots, brow bed, baby-hair hairline, pore/wrinkle AO)
  //   A = Smooth anti-aliased vermilion lip mask [0..1] (Cupid's bow M-arch + wet/dry border; zero polygon staircases!)
  std::vector<uint8_t> face_chromo_rgba;

  // `face_micro_rgba`:
  //   R = Tangent-space micro-relief dH/du (128 = flat; cristae cutis islands, sulci cutis, zonal pores, lip fissures, wrinkles, scars)
  //   G = Tangent-space micro-relief dH/dv (128 = flat)
  //   B = Micro-cavity specular occlusion (0 inside deep pores/sulci/wrinkles, 255 on convex cristae domes & lip white-roll!)
  //   A = Per-zone sebum / moisture / roughness lift (oily T-zone, moist inner lip wet-line, glossy scar, matte cheek)
  std::vector<uint8_t> face_micro_rgba;

  // Phase H1: Unquantized 16-bit signed tangent-space micro-normal slopes `(dh_du, dh_dv)` in `[-32767..+32767]`
  // (interleaved 2 x int16 per texel; eliminates 8-bit stair-stepping on 8K forehead, eyelid & lip specular micro-relief!)
  std::vector<int16_t> face_normal_snorm16;

  // Phase H2: Normalized 8K scalar micro-height buffer `[0..255]` (`h in [-1.00..+0.55]`) driving true tangent-space
  // Parallax Occlusion Mapping (POM) & micro-horizon self-shadowing inside cheek pores, vertical lip fissures & lids!
  std::vector<uint8_t> face_height_u8;

  // Phase H11: Per-texel signed pheomelanin / venous-deoxyhemoglobin chromophore balance (`128` = neutral;
  // `> 128` = warm golden-amber pheomelanin ephelides; `< 128` = cool plum-violet infraorbital venous tone)!
  std::vector<uint8_t> face_pheo_u8;

  // `eye_iris_sclera_rgba`:
  //   RGB = Linear-encoded clean-room optical iris (layered wavy collagen trabeculae, scalloped amber collarette,
  //         elliptical Fuchs crypts, contraction furrows, feathered limbus) & episcleral capillary sclera
  //   A   = Specular/corneal radial zone & subtle upper-eyelid shadow attenuation
  std::vector<uint8_t> eye_iris_sclera_rgba;
};

/// Populates `ProceduralSkinMapParams` cleanly from live `BodyGenome`, `HumanGenotype`, `SkinPhysiologyState`,
/// and `FacialIdentityParams` / `FacialExpressionFacs`!
[[nodiscard]] ProceduralSkinMapParams build_procedural_skin_map_params(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const physiology::SkinPhysiologyState& skin_phys,
    const anatomy::FaceHeadBuildResult& face_res,
    int face_res_px = 1536,
    int eye_res_px = 512) noexcept;

/// Synthesizes all 11 biophysical skin & optical eye layers into tightly packed mipmap-ready RGBA8 buffers.
[[nodiscard]] ProceduralSkinMapPack synthesize_procedural_skin_maps(const ProceduralSkinMapParams& p);

}  // namespace bs::render
