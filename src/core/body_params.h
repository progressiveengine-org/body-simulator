// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/invariants.h"

namespace bs {

enum class AncestryCluster : uint16_t {
  NorthernNortheasternEuropean = 0,  // Default baseline (Finnish, Estonian, Irish, Norwegian)
  CentralWesternEuropean = 1,
  SouthernMediterranean = 2,
  EasternEuropean = 3,
  SubSaharanAfrican = 4,
  NorthAfricanMiddleEastern = 5,
  EastAsian = 6,
  SouthAsian = 7,
  SoutheastAsian = 8,
  IndigenousAmericas = 9,
  IndigenousOceania = 10,
  IndigenousCircumpolar = 11,
  CustomAdmixed = 12,
};

enum class PosePreset : uint8_t {
  Standing = 0,
  LyingSupine = 1,
  LyingProne = 2,
  Sitting = 3,
  Lithotomy = 4,
  MicrogravityNeutral = 5,
  CustomDynamic = 6,
};

enum class ClothingPreset : uint8_t {
  Unclothed = 0,  // Disallowed in BS_EDITION_CENSORED (structurally locked to UnderwearOnly)
  UnderwearOnly = 1,
  CasualTshirtPants = 2,
  CasualTshirtSkirt = 3,
  CasualTshirtSkirtChain = 4,
  SurgicalDrape = 5,
  Custom = 6,
};

/// Top-level visual vs physical garment presentation state.
enum class GarmentPresentationMode : uint8_t {
  Unclothed = 0,             // Bare body: no garments in physics or rendering (FULL edition only)
  ClothedVisible = 1,        // Garments active in physics and visibly rendered (partial/full/custom)
  ClothedPhysicsHidden = 2,  // Garments 100% active in physics/compression/microclimate, visually hidden/ghosted
};

/// Standard skirt hem length presets (default prototype baseline: KneeLength).
enum class SkirtLengthPreset : uint8_t {
  Mini = 0,
  KneeLength = 1,   // Default hem at mid-patella
  Midi = 2,
  AnkleLength = 3,
};

/// Skirt structural geometry & crease physics preset (default prototype baseline: KnifePleated).
enum class SkirtStylePreset : uint8_t {
  KnifePleated = 0,  // Default: sharp alternating mountain/valley XPBD dihedral rest-angle pleats
  BoxPleated = 1,
  AccordionPleated = 2,
  ALineSmooth = 3,
  PencilFitted = 4,
};

/// Biomechanical footwear presets (Barefoot for home/clinic; Boots/Sneakers for outdoor/work).
enum class FootwearPreset : uint8_t {
  Barefoot = 0,          // Default indoors / home / clinical examination
  SocksOnly = 1,
  EverydaySneakers = 2,
  LaceUpBoots = 3,       // Structured ankle collar, lug sole, reinforced toe box
  ClinicalSlipOn = 4,
  CustomFootwear = 5,
};

/// Physical and optical baseline parameters for worn garments & footwear.
struct GarmentStyleSpec {
  std::array<float, 3> base_albedo_rgb{0.92f, 0.92f, 0.91f};  // Prototype white baseline for testing & stain clarity
  SkirtLengthPreset skirt_length = SkirtLengthPreset::KneeLength;
  SkirtStylePreset skirt_style = SkirtStylePreset::KnifePleated;
  uint16_t skirt_pleat_count = 28u;         // Number of knife/box pleats around waistband
  double pleat_crease_retention = 0.95;     // [0.0, 1.0] dihedral rest-angle sharpness (relaxes with wetting/sitting)
  FootwearPreset footwear = FootwearPreset::EverydaySneakers;
  FootwearPreset footwear_left = FootwearPreset::EverydaySneakers;   // Independent left foot shoe/barefoot config
  FootwearPreset footwear_right = FootwearPreset::EverydaySneakers;  // Independent right foot shoe/barefoot config
  bool auto_remove_footwear_with_outerwear = true;  // Taking off outer clothing removes shoes unless explicitly overridden
  double sole_stack_height_mm = 24.0;       // 0 mm barefoot; ~24 mm everyday sneakers; ~32 mm boots
  double heel_to_toe_drop_mm = 8.0;         // Elevates calcaneus relative to forefoot (modulates Achilles & posture)
  double toe_box_width_factor = 1.0;        // <1.0 narrow constricting toe box; >=1.0 anatomical wide toe box
  double ankle_collar_height_mm = 45.0;     // 0 mm barefoot; ~45 mm everyday sneakers; ~155 mm lace-up boots
};

enum class IrisColorPreset : uint8_t {
  Blue = 0,       // Default baseline (low anterior stromal melanin -> Rayleigh blue scattering)
  GreyBlue = 1,
  Green = 2,
  Hazel = 3,
  Amber = 4,
  LightBrown = 5,
  DarkBrown = 6,
  CustomHeterochromia = 7,
};

enum class HairCurlClass : uint8_t {
  Type1A = 0, Type1B = 1, Type1C = 2,
  Type2A = 3, Type2B = 4, Type2C = 5,
  Type3A = 6, Type3B = 7, Type3C = 8,
  Type4A = 9, Type4B = 10, Type4C = 11,
};

/// Structural, neoplastic, dental/periodontal, metabolic, inflammatory, degenerative, and congenital
/// adult skeletal pathologies and anomalies.
/// Evaluated in C++26 across 3D CT geometry, X-Ray attenuation, slice cross-sections, and RNEA loads.
enum class SkeletalPathologyKind : uint8_t {
  Healthy = 0,
  OsteosarcomaDistalFemur = 1,      // Primary malignant bone cancer (distal femur: sunburst spicules + Codman triangle)
  OsteosarcomaProximalTibia = 2,    // Primary malignant bone cancer (proximal tibia metaphysis)
  MultipleMyelomaLytic = 3,         // Punched-out osteolytic lesions ("raindrop skull", spine, pelvis, femora)
  OsteoporosisSevere = 4,           // Systemic bone loss (WHO T-score <= -2.5), cortical thinning, thoracic wedge fractures
  AdultScoliosis = 5,               // 3D coronal Cobb curve + coupled axial vertebral rotation & rib hump
  AnkylosingSpondylitis = 6,        // "Bamboo spine" marginal syndesmophyte fusion + SI ankylosis + rigid ROM
  OsteoarthritisHipKnee = 7,        // Marginal periarticular osteophytes, subchondral sclerosis & joint space narrowing
  PagetsDiseaseTibia = 8,           // Anterior-lateral "saber shin" tibial bowing & hypertrophic mosaic cortex
  DentalCaries = 9,                 // Adult permanent-tooth demineralization & cavitation (ICD-11 DA08.0, ICDAS 1-6)
  EwingSarcomaDiaphysis = 10,       // Malignant diaphyseal tumor with concentric "onion-skin" periosteal layers (2B52)
  OsteochondromaExostosis = 11,     // Benign cartilage-capped pedunculated exostosis growing away from knee joint (2E83.0)
  CranialOsteoma = 12,              // Benign dense ivory button-like cortical osteoma of frontal/cranial vault (2E83.1)
  ChondrosarcomaPelvis = 13,        // Malignant pelvic chondroid tumor with "rings-and-arcs" calcifications (2B50)
  DentalPlaqueAndCalculus = 14,     // Supragingival/subgingival plaque biofilm, tartar ledges (salivary ducts) & alveolar loss
  EnamelHypoplasiaFluorosis = 15,   // Developmental horizontal enamel pitting/grooves & mottled fluorosis bands (DA07.0)
  CervicalRibC7 = 16,               // Congenital supernumerary C7 cervical rib (thoracic outlet landmark, LB73.2)
  PectusExcavatum = 17,             // Congenital funnel chest sternal/costal-arch posterior depression (LB73.0)
  PectusCarinatum = 18,             // Congenital pigeon chest anterior sternal keel protrusion (LB73.1)
  LumbosacralTransitionalL5 = 19,   // Bertolotti syndrome: hypertrophied spatulate L5 sacralization wing (LB74.2)
  PolydactylyHand = 20,             // Congenital postaxial 6th articulated finger ray on ulnar hand border (LB78)
  RadialLongitudinalHypoplasia = 21,// Congenital hypoplastic/shortened radius with compensatory ulnar bowing (LB99)
  DevelopmentalHipDysplasia = 22,   // Adult acetabular dysplasia (shallow roof) with coxa valga femoral neck (LB74.4)
  HalluxValgusDeformity = 23,       // Medial MT1 deviation + bunion exostosis + lateral hallux valgus angulation (FA31.0)
  DentalDeepCavityAndPus = 24,      // Deep open carious cavity + intradental necrotic pus chamber & periapical abscess (DA09.6)
  DentalRestorativeFilling = 25,    // Restorative Class I/II dental filling (Silver Amalgam or tooth-colored Composite Resin)
  DentalCrownAndBridge = 26,        // Full-coverage prosthetic Zirconia/Gold crown, 3-unit fixed bridge & root canal obturation
  DentalImplantFixture = 27,        // Osseointegrated Grade-5 Titanium threaded dental implant + abutment + ceramic crown
  DentalAttritionBruxism = 28,      // Occlusal/incisal bruxism tooth wear flattening crowns with exposed amber dentin islands (DA08.2)
  DentalExtrinsicStaining = 29,     // Heavy smoker's tar/nicotine, coffee & chromogenic cervical/fissure enamel staining (DA07.0)
  DentalToothLossEdentulism = 30,   // Extracted/missing permanent adult tooth with post-extraction alveolar ridge resorption
};

/// Prosthetic / restorative dental material selector for fillings, crowns, bridges, and implants.
enum class DentalRestorationMaterial : uint8_t {
  AutoDefault = 0,     // Amalgam for posterior fillings, Monolithic Zirconia Ceramic for crowns/implants
  SilverAmalgam = 1,   // Metallic silver-mercury alloy (~8500 HU)
  CompositeResin = 2,  // Tooth-colored nanoceramic composite resin (~1450 HU)
  MonolithicZirconia = 3, // Bright opalescent white zirconia ceramic (~3200 HU)
  GoldAlloy = 4,       // High-noble yellow dental gold alloy (~14000 HU)
};

struct SkeletalPathologySpec {
  SkeletalPathologyKind kind = SkeletalPathologyKind::Healthy;
  double severity_01 = 0.0;         // [0.0, 1.0] clinical stage / structural progression
  double cobb_angle_deg = 0.0;      // [0.0, 65.0] coronal Cobb angle for AdultScoliosis
  bool bilateral = false;           // Optional bilateral involvement (e.g., OA, Myeloma, CervicalRib, Polydactyly)
  uint8_t caries_icdas_stage = 0u;  // 0 = derive from severity_01; 1..6 = explicit ICDAS II lesion stage
  uint8_t caries_fdi_tooth = 46u;   // Primary affected adult permanent tooth (FDI notation, default 46 lower-right M1)
  bool periapical_osteolysis = false; // Periapical alveolar radiolucency/abscess at advanced caries (ICDAS 5-6)
  double plaque_index_01 = 0.0;     // [0.0, 1.0] Silness-Loe plaque biofilm coverage (0 = derive from severity_01)
  uint8_t calculus_grade_0to3 = 0u; // 0 = derive from severity_01; 1..3 = Greene-Vermillion tartar grade (CI-S)
  double periodontal_bone_loss_01 = 0.0; // [0.0, 1.0] horizontal alveolar bone loss / root exposure
  DentalRestorationMaterial restoration_material = DentalRestorationMaterial::AutoDefault;
  bool include_fixed_bridge = false;  // When DentalCrownAndBridge is active, bridges across adjacent missing pontic!
  bool include_root_canal_endo = false; // Adds radiopaque gutta-percha root canal cones inside restored tooth roots
};

inline constexpr size_t kMaxPathologyLayers = 8u;

/// Mastoid air-cell pneumatization phenotype (strongly coupled to sigmoid sinus anterior position, PMID:8891487).
enum class MastoidPneumatizationType : uint8_t {
  Pneumatic = 0,  // Extensive air cells (~8-18 cm^3), wider EAC-to-sigmoid corridor (~11-15 mm)
  Diploic = 1,    // Mixed marrow & air cells (~4-8 cm^3), intermediate corridor (~8-11 mm)
  Sclerotic = 2,  // Dense sclerotic mastoid (~1-3.5 cm^3), anteriorly encroaching sigmoid sinus (~5-8 mm)
};

/// Sub-millimeter petrous temporal pyramid & endocranial skull-base surgical micro-anatomy parameters.
struct TemporalMicroAnatomySpec {
  MastoidPneumatizationType mastoid_pneumatization = MastoidPneumatizationType::Pneumatic;
  double mastoid_air_cell_volume_cm3 = 11.5;      // [1.0, 22.0] cm^3 pneumatic mastoid volume
  double sigmoid_sinus_depth_mm = 11.8;           // [4.5, 16.0] mm distance from EAC to anterior sigmoid sinus margin
  double gruber_ligament_ossification_01 = 0.65;  // [0.0, 1.0] ossification of lig. petrosphenoidale (Dorello's canal roof)
  double tegmen_tympani_thickness_mm = 1.1;       // [0.15, 2.8] mm (<0.4 mm indicates tegmen dehiscence risk)
  bool superior_canal_dehiscence = false;         // SCDS bony defect over eminentia arcuata (PMID:33522990)
};

/// Systemic extracellular matrix (ECM) protein modifiers (1.0 = healthy adult baseline).
/// Lowering specific components mechanistically drives connective tissue dysplasias
/// (Marfan, Ehlers-Danlos spectrum, Osteogenesis Imperfecta) and aging elastosis.
struct ECMMaterialProfile {
  double collagen_I_factor = 1.0;    // Bone, tendon, dermis tensile strength
  double collagen_III_factor = 1.0;  // Vascular media, hollow organ walls
  double collagen_V_factor = 1.0;    // Dermal fibril assembly (classic EDS)
  double fibrillin_1_factor = 1.0;   // Elastic microfibrils, aorta, zonules (Marfan)
  double elastin_factor = 1.0;       // Skin recoil, arterial compliance
  double crosslink_factor = 1.0;     // Enzymatic lysyl-oxidase cross-linking
};

/// Systemic nutritional, catabolic, and dermal-barrier parameters for modeling
/// healthy baselines through extreme dystrophy/cachexia without mesh collapse.
struct MetabolicCatabolicProfile {
  double skeletal_muscle_mass_index = 8.4;   // ASM/height^2 (kg/m^2); Wave 1 DXA sarcopenia cut-offs: 7.26 M / 5.5 F
  double body_fat_fraction = 0.20;           // Total adipose fraction [0.03, 0.65]
  double serum_albumin_g_L = 42.0;           // Normal 35-50 g/L; <25 drives Starling hypoalbuminemic edema
  double hydration_fraction = 1.0;           // 1.0 = euhydrated; modulates turgor, disc height, hematocrit
  double min_dermal_barrier_mm = 1.2;        // Unilateral bone-SDF contact floor preventing poke-through in cachexia
};

/// Dynamic physiological, hormonal, and exertion state coupled to fluids & SSS rendering.
struct PhysiologicalState {
  double core_temperature_c = 37.0;
  double metabolic_exertion_w = 85.0;        // Basal ~80-100 W; vigorous dance/exercise 400-1000 W
  double sweat_rate_g_per_min = 0.0;         // Drives thin-film skin wetness & evaporative cooling
  double dermal_blood_volume_fraction = 0.02;// Modulates hyperemia/flushing in multi-layer skin SSS
  double parity_count = 0.0;                 // Adult parity (>= 0) affecting pelvic floor & pedal ray geometry
  double pregnancy_weeks = 0.0;              // 0.0 (non-pregnant) to 42.0; triggers relaxin & uterine remodeling
  double menstrual_cycle_day = 0.0;          // 0.0 (inactive/male) or 1.0..28.0
  double mucosal_inflammation_index = 0.0;   // [0, 1] acute mucosal swelling (e.g., rhinitis or duct edema)
};

/// Parametric adult soft-tissue, somatotype & external perineal biodiversity profile (ages 18-95).
/// Defaults represent the neutral reference adult baseline so existing presets remain unchanged,
/// while individual somatotypes, breast morphologies, and FULL-edition external perineal/genital
/// adipose-mucosal variations can be configured along peer-reviewed clinical distributions
/// (ANSUR II [Gordon 2014], Avsar 2010, Mallucci 2012, Lloyd 2005, Kreklau 2018 [n=657],
/// Veale 2015 [n=15,521], and PMC12941697 [2026 labia minora meta-analysis]).
struct BodyPhenotypeParams {
  // Whole-body adipose distribution & somatotype biodiversity
  double gynoid_android_bias = 0.0;        // [-1.0..+1.0] -1=pear/gynoid hip-dominant, +1=android/upper-trunk
  double waist_taper_bias = 0.0;           // [-1.0..+1.0] +1=narrower hourglass waist, -1=fuller straight waist
  double gluteal_projection_scale = 1.0;   // [0.65..1.55] standing gluteal prominence & posterior projection
  double thigh_fullness_scale = 1.0;       // [0.75..1.35] femoral/trochanteric adipose fullness

  // Adult female mammary biodiversity (Avsar 2010; Mallucci 2012; Regnault ptosis grades)
  double breast_volume_scale = 1.0;        // [0.45..2.00] relative mammary volume multiplier
  double breast_ptosis_bias = 0.0;         // [-0.50..+1.50] gravity droop shift (Regnault grade modulation)
  double breast_upper_pole_bias = 0.0;     // [-1.0..+1.0] -1=teardrop 35/65, 0=45/55, +1=fuller upper pole 55/45

  // Adult external perineal & genital adipose-mucosal biodiversity (FULL edition ONLY;
  // strictly ignored and unbuilt in BS_EDITION_CENSORED!).
  // Female reference: Lloyd 2005 (n=50), Kreklau 2018 (n=657), PMC12941697 (2026 meta-analysis).
  double mons_pubis_fullness = 1.0;        // [0.45..1.85] suprapubic Camper fat pad prominence (~14-42 mm)
  double labia_majora_fullness = 1.0;      // [0.45..1.85] paired outer labial adipose mound fullness
  double labia_majora_length_mm = 93.0;    // [70.0..120.0] Lloyd 2005 / Kreklau 2018 AP labial length
  double pudendal_cleft_depth = 1.0;       // [0.40..1.85] midline rima pudendi crease depth & definition
  double labia_minora_protrusion_mm = -1.5; // [-4.0..+24.0] <0=tucked inside majora; >0=visible protrusion
  double labia_minora_asymmetry = 0.14;    // [-1.0..+1.0] natural L/R asymmetry (+ = Left slightly larger)
  double clitoral_hood_length_mm = 18.0;   // [6.0..32.0] preputium & glans complex length (Lloyd mean 19.1 mm)
  double perineal_body_length_mm = 31.0;   // [15.0..50.0] posterior fourchette to anus (Lloyd mean 31.3 mm)

  // Male reference: Veale et al. 2015 (BJU Int, n=15,521) — FULL edition ONLY.
  double male_flaccid_length_scale = 1.0;  // [0.65..1.45] relative to Veale 2015 mean 9.16 cm
  double male_flaccid_girth_scale = 1.0;   // [0.75..1.35] relative to Veale 2015 mean 9.31 cm
  double scrotal_fullness_scale = 1.0;     // [0.65..1.45] scrotal sac fullness & suspension
};

/// Complete parametric specification of one adult human instance (ages 18-95).
/// Default baseline: healthy 23y adult Female, 1.74 m, blue eyes, Northern/Northeastern European
/// (prior to age-related pubic symphysis stiffening/ossification), standing pose, EverydaySneakers
/// when clothed (automatically removed with outerwear unless overridden per-foot).
struct BodyGenome {
  double age_years = 23.0;
  double height_m = 1.74;
  BiologicalSex sex = BiologicalSex::Female;
  AncestryCluster ancestry = AncestryCluster::NorthernNortheasternEuropean;
  double skeletal_frame_scale = 1.0;         // [0.80, 1.25] relative biacromial/pelvic frame width
  double skin_melanin_fraction = 0.04;       // Epidermal melanosome fraction [0.01, 0.43]
  IrisColorPreset iris_color = IrisColorPreset::Blue;
  double iris_stromal_melanin = 0.06;        // [0.01, 1.0] low melanin -> Rayleigh-scattered blue eyes
  HairCurlClass hair_curl = HairCurlClass::Type1B;
  double hair_follicle_density_cm2 = 82.0;
  double eyelash_length_mm = 9.5;
  PosePreset initial_pose = PosePreset::Standing;
  ClothingPreset clothing =
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      ClothingPreset::Unclothed;
#else
      ClothingPreset::UnderwearOnly;
#endif
  GarmentPresentationMode garment_presentation =
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      GarmentPresentationMode::Unclothed;
#else
      GarmentPresentationMode::ClothedVisible;
#endif
  double garment_visual_opacity = 1.0;  // [0.0, 1.0]; base underwear stays 1.0 in CENSORED builds
  bool show_garment_contact_pressure_heatmap = false;
  GarmentStyleSpec garment_style{};
  ECMMaterialProfile ecm{};
  MetabolicCatabolicProfile metabolic{};
  PhysiologicalState physiology{};
  SkeletalPathologySpec skeletal_pathology{};
  /// Optional composable multi-pathology / congenital-anomaly stack (up to 8 simultaneous conditions!).
  /// Evaluated additively alongside `skeletal_pathology` so an adult can combine e.g. Scoliosis +
  /// Dental Plaque/Calculus + Caries on FDI 16 & 46 + C7 Cervical Rib + Hallux Valgus simultaneously.
  std::array<SkeletalPathologySpec, kMaxPathologyLayers> pathology_layers{};
  uint8_t pathology_layer_count = 0u;
  TemporalMicroAnatomySpec temporal_micro{};
  BodyPhenotypeParams phenotype{};
  std::string preset_id{};  // Optional named character preset identifier (empty for neutral baseline!)
};

/// Appends an additional condition to `BodyGenome::pathology_layers` (returns false if stack is full).
[[nodiscard]] bool add_pathology_layer(BodyGenome& genome, const SkeletalPathologySpec& layer) noexcept;

/// Resolves requested clothing preset under active compile-time edition rules.
[[nodiscard]] ClothingPreset enforce_edition_clothing(ClothingPreset requested) noexcept;

/// Resolves effective visual opacity for a garment layer under active compile-time edition rules.
/// In CENSORED builds, base underwear can never be visually hidden (returns 1.0).
[[nodiscard]] double resolve_garment_layer_opacity(
    GarmentPresentationMode mode, double requested_opacity, bool is_base_underwear) noexcept;

/// Returns physiologically calibrated default Footwear/GarmentStyleSpec metrics for a given FootwearPreset.
[[nodiscard]] GarmentStyleSpec make_footwear_style(FootwearPreset preset) noexcept;

/// Resolves active footwear for left or right foot independently, honoring
/// `auto_remove_footwear_with_outerwear` when outer clothing is removed while allowing single-shoe
/// removal or mismatched left/right footwear overrides.
[[nodiscard]] FootwearPreset resolve_effective_footwear(const BodyGenome& genome, bool is_left_foot) noexcept;

/// Validates all hard biological, physical, and edition invariants on a BodyGenome.
/// Returns empty string_view when valid, or an English diagnostic reason otherwise.
[[nodiscard]] std::string_view validate_body_genome(const BodyGenome& genome) noexcept;

}  // namespace bs
