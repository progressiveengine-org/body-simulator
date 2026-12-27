// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Mechanistic Adult Human Genotype, HIrisPlex-S SNP Panel, Haplogroups & Phenotype Synthesizer
 * (`bs_core`, C++26, strictly adults 18.0-95.0 years).
 *
 * Bridges real peer-reviewed human pigmentation, hair morphology, and musculoskeletal GWAS loci
 * into deterministic quantitative phenotype traits and optical chromophore parameters:
 *   - HIrisPlex-S forensic pigmentation panel (Walsh et al. 2017; Chaitanya et al. 2018,
 *     PMID:29653363): HERC2/OCA2 (rs12913832), SLC24A5 (rs1426654), SLC45A2 (rs16891982),
 *     MC1R (rs1805007, rs1805008), IRF4 (rs12203592), KITLG (rs12821256), TYR (rs1042602),
 *     OCA2 (rs1800407), SLC24A4 (rs12896399).
 *   - Follicular & structural loci: EDAR V370A (rs3827760, Kamberov et al. 2013),
 *     TCHH (rs11803731, Medland et al. 2009), PRSS53 (rs17646946), PAX3 (rs4864809),
 *     ACTN3 R577X (rs1815739), FTO (rs9939609), ADH1B (rs1229984).
 *   - Quantitative Individual Typology Angle (ITA deg) & Fitzpatrick I-VI skin classification
 *     (Del Bino & Bernerd 2013, Br J Dermatol, PMID:23909976) and spectral skin scattering radii
 *     (Donner & Jensen 2005; Jacques 2013, Phys Med Biol).
 *   - Includes curated adult presets (ages 20-64) for all 12 Baunatal Union key characters plus
 *     the canonical Northern European female baseline and Fitzpatrick I-VI diversity benchmarks.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "core/body_params.h"

namespace bs {

/// Diploid SNP allele dosage (0 = ancestral/reference homozygote, 1 = heterozygote, 2 = derived homozygote).
struct HumanSnpPanel {
  // Core HIrisPlex-S pigmentation loci
  uint8_t rs12913832_herc2_g = 2u;    // HERC2/OCA2: 2(GG)=blue, 1(AG)=green/hazel, 0(AA)=brown
  uint8_t rs1426654_slc24a5_a = 2u;   // SLC24A5 Thr111Ala: 2(AA)=West-Eurasian light, 0(GG)=ancestral dark
  uint8_t rs16891982_slc45a2_g = 2u;  // SLC45A2 Phe374Leu: 2(GG)=light European skin/hair, 0(CC)=dark
  uint8_t rs1805007_mc1r_t = 0u;      // MC1R R151C: pheomelanin, freckling, red/strawberry shift
  uint8_t rs1805008_mc1r_t = 0u;      // MC1R R160W: pheomelanin, solar sensitivity, freckling
  uint8_t rs12203592_irf4_t = 1u;     // IRF4: freckling, fair skin, earlier hair graying
  uint8_t rs12821256_kitlg_c = 1u;    // KITLG: enhancer for blonde hair
  uint8_t rs1042602_tyr_a = 1u;       // TYR S192Y: tyrosinase reduction, freckles, light tone
  uint8_t rs1800407_oca2_t = 0u;      // OCA2 R419Q: green/hazel iris modifier
  uint8_t rs12896399_slc24a4_t = 1u;  // SLC24A4: light hair/iris modifier

  // Follicular, craniofacial & metabolic loci
  uint8_t rs3827760_edar_g = 0u;      // EDAR V370A: straight thick hair shaft, lower beard density, Asian morphology
  uint8_t rs11803731_tchh_t = 0u;     // TCHH: 0(AA)=straighter, 1(AT)=wavy, 2(TT)=curlier European hair
  uint8_t rs17646946_prss53_a = 0u;   // PRSS53: secondary hair wave/curl modifier
  uint8_t rs4864809_pax3_a = 1u;      // PAX3: nasion projection / nasal root height
  uint8_t rs1815739_actn3_c = 1u;     // ACTN3 R577X: 2(CC/RR)=power/hypertrophy, 0(TT/XX)=endurance
  uint8_t rs9939609_fto_a = 0u;       // FTO: adiposity polygenic predisposition
  uint8_t rs1229984_adh1b_t = 0u;     // ADH1B: alcohol dehydrogenase / vascular flushing propensity

  // Stage 4.30 Clinical GWAS Disease-Susceptibility Loci (peer-reviewed ClinVar / UK Biobank / GWAS Catalog)
  uint8_t rs429358_apoe_e4 = 0u;      // APOE e4 (C): late-onset Alzheimer's (OR ~3.2 het / ~12 hom) & LDL/CAD
  uint8_t rs7903146_tcf7l2_t = 0u;    // TCF7L2 (T): strongest common Type 2 Diabetes locus (OR ~1.40/allele)
  uint8_t rs1333049_9p21_c = 0u;      // 9p21.3 CDKN2B-AS1 (C): CAD, AMI & Thoracic Aortic Aneurysm (OR ~1.30/allele)
  uint8_t rs6511720_ldlr_g = 1u;      // LDLR (G risk vs T protective): LDL-cholesterol & atherosclerosis
  uint8_t rs28929474_serpina1_z = 0u; // SERPINA1 Pi*Z (E342K): Alpha-1 Antitrypsin panacinar COPD & cirrhosis
  uint8_t rs738409_pnpla3_g = 0u;     // PNPLA3 I148M (G): MASLD hepatic steatosis & cirrhosis (OR ~2.1/allele)
  uint8_t rs1800012_col1a1_t = 0u;    // COL1A1 Sp1 (T): lower bone mineral density & osteoporotic fracture risk
  uint8_t rs6025_f5_leiden_a = 0u;    // Factor V Leiden R506Q (A): APC resistance -> DVT / Pulmonary Embolism
  uint8_t rs2476601_ptpn22_t = 0u;    // PTPN22 R620W (T): shared autoimmunity (T1DM, RA, SLE, Graves')
  uint8_t rs2187668_hla_dq2_t = 0u;   // HLA-DQ2.5 (T): Celiac Disease villous atrophy & autoimmune predisposition
  uint8_t rs34637584_lrrk2_a = 0u;    // LRRK2 G2019S (A): high-penetrance Parkinson's disease susceptibility
  uint8_t rs16890979_slc2a9_c = 1u;   // SLC2A9 Val253Ile (C risk): renal urate retention & Gout hyperuricemia
  uint8_t rs10484554_hla_c06_t = 0u;  // HLA-C*06:02 (T): Psoriasis vulgaris plaque susceptibility (OR ~3.5/allele)
  uint8_t rs35705950_muc5b_t = 0u;    // MUC5B promoter (T): Idiopathic Pulmonary Fibrosis (OR ~5.0 het / ~15 hom)
};

/// Individual acquired cutaneous markings & environmental solar history (adult 18-95y).
struct CutaneousHistorySpec {
  float uv_tan_01 = 0.12f;               // [0..1] facultative melanogenesis / outdoor sun exposure
  float freckle_expression_01 = 0.15f;   // [0..1] additive expression scaling genetic ephelides
  float eyebrow_scar_01 = 0.0f;          // [0..1] healed linear scar across left eyebrow (e.g. Maxim Walter)
  float cheek_burn_scar_01 = 0.0f;       // [0..1] healed electrical arc-burn scar on right cheek (e.g. Nico Becker)
  float forearm_grime_01 = 0.0f;         // [0..1] subtle workshop/outdoor skin weathering on forearms/hands
};

/// Complete adult genetic, haplogroup & polygenic identity specification.
struct HumanGenotype {
  std::string_view preset_id = "canonical_female_23";
  std::string_view display_name = "Canonical Adult Female (23y Baseline)";
  std::string_view y_haplogroup = "None (XX)";
  std::string_view mt_haplogroup = "U5a1";
  AncestryCluster ancestry = AncestryCluster::NorthernNortheasternEuropean;

  BiologicalSex sex = BiologicalSex::Female;
  double age_years = 23.0;
  double height_m = 1.74;

  HumanSnpPanel snps{};
  CutaneousHistorySpec markings{};

  // Polygenic z-scores (standard normal [-2.5, +2.5])
  float polygenic_height_z = 0.0f;
  float polygenic_muscle_z = 0.0f;      // Modulates baseline SMMI
  float polygenic_adiposity_z = 0.0f;   // Modulates baseline body fat fraction
  float polygenic_frame_z = 0.0f;       // Modulates skeletal_frame_scale
  float beard_grooming_01 = 0.0f;       // [0..1] adult male beard/stubble presentation (0 = clean-shaven / female)
};

/// Mechanistically derived phenotype and physical optical output from a HumanGenotype.
struct GenotypePhenotype {
  uint8_t fitzpatrick_type = 2u;                  // Clinical Fitzpatrick phototype I..VI (1..6)
  float ita_deg = 52.0f;                          // Del Bino & Bernerd Individual Typology Angle (-55..+68 deg)
  float constitutive_eumelanin_01 = 0.055f;       // Baseline epidermal melanosome fraction
  float effective_eumelanin_01 = 0.065f;          // Constitutive + facultative UV tan
  float pheomelanin_01 = 0.045f;                  // Warm red-yellow epidermal chromophore (MC1R)
  float freckle_density_01 = 0.10f;               // Resulting ephelides intensity [0..1]
  float dermal_hemoglobin_base_01 = 0.42f;        // Baseline cutaneous papillary plexus visibility [0..1]

  IrisColorPreset iris_color = IrisColorPreset::Blue;
  float iris_melanin_01 = 0.06f;                  // Anterior stromal melanin [0.01..1.0]
  std::array<float, 3> iris_rgb_linear{0.16f, 0.42f, 0.68f};

  HairCurlClass hair_curl = HairCurlClass::Type1B;
  float hair_eumelanin_01 = 0.28f;                // [0.02..0.98]
  float hair_pheomelanin_01 = 0.14f;              // [0.00..0.95]
  float hair_graying_fraction_01 = 0.0f;          // [0..1] age + IRF4 follicular melanocyte senescence
  float hair_shaft_diameter_um = 72.0f;           // [52..105] um (EDAR V370A thickens shaft)
  float beard_density_01 = 0.0f;                  // [0..1] male androgenic beard density

  // Physically derived linear skin reflectance & wavelength-dependent SSS radii (mm)
  std::array<float, 3> skin_albedo_linear{0.76f, 0.56f, 0.47f};
  std::array<float, 3> sss_radius_mm{3.55f, 1.32f, 0.66f};

  // Recommended musculoskeletal/adiposity baselines coupled to ACTN3/FTO/COL1A1/PAX3/polygenic scores
  double derived_smmi = 7.8;
  double derived_body_fat_fraction = 0.21;
  double derived_frame_scale = 1.0;
  float derived_nasal_bridge_z = 0.0f;       // PAX3 rs4864809 nasion height z-shift [-1..+1]
  float derived_bone_density_z = 0.0f;       // COL1A1 Sp1 + frame skeletal BMD z-shift [-2..+1.5]
};

/// Curated adult character & Fitzpatrick diversity presets (strictly ages 20-64; NO minors!).
enum class CharacterGenotypePreset : uint8_t {
  CanonicalFemale23 = 0u,
  // 12 Adult Baunatal Union Key Characters (docs/design/08-key-characters.md, ages 20-64)
  LukasWeber = 1u,          // 22y M — City Hall Speaker
  ArtjomReichert = 2u,      // 22y M — Allied Factory Lead Machinist
  KemalKeller = 3u,         // 23y M — Parkhaus ZOB Vehicles & Gunsmith
  MarekSchaefer = 4u,       // 21y M — Community Warehouses Logistics
  AnnaHartmann = 5u,        // 58y F — Tafel & THS Family/Social Aid
  TimurEckhardt = 6u,       // 20y M — DARC HQ BaunaMesh Radio
  HannahMoeller = 7u,       // 22y F — Erich-Kaestner Clinic Surgeon
  HeinrichEngelhardt = 8u,  // 64y M — Pathology & -75 C Cryo Bio-Bank
  JonasSchilling = 9u,      // 23y M — Cryo Zone Biologist
  MaximWalter = 10u,        // 21y M — Habichtswald Senior Hunter
  NicoBecker = 11u,         // 21y M — 110 kV Line 1012 Vanguard
  LeonDietrich = 12u,       // 23y M — SE Outskirts Underground Broker
  // Reference Fitzpatrick phototype diversity benchmarks (adult 24y)
  FitzpatrickTypeI = 13u,
  FitzpatrickTypeIII = 14u,
  FitzpatrickTypeIV = 15u,
  FitzpatrickTypeV = 16u,
  FitzpatrickTypeVI = 17u,
  // 6 Adult Akiem Technik (S2) Base Characters (ages 19-44; strictly adults!)
  KatjaLindemann = 18u,     // 26y F — "Defib" Trauma Surgeon
  HannesVogt = 19u,         // 44y M — "Isolator" Senior Electrician
  MalikOeztuerk = 20u,      // 19y M — "Optik" FPV Drone & Fiber Comms
  OlafKramer = 21u,         // 39y M — "Bugor" PvP Mountain Veteran & Boxer
  SabineSova2 = 22u,        // 23y F — "Sova-2" Parapet Lookout
  JensSova1 = 23u,          // 24y M — "Sova-1" Roof & Gate Lookout
  // 8 Adult Outer Zone, Kassel & Epoch (1910 / 1810) Characters (ages 27-67; completes full 26/26 cast!)
  IngaRichter = 24u,              // 41y F — "Schild" Police Commander & Checkpoint #4
  ViktorKowalski = 25u,           // 50y M — "Tossol" Garage Triftweg 150 & Cryobank S1
  MartaVogel = 26u,               // 34y F — "Vydelka" Hunter & Tanner, Firnsbachtal S3
  DamirKovac = 27u,               // 35y M — "Rezak" Leader of Urban Outcasts (Kulturbahnhof)
  MeiLinChen = 28u,               // 36y F — "Skalpel" Underground Surgeon (Klinikum Kassel)
  KarlHeinzBrenner = 29u,         // 67y M — Hermit of Weinbergbunker (Habichtswald)
  KlaraBergmann = 30u,            // 27y F — Watchmaker's Daughter & 1910 Anomaly Guide
  FriedrichVonLichtenberg = 31u,  // 46y M — Natural Philosopher & Engineer [1810]
  // Phase C2 Athletic / Outdoor & Urban Cast (#27 Lina Berger, #29 Kira Neumann; strictly adults!)
  LinaBerger = 32u,               // 24y F — Mountaineer & Meshtastic Alpine Climber (#27)
  KiraNeumann = 33u,              // 21y F — Parkour Athlete & Skateboarder (#29)
};

inline constexpr size_t kCharacterGenotypePresetCount = 34u;
inline constexpr size_t kBaunatalAdultCastCount = 12u;
inline constexpr size_t kAkiemS2AdultCastCount = 6u;
inline constexpr size_t kOuterZoneAdultCastCount = 8u;

/// Returns the curated HumanGenotype for a preset (strictly adult ages 18-95).
[[nodiscard]] HumanGenotype make_character_genotype_preset(CharacterGenotypePreset preset) noexcept;

/// Parses a CLI/UI preset slug (e.g. "hannah_moeller", "kemal_keller", "fitz6") into a preset enum.
[[nodiscard]] bool parse_character_genotype_preset(
    std::string_view slug, CharacterGenotypePreset& out_preset) noexcept;

/// Evaluates mechanistic quantitative phenotype, Fitzpatrick/ITA, chromophores, iris & hair from SNPs.
[[nodiscard]] GenotypePhenotype evaluate_human_genotype(const HumanGenotype& gt) noexcept;

/// Synchronizes a BodyGenome with a HumanGenotype while preserving adult invariants and edition rules.
void apply_genotype_to_body_genome(BodyGenome& genome, const HumanGenotype& gt) noexcept;

/// Validates SNP allele bounds (0..2), adult age bounds (18-95y), and finite polygenic scores.
[[nodiscard]] std::string_view validate_human_genotype(const HumanGenotype& gt) noexcept;

}  // namespace bs
