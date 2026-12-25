// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Clinical Whole-Body MRI Visceral Organ Atlas Loader (`BORG0001`).
 *
 * Loads non-rigidly CT-registered adult internal organs, cardiac chambers, valves,
 * epicardial coronary trees, and thoracic great vessels derived from BodyParts3D 4.0
 * (BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0
 * International) registered via thoracic/abdominal bone-anchored 3D Thin-Plate Splines
 * onto our 102-adult OpenSkeleton clinical CT statistical shape model.
 *
 * Every structure maintains strict `morph=1, rig=1` topological invariance across adult sex
 * (`Female 23y <-> Male 25y`), adult aging (`23y <-> 85y`), and dynamic physiological
 * deformation (`d_cycle`: cardiac systolic contraction / Windkessel arterial pulse / respiratory).
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {

enum class OrganSystemWave : uint8_t {
  HeartAndGreatVessels = 1u,
  LungsAndAirway = 2u,
  HepatobiliarySpleen = 3u,
  Gastrointestinal = 4u,
  RenalUrinary = 5u,
  CentralNervous = 6u,
  ReproductiveEndocrine = 7u,
  LymphaticVascular = 8u,
};

enum class CardiacStructureRole : uint8_t {
  GenericOrgan = 0u,
  VentricularMyocardium = 1u,
  AtrialWall = 2u,
  ChamberCavity = 3u,
  PapillaryMuscle = 4u,
  AorticValveCusp = 5u,
  PulmonaryValveCusp = 6u,
  MitralValveLeaflet = 7u,
  TricuspidValveLeaflet = 8u,
  CoronaryArtery = 9u,
  CoronaryVein = 10u,
  SystemicGreatArtery = 11u,
  PulmonaryGreatArtery = 12u,
  PulmonaryGreatVein = 13u,
  SystemicGreatVein = 14u,
};

enum class RespiratoryStructureRole : uint8_t {
  GenericRespiratory = 0u,
  RightUpperLobe = 1u,
  RightMiddleLobe = 2u,
  RightLowerLobe = 3u,
  LeftUpperLobe = 4u,
  LeftLowerLobe = 5u,
  Trachea = 6u,
  MainBronchus = 7u,
  LobarSegmentalBronchi = 8u,
  LarynxCartilage = 9u,
  ThoracicDiaphragm = 10u,
  ParietalPleuraSac = 11u,
};

enum class HepatobiliaryStructureRole : uint8_t {
  GenericHepatobiliary = 0u,
  LiverSegment1Caudate = 1u,
  LiverSegment2LeftLatSup = 2u,
  LiverSegment3LeftLatInf = 3u,
  LiverSegment4LeftMed = 4u,
  LiverSegment5RightAntInf = 5u,
  LiverSegment6RightPostInf = 6u,
  LiverSegment7RightPostSup = 7u,
  LiverSegment8RightAntSup = 8u,
  Gallbladder = 9u,
  ExtrahepaticBiliaryDuct = 10u,
  IntrahepaticBiliaryTree = 11u,
  PortalVenousSystem = 12u,
  HepaticVeinSystem = 13u,
  CeliacHepaticSplenicArtery = 14u,
  AbdominalGreatVessel = 15u,
  PancreasParenchyma = 16u,
  PancreaticDuct = 17u,
  Spleen = 18u,
  LiverUnifiedCapsule = 19u,
};

enum class GastrointestinalStructureRole : uint8_t {
  GenericGI = 0u,
  Esophagus = 1u,
  Stomach = 2u,
  Duodenum = 3u,
  Jejunum = 4u,
  Ileum = 5u,
  Cecum = 6u,
  VermiformAppendix = 7u,
  AscendingColon = 8u,
  TransverseColon = 9u,
  DescendingSigmoidColon = 10u,
  Rectum = 11u,
  TaeniaeColi = 12u,
  MesenteryPeritoneum = 13u,
  GiArterialArcade = 14u,
  GiVenousArcade = 15u,
};

enum class RenalStructureRole : uint8_t {
  GenericRenal = 0u,
  LeftKidney = 1u,
  RightKidney = 2u,
  LeftAdrenal = 3u,
  RightAdrenal = 4u,
  LeftUreterPelvis = 5u,
  RightUreterPelvis = 6u,
  UrinaryBladder = 7u,
  Urethra = 8u,
  RenalArteryTree = 9u,
  RenalVeinTree = 10u,
  SuprarenalArteries = 11u,
  SuprarenalVeins = 12u,
  CommonIliacArteries = 13u,
  CommonIliacVeins = 14u,
};

enum class CnsStructureRole : uint8_t {
  GenericCns = 0u,
  LeftCerebralHemisphere = 1u,
  RightCerebralHemisphere = 2u,
  CorpusCallosum = 3u,
  LeftWhiteMatter = 4u,
  RightWhiteMatter = 5u,
  VentricularSystem = 6u,
  ChoroidPlexus = 7u,
  ThalamusHypothalamus = 8u,
  BasalGanglia = 9u,
  HippocampusAmygdala = 10u,
  LeftCerebellum = 11u,
  RightCerebellum = 12u,
  Brainstem = 13u,
  PituitaryPineal = 14u,
  OpticApparatus = 15u,
  CircleOfWillis = 16u,
  TentoriumCerebelli = 17u,
  SpinalCord = 18u,
};

enum class EndocrineReproductiveRole : uint8_t {
  GenericEndocrine = 0u,
  ThymusLeft = 1u,
  ThymusRight = 2u,
  InferiorThyroidArteries = 3u,
  ThyroidGland = 4u,
  ParathyroidGlands = 5u,
  FemaleUterus = 6u,
  FemaleFallopianTubes = 7u,
  FemaleOvaries = 8u,
  MaleProstate = 9u,
  MaleSeminalVesicles = 10u,
  MaleVasDeferens = 11u,
};

enum class LymphaticStructureRole : uint8_t {
  GenericLymphatic = 0u,
  InternalJugularVeins = 1u,
  SubclavianVeins = 2u,
  CisternaChyli = 3u,
  ThoracicDuct = 4u,
  RightLymphaticDuct = 5u,
  RegionalLymphNodeChains = 6u,
};

struct OrganAtlasStructure {
  std::string fj_id;
  std::string fma_id;
  std::string name;
  uint8_t wave_id = 1u;          // OrganSystemWave (1 = Heart & Great Vessels)
  uint8_t role_id = 0u;          // CardiacStructureRole (or wave-specific role)
  uint8_t material_kind = 100u;  // Default BoneMaterialKind (100 = CardiacMyocardium)
  int8_t side = 0;               // +1=Left (+X), -1=Right (-X), 0=Midline

  float scale_male = 0.0f;
  float scale_age = 0.0f;
  float scale_cycle = 0.0f;      // Cardiac systole / arterial Windkessel pulse vector scale
  float hounsfield_units = 45.0f;
  float volume_cm3_f = 0.0f;

  uint32_t num_verts = 0u;
  uint32_t num_tris = 0u;

  std::vector<float> pos_female;     // num_verts * 3 (Female 23y 1.74m baseline meters)
  std::vector<int16_t> d_male;       // num_verts * 3 (quantized: delta = d_male * scale_male)
  std::vector<int16_t> d_age;        // num_verts * 3 (quantized: delta = d_age * scale_age)
  std::vector<int16_t> d_cycle;      // num_verts * 3 (quantized physiological cycle delta)
  std::vector<uint8_t> mat_id;       // num_verts (per-vertex BoneMaterialKind)
  std::vector<uint8_t> ao;           // num_verts (baked crevice + sulcus AO)
  std::vector<uint8_t> joint_id;     // num_verts (primary RigJointId 0..19)
  std::vector<uint8_t> joint_id_b;   // num_verts (secondary RigJointId 0..19)
  std::vector<uint8_t> joint_w_a;    // num_verts (primary blend weight [0..255] -> [0.0..1.0])
  std::vector<uint32_t> indices;     // num_tris * 3
};

class OrganAtlas {
 public:
  bool load(const std::string& path);
  [[nodiscard]] bool is_loaded() const noexcept { return !structures_.empty(); }
  [[nodiscard]] const std::vector<OrganAtlasStructure>& structures() const noexcept { return structures_; }
  [[nodiscard]] const std::string& attribution() const noexcept { return attribution_; }

  float ref_female_height_m = 1.74f;
  float ref_male_height_m = 1.78f;
  float ref_age_young = 23.0f;
  float ref_age_old = 85.0f;
  float ref_med_f23[3] = {0.0f, 1.32f, 0.02f};
  float ref_med_m25[3] = {0.0f, 1.35f, 0.02f};
  float ref_med_f85[3] = {0.0f, 1.28f, 0.02f};

  static void register_search_dir_from_file(const std::string& sibling_file_path);
  [[nodiscard]] static const OrganAtlas* global();

 private:
  std::string attribution_;
  std::vector<OrganAtlasStructure> structures_;
};

}  // namespace bs::anatomy
