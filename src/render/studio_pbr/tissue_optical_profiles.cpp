// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Physically calibrated optical profiles for all biological tissue materials, age-dependent
 * cranial suture synostosis (Meindl & Lovejoy 1985), Blender 4 / Wrensch AgX tone mapping,
 * and studio key-light direction presets.
 */
#include "render/osteology_studio_pbr.h"

#include <algorithm>
#include <cmath>

namespace bs::render {

namespace {
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

float fresnel_f0_from_ior(float ior) noexcept {
  const float r = (ior - 1.0f) / std::max(ior + 1.0f, 1e-4f);
  return r * r;
}

float cranial_suture_visibility_for_age(double age_years) noexcept {
  // Meindl & Lovejoy (1985, PMID:4073235): open serrate sutures in young adults (18-28y)
  // progressively synostose/obliterate through middle and late adulthood (35-95y).
  const float age_morph = static_cast<float>((age_years - 28.0) / (82.0 - 28.0));
  const float t = std::clamp((age_morph - 0.12f) / (1.08f - 0.12f), 0.0f, 1.0f);
  const float smooth = t * t * (3.0f - 2.0f * t);
  return 1.0f - 0.84f * smooth;
}

TissueOpticalProfile tissue_optical_profile(anatomy::BoneMaterialKind kind) noexcept {
  using K = anatomy::BoneMaterialKind;
  switch (kind) {
    case K::CorticalBone:
      return {"cortical_bone", {0.72f, 0.63f, 0.49f}, {0.96f, 0.48f, 0.22f}, 0.34f, 1.52f, fresnel_f0_from_ior(1.52f), 0.26f, 0.18f, 0.40f, 1350.0f};
    case K::IntervertebralDisc:
      return {"intervertebral_disc", {0.50f, 0.53f, 0.55f}, {0.78f, 0.76f, 0.74f}, 0.30f, 1.44f, fresnel_f0_from_ior(1.44f), 0.46f, 0.16f, 0.54f, 85.0f};
    case K::CostalCartilage:
      return {"costal_cartilage", {0.59f, 0.65f, 0.66f}, {0.76f, 0.82f, 0.86f}, 0.28f, 1.42f, fresnel_f0_from_ior(1.42f), 0.36f, 0.22f, 0.64f, 120.0f};
    case K::DentalEnamel:
      return {"dental_enamel", {0.95f, 0.92f, 0.85f}, {1.00f, 0.86f, 0.62f}, 0.14f, 1.62f, fresnel_f0_from_ior(1.62f), 0.52f, 0.07f, 0.62f, 2650.0f};
    case K::PubicSymphysis:
      return {"pubic_symphysis", {0.48f, 0.53f, 0.56f}, {0.78f, 0.76f, 0.74f}, 0.28f, 1.44f, fresnel_f0_from_ior(1.44f), 0.48f, 0.14f, 0.52f, 95.0f};
    case K::EndostealMarrow:
      return {"endosteal_marrow", {0.34f, 0.17f, 0.09f}, {0.88f, 0.28f, 0.16f}, 0.64f, 1.40f, fresnel_f0_from_ior(1.40f), 0.28f, 0.18f, 0.35f, 45.0f};
    case K::NeoplasticOsteoid:
      return {"neoplastic_osteoid", {0.54f, 0.30f, 0.18f}, {0.92f, 0.24f, 0.18f}, 0.50f, 1.48f, fresnel_f0_from_ior(1.48f), 0.28f, 0.20f, 0.38f, 680.0f};
    case K::OsteolyticLesion:
      return {"osteolytic_lesion", {0.14f, 0.024f, 0.022f}, {0.72f, 0.14f, 0.14f}, 0.82f, 1.38f, fresnel_f0_from_ior(1.38f), 0.18f, 0.24f, 0.18f, 40.0f};
    case K::SyndesmophyteOssification:
      return {"syndesmophyte_ossification", {0.62f, 0.52f, 0.36f}, {0.92f, 0.52f, 0.26f}, 0.46f, 1.52f, fresnel_f0_from_ior(1.52f), 0.18f, 0.22f, 0.32f, 1180.0f};
    case K::NeuralCanal:
      return {"neural_canal", {0.78f, 0.54f, 0.085f}, {1.00f, 0.82f, 0.25f}, 0.30f, 1.42f, fresnel_f0_from_ior(1.42f), 0.45f, 0.15f, 0.46f, 40.0f};
    case K::ArterialCanal:
      return {"arterial_canal", {0.62f, 0.048f, 0.055f}, {1.00f, 0.20f, 0.18f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.64f, 0.11f, 0.48f, 55.0f};
    case K::VenousSinusGroove:
      return {"venous_sinus_groove", {0.055f, 0.18f, 0.62f}, {0.24f, 0.46f, 1.00f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.58f, 0.12f, 0.40f, 52.0f};
    case K::LabyrinthMembrane:
      return {"labyrinth_membrane", {0.08f, 0.58f, 0.64f}, {0.25f, 0.90f, 0.95f}, 0.22f, 1.38f, fresnel_f0_from_ior(1.38f), 0.68f, 0.10f, 0.52f, 35.0f};
    case K::AirCellCavity:
      return {"air_cell_cavity", {0.08f, 0.17f, 0.24f}, {0.24f, 0.45f, 0.60f}, 0.60f, 1.00f, 0.02f, 0.14f, 0.28f, 0.20f, -950.0f};
    case K::DentalDentin:
      return {"dental_dentin", {0.69f, 0.58f, 0.32f}, {0.96f, 0.68f, 0.32f}, 0.34f, 1.54f, fresnel_f0_from_ior(1.54f), 0.26f, 0.18f, 0.44f, 1750.0f};
    case K::DentalPulp:
      return {"dental_pulp", {0.62f, 0.072f, 0.105f}, {1.00f, 0.20f, 0.24f}, 0.24f, 1.38f, fresnel_f0_from_ior(1.38f), 0.72f, 0.10f, 0.62f, 35.0f};
    case K::CariesLesion:
      return {"caries_lesion", {0.07f, 0.026f, 0.010f}, {0.35f, 0.14f, 0.05f}, 0.86f, 1.45f, fresnel_f0_from_ior(1.45f), 0.08f, 0.30f, 0.06f, 65.0f};
    case K::TrabecularArch:
      return {"trabecular_arch", {0.68f, 0.56f, 0.38f}, {0.94f, 0.56f, 0.28f}, 0.44f, 1.50f, fresnel_f0_from_ior(1.50f), 0.20f, 0.20f, 0.42f, 780.0f};
    case K::ArticularCartilage:
      return {"articular_cartilage", {0.76f, 0.81f, 0.84f}, {0.76f, 0.88f, 0.95f}, 0.13f, 1.41f, fresnel_f0_from_ior(1.41f), 0.88f, 0.06f, 0.68f, 95.0f};
    case K::DentalPlaque:
      return {"dental_plaque", {0.86f, 0.81f, 0.52f}, {0.96f, 0.86f, 0.48f}, 0.76f, 1.37f, fresnel_f0_from_ior(1.37f), 0.14f, 0.28f, 0.36f, 18.0f};
    case K::DentalCalculus:
      return {"dental_calculus", {0.62f, 0.50f, 0.24f}, {0.78f, 0.56f, 0.22f}, 0.74f, 1.50f, fresnel_f0_from_ior(1.50f), 0.06f, 0.36f, 0.14f, 960.0f};
    case K::DentalAmalgam:
      return {"dental_amalgam", {0.66f, 0.68f, 0.71f}, {0.0f, 0.0f, 0.0f}, 0.26f, 2.40f, 0.68f, 0.0f, 0.12f, 0.0f, 8500.0f};
    case K::DentalCompositeResin:
      return {"dental_composite_resin", {0.91f, 0.87f, 0.77f}, {0.96f, 0.84f, 0.62f}, 0.17f, 1.54f, fresnel_f0_from_ior(1.54f), 0.56f, 0.09f, 0.42f, 1450.0f};
    case K::DentalGoldAlloy:
      return {"dental_gold_alloy", {0.94f, 0.73f, 0.26f}, {0.0f, 0.0f, 0.0f}, 0.20f, 2.80f, 0.90f, 0.0f, 0.10f, 0.0f, 14000.0f};
    case K::DentalCeramicCrown:
      return {"dental_ceramic_crown", {0.97f, 0.965f, 0.95f}, {0.96f, 0.94f, 0.90f}, 0.08f, 1.68f, fresnel_f0_from_ior(1.68f), 0.84f, 0.04f, 0.48f, 3200.0f};
    case K::TitaniumImplant:
      return {"titanium_implant", {0.64f, 0.67f, 0.71f}, {0.0f, 0.0f, 0.0f}, 0.28f, 2.50f, 0.64f, 0.0f, 0.12f, 0.0f, 4800.0f};
    case K::PurulentAbscessPus:
      return {"purulent_abscess_pus", {0.84f, 0.82f, 0.34f}, {0.95f, 0.88f, 0.30f}, 0.22f, 1.37f, fresnel_f0_from_ior(1.37f), 0.82f, 0.08f, 0.56f, 22.0f};
    case K::GuttaPerchaEndo:
      return {"gutta_percha_endo", {0.86f, 0.40f, 0.35f}, {0.98f, 0.46f, 0.38f}, 0.44f, 1.52f, fresnel_f0_from_ior(1.52f), 0.24f, 0.22f, 0.36f, 2600.0f};
    case K::CobaltChromeAlloy:
      return {"cobalt_chrome_alloy", {0.85f, 0.88f, 0.91f}, {0.0f, 0.0f, 0.0f}, 0.11f, 2.75f, 0.84f, 0.0f, 0.08f, 0.0f, 10500.0f};
    case K::AnodizedTitaniumBlue:
      return {"anodized_titanium_blue", {0.25f, 0.48f, 0.82f}, {0.0f, 0.0f, 0.0f}, 0.24f, 2.50f, 0.66f, 0.0f, 0.10f, 0.0f, 4800.0f};
    case K::PeekPolymerCage:
      return {"peek_polymer_cage", {0.74f, 0.65f, 0.48f}, {0.82f, 0.72f, 0.48f}, 0.36f, 1.65f, fresnel_f0_from_ior(1.65f), 0.22f, 0.18f, 0.16f, 110.0f};
    case K::PmmaBoneCement:
      return {"pmma_bone_cement", {0.85f, 0.87f, 0.87f}, {0.86f, 0.88f, 0.90f}, 0.28f, 1.49f, fresnel_f0_from_ior(1.49f), 0.42f, 0.14f, 0.28f, 1600.0f};
    case K::FibrousLigament:
      return {"fibrous_ligament", {0.87f, 0.85f, 0.79f}, {0.96f, 0.82f, 0.68f}, 0.26f, 1.44f, fresnel_f0_from_ior(1.44f), 0.58f, 0.11f, 0.48f, 75.0f};
    case K::JointCapsule:
      return {"joint_capsule", {0.83f, 0.79f, 0.70f}, {0.95f, 0.74f, 0.58f}, 0.34f, 1.42f, fresnel_f0_from_ior(1.42f), 0.44f, 0.15f, 0.54f, 60.0f};
    case K::InterosseousMembrane:
      return {"interosseous_membrane", {0.80f, 0.78f, 0.73f}, {0.92f, 0.80f, 0.68f}, 0.36f, 1.42f, fresnel_f0_from_ior(1.42f), 0.36f, 0.18f, 0.56f, 55.0f};
    case K::InjuredLigamentTear:
      return {"injured_ligament_tear", {0.56f, 0.12f, 0.11f}, {0.95f, 0.22f, 0.18f}, 0.44f, 1.40f, fresnel_f0_from_ior(1.40f), 0.45f, 0.14f, 0.62f, 48.0f};
    case K::SkeletalMuscleBelly:
      return {"skeletal_muscle_belly", {0.55f, 0.14f, 0.12f}, {0.98f, 0.18f, 0.13f}, 0.46f, 1.41f, fresnel_f0_from_ior(1.41f), 0.20f, 0.34f, 0.64f, 55.0f};
    case K::DenseTendon:
      return {"dense_tendon", {0.90f, 0.87f, 0.80f}, {0.98f, 0.82f, 0.66f}, 0.23f, 1.45f, fresnel_f0_from_ior(1.45f), 0.70f, 0.09f, 0.48f, 72.0f};
    case K::DeepFasciaAponeurosis:
      return {"deep_fascia_aponeurosis", {0.85f, 0.84f, 0.80f}, {0.92f, 0.82f, 0.74f}, 0.29f, 1.43f, fresnel_f0_from_ior(1.43f), 0.54f, 0.14f, 0.52f, 58.0f};
    case K::FatiguedStrainedMuscle:
      return {"fatigued_strained_muscle", {0.38f, 0.045f, 0.044f}, {0.96f, 0.14f, 0.10f}, 0.37f, 1.40f, fresnel_f0_from_ior(1.40f), 0.62f, 0.13f, 0.68f, 50.0f};
    case K::SubcutaneousAdipose:
      return {"subcutaneous_adipose", {0.90f, 0.72f, 0.26f}, {0.99f, 0.76f, 0.24f}, 0.24f, 1.46f, fresnel_f0_from_ior(1.46f), 0.66f, 0.10f, 0.72f, -95.0f};
    case K::HumanSkin:
      return {"human_skin", {0.86f, 0.66f, 0.57f}, {0.98f, 0.36f, 0.22f}, 0.42f, 1.40f, fresnel_f0_from_ior(1.40f), 0.22f, 0.20f, 0.76f, 42.0f};
    case K::ScleraCornea:
      return {"sclera_cornea", {0.92f, 0.90f, 0.88f}, {0.96f, 0.64f, 0.56f}, 0.07f, 1.38f, fresnel_f0_from_ior(1.38f), 0.96f, 0.03f, 0.54f, 35.0f};
    case K::IrisBlue:
      return {"iris_blue", {0.22f, 0.46f, 0.74f}, {0.28f, 0.62f, 0.92f}, 0.05f, 1.38f, fresnel_f0_from_ior(1.38f), 0.98f, 0.02f, 0.20f, 38.0f};
    case K::LipMucosa:
      return {"lip_mucosa", {0.66f, 0.27f, 0.28f}, {0.98f, 0.22f, 0.20f}, 0.26f, 1.39f, fresnel_f0_from_ior(1.39f), 0.48f, 0.13f, 0.78f, 40.0f};
    case K::KeratinNail:
      return {"keratin_nail", {0.91f, 0.77f, 0.73f}, {0.98f, 0.54f, 0.48f}, 0.14f, 1.51f, fresnel_f0_from_ior(1.51f), 0.80f, 0.06f, 0.58f, 120.0f};
    case K::PeripheralNerve:
      return {"peripheral_nerve", {0.88f, 0.78f, 0.38f}, {0.98f, 0.86f, 0.38f}, 0.24f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.11f, 0.54f, 32.0f};
    case K::ModestyGarment:
      return {"modesty_garment", {0.15f, 0.17f, 0.22f}, {0.20f, 0.22f, 0.26f}, 0.76f, 1.35f, 0.025f, 0.04f, 0.50f, 0.04f, -350.0f};
    case K::CardiacMyocardium:
      return {"cardiac_myocardium", {0.48f, 0.12f, 0.11f}, {0.96f, 0.16f, 0.12f}, 0.30f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.16f, 0.68f, 45.0f};
    case K::SystemicArtery:
      return {"systemic_artery", {0.74f, 0.14f, 0.12f}, {0.99f, 0.24f, 0.18f}, 0.24f, 1.40f, fresnel_f0_from_ior(1.40f), 0.58f, 0.12f, 0.66f, 42.0f};
    case K::SystemicVein:
      return {"systemic_vein", {0.20f, 0.28f, 0.48f}, {0.30f, 0.44f, 0.78f}, 0.27f, 1.39f, fresnel_f0_from_ior(1.39f), 0.54f, 0.13f, 0.58f, 38.0f};
    case K::PulmonaryArtery:
      return {"pulmonary_artery", {0.31f, 0.26f, 0.50f}, {0.46f, 0.34f, 0.76f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.52f, 0.14f, 0.56f, 40.0f};
    case K::CardiacValveLeaflet:
      return {"cardiac_valve_leaflet", {0.91f, 0.87f, 0.83f}, {0.98f, 0.74f, 0.66f}, 0.19f, 1.44f, fresnel_f0_from_ior(1.44f), 0.72f, 0.08f, 0.64f, 58.0f};
    case K::PericardialMembrane:
      return {"pericardial_membrane", {0.90f, 0.82f, 0.78f}, {0.98f, 0.66f, 0.58f}, 0.26f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.16f, 0.68f, 36.0f};
    case K::CardiacConductionFiber:
      return {"cardiac_conduction_fiber", {0.96f, 0.86f, 0.40f}, {1.00f, 0.88f, 0.34f}, 0.22f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.12f, 0.74f, 40.0f};
    case K::LungParenchyma:
      return {"lung_parenchyma", {0.72f, 0.38f, 0.39f}, {0.98f, 0.28f, 0.26f}, 0.36f, 1.40f, fresnel_f0_from_ior(1.40f), 0.42f, 0.15f, 0.72f, -780.0f};
    case K::TrachealCartilage:
      return {"tracheal_cartilage", {0.84f, 0.87f, 0.90f}, {0.76f, 0.89f, 0.96f}, 0.29f, 1.43f, fresnel_f0_from_ior(1.43f), 0.34f, 0.18f, 0.58f, 70.0f};
    case K::BronchialWall:
      return {"bronchial_wall", {0.79f, 0.61f, 0.58f}, {0.98f, 0.44f, 0.36f}, 0.35f, 1.41f, fresnel_f0_from_ior(1.41f), 0.32f, 0.20f, 0.64f, 35.0f};
    case K::LaryngealCartilage:
      return {"laryngeal_cartilage", {0.81f, 0.85f, 0.88f}, {0.74f, 0.88f, 0.96f}, 0.34f, 1.44f, fresnel_f0_from_ior(1.44f), 0.34f, 0.18f, 0.60f, 95.0f};
    case K::DiaphragmMuscle:
      return {"diaphragm_muscle", {0.34f, 0.06f, 0.05f}, {0.96f, 0.15f, 0.11f}, 0.38f, 1.41f, fresnel_f0_from_ior(1.41f), 0.25f, 0.22f, 0.66f, 50.0f};
    case K::DiaphragmCentralTendon:
      return {"diaphragm_central_tendon", {0.87f, 0.84f, 0.79f}, {0.96f, 0.80f, 0.68f}, 0.24f, 1.44f, fresnel_f0_from_ior(1.44f), 0.34f, 0.18f, 0.56f, 70.0f};
    case K::ParietalPleura:
      return {"parietal_pleura", {0.88f, 0.85f, 0.86f}, {0.96f, 0.74f, 0.76f}, 0.23f, 1.40f, fresnel_f0_from_ior(1.40f), 0.48f, 0.14f, 0.70f, 20.0f};
    case K::HepaticParenchyma:
      return {"hepatic_parenchyma", {0.35f, 0.08f, 0.065f}, {0.94f, 0.18f, 0.12f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.64f, 0.10f, 0.58f, 60.0f};
    case K::HepaticFalciformLigament:
      return {"hepatic_falciform_ligament", {0.88f, 0.84f, 0.80f}, {0.98f, 0.76f, 0.68f}, 0.23f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.14f, 0.68f, 30.0f};
    case K::GallbladderWall:
      return {"gallbladder_wall", {0.17f, 0.38f, 0.19f}, {0.34f, 0.84f, 0.36f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.11f, 0.62f, 22.0f};
    case K::BiliaryDuct:
      return {"biliary_duct", {0.45f, 0.56f, 0.20f}, {0.76f, 0.88f, 0.26f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.14f, 0.64f, 28.0f};
    case K::PortalVein:
      return {"portal_vein", {0.32f, 0.20f, 0.55f}, {0.56f, 0.30f, 0.88f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.50f, 0.14f, 0.46f, 42.0f};
    case K::PancreaticParenchyma:
      return {"pancreatic_parenchyma", {0.86f, 0.68f, 0.48f}, {0.98f, 0.66f, 0.34f}, 0.36f, 1.40f, fresnel_f0_from_ior(1.40f), 0.34f, 0.18f, 0.66f, 45.0f};
    case K::PancreaticDuct:
      return {"pancreatic_duct", {0.88f, 0.84f, 0.73f}, {0.98f, 0.86f, 0.58f}, 0.27f, 1.41f, fresnel_f0_from_ior(1.41f), 0.40f, 0.16f, 0.60f, 30.0f};
    case K::SplenicParenchyma:
      return {"splenic_parenchyma", {0.32f, 0.06f, 0.11f}, {0.92f, 0.16f, 0.24f}, 0.21f, 1.42f, fresnel_f0_from_ior(1.42f), 0.60f, 0.11f, 0.62f, 52.0f};
    case K::GiEsophagusMucosa:
      return {"gi_esophagus_mucosa", {0.68f, 0.32f, 0.30f}, {0.98f, 0.28f, 0.22f}, 0.28f, 1.41f, fresnel_f0_from_ior(1.41f), 0.44f, 0.14f, 0.68f, 38.0f};
    case K::GiStomachWall:
      return {"gi_stomach_wall", {0.75f, 0.37f, 0.34f}, {0.98f, 0.30f, 0.22f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.72f, 32.0f};
    case K::GiSmallIntestine:
      return {"gi_small_intestine", {0.76f, 0.42f, 0.39f}, {0.99f, 0.34f, 0.26f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.72f, 25.0f};
    case K::GiColonWall:
      return {"gi_colon_wall", {0.69f, 0.49f, 0.44f}, {0.98f, 0.44f, 0.34f}, 0.25f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.68f, 15.0f};
    case K::GiRectumWall:
      return {"gi_rectum_wall", {0.57f, 0.27f, 0.27f}, {0.96f, 0.26f, 0.22f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.66f, 36.0f};
    case K::GiTaeniaColi:
      return {"gi_taenia_coli", {0.86f, 0.81f, 0.76f}, {0.98f, 0.72f, 0.62f}, 0.26f, 1.42f, fresnel_f0_from_ior(1.42f), 0.44f, 0.15f, 0.62f, 45.0f};
    case K::GiMesenteryAdipose:
      return {"gi_mesentery_adipose", {0.90f, 0.74f, 0.37f}, {1.00f, 0.76f, 0.28f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.48f, 0.13f, 0.72f, -75.0f};
    case K::GiGastricMucosa:
      return {"gi_gastric_mucosa", {0.48f, 0.09f, 0.11f}, {0.98f, 0.18f, 0.18f}, 0.17f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.70f, 40.0f};
    case K::RenalCapsule:
      return {"renal_capsule", {0.43f, 0.13f, 0.11f}, {0.94f, 0.22f, 0.18f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.64f, 0.10f, 0.62f, 48.0f};
    case K::RenalCortex:
      return {"renal_cortex", {0.67f, 0.33f, 0.26f}, {0.96f, 0.32f, 0.22f}, 0.28f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.14f, 0.66f, 45.0f};
    case K::RenalMedullaPyramid:
      return {"renal_medulla_pyramid", {0.37f, 0.07f, 0.09f}, {0.94f, 0.18f, 0.20f}, 0.22f, 1.42f, fresnel_f0_from_ior(1.42f), 0.54f, 0.11f, 0.62f, 42.0f};
    case K::RenalPelvisUreter:
      return {"renal_pelvis_ureter", {0.86f, 0.81f, 0.70f}, {0.98f, 0.78f, 0.56f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.13f, 0.64f, 30.0f};
    case K::AdrenalGland:
      return {"adrenal_gland", {0.86f, 0.66f, 0.22f}, {1.00f, 0.72f, 0.22f}, 0.26f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.13f, 0.66f, 22.0f};
    case K::UrinaryBladderWall:
      return {"urinary_bladder_wall", {0.79f, 0.49f, 0.43f}, {0.99f, 0.40f, 0.30f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.72f, 20.0f};
    case K::UrethraMucosa:
      return {"urethra_mucosa", {0.68f, 0.34f, 0.35f}, {0.98f, 0.30f, 0.26f}, 0.23f, 1.41f, fresnel_f0_from_ior(1.41f), 0.54f, 0.12f, 0.68f, 32.0f};
    case K::CerebralCortex:
      return {"cerebral_cortex", {0.83f, 0.64f, 0.59f}, {0.99f, 0.44f, 0.36f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.72f, 36.0f};
    case K::CerebralWhiteMatter:
      return {"cerebral_white_matter", {0.90f, 0.86f, 0.81f}, {0.99f, 0.82f, 0.68f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.62f, 30.0f};
    case K::DeepGrayNuclei:
      return {"deep_gray_nuclei", {0.69f, 0.48f, 0.45f}, {0.98f, 0.44f, 0.38f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.66f, 37.0f};
    case K::CerebellumFolia:
      return {"cerebellum_folia", {0.75f, 0.54f, 0.48f}, {0.98f, 0.46f, 0.38f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.11f, 0.68f, 36.0f};
    case K::BrainstemSpinalCord:
      return {"brainstem_spinal_cord", {0.85f, 0.77f, 0.70f}, {0.98f, 0.72f, 0.56f}, 0.21f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.66f, 32.0f};
    case K::VentricularCsf:
      return {"ventricular_csf", {0.43f, 0.72f, 0.87f}, {0.42f, 0.82f, 1.00f}, 0.09f, 1.34f, fresnel_f0_from_ior(1.34f), 0.82f, 0.06f, 0.80f, 8.0f};
    case K::ChoroidPlexus:
      return {"choroid_plexus", {0.64f, 0.18f, 0.20f}, {0.99f, 0.24f, 0.22f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.62f, 0.10f, 0.72f, 42.0f};
    case K::MeningesDura:
      return {"meninges_dura", {0.82f, 0.80f, 0.77f}, {0.92f, 0.82f, 0.74f}, 0.26f, 1.42f, fresnel_f0_from_ior(1.42f), 0.46f, 0.14f, 0.46f, 38.0f};
    case K::LungCutParenchyma:
      return {"lung_cut_parenchyma", {0.66f, 0.34f, 0.36f}, {0.98f, 0.36f, 0.34f}, 0.46f, 1.38f, fresnel_f0_from_ior(1.38f), 0.28f, 0.16f, 0.64f, -760.0f};
    case K::LiverCutParenchyma:
      return {"liver_cut_parenchyma", {0.31f, 0.07f, 0.055f}, {0.92f, 0.18f, 0.14f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.58f, 58.0f};
    case K::HeartEndocardiumWall:
      return {"heart_endocardium_wall", {0.46f, 0.11f, 0.11f}, {0.98f, 0.22f, 0.18f}, 0.20f, 1.42f, fresnel_f0_from_ior(1.42f), 0.66f, 0.095f, 0.68f, 46.0f};
    case K::EndocrineThyroid:
      return {"endocrine_thyroid", {0.54f, 0.17f, 0.18f}, {0.98f, 0.24f, 0.20f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.66f, 85.0f};
    case K::EndocrineThymus:
      return {"endocrine_thymus", {0.76f, 0.56f, 0.48f}, {0.96f, 0.56f, 0.34f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.50f, 0.13f, 0.68f, 10.0f};
    case K::ReproductiveUterusProstate:
      return {"reproductive_uterus_prostate", {0.57f, 0.26f, 0.27f}, {0.96f, 0.28f, 0.24f}, 0.21f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.10f, 0.64f, 40.0f};
    case K::ReproductiveGonad:
      return {"reproductive_gonad", {0.84f, 0.74f, 0.68f}, {0.95f, 0.52f, 0.44f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.12f, 0.66f, 35.0f};
    case K::ReproductiveMucosa:
      return {"reproductive_mucosa", {0.74f, 0.34f, 0.35f}, {0.98f, 0.32f, 0.30f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.72f, 0.085f, 0.72f, 34.0f};
    case K::LymphaticVessel:
      return {"lymphatic_vessel", {0.51f, 0.78f, 0.57f}, {0.56f, 0.94f, 0.64f}, 0.16f, 1.41f, fresnel_f0_from_ior(1.41f), 0.72f, 0.08f, 0.76f, 15.0f};
    case K::LymphNode:
      return {"lymph_node", {0.24f, 0.52f, 0.32f}, {0.42f, 0.88f, 0.52f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.66f, 0.095f, 0.68f, 32.0f};
    case K::ReproductiveJunctionalZone:
      return {"reproductive_junctional_zone", {0.33f, 0.11f, 0.14f}, {0.92f, 0.20f, 0.22f}, 0.25f, 1.42f, fresnel_f0_from_ior(1.42f), 0.54f, 0.115f, 0.62f, 44.0f};
    case K::ReproductiveGlandularStroma:
      return {"reproductive_glandular_stroma", {0.78f, 0.52f, 0.40f}, {0.98f, 0.48f, 0.30f}, 0.29f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.13f, 0.68f, 38.0f};
    case K::ReproductiveFollicleFluid:
      return {"reproductive_follicle_fluid", {0.90f, 0.79f, 0.64f}, {1.00f, 0.82f, 0.46f}, 0.10f, 1.36f, fresnel_f0_from_ior(1.36f), 0.86f, 0.055f, 0.86f, 12.0f};
    case K::ReproductivePeritonealFold:
      return {"reproductive_peritoneal_fold", {0.90f, 0.80f, 0.77f}, {0.98f, 0.64f, 0.58f}, 0.31f, 1.40f, fresnel_f0_from_ior(1.40f), 0.38f, 0.16f, 0.78f, 28.0f};
    case K::AutonomicGanglion:
      return {"autonomic_ganglion", {0.74f, 0.40f, 0.10f}, {1.00f, 0.56f, 0.14f}, 0.20f, 1.42f, fresnel_f0_from_ior(1.42f), 0.66f, 0.095f, 0.62f, 35.0f};
    case K::LymphoidMalt:
      return {"lymphoid_malt", {0.72f, 0.35f, 0.39f}, {0.98f, 0.34f, 0.38f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.74f, 36.0f};
    case K::ChyleLacteal:
      return {"chyle_lacteal", {0.80f, 0.90f, 0.79f}, {0.76f, 0.98f, 0.78f}, 0.13f, 1.38f, fresnel_f0_from_ior(1.38f), 0.80f, 0.065f, 0.84f, 12.0f};
    case K::VisceralAdipose:
      return {"visceral_adipose", {0.86f, 0.60f, 0.15f}, {0.99f, 0.66f, 0.16f}, 0.19f, 1.44f, fresnel_f0_from_ior(1.44f), 0.72f, 0.085f, 0.76f, -88.0f};
    case K::MammaryParenchyma:
      return {"mammary_parenchyma", {0.86f, 0.71f, 0.69f}, {0.98f, 0.58f, 0.54f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.78f, 28.0f};
    case K::HairStrand:
      return {"hair_strand", {0.28f, 0.20f, 0.10f}, {0.62f, 0.42f, 0.22f}, 0.28f, 1.55f, fresnel_f0_from_ior(1.55f), 0.0f, 0.24f, 0.48f, 65.0f};
    case K::HairStrandGray:
      return {"hair_strand_gray", {0.72f, 0.73f, 0.75f}, {0.90f, 0.92f, 0.96f}, 0.26f, 1.55f, fresnel_f0_from_ior(1.55f), 0.0f, 0.22f, 0.55f, 65.0f};
    case K::ClothLayer0Cotton:
    case K::ClothLayer0Heavy:
      return {"cloth_outer", {0.10f, 0.12f, 0.16f}, {0.18f, 0.20f, 0.24f}, 0.80f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.40f, 0.04f, -380.0f};
    case K::ClothLayer1Shirt:
    case K::ClothLayer1Knit:
      return {"cloth_mid", {0.42f, 0.44f, 0.46f}, {0.50f, 0.52f, 0.54f}, 0.82f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.42f, 0.04f, -420.0f};
    case K::ClothLayer2Trousers:
      return {"cloth_lower", {0.07f, 0.09f, 0.13f}, {0.12f, 0.14f, 0.18f}, 0.82f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.42f, 0.04f, -380.0f};
    case K::ClothLayer3Accent:
      return {"cloth_accent", {0.22f, 0.26f, 0.30f}, {0.32f, 0.36f, 0.40f}, 0.78f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.38f, 0.04f, -360.0f};
    case K::GearLeather:
      return {"gear_leather", {0.07f, 0.045f, 0.03f}, {0.14f, 0.09f, 0.06f}, 0.46f, 1.52f, fresnel_f0_from_ior(1.52f), 0.24f, 0.18f, 0.04f, -180.0f};
    case K::GearMetalHardware:
      return {"gear_metal", {0.68f, 0.70f, 0.74f}, {0.68f, 0.70f, 0.74f}, 0.26f, 2.40f, 0.84f, 0.18f, 0.12f, 0.0f, 2800.0f};
    case K::GearOpticalLens:
      return {"gear_optical_lens", {0.06f, 0.11f, 0.14f}, {0.45f, 0.92f, 0.85f}, 0.05f, 1.52f, fresnel_f0_from_ior(1.52f), 0.96f, 0.025f, 0.0f, 450.0f};
    case K::NailKeratinPlate:
      return {"nail_keratin_plate", {0.76f, 0.60f, 0.56f}, {0.95f, 0.52f, 0.44f}, 0.24f, 1.54f, fresnel_f0_from_ior(1.54f), 0.58f, 0.08f, 0.46f, 120.0f};
    case K::EyeTearMeniscus:
      return {"eye_tear_meniscus", {0.92f, 0.94f, 0.96f}, {0.95f, 0.82f, 0.78f}, 0.025f, 1.337f, fresnel_f0_from_ior(1.337f), 0.98f, 0.015f, 0.30f, 15.0f};
    case K::EyeOcclusionShell:
      return {"eye_occlusion_shell", {0.06f, 0.03f, 0.03f}, {0.10f, 0.04f, 0.04f}, 0.90f, 1.34f, fresnel_f0_from_ior(1.34f), 0.0f, 0.50f, 0.0f, 10.0f};
    case K::CorneaRefractiveDome:
      return {"cornea_refractive_dome", {0.96f, 0.98f, 1.00f}, {0.92f, 0.96f, 1.00f}, 0.014f, 1.376f, fresnel_f0_from_ior(1.376f), 1.00f, 0.010f, 0.15f, 35.0f};
    case K::TongueDorsumMucosa:
      return {"tongue_dorsum_mucosa", {0.62f, 0.24f, 0.26f}, {0.98f, 0.18f, 0.18f}, 0.42f, 1.35f, fresnel_f0_from_ior(1.35f), 0.88f, 0.045f, 0.88f, 45.0f};
    case K::TongueVentralMucosa:
      return {"tongue_ventral_mucosa", {0.58f, 0.19f, 0.23f}, {0.96f, 0.22f, 0.26f}, 0.16f, 1.34f, fresnel_f0_from_ior(1.34f), 0.94f, 0.032f, 0.88f, 42.0f};
    case K::OralPalateGingiva:
      return {"oral_palate_gingiva", {0.66f, 0.28f, 0.29f}, {0.98f, 0.24f, 0.22f}, 0.26f, 1.35f, fresnel_f0_from_ior(1.35f), 0.84f, 0.055f, 0.82f, 44.0f};
    case K::SalivaryGlandParenchyma:
      return {"salivary_gland_parenchyma", {0.76f, 0.54f, 0.46f}, {0.96f, 0.46f, 0.32f}, 0.24f, 1.38f, fresnel_f0_from_ior(1.38f), 0.62f, 0.12f, 0.78f, 34.0f};
    case K::TearDropletRefractive:
      return {"tear_droplet_refractive", {0.94f, 0.96f, 0.99f}, {0.92f, 0.96f, 1.00f}, 0.012f, 1.337f, fresnel_f0_from_ior(1.337f), 1.00f, 0.010f, 0.22f, 10.0f};
    case K::HairVellusPeachFuzz:
      return {"hair_vellus_peach_fuzz", {0.86f, 0.76f, 0.64f}, {0.98f, 0.88f, 0.72f}, 0.34f, 1.54f, fresnel_f0_from_ior(1.54f), 0.38f, 0.20f, 0.82f, 25.0f};
    case K::AuricularElasticCartilage:
      return {"auricular_elastic_cartilage", {0.89f, 0.80f, 0.62f}, {0.96f, 0.68f, 0.36f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.42f, 0.16f, 0.84f, 58.0f};
    case K::NasalHyalineCartilage:
      return {"nasal_hyaline_cartilage", {0.80f, 0.88f, 0.92f}, {0.74f, 0.88f, 0.98f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.86f, 65.0f};
    case K::NasalRespiratoryMucosa:
      return {"nasal_respiratory_mucosa", {0.66f, 0.20f, 0.23f}, {0.98f, 0.18f, 0.18f}, 0.14f, 1.35f, fresnel_f0_from_ior(1.35f), 0.94f, 0.034f, 0.88f, 38.0f};
    case K::NasalOlfactoryEpithelium:
      return {"nasal_olfactory_epithelium", {0.82f, 0.63f, 0.27f}, {0.98f, 0.72f, 0.28f}, 0.19f, 1.36f, fresnel_f0_from_ior(1.36f), 0.80f, 0.055f, 0.76f, 30.0f};
  }
  return tissue_optical_profile(K::CorticalBone);
}

std::array<float, 3> agx_tonemap_srgb(std::array<float, 3> linear_hdr) noexcept {
  const float r0 = std::max(linear_hdr[0], 0.0f);
  const float g0 = std::max(linear_hdr[1], 0.0f);
  const float b0 = std::max(linear_hdr[2], 0.0f);

  // Column-major equivalent of Blender 4 / Wrensch AgX inset matrix
  float vx = 0.842479062253094f * r0 + 0.0784335999999992f * g0 + 0.0792237451477643f * b0;
  float vy = 0.0423282422610123f * r0 + 0.878468636469772f * g0 + 0.0791661274605434f * b0;
  float vz = 0.0423756549057051f * r0 + 0.0784336f * g0 + 0.879142973793104f * b0;

  auto curve = [](float x) -> float {
    float v = std::clamp((std::log2(std::max(x, 1e-6f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    const float v2 = v * v, v4 = v2 * v2;
    return 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v +
           0.4298f * v2 + 0.1191f * v - 0.00232f;
  };
  vx = curve(vx);
  vy = curve(vy);
  vz = curve(vz);

  float ox = std::clamp(1.19687900512017f * vx - 0.0980208811401368f * vy - 0.0990297440797205f * vz, 0.0f, 1.0f);
  float oy = std::clamp(-0.0528968517574562f * vx + 1.15190312990417f * vy - 0.0989611768448433f * vz, 0.0f, 1.0f);
  float oz = std::clamp(-0.0529716355144438f * vx - 0.0980434501171241f * vy + 1.15107367264116f * vz, 0.0f, 1.0f);

  ox = std::pow(ox, 1.06f);
  oy = std::pow(oy, 1.06f);
  oz = std::pow(oz, 1.06f);
  const float luma = 0.2126f * ox + 0.7152f * oy + 0.0722f * oz;
  return {
      std::clamp(luma + (ox - luma) * 1.12f, 0.0f, 1.0f),
      std::clamp(luma + (oy - luma) * 1.12f, 0.0f, 1.0f),
      std::clamp(luma + (oz - luma) * 1.12f, 0.0f, 1.0f),
  };
}

std::array<float, 3> studio_key_light_dir(StudioLightPreset preset, float light_yaw_deg) noexcept {
  const float rad = light_yaw_deg * (kPi / 180.0f);
  const float bx = (preset == StudioLightPreset::OvercastDaylight) ? 0.62f
                   : ((preset == StudioLightPreset::GoldenHour) ? 0.72f : 0.52f);
  const float by = (preset == StudioLightPreset::SurgicalOR) ? 0.88f
                   : ((preset == StudioLightPreset::GoldenHour) ? 0.40f
                   : ((preset == StudioLightPreset::OvercastDaylight) ? 0.62f
                   : ((preset == StudioLightPreset::IndustrialLoft) ? 0.78f : 0.72f)));
  const float bz = (preset == StudioLightPreset::GoldenHour) ? 0.56f : 0.54f;
  const float rx = bx * std::cos(rad) + bz * std::sin(rad);
  const float rz = -bx * std::sin(rad) + bz * std::cos(rad);
  const float l = std::sqrt(rx * rx + by * by + rz * rz);
  return (l > 1e-6f) ? std::array<float, 3>{rx / l, by / l, rz / l} : std::array<float, 3>{0.5f, 0.7f, 0.5f};
}

}  // namespace bs::render
