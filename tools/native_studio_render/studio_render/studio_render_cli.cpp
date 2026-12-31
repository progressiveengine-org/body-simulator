// SPDX-License-Identifier: AGPL-3.0-only
/** Command-line surface of the offline studio renderer: option defaults and argument parsing. */

#include "studio_render_common.h"

namespace bs::studio_render_detail {

bs::anatomy::BoneIsolationTarget parse_target(const std::string& s) {
  using T = bs::anatomy::BoneIsolationTarget;
  if (s == "FullSkeleton206") return T::FullSkeleton206;
  if (s == "CraniumMandible") return T::CraniumMandible;
  if (s == "Mandible") return T::Mandible;
  if (s == "Hyoid") return T::Hyoid;
  if (s == "PubicBoneRight") return T::PubicBoneRight;
  if (s == "IliumRight") return T::IliumRight;
  if (s == "IschiumRight") return T::IschiumRight;
  if (s == "PelvisSacrum") return T::PelvisSacrum;
  if (s == "SacrumCoccyx") return T::SacrumCoccyx;
  if (s == "Coccyx") return T::Coccyx;
  if (s == "AtlasC1") return T::AtlasC1;
  if (s == "AxisC2") return T::AxisC2;
  if (s == "CervicalSpineC1C7") return T::CervicalSpineC1C7;
  if (s == "ThoracicSpineT1T12") return T::ThoracicSpineT1T12;
  if (s == "LumbarVertebraL4") return T::LumbarVertebraL4;
  if (s == "VertebraL4Internal") return T::VertebraL4Internal;
  if (s == "Sternum") return T::Sternum;
  if (s == "ThoracicCage") return T::ThoracicCage;
  if (s == "ScapulaRight") return T::ScapulaRight;
  if (s == "ClavicleRight") return T::ClavicleRight;
  if (s == "HumerusRight") return T::HumerusRight;
  if (s == "RadiusRight") return T::RadiusRight;
  if (s == "UlnaRight") return T::UlnaRight;
  if (s == "ForearmRight") return T::ForearmRight;
  if (s == "HandRight27") return T::HandRight27;
  if (s == "TriquetrumRight") return T::TriquetrumRight;
  if (s == "FemurRight") return T::FemurRight;
  if (s == "FemurProximalTrabecular") return T::FemurProximalTrabecular;
  if (s == "FemurRightOsteosarcoma") return T::FemurRightOsteosarcoma;
  if (s == "KneeJointRight") return T::KneeJointRight;
  if (s == "PatellaRight") return T::PatellaRight;
  if (s == "TibiaRight") return T::TibiaRight;
  if (s == "FibulaRight") return T::FibulaRight;
  if (s == "LowerLegRight") return T::LowerLegRight;
  if (s == "FootRight26") return T::FootRight26;
  if (s == "MolarCariesSpecimen") return T::MolarCariesSpecimen;
  if (s == "TemporalPetrousMicroRight") return T::TemporalPetrousMicroRight;
  if (s == "CranialBaseCanals") return T::CranialBaseCanals;
  if (s == "AuditoryOssiclesRight") return T::AuditoryOssiclesRight;
  return T::CraniumMandible;
}

bs::SkeletalPathologyKind parse_pathology(const std::string& s) {
  using P = bs::SkeletalPathologyKind;
  if (s == "osteosarcoma_femur") return P::OsteosarcomaDistalFemur;
  if (s == "osteosarcoma_tibia") return P::OsteosarcomaProximalTibia;
  if (s == "myeloma") return P::MultipleMyelomaLytic;
  if (s == "osteoporosis") return P::OsteoporosisSevere;
  if (s == "scoliosis") return P::AdultScoliosis;
  if (s == "ankylosing" || s == "bamboo") return P::AnkylosingSpondylitis;
  if (s == "osteoarthritis" || s == "oa") return P::OsteoarthritisHipKnee;
  if (s == "pagets") return P::PagetsDiseaseTibia;
  if (s == "caries") return P::DentalCaries;
  if (s == "ewing") return P::EwingSarcomaDiaphysis;
  if (s == "osteochondroma") return P::OsteochondromaExostosis;
  if (s == "osteoma") return P::CranialOsteoma;
  if (s == "chondrosarcoma") return P::ChondrosarcomaPelvis;
  if (s == "plaque_calculus" || s == "tartar") return P::DentalPlaqueAndCalculus;
  if (s == "hypoplasia" || s == "fluorosis") return P::EnamelHypoplasiaFluorosis;
  if (s == "cervical_rib") return P::CervicalRibC7;
  if (s == "pectus_excavatum") return P::PectusExcavatum;
  if (s == "pectus_carinatum") return P::PectusCarinatum;
  if (s == "sacralization_l5" || s == "bertolotti") return P::LumbosacralTransitionalL5;
  if (s == "polydactyly") return P::PolydactylyHand;
  if (s == "radial_hypoplasia") return P::RadialLongitudinalHypoplasia;
  if (s == "hip_dysplasia" || s == "ddh") return P::DevelopmentalHipDysplasia;
  if (s == "hallux_valgus" || s == "bunion") return P::HalluxValgusDeformity;
  if (s == "deep_cavity_pus" || s == "abscess" || s == "pus") return P::DentalDeepCavityAndPus;
  if (s == "filling" || s == "filling_amalgam" || s == "filling_composite") return P::DentalRestorativeFilling;
  if (s == "crown" || s == "crown_ceramic" || s == "crown_gold" || s == "bridge" || s == "bridge_3unit") return P::DentalCrownAndBridge;
  if (s == "implant" || s == "dental_implant") return P::DentalImplantFixture;
  if (s == "attrition" || s == "bruxism" || s == "wear") return P::DentalAttritionBruxism;
  if (s == "smoker_stain" || s == "stain" || s == "tobacco") return P::DentalExtrinsicStaining;
  if (s == "missing_tooth" || s == "edentulism") return P::DentalToothLossEdentulism;
  return P::Healthy;
}

bs::DentalRestorationMaterial parse_restoration_mat(const std::string& s) {
  using M = bs::DentalRestorationMaterial;
  if (s == "amalgam" || s == "silver") return M::SilverAmalgam;
  if (s == "composite" || s == "resin") return M::CompositeResin;
  if (s == "ceramic" || s == "zirconia") return M::MonolithicZirconia;
  if (s == "gold") return M::GoldAlloy;
  return M::AutoDefault;
}

void init_render_options(RenderOptions& opts) {
  auto& lig_opts = opts.lig_opts;
  auto& mus_opts = opts.mus_opts;
  lig_opts.regions = bs::anatomy::LigamentRegionMask::None;
  mus_opts.regions = bs::anatomy::MuscleRegionMask::None;
}

bool apply_cli_args(
    RenderOptions& opts,
    int argc,
    char** argv) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& target_name = opts.target_name; auto& out_png = opts.out_png; auto& hide_part = opts.hide_part;
  auto& ssm_path = opts.ssm_path; auto& width = opts.width; auto& height = opts.height;
  auto& age_years = opts.age_years; auto& is_male = opts.is_male; auto& preset_idx = opts.preset_idx;
  auto& yaw_deg = opts.yaw_deg; auto& pitch_deg = opts.pitch_deg; auto& dist = opts.dist;
  auto& light_yaw_deg = opts.light_yaw_deg; auto& fov_deg = opts.fov_deg; auto& cam_y_off = opts.cam_y_off;
  auto& cam_x_off = opts.cam_x_off; auto& cam_z_off = opts.cam_z_off; auto& sbs_gap_m = opts.sbs_gap_m;
  auto& show_grid = opts.show_grid; auto& side_by_side = opts.side_by_side;
  auto& quartet_mode = opts.quartet_mode; auto& xray_mode = opts.xray_mode; auto& ortho_mode = opts.ortho_mode;
  auto& xray_kvp = opts.xray_kvp; auto& xray_dose = opts.xray_dose; auto& patho_kind = opts.patho_kind;
  auto& patho_sev = opts.patho_sev; auto& patho_cobb = opts.patho_cobb;
  auto& patho_bilateral = opts.patho_bilateral; auto& patho_fdi = opts.patho_fdi;
  auto& patho_rmat = opts.patho_rmat; auto& patho_bridge = opts.patho_bridge; auto& patho_endo = opts.patho_endo;
  auto& extra_pathos = opts.extra_pathos; auto& frac_spec = opts.frac_spec; auto& surg_spec = opts.surg_spec;
  auto& lig_opts = opts.lig_opts; auto& mus_opts = opts.mus_opts; auto& enable_nerves = opts.enable_nerves;
  auto& organs_mode = opts.organs_mode; auto& cardiac_phase_01 = opts.cardiac_phase_01;
  auto& resp_phase_01 = opts.resp_phase_01; auto& resp_effort_01 = opts.resp_effort_01;
  auto& prandial_01 = opts.prandial_01; auto& peristalsis_01 = opts.peristalsis_01;
  auto& bladder_fill_01 = opts.bladder_fill_01; auto& heart_only = opts.heart_only;
  auto& anterior_thorax_cutaway = opts.anterior_thorax_cutaway; auto& fat_override = opts.fat_override;
  auto& smmi_override = opts.smmi_override; auto& adipose_mode = opts.adipose_mode;
  auto& skin_mode = opts.skin_mode; auto& face_mode = opts.face_mode; auto& hair_mode = opts.hair_mode;
  auto& hairstyle_slug = opts.hairstyle_slug; auto& beard_override_01 = opts.beard_override_01;
  auto& hair_phys = opts.hair_phys; auto& include_vellus = opts.include_vellus;
  auto& extremities_mode = opts.extremities_mode; auto& outfit_mode = opts.outfit_mode;
  auto& expression_name = opts.expression_name; auto& gaze_yaw_deg = opts.gaze_yaw_deg;
  auto& gaze_pitch_deg = opts.gaze_pitch_deg; auto& gaze_camera = opts.gaze_camera;
  auto& include_oral = opts.include_oral; auto& tongue_preset = opts.tongue_preset;
  auto& tongue_cutaway = opts.tongue_cutaway; auto& oral_only = opts.oral_only;
  auto& tongue_clin = opts.tongue_clin; auto& tear_preset = opts.tear_preset;
  auto& tear_intensity_01 = opts.tear_intensity_01; auto& tear_time_s = opts.tear_time_s;
  auto& lacrimal_anatomy = opts.lacrimal_anatomy; auto& ear_preset = opts.ear_preset;
  auto& ear_flare_deg = opts.ear_flare_deg; auto& ear_lobe_attach = opts.ear_lobe_attach;
  auto& ear_darwin_01 = opts.ear_darwin_01; auto& ear_franks_01 = opts.ear_franks_01;
  auto& ear_anatomy = opts.ear_anatomy; auto& nasal_preset = opts.nasal_preset;
  auto& nasal_hump = opts.nasal_hump; auto& nasal_width = opts.nasal_width;
  auto& nasal_tip_rot = opts.nasal_tip_rot; auto& nasal_deviation_mm = opts.nasal_deviation_mm;
  auto& nasal_cycle_01 = opts.nasal_cycle_01; auto& nasal_rhinitis_01 = opts.nasal_rhinitis_01;
  auto& nasal_anatomy = opts.nasal_anatomy; auto& nasal_sagittal = opts.nasal_sagittal;
  auto& larynx_anatomy = opts.larynx_anatomy; auto& larynx_only = opts.larynx_only;
  auto& larynx_laryngoscopy = opts.larynx_laryngoscopy; auto& larynx_sagittal = opts.larynx_sagittal;
  auto& larynx_state = opts.larynx_state; auto& larynx_pathology = opts.larynx_pathology;
  auto& dof_strength = opts.dof_strength; auto& film_grain = opts.film_grain; auto& blink_01 = opts.blink_01;
  auto& pupil_01 = opts.pupil_01; auto& pupil_in = opts.pupil_in; auto& pupil_explicit = opts.pupil_explicit;
  auto& character_slug = opts.character_slug; auto& sex_explicit = opts.sex_explicit;
  auto& age_explicit = opts.age_explicit; auto& skin_phys_in = opts.skin_phys_in;
  auto& active_disease_stack = opts.active_disease_stack; auto& histology_slug = opts.histology_slug;
  auto& histology_contraction_01 = opts.histology_contraction_01;
  auto& gwas_profile_slug = opts.gwas_profile_slug; auto& disable_skin_maps = opts.disable_skin_maps;
  auto& skin_map_res = opts.skin_map_res; auto& pheno = opts.pheno; auto& pose_name = opts.pose_name;
  auto& vehicle_name = opts.vehicle_name; auto& pose_collision_guard = opts.pose_collision_guard;
  auto& drivesim_steer_deg = opts.drivesim_steer_deg; auto& drivesim_shift_01 = opts.drivesim_shift_01;
  auto& drivesim_brake_01 = opts.drivesim_brake_01; auto& drivesim_clutch_01 = opts.drivesim_clutch_01;
  auto& drivesim_throttle_01 = opts.drivesim_throttle_01; auto& drivesim_anim_t = opts.drivesim_anim_t;
  auto& drivesim_signal = opts.drivesim_signal; auto& drivesim_props = opts.drivesim_props;
  auto& pathtrace = opts.pathtrace; auto& pt_no_denoise = opts.pt_no_denoise;
  auto& pt_no_sss = opts.pt_no_sss; auto& pt_hdri_explicit = opts.pt_hdri_explicit;
  auto& pt_spp = opts.pt_spp; auto& pt_bounces = opts.pt_bounces;
  auto& pt_aperture_mm = opts.pt_aperture_mm; auto& pt_exposure = opts.pt_exposure;
  auto& pt_hdri = opts.pt_hdri; auto& pt_env = opts.pt_env;

  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--side-by-side") { side_by_side = true; continue; }
    if (k == "--quartet") { quartet_mode = true; continue; }
    if (k == "--xray") { xray_mode = true; continue; }
    if (k == "--ortho") { ortho_mode = true; continue; }
    if (k == "--bilateral") { patho_bilateral = true; continue; }
    if (k == "--bridge") { patho_bridge = true; continue; }
    if (k == "--endo") { patho_endo = true; continue; }
    if (k == "--fracture-left") { frac_spec.right_side = false; continue; }
    if (k == "--fracture-open") { frac_spec.closed_envelope = false; continue; }
    if (k == "--surgery-left") { surg_spec.right_side = false; continue; }
    if (k == "--surgery-no-hardware") { surg_spec.include_hardware = false; continue; }
    if (k == "--surgery-no-fracture") { surg_spec.pair_with_reduced_fracture = false; continue; }
    if (k == "--ligament-left") { lig_opts.right_side_injury = false; continue; }
    if (k == "--muscle-no-fascia") { mus_opts.include_fasciae = false; continue; }
    if (k == "--nerves") { enable_nerves = true; continue; }
    if (k == "--heart-only" || k == "--organs-only" || k == "--lungs-only") { heart_only = true; continue; }
    if (k == "--anterior-thorax-cutaway") { anterior_thorax_cutaway = true; continue; }
    if (k == "--no-collision-guard") { pose_collision_guard = false; continue; }
    if (k == "--no-cockpit-props") { drivesim_props = false; continue; }
    if (k == "--no-skin-maps") { disable_skin_maps = true; continue; }
    if (k == "--no-vellus") { include_vellus = false; continue; }
    if (k == "--gaze-camera") { gaze_camera = true; continue; }
    if (k == "--no-oral") { include_oral = false; continue; }
    if (k == "--tongue-cutaway") { tongue_cutaway = true; continue; }
    if (k == "--oral-only") { oral_only = true; continue; }
    if (k == "--lacrimal-anatomy") { lacrimal_anatomy = true; continue; }
    if (k == "--ear-anatomy") { ear_anatomy = true; continue; }
    if (k == "--nasal-anatomy") { nasal_anatomy = true; continue; }
    if (k == "--nasal-sagittal") { nasal_sagittal = true; nasal_anatomy = true; continue; }
    if (k == "--larynx-anatomy") { larynx_anatomy = true; continue; }
    if (k == "--larynx-only") { larynx_only = true; larynx_anatomy = true; continue; }
    if (k == "--larynx-laryngoscopy") { larynx_laryngoscopy = true; larynx_only = true; larynx_anatomy = true; continue; }
    if (k == "--larynx-sagittal") { larynx_sagittal = true; larynx_only = true; larynx_anatomy = true; continue; }
    if (k == "--pathtrace" || k == "--raytrace" || k == "--pt") { pathtrace = true; continue; }
    if (k == "--triangle-free" || k == "--sdf-hero") { opts.triangle_free = true; pathtrace = true; continue; }
    if (k == "--gpu" || k == "--gpu-pt") { opts.pt_use_gpu = true; pathtrace = true; continue; }
    if (k == "--gpu-force") { opts.pt_use_gpu = true; opts.pt_gpu_allow_sw = true; pathtrace = true; continue; }
    if (k == "--anim-gl" || k == "--gl-anim") { opts.anim_use_gl = true; pathtrace = false; continue; }
    if (k == "--pt-no-denoise") { pt_no_denoise = true; continue; }
    if (k == "--pt-no-sss") { pt_no_sss = true; continue; }
    if (i + 1 >= argc) break;
    const std::string v = argv[++i];
    if (k == "--target" || k == "--region") target_name = v;
    else if (k == "--organs") organs_mode = v;
    else if (k == "--cardiac-phase") cardiac_phase_01 = std::stof(v);
    else if (k == "--resp-phase") resp_phase_01 = std::stof(v);
    else if (k == "--resp-effort") resp_effort_01 = std::clamp(std::stof(v), 0.0f, 1.0f);
    else if (k == "--prandial") prandial_01 = std::clamp(std::stof(v), 0.0f, 1.0f);
    else if (k == "--peristalsis") peristalsis_01 = std::stof(v);
    else if (k == "--bladder-fill") bladder_fill_01 = std::clamp(std::stof(v), 0.0f, 1.15f);
    else if (k == "--out") out_png = v;
    else if (k == "--hide") hide_part = v;
    else if (k == "--ssm") ssm_path = v;
    else if (k == "--pathology") {
      patho_kind = parse_pathology(v);
      if (v == "filling_amalgam") patho_rmat = bs::DentalRestorationMaterial::SilverAmalgam;
      else if (v == "filling_composite") patho_rmat = bs::DentalRestorationMaterial::CompositeResin;
      else if (v == "crown_gold") patho_rmat = bs::DentalRestorationMaterial::GoldAlloy;
      else if (v == "crown_ceramic") patho_rmat = bs::DentalRestorationMaterial::MonolithicZirconia;
      else if (v == "bridge" || v == "bridge_3unit") patho_bridge = true;
    } else if (k == "--add-pathology") {
      // Optional format: "name[:fdi[:mat]]" e.g. "crown_gold:12" or "implant:21" or "filling_amalgam:46"
      std::string nm = v, fdi_s, mat_s;
      const size_t c1 = v.find(':');
      if (c1 != std::string::npos) {
        nm = v.substr(0, c1);
        const size_t c2 = v.find(':', c1 + 1);
        if (c2 != std::string::npos) {
          fdi_s = v.substr(c1 + 1, c2 - c1 - 1);
          mat_s = v.substr(c2 + 1);
        } else {
          fdi_s = v.substr(c1 + 1);
        }
      }
      const auto ep = parse_pathology(nm);
      if (ep != bs::SkeletalPathologyKind::Healthy) {
        ExtraLayerArg arg{};
        arg.kind = ep;
        arg.fdi = fdi_s.empty() ? patho_fdi : static_cast<uint8_t>(std::clamp(std::atoi(fdi_s.c_str()), 11, 48));
        arg.rmat = mat_s.empty() ? bs::DentalRestorationMaterial::AutoDefault : parse_restoration_mat(mat_s);
        if (nm == "filling_amalgam") arg.rmat = bs::DentalRestorationMaterial::SilverAmalgam;
        else if (nm == "filling_composite") arg.rmat = bs::DentalRestorationMaterial::CompositeResin;
        else if (nm == "crown_gold") arg.rmat = bs::DentalRestorationMaterial::GoldAlloy;
        else if (nm == "crown_ceramic") arg.rmat = bs::DentalRestorationMaterial::MonolithicZirconia;
        arg.bridge = (nm == "bridge" || nm == "bridge_3unit") ? true : patho_bridge;
        arg.endo = patho_endo;
        extra_pathos.push_back(arg);
      }
    } else if (k == "--restoration-mat") patho_rmat = parse_restoration_mat(v);
    else if (k == "--severity") patho_sev = std::clamp(std::atof(v.c_str()), 0.0, 1.0);
    else if (k == "--cobb") patho_cobb = std::clamp(std::atof(v.c_str()), 0.0, 65.0);
    else if (k == "--fdi") patho_fdi = static_cast<uint8_t>(std::clamp(std::atoi(v.c_str()), 11, 48));
    else if (k == "--width") width = std::clamp(std::atoi(v.c_str()), 128, 7680);
    else if (k == "--height") height = std::clamp(std::atoi(v.c_str()), 128, 4320);
    else if (k == "--age") { age_years = std::clamp(std::atof(v.c_str()), 18.0, 95.0); age_explicit = true; }
    else if (k == "--sex") { is_male = (v == "male" || v == "m" || v == "1"); sex_explicit = true; }
    else if (k == "--preset") {
      if (v == "warm" || v == "museum") preset_idx = 1;
      else if (v == "or" || v == "surgical") preset_idx = 2;
      else if (v == "bright" || v == "lab") preset_idx = 3;
      else if (v == "daylight" || v == "overcast" || v == "window") preset_idx = 4;
      else if (v == "golden" || v == "sunset") preset_idx = 5;
      else if (v == "loft" || v == "warehouse" || v == "industrial") preset_idx = 6;
      else preset_idx = 0;
    } else if (k == "--yaw" || k == "--az") yaw_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--pitch" || k == "--el") pitch_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--mode") {
      if (v == "xray") xray_mode = true;
    }
    else if (k == "--dist") dist = std::strtof(v.c_str(), nullptr);
    else if (k == "--fov") fov_deg = std::clamp(std::strtof(v.c_str(), nullptr), 4.0f, 65.0f);
    else if (k == "--cam-x") cam_x_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--cam-y") cam_y_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--cam-z") cam_z_off = std::strtof(v.c_str(), nullptr);
    else if (k == "--kvp") xray_kvp = std::clamp(std::strtof(v.c_str(), nullptr), 35.0f, 140.0f);
    else if (k == "--dose") xray_dose = std::clamp(std::strtof(v.c_str(), nullptr), 0.1f, 8.0f);
    else if (k == "--gap") sbs_gap_m = std::strtof(v.c_str(), nullptr);
    else if (k == "--light-yaw") light_yaw_deg = std::strtof(v.c_str(), nullptr);
    else if (k == "--grid") show_grid = (v != "0" && v != "false");
    else if (k == "--fracture") {
      bs::anatomy::BoneFracturePattern fp{};
      if (bs::anatomy::parse_fracture_pattern(v, fp)) frac_spec.pattern = fp;
    } else if (k == "--fracture-disp") frac_spec.displacement_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--fracture-comm") frac_spec.comminution_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--fracture-level") frac_spec.level_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.18f, 0.82f);
    else if (k == "--fracture-seed") frac_spec.seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--surgery") {
      bs::anatomy::BoneSurgeryProcedure sp{};
      if (bs::anatomy::parse_surgery_procedure(v, sp)) surg_spec.procedure = sp;
    } else if (k == "--surgery-gap") surg_spec.reduction_gap_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 0.40f);
    else if (k == "--ligaments") {
      lig_opts.regions = bs::anatomy::parse_ligament_region_mask(v);
    } else if (k == "--ligament-tear") {
      lig_opts.injury = bs::anatomy::parse_ligament_injury_preset(v);
      if (lig_opts.regions == bs::anatomy::LigamentRegionMask::None &&
          lig_opts.injury != bs::anatomy::LigamentInjuryPreset::None) {
        lig_opts.regions = bs::anatomy::LigamentRegionMask::All;
      }
    } else if (k == "--muscles") {
      mus_opts.regions = bs::anatomy::parse_muscle_region_mask(v);
    } else if (k == "--muscle-preset") {
      mus_opts.preset = bs::anatomy::parse_muscle_activation_preset(v);
      if (mus_opts.regions == bs::anatomy::MuscleRegionMask::None) {
        mus_opts.regions = bs::anatomy::MuscleRegionMask::All;
      }
    } else if (k == "--smmi") {
      smmi_override = std::clamp(std::atof(v.c_str()), 4.5, 14.0);
    } else if (k == "--fat") {
      fat_override = std::clamp(std::atof(v.c_str()), 0.06, 0.50);
    } else if (k == "--adipose") {
      adipose_mode = v;
    } else if (k == "--skin") {
      skin_mode = v;
    } else if (k == "--skin-res") {
      skin_map_res = std::clamp(std::atoi(v.c_str()), 256, 8192);
    } else if (k == "--face") {
      face_mode = v;
    } else if (k == "--hair") {
      hair_mode = v;
    } else if (k == "--hairstyle") {
      hairstyle_slug = v;
    } else if (k == "--beard") {
      beard_override_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--hair-wind") {
      float wx = 0.0f, wy = 0.0f, wz = 0.0f;
      if (std::sscanf(v.c_str(), "%f,%f,%f", &wx, &wy, &wz) >= 1) {
        hair_phys.wind_mps = {std::clamp(wx, -25.0f, 25.0f), std::clamp(wy, -15.0f, 15.0f), std::clamp(wz, -25.0f, 25.0f)};
      }
    } else if (k == "--hair-wetness") {
      hair_phys.wetness_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--hair-turbulence") {
      hair_phys.turbulence_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--extremities" || k == "--hands-feet") {
      extremities_mode = v;
    } else if (k == "--outfit" || k == "--clothing") {
      outfit_mode = v;
    } else if (k == "--expression" || k == "--facs") {
      expression_name = v;
    } else if (k == "--tongue") {
      tongue_preset = v;
    } else if (k == "--tongue-coating") {
      tongue_clin.coating_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-geographic") {
      tongue_clin.geographic_tongue_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-atrophic") {
      tongue_clin.atrophic_glossitis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-fissured") {
      tongue_clin.fissured_tongue_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-cyanosis") {
      tongue_clin.cyanosis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-hydration") {
      tongue_clin.hydration_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tongue-macroglossia") {
      tongue_clin.macroglossia_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tears" || k == "--crying") {
      tear_preset = v;
    } else if (k == "--tear-intensity") {
      tear_intensity_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--tear-time") {
      tear_time_s = std::clamp(std::strtof(v.c_str(), nullptr), 0.2f, 12.0f);
    } else if (k == "--ear-preset") {
      ear_preset = v;
    } else if (k == "--ear-flare") {
      ear_flare_deg = std::clamp(std::strtof(v.c_str(), nullptr), 12.0f, 46.0f);
    } else if (k == "--ear-lobe-attach") {
      ear_lobe_attach = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--ear-darwin") {
      ear_darwin_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--ear-franks") {
      ear_franks_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--nasal-preset") {
      nasal_preset = v;
    } else if (k == "--nasal-hump") {
      nasal_hump = std::clamp(std::strtof(v.c_str(), nullptr), -1.0f, 1.0f);
    } else if (k == "--nasal-width") {
      nasal_width = std::clamp(std::strtof(v.c_str(), nullptr), -1.0f, 1.0f);
    } else if (k == "--nasal-tip-rot") {
      nasal_tip_rot = std::clamp(std::strtof(v.c_str(), nullptr), -18.0f, 18.0f);
    } else if (k == "--nasal-deviation") {
      nasal_deviation_mm = std::clamp(std::strtof(v.c_str(), nullptr), -4.5f, 4.5f);
    } else if (k == "--nasal-cycle") {
      nasal_cycle_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--nasal-rhinitis") {
      nasal_rhinitis_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--larynx-state") {
      larynx_state = v;
      larynx_anatomy = true;
    } else if (k == "--larynx-pathology") {
      larynx_pathology = v;
      larynx_anatomy = true;
    } else if (k == "--gaze-yaw") {
      gaze_yaw_deg = std::clamp(std::strtof(v.c_str(), nullptr), -25.0f, 25.0f);
    } else if (k == "--gaze-pitch") {
      gaze_pitch_deg = std::clamp(std::strtof(v.c_str(), nullptr), -18.0f, 18.0f);
    } else if (k == "--dof") {
      dof_strength = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.5f);
    } else if (k == "--grain") {
      film_grain = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 0.05f);
    } else if (k == "--blink") {
      blink_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--pupil") {
      pupil_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.118f, 0.755f);
      pupil_in.override_rel_radius_l = pupil_01;
      pupil_in.override_rel_radius_r = pupil_01;
      pupil_explicit = true;
    } else if (k == "--pupil-mm") {
      const float dmm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_in.override_diameter_l_mm = dmm;
      pupil_in.override_diameter_r_mm = dmm;
      pupil_explicit = true;
    } else if (k == "--pupil-l-mm") {
      pupil_in.override_diameter_l_mm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_explicit = true;
    } else if (k == "--pupil-r-mm") {
      pupil_in.override_diameter_r_mm = std::clamp(std::strtof(v.c_str(), nullptr), 1.35f, 8.60f);
      pupil_explicit = true;
    } else if (k == "--pupil-preset") {
      (void)bs::physiology::parse_pupil_clinical_preset(v, pupil_in.preset);
      pupil_explicit = true;
    } else if (k == "--luminance") {
      pupil_in.ambient_luminance_cd_m2 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0001f, 100000.0f);
      pupil_in.override_luminance = true;
      pupil_explicit = true;
    } else if (k == "--focus-dist") {
      pupil_in.focus_distance_m = std::clamp(std::strtof(v.c_str(), nullptr), 0.15f, 20.0f);
      pupil_explicit = true;
    } else if (k == "--coaxial-flash") {
      pupil_in.coaxial_flash_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
      pupil_explicit = true;
    } else if (k == "--character" || k == "--genotype") {
      character_slug = v;
    } else if (k == "--melanin") {
      skin_phys_in.melanin_override = std::clamp(std::strtof(v.c_str(), nullptr), 0.014f, 0.46f);
    } else if (k == "--freckles") {
      skin_phys_in.freckle_override = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    } else if (k == "--jaundice") {
      skin_phys_in.bilirubin_override_mg_dl = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 20.0f);
    } else if (k == "--cyanosis") {
      skin_phys_in.spo2_override_pct = std::clamp(std::strtof(v.c_str(), nullptr), 65.0f, 100.0f);
    } else if (k == "--hb") {
      skin_phys_in.hemoglobin_override_g_dl = std::clamp(std::strtof(v.c_str(), nullptr), 4.0f, 20.0f);
    } else if (k == "--gynoid") {
      pheno.gynoid_android_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
      opts.pheno_override_mask |= (1u << 0u);
    } else if (k == "--waist-taper") {
      pheno.waist_taper_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
      opts.pheno_override_mask |= (1u << 1u);
    } else if (k == "--glute-scale") {
      pheno.gluteal_projection_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.55);
      opts.pheno_override_mask |= (1u << 2u);
    } else if (k == "--thigh-scale") {
      pheno.thigh_fullness_scale = std::clamp(std::atof(v.c_str()), 0.75, 1.35);
      opts.pheno_override_mask |= (1u << 3u);
    } else if (k == "--breast-scale") {
      pheno.breast_volume_scale = std::clamp(std::atof(v.c_str()), 0.45, 2.00);
      opts.pheno_override_mask |= (1u << 4u);
    } else if (k == "--breast-ptosis") {
      pheno.breast_ptosis_bias = std::clamp(std::atof(v.c_str()), -0.50, 1.50);
      opts.pheno_override_mask |= (1u << 5u);
    } else if (k == "--breast-upper-pole") {
      pheno.breast_upper_pole_bias = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
      opts.pheno_override_mask |= (1u << 6u);
    } else if (k == "--mons") {
      pheno.mons_pubis_fullness = std::clamp(std::atof(v.c_str()), 0.45, 1.85);
      opts.pheno_override_mask |= (1u << 7u);
    } else if (k == "--labia-majora") {
      pheno.labia_majora_fullness = std::clamp(std::atof(v.c_str()), 0.45, 1.85);
      opts.pheno_override_mask |= (1u << 8u);
    } else if (k == "--labia-length") {
      pheno.labia_majora_length_mm = std::clamp(std::atof(v.c_str()), 70.0, 120.0);
      opts.pheno_override_mask |= (1u << 9u);
    } else if (k == "--cleft-depth") {
      pheno.pudendal_cleft_depth = std::clamp(std::atof(v.c_str()), 0.40, 1.85);
      opts.pheno_override_mask |= (1u << 10u);
    } else if (k == "--labia-minora") {
      pheno.labia_minora_protrusion_mm = std::clamp(std::atof(v.c_str()), -4.0, 24.0);
      opts.pheno_override_mask |= (1u << 11u);
    } else if (k == "--labia-asym") {
      pheno.labia_minora_asymmetry = std::clamp(std::atof(v.c_str()), -1.0, 1.0);
      opts.pheno_override_mask |= (1u << 12u);
    } else if (k == "--clitoral-hood") {
      pheno.clitoral_hood_length_mm = std::clamp(std::atof(v.c_str()), 6.0, 32.0);
      opts.pheno_override_mask |= (1u << 13u);
    } else if (k == "--perineal-body") {
      pheno.perineal_body_length_mm = std::clamp(std::atof(v.c_str()), 15.0, 50.0);
      opts.pheno_override_mask |= (1u << 14u);
    } else if (k == "--male-length") {
      pheno.male_flaccid_length_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.45);
      opts.pheno_override_mask |= (1u << 15u);
    } else if (k == "--male-girth") {
      pheno.male_flaccid_girth_scale = std::clamp(std::atof(v.c_str()), 0.75, 1.35);
      opts.pheno_override_mask |= (1u << 16u);
    } else if (k == "--scrotal-scale") {
      pheno.scrotal_fullness_scale = std::clamp(std::atof(v.c_str()), 0.65, 1.45);
      opts.pheno_override_mask |= (1u << 17u);
    } else if (k == "--pose") pose_name = v;
    else if (k == "--disease") {
      // Stage 4.31 Comma-separated systemic disease specs: e.g. "sle:0.9,anemia:0.8" or "graves:0.95,cirrhosis:0.9"
      size_t pos = 0u;
      while (pos <= v.size()) {
        size_t comma = v.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? v.substr(pos) : v.substr(pos, comma - pos);
        if (!tok.empty()) {
          const size_t colon = tok.find(':');
          const std::string dname = (colon == std::string::npos) ? tok : tok.substr(0u, colon);
          const float dsev = (colon == std::string::npos)
                                 ? 0.85f
                                 : std::clamp(std::strtof(tok.substr(colon + 1u).c_str(), nullptr), 0.0f, 1.0f);
          bs::physiology::SystemicDiseaseKind dk{};
          if (bs::physiology::parse_systemic_disease_kind(dname, dk)) {
            (void)bs::physiology::add_systemic_disease(active_disease_stack, dk, dsev, 6.0f);
          }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
      }
    }
    else if (k == "--vehicle") vehicle_name = v;
    else if (k == "--histology") histology_slug = v;
    else if (k == "--sarcomere-contraction") histology_contraction_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--gwas-profile") gwas_profile_slug = v;
    else if (k == "--steer") drivesim_steer_deg = std::clamp(std::strtof(v.c_str(), nullptr), -540.0f, 540.0f);
    else if (k == "--shift") drivesim_shift_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--brake") drivesim_brake_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--clutch") drivesim_clutch_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--throttle") drivesim_throttle_01 = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 1.0f);
    else if (k == "--drivesim-t") drivesim_anim_t = std::strtof(v.c_str(), nullptr);
    else if (k == "--signal") drivesim_signal = std::clamp(std::atoi(v.c_str()), -1, 1);
    else if (k == "--pt-spp" || k == "--spp") pt_spp = std::clamp(std::atoi(v.c_str()), 1, 2048);
    else if (k == "--pt-bounces") pt_bounces = std::clamp(std::atoi(v.c_str()), 2, 10);
    else if (k == "--pt-aperture") pt_aperture_mm = std::clamp(std::strtof(v.c_str(), nullptr), 0.0f, 30.0f);
    else if (k == "--pt-exposure") pt_exposure = std::clamp(std::strtof(v.c_str(), nullptr), -4.0f, 4.0f);
    else if (k == "--pt-hdri" || k == "--hdri") { pt_hdri = v; pt_hdri_explicit = true; }
    else if (k == "--pt-env" || k == "--env") pt_env = v;
    else if (k == "--appearance-json") opts.appearance_json_path = v;
    else if (k == "--appearance") opts.appearance_kvs.push_back(v);
    else if (k.rfind("--appearance-", 0u) == 0u && k.size() > 13u) {
      opts.appearance_kvs.push_back(k.substr(13u) + "=" + v);
    }
    else if (k == "--anim") {
      opts.anim_clip = v;
      if (!opts.anim_use_gl) opts.pathtrace = true;
    }
    else if (k == "--anim-frames") opts.anim_frames = std::clamp(std::atoi(v.c_str()), 2, 600);
    else if (k == "--anim-fps") opts.anim_fps = std::clamp(std::strtof(v.c_str(), nullptr), 6.0f, 120.0f);
    else if (k == "--anim-substeps") opts.anim_substeps = std::clamp(std::atoi(v.c_str()), 1, 16);
    else if (k == "--anim-out-dir") opts.anim_out_dir = v;
    else if (k == "--anim-cam-orbit") opts.anim_cam_orbit_deg = std::clamp(std::strtof(v.c_str(), nullptr), -360.0f, 360.0f);
  }
  return true;
}

}  // namespace bs::studio_render_detail
