// SPDX-License-Identifier: AGPL-3.0-only
/** Skeleton and viscera assembly of one rendered body (genome, musculoskeletal, organs). */

#include "studio_render_common.h"

namespace bs::studio_render_detail {

bs::anatomy::ProceduralSkeleton build_body(
    EvalContext& ctx,
    bool male_flag,
    double age_y,
    double h_m) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& patho_kind = ctx.opts.patho_kind; auto& patho_sev = ctx.opts.patho_sev;
  auto& patho_cobb = ctx.opts.patho_cobb; auto& patho_bilateral = ctx.opts.patho_bilateral;
  auto& patho_fdi = ctx.opts.patho_fdi; auto& patho_rmat = ctx.opts.patho_rmat;
  auto& patho_bridge = ctx.opts.patho_bridge; auto& patho_endo = ctx.opts.patho_endo;
  auto& extra_pathos = ctx.opts.extra_pathos; auto& fat_override = ctx.opts.fat_override;
  auto& smmi_override = ctx.opts.smmi_override; auto& sex_explicit = ctx.opts.sex_explicit;
  auto& age_explicit = ctx.opts.age_explicit; auto& active_disease_stack = ctx.opts.active_disease_stack;
  auto& histology_slug = ctx.opts.histology_slug;
  auto& histology_contraction_01 = ctx.opts.histology_contraction_01; auto& pheno = ctx.opts.pheno;
  auto& g = ctx.g; auto& gt_inst = ctx.gt_inst; auto& ssm = *ctx.ssm; auto& has_ssm = ctx.has_ssm;
  auto& target = ctx.target; auto& has_character_preset = ctx.has_character_preset;

  // 1. Evaluate live parametric adult skeleton(s) from 102-adult clinical CT SSM (or parametric fallback)
  // Fresh per-body scratch state (matches the original per-call locals).
  ctx.g = {};
  ctx.active_clin_panel = {};
  ctx.has_clinical_disease = false;
  ctx.active_skp = {};
  ctx.mouth_open_live_strip = false;
  ctx.opaque_living_skin_strip = false;
  ctx.active_outfit = bs::anatomy::CharacterOutfitPreset::None;
  ctx.gt_inst = *ctx.active_gt;
    if (has_character_preset) {
      if (sex_explicit) gt_inst.sex = male_flag ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
      if (age_explicit) gt_inst.age_years = age_y;
      bs::apply_genotype_to_body_genome(g, gt_inst);
    } else {
      gt_inst.sex = male_flag ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
      gt_inst.age_years = age_y;
      gt_inst.height_m = h_m;
      g.sex = gt_inst.sex;
      g.age_years = age_y;
      g.height_m = h_m;
      g.metabolic.skeletal_muscle_mass_index = male_flag ? 9.0 : 7.8;
      g.metabolic.body_fat_fraction = male_flag ? 0.16 : 0.21;
    }
    if (smmi_override > 0.0) {
      g.metabolic.skeletal_muscle_mass_index = smmi_override;
    }
    if (fat_override > 0.0) {
      g.metabolic.body_fat_fraction = fat_override;
    }
    if (!has_character_preset) {
      g.phenotype = pheno;
    } else if (ctx.opts.pheno_override_mask != 0u) {
      // Preserve character genotype somatotype (e.g. Hannah waist taper & bust) while honoring explicit CLI overrides!
      const uint32_t pm = ctx.opts.pheno_override_mask;
      if (pm & (1u << 0u))  g.phenotype.gynoid_android_bias = pheno.gynoid_android_bias;
      if (pm & (1u << 1u))  g.phenotype.waist_taper_bias = pheno.waist_taper_bias;
      if (pm & (1u << 2u))  g.phenotype.gluteal_projection_scale = pheno.gluteal_projection_scale;
      if (pm & (1u << 3u))  g.phenotype.thigh_fullness_scale = pheno.thigh_fullness_scale;
      if (pm & (1u << 4u))  g.phenotype.breast_volume_scale = pheno.breast_volume_scale;
      if (pm & (1u << 5u))  g.phenotype.breast_ptosis_bias = pheno.breast_ptosis_bias;
      if (pm & (1u << 6u))  g.phenotype.breast_upper_pole_bias = pheno.breast_upper_pole_bias;
      if (pm & (1u << 7u))  g.phenotype.mons_pubis_fullness = pheno.mons_pubis_fullness;
      if (pm & (1u << 8u))  g.phenotype.labia_majora_fullness = pheno.labia_majora_fullness;
      if (pm & (1u << 9u))  g.phenotype.labia_majora_length_mm = pheno.labia_majora_length_mm;
      if (pm & (1u << 10u)) g.phenotype.pudendal_cleft_depth = pheno.pudendal_cleft_depth;
      if (pm & (1u << 11u)) g.phenotype.labia_minora_protrusion_mm = pheno.labia_minora_protrusion_mm;
      if (pm & (1u << 12u)) g.phenotype.labia_minora_asymmetry = pheno.labia_minora_asymmetry;
      if (pm & (1u << 13u)) g.phenotype.clitoral_hood_length_mm = pheno.clitoral_hood_length_mm;
      if (pm & (1u << 14u)) g.phenotype.perineal_body_length_mm = pheno.perineal_body_length_mm;
      if (pm & (1u << 15u)) g.phenotype.male_flaccid_length_scale = pheno.male_flaccid_length_scale;
      if (pm & (1u << 16u)) g.phenotype.male_flaccid_girth_scale = pheno.male_flaccid_girth_scale;
      if (pm & (1u << 17u)) g.phenotype.scrotal_fullness_scale = pheno.scrotal_fullness_scale;
    }
    if (patho_kind != bs::SkeletalPathologyKind::Healthy) {
      g.skeletal_pathology.kind = patho_kind;
      g.skeletal_pathology.severity_01 = patho_sev;
      g.skeletal_pathology.cobb_angle_deg = patho_cobb;
      g.skeletal_pathology.bilateral = patho_bilateral;
      g.skeletal_pathology.caries_fdi_tooth = patho_fdi;
      g.skeletal_pathology.restoration_material = patho_rmat;
      g.skeletal_pathology.include_fixed_bridge = patho_bridge;
      g.skeletal_pathology.include_root_canal_endo = patho_endo;
    }
    for (const auto& ep : extra_pathos) {
      bs::SkeletalPathologySpec lay{};
      lay.kind = ep.kind;
      lay.severity_01 = patho_sev;
      lay.cobb_angle_deg = patho_cobb;
      lay.bilateral = patho_bilateral;
      lay.caries_fdi_tooth = ep.fdi;
      lay.restoration_material = ep.rmat;
      lay.include_fixed_bridge = ep.bridge;
      lay.include_root_canal_endo = ep.endo;
      (void)bs::add_pathology_layer(g, lay);
    }
    if (!histology_slug.empty()) {
      bs::anatomy::HistologyBuildOptions hopt{};
      (void)bs::anatomy::parse_histology_specimen_kind(histology_slug, hopt.kind);
      hopt.contraction_01 = histology_contraction_01;
      if (active_disease_stack.count > 0u) hopt.disease_stack = &active_disease_stack;
      const auto hres = bs::anatomy::build_histology_specimen(g, hopt);
      std::printf("[bs_studio_render] Stage 4.27 3D Histology Specimen (%s, span=%.1f um, layers=%zu, tris=%zu)\n",
                  bs::anatomy::histology_specimen_name(hres.kind), hres.biological_span_um,
                  hres.layers_built, hres.total_triangles);
      return hres.specimen;
    }
    const auto d = bs::anatomy::derive_dimorphism_profile(g);
    auto sk = has_ssm ? ssm.evaluate_region(target, g, d, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(g, target, 1.4f);
  eval_musculoskeletal(ctx, sk);
  eval_organs(ctx, sk);
  eval_clinical(ctx, sk);
  eval_adipose(ctx, sk);
  eval_skin(ctx, sk);
  eval_head(ctx, sk);
  eval_post_torso(ctx, sk);
  eval_pose(ctx, sk);
  eval_containment(ctx, sk);
  return sk;
}

void eval_musculoskeletal(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& hide_part = ctx.opts.hide_part; auto& frac_spec = ctx.opts.frac_spec;
  auto& surg_spec = ctx.opts.surg_spec; auto& lig_opts = ctx.opts.lig_opts; auto& mus_opts = ctx.opts.mus_opts;
  auto& enable_nerves = ctx.opts.enable_nerves; auto& g = ctx.g;

    if (frac_spec.pattern != bs::anatomy::BoneFracturePattern::None) {
      const auto rep = bs::anatomy::apply_bone_fracture(sk, g, frac_spec);
      std::printf("[bs_studio_render] Applied fracture %s (%s): %u fragments, max_disp=%.1f mm, area=%.0f mm^2, loss~%.0f mL, AIS=%d\n",
                  rep.ao_ota_code.c_str(), rep.classification_name.c_str(),
                  rep.fragment_count, rep.max_displacement_mm, rep.total_fracture_area_mm2,
                  rep.estimated_blood_loss_ml, rep.ais_severity);
    }
    if (surg_spec.procedure != bs::anatomy::BoneSurgeryProcedure::None) {
      const auto srep = bs::anatomy::apply_bone_surgery(sk, g, surg_spec);
      std::printf("[bs_studio_render] Applied surgery %s (%s): screws=%u, plates/mesh=%u, rods/nails=%u, cages/prosth=%u, resected=%u (%.1f cm^3), hw=%.1f g\n",
                  srep.cpt_code.c_str(), srep.procedure_name.c_str(),
                  srep.screws_placed, srep.plates_or_meshes_placed, srep.rods_or_nails_placed,
                  srep.cages_or_prostheses_placed, srep.bones_resected_or_removed,
                  srep.resected_bone_volume_cm3, srep.total_hardware_mass_g);
    }
    if (lig_opts.regions != bs::anatomy::LigamentRegionMask::None) {
      if (!hide_part.empty()) {
        std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& part) {
          size_t pos = 0;
          while (pos <= hide_part.size()) {
            const size_t comma = hide_part.find(',', pos);
            const std::string tok = (comma == std::string::npos) ? hide_part.substr(pos) : hide_part.substr(pos, comma - pos);
            if (!tok.empty() && tok == part.name) return true;
            if (comma == std::string::npos) break;
            pos = comma + 1u;
          }
          return false;
        });
      }
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      const auto lrep = bs::anatomy::attach_ligaments_to_skeleton(sk, g, lig_opts);
      std::printf("[bs_studio_render] Attached Stage 3.1 ligaments: %u structures (%u intact, %u injured), meshes=%zu, ecm=%.2f, relaxin=%.2f\n",
                  lrep.total_ligaments_built, lrep.intact_count, lrep.injured_count,
                  lrep.meshes.size(), lrep.ecm_stiffness_factor, lrep.relaxin_compliance_factor);
    }
    if (mus_opts.regions != bs::anatomy::MuscleRegionMask::None) {
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      const auto mrep = bs::anatomy::attach_muscles_to_skeleton(sk, g, mus_opts);
      std::printf("[bs_studio_render] Attached Stage 3.3 muscles: %u structures (%u active, %u fasciae), meshes=%zu, vol=%.0f cm^3, smmi_sc=%.2f, sarc=%.2f, bite=%.0f N\n",
                  mrep.total_muscles_built, mrep.active_muscle_count, mrep.aponeurosis_count,
                  mrep.meshes.size(), mrep.total_muscle_volume_cm3, mrep.smmi_hypertrophy_scale,
                  mrep.age_sarcopenia_factor, mrep.bilateral_jaw_bite_force_n);
    }
    if (enable_nerves) {
      const auto nrep = bs::anatomy::attach_nervous_system_to_skeleton(sk, g);
      std::printf("[bs_studio_render] Attached Phase 5B full nervous system (CN=%zu, Plexus=%zu, Auto=%zu, Ganglia=%zu): %zu tris, pushes=%zu\n",
                  nrep.cranial_nerve_trunks, nrep.spinal_plexus_trunks, nrep.autonomic_trunks,
                  nrep.ganglia_nodes_built, nrep.total_triangles_added, nrep.bone_clearance_pushes);
    }
}

void eval_organs(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& organs_mode = ctx.opts.organs_mode; auto& cardiac_phase_01 = ctx.opts.cardiac_phase_01;
  auto& resp_phase_01 = ctx.opts.resp_phase_01; auto& resp_effort_01 = ctx.opts.resp_effort_01;
  auto& prandial_01 = ctx.opts.prandial_01; auto& peristalsis_01 = ctx.opts.peristalsis_01;
  auto& bladder_fill_01 = ctx.opts.bladder_fill_01; auto& g = ctx.g;

    if (organs_mode != "none") {
      const bool want_heart = (organs_mode.rfind("heart", 0) == 0 ||
                               organs_mode.rfind("cardiopulmonary", 0) == 0 ||
                               organs_mode == "vascular_viscera" ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_lungs = (organs_mode.rfind("lung", 0) == 0 ||
                               organs_mode == "airway" ||
                               organs_mode == "endocrine_neck" ||
                               organs_mode.rfind("cardiopulmonary", 0) == 0 ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_hepato = (organs_mode.rfind("liver", 0) == 0 ||
                                organs_mode.rfind("hepato", 0) == 0 ||
                                organs_mode == "digestive" ||
                                organs_mode == "digestive_cutaway" ||
                                organs_mode == "gi_vascular" ||
                                organs_mode == "renal" ||
                                organs_mode == "renal_cutaway" ||
                                organs_mode == "renal_vascular" ||
                                organs_mode == "retroperitoneum" ||
                                organs_mode == "abdomen" ||
                                organs_mode == "vascular_viscera" ||
                                organs_mode == "lymph_viscera" ||
                                organs_mode == "viscera" ||
                                organs_mode == "all");
      const bool want_gi = (organs_mode.rfind("gi", 0) == 0 ||
                            organs_mode == "digestive" ||
                            organs_mode == "digestive_cutaway" ||
                            organs_mode == "pelvic_sagittal_insitu" ||
                            organs_mode == "pelvic_inlet_insitu" ||
                            organs_mode == "abdomen" ||
                            organs_mode == "viscera" ||
                            organs_mode == "all");
      const bool want_renal = (organs_mode.rfind("renal", 0) == 0 ||
                               organs_mode == "urinary" ||
                               organs_mode == "pelvic_organs" ||
                               organs_mode == "pelvic_sagittal_insitu" ||
                               organs_mode == "pelvic_inlet_insitu" ||
                               organs_mode == "retroperitoneum" ||
                               organs_mode == "abdomen" ||
                               organs_mode == "vascular_viscera" ||
                               organs_mode == "nerves_viscera" ||
                               organs_mode == "lymph_viscera" ||
                               organs_mode == "viscera" ||
                               organs_mode == "all");
      const bool want_cns = (organs_mode.rfind("cns", 0) == 0 ||
                             organs_mode == "brain" ||
                             organs_mode == "vascular_brain" ||
                             organs_mode == "vascular_viscera" ||
                             organs_mode == "nerves_cranial" ||
                             organs_mode == "nerves_viscera" ||
                             organs_mode == "viscera" ||
                             organs_mode == "all");
      const bool want_endo = (organs_mode.rfind("endocrine", 0) == 0 ||
                              organs_mode == "reproductive" ||
                              organs_mode == "pelvic_cutaway" ||
                              organs_mode == "pelvic_organs" ||
                              organs_mode == "pelvic_sagittal_insitu" ||
                              organs_mode == "pelvic_inlet_insitu" ||
                              organs_mode == "vascular_viscera" ||
                              organs_mode == "viscera" ||
                              organs_mode == "all");
      const bool want_lymph_legacy = (organs_mode == "lymph" || organs_mode == "lymph_only" ||
                                      organs_mode == "lymph_duct" ||
                                      organs_mode == "lymph_full" || organs_mode == "lymph_thorax_central" ||
                                      organs_mode == "lymph_vascular" || organs_mode == "lymph_viscera" ||
                                      organs_mode == "viscera" || organs_mode == "all");
      const bool want_lymph_5c = (organs_mode == "lymph_full" || organs_mode == "lymph_full_only" ||
                                  organs_mode == "lymph_head_neck" || organs_mode == "lymph_thorax_central" ||
                                  organs_mode == "lymph_abdomen_pelvis" || organs_mode == "lymph_upper_limb" ||
                                  organs_mode == "lymph_lower_limb" || organs_mode == "lymph_vascular" ||
                                  organs_mode == "lymph_viscera" || organs_mode == "all");
      const bool want_vasc = (organs_mode.rfind("vascular", 0) == 0 ||
                              organs_mode == "nerves_vascular" ||
                              organs_mode == "lymph_vascular" ||
                              organs_mode == "lymph_upper_limb" ||
                              organs_mode == "lymph_lower_limb" ||
                              organs_mode == "all");
      const bool want_nerves = (organs_mode.rfind("nerves", 0) == 0 ||
                                organs_mode == "all");
      float co_l_min = 5.4f;
      if (want_heart) {
        bs::anatomy::CardiacOrganOptions copt{};
        copt.cardiac_phase_01 = cardiac_phase_01;
        copt.respiration_phase_01 = resp_phase_01;
        if (organs_mode == "heart_window") {
          copt.pericardium = bs::anatomy::PericardiumMode::Windowed;
        } else if (organs_mode == "heart_pericardium") {
          copt.pericardium = bs::anatomy::PericardiumMode::Intact;
        } else if (organs_mode == "heart_cutaway") {
          copt.coronal_cutaway = true;
          copt.include_internal_cavities = true;
        } else if (organs_mode == "heart_conduction") {
          copt.coronal_cutaway = true;
          copt.include_internal_cavities = true;
          copt.include_conduction_system = true;
        }
        const auto crep = bs::anatomy::attach_cardiac_organs_to_skeleton(sk, g, copt);
        co_l_min = crep.cycle.cardiac_output_l_min;
        std::printf("[bs_studio_render] Attached Phase 4.1 cardiac organs (%s, phase=%.2f %s, HR=%.0f bpm, EF=%.1f%%): %zu structs, %zu tris, bone_pushes=%zu\n",
                    organs_mode.c_str(), cardiac_phase_01, crep.cycle.phase_name.c_str(),
                    crep.cycle.heart_rate_bpm, crep.cycle.ejection_fraction_pct,
                    crep.total_structures_built, crep.total_triangles_added, crep.thoracic_clearance_pushes);
      }
      if (want_lungs) {
        bs::anatomy::RespiratoryOrganOptions ropt{};
        ropt.respiration_phase_01 = resp_phase_01;
        ropt.breath_effort_01 = resp_effort_01;
        ropt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "lungs_cutaway" || organs_mode == "cardiopulmonary_cutaway") {
          ropt.lung_mode = bs::anatomy::LungViewMode::AnteriorCutaway;
        } else if (organs_mode == "lungs_right_cutaway" || organs_mode == "cardiopulmonary_right_cutaway") {
          ropt.lung_mode = bs::anatomy::LungViewMode::RightCutaway;
        } else if (organs_mode == "airway" || organs_mode == "endocrine_neck" || organs_mode == "nerves_viscera") {
          ropt.lung_mode = bs::anatomy::LungViewMode::AirwayOnly;
          if (organs_mode == "endocrine_neck") {
            ropt.include_diaphragm = false;
            ropt.include_bronchial_tree = false;
          } else if (organs_mode == "nerves_viscera") {
            ropt.include_diaphragm = true;
            ropt.include_bronchial_tree = false;
          }
        } else if (organs_mode == "lungs_pleura") {
          ropt.include_parietal_pleura = true;
        }
        const auto rrep = bs::anatomy::attach_respiratory_organs_to_skeleton(sk, g, ropt);
        std::printf("[bs_studio_render] Attached Phase 4.2 respiratory organs (%s, resp=%.2f %s, TLC=%.2fL, VT=%.0fmL, SaO2=%.1f%%): %zu structs, %zu tris, bone_pushes=%zu\n",
                    organs_mode.c_str(), resp_phase_01, rrep.cycle.phase_name.c_str(),
                    rrep.cycle.tlc_l, rrep.cycle.tidal_volume_ml, rrep.cycle.sao2_pct,
                    rrep.total_structures_built, rrep.total_triangles_added, rrep.thoracic_clearance_pushes);
      }
      if (want_hepato) {
        bs::anatomy::HepatobiliaryOrganOptions hopt{};
        hopt.prandial_state_01 = prandial_01;
        hopt.respiration_phase_01 = resp_phase_01;
        hopt.breath_effort_01 = resp_effort_01;
        hopt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "liver_cutaway" || organs_mode == "hepato_cutaway") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::LiverAnteriorCutaway;
        } else if (organs_mode == "liver_couinaud" || organs_mode == "hepato_couinaud") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::CouinaudSegments;
        } else if (organs_mode == "liver_vascular" || organs_mode == "hepato_vascular") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::VascularBiliaryOnly;
        } else if (organs_mode == "digestive_cutaway") {
          hopt.include_liver = false;
        } else if (organs_mode == "gi_vascular") {
          hopt.view_mode = bs::anatomy::HepatobiliaryViewMode::VascularBiliaryOnly;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = false;
        } else if (organs_mode == "renal" || organs_mode == "renal_cutaway" || organs_mode == "renal_vascular") {
          hopt.abdominal_great_vessels_only = true;
          hopt.include_liver = false;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = false;
          hopt.include_spleen = false;
        } else if (organs_mode == "retroperitoneum") {
          hopt.include_liver = false;
          hopt.include_gallbladder_biliary = false;
          hopt.include_pancreas = true;
          hopt.include_spleen = true;
          hopt.include_portal_hepatic_vessels = true;
        }
        const auto hrep = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk, g, hopt);
        std::printf("[bs_studio_render] Attached Phase 4.3 hepatobiliary/spleen organs (%s, prand=%.2f %s, SLV=%.0fmL, PV=%.0fmL/m, GBEF=%.0f%%): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), prandial_01, hrep.physio.metabolic_phase_name.c_str(),
                    hrep.physio.standard_liver_volume_ml, hrep.physio.portal_venous_flow_ml_min,
                    hrep.physio.gallbladder_ejection_fraction_pct,
                    hrep.total_structures_built, hrep.total_triangles_added, hrep.clearance_pushes);
      }
      if (want_gi) {
        bs::anatomy::GastrointestinalOrganOptions gopt{};
        gopt.prandial_state_01 = prandial_01;
        gopt.peristalsis_phase_01 = peristalsis_01;
        gopt.cardiac_output_l_min = co_l_min;
        if (organs_mode == "gi_cutaway" || organs_mode == "digestive_cutaway") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::GastricDuodenalCutaway;
          if (organs_mode == "digestive_cutaway") gopt.include_gi_vessels = false;
        } else if (organs_mode == "gi_colon" ||
                   organs_mode == "pelvic_sagittal_insitu" ||
                   organs_mode == "pelvic_inlet_insitu") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::LowerGiColonFocus;
          gopt.include_mesentery = false;
          gopt.include_gi_vessels = (organs_mode == "gi_colon");
        } else if (organs_mode == "gi_vascular") {
          gopt.view_mode = bs::anatomy::GastrointestinalViewMode::MesentericVascularOnly;
        } else if (organs_mode == "gi_mesentery") {
          gopt.include_mesentery = true;
        }
        const auto grep = bs::anatomy::attach_gastrointestinal_organs_to_skeleton(sk, g, gopt);
        std::printf("[bs_studio_render] Attached Phase 4.4 GI organs (%s, prand=%.2f %s, stomVol=%.0fmL, pH=%.2f, SMA=%.0fmL/m): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), prandial_01, grep.physio.digestive_phase_name.c_str(),
                    grep.physio.gastric_current_volume_ml, grep.physio.gastric_ph,
                    grep.physio.sma_blood_flow_ml_min,
                    grep.total_structures_built, grep.total_triangles_added, grep.clearance_pushes);
      }
      if (want_renal) {
        bs::anatomy::RenalOrganOptions rnopt{};
        rnopt.cardiac_output_l_min = co_l_min;
        rnopt.respiration_phase_01 = resp_phase_01;
        rnopt.breath_effort_01 = resp_effort_01;
        rnopt.bladder_fill_01 = bladder_fill_01;
        if (organs_mode == "renal_cutaway") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::RenalCoronalCutaway;
        } else if (organs_mode == "urinary" ||
                   organs_mode == "pelvic_sagittal_insitu" ||
                   organs_mode == "pelvic_inlet_insitu") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::UrinaryTractOnly;
          if (organs_mode != "urinary") rnopt.include_kidneys = false;
        } else if (organs_mode == "renal_vascular") {
          rnopt.view_mode = bs::anatomy::RenalViewMode::RenalVascularCast;
        }
        const auto rnrep = bs::anatomy::attach_renal_organs_to_skeleton(sk, g, rnopt);
        std::printf("[bs_studio_render] Attached Phase 4.5 renal/urinary organs (%s, fill=%.2f, GFR=%.1f, RBF=%.0f, bladVol=%.0fmL): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), bladder_fill_01, rnrep.physio.gfr_ml_min_173m2,
                    rnrep.physio.renal_blood_flow_ml_min, rnrep.physio.bladder_volume_ml,
                    rnrep.total_structures_built, rnrep.total_triangles_added, rnrep.clearance_pushes);
      }
      if (want_cns) {
        bs::anatomy::CnsOrganOptions cnsopt{};
        cnsopt.cardiac_output_l_min = co_l_min;
        cnsopt.cardiac_phase_01 = cardiac_phase_01;
        if (organs_mode == "brain" || organs_mode == "vascular_brain" || organs_mode == "nerves_cranial") {
          cnsopt.include_spinal_cord = false;
          if (organs_mode == "vascular_brain" || organs_mode == "nerves_cranial") {
            cnsopt.view_mode = bs::anatomy::CnsViewMode::CerebralVascularCast;
          }
        } else if (organs_mode == "nerves_viscera") {
          cnsopt.include_cerebrum = false;
          cnsopt.include_deep_and_ventricles = false;
          cnsopt.include_circle_of_willis = false;
          cnsopt.include_cerebellum_brainstem = true;
          cnsopt.include_spinal_cord = true;
        } else if (organs_mode == "cns_sagittal") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::MidSagittalCutaway;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_deep") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::VentriclesAndDeepNuclei;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_vascular") {
          cnsopt.view_mode = bs::anatomy::CnsViewMode::CerebralVascularCast;
          cnsopt.include_spinal_cord = false;
        } else if (organs_mode == "cns_dura") {
          cnsopt.include_tentorium_dura = true;
        }
        const auto cnsrep = bs::anatomy::attach_cns_organs_to_skeleton(sk, g, cnsopt);
        std::printf("[bs_studio_render] Attached Phase 4.6 CNS organs (%s, Vol=%.0fcm3, ICP=%.1f, CBF=%.0fmL/m, CSF=%.0fmL): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), cnsrep.physio.brain_volume_cm3, cnsrep.physio.icp_mmhg,
                    cnsrep.physio.total_cbf_ml_min, cnsrep.physio.csf_total_volume_ml,
                    cnsrep.total_structures_built, cnsrep.total_triangles_added, cnsrep.clearance_pushes);
      }
      if (want_endo) {
        bs::anatomy::EndocrineReproductiveOptions eopt{};
        if (organs_mode == "endocrine_only" || organs_mode == "endocrine_neck") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::EndocrineOnly;
        } else if (organs_mode == "reproductive" ||
                   organs_mode == "pelvic_organs" ||
                   organs_mode == "pelvic_inlet_insitu") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::ReproductiveOnly;
        } else if (organs_mode == "pelvic_cutaway" ||
                   organs_mode == "pelvic_sagittal_insitu") {
          eopt.view_mode = bs::anatomy::EndocrineViewMode::PelvicSagittalCutaway;
        }
        const auto erep = bs::anatomy::attach_endocrine_reproductive_organs_to_skeleton(sk, g, eopt);
        std::printf("[bs_studio_render] Attached Phase 4.7 endocrine/repro organs (%s, Thyr=%.1fcm3, Thym=%.1fcm3 [%.0f%% lymph], Ut=%.1f, Pr=%.1f): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), erep.physio.thyroid_volume_cm3, erep.physio.thymus_volume_cm3,
                    erep.physio.thymus_lymphoid_fraction * 100.0f,
                    erep.physio.uterus_volume_cm3, erep.physio.prostate_volume_cm3,
                    erep.total_structures_built, erep.total_triangles_added, erep.clearance_pushes);
      }
      if (want_lymph_legacy) {
        bs::anatomy::LymphaticOrganOptions lopt{};
        lopt.prandial_state_01 = prandial_01;
        if (organs_mode == "lymph_only") {
          lopt.view_mode = bs::anatomy::LymphaticViewMode::LymphaticOnly;
        } else if (organs_mode == "lymph_duct") {
          lopt.view_mode = bs::anatomy::LymphaticViewMode::ThoracicDuctFocus;
        }
        const auto lrep = bs::anatomy::attach_lymphatic_organs_to_skeleton(sk, g, lopt);
        std::printf("[bs_studio_render] Attached Phase 4.8 lymphatic organs (%s, Flow=%.2fL/d, TD=%.0fmL/h, Nodes=%zu): %zu structs, %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), lrep.physio.total_lymph_flow_l_day,
                    lrep.physio.thoracic_duct_flow_ml_hr, lrep.lymph_nodes_built,
                    lrep.total_structures_built, lrep.total_triangles_added, lrep.clearance_pushes);
      }
      if (want_vasc) {
        bs::anatomy::VascularBuildOptions vopt{};
        vopt.include_core_aorta_cava_trunks = !(want_heart && want_hepato && want_renal);
        if (organs_mode == "vascular_arteries") {
          vopt.view_mode = bs::anatomy::VascularViewMode::ArteriesOnly;
        } else if (organs_mode == "vascular_veins") {
          vopt.view_mode = bs::anatomy::VascularViewMode::VeinsOnly;
        } else if (organs_mode == "vascular_head_neck" || organs_mode == "vascular_brain") {
          vopt.view_mode = bs::anatomy::VascularViewMode::HeadNeckFocus;
        } else if (organs_mode == "vascular_limbs" ||
                   organs_mode == "lymph_upper_limb" ||
                   organs_mode == "lymph_lower_limb") {
          vopt.view_mode = bs::anatomy::VascularViewMode::LimbsFocus;
        }
        const auto vrep = bs::anatomy::attach_systemic_vascular_to_skeleton(sk, g, vopt);
        std::printf("[bs_studio_render] Attached Phase 5A systemic vascular tree (%s, CO=%.2fL/m, cfPWV=%.1fm/s, art=%zu, vein=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), vrep.physio.cardiac_output_l_min, vrep.physio.carotid_femoral_pwv_mps,
                    vrep.arterial_trunks_built, vrep.venous_trunks_built,
                    vrep.total_triangles_added, vrep.bone_clearance_pushes);
      }
      if (want_nerves) {
        bs::anatomy::NervousBuildOptions nopt{};
        if (organs_mode == "nerves_cranial") {
          nopt.view_mode = bs::anatomy::NervousViewMode::CranialHeadNeck;
        } else if (organs_mode == "nerves_plexus") {
          nopt.view_mode = bs::anatomy::NervousViewMode::BrachialUpperLimb;
        } else if (organs_mode == "nerves_autonomic") {
          nopt.view_mode = bs::anatomy::NervousViewMode::AutonomicThorax;
        } else if (organs_mode == "nerves_lumbosacral") {
          nopt.view_mode = bs::anatomy::NervousViewMode::LumbosacralLimb;
        }
        const auto nrep = bs::anatomy::attach_nervous_system_to_skeleton(sk, g, nopt);
        std::printf("[bs_studio_render] Attached Phase 5B nervous system (%s, MedNCV=%.1fm/s, HRV=%.1fms, CN=%zu, Plex=%zu, Auto=%zu, Gang=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), nrep.physio.median_motor_ncv_mps, nrep.physio.hrv_rmssd_ms,
                    nrep.cranial_nerve_trunks, nrep.spinal_plexus_trunks, nrep.autonomic_trunks,
                    nrep.ganglia_nodes_built, nrep.total_triangles_added, nrep.bone_clearance_pushes);
      }
      if (want_lymph_5c) {
        bs::anatomy::LymphaticSystemOptions l5opt{};
        l5opt.physio_in.prandial_state_01 = prandial_01;
        if (organs_mode == "lymph_head_neck") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::HeadNeckWaldeyer;
        } else if (organs_mode == "lymph_thorax_central") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::ThoracicCentral;
        } else if (organs_mode == "lymph_abdomen_pelvis") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::Abdominopelvic;
        } else if (organs_mode == "lymph_upper_limb") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::UpperLimbAxillary;
        } else if (organs_mode == "lymph_lower_limb") {
          l5opt.view_mode = bs::anatomy::LymphaticSystemViewMode::LowerLimbInguinal;
        }
        const auto l5rep = bs::anatomy::attach_lymphatic_system_to_skeleton(sk, g, l5opt);
        std::printf("[bs_studio_render] Attached Phase 5C full lymphatic system (%s, Flow=%.2fL/d, TD=%.0fmL/h, Layers=%zu, Nodes=%zu, MALT=%zu, Vessels=%zu): %zu tris, pushes=%zu\n",
                    organs_mode.c_str(), l5rep.physio.total_lymph_flow_l_day,
                    l5rep.physio.thoracic_duct_flow_ml_hr, l5rep.layers_built,
                    l5rep.lymph_nodes_built, l5rep.malt_structures_built, l5rep.collecting_vessels_built,
                    l5rep.total_triangles_added, l5rep.bone_clearance_pushes);
      }
      if (organs_mode == "cns_skull_cut") {
        // Surgical right cranial vault window (x < -0.004 on Head above supraorbital margin) + right vertebral lamina window!
        for (auto& part : sk.parts) {
          if (part.name == "Head") {
            float ymn = 1e9f, ymx = -1e9f;
            for (size_t i = 0; i + 2u < part.positions.size(); i += 3u) {
              ymn = std::min(ymn, part.positions[i + 1u]);
              ymx = std::max(ymx, part.positions[i + 1u]);
            }
            const float y_cut = ymn + 0.34f * (ymx - ymn);
            std::vector<uint32_t> keep;
            keep.reserve(part.indices.size());
            for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
              const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              const float yc = (part.positions[a * 3u + 1u] + part.positions[b * 3u + 1u] + part.positions[c * 3u + 1u]) / 3.0f;
              if (!(xc < -0.004f && yc > y_cut)) {
                keep.push_back(a); keep.push_back(b); keep.push_back(c);
              }
            }
            part.indices.swap(keep);
          } else if (part.name.size() >= 2u && (part.name[0] == 'C' || part.name[0] == 'T' || part.name[0] == 'L') &&
                     std::isdigit(static_cast<unsigned char>(part.name[1]))) {
            // Trim right posterior hemilamina (`x < -0.003` & posterior half) to showcase Spinal Cord in canal!
            float zmn = 1e9f, zmx = -1e9f;
            for (size_t i = 0; i + 2u < part.positions.size(); i += 3u) {
              zmn = std::min(zmn, part.positions[i + 2u]); zmx = std::max(zmx, part.positions[i + 2u]);
            }
            const float z_mid = zmn + 0.56f * (zmx - zmn);
            std::vector<uint32_t> keep;
            keep.reserve(part.indices.size());
            for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
              const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              const float zc = (part.positions[a * 3u + 2u] + part.positions[b * 3u + 2u] + part.positions[c * 3u + 2u]) / 3.0f;
              if (!(xc < -0.002f && zc < z_mid)) {
                keep.push_back(a); keep.push_back(b); keep.push_back(c);
              }
            }
            part.indices.swap(keep);
          }
        }
      }
      if (organs_mode == "pelvic_sagittal_insitu" || organs_mode == "pelvic_inlet_insitu") {
        // Isolate true pelvis + 3-compartment pelvic viscera (Bladder + Urethra + Reproductive + Rectum)
        // for crisp clinical pelvimetry audits without abdominal bowel or leg occlusion!
        const bool is_sag = (organs_mode == "pelvic_sagittal_insitu");
        std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& part) {
          const std::string& n = part.name;
          const bool keep_bone = (n == "Pelvis_L" || n == "Sacrum" || n == "CoccyxCo1ToCo4" ||
                                  n == "PubicSymphysisFibrocartilage" ||
                                  (!is_sag && n == "Pelvis_R"));
          const bool keep_org = (n == "Organ_UretersBladder" || n == "Organ_LargeIntestine" ||
                                 n == "Organ_ReproductiveFemale" || n == "Organ_ReproductiveMale");
          return !(keep_bone || keep_org);
        });
        for (auto& part : sk.parts) {
          const bool filter_mat_blad = (part.name == "Organ_UretersBladder");
          const bool filter_mat_rect = (part.name == "Organ_LargeIntestine");
          const bool clip_x = is_sag && (part.name == "Sacrum" || part.name == "CoccyxCo1ToCo4" ||
                                         part.name == "PubicSymphysisFibrocartilage" ||
                                         filter_mat_blad || filter_mat_rect);
          if (!filter_mat_blad && !filter_mat_rect && !clip_x) continue;
          std::vector<uint32_t> keep;
          keep.reserve(part.indices.size());
          for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
            const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
            if (filter_mat_blad && a < part.vertex_material.size()) {
              const uint8_t vm = part.vertex_material[a];
              if (vm != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::UrinaryBladderWall) &&
                  vm != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::UrethraMucosa)) {
                continue;
              }
            }
            if (filter_mat_rect && a < part.vertex_material.size()) {
              if (part.vertex_material[a] != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GiRectumWall)) {
                continue;
              }
            }
            if (clip_x) {
              const float xc = (part.positions[a * 3u] + part.positions[b * 3u] + part.positions[c * 3u]) / 3.0f;
              if (xc < -0.0008f) continue;
            }
            keep.push_back(a); keep.push_back(b); keep.push_back(c);
          }
          // For hemisected hollow viscera (UrinaryBladder, Urethra, Rectum) & midline bones (Sacrum/Symphysis),
          // append a dark inner-lining reversed copy so their interior cavities read clearly in mid-sagittal view!
          if (clip_x && !keep.empty()) {
            const size_t base_nv = part.positions.size() / 3u;
            const size_t base_nt = keep.size();
            part.positions.reserve(base_nv * 6u);
            for (size_t k = 0; k < base_nv * 3u; ++k) part.positions.push_back(part.positions[k]);
            if (part.normals.size() == base_nv * 3u) {
              part.normals.reserve(base_nv * 6u);
              for (size_t k = 0; k < base_nv * 3u; ++k) part.normals.push_back(-part.normals[k]);
            }
            if (part.vertex_material.size() == base_nv) {
              part.vertex_material.reserve(base_nv * 2u);
              const uint8_t inner_mat = (filter_mat_blad || filter_mat_rect)
                  ? static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ReproductiveMucosa)
                  : static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TrabecularArch);
              for (size_t k = 0; k < base_nv; ++k) {
                part.vertex_material.push_back((filter_mat_blad || filter_mat_rect) ? inner_mat : part.vertex_material[k]);
              }
            }
            if (part.vertex_ao.size() == base_nv) {
              part.vertex_ao.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_ao.push_back(static_cast<uint8_t>(part.vertex_ao[k] * 0.72f));
            }
            if (part.vertex_joint_id.size() == base_nv) {
              part.vertex_joint_id.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_id.push_back(part.vertex_joint_id[k]);
            }
            if (part.vertex_joint_id_b.size() == base_nv) {
              part.vertex_joint_id_b.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_id_b.push_back(part.vertex_joint_id_b[k]);
            }
            if (part.vertex_joint_w_a.size() == base_nv) {
              part.vertex_joint_w_a.reserve(base_nv * 2u);
              for (size_t k = 0; k < base_nv; ++k) part.vertex_joint_w_a.push_back(part.vertex_joint_w_a[k]);
            }
            if (part.vertex_fiber_oct.size() == base_nv * 2u) {
              part.vertex_fiber_oct.reserve(base_nv * 4u);
              for (size_t k = 0; k < base_nv * 2u; ++k) part.vertex_fiber_oct.push_back(part.vertex_fiber_oct[k]);
            }
            keep.reserve(base_nt * 2u);
            for (size_t i = 0; i + 2u < base_nt; i += 3u) {
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i]);
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i + 2u]);
              keep.push_back(static_cast<uint32_t>(base_nv) + keep[i + 1u]);
            }
          }
          part.indices.swap(keep);
        }
      }
    }
}

}  // namespace bs::studio_render_detail
