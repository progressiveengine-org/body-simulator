// SPDX-License-Identifier: AGPL-3.0-only
/** Clinical visuals, adipose/fascia, skin, head/face/hair and extremity layers of one body. */

#include "studio_render_common.h"

#include "physics/geriatric_90y_poses.h"

namespace bs::studio_render_detail {

void eval_clinical(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& active_disease_stack = ctx.opts.active_disease_stack; auto& pose_name = ctx.opts.pose_name;
  auto& active_disease_skin = ctx.assets.active_disease_skin; auto& g = ctx.g;
  auto& active_clin_panel = ctx.active_clin_panel; auto& has_clinical_disease = ctx.has_clinical_disease;

    // Stage 4.31 Evaluate live 55-disease systemic clinical panel & living-body visual phenotypes (if any diseases set)!
  has_clinical_disease = (active_disease_stack.count > 0u);
    if (has_clinical_disease) {
      active_clin_panel = bs::physiology::evaluate_disease_panel(g, active_disease_stack);
      const auto& vis = active_clin_panel.visual;
      active_disease_skin = {
          vis.psoriasis_plaque_01, vis.cushing_habitus_01,
          vis.addison_hyperpigment_01, vis.lower_limb_edema_01};
      if (pose_name.empty() && vis.parkinson_facies_01 > 0.35f) pose_name = "parkinson_stooped";
      std::printf("[bs_studio_render] Stage 4.31 Clinical Disease Visuals (%s): SLE=%.2f Pso=%.2f Jaund=%.2f Cyano=%.2f Pallor=%.2f Graves=%.2f Cush=%.2f Add=%.2f Park=%.2f Club=%.2f Edema=%.2f\n",
                  active_clin_panel.summary.c_str(), vis.sle_malar_rash_01, vis.psoriasis_plaque_01,
                  vis.jaundice_icterus_01, vis.cyanosis_01, vis.pallor_anemia_01,
                  vis.graves_exophthalmos_01, vis.cushing_habitus_01, vis.addison_hyperpigment_01,
                  vis.parkinson_facies_01, vis.digital_clubbing_01, vis.lower_limb_edema_01);
    }
}

void eval_adipose(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& adipose_mode = ctx.opts.adipose_mode; auto& g = ctx.g; auto& active_clin_panel = ctx.active_clin_panel;
  auto& has_clinical_disease = ctx.has_clinical_disease;

    if (adipose_mode != "none") {
      const auto pre_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, pre_rig);
      bs::anatomy::AdiposeFasciaOptions afopt{};
      if (has_clinical_disease) {
        afopt.cushing_habitus_01 = active_clin_panel.visual.cushing_habitus_01;
        afopt.lower_limb_edema_01 = active_clin_panel.visual.lower_limb_edema_01;
      }
      if (adipose_mode == "fascia" || adipose_mode == "deep_fascia") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::DeepFasciaOnly;
      } else if (adipose_mode == "hemisect" || adipose_mode == "dissection") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::HemisectedDissection;
      } else if (adipose_mode == "mammary_cutaway" || adipose_mode == "mammary") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::MammaryCutaway;
      } else if (adipose_mode == "facial" || adipose_mode == "face") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::FacialPadsFocus;
      } else if (adipose_mode == "structural" || adipose_mode == "visceral_pads") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::StructuralPadsOnly;
      } else if (adipose_mode == "perineal" || adipose_mode == "perineum") {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::PerinealFocus;
      } else {
        afopt.view_mode = bs::anatomy::AdiposeFasciaViewMode::FullBody;
      }
      const auto afrep = bs::anatomy::attach_adipose_fascia_to_skeleton(sk, g, afopt);
      std::printf("[bs_studio_render] Attached Phase 6A adipose/fascia (%s, BF=%.1f%%, SAT=%.1fkg, VAT=%.1fkg, Breast=%.0fcm3, Layers=%zu, Pads=%zu, Lobes=%zu, Cooper=%zu, Peri=%zu, LiveMus=%d): %zu tris\n",
                  adipose_mode.c_str(), afrep.physio.effective_body_fat_fraction * 100.0f,
                  afrep.physio.subcutaneous_fat_kg, afrep.physio.visceral_fat_kg,
                  afrep.physio.mammary_vol_cm3_side, afrep.layers_built,
                  afrep.specialized_pads_built, afrep.mammary_lobes_built,
                  afrep.cooper_ligaments_built, afrep.perineal_structures_built,
                  static_cast<int>(afrep.conformed_to_live_muscles),
                  afrep.total_triangles_added);
    }
}

void eval_skin(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& skin_mode = ctx.opts.skin_mode; auto& skin_phys_in = ctx.opts.skin_phys_in;
  auto& active_skin_uniforms = ctx.assets.active_skin_uniforms;
  auto& g = ctx.g; auto& gt_inst = ctx.gt_inst; auto& active_clin_panel = ctx.active_clin_panel;
  auto& has_clinical_disease = ctx.has_clinical_disease; auto& active_skp = ctx.active_skp;

    if (skin_mode != "none") {
      bs::anatomy::SkinBuildOptions skopt{};
      if (skin_mode == "hemisect" || skin_mode == "dissection") {
        skopt.view_mode = bs::anatomy::SkinViewMode::HemisectedLayerDissection;
      } else if (skin_mode == "torso") {
        skopt.view_mode = bs::anatomy::SkinViewMode::TorsoFocus;
      } else {
        skopt.view_mode = bs::anatomy::SkinViewMode::FullBody;
      }
      skopt.physio_in = skin_phys_in;
      if (has_clinical_disease) {
        if (skopt.physio_in.bilirubin_override_mg_dl < 0.0f && active_clin_panel.bilirubin_mg_dl > 1.5f) {
          skopt.physio_in.bilirubin_override_mg_dl = active_clin_panel.bilirubin_mg_dl;
        }
        if (skopt.physio_in.hemoglobin_override_g_dl < 0.0f && active_clin_panel.visual.pallor_anemia_01 > 0.05f) {
          skopt.physio_in.hemoglobin_override_g_dl = active_clin_panel.hemoglobin_g_dl;
        }
        if (skopt.physio_in.spo2_override_pct < 0.0f && active_clin_panel.visual.cyanosis_01 > 0.05f) {
          skopt.physio_in.spo2_override_pct = std::clamp(96.0f - active_clin_panel.visual.cyanosis_01 * 24.0f, 68.0f, 96.0f);
        }
      }
      const auto skrep = bs::anatomy::attach_skin_to_skeleton(sk, g, gt_inst, skopt);
      if (g.age_years >= 62.0 || g.ecm.elastin_factor < 0.85) {
        // Phase G1 Physical XPBD Thin-Shell Cutaneous Draping & 4x Subdivision for geriatric/elastotic studio renders!
        // Always simulate in standing vertical gravity {0, -1, 0} BEFORE skeletal posing; post-pose tilted gravity
        // (leaning forward, seated thigh contact, supine splay, overhead arms) is handled cleanly by
        // `apply_geriatric_gravity_ptosis_pose_deform` AFTER skinning.
        bs::anatomy::SkinThinShellOptions ts_opt{};
        ts_opt.subdivide_4x = (g.age_years >= 74.0);
        ts_opt.substeps = (g.age_years >= 74.0) ? 16 : 12;
        ts_opt.gravity_dir = {0.0f, -1.0f, 0.0f};
        ts_opt.max_drape_displacement_mm = 22.0f;
        const auto ts_rep = bs::anatomy::simulate_skin_thin_shell_xpbd(sk, g, ts_opt);
        if (ts_rep.executed) {
          std::printf("[bs_studio_render] Phase G1 XPBD Thin-Shell Skin Draping (age=%.0fy, 4x=%d): tris=%zu, max=%.1fmm, asym=%.2fmm, sc=%zu\n",
                      g.age_years, static_cast<int>(ts_rep.subdivided), ts_rep.total_triangles,
                      ts_rep.max_drape_mm, ts_rep.lr_asymmetry_mm, ts_rep.self_collisions_resolved);
        }
      }
      active_skp = skrep.physio;
      active_skin_uniforms = skrep.physio.shader;
      if (has_clinical_disease) {
        const auto& vis = active_clin_panel.visual;
        active_skin_uniforms.pigment[3] = std::max(active_skin_uniforms.pigment[3], vis.jaundice_icterus_01);
        active_skin_uniforms.surface[2] = std::max(active_skin_uniforms.surface[2], vis.cyanosis_01);
        if (vis.pallor_anemia_01 > 0.05f) {
          active_skin_uniforms.pigment[2] = std::max(0.10f, active_skin_uniforms.pigment[2] * (1.0f - 0.62f * vis.pallor_anemia_01));
        }
      }
      std::printf("[bs_studio_render] Attached Phase 6B biological skin (%s, preset='%.*s', Fitz=%u, ITA=%.1f deg, mel=%.3f, freck=%.2f, jaund=%.2f, cyano=%.2f, BSA=%.2fm2): %zu tris\n",
                  skin_mode.c_str(), static_cast<int>(gt_inst.preset_id.size()), gt_inst.preset_id.data(),
                  static_cast<unsigned>(skrep.physio.genotype_pheno.fitzpatrick_type),
                  skrep.physio.genotype_pheno.ita_deg,
                  skrep.physio.shader.pigment[0], skrep.physio.shader.surface[0],
                  skrep.physio.shader.pigment[3], skrep.physio.shader.surface[2],
                  skrep.physio.body_surface_area_m2, skrep.total_triangles_added);
    } else {
      active_skp = bs::physiology::evaluate_skin_physiology(g, gt_inst, nullptr, skin_phys_in);
      active_skin_uniforms = active_skp.shader;
    }
}

void eval_head(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& yaw_deg = ctx.opts.yaw_deg; auto& pitch_deg = ctx.opts.pitch_deg; auto& xray_mode = ctx.opts.xray_mode;
  auto& heart_only = ctx.opts.heart_only; auto& skin_mode = ctx.opts.skin_mode;
  auto& face_mode = ctx.opts.face_mode; auto& hair_mode = ctx.opts.hair_mode;
  auto& hairstyle_slug = ctx.opts.hairstyle_slug; auto& beard_override_01 = ctx.opts.beard_override_01;
  auto& hair_phys = ctx.opts.hair_phys; auto& include_vellus = ctx.opts.include_vellus;
  auto& extremities_mode = ctx.opts.extremities_mode; auto& outfit_mode = ctx.opts.outfit_mode;
  auto& expression_name = ctx.opts.expression_name; auto& gaze_yaw_deg = ctx.opts.gaze_yaw_deg;
  auto& gaze_pitch_deg = ctx.opts.gaze_pitch_deg; auto& gaze_camera = ctx.opts.gaze_camera;
  auto& include_oral = ctx.opts.include_oral; auto& tongue_preset = ctx.opts.tongue_preset;
  auto& tongue_cutaway = ctx.opts.tongue_cutaway; auto& oral_only = ctx.opts.oral_only;
  auto& tongue_clin = ctx.opts.tongue_clin; auto& tear_preset = ctx.opts.tear_preset;
  auto& tear_intensity_01 = ctx.opts.tear_intensity_01; auto& tear_time_s = ctx.opts.tear_time_s;
  auto& lacrimal_anatomy = ctx.opts.lacrimal_anatomy; auto& ear_preset = ctx.opts.ear_preset;
  auto& ear_flare_deg = ctx.opts.ear_flare_deg; auto& ear_lobe_attach = ctx.opts.ear_lobe_attach;
  auto& ear_darwin_01 = ctx.opts.ear_darwin_01; auto& ear_franks_01 = ctx.opts.ear_franks_01;
  auto& ear_anatomy = ctx.opts.ear_anatomy; auto& nasal_preset = ctx.opts.nasal_preset;
  auto& nasal_hump = ctx.opts.nasal_hump; auto& nasal_width = ctx.opts.nasal_width;
  auto& nasal_tip_rot = ctx.opts.nasal_tip_rot; auto& nasal_deviation_mm = ctx.opts.nasal_deviation_mm;
  auto& nasal_cycle_01 = ctx.opts.nasal_cycle_01; auto& nasal_rhinitis_01 = ctx.opts.nasal_rhinitis_01;
  auto& nasal_anatomy = ctx.opts.nasal_anatomy; auto& nasal_sagittal = ctx.opts.nasal_sagittal;
  auto& larynx_anatomy = ctx.opts.larynx_anatomy; auto& larynx_only = ctx.opts.larynx_only;
  auto& larynx_laryngoscopy = ctx.opts.larynx_laryngoscopy; auto& larynx_sagittal = ctx.opts.larynx_sagittal;
  auto& larynx_state = ctx.opts.larynx_state; auto& larynx_pathology = ctx.opts.larynx_pathology;
  auto& blink_01 = ctx.opts.blink_01; auto& pupil_in = ctx.opts.pupil_in;
  auto& pupil_explicit = ctx.opts.pupil_explicit; auto& has_skin_map_params = ctx.opts.has_skin_map_params;
  auto& disable_skin_maps = ctx.opts.disable_skin_maps; auto& skin_map_res = ctx.opts.skin_map_res;
  auto& pose_name = ctx.opts.pose_name; auto& active_oral_uniforms = ctx.assets.active_oral_uniforms;
  auto& active_skin_uniforms = ctx.assets.active_skin_uniforms;
  auto& active_face_uniforms = ctx.assets.active_face_uniforms;
  auto& active_hair_uniforms = ctx.assets.active_hair_uniforms;
  auto& active_cloth_uniforms = ctx.assets.active_cloth_uniforms;
  auto& active_skin_map_params = ctx.assets.active_skin_map_params; auto& g = ctx.g; auto& gt_inst = ctx.gt_inst;
  auto& active_clin_panel = ctx.active_clin_panel; auto& has_clinical_disease = ctx.has_clinical_disease;
  auto& active_skp = ctx.active_skp; auto& opaque_living_skin_strip = ctx.opaque_living_skin_strip;
  auto& mouth_open_live_strip = ctx.mouth_open_live_strip;

    const bool want_face = (face_mode == "full" || face_mode == "head" || face_mode == "eyes" ||
                            (face_mode == "auto" && skin_mode == "full"));
    if (want_face) {
      bs::anatomy::FaceHeadBuildOptions fopt{};
      fopt.include_head_skin = (face_mode != "eyes");
      fopt.include_gullstrand_eyes = (face_mode != "head");
      fopt.include_oral_cavity = (include_oral && fopt.include_head_skin);
      if (has_clinical_disease) {
        fopt.graves_exophthalmos_01 = active_clin_panel.visual.graves_exophthalmos_01;
        fopt.cushing_moon_face_01 = active_clin_panel.visual.cushing_habitus_01;
        fopt.parkinson_hypomimia_01 = active_clin_panel.visual.parkinson_facies_01;
      }
      // On opaque living full-skin portraits (Head & Jaw stripped), disable raw CT bone inflation so delicate
      // BFAC0001 cheekbones, chins, temples & sealed lips stay 100% distortion-free!
      fopt.enforce_bone_clearance = !(skin_mode == "full" && fopt.include_head_skin && !lacrimal_anatomy && !nasal_anatomy && !ear_anatomy);
      // Stage 4.11 SOTA Physiological Pupillometry & Wyatt (2000) Elastic Iris Biomechanics!
      bs::physiology::PupilDynamicsInput p_in = pupil_in;
      if (!pupil_explicit) {
        // Couple physiological Watson & Yellott (2012) pupil reflex to actual scene ambient luminance!
        // Bright north-facing hospital daylight window (~115 cd/m2) -> ~3.3 mm photopic pupil (`pupil/iris ~ 0.305`,
        // matching `iris_2k.jpg` 1:1!); sunlit outdoor courtyard (~450 cd/m2) -> ~2.9 mm photopic pupil!
        if (ctx.opts.pt_env == "clinic_hannah" || ctx.opts.pt_hdri == "clinic") {
          // Overcast European infirmary room (~48 cd/m2) -> authentic ~3.7 mm photopic pupil matching `iris_2k.jpg` 1:1!
          p_in.ambient_luminance_cd_m2 = 48.0f;
          p_in.override_luminance = true;
        } else if (ctx.opts.pt_env == "skatepark_kira" || ctx.opts.pt_env == "skatepark" ||
                   ctx.opts.pt_hdri == "skatepark" || ctx.opts.pt_hdri == "kira") {
          // Bright open summer skatepark sun (~1200 cd/m2) -> crisp ~2.5 mm photopic pupil matching Kira 8K iris!
          p_in.ambient_luminance_cd_m2 = 1200.0f;
          p_in.override_luminance = true;
        } else if (ctx.opts.pt_env == "courtyard_lukas" || ctx.opts.pt_hdri == "courtyard") {
          p_in.ambient_luminance_cd_m2 = 450.0f;
          p_in.override_luminance = true;
        }
      }
      if (!pupil_explicit && !tear_preset.empty()) {
        if (tear_preset == "emotional" || tear_preset == "crying") p_in.sympathetic_arousal_01 = std::max(p_in.sympathetic_arousal_01, 0.35f);
        else if (tear_preset == "sobbing" || tear_preset == "weeping") p_in.sympathetic_arousal_01 = std::max(p_in.sympathetic_arousal_01, 0.55f);
      }
      const auto p_dyn = bs::physiology::evaluate_pupil_iris_dynamics(g, p_in);
      fopt.pupil_dilation_01 = p_dyn.left.relative_radius_01;
      fopt.pupil_dilation_r_01 = p_dyn.right.relative_radius_01;
      fopt.pupil_furrow_relief_01 = p_dyn.shader_pupil_state[2];
      fopt.pupil_fundus_reflex_01 = p_dyn.shader_pupil_state[3];
      // Stage 4.13 SOTA External Ear (Auricle / Pinna) Genetic & Clinical Biodiversity!
      if (!ear_preset.empty()) {
        (void)bs::anatomy::parse_auricle_biodiversity_preset(ear_preset, fopt.auricle.preset);
      }
      fopt.auricle.include_elastic_cartilage = ear_anatomy;
      if (ear_flare_deg >= 0.0f || ear_lobe_attach >= 0.0f || ear_darwin_01 >= 0.0f || ear_franks_01 >= 0.0f) {
        fopt.auricle.params_override = bs::anatomy::evaluate_auricle_biodiversity(g, gt_inst, fopt.auricle.preset);
        if (ear_flare_deg >= 0.0f) fopt.auricle.params_override.protrusion_angle_deg = ear_flare_deg;
        if (ear_lobe_attach >= 0.0f) fopt.auricle.params_override.earlobe_attachment_01 = ear_lobe_attach;
        if (ear_darwin_01 >= 0.0f) {
          fopt.auricle.params_override.darwin_tubercle_l_01 = ear_darwin_01;
          fopt.auricle.params_override.darwin_tubercle_r_01 = ear_darwin_01;
        }
        if (ear_franks_01 >= 0.0f) fopt.auricle.params_override.franks_sign_crease_01 = ear_franks_01;
        fopt.auricle.override_params = true;
      }
      // Stage 4.14 SOTA Nasal Cavity, Cartilages, Turbinates, Sinuses, Vibrissae & 14-Axis GWAS Biodiversity!
      if (!nasal_preset.empty()) {
        (void)bs::anatomy::parse_nasal_biodiversity_preset(nasal_preset, fopt.nasal.preset);
      }
      fopt.nasal.include_hyaline_cartilages = nasal_anatomy;
      fopt.nasal.include_mucosa_turbinates = nasal_anatomy;
      fopt.nasal.include_paranasal_sinuses = nasal_anatomy;
      fopt.nasal.sagittal_cutaway_mode = nasal_sagittal;
      if (!tear_preset.empty() && (tear_preset == "emotional" || tear_preset == "sobbing" || tear_preset == "crying")) {
        fopt.nasal.crying_tear_intensity_01 = (tear_intensity_01 >= 0.0f) ? tear_intensity_01 : 0.78f;
      }
      if (nasal_hump > -50.0f || nasal_width > -50.0f || nasal_tip_rot > -50.0f ||
          nasal_deviation_mm > -50.0f || nasal_cycle_01 >= 0.0f || nasal_rhinitis_01 >= 0.0f) {
        fopt.nasal.params_override = bs::anatomy::evaluate_nasal_biodiversity(
            g, gt_inst, fopt.nasal.preset, nullptr, fopt.nasal.crying_tear_intensity_01);
        if (nasal_hump > -50.0f) fopt.nasal.params_override.dorsal_profile = nasal_hump;
        if (nasal_width > -50.0f) fopt.nasal.params_override.alar_width = nasal_width;
        if (nasal_tip_rot > -50.0f) fopt.nasal.params_override.tip_rotation_deg = nasal_tip_rot;
        if (nasal_deviation_mm > -50.0f) fopt.nasal.params_override.septal_deviation_mm = nasal_deviation_mm;
        if (nasal_cycle_01 >= 0.0f) fopt.nasal.params_override.nasal_cycle_phase_01 = nasal_cycle_01;
        if (nasal_rhinitis_01 >= 0.0f) fopt.nasal.params_override.rhinitis_congestion_01 = nasal_rhinitis_01;
        fopt.nasal.override_params = true;
      }
      if (p_dyn.left.lid_ptosis_01 > 0.01f || p_dyn.right.lid_ptosis_01 > 0.01f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.blink_l = std::max(fopt.facs.blink_l, p_dyn.left.lid_ptosis_01);
        fopt.facs.blink_r = std::max(fopt.facs.blink_r, p_dyn.right.lid_ptosis_01);
      }
      if (!expression_name.empty()) {
        bs::anatomy::FacialExpressionFacs exf{};
        if (bs::anatomy::parse_facial_expression_preset(expression_name, exf)) {
          fopt.facs = exf;
          fopt.override_facs = true;
        }
      }
      float eff_gaze_yaw = gaze_yaw_deg;
      float eff_gaze_pitch = gaze_pitch_deg;
      if (gaze_camera) {
        float pose_head_yaw = 0.0f, pose_head_pitch = 0.0f;
        if (!pose_name.empty()) {
          std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe_tmp{};
          std::array<float, 3> pr_tmp{};
          if (bs::physics::fill_named_body_pose(pose_name, pe_tmp, pr_tmp)) {
            pose_head_yaw = pr_tmp[1] + pe_tmp[1][1] + pe_tmp[2][1] + pe_tmp[3][1] + pe_tmp[4][1];
            pose_head_pitch = -(pr_tmp[0] + pe_tmp[1][0] + pe_tmp[2][0] + pe_tmp[3][0] + pe_tmp[4][0]);
          }
        }
        eff_gaze_yaw = std::clamp(yaw_deg - pose_head_yaw, -22.0f, 22.0f);
        // Compute damped 3D camera elevation angle from live eye level (~0.686 norm units above body midpoint)
        // so full-body shots make natural eye contact without extreme downward globe roll, paired with
        // physiological levator-palpebrae lid-eye co-innervation (eliminating upper-sclera lid-lag stare!).
        const float cam_eye_y_norm = ctx.opts.cam_y_off + std::sin(pitch_deg * kDeg2Rad) * ctx.opts.dist;
        const float cam_horiz_norm = std::max(0.25f, std::cos(pitch_deg * kDeg2Rad) * ctx.opts.dist);
        const float cam_elev_deg = std::atan2(cam_eye_y_norm - 0.686f, cam_horiz_norm) * (180.0f / kPi);
        eff_gaze_pitch = std::clamp(0.55f * cam_elev_deg - pose_head_pitch, -7.5f, 7.5f);
      }
      if (gaze_camera || std::fabs(eff_gaze_yaw) > 0.01f || std::fabs(eff_gaze_pitch) > 0.01f || blink_01 > 0.01f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.gaze_yaw_deg = eff_gaze_yaw;
        fopt.facs.gaze_pitch_deg = eff_gaze_pitch;
        if (gaze_camera) {
          fopt.facs.vergence_dist_m = std::clamp(ctx.opts.dist, 0.35f, 6.0f);
        }
        const float gaze_lid_follow = (eff_gaze_pitch < -0.5f)
                                          ? (std::clamp(-eff_gaze_pitch / 16.0f, 0.0f, 1.0f) * 0.34f)
                                          : 0.0f;
        const float eff_blink = std::max(blink_01, gaze_lid_follow);
        fopt.facs.blink_l = std::max(fopt.facs.blink_l, eff_blink);
        fopt.facs.blink_r = std::max(fopt.facs.blink_r, eff_blink);
      }
      bs::anatomy::TongueArticulationParams t_art{};
      const bool has_tongue_preset = (!tongue_preset.empty() && tongue_preset != "off" &&
                                      bs::anatomy::parse_tongue_articulation_preset(tongue_preset, t_art));
      if (has_tongue_preset && t_art.jaw_open_01 > 0.05f) {
        if (!fopt.override_facs) {
          bs::CharacterGenotypePreset cp{};
          if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp)) {
            (void)bs::anatomy::make_character_facial_identity(cp, &fopt.facs);
          }
          fopt.override_facs = true;
        }
        fopt.facs.au26_jaw_drop = std::max(fopt.facs.au26_jaw_drop, t_art.jaw_open_01);
        fopt.facs.au25_lips_part = std::max(fopt.facs.au25_lips_part, t_art.jaw_open_01 * 0.94f);
      }
      const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, g, gt_inst, fopt);
      // Note: geriatric craniofacial & anterior cervical aging is already applied smoothly inside
      // `face_geriatric_90y.h` during `attach_face_head_to_skeleton`; do not double-stack legacy sculpt.
      active_face_uniforms = frep.shader;
      // Resolve effective resting/overridden mouth-opening FACS so open Duchenne smiles (e.g. Kira!)
      // ALWAYS seat `UpperDentition16`/`LowerDentition16` cleanly behind live BFAC0001 lips & keep teeth visible!
      bs::anatomy::FacialExpressionFacs eff_facs_oral = fopt.facs;
      if (!fopt.override_facs) {
        bs::CharacterGenotypePreset cp_o{};
        if (bs::parse_character_genotype_preset(gt_inst.preset_id, cp_o)) {
          (void)bs::anatomy::make_character_facial_identity(cp_o, &eff_facs_oral);
        }
      }
      const bool smile_open_mouth = (eff_facs_oral.au25_lips_part > 0.16f || eff_facs_oral.au26_jaw_drop > 0.08f);
      // Attach Stage 4.9 SOTA Anatomical Tongue, Muscular Hydrostat & Oral Cavity (replaces basic oral layer!)
      if (include_oral && (has_tongue_preset || fopt.include_oral_cavity || smile_open_mouth)) {
        bs::anatomy::OralTongueBuildOptions oopt{};
        oopt.sagittal_cutaway_mode = tongue_cutaway;
        oopt.articulation = t_art;
        oopt.clinical = tongue_clin;
        oopt.include_intrinsic_muscles = (tongue_cutaway || oral_only);
        oopt.include_extrinsic_muscles = (tongue_cutaway || oral_only);
        oopt.has_live_mouth_ref = frep.used_face_atlas;
        oopt.mouth_ctr_ref = frep.live_landmarks.mouth_ctr;
        const float au26 = eff_facs_oral.au26_jaw_drop;
        oopt.jaw_rot_rad_ref = std::clamp(au26, 0.0f, 1.0f) * (15.5f * kDeg2Rad);
        if (frep.used_face_atlas && (has_tongue_preset || smile_open_mouth)) {
          const float h_sc_tmj = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
          // Anchor TMJ pivot strictly relative to live BFAC0001 mouth_ctr (NOT shifted raw CT Jaw!)
          oopt.tmj_pivot_ref = {
              frep.live_landmarks.mouth_ctr[0],
              frep.live_landmarks.mouth_ctr[1] + 0.044f * h_sc_tmj,
              frep.live_landmarks.mouth_ctr[2] - 0.088f * h_sc_tmj,
          };
        }
        // Align CT dentition arches cleanly behind live BFAC0001 lips BEFORE jaw opening so living open-mouth
        // smiles (Kira!) and tongue views show perfectly seated natural pearly incisors with zero clipping!
        if (frep.used_face_atlas && (has_tongue_preset || smile_open_mouth)) {
          float t_min_y = 1e9f, t_max_y = -1e9f, t_max_z = -1e9f, t_cx = 0.0f;
          size_t t_cnt = 0u;
          for (const auto& pt : sk.parts) {
            if (pt.name != "UpperDentition16" && pt.name != "LowerDentition16") continue;
            for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
              t_cx += pt.positions[i];
              t_min_y = std::min(t_min_y, pt.positions[i + 1u]);
              t_max_y = std::max(t_max_y, pt.positions[i + 1u]);
              t_max_z = std::max(t_max_z, pt.positions[i + 2u]);
              ++t_cnt;
            }
          }
          if (t_cnt > 20u) {
            const float h_sc = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
            const float dx_t = frep.live_landmarks.mouth_ctr[0] - (t_cx / static_cast<float>(t_cnt));
            // Seat upper incisal edge cleanly inside live BFAC0001 curved stomion opening (`mouth_ctr.y - 5.4 mm`)
            // so 7.5 mm of gleaming upper central/lateral incisors & canines show clearly in Kira's Duchenne smile!
            const float dy_smile = (smile_open_mouth && !has_tongue_preset) ? (-0.0046f * h_sc) : (-0.0050f * h_sc);
            const float dy_t = (frep.live_landmarks.mouth_ctr[1] + dy_smile) - 0.5f * (t_min_y + t_max_y);
            const float dz_t = (frep.live_landmarks.mouth_ctr[2] - 0.0058f * h_sc) - t_max_z;
            for (auto& pt : sk.parts) {
              if (pt.name != "UpperDentition16" && pt.name != "LowerDentition16") continue;
              for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
                pt.positions[i] += dx_t;
                pt.positions[i + 1u] += dy_t;
                pt.positions[i + 2u] += dz_t;
              }
            }
          }
        }
        const auto orep = bs::anatomy::attach_oral_tongue_to_skeleton(sk, g, oopt);
        active_oral_uniforms = orep.shader;
        // Synchronously open live mandible (`Jaw`) & `LowerDentition16` around TMJ pivot when jaw_open_01 > 0!
        if (oopt.jaw_rot_rad_ref > 1e-4f) {
          const float pv_y = orep.landmarks.tmj_pivot[1], pv_z = orep.landmarks.tmj_pivot[2];
          const float cj = std::cos(oopt.jaw_rot_rad_ref), sj = std::sin(oopt.jaw_rot_rad_ref);
          for (auto& pt : sk.parts) {
            if (pt.name != "Jaw" && pt.name != "LowerDentition16") continue;
            for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
              const float dy = pt.positions[i + 1u] - pv_y;
              const float dz = pt.positions[i + 2u] - pv_z;
              pt.positions[i + 1u] = pv_y + dy * cj - dz * sj;
              pt.positions[i + 2u] = pv_z + dy * sj + dz * cj;
            }
            for (size_t i = 0; i + 2u < pt.normals.size(); i += 3u) {
              const float ny = pt.normals[i + 1u], nz = pt.normals[i + 2u];
              pt.normals[i + 1u] = ny * cj - nz * sj;
              pt.normals[i + 2u] = ny * sj + nz * cj;
            }
          }
        }
        std::printf("[bs_studio_render] Attached Stage 4.9 SOTA Tongue & Oral Cavity (preset='%s', vol=%.1fcm3, vall=%zu, fungi=%zu, mus=%zu): %zu layers, %zu tris\n",
                    tongue_preset.empty() ? "rest" : tongue_preset.c_str(),
                    orep.tongue_volume_cm3, orep.papillae_vallatae_count,
                    orep.papillae_fungiformes_count, orep.muscles_built,
                    orep.layers_built, orep.total_triangles_added);
      }
      if (!disable_skin_maps) {
        // Synthesize up to 2048px optical iris/sclera atlas at 4K skin resolution (16x eye pixel density for 2K/8K macro!)
        const int eye_map_res = std::clamp(skin_map_res / 2, 512, 2048);
        active_skin_map_params = bs::render::build_procedural_skin_map_params(
            g, gt_inst, active_skp, frep, skin_map_res, eye_map_res);
        if (beard_override_01 >= 0.0f) active_skin_map_params.beard_shadow_01 = beard_override_01;
        if (has_clinical_disease) {
          const auto& vis = active_clin_panel.visual;
          active_skin_map_params.jaundice_01 = std::max(active_skin_map_params.jaundice_01, vis.jaundice_icterus_01);
          active_skin_map_params.sle_malar_rash_01 = vis.sle_malar_rash_01;
          active_skin_map_params.cushing_plethora_01 = vis.cushing_habitus_01;
          active_skin_map_params.addison_bronze_01 = vis.addison_hyperpigment_01;
          active_skin_map_params.pallor_anemia_01 = vis.pallor_anemia_01;
          active_skin_map_params.psoriasis_01 = vis.psoriasis_plaque_01;
        }
        has_skin_map_params = true;
      }
      std::printf("[bs_studio_render] Attached Stage 2 Head/Face & Gullstrand Eyes (%s, expr='%s', iris=[%.2f,%.2f,%.2f], pupil=%.2f): %zu layers, %zu tris\n",
                  face_mode.c_str(), expression_name.empty() ? "resting" : expression_name.c_str(),
                  frep.shader.iris_color[0], frep.shader.iris_color[1], frep.shader.iris_color[2],
                  frep.shader.iris_params[0], frep.layers_built, frep.total_triangles_added);

      // Attach Stage 4.10 SOTA Lacrimal Apparatus & Physical Refractive Tears (welling lake, geodesic cheek trails & droplets!)
      if (!tear_preset.empty() || lacrimal_anatomy) {
        bs::anatomy::LacrimalBuildOptions lopt{};
        if (!tear_preset.empty()) (void)bs::anatomy::parse_tear_trigger_preset(tear_preset, lopt.trigger);
        lopt.intensity_01 = tear_intensity_01;
        lopt.tear_time_s = tear_time_s;
        lopt.include_anatomy_glands = lacrimal_anatomy;
        lopt.include_dynamic_tears = (!tear_preset.empty());
        lopt.has_live_face_landmarks = frep.used_face_atlas;
        lopt.live_face_landmarks = frep.live_landmarks;
        const auto lrep = bs::anatomy::attach_lacrimal_tears_to_skeleton(sk, g, lopt);
        // Couple crying vascular flush & tear-lake wetness seamlessly into face/skin PBR uniforms!
        active_skin_uniforms.flags[2] = std::max(active_skin_uniforms.flags[2], lrep.physio.periorbital_flush_01 * 0.52f);
        active_face_uniforms.iris_params[3] = std::clamp(
            0.30f + 0.70f * std::max(lrep.physio.welling_01, (lopt.trigger == bs::anatomy::TearTriggerKind::DryEyeSicca) ? 0.05f : 0.75f),
            0.05f, 1.0f);
        std::printf("[bs_studio_render] Attached Stage 4.10 SOTA Lacrimal/Tears (trigger='%s', flow=%.1fuL/m, men=%.2fmm, trails=%zu, drops=%zu, gap=%.2fmm): %zu layers, %zu tris\n",
                    tear_preset.empty() ? "anatomy" : tear_preset.c_str(),
                    lrep.physio.secretion_ul_per_min, lrep.physio.meniscus_height_mm,
                    lrep.trails_emitted, lrep.droplets_emitted, lrep.max_skin_gap_mm,
                    lrep.layers_built, lrep.total_triangles_added);
        // On isolated skeletal lacrimal anatomy renders (no head skin), open a clean surgical window on the right
        // anterior maxilla so BOTH intact left orbital gland/canaliculi AND full right 18 mm NLD are 100% visible!
        if (lacrimal_anatomy && !fopt.include_head_skin) {
          const float h_sc = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
          const float ey = 0.5f * (frep.live_landmarks.eye_l[1] + frep.live_landmarks.eye_r[1]);
          const float ez = 0.5f * (frep.live_landmarks.eye_l[2] + frep.live_landmarks.eye_r[2]);
          for (auto& pt : sk.parts) {
            if (pt.name != "Head") continue;
            std::vector<uint32_t> keep;
            keep.reserve(pt.indices.size());
            for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
              const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
              const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
              const float yc = (pt.positions[a * 3u + 1u] + pt.positions[b * 3u + 1u] + pt.positions[c * 3u + 1u]) / 3.0f;
              const float zc = (pt.positions[a * 3u + 2u] + pt.positions[b * 3u + 2u] + pt.positions[c * 3u + 2u]) / 3.0f;
              const bool in_nld_window = (xc < -0.005f * h_sc && xc > -0.044f * h_sc &&
                                          yc < ey - 0.003f * h_sc && yc > ey - 0.044f * h_sc &&
                                          zc > ez - 0.012f * h_sc);
              if (in_nld_window) continue;
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
            pt.indices.swap(keep);
          }
        }
      }

      const bool want_hair = (hair_mode == "full" || hair_mode == "scalp" || hair_mode == "brows" ||
                              (hair_mode == "auto" && fopt.include_head_skin));
      if (want_hair) {
        bs::anatomy::HairBuildOptions hopt{};
        hopt.include_scalp = (hair_mode != "brows");
        hopt.include_eyebrows = true;
        hopt.include_eyelashes = true;
        hopt.include_beard = (hair_mode != "brows");
        hopt.include_vellus_peach_fuzz = include_vellus && fopt.include_head_skin;
        hopt.include_body_pubic_hair = (outfit_mode == "none" || outfit_mode == "off");
        hopt.beard_override_01 = beard_override_01;
        hopt.physics = hair_phys;
        // Automatically rotate world gravity into head-local rest frame when a tilted body pose is active!
        if (!pose_name.empty()) {
          std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe_h{};
          std::array<float, 3> pr_h{};
          if (bs::physics::fill_named_body_pose(pose_name, pe_h, pr_h)) {
            const float head_pitch = (pr_h[0] + pe_h[1][0] + pe_h[2][0] + pe_h[3][0] + pe_h[4][0]) * kDeg2Rad;
            const float head_roll  = (pr_h[2] + pe_h[1][2] + pe_h[2][2] + pe_h[3][2] + pe_h[4][2]) * kDeg2Rad;
            // Inverse rotate world (0, -9.81, 0) into head rest space so hair drapes naturally with gravity!
            hopt.physics.gravity_mps2 = {
                -9.81f * std::sin(head_roll),
                -9.81f * std::cos(head_roll) * std::cos(head_pitch),
                 9.81f * std::sin(head_pitch),
            };
          }
        }
        if (!hairstyle_slug.empty()) {
          bs::anatomy::HairStylePreset hsp{};
          if (bs::anatomy::parse_hairstyle_preset(hairstyle_slug, hsp)) hopt.style = hsp;
        }
        // Apply optional granular AppearanceControlsSpec overrides (`--appearance-json` / `--appearance key=val`)
        const bool has_app_ov = !ctx.opts.appearance_json_path.empty() || !ctx.opts.appearance_kvs.empty();
        bs::anatomy::BodyHairGeometryParams custom_body_hair{};
        if (has_app_ov) {
          bs::AppearanceControlsSpec app_spec = bs::make_default_appearance_controls(g, gt_inst);
          if (!ctx.opts.appearance_json_path.empty()) {
            std::ifstream jf(ctx.opts.appearance_json_path);
            if (jf) {
              const std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
              (void)bs::parse_appearance_controls_json(jtxt, app_spec);
            }
          }
          for (const auto& kv : ctx.opts.appearance_kvs) (void)bs::apply_appearance_cli_arg(app_spec, kv);
          bs::enforce_edition_appearance_controls(app_spec);
          const auto gp_ov = bs::evaluate_human_genotype(gt_inst);
          custom_body_hair = bs::anatomy::make_default_body_hair_params(g, gt_inst, gp_ov);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          custom_body_hair.pubic.shape = static_cast<bs::anatomy::PubicHairShapePreset>(app_spec.pubic_hair.shape_preset);
          custom_body_hair.pubic.density_01 = app_spec.pubic_hair.density_01;
          custom_body_hair.pubic.abundance_01 = app_spec.pubic_hair.abundance_01;
          custom_body_hair.pubic.coarseness_um = app_spec.pubic_hair.coarseness_um;
          custom_body_hair.pubic.curl_tightness_01 = app_spec.pubic_hair.curl_tightness_01;
          custom_body_hair.pubic.length_mm = app_spec.pubic_hair.length_mm;
          custom_body_hair.pubic.superior_extent_01 = app_spec.pubic_hair.superior_extent_01;
          custom_body_hair.pubic.lateral_width_01 = app_spec.pubic_hair.lateral_width_01;
          custom_body_hair.pubic.labial_inferior_extent_01 = app_spec.pubic_hair.labial_inferior_extent_01;
          custom_body_hair.pubic.center_offset_x_mm = app_spec.pubic_hair.center_offset_x_mm;
          custom_body_hair.pubic.vertical_offset_mm = app_spec.pubic_hair.vertical_offset_mm;
          custom_body_hair.pubic.graying_01 = bs::resolve_pubic_hair_graying_01(app_spec.pubic_hair, gt_inst);
          custom_body_hair.pubic.graying_override = (app_spec.pubic_hair.graying_01 >= 0.0f);
          custom_body_hair.pubic.melanin_shift = app_spec.pubic_hair.melanin_shift;
          custom_body_hair.pubic.custom_mask = app_spec.pubic_hair.custom_mask;
          custom_body_hair.pubic.custom_mask_active = app_spec.pubic_hair.custom_mask_active;
          custom_body_hair.pubic.auto_age_senescence = false;
#endif
          custom_body_hair.axillary.density_01 = app_spec.body_hair.axillary.density_01 * (1.0f - app_spec.body_hair.axillary.shaved_01);
          custom_body_hair.axillary.length_mm = bs::resolve_effective_axillary_length_mm(app_spec.body_hair.axillary);
          custom_body_hair.axillary.coarseness_um = app_spec.body_hair.axillary.coarseness_um;
          custom_body_hair.forearms_hands.density_01 = app_spec.body_hair.forearms_hands.density_01;
          custom_body_hair.forearms_hands.length_mm = app_spec.body_hair.forearms_hands.length_mm;
          custom_body_hair.forearms_hands.coarseness_um = app_spec.body_hair.forearms_hands.coarseness_um;
          custom_body_hair.lower_legs_thighs.density_01 = app_spec.body_hair.lower_legs_thighs.density_01;
          custom_body_hair.lower_legs_thighs.length_mm = app_spec.body_hair.lower_legs_thighs.length_mm;
          custom_body_hair.lower_legs_thighs.coarseness_um = app_spec.body_hair.lower_legs_thighs.coarseness_um;
          custom_body_hair.chest_abdomen.density_01 = app_spec.body_hair.chest_abdomen.density_01;
          custom_body_hair.chest_abdomen.length_mm = app_spec.body_hair.chest_abdomen.length_mm;
          custom_body_hair.chest_abdomen.coarseness_um = app_spec.body_hair.chest_abdomen.coarseness_um;
          custom_body_hair.back_lumbar.density_01 = app_spec.body_hair.back_lumbar.density_01;
          custom_body_hair.back_lumbar.length_mm = app_spec.body_hair.back_lumbar.length_mm;
          custom_body_hair.back_lumbar.coarseness_um = app_spec.body_hair.back_lumbar.coarseness_um;
          custom_body_hair.eyebrows.density_scale = std::clamp(app_spec.body_hair.eyebrows.density_01 / 0.72f, 0.0f, 2.0f);
          custom_body_hair.eyebrows.thickness_scale = std::clamp(0.40f + 1.20f * app_spec.body_hair.eyebrows.thickness_01, 0.35f, 2.0f);
          custom_body_hair.eyebrows.arch_height_bias = (app_spec.body_hair.eyebrows.arch_height_01 - 0.50f) * 2.0f;
          custom_body_hair.eyebrows.tail_extent_01 = app_spec.body_hair.eyebrows.tail_length_01;
          custom_body_hair.eyelashes.density_scale = std::clamp(app_spec.body_hair.eyelashes.density_01 / 0.72f, 0.0f, 2.0f);
          custom_body_hair.eyelashes.length_scale = std::clamp(app_spec.body_hair.eyelashes.upper_length_mm / 9.5f, 0.35f, 2.0f);
          custom_body_hair.eyelashes.curl_scale = std::clamp(0.35f + 1.18f * app_spec.body_hair.eyelashes.curl_01, 0.25f, 2.0f);
          custom_body_hair.vellus.facial_density_scale = std::clamp(app_spec.body_hair.facial_vellus_01 / 0.35f, 0.0f, 2.0f);
        }
        bs::anatomy::ScopedBodyHairParamsOverride bh_guard(has_app_ov ? &custom_body_hair : nullptr);
        const auto hrep = bs::anatomy::attach_hair_to_skeleton(sk, g, gt_inst, hopt);
        active_hair_uniforms = hrep.shader;
        std::printf("[bs_studio_render] Attached Stage 3/4.12 Physical Hair (%s, style=%u, scalp=%zu, brow=%zu, lash=%zu, beard=%zu, vellus=%zu, xpbd=%zu, strain=%.2f%%): %zu tris\n",
                    hair_mode.c_str(), static_cast<unsigned>(hrep.resolved_style),
                    hrep.scalp_strands, hrep.eyebrow_strands, hrep.eyelash_strands,
                    hrep.beard_strands, hrep.vellus_strands,
                    hrep.physics_report.strands_solved, hrep.physics_report.max_length_strain_pct,
                    hrep.total_triangles_added);
      }

      const bool want_ext = (extremities_mode == "full" || extremities_mode == "hands" || extremities_mode == "feet" ||
                             (extremities_mode == "auto" && skin_mode != "none" && skin_mode != "off"));
      if (want_ext) {
        bs::anatomy::ExtremityBuildOptions eopt{};
        eopt.include_hands = (extremities_mode != "feet");
        eopt.include_feet = (extremities_mode != "hands");
        if (has_clinical_disease) eopt.digital_clubbing_01 = active_clin_panel.visual.digital_clubbing_01;
        const auto erep = bs::anatomy::attach_extremities_to_skeleton(sk, g, eopt);
        std::printf("[bs_studio_render] Attached Stage 4A Fleshy Extremities (%s, nails=%zu): %zu layers, %zu tris\n",
                    extremities_mode.c_str(), erep.nail_vertices, erep.layers_built, erep.total_triangles_added);
        {
          bs::anatomy::AnatomyRealismOptions ropt{};
          ropt.emit_console_report = true;
          ropt.allow_asymmetric_expression = (smile_open_mouth || !ctx.opts.expression_name.empty());
          ropt.context_label = gt_inst.preset_id.empty() ? "Subject" : gt_inst.preset_id;
          (void)bs::anatomy::audit_anatomy_realism(sk, g, ropt);
        }
        // Defer opaque full-skin internal-layer occlusion until AFTER `extract_ct_skeleton_rig` & posed kinematics!
        mouth_open_live_strip = has_tongue_preset || smile_open_mouth;
        if (!xray_mode && skin_mode == "full" && erep.layers_built > 0u &&
            !heart_only && !oral_only && !nasal_anatomy && !lacrimal_anatomy && !ear_anatomy) {
          opaque_living_skin_strip = true;
        }
      }

      if (outfit_mode != "none" && outfit_mode != "off") {
        bs::anatomy::ClothingBuildOptions copt{};
        bs::anatomy::CharacterOutfitPreset op{};
        if (bs::anatomy::parse_outfit_preset(outfit_mode, op)) copt.outfit = op;
        copt.has_live_face_landmarks = frep.used_face_atlas;
        copt.live_face_landmarks = frep.live_landmarks;
        copt.enable_cloth_xpbd = true;
        copt.subdivide_cloth_4x = false;  // `garment_draping.cpp` already performs watertight 4x subdivision before Taubin & folds!
        copt.cloth_xpbd_substeps = pose_name.empty() ? 18 : 10;
        const auto crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, g, gt_inst, copt);
        active_cloth_uniforms = crep.shader;
        ctx.active_outfit = crep.resolved_outfit;
        std::printf("[bs_studio_render] Attached Stage 4B+C1 XPBD Clothing & Props (%s, preset=%u, xpbd=%zu, disp=%.1fmm, props=%zu): %zu layers, %zu tris\n",
                    outfit_mode.c_str(), static_cast<unsigned>(crep.resolved_outfit),
                    crep.xpbd_layers_simulated, crep.xpbd_max_displacement_mm,
                    crep.prop_primitives, crep.layers_built, crep.total_triangles_added);
        (void)bs::anatomy::audit_clothing_realism(
            sk, g, gt_inst.preset_id.empty() ? outfit_mode : std::string(gt_inst.preset_id), true);
      }
    } else if (nasal_anatomy) {
      // Standalone Stage 4.14 SOTA Internal Nasal Cavity, Hyaline Cartilages, Erectile Turbinates,
      // Kiesselbach's Plexus, `Regio olfactoria` + CN I & All 4 Paranasal Sinuses on skeletal cranium!
      bs::anatomy::NasalBuildOptions nopt{};
      if (!nasal_preset.empty()) (void)bs::anatomy::parse_nasal_biodiversity_preset(nasal_preset, nopt.preset);
      nopt.include_hyaline_cartilages = true;
      nopt.include_mucosa_turbinates = true;
      nopt.include_paranasal_sinuses = true;
      nopt.include_vibrissae = false;
      nopt.sagittal_cutaway_mode = nasal_sagittal;
      auto np = bs::anatomy::evaluate_nasal_biodiversity(g, gt_inst, nopt.preset);
      if (nasal_hump > -50.0f) np.dorsal_profile = nasal_hump;
      if (nasal_width > -50.0f) np.alar_width = nasal_width;
      if (nasal_tip_rot > -50.0f) np.tip_rotation_deg = nasal_tip_rot;
      if (nasal_deviation_mm > -50.0f) np.septal_deviation_mm = nasal_deviation_mm;
      if (nasal_cycle_01 >= 0.0f) np.nasal_cycle_phase_01 = nasal_cycle_01;
      if (nasal_rhinitis_01 >= 0.0f) np.rhinitis_congestion_01 = nasal_rhinitis_01;
      bs::anatomy::FaceAtlasLandmarks empty_lm{};
      empty_lm.nose_tip = {0.0f, 0.0f, 0.0f};
      const auto nrep = bs::anatomy::attach_nasal_cavity_to_skeleton(sk, g, gt_inst, empty_lm, np, nopt);
      if (nasal_sagittal) {
        // Hemisect right half (`x < -0.001 m`) of cranium & dentition so sagittal view exposes 100% of
        // nasal septum, Kiesselbach's plexus, erectile turbinates, Regio olfactoria CN I & all 4 sinuses!
        for (auto& pt : sk.parts) {
          if (pt.name.rfind("Nasal_", 0) == 0) continue;
          std::vector<uint32_t> keep;
          keep.reserve(pt.indices.size() / 2u);
          for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
            const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
            const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
            if (xc >= -0.001f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          pt.indices.swap(keep);
        }
      }
      std::printf("[bs_studio_render] Attached Standalone Stage 4.14 SOTA Nasal Anatomy (preset='%s', cart=%zu, muco=%zu, sinu=%zu, CN1=%zu, Kiessel=%zu)\n",
                  nasal_preset.empty() ? "auto" : nasal_preset.c_str(),
                  nrep.cartilage_triangles, nrep.mucosa_turbinate_triangles, nrep.sinus_triangles,
                  nrep.olfactory_filaments_count, nrep.kiesselbach_branches_count);
    } else if (larynx_anatomy) {
      // Standalone Stage 4.16 SOTA Pharynx, Larynx, Dynamic Vocal Folds (`Plicae vocales`) & Upper Trachea!
      bs::anatomy::PharynxLarynxBuildOptions lopt{};
      (void)bs::anatomy::parse_larynx_glottic_state(larynx_state, lopt.state);
      (void)bs::anatomy::parse_larynx_pathology_preset(larynx_pathology, lopt.clinical);
      lopt.posterior_laryngoscopy_cutaway = larynx_laryngoscopy;
      lopt.sagittal_cutaway_mode = larynx_sagittal;
      if (larynx_laryngoscopy) {
        lopt.include_naso_oropharynx = false;  // Unobstructed superior endoscopic laryngoscopy view straight down onto glottis!
      }
      const auto lrep = bs::anatomy::attach_pharynx_larynx_to_skeleton(sk, g, lopt);
      if (larynx_only) {
        std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
          return part.name.rfind("Pharynx_", 0) != 0 && part.name.rfind("Larynx_", 0) != 0 && part.name != "Hyoid";
        });
      }
      std::printf("[bs_studio_render] Attached Stage 4.16 SOTA Pharynx/Larynx (state='%s', patho='%s', F0=%.0fHz, area=%.0fmm2, epi=%.0fdeg, layers=%zu)\n",
                  larynx_state.c_str(), larynx_pathology.c_str(),
                  lrep.physio.fundamental_freq_hz, lrep.physio.glottic_area_mm2,
                  lrep.physio.epiglottis_tilt_deg, lrep.layers_built);
    } else if (!tongue_preset.empty() && tongue_preset != "off") {
      // Standalone isolated SOTA Tongue & Oral Cavity on skeletal/cranial targets (no skin/face needed!)
      bs::anatomy::OralTongueBuildOptions oopt{};
      (void)bs::anatomy::parse_tongue_articulation_preset(tongue_preset, oopt.articulation);
      oopt.sagittal_cutaway_mode = tongue_cutaway;
      oopt.clinical = tongue_clin;
      const auto orep = bs::anatomy::attach_oral_tongue_to_skeleton(sk, g, oopt);
      active_oral_uniforms = orep.shader;
      const float jaw_r = std::clamp(oopt.articulation.jaw_open_01, 0.0f, 1.0f) * (15.5f * kDeg2Rad);
      if (jaw_r > 1e-4f) {
        const float pv_y = orep.landmarks.tmj_pivot[1], pv_z = orep.landmarks.tmj_pivot[2];
        const float cj = std::cos(jaw_r), sj = std::sin(jaw_r);
        for (auto& pt : sk.parts) {
          if (pt.name != "Jaw" && pt.name != "LowerDentition16") continue;
          for (size_t i = 0; i + 2u < pt.positions.size(); i += 3u) {
            const float dy = pt.positions[i + 1u] - pv_y;
            const float dz = pt.positions[i + 2u] - pv_z;
            pt.positions[i + 1u] = pv_y + dy * cj - dz * sj;
            pt.positions[i + 2u] = pv_z + dy * sj + dz * cj;
          }
          for (size_t i = 0; i + 2u < pt.normals.size(); i += 3u) {
            const float ny = pt.normals[i + 1u], nz = pt.normals[i + 2u];
            pt.normals[i + 1u] = ny * cj - nz * sj;
            pt.normals[i + 2u] = ny * sj + nz * cj;
          }
        }
      }
      std::printf("[bs_studio_render] Attached Standalone Stage 4.9 SOTA Tongue (preset='%s', vol=%.1fcm3, mus=%zu): %zu layers, %zu tris\n",
                  tongue_preset.c_str(), orep.tongue_volume_cm3, orep.muscles_built,
                  orep.layers_built, orep.total_triangles_added);
    }
}

}  // namespace bs::studio_render_detail
