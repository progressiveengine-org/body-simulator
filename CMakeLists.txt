# SPDX-License-Identifier: AGPL-3.0-only
#
# Body Simulator - Parametric adult human anatomy & biomechanics simulator
# built on Progressive Engine (C++26, Native + WebAssembly).

cmake_minimum_required(VERSION 3.20)
project(body-simulator VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(BS_EDITION "CENSORED" CACHE STRING "Build edition: CENSORED or FULL")
set_property(CACHE BS_EDITION PROPERTY STRINGS CENSORED FULL)

if(NOT BS_EDITION STREQUAL "CENSORED" AND NOT BS_EDITION STREQUAL "FULL")
  message(FATAL_ERROR "BS_EDITION must be either CENSORED or FULL, got '${BS_EDITION}'")
endif()

option(BS_TESTS "Build Body Simulator unit tests" ON)
option(BS_WITH_ENGINE "Link Progressive Engine submodule when initialized" ON)

set(BS_WARN -Wall -Wextra -Wpedantic -Wno-unused-parameter)

set(BS_ENGINE_AVAILABLE FALSE)
if(BS_WITH_ENGINE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/progressive-engine/CMakeLists.txt")
  set(PE_TESTS OFF CACHE BOOL "Disable Progressive Engine tests in host build" FORCE)
  add_subdirectory(external/progressive-engine)
  set(BS_ENGINE_AVAILABLE TRUE)
endif()

add_library(bs_core STATIC
  src/core/invariants.cpp
  src/core/body_params.cpp
  src/core/human_genotype.cpp
  src/core/body_registry.cpp
  src/core/demographics_facts.cpp
  src/core/appearance_controls.cpp
  src/core/biofluid_catalog.cpp
  src/physics/ergonomic_load_solver.cpp
  src/physics/geriatric_90y_poses.cpp
  src/physics/spine_and_contact_solver.cpp
  src/physics/drivesim/drivesim_cockpit.cpp
  src/physics/drivesim/drivesim_pose.cpp
  src/physics/drivesim/drivesim_wrapping.cpp
  src/physics/hair_xpbd_solver.cpp
  src/physics/hair_dynamic_animator.cpp
  src/physics/biofluid_pbf_solver.cpp
  src/physics/perineal_soft_tissue_xpbd.cpp
  src/physics/biofluid_simulation_bridge.cpp
  src/physics/cloth_wetting_solver.cpp
  src/physics/urinary_flow_physics.cpp
  src/physics/human_action_animator.cpp
  src/physics/garment_interaction_system.cpp
  src/physics/fabric_mechanics_dual_mode.cpp
  src/physics/breast_bra_support_physics.cpp
  src/physics/cloth_residue_soiling.cpp
  src/physics/fluid_soft_tissue_fsi.cpp
  src/anatomy/skeleton_spec.cpp
  src/anatomy/skeleton_axial.cpp
  src/anatomy/skeleton_appendicular.cpp
  src/anatomy/skeleton_mesh.cpp
  src/anatomy/dental_atlas.cpp
  src/anatomy/myology_atlas.cpp
  src/anatomy/organ_atlas.cpp
  src/anatomy/envelope_atlas.cpp
  src/anatomy/face_atlas.cpp
  src/anatomy/extremity_atlas.cpp
  src/anatomy/skeleton/dental_alveolar.cpp
  src/anatomy/skeleton/costal_cartilages.cpp
  src/anatomy/skeleton/axial_discs_accessory.cpp
  src/anatomy/skeleton/joint_labra_menisci.cpp
  src/anatomy/skeleton/bony_landmarks_entheses.cpp
  src/anatomy/skeleton/articular_cartilage.cpp
  src/anatomy/entheses/entheses_atlas_axial.cpp
  src/anatomy/entheses/entheses_atlas_limb.cpp
  src/anatomy/entheses/entheses_surface.cpp
  src/anatomy/ligament_system.cpp
  src/anatomy/muscles/muscle_atlas_facial_mimetic.cpp
  src/anatomy/muscles/muscle_atlas_head_eye_nose.cpp
  src/anatomy/muscles/muscle_atlas_pelvis_lower.cpp
  src/anatomy/muscles/muscle_atlas_trunk_hand.cpp
  src/anatomy/muscles/muscle_audits.cpp
  src/anatomy/muscles/muscle_biomechanics.cpp
  src/anatomy/muscles/muscle_geometry.cpp
  src/anatomy/muscles/muscle_procedural_lower.cpp
  src/anatomy/muscles/muscle_procedural_upper.cpp
  src/anatomy/viscera/cardiac_organs.cpp
  src/anatomy/viscera/respiratory_organs.cpp
  src/anatomy/viscera/hepatobiliary_organs.cpp
  src/anatomy/viscera/gastrointestinal_organs.cpp
  src/anatomy/viscera/renal_organs.cpp
  src/anatomy/viscera/cns_organs.cpp
  src/anatomy/viscera/endocrine_reproductive_organs.cpp
  src/anatomy/viscera/lymphatic_organs.cpp
  src/anatomy/reproductive/female_adnexa.cpp
  src/anatomy/reproductive/female_uterocervix_vagina.cpp
  src/anatomy/reproductive/female_external_perineal_anatomy.cpp
  src/anatomy/reproductive/vaginal_introitus_detail.cpp
  src/anatomy/reproductive/male_reproductive.cpp
  src/anatomy/reproductive/reproductive_primitives.cpp
  src/anatomy/biofluid_cavity_system.cpp
  src/anatomy/oral_saliva_system.cpp
  src/anatomy/cerumen_ear_fluid_system.cpp
  src/anatomy/skin_macro_follicle_sebum.cpp
  src/anatomy/vascular/vascular_axial_head.cpp
  src/anatomy/vascular/vascular_geometry.cpp
  src/anatomy/vascular/vascular_limbs_and_audit.cpp
  src/anatomy/nervous/nervous_geometry.cpp
  src/anatomy/nervous/nervous_cranial_and_brachial.cpp
  src/anatomy/nervous/nervous_autonomic_and_limbs.cpp
  src/anatomy/lymphatic/lymphatic_axial.cpp
  src/anatomy/lymphatic/lymphatic_geometry.cpp
  src/anatomy/lymphatic/lymphatic_limbs_and_audit.cpp
  src/anatomy/adipose/adipose_body_envelope.cpp
  src/anatomy/adipose/adipose_fascia_attach.cpp
  src/anatomy/adipose/adipose_full_edition_layers.cpp
  src/anatomy/adipose/adipose_geometry.cpp
  src/anatomy/adipose/adipose_geriatric_90y.cpp
  src/anatomy/adipose/adipose_mammary_and_assembly.cpp
  src/anatomy/adipose/adipose_manifold_emit.cpp
  src/anatomy/adipose/adipose_substrate_grid.cpp
  src/anatomy/adipose/adipose_tissue_mesh.cpp
  src/anatomy/adipose/adipose_torso_sat.cpp
  src/anatomy/skin_system.cpp
  src/anatomy/skin_thin_shell_xpbd.cpp
  src/anatomy/geriatric_ptosis_physics.cpp
  src/anatomy/soft_tissue_pose_deform.cpp
  src/anatomy/soft_tissue_biomechanics.cpp
  src/anatomy/containment_audit.cpp
  src/anatomy/volumetric_cavity_warp.cpp
  src/anatomy/visceral_packing_solver.cpp
  src/anatomy/volumetric_shell_adapter.cpp
  src/anatomy/anatomy_realism_validator.cpp
  src/anatomy/clothing_realism_validator.cpp
  src/anatomy/face/face_assembly.cpp
  src/anatomy/face/face_audit.cpp
  src/anatomy/face/face_eyes_and_gaze.cpp
  src/anatomy/face/face_hero_sculpts.cpp
  src/anatomy/face/hannah_3d_head_rbf.cpp
  src/anatomy/face/face_morph_and_aging.cpp
  src/anatomy/face/face_tissue_and_seams.cpp
  src/anatomy/auricle_ear_system.cpp
  src/anatomy/nasal_cavity_system.cpp
  src/anatomy/pharynx_larynx_system.cpp
  src/anatomy/oral_tongue/oral_tongue_clinical.cpp
  src/anatomy/oral_tongue/oral_tongue_geometry.cpp
  src/anatomy/oral_tongue/oral_tongue_mesh.cpp
  src/anatomy/lacrimal_tear_system.cpp
  src/anatomy/hair/hair_assembly.cpp
  src/anatomy/hair/hair_facial_and_body.cpp
  src/anatomy/hair/hair_full_length_profile.cpp
  src/anatomy/hair/hair_presets_and_audit.cpp
  src/anatomy/hair/hair_primitives.cpp
  src/anatomy/hair/hair_scalp_builder.cpp
  src/anatomy/hair/hair_scalp_gathers.cpp
  src/anatomy/extremity_system.cpp
  src/anatomy/clothing/clothing_primitives.cpp
  src/anatomy/clothing/garment_draping.cpp
  src/anatomy/clothing/garment_tailoring_trims.cpp
  src/anatomy/clothing/garment_skirts_and_gear.cpp
  src/anatomy/clothing/garment_swimsuit.cpp
  src/anatomy/clothing/cloth_xpbd_contact.cpp
  src/anatomy/clothing/cloth_xpbd_mesh.cpp
  src/anatomy/clothing/cloth_xpbd_solver.cpp
  src/anatomy/clothing/cloth_tailoring_finish.cpp
  src/anatomy/clothing/outfit_catalog.cpp
  src/anatomy/clothing/character_props.cpp
  src/anatomy/clothing/hero_props_lukas_hannah.cpp
  src/anatomy/clothing/outfit_assembler.cpp
  src/anatomy/histology_micro_system.cpp
  src/physiology/neuro_sensory_engine.cpp
  src/physiology/pupil_iris_dynamics.cpp
  src/physiology/pns_electrophysiology.cpp
  src/physiology/thermo_hemodynamics.cpp
  src/physiology/systemic_hemodynamics.cpp
  src/physiology/cardiac_mechanics.cpp
  src/physiology/respiratory_mechanics.cpp
  src/physiology/hepatobiliary_physiology.cpp
  src/physiology/gi_physiology.cpp
  src/physiology/renal_physiology.cpp
  src/physiology/cns_physiology.cpp
  src/physiology/endocrine_reproductive_physiology.cpp
  src/physiology/lymphatic_physiology.cpp
  src/physiology/adipose_fascia_physiology.cpp
  src/physiology/skin_physiology.cpp
  src/physiology/systemic_disease_engine.cpp
  src/physiology/gwas_prs_engine.cpp
  src/physiology/biofluid_secretion_physiology.cpp
  src/physiology/wound_hemostasis.cpp
  src/physiology/autonomic_arousal_physiology.cpp
  src/physiology/human_self_regulation.cpp
  src/physiology/extended_self_regulation.cpp
  src/physiology/complete_human_self_regulation.cpp
  src/physiology/menstrual_cycle_engine.cpp
  src/scene/apartment_world.cpp
  src/scene/apartment_decor_details.cpp
  src/scene/apartment_life_interactions.cpp
  src/scene/gymnastics_and_wardrobe.cpp
  src/scene/autonomous_life_ai.cpp
  src/scene/conscious_self_regulation.cpp
  src/anatomy/fracture/fracture_patterns.cpp
  src/anatomy/fracture/fracture_shatter.cpp
  src/anatomy/fracture/fracture_solid.cpp
  src/anatomy/surgery/surgery_appendicular.cpp
  src/anatomy/surgery/surgery_arthroplasty_dispatch.cpp
  src/anatomy/surgery/surgery_geometry_hardware.cpp
  src/anatomy/surgery/surgery_trauma_axial.cpp
  src/anatomy/surgery/soft_tissue_incision.cpp
  src/anatomy/skeleton_cranium22.cpp
  src/anatomy/skeleton_ossicles.cpp
  src/anatomy/pathology/pathology_neoplastic.cpp
  src/anatomy/pathology/pathology_musculoskeletal.cpp
  src/anatomy/pathology/pathology_dental_enamel.cpp
  src/anatomy/pathology/pathology_dental_restorative.cpp
  src/anatomy/skeleton_temporal_micro.cpp
  src/anatomy/micro_bones/micro_bones_femur_spine.cpp
  src/anatomy/micro_bones/micro_bones_lumbar_sacral.cpp
  src/anatomy/micro_bones/micro_bones_molar.cpp
  src/anatomy/trabecular_mc.cpp
  src/anatomy/skeleton_rig.cpp
  src/anatomy/skeleton_ssm/ssm_common.cpp
  src/anatomy/skeleton_ssm/ssm_joint_calibration.cpp
  src/anatomy/skeleton_ssm/ssm_model_loader_morph.cpp
  src/anatomy/skeleton_ssm/ssm_posture_alignment.cpp
  src/anatomy/skeleton_ssm/ssm_regional_eval.cpp
  src/render/osteology_studio_pbr.cpp
  src/render/studio_pbr/shaders_main_pbr.cpp
  src/render/studio_pbr/shaders_post_sssss.cpp
  src/render/studio_pbr/shaders_xray.cpp
  src/render/studio_pbr/tissue_optical_profiles.cpp
  src/render/procedural_skin_maps.cpp
  src/render/procedural_eye_maps.cpp
  src/render/micro_displacement.cpp
  src/render/pathtracer/pt_bvh.cpp
  src/render/pathtracer/pt_environments.cpp
  src/render/pathtracer/pt_lighting_sss.cpp
  src/render/pathtracer/pt_materials.cpp
  src/render/pathtracer/pt_apartment_materials.cpp
  src/render/pathtracer/pt_textiles_and_docs.cpp
  src/render/pathtracer/pt_integrator_denoise.cpp
  src/render/pathtracer/pt_gpu_compute.cpp
  src/render/biofluid_optics.cpp
  src/render/implicit_sdf_renderer.cpp
  src/render/implicit_sdf_gpu.cpp
  src/render/implicit_hero_layers.cpp
  src/render/implicit_hero_pathtracer.cpp
)
target_include_directories(bs_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(bs_core PRIVATE ${BS_WARN})

find_package(Threads REQUIRED)
target_link_libraries(bs_core PUBLIC Threads::Threads)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(BS_EGL QUIET egl glesv2)
endif()
if(BS_EGL_FOUND)
  target_compile_definitions(bs_core PUBLIC BS_HAS_EGL_GLES3=1)
  target_include_directories(bs_core PRIVATE ${BS_EGL_INCLUDE_DIRS})
  target_link_libraries(bs_core PUBLIC ${BS_EGL_LIBRARIES})
else()
  target_compile_definitions(bs_core PUBLIC BS_HAS_EGL_GLES3=0)
endif()

if(BS_EDITION STREQUAL "FULL")
  target_compile_definitions(bs_core PUBLIC BS_EDITION_FULL=1 BS_EDITION_CENSORED=0)
else()
  target_compile_definitions(bs_core PUBLIC BS_EDITION_FULL=0 BS_EDITION_CENSORED=1)
endif()

if(BS_ENGINE_AVAILABLE AND TARGET pe_core)
  target_link_libraries(bs_core PUBLIC pe_core)
  target_compile_definitions(bs_core PUBLIC BS_HAS_PROGRESSIVE_ENGINE=1)
else()
  target_compile_definitions(bs_core PUBLIC BS_HAS_PROGRESSIVE_ENGINE=0)
endif()

if(BS_TESTS)
  enable_testing()
  foreach(t invariants_test parallel_for_test body_schema_test appearance_controls_test skeleton_mesh_test skeleton_ssm_test ergonomics_demographics_test skeleton_pathology_test enthesis_atlas_test ligament_system_test stage32_kinematics_test muscle_system_test cardiac_organ_test respiratory_organ_test hepatobiliary_organ_test gastrointestinal_organ_test renal_organ_test cns_organ_test endocrine_reproductive_test lymphatic_organ_test lymphatic_system_test adipose_fascia_test genotype_skin_test containment_audit_test volumetric_shell_adapter_test soft_tissue_biomechanics_test anatomy_realism_test skin_thin_shell_xpbd_test face_head_test auricle_ear_test nasal_cavity_test pharynx_larynx_test oral_tongue_test lacrimal_tear_test pupil_iris_test hair_system_test hair_xpbd_test hair_full_length_test hair_dynamic_animator_test extremity_clothing_test cloth_xpbd_test garment_panties_test procedural_skin_maps_test vascular_system_test nervous_system_test neuro_thermo_test fracture_engine_test surgery_hardware_test temporal_micro_test dental_micro_test studio_pbr_test pathtracer_test gpu_pathtracer_test systemic_disease_test histology_micro_test gwas_prs_test biofluid_catalog_test biofluid_pbf_solver_test biofluid_cavity_system_test female_perineal_anatomy_test perineal_soft_tissue_xpbd_test biofluid_optics_test soft_tissue_incision_test wound_hemostasis_test biofluid_integration_test cloth_wetting_solver_test autonomic_arousal_physiology_test urinary_flow_physics_test oral_saliva_system_test cerumen_ear_fluid_system_test skin_macro_follicle_sebum_test human_action_animator_test garment_interaction_system_test fabric_mechanics_dual_mode_test apartment_world_test apartment_life_interactions_test gymnastics_and_wardrobe_test autonomous_life_ai_test human_self_regulation_test extended_self_regulation_test complete_human_self_regulation_test implicit_sdf_renderer_test conscious_self_regulation_test breast_bra_support_physics_test cloth_residue_soiling_test implicit_hero_photoreal_test fluid_soft_tissue_fsi_test menstrual_cycle_engine_test blanket_cover_sim_test)
    add_executable(bs_${t} tests/${t}.cpp)
    target_link_libraries(bs_${t} PRIVATE bs_core)
    target_compile_options(bs_${t} PRIVATE ${BS_WARN})
    add_test(NAME bs_${t} COMMAND bs_${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endforeach()
endif()

add_executable(bs_osteology_exporter tools/osteology_viewer/bs_osteology_exporter.cpp)
target_link_libraries(bs_osteology_exporter PRIVATE bs_core)
target_compile_options(bs_osteology_exporter PRIVATE ${BS_WARN})

add_executable(bs_thorax_fit_eval tools/osteology_viewer/bs_thorax_fit_eval.cpp)
target_link_libraries(bs_thorax_fit_eval PRIVATE bs_core)
target_compile_options(bs_thorax_fit_eval PRIVATE ${BS_WARN})

add_executable(bs_myology_builder
  tools/myology/myology_builder/myology_builder_ao.cpp
  tools/myology/myology_builder/myology_builder_catalog.cpp
  tools/myology/myology_builder/myology_builder_classify.cpp
  tools/myology/myology_builder/myology_builder_common.cpp
  tools/myology/myology_builder/myology_builder_main.cpp
  tools/myology/myology_builder/myology_builder_mesh.cpp
  tools/myology/myology_builder/myology_builder_skeleton.cpp
  tools/myology/myology_builder/myology_builder_structure.cpp
  tools/myology/myology_builder/myology_builder_tps.cpp
  tools/myology/myology_builder/myology_builder_writer.cpp
)
target_link_libraries(bs_myology_builder PRIVATE bs_core)
target_compile_options(bs_myology_builder PRIVATE ${BS_WARN})

add_executable(bs_organ_builder
  tools/viscera/organ_builder/organ_builder_cns.cpp
  tools/viscera/organ_builder/organ_builder_common.cpp
  tools/viscera/organ_builder/organ_builder_geometry.cpp
  tools/viscera/organ_builder/organ_builder_gi.cpp
  tools/viscera/organ_builder/organ_builder_hepato.cpp
  tools/viscera/organ_builder/organ_builder_lungs.cpp
  tools/viscera/organ_builder/organ_builder_main.cpp
  tools/viscera/organ_builder/organ_builder_pelvic_repro.cpp
  tools/viscera/organ_builder/organ_builder_renal.cpp
  tools/viscera/organ_builder/organ_builder_respiratory.cpp
  tools/viscera/organ_builder/organ_builder_thorax.cpp
)
target_link_libraries(bs_organ_builder PRIVATE bs_core)
target_compile_options(bs_organ_builder PRIVATE ${BS_WARN})

# Native C++26 Headless GPU (EGL + GLES 3.2) Photorealistic Studio Offline Renderer (1080p / 4K / 8K PNG)
find_package(ZLIB QUIET)
if(BS_EGL_FOUND AND ZLIB_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/progressive-engine/src/platform/pngwrite.cpp")
  add_executable(bs_studio_render
    tools/native_studio_render/studio_render/studio_render_cli.cpp
    tools/native_studio_render/studio_render/studio_render_scene.cpp
    tools/native_studio_render/studio_render/studio_render_integument.cpp
    tools/native_studio_render/studio_render/studio_render_pose.cpp
    tools/native_studio_render/studio_render/studio_render_gl_pipeline.cpp
    tools/native_studio_render/studio_render/studio_render_passes.cpp
    tools/native_studio_render/studio_render/studio_render_anim.cpp
    tools/native_studio_render/studio_render/studio_render_main.cpp
    external/progressive-engine/src/platform/pngwrite.cpp
  )
  target_include_directories(bs_studio_render PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/external/progressive-engine/src"
    ${BS_EGL_INCLUDE_DIRS}
  )
  target_link_libraries(bs_studio_render PRIVATE bs_core ZLIB::ZLIB ${BS_EGL_LIBRARIES})
  target_compile_options(bs_studio_render PRIVATE ${BS_WARN})
endif()
