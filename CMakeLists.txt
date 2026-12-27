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
  src/physics/ergonomic_load_solver.cpp
  src/physics/spine_and_contact_solver.cpp
  src/physics/drivesim_cockpit_ik.cpp
  src/physics/hair_xpbd_solver.cpp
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
  src/anatomy/skeleton_entheses.cpp
  src/anatomy/ligament_system.cpp
  src/anatomy/muscle_system.cpp
  src/anatomy/viscera/cardiac_organs.cpp
  src/anatomy/viscera/respiratory_organs.cpp
  src/anatomy/viscera/hepatobiliary_organs.cpp
  src/anatomy/viscera/gastrointestinal_organs.cpp
  src/anatomy/viscera/renal_organs.cpp
  src/anatomy/viscera/cns_organs.cpp
  src/anatomy/viscera/endocrine_reproductive_organs.cpp
  src/anatomy/viscera/lymphatic_organs.cpp
  src/anatomy/reproductive_submm.cpp
  src/anatomy/vascular_system.cpp
  src/anatomy/nervous_system.cpp
  src/anatomy/lymphatic_system.cpp
  src/anatomy/adipose_fascia_system.cpp
  src/anatomy/skin_system.cpp
  src/anatomy/skin_thin_shell_xpbd.cpp
  src/anatomy/containment_audit.cpp
  src/anatomy/face_head_system.cpp
  src/anatomy/auricle_ear_system.cpp
  src/anatomy/nasal_cavity_system.cpp
  src/anatomy/pharynx_larynx_system.cpp
  src/anatomy/oral_tongue_system.cpp
  src/anatomy/lacrimal_tear_system.cpp
  src/anatomy/hair_system.cpp
  src/anatomy/extremity_system.cpp
  src/anatomy/clothing/clothing_primitives.cpp
  src/anatomy/clothing/garment_draping.cpp
  src/anatomy/clothing/outfit_catalog.cpp
  src/anatomy/clothing/character_props.cpp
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
  src/anatomy/skeleton_fracture.cpp
  src/anatomy/skeleton_surgery.cpp
  src/anatomy/skeleton_cranium22.cpp
  src/anatomy/skeleton_ossicles.cpp
  src/anatomy/skeleton_pathology.cpp
  src/anatomy/skeleton_temporal_micro.cpp
  src/anatomy/skeleton_micro_bones.cpp
  src/anatomy/trabecular_mc.cpp
  src/anatomy/skeleton_rig.cpp
  src/anatomy/skeleton_ssm.cpp
  src/render/osteology_studio_pbr.cpp
  src/render/studio_pbr/shaders_main_pbr.cpp
  src/render/studio_pbr/shaders_post_sssss.cpp
  src/render/studio_pbr/shaders_xray.cpp
  src/render/studio_pbr/tissue_optical_profiles.cpp
  src/render/procedural_skin_maps.cpp
)
target_include_directories(bs_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(bs_core PRIVATE ${BS_WARN})

find_package(Threads REQUIRED)
target_link_libraries(bs_core PUBLIC Threads::Threads)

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
  foreach(t invariants_test body_schema_test skeleton_mesh_test skeleton_ssm_test ergonomics_demographics_test skeleton_pathology_test enthesis_atlas_test ligament_system_test stage32_kinematics_test muscle_system_test cardiac_organ_test respiratory_organ_test hepatobiliary_organ_test gastrointestinal_organ_test renal_organ_test cns_organ_test endocrine_reproductive_test lymphatic_organ_test lymphatic_system_test adipose_fascia_test genotype_skin_test containment_audit_test skin_thin_shell_xpbd_test face_head_test auricle_ear_test nasal_cavity_test pharynx_larynx_test oral_tongue_test lacrimal_tear_test pupil_iris_test hair_system_test hair_xpbd_test extremity_clothing_test procedural_skin_maps_test vascular_system_test nervous_system_test neuro_thermo_test fracture_engine_test surgery_hardware_test temporal_micro_test dental_micro_test studio_pbr_test systemic_disease_test histology_micro_test gwas_prs_test)
    add_executable(bs_${t} tests/${t}.cpp)
    target_link_libraries(bs_${t} PRIVATE bs_core)
    target_compile_options(bs_${t} PRIVATE ${BS_WARN})
    add_test(NAME bs_${t} COMMAND bs_${t})
  endforeach()
endif()

add_executable(bs_osteology_exporter tools/osteology_viewer/bs_osteology_exporter.cpp)
target_link_libraries(bs_osteology_exporter PRIVATE bs_core)
target_compile_options(bs_osteology_exporter PRIVATE ${BS_WARN})

add_executable(bs_thorax_fit_eval tools/osteology_viewer/bs_thorax_fit_eval.cpp)
target_link_libraries(bs_thorax_fit_eval PRIVATE bs_core)
target_compile_options(bs_thorax_fit_eval PRIVATE ${BS_WARN})

add_executable(bs_myology_builder tools/myology/bs_myology_builder.cpp)
target_link_libraries(bs_myology_builder PRIVATE bs_core)
target_compile_options(bs_myology_builder PRIVATE ${BS_WARN})

add_executable(bs_organ_builder tools/viscera/bs_organ_builder.cpp)
target_link_libraries(bs_organ_builder PRIVATE bs_core)
target_compile_options(bs_organ_builder PRIVATE ${BS_WARN})

# Native C++26 Headless GPU (EGL + GLES 3.2) Photorealistic Studio Offline Renderer (1080p / 4K / 8K PNG)
find_package(PkgConfig QUIET)
find_package(ZLIB QUIET)
if(PkgConfig_FOUND AND ZLIB_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/progressive-engine/src/platform/pngwrite.cpp")
  pkg_check_modules(BS_EGL QUIET egl glesv2)
  if(BS_EGL_FOUND)
    add_executable(bs_studio_render
      tools/native_studio_render/bs_studio_render.cpp
      external/progressive-engine/src/platform/pngwrite.cpp
    )
    target_include_directories(bs_studio_render PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/external/progressive-engine/src"
      ${BS_EGL_INCLUDE_DIRS}
    )
    target_link_libraries(bs_studio_render PRIVATE bs_core ZLIB::ZLIB ${BS_EGL_LIBRARIES})
    target_compile_options(bs_studio_render PRIVATE ${BS_WARN})
  endif()
endif()
