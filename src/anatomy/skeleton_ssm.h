// SPDX-License-Identifier: AGPL-3.0-only
/**
 * CT-Grounded Parametric Statistical Shape Model (SSM) Engine for the Adult Human Skeleton (`bs_anatomy`).
 *
 * Loads a compact trained `BSSM0001` binary Statistical Shape Model trained strictly on adult
 * clinical CT cohorts (OpenSkeleton, CC-BY-4.0, 102 adults: 51 F + 51 M, ages 20-85, 182 registered
 * skeletal structures = 1.44M triangles) and evaluates real-time 1-to-1 anatomically exact bones
 * driven by `BodyGenome` + forensic sexual dimorphism controls (Phenice/Klales pelvic traits,
 * Walker cranial traits, Hyrtl sternal ratio, Howells ancestry craniometrics, age/BMI/stature
 * regressions, 8 correlated PCA modes, and per-bone/sub-bone isolation including exact CT Os pubis!).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

/// Fine-grained forensic & clinical osteology morphing controls layered cleanly atop the CT SSM.
struct OsteologyDimorphismProfile {
  // Continuous sex spectrum: 0.0 = CT female mean, 1.0 = CT male mean (extrapolatable -0.35..1.35)
  float sex_spectrum = 0.0f;

  // Phenice (1969) / Klales (2012) 5-point ordinal pelvic traits (1.0 = hyper-female .. 5.0 = hyper-male)
  float klales_ventral_arc = 1.5f;
  float klales_subpubic_concavity = 1.5f;
  float klales_ischiopubic_ridge = 1.5f;
  float sciatic_notch_width_factor = 1.0f;  // >1.0 wider female U-notch, <1.0 narrower male J-notch
  float pelvic_inlet_gynecoid = 1.0f;       // 1.0 oval gynecoid, 0.0 heart-shaped android
  float iliac_flare_factor = 1.0f;          // Lateral flare of iliac blades

  // Walker (2008) 5-point ordinal cranial traits (1.0 = hyper-female .. 5.0 = hyper-male)
  float walker_glabella_brow = 1.5f;
  float walker_supraorbital_margin = 1.5f;
  float walker_mastoid_volume = 1.5f;
  float walker_nuchal_crest = 1.5f;
  float walker_mental_eminence = 1.5f;
  float gonial_eversion_factor = 0.0f;      // Mandibular angle flare (-1 smooth female .. +1 everted male)

  // Howells-inspired population craniometric & postcranial proportion modifiers
  float cranial_index_shift = 0.0f;         // -1 dolichocephalic (narrow/long) .. +1 brachycephalic (broad)
  float bizygomatic_breadth_factor = 1.0f;
  float ribcage_breadth_factor = 1.0f;
  float shoulder_breadth_factor = 1.0f;
  float q_angle_delta_deg = 0.0f;

  // Correlated biological variation across the 102-adult CT manifold (unit-variance sigma scores)
  std::array<float, 8> pca_modes{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

/// Derives physiologically calibrated default dimorphism & craniometric profile from `BodyGenome`.
[[nodiscard]] OsteologyDimorphismProfile derive_dimorphism_profile(const BodyGenome& genome) noexcept;

/// Quantitative anthropometric measurements computed directly on evaluated CT meshes (mm).
struct SsmMorphometricReport {
  float stature_m = 0.0f;
  float biiliac_breadth_mm = 0.0f;
  float sacral_breadth_mm = 0.0f;
  float pubis_height_mm = 0.0f;
  float cranial_breadth_mm = 0.0f;
  float cranial_length_mm = 0.0f;
  float sternal_length_mm = 0.0f;
  float clavicle_span_mm = 0.0f;
  float femur_length_mm = 0.0f;
  float shoulder_biacromial_mm = 0.0f;
};

struct SsmBoneRecord {
  std::string name;
  uint32_t num_verts = 0u;
  uint32_t num_tris = 0u;
  uint64_t byte_offset = 0u;
  std::array<float, 3> bmin_f{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bmax_f{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bmin_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bmax_m{0.0f, 0.0f, 0.0f};
};

/// Fast topology-preserving vertex-grid LOD decimator for full-body WebGL2 / multi-body WebGPU scenes.
[[nodiscard]] ProceduralBoneMesh decimate_bone_mesh_grid(
    const ProceduralBoneMesh& src, float cell_size_m);

/// In-memory loaded `BSSM0001` CT Statistical Shape Model (182 registered adult bones).
class OsteologySsmModel {
 public:
  bool load(const std::string& bin_path, std::string* error_out = nullptr);
  [[nodiscard]] bool is_loaded() const noexcept { return !bones_.empty(); }
  [[nodiscard]] const std::vector<SsmBoneRecord>& bones() const noexcept { return bones_; }
  [[nodiscard]] int find_bone(const std::string& name) const noexcept;

  /// Synthesizes a single CT-grade bone (optionally filtering pelvis subpart: 0=all, 1=Ilium, 2=Pubis, 3=Ischium).
  [[nodiscard]] ProceduralBoneMesh evaluate_bone(
      int bone_index, const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
      uint8_t pelvis_subpart_filter = 0u, bool center_at_origin = false) const;

  /// Synthesizes any `BoneIsolationTarget` (single CT bone, anatomical region, or full skeleton),
  /// including all 22 separable skull bones, 6 OpenEar auditory ossicles, Hyoid, Coccyx, and
  /// endosteal medullary canals. Optional `cranial_mask_ref` enforces 1-to-1 morphable topology.
  [[nodiscard]] ProceduralSkeleton evaluate_region(
      BoneIsolationTarget target, const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
      bool center_at_origin = true, float full_skeleton_lod_cell_m = 0.0f,
      const ProceduralBoneMesh* cranial_mask_ref = nullptr) const;

  /// Synthesizes the complete 182-bone CT skeleton (+ optional grid LOD decimation for multi-body GI).
  [[nodiscard]] ProceduralSkeleton evaluate_full_skeleton(
      const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
      bool include_complementary_soft_structures = true,
      float lod_cell_m = 0.0f) const;

  /// Measures real CT anatomical dimensions (stature, pelvis, cranium, sternum, clavicle, femur, shoulders).
  [[nodiscard]] SsmMorphometricReport measure_morphometry(
      const BodyGenome& genome, const OsteologyDimorphismProfile& dim) const;

  float mean_age() const noexcept { return mean_age_; }
  float mean_height_f_m() const noexcept { return mean_height_f_m_; }
  float mean_height_m_m() const noexcept { return mean_height_m_m_; }
  float mean_bmi() const noexcept { return mean_bmi_; }
  uint32_t num_pca_modes() const noexcept { return num_pca_modes_; }

 private:
  float mean_age_ = 45.0f;
  float mean_height_f_m_ = 1.63f;
  float mean_height_m_m_ = 1.76f;
  float mean_bmi_ = 26.0f;
  uint32_t num_pca_modes_ = 8u;
  uint64_t payload_base_offset_ = 0u;
  std::vector<SsmBoneRecord> bones_;
  std::vector<uint8_t> raw_bytes_;
};

}  // namespace bs::anatomy
