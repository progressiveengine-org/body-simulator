// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.27 Sub-Millimeter 3D Histological & Cellular Micro-Anatomy Specimen Synthesizer (`bs_anatomy`, C++26).
 *
 * Bridges macro organ anatomy down to micrometer-scale functional tissue units (adults 18-95y),
 * each built as multi-part, pickable, studio-PBR 3D cutaway specimens with mechanistic remodeling
 * coupled to the 55-disease `SystemicDiseaseStack`:
 *
 *   1. `RenalNephron`      (~1.8 mm vertical span): Cutaway Bowman's capsule, convoluted fenestrated
 *                          glomerular capillary tuft, afferent/efferent arterioles + juxtaglomerular
 *                          apparatus, PCT, descending/ascending Loop of Henle, DCT (macula densa),
 *                          collecting duct, and vasa recta hairpin capillary plexus (CKD/T2DM remodeling).
 *   2. `HepaticLobule`     (~1.2 mm diameter): Classic 6-sided Kiernan hexagonal hepatic lobule prism
 *                          with anterior wedge cutaway revealing central hepatic venule, 6 corner portal
 *                          triads (hepatic artery, portal vein, interlobular bile duct), radiating
 *                          hepatocyte plates, hepatic sinusoids & bile canaliculi (MASLD/Cirrhosis).
 *   3. `IntestinalVillus`  (~0.9 mm height): Cutaway duodenal/jejunal absorptive villus flanked by two
 *                          Crypts of Lieberkuhn & muscularis mucosae, showing columnar enterocytes,
 *                          brush-border microvilli crown, goblet cells, central milky lacteal &
 *                          subepithelial capillary arcade (Celiac Marsh 1-3 villous blunting!).
 *   4. `PancreaticIslet`   (~0.45 mm cluster): Endocrine Islet of Langerhans (beta insulin core, alpha
 *                          glucagon mantle, delta somatostatin cells & fenestrated islet capillaries)
 *                          flanked by exocrine acinar rosettes & intercalated/intralobular ducts
 *                          (T1DM beta-cell autoimmune depletion vs T2DM remodeling).
 *   5. `SarcomereNmj`      (~3.2 um axial span): Single skeletal muscle myofibril sarcomere (Z-disc to
 *                          Z-disc, hexagonal thick myosin lattice with cross-bridge heads & M-line,
 *                          interdigitating thin actin filaments, sarcoplasmic reticulum + T-tubule
 *                          triads) topped by a motor axon terminal & folded neuromuscular end-plate
 *                          with synaptic acetylcholine vesicles (dynamic sliding-filament contraction!).
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::anatomy {

enum class HistologySpecimenKind : uint8_t {
  RenalNephron = 0u,
  HepaticLobule = 1u,
  IntestinalVillus = 2u,
  PancreaticIslet = 3u,
  SarcomereNmj = 4u,
};

struct HistologyBuildOptions {
  HistologySpecimenKind kind = HistologySpecimenKind::RenalNephron;
  bool anterior_cutaway = true;             // Opens clinical cutaway window into internal lumen/plates/cells
  float contraction_01 = 0.25f;             // Sarcomere sliding-filament contraction [0=relaxed 2.4um .. 1=contracted 1.7um]
  float steatosis_01 = 0.0f;                // MASLD hepatocyte lipid droplet accumulation [0..1]
  float fibrosis_01 = 0.0f;                 // Cirrhosis / CKD fibrotic septa & glomerulosclerosis [0..1]
  float villous_atrophy_01 = 0.0f;          // Celiac Marsh 0..3 villous blunting & crypt hyperplasia [0..1]
  float beta_cell_loss_01 = 0.0f;           // Type 1 Diabetes autoimmune islet beta-cell depletion [0..1]
  const physiology::SystemicDiseaseStack* disease_stack = nullptr;
};

struct HistologySpecimenResult {
  ProceduralSkeleton specimen;
  HistologySpecimenKind kind = HistologySpecimenKind::RenalNephron;
  float biological_span_um = 1000.0f;       // True anatomical scale represented by specimen height/width (micrometers)
  float effective_sarcomere_um = 2.2f;      // Active sarcomere Z-to-Z length (for SarcomereNmj)
  float effective_villus_height_um = 680.0f;// Active duodenal villus height (drops to ~180 um in Marsh 3 Celiac)
  float surviving_beta_fraction = 1.0f;     // Fraction of insulin-producing beta cells remaining in Islet
  size_t layers_built = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
};

[[nodiscard]] bool parse_histology_specimen_kind(std::string_view name, HistologySpecimenKind& out) noexcept;
[[nodiscard]] const char* histology_specimen_name(HistologySpecimenKind kind) noexcept;

/// Builds a normalized (~0.24 m studio display scale, origin-centered) 3D histological micro-specimen
/// with individually named, pickable anatomical sub-structures and calibrated biological PBR materials.
[[nodiscard]] HistologySpecimenResult build_histology_specimen(
    const BodyGenome& genome,
    const HistologyBuildOptions& opt = {});

}  // namespace bs::anatomy
