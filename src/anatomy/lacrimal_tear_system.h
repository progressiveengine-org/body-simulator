// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.10 (v118) Sub-Millimeter SOTA Lacrimal Apparatus, Tear-Film Physiology &
 * Physical Refractive Crying / Surface-Tension Droplet System (`bs_anatomy`, C++26, adults 18-95y).
 *
 * Grounded in Gray's Anatomy (42nd Ed.), Bron et al. (2017 TFOS DEWS II Tear Film Physiology),
 * Holly & Lemp (1977) tear film optics (IOR = 1.337), and sessile droplet contact-angle mechanics.
 *
 * Registers 1:1 onto live `Eyes_GullstrandGlobes`, `Head` (superolateral frontal lacrimal fossa &
 * bony nasolacrimal canal), and live morphed/FACS `Skin_HeadFace`, generating 2 pickable layers:
 *   1. `Lacrimal_GlandsAndDrainage` — Complete bilateral 3D secretory & drainage anatomy:
 *                                     orbital & palpebral lobes of `Glandula lacrimalis`,
 *                                     6 excretory ductules (`Ductuli excretorii`), superior &
 *                                     inferior `Puncta lacrimalia` & `Canaliculi lacrimales`,
 *                                     `Saccus lacrimalis`, and `Ductus nasolacrimalis` emptying
 *                                     into the inferior nasal meatus!
 *   2. `Lacrimal_DynamicTears`      — Pass 2T refractive optical water (`TearDropletRefractive` 205):
 *                                     dynamic welling lower-lid & medial-canthus tear lake
 *                                     (`lacus lacrimalis`), spillover brim bulge, asymmetric
 *                                     skin-hugging geodesic cheek tear trails, heavy sessile
 *                                     teardrop heads (`contact angle ~38 deg`), glistening wet
 *                                     capillary wake ribbons, lash-clinging beads & subtle
 *                                     nasolacrimal rhinorrhea nostril sheen!
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/face_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Biological & clinical lacrimal secretion triggers.
enum class TearTriggerKind : uint8_t {
  Basal = 0u,         // Normal physiologic 3-layer lipid/aqueous/mucin film (~1.2 uL/min)
  Welling = 1u,       // Brimming emotional tear lake pooled along lower lid margin (no cheek overflow yet)
  Reflex = 2u,        // Irritant / cold wind / smoke surge (rapid clear tearing, mild scleral hyperemia)
  Emotional = 3u,     // Emotional crying / grief / joy (asymmetric overflow streams, lid/nose flush, rhinorrhea)
  Sobbing = 4u,       // Heavy weeping (multi-stream cheek tracks, lash beads, pronounced conjunctival/periorbital flush)
  DryEyeSicca = 5u,   // Keratoconjunctivitis sicca (collapsed meniscus, TBUT < 4 s, hyperosmolar irritated eye)
  EpiphoraLeft = 6u,  // Unilateral left nasolacrimal duct obstruction (clear chronic overflow, zero emotional flush)
  EpiphoraRight = 7u, // Unilateral right nasolacrimal duct obstruction
};

/// Clinical tear-film & ocular surface physiology state (TFOS DEWS II).
struct TearPhysiologyState {
  TearTriggerKind trigger = TearTriggerKind::Basal;
  float secretion_ul_per_min = 1.2f;     // [0.2..85.0] uL/min per eye (basal ~1.2, emotional/reflex 15..75)
  float tear_breakup_time_s = 12.5f;     // [2.0..18.0] s (TBUT < 5 s = dry eye instability)
  float osmolarity_mosm_l = 302.0f;      // [288..355] mOsm/L (> 316 = dry eye hyperosmolarity)
  float meniscus_height_mm = 0.34f;      // [0.12..1.65] mm lower lacrimal tear-lake height
  float welling_01 = 0.12f;              // [0..1] eye brim fullness
  float overflow_l_01 = 0.0f;            // [0..1] left cheek overflow intensity
  float overflow_r_01 = 0.0f;            // [0..1] right cheek overflow intensity
  float conjunctival_redness_01 = 0.0f;  // [0..1] episcleral vascular dilation (bloodshot / irritated eye)
  float periorbital_flush_01 = 0.0f;     // [0..1] emotional weeping eyelid & nasal-tip erythema
  float rhinorrhea_sheen_01 = 0.0f;      // [0..1] nasolacrimal overflow moisture at nostril sill
};

struct LacrimalBuildOptions {
  TearTriggerKind trigger = TearTriggerKind::Basal;
  float intensity_01 = -1.0f;           // >= 0 overrides default intensity of `trigger`
  float tear_time_s = 3.2f;             // [0..12] s dynamic progression of running drops down the cheek!
  bool include_anatomy_glands = false;  // Internal `Lacrimal_GlandsAndDrainage` (orbital gland, canaliculi, sac, NLD)
  bool include_dynamic_tears = true;    // External Pass 2T `Lacrimal_DynamicTears` (tear lake, cheek streams & droplets)
  bool has_live_face_landmarks = false;
  FaceAtlasLandmarks live_face_landmarks{};
};

struct LacrimalBuildResult {
  TearPhysiologyState physio{};
  size_t layers_built = 0u;
  size_t droplets_emitted = 0u;
  size_t trails_emitted = 0u;
  size_t ductules_emitted = 0u;
  float max_skin_gap_mm = 0.0f;  // Audited max gap between cheek tear droplets and live `Skin_HeadFace`!
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
};

struct LacrimalAuditReport {
  bool valid = false;
  size_t lacrimal_layer_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
  bool has_glands_and_drainage = false;
  bool has_dynamic_tears = false;
};

/// Parses a CLI/UI tear preset slug:
/// `"basal"`, `"welling"`, `"reflex"`, `"emotional"`, `"crying"`, `"sobbing"`, `"dry_eye"`, `"epiphora_l"`, `"epiphora_r"`.
[[nodiscard]] bool parse_tear_trigger_preset(std::string_view slug, TearTriggerKind& out_trigger) noexcept;

/// Evaluates TFOS DEWS II lacrimal secretion, TBUT, osmolarity, meniscus height & vascular flush for an adult.
[[nodiscard]] TearPhysiologyState evaluate_tear_physiology(
    const BodyGenome& genome,
    TearTriggerKind trigger,
    float intensity_override_01 = -1.0f) noexcept;

/// Attaches Stage 4.10 `Lacrimal_GlandsAndDrainage` and/or `Lacrimal_DynamicTears` directly onto live `skel`!
[[nodiscard]] LacrimalBuildResult attach_lacrimal_tears_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const LacrimalBuildOptions& opt = {});

/// Audits finiteness, triangle integrity, and lacrimal structure presence across all `Lacrimal_*` layers.
[[nodiscard]] LacrimalAuditReport audit_lacrimal_anatomy(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
