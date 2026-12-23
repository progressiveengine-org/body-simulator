// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.5 Neuro-Electrophysiology, Saltatory Conduction, Neurotoxin Pharmacology,
 * Dual-Valence Somatosensory (7 Pain Channels + Local Pleasure/Hedonic Scale), and
 * 3D Peripheral Nerve Tree Synthesizer (`bs_physiology`).
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::physiology {

enum class AxonFiberClass : uint8_t {
  A_Alpha = 0u,       // 12-20 um, 70-120 m/s, heavily myelinated motor & proprioception
  A_Beta = 1u,        // 6-12 um,  35-75 m/s,  myelinated discriminative touch & vibration
  A_Delta = 2u,       // 1-5 um,   5-30 m/s,   thinly myelinated fast sharp pain & cold
  B_Autonomic = 3u,   // 1-3 um,   3-15 m/s,   preganglionic sympathetic myelinated
  C_Unmyelinated = 4u,// 0.2-1.5 um, 0.5-2.0 m/s, slow burning/aching pain, warmth & C-Tactile pleasure
};

enum class NeurotoxinAgent : uint8_t {
  None = 0u,
  Tetrodotoxin = 1u,       // Voltage-gated Nav1.1-1.7 blocker -> broad sensory+motor conduction block
  Lidocaine = 2u,          // Local anesthetic -> preferential small-fiber (C, A-delta) block before A-alpha
  BotulinumToxinA = 3u,    // SNAP-25 cleavage -> selective cholinergic NMJ blockade (sensory axons intact!)
  SarinOrganophosphate = 4u,// AChE inhibitor -> cholinergic crisis / hyper-excitable fasciculations
  CurareTubocurarine = 5u, // Competitive nAChR antagonist at neuromuscular junction
};

enum class SensoryBodySite : uint8_t {
  LipsFace = 0u,
  Fingertips = 1u,
  NeckShoulder = 2u,
  Forearm = 3u,
  AnteriorTrunk = 4u,
  PosteriorBack = 5u,
  ThighCalf = 6u,
  PlantarFoot = 7u,
};

struct AxonConductionInput {
  AxonFiberClass fiber = AxonFiberClass::A_Beta;
  float axon_diameter_um = 9.0f;           // 0 = use canonical class default
  float myelin_integrity_01 = 1.0f;        // 1.0 = healthy Schwann/oligo sheath; <0.4 = severe demyelination (MS/GBS)
  float local_temp_c = 36.5f;              // Tissue temperature modulating Q10 channel kinetics
  NeurotoxinAgent toxin = NeurotoxinAgent::None;
  float toxin_dose_01 = 0.0f;              // [0, 1] normalized pharmacological exposure
  float pathway_length_m = 0.85f;          // Propagation distance (e.g., fingertip -> spinal cord)
};

struct AxonConductionResult {
  float g_ratio = 0.68f;                   // Inner/outer myelin diameter ratio (optimal ~0.60-0.77; 1.0 = unmyelinated)
  float conduction_velocity_mps = 55.0f;   // Effective saltatory / continuous conduction velocity (m/s)
  float safety_factor = 5.0f;              // Action-potential propagation safety factor (<1.0 = conduction block!)
  float latency_ms = 15.5f;                // Arrival latency along pathway_length_m
  float nmj_transmission_01 = 1.0f;        // Neuromuscular junction cholinergic transmission [0..1]
  float cholinergic_hyperexcitability_01 = 0.0f; // >0 under organophosphate AChE inhibition
  bool conduction_blocked = false;
};

struct SomatosensoryStimulus {
  SensoryBodySite site = SensoryBodySite::Forearm;
  float mechanical_pressure_kpa = 0.0f;    // Contact pressure (light touch <5 kPa; nociceptive >120 kPa)
  float gentle_stroke_vel_cms = 0.0f;      // Stroking speed (cm/s): C-Tactile pleasure peaks around 1-10 cm/s (~3 cm/s)
  float contact_temp_c = 33.0f;            // Contact stimulus temperature (C): warmth ~34-39C, noxious >43C or <12C
  float ischemia_01 = 0.0f;                // [0, 1] regional vascular occlusion / lactic acidosis
  float inflammation_01 = 0.0f;            // [0, 1] local prostaglandin/substance-P sensitization (hyperalgesia)
  float visceral_distension_01 = 0.0f;     // [0, 1] deep visceral stretch/spasm
  float nerve_entrapment_01 = 0.0f;        // [0, 1] focal demyelination / ectopic neuropathic discharge
  float a_beta_gate_rubbing_01 = 0.0f;     // [0, 1] Melzack-Wall Gate Control A-beta counter-stimulation
  float endorphin_modulation_01 = 0.20f;   // [0, 1] descending PAG/endorphin analgesia & hedonic boost
  float oxytocin_bond_01 = 0.25f;          // [0, 1] affective social/oxytocin amplification of CT pleasure
  NeurotoxinAgent local_anesthetic = NeurotoxinAgent::None;
  float anesthetic_dose_01 = 0.0f;
};

struct SomatosensoryResponse {
  // 7 Distinct Pain Channels (0.0 = none .. 10.0 = maximal clinical VAS)
  float pain_sharp_fast_a_delta = 0.0f;
  float pain_burning_aching_c = 0.0f;
  float pain_visceral_deep = 0.0f;
  float pain_ischemic_hypoxic = 0.0f;
  float pain_inflammatory_hyperalgesia = 0.0f;
  float pain_neuropathic_ectopic = 0.0f;
  float pain_referred_dermatomal = 0.0f;
  float total_pain_vas_0_10 = 0.0f;

  // Local Pleasure & Hedonic Valence Scale!
  float c_tactile_firing_hz = 0.0f;        // Affective CT unmyelinated firing rate (peaks ~35-50 Hz @ 3 cm/s, 33C)
  float local_pleasure_0_10 = 0.0f;        // [0..10] localized tactile/thermal pleasure intensity
  float hedonic_valence_m10_p10 = 0.0f;    // [-10..+10] unified net subjective valence (negative=pain, positive=pleasure)
  float mechanoreceptor_density_cm2 = 50.0f;
  float two_point_discrimination_mm = 15.0f;
  std::string dominant_sensation;
};

struct NerveTreeBuildResult {
  anatomy::ProceduralBoneMesh mesh;        // Single compact 3D peripheral nerve tree (`BoneMaterialKind::PeripheralNerve`)
  uint32_t nerve_trunks_built = 0u;
  uint32_t total_vertices = 0u;
  uint32_t total_triangles = 0u;
};

/// Evaluates saltatory myelinated / unmyelinated axon conduction velocity, g-ratio, Q10 thermal scaling,
/// demyelination failure, and neurotoxin pharmacology.
[[nodiscard]] AxonConductionResult evaluate_axon_conduction(const AxonConductionInput& in) noexcept;

/// Evaluates dual-valence somatosensory processing: 7 pain channels, Gate Control suppression,
/// C-Tactile affective pleasure curve, and net local hedonic valence (-10..+10).
[[nodiscard]] SomatosensoryResponse evaluate_somatosensory_response(
    const BodyGenome& genome,
    const SomatosensoryStimulus& stim);

/// Synthesizes a 3D anatomical Peripheral Nerve Tree (Spinal Cord, CN V/X, Brachial Plexus Radial/Median/Ulnar,
/// Intercostals, Phrenic, Lumbosacral Femoral/Sciatic/Tibial/Common Peroneal) anchored to live CT `FullSkeleton206`.
[[nodiscard]] NerveTreeBuildResult build_peripheral_nerve_tree(
    const anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome);

[[nodiscard]] NeurotoxinAgent parse_neurotoxin_agent(std::string_view token) noexcept;

}  // namespace bs::physiology
