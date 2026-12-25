// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 5B Peripheral, Cranial & Autonomic Electrophysiology Engine (`bs_physiology`).
 *
 * Implements clinical Nerve Conduction Study (NCS) metrics scaled by adult age (18-95 y),
 * stature/limb length, temperature (Q10), focal entrapment (Carpal Tunnel / Cubital Tunnel),
 * length-dependent axonal polyneuropathy, demyelinating neuropathy, and autonomic
 * sympathetic/parasympathetic HRV balance (Stetson 1992, Kimura 4th ed., Shaffer 2017).
 */
#pragma once

#include <cstdint>
#include <string_view>

#include "core/body_params.h"
#include "physiology/neuro_sensory_engine.h"

namespace bs::physiology {

struct PnsPhysiologyInput {
  float tissue_temp_c = 36.2f;                // Limb skin/nerve temperature (C; Q10 ~2.0 m/s per C)
  float sympathetic_stress_01 = 0.22f;        // [0=deep rest/vagal .. 1=maximal fight-or-flight]
  float carpal_tunnel_compression_01 = 0.0f;  // [0=normal .. 1=severe median nerve entrapment at wrist]
  float cubital_tunnel_compression_01 = 0.0f; // [0=normal .. 1=ulnar nerve compression behind medial epicondyle]
  float axonal_polyneuropathy_01 = 0.0f;      // [0=healthy .. 1=length-dependent stocking-glove dying-back]
  float demyelination_01 = 0.0f;              // [0=intact myelin .. 1=severe GBS/CIDP segmental demyelination]
  NeurotoxinAgent toxin = NeurotoxinAgent::None;
  float toxin_dose_01 = 0.0f;
};

struct DermatomeMyotomeEntry {
  std::string_view root_label;       // e.g. "C6", "T4", "L4", "S1"
  std::string_view dermatome_zone;   // Clinical sensory landmark
  std::string_view key_myotome;      // Clinical indicator muscle / action
  std::string_view deep_tendon_reflex; // Associated DTR or "None"
};

struct PnsElectrophysiologyState {
  // Clinical Motor & Sensory Nerve Conduction Velocities (m/s)
  float median_motor_ncv_mps = 57.5f;
  float median_distal_latency_ms = 3.4f;
  float median_sensory_snap_uv = 38.0f;
  float ulnar_motor_ncv_mps = 59.0f;
  float radial_motor_ncv_mps = 62.0f;
  float tibial_motor_ncv_mps = 48.5f;
  float peroneal_motor_ncv_mps = 49.5f;
  float sural_sensory_ncv_mps = 51.0f;
  float sural_sensory_snap_uv = 18.0f;

  // Late-Response Reflex & Cranial Latencies (ms, scaled by stature & NCV)
  float median_f_wave_latency_ms = 26.5f;
  float tibial_h_reflex_latency_ms = 29.5f;
  float phrenic_latency_ms = 6.8f;
  float facial_cn7_latency_ms = 3.1f;

  // Autonomic Balance (Sympathetic Chain vs Vagus CN X Parasympathetic Tone)
  float sympathetic_tone_01 = 0.30f;
  float parasympathetic_vagal_tone_01 = 0.70f;
  float hrv_rmssd_ms = 62.0f;
  float vagal_baroreflex_gain_ms_mmhg = 14.5f;

  // Clinical Diagnostic Flags
  bool carpal_tunnel_positive = false;
  bool length_dependent_neuropathy = false;
  bool demyelinating_slowing = false;
};

/// Evaluates full-body clinical peripheral nerve conduction, late-response reflex latencies,
/// and autonomic sympathetic/parasympathetic HRV state for an adult BodyGenome (18-95 y).
[[nodiscard]] PnsElectrophysiologyState evaluate_pns_electrophysiology(
    const BodyGenome& genome,
    const PnsPhysiologyInput& in = {}) noexcept;

/// Canonical adult dermatome, myotome & deep tendon reflex lookup ("C5", "C6", "C7", "T4", "T10", "L4", "L5", "S1", "S2").
[[nodiscard]] DermatomeMyotomeEntry lookup_dermatome_myotome(std::string_view root_label) noexcept;

}  // namespace bs::physiology
