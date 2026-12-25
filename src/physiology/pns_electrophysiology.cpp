// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/pns_electrophysiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr DermatomeMyotomeEntry kRootTable[] = {
    {"C3",  "Supraclavicular / Lateral Neck",        "Diaphragm (Phrenic C3-C5) / Trapezius", "None"},
    {"C4",  "Acromioclavicular Shoulder Cap",        "Diaphragm (Phrenic C3-C5) / Levator",   "None"},
    {"C5",  "Lateral Deltoid Regimental Badge",      "Deltoid & Biceps Brachii",              "Biceps DTR (C5-C6)"},
    {"C6",  "Thumb & Lateral Forearm",               "Wrist Extensors (ECRL/ECRB)",           "Brachioradialis DTR (C6)"},
    {"C7",  "Middle Finger (Digit 3)",               "Triceps Brachii & Wrist Flexors",       "Triceps DTR (C7)"},
    {"C8",  "Little Finger (Digit 5) & Ulnar Palm",  "Finger Flexors (FDP) & Intrinsics",     "None"},
    {"T1",  "Medial Elbow / Proximal Forearm",       "First Dorsal Interosseous / Abductor",  "None"},
    {"T4",  "Nipple Line (4th Intercostal Space)",   "Intercostal Muscles (T4)",              "None"},
    {"T10", "Umbilicus (10th Intercostal Nerve)",    "Rectus Abdominis / Intercostals",       "Superficial Abdominal"},
    {"L2",  "Anterior Proximal Thigh",               "Iliopsoas Hip Flexors",                 "None"},
    {"L3",  "Medial Distal Thigh & Knee",            "Quadriceps Femoris",                    "Patellar DTR (L3-L4)"},
    {"L4",  "Medial Malleolus & Medial Shin",        "Tibialis Anterior (Ankle Dorsiflexion)","Patellar DTR (L3-L4)"},
    {"L5",  "Dorsum of Foot & Great Toe Webspace",   "Extensor Hallucis Longus",              "None"},
    {"S1",  "Lateral Foot & Plantar Heel",           "Gastrocnemius / Soleus Plantarflexion", "Achilles DTR (S1)"},
    {"S2",  "Posterior Thigh & Perianal Margin",     "Hamstrings & Pelvic Floor",             "Bulbocavernosus (S2-S4)"},
    {"S3",  "Medial Buttock / Perineum",             "External Anal & Urethral Sphincters",   "Anal Wink (S2-S4)"},
    {"S4",  "Perianal Saddle Region",                "Levator Ani / Pelvic Floor",            "Anal Wink (S2-S4)"},
};

}  // namespace

PnsElectrophysiologyState evaluate_pns_electrophysiology(
    const BodyGenome& genome,
    const PnsPhysiologyInput& in) noexcept {
  PnsElectrophysiologyState st{};

  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float height_m = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15));
  const float h_delta = height_m - 1.74f;  // Reference adult stature
  const float age_over_25 = std::max(0.0f, age - 25.0f);

  const float temp_c = std::clamp(in.tissue_temp_c, 22.0f, 41.0f);
  const float temp_shift_mps = (temp_c - 36.2f) * 1.95f;  // Kimura: ~1.8-2.2 m/s per C
  const float cts = std::clamp(in.carpal_tunnel_compression_01, 0.0f, 1.0f);
  const float cub = std::clamp(in.cubital_tunnel_compression_01, 0.0f, 1.0f);
  const float poly = std::clamp(in.axonal_polyneuropathy_01, 0.0f, 1.0f);
  const float demy = std::clamp(in.demyelination_01, 0.0f, 1.0f);
  const float stress = std::clamp(in.sympathetic_stress_01, 0.0f, 1.0f);

  // Evaluate toxin & myelin scaling via Phase 3.5 axon solver
  AxonConductionInput ax_in{};
  ax_in.fiber = AxonFiberClass::A_Alpha;
  ax_in.axon_diameter_um = 0.0f;  // Use canonical A-alpha class default (matching ax_ref!)
  ax_in.myelin_integrity_01 = 1.0f - 0.72f * demy;
  ax_in.local_temp_c = temp_c;
  ax_in.toxin = in.toxin;
  ax_in.toxin_dose_01 = std::clamp(in.toxin_dose_01, 0.0f, 1.0f);
  const auto ax_ref = evaluate_axon_conduction(AxonConductionInput{AxonFiberClass::A_Alpha, 0.0f, 1.0f, 36.2f, NeurotoxinAgent::None, 0.0f, 0.85f});
  const auto ax_cur = evaluate_axon_conduction(ax_in);
  const float myelin_toxin_scale = std::clamp(ax_cur.conduction_velocity_mps / std::max(1.0f, ax_ref.conduction_velocity_mps), 0.18f, 1.15f);

  // Stetson (1992): upper-limb NCV declines ~0.15 m/s/yr & ~3.2 m/s per +0.10 m height;
  // lower-limb NCV declines ~0.18 m/s/yr & ~4.5 m/s per +0.10 m height (longer distal axons).
  const float arm_age_drop = 0.15f * age_over_25;
  const float leg_age_drop = 0.18f * age_over_25;

  st.median_motor_ncv_mps = std::max(
      12.0f, (58.0f - arm_age_drop - 18.0f * h_delta + temp_shift_mps) * myelin_toxin_scale * (1.0f - 0.14f * poly - 0.10f * cts));
  st.ulnar_motor_ncv_mps = std::max(
      12.0f, (59.5f - arm_age_drop - 18.0f * h_delta + temp_shift_mps) * myelin_toxin_scale * (1.0f - 0.14f * poly - 0.34f * cub));
  st.radial_motor_ncv_mps = std::max(
      14.0f, (62.5f - arm_age_drop - 16.0f * h_delta + temp_shift_mps) * myelin_toxin_scale * (1.0f - 0.12f * poly));

  // Lower-limb nerves bear the primary brunt of length-dependent polyneuropathy!
  st.tibial_motor_ncv_mps = std::max(
      10.0f, (49.0f - leg_age_drop - 24.0f * h_delta + temp_shift_mps * 0.85f) * myelin_toxin_scale * (1.0f - 0.28f * poly));
  st.peroneal_motor_ncv_mps = std::max(
      10.0f, (50.0f - leg_age_drop - 24.0f * h_delta + temp_shift_mps * 0.85f) * myelin_toxin_scale * (1.0f - 0.30f * poly));
  st.sural_sensory_ncv_mps = std::max(
      10.0f, (51.5f - leg_age_drop - 22.0f * h_delta + temp_shift_mps * 0.85f) * myelin_toxin_scale * (1.0f - 0.36f * poly));

  // Distal Motor Latency & Sensory Nerve Action Potential (SNAP) Amplitudes (uV)
  st.median_distal_latency_ms = (3.35f + 0.008f * age_over_25 + 4.8f * cts + 2.2f * demy) / std::max(0.45f, myelin_toxin_scale);
  st.median_sensory_snap_uv = std::max(1.5f, (40.0f - 0.24f * age_over_25) * (1.0f - 0.78f * cts) * (1.0f - 0.35f * poly));
  st.sural_sensory_snap_uv  = std::max(0.5f, (19.0f - 0.16f * age_over_25) * (1.0f - 0.92f * poly) * (1.0f - 0.30f * demy));

  // Late-response round-trip reflex latencies (Kimura 4th ed.): scale directly with limb path length & 1/NCV
  const float arm_path_m = 0.74f * (height_m / 1.74f);
  const float leg_path_m = 0.86f * (height_m / 1.74f);
  st.median_f_wave_latency_ms = 1.0f + (2.0f * arm_path_m / st.median_motor_ncv_mps) * 1000.0f + 2.4f * cts;
  st.tibial_h_reflex_latency_ms = 1.5f + (1.42f * leg_path_m / st.tibial_motor_ncv_mps) * 1000.0f + 1.8f * poly;
  st.phrenic_latency_ms = 6.7f * (height_m / 1.74f) / std::max(0.45f, myelin_toxin_scale);
  st.facial_cn7_latency_ms = 3.05f / std::max(0.45f, myelin_toxin_scale);

  // Autonomic Sympathetic Chain vs Vagus (CN X) HRV Balance (Shaffer & Ginsberg 2017)
  const float age_vagal_decay = std::exp(-0.0175f * age_over_25);  // ~64 ms @ 23y -> ~22 ms @ 85y
  st.sympathetic_tone_01 = std::clamp(0.24f + 0.68f * stress + 0.002f * age_over_25, 0.08f, 0.98f);
  st.parasympathetic_vagal_tone_01 = std::clamp((0.76f - 0.60f * stress) * (0.42f + 0.58f * age_vagal_decay) * (1.0f - 0.35f * poly), 0.05f, 0.95f);
  st.hrv_rmssd_ms = std::clamp(66.0f * age_vagal_decay * (1.0f - 0.68f * stress) * (1.0f - 0.42f * poly), 6.0f, 110.0f);
  st.vagal_baroreflex_gain_ms_mmhg = std::clamp(15.2f * age_vagal_decay * (1.0f - 0.55f * stress) * (1.0f - 0.38f * poly), 2.0f, 24.0f);

  st.carpal_tunnel_positive = (st.median_distal_latency_ms > 4.4f);
  st.length_dependent_neuropathy = (st.sural_sensory_snap_uv < 6.0f && st.tibial_motor_ncv_mps < 40.0f);
  st.demyelinating_slowing = (st.median_motor_ncv_mps < 38.0f || st.ulnar_motor_ncv_mps < 38.0f);
  return st;
}

DermatomeMyotomeEntry lookup_dermatome_myotome(std::string_view root_label) noexcept {
  for (const auto& e : kRootTable) {
    if (e.root_label == root_label) return e;
  }
  return {"Unknown", "Unspecified Dermatome", "Unspecified Myotome", "None"};
}

}  // namespace bs::physiology
