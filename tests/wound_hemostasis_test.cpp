// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "physiology/wound_hemostasis.h"

namespace {

int g_checks = 0;

void require(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] wound_hemostasis_test: %s\n", msg);
    std::exit(EXIT_FAILURE);
  }
}

void test_pulsatility_and_oxygenation() {
  using namespace bs::physiology;

  // Verify Wiggers/Windkessel pulse contour features: peak, dicrotic incisura, dicrotic wave, runoff.
  const float w_start = evaluate_arterial_pulse_waveform(0.00f);
  const float w_peak = evaluate_arterial_pulse_waveform(0.16f);
  const float w_incisura = evaluate_arterial_pulse_waveform(0.34f);
  const float w_dicrotic = evaluate_arterial_pulse_waveform(0.39f);
  const float w_diastole = evaluate_arterial_pulse_waveform(0.95f);
  require(w_start < 0.02f && w_peak > 0.98f, "Arterial waveform rises from 0 to systolic peak 1.0");
  require(w_incisura < w_peak - 0.50f && w_dicrotic > w_incisura + 0.05f,
          "Arterial waveform exhibits distinct dicrotic incisura and reflection notch");
  require(w_diastole < 0.08f, "Arterial waveform decays smoothly in late diastole");

  // Exact Hagen-Poiseuille sanity check: Q = pi * dP * r^4 / (8 * mu * L).
  const float q_hp = evaluate_hagen_poiseuille_flow_ml_s(60.0f, 0.15f, 0.0038f, 8.0f);
  require(std::isfinite(q_hp) && q_hp > 0.04f && q_hp < 0.07f,
          "Hagen-Poiseuille flow matches SI analytical value for 0.15 mm arteriole");

  WoundHemostasisConfig cfg{};
  cfg.heart_rate_bpm = 72.0f;
  cfg.systolic_mmhg = 120.0f;
  cfg.diastolic_mmhg = 74.0f;
  cfg.max_substep_dt_s = 0.01f;

  WoundHemostasisSolver solver(cfg);
  const uint32_t art_id = solver.add_bleeder_site(
      make_default_bleeder_site(BleederVesselKind::Arteriole, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}));
  const uint32_t ven_id = solver.add_bleeder_site(
      make_default_bleeder_site(BleederVesselKind::Venule, {0.01f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}));
  const uint32_t cap_id = solver.add_bleeder_site(
      make_default_bleeder_site(BleederVesselKind::Capillary, {0.02f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}));
  require(art_id != ven_id && ven_id != cap_id && solver.bleeder_count() == 3u,
          "Three distinct bleeder sites registered");

  float art_min = std::numeric_limits<float>::max();
  float art_max = 0.0f;
  float ven_min = std::numeric_limits<float>::max();
  float ven_max = 0.0f;
  float cap_sum = 0.0f;
  float ven_sum = 0.0f;
  float art_sum = 0.0f;
  int sample_count = 0;

  WoundFluidEmissionPacket art_sample{};
  WoundFluidEmissionPacket ven_sample{};
  WoundFluidEmissionPacket cap_sample{};

  // Sample 1 full cardiac cycle right at injury onset (0.0 -> 0.85 s at 100 Hz) before constriction dominates.
  for (int i = 0; i < 85; ++i) {
    const auto frame = solver.step(0.01f);
    require(frame.emissions.size() == 3u, "Frame emits one packet per registered bleeder");
    for (const auto& pkt : frame.emissions) {
      if (pkt.site_id == art_id) {
        art_min = std::min(art_min, pkt.flow_rate_ml_s);
        art_max = std::max(art_max, pkt.flow_rate_ml_s);
        art_sum += pkt.flow_rate_ml_s;
        if (i == 12) art_sample = pkt;
      } else if (pkt.site_id == ven_id) {
        ven_min = std::min(ven_min, pkt.flow_rate_ml_s);
        ven_max = std::max(ven_max, pkt.flow_rate_ml_s);
        ven_sum += pkt.flow_rate_ml_s;
        if (i == 12) ven_sample = pkt;
      } else if (pkt.site_id == cap_id) {
        cap_sum += pkt.flow_rate_ml_s;
        if (i == 12) cap_sample = pkt;
      }
    }
    ++sample_count;
  }

  const float art_ratio = art_max / std::max(1e-8f, art_min);
  const float ven_ratio = ven_max / std::max(1e-8f, ven_min);
  const float art_mean = art_sum / static_cast<float>(sample_count);
  const float ven_mean = ven_sum / static_cast<float>(sample_count);
  const float cap_mean = cap_sum / static_cast<float>(sample_count);

  require(art_ratio > 1.35f, "Arteriole exhibits clear systolic/diastolic pulsation (peak/trough > 1.35x)");
  require(ven_ratio < 1.15f, "Venule flow remains steady (minimal pulsatility)");
  require(cap_mean > 0.0f && cap_mean < ven_mean, "Capillary has lower weeping rate than venule");
  require(art_sample.fluid_kind == WoundFluidKind::ArterialBlood, "Arteriole emits ArterialBlood");
  require(ven_sample.fluid_kind == WoundFluidKind::VenousBlood, "Venule emits VenousBlood");
  require(cap_sample.fluid_kind == WoundFluidKind::CapillaryBlood, "Capillary emits CapillaryBlood");
  require(art_sample.oxygenation_spo2 > 0.93f && ven_sample.oxygenation_spo2 < 0.72f,
          "Arterial SpO2 (~0.97) significantly exceeds venous SpO2 (~0.68)");
  require(art_sample.linear_albedo_rgb[0] > ven_sample.linear_albedo_rgb[0] * 2.0f,
          "Arterial bright crimson albedo is substantially brighter red than dark maroon venous blood");
  require(art_sample.optical_roughness < 0.06f && ven_sample.optical_roughness < 0.06f,
          "Fresh liquid blood exhibits low glossy optical roughness (~0.04)");

  std::printf(
      "[Test 1 PASS] Pulsatility & Oxygenation: art peak/trough=%.2fx (mean=%.4f mL/s, SpO2=%.2f, R=%.2f), "
      "ven ratio=%.2fx (mean=%.4f mL/s, SpO2=%.2f, R=%.2f), cap mean=%.4f mL/s\n",
      art_ratio, art_mean, art_sample.oxygenation_spo2, art_sample.linear_albedo_rgb[0],
      ven_ratio, ven_mean, ven_sample.oxygenation_spo2, ven_sample.linear_albedo_rgb[0],
      cap_mean);
}

void test_hydrostatic_elevation_and_compression() {
  using namespace bs::physiology;

  auto measure_initial_flow = [](BleederVesselKind kind, float elev_m, float comp_mmhg, bool supine = false) {
    WoundHemostasisConfig cfg{};
    cfg.external_compression_mmhg = comp_mmhg;
    cfg.supine_posture = supine;
    WoundHemostasisSolver solver(cfg);
    auto site = make_default_bleeder_site(kind, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, elev_m);
    solver.add_bleeder_site(site);
    return solver.evaluate_current_frame().coagulum.instantaneous_flow_ml_s;
  };

  // Venous hydrostatic gradient: -0.5 m dependent >> 0.0 m heart level >> +0.5 m elevated.
  const float ven_dep = measure_initial_flow(BleederVesselKind::Venule, -0.5f, 0.0f);
  const float ven_heart = measure_initial_flow(BleederVesselKind::Venule, 0.0f, 0.0f);
  const float ven_elev = measure_initial_flow(BleederVesselKind::Venule, +0.5f, 0.0f);
  const float ven_supine_elev = measure_initial_flow(BleederVesselKind::Venule, +0.5f, 0.0f, true);
  const float ven_supine_dep = measure_initial_flow(BleederVesselKind::Venule, -0.5f, 0.0f, true);

  require(ven_dep > ven_heart * 2.5f, "Dependent limb (-0.5 m) substantially elevates venous bleeding");
  require(ven_elev < ven_heart * 0.40f, "Elevating limb (+0.5 m) markedly lowers venous bleeding");
  require(ven_elev < ven_dep * 0.10f, "Elevation (+0.5 m) cuts venous flow >10x vs dependent (-0.5 m)");
  require(std::fabs(ven_supine_elev - ven_supine_dep) < 1e-6f,
          "Supine posture eliminates vertical hydrostatic gradient");

  // Direct manual tamponade / compression at 50 mmHg collapses capillary & venous bleeding > 85%.
  const float cap_heart = measure_initial_flow(BleederVesselKind::Capillary, 0.0f, 0.0f);
  const float cap_comp50 = measure_initial_flow(BleederVesselKind::Capillary, 0.0f, 50.0f);
  const float ven_comp50_heart = measure_initial_flow(BleederVesselKind::Venule, 0.0f, 50.0f);
  const float ven_comp50_dep = measure_initial_flow(BleederVesselKind::Venule, -0.5f, 50.0f);

  const float cap_reduction = 1.0f - (cap_comp50 / std::max(1e-8f, cap_heart));
  const float ven_reduction_heart = 1.0f - (ven_comp50_heart / std::max(1e-8f, ven_heart));
  const float ven_reduction_dep = 1.0f - (ven_comp50_dep / std::max(1e-8f, ven_dep));

  require(cap_reduction > 0.85f, "50 mmHg compression collapses capillary bleeding by >85%");
  require(ven_reduction_heart > 0.85f, "50 mmHg compression collapses heart-level venous bleeding by >85%");
  require(ven_reduction_dep > 0.85f, "50 mmHg compression collapses dependent venous bleeding by >85%");

  std::printf(
      "[Test 2 PASS] Hydrostatics & Tamponade: venule (-0.5m=%.5f, 0m=%.5f, +0.5m=%.5f mL/s), "
      "50 mmHg collapse: cap=%.1f%%, ven_heart=%.1f%%, ven_dep=%.1f%%\n",
      ven_dep, ven_heart, ven_elev,
      cap_reduction * 100.0f, ven_reduction_heart * 100.0f, ven_reduction_dep * 100.0f);
}

void test_full_hemostasis_lifecycle() {
  using namespace bs::physiology;

  WoundHemostasisConfig cfg{};
  cfg.ambient_humidity = 0.40f;
  cfg.wound_cavity_volume_ml = 0.60f;
  WoundHemostasisSolver solver(cfg);
  solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Capillary, {0.0f, 1.0f, 0.0f}));
  solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Venule, {0.005f, 1.0f, 0.0f}));

  const auto f0 = solver.evaluate_current_frame();
  const float initial_flow = f0.coagulum.instantaneous_flow_ml_s;
  const float initial_visc = f0.coagulum.pool_viscosity_pa_s;
  const float initial_rough = f0.coagulum.coagulum_roughness;
  require(f0.coagulum.hemostasis_stage == HemostasisStage::ActiveBleeding,
          "Fresh incision starts in ActiveBleeding stage");
  require(initial_flow > 0.005f, "Initial dermal/venule cut bleeds actively");
  require(initial_visc > 0.0025f && initial_visc < 0.0060f, "Initial blood viscosity ~0.004 Pa*s");

  bool saw_vasoconstriction = false;
  bool saw_platelet_plug = false;
  bool saw_fibrin_clotting = false;
  bool saw_hemostasis_achieved = false;
  bool saw_scab_maturing = false;
  bool saw_clotting_blood_pkt = false;
  bool saw_serous_exudate_pkt = false;
  float peak_extensional_relax_s = 0.0f;
  float flow_at_35s = 0.0f;
  float hemostasis_time_s = -1.0f;

  WoundHemostasisFrame f_end{};
  for (int sec = 1; sec <= 900; ++sec) {
    const auto f = solver.step(1.0f);
    if (sec == 35) {
      flow_at_35s = f.coagulum.instantaneous_flow_ml_s;
    }
    switch (f.coagulum.hemostasis_stage) {
      case HemostasisStage::Vasoconstriction:
        saw_vasoconstriction = true;
        break;
      case HemostasisStage::PlateletPlug:
        saw_platelet_plug = true;
        break;
      case HemostasisStage::FibrinClotting:
        saw_fibrin_clotting = true;
        break;
      case HemostasisStage::HemostasisAchieved:
        saw_hemostasis_achieved = true;
        if (hemostasis_time_s < 0.0f) {
          hemostasis_time_s = f.simulation_time_s;
        }
        break;
      case HemostasisStage::ScabMaturing:
        saw_scab_maturing = true;
        if (hemostasis_time_s < 0.0f) {
          hemostasis_time_s = f.simulation_time_s;
        }
        break;
      default:
        break;
    }
    peak_extensional_relax_s = std::max(peak_extensional_relax_s, f.coagulum.pool_extensional_relaxation_s);
    for (const auto& pkt : f.emissions) {
      if (pkt.fluid_kind == WoundFluidKind::ClottingBlood && pkt.flow_rate_ml_s > 0.0f) {
        saw_clotting_blood_pkt = true;
      }
      if (pkt.fluid_kind == WoundFluidKind::SerousExudate && pkt.is_serous_exudate && pkt.flow_rate_ml_s > 0.0f) {
        saw_serous_exudate_pkt = true;
      }
    }
    f_end = f;
  }

  require(flow_at_35s < initial_flow * 0.65f, "Phase 1 vasoconstriction reduces bleeding by t=35s");
  require(saw_vasoconstriction, "Lifecycle visits Vasoconstriction stage");
  require(saw_platelet_plug, "Lifecycle visits PlateletPlug stage");
  require(saw_fibrin_clotting, "Lifecycle visits FibrinClotting stage");
  require(saw_hemostasis_achieved, "Lifecycle achieves HemostasisAchieved");
  require(saw_scab_maturing, "Lifecycle progresses to ScabMaturing by t=900s");
  require(saw_clotting_blood_pkt, "ClottingBlood packet emitted during Phase 3 fibrin polymerization");
  require(saw_serous_exudate_pkt && f_end.coagulum.total_serous_exudate_ml > 0.005f,
          "SerousExudate emitted during Phase 4 clot retraction");
  require(f_end.coagulum.all_vessels_sealed && f_end.coagulum.instantaneous_flow_ml_s < 1e-5f,
          "Active hemorrhagic flow drops to zero upon hemostasis");
  require(f_end.coagulum.pool_viscosity_pa_s > 2.0f,
          "Wound pool viscosity rises dramatically into viscoelastic fibrin gel regime (>2 Pa*s)");
  require(peak_extensional_relax_s > 0.12f,
          "Viscoelastic fibrin gel develops elevated extensional tackiness/stringing relaxation");
  require(f_end.coagulum.fibrin_maturity > 0.80f && f_end.coagulum.clot_fill_fraction > 0.35f,
          "Mature fibrin clot fills wound cavity");
  require(f_end.coagulum.scab_dryness > 0.25f && f_end.coagulum.coagulum_roughness > initial_rough + 0.25f,
          "Scab dries toward matte dark red-brown crust");
  require(f_end.coagulum.periwound_erythema > 0.25f && f_end.coagulum.periwound_edema_mm > 0.20f,
          "Periwound inflammatory erythema halo and edema develop smoothly");

  // Ambient humidity check: dry air (15% RH) dries scab faster than humid air (90% RH).
  WoundHemostasisConfig cfg_dry = cfg;
  cfg_dry.ambient_humidity = 0.15f;
  WoundHemostasisConfig cfg_wet = cfg;
  cfg_wet.ambient_humidity = 0.90f;
  WoundHemostasisSolver s_dry(cfg_dry);
  WoundHemostasisSolver s_wet(cfg_wet);
  s_dry.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Venule));
  s_wet.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Venule));
  const auto fd = s_dry.step(900.0f);
  const auto fw = s_wet.step(900.0f);
  require(fd.coagulum.scab_dryness > fw.coagulum.scab_dryness * 1.5f,
          "Lower ambient humidity accelerates outer scab desiccation");

  std::printf(
      "[Test 3 PASS] Full Lifecycle (0->900s): hemostasis_t=%.0fs, loss=%.3f mL, visc=%.4f->%.2f Pa*s, "
      "tau_E_peak=%.3fs, serous=%.4f mL, scab_dry=%.2f (15%%RH=%.2f vs 90%%RH=%.2f), "
      "rough=%.2f->%.2f, erythema=%.2f, edema=%.2f mm\n",
      hemostasis_time_s, f_end.coagulum.total_blood_loss_ml, initial_visc, f_end.coagulum.pool_viscosity_pa_s,
      peak_extensional_relax_s, f_end.coagulum.total_serous_exudate_ml,
      f_end.coagulum.scab_dryness, fd.coagulum.scab_dryness, fw.coagulum.scab_dryness,
      initial_rough, f_end.coagulum.coagulum_roughness,
      f_end.coagulum.periwound_erythema, f_end.coagulum.periwound_edema_mm);
}

void test_anticoagulated_vs_normal() {
  using namespace bs::physiology;

  auto run_profile = [](float platelet_comp, float coag_factor, float& out_stop_time_s, float& out_end_flow) {
    WoundHemostasisConfig cfg{};
    cfg.platelet_competency = platelet_comp;
    cfg.coagulation_factor = coag_factor;
    WoundHemostasisSolver solver(cfg);
    solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Capillary, {0.0f, 1.0f, 0.0f}));
    solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Venule, {0.01f, 1.0f, 0.0f}));

    out_stop_time_s = -1.0f;
    WoundHemostasisFrame f{};
    for (int sec = 1; sec <= 900; ++sec) {
      f = solver.step(1.0f);
      if (out_stop_time_s < 0.0f && f.coagulum.all_vessels_sealed) {
        out_stop_time_s = f.simulation_time_s;
      }
    }
    out_end_flow = f.coagulum.instantaneous_flow_ml_s;
    return f.coagulum.total_blood_loss_ml;
  };

  float norm_stop = -1.0f;
  float norm_end_flow = 0.0f;
  const float norm_loss = run_profile(1.0f, 1.0f, norm_stop, norm_end_flow);

  float anti_stop = -1.0f;
  float anti_end_flow = 0.0f;
  const float anti_loss = run_profile(1.0f, 0.2f, anti_stop, anti_end_flow);

  float plt_stop = -1.0f;
  float plt_end_flow = 0.0f;
  const float plt_loss = run_profile(0.2f, 1.0f, plt_stop, plt_end_flow);

  require(norm_stop > 150.0f && norm_stop < 550.0f && norm_end_flow < 1e-5f,
          "Normal coagulation (1.0) achieves timely hemostasis within 2.5-9 min");
  const float anti_eff_stop = (anti_stop < 0.0f) ? 900.0f : anti_stop;
  require(anti_eff_stop > norm_stop * 1.8f,
          "Anticoagulated (coagulation_factor=0.2) markedly prolongs bleeding duration");
  require(anti_loss > norm_loss * 2.0f,
          "Anticoagulated (coagulation_factor=0.2) more than doubles cumulative blood loss");
  require(plt_loss > norm_loss * 1.4f,
          "Thrombocytopenic (platelet_competency=0.2) increases cumulative blood loss vs normal");

  std::printf(
      "[Test 4 PASS] Anticoagulated vs Normal: normal(stop=%.0fs, loss=%.3f mL) vs "
      "coag=0.2(stop=%s, end_flow=%.5f mL/s, loss=%.3f mL, ratio=%.2fx) vs plt=0.2(loss=%.3f mL)\n",
      norm_stop, norm_loss,
      (anti_stop < 0.0f ? ">900s" : "sealed"), anti_end_flow, anti_loss, anti_loss / std::max(1e-6f, norm_loss),
      plt_loss);
}

void test_mechanical_rebleeding() {
  using namespace bs::physiology;

  WoundHemostasisConfig cfg{};
  WoundHemostasisSolver solver(cfg);
  solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Venule, {0.0f, 1.0f, 0.0f}));
  solver.add_bleeder_site(make_default_bleeder_site(BleederVesselKind::Capillary, {0.004f, 1.0f, 0.0f}));

  // Advance until early fibrin hemostasis is first achieved.
  WoundHemostasisFrame f_sealed{};
  bool reached_hemostasis = false;
  for (int sec = 1; sec <= 600; ++sec) {
    f_sealed = solver.step(1.0f);
    if (f_sealed.coagulum.all_vessels_sealed) {
      reached_hemostasis = true;
      break;
    }
  }
  require(reached_hemostasis, "Wound reaches early fibrin hemostasis before disruption test");
  require(f_sealed.coagulum.instantaneous_flow_ml_s < 1e-5f, "Flow is zero at early hemostasis");

  // Gentle sub-threshold touch (0.15) should NOT fracture the fibrin plug.
  const bool mild_broke = solver.apply_mechanical_disruption(0.15f);
  require(!mild_broke, "Gentle sub-threshold strain (0.15) preserves fibrin clot");

  // Strong wipe / joint stretch (0.85) exceeds immature fibrin tensile strength and triggers Rebleeding!
  const bool broke = solver.apply_mechanical_disruption(0.85f);
  require(broke, "Strong mechanical disruption (0.85) fractures immature fibrin clot");

  const auto f_rebleed = solver.step(1.0f);
  require(f_rebleed.coagulum.hemostasis_stage == HemostasisStage::Rebleeding,
          "Disrupted clot transitions into HemostasisStage::Rebleeding");
  require(!f_rebleed.coagulum.all_vessels_sealed && f_rebleed.coagulum.instantaneous_flow_ml_s > 0.0015f,
          "Mechanical disruption measurably restarts active hemorrhagic bleeding");

  // Verify subsequent secondary re-clotting eventually restores HemostasisAchieved.
  bool re_sealed = false;
  float reseal_elapsed_s = 0.0f;
  const float t_break = f_rebleed.simulation_time_s;
  for (int sec = 1; sec <= 700; ++sec) {
    const auto f = solver.step(1.0f);
    if (f.coagulum.all_vessels_sealed) {
      re_sealed = true;
      reseal_elapsed_s = f.simulation_time_s - t_break;
      break;
    }
  }
  require(re_sealed, "Re-bleeding wound successfully re-clots to HemostasisAchieved");

  std::printf(
      "[Test 5 PASS] Mechanical Disruption & Re-Bleeding: sealed@%.0fs (strength=%.2f), "
      "post-wipe flow=%.5f mL/s (stage=%s), re-sealed after %.0fs\n",
      f_sealed.simulation_time_s, f_sealed.coagulum.clot_tensile_strength_01,
      f_rebleed.coagulum.instantaneous_flow_ml_s,
      hemostasis_stage_name(f_rebleed.coagulum.hemostasis_stage),
      reseal_elapsed_s);
}

void test_large_arteriole_tamponade_and_baroreflex() {
  using namespace bs::physiology;

  // Large high-pressure arteriole (0.42 mm radius) resists spontaneous sealing without compression
  // and triggers realistic baroreceptor tachycardia & MAP drop once cumulative loss exceeds 10% TBV.
  WoundHemostasisConfig cfg{};
  cfg.total_blood_volume_ml = 4500.0f;
  WoundHemostasisSolver solver(cfg);

  BleederSiteInput large_art = make_default_bleeder_site(BleederVesselKind::Arteriole);
  large_art.vessel_radius_mm = 0.42f;
  large_art.segment_length_mm = 10.0f;
  large_art.arterial_pressure_ratio = 0.80f;
  solver.add_bleeder_site(large_art);

  // Early check (<10% TBV loss): baroreceptor compensation should remain quiet (0 delta).
  const auto f_early = solver.step(30.0f);
  require(f_early.coagulum.blood_loss_fraction_01 < 0.10f &&
          std::fabs(f_early.coagulum.hemodynamic_hr_delta_bpm) < 1e-4f,
          "Below 10% TBV blood loss, systemic HR delta remains at resting baseline");

  const auto f_uncomp = solver.step(570.0f);
  require(!f_uncomp.coagulum.all_vessels_sealed && f_uncomp.coagulum.instantaneous_flow_ml_s > 0.10f,
          "Large high-pressure arteriole resists spontaneous hemostasis without manual compression");
  require(f_uncomp.coagulum.total_blood_loss_ml > 550.0f,
          "Uncontrolled large arteriole loses >12% TBV (>550 mL) over 10 minutes");
  require(f_uncomp.coagulum.hemodynamic_hr_delta_bpm > 5.0f,
          "Baroreceptor compensation elevates heart rate once hemorrhage exceeds 10% TBV");
  require(f_uncomp.coagulum.hemodynamic_map_delta_mmhg < -1.0f,
          "Baroreceptor/hemorrhagic response lowers MAP past 10% TBV loss");

  const auto snaps = solver.vessel_snapshots();
  require(snaps.size() == 1u && !snaps[0].bleeding_stopped && snaps[0].shear_washout_01 > 0.50f,
          "Per-vessel diagnostic snapshot reports high shear washout preventing spontaneous seal");

  // Applying firm direct arterial compression (80 mmHg) reduces jet shear so fibrin seals the arteriole!
  solver.set_external_compression_mmhg(80.0f);
  bool sealed_with_tamponade = false;
  for (int sec = 1; sec <= 450; ++sec) {
    const auto f = solver.step(1.0f);
    if (f.coagulum.all_vessels_sealed) {
      sealed_with_tamponade = true;
      break;
    }
  }
  require(sealed_with_tamponade, "Firm direct manual compression enables fibrin sealing of large arteriole");

  // Verify reset_simulation() cleanly restores fresh t=0 state while retaining registered bleeders.
  solver.set_external_compression_mmhg(0.0f);
  solver.reset_simulation();
  const auto f_reset = solver.evaluate_current_frame();
  require(solver.bleeder_count() == 1u && f_reset.simulation_time_s == 0.0f &&
          f_reset.coagulum.total_blood_loss_ml == 0.0f && !f_reset.coagulum.all_vessels_sealed,
          "reset_simulation restores fresh t=0 state while keeping registered bleeder sites");

  std::printf(
      "[Test 6 PASS] Large Arteriole & Baroreflex: uncomp 600s loss=%.1f mL (%.1f%% TBV, "
      "HR_delta=+%.1f bpm, MAP_delta=%.1f mmHg, washout=%.2f, flow=%.3f mL/s), sealed cleanly under 80 mmHg tamponade\n",
      f_uncomp.coagulum.total_blood_loss_ml,
      f_uncomp.coagulum.blood_loss_fraction_01 * 100.0f,
      f_uncomp.coagulum.hemodynamic_hr_delta_bpm,
      f_uncomp.coagulum.hemodynamic_map_delta_mmhg,
      snaps[0].shear_washout_01,
      f_uncomp.coagulum.instantaneous_flow_ml_s);
}

}  // namespace

int main() {
  test_pulsatility_and_oxygenation();
  test_hydrostatic_elevation_and_compression();
  test_full_hemostasis_lifecycle();
  test_anticoagulated_vs_normal();
  test_mechanical_rebleeding();
  test_large_arteriole_tamponade_and_baroreflex();

  std::printf("[PASS] wound_hemostasis_test (%d assertions passed)\n", g_checks);
  return EXIT_SUCCESS;
}
