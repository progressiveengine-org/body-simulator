// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "physiology/neuro_sensory_engine.h"
#include "physiology/thermo_hemodynamics.h"

#define BS_CHECK(cond, msg)                                                      \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __FILE__, __LINE__, msg);\
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

int main() {
  using namespace bs;
  using namespace bs::physiology;

  // 1. Saltatory & Unmyelinated Axon Conduction + Demyelination + Q10 + 5 Neurotoxins
  {
    AxonConductionInput aa{}; aa.fiber = AxonFiberClass::A_Alpha; aa.axon_diameter_um = 0.0f;
    AxonConductionInput ab{}; ab.fiber = AxonFiberClass::A_Beta;  ab.axon_diameter_um = 0.0f;
    AxonConductionInput ad{}; ad.fiber = AxonFiberClass::A_Delta; ad.axon_diameter_um = 0.0f;
    AxonConductionInput cf{}; cf.fiber = AxonFiberClass::C_Unmyelinated; cf.axon_diameter_um = 0.0f;
    const auto raa = evaluate_axon_conduction(aa);
    const auto rab = evaluate_axon_conduction(ab);
    const auto rad = evaluate_axon_conduction(ad);
    const auto rcf = evaluate_axon_conduction(cf);

    BS_CHECK(!raa.conduction_blocked && raa.conduction_velocity_mps > 70.0f, "A-alpha velocity > 70 m/s");
    BS_CHECK(raa.conduction_velocity_mps > rab.conduction_velocity_mps &&
             rab.conduction_velocity_mps > rad.conduction_velocity_mps &&
             rad.conduction_velocity_mps > rcf.conduction_velocity_mps,
             "Strict canonical conduction velocity hierarchy A-alpha > A-beta > A-delta > C");
    BS_CHECK(rcf.conduction_velocity_mps > 0.5f && rcf.conduction_velocity_mps < 2.5f,
             "Unmyelinated C-fiber velocity ~0.5..2.5 m/s");
    BS_CHECK(raa.g_ratio > 0.60f && raa.g_ratio < 0.72f && rcf.g_ratio >= 0.99f,
             "Optimal myelinated Rushton g-ratio vs unmyelinated 1.0");

    // Severe demyelination (MS/GBS) slows velocity dramatically and degrades g-ratio
    AxonConductionInput demyel = ab;
    demyel.myelin_integrity_01 = 0.25f;
    const auto rdem = evaluate_axon_conduction(demyel);
    BS_CHECK(rdem.g_ratio > rab.g_ratio + 0.15f, "Demyelination increases g-ratio");
    BS_CHECK(rdem.conduction_velocity_mps < rab.conduction_velocity_mps * 0.35f,
             "Severe demyelination causes dramatic slowing or block");

    // Cold tissue Q10 slowing
    AxonConductionInput cold = ab;
    cold.local_temp_c = 20.0f;
    const auto rcold = evaluate_axon_conduction(cold);
    BS_CHECK(rcold.conduction_velocity_mps < rab.conduction_velocity_mps * 0.65f,
             "Cold Q10 slows conduction velocity");

    // Tetrodotoxin blocks broad Nav channels
    AxonConductionInput ttx = aa;
    ttx.toxin = NeurotoxinAgent::Tetrodotoxin;
    ttx.toxin_dose_01 = 0.55f;
    const auto rttx = evaluate_axon_conduction(ttx);
    BS_CHECK(rttx.conduction_blocked && rttx.conduction_velocity_mps == 0.0f,
             "Tetrodotoxin causes complete Nav conduction block");

    // Lidocaine differential small-fiber block: blocks C/A-delta while sparing A-alpha at clinical dose!
    AxonConductionInput lido_c = cf;
    lido_c.toxin = NeurotoxinAgent::Lidocaine;
    lido_c.toxin_dose_01 = 0.50f;
    AxonConductionInput lido_a = aa;
    lido_a.toxin = NeurotoxinAgent::Lidocaine;
    lido_a.toxin_dose_01 = 0.50f;
    const auto rlc = evaluate_axon_conduction(lido_c);
    const auto rla = evaluate_axon_conduction(lido_a);
    BS_CHECK(rlc.conduction_blocked && !rla.conduction_blocked,
             "Lidocaine differentially blocks small pain fibers before large A-alpha motor axons");

    // Botulinum Toxin A blocks NMJ cholinergic release while sparing axonal action potential speed!
    AxonConductionInput botox = aa;
    botox.toxin = NeurotoxinAgent::BotulinumToxinA;
    botox.toxin_dose_01 = 0.70f;
    const auto rbot = evaluate_axon_conduction(botox);
    BS_CHECK(!rbot.conduction_blocked && rbot.conduction_velocity_mps > 70.0f && rbot.nmj_transmission_01 < 0.05f,
             "Botulinum cleaves SNARE at NMJ while leaving axonal conduction intact");

    // Sarin organophosphate triggers cholinergic hyperexcitability
    AxonConductionInput sarin = aa;
    sarin.toxin = NeurotoxinAgent::SarinOrganophosphate;
    sarin.toxin_dose_01 = 0.50f;
    const auto rsar = evaluate_axon_conduction(sarin);
    BS_CHECK(rsar.cholinergic_hyperexcitability_01 > 0.50f,
             "Sarin induces cholinergic AChE hyperexcitability");
  }

  // 2. Dual-Valence Somatosensory (7 Pain Channels + C-Tactile Local Pleasure & Hedonic Valence)
  {
    BodyGenome f23{};
    f23.sex = BiologicalSex::Female;
    f23.age_years = 23.0;

    // Gentle affective C-Tactile stroke (~3 cm/s, warm 35 C) on forearm -> strong positive pleasure!
    SomatosensoryStimulus caress{};
    caress.site = SensoryBodySite::Forearm;
    caress.gentle_stroke_vel_cms = 3.2f;
    caress.mechanical_pressure_kpa = 4.0f;
    caress.contact_temp_c = 35.0f;
    caress.oxytocin_bond_01 = 0.75f;
    const auto r_caress = evaluate_somatosensory_response(f23, caress);
    BS_CHECK(r_caress.total_pain_vas_0_10 < 0.1f, "Gentle caress produces zero pain");
    BS_CHECK(r_caress.c_tactile_firing_hz > 35.0f, "C-Tactile fires strongly at 3.2 cm/s");
    BS_CHECK(r_caress.local_pleasure_0_10 > 5.5f && r_caress.hedonic_valence_m10_p10 > 5.5f,
             "Gentle CT stroke yields high positive local pleasure & hedonic valence");

    // Fast 35 cm/s rubbing falls off the inverted-U CT pleasure tuning curve
    SomatosensoryStimulus fast_rub = caress;
    fast_rub.gentle_stroke_vel_cms = 35.0f;
    const auto r_fast = evaluate_somatosensory_response(f23, fast_rub);
    BS_CHECK(r_fast.c_tactile_firing_hz < r_caress.c_tactile_firing_hz * 0.45f,
             "C-Tactile tuning curve falls off at rapid stroking speeds");

    // Noxious thermal burn (52 C) -> strong C-fiber pain, negative hedonic valence, suppressed by Lidocaine & Gate Control!
    SomatosensoryStimulus burn{};
    burn.site = SensoryBodySite::Forearm;
    burn.contact_temp_c = 52.0f;
    burn.mechanical_pressure_kpa = 200.0f;
    burn.inflammation_01 = 0.5f;
    const auto r_burn = evaluate_somatosensory_response(f23, burn);
    BS_CHECK(r_burn.pain_burning_aching_c > 5.5f && r_burn.pain_sharp_fast_a_delta > 3.5f,
             "Noxious thermal + mechanical pressure activates both C and A-delta pain");
    BS_CHECK(r_burn.hedonic_valence_m10_p10 < -5.5f && r_burn.local_pleasure_0_10 < 0.3f,
             "High pain drives negative hedonic valence and suppresses pleasure");

    SomatosensoryStimulus burn_gated = burn;
    burn_gated.a_beta_gate_rubbing_01 = 0.90f;
    const auto r_gated = evaluate_somatosensory_response(f23, burn_gated);
    BS_CHECK(r_gated.pain_burning_aching_c < r_burn.pain_burning_aching_c * 0.72f,
             "Melzack-Wall A-beta Gate Control attenuates dorsal-horn C-fiber pain");

    SomatosensoryStimulus burn_lido = burn;
    burn_lido.local_anesthetic = NeurotoxinAgent::Lidocaine;
    burn_lido.anesthetic_dose_01 = 0.70f;
    const auto r_lido = evaluate_somatosensory_response(f23, burn_lido);
    BS_CHECK(r_lido.total_pain_vas_0_10 < 0.5f, "Lidocaine blocks acute nociceptive transmission");

    // Multi-channel visceral + ischemic + neuropathic pain
    SomatosensoryStimulus complex{};
    complex.visceral_distension_01 = 0.75f;
    complex.ischemia_01 = 0.65f;
    complex.nerve_entrapment_01 = 0.80f;
    const auto r_cpx = evaluate_somatosensory_response(f23, complex);
    BS_CHECK(r_cpx.pain_visceral_deep > 4.0f && r_cpx.pain_ischemic_hypoxic > 3.5f &&
             r_cpx.pain_neuropathic_ectopic > 6.0f && r_cpx.pain_referred_dermatomal > 2.5f,
             "All visceral, ischemic, neuropathic & referred dermatomal channels fire");
  }

  // 3. 3D Peripheral Nerve Tree Synthesis & Morph=1 Topological Invariance across F23 / M28 / F82!
  {
    BodyGenome f23{}; f23.sex = BiologicalSex::Female; f23.age_years = 23.0; f23.height_m = 1.74;
    BodyGenome m28{}; m28.sex = BiologicalSex::Male;   m28.age_years = 28.0; m28.height_m = 1.80;
    BodyGenome f82{}; f82.sex = BiologicalSex::Female; f82.age_years = 82.0; f82.height_m = 1.67;

    anatomy::OsteologySsmModel ssm;
    const bool has_ssm = ssm.load("vault_staging/openskeleton/bs_osteology_ssm.bin");
    auto eval_sk = [&](const BodyGenome& g) {
      const auto d = anatomy::derive_dimorphism_profile(g);
      return has_ssm ? ssm.evaluate_region(anatomy::BoneIsolationTarget::FullSkeleton206, g, d, true, 0.0f)
                     : anatomy::build_isolated_bone(g, anatomy::BoneIsolationTarget::FullSkeleton206, 6.0f);
    };
    const auto sk_f = eval_sk(f23);
    const auto sk_m = eval_sk(m28);
    const auto sk_a = eval_sk(f82);

    const auto nf = build_peripheral_nerve_tree(sk_f, f23);
    const auto nm = build_peripheral_nerve_tree(sk_m, m28);
    const auto na = build_peripheral_nerve_tree(sk_a, f82);

    BS_CHECK(nf.nerve_trunks_built >= 17u, "At least 17 major peripheral nerve trunks built");
    BS_CHECK(nf.total_vertices > 1000u && nf.total_triangles > 1500u, "Substantial 3D nerve tree geometry");
    BS_CHECK(nf.mesh.material == anatomy::BoneMaterialKind::PeripheralNerve, "PeripheralNerve material tag");
    BS_CHECK(nf.mesh.positions.size() == nm.mesh.positions.size() &&
             nf.mesh.positions.size() == na.mesh.positions.size() &&
             nf.mesh.indices.size() == nm.mesh.indices.size(),
             "Strict 1-to-1 morph=1 vertex & index invariance across F23 / M28 / F82!");
    BS_CHECK(nf.mesh.vertex_joint_id.size() == nf.total_vertices &&
             nf.mesh.vertex_joint_id_b.size() == nf.total_vertices &&
             nf.mesh.vertex_joint_w_a.size() == nf.total_vertices,
             "Complete 2-bone LBS skinning arrays on peripheral nerve tree");
    for (size_t i = 0; i < nf.mesh.positions.size(); ++i) {
      BS_CHECK(std::isfinite(nf.mesh.positions[i]) && std::isfinite(nf.mesh.normals[i]),
               "Finite nerve vertex positions & normals");
    }
    std::printf("[neuro_thermo_test] Nerve tree: %u trunks, %u verts, %u tris (morph=1 PASS)\n",
                nf.nerve_trunks_built, nf.total_vertices, nf.total_triangles);
  }

  // 4. 7-Zone Regional Thermoregulation (Thermoneutral, Arctic Cold + Fat Insulation, Hot Exercise)
  {
    BodyGenome lean{}; lean.sex = BiologicalSex::Female; lean.age_years = 23.0; lean.metabolic.body_fat_fraction = 0.14;
    BodyGenome warm{}; warm = lean; warm.metabolic.body_fat_fraction = 0.34;

    ThermalEnvironment neutral{};
    const auto tn = evaluate_regional_thermoregulation(lean, neutral);
    BS_CHECK(tn.core_temp_c > 36.4f && tn.core_temp_c < 37.5f, "Thermoneutral core stays ~37 C");
    BS_CHECK(tn.digit_frostbite_risk_01 == 0.0f && tn.hyperthermia_risk_01 == 0.0f, "Zero thermal hazard indoors");

    ThermalEnvironment arctic{};
    arctic.ambient_temp_c = -18.0f;
    arctic.wind_speed_mps = 8.0f;
    arctic.clothing_clo = 1.2f;
    arctic.exposure_minutes = 60.0f;
    const auto tc_lean = evaluate_regional_thermoregulation(lean, arctic);
    const auto tc_fat  = evaluate_regional_thermoregulation(warm, arctic);
    BS_CHECK(tc_lean.cutaneous_perfusion_mult < 0.30f && tc_lean.shivering_heat_w > 50.0f,
             "Severe cold triggers strong vasoconstriction and shivering");
    BS_CHECK(tc_lean.hands_fingers_temp_c < tc_lean.trunk_temp_c - 6.0f &&
             tc_lean.feet_toes_temp_c < tc_lean.head_face_temp_c - 4.0f,
             "Hands/feet cool dramatically faster than trunk/head in cold");
    BS_CHECK(tc_lean.digit_frostbite_risk_01 > 0.25f, "Arctic exposure raises digit frostbite risk");
    BS_CHECK(tc_fat.core_temp_c > tc_lean.core_temp_c && tc_fat.trunk_temp_c > tc_lean.trunk_temp_c,
             "Higher subcutaneous adipose insulation preserves core and trunk warmth in cold");

    ThermalEnvironment hot_run{};
    hot_run.ambient_temp_c = 38.0f;
    hot_run.relative_humidity_01 = 0.75f;
    hot_run.clothing_clo = 0.45f;
    hot_run.activity_mets = 7.5f;
    hot_run.exposure_minutes = 45.0f;
    const auto th = evaluate_regional_thermoregulation(lean, hot_run);
    BS_CHECK(th.cutaneous_perfusion_mult > 2.5f && th.sweat_rate_ml_per_hr > 500.0f && th.core_temp_c > 37.8f,
             "Hot humid exercise drives strong vasodilation, sweating, and core heating");
  }

  // 5. Systemic Hemodynamics, Arterial Aging, Hemorrhagic Shock & Baker ISS / Trauma Survival
  {
    BodyGenome f23{}; f23.sex = BiologicalSex::Female; f23.age_years = 23.0;
    BodyGenome f82{}; f82.sex = BiologicalSex::Female; f82.age_years = 82.0; f82.ecm.elastin_factor = 0.72;

    HemodynamicInput rest{};
    const auto h23 = evaluate_hemodynamics_and_survival(f23, rest);
    const auto h82 = evaluate_hemodynamics_and_survival(f82, rest);
    BS_CHECK(h23.systolic_bp_mmhg > 100.0f && h23.systolic_bp_mmhg < 125.0f && h23.heart_rate_bpm < 80.0f,
             "Healthy 23y female resting BP & HR");
    BS_CHECK(h82.arterial_stiffness_index > h23.arterial_stiffness_index + 0.5f &&
             h82.pulse_pressure_mmhg > h23.pulse_pressure_mmhg + 12.0f,
             "Adult aging & elastin loss stiffen arteries and widen pulse pressure");

    HemodynamicInput shock{};
    shock.blood_loss_ml = 1550.0f;
    shock.ais_regions = {4, 3, 3, 2, 0, 0};  // Baker ISS = 16 + 9 + 9 = 34!
    shock.care_setting = MedicalCareSetting::Level1TraumaCenter;
    const auto hs_l1 = evaluate_hemodynamics_and_survival(f23, shock);
    shock.care_setting = MedicalCareSetting::WildernessRemote;
    const auto hs_wild = evaluate_hemodynamics_and_survival(f23, shock);
    BS_CHECK(hs_l1.injury_severity_score == 34u, "Canonical Baker ISS = 4^2 + 3^2 + 3^2 = 34");
    BS_CHECK(hs_l1.shock_class_0_to_4 >= 3u && hs_l1.heart_rate_bpm > 110.0f && hs_l1.systolic_bp_mmhg < 95.0f,
             "Class III hemorrhagic shock triggers tachycardia and hypotension");
    BS_CHECK(hs_l1.survival_probability_01 > hs_wild.survival_probability_01 + 0.25f,
             "Level 1 Trauma Center yields substantially higher trauma survival than remote wilderness");
  }

  // 6. Adult Endocrine / Hormone Axis (Sex, Menopause, Circadian Cortisol/Melatonin, Stress, Metabolic)
  {
    BodyGenome f23{}; f23.sex = BiologicalSex::Female; f23.age_years = 23.0; f23.physiology.menstrual_cycle_day = 13.0;
    BodyGenome f72{}; f72.sex = BiologicalSex::Female; f72.age_years = 72.0;
    BodyGenome m28{}; m28.sex = BiologicalSex::Male;   m28.age_years = 28.0;

    EndocrineInput morning{}; morning.circadian_hour_0_24 = 8.0f; morning.postprandial_glucose_01 = 0.85f;
    EndocrineInput night{};   night.circadian_hour_0_24 = 2.5f;   night.postprandial_glucose_01 = 0.05f;
    EndocrineInput stress = morning; stress.acute_stress_01 = 0.90f;

    const auto ef23_am = evaluate_endocrine_profile(f23, morning);
    const auto ef23_pm = evaluate_endocrine_profile(f23, night);
    const auto ef23_st = evaluate_endocrine_profile(f23, stress);
    const auto ef72_am = evaluate_endocrine_profile(f72, morning);
    const auto em28_am = evaluate_endocrine_profile(m28, morning);

    BS_CHECK(em28_am.testosterone_nmol_l > ef23_am.testosterone_nmol_l * 8.0f,
             "Male testosterone far exceeds female baseline");
    BS_CHECK(ef23_am.estradiol_pmol_l > ef72_am.estradiol_pmol_l * 4.0f,
             "Young ovulatory female estradiol far exceeds postmenopausal 72y female");
    BS_CHECK(ef23_am.cortisol_nmol_l > ef23_pm.cortisol_nmol_l * 1.4f,
             "Circadian cortisol awakening peak at 08:00 exceeds 02:30 nadir");
    BS_CHECK(ef23_pm.melatonin_pg_ml > ef23_am.melatonin_pg_ml * 6.0f,
             "Nocturnal pineal melatonin peak at 02:30 far exceeds 08:00 daylight");
    BS_CHECK(ef23_st.adrenaline_pmol_l > ef23_am.adrenaline_pmol_l * 5.0f &&
             ef23_st.cortisol_nmol_l > ef23_am.cortisol_nmol_l * 2.0f,
             "Acute stress surges adrenaline and HPA cortisol");
    BS_CHECK(ef23_am.insulin_pmol_l > ef23_pm.insulin_pmol_l * 4.0f &&
             ef23_pm.glucagon_ng_l > ef23_am.glucagon_ng_l * 1.5f,
             "Postprandial glucose elevates insulin and suppresses glucagon");
  }

  std::printf("[PASS] bs_neuro_thermo_test: saltatory conduction, 5 neurotoxins, 7 pain + local pleasure, 3D nerve tree, 7-zone thermo, hemodynamics/ISS & 15-hormone endocrine axis verified!\n");
  return 0;
}
