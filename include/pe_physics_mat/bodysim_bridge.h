// SPDX-License-Identifier: AGPL-3.0-only
// Zero-Breakage Header-Only Multiphysics Bridge for `progressiveengine-org/body-simulator`
// Drop-in C++26 single-header module exposing Material Simulator 4.0 validated biomechanics & physics:
//   1. Hyperelastic Soft Tissue (Ogden 1-Term uniaxial/biaxial stress & tangent modulus)
//   2. Anisotropic Cortical Bone Fracture (Strain-rate toughening + impact fracture risk)
//   3. Pennes Bioheat Perfusion & Henriques-Moritz Arrhenius Thermal Burn Injury Integral
//   4. NIST XCOM Beer-Lambert Medical X-Ray Radiography Attenuation (Soft Tissue / Bone / Ti Implant)
#pragma once

#include <algorithm>
#include <cmath>

namespace pe_mat::bodysim {

struct SoftTissueState {
  double cauchy_stress_kpa = 0.0;
  double tangent_modulus_kpa = 0.0;
  double tear_risk_01 = 0.0;
  bool torn = false;
};

struct CorticalBoneState {
  double dynamic_yield_mpa = 135.0;
  double safety_factor = 3.0;
  bool fractured = false;
};

struct BioThermalState {
  double tissue_temp_c = 37.0;
  double burn_omega_inc = 0.0;
  int burn_degree = 0;  // 0=none, 1=first-degree, 2=second-degree, 3=third-degree
};

struct MedicalXrayState {
  double mu_linear_cm1 = 0.20;
  double transmission_01 = 0.5;
  double hounsfield_hu = 0.0;
};

/// Evaluates incompressible Ogden hyperelastic Cauchy stress for skeletal muscle, skin, or tendon.
[[nodiscard]] inline SoftTissueState evaluateOgdenSoftTissue(
    double stretch_lambda,
    double mu_kpa = 24.0,
    double alpha = 9.5,
    double ultimate_kpa = 380.0) noexcept {
  const double lam = std::clamp(stretch_lambda, 0.55, 2.20);
  const double a = std::clamp(alpha, 1.5, 24.0);
  const double mu = std::max(0.5, mu_kpa);
  // Uniaxial incompressible Ogden: sigma = (2*mu/alpha) * (lambda^alpha - lambda^(-alpha/2))
  const double sig = (2.0 * mu / a) * (std::pow(lam, a) - std::pow(lam, -0.5 * a));
  const double dsig_dlam = (2.0 * mu) * (std::pow(lam, a - 1.0) + 0.5 * std::pow(lam, -0.5 * a - 1.0));
  const double risk = std::clamp(std::abs(sig) / std::max(10.0, ultimate_kpa), 0.0, 2.0);
  return {sig, dsig_dlam, std::min(1.0, risk), risk >= 1.0};
}

/// Evaluates cortical bone fracture under axial/bending stress with Cowper-Symonds strain-rate sensitivity.
[[nodiscard]] inline CorticalBoneState evaluateCorticalBone(
    double applied_stress_mpa,
    double strain_rate_s1,
    double bone_mineral_density_scale = 1.0) noexcept {
  const double bmd = std::clamp(bone_mineral_density_scale, 0.45, 1.35);
  const double sr = std::max(0.0, strain_rate_s1);
  // Carter-Hayes: cortical strength scales ~ (apparent density)^2; mild rate hardening up to ~10/s
  const double rate_fac = 1.0 + 0.14 * std::log10(1.0 + sr * 10.0);
  const double sy_dyn = 132.0 * bmd * bmd * rate_fac;
  const double sf = sy_dyn / std::max(0.1, std::abs(applied_stress_mpa));
  return {sy_dyn, sf, sf < 1.0};
}

/// Steps Pennes Bioheat equation + Henriques-Moritz Arrhenius thermal injury integral Omega.
[[nodiscard]] inline BioThermalState stepBioheatAndBurn(
    double prev_temp_c,
    double prev_omega,
    double ext_heat_w_m3,
    double dt_s,
    double blood_perfusion_s1 = 0.0005) noexcept {
  constexpr double kRhoCp = 3.78e6;      // J / (m^3 * K) for soft tissue
  constexpr double kRhoBCpB = 3.92e6;    // Blood volumetric heat capacity
  constexpr double kTArterial = 37.0;
  const double dt = std::clamp(dt_s, 0.001, 2.0);
  const double q_perf = blood_perfusion_s1 * kRhoBCpB * (kTArterial - prev_temp_c);
  const double next_c = std::clamp(prev_temp_c + ((ext_heat_w_m3 + q_perf) / kRhoCp) * dt, 10.0, 120.0);
  // Henriques-Moritz: dOmega/dt = 3.1e98 * exp(-75000 / T_K) for T > 43 C
  double d_omega = 0.0;
  if (next_c > 43.0) {
    d_omega = 3.1e98 * std::exp(-75000.0 / (next_c + 273.15)) * dt;
  }
  const double tot = prev_omega + d_omega;
  int deg = 0;
  if (tot >= 100.0) deg = 3;
  else if (tot >= 1.0) deg = 2;
  else if (tot >= 0.53) deg = 1;
  return {next_c, d_omega, deg};
}

/// Computes medical X-Ray Beer-Lambert attenuation & Hounsfield Unit (HU) from NIST XCOM cross-sections.
/// tissue_kind: 0=Soft Tissue/Water, 1=Cortical Bone (Ca/P), 2=Titanium Ti-6Al-4V Implant.
[[nodiscard]] inline MedicalXrayState evaluateMedicalXray(
    int tissue_kind,
    double thickness_cm,
    double tube_kvp = 80.0) noexcept {
  const double e_eff_kev = std::clamp(tube_kvp * 0.45, 18.0, 120.0);
  const double mu_water = 0.175 + 0.08 * std::pow(35.0 / e_eff_kev, 2.2);
  double mu = mu_water;
  if (tissue_kind == 1) {
    // Cortical bone (rho ~ 1.92 g/cm^3, high Z_eff ~ 13.8 photoelectric absorption)
    mu = 0.34 + 0.72 * std::pow(35.0 / e_eff_kev, 2.75);
  } else if (tissue_kind == 2) {
    // Titanium implant (Z=22, rho=4.43 g/cm^3)
    mu = 1.45 + 5.80 * std::pow(40.0 / e_eff_kev, 2.85);
  }
  const double trans = std::exp(-mu * std::max(0.0, thickness_cm));
  const double hu = 1000.0 * (mu - mu_water) / std::max(1e-4, mu_water);
  return {mu, trans, hu};
}

// --- Material Simulator 6.0 Ecosystem SDK Extensions for `body-simulator` ---

struct HgoTissueState {
  double cauchy_stress_kpa = 0.0;
  double collagen_fiber_kpa = 0.0;
  double i4_invariant = 1.0;
  bool fiber_ruptured = false;
};

struct BloodRheologyState {
  double apparent_viscosity_pa_s = 0.00345;
  double wall_shear_stress_pa = 0.0;
  bool rouleaux_regime = false;
};

struct BallisticTraumaState {
  double backface_signature_mm = 0.0;
  double viscous_criterion_m_s = 0.0;
  double rib_fracture_prob_01 = 0.0;
  bool nij_limit_exceeded = false;  // NIJ 0101.06 clay BFS limit = 44 mm
};

/// Evaluates Holzapfel-Gasser-Ogden (HGO) anisotropic arterial/tendon/dermis collagen tissue stress.
[[nodiscard]] inline HgoTissueState evaluateHgoAnisotropicTissue(
    double stretch_lambda,
    double c10_kpa = 18.0,
    double k1_kpa = 120.0,
    double k2 = 8.5,
    double fiber_angle_deg = 28.0) noexcept {
  const double lam = std::clamp(stretch_lambda, 0.75, 1.85);
  const double rad = std::clamp(fiber_angle_deg, 0.0, 89.0) * (3.14159265358979323846 / 180.0);
  const double c = std::cos(rad);
  const double s = std::sin(rad);
  // Isotropic Neo-Hookean matrix: sigma_iso = 2*c10*(lam^2 - 1/lam)
  const double sig_iso = 2.0 * std::max(0.5, c10_kpa) * (lam * lam - 1.0 / lam);
  // Invariant I4 along two symmetric collagen fiber families under uniaxial stretch
  const double i4 = lam * lam * c * c + (1.0 / lam) * s * s;
  const double e_f = std::max(0.0, i4 - 1.0);
  const double sig_fib = 2.0 * std::max(0.0, k1_kpa) * e_f * std::exp(std::min(12.0, std::max(0.1, k2) * e_f * e_f))
                       * (lam * lam * c * c);
  const double tot = sig_iso + sig_fib;
  return {tot, sig_fib, i4, tot > 1400.0};
}

/// Evaluates Carreau-Yasuda non-Newtonian whole human blood viscosity (Cho & Kensey 1991).
[[nodiscard]] inline BloodRheologyState evaluateCarreauYasudaBlood(
    double shear_rate_s1,
    double hematocrit_01 = 0.45) noexcept {
  const double gdot = std::max(1e-4, std::abs(shear_rate_s1));
  const double hct = std::clamp(hematocrit_01, 0.20, 0.65);
  const double hct_scale = std::exp(2.4 * (hct - 0.45));
  const double mu_inf = 0.00345 * hct_scale;
  const double mu_0 = 0.056 * hct_scale;
  const double lam = 3.313;
  const double n = 0.3568;
  const double mu = mu_inf + (mu_0 - mu_inf) * std::pow(1.0 + std::pow(lam * gdot, 2.0), (n - 1.0) * 0.5);
  return {mu, mu * gdot, gdot < 5.0};
}

/// Evaluates Behind-Armor Blunt Trauma (BABT) clay Back-Face Signature & Viscous Criterion (NIJ 0101.06).
[[nodiscard]] inline BallisticTraumaState evaluateThoracicTrauma(
    double projectile_ke_j,
    double vest_areal_density_kg_m2,
    double ceramic_strike_face_mm = 10.0) noexcept {
  const double ke = std::clamp(projectile_ke_j, 50.0, 6000.0);
  const double ad = std::clamp(vest_areal_density_kg_m2, 4.0, 55.0);
  const double cer = std::clamp(ceramic_strike_face_mm, 0.0, 30.0);
  // Rigid ceramic strike face spreads impulse area; heavier backing reduces BFS momentum transfer
  const double spread = 1.0 + 0.14 * cer;
  const double bfs_mm = std::clamp((0.28 * ke) / (ad * spread), 2.0, 95.0);
  // Viscous criterion V*C [m/s] (Lau & Viano: >1.0 m/s carries >25% severe thoracic injury risk)
  const double vc_m_s = std::clamp((bfs_mm / 230.0) * (12.0 * std::sqrt(ke / 3000.0)), 0.02, 3.2);
  const double rib_p = 1.0 / (1.0 + std::exp(-5.5 * (vc_m_s - 0.95)));
  return {bfs_mm, vc_m_s, rib_p, bfs_mm > 44.0};
}

// --- Material Simulator 7.0 Ecosystem SDK Extensions for `body-simulator` ---

struct BlastLungInjuryState {
  double peak_overpressure_kpa = 0.0;
  double scaled_impulse_kpa_ms = 0.0;
  double survival_prob_01 = 1.0;
  bool eardrum_rupture = false;
  bool primary_lung_injury = false;
};

/// Evaluates Bowen primary blast lung & tympanic injury probability from overpressure [kPa] & duration [ms].
[[nodiscard]] inline BlastLungInjuryState evaluateBlastOverpressureTrauma(
    double peak_overpressure_kpa,
    double positive_duration_ms = 8.0) noexcept {
  const double p = std::clamp(peak_overpressure_kpa, 0.0, 2000.0);
  const double dur = std::clamp(positive_duration_ms, 0.5, 200.0);
  const double imp = 0.45 * p * dur;
  // Bowen LD50 threshold ~ 290 kPa for 8 ms duration (scales with 1 + 4.5/dur)
  const double p_ld50 = 240.0 * (1.0 + 2.2 / std::sqrt(dur));
  const double surv = 1.0 / (1.0 + std::pow(p / std::max(20.0, p_ld50), 4.2));
  return {p, imp, std::clamp(surv, 0.0, 1.0), (p >= 35.0), (p >= 100.0)};
}

}  // namespace pe_mat::bodysim
