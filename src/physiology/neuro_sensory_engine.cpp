// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/neuro_sensory_engine.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_rig.h"

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline Vec3 norm3(Vec3 a) noexcept {
  const float l = len3(a);
  return (l > 1e-6f) ? Vec3{a.x / l, a.y / l, a.z / l} : Vec3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline Vec3 lerp3(Vec3 a, Vec3 b, float t) noexcept { return a + (b - a) * t; }
inline float gauss(float x, float s) noexcept {
  const float u = x / std::max(1e-5f, s);
  return std::exp(-0.5f * u * u);
}

struct BonePt {
  Vec3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f}, ctr{};
  bool ok = false;
};

std::unordered_map<std::string, BonePt> index_bones(const anatomy::ProceduralSkeleton& skel) {
  std::unordered_map<std::string, BonePt> out;
  for (const auto& p : skel.parts) {
    if (p.positions.size() < 9u) continue;
    if (p.name.rfind("Muscles_", 0) == 0 || p.name.rfind("Ligaments_", 0) == 0 ||
        p.name.rfind("Body_", 0) == 0 || p.name.rfind("Nerves_", 0) == 0 ||
        p.name.rfind("DriveSim_", 0) == 0) continue;
    BonePt b{};
    const size_t nv = p.positions.size() / 3u;
    double sx = 0, sy = 0, sz = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      b.bmin.x = std::min(b.bmin.x, x); b.bmax.x = std::max(b.bmax.x, x);
      b.bmin.y = std::min(b.bmin.y, y); b.bmax.y = std::max(b.bmax.y, y);
      b.bmin.z = std::min(b.bmin.z, z); b.bmax.z = std::max(b.bmax.z, z);
      sx += x; sy += y; sz += z;
    }
    b.ctr = {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
    b.ok = true;
    out.emplace(p.name, b);
  }
  return out;
}

// Append a smooth tapered nerve trunk along control points with smooth 2-bone LBS!
void append_nerve_polyline(
    anatomy::ProceduralBoneMesh& m,
    const std::vector<Vec3>& pts,
    const std::vector<uint8_t>& jids,
    float r_start_m,
    float r_end_m,
    int ring_seg = 8) {
  if (pts.size() < 2u || pts.size() != jids.size()) return;
  const uint8_t kMat = static_cast<uint8_t>(anatomy::BoneMaterialKind::PeripheralNerve);

  // Subdivide piecewise linear control points with Catmull-Rom-like midpoint smoothing for organic nerve paths!
  std::vector<Vec3> path;
  std::vector<uint8_t> pj_a, pj_b;
  std::vector<float> pw_a;
  const int sub = 3;
  for (size_t s = 0; s + 1 < pts.size(); ++s) {
    const Vec3 p0 = (s > 0) ? pts[s - 1u] : pts[s];
    const Vec3 p1 = pts[s];
    const Vec3 p2 = pts[s + 1u];
    const Vec3 p3 = (s + 2u < pts.size()) ? pts[s + 2u] : pts[s + 1u];
    const int k_max = (s + 2u == pts.size()) ? sub : (sub - 1);
    for (int k = 0; k <= k_max; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(sub);
      const float t2 = t * t, t3 = t2 * t;
      Vec3 c = ((p1 * 2.0f) + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
      path.push_back(c);
      pj_a.push_back(jids[s]);
      pj_b.push_back(jids[s + 1u]);
      pw_a.push_back(1.0f - t);
    }
  }

  const size_t n = path.size();
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3u);
  Vec3 prev_n{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < n; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, n - 1u));
    const Vec3 tang = norm3((i + 1u < n ? path[i + 1u] : path[i]) - (i > 0u ? path[i - 1u] : path[i]));
    Vec3 ref = prev_n;
    if (std::fabs(dot3(ref, tang)) > 0.92f) {
      ref = (std::fabs(tang.z) < 0.85f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    }
    const Vec3 b1 = norm3(cross3(tang, ref));
    const Vec3 b2 = norm3(cross3(tang, b1));
    prev_n = b1;

    const float rad = r_start_m + (r_end_m - r_start_m) * u;
    for (int k = 0; k < ring_seg; ++k) {
      const float th = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(ring_seg);
      const Vec3 off = b1 * (rad * std::cos(th)) + b2 * (rad * std::sin(th));
      const Vec3 vp = path[i] + off;
      const Vec3 vn = norm3(off);
      m.positions.push_back(vp.x); m.positions.push_back(vp.y); m.positions.push_back(vp.z);
      m.normals.push_back(vn.x);   m.normals.push_back(vn.y);   m.normals.push_back(vn.z);
      m.vertex_ao.push_back(235u);
      m.vertex_joint_id.push_back(pj_a[i]);
      m.vertex_joint_id_b.push_back(pj_b[i]);
      m.vertex_joint_w_a.push_back(pw_a[i]);
      m.vertex_material.push_back(kMat);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    const uint32_t r0 = base_v + static_cast<uint32_t>(i * static_cast<size_t>(ring_seg));
    const uint32_t r1 = base_v + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(ring_seg));
    for (int k = 0; k < ring_seg; ++k) {
      const uint32_t kn = static_cast<uint32_t>((k + 1) % ring_seg);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + static_cast<uint32_t>(k));
      m.indices.push_back(r1 + kn);
      m.indices.push_back(r0 + kn);
    }
  }
}

std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

}  // namespace

AxonConductionResult evaluate_axon_conduction(const AxonConductionInput& in) noexcept {
  AxonConductionResult r{};
  const float myelin = clampf(in.myelin_integrity_01, 0.0f, 1.0f);
  const float dose   = clampf(in.toxin_dose_01, 0.0f, 1.0f);
  const float temp_c = clampf(in.local_temp_c, 4.0f, 43.0f);

  // Canonical Hursh (1939) / Waxman diameter & myelination parameters
  float diam = in.axon_diameter_um;
  bool myelinated = true;
  if (diam <= 0.0f) {
    switch (in.fiber) {
      case AxonFiberClass::A_Alpha:        diam = 16.0f; break;
      case AxonFiberClass::A_Beta:         diam = 9.0f;  break;
      case AxonFiberClass::A_Delta:        diam = 3.0f;  break;
      case AxonFiberClass::B_Autonomic:    diam = 2.0f;  break;
      case AxonFiberClass::C_Unmyelinated: diam = 0.8f;  myelinated = false; break;
    }
  } else if (in.fiber == AxonFiberClass::C_Unmyelinated) {
    myelinated = false;
  }

  // Optimal Rushton g-ratio (~0.66) degrades toward 1.0 under demyelination (MS / GBS)
  r.g_ratio = myelinated ? (0.66f + 0.33f * (1.0f - myelin)) : 1.0f;
  // Base velocity: Hursh law (~5.8 * D m/s myelinated, ~1.5 * sqrt(D) m/s unmyelinated)
  float base_v = myelinated ? (5.8f * diam) : (1.55f * std::sqrt(std::max(0.15f, diam)));
  if (myelinated) {
    // Demyelination causes internodal current leakage -> dramatic slowing + safety factor collapse!
    const float saltatory_eff = 0.08f + 0.92f * std::pow(myelin, 1.85f);
    base_v *= saltatory_eff;
    r.safety_factor = 5.4f * (0.12f + 0.88f * std::pow(myelin, 1.5f));
  } else {
    r.safety_factor = 3.2f;
  }

  // Q10 thermal dependence (Q10 ~ 1.55 per 10 C relative to 37 C)
  const float q10_factor = std::pow(1.55f, (temp_c - 37.0f) / 10.0f);
  base_v *= q10_factor;
  if (temp_c < 10.0f) r.safety_factor *= clampf((temp_c - 4.0f) / 6.0f, 0.05f, 1.0f);

  // Pharmacological neurotoxin modulation
  float nav_avail = 1.0f;
  r.nmj_transmission_01 = 1.0f;
  r.cholinergic_hyperexcitability_01 = 0.0f;
  switch (in.toxin) {
    case NeurotoxinAgent::None:
      break;
    case NeurotoxinAgent::Tetrodotoxin:
      // Broad pore block of TTX-sensitive Nav channels (IC50 ~ 0.25 normalized dose)
      nav_avail = std::exp(-4.8f * dose);
      r.safety_factor *= nav_avail;
      base_v *= (0.15f + 0.85f * std::sqrt(nav_avail));
      break;
    case NeurotoxinAgent::Lidocaine: {
      // Differential small-fiber sensitivity: C & A-delta block at much lower concentrations than A-alpha!
      const float sens = (in.fiber == AxonFiberClass::C_Unmyelinated || in.fiber == AxonFiberClass::A_Delta)
                             ? 4.6f
                             : ((in.fiber == AxonFiberClass::A_Beta) ? 2.4f : 1.15f);
      nav_avail = std::exp(-sens * dose);
      r.safety_factor *= nav_avail;
      base_v *= (0.25f + 0.75f * nav_avail);
      break;
    }
    case NeurotoxinAgent::BotulinumToxinA:
      // Pure presynaptic SNARE/SNAP-25 cleavage at cholinergic NMJ: axonal AP velocity stays normal!
      if (in.fiber == AxonFiberClass::A_Alpha || in.fiber == AxonFiberClass::B_Autonomic) {
        r.nmj_transmission_01 = std::exp(-5.5f * dose);
      }
      break;
    case NeurotoxinAgent::SarinOrganophosphate:
      // Irreversible AChE phosphorylation -> sustained depolarizing cholinergic storm & fasciculations!
      r.cholinergic_hyperexcitability_01 = clampf(dose * 1.25f, 0.0f, 1.0f);
      if (in.fiber == AxonFiberClass::A_Alpha && dose > 0.65f) {
        // Depolarization block at extreme ACh overload
        r.nmj_transmission_01 = clampf(1.0f - (dose - 0.65f) * 2.2f, 0.15f, 1.0f);
      }
      break;
    case NeurotoxinAgent::CurareTubocurarine:
      // Competitive postsynaptic nAChR blockade on skeletal motor fibers (sensory spared!)
      if (in.fiber == AxonFiberClass::A_Alpha) {
        r.nmj_transmission_01 = std::exp(-4.5f * dose);
      }
      break;
  }

  r.conduction_blocked = (r.safety_factor < 1.0f);
  r.conduction_velocity_mps = r.conduction_blocked ? 0.0f : std::max(0.15f, base_v);
  r.latency_ms = r.conduction_blocked
                     ? 9999.0f
                     : (std::max(0.01f, in.pathway_length_m) / r.conduction_velocity_mps) * 1000.0f;
  return r;
}

SomatosensoryResponse evaluate_somatosensory_response(
    const BodyGenome& genome,
    const SomatosensoryStimulus& stim) {
  SomatosensoryResponse out{};
  const float age_t = clampf((static_cast<float>(genome.age_years) - 23.0f) / 70.0f, 0.0f, 1.0f);

  // Regional mechanoreceptor density (Meissner + Merkel / cm^2) & 2-point discrimination (mm)
  float ct_weight = 1.0f;
  switch (stim.site) {
    case SensoryBodySite::LipsFace:      out.mechanoreceptor_density_cm2 = 210.0f; out.two_point_discrimination_mm = 2.5f;  ct_weight = 1.15f; break;
    case SensoryBodySite::Fingertips:    out.mechanoreceptor_density_cm2 = 240.0f; out.two_point_discrimination_mm = 2.2f;  ct_weight = 0.25f; break; // Glabrous skin: high A-beta, sparse CT
    case SensoryBodySite::NeckShoulder:  out.mechanoreceptor_density_cm2 = 68.0f;  out.two_point_discrimination_mm = 18.0f; ct_weight = 1.25f; break;
    case SensoryBodySite::Forearm:       out.mechanoreceptor_density_cm2 = 58.0f;  out.two_point_discrimination_mm = 24.0f; ct_weight = 1.15f; break;
    case SensoryBodySite::AnteriorTrunk: out.mechanoreceptor_density_cm2 = 42.0f;  out.two_point_discrimination_mm = 32.0f; ct_weight = 1.05f; break;
    case SensoryBodySite::PosteriorBack: out.mechanoreceptor_density_cm2 = 28.0f;  out.two_point_discrimination_mm = 42.0f; ct_weight = 1.00f; break;
    case SensoryBodySite::ThighCalf:     out.mechanoreceptor_density_cm2 = 34.0f;  out.two_point_discrimination_mm = 38.0f; ct_weight = 0.90f; break;
    case SensoryBodySite::PlantarFoot:   out.mechanoreceptor_density_cm2 = 105.0f; out.two_point_discrimination_mm = 11.0f; ct_weight = 0.35f; break;
  }
  out.mechanoreceptor_density_cm2 *= (1.0f - 0.32f * age_t);
  out.two_point_discrimination_mm *= (1.0f + 0.45f * age_t);

  // Evaluate local anesthetic differential block on A-delta and C fibers
  AxonConductionInput ad_in{};
  ad_in.fiber = AxonFiberClass::A_Delta;
  ad_in.toxin = stim.local_anesthetic;
  ad_in.toxin_dose_01 = stim.anesthetic_dose_01;
  ad_in.local_temp_c = clampf(stim.contact_temp_c, 12.0f, 42.0f);
  const auto ad_res = evaluate_axon_conduction(ad_in);
  const float ad_gain = ad_res.conduction_blocked ? 0.0f : clampf(ad_res.safety_factor / 5.0f, 0.0f, 1.0f);

  AxonConductionInput cf_in = ad_in;
  cf_in.fiber = AxonFiberClass::C_Unmyelinated;
  const auto cf_res = evaluate_axon_conduction(cf_in);
  const float cf_gain = cf_res.conduction_blocked ? 0.0f : clampf(cf_res.safety_factor / 3.0f, 0.0f, 1.0f);

  // Descending endogenous analgesia & Melzack-Wall A-beta dorsal-horn Gate Control suppression
  const float gate_atten = 1.0f - 0.42f * clampf(stim.a_beta_gate_rubbing_01, 0.0f, 1.0f);
  const float endo_atten = 1.0f - 0.38f * clampf(stim.endorphin_modulation_01, 0.0f, 1.0f);
  const float hyperalg   = 1.0f + 0.65f * clampf(stim.inflammation_01, 0.0f, 1.0f);

  // 1. Sharp fast A-delta mechanical (>90 kPa) & acute cold (<10 C)
  const float mech_noc = clampf((stim.mechanical_pressure_kpa - 90.0f) / 240.0f, 0.0f, 1.0f);
  const float cold_noc = clampf((12.0f - stim.contact_temp_c) / 14.0f, 0.0f, 1.0f);
  out.pain_sharp_fast_a_delta = clampf(10.0f * std::max(mech_noc, cold_noc * 0.85f) * hyperalg * ad_gain * endo_atten, 0.0f, 10.0f);

  // 2. Slow burning/aching C-fiber thermal (>43 C TRPV1 / <8 C) + deep pressure
  const float heat_noc = clampf((stim.contact_temp_c - 42.5f) / 11.5f, 0.0f, 1.0f);
  const float deep_p   = clampf((stim.mechanical_pressure_kpa - 65.0f) / 280.0f, 0.0f, 1.0f);
  out.pain_burning_aching_c = clampf(10.0f * std::max(heat_noc, deep_p * 0.72f) * hyperalg * cf_gain * gate_atten * endo_atten, 0.0f, 10.0f);

  // 3. Visceral deep pain
  out.pain_visceral_deep = clampf(9.2f * clampf(stim.visceral_distension_01, 0.0f, 1.0f) * cf_gain * endo_atten, 0.0f, 10.0f);

  // 4. Ischemic hypoxic pain (lactic acid / bradykinin)
  out.pain_ischemic_hypoxic = clampf(9.4f * std::pow(clampf(stim.ischemia_01, 0.0f, 1.0f), 1.2f) * cf_gain * endo_atten, 0.0f, 10.0f);

  // 5. Inflammatory hyperalgesia & allodynia (even gentle touch hurts when inflamed!)
  const float allodynia = clampf(stim.inflammation_01, 0.0f, 1.0f) * (0.45f + 0.55f * clampf(stim.mechanical_pressure_kpa / 40.0f, 0.0f, 1.0f));
  out.pain_inflammatory_hyperalgesia = clampf(8.5f * allodynia * cf_gain * gate_atten * endo_atten, 0.0f, 10.0f);

  // 6. Neuropathic ectopic pain (focal entrapment / demyelination -> electric shooting sensation)
  out.pain_neuropathic_ectopic = clampf(9.6f * clampf(stim.nerve_entrapment_01, 0.0f, 1.0f) * ad_gain, 0.0f, 10.0f);

  // 7. Referred dermatomal pain (viscerosomatic convergence)
  out.pain_referred_dermatomal = clampf(0.45f * out.pain_visceral_deep + 0.35f * out.pain_ischemic_hypoxic, 0.0f, 10.0f);

  const float p_max = std::max({
      out.pain_sharp_fast_a_delta, out.pain_burning_aching_c, out.pain_visceral_deep,
      out.pain_ischemic_hypoxic, out.pain_inflammatory_hyperalgesia,
      out.pain_neuropathic_ectopic, out.pain_referred_dermatomal,
  });
  const float p_sum_soft = 0.22f * (out.pain_sharp_fast_a_delta + out.pain_burning_aching_c +
                                    out.pain_visceral_deep + out.pain_ischemic_hypoxic +
                                    out.pain_inflammatory_hyperalgesia + out.pain_neuropathic_ectopic);
  out.total_pain_vas_0_10 = clampf(std::max(p_max, p_max * 0.78f + p_sum_soft * 0.25f), 0.0f, 10.0f);

  // Local Pleasure / Hedonic Scale (`C-Tactile` affective touch + thermal comfort + oxytocin/endorphin!)
  // Inverted-U velocity tuning curve (Loken et al. 2009 Nature Neuroscience): peaks sharply at ~3 cm/s!
  float ct_vel_tune = 0.0f;
  if (stim.gentle_stroke_vel_cms > 0.05f) {
    const float log_v = std::log10(clampf(stim.gentle_stroke_vel_cms, 0.05f, 100.0f));
    ct_vel_tune = gauss(log_v - std::log10(3.2f), 0.48f);
  }
  // Gentle non-noxious pressure window (1..18 kPa optimal for massage/caress)
  const float press_tune = (stim.mechanical_pressure_kpa > 0.05f)
                               ? (clampf(stim.mechanical_pressure_kpa / 3.0f, 0.0f, 1.0f) *
                                  (1.0f - clampf((stim.mechanical_pressure_kpa - 24.0f) / 55.0f, 0.0f, 1.0f)))
                               : 0.0f;
  // Skin-temperature warmth tuning (peaks ~33-38 C)
  const float temp_comfort = gauss(stim.contact_temp_c - 34.8f, 4.2f);
  out.c_tactile_firing_hz = 48.0f * ct_vel_tune * std::max(press_tune, 0.45f) * temp_comfort * ct_weight * cf_gain;

  const float affective_boost = 0.72f + 0.32f * clampf(stim.oxytocin_bond_01, 0.0f, 1.0f) +
                                0.20f * clampf(stim.endorphin_modulation_01, 0.0f, 1.0f);
  const float thermal_soothe = (stim.mechanical_pressure_kpa <= 20.0f && stim.contact_temp_c >= 31.0f && stim.contact_temp_c <= 40.0f)
                                   ? (3.2f * gauss(stim.contact_temp_c - 36.2f, 3.2f))
                                   : 0.0f;
  const float ct_pleasure = (out.c_tactile_firing_hz / 48.0f) * 8.2f * affective_boost;
  const float pain_supp = std::exp(-0.55f * out.total_pain_vas_0_10);
  out.local_pleasure_0_10 = clampf((ct_pleasure + thermal_soothe * 0.45f) * pain_supp, 0.0f, 10.0f);
  out.hedonic_valence_m10_p10 = clampf(out.local_pleasure_0_10 - out.total_pain_vas_0_10, -10.0f, 10.0f);

  if (out.total_pain_vas_0_10 >= 1.5f) {
    if (out.pain_neuropathic_ectopic >= p_max - 0.1f) out.dominant_sensation = "Neuropathic Electric";
    else if (out.pain_ischemic_hypoxic >= p_max - 0.1f) out.dominant_sensation = "Deep Ischemic Ache";
    else if (out.pain_sharp_fast_a_delta >= p_max - 0.1f) out.dominant_sensation = "Sharp A-delta Nociception";
    else if (out.pain_burning_aching_c >= p_max - 0.1f) out.dominant_sensation = "Burning C-Fiber Pain";
    else if (out.pain_visceral_deep >= p_max - 0.1f) out.dominant_sensation = "Deep Visceral Pain";
    else out.dominant_sensation = "Inflammatory Hyperalgesia";
  } else if (out.local_pleasure_0_10 >= 2.0f) {
    out.dominant_sensation = (out.c_tactile_firing_hz > 12.0f) ? "Pleasant C-Tactile Affective Touch" : "Soothing Thermal Comfort";
  } else {
    out.dominant_sensation = "Neutral Baseline";
  }
  return out;
}

NerveTreeBuildResult build_peripheral_nerve_tree(
    const anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  NerveTreeBuildResult res{};
  res.mesh.fma_id = "FMA:9903";
  res.mesh.name = "Nerves_PeripheralTree";
  res.mesh.material = anatomy::BoneMaterialKind::PeripheralNerve;
  res.mesh.hounsfield_units = 32.0f;

  const auto bm = index_bones(skel);
  const auto rig = anatomy::extract_ct_skeleton_rig(skel);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.10)) / 1.74f;

  auto pt_of = [&](const std::string& nm, Vec3 fallback) -> Vec3 {
    const auto it = bm.find(nm);
    return (it != bm.end() && it->second.ok) ? it->second.ctr : fallback;
  };

  // 1. Spinal Cord & Cauda Equina descending cleanly inside vertebral canal (`C1 -> T6 -> L1 -> S2`)
  const Vec3 p_c1 = pt_of("C1", {0.0f, 0.56f * h_sc, -0.02f});
  const Vec3 p_c5 = pt_of("C5", {0.0f, 0.50f * h_sc, -0.02f});
  const Vec3 p_c7 = pt_of("C7", {0.0f, 0.45f * h_sc, -0.03f});
  const Vec3 p_t4 = pt_of("T4", {0.0f, 0.36f * h_sc, -0.05f});
  const Vec3 p_t9 = pt_of("T9", {0.0f, 0.24f * h_sc, -0.05f});
  const Vec3 p_l1 = pt_of("L1", {0.0f, 0.14f * h_sc, -0.04f});
  const Vec3 p_l4 = pt_of("L4", {0.0f, 0.06f * h_sc, -0.03f});
  const Vec3 p_sac = pt_of("Sacrum", {0.0f, -0.02f * h_sc, -0.05f});

  append_nerve_polyline(res.mesh,
                        {p_c1, p_c5, p_c7, p_t4, p_t9, p_l1, p_l4, p_sac},
                        {static_cast<uint8_t>(anatomy::RigJointId::Cervical),
                         static_cast<uint8_t>(anatomy::RigJointId::Cervical),
                         static_cast<uint8_t>(anatomy::RigJointId::Cervical),
                         static_cast<uint8_t>(anatomy::RigJointId::Thorax),
                         static_cast<uint8_t>(anatomy::RigJointId::Thorax),
                         static_cast<uint8_t>(anatomy::RigJointId::Lumbar),
                         static_cast<uint8_t>(anatomy::RigJointId::Lumbar),
                         static_cast<uint8_t>(anatomy::RigJointId::PelvisRoot)},
                        0.0078f * h_sc, 0.0046f * h_sc, 10);
  ++res.nerve_trunks_built;

  const uint8_t j_cr = static_cast<uint8_t>(anatomy::RigJointId::Cranium);
  const uint8_t j_cv = static_cast<uint8_t>(anatomy::RigJointId::Cervical);
  const uint8_t j_th = static_cast<uint8_t>(anatomy::RigJointId::Thorax);
  const uint8_t j_lu = static_cast<uint8_t>(anatomy::RigJointId::Lumbar);
  const uint8_t j_pe = static_cast<uint8_t>(anatomy::RigJointId::PelvisRoot);

  // Bilateral Cranial, Brachial, Intercostal & Lumbosacral Nerves
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::ShoulderL : anatomy::RigJointId::ShoulderR);
    const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::UpperArmL : anatomy::RigJointId::UpperArmR);
    const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::ForearmL  : anatomy::RigJointId::ForearmR);
    const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::HandL     : anatomy::RigJointId::HandR);
    const uint8_t j_thg  = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::ThighL    : anatomy::RigJointId::ThighR);
    const uint8_t j_leg  = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::LowerLegL : anatomy::RigJointId::LowerLegR);
    const uint8_t j_ft   = static_cast<uint8_t>((si == 0) ? anatomy::RigJointId::FootL     : anatomy::RigJointId::FootR);

    const Vec3 p_sh{rig.joints[j_arm].pivot[0], rig.joints[j_arm].pivot[1], rig.joints[j_arm].pivot[2]};
    const Vec3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
    const Vec3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};
    const Vec3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
    const Vec3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
    const Vec3 p_ak{rig.joints[j_ft].pivot[0], rig.joints[j_ft].pivot[1], rig.joints[j_ft].pivot[2]};

    // 2. Trigeminal Nerve (CN V) & Vagus Nerve (CN X)
    const Vec3 p_hd = pt_of("Head", {0.0f, 0.65f * h_sc, 0.01f});
    append_nerve_polyline(res.mesh,
                          {{s * 0.022f, p_hd.y - 0.022f, p_hd.z - 0.010f},
                           {s * 0.045f, p_hd.y - 0.016f, p_hd.z + 0.032f},
                           {s * 0.028f, p_hd.y - 0.026f, p_hd.z + 0.072f}},
                          {j_cr, j_cr, j_cr}, 0.0022f * h_sc, 0.0011f * h_sc, 6);
    append_nerve_polyline(res.mesh,
                          {{s * 0.022f, p_c1.y + 0.01f, p_c1.z + 0.010f},
                           {s * 0.024f, p_c7.y, p_c7.z + 0.024f},
                           {s * 0.020f, p_t4.y, p_t4.z + 0.048f},
                           {s * 0.015f, p_t9.y, p_t9.z + 0.056f}},
                          {j_cr, j_cv, j_th, j_th}, 0.0024f * h_sc, 0.0014f * h_sc, 6);
    res.nerve_trunks_built += 2u;

    // 3. Brachial Plexus -> Median, Radial, and Ulnar Nerves down to the Hand!
    const Vec3 p_ax = lerp3(p_c7, p_sh, 0.78f) + Vec3{0.0f, -0.020f, 0.010f};
    const Vec3 p_hm3 = pt_of(std::string("HandMeta3") + suf, p_wr + Vec3{0.0f, -0.07f, 0.01f});
    // Median Nerve (anterior midline of arm -> carpal tunnel -> palm)
    append_nerve_polyline(res.mesh,
                          {p_c5 + Vec3{s * 0.015f, 0.0f, 0.01f}, p_ax,
                           lerp3(p_sh, p_el, 0.50f) + Vec3{-s * 0.014f, 0.0f, 0.014f},
                           p_el + Vec3{0.0f, 0.0f, 0.018f},
                           lerp3(p_el, p_wr, 0.50f) + Vec3{0.0f, 0.0f, 0.014f},
                           p_wr + Vec3{0.0f, 0.0f, 0.012f}, p_hm3 + Vec3{0.0f, 0.0f, 0.010f}},
                          {j_cv, j_sh, j_arm, j_fore, j_fore, j_hand, j_hand},
                          0.0042f * h_sc, 0.0019f * h_sc, 7);
    // Radial Nerve (spirals posteriorly around Humerus spiral groove -> lateral forearm -> dorsal hand)
    append_nerve_polyline(res.mesh,
                          {p_c7 + Vec3{s * 0.016f, 0.0f, 0.0f}, p_ax + Vec3{0.0f, -0.008f, -0.012f},
                           lerp3(p_sh, p_el, 0.45f) + Vec3{s * 0.016f, 0.0f, -0.018f},
                           p_el + Vec3{s * 0.020f, 0.0f, 0.004f},
                           lerp3(p_el, p_wr, 0.50f) + Vec3{s * 0.016f, 0.0f, -0.012f},
                           p_wr + Vec3{s * 0.014f, 0.0f, -0.010f}},
                          {j_cv, j_sh, j_arm, j_fore, j_fore, j_hand},
                          0.0042f * h_sc, 0.0018f * h_sc, 7);
    // Ulnar Nerve (medial epicondyle cubital tunnel "funny bone" -> ulnar forearm -> pinky border)
    append_nerve_polyline(res.mesh,
                          {p_c7 + Vec3{s * 0.014f, -0.018f, 0.0f}, p_ax + Vec3{-s * 0.010f, -0.010f, -0.004f},
                           p_el + Vec3{-s * 0.022f, 0.0f, -0.012f},
                           lerp3(p_el, p_wr, 0.55f) + Vec3{-s * 0.016f, 0.0f, 0.006f},
                           p_wr + Vec3{-s * 0.016f, 0.0f, 0.008f}},
                          {j_cv, j_sh, j_arm, j_fore, j_hand},
                          0.0038f * h_sc, 0.0017f * h_sc, 7);
    res.nerve_trunks_built += 3u;

    // 4. Thoracic Intercostal Nerves (T3, T6 & T9 representative costal nerves hugging ribs)
    for (int rib_n : {3, 6, 9}) {
      const auto it = bm.find("Rib" + std::to_string(rib_n) + suf);
      if (it != bm.end() && it->second.ok) {
        const auto& rb = it->second;
        const Vec3 r0{s * 0.020f, rb.ctr.y + 0.015f, rb.bmin.z + 0.012f};
        const Vec3 r1{s * (std::fabs(rb.bmax.x) > std::fabs(rb.bmin.x) ? std::fabs(rb.bmax.x) : std::fabs(rb.bmin.x)) - s * 0.004f, rb.ctr.y, rb.ctr.z};
        const Vec3 r2{s * 0.035f, rb.bmin.y + 0.008f, rb.bmax.z - 0.006f};
        append_nerve_polyline(res.mesh, {r0, r1, r2}, {j_th, j_th, j_th}, 0.0024f * h_sc, 0.0014f * h_sc, 6);
        ++res.nerve_trunks_built;
      }
    }

    // 5. Lumbosacral Plexus: Massive Sciatic Nerve -> Tibial & Common Peroneal + Femoral Nerve!
    const Vec3 p_fm3 = pt_of(std::string("FootMeta3") + suf, p_ak + Vec3{0.0f, -0.05f, 0.12f});
    // Sciatic -> Tibial Nerve (body's largest nerve trunk, ~11 mm at gluteal exit -> posterior knee -> sole)
    append_nerve_polyline(res.mesh,
                          {p_l4 + Vec3{s * 0.024f, 0.0f, 0.0f},
                           p_sac + Vec3{s * 0.048f, -0.020f, -0.015f},
                           p_hp + Vec3{-s * 0.010f, -0.015f, -0.042f},
                           lerp3(p_hp, p_kn, 0.50f) + Vec3{0.0f, 0.0f, -0.028f},
                           p_kn + Vec3{0.0f, 0.0f, -0.026f},
                           lerp3(p_kn, p_ak, 0.50f) + Vec3{-s * 0.006f, 0.0f, -0.022f},
                           p_ak + Vec3{-s * 0.014f, -0.010f, -0.014f},
                           p_fm3 + Vec3{0.0f, -0.012f, -0.020f}},
                          {j_lu, j_pe, j_pe, j_thg, j_leg, j_leg, j_ft, j_ft},
                          0.0082f * h_sc, 0.0026f * h_sc, 8);
    // Common Peroneal / Fibular Nerve (splits at popliteal fossa -> wraps lateral fibular neck -> dorsum of foot)
    append_nerve_polyline(res.mesh,
                          {p_kn + Vec3{s * 0.008f, 0.020f, -0.024f},
                           p_kn + Vec3{s * 0.036f, -0.032f, -0.006f},
                           lerp3(p_kn, p_ak, 0.50f) + Vec3{s * 0.024f, 0.0f, 0.016f},
                           p_ak + Vec3{s * 0.008f, 0.0f, 0.024f},
                           p_fm3 + Vec3{0.0f, 0.014f, 0.0f}},
                          {j_thg, j_leg, j_leg, j_ft, j_ft},
                          0.0048f * h_sc, 0.0018f * h_sc, 7);
    // Femoral Nerve (anterior thigh innervation -> quadriceps & saphenous branch)
    append_nerve_polyline(res.mesh,
                          {p_l1 + Vec3{s * 0.024f, -0.02f, 0.018f},
                           p_hp + Vec3{-s * 0.014f, 0.025f, 0.036f},
                           lerp3(p_hp, p_kn, 0.45f) + Vec3{0.0f, 0.0f, 0.032f},
                           p_kn + Vec3{-s * 0.022f, 0.010f, 0.018f}},
                          {j_lu, j_pe, j_thg, j_thg},
                          0.0052f * h_sc, 0.0019f * h_sc, 7);
    res.nerve_trunks_built += 3u;
  }

  res.total_vertices = static_cast<uint32_t>(res.mesh.positions.size() / 3u);
  res.total_triangles = static_cast<uint32_t>(res.mesh.indices.size() / 3u);
  return res;
}

NeurotoxinAgent parse_neurotoxin_agent(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t == "ttx" || t == "tetrodotoxin") return NeurotoxinAgent::Tetrodotoxin;
  if (t == "lidocaine" || t == "anesthetic") return NeurotoxinAgent::Lidocaine;
  if (t == "botox" || t == "botulinum") return NeurotoxinAgent::BotulinumToxinA;
  if (t == "sarin" || t == "organophosphate") return NeurotoxinAgent::SarinOrganophosphate;
  if (t == "curare" || t == "tubocurarine") return NeurotoxinAgent::CurareTubocurarine;
  return NeurotoxinAgent::None;
}

}  // namespace bs::physiology
