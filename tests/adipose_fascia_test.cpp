// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <utility>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/geriatric_ptosis_physics.h"
#include "anatomy/muscle_system.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/adipose_fascia_physiology.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.2;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.metabolic.skeletal_muscle_mass_index = 6.0;

  // 1. Clinical Adult Adipose, Mammary, Deep Fascia & Adipokine Physiology (18-95y)
  const auto pf = evaluate_adipose_fascia_physiology(f23, {});
  const auto pm = evaluate_adipose_fascia_physiology(m25, {});
  const auto pa = evaluate_adipose_fascia_physiology(f85, {});

  AdiposeFasciaInput lip_in{};
  lip_in.lipedema_severity_01 = 0.85f;
  const auto plip = evaluate_adipose_fascia_physiology(f23, lip_in);

  AdiposeFasciaInput vat_in{};
  vat_in.body_fat_override = 0.34f;
  vat_in.visceral_bias_01 = 0.85f;
  const auto pvat = evaluate_adipose_fascia_physiology(m25, vat_in);

  std::printf("[adipose_test] F23: BF=%.1f%%, SAT=%.1fkg, VAT=%.2fkg (VAT/SAT=%.2f), Mam=%.0fcm3 (BIRADS=%.0f%%), Glute=%.1fmm, Heel=%.1fmm\n",
              pf.effective_body_fat_fraction * 100.0f, pf.subcutaneous_fat_kg, pf.visceral_fat_kg,
              pf.vat_to_sat_ratio, pf.mammary_vol_cm3_side, pf.mammary_fibroglandular_frac * 100.0f,
              pf.sat_mm.gluteal_mm, pf.sat_mm.plantar_heel_pad_mm);
  std::printf("[adipose_test] M25: BF=%.1f%%, VAT/SAT=%.2f, Mam=%.0fcm3 | F85: BIRADS=%.0f%%, Ptosis=%.1fmm, FasciaE=%.0fMPa\n",
              pm.effective_body_fat_fraction * 100.0f, pm.vat_to_sat_ratio, pm.mammary_vol_cm3_side,
              pa.mammary_fibroglandular_frac * 100.0f, pa.mammary_ptosis_mm, pa.deep_fascia_stiffness_mpa);

  BS_CHECK(pf.subcutaneous_fat_kg > 6.0f && pf.visceral_fat_kg > 0.5f, "Healthy F23 SAT and VAT masses in physiological range");
  BS_CHECK(pm.vat_to_sat_ratio > pf.vat_to_sat_ratio, "Android Male exhibits higher VAT/SAT ratio than young Female (Shen 2009)");
  BS_CHECK(pf.sat_mm.gluteal_mm > pm.sat_mm.gluteal_mm * 1.4f && pf.sat_mm.anterior_thigh_mm > pm.sat_mm.anterior_thigh_mm * 1.4f,
           "Gynoid Female exhibits thicker gluteal and femoral SAT than Male");
  BS_CHECK(pf.mammary_vol_cm3_side > pm.mammary_vol_cm3_side * 10.0f, "Adult Female mammary volume >> Male rudimentary disc");
  BS_CHECK(pa.mammary_fibroglandular_frac < pf.mammary_fibroglandular_frac - 0.25f &&
           pa.mammary_ptosis_mm > pf.mammary_ptosis_mm + 8.0f &&
           pa.deep_fascia_stiffness_mpa > pf.deep_fascia_stiffness_mpa + 20.0f,
           "Adult aging drives mammary fatty involution, Cooper ptosis & collagen cross-link fascial stiffening");
  BS_CHECK(plip.lipedema_limb_trunk_ratio > 1.35f, "Lipedema disproportionately thickens limb SAT relative to abdomen");
  BS_CHECK(pvat.homa_ir_index > pm.homa_ir_index + 1.0f && pvat.adiponectin_ug_ml < pm.adiponectin_ug_ml,
           "Elevated visceral fat increases HOMA-IR and suppresses adiponectin");

  // 2. Load OpenSkeleton SSM + Myology & Organ Atlases
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  MyologyAtlas::register_search_dir_from_file(ssm_path);
  OrganAtlas::register_search_dir_from_file(ssm_path);
  EnvelopeAtlas::register_search_dir_from_file(ssm_path);

  auto build_with_muscles = [&](const BodyGenome& g, bool with_organs) {
    auto sk = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, derive_dimorphism_profile(g), true, 0.0f);
    const auto rig = extract_ct_skeleton_rig(sk);
    assign_skeleton_joint_ids(sk, rig);
    MuscleBuildOptions mopt{};
    mopt.regions = MuscleRegionMask::All;
    (void)attach_muscles_to_skeleton(sk, g, mopt);
    if (with_organs) {
      (void)attach_cardiac_organs_to_skeleton(sk, g, {});
      (void)attach_gastrointestinal_organs_to_skeleton(sk, g, {});
      (void)attach_renal_organs_to_skeleton(sk, g, {});
    }
    return sk;
  };

  // 3. CRITICAL ARCHITECTURAL INVARIANT — LIVE SUBSTRATE CONFORMALITY TO MUSCLE HYPERTROPHY (SMMI)!
  //    Hold body_fat_fraction CONSTANT (0.18) while changing ONLY muscle mass (SMMI 5.8 -> 11.4).
  //    Overlying Torso & Limb Adipose/Fascia MUST expand radially following the live underlying muscles!
  BodyGenome m_lean_mus = m25;
  m_lean_mus.metabolic.skeletal_muscle_mass_index = 5.8;
  m_lean_mus.metabolic.body_fat_fraction = 0.18;

  BodyGenome m_bulk_mus = m25;
  m_bulk_mus.metabolic.skeletal_muscle_mass_index = 11.4;
  m_bulk_mus.metabolic.body_fat_fraction = 0.18;

  auto sk_lean = build_with_muscles(m_lean_mus, false);
  auto sk_bulk = build_with_muscles(m_bulk_mus, false);
  const auto r_lean = attach_adipose_fascia_to_skeleton(sk_lean, m_lean_mus, {});
  const auto r_bulk = attach_adipose_fascia_to_skeleton(sk_bulk, m_bulk_mus, {});
  const auto a_lean = audit_adipose_fascia_anatomy(sk_lean);
  const auto a_bulk = audit_adipose_fascia_anatomy(sk_bulk);

  std::printf("[adipose_test] Live Muscle Conformality (BF=18%% const, SMMI 5.8 -> 11.4): TorsoR=%.1f->%.1fmm, ArmR=%.1f->%.1fmm, ThighR=%.1f->%.1fmm\n",
              a_lean.torso_mean_outer_radius_mm, a_bulk.torso_mean_outer_radius_mm,
              a_lean.upper_arm_mean_outer_radius_mm, a_bulk.upper_arm_mean_outer_radius_mm,
              a_lean.thigh_mean_outer_radius_mm, a_bulk.thigh_mean_outer_radius_mm);

  BS_CHECK(r_lean.conformed_to_live_muscles && r_bulk.conformed_to_live_muscles,
           "Phase 6A must detect and conform directly to live underlying Muscles_* substrate");
  BS_CHECK(a_bulk.torso_mean_outer_radius_mm > a_lean.torso_mean_outer_radius_mm + 3.0f,
           "Torso SAT/Fascia must automatically expand when underlying trunk muscles hypertrophy");
  BS_CHECK(a_bulk.upper_arm_mean_outer_radius_mm > a_lean.upper_arm_mean_outer_radius_mm + 3.0f,
           "Upper-arm SAT/Fascia must automatically expand when underlying arm muscles hypertrophy");
  BS_CHECK(a_bulk.thigh_mean_outer_radius_mm > a_lean.thigh_mean_outer_radius_mm + 2.5f,
           "Thigh SAT/Fascia must automatically expand when underlying thigh muscles hypertrophy");

  // 4. Body-Fat Scaling & Exact `morph=1, rig=1` Topological Invariance across F23 / M25 / F85 / High-BF!
  auto sk_f23 = build_with_muscles(f23, true);
  auto sk_m25 = build_with_muscles(m25, false);
  auto sk_f85 = build_with_muscles(f85, false);

  BodyGenome f23_hi_bf = f23;
  f23_hi_bf.metabolic.body_fat_fraction = 0.36;
  auto sk_f23_hi = build_with_muscles(f23_hi_bf, false);

  const auto rf = attach_adipose_fascia_to_skeleton(sk_f23, f23, {});
  const auto rm = attach_adipose_fascia_to_skeleton(sk_m25, m25, {});
  const auto ra = attach_adipose_fascia_to_skeleton(sk_f85, f85, {});
  const auto rhi = attach_adipose_fascia_to_skeleton(sk_f23_hi, f23_hi_bf, {});

  const auto af = audit_adipose_fascia_anatomy(sk_f23);
  const auto am = audit_adipose_fascia_anatomy(sk_m25);
  const auto ahi = audit_adipose_fascia_anatomy(sk_f23_hi);

  const size_t kExpectedLayers = is_censored_edition() ? 6u : 7u;
  std::printf("[adipose_test] F23 Full %zu-Layer: Layers=%zu, Pads=%zu, Lobes=%zu, Cooper=%zu, Peri=%zu, Verts=%zu, Tris=%zu\n",
              kExpectedLayers, rf.layers_built, rf.specialized_pads_built, rf.mammary_lobes_built,
              rf.cooper_ligaments_built, rf.perineal_structures_built,
              rf.total_vertices_added, rf.total_triangles_added);
  std::printf("[adipose_test] Dimorphism & Bridges: MamProj F23=%.1fmm vs M25=%.1fmm | PeriProj F23=%.1fmm M25=%.1fmm | TorsoR BF23=%.1f -> BF36=%.1fmm | Hoffa=%.2fmm, Perirenal=%.2fmm, Heel=%.2fmm\n",
              af.mammary_anterior_projection_mm, am.mammary_anterior_projection_mm,
              af.perineal_anterior_projection_mm, am.perineal_anterior_projection_mm,
              af.torso_mean_outer_radius_mm, ahi.torso_mean_outer_radius_mm,
              af.hoffa_knee_gap_mm, af.perirenal_kidney_gap_mm, af.heel_calcaneus_gap_mm);

  BS_CHECK(rf.layers_built == kExpectedLayers, "Phase 6A must synthesize all expected Fascia_*/Adipose_* layers for active edition");
  BS_CHECK(rf.mammary_lobes_built == 32u && rf.cooper_ligaments_built == 24u,
           "Bilateral mammary anatomy must synthesize 32 fibroglandular lobes and 24 Cooper suspensory ligaments");
  BS_CHECK(af.valid && af.mammary_anterior_projection_mm > am.mammary_anterior_projection_mm * 1.4f,
           "Female mammary anterior projection must substantially exceed male rudimentary disc");
  BS_CHECK(ahi.torso_mean_outer_radius_mm > af.torso_mean_outer_radius_mm + 4.0f &&
           ahi.thigh_mean_outer_radius_mm > af.thigh_mean_outer_radius_mm + 4.0f,
           "Higher body fat fraction smoothly expands live-conformal torso and thigh SAT envelopes");
  BS_CHECK(rf.bridged_live_organs && af.hoffa_knee_gap_mm < 12.0f &&
           af.perirenal_kidney_gap_mm < 12.0f && af.heel_calcaneus_gap_mm < 12.0f,
           "Hoffa, Perirenal/Gerota and Plantar Heel fat pads must anchor tightly to live organs and joints");
  BS_CHECK(rf.total_vertices_added == rm.total_vertices_added && rf.total_vertices_added == ra.total_vertices_added &&
           rf.total_vertices_added == rhi.total_vertices_added && rf.total_vertices_added == r_lean.total_vertices_added &&
           rf.total_vertices_added == r_bulk.total_vertices_added &&
           rf.total_triangles_added == rm.total_triangles_added && rf.total_triangles_added == ra.total_triangles_added,
           "Phase 6A must preserve exact morph=1, rig=1 vertex & triangle counts across Sex, Age, BF and SMMI!");

  // Hard IEEE-754 Finite-Vertex & Bounding-Envelope Guard across ALL Phase 6A layers (catches NaN pow/trig edges!)
  auto check_phase6a_finite = [&](const ProceduralSkeleton& s, const char* tag) {
    size_t bad_pos = 0u;
    size_t bad_nrm = 0u;
    for (const auto& pt : s.parts) {
      if (pt.name.rfind("Fascia_", 0) != 0 && pt.name.rfind("Adipose_", 0) != 0) continue;
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const float x = pt.positions[i * 3u + 0u];
        const float y = pt.positions[i * 3u + 1u];
        const float z = pt.positions[i * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            std::fabs(x) > 1.2f || y < -0.15f || y > 2.5f || std::fabs(z) > 1.2f) {
          ++bad_pos;
        }
      }
      const size_t nn = pt.normals.size() / 3u;
      for (size_t i = 0; i < nn; ++i) {
        if (!std::isfinite(pt.normals[i * 3u + 0u]) ||
            !std::isfinite(pt.normals[i * 3u + 1u]) ||
            !std::isfinite(pt.normals[i * 3u + 2u])) {
          ++bad_nrm;
        }
      }
    }
    if (bad_pos > 0u || bad_nrm > 0u) {
      std::fprintf(stderr, "[adipose_test] Non-finite/out-of-bounds Phase 6A vertices in %s: bad_pos=%zu, bad_nrm=%zu\n",
                   tag, bad_pos, bad_nrm);
    }
    BS_CHECK(bad_pos == 0u && bad_nrm == 0u,
             "All Phase 6A Fascia_*/Adipose_* vertex positions and normals must be finite and within human bounds");
  };
  check_phase6a_finite(sk_f23, "F23");
  check_phase6a_finite(sk_m25, "M25");
  check_phase6a_finite(sk_f85, "F85");
  check_phase6a_finite(sk_f23_hi, "F23_HiBF");

  // Hard Architectural Topological Guards:
  // (A) ZERO cross-leg triangles connecting Left-Leg joints <-> Right-Leg joints (prevents webbed abducted thighs!)
  // (B) ZERO posterior lumbar horizontal swallowtail normal caustics (`ny < -0.80` on mid-lower back)!
  {
    auto is_leg_l = [](uint8_t j) {
      return j == static_cast<uint8_t>(RigJointId::ThighL) ||
             j == static_cast<uint8_t>(RigJointId::LowerLegL) ||
             j == static_cast<uint8_t>(RigJointId::FootL);
    };
    auto is_leg_r = [](uint8_t j) {
      return j == static_cast<uint8_t>(RigJointId::ThighR) ||
             j == static_cast<uint8_t>(RigJointId::LowerLegR) ||
             j == static_cast<uint8_t>(RigJointId::FootR);
    };
    size_t cross_leg_tris = 0u;
    size_t back_caustics = 0u;
    for (const auto& pt : sk_f23.parts) {
      if (pt.name != "Fascia_DeepInvesting" && pt.name != "Adipose_TorsoSubcutaneous" && pt.name != "Adipose_LimbsGluteal") {
        continue;
      }
      const size_t nt = pt.indices.size() / 3u;
      const size_t nv_j = pt.vertex_joint_id.size();
      const size_t nv_jb = pt.vertex_joint_id_b.size();
      for (size_t t = 0; t < nt; ++t) {
        bool has_l = false, has_r = false;
        for (int k = 0; k < 3; ++k) {
          const uint32_t v = pt.indices[t * 3u + static_cast<size_t>(k)];
          if (v < nv_j) {
            if (is_leg_l(pt.vertex_joint_id[v])) has_l = true;
            if (is_leg_r(pt.vertex_joint_id[v])) has_r = true;
          }
          if (v < nv_jb && v < pt.vertex_joint_w_a.size() && pt.vertex_joint_w_a[v] < 0.98f) {
            if (is_leg_l(pt.vertex_joint_id_b[v])) has_l = true;
            if (is_leg_r(pt.vertex_joint_id_b[v])) has_r = true;
          }
        }
        if (has_l && has_r) ++cross_leg_tris;
      }
      if (pt.name == "Adipose_TorsoSubcutaneous") {
        const size_t nv_p = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv_p && i * 3u + 2u < pt.normals.size(); ++i) {
          const float x = pt.positions[i * 3u + 0u];
          const float y = pt.positions[i * 3u + 1u];
          const float z = pt.positions[i * 3u + 2u];
          const float ny = pt.normals[i * 3u + 1u];
          if (std::fabs(x) < 0.08f && y > 0.98f && y < 1.24f && z < -0.05f && ny < -0.80f) {
            ++back_caustics;
          }
        }
      }
    }
    std::printf("[adipose_test] Architectural Integrity Gate: cross_leg_tris=%zu, posterior_lumbar_caustics=%zu\n",
                cross_leg_tris, back_caustics);
    BS_CHECK(cross_leg_tris == 0u,
             "Fascia/SAT manifold must have ZERO cross-leg triangles bridging Left-Leg and Right-Leg joints");
    BS_CHECK(back_caustics == 0u,
             "Posterior lumbar/thoracic SAT must have ZERO horizontal swallowtail normal caustics");
  }

  // 5. Clinical ANSUR II (Gordon 2014) & Avsar (2010)/Westreich (1997) Standing Anthropometry Gates!
  //    Guards against supine MRI-donor distortions, overly high/conical breasts, and bloated wrists.
  {
    auto find_part = [](const ProceduralSkeleton& s, const char* nm) -> const ProceduralBoneMesh* {
      for (const auto& pt : s.parts) {
        if (pt.name == nm && !pt.positions.empty()) return &pt;
      }
      return nullptr;
    };
    auto slice_circ_cm = [](const ProceduralBoneMesh& m, float y_lo, float y_hi, int arm_l_only = 0) -> float {
      const size_t nv = m.positions.size() / 3u;
      std::vector<std::pair<float, float>> xz;
      double cx = 0.0, cz = 0.0;
      const uint8_t j_fa_l = static_cast<uint8_t>(RigJointId::ForearmL);
      const uint8_t j_hd_l = static_cast<uint8_t>(RigJointId::HandL);
      for (size_t i = 0; i < nv; ++i) {
        const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
        if (y < y_lo || y > y_hi) continue;
        if (arm_l_only) {
          if (i >= m.vertex_joint_id.size()) continue;
          const uint8_t j = m.vertex_joint_id[i];
          if (j != j_fa_l && j != j_hd_l) continue;
        }
        xz.push_back({x, z});
        cx += x; cz += z;
      }
      if (xz.size() < 12u) return 0.0f;
      cx /= static_cast<double>(xz.size());
      cz /= static_cast<double>(xz.size());
      constexpr int kBins = 24;
      std::array<float, kBins> bx{}, bz{};
      std::array<float, kBins> br2{};
      br2.fill(-1.0f);
      for (const auto& [x, z] : xz) {
        const float dx = x - static_cast<float>(cx);
        const float dz = z - static_cast<float>(cz);
        const float ang = std::atan2(dz, dx);
        int b = static_cast<int>(std::floor((ang + 3.14159265f) / (2.0f * 3.14159265f) * static_cast<float>(kBins)));
        b = std::clamp(b, 0, kBins - 1);
        const float r2 = dx * dx + dz * dz;
        if (r2 > br2[static_cast<size_t>(b)]) {
          br2[static_cast<size_t>(b)] = r2;
          bx[static_cast<size_t>(b)] = x;
          bz[static_cast<size_t>(b)] = z;
        }
      }
      std::vector<std::pair<float, float>> ring;
      for (int b = 0; b < kBins; ++b) {
        if (br2[static_cast<size_t>(b)] > 0.0f) ring.push_back({bx[static_cast<size_t>(b)], bz[static_cast<size_t>(b)]});
      }
      if (ring.size() < 8u) return 0.0f;
      double perim = 0.0;
      for (size_t i = 0; i < ring.size(); ++i) {
        const auto& p0 = ring[i];
        const auto& p1 = ring[(i + 1u) % ring.size()];
        perim += std::hypot(static_cast<double>(p1.first - p0.first), static_cast<double>(p1.second - p0.second));
      }
      return static_cast<float>(perim * 100.0);
    };

    const auto* tor_f = find_part(sk_f23, "Adipose_TorsoSubcutaneous");
    const auto* lmb_f = find_part(sk_f23, "Adipose_LimbsGluteal");
    const auto* tor_hi = find_part(sk_f23_hi, "Adipose_TorsoSubcutaneous");
    BS_CHECK(tor_f != nullptr && lmb_f != nullptr && tor_hi != nullptr,
             "Torso and limb SAT parts must exist for clinical ANSUR II validation");

    if (tor_f && lmb_f && tor_hi) {
      // Detect female standing breast apex height (Avsar 2010 / Westreich 1997 @ 1.74m: ~122-125 cm!)
      float best_z = -1e9f, nip_y_cm = 0.0f;
      const size_t nv = tor_f->positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const float x = tor_f->positions[i * 3u], y = tor_f->positions[i * 3u + 1u], z = tor_f->positions[i * 3u + 2u];
        if (x > 0.042f && x < 0.155f && y > 1.14f && y < 1.35f && z > best_z) {
          best_z = z;
          nip_y_cm = y * 100.0f;
        }
      }
      const float waist_f23 = slice_circ_cm(*tor_f, 1.075f, 1.105f);
      const float waist_hi = slice_circ_cm(*tor_hi, 1.075f, 1.105f);
      const float hip_f23 = slice_circ_cm(*tor_f, 0.875f, 0.915f);
      const float hip_hi = slice_circ_cm(*tor_hi, 0.875f, 0.915f);
      // Distal left wrist circumference filtered strictly to ForearmL/HandL joints (ANSUR II F23: ~15.7 cm)
      float wr_ymin = 9.9f;
      const uint8_t j_fa_l = static_cast<uint8_t>(RigJointId::ForearmL);
      const uint8_t j_hd_l = static_cast<uint8_t>(RigJointId::HandL);
      const size_t nvl = lmb_f->positions.size() / 3u;
      for (size_t i = 0; i < nvl && i < lmb_f->vertex_joint_id.size(); ++i) {
        const uint8_t j = lmb_f->vertex_joint_id[i];
        if (j == j_fa_l || j == j_hd_l) wr_ymin = std::min(wr_ymin, lmb_f->positions[i * 3u + 1u]);
      }
      const float wrist_f23 = slice_circ_cm(*lmb_f, wr_ymin + 0.006f, wr_ymin + 0.022f, 1);

      std::printf("[adipose_test] ANSUR II / Avsar Standing Gate: F23 NipY=%.1fcm, Wrist=%.1fcm, Waist=%.1f->%.1fcm (+%.1fcm), Hip=%.1f->%.1fcm (+%.1fcm)\n",
                  nip_y_cm, wrist_f23, waist_f23, waist_hi, waist_hi - waist_f23, hip_f23, hip_hi, hip_hi - hip_f23);

      BS_CHECK(nip_y_cm >= 118.0f && nip_y_cm <= 127.5f,
               "Standing F23 (1.74m) breast apex must sit at physiological 4th-5th ICS (118-127.5 cm, Avsar 2010)");
      BS_CHECK(wrist_f23 >= 13.0f && wrist_f23 <= 19.5f,
               "F23 distal wrist SAT circumference must stay slender per ANSUR II (<= 19.5 cm, Storchle 2018)");
      BS_CHECK(waist_hi >= waist_f23 + 7.5f && hip_hi >= hip_f23 + 8.0f,
               "Adiposity increase (BF 23% -> 36%) must produce realistic ANSUR II waist and hip girth expansion");

      // 6. Adult Somatotype & External Perineal Biodiversity Gates (`v108`) + Exact `morph=1, rig=1`!
      BodyGenome f23_hg = f23;
      f23_hg.phenotype.waist_taper_bias = 0.85;
      f23_hg.phenotype.gluteal_projection_scale = 1.30;
      auto sk_hg = build_with_muscles(f23_hg, false);
      const auto r_hg = attach_adipose_fascia_to_skeleton(sk_hg, f23_hg, {});
      const auto* tor_hg = find_part(sk_hg, "Adipose_TorsoSubcutaneous");
      const float waist_hg = tor_hg ? slice_circ_cm(*tor_hg, 1.075f, 1.105f) : waist_f23;
      std::printf("[adipose_test] Biodiversity Somatotype Gate: Waist neutral=%.1fcm -> hourglass(+0.85)=%.1fcm\n",
                  waist_f23, waist_hg);
      BS_CHECK(waist_hg < waist_f23 - 2.0f, "Positive waist_taper_bias must measurably narrow adult waist circumference");
      BS_CHECK(r_hg.total_vertices_added == rf.total_vertices_added &&
               r_hg.total_triangles_added == rf.total_triangles_added,
               "BodyPhenotypeParams somatotype variations must preserve exact morph=1, rig=1 topology!");
      check_phase6a_finite(sk_hg, "F23_Hourglass");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      BS_CHECK(rf.perineal_structures_built >= 6u && rm.perineal_structures_built >= 3u,
               "FULL edition must synthesize complete high-detail female and male perineal/genital structures");
      BodyGenome f23_flat = f23;
      f23_flat.phenotype.mons_pubis_fullness = 0.60;
      f23_flat.phenotype.labia_majora_fullness = 0.60;
      f23_flat.phenotype.labia_minora_protrusion_mm = -2.5;
      auto sk_flat = build_with_muscles(f23_flat, false);
      const auto r_flat = attach_adipose_fascia_to_skeleton(sk_flat, f23_flat, {});

      BodyGenome f23_prom = f23;
      f23_prom.phenotype.mons_pubis_fullness = 1.70;
      f23_prom.phenotype.labia_majora_fullness = 1.70;
      f23_prom.phenotype.pudendal_cleft_depth = 1.65;
      f23_prom.phenotype.labia_minora_protrusion_mm = 18.0;
      f23_prom.phenotype.labia_minora_asymmetry = 0.45;
      auto sk_prom = build_with_muscles(f23_prom, false);
      const auto r_prom = attach_adipose_fascia_to_skeleton(sk_prom, f23_prom, {});

      auto perineal_ymin = [&](const ProceduralSkeleton& s) -> float {
        const auto* pp = find_part(s, "Adipose_PerinealGenital");
        if (!pp) return 0.0f;
        float mn = 1e9f;
        const size_t nvp = pp->positions.size() / 3u;
        for (size_t i = 0; i < nvp; ++i) {
          const float y = pp->positions[i * 3u + 1u];
          if (y > 0.60f && y < 0.85f) mn = std::min(mn, y);
        }
        return mn;
      };
      const float ymin_flat = perineal_ymin(sk_flat);
      const float ymin_prom = perineal_ymin(sk_prom);
      const auto a_flat = audit_adipose_fascia_anatomy(sk_flat);
      const auto a_prom = audit_adipose_fascia_anatomy(sk_prom);
      std::printf("[adipose_test] FULL Perineal Biodiversity Gate: PeriProj flat=%.1fmm -> prom=%.1fmm, Ymin flat=%.3fm -> prom=%.3fm (delta=%.1fmm)\n",
                  a_flat.perineal_anterior_projection_mm, a_prom.perineal_anterior_projection_mm,
                  ymin_flat, ymin_prom, (ymin_flat - ymin_prom) * 1000.0f);
      BS_CHECK(ymin_flat >= 0.745f && ymin_prom >= 0.720f,
               "Female external perineal anatomy must anchor strictly at the anatomical pubic arch (never drifting down between thighs)");
      BS_CHECK(ymin_prom < ymin_flat - 0.008f,
               "Increasing labia_majora_fullness and labia_minora_protrusion_mm must measurably extend perineal geometry");
      BS_CHECK(r_flat.total_vertices_added == rf.total_vertices_added &&
               r_prom.total_vertices_added == rf.total_vertices_added &&
               r_prom.total_triangles_added == rf.total_triangles_added,
               "Perineal phenotype variations must preserve exact morph=1, rig=1 vertex and triangle counts!");
      check_phase6a_finite(sk_flat, "F23_PerinealFlat");
      check_phase6a_finite(sk_prom, "F23_PerinealProm");
#else
      BS_CHECK(rf.perineal_structures_built == 0u && rm.perineal_structures_built == 0u &&
               find_part(sk_f23, "Adipose_PerinealGenital") == nullptr,
               "CENSORED edition must strictly exclude Adipose_PerinealGenital");
#endif

      // 7. 90-Year-Old Hannah Senescence Telemetry, Sarcopenia, Breast Ptosis, inv==0 & 22y 0.0000 mm Invariance
      {
        HumanGenotype gt_h22 = make_character_genotype_preset(CharacterGenotypePreset::HannahMoeller);
        gt_h22.age_years = 22.0;
        BodyGenome h22{};
        apply_genotype_to_body_genome(h22, gt_h22);

        HumanGenotype gt_h90 = gt_h22;
        gt_h90.age_years = 90.0;
        BodyGenome h90{};
        apply_genotype_to_body_genome(h90, gt_h90);

        const float hs_h = std::clamp(static_cast<float>(h22.height_m) / 1.74f, 0.72f, 1.32f);
        const auto ph22 = evaluate_adipose_fascia_physiology(h22, {});
        const auto ph90 = evaluate_adipose_fascia_physiology(h90, {});
        BS_CHECK(eval_geriatric_ptosis_factor(h22) == 0.0f && eval_geriatric_ptosis_factor(h90) >= 0.90f,
                 "Geriatric ptosis factor must be exact 0.0 for 22y Hannah and >= 0.90 for 90y Hannah");
        BS_CHECK(ph90.mammary_ptosis_mm > ph22.mammary_ptosis_mm + 10.0f,
                 "90y Hannah adipose physiology must predict substantial Cooper ptosis increase vs 22y");

        auto sk_h22 = build_with_muscles(h22, false);
        auto sk_h90 = build_with_muscles(h90, false);
        const auto r_h22 = attach_adipose_fascia_to_skeleton(sk_h22, h22, {});
        const auto r_h90 = attach_adipose_fascia_to_skeleton(sk_h90, h90, {});
        const auto ah22 = audit_adipose_fascia_anatomy(sk_h22);
        const auto ah90 = audit_adipose_fascia_anatomy(sk_h90);

        BS_CHECK(ah22.valid && ah90.valid, "Both 22y and 90y Hannah Phase 6A anatomy audits must pass");
        BS_CHECK(r_h90.total_vertices_added == r_h22.total_vertices_added &&
                 r_h90.total_triangles_added == r_h22.total_triangles_added,
                 "22y -> 90y Hannah senescence must preserve exact morph=1, rig=1 vertex and triangle counts");
        check_phase6a_finite(sk_h22, "Hannah22y");
        check_phase6a_finite(sk_h90, "Hannah90y");

        // 7A. Sarcopenic limb reduction (90y Hannah vs 22y Hannah)
        const float d_arm_mm = ah22.upper_arm_mean_outer_radius_mm - ah90.upper_arm_mean_outer_radius_mm;
        const float d_thigh_mm = ah22.thigh_mean_outer_radius_mm - ah90.thigh_mean_outer_radius_mm;
        BS_CHECK(d_arm_mm >= 1.5f && d_thigh_mm >= 4.0f,
                 "90y Hannah must show quantitative sarcopenic upper-arm (>=1.5mm) and thigh (>=4.0mm) radius reduction vs 22y");

        // 7B. Clean manifold inv == 0 inverted-triangle audit helper
        auto count_inverted_tris = [](const ProceduralBoneMesh& m) -> size_t {
          size_t inv = 0u;
          const size_t nv = m.positions.size() / 3u;
          const size_t nt = m.indices.size() / 3u;
          if (m.normals.size() != nv * 3u) return nt;
          for (size_t t = 0u; t < nt; ++t) {
            const uint32_t i0 = m.indices[t * 3u + 0u];
            const uint32_t i1 = m.indices[t * 3u + 1u];
            const uint32_t i2 = m.indices[t * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) { ++inv; continue; }
            const float ax = m.positions[i1 * 3u + 0u] - m.positions[i0 * 3u + 0u];
            const float ay = m.positions[i1 * 3u + 1u] - m.positions[i0 * 3u + 1u];
            const float az = m.positions[i1 * 3u + 2u] - m.positions[i0 * 3u + 2u];
            const float bx = m.positions[i2 * 3u + 0u] - m.positions[i0 * 3u + 0u];
            const float by = m.positions[i2 * 3u + 1u] - m.positions[i0 * 3u + 1u];
            const float bz = m.positions[i2 * 3u + 2u] - m.positions[i0 * 3u + 2u];
            const float nx = ay * bz - az * by;
            const float ny = az * bx - ax * bz;
            const float nz = ax * by - ay * bx;
            const float nl = std::sqrt(std::max(0.0f, nx * nx + ny * ny + nz * nz));
            if (nl <= 1e-12f) continue;
            const float vnx = m.normals[i0 * 3u + 0u] + m.normals[i1 * 3u + 0u] + m.normals[i2 * 3u + 0u];
            const float vny = m.normals[i0 * 3u + 1u] + m.normals[i1 * 3u + 1u] + m.normals[i2 * 3u + 1u];
            const float vnz = m.normals[i0 * 3u + 2u] + m.normals[i1 * 3u + 2u] + m.normals[i2 * 3u + 2u];
            if ((nx * vnx + ny * vny + nz * vnz) < 0.0f) ++inv;
          }
          return inv;
        };

        auto measure_breast_apex_and_low_pole_y = [&](const ProceduralBoneMesh& tor, float& out_apex_y, float& out_low_pole_y) {
          float best_z = -1e9f;
          float apex_y = 0.0f;
          float low_y = 1e9f;
          const size_t nv = tor.positions.size() / 3u;
          for (size_t i = 0u; i < nv; ++i) {
            const float x = tor.positions[i * 3u + 0u];
            const float y = tor.positions[i * 3u + 1u];
            const float z = tor.positions[i * 3u + 2u];
            if (x > 0.040f * hs_h && x < 0.155f * hs_h && y > 0.96f * hs_h && y < 1.34f * hs_h) {
              if (z > best_z) {
                best_z = z;
                apex_y = y;
              }
            }
          }
          for (size_t i = 0u; i < nv; ++i) {
            const float x = tor.positions[i * 3u + 0u];
            const float y = tor.positions[i * 3u + 1u];
            const float z = tor.positions[i * 3u + 2u];
            if (x > 0.040f * hs_h && x < 0.155f * hs_h && y > 0.96f * hs_h && y < 1.34f * hs_h &&
                z >= best_z - 0.018f * hs_h) {
              low_y = std::min(low_y, y);
            }
          }
          out_apex_y = apex_y;
          out_low_pole_y = (low_y < 1e8f) ? low_y : apex_y;
        };

        const auto* tor_h22 = find_part(sk_h22, "Adipose_TorsoSubcutaneous");
        const auto* lmb_h22 = find_part(sk_h22, "Adipose_LimbsGluteal");
        const auto* tor_h90 = find_part(sk_h90, "Adipose_TorsoSubcutaneous");
        const auto* lmb_h90 = find_part(sk_h90, "Adipose_LimbsGluteal");
        BS_CHECK(tor_h22 != nullptr && lmb_h22 != nullptr && tor_h90 != nullptr && lmb_h90 != nullptr,
                 "Hannah 22y and 90y torso & limb SAT meshes must exist");

        // 7C. Inferior breast ptosis drop (pre-pose standing SAT + full world-gravity Grade-IV pendulum)
        auto sk_h90_grav = sk_h90;
        const auto rep_g90 = apply_geriatric_gravity_ptosis_pose_deform(sk_h90_grav, h90);
        BS_CHECK(rep_g90.applied && rep_g90.non_finite_verts == 0u && rep_g90.breast_verts_deformed >= 40u,
                 "90y Hannah standing world-gravity ptosis deform must activate cleanly with zero non-finite vertices");
        check_phase6a_finite(sk_h90_grav, "Hannah90y_GravityPtosis");

        const auto* tor_h90_grav = find_part(sk_h90_grav, "Adipose_TorsoSubcutaneous");
        float apex_y22 = 0.0f, low_y22 = 0.0f;
        float apex_y90_pre = 0.0f, low_y90_pre = 0.0f;
        float apex_y90_grav = 0.0f, low_y90_grav = 0.0f;
        size_t inv_tor90 = 0u, inv_lmb90 = 0u, inv_tor90_grav = 0u, inv_tor22 = 0u;
        if (tor_h22 && lmb_h22 && tor_h90 && lmb_h90 && tor_h90_grav) {
          measure_breast_apex_and_low_pole_y(*tor_h22, apex_y22, low_y22);
          measure_breast_apex_and_low_pole_y(*tor_h90, apex_y90_pre, low_y90_pre);
          measure_breast_apex_and_low_pole_y(*tor_h90_grav, apex_y90_grav, low_y90_grav);
          inv_tor22 = count_inverted_tris(*tor_h22);
          inv_tor90 = count_inverted_tris(*tor_h90);
          inv_lmb90 = count_inverted_tris(*lmb_h90);
          inv_tor90_grav = count_inverted_tris(*tor_h90_grav);
        }
        const float pre_drop_mm = (apex_y22 - apex_y90_pre) * 1000.0f;
        const float grav_low_drop_mm = (low_y22 - low_y90_grav) * 1000.0f;

        BS_CHECK(pre_drop_mm >= 8.0f,
                 "90y Hannah pre-pose torso SAT must exhibit measurable inferior breast relaxation (>= 8 mm vs 22y)");
        BS_CHECK(grav_low_drop_mm >= 55.0f,
                 "90y Hannah gravity-draped inferior breast pole must drop significantly (>= 55 mm vs 22y)");
        BS_CHECK(inv_tor22 == 0u && inv_tor90 == 0u && inv_lmb90 == 0u && inv_tor90_grav == 0u,
                 "90y Hannah senescence & gravity-ptosis SAT manifolds must have clean inv == 0 inverted triangles");

        // 7D. Exact 0.0000 mm invariance for 22y Hannah across all geriatric sculpt & gravity passes
        auto sk_h22_inv = sk_h22;
        ProceduralBoneMesh* tor22_mut = nullptr;
        ProceduralBoneMesh* fas22_mut = nullptr;
        ProceduralBoneMesh* per22_mut = nullptr;
        for (auto& pt : sk_h22_inv.parts) {
          if (pt.name == "Adipose_TorsoSubcutaneous") tor22_mut = &pt;
          else if (pt.name == "Fascia_DeepInvesting") fas22_mut = &pt;
          else if (pt.name == "Adipose_PerinealGenital") per22_mut = &pt;
        }
        BS_CHECK(tor22_mut != nullptr && fas22_mut != nullptr, "22y Hannah SAT & deep fascia must exist for invariance check");
        float max_h22_drift_mm = 0.0f;
        if (tor22_mut && fas22_mut) {
          const std::vector<float> tor_snap = tor22_mut->positions;
          const std::vector<float> fas_snap = fas22_mut->positions;
          const auto g_st22 = apply_geriatric_grade4_standing_sculpt(*tor22_mut, fas22_mut, h22, hs_h);
          BS_CHECK(!g_st22.applied && g_st22.ptosis_factor_01 == 0.0f &&
                   g_st22.torso_verts_sculpted == 0u && g_st22.fascia_verts_conformed == 0u,
                   "apply_geriatric_grade4_standing_sculpt must be exact no-op for 22y Hannah");
          const auto g_po22 = apply_geriatric_gravity_ptosis_pose_deform(sk_h22_inv, h22);
          BS_CHECK(!g_po22.applied && g_po22.ptosis_factor_01 == 0.0f &&
                   g_po22.breast_verts_deformed == 0u && g_po22.batwing_verts_deformed == 0u,
                   "apply_geriatric_gravity_ptosis_pose_deform must be exact no-op for 22y Hannah");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
          const size_t per22_mod = apply_geriatric_perineal_involution(*tor22_mut, fas22_mut, per22_mut, h22, hs_h);
          BS_CHECK(per22_mod == 0u, "apply_geriatric_perineal_involution must be exact no-op for 22y Hannah");
#else
          (void)per22_mut;
#endif
          for (size_t i = 0u; i < tor_snap.size(); ++i) {
            max_h22_drift_mm = std::max(max_h22_drift_mm, std::fabs(tor22_mut->positions[i] - tor_snap[i]) * 1000.0f);
          }
          for (size_t i = 0u; i < fas_snap.size(); ++i) {
            max_h22_drift_mm = std::max(max_h22_drift_mm, std::fabs(fas22_mut->positions[i] - fas_snap[i]) * 1000.0f);
          }
          BS_CHECK(tor22_mut->positions == tor_snap && fas22_mut->positions == fas_snap && max_h22_drift_mm == 0.0f,
                   "22y Hannah SAT & deep fascia must retain exact 0.0000 mm invariance");
        }

        std::printf("[adipose_test] Hannah 90y Senescence Gate: ArmR=%.1f->%.1fmm (-%.1fmm) ThighR=%.1f->%.1fmm (-%.1fmm) | "
                    "BreastDrop pre=%.1fmm gravPole=%.1fmm | inv(22/90tor/90lmb/90grav)=%zu/%zu/%zu/%zu | 22y_drift=%.4fmm\n",
                    ah22.upper_arm_mean_outer_radius_mm, ah90.upper_arm_mean_outer_radius_mm, d_arm_mm,
                    ah22.thigh_mean_outer_radius_mm, ah90.thigh_mean_outer_radius_mm, d_thigh_mm,
                    pre_drop_mm, grav_low_drop_mm, inv_tor22, inv_tor90, inv_lmb90, inv_tor90_grav, max_h22_drift_mm);
      }
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] bs_adipose_fascia_test (Phase 6A Standing ANSUR II / Storchle / Avsar / Biodiversity, %zu Layers, morph=1, rig=1)\n",
                kExpectedLayers);
  }
  return g_failures ? 1 : 0;
}
