// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/containment_audit.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/skin_thin_shell_xpbd.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/spine_and_contact_solver.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

/// Builds a closed outward-facing UV-sphere mesh centered at `c` with radius `r` (meters).
bs::anatomy::ProceduralBoneMesh make_sphere_mesh(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    float cx, float cy, float cz,
    float r,
    int n_lat = 20,
    int n_lon = 28) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.name = name;
  m.material = mat;
  constexpr float kPi = 3.14159265358979323846f;
  for (int il = 0; il <= n_lat; ++il) {
    const float th = kPi * static_cast<float>(il) / static_cast<float>(n_lat);
    const float st = std::sin(th);
    const float ct = std::cos(th);
    for (int io = 0; io <= n_lon; ++io) {
      const float ph = 2.0f * kPi * static_cast<float>(io) / static_cast<float>(n_lon);
      const float nx = st * std::cos(ph);
      const float ny = ct;
      const float nz = st * std::sin(ph);
      m.positions.push_back(cx + nx * r);
      m.positions.push_back(cy + ny * r);
      m.positions.push_back(cz + nz * r);
      m.normals.push_back(nx);
      m.normals.push_back(ny);
      m.normals.push_back(nz);
    }
  }
  const uint32_t stride = static_cast<uint32_t>(n_lon + 1);
  for (int il = 0; il < n_lat; ++il) {
    for (int io = 0; io < n_lon; ++io) {
      const uint32_t a = static_cast<uint32_t>(il) * stride + static_cast<uint32_t>(io);
      const uint32_t b = a + 1u;
      const uint32_t c = a + stride;
      const uint32_t d = c + 1u;
      // Outward CCW winding when viewed from outside (+normal)
      m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
      m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
    }
  }
  return m;
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Anatomical Containment & Penetration Audit Verification ===\n");

  // 1. Exact Synthetic Geometry Verification (Clean Deep Bone vs Thin Clearance Warning vs Poke-Through Error + Repair)
  {
    bs::anatomy::ProceduralSkeleton syn{};
    // Outer skin sphere R = 80.0 mm centered at (0, 1.0, 0)
    syn.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.0f, 1.0f, 0.0f, 0.080f, 24, 36));
    // Safe deep bone R = 50.0 mm (30 mm clearance inside skin -> MUST be Clean!)
    syn.parts.push_back(make_sphere_mesh(
        "SafeBone_Core", bs::anatomy::BoneMaterialKind::CorticalBone, 0.0f, 1.0f, 0.0f, 0.050f, 10, 14));
    // Thin-clearance bone extending to r = 79.0 mm (1.0 mm inside skin -> MUST trigger ThinClearanceWarning!)
    syn.parts.push_back(make_sphere_mesh(
        "ThinBone_Warning", bs::anatomy::BoneMaterialKind::CorticalBone, 0.069f, 1.0f, 0.0f, 0.010f, 10, 14));
    // Protruding bone extending to r = 84.5 mm (+4.5 mm outside skin -> MUST trigger PokeThroughError!)
    syn.parts.push_back(make_sphere_mesh(
        "PokeBone_Error", bs::anatomy::BoneMaterialKind::CorticalBone, -0.0745f, 1.0f, 0.0f, 0.010f, 10, 14));

    const size_t orig_skin_v = syn.parts[0].positions.size();
    const size_t orig_skin_i = syn.parts[0].indices.size();

    bs::anatomy::ContainmentAuditOptions aopt{};
    aopt.thin_warning_mm = 1.8f;
    aopt.context_label = "SyntheticSphere_Raw";
    const auto raw = bs::anatomy::audit_skin_containment(syn, aopt);

    expect(raw.has_skin_envelope, "Synthetic audit must index outer skin shell");
    expect(!raw.clean_no_poke_through, "Synthetic audit must detect PokeBone_Error protrusion");
    expect(raw.error_part_count == 1u, "Synthetic audit must flag exactly 1 PokeThroughError part");
    expect(raw.warning_part_count == 1u, "Synthetic audit must flag exactly 1 ThinClearanceWarning part");
    expect(raw.global_max_poke_mm >= 4.0f && raw.global_max_poke_mm <= 5.2f,
           "Synthetic PokeBone_Error protrusion depth must match ~4.5 mm within tolerance");
    expect(!raw.issues.empty() && raw.issues[0].part_name == "PokeBone_Error",
           "Worst issue must be sorted first (PokeBone_Error)");

    // Now test two-phase C2 conformal clearance solver (must preserve exact topology & resolve poke-through to 0!)
    bs::anatomy::ContainmentClearanceOptions copt{};
    copt.target_bone_clearance_mm = 2.4f;
    copt.body_smooth_radius_mm = 28.0f;
    copt.max_passes = 2;
    copt.context_label = "SyntheticSphere";
    const auto res = bs::anatomy::enforce_skin_containment_clearance(syn, copt);

    expect(res.raw_before.error_part_count == 1u, "Solver must preserve unfiltered raw_before error report");
    expect(res.resolved_after.clean_no_poke_through, "Solver must eliminate synthetic bone poke-through completely");
    expect(res.resolved_after.global_min_clearance_mm >= 1.5f,
           "Solver must restore safe dermal clearance (>= 1.5 mm) over both protruding and thin bones");
    expect(syn.parts[0].positions.size() == orig_skin_v && syn.parts[0].indices.size() == orig_skin_i,
           "Solver must strictly preserve 1:1 morph=1 / rig=1 vertex & index topology");
  }

  // 2. Live Full-Body Multi-Archetype Anatomical Containment Audit (Female 28y, Male 28y, Aged 90y, Thin BMI 17)
  {
    std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
    if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
    bs::anatomy::OsteologySsmModel ssm;
    const bool has_ssm = ssm.load(ssm_path);

    struct ArchetypeCase {
      const char* label;
      bs::BiologicalSex sex;
      double age_y;
      double height_m;
      double body_fat;
      double smmi;
    };
    const ArchetypeCase cases[] = {
        {"Female28_Canonical", bs::BiologicalSex::Female, 28.0, 1.66, 0.23, 7.6},
        {"Male28_Canonical",   bs::BiologicalSex::Male,   28.0, 1.78, 0.16, 9.4},
        {"Aged90_Geriatric",   bs::BiologicalSex::Female, 90.0, 1.60, 0.25, 5.9},
        {"ThinFemale24_BMI17", bs::BiologicalSex::Female, 24.0, 1.70, 0.11, 6.2},
    };

    for (const auto& tc : cases) {
      bs::HumanGenotype gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
      gt.sex = tc.sex;
      gt.age_years = tc.age_y;
      gt.height_m = tc.height_m;
      bs::BodyGenome bg{};
      bs::apply_genotype_to_body_genome(bg, gt);
      bg.metabolic.body_fat_fraction = tc.body_fat;
      bg.metabolic.skeletal_muscle_mass_index = tc.smmi;
      const auto dim = bs::anatomy::derive_dimorphism_profile(bg);

      auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                        : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.4f);

      bs::anatomy::MuscleBuildOptions mopt{};
      mopt.regions = bs::anatomy::MuscleRegionMask::All;
      (void)bs::anatomy::attach_muscles_to_skeleton(sk, bg, mopt);

      bs::anatomy::SkinBuildOptions skopt{};
      skopt.ensure_underlying_sat = true;
      (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);

      bs::anatomy::FaceHeadBuildOptions fopt{};
      fopt.use_preset_identity = false;
      fopt.suppress_legacy_face_pads_and_eyes = false;
      (void)bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fopt);

      bs::anatomy::ExtremityBuildOptions eopt{};
      (void)bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);

      size_t skin_v_before = 0u;
      for (const auto& pt : sk.parts) {
        if (pt.name.rfind("Skin_", 0) == 0) skin_v_before += pt.positions.size() / 3u;
      }

      bs::anatomy::ContainmentClearanceOptions copt{};
      copt.context_label = tc.label;
      copt.max_console_lines = 12u;
      const auto cres = bs::anatomy::enforce_skin_containment_clearance(sk, copt);

      size_t skin_v_after = 0u;
      for (const auto& pt : sk.parts) {
        if (pt.name.rfind("Skin_", 0) == 0) skin_v_after += pt.positions.size() / 3u;
      }

      expect(cres.raw_before.has_skin_envelope && cres.raw_before.parts_audited >= 20u,
             "Live full-body containment audit must index skin envelope & audit >= 20 internal parts");
      expect(skin_v_before == skin_v_after,
             "Conformal clearance solver must preserve 100% exact skin vertex count across morphs");
      expect(cres.resolved_after.total_poke_vertices <= cres.raw_before.total_poke_vertices,
             "Conformal clearance solver must never increase poke-through vertex count");
      expect(cres.resolved_after.global_max_poke_mm <= cres.raw_before.global_max_poke_mm + 0.05f,
             "Conformal clearance solver must reduce or maintain peak poke-through depth");

      const auto sk_aud = bs::anatomy::audit_skin_anatomy(sk, tc.sex == bs::BiologicalSex::Male);
      expect(sk_aud.valid && sk_aud.non_finite_verts == 0u,
             "Skin mesh must remain 100% finite and valid after conformal bone clearance");

      // Phase G5 Dynamic-Pose Containment Audit on Aged 90y in live `geriatric_standing` posture!
      if (tc.age_y >= 85.0) {
        bs::anatomy::SkinThinShellOptions ts_opt{};
        ts_opt.subdivide_4x = false;
        ts_opt.substeps = 16;
        (void)bs::anatomy::simulate_skin_thin_shell_xpbd(sk, bg, ts_opt);

        const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
        std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
        std::array<float, 3> pr{};
        expect(bs::physics::fill_named_body_pose("geriatric_standing", pe, pr),
               "Phase G5 geriatric_standing pose preset must resolve");
        bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, pe, pr, true, &bg);

        bs::anatomy::ContainmentAuditOptions pose_aopt{};
        pose_aopt.context_label = "Aged90_GeriatricStanding_Posed";
        pose_aopt.max_console_lines = 10u;
        const auto pose_aud = bs::anatomy::audit_skin_containment(sk, pose_aopt);
        expect(pose_aud.has_skin_envelope && pose_aud.parts_audited >= 20u,
               "Dynamic posed geriatric containment audit must run cleanly on live rig");
      }
    }
  }

  // 3. Internal-Organ Packing, Inter-Organ Overlap, Skeletal-Cage Intrusion & Cavity Centering QA Audits
  {
    // 3a. Clean non-overlapping synthetic visceral organs + rib inside centered outer torso skin
    bs::anatomy::ProceduralSkeleton clean{};
    clean.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.0f, 1.15f, 0.0f, 0.140f, 24, 36));
    clean.parts.push_back(make_sphere_mesh(
        "Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma, -0.045f, 1.15f, 0.0f, 0.036f, 16, 24));
    clean.parts.push_back(make_sphere_mesh(
        "Organ_Stomach", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.045f, 1.15f, 0.0f, 0.036f, 16, 24));
    clean.parts.push_back(make_sphere_mesh(
        "Rib6_R", bs::anatomy::BoneMaterialKind::CorticalBone, -0.105f, 1.15f, 0.0f, 0.010f, 12, 16));

    bs::anatomy::InternalOrganPackingAuditOptions popt{};
    popt.emit_console_report = true;
    const auto clean_rep = bs::anatomy::audit_internal_organ_packing(clean, popt);
    expect(clean_rep.valid, "Clean synthetic organ packing audit must report valid");
    expect(clean_rep.organs_audited == 2u, "Clean synthetic packing must audit exactly 2 visceral organs");
    expect(clean_rep.organ_pairs_checked == 1u, "Clean synthetic packing must check 1 distinct organ pair");
    expect(clean_rep.organ_organ_overlap_pairs == 0u && clean_rep.organ_organ_overlap_verts == 0u,
           "Clean non-overlapping visceral organs must report zero inter-organ overlaps");
    expect(clean_rep.organ_bone_overlap_verts == 0u && clean_rep.max_organ_bone_overlap_mm == 0.0f,
           "Clean visceral organs separated from rib must report zero skeletal-cage intrusion");
    expect(clean_rep.total_visceral_volume_liters > 0.30f && clean_rep.total_visceral_volume_liters < 0.50f,
           "Clean synthetic visceral volume must match analytical two-sphere volume (~0.39 L)");
    expect(clean_rep.cavity_center_offset_mm < 1.0f,
           "Centered visceral organs inside centered torso skin must report < 1.0 mm cavity offset");
    expect(clean_rep.min_rib_skin_clearance_mm >= 22.0f && clean_rep.min_rib_skin_clearance_mm <= 28.0f,
           "Rib-to-skin clearance must match synthetic ~25 mm radial margin");
    expect(clean_rep.min_viscera_skin_clearance_mm >= 35.0f,
           "Deep centered viscera must report healthy skin clearance (>= 35 mm)");

    // 3b. Deliberately colliding Organ_Liver + Organ_Stomach (~20 mm overlap depth)
    bs::anatomy::ProceduralSkeleton collide{};
    collide.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.0f, 1.15f, 0.0f, 0.140f, 20, 28));
    collide.parts.push_back(make_sphere_mesh(
        "Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma, -0.030f, 1.15f, 0.0f, 0.040f, 16, 24));
    collide.parts.push_back(make_sphere_mesh(
        "Organ_Stomach", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.030f, 1.15f, 0.0f, 0.040f, 16, 24));

    const auto col_rep = bs::anatomy::audit_internal_organ_packing(collide, popt);
    expect(col_rep.valid, "Colliding organ packing audit must report valid");
    expect(col_rep.organ_organ_overlap_pairs >= 1u && col_rep.organ_organ_overlap_verts > 0u,
           "Deliberately colliding Organ_Liver + Organ_Stomach must be detected");
    expect(col_rep.max_organ_overlap_mm > 5.0f && col_rep.max_organ_overlap_mm <= 22.0f,
           "Colliding Organ_Liver + Organ_Stomach must measure exact penetration depth (> 5 mm, ~20 mm)");
    expect(!col_rep.top_overlaps.empty() &&
               col_rep.top_overlaps[0].organ_a == "Organ_Liver" &&
               col_rep.top_overlaps[0].organ_b == "Organ_Stomach",
           "Worst overlap record must name Organ_Liver <-> Organ_Stomach");

    // 3c. Deliberate organ-to-skeletal-cage intrusion (Organ_Liver intersecting Rib6_R by ~11 mm)
    bs::anatomy::ProceduralSkeleton bone_hit{};
    bone_hit.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.0f, 1.15f, 0.0f, 0.150f, 20, 28));
    bone_hit.parts.push_back(make_sphere_mesh(
        "Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma, -0.060f, 1.15f, 0.0f, 0.040f, 16, 24));
    bone_hit.parts.push_back(make_sphere_mesh(
        "Rib6_R", bs::anatomy::BoneMaterialKind::CorticalBone, -0.105f, 1.15f, 0.0f, 0.016f, 16, 24));

    const auto bone_rep = bs::anatomy::audit_internal_organ_packing(bone_hit, popt);
    expect(bone_rep.valid && bone_rep.organ_bone_overlap_verts > 0u && bone_rep.max_organ_bone_overlap_mm > 5.0f,
           "Organ_Liver penetrating Rib6_R must be detected by skeletal-cage intrusion audit");

    // 3d. Deliberately shifted outer skin envelope (+30 mm X, -15 mm Z -> ~33.54 mm XZ offset)
    bs::anatomy::ProceduralSkeleton shifted{};
    shifted.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.030f, 1.15f, -0.015f, 0.150f, 24, 36));
    shifted.parts.push_back(make_sphere_mesh(
        "Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma, -0.045f, 1.15f, 0.0f, 0.036f, 16, 24));
    shifted.parts.push_back(make_sphere_mesh(
        "Organ_Stomach", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.045f, 1.15f, 0.0f, 0.036f, 16, 24));

    const auto shift_rep = bs::anatomy::audit_internal_organ_packing(shifted, popt);
    expect(shift_rep.valid, "Shifted outer skin packing audit must report valid");
    expect(shift_rep.cavity_center_offset_mm >= 31.0f && shift_rep.cavity_center_offset_mm <= 36.0f,
           "Deliberately shifted outer skin must be accurately measured by cavity_center_offset_mm (~33.5 mm)");

    // 3e. Intra-organ sub-part exemptions (Heart myocardium/pericardium, Brain cortex/meninges, Lung/pleura)
    bs::anatomy::ProceduralSkeleton intra{};
    intra.parts.push_back(make_sphere_mesh(
        "Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin, 0.0f, 1.25f, 0.0f, 0.150f, 20, 28));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_HeartMyocardium", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.0f, 1.25f, 0.0f, 0.035f, 16, 24));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_HeartPericardium", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.0f, 1.25f, 0.0f, 0.040f, 16, 24));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_LungLeftLobes", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.075f, 1.25f, 0.0f, 0.030f, 14, 20));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_ParietalPleura", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.075f, 1.25f, 0.0f, 0.034f, 14, 20));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_Cerebrum", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.0f, 1.62f, 0.0f, 0.042f, 14, 20));
    intra.parts.push_back(make_sphere_mesh(
        "Organ_MeningesDura", bs::anatomy::BoneMaterialKind::LungParenchyma, 0.0f, 1.62f, 0.0f, 0.046f, 14, 20));

    const auto intra_rep = bs::anatomy::audit_internal_organ_packing(intra, popt);
    expect(intra_rep.valid && intra_rep.organs_audited == 6u,
           "Intra-organ exemption test must audit all 6 organ sub-parts cleanly");
    expect(intra_rep.organ_organ_overlap_pairs == 0u && intra_rep.organ_organ_overlap_verts == 0u,
           "Nested intra-organ sub-parts (heart/pericardium, lung/pleura, cerebrum/meninges) must be exempted");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Anatomical Containment & Penetration Audit checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
