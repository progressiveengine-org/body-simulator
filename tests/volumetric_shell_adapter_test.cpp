// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/clean_slate_3d_body.h"
#include "anatomy/containment_audit.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/visceral_organ_system.h"
#include "anatomy/visceral_packing_solver.h"
#include "anatomy/volumetric_cavity_warp.h"
#include "anatomy/volumetric_shell_adapter.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

bs::anatomy::ProceduralBoneMesh make_sphere(
    const char* name,
    bs::anatomy::BoneMaterialKind mat,
    float cx, float cy, float cz,
    float rx, float ry, float rz,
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
      m.positions.push_back(cx + nx * rx);
      m.positions.push_back(cy + ny * ry);
      m.positions.push_back(cz + nz * rz);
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
      m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
      m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
    }
  }
  return m;
}

float part_bbox_volume(const bs::anatomy::ProceduralBoneMesh& m) {
  if (m.positions.size() < 9u) return 0.0f;
  float x0 = 1e9f, y0 = 1e9f, z0 = 1e9f, x1 = -1e9f, y1 = -1e9f, z1 = -1e9f;
  for (size_t i = 0u; i + 2u < m.positions.size(); i += 3u) {
    x0 = std::min(x0, m.positions[i]);     x1 = std::max(x1, m.positions[i]);
    y0 = std::min(y0, m.positions[i + 1]); y1 = std::max(y1, m.positions[i + 1]);
    z0 = std::min(z0, m.positions[i + 2]); z1 = std::max(z1, m.positions[i + 2]);
  }
  return std::max(0.0f, x1 - x0) * std::max(0.0f, y1 - y0) * std::max(0.0f, z1 - z0);
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Volumetric Shell-to-Internal-Anatomy Adapter Test ===\n");

  // 1. Synthetic Multi-Layer Shell Morph: slimmed outer skin MUST remain 0.000 mm invariant
  //    while SAT, Muscle, Visceral Organ, and Vessel smoothly adapt inside with zero poke-through!
  {
    bs::anatomy::ProceduralSkeleton sk{};
    sk.parts.push_back(make_sphere("Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin,
                                   0.0f, 1.15f, 0.0f, 0.110f, 0.160f, 0.095f, 24, 36));
    // Subcutaneous adipose protruding +4 mm past slimmed skin
    sk.parts.push_back(make_sphere("Adipose_TorsoSubcutaneous", bs::anatomy::BoneMaterialKind::SubcutaneousAdipose,
                                   0.0f, 1.15f, 0.0f, 0.114f, 0.150f, 0.098f, 20, 28));
    // Skeletal muscle protruding +9 mm laterally past slimmed skin
    sk.parts.push_back(make_sphere("Muscles_DeltoidPec", bs::anatomy::BoneMaterialKind::SkeletalMuscleBelly,
                                   0.085f, 1.15f, 0.0f, 0.034f, 0.045f, 0.030f, 14, 20));
    // Visceral organ displaced to touch/poke past slimmed anterior/lateral wall
    sk.parts.push_back(make_sphere("Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma,
                                   -0.072f, 1.15f, 0.025f, 0.046f, 0.040f, 0.038f, 14, 20));
    // Vessel protruding +6 mm past slimmed skin
    sk.parts.push_back(make_sphere("Vascular_ThoracicArtery", bs::anatomy::BoneMaterialKind::SystemicArtery,
                                   0.0f, 1.15f, 0.086f, 0.015f, 0.030f, 0.015f, 12, 16));

    const std::vector<float> skin_orig = sk.parts[0].positions;
    const float organ_vol_before = part_bbox_volume(sk.parts[3]);

    bs::BodyGenome bg{};
    bg.height_m = 1.69;
    bs::anatomy::VolumetricShellAdaptOptions opt{};
    opt.enable_cavity_warp = false;
    opt.enable_inter_organ_packing = false;
    opt.context_label = "SyntheticSlimShell";
    const auto rep = bs::anatomy::adapt_internal_anatomy_to_skin_shell(sk, bg, opt);

    // Verify 0.0000 mm drift on outer skin shell!
    float max_skin_drift = 0.0f;
    for (size_t i = 0u; i < skin_orig.size(); ++i) {
      max_skin_drift = std::max(max_skin_drift, std::fabs(sk.parts[0].positions[i] - skin_orig[i]));
    }
    const float organ_vol_after = part_bbox_volume(sk.parts[3]);

    bs::anatomy::ContainmentAuditOptions aopt{};
    aopt.check_bones_and_cartilage = false;
    aopt.check_dentition = false;
    aopt.check_muscles_and_ligaments = true;
    aopt.check_organs_vessels_nerves = true;
    aopt.emit_console_warnings = false;
    const auto aud = bs::anatomy::audit_skin_containment(sk, aopt);

    std::printf("[SYNTHETIC] valid=%d pokes=%zu->%zu sat=%zu mus=%zu org=%zu vas=%zu maxShift(sat=%.1f mus=%.1f org=%.1f) orgVol=%.2f skinDrift=%.4fmm\n",
                static_cast<int>(rep.valid), rep.pokes_before, rep.pokes_after,
                rep.sat_parts_adapted, rep.muscle_parts_adapted, rep.viscera_parts_adapted,
                rep.vessel_nerve_parts_adapted, rep.max_sat_shift_mm, rep.max_muscle_shift_mm,
                rep.max_viscera_shift_mm, organ_vol_after / std::max(1e-9f, organ_vol_before),
                max_skin_drift * 1000.0f);

    expect(rep.valid && rep.has_skin_envelope, "Synthetic volumetric shell adapter must report valid");
    expect(max_skin_drift == 0.0f && rep.outer_skin_drift_mm == 0.0f,
           "Outer skin silhouette must have strictly 0.0000 mm distortion");
    expect(rep.pokes_before > 0u && rep.pokes_after == 0u,
           "Volumetric shell adapter must resolve all internal pokes to 0");
    expect(rep.sat_parts_adapted == 1u && rep.muscle_parts_adapted == 1u &&
           rep.viscera_parts_adapted == 1u && rep.vessel_nerve_parts_adapted == 1u,
           "All 4 internal tiers (SAT, muscle, organ, vessel) must adapt cleanly");
    expect(aud.clean_no_poke_through, "Post-adaptation containment audit must pass with zero poke-through");
    expect(organ_vol_after >= organ_vol_before * 0.80f,
           "Cavity-level organ packing must rigidly shift organ and preserve >=80% visceral volume");
  }

  // 2. Live Full-Body Hannah Moeller + Deliberate Slimmed Waist/Scapula 3D Target Shell Test
  {
    std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
    if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
    bs::anatomy::OsteologySsmModel ssm;
    const bool has_ssm = ssm.load(ssm_path);

    const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.4f);

    bs::anatomy::MuscleBuildOptions mopt{};
    mopt.regions = bs::anatomy::MuscleRegionMask::All;
    (void)bs::anatomy::attach_muscles_to_skeleton(sk, bg, mopt);

    bs::anatomy::CardiacOrganOptions copt{};
    copt.emit_audit_warnings = false;
    (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sk, bg, copt);

    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);

    bs::anatomy::FaceHeadBuildOptions fopt{};
    fopt.use_preset_identity = true;
    (void)bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fopt);

    bs::anatomy::ExtremityBuildOptions eopt{};
    (void)bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);

    // Deliberately slim outer torso skin waist/back by -12 mm (simulating an arbitrary custom 3D scan!)
    std::vector<float> torso_skin_saved;
    for (auto& pt : sk.parts) {
      if (pt.name != "Skin_IntegumentTorso") continue;
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float y = pt.positions[i * 3u + 1u];
        const float w_waist = std::exp(-std::pow((y - 1.05f) / 0.14f, 2.0f));
        pt.positions[i * 3u] *= (1.0f - 0.09f * w_waist);
        pt.positions[i * 3u + 2u] *= (1.0f - 0.07f * w_waist);
      }
      torso_skin_saved = pt.positions;
    }

    bs::anatomy::VolumetricShellAdaptOptions vopt{};
    vopt.adapt_bones = false;
    vopt.context_label = "HannahSlim3DShell";
    const auto vrep = bs::anatomy::adapt_internal_anatomy_to_skin_shell(sk, bg, vopt);

    float live_skin_drift = 0.0f;
    for (const auto& pt : sk.parts) {
      if (pt.name == "Skin_IntegumentTorso" && pt.positions.size() == torso_skin_saved.size()) {
        for (size_t i = 0u; i < torso_skin_saved.size(); ++i) {
          live_skin_drift = std::max(live_skin_drift, std::fabs(pt.positions[i] - torso_skin_saved[i]));
        }
      }
    }

    std::printf("[LIVE HANNAH SLIM] valid=%d pokes=%zu->%zu mus=%zu org=%zu sat=%zu maxMus=%.1fmm skinDrift=%.4fmm\n",
                static_cast<int>(vrep.valid), vrep.pokes_before, vrep.pokes_after,
                vrep.muscle_parts_adapted, vrep.viscera_parts_adapted, vrep.sat_parts_adapted,
                vrep.max_muscle_shift_mm, live_skin_drift * 1000.0f);

    expect(vrep.valid && vrep.has_skin_envelope, "Live Hannah volumetric shell adaptation must succeed");
    expect(live_skin_drift == 0.0f, "Live Hannah custom sculpted outer skin must have 0.0000 mm drift");
    expect(vrep.pokes_after <= vrep.pokes_before, "Live adaptation must never worsen poke count");
  }

  // 3. Clean-Slate 3D-Scan-First Global Body-Frame & 2-Tier 4D Bilateral Wendland-C2 RBF Check
  {
    expect(bs::anatomy::has_clean_3d_body_frame("hannah_moeller"),
           "Hannah Moeller must enable Clean-Slate 3D-Scan-First global body frame");
    expect(!bs::anatomy::has_clean_3d_body_frame("lukas_weber"),
           "Non-3D-scan characters must remain untouched by Clean-Slate body frame");
    expect(bs::anatomy::has_clean_3d_body_target("hannah_moeller"),
           "Hannah Moeller must use Clean-Slate 3D-Scan-First body engine");
    expect(!bs::anatomy::has_clean_3d_body_target("lukas_weber"),
           "Non-3D-scan characters must remain untouched by Clean-Slate branch");
    // Verify global body-frame rigid head translation, flat floor, bilateral symmetry & cross-midline knee safety
    const auto f_sole = bs::anatomy::eval_clean_slate_body_frame(0.05f, 0.00f, 0.05f, 0.97126f, +1);
    expect(std::fabs(f_sole[1]) < 1e-6f, "Clean-Slate body frame must keep plantar soles strictly flat on y=0");
    const auto f_h1 = bs::anatomy::eval_clean_slate_body_frame(0.03f, 1.56f, 0.05f, 0.97126f, 0);
    const auto f_h2 = bs::anatomy::eval_clean_slate_body_frame(0.00f, 1.66f, -0.04f, 0.97126f, 0);
    expect(std::fabs((f_h1[1] - 1.56f) - (f_h2[1] - 1.66f)) < 1e-5f &&
               std::fabs((f_h1[2] - 0.05f) - (f_h2[2] + 0.04f)) < 1e-5f,
           "Clean-Slate body frame must be a pure rigid translation across the entire cranium/face");
    const auto f_kl = bs::anatomy::eval_clean_slate_body_frame(-0.001f, 0.45f, 0.0f, 0.97126f, +1);
    const auto f_kr = bs::anatomy::eval_clean_slate_body_frame(+0.001f, 0.45f, 0.0f, 0.97126f, -1);
    expect(f_kl[0] > 0.005f && f_kr[0] < -0.005f && std::fabs(f_kl[0] + f_kr[0]) < 1e-6f,
           "Clean-Slate body frame must keep cross-midline medial knee vertices strictly on their topological leg");

    const auto cs = bs::anatomy::make_clean_3d_body_field("hannah_moeller");
    expect(cs.enabled && cs.num_anchors == 160u && cs.num_fine_anchors == 320u,
           "Hannah Clean-Slate 2-tier 4D RBF field must load all 160 coarse + 320 fine anchors");
    // Exact 0.0000 mm cuff lock
    const auto d_cuff = bs::anatomy::eval_clean_slate_3d_body_disp(cs, 0.25f, 0.85f, -0.06f, 1u, 0.97f, 0.0f);
    expect(d_cuff[0] == 0.0f && d_cuff[1] == 0.0f && d_cuff[2] == 0.0f,
           "Clean-Slate 4D RBF must guarantee exact 0.0000 mm cuff drift");
    // Exact 0.0000 mm bilateral symmetry across torso and legs
    const auto d_pos = bs::anatomy::eval_clean_slate_3d_body_disp(cs,  0.12f, 1.05f, 0.06f, 0u, 0.97f, 1.0f);
    const auto d_neg = bs::anatomy::eval_clean_slate_3d_body_disp(cs, -0.12f, 1.05f, 0.06f, 0u, 0.97f, 1.0f);
    expect(std::fabs(d_pos[0] + d_neg[0]) < 1e-6f &&
               std::fabs(d_pos[1] - d_neg[1]) < 1e-6f &&
               std::fabs(d_pos[2] - d_neg[2]) < 1e-6f,
           "Clean-Slate 4D RBF torso must satisfy exact 0.0000 mm bilateral symmetry");
    const auto l_pos = bs::anatomy::eval_clean_slate_3d_body_disp(cs,  0.07f, 0.55f, 0.02f, 3u, 0.97f, 1.0f);
    const auto l_neg = bs::anatomy::eval_clean_slate_3d_body_disp(cs, -0.07f, 0.55f, 0.02f, 4u, 0.97f, 1.0f);
    expect(std::fabs(l_pos[0] + l_neg[0]) < 1e-6f &&
               std::fabs(l_pos[1] - l_neg[1]) < 1e-6f &&
               std::fabs(l_pos[2] - l_neg[2]) < 1e-6f,
           "Clean-Slate 4D RBF legs must satisfy exact 0.0000 mm bilateral symmetry");
  }

  // 4. Bidirectional Volumetric Cavity Warp + Joint-Safe Skeletal Cage + Inter-Organ PBD Packing + Vascular Hila Test
  {
    bs::anatomy::ProceduralSkeleton sk{};
    // Expanded outer torso shell (wider + shifted +14 mm in +X -> tests OUTWARD bidirectional cavity expansion!)
    sk.parts.push_back(make_sphere("Skin_IntegumentTorso", bs::anatomy::BoneMaterialKind::HumanSkin,
                                   0.014f, 1.15f, 0.0f, 0.175f, 0.240f, 0.125f, 24, 36));
    // Thoracic ribcage bone sitting inside narrower baseline radius (must expand smoothly outward with shell!)
    sk.parts.push_back(make_sphere("Rib05_R", bs::anatomy::BoneMaterialKind::CorticalBone,
                                   -0.068f, 1.18f, 0.0f, 0.024f, 0.018f, 0.024f, 12, 16));
    // Two overlapping visceral organs (stiff Liver colliding into compliant Stomach) + supplying hepatic vessel!
    sk.parts.push_back(make_sphere("Organ_Liver", bs::anatomy::BoneMaterialKind::LungParenchyma,
                                   -0.022f, 1.10f, 0.010f, 0.044f, 0.038f, 0.038f, 14, 20));
    sk.parts.push_back(make_sphere("Organ_UpperGI", bs::anatomy::BoneMaterialKind::GiStomachWall,
                                   0.020f, 1.10f, 0.010f, 0.038f, 0.034f, 0.034f, 14, 20));
    sk.parts.push_back(make_sphere("Organ_PortalHepaticVessels", bs::anatomy::BoneMaterialKind::SystemicArtery,
                                   -0.015f, 1.10f, 0.010f, 0.012f, 0.026f, 0.012f, 10, 14));

    const std::vector<float> skin_orig = sk.parts[0].positions;
    const auto snaps = bs::anatomy::snapshot_visceral_organ_states(sk);

    bs::BodyGenome bg{};
    bg.height_m = 1.69;
    bs::anatomy::VolumetricCavityWarpOptions cw_opt{};
    const auto cw_rep = bs::anatomy::apply_volumetric_cavity_warp(sk, bg, cw_opt);
    const auto pk_rep = bs::anatomy::solve_visceral_inter_organ_packing(sk, bg, snaps);

    bs::anatomy::InternalOrganPackingAuditOptions io_opt{};
    const auto io_rep = bs::anatomy::audit_internal_organ_packing(sk, io_opt);

    float max_skin_drift = 0.0f;
    for (size_t i = 0u; i < skin_orig.size(); ++i) {
      max_skin_drift = std::max(max_skin_drift, std::fabs(sk.parts[0].positions[i] - skin_orig[i]));
    }
    std::printf("[CAVITY+PACK] cwValid=%d bones=%zu soft=%zu pkValid=%d orgContacts=%zu->%zu volRet=%.2f "
                "hila=%zu hilumMm=%.2f ioValid=%d ioVolL=%.3f skinDrift=%.4fmm\n",
                static_cast<int>(cw_rep.valid), cw_rep.bone_parts_warped, cw_rep.soft_parts_warped,
                static_cast<int>(pk_rep.valid), pk_rep.organ_organ_contacts_before, pk_rep.organ_organ_contacts_after,
                pk_rep.min_volume_retention_01, pk_rep.vascular_parts_retargeted, pk_rep.max_hilum_follow_mm,
                static_cast<int>(io_rep.valid), io_rep.total_visceral_volume_liters, max_skin_drift * 1000.0f);

    expect(cw_rep.valid && cw_rep.has_skin_shell, "Bidirectional cavity warp must succeed on synthetic torso");
    expect(max_skin_drift == 0.0f && cw_rep.outer_skin_drift_mm == 0.0f,
           "Bidirectional cavity warp + packing must keep outer skin strictly 0.0000 mm invariant");
    expect(pk_rep.valid && pk_rep.organs_processed >= 2u, "Inter-organ PBD packing solver must process organs cleanly");
    expect(pk_rep.organ_organ_contacts_after <= pk_rep.organ_organ_contacts_before,
           "Inter-organ PBD packing must reduce or hold zero inter-organ contacts");
    expect(pk_rep.min_volume_retention_01 >= 0.88f,
           "Signed-volume conservation must retain >=88% organ volume");
    expect(pk_rep.vascular_parts_retargeted >= 1u,
           "Vascular hilum coupling must retarget supplying organ vessels");
    expect(io_rep.valid && io_rep.organs_audited >= 2u && io_rep.total_visceral_volume_liters > 0.05f,
           "Internal organ packing QA audit must run cleanly and report positive visceral volume");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Volumetric Shell-to-Internal-Anatomy Adapter checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
