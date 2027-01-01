// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/anatomy_realism_validator.h"
#include "anatomy/extremity_geriatric_90y.h"
#include "anatomy/geriatric_ptosis_physics.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/soft_tissue_biomechanics.h"
#include "anatomy/soft_tissue_pose_deform.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/geriatric_90y_poses.h"
#include "physics/spine_and_contact_solver.h"
#include "render/hannah_skin_detail.h"
#include "render/procedural_skin_geriatric_90y.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

const bs::anatomy::ProceduralBoneMesh* find_part(const bs::anatomy::ProceduralSkeleton& sk, const char* name) {
  for (const auto& p : sk.parts) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

std::vector<size_t> collect_region_indices(
    const bs::anatomy::ProceduralBoneMesh& m,
    float x_lo, float x_hi, float y_lo, float y_hi, float z_lo, float z_hi) {
  std::vector<size_t> out;
  const size_t nv = m.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = m.positions[i * 3u];
    const float y = m.positions[i * 3u + 1u];
    const float z = m.positions[i * 3u + 2u];
    if (x >= x_lo && x <= x_hi && y >= y_lo && y <= y_hi && z >= z_lo && z <= z_hi) {
      out.push_back(i);
    }
  }
  return out;
}

float mean_indexed_coord(
    const bs::anatomy::ProceduralBoneMesh& m,
    const std::vector<size_t>& idx,
    int axis) {
  if (idx.empty()) return 0.0f;
  double s = 0.0;
  for (size_t i : idx) {
    s += static_cast<double>(m.positions[i * 3u + static_cast<size_t>(axis)]);
  }
  return static_cast<float>(s / static_cast<double>(idx.size()));
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Living Soft-Tissue Biomechanics Verification ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);

  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::BodyGenome bg{};
  bs::apply_genotype_to_body_genome(bg, gt);
  const auto dim = bs::anatomy::derive_dimorphism_profile(bg);

  auto build_hannah = [&]() {
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.4f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
    return sk;
  };

  // 1. Standing vs Supine Cooper's Ligament Gravity Equilibrium + Synchronized SAT!
  {
    auto sk_stand = build_hannah();
    auto sk_supine = sk_stand;
    const auto* t_base = find_part(sk_stand, "Skin_IntegumentTorso");
    expect(t_base != nullptr, "Skin_IntegumentTorso must exist");
    if (t_base != nullptr) {
      const auto breast_idx = collect_region_indices(*t_base, 0.055f, 0.125f, 1.18f, 1.28f, 0.06f, 0.25f);
      expect(!breast_idx.empty(), "Mammary ROI must contain skin vertices");
      const float base_bz = mean_indexed_coord(*t_base, breast_idx, 2);
      const float base_bx = mean_indexed_coord(*t_base, breast_idx, 0);

      bs::anatomy::SoftTissueBiomechanicsState st_stand{};
      st_stand.gravity_dir = {0.0f, -1.0f, 0.0f};
      st_stand.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
      const auto rep_st = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_stand, bg, st_stand);

      bs::anatomy::SoftTissueBiomechanicsState st_sup{};
      st_sup.gravity_dir = {0.0f, 0.0f, -1.0f};
      const auto rep_su = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_supine, bg, st_sup);

      const auto* t_sup = find_part(sk_supine, "Skin_IntegumentTorso");
      const float sup_bz = mean_indexed_coord(*t_sup, breast_idx, 2);
      const float sup_bx = mean_indexed_coord(*t_sup, breast_idx, 0);

      std::printf("[GRAVITY] stand(skinV=%zu satV=%zu grav=%.2fmm garm=%.2fmm) supine(dz=%.2fmm dx=%.2fmm)\n",
                  rep_st.skin_verts_deformed, rep_st.sat_verts_deformed, rep_st.max_gravity_shift_mm,
                  rep_st.max_garment_indent_mm, (sup_bz - base_bz) * 1000.0f, (sup_bx - base_bx) * 1000.0f);

      expect(rep_st.valid && rep_su.valid, "Both standing and supine soft-tissue passes must be valid");
      expect(rep_st.sat_verts_deformed > 0u, "Subcutaneous SAT must deform synchronously with skin");
      expect(rep_st.max_garment_indent_mm > 0.2f && rep_st.max_garment_indent_mm < 5.0f,
             "Swimsuit elastic indentation must be subtle and realistic (0.2..5.0 mm)");
      expect(sup_bz < base_bz - 0.0015f, "Supine gravity must settle anterior mammary projection posteriorly");
      expect(sup_bx > base_bx + 0.0010f, "Supine gravity must splay mammary soft tissue slightly laterally");
    }
  }

  // 2. Pose-Coupled Muscle Contraction (Biceps + Quad + Calf + Contralateral SCM + Inguinal Crease)
  {
    auto sk_pose = build_hannah();
    bs::anatomy::SoftTissueBiomechanicsState st_pose{};
    st_pose.head_yaw_deg = 25.0f;
    st_pose.left_shoulder_elev_deg = 120.0f;
    st_pose.left_elbow_flex_deg = 105.0f;
    st_pose.left_hip_flex_deg = 85.0f;
    st_pose.left_knee_flex_deg = 90.0f;
    st_pose.left_ankle_plantar_deg = 35.0f;
    const auto rep_p = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_pose, bg, st_pose);
    const auto sk_aud = bs::anatomy::audit_skin_anatomy(sk_pose, false);

    std::printf("[POSE MUSCLE] valid=%d musBulge=%.2fmm skinV=%zu satV=%zu skinAud=%d\n",
                static_cast<int>(rep_p.valid), rep_p.max_muscle_bulge_mm,
                rep_p.skin_verts_deformed, rep_p.sat_verts_deformed, static_cast<int>(sk_aud.valid));

    expect(rep_p.valid && rep_p.non_finite_verts == 0u, "Pose muscle contraction pass must be 100% finite");
    expect(rep_p.max_muscle_bulge_mm >= 1.5f && rep_p.max_muscle_bulge_mm <= 10.0f,
           "Active muscle contraction bulge must sit in realistic physiological range (1.5..10 mm)");
    expect(sk_aud.valid, "Skin anatomy audit must stay 100% valid after living soft-tissue deformation");
  }

  // 3. Clothed Swimsuit Elastic Compression vs 0.000 mm Bare & 0.000 mm Topless Panties Breast Delta
  {
    const auto sk_bare = build_hannah();
    auto sk_none = sk_bare;
    auto sk_panties = sk_bare;
    auto sk_swim = sk_bare;

    const auto rep_none = bs::anatomy::apply_elastic_garment_soft_tissue_compression(
        sk_none, bg, bs::anatomy::CharacterOutfitPreset::None);
    const auto rep_pan = bs::anatomy::apply_elastic_garment_soft_tissue_compression(
        sk_panties, bg, bs::anatomy::CharacterOutfitPreset::HannahWhitePanties);
    const auto rep_sw = bs::anatomy::apply_elastic_garment_soft_tissue_compression(
        sk_swim, bg, bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit);

    const auto* t_bare = find_part(sk_bare, "Skin_IntegumentTorso");
    const auto* t_pan = find_part(sk_panties, "Skin_IntegumentTorso");
    const auto* t_sw = find_part(sk_swim, "Skin_IntegumentTorso");
    expect(t_bare != nullptr && t_pan != nullptr && t_sw != nullptr, "Torso skin present for compression test");
    if (t_bare && t_pan && t_sw) {
      const float hs = std::clamp(static_cast<float>(bg.height_m) / 1.74f, 0.78f, 1.30f);
      float pan_max_breast_mm = 0.0f;
      float sw_min_breast_dz_mm = 0.0f;
      float sw_max_scap_dz_mm = 0.0f;
      float sw_min_abd_dz_mm = 0.0f;
      float sw_max_stern_dz_mm = 0.0f;
      float sw_min_latcup_dx_mm = 0.0f;
      float sw_max_glute_dz_mm = 0.0f;
      const size_t nv = t_bare->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float x0 = t_bare->positions[i * 3u];
        const float y0 = t_bare->positions[i * 3u + 1u];
        const float z0 = t_bare->positions[i * 3u + 2u];
        const float axn = std::fabs(x0) / hs;
        const float yn = y0 / hs;
        const float zn = z0 / hs;
        if (yn > 1.12f) {
          const float dxp = t_pan->positions[i * 3u] - x0;
          const float dyp = t_pan->positions[i * 3u + 1u] - y0;
          const float dzp = t_pan->positions[i * 3u + 2u] - z0;
          pan_max_breast_mm = std::max(pan_max_breast_mm, std::sqrt(dxp * dxp + dyp * dyp + dzp * dzp) * 1000.0f);
        }
        const float dx_sw_rad_mm = ((x0 >= 0.0f) ? 1.0f : -1.0f) * (t_sw->positions[i * 3u] - x0) * 1000.0f;
        const float dz_sw_mm = (t_sw->positions[i * 3u + 2u] - z0) * 1000.0f;
        if (yn > 1.17f && yn < 1.29f && axn > 0.045f && axn < 0.115f && zn > 0.05f) {
          sw_min_breast_dz_mm = std::min(sw_min_breast_dz_mm, dz_sw_mm);
        }
        if (yn > 1.20f && yn < 1.29f && axn < 0.022f && zn > 0.04f) {
          sw_max_stern_dz_mm = std::max(sw_max_stern_dz_mm, dz_sw_mm);
        }
        if (yn > 1.20f && yn < 1.29f && axn > 0.095f && axn < 0.135f && zn > 0.04f) {
          sw_min_latcup_dx_mm = std::min(sw_min_latcup_dx_mm, dx_sw_rad_mm);
        }
        if (yn > 1.24f && yn < 1.35f && axn > 0.055f && axn < 0.125f && zn < -0.04f) {
          sw_max_scap_dz_mm = std::max(sw_max_scap_dz_mm, dz_sw_mm);
        }
        if (yn > 0.86f && yn < 0.95f && axn < 0.075f && zn > 0.04f) {
          sw_min_abd_dz_mm = std::min(sw_min_abd_dz_mm, dz_sw_mm);
        }
        if (yn > 0.79f && yn < 0.90f && axn > 0.035f && axn < 0.135f && zn < -0.06f) {
          sw_max_glute_dz_mm = std::max(sw_max_glute_dz_mm, dz_sw_mm);
        }
      }
      const auto sw_aud = bs::anatomy::audit_skin_anatomy(sk_swim, false);
      const auto sw_real = bs::anatomy::audit_anatomy_realism(sk_swim, bg);
      std::printf("[SWIMSUIT COMP] bareV=%zu panBreast=%.4fmm swim(breastDz=%.2fmm sternDz=+%.2fmm latDx=%.2fmm scapDz=+%.2fmm abdDz=%.2fmm gluteDz=+%.2fmm satV=%zu) skinAud=%d real=%.1f\n",
                  rep_none.skin_verts_deformed, pan_max_breast_mm, sw_min_breast_dz_mm,
                  sw_max_stern_dz_mm, sw_min_latcup_dx_mm, sw_max_scap_dz_mm, sw_min_abd_dz_mm,
                  sw_max_glute_dz_mm, rep_sw.sat_verts_deformed,
                  static_cast<int>(sw_aud.valid), sw_real.realism_score_0_100);

      expect(rep_none.valid && rep_none.skin_verts_deformed == 0u && rep_none.max_total_disp_mm == 0.0f,
             "Bare/nude Hannah must have exact 0.000 mm elastic garment compression");
      expect(rep_pan.valid && pan_max_breast_mm < 1e-4f,
             "Topless HannahWhitePanties must keep exact 0.0000 mm breast delta");
      expect(rep_sw.valid && rep_sw.non_finite_verts == 0u && rep_sw.sat_verts_deformed > 100u,
             "Swimsuit compression must be 100% finite and synchronized across Skin + SAT");
      expect(sw_min_breast_dz_mm <= -10.0f && sw_min_breast_dz_mm >= -20.0f,
             "Clothed one-piece swimsuit must compress anterior breast apex by -10..-20 mm relative to bare");
      expect(sw_max_stern_dz_mm >= 0.5f && sw_max_stern_dz_mm <= 6.0f,
             "Clothed one-piece swimsuit must gently bridge sternal valley (+0.5..+6.0 mm)");
      expect(sw_min_latcup_dx_mm <= -0.5f && sw_min_latcup_dx_mm >= -5.0f,
             "Clothed one-piece swimsuit must gently contain lateral breast cup inward (-0.5..-5.0 mm)");
      expect(sw_max_scap_dz_mm >= 3.0f && sw_max_scap_dz_mm <= 10.0f,
             "Clothed one-piece swimsuit must gently smooth posterior upper-outer scapulae (+3..+10 mm inward)");
      expect(sw_min_abd_dz_mm <= -2.5f && sw_min_abd_dz_mm >= -9.0f,
             "Clothed one-piece swimsuit must gently flatten lower abdominal panel (-2.5..-9.0 mm)");
      expect(sw_max_glute_dz_mm >= 1.5f && sw_max_glute_dz_mm <= 14.0f,
             "Clothed one-piece swimsuit must provide bounded gluteal compression (+1.5..+14.0 mm)");
      expect(sw_aud.valid, "Clothed swimsuit skin anatomy audit must stay valid");
      expect(sw_real.valid_realism, "Clothed swimsuit anatomy realism validator must PASS");
    }
  }

  // 4. 90-Year-Old Hannah Geriatric Ptosis & Gravity Equilibrium (0.000 mm on 22y; standing/seated/bent/overhead on 90y!)
  {
    // 4A. Strict 0.000 mm invariance on young 22y Hannah
    auto sk_young = build_hannah();
    const auto rep_y = bs::anatomy::apply_geriatric_gravity_ptosis_pose_deform(sk_young, bg);
    expect(!rep_y.applied && rep_y.ptosis_factor_01 == 0.0f && rep_y.breast_verts_deformed == 0u &&
               rep_y.batwing_verts_deformed == 0u,
           "Geriatric ptosis solver must be an exact 0.000 mm no-op for 22y young Hannah");

    // 4B. 90y Hannah standing, seated (breast-to-thigh contact!), leaning forward & arms raised
    auto gt90 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    gt90.age_years = 90.0;
    bs::BodyGenome bg90{};
    bs::apply_genotype_to_body_genome(bg90, gt90);
    const auto dim90 = bs::anatomy::derive_dimorphism_profile(bg90);
    const float hs90 = std::clamp(static_cast<float>(bg90.height_m) / 1.74f, 0.72f, 1.32f);

    auto sk90_base = has_ssm
                         ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg90, dim90, true, 0.0f)
                         : bs::anatomy::build_isolated_bone(bg90, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.4f);
    const auto pre_rig90 = bs::anatomy::extract_ct_skeleton_rig(sk90_base);
    bs::anatomy::assign_skeleton_joint_ids(sk90_base, pre_rig90);
    bs::anatomy::AdiposeFasciaOptions af90{};
    af90.view_mode = bs::anatomy::AdiposeFasciaViewMode::FullBody;
    (void)bs::anatomy::attach_adipose_fascia_to_skeleton(sk90_base, bg90, af90);
    bs::anatomy::SkinBuildOptions skopt90{};
    skopt90.view_mode = bs::anatomy::SkinViewMode::FullBody;
    (void)bs::anatomy::attach_skin_to_skeleton(sk90_base, bg90, gt90, skopt90);

    const auto real90_stand = bs::anatomy::audit_anatomy_realism(sk90_base, bg90);
    expect(real90_stand.valid_realism, "Unposed 90y Hannah must pass anatomy_realism_validator");

    const auto* t90_base = find_part(sk90_base, "Skin_IntegumentTorso");
    expect(t90_base != nullptr, "90y Skin_IntegumentTorso must exist");
    std::vector<size_t> b90_idx;
    if (t90_base) {
      const size_t nvt = t90_base->positions.size() / 3u;
      for (size_t i = 0u; i < nvt; ++i) {
        const float xn = t90_base->positions[i * 3u] / hs90;
        const float yn = t90_base->positions[i * 3u + 1u] / hs90;
        const float zn = t90_base->positions[i * 3u + 2u] / hs90;
        if (xn > 0.035f && xn < 0.135f && yn > 1.11f && yn < 1.31f && zn > 0.045f &&
            t90_base->vertex_joint_id.size() == nvt &&
            t90_base->vertex_joint_id[i] == static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax)) {
          b90_idx.push_back(i);
        }
      }
    }

    auto run_pose_90 = [&](const char* pose_name, float& out_bmin_y, float& out_hang_cm,
                           bs::anatomy::ProceduralSkeleton* out_sk = nullptr) {
      auto skp = sk90_base;
      const auto rig = bs::anatomy::extract_ct_skeleton_rig(skp);
      bs::anatomy::assign_skeleton_joint_ids(skp, rig);
      std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
      std::array<float, 3> pr{};
      const bool ok_pose = bs::physics::fill_named_body_pose(pose_name, pe, pr);
      expect(ok_pose, "Named geriatric 90y pose must resolve");
      (void)bs::physics::solve_body_self_collisions(rig, pe, pr);
      bs::physics::apply_posed_kinematics_to_skeleton(skp, rig, pe, pr, false, nullptr);
      bs::anatomy::SoftTissuePoseDeformOptions opt{};
      opt.outfit = bs::anatomy::CharacterOutfitPreset::None;
      const auto rep = bs::anatomy::apply_geriatric_gravity_ptosis_pose_deform(skp, bg90, opt);
      const auto* tp = find_part(skp, "Skin_IntegumentTorso");
      float ymin = 1e9f, ymax = -1e9f;
      if (tp) {
        for (size_t idx : b90_idx) {
          const float y = tp->positions[idx * 3u + 1u];
          ymin = std::min(ymin, y);
          ymax = std::max(ymax, y);
        }
      }
      out_bmin_y = ymin;
      out_hang_cm = (ymax > ymin) ? ((ymax - ymin) * 100.0f) : 0.0f;
      if (out_sk) *out_sk = std::move(skp);
      return rep;
    };

    float stand_ymin = 0.0f, stand_hang = 0.0f;
    float seat_ymin = 0.0f, seat_hang = 0.0f;
    float lean_ymin = 0.0f, lean_hang = 0.0f;
    float raise_ymin = 0.0f, raise_hang = 0.0f;
    bs::anatomy::ProceduralSkeleton sk90_stand, sk90_seat;

    const auto r_stand = run_pose_90("geriatric_90_standing_front", stand_ymin, stand_hang, &sk90_stand);
    const auto r_seat = run_pose_90("geriatric_90_seated", seat_ymin, seat_hang, &sk90_seat);
    const auto r_lean = run_pose_90("geriatric_90_leaning_forward", lean_ymin, lean_hang);
    const auto r_raise = run_pose_90("geriatric_90_arms_raised", raise_ymin, raise_hang);

    std::printf("[GERIATRIC 90Y] stand(hang=%.1fcm sep=%.1fmm bat=%.1fmm) seated(contact=%zu flat=%.1fmm hang=%.1fcm) "
                "lean(hang=%.1fcm sep=%.1fmm bat=%.1fmm) raised(lift=%.1fmm splay=%.1fmm bat=%.1fmm dY=+%.1fmm)\n",
                stand_hang, r_stand.max_chest_separation_mm, r_stand.max_batwing_drop_mm,
                r_seat.contact_verts_flattened, r_seat.max_contact_flatten_mm, seat_hang,
                lean_hang, r_lean.max_chest_separation_mm, r_lean.max_batwing_drop_mm,
                r_raise.max_arm_lift_mm, r_raise.max_lateral_splay_mm, r_raise.max_batwing_drop_mm,
                (raise_ymin - stand_ymin) * 1000.0f);

    expect(r_stand.applied && r_stand.non_finite_verts == 0u && stand_hang >= 18.0f &&
               r_stand.max_chest_separation_mm < 75.0f,
           "90y standing front must show realistic Grade-IV pendulous drape without excessive chest separation");
    expect(r_seat.applied && r_seat.non_finite_verts == 0u &&
               r_seat.contact_verts_flattened >= 40u && r_seat.max_contact_flatten_mm >= 5.0f,
           "90y seated breasts must physically contact and flatten onto the flexed upper thighs");
    expect(r_lean.applied && r_lean.non_finite_verts == 0u &&
               r_lean.max_chest_separation_mm >= 110.0f && r_lean.max_batwing_drop_mm >= 8.0f,
           "90y leaning forward must produce free vertical pendulum breast drop and triceps drape");
    expect(r_raise.applied && r_raise.non_finite_verts == 0u &&
               r_raise.max_arm_lift_mm >= 20.0f && r_raise.max_lateral_splay_mm >= 10.0f &&
               r_raise.max_batwing_drop_mm >= 18.0f && (raise_ymin - stand_ymin) * 1000.0f >= 45.0f,
           "90y arms raised must lift/splay breasts upward and produce 18+ mm triceps batwing hang");

    // 4C. Wave-6.5: 90y seamless ankle seam color, soft knee AO, non-inverted lower breast pole & NAC tip alignment
    {
      float h1 = 0.0f, o1 = 1.0f, m1 = 0.12f, hb1 = 0.22f, ph1 = 0.48f, s1 = 0.5f;
      float h4 = 0.0f, o4 = 1.0f, m4 = 0.12f, hb4 = 0.22f, ph4 = 0.48f, s4 = 0.5f;
      bs::render::geriatric_90y::apply_body_tile_90y(
          1, 0.05f, 0.8f, 0.1f, 0.08f, 0.11f, 0.02f, 1u, 90.0f, false, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 0.5f,
          h1, o1, m1, hb1, ph1, s1);
      bs::render::geriatric_90y::apply_body_tile_90y(
          4, 0.96f, 0.8f, 0.1f, 0.08f, 0.11f, 0.02f, 1u, 90.0f, false, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 0.5f,
          h4, o4, m4, hb4, ph4, s4);
      expect(std::fabs(m4 - m1) < 0.010f && std::fabs(hb4 - hb1) < 0.010f,
             "90y Tile-1 to Tile-4 ankle seam color must be continuous (|dMel|, |dHb| < 0.01)");

      // Verify 22y young skin shader has 0.0000 change from geriatric_90y
      float hy = 0.0f, oy = 1.0f, my = 0.12f, hby = 0.22f, phy = 0.48f, sy = 0.5f;
      bs::render::geriatric_90y::apply_body_tile_90y(
          4, 0.96f, 0.8f, 0.1f, 0.08f, 0.11f, 0.02f, 1u, 22.0f, false, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 0.5f,
          hy, oy, my, hby, phy, sy);
      expect(my == 0.12f && hby == 0.22f && hy == 0.0f,
             "90y procedural skin shader must be an exact 0.0000 no-op for 22y Hannah");

      // Verify standing knee AO has no dark horizontal knee shelf (ao_min >= 195)
      if (const auto* lmb = find_part(sk90_stand, "Skin_IntegumentLimbs"); lmb && !lmb->vertex_ao.empty()) {
        uint8_t knee_ao_min = 255u;
        const size_t nvl = lmb->positions.size() / 3u;
        for (size_t i = 0u; i < nvl; ++i) {
          const float xn = lmb->positions[i * 3u] / hs90;
          const float yn = lmb->positions[i * 3u + 1u] / hs90;
          const float zn = lmb->positions[i * 3u + 2u] / hs90;
          if (xn > 0.05f && xn < 0.13f && yn > 0.45f && yn < 0.52f && zn > 0.05f) {
            knee_ao_min = std::min(knee_ao_min, lmb->vertex_ao[i]);
          }
        }
        expect(knee_ao_min >= 195u, "90y standing anterior knee must have no harsh horizontal dark shelf (AO >= 195)");
      }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      auto measure_nac_L = [](const bs::anatomy::ProceduralBoneMesh& tor, float& oy, float& ony) -> bool {
        const size_t nv = tor.positions.size() / 3u;
        if (tor.vertex_uv.size() != nv * 2u) return false;
        double sy_a = 0.0, sny_a = 0.0; size_t c = 0u;
        for (size_t i = 0u; i < nv; ++i) {
          const float u = tor.vertex_uv[i * 2u], v = tor.vertex_uv[i * 2u + 1u];
          if (!bs::render::hannah_skin_detail::is_nac_uv(u, v)) continue;
          const float xm = ((u - bs::render::hannah_skin_detail::kNacUvCenterU) / bs::render::hannah_skin_detail::kNacUvHalf) *
                           bs::render::hannah_skin_detail::kNacPatchRadiusMm;
          const float ym = ((v - bs::render::hannah_skin_detail::kNacUvCenterV) / bs::render::hannah_skin_detail::kNacUvHalf) *
                           bs::render::hannah_skin_detail::kNacPatchRadiusMm;
          if (std::hypot(xm, ym) <= 5.0f && tor.positions[i * 3u] > 0.0f) {
            sy_a += tor.positions[i * 3u + 1u];
            if (tor.normals.size() == nv * 3u) sny_a += tor.normals[i * 3u + 1u];
            ++c;
          }
        }
        if (c == 0u) return false;
        oy = static_cast<float>(sy_a / static_cast<double>(c));
        ony = static_cast<float>(sny_a / static_cast<double>(c));
        return true;
      };

      // Young 22y Hannah NAC must remain on mid-chest apex
      const float hs22 = std::clamp(static_cast<float>(bg.height_m) / 1.74f, 0.72f, 1.32f);
      auto sk22_nac = build_hannah();
      float y22_nac = 0.0f, ny22_nac = 0.0f;
      for (auto& p : sk22_nac.parts) {
        if (p.name == "Skin_IntegumentTorso") {
          p.vertex_uv.assign((p.positions.size() / 3u) * 2u, 0.5f);
          bs::render::hannah_skin_detail::sculpt_female_nac_on_torso(sk22_nac, p, 22.0f, hs22, false);
          expect(measure_nac_L(p, y22_nac, ny22_nac), "22y Hannah NAC sculpt must produce valid UV island");
          expect(y22_nac > 1.15f * hs22 && std::fabs(ny22_nac) < 0.25f,
                 "22y Hannah NAC must stay centered on youthful anterior chest apex");
          break;
        }
      }

      // 90y standing & seated NAC (with Adipose_MammaryCooper stripped like studio renderers!) must sit on lower-anterior cap
      auto check_90y_nac = [&](bs::anatomy::ProceduralSkeleton& sk90_p, const char* label) {
        std::erase_if(sk90_p.parts, [](const bs::anatomy::ProceduralBoneMesh& p) { return p.name == "Adipose_MammaryCooper"; });
        for (auto& p : sk90_p.parts) {
          if (p.name != "Skin_IntegumentTorso") continue;
          const size_t nv = p.positions.size() / 3u;
          float min_yb = 1e9f, bot_ny = 0.0f;
          for (size_t i = 0u; i < nv; ++i) {
            float tw = 0.0f;
            if (p.vertex_joint_id.size() == nv) {
              const uint8_t ja = p.vertex_joint_id[i];
              const uint8_t jb = (p.vertex_joint_id_b.size() == nv) ? p.vertex_joint_id_b[i] : ja;
              const float wa = (p.vertex_joint_w_a.size() == nv) ? p.vertex_joint_w_a[i] : 1.0f;
              if (ja == 2u) tw += wa;
              if (jb != ja && jb == 2u) tw += (1.0f - wa);
            }
            if (tw < 0.35f) continue;
            const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
            if (x > 0.036f * hs90 && x < 0.160f * hs90 && z > 0.115f * hs90 && y < min_yb) {
              min_yb = y;
              bot_ny = (p.normals.size() == nv * 3u) ? p.normals[i * 3u + 1u] : -1.0f;
            }
          }
          p.vertex_uv.assign(nv * 2u, 0.5f);
          bs::render::hannah_skin_detail::sculpt_female_nac_on_torso(sk90_p, p, 90.0f, hs90, false);
          float y90_nac = 0.0f, ny90_nac = 0.0f;
          const bool ok = measure_nac_L(p, y90_nac, ny90_nac);
          const float above_mm = (y90_nac - min_yb) * 1000.0f;
          std::printf("[90Y NAC %-8s] min_yb=%.4fm y_nac=%.4fm (above=%+.1fmm) ny_nac=%+.3f bot_ny=%+.2f\n",
                      label, min_yb, y90_nac, above_mm, ny90_nac, bot_ny);
          expect(ok, "90y Hannah NAC sculpt must succeed on stripped torso");
          expect(bot_ny <= -0.50f, "90y hanging breast lower pole must have non-inverted downward normal");
          expect(above_mm >= 8.0f && above_mm <= 32.0f && ny90_nac < -0.04f && y90_nac < y22_nac - 0.14f,
                 "90y Hannah NAC must drop onto lower-anterior pendulous cap (8..32 mm above lowest pole, downward tilt)");
          break;
        }
      };
      check_90y_nac(sk90_stand, "standing");
      check_90y_nac(sk90_seat, "seated");
#endif
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Living Soft-Tissue Biomechanics checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
