// SPDX-License-Identifier: AGPL-3.0-only
/** Torso strips, posing, containment audit, multi-body lineup and GPU mesh flattening. */

#include "studio_render_common.h"

#include "anatomy/soft_tissue_biomechanics.h"
#include "anatomy/volumetric_shell_adapter.h"
#include "physics/gymnastic_grip_ik.h"

namespace bs::studio_render_detail {

namespace {

inline float pose_clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float pose_smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : pose_clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::array<float, 3> pose_rot_axis(
    const std::array<float, 3>& p,
    const std::array<float, 3>& piv,
    const std::array<float, 3>& ax,
    float rad) noexcept {
  const float vx = p[0] - piv[0], vy = p[1] - piv[1], vz = p[2] - piv[2];
  const float c = std::cos(rad), s = std::sin(rad), om = 1.0f - c;
  const float d = vx * ax[0] + vy * ax[1] + vz * ax[2];
  const float cx = ax[1] * vz - ax[2] * vy;
  const float cy = ax[2] * vx - ax[0] * vz;
  const float cz = ax[0] * vy - ax[1] * vx;
  return {
      piv[0] + vx * c + cx * s + ax[0] * (d * om),
      piv[1] + vy * c + cy * s + ax[1] * (d * om),
      piv[2] + vz * c + cz * s + ax[2] * (d * om),
  };
}

// Calibrated natural relaxed standing posture for Hannah studio/swimsuit views (`neutral`, `standing`,
// `standing_relaxed`, `hannah_swimsuit_front`) layered cleanly atop `clean_slate_3d_body_frame`:
// removes outward wrist flare, softens elbows/shoulders beside outer thighs (0.00 mm hip/thigh clip),
// and applies a calm +1.8 deg Frankfort chin tuck matching `REF Side` & `REF Front`.
void apply_hannah_relaxed_standing_pose_refinement(
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount>& pe,
    std::array<float, 3>& pr) noexcept {
  pe = {};
  pr = {0.0f, 0.0f, 0.0f};
  pe[3]  = { 0.8f,  0.0f,  0.0f};  // Cervical calm level pitch
  pe[4]  = { 1.0f,  0.0f,  0.0f};  // Cranium gentle +1.8 deg total chin tuck matching REF Side
  pe[6]  = { 0.0f,  0.0f, -0.8f};  // Left shoulder soft gravitational drape
  pe[7]  = { 0.0f,  0.0f,  0.8f};  // Right shoulder mirror
  pe[8]  = { 1.2f, -1.2f, -0.6f};  // Left upper arm hanging softly close to torso (zero hip clip)
  pe[9]  = { 1.2f,  1.2f,  0.6f};  // Right upper arm mirror
  pe[10] = {-3.2f,  0.0f,  0.0f};  // Soft relaxed left elbow flexion
  pe[11] = {-3.2f,  0.0f,  0.0f};  // Soft relaxed right elbow flexion
  pe[12] = {-3.0f, -2.0f, -5.2f};  // Left wrist gentle palmar inward drape along outer thigh
  pe[13] = {-3.0f,  2.0f,  5.2f};  // Right wrist mirror
}

// Soft resting finger curl & ergonomic thumb tuck on `Skin_Hands` for Hannah standing studio/swimsuit poses:
// closes stiff front-view thumb/finger claw gaps without altering the wrist cuff weld or thigh clearance.
void relax_hannah_standing_hands_skin(
    bs::anatomy::ProceduralSkeleton& sk,
    const bs::BodyGenome& g) {
  const float h_scale = std::clamp(static_cast<float>(g.height_m) / 1.74f, 0.78f, 1.30f);
  for (auto& part : sk.parts) {
    if (part.name != "Skin_Hands") continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 32u) continue;
    const bool has_n = (part.normals.size() == nv * 3u);
    std::vector<float> orig_n = has_n ? part.normals : std::vector<float>{};
    std::vector<float> cuff_keep(nv, 1.0f);

    for (int side = 0; side < 2; ++side) {
      const float sgn = (side == 0) ? 1.0f : -1.0f;  // +1 Left (+X), -1 Right (-X)
      float wr_y = -1e9f, tip_y = 1e9f;
      size_t cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (part.positions[i * 3u] * sgn <= 0.05f) continue;
        const float y = part.positions[i * 3u + 1u];
        wr_y = std::max(wr_y, y);
        tip_y = std::min(tip_y, y);
        ++cnt;
      }
      if (cnt < 16u || (wr_y - tip_y) < 0.09f * h_scale) continue;
      const float h_len = wr_y - tip_y;

      float pz_min = 1e9f, pz_max = -1e9f;
      double px_sum = 0.0;
      size_t p_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        const float x = part.positions[i * 3u];
        if (x * sgn <= 0.05f) continue;
        const float dy = wr_y - part.positions[i * 3u + 1u];
        if (dy > 0.16f * h_len && dy < 0.44f * h_len) {
          const float z = part.positions[i * 3u + 2u];
          pz_min = std::min(pz_min, z);
          pz_max = std::max(pz_max, z);
          px_sum += static_cast<double>(x);
          ++p_cnt;
        }
      }
      if (p_cnt < 8u) continue;
      const float palm_z_mid = 0.5f * (pz_min + pz_max);
      const float palm_x_mid = static_cast<float>(px_sum / static_cast<double>(p_cnt));
      const float mcp_y = wr_y - 0.47f * h_len;
      const std::array<float, 3> curl_ax{0.0f, 0.0f, -sgn};
      const float z_fan = palm_z_mid - 0.006f * h_scale;

      for (size_t i = 0u; i < nv; ++i) {
        float x = part.positions[i * 3u];
        if (x * sgn <= 0.05f) continue;
        float y = part.positions[i * 3u + 1u];
        float z = part.positions[i * 3u + 2u];
        const float dy = wr_y - y;
        const float dz = z - palm_z_mid;

        // Lock wrist cuff vertices & cuff normals strictly (0.000 mm seam drift).
        cuff_keep[i] = 1.0f - pose_smoothstep01(0.012f * h_scale, 0.028f * h_scale, dy);
        if (dy <= 0.016f * h_scale) continue;

        // 1. Ergonomic thumb tuck toward radial side of index finger (closes wide C-claw & adds thigh clearance).
        const float w_thumb = pose_smoothstep01(0.020f * h_scale, 0.042f * h_scale, dz) *
                              pose_smoothstep01(0.18f * h_len, 0.34f * h_len, dy) *
                              (1.0f - pose_smoothstep01(0.70f * h_len, 0.86f * h_len, dy));
        if (w_thumb > 1e-4f) {
          const float u_th = pose_clamp01((dz - 0.018f * h_scale) / (0.055f * h_scale));
          x += sgn * (0.0045f * h_scale * w_thumb * (0.45f + 0.55f * u_th));
          z -= 0.0068f * h_scale * w_thumb * (0.40f + 0.60f * u_th);
        }

        // 2. Four fingers (digits 2..5): gentle de-splay & progressive physiological resting curl cascade.
        const float w_dig = pose_smoothstep01(0.42f * h_len, 0.56f * h_len, dy);
        const float w_not_thumb = 1.0f - pose_smoothstep01(0.026f * h_scale, 0.044f * h_scale, dz);
        const float wf = w_dig * w_not_thumb;
        if (wf > 1e-4f) {
          const float u_f = pose_clamp01((dy - 0.45f * h_len) / std::max(0.04f * h_scale, 0.55f * h_len));
          z += (z_fan - z) * (0.12f * u_f * wf);
          const float cascade = 0.82f + 0.34f * pose_clamp01((0.020f * h_scale - dz) / (0.075f * h_scale));
          const float curl_rad = (7.5f * kDeg2Rad) * cascade * std::pow(u_f, 1.30f) * wf;
          const std::array<float, 3> piv{palm_x_mid, mcp_y, z};
          const auto rp = pose_rot_axis({x, y, z}, piv, curl_ax, curl_rad);
          x = rp[0]; y = rp[1]; z = rp[2];
        }

        part.positions[i * 3u] = x;
        part.positions[i * 3u + 1u] = y;
        part.positions[i * 3u + 2u] = z;
      }
    }

    if (has_n && part.indices.size() >= 3u) {
      std::vector<float> nacc(nv * 3u, 0.0f);
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t ia = part.indices[t], ib = part.indices[t + 1u], ic = part.indices[t + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;
        const float ax = part.positions[ia * 3u], ay = part.positions[ia * 3u + 1u], az = part.positions[ia * 3u + 2u];
        const float ex = part.positions[ib * 3u] - ax, ey = part.positions[ib * 3u + 1u] - ay, ez = part.positions[ib * 3u + 2u] - az;
        const float fx = part.positions[ic * 3u] - ax, fy = part.positions[ic * 3u + 1u] - ay, fz = part.positions[ic * 3u + 2u] - az;
        const float nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
        for (uint32_t vi : {ia, ib, ic}) {
          nacc[vi * 3u] += nx; nacc[vi * 3u + 1u] += ny; nacc[vi * 3u + 2u] += nz;
        }
      }
      for (size_t i = 0u; i < nv; ++i) {
        float nx = nacc[i * 3u], ny = nacc[i * 3u + 1u], nz = nacc[i * 3u + 2u];
        const float l = std::sqrt(std::max(0.0f, nx * nx + ny * ny + nz * nz));
        if (l > 1e-8f) { nx /= l; ny /= l; nz /= l; }
        else { nx = orig_n[i * 3u]; ny = orig_n[i * 3u + 1u]; nz = orig_n[i * 3u + 2u]; }
        const float ck = cuff_keep[i];
        if (ck > 1e-4f) {
          nx = nx * (1.0f - ck) + orig_n[i * 3u] * ck;
          ny = ny * (1.0f - ck) + orig_n[i * 3u + 1u] * ck;
          nz = nz * (1.0f - ck) + orig_n[i * 3u + 2u] * ck;
          const float lb = std::sqrt(std::max(0.0f, nx * nx + ny * ny + nz * nz));
          if (lb > 1e-8f) { nx /= lb; ny /= lb; nz /= lb; }
        }
        part.normals[i * 3u] = nx; part.normals[i * 3u + 1u] = ny; part.normals[i * 3u + 2u] = nz;
      }
    }
  }
}

}  // namespace

void eval_post_torso(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& heart_only = ctx.opts.heart_only; auto& anterior_thorax_cutaway = ctx.opts.anterior_thorax_cutaway;
  auto& tongue_cutaway = ctx.opts.tongue_cutaway; auto& oral_only = ctx.opts.oral_only;

    if (oral_only) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name.rfind("Oral_", 0) != 0 && part.name != "Jaw" && part.name != "Hyoid" &&
               part.name != "UpperDentition16" && part.name != "LowerDentition16";
      });
      if (tongue_cutaway) {
        // Hemisect right half (`x < -0.001 m`) of Jaw, teeth & palate so sagittal lateral view exposes 100% of
        // M. genioglossus (on symphysis), M. hyoglossus (on Hyoid), all 4 intrinsic muscles, septum & palate rugae!
        for (auto& pt : sk.parts) {
          if (pt.name != "Jaw" && pt.name != "UpperDentition16" && pt.name != "LowerDentition16" &&
              pt.name != "Oral_PalateGingivaUvula") continue;
          std::vector<uint32_t> keep;
          keep.reserve(pt.indices.size() / 2u);
          for (size_t ti = 0; ti + 2u < pt.indices.size(); ti += 3u) {
            const uint32_t a = pt.indices[ti], b = pt.indices[ti + 1u], c = pt.indices[ti + 2u];
            const float xc = (pt.positions[a * 3u] + pt.positions[b * 3u] + pt.positions[c * 3u]) / 3.0f;
            if (xc >= -0.001f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          pt.indices.swap(keep);
        }
      }
    } else if (heart_only) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name.rfind("Organ_", 0) != 0 && part.name.rfind("Vascular_", 0) != 0 &&
               part.name.rfind("Nerves_", 0) != 0 && part.name.rfind("Lymph_", 0) != 0 &&
               part.name.rfind("Fascia_", 0) != 0 && part.name.rfind("Adipose_", 0) != 0;
      });
    } else if (anterior_thorax_cutaway) {
      std::erase_if(sk.parts, [](const bs::anatomy::ProceduralBoneMesh& part) {
        return part.name == "Sternum" || part.name == "CostalCartilages";
      });
      // Trim anterior half (z > +0.032 m) of Ribs 2-9 to open a surgical thoracic window onto the beating heart!
      for (auto& part : sk.parts) {
        if (part.name.rfind("Rib", 0) == 0 && part.name != "Rib1_L" && part.name != "Rib1_R" &&
            part.name != "Rib10_L" && part.name != "Rib10_R" && part.name != "Rib11_L" &&
            part.name != "Rib11_R" && part.name != "Rib12_L" && part.name != "Rib12_R") {
          std::vector<uint32_t> keep;
          keep.reserve(part.indices.size());
          for (size_t i = 0; i + 2u < part.indices.size(); i += 3u) {
            const uint32_t a = part.indices[i], b = part.indices[i + 1u], c = part.indices[i + 2u];
            const float zc = (part.positions[a * 3u + 2u] + part.positions[b * 3u + 2u] + part.positions[c * 3u + 2u]) / 3.0f;
            if (zc < 0.032f) {
              keep.push_back(a); keep.push_back(b); keep.push_back(c);
            }
          }
          part.indices.swap(keep);
        }
      }
    }
}

void eval_pose(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& pose_name = ctx.opts.pose_name; auto& vehicle_name = ctx.opts.vehicle_name;
  auto& pose_collision_guard = ctx.opts.pose_collision_guard;
  auto& drivesim_steer_deg = ctx.opts.drivesim_steer_deg; auto& drivesim_shift_01 = ctx.opts.drivesim_shift_01;
  auto& drivesim_brake_01 = ctx.opts.drivesim_brake_01; auto& drivesim_clutch_01 = ctx.opts.drivesim_clutch_01;
  auto& drivesim_throttle_01 = ctx.opts.drivesim_throttle_01; auto& drivesim_anim_t = ctx.opts.drivesim_anim_t;
  auto& drivesim_signal = ctx.opts.drivesim_signal; auto& drivesim_props = ctx.opts.drivesim_props;
  auto& g = ctx.g;

    if (!pose_name.empty()) {
      const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, rig);
      if (pose_name == "drivesim" || pose_name == "drivesim_steer" || pose_name == "drivesim_shift") {
        const auto vpreset = bs::physics::parse_vehicle_preset(vehicle_name);
        const bs::physics::CockpitSpec cock = bs::physics::make_vehicle_cockpit_preset(vpreset);
        bs::physics::DriveSimControlInputs inp =
            (drivesim_anim_t >= 0.0f) ? bs::physics::evaluate_drivesim_animation_inputs(vpreset, drivesim_anim_t)
                                      : bs::physics::DriveSimControlInputs{};
        if (drivesim_anim_t < 0.0f) {
          inp.steer_angle_deg = drivesim_steer_deg;
          inp.shifting_blend_01 = (pose_name == "drivesim_shift") ? std::max(drivesim_shift_01, 1.0f) : drivesim_shift_01;
          inp.gear = bs::physics::GearSelector::Gear5;
          inp.sequential_pull = (inp.shifting_blend_01 > 0.5f) ? 1 : 0;
          inp.turn_signal = drivesim_signal;
          inp.clutch_01 = (drivesim_clutch_01 > 0.01f) ? drivesim_clutch_01 : ((inp.shifting_blend_01 > 0.5f) ? 0.85f : 0.0f);
          inp.brake_01 = drivesim_brake_01;
          inp.throttle_01 = (inp.shifting_blend_01 > 0.5f || inp.brake_01 > 0.1f) ? 0.0f : drivesim_throttle_01;
        }
        const auto dp = bs::physics::solve_drivesim_cockpit_pose(rig, cock, inp, pose_collision_guard);
        std::printf("[bs_studio_render] DriveSim '%s' (%s): steer=%.0f deg, shift=%.2f, palm_err=(%.1f,%.1f)mm, xover=%d, pen=%.2fmm\n",
                    vehicle_name.c_str(), pose_name.c_str(), inp.steer_angle_deg, inp.shifting_blend_01,
                    dp.left_palm_grip_err_mm, dp.right_palm_grip_err_mm,
                    static_cast<int>(dp.hand_over_hand_crossover_active),
                    dp.collision_report.max_penetration_after_mm);
        bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, dp.joint_euler_deg, dp.root_rot_deg, false, &g);
        bs::physics::apply_drivesim_hand_articulation_to_skeleton(sk, rig, dp, 0.0f);
        if (drivesim_props) {
          sk.parts.push_back(bs::physics::build_drivesim_cockpit_props_mesh(rig, cock, inp, 0.0f));
        }
      } else {
        std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
        std::array<float, 3> pr{};
        if (bs::physics::fill_named_body_pose(pose_name, pe, pr)) {
          const bool is_hannah_standing =
              (ctx.gt_inst.preset_id == "hannah_moeller" && g.age_years < 50.0 &&
               (pose_name == "neutral" || pose_name == "standing" ||
                pose_name == "standing_relaxed" || pose_name == "hannah_swimsuit_front"));
          if (is_hannah_standing) {
            apply_hannah_relaxed_standing_pose_refinement(pe, pr);
          }
          const bool is_vertical_split =
              (pose_name == "hannah_vertical_split" || pose_name == "vertical_split");
          if (pose_collision_guard) {
            const auto crep = bs::physics::solve_body_self_collisions(rig, pe, pr);
            std::printf("[bs_studio_render] Pose '%s' collision guard: pen %.1f -> %.2f mm (resolved=%u, cranium=%d, thigh=%d)\n",
                        pose_name.c_str(), crep.max_penetration_before_mm, crep.max_penetration_after_mm,
                        crep.contacts_resolved, static_cast<int>(crep.deflected_off_cranium),
                        static_cast<int>(crep.deflected_off_thigh_knee));
          }
          bs::physics::VerticalSplitGripResult vsplit_grip{};
          if (is_vertical_split) {
            vsplit_grip = bs::physics::solve_hannah_vertical_split_ankle_grip_ik(sk, rig, pe, pr, &g);
            std::printf("[bs_studio_render] Vertical-Split 2-bone ankle grip IK: wrist_err=(%.2f,%.2f)mm palm_err=(%.2f,%.2f)mm elbow=(%.1f,%.1f)deg\n",
                        vsplit_grip.left_wrist_err_mm, vsplit_grip.right_wrist_err_mm,
                        vsplit_grip.left_palm_surface_err_mm, vsplit_grip.right_palm_surface_err_mm,
                        vsplit_grip.left_elbow_flex_deg, vsplit_grip.right_elbow_flex_deg);
          }
          // Phase M2: Living Soft-Tissue Biomechanics in canonical rest frame BEFORE LBS posing
          // (Cooper's ligament gravity equilibrium + pose-coupled muscle contraction & joint-crease compliance
          // synchronously across Skin + SAT so dermal clearance stays 100% invariant in extreme poses!)
          {
            bs::anatomy::SoftTissueBiomechanicsState st_bio{};
            if (pose_name == "vertical_split" || pose_name == "hannah_vertical_split") {
              st_bio.gravity_dir = {0.0f, 0.92f, 0.38f};  // Inverted forward-fold torso frame
            }
            st_bio.head_yaw_deg = pe[3][1] + pe[4][1];
            st_bio.head_pitch_deg = pe[3][0] + pe[4][0];
            st_bio.left_shoulder_elev_deg = std::hypot(pe[8][0], pe[8][2]);
            st_bio.right_shoulder_elev_deg = std::hypot(pe[9][0], pe[9][2]);
            st_bio.left_elbow_flex_deg = std::fabs(pe[10][0]);
            st_bio.right_elbow_flex_deg = std::fabs(pe[11][0]);
            st_bio.left_hip_flex_deg = std::fabs(pe[14][0]);
            st_bio.right_hip_flex_deg = std::fabs(pe[15][0]);
            st_bio.left_knee_flex_deg = std::fabs(pe[16][0]);
            st_bio.right_knee_flex_deg = std::fabs(pe[17][0]);
            st_bio.left_ankle_plantar_deg = std::fabs(pe[18][0]);
            st_bio.right_ankle_plantar_deg = std::fabs(pe[19][0]);
            st_bio.outfit = ctx.active_outfit;
            st_bio.enable_garment_contact = false;  // Handled post-pose by Phase M1 without double-indenting
            const auto bio_rep = bs::anatomy::apply_living_soft_tissue_biomechanics(sk, g, st_bio);
            if (bio_rep.skin_verts_deformed > 0u) {
              std::printf("[bs_studio_render] Phase M2 Living Soft-Tissue Biomechanics: skin=%zu sat=%zu grav=%.2fmm mus=%.2fmm\n",
                          bio_rep.skin_verts_deformed, bio_rep.sat_verts_deformed,
                          bio_rep.max_gravity_shift_mm, bio_rep.max_muscle_bulge_mm);
            }
          }
          if (is_hannah_standing) {
            relax_hannah_standing_hands_skin(sk, g);
          }
          if (is_vertical_split) {
            bs::physics::apply_hannah_vertical_split_pointe_skin(sk, g);
          }
          bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, pe, pr, true, &g);
          if (is_vertical_split && vsplit_grip.solved) {
            const auto wrep = bs::physics::apply_hannah_vertical_split_ankle_hand_wrap(sk, rig, vsplit_grip, &g);
            std::printf("[bs_studio_render] Vertical-Split DriveSim ankle wrap: palm=(%.2f,%.2f)mm tip=(%.2f,%.2f)mm pen=%.3fmm cuff=%.4fmm\n",
                        wrep.left_palm_to_ankle_mm, wrep.right_palm_to_ankle_mm,
                        wrep.left_fingertip_dist_mm, wrep.right_fingertip_dist_mm,
                        wrep.max_shin_penetration_mm, wrep.wrist_cuff_max_drift_mm);
          }
          // Phase M1: Soft-Tissue Garment Indentation + Contralateral Neck SCM Tendon Tension!
          bs::anatomy::SoftTissuePoseDeformOptions m1_opt{};
          m1_opt.outfit = ctx.active_outfit;
          m1_opt.head_yaw_deg = pe[3][1] + pe[4][1];
          m1_opt.head_pitch_deg = pe[3][0] + pe[4][0];
          const auto m1_rep = bs::anatomy::apply_soft_tissue_pose_deform(sk, g, m1_opt);
          if (m1_rep.verts_indented > 0u || m1_rep.neck_scm_verts_sculpted > 0u) {
            std::printf("[bs_studio_render] Phase M1 Soft-Tissue Pose Deform: indent=%zu (%.2fmm), scm=%zu (%.2fmm)\n",
                        m1_rep.verts_indented, m1_rep.max_indent_mm,
                        m1_rep.neck_scm_verts_sculpted, m1_rep.max_scm_ridge_mm);
          }
        }
      }
      // Phase C1: Post-Pose Live-Gravity Anisotropic XPBD Cloth Relaxation!
      // Runs AFTER skeletal LBS posing so coat hems hang vertically, bent elbows/knees buckle into
      // 3D accordion creases, trousers stack above posed boots, and outer layers clear inner layers!
      if (ctx.active_outfit != bs::anatomy::CharacterOutfitPreset::None) {
        bs::anatomy::ClothXpbdOptions live_copt{};
        live_copt.enable_xpbd_draping = true;
        live_copt.subdivide_cloth_4x = false;  // Already 4x Loop-subdivided prior to LBS posing
        live_copt.post_pose_live_mode = true;
        live_copt.substeps = 26;
        live_copt.constraint_iters = 2;
        live_copt.outfit = ctx.active_outfit;
        const auto lcrep = bs::anatomy::simulate_outfit_cloth_xpbd(sk, g, live_copt);
        if (lcrep.executed) {
          std::printf("[bs_studio_render] Phase C1 Live-Pose Cloth XPBD (%s): layers=%zu, disp=%.1f/%.1fmm, contacts=%zu, sc=%zu, plastic=%zu, pen=%.2fmm\n",
                      pose_name.c_str(), lcrep.layers_simulated,
                      lcrep.mean_displacement_mm, lcrep.max_displacement_mm,
                      lcrep.substrate_contacts_resolved, lcrep.self_collisions_resolved,
                      lcrep.plastic_creases_formed, lcrep.max_interlayer_penetration_after_mm);
        }
        // Phase C3: Finite Turned-Hem Thickness Bevel & 3D Stitched Tailoring Seams!
        bs::anatomy::ClothTailoringFinishOptions tf_opt{};
        tf_opt.outfit = ctx.active_outfit;
        (void)bs::anatomy::apply_cloth_tailoring_finish(sk, tf_opt);
        // Phase L&H-2: Pose-Locked Handheld Clipboard mounted directly against live posed palm centroids!
        bs::anatomy::attach_hero_handheld_clipboard_after_pose(
            sk, ctx.active_outfit, pose_name, static_cast<float>(g.height_m / 1.74));
      }
    } else if (ctx.active_outfit != bs::anatomy::CharacterOutfitPreset::None) {
      // Standing garment contact indentation (waistband, climbing harness, crew-sock cuffs & ribcage band!)
      bs::anatomy::SoftTissuePoseDeformOptions m1_opt{};
      m1_opt.outfit = ctx.active_outfit;
      m1_opt.apply_neck_scm_tension = false;
      (void)bs::anatomy::apply_soft_tissue_pose_deform(sk, g, m1_opt);
      // Phase C3: Finite Turned-Hem Thickness Bevel & 3D Stitched Tailoring Seams!
      bs::anatomy::ClothTailoringFinishOptions tf_opt{};
      tf_opt.outfit = ctx.active_outfit;
      (void)bs::anatomy::apply_cloth_tailoring_finish(sk, tf_opt);
    }
}

void eval_containment(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& sk) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& xray_mode = ctx.opts.xray_mode; auto& heart_only = ctx.opts.heart_only;
  auto& skin_mode = ctx.opts.skin_mode; auto& oral_only = ctx.opts.oral_only;
  auto& lacrimal_anatomy = ctx.opts.lacrimal_anatomy; auto& ear_anatomy = ctx.opts.ear_anatomy;
  auto& nasal_anatomy = ctx.opts.nasal_anatomy; auto& pose_name = ctx.opts.pose_name;
  auto& gt_inst = ctx.gt_inst; auto& opaque_living_skin_strip = ctx.opaque_living_skin_strip;
  auto& mouth_open_live_strip = ctx.mouth_open_live_strip;

    if (skin_mode == "full" && !xray_mode && !heart_only && !oral_only && !nasal_anatomy && !lacrimal_anatomy && !ear_anatomy) {
      // Phase M3 Volumetric Shell-to-Internal-Anatomy Adaptation: smoothly conforms internal SAT, fascia,
      // muscles, visceral organs, vessels & nerves INSIDE the finalized outer 3D skin shell (0.000 mm skin drift!)
      bs::anatomy::VolumetricShellAdaptOptions vs_opt{};
      vs_opt.allow_open_oral_aperture = mouth_open_live_strip;
      vs_opt.context_label = !gt_inst.preset_id.empty() ? std::string(gt_inst.preset_id) : ("Body_" + pose_name);
      const auto vs_rep = bs::anatomy::adapt_internal_anatomy_to_skin_shell(sk, ctx.g, vs_opt);
      if (vs_rep.total_verts_adapted > 0u || vs_rep.cavity_bones_warped > 0u || vs_rep.vascular_parts_retargeted > 0u) {
        std::printf("[bs_studio_render] Phase M3 Volumetric Internal Adapter: cavity(bones=%zu soft=%zu jDrift=%.2fmm) "
                    "shell(pokes=%zu->%zu sat=%zu mus=%zu org=%zu vas=%zu) "
                    "pack(org=%zu->%zu bone=%zu->%zu volRet=%.2f hila=%zu maxHilum=%.1fmm) skinDrift=%.4fmm\n",
                    vs_rep.cavity_bones_warped, vs_rep.cavity_soft_warped, vs_rep.cavity_max_joint_drift_mm,
                    vs_rep.pokes_before, vs_rep.pokes_after, vs_rep.sat_parts_adapted,
                    vs_rep.muscle_parts_adapted, vs_rep.viscera_parts_adapted,
                    vs_rep.vessel_nerve_parts_adapted, vs_rep.organ_contacts_before, vs_rep.organ_contacts_after,
                    vs_rep.organ_bone_contacts_before, vs_rep.organ_bone_contacts_after,
                    vs_rep.min_organ_volume_retention_01, vs_rep.vascular_parts_retargeted,
                    vs_rep.max_hilum_follow_mm, vs_rep.outer_skin_drift_mm);
      }
      // Always run the Anatomical Containment Engine BEFORE stripping internal layers so raw bone/muscle/organ
      // poke-throughs are never silently swept under the rug!
      bs::anatomy::ContainmentAuditOptions ca_opt{};
      ca_opt.allow_open_oral_aperture = mouth_open_live_strip;
      ca_opt.emit_console_warnings = true;
      ca_opt.max_console_lines = 8u;
      ca_opt.context_label = !gt_inst.preset_id.empty() ? std::string(gt_inst.preset_id) : ("Body_" + pose_name);
      (void)bs::anatomy::audit_skin_containment(sk, ca_opt);
    }
    if (!ctx.opts.anim_clip.empty()) {
      // Capture exact CT anatomical joint pivots & assign skinning weights BEFORE stripping internal bones!
      ctx.anim_rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, ctx.anim_rig);
      ctx.has_anim_rig = true;
      ctx.anim_genome = ctx.g;
    }
    if (opaque_living_skin_strip) {
      // Strip completely enclosed internal skeleton, muscles, ligaments, adipose pads & fascia behind opaque living skin
      // AFTER posed kinematics finished (preserves exact CT joint pivots while guaranteeing ZERO poke-through at 18-95y!).
      std::erase_if(sk.parts, [&](const bs::anatomy::ProceduralBoneMesh& p) {
        if (p.name.rfind("Skin_", 0) == 0 || p.name.rfind("Clothing_", 0) == 0 ||
            p.name.rfind("Gear_", 0) == 0 || p.name.rfind("Eyes_", 0) == 0 ||
            p.name.rfind("Hair_", 0) == 0 || p.name.rfind("Lacrimal_", 0) == 0 ||
            p.name.rfind("Auricle_", 0) == 0 || p.name.rfind("Nasal_", 0) == 0) {
          return false;
        }
        if (mouth_open_live_strip && (p.name.rfind("Oral_", 0) == 0 || p.name.rfind("Pharynx_", 0) == 0 ||
                                      p.name.rfind("Larynx_", 0) == 0 || p.name == "UpperDentition16" ||
                                      p.name == "LowerDentition16" || p.name == "PermanentDentition32")) {
          return false;
        }
        return true;
      });
    }
}

void append_skeleton_shifted(
    bs::anatomy::ProceduralSkeleton& skel,
    std::vector<std::array<float, 3>>& head_centers,
    const RenderOptions& opts,
    const bs::anatomy::ProceduralSkeleton& src,
    float dx,
    float dy) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& hide_part = opts.hide_part;

    std::array<float, 3> hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    bool found_h = false;
    auto is_hidden = [&](const std::string& nm) -> bool {
      if (hide_part.empty()) return false;
      size_t pos = 0;
      while (pos <= hide_part.size()) {
        size_t comma = hide_part.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? hide_part.substr(pos) : hide_part.substr(pos, comma - pos);
        if (!tok.empty() && tok == nm) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1u;
      }
      return false;
    };
    for (auto p : src.parts) {
      if (is_hidden(p.name)) continue;
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        p.positions[i] += dx;
        p.positions[i + 1u] += dy;
        if (p.name == "Head" || p.name == "Skin_HeadFace") {
          hmn[0] = std::min(hmn[0], p.positions[i]);     hmx[0] = std::max(hmx[0], p.positions[i]);
          hmn[1] = std::min(hmn[1], p.positions[i + 1]); hmx[1] = std::max(hmx[1], p.positions[i + 1]);
          hmn[2] = std::min(hmn[2], p.positions[i + 2]); hmx[2] = std::max(hmx[2], p.positions[i + 2]);
          found_h = true;
        }
      }
      skel.parts.push_back(std::move(p));
    }
    if (found_h) {
      head_centers.push_back({0.5f * (hmn[0] + hmx[0]), 0.5f * (hmn[1] + hmx[1]), 0.5f * (hmn[2] + hmx[2])});
    }
}

void build_lineup(
    EvalContext& ctx,
    bs::anatomy::ProceduralSkeleton& skel,
    std::vector<std::array<float, 3>>& head_centers) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& age_years = ctx.opts.age_years; auto& is_male = ctx.opts.is_male; auto& sbs_gap_m = ctx.opts.sbs_gap_m;
  auto& side_by_side = ctx.opts.side_by_side; auto& quartet_mode = ctx.opts.quartet_mode;

  if (quartet_mode) {
    // 4-figure side-by-side lineup: Female Full | Male Full | Female Skeleton+Organs | Male Skeleton+Organs
    auto skel_f = build_body(ctx, false, age_years, 1.74);
    auto skel_m = build_body(ctx, true, std::max(age_years, 25.0), 1.80);
    auto strip_muscles = [](bs::anatomy::ProceduralSkeleton s) {
      std::erase_if(s.parts, [](const bs::anatomy::ProceduralBoneMesh& p) {
        return p.name.rfind("Muscles_", 0) == 0;
      });
      return s;
    };
    auto skel_f_org = strip_muscles(skel_f);
    auto skel_m_org = strip_muscles(skel_m);
    auto bbox_x_y = [](const bs::anatomy::ProceduralSkeleton& s) {
      float mnx = 1e9f, mxx = -1e9f, mny = 1e9f;
      for (const auto& p : s.parts) {
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          mnx = std::min(mnx, p.positions[i]); mxx = std::max(mxx, p.positions[i]);
          mny = std::min(mny, p.positions[i + 1u]);
        }
      }
      return std::array<float, 3>{mnx, mxx, mny};
    };
    std::array<bs::anatomy::ProceduralSkeleton*, 4> lineup = {&skel_f, &skel_m, &skel_f_org, &skel_m_org};
    std::array<std::array<float, 3>, 4> bbs{};
    std::array<float, 4> dxs{};
    const float gap = std::max(0.08f, sbs_gap_m);
    float cur_x = 0.0f;
    for (size_t k = 0; k < 4u; ++k) {
      bbs[k] = bbox_x_y(*lineup[k]);
      dxs[k] = cur_x - bbs[k][0];
      cur_x += (bbs[k][1] - bbs[k][0]) + gap;
    }
    const float cx_all = 0.5f * ((bbs[0][0] + dxs[0]) + (bbs[3][1] + dxs[3]));
    for (size_t k = 0; k < 4u; ++k) {
      append_skeleton_shifted(skel, head_centers, ctx.opts, *lineup[k], dxs[k] - cx_all, -bbs[k][2]);
    }
  } else if (side_by_side) {
    auto skel_f = build_body(ctx, false, age_years, 1.74);
    auto skel_m = build_body(ctx, true, std::max(age_years, 25.0), 1.80);
    auto bbox_x_y = [](const bs::anatomy::ProceduralSkeleton& s) {
      float mnx = 1e9f, mxx = -1e9f, mny = 1e9f;
      for (const auto& p : s.parts) {
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          mnx = std::min(mnx, p.positions[i]); mxx = std::max(mxx, p.positions[i]);
          mny = std::min(mny, p.positions[i + 1u]);
        }
      }
      return std::array<float, 3>{mnx, mxx, mny};
    };
    const auto bf = bbox_x_y(skel_f);
    const auto bm = bbox_x_y(skel_m);
    // Place Female on left (-X) and Male on right (+X) standing closely side-by-side on the exact same floor (y=0)!
    const float dx_f = -bf[1] - 0.5f * sbs_gap_m;
    const float dx_m = -bm[0] + 0.5f * sbs_gap_m;
    const float cx_pair = 0.5f * ((bf[0] + dx_f) + (bm[1] + dx_m));
    append_skeleton_shifted(skel, head_centers, ctx.opts, skel_f, dx_f - cx_pair, -bf[2]);
    append_skeleton_shifted(skel, head_centers, ctx.opts, skel_m, dx_m - cx_pair, -bm[2]);
  } else {
    auto s_one = build_body(ctx, is_male, age_years, is_male ? 1.78 : 1.74);
    append_skeleton_shifted(skel, head_centers, ctx.opts, s_one, 0.0f, 0.0f);
  }
}

bool flatten_skeleton(
    const bs::anatomy::ProceduralSkeleton& skel,
    const std::vector<std::array<float, 3>>& head_centers,
    const RenderOptions& opts,
    MeshBuffers& mb) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& target_name = opts.target_name; auto& xray_mode = opts.xray_mode; auto& vpos = mb.vpos;
  auto& vnrm = mb.vnrm; auto& vmat = mb.vmat; auto& vao = mb.vao; auto& vfib = mb.vfib; auto& vuv = mb.vuv;
  auto& idxs = mb.idxs; auto& idxs_trans = mb.idxs_trans; auto& idxs_trans_occ = mb.idxs_trans_occ;
  auto& idxs_trans_tear = mb.idxs_trans_tear; auto& idxs_trans_cornea = mb.idxs_trans_cornea;
  auto& idxs_trans_lens = mb.idxs_trans_lens; auto& bmin = mb.bmin; auto& bmax = mb.bmax;
  auto& head_ctr = mb.head_ctr; auto& head_ctr2 = mb.head_ctr2; auto& num_heads = mb.num_heads;

  // Flatten vertex & index arrays, partitioning translucent optical shells (196/198/199/200) into Pass 2T!
  bmin = {1e9f, 1e9f, 1e9f}; bmax = {-1e9f, -1e9f, -1e9f};
  head_ctr = !head_centers.empty() ? head_centers[0] : std::array<float, 3>{0, 0, 0};
  head_ctr2 = (head_centers.size() >= 2u) ? head_centers[1] : head_ctr;
  num_heads = static_cast<int>(std::min<size_t>(head_centers.size(), 2u));

  for (const auto& p : skel.parts) {
    const uint32_t nv = static_cast<uint32_t>(p.positions.size() / 3u);
    if (nv == 0u || p.indices.empty()) continue;
    const uint32_t vbase = static_cast<uint32_t>(vpos.size() / 3u);
    const bool has_ao = (p.vertex_ao.size() == nv);
    const bool has_vm = (p.vertex_material.size() == nv);
    const bool has_fib = (p.vertex_fiber_oct.size() == nv * 2u);
    const bool has_uv = (p.vertex_uv.size() == nv * 2u);
    const uint8_t def_m = static_cast<uint8_t>(p.material);
    const bool skip_horiz_bb = (p.name == "Hair_Scalp" && skel.parts.size() > 1u);
    for (uint32_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      if (!skip_horiz_bb) {
        bmin[0] = std::min(bmin[0], x); bmax[0] = std::max(bmax[0], x);
        bmin[2] = std::min(bmin[2], z); bmax[2] = std::max(bmax[2], z);
      }
      bmin[1] = std::min(bmin[1], y); bmax[1] = std::max(bmax[1], y);
      vpos.push_back(x); vpos.push_back(y); vpos.push_back(z);
      vnrm.push_back(p.normals[i * 3u]); vnrm.push_back(p.normals[i * 3u + 1u]); vnrm.push_back(p.normals[i * 3u + 2u]);
      vmat.push_back(static_cast<float>(has_vm ? p.vertex_material[i] : def_m));
      vao.push_back(has_ao ? static_cast<float>(p.vertex_ao[i]) / 255.0f : 0.88f);
      vfib.push_back(has_fib ? (static_cast<float>(p.vertex_fiber_oct[i * 2u + 0u]) / 127.0f) : 0.0f);
      vfib.push_back(has_fib ? (static_cast<float>(p.vertex_fiber_oct[i * 2u + 1u]) / 127.0f) : 1.0f);
      vuv.push_back(has_uv ? p.vertex_uv[i * 2u + 0u] : 0.0f);
      vuv.push_back(has_uv ? p.vertex_uv[i * 2u + 1u] : 0.0f);
    }
    for (size_t ti = 0; ti + 2u < p.indices.size(); ti += 3u) {
      const uint32_t ia = p.indices[ti], ib = p.indices[ti + 1u], ic = p.indices[ti + 2u];
      const uint8_t tm = has_vm ? p.vertex_material[ia] : def_m;
      if (!xray_mode && (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome) ||
                         tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::GearOpticalLens))) {
        auto& dst = (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell)) ? idxs_trans_occ
                  : (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeTearMeniscus) ||
                     tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive) ||
                     tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) ? idxs_trans_tear
                  : (tm == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome)) ? idxs_trans_cornea
                  : idxs_trans_lens;
        dst.push_back(vbase + ia); dst.push_back(vbase + ib); dst.push_back(vbase + ic);
      } else {
        idxs.push_back(vbase + ia); idxs.push_back(vbase + ib); idxs.push_back(vbase + ic);
      }
    }
  }
  idxs_trans.reserve(idxs_trans_occ.size() + idxs_trans_tear.size() + idxs_trans_cornea.size() + idxs_trans_lens.size());
  // Strict inner-to-outer optical sorting: 1) Eyelid occlusion shadow, 2) Tear meniscus, 3) Outer cornea, 4) Eyeglass lens
  idxs_trans.insert(idxs_trans.end(), idxs_trans_occ.begin(), idxs_trans_occ.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_tear.begin(), idxs_trans_tear.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_cornea.begin(), idxs_trans_cornea.end());
  idxs_trans.insert(idxs_trans.end(), idxs_trans_lens.begin(), idxs_trans_lens.end());
  if (idxs.empty() && idxs_trans.empty()) {
    std::fprintf(stderr, "[bs_studio_render] No geometry to render for %s\n", target_name.c_str());
    return false;
  }
  return true;
}

}  // namespace bs::studio_render_detail
