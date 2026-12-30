// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase M1: Live Soft-Tissue Pose Biomechanics & Garment Contact Indentation Implementation.
 */
#include "anatomy/soft_tissue_pose_deform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "anatomy/geriatric_ptosis_physics.h"

namespace bs::anatomy {

namespace {

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

void recompute_smooth_normals(ProceduralBoneMesh& part) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 3u || part.indices.size() < 3u) return;
  part.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t ia = part.indices[t];
    const uint32_t ib = part.indices[t + 1u];
    const uint32_t ic = part.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const float ax = part.positions[ia * 3u], ay = part.positions[ia * 3u + 1u], az = part.positions[ia * 3u + 2u];
    const float e1x = part.positions[ib * 3u] - ax, e1y = part.positions[ib * 3u + 1u] - ay, e1z = part.positions[ib * 3u + 2u] - az;
    const float e2x = part.positions[ic * 3u] - ax, e2y = part.positions[ic * 3u + 1u] - ay, e2z = part.positions[ic * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += nx;
      part.normals[idx * 3u + 1u] += ny;
      part.normals[idx * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const float nx = part.normals[i * 3u], ny = part.normals[i * 3u + 1u], nz = part.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-8f) {
      part.normals[i * 3u] = nx / l;
      part.normals[i * 3u + 1u] = ny / l;
      part.normals[i * 3u + 2u] = nz / l;
    } else {
      part.normals[i * 3u] = 0.0f;
      part.normals[i * 3u + 1u] = 1.0f;
      part.normals[i * 3u + 2u] = 0.0f;
    }
  }
}

/// Evaluates a volume-conserving Mexican-hat strap compression profile:
/// inward indent at `|dy| < half_w`, gentle soft-tissue pillow rim immediately above & below strap!
inline float strap_indent_profile(float dy_m, float half_w_m) noexcept {
  const float u = dy_m / std::max(0.003f, half_w_m);
  const float u2 = u * u;
  const float core = std::exp(-u2 * 1.35f);
  const float rim = 0.34f * (std::exp(-std::pow((std::fabs(u) - 1.85f) / 0.72f, 2.0f)));
  return -core + rim;  // Negative = inward indent, positive = adjacent soft-tissue pillowing
}

bool outfit_has_waistband(CharacterOutfitPreset p) noexcept {
  return p != CharacterOutfitPreset::None &&
         p != CharacterOutfitPreset::AutoFromCharacter &&
         p != CharacterOutfitPreset::HannahWhiteSwimsuit &&
         p != CharacterOutfitPreset::HannahNavySwimsuit;
}

bool outfit_has_crew_socks(CharacterOutfitPreset p) noexcept {
  return p == CharacterOutfitPreset::KiraSkaterBlack ||
         p == CharacterOutfitPreset::KiraDenimHalter ||
         p == CharacterOutfitPreset::KiraCargoMiniSkirt;
}

bool outfit_has_ribcage_band(CharacterOutfitPreset p) noexcept {
  return p == CharacterOutfitPreset::KiraSupSwimBarefoot ||
         p == CharacterOutfitPreset::HannahAthleticLeggings ||
         p == CharacterOutfitPreset::HannahTrailRunner ||
         p == CharacterOutfitPreset::LinaClimberHarness;
}

}  // namespace

SoftTissuePoseDeformReport apply_soft_tissue_pose_deform(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissuePoseDeformOptions& opt) {
  SoftTissuePoseDeformReport rep{};

  // Measure live global vertical bounds of all skin parts for height-invariant anatomical landmarks
  float body_ymin = 1e9f, body_ymax = -1e9f;
  bool found_skin = false;
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Skin_", 0) != 0) continue;
    for (size_t i = 1u; i < p.positions.size(); i += 3u) {
      body_ymin = std::min(body_ymin, p.positions[i]);
      body_ymax = std::max(body_ymax, p.positions[i]);
      found_skin = true;
    }
  }
  const bool upright_for_garments = found_skin && (body_ymax - body_ymin) >= 0.8f;
  if (upright_for_garments) {
  const float H = body_ymax - body_ymin;
  const float fat_frac = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.08, 0.50));
  const float softness = std::clamp(fat_frac / 0.22f, 0.55f, 1.55f);

  const bool do_indent = opt.apply_garment_indentation && outfit_has_waistband(opt.outfit);
  const bool do_swim_elastic = opt.apply_garment_indentation &&
                               (opt.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
                                opt.outfit == CharacterOutfitPreset::HannahNavySwimsuit);
  const bool do_harness = (opt.outfit == CharacterOutfitPreset::LinaClimberHarness);
  const bool do_socks = outfit_has_crew_socks(opt.outfit);
  const bool do_rib = outfit_has_ribcage_band(opt.outfit);
  const bool do_scm = opt.apply_neck_scm_tension && (std::fabs(opt.head_yaw_deg) > 4.0f);

  // Anatomical fractional heights from plantar sole (`body_ymin`)
  const float y_waist = body_ymin + 0.578f * H;
  const float y_harness_leg = body_ymin + 0.462f * H;
  const float y_sock_cuff = body_ymin + 0.148f * H;
  const float y_rib_band = body_ymin + 0.698f * H;
  const float y_neck_bot = body_ymin + 0.812f * H;
  const float y_neck_top = body_ymin + 0.878f * H;

  for (auto& p : skel.parts) {
    const bool is_torso = (p.name == "Skin_IntegumentTorso" || p.name == "Skin_Torso");
    const bool is_limbs = (p.name == "Skin_IntegumentLimbs" || p.name == "Skin_Limbs" || p.name == "Skin_Extremities");
    const bool is_head  = (p.name == "Skin_HeadFace");
    if (!is_torso && !is_limbs && !is_head) continue;

    const size_t nv = p.positions.size() / 3u;
    if (nv < 3u || p.normals.size() != nv * 3u) continue;
    const bool has_ao = (p.vertex_ao.size() == nv);
    bool modified = false;

    for (size_t i = 0u; i < nv; ++i) {
      float& px = p.positions[i * 3u];
      float& py = p.positions[i * 3u + 1u];
      float& pz = p.positions[i * 3u + 2u];
      const float nx = p.normals[i * 3u];
      const float ny = p.normals[i * 3u + 1u];
      const float nz = p.normals[i * 3u + 2u];
      float dn = 0.0f;  // Outward displacement along surface normal (meters)
      float ao_drop = 0.0f;

      // 1. Garment Contact Indentation & Volume-Conserving Soft-Tissue Pillowing!
      if (do_indent && (is_torso || is_limbs)) {
        // Waistband compression (jeans, shorts, skirts, leggings, bikini bottoms, harness waist belt)
        const float dy_w = py - y_waist;
        if (std::fabs(dy_w) < 0.055f && std::fabs(px) < 0.24f) {
          const float amp = (do_harness ? 0.0044f : 0.0028f) * softness;
          const float prof = strap_indent_profile(dy_w, do_harness ? 0.017f : 0.012f);
          dn += prof * amp;
          if (prof < -0.35f) ao_drop = std::max(ao_drop, -prof * 18.0f);
        }

        // Climbing harness bilateral thigh leg loops (`LinaClimberHarness`)
        if (do_harness && std::fabs(py - y_harness_leg) < 0.050f && std::fabs(px) > 0.028f && std::fabs(px) < 0.23f) {
          const float prof = strap_indent_profile(py - y_harness_leg, 0.014f);
          dn += prof * (0.0036f * softness);
          if (prof < -0.35f) ao_drop = std::max(ao_drop, -prof * 22.0f);
        }

        // Athletic / bikini inframammary ribcage band compression (posterior + lateral)
        if (do_rib && std::fabs(py - y_rib_band) < 0.042f && pz < 0.075f && std::fabs(px) < 0.22f) {
          const float back_w = clamp01((0.075f - pz) / 0.06f);
          const float prof = strap_indent_profile(py - y_rib_band, 0.011f);
          dn += prof * (0.0023f * softness * back_w);
          if (prof < -0.35f) ao_drop = std::max(ao_drop, -prof * 14.0f * back_w);
        }

        // Ribbed crew-sock elastic top band on distal calf (`Kira` skater/skirt looks!)
        if (do_socks && std::fabs(py - y_sock_cuff) < 0.036f && std::fabs(px) > 0.025f && std::fabs(px) < 0.20f) {
          const float prof = strap_indent_profile(py - y_sock_cuff, 0.009f);
          dn += prof * (0.0018f * softness);
          if (prof < -0.35f) ao_drop = std::max(ao_drop, -prof * 14.0f);
        }
      }

      // 1B. Subtle Swimsuit Inguinal Elastic Leg-Opening & Shoulder-Strap Contact Indentation (`HannahWhiteSwimsuit`)!
      if (do_swim_elastic && (is_torso || is_limbs)) {
        const float hs = std::max(0.75f, H / 1.74f);
        const float yh_s = (py - body_ymin) / hs;
        const float axh_s = std::fabs(px) / hs;
        // Diagonal inguinal elastic leg-opening line (`front_body_swimsuit_2k.png` 1:1!)
        if (yh_s > 0.70f && yh_s < 0.96f && axh_s > 0.014f && axh_s < 0.175f && pz > -0.02f) {
          const float u_d = clamp01((axh_s - 0.014f) / (0.150f - 0.014f));
          const float y_leg = 0.720f + 0.196f * std::pow(u_d, 0.90f);
          const float d_perp = (yh_s - y_leg) * 0.74f * hs;
          if (std::fabs(d_perp) < 0.020f) {
            const float prof = strap_indent_profile(d_perp, 0.0055f);
            dn += prof * (0.00095f * softness);
            if (prof < -0.30f) ao_drop = std::max(ao_drop, -prof * 11.0f);
          }
        }
        // Gentle clavicular shoulder-strap contact impression (`|x| ~ 84..104 mm` on upper shoulder ridge)
        if (yh_s > 1.38f && yh_s < 1.49f && ny > 0.35f && axh_s > 0.072f && axh_s < 0.118f) {
          const float prof = strap_indent_profile((axh_s - 0.094f) * hs, 0.0095f);
          dn += prof * (0.00055f * softness);
          if (prof < -0.30f) ao_drop = std::max(ao_drop, -prof * 8.0f);
        }
      }

      // 2. Dynamic Contralateral Sternocleidomastoid (SCM) Tendon Tension & Supraclavicular Hollow!
      if (do_scm && (is_head || is_torso) && py >= y_neck_bot - 0.04f && py <= y_neck_top + 0.015f) {
        const float yaw_mag = clamp01((std::fabs(opt.head_yaw_deg) - 4.0f) / 24.0f);
        // Turning anatomical Left (+yaw) tautens anatomical Right (-X) SCM, and vice versa!
        const float side_sign = (opt.head_yaw_deg > 0.0f) ? -1.0f : 1.0f;
        const float t_neck = clamp01((py - y_neck_bot) / std::max(0.03f, y_neck_top - y_neck_bot));
        // Oblique anatomical course of SCM from mastoid process to sternoclavicular notch
        const float scm_x = side_sign * (0.011f + 0.049f * t_neck);
        const float scm_z = 0.042f - 0.056f * t_neck;
        const float d_cord = std::hypot(px - scm_x, pz - scm_z);
        const float ridge = std::exp(-std::pow(d_cord / 0.013f, 2.0f)) * std::sin(t_neck * 3.14159265f);
        // Adjacent supraclavicular hollow posterior to the taut SCM clavicular head
        const float hollow_d = std::hypot(px - side_sign * (0.042f + 0.020f * t_neck), pz - (0.012f - 0.030f * t_neck));
        const float hollow = std::exp(-std::pow(hollow_d / 0.018f, 2.0f)) * (1.0f - t_neck) * (1.0f - t_neck);
        // Freshly turned anterior cervical hollow & sternal notch under chin/jawline (eliminates static neck triangles!)
        const float t_clav = clamp01((py - (y_neck_bot - 0.028f)) / 0.055f);
        const float ant_notch = std::exp(-std::pow(px / 0.024f, 2.0f)) * std::exp(-std::pow((pz - 0.040f) / 0.024f, 2.0f)) *
                                std::sin(t_clav * 3.14159265f) * smoothstep01(-0.01f, 0.03f, pz);
        const float submental_hol = std::exp(-std::pow(px / 0.032f, 2.0f)) * std::exp(-std::pow((pz - 0.042f) / 0.028f, 2.0f)) *
                                    (1.0f - smoothstep01(y_neck_bot - 0.010f, y_neck_bot + 0.032f, py)) *
                                    smoothstep01(y_neck_bot - 0.036f, y_neck_bot - 0.014f, py) * (pz > 0.005f ? 1.0f : 0.0f);

        const float scm_disp = (0.0036f * ridge - 0.0022f * hollow - 0.0024f * ant_notch - 0.0018f * submental_hol) *
                               yaw_mag * (1.25f - 0.35f * clamp01(fat_frac * 2.0f));
        if (std::fabs(scm_disp) > 1e-5f) {
          dn += scm_disp;
          if (hollow > 0.25f || ant_notch > 0.25f || submental_hol > 0.25f) {
            ao_drop = std::max(ao_drop, std::max({hollow, ant_notch, submental_hol}) * yaw_mag * 26.0f);
          }
          ++rep.neck_scm_verts_sculpted;
          rep.max_scm_ridge_mm = std::max(rep.max_scm_ridge_mm, std::max(0.0f, scm_disp * 1000.0f));
        }
      }

      if (std::fabs(dn) > 1e-5f) {
        px += nx * dn;
        py += ny * dn;
        pz += nz * dn;
        if (has_ao && ao_drop > 0.5f) {
          const int cur = static_cast<int>(p.vertex_ao[i]);
          p.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur - static_cast<int>(ao_drop), 30, 255));
        }
        if (dn < -1e-4f) {
          ++rep.verts_indented;
          rep.max_indent_mm = std::max(rep.max_indent_mm, -dn * 1000.0f);
        }
        modified = true;
      }
    }

    if (modified) recompute_smooth_normals(p);
  }
  }  // end upright_for_garments

  // Live world-gravity geriatric pendulous breast pendulum, seated thigh/lap soft-body contact,
  // overhead arm-raise pectoral lift, supine lateral slide & triceps batwing drape.
  // Strictly 0.000 mm no-op for age_years <= 25.0 (runs across ALL orientations including supine!).
  if (genome.age_years > 25.0) {
    (void)apply_geriatric_gravity_ptosis_pose_deform(skel, genome, opt);
  }

  return rep;
}

}  // namespace bs::anatomy
