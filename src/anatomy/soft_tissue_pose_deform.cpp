// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase M1: Live Soft-Tissue Pose Biomechanics & Garment Contact Indentation Implementation.
 */
#include "anatomy/soft_tissue_pose_deform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/geriatric_ptosis_physics.h"
#include "anatomy/hip_crease_deform.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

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

  // Measure live global vertical bounds AND torso/head uprightness so world-Y standing
  // garment indents never misalign on inverted (vertical_split), supine, prone, or lithotomy poses!
  float body_ymin = 1e9f, body_ymax = -1e9f;
  double y_pel_sum = 0.0, y_thx_sum = 0.0, y_hd_sum = 0.0;
  size_t pel_cnt = 0u, thx_cnt = 0u, hd_cnt = 0u;
  bool found_skin = false;
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Skin_", 0) != 0) continue;
    const size_t nv = p.positions.size() / 3u;
    const bool has_j = (p.vertex_joint_id.size() == nv);
    const bool is_hd_part = (p.name == "Skin_HeadFace");
    for (size_t i = 0u; i < nv; ++i) {
      const float py = p.positions[i * 3u + 1u];
      body_ymin = std::min(body_ymin, py);
      body_ymax = std::max(body_ymax, py);
      found_skin = true;
      if (is_hd_part) {
        y_hd_sum += py; ++hd_cnt;
      } else if (has_j) {
        const uint8_t j = p.vertex_joint_id[i];
        if (j == 0u) { y_pel_sum += py; ++pel_cnt; }
        else if (j == 2u) { y_thx_sum += py; ++thx_cnt; }
        else if (j == 4u) { y_hd_sum += py; ++hd_cnt; }
      }
    }
  }
  bool torso_upright = true;
  if (pel_cnt >= 16u && thx_cnt >= 16u) {
    const double y_pel = y_pel_sum / static_cast<double>(pel_cnt);
    const double y_thx = y_thx_sum / static_cast<double>(thx_cnt);
    if (y_thx < y_pel + 0.12) torso_upright = false;
    if (hd_cnt >= 16u) {
      const double y_hd = y_hd_sum / static_cast<double>(hd_cnt);
      if (y_hd < y_thx + 0.08) torso_upright = false;
    }
  }
  const bool upright_for_garments = found_skin && torso_upright && (body_ymax - body_ymin) >= 0.8f;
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

namespace {

struct P3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  P3 operator+(const P3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  P3 operator-(const P3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  P3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot_p3(const P3& a, const P3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline P3 cross_p3(const P3& a, const P3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len_p3(const P3& a) noexcept { return std::sqrt(std::max(0.0f, dot_p3(a, a))); }
inline P3 norm_p3(const P3& a) noexcept {
  const float l = len_p3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : P3{0.0f, 1.0f, 0.0f};
}

inline int64_t fair_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

inline uint64_t fair_edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

inline float rel_mat_rot_deg(const std::array<float, 16>& ma, const std::array<float, 16>& mb) noexcept {
  // Trace(Ra^T * Rb) where columns are (0..2), (4..6), (8..10)
  const float tr =
      (ma[0] * mb[0] + ma[1] * mb[1] + ma[2] * mb[2]) +
      (ma[4] * mb[4] + ma[5] * mb[5] + ma[6] * mb[6]) +
      (ma[8] * mb[8] + ma[9] * mb[9] + ma[10] * mb[10]);
  const float cs = std::clamp(0.5f * (tr - 1.0f), -1.0f, 1.0f);
  return std::acos(cs) * (180.0f / 3.14159265358979323846f);
}

std::vector<uint8_t> fair_open_boundary_mask(const ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  std::vector<uint8_t> open(nv, 0u);
  if (nv == 0u || m.indices.size() < 3u) return open;
  std::vector<uint64_t> edges;
  edges.reserve(m.indices.size());
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    edges.push_back(fair_edge_key(a, b));
    edges.push_back(fair_edge_key(b, c));
    edges.push_back(fair_edge_key(c, a));
  }
  std::sort(edges.begin(), edges.end());
  for (size_t e = 0u; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
      const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
      if (a < nv) open[a] = 1u;
      if (b < nv) open[b] = 1u;
    }
    e = e2;
  }
  return open;
}

float eval_hip_flex_deg(const std::array<float, 16>& m_pel, const std::array<float, 16>& m_th) noexcept {
  const P3 td = norm_p3({-m_th[4], -m_th[5], -m_th[6]});
  const float ty = m_pel[4] * td.x + m_pel[5] * td.y + m_pel[6] * td.z;
  const float tz = m_pel[8] * td.x + m_pel[9] * td.y + m_pel[10] * td.z;
  float r = std::atan2(std::max(0.0f, tz), -ty);
  if (ty > 0.0f && tz < 0.0f) r = 3.14159265f;
  return r * (180.0f / 3.14159265f);
}

P3 xform_p3_m(const std::array<float, 16>& m, float x, float y, float z) noexcept {
  return {m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
          m[2] * x + m[6] * y + m[10] * z + m[14]};
}

}  // namespace

/// Anatomical deep hip-flexion DQS-to-LBS hybrid chord blend (Kavan 2007 bulge suppression):
/// strict 0.000 mm no-op for hip flexion <= 45 deg; suppresses inferior crotch/inner-thigh DQS out-the-back
/// semicircle ballooning and flattens stretched posterior gluteus maximus tautly across the ischium identically
/// across Skin, Adipose, Muscles, and tight Clothing_BaseLayer!
std::array<float, 3> blend_deep_hip_flex_lbs(
    uint8_t ja, uint8_t jb, float wa, const std::array<float, 3>& p_rest, const std::array<float, 3>& wp_dqs,
    const std::array<float, 16>& ma, const std::array<float, 16>& mb, const SkeletonRig& rig) noexcept {
  const bool a_pel = (ja == 0u && (jb == 14u || jb == 15u));
  const bool b_pel = (jb == 0u && (ja == 14u || ja == 15u));
  if (!a_pel && !b_pel) return wp_dqs;
  const uint8_t j_th = a_pel ? jb : ja;
  const float w_pel = a_pel ? wa : (1.0f - wa);
  const auto& m_pel = a_pel ? ma : mb;
  const auto& m_th = a_pel ? mb : ma;
  const float flex01 = smoothstep01(45.0f, 145.0f, eval_hip_flex_deg(m_pel, m_th));
  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (flex01 < 1e-4f || y_span <= 0.6f) return wp_dqs;
  const float hs = std::clamp(y_span / 1.355f, 0.72f, 1.35f);
  const float dy = p_rest[1] - rig.joints[j_th].pivot[1], dz = p_rest[2] - rig.joints[j_th].pivot[2];
  const float post_g = smoothstep01(-0.015f * hs, -0.075f * hs, dz) * smoothstep01(-0.140f * hs, -0.050f * hs, dy);
  const float inf_sw = smoothstep01(-0.010f * hs, -0.095f * hs, dy) * (1.0f - 0.65f * post_g);
  const float ant_gr = smoothstep01(-0.010f * hs, 0.050f * hs, dz);
  const float alpha = flex01 * std::clamp(0.32f * post_g + 0.88f * std::max(inf_sw, 0.75f * ant_gr), 0.0f, 0.92f);
  if (alpha < 1e-4f) return wp_dqs;
  const P3 p_lbs = xform_p3_m(m_pel, p_rest[0], p_rest[1], p_rest[2]) * w_pel +
                   xform_p3_m(m_th, p_rest[0], p_rest[1], p_rest[2]) * (1.0f - w_pel);
  const float k1 = 1.0f - alpha;
  return {wp_dqs[0] * k1 + p_lbs.x * alpha, wp_dqs[1] * k1 + p_lbs.y * alpha, wp_dqs[2] * k1 + p_lbs.z * alpha};
}

/// Systemic pose-aware crease fairing, anti-self-fold unfolding & unified seam normal smoothing
/// across Muscles_HipThigh AND the welded exterior skin + synchronized subcutaneous adipose shell!
void apply_post_pose_joint_crease_fairing(
    ProceduralSkeleton& skel, const SkeletonRig& rig,
    const std::array<std::array<float, 3>, kRigJointCount>& e,
    const std::array<std::array<float, 16>, kRigJointCount>& jmats, float floor_shift_y) {
  const float max_hip_flex = std::max(std::fabs(e[14][0]), std::fabs(e[15][0]));
  if (max_hip_flex > 10.0f) {
    const float fair_w = std::clamp((max_hip_flex - 10.0f) / 70.0f, 0.0f, 1.0f) * 0.28f;
    for (auto& part : skel.parts) {
      if (part.name != "Muscles_HipThigh") continue;
      const size_t nv = part.positions.size() / 3u;
      if (nv == 0u || part.vertex_joint_id.size() != nv || part.vertex_joint_id_b.size() != nv ||
          part.vertex_joint_w_a.size() != nv) continue;
      std::vector<std::vector<uint32_t>> adj(nv);
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
        if (a < nv && b < nv && c < nv) {
          adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a);
          adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
        }
      }
      std::vector<float> next_pos = part.positions;
      bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const uint8_t ja = part.vertex_joint_id[i], jb = part.vertex_joint_id_b[i];
          const float wa = part.vertex_joint_w_a[i];
          if (!(((ja == 0u && (jb == 14u || jb == 15u)) || (jb == 0u && (ja == 14u || ja == 15u))) &&
                wa > 0.04f && wa < 0.96f) || adj[i].empty()) continue;
          const float env = 4.0f * wa * (1.0f - wa) * fair_w;
          double sx = 0.0, sy = 0.0, sz = 0.0, sw = 0.0;
          const double px = part.positions[i * 3u], py = part.positions[i * 3u + 1u], pz = part.positions[i * 3u + 2u];
          for (uint32_t nb : adj[i]) {
            const double dx = part.positions[nb * 3u] - px, dy = part.positions[nb * 3u + 1u] - py;
            const double dz = part.positions[nb * 3u + 2u] - pz;
            const double w = 1.0 / (std::sqrt(dx * dx + dy * dy + dz * dz) + 0.004);
            sx += part.positions[nb * 3u] * w; sy += part.positions[nb * 3u + 1u] * w;
            sz += part.positions[nb * 3u + 2u] * w; sw += w;
          }
          if (sw > 1e-6) {
            next_pos[i * 3u + 0u] = static_cast<float>(px + (sx / sw - px) * env);
            next_pos[i * 3u + 1u] = static_cast<float>(py + (sy / sw - py) * env);
            next_pos[i * 3u + 2u] = static_cast<float>(pz + (sz / sw - pz) * env);
          }
        }
      }, 256u);
      part.positions = std::move(next_pos);
    }
  }
  float pair_ang[kRigJointCount][kRigJointCount]{};
  float max_bend = 0.0f;
  for (uint32_t j = 1u; j < kRigJointCount; ++j)
    max_bend = std::max(max_bend, std::sqrt(e[j][0] * e[j][0] + e[j][1] * e[j][1] + e[j][2] * e[j][2]));
  for (uint32_t a = 0u; a < kRigJointCount; ++a)
    for (uint32_t b = a + 1u; b < kRigJointCount; ++b)
      pair_ang[a][b] = pair_ang[b][a] = rel_mat_rot_deg(jmats[a], jmats[b]);
  if (max_bend < 12.0f) return;

  ProceduralBoneMesh* skin_parts[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  ProceduralBoneMesh *sat_tor = nullptr, *sat_lmb = nullptr, *cloth_base = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") skin_parts[0] = &p;
    else if (p.name == "Skin_IntegumentLimbs") skin_parts[1] = &p;
    else if (p.name == "Skin_Hands") skin_parts[2] = &p;
    else if (p.name == "Skin_Feet") skin_parts[3] = &p;
    else if (p.name == "Skin_HeadFace") skin_parts[4] = &p;
    else if (p.name == "Adipose_TorsoSubcutaneous") sat_tor = &p;
    else if (p.name == "Adipose_LimbsGluteal") sat_lmb = &p;
    else if (p.name == "Clothing_BaseLayer") cloth_base = &p;
  }
  // Pose-general infragluteal / proximal-hamstring fullness preservation under deep hip flexion (> 55 deg):
  const float y_span_h = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (y_span_h > 0.6f) {
    const float hs_h = std::clamp(y_span_h / 1.355f, 0.72f, 1.35f);
    ProceduralBoneMesh* h_targets[5] = {skin_parts[0], skin_parts[1], sat_tor, sat_lmb, cloth_base};
    for (uint8_t j_th : {uint8_t{14u}, uint8_t{15u}}) {
      const float flex01 = smoothstep01(55.0f, 145.0f, eval_hip_flex_deg(jmats[0], jmats[j_th]));
      if (flex01 < 1e-3f) continue;
      const auto& m_th = jmats[j_th];
      const float sgn = (j_th == 14u) ? 1.0f : -1.0f;
      const uint8_t j_opp = (j_th == 14u) ? 15u : 14u;
      const auto& ph = rig.joints[j_th].pivot;
      P3 p_hip_w = xform_p3_m(jmats[0], ph[0], ph[1], ph[2]);
      p_hip_w.y -= floor_shift_y;
      const P3 th_dn = norm_p3({-m_th[4], -m_th[5], -m_th[6]});
      const P3 th_post = norm_p3({-m_th[8], -m_th[9], -m_th[10]});
      const P3 th_lat = norm_p3({m_th[0] * sgn, m_th[1] * sgn, m_th[2] * sgn});
      for (ProceduralBoneMesh* pm : h_targets) {
        if (!pm || pm->positions.empty()) continue;
        const size_t nv = pm->positions.size() / 3u;
        const bool hj = (pm->vertex_joint_id.size() == nv && pm->vertex_joint_id_b.size() == nv);
        for (size_t i = 0u; i < nv; ++i) {
          if (hj) {
            const uint8_t ja = pm->vertex_joint_id[i], jb = pm->vertex_joint_id_b[i];
            if ((ja >= 6u && ja <= 13u) || (ja == j_opp && jb == j_opp)) continue;
          }
          const P3 rel{pm->positions[i * 3u] - p_hip_w.x, pm->positions[i * 3u + 1u] - p_hip_w.y,
                       pm->positions[i * 3u + 2u] - p_hip_w.z};
          const float d_dn = dot_p3(rel, th_dn), d_post = dot_p3(rel, th_post);
          if (d_dn < -0.04f * hs_h || d_dn > 0.18f * hs_h || d_post < 0.010f * hs_h) continue;
          const float d_lat = dot_p3(rel, th_lat);
          const float s_env = smoothstep01(-0.075f * hs_h, -0.015f * hs_h, d_lat) *
                              (1.0f - smoothstep01(0.115f * hs_h, 0.175f * hs_h, d_lat));
          const float h_bnd = smoothstep01(-0.04f * hs_h, 0.03f * hs_h, d_dn) *
                              (1.0f - smoothstep01(0.10f * hs_h, 0.18f * hs_h, d_dn));
          const float t_h = clamp01((d_dn + 0.02f * hs_h) / (0.18f * hs_h));
          const float tgt = (0.088f * (1.0f - t_h) + 0.064f * t_h) * hs_h;
          const float push = std::max(0.0f, tgt - d_post) * (0.55f * h_bnd * smoothstep01(0.010f * hs_h, 0.045f * hs_h, d_post) * s_env * flex01);
          if (push > 1e-6f) {
            pm->positions[i * 3u] += th_post.x * push; pm->positions[i * 3u + 1u] += th_post.y * push; pm->positions[i * 3u + 2u] += th_post.z * push;
          }
        }
      }
    }
    (void)apply_inguinal_hip_flexion_crease_fairing(
        skin_parts[0], skin_parts[1], sat_tor, sat_lmb, cloth_base, rig, jmats, floor_shift_y);
    // Pose-general anterior-cervical platysma tautness under deep neck extension (> 55 deg; 0 mm in upright/normal poses!):
    const float ext_nk = smoothstep01(55.0f, 115.0f, -(e[3][0] + e[4][0]));
    if (ext_nk > 1e-3f && (skin_parts[0] || skin_parts[4])) {
      const auto &p3 = rig.joints[3].pivot, &p4 = rig.joints[4].pivot;
      P3 c7w = xform_p3_m(jmats[2], p3[0], p3[1], p3[2]); c7w.y -= floor_shift_y;
      P3 c1w = xform_p3_m(jmats[4], p4[0], p4[1], p4[2]); c1w.y -= floor_shift_y;
      const P3 ax = c1w - c7w; const float ax2 = std::max(1e-6f, dot_p3(ax, ax));
      const P3 nk_f = norm_p3({jmats[3][8], jmats[3][9], jmats[3][10]});
      for (ProceduralBoneMesh* pm : {skin_parts[0], skin_parts[4]}) {
        if (!pm || pm->positions.empty()) continue;
        const size_t nv = pm->positions.size() / 3u;
        if (pm->vertex_joint_id.size() != nv || pm->vertex_joint_id_b.size() != nv || pm->vertex_joint_w_a.size() != nv) continue;
        for (size_t i = 0u; i < nv; ++i) {
          const uint8_t ja = pm->vertex_joint_id[i], jb = pm->vertex_joint_id_b[i];
          const float wa = pm->vertex_joint_w_a[i];
          const float w4 = (ja == 4u) ? ((jb == 4u) ? 1.0f : wa) : ((jb == 4u) ? (1.0f - wa) : 0.0f);
          if (w4 > 0.94f || ja == 5u || jb == 5u || (ja != 3u && jb != 3u)) continue;
          const P3 vp{pm->positions[i * 3u], pm->positions[i * 3u + 1u], pm->positions[i * 3u + 2u]};
          const float t = dot_p3(vp - c7w, ax) / ax2;
          if (t < 0.05f || t > 0.96f) continue;
          const P3 rel = vp - (c7w + ax * t);
          const float df = dot_p3(rel, nk_f);
          if (df <= 0.020f * hs_h) continue;
          const float bell = smoothstep01(0.06f, 0.34f, t) * (1.0f - smoothstep01(0.54f, 0.88f, t));
          const float pull = std::min(0.011f * hs_h, std::max(0.0f, df - 0.044f * hs_h) * 0.36f) * bell * ext_nk * (1.0f - smoothstep01(0.40f, 0.84f, w4));
          if (pull > 1e-6f) { pm->positions[i*3u] -= nk_f.x * pull; pm->positions[i*3u+1u] -= nk_f.y * pull; pm->positions[i*3u+2u] -= nk_f.z * pull; }
        }
      }
    }
  }
  auto valid_skin = [](const ProceduralBoneMesh* m) noexcept -> bool {
    if (!m) return false;
    const size_t nv = m->positions.size() / 3u;
    return nv >= 64u && m->indices.size() >= 192u &&
           m->vertex_joint_id.size() == nv &&
           m->vertex_joint_id_b.size() == nv &&
           m->vertex_joint_w_a.size() == nv;
  };
  if (!valid_skin(skin_parts[0]) || !valid_skin(skin_parts[1])) return;
  for (size_t k = 2u; k < 5u; ++k) {
    if (!valid_skin(skin_parts[k])) skin_parts[k] = nullptr;
  }

  // 3. Weld Torso + Limbs + Hands + Feet + lower-neck HeadFace into ONE watertight posed graph!
  std::array<std::vector<uint32_t>, 5> v_to_node{};
  std::vector<P3> pos_init, pos_now, ref_nrm;
  std::vector<float> act;
  std::vector<uint8_t> locked;
  std::vector<uint8_t> node_part_mask;

  const auto open_tor = fair_open_boundary_mask(*skin_parts[0]);
  const auto open_lmb = fair_open_boundary_mask(*skin_parts[1]);

  const float cell_w = 0.0025f;
  const float inv_w = 1.0f / cell_w;
  std::unordered_map<int64_t, std::vector<uint32_t>> tor_bnd_hash;
  std::unordered_map<int64_t, std::vector<uint32_t>> lmb_bnd_hash;
  tor_bnd_hash.reserve(512u);
  lmb_bnd_hash.reserve(512u);

  auto eval_vert_act = [&](uint8_t ja, uint8_t jb, float wa, size_t pidx) noexcept -> float {
    if (ja >= kRigJointCount || jb >= kRigJointCount) return 0.0f;
    // Never fair facial features above neck or distal fingers/toes!
    if (pidx == 4u && (ja == 4u && jb == 4u)) return 0.0f;
    if (ja == jb || wa <= 0.01f || wa >= 0.99f) return 0.0f;
    float ang = pair_ang[ja][jb];
    // For spine transitions (1/2/3), use commanded thoracic/cervical bend directly
    if ((ja == 2u && jb == 3u) || (ja == 3u && jb == 2u)) {
      ang = std::max(ang, std::fabs(e[3][0]) + std::fabs(e[4][0]) * 0.6f + std::fabs(e[3][1]) + std::fabs(e[3][2]));
    } else if ((ja == 0u && jb == 1u) || (ja == 1u && jb == 0u)) {
      ang = std::max(ang, std::fabs(e[1][0]) + std::fabs(e[1][1]) + std::fabs(e[1][2]));
    }
    if (ang <= 14.0f) return 0.0f;
    const float a_mag = clamp01((ang - 14.0f) / 56.0f);
    return clamp01(a_mag * std::min(1.0f, 4.0f * wa * (1.0f - wa) * 1.40f));
  };

  auto add_node = [&](const P3& p, const P3& n, float a_v, uint8_t lock_v, uint8_t pbit) -> uint32_t {
    const uint32_t nid = static_cast<uint32_t>(pos_now.size());
    pos_init.push_back(p);
    pos_now.push_back(p);
    ref_nrm.push_back(n);
    act.push_back(a_v);
    locked.push_back(lock_v);
    node_part_mask.push_back(pbit);
    return nid;
  };

  // Part 0: Skin_IntegumentTorso
  {
    const auto& m = *skin_parts[0];
    const size_t nv = m.positions.size() / 3u;
    const bool hn = (m.normals.size() == nv * 3u);
    v_to_node[0].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const P3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
      const P3 n = hn ? norm_p3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : P3{0, 1, 0};
      const float av = eval_vert_act(m.vertex_joint_id[i], m.vertex_joint_id_b[i], m.vertex_joint_w_a[i], 0u);
      // Lock unwelded open boundaries initially; unlock once welded to Limbs!
      const uint32_t nid = add_node(p, n, av, open_tor[i] ? 1u : 0u, 1u);
      v_to_node[0][i] = nid;
      if (open_tor[i]) {
        const int ix = static_cast<int>(std::floor(p.x * inv_w));
        const int iy = static_cast<int>(std::floor(p.y * inv_w));
        const int iz = static_cast<int>(std::floor(p.z * inv_w));
        tor_bnd_hash[fair_cell_key(ix, iy, iz)].push_back(nid);
      }
    }
  }

  // Part 1: Skin_IntegumentLimbs (weld exact Torso<->Limbs seam within 1.5 mm!)
  {
    const auto& m = *skin_parts[1];
    const size_t nv = m.positions.size() / 3u;
    const bool hn = (m.normals.size() == nv * 3u);
    v_to_node[1].resize(nv);
    const float r2_tl = 0.0018f * 0.0018f;
    for (size_t i = 0u; i < nv; ++i) {
      const P3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
      const P3 n = hn ? norm_p3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : P3{0, 1, 0};
      const float av = eval_vert_act(m.vertex_joint_id[i], m.vertex_joint_id_b[i], m.vertex_joint_w_a[i], 1u);
      uint32_t merged = UINT32_MAX;
      if (open_lmb[i]) {
        const int cx = static_cast<int>(std::floor(p.x * inv_w));
        const int cy = static_cast<int>(std::floor(p.y * inv_w));
        const int cz = static_cast<int>(std::floor(p.z * inv_w));
        float best_d2 = r2_tl;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const auto it = tor_bnd_hash.find(fair_cell_key(cx + dx, cy + dy, cz + dz));
              if (it == tor_bnd_hash.end()) continue;
              for (uint32_t tn : it->second) {
                const P3 d = pos_now[tn] - p;
                const float d2 = dot_p3(d, d);
                if (d2 < best_d2) { best_d2 = d2; merged = tn; }
              }
            }
          }
        }
      }
      uint32_t nid = merged;
      if (nid == UINT32_MAX) {
        nid = add_node(p, n, av, open_lmb[i] ? 1u : 0u, 2u);
        if (open_lmb[i]) {
          const int ix = static_cast<int>(std::floor(p.x * inv_w));
          const int iy = static_cast<int>(std::floor(p.y * inv_w));
          const int iz = static_cast<int>(std::floor(p.z * inv_w));
          lmb_bnd_hash[fair_cell_key(ix, iy, iz)].push_back(nid);
        }
      } else {
        // Welded interior seam between Torso & Limbs: unlock and average normal/activity!
        locked[nid] = 0u;
        act[nid] = std::max(act[nid], av);
        ref_nrm[nid] = norm_p3(ref_nrm[nid] + n);
        node_part_mask[nid] |= 2u;
      }
      v_to_node[1][i] = nid;
    }
  }

  // Parts 2 & 3: Skin_Hands & Skin_Feet (weld cuff loops onto Limbs open wrist/ankle boundaries!)
  for (size_t pidx = 2u; pidx <= 3u; ++pidx) {
    if (!skin_parts[pidx]) continue;
    const auto& m = *skin_parts[pidx];
    const size_t nv = m.positions.size() / 3u;
    const bool hn = (m.normals.size() == nv * 3u);
    const auto open_m = fair_open_boundary_mask(m);
    v_to_node[pidx].resize(nv);
    const float r2_cuff = 0.0024f * 0.0024f;
    const uint8_t pbit = static_cast<uint8_t>(1u << pidx);
    for (size_t i = 0u; i < nv; ++i) {
      const P3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
      const P3 n = hn ? norm_p3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : P3{0, 1, 0};
      const uint8_t ja = m.vertex_joint_id[i], jb = m.vertex_joint_id_b[i];
      const float wa = m.vertex_joint_w_a[i];
      const float av = eval_vert_act(ja, jb, wa, pidx);
      // Lock distal fingers, toes, sole, and internal proximal overlap skirt free rims
      const bool distal_rigid = (pidx == 2u)
          ? ((ja == 12u || ja == 13u) && (jb == 12u || jb == 13u || wa > 0.96f))
          : ((ja == 18u || ja == 19u) && (jb == 18u || jb == 19u || wa > 0.96f));
      uint32_t merged = UINT32_MAX;
      if (!distal_rigid) {
        const int cx = static_cast<int>(std::floor(p.x * inv_w));
        const int cy = static_cast<int>(std::floor(p.y * inv_w));
        const int cz = static_cast<int>(std::floor(p.z * inv_w));
        float best_d2 = r2_cuff;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const auto it = lmb_bnd_hash.find(fair_cell_key(cx + dx, cy + dy, cz + dz));
              if (it == lmb_bnd_hash.end()) continue;
              for (uint32_t ln : it->second) {
                const P3 d = pos_now[ln] - p;
                const float d2 = dot_p3(d, d);
                if (d2 < best_d2) { best_d2 = d2; merged = ln; }
              }
            }
          }
        }
      }
      uint32_t nid = merged;
      if (nid == UINT32_MAX) {
        nid = add_node(p, n, av, (distal_rigid || open_m[i]) ? 1u : 0u, pbit);
      } else {
        locked[nid] = 0u;
        act[nid] = std::max(act[nid], av);
        ref_nrm[nid] = norm_p3(ref_nrm[nid] + n);
        node_part_mask[nid] |= pbit;
      }
      v_to_node[pidx][i] = nid;
    }
  }

  // Part 4: Skin_HeadFace (ONLY lower neck vertices participate; 100% of face/cranium locked!)
  if (skin_parts[4]) {
    const auto& m = *skin_parts[4];
    const size_t nv = m.positions.size() / 3u;
    const bool hn = (m.normals.size() == nv * 3u);
    const auto open_h = fair_open_boundary_mask(m);
    v_to_node[4].resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const P3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
      const P3 n = hn ? norm_p3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : P3{0, 1, 0};
      const uint8_t ja = m.vertex_joint_id[i], jb = m.vertex_joint_id_b[i];
      const float wa = m.vertex_joint_w_a[i];
      const float w4 = (ja == 4u) ? ((jb == 4u) ? 1.0f : wa) : ((jb == 4u) ? (1.0f - wa) : 0.0f);
      const bool is_face_rigid = (w4 > 0.96f) || ja == 5u || jb == 5u;
      const float av = is_face_rigid ? 0.0f : eval_vert_act(ja, jb, wa, 4u);
      v_to_node[4][i] = add_node(p, n, av, (is_face_rigid || open_h[i]) ? 1u : 0u, 16u);
    }
  }

  // 4. Build unified triangle list & 1-ring adjacency + edge-face pairs for fold detection
  const size_t nn = pos_now.size();
  std::vector<std::array<uint32_t, 3>> all_tris;
  all_tris.reserve(65536u);
  std::vector<uint64_t> all_edges;
  all_edges.reserve(196608u);
  for (size_t pidx = 0u; pidx < 5u; ++pidx) {
    if (!skin_parts[pidx]) continue;
    const auto& idx = skin_parts[pidx]->indices;
    const auto& map = v_to_node[pidx];
    const size_t nv = map.size();
    for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
      const uint32_t ia = idx[t], ib = idx[t + 1u], ic = idx[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t a = map[ia], b = map[ib], c = map[ic];
      if (a == b || b == c || c == a) continue;
      all_tris.push_back({a, b, c});
      all_edges.push_back(fair_edge_key(a, b));
      all_edges.push_back(fair_edge_key(b, c));
      all_edges.push_back(fair_edge_key(c, a));
    }
  }
  std::sort(all_edges.begin(), all_edges.end());
  all_edges.erase(std::unique(all_edges.begin(), all_edges.end()), all_edges.end());

  std::vector<uint32_t> deg(nn, 0u);
  for (uint64_t ek : all_edges) {
    ++deg[static_cast<uint32_t>(ek >> 32u)];
    ++deg[static_cast<uint32_t>(ek & 0xFFFFFFFFu)];
  }
  std::vector<uint32_t> row_off(nn + 1u, 0u);
  for (size_t i = 0u; i < nn; ++i) row_off[i + 1u] = row_off[i] + deg[i];
  std::vector<uint32_t> adj_flat(row_off[nn]);
  std::vector<uint32_t> cur = row_off;
  for (uint64_t ek : all_edges) {
    const uint32_t u = static_cast<uint32_t>(ek >> 32u);
    const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    adj_flat[cur[u]++] = v;
    adj_flat[cur[v]++] = u;
  }

  // Smoothly dilate joint activity 3 rings out so fairing fades C2-smoothly into rigid shafts!
  for (int r = 0; r < 3; ++r) {
    std::vector<float> nxt = act;
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u]) continue;
      float best = act[u];
      for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
        best = std::max(best, act[adj_flat[k]] * 0.72f);
      }
      nxt[u] = best;
    }
    act.swap(nxt);
  }

  bool any_active = false;
  for (size_t u = 0u; u < nn; ++u) {
    if (!locked[u] && act[u] > 0.01f) { any_active = true; break; }
  }
  if (!any_active) return;

  // Build edge->adjacent-triangle map for Stage 1 sharp-dihedral & self-fold detection
  struct TriEdgePair { uint32_t t0 = UINT32_MAX, t1 = UINT32_MAX, u = 0u, v = 0u; };
  std::unordered_map<uint64_t, TriEdgePair> ef_map;
  ef_map.reserve(all_edges.size());
  for (uint32_t ti = 0u; ti < static_cast<uint32_t>(all_tris.size()); ++ti) {
    const auto& tr = all_tris[ti];
    for (int e_i = 0; e_i < 3; ++e_i) {
      const uint32_t u = tr[static_cast<size_t>(e_i)];
      const uint32_t v = tr[static_cast<size_t>((e_i + 1) % 3)];
      auto& ep = ef_map[fair_edge_key(u, v)];
      if (ep.t0 == UINT32_MAX) { ep.t0 = ti; ep.u = u; ep.v = v; }
      else if (ep.t1 == UINT32_MAX) { ep.t1 = ti; }
    }
  }

  // Stage 1: Anti-Self-Fold Unfolding (5 passes strictly on folded/inverted concave crease patches!)
  std::vector<P3> tri_n(all_tris.size());
  std::vector<P3> vn_acc(nn);
  std::vector<float> fold_w(nn, 0.0f);
  for (int pass = 0; pass < 5; ++pass) {
    std::fill(vn_acc.begin(), vn_acc.end(), P3{0.0f, 0.0f, 0.0f});
    std::fill(fold_w.begin(), fold_w.end(), 0.0f);
    for (size_t ti = 0u; ti < all_tris.size(); ++ti) {
      const auto& tr = all_tris[ti];
      const P3 fn = cross_p3(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
      tri_n[ti] = norm_p3(fn);
      vn_acc[tr[0]] = vn_acc[tr[0]] + fn;
      vn_acc[tr[1]] = vn_acc[tr[1]] + fn;
      vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
    }
    bool any_fold = false;
    for (const auto& [ek, ep] : ef_map) {
      (void)ek;
      if (ep.t1 == UINT32_MAX) continue;
      const float d = dot_p3(tri_n[ep.t0], tri_n[ep.t1]);
      if (d < 0.25f) {
        const float fw = clamp01((0.25f - d) / 0.90f);
        if (!locked[ep.u] && act[ep.u] > 0.05f) { fold_w[ep.u] = std::max(fold_w[ep.u], fw); any_fold = true; }
        if (!locked[ep.v] && act[ep.v] > 0.05f) { fold_w[ep.v] = std::max(fold_w[ep.v], fw); any_fold = true; }
      }
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || act[u] <= 0.05f) continue;
      const P3 vn = norm_p3(vn_acc[u]);
      const float nd = dot_p3(vn, ref_nrm[u]);
      if (nd < 0.30f) {
        fold_w[u] = std::max(fold_w[u], clamp01((0.30f - nd) / 0.80f));
        any_fold = true;
      }
    }
    if (!any_fold) break;
    // 1-ring halo around folded vertices so unfolded creases blend cleanly
    std::vector<float> fw_dil = fold_w;
    for (size_t u = 0u; u < nn; ++u) {
      if (fold_w[u] <= 0.05f) continue;
      for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
        const uint32_t nb = adj_flat[k];
        if (!locked[nb] && act[nb] > 0.02f) fw_dil[nb] = std::max(fw_dil[nb], fold_w[u] * 0.55f);
      }
    }
    std::vector<P3> pos_nxt = pos_now;
    bs::parallel_for_range(0u, nn, [&](size_t vb, size_t ve) {
      for (size_t u = vb; u < ve; ++u) {
        if (locked[u] || fw_dil[u] <= 0.02f) continue;
        const uint32_t b = row_off[u], e_idx = row_off[u + 1u];
        if (b >= e_idx) continue;
        P3 avg{0.0f, 0.0f, 0.0f};
        float wsum = 0.0f;
        for (uint32_t k = b; k < e_idx; ++k) {
          const uint32_t nb = adj_flat[k];
          const float w = 1.0f / (len_p3(pos_now[nb] - pos_now[u]) + 0.004f);
          avg = avg + pos_now[nb] * w;
          wsum += w;
        }
        if (wsum > 1e-6f) {
          avg = avg * (1.0f / wsum);
          const float lam = 0.52f * fw_dil[u] * std::min(1.0f, act[u] * 1.35f);
          P3 p_u = pos_now[u] + (avg - pos_now[u]) * lam;
          if (fold_w[u] > 0.35f) {
            p_u = p_u + ref_nrm[u] * (0.0007f * fold_w[u] * act[u]);
          }
          pos_nxt[u] = p_u;
        }
      }
    }, 256u);
    pos_now.swap(pos_nxt);
  }

  // Stage 2: Volume-Preserving Chord-Weighted Taubin Crease Fairing (+0.46 / -0.44, 8 passes!)
  for (int it = 0; it < 8; ++it) {
    const float lam_base = ((it & 1) == 0) ? 0.46f : -0.44f;
    std::vector<P3> pos_nxt = pos_now;
    bs::parallel_for_range(0u, nn, [&](size_t vb, size_t ve) {
      for (size_t u = vb; u < ve; ++u) {
        if (locked[u] || act[u] <= 0.01f) continue;
        const uint32_t b = row_off[u], e_idx = row_off[u + 1u];
        if (b >= e_idx) continue;
        P3 avg{0.0f, 0.0f, 0.0f};
        float wsum = 0.0f;
        for (uint32_t k = b; k < e_idx; ++k) {
          const uint32_t nb = adj_flat[k];
          const float w = 1.0f / (len_p3(pos_now[nb] - pos_now[u]) + 0.004f);
          avg = avg + pos_now[nb] * w;
          wsum += w;
        }
        if (wsum > 1e-6f) {
          avg = avg * (1.0f / wsum);
          pos_nxt[u] = pos_now[u] + (avg - pos_now[u]) * (lam_base * act[u]);
        }
      }
    }, 256u);
    pos_now.swap(pos_nxt);
  }

  // Cap max total fairing displacement smoothly proportional to joint activity (never drifts off bone!)
  for (size_t u = 0u; u < nn; ++u) {
    if (locked[u]) { pos_now[u] = pos_init[u]; continue; }
    const P3 d = pos_now[u] - pos_init[u];
    const float dl = len_p3(d);
    const float cap = 0.016f * act[u];
    if (dl > cap && dl > 1e-7f) {
      pos_now[u] = pos_init[u] + d * (cap / dl);
    }
  }

  // Keep Skin_HeadFace lower neck collar locked 0.000 mm flush onto faired Skin_IntegumentTorso neck!
  if (skin_parts[4]) {
    std::vector<uint32_t> tor_moved;
    for (uint32_t nid : v_to_node[0]) {
      const P3 d = pos_now[nid] - pos_init[nid];
      if (dot_p3(d, d) > 1e-10f && act[nid] > 0.01f) tor_moved.push_back(nid);
    }
    if (!tor_moved.empty()) {
      const auto& hm = *skin_parts[4];
      const size_t hnv = v_to_node[4].size();
      for (size_t i = 0u; i < hnv; ++i) {
        const uint8_t ja = hm.vertex_joint_id[i], jb = hm.vertex_joint_id_b[i];
        const float wa = hm.vertex_joint_w_a[i];
        const float w4 = (ja == 4u) ? ((jb == 4u) ? 1.0f : wa) : ((jb == 4u) ? (1.0f - wa) : 0.0f);
        if (w4 > 0.85f || ja == 5u || jb == 5u) continue;
        const uint32_t nid = v_to_node[4][i];
        const P3& hp = pos_init[nid];
        float best_d2 = 0.018f * 0.018f;
        uint32_t best_tn = UINT32_MAX;
        for (uint32_t tn : tor_moved) {
          const P3 diff = pos_init[tn] - hp;
          const float d2 = dot_p3(diff, diff);
          if (d2 < best_d2) { best_d2 = d2; best_tn = tn; }
        }
        if (best_tn != UINT32_MAX) {
          const float w_f = (1.0f - smoothstep01(0.002f, 0.018f, std::sqrt(best_d2))) * (1.0f - w4);
          const P3 d_t = pos_now[best_tn] - pos_init[best_tn];
          pos_now[nid] = pos_init[nid] + (pos_now[nid] - pos_init[nid]) * (1.0f - w_f) + d_t * w_f;
          act[nid] = std::max(act[nid], w_f * 0.5f);
        }
      }
    }
  }

  // Stage 3: Recompute unified smooth area-weighted normals across the entire welded skin graph
  // (guarantees 0.0 deg normal discontinuity across Torso/Limbs, Limbs/Hands & Limbs/Feet seams!)
  std::fill(vn_acc.begin(), vn_acc.end(), P3{0.0f, 0.0f, 0.0f});
  for (const auto& tr : all_tris) {
    const P3 fn = cross_p3(pos_now[tr[1]] - pos_now[tr[0]], pos_now[tr[2]] - pos_now[tr[0]]);
    vn_acc[tr[0]] = vn_acc[tr[0]] + fn;
    vn_acc[tr[1]] = vn_acc[tr[1]] + fn;
    vn_acc[tr[2]] = vn_acc[tr[2]] + fn;
  }
  for (size_t u = 0u; u < nn; ++u) {
    vn_acc[u] = (dot_p3(vn_acc[u], vn_acc[u]) > 1e-12f) ? norm_p3(vn_acc[u]) : ref_nrm[u];
  }

  // Write faired positions & unified normals back to Skin_* AND transfer exact delta 1:1 to matching SAT!
  auto write_back = [&](size_t pidx, ProceduralBoneMesh* matching_sat) {
    ProceduralBoneMesh* m = skin_parts[pidx];
    if (!m) return;
    const auto& map = v_to_node[pidx];
    const size_t nv = map.size();
    const bool sync_sat = (matching_sat != nullptr && matching_sat->positions.size() == m->positions.size());
    const bool has_n = (m->normals.size() == nv * 3u);
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nid = map[i];
      const P3 d = pos_now[nid] - pos_init[nid];
      if (dot_p3(d, d) > 1e-12f) {
        m->positions[i * 3u + 0u] = pos_now[nid].x;
        m->positions[i * 3u + 1u] = pos_now[nid].y;
        m->positions[i * 3u + 2u] = pos_now[nid].z;
        if (sync_sat) {
          matching_sat->positions[i * 3u + 0u] += d.x;
          matching_sat->positions[i * 3u + 1u] += d.y;
          matching_sat->positions[i * 3u + 2u] += d.z;
        }
      }
      // Update normals on every active or seam-welded vertex (keep pristine facial normals on locked face!)
      const bool on_seam = ((node_part_mask[nid] & (node_part_mask[nid] - 1u)) != 0u);
      if (has_n && (act[nid] > 0.01f || on_seam)) {
        m->normals[i * 3u + 0u] = vn_acc[nid].x;
        m->normals[i * 3u + 1u] = vn_acc[nid].y;
        m->normals[i * 3u + 2u] = vn_acc[nid].z;
      }
    }
    if (sync_sat) recompute_smooth_normals(*matching_sat);
  };
  write_back(0u, sat_tor);
  write_back(1u, sat_lmb);
  write_back(2u, nullptr);
  write_back(3u, nullptr);
  write_back(4u, nullptr);
}

void apply_posed_hair_gravity_drape(
    ProceduralSkeleton& skel,
    const ProceduralBoneMesh& rest_scalp,
    const SkeletonRig& rig,
    const std::array<std::array<float, 16>, kRigJointCount>& joint_mats,
    float floor_shift_y) {
  ProceduralBoneMesh* live_scalp = nullptr;
  const ProceduralBoneMesh* live_head = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Hair_Scalp") live_scalp = &p;
    else if (p.name == "Skin_HeadFace" && !p.positions.empty()) live_head = &p;
  }
  if (!live_scalp) return;

  auto xpt_m = [floor_shift_y](const std::array<float, 16>& m, const P3& p) noexcept -> P3 {
    return {m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13] - floor_shift_y,
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
  };
  auto xdir_m = [](const std::array<float, 16>& m, const P3& d) noexcept -> P3 {
    return {m[0] * d.x + m[4] * d.y + m[8]  * d.z,
            m[1] * d.x + m[5] * d.y + m[9]  * d.z,
            m[2] * d.x + m[6] * d.y + m[10] * d.z};
  };

  const auto& m_thx = joint_mats[static_cast<size_t>(RigJointId::Thorax)];
  const auto& m_head = joint_mats[static_cast<size_t>(RigJointId::Cranium)];
  const P3 head_up = norm_p3(xdir_m(m_head, {0.0f, 1.0f, 0.0f}));
  const P3 head_fwd = norm_p3(xdir_m(m_head, {0.0f, 0.0f, 1.0f}));
  const P3 head_left = norm_p3(xdir_m(m_head, {1.0f, 0.0f, 0.0f}));
  const P3 thx_up = norm_p3(xdir_m(m_thx, {0.0f, 1.0f, 0.0f}));

  // Pose-general trigger: strict 0.000 mm no-op in upright/standing/squat/sitting poses!
  const float head_tilt_01 = smoothstep01(0.92f, 0.55f, head_up.y);
  const float torso_fold_01 = smoothstep01(0.35f, -0.20f, thx_up.y);
  const float drape_w = std::max(head_tilt_01, torso_fold_01);
  if (drape_w < 1e-3f) return;

  // Detect elastic ponytail tie center from rest GearLeather vertices on Hair_Scalp.
  const size_t nv_r = rest_scalp.positions.size() / 3u;
  if (nv_r < 16u || rest_scalp.vertex_material.size() != nv_r) return;
  const uint8_t kTieMat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  double tsx = 0.0, tsy = 0.0, tsz = 0.0;
  size_t tie_cnt = 0u;
  for (size_t i = 0u; i < nv_r; ++i) {
    if (rest_scalp.vertex_material[i] == kTieMat) {
      tsx += rest_scalp.positions[i * 3u];
      tsy += rest_scalp.positions[i * 3u + 1u];
      tsz += rest_scalp.positions[i * 3u + 2u];
      ++tie_cnt;
    }
  }
  if (tie_cnt < 16u) return;
  const P3 tie_rest{static_cast<float>(tsx / tie_cnt),
                    static_cast<float>(tsy / tie_cnt),
                    static_cast<float>(tsz / tie_cnt)};
  const P3 tie_w = xpt_m(m_head, tie_rest);

  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  const float hs = (y_span > 0.6f) ? std::clamp(y_span / 1.355f, 0.72f, 1.35f) : 1.0f;

  // Fit smooth live Head/Face/Ear ellipsoid & Neck capsule directly from posed Skin_HeadFace.
  const P3 p_c1_r{rig.joints[4].pivot[0], rig.joints[4].pivot[1], rig.joints[4].pivot[2]};
  const P3 p_c7_r{rig.joints[3].pivot[0], rig.joints[3].pivot[1], rig.joints[3].pivot[2]};
  const P3 p_c1_w = xpt_m(m_head, p_c1_r);
  const P3 p_c7_w = xpt_m(m_thx, p_c7_r);
  P3 head_c = xpt_m(m_head, {p_c1_r.x, p_c1_r.y + 0.092f * hs, p_c1_r.z + 0.015f * hs});
  float rx_h = 0.083f * hs, ry_h = 0.106f * hs, rz_h = 0.103f * hs;
  if (live_head) {
    float mn_l = 1e9f, mx_l = -1e9f, mn_u = 1e9f, mx_u = -1e9f, mn_f = 1e9f, mx_f = -1e9f;
    size_t hcnt = 0u;
    const size_t nhv = live_head->positions.size() / 3u;
    for (size_t i = 0u; i < nhv; ++i) {
      const P3 d{live_head->positions[i * 3u] - p_c1_w.x,
                 live_head->positions[i * 3u + 1u] - p_c1_w.y,
                 live_head->positions[i * 3u + 2u] - p_c1_w.z};
      const float lu = dot_p3(d, head_up);
      if (lu < -0.012f * hs) continue;
      const float ll = dot_p3(d, head_left);
      const float lf = dot_p3(d, head_fwd);
      mn_l = std::min(mn_l, ll); mx_l = std::max(mx_l, ll);
      mn_u = std::min(mn_u, lu); mx_u = std::max(mx_u, lu);
      mn_f = std::min(mn_f, lf); mx_f = std::max(mx_f, lf);
      ++hcnt;
    }
    if (hcnt >= 64u) {
      head_c = p_c1_w + head_left * (0.5f * (mn_l + mx_l)) +
               head_up * (0.5f * (mn_u + mx_u)) + head_fwd * (0.5f * (mn_f + mx_f));
      rx_h = std::clamp(0.49f * (mx_l - mn_l), 0.072f * hs, 0.088f * hs);
      ry_h = std::clamp(0.49f * (mx_u - mn_u), 0.092f * hs, 0.110f * hs);
      rz_h = std::clamp(0.48f * (mx_f - mn_f), 0.088f * hs, 0.106f * hs);
    }
  }

  auto push_head_neck = [&](P3 pt, float margin, float side_bias) noexcept -> P3 {
    const P3 rel = pt - head_c;
    const float ax = rx_h + margin, ay = ry_h + margin, az = rz_h + margin;
    float ql = dot_p3(rel, head_left) / ax;
    float qu = dot_p3(rel, head_up) / ay;
    float qf = dot_p3(rel, head_fwd) / az;
    const float qlen = std::sqrt(ql * ql + qu * qu + qf * qf);
    if (qlen < 1.0f) {
      if (qlen < 1e-5f) { ql = 1.0f; qu = 0.3f; qf = 0.3f; }
      ql += side_bias * (1.0f - qlen);
      const float inv = 1.0f / std::max(1e-6f, std::sqrt(ql * ql + qu * qu + qf * qf));
      pt = head_c + head_left * (ql * inv * ax) + head_up * (qu * inv * ay) + head_fwd * (qf * inv * az);
    }
    const P3 ab = p_c1_w - p_c7_w;
    const float ab2 = dot_p3(ab, ab);
    const float t = (ab2 > 1e-7f) ? clamp01(dot_p3(pt - p_c7_w, ab) / ab2) : 0.5f;
    const P3 c_nk = p_c7_w + ab * t;
    const P3 dn = pt - c_nk;
    const float dl = len_p3(dn);
    const float r_nk = 0.056f * hs + margin;
    if (dl < r_nk) {
      const P3 dir = (dl > 1e-6f) ? (dn * (1.0f / dl)) : head_left;
      pt = c_nk + dir * r_nk;
    }
    return pt;
  };

  auto is_ponytail_spine = [&](const P3& p_root, const P3& p_tip, float total_len) noexcept -> bool {
    const float d_root = len_p3(p_root - tie_rest);
    const float d_tip = len_p3(p_tip - tie_rest);
    return (d_root < 0.042f * hs) && (d_tip > d_root + 0.050f * hs) && (total_len >= 0.075f * hs);
  };

  // 1. Identify contiguous ponytail polylines in rest_scalp.hair_curves (exact O(N) scan).
  struct CurveTail { size_t seg_start = 0u, seg_count = 0u; };
  std::vector<CurveTail> tail_curves;
  const auto& r_curves = rest_scalp.hair_curves;
  const bool sync_curves = (!r_curves.empty() && live_scalp->hair_curves.size() == r_curves.size());
  if (sync_curves) {
    tail_curves.reserve(r_curves.size() / 16u);
    size_t s = 0u;
    while (s < r_curves.size()) {
      size_t e = s + 1u;
      while (e < r_curves.size()) {
        const auto& pr = r_curves[e - 1u];
        const auto& cu = r_curves[e];
        if (cu.mat_id != pr.mat_id) break;
        const P3 d{cu.p0[0] - pr.p1[0], cu.p0[1] - pr.p1[1], cu.p0[2] - pr.p1[2]};
        if (dot_p3(d, d) > 1e-8f) break;
        ++e;
      }
      const size_t sc = e - s;
      if (sc >= 3u) {
        float tot_l = 0.0f;
        for (size_t k = 0u; k < sc; ++k) {
          const auto& c = r_curves[s + k];
          tot_l += len_p3({c.p1[0] - c.p0[0], c.p1[1] - c.p0[1], c.p1[2] - c.p0[2]});
        }
        const P3 p0{r_curves[s].p0[0], r_curves[s].p0[1], r_curves[s].p0[2]};
        const P3 p1{r_curves[e - 1u].p1[0], r_curves[e - 1u].p1[1], r_curves[e - 1u].p1[2]};
        if (is_ponytail_spine(p0, p1, tot_l)) tail_curves.push_back({s, sc});
      }
      s = e;
    }
  }

  // 2. Identify ponytail 3-sided strand tubes in rest_scalp.positions/indices (for GLES 3.2 raster parity!).
  struct TubeTail { uint32_t v_base = 0u, ring_cnt = 0u, tip_idx = 0u; };
  std::vector<TubeTail> tail_tubes;
  const bool sync_tubes = (live_scalp->positions.size() == rest_scalp.positions.size() &&
                           rest_scalp.indices.size() >= 27u);
  if (sync_tubes) {
    const auto& idx = rest_scalp.indices;
    const size_t ni = idx.size();
    size_t ti = static_cast<size_t>(rest_scalp.hair_base_cap_tri_count) * 3u;
    while (ti + 26u < ni) {
      const uint32_t v0 = idx[ti];
      if (v0 + 6u < nv_r && idx[ti + 1u] == v0 + 3u && idx[ti + 2u] == v0 + 4u) {
        size_t rings = 1u;
        size_t tj = ti;
        while (tj + 17u < ni) {
          const uint32_t r0 = v0 + static_cast<uint32_t>((rings - 1u) * 3u);
          if (idx[tj] == r0 && idx[tj + 1u] == r0 + 3u && idx[tj + 2u] == r0 + 4u &&
              idx[tj + 15u] == r0 + 2u && idx[tj + 16u] == r0 + 3u && idx[tj + 17u] == r0) {
            ++rings;
            tj += 18u;
          } else {
            break;
          }
        }
        const uint32_t r_last = v0 + static_cast<uint32_t>((rings - 1u) * 3u);
        const uint32_t tip_v = r_last + 3u;
        if (rings >= 3u && tip_v < nv_r && tj + 8u < ni &&
            idx[tj] == r_last && idx[tj + 1u] == tip_v && idx[tj + 2u] == r_last + 1u) {
          if (rest_scalp.vertex_material[v0] != kTieMat) {
            auto ring_c = [&](size_t rk) noexcept -> P3 {
              if (rk >= rings) {
                return {rest_scalp.positions[tip_v * 3u], rest_scalp.positions[tip_v * 3u + 1u],
                        rest_scalp.positions[tip_v * 3u + 2u]};
              }
              const uint32_t rb = v0 + static_cast<uint32_t>(rk * 3u);
              return {(rest_scalp.positions[rb * 3u] + rest_scalp.positions[(rb + 1u) * 3u] +
                       rest_scalp.positions[(rb + 2u) * 3u]) * (1.0f / 3.0f),
                      (rest_scalp.positions[rb * 3u + 1u] + rest_scalp.positions[(rb + 1u) * 3u + 1u] +
                       rest_scalp.positions[(rb + 2u) * 3u + 1u]) * (1.0f / 3.0f),
                      (rest_scalp.positions[rb * 3u + 2u] + rest_scalp.positions[(rb + 1u) * 3u + 2u] +
                       rest_scalp.positions[(rb + 2u) * 3u + 2u]) * (1.0f / 3.0f)};
            };
            const P3 pr0 = ring_c(0u);
            const P3 pr_tip = ring_c(rings);
            float tot_l = 0.0f;
            P3 prev = pr0;
            for (size_t rk = 1u; rk <= rings; ++rk) {
              const P3 cur = ring_c(rk);
              tot_l += len_p3(cur - prev);
              prev = cur;
            }
            if (is_ponytail_spine(pr0, pr_tip, tot_l)) {
              tail_tubes.push_back({v0, static_cast<uint32_t>(rings), tip_v});
            }
          }
          ti = tj + 9u;
          continue;
        }
      }
      ti += 3u;
    }
  }
  if (tail_curves.empty() && tail_tubes.empty()) return;

  // 3. Build mean rest ponytail centerline C_rest[0..K] and Bishop frame (Tr, Nr, Br).
  constexpr size_t kK = 18u;
  std::array<P3, kK + 1u> c_rest{};
  std::array<double, kK + 1u> c_cnt{};
  auto accum_spine = [&](const std::vector<P3>& sp) {
    if (sp.size() < 2u) return;
    const size_t nm1 = sp.size() - 1u;
    for (size_t k = 0u; k <= kK; ++k) {
      const float fk = (static_cast<float>(k) / static_cast<float>(kK)) * static_cast<float>(nm1);
      const size_t i0 = std::min<size_t>(nm1 - 1u, static_cast<size_t>(fk));
      const float fr = clamp01(fk - static_cast<float>(i0));
      const P3 pt = sp[i0] * (1.0f - fr) + sp[i0 + 1u] * fr;
      c_rest[k] = c_rest[k] + pt;
      c_cnt[k] += 1.0;
    }
  };
  {
    std::vector<P3> tmp;
    if (!tail_curves.empty()) {
      const size_t stride = std::max<size_t>(1u, tail_curves.size() / 512u);
      for (size_t i = 0u; i < tail_curves.size(); i += stride) {
        const auto& tc = tail_curves[i];
        tmp.resize(tc.seg_count + 1u);
        tmp[0] = {r_curves[tc.seg_start].p0[0], r_curves[tc.seg_start].p0[1], r_curves[tc.seg_start].p0[2]};
        for (size_t k = 0u; k < tc.seg_count; ++k) {
          const auto& c = r_curves[tc.seg_start + k];
          tmp[k + 1u] = {c.p1[0], c.p1[1], c.p1[2]};
        }
        accum_spine(tmp);
      }
    } else {
      for (const auto& tt : tail_tubes) {
        tmp.resize(static_cast<size_t>(tt.ring_cnt) + 1u);
        for (size_t rk = 0u; rk < tt.ring_cnt; ++rk) {
          const uint32_t rb = tt.v_base + static_cast<uint32_t>(rk * 3u);
          tmp[rk] = {(rest_scalp.positions[rb * 3u] + rest_scalp.positions[(rb + 1u) * 3u] +
                      rest_scalp.positions[(rb + 2u) * 3u]) * (1.0f / 3.0f),
                     (rest_scalp.positions[rb * 3u + 1u] + rest_scalp.positions[(rb + 1u) * 3u + 1u] +
                      rest_scalp.positions[(rb + 2u) * 3u + 1u]) * (1.0f / 3.0f),
                     (rest_scalp.positions[rb * 3u + 2u] + rest_scalp.positions[(rb + 1u) * 3u + 2u] +
                      rest_scalp.positions[(rb + 2u) * 3u + 2u]) * (1.0f / 3.0f)};
        }
        tmp[tt.ring_cnt] = {rest_scalp.positions[tt.tip_idx * 3u],
                            rest_scalp.positions[tt.tip_idx * 3u + 1u],
                            rest_scalp.positions[tt.tip_idx * 3u + 2u]};
        accum_spine(tmp);
      }
    }
  }
  for (size_t k = 0u; k <= kK; ++k) {
    if (c_cnt[k] > 0.5) c_rest[k] = c_rest[k] * static_cast<float>(1.0 / c_cnt[k]);
  }
  std::array<float, kK + 1u> s_rest{};
  for (size_t k = 1u; k <= kK; ++k) {
    s_rest[k] = s_rest[k - 1u] + std::max(1e-4f, len_p3(c_rest[k] - c_rest[k - 1u]));
  }
  const float l_max = std::max(0.05f, s_rest[kK]);

  auto build_bishop = [](const std::array<P3, kK + 1u>& c, const P3& align_n0,
                         std::array<P3, kK + 1u>& t_out,
                         std::array<P3, kK + 1u>& n_out,
                         std::array<P3, kK + 1u>& b_out) {
    for (size_t k = 0u; k <= kK; ++k) {
      const P3 d = (k == 0u) ? (c[1] - c[0]) : ((k == kK) ? (c[kK] - c[kK - 1u]) : (c[k + 1u] - c[k - 1u]));
      t_out[k] = norm_p3(d);
    }
    P3 n0 = align_n0 - t_out[0] * dot_p3(align_n0, t_out[0]);
    if (len_p3(n0) < 1e-4f) {
      const P3 ref = (std::fabs(t_out[0].x) < 0.85f) ? P3{1.0f, 0.0f, 0.0f} : P3{0.0f, 0.0f, 1.0f};
      n0 = ref - t_out[0] * dot_p3(ref, t_out[0]);
    }
    n_out[0] = norm_p3(n0);
    b_out[0] = norm_p3(cross_p3(t_out[0], n_out[0]));
    for (size_t k = 1u; k <= kK; ++k) {
      const P3 np = n_out[k - 1u] - t_out[k] * dot_p3(n_out[k - 1u], t_out[k]);
      n_out[k] = (len_p3(np) > 1e-5f) ? norm_p3(np) : n_out[k - 1u];
      b_out[k] = norm_p3(cross_p3(t_out[k], n_out[k]));
    }
  };
  std::array<P3, kK + 1u> t_r{}, n_r{}, b_r{};
  build_bishop(c_rest, {1.0f, 0.0f, 0.0f}, t_r, n_r, b_r);

  // 4. Integrate gravity-draped live centerline(s) cleanly over crown & past cheeks/jaw (symmetric bilateral
  //    cascade in deep forward folds so the golden ponytail visibly flows out of the elastic in BOTH profiles!).
  const P3 tie_out = norm_p3(tie_w - head_c);
  const P3 p_thx_w = xpt_m(m_thx, {rig.joints[2].pivot[0], rig.joints[2].pivot[1], rig.joints[2].pivot[2]});
  const P3 back_h{p_thx_w.x - head_c.x, 0.0f, p_thx_w.z - head_c.z};
  const P3 away_back = (len_p3(back_h) > 0.04f) ? norm_p3(back_h * -1.0f) : norm_p3({head_fwd.x, 0.0f, head_fwd.z});
  const P3 g_down{0.0f, -1.0f, 0.0f};
  P3 g_tang = g_down - tie_out * dot_p3(g_down, tie_out);
  g_tang = (len_p3(g_tang) > 1e-4f) ? norm_p3(g_tang) : away_back;

  const bool split_bilateral = (torso_fold_01 > 0.35f);
  const float side_bias_mag = 0.16f + 0.20f * torso_fold_01;
  struct LiveCenter { std::array<P3, kK + 1u> c{}, t{}, n{}, b{}; float sb = 0.0f; };
  auto build_live_center = [&](float sgn) -> LiveCenter {
    LiveCenter lc{};
    lc.sb = side_bias_mag * sgn;
    // Lift cleanly upward-and-forward out of the black elastic so the ponytail arches visibly above the crown
    // and cascades down by world gravity (-Y) along the posterior cheek/jawline (clear of eyes & forehead!).
    const P3 t_init_fold = norm_p3(tie_out * 0.20f + P3{0.0f, 0.52f, 0.0f} + away_back * 0.86f + head_left * (0.28f * sgn));
    const P3 t_init_tilt = norm_p3(tie_out * 0.42f + g_tang * 0.82f + head_left * (0.22f * sgn));
    const P3 t_init = norm_p3(t_init_tilt * (1.0f - torso_fold_01) + t_init_fold * torso_fold_01);
    const P3 g_targ = norm_p3(g_down + away_back * (0.36f * torso_fold_01) - head_left * (0.04f * sgn * torso_fold_01));
    lc.c[0] = tie_w;
    for (size_t k = 1u; k <= kK; ++k) {
      const float ds = s_rest[k] - s_rest[k - 1u];
      const float u = static_cast<float>(k) / static_cast<float>(kK);
      const float wg = smoothstep01(0.10f + 0.04f * torso_fold_01, 0.44f, u);
      const P3 d_step = norm_p3(t_init * (1.0f - wg) + g_targ * wg);
      P3 nxt = push_head_neck(lc.c[k - 1u] + d_step * ds, (0.015f - 0.002f * torso_fold_01) * hs, lc.sb);
      lc.c[k] = lc.c[k - 1u] + norm_p3(nxt - lc.c[k - 1u]) * ds;
    }
    for (int pass = 0; pass < 3; ++pass) {
      auto c_tmp = lc.c;
      for (size_t k = 1u; k < kK; ++k) {
        c_tmp[k] = push_head_neck(lc.c[k] * 0.55f + (lc.c[k - 1u] + lc.c[k + 1u]) * 0.225f,
                                  (0.015f - 0.002f * torso_fold_01) * hs, lc.sb * 0.65f);
      }
      for (size_t k = 1u; k <= kK; ++k) {
        const float ds = s_rest[k] - s_rest[k - 1u];
        c_tmp[k] = c_tmp[k - 1u] + norm_p3(c_tmp[k] - c_tmp[k - 1u]) * ds;
      }
      lc.c = c_tmp;
    }
    build_bishop(lc.c, head_left, lc.t, lc.n, lc.b);
    return lc;
  };
  const LiveCenter lc_left = build_live_center(1.0f);
  const LiveCenter lc_right = split_bilateral ? build_live_center(-1.0f) : lc_left;

  auto drape_spine = [&](const std::vector<P3>& sp_rest, std::vector<P3>& sp_out) {
    const size_t n = sp_rest.size();
    sp_out.resize(n);
    if (n < 2u) return;
    const LiveCenter& lc = (split_bilateral && sp_rest[0].x < tie_rest.x) ? lc_right : lc_left;
    sp_out[0] = xpt_m(m_head, sp_rest[0]);
    float s_acc = 0.0f;
    for (size_t k = 1u; k < n; ++k) {
      const float seg_l = std::max(1e-5f, len_p3(sp_rest[k] - sp_rest[k - 1u]));
      s_acc += seg_l;
      const float s_cl = std::min(s_acc, l_max);
      size_t idx = 0u;
      while (idx + 1u < kK && s_rest[idx + 1u] < s_cl) ++idx;
      const float fr = clamp01((s_cl - s_rest[idx]) / std::max(1e-5f, s_rest[idx + 1u] - s_rest[idx]));
      const P3 cr = c_rest[idx] * (1.0f - fr) + c_rest[idx + 1u] * fr;
      const P3 cl = lc.c[idx] * (1.0f - fr) + lc.c[idx + 1u] * fr;
      const P3 nr = norm_p3(n_r[idx] * (1.0f - fr) + n_r[idx + 1u] * fr);
      const P3 br = norm_p3(b_r[idx] * (1.0f - fr) + b_r[idx + 1u] * fr);
      const P3 tr = norm_p3(t_r[idx] * (1.0f - fr) + t_r[idx + 1u] * fr);
      const P3 nl = norm_p3(lc.n[idx] * (1.0f - fr) + lc.n[idx + 1u] * fr);
      const P3 bl = norm_p3(lc.b[idx] * (1.0f - fr) + lc.b[idx + 1u] * fr);
      const P3 tl = norm_p3(lc.t[idx] * (1.0f - fr) + lc.t[idx + 1u] * fr);
      const P3 rel = sp_rest[k] - cr;
      P3 p_dr = cl + nl * dot_p3(rel, nr) + bl * dot_p3(rel, br) + tl * dot_p3(rel, tr);
      if (s_acc > l_max) p_dr = p_dr + tl * (s_acc - l_max);
      const P3 p_rig = xpt_m(m_head, sp_rest[k]);
      P3 p_cur = p_rig * (1.0f - drape_w) + p_dr * drape_w;
      p_cur = push_head_neck(p_cur, 0.0045f * hs, lc.sb * 0.55f);
      p_cur = sp_out[k - 1u] + norm_p3(p_cur - sp_out[k - 1u]) * seg_l;
      sp_out[k] = push_head_neck(p_cur, 0.0038f * hs, lc.sb * 0.35f);
    }
  };

  // 5A. Drape native CPU pathtracer hair curves in parallel.
  if (!tail_curves.empty()) {
    bs::parallel_for(0u, tail_curves.size(), [&](size_t ci) {
      const auto& tc = tail_curves[ci];
      std::vector<P3> sp_r(tc.seg_count + 1u), sp_o;
      sp_r[0] = {r_curves[tc.seg_start].p0[0], r_curves[tc.seg_start].p0[1], r_curves[tc.seg_start].p0[2]};
      for (size_t k = 0u; k < tc.seg_count; ++k) {
        const auto& c = r_curves[tc.seg_start + k];
        sp_r[k + 1u] = {c.p1[0], c.p1[1], c.p1[2]};
      }
      drape_spine(sp_r, sp_o);
      for (size_t k = 0u; k < tc.seg_count; ++k) {
        auto& dst = live_scalp->hair_curves[tc.seg_start + k];
        dst.p0 = {sp_o[k].x, sp_o[k].y, sp_o[k].z}; dst.p1 = {sp_o[k + 1u].x, sp_o[k + 1u].y, sp_o[k + 1u].z};
      }
    }, 64u);
  }
  if (!tail_tubes.empty()) {
    const bool has_n = (live_scalp->normals.size() == nv_r * 3u), has_fib = (live_scalp->vertex_fiber_oct.size() == nv_r * 2u);
    bs::parallel_for(0u, tail_tubes.size(), [&](size_t ti_idx) {
      const auto& tt = tail_tubes[ti_idx]; const size_t n = static_cast<size_t>(tt.ring_cnt) + 1u;
      std::vector<P3> sp_r(n), sp_o;
      for (size_t rk = 0u; rk < tt.ring_cnt; ++rk) {
        const uint32_t rb = tt.v_base + static_cast<uint32_t>(rk * 3u);
        sp_r[rk] = {(rest_scalp.positions[rb*3u] + rest_scalp.positions[(rb+1u)*3u] + rest_scalp.positions[(rb+2u)*3u]) * (1.0f/3.0f),
                    (rest_scalp.positions[rb*3u+1u] + rest_scalp.positions[(rb+1u)*3u+1u] + rest_scalp.positions[(rb+2u)*3u+1u]) * (1.0f/3.0f),
                    (rest_scalp.positions[rb*3u+2u] + rest_scalp.positions[(rb+1u)*3u+2u] + rest_scalp.positions[(rb+2u)*3u+2u]) * (1.0f/3.0f)};
      }
      sp_r[tt.ring_cnt] = {rest_scalp.positions[tt.tip_idx*3u], rest_scalp.positions[tt.tip_idx*3u+1u], rest_scalp.positions[tt.tip_idx*3u+2u]};
      drape_spine(sp_r, sp_o);
      P3 prev_e1 = head_left;
      for (size_t rk = 0u; rk < tt.ring_cnt; ++rk) {
        const P3 tang = norm_p3((rk == 0u) ? (sp_o[1] - sp_o[0]) : (sp_o[rk + 1u] - sp_o[rk - 1u]));
        P3 e1 = prev_e1 - tang * dot_p3(prev_e1, tang);
        if (len_p3(e1) < 1e-4f) { const P3 ref = (std::fabs(tang.x) < 0.85f) ? P3{1.0f, 0.0f, 0.0f} : P3{0.0f, 0.0f, 1.0f}; e1 = ref - tang * dot_p3(ref, tang); }
        e1 = norm_p3(e1); prev_e1 = e1;
        const P3 e2 = norm_p3(cross_p3(tang, e1));
        const uint32_t rb = tt.v_base + static_cast<uint32_t>(rk * 3u);
        const auto fo = encode_oct_fiber_i8(tang.x, tang.y, tang.z);
        constexpr float kC[3] = {1.0f, -0.5f, -0.5f}, kS[3] = {0.0f, 0.8660254f, -0.8660254f};
        for (uint32_t s = 0u; s < 3u; ++s) {
          const uint32_t vi = rb + s;
          const P3 off_r{rest_scalp.positions[vi*3u] - sp_r[rk].x, rest_scalp.positions[vi*3u+1u] - sp_r[rk].y, rest_scalp.positions[vi*3u+2u] - sp_r[rk].z};
          const float rad = std::max(1e-5f, len_p3(off_r));
          const P3 nrm = norm_p3(e1 * kC[s] + e2 * kS[s]);
          const P3 vp = sp_o[rk] + nrm * rad;
          live_scalp->positions[vi * 3u] = vp.x; live_scalp->positions[vi * 3u + 1u] = vp.y; live_scalp->positions[vi * 3u + 2u] = vp.z;
          if (has_n) { live_scalp->normals[vi * 3u] = nrm.x; live_scalp->normals[vi * 3u + 1u] = nrm.y; live_scalp->normals[vi * 3u + 2u] = nrm.z; }
          if (has_fib) { live_scalp->vertex_fiber_oct[vi * 2u] = fo[0]; live_scalp->vertex_fiber_oct[vi * 2u + 1u] = fo[1]; }
        }
      }
      const P3 t_tip = norm_p3(sp_o[n - 1u] - sp_o[n - 2u]);
      live_scalp->positions[tt.tip_idx * 3u] = sp_o[n - 1u].x; live_scalp->positions[tt.tip_idx * 3u + 1u] = sp_o[n - 1u].y; live_scalp->positions[tt.tip_idx * 3u + 2u] = sp_o[n - 1u].z;
      if (has_n) { live_scalp->normals[tt.tip_idx * 3u] = t_tip.x; live_scalp->normals[tt.tip_idx * 3u + 1u] = t_tip.y; live_scalp->normals[tt.tip_idx * 3u + 2u] = t_tip.z; }
      if (has_fib) {
        const auto fo = encode_oct_fiber_i8(t_tip.x, t_tip.y, t_tip.z);
        live_scalp->vertex_fiber_oct[tt.tip_idx * 2u] = fo[0]; live_scalp->vertex_fiber_oct[tt.tip_idx * 2u + 1u] = fo[1];
      }
    }, 32u);
  }
}

}  // namespace bs::anatomy
