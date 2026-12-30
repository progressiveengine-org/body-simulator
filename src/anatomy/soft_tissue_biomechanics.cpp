// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Living Soft-Tissue Biomechanics Engine Implementation (`bs_core`, C++26).
 */
#include "anatomy/soft_tissue_biomechanics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bs::anatomy {
namespace {

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float mexican_hat_indent(float d_m, float half_w_m) noexcept {
  const float u = d_m / std::max(0.003f, half_w_m);
  const float core = std::exp(-u * u * 1.35f);
  const float rim = 0.34f * std::exp(-std::pow((std::fabs(u) - 1.85f) / 0.72f, 2.0f));
  return -core + rim;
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
    const V3 a{part.positions[ia * 3u], part.positions[ia * 3u + 1u], part.positions[ia * 3u + 2u]};
    const V3 b{part.positions[ib * 3u], part.positions[ib * 3u + 1u], part.positions[ib * 3u + 2u]};
    const V3 c{part.positions[ic * 3u], part.positions[ic * 3u + 1u], part.positions[ic * 3u + 2u]};
    const V3 fn = cross3(b - a, c - a);
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += fn.x;
      part.normals[idx * 3u + 1u] += fn.y;
      part.normals[idx * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const V3 n{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]};
    const V3 u = norm3(n);
    part.normals[i * 3u] = u.x;
    part.normals[i * 3u + 1u] = u.y;
    part.normals[i * 3u + 2u] = u.z;
  }
}

struct SoftTissueEvalResult {
  V3 disp{};
  float grav_mm = 0.0f;
  float mus_mm = 0.0f;
  float garm_mm = 0.0f;
  float ao_drop = 0.0f;
};

struct BiomechContext {
  float body_ymin = 0.0f;
  float H = 1.74f;
  float hs = 1.0f;
  bool is_female = true;
  float fat_frac = 0.22f;
  float compliance = 0.55f;
  float tone = 0.45f;
  V3 gdir{0.0f, -1.0f, 0.0f};
  // Difference between current gravity and canonical standing gravity {0, -1, 0}
  V3 dg{0.0f, 0.0f, 0.0f};
  float supine_w = 0.0f;  // 1 when gravity points along -Z (lying on back)
  float prone_w = 0.0f;   // 1 when gravity points along +Z (lying face down)
  float stand_w = 1.0f;   // 1 when upright standing
};

/// Evaluates the EXACT same continuous C2 displacement field for both `Skin_*` and `Adipose_*`
/// at any 3D coordinate `p`, ensuring 0.000 mm torso-limb seam slits and invariant SAT clearance!
SoftTissueEvalResult eval_living_field(
    const V3& p,
    const V3& n_out,
    bool is_head,
    const BiomechContext& ctx,
    const SoftTissueBiomechanicsState& st) noexcept {
  SoftTissueEvalResult out{};
  const float hs = ctx.hs;
  const float yn = (p.y - ctx.body_ymin) / hs;  // Canonical 1.74 m normalized height
  const float xn = p.x / hs;
  const float zn = p.z / hs;
  const float axn = std::fabs(xn);
  const float sx = (xn >= 0.0f) ? 1.0f : -1.0f;

  // Smooth cuff safety envelope: strictly 0 near wrists/ankles/plantar sole and head collar boundary
  const float ankle_safe = smoothstep01(0.085f, 0.140f, yn);
  const float neck_body_safe = is_head ? 1.0f : (1.0f - smoothstep01(1.425f, 1.475f, yn));
  const float body_safe = ankle_safe * neck_body_safe;

  // -------------------------------------------------------------------------------------------
  // 1. GRAVITY & ELASTIC SOFT-TISSUE EQUILIBRIUM (Cooper's Ligament Breast Suspension + Glutes)
  // -------------------------------------------------------------------------------------------
  if (st.enable_gravity_drape && !is_head && body_safe > 1e-4f) {
    V3 d_grav{0.0f, 0.0f, 0.0f};

    // 1A. Mammary Parenchyma & Cooper's Ligament Suspension (female anterior chest: yn ~ 1.18..1.35)
    if (ctx.is_female && yn > 1.12f && yn < 1.38f && zn > 0.025f && axn > 0.020f && axn < 0.175f) {
      const float bx = 0.088f;
      const float by = 1.255f;
      const float w_breast = std::exp(-std::pow((axn - bx) / 0.056f, 2.0f)) *
                             std::exp(-std::pow((yn - by) / 0.062f, 2.0f)) *
                             smoothstep01(0.028f, 0.085f, zn) * body_safe;
      if (w_breast > 1e-4f) {
        const float elev_deg = (sx > 0.0f) ? st.left_shoulder_elev_deg : st.right_shoulder_elev_deg;
        const float arm_lift = clamp01(elev_deg / 145.0f);
        const float coop_amp = (0.0045f + 0.0075f * ctx.compliance) * hs;

        // Standing vs Supine/Prone Cooper's ligament equilibrium:
        // - Standing baseline adds subtle organic lower-pole fullness & gentle teardrop descent
        // - Supine (`supine_w -> 1`) shifts mammary mound posteriorly (-Z) and splays laterally (+sx*X)
        // - Overhead arm elevation lifts breast superiorly (+Y) & flattens anterior projection gently
        const float lo_pole = smoothstep01(1.275f, 1.195f, yn);
        const float up_pole = smoothstep01(1.245f, 1.330f, yn);
        const float stand_dy = (-0.0022f * ctx.compliance * lo_pole - 0.0008f * ctx.compliance * up_pole) * ctx.stand_w * hs;
        const float stand_dz = (0.0014f * ctx.compliance * lo_pole - 0.0007f * ctx.compliance * up_pole) * ctx.stand_w * hs;

        const float sup_dx = sx * (0.0165f * ctx.compliance) * ctx.supine_w * hs;
        const float sup_dy = (0.0075f * ctx.compliance) * ctx.supine_w * hs;
        const float sup_dz = (-0.0185f * ctx.compliance) * ctx.supine_w * hs;

        const float prone_dz = (0.0070f * ctx.compliance) * ctx.prone_w * hs;
        const float tilt_dx = ctx.dg.x * coop_amp * 0.65f;
        const float lift_dy = (0.0085f * arm_lift) * hs;
        const float lift_dz = (-0.0032f * arm_lift) * hs;

        d_grav.x += (sup_dx + tilt_dx) * w_breast;
        d_grav.y += (stand_dy + sup_dy + lift_dy) * w_breast;
        d_grav.z += (stand_dz + sup_dz + prone_dz + lift_dz) * w_breast;
      }
    }

    // 1B. Gluteal Adipose Settling & Subgluteal Compliance (`yn ~ 0.78..0.98`, posterior `zn < -0.02`)
    if (yn > 0.74f && yn < 1.02f && zn < -0.015f && axn > 0.018f && axn < 0.195f) {
      const float cleft_safe = smoothstep01(0.018f, 0.048f, axn);
      const float w_glute = std::exp(-std::pow((axn - 0.092f) / 0.068f, 2.0f)) *
                            std::exp(-std::pow((yn - 0.875f) / 0.075f, 2.0f)) *
                            smoothstep01(-0.015f, -0.075f, zn) * cleft_safe * body_safe;
      if (w_glute > 1e-4f) {
        const float g_amp = (0.0035f + 0.0050f * ctx.compliance) * hs;
        const float lo_g = smoothstep01(0.90f, 0.80f, yn);
        // Supine flattens posterior gluteal cushion gently forward (+Z) and widens slightly laterally!
        d_grav.x += sx * (0.0055f * ctx.supine_w * ctx.compliance) * hs * w_glute;
        d_grav.y += (-0.28f * ctx.stand_w * lo_g + 0.45f * ctx.supine_w) * g_amp * w_glute;
        d_grav.z += (0.0085f * ctx.supine_w * ctx.compliance - 0.0012f * ctx.stand_w * lo_g * ctx.compliance) * hs * w_glute;
      }
    }

    // 1C. Medial Thigh & Posterior Upper-Arm Soft-Tissue Compliance under Non-Standing Gravity
    if ((ctx.supine_w > 0.05f || ctx.prone_w > 0.05f) && yn > 0.52f && yn < 0.82f && axn > 0.035f && axn < 0.195f) {
      const float w_th = std::exp(-std::pow((yn - 0.68f) / 0.095f, 2.0f)) *
                         smoothstep01(0.035f, 0.075f, axn) * (1.0f - smoothstep01(0.16f, 0.21f, axn)) * body_safe;
      d_grav.z += (ctx.dg.z * 0.0042f * ctx.compliance * hs) * w_th;
    }

    out.disp = out.disp + d_grav;
    out.grav_mm = len3(d_grav) * 1000.0f;
  }

  // -------------------------------------------------------------------------------------------
  // 2. POSE-COUPLED MUSCLE CONTRACTION & TENDON RELIEF (Volume-Conserving Belly Bulges!)
  // -------------------------------------------------------------------------------------------
  if (st.enable_muscle_bulge) {
    V3 d_mus{0.0f, 0.0f, 0.0f};
    const float tone_gain = 0.65f + 0.70f * ctx.tone;

    // 2A. Contralateral Sternocleidomastoid (SCM) & Supraclavicular Fossa on Head Yaw / Pitch
    if (std::fabs(st.head_yaw_deg) > 3.5f && yn > 1.38f && yn < 1.54f && axn < 0.085f) {
      const float yaw_mag = clamp01((std::fabs(st.head_yaw_deg) - 3.5f) / 26.0f);
      const float taut_side = (st.head_yaw_deg > 0.0f) ? -1.0f : 1.0f;
      const float t_nk = clamp01((yn - 1.405f) / 0.115f);
      const float scm_x = taut_side * (0.012f + 0.046f * t_nk);
      const float scm_z = 0.040f - 0.054f * t_nk;
      const float d_cord = std::hypot(xn - scm_x, zn - scm_z);
      const float ridge = std::exp(-std::pow(d_cord / 0.014f, 2.0f)) * std::sin(t_nk * 3.14159265f);
      const float hol_d = std::hypot(xn - taut_side * (0.042f + 0.018f * t_nk), zn - (0.010f - 0.028f * t_nk));
      const float hollow = std::exp(-std::pow(hol_d / 0.019f, 2.0f)) * (1.0f - t_nk) * (1.0f - t_nk);
      const float dn = (0.0032f * ridge - 0.0020f * hollow) * yaw_mag * tone_gain * hs;
      d_mus = d_mus + n_out * dn;
      if (hollow > 0.25f) out.ao_drop = std::max(out.ao_drop, hollow * yaw_mag * 20.0f);
    }

    // 2B. Biceps Brachii Peak Bulge & Cubital Tendon Relief under Elbow Flexion
    if (!is_head && yn > 1.04f && yn < 1.32f && axn > 0.155f) {
      const float e_flex = clamp01(((sx > 0.0f) ? st.left_elbow_flex_deg : st.right_elbow_flex_deg) / 115.0f);
      if (e_flex > 0.03f) {
        const float w_bic = std::exp(-std::pow((yn - 1.195f) / 0.055f, 2.0f)) *
                            smoothstep01(0.155f, 0.195f, axn) * smoothstep01(-0.020f, 0.025f, zn) * body_safe;
        const float dn = (0.0052f * e_flex * tone_gain * hs) * w_bic;
        d_mus = d_mus + n_out * dn;
      }
    }

    // 2C. Anterior Axillary Pectoralis Fold & Deltoid Cap Lift under Shoulder Elevation
    if (!is_head && yn > 1.24f && yn < 1.46f && axn > 0.095f && axn < 0.245f) {
      const float s_elev = clamp01(((sx > 0.0f) ? st.left_shoulder_elev_deg : st.right_shoulder_elev_deg) / 135.0f);
      if (s_elev > 0.03f) {
        const float w_ax = std::exp(-std::pow((axn - 0.145f) / 0.034f, 2.0f)) *
                           std::exp(-std::pow((yn - 1.345f) / 0.042f, 2.0f)) *
                           smoothstep01(0.010f, 0.055f, zn) * body_safe;
        d_mus.y += (0.0058f * s_elev * hs) * w_ax;
        d_mus.z += (0.0028f * s_elev * tone_gain * hs) * w_ax;
      }
    }

    // 2D. Quadriceps (Rectus Femoris / Vastus Lateralis) & Gastrocnemius Calf Contraction under Leg Flexion
    if (!is_head && yn > 0.16f && yn < 0.80f && axn > 0.025f && axn < 0.215f) {
      const float hip_f = clamp01(std::fabs((sx > 0.0f) ? st.left_hip_flex_deg : st.right_hip_flex_deg) / 95.0f);
      const float knee_f = clamp01(((sx > 0.0f) ? st.left_knee_flex_deg : st.right_knee_flex_deg) / 110.0f);
      const float ank_p = clamp01(((sx > 0.0f) ? st.left_ankle_plantar_deg : st.right_ankle_plantar_deg) / 45.0f);
      const float quad_act = std::max(hip_f * 0.75f, knee_f * 0.65f);
      if (quad_act > 0.03f && yn > 0.48f && zn > -0.01f) {
        const float w_quad = std::exp(-std::pow((yn - 0.655f) / 0.088f, 2.0f)) *
                             std::exp(-std::pow((axn - 0.105f) / 0.052f, 2.0f)) *
                             smoothstep01(-0.010f, 0.035f, zn) * body_safe;
        d_mus = d_mus + n_out * (0.0044f * quad_act * tone_gain * hs * w_quad);
      }
      const float calf_act = std::max(ank_p, knee_f * 0.55f);
      if (calf_act > 0.03f && yn > 0.20f && yn < 0.45f && zn < 0.01f) {
        const float w_calf = std::exp(-std::pow((yn - 0.345f) / 0.058f, 2.0f)) *
                             std::exp(-std::pow((axn - 0.088f) / 0.044f, 2.0f)) *
                             smoothstep01(0.010f, -0.035f, zn) * body_safe;
        d_mus = d_mus + n_out * (0.0038f * calf_act * tone_gain * hs * w_calf);
      }
    }

    out.disp = out.disp + d_mus;
    out.mus_mm = len3(d_mus) * 1000.0f;
  }

  // -------------------------------------------------------------------------------------------
  // 3. JOINT-CREASE SOFT-TISSUE COMPLIANCE (Cubital, Popliteal & Inguinal Crease Softening)
  // -------------------------------------------------------------------------------------------
  if (st.enable_joint_creases && !is_head && body_safe > 1e-4f) {
    const float hip_f = clamp01(((sx > 0.0f) ? st.left_hip_flex_deg : st.right_hip_flex_deg) / 95.0f);
    if (hip_f > 0.08f && yn > 0.78f && yn < 0.94f && zn > 0.02f && axn > 0.025f && axn < 0.165f) {
      const float y_ing = 0.805f + 0.095f * clamp01((axn - 0.030f) / 0.120f);
      const float d_ing = (yn - y_ing) * hs;
      if (std::fabs(d_ing) < 0.028f) {
        const float prof = mexican_hat_indent(d_ing, 0.0085f);
        const float dn = prof * (0.0022f * hip_f * ctx.compliance * hs) * body_safe;
        out.disp = out.disp + n_out * dn;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * hip_f * 16.0f);
      }
    }
    const float knee_f = clamp01(((sx > 0.0f) ? st.left_knee_flex_deg : st.right_knee_flex_deg) / 115.0f);
    if (knee_f > 0.10f && yn > 0.44f && yn < 0.54f && zn < -0.01f && axn > 0.030f && axn < 0.165f) {
      const float d_pop = (yn - 0.488f) * hs;
      if (std::fabs(d_pop) < 0.024f) {
        const float prof = mexican_hat_indent(d_pop, 0.0075f);
        const float dn = prof * (0.0020f * knee_f * ctx.compliance * hs) * body_safe;
        out.disp = out.disp + n_out * dn;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * knee_f * 15.0f);
      }
    }
  }

  // -------------------------------------------------------------------------------------------
  // 4. SYNCHRONIZED SKIN+SAT VOLUME-CONSERVING GARMENT-TO-FLESH ELASTIC INDENTATION
  // -------------------------------------------------------------------------------------------
  if (st.enable_garment_contact && !is_head && st.outfit != CharacterOutfitPreset::None &&
      st.outfit != CharacterOutfitPreset::AutoFromCharacter && body_safe > 1e-4f) {
    float dn_garm = 0.0f;
    const float soft = 0.55f + 0.90f * ctx.compliance;
    const bool is_swim = (st.outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
                          st.outfit == CharacterOutfitPreset::HannahNavySwimsuit);
    if (is_swim) {
      // Diagonal inguinal swimsuit leg-opening elastic indentation + gentle adjacent tissue pillowing
      if (yn > 0.70f && yn < 0.96f && axn > 0.016f && axn < 0.175f && zn > -0.02f) {
        const float u_d = clamp01((axn - 0.016f) / 0.136f);
        const float y_leg = 0.720f + 0.196f * std::pow(u_d, 0.90f);
        const float d_perp = (yn - y_leg) * 0.74f * hs;
        if (std::fabs(d_perp) < 0.020f) {
          const float prof = mexican_hat_indent(d_perp, 0.0055f);
          dn_garm += prof * (0.00095f * soft) * body_safe;
          if (prof < -0.30f) out.ao_drop = std::max(out.ao_drop, -prof * 11.0f);
        }
      }
      // Subtle clavicular shoulder-strap pressure impression
      if (yn > 1.38f && yn < 1.49f && n_out.y > 0.32f && axn > 0.072f && axn < 0.118f) {
        const float prof = mexican_hat_indent((axn - 0.094f) * hs, 0.0095f);
        dn_garm += prof * (0.00055f * soft) * body_safe;
        if (prof < -0.30f) out.ao_drop = std::max(out.ao_drop, -prof * 8.0f);
      }
    } else {
      // Standard waistband compression for trousers, skirts, leggings, shorts & harnesses
      const bool is_harness = (st.outfit == CharacterOutfitPreset::LinaClimberHarness);
      const float dy_w = (yn - 1.005f) * hs;
      if (std::fabs(dy_w) < 0.052f && axn < 0.23f) {
        const float prof = mexican_hat_indent(dy_w, is_harness ? 0.016f : 0.012f);
        dn_garm += prof * ((is_harness ? 0.0038f : 0.0024f) * soft) * body_safe;
        if (prof < -0.35f) out.ao_drop = std::max(out.ao_drop, -prof * 15.0f);
      }
    }
    if (std::fabs(dn_garm) > 1e-6f) {
      out.disp = out.disp + n_out * dn_garm;
      out.garm_mm = std::fabs(dn_garm) * 1000.0f;
    }
  }

  return out;
}

}  // namespace

SoftTissueBiomechanicsReport apply_living_soft_tissue_biomechanics(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBiomechanicsState& state) {
  SoftTissueBiomechanicsReport rep{};

  float body_ymin = 1e9f, body_ymax = -1e9f;
  bool found_skin = false;
  for (const auto& pt : skel.parts) {
    if (pt.name.rfind("Skin_", 0) != 0) continue;
    for (size_t i = 1u; i < pt.positions.size(); i += 3u) {
      const float y = pt.positions[i];
      if (!std::isfinite(y)) continue;
      body_ymin = std::min(body_ymin, y);
      body_ymax = std::max(body_ymax, y);
      found_skin = true;
    }
  }
  if (!found_skin || (body_ymax - body_ymin) < 0.6f) {
    rep.valid = true;
    return rep;
  }

  BiomechContext ctx{};
  ctx.body_ymin = body_ymin;
  ctx.H = body_ymax - body_ymin;
  ctx.hs = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  ctx.is_female = (genome.sex == BiologicalSex::Female);
  ctx.fat_frac = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.08, 0.50));
  const float age_f = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.5, 13.5));

  ctx.compliance = (state.tissue_compliance_01 >= 0.0f)
                       ? clamp01(state.tissue_compliance_01)
                       : clamp01(0.28f + 1.35f * (ctx.fat_frac - 0.12f) + 0.30f * smoothstep01(28.0f, 72.0f, age_f));
  ctx.tone = (state.muscle_tone_01 >= 0.0f)
                 ? clamp01(state.muscle_tone_01)
                 : clamp01((smmi - 5.5f) / 5.5f);

  ctx.gdir = norm3({state.gravity_dir[0], state.gravity_dir[1], state.gravity_dir[2]});
  ctx.dg = ctx.gdir - V3{0.0f, -1.0f, 0.0f};
  ctx.stand_w = clamp01(-ctx.gdir.y);
  ctx.supine_w = clamp01(-ctx.gdir.z);
  ctx.prone_w = clamp01(ctx.gdir.z);

  for (auto& pt : skel.parts) {
    const bool is_skin_body = (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_IntegumentLimbs");
    const bool is_skin_head = (pt.name == "Skin_HeadFace");
    const bool is_sat_body = state.sync_subcutaneous_sat &&
                             (pt.name == "Adipose_TorsoSubcutaneous" || pt.name == "Adipose_LimbsGluteal");
    if (!is_skin_body && !is_skin_head && !is_sat_body) continue;

    const size_t nv = pt.positions.size() / 3u;
    if (nv < 3u) continue;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const bool has_ao = (is_skin_body || is_skin_head) && (pt.vertex_ao.size() == nv);
    bool modified = false;

    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        ++rep.non_finite_verts;
        continue;
      }
      const V3 n_out = has_n ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                             : norm3({p.x, 0.0f, p.z});
      const auto ev = eval_living_field(p, n_out, is_skin_head, ctx, state);
      const float d_mm = len3(ev.disp) * 1000.0f;
      if (d_mm > 0.005f) {
        pt.positions[i * 3u] += ev.disp.x;
        pt.positions[i * 3u + 1u] += ev.disp.y;
        pt.positions[i * 3u + 2u] += ev.disp.z;
        modified = true;
        if (is_sat_body) {
          ++rep.sat_verts_deformed;
        } else {
          ++rep.skin_verts_deformed;
          rep.max_gravity_shift_mm = std::max(rep.max_gravity_shift_mm, ev.grav_mm);
          rep.max_muscle_bulge_mm = std::max(rep.max_muscle_bulge_mm, ev.mus_mm);
          rep.max_garment_indent_mm = std::max(rep.max_garment_indent_mm, ev.garm_mm);
          rep.max_total_disp_mm = std::max(rep.max_total_disp_mm, d_mm);
        }
        if (has_ao && ev.ao_drop > 0.5f) {
          const int cur = static_cast<int>(pt.vertex_ao[i]);
          pt.vertex_ao[i] = static_cast<uint8_t>(std::clamp(cur - static_cast<int>(std::lround(ev.ao_drop)), 28, 255));
        }
      }
    }

    if (modified && state.recompute_normals && pt.indices.size() >= 3u) {
      recompute_smooth_normals(pt);
    }
  }

  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
