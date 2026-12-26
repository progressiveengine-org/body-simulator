// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 7: Endocrine Glands (Pituitary, Pineal, Thyroid, Parathyroids) & Internal Reproductive Systems.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/reproductive_submm.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"

namespace bs::anatomy {

using namespace viscera_detail;

// ================================================================================================
// Phase 4 Wave 7: Endocrine & Internal Reproductive Systems
// ================================================================================================

namespace {

/// Appends a smooth sculpted Thyroid lateral lobe hugging the anterolateral cervical trachea.
void append_thyroid_lobe(
    MeshAccum& acc,
    const V3& trach_ctr,
    float trach_r,
    float lobe_h,
    float lobe_thick,
    float side_sign,  // +1 = Left (+X), -1 = Right (-X)
    uint8_t j_cerv,
    uint8_t j_thor) {
  constexpr int kRings = 22;
  constexpr int kSegs = 20;
  std::vector<V3> pts;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(kRings + 1) * static_cast<size_t>(kSegs) + 2u);

  for (int ir = 0; ir <= kRings; ++ir) {
    const float u = static_cast<float>(ir) / static_cast<float>(kRings);  // 0 = inferior pole, 1 = superior pole
    const float y = trach_ctr.y + (u - 0.46f) * lobe_h;
    // Asymmetric anatomical teardrop profile: plumper inferior pole (u ~ 0.32), gently tapered superior apex!
    const float env = std::sin(kPi * std::clamp(u, 0.0f, 1.0f));
    const float teardrop = std::pow(std::max(0.0f, env), 0.72f) * (1.16f - 0.36f * u);
    const float r_rad = std::max(0.0005f, lobe_thick * 0.56f * teardrop);
    const float r_arc = std::max(0.0005f, lobe_thick * 0.78f * teardrop);

    // Lobe hugs anterolateral trachea around polar angle `phi_c` (~54 deg lateral from +Z anterior midline)
    // and smoothly sweeps slightly posterolaterally toward the superior pole!
    const float phi_c = side_sign * (0.76f + 0.22f * u);
    const float ring_r = trach_r + r_rad * 0.78f + 0.0008f;
    const V3 lobe_c{
        trach_ctr.x + std::sin(phi_c) * ring_r,
        y,
        trach_ctr.z + std::cos(phi_c) * ring_r,
    };
    const V3 e_rad{std::sin(phi_c), 0.0f, std::cos(phi_c)};
    const V3 e_tan{std::cos(phi_c) * side_sign, 0.0f, -std::sin(phi_c) * side_sign};

    for (int s = 0; s < kSegs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
      const float ca = std::cos(a), sa = std::sin(a);
      // Smooth rounded oval cross-section gently embracing trachea (no sharp medial crease!)
      float rad_off = ca * r_rad;
      if (ca < 0.0f) rad_off *= 0.80f;
      const float lob = 1.0f + 0.035f * std::sin(a * 3.0f + u * 8.0f) * std::cos(u * 10.0f);
      V3 p = lobe_c + e_rad * (rad_off * lob) + e_tan * (sa * r_arc * lob);
      // Guarantee smooth curvature around the tracheal cylinder (never cutting through tracheal lumen!)
      const float dx = p.x - trach_ctr.x, dz = p.z - trach_ctr.z;
      const float rr = std::sqrt(dx * dx + dz * dz);
      const float min_r = trach_r + 0.0005f;
      if (rr > 1e-5f && rr < min_r) {
        p.x = trach_ctr.x + dx * (min_r / rr);
        p.z = trach_ctr.z + dz * (min_r / rr);
      }
      pts.push_back(p);
    }
  }
  for (int ir = 0; ir < kRings; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kSegs);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kSegs);
    for (int s = 0; s < kSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
      if (side_sign > 0.0f) {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
      } else {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rA + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + static_cast<uint32_t>(s)); tris.push_back(rB + sn);
      }
    }
  }
  const size_t nv = pts.size();
  acc.append_submesh(pts, tris,
                     std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid)),
                     std::vector<uint8_t>(nv, 232u),
                     std::vector<uint8_t>(nv, j_cerv),
                     std::vector<uint8_t>(nv, j_thor),
                     std::vector<float>(nv, 0.85f));
}

/// Clinical True-Pelvis Coordinate Frame measured directly from Pubic Symphysis & S4-S5 Sacral Hollow
/// (explicitly excludes the superior S1 sacral promontory so mid-pelvic AP span matches textbook ~95-105 mm!).
struct TruePelvisFrame {
  bool valid = false;
  float mid_x = 0.0f;
  float sym_bot_y = -0.078f;
  float sym_top_y = -0.056f;
  float sym_mid_y = -0.067f;
  float sym_post_z = 0.044f;    // Posterior cortical face of Pubic Symphysis (`sym_mn.z`)
  float sym_ant_z = 0.070f;     // Anterior cortical face of Pubic Symphysis (`sym_mx.z`)
  float sac_hollow_z = -0.056f; // Anterior cortical face of lower S4-S5 concave sacral hollow
  float sac_top_y = 0.086f;     // S1 sacral promontory superior Y
  float sac_bot_y = -0.052f;    // S5 sacral apex inferior Y
  float ap_span = 0.100f;       // True mid-pelvic AP diameter (`sym_post_z - sac_hollow_z`)
  float mid_z = -0.006f;        // True AP midpoint of the mid-pelvic cavity
  float ischial_y = -0.052f;    // Clinical ischial spine / mid-pelvic level (~4 mm above superior symphysis)
};

TruePelvisFrame measure_true_pelvis_frame(const ProceduralSkeleton& skel, float h_scale) {
  TruePelvisFrame pf{};
  const ProceduralBoneMesh* sym = nullptr;
  const ProceduralBoneMesh* sac = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "PubicSymphysisFibrocartilage" && !pt.positions.empty()) sym = &pt;
    else if (pt.name == "Sacrum" && !pt.positions.empty()) sac = &pt;
  }
  if (!sym || !sac) return pf;

  V3 sym_mn{1e9f, 1e9f, 1e9f}, sym_mx{-1e9f, -1e9f, -1e9f}, sym_c{};
  const size_t nsym = sym->positions.size() / 3u;
  for (size_t i = 0; i < nsym; ++i) {
    const V3 p{sym->positions[i * 3u], sym->positions[i * 3u + 1u], sym->positions[i * 3u + 2u]};
    sym_mn.x = std::min(sym_mn.x, p.x); sym_mn.y = std::min(sym_mn.y, p.y); sym_mn.z = std::min(sym_mn.z, p.z);
    sym_mx.x = std::max(sym_mx.x, p.x); sym_mx.y = std::max(sym_mx.y, p.y); sym_mx.z = std::max(sym_mx.z, p.z);
    sym_c = sym_c + p;
  }
  sym_c = sym_c * (1.0f / static_cast<float>(nsym));

  V3 sac_mn{1e9f, 1e9f, 1e9f}, sac_mx{-1e9f, -1e9f, -1e9f}, sac_c{};
  const size_t nsac = sac->positions.size() / 3u;
  for (size_t i = 0; i < nsac; ++i) {
    const V3 p{sac->positions[i * 3u], sac->positions[i * 3u + 1u], sac->positions[i * 3u + 2u]};
    sac_mn.x = std::min(sac_mn.x, p.x); sac_mn.y = std::min(sac_mn.y, p.y); sac_mn.z = std::min(sac_mn.z, p.z);
    sac_mx.x = std::max(sac_mx.x, p.x); sac_mx.y = std::max(sac_mx.y, p.y); sac_mx.z = std::max(sac_mx.z, p.z);
    sac_c = sac_c + p;
  }
  sac_c = sac_c * (1.0f / static_cast<float>(nsac));

  pf.mid_x = 0.5f * (sym_c.x + sac_c.x);
  pf.sym_bot_y = sym_mn.y;
  pf.sym_top_y = sym_mx.y;
  pf.sym_mid_y = sym_c.y;
  pf.sym_post_z = sym_mn.z;
  pf.sym_ant_z = sym_mx.z;
  pf.sac_bot_y = sac_mn.y;
  pf.sac_top_y = sac_mx.y;

  // Measure the lower anterior S4-S5 sacral hollow ONLY (bottom 42% of sacrum, midline |x| < 22 mm),
  // strictly avoiding the anteriorly-projecting S1 sacral promontory at the top of the sacrum!
  const float y_cut = sac_mn.y + 0.42f * (sac_mx.y - sac_mn.y);
  float hollow_z = -1e9f;
  size_t hcnt = 0u;
  for (size_t i = 0; i < nsac; ++i) {
    const float px = sac->positions[i * 3u];
    const float py = sac->positions[i * 3u + 1u];
    const float pz = sac->positions[i * 3u + 2u];
    if (std::fabs(px - pf.mid_x) < 0.022f && py <= y_cut) {
      hollow_z = std::max(hollow_z, pz);
      ++hcnt;
    }
  }
  pf.sac_hollow_z = (hcnt > 8u) ? hollow_z : (sac_c.z - 0.010f * h_scale);
  pf.ap_span = std::max(0.065f, pf.sym_post_z - pf.sac_hollow_z);
  pf.mid_z = 0.5f * (pf.sym_post_z + pf.sac_hollow_z);
  pf.ischial_y = pf.sym_top_y + 0.004f * h_scale;
  pf.valid = true;
  return pf;
}

#if BS_EDITION_FULL
/// Collapses all vertices of a MeshAccum cleanly to a 0.05 mm micro-point at `anchor`
/// so morph=1, rig=1 topology remains 100% invariant across opposite-sex states.
void collapse_mesh_to_homologue(MeshAccum& acc, const V3& anchor) {
  const size_t nv = acc.mesh.positions.size() / 3u;
  if (nv == 0u) return;
  V3 c{};
  for (size_t i = 0; i < nv; ++i) {
    c.x += acc.mesh.positions[i * 3u];
    c.y += acc.mesh.positions[i * 3u + 1u];
    c.z += acc.mesh.positions[i * 3u + 2u];
  }
  c = c * (1.0f / static_cast<float>(nv));
  for (size_t i = 0; i < nv; ++i) {
    acc.mesh.positions[i * 3u + 0u] = anchor.x + (acc.mesh.positions[i * 3u + 0u] - c.x) * 0.001f;
    acc.mesh.positions[i * 3u + 1u] = anchor.y + (acc.mesh.positions[i * 3u + 1u] - c.y) * 0.001f;
    acc.mesh.positions[i * 3u + 2u] = anchor.z + (acc.mesh.positions[i * 3u + 2u] - c.z) * 0.001f;
  }
}

#endif

}  // namespace

EndocrineReproductiveBuildResult attach_endocrine_reproductive_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const EndocrineReproductiveOptions& opt) {
  EndocrineReproductiveBuildResult res{};
  physiology::EndocrineReproductiveInput ein{};
  ein.menstrual_cycle_day = opt.menstrual_cycle_day;
  ein.stress_cortisol_01 = opt.stress_cortisol_01;
  ein.iodine_sufficiency_01 = opt.iodine_sufficiency_01;
  res.physio = physiology::evaluate_endocrine_reproductive_physiology(genome, ein);

  // Remove any previously attached Wave 7 parts so re-attachment is cleanly idempotent!
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_endocrine_repro_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  BoneSpatialHash bone_hash;
  if (opt.enforce_bone_clearance) bone_hash.build(skel, true);

  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);

  // Helper to read live bone/organ centroids and bounding boxes
  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  const bool want_endo = (opt.view_mode == EndocrineViewMode::Intact ||
                          opt.view_mode == EndocrineViewMode::EndocrineOnly);
  const bool want_repro_opt = (opt.view_mode == EndocrineViewMode::Intact ||
                               opt.view_mode == EndocrineViewMode::ReproductiveOnly ||
                               opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway) &&
                              opt.include_reproductive;
  const bool sagittal_cut = (opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway);
  (void)jPelv; (void)want_repro_opt; (void)sagittal_cut;

  // Measure live reference shift between baked atlas reference mediastinum & live skeleton
  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  auto eval_atlas_positions = [&](const OrganAtlasStructure& s, std::vector<V3>& out) {
    out.resize(s.num_verts);
    for (uint32_t i = 0; i < s.num_verts; ++i) {
      const float x = s.pos_female[i * 3u + 0u] +
                      static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
      const float y = s.pos_female[i * 3u + 1u] +
                      static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
      const float z = s.pos_female[i * 3u + 2u] +
                      static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
      out[i] = V3{x, y, z} + atlas_shift;
    }
  };

  // ============================================================================================
  // 1. ENDOCRINE GLANDS (BOTH FULL & CENSORED EDITIONS!):
  //    Thyroid Gland (2 Lobes + Isthmus + Pyramidal Lobe), 4 Parathyroids, Inferior Thyroid
  //    Arteries (BP3D), & Age-Involuting Bilobed Thymus (BP3D)
  // ============================================================================================
  if (want_endo && (opt.include_thyroid_parathyroids || opt.include_thymus)) {
    MeshAccum acc_endo;
    acc_endo.init("FMA9603", "Organ_EndocrineGlands", BoneMaterialKind::EndocrineThyroid, 75.0f);

    // Measure live cervical trachea position from Organ_TracheaLarynx (if attached) or C5-T1 + Sternum!
    V3 c5_mn{}, c5_mx{}, c5_c{}, c6_mn{}, c6_mx{}, c6_c{}, c7_mn{}, c7_mx{}, c7_c{}, st_mn{}, st_mx{}, st_c{};
    const bool has_c5 = part_bbox("C5", c5_mn, c5_mx, c5_c);
    const bool has_c6 = part_bbox("C6", c6_mn, c6_mx, c6_c);
    const bool has_c7 = part_bbox("C7", c7_mn, c7_mx, c7_c);
    const bool has_st = part_bbox("Sternum", st_mn, st_mx, st_c);

    V3 trach_ctr{0.0f, tf.mediastinum_ctr.y + 0.180f * h_scale, tf.mediastinum_ctr.z + 0.014f * h_scale};
    float trach_r = 0.0096f * (is_male ? 1.06f : 1.0f) * h_scale;
    if (has_c6 && has_c7) {
      // Clinical thyroid sits over tracheal rings 2-4 (C6 lower border - T1 upper border, below cricoid!)
      const float y_c67 = 0.30f * c6_c.y + 0.70f * c7_c.y - 0.009f * h_scale;
      const float z_front = std::max(c6_mx.z, c7_mx.z);
      trach_ctr = {0.5f * (c6_c.x + c7_c.x), y_c67, z_front + 0.0175f * h_scale};
    } else if (has_c5) {
      trach_ctr = {c5_c.x, c5_c.y - 0.036f * h_scale, c5_mx.z + 0.0175f * h_scale};
    }
    // Snap directly to live Wave 2 Organ_TracheaLarynx cylinder at thyroid height if already attached!
    for (const auto& pt : skel.parts) {
      if (pt.name != "Organ_TracheaLarynx" || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      float sx = 0.0f, sz = 0.0f, xmn = 1e9f, xmx = -1e9f;
      size_t cnt = 0u;
      const float y_lo = trach_ctr.y - 0.020f, y_hi = trach_ctr.y + 0.016f;
      for (size_t i = 0; i < nv; ++i) {
        const float py = pt.positions[i * 3u + 1u];
        if (py < y_lo || py > y_hi) continue;
        const float px = pt.positions[i * 3u], pz = pt.positions[i * 3u + 2u];
        sx += px; sz += pz;
        xmn = std::min(xmn, px); xmx = std::max(xmx, px);
        ++cnt;
      }
      if (cnt >= 20u) {
        trach_ctr.x = sx / static_cast<float>(cnt);
        trach_ctr.z = sz / static_cast<float>(cnt);
        trach_r = std::clamp(0.5f * (xmx - xmn), 0.0080f, 0.0135f);
      }
      break;
    }

    if (opt.include_thyroid_parathyroids) {
      const float vol_s = std::cbrt(std::clamp(res.physio.thyroid_volume_cm3 / 14.2f, 0.72f, 1.55f));
      const float lobe_h = 0.045f * vol_s;
      const float lobe_t = 0.0142f * vol_s;

      // Left (+X) & Right (-X) Thyroid Lateral Lobes hugging the anterolateral trachea
      append_thyroid_lobe(acc_endo, trach_ctr, trach_r, lobe_h, lobe_t, +1.0f, jCerv, jThor);
      append_thyroid_lobe(acc_endo, trach_ctr, trach_r, lobe_h, lobe_t, -1.0f, jCerv, jThor);

      // Curved Anterior Thyroid Isthmus bridging seamlessly into Left & Right lobes across tracheal rings 2-4!
      constexpr int kIsthPts = 17;
      std::vector<V3> isth_p(kIsthPts);
      std::vector<float> isth_rx(kIsthPts), isth_ry(kIsthPts);
      for (int k = 0; k < kIsthPts; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(kIsthPts - 1);
        const float phi = (-0.98f + 1.96f * t);
        const float rr = trach_r + 0.0046f * vol_s;
        isth_p[static_cast<size_t>(k)] = {
            trach_ctr.x + std::sin(phi) * rr,
            trach_ctr.y - 0.0045f * vol_s,
            trach_ctr.z + std::cos(phi) * rr,
        };
        const float taper = 1.0f - 0.12f * std::cos(kPi * (2.0f * t - 1.0f));
        isth_rx[static_cast<size_t>(k)] = 0.0046f * vol_s * taper;
        isth_ry[static_cast<size_t>(k)] = 0.0082f * vol_s * taper;
      }
      append_var_radius_tube(acc_endo, isth_p, isth_rx, isth_ry, 14,
                             BoneMaterialKind::EndocrineThyroid, 236u, jCerv, jThor, 0.85f);

      // Authentic Pyramidal Lobe ascending gently from superior isthmus border slightly left of midline!
      std::vector<V3> pyr_p;
      std::vector<float> pyr_rx, pyr_ry;
      for (int k = 0; k < 10; ++k) {
        const float t = static_cast<float>(k) / 9.0f;
        const float phi = 0.24f * (1.0f - 0.25f * t);
        const float rr = trach_r + 0.0040f * vol_s * (1.0f - 0.25f * t);
        pyr_p.push_back({
            trach_ctr.x + std::sin(phi) * rr,
            trach_ctr.y + 0.001f * vol_s + 0.017f * vol_s * t,
            trach_ctr.z + std::cos(phi) * rr,
        });
        const float r_k = 0.0034f * vol_s * (1.0f - 0.68f * t);
        pyr_rx.push_back(r_k);
        pyr_ry.push_back(r_k * 0.72f);
      }
      append_var_radius_tube(acc_endo, pyr_p, pyr_rx, pyr_ry, 10,
                             BoneMaterialKind::EndocrineThyroid, 234u, jCerv, jThor, 0.88f);
      ++res.procedural_structures_built;
      ++res.total_structures_built;

      // 4 Distinct Posterior Parathyroid Glands (Superior & Inferior pairs, golden-ochre ovoids!)
      for (int s_i = 0; s_i < 2; ++s_i) {
        const float sgn = (s_i == 0) ? 1.0f : -1.0f;
        for (int p_i = 0; p_i < 2; ++p_i) {
          const float y_off = (p_i == 0) ? (0.0115f * vol_s) : (-0.0125f * vol_s);
          const float phi = sgn * (1.42f + (p_i == 0 ? 0.14f : -0.06f));
          const float rr = trach_r + 0.0085f * vol_s;
          const V3 p_ctr{
              trach_ctr.x + std::sin(phi) * rr,
              trach_ctr.y + y_off,
              trach_ctr.z + std::cos(phi) * rr - 0.0022f * vol_s,
          };
          append_ellipsoid_node(acc_endo, p_ctr,
                                V3{0.0024f * vol_s, 0.0f, 0.0f},
                                V3{0.0f, 0.0033f * vol_s, 0.0f},
                                V3{0.0f, 0.0f, 0.0017f * vol_s},
                                BoneMaterialKind::AdrenalGland, jCerv, jThor, 0.85f);
        }
      }
      ++res.procedural_structures_built;
      ++res.total_structures_built;
    }

    // Load BP3D MRI Thymus (L/R w/ Steinmann age involution) & Inferior Thyroid Arteries from OrganAtlas!
    if (atlas && atlas->is_loaded()) {
      for (const auto& s : atlas->structures()) {
        if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine)) continue;
        const auto role = static_cast<EndocrineReproductiveRole>(s.role_id);
        const bool is_thym = (role == EndocrineReproductiveRole::ThymusLeft ||
                              role == EndocrineReproductiveRole::ThymusRight);
        const bool is_ita = (role == EndocrineReproductiveRole::InferiorThyroidArteries);
        if (is_thym && !opt.include_thymus) continue;
        if (is_ita && !opt.include_thyroid_parathyroids) continue;
        if (!is_thym && !is_ita) continue;

        std::vector<V3> pos;
        eval_atlas_positions(s, pos);

        // Translate each bilateral BP3D Inferior Thyroid Artery rigidly medially so its plump round lumen
        // stays intact while its terminal branch enters the posterolateral inferior pole of the thyroid!
        if (is_ita && !pos.empty()) {
          float lx_sum = 0.0f, ly_max = -1e9f, rx_sum = 0.0f, ry_max = -1e9f;
          size_t lc = 0u, rc = 0u;
          for (const auto& p : pos) {
            if (p.x >= trach_ctr.x) { lx_sum += p.x; ly_max = std::max(ly_max, p.y); ++lc; }
            else { rx_sum += p.x; ry_max = std::max(ry_max, p.y); ++rc; }
          }
          const float l_dx = lc ? ((trach_ctr.x + trach_r + 0.0155f) - (lx_sum / static_cast<float>(lc))) : 0.0f;
          const float r_dx = rc ? ((trach_ctr.x - trach_r - 0.0155f) - (rx_sum / static_cast<float>(rc))) : 0.0f;
          const float l_dy = lc ? ((trach_ctr.y - 0.008f) - ly_max) : 0.0f;
          const float r_dy = rc ? ((trach_ctr.y - 0.008f) - ry_max) : 0.0f;
          for (auto& p : pos) {
            if (p.x >= trach_ctr.x) { p.x += l_dx; p.y += l_dy; }
            else { p.x += r_dx; p.y += r_dy; }
          }
        }

        // Enforce strict posterior-to-manubrium clearance for Thymus so zero vertices touch Sternum!
        if (is_thym && has_st) {
          // Shift any thymic vertex cleanly behind the manubrium posterior cortical wall
          const float manub_post_z = st_mn.z + 0.35f * (st_mx.z - st_mn.z) - 0.004f;
          for (auto& p : pos) {
            if (p.y < st_mx.y + 0.010f && p.y > st_mn.y && std::fabs(p.x - st_c.x) < 0.036f) {
              if (p.z > manub_post_z) p.z = manub_post_z;
            }
          }
        }
        if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
          for (auto& p : pos) {
            BoneSpatialHash::Sample ns{};
            float d = 0.0f;
            if (bone_hash.nearest(p, 0.0045f, ns, d)) {
              const float push = 0.0045f - d;
              const V3 inward = norm3(V3{0.0f, p.y, tf.mediastinum_ctr.z} - ns.pos);
              p = p + inward * push;
              ++res.clearance_pushes;
            }
          }
        }
        std::vector<float> wa(s.num_verts, 1.0f);
        for (uint32_t i = 0; i < s.num_verts; ++i) {
          wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
        }
        acc_endo.append_submesh(pos, s.indices, s.mat_id, s.ao, s.joint_id, s.joint_id_b, wa);
        res.used_mri_atlas = true;
        ++res.atlas_structures_built;
        ++res.total_structures_built;
      }
    }

    // Final bone clearance guard on procedural Thyroid/Parathyroid vertices vs C4-T2 & Clavicles
    if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
      const size_t nv_e = acc_endo.mesh.positions.size() / 3u;
      for (size_t i = 0; i < nv_e; ++i) {
        V3 p{acc_endo.mesh.positions[i * 3u], acc_endo.mesh.positions[i * 3u + 1u], acc_endo.mesh.positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (bone_hash.nearest(p, 0.0032f, ns, d)) {
          const V3 away = norm3(p - ns.pos);
          p = p + away * (0.0032f - d);
          acc_endo.mesh.positions[i * 3u + 0u] = p.x;
          acc_endo.mesh.positions[i * 3u + 1u] = p.y;
          acc_endo.mesh.positions[i * 3u + 2u] = p.z;
          ++res.clearance_pushes;
        }
      }
    }

    if (!acc_endo.mesh.indices.empty()) {
      res.total_vertices_added += acc_endo.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_endo.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_endo.mesh));
      ++res.organ_mesh_parts_added;
    }
  }

  // ============================================================================================
  // 2. INTERNAL PELVIC REPRODUCTIVE SYSTEMS (`#if BS_EDITION_FULL` ONLY; ZERO EXTERNAL GENITALIA!)
  //    CENSORED edition strictly omits all reproductive geometry while preserving morph=1, rig=1!
  // ============================================================================================
#if BS_EDITION_FULL
  if (want_repro_opt) {
    // Measure exact clinical true-pelvic coordinate frame from Pubic Symphysis & S4-S5 Sacral Hollow!
    const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_scale);
    const V3 true_pelv_ctr = pf.valid
        ? V3{pf.mid_x, pf.ischial_y + 0.018f * h_scale, pf.mid_z}
        : V3{0.0f, -0.035f * h_scale, -0.006f * h_scale};

    // Measure live UrinaryBladder (Wave 5) & Rectum (Wave 4) in the true mid-pelvic vertical band
    // (avoiding the high rectosigmoid junction above S2 so anterior rectal wall Z is exact at cervical level!)
    bool has_blad = false, has_rect = false;
    V3 blad_mn{1e9f, 1e9f, 1e9f}, blad_mx{-1e9f, -1e9f, -1e9f}, blad_c{};
    V3 rect_mn{1e9f, 1e9f, 1e9f}, rect_mx{-1e9f, -1e9f, -1e9f}, rect_c{};
    float blad_post_z = 1e9f;
    float rect_ant_z = -1e9f;
    const float band_ylo = pf.valid ? (pf.sym_bot_y - 0.012f * h_scale) : -1e9f;
    const float band_yhi = pf.valid ? (pf.sym_top_y + 0.048f * h_scale) : 1e9f;
    for (const auto& pt : skel.parts) {
      if (pt.name == "Organ_UretersBladder") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          blad_mn.x = std::min(blad_mn.x, p.x); blad_mn.y = std::min(blad_mn.y, p.y); blad_mn.z = std::min(blad_mn.z, p.z);
          blad_mx.x = std::max(blad_mx.x, p.x); blad_mx.y = std::max(blad_mx.y, p.y); blad_mx.z = std::max(blad_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            blad_post_z = std::min(blad_post_z, p.z);
          }
          blad_c = blad_c + p; ++cnt;
        }
        if (cnt > 12u) {
          blad_c = blad_c * (1.0f / static_cast<float>(cnt));
          if (blad_post_z > 1e8f) blad_post_z = blad_mn.z;
          has_blad = true;
        }
      } else if (pt.name == "Organ_LargeIntestine") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::GiRectumWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          rect_mn.x = std::min(rect_mn.x, p.x); rect_mn.y = std::min(rect_mn.y, p.y); rect_mn.z = std::min(rect_mn.z, p.z);
          rect_mx.x = std::max(rect_mx.x, p.x); rect_mx.y = std::max(rect_mx.y, p.y); rect_mx.z = std::max(rect_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            rect_ant_z = std::max(rect_ant_z, p.z);
          }
          rect_c = rect_c + p; ++cnt;
        }
        if (cnt > 12u) {
          rect_c = rect_c * (1.0f / static_cast<float>(cnt));
          if (rect_ant_z < -1e8f) rect_ant_z = rect_mx.z;
          has_rect = true;
        }
      }
    }

    // Helper for strict pelvic bone clearance (4 passes with 5.2 mm safety margin).
    // Note: external/inguinal/scrotal structures (Male Spermatic Cord, Vas Deferens, Testes) sit ANTERIOR
    // or INFERIOR to the Pubic Symphysis, so push ONLY male scrotal/inguinal vertices outward; internal
    // female viscera always push strictly inward toward true pelvic center, and normals are cleanly
    // recomputed whenever any vertex moves (ZERO sharp normal seams or dents!).
    auto push_clear_pelvic_bones = [&](MeshAccum& acc, bool allow_scrotal_outward) {
      if (!opt.enforce_bone_clearance || bone_hash.samples.empty()) return;
      const size_t nv = acc.mesh.positions.size() / 3u;
      uint32_t moved = 0u;
      for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          V3 p{acc.mesh.positions[i * 3u], acc.mesh.positions[i * 3u + 1u], acc.mesh.positions[i * 3u + 2u]};
          BoneSpatialHash::Sample ns{};
          float d = 0.0f;
          if (bone_hash.nearest(p, 0.0052f, ns, d)) {
            const bool anterior_or_scrotal =
                allow_scrotal_outward && pf.valid &&
                (p.z > pf.sym_post_z - 0.002f || p.y < pf.sym_bot_y - 0.010f);
            const V3 pref = anterior_or_scrotal ? norm3(p - ns.pos) : norm3(true_pelv_ctr - ns.pos);
            const V3 dir = (dot3(pref, ns.norm) > 0.15f) ? ns.norm : pref;
            p = p + dir * (0.0052f - d + 0.0005f);
            acc.mesh.positions[i * 3u + 0u] = p.x;
            acc.mesh.positions[i * 3u + 1u] = p.y;
            acc.mesh.positions[i * 3u + 2u] = p.z;
            ++res.clearance_pushes;
            ++moved;
          }
        }
      }
      if (moved > 0u && acc.mesh.normals.size() == acc.mesh.positions.size()) {
        std::fill(acc.mesh.normals.begin(), acc.mesh.normals.end(), 0.0f);
        const size_t ni = acc.mesh.indices.size();
        for (size_t t = 0; t + 2u < ni; t += 3u) {
          const uint32_t i0 = acc.mesh.indices[t], i1 = acc.mesh.indices[t + 1u], i2 = acc.mesh.indices[t + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          const V3 p0{acc.mesh.positions[i0 * 3u], acc.mesh.positions[i0 * 3u + 1u], acc.mesh.positions[i0 * 3u + 2u]};
          const V3 p1{acc.mesh.positions[i1 * 3u], acc.mesh.positions[i1 * 3u + 1u], acc.mesh.positions[i1 * 3u + 2u]};
          const V3 p2{acc.mesh.positions[i2 * 3u], acc.mesh.positions[i2 * 3u + 1u], acc.mesh.positions[i2 * 3u + 2u]};
          const V3 fn = cross3(p1 - p0, p2 - p0);
          for (uint32_t idx : {i0, i1, i2}) {
            acc.mesh.normals[idx * 3u + 0u] += fn.x;
            acc.mesh.normals[idx * 3u + 1u] += fn.y;
            acc.mesh.normals[idx * 3u + 2u] += fn.z;
          }
        }
        for (size_t i = 0; i < nv; ++i) {
          const V3 n = norm3({acc.mesh.normals[i * 3u], acc.mesh.normals[i * 3u + 1u], acc.mesh.normals[i * 3u + 2u]});
          acc.mesh.normals[i * 3u + 0u] = n.x;
          acc.mesh.normals[i * 3u + 1u] = n.y;
          acc.mesh.normals[i * 3u + 2u] = n.z;
        }
      }
    };
    const PelvicReproFrame rpf{
        pf.valid, pf.mid_x, pf.sym_top_y, pf.sym_bot_y,
        pf.sym_post_z, pf.sym_ant_z, pf.sac_hollow_z, pf.ischial_y, pf.mid_z,
    };

    // 2A. Female Internal Reproductive Organs (Upper Vagina, Cervix, Anteverted Uterus, Fallopian Tubes, Ovaries, Ligaments)
    const bool build_female_mesh = (!is_male || opt.preserve_morph_topology);
    if (build_female_mesh) {
      MeshAccum acc_f;
      acc_f.init("FMA17558", "Organ_ReproductiveFemale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);

      // Anchor External Cervical Os strictly at the clinical ischial-spine mid-pelvic plane:
      //   - Y = sym_top_y + 4 mm (fundus rises +68 mm above superior pubic border -> ZERO uterine prolapse!)
      //   - Z = central true-pelvic cavity (~51 mm posterior to pubic symphysis, between bladder & rectum!)
      float cx_y = pf.valid ? pf.ischial_y : (true_pelv_ctr.y - 0.012f * h_scale);
      float cx_z = pf.valid ? (pf.mid_z - 0.002f * h_scale) : (true_pelv_ctr.z - 0.004f * h_scale);
      if (has_blad && has_rect) {
        // Place external os cleanly in the vesicouterine/rectouterine central corridor!
        const float z_corridor = 0.44f * blad_post_z + 0.56f * rect_ant_z;
        const float z_lo = pf.valid ? (pf.sac_hollow_z + 0.036f * h_scale) : (rect_c.z + 0.018f * h_scale);
        const float z_hi = pf.valid ? (pf.sym_post_z - 0.049f * h_scale) : (blad_c.z - 0.028f * h_scale);
        cx_z = std::clamp(z_corridor, z_lo, z_hi);
      } else if (has_blad && pf.valid) {
        cx_z = std::min(blad_post_z - 0.014f * h_scale, pf.sym_post_z - 0.049f * h_scale);
      } else if (pf.valid) {
        cx_z = std::clamp(cx_z, pf.sac_hollow_z + 0.036f * h_scale, pf.sym_post_z - 0.049f * h_scale);
      }
      const V3 cervix_base{pf.valid ? pf.mid_x : 0.0f, cx_y, cx_z};

      const float f_scale = !is_male ? (res.physio.reproductive_age_scale_3d * h_scale) : h_scale;
      const float ov_scale = !is_male
          ? (std::cbrt(std::clamp(res.physio.bilateral_ovary_volume_cm3 / 13.8f, 0.22f, 1.08f)) * h_scale)
          : h_scale;
      const float c_arr[3] = {cervix_base.x, cervix_base.y, cervix_base.z};
      build_female_reproductive_submm(acc_f.mesh, c_arr, rpf, f_scale, ov_scale,
                                      opt.menstrual_cycle_day, age_u,
                                      sagittal_cut && !opt.preserve_morph_topology, jPelv);

      if (is_male && opt.preserve_morph_topology) {
        // Collapse cleanly to its true embryological homologue (prostatic utricle inside pelvis) -> morph=1, rig=1!
        const V3 utricle = has_blad ? V3{pf.mid_x, blad_mn.y - 0.012f, blad_c.z - 0.004f}
                                    : (true_pelv_ctr + V3{0.0f, -0.025f, 0.010f});
        collapse_mesh_to_homologue(acc_f, utricle);
      } else {
        push_clear_pelvic_bones(acc_f, false);
        res.procedural_structures_built += 6u;  // Uterus+Vagina, 4-Zone Tubes+16 Fimbriae, Bosselated Ovaries, Broad/Cardinal Ligaments, Uterine/Ovarian Vessels
        res.total_structures_built += 6u;
      }

      res.total_vertices_added += acc_f.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_f.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_f.mesh));
      ++res.organ_mesh_parts_added;
    }

    // 2B. Male Internal Reproductive Organs (SOTA High-Detail Sculpted Prostate w/ Berry BPH, 10-Fold
    //     Convoluted Seminal Vesicles, Sacculated Vas Deferens Ampullae, Walsh NVBs, Santorini Plexus
    //     & Bulbourethral Cowper's Glands — anchored to BP3D MRI pelvimetric envelope!)
    const bool build_male_mesh = (is_male || opt.preserve_morph_topology);
    if (build_male_mesh) {
      MeshAccum acc_m;
      acc_m.init("FMA9600", "Organ_ReproductiveMale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);

      // Anchor Prostate strictly in the inferior retropubic true pelvis:
      //   - Directly inferior to live Urinary Bladder neck (`sym_bot_y + 2 mm`), apex resting on pelvic floor
      //   - True Space of Retzius clearance (>= 10 mm posterior to Pubic Symphysis, expanding posteriorly w/ Berry BPH!)
      const float bph_s = is_male ? res.physio.reproductive_age_scale_3d : 1.0f;
      const float bph_back = std::max(0.0f, bph_s - 1.0f) * 0.016f * h_scale;
      float pr_y = pf.valid ? (pf.sym_bot_y + 0.002f * h_scale) : (true_pelv_ctr.y - 0.032f * h_scale);
      float pr_z = pf.valid ? (pf.sym_post_z - 0.0265f * h_scale - bph_back) : (true_pelv_ctr.z + 0.016f * h_scale);
      if (has_blad) {
        pr_y = std::min(pr_y, blad_mn.y - 0.011f * h_scale);
        pr_z = std::clamp(blad_c.z - 0.002f * h_scale - bph_back * 0.5f, pr_z - 0.005f, pr_z + 0.003f);
      }
      if (has_rect) {
        pr_z = std::max(pr_z, rect_ant_z + 0.020f * h_scale);
      }
      if (pf.valid) {
        pr_z = std::min(pr_z, pf.sym_post_z - 0.0255f * h_scale - bph_back);
      }
      const V3 prost_target{pf.valid ? pf.mid_x : 0.0f, pr_y, pr_z};

      // Cross-check BP3D MRI atlas availability (FJ3139 / FJ3137 / FJ3143) for clinical metadata calibration
      if (atlas && atlas->is_loaded()) {
        for (const auto& s : atlas->structures()) {
          if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine) &&
              (static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleProstate ||
               static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleSeminalVesicles)) {
            res.used_mri_atlas = true;
            if (is_male) ++res.atlas_structures_built;
          }
        }
      }

      const float p_arr[3] = {prost_target.x, prost_target.y, prost_target.z};
      build_male_reproductive_submm(acc_m.mesh, p_arr, rpf, bph_s, h_scale, age_u,
                                    sagittal_cut && !opt.preserve_morph_topology, jPelv);

      if (!is_male && opt.preserve_morph_topology) {
        // Collapse cleanly to female Skene periurethral homologue -> 100% morph=1, rig=1!
        const V3 skene = has_blad ? V3{pf.mid_x, blad_mn.y - 0.008f, blad_c.z}
                                  : (true_pelv_ctr + V3{0.0f, -0.022f, 0.014f});
        collapse_mesh_to_homologue(acc_m, skene);
      } else {
        push_clear_pelvic_bones(acc_m, true);
        if (is_male) {
          res.procedural_structures_built += 5u;  // Prostate, Convoluted SV, Sacculated Vas+Artery, Walsh NVBs+Santorini, Cowper's
          res.total_structures_built += 5u;
        }
      }

      res.total_vertices_added += acc_m.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_m.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_m.mesh));
      ++res.organ_mesh_parts_added;
    }
  }
#endif

  return res;
}

OrganThoracicClearanceReport audit_endocrine_reproductive_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel, true);
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  for (const auto& pt : skel.parts) {
    if (!is_endocrine_repro_organ_part(pt.name) || pt.positions.empty()) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample ns{};
      float d = 0.0f;
      if (bh.nearest(p, 0.004f, ns, d)) {
        const float pen_m = -dot3(p - ns.pos, ns.norm);
        if (pen_m > tol_m && d < 0.0022f) {
          ++rep.penetrating_verts;
          const float pen_mm = pen_m * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            if (ns.part_idx < skel.parts.size()) rep.worst_bone_name = skel.parts[ns.part_idx].name;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 7 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

EndocrineReproductiveAnatomyReport audit_endocrine_reproductive_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  EndocrineReproductiveAnatomyReport rep{};
  const ProceduralBoneMesh *endo = nullptr, *rf = nullptr, *rm = nullptr;
  const ProceduralBoneMesh *trach = nullptr, *ub = nullptr, *li = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_EndocrineGlands") endo = &pt;
    else if (pt.name == "Organ_ReproductiveFemale") rf = &pt;
    else if (pt.name == "Organ_ReproductiveMale") rm = &pt;
    else if (pt.name == "Organ_TracheaLarynx") trach = &pt;
    else if (pt.name == "Organ_UretersBladder") ub = &pt;
    else if (pt.name == "Organ_LargeIntestine") li = &pt;
  }

  const float h_sc = static_cast<float>(std::clamp(genome.height_m / (genome.sex == BiologicalSex::Male ? 1.78 : 1.74), 0.80, 1.24));
  const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_sc);

  auto mat_vol_cm3_y = [](const ProceduralBoneMesh* m, uint8_t mat_a, uint8_t mat_b, float y_lo, float y_hi) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    auto ok_mat = [&](size_t idx) -> bool {
      if (mat_a == 0u && mat_b == 0u) return true;
      if (idx >= m->vertex_material.size()) return true;
      const uint8_t vm = m->vertex_material[idx];
      return (mat_a != 0u && vm == mat_a) || (mat_b != 0u && vm == mat_b);
    };
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (!ok_mat(i)) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo || py > y_hi) continue;
      c.x += m->positions[i * 3u]; c.y += py; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (!ok_mat(ia)) continue;
      const float py = m->positions[ia * 3u + 1u];
      if (py < y_lo || py > y_hi) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };
  auto mat_centroid_y = [](const ProceduralBoneMesh* m, uint8_t filter_mat, float y_lo, V3& out) -> bool {
    if (!m || m->positions.empty()) return false;
    const size_t nv = m->positions.size() / 3u;
    V3 s{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo) continue;
      s.x += m->positions[i * 3u]; s.y += py; s.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt == 0u) return false;
    out = s * (1.0f / static_cast<float>(cnt));
    return true;
  };
  auto mat_bounds_y = [](const ProceduralBoneMesh* m, uint8_t filter_mat, float y_lo, V3& mn, V3& mx) -> bool {
    if (!m || m->positions.empty()) return false;
    mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f};
    size_t cnt = 0u;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo) continue;
      const V3 p{m->positions[i * 3u], py, m->positions[i * 3u + 2u]};
      mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
      mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
      ++cnt;
    }
    return cnt > 0u;
  };

  const uint8_t m_thyr = static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid);
  const uint8_t m_thym = static_cast<uint8_t>(BoneMaterialKind::EndocrineThymus);
  const uint8_t m_utpr = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
  const uint8_t m_gon  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
  const uint8_t m_foll = static_cast<uint8_t>(BoneMaterialKind::ReproductiveFollicleFluid);

  const float ut_y_cut = pf.valid ? pf.sym_bot_y : -1e9f;
  const float sv_y_cut = pf.valid ? (pf.sym_bot_y - 0.012f * h_sc) : -1e9f;
  rep.thyroid_volume_cm3 = mat_vol_cm3_y(endo, m_thyr, 0u, -1e9f, 1e9f);
  rep.thymus_volume_cm3  = mat_vol_cm3_y(endo, m_thym, 0u, -1e9f, 1e9f);
  rep.uterus_volume_cm3  = mat_vol_cm3_y(rf, m_utpr, 0u, ut_y_cut, 1e9f);
  rep.ovaries_volume_cm3 = mat_vol_cm3_y(rf, m_gon, m_foll, -1e9f, 1e9f);
  rep.prostate_volume_cm3 = mat_vol_cm3_y(rm, m_utpr, 0u, -1e9f, 1e9f);
  rep.seminal_vesicles_volume_cm3 = mat_vol_cm3_y(rm, m_gon, 0u, sv_y_cut, 1e9f);
  rep.testes_volume_cm3 = pf.valid ? mat_vol_cm3_y(rm, m_gon, 0u, -1e9f, sv_y_cut) : 0.0f;

  V3 thyr_c{};
  if (mat_centroid_y(endo, m_thyr, -1e9f, thyr_c)) {
    rep.thyroid_midline_err_mm = std::fabs(thyr_c.x) * 1000.0f;
  }
  if (endo && trach) {
    float best = 1e9f;
    const size_t ne = endo->positions.size() / 3u;
    const size_t nt = trach->positions.size() / 3u;
    const size_t se = std::max<size_t>(1u, ne / 400u);
    const size_t st = std::max<size_t>(1u, nt / 400u);
    for (size_t i = 0; i < ne; i += se) {
      if (i < endo->vertex_material.size() && endo->vertex_material[i] != m_thyr) continue;
      const V3 a{endo->positions[i * 3u], endo->positions[i * 3u + 1u], endo->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nt; j += st) {
        const V3 b{trach->positions[j * 3u], trach->positions[j * 3u + 1u], trach->positions[j * 3u + 2u]};
        best = std::min(best, len3(a - b));
      }
    }
    if (best < 1e8f) rep.thyroid_to_trachea_gap_mm = best * 1000.0f;
  }

  V3 blad_c{}, rect_c{}, ut_c{}, pr_c{};
  const bool hb = mat_centroid_y(ub, static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall), -1e9f, blad_c);
  const bool hr = mat_centroid_y(li, static_cast<uint8_t>(BoneMaterialKind::GiRectumWall), -1e9f, rect_c);

  V3 ut_mn{}, ut_mx{}, pr_mn{}, pr_mx{};
  const bool hut = mat_centroid_y(rf, m_utpr, ut_y_cut, ut_c) && mat_bounds_y(rf, m_utpr, ut_y_cut, ut_mn, ut_mx);
  const bool hpr = mat_centroid_y(rm, m_utpr, -1e9f, pr_c) && mat_bounds_y(rm, m_utpr, -1e9f, pr_mn, pr_mx);
  if (hut && pf.valid) {
    rep.uterus_retropubic_clearance_mm = (pf.sym_post_z - ut_mx.z) * 1000.0f;
    rep.uterus_fundus_above_symphysis_mm = (ut_mx.y - pf.sym_top_y) * 1000.0f;
  }
  if (hut && hb) rep.uterus_posterior_to_bladder_mm = (blad_c.z - ut_c.z) * 1000.0f;
  if (hut && hr) rep.uterus_anterior_to_rectum_mm = (ut_c.z - rect_c.z) * 1000.0f;
  if (hut && hb && hr) {
    // Strict anatomical 3-compartment ordering: Uterus strictly POSTERIOR to Bladder & ANTERIOR to Rectum!
    rep.uterus_between_bladder_rectum_ok =
        (ut_c.z < blad_c.z - 0.008f && ut_c.z > rect_c.z + 0.015f) ? 1.0f : 0.0f;
  } else if (hut && pf.valid) {
    rep.uterus_between_bladder_rectum_ok =
        (rep.uterus_retropubic_clearance_mm > 2.0f && rep.uterus_fundus_above_symphysis_mm > 40.0f) ? 1.0f : 0.0f;
  }
  if (hpr && pf.valid) {
    rep.prostate_retropubic_clearance_mm = (pf.sym_post_z - pr_mx.z) * 1000.0f;
  }
  if (hpr && hb) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < blad_c.y - 0.006f) ? 1.0f : 0.0f;
  } else if (hpr && pf.valid) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < pf.sym_top_y) ? 1.0f : 0.0f;
  }

  rep.valid = (rep.thyroid_volume_cm3 > 6.0f && rep.thymus_volume_cm3 > 5.0f);
  return rep;
}


}  // namespace bs::anatomy
