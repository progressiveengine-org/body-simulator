// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Public Phase 6A entry points. `attach_adipose_fascia_to_skeleton` prepares the physiological
 * state, the live substrate grid, the anatomical anchors and the accumulated layer meshes, then
 * drives every layer seam in anatomical order. `audit_adipose_fascia_anatomy` reports substrate
 * conformality, muscle/bone clearances and mammary / perineal projection measurements.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/adipose/adipose_common.h"

#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
using namespace adipose_detail;

AdiposeFasciaResult attach_adipose_fascia_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const AdiposeFasciaOptions& opt) {
  AdiposeFasciaResult res{};
  res.physio = physiology::evaluate_adipose_fascia_physiology(genome, opt.physio_in);

  // Idempotent clean-up of any previous Phase 6A layers
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_adipose_or_fascia_part(p.name); }),
      skel.parts.end());

  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));

  // Build FULL-RESOLUTION 3D Spatial-Hash Live Musculoskeletal & Organ Substrate Grid!
  LiveSubstrateGrid grid;
  grid.build(skel, rig, h_sc);
  res.conformed_to_live_muscles = grid.has_live_muscles;

  auto get_bb = [&](const std::string& nm) -> const PartBBox* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &it->second : nullptr;
  };

  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  const uint8_t j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  const uint8_t j_md = static_cast<uint8_t>(RigJointId::Mandible);

  const PartBBox* bb_head  = get_bb("Head");
  const PartBBox* bb_jaw   = get_bb("Jaw");
  const PartBBox* bb_stern = get_bb("Sternum");
  const PartBBox* bb_sac   = get_bb("Sacrum");
  const PartBBox* bb_sym   = get_bb("PubicSymphysisFibrocartilage");
  const PartBBox* bb_t5    = get_bb("T5");
  const PartBBox* bb_t12   = get_bb("T12");
  const PartBBox* bb_l3    = get_bb("L3");

  const V3 head_c = bb_head ? bb_head->ctr : V3{0.0f, 1.620f * h_sc, 0.010f * h_sc};
  const V3 jaw_c  = bb_jaw  ? bb_jaw->ctr  : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
  const V3 stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmax.z}
                                : V3{0.0f, 1.390f * h_sc, 0.068f * h_sc};
  const V3 stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmax.z}
                                : V3{0.0f, 1.230f * h_sc, 0.085f * h_sc};
  const V3 sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, 0.935f * h_sc, -0.065f * h_sc};
  const V3 sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, 0.875f * h_sc,  0.064f * h_sc};
  const V3 pelv_c{0.0f, 0.5f * (sac_c.y + sym_c.y), 0.5f * (sac_c.z + sym_c.z)};

  const float t12_y = bb_t12 ? bb_t12->ctr.y : (1.145f * h_sc);
  const float l3_y  = bb_l3  ? bb_l3->ctr.y  : (1.055f * h_sc);
  (void)bb_t5;

  const bool m_full  = (opt.view_mode == AdiposeFasciaViewMode::FullBody);
  const bool m_hemi  = (opt.view_mode == AdiposeFasciaViewMode::HemisectedDissection);
  const bool m_mcut  = (opt.view_mode == AdiposeFasciaViewMode::MammaryCutaway);
  const bool m_peri  = (opt.view_mode == AdiposeFasciaViewMode::PerinealFocus);
  const bool do_fas  = opt.include_deep_fascia &&
                       (m_full || m_hemi || m_peri || opt.view_mode == AdiposeFasciaViewMode::DeepFasciaOnly);
  const bool do_fac  = opt.include_facial_pads &&
                       (m_full || m_hemi || opt.view_mode == AdiposeFasciaViewMode::FacialPadsFocus);
  const bool do_tor  = opt.include_torso_sat && (m_full || m_hemi || m_mcut || m_peri);
  const bool do_mam  = opt.include_mammary_cooper && (m_full || m_hemi || m_mcut);
  const bool do_str  = opt.include_structural_visceral_pads &&
                       (m_full || opt.view_mode == AdiposeFasciaViewMode::StructuralPadsOnly);
  const bool do_lmb  = opt.include_limbs_gluteal_sat && (m_full || m_hemi || m_mcut || m_peri);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const bool do_per  = opt.include_perineal_genital && (m_full || m_peri);
#endif

  const float fas_thick = res.physio.deep_fascia_thickness_mm * 0.001f;
  const auto& sat = res.physio.sat_mm;

  TissueMeshAccum acc_fas, acc_fac, acc_tor, acc_mam, acc_str, acc_lmb;
  acc_fas.init("FMA20394", "Fascia_DeepInvesting",          BoneMaterialKind::DeepFasciaAponeurosis, 58.0f);
  acc_fac.init("FMA59763", "Adipose_FacialPads",            BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_tor.init("FMA77663", "Adipose_TorsoSubcutaneous",     BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
  acc_mam.init("FMA9601",  "Adipose_MammaryCooper",         BoneMaterialKind::SubcutaneousAdipose,  -75.0f);
  acc_str.init("FMA14069", "Adipose_StructuralVisceralPads",BoneMaterialKind::VisceralAdipose,      -88.0f);
  acc_lmb.init("FMA77664", "Adipose_LimbsGluteal",          BoneMaterialKind::SubcutaneousAdipose,  -95.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  TissueMeshAccum acc_per;
  acc_per.init("FMA20462", "Adipose_PerinealGenital",       BoneMaterialKind::SubcutaneousAdipose,  -82.0f);
#endif

  // Precompute physiological mammary contour parameters once so BOTH the unified SAT manifold
  // AND `Adipose_MammaryCooper` (internal 16-lobe acinar glandular tree + 12 webbed Cooper
  // ligaments!) share exact live anatomical coordinates with ZERO seams and ZERO poke-through!
  const float vol_m3 = res.physio.mammary_vol_cm3_side * 1e-6f;
  const float mam_rx = is_male ? (0.018f * h_sc) : std::clamp(std::cbrt(vol_m3 * 1.48f) * 0.94f, 0.056f * h_sc, 0.094f * h_sc);
  const float mam_ry = is_male ? (0.016f * h_sc) : (mam_rx * 1.06f);
  const float mam_proj = is_male ? (0.0f) : std::clamp(std::cbrt(vol_m3 * 1.48f) * 0.68f, 0.032f * h_sc, 0.072f * h_sc);
  const float ptosis_m = is_male ? 0.0f : (res.physio.mammary_ptosis_mm * 0.001f);
  const float gland_sc = std::clamp(0.46f + 0.54f * (res.physio.mammary_fibroglandular_frac / 0.62f), 0.36f, 1.04f);
  // Clinical Avsar (2010) / Westreich (1997) fallback nipple position (y ~ 124 cm @ 1.74 m female,
  // 4th-5th intercostal space); overridden dynamically from live sculpted `pts_sat_intact` below!
  float mam_y_ctr = is_male ? (1.305f * h_sc) : (1.242f * h_sc - ptosis_m * 0.36f);
  float mam_x_off = (is_male ? 0.092f : 0.088f) * h_sc;
  bool used_standing_benv2 = false;

  // The 45/55 gravity-draped breast elevation field, the preserved intact `pts_sat_intact`
  // snapshot and the sanitized `pr_clean_saved` topology now travel through `EnvelopeContext`
  // (`adipose_common.h`) so the SAT, mammary and perineal seams share them without copies.
  // Pack the anatomical anchors and every shared accumulator into the orchestration context so each
  // layer seam can re-declare the historic local names verbatim on entry.
  AttachContext ctx{};
  ctx.skel = &skel;
  ctx.genome = &genome;
  ctx.opt = &opt;
  ctx.res = &res;
  ctx.grid = &grid;
  ctx.pm = &pm;
  ctx.rig = &rig;
  ctx.sat = &sat;
  ctx.is_male = is_male;
  ctx.h_sc = h_sc;
  ctx.age_y = age_y;
  ctx.j_pe = j_pe;
  ctx.j_lu = j_lu;
  ctx.j_th = j_th;
  ctx.j_cv = j_cv;
  ctx.j_cr = j_cr;
  ctx.j_md = j_md;
  ctx.head_c = head_c;
  ctx.jaw_c = jaw_c;
  ctx.stern_top = stern_top;
  ctx.stern_bot = stern_bot;
  ctx.sym_c = sym_c;
  ctx.pelv_c = pelv_c;
  ctx.t12_y = t12_y;
  ctx.l3_y = l3_y;
  ctx.m_full = m_full;
  ctx.m_hemi = m_hemi;
  ctx.m_mcut = m_mcut;
  ctx.m_peri = m_peri;
  ctx.do_fas = do_fas;
  ctx.do_fac = do_fac;
  ctx.do_tor = do_tor;
  ctx.do_mam = do_mam;
  ctx.do_str = do_str;
  ctx.do_lmb = do_lmb;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  ctx.do_per = do_per;
#endif
  ctx.fas_thick = fas_thick;
  ctx.acc_fas = &acc_fas;
  ctx.acc_fac = &acc_fac;
  ctx.acc_tor = &acc_tor;
  ctx.acc_mam = &acc_mam;
  ctx.acc_str = &acc_str;
  ctx.acc_lmb = &acc_lmb;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  ctx.acc_per = &acc_per;
#endif
  ctx.mam_rx = mam_rx;
  ctx.mam_ry = mam_ry;
  ctx.mam_proj = mam_proj;
  ctx.ptosis_m = ptosis_m;
  ctx.gland_sc = gland_sc;
  ctx.mam_x_off = mam_x_off;
  ctx.mam_y_ctr = mam_y_ctr;
  ctx.used_standing_benv2 = used_standing_benv2;

  // Ordered synthesis: manifold spine (fascia + SAT) -> mammary -> facial -> structural -> assembly.
  EnvelopeContext env{};
  attach_standing_envelope(ctx, env);
  build_mammary_glandular_tree(ctx, env);
  build_facial_fat_compartments(ctx);
  build_structural_visceral_pads(ctx);
  assemble_adipose_layer_meshes(ctx, env);
  return res;
}


AdiposeFasciaAuditReport audit_adipose_fascia_anatomy(const ProceduralSkeleton& skel) {
  AdiposeFasciaAuditReport rep{};
  const auto pm = index_all_parts(skel);
  const auto rig = extract_ct_skeleton_rig(skel);

  auto find_part = [&](const char* nm) -> const ProceduralBoneMesh* {
    const auto it = pm.find(nm);
    return (it != pm.end() && it->second.ok) ? &skel.parts[it->second.part_idx] : nullptr;
  };

  for (const auto& pt : skel.parts) {
    if (pt.positions.empty()) continue;
    if (pt.name.rfind("Fascia_", 0) == 0) ++rep.fascia_layer_count;
    if (pt.name.rfind("Adipose_", 0) == 0) ++rep.adipose_layer_count;
  }

  if (const auto* tor = find_part("Adipose_TorsoSubcutaneous")) {
    const size_t nv = tor->positions.size() / 3u;
    if (nv > 0u) {
      constexpr size_t kBlock = 2048u;
      const size_t nb = (nv + kBlock - 1u) / kBlock;
      std::vector<double> blk_sr(nb, 0.0);
      bs::parallel_for(
          0u, nb,
          [&](size_t b) {
            const size_t i0 = b * kBlock;
            const size_t i1 = std::min(nv, i0 + kBlock);
            double loc_sr = 0.0;
            for (size_t i = i0; i < i1; ++i) {
              const float x = tor->positions[i * 3u];
              const float z = tor->positions[i * 3u + 2u];
              loc_sr += std::sqrt(x * x + z * z);
            }
            blk_sr[b] = loc_sr;
          },
          1u);
      double sr = 0.0;
      for (double v : blk_sr) sr += v;
      rep.torso_mean_outer_radius_mm = static_cast<float>((sr / static_cast<double>(nv)) * 1000.0);
    }
  }

  if (const auto* lmb = find_part("Adipose_LimbsGluteal")) {
    const uint8_t j_arm_l = static_cast<uint8_t>(RigJointId::UpperArmL);
    const uint8_t j_thg_l = static_cast<uint8_t>(RigJointId::ThighL);
    const V3 p_sh{rig.joints[j_arm_l].pivot[0], rig.joints[j_arm_l].pivot[1], rig.joints[j_arm_l].pivot[2]};
    const V3 p_el{rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[0],
                  rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[1],
                  rig.joints[static_cast<size_t>(RigJointId::ForearmL)].pivot[2]};
    const V3 p_hp{rig.joints[j_thg_l].pivot[0], rig.joints[j_thg_l].pivot[1], rig.joints[j_thg_l].pivot[2]};
    const V3 p_kn{rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[0],
                  rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[1],
                  rig.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot[2]};
    const V3 arm_ax = norm3(p_el - p_sh);
    const V3 thg_ax = norm3(p_kn - p_hp);
    const float arm_len = std::max(0.15f, len3(p_el - p_sh));
    const float thg_len = std::max(0.20f, len3(p_kn - p_hp));

    const size_t nv = std::min(lmb->positions.size() / 3u, lmb->vertex_joint_id.size());
    if (nv > 0u) {
      constexpr size_t kBlock = 2048u;
      const size_t nb = (nv + kBlock - 1u) / kBlock;
      struct LimbAcc {
        double sr_arm = 0.0;
        double sr_thg = 0.0;
        size_t n_arm = 0u;
        size_t n_thg = 0u;
      };
      std::vector<LimbAcc> blk_acc(nb);
      bs::parallel_for(
          0u, nb,
          [&](size_t b) {
            const size_t i0 = b * kBlock;
            const size_t i1 = std::min(nv, i0 + kBlock);
            LimbAcc la{};
            for (size_t i = i0; i < i1; ++i) {
              const uint8_t j = lmb->vertex_joint_id[i];
              const V3 p{lmb->positions[i * 3u], lmb->positions[i * 3u + 1u], lmb->positions[i * 3u + 2u]};
              if (j == j_arm_l) {
                const float t = dot3(p - p_sh, arm_ax);
                if (t > 0.15f * arm_len && t < 0.85f * arm_len) {
                  const V3 d = (p - p_sh) - arm_ax * t;
                  la.sr_arm += len3(d);
                  ++la.n_arm;
                }
              } else if (j == j_thg_l) {
                const float t = dot3(p - p_hp, thg_ax);
                if (t > 0.15f * thg_len && t < 0.85f * thg_len) {
                  const V3 d = (p - p_hp) - thg_ax * t;
                  la.sr_thg += len3(d);
                  ++la.n_thg;
                }
              }
            }
            blk_acc[b] = la;
          },
          1u);
      double sr_arm = 0.0, sr_thg = 0.0;
      size_t n_arm = 0u, n_thg = 0u;
      for (const auto& la : blk_acc) {
        sr_arm += la.sr_arm;
        sr_thg += la.sr_thg;
        n_arm += la.n_arm;
        n_thg += la.n_thg;
      }
      if (n_arm > 0u) rep.upper_arm_mean_outer_radius_mm = static_cast<float>((sr_arm / static_cast<double>(n_arm)) * 1000.0);
      if (n_thg > 0u) rep.thigh_mean_outer_radius_mm = static_cast<float>((sr_thg / static_cast<double>(n_thg)) * 1000.0);
    }
  }

  auto z_span_mm = [](const ProceduralBoneMesh& m) -> float {
    const size_t nv = m.positions.size() / 3u;
    if (nv == 0u) return 0.0f;
    constexpr size_t kBlock = 4096u;
    const size_t nb = (nv + kBlock - 1u) / kBlock;
    std::vector<float> bmin(nb, 1e9f);
    std::vector<float> bmax(nb, -1e9f);
    bs::parallel_for(
        0u, nb,
        [&](size_t b) {
          const size_t i0 = b * kBlock;
          const size_t i1 = std::min(nv, i0 + kBlock);
          float lo = 1e9f, hi = -1e9f;
          for (size_t i = i0; i < i1; ++i) {
            const float z = m.positions[i * 3u + 2u];
            lo = std::min(lo, z);
            hi = std::max(hi, z);
          }
          bmin[b] = lo;
          bmax[b] = hi;
        },
        1u);
    float zmin = 1e9f, zmax = -1e9f;
    for (size_t b = 0u; b < nb; ++b) {
      zmin = std::min(zmin, bmin[b]);
      zmax = std::max(zmax, bmax[b]);
    }
    return (zmax > zmin) ? ((zmax - zmin) * 1000.0f) : 0.0f;
  };

  if (const auto* mam = find_part("Adipose_MammaryCooper")) {
    const float span = z_span_mm(*mam);
    if (span > 0.0f) rep.mammary_anterior_projection_mm = span;
  }

  if (const auto* per = find_part("Adipose_PerinealGenital")) {
    const float span = z_span_mm(*per);
    if (span > 0.0f) rep.perineal_anterior_projection_mm = span;
  }

  if (const auto* str = find_part("Adipose_StructuralVisceralPads")) {
    if (const auto* pat = find_part("Patella_L")) {
      rep.hoffa_knee_gap_mm = min_dist_between_parts_mm(*str, *pat);
    }
    if (const auto* kid = find_part("Organ_Kidneys")) {
      rep.perirenal_kidney_gap_mm = min_dist_between_parts_mm(*str, *kid);
    }
    if (const auto* cal = find_part("Cal_L")) {
      rep.heel_calcaneus_gap_mm = min_dist_between_parts_mm(*str, *cal);
    }
  }

  rep.valid = (rep.fascia_layer_count >= 1u && rep.adipose_layer_count >= 1u &&
               rep.torso_mean_outer_radius_mm >= 90.0f);
  return rep;
}

}  // namespace bs::anatomy
