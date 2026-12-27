// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `COMPLEMENT 1A` of the clinical myology atlas (`BMYO0001`) HeadNeck path: skull-conformal
 * epicranial galea + occipitofrontalis, the anatomical 5-part nasal hyaline cartilage complex,
 * Gullstrand-metric bilateral eyeballs, and the 360-degree globe-draped Orbicularis Oculi.
 * Every numeric expression is preserved verbatim from the monolithic `muscle_system.cpp`.
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/muscles/muscle_common.h"
#include "anatomy/muscles/muscle_atlas_face_common.h"

namespace bs::anatomy::muscle_detail {

FacialScaffold::FacialScaffold(MuscleBuildContext& build_ctx)
    : ctx(build_ctx), hm(build_ctx.rmeshes[0]) {
  hd = ctx.get_b("Head");
  jaw = ctx.get_b("Jaw");
  j_cr = static_cast<uint8_t>(RigJointId::Cranium);
  j_jaw = static_cast<uint8_t>(RigJointId::Mandible);
  if (!hd) return;  // No live skull in this skeleton: the facial complement is skipped.
  sk_grid.add_bone(hd, false);
  sk_grid.add_bone(jaw, true);
  if (const BoneIndex* ud = ctx.get_b("UpperDentition16")) sk_grid.add_bone(ud, false);
  if (const BoneIndex* ld = ctx.get_b("LowerDentition16")) sk_grid.add_bone(ld, true);

  float nasal_mid_x = hd->center.x;
  {
    const auto& hp = hd->mesh->positions;
    const size_t hnv = hp.size() / 3u;
    float nz_max = -1e9f;
    for (size_t i = 0; i < hnv; ++i) {
      const float x = hp[i * 3u + 0u];
      const float y = hp[i * 3u + 1u];
      const float z = hp[i * 3u + 2u];
      const float uy = (y - hd->bmin.y) / std::max(0.08f, hd->span.y);
      if (uy >= 0.34f && uy <= 0.44f && std::fabs(x - hd->center.x) < 0.030f && z > nz_max) {
        nz_max = z;
        nasal_mid_x = x;
      }
    }
  }
  u_mid_x = std::clamp((nasal_mid_x - hd->bmin.x) / std::max(0.08f, hd->span.x), 0.40f, 0.60f);
  ref_sup_l = resolve_bone_anchor(hd, u_mid_x + 0.22f, 0.49f, 0.94f, { 0.22f, 0.15f, 0.96f}, 0.0f);
  ref_sup_r = resolve_bone_anchor(hd, u_mid_x - 0.22f, 0.49f, 0.94f, {-0.22f, 0.15f, 0.96f}, 0.0f);
  ref_inf_l = resolve_bone_anchor(hd, u_mid_x + 0.22f, 0.34f, 0.92f, { 0.24f, -0.10f, 0.96f}, 0.0f);
  ref_inf_r = resolve_bone_anchor(hd, u_mid_x - 0.22f, 0.34f, 0.92f, {-0.24f, -0.10f, 0.96f}, 0.0f);
  ref_med_l = resolve_bone_anchor(hd, u_mid_x + 0.10f, 0.41f, 0.95f, { 0.14f, 0.0f, 0.99f}, 0.0f);
  ref_med_r = resolve_bone_anchor(hd, u_mid_x - 0.10f, 0.41f, 0.95f, {-0.14f, 0.0f, 0.99f}, 0.0f);
  ref_lat_l = resolve_bone_anchor(hd, u_mid_x + 0.35f, 0.41f, 0.84f, { 0.56f, 0.0f, 0.83f}, 0.0f);
  ref_lat_r = resolve_bone_anchor(hd, u_mid_x - 0.35f, 0.41f, 0.84f, {-0.56f, 0.0f, 0.83f}, 0.0f);
  face_mid_x = nasal_mid_x;
}

void FacialScaffold::build_epicranial_nasal_orbital() {
  // -----------------------------------------------------------------------------------------
  // ANATOMICAL 5-PART NASAL HYALINE CARTILAGE COMPLEX (Twist-Free UV Arch Coordinates):
  //   1) Recessed Midline Septal Cartilage (`Cartilago septi nasi`, TA2:3227)
  //   2) Paired Triangular Upper Lateral Cartilages (`Cartilago nasi lateralis` L/R, TA2:3229)
  //      extending 68% down to seamlessly overlap the Greater Alar scroll joint (0.0 mm gap!)
  //   3) Paired Greater Alar Cartilages (`Cartilago alaris major` L/R, TA2:3230):
  //      - Sculpted teardrop domal tip + curved lateral crus arching over OPEN DARK NOSTRILS
  //      - Slim paired medial crus forming the anatomical columella down to ANS!
  // -----------------------------------------------------------------------------------------


  {
    // CRITICAL: sample Anterior Nasal Spine (`ans`) at `uy = 0.195f` on solid maxillary floor (NOT `0.255` inside
    // the empty piriform aperture where nearest-vertex snapped upward to nasal bones and collapsed nose height!)
    const AnchorPoint rhin = resolve_bone_anchor(hd, 0.50f, 0.37f, 0.985f, {0.0f, 0.20f, 0.98f}, 0.0f);
    const AnchorPoint ans  = resolve_bone_anchor(hd, 0.50f, 0.195f, 0.905f, {0.0f, -0.18f, 0.98f}, 0.0f);
    const auto pir_lr = sym_face_anchor(hd, 0.095f, 0.245f, 0.92f, 0.65f, 0.05f, 0.75f);
    if (rhin.valid && ans.valid) {
      nasal_bridge_pt = {face_mid_x, rhin.pos.y, rhin.pos.z};
      const float ans_y = std::min(ans.pos.y, nasal_bridge_pt.y - 0.028f * ctx.h_scale);
      nasal_base_pt   = {face_mid_x, ans_y, ans.pos.z};
      const float nose_h = std::max(0.028f * ctx.h_scale, nasal_bridge_pt.y - nasal_base_pt.y);
      const float half_w_pir = std::clamp(0.5f * (pir_lr[0].x - pir_lr[1].x), 0.0095f * ctx.h_scale, 0.0138f * ctx.h_scale);
      nasal_tip_pt = {
          face_mid_x,
          nasal_base_pt.y + nose_h * 0.24f,
          std::max(nasal_bridge_pt.z, nasal_base_pt.z) + 0.0094f * ctx.h_scale,
      };
      const Vec3 scroll_dors = lerp3(nasal_bridge_pt, nasal_tip_pt, 0.64f);
      const uint8_t m_cart = static_cast<uint8_t>(BoneMaterialKind::CostalCartilage);

      // 1. Midline Septal Hyaline Cartilage Plate (`Cartilago septi nasi`, TA2:3227 — cleanly recessed behind bridge!)
      {
        constexpr int kSU = 10, kSV = 6;
        std::vector<Vec3> sp(kSU * kSV), sn(kSU * kSV);
        std::vector<float> st(kSU * kSV, 0.00095f * ctx.h_scale);
        std::vector<uint8_t> sm(kSU * kSV, m_cart), sj(kSU * kSV, j_cr);
        const Vec3 sep_ant_top = nasal_bridge_pt + Vec3{0.0f, -0.0008f * ctx.h_scale, -0.0014f * ctx.h_scale};
        const Vec3 sep_ant_tip = nasal_tip_pt + Vec3{0.0f, 0.0005f * ctx.h_scale, -0.0028f * ctx.h_scale};
        const Vec3 sep_ant_bot = nasal_base_pt + Vec3{0.0f, 0.0008f * ctx.h_scale, -0.0004f * ctx.h_scale};
        const Vec3 sep_post_top = {face_mid_x, nasal_bridge_pt.y - 0.002f * ctx.h_scale, nasal_base_pt.z - 0.011f * ctx.h_scale};
        const Vec3 sep_post_bot = {face_mid_x, nasal_base_pt.y + 0.001f * ctx.h_scale, nasal_base_pt.z - 0.011f * ctx.h_scale};
        for (int iu = 0; iu < kSU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kSU - 1);
          const Vec3 front_p = (fu < 0.65f) ? lerp3(sep_ant_top, sep_ant_tip, fu / 0.65f)
                                            : lerp3(sep_ant_tip, sep_ant_bot, (fu - 0.65f) / 0.35f);
          const Vec3 back_p  = lerp3(sep_post_top, sep_post_bot, fu);
          for (int iv = 0; iv < kSV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kSV - 1);
            const size_t k = static_cast<size_t>(iu * kSV + iv);
            sp[k] = lerp3(back_p, front_p, fv);
            sn[k] = {1.0f, 0.0f, 0.0f};
            st[k] = (0.00085f + 0.00035f * std::sin(kPi * fv)) * ctx.h_scale;
          }
        }
        append_curved_sheet(hm, kSU, kSV, sp, sn, st, sm, sj, 0.18f);
        ctx.record_sheet_state("NasalSeptalCartilage", "TA2:3227", "Cartilago septi nasi",
                           MuscleRegionMask::HeadNeck, true, nose_h * 1000.0f, 0.18f, 0.0f);
      }

      // 2 & 3. Paired Triangular Upper Lateral Cartilages + Twist-Free Greater Alar Dome & Columella (L & R!)
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const char* suf = (si == 0) ? "_L" : "_R";

        // 2. Upper Lateral Nasal Cartilage (`Cartilago nasi lateralis`, TA2:3229 — continuous dorsal tent roof!)
        {
          constexpr int kUU = 11, kUV = 9;
          std::vector<Vec3> up(kUU * kUV), un(kUU * kUV);
          std::vector<float> ut(kUU * kUV, 0.00078f * ctx.h_scale);
          std::vector<uint8_t> um(kUU * kUV, m_cart), uj(kUU * kUV, j_cr);
          const Vec3 lat_top = {face_mid_x + s * (half_w_pir * 0.54f),
                                nasal_bridge_pt.y - 0.0010f * ctx.h_scale,
                                nasal_bridge_pt.z - 0.0040f * ctx.h_scale};
          const Vec3 lat_bot = {face_mid_x + s * (half_w_pir * 0.96f),
                                scroll_dors.y - 0.0012f * ctx.h_scale,
                                pir_lr[static_cast<size_t>(si)].z - 0.0004f * ctx.h_scale};
          for (int iu = 0; iu < kUU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kUU - 1);  // 0=Rhinion .. 1=Scroll overlap
            const Vec3 med_p = lerp3(nasal_bridge_pt, scroll_dors, fu);
            const Vec3 lat_p = lerp3(lat_top, lat_bot, fu);
            for (int iv = 0; iv < kUV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kUV - 1);  // 0=Midline dorsum .. 1=Piriform rim
              Vec3 q = lerp3(med_p, lat_p, fv);
              q.z += 0.00045f * std::sin(kPi * fv) * ctx.h_scale;
              if (fu > 0.85f) q.z -= 0.0003f * ((fu - 0.85f) / 0.15f) * ctx.h_scale;
              const size_t k = static_cast<size_t>(iu * kUV + iv);
              up[k] = q;
              un[k] = normalize({s * (0.58f + 0.34f * fv), 0.16f, 0.80f - 0.36f * fv});
              ut[k] = (0.00065f + 0.00035f * std::sin(kPi * fu) * std::sin(kPi * fv)) * ctx.h_scale;
              sk_grid.add_sample(q, un[k], false);
            }
          }
          append_curved_sheet(hm, kUU, kUV, up, un, ut, um, uj, 0.20f);
          ctx.record_sheet_state(std::string("UpperLateralNasalCartilage") + suf, "TA2:3229",
                             "Cartilago nasi lateralis", MuscleRegionMask::HeadNeck, true,
                             nose_h * 680.0f, 0.18f, 0.0f);
        }

        // 3A. Greater Alar Cartilage — Lateral Crus & Domal Tip Hood (`Cartilago alaris major`, TA2:3230)
        //     Explicit twist-free UV arch flowing flush from UpperLateral scroll -> rounded tip -> arched open nostril!
        {
          constexpr int kAU = 15, kAV = 9;
          std::vector<Vec3> ap(kAU * kAV), an(kAU * kAV);
          std::vector<float> at(kAU * kAV);
          std::vector<uint8_t> am(kAU * kAV, m_cart), aj(kAU * kAV, j_cr);
          const float z_pir = pir_lr[static_cast<size_t>(si)].z - 0.0005f * ctx.h_scale;
          for (int iu = 0; iu < kAU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kAU - 1);  // 0=Midline tip .. 1=Piriform alar base
            const float ang = fu * (0.50f * kPi);
            const float sa = std::sin(ang), ca = std::cos(ang);
            const float wing_x = face_mid_x + s * (half_w_pir * 1.00f * std::pow(sa, 0.90f)) * ctx.h_scale;
            // Lower border arches smoothly UPWARD over the open nostril (+3.4 mm arch above nasal_base_pt.y)!
            const float nostril_arch = 0.0034f * std::sin(kPi * std::pow(fu, 0.85f)) * ctx.h_scale;
            const float y_low = std::lerp(nasal_tip_pt.y - 0.0020f * ctx.h_scale, nasal_base_pt.y + 0.0012f * ctx.h_scale,
                                          std::pow(fu, 0.78f)) + nostril_arch;
            // Upper border meets UpperLateral scroll seamlessly at `scroll_dors` (0.0 mm profile visor step!)
            const float y_hi = std::lerp(scroll_dors.y + 0.0006f * ctx.h_scale, scroll_dors.y - 0.0014f * ctx.h_scale, fu);
            const float z_scroll = std::lerp(scroll_dors.z + 0.00015f * ctx.h_scale, z_pir, std::pow(fu, 1.10f));
            const float z_tip_arc = std::lerp(z_pir, nasal_tip_pt.z, std::pow(std::max(0.0f, ca), 0.85f));
            for (int iv = 0; iv < kAV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kAV - 1);  // 0=Nostril rim .. 1=Scroll junction
              const float y_q = std::lerp(y_low, y_hi, fv);
              // Gentle natural anatomical tip convexity tapering cleanly to 0 at scroll (`fv -> 1`)!
              const float tip_curve = (0.00075f * std::sin(kPi * fv) - 0.0011f * (1.0f - fv) * (1.0f - fv)) *
                                      (0.35f + 0.65f * ca) * ctx.h_scale;
              const float x_q = std::lerp(wing_x, face_mid_x + s * (half_w_pir * 0.94f * std::pow(sa, 0.92f)) * ctx.h_scale,
                                          fv * 0.65f);
              const float z_q = std::lerp(z_tip_arc, z_scroll, std::pow(fv, 0.85f)) + tip_curve;
              const size_t k = static_cast<size_t>(iu * kAV + iv);
              ap[k] = {x_q, y_q, z_q};
              an[k] = normalize({s * (0.12f + 0.80f * sa), -0.25f * (1.0f - fv) + 0.16f * fv,
                                 std::max(0.18f, 0.94f * ca)});
              const float edge_t = 0.45f + 0.55f * std::sin(kPi * fv) * (0.55f + 0.45f * std::sin(kPi * fu));
              at[k] = (0.00058f * edge_t) * ctx.h_scale;
              sk_grid.add_sample(ap[k], an[k], false);
            }
          }
          smooth_grid(ap, kAU, kAV, 1, true, true);
          nasal_ala_pt[static_cast<size_t>(si)] = ap[static_cast<size_t>(11 * kAV + 3)];
          append_curved_sheet(hm, kAU, kAV, ap, an, at, am, aj, 0.18f);
          ctx.record_sheet_state(std::string("GreaterAlarCartilage") + suf, "TA2:3230",
                             "Cartilago alaris major (crus laterale)", MuscleRegionMask::HeadNeck, true,
                             22.0f, 0.16f, 0.0f);
        }

        // 3B. Greater Alar Cartilage — Medial Crus / Columella (`Crus mediale`, framing medial border of open naris!)
        {
          constexpr int kMU = 9, kMV = 5;
          std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
          std::vector<float> mt(kMU * kMV, 0.00055f * ctx.h_scale);
          std::vector<uint8_t> mm(kMU * kMV, m_cart), mj(kMU * kMV, j_cr);
          const Vec3 c_top = {face_mid_x + s * 0.0011f * ctx.h_scale, nasal_tip_pt.y - 0.0018f * ctx.h_scale, nasal_tip_pt.z - 0.0008f * ctx.h_scale};
          const Vec3 c_bot = {face_mid_x + s * 0.0013f * ctx.h_scale, nasal_base_pt.y + 0.0002f * ctx.h_scale, nasal_base_pt.z + 0.0008f * ctx.h_scale};
          for (int iu = 0; iu < kMU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
            const Vec3 ctr = lerp3(c_top, c_bot, fu) + Vec3{0.0f, -0.0005f * std::sin(kPi * fu) * ctx.h_scale, 0.0f};
            const float hw = (0.0013f + 0.0004f * std::sin(kPi * fu)) * ctx.h_scale;
            for (int iv = 0; iv < kMV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
              const size_t k = static_cast<size_t>(iu * kMV + iv);
              mp[k] = {face_mid_x + s * (0.0002f * ctx.h_scale + fv * hw * 2.0f), ctr.y + 0.0004f * fv * ctx.h_scale, ctr.z};
              mn[k] = normalize({s * (0.15f + 0.65f * fv), -0.82f, 0.38f * (1.0f - fu)});
            }
          }
          append_curved_sheet(hm, kMU, kMV, mp, mn, mt, mm, mj, 0.16f);
        }
      }
    }
  }

  // -----------------------------------------------------------------------------------------
  // LAYER 3 (Epicranial Cap): Full-Res Skull-Conformal Occipitofrontalis + Galea Aponeurotica!
  // Extends cleanly down onto the supraorbital brow ridges so it meets Orbicularis Oculi & Procerus!
  // -----------------------------------------------------------------------------------------

  if (ctx.opts.include_fasciae) {
    constexpr int kU = 28, kV = 24;
    std::vector<Vec3> g_p(kU * kV), g_n(kU * kV);
    std::vector<float> g_t(kU * kV, 0.0014f);
    std::vector<uint8_t> g_m(kU * kV, 51u), g_j(kU * kV, j_cr);
    for (int iu = 0; iu < kU; ++iu) {
      const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=Supraorbital brow .. 1=Occiput
      for (int iv = 0; iv < kV; ++iv) {
        const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);  // 0=Right .. 1=Left
        const float lat = (fv - 0.5f) * 2.0f;
        const float alat = std::fabs(lat);
        const float brow_arch = 0.020f + 0.010f * std::exp(-alat * alat * 9.0f) + 0.036f * alat * alat;
        const float occ_arch  = 0.905f - 0.030f * alat * alat;
        const float ang_ap = (brow_arch + (occ_arch - brow_arch) * fu) * kPi;
        const float end_round = std::pow(sin_pi01(0.06f + 0.88f * fu), 0.14f);
        const float lat_w = ((fu < 0.34f) ? (0.96f - 0.04f * (fu / 0.34f))
                                          : (0.88f + 0.07f * std::sin(kPi * fu))) * end_round;
        const Vec3 dir = normalize({lat * lat_w, std::sin(ang_ap), std::cos(ang_ap)});
        const Vec3 target = Vec3{face_mid_x, hd->center.y, hd->center.z} +
                            Vec3{dir.x * hd->span.x * 0.55f,
                                 dir.y * hd->span.y * 0.56f,
                                 dir.z * hd->span.z * 0.56f};
        Vec3 bp{}, bn{};
        const size_t k = static_cast<size_t>(iu * kV + iv);
        if (sk_grid.snap_outer(target, dir, 0.038f, 0.15f, bp, bn, 1)) {
          g_p[k] = bp + bn * 0.00055f;
          g_n[k] = normalize(lerp3(bn, dir, 0.35f));
        } else {
          const AnchorPoint ap = project_world_to_bone(hd, target, dir, -0.6f);
          g_p[k] = ap.valid ? ap.pos : target;
          g_n[k] = ap.valid ? normalize(lerp3(ap.normal, dir, 0.35f)) : dir;
        }
        const float front_edge = 0.27f - 0.042f * std::exp(-alat * alat * 14.0f) - 0.036f * alat * alat;
        const float occ_edge   = 0.78f + 0.032f * std::exp(-alat * alat * 10.0f);
        if (fu > front_edge + 0.07f && fu < occ_edge - 0.07f) {
          g_m[k] = static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis);
          g_t[k] = 0.0011f;
        } else {
          const float trans = (fu <= 0.5f)
                                  ? std::clamp((fu - (front_edge - 0.05f)) / 0.12f, 0.0f, 1.0f)
                                  : std::clamp(((occ_edge + 0.05f) - fu) / 0.12f, 0.0f, 1.0f);
          const float lat_feather = std::clamp((alat - 0.84f) / 0.16f, 0.0f, 1.0f);
          const float tw = std::clamp(std::max(trans, 0.60f * lat_feather), 0.0f, 1.0f);
          g_m[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
          g_t[k] = (0.0010f + 0.00075f * (1.0f - tw)) * ctx.global_rad_scale;
        }
      }
    }
    smooth_grid(g_p, kU, kV, 2, false, false);
    for (size_t k = 0; k < g_p.size(); ++k) {
      Vec3 bp{}, bn{};
      if (sk_grid.snap_outer(g_p[k], g_n[k], 0.015f, 0.18f, bp, bn, 1)) {
        g_p[k] = bp + bn * 0.00055f;
        g_n[k] = bn;
      }
    }
    frontalis_brow_pts[0] = g_p[static_cast<size_t>(1 * kV + (kV * 3) / 4)];
    frontalis_brow_pts[1] = g_p[static_cast<size_t>(1 * kV + kV / 4)];
    frontalis_brow_pts[2] = g_p[static_cast<size_t>(1 * kV + kV / 2)];
    append_curved_sheet(hm, kU, kV, g_p, g_n, g_t, g_m, g_j, 0.10f);
    ctx.record_sheet_state("OccipitofrontalisGalea", "TA2:2053", "Musculus occipitofrontalis & Galea aponeurotica",
                       MuscleRegionMask::HeadNeck, true, 248.0f, 4.4f, 0.0f);
  } else {
    const AnchorPoint gl = resolve_bone_anchor(hd, 0.50f, 0.49f, 0.96f, {0.0f, 0.15f, 0.99f}, 0.0f);
    frontalis_brow_pts[2] = {face_mid_x, gl.pos.y, gl.pos.z};
    frontalis_brow_pts[0] = frontalis_brow_pts[2] + Vec3{ 0.025f * ctx.h_scale, 0.004f, -0.004f};
    frontalis_brow_pts[1] = frontalis_brow_pts[2] + Vec3{-0.025f * ctx.h_scale, 0.004f, -0.004f};
  }

  // -----------------------------------------------------------------------------------------
  // ANATOMICAL EYEBALLS (Gullstrand Globe Metrics: R_sclera=11.6mm, R_cornea=7.8mm, R_limbus=5.65mm)
  // Recessed deep inside the bony orbital cavity (~5.2 mm behind supraorbital brow arch!)
  // + LAYER 1 (Periorbital): Smooth 360-deg Globe-Draped Orbicularis Oculi (100% mirrored L/R!)
  // -----------------------------------------------------------------------------------------
  const float dx_med = 0.5f * (std::fabs(ref_med_l.pos.x - face_mid_x) + std::fabs(ref_med_r.pos.x - face_mid_x));
  const float dx_lat = 0.5f * (std::fabs(ref_lat_l.pos.x - face_mid_x) + std::fabs(ref_lat_r.pos.x - face_mid_x));
  const float orb_dx_sym = std::clamp(0.50f * (dx_med + dx_lat), 0.0285f * ctx.h_scale, 0.0325f * ctx.h_scale);
  const float orb_y_sym = 0.25f * (ref_sup_l.pos.y + ref_sup_r.pos.y + ref_inf_l.pos.y + ref_inf_r.pos.y) + 0.0005f * ctx.h_scale;
  const float orb_z_sym = 0.25f * (ref_sup_l.pos.z + ref_sup_r.pos.z + ref_inf_l.pos.z + ref_inf_r.pos.z) + 0.0005f * ctx.h_scale;
  const float z_floor_rim_sym = std::max({ref_sup_l.pos.z, ref_sup_r.pos.z, ref_inf_l.pos.z, ref_inf_r.pos.z}) - 0.012f * ctx.h_scale;

  // Synthesize watertight bilateral anatomical Eyeballs (`Eyeball_L`, `Eyeball_R`) recessed cleanly
  // inside the bony orbits (corneal apex sits flush inside the orbital rim, NEVER protruding!)
  const float r_globe = 0.0116f * ctx.h_scale;
  const float r_limbus = 0.00560f * ctx.h_scale;
  std::array<Vec3, 2> eye_center{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    // Hertel exophthalmometry-calibrated globe: corneal apex sits ~2.6 mm behind supraorbital brow arch
    // so Orbicularis Oculi drapes in a naturally CONVEX dome over the cornea across both Female & Male orbits!
    const Vec3 ec = {face_mid_x + s * orb_dx_sym, orb_y_sym - 0.0008f * ctx.h_scale, orb_z_sym - r_globe - 0.0026f * ctx.h_scale};
    eye_center[static_cast<size_t>(si)] = ec;
    const Vec3 gaze = normalize({s * 0.028f, -0.022f, 0.999f});
    const Vec3 e_rt = normalize(cross({0.0f, 1.0f, 0.0f}, gaze));
    const Vec3 e_up = normalize(cross(gaze, e_rt));

    constexpr int kAz = 32;
    constexpr int kIrisRings = 7;
    constexpr int kScleraRings = 12;
    const float phi_limbus = std::asin(std::clamp(r_limbus / r_globe, 0.1f, 0.85f));
    const uint32_t base_v = static_cast<uint32_t>(hm.positions.size() / 3u);
    const size_t idx_begin = hm.indices.size();

    auto push_eye_v = [&](const Vec3& p, uint8_t mat_id, uint8_t ao_u8) {
      hm.positions.push_back(p.x);
      hm.positions.push_back(p.y);
      hm.positions.push_back(p.z);
      hm.vertex_ao.push_back(ao_u8);
      hm.vertex_joint_id.push_back(j_cr);
      hm.vertex_joint_id_b.push_back(j_cr);
      hm.vertex_joint_w_a.push_back(1.0f);
      hm.vertex_material.push_back(mat_id);
      hm.vertex_fiber_oct.push_back(0);
      hm.vertex_fiber_oct.push_back(127);
    };

    const float cornea_bulge = 0.0012f * ctx.h_scale;
    push_eye_v(ec + gaze * (r_globe + cornea_bulge),
               static_cast<uint8_t>(BoneMaterialKind::IrisBlue), 0u);

    for (int ir = 1; ir <= kIrisRings; ++ir) {
      const float fr = static_cast<float>(ir) / static_cast<float>(kIrisRings);
      const float phi = phi_limbus * fr;
      const float sp = std::sin(phi), cp = std::cos(phi);
      const float c_lift = cornea_bulge * (1.0f - fr * fr);
      const uint8_t ao_iris = static_cast<uint8_t>(std::clamp(std::lround(fr * 255.0f), 0L, 255L));
      for (int ia = 0; ia < kAz; ++ia) {
        const float th = 2.0f * kPi * static_cast<float>(ia) / static_cast<float>(kAz);
        const Vec3 dir = gaze * cp + e_rt * (sp * std::cos(th)) + e_up * (sp * std::sin(th));
        push_eye_v(ec + dir * r_globe + gaze * c_lift,
                   static_cast<uint8_t>(BoneMaterialKind::IrisBlue), ao_iris);
      }
    }
    for (int ir = 0; ir < kScleraRings; ++ir) {
      const float fs = static_cast<float>(ir) / static_cast<float>(kScleraRings);
      const float phi = phi_limbus + (kPi - phi_limbus) * fs;
      const float sp = std::sin(phi), cp = std::cos(phi);
      const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround((0.88f + 0.12f * (1.0f - fs)) * 255.0f), 190L, 255L));
      for (int ia = 0; ia < kAz; ++ia) {
        const float th = 2.0f * kPi * static_cast<float>(ia) / static_cast<float>(kAz);
        const Vec3 dir = gaze * cp + e_rt * (sp * std::cos(th)) + e_up * (sp * std::sin(th));
        push_eye_v(ec + dir * r_globe, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_sc);
      }
    }
    const uint32_t post_pole = static_cast<uint32_t>(hm.positions.size() / 3u);
    push_eye_v(ec - gaze * r_globe, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 192u);

    const uint32_t r1_base = base_v + 1u;
    for (int ia = 0; ia < kAz; ++ia) {
      const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
      hm.indices.push_back(base_v);
      hm.indices.push_back(r1_base + static_cast<uint32_t>(ia));
      hm.indices.push_back(r1_base + nxt);
    }
    const int total_rings = kIrisRings + kScleraRings;
    for (int r = 0; r < total_rings - 1; ++r) {
      if (r == kIrisRings - 1) continue;
      const uint32_t a0 = base_v + 1u + static_cast<uint32_t>(r * kAz);
      const uint32_t a1 = base_v + 1u + static_cast<uint32_t>((r + 1) * kAz);
      for (int ia = 0; ia < kAz; ++ia) {
        const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
        hm.indices.push_back(a0 + static_cast<uint32_t>(ia));
        hm.indices.push_back(a1 + static_cast<uint32_t>(ia));
        hm.indices.push_back(a1 + nxt);
        hm.indices.push_back(a0 + static_cast<uint32_t>(ia));
        hm.indices.push_back(a1 + nxt);
        hm.indices.push_back(a0 + nxt);
      }
    }
    const uint32_t last_r = base_v + 1u + static_cast<uint32_t>((total_rings - 1) * kAz);
    for (int ia = 0; ia < kAz; ++ia) {
      const uint32_t nxt = static_cast<uint32_t>((ia + 1) % kAz);
      hm.indices.push_back(last_r + static_cast<uint32_t>(ia));
      hm.indices.push_back(post_pole);
      hm.indices.push_back(last_r + nxt);
    }
    ensure_positive_signed_volume(hm, idx_begin, ec);
    ctx.record_sheet_state(std::string("Eyeball") + suf, "TA2:6734", "Bulbus oculi",
                       MuscleRegionMask::HeadNeck, true, 24.0f, 0.2f, 0.0f);
  }

  // Build FLAT, THIN, BONE-HUGGING 360-deg Left Orbicularis Oculi (Pars Orbitalis plastered flush
  // onto Frontal/Zygomatic/Maxillary orbital rim + Pars Palpebralis draped tightly over Gullstrand globe!),
  // then mirror EVERY vertex across `face_mid_x` for Right Orbicularis Oculi -> ZERO floating goggle cups!
  constexpr int kOrbSeg = 37, kOrbRad = 11;

  {
    const Vec3 ec_l = eye_center[0];
    const Vec3 fn_l = normalize({0.18f, 0.02f, 0.983f});
    const Vec3 rt_l = normalize(cross({0.0f, 1.0f, 0.0f}, fn_l));
    const Vec3 up_l = normalize(cross(fn_l, rt_l));
    const Vec3 rim_c_l = {face_mid_x + orb_dx_sym, orb_y_sym, orb_z_sym - 0.0020f * ctx.h_scale};

    std::vector<Vec3> op_l(kOrbSeg * kOrbRad), on_l(kOrbSeg * kOrbRad);
    std::vector<float> ot_l(kOrbSeg * kOrbRad);
    std::vector<uint8_t> om_l(kOrbSeg * kOrbRad, 51u), oj_l(kOrbSeg * kOrbRad, j_cr);

    for (int iu = 0; iu < kOrbSeg; ++iu) {
      const float th = (iu == kOrbSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kOrbSeg - 1));
      const float cth = std::cos(th), sth = std::sin(th);
      const bool is_med = ((rt_l.x * cth) < 0.0f);
      // Anatomical outer Pars Orbitalis margin hugging the bony Frontal/Zygomatic/Maxilla rim tightly!
      const float rx_out = (is_med ? 0.0176f : 0.0230f) * ctx.h_scale;
      const float ry_out = ((sth >= 0.0f) ? 0.0172f : 0.0186f) * ctx.h_scale;
      const float wrap_out = (is_med ? 0.0012f : 0.0108f) * cth * cth * ctx.h_scale + 0.0016f * sth * sth * ctx.h_scale;
      Vec3 p_out = rim_c_l + rt_l * (cth * rx_out) + up_l * (sth * ry_out) - fn_l * wrap_out;
      const Vec3 n_out = normalize(fn_l + rt_l * ((is_med ? 0.18f : 0.34f) * cth) + up_l * (0.24f * sth));
      // Pull outer orbital margin FLUSH onto the bony orbital rim along `fn_l` (both inward & outward!)
      // so the outer skirt NEVER hovers in air off the zygoma/brow!
      {
        Vec3 bp{}, bn{};
        if (sk_grid.snap_outer(p_out, fn_l, 0.016f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
          const float sd = dot(p_out - bp, bn);
          const float dz = std::clamp((0.00085f - sd) / std::max(0.55f, dot(fn_l, bn)), -0.0065f, 0.0055f);
          p_out = p_out + fn_l * dz;
        }
      }

      // Calm, natural almond palpebral fissure cleanly embracing the full eyeball
      const float slit_x = (is_med ? 0.0118f : 0.0126f) * ctx.h_scale;
      const float slit_y = ((sth >= 0.0f) ? 0.0045f : 0.0038f) * std::pow(std::fabs(sth), 1.15f) * ctx.h_scale;
      const float corner_wrap = (is_med ? 0.0018f : 0.0034f) * cth * cth * ctx.h_scale;
      const Vec3 lid_c = {ec_l.x, ec_l.y + 0.0002f * ctx.h_scale, ec_l.z + r_globe + 0.0010f * ctx.h_scale};
      Vec3 p_in = lid_c + rt_l * (cth * slit_x) + up_l * ((sth >= 0.0f ? 1.0f : -1.0f) * slit_y) - fn_l * corner_wrap;
      const Vec3 d_in = p_in - ec_l;
      const float r_in = length(d_in);
      const float min_r_in = r_globe + 0.00095f * ctx.h_scale;
      if (r_in < min_r_in && r_in > 1e-5f) p_in = ec_l + d_in * (min_r_in / r_in);

      for (int iv = 0; iv < kOrbRad; ++iv) {
        const float fr = static_cast<float>(iv) / static_cast<float>(kOrbRad - 1);
        Vec3 p = lerp3(p_in, p_out, fr);
        const Vec3 d_ec = p - ec_l;
        const float r_cur = length(d_ec);
        const float min_r = r_globe + (0.00090f + 0.00025f * std::sin(kPi * fr)) * ctx.h_scale;
        if (r_cur < min_r && r_cur > 1e-5f) p = ec_l + d_ec * (min_r / r_cur);
        const Vec3 n_est = normalize(lerp3(normalize(p - ec_l), n_out, std::pow(fr, 0.65f)));
        if (fr >= 0.45f) {
          Vec3 bp{}, bn{};
          if (sk_grid.snap_outer(p, fn_l, 0.013f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
            const float sd = dot(p - bp, bn);
            const float pull_w = std::clamp((fr - 0.45f) / 0.55f, 0.0f, 1.0f);
            const float dz = (sd < 0.00085f)
                                 ? std::min(0.0050f, (0.00085f - sd) / std::max(0.55f, dot(fn_l, bn)))
                                 : (-pull_w * std::min(0.0045f, (sd - 0.00085f) / std::max(0.55f, dot(fn_l, bn))));
            p = p + fn_l * dz;
          }
        }
        const size_t k = static_cast<size_t>(iu * kOrbRad + iv);
        op_l[k] = p;
        on_l[k] = n_est;
        // Paper-thin sleek anatomical eyelid sheet (0.34..0.68 mm — ZERO puffy rubber donut lip!)
        ot_l[k] = (0.00032f + 0.00034f * std::sin(kPi * std::pow(fr, 0.78f))) * ctx.global_rad_scale;
      }
    }
    // Smooth interior ring (4 passes for silky bone-hugging transition along `fn_l`)
    for (int pass = 0; pass < 4; ++pass) {
      std::vector<Vec3> nxt = op_l;
      for (int iu = 0; iu < kOrbSeg - 1; ++iu) {
        const int ip = (iu + kOrbSeg - 2) % (kOrbSeg - 1);
        const int inx = (iu + 1) % (kOrbSeg - 1);
        for (int iv = 1; iv < kOrbRad; ++iv) {
          const size_t k = static_cast<size_t>(iu * kOrbRad + iv);
          Vec3 sum = op_l[k] * 4.0f + op_l[static_cast<size_t>(ip * kOrbRad + iv)] + op_l[static_cast<size_t>(inx * kOrbRad + iv)];
          float w = 6.0f;
          if (iv > 0)           { sum = sum + op_l[static_cast<size_t>(iu * kOrbRad + (iv - 1))]; w += 1.0f; }
          if (iv + 1 < kOrbRad) { sum = sum + op_l[static_cast<size_t>(iu * kOrbRad + (iv + 1))]; w += 1.0f; }
          Vec3 q = sum * (1.0f / w);
          const Vec3 d_ec = q - ec_l;
          const float rc = length(d_ec);
          const float mr = r_globe + 0.00090f * ctx.h_scale;
          if (rc < mr && rc > 1e-5f) q = ec_l + d_ec * (mr / rc);
          if (iv >= 4) {
            Vec3 bp{}, bn{};
            if (sk_grid.snap_outer(q, fn_l, 0.011f, 0.32f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.004f) {
              const float sd = dot(q - bp, bn);
              if (sd < 0.00080f) {
                const float dz = std::min(0.0045f, (0.00080f - sd) / std::max(0.55f, dot(fn_l, bn)));
                q = q + fn_l * dz;
              }
            }
          }
          nxt[k] = q;
        }
      }
      for (int iv = 0; iv < kOrbRad; ++iv) nxt[static_cast<size_t>((kOrbSeg - 1) * kOrbRad + iv)] = nxt[static_cast<size_t>(iv)];
      op_l = std::move(nxt);
    }

    // Mirror Left grid EXACTLY across `face_mid_x` (reversing `iu` order so winding stays outward!)
    const Vec3 fn_r = {-fn_l.x, fn_l.y, fn_l.z};
    std::vector<Vec3> op_r(kOrbSeg * kOrbRad), on_r(kOrbSeg * kOrbRad);
    std::vector<float> ot_r(kOrbSeg * kOrbRad);
    for (int iu = 0; iu < kOrbSeg; ++iu) {
      const int src_u = (kOrbSeg - 1) - iu;
      for (int iv = 0; iv < kOrbRad; ++iv) {
        const size_t ks = static_cast<size_t>(src_u * kOrbRad + iv);
        const size_t kd = static_cast<size_t>(iu * kOrbRad + iv);
        Vec3 pr = {2.0f * face_mid_x - op_l[ks].x, op_l[ks].y, op_l[ks].z};
        const Vec3 nr = {-on_l[ks].x, on_l[ks].y, on_l[ks].z};
        // Guard against right-side bone intrusion strictly along `fn_r` (never collapses X symmetry!)
        if (iv >= 3) {
          Vec3 bp{}, bn{};
          if (sk_grid.snap_outer(pr, fn_r, 0.011f, 0.30f, bp, bn, 1) && bp.z >= z_floor_rim_sym - 0.003f) {
            const float sd = dot(pr - bp, bn);
            if (sd < 0.00090f) {
              const float dz = std::min(0.0045f, (0.00090f - sd) / std::max(0.50f, dot(fn_r, bn)));
              pr = pr + fn_r * dz;
            }
          }
        }
        op_r[kd] = pr;
        on_r[kd] = nr;
        ot_r[kd] = ot_l[ks];
      }
    }

    orb_sup_rim[0] = op_l[static_cast<size_t>((kOrbSeg / 4) * kOrbRad + (kOrbRad - 2))];
    orb_inf_rim[0] = op_l[static_cast<size_t>(((3 * kOrbSeg) / 4) * kOrbRad + (kOrbRad - 2))];
    orb_med_rim[0] = op_l[static_cast<size_t>((kOrbSeg / 2) * kOrbRad + (kOrbRad - 2))];
    orb_sup_rim[1] = {2.0f * face_mid_x - orb_sup_rim[0].x, orb_sup_rim[0].y, orb_sup_rim[0].z};
    orb_inf_rim[1] = {2.0f * face_mid_x - orb_inf_rim[0].x, orb_inf_rim[0].y, orb_inf_rim[0].z};
    orb_med_rim[1] = {2.0f * face_mid_x - orb_med_rim[0].x, orb_med_rim[0].y, orb_med_rim[0].z};

    append_curved_sheet(hm, kOrbSeg, kOrbRad, op_l, on_l, ot_l, om_l, oj_l, 0.10f, nullptr, nullptr, true);
    ctx.record_sheet_state("OrbicularisOculi_L", "TA2:2063", "Musculus orbicularis oculi",
                       MuscleRegionMask::HeadNeck, false, 48.0f, 1.8f, 0.0f);
    append_curved_sheet(hm, kOrbSeg, kOrbRad, op_r, on_r, ot_r, om_l, oj_l, 0.10f, nullptr, nullptr, true);
    ctx.record_sheet_state("OrbicularisOculi_R", "TA2:2063", "Musculus orbicularis oculi",
                       MuscleRegionMask::HeadNeck, false, 48.0f, 1.8f, 0.0f);
  }
}

void MuscleBuildContext::build_atlas_facial_complex() {
  if (!has_muscle_region(opts.regions, MuscleRegionMask::HeadNeck)) return;
  FacialScaffold fs(*this);
  if (!fs.hd) return;
  fs.build_epicranial_nasal_orbital();
  fs.build_perioral_mimetic();
}

}  // namespace bs::anatomy::muscle_detail
