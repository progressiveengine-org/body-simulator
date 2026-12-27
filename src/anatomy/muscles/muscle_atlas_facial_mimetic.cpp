// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `COMPLEMENT 1B` of the clinical myology atlas (`BMYO0001`) HeadNeck path: the perioral
 * Orbicularis Oris hub (dental-arch-conformal two-zone sheet) and the bilateral 4-layer facial
 * mimetic / masticatory architecture (Temporalis fan, Masseter, Buccinator, Orbicularis Oris,
 * Zygomaticus, Levator/Depressor groups, Mentalis, Nasalis, Risorius, Auricularis).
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

void FacialScaffold::build_perioral_mimetic() {
  // -----------------------------------------------------------------------------------------
  // LAYER 3 (Perioral Hub): Anatomical Two-Zone Dental-Arch-Conformal Orbicularis Oris!
  //   - Inner `Pars marginalis` (fr <= 0.34): delicate Cupid's-bow vermilion rim + central tubercle
  //   - Outer `Pars labialis` (fr > 0.34): flat thin muscular apron with concave philtrum & mentolabial fold
  //   - Tight dental-arch wrap (ZERO inflated rubber banana / duck-bill protrusion!)
  // -----------------------------------------------------------------------------------------


  auto eval_orbicularis_oris_pt = [&](float th, float fr) -> Vec3 {
    const float cth = std::cos(th), sth = std::sin(th);
    const float abs_s = std::fabs(sth);
    const float mid_gauss = std::exp(-cth * cth * 22.0f);
    const float peak_gauss = std::exp(-std::pow((std::fabs(cth) - 0.26f) / 0.16f, 2.0f));
    // Authentic anatomical Cupid's bow on upper vermilion border + subtle midline labial tubercle:
    const float cupids_bow = (sth > 0.0f)
        ? ((-0.0017f * mid_gauss + 0.0011f * peak_gauss) * sth * (1.0f - 0.65f * fr) * ctx.h_scale)
        : (0.0005f * mid_gauss * (-sth) * (1.0f - fr) * ctx.h_scale);
    // Slight natural upper-lip commissure curve (mouth corners settle gently without cartoon grin)
    const float rx = (0.0218f + 0.0112f * fr) * ctx.h_scale;
    const float ry_inner = (sth >= 0.0f) ? 0.0007f : 0.0008f;
    const float ry_outer = (sth >= 0.0f) ? 0.0148f : 0.0156f;
    const float ry = (ry_inner + ry_outer * fr) * ctx.h_scale * (0.22f + 0.78f * std::pow(abs_s, 0.85f));
    const float dx = cth * rx;
    const float dy = sth * ry + cupids_bow;
    const float u_arch = dx / std::max(0.010f, 0.032f * ctx.h_scale);

    // Pars marginalis subtle vermilion ridge (`fr ~ 0.18`), flattening smoothly onto bone in Pars labialis!
    const float marg_bump = 0.0016f * std::exp(-std::pow((fr - 0.18f) / 0.18f, 2.0f)) * std::pow(abs_s, 0.75f);
    // Class I natural profile: upper lip sits ~0.9 mm slightly ahead of lower lip
    const float upper_lead = (sth > 0.0f) ? (0.0009f * sth * (1.0f - 0.45f * fr)) : 0.0f;
    // Sculpted central philtral hollow flanked by delicate philtral columns on upper Pars labialis!
    const float phil_w = (sth > 0.0f) ? (std::clamp((fr - 0.30f) / 0.25f, 0.0f, 1.0f) * (1.0f - 0.35f * fr) * sth) : 0.0f;
    const float philtrum_z = (-0.0011f * mid_gauss + 0.00045f * peak_gauss) * phil_w;
    // Mentolabial hollow below lower vermilion border
    const float mento_z = (sth < 0.0f) ? (-0.0012f * std::exp(-std::pow((fr - 0.72f) / 0.24f, 2.0f)) * (-sth)) : 0.0f;

    const float wrap_z = (-0.0235f * (u_arch * u_arch) - 0.0034f * fr * (sth * sth) +
                          marg_bump + upper_lead + philtrum_z + mento_z) * ctx.h_scale;
    Vec3 q = mouth_c + Vec3{dx, dy, wrap_z};
    const Vec3 n_est = normalize({u_arch * 0.74f, dy * 3.2f, 1.0f});
    Vec3 bp{}, bn{};
    float lift_need = 0.0f;
    // Smooth dental-arch clearance over UpperDentition16 + LowerDentition16 + Maxilla/Mandible (ZERO teeth poke-through!)
    const float min_c = (fr > 0.60f) ? 0.0014f : 0.0022f;
    if (sk_grid.snap_outer(q, n_est, 0.015f, 0.12f, bp, bn, 0)) {
      lift_need = std::max(lift_need, min_c - dot(q - bp, bn));
    }
    const Vec3 qm = {2.0f * face_mid_x - q.x, q.y, q.z};
    const Vec3 nm = {-n_est.x, n_est.y, n_est.z};
    if (sk_grid.snap_outer(qm, nm, 0.015f, 0.12f, bp, bn, 0)) {
      lift_need = std::max(lift_need, min_c - dot(qm - bp, bn));
    }
    if (lift_need > 0.0f) q = q + n_est * lift_need;
    return q;
  };
  if (jaw) {
    const AnchorPoint u_lip = resolve_bone_anchor(hd, 0.50f, 0.15f, 0.95f, {0.0f, -0.04f, 1.0f}, -1.8f);
    const AnchorPoint l_lip = resolve_bone_anchor(jaw, 0.50f, 0.66f, 0.95f, {0.0f, 0.04f, 1.0f}, -1.8f);
    mouth_c = {face_mid_x, 0.46f * u_lip.pos.y + 0.54f * l_lip.pos.y - 0.0012f,
               std::max(u_lip.pos.z, l_lip.pos.z) + 0.0034f};

    constexpr int kSeg = 49, kRad = 13;
    std::vector<Vec3> lp(kSeg * kRad), ln(kSeg * kRad);
    std::vector<float> lt(kSeg * kRad);
    std::vector<uint8_t> lm(kSeg * kRad, 51u), lj(kSeg * kRad, j_cr), lj_b(kSeg * kRad, j_jaw);
    std::vector<float> lw_a(kSeg * kRad, 0.5f);
    for (int iu = 0; iu < kSeg; ++iu) {
      const float th = (iu == kSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kSeg - 1));
      const float cth = std::cos(th), sth = std::sin(th);
      for (int iv = 0; iv < kRad; ++iv) {
        const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
        const size_t k = static_cast<size_t>(iu * kRad + iv);
        lp[k] = eval_orbicularis_oris_pt(th, fr);
        ln[k] = normalize({cth * 0.72f, sth * 0.18f, 0.96f});
        // Realistic flat thin sheet thickness (`0.08..1.08 mm`), feathering razor-flush at outer border (`fr -> 1`)!
        const float marg_t = std::exp(-std::pow((fr - 0.20f) / 0.24f, 2.0f));
        const float outer_feather = std::pow(std::max(0.0f, 1.0f - fr), 0.65f);
        const float inner_feather = 0.30f + 0.70f * std::pow(std::min(1.0f, fr / 0.15f), 0.60f);
        lt[k] = (0.00009f + 0.00086f * outer_feather * inner_feather * (0.35f + 0.65f * marg_t) *
                 (0.32f + 0.68f * std::fabs(sth))) * ctx.global_rad_scale;
        lw_a[k] = std::clamp(0.5f + 0.5f * sth, 0.0f, 1.0f);
      }
    }
    // Periodic circumferential + radial fairing eliminates dental-ridge wrinkles while keeping exact seam closure!
    for (int pass = 0; pass < 3; ++pass) {
      std::vector<Vec3> nxt = lp;
      for (int iu = 0; iu < kSeg - 1; ++iu) {
        const int iu_p = (iu + kSeg - 2) % (kSeg - 1);
        const int iu_n = (iu + 1) % (kSeg - 1);
        for (int iv = 0; iv < kRad; ++iv) {
          const size_t k = static_cast<size_t>(iu * kRad + iv);
          Vec3 sum = lp[k] * 4.0f + lp[static_cast<size_t>(iu_p * kRad + iv)] +
                     lp[static_cast<size_t>(iu_n * kRad + iv)];
          float w = 6.0f;
          if (iv > 0)        { sum = sum + lp[static_cast<size_t>(iu * kRad + iv - 1)]; w += 1.0f; }
          if (iv + 1 < kRad) { sum = sum + lp[static_cast<size_t>(iu * kRad + iv + 1)]; w += 1.0f; }
          nxt[k] = sum * (1.0f / w);
        }
      }
      for (int iv = 0; iv < kRad; ++iv) nxt[static_cast<size_t>((kSeg - 1) * kRad + iv)] = nxt[static_cast<size_t>(iv)];
      lp = std::move(nxt);
    }
    // Re-verify post-smooth dental-crown clearance symmetrically so ZERO tooth cusp ever pokes through!
    for (int iu = 0; iu < kSeg - 1; ++iu) {
      for (int iv = 0; iv < kRad; ++iv) {
        const size_t k = static_cast<size_t>(iu * kRad + iv);
        const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
        const float min_c = (fr > 0.60f) ? 0.0013f : 0.0020f;
        Vec3 bp{}, bn{};
        float lift_need = 0.0f;
        if (sk_grid.snap_outer(lp[k], ln[k], 0.014f, 0.12f, bp, bn, 0)) {
          lift_need = std::max(lift_need, min_c - dot(lp[k] - bp, bn));
        }
        const Vec3 qm = {2.0f * face_mid_x - lp[k].x, lp[k].y, lp[k].z};
        const Vec3 nm = {-ln[k].x, ln[k].y, ln[k].z};
        if (sk_grid.snap_outer(qm, nm, 0.014f, 0.12f, bp, bn, 0)) {
          lift_need = std::max(lift_need, min_c - dot(qm - bp, bn));
        }
        if (lift_need > 0.0f) lp[k] = lp[k] + ln[k] * lift_need;
      }
    }
    for (int iv = 0; iv < kRad; ++iv) lp[static_cast<size_t>((kSeg - 1) * kRad + iv)] = lp[static_cast<size_t>(iv)];
    modiolus[0] = lp[static_cast<size_t>(0 * kRad + (kRad - 2))];
    modiolus[1] = lp[static_cast<size_t>(((kSeg - 1) / 2) * kRad + (kRad - 2))];

    append_curved_sheet(hm, kSeg, kRad, lp, ln, lt, lm, lj, 0.10f, &lj_b, &lw_a, true);
    ctx.record_sheet_state("OrbicularisOris", "TA2:2084", "Musculus orbicularis oris",
                       MuscleRegionMask::HeadNeck, false, 68.0f, 2.0f, 0.0f);
  }

  auto lip_insert_pt = [&](float s, float deg_from_commissure) -> Vec3 {
    const float rad = deg_from_commissure * kDeg2Rad;
    const float th = (s > 0.0f) ? rad : (kPi - rad);
    return eval_orbicularis_oris_pt(th, 0.80f);
  };

  // Midline Procerus: symmetric broad pyramidal nasal-glabellar sheet dead on `face_mid_x`
  {
    const AnchorPoint pr_o = resolve_bone_anchor(hd, 0.50f, 0.36f, 0.975f, {0.0f, 0.12f, 0.99f}, 0.0f);
    if (pr_o.valid) {
      const Vec3 pr_orig{face_mid_x, pr_o.pos.y, pr_o.pos.z};
      const Vec3 pr_ins{face_mid_x, frontalis_brow_pts[2].y + 0.0020f, frontalis_brow_pts[2].z};
      emit_conformal_facial("Procerus", "TA2:2068", "Musculus procerus",
                            pr_orig, pr_ins, {0.0f, 0.12f, 0.99f},
                            0.0110f * ctx.h_scale, 0.0138f * ctx.h_scale, 0.0175f * ctx.h_scale,
                            0.00058f * ctx.global_rad_scale, 0.52f, 0.94f, 1, true, false, j_cr, j_cr, 0.55f);
    }
  }

  // Pre-sample ALL paired craniofacial bony origins symmetrically around `face_mid_x`!
  // Completely eliminates L/R CT ethmoid/maxilla asymmetry (e.g. high-shooting left LLSAN!).
  const auto cor_lr   = jaw ? sym_face_anchor(jaw, 0.40f, 0.76f, 0.44f, 1.00f,  0.10f, 0.10f) : std::array<Vec3, 2>{};
  const auto buc_u_lr = sym_face_anchor(hd,  0.33f, 0.18f, 0.62f, 0.85f, -0.10f, 0.50f);
  const auto buc_l_lr = jaw ? sym_face_anchor(jaw, 0.34f, 0.44f, 0.60f, 0.88f,  0.05f, 0.46f) : std::array<Vec3, 2>{};
  const auto lao_lr   = sym_face_anchor(hd,  0.20f, 0.24f, 0.87f, 0.35f, -0.08f, 0.93f);
  const auto mn_o_lr  = jaw ? sym_face_anchor(jaw, 0.075f, 0.44f, 0.94f, 0.14f,  0.05f, 0.99f) : std::array<Vec3, 2>{};
  const auto mn_i_lr  = jaw ? sym_face_anchor(jaw, 0.058f, 0.12f, 0.95f, 0.10f, -0.25f, 0.96f) : std::array<Vec3, 2>{};
  const auto cs_o_lr  = sym_face_anchor(hd,  0.055f, 0.46f, 0.96f, 0.12f,  0.10f, 0.99f);
  const auto ns_o_lr  = sym_face_anchor(hd,  0.105f, 0.34f, 0.945f, 0.48f,  0.08f, 0.87f);
  // LLSAN strictly anchored at medial frontal process of maxilla (below medial canthus — NEVER above orbit!)
  const auto ll_o_raw = sym_face_anchor(hd,  0.095f, 0.385f, 0.955f, 0.22f, 0.06f, 0.97f);
  const float ll_y_cap = std::min(ll_o_raw[0].y, orb_med_rim[0].y - 0.0020f * ctx.h_scale);
  const std::array<Vec3, 2> ll_o_lr = {
      Vec3{ll_o_raw[0].x, ll_y_cap, ll_o_raw[0].z},
      Vec3{ll_o_raw[1].x, ll_y_cap, ll_o_raw[1].z},
  };
  const auto lls_o_lr = sym_face_anchor(hd,  0.215f, 0.32f, 0.91f, 0.32f, -0.04f, 0.94f);
  const auto zmn_o_lr = sym_face_anchor(hd,  0.315f, 0.31f, 0.85f, 0.52f, -0.04f, 0.85f);
  const auto zmj_o_lr = sym_face_anchor(hd,  0.385f, 0.30f, 0.78f, 0.64f, -0.02f, 0.76f);
  const auto dli_o_lr = jaw ? sym_face_anchor(jaw, 0.195f, 0.16f, 0.87f, 0.36f, -0.10f, 0.92f) : std::array<Vec3, 2>{};
  const auto dao_o_lr = jaw ? sym_face_anchor(jaw, 0.275f, 0.14f, 0.79f, 0.48f, -0.14f, 0.86f) : std::array<Vec3, 2>{};
  const auto au_o_lr  = sym_face_anchor(hd,  0.45f, 0.56f, 0.48f, 0.94f,  0.28f, -0.02f);
  const auto au_i_lr  = sym_face_anchor(hd,  0.46f, 0.44f, 0.46f, 0.98f,  0.05f, -0.04f);

  // -----------------------------------------------------------------------------------------
  // BILATERAL 4-LAYER CONFORMAL FACIAL MIMETIC & MASTICATORY ARCHITECTURE
  // -----------------------------------------------------------------------------------------
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    const char* suf = (si == 0) ? "_L" : "_R";
    const Vec3 mod = modiolus[static_cast<size_t>(si)];

    if (jaw) {
      // 1. Broad skull-conformal Temporalis fan (symmetrized temporal line -> coronoid)
      constexpr int kU = 13, kV = 12;
      std::vector<Vec3> tp(kU * kV), tn(kU * kV);
      std::vector<float> tt(kU * kV);
      std::vector<uint8_t> tm(kU * kV), tj(kU * kV, j_cr), tjb(kU * kV, j_jaw);
      std::vector<float> twa(kU * kV, 1.0f);
      const Vec3 cor_p = cor_lr[static_cast<size_t>(si)];
      for (int iu = 0; iu < kU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
        for (int iv = 0; iv < kV; ++iv) {
          const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
          const float uz_top = 0.66f - 0.38f * fv;
          const float uy_top = 0.56f + 0.20f * std::sin(kPi * fv);
          const auto rim_lr = sym_face_anchor(hd, 0.46f, uy_top, uz_top, 0.90f, 0.36f, 0.14f - 0.30f * fv);
          const Vec3 p_raw = lerp3(rim_lr[static_cast<size_t>(si)], cor_p, fu);
          const Vec3 out_n = normalize({s * 0.96f, 0.22f * (1.0f - fu), 0.12f * (0.5f - fv)});
          Vec3 bp{}, bn{};
          const size_t k = static_cast<size_t>(iu * kV + iv);
          if (fu < 0.72f && sk_grid.snap_outer(p_raw, out_n, 0.018f, 0.20f, bp, bn, 1)) {
            const float blend = std::clamp((fu - 0.48f) / 0.24f, 0.0f, 1.0f);
            tp[k] = lerp3(bp + bn * 0.00055f, p_raw, blend);
            tn[k] = normalize(lerp3(bn, out_n, blend));
          } else {
            tp[k] = p_raw;
            tn[k] = out_n;
          }
          const float fan_env = std::sin(kPi * fu) * (0.45f + 0.55f * std::sin(kPi * fv));
          tt[k] = (0.0013f + 0.0046f * fan_env) * ctx.global_rad_scale;
          const float tw = std::max(std::clamp((fu - 0.68f) / 0.26f, 0.0f, 1.0f),
                                    0.35f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f));
          tm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 46.0f)));
          const float jt = std::clamp((fu - 0.65f) / 0.30f, 0.0f, 1.0f);
          twa[k] = 1.0f - (jt * jt * (3.0f - 2.0f * jt));
        }
      }
      smooth_grid(tp, kU, kV, 2, true, false);
      append_curved_sheet(hm, kU, kV, tp, tn, tt, tm, tj, 0.16f, &tjb, &twa);
      ctx.record_sheet_state(std::string("Temporalis") + suf, "TA2:2106", "Musculus temporalis",
                         MuscleRegionMask::HeadNeck, false, 78.0f, 11.4f, 14.0f);

      // 2. Sculpted Two-Layer Quadrilateral Masseter (symmetrized zygomatic arch -> mandibular ramus & angle)
      constexpr int kMU = 10, kMV = 9;
      std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
      std::vector<float> mt(kMU * kMV);
      std::vector<uint8_t> mm(kMU * kMV), mj(kMU * kMV, j_cr), mjb(kMU * kMV, j_jaw);
      std::vector<float> mwa(kMU * kMV, 0.0f);
      for (int iu = 0; iu < kMU; ++iu) {
        const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
        for (int iv = 0; iv < kMV; ++iv) {
          const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
          const auto zt_lr = sym_face_anchor(hd,  0.45f, 0.25f, 0.63f - 0.20f * fv, 1.0f, -0.22f, 0.18f);
          const auto jb_lr = sym_face_anchor(jaw, 0.47f, 0.14f + 0.15f * fv, 0.47f - 0.26f * fv, 1.0f, -0.10f, 0.10f);
          const size_t k = static_cast<size_t>(iu * kMV + iv);
          mp[k] = lerp3(zt_lr[static_cast<size_t>(si)], jb_lr[static_cast<size_t>(si)], fu);
          mn[k] = normalize({s * 0.94f, -0.05f, 0.28f * (1.0f - fv)});
          const float round_m = std::sin(kPi * fu) * (0.50f + 0.50f * std::sin(kPi * fv));
          mt[k] = (0.0015f + 0.0068f * round_m) * ctx.global_rad_scale;
          const float tw = std::max(0.70f * std::clamp((0.12f - fu) / 0.12f, 0.0f, 1.0f),
                                    0.75f * std::clamp((fu - 0.86f) / 0.14f, 0.0f, 1.0f));
          mm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 42.0f)));
          const float jt = std::clamp((fu - 0.18f) / 0.42f, 0.0f, 1.0f);
          mwa[k] = 1.0f - (jt * jt * (3.0f - 2.0f * jt));
        }
      }
      smooth_grid(mp, kMU, kMV, 1, true, false);
      const Vec3 masseter_ant_mid = mp[static_cast<size_t>((kMU / 2) * kMV + 0)] +
                                    mn[static_cast<size_t>((kMU / 2) * kMV + 0)] * (0.0038f * ctx.global_rad_scale);
      append_curved_sheet(hm, kMU, kMV, mp, mn, mt, mm, mj, 0.22f, &mjb, &mwa);
      ctx.record_sheet_state(std::string("Masseter") + suf, "TA2:2103", "Musculus masseter",
                         MuscleRegionMask::HeadNeck, false, 58.0f, 12.2f, 16.0f);

      // 3. Buccinator (deep cheek wall: symmetric alveolar margins -> directly INTO Modiolus)
      {
        constexpr int kBU = 11, kBV = 7;
        std::vector<Vec3> bp(kBU * kBV), bn(kBU * kBV);
        std::vector<float> bt(kBU * kBV);
        std::vector<uint8_t> bm(kBU * kBV, 52u), bj(kBU * kBV, j_cr), bjb(kBU * kBV, j_jaw);
        std::vector<float> bwa(kBU * kBV, 0.5f);
        const Vec3 p_post_top = buc_u_lr[static_cast<size_t>(si)];
        const Vec3 p_post_bot = buc_l_lr[static_cast<size_t>(si)];
        for (int iu = 0; iu < kBU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kBU - 1);
          for (int iv = 0; iv < kBV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kBV - 1);
            const Vec3 o_v = lerp3(p_post_bot, p_post_top, fv);
            const Vec3 i_v = mod + Vec3{-s * 0.0015f, (fv - 0.5f) * 0.0115f * ctx.h_scale, -0.0012f};
            Vec3 q = lerp3(o_v, i_v, fu);
            q.x += s * 0.0034f * std::sin(kPi * fu) * ctx.h_scale;
            const Vec3 n_est = normalize({s * (0.88f - 0.25f * fu), (fv - 0.5f) * 0.18f, 0.45f + 0.30f * fu});
            Vec3 sbp{}, sbn{};
            if (iu > 0 && sk_grid.snap_outer(q, n_est, 0.012f, 0.15f, sbp, sbn, 0)) {
              const float sd = dot(q - sbp, sbn);
              if (sd < 0.00055f) q = q + sbn * (0.00055f - sd);
            }
            const size_t k = static_cast<size_t>(iu * kBV + iv);
            bp[k] = q;
            bn[k] = n_est;
            bt[k] = (0.0010f + 0.0014f * std::sin(kPi * fu)) * ctx.global_rad_scale;
            bwa[k] = fv;
          }
        }
        append_curved_sheet(hm, kBU, kBV, bp, bn, bt, bm, bj, 0.16f, &bjb, &bwa);
        ctx.record_sheet_state(std::string("Buccinator") + suf, "TA2:2089", "Musculus buccinator",
                           MuscleRegionMask::HeadNeck, false, 44.0f, 1.8f, 0.0f);
      }

      // 4. Levator Anguli Oris (deep canine fossa -> Modiolus)
      emit_conformal_facial(std::string("LevatorAnguliOris") + suf, "TA2:2082", "Musculus levator anguli oris",
                            lao_lr[static_cast<size_t>(si)], mod - Vec3{0.0f, 0.0f, 0.0008f}, {s * 0.40f, 0.0f, 0.92f},
                            0.0100f * ctx.h_scale, 0.0092f * ctx.h_scale, 0.0068f * ctx.h_scale,
                            0.00095f * ctx.global_rad_scale, 0.55f, 0.80f, 1, true, false, j_cr, j_jaw, 0.65f);

      // 5. Mentalis (broad twin chin pads seamlessly carpeting mental symphysis!)
      emit_conformal_facial(std::string("Mentalis") + suf, "TA2:2088", "Musculus mentalis",
                            mn_o_lr[static_cast<size_t>(si)], mn_i_lr[static_cast<size_t>(si)], {s * 0.14f, -0.10f, 0.98f},
                            0.0128f * ctx.h_scale, 0.0155f * ctx.h_scale, 0.0138f * ctx.h_scale,
                            0.00105f * ctx.global_rad_scale, 0.60f, 0.95f, 2, true, true, j_jaw, j_jaw, 0.70f);

      // 6. Corrugator Supercilii (sleek tapered oblique brow arch blending smoothly into brow)
      emit_conformal_facial(std::string("CorrugatorSupercilii") + suf, "TA2:2066", "Musculus corrugator supercilii",
                            cs_o_lr[static_cast<size_t>(si)], orb_sup_rim[static_cast<size_t>(si)], {s * 0.24f, 0.14f, 0.96f},
                            0.0078f * ctx.h_scale, 0.0076f * ctx.h_scale, 0.0040f * ctx.h_scale,
                            0.00062f * ctx.global_rad_scale, 0.45f, 0.94f, 1, true, false, j_cr, j_cr, 0.45f);

      // 7. Nasalis (delicate Pars transversa across upper-lateral nasal bridge + Pars alaris hugging nostril crease!)
      if (length(nasal_tip_pt - nasal_bridge_pt) > 0.005f) {
        const Vec3 ns_dorsum = lerp3(nasal_bridge_pt, nasal_tip_pt, 0.26f) + Vec3{0.0f, 0.0008f, 0.0011f};
        const Vec3 ns_orig_s = ns_o_lr[static_cast<size_t>(si)];
        emit_conformal_facial(std::string("Nasalis") + suf, "TA2:2069", "Musculus nasalis (pars transversa)",
                              ns_orig_s, ns_dorsum, {s * 0.48f, 0.16f, 0.86f},
                              0.0052f * ctx.h_scale, 0.0058f * ctx.h_scale, 0.0048f * ctx.h_scale,
                              0.00042f * ctx.global_rad_scale, 0.92f, 0.92f, 1, true, false, j_cr, j_cr, 0.45f);
        emit_conformal_facial(std::string("NasalisAlaris") + suf, "TA2:2070", "Musculus nasalis (pars alaris)",
                              ns_orig_s + Vec3{0.0f, -0.0055f * ctx.h_scale, 0.0010f * ctx.h_scale},
                              nasal_ala_pt[static_cast<size_t>(si)] + Vec3{s * 0.0008f, -0.0012f * ctx.h_scale, 0.0008f},
                              {s * 0.72f, -0.08f, 0.68f},
                              0.0044f * ctx.h_scale, 0.0048f * ctx.h_scale, 0.0038f * ctx.h_scale,
                              0.00038f * ctx.global_rad_scale, 0.85f, 0.90f, 1, true, false, j_cr, j_cr, 0.22f);
        emit_conformal_facial(std::string("DepressorSeptiNasi") + suf, "TA2:2072", "Musculus depressor septi nasi",
                              lip_insert_pt(s, 78.0f), nasal_base_pt + Vec3{s * 0.0028f * ctx.h_scale, 0.0006f, 0.0008f},
                              {s * 0.22f, -0.05f, 0.97f},
                              0.0068f * ctx.h_scale, 0.0068f * ctx.h_scale, 0.0052f * ctx.h_scale,
                              0.00055f * ctx.global_rad_scale, 0.68f, 0.88f, 1, false, true, j_cr, j_cr, 0.28f);
      }

      // --- LAYER 2 (Broad Overlapping Midface Sheets: Netter/Freilinger continuous symmetrical drape!) ---
      // 8. LLSAN (strictly mirrored below medial canthus -> upper lip & alar base!)
      emit_conformal_facial(std::string("LevatorLabiiSupAlaequeNasi") + suf, "TA2:2080", "Musculus levator labii superioris alaeque nasi",
                            ll_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 68.0f), {s * 0.26f, 0.04f, 0.96f},
                            0.0098f * ctx.h_scale, 0.0118f * ctx.h_scale, 0.0122f * ctx.h_scale,
                            0.00078f * ctx.global_rad_scale, 0.78f, 0.90f, 1, true, false, j_cr, j_cr, 0.55f);

      // 9. Levator Labii Superioris (broad flat infraorbital drape seamlessly meeting LLSAN & ZygMinor!)
      emit_conformal_facial(std::string("LevatorLabiiSuperioris") + suf, "TA2:2079", "Musculus levator labii superioris",
                            lls_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 48.0f), {s * 0.34f, 0.02f, 0.94f},
                            0.0225f * ctx.h_scale, 0.0205f * ctx.h_scale, 0.0175f * ctx.h_scale,
                            0.00085f * ctx.global_rad_scale, 0.88f, 0.88f, 1, true, false, j_cr, j_cr, 0.85f);

      // 10. Zygomaticus Minor (flat malar ribbon -> upper lip lateral to LLS!)
      emit_conformal_facial(std::string("ZygomaticusMinor") + suf, "TA2:2083", "Musculus zygomaticus minor",
                            zmn_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, 26.0f), {s * 0.48f, 0.02f, 0.88f},
                            0.0102f * ctx.h_scale, 0.0098f * ctx.h_scale, 0.0090f * ctx.h_scale,
                            0.00080f * ctx.global_rad_scale, 0.98f, 0.72f, 1, true, false, j_cr, j_cr, 0.55f);

      // 11. Zygomaticus Major (graceful flat malar ribbon -> Modiolus!)
      emit_conformal_facial(std::string("ZygomaticusMajor") + suf, "TA2:2081", "Musculus zygomaticus major",
                            zmj_o_lr[static_cast<size_t>(si)], mod + Vec3{0.0f, 0.0004f, 0.0005f}, {s * 0.56f, 0.03f, 0.83f},
                            0.0115f * ctx.h_scale, 0.0118f * ctx.h_scale, 0.0088f * ctx.h_scale,
                            0.00090f * ctx.global_rad_scale, 1.08f, 0.50f, 1, true, false, j_cr, j_jaw, 1.15f);

      // 12. Depressor Labii Inferioris (broad flat lower-lip apron seamlessly overlapping Mentalis!)
      emit_conformal_facial(std::string("DepressorLabiiInferioris") + suf, "TA2:2087", "Musculus depressor labii inferioris",
                            dli_o_lr[static_cast<size_t>(si)], lip_insert_pt(s, -56.0f), {s * 0.30f, -0.06f, 0.95f},
                            0.0225f * ctx.h_scale, 0.0210f * ctx.h_scale, 0.0185f * ctx.h_scale,
                            0.00082f * ctx.global_rad_scale, 0.82f, 0.92f, 2, true, false, j_jaw, j_jaw, 0.80f);

      // 13. Risorius (delicate thin fan hugging Buccinator from anterior Masseter -> Modiolus!)
      emit_conformal_facial(std::string("Risorius") + suf, "TA2:2085", "Musculus risorius",
                            masseter_ant_mid, mod + Vec3{s * 0.0003f, -0.0003f, 0.0007f}, {s * 0.78f, 0.0f, 0.62f},
                            0.0155f * ctx.h_scale, 0.0115f * ctx.h_scale, 0.0072f * ctx.h_scale,
                            0.00062f * ctx.global_rad_scale, 1.05f, 0.38f, 0, false, false, j_jaw, j_jaw, 0.45f);

      // --- LAYER 1 (Superficial Lower Face): Broad triangular Depressor Anguli Oris -> Modiolus! ---
      emit_conformal_facial(std::string("DepressorAnguliOris") + suf, "TA2:2086", "Musculus depressor anguli oris",
                            dao_o_lr[static_cast<size_t>(si)], mod + Vec3{0.0f, -0.0006f, 0.0010f}, {s * 0.46f, -0.05f, 0.88f},
                            0.0260f * ctx.h_scale, 0.0170f * ctx.h_scale, 0.0088f * ctx.h_scale,
                            0.00085f * ctx.global_rad_scale, 1.22f, 0.82f, 2, true, false, j_jaw, j_jaw, 0.95f);
    }

    // Auricularis Superior (symmetric flush temporal fan above ear)
    emit_conformal_facial(std::string("AuricularisSuperior") + suf, "TA2:2061", "Musculus auricularis superior",
                          au_o_lr[static_cast<size_t>(si)], au_i_lr[static_cast<size_t>(si)], {s * 0.96f, 0.16f, -0.03f},
                          0.016f * ctx.h_scale, 0.011f * ctx.h_scale, 0.005f * ctx.h_scale,
                          0.00068f * ctx.global_rad_scale, 0.55f, 0.96f, 1, true, true, j_cr, j_cr, 0.35f);
  }
}

}  // namespace bs::anatomy::muscle_detail
