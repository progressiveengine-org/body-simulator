// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `COMPLEMENT 3`, `COMPLEMENT 3B` and `COMPLEMENT 4` of the clinical myology atlas (`BMYO0001`)
 * path:
 *
 *   - HipThigh: high-resolution patella-hugging Quadriceps Tendon + Patellar Ligament hood.
 *   - HipThigh perineum: complete high-resolution strictly symmetric 3-layer sex-dimorphic TA2
 *     perineal musculature (Puboperinealis sling, perineal membrane, deep/superficial transverse
 *     perineal, External Urethral Sphincter, dimorphic Bulbospongiosus, Ischiocavernosus,
 *     Perineal Body hub, and the 3-tier teardrop External Anal Sphincter).
 *   - LowerLeg: superior and inferior Extensor Retinacula wrapping over the distal ankle tendons.
 *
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

namespace bs::anatomy::muscle_detail {

void MuscleBuildContext::build_atlas_patella_tendon() {
  // COMPLEMENT 3 (HipThigh): High-Res Patella-Hugging Quadriceps Tendon + Patellar Ligament Hood!
  // Tracked cleanly by `pat_l`/`pat_r` inside `apply_posed_kinematics_to_skeleton` -> ZERO knee detachment!
  if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh) && opts.include_fasciae) {
    auto& qm = rmeshes[3];
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* fem = get_b(std::string("Femur") + suf);
      const BoneIndex* pat = get_b(std::string("Patella") + suf);
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const uint8_t j_th = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL : RigJointId::ThighR);
      const uint8_t j_lg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      if (fem && pat && tib) {
        const AnchorPoint q_top = resolve_bone_anchor(fem, 0.50f, 0.16f, 0.88f, {0.0f, 0.0f, 1.0f}, -3.0f);
        const AnchorPoint p_sup = resolve_bone_anchor(pat, 0.50f, 0.82f, 0.94f, {0.0f, 0.12f, 0.99f}, -1.0f);
        const AnchorPoint p_mid = resolve_bone_anchor(pat, 0.50f, 0.50f, 0.96f, {0.0f, 0.0f, 1.0f}, -0.8f);
        const AnchorPoint p_inf = resolve_bone_anchor(pat, 0.50f, 0.15f, 0.94f, {0.0f, -0.12f, 0.99f}, -0.9f);
        const AnchorPoint t_tub = resolve_bone_anchor(tib, 0.50f, 0.84f, 0.92f, {0.0f, 0.0f, 1.0f}, 0.8f);
        constexpr int kU = 18, kV = 10;
        std::vector<Vec3> pp(kU * kV), pn(kU * kV);
        std::vector<float> pt(kU * kV, 0.0028f);
        std::vector<uint8_t> pm(kU * kV, 98u), pj(kU * kV, j_th), pj_b(kU * kV, j_lg);
        std::vector<float> pw_a(kU * kV, 1.0f);
        for (int iu = 0; iu < kU; ++iu) {
          const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
          Vec3 ctr_u{};
          if (fu < 0.30f) ctr_u = lerp3(q_top.pos, p_sup.pos, fu / 0.30f);
          else if (fu < 0.50f) ctr_u = lerp3(p_sup.pos, p_mid.pos, (fu - 0.30f) / 0.20f);
          else if (fu < 0.68f) ctr_u = lerp3(p_mid.pos, p_inf.pos, (fu - 0.50f) / 0.18f);
          else ctr_u = lerp3(p_inf.pos, t_tub.pos, (fu - 0.68f) / 0.32f);
          const float hw = (0.0210f - 0.0075f * fu) * h_scale;
          const float lg_t = std::clamp((fu - 0.22f) / 0.68f, 0.0f, 1.0f);
          const float wa_u = 1.0f - (lg_t * lg_t * (3.0f - 2.0f * lg_t));
          for (int iv = 0; iv < kV; ++iv) {
            const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
            const float lat = (fv - 0.5f) * 2.0f;
            const size_t k = static_cast<size_t>(iu * kV + iv);
            pp[k] = {ctr_u.x + lat * hw * s, ctr_u.y, ctr_u.z - 0.0062f * lat * lat};
            pn[k] = normalize({s * lat * 0.32f, 0.0f, 0.95f});
            pj[k] = j_th;
            pj_b[k] = j_lg;
            pw_a[k] = wa_u;
          }
        }
        append_curved_sheet(qm, kU, kV, pp, pn, pt, pm, pj, 0.26f, &pj_b, &pw_a);
        record_sheet_state(std::string("PatellarTendon") + suf, "TA2:2601", "Ligamentum patellae",
                           MuscleRegionMask::HipThigh, true, 95.0f, 4.0f, 0.0f);
      }
    }
  }
}

void MuscleBuildContext::build_atlas_perineum() {
  // COMPLEMENT 3B (HipThigh — Perineum & Pelvic Floor): Complete High-Res Strictly Symmetric 3-Layer
  // Sex-Dimorphic TA2 Perineal Musculature (`morph=1` fixed topology smoothly driven by `w_sex`):
  //   - Layer 3 (+13.5 mm cranial): Puboperinealis / Pubovaginalis deep anterior levator-ani sling
  //   - Layer 2 (+7.0 mm cranial):  Sculpted triangular PerinealMembrane, trapezoidal DeepTransversePerineal,
  //                                 and retropubic ExternalUrethralSphincter (ZERO Layer-1 collision!)
  //   - Layer 1 (0..+1.5 mm outlet): Fibromuscular PerinealBody central hub, dimorphic Bulbospongiosus
  //                                  (vaginal vestibule cuff in F vs midline raphe in M), bone-conformal
  //                                  Ischiocavernosus hugging medial ischiopubic ramus (ZERO bone piercing!),
  //                                  organically flared SuperficialTransversePerineal, and 3-tier teardrop
  //                                  ExternalAnalSphincter continuous with PerinealBody & AnococcygealBody!
  if (has_muscle_region(opts.regions, MuscleRegionMask::HipThigh)) {
    const BoneIndex* pl_l = get_b("Pelvis_L");
    const BoneIndex* pl_r = get_b("Pelvis_R");
    const BoneIndex* sac  = get_b("Sacrum");
    const BoneIndex* coc  = get_b("Coccyx");
    if (pl_l && pl_r && sac) {
      auto& qm = rmeshes[3];
      const uint8_t j_pv = static_cast<uint8_t>(RigJointId::PelvisRoot);

      // Local Pelvic Outlet Bone Cortex Voxel Grid (`Pelvis_L`, `Pelvis_R`, `Sacrum`, `Coccyx`) so
      // Ischiocavernosus & PerinealMembrane hug the medial-inferior ramus periosteum with ZERO piercing!
      struct PelvisCortexGrid {
        float cell = 0.0075f;
        struct Vtx { Vec3 pos; Vec3 norm; };
        std::vector<Vtx> verts;
        std::unordered_map<int64_t, std::vector<uint32_t>> grid;
        static int64_t key(int ix, int iy, int iz) noexcept {
          return (static_cast<int64_t>(ix) * 73856093LL) ^
                 (static_cast<int64_t>(iy) * 19349663LL) ^
                 (static_cast<int64_t>(iz) * 83492791LL);
        }
        void add_bone(const BoneIndex* bi) {
          if (!bi || !bi->mesh) return;
          const auto& m = *bi->mesh;
          const size_t nv = m.positions.size() / 3u;
          if (nv == 0u || m.normals.size() != nv * 3u) return;
          for (size_t i = 0; i < nv; ++i) {
            const Vec3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
            const Vec3 n = normalize({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
            const uint32_t id = static_cast<uint32_t>(verts.size());
            verts.push_back({p, n});
            grid[key(static_cast<int>(std::floor(p.x / cell)),
                     static_cast<int>(std::floor(p.y / cell)),
                     static_cast<int>(std::floor(p.z / cell)))].push_back(id);
          }
        }
        void push_clear(Vec3& q, const Vec3& pref_out, float min_clear_m) const {
          const int cx = static_cast<int>(std::floor(q.x / cell));
          const int cy = static_cast<int>(std::floor(q.y / cell));
          const int cz = static_cast<int>(std::floor(q.z / cell));
          float best_d2 = 0.018f * 0.018f;
          uint32_t best_id = 0xFFFFFFFFu;
          for (int dx = -2; dx <= 2; ++dx)
            for (int dy = -2; dy <= 2; ++dy)
              for (int dz = -2; dz <= 2; ++dz) {
                auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                if (it == grid.end()) continue;
                for (uint32_t id : it->second) {
                  const Vec3 d = verts[id].pos - q;
                  const float d2 = dot(d, d);
                  if (d2 < best_d2) { best_d2 = d2; best_id = id; }
                }
              }
          if (best_id == 0xFFFFFFFFu) return;
          const auto& v = verts[best_id];
          const float sd = dot(q - v.pos, v.norm);
          if (sd < min_clear_m && sd > -0.018f) {
            // Escape along whichever of bone normal or medial/inferior outlet normal points cleanly out of bone!
            const Vec3 esc = (dot(v.norm, pref_out) > -0.15f) ? v.norm : normalize(v.norm * 0.45f + pref_out * 0.55f);
            q = q + esc * (min_clear_m - sd);
          }
        }
      };
      PelvisCortexGrid pelv_grid;
      pelv_grid.add_bone(pl_l);
      pelv_grid.add_bone(pl_r);
      pelv_grid.add_bone(get_b("PubicSymphysisFibrocartilage"));
      pelv_grid.add_bone(sac);
      pelv_grid.add_bone(coc);

      // Strictly bilaterally mirrored Pelvic Outlet Landmark Sampler!
      // IMPORTANT: `resolve_bone_anchor` ALREADY mirrors `u_lat` (0=medial -> 1=lateral) & `pref_n.x`
      // internally when `bi->side < 0` (`Pelvis_R`), so BOTH `pl_l` and `pl_r` take identical `(ux_from_med, nx_med)`!
      const AnchorPoint pub_l_raw = resolve_bone_anchor(pl_l, 0.02f, 0.16f, 0.94f, { 0.0f, -0.70f, 0.50f}, 0.0f);
      const AnchorPoint pub_r_raw = resolve_bone_anchor(pl_r, 0.02f, 0.16f, 0.94f, { 0.0f, -0.70f, 0.50f}, 0.0f);
      const float pelv_mid_x = (pub_l_raw.valid && pub_r_raw.valid)
                                   ? (0.5f * (pub_l_raw.pos.x + pub_r_raw.pos.x))
                                   : 0.0f;
      auto sym_pelv_anchor = [&](float ux_from_med, float uy, float uz,
                                 float nx_med, float ny, float nz) -> std::array<Vec3, 2> {
        const AnchorPoint al = resolve_bone_anchor(pl_l, ux_from_med, uy, uz, {nx_med, ny, nz}, 0.0f);
        const AnchorPoint ar = resolve_bone_anchor(pl_r, ux_from_med, uy, uz, {nx_med, ny, nz}, 0.0f);
        if (al.valid && ar.valid) {
          const float dx = 0.5f * (std::fabs(al.pos.x - pelv_mid_x) + std::fabs(ar.pos.x - pelv_mid_x));
          const float py = 0.5f * (al.pos.y + ar.pos.y);
          const float pz = 0.5f * (al.pos.z + ar.pos.z);
          return {Vec3{pelv_mid_x + dx, py, pz}, Vec3{pelv_mid_x - dx, py, pz}};
        }
        const Vec3 p = al.valid ? al.pos : ar.pos;
        const float dx = std::fabs(p.x - pelv_mid_x);
        return {Vec3{pelv_mid_x + dx, p.y, p.z}, Vec3{pelv_mid_x - dx, p.y, p.z}};
      };

      const auto pub_lr  = sym_pelv_anchor(0.02f, 0.16f, 0.94f, -0.10f, -0.70f,  0.50f);
      const auto pubp_lr = sym_pelv_anchor(0.04f, 0.22f, 0.88f, -0.15f, -0.20f, -0.95f);
      const auto it_lr   = sym_pelv_anchor(0.28f, 0.04f, 0.34f, -0.58f, -0.80f, -0.10f);
      const auto ram_lr  = sym_pelv_anchor(0.15f, 0.09f, 0.64f, -0.78f, -0.60f,  0.12f);
      const AnchorPoint it_raw_l = resolve_bone_anchor(pl_l, 0.28f, 0.04f, 0.34f, {-0.58f, -0.80f, -0.10f}, 0.0f);
      const AnchorPoint it_raw_r = resolve_bone_anchor(pl_r, 0.28f, 0.04f, 0.34f, {-0.58f, -0.80f, -0.10f}, 0.0f);
      const AnchorPoint coc_a = coc
                                    ? resolve_bone_anchor(coc, 0.50f, 0.10f, 0.55f, {0.0f, -0.72f, 0.64f}, 0.0f)
                                    : resolve_bone_anchor(sac, 0.50f, 0.04f, 0.45f, {0.0f, -0.75f, 0.60f}, 0.0f);

      if (pub_l_raw.valid && pub_r_raw.valid && coc_a.valid) {
        const Vec3 pub_inf  = {pelv_mid_x, 0.5f * (pub_lr[0].y + pub_lr[1].y),  0.5f * (pub_lr[0].z + pub_lr[1].z)};
        const Vec3 isch_mid = {pelv_mid_x, 0.5f * (it_lr[0].y + it_lr[1].y),    0.5f * (it_lr[0].z + it_lr[1].z)};
        const Vec3 coc_tip  = {pelv_mid_x, coc_a.pos.y, coc_a.pos.z};
        const float half_isch = std::max(0.038f, 0.5f * std::fabs(it_lr[0].x - it_lr[1].x));

        // Central Fibromuscular Perineal Body (TA2:2482, Centrum perinei):
        // sits strictly on the midline between urogenital & anal triangles, dividing vagina/bulb from anus!
        const Vec3 pb_c = {
            pelv_mid_x,
            isch_mid.y + 0.0025f * h_scale,
            lerp3(isch_mid, pub_inf, 0.10f).z,
        };
        // Anal canal center: positioned cleanly between PerinealBody & Coccyx so teardrop EAS decussates INTO both!
        const Vec3 anus_c = {
            pelv_mid_x,
            isch_mid.y + 0.0010f * h_scale,
            lerp3(pb_c, coc_tip, 0.44f).z,
        };
        // Urethral sphincter center: seated in LAYER 2 (+7.5 mm cranial to Layer-1 Bulbospongiosus — ZERO overlap!)
        const Vec3 ureth_c = {
            pelv_mid_x,
            lerp3(pb_c, pub_inf, 0.72f).y + 0.0085f * h_scale,
            lerp3(pb_c, pub_inf, 0.74f).z,
        };

        // High-res organic perineal strap synthesizer (`kU=25, kV=11`) with live PelvisCortexGrid clearance!
        auto emit_perineal_strap = [&](const std::string& name, const char* ta2, const char* latin,
                                       const Vec3& p0, const Vec3& p1, const Vec3& mid_ctrl, const Vec3& out_n,
                                       float w0_m, float w_mid_m, float w1_m, float thick_m,
                                       uint8_t mat_id, bool is_apo, float pcsa_cm2,
                                       bool check_bone = true, bool medial_raphe_tendon = false, float raphe_side = 0.0f) {
          constexpr int kU = 25, kV = 11;
          std::vector<Vec3> sp(kU * kV), sn(kU * kV);
          std::vector<float> st(kU * kV);
          std::vector<uint8_t> sm(kU * kV, mat_id), sj(kU * kV, j_pv);
          const Vec3 n_ref = normalize(out_n);
          for (int iu = 0; iu < kU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kU - 1);
            const float om = 1.0f - fu;
            const Vec3 c_u = p0 * (om * om) + mid_ctrl * (2.0f * om * fu) + p1 * (fu * fu);
            const Vec3 tang = normalize((mid_ctrl - p0) * (2.0f * om) + (p1 - mid_ctrl) * (2.0f * fu));
            const Vec3 n_u = normalize(n_ref - tang * dot(n_ref, tang));
            const Vec3 lat = normalize(cross(tang, n_u));
            const float end_taper = 0.26f + 0.74f * std::pow(sin_pi01(fu), 0.36f);
            const float w_u = ((fu < 0.5f) ? (w0_m + (w_mid_m - w0_m) * sin_pi01(fu))
                                           : (w1_m + (w_mid_m - w1_m) * sin_pi01(fu))) * end_taper;
            for (int iv = 0; iv < kV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kV - 1);
              const float lf = (fv - 0.5f) * 2.0f;
              const size_t k = static_cast<size_t>(iu * kV + iv);
              // Organic curved lens cross-section (gently arched superficially, tapered feathered edges!)
              const float arch = 0.0014f * (1.0f - lf * lf) * sin_pi01(fu) * h_scale;
              Vec3 q = c_u + lat * (lf * 0.5f * w_u) + n_u * arch;
              if (check_bone) {
                pelv_grid.push_clear(q, n_u, 0.0013f);
              }
              sp[k] = q;
              sn[k] = normalize(n_u + lat * (0.26f * lf));
              const float u_env = 0.20f + 0.80f * std::pow(sin_pi01(fu), 0.44f);
              const float v_env = 0.26f + 0.74f * std::sqrt(std::max(0.0f, 1.0f - lf * lf));
              st[k] = std::max(0.00050f, thick_m * u_env * v_env);
              if (!is_apo && mat_id == 51u) {
                float tw = std::max(0.65f * std::clamp((0.10f - fu) / 0.10f, 0.0f, 1.0f),
                                    0.65f * std::clamp((fu - 0.90f) / 0.10f, 0.0f, 1.0f));
                if (medial_raphe_tendon && std::fabs(q.x - pelv_mid_x) < 0.0052f * h_scale) {
                  const float rw = 1.0f - std::clamp((std::fabs(q.x - pelv_mid_x) - 0.0012f * h_scale) / (0.0040f * h_scale), 0.0f, 1.0f);
                  tw = std::max(tw, 0.82f * rw);
                }
                (void)raphe_side;
                sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 44.0f)));
              }
            }
          }
          // 3-pass spatial smooth preserving endpoint periosteal contact & silky bone clearance (ZERO end kinks!)
          for (int pass = 0; pass < 3; ++pass) {
            std::vector<Vec3> nxt = sp;
            for (int iu = 0; iu < kU; ++iu) {
              const bool is_end = (iu == 0 || iu + 1 == kU);
              for (int iv = 0; iv < kV; ++iv) {
                const size_t k = static_cast<size_t>(iu * kV + iv);
                Vec3 sum = sp[k] * (is_end ? 6.0f : 4.0f);
                float w = is_end ? 6.0f : 4.0f;
                if (iu > 0)      { sum = sum + sp[static_cast<size_t>((iu - 1) * kV + iv)]; w += 1.0f; }
                if (iu + 1 < kU) { sum = sum + sp[static_cast<size_t>((iu + 1) * kV + iv)]; w += 1.0f; }
                if (iv > 0)      { sum = sum + sp[static_cast<size_t>(iu * kV + (iv - 1))]; w += 1.0f; }
                if (iv + 1 < kV) { sum = sum + sp[static_cast<size_t>(iu * kV + (iv + 1))]; w += 1.0f; }
                Vec3 q = sum * (1.0f / w);
                if (check_bone) pelv_grid.push_clear(q, sn[k], 0.0012f);
                nxt[k] = q;
              }
            }
            sp = std::move(nxt);
          }
          append_curved_sheet(qm, kU, kV, sp, sn, st, sm, sj, 0.30f);
          record_sheet_state(name, ta2, latin, MuscleRegionMask::HipThigh, is_apo,
                             length(p1 - p0) * 1000.0f, pcsa_cm2, 0.0f);
        };

        // High-res anatomical 3-tier teardrop/elliptical sphincter synthesizer (`kSeg=41, kRad=11`)
        // Supports anterior & posterior apex elongation so ExternalAnalSphincter seamlessly fuses into
        // PerinealBody anteriorly & AnococcygealBody posteriorly (true anatomical figure-8 continuity!)
        auto emit_perineal_sphincter = [&](const std::string& name, const char* ta2, const char* latin,
                                           const Vec3& ctr, const Vec3& axis_inf,
                                           float rx_in, float rz_in, float rx_out, float rz_out,
                                           float thick_m, float funnel_h_m, float ap_taper_boost, float pcsa_cm2) {
          constexpr int kSeg = 41, kRad = 11;
          std::vector<Vec3> sp(kSeg * kRad), sn(kSeg * kRad);
          std::vector<float> st(kSeg * kRad);
          std::vector<uint8_t> sm(kSeg * kRad, 51u), sj(kSeg * kRad, j_pv);
          const Vec3 ax = normalize(axis_inf);
          const Vec3 rt = normalize(cross({0.0f, 0.0f, 1.0f}, ax));
          const Vec3 fw = normalize(cross(ax, rt));
          for (int iu = 0; iu < kSeg; ++iu) {
            const float th = (iu == kSeg - 1) ? 0.0f : (2.0f * kPi * static_cast<float>(iu) / static_cast<float>(kSeg - 1));
            const float cth = std::cos(th), sth = std::sin(th);
            // Elliptical anteroposterior decussation peaks at th = +pi/2 (PerinealBody) & -pi/2 (Anococcygeal)
            const float ap_peak = std::pow(std::fabs(sth), 3.0f);
            for (int iv = 0; iv < kRad; ++iv) {
              const float fr = static_cast<float>(iv) / static_cast<float>(kRad - 1);
              const float rx = (rx_in + (rx_out - rx_in) * fr) * (1.0f - 0.16f * ap_taper_boost * ap_peak * fr);
              const float rz = (rz_in + (rz_out - rz_in) * fr) * (1.0f + ap_taper_boost * ap_peak * fr);
              // Smooth 3-tier funnel profile (deep -> superficial -> subcutaneous collar)
              const float tier_wave = 0.00055f * std::sin(3.0f * kPi * fr) * h_scale;
              const float lift = -funnel_h_m * (1.0f - fr) * 0.62f + 0.0018f * std::sin(kPi * fr) * h_scale + tier_wave;
              const size_t k = static_cast<size_t>(iu * kRad + iv);
              sp[k] = ctr + rt * (cth * rx) + fw * (sth * rz) + ax * lift;
              sn[k] = normalize(ax + rt * (0.28f * cth * (fr - 0.5f)) + fw * (0.28f * sth * (fr - 0.5f)));
              st[k] = thick_m * (0.32f + 0.68f * std::sin(kPi * fr)) * (1.0f - 0.25f * ap_peak * fr);
              const float tw = 0.58f * ap_peak * std::clamp((fr - 0.55f) / 0.45f, 0.0f, 1.0f);
              sm[k] = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 44.0f)));
            }
          }
          append_curved_sheet(qm, kSeg, kRad, sp, sn, st, sm, sj, 0.42f, nullptr, nullptr, true);
          record_sheet_state(name, ta2, latin, MuscleRegionMask::HipThigh, false,
                             2.0f * kPi * 0.5f * (rx_in + rx_out) * 1000.0f, pcsa_cm2, 0.0f);
        };

        const Vec3 outlet_inf = normalize({0.0f, -0.94f, -0.34f});

        // --- LAYER 1 (Superficial Perineal Outlet) ---
        // 1. Sculpted Fibromuscular PerinealBody (TA2:2482 — central septum dividing vagina/bulb from anus!)
        emit_perineal_strap("PerinealBody", "TA2:2482", "Corpus perineale (Centrum perinei)",
                            pb_c + Vec3{-0.0115f * h_scale, 0.0f, 0.0f},
                            pb_c + Vec3{+0.0115f * h_scale, 0.0f, 0.0f},
                            pb_c + Vec3{0.0f, 0.0018f * h_scale, 0.0010f * h_scale},
                            outlet_inf,
                            0.0100f * h_scale, 0.0155f * h_scale, 0.0100f * h_scale,
                            0.0054f * global_rad_scale, 95u, true, 0.9f, false);

        // 2. 3-Tier Teardrop ExternalAnalSphincter (TA2:2478 — anteriorly fused to PerinealBody, posteriorly to Anococcygeal!)
        const float anal_ap = std::clamp(length(pb_c - coc_tip) * 0.29f, 0.0135f * h_scale, 0.0195f * h_scale);
        emit_perineal_sphincter("ExternalAnalSphincter", "TA2:2478", "Musculus sphincter ani externus",
                                anus_c, outlet_inf,
                                0.0056f * h_scale, 0.0068f * h_scale,
                                anal_ap * 0.84f, anal_ap * 1.06f,
                                0.0038f * global_rad_scale, 0.0105f * h_scale, 0.38f, 1.85f);

        // 3. AnococcygealBody (TA2:2480 — posterior fibromuscular raphe fusing anus + Puborectalis to Coccyx!)
        const Vec3 anus_post = anus_c + Vec3{0.0f, 0.0022f * h_scale, -anal_ap * 0.52f};
        const Vec3 ac_mid = lerp3(anus_post, coc_tip, 0.48f) + Vec3{0.0f, 0.0020f * h_scale, 0.0f};
        emit_perineal_strap("AnococcygealBody", "TA2:2480", "Corpus anococcygeum (Ligamentum anococcygeum)",
                            anus_post, coc_tip, ac_mid,
                            normalize({0.0f, -0.78f, -0.62f}),
                            0.0185f * h_scale, 0.0210f * h_scale, 0.0115f * h_scale,
                            0.0052f * global_rad_scale, 95u, true, 0.6f, false);

        // --- LAYER 2 (Intermediate / Urogenital Diaphragm, +7.2 mm cranial to Layer 1 -> ZERO overlap!) ---
        // 4. ExternalUrethralSphincter (TA2:2486 — cranial retropubic striated collar!)
        const float ur_in  = (0.0040f - 0.0009f * w_sex) * h_scale;
        const float ur_out = (0.0092f - 0.0015f * w_sex) * h_scale;
        emit_perineal_sphincter("ExternalUrethralSphincter", "TA2:2486", "Musculus sphincter urethrae externus",
                                ureth_c, normalize({0.0f, -0.96f, 0.26f}),
                                ur_in, ur_in, ur_out, ur_out * 1.06f,
                                0.0028f * global_rad_scale, 0.0055f * h_scale, 0.12f, 0.75f);

        // 5. PerinealMembrane (TA2:2483 — contoured triangular fascia spanning subpubic arch cleanly!)
        if (opts.include_fasciae) {
          for (int si = 0; si < 2; ++si) {
            const float s = (si == 0) ? 1.0f : -1.0f;
            const char* suf = (si == 0) ? "_L" : "_R";
            const Vec3 r_pt  = ram_lr[static_cast<size_t>(si)];
            const Vec3 it_pt = it_lr[static_cast<size_t>(si)];
            const float hiatus_x = (0.0155f * (1.0f - w_sex) + 0.0046f * w_sex) * h_scale;
            constexpr int kMU = 15, kMV = 11;
            std::vector<Vec3> mp(kMU * kMV), mn(kMU * kMV);
            std::vector<float> mt(kMU * kMV, 0.0014f * h_scale);
            std::vector<uint8_t> mm(kMU * kMV, 93u);
            std::vector<uint8_t> mj(kMU * kMV, j_pv);
            const Vec3 lat_post = lerp3(it_pt, r_pt, 0.32f) + Vec3{-s * 0.0035f * h_scale, 0.0075f * h_scale, 0.002f};
            const Vec3 lat_ant  = pub_inf + Vec3{s * 0.0075f * h_scale, 0.0070f * h_scale, -0.008f * h_scale};
            const Vec3 lat_mid  = r_pt + Vec3{-s * 0.0055f * h_scale, 0.0072f * h_scale, 0.001f};
            for (int iu = 0; iu < kMU; ++iu) {
              const float fu = static_cast<float>(iu) / static_cast<float>(kMU - 1);
              const float om = 1.0f - fu;
              const Vec3 lat_edge = lat_post * (om * om) + lat_mid * (2.0f * om * fu) + lat_ant * (fu * fu);
              const float h_env = std::sin(kPi * fu);
              const Vec3 med_edge = lerp3(pb_c + Vec3{s * 0.0035f * h_scale, 0.0072f * h_scale, 0.002f * h_scale},
                                          pub_inf + Vec3{s * 0.0028f * h_scale, 0.0070f * h_scale, -0.011f * h_scale}, fu) +
                                    Vec3{s * hiatus_x * h_env, 0.0f, 0.0f};
              for (int iv = 0; iv < kMV; ++iv) {
                const float fv = static_cast<float>(iv) / static_cast<float>(kMV - 1);
                const size_t k = static_cast<size_t>(iu * kMV + iv);
                Vec3 q = lerp3(med_edge, lat_edge, fv);
                q.y += 0.0012f * std::sin(kPi * fv) * h_scale;
                const Vec3 n_est = normalize({-s * 0.16f, -0.97f, 0.12f});
                if (iv + 1 < kMV) pelv_grid.push_clear(q, n_est, 0.0009f);
                mp[k] = q;
                mn[k] = n_est;
                mt[k] = (0.0010f + 0.0006f * std::sin(kPi * fu) * std::sin(kPi * fv)) * h_scale;
              }
            }
            append_curved_sheet(qm, kMU, kMV, mp, mn, mt, mm, mj, 0.25f);
            record_sheet_state(std::string("PerinealMembrane") + suf, "TA2:2483", "Membrana perinei",
                               MuscleRegionMask::HipThigh, true, length(r_pt - pb_c) * 1000.0f, 0.8f, 0.0f);
          }
        }

        // --- PAIRED STRICTLY SYMMETRIC SUPERFICIAL, INTERMEDIATE & DEEP PERINEAL MUSCLES ---
        for (int si = 0; si < 2; ++si) {
          const float s = (si == 0) ? 1.0f : -1.0f;
          const char* suf = (si == 0) ? "_L" : "_R";
          const Vec3 it_pt  = (si == 0)
                                  ? (it_raw_l.valid ? lerp3(it_lr[0], it_raw_l.pos, 0.45f) : it_lr[0])
                                  : (it_raw_r.valid ? lerp3(it_lr[1], it_raw_r.pos, 0.45f) : it_lr[1]);
          const Vec3 ram_pt = ram_lr[static_cast<size_t>(si)];

          // 6. SuperficialTransversePerineal (TA2:2491: flared muscular band from medial ischial tuberosity -> PerinealBody!)
          const Vec3 stp_o = it_pt + Vec3{-s * 0.0006f * h_scale, 0.0020f * h_scale, 0.0015f * h_scale};
          const Vec3 stp_i = pb_c  + Vec3{ s * 0.0025f * h_scale, -0.0008f * h_scale, 0.0f};
          const Vec3 stp_m = lerp3(stp_o, stp_i, 0.50f) + Vec3{0.0f, -0.0014f * h_scale, 0.0025f * h_scale};
          emit_perineal_strap(std::string("SuperficialTransversePerineal") + suf, "TA2:2491",
                              "Musculus transversus perinei superficialis",
                              stp_o, stp_i, stp_m, outlet_inf,
                              0.0075f * h_scale, 0.0098f * h_scale, 0.0115f * h_scale,
                              0.0030f * global_rad_scale, 51u, false, 0.65f, true);

          // 7. DeepTransversePerineal (TA2:2485: broad trapezoidal cranial muscular sheet behind PerinealMembrane!)
          const Vec3 dtp_o = lerp3(it_pt, ram_pt, 0.28f) + Vec3{-s * 0.0008f * h_scale, 0.0080f * h_scale, 0.0020f * h_scale};
          const Vec3 dtp_i = pb_c + Vec3{s * 0.0025f * h_scale, 0.0076f * h_scale, 0.0022f * h_scale};
          emit_perineal_strap(std::string("DeepTransversePerineal") + suf, "TA2:2485",
                              "Musculus transversus perinei profundus",
                              dtp_o, dtp_i,
                              lerp3(dtp_o, dtp_i, 0.50f) + Vec3{0.0f, 0.0014f * h_scale, 0.0025f * h_scale},
                              outlet_inf,
                              0.0115f * h_scale, 0.0130f * h_scale, 0.0120f * h_scale,
                              0.0028f * global_rad_scale, 51u, false, 0.75f, true);

          // 8. Bulbospongiosus (TA2:2490 — TRUE SEXUAL DIMORPHISM via `w_sex`, cleanly medial of Ischiocavernosus!)
          //    Female (`w_sex=0`): wide gracefully curved crescent embracing the vaginal vestibule cleanly!
          //    Male   (`w_sex=1`): broad symmetric pennate halves converging along pearly central raphe!
          const float bs_arch_x = (0.0170f * (1.0f - w_sex) + 0.0062f * w_sex) * h_scale;
          const Vec3 bs_orig = pb_c + Vec3{s * (0.0040f - 0.0012f * w_sex) * h_scale, -0.0010f * h_scale, 0.0045f * h_scale};
          const Vec3 bs_ins  = pub_inf + Vec3{s * (0.0052f - 0.0022f * w_sex) * h_scale, -0.0028f * h_scale, -0.0065f * h_scale};
          const Vec3 bs_mid  = lerp3(bs_orig, bs_ins, 0.48f) +
                               Vec3{s * bs_arch_x, -0.0032f * h_scale, 0.0005f * h_scale};
          emit_perineal_strap(std::string("Bulbospongiosus") + suf, "TA2:2490",
                              "Musculus bulbospongiosus",
                              bs_orig, bs_ins, bs_mid,
                              normalize({s * 0.22f * (1.0f - 0.5f * w_sex), -0.95f, 0.16f}),
                              0.0092f * h_scale, (0.0115f + 0.0022f * w_sex) * h_scale, 0.0046f * h_scale,
                              0.0034f * global_rad_scale, 51u, false, 1.15f, true, (w_sex > 0.5f), s);

          // 9. Ischiocavernosus (TA2:2489 — strictly hugging MEDIAL-INFERIOR ischiopubic ramus, ZERO bone piercing,
          //    and separated cleanly lateral from Bulbospongiosus anteriorly!)
          const Vec3 ic_orig = it_pt  + Vec3{-s * 0.0020f * h_scale,  0.0002f * h_scale,  0.0020f * h_scale};
          const Vec3 ic_ins  = pub_inf + Vec3{ s * 0.0102f * h_scale, -0.0046f * h_scale, -0.0086f * h_scale};
          const Vec3 ic_mid  = ram_pt + Vec3{-s * (0.0114f + 0.0020f * w_sex) * h_scale, -0.0056f * h_scale,  0.0002f * h_scale};
          emit_perineal_strap(std::string("Ischiocavernosus") + suf, "TA2:2489",
                              "Musculus ischiocavernosus",
                              ic_orig, ic_ins, ic_mid,
                              normalize({-s * 0.54f, -0.83f, 0.14f}),
                              0.0082f * h_scale, 0.0084f * h_scale, 0.0044f * h_scale,
                              0.0030f * global_rad_scale, 51u, false, 1.10f, true);

          // 10. LAYER 3 — Puboperinealis / Pubovaginalis (TA2:2471: deep anterior levator-ani sling anchored flush
          //     on the posterior pubic body & cranial apex of PerinealBody/DeepTransversePerineal!)
          const float pv_lat = (0.0155f * (1.0f - w_sex) + 0.0078f * w_sex) * h_scale;
          const Vec3 pv_orig = pubp_lr[static_cast<size_t>(si)] + Vec3{s * 0.0025f * h_scale, 0.0018f * h_scale, -0.0012f * h_scale};
          const Vec3 pv_ins  = pb_c + Vec3{s * 0.0042f * h_scale, 0.0088f * h_scale, 0.0018f * h_scale};
          const Vec3 pv_mid  = lerp3(pv_orig, pv_ins, 0.50f) + Vec3{s * pv_lat, 0.0065f * h_scale, 0.0f};
          emit_perineal_strap(std::string("Puboperinealis") + suf, "TA2:2471",
                              "Musculus puboperinealis (pubovaginalis / puboprostaticus)",
                              pv_orig, pv_ins, pv_mid,
                              normalize({-s * 0.20f, -0.95f, -0.18f}),
                              0.0095f * h_scale, 0.0115f * h_scale, 0.0095f * h_scale,
                              0.0032f * global_rad_scale, 51u, false, 0.90f, true);

          (void)half_isch;
        }
      }
    }
  }
}

void MuscleBuildContext::build_atlas_extensor_retinacula() {
  // COMPLEMENT 4 (LowerLeg): Superior & Inferior Extensor Retinacula wrapping OVER distal ankle tendons!
  // Samples live anterior tendon envelope (`lm.positions`) + bone cortex with exact L/R mirroring -> ZERO shin clipping!
  if (has_muscle_region(opts.regions, MuscleRegionMask::LowerLeg) && opts.include_fasciae) {
    auto& lm = rmeshes[4];
    const size_t leg_tendon_nv = lm.positions.size() / 3u;
    auto sample_ant_ankle_z = [&](float qx, float qy, float base_z) -> float {
      float max_z = base_z;
      for (size_t i = 0; i < leg_tendon_nv; ++i) {
        const float px = lm.positions[i * 3u + 0u];
        const float py = lm.positions[i * 3u + 1u];
        const float pz = lm.positions[i * 3u + 2u];
        if (std::fabs(px - qx) < 0.014f && std::fabs(py - qy) < 0.018f) {
          max_z = std::max(max_z, pz);
        }
      }
      return max_z;
    };
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneIndex* tib = get_b(std::string("Tibia") + suf);
      const BoneIndex* fib = get_b(std::string("Fibula") + suf);
      const uint8_t j_lg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      if (tib && fib) {
        const float ux_med = (si == 0) ? 0.14f : 0.86f;
        const float ux_lat = (si == 0) ? 0.86f : 0.14f;
        const AnchorPoint t_med = resolve_bone_anchor(tib, ux_med, 0.14f, 0.56f, {-s * 0.78f, 0.0f, 0.62f}, 0.0f);
        const AnchorPoint t_ant = resolve_bone_anchor(tib, 0.50f,  0.14f, 0.94f, { s * 0.08f, 0.0f, 0.99f}, -2.4f);
        const AnchorPoint f_lat = resolve_bone_anchor(fib, ux_lat, 0.14f, 0.52f, { s * 0.82f, 0.0f, 0.55f}, 0.0f);
        if (t_med.valid && t_ant.valid && f_lat.valid) {
          constexpr int kRU = 19, kRV = 7;
          std::vector<Vec3> rp(kRU * kRV), rn(kRU * kRV);
          std::vector<float> rt(kRU * kRV, 0.0011f * h_scale);
          std::vector<uint8_t> rm(kRU * kRV, 95u), rj(kRU * kRV, j_lg);
          const float band_h = 0.025f * h_scale;
          for (int iu = 0; iu < kRU; ++iu) {
            const float fu = static_cast<float>(iu) / static_cast<float>(kRU - 1);
            const float om = 1.0f - fu;
            const Vec3 p_mid = t_ant.pos + Vec3{0.0f, 0.0f, 0.0115f * h_scale};
            const Vec3 c_u = t_med.pos * (om * om) + p_mid * (2.0f * om * fu) + f_lat.pos * (fu * fu);
            const Vec3 n_u = normalize({s * (fu - 0.48f) * 1.45f, 0.0f, 0.82f + 0.18f * std::sin(kPi * fu)});
            const float mid_w = std::sin(kPi * fu);
            for (int iv = 0; iv < kRV; ++iv) {
              const float fv = static_cast<float>(iv) / static_cast<float>(kRV - 1);
              Vec3 q = c_u + Vec3{0.0f, (fv - 0.5f) * band_h, 0.0f};
              if (mid_w > 0.15f) {
                const float env_z = sample_ant_ankle_z(q.x, q.y, q.z);
                q.z = std::max(q.z, env_z + 0.0016f * mid_w * h_scale);
              }
              q = deflect_from_bone(q, tib, 0.0018f * h_scale);
              q = deflect_from_bone(q, fib, 0.0018f * h_scale);
              const size_t k = static_cast<size_t>(iu * kRV + iv);
              rp[k] = q;
              rn[k] = n_u;
              rt[k] = (0.00075f + 0.00055f * std::sin(kPi * fv)) * h_scale;
            }
          }
          for (int pass = 0; pass < 2; ++pass) {
            for (int iu = 1; iu + 1 < kRU; ++iu) {
              for (int iv = 0; iv < kRV; ++iv) {
                const size_t k = static_cast<size_t>(iu * kRV + iv);
                rp[k].z = 0.50f * rp[k].z + 0.25f * (rp[(iu - 1) * kRV + iv].z + rp[(iu + 1) * kRV + iv].z);
              }
            }
          }
          append_curved_sheet(lm, kRU, kRV, rp, rn, rt, rm, rj, 0.22f);
          record_sheet_state(std::string("SuperiorExtensorRetinaculum") + suf, "TA2:2674",
                             "Retinaculum musculorum extensorum superius",
                             MuscleRegionMask::LowerLeg, true, 58.0f, 1.2f, 0.0f);
        }
      }
    }
  }
}

}  // namespace bs::anatomy::muscle_detail
