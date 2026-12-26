// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 5: Kidneys, Adrenal Glands, Ureters, Urinary Bladder & Renal Vasculature.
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
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"

namespace bs::anatomy {

using namespace viscera_detail;

// ================================================================================================
// Phase 4 Wave 5: Renal, Urinary & Adrenal System Runtime Attachment & Clinical Audits
// ================================================================================================

RenalOrganBuildResult attach_renal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RenalOrganOptions& opt) {
  RenalOrganBuildResult res{};
  physiology::RenalPhysiologyInput ri{};
  ri.map_mmhg = opt.map_mmhg;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  ri.hydration_state_01 = opt.hydration_state_01;
  ri.bladder_fill_01 = opt.bladder_fill_01;
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.stress_sympathetic_01 = opt.stress_sympathetic_01;
  res.physio = physiology::evaluate_renal_physiology(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-5 renal/urinary/adrenal parts (preserve Waves 1-4!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_renal_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  BoneSpatialHash bone_hash;
  if (opt.enforce_abdominopelvic_clearance) bone_hash.build(skel, true);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  MeshAccum acc_kidneys, acc_adrenals, acc_urinary, acc_vessels;
  acc_kidneys.init("FMA7203", "Organ_Kidneys", BoneMaterialKind::RenalCapsule, 48.0f);
  acc_adrenals.init("FMA9604", "Organ_AdrenalGlands", BoneMaterialKind::AdrenalGland, 22.0f);
  acc_urinary.init("FMA15900", "Organ_UretersBladder", BoneMaterialKind::UrinaryBladderWall, 24.0f);
  acc_vessels.init("FMA14751", "Organ_RenalVessels", BoneMaterialKind::SystemicArtery, 42.0f);

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::RenalUrinary)) continue;
    const auto role = static_cast<RenalStructureRole>(s.role_id);

    const bool is_kidney = (role == RenalStructureRole::LeftKidney || role == RenalStructureRole::RightKidney);
    const bool is_adrenal = (role == RenalStructureRole::LeftAdrenal || role == RenalStructureRole::RightAdrenal);
    const bool is_urinary = (role == RenalStructureRole::LeftUreterPelvis ||
                             role == RenalStructureRole::RightUreterPelvis ||
                             role == RenalStructureRole::UrinaryBladder ||
                             role == RenalStructureRole::Urethra);
    const bool is_vessel = (role == RenalStructureRole::RenalArteryTree ||
                            role == RenalStructureRole::RenalVeinTree ||
                            role == RenalStructureRole::SuprarenalArteries ||
                            role == RenalStructureRole::SuprarenalVeins ||
                            role == RenalStructureRole::CommonIliacArteries ||
                            role == RenalStructureRole::CommonIliacVeins);

    if (opt.view_mode == RenalViewMode::RenalVascularCast) {
      if (!is_vessel) continue;
    } else if (opt.view_mode == RenalViewMode::UrinaryTractOnly) {
      if (!is_kidney && !is_urinary) continue;
    }

    if (is_kidney && !opt.include_kidneys) continue;
    if (is_adrenal && !opt.include_adrenals) continue;
    if (is_urinary && !opt.include_ureters_bladder) continue;
    if (is_vessel && !opt.include_renal_vessels) continue;

    float cyc_w = res.physio.respiratory_descent_01;
    if (role == RenalStructureRole::UrinaryBladder) {
      cyc_w = res.physio.bladder_distension_01;
    } else if (role == RenalStructureRole::Urethra) {
      cyc_w = 0.0f;
    } else if (role == RenalStructureRole::CommonIliacArteries || role == RenalStructureRole::CommonIliacVeins) {
      cyc_w = 0.35f;
    }

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 seg_ctr{};
    for (size_t i = 0; i < nv; ++i) {
      V3 p{
          s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[i * 3u + 2u]) * s.scale_cycle * cyc_w,
      };
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      seg_ctr = seg_ctr + p;
    }
    if (nv > 0u) seg_ctr = seg_ctr * (1.0f / static_cast<float>(nv));

    // Female 3-compartment pelvic dimorphism (DeLancey / Hricak Pelvic MRI):
    // Contour the female Urinary Bladder cleanly into the anterior retropubic compartment with
    // a smooth posterosuperior vesicouterine impression so the anteverted Uterus & Cervix seat
    // physiologically behind/over the bladder dome without interpenetration, while keeping the
    // inferior bladder neck & trigone locked seamlessly to the live Urethra and Ureters!
    if (role == RenalStructureRole::UrinaryBladder && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float b_ymn = 1e9f, b_ymx = -1e9f, b_zmn = 1e9f, b_zmx = -1e9f;
      for (const auto& pp : pts) {
        b_ymn = std::min(b_ymn, pp.y); b_ymx = std::max(b_ymx, pp.y);
        b_zmn = std::min(b_zmn, pp.z); b_zmx = std::max(b_zmx, pp.z);
      }
      const float b_yspan = std::max(0.02f, b_ymx - b_ymn);
      const float b_zspan = std::max(0.02f, b_zmx - b_zmn);
      for (auto& pp : pts) {
        const float uy = std::clamp((pp.y - b_ymn) / b_yspan, 0.0f, 1.0f);
        const float uz = std::clamp((pp.z - b_zmn) / b_zspan, 0.0f, 1.0f);
        // Keep inferior bladder neck (uy < 0.08) anchored seamlessly to live Urethra!
        const float wy = std::clamp((uy - 0.06f) / 0.28f, 0.0f, 1.0f);
        const float wy_sm = wy * wy * (3.0f - 2.0f * wy);
        // Pull posterior wall gently forward into anterior retropubic compartment (+16.5 mm posterior -> +2 mm anterior)
        const float post_w = std::pow(1.0f - uz, 1.35f);
        pp.z += (0.0165f * post_w + 0.0020f * (1.0f - post_w)) * fem_w * wy_sm * h_scale;
        // Subtle vesicouterine dome contour on posterosuperior bladder roof where anteverted uterus rests
        pp.y -= 0.0075f * fem_w * (uy * uy) * (0.45f + 0.55f * (1.0f - uz)) * h_scale;
        // Gentle lateral widening (+6.5%) to preserve physiological detrusor volume
        pp.x = seg_ctr.x + (pp.x - seg_ctr.x) * (1.0f + 0.065f * fem_w * std::sin(kPi * uy));
      }
    }

    // Live retroperitoneal & retropubic cortical bone clearance (Ribs 11-12, T11-L5, Sacrum, Pelvis_L/R, Pubic Symphysis!)
    if (opt.enforce_abdominopelvic_clearance && !bone_hash.samples.empty()) {
      const bool is_tube = is_vessel || role == RenalStructureRole::LeftUreterPelvis ||
                           role == RenalStructureRole::RightUreterPelvis ||
                           role == RenalStructureRole::Urethra;
      const float clr_m = (role == RenalStructureRole::UrinaryBladder) ? 0.0034f : 0.0028f;
      const std::vector<V3> orig_pts = pts;
      size_t total_moved = 0u;
      for (int pass = 0; pass < 14; ++pass) {
        size_t moved = 0u;
        const float gain = (pass < 8) ? 1.0f : 0.72f;
        for (size_t i = 0; i < nv; ++i) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
            const std::string& bn = skel.parts[bs.part_idx].name;
            const bool is_axial =
                (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                 std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
            const float t_pelv = std::clamp(
                (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
            const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
            const V3 tgt{0.0f, bs.pos.y, cav_z};
            const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
            const float sd = dot3(pts[i] - bs.pos, pdir);
            if (sd < clr_m) {
              pts[i] = pts[i] + pdir * std::min(0.015f, (clr_m - sd) * gain);
              ++moved;
            }
          }
        }
        total_moved += moved;
        if (moved == 0u) break;
      }
      res.clearance_pushes += total_moved;
      if (!is_tube && total_moved > 0u && !s.indices.empty()) {
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t ti = 0; ti + 2u < s.indices.size(); ti += 3u) {
          const uint32_t a = s.indices[ti], b = s.indices[ti + 1u], c = s.indices[ti + 2u];
          if (a < nv && b < nv && c < nv) {
            adj[a].push_back(b); adj[b].push_back(a);
            adj[b].push_back(c); adj[c].push_back(b);
            adj[c].push_back(a); adj[a].push_back(c);
          }
        }
        std::vector<V3> disp(nv), tmp(nv);
        for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
        const int sm_iters = is_kidney ? 14 : 6;
        for (int sm = 0; sm < sm_iters; ++sm) {
          for (size_t i = 0; i < nv; ++i) {
            V3 acc = disp[i] * 2.0f;
            float wt = 2.0f;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
        for (int pass = 0; pass < 14; ++pass) {
          size_t moved = 0u;
          const float g_step = (pass < 8) ? 0.90f : 0.65f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.017f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_axial =
                  (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                   std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                  bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
              const float t_pelv = std::clamp(
                  (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_hash.pelv_ctr.y), 0.0f, 1.0f);
              const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_hash.pelv_ctr.z * t_pelv;
              const V3 tgt{0.0f, bs.pos.y, cav_z};
              const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
              const float sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.014f, (clr_m - sd) * g_step);
                ++moved;
              }
            }
          }
          if (moved == 0u) break;
        }
      }
    }

    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    // Optional Analytical Coronal Half-Section of BOTH Kidneys (`RenalCoronalCutaway`):
    // Opens anterior renal hemisphere and constructs a richly sculpted coronal parenchymal section face
    // showing the outer fibrous capsule, warm granular outer Renal Cortex, 8 radial crimson-plum Medullary
    // Pyramids of Malpighi separated by Renal Columns of Bertin, and an open medial Renal Sinus framing
    // the authentic MRI Minor/Major Calyces, Renal Pelvis & Intrarenal Segmental Vessels!
    if (opt.view_mode == RenalViewMode::RenalCoronalCutaway && is_kidney) {
      // Recompute live post-clearance kidney center & medial hilum focus
      V3 kctr{};
      float xmn = 1e9f, xmx = -1e9f, ymn = 1e9f, ymx = -1e9f;
      for (const auto& p : pts) {
        kctr = kctr + p;
        xmn = std::min(xmn, p.x); xmx = std::max(xmx, p.x);
        ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
      }
      if (!pts.empty()) kctr = kctr * (1.0f / static_cast<float>(pts.size()));
      const float side_sgn = (role == RenalStructureRole::LeftKidney) ? 1.0f : -1.0f;
      const float z_cut = kctr.z - 0.002f;

      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Lumbar));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        uint32_t cv[2];
        int pn = 0, cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            const uint32_t nid = interp_v(tv[e], tv[ne], a);
            poly[pn++] = nid;
            if (cn < 2) cv[cn++] = nid;
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
          if (cn == 2) cut_edges.push_back({cv[0], cv[1]});
        }
      }
      tris = std::move(clipped);

      // Build a seam-free 160x16 smooth polar coronal parenchymal cutaway surface (Outer Fibrous Capsule ->
      // Granular Outer Renal Cortex -> 8 Radial Crimson-Plum Medullary Pyramids of Malpighi separated by
      // Renal Columns of Bertin -> Open Medial Renal Sinus cradling the authentic MRI Calyces & Vessels!)
      if (!cut_edges.empty()) {
        const V3 hilum_c{
            (side_sgn > 0.0f) ? (xmn + 0.16f * (xmx - xmn)) : (xmx - 0.16f * (xmx - xmn)),
            kctr.y,
            z_cut};
        constexpr int kNPhi = 160;
        constexpr int kNR = 16;
        std::array<float, kNPhi> rad_bin{};
        std::array<int, kNPhi> cnt_bin{};
        rad_bin.fill(0.0f);
        cnt_bin.fill(0);
        for (const auto& [ea, eb] : cut_edges) {
          for (int sub = 0; sub <= 2; ++sub) {
            const V3 bp = lerp3(pts[ea], pts[eb], static_cast<float>(sub) * 0.5f);
            const float dx = (bp.x - kctr.x) * side_sgn;
            const float dy = bp.y - kctr.y;
            const float r = std::sqrt(dx * dx + dy * dy);
            float phi = std::atan2(dy, dx);
            if (phi < 0.0f) phi += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(phi / (2.0f * kPi) * kNPhi)), 0, kNPhi - 1);
            rad_bin[bi] = std::max(rad_bin[bi], r);
            cnt_bin[bi] += 1;
          }
        }
        // Fill any empty bins cleanly via circular interpolation, then smooth contour gently (zero fringes!)
        for (int pass = 0; pass < 16; ++pass) {
          auto nxt = rad_bin;
          auto ncnt = cnt_bin;
          for (int i = 0; i < kNPhi; ++i) {
            if (cnt_bin[i] > 0) continue;
            const int l = (i + kNPhi - 1) % kNPhi, r = (i + 1) % kNPhi;
            float s = 0.0f; int c = 0;
            if (cnt_bin[l] > 0) { s += rad_bin[l]; ++c; }
            if (cnt_bin[r] > 0) { s += rad_bin[r]; ++c; }
            if (c > 0) { nxt[i] = s / static_cast<float>(c); ncnt[i] = 1; }
          }
          rad_bin = nxt; cnt_bin = ncnt;
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto nxt = rad_bin;
          for (int i = 0; i < kNPhi; ++i) {
            nxt[i] = 0.25f * rad_bin[(i + kNPhi - 1) % kNPhi] + 0.50f * rad_bin[i] + 0.25f * rad_bin[(i + 1) % kNPhi];
          }
          rad_bin = nxt;
        }

        std::vector<V3> sec_p;
        std::vector<uint32_t> sec_t;
        std::vector<uint8_t> sec_m, sec_ao;
        sec_p.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_m.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_ao.reserve(static_cast<size_t>(kNPhi * (kNR + 1)));
        sec_t.reserve(static_cast<size_t>(kNPhi * kNR * 6));

        for (int ip = 0; ip < kNPhi; ++ip) {
          const float phi = (2.0f * kPi * static_cast<float>(ip)) / static_cast<float>(kNPhi);
          const float r_out = rad_bin[ip] * 0.992f;
          const V3 bpt{kctr.x + side_sgn * std::cos(phi) * r_out, kctr.y + std::sin(phi) * r_out, z_cut};

          const float dx_h = (bpt.x - hilum_c.x) * side_sgn;
          const float dy_h = (bpt.y - hilum_c.y) * 0.72f;
          const float ang = std::atan2(dy_h, dx_h);  // [-PI, +PI], 0 = straight lateral convexity
          const float abs_ang = std::fabs(ang);
          const float hilum_fade = std::clamp(1.0f - (abs_ang - 1.68f) / 0.82f, 0.14f, 1.0f);
          const float reach = 0.66f * hilum_fade;

          constexpr float kNumPyr = 8.0f;
          const float u_arc = (ang + 1.92f) / 3.84f;
          const float lobe_f = u_arc * kNumPyr;
          const float frac_lobe = lobe_f - std::floor(lobe_f);
          const float dist_lobe = std::fabs(frac_lobe - 0.5f) * 2.0f;
          const bool in_arc = (abs_ang < 1.90f) && (hilum_fade > 0.40f);

          for (int ir = 0; ir <= kNR; ++ir) {
            const float fr = static_cast<float>(ir) / static_cast<float>(kNR);
            V3 p = lerp3(bpt, hilum_c, fr * reach);

            const float r_pyr_t = std::clamp((fr - 0.30f) / 0.64f, 0.0f, 1.0f);
            // Smooth arched medullary pyramid base narrowing cleanly to rounded papilla!
            const float base_arch = std::sin(std::clamp(r_pyr_t * kPi, 0.0f, kPi) * 0.58f + 0.42f);
            const float pyr_half_w = 0.78f * (1.0f - 0.74f * r_pyr_t) * base_arch;
            const bool is_pyramid = in_arc && (fr >= 0.31f && fr <= 0.94f) && (dist_lobe < pyr_half_w);

            float dz = 0.0f;
            if (is_pyramid) {
              const float core = std::clamp(1.0f - dist_lobe / std::max(0.08f, pyr_half_w), 0.0f, 1.0f);
              dz = 0.0012f * core - 0.0018f * fr * fr;
            } else {
              dz = -0.0002f - 0.0022f * fr * fr;
            }
            p.z = z_cut + dz * std::clamp(fr * 4.5f, 0.0f, 1.0f);
            sec_p.push_back(p);

            if (fr < 0.045f) {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalCapsule));
              sec_ao.push_back(222u);
            } else if (is_pyramid) {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalMedullaPyramid));
              const float core = std::clamp(1.0f - dist_lobe / std::max(0.08f, pyr_half_w), 0.0f, 1.0f);
              sec_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(158.0f + 68.0f * core), 120L, 236L)));
            } else {
              sec_m.push_back(static_cast<uint8_t>(BoneMaterialKind::RenalCortex));
              sec_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(234.0f - 54.0f * fr), 145L, 242L)));
            }
          }
        }
        // Stitch closed continuous polar grid with strictly outward +Z winding (ZERO seams or flipped normals!)
        for (int ip = 0; ip < kNPhi; ++ip) {
          const int nip = (ip + 1) % kNPhi;
          for (int ir = 0; ir < kNR; ++ir) {
            const uint32_t a = static_cast<uint32_t>(ip * (kNR + 1) + ir);
            const uint32_t b = static_cast<uint32_t>(nip * (kNR + 1) + ir);
            const uint32_t c = static_cast<uint32_t>(nip * (kNR + 1) + ir + 1);
            const uint32_t d = static_cast<uint32_t>(ip * (kNR + 1) + ir + 1);
            const V3 cr = cross3(sec_p[b] - sec_p[a], sec_p[c] - sec_p[a]);
            if (cr.z >= 0.0f) {
              sec_t.push_back(a); sec_t.push_back(b); sec_t.push_back(c);
              sec_t.push_back(a); sec_t.push_back(c); sec_t.push_back(d);
            } else {
              sec_t.push_back(a); sec_t.push_back(c); sec_t.push_back(b);
              sec_t.push_back(a); sec_t.push_back(d); sec_t.push_back(c);
            }
          }
        }
        const size_t nsv = sec_p.size();
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        acc_kidneys.append_submesh(
            sec_p, sec_t, sec_m, sec_ao,
            std::vector<uint8_t>(nsv, j_lu),
            std::vector<uint8_t>(nsv, j_lu),
            std::vector<float>(nsv, 1.0f));
        ++res.procedural_structures_built;
      }

      // Also line the interior posterior renal sinus wall so looking behind the calyces shows warm vascular
      // renal cortex/sinus backing rather than dark inverted backface!
      {
        const size_t nv_k = pts.size();
        std::vector<V3> n_out(nv_k, {0.0f, 0.0f, 0.0f});
        for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
          const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
          const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
          n_out[a] = n_out[a] + cr; n_out[b] = n_out[b] + cr; n_out[c] = n_out[c] + cr;
        }
        std::vector<V3> sin_pts(nv_k);
        for (size_t i = 0; i < nv_k; ++i) {
          sin_pts[i] = pts[i] - norm3(n_out[i]) * 0.0014f;
        }
        std::vector<uint32_t> sin_tris = tris;
        for (size_t ti = 0; ti + 2u < sin_tris.size(); ti += 3u) std::swap(sin_tris[ti + 1u], sin_tris[ti + 2u]);
        acc_kidneys.append_submesh(
            sin_pts, sin_tris,
            std::vector<uint8_t>(nv_k, static_cast<uint8_t>(BoneMaterialKind::RenalCortex)),
            std::vector<uint8_t>(nv_k, 138u),
            ja_out, jb_out, wa_f);
      }
    }

    MeshAccum* dst = &acc_vessels;
    if (is_kidney) dst = &acc_kidneys;
    else if (is_adrenal) dst = &acc_adrenals;
    else if (is_urinary) dst = &acc_urinary;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    ++res.atlas_structures_built;
  }

  for (MeshAccum* acc : {&acc_kidneys, &acc_adrenals, &acc_urinary, &acc_vessels}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_renal_abdominopelvic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_renal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel, true);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f, 0.010f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_renal_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_RenalVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_axial =
            (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
             std::isdigit(static_cast<unsigned char>(bname[1]))) ||
            bname == "Sacrum" || bname == "CoccyxCo1ToCo4";
        const float t_pelv = std::clamp(
            (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bh.pelv_ctr.y), 0.0f, 1.0f);
        const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bh.pelv_ctr.z * t_pelv;
        const V3 tgt{0.0f, bs.pos.y, cav_z};
        const V3 ref_dir = (is_axial || is_tube) ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (is_axial) rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        if (sd < -tol_m) {
          ++rep.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > rep.max_penetration_mm) {
            rep.max_penetration_mm = pen_mm;
            rep.worst_organ_part = pt.name;
            rep.worst_bone_name = bname;
          }
        }
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr,
                 "[bs_renal_validator] WARNING: %zu renal/urinary vertices penetrate bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RenalAnatomyReport audit_renal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  RenalAnatomyReport rep{};
  const ProceduralBoneMesh* kid = nullptr;
  const ProceduralBoneMesh* adr = nullptr;
  const ProceduralBoneMesh* uri = nullptr;
  const ProceduralBoneMesh* ves = nullptr;
  const ProceduralBoneMesh* hep_ves = nullptr;
  const ProceduralBoneMesh* lg_gi = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Kidneys") kid = &pt;
    else if (pt.name == "Organ_AdrenalGlands") adr = &pt;
    else if (pt.name == "Organ_UretersBladder") uri = &pt;
    else if (pt.name == "Organ_RenalVessels") ves = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") hep_ves = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg_gi = &pt;
  }

  auto side_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat, int side_filter) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float x = m->positions[i * 3u];
      if (side_filter > 0 && x < 0.0f) continue;
      if (side_filter < 0 && x > 0.0f) continue;
      c.x += x; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const float ax = m->positions[ia * 3u];
      if (side_filter > 0 && ax < 0.0f) continue;
      if (side_filter < 0 && ax > 0.0f) continue;
      const V3 a = V3{ax, m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  auto collect_pts = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> std::vector<V3> {
    std::vector<V3> out;
    if (!m || m->positions.empty()) return out;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      out.push_back({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]});
    }
    return out;
  };
  auto cloud_gap_mm = [](const std::vector<V3>& a, const std::vector<V3>& b) -> float {
    if (a.empty() || b.empty()) return 999.0f;
    const size_t sa = std::max<size_t>(1u, a.size() / 600u);
    const size_t sb = std::max<size_t>(1u, b.size() / 600u);
    float best = 1e9f;
    for (size_t i = 0; i < a.size(); i += sa) {
      for (size_t j = 0; j < b.size(); j += sb) {
        best = std::min(best, len3(a[i] - b[j]));
      }
    }
    return best * 1000.0f;
  };

  const uint8_t m_ure  = static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter);
  const uint8_t m_blad = static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall);
  const uint8_t m_uthr = static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
  const uint8_t m_rect = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.left_kidney_volume_cm3  = side_vol_cm3(kid, 0u, +1);
  rep.right_kidney_volume_cm3 = side_vol_cm3(kid, 0u, -1);
  rep.adrenals_volume_cm3     = side_vol_cm3(adr, 0u, +1) + side_vol_cm3(adr, 0u, -1);
  rep.bladder_volume_cm3      = side_vol_cm3(uri, m_blad, 0);

  if (kid && !kid->positions.empty()) {
    float ly = 0.0f, ry = 0.0f;
    size_t nl = 0u, nr = 0u;
    const size_t nv = kid->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = kid->positions[i * 3u], y = kid->positions[i * 3u + 1u];
      if (x > 0.0f) { ly += y; ++nl; }
      else { ry += y; ++nr; }
    }
    if (nl > 0u && nr > 0u) {
      rep.right_minus_left_kidney_y_mm = ((ry / static_cast<float>(nr)) - (ly / static_cast<float>(nl))) * 1000.0f;
    }
  }

  const auto p_kid  = collect_pts(kid, 0u);
  const auto p_adr  = collect_pts(adr, 0u);
  const auto p_ure  = collect_pts(uri, m_ure);
  const auto p_blad = collect_pts(uri, m_blad);
  const auto p_uthr = collect_pts(uri, m_uthr);
  const auto p_ves  = collect_pts(ves, 0u);
  const auto p_hves = collect_pts(hep_ves, 0u);
  const auto p_rect = collect_pts(lg_gi, m_rect);

  rep.kidney_to_adrenal_gap_mm = cloud_gap_mm(p_kid, p_adr);
  rep.kidney_to_ureter_gap_mm  = cloud_gap_mm(p_kid, p_ure);
  rep.ureter_to_bladder_gap_mm = cloud_gap_mm(p_ure, p_blad);
  rep.bladder_to_urethra_gap_mm = cloud_gap_mm(p_blad, p_uthr);
  rep.renal_vessel_to_great_vessel_gap_mm = cloud_gap_mm(p_ves, p_hves);

  if (!p_blad.empty() && !p_rect.empty()) {
    float bz = 0.0f, rz = 0.0f;
    for (const auto& p : p_blad) bz += p.z;
    for (const auto& p : p_rect) rz += p.z;
    bz /= static_cast<float>(p_blad.size());
    rz /= static_cast<float>(p_rect.size());
    rep.bladder_anterior_to_rectum_mm = (bz - rz) * 1000.0f;
  }

  rep.valid = (rep.left_kidney_volume_cm3 > 60.0f && rep.right_kidney_volume_cm3 > 60.0f &&
               rep.bladder_volume_cm3 > 40.0f);
  return rep;
}


}  // namespace bs::anatomy
