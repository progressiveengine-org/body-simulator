// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 2: 5 Lung Lobes, Larynx, Trachea, 19-Segment Bronchial Tree, Diaphragm & Parietal Pleura.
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
// Phase 4 Wave 2: Clinical Respiratory System (5 Lung Lobes, Larynx, C-Ringed Trachea,
//                 19-Segment Bronchial Tree, Asymmetric Thoracic Diaphragm, & Parietal Pleura)
// ================================================================================================

RespiratoryOrganBuildResult attach_respiratory_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RespiratoryOrganOptions& opt) {
  RespiratoryOrganBuildResult res{};
  physiology::RespiratoryCycleInput ri{};
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.metabolic_mets = opt.metabolic_mets;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.cycle = physiology::evaluate_respiratory_cycle(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only previous Wave-2 respiratory parts (preserve Wave-1 Heart!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_respiratory_organ_part(p.name); }),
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
  if (opt.enforce_thoracic_clearance) bone_hash.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;

  MeshAccum acc_lung_r, acc_lung_l, acc_trach, acc_bronch, acc_diaph, acc_pleura;
  acc_lung_r.init("FMA7309", "Organ_LungRightLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_lung_l.init("FMA7310", "Organ_LungLeftLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_trach.init("FMA7394", "Organ_TracheaLarynx", BoneMaterialKind::TrachealCartilage, 68.0f);
  acc_bronch.init("FMA7393", "Organ_BronchialTree", BoneMaterialKind::BronchialWall, 35.0f);
  acc_diaph.init("FMA13295", "Organ_Diaphragm", BoneMaterialKind::DiaphragmMuscle, 52.0f);
  acc_pleura.init("FMA9583", "Organ_ParietalPleura", BoneMaterialKind::ParietalPleura, 20.0f);

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LungsAndAirway)) continue;
    const auto role = static_cast<RespiratoryStructureRole>(s.role_id);

    const bool is_lobe_r = (role == RespiratoryStructureRole::RightUpperLobe ||
                            role == RespiratoryStructureRole::RightMiddleLobe ||
                            role == RespiratoryStructureRole::RightLowerLobe);
    const bool is_lobe_l = (role == RespiratoryStructureRole::LeftUpperLobe ||
                            role == RespiratoryStructureRole::LeftLowerLobe);
    const bool is_lobe = is_lobe_r || is_lobe_l;
    const bool is_larynx = (role == RespiratoryStructureRole::LarynxCartilage);
    const bool is_trach = (role == RespiratoryStructureRole::Trachea);
    const bool is_bronch = (role == RespiratoryStructureRole::MainBronchus ||
                            role == RespiratoryStructureRole::LobarSegmentalBronchi);
    const bool is_diaph = (role == RespiratoryStructureRole::ThoracicDiaphragm);

    if (is_lobe && opt.lung_mode == LungViewMode::AirwayOnly) continue;
    if (is_larynx && !opt.include_larynx) continue;
    if (is_bronch && !opt.include_bronchial_tree) continue;
    if (is_diaph && !opt.include_diaphragm) continue;

    // Live physiological respiratory cycle displacement scaling
    float cyc_w = 0.0f;
    if (is_diaph) cyc_w = res.cycle.diaphragm_descent_01;
    else if (is_lobe) cyc_w = res.cycle.lung_inflation_01;
    else if (is_bronch) cyc_w = res.cycle.lung_inflation_01 * 0.92f;
    else if (is_trach || is_larynx) cyc_w = res.cycle.diaphragm_descent_01 * 0.50f;

    const size_t nv = s.num_verts;
    std::vector<V3> pts(nv);
    V3 ctr{};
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
      // Stature scaling around mediastinum anchor
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      ctr = ctr + p;
    }
    if (nv > 0u) ctr = ctr * (1.0f / static_cast<float>(nv));

    // Monotonic smoothed runtime thoracic cage cortical clearance (0 vertices piercing Ribs, Sternum, or Spine,
    // AND neighbor-diffused so smooth lung pleura NEVER develops spiky rib-crumple notches!)
    if (opt.enforce_thoracic_clearance && !bone_hash.samples.empty()) {
      const float clr_m = is_lobe ? 0.0028f : 0.0028f;
      const V3 push_tgt = is_lobe_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                                    : (is_lobe_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
      const std::vector<V3> orig_pts = pts;
      size_t total_moved = 0u;
      for (int pass = 0; pass < 16; ++pass) {
        size_t moved = 0u;
        const float gain = (pass < 10) ? 1.0f : 0.75f;
        for (size_t i = 0; i < nv; ++i) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
            const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
            const V3 pdir = (is_trach || is_larynx || is_bronch) ? bs.norm : norm3(tgt - bs.pos);
            const float sd = dot3(pts[i] - bs.pos, pdir);
            if (sd < clr_m) {
              pts[i] = pts[i] + pdir * std::min(0.016f, (clr_m - sd) * gain);
              ++moved;
            }
          }
        }
        total_moved += moved;
        if (moved == 0u) break;
      }
      res.thoracic_clearance_pushes += total_moved;
      // Smoothly diffuse any lobe clearance displacement across mesh neighbors in 2 alternating
      // [diffusion -> monotonic push-preserving guard] cycles so costal pleura stays silky with ZERO bone craters!
      if (is_lobe && total_moved > 0u && !s.indices.empty()) {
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
        for (int cyc = 0; cyc < 2; ++cyc) {
          for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 8; ++sm) {
            for (size_t i = 0; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              // Keep full clearance magnitude wherever pushed while smoothly tapering out to neighbors!
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
          for (int pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < nv; ++i) {
              BoneSpatialHash::Sample bs{};
              float bd = 0.0f;
              if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.015f) {
                const V3 pdir = norm3(push_tgt - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < clr_m) pts[i] = pts[i] + pdir * std::min(0.014f, clr_m - sd);
              }
            }
          }
        }
      }
    }

    // Optional Exact Analytical Coronal Surgical Cutaway (razor-clean coronal section revealing 19-segment bronchi!)
    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    // Helper: emits a closed solid beveled coronal cut-section disc facing +Z (anterior viewer!) from
    // boundary cut points on plane `z_cut` — used for solid spongy Lung Cutaway & lobular Liver/Pancreas Cutaway!
    auto emit_coronal_cut_face = [](MeshAccum& dst,
                                    const std::vector<V3>& cut_pts,
                                    float z_cut,
                                    float recess_m,
                                    uint8_t rim_mat,
                                    uint8_t core_mat,
                                    uint8_t jid_a,
                                    uint8_t jid_b,
                                    float wa_val) {
      if (cut_pts.size() < 16u) return;
      float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
      for (const auto& p : cut_pts) {
        xc += p.x; yc += p.y;
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
      }
      xc /= static_cast<float>(cut_pts.size());
      yc /= static_cast<float>(cut_pts.size());
      const float span_x = xmax - xmin, span_y = ymax - ymin;
      if (span_x < 0.012f || span_y < 0.012f) return;

      constexpr int kAng = 96;
      constexpr int kRad = 14;
      std::array<float, kAng> r_bin{};
      r_bin.fill(0.0f);
      for (const auto& p : cut_pts) {
        const float dx = p.x - xc, dy = p.y - yc;
        const float r = std::hypot(dx, dy);
        const float ang = std::atan2(dy, dx);
        const int bi = std::clamp(static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
        r_bin[bi] = std::max(r_bin[bi], r);
      }
      const float fb_r = 0.36f * std::min(span_x, span_y);
      for (int i = 0; i < kAng; ++i) {
        if (r_bin[i] < 0.004f) {
          float s = 0.0f; int c = 0;
          for (int d = -4; d <= 4; ++d) {
            const float v = r_bin[(i + d + kAng) % kAng];
            if (v >= 0.004f) { s += v; ++c; }
          }
          r_bin[i] = (c > 0) ? (s / static_cast<float>(c)) : fb_r;
        }
      }
      for (int sm = 0; sm < 3; ++sm) {
        auto tmp = r_bin;
        for (int i = 0; i < kAng; ++i) {
          r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
        }
      }

      const size_t nv = static_cast<size_t>(1 + kRad * kAng);
      std::vector<V3> cp(nv);
      std::vector<uint8_t> cm(nv, core_mat), cao(nv, 218u), cja(nv, jid_a), cjb(nv, jid_b);
      std::vector<float> cwa(nv, wa_val);
      cp[0] = {xc, yc, z_cut - recess_m};
      for (int ir = 0; ir < kRad; ++ir) {
        const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
        // Smooth concave bowl recessing behind bronchial/portal trees with crisp rounded serosal/pleural bevel at rim!
        const float rim_rise = std::pow(u, 3.2f);
        const float z_off = -recess_m * (1.0f - rim_rise);
        const bool is_rim = (ir >= kRad - 2);
        for (int ia = 0; ia < kAng; ++ia) {
          const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
          const float rr = r_bin[ia] * u * 0.992f;
          const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
          cp[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, z_cut + z_off};
          cm[vi] = is_rim ? rim_mat : core_mat;
          cao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(196.0f + 38.0f * u), 170L, 240L));
        }
      }
      std::vector<uint32_t> ct;
      ct.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
      // Strictly CCW in XY -> outward normal points +Z toward anterior viewer!
      for (int ia = 0; ia < kAng; ++ia) {
        const int na = (ia + 1) % kAng;
        ct.push_back(0u); ct.push_back(static_cast<uint32_t>(1 + ia)); ct.push_back(static_cast<uint32_t>(1 + na));
      }
      for (int ir = 0; ir + 1 < kRad; ++ir) {
        for (int ia = 0; ia < kAng; ++ia) {
          const int na = (ia + 1) % kAng;
          const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia);
          const uint32_t b = static_cast<uint32_t>(1 + ir * kAng + na);
          const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia);
          const uint32_t d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
          ct.push_back(a); ct.push_back(c); ct.push_back(d);
          ct.push_back(a); ct.push_back(d); ct.push_back(b);
        }
      }
      dst.append_submesh(cp, ct, cm, cao, cja, cjb, cwa);
    };

    const bool do_cut =
        (is_lobe && opt.lung_mode == LungViewMode::AnteriorCutaway) ||
        (is_lobe_r && opt.lung_mode == LungViewMode::RightCutaway);
    std::vector<V3> lobe_cut_pts;
    float lobe_z_cut = med_ctr.z + 0.004f;
    if (do_cut) {
      const float z_cut = med_ctr.z + 0.004f;
      lobe_z_cut = z_cut;
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        lobe_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 220.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 220.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t tv[3] = {tris[ti], tris[ti + 1u], tris[ti + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4];
        int pn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const float a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f);
            poly[pn++] = interp_v(tv[e], tv[ne], a);
          }
        }
        if (pn >= 3) {
          clipped.push_back(poly[0]); clipped.push_back(poly[1]); clipped.push_back(poly[2]);
          if (pn == 4) {
            clipped.push_back(poly[0]); clipped.push_back(poly[2]); clipped.push_back(poly[3]);
          }
        }
      }
      tris = std::move(clipped);
    }

    MeshAccum* dst = &acc_bronch;
    if (is_lobe_r) dst = &acc_lung_r;
    else if (is_lobe_l) dst = &acc_lung_l;
    else if (is_larynx || is_trach) dst = &acc_trach;
    else if (is_diaph) dst = &acc_diaph;

    const size_t v_before = dst->mesh.positions.size() / 3u;
    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    if (do_cut && lobe_cut_pts.size() >= 18u) {
      // Emit solid spongy alveolar parenchyma cross-section face recessed behind the 19-segment bronchial tree!
      emit_coronal_cut_face(*dst, lobe_cut_pts, lobe_z_cut, 0.0115f,
                            static_cast<uint8_t>(BoneMaterialKind::LungParenchyma),
                            static_cast<uint8_t>(BoneMaterialKind::LungCutParenchyma),
                            static_cast<uint8_t>(RigJointId::Thorax),
                            static_cast<uint8_t>(RigJointId::Thorax), 1.0f);

      // Stage 4.23 Internal Lung Micro-Anatomy: Terminal Bronchioles, Grape-Like Alveolar Acini (`Sacculi alveolares`)
      // & Oxygenated/Deoxygenated Pulmonary Micro-Capillary Mesh across the exposed coronal parenchyma cutaway!
      const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
      V3 c_mn{1e9f, 1e9f, 1e9f}, c_mx{-1e9f, -1e9f, -1e9f};
      for (const V3& cp : lobe_cut_pts) {
        c_mn.x = std::min(c_mn.x, cp.x); c_mx.x = std::max(c_mx.x, cp.x);
        c_mn.y = std::min(c_mn.y, cp.y); c_mx.y = std::max(c_mx.y, cp.y);
      }
      const float span_x = c_mx.x - c_mn.x;
      const float span_y = c_mx.y - c_mn.y;
      if (span_x > 0.030f && span_y > 0.040f) {
        const V3 c_mid{0.5f * (c_mn.x + c_mx.x), 0.5f * (c_mn.y + c_mx.y), lobe_z_cut - 0.0085f};
        // Place 6 lobular acinar clusters (each = terminal bronchiole stalk + 5 clustered alveolar sacs + capillary arc)
        for (int ai = 0; ai < 6; ++ai) {
          const float ang = static_cast<float>(ai) * (2.0f * kPi / 6.0f) + (is_lobe_r ? 0.35f : -0.35f);
          const float rad_f = 0.24f + 0.14f * static_cast<float>(ai % 2);
          const V3 ac_ctr{
              c_mid.x + std::cos(ang) * span_x * rad_f,
              c_mid.y + std::sin(ang) * span_y * rad_f,
              lobe_z_cut - 0.0068f,
          };
          // Terminal bronchiole duct leading toward lobule hilum
          const V3 br_root = lerp3(ac_ctr, c_mid, 0.42f) + V3{0.0f, 0.003f, -0.002f};
          append_tube_polyline(acc_bronch, {br_root, lerp3(br_root, ac_ctr, 0.55f), ac_ctr},
                               0.0014f, 0.0008f, 6, BoneMaterialKind::BronchialWall, 215u, j_th, j_th, 1.0f);
          // 5 grape-like translucent pink alveolar sacs (`Sacculi alveolares`) clustered around terminal duct!
          for (int bi = 0; bi < 5; ++bi) {
            const float ba = static_cast<float>(bi) * (2.0f * kPi / 5.0f) + static_cast<float>(ai) * 0.6f;
            const V3 sac_p = ac_ctr + V3{std::cos(ba) * 0.0024f, std::sin(ba) * 0.0024f, 0.0014f + 0.0005f * std::cos(ba * 2.0f)};
            const float sr = 0.0017f + 0.0003f * static_cast<float>(bi % 2);
            append_ellipsoid_node(*dst, sac_p, {sr, 0.0f, 0.0f}, {0.0f, sr * 0.94f, 0.0f}, {0.0f, 0.0f, sr * 0.88f},
                                  BoneMaterialKind::LungParenchyma, j_th, j_th, 1.0f);
          }
          // Paired pulmonary arteriole (deoxygenated blue-violet) -> alveolar capillary -> venule (oxygenated red) loop!
          const V3 cap_p0 = ac_ctr + V3{-0.0036f, -0.0018f, 0.0022f};
          const V3 cap_pm = ac_ctr + V3{ 0.0000f,  0.0034f, 0.0032f};
          const V3 cap_p1 = ac_ctr + V3{ 0.0036f, -0.0018f, 0.0022f};
          append_tube_polyline(acc_bronch, {cap_p0, cap_pm}, 0.00055f, 0.00042f, 5,
                               BoneMaterialKind::PulmonaryArtery, 224u, j_th, j_th, 1.0f);
          append_tube_polyline(acc_bronch, {cap_pm, cap_p1}, 0.00042f, 0.00055f, 5,
                               BoneMaterialKind::SystemicArtery, 232u, j_th, j_th, 1.0f);
        }
        ++res.procedural_structures_built;
      }
    }

    // Populate radial 3D anatomical fiber tangents (`vertex_fiber_oct`) on Diaphragm so v65 Anisotropic Gabor
    // shader renders authentic radial muscle striations radiating from the trefoil central tendon!
    if (is_diaph && dst->mesh.positions.size() / 3u == v_before + nv) {
      dst->mesh.vertex_fiber_oct.resize((v_before + nv) * 2u);
      const V3 tend_ctr{ctr.x, ctr.y + 0.045f, ctr.z + 0.018f};
      for (size_t i = 0; i < nv; ++i) {
        const V3 radial = norm3(pts[i] - tend_ctr);
        const auto oct = encode_oct_fiber_i8(radial.x, radial.y, radial.z);
        dst->mesh.vertex_fiber_oct[(v_before + i) * 2u + 0u] = oct[0];
        dst->mesh.vertex_fiber_oct[(v_before + i) * 2u + 1u] = oct[1];
      }
    }
    ++res.atlas_structures_built;

    // Optional gossamer Parietal Pleura costal rim envelope (when explicitly requested)
    if (opt.include_parietal_pleura && is_lobe && !do_cut) {
      std::vector<V3> pnrm(nv, {0.0f, 0.0f, 0.0f});
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const V3 cr = cross3(pts[tris[ti + 1u]] - pts[tris[ti]], pts[tris[ti + 2u]] - pts[tris[ti]]);
        pnrm[tris[ti]] = pnrm[tris[ti]] + cr;
        pnrm[tris[ti + 1u]] = pnrm[tris[ti + 1u]] + cr;
        pnrm[tris[ti + 2u]] = pnrm[tris[ti + 2u]] + cr;
      }
      std::vector<V3> p_out(nv);
      for (size_t i = 0; i < nv; ++i) p_out[i] = pts[i] + norm3(pnrm[i]) * 0.0018f;
      // Keep posterior-lateral costal pleura cup so anterior lung face stays clearly inspectable
      std::vector<uint32_t> ptris;
      ptris.reserve(tris.size() / 2u);
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const float zc = (p_out[tris[ti]].z + p_out[tris[ti + 1u]].z + p_out[tris[ti + 2u]].z) * (1.0f / 3.0f);
        if (zc < med_ctr.z + 0.010f) {
          ptris.push_back(tris[ti]); ptris.push_back(tris[ti + 1u]); ptris.push_back(tris[ti + 2u]);
        }
      }
      acc_pleura.append_submesh(p_out, ptris,
                                std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::ParietalPleura)),
                                std::vector<uint8_t>(nv, 235u),
                                s.joint_id, s.joint_id_b, wa_f);
      ++res.procedural_structures_built;
    }
  }

  for (MeshAccum* acc : {&acc_lung_r, &acc_lung_l, &acc_trach, &acc_bronch, &acc_diaph, &acc_pleura}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_respiratory_thoracic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_respiratory_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_respiratory_organ_part(pt.name)) continue;
    const bool is_r = (pt.name == "Organ_LungRightLobes");
    const bool is_l = (pt.name == "Organ_LungLeftLobes");
    const bool is_diaph = (pt.name == "Organ_Diaphragm");
    const bool is_air = (pt.name == "Organ_TracheaLarynx" || pt.name == "Organ_BronchialTree");
    const V3 push_tgt = is_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                             : (is_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
        const V3 ref_dir = is_air ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        }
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
                 "[bs_resp_validator] WARNING: %zu respiratory vertices penetrate thoracic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RespiratoryAnatomyReport audit_respiratory_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  RespiratoryAnatomyReport rep{};
  const ProceduralBoneMesh* lr = nullptr;
  const ProceduralBoneMesh* ll = nullptr;
  const ProceduralBoneMesh* tr = nullptr;
  const ProceduralBoneMesh* br = nullptr;
  const ProceduralBoneMesh* dp = nullptr;
  const ProceduralBoneMesh* heart = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LungRightLobes") lr = &pt;
    else if (pt.name == "Organ_LungLeftLobes") ll = &pt;
    else if (pt.name == "Organ_TracheaLarynx") tr = &pt;
    else if (pt.name == "Organ_BronchialTree") br = &pt;
    else if (pt.name == "Organ_Diaphragm") dp = &pt;
    else if (pt.name == "Organ_HeartMyocardium") heart = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{};
    for (size_t i = 0; i < nv; ++i) {
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
    }
    c = c * (1.0f / static_cast<float>(nv));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  rep.right_lung_volume_cm3 = mesh_vol_cm3(lr);
  rep.left_lung_volume_cm3 = mesh_vol_cm3(ll);
  rep.total_lung_volume_cm3 = rep.right_lung_volume_cm3 + rep.left_lung_volume_cm3;
  if (rep.total_lung_volume_cm3 > 100.0f) {
    rep.valid = true;
    rep.right_lung_fraction = rep.right_lung_volume_cm3 / rep.total_lung_volume_cm3;
  }

  if (dp && !dp->positions.empty()) {
    float rmx = -1e9f, lmx = -1e9f;
    const size_t nd = dp->positions.size() / 3u;
    for (size_t i = 0; i < nd; ++i) {
      const float x = dp->positions[i * 3u], y = dp->positions[i * 3u + 1u];
      if (x < -0.035f) rmx = std::max(rmx, y);
      else if (x > 0.035f) lmx = std::max(lmx, y);
    }
    if (rmx > -100.0f && lmx > -100.0f) {
      rep.diaphragm_right_dome_y_m = rmx;
      rep.diaphragm_left_dome_y_m = lmx;
      rep.diaphragm_rl_delta_mm = (rmx - lmx) * 1000.0f;
    }
  }

  // Trachea <-> Bronchial tree continuity at carina
  if (tr && br && !tr->positions.empty() && !br->positions.empty()) {
    float best = 1e9f;
    const size_t nt = tr->positions.size() / 3u, nb = br->positions.size() / 3u;
    const size_t st = std::max<size_t>(1u, nt / 400u), sb = std::max<size_t>(1u, nb / 600u);
    for (size_t i = 0; i < nt; i += st) {
      const V3 pt{tr->positions[i * 3u], tr->positions[i * 3u + 1u], tr->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{br->positions[j * 3u], br->positions[j * 3u + 1u], br->positions[j * 3u + 2u]};
        best = std::min(best, len3(pt - pb));
      }
    }
    rep.trachea_to_bronchi_gap_mm = best * 1000.0f;
  }

  // Heart <-> Lung overlap check (cardiac impression clearance)
  if (heart && !heart->positions.empty()) {
    BoneSpatialHash hh;
    hh.cell = 0.008f;
    const size_t nh = heart->positions.size() / 3u;
    for (size_t i = 0; i < nh; ++i) {
      const V3 ph{heart->positions[i * 3u], heart->positions[i * 3u + 1u], heart->positions[i * 3u + 2u]};
      const V3 nhv = (heart->normals.size() == nh * 3u)
                         ? V3{heart->normals[i * 3u], heart->normals[i * 3u + 1u], heart->normals[i * 3u + 2u]}
                         : V3{0, 1, 0};
      const uint32_t id = static_cast<uint32_t>(hh.samples.size());
      hh.samples.push_back({ph, nhv, 0u});
      hh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(ph.x / hh.cell)),
          static_cast<int>(std::floor(ph.y / hh.cell)),
          static_cast<int>(std::floor(ph.z / hh.cell)))].push_back(id);
    }
    for (const ProceduralBoneMesh* lm : {lr, ll}) {
      if (!lm) continue;
      const size_t nl = lm->positions.size() / 3u;
      for (size_t i = 0; i < nl; ++i) {
        const V3 pl{lm->positions[i * 3u], lm->positions[i * 3u + 1u], lm->positions[i * 3u + 2u]};
        BoneSpatialHash::Sample hs{};
        float hd = 0.0f;
        if (hh.nearest(pl, 0.012f, hs, hd) && hd < 0.008f) {
          if (dot3(pl - hs.pos, hs.norm) < -0.002f) ++rep.heart_lung_overlap_verts;
        }
      }
    }
  }
  return rep;
}


}  // namespace bs::anatomy
