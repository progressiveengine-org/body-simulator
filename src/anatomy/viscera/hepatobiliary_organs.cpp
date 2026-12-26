// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 3: 8 Couinaud Liver Segments, Gallbladder, Biliary Tree, Portal/Hepatic Vessels, Pancreas & Spleen.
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
// Phase 4 Wave 3: Hepatobiliary System, Pancreas & Spleen Runtime Attachment & Clinical Audits
// ================================================================================================


HepatobiliaryOrganBuildResult attach_hepatobiliary_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HepatobiliaryOrganOptions& opt) {
  HepatobiliaryOrganBuildResult res{};
  physiology::HepatobiliaryInput hi{};
  hi.prandial_state_01 = opt.prandial_state_01;
  hi.respiration_phase_01 = opt.respiration_phase_01;
  hi.breath_effort_01 = opt.breath_effort_01;
  hi.cardiac_output_l_min = opt.cardiac_output_l_min;
  hi.portal_resistance_mult = opt.portal_resistance_mult;
  res.physio = physiology::evaluate_hepatobiliary_physiology(genome, hi);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-3 hepatobiliary/pancreatic/splenic parts (preserve Heart & Lungs!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_hepatobiliary_organ_part(p.name); }),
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
  if (opt.enforce_thoracoabdominal_clearance) bone_hash.build(skel);
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_thoracoabdominal_clearance) diaph_ceil.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f * h_scale, 0.008f};

  MeshAccum acc_liver, acc_gb_bile, acc_vessels, acc_pancreas, acc_spleen;
  acc_liver.init("FMA7197", "Organ_Liver", BoneMaterialKind::HepaticParenchyma, 60.0f);
  acc_gb_bile.init("FMA7202", "Organ_GallbladderBiliary", BoneMaterialKind::GallbladderWall, 24.0f);
  acc_vessels.init("FMA50735", "Organ_PortalHepaticVessels", BoneMaterialKind::PortalVein, 42.0f);
  acc_pancreas.init("FMA7198", "Organ_Pancreas", BoneMaterialKind::PancreaticParenchyma, 45.0f);
  acc_spleen.init("FMA7196", "Organ_Spleen", BoneMaterialKind::SplenicParenchyma, 52.0f);

  // Track anterior unified liver surface for delicate procedural Falciform Ligament & Ligamentum Teres!
  std::vector<V3> liver_surf_pts;
  V3 liver_ctr_acc{};
  size_t liver_v_acc = 0u;
  bool has_unified_liver = false;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen) &&
        static_cast<HepatobiliaryStructureRole>(s.role_id) == HepatobiliaryStructureRole::LiverUnifiedCapsule) {
      has_unified_liver = true;
      break;
    }
  }
  const bool use_unified_liver = has_unified_liver && (opt.view_mode != HepatobiliaryViewMode::CouinaudSegments);

  // First pass: find live liver centroid for clean anterior coronal surgical cutaway plane
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);
    const bool is_ref_liv = use_unified_liver
                                ? (role == HepatobiliaryStructureRole::LiverUnifiedCapsule)
                                : (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                                   static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    if (is_ref_liv) {
      for (uint32_t i = 0u; i < s.num_verts; i += 8u) {
        V3 p{
            s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w,
        };
        p = ref_med + (p - ref_med) * h_scale + anchor_shift;
        liver_ctr_acc = liver_ctr_acc + p;
        ++liver_v_acc;
      }
    }
  }
  const V3 liver_ctr = (liver_v_acc > 0u) ? (liver_ctr_acc * (1.0f / static_cast<float>(liver_v_acc)))
                                          : (abd_ctr + V3{-0.045f, 0.035f, 0.020f});

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);

    const bool is_liver_seg = (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                               static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    const bool is_liver_unif = (role == HepatobiliaryStructureRole::LiverUnifiedCapsule);
    const bool is_liver = is_liver_seg || is_liver_unif;
    if (use_unified_liver && is_liver_seg) continue;
    if (!use_unified_liver && is_liver_unif) continue;

    const bool is_gb_bile = (role == HepatobiliaryStructureRole::Gallbladder ||
                             role == HepatobiliaryStructureRole::ExtrahepaticBiliaryDuct ||
                             role == HepatobiliaryStructureRole::IntrahepaticBiliaryTree);
    const bool is_vessel = (role == HepatobiliaryStructureRole::PortalVenousSystem ||
                            role == HepatobiliaryStructureRole::HepaticVeinSystem ||
                            role == HepatobiliaryStructureRole::CeliacHepaticSplenicArtery ||
                            role == HepatobiliaryStructureRole::AbdominalGreatVessel);
    const bool is_panc_par = (role == HepatobiliaryStructureRole::PancreasParenchyma);
    const bool is_panc_duct = (role == HepatobiliaryStructureRole::PancreaticDuct);
    const bool is_spleen = (role == HepatobiliaryStructureRole::Spleen);

    if (opt.abdominal_great_vessels_only && role != HepatobiliaryStructureRole::AbdominalGreatVessel) continue;
    if (is_liver && (!opt.include_liver || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;
    if (is_gb_bile && !opt.include_gallbladder_biliary) continue;
    if (is_vessel && !opt.include_portal_hepatic_vessels) continue;
    if ((is_panc_par || is_panc_duct) && !opt.include_pancreas) continue;
    if (is_panc_par && opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly) continue;
    if (is_spleen && (!opt.include_spleen || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;

    float cyc_w = res.physio.respiratory_descent_01;
    if (role == HepatobiliaryStructureRole::Gallbladder) {
      cyc_w = std::clamp(res.physio.gallbladder_contraction_01 * 0.85f + res.physio.respiratory_descent_01 * 0.25f, 0.0f, 1.15f);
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

    if (is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      for (auto& p : pts) p = seg_ctr + (p - seg_ctr) * 0.945f;
    }

    // Live thoraco-abdominal bone cortical clearance FIRST, THEN live Diaphragm ceiling guard (ZERO bone/diaphragm piercing!)
    if (opt.enforce_thoracoabdominal_clearance) {
      if (!bone_hash.samples.empty()) {
        const float clr_m = (is_liver || is_spleen || is_panc_par) ? 0.0030f : 0.0024f;
        const std::vector<V3> orig_pts = pts;
        size_t total_moved = 0u;
        for (int pass = 0; pass < 16; ++pass) {
          size_t moved = 0u;
          const float gain = (pass < 10) ? 1.0f : 0.75f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                     std::isdigit(static_cast<unsigned char>(bn[1])));
              const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
              const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(tgt - bs.pos);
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
        res.clearance_pushes += total_moved;
        // Neighbor-diffuse clearance on solid parenchymal organs, followed by hard convergence guard!
        if ((is_liver || is_spleen || is_panc_par) && total_moved > 0u && !s.indices.empty()) {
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
          for (int sm = 0; sm < 6; ++sm) {
            for (size_t i = 0; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0; i < nv; ++i) pts[i] = orig_pts[i] + disp[i];
        }
        // Universal final convergence guard across ALL Wave-3 structures (spine uses outward cortical normal `bs.norm`!)
        for (int pass = 0; pass < 16; ++pass) {
          size_t moved = 0u;
          const float g_step = (pass < 8) ? 0.90f : 0.65f;
          for (size_t i = 0; i < nv; ++i) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.018f) {
              const std::string& bn = skel.parts[bs.part_idx].name;
              const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                     std::isdigit(static_cast<unsigned char>(bn[1])));
              const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
              const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(tgt - bs.pos);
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
      // Final Sub-Diaphragmatic Vault Ceiling Guard + horizontal bone-clearance polish
      if ((is_liver || is_spleen) && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0; i < nv; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) {
            pts[i].y = y_lim;
            ++dhits;
          }
        }
        res.clearance_pushes += dhits;
        if (dhits > 0u && !bone_hash.samples.empty()) {
          for (int pass = 0; pass < 8; ++pass) {
            size_t moved = 0u;
            for (size_t i = 0; i < nv; ++i) {
              BoneSpatialHash::Sample bs{};
              float bd = 0.0f;
              if (bone_hash.nearest(pts[i], 0.025f, bs, bd) && bd < 0.015f) {
                const std::string& bn = skel.parts[bs.part_idx].name;
                const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                       std::isdigit(static_cast<unsigned char>(bn[1])));
                const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
                const V3 pdir = is_spine ? bs.norm : norm3(tgt - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < 0.0028f) {
                  pts[i] = pts[i] + pdir * std::min(0.016f, 0.0028f - sd);
                  const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
                  if (pts[i].y > y_lim) pts[i].y = y_lim;
                  ++moved;
                }
              }
            }
            if (moved == 0u) break;
          }
        }
      }
    }

    if (is_liver) liver_surf_pts.insert(liver_surf_pts.end(), pts.begin(), pts.end());

    // Optional Exact Analytical Coronal Surgical Cutaway on Unified Liver & Pancreas!
    std::vector<uint32_t> tris = s.indices;
    std::vector<uint8_t> mat_out = s.mat_id;
    std::vector<uint8_t> ao_out = s.ao;
    std::vector<uint8_t> ja_out = s.joint_id;
    std::vector<uint8_t> jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0; i < nv && i < s.joint_w_a.size(); ++i) {
      wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    }

    if (is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      const int seg_n = static_cast<int>(role) - static_cast<int>(HepatobiliaryStructureRole::LiverSegment1Caudate);
      const float gain = (seg_n % 2 == 0) ? 1.06f : 0.78f;
      for (auto& a : ao_out) {
        a = static_cast<uint8_t>(std::clamp(std::lround(static_cast<float>(a) * gain), 72L, 255L));
      }
    }

    const bool cut_liver = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && is_liver;
    const bool cut_panc = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && is_panc_par;
    std::vector<V3> hp_cut_pts;
    float hp_z_cut = liver_ctr.z + 0.015f;
    if (cut_liver || cut_panc) {
      const float z_cut = cut_panc ? (seg_ctr.z - 0.001f) : (liver_ctr.z + 0.015f);
      hp_z_cut = z_cut;
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        hp_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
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

    MeshAccum* dst = &acc_vessels;
    if (is_liver) dst = &acc_liver;
    else if (is_gb_bile) dst = &acc_gb_bile;
    else if (is_panc_par || is_panc_duct) dst = &acc_pancreas;
    else if (is_spleen) dst = &acc_spleen;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    // Solid lobular hepatic cut face framing Portal Vein, 3 Hepatic Veins & Biliary Tree (and solid lobular pancreas!)
    if ((cut_liver || cut_panc) && hp_cut_pts.size() >= 20u) {
      float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
      for (const auto& p : hp_cut_pts) {
        xc += p.x; yc += p.y;
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
      }
      xc /= static_cast<float>(hp_cut_pts.size());
      yc /= static_cast<float>(hp_cut_pts.size());
      const float span_x = xmax - xmin, span_y = ymax - ymin;
      if (span_x >= 0.015f && span_y >= 0.012f) {
        constexpr int kAng = 112;
        constexpr int kRad = 16;
        std::array<float, kAng> r_bin{};
        r_bin.fill(0.0f);
        for (const auto& p : hp_cut_pts) {
          const float dx = p.x - xc, dy = p.y - yc;
          const float ang = std::atan2(dy, dx);
          const int bi = std::clamp(static_cast<int>(std::floor((ang + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
          r_bin[bi] = std::max(r_bin[bi], std::hypot(dx, dy));
        }
        const float fb_r = 0.34f * std::min(span_x, span_y);
        for (int i = 0; i < kAng; ++i) {
          if (r_bin[i] < 0.004f) {
            float s_r = 0.0f; int c_r = 0;
            for (int d = -5; d <= 5; ++d) {
              const float v = r_bin[(i + d + kAng) % kAng];
              if (v >= 0.004f) { s_r += v; ++c_r; }
            }
            r_bin[i] = (c_r > 0) ? (s_r / static_cast<float>(c_r)) : fb_r;
          }
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto tmp = r_bin;
          for (int i = 0; i < kAng; ++i) {
            r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
          }
        }
        const float recess = cut_liver ? 0.0135f : 0.0038f;
        const uint8_t rim_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::HepaticParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const uint8_t cor_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::LiverCutParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const size_t nv_f = static_cast<size_t>(1 + kRad * kAng);
        std::vector<V3> cp(nv_f);
        std::vector<uint8_t> cm(nv_f, cor_m), cao(nv_f, 224u),
            cja(nv_f, static_cast<uint8_t>(RigJointId::Thorax)),
            cjb(nv_f, static_cast<uint8_t>(RigJointId::Lumbar));
        std::vector<float> cwa(nv_f, cut_liver ? 0.85f : 0.45f);
        cp[0] = {xc, yc, hp_z_cut - recess};
        for (int ir = 0; ir < kRad; ++ir) {
          const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
          const float z_off = -recess * (1.0f - std::pow(u, 3.0f));
          const bool is_rim = (ir == kRad - 1);
          for (int ia = 0; ia < kAng; ++ia) {
            const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
            const float rr = r_bin[ia] * u * 0.992f;
            const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
            cp[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, hp_z_cut + z_off};
            cm[vi] = is_rim ? rim_m : cor_m;
            cao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(192.0f + 42.0f * u), 170L, 240L));
          }
        }
        std::vector<uint32_t> ct;
        ct.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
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
        dst->append_submesh(cp, ct, cm, cao, cja, cjb, cwa);
      }
    }
    ++res.atlas_structures_built;
  }

  // Procedural Delicate Peritoneal Falciform Ligament & Ligamentum Teres Hepatis nestled tightly along
  // the anterior umbilical notch of the unified liver capsule (`x ~ -0.002 m`), 100% morph=1 fixed topology!
  if (opt.include_liver && opt.include_falciform_ligament &&
      opt.view_mode == HepatobiliaryViewMode::Intact && !liver_surf_pts.empty()) {
    const float x_umb = -0.002f;
    float y_mn = 1e9f, y_mx = -1e9f;
    for (const auto& p : liver_surf_pts) {
      if (std::fabs(p.x - x_umb) < 0.015f && p.z > liver_ctr.z) {
        y_mn = std::min(y_mn, p.y);
        y_mx = std::max(y_mx, p.y);
      }
    }
    if (y_mx > y_mn + 0.03f) {
      constexpr int kNU = 18;
      constexpr int kNV = 7;
      std::vector<V3> spine_pts(kNU);
      for (int iu = 0; iu < kNU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
        const float yk = y_mn + (y_mx - y_mn) * (0.04f + 0.88f * u);
        float z_front = -1e9f;
        for (const auto& p : liver_surf_pts) {
          if (std::fabs(p.y - yk) < 0.009f && std::fabs(p.x - x_umb) < 0.014f) {
            z_front = std::max(z_front, p.z);
          }
        }
        if (z_front < -100.0f) z_front = liver_ctr.z + 0.042f;
        spine_pts[iu] = {x_umb + 0.0018f * std::sin(u * 2.4f), yk, z_front + 0.0004f};
      }
      // Smooth unbroken pearlescent peritoneal fold + rounded Ligamentum Teres cord (ZERO z-fighting!)
      std::vector<V3> f_pts;
      std::vector<uint32_t> f_tris;
      f_pts.reserve(static_cast<size_t>(kNU * kNV));
      for (int iu = 0; iu < kNU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
        const float depth = (0.0045f + 0.0060f * std::sin(std::clamp(u * 0.90f + 0.10f, 0.0f, 1.0f) * kPi)) *
                            (1.0f - 0.35f * u);
        const float half_t = (iu <= 3) ? 0.0032f : 0.0022f;
        for (int iv = 0; iv < kNV; ++iv) {
          const float ang = static_cast<float>(iv) / static_cast<float>(kNV - 1) * kPi;
          const float sx = std::cos(ang) * half_t;
          const float sz = std::sin(ang) * depth - 0.0020f;
          V3 fp{spine_pts[iu].x + sx, spine_pts[iu].y, spine_pts[iu].z + sz};
          if (diaph_ceil.valid) fp.y = std::min(fp.y, diaph_ceil.eval(fp.x, fp.z) - 0.0020f);
          f_pts.push_back(fp);
        }
      }
      for (int iu = 0; iu + 1 < kNU; ++iu) {
        for (int iv = 0; iv + 1 < kNV; ++iv) {
          const uint32_t a = static_cast<uint32_t>(iu * kNV + iv);
          const uint32_t b = static_cast<uint32_t>((iu + 1) * kNV + iv);
          const uint32_t c = static_cast<uint32_t>((iu + 1) * kNV + iv + 1);
          const uint32_t d = static_cast<uint32_t>(iu * kNV + iv + 1);
          f_tris.push_back(a); f_tris.push_back(c); f_tris.push_back(b);
          f_tris.push_back(a); f_tris.push_back(d); f_tris.push_back(c);
        }
      }
      const size_t nfv = f_pts.size();
      const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
      acc_liver.append_submesh(
          f_pts, f_tris,
          std::vector<uint8_t>(nfv, static_cast<uint8_t>(BoneMaterialKind::HepaticFalciformLigament)),
          std::vector<uint8_t>(nfv, 224u),
          std::vector<uint8_t>(nfv, j_th),
          std::vector<uint8_t>(nfv, j_th),
          std::vector<float>(nfv, 1.0f));
      ++res.procedural_structures_built;
    }
  }

  for (MeshAccum* acc : {&acc_liver, &acc_gb_bile, &acc_vessels, &acc_pancreas, &acc_spleen}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_hepatobiliary_thoracoabdominal_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_hepatobiliary_thoracoabdominal_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f, 0.008f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_hepatobiliary_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_PortalHepaticVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.024f, bs, bd) && bd < 0.012f) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_spine = (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
                               std::isdigit(static_cast<unsigned char>(bname[1])));
        const V3 tgt{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f};
        const V3 ref_dir = (is_ves || is_spine) ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L') && std::isdigit(static_cast<unsigned char>(bname[1]))) {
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
                 "[bs_hepato_validator] WARNING: %zu hepatobiliary vertices penetrate bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

HepatobiliaryAnatomyReport audit_hepatobiliary_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  HepatobiliaryAnatomyReport rep{};
  const ProceduralBoneMesh* lv = nullptr;
  const ProceduralBoneMesh* gb = nullptr;
  const ProceduralBoneMesh* vs = nullptr;
  const ProceduralBoneMesh* pa = nullptr;
  const ProceduralBoneMesh* sp = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Liver") lv = &pt;
    else if (pt.name == "Organ_GallbladderBiliary") gb = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") vs = &pt;
    else if (pt.name == "Organ_Pancreas") pa = &pt;
    else if (pt.name == "Organ_Spleen") sp = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{};
    size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };

  rep.liver_volume_cm3 = mesh_vol_cm3(lv, static_cast<uint8_t>(BoneMaterialKind::HepaticParenchyma));
  rep.gallbladder_volume_cm3 = mesh_vol_cm3(gb, static_cast<uint8_t>(BoneMaterialKind::GallbladderWall));
  rep.pancreas_volume_cm3 = mesh_vol_cm3(pa, static_cast<uint8_t>(BoneMaterialKind::PancreaticParenchyma));
  rep.spleen_volume_cm3 = mesh_vol_cm3(sp, 0u);
  if (rep.liver_volume_cm3 > 400.0f && rep.spleen_volume_cm3 > 40.0f) rep.valid = true;

  if (lv && !lv->positions.empty()) {
    float sx = 0.0f; const size_t n = lv->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) sx += lv->positions[i * 3u];
    rep.liver_centroid_x_m = sx / static_cast<float>(n);
  }
  if (sp && !sp->positions.empty()) {
    float sx = 0.0f; const size_t n = sp->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) sx += sp->positions[i * 3u];
    rep.spleen_centroid_x_m = sx / static_cast<float>(n);
  }
  if (pa && !pa->positions.empty()) {
    float xmn = 1e9f, xmx = -1e9f; const size_t n = pa->positions.size() / 3u;
    for (size_t i = 0; i < n; ++i) {
      xmn = std::min(xmn, pa->positions[i * 3u]);
      xmx = std::max(xmx, pa->positions[i * 3u]);
    }
    rep.pancreas_span_x_mm = (xmx - xmn) * 1000.0f;
  }

  auto min_gap_mm = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 500u), sb = std::max<size_t>(1u, nb / 500u);
    float best = 1e9f;
    for (size_t i = 0; i < na; i += sa) {
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]};
        best = std::min(best, len3(pa - pb));
      }
    }
    return best * 1000.0f;
  };
  rep.gallbladder_to_liver_gap_mm = min_gap_mm(gb, lv);
  rep.portal_to_liver_gap_mm = min_gap_mm(vs, lv);
  rep.bile_to_pancreas_gap_mm = min_gap_mm(gb, pa);

  // Live sub-diaphragmatic dome clearance check (zero liver/spleen vertices piercing above diaphragm!)
  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const ProceduralBoneMesh* m : {lv, sp}) {
      if (!m) continue;
      const size_t nm = m->positions.size() / 3u;
      for (size_t i = 0; i < nm; ++i) {
        const float x = m->positions[i * 3u], y = m->positions[i * 3u + 1u], z = m->positions[i * 3u + 2u];
        if (y > dc.eval(x, z) + 0.001f) ++rep.diaphragm_piercing_verts;
      }
    }
  }
  return rep;
}


}  // namespace bs::anatomy
