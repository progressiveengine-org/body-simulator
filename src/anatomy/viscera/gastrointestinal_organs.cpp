// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 4: Esophagus, Stomach, Small & Large Intestine, Mesentery & GI Vasculature.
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
// Phase 4 Wave 4: Gastrointestinal Tract Runtime Attachment & Clinical Audits
// ================================================================================================

GastrointestinalOrganBuildResult attach_gastrointestinal_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const GastrointestinalOrganOptions& opt) {
  GastrointestinalOrganBuildResult res{};
  physiology::GiPhysiologyInput gi_in{};
  gi_in.prandial_state_01 = opt.prandial_state_01;
  gi_in.meal_volume_ml = opt.meal_volume_ml;
  gi_in.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  gi_in.time_since_meal_min = opt.time_since_meal_min;
  gi_in.peristalsis_phase_01 = opt.peristalsis_phase_01;
  gi_in.vagal_tone_01 = opt.vagal_tone_01;
  gi_in.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.physio = physiology::evaluate_gi_physiology(genome, gi_in);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Idempotently replace only Wave-4 GI parts (preserve Heart, Lungs, Liver, Pancreas & Spleen!)
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_gastrointestinal_organ_part(p.name); }),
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
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_abdominopelvic_clearance) diaph_ceil.build(skel);

  // Live Anterior Abdominal Wall Peritoneal Boundary (`Muscles_TrunkCore` inner face) so ZERO bowel
  // coils ever herniate anteriorly through Rectus Abdominis / Linea Alba / External Oblique!
  struct LiveAbdWallCeiling {
    enum { kNX = 32, kNY = 40 };
    float x_mn = -0.145f, x_mx = 0.145f, y_mn = 0.0f, y_mx = 0.35f;
    std::vector<float> z_inner;
    bool valid = false;

    void build(const ProceduralSkeleton& sk, const V3& abd_c, float pelv_y, float med_y) {
      const ProceduralBoneMesh* trunk = nullptr;
      for (const auto& pt : sk.parts) if (pt.name == "Muscles_TrunkCore") { trunk = &pt; break; }
      if (!trunk || trunk->positions.empty()) return;
      y_mn = pelv_y - 0.045f;
      y_mx = med_y - 0.045f;
      if (y_mx <= y_mn + 0.08f) return;
      const float z_ant_min = abd_c.z + 0.036f;
      z_inner.assign(static_cast<size_t>(kNX * kNY), 1e9f);
      const size_t nv = trunk->positions.size() / 3u;
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        const float x = trunk->positions[i * 3u], y = trunk->positions[i * 3u + 1u], z = trunk->positions[i * 3u + 2u];
        if (x < x_mn || x > x_mx || y < y_mn || y > y_mx || z < z_ant_min) continue;
        const int ix = std::clamp(static_cast<int>(std::floor((x - x_mn) / (x_mx - x_mn) * (kNX - 1))), 0, kNX - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((y - y_mn) / (y_mx - y_mn) * (kNY - 1))), 0, kNY - 1);
        float& cell = z_inner[static_cast<size_t>(ix * kNY + iy)];
        cell = std::min(cell, z);
        ++hits;
      }
      if (hits < 80u) return;
      // Fill empty inter-tendinous gaps smoothly across the linea alba / tendinous intersections
      for (int pass = 0; pass < 10; ++pass) {
        auto nxt = z_inner;
        for (int ix = 0; ix < kNX; ++ix)
          for (int iy = 0; iy < kNY; ++iy) {
            if (z_inner[static_cast<size_t>(ix * kNY + iy)] < 100.0f) continue;
            float s = 0.0f; int c = 0;
            for (int ox = -1; ox <= 1; ++ox)
              for (int oy = -1; oy <= 1; ++oy) {
                const int x2 = ix + ox, y2 = iy + oy;
                if (x2 >= 0 && x2 < kNX && y2 >= 0 && y2 < kNY) {
                  const float v = z_inner[static_cast<size_t>(x2 * kNY + y2)];
                  if (v < 100.0f) { s += v; ++c; }
                }
              }
            if (c > 0) nxt[static_cast<size_t>(ix * kNY + iy)] = s / static_cast<float>(c);
          }
        z_inner.swap(nxt);
      }
      for (int pass = 0; pass < 3; ++pass) {
        auto nxt = z_inner;
        for (int ix = 1; ix < kNX - 1; ++ix)
          for (int iy = 1; iy < kNY - 1; ++iy) {
            const float c0 = z_inner[static_cast<size_t>(ix * kNY + iy)];
            if (c0 > 100.0f) continue;
            float s = c0 * 4.0f, w = 4.0f;
            for (int d : {-1, 1}) {
              const float vx = z_inner[static_cast<size_t>((ix + d) * kNY + iy)];
              const float vy = z_inner[static_cast<size_t>(ix * kNY + (iy + d))];
              if (vx < 100.0f) { s += vx; w += 1.0f; }
              if (vy < 100.0f) { s += vy; w += 1.0f; }
            }
            nxt[static_cast<size_t>(ix * kNY + iy)] = s / w;
          }
        z_inner.swap(nxt);
      }
      valid = true;
    }

    float eval(float x, float y) const {
      if (!valid || x < x_mn || x > x_mx || y < y_mn || y > y_mx) return 10.0f;
      const float fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0f, 1.0f) * (kNX - 1);
      const float fy = std::clamp((y - y_mn) / (y_mx - y_mn), 0.0f, 1.0f) * (kNY - 1);
      const int x0 = std::min(kNX - 2, static_cast<int>(std::floor(fx)));
      const int y0 = std::min(kNY - 2, static_cast<int>(std::floor(fy)));
      const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
      const float a = z_inner[static_cast<size_t>(x0 * kNY + y0)] * (1.0f - tx) + z_inner[static_cast<size_t>((x0 + 1) * kNY + y0)] * tx;
      const float b = z_inner[static_cast<size_t>(x0 * kNY + y0 + 1)] * (1.0f - tx) + z_inner[static_cast<size_t>((x0 + 1) * kNY + y0 + 1)] * tx;
      const float v = a * (1.0f - ty) + b * ty;
      return (v < 100.0f) ? v : 10.0f;
    }
  };
  LiveAbdWallCeiling abd_wall;
  if (opt.enforce_abdominopelvic_clearance) {
    const V3 med_tmp = tf.valid ? tf.mediastinum_ctr : V3{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 abd_tmp = med_tmp + V3{0.0f, -0.155f * h_scale, 0.010f};
    abd_wall.build(skel, abd_tmp, bone_hash.pelv_ctr.y, med_tmp.y);
  }

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  MeshAccum acc_upper, acc_small, acc_large, acc_mes, acc_ves;
  acc_upper.init("FMA7148", "Organ_UpperGI", BoneMaterialKind::GiStomachWall, 34.0f);
  acc_small.init("FMA7200", "Organ_SmallIntestine", BoneMaterialKind::GiSmallIntestine, 25.0f);
  acc_large.init("FMA7201", "Organ_LargeIntestine", BoneMaterialKind::GiColonWall, 18.0f);
  acc_mes.init("FMA20570", "Organ_GiMesentery", BoneMaterialKind::GiMesenteryAdipose, -75.0f);
  acc_ves.init("FMA14749", "Organ_GiVessels", BoneMaterialKind::SystemicArtery, 42.0f);

  // Track duodenum medial wall centroid to seat Major Duodenal Papilla on GastricDuodenalCutaway
  V3 duod_ctr_live{};
  bool have_duod = false;

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::Gastrointestinal)) continue;
    const auto role = static_cast<GastrointestinalStructureRole>(s.role_id);

    const bool is_upper = (role == GastrointestinalStructureRole::Esophagus ||
                           role == GastrointestinalStructureRole::Stomach ||
                           role == GastrointestinalStructureRole::Duodenum);
    const bool is_small = (role == GastrointestinalStructureRole::Jejunum ||
                           role == GastrointestinalStructureRole::Ileum);
    const bool is_taenia = (role == GastrointestinalStructureRole::TaeniaeColi);
    const bool is_large = (role == GastrointestinalStructureRole::Cecum ||
                           role == GastrointestinalStructureRole::VermiformAppendix ||
                           role == GastrointestinalStructureRole::AscendingColon ||
                           role == GastrointestinalStructureRole::TransverseColon ||
                           role == GastrointestinalStructureRole::DescendingSigmoidColon ||
                           role == GastrointestinalStructureRole::Rectum || is_taenia);
    const bool is_mes = (role == GastrointestinalStructureRole::MesenteryPeritoneum);
    const bool is_ves = (role == GastrointestinalStructureRole::GiArterialArcade ||
                         role == GastrointestinalStructureRole::GiVenousArcade);

    if (opt.view_mode == GastrointestinalViewMode::MesentericVascularOnly) {
      if (!is_ves) continue;
    } else if (opt.view_mode == GastrointestinalViewMode::LowerGiColonFocus) {
      if (!is_large && !is_ves && !is_mes) continue;
    } else if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) {
      if (!is_upper && !is_ves) continue;
    }

    if (is_upper && !opt.include_upper_gi) continue;
    if (is_small && !opt.include_small_intestine) continue;
    if (is_large && !is_taenia && !opt.include_large_intestine) continue;
    if (is_taenia && (!opt.include_large_intestine || !opt.include_taeniae_coli)) continue;
    if (is_mes && !opt.include_mesentery) continue;
    if (is_ves && !opt.include_gi_vessels) continue;

    float cyc_w = res.physio.peristaltic_wave_01;
    if (role == GastrointestinalStructureRole::Stomach) {
      cyc_w = res.physio.gastric_distension_01;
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

    // Female 3-compartment pelvic dimorphism (DeLancey / Gray's MRI pelvimetry):
    // BP3D originates from a male cadaver (no uterus/vagina between bladder and rectum).
    // In the female true pelvis, gently seat the mid-pelvic Rectum deeper into the concave
    // S3-S5 sacral hollow while preserving 100% continuity at the rectosigmoid junction and
    // anal canal, opening the authentic Pouch of Douglas posterior to the cervix & vagina!
    if (role == GastrointestinalStructureRole::Rectum && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float r_ymn = 1e9f, r_ymx = -1e9f;
      for (const auto& pp : pts) {
        r_ymn = std::min(r_ymn, pp.y);
        r_ymx = std::max(r_ymx, pp.y);
      }
      const float r_yspan = std::max(0.03f, r_ymx - r_ymn);
      for (auto& pp : pts) {
        const float u = std::clamp((pp.y - r_ymn) / r_yspan, 0.0f, 1.0f);
        const float w_mid = std::pow(std::max(0.0f, std::sin(kPi * u)), 1.15f);
        pp.z -= 0.0085f * fem_w * w_mid * h_scale;
        if (pp.z > seg_ctr.z - 0.004f) {
          pp.z = (seg_ctr.z - 0.004f) + (pp.z - (seg_ctr.z - 0.004f)) * (1.0f - 0.14f * fem_w * w_mid);
        }
      }
    }

    // Live anterior abdominal wall peritoneal boundary guard (when `Muscles_TrunkCore` is present):
    // shifts any protruding anterior bowel slice posteriorly as a plump rigid cross-section (ZERO front-face flattening!)
    // strictly behind the inner face of Rectus Abdominis & Linea Alba!
    if (opt.enforce_abdominopelvic_clearance && abd_wall.valid) {
      constexpr int kNB = 32;
      float y0 = 1e9f, y1 = -1e9f;
      for (const auto& p : pts) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      const float y_span = std::max(0.02f, y1 - y0);
      std::array<float, kNB> slice_dz{};
      slice_dz.fill(0.0f);
      size_t ahits = 0u;
      const float z_floor = abd_ctr.z - 0.015f;
      for (size_t i = 0; i < nv; ++i) {
        const float z_lim = std::max(z_floor, abd_wall.eval(pts[i].x, pts[i].y) - 0.0045f);
        if (pts[i].z > z_lim) {
          const int b = std::clamp(static_cast<int>(std::floor((pts[i].y - y0) / y_span * (kNB - 1))), 0, kNB - 1);
          slice_dz[b] = std::min(slice_dz[b], std::max(-0.026f, z_lim - pts[i].z));
          ++ahits;
        }
      }
      if (ahits > 0u) {
        for (int sm = 0; sm < 4; ++sm) {
          auto nxt = slice_dz;
          for (int b = 0; b < kNB; ++b) {
            const float l = slice_dz[std::max(0, b - 1)];
            const float r = slice_dz[std::min(kNB - 1, b + 1)];
            nxt[b] = std::min(slice_dz[b], 0.25f * l + 0.50f * slice_dz[b] + 0.25f * r);
          }
          slice_dz = nxt;
        }
        for (size_t i = 0; i < nv; ++i) {
          const float fb = std::clamp((pts[i].y - y0) / y_span, 0.0f, 1.0f) * static_cast<float>(kNB - 1);
          const int b0 = std::min(kNB - 2, static_cast<int>(std::floor(fb)));
          const float t = fb - static_cast<float>(b0);
          const float dz_s = slice_dz[b0] * (1.0f - t) + slice_dz[b0 + 1] * t;
          pts[i].z += dz_s;
        }
        res.clearance_pushes += ahits;
      }
    }

    // Live abdominopelvic cortical bone clearance (Ribs, Sternum, C2-L5, Sacrum, Coccyx, Pelvis_L/R, Pubis)
    if (opt.enforce_abdominopelvic_clearance) {
      if (!bone_hash.samples.empty()) {
        const bool is_tube = (role == GastrointestinalStructureRole::Esophagus || is_ves || is_taenia);
        const float clr_m = (role == GastrointestinalStructureRole::Rectum || role == GastrointestinalStructureRole::Duodenum)
                                ? 0.0032f
                                : 0.0026f;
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
          for (int sm = 0; sm < 5; ++sm) {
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
      // Sub-diaphragmatic dome guard on Stomach fundus & Colon flexures (Esophagus legitimately passes via hiatus!)
      const bool check_diaph = (role == GastrointestinalStructureRole::Stomach ||
                                role == GastrointestinalStructureRole::AscendingColon ||
                                role == GastrointestinalStructureRole::TransverseColon ||
                                role == GastrointestinalStructureRole::DescendingSigmoidColon);
      if (check_diaph && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0; i < nv; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) {
            pts[i].y = y_lim;
            ++dhits;
          }
        }
        res.clearance_pushes += dhits;
      }
    }

    if (role == GastrointestinalStructureRole::Duodenum) {
      duod_ctr_live = seg_ctr;
      have_duod = true;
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

    // Optional Analytical Coronal Cutaway on Stomach & Duodenum + Sculpted Internal Gastric Rugae Mucosa!
    const bool cut_stom = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (role == GastrointestinalStructureRole::Stomach);
    const bool cut_duod = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (role == GastrointestinalStructureRole::Duodenum);
    if (cut_stom || cut_duod) {
      const float z_cut = seg_ctr.z + (cut_stom ? 0.006f : 0.002f);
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

      // Build thick sculpted inward-facing velvet-crimson Gastric Rugae / Duodenal Plicae mucosa lining
      // PLUS fleshy 3 mm muscular wall cutaway rim bridging outer serosa to inner mucosa!
      const size_t nv_c = pts.size();
      std::vector<V3> out_n(nv_c, {0.0f, 0.0f, 0.0f});
      for (size_t ti = 0; ti + 2u < tris.size(); ti += 3u) {
        const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
        const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
        out_n[a] = out_n[a] + cr; out_n[b] = out_n[b] + cr; out_n[c] = out_n[c] + cr;
      }
      std::vector<V3> muc_pts(nv_c);
      std::vector<uint8_t> muc_ao(nv_c, 200u);
      for (size_t i = 0; i < nv_c; ++i) {
        const V3 n_in = norm3(out_n[i]) * -1.0f;
        const float rim_taper = std::clamp((z_cut - pts[i].z) / 0.010f, 0.0f, 1.0f);
        // Sculpted prominent longitudinal gastric rugae (stomach) or circular plicae of Kerckring (duodenum)
        const float ph_s = pts[i].x * 310.0f + std::sin(pts[i].y * 135.0f) * 2.4f + pts[i].y * 115.0f;
        const float fold_s = 0.65f * std::sin(ph_s) + 0.35f * std::cos(ph_s * 2.0f);
        const float fold_d = std::sin(pts[i].y * 440.0f + pts[i].x * 165.0f);
        const float fold = cut_stom ? fold_s : fold_d;
        const float base_wall = cut_stom ? 0.0028f : 0.0020f;
        const float rugae_amp = (cut_stom ? 0.0038f : 0.0016f) * rim_taper;
        V3 mp = pts[i] + n_in * (base_wall + rugae_amp * (0.5f + 0.5f * fold));
        if (rim_taper < 0.05f) mp.z = z_cut;
        muc_pts[i] = mp;
        muc_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(122.0f + 118.0f * (0.5f + 0.5f * fold)), 72L, 250L));
      }
      std::vector<uint32_t> muc_tris = tris;
      for (size_t ti = 0; ti + 2u < muc_tris.size(); ti += 3u) std::swap(muc_tris[ti + 1u], muc_tris[ti + 2u]);
      acc_upper.append_submesh(
          muc_pts, muc_tris,
          std::vector<uint8_t>(nv_c, static_cast<uint8_t>(BoneMaterialKind::GiGastricMucosa)),
          muc_ao, ja_out, jb_out, wa_f);

      // Stitch crisp fleshy cross-section wall rim bridging outer serosal edge <-> inner mucosal edge!
      if (!cut_edges.empty()) {
        std::vector<V3> rim_p;
        std::vector<uint32_t> rim_t;
        rim_p.reserve(cut_edges.size() * 4u);
        rim_t.reserve(cut_edges.size() * 6u);
        for (const auto& [ea, eb] : cut_edges) {
          const uint32_t base = static_cast<uint32_t>(rim_p.size());
          rim_p.push_back(pts[ea]);
          rim_p.push_back(pts[eb]);
          rim_p.push_back(muc_pts[eb]);
          rim_p.push_back(muc_pts[ea]);
          const V3 cr = cross3(rim_p[base + 1u] - rim_p[base], rim_p[base + 2u] - rim_p[base]);
          if (cr.z >= 0.0f) {
            rim_t.push_back(base); rim_t.push_back(base + 1u); rim_t.push_back(base + 2u);
            rim_t.push_back(base); rim_t.push_back(base + 2u); rim_t.push_back(base + 3u);
          } else {
            rim_t.push_back(base); rim_t.push_back(base + 2u); rim_t.push_back(base + 1u);
            rim_t.push_back(base); rim_t.push_back(base + 3u); rim_t.push_back(base + 2u);
          }
        }
        const size_t nrv = rim_p.size();
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        acc_upper.append_submesh(
            rim_p, rim_t,
            std::vector<uint8_t>(nrv, static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa)),
            std::vector<uint8_t>(nrv, 224u),
            std::vector<uint8_t>(nrv, j_lu),
            std::vector<uint8_t>(nrv, j_lu),
            std::vector<float>(nrv, 1.0f));
      }
      ++res.procedural_structures_built;
    }

    MeshAccum* dst = &acc_ves;
    if (is_upper) dst = &acc_upper;
    else if (is_small) dst = &acc_small;
    else if (is_large) dst = &acc_large;
    else if (is_mes) dst = &acc_mes;

    dst->append_submesh(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    ++res.atlas_structures_built;
  }

  // Procedural Major Duodenal Papilla (Ampulla of Vater mound) + Stage 4.23 Kerckring `Plicae circulares`
  // mucosal folds visible inside opened D2 Duodenum cutaway!
  if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway && opt.include_upper_gi && have_duod) {
    const V3 pap_pos = duod_ctr_live + V3{-0.014f * h_scale, 0.002f * h_scale, -0.002f * h_scale};
    const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
    append_ellipsoid_node(acc_upper, pap_pos,
                          V3{0.0045f * h_scale, 0.0f, 0.0f},
                          V3{0.0f, 0.0055f * h_scale, 0.0f},
                          V3{0.0f, 0.0f, 0.0042f * h_scale},
                          BoneMaterialKind::BiliaryDuct, j_lu, j_lu, 1.0f);
    // 7 crescentic Kerckring circular folds (`Plicae circulares`) lining the posterior duodenal lumen!
    for (int fi = -3; fi <= 3; ++fi) {
      const float fy = static_cast<float>(fi) * 0.0068f * h_scale;
      std::vector<V3> fold_arc;
      fold_arc.reserve(9u);
      for (int k = 0; k <= 8; ++k) {
        const float u = static_cast<float>(k) / 8.0f;
        const float a = -0.45f * kPi + u * 0.90f * kPi;
        fold_arc.push_back(duod_ctr_live + V3{
            (-0.014f + std::sin(a) * 0.0115f) * h_scale,
            fy + std::cos(a) * 0.0014f * h_scale,
            (-0.003f - std::cos(a) * 0.0085f) * h_scale,
        });
      }
      append_tube_polyline(acc_upper, fold_arc, 0.0014f * h_scale, 0.0014f * h_scale, 6,
                           BoneMaterialKind::GiSmallIntestine, 212u, j_lu, j_lu, 1.0f);
    }
    ++res.procedural_structures_built;
  }

  for (MeshAccum* acc : {&acc_upper, &acc_small, &acc_large, &acc_mes, &acc_ves}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_gastrointestinal_abdominopelvic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_gastrointestinal_abdominopelvic_clearance(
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
    if (!is_gastrointestinal_organ_part(pt.name)) continue;
    const bool is_ves = (pt.name == "Organ_GiVessels");
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves || vm == static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::GiTaeniaColi);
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
                 "[bs_gi_validator] WARNING: %zu GI vertices penetrate abdominopelvic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

GastrointestinalAnatomyReport audit_gastrointestinal_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  GastrointestinalAnatomyReport rep{};
  const ProceduralBoneMesh* up = nullptr;
  const ProceduralBoneMesh* sm = nullptr;
  const ProceduralBoneMesh* lg = nullptr;
  const ProceduralBoneMesh* panc = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_UpperGI") up = &pt;
    else if (pt.name == "Organ_SmallIntestine") sm = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg = &pt;
    else if (pt.name == "Organ_Pancreas") panc = &pt;
  }

  auto mat_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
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

  const uint8_t m_esoph = static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa);
  const uint8_t m_stom  = static_cast<uint8_t>(BoneMaterialKind::GiStomachWall);
  const uint8_t m_sm    = static_cast<uint8_t>(BoneMaterialKind::GiSmallIntestine);
  const uint8_t m_col   = static_cast<uint8_t>(BoneMaterialKind::GiColonWall);
  const uint8_t m_rect  = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.esophagus_volume_cm3 = mat_vol_cm3(up, m_esoph);
  rep.stomach_volume_cm3 = mat_vol_cm3(up, m_stom);
  rep.duodenum_volume_cm3 = mat_vol_cm3(up, m_sm);
  rep.small_intestine_volume_cm3 = mat_vol_cm3(sm, 0u);
  rep.large_intestine_volume_cm3 = mat_vol_cm3(lg, m_col);
  rep.rectum_volume_cm3 = mat_vol_cm3(lg, m_rect);

  const auto p_esoph = collect_pts(up, m_esoph);
  const auto p_stom  = collect_pts(up, m_stom);
  const auto p_duod  = collect_pts(up, m_sm);
  const auto p_small = collect_pts(sm, 0u);
  const auto p_col   = collect_pts(lg, m_col);
  const auto p_rect  = collect_pts(lg, m_rect);
  const auto p_panc  = collect_pts(panc, 0u);

  rep.esophagus_to_stomach_gap_mm = cloud_gap_mm(p_esoph, p_stom);
  rep.stomach_to_duodenum_gap_mm = cloud_gap_mm(p_stom, p_duod);
  rep.duodenum_to_small_bowel_gap_mm = cloud_gap_mm(p_duod, p_small);
  rep.small_to_large_bowel_gap_mm = cloud_gap_mm(p_small, p_col);
  rep.duodenum_to_pancreas_gap_mm = cloud_gap_mm(p_duod, p_panc);

  if (!p_rect.empty()) {
    float sx = 0.0f;
    for (const auto& p : p_rect) sx += p.x;
    rep.rectum_centroid_x_mm = (sx / static_cast<float>(p_rect.size())) * 1000.0f;
  }

  // Verify zero Stomach & Colon vertices pierce above the live Thoracic Diaphragm underside!
  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const auto& p : p_stom) if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
    for (const auto& p : p_col)  if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
  }

  rep.valid = (rep.stomach_volume_cm3 > 200.0f && rep.large_intestine_volume_cm3 > 400.0f);
  return rep;
}


}  // namespace bs::anatomy
