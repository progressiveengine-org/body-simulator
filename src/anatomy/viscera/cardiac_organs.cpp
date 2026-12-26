// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 1: Heart, Pericardium, 4 Valves, Coronaries, Conduction System & Great Vessels.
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

namespace {
/// Builds the smooth double-walled Fibrous/Serous Pericardial Sac around the live heart point cloud.
void build_pericardial_sac(
    MeshAccum& acc,
    const std::vector<V3>& heart_pts,
    const V3& heart_ctr,
    const V3& apex_pt,
    PericardiumMode mode,
    const BoneSpatialHash* bone_hash,
    const V3& med_ctr) {
  if (mode == PericardiumMode::Off || heart_pts.size() < 40u) return;

  constexpr int kLat = 26, kLon = 36;
  std::vector<float> rad(static_cast<size_t>((kLat + 1) * kLon), 0.032f);

  // Measure maximum angular extent of the heart from its center in every (theta, phi) bin
  float y_min_h = 1e9f;
  for (const auto& p : heart_pts) {
    y_min_h = std::min(y_min_h, p.y);
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    // Splat gently across adjacent bins so no narrow crevices indent the fibrous sac
    for (int dt = -1; dt <= 1; ++dt) {
      const int jt = std::clamp(it + dt, 0, kLat);
      for (int dp = -1; dp <= 1; ++dp) {
        const int jp = (ip + dp + kLon) % kLon;
        const float w = (dt == 0 && dp == 0) ? 1.0f : 0.94f;
        float& cell = rad[static_cast<size_t>(jt * kLon + jp)];
        cell = std::max(cell, r * w);
      }
    }
  }
  // Smooth radial field periodically so the fibrous pericardium forms a taut, graceful conical tent!
  for (int pass = 0; pass < 5; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 0; i <= kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon;
        const int jp = (j + 1) % kLon;
        float sum = rad[static_cast<size_t>(i * kLon + j)] * 2.0f +
                    rad[static_cast<size_t>(i * kLon + jm)] +
                    rad[static_cast<size_t>(i * kLon + jp)];
        float wt = 4.0f;
        if (i > 0) { sum += rad[static_cast<size_t>((i - 1) * kLon + j)]; wt += 1.0f; }
        if (i < kLat) { sum += rad[static_cast<size_t>((i + 1) * kLon + j)]; wt += 1.0f; }
        nxt[static_cast<size_t>(i * kLon + j)] = sum / wt;
      }
    }
    rad.swap(nxt);
  }
  // Guarantee every heart point stays strictly inside the sac by +3.4 mm serous cavity clearance
  for (const auto& p : heart_pts) {
    const V3 d = p - heart_ctr;
    const float r = len3(d);
    if (r < 1e-4f) continue;
    const float th = std::acos(std::clamp(d.y / r, -1.0f, 1.0f));
    float ph = std::atan2(d.z, d.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const int it = std::clamp(static_cast<int>(std::lround(th / kPi * static_cast<float>(kLat))), 0, kLat);
    const int ip = static_cast<int>(std::lround(ph / (2.0f * kPi) * static_cast<float>(kLon))) % kLon;
    float& cell = rad[static_cast<size_t>(it * kLon + ip)];
    cell = std::max(cell, r + 0.0034f);
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> nxt = rad;
    for (int i = 1; i < kLat; ++i) {
      for (int j = 0; j < kLon; ++j) {
        const int jm = (j - 1 + kLon) % kLon, jp = (j + 1) % kLon;
        nxt[static_cast<size_t>(i * kLon + j)] =
            (rad[static_cast<size_t>(i * kLon + j)] * 2.0f +
             rad[static_cast<size_t>(i * kLon + jm)] +
             rad[static_cast<size_t>(i * kLon + jp)] +
             rad[static_cast<size_t>((i - 1) * kLon + j)] +
             rad[static_cast<size_t>((i + 1) * kLon + j)]) / 6.0f;
      }
    }
    rad.swap(nxt);
  }

  // Polar-ring double-walled fibrous pericardium:
  // In `Windowed` mode, orient the polar axis directly through the anterior surgical window (+Z tilted slightly left)
  // so the surgical cutout is a 100% RAZOR-SMOOTH circular/oval rim with ZERO voxel stair-steps and `morph=1` topology!
  constexpr int kPLat = 28, kPLon = 48;
  const float thick_m = 0.0012f;
  const float diaph_floor = y_min_h - 0.0030f;

  // Build local orthonormal frame `(ax_u, ax_v, ax_w)`:
  //   - Windowed mode: `ax_w` points straight out the anterior surgical window so ring `i = i_win` IS the smooth oval rim!
  //   - Intact mode: `ax_w = +Y` (superior vascular reflection collar at top pole).
  const V3 ax_w = (mode == PericardiumMode::Windowed)
                      ? norm3(V3{0.28f, -0.10f, 0.955f})
                      : V3{0.0f, 1.0f, 0.0f};
  const V3 ref_up = (mode == PericardiumMode::Windowed) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 ax_u = norm3(cross3(ref_up, ax_w));
  const V3 ax_v = norm3(cross3(ax_w, ax_u));

  // Sample bilinearly from our smoothed world-space (theta, phi) radial envelope `rad`
  auto sample_env_r = [&](const V3& dir) -> float {
    const float th = std::acos(std::clamp(dir.y, -1.0f, 1.0f));
    float ph = std::atan2(dir.z, dir.x);
    if (ph < 0.0f) ph += 2.0f * kPi;
    const float ft = th / kPi * static_cast<float>(kLat);
    const float fp = ph / (2.0f * kPi) * static_cast<float>(kLon);
    const int t0 = std::clamp(static_cast<int>(std::floor(ft)), 0, kLat - 1);
    const int t1 = t0 + 1;
    const float wt = std::clamp(ft - static_cast<float>(t0), 0.0f, 1.0f);
    const int p0 = ((static_cast<int>(std::floor(fp)) % kLon) + kLon) % kLon;
    const int p1 = (p0 + 1) % kLon;
    const float wp = fp - std::floor(fp);
    const float r00 = rad[static_cast<size_t>(t0 * kLon + p0)];
    const float r01 = rad[static_cast<size_t>(t0 * kLon + p1)];
    const float r10 = rad[static_cast<size_t>(t1 * kLon + p0)];
    const float r11 = rad[static_cast<size_t>(t1 * kLon + p1)];
    return (r00 * (1.0f - wp) + r01 * wp) * (1.0f - wt) +
           (r10 * (1.0f - wp) + r11 * wp) * wt;
  };

  // Ring range: skip polar cap `alpha < alpha_min` (either anterior surgical window OR superior great-vessel collar!)
  const float alpha_min = (mode == PericardiumMode::Windowed) ? 0.68f : 0.34f;
  const float alpha_max = kPi - 0.04f;
  const size_t grid_n = static_cast<size_t>((kPLat + 1) * kPLon);
  std::vector<V3> pts(grid_n * 2u);
  std::vector<uint8_t> ao_v(grid_n * 2u, 224u);

  for (int i = 0; i <= kPLat; ++i) {
    const float u_i = static_cast<float>(i) / static_cast<float>(kPLat);
    const float alpha = alpha_min + (alpha_max - alpha_min) * u_i;
    const float sa = std::sin(alpha), ca = std::cos(alpha);
    for (int j = 0; j < kPLon; ++j) {
      const float beta = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kPLon);
      // Slight horizontal oval shaping on the surgical window rim (wider left-right than tall!)
      const float oval_u = (mode == PericardiumMode::Windowed) ? (1.0f + 0.14f * (1.0f - u_i)) : 1.0f;
      const V3 dir = norm3(ax_w * ca + ax_u * (sa * std::cos(beta) * oval_u) + ax_v * (sa * std::sin(beta)));
      const float r_out = sample_env_r(dir) + 0.0014f;
      V3 p_out = heart_ctr + dir * r_out;
      if (p_out.y < diaph_floor) p_out.y = diaph_floor + (p_out.y - diaph_floor) * 0.18f;
      // Gently flare the surgical window rim slightly outward (+0.6 mm) like a retracted anatomical specimen!
      const float rim_flare = (mode == PericardiumMode::Windowed && i <= 2) ? (0.0007f * static_cast<float>(3 - i) / 3.0f) : 0.0f;
      p_out = p_out + dir * rim_flare;
      const V3 p_in = p_out - dir * thick_m;
      const size_t idx = static_cast<size_t>(i * kPLon + j);
      pts[idx] = p_out;
      pts[grid_n + idx] = p_in;
      ao_v[grid_n + idx] = 172u;
    }
  }
  // Enforce strict thoracic bone clearance (matching audit_cardiac_thoracic_clearance radius=25 mm, monotonic convergence!)
  // Smoothly diffuse any anterior sternocostal / posterior spinal impression across polar ring neighbors
  // so the surgical pericardial window rim stays a 100% silk-smooth oval with ZERO localized pinch notches!
  if (bone_hash && !bone_hash->samples.empty()) {
    std::vector<V3> orig_out(pts.begin(), pts.begin() + static_cast<ptrdiff_t>(grid_n));
    std::vector<V3> orig_wall(grid_n);
    for (size_t idx = 0; idx < grid_n; ++idx) orig_wall[idx] = pts[grid_n + idx] - pts[idx];
    constexpr float kPeriClr = 0.0028f;
    size_t total_moved = 0u;
    for (int pass = 0; pass < 6; ++pass) {
      size_t moved = 0u;
      for (size_t idx = 0; idx < grid_n; ++idx) {
        V3& pout = pts[idx];
        V3& pin = pts[grid_n + idx];
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        if (bone_hash->nearest(pout, 0.025f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pout - bs.pos, push_dir);
          if (sd < kPeriClr) {
            const V3 delta = push_dir * std::min(0.018f, kPeriClr - sd);
            pout = pout + delta;
            pin = pin + delta;
            ++moved;
          }
        }
        if (bone_hash->nearest(pin, 0.025f, bs, bd) && bd < 0.020f) {
          const V3 push_dir = norm3(med_ctr - bs.pos);
          const float sd = dot3(pin - bs.pos, push_dir);
          if (sd < kPeriClr) {
            pin = pin + push_dir * std::min(0.018f, kPeriClr - sd);
            ++moved;
          }
        }
      }
      total_moved += moved;
      if (moved == 0u) break;
    }
    if (total_moved > 0u) {
      std::vector<V3> disp(grid_n);
      for (size_t idx = 0; idx < grid_n; ++idx) disp[idx] = pts[idx] - orig_out[idx];
      std::vector<V3> tmp(grid_n);
      for (int sm = 0; sm < 8; ++sm) {
        for (int i = 0; i <= kPLat; ++i) {
          for (int j = 0; j < kPLon; ++j) {
            const size_t idx = static_cast<size_t>(i * kPLon + j);
            const int jm = (j - 1 + kPLon) % kPLon;
            const int jp = (j + 1) % kPLon;
            V3 acc = disp[idx] * 2.0f + disp[static_cast<size_t>(i * kPLon + jm)] + disp[static_cast<size_t>(i * kPLon + jp)];
            float wt = 4.0f;
            if (i > 0) { acc = acc + disp[static_cast<size_t>((i - 1) * kPLon + j)]; wt += 1.0f; }
            if (i < kPLat) { acc = acc + disp[static_cast<size_t>((i + 1) * kPLon + j)]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[idx] = (len3(disp[idx]) > len3(avg)) ? (disp[idx] * 0.62f + avg * 0.38f) : avg;
          }
        }
        disp.swap(tmp);
      }
      for (size_t idx = 0; idx < grid_n; ++idx) {
        pts[idx] = orig_out[idx] + disp[idx];
        pts[grid_n + idx] = pts[idx] + orig_wall[idx];
      }
      // Final 2-pass clearance guard so 0 vertices ever cross bone cortex after smoothing!
      for (int pass = 0; pass < 3; ++pass) {
        for (size_t idx = 0; idx < grid_n; ++idx) {
          for (V3* ptr : {&pts[idx], &pts[grid_n + idx]}) {
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_hash->nearest(*ptr, 0.025f, bs, bd) && bd < 0.018f) {
              const V3 push_dir = norm3(med_ctr - bs.pos);
              const float sd = dot3(*ptr - bs.pos, push_dir);
              if (sd < kPeriClr) *ptr = *ptr + push_dir * std::min(0.016f, kPeriClr - sd);
            }
          }
        }
      }
    }
  }

  std::vector<uint32_t> tris;
  auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) {
    if (!flip) {
      tris.push_back(a); tris.push_back(c); tris.push_back(d);
      tris.push_back(a); tris.push_back(d); tris.push_back(b);
    } else {
      tris.push_back(a); tris.push_back(d); tris.push_back(c);
      tris.push_back(a); tris.push_back(b); tris.push_back(d);
    }
  };
  const uint32_t g = static_cast<uint32_t>(grid_n);
  for (int i = 0; i < kPLat; ++i) {
    for (int j = 0; j < kPLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
      const uint32_t a = static_cast<uint32_t>(i * kPLon + j);
      const uint32_t b = static_cast<uint32_t>(i * kPLon) + jn;
      const uint32_t c = static_cast<uint32_t>((i + 1) * kPLon + j);
      const uint32_t d = static_cast<uint32_t>((i + 1) * kPLon) + jn;
      emit_quad(a, b, c, d, false);
      emit_quad(g + a, g + b, g + c, g + d, true);
    }
  }
  // Stitch silky-smooth rolled thickness rim around the anterior surgical window (i = 0) and rear pole (i = kPLat)!
  for (int j = 0; j < kPLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kPLon);
    emit_quad(static_cast<uint32_t>(j), jn, g + static_cast<uint32_t>(j), g + jn, true);
    const uint32_t b0 = static_cast<uint32_t>(kPLat * kPLon + j);
    const uint32_t b1 = static_cast<uint32_t>(kPLat * kPLon) + jn;
    emit_quad(b0, b1, g + b0, g + b1, false);
  }
  (void)apex_pt;

  const size_t nv = pts.size();
  acc.append_submesh(
      pts, tris,
      std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::PericardialMembrane)),
      ao_v,
      std::vector<uint8_t>(nv, static_cast<uint8_t>(RigJointId::Thorax)),
      std::vector<uint8_t>(nv, static_cast<uint8_t>(RigJointId::Thorax)),
      std::vector<float>(nv, 1.0f));
}

}  // namespace

CardiacOrganBuildResult attach_cardiac_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CardiacOrganOptions& opt) {
  CardiacOrganBuildResult res{};
  physiology::CardiacCycleInput ci{};
  ci.cardiac_phase_01 = opt.cardiac_phase_01;
  ci.respiration_phase_01 = opt.respiration_phase_01;
  ci.hemo = opt.hemo;
  res.cycle = physiology::evaluate_cardiac_cycle(genome, ci);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  // Remove any previously attached Wave-1 cardiac parts so repeated calls are cleanly idempotent!
  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_cardiac_organ_part(p.name); }),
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

  // First pass: evaluate live positions for every Wave-1 atlas structure
  struct EvalStruct {
    const OrganAtlasStructure* src = nullptr;
    std::vector<V3> pts;
    V3 ctr{};
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  };
  std::vector<EvalStruct> evals;
  evals.reserve(atlas->structures().size());
  std::unordered_map<std::string, size_t> by_name;

  // Measure reference F23/morphed heart center first so stature scaling pivots cleanly around the mediastinum!
  V3 raw_heart_ctr{0.025f, 0.345f, 0.040f};
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HeartAndGreatVessels) &&
        s.name == "BiventricularMyocardium" && s.num_verts > 0u) {
      V3 sum{};
      for (uint32_t i = 0u; i < s.num_verts; ++i) {
        sum.x += s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w;
        sum.y += s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w;
        sum.z += s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w
                 + static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w;
      }
      raw_heart_ctr = sum * (1.0f / static_cast<float>(s.num_verts));
      break;
    }
  }
  // Exact rigid-invariant mediastinal anchor translation:
  // `ref_med` is the exact TPS reference mediastinum (`lerp(T5..T8, Sternum, 0.54)`) stored in `BORG0001`.
  // On `FullSkeleton206`, `tf.mediastinum_ctr == ref_med` -> 0.00 mm artificial shift (ZERO spinal crushing!).
  // On isolated `ThoracicCage`, `tf.mediastinum_ctr - ref_med` equals the exact local cage translation!
  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 target_anchor = raw_heart_ctr + anchor_shift;

  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HeartAndGreatVessels)) continue;
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    // Choose physiological cycle multiplier matching Wiggers cardiac mechanics
    float cyc_w = 0.0f;
    if (role == CardiacStructureRole::VentricularMyocardium ||
        role == CardiacStructureRole::PapillaryMuscle ||
        role == CardiacStructureRole::CoronaryArtery ||
        role == CardiacStructureRole::CoronaryVein ||
        (role == CardiacStructureRole::ChamberCavity && s.name.find("Ventricle") != std::string::npos)) {
      cyc_w = res.cycle.ventricular_contraction_01;
    } else if (role == CardiacStructureRole::AtrialWall ||
               (role == CardiacStructureRole::ChamberCavity && s.name.find("Atrium") != std::string::npos)) {
      cyc_w = res.cycle.atrial_contraction_01;
    } else if (role == CardiacStructureRole::SystemicGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatArtery) {
      cyc_w = res.cycle.great_vessel_pulse_01;
    } else if (role == CardiacStructureRole::SystemicGreatVein ||
               role == CardiacStructureRole::PulmonaryGreatVein) {
      cyc_w = res.cycle.atrial_contraction_01 * 0.45f;
    } else {
      cyc_w = res.cycle.ventricular_contraction_01;
    }

    EvalStruct ev{};
    ev.src = &s;
    ev.pts.resize(s.num_verts);
    V3 sum{};
    for (uint32_t i = 0u; i < s.num_verts; ++i) {
      const size_t k = static_cast<size_t>(i) * 3u;
      V3 p{
          s.pos_female[k + 0u] + static_cast<float>(s.d_male[k + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 1u] + static_cast<float>(s.d_male[k + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 2u] + static_cast<float>(s.d_male[k + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 2u]) * s.scale_cycle * cyc_w,
      };
      // Scale cleanly around mediastinal anchor and apply full translation into live thorax frame!
      p = raw_heart_ctr + (p - raw_heart_ctr) * h_scale + anchor_shift;
      ev.pts[i] = p;
      sum = sum + p;
      ev.bmin.x = std::min(ev.bmin.x, p.x); ev.bmin.y = std::min(ev.bmin.y, p.y); ev.bmin.z = std::min(ev.bmin.z, p.z);
      ev.bmax.x = std::max(ev.bmax.x, p.x); ev.bmax.y = std::max(ev.bmax.y, p.y); ev.bmax.z = std::max(ev.bmax.z, p.z);
    }
    ev.ctr = sum * (1.0f / std::max(1.0f, static_cast<float>(s.num_verts)));
    by_name[s.name] = evals.size();
    evals.push_back(std::move(ev));
  }

  // Locate live heart centroid, apex, base, and chamber centers for valve opening & procedural complements
  V3 heart_ctr = target_anchor;
  V3 heart_apex = heart_ctr + V3{0.045f, -0.045f, 0.045f};
  V3 heart_base = heart_ctr + V3{-0.020f, 0.040f, -0.020f};
  if (auto it = by_name.find("BiventricularMyocardium"); it != by_name.end()) {
    const auto& myo = evals[it->second];
    heart_ctr = myo.ctr;
    float best_ap = -1e9f, best_bs = 1e9f;
    for (const auto& p : myo.pts) {
      const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
      if (sc > best_ap) { best_ap = sc; heart_apex = p; }
      if (sc < best_bs) { best_bs = sc; heart_base = p; }
    }
  }
  const V3 heart_axis = norm3(heart_apex - heart_base);

  // Apply live physiological 4-valve aperture opening kinematics!
  auto ctr_of = [&](const char* nm, const V3& fb) -> V3 {
    auto it = by_name.find(nm);
    return (it != by_name.end()) ? evals[it->second].ctr : fb;
  };
  const V3 ao_val_ctr = (ctr_of("AorticValve_AnteriorCusp", heart_base) +
                         ctr_of("AorticValve_LeftPosteriorCusp", heart_base) +
                         ctr_of("AorticValve_RightPosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 pu_val_ctr = (ctr_of("PulmonaryValve_LeftAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_RightAntCusp", heart_base) +
                         ctr_of("PulmonaryValve_PosteriorCusp", heart_base)) * (1.0f / 3.0f);
  const V3 mi_val_ctr = (ctr_of("MitralValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("MitralValve_PosteriorLeaflet", heart_ctr)) * 0.5f;
  const V3 tr_val_ctr = (ctr_of("TricuspidValve_AnteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_PosteriorLeaflet", heart_ctr) +
                         ctr_of("TricuspidValve_SeptalLeaflet", heart_ctr)) * (1.0f / 3.0f);

  for (auto& ev : evals) {
    const auto role = static_cast<CardiacStructureRole>(ev.src->role_id);
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp) {
      const float open = (role == CardiacStructureRole::AorticValveCusp) ? res.cycle.aortic_open_01
                                                                         : res.cycle.pulmonary_open_01;
      if (open > 0.01f) {
        const V3 vctr = (role == CardiacStructureRole::AorticValveCusp) ? ao_val_ctr : pu_val_ctr;
        const V3 out_rad = norm3(ev.ctr - vctr);
        const V3 hinge = vctr + out_rad * 0.0085f;
        const V3 flow_up = (role == CardiacStructureRole::AorticValveCusp)
                               ? norm3(V3{-0.15f, 0.92f, 0.35f})
                               : norm3(V3{0.25f, 0.88f, -0.40f});
        const V3 rot_ax = norm3(cross3(out_rad, flow_up));
        const float ang = open * 38.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
    } else if (role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      const float open = (role == CardiacStructureRole::MitralValveLeaflet) ? res.cycle.mitral_open_01
                                                                            : res.cycle.tricuspid_open_01;
      if (open > 0.01f) {
        const V3 vctr = (role == CardiacStructureRole::MitralValveLeaflet) ? mi_val_ctr : tr_val_ctr;
        const V3 out_rad = norm3(ev.ctr - vctr);
        const V3 hinge = vctr + out_rad * 0.012f;
        const V3 rot_ax = norm3(cross3(heart_axis, out_rad));
        const float ang = open * 28.0f * kDeg2Rad;
        for (auto& p : ev.pts) p = rotate_pt_axis(p, hinge, rot_ax, ang);
      }
    }
  }

  // Enforce live thoracic cortical clearance (Sternum, Costal Cartilages, Ribs 1-12, Spine)
  if (opt.enforce_thoracic_clearance && !bone_hash.samples.empty()) {
    const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
    for (auto& ev : evals) {
      const auto role = static_cast<CardiacStructureRole>(ev.src->role_id);
      const bool is_vessel = (role == CardiacStructureRole::SystemicGreatArtery ||
                              role == CardiacStructureRole::SystemicGreatVein ||
                              role == CardiacStructureRole::PulmonaryGreatArtery ||
                              role == CardiacStructureRole::PulmonaryGreatVein);
      const float clr_m = is_vessel ? 0.0030f : 0.0028f;
      const bool is_wall = (role == CardiacStructureRole::VentricularMyocardium ||
                            role == CardiacStructureRole::AtrialWall);
      std::vector<V3> orig_pts;
      if (is_wall) orig_pts = ev.pts;
      size_t total_ev_moved = 0u;
      for (int pass = 0; pass < 8; ++pass) {
        size_t moved = 0u;
        for (auto& p : ev.pts) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(p, 0.025f, bs, bd) && bd < 0.018f) {
            // Great vessels exiting thoracic outlet (Subclavian arching over Rib 1!) deflect outward along cortical normal!
            const V3 push_dir = is_vessel ? bs.norm : norm3(med_ctr - bs.pos);
            const float sd = dot3(p - bs.pos, push_dir);
            if (sd < clr_m) {
              const float step_gain = (pass < 4) ? 1.0f : 0.70f;
              p = p + push_dir * std::min(0.016f, (clr_m - sd) * step_gain);
              ++res.thoracic_clearance_pushes;
              ++moved;
            }
          }
        }
        total_ev_moved += moved;
        if (moved == 0u) break;
      }
      // Smooth local sternocostal contact impression across myocardial neighbors so clearance produces a broad,
      // organic sternal-surface flattening instead of a localized pinhole dimple!
      if (is_wall && total_ev_moved > 0u && !ev.src->indices.empty()) {
        const size_t nv_e = ev.pts.size();
        std::vector<V3> disp(nv_e);
        for (size_t i = 0; i < nv_e; ++i) disp[i] = ev.pts[i] - orig_pts[i];
        std::vector<std::vector<uint32_t>> adj(nv_e);
        for (size_t t = 0; t + 2u < ev.src->indices.size(); t += 3u) {
          const uint32_t a = ev.src->indices[t], b = ev.src->indices[t + 1u], c = ev.src->indices[t + 2u];
          if (a < nv_e && b < nv_e && c < nv_e) {
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
          }
        }
        std::vector<V3> tmp(nv_e);
        for (int sm = 0; sm < 6; ++sm) {
          for (size_t i = 0; i < nv_e; ++i) {
            V3 acc = disp[i] * 2.0f;
            float wt = 2.0f;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            // Keep at least original displacement magnitude where needed for bone clearance!
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv_e; ++i) {
          ev.pts[i] = orig_pts[i] + disp[i];
          // Guarantee zero bone piercing remains after smoothing
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bone_hash.nearest(ev.pts[i], 0.025f, bs, bd) && bd < 0.016f) {
            const V3 push_dir = norm3(med_ctr - bs.pos);
            const float sd = dot3(ev.pts[i] - bs.pos, push_dir);
            if (sd < clr_m) ev.pts[i] = ev.pts[i] + push_dir * std::min(0.012f, clr_m - sd);
          }
        }
      }
    }
  }

  // Assemble clean logical organ mesh groups so users & viewers can toggle every layer independently!
  MeshAccum acc_myo, acc_valves, acc_coronary, acc_vessels, acc_pericard, acc_conduct;
  acc_myo.init("FMA7088", "Organ_HeartMyocardium", BoneMaterialKind::CardiacMyocardium, 45.0f);
  acc_valves.init("FMA7110", "Organ_HeartValves", BoneMaterialKind::CardiacValveLeaflet, 58.0f);
  acc_coronary.init("FMA49893", "Organ_CoronaryVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_vessels.init("FMA3734", "Organ_GreatVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_pericard.init("FMA9869", "Organ_Pericardium", BoneMaterialKind::PericardialMembrane, 36.0f);
  acc_conduct.init("FMA9477", "Organ_CardiacConduction", BoneMaterialKind::CardiacConductionFiber, 40.0f);

  // Coronal 4-chamber cutaway plane (slices open anterior LV/RV/RA/LA walls cleanly, preserving septum & valves!)
  const V3 cut_norm = norm3(V3{0.24f, 0.14f, 0.96f});
  const float cut_d = dot3(heart_ctr + cut_norm * 0.004f, cut_norm);

  std::vector<V3> heart_outer_pts;
  for (const auto& ev : evals) {
    const auto& s = *ev.src;
    const auto role = static_cast<CardiacStructureRole>(s.role_id);

    if (role == CardiacStructureRole::ChamberCavity && !(opt.include_internal_cavities || opt.coronal_cutaway)) {
      continue;
    }
    if ((role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) &&
        (!opt.include_coronaries || opt.coronal_cutaway)) {
      continue;
    }
    if ((role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
         role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) &&
        !opt.include_great_vessels) {
      continue;
    }
    if ((role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
         role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet ||
         role == CardiacStructureRole::PapillaryMuscle) &&
        !opt.include_valves_and_chordae) {
      continue;
    }

    if (role == CardiacStructureRole::VentricularMyocardium || role == CardiacStructureRole::AtrialWall) {
      heart_outer_pts.insert(heart_outer_pts.end(), ev.pts.begin(), ev.pts.end());
    }

    // Exact analytical triangle-plane clipping for coronal 4-chamber cutaway (razor-straight surgical rim, ZERO sawtooth!)
    const bool is_coronary = (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein);
    const bool apply_cut = opt.coronal_cutaway &&
                           (role == CardiacStructureRole::VentricularMyocardium ||
                            role == CardiacStructureRole::AtrialWall ||
                            role == CardiacStructureRole::ChamberCavity ||
                            is_coronary);
    const float local_cut_d = is_coronary ? (cut_d - 0.003f) : cut_d;
    std::vector<V3> out_pts = ev.pts;
    std::vector<uint8_t> out_mat = s.mat_id;
    std::vector<uint8_t> out_ao = s.ao;
    std::vector<uint8_t> out_ja = s.joint_id;
    std::vector<uint8_t> out_jb = s.joint_id_b;
    std::vector<float> out_wa(s.num_verts);
    for (uint32_t i = 0u; i < s.num_verts; ++i) out_wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
    if (role == CardiacStructureRole::ChamberCavity) {
      for (auto& a : out_ao) a = static_cast<uint8_t>(std::max<int>(90, static_cast<int>(a) - 55));
    }

    std::vector<uint32_t> keep_tris;
    std::vector<std::pair<V3, V3>> myo_cut_edges;
    if (apply_cut) {
      keep_tris.reserve(s.indices.size());
      auto add_interp = [&](uint32_t u, uint32_t v, float t) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(out_pts.size());
        out_pts.push_back(lerp3(out_pts[u], out_pts[v], t));
        out_mat.push_back(out_mat[u]);
        out_ao.push_back(static_cast<uint8_t>(std::clamp(
            static_cast<int>(std::lround(out_ao[u] * (1.0f - t) + out_ao[v] * t)), 0, 255)));
        out_ja.push_back(out_ja[u]);
        out_jb.push_back(out_jb[u]);
        out_wa.push_back(out_wa[u] * (1.0f - t) + out_wa[v] * t);
        return nid;
      };
      const bool rec_rim = (role == CardiacStructureRole::VentricularMyocardium);
      for (size_t i = 0; i + 2u < s.indices.size(); i += 3u) {
        const uint32_t idx[3] = {s.indices[i], s.indices[i + 1u], s.indices[i + 2u]};
        const float sd[3] = {dot3(out_pts[idx[0]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[1]], cut_norm) - local_cut_d,
                             dot3(out_pts[idx[2]], cut_norm) - local_cut_d};
        std::vector<uint32_t> poly;
        poly.reserve(4u);
        uint32_t ce[2]{}; int cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] <= 0.0f), in1 = (sd[ne] <= 0.0f);
          if (in0) poly.push_back(idx[e]);
          if (in0 != in1) {
            const float t = sd[e] / (sd[e] - sd[ne]);
            const uint32_t nid = add_interp(idx[e], idx[ne], std::clamp(t, 0.0f, 1.0f));
            poly.push_back(nid);
            if (rec_rim && cn < 2) ce[cn++] = nid;
          }
        }
        if (poly.size() >= 3u) {
          keep_tris.push_back(poly[0]); keep_tris.push_back(poly[1]); keep_tris.push_back(poly[2]);
          if (poly.size() == 4u) {
            keep_tris.push_back(poly[0]); keep_tris.push_back(poly[2]); keep_tris.push_back(poly[3]);
          }
          if (rec_rim && cn == 2) {
            myo_cut_edges.push_back({out_pts[ce[0]], out_pts[ce[1]]});
          }
        }
      }
    }
    const std::vector<uint32_t>& use_tris = apply_cut ? keep_tris : s.indices;
    if (use_tris.size() < 3u) continue;

    MeshAccum* target = &acc_myo;
    if (role == CardiacStructureRole::AorticValveCusp || role == CardiacStructureRole::PulmonaryValveCusp ||
        role == CardiacStructureRole::MitralValveLeaflet || role == CardiacStructureRole::TricuspidValveLeaflet) {
      target = &acc_valves;
    } else if (role == CardiacStructureRole::CoronaryArtery || role == CardiacStructureRole::CoronaryVein) {
      target = &acc_coronary;
    } else if (role == CardiacStructureRole::SystemicGreatArtery || role == CardiacStructureRole::PulmonaryGreatArtery ||
               role == CardiacStructureRole::PulmonaryGreatVein || role == CardiacStructureRole::SystemicGreatVein) {
      target = &acc_vessels;
    }

    target->append_submesh(out_pts, use_tris, out_mat, out_ao, out_ja, out_jb, out_wa);

    // Phase 4 v71 Thick Beveled Myocardial Wall Rim (10.5 mm LV vs 4.2 mm RV!) along coronal cutaway!
    if (!myo_cut_edges.empty() && opt.coronal_cutaway) {
      V3 lv_c = ev.ctr + V3{0.020f, -0.008f, -0.004f};
      V3 rv_c = ev.ctr + V3{-0.018f, -0.004f, 0.008f};
      if (auto it = by_name.find("LeftVentricleCavity"); it != by_name.end()) lv_c = evals[it->second].ctr;
      if (auto it = by_name.find("RightVentricleCavity"); it != by_name.end()) rv_c = evals[it->second].ctr;
      const V3 mid_v = (lv_c + rv_c) * 0.5f;
      std::vector<V3> rp;
      std::vector<uint32_t> rt;
      std::vector<uint8_t> rm, rao, rja, rjb;
      std::vector<float> rwa;
      const uint8_t m_myo = static_cast<uint8_t>(BoneMaterialKind::CardiacMyocardium);
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);
      const uint8_t jth = static_cast<uint8_t>(RigJointId::Thorax);
      for (const auto& [pa, pb] : myo_cut_edges) {
        if (len3(pb - pa) < 0.0003f) continue;
        auto inset_pt = [&](const V3& p) -> V3 {
          const float lv_w = std::clamp((p.x - mid_v.x + 0.012f) / 0.028f, 0.0f, 1.0f);
          const float thick = 0.0042f + 0.0063f * lv_w;  // Physiological 4.2 mm RV -> 10.5 mm LV wall thickness!
          const V3 cav = lerp3(rv_c, lv_c, lv_w);
          V3 to_in = cav - p;
          to_in = to_in - cut_norm * dot3(to_in, cut_norm);
          const float tl = len3(to_in);
          if (tl < 1e-4f) return p;
          return p + to_in * (std::min(thick, tl * 0.48f) / tl) - cut_norm * 0.0014f;
        };
        const V3 ia = inset_pt(pa), ib = inset_pt(pb);
        const uint32_t base = static_cast<uint32_t>(rp.size());
        rp.push_back(pa); rp.push_back(pb); rp.push_back(ia); rp.push_back(ib);
        rm.push_back(m_myo); rm.push_back(m_myo); rm.push_back(m_end); rm.push_back(m_end);
        rao.push_back(238u); rao.push_back(238u); rao.push_back(202u); rao.push_back(202u);
        for (int k = 0; k < 4; ++k) { rja.push_back(jth); rjb.push_back(jth); rwa.push_back(1.0f); }
        const V3 cr = cross3(pb - pa, ia - pa);
        if (dot3(cr, cut_norm) >= 0.0f) {
          rt.push_back(base + 0u); rt.push_back(base + 1u); rt.push_back(base + 3u);
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 2u);
        } else {
          rt.push_back(base + 0u); rt.push_back(base + 3u); rt.push_back(base + 1u);
          rt.push_back(base + 0u); rt.push_back(base + 2u); rt.push_back(base + 3u);
        }
      }
      acc_myo.append_submesh(rp, rt, rm, rao, rja, rjb, rwa);
    }
    ++res.atlas_structures_built;
  }

  constexpr uint8_t jThorLo = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jThorUp = static_cast<uint8_t>(RigJointId::Thorax);

  // Phase 4 v71 Sculpted 3D Endocardial Trabeculae Carneae (LV & RV posterior walls) + Pectinate Muscles (RA)!
  if (opt.coronal_cutaway) {
    auto emit_endocardial_ridges = [&](const char* cav_nm, int n_ridges, float rad_m, bool comb_pattern) {
      auto itc = by_name.find(cav_nm);
      if (itc == by_name.end()) return;
      const auto& cav = evals[itc->second];
      std::vector<V3> post_pts;
      for (const auto& p : cav.pts) {
        if (dot3(p, cut_norm) < cut_d - 0.004f) post_pts.push_back(p);
      }
      if (post_pts.size() < 24u) return;
      V3 ctr = cav.ctr;
      float r_span = 0.0f;
      for (const auto& p : post_pts) r_span = std::max(r_span, len3(p - ctr));
      r_span = std::clamp(r_span, 0.014f, 0.042f);
      const V3 up{0.0f, 1.0f, 0.0f};
      const V3 side = norm3(cross3(up, cut_norm));
      const uint8_t m_end = static_cast<uint8_t>(BoneMaterialKind::HeartEndocardiumWall);

      for (int k = 0; k < n_ridges; ++k) {
        const float fk = (static_cast<float>(k) + 0.5f) / static_cast<float>(n_ridges);
        // Pick two endpoints on the posterior cavity hemisphere to bridge with a curved muscular trabecula!
        const float ang0 = comb_pattern ? (-0.75f + 1.50f * fk) : (-1.15f + 2.30f * fk);
        const float ang1 = comb_pattern ? (ang0 + 0.08f) : (ang0 + ((k % 2 == 0) ? 0.65f : -0.60f));
        const V3 target_a = ctr + side * (std::sin(ang0) * r_span * 0.72f) + up * ((comb_pattern ? -0.42f : -0.58f) * r_span + (k % 3) * 0.004f) - cut_norm * (r_span * 0.46f);
        const V3 target_b = ctr + side * (std::sin(ang1) * r_span * 0.72f) + up * ((comb_pattern ?  0.42f :  0.52f) * r_span - (k % 2) * 0.005f) - cut_norm * (r_span * 0.42f);
        auto snap_post = [&](const V3& q) -> V3 {
          V3 best = post_pts[0]; float bd = 1e9f;
          for (const auto& p : post_pts) {
            const float d = len3(p - q);
            if (d < bd) { bd = d; best = p; }
          }
          return best + cut_norm * 0.0010f;
        };
        const V3 pa = snap_post(target_a), pb = snap_post(target_b);
        if (len3(pb - pa) < 0.008f) continue;
        const V3 pm = snap_post((pa + pb) * 0.5f + side * ((k % 2 == 0 ? 1.0f : -1.0f) * 0.0045f));
        constexpr int kSteps = 8;
        constexpr int kSegs = 6;
        std::vector<V3> tp;
        std::vector<uint32_t> tt;
        std::vector<uint8_t> tm, tao, tja, tjb;
        std::vector<float> twa;
        for (int i = 0; i <= kSteps; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSteps);
          const V3 p = pa * ((1.0f - u) * (1.0f - u)) + pm * (2.0f * (1.0f - u) * u) + pb * (u * u);
          const V3 tang = norm3((pm - pa) * (2.0f * (1.0f - u)) + (pb - pm) * (2.0f * u));
          const V3 u1 = norm3(cross3(tang, cut_norm));
          const V3 u2 = norm3(cross3(u1, tang));
          const float r_loc = rad_m * (0.72f + 0.45f * std::sin(u * kPi));
          for (int s = 0; s < kSegs; ++s) {
            const float phi = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
            tp.push_back(p + u1 * (std::cos(phi) * r_loc) + u2 * (std::sin(phi) * r_loc));
            tm.push_back(m_end); tao.push_back(218u);
            tja.push_back(jThorLo); tjb.push_back(jThorUp); twa.push_back(1.0f);
          }
        }
        for (int i = 0; i < kSteps; ++i) {
          for (int s = 0; s < kSegs; ++s) {
            const int ns = (s + 1) % kSegs;
            const uint32_t a = static_cast<uint32_t>(i * kSegs + s);
            const uint32_t b = static_cast<uint32_t>(i * kSegs + ns);
            const uint32_t c = static_cast<uint32_t>((i + 1) * kSegs + s);
            const uint32_t d = static_cast<uint32_t>((i + 1) * kSegs + ns);
            tt.push_back(a); tt.push_back(c); tt.push_back(b);
            tt.push_back(b); tt.push_back(c); tt.push_back(d);
          }
        }
        acc_myo.append_submesh(tp, tt, tm, tao, tja, tjb, twa);
      }
    };
    emit_endocardial_ridges("LeftVentricleCavity",  9, 0.00175f, false);
    emit_endocardial_ridges("RightVentricleCavity", 7, 0.00145f, false);
    emit_endocardial_ridges("RightAtriumCavity",    7, 0.00110f, true);
  }

  // Procedural Complement 1: Chordae Tendineae (TA2:4030) connecting live papillary tips -> valve margins!
  if (opt.include_valves_and_chordae) {
    auto emit_chordae_fan = [&](const char* pap_nm, const char* leaf_nm, int num_cords) {
      auto itp = by_name.find(pap_nm), itl = by_name.find(leaf_nm);
      if (itp == by_name.end() || itl == by_name.end()) return;
      const auto& pap = evals[itp->second];
      const auto& leaf = evals[itl->second];
      if (pap.pts.empty() || leaf.pts.empty()) return;
      // Find papillary tip closest to valve leaflet center
      V3 tip = pap.ctr;
      float best_d = 1e9f;
      for (const auto& p : pap.pts) {
        const float d = len3(p - leaf.ctr);
        if (d < best_d) { best_d = d; tip = p; }
      }
      // Sample distinct leaflet free-margin points closest to papillary muscle
      std::vector<std::pair<float, V3>> cands;
      cands.reserve(leaf.pts.size());
      for (const auto& p : leaf.pts) cands.push_back({len3(p - tip), p});
      std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      std::vector<V3> targets;
      for (const auto& [d, p] : cands) {
        bool far_enough = true;
        for (const auto& prev : targets) if (len3(p - prev) < 0.0040f) { far_enough = false; break; }
        if (far_enough) {
          targets.push_back(p);
          if (static_cast<int>(targets.size()) >= num_cords) break;
        }
      }
      // Guarantee exact `num_cords` topology invariance across all adult morphs (`morph=1`)
      for (size_t k = 0u; static_cast<int>(targets.size()) < num_cords && k < cands.size(); ++k) {
        targets.push_back(cands[k].second);
      }
      for (const auto& dst : targets) {
        const V3 mid = lerp3(tip, dst, 0.52f) + norm3(cross3(dst - tip, V3{0.0f, 1.0f, 0.0f})) * 0.0008f;
        append_tube_polyline(acc_valves, {tip, mid, dst}, 0.00075f, 0.00048f, 6,
                             BoneMaterialKind::CardiacValveLeaflet, 240u, jThorLo, jThorUp, 0.6f);
      }
      ++res.procedural_structures_built;
    };
    emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_AnteriorLeaflet", 5);
    emit_chordae_fan("LV_AnterolateralPapillary", "MitralValve_PosteriorLeaflet", 5);
    emit_chordae_fan("RV_AnteriorPapillary", "TricuspidValve_AnteriorLeaflet", 4);
    emit_chordae_fan("RV_PosteriorPapillary", "TricuspidValve_PosteriorLeaflet", 4);
    emit_chordae_fan("RV_SeptalPapillary", "TricuspidValve_SeptalLeaflet", 4);
  }

  // Procedural Complement 2: Ligamentum Arteriosum (TA2:4183) bridging Aortic Arch <-> Left Pulmonary Artery!
  if (opt.include_great_vessels) {
    auto ita = by_name.find("ThoracicAorta"), itp = by_name.find("LeftPulmonaryArtery");
    if (ita != by_name.end() && itp != by_name.end()) {
      const auto& arch = evals[ita->second].pts;
      const auto& lpa = evals[itp->second].pts;
      V3 best_a{}, best_p{};
      float best_d = 1e9f;
      const size_t sa = std::max<size_t>(1u, arch.size() / 160u);
      const size_t sp = std::max<size_t>(1u, lpa.size() / 120u);
      for (size_t i = 0; i < arch.size(); i += sa) {
        if (arch[i].y < heart_ctr.y + 0.020f) continue;  // aortic arch concavity above pulmonary bifurcation
        for (size_t j = 0; j < lpa.size(); j += sp) {
          const float d = len3(arch[i] - lpa[j]);
          if (d < best_d) { best_d = d; best_a = arch[i]; best_p = lpa[j]; }
        }
      }
      const V3 mid = lerp3(best_a, best_p, 0.5f);
      append_tube_polyline(acc_vessels, {best_a, mid, best_p}, 0.0020f, 0.0022f, 8,
                           BoneMaterialKind::FibrousLigament, 224u, jThorUp, jThorUp, 1.0f);
      ++res.procedural_structures_built;
    }
  }

  // Procedural Complement 3: Fibrous & Serous Pericardial Sac (TA2:3947)
  if (opt.pericardium != PericardiumMode::Off && !heart_outer_pts.empty()) {
    const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : heart_ctr;
    build_pericardial_sac(acc_pericard, heart_outer_pts, heart_ctr, heart_apex, opt.pericardium,
                          opt.enforce_thoracic_clearance ? &bone_hash : nullptr, med_ctr);
    ++res.procedural_structures_built;
  }

  // Procedural Complement 4: Conformal Smooth Cardiac Electrical Conduction System (SA -> AV -> His -> Purkinje!)
  if (opt.include_conduction_system) {
    const V3 ra_ctr = ctr_of("RightAtriumWall", heart_ctr + V3{-0.032f, 0.018f, 0.005f});
    const V3 la_ctr = ctr_of("LeftAtriumWall", heart_ctr + V3{0.006f, 0.024f, -0.024f});
    const V3 svc_ctr = ctr_of("SuperiorVenaCava", ra_ctr + V3{-0.004f, 0.045f, -0.002f});
    const V3 lv_ctr = ctr_of("LeftVentricleCavity", heart_ctr + V3{0.022f, -0.010f, -0.002f});
    const V3 rv_ctr = ctr_of("RightVentricleCavity", heart_ctr + V3{-0.008f, -0.012f, 0.022f});

    // Build endocardial surface cloud for smooth anatomical curve snapping (ZERO protruding straight sticks!)
    std::vector<V3> endo_pts;
    for (const char* cname : {"LeftVentricleCavity", "RightVentricleCavity", "RightAtriumCavity", "LeftAtriumCavity"}) {
      if (auto it = by_name.find(cname); it != by_name.end()) {
        endo_pts.insert(endo_pts.end(), evals[it->second].pts.begin(), evals[it->second].pts.end());
      }
    }
    auto snap_endo = [&](const V3& q, float weight) -> V3 {
      if (endo_pts.empty()) return q;
      V3 best = q;
      float bd = 1e9f;
      for (const auto& ep : endo_pts) {
        const float d = len3(ep - q);
        if (d < bd) { bd = d; best = ep; }
      }
      return (bd < 0.024f) ? lerp3(q, best, weight) : q;
    };
    auto emit_smooth_tract = [&](const std::vector<V3>& ctrl, float r0, float r1, float snap_w) {
      if (ctrl.size() < 2u) return;
      std::vector<V3> smooth;
      constexpr int kSub = 6;
      for (size_t i = 0; i + 1u < ctrl.size(); ++i) {
        const V3 p0 = ctrl[(i > 0u) ? i - 1u : 0u];
        const V3 p1 = ctrl[i];
        const V3 p2 = ctrl[i + 1u];
        const V3 p3 = ctrl[(i + 2u < ctrl.size()) ? i + 2u : ctrl.size() - 1u];
        for (int s = 0; s < kSub; ++s) {
          const float t = static_cast<float>(s) / static_cast<float>(kSub);
          const float t2 = t * t, t3 = t2 * t;
          V3 pt = (p1 * 2.0f + (p2 - p0) * t +
                   (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                   (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
          if (snap_w > 0.01f) pt = snap_endo(pt, snap_w);
          smooth.push_back(pt);
        }
      }
      smooth.push_back((snap_w > 0.01f) ? snap_endo(ctrl.back(), snap_w) : ctrl.back());
      // Gentle 2-pass polyline smoothing so snapped points flow like organic neural fibers
      for (int p = 0; p < 2; ++p) {
        std::vector<V3> nxt = smooth;
        for (size_t i = 1u; i + 1u < smooth.size(); ++i) {
          nxt[i] = smooth[i - 1u] * 0.25f + smooth[i] * 0.50f + smooth[i + 1u] * 0.25f;
        }
        smooth.swap(nxt);
      }
      append_tube_polyline(acc_conduct, smooth, r0, r1, 7, BoneMaterialKind::CardiacConductionFiber,
                           244u, jThorLo, jThorUp, 0.55f);
    };

    const V3 sa_node = snap_endo(lerp3(ra_ctr, svc_ctr, 0.42f) + V3{-0.005f, 0.002f, 0.005f}, 0.75f);
    const V3 av_node = snap_endo(lerp3(tr_val_ctr, ra_ctr, 0.22f) + V3{0.004f, 0.004f, -0.005f}, 0.80f);
    const V3 iv_mid = (lv_ctr + rv_ctr) * 0.5f;
    const V3 his_mid = lerp3(av_node, iv_mid, 0.44f);
    const V3 his_bif = lerp3(his_mid, heart_apex, 0.22f);
    const V3 iv_apex = snap_endo(lerp3(his_bif, heart_apex, 0.66f), 0.72f);

    append_ellipsoid_node(acc_conduct, sa_node, {0.0032f, 0, 0}, {0, 0.0044f, 0}, {0, 0, 0.0028f},
                          BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.4f);
    append_ellipsoid_node(acc_conduct, av_node, {0.0028f, 0, 0}, {0, 0.0036f, 0}, {0, 0, 0.0024f},
                          BoneMaterialKind::CardiacConductionFiber, jThorLo, jThorUp, 0.5f);

    emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{0.003f, 0.003f, 0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
    emit_smooth_tract({sa_node, lerp3(sa_node, av_node, 0.5f) + V3{-0.007f, 0.001f, -0.006f}, av_node}, 0.0010f, 0.0009f, 0.82f);
    emit_smooth_tract({sa_node, lerp3(sa_node, la_ctr, 0.5f) + V3{0.0f, 0.008f, 0.0f}, la_ctr + V3{0.008f, 0.002f, 0.002f}}, 0.0011f, 0.0008f, 0.75f);
    emit_smooth_tract({av_node, his_mid, his_bif}, 0.0015f, 0.0013f, 0.45f);
    emit_smooth_tract({his_bif, lerp3(his_bif, rv_ctr, 0.45f) + V3{-0.004f, -0.010f, 0.004f},
                       lerp3(iv_apex, rv_ctr, 0.34f), rv_ctr + V3{-0.012f, -0.002f, 0.008f},
                       rv_ctr + V3{-0.014f, 0.016f, 0.002f}}, 0.0012f, 0.0007f, 0.85f);
    emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.010f, -0.008f, 0.003f},
                       iv_apex + V3{0.004f, 0.002f, 0.002f}, lv_ctr + V3{0.016f, -0.003f, 0.000f},
                       lv_ctr + V3{0.018f, 0.018f, -0.002f}}, 0.0013f, 0.0007f, 0.85f);
    emit_smooth_tract({his_bif, lerp3(his_bif, lv_ctr, 0.45f) + V3{0.009f, -0.012f, -0.009f},
                       iv_apex + V3{0.003f, -0.002f, -0.006f}, lv_ctr + V3{0.014f, 0.010f, -0.010f}}, 0.0012f, 0.0007f, 0.85f);
    res.procedural_structures_built += 5u;
  }

  // Push non-empty assembled organ meshes onto `skel`
  for (MeshAccum* acc : {&acc_myo, &acc_valves, &acc_coronary, &acc_vessels, &acc_pericard, &acc_conduct}) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;

  if (opt.emit_audit_warnings) {
    (void)audit_cardiac_thoracic_clearance(skel, 1.0f, true);
  }
  return res;
}

OrganThoracicClearanceReport audit_cardiac_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  bh.build(skel);
  if (bh.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 0.35f, 0.03f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  for (const auto& pt : skel.parts) {
    if (!is_cardiac_organ_part(pt.name)) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      ++rep.total_organ_verts;
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{};
      float bd = 0.0f;
      if (bh.nearest(p, 0.025f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_great_v = (pt.name == "Organ_GreatVessels");
        const V3 ref_dir = is_great_v ? bs.norm : norm3(med_ctr - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, sd * 1000.0f);
        }
        // Only count true cortical bone piercing where organ vertex crosses past the bone cortex!
        if (sd < -tol_m && bd < 0.012f) {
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
                 "[bs_organ_validator] WARNING: %zu cardiac/vessel vertices penetrate thoracic bone "
                 "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

CardiacTopologyAndCtrReport audit_cardiac_topology_and_ctr(
    const ProceduralSkeleton& skel,
    const BodyGenome& /*genome*/) {
  CardiacTopologyAndCtrReport rep{};
  const ThoraxFrame tf = measure_live_thorax(skel);
  const ProceduralBoneMesh* myo = nullptr;
  const ProceduralBoneMesh* valves = nullptr;
  const ProceduralBoneMesh* vessels = nullptr;
  const ProceduralBoneMesh* cor = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_HeartMyocardium") myo = &pt;
    else if (pt.name == "Organ_HeartValves") valves = &pt;
    else if (pt.name == "Organ_GreatVessels") vessels = &pt;
    else if (pt.name == "Organ_CoronaryVessels") cor = &pt;
  }
  if (!myo || myo->positions.empty()) return rep;

  rep.valid = true;
  float h_xmin = 1e9f, h_xmax = -1e9f;
  V3 h_sum{}, h_apex{};
  float best_ap = -1e9f;
  const size_t nm = myo->positions.size() / 3u;
  for (size_t i = 0; i < nm; ++i) {
    const V3 p{myo->positions[i * 3u], myo->positions[i * 3u + 1u], myo->positions[i * 3u + 2u]};
    h_xmin = std::min(h_xmin, p.x);
    h_xmax = std::max(h_xmax, p.x);
    h_sum = h_sum + p;
    const float sc = p.x * 0.72f - p.y * 0.75f + p.z * 0.55f;
    if (sc > best_ap) { best_ap = sc; h_apex = p; }
  }
  const V3 hc = h_sum * (1.0f / static_cast<float>(nm));
  rep.heart_centroid_m = {hc.x, hc.y, hc.z};
  rep.heart_apex_m = {h_apex.x, h_apex.y, h_apex.z};
  rep.heart_width_mm = (h_xmax - h_xmin) * 1000.0f;
  rep.inner_thorax_width_mm = tf.inner_width_m * 1000.0f;
  rep.cardiothoracic_ratio = rep.heart_width_mm / std::max(120.0f, rep.inner_thorax_width_mm);
  const float mid_x = tf.valid ? tf.sternum_ctr.x : 0.0f;
  rep.left_shift_fraction = std::clamp((h_xmax - mid_x) / std::max(0.04f, h_xmax - h_xmin), 0.0f, 1.0f);

  // Measure great-vessel-to-myocardium/valve minimum junction gaps (continuity check!)
  auto min_dist_mesh = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b, int filter_mat_a) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 400u), sb = std::max<size_t>(1u, nb / 400u);
    float best = 1e9f;
    for (size_t i = 0; i < na; i += sa) {
      if (filter_mat_a >= 0 && i < a->vertex_material.size() &&
          static_cast<int>(a->vertex_material[i]) != filter_mat_a) {
        continue;
      }
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nb; j += sb) {
        const V3 pb{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]};
        best = std::min(best, len3(pa - pb));
      }
    }
    return best * 1000.0f;
  };
  if (vessels && valves) {
    rep.aorta_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::SystemicArtery));
    rep.pulmonary_to_valve_gap_mm = min_dist_mesh(vessels, valves, static_cast<int>(BoneMaterialKind::PulmonaryArtery));
  }
  if (vessels) {
    rep.svc_to_ra_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicVein));
    rep.pulmonary_vein_to_la_gap_mm = min_dist_mesh(vessels, myo, static_cast<int>(BoneMaterialKind::SystemicArtery));
  }

  // Measure exact 95th-percentile coronary-to-myocardium distance using a full-resolution 6 mm spatial hash!
  if (cor && !cor->positions.empty()) {
    BoneSpatialHash epi_hash;
    epi_hash.cell = 0.006f;
    for (size_t j = 0; j < nm; ++j) {
      const V3 pm{myo->positions[j * 3u], myo->positions[j * 3u + 1u], myo->positions[j * 3u + 2u]};
      const V3 nn = (myo->normals.size() == nm * 3u)
                        ? V3{myo->normals[j * 3u], myo->normals[j * 3u + 1u], myo->normals[j * 3u + 2u]}
                        : V3{0, 1, 0};
      const uint32_t id = static_cast<uint32_t>(epi_hash.samples.size());
      epi_hash.samples.push_back({pm, nn, 0u});
      epi_hash.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(pm.x / epi_hash.cell)),
          static_cast<int>(std::floor(pm.y / epi_hash.cell)),
          static_cast<int>(std::floor(pm.z / epi_hash.cell)))].push_back(id);
    }
    const size_t nc = cor->positions.size() / 3u;
    const size_t sc = std::max<size_t>(1u, nc / 600u);
    std::vector<float> gaps;
    gaps.reserve(650u);
    for (size_t i = 0; i < nc; i += sc) {
      const V3 pc{cor->positions[i * 3u], cor->positions[i * 3u + 1u], cor->positions[i * 3u + 2u]};
      BoneSpatialHash::Sample es{};
      float d = 0.025f;
      (void)epi_hash.nearest(pc, 0.025f, es, d);
      gaps.push_back(d * 1000.0f);
    }
    if (!gaps.empty()) {
      std::sort(gaps.begin(), gaps.end());
      rep.coronary_p95_epicardial_gap_mm = gaps[(gaps.size() * 95u) / 100u];
    }
  }
  return rep;
}


}  // namespace bs::anatomy
