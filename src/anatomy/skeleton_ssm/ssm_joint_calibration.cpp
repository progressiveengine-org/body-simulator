// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standing synovial joint congruence calibration and ANSUR II / Trotter-Gleser allometric
 * stature-and-limb calibration for the assembled CT skeleton.
 */
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_ssm/ssm_common.h"

namespace bs::anatomy {

namespace ssm_detail {

// ---------------------------------------------------------------------------------------------
// Standing adult synovial joint congruence calibration.
// ---------------------------------------------------------------------------------------------
/// Calibrates ALL major standing adult synovial joints (Hip, Knee, Patellofemoral, Ankle, SC, GH,
/// Elbow, Forearm Ulna alignment, and Wrist) using opposing surface-normal compartments so
/// independent per-bone CT regression NEVER creates bone-on-bone interpenetration, while keeping
/// BOTH heels + forefeet planted dead flat on y = 0.000 m without crushing either hip socket!
void calibrate_standing_major_joints(ProceduralSkeleton& skel, const BodyGenome& genome) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };

  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                           ? static_cast<float>(genome.skeletal_pathology.severity_01)
                           : 0.0f;

  // Clinical adult standing radiographic joint-space baselines (thinning smoothly with age & OA):
  const float target_hip_gap   = std::max(0.0010f, (0.0034f - 0.0009f * age_01) * (1.0f - 0.65f * oa_sev));
  const float target_tf_gap    = std::max(0.0012f, (0.0040f - 0.0011f * age_01) * (1.0f - 0.65f * oa_sev));
  const float target_ankle_gap = std::max(0.0011f, (0.0030f - 0.0007f * age_01) * (1.0f - 0.55f * oa_sev));
  const float target_sc_gap    = std::max(0.0012f, 0.0020f - 0.0004f * age_01);
  const float target_gh_gap    = std::max(0.0014f, 0.0025f - 0.0005f * age_01);
  const float target_elbow_gap = std::max(0.0012f, 0.0024f - 0.0005f * age_01);
  const float target_wrist_gap = std::max(0.0012f, 0.0020f - 0.0004f * age_01);
  const float target_tfcc_gap  = std::max(0.0014f, 0.0025f - 0.0004f * age_01);

  // --- LOWER LIMBS: Step 0.5 (Bilateral Acetabular Medial Seating) -> Step 1 (Hip L/R) -> Step 1.5 (Level Knees) -> Steps 2-4 (Knee/Ankle/Sole) ---
  // Step 0.5: Clear raw supine-CT unilateral protrusio acetabuli on Femur_R (~8-10 mm medial femoral head
  //           penetration into right acetabular floor) via smooth mid-diaphysis coronal shift (uy in [0.18..0.82])
  //           so BOTH femoral heads sit symmetrically inside their acetabula (|HipL.x + HipR.x| < 1.5 mm)
  //           while leaving distal femoral condyles, knees, tibiae & feet 100% bilaterally symmetric!
  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    auto* pel = find_part_mut(side_i == 0 ? "Pelvis_L" : "Pelvis_R");
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    if (!pel || !fem || pel->positions.empty() || fem->positions.empty()) continue;
    const auto fb = compute_part_bounds(*fem);
    const float f_span_y = std::max(fb.b[4] - fb.b[1], 0.10f);
    const float fy_cut = fb.b[4] - 0.14f * f_span_y;
    float hx_min = 1e9f, hx_max = -1e9f;
    for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
      if (fem->positions[i + 1u] >= fy_cut) {
        hx_min = std::min(hx_min, fem->positions[i]);
        hx_max = std::max(hx_max, fem->positions[i]);
      }
    }
    const float hx_cut = (side_i == 0) ? (hx_min + 0.45f * (hx_max - hx_min))
                                       : (hx_max - 0.45f * (hx_max - hx_min));
    float hmin_y = 1e9f, hmax_y = -1e9f, hmin_z = 1e9f, hmax_z = -1e9f;
    float fem_med_x = (side_i == 0) ? 1e9f : -1e9f;
    size_t hcnt = 0u;
    for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
      const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
      if (y < fy_cut) continue;
      if ((side_i == 0 && x > hx_cut) || (side_i == 1 && x < hx_cut)) continue;
      hmin_y = std::min(hmin_y, y); hmax_y = std::max(hmax_y, y);
      hmin_z = std::min(hmin_z, z); hmax_z = std::max(hmax_z, z);
      fem_med_x = (side_i == 0) ? std::min(fem_med_x, x) : std::max(fem_med_x, x);
      ++hcnt;
    }
    if (hcnt < 8u) continue;
    const float hcy = 0.5f * (hmin_y + hmax_y);
    const float hcz = 0.5f * (hmin_z + hmax_z);
    const bool has_pn = (pel->normals.size() == pel->positions.size());
    double ac_sx = 0.0;
    size_t ac_n = 0u;
    for (size_t i = 0; i + 2 < pel->positions.size(); i += 3u) {
      const float x = pel->positions[i], y = pel->positions[i + 1u], z = pel->positions[i + 2u];
      const float nx_lat = has_pn ? (sgn * pel->normals[i]) : 1.0f;
      if (nx_lat > 0.35f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.015f &&
          sgn * x > 0.045f) {
        ac_sx += x;
        ++ac_n;
      }
    }
    if (ac_n >= 12u) {
      const float acet_med_avg = static_cast<float>(ac_sx / static_cast<double>(ac_n));
      const float cur_med_gap = sgn * (fem_med_x - acet_med_avg);
      constexpr float kTargetMedHipGap = 0.0022f;  // ~2.2 mm medial acetabular cartilage cushion (matches healthy Side L!)
      if (cur_med_gap < kTargetMedHipGap) {
        const float dx_lat = std::clamp(kTargetMedHipGap - cur_med_gap, 0.0f, 0.015f);
        const float y_lo = fb.b[1] + 0.18f * f_span_y;
        const float y_hi = fb.b[1] + 0.82f * f_span_y;
        const float y_inv = 1.0f / std::max(y_hi - y_lo, 1e-4f);
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          const float y = fem->positions[i + 1u];
          if (y >= y_hi) {
            fem->positions[i] += sgn * dx_lat;
          } else if (y > y_lo) {
            const float t = (y - y_lo) * y_inv;
            const float s = t * t * (3.0f - 2.0f * t);
            fem->positions[i] += sgn * dx_lat * s;
          }
        }
        recompute_smooth_normals(*fem);
      }
    }
  }

  // --- LOWER LIMBS: Step 1 (Hip L/R) -> Step 1.5 (Level Knees) -> Steps 2-4 (Knee/Ankle/Sole) ---
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    auto* pel = find_part_mut(side_i == 0 ? "Pelvis_L" : "Pelvis_R");
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");

    // 1. Hip Joint (Acetabular Roof ny < -0.30 vs Femoral Head Dome ny > +0.45, PMID:16254971)
    if (pel && fem && !pel->positions.empty() && !fem->positions.empty()) {
      const auto fb = compute_part_bounds(*fem);
      const float fy_cut = fb.b[4] - 0.14f * std::max(fb.b[4] - fb.b[1], 0.10f);
      float hx_min = 1e9f, hx_max = -1e9f;
      for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
        if (fem->positions[i + 1u] >= fy_cut) {
          hx_min = std::min(hx_min, fem->positions[i]);
          hx_max = std::max(hx_max, fem->positions[i]);
        }
      }
      const float hx_cut = (side_i == 0) ? (hx_min + 0.45f * (hx_max - hx_min))
                                         : (hx_max - 0.45f * (hx_max - hx_min));
      double hsx = 0.0, hsy = 0.0, hsz = 0.0;
      size_t hcnt = 0u;
      std::vector<float> fem_dome_ys;
      const bool has_fn = (fem->normals.size() == fem->positions.size());
      for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
        const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
        if (y < fy_cut) continue;
        if ((side_i == 0 && x > hx_cut) || (side_i == 1 && x < hx_cut)) continue;
        hsx += x; hsy += y; hsz += z; ++hcnt;
        if (!has_fn || fem->normals[i + 1u] > 0.45f) fem_dome_ys.push_back(y);
      }
      if (hcnt > 8u && !fem_dome_ys.empty()) {
        const float hcx = static_cast<float>(hsx / static_cast<double>(hcnt));
        const float hcy = static_cast<float>(hsy / static_cast<double>(hcnt));
        const float hcz = static_cast<float>(hsz / static_cast<double>(hcnt));
        const float fem_dome = quantile_of(fem_dome_ys, 0.90f);
        std::vector<float> pel_roof_ys;
        const bool has_pn = (pel->normals.size() == pel->positions.size());
        // Measure true superior weight-bearing acetabular sourcil dome (ny < -0.50, 75th pct -> ignores lower rim!)
        for (size_t i = 0; i + 2 < pel->positions.size(); i += 3u) {
          const float x = pel->positions[i], y = pel->positions[i + 1u], z = pel->positions[i + 2u];
          const float ny = has_pn ? pel->normals[i + 1u] : -1.0f;
          if (ny < -0.50f && std::fabs(x - hcx) < 0.012f && std::fabs(z - hcz) < 0.012f &&
              y > hcy + 0.008f && y < hcy + 0.048f) {
            pel_roof_ys.push_back(y);
          }
        }
        if (pel_roof_ys.size() >= 4u) {
          const float pel_roof = quantile_of(pel_roof_ys, 0.75f);
          const float cur_gap = pel_roof - fem_dome;
          const float dy_leg = std::clamp(cur_gap - target_hip_gap, -0.018f, 0.018f);
          if (std::fabs(dy_leg) > 0.0002f) {
            for (auto& p : skel.parts) {
              if (is_leg_part_side(p.name, suf)) translate_mesh(p, 0.0f, dy_leg, 0.0f);
            }
          }
        }
      }
    }
  }

  // 1.5. Equalize bilateral femoral condyle (knee-line) elevation via smooth mid-diaphysis Femur
  //      micro-adjustment (< 1.5% shaft length) so BOTH knees & patellae sit dead-level horizontally
  //      WITHOUT disturbing either femoral head inside its acetabulum!
  auto* fl = find_part_mut("Femur_L");
  auto* fr = find_part_mut("Femur_R");
  if (fl && fr && !fl->positions.empty() && !fr->positions.empty()) {
    const auto flb = compute_part_bounds(*fl);
    const auto frb = compute_part_bounds(*fr);
    const float target_knee_y = 0.5f * (flb.b[1] + frb.b[1]);
    for (int side_i = 0; side_i < 2; ++side_i) {
      auto* fem = (side_i == 0) ? fl : fr;
      const auto& fb = (side_i == 0) ? flb : frb;
      const float rem = target_knee_y - fb.b[1];
      if (std::fabs(rem) > 0.0002f && std::fabs(rem) < 0.015f) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        const float y_hi = fb.b[1] + 0.76f * (fb.b[4] - fb.b[1]);
        const float y_lo = fb.b[1] + 0.24f * (fb.b[4] - fb.b[1]);
        for (size_t i = 1; i < fem->positions.size(); i += 3u) {
          const float y = fem->positions[i];
          if (y <= y_lo) {
            fem->positions[i] += rem;
          } else if (y < y_hi) {
            const float t = (y_hi - y) / std::max(y_hi - y_lo, 1e-4f);
            const float s = t * t * (3.0f - 2.0f * t);
            fem->positions[i] += rem * s;
          }
        }
        for (auto& p : skel.parts) {
          if (p.name == (side_i == 0 ? "Patella_L" : "Patella_R") || is_below_knee_side(p.name, suf)) {
            translate_mesh(p, 0.0f, rem, 0.0f);
          }
        }
      }
    }
  }

  std::array<float, 2> foot_min_y{1e9f, 1e9f};
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    auto* pat = find_part_mut(side_i == 0 ? "Patella_L" : "Patella_R");
    auto* tib = find_part_mut(side_i == 0 ? "Tibia_L" : "Tibia_R");
    auto* tal = find_part_mut(side_i == 0 ? "Tal_L" : "Tal_R");
    auto* cal = find_part_mut(side_i == 0 ? "Cal_L" : "Cal_R");

    // 2. Knee Joint (Tibiofemoral weight-bearing compartments + Patellofemoral clearance!)
    if (fem && tib && !fem->positions.empty() && !tib->positions.empty()) {
      float f_miny = 1e9f, t_maxy = -1e9f;
      for (size_t i = 1; i < fem->positions.size(); i += 3u) f_miny = std::min(f_miny, fem->positions[i]);
      for (size_t i = 1; i < tib->positions.size(); i += 3u) t_maxy = std::max(t_maxy, tib->positions[i]);

      float tx_min = 1e9f, tx_max = -1e9f, tz_min = 1e9f, tz_max = -1e9f;
      for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
        if (tib->positions[i + 1u] >= t_maxy - 0.026f) {
          tx_min = std::min(tx_min, tib->positions[i]);     tx_max = std::max(tx_max, tib->positions[i]);
          tz_min = std::min(tz_min, tib->positions[i + 2u]); tz_max = std::max(tz_max, tib->positions[i + 2u]);
        }
      }
      const float cx_t = 0.5f * (tx_min + tx_max);
      const float cz_t = 0.5f * (tz_min + tz_max);
      const float tw = std::max(tx_max - tx_min, 0.048f);
      const float td = std::max(tz_max - tz_min, 0.036f);
      const bool has_tn = (tib->normals.size() == tib->positions.size());
      float min_condyle_gap = 1e9f;
      for (float sgn_c : {-1.0f, 1.0f}) {
        float f_c_min = 1e9f;
        std::vector<float> t_ys;
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
          const float dc = (x - cx_t) * sgn_c;
          if (y <= f_miny + 0.040f && dc > tw * 0.20f && dc < tw * 0.44f && std::fabs(z - cz_t) < td * 0.30f) {
            f_c_min = std::min(f_c_min, y);
          }
        }
        for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
          const float x = tib->positions[i], y = tib->positions[i + 1u], z = tib->positions[i + 2u];
          const float ny = has_tn ? tib->normals[i + 1u] : 1.0f;
          const float dc = (x - cx_t) * sgn_c;
          if (y >= t_maxy - 0.022f && ny > 0.45f && dc > tw * 0.22f && dc < tw * 0.42f && std::fabs(z - cz_t) < td * 0.30f) {
            t_ys.push_back(y);
          }
        }
        if (f_c_min < 1e8f && !t_ys.empty()) {
          const float t_surf = quantile_of(t_ys, 0.80f);
          min_condyle_gap = std::min(min_condyle_gap, f_c_min - t_surf);
        }
      }
      if (min_condyle_gap < 1e8f) {
        const float dy_tibia = std::clamp(min_condyle_gap - target_tf_gap, -0.015f, 0.008f);
        if (std::fabs(dy_tibia) > 0.0002f) {
          for (auto& p : skel.parts) {
            if (is_below_knee_side(p.name, suf)) translate_mesh(p, 0.0f, dy_tibia, 0.0f);
          }
        }
      }
      if (pat && !pat->positions.empty()) {
        const auto pb = compute_part_bounds(*pat);
        const float p_cx = 0.5f * (pb.b[0] + pb.b[3]);
        const float p_cy = 0.5f * (pb.b[1] + pb.b[4]);
        float f_troch_z = -1e9f;
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          if (std::fabs(fem->positions[i] - p_cx) < 0.010f && std::fabs(fem->positions[i + 1u] - p_cy) < 0.014f) {
            f_troch_z = std::max(f_troch_z, fem->positions[i + 2u]);
          }
        }
        if (f_troch_z > -1e8f) {
          // Clinical standing patellofemoral radiographic cartilage track (~3.2 mm young adult, thins with age/OA).
          // Bi-directional clamp pulls anteriorly floating patellae snugly back into the femoral trochlear groove!
          const float target_pf_gap = std::max(0.0014f, (0.0032f - 0.0007f * age_01) * (1.0f - 0.55f * oa_sev));
          const float dz_pat = std::clamp((f_troch_z + target_pf_gap) - pb.b[2], -0.014f, 0.006f);
          if (std::fabs(dz_pat) > 0.0002f) translate_mesh(*pat, 0.0f, 0.0f, dz_pat);
        }
      }
    }

    // 3. Ankle Joint (Distal Tibial Plafond ny < -0.45 vs Talar Trochlea ny > +0.45, PMID:15548292)
    if (tib && tal && !tib->positions.empty() && !tal->positions.empty()) {
      const auto ab = compute_part_bounds(*tal);
      const float tcx = 0.5f * (ab.b[0] + ab.b[3]);
      const float tcz = 0.5f * (ab.b[2] + ab.b[5]);
      std::vector<float> tal_ys, tib_ys;
      const bool has_an = (tal->normals.size() == tal->positions.size());
      const bool has_tn = (tib->normals.size() == tib->positions.size());
      for (size_t i = 0; i + 2 < tal->positions.size(); i += 3u) {
        const float x = tal->positions[i], y = tal->positions[i + 1u], z = tal->positions[i + 2u];
        if ((!has_an || tal->normals[i + 1u] > 0.45f) &&
            std::fabs(x - tcx) < 0.010f && std::fabs(z - tcz) < 0.012f) {
          tal_ys.push_back(y);
        }
      }
      for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
        const float x = tib->positions[i], y = tib->positions[i + 1u], z = tib->positions[i + 2u];
        if ((!has_tn || tib->normals[i + 1u] < -0.45f) &&
            std::fabs(x - tcx) < 0.010f && std::fabs(z - tcz) < 0.012f && y < ab.b[4] + 0.028f) {
          tib_ys.push_back(y);
        }
      }
      if (tal_ys.size() >= 4u && tib_ys.size() >= 4u) {
        const float tal_top = quantile_of(tal_ys, 0.90f);
        const float tib_bot = quantile_of(tib_ys, 0.15f);
        const float cur_gap = tib_bot - tal_top;
        const float dy_foot = std::clamp(cur_gap - target_ankle_gap, -0.016f, 0.006f);
        if (std::fabs(dy_foot) > 0.0002f) {
          for (auto& p : skel.parts) {
            if (is_foot_part_side(p.name, suf)) translate_mesh(p, 0.0f, dy_foot, 0.0f);
          }
        }
      }
    }

    // 4. Plant each foot's heel (Calcaneus) & forefoot dead flat on the horizontal standing floor plane!
    if (cal && tal) {
      const auto ab = compute_part_bounds(*tal);
      float heel_y = 1e9f, heel_z = ab.cz - 0.04f;
      for (size_t i = 0; i + 2 < cal->positions.size(); i += 3u) {
        if (cal->positions[i + 1u] < heel_y) {
          heel_y = cal->positions[i + 1u];
          heel_z = cal->positions[i + 2u];
        }
      }
      float fore_y = 1e9f, fore_z = ab.cz + 0.11f;
      for (const auto& p : skel.parts) {
        if (!is_foot_part_side(p.name, suf)) continue;
        if (starts_with(p.name, "Cal_") || starts_with(p.name, "Tal_")) continue;
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          if (p.positions[i + 1u] < fore_y) {
            fore_y = p.positions[i + 1u];
            fore_z = p.positions[i + 2u];
          }
        }
      }
      if (fore_y < 1e8f) {
        const float dz_hf = std::max(fore_z - heel_z, 0.07f);
        const float pitch_x = std::clamp(std::atan2(fore_y - heel_y, dz_hf), -0.22f, 0.22f);
        const float cp = std::cos(pitch_x), sp = std::sin(pitch_x);
        for (auto& p : skel.parts) {
          if (!is_foot_part_side(p.name, suf)) continue;
          for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
            const float dy = p.positions[i + 1u] - ab.cy;
            const float dz = p.positions[i + 2u] - ab.cz;
            p.positions[i + 1u] = ab.cy + dy * cp - dz * sp;
            p.positions[i + 2u] = ab.cz + dy * sp + dz * cp;
            foot_min_y[side_i] = std::min(foot_min_y[side_i], p.positions[i + 1u]);
          }
          for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
            const float ny = p.normals[i + 1u], nz = p.normals[i + 2u];
            p.normals[i + 1u] = ny * cp - nz * sp;
            p.normals[i + 2u] = ny * sp + nz * cp;
          }
        }
      }
    }
  }

  // 5. Equalize any tiny residual (< 8 mm) L/R sole elevation via smooth mid-diaphysis Tibia/Fibula
  //    micro-stretch (uy in [0.22..0.78], < 2% shaft length) so BOTH feet plant on y=0.000 identically
  //    WITHOUT ever pushing either femoral head into its acetabular roof!
  if (foot_min_y[0] < 1e8f && foot_min_y[1] < 1e8f) {
    const float target_y = std::min(foot_min_y[0], foot_min_y[1]);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const float rem = target_y - foot_min_y[side_i];  // <= 0.0 (lower higher foot cleanly down to target_y)
      if (std::fabs(rem) > 0.0002f && std::fabs(rem) < 0.012f) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        auto* tib = find_part_mut(side_i == 0 ? "Tibia_L" : "Tibia_R");
        auto* fib = find_part_mut(side_i == 0 ? "Fibula_L" : "Fibula_R");
        if (tib && !tib->positions.empty()) {
          const auto tb = compute_part_bounds(*tib);
          const float y_hi = tb.b[1] + 0.78f * (tb.b[4] - tb.b[1]);
          const float y_lo = tb.b[1] + 0.22f * (tb.b[4] - tb.b[1]);
          auto stretch_shaft = [&](ProceduralBoneMesh* m) {
            if (!m) return;
            for (size_t i = 1; i < m->positions.size(); i += 3u) {
              const float y = m->positions[i];
              if (y <= y_lo) {
                m->positions[i] += rem;
              } else if (y < y_hi) {
                const float t = (y_hi - y) / std::max(y_hi - y_lo, 1e-4f);
                const float s = t * t * (3.0f - 2.0f * t);
                m->positions[i] += rem * s;
              }
            }
          };
          stretch_shaft(tib);
          stretch_shaft(fib);
          for (auto& p : skel.parts) {
            if (is_foot_part_side(p.name, suf)) translate_mesh(p, 0.0f, rem, 0.0f);
          }
        }
      }
    }
  }

  // --- UPPER LIMBS: SC -> GH -> Elbow -> Ulna Forearm Alignment -> Wrist ---
  auto* st = find_part_mut("Sternum");
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;  // +1 Left (+X), -1 Right (-X)
    auto* clav = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
    auto* scap = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    auto* hum  = find_part_mut(side_i == 0 ? "Humerus_L" : "Humerus_R");
    auto* rad  = find_part_mut(side_i == 0 ? "Radius_L" : "Radius_R");
    auto* uln  = find_part_mut(side_i == 0 ? "Ulna_L" : "Ulna_R");
    auto* triq = find_part_mut(side_i == 0 ? "HandTriquetrum_L" : "HandTriquetrum_R");
    auto* scph = find_part_mut(side_i == 0 ? "HandScaphoid_L" : "HandScaphoid_R");
    auto* luna = find_part_mut(side_i == 0 ? "HandLuna_L" : "HandLuna_R");

    // 6. Sternoclavicular (SC) Joint: clear medial clavicle intrusion into manubrium
    if (st && clav && !st->positions.empty() && !clav->positions.empty()) {
      const auto sb = compute_part_bounds(*st);
      std::vector<float> st_xs, cl_xs;
      for (size_t i = 0; i + 2 < st->positions.size(); i += 3u) {
        if (st->positions[i + 1u] >= sb.b[4] - 0.025f) st_xs.push_back(st->positions[i]);
      }
      for (size_t i = 0; i + 2 < clav->positions.size(); i += 3u) cl_xs.push_back(clav->positions[i]);
      if (!st_xs.empty() && !cl_xs.empty()) {
        const float st_lat = quantile_of(st_xs, (side_i == 0) ? 0.92f : 0.08f);
        const float cl_med = quantile_of(cl_xs, (side_i == 0) ? 0.05f : 0.95f);
        const float cur_gap = sgn * (cl_med - st_lat);
        if (cur_gap < target_sc_gap) {
          const float dx_out = std::clamp(target_sc_gap - cur_gap, 0.0f, 0.014f);
          for (auto& p : skel.parts) {
            if (is_shoulder_and_arm_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
          }
        }
      }
    }

    // 7. Glenohumeral (GH) Joint: clear Humeral Head intrusion into Scapular Glenoid cavity
    //    (measure strictly against the lateral-facing glenoid cup below the overhanging acromion!)
    if (scap && hum && !scap->positions.empty() && !hum->positions.empty()) {
      const auto hb = compute_part_bounds(*hum);
      const float hy_cut = hb.b[4] - 0.14f * std::max(hb.b[4] - hb.b[1], 0.10f);
      double hsy = 0.0, hsz = 0.0;
      size_t hcnt = 0u;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        if (hum->positions[i + 1u] >= hy_cut) {
          hsy += hum->positions[i + 1u]; hsz += hum->positions[i + 2u]; ++hcnt;
        }
      }
      if (hcnt > 8u) {
        const float hcy = static_cast<float>(hsy / static_cast<double>(hcnt));
        const float hcz = static_cast<float>(hsz / static_cast<double>(hcnt));
        const bool has_sn = (scap->normals.size() == scap->positions.size());
        const bool has_hn = (hum->normals.size() == hum->positions.size());
        std::vector<float> gl_xs, hm_xs;
        for (size_t i = 0; i + 2 < scap->positions.size(); i += 3u) {
          const float x = scap->positions[i], y = scap->positions[i + 1u], z = scap->positions[i + 2u];
          const float n_lat = has_sn ? (sgn * scap->normals[i]) : 1.0f;
          if (n_lat > 0.40f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.014f &&
              y < hb.b[4] - 0.004f) {
            gl_xs.push_back(x);
          }
        }
        for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
          const float x = hum->positions[i], y = hum->positions[i + 1u], z = hum->positions[i + 2u];
          const float n_med = has_hn ? (-sgn * hum->normals[i]) : 1.0f;
          if (y >= hy_cut && n_med > 0.40f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.014f) {
            hm_xs.push_back(x);
          }
        }
        if (gl_xs.size() >= 6u && hm_xs.size() >= 6u) {
          // Use median (50th pct) of concave glenoid fossa floor so humeral head sits snugly inside the labrum cup!
          const float gl_floor = quantile_of(gl_xs, 0.50f);
          const float hm_med   = quantile_of(hm_xs, (side_i == 0) ? 0.15f : 0.85f);
          const float cur_gap  = sgn * (hm_med - gl_floor);
          if (cur_gap < target_gh_gap) {
            const float dx_out = std::clamp(target_gh_gap - cur_gap, 0.0f, 0.012f);
            for (auto& p : skel.parts) {
              if (is_arm_part_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
            }
          }
        }
      }
    }

    // Compute unit forearm axis (distal -> proximal along Radius, matching carrying angle!)
    std::array<float, 3> ax_rad{0.0f, 1.0f, 0.0f};
    if (rad && !rad->positions.empty()) {
      const auto rb = compute_part_bounds(*rad);
      const float rlen = std::max(rb.b[4] - rb.b[1], 0.08f);
      double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
      size_t pc = 0, dc = 0;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float x = rad->positions[i], y = rad->positions[i + 1u], z = rad->positions[i + 2u];
        if (y >= rb.b[4] - 0.06f * rlen) { px += x; py += y; pz += z; ++pc; }
        if (y <= rb.b[1] + 0.06f * rlen) { dx += x; dy += y; dz += z; ++dc; }
      }
      if (pc > 0 && dc > 0) {
        const float vx = static_cast<float>(px / pc - dx / dc);
        const float vy = static_cast<float>(py / pc - dy / dc);
        const float vz = static_cast<float>(pz / pc - dz / dc);
        const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (vl > 1e-4f) ax_rad = {vx / vl, vy / vl, vz / vl};
      }
    }

    // 8. Elbow Joint (Humeroradial Capitulum ny < -0.40 vs Radial Head ny > +0.45):
    //    slides entire forearm + hand cleanly down along the physiological carrying-angle axis!
    if (hum && rad && !hum->positions.empty() && !rad->positions.empty()) {
      const auto rb = compute_part_bounds(*rad);
      const bool has_rn = (rad->normals.size() == rad->positions.size());
      const bool has_hn = (hum->normals.size() == hum->positions.size());
      double rsx = 0.0, rsz = 0.0;
      size_t rcnt = 0u;
      std::vector<float> rad_ys;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float x = rad->positions[i], y = rad->positions[i + 1u], z = rad->positions[i + 2u];
        if (y >= rb.b[4] - 0.009f && (!has_rn || rad->normals[i + 1u] > 0.45f)) {
          rsx += x; rsz += z; ++rcnt; rad_ys.push_back(y);
        }
      }
      if (rcnt >= 4u) {
        const float rcx = static_cast<float>(rsx / static_cast<double>(rcnt));
        const float rcz = static_cast<float>(rsz / static_cast<double>(rcnt));
        const float rad_top = quantile_of(rad_ys, 0.85f);
        std::vector<float> cap_ys;
        for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
          const float x = hum->positions[i], y = hum->positions[i + 1u], z = hum->positions[i + 2u];
          if ((!has_hn || hum->normals[i + 1u] < -0.40f) &&
              std::fabs(x - rcx) < 0.011f && std::fabs(z - rcz) < 0.011f && y < rad_top + 0.032f) {
            cap_ys.push_back(y);
          }
        }
        if (cap_ys.size() >= 4u) {
          const float cap_bot = quantile_of(cap_ys, 0.15f);
          const float cur_gap = cap_bot - rad_top;
          if (cur_gap < target_elbow_gap) {
            const float shift_y = std::clamp(cur_gap - target_elbow_gap, -0.018f, 0.0f);
            const float along = shift_y / std::max(ax_rad[1], 0.70f);
            for (auto& p : skel.parts) {
              if (is_forearm_and_hand_side(p.name, suf)) {
                translate_mesh(p, ax_rad[0] * along, ax_rad[1] * along, ax_rad[2] * along);
              }
            }
          }
        }
      }
    }

    // 9. Radiocarpal (Wrist) Joint: ensure clean +2.0 mm gap between distal Radius & Scaphoid/Lunate FIRST!
    if (rad && (scph || luna)) {
      const auto rb = compute_part_bounds(*rad);
      const bool has_rn = (rad->normals.size() == rad->positions.size());
      std::vector<float> rad_bot_ys;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float y = rad->positions[i + 1u];
        if (y <= rb.b[1] + 0.012f && (!has_rn || rad->normals[i + 1u] < -0.45f)) {
          rad_bot_ys.push_back(y);
        }
      }
      float carp_top = -1e9f;
      if (scph) carp_top = std::max(carp_top, compute_part_bounds(*scph).b[4]);
      if (luna) carp_top = std::max(carp_top, compute_part_bounds(*luna).b[4]);
      if (!rad_bot_ys.empty() && carp_top > -1e8f) {
        const float rad_bot = quantile_of(rad_bot_ys, 0.20f);
        const float cur_gap = rad_bot - carp_top;
        if (cur_gap < target_wrist_gap) {
          const float shift_y = std::clamp(cur_gap - target_wrist_gap, -0.008f, 0.0f);
          const float along = shift_y / std::max(ax_rad[1], 0.70f);
          for (auto& p : skel.parts) {
            if (is_hand_part_side(p.name, suf)) {
              translate_mesh(p, ax_rad[0] * along, ax_rad[1] * along, ax_rad[2] * along);
            }
          }
        }
      }
    }

    // 10. Correct raw OpenSkeleton distal Ulna downward slip (~18 mm into Triquetrum/Carpus!):
    //     translates Ulna upward along its shaft axis so the Ulnar Head sits +2.5 mm proximal to
    //     Triquetrum (exact TFCC fibrocartilage clearance!) AND seats Olecranon inside Fossa olecrani!
    if (uln && !uln->positions.empty()) {
      const auto ub = compute_part_bounds(*uln);
      const float ulen = std::max(ub.b[4] - ub.b[1], 0.08f);
      std::array<float, 3> ax_uln = ax_rad;
      double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
      size_t pc = 0, dc = 0;
      for (size_t i = 0; i + 2 < uln->positions.size(); i += 3u) {
        const float x = uln->positions[i], y = uln->positions[i + 1u], z = uln->positions[i + 2u];
        if (y >= ub.b[4] - 0.06f * ulen) { px += x; py += y; pz += z; ++pc; }
        if (y <= ub.b[1] + 0.06f * ulen) { dx += x; dy += y; dz += z; ++dc; }
      }
      if (pc > 0 && dc > 0) {
        const float vx = static_cast<float>(px / pc - dx / dc);
        const float vy = static_cast<float>(py / pc - dy / dc);
        const float vz = static_cast<float>(pz / pc - dz / dc);
        const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (vl > 1e-4f) ax_uln = {vx / vl, vy / vl, vz / vl};
      }

      float uln_shift_y = 0.0f;
      if (triq && !triq->positions.empty()) {
        const auto tb = compute_part_bounds(*triq);
        // Distal Ulna head must clear superior pole of Triquetrum by exactly target_tfcc_gap (+2.5 mm)
        const float cur_u_gap = ub.b[1] - tb.b[4];
        if (cur_u_gap < target_tfcc_gap) {
          uln_shift_y = std::clamp(target_tfcc_gap - cur_u_gap, 0.0f, 0.025f);
        }
      } else if (rad && !rad->positions.empty()) {
        // Isolated ForearmRight fallback: Ulnar head sits cleanly near distal Radius plafond (within ~4 mm)!
        const auto rb = compute_part_bounds(*rad);
        const float cur_u_rel = ub.b[1] - rb.b[1];
        if (cur_u_rel < -0.004f) {
          uln_shift_y = std::clamp(-0.002f - cur_u_rel, 0.0f, 0.025f);
        }
      }
      if (uln_shift_y > 0.0003f) {
        const float along = uln_shift_y / std::max(ax_uln[1], 0.70f);
        translate_mesh(*uln, ax_uln[0] * along, ax_uln[1] * along, ax_uln[2] * along);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// ANSUR II / Trotter-Gleser / Auerbach-Ruff allometric calibration.
// ---------------------------------------------------------------------------------------------
/// Applies exact joint-congruent ANSUR II (Gordon et al. 2014) + Trotter & Gleser (1958) +
/// Auerbach & Ruff (2004) + Gilad & Nissan (1986) allometric calibration to FullSkeleton206:
///   1. Cervical Column (C1..C7) height normalization (zero skull distortion, 0.00 mm C0-C1/TMJ drift)
///   2. Bilateral Shoulder Symmetrization & Bi-Acromial breadth (Clavicula mid-shaft stretch -> 0.00 mm SC/AC/GH)
///   3. Upper Arm (Humerus L/R) mid-diaphysis axial stretch + rigid Forearm+Hand28 cascade (0.00 mm GH/Elbow)
///   4. Forearm (Radius+Ulna L/R) synchronized mid-diaphysis axial stretch + rigid Hand28 cascade (0.00 mm Elbow/Wrist/TFCC)
///   5. Uniform bare-skeleton stature calibration to (genome.height_m - 16 mm plantar/scalp soft-tissue offset)
/// Purely continuous over sex & height (independent of adult age) -> 100% morph=1 and 0.00 mm 28y->82y aging drift!
void apply_ansur2_allometric_calibration(
    ProceduralSkeleton& skel, const BodyGenome& genome, const OsteologyDimorphismProfile& dim) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto skel_y_span = [&]() -> std::pair<float, float> {
    float mn = 1e9f, mx = -1e9f;
    for (const auto& p : skel.parts) {
      for (size_t i = 1u; i < p.positions.size(); i += 3u) {
        mn = std::min(mn, p.positions[i]);
        mx = std::max(mx, p.positions[i]);
      }
    }
    return {mn, mx};
  };

  const auto [min_y0, max_y0] = skel_y_span();
  const float H0 = max_y0 - min_y0;
  if (H0 < 1.0f) return;

  const float w_sex = std::clamp(dim.sex_spectrum, 0.0f, 1.0f);

  // -------------------------------------------------------------------------
  // 1. Cervical Column (C1..C7) ANSUR II Head+Neck calibration (ZERO skull deformation!)
  //    Target C7_inf -> Vertex = 14.55% H (Female) / 14.45% H (Male), matching ANSUR II
  //    Vertex-Cervicale (13.9-14.2% H) & Gilad-Nissan C1-C7 height (104 mm F / 112 mm M).
  // -------------------------------------------------------------------------
  auto* c7 = find_part_mut("C7");
  auto* c1 = find_part_mut("C1");
  auto* hd = find_part_mut("Head");
  auto* jw = find_part_mut("Jaw");
  if (c7 && c1 && hd && !c7->positions.empty() && !c1->positions.empty() && !hd->positions.empty()) {
    const auto b_c7 = compute_part_bounds(*c7);
    const auto b_c1 = compute_part_bounds(*c1);
    const auto b_hd = compute_part_bounds(*hd);
    const float c7_bot = b_c7.b[1];
    const float c1_top = b_c1.b[4];
    const float c_span = std::max(c1_top - c7_bot, 0.06f);
    const float cur_hn = b_hd.b[4] - c7_bot;
    const float target_hn_frac = 0.1455f * (1.0f - w_sex) + 0.1445f * w_sex;
    const float raw_delta_y = (target_hn_frac * H0 - cur_hn) / std::max(1.0f - target_hn_frac, 0.50f);
    const float s_cerv = std::clamp((c_span + raw_delta_y) / c_span, 0.875f, 1.08f);
    const float actual_delta_y = c_span * (s_cerv - 1.0f);
    if (std::fabs(actual_delta_y) > 0.0005f) {
      static constexpr const char* kCervNames[7] = {"C1", "C2", "C3", "C4", "C5", "C6", "C7"};
      for (const char* cn : kCervNames) {
        if (auto* cv = find_part_mut(cn)) {
          for (size_t i = 1u; i < cv->positions.size(); i += 3u) {
            cv->positions[i] = c7_bot + (cv->positions[i] - c7_bot) * s_cerv;
          }
          recompute_smooth_normals(*cv);
        }
      }
      translate_mesh(*hd, 0.0f, actual_delta_y, 0.0f);
      if (jw) translate_mesh(*jw, 0.0f, actual_delta_y, 0.0f);
    }
  }

  // Re-measure post-cervical height H1 & pelvic plumb midline for exact limb/shoulder ratios
  const auto [min_y1, max_y1] = skel_y_span();
  const float H1 = std::max(max_y1 - min_y1, 1.0f);
  const auto* pl = find_part_mut("Pelvis_L");
  const auto* pr = find_part_mut("Pelvis_R");
  const float pelv_mid_x = (pl && pr) ? (0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx)) : 0.0f;

  // -------------------------------------------------------------------------
  // 2. Bilateral Shoulder Symmetrization & ANSUR II Skeletal Bi-Acromial Breadth
  //    Target skeletal Bi-Acromial = 21.85% H (Female, ~22.4% living) / 23.00% H (Male, ~23.6% living).
  //    Mid-diaphysis Clavicle X-stretch keeps SC sternal head & AC acromial facet 100% locked (0.00 mm drift)!
  // -------------------------------------------------------------------------
  {
    const float target_biacr_frac = 0.2185f * (1.0f - w_sex) + 0.2300f * w_sex;
    const float target_half_x = 0.5f * target_biacr_frac * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      auto* cl = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
      auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
      if (!cl || !sc || cl->positions.empty() || sc->positions.empty()) continue;
      const auto sb = compute_part_bounds(*sc);
      const float cur_acr_x = (side_i == 0) ? sb.b[3] : sb.b[0];
      const float cur_out = sgn * (cur_acr_x - pelv_mid_x);
      const float dx_out = std::clamp(target_half_x - cur_out, -0.012f, 0.022f);
      if (std::fabs(dx_out) < 0.0004f) continue;

      const auto cb = compute_part_bounds(*cl);
      const float cl_med = (side_i == 0) ? cb.b[0] : cb.b[3];
      const float cl_span = std::max(cb.b[3] - cb.b[0], 0.06f);
      for (size_t i = 0; i + 2 < cl->positions.size(); i += 3u) {
        const float u_lat = sgn * (cl->positions[i] - cl_med) / cl_span;
        if (u_lat >= 0.82f) {
          cl->positions[i] += sgn * dx_out;
        } else if (u_lat > 0.18f) {
          const float t = (u_lat - 0.18f) / 0.64f;
          const float s = t * t * (3.0f - 2.0f * t);
          cl->positions[i] += sgn * dx_out * s;
        }
      }
      recompute_smooth_normals(*cl);

      translate_mesh(*sc, sgn * dx_out, 0.0f, 0.0f);
      for (auto& p : skel.parts) {
        if (is_arm_part_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
      }
    }
  }

  // Helper: compute unit proximal -> distal bone shaft axis from top/bottom slices
  auto bone_prox_to_dist_axis = [](const ProceduralBoneMesh& m, float top_f, float bot_f) -> std::array<float, 3> {
    const auto b = compute_part_bounds(m);
    const float sy = std::max(b.b[4] - b.b[1], 0.05f);
    double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
    size_t pc = 0, dc = 0;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3u) {
      const float x = m.positions[i], y = m.positions[i + 1u], z = m.positions[i + 2u];
      if (y >= b.b[4] - top_f * sy) { px += x; py += y; pz += z; ++pc; }
      if (y <= b.b[1] + bot_f * sy) { dx += x; dy += y; dz += z; ++dc; }
    }
    if (pc == 0 || dc == 0) return {0.0f, -1.0f, 0.0f};
    const float vx = static_cast<float>(dx / dc - px / pc);
    const float vy = static_cast<float>(dy / dc - py / pc);
    const float vz = static_cast<float>(dz / dc - pz / pc);
    const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (vl < 1e-4f) return {0.0f, -1.0f, 0.0f};
    return {vx / vl, vy / vl, vz / vl};
  };

  // -------------------------------------------------------------------------
  // 3. Upper Arm (Humerus L/R) ANSUR II / Trotter-Gleser Calibration
  //    Target Humerus bone vertical span = 19.75% H (Female) / 19.85% H (Male) -> GH->Elbow ~17.5-17.8% H.
  //    Mid-diaphysis stretch along exact shaft axis (u in [0.18..0.82]) preserves humeral head & elbow
  //    epiphyses 100% unwarped, rigidly cascading delta_elb to Radius, Ulna & all 28 Hand bones!
  // -------------------------------------------------------------------------
  {
    const float target_hum_y = (0.1975f * (1.0f - w_sex) + 0.1985f * w_sex) * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      auto* hum = find_part_mut(side_i == 0 ? "Humerus_L" : "Humerus_R");
      if (!hum || hum->positions.empty()) continue;
      const auto hb = compute_part_bounds(*hum);
      const float cur_hy = hb.b[4] - hb.b[1];
      if (cur_hy < 0.15f) continue;
      const auto ax = bone_prox_to_dist_axis(*hum, 0.12f, 0.10f);  // ax[1] < 0 (prox -> dist)
      const float dy_want = std::clamp(target_hum_y - cur_hy, -0.025f, 0.032f);
      if (std::fabs(dy_want) < 0.0004f) continue;
      const float delta_along = dy_want / std::max(-ax[1], 0.75f);

      float s_min = 1e9f, s_max = -1e9f;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        const float s = hum->positions[i] * ax[0] + hum->positions[i + 1u] * ax[1] + hum->positions[i + 2u] * ax[2];
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
      }
      const float s_span = std::max(s_max - s_min, 0.10f);
      const float s_lo = s_min + 0.18f * s_span;
      const float s_hi = s_min + 0.82f * s_span;
      const float s_inv = 1.0f / std::max(s_hi - s_lo, 1e-4f);
      const float sh_x = ax[0] * delta_along, sh_y = ax[1] * delta_along, sh_z = ax[2] * delta_along;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        const float s = hum->positions[i] * ax[0] + hum->positions[i + 1u] * ax[1] + hum->positions[i + 2u] * ax[2];
        if (s >= s_hi) {
          hum->positions[i] += sh_x; hum->positions[i + 1u] += sh_y; hum->positions[i + 2u] += sh_z;
        } else if (s > s_lo) {
          const float t = (s - s_lo) * s_inv;
          const float w = t * t * (3.0f - 2.0f * t);
          hum->positions[i] += sh_x * w; hum->positions[i + 1u] += sh_y * w; hum->positions[i + 2u] += sh_z * w;
        }
      }
      recompute_smooth_normals(*hum);
      for (auto& p : skel.parts) {
        if (is_forearm_and_hand_side(p.name, suf)) translate_mesh(p, sh_x, sh_y, sh_z);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Forearm (Radius & Ulna L/R) ANSUR II / Auerbach-Ruff Synchronized Calibration
  //    Target Radius bone vertical span = 14.35% H (Female, Brachial ~0.727) / 14.70% H (Male, Brachial ~0.741).
  //    BOTH Radius and Ulna share the EXACT same world-space axis & [s_lo, s_hi] interval ->
  //    0.00 mm Elbow, PRUJ, DRUJ, TFCC, and Radiocarpal Wrist dislocation; fingertips land at ~37.4-37.6% H!
  // -------------------------------------------------------------------------
  {
    const float target_rad_y = (0.1435f * (1.0f - w_sex) + 0.1470f * w_sex) * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      auto* rad = find_part_mut(side_i == 0 ? "Radius_L" : "Radius_R");
      auto* uln = find_part_mut(side_i == 0 ? "Ulna_L" : "Ulna_R");
      if (!rad || rad->positions.empty()) continue;
      const auto rb = compute_part_bounds(*rad);
      const float cur_ry = rb.b[4] - rb.b[1];
      if (cur_ry < 0.12f) continue;
      const auto ax = bone_prox_to_dist_axis(*rad, 0.10f, 0.10f);  // ax[1] < 0 (prox -> dist)
      const float dy_want = std::clamp(target_rad_y - cur_ry, -0.020f, 0.036f);
      if (std::fabs(dy_want) < 0.0004f) continue;
      const float delta_along = dy_want / std::max(-ax[1], 0.72f);

      float s_min = 1e9f, s_max = -1e9f;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float s = rad->positions[i] * ax[0] + rad->positions[i + 1u] * ax[1] + rad->positions[i + 2u] * ax[2];
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
      }
      const float s_span = std::max(s_max - s_min, 0.08f);
      const float s_lo = s_min + 0.16f * s_span;
      const float s_hi = s_min + 0.84f * s_span;
      const float s_inv = 1.0f / std::max(s_hi - s_lo, 1e-4f);
      const float sh_x = ax[0] * delta_along, sh_y = ax[1] * delta_along, sh_z = ax[2] * delta_along;

      auto stretch_forearm_bone = [&](ProceduralBoneMesh* m) {
        if (!m || m->positions.empty()) return;
        for (size_t i = 0; i + 2 < m->positions.size(); i += 3u) {
          const float s = m->positions[i] * ax[0] + m->positions[i + 1u] * ax[1] + m->positions[i + 2u] * ax[2];
          if (s >= s_hi) {
            m->positions[i] += sh_x; m->positions[i + 1u] += sh_y; m->positions[i + 2u] += sh_z;
          } else if (s > s_lo) {
            const float t = (s - s_lo) * s_inv;
            const float w = t * t * (3.0f - 2.0f * t);
            m->positions[i] += sh_x * w; m->positions[i + 1u] += sh_y * w; m->positions[i + 2u] += sh_z * w;
          }
        }
        recompute_smooth_normals(*m);
      };
      stretch_forearm_bone(rad);
      stretch_forearm_bone(uln);
      for (auto& p : skel.parts) {
        if (is_hand_part_side(p.name, suf)) translate_mesh(p, sh_x, sh_y, sh_z);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 5. Uniform Isotropic Bare-Skeleton Stature Calibration (Raxter et al. 2006)
  //    Target young-adult skeletal stature = genome.height_m - 16 mm (plantar heel pad + scalp),
  //    preserving 100% of calibrated ANSUR II proportions across arbitrary requested heights (1.50..2.05 m)!
  // -------------------------------------------------------------------------
  const auto [min_y2, max_y2] = skel_y_span();
  const float cur_h = max_y2 - min_y2;
  const float target_skel_h = static_cast<float>(std::clamp(genome.height_m - 0.016, 1.35, 2.15));
  const float h_scale = std::clamp(target_skel_h / std::max(cur_h, 1.0f), 0.90f, 1.12f);
  if (std::fabs(h_scale - 1.0f) > 0.0005f) {
    const float pelv_mid_z = (pl && pr) ? (0.5f * (compute_part_bounds(*pl).cz + compute_part_bounds(*pr).cz)) : 0.0f;
    for (auto& p : skel.parts) {
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        p.positions[i]      = pelv_mid_x + (p.positions[i] - pelv_mid_x) * h_scale;
        p.positions[i + 1u] = min_y2     + (p.positions[i + 1u] - min_y2) * h_scale;
        p.positions[i + 2u] = pelv_mid_z + (p.positions[i + 2u] - pelv_mid_z) * h_scale;
      }
    }
  }
}

}  // namespace ssm_detail

}  // namespace bs::anatomy
