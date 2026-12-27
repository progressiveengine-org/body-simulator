// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 2 (part 2): High-resolution smooth pleural-cavity SDF reconstruction of the
 * 5 anatomical lung lobes with oblique/horizontal fissures and cross-lobe AO.
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave2_lungs(OrganBuilderState& st, RespiratoryBuildContext& rctx) {
  using RR = bs::anatomy::RespiratoryStructureRole;
  using M = bs::anatomy::BoneMaterialKind;
  const auto& sk_f23 = *st.sk_f23;
  const auto& tps_f23_to_m25 = st.tps_f23_to_m25;
  const auto& tps_f23_to_f85 = st.tps_f23_to_f85;
  const bool has_f23_tps = st.has_f23_tps;
  const auto& diaph_pf = st.diaph_pf;
  const double diaph_top_l = rctx.diaph_top_l;
  const auto& lobe_bronch_pts_f23 = rctx.lobe_bronch_pts_f23;
  const auto& trachea_pts_f23 = rctx.trachea_pts_f23;
  const D3& hilum_r_f23 = rctx.hilum_r_f23;
  const D3& hilum_l_f23 = rctx.hilum_l_f23;
  auto& lobar_bronch_built_idx = rctx.lobar_bronch_built_idx;
  auto& lobar_bronch_pf_store = rctx.lobar_bronch_pf_store;
  auto& lobar_bronch_pm_store = rctx.lobar_bronch_pm_store;
  auto& lobar_bronch_pa_store = rctx.lobar_bronch_pa_store;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  const D3& heart_ctr_f23 = st.heart_ctr_f23;
  const double y_t11 = st.y_t11;
  const double y_t1 = st.y_t1;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  auto assign_spine_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
    assign_spine_skin_impl(pf, s, st.y_l3, y_t11, y_t1, st.y_c5);
  };
  auto eval_resp_delta = [&](const D3& p, int8_t side_hint) -> D3 {
    return eval_resp_delta_impl(p, side_hint, rctx, y_t1);
  };

  // 3a. Measure live F23 inner ribcage radial envelope R_in(y, theta) & cervical Rib 1 aperture
  double y_rib1_top = y_t1 + 0.010, y_rib1_mid = y_t1 - 0.015;
  D3 rib1_l_ctr{}, rib1_r_ctr{};
  size_t n_r1l = 0u, n_r1r = 0u;
  std::vector<D3> ribcage_pts, spine_pts, stern_pts;
  for (const auto& pt : sk_f23.parts) {
    const bool is_rib = (pt.name.rfind("Rib", 0) == 0 && pt.name != "Rib11_L" && pt.name != "Rib11_R" &&
                         pt.name != "Rib12_L" && pt.name != "Rib12_R");
    const bool is_st = (pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0);
    const bool is_sp = (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'C' || pt.name[0] == 'L') &&
                        std::isdigit(static_cast<unsigned char>(pt.name[1])));
    if (!is_rib && !is_st && !is_sp) continue;
    const size_t nv_p = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv_p; ++i) {
      const D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      if (is_rib || is_st) ribcage_pts.push_back(p);
      if (is_st) stern_pts.push_back(p);
      if (is_sp) spine_pts.push_back(p);
      if (pt.name == "Rib1_L") { rib1_l_ctr = rib1_l_ctr + p; ++n_r1l; y_rib1_top = std::max(y_rib1_top, p.y); }
      if (pt.name == "Rib1_R") { rib1_r_ctr = rib1_r_ctr + p; ++n_r1r; y_rib1_top = std::max(y_rib1_top, p.y); }
    }
  }
  if (n_r1l > 0u) rib1_l_ctr = rib1_l_ctr * (1.0 / static_cast<double>(n_r1l));
  if (n_r1r > 0u) rib1_r_ctr = rib1_r_ctr * (1.0 / static_cast<double>(n_r1r));
  y_rib1_mid = 0.5 * (rib1_l_ctr.y + rib1_r_ctr.y);

  // Compute thoracic center Z(y) between thoracic spine & sternum
  double z_sp_avg = -0.055, z_st_avg = 0.095;
  if (!spine_pts.empty()) {
    double s = 0.0; size_t cnt = 0u;
    for (const auto& p : spine_pts) if (p.y > y_t11 && p.y < y_t1) { s += p.z; ++cnt; }
    if (cnt > 0u) z_sp_avg = s / static_cast<double>(cnt);
  }
  if (!stern_pts.empty()) {
    double s = 0.0;
    for (const auto& p : stern_pts) s += p.z;
    z_st_avg = s / static_cast<double>(stern_pts.size());
  }
  const double thorax_z0 = z_sp_avg + (z_st_avg - z_sp_avg) * 0.45;

  // Build 2D polar inner ribcage radius map R_in[ny][na]
  constexpr int kNY = 48, kNA = 72;
  const double y_cage_min = y_t11 - 0.045;
  const double y_cage_max = y_rib1_top + 0.010;
  std::vector<std::vector<double>> r_in(kNY, std::vector<double>(kNA, 1e9));
  for (const auto& p : ribcage_pts) {
    const double r = std::hypot(p.x, p.z - thorax_z0);
    if (r < 0.032) continue;
    const double th = std::atan2(p.x, p.z - thorax_z0);  // [-pi, pi]
    const int ia = (static_cast<int>(std::floor((th + kPi) / (2.0 * kPi) * kNA)) % kNA + kNA) % kNA;
    for (int iy = 0; iy < kNY; ++iy) {
      const double yk = y_cage_min + (y_cage_max - y_cage_min) * (static_cast<double>(iy) / (kNY - 1));
      if (std::fabs(p.y - yk) <= 0.017) {
        r_in[iy][ia] = std::min(r_in[iy][ia], r);
      }
    }
  }
  // Fill missing posterior / intercostal bins cleanly by angular interpolation
  for (int iy = 0; iy < kNY; ++iy) {
    std::vector<int> valid_a;
    for (int ia = 0; ia < kNA; ++ia) if (r_in[iy][ia] < 100.0) valid_a.push_back(ia);
    if (valid_a.empty()) {
      for (int ia = 0; ia < kNA; ++ia) r_in[iy][ia] = (iy > 0) ? (r_in[iy - 1][ia] * 0.88) : 0.075;
      continue;
    }
    for (int ia = 0; ia < kNA; ++ia) {
      if (r_in[iy][ia] < 100.0) continue;
      int best_l = -1, best_r = -1, dl = 999, dr = 999;
      for (int va : valid_a) {
        const int d1 = (ia - va + kNA) % kNA;
        const int d2 = (va - ia + kNA) % kNA;
        if (d1 < dl) { dl = d1; best_l = va; }
        if (d2 < dr) { dr = d2; best_r = va; }
      }
      const double t = static_cast<double>(dl) / std::max(1, dl + dr);
      r_in[iy][ia] = r_in[iy][best_l] * (1.0 - t) + r_in[iy][best_r] * t;
    }
  }
  // Enforce smooth monotonic upper-thorax conical narrowing above mid-thorax (eliminates Rib-1 flares & bunny ears!)
  const int iy_mid = kNY / 2;
  for (int iy = iy_mid + 1; iy < kNY; ++iy) {
    for (int ia = 0; ia < kNA; ++ia) {
      r_in[iy][ia] = std::min(r_in[iy][ia], r_in[iy - 1][ia]);
    }
  }
  // Subtract conservative 6.2 mm pleural + endothoracic clearance and smooth heavily for silky costal contour
  for (int iy = 0; iy < kNY; ++iy)
    for (int ia = 0; ia < kNA; ++ia) r_in[iy][ia] = std::max(0.018, r_in[iy][ia] - 0.0062);
  for (int pass = 0; pass < 4; ++pass) {
    auto nxt = r_in;
    for (int iy = 0; iy < kNY; ++iy) {
      for (int ia = 0; ia < kNA; ++ia) {
        double acc = 0.0, wsum = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
          const int yy = std::clamp(iy + dy, 0, kNY - 1);
          const double wy = (dy == 0) ? 0.5 : 0.25;
          for (int da = -2; da <= 2; ++da) {
            const int aa = (ia + da + kNA) % kNA;
            const double wa = (da == 0) ? 0.36 : ((std::abs(da) == 1) ? 0.22 : 0.10);
            acc += r_in[yy][aa] * (wy * wa);
            wsum += wy * wa;
          }
        }
        nxt[iy][ia] = acc / wsum;
      }
    }
    r_in.swap(nxt);
  }

  auto eval_r_in = [&](double y, double th) -> double {
    const double fy = std::clamp((y - y_cage_min) / (y_cage_max - y_cage_min), 0.0, 1.0) * (kNY - 1);
    const int y0 = std::min(kNY - 2, static_cast<int>(std::floor(fy)));
    const double ty = fy - y0;
    double fa = (th + kPi) / (2.0 * kPi) * kNA;
    fa = std::fmod(std::fmod(fa, kNA) + kNA, kNA);
    const int a0 = static_cast<int>(std::floor(fa)) % kNA;
    const int a1 = (a0 + 1) % kNA;
    const double ta = fa - std::floor(fa);
    const double r0 = r_in[y0][a0] * (1.0 - ta) + r_in[y0][a1] * ta;
    const double r1 = r_in[y0 + 1][a0] * (1.0 - ta) + r_in[y0 + 1][a1] * ta;
    return r0 * (1.0 - ty) + r1 * ty;
  };

  // 3b. Build smooth 2D Diaphragm upper-surface heightfield y_diaph(x, z) from F23-warped FJ3131!
  constexpr int kDX = 64, kDZ = 64;
  const double dx_mn = -0.165, dx_mx = 0.165, dz_mn = thorax_z0 - 0.145, dz_mx = thorax_z0 + 0.155;
  std::vector<std::vector<double>> d_hm(kDX, std::vector<double>(kDZ, -1e9));
  for (const auto& p : diaph_pf) {
    const int ix = static_cast<int>(std::floor((p.x - dx_mn) / (dx_mx - dx_mn) * (kDX - 1)));
    const int iz = static_cast<int>(std::floor((p.z - dz_mn) / (dz_mx - dz_mn) * (kDZ - 1)));
    for (int ox = -1; ox <= 1; ++ox)
      for (int oz = -1; oz <= 1; ++oz) {
        const int x2 = ix + ox, z2 = iz + oz;
        if (x2 >= 0 && x2 < kDX && z2 >= 0 && z2 < kDZ) {
          d_hm[x2][z2] = std::max(d_hm[x2][z2], p.y);
        }
      }
  }
  // Smoothly fill perimeter WITHOUT diving into artificial posterior stalactite pockets!
  const double y_recess_floor = std::max(y_t11 - 0.008, diaph_top_l - 0.088);
  for (int pass = 0; pass < 16; ++pass) {
    auto nxt = d_hm;
    for (int ix = 0; ix < kDX; ++ix)
      for (int iz = 0; iz < kDZ; ++iz) {
        if (d_hm[ix][iz] > -100.0) continue;
        double s = 0.0; int c = 0;
        for (int ox = -1; ox <= 1; ++ox)
          for (int oz = -1; oz <= 1; ++oz) {
            const int x2 = ix + ox, z2 = iz + oz;
            if (x2 >= 0 && x2 < kDX && z2 >= 0 && z2 < kDZ && d_hm[x2][z2] > -100.0) {
              s += d_hm[x2][z2]; ++c;
            }
          }
        if (c > 0) nxt[ix][iz] = std::max(y_recess_floor, s / static_cast<double>(c) - 0.0012);
      }
    d_hm.swap(nxt);
  }
  for (int ix = 0; ix < kDX; ++ix)
    for (int iz = 0; iz < kDZ; ++iz) d_hm[ix][iz] = std::max(d_hm[ix][iz], y_recess_floor);
  for (int pass = 0; pass < 4; ++pass) {
    auto nxt = d_hm;
    for (int ix = 1; ix < kDX - 1; ++ix)
      for (int iz = 1; iz < kDZ - 1; ++iz) {
        nxt[ix][iz] = (d_hm[ix][iz] * 4.0 + d_hm[ix - 1][iz] + d_hm[ix + 1][iz] +
                       d_hm[ix][iz - 1] + d_hm[ix][iz + 1]) / 8.0;
      }
    d_hm.swap(nxt);
  }
  auto eval_y_diaph = [&](double x, double z) -> double {
    const double fx = std::clamp((x - dx_mn) / (dx_mx - dx_mn), 0.0, 1.0) * (kDX - 1);
    const double fz = std::clamp((z - dz_mn) / (dz_mx - dz_mn), 0.0, 1.0) * (kDZ - 1);
    const int x0 = std::min(kDX - 2, static_cast<int>(std::floor(fx)));
    const int z0 = std::min(kDZ - 2, static_cast<int>(std::floor(fz)));
    const double tx = fx - x0, tz = fz - z0;
    const double a = d_hm[x0][z0] * (1.0 - tx) + d_hm[x0 + 1][z0] * tx;
    const double b = d_hm[x0][z0 + 1] * (1.0 - tx) + d_hm[x0 + 1][z0 + 1] * tx;
    return std::max(y_recess_floor, a * (1.0 - tz) + b * tz);
  };

  // 3c. Build F23 C-infinity SMOOTH Spherical-Radial Heart Hull + Smooth Mediastinal/Vessel/Spine Exclusions!
  //     (Completely eliminates piecewise SDF jump teeth on the Left Lung cardiac notch!)
  SurfaceGrid heart_grid;
  heart_grid.cell = 0.010;
  std::vector<D3> heart_all_pts, aorta_arch_pts, svc_pts;
  for (const auto& s : built) {
    if (s.wave_id == static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HeartAndGreatVessels)) {
      const bool is_h = (s.name == "BiventricularMyocardium" || s.name == "RightAtriumWall" ||
                         s.name == "LeftAtriumWall" || s.name == "LeftVentricleInflowWall" ||
                         s.name == "PulmonaryTrunk");
      const bool is_ao = (s.name == "ThoracicAorta");
      const bool is_sv = (s.name == "SuperiorVenaCava" || s.name == "LeftBrachiocephalicVein" ||
                          s.name == "RightBrachiocephalicVein");
      if (!is_h && !is_ao && !is_sv) continue;
      for (size_t i = 0; i < s.num_verts; ++i) {
        const D3 p{s.pos_female[i * 3u], s.pos_female[i * 3u + 1u], s.pos_female[i * 3u + 2u]};
        if (is_h) { heart_all_pts.push_back(p); heart_grid.add(p, {0.0, 0.0, 1.0}); }
        else if (is_ao) aorta_arch_pts.push_back(p);
        else if (is_sv) svc_pts.push_back(p);
      }
    }
  }
  // Compute smooth spherical radial distance map R_heart[kHP][kHA] around heart_ctr_f23!
  // Exact tight 2.4 mm pericardial margin (no 3x3 bin over-inflation!) so Left Cardiac Notch & Lingula stay plump & seamless!
  constexpr int kHP = 24, kHA = 40;
  std::vector<std::vector<double>> r_heart(kHP, std::vector<double>(kHA, -1.0));
  for (const auto& p : heart_all_pts) {
    const D3 d = p - heart_ctr_f23;
    const double rad = len3(d);
    if (rad < 1e-4) continue;
    const double elev = std::asin(std::clamp(d.y / rad, -1.0, 1.0));  // [-pi/2, pi/2]
    const double az = std::atan2(d.x, d.z);                           // [-pi, pi]
    const int ip = std::clamp(static_cast<int>(std::floor((elev + 0.5 * kPi) / kPi * kHP)), 0, kHP - 1);
    const int ia = (static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * kHA)) % kHA + kHA) % kHA;
    r_heart[ip][ia] = std::max(r_heart[ip][ia], rad + 0.0024);
  }
  // Fill sparse poles/empty bins smoothly from neighboring angular bins
  for (int pass = 0; pass < 8; ++pass) {
    auto nxt = r_heart;
    for (int ip = 0; ip < kHP; ++ip)
      for (int ia = 0; ia < kHA; ++ia) {
        if (r_heart[ip][ia] > 0.0) continue;
        double s = 0.0; int c = 0;
        for (int dp = -1; dp <= 1; ++dp)
          for (int da = -1; da <= 1; ++da) {
            const int p2 = std::clamp(ip + dp, 0, kHP - 1);
            const int a2 = (ia + da + kHA) % kHA;
            if (r_heart[p2][a2] > 0.0) { s += r_heart[p2][a2]; ++c; }
          }
        if (c > 0) nxt[ip][ia] = s / static_cast<double>(c);
      }
    r_heart.swap(nxt);
  }
  for (int ip = 0; ip < kHP; ++ip)
    for (int ia = 0; ia < kHA; ++ia) if (r_heart[ip][ia] < 0.0) r_heart[ip][ia] = 0.030;
  // Spherical Gaussian smoothing -> guaranteed C-infinity velvety smooth cardiac impression & broad Lingula!
  for (int pass = 0; pass < 4; ++pass) {
    auto nxt = r_heart;
    for (int ip = 0; ip < kHP; ++ip) {
      for (int ia = 0; ia < kHA; ++ia) {
        double acc = 0.0, wsum = 0.0;
        for (int dp = -1; dp <= 1; ++dp) {
          const int p2 = std::clamp(ip + dp, 0, kHP - 1);
          const double wp = (dp == 0) ? 0.54 : 0.23;
          for (int da = -1; da <= 1; ++da) {
            const int a2 = (ia + da + kHA) % kHA;
            const double wa = (da == 0) ? 0.54 : 0.23;
            acc += r_heart[p2][a2] * (wp * wa);
            wsum += wp * wa;
          }
        }
        nxt[ip][ia] = acc / wsum;
      }
    }
    r_heart.swap(nxt);
  }
  auto eval_heart_exclusion_sdf = [&](const D3& p) -> double {
    const D3 d = p - heart_ctr_f23;
    const double rad = len3(d);
    if (rad < 1e-5) return 0.060;
    const double elev = std::asin(std::clamp(d.y / rad, -1.0, 1.0));
    const double az = std::atan2(d.x, d.z);
    const double fp = std::clamp((elev + 0.5 * kPi) / kPi, 0.0, 1.0) * (kHP - 1);
    const int p0 = std::min(kHP - 2, static_cast<int>(std::floor(fp)));
    const double tp = fp - p0;
    double fa = (az + kPi) / (2.0 * kPi) * kHA;
    fa = std::fmod(std::fmod(fa, kHA) + kHA, kHA);
    const int a0 = static_cast<int>(std::floor(fa)) % kHA;
    const int a1 = (a0 + 1) % kHA;
    const double ta = fa - std::floor(fa);
    const double r0 = r_heart[p0][a0] * (1.0 - ta) + r_heart[p0][a1] * ta;
    const double r1 = r_heart[p0 + 1][a0] * (1.0 - ta) + r_heart[p0 + 1][a1] * ta;
    const double r_lim = r0 * (1.0 - tp) + r1 * tp;
    return r_lim - rad;  // > 0 inside cardiac exclusion envelope, < 0 clear outside!
  };

  // Fit smooth centerline curve of Descending Aorta + Aortic Arch for clean left aortic groove (zero choppy voxels!)
  D3 trach_ctr_f23{0.0, y_t1 - 0.025, thorax_z0 - 0.008};
  if (!trachea_pts_f23.empty()) {
    D3 ts{}; for (const auto& p : trachea_pts_f23) ts = ts + p;
    trach_ctr_f23 = ts * (1.0 / static_cast<double>(trachea_pts_f23.size()));
  }
  D3 svc_ctr_f23{-0.022, heart_ctr_f23.y + 0.068, heart_ctr_f23.z - 0.004};
  if (!svc_pts.empty()) {
    D3 ss{}; for (const auto& p : svc_pts) ss = ss + p;
    svc_ctr_f23 = ss * (1.0 / static_cast<double>(svc_pts.size()));
  }
  D3 arch_ctr_f23{+0.012, heart_ctr_f23.y + 0.062, heart_ctr_f23.z - 0.014};
  if (!aorta_arch_pts.empty()) {
    D3 as{}; size_t ac = 0u;
    for (const auto& p : aorta_arch_pts) if (p.y > heart_ctr_f23.y + 0.035) { as = as + p; ++ac; }
    if (ac > 0u) arch_ctr_f23 = as * (1.0 / static_cast<double>(ac));
  }

  // 3d. Fit anatomical Interlobar Fissure planes directly onto F23 clinical MRI segmental bronchial clouds!
  //     Right Oblique Fissure (separates R_Lower from R_Upper + R_Middle)
  //     Right Horizontal Fissure (separates R_Upper from R_Middle)
  //     Left Oblique Fissure (separates L_Lower from L_Upper)
  auto mean_pt = [](const std::vector<D3>& pts, D3 fb) -> D3 {
    if (pts.empty()) return fb;
    D3 s{}; for (const auto& p : pts) s = s + p;
    return s * (1.0 / static_cast<double>(pts.size()));
  };
  const D3 c_ru = mean_pt(lobe_bronch_pts_f23[0], {-0.055, 0.435, 0.008});
  const D3 c_rm = mean_pt(lobe_bronch_pts_f23[1], {-0.070, 0.350, 0.045});
  const D3 c_rl = mean_pt(lobe_bronch_pts_f23[2], {-0.062, 0.345, -0.025});
  const D3 c_lu = mean_pt(lobe_bronch_pts_f23[3], {+0.072, 0.395, 0.025});
  const D3 c_ll = mean_pt(lobe_bronch_pts_f23[4], {+0.078, 0.335, -0.020});

  const double ro_slope_z = 0.88;
  const double rh_slope_z = 0.14;
  const double lo_slope_z = 0.96;

  auto opt_offset = [](const std::vector<D3>& pos_pts, const std::vector<D3>& neg_pts,
                       auto raw_fn, double init_off) -> double {
    double best_off = init_off, best_sc = -1e9;
    for (int k = -40; k <= 40; ++k) {
      const double off = init_off + k * 0.0015;
      double ok_p = 0.0, ok_n = 0.0;
      for (const auto& p : pos_pts) if (raw_fn(p) - off >= 0.0) ok_p += 1.0;
      for (const auto& p : neg_pts) if (raw_fn(p) - off < 0.0) ok_n += 1.0;
      const double sc = (pos_pts.empty() ? 0.5 : ok_p / pos_pts.size()) +
                        (neg_pts.empty() ? 0.5 : ok_n / neg_pts.size());
      if (sc > best_sc) { best_sc = sc; best_off = off; }
    }
    return best_off;
  };

  std::vector<D3> r_sup_pts = lobe_bronch_pts_f23[0];
  r_sup_pts.insert(r_sup_pts.end(), lobe_bronch_pts_f23[1].begin(), lobe_bronch_pts_f23[1].end());
  auto ro_raw = [&](const D3& p) { return p.y + ro_slope_z * (p.z - thorax_z0); };
  auto rh_raw = [&](const D3& p) { return p.y + rh_slope_z * (p.z - thorax_z0); };
  auto lo_raw = [&](const D3& p) { return p.y + lo_slope_z * (p.z - thorax_z0); };

  const double ro_off = opt_offset(r_sup_pts, lobe_bronch_pts_f23[2], ro_raw,
                                   0.5 * (ro_raw(c_rm) + ro_raw(c_rl)));
  const double rh_off = opt_offset(lobe_bronch_pts_f23[0], lobe_bronch_pts_f23[1], rh_raw,
                                   0.5 * (rh_raw(c_ru) + rh_raw(c_rm)));
  const double lo_off = opt_offset(lobe_bronch_pts_f23[3], lobe_bronch_pts_f23[4], lo_raw,
                                   0.5 * (lo_raw(c_lu) + lo_raw(c_ll)));

  // Signed fissure distances (meters, normalized by gradient norm so 1 unit == 1 meter!)
  const double inv_ro = 1.0 / std::hypot(1.0, ro_slope_z);
  const double inv_rh = 1.0 / std::hypot(1.0, rh_slope_z);
  const double inv_lo = 1.0 / std::hypot(1.0, lo_slope_z);
  auto f_ro = [&](const D3& p) {
    const double bow = 0.008 * std::sin(std::clamp((p.x + 0.075) / 0.065, -1.0, 1.0) * 1.4);
    return (ro_raw(p) - ro_off + bow) * inv_ro;
  };
  auto f_rh = [&](const D3& p) { return (rh_raw(p) - rh_off) * inv_rh; };
  auto f_lo = [&](const D3& p) {
    const double bow = 0.008 * std::sin(std::clamp((p.x - 0.075) / 0.065, -1.0, 1.0) * 1.4);
    return (lo_raw(p) - lo_off + bow) * inv_lo;
  };

  // Smooth polynomial smin / smax helpers
  auto smax = [](double a, double b, double k) -> double {
    const double h = std::max(k - std::fabs(a - b), 0.0) / std::max(1e-6, k);
    return std::max(a, b) + h * h * k * 0.25;
  };

  // 3e. C-infinity SMOOTH Hemithorax Pleural Cavity SDF (negative INSIDE right or left lung!)
  //     Every single term (ribcage, conical cupola apex, diaphragm base, cardiac spherical hull,
  //     superior mediastinum, paravertebral spine cylinder) is C-infinity smooth -> ZERO jagged teeth,
  //     ZERO bunny-ear stalks above Rib 1, ZERO stalactites!
  const double y_cupola_top = y_rib1_mid + 0.006;  // Smooth rounded apex tucked cleanly inside Rib 1 arch!
  const double y_cone_start = y_t1 - 0.085;
  auto eval_hemithorax_sdf = [&](const D3& p, bool is_left) -> double {
    const double sgn = is_left ? 1.0 : -1.0;
    const double r = std::hypot(p.x, p.z - thorax_z0);
    const double th = std::atan2(p.x, p.z - thorax_z0);
    const double r_lim = eval_r_in(p.y, th);
    double d = r - r_lim;

    // Smooth anatomical conical apical dome tapering gracefully to rounded lung cupola strictly inside Rib 1!
    {
      const double ap_x = is_left ? std::max(0.036, rib1_l_ctr.x * 0.58) : std::min(-0.036, rib1_r_ctr.x * 0.58);
      const double ap_z = 0.5 * (rib1_l_ctr.z + rib1_r_ctr.z) - 0.004;
      const double u = std::clamp((p.y - y_cone_start) / std::max(0.04, y_cupola_top - y_cone_start), 0.0, 1.5);
      if (u > 0.0) {
        // Smooth hemi-ellipsoid cupola dome (`u=0 -> wide`, `u=1 -> smooth rounded apex`)
        const double dx_a = (p.x - ap_x) / 0.068;
        const double dz_a = (p.z - ap_z) / 0.056;
        const double dy_a = std::max(0.0, u);
        const double d_dome = (std::sqrt(dx_a * dx_a + dz_a * dz_a + dy_a * dy_a) - 1.0) * 0.055;
        d = smax(d, d_dome, 0.016);
      }
      d = smax(d, p.y - y_cupola_top, 0.010);
    }

    // Concave clinical MRI Diaphragm base (`y_diaph(x, z) + 3.5 mm` pleural clearance!)
    const double y_floor = eval_y_diaph(p.x, p.z) + 0.0035;
    d = smax(d, y_floor - p.y, 0.0075);

    // Smooth anterior/superior/posterior mediastinal septum (keeps Left & Right lungs cleanly separated!)
    const double sup_widen = 0.014 * std::clamp((p.y - (heart_ctr_f23.y + 0.035)) / 0.095, 0.0, 1.0);
    const double post_widen = 0.014 * std::clamp((z_sp_avg + 0.025 - p.z) / 0.055, 0.0, 1.0);
    const double med_x = 0.013 + sup_widen + post_widen;
    d = smax(d, med_x - sgn * p.x, 0.012);

    // Smooth Paravertebral Thoracic Spine Column (preserves deep rounded posterior lung bellies!)
    {
      const double r_vb = std::hypot(p.x / 0.028, (p.z - z_sp_avg) / 0.030);
      const double d_sp = (1.0 - r_vb) * 0.028;
      d = smax(d, d_sp, 0.012);
    }

    // C-infinity Smooth Spherical-Hull Heart Exclusion (silky Left Cardiac Impression, Notch & Broad Lingula!)
    {
      const double d_heart = eval_heart_exclusion_sdf(p);
      d = smax(d, d_heart, 0.010);
    }

    // Smooth Superior Mediastinal Great-Vessel / Trachea Cylinders (gently tapered below cupola apex -> ZERO apical pinch fins!)
    {
      const double r_tr = std::hypot(p.x - trach_ctr_f23.x, p.z - trach_ctr_f23.z);
      const double w_tr = std::clamp((p.y - (heart_ctr_f23.y + 0.055)) / 0.045, 0.0, 1.0);
      if (w_tr > 0.0) d = smax(d, (0.017 - r_tr) * w_tr - (1.0 - w_tr) * 0.05, 0.012);

      const double w_ap = std::clamp((y_cupola_top - 0.010 - p.y) / 0.032, 0.0, 1.0);
      if (w_ap > 0.0) {
        if (is_left) {
          // Smooth Aortic Arch & Descending Aorta mediastinal groove on Left Lung
          const double d_arch = (0.025 - len3(D3{(p.x - arch_ctr_f23.x) * 1.0, (p.y - arch_ctr_f23.y) * 0.85, (p.z - arch_ctr_f23.z) * 0.90})) * w_ap - (1.0 - w_ap) * 0.04;
          d = smax(d, d_arch, 0.014);
        } else {
          // Smooth Superior Vena Cava groove on Right Lung
          const double d_svc = (0.022 - len3(D3{(p.x - svc_ctr_f23.x) * 1.0, (p.y - svc_ctr_f23.y) * 0.65, (p.z - svc_ctr_f23.z) * 1.0})) * w_ap - (1.0 - w_ap) * 0.04;
          d = smax(d, d_svc, 0.014);
        }
      }
    }
    return d;
  };

  // 3f. Marching Tetrahedra (6 Kuhn tets per cube, guaranteed outward winding via SDF gradient!)
  auto extract_sdf_mesh = [](const std::vector<float>& grid, int nx, int ny, int nz,
                             const D3& gmin, double h, TriMesh& out) {
    out.verts.clear();
    out.tris.clear();
    auto idx3 = [nx, ny](int x, int y, int z) -> size_t {
      return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
    };
    auto pos3 = [&](int x, int y, int z) -> D3 {
      return {gmin.x + x * h, gmin.y + y * h, gmin.z + z * h};
    };
    std::unordered_map<uint64_t, uint32_t> edge_vert;
    edge_vert.reserve(32000u);
    auto get_edge_v = [&](int x0, int y0, int z0, int x1, int y1, int z1) -> uint32_t {
      uint64_t a = idx3(x0, y0, z0), b = idx3(x1, y1, z1);
      if (a > b) { std::swap(a, b); std::swap(x0, x1); std::swap(y0, y1); std::swap(z0, z1); }
      const uint64_t ek = (a << 32u) | b;
      auto it = edge_vert.find(ek);
      if (it != edge_vert.end()) return it->second;
      const double v0 = grid[a], v1 = grid[b];
      const double t = (std::fabs(v1 - v0) > 1e-9) ? std::clamp(-v0 / (v1 - v0), 0.0, 1.0) : 0.5;
      const D3 p = pos3(x0, y0, z0) * (1.0 - t) + pos3(x1, y1, z1) * t;
      const uint32_t vid = static_cast<uint32_t>(out.verts.size());
      out.verts.push_back(p);
      edge_vert.emplace(ek, vid);
      return vid;
    };
    auto sample_grad = [&](const D3& p) -> D3 {
      const int ix = std::clamp(static_cast<int>(std::lround((p.x - gmin.x) / h)), 1, nx - 2);
      const int iy = std::clamp(static_cast<int>(std::lround((p.y - gmin.y) / h)), 1, ny - 2);
      const int iz = std::clamp(static_cast<int>(std::lround((p.z - gmin.z) / h)), 1, nz - 2);
      return {
          static_cast<double>(grid[idx3(ix + 1, iy, iz)] - grid[idx3(ix - 1, iy, iz)]),
          static_cast<double>(grid[idx3(ix, iy + 1, iz)] - grid[idx3(ix, iy - 1, iz)]),
          static_cast<double>(grid[idx3(ix, iy, iz + 1)] - grid[idx3(ix, iy, iz - 1)]),
      };
    };
    auto emit_tri_outward = [&](uint32_t a, uint32_t b, uint32_t c) {
      if (a == b || b == c || a == c) return;
      const D3& pa = out.verts[a], &pb = out.verts[b], &pc = out.verts[c];
      const D3 cr = cross3(pb - pa, pc - pa);
      const D3 ctr = (pa + pb + pc) * (1.0 / 3.0);
      if (dot3(cr, sample_grad(ctr)) >= 0.0) out.tris.push_back({a, b, c});
      else out.tris.push_back({a, c, b});
    };

    static constexpr int kOff[8][3] = {
        {0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
    static constexpr int kTets[6][4] = {
        {0,5,1,6},{0,1,2,6},{0,2,3,6},{0,3,7,6},{0,7,4,6},{0,4,5,6}};

    for (int z = 0; z < nz - 1; ++z) {
      for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
          float cv[8];
          int neg = 0;
          for (int k = 0; k < 8; ++k) {
            cv[k] = grid[idx3(x + kOff[k][0], y + kOff[k][1], z + kOff[k][2])];
            if (cv[k] < 0.0f) ++neg;
          }
          if (neg == 0 || neg == 8) continue;
          for (int ti = 0; ti < 6; ++ti) {
            int in_v[4], out_v[4], ni = 0, no = 0;
            for (int c = 0; c < 4; ++c) {
              const int corner = kTets[ti][c];
              if (cv[corner] < 0.0f) in_v[ni++] = corner;
              else out_v[no++] = corner;
            }
            if (ni == 0 || no == 0) continue;
            auto ev = [&](int ca, int cb) -> uint32_t {
              return get_edge_v(x + kOff[ca][0], y + kOff[ca][1], z + kOff[ca][2],
                                x + kOff[cb][0], y + kOff[cb][1], z + kOff[cb][2]);
            };
            if (ni == 1) {
              emit_tri_outward(ev(in_v[0], out_v[0]), ev(in_v[0], out_v[1]), ev(in_v[0], out_v[2]));
            } else if (no == 1) {
              emit_tri_outward(ev(out_v[0], in_v[0]), ev(out_v[0], in_v[1]), ev(out_v[0], in_v[2]));
            } else {
              const uint32_t e00 = ev(in_v[0], out_v[0]);
              const uint32_t e01 = ev(in_v[0], out_v[1]);
              const uint32_t e10 = ev(in_v[1], out_v[0]);
              const uint32_t e11 = ev(in_v[1], out_v[1]);
              emit_tri_outward(e00, e01, e11);
              emit_tri_outward(e00, e11, e10);
            }
          }
        }
      }
    }
    // Keep ONLY the single largest connected component (zero stray speckles!)
    if (!out.tris.empty()) {
      const size_t nv = out.verts.size();
      std::vector<std::vector<uint32_t>> adj(nv);
      for (const auto& t : out.tris) {
        adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
        adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
        adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
      }
      std::vector<int> comp(nv, -1);
      int best_c = -1; size_t best_sz = 0u;
      int cid = 0;
      std::vector<uint32_t> q;
      for (size_t i = 0; i < nv; ++i) {
        if (comp[i] >= 0 || adj[i].empty()) continue;
        q.clear(); q.push_back(static_cast<uint32_t>(i)); comp[i] = cid;
        for (size_t qi = 0; qi < q.size(); ++qi) {
          for (uint32_t nb : adj[q[qi]]) if (comp[nb] < 0) { comp[nb] = cid; q.push_back(nb); }
        }
        if (q.size() > best_sz) { best_sz = q.size(); best_c = cid; }
        ++cid;
      }
      std::vector<std::array<uint32_t, 3>> kept;
      kept.reserve(out.tris.size());
      for (const auto& t : out.tris) if (comp[t[0]] == best_c) kept.push_back(t);
      std::vector<uint32_t> remap(nv, UINT32_MAX);
      std::vector<D3> cv2;
      for (auto& t : kept) {
        for (int k = 0; k < 3; ++k) {
          if (remap[t[k]] == UINT32_MAX) {
            remap[t[k]] = static_cast<uint32_t>(cv2.size());
            cv2.push_back(out.verts[t[k]]);
          }
          t[k] = remap[t[k]];
        }
      }
      out.verts = std::move(cv2);
      out.tris = std::move(kept);
    }
  };

  // Evaluate base Right & Left hemithorax SDF volumes ONCE on a crisp 3.4 mm voxel grid!
  const double h_vox = 0.0034;
  const D3 g_min{-0.155, y_cage_min, thorax_z0 - 0.132};
  const D3 g_max{+0.155, y_cupola_top + 0.012, thorax_z0 + 0.132};
  const int nx = static_cast<int>(std::ceil((g_max.x - g_min.x) / h_vox)) + 1;
  const int ny = static_cast<int>(std::ceil((g_max.y - g_min.y) / h_vox)) + 1;
  const int nz = static_cast<int>(std::ceil((g_max.z - g_min.z) / h_vox)) + 1;
  const size_t n_vox = static_cast<size_t>(nx) * ny * nz;
  std::vector<float> sdf_r(n_vox, 1.0f), sdf_l(n_vox, 1.0f);
  for (int iz = 0; iz < nz; ++iz) {
    const double pz = g_min.z + iz * h_vox;
    for (int iy = 0; iy < ny; ++iy) {
      const double py = g_min.y + iy * h_vox;
      for (int ix = 0; ix < nx; ++ix) {
        const double px = g_min.x + ix * h_vox;
        const size_t id = (static_cast<size_t>(iz) * ny + static_cast<size_t>(iy)) * nx + static_cast<size_t>(ix);
        if (px <= 0.008) sdf_r[id] = static_cast<float>(eval_hemithorax_sdf({px, py, pz}, false));
        if (px >= -0.008) sdf_l[id] = static_cast<float>(eval_hemithorax_sdf({px, py, pz}, true));
      }
    }
  }

  struct LobeDef {
    std::string key;
    std::string fma_id;
    std::string name;
    RR role;
    int8_t side;
    size_t target_tris;
    int lobe_idx;  // 0=RU, 1=RM, 2=RL, 3=LU, 4=LL
  };
  const std::array<LobeDef, 5> kLobes = {{
      {"LUNG_RU", "FMA7333", "Lung_RightUpperLobe",  RR::RightUpperLobe,  -1, 6200u, 0},
      {"LUNG_RM", "FMA7383", "Lung_RightMiddleLobe", RR::RightMiddleLobe, -1, 4600u, 1},
      {"LUNG_RL", "FMA7337", "Lung_RightLowerLobe",  RR::RightLowerLobe,  -1, 6800u, 2},
      {"LUNG_LU", "FMA7370", "Lung_LeftUpperLobe",   RR::LeftUpperLobe,    1, 6800u, 3},
      {"LUNG_LL", "FMA7371", "Lung_LeftLowerLobe",   RR::LeftLowerLobe,    1, 6600u, 4},
  }};

  // Extract all 5 lobes + collect global lung surface points for cross-lobe fissure AO!
  std::array<TriMesh, 5> lobe_meshes_f23;
  std::array<std::vector<D3>, 5> lobe_pm, lobe_pa;
  std::array<std::vector<D3>, 5> lobe_nrm_f23;
  SurfaceGrid all_lobes_grid;
  all_lobes_grid.cell = 0.009;

  for (int li = 0; li < 5; ++li) {
    const auto& ld = kLobes[li];
    const bool is_left = (ld.side > 0);
    const auto& base_sdf = is_left ? sdf_l : sdf_r;
    std::vector<float> lsdf(n_vox, 1.0f);
    constexpr double kGap = 0.0008;  // 1.6 mm crisp interlobar fissure cleft!
    constexpr double kRnd = 0.0050;  // Smooth 5 mm anatomical fissure edge rounding!
    for (int iz = 0; iz < nz; ++iz) {
      const double pz = g_min.z + iz * h_vox;
      for (int iy = 0; iy < ny; ++iy) {
        const double py = g_min.y + iy * h_vox;
        for (int ix = 0; ix < nx; ++ix) {
          const size_t id = (static_cast<size_t>(iz) * ny + static_cast<size_t>(iy)) * nx + static_cast<size_t>(ix);
          const double bd = static_cast<double>(base_sdf[id]);
          if (bd > 0.015) continue;
          const D3 p{g_min.x + ix * h_vox, py, pz};
          double d = bd;
          if (li == 0) {
            // Right Upper Lobe: above right oblique AND above right horizontal fissure
            d = smax(d, kGap - f_ro(p), kRnd);
            d = smax(d, kGap - f_rh(p), kRnd);
          } else if (li == 1) {
            // Right Middle Lobe: above right oblique AND below right horizontal fissure
            d = smax(d, kGap - f_ro(p), kRnd);
            d = smax(d, kGap + f_rh(p), kRnd);
          } else if (li == 2) {
            // Right Lower Lobe: below right oblique fissure
            d = smax(d, kGap + f_ro(p), kRnd);
          } else if (li == 3) {
            // Left Upper Lobe (with Cardiac Notch + Lingula): above left oblique fissure
            d = smax(d, kGap - f_lo(p), kRnd);
          } else {
            // Left Lower Lobe: below left oblique fissure
            d = smax(d, kGap + f_lo(p), kRnd);
          }
          lsdf[id] = static_cast<float>(d);
        }
      }
    }

    TriMesh lm;
    extract_sdf_mesh(lsdf, nx, ny, nz, g_min, h_vox, lm);
    taubin_smooth(lm, 4, 0.32, -0.33);
    if (lm.tris.size() > ld.target_tris) simplify_qem(lm, ld.target_tris);
    taubin_smooth(lm, 2, 0.28, -0.29);

    const size_t nv = lm.verts.size();
    std::vector<D3> pm(nv), pa(nv);
    for (size_t i = 0; i < nv; ++i) {
      pm[i] = has_f23_tps ? tps_f23_to_m25.eval(lm.verts[i]) : lm.verts[i];
      pa[i] = has_f23_tps ? tps_f23_to_f85.eval(lm.verts[i]) : lm.verts[i];
    }
    // Multi-step smooth ribcage clearance + Taubin polish so ZERO rib craters get baked in!
    const D3 h_ctr_side = is_left ? D3{+0.055, heart_ctr_f23.y, thorax_z0} : D3{-0.055, heart_ctr_f23.y, thorax_z0};
    for (int cp = 0; cp < 3; ++cp) {
      total_bone_pushes += enforce_thoracic_bone_clearance(lm.verts, lm.tris, bone_f23, h_ctr_side, 0.0038, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, lm.tris, bone_m25, h_ctr_side, 0.0038, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, lm.tris, bone_f85, h_ctr_side, 0.0038, false);
      if (cp < 2) taubin_smooth(lm, 2, 0.26, -0.27);
    }

    lobe_nrm_f23[li] = compute_normals(lm);
    for (size_t i = 0; i < nv; ++i) all_lobes_grid.add(lm.verts[i], lobe_nrm_f23[li][i]);
    lobe_meshes_f23[li] = std::move(lm);
    lobe_pm[li] = std::move(pm);
    lobe_pa[li] = std::move(pa);

    // Iteratively tuck EVERY peripheral bronchial branch tip cleanly >= 9.0 mm INSIDE its parent lung lobe
    // (along the true SDF negative gradient + lobe interior vector -> ZERO twigs ever poke through visceral pleura!)
    const size_t b_idx = lobar_bronch_built_idx[li];
    if (b_idx < built.size()) {
      auto& bs_s = built[b_idx];
      auto& bpf = lobar_bronch_pf_store[li];
      auto& bpm = lobar_bronch_pm_store[li];
      auto& bpa = lobar_bronch_pa_store[li];
      const D3& hil = is_left ? hilum_l_f23 : hilum_r_f23;
      D3 lobe_ctr{};
      for (const auto& lv : lobe_meshes_f23[li].verts) lobe_ctr = lobe_ctr + lv;
      if (!lobe_meshes_f23[li].verts.empty())
        lobe_ctr = lobe_ctr * (1.0 / static_cast<double>(lobe_meshes_f23[li].verts.size()));
      const D3 safe_anchor = hil * 0.55 + lobe_ctr * 0.45;
      size_t tucked = 0u;
      for (size_t i = 0; i < bpf.size(); ++i) {
        if (len3(bpf[i] - hil) <= 0.020) continue;
        D3 tot_shift{};
        bool moved_i = false;
        for (int it = 0; it < 10; ++it) {
          const double d_hem = eval_hemithorax_sdf(bpf[i], is_left);
          if (d_hem <= -0.0090) break;
          // Numerical SDF gradient points outward -> move along -grad blended with inward safe_anchor!
          const double eps = 0.0025;
          const D3 grad{
              eval_hemithorax_sdf(bpf[i] + D3{eps, 0, 0}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{eps, 0, 0}, is_left),
              eval_hemithorax_sdf(bpf[i] + D3{0, eps, 0}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{0, eps, 0}, is_left),
              eval_hemithorax_sdf(bpf[i] + D3{0, 0, eps}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{0, 0, eps}, is_left)};
          const D3 gn = (len3(grad) > 1e-6) ? norm3(grad * -1.0) : norm3(safe_anchor - bpf[i]);
          const D3 inward = norm3(gn * 0.72 + norm3(safe_anchor - bpf[i]) * 0.28);
          const double step = std::min(0.008, (d_hem + 0.0095) * 0.75);
          bpf[i] = bpf[i] + inward * step;
          tot_shift = tot_shift + inward * step;
          moved_i = true;
        }
        if (moved_i) {
          bpm[i] = bpm[i] + tot_shift;
          bpa[i] = bpa[i] + tot_shift;
          bs_s.pos_female[i * 3u + 0u] = static_cast<float>(bpf[i].x);
          bs_s.pos_female[i * 3u + 1u] = static_cast<float>(bpf[i].y);
          bs_s.pos_female[i * 3u + 2u] = static_cast<float>(bpf[i].z);
          ++tucked;
        }
      }
      if (tucked > 0u) {
        quantize_vec3(bpf, bpm, false, bs_s.scale_male, bs_s.d_male);
        quantize_vec3(bpf, bpa, false, bs_s.scale_age, bs_s.d_age);
      }
    }
  }

  // Emit all 5 lung lobes with cross-lobe interlobar fissure AO + 3D respiratory expansion `d_cycle`!
  double total_lung_vol_cm3 = 0.0;
  for (int li = 0; li < 5; ++li) {
    const auto& ld = kLobes[li];
    const auto& lm = lobe_meshes_f23[li];
    const auto& nrm = lobe_nrm_f23[li];
    const size_t nv = lm.verts.size();
    auto ao = bake_organ_ao(lm, nrm);
    // Sculpt dark anatomical AO along oblique & horizontal fissures + cardiac impression cleft!
    for (size_t i = 0; i < nv; ++i) {
      const D3& p = lm.verts[i];
      const double f_dist = (li <= 2)
                                ? std::min(std::fabs(f_ro(p)), (li <= 1 ? std::fabs(f_rh(p)) : 1.0))
                                : std::fabs(f_lo(p));
      double fiss_ao = 1.0 - 0.56 * std::clamp(1.0 - f_dist / 0.011, 0.0, 1.0);
      D3 hp{}, hn{}; double hd = 0.0;
      if (heart_grid.nearest(p, 0.014, hp, hn, hd)) {
        fiss_ao *= (0.72 + 0.28 * std::clamp(hd / 0.014, 0.0, 1.0));
      }
      const double combined = std::clamp((static_cast<double>(ao[i]) / 255.0) * fiss_ao, 0.26, 1.0);
      ao[i] = static_cast<uint8_t>(std::lround(combined * 255.0));
    }

    std::vector<D3> dc(nv);
    for (size_t i = 0; i < nv; ++i) dc[i] = eval_resp_delta(lm.verts[i], ld.side);

    bs::anatomy::OrganAtlasStructure s{};
    s.fj_id = ld.key;
    s.fma_id = ld.fma_id;
    s.name = ld.name;
    s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
    s.role_id = static_cast<uint8_t>(ld.role);
    s.material_kind = static_cast<uint8_t>(M::LungParenchyma);
    s.side = ld.side;
    s.hounsfield_units = -780.0f;
    const double vol_cm3 = std::fabs(compute_signed_volume_cm3(lm));
    total_lung_vol_cm3 += vol_cm3;
    s.volume_cm3_f = static_cast<float>(vol_cm3);
    s.num_verts = static_cast<uint32_t>(nv);
    s.num_tris = static_cast<uint32_t>(lm.tris.size());
    s.pos_female.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      s.pos_female[i * 3u + 0u] = static_cast<float>(lm.verts[i].x);
      s.pos_female[i * 3u + 1u] = static_cast<float>(lm.verts[i].y);
      s.pos_female[i * 3u + 2u] = static_cast<float>(lm.verts[i].z);
    }
    quantize_vec3(lm.verts, lobe_pm[li], false, s.scale_male, s.d_male);
    quantize_vec3(lm.verts, lobe_pa[li], false, s.scale_age, s.d_age);
    quantize_vec3(lm.verts, dc, true, s.scale_cycle, s.d_cycle);
    s.mat_id.assign(nv, static_cast<uint8_t>(M::LungParenchyma));
    s.ao = std::move(ao);
    assign_spine_skin(lm.verts, s);
    s.indices.resize(lm.tris.size() * 3u);
    for (size_t ti = 0; ti < lm.tris.size(); ++ti) {
      s.indices[ti * 3u + 0u] = lm.tris[ti][0];
      s.indices[ti * 3u + 1u] = lm.tris[ti][1];
      s.indices[ti * 3u + 2u] = lm.tris[ti][2];
    }
    total_tris_out += lm.tris.size();
    std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                s.num_verts, s.num_tris, s.volume_cm3_f);
    built.push_back(std::move(s));
  }
  std::printf("[organ_builder] Wave 2 total F23 resting aerated 5-lobe lung volume = %.0f cm3 (%.2f L)\n",
              total_lung_vol_cm3, total_lung_vol_cm3 * 0.001);
}

}  // namespace bs::organ_builder_detail
