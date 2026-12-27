// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomical bone landmark extraction and the six regional bone-anchored 3D
 * thin-plate spline stage (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

std::vector<D3> extract_bone_landmarks(const std::vector<D3>& pts, int mode,
                                        int8_t side_hint) {
  std::vector<D3> lm;
  if (pts.empty()) return lm;
  D3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0 / static_cast<double>(pts.size()));
  lm.push_back(ctr);

  auto extremal = [&](const D3& dir, double frac) -> D3 {
    double pmin = 1e18, pmax = -1e18;
    for (const auto& p : pts) {
      const double pr = dot3(p, dir);
      pmin = std::min(pmin, pr);
      pmax = std::max(pmax, pr);
    }
    const double thr = pmax - frac * std::max(1e-4, pmax - pmin);
    D3 s{};
    size_t c = 0u;
    for (const auto& p : pts) {
      if (dot3(p, dir) >= thr) { s = s + p; ++c; }
    }
    return (c > 0u) ? (s * (1.0 / static_cast<double>(c))) : ctr;
  };

  if (mode == 0) {
    return lm;  // Centroid only  - zero noisy off-axis flips on small/vertebral bones!
  }

  if (mode == 1) {
    // Strictly monotonic longitudinal slices along canonical anatomical bone axis
    D3 bmin{1e18,1e18,1e18}, bmax{-1e18,-1e18,-1e18};
    for (const auto& p : pts) {
      bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
      bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
      bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
    }
    const D3 sp = bmax - bmin;
    const D3 ax = (sp.y >= sp.x && sp.y >= sp.z) ? D3{0,1,0} : ((sp.x >= sp.z) ? D3{1,0,0} : D3{0,0,1});
    const double p0 = dot3(bmin, ax), p1 = dot3(bmax, ax);
    lm.clear();
    for (double f : {0.05, 0.25, 0.50, 0.75, 0.95}) {
      const double target = p0 + f * (p1 - p0);
      const double band = 0.07 * std::max(1e-4, p1 - p0);
      D3 s{};
      size_t c = 0u;
      for (const auto& p : pts) {
        if (std::fabs(dot3(p, ax) - target) <= band) { s = s + p; ++c; }
      }
      if (c > 0u) lm.push_back(s * (1.0 / static_cast<double>(c)));
      else lm.push_back(ctr);
    }
    return lm;
  }

  if (mode == 3) {
    // Ribs: well-ordered posterior/anterior/lateral curve anchors
    lm.push_back(extremal({0, 0, -1}, 0.10));
    lm.push_back(extremal({0, 0,  1}, 0.10));
    if (side_hint != 0) lm.push_back(extremal({static_cast<double>(side_hint), 0, 0}, 0.10));
    return lm;
  }

  // mode == 2 (Broad irregular bones: Head, Jaw, Sternum, Sacrum, Pelvis, Scapula)
  const std::array<D3, 6> dirs{{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}}};
  for (const auto& d : dirs) lm.push_back(extremal(d, 0.10));
  return lm;
}

/// Fits the six regional bone-anchored 3D thin-plate splines onto the three
/// reference CT skeletons, rejecting anatomically inconsistent landmarks.
bool Builder::fit_regional_tps() {
  // 4. Build 6 Regional Bone-Anchored 3D Thin-Plate Splines for (F23, M25, F85)
  auto bone_in_tps = [](const std::string& bn, int tps_id) -> bool {
    const bool is_L = bn.size() >= 2u && bn.compare(bn.size() - 2u, 2u, "_L") == 0;
    const bool is_R = bn.size() >= 2u && bn.compare(bn.size() - 2u, 2u, "_R") == 0;
    const bool is_cerv = (bn.size() == 2u && bn[0] == 'C');
    const bool is_thor = (bn.size() >= 2u && bn[0] == 'T' && std::isdigit(static_cast<unsigned char>(bn[1])));
    const bool is_lumb = (bn.size() == 2u && bn[0] == 'L');
    const bool is_rib = bn.rfind("Rib", 0) == 0;
    const bool is_hand = bn.rfind("Hand", 0) == 0;
    const bool is_foot = bn.rfind("Foot", 0) == 0 || bn.rfind("Cal_", 0) == 0 || bn.rfind("Tal_", 0) == 0 ||
                         bn.rfind("Cub_", 0) == 0 || bn.rfind("Nav_", 0) == 0;
    const bool is_arm = bn.rfind("Humerus_", 0) == 0 || bn.rfind("Radius_", 0) == 0 || bn.rfind("Ulna_", 0) == 0;
    const bool is_sh = bn.rfind("Clavicula_", 0) == 0 || bn.rfind("Scapula_", 0) == 0;
    const bool is_leg = bn.rfind("Femur_", 0) == 0 || bn.rfind("Patella_", 0) == 0 ||
                        bn.rfind("Tibia_", 0) == 0 || bn.rfind("Fibula_", 0) == 0;
    const bool is_pelv = bn.rfind("Pelvis_", 0) == 0;

    switch (tps_id) {
      case 0:  // HeadNeck
        return bn == "Head" || bn == "Jaw" || bn == "Hyoid" || bn == "Sternum" || is_cerv ||
               bn == "T1" || bn == "T2" || bn == "T3" || is_sh ||
               bn == "Rib1_L" || bn == "Rib1_R" || bn == "Rib2_L" || bn == "Rib2_R";
      case 1:  // TrunkCore
        return bn == "C6" || bn == "C7" || is_thor || is_lumb || bn == "Sacrum" || bn == "Sternum" ||
               is_rib || is_pelv || is_sh;
      case 2:  // UpperLimbL (+ ipsilateral torso bridge!)
        return bn == "Sternum" || bn == "C6" || bn == "C7" ||
               (is_thor && bn != "T11" && bn != "T12") ||
               (is_L && (is_rib || is_sh || is_arm || is_hand));
      case 3:  // UpperLimbR (+ ipsilateral torso bridge!)
        return bn == "Sternum" || bn == "C6" || bn == "C7" ||
               (is_thor && bn != "T11" && bn != "T12") ||
               (is_R && (is_rib || is_sh || is_arm || is_hand));
      case 4:  // LowerLimbL (+ pelvis/sacrum/lumbar bridge!)
        return bn == "L3" || bn == "L4" || bn == "L5" || bn == "Sacrum" ||
               (is_L && (is_pelv || is_leg || is_foot));
      case 5:  // LowerLimbR (+ pelvis/sacrum/lumbar bridge!)
        return bn == "L3" || bn == "L4" || bn == "L5" || bn == "Sacrum" ||
               (is_R && (is_pelv || is_leg || is_foot));
    }
    return false;
  };

  size_t matched_bones_total = 0u;
  for (const auto& [os_name, bp_pts] : bp_bones) {
    if (os_f23.count(os_name) && os_m25.count(os_name) && os_f85.count(os_name)) ++matched_bones_total;
  }
  std::printf("[myology_builder] Matched %zu BP3D <-> OpenSkeleton reference bones!\n", matched_bones_total);

  for (int tid = 0; tid < 6; ++tid) {
    std::vector<D3> s_lm, tf_lm, tm_lm, ta_lm;
    for (const auto& [os_name, bp_pts] : bp_bones) {
      if (!bone_in_tps(os_name, tid)) continue;
      auto itf = os_f23.find(os_name);
      auto itm = os_m25.find(os_name);
      auto ita = os_f85.find(os_name);
      if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
      const int mode = bone_landmark_mode(os_name);
      const int8_t bside = (os_name.size() >= 2u && os_name.compare(os_name.size() - 2u, 2u, "_L") == 0)
                               ? 1
                               : ((os_name.size() >= 2u && os_name.compare(os_name.size() - 2u, 2u, "_R") == 0) ? -1 : 0);
      auto l_s = extract_bone_landmarks(bp_pts, mode, bside);
      auto l_f = extract_bone_landmarks(itf->second, mode, bside);
      auto l_m = extract_bone_landmarks(itm->second, mode, bside);
      auto l_a = extract_bone_landmarks(ita->second, mode, bside);
      if (l_s.size() != l_f.size() || l_s.size() != l_m.size() || l_s.size() != l_a.size()) continue;
      // Bone-centroid consistency filter: reject any surface pole whose displacement deviates > 55mm from its own bone centroid!
      auto c_of = [](const std::vector<D3>& v) {
        D3 s{}; for (const auto& p : v) s = s + p; return s * (1.0 / std::max<size_t>(1u, v.size()));
      };
      const D3 bone_d_f = c_of(itf->second) - c_of(bp_pts);
      for (size_t k = 0; k < l_s.size(); ++k) {
        if (len3((l_f[k] - l_s[k]) - bone_d_f) > 0.055) continue;
        bool too_close = false;
        for (const auto& prev : s_lm) {
          if (len3(l_s[k] - prev) < 0.020) { too_close = true; break; }
        }
        if (too_close) continue;
        s_lm.push_back(l_s[k]);
        tf_lm.push_back(l_f[k]);
        tm_lm.push_back(l_m[k]);
        ta_lm.push_back(l_a[k]);
      }
    }
    const double lam = 3.0e-3;
    const bool ok = tps_f23[tid].fit(s_lm, tf_lm, lam) &&
                    tps_m25[tid].fit(s_lm, tm_lm, lam) &&
                    tps_f85[tid].fit(s_lm, ta_lm, lam);
    double rms_mm = 0.0, max_w = 0.0;
    for (const auto& wi : tps_f23[tid].w) max_w = std::max(max_w, len3(wi));
    for (size_t k = 0; k < s_lm.size(); ++k) {
      const double e = len3(tps_f23[tid].eval(s_lm[k]) - tf_lm[k]);
      rms_mm += e * e;
    }
    rms_mm = std::sqrt(rms_mm / std::max<size_t>(1u, s_lm.size())) * 1000.0;
    std::printf("[myology_builder] TPS region %d: landmarks=%zu, fit=%d, F23 RMS=%.2f mm, max|w|=%.2f\n",
                tid, s_lm.size(), ok ? 1 : 0, rms_mm, max_w);
    if (debug_tps && (tid == 2 || tid == 4)) {
      std::printf("  --- Outliers in TPS %d (landmarks=%zu) ---\n", tid, s_lm.size());
      for (size_t k = 0; k < s_lm.size(); ++k) {
        const D3 dk = tf_lm[k] - s_lm[k];
        if (len3(tps_f23[tid].w[k]) > 1.5) {
          std::printf("    lm[%3zu] src=(%+.3f,%+.3f,%+.3f) dst=(%+.3f,%+.3f,%+.3f) d=(%+.3f,%+.3f,%+.3f) |w|=%.2f\n",
                      k, s_lm[k].x, s_lm[k].y, s_lm[k].z, tf_lm[k].x, tf_lm[k].y, tf_lm[k].z, dk.x, dk.y, dk.z, len3(tps_f23[tid].w[k]));
        }
      }
      // Also probe local TPS Jacobian around FJ1468M (shoulder) or FJ1421M (knee)!
      const std::string probe_el = (tid == 2) ? "FJ1468M" : "FJ1421M";
      TriMesh pm;
      if (load_bp3d_obj(obj_dir / (probe_el + ".obj"), pm)) {
        double max_ratio = 0.0;
        D3 bu0{}, bu1{}, au0{}, au1{};
        for (const auto& t : pm.tris) {
          for (int e = 0; e < 3; ++e) {
            const D3 a = pm.verts[t[e]], b = pm.verts[t[(e + 1) % 3]];
            const double d0 = len3(b - a);
            if (d0 < 1e-4) continue;
            const D3 ta = tps_f23[tid].eval(a), tb = tps_f23[tid].eval(b);
            const double d1 = len3(tb - ta);
            if (d1 / d0 > max_ratio) { max_ratio = d1 / d0; bu0 = a; bu1 = b; au0 = ta; au1 = tb; }
          }
        }
        std::printf("  PROBE %s: max_edge_stretch=%.2fx | raw=(%+.3f,%+.3f,%+.3f)->(%+.3f,%+.3f,%+.3f) [%.1fmm] => tps=(%+.3f,%+.3f,%+.3f)->(%+.3f,%+.3f,%+.3f) [%.1fmm]\n",
                    probe_el.c_str(), max_ratio, bu0.x, bu0.y, bu0.z, bu1.x, bu1.y, bu1.z, len3(bu1-bu0)*1000.0,
                    au0.x, au0.y, au0.z, au1.x, au1.y, au1.z, len3(au1-au0)*1000.0);
      }
    }
    if (!ok) {
      std::fprintf(stderr, "[myology_builder] TPS fit failed for region %d!\n", tid);
      return false;
    }
  }

  return true;
}

}  // namespace bs::myology_builder_detail
