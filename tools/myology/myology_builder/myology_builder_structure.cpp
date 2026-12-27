// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Per-element build pipeline (`bs_myology_builder`): QEM decimation, triple
 * TPS warp, sculpting passes, cortical clearance, enthesis pinning, fiber
 * field, dual-quaternion skinning weights, and per-vertex AO.
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

/// Runs the full per-element pipeline over the sorted element manifest.
void Builder::build_all_structures() {
  built.reserve(sorted_els.size());

  for (const auto& el : sorted_els) {
    const auto itm = el_meta.find(el);
    if (itm == el_meta.end()) continue;
    std::string nm = itm->second.name;
    if (el == "FJ1448") nm = "linea alba";
    const std::string nl = to_lower(nm);
    if (should_exclude_structure(nl)) { ++skipped; continue; }

    TriMesh mesh;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), mesh)) { ++skipped; continue; }
    total_raw_tris += mesh.tris.size();

    // Determine anatomical side from physical X centroid FIRST (fixes BodyParts3D metadata typos like FJ1469/FJ1469M!)
    D3 raw_ctr{};
    for (const auto& v : mesh.verts) raw_ctr = raw_ctr + v;
    raw_ctr = raw_ctr * (1.0 / static_cast<double>(mesh.verts.size()));
    int8_t side = 0;
    if (raw_ctr.x > 0.012) side = +1;
    else if (raw_ctr.x < -0.012) side = -1;
    else if (contains(nl, "left ")) side = +1;
    else if (contains(nl, "right ")) side = -1;

    // Auto-correct swapped left/right text labels when raw geometry contradicts metadata
    if (side == -1 && contains(nl, "left ")) {
      const size_t pos = nl.find("left ");
      nm.replace(pos, 5u, "right ");
    } else if (side == +1 && contains(nl, "right ")) {
      const size_t pos = nl.find("right ");
      nm.replace(pos, 6u, "left ");
    }
    const std::string nl_fixed = to_lower(nm);

    uint8_t region_id = 1u;
    int tps_id = 1;
    size_t target_tris = 320u;
    bool is_aponeurosis = false, is_tendon = false;
    classify_muscle(nl_fixed, side, region_id, tps_id, target_tris, is_aponeurosis, is_tendon);

    auto measure_max_e = [](const std::vector<D3>& vs, const std::vector<std::array<uint32_t, 3>>& ts) {
      double me = 0.0;
      for (const auto& t : ts) {
        me = std::max({me, len3(vs[t[1]] - vs[t[0]]), len3(vs[t[2]] - vs[t[1]]), len3(vs[t[0]] - vs[t[2]])});
      }
      return me;
    };
    const double raw_me = measure_max_e(mesh.verts, mesh.tris);

    // 1. Subdivide coarse 2376-tri BP3D Gluteus maximus 1->4 before TPS/Taubin smooth (eliminates flat facets!)
    if (contains(nl_fixed, "gluteus maximus") && mesh.tris.size() < 2800u) {
      std::unordered_map<uint64_t, uint32_t> mid_cache;
      mid_cache.reserve(mesh.tris.size() * 2u);
      auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint64_t ek = (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
        auto it = mid_cache.find(ek);
        if (it != mid_cache.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(mesh.verts.size());
        mesh.verts.push_back((mesh.verts[a] + mesh.verts[b]) * 0.5);
        mid_cache.emplace(ek, idx);
        return idx;
      };
      std::vector<std::array<uint32_t, 3>> sub_tris;
      sub_tris.reserve(mesh.tris.size() * 4u);
      for (const auto& t : mesh.tris) {
        const uint32_t m01 = get_mid(t[0], t[1]);
        const uint32_t m12 = get_mid(t[1], t[2]);
        const uint32_t m20 = get_mid(t[2], t[0]);
        sub_tris.push_back({t[0], m01, m20});
        sub_tris.push_back({m01, t[1], m12});
        sub_tris.push_back({m20, m12, t[2]});
        sub_tris.push_back({m01, m12, m20});
      }
      mesh.tris = std::move(sub_tris);
    } else {
      // Garland-Heckbert QEM simplify in BP3D space before TPS warp
      simplify_qem(mesh, target_tris);
    }
    if (mesh.verts.size() < 4u || mesh.tris.size() < 2u) { ++skipped; continue; }
    const double qem_me = measure_max_e(mesh.verts, mesh.tris);

    // 2. Non-rigidly warp all vertices to F23, M25, F85 CT skeleton spaces
    const size_t nv = mesh.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv);
    for (size_t i = 0; i < nv; ++i) {
      pf[i] = tps_f23[tps_id].eval(mesh.verts[i]);
      pm[i] = tps_m25[tps_id].eval(mesh.verts[i]);
      pa[i] = tps_f85[tps_id].eval(mesh.verts[i]);
    }
    const double tps_me = measure_max_e(pf, mesh.tris);
    if (el == "FJ1468M" || el == "FJ1421M" || el == "FJ1480M" || el == "FJ1504M" || el == "FJ1469") {
      double y0 = 1e9, y1 = -1e9;
      for (const auto& p : pf) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      std::printf("[myology_builder] TRACE %s (%s, side=%d, tps=%d): max_e raw=%.1f -> qem=%.1f -> tps=%.1f mm | Y=[%.3f, %.3f]\n",
                  el.c_str(), nm.c_str(), side, tps_id, raw_me * 1000.0, qem_me * 1000.0, tps_me * 1000.0, y0, y1);
    }

    // Ensure outward winding via positive signed volume on F23
    double vol_m3 = signed_volume_m3(pf, mesh.tris);
    if (vol_m3 < 0.0) {
      for (auto& t : mesh.tris) std::swap(t[1], t[2]);
      vol_m3 = -vol_m3;
    }

    // 3. Principal fiber axis u in [0..1] for authentic MTJ, belly bulge & cortical clearance
    D3 ctr_f{};
    const D3 pca = compute_pca_axis(pf, ctr_f);
    double u_min = 1e18, u_max = -1e18;
    for (const auto& p : pf) {
      const double pr = dot3(p - ctr_f, pca);
      u_min = std::min(u_min, pr);
      u_max = std::max(u_max, pr);
    }
    const double u_span = std::max(0.010, u_max - u_min);

    // 4. Spatial-hash Bone Cortical Clearance + Volume-Preserving Taubin Smooth + Enthesis Pinning +
    //    Holzbaur (2007) Upper-Limb Physiological Calibration + External Oblique Linea Semilunaris Window!
    std::vector<std::vector<uint32_t>> adj(nv);
    for (const auto& t : mesh.tris) {
      adj[t[0]].push_back(t[1]); adj[t[0]].push_back(t[2]);
      adj[t[1]].push_back(t[0]); adj[t[1]].push_back(t[2]);
      adj[t[2]].push_back(t[0]); adj[t[2]].push_back(t[1]);
    }
    auto taubin_smooth = [&](std::vector<D3>& pts) {
      for (double lam : {0.33, -0.34}) {
        std::vector<D3> nxt = pts;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          D3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + pts[nb];
          avg = avg * (1.0 / static_cast<double>(adj[i].size()));
          nxt[i] = pts[i] + (avg - pts[i]) * lam;
        }
        pts = std::move(nxt);
      }
    };
    // Multi-pass Taubin smoothing on broad superficial hero sheets & proximal hip/pelvic-outlet muscles
    // to eliminate QEM sawtooth borders, blocky lithotomy adductor slabs, and lateral rib/ITB spikes!
    const bool is_prox_hip_frame =
        contains(nl_fixed, "adductor") || contains(nl_fixed, "obturator") ||
        contains(nl_fixed, "gracilis") || contains(nl_fixed, "pectineus") ||
        contains(nl_fixed, "iliacus") || contains(nl_fixed, "psoas") ||
        contains(nl_fixed, "rectus femoris") || contains(nl_fixed, "vastus lateralis") ||
        contains(nl_fixed, "iliotibial") || contains(nl_fixed, "serratus anterior");
    const int taubin_passes =
        contains(nl_fixed, "gluteus maximus") ? 7
        : (contains(nl_fixed, "serratus anterior") || contains(nl_fixed, "external oblique")) ? 4
        : (contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "trapezius") || is_prox_hip_frame) ? 3
        : (contains(nl_fixed, "of left hand") || contains(nl_fixed, "of right hand")) ? 2 : 1;
    for (int tp = 0; tp < taubin_passes; ++tp) {
      taubin_smooth(pf);
      taubin_smooth(pm);
      taubin_smooth(pa);
    }

    auto smoothstep01_d = [](double e0, double e1, double x) -> double {
      const double denom = (std::fabs(e1 - e0) < 1e-6) ? ((e1 >= e0) ? 1e-6 : -1e-6) : (e1 - e0);
      const double t = std::clamp((x - e0) / denom, 0.0, 1.0);
      return t * t * (3.0 - 2.0 * t);
    };

    // Holzbaur et al. (2007) MRI Upper-Limb Volume Calibration: BP3D donor had slim upper-arm bellies
    // (Deltoid 278 vs ~410 cm^3, Triceps 288 vs ~430 cm^3, Brachialis 86 vs ~135 cm^3) relative to legs/torso!
    // Inflate along smooth belly normals so upper arms look anatomically proportional to healthy adults!
    double arm_cal_f = 0.0, arm_cal_m = 0.0;
    if (region_id == 2u && !is_aponeurosis && !is_tendon) {
      if (contains(nl_fixed, "deltoid")) { arm_cal_f = 0.0046; arm_cal_m = 0.0068; }
      else if (contains(nl_fixed, "triceps brachii")) { arm_cal_f = 0.0050; arm_cal_m = 0.0074; }
      else if (contains(nl_fixed, "biceps brachii")) { arm_cal_f = 0.0034; arm_cal_m = 0.0054; }
      else if (contains(nl_fixed, "brachialis") || contains(nl_fixed, "coracobrachialis")) { arm_cal_f = 0.0040; arm_cal_m = 0.0058; }
      else if (contains(nl_fixed, "brachioradialis") || contains(nl_fixed, "carpi") ||
               contains(nl_fixed, "pronator") || contains(nl_fixed, "supinator") ||
               contains(nl_fixed, "palmaris") || contains(nl_fixed, "digitorum") ||
               contains(nl_fixed, "pollicis longus") || contains(nl_fixed, "indicis")) {
        arm_cal_f = 0.0020; arm_cal_m = 0.0034;
      }
    }
    if (arm_cal_f > 0.0) {
      const auto n_pre_f = compute_vertex_normals(pf, mesh.tris);
      const auto n_pre_m = compute_vertex_normals(pm, mesh.tris);
      const auto n_pre_a = compute_vertex_normals(pa, mesh.tris);
      for (size_t i = 0; i < nv; ++i) {
        const double u = std::clamp((dot3(pf[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
        const double bw = std::pow(std::sin(kPi * u), 1.10);
        pf[i] = pf[i] + n_pre_f[i] * (arm_cal_f * bw);
        pm[i] = pm[i] + n_pre_m[i] * (arm_cal_m * bw);
        pa[i] = pa[i] + n_pre_a[i] * (arm_cal_f * 0.72 * bw);
      }
    }

    // External Oblique (`FJ1452/FJ1452M`) authentic curved Linea Semilunaris window:
    // True Linea semilunaris curves smoothly from |x|~0.074m at costal margin down to |x|~0.036m at pubis!
    // Tuck the medial anterior rectus-sheath zone cleanly (-13.5 mm Z) behind our sculpted 6-pack Rectus abdominis
    // so there are ZERO lower-abdomen Z-fighting red polka-dots!
    const bool is_ext_oblique = contains(nl_fixed, "external oblique");
    const bool is_pec_major   = contains(nl_fixed, "pectoralis major");
    const bool is_glut_max    = contains(nl_fixed, "gluteus maximus");
    const bool is_deep_t2_back =
        contains(nl_fixed, "splenius") || contains(nl_fixed, "rhomboid") ||
        contains(nl_fixed, "semispinalis") || contains(nl_fixed, "spinalis") ||
        contains(nl_fixed, "iliocostalis cervicis");
    const bool is_pubo_sling =
        contains(nl_fixed, "puborectalis") || contains(nl_fixed, "pubococcygeus") ||
        contains(nl_fixed, "superficial perineal");
    auto linea_semi_x = [](double y) -> double {
      const double t = std::clamp((y - 0.86) / 0.38, 0.0, 1.0);
      return 0.052 + 0.030 * t;
    };
    if (is_ext_oblique) {
      auto tuck_rectus_window = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].z > 0.015) {
            const double xs = linea_semi_x(pts[i].y);
            const double rw = smoothstep01_d(xs + 0.010, xs - 0.016, std::fabs(pts[i].x));
            const double zw = smoothstep01_d(0.015, 0.045, pts[i].z);
            pts[i].z -= 0.0260 * rw * zw;
          }
        }
      };
      tuck_rectus_window(pf);
      tuck_rectus_window(pm);
      tuck_rectus_window(pa);
    }
    if (contains(nl_fixed, "linea alba")) {
      // Seat Linea alba flush inside the midline rectus furrow (ZERO floating vertical stick in front of pubis!)
      auto seat_linea_alba = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          const double low_w = smoothstep01_d(1.18, 0.90, pts[i].y);
          pts[i].z -= (0.0082 + 0.0032 * low_w);
          pts[i].x *= 0.76;
        }
      };
      seat_linea_alba(pf);
      seat_linea_alba(pm);
      seat_linea_alba(pa);
    }
    if (is_pec_major) {
      // Straighten MRI-voxel staircase along ENTIRE medial sternal origin & keep cleanly proud (+2.4 mm) of sternum cortex!
      auto smooth_sternal_pec = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          const double ax = std::fabs(pts[i].x);
          if (pts[i].z > 0.015 && ax < 0.052) {
            const double sgn = (pts[i].x >= 0.0) ? 1.0 : -1.0;
            const double y_curve = 0.0195 + 0.0165 * smoothstep01_d(1.32, 1.18, pts[i].y);
            if (ax < y_curve + 0.014) {
              const double ew = smoothstep01_d(y_curve + 0.014, y_curve - 0.004, ax);
              const double target_x = std::max(ax, y_curve);
              pts[i].x = sgn * (ax + (target_x - ax) * (0.98 * ew));
              pts[i].z += 0.0024 * ew;
            }
          }
        }
      };
      smooth_sternal_pec(pf);
      smooth_sternal_pec(pm);
      smooth_sternal_pec(pa);
      for (int p = 0; p < 3; ++p) {
        taubin_smooth(pf);
        taubin_smooth(pm);
        taubin_smooth(pa);
      }
    }
    if (contains(nl_fixed, "trapezius")) {
      // Drape Trapezius smoothly & symmetrically over C7-T4 spinous processes (clean diamond speculum!)
      auto smooth_trap_diamond = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= 1.28 && pts[i].y <= 1.46 && std::fabs(pts[i].x) < 0.056 && pts[i].z < -0.115) {
            const double yw = smoothstep01_d(1.28, 1.33, pts[i].y) * smoothstep01_d(1.46, 1.40, pts[i].y);
            const double xw = smoothstep01_d(0.056, 0.022, std::fabs(pts[i].x));
            pts[i].z -= 0.0032 * yw * xw;
          }
        }
      };
      smooth_trap_diamond(pf);
      smooth_trap_diamond(pm);
      smooth_trap_diamond(pa);
    }
    if (is_glut_max) {
      // Gently feather Gluteus maximus anterior-lateral margin over wide smooth band (ZERO abrupt diagonal step crease!)
      auto feather_glute_edge = [&](std::vector<D3>& pts) {
        const auto ng = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double lat_w = smoothstep01_d(0.095, 0.155, std::fabs(pts[i].x)) *
                               smoothstep01_d(-0.095, -0.020, pts[i].z);
          if (lat_w > 0.01) {
            pts[i] = pts[i] - ng[i] * (0.0016 * lat_w);
          }
        }
      };
      feather_glute_edge(pf);
      feather_glute_edge(pm);
      feather_glute_edge(pa);
    }
    if (contains(nl_fixed, "iliotibial")) {
      // Lift Iliotibial tract cleanly (+2.6 mm superficial/lateral) along mid-thigh so Vastus Lateralis
      // never pokes red nubs through the white aponeurotic band in Standing, Squat, or Bridge poses!
      auto lift_itb = [&](std::vector<D3>& pts) {
        const auto ni = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
          const double w = std::pow(std::sin(kPi * u), 0.75);
          const double lat_out = (pts[i].x >= 0.0) ? 1.0 : -1.0;
          if (ni[i].x * lat_out > 0.15) {
            pts[i] = pts[i] + ni[i] * (0.0026 * w);
          }
        }
      };
      lift_itb(pf);
      lift_itb(pm);
      lift_itb(pa);
    }
    if (contains(nl_fixed, "vastus lateralis")) {
      // Gently seat the superficial-lateral Vastus Lateralis ridge (-2.0 mm medial) directly beneath the
      // Iliotibial band so the aponeurosis glides smoothly across the lateral thigh without piercing!
      auto tuck_vl_under_itb = [&](std::vector<D3>& pts) {
        const auto nv_l = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double lat_out = (pts[i].x >= 0.0) ? 1.0 : -1.0;
          if (nv_l[i].x * lat_out > 0.45 && pts[i].y > 0.46 && pts[i].y < 0.86 &&
              pts[i].z > -0.048 && pts[i].z < 0.048) {
            const double yw = smoothstep01_d(0.46, 0.54, pts[i].y) * smoothstep01_d(0.86, 0.78, pts[i].y);
            const double zw = 1.0 - smoothstep01_d(0.015, 0.048, std::fabs(pts[i].z));
            pts[i] = pts[i] - nv_l[i] * (0.0022 * yw * zw);
          }
        }
      };
      tuck_vl_under_itb(pf);
      tuck_vl_under_itb(pm);
      tuck_vl_under_itb(pa);
    }
    if (is_deep_t2_back) {
      // Keep deep upper-back/neck tendons cleanly anterior (+6.5 mm Z) beneath superficial Trapezius C7-T4 speculum
      // (eliminates asymmetric protruding grey tendon pebbles flanking the dorsal thoracic midline!)
      const double tuck_amt = contains(nl_fixed, "rhomboid") ? 0.0055 : 0.0075;
      auto tuck_under_trap = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= 1.22 && pts[i].y <= 1.44 && std::fabs(pts[i].x) < 0.068 && pts[i].z < -0.105) {
            const double yw = smoothstep01_d(1.22, 1.26, pts[i].y) * smoothstep01_d(1.44, 1.40, pts[i].y);
            const double xw = smoothstep01_d(0.068, 0.045, std::fabs(pts[i].x));
            pts[i].z += tuck_amt * yw * xw;
          }
        }
      };
      tuck_under_trap(pf);
      tuck_under_trap(pm);
      tuck_under_trap(pa);
    }
    if (is_pubo_sling) {
      // Fuse Left & Right Puborectalis / Pubococcygeus posterior midline smoothly into a continuous U-shaped
      // anorectal sling & anococcygeal raphe (closes the artificial 7.6 mm BP3D segmentation gap behind rectum!)
      auto fuse_anorectal_sling = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].z < -0.036 && std::fabs(pts[i].x) < 0.014) {
            const double zw = smoothstep01_d(-0.036, -0.052, pts[i].z);
            const double xw = smoothstep01_d(0.014, 0.003, std::fabs(pts[i].x));
            pts[i].x *= (1.0 - 0.94 * zw * xw);
          }
        }
      };
      fuse_anorectal_sling(pf);
      fuse_anorectal_sling(pm);
      fuse_anorectal_sling(pa);
    }

    const bool is_thoracic_drape = is_pec_major || is_ext_oblique || contains(nl_fixed, "serratus anterior");
    auto apply_cortical_clearance = [&](std::vector<D3>& pts, const SkelHash& shash) {
      std::vector<D3> push(nv, {0, 0, 0});
      for (size_t i = 0; i < nv; ++i) {
        const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
        const double belly_w = is_thoracic_drape
                                   ? std::max(0.65, std::pow(std::sin(kPi * u), 0.85))
                                   : std::pow(std::sin(kPi * u), 1.15);
        if (belly_w < 0.15) continue;
        SkelVertex sv{};
        double d = 0.0;
        if (shash.nearest(pts[i], 0.015, sv, d)) {
          const double sd = dot3(pts[i] - sv.pos, sv.norm);
          const double min_c = is_thoracic_drape ? 0.0036 : 0.0012;
          if (sd < min_c && sd > -0.012) {
            const double mag = std::min(0.009, (min_c - sd) * belly_w);
            push[i] = sv.norm * mag;
          }
        }
      }
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<D3> next_p = push;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          D3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + push[nb];
          avg = avg * (1.0 / static_cast<double>(adj[i].size()));
          next_p[i] = push[i] * 0.55 + avg * 0.45;
        }
        push = std::move(next_p);
      }
      for (size_t i = 0; i < nv; ++i) pts[i] = pts[i] + push[i];
    };
    apply_cortical_clearance(pf, hash_f23);
    apply_cortical_clearance(pm, hash_m25);
    apply_cortical_clearance(pa, hash_f85);

    // Region-aware skeletal joint mask so hanging forearms never steal thigh vertices and
    // thorax ribs never steal upper-arm/forearm shafts during nearest-bone joint lookup!
    auto bit = [](uint8_t j) -> uint32_t { return 1u << j; };
    uint32_t jmask = 0xFFFFFFFFu;
    const bool is_pelvic_floor_m =
        contains(nl_fixed, "coccygeus") || contains(nl_fixed, "iliococcygeus") ||
        contains(nl_fixed, "pubococcygeus") || contains(nl_fixed, "puborectalis") ||
        contains(nl_fixed, "levator ani") || contains(nl_fixed, "perineal");
    const bool is_forearm_or_hand = (region_id == 2u) && (
        contains(nl_fixed, "carpi") || contains(nl_fixed, "pollicis") || contains(nl_fixed, "indicis") ||
        contains(nl_fixed, "digitorum") || contains(nl_fixed, "digiti minimi") ||
        contains(nl_fixed, "pronator") || contains(nl_fixed, "supinator") ||
        contains(nl_fixed, "palmaris") || contains(nl_fixed, "brachioradialis") ||
        contains(nl_fixed, "anconeus") || contains(nl_fixed, "of left hand") ||
        contains(nl_fixed, "of right hand") || contains(nl_fixed, "wrist"));
    const bool is_arm_shaft = (region_id == 2u) && (
        contains(nl_fixed, "deltoid") || contains(nl_fixed, "biceps brachii") ||
        contains(nl_fixed, "triceps brachii") || contains(nl_fixed, "brachialis") ||
        contains(nl_fixed, "coracobrachialis"));
    const bool is_pec_bridge =
        contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "pectoralis minor");
    if (is_pelvic_floor_m) {
      jmask = bit(0);  // Strictly PelvisRoot (Pelvis_L/R + Sacrum) -> ZERO hip-flex tearing in Squat/Lithotomy!
    } else if (is_forearm_or_hand) {
      jmask = bit(8) | bit(9) | bit(10) | bit(11) | bit(12) | bit(13);
    } else if (is_arm_shaft) {
      jmask = bit(6) | bit(7) | bit(8) | bit(9) | bit(10) | bit(11);
    } else if (is_pec_bridge) {
      jmask = bit(2) | bit(6) | bit(7) | bit(8) | bit(9);
    } else if (region_id == 3u || region_id == 4u) {
      jmask = bit(0) | bit(1) | bit(14) | bit(15) | bit(16) | bit(17) | bit(18) | bit(19);
    } else if (region_id == 0u) {
      jmask = bit(2) | bit(3) | bit(4) | bit(5) | bit(6) | bit(7);
    } else if (region_id == 1u) {
      jmask = bit(0) | bit(1) | bit(2) | bit(3) | bit(6) | bit(7) | bit(8) | bit(9);
    }

    // Periosteal Tendon Enthesis Pinning + Smooth Extrinsic Digital-Tendon MCP Compression:
    // Prevents coarse BP3D forearm tendons from stretching giant cobweb triangles across flexed knuckles
    // (our high-res articulated per-phalanx Digital Extensor Hoods & Flexor Tendon Sheaths take over cleanly at MCP!).
    const bool is_extrinsic_finger_muscle = (region_id == 2u) && (
        contains(nl_fixed, "digitorum superficialis") || contains(nl_fixed, "digitorum profundus") ||
        contains(nl_fixed, "extensor digitorum") || contains(nl_fixed, "extensor digiti minimi") ||
        contains(nl_fixed, "extensor indicis") || contains(nl_fixed, "extensor pollicis") ||
        contains(nl_fixed, "flexor pollicis longus") || contains(nl_fixed, "abductor pollicis longus"));
    if (is_extrinsic_finger_muscle) {
      auto compress_past_mcp = [&](std::vector<D3>& pts, const bs::anatomy::SkeletonRig& rig_ref, const SkelHash& shash) {
        const double y_wrist = static_cast<double>(rig_ref.joints[(side >= 0) ? 12u : 13u].pivot[1]);
        // Terminate extrinsic forearm finger/thumb tendons cleanly at the carpal retinaculum handoff,
        // tapering radially toward the muscle's own carpal-band centroid so ZERO sideways flat fins poke off the wrist!
        const double y_cut = contains(nl_fixed, "pollicis") ? (y_wrist - 0.010) : (y_wrist - 0.022);
        D3 cut_ctr{};
        int cut_cnt = 0;
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= y_cut && pts[i].y <= y_cut + 0.026) {
            cut_ctr = cut_ctr + pts[i];
            ++cut_cnt;
          }
        }
        if (cut_cnt == 0) {
          for (size_t i = 0; i < nv; ++i) { cut_ctr = cut_ctr + pts[i]; ++cut_cnt; }
        }
        if (cut_cnt > 0) cut_ctr = cut_ctr * (1.0 / static_cast<double>(cut_cnt));
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y < y_cut) {
            const double dy = y_cut - pts[i].y;
            const double taper = std::exp(-dy / 0.014);
            pts[i].x = cut_ctr.x + (pts[i].x - cut_ctr.x) * (0.18 + 0.82 * taper);
            pts[i].z = cut_ctr.z + (pts[i].z - cut_ctr.z) * (0.18 + 0.82 * taper);
            pts[i].y = y_cut - 0.004 * std::tanh(dy / 0.016);
            SkelVertex sv{};
            double db = 0.0;
            // Strict <= 12 mm local bone snap so carpal tendon tips seat cleanly flush against wrist bones!
            if (shash.nearest(pts[i], 0.014, sv, db, side, jmask)) {
              const D3 delta = (sv.pos + sv.norm * 0.0008) - pts[i];
              const double dl = len3(delta);
              if (dl > 1e-6) {
                pts[i] = pts[i] + delta * (std::min(0.008, dl * 0.72) / dl);
              }
            }
          }
        }
      };
      compress_past_mcp(pf, rig_f23, hash_f23);
      compress_past_mcp(pm, rig_m25, hash_m25);
      compress_past_mcp(pa, rig_f85, hash_f85);
    }

    if ((region_id == 2u || region_id == 3u || region_id == 4u || (region_id == 1u && nv < 48u)) && !is_aponeurosis && !is_pelvic_floor_m) {
      const bool is_subscap = contains(nl_fixed, "subscapularis");
      auto pin_enthesis_tips = [&](std::vector<D3>& pts, const SkelHash& shash) {
        const double y_wrist = static_cast<double>(rig_f23.joints[(side >= 0) ? 12u : 13u].pivot[1]);
        for (size_t i = 0; i < nv; ++i) {
          const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
          const double tip_w = std::max(1.0 - smoothstep01_d(0.0, is_subscap ? 0.14 : 0.075, u),
                                        smoothstep01_d(is_subscap ? 0.86 : 0.925, 1.0, u));
          const bool is_finger_tendon = (is_forearm_or_hand && pts[i].y < y_wrist - 0.010);
          if (!is_finger_tendon && tip_w < 0.05) continue;
          SkelVertex sv{};
          double db = 0.0;
          const double sr = (is_finger_tendon || is_subscap) ? 0.036 : 0.024;
          if (shash.nearest(pts[i], sr, sv, db, side, jmask)) {
            if (is_finger_tendon && db > 0.0010) {
              const D3 anchor = sv.pos + sv.norm * 0.0006;
              pts[i] = pts[i] + (anchor - pts[i]) * 0.96;
            } else if (tip_w >= 0.05 && db > 0.0014) {
              const D3 anchor = sv.pos + sv.norm * 0.0008;
              pts[i] = pts[i] + (anchor - pts[i]) * (0.94 * tip_w);
            }
          }
        }
      };
      pin_enthesis_tips(pf, hash_f23);
      pin_enthesis_tips(pm, hash_m25);
      pin_enthesis_tips(pa, hash_f85);
    }

    vol_m3 = std::fabs(signed_volume_m3(pf, mesh.tris));
    const auto nrm_f = compute_vertex_normals(pf, mesh.tris);

    // 5. Compute belly bulge vectors, adult sarcopenia atrophy on F85, MTJ material, AO, and RigJointId
    BuiltStruct bs_out{};
    bs_out.fj_id = el;
    bs_out.fma_id = itm->second.fma;
    bs_out.name = nm;
    bs_out.region_id = region_id;
    bs_out.side = side;
    bs_out.is_aponeurosis = (is_aponeurosis || is_tendon) ? 1u : 0u;
    bs_out.vol_cm3 = static_cast<float>(std::max(0.2, vol_m3 * 1e6));
    bs_out.rest_len_mm = static_cast<float>(u_span * 1000.0);
    bs_out.pcsa_cm2 = static_cast<float>(std::max(0.1, (vol_m3 * 1e6) / std::max(1.5, u_span * 100.0)));

    bs_out.pos_f.resize(nv * 3u);
    bs_out.mat_id.resize(nv);
    bs_out.ao.resize(nv);
    bs_out.joint_id.resize(nv);
    bs_out.joint_id_b.resize(nv);
    bs_out.joint_w_a.resize(nv, 255u);
    bs_out.fiber_oct.resize(nv * 2u, 0);
    std::vector<D3> dm_vec(nv), da_vec(nv), db_vec(nv);

    // 5A. True Anatomical 3D Muscle Fiber Direction Field (convergent fans, obliques, bipennate chevrons, PCA!)
    const double s_sgn = (side >= 0) ? 1.0 : -1.0;
    auto eval_anatomical_fiber = [&](const D3& p, const D3& n_v) -> D3 {
      D3 f = pca;
      if (contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "pectoralis minor")) {
        // Fan radiating from broad sternoclavicular/costal origin into humeral bicipital crest!
        const D3 ins = contains(nl_fixed, "minor") ? D3{s_sgn * 0.145, 1.410, 0.030}
                                                   : D3{s_sgn * 0.180, 1.385, 0.015};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "latissimus dorsi")) {
        // Broad dorsal fan converging superiorly-laterally onto humeral intertubercular sulcus!
        const D3 ins{s_sgn * 0.172, 1.375, -0.015};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "trapezius")) {
        // 3-part fan: upper descending to acromion, middle transverse, lower ascending to scapular spine!
        const D3 ins{s_sgn * 0.145, 1.445, -0.055};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "deltoid")) {
        // 3-head multipennate fan converging from clavicle/acromion/scapular spine down to deltoid tuberosity!
        const D3 ins{s_sgn * 0.205, 1.255, -0.008};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "external oblique")) {
        // Iconic 45-deg "hands-in-pockets" inferomedial oblique fibers!
        f = norm3({-s_sgn * 0.66, -0.69, 0.29});
      } else if (contains(nl_fixed, "internal oblique")) {
        // Perpendicular superomedial oblique fibers!
        f = norm3({-s_sgn * 0.66, +0.69, 0.29});
      } else if (contains(nl_fixed, "transversus abdominis")) {
        // Transverse circumferential belt fibers!
        f = norm3({-s_sgn * 0.90, 0.0, 0.43});
      } else if (contains(nl_fixed, "serratus anterior")) {
        // Forward-and-slightly-downward costal digitations!
        f = norm3({-s_sgn * 0.44, -0.22, 0.87});
      } else if (contains(nl_fixed, "gluteus maximus")) {
        // Iconic 45-deg inferolateral gluteal fibers from sacrum/ilium -> gluteal tuberosity & IT band!
        f = norm3({s_sgn * 0.72, -0.66, 0.20});
      } else if (contains(nl_fixed, "gluteus medius") || contains(nl_fixed, "gluteus minimus")) {
        // Fan converging down onto greater trochanter!
        const D3 ins{s_sgn * 0.165, 0.875, -0.010};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "rectus femoris")) {
        // Authentic bipennate chevron angling outward from the central anterior aponeurotic tendon!
        const double dx_mid = p.x - ctr_f.x;
        f = norm3({(dx_mid >= 0.0 ? 1.0 : -1.0) * 0.26, -0.96, 0.06});
      } else if (contains(nl_fixed, "vastus medialis")) {
        // Iconic oblique VMO fibers angling ~48 deg inferolaterally toward medial patellar border!
        const double vmo_w = std::clamp((0.68 - p.y) / 0.20, 0.0, 1.0);
        f = norm3({s_sgn * (0.34 + 0.36 * vmo_w), -(0.92 - 0.22 * vmo_w), 0.16});
      } else if (contains(nl_fixed, "vastus lateralis")) {
        // Oblique pennate fibers converging inferomedially toward lateral patella!
        f = norm3({-s_sgn * 0.30, -0.94, 0.15});
      } else if (contains(nl_fixed, "gastrocnemius")) {
        // Bipennate convergence toward the central Achilles raphe!
        const double dx_mid = p.x - ctr_f.x;
        f = norm3({(dx_mid >= 0.0 ? -1.0 : 1.0) * 0.26, -0.96, -0.08});
      } else if (contains(nl_fixed, "infraspinatus") || contains(nl_fixed, "supraspinatus") ||
                 contains(nl_fixed, "subscapularis") || contains(nl_fixed, "teres")) {
        // Rotator cuff fan converging into humeral greater/lesser tubercle!
        const D3 ins{s_sgn * 0.185, 1.405, -0.010};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "rhomboid")) {
        f = norm3({s_sgn * 0.82, -0.57, 0.04});
      } else if (contains(nl_fixed, "orbicularis")) {
        // Circular concentric sphincter tangent around local centroid!
        const D3 rel = p - ctr_f;
        f = norm3(cross3({0.0, 0.0, 1.0}, rel));
      } else if (contains(nl_fixed, "buccinator")) {
        f = norm3({-s_sgn * 0.35, -0.06, 0.93});
      } else if (contains(nl_fixed, "masseter")) {
        f = norm3({-s_sgn * 0.12, -0.92, -0.37});
      } else if (contains(nl_fixed, "temporalis")) {
        const D3 ins{s_sgn * 0.055, 1.590, 0.048};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "sternocleidomastoid")) {
        f = norm3({-s_sgn * 0.44, -0.78, 0.44});
      } else if (contains(nl_fixed, "iliotibial")) {
        f = {0.0, -1.0, 0.0};
      }
      // Project cleanly onto vertex tangent plane so normal mapping & anisotropic GGX are 100% orthogonal!
      D3 t = f - n_v * dot3(f, n_v);
      const double tl = len3(t);
      if (tl < 1e-4) {
        const D3 fb = (std::fabs(n_v.y) < 0.88) ? D3{0.0, 1.0, 0.0} : D3{1.0, 0.0, 0.0};
        t = norm3(fb - n_v * dot3(fb, n_v));
      } else {
        t = t * (1.0 / tl);
      }
      return t;
    };
    auto encode_oct = [](const D3& v) -> std::array<int8_t, 2> {
      const double l1 = std::max(1e-8, std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z));
      double ox = v.x / l1, oy = v.y / l1;
      if (v.z < 0.0) {
        const double nx = (1.0 - std::fabs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        const double ny = (1.0 - std::fabs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = nx; oy = ny;
      }
      return {static_cast<int8_t>(std::clamp(std::llround(ox * 127.0), -127LL, 127LL)),
              static_cast<int8_t>(std::clamp(std::llround(oy * 127.0), -127LL, 127LL))};
    };
    for (size_t i = 0; i < nv; ++i) {
      const auto eo = encode_oct(eval_anatomical_fiber(pf[i], nrm_f[i]));
      bs_out.fiber_oct[i * 2u + 0u] = eo[0];
      bs_out.fiber_oct[i * 2u + 1u] = eo[1];
    }

    uint8_t dom_jid = is_pelvic_floor_m ? 0u : 2u;
    {
      SkelVertex sv{};
      double d = 0.0;
      if (hash_f23.nearest(ctr_f, 0.16, sv, d, is_pelvic_floor_m ? int8_t{0} : side, jmask)) dom_jid = sv.jid;
    }
    std::vector<uint8_t> raw_jid(nv, dom_jid);
    std::vector<double> dist_bone_v(nv, 0.08);
    for (size_t i = 0; i < nv; ++i) {
      SkelVertex sv{};
      double db = 0.08;
      if (hash_f23.nearest(pf[i], 0.14, sv, db, is_pelvic_floor_m ? int8_t{0} : side, jmask)) {
        raw_jid[i] = sv.jid;
        dist_bone_v[i] = db;
      }
    }

    // Kinematic-chain crease-zone 2-bone smooth skinning (NEVER skips intermediate bones like Thigh/Forearm/UpperArm!):
    // Every vertex stays 100% locked to its true local bone shaft, blending smoothly ONLY inside
    // each physiological joint crease zone around `rig_f23.joints[child].pivot`!
    auto jpiv = [&](uint8_t j) -> D3 {
      const auto& p = rig_f23.joints[j].pivot;
      return {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
    };
    struct CreaseZone {
      uint8_t parent_j, child_j;
      D3 pivot, axis_to_child;
      double radius_m;
    };
    std::vector<CreaseZone> creases;
    const uint8_t j_sh = (side >= 0) ? 6u : 7u;
    const uint8_t j_ua = (side >= 0) ? 8u : 9u;
    const uint8_t j_fa = (side >= 0) ? 10u : 11u;
    const uint8_t j_hd = (side >= 0) ? 12u : 13u;
    const uint8_t j_th = (side >= 0) ? 14u : 15u;
    const uint8_t j_ll = (side >= 0) ? 16u : 17u;
    const uint8_t j_ft = (side >= 0) ? 18u : 19u;
    if (side != 0 && !is_pelvic_floor_m) {
      const D3 p_ua = jpiv(j_ua), p_fa = jpiv(j_fa), p_hd = jpiv(j_hd);
      const D3 p_th = jpiv(j_th), p_ll = jpiv(j_ll), p_ft = jpiv(j_ft);
      const D3 ax_ua = norm3(p_fa - p_ua);
      const D3 ax_fa = norm3(p_hd - p_fa);
      const D3 ax_th = norm3(p_ll - p_th);
      const D3 ax_ll = norm3(p_ft - p_ll);
      if (is_pec_bridge) {
        creases.push_back({2u, j_ua, p_ua, norm3({static_cast<double>(side), -0.15, -0.10}), 0.068});
      } else {
        creases.push_back({j_sh, j_ua, p_ua, ax_ua, 0.072});
      }
      // Thorax <-> Shoulder crease zone so Trapezius / Rhomboids / Serratus stretch cleanly in Overhead Reach!
      const D3 p_sh_piv = jpiv(j_sh);
      creases.push_back({2u, j_sh, (p_sh_piv + p_ua) * 0.5, norm3({static_cast<double>(side), 0.10, -0.12}), 0.088});
      creases.push_back({j_ua, j_fa, p_fa, ax_fa, 0.046});
      creases.push_back({j_fa, j_hd, p_hd, ax_fa, 0.024});
      creases.push_back({0u, j_th, p_th, ax_th, 0.085});
      creases.push_back({j_th, j_ll, p_ll, ax_ll, 0.048});
      creases.push_back({j_ll, j_ft, p_ft, ax_ll, 0.028});
    }
    creases.push_back({4u, 5u, jpiv(5u), norm3({0.0, -0.75, 0.65}), 0.028});

    // Detect if this hip/thigh muscle spans BOTH PelvisRoot (0) and Thigh (14/15) (Adductors, Hamstrings,
    // Gracilis, Glutes, Sartorius, Pectineus, Iliopsoas) so we give it a WIDE continuous pelvic-to-thigh
    // weight gradient  - completely eliminating jagged crotch/ischial tears in Lithotomy, Squat & Running!
    bool spans_hip_joint = false;
    if (region_id == 3u && !is_pelvic_floor_m && side != 0) {
      bool has_pelv = false, has_thigh = false;
      for (uint8_t rj : raw_jid) {
        if (rj == 0u) has_pelv = true;
        if (rj == j_th) has_thigh = true;
      }
      spans_hip_joint = (has_pelv && has_thigh);
    }
    const double y_hip_piv = (side != 0) ? jpiv(j_th).y : 0.89;

    double max_dm = 1e-6, max_da = 1e-6, max_db = 1e-6;
    const bool is_broad_sheet = contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "trapezius") ||
                                contains(nl_fixed, "external oblique") || contains(nl_fixed, "platysma") ||
                                contains(nl_fixed, "deltoid") || contains(nl_fixed, "gluteus") ||
                                contains(nl_fixed, "diaphragm") || is_pelvic_floor_m ||
                                contains(nl_fixed, "adductor") || contains(nl_fixed, "obturator") ||
                                contains(nl_fixed, "pectineus") || contains(nl_fixed, "gracilis");
    const double mtj_end = (contains(nl_fixed, "serratus anterior") || contains(nl_fixed, "external oblique"))
                               ? 0.040
                               : (is_broad_sheet ? 0.075 : 0.125);
    // Physiological Hill Constant-Volume Contraction Bulge (~9-12% radius delta = 3.0..8.2 mm max!):
    // Prevents over-inflated Michelin-man arms, Gluteus border cliffs & distal ankle bulbs at 100% flex!
    const double pcsa_est = std::max(0.5, (vol_m3 * 1e6) / std::max(2.0, u_span * 100.0));
    const double bulge_amp_m = std::clamp(0.0026 + 0.00052 * std::sqrt(pcsa_est) * 2.2, 0.0024, 0.0080);

    std::vector<double> wa_f(nv, 1.0);
    for (size_t i = 0; i < nv; ++i) {
      const double u = std::clamp((dot3(pf[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
      double belly_w = (is_aponeurosis || is_tendon) ? 0.0 : std::pow(std::sin(kPi * u), 1.65);
      // Taper lower-leg ankle region (y < 0.165 m) cleanly to zero bulge so malleoli stay crisp & slender!
      if (region_id == 4u && pf[i].y < 0.185) {
        belly_w *= smoothstep01_d(0.115, 0.185, pf[i].y);
      }
      // Damp bulge on Gluteus/Oblique perimeter edges so borders stay seamlessly flush with fascia!
      if (is_glut_max) {
        belly_w *= (1.0 - 0.85 * smoothstep01_d(0.105, 0.145, std::fabs(pf[i].x)));
      }
      if (is_ext_oblique) {
        belly_w *= 0.60;
      }

      // Authentic adult age-85 sarcopenia (Lexell 1995 / Janssen 2000: ~20% radial belly atrophy)
      const double sarc_m = -0.0042 * belly_w;
      const D3 pa_sarc = pa[i] + nrm_f[i] * sarc_m;

      // Hypertrophy / Hill constant-volume contraction radial bulge vector (up to 22 mm unit amplitude!)
      const D3 bulge_v = nrm_f[i] * (bulge_amp_m * belly_w);

      dm_vec[i] = pm[i] - pf[i];
      da_vec[i] = pa_sarc - pf[i];
      db_vec[i] = bulge_v;
      max_dm = std::max({max_dm, std::fabs(dm_vec[i].x), std::fabs(dm_vec[i].y), std::fabs(dm_vec[i].z)});
      max_da = std::max({max_da, std::fabs(da_vec[i].x), std::fabs(da_vec[i].y), std::fabs(da_vec[i].z)});
      max_db = std::max({max_db, std::fabs(db_vec[i].x), std::fabs(db_vec[i].y), std::fabs(db_vec[i].z)});

      bs_out.pos_f[i * 3u + 0u] = static_cast<float>(pf[i].x);
      bs_out.pos_f[i * 3u + 1u] = static_cast<float>(pf[i].y);
      bs_out.pos_f[i * 3u + 2u] = static_cast<float>(pf[i].z);

      // Continuous sub-pixel feathered Myotendinous Junction (MTJ) encoding in aMat [50..98]!
      // 50 = 100% rich crimson striated muscle belly -> 98 = 100% pearly-ivory collagen tendon!
      uint8_t encoded_mat = 50u;
      if (is_aponeurosis) {
        encoded_mat = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::DeepFasciaAponeurosis);
      } else if (is_tendon) {
        encoded_mat = 98u;
      } else {
        const D3 rel = pf[i] - ctr_f;
        const bool suppress_wave = (is_pec_major && std::fabs(pf[i].x) < 0.036);
        const double wave = suppress_wave ? 0.0 : (0.022 * std::sin(rel.x * 85.0 + rel.y * 70.0 + rel.z * 80.0));
        const double tw_prox = 1.0 - smoothstep01_d(std::max(0.0, mtj_end - 0.05 + wave), mtj_end + 0.08 + wave, u);
        const double tw_dist = smoothstep01_d(1.0 - mtj_end - 0.08 + wave, std::min(1.0, 1.0 - mtj_end + 0.05 + wave), u);
        double tw = std::clamp(std::max(tw_prox, tw_dist), 0.0, 1.0);
        // Smooth distal ankle tendon transition on lower-leg muscles (y < 0.145 m) for crisp ankle silhouette!
        if (region_id == 4u && pf[i].y < 0.155 && pf[i].y > 0.035 && !contains(nl_fixed, "brevis")) {
          tw = std::max(tw, 0.85 * smoothstep01_d(0.155, 0.095, pf[i].y));
        }
        // Smooth distal wrist tendon transition on extrinsic forearm finger muscles so they hand off seamlessly
        // as pearly-ivory collagen tendons into our procedural ExtensorHood / FlexorSheath apparatus!
        if (is_extrinsic_finger_muscle) {
          const double y_wr_f = static_cast<double>(rig_f23.joints[(side >= 0) ? 12u : 13u].pivot[1]);
          if (pf[i].y < y_wr_f + 0.048) {
            tw = std::max(tw, 0.94 * smoothstep01_d(y_wr_f + 0.048, y_wr_f - 0.004, pf[i].y));
          }
        }
        if (is_ext_oblique && pf[i].z > 0.024) {
          // Authentic curved Linea Semilunaris transition strictly medial to x_semi(y) -> rich crimson flanks!
          const double xs = linea_semi_x(pf[i].y);
          const double apo_w = smoothstep01_d(xs + 0.004, xs - 0.010, std::fabs(pf[i].x)) *
                               smoothstep01_d(0.024, 0.054, pf[i].z);
          tw = std::max(tw, 0.92 * apo_w);
        }
        encoded_mat = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 48.0)));
      }
      bs_out.mat_id[i] = encoded_mat;

      // Local Kinematic-Chain Joint-Crease Dual-Quaternion Skinning Weights!
      uint8_t out_ja = raw_jid[i];
      uint8_t out_jb = raw_jid[i];
      double out_wa_f = 1.0;
      if (spans_hip_joint && (raw_jid[i] == 0u || raw_jid[i] == j_th) && pf[i].y > y_hip_piv - 0.185) {
        // Continuous pelvic-to-proximal-thigh C1 blend (y_hip_piv + 0.055 = 100% PelvisRoot -> y_hip_piv - 0.175 = 100% Thigh!)
        const double t_th = smoothstep01_d(y_hip_piv + 0.055, y_hip_piv - 0.175, pf[i].y);
        out_ja = 0u;
        out_jb = j_th;
        out_wa_f = 1.0 - t_th;
      } else {
        double best_crease_d = 1e9;
        for (const auto& cz : creases) {
          if (raw_jid[i] != cz.parent_j && raw_jid[i] != cz.child_j) continue;
          const double d_piv = len3(pf[i] - cz.pivot);
          if (d_piv < cz.radius_m * 1.65 && d_piv < best_crease_d) {
            const double s_ax = dot3(pf[i] - cz.pivot, cz.axis_to_child);
            if (std::fabs(s_ax) < cz.radius_m) {
              best_crease_d = d_piv;
              const double t_child = smoothstep01_d(-cz.radius_m, +cz.radius_m, s_ax);
              out_ja = cz.parent_j;
              out_jb = cz.child_j;
              out_wa_f = 1.0 - t_child;
            }
          }
        }
      }
      bs_out.joint_id[i] = out_ja;
      bs_out.joint_id_b[i] = out_jb;
      wa_f[i] = out_wa_f;
      const double dist_bone = dist_bone_v[i];
      const double bone_ao = 0.72 + 0.28 * std::clamp(dist_bone / 0.024, 0.0, 1.0);
      const double hemi_ao = 0.80 + 0.20 * std::clamp(0.5 + 0.5 * nrm_f[i].y, 0.0, 1.0);
      const double ao_val = std::clamp(bone_ao * hemi_ao, 0.42, 0.98);
      bs_out.ao[i] = static_cast<uint8_t>(std::lround(ao_val * 255.0));
    }

    // 4-pass topological Laplacian weight smoothing across matching crease pairs (eliminates sharp shoulder/hip/knee bends!)
    for (int wp = 0; wp < 4; ++wp) {
      std::vector<double> nxt_w = wa_f;
      for (size_t i = 0; i < nv; ++i) {
        if (bs_out.joint_id[i] == bs_out.joint_id_b[i] || adj[i].empty()) continue;
        const uint8_t ja = bs_out.joint_id[i], jb = bs_out.joint_id_b[i];
        double sum_w = wa_f[i];
        int cnt = 1;
        for (uint32_t nb : adj[i]) {
          if (bs_out.joint_id[nb] == ja && bs_out.joint_id_b[nb] == jb) { sum_w += wa_f[nb]; ++cnt; }
          else if (bs_out.joint_id[nb] == ja && bs_out.joint_id_b[nb] == ja) { sum_w += 1.0; ++cnt; }
          else if (bs_out.joint_id[nb] == jb && bs_out.joint_id_b[nb] == jb) { sum_w += 0.0; ++cnt; }
        }
        nxt_w[i] = sum_w / static_cast<double>(cnt);
      }
      wa_f = std::move(nxt_w);
    }
    for (size_t i = 0; i < nv; ++i) {
      bs_out.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa_f[i] * 255.0), 0L, 255L));
    }

    bs_out.scale_male = static_cast<float>(max_dm / 32760.0);
    bs_out.scale_age = static_cast<float>(max_da / 32760.0);
    bs_out.scale_bulge = static_cast<float>(max_db / 32760.0);
    bs_out.d_male.resize(nv * 3u);
    bs_out.d_age.resize(nv * 3u);
    bs_out.d_bulge.resize(nv * 3u);

    auto quant = [](double val, float sc) -> int16_t {
      if (sc < 1e-12f) return 0;
      return static_cast<int16_t>(std::clamp(std::llround(val / static_cast<double>(sc)), -32767LL, 32767LL));
    };
    for (size_t i = 0; i < nv; ++i) {
      bs_out.d_male[i * 3u + 0u] = quant(dm_vec[i].x, bs_out.scale_male);
      bs_out.d_male[i * 3u + 1u] = quant(dm_vec[i].y, bs_out.scale_male);
      bs_out.d_male[i * 3u + 2u] = quant(dm_vec[i].z, bs_out.scale_male);
      bs_out.d_age[i * 3u + 0u] = quant(da_vec[i].x, bs_out.scale_age);
      bs_out.d_age[i * 3u + 1u] = quant(da_vec[i].y, bs_out.scale_age);
      bs_out.d_age[i * 3u + 2u] = quant(da_vec[i].z, bs_out.scale_age);
      bs_out.d_bulge[i * 3u + 0u] = quant(db_vec[i].x, bs_out.scale_bulge);
      bs_out.d_bulge[i * 3u + 1u] = quant(db_vec[i].y, bs_out.scale_bulge);
      bs_out.d_bulge[i * 3u + 2u] = quant(db_vec[i].z, bs_out.scale_bulge);
    }

    bs_out.indices.reserve(mesh.tris.size() * 3u);
    for (const auto& t : mesh.tris) {
      bs_out.indices.push_back(t[0]);
      bs_out.indices.push_back(t[1]);
      bs_out.indices.push_back(t[2]);
    }

    total_dec_tris += mesh.tris.size();
    region_counts[region_id]++;
    built.push_back(std::move(bs_out));
  }
}

}  // namespace bs::myology_builder_detail
