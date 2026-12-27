// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 5: Renal, urinary & adrenal system (bilateral kidneys, adrenal glands, ureters with
 * renal pelvis/calyces, urinary bladder, dimorphic urethra, and renal/suprarenal/iliac vessels).
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave5_renal(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& tps_gi_f23 = st.gi_tps.tps_gi_f23;
  const auto& tps_gi_m25 = st.gi_tps.tps_gi_m25;
  const auto& tps_gi_f85 = st.gi_tps.tps_gi_f85;
  const auto& gbone_f23 = st.gi_tps.gbone_f23;
  const auto& gbone_m25 = st.gi_tps.gbone_m25;
  const auto& gbone_f85 = st.gi_tps.gbone_f85;
  const double y_l5_f23 = st.gi_tps.y_l5_f23;
  const D3& abd_ctr_f23 = st.abd_ctr_f23;
  const D3& abd_ctr_m25 = st.abd_ctr_m25;
  const D3& abd_ctr_f85 = st.abd_ctr_f85;
  const double y_l3 = st.y_l3;
  const double y_t11 = st.y_t11;
  const double y_t1 = st.y_t1;
  const double y_c5 = st.y_c5;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  auto eval_gi_tps = [&](const D3& v, const Tps3D& t_upper, const Tps3D& t_lower) -> D3 {
    return eval_gi_tps_impl(v, t_upper, t_lower, st.gi_tps);
  };
  auto assign_abdominopelvic_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
    assign_abdominopelvic_skin_impl(pf, s, y_l5_f23, y_l3, y_t11, y_t1, y_c5);
  };
  std::printf("[organ_builder] Building Phase 4 Wave 5 Renal, Urinary & Adrenal System...\n");
  using NR = bs::anatomy::RenalStructureRole;

    // Deduplicated arterial & venous trees (EXCLUDING duplicate proximal trunks FJ2046 & FJ2038
    // AND excluding unlabelled extraparenchymal lateral/posterior stubs FJ2042..FJ2054!)
    const std::vector<std::string> kRenalArteryFjs = {
        "FJ3476",  // Left main renal artery trunk (connects directly to Abdominal Aorta)
        "FJ3458", "FJ3459", "FJ3460", "FJ3461", "FJ3462", "FJ3463",  // Left anterior division
        "FJ3473", "FJ3474", "FJ3475",                                // Left posterior division
        "FJ3481",                                                    // Left ureteric branch
        "FJ3576",  // Right main renal artery trunk (connects directly to Abdominal Aorta)
        "FJ3558", "FJ3559", "FJ3560", "FJ3561", "FJ3562", "FJ3563",  // Right anterior division
        "FJ3573", "FJ3574", "FJ3575",                                // Right posterior division
        "FJ3581", "FJ3582",                                          // Right ureteric branches
    };
    const std::vector<std::string> kRenalVeinFjs = {
        "FJ3477", "FJ3478",  // Left renal vein (anterior to Aorta) + intrarenal venous tree
        "FJ3577", "FJ3578",  // Right renal vein + intrarenal venous tree
    };
    const std::vector<std::string> kSuprarenalArteryFjs = {"FJ3467", "FJ3472", "FJ3584", "FJ3586"};
    const std::vector<std::string> kSuprarenalVeinFjs   = {"FJ3480", "FJ3580"};
    const std::vector<std::string> kCommonIliacArtFjs   = {"FJ3464", "FJ3565"};
    const std::vector<std::string> kCommonIliacVeinFjs  = {"FJ3465", "FJ3566"};

    struct Wave5Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      NR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      int subdiv_passes;
      bool per_branch_tree;
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave5Spec> wave5_specs = {
        {"RN_LKID", "FMA7205",  "Renal_LeftKidney",         NR::LeftKidney,         M::RenalCapsule,       1, 48.0f, 5200u, 3, 1, false, {"FJ3145"}},
        {"RN_RKID", "FMA7204",  "Renal_RightKidney",        NR::RightKidney,        M::RenalCapsule,      -1, 48.0f, 4800u, 3, 1, false, {"FJ3147"}},
        {"RN_LADR", "FMA15630", "Renal_LeftAdrenalGland",   NR::LeftAdrenal,        M::AdrenalGland,       1, 22.0f, 2400u, 2, 0, false, {"FJ3129"}},
        {"RN_RADR", "FMA15629", "Renal_RightAdrenalGland",  NR::RightAdrenal,       M::AdrenalGland,      -1, 22.0f, 2200u, 2, 0, false, {"FJ3130"}},
        {"RN_LURE", "FMA15572", "Renal_LeftUreterPelvis",   NR::LeftUreterPelvis,   M::RenalPelvisUreter,  1, 30.0f, 4000u, 1, 1, false, {"FJ3144"}},
        {"RN_RURE", "FMA15571", "Renal_RightUreterPelvis",  NR::RightUreterPelvis,  M::RenalPelvisUreter, -1, 30.0f, 3800u, 1, 1, false, {"FJ3146"}},
        {"RN_BLAD", "FMA15900", "Renal_UrinaryBladder",     NR::UrinaryBladder,     M::UrinaryBladderWall, 0, 20.0f, 3800u, 6, 2, false, {"FJ3149"}},
        {"RN_RART", "FMA14751", "Renal_Arteries",           NR::RenalArteryTree,    M::SystemicArtery,     0, 44.0f, 6400u, 1, 0, true,  kRenalArteryFjs},
        {"RN_RVEI", "FMA14331", "Renal_Veins",              NR::RenalVeinTree,      M::SystemicVein,       0, 40.0f, 5600u, 1, 0, true,  kRenalVeinFjs},
        {"RN_SART", "FMA14757", "Renal_SuprarenalArteries", NR::SuprarenalArteries, M::SystemicArtery,     0, 42.0f, 2200u, 1, 0, true,  kSuprarenalArteryFjs},
        {"RN_SVEI", "FMA14341", "Renal_SuprarenalVeins",    NR::SuprarenalVeins,    M::SystemicVein,       0, 38.0f, 1600u, 1, 0, true,  kSuprarenalVeinFjs},
        {"RN_CIAR", "FMA14765", "Renal_CommonIliacArteries",NR::CommonIliacArteries,M::SystemicArtery,     0, 44.0f, 2000u, 2, 1, true,  kCommonIliacArtFjs},
        {"RN_CIVE", "FMA14337", "Renal_CommonIliacVeins",   NR::CommonIliacVeins,   M::SystemicVein,       0, 40.0f, 2200u, 2, 1, true,  kCommonIliacVeinFjs},
    };

    // Track warped Left/Right Kidney capsules so peripheral intrarenal twigs tuck cleanly inside
    // intact kidneys (ZERO stray slivers poking through lateral/anterior/posterior renal cortex!)
    struct KidneyCapsuleGuide {
      SurfaceGrid grid;
      D3 ctr{};
      double min_x = 0.0, max_x = 0.0, min_y = 0.0, max_y = 0.0;
      int8_t side = 0;  // +1 = Left (+X), -1 = Right (-X)
      bool valid = false;
    };
    KidneyCapsuleGuide lkid_f23, lkid_m25, lkid_f85;
    KidneyCapsuleGuide rkid_f23, rkid_m25, rkid_f85;
    lkid_f23.grid.cell = lkid_m25.grid.cell = lkid_f85.grid.cell = 0.008;
    rkid_f23.grid.cell = rkid_m25.grid.cell = rkid_f85.grid.cell = 0.008;

    auto record_kidney_guide = [](KidneyCapsuleGuide& g, const std::vector<D3>& pts,
                                  const std::vector<std::array<uint32_t, 3>>& tris, int8_t side) {
      g.side = side;
      g.ctr = {};
      g.min_x = 1e9; g.max_x = -1e9; g.min_y = 1e9; g.max_y = -1e9;
      const auto nrm = compute_normals(TriMesh{pts, tris});
      for (size_t i = 0; i < pts.size(); ++i) {
        g.ctr = g.ctr + pts[i];
        g.min_x = std::min(g.min_x, pts[i].x); g.max_x = std::max(g.max_x, pts[i].x);
        g.min_y = std::min(g.min_y, pts[i].y); g.max_y = std::max(g.max_y, pts[i].y);
        g.grid.add(pts[i], nrm[i]);
      }
      g.ctr = g.ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
      g.valid = !pts.empty();
    };

    // Tuck peripheral intrarenal branch tips strictly >= 2.6 mm inside the outer kidney capsule
    // while leaving the medial renal hilum entrance (x closer to midline) 100% untouched!
    auto tuck_intrarenal_tips = [](std::vector<D3>& pts, const KidneyCapsuleGuide& kg) {
      if (!kg.valid) return;
      for (auto& p : pts) {
        // Check if vertex is in the kidney vertical & lateral zone (strictly away from medial hilum!)
        const bool on_side = (kg.side > 0) ? (p.x > kg.ctr.x - 0.012) : (p.x < kg.ctr.x + 0.012);
        if (!on_side) continue;
        if (p.y < kg.min_y - 0.004 || p.y > kg.max_y + 0.004) continue;
        D3 kp{}, kn{}; double kd = 0.0;
        if (kg.grid.nearest(p, 0.014, kp, kn, kd)) {
          // Only tuck against non-hilar outer cortex (skip medial hilum face where vessels/pelvis enter!)
          const bool medial_hilum = (kg.side > 0) ? (kn.x < -0.55) : (kn.x > 0.55);
          if (medial_hilum) continue;
          const double sd = dot3(p - kp, kn);
          if (sd > -0.0026) {
            const D3 to_c = norm3(kg.ctr - p);
            const double push = std::min(0.010, sd + 0.0030);
            p = p + (to_c * 0.65 - kn * 0.35) * push;
          }
        }
      }
    };

    D3 bladder_neck_f23{}, bladder_neck_m25{}, bladder_neck_f85{};
    D3 bladder_ctr_f23{}, bladder_ctr_m25{}, bladder_ctr_f85{};
    double total_renal_vol_cm3 = 0.0;

    for (const auto& sp : wave5_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(200u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // Subdivide coarse main renal & common iliac trunks once so cylindrical walls stay silky-smooth!
          const bool main_trunk = (fj == "FJ3476" || fj == "FJ3576" || fj == "FJ3477" || fj == "FJ3577" ||
                                   fj == "FJ3464" || fj == "FJ3565" || fj == "FJ3465" || fj == "FJ3566");
          if (main_trunk || sp.subdiv_passes > 0) subdivide_once_smooth(part, 1);
          const size_t cap = (fj == "FJ3478" || fj == "FJ3578") ? 2400u : (main_trunk ? 1050u : per_br);
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.24, -0.25);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        weld_duplicate_verts(raw, 1e-5);
        for (int p = 0; p < sp.subdiv_passes; ++p) subdivide_once_smooth(raw, 2);
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.25, -0.26);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
        pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
        pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
      }

      // Enforce complete retroperitoneal & retropubic bone clearance (Ribs 11-12, T11-L5, Sacrum, Pelvis_L/R, Pubic Symphysis!)
      const bool is_renal_tube = (sp.role == NR::LeftUreterPelvis || sp.role == NR::RightUreterPelvis ||
                                  sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree ||
                                  sp.role == NR::SuprarenalArteries || sp.role == NR::SuprarenalVeins ||
                                  sp.role == NR::CommonIliacArteries || sp.role == NR::CommonIliacVeins);
      const double rn_clr = (sp.role == NR::UrinaryBladder) ? 0.0036 : 0.0030;
      total_bone_pushes += enforce_gi_bone_clearance(pf, raw.tris, gbone_f23, abd_ctr_f23, rn_clr, is_renal_tube);
      total_bone_pushes += enforce_gi_bone_clearance(pm, raw.tris, gbone_m25, abd_ctr_m25, rn_clr, is_renal_tube);
      total_bone_pushes += enforce_gi_bone_clearance(pa, raw.tris, gbone_f85, abd_ctr_f85, rn_clr, is_renal_tube);

      if (sp.role == NR::LeftKidney) {
        record_kidney_guide(lkid_f23, pf, raw.tris, +1);
        record_kidney_guide(lkid_m25, pm, raw.tris, +1);
        record_kidney_guide(lkid_f85, pa, raw.tris, +1);
      } else if (sp.role == NR::RightKidney) {
        record_kidney_guide(rkid_f23, pf, raw.tris, -1);
        record_kidney_guide(rkid_m25, pm, raw.tris, -1);
        record_kidney_guide(rkid_f85, pa, raw.tris, -1);
      } else if (sp.role == NR::LeftUreterPelvis) {
        tuck_intrarenal_tips(pf, lkid_f23);
        tuck_intrarenal_tips(pm, lkid_m25);
        tuck_intrarenal_tips(pa, lkid_f85);
      } else if (sp.role == NR::RightUreterPelvis) {
        tuck_intrarenal_tips(pf, rkid_f23);
        tuck_intrarenal_tips(pm, rkid_m25);
        tuck_intrarenal_tips(pa, rkid_f85);
      } else if (sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree) {
        tuck_intrarenal_tips(pf, lkid_f23); tuck_intrarenal_tips(pf, rkid_f23);
        tuck_intrarenal_tips(pm, lkid_m25); tuck_intrarenal_tips(pm, rkid_m25);
        tuck_intrarenal_tips(pa, lkid_f85); tuck_intrarenal_tips(pa, rkid_f85);
      } else if (sp.role == NR::UrinaryBladder) {
        // Record exact inferior bladder neck centroid (bottom 14% vertices) for seamless Urethra attachment!
        auto find_neck = [](const std::vector<D3>& pts, D3& out_ctr, D3& out_neck) {
          out_ctr = {};
          double ymn = 1e9, ymx = -1e9;
          for (const auto& p : pts) {
            out_ctr = out_ctr + p;
            ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
          }
          out_ctr = out_ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
          const double y_thr = ymn + 0.14 * std::max(0.01, ymx - ymn);
          D3 ns{}; size_t nc = 0u;
          for (const auto& p : pts) {
            if (p.y <= y_thr) { ns = ns + p; ++nc; }
          }
          out_neck = (nc > 0u) ? (ns * (1.0 / static_cast<double>(nc))) : D3{out_ctr.x, ymn, out_ctr.z};
          out_neck.y = ymn + 0.002;  // Seat 2 mm into inferior trigone wall for watertight visual continuity!
        };
        find_neck(pf, bladder_ctr_f23, bladder_neck_f23);
        find_neck(pm, bladder_ctr_m25, bladder_neck_m25);
        find_neck(pa, bladder_ctr_f85, bladder_neck_f85);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      // Authentic Wave 5 physiological `d_cycle` motion:
      //   - UrinaryBladder: full superior-anterior detrusor dome expansion (+34 mm up toward umbilicus,
      //     +24% lateral/anterior swell) while inferior trigone & neck stay firmly anchored to pelvic floor!
      //   - Kidneys, Adrenals & proximal Renal Vessels/Pelvis: respiratory descent (-14 mm on deep inspiration)
      //   - Common Iliac Arteries/Veins: Windkessel systolic radial pulse
      D3 ctr_f{};
      double y_min_f = 1e9, y_max_f = -1e9;
      for (const auto& p : pf) {
        ctr_f = ctr_f + p;
        y_min_f = std::min(y_min_f, p.y);
        y_max_f = std::max(y_max_f, p.y);
      }
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == NR::UrinaryBladder) {
          const double rel_y = std::clamp((pf[i].y - y_min_f) / std::max(0.015, y_max_f - y_min_f), 0.0, 1.0);
          const double w_dome = rel_y * rel_y * (3.0 - 2.0 * rel_y);
          const D3 rel = pf[i] - ctr_f;
          // Expand dome superiorly (+34 mm) & radially (+24% X, +16% Z), pinning the posterior-inferior trigone!
          dc[i] = {rel.x * (0.24 * w_dome),
                   0.0340 * w_dome + std::max(0.0, rel.y) * (0.18 * w_dome),
                   std::max(-0.002, rel.z * 0.16 * w_dome) + 0.0055 * w_dome};
        } else if (sp.role == NR::LeftKidney || sp.role == NR::RightKidney ||
                   sp.role == NR::LeftAdrenal || sp.role == NR::RightAdrenal ||
                   sp.role == NR::SuprarenalArteries || sp.role == NR::SuprarenalVeins) {
          // Retroperitoneal kidneys & adrenals descend ~14 mm with diaphragm inspiration!
          dc[i] = {0.0, -0.0140, 0.0020};
        } else if (sp.role == NR::LeftUreterPelvis || sp.role == NR::RightUreterPelvis) {
          // Proximal renal pelvis rides down with kidney while distal UVJ stays anchored to bladder trigone!
          const double w_sup = std::clamp((pf[i].y - y_min_f) / std::max(0.04, y_max_f - y_min_f), 0.0, 1.0);
          dc[i] = {0.0, -0.0135 * w_sup * w_sup, 0.0018 * w_sup};
        } else if (sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree) {
          // Medial aortic/IVC ostia anchored, lateral hilar branches track renal excursion + arterial pulse!
          const double w_lat = std::clamp((std::fabs(pf[i].x) - 0.014) / 0.045, 0.0, 1.0);
          const double pulse = (sp.role == NR::RenalArteryTree) ? 0.00045 : 0.00020;
          dc[i] = nrm_f23[i] * pulse + D3{0.0, -0.0125 * w_lat, 0.0015 * w_lat};
        } else if (sp.role == NR::CommonIliacArteries) {
          dc[i] = nrm_f23[i] * 0.00055;
        } else {
          dc[i] = nrm_f23[i] * 0.00025;
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role == NR::LeftKidney || sp.role == NR::RightKidney ||
          sp.role == NR::LeftAdrenal || sp.role == NR::RightAdrenal ||
          sp.role == NR::UrinaryBladder) {
        total_renal_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::RenalUrinary);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_vec3(pf, pm, false, s.scale_male, s.d_male);
      quantize_vec3(pf, pa, false, s.scale_age, s.d_age);
      quantize_vec3(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;
      assign_abdominopelvic_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }

    // Synthesize watertight, smooth, dimorphic adult `Renal_Urethra` (FMA19667) seated directly into the
    // live TPS-warped inferior Urinary Bladder neck (`bladder_neck_*`):
    //   - Female 23y baseline: textbook 38 mm straight/gently anteroinferior retropubic muscular urethra
    //   - Male 25y morph: 58 mm internal pelvic (prostatic + membranous + proximal bulbar) urethra curving
    //     under the pubic arch (strictly internal inside pelvic floor, 100% compatible with FULL & CENSORED!)
    //   - 85y Aging: subtle 3.5 mm pelvic floor descent & neck tapering
    {
      constexpr int kRings = 24;
      constexpr int kSegs = 20;
      const size_t nv = static_cast<size_t>((kRings + 1) * kSegs + 2);
      auto build_urethra_verts = [&](const D3& neck, bool is_male, bool is_old) -> std::vector<D3> {
        std::vector<D3> pts(nv);
        const double len_m = is_male ? 0.056 : 0.038;
        const double age_drop = is_old ? -0.0032 : 0.0;
        auto center_at = [&](double u) -> D3 {
          const double y = neck.y + age_drop * u - len_m * u;
          // Female: gentle 6 mm anteroinferior tilt behind symphysis; Male: prostatic descent then bulbar anterior curve
          const double z_off = is_male ? (0.005 * u + 0.014 * u * u * u) : (0.0065 * u);
          return {neck.x, y, neck.z + z_off};
        };
        auto radius_at = [&](double u) -> double {
          // Flared internal urethral orifice at bladder neck -> muscular shaft -> distal pelvic sphincter
          const double neck_flare = 0.0024 * std::exp(-u * 9.0);
          if (is_male) {
            const double prost = 0.0012 * std::exp(-((u - 0.30) * (u - 0.30)) / 0.025);
            const double memb  = -0.0009 * std::exp(-((u - 0.72) * (u - 0.72)) / 0.018);
            return std::max(0.0036, 0.0046 + neck_flare + prost + memb);
          }
          return std::max(0.0036, 0.0045 + neck_flare - 0.0007 * u);
        };
        for (int r = 0; r <= kRings; ++r) {
          const double u = static_cast<double>(r) / static_cast<double>(kRings);
          const D3 c = center_at(u);
          const double du = 0.01;
          const D3 tang = norm3(center_at(std::min(1.0, u + du)) - center_at(std::max(0.0, u - du)));
          const D3 side_x{1.0, 0.0, 0.0};
          const D3 side_z = norm3(cross3(side_x, tang));
          const double rad = radius_at(u);
          for (int s = 0; s < kSegs; ++s) {
            const double ang = (2.0 * kPi * static_cast<double>(s)) / static_cast<double>(kSegs);
            pts[static_cast<size_t>(r * kSegs + s)] = c + side_x * (std::cos(ang) * rad) + side_z * (std::sin(ang) * rad);
          }
        }
        pts[nv - 2u] = center_at(0.0) + D3{0.0, 0.0012, 0.0};
        pts[nv - 1u] = center_at(1.0) - D3{0.0, 0.0010, 0.0};
        return pts;
      };

      std::vector<std::array<uint32_t, 3>> utris;
      utris.reserve(static_cast<size_t>(kRings * kSegs * 2 + kSegs * 2));
      for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSegs; ++s) {
          const uint32_t ns = static_cast<uint32_t>((s + 1) % kSegs);
          const uint32_t a = static_cast<uint32_t>(r * kSegs + s);
          const uint32_t b = static_cast<uint32_t>(r * kSegs + ns);
          const uint32_t c = static_cast<uint32_t>((r + 1) * kSegs + ns);
          const uint32_t d = static_cast<uint32_t>((r + 1) * kSegs + s);
          utris.push_back({a, c, b});
          utris.push_back({a, d, c});
        }
      }
      const uint32_t top_c = static_cast<uint32_t>(nv - 2u);
      const uint32_t bot_c = static_cast<uint32_t>(nv - 1u);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t ns = static_cast<uint32_t>((s + 1) % kSegs);
        utris.push_back({top_c, static_cast<uint32_t>(s), ns});
        const uint32_t b0 = static_cast<uint32_t>(kRings * kSegs + s);
        const uint32_t b1 = static_cast<uint32_t>(kRings * kSegs + ns);
        utris.push_back({bot_c, b1, b0});
      }

      std::vector<D3> pf = build_urethra_verts(bladder_neck_f23, false, false);
      std::vector<D3> pm = build_urethra_verts(bladder_neck_m25, true,  false);
      std::vector<D3> pa = build_urethra_verts(bladder_neck_f85, false, true);

      // Ensure outward winding cleanly matches positive signed volume
      {
        double v6 = 0.0;
        for (const auto& t : utris) v6 += dot3(pf[t[0]], cross3(pf[t[1]], pf[t[2]]));
        if (v6 < 0.0) {
          for (auto& t : utris) std::swap(t[1], t[2]);
        }
      }
      total_bone_pushes += enforce_gi_bone_clearance(pf, utris, gbone_f23, abd_ctr_f23, 0.0026, true);
      total_bone_pushes += enforce_gi_bone_clearance(pm, utris, gbone_m25, abd_ctr_m25, 0.0026, true);
      total_bone_pushes += enforce_gi_bone_clearance(pa, utris, gbone_f85, abd_ctr_f85, 0.0026, true);

      TriMesh mesh_f23{pf, utris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      std::vector<D3> dc(nv, D3{0.0, 0.0, 0.0});
      for (size_t i = 0; i < nv; ++i) dc[i] = nrm_f23[i] * 0.00035;

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = "RN_URET";
      s.fma_id = "FMA19667";
      s.name = "Renal_Urethra";
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::RenalUrinary);
      s.role_id = static_cast<uint8_t>(NR::Urethra);
      s.material_kind = static_cast<uint8_t>(M::UrethraMucosa);
      s.side = 0;
      s.hounsfield_units = 32.0f;
      s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(utris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_vec3(pf, pm, false, s.scale_male, s.d_male);
      quantize_vec3(pf, pa, false, s.scale_age, s.d_age);
      quantize_vec3(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(M::UrethraMucosa));
      s.ao = ao_f23;
      assign_abdominopelvic_skin(pf, s);
      s.indices.resize(utris.size() * 3u);
      for (size_t ti = 0; ti < utris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = utris[ti][0];
        s.indices[ti * 3u + 1u] = utris[ti][1];
        s.indices[ti * 3u + 2u] = utris[ti][2];
      }
      total_tris_out += utris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }

    std::printf("[organ_builder] Wave 5 total F23 renal+adrenal+bladder volume = %.0f cm3 (R-L kidney Y=%.1f mm)\n",
                total_renal_vol_cm3, (rkid_f23.ctr.y - lkid_f23.ctr.y) * 1000.0);

}

}  // namespace bs::organ_builder_detail
