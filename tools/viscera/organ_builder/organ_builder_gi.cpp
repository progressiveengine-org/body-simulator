// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 4: Gastrointestinal tract (esophagus, stomach, duodenum, jejunum, ileum, cecum,
 * appendix, colon segments, rectum, taeniae coli, mesentery/mesocolon, and GI vessels)
 * with thoraco-abdomino-pelvic TPS and abdominopelvic bone clearance.
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave4_gi(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& sk_f23 = *st.sk_f23;
  const auto& sk_m25 = *st.sk_m25;
  const auto& sk_f85 = *st.sk_f85;
  const auto& os_f23 = st.os_f23;
  const auto& os_m25 = st.os_m25;
  const auto& os_f85 = st.os_f85;
  const auto& bp_bones = st.bp_bones;
  const auto& s_lm = st.s_lm;
  const auto& tf_lm = st.tf_lm;
  const auto& tm_lm = st.tm_lm;
  const auto& ta_lm = st.ta_lm;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& duf_f23 = st.duf_f23;
  const auto& duf_m25 = st.duf_m25;
  const auto& duf_f85 = st.duf_f85;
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
  std::printf("[organ_builder] Building Phase 4 Wave 4 Gastrointestinal Tract & Mesenteric Vessels...\n");
  using GR = bs::anatomy::GastrointestinalStructureRole;

    // 4.1 Fit Thoraco-Abdomino-Pelvic TPS (`tps_gi_*`) extending thoracic+lumbar landmarks with live
    //     bilateral Hip Bone landmarks (`Pelvis_R` <-> FJ3152, `Pelvis_L` <-> FJ3288) so pelvic GI organs
    //     (Cecum, Appendix, Distal Ileum, Sigmoid Colon, Rectum) seat cleanly inside the dimorphic pelvic bowl!
    std::vector<D3> s_gi_lm = s_lm, tf_gi_lm = tf_lm, tm_gi_lm = tm_lm, ta_gi_lm = ta_lm;
    const std::array<std::pair<const char*, std::pair<const char*, double>>, 2> kHipPairs{{
        {"FJ3152", {"Pelvis_R", -1.0}},
        {"FJ3288", {"Pelvis_L", +1.0}},
    }};
    for (const auto& [fj, os_pair] : kHipPairs) {
      TriMesh bp_hip;
      if (!load_bp3d_obj(obj_dir / (std::string(fj) + ".obj"), bp_hip)) continue;
      const auto itf = os_f23.find(os_pair.first);
      const auto itm = os_m25.find(os_pair.first);
      const auto ita = os_f85.find(os_pair.first);
      if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
      const auto ls = extract_pelvis_lm(bp_hip.verts, os_pair.second);
      const auto lf = extract_pelvis_lm(itf->second, os_pair.second);
      const auto lm = extract_pelvis_lm(itm->second, os_pair.second);
      const auto la = extract_pelvis_lm(ita->second, os_pair.second);
      if (ls.size() != lf.size()) continue;
      for (size_t k = 0; k < ls.size(); ++k) {
        s_gi_lm.push_back(ls[k]); tf_gi_lm.push_back(lf[k]); tm_gi_lm.push_back(lm[k]); ta_gi_lm.push_back(la[k]);
      }
    }
  auto& tps_gi_f23 = st.gi_tps.tps_gi_f23;
  auto& tps_gi_m25 = st.gi_tps.tps_gi_m25;
  auto& tps_gi_f85 = st.gi_tps.tps_gi_f85;
  st.gi_tps.has_gi_tps = tps_gi_f23.fit(s_gi_lm, tf_gi_lm, 3.8e-3) &&
                         tps_gi_m25.fit(s_gi_lm, tm_gi_lm, 3.8e-3) &&
                         tps_gi_f85.fit(s_gi_lm, ta_gi_lm, 3.8e-3);
  const bool has_gi_tps = st.gi_tps.has_gi_tps;
    if (has_gi_tps) {
      double gi_rms = 0.0;
      for (size_t k = 0; k < s_gi_lm.size(); ++k) {
        const double e = len3(tps_gi_f23.eval(s_gi_lm[k]) - tf_gi_lm[k]);
        gi_rms += e * e;
      }
      gi_rms = std::sqrt(gi_rms / std::max<size_t>(1u, s_gi_lm.size())) * 1000.0;
      std::printf("[organ_builder] Abdomino-Pelvic GI TPS fitted: landmarks=%zu, F23 RMS=%.2f mm\n",
                  s_gi_lm.size(), gi_rms);
    }

    // Measure L1 & L3 Y-heights in BP3D space so Upper GI (>=L1) locks 100% identically to Wave 1-3 TPS
    // while Lower/Pelvic GI (<=L3) smoothly transitions to the pelvis-anchored GI TPS!
    auto bp_bone_y = [&](const std::string& os_nm, double fb) -> double {
      auto it = bp_bones.find(os_nm);
      if (it == bp_bones.end() || it->second.empty()) return fb;
      double s = 0.0;
      for (const auto& p : it->second) s += p.y;
      return s / static_cast<double>(it->second.size());
    };
  st.gi_tps.y_l1_bp = bp_bone_y("L1", 1.075);
  st.gi_tps.y_l3_bp = bp_bone_y("L3", 1.010);
  st.gi_tps.y_l5_f23 = bone_y_impl(st.os_f23, "L5", 0.065);
  const double y_l1_bp = st.gi_tps.y_l1_bp;
  const double y_l3_bp = st.gi_tps.y_l3_bp;
  const double y_l5_f23 = st.gi_tps.y_l5_f23;
  auto eval_gi_tps = [&](const D3& v, const Tps3D& t_upper, const Tps3D& t_lower) -> D3 {
    return eval_gi_tps_impl(v, t_upper, t_lower, st.gi_tps);
  };
  // Build abdominopelvic bone clearance grids (Thorax + Spine + Sacrum + Coccyx + Pelvis_L/R + Pubic Symphysis)
  auto& gbone_f23 = st.gi_tps.gbone_f23;
  auto& gbone_m25 = st.gi_tps.gbone_m25;
  auto& gbone_f85 = st.gi_tps.gbone_f85;
    gbone_f23.build(sk_f23);
    gbone_m25.build(sk_m25);
    gbone_f85.build(sk_f85);

  // Smooth 4-joint abdominopelvic skinning (`Pelvis <-> Lumbar <-> Thorax <-> Cervical`)
  auto assign_abdominopelvic_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
    assign_abdominopelvic_skin_impl(pf, s, y_l5_f23, y_l3, y_t11, y_t1, y_c5);
  };

    // Assemble deduplicated FJs for Jejunum (23 coils), Ileum (31 coils excl. FJ2599 Cecum),
    // GI Arterial Arcade (excl. FJ3432 & FJ3594 already in Wave 3), and GI Venous Arcade
    std::vector<std::string> kJejunumFjs, kIleumFjs;
    for (int id = 2606; id <= 2628; ++id) kJejunumFjs.push_back("FJ" + std::to_string(id));
    for (int id = 2574; id <= 2605; ++id) {
      if (id == 2599) continue;  // FJ2599 is Cecum / Ileocecal Junction
      kIleumFjs.push_back("FJ" + std::to_string(id));
    }
    const std::vector<std::string> kGiArterialFjs = {
        "FJ3499",  // Left gastric artery
        "FJ3596",  // Right gastroepiploic artery
        "FJ3409", "FJ3557", "FJ3401", "FJ3546", "FJ3446",  // Sup & Inf pancreaticoduodenal arteries
        "FJ3644", "FJ1928", "FJ2011", "FJ3437",            // SMA trunk + jejunal/ileal branches
        "FJ3439", "FJ2034", "FJ3414", "FJ3406", "FJ3553", "FJ3410", "FJ2025",  // Ileocolic + cecal + appendicular
        "FJ3590", "FJ3542",                                // Right colic + middle colic arteries
        "FJ3442", "FJ3494", "FJ3399", "FJ3428", "FJ3534", "FJ3638", "FJ3656",  // IMA + left colic + marginal + sigmoid + sup rectal
    };
    const std::vector<std::string> kGiVenousFjs = {
        "FJ3500", "FJ3595", "FJ3597", "FJ3502",            // Left/Right gastric & gastroepiploic veins
        "FJ3545", "FJ3646", "FJ3655",                      // Pancreaticoduodenal veins
        "FJ3438", "FJ3415", "FJ3440", "FJ3591", "FJ3543",  // Ileal, ileocolic, right & middle colic veins
        "FJ3400", "FJ3429", "FJ3495", "FJ3639", "FJ3657",  // Left colic, sigmoid & superior rectal veins
    };

    struct Wave4Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      GR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool subdivide_1x;
      bool per_branch_tree;
      bool seat_diaph;
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave4Spec> wave4_specs = {
        {"GI_ESOPH", "FMA7131",  "GI_Esophagus",             GR::Esophagus,             M::GiEsophagusMucosa,  0,  38.0f,  2400u, 2, true,  false, false, {"FJ2563"}},
        {"GI_STOM",  "FMA7148",  "GI_Stomach",               GR::Stomach,               M::GiStomachWall,      1,  32.0f,  5200u, 2, true,  false, true,  {"FJ2564"}},
        {"GI_DUOD",  "FMA7206",  "GI_Duodenum",              GR::Duodenum,              M::GiSmallIntestine,   0,  28.0f,  4200u, 2, true,  false, false, {"FJ2573"}},
        {"GI_JEJ",   "FMA7207",  "GI_Jejunum",               GR::Jejunum,               M::GiSmallIntestine,   1,  25.0f,  9600u, 1, true,  false, false, kJejunumFjs},
        {"GI_ILE",   "FMA7208",  "GI_Ileum",                 GR::Ileum,                 M::GiSmallIntestine,   0,  25.0f, 11200u, 1, true,  false, false, kIleumFjs},
        {"GI_CEC",   "FMA14541", "GI_CecumIleocecal",        GR::Cecum,                 M::GiColonWall,       -1,  18.0f,  1200u, 2, true,  false, false, {"FJ2599"}},
        {"GI_ASC",   "FMA14545", "GI_AscendingColon",        GR::AscendingColon,        M::GiColonWall,       -1,  15.0f,  5400u, 2, true,  false, true,  {"FJ2566"}},
        {"GI_APP",   "FMA14542", "GI_VermiformAppendix",     GR::VermiformAppendix,     M::GiColonWall,       -1,  24.0f,  1400u, 2, true,  false, false, {"FJ2565"}},
        {"GI_TRANS", "FMA14546", "GI_TransverseColon",       GR::TransverseColon,       M::GiColonWall,        0,  14.0f,  5400u, 2, true,  false, true,  {"FJ2572"}},
        {"GI_DESC",  "FMA14547", "GI_DescendingSigmoidColon",GR::DescendingSigmoidColon,M::GiColonWall,        1,  15.0f,  7200u, 2, true,  false, true,  {"FJ2567"}},
        {"GI_RECT",  "FMA14544", "GI_Rectum",                GR::Rectum,                M::GiRectumWall,       0,  36.0f,  3200u, 2, true,  false, false, {"FJ2571"}},
        {"GI_TAEN",  "FMA15041", "GI_TaeniaeColi",           GR::TaeniaeColi,           M::GiTaeniaColi,       0,  45.0f,  5200u, 1, false, true,  false, {"FJ2568", "FJ2569", "FJ2570"}},
        {"GI_MES",   "FMA20570", "GI_MesenteryAndMesocolon", GR::MesenteryPeritoneum,   M::GiMesenteryAdipose, 0, -75.0f,  9800u, 3, false, true,  false, {"FJ3396", "FJ3397", "FJ3398"}},
        {"GI_ART",   "FMA14749", "GI_MesentericArteries",    GR::GiArterialArcade,      M::SystemicArtery,     0,  44.0f,  7200u, 0, false, true,  false, kGiArterialFjs},
        {"GI_VEIN",  "FMA15396", "GI_MesentericVeins",       GR::GiVenousArcade,        M::PortalVein,         0,  40.0f,  5400u, 0, false, true,  false, kGiVenousFjs},
    };

    // Track AscendingColon/Cecum vertices for Appendix seating AND full Colon surface grid for Taeniae Coli hug!
    std::vector<D3> cecal_pts_f23, cecal_pts_m25, cecal_pts_f85;
    SurfaceGrid colon_grid_f23, colon_grid_m25, colon_grid_f85;
    colon_grid_f23.cell = 0.010; colon_grid_m25.cell = 0.010; colon_grid_f85.cell = 0.010;
    double total_gi_vol_cm3 = 0.0;

    for (const auto& sp : wave4_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(180u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // For Mesentery (FJ3396 is 37k tris vs 1.4k for FJ3397/3398), keep smooth organic fold resolution!
          const size_t cap = (fj == "FJ3396") ? 8200u : ((fj == "FJ2568" || fj == "FJ2569" || fj == "FJ2570") ? 1800u : per_br);
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.28, -0.29);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        if (sp.subdivide_1x) subdivide_once_smooth(raw, 2);
        else weld_duplicate_verts(raw, 1e-5);
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.24, -0.25);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
        pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
        pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
      }

      // Gently seat the proximal base of Vermiform Appendix onto the posteromedial Cecum / Ascending Colon pouch!
      if (sp.role == GR::VermiformAppendix && !cecal_pts_f23.empty()) {
        auto seat_app = [](std::vector<D3>& app, const std::vector<D3>& cec) {
          double best_d = 1e9;
          D3 best_a{}, best_c{};
          for (const auto& a : app) {
            for (size_t j = 0; j < cec.size(); j += 4u) {
              const double d = len3(a - cec[j]);
              if (d < best_d) { best_d = d; best_a = a; best_c = cec[j]; }
            }
          }
          if (best_d > 0.0018 && best_d < 0.018) {
            const D3 shift = norm3(best_c - best_a) * (best_d - 0.0008);
            for (auto& p : app) p = p + shift;
          }
        };
        seat_app(pf, cecal_pts_f23);
        seat_app(pm, cecal_pts_m25);
        seat_app(pa, cecal_pts_f85);
      }

      // Seat Stomach fundus & Hepatic/Splenic Colon Flexures strictly below the live Thoracic Diaphragm domes!
      if (sp.seat_diaph) {
        seat_below_diaphragm(pf, raw.tris, duf_f23, 0.0024);
        seat_below_diaphragm(pm, raw.tris, duf_m25, 0.0024);
        seat_below_diaphragm(pa, raw.tris, duf_f85, 0.0024);
      }

      // Enforce complete abdominopelvic bone cortical clearance (Ribs, Sternum, Spine C2-L5, Sacrum, Coccyx, Pelvis_L/R!)
      const bool is_tube_v = (sp.role == GR::Esophagus || sp.role == GR::GiArterialArcade ||
                              sp.role == GR::GiVenousArcade || sp.role == GR::TaeniaeColi);
      const double gi_clr = (sp.role == GR::Rectum || sp.role == GR::Duodenum) ? 0.0034 : 0.0028;
      total_bone_pushes += enforce_gi_bone_clearance(pf, raw.tris, gbone_f23, abd_ctr_f23, gi_clr, is_tube_v);
      total_bone_pushes += enforce_gi_bone_clearance(pm, raw.tris, gbone_m25, abd_ctr_m25, gi_clr, is_tube_v);
      total_bone_pushes += enforce_gi_bone_clearance(pa, raw.tris, gbone_f85, abd_ctr_f85, gi_clr, is_tube_v);

      if (sp.role == GR::Cecum || sp.role == GR::AscendingColon) {
        cecal_pts_f23.insert(cecal_pts_f23.end(), pf.begin(), pf.end());
        cecal_pts_m25.insert(cecal_pts_m25.end(), pm.begin(), pm.end());
        cecal_pts_f85.insert(cecal_pts_f85.end(), pa.begin(), pa.end());
      }
      if (sp.role == GR::Cecum || sp.role == GR::AscendingColon ||
          sp.role == GR::TransverseColon || sp.role == GR::DescendingSigmoidColon) {
        const auto nf_c = compute_normals(TriMesh{pf, raw.tris});
        const auto nm_c = compute_normals(TriMesh{pm, raw.tris});
        const auto na_c = compute_normals(TriMesh{pa, raw.tris});
        for (size_t i = 0; i < nv; ++i) {
          colon_grid_f23.add(pf[i], nf_c[i]);
          colon_grid_m25.add(pm[i], nm_c[i]);
          colon_grid_f85.add(pa[i], na_c[i]);
        }
      }

      // Snap any protruding Taeniae Coli ribbon flaps (e.g., distal cecal tab > 3 mm off colon wall!) cleanly
      // onto the live haustrated colon surface so all 3 pearlescent bands hug the colon seamlessly!
      if (sp.role == GR::TaeniaeColi && !colon_grid_f23.samples.empty()) {
        auto hug_colon = [](std::vector<D3>& pts, const SurfaceGrid& cg) {
          for (auto& p : pts) {
            D3 cp{}, cn{}; double cd = 0.0;
            if (cg.nearest(p, 0.035, cp, cn, cd)) {
              const double sd = dot3(p - cp, cn);
              if (cd > 0.0028 || sd < 0.00025) {
                p = cp + cn * 0.00055;
              }
            }
          }
        };
        hug_colon(pf, colon_grid_f23);
        hug_colon(pm, colon_grid_m25);
        hug_colon(pa, colon_grid_f85);
        // Trim any detached orphan taenia triangles far (> 12 mm) from the colon wall
        std::vector<std::array<uint32_t, 3>> keep_t;
        keep_t.reserve(raw.tris.size());
        for (const auto& t : raw.tris) {
          D3 cp{}, cn{}; double d0 = 9.0, d1 = 9.0, d2 = 9.0;
          const bool o0 = colon_grid_f23.nearest(pf[t[0]], 0.012, cp, cn, d0);
          const bool o1 = colon_grid_f23.nearest(pf[t[1]], 0.012, cp, cn, d1);
          const bool o2 = colon_grid_f23.nearest(pf[t[2]], 0.012, cp, cn, d2);
          if (o0 && o1 && o2 && len3(pf[t[1]] - pf[t[0]]) < 0.016 && len3(pf[t[2]] - pf[t[1]]) < 0.016) {
            keep_t.push_back(t);
          }
        }
        if (!keep_t.empty()) raw.tris = std::move(keep_t);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      // Authentic physiological `d_cycle` motion:
      //   - Stomach: postprandial receptive relaxation / fundus & body radial distension (+14%)
      //   - Esophagus/Bowel: gentle radial peristaltic wave + subtle superior diaphragmatic descent
      D3 ctr_f{};
      for (const auto& p : pf) ctr_f = ctr_f + p;
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == GR::Stomach) {
          const D3 rel = pf[i] - ctr_f;
          // Anchor cardia (top-medial) & pylorus (right-inferior), distend fundus + greater curvature!
          const double w_body = std::clamp(0.45 + 0.55 * std::clamp((pf[i].x - (ctr_f.x - 0.02)) / 0.06, 0.0, 1.0), 0.25, 1.0);
          dc[i] = rel * (0.145 * w_body) + D3{0.0, -0.006, 0.008 * w_body};
        } else if (sp.role == GR::Esophagus) {
          const double wv = std::sin(pf[i].y * 65.0) * 0.0012;
          dc[i] = nrm_f23[i] * wv;
        } else if (sp.role == GR::Duodenum || sp.role == GR::Jejunum || sp.role == GR::Ileum) {
          const double wv = std::sin((pf[i].x + pf[i].y * 1.4) * 95.0) * 0.0016;
          dc[i] = nrm_f23[i] * wv + D3{0.0, -0.0035, 0.0015};
        } else if (sp.role == GR::AscendingColon || sp.role == GR::TransverseColon ||
                   sp.role == GR::DescendingSigmoidColon || sp.role == GR::Cecum ||
                   sp.role == GR::VermiformAppendix || sp.role == GR::Rectum) {
          const double wv = std::sin((pf[i].x * 1.2 + pf[i].y * 1.1) * 70.0) * 0.0018;
          const double w_sup = std::clamp((pf[i].y - y_l5_f23) / 0.24, 0.0, 1.0);
          dc[i] = nrm_f23[i] * wv + D3{0.0, -0.0070 * w_sup, 0.0020 * w_sup};
        } else {
          dc[i] = {0.0, -0.0030, 0.0010};
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role != GR::TaeniaeColi && sp.role != GR::MesenteryPeritoneum &&
          sp.role != GR::GiArterialArcade && sp.role != GR::GiVenousArcade) {
        total_gi_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::Gastrointestinal);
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
    std::printf("[organ_builder] Wave 4 total F23 luminal GI organ volume = %.0f cm3 (%.2f L)\n",
                total_gi_vol_cm3, total_gi_vol_cm3 * 0.001);

}

}  // namespace bs::organ_builder_detail
