// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 3: Hepatobiliary system (8 Couinaud liver segments, unified Glisson's capsule liver,
 * gallbladder, biliary tree, portal/hepatic veins, celiac/hepatic/splenic arteries, pancreas,
 * duct of Wirsung, and spleen).
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave3_hepatobiliary(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& tps_f23_to_m25 = st.tps_f23_to_m25;
  const auto& tps_f23_to_f85 = st.tps_f23_to_f85;
  const bool has_f23_tps = st.has_f23_tps;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  auto& duf_f23 = st.duf_f23;
  auto& duf_m25 = st.duf_m25;
  auto& duf_f85 = st.duf_f85;
  const D3& diaph_ctr_f23 = st.diaph_ctr_f23;
  const double y_l3 = st.y_l3;
  const double y_t11 = st.y_t11;
  const double y_t1 = st.y_t1;
  const double y_c5 = st.y_c5;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  std::printf("[organ_builder] Building Phase 4 Wave 3 Hepatobiliary, Pancreas & Spleen System...\n");
  using HR = bs::anatomy::HepatobiliaryStructureRole;
  auto get_fma_fjs = [&](const std::string& fma, const std::unordered_set<std::string>& excl) {
    return get_fma_fjs_impl(st.fma_to_els, obj_dir, fma, excl);
  };
  auto assign_spine_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
    assign_spine_skin_impl(pf, s, y_l3, y_t11, y_t1, y_c5);
  };

  // 4.2 Build Thoracic Diaphragm underside heightfields for F23/M25/F85
  duf_f23.build(st.diaph_pf);
  duf_m25.build(st.diaph_pm);
  duf_f85.build(st.diaph_pa);
    struct Wave3Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      HR role;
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

    const std::unordered_set<std::string> kExtraBileExcl = {"FJ3079", "FJ3080", "FJ3096", "FJ3123"};
    const std::unordered_set<std::string> kNoneExcl = {};
    auto merge_fjs = [](std::vector<std::string> a, const std::vector<std::string>& b) {
      std::unordered_set<std::string> seen(a.begin(), a.end());
      for (const auto& s : b) if (seen.insert(s).second) a.push_back(s);
      return a;
    };

    const std::vector<Wave3Spec> wave3_specs = {
        // --- All 8 Couinaud Liver Segments (I-VIII, ~1.44 L total clinical adult liver!) ---
        {"LIV_S1", "FMA13365", "Liver_Seg1_Caudate",       HR::LiverSegment1Caudate,    M::HepaticParenchyma,   0, 60.0f, 1800u, 1, false, false, true,  {"FJ2816"}},
        {"LIV_S2", "FMA15739", "Liver_Seg2_LeftLatSup",    HR::LiverSegment2LeftLatSup, M::HepaticParenchyma,   1, 60.0f, 2600u, 1, false, false, true,  {"FJ2818"}},
        {"LIV_S3", "FMA15741", "Liver_Seg3_LeftLatInf",    HR::LiverSegment3LeftLatInf, M::HepaticParenchyma,   1, 60.0f, 2200u, 1, false, false, true,  {"FJ2819"}},
        {"LIV_S4", "FMA15742", "Liver_Seg4_LeftMedQuad",   HR::LiverSegment4LeftMed,    M::HepaticParenchyma,   0, 60.0f, 3000u, 1, false, false, true,  {"FJ2820"}},
        {"LIV_S5", "FMA15743", "Liver_Seg5_RightAntInf",   HR::LiverSegment5RightAntInf,M::HepaticParenchyma,  -1, 60.0f, 2400u, 1, false, false, true,  {"FJ2821"}},
        {"LIV_S6", "FMA15744", "Liver_Seg6_RightPostInf",  HR::LiverSegment6RightPostInf,M::HepaticParenchyma, -1, 60.0f, 3000u, 1, false, false, true,  {"FJ2822"}},
        {"LIV_S7", "FMA15745", "Liver_Seg7_RightPostSup",  HR::LiverSegment7RightPostSup,M::HepaticParenchyma, -1, 60.0f, 3000u, 1, false, false, true,  {"FJ2823"}},
        {"LIV_S8", "FMA15746", "Liver_Seg8_RightAntSup",   HR::LiverSegment8RightAntSup, M::HepaticParenchyma, -1, 60.0f, 3400u, 1, false, false, true,  {"FJ2824"}},

        // --- Gallbladder & Complete Extra-/Intrahepatic Biliary Tree ---
        {"FJ2817", "FMA7202",  "Gallbladder",              HR::Gallbladder,             M::GallbladderWall,    -1, 22.0f, 3400u, 1, true,  false, false, {"FJ2817"}},
        {"BILE_EX","FMA14678", "ExtrahepaticBileDucts",    HR::ExtrahepaticBiliaryDuct, M::BiliaryDuct,        -1, 28.0f, 2400u, 0, false, true,  false, {"FJ3079", "FJ3080", "FJ3096", "FJ3123"}},
        {"BILE_IN","FMA68016", "IntrahepaticBiliaryTree",  HR::IntrahepaticBiliaryTree, M::BiliaryDuct,        -1, 28.0f, 3600u, 0, false, true,  false, get_fma_fjs("FMA68016", kExtraBileExcl)},

        // --- Portal Venous System (Main PV, Splenic Vein, SMV, IMV + Intrahepatic Right & Left Portal Trees) ---
        {"PV_MAIN","FMA71904", "PortalVein_PreHepatic",    HR::PortalVenousSystem,      M::PortalVein,         -1, 42.0f, 2400u, 1, false, false, false, {"FJ3082"}},
        {"PV_SPL", "FMA14331", "SplenicAndMesentericVeins",HR::PortalVenousSystem,      M::PortalVein,          0, 42.0f, 2600u, 0, false, true,  false, {"FJ3641", "FJ3647", "FJ3443"}},
        {"PV_R",   "FMA15414", "PortalVein_IntrahepaticR", HR::PortalVenousSystem,      M::PortalVein,         -1, 42.0f, 4400u, 0, false, true,  false, get_fma_fjs("FMA15414", kNoneExcl)},
        {"PV_L",   "FMA15415", "PortalVein_IntrahepaticL", HR::PortalVenousSystem,      M::PortalVein,          1, 42.0f, 4000u, 0, false, true,  false, get_fma_fjs("FMA15415", kNoneExcl)},

        // --- 3 Hepatic Veins & Segmental Tributaries (draining straight into Thoracic IVC!) ---
        {"HV_R",   "FMA14338", "HepaticVein_Right",        HR::HepaticVeinSystem,       M::SystemicVein,       -1, 40.0f, 3400u, 0, false, true,  false, merge_fjs({"FJ2416"}, get_fma_fjs("FMA15791", kNoneExcl))},
        {"HV_M",   "FMA14340", "HepaticVein_Middle",       HR::HepaticVeinSystem,       M::SystemicVein,        0, 40.0f, 2600u, 0, false, true,  false, merge_fjs({"FJ2414"}, get_fma_fjs("FMA15793", kNoneExcl))},
        {"HV_L",   "FMA14339", "HepaticVein_Left",         HR::HepaticVeinSystem,       M::SystemicVein,        1, 40.0f, 2600u, 0, false, true,  false, merge_fjs({"FJ2415"}, get_fma_fjs("FMA15794", kNoneExcl))},

        // --- Celiac Trunk, Hepatic Arterial Tree, Splenic Artery, Abdominal Aorta & Abdominal IVC ---
        {"CEL_HA", "FMA14771", "CeliacAndHepaticArteries", HR::CeliacHepaticSplenicArtery, M::SystemicArtery,   0, 44.0f, 4400u, 0, false, true,  false, merge_fjs({"FJ3421"}, get_fma_fjs("FMA14771", kNoneExcl))},
        {"SPL_ART","FMA14773", "SplenicArteryTree",        HR::CeliacHepaticSplenicArtery, M::SystemicArtery,   1, 44.0f, 2400u, 0, false, true,  false, get_fma_fjs("FMA14773", kNoneExcl)},
        {"FJ1932", "FMA3789",  "AbdominalAorta",           HR::AbdominalGreatVessel,    M::SystemicArtery,      0, 44.0f, 1800u, 1, false, false, false, {"FJ1932"}},
        {"FJ3659", "FMA10951", "AbdominalIVC",             HR::AbdominalGreatVessel,    M::SystemicVein,       -1, 40.0f, 1600u, 1, false, false, false, {"FJ3659"}},

        // --- Retroperitoneal Pancreas + Main Pancreatic Duct (Wirsung) ---
        {"FJ1895", "FMA7198",  "Pancreas",                 HR::PancreasParenchyma,      M::PancreaticParenchyma,0, 45.0f, 4200u, 1, false, false, false, {"FJ1895"}},
        {"FJ1896", "FMA10419", "PancreaticDuct_Wirsung",   HR::PancreaticDuct,          M::PancreaticDuct,      0, 30.0f, 3200u, 0, false, false, false, {"FJ1896"}},

        // --- Spleen (1x subdivided for velvety smooth diaphragmatic convexity & visceral impressions!) ---
        {"FJ2561", "FMA7196",  "Spleen",                   HR::Spleen,                  M::SplenicParenchyma,   1, 52.0f, 4800u, 1, true,  false, true,  {"FJ2561"}},
    };

  st.abd_ctr_f23 = {0.0, diaph_ctr_f23.y - 0.085, diaph_ctr_f23.z + 0.015};
  st.abd_ctr_m25 = {0.0, diaph_ctr_f23.y - 0.080, diaph_ctr_f23.z + 0.018};
  st.abd_ctr_f85 = {0.0, diaph_ctr_f23.y - 0.095, diaph_ctr_f23.z + 0.012};
  const D3& abd_ctr_f23 = st.abd_ctr_f23;
  const D3& abd_ctr_m25 = st.abd_ctr_m25;
  const D3& abd_ctr_f85 = st.abd_ctr_f85;
    double total_liver_vol_cm3 = 0.0;
    double y_aorta_min_bp3d = 1e9;
    {
      TriMesh ao_ref;
      if (load_bp3d_obj(obj_dir / "FJ1932.obj", ao_ref)) {
        for (const auto& v : ao_ref.verts) y_aorta_min_bp3d = std::min(y_aorta_min_bp3d, v.y);
      }
    }
    // Helper: replace flattened/ribbon extrahepatic common bile duct FJ3079 with a clean cylindrical 12-sided tube
    // swept directly along FJ3079's exact BP3D anatomical centerline (Porta Hepatis -> Ampulla of Vater)!
    auto sweep_clean_bile_duct = [](const TriMesh& src) -> TriMesh {
      if (src.verts.empty()) return src;
      double ymn = 1e9, ymx = -1e9;
      for (const auto& v : src.verts) { ymn = std::min(ymn, v.y); ymx = std::max(ymx, v.y); }
      constexpr int kNB = 14;
      std::vector<D3> spine;
      for (int b = 0; b < kNB; ++b) {
        const double y0 = ymn + (ymx - ymn) * (static_cast<double>(b) / kNB);
        const double y1 = ymn + (ymx - ymn) * (static_cast<double>(b + 1) / kNB);
        D3 sum{}; size_t cnt = 0u;
        for (const auto& v : src.verts) {
          if (v.y >= y0 - 0.002 && v.y <= y1 + 0.002) { sum = sum + v; ++cnt; }
        }
        if (cnt > 0u) spine.push_back(sum * (1.0 / static_cast<double>(cnt)));
      }
      if (spine.size() < 4u) return src;
      for (int sm = 0; sm < 3; ++sm) {
        auto nxt = spine;
        for (size_t i = 1; i + 1 < spine.size(); ++i) nxt[i] = spine[i - 1] * 0.25 + spine[i] * 0.50 + spine[i + 1] * 0.25;
        spine.swap(nxt);
      }
      TriMesh out;
      constexpr int kNS = 12;
      const size_t nr = spine.size();
      for (size_t i = 0; i < nr; ++i) {
        const D3 tan = norm3(spine[std::min(nr - 1, i + 1)] - spine[i > 0 ? i - 1 : 0]);
        D3 ref = (std::fabs(tan.z) < 0.85) ? D3{0.0, 0.0, 1.0} : D3{1.0, 0.0, 0.0};
        const D3 u = norm3(cross3(tan, ref));
        const D3 w = norm3(cross3(tan, u));
        const double t_frac = static_cast<double>(i) / static_cast<double>(nr - 1);
        const double rad = 0.0021 + 0.0010 * t_frac;  // 2.1 mm at Ampulla -> 3.1 mm at Common Hepatic Duct
        for (int s = 0; s < kNS; ++s) {
          const double ang = 2.0 * kPi * static_cast<double>(s) / static_cast<double>(kNS);
          out.verts.push_back(spine[i] + u * (std::cos(ang) * rad) + w * (std::sin(ang) * rad));
        }
      }
      for (size_t i = 0; i + 1 < nr; ++i) {
        for (int s = 0; s < kNS; ++s) {
          const uint32_t a = static_cast<uint32_t>(i * kNS + s);
          const uint32_t b = static_cast<uint32_t>(i * kNS + (s + 1) % kNS);
          const uint32_t c = static_cast<uint32_t>((i + 1) * kNS + (s + 1) % kNS);
          const uint32_t d = static_cast<uint32_t>((i + 1) * kNS + s);
          out.tris.push_back({a, b, c});
          out.tris.push_back({a, c, d});
        }
      }
      return out;
    };

    // Keep all 8 warped Couinaud liver segment meshes so we can synthesize a single silky-smooth
    // watertight Glisson's Capsule unified liver shell (ZERO zigzag Couinaud seams on Intact & X-Ray!)
    std::vector<TriMesh> liver_seg_meshes_f23;
    std::vector<size_t> intrahep_built_indices;
    std::vector<std::vector<D3>> intrahep_pf_store, intrahep_pm_store, intrahep_pa_store;

    for (const auto& sp : wave3_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(200u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          if (fj == "FJ3079") {
            part = sweep_clean_bile_duct(part);
          } else {
            weld_duplicate_verts(part, 1e-5);
            // Cleanly clip long dangling SMV / IMV tails right at the inferior abdominal aorta level!
            if ((fj == "FJ3647" || fj == "FJ3443") && y_aorta_min_bp3d < 100.0) {
              const double y_clip = y_aorta_min_bp3d + 0.010;
              std::vector<std::array<uint32_t, 3>> kt;
              for (const auto& t : part.tris) {
                if (part.verts[t[0]].y >= y_clip && part.verts[t[1]].y >= y_clip && part.verts[t[2]].y >= y_clip) {
                  kt.push_back(t);
                }
              }
              if (!kt.empty()) part.tris = std::move(kt);
            }
            if (part.tris.size() > per_br) simplify_qem(part, per_br);
          }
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
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.22, -0.23);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = tps_f23.eval(raw.verts[i]);
        pm[i] = tps_m25.eval(raw.verts[i]);
        pa[i] = tps_f85.eval(raw.verts[i]);
      }

      // Seat Liver (Segments I-VIII) & Spleen strictly below the live Thoracic Diaphragm vault domes!
      if (sp.seat_diaph) {
        seat_below_diaphragm(pf, raw.tris, duf_f23, 0.0024);
        seat_below_diaphragm(pm, raw.tris, duf_m25, 0.0024);
        seat_below_diaphragm(pa, raw.tris, duf_f85, 0.0024);
      }

      // Enforce thoraco-abdominal bone cortical clearance (Ribs 6-12, Costal Cartilages, Spine T8-L5)
      const bool is_hollow_v = (sp.role == HR::AbdominalGreatVessel || sp.role == HR::CeliacHepaticSplenicArtery ||
                                sp.role == HR::PortalVenousSystem || sp.role == HR::HepaticVeinSystem ||
                                sp.role == HR::ExtrahepaticBiliaryDuct || sp.role == HR::IntrahepaticBiliaryTree);
      const double b_clr = (sp.role == HR::PancreasParenchyma) ? 0.0040 : 0.0030;
      total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, abd_ctr_f23, b_clr, is_hollow_v);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, abd_ctr_m25, b_clr, is_hollow_v);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, abd_ctr_f85, b_clr, is_hollow_v);

      // Compute F23 centroid for physiological cycle vectors (`d_cycle`):
      D3 ctr_f{};
      for (const auto& p : pf) ctr_f = ctr_f + p;
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));

      std::vector<D3> dc(nv);
      const bool is_liver = (static_cast<uint8_t>(sp.role) >= static_cast<uint8_t>(HR::LiverSegment1Caudate) &&
                             static_cast<uint8_t>(sp.role) <= static_cast<uint8_t>(HR::LiverSegment8RightAntSup));
      const bool is_gb = (sp.role == HR::Gallbladder);
      const bool is_retro = (sp.role == HR::PancreasParenchyma || sp.role == HR::PancreaticDuct ||
                             sp.role == HR::AbdominalGreatVessel);
      for (size_t i = 0; i < nv; ++i) {
        if (is_gb) {
          const D3 neck_anchor{ctr_f.x + 0.010, ctr_f.y + 0.012, ctr_f.z - 0.008};
          dc[i] = (neck_anchor - pf[i]) * 0.34 + D3{0.0, -0.018, 0.004};
        } else if (is_retro) {
          dc[i] = {0.0, -0.0035, 0.0010};
        } else if (is_liver || sp.role == HR::Spleen) {
          dc[i] = {0.0, -0.0260, 0.0045};
        } else {
          const double w_sup = std::clamp((pf[i].y - (diaph_ctr_f23.y - 0.14)) / 0.14, 0.18, 1.0);
          dc[i] = {0.0, -0.0240 * w_sup, 0.0035 * w_sup};
        }
      }

      TriMesh mesh_f23{pf, raw.tris};
      if (is_liver) liver_seg_meshes_f23.push_back(mesh_f23);
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (is_liver) total_liver_vol_cm3 += vol_cm3;

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HepatobiliarySpleen);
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
      assign_spine_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      const bool is_intrahep_tree = (sp.key == "PV_R" || sp.key == "PV_L" || sp.key == "HV_R" ||
                                     sp.key == "HV_M" || sp.key == "HV_L" || sp.key == "BILE_IN");
      if (is_intrahep_tree) {
        intrahep_built_indices.push_back(built.size());
        intrahep_pf_store.push_back(pf);
        intrahep_pm_store.push_back(pm);
        intrahep_pa_store.push_back(pa);
      }
      built.push_back(std::move(s));
    }

    // Reconstruct a SINGLE silky-smooth, watertight unified Glisson's Capsule Liver shell from the 8 Couinaud
    // MRI segments via exact X-scanline voxel occupancy + 3D morphological closing + Gaussian SDF + Marching Tetrahedra!
    // Completely eliminates BP3D's zigzag Couinaud voxel seams & internal wall X-ray streaks on Intact/Cutaway views!
    if (liver_seg_meshes_f23.size() == 8u) {
      D3 bmin{1e9, 1e9, 1e9}, bmax{-1e9, -1e9, -1e9};
      for (const auto& seg : liver_seg_meshes_f23) {
        for (const auto& v : seg.verts) {
          bmin.x = std::min(bmin.x, v.x); bmin.y = std::min(bmin.y, v.y); bmin.z = std::min(bmin.z, v.z);
          bmax.x = std::max(bmax.x, v.x); bmax.y = std::max(bmax.y, v.y); bmax.z = std::max(bmax.z, v.z);
        }
      }
      const double h = 0.0028;
      bmin = bmin - D3{0.012, 0.012, 0.012};
      bmax = bmax + D3{0.012, 0.012, 0.012};
      const int nx = static_cast<int>(std::ceil((bmax.x - bmin.x) / h)) + 1;
      const int ny = static_cast<int>(std::ceil((bmax.y - bmin.y) / h)) + 1;
      const int nz = static_cast<int>(std::ceil((bmax.z - bmin.z) / h)) + 1;
      const size_t nvox = static_cast<size_t>(nx) * ny * nz;
      auto id3 = [nx, ny](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
      };
      std::vector<uint8_t> occ(nvox, 0u);
      // Exact parity scanline voxelization per segment (union of all 8 Couinaud segments)
      for (const auto& seg : liver_seg_meshes_f23) {
        for (int iz = 1; iz < nz - 1; ++iz) {
          const double pz = bmin.z + iz * h;
          for (int iy = 1; iy < ny - 1; ++iy) {
            const double py = bmin.y + iy * h;
            std::vector<double> xs;
            for (const auto& t : seg.tris) {
              const D3& a = seg.verts[t[0]], &b = seg.verts[t[1]], &c = seg.verts[t[2]];
              const double y_lo = std::min({a.y, b.y, c.y}), y_hi = std::max({a.y, b.y, c.y});
              if (py < y_lo || py > y_hi) continue;
              const double z_lo = std::min({a.z, b.z, c.z}), z_hi = std::max({a.z, b.z, c.z});
              if (pz < z_lo || pz > z_hi) continue;
              // 2D point-in-triangle in YZ plane (with slight deterministic offset to avoid edge hits)
              const double qy = py + 1.13e-7, qz = pz + 1.71e-7;
              const double v0y = b.y - a.y, v0z = b.z - a.z;
              const double v1y = c.y - a.y, v1z = c.z - a.z;
              const double det = v0y * v1z - v0z * v1y;
              if (std::fabs(det) < 1e-14) continue;
              const double dy = qy - a.y, dz = qz - a.z;
              const double u = (dy * v1z - dz * v1y) / det;
              const double v = (v0y * dz - v0z * dy) / det;
              if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
                xs.push_back(a.x + u * (b.x - a.x) + v * (c.x - a.x));
              }
            }
            if (xs.size() < 2u) continue;
            std::sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1u < xs.size(); k += 2u) {
              const int x0 = std::clamp(static_cast<int>(std::ceil((xs[k] - bmin.x) / h)), 1, nx - 2);
              const int x1 = std::clamp(static_cast<int>(std::floor((xs[k + 1u] - bmin.x) / h)), 1, nx - 2);
              for (int ix = x0; ix <= x1; ++ix) occ[id3(ix, iy, iz)] = 1u;
            }
          }
        }
      }
      // 3D Morphological Closing (dilate 1 -> erode 1) seals every inter-segmental seam crack cleanly!
      std::vector<uint8_t> dil(nvox, 0u), clo(nvox, 0u);
      for (int iz = 1; iz < nz - 1; ++iz)
        for (int iy = 1; iy < ny - 1; ++iy)
          for (int ix = 1; ix < nx - 1; ++ix) {
            uint8_t hit = 0u;
            for (int dz = -1; dz <= 1 && !hit; ++dz)
              for (int dy = -1; dy <= 1 && !hit; ++dy)
                for (int dx = -1; dx <= 1 && !hit; ++dx)
                  if (occ[id3(ix + dx, iy + dy, iz + dz)]) hit = 1u;
            dil[id3(ix, iy, iz)] = hit;
          }
      for (int iz = 1; iz < nz - 1; ++iz)
        for (int iy = 1; iy < ny - 1; ++iy)
          for (int ix = 1; ix < nx - 1; ++ix) {
            uint8_t all1 = 1u;
            for (int dz = -1; dz <= 1 && all1; ++dz)
              for (int dy = -1; dy <= 1 && all1; ++dy)
                for (int dx = -1; dx <= 1 && all1; ++dx)
                  if (!dil[id3(ix + dx, iy + dy, iz + dz)]) all1 = 0u;
            clo[id3(ix, iy, iz)] = all1;
          }
      // Convert to signed field (-1 inside, +1 outside) & apply 4 passes of 3D Gaussian blur -> silky Glisson SDF!
      std::vector<float> lsdf(nvox, 1.0f), tmp(nvox, 1.0f);
      for (size_t i = 0; i < nvox; ++i) lsdf[i] = clo[i] ? -1.0f : 1.0f;
      for (int pass = 0; pass < 4; ++pass) {
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              tmp[id3(ix, iy, iz)] = 0.25f * lsdf[id3(ix - 1, iy, iz)] + 0.50f * lsdf[id3(ix, iy, iz)] + 0.25f * lsdf[id3(ix + 1, iy, iz)];
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              lsdf[id3(ix, iy, iz)] = 0.25f * tmp[id3(ix, iy - 1, iz)] + 0.50f * tmp[id3(ix, iy, iz)] + 0.25f * tmp[id3(ix, iy + 1, iz)];
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              tmp[id3(ix, iy, iz)] = 0.25f * lsdf[id3(ix, iy, iz - 1)] + 0.50f * lsdf[id3(ix, iy, iz)] + 0.25f * lsdf[id3(ix, iy, iz + 1)];
        lsdf.swap(tmp);
      }

      // Extract outward-oriented watertight liver surface via Marching Tetrahedra
      TriMesh uliv;
      {
        std::unordered_map<uint64_t, uint32_t> edge_vert;
        edge_vert.reserve(40000u);
        auto get_ev = [&](int x0, int y0, int z0, int x1, int y1, int z1) -> uint32_t {
          uint64_t a = id3(x0, y0, z0), b = id3(x1, y1, z1);
          if (a > b) { std::swap(a, b); std::swap(x0, x1); std::swap(y0, y1); std::swap(z0, z1); }
          const uint64_t ek = (a << 32u) | b;
          auto it = edge_vert.find(ek);
          if (it != edge_vert.end()) return it->second;
          const double v0 = lsdf[a], v1 = lsdf[b];
          const double t = (std::fabs(v1 - v0) > 1e-9) ? std::clamp(-v0 / (v1 - v0), 0.0, 1.0) : 0.5;
          const D3 p{bmin.x + (x0 + (x1 - x0) * t) * h,
                     bmin.y + (y0 + (y1 - y0) * t) * h,
                     bmin.z + (z0 + (z1 - z0) * t) * h};
          const uint32_t vid = static_cast<uint32_t>(uliv.verts.size());
          uliv.verts.push_back(p);
          edge_vert.emplace(ek, vid);
          return vid;
        };
        auto grad_at = [&](const D3& p) -> D3 {
          const int ix = std::clamp(static_cast<int>(std::lround((p.x - bmin.x) / h)), 1, nx - 2);
          const int iy = std::clamp(static_cast<int>(std::lround((p.y - bmin.y) / h)), 1, ny - 2);
          const int iz = std::clamp(static_cast<int>(std::lround((p.z - bmin.z) / h)), 1, nz - 2);
          return {static_cast<double>(lsdf[id3(ix + 1, iy, iz)] - lsdf[id3(ix - 1, iy, iz)]),
                  static_cast<double>(lsdf[id3(ix, iy + 1, iz)] - lsdf[id3(ix, iy - 1, iz)]),
                  static_cast<double>(lsdf[id3(ix, iy, iz + 1)] - lsdf[id3(ix, iy, iz - 1)])};
        };
        auto emit = [&](uint32_t a, uint32_t b, uint32_t c) {
          if (a == b || b == c || a == c) return;
          const D3 cr = cross3(uliv.verts[b] - uliv.verts[a], uliv.verts[c] - uliv.verts[a]);
          const D3 ctr = (uliv.verts[a] + uliv.verts[b] + uliv.verts[c]) * (1.0 / 3.0);
          if (dot3(cr, grad_at(ctr)) >= 0.0) uliv.tris.push_back({a, b, c});
          else uliv.tris.push_back({a, c, b});
        };
        static constexpr int kOff[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
        static constexpr int kTets[6][4] = {{0,5,1,6},{0,1,2,6},{0,2,3,6},{0,3,7,6},{0,7,4,6},{0,4,5,6}};
        for (int z = 0; z < nz - 1; ++z)
          for (int y = 0; y < ny - 1; ++y)
            for (int x = 0; x < nx - 1; ++x) {
              float cv[8]; int neg = 0;
              for (int k = 0; k < 8; ++k) {
                cv[k] = lsdf[id3(x + kOff[k][0], y + kOff[k][1], z + kOff[k][2])];
                if (cv[k] < 0.0f) ++neg;
              }
              if (neg == 0 || neg == 8) continue;
              for (int ti = 0; ti < 6; ++ti) {
                int in_v[4], out_v[4], ni = 0, no = 0;
                for (int c = 0; c < 4; ++c) {
                  const int cn = kTets[ti][c];
                  if (cv[cn] < 0.0f) in_v[ni++] = cn; else out_v[no++] = cn;
                }
                if (ni == 0 || no == 0) continue;
                auto ev = [&](int ca, int cb) {
                  return get_ev(x + kOff[ca][0], y + kOff[ca][1], z + kOff[ca][2],
                                x + kOff[cb][0], y + kOff[cb][1], z + kOff[cb][2]);
                };
                if (ni == 1) emit(ev(in_v[0], out_v[0]), ev(in_v[0], out_v[1]), ev(in_v[0], out_v[2]));
                else if (no == 1) emit(ev(out_v[0], in_v[0]), ev(out_v[0], in_v[1]), ev(out_v[0], in_v[2]));
                else {
                  const uint32_t e00 = ev(in_v[0], out_v[0]), e01 = ev(in_v[0], out_v[1]);
                  const uint32_t e10 = ev(in_v[1], out_v[0]), e11 = ev(in_v[1], out_v[1]);
                  emit(e00, e01, e11); emit(e00, e11, e10);
                }
              }
            }
        // Keep single largest connected component
        if (!uliv.tris.empty()) {
          const size_t nv = uliv.verts.size();
          std::vector<std::vector<uint32_t>> adj(nv);
          for (const auto& t : uliv.tris) {
            adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
            adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
            adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
          }
          std::vector<int> comp(nv, -1);
          int best_c = -1, cid = 0; size_t best_sz = 0u;
          std::vector<uint32_t> q;
          for (size_t i = 0; i < nv; ++i) {
            if (comp[i] >= 0 || adj[i].empty()) continue;
            q.clear(); q.push_back(static_cast<uint32_t>(i)); comp[i] = cid;
            for (size_t qi = 0; qi < q.size(); ++qi)
              for (uint32_t nb : adj[q[qi]]) if (comp[nb] < 0) { comp[nb] = cid; q.push_back(nb); }
            if (q.size() > best_sz) { best_sz = q.size(); best_c = cid; }
            ++cid;
          }
          std::vector<std::array<uint32_t, 3>> kt;
          for (const auto& t : uliv.tris) if (comp[t[0]] == best_c) kt.push_back(t);
          std::vector<uint32_t> rm(nv, UINT32_MAX);
          std::vector<D3> nv2;
          for (auto& t : kt) for (int k = 0; k < 3; ++k) {
            if (rm[t[k]] == UINT32_MAX) { rm[t[k]] = static_cast<uint32_t>(nv2.size()); nv2.push_back(uliv.verts[t[k]]); }
            t[k] = rm[t[k]];
          }
          uliv.verts = std::move(nv2);
          uliv.tris = std::move(kt);
        }
      }
      taubin_smooth(uliv, 4, 0.34, -0.35);
      if (uliv.tris.size() > 11500u) simplify_qem(uliv, 11500u);
      taubin_smooth(uliv, 2, 0.28, -0.29);

      // Fit smooth F23 -> M25 / F85 transfer on unified liver using live OpenSkeleton thoracic+lumbar landmarks!
      const size_t nv = uliv.verts.size();
      std::vector<D3> pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pm[i] = has_f23_tps ? tps_f23_to_m25.eval(uliv.verts[i]) : uliv.verts[i];
        pa[i] = has_f23_tps ? tps_f23_to_f85.eval(uliv.verts[i]) : uliv.verts[i];
      }
      seat_below_diaphragm(uliv.verts, uliv.tris, duf_f23, 0.0024);
      seat_below_diaphragm(pm, uliv.tris, duf_m25, 0.0024);
      seat_below_diaphragm(pa, uliv.tris, duf_f85, 0.0024);
      total_bone_pushes += enforce_thoracic_bone_clearance(uliv.verts, uliv.tris, bone_f23, abd_ctr_f23, 0.0032, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, uliv.tris, bone_m25, abd_ctr_m25, 0.0032, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, uliv.tris, bone_f85, abd_ctr_f85, 0.0032, false);

      // Gently tuck any peripheral intrahepatic portal/hepatic-vein/bile twig tip strictly inside the glossy
      // unified Glisson's capsule so ZERO stray colored slivers poke out the intact anterior liver face!
      D3 liv_ctr_u{};
      for (const auto& v : uliv.verts) liv_ctr_u = liv_ctr_u + v;
      liv_ctr_u = liv_ctr_u * (1.0 / std::max<double>(1.0, static_cast<double>(nv)));
      auto sample_lsdf = [&](const D3& p) -> float {
        const int ix = std::clamp(static_cast<int>(std::lround((p.x - bmin.x) / h)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround((p.y - bmin.y) / h)), 0, ny - 1);
        const int iz = std::clamp(static_cast<int>(std::lround((p.z - bmin.z) / h)), 0, nz - 1);
        return lsdf[id3(ix, iy, iz)];
      };
      for (size_t k = 0; k < intrahep_built_indices.size(); ++k) {
        auto& bs_s = built[intrahep_built_indices[k]];
        auto& bpf = intrahep_pf_store[k];
        auto& bpm = intrahep_pm_store[k];
        auto& bpa = intrahep_pa_store[k];
        size_t tucked = 0u;
        for (size_t i = 0; i < bpf.size(); ++i) {
          // Only pull peripheral anterior/lateral tips near the liver surface (preserve superior IVC & porta hepatis roots!)
          if (bpf[i].z > liv_ctr_u.z - 0.025 && sample_lsdf(bpf[i]) > -0.25f) {
            D3 shift{};
            for (int it = 0; it < 6; ++it) {
              if (sample_lsdf(bpf[i]) <= -0.35f) break;
              const D3 d = norm3(liv_ctr_u - bpf[i]) * 0.0025;
              bpf[i] = bpf[i] + d;
              shift = shift + d;
            }
            if (len3(shift) > 1e-6) {
              bpm[i] = bpm[i] + shift;
              bpa[i] = bpa[i] + shift;
              bs_s.pos_female[i * 3u + 0u] = static_cast<float>(bpf[i].x);
              bs_s.pos_female[i * 3u + 1u] = static_cast<float>(bpf[i].y);
              bs_s.pos_female[i * 3u + 2u] = static_cast<float>(bpf[i].z);
              ++tucked;
            }
          }
        }
        if (tucked > 0u) {
          quantize_vec3(bpf, bpm, false, bs_s.scale_male, bs_s.d_male);
          quantize_vec3(bpf, bpa, false, bs_s.scale_age, bs_s.d_age);
        }
      }

      const auto nrm_u = compute_normals(uliv);
      const auto ao_u = bake_organ_ao(uliv, nrm_u);
      const double vol_u = std::fabs(compute_signed_volume_cm3(uliv));
      std::vector<D3> dc_u(nv, D3{0.0, -0.0260, 0.0045});

      bs::anatomy::OrganAtlasStructure su{};
      su.fj_id = "LIV_UNIF";
      su.fma_id = "FMA7197";
      su.name = "Liver_GlissonUnified";
      su.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HepatobiliarySpleen);
      su.role_id = static_cast<uint8_t>(HR::LiverUnifiedCapsule);
      su.material_kind = static_cast<uint8_t>(M::HepaticParenchyma);
      su.side = -1;
      su.hounsfield_units = 60.0f;
      su.volume_cm3_f = static_cast<float>(vol_u);
      su.num_verts = static_cast<uint32_t>(nv);
      su.num_tris = static_cast<uint32_t>(uliv.tris.size());
      su.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        su.pos_female[i * 3u + 0u] = static_cast<float>(uliv.verts[i].x);
        su.pos_female[i * 3u + 1u] = static_cast<float>(uliv.verts[i].y);
        su.pos_female[i * 3u + 2u] = static_cast<float>(uliv.verts[i].z);
      }
      quantize_vec3(uliv.verts, pm, false, su.scale_male, su.d_male);
      quantize_vec3(uliv.verts, pa, false, su.scale_age, su.d_age);
      quantize_vec3(uliv.verts, dc_u, true, su.scale_cycle, su.d_cycle);
      su.mat_id.assign(nv, static_cast<uint8_t>(M::HepaticParenchyma));
      su.ao = ao_u;
      assign_spine_skin(uliv.verts, su);
      su.indices.resize(uliv.tris.size() * 3u);
      for (size_t ti = 0; ti < uliv.tris.size(); ++ti) {
        su.indices[ti * 3u + 0u] = uliv.tris[ti][0];
        su.indices[ti * 3u + 1u] = uliv.tris[ti][1];
        su.indices[ti * 3u + 2u] = uliv.tris[ti][2];
      }
      total_tris_out += uliv.tris.size();
      std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, su.name.c_str(), su.fma_id.c_str(),
                  su.num_verts, su.num_tris, su.volume_cm3_f);
      built.push_back(std::move(su));
    }
    std::printf("[organ_builder] Wave 3 total F23 8-segment Couinaud liver volume = %.0f cm3 (%.2f L)\n",
                total_liver_vol_cm3, total_liver_vol_cm3 * 0.001);

}

}  // namespace bs::organ_builder_detail
