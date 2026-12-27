// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 2 (part 1): Thoracic diaphragm, larynx cartilages, C-ringed trachea, and
 * main/lobar/segmental bronchial tree, plus shared tidal respiratory displacement field.
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

D3 eval_resp_delta_impl(const D3& p, int8_t side_hint,
                        const RespiratoryBuildContext& rctx,
                        double y_t1) {
  const D3& hilum_r_f23 = rctx.hilum_r_f23;
  const D3& hilum_l_f23 = rctx.hilum_l_f23;
  const double& diaph_top_l = rctx.diaph_top_l;
  const double& diaph_top_r = rctx.diaph_top_r;

  const bool is_l = (side_hint > 0) || (side_hint == 0 && p.x >= 0.0);
  const D3& hil = is_l ? hilum_l_f23 : hilum_r_f23;
  const double y_base = is_l ? diaph_top_l : diaph_top_r;
  const double y_apex = y_t1 + 0.045;
  const double u_inf = std::clamp(1.0 - (p.y - y_base) / std::max(0.12, y_apex - y_base), 0.0, 1.0);
  const double d_hil = len3(p - hil);
  const double w_hil = std::clamp((d_hil - 0.015) / 0.055, 0.0, 1.0);
  const double sgn = is_l ? 1.0 : -1.0;
  const double dx_lat = sgn * (0.0018 + 0.0028 * u_inf) * std::clamp((std::fabs(p.x) - 0.018) / 0.085, 0.0, 1.0) * w_hil;
  const double dy_desc = -(0.0018 + 0.0220 * u_inf * u_inf) * w_hil;
  const double dz_ant = (0.0010 + 0.0022 * std::clamp((p.z - hil.z + 0.02) / 0.10, 0.0, 1.0)) * (1.0 - 0.35 * u_inf) * w_hil;
  return {dx_lat, dy_desc, dz_ant};
}

void build_wave2_respiratory(OrganBuilderState& st) {
  using RR = bs::anatomy::RespiratoryStructureRole;
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& sk_f23 = *st.sk_f23;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& tf_lm = st.tf_lm;
  const auto& tm_lm = st.tm_lm;
  const auto& ta_lm = st.ta_lm;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  const D3& heart_ctr_f23 = st.heart_ctr_f23;
  const D3& heart_ctr_m25 = st.heart_ctr_m25;
  const D3& heart_ctr_f85 = st.heart_ctr_f85;
  const double y_l3 = st.y_l3;
  const double y_t11 = st.y_t11;
  const double y_t1 = st.y_t1;
  const double y_c5 = st.y_c5;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  std::printf("[organ_builder] Building Phase 4 Wave 2 Respiratory System...\n");

  // Fit F23 -> M25 and F23 -> F85 thoracic TPS for 100% morph=1 lung lobe & airway transfer
  auto& tps_f23_to_m25 = st.tps_f23_to_m25;
  auto& tps_f23_to_f85 = st.tps_f23_to_f85;
  const bool has_f23_tps =
      tps_f23_to_m25.fit(tf_lm, tm_lm, 3.5e-3) &&
      tps_f23_to_f85.fit(tf_lm, ta_lm, 3.5e-3);
  st.has_f23_tps = has_f23_tps;
  if (!has_f23_tps) {
    std::fprintf(stderr, "[organ_builder] WARNING: F23->M25/F85 TPS fit failed; falling back to identity.\n");
  }

  auto assign_spine_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
    assign_spine_skin_impl(pf, s, y_l3, y_t11, y_t1, y_c5);
  };
  auto get_fma_fjs = [&](const std::string& fma, const std::unordered_set<std::string>& excl) {
    return get_fma_fjs_impl(st.fma_to_els, obj_dir, fma, excl);
  };

  // 1. Build Clinical MRI Thoracic Diaphragm (FJ3131) FIRST so lungs sit above & liver/spleen sit below its dome!
  auto& diaph_pf = st.diaph_pf;
  auto& diaph_pm = st.diaph_pm;
  auto& diaph_pa = st.diaph_pa;
  auto& diaph_ctr_f23 = st.diaph_ctr_f23;
  RespiratoryBuildContext rctx{};
  double& diaph_top_r = rctx.diaph_top_r;
  double& diaph_top_l = rctx.diaph_top_l;
  double diaph_top_c = 0.282;
    {
      TriMesh raw;
      if (load_bp3d_obj(obj_dir / "FJ3131.obj", raw)) {
        // Clip inferior lumbar crura tails cleanly at L2-L3 bottom so thoracic/diaphragm dome stays crisp
        if (raw.tris.size() > 7400u) simplify_qem(raw, 7400u);
        else weld_duplicate_verts(raw, 1e-5);
        taubin_smooth(raw, 1, 0.28, -0.29);
        const size_t nv = raw.verts.size();
        std::vector<D3> pf(nv), pm(nv), pa(nv);
        for (size_t i = 0; i < nv; ++i) {
          pf[i] = tps_f23.eval(raw.verts[i]);
          pm[i] = tps_m25.eval(raw.verts[i]);
          pa[i] = tps_f85.eval(raw.verts[i]);
        }
        // Gentle clearance against thoracic vertebrae & lower ribs
        total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, false);
        total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, false);
        total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, false);

        diaph_pf = pf;
        diaph_pm = pm;
        diaph_pa = pa;
        D3 sc{};
        double y_mn = 1e9, y_mx = -1e9;
        diaph_top_r = -1e9; diaph_top_l = -1e9; diaph_top_c = -1e9;
        for (const auto& p : pf) {
          sc = sc + p;
          y_mn = std::min(y_mn, p.y);
          y_mx = std::max(y_mx, p.y);
          if (p.x < -0.035) diaph_top_r = std::max(diaph_top_r, p.y);
          else if (p.x > 0.035) diaph_top_l = std::max(diaph_top_l, p.y);
          else diaph_top_c = std::max(diaph_top_c, p.y);
        }
        diaph_ctr_f23 = sc * (1.0 / static_cast<double>(nv));
        std::printf("[organ_builder] Diaphragm F23 domes: R=%.3fm, C=%.3fm, L=%.3fm (R-L=%.1f mm)\n",
                    diaph_top_r, diaph_top_c, diaph_top_l, (diaph_top_r - diaph_top_l) * 1000.0);

        TriMesh mesh_f23{pf, raw.tris};
        const auto nrm_f23 = compute_normals(mesh_f23);
        const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

        // Encode smooth per-vertex Trefoil Central Tendon MTJ blend (`114..134` -> `vMat=111, vCartBlend=0..1`)
        // so crimson radial diaphragm muscle fibers feather smoothly into mother-of-pearl central tendon with ZERO sawteeth!
        std::vector<uint8_t> mat_v(nv, static_cast<uint8_t>(114u));
        const double z_tend_ctr = diaph_ctr_f23.z + 0.020;
        for (size_t i = 0; i < nv; ++i) {
          const D3& p = pf[i];
          const double rel_y = (p.y - y_mn) / std::max(0.05, y_mx - y_mn);
          const double dx = p.x - diaph_ctr_f23.x;
          const double dz = p.z - z_tend_ctr;
          // Three smooth cloverleaf ellipses: anterior central leaflet + right & left dome leaflets
          const double e_ant = std::sqrt((dx * dx) / (0.046 * 0.046) + ((dz - 0.022) * (dz - 0.022)) / (0.032 * 0.032));
          const double e_r   = std::sqrt(((dx + 0.050) * (dx + 0.050)) / (0.044 * 0.044) + ((dz + 0.006) * (dz + 0.006)) / (0.032 * 0.032));
          const double e_l   = std::sqrt(((dx - 0.048) * (dx - 0.048)) / (0.042 * 0.042) + ((dz + 0.006) * (dz + 0.006)) / (0.030 * 0.030));
          const double e_min = std::min({e_ant, e_r, e_l});
          const double w_y = std::clamp((rel_y - 0.66) / 0.14, 0.0, 1.0);
          const double w_e = std::clamp((1.12 - e_min) / 0.34, 0.0, 1.0);
          const double t_tend = w_y * w_e;
          mat_v[i] = static_cast<uint8_t>(114u + std::clamp<long>(std::lround(t_tend * 20.0), 0L, 20L));
        }

        // Authentic tidal inspiratory descent (`d_cycle`): domes descend 18 mm R / 16 mm L, costal rim & crura stay anchored!
        std::vector<D3> dc(nv);
        for (size_t i = 0; i < nv; ++i) {
          const double rel_y = std::clamp((pf[i].y - (y_mn + 0.04)) / std::max(0.05, y_mx - y_mn - 0.04), 0.0, 1.0);
          const double r_lat = std::sqrt(pf[i].x * pf[i].x * 0.65 + (pf[i].z - diaph_ctr_f23.z) * (pf[i].z - diaph_ctr_f23.z));
          const double rim_pin = std::clamp(1.0 - (r_lat - 0.075) / 0.055, 0.10, 1.0);
          const double w = rel_y * rel_y * rim_pin;
          const double descent_m = (pf[i].x < 0.0) ? -0.0185 : -0.0165;
          dc[i] = {pf[i].x * 0.035 * w, descent_m * w, 0.0035 * w};
        }

        bs::anatomy::OrganAtlasStructure s{};
        s.fj_id = "FJ3131";
        s.fma_id = "FMA13295";
        s.name = "ThoracicDiaphragm";
        s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
        s.role_id = static_cast<uint8_t>(RR::ThoracicDiaphragm);
        s.material_kind = static_cast<uint8_t>(M::DiaphragmMuscle);
        s.side = 0;
        s.hounsfield_units = 52.0f;
        s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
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
        s.mat_id = std::move(mat_v);
        s.ao = ao_f23;
        assign_spine_skin(pf, s);
        s.indices.resize(raw.tris.size() * 3u);
        for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
          s.indices[ti * 3u + 0u] = raw.tris[ti][0];
          s.indices[ti * 3u + 1u] = raw.tris[ti][1];
          s.indices[ti * 3u + 2u] = raw.tris[ti][2];
        }
        total_tris_out += raw.tris.size();
        std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%5.1f cm3\n",
                    built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                    s.num_verts, s.num_tris, s.volume_cm3_f);
        built.push_back(std::move(s));
      }
    }

    // 2. Build Larynx Cartilages, C-Ringed Trachea, Carina & Main/Lobar/Segmental Bronchial Tree
    struct RespAirwaySpec {
      std::string key;
      std::string fma_id;
      std::string name;
      RR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool sculpt_c_rings;
      std::vector<std::string> fj_ids;
    };
    const std::unordered_set<std::string> kMainAirwayExcl = {"FJ2541", "FJ2539", "FJ2450"};
    const std::vector<RespAirwaySpec> airway_specs = {
        {"FJ2808", "FMA55099", "Larynx_ThyroidCartilage",   RR::LarynxCartilage,     M::LaryngealCartilage, 0, 98.0f, 1600u, 1, false, {"FJ2808"}},
        {"FJ2769", "FMA9615",  "Larynx_CricoidCartilage",   RR::LarynxCartilage,     M::LaryngealCartilage, 0, 96.0f, 1100u, 1, false, {"FJ2769"}},
        {"FJ2770", "FMA55130", "Larynx_Epiglottis",         RR::LarynxCartilage,     M::LaryngealCartilage, 0, 72.0f, 1200u, 1, false, {"FJ2770"}},
        {"ARYT_LR","FMA55109", "Larynx_Arytenoids",         RR::LarynxCartilage,     M::LaryngealCartilage, 0, 88.0f,  700u, 1, false, {"FJ2775", "FJ2792"}},
        {"FJ2541", "FMA7394",  "Trachea",                   RR::Trachea,             M::TrachealCartilage,  0, 68.0f, 4600u, 1, true,  {"FJ2541"}},
        {"FJ2539", "FMA7395",  "RightMainBronchus",         RR::MainBronchus,        M::BronchialWall,     -1, 45.0f, 2200u, 1, true,  {"FJ2539"}},
        {"FJ2450", "FMA7396",  "LeftMainBronchus",          RR::MainBronchus,        M::BronchialWall,      1, 45.0f, 2200u, 1, true,  {"FJ2450"}},
        {"BR_RU",  "FMA31744", "Bronchi_RightUpperLobe",    RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 4400u, 0, false, get_fma_fjs("FMA31744", kMainAirwayExcl)},
        {"BR_RM",  "FMA31741", "Bronchi_RightMiddleLobe",   RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 2200u, 0, false, get_fma_fjs("FMA31741", kMainAirwayExcl)},
        {"BR_RL",  "FMA31747", "Bronchi_RightLowerLobe",    RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 4800u, 0, false, get_fma_fjs("FMA31747", kMainAirwayExcl)},
        {"BR_LU",  "FMA31746", "Bronchi_LeftUpperLobe",     RR::LobarSegmentalBronchi, M::BronchialWall,    1, 35.0f, 3600u, 0, false, get_fma_fjs("FMA31746", kMainAirwayExcl)},
        {"BR_LL",  "FMA31748", "Bronchi_LeftLowerLobe",     RR::LobarSegmentalBronchi, M::BronchialWall,    1, 35.0f, 4200u, 0, false, get_fma_fjs("FMA31748", kMainAirwayExcl)},
    };

  // Store F23-warped segmental bronchial clouds per lobe (for exact fissure optimization + enclosure verification!)
  // and trachea surface points (for medial cupola clearance)
  auto& lobe_bronch_pts_f23 = rctx.lobe_bronch_pts_f23;  // 0=RU, 1=RM, 2=RL, 3=LU, 4=LL
  auto& trachea_pts_f23 = rctx.trachea_pts_f23;
  D3& hilum_r_f23 = rctx.hilum_r_f23;
  D3& hilum_l_f23 = rctx.hilum_l_f23;

  // Continuous 3D tidal inspiratory expansion vector field (anchored at pulmonary hila; matches diaphragm descent!)
  auto eval_resp_delta = [&](const D3& p, int8_t side_hint) -> D3 {
    return eval_resp_delta_impl(p, side_hint, rctx, y_t1);
  };

  // Remember indices of built lobar bronchial structures so we can softly tuck any peripheral twig inside its lobe
  auto& lobar_bronch_built_idx = rctx.lobar_bronch_built_idx;
  auto& lobar_bronch_pf_store = rctx.lobar_bronch_pf_store;
  auto& lobar_bronch_pm_store = rctx.lobar_bronch_pm_store;
  auto& lobar_bronch_pa_store = rctx.lobar_bronch_pa_store;

    for (const auto& sp : airway_specs) {
      TriMesh raw;
      const bool is_tree = (sp.role == RR::LobarSegmentalBronchi);
      for (const auto& fj : sp.fj_ids) {
        TriMesh part;
        if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
        if (is_tree) {
          const size_t cap = (part.tris.size() > 700u) ? 480u : ((part.tris.size() > 260u) ? 210u : part.tris.size());
          if (part.tris.size() > cap) simplify_qem(part, cap);
        }
        append_mesh(raw, part);
      }
      if (raw.verts.empty() || raw.tris.empty()) {
        std::fprintf(stderr, "[organ_builder] WARNING: skipped empty respiratory %s\n", sp.name.c_str());
        continue;
      }
      if (!is_tree) {
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        else weld_duplicate_verts(raw, 1e-5);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.28, -0.29);
      } else {
        weld_duplicate_verts(raw, 1e-5);
      }

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = tps_f23.eval(raw.verts[i]);
        pm[i] = tps_m25.eval(raw.verts[i]);
        pa[i] = tps_f85.eval(raw.verts[i]);
      }

      // Compute normals before C-ring sculpting
      TriMesh mf_pre{pf, raw.tris};
      const auto nrm_pre = compute_normals(mf_pre);
      std::vector<uint8_t> mat_v(nv, static_cast<uint8_t>(sp.mat));

      // Sculpt authentic C-shaped hyaline tracheal/bronchial cartilage rings (open posteriorly at Trachealis!)
      if (sp.sculpt_c_rings) {
        double ymn = 1e9, ymx = -1e9;
        D3 ctr_a{};
        for (const auto& p : pf) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); ctr_a = ctr_a + p; }
        ctr_a = ctr_a * (1.0 / static_cast<double>(nv));
        const double span_y = std::max(0.03, ymx - ymn);
        const bool is_trach = (sp.role == RR::Trachea);
        const double ring_pitch = is_trach ? (span_y / 17.5) : 0.0058;
        for (size_t i = 0; i < nv; ++i) {
          const D3& n = nrm_pre[i];
          // Posterior flat membranous wall (`Paries membranaceus`): n.z < -0.35 has NO cartilage ring!
          const double ant_mask = std::clamp((n.z + 0.42) / 0.55, 0.0, 1.0);
          const double coord = is_trach ? (pf[i].y - ymn) : len3(pf[i] - ctr_a);
          const double ph = std::sin((coord / ring_pitch) * 2.0 * kPi);
          const double ring_w = std::clamp((ph - 0.05) / 0.65, 0.0, 1.0) * ant_mask;
          const double amp = is_trach ? 0.00072 : 0.00042;
          const D3 disp = n * (amp * ring_w);
          pf[i] = pf[i] + disp;
          pm[i] = pm[i] + disp;
          pa[i] = pa[i] + disp;
          if (ring_w > 0.35) mat_v[i] = static_cast<uint8_t>(M::TrachealCartilage);
          else mat_v[i] = static_cast<uint8_t>(M::BronchialWall);
        }
      }

      total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, !is_tree);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, !is_tree);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, !is_tree);

      if (sp.name == "Trachea") {
        trachea_pts_f23 = pf;
      } else if (sp.name == "RightMainBronchus") {
        D3 sc{}; for (const auto& p : pf) sc = sc + p;
        hilum_r_f23 = sc * (1.0 / static_cast<double>(nv));
      } else if (sp.name == "LeftMainBronchus") {
        D3 sc{}; for (const auto& p : pf) sc = sc + p;
        hilum_l_f23 = sc * (1.0 / static_cast<double>(nv));
      } else if (sp.name == "Bronchi_RightUpperLobe") {
        lobe_bronch_pts_f23[0] = pf; lobar_bronch_built_idx[0] = built.size();
        lobar_bronch_pf_store[0] = pf; lobar_bronch_pm_store[0] = pm; lobar_bronch_pa_store[0] = pa;
      } else if (sp.name == "Bronchi_RightMiddleLobe") {
        lobe_bronch_pts_f23[1] = pf; lobar_bronch_built_idx[1] = built.size();
        lobar_bronch_pf_store[1] = pf; lobar_bronch_pm_store[1] = pm; lobar_bronch_pa_store[1] = pa;
      } else if (sp.name == "Bronchi_RightLowerLobe") {
        lobe_bronch_pts_f23[2] = pf; lobar_bronch_built_idx[2] = built.size();
        lobar_bronch_pf_store[2] = pf; lobar_bronch_pm_store[2] = pm; lobar_bronch_pa_store[2] = pa;
      } else if (sp.name == "Bronchi_LeftUpperLobe") {
        lobe_bronch_pts_f23[3] = pf; lobar_bronch_built_idx[3] = built.size();
        lobar_bronch_pf_store[3] = pf; lobar_bronch_pm_store[3] = pm; lobar_bronch_pa_store[3] = pa;
      } else if (sp.name == "Bronchi_LeftLowerLobe") {
        lobe_bronch_pts_f23[4] = pf; lobar_bronch_built_idx[4] = built.size();
        lobar_bronch_pf_store[4] = pf; lobar_bronch_pm_store[4] = pm; lobar_bronch_pa_store[4] = pa;
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == RR::LarynxCartilage) {
          dc[i] = {0.0, -0.0008, 0.0004};  // Subtle inspiratory tracheal tug
        } else if (sp.role == RR::Trachea) {
          const double w = std::clamp((y_t1 + 0.06 - pf[i].y) / 0.11, 0.0, 1.0);
          dc[i] = {0.0, -0.0022 * w, 0.0008 * w};
        } else {
          dc[i] = eval_resp_delta(pf[i], sp.side) + nrm_f23[i] * 0.00025;
        }
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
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
      s.mat_id = std::move(mat_v);
      s.ao = ao_f23;
      assign_spine_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%5.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }

  // 3. Delegate 5-lobe lung reconstruction to organ_builder_lungs.cpp
  build_wave2_lungs(st, rctx);
}

}  // namespace bs::organ_builder_detail
